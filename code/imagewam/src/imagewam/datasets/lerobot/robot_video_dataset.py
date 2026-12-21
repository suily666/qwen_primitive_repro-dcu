import bisect
import functools
import hashlib
import json
import os
import random
import time
from typing import Dict, List, Optional, Sequence
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .camera_layout import MODE_SEPARATE, CameraLayout
from .transforms import grounding_text
from .transforms.grounding_crop import GroundingCrop
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from imagewam.utils.logging_config import get_logger
from imagewam.utils import misc, pytorch_utils
from imagewam.utils.mem_tools import PeriodicTrim
from accelerate import PartialState
logger = get_logger(__name__)

# export IMAGEWAM_MEM_TRIM_EVERY=50          
# export IMAGEWAM_M_TRIM_THRESHOLD=65536    
# export IMAGEWAM_M_MMAP_THRESHOLD=65536   
# export IMAGEWAM_M_TOP_PAD=0
# # export MALLOC_ARENA_MAX=2


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _to_plain(value):
    """OmegaConf containers -> plain python (CameraLayout is a frozen dataclass
    and stores tuples, so it must not capture ListConfig nodes)."""
    if value is None:
        return None
    if isinstance(value, (DictConfig,)) or OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


# Two on-disk index formats are supported and they are told apart by content,
# not by a flag:
#   v0/v1  -- scripts/sensenova_u1/precompute_reason_index.py: one opaque
#             `reason` STRING per segment, `end` INCLUSIVE.
#   v2     -- scripts/sensenova_u1/build_reason_index_v2.py: per-FIELD text
#             plus a per-field supervision flag, `end` EXCLUSIVE.
# The v1 reason pathway needs the second: grounding and subtask get separate CE
# terms, and `ignore` has to become -100 on grounding ALONE while subtask stays
# supervised.  One string cannot express that.
REASON_INDEX_V2 = "v2"
REASON_INDEX_LEGACY = "legacy"


@functools.lru_cache(maxsize=4096)
def _load_reason_index(path: str):
    """Load a per-episode reason index JSON.

    Returns `(kind, starts, ends, payloads)` sorted by segment start, or None
    if the file does not exist.  For the legacy format `payloads` holds the
    reason strings and `ends` are inclusive; for v2 `payloads` holds the
    segment dicts and `ends` are exclusive.  Cached per file path; DataLoader
    workers each keep their own cache after fork.
    """
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    segments = payload.get("segments", [])
    starts = tuple(int(s["start"]) for s in segments)
    ends = tuple(int(s["end"]) for s in segments)
    if segments and "reason" in segments[0]:
        return REASON_INDEX_LEGACY, starts, ends, tuple(str(s["reason"]) for s in segments)
    return REASON_INDEX_V2, starts, ends, tuple(segments)

class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        val_split_level: str = "episode",
        global_sample_stride=1,
        sample_index_stride: int = 1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", "robotwin", or None
        # RoboTwin camera geometry. `robotwin_camera_mode` + `_geometry` are the
        # single source of truth (see camera_layout.py); `robotwin_camera_layout`
        # is the deprecated name kept for old configs and is only consulted when
        # no geometry is given.
        robotwin_camera_mode: str = "concat",
        robotwin_camera_geometry=None,
        robotwin_decode_hw=None,
        robotwin_camera_layout: Optional[str] = None,
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
        require_text_cache: bool = True,
        qwen_text_cache_dir: Optional[str] = None,
        qwen_context_len: int = 128,
        qwen_text_cache_format: str = "qwen2_5_vl",
        endpoint_frames_only: bool = False,
        nonidle_filter_path: Optional[str] = None,
        # "legacy" reproduces the destructive filter (excluded frames become
        # unloadable, not merely un-sampled); "anchor" reads `anchor_episodes`
        # and keeps every raw frame reachable.  See lerobot_dataset.py's
        # `nonidle_mode` docstring and docs/robodojo_reason_sft_v1.md S1.1.
        nonidle_mode: str = "legacy",
        reason_annotations_dir: Optional[str] = None,
        # Emit `episode_index` / `frame_index` even with no reason annotations.
        # Any sidecar keyed on the raw frame needs them -- the primitive action
        # labels are, and gating that on an unrelated feature would mean either
        # configuring reason annotations that are never read, or guessing the
        # join positionally, which is the failure the wrapper refuses to make.
        emit_index_keys: bool = False,
        reason_index_fields: Optional[Sequence[str]] = None,
        # 0 = do not emit candidate boxes at all, which is what every corpus
        # before index_v3 needs: `grounding_negatives_scene` does not exist
        # there and every sample would carry K zero rows for nothing.
        grounding_negatives_k: int = 0,
        # Fraction of TRAINING samples turned into perception-only samples:
        # geometrically augmented, grounding labels moved with the pixels, and
        # action/video losses masked off. 0.0 reproduces the old behaviour
        # exactly -- no crop is ever sampled and no sample is masked.
        perception_only_ratio: float = 0.0,
        perception_crop_scale: Sequence[float] = (0.5, 0.95),
        profile_getitem: bool = False,
        condition_frame_augmentation: Optional[dict] = None,
        video_augmentation: Optional[dict] = None,
        appearance_augmentation: Optional[dict] = None,
        paste_augmentation: Optional[dict] = None,
        instruction_paraphrases: Optional[str] = None,
        paraphrase_prob: float = 0.5,
        history_keyframes: Optional[dict] = None,
        hetero_bridge: Optional[dict] = None,
        lerobot_meta_cache: Optional[str] = None,
        arrow_cache_dir: Optional[str] = None,
        lerobot_backend: str = "v2",
        lerobot_v3_init_num_workers: int = 1,
        lerobot_v3_index_cache: Optional[str] = None,
        lerobot_v3_video_backend: Optional[str] = None,
        lerobot_tolerance_s: Optional[float] = None,
        episode_index_filter: Optional[dict] = None,
        slow_getitem_log_sec: float = 0.0,
    ):
        image_obs_indices = [0, num_frames - 1] if endpoint_frames_only else None
        self.slow_getitem_log_sec = float(
            os.environ.get("IMAGEWAM_SLOW_GETITEM_LOG_SEC", slow_getitem_log_sec)
        )
        effective_profile_getitem = bool(profile_getitem) or self.slow_getitem_log_sec > 0.0
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=OmegaConf.to_container(shape_meta, resolve=True),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            val_split_level=val_split_level,
            global_sample_stride=global_sample_stride,
            sample_index_stride=sample_index_stride,
            image_obs_indices=image_obs_indices,
            nonidle_filter_path=nonidle_filter_path,
            nonidle_mode=nonidle_mode,
            profile_getitem=effective_profile_getitem,
            hetero_bridge=OmegaConf.to_container(hetero_bridge, resolve=True) if isinstance(hetero_bridge, DictConfig) else hetero_bridge,
            lerobot_meta_cache=lerobot_meta_cache,
            arrow_cache_dir=arrow_cache_dir,
            lerobot_backend=lerobot_backend,
            lerobot_v3_init_num_workers=lerobot_v3_init_num_workers,
            lerobot_v3_index_cache=lerobot_v3_index_cache,
            lerobot_v3_video_backend=lerobot_v3_video_backend,
            lerobot_tolerance_s=lerobot_tolerance_s,
            episode_index_filter=OmegaConf.to_container(episode_index_filter, resolve=True) if isinstance(episode_index_filter, DictConfig) else episode_index_filter,
        )
    
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        
        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        if robotwin_camera_geometry is None and robotwin_camera_layout is None:
            robotwin_camera_layout = "compact_288x256"
        self.camera_layout = CameraLayout.from_config(
            mode=robotwin_camera_mode,
            geometry=_to_plain(robotwin_camera_geometry),
            decode_hw=_to_plain(robotwin_decode_hw),
            legacy_name=robotwin_camera_layout,
        )
        self.robotwin_camera_layout = robotwin_camera_layout
        if self.concat_multi_camera == "robotwin":
            logger.info("RoboTwin camera geometry: %s", self.camera_layout.describe())
        self.override_instruction = override_instruction
        self.require_text_cache = bool(require_text_cache)
        self.qwen_text_cache_dir = qwen_text_cache_dir
        self.qwen_context_len = int(qwen_context_len)
        self.qwen_text_cache_format = str(qwen_text_cache_format)
        self.endpoint_frames_only = bool(endpoint_frames_only)
        self.reason_annotations_dir = reason_annotations_dir
        self.emit_index_keys = bool(emit_index_keys)
        self.grounding_negatives_k = int(grounding_negatives_k or 0)
        # Kept on the wrapper as well as passed down: `_sample_perception_crop`
        # has to refuse on the val split, and the flag otherwise lives only on
        # `self.lerobot_dataset`. The reason tests build this class with
        # `object.__new__` and set the attribute by hand, so a missing
        # assignment here is invisible to them -- it took a real loader run to
        # surface.
        self.is_training_set = bool(is_training_set)
        self.perception_only_ratio = float(perception_only_ratio or 0.0)
        self.perception_crop_scale = tuple(
            float(v) for v in (perception_crop_scale or (0.5, 0.95)))
        if self.perception_only_ratio > 0.0 and self.grounding_negatives_k <= 0:
            logger.info(
                "perception_only_ratio=%.2f with grounding_negatives_k=0: the "
                "crop will move `grounding` but there are no candidate boxes "
                "to move with it. That is a valid configuration, just a "
                "narrower one than index_v3 supports.",
                self.perception_only_ratio)
        # Which index fields become `reason_<name>` keys in the batch. Config,
        # not a literal: the v4 index adds `delta` and turns `phase` into a
        # genuinely supervised field, and the model picks what it trains on via
        # `model.reason_fields`. Those two lists have to move together without
        # editing this file -- a field the model asks for and the dataset does
        # not emit already fails loudly in `_check_reason_index`, which is the
        # right failure but a needless one when the fix would be a code change.
        self.reason_index_fields = tuple(
            str(f) for f in (self._REASON_DEFAULT_FIELDS
                             if reason_index_fields is None else reason_index_fields))
        seen = set()
        for f in self.reason_index_fields:
            if f in seen:
                raise ValueError(f"duplicate entry {f!r} in reason_index_fields")
            # Compare in the EMITTED namespace: fields are bare names here but
            # reach the batch as `reason_<name>` (see the `out[f"reason_{name}"]`
            # below), while the infra keys already carry the prefix.  Testing
            # the bare name never matched, so the guard was dead and a field
            # called `text` would have silently overwritten `reason_text`.
            if f"reason_{f}" in self._REASON_INFRA:
                raise ValueError(
                    f"reason_index_fields may not name {f!r}: it would collide "
                    f"with the infrastructure key 'reason_{f}'. Those keys "
                    f"({sorted(self._REASON_INFRA)}) are emitted unconditionally "
                    "and are not per-field annotations.")
            seen.add(f)
        self.profile_getitem = effective_profile_getitem
        augmentation_cfg = video_augmentation if video_augmentation is not None else condition_frame_augmentation
        if augmentation_cfg is not None and is_training_set:
            # Hydra's instantiate(..., recursive=True) may have already built nested
            # _target_ configs; do not call instantiate() on an nn.Module twice.
            if isinstance(augmentation_cfg, torch.nn.Module):
                self.video_augmentation = augmentation_cfg
            else:
                self.video_augmentation = instantiate(augmentation_cfg)
        else:
            self.video_augmentation = None

        # P3.5.  Kept separate from `video_augmentation` rather than folded in:
        # it needs the episode index (the plan is per-episode), it must run
        # first, and the trainer disables `video_augmentation` on the val set --
        # which is also the right behaviour here, so it is set to None the same
        # way by name.
        if paste_augmentation is not None:
            if isinstance(paste_augmentation, torch.nn.Module):
                self.paste_augmentation = paste_augmentation
            else:
                self.paste_augmentation = instantiate(paste_augmentation)
        else:
            self.paste_augmentation = None

        # Appearance-only randomization, applied AFTER each camera is resized to
        # its tile (see the tiling block in `_get`).  Kept as a second slot
        # rather than folded into `video_augmentation` because it is applied at a
        # different point in the pipeline, and the point matters: the three
        # RoboTwin tiles come out of the resize at different scales (192x256 and
        # 96x128 out of the same 240x320 camera frame), so a noise std or a blur
        # kernel added before the resize means something different in every view.
        # Applied after it, one quoted number is one number in pixels.
        if appearance_augmentation is not None and is_training_set:
            if isinstance(appearance_augmentation, torch.nn.Module):
                self.appearance_augmentation = appearance_augmentation
            else:
                self.appearance_augmentation = instantiate(appearance_augmentation)
        else:
            self.appearance_augmentation = None
        if self.appearance_augmentation is not None:
            # It is consulted only inside the `robotwin` tiling block; any other
            # camera mode would silently train without it.
            if self.concat_multi_camera != "robotwin":
                raise ValueError(
                    "appearance_augmentation is applied per RoboTwin camera tile and needs "
                    f"concat_multi_camera='robotwin', got {self.concat_multi_camera!r}.")
            hk_enabled = history_keyframes is not None and bool(
                history_keyframes.get("enabled", True) if hasattr(history_keyframes, "get")
                else getattr(history_keyframes, "enabled", True))
            if hk_enabled:
                raise ValueError(
                    "appearance_augmentation does not reach the keyframe history, so history "
                    "frames would stay clean while the observation is randomized. Wire it "
                    "through the history path before combining the two.")

        # S8.7 rolling keyframe history.
        if history_keyframes is not None:
            from .history_keyframes import KeyframeHistory

            self.history = (history_keyframes
                            if isinstance(history_keyframes, KeyframeHistory)
                            else instantiate(history_keyframes))
            # `enabled: false` must collapse to the SAME state as "not
            # configured": a disabled object left in place would still make
            # `__getitem__` emit `history_frames`/`history_len`, and the model
            # rejects a batch carrying history it was not built for.  One
            # off-switch, one code path.
            if not self.history.enabled:
                self.history = None
        else:
            self.history = None

        # P3.8 instruction paraphrasing.  `_random` is scored on wordings the
        # training split never contains, so this is the cheapest diversity axis
        # available.  The paraphrases are generated and semantically verified
        # OFFLINE by `paraphrase_robodojo_instructions.py`; this only picks one.
        self.paraphrase_prob = float(paraphrase_prob)
        self._paraphrases: Optional[Dict[str, List[str]]] = None
        if instruction_paraphrases:
            # A hard error, not a warning.  With a text cache the instruction IS
            # the cache key -- flux2 keeps exactly one .pt per task string -- so
            # a paraphrase either misses the cache or silently resolves to the
            # wrong vector.  Paraphrasing is for the SenseNova path, which
            # tokenises the text for real.
            if self.require_text_cache or self.qwen_text_cache_dir is not None:
                raise ValueError(
                    "instruction_paraphrases cannot be combined with a text "
                    "cache: the instruction is the cache key, so a paraphrase "
                    "would not resolve. Disable one of them."
                )
            with open(instruction_paraphrases, encoding="utf-8") as fh:
                blob = json.load(fh)
            pool = blob.get("paraphrases", blob)
            self._paraphrases = {k: [str(x) for x in v if str(x).strip()]
                                 for k, v in pool.items()}
            n_alt = sum(len(v) for v in self._paraphrases.values())
            empty = sum(1 for v in self._paraphrases.values() if not v)
            logger.info(
                "instruction paraphrasing: %d tasks, %d alternatives, %d with "
                "none (p=%.2f)", len(self._paraphrases), n_alt, empty,
                self.paraphrase_prob,
            )

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)

        # Per-worker periodic memory reclaim. Each __getitem__ leaves behind
        # small Python allocations (HF row dicts, list comprehensions,
        # pyav-decoded buffers, ...) that pile up as free chunks in the
        # worker's glibc arena. glibc only auto-trims when the free
        # top-of-heap exceeds M_TRIM_THRESHOLD (128 KB by default), so RSS
        # tends to ratchet up between auto-trims. Setting
        # IMAGEWAM_MEM_TRIM_EVERY=N forces gc.collect() + malloc_trim(0) every
        # N samples per worker (50-200 is a reasonable starting point).
        self._mem_trim = PeriodicTrim(
            every=int(os.environ.get("IMAGEWAM_MEM_TRIM_EVERY", "0")),
            do_gc=os.environ.get("IMAGEWAM_MEM_TRIM_GC", "1") != "0",
        )

    def __len__(self):
        return len(self.lerobot_dataset)

    def _get(self, idx):
        sample_idx = idx
        sample = None
        profile = {} if self.profile_getitem else None
        t0 = time.perf_counter()

        def _mark(name: str):
            nonlocal t0
            if profile is None:
                return
            now = time.perf_counter()
            profile[f"robot.{name}"] = now - t0
            t0 = now

        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]
            if profile is not None and "_profile" in sample:
                profile.update(sample["_profile"])
            _mark("lerobot_dataset_get")

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))
        _mark("padding_retry")

        image_is_pad = sample["image_is_pad"]

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            if not self.endpoint_frames_only:
                video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            if not self.endpoint_frames_only:
                video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape
        if not self.endpoint_frames_only:
            image_is_pad = image_is_pad[self.video_sample_indices]
        _mark("video_select")

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        # Paste BEFORE the photometric pass so distractors take the same
        # brightness/gamma/noise as the scene; an untouched cut-out on a
        # jittered background is a giveaway the model can key on.  Applied to
        # the whole clip, so observation frames and generation targets are
        # pasted together (S5.4 constraint 2).
        if self.paste_augmentation is not None:
            video = self.paste_augmentation(video, sample.get("episode_index"))
        # Read HERE, ahead of the augmentations, for two reasons that pull the
        # same way: sampling a crop that CONTAINS the object needs the box, and
        # the crop then has to rewrite that very annotation. Reading it twice
        # would be nearly free (`_load_reason_index` is lru_cached) but would
        # leave two dicts that could disagree.
        reason_ann = (self._get_reason_annotation(sample)
                      if self.reason_annotations_dir is not None else None)
        # Geometric BEFORE photometric, and after paste: a pasted distractor
        # has to be cropped along with the scene it was pasted into, and both
        # then take the same brightness/gamma/noise.
        perception_crop = self._sample_perception_crop(reason_ann)
        if perception_crop is not None:
            video = perception_crop.apply(video)
            self._apply_crop_to_reason(reason_ann, perception_crop)
        if self.video_augmentation is not None:
            video = self.video_augmentation(video)

        # Rolling pooled-keyframe history (S8.7).  Loaded HERE so it can receive
        # the same augmentations as the observation:
        #   * paste -- the plan is per-episode and STATIC, so a history frame
        #     gets the identical distractors at the identical pixels.  Skip it
        #     and the distractors pop into existence between the history and the
        #     observation, contradicting the very world model the generation
        #     branch is being trained on.
        #   * photometric -- as its own stream, which is what every camera
        #     already gets (`VideoAugmentation.forward` re-samples per camera).
        #   * normalize -- LAST, mirroring the observation path exactly.  The
        #     observation leaves this method in [-1, 1] (`normalize_transform`,
        #     mean/std 0.5, applied per view below), which is the range
        #     `_normalize_image` in the backbone undoes.  History frames are
        #     cached as pixels and so start at [0, 1]; the augmentations above
        #     are written for that range, so the conversion belongs after them,
        #     not in the loader.
        hist, hist_len = None, 0
        if self.history is not None:
            hist = self.history.load(sample.get("episode_index"),
                                     sample.get("frame_index"))
            if hist is not None:
                if self.paste_augmentation is not None:
                    hist = self.paste_augmentation(
                        hist.unsqueeze(0), sample.get("episode_index")).squeeze(0)
                if perception_crop is not None:
                    # Same crop as the observation. Skipping it would have the
                    # scene jump between the history frames and the current
                    # one, which is a contradiction the generation branch is
                    # explicitly trained not to expect (S8.7).
                    hist = perception_crop.apply(hist)
                if self.video_augmentation is not None:
                    hist = self.video_augmentation(hist)
                hist = self.normalize_transform(hist)  # [k, 3, H, W], [-1, 1]
                hist_len = int(hist.shape[0])

        video_views = None
        if self.concat_multi_camera == "robotwin":
            layout = self.camera_layout
            if num_cameras != layout.num_cameras:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly "
                    f"{layout.num_cameras} cameras, got {num_cameras}"
                )
            cams = [
                transforms_F.resize(
                    video[i],
                    size=size,
                    interpolation=transforms_F.InterpolationMode.BILINEAR,
                    antialias=True,
                )
                for i, size in enumerate(layout.sizes_hw())
            ]
            if self.appearance_augmentation is not None:
                # One call for the whole sample: the 0.8 gate is drawn once and
                # every view gets its own parameters (`augment_views`).  Calling
                # the module once per view instead would move that gate onto each
                # view, i.e. 0.8**num_cameras of samples fully augmented.
                # (`hist` above is NOT routed through this: C2R has no history.)
                cams = self.appearance_augmentation.augment_views(cams)
            if layout.mode == MODE_SEPARATE:
                # Each camera stays its own image; sizes may differ per camera,
                # so the views are kept as a list rather than stacked. The
                # backbone consumes them as separate images (own `t` slot, own
                # (h, w) origin) -- SenseNova-U1's native encoding.
                video_views = [
                    self.normalize_transform(cam).permute(1, 0, 2, 3)  # [C, T, h, w]
                    for cam in cams
                ]
                video = None
            else:
                bottom = torch.cat([cams[1], cams[2]], dim=-1)
                video = torch.cat([cams[0], bottom], dim=-2)
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        # final resize and normalization (separate mode already normalized each
        # view above; there is no single canvas to resize/crop)
        if video_views is None:
            video = self.resize_transform(video)
            video = self.crop_transform(video)
            video = self.normalize_transform(video)  # [T_video, C, H, W]
            video = video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]
        _mark("image_postprocess")

        # Proxy (from lerobot): 
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
        video_ref = video if video_views is None else video_views[0]
        if video_ref.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video_ref.shape)}")
        expected_video_transitions = (self.num_frames - 1) // self.action_video_freq_ratio
        if self.endpoint_frames_only:
            expected_video_transitions = max(expected_video_transitions, 1)
        else:
            expected_video_transitions = video_ref.shape[1] - 1
        if action.shape[0] % expected_video_transitions != 0:
            raise ValueError(
                f"`action` horizon must be divisible by video transitions, got {action.shape[0]} and {expected_video_transitions}"
            )

        task = sample["instruction"]

        # P3.8.  ONE draw per sample, and here rather than anywhere downstream,
        # so every consumer sees the same wording: `prompt` and `instruction`
        # below are the same string, and a second draw would make them differ.
        if self._paraphrases is not None:
            task = self._sample_paraphrase(task)

        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        data = {
            # concat mode: [C, T, H, W]. separate mode: `video` is the head view
            # (so single-view consumers still work) and `video_views` carries
            # every camera, which is what the multi-view backbone reads.
            "video": video if video_views is None else video_views[0],
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "instruction": instruction,

            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        if video_views is not None:
            data["video_views"] = video_views
        if self.history is not None:
            # Padded to a fixed slot count so torch's default collate still
            # stacks it; `history_len` carries the real, VARIABLE length and the
            # model slices by it.  Padding is never shown to the model.
            # Emitted only when history is configured, so a run without it has
            # a batch identical to before.
            data["history_frames"] = self._pad_history(hist)
            data["history_len"] = hist_len
        if "action_dim_is_pad" in sample:
            data["action_dim_is_pad"] = sample["action_dim_is_pad"]
        if "proprio_dim_is_pad" in sample:
            data["proprio_dim_is_pad"] = sample["proprio_dim_is_pad"]
        if "embodiment" in sample:
            data["embodiment"] = sample["embodiment"]
        if self.reason_annotations_dir is not None or self.emit_index_keys:
            # Carry the anchor's identity into the batch alongside the labels it
            # produced.  The reason lookup keys on these two numbers, and the
            # nonidle filter maintains a raw-index <-> kept-rank remapping right
            # next to them: if `frame_index` were ever the filtered rank, every
            # segment lookup would be off by the number of dropped frames and
            # the labels would come out plausible and wrong -- invisible in the
            # loss curve, because a wrong-but-fluent subtask trains just as
            # smoothly as a right one.  Without these in the batch there is no
            # way to check that from the training side at all.
            # Optional, exactly as the lookup below treats them: a backend that
            # does not supply them already yields the empty annotation, and
            # crashing here would turn a degraded case into a dead one.
            if sample.get("episode_index") is not None:
                data["episode_index"] = int(sample["episode_index"])
            if sample.get("frame_index") is not None:
                data["frame_index"] = int(sample["frame_index"])
        if self.reason_annotations_dir is not None:
            data.update(reason_ann if reason_ann is not None
                        else self._get_reason_annotation(sample))
        # Always present, whatever the config: `default_collate` reads the key
        # set off batch[0], so a key that appears only on augmented samples is
        # a crash that waits for the first mixed batch.
        data["perception_only"] = float(perception_crop is not None)
        if self.require_text_cache:
            context, context_mask = self._get_cached_text_context(instruction)
            # NOTE: to keep consistent with wan2.2's behavior
            context[~context_mask] = 0.0
            context_mask = torch.ones_like(context_mask)
            data["context"] = context
            data["context_mask"] = context_mask
        if self.qwen_text_cache_dir is not None:
            text_hidden_states, text_attention_mask = self._get_cached_qwen_context(instruction)
            data["text_hidden_states"] = text_hidden_states
            data["text_attention_mask"] = text_attention_mask
        _mark("qwen_cache")
        if profile is not None:
            data["_profile"] = profile
        # 路由标记: expert 的 training_loss 据此分流动作/caption 两条前向路径。
        data["sample_kind"] = "action"
        return data

    # Emitted with a `reason_` prefix as FLAT keys rather than a nested dict:
    # torch's default collate then keeps the strings as plain lists and the
    # ints as a tensor, with no custom collate_fn anywhere in the stack.
    # EVERY return path of `_get_reason_annotation` must carry EXACTLY these
    # keys.  `default_collate` reads the key set off batch[0] and indexes it
    # into every other sample, so a dict whose shape depends on the data is a
    # delayed crash: it survives until one batch happens to mix two shapes.
    # That is what killed job 358 after 17760 steps -- see the guard at the
    # end of `_get_reason_annotation`.
    #
    # `reason_text` is the legacy (v0/v1) payload and stays in the contract
    # even though v2 never fills it: dropping it from the empty dict is
    # precisely what made the shapes disjoint.
    # `reason_index_kind` replaces the discriminator that used to be implicit
    # in the key set.  S13.0c distinguished a legacy index from a v2 one by
    # "the per-field keys are absent" -- which stopped working the moment every
    # path was made to carry every key.  An absence is a fragile signal anyway:
    # it cannot tell "legacy index" from "no index at all".  Say it outright.
    #
    # `_REASON_INFRA` is emitted whatever `reason_index_fields` says, because
    # none of it is a per-field annotation: `reason_index_kind` is the format
    # discriminator the model's fail-fast reads, `reason_text` is the legacy
    # v0/v1 payload, and `reason_presence` is DERIVED from the grounding label
    # rather than read out of a field.
    # Candidate boxes for the grounding discrimination loss (P3.6).  Two
    # tensors rather than a list, and a FIXED K, because `default_collate`
    # reads the key set and the shapes off batch[0]: a per-sample-length list
    # of boxes survives until one batch mixes two lengths, which is the exact
    # failure mode the comment above records for job 358.
    #
    # `reason_neg_boxes` is [K, 4] normalised xyxy, zero-padded;
    # `reason_neg_mask` is [K] with 1 on the real ones.  An all-zero mask means
    # "this sample supervises no discrimination", which is a real outcome
    # (16% of segments have no other tracked object in frame) and must be
    # skipped by the loss rather than trained as K empty boxes.
    _REASON_NEG_KEYS = ("reason_neg_boxes", "reason_neg_mask")

    _REASON_INFRA = {
        "reason_index_kind": "",  # "" = no index resolved, else legacy | v2
        "reason_text": "",
        "reason_presence": -100,
        # The rendered host context (plan + memory) for this frame's segment.
        # Infrastructure rather than a field: it is prefix INPUT, never a CE
        # target, so it must not be selectable through `reason_index_fields`
        # -- listing it there would make it supervised, which is the one thing
        # it must never be.  Empty unless the index carries `host_ctx_text`.
        "reason_host_ctx": "",
    }
    # The v3 field set, and the default when nothing is configured.  The v4
    # index adds "delta"; pass `reason_index_fields` to pick it up rather than
    # editing this tuple, so a config can move the dataset and the model's
    # `reason_fields` together.
    _REASON_DEFAULT_FIELDS = ("grounding", "subtask", "phase", "task_key")
    _REASON_EMPTY = {
        **_REASON_INFRA,
        **{f"reason_{_f}": "" for _f in _REASON_DEFAULT_FIELDS},
    }

    def _pad_history(self, hist) -> torch.Tensor:
        """[max_frames, 3, H, W]; real frames first, zeros after.

        The cached keyframes are already at the head view's final size, so no
        resize happens here -- resizing them would break the one property the
        whole design rests on: a history frame is byte-for-byte the observation
        it used to be (S8.7.3).
        """
        h, w = self.history.view_hw
        n = self.history.max_frames
        out = torch.zeros(n, 3, int(h), int(w), dtype=torch.float32)
        if hist is not None and hist.shape[0]:
            k = min(int(hist.shape[0]), n)
            if tuple(hist.shape[-2:]) != (int(h), int(w)):
                raise ValueError(
                    f"history frame size {tuple(hist.shape[-2:])} != cached "
                    f"view_hw {(h, w)}; the cache and the head view disagree"
                )
            out[:k] = hist[-k:]
        return out

    def _sample_paraphrase(self, task: str) -> str:
        """Swap the instruction for a verified paraphrase, sometimes.

        The ORIGINAL keeps most of the mass on purpose: evaluation issues the
        canonical wording, so training must not drift off it.  This widens the
        distribution around that wording rather than replacing it.

        Unknown task, empty pool (`organize_table` has no usable paraphrase --
        every candidate changed the task and the verifier dropped it), or the
        coin coming up tails all return the original.
        """
        alts = self._paraphrases.get(task)
        if not alts or random.random() >= self.paraphrase_prob:
            return task
        return random.choice(alts)

    def _sample_perception_crop(self, reason_ann):
        """A crop for a perception-only sample, or None for an ordinary one.

        Perception-only samples exist because of a conflict that has no other
        resolution: a geometric crop is the only thing that breaks the
        (object name -> box) lookup grounding currently relies on, and a crop
        with the joint actions left unchanged teaches the ACTION head that the
        object's image position does not matter -- which for an open-loop
        16-step chunk is exactly backwards.  So the crop is applied, the
        grounding labels move with it, and `perception_only` tells
        `_forward_losses` to zero this sample's action and video terms.  The
        action branch never sees a frame whose label it would have to unlearn.

        Not seeded from the index: the decision has to vary across epochs, or
        the same frames would be permanently withheld from the action head.
        DataLoader workers reseed `random` per epoch, which is what every other
        augmentation in this loader already relies on.
        """
        if not self.is_training_set or self.perception_only_ratio <= 0.0:
            return None
        if reason_ann is None or random.random() >= self.perception_only_ratio:
            return None
        obj, dst, _ = grounding_text.parse(reason_ann.get("reason_grounding") or "")
        anchor = obj
        if anchor is None and dst is not None:
            # `dst`-only segments are 12.7% of the grounded ones. A degenerate
            # box round the point keeps the crop from cropping the one fact
            # this segment has.
            anchor = [dst[0], dst[1], dst[0], dst[1]]
        return GroundingCrop.sample_containing(
            anchor, random, scale=self.perception_crop_scale)

    def _apply_crop_to_reason(self, reason_ann: dict, crop) -> None:
        """Move every geometric label into the cropped frame, in place."""
        obj, dst, na = grounding_text.parse(reason_ann.get("reason_grounding") or "")
        if obj is not None:
            obj = crop.map_box(obj)
        if dst is not None:
            dst = crop.map_point(dst)
        # A crop that removed both facts leaves nothing true to say. Blanking
        # the field is the honest outcome -- the model omits an unsupervised
        # line from the CoT entirely, so this costs a label rather than
        # inventing one. It must NOT become `obj n/a`, which is a supervised
        # claim that no target is in view.
        reason_ann["reason_grounding"] = grounding_text.render(obj, dst, na)
        boxes = reason_ann.get("reason_neg_boxes")
        mask = reason_ann.get("reason_neg_mask")
        if boxes is None or mask is None:
            return
        for i in range(int(boxes.shape[0])):
            if float(mask[i]) <= 0.0:
                continue
            nb = crop.map_box([float(v) for v in boxes[i]])
            if nb is None:
                mask[i] = 0.0
                boxes[i] = 0.0
            else:
                boxes[i] = torch.tensor(nb, dtype=boxes.dtype)

    def _get_reason_annotation(self, sample) -> dict:
        """Per-field reason annotation for the sample's anchor frame.

        Reads `{reason_annotations_dir}/ep{episode_index:06d}.json` and
        binary-searches the segment containing `frame_index` (the first frame
        of the sample window).  Missing files or out-of-range frames yield the
        empty annotation with a debug log (kept quiet on purpose).

        Segments are disjoint by construction -- verified across the whole v2
        corpus, including the 9302 dual-arm episodes -- so a frame maps to at
        most one segment and there is no "which arm" ambiguity to resolve here.
        """
        empty = self._reason_empty_dict()
        episode_index = sample.get("episode_index")
        frame_index = sample.get("frame_index")
        if episode_index is None or frame_index is None:
            logger.debug("reason lookup skipped: sample has no episode_index/frame_index")
            return empty
        episode_index = int(episode_index)
        frame_index = int(frame_index)
        path = os.path.join(self.reason_annotations_dir, f"ep{episode_index:06d}.json")
        index = _load_reason_index(path)
        if index is None:
            logger.debug("reason index missing for episode %d (%s)", episode_index, path)
            return empty
        kind, starts, ends, payloads = index
        seg = bisect.bisect_right(starts, frame_index) - 1
        # legacy `end` is inclusive, v2 `end` is exclusive.
        in_range = seg >= 0 and (
            frame_index <= ends[seg] if kind == REASON_INDEX_LEGACY else frame_index < ends[seg]
        )
        if not in_range:
            logger.debug(
                "frame %d outside reason segments for episode %d", frame_index, episode_index
            )
            return empty
        if kind == REASON_INDEX_LEGACY:
            # Fill in, do not replace: returning the bare `{"reason_text": ...}`
            # gave this path a key set disjoint from `empty`, so a batch that
            # mixed an in-segment frame with an out-of-segment one raised
            # KeyError inside the collate.
            return self._reason_checked({
                **empty,
                "reason_text": payloads[seg],
                "reason_index_kind": REASON_INDEX_LEGACY,
            })
        s = payloads[seg]
        # An unsupervised field is emitted as "" and the model OMITS its line
        # from the CoT target: no ground truth means no gradient and no
        # invented tokens for the later lines to condition on.  `n/a` is the
        # opposite case -- a real, supervised answer -- and arrives here as the
        # literal string.
        #
        # One rule for every field, read off `<name>_sup` with a default of
        # True.  That default is what keeps a v3 index working unchanged: it
        # carries `grounding_sup` and `subtask_sup` but nothing for `phase` or
        # `task_key`, which were metadata there and are emitted raw, exactly as
        # the hand-written version did.  v4 carries `phase_sup`/`delta_sup` and
        # they are honoured by the same line.
        out = {**empty, "reason_index_kind": REASON_INDEX_V2}
        out["reason_host_ctx"] = str(s.get("host_ctx_text") or "")
        for name in self._reason_fields():
            val = s.get(name)
            if not s.get(f"{name}_sup", True):
                val = ""
            val = "" if val is None else val
            if not isinstance(val, str):
                # default_collate turns a list of strings into a list and a list
                # of numbers into a tensor; a field that is sometimes one and
                # sometimes the other (a null `delta_cm`, say) only explodes
                # once a batch happens to mix them.  Refuse it here instead.
                raise TypeError(
                    f"reason field {name!r} is {type(val).__name__}, not str "
                    f"(value {val!r}). Only string-valued index fields can be "
                    "collated; numeric side-channels like `delta_cm` are for "
                    "analysis, not for `reason_index_fields`."
                )
            out[f"reason_{name}"] = val
        # presence: 1 = a target is in view, 0 = genuinely none ("n/a"),
        # -100 = we could not label it, so the head must not be trained.
        label = s.get("label")
        out["reason_presence"] = (
            1 if (s.get("grounding_sup") and label == "box")
            else 0 if (s.get("grounding_sup") and label == "na")
            else -100
        )
        k = int(getattr(self, "grounding_negatives_k", 0) or 0)
        if k > 0:
            # `_scene`, never `_paste`: the paste boxes are where the paste
            # augmentation WOULD put a distractor, so they describe the pixels
            # only when it is enabled. Reading them unconditionally would
            # supervise "this empty table is not the referent".
            raw = s.get("grounding_negatives_scene") or []
            boxes = out["reason_neg_boxes"]
            mask = out["reason_neg_mask"]
            for i, b in enumerate(raw[:k]):
                if isinstance(b, (list, tuple)) and len(b) == 4:
                    boxes[i] = torch.tensor([float(v) for v in b])
                    mask[i] = 1.0
        return self._reason_checked(out)

    def _reason_empty_dict(self) -> dict:
        """The exact flat key set this dataset emits, all values empty.

        Derived rather than stored so that an instance built with `__new__`
        (which every reason test does, to avoid touching the video files) still
        answers with the default v3 field set instead of an AttributeError.
        """
        k = int(getattr(self, "grounding_negatives_k", 0) or 0)
        out = {**self._REASON_INFRA,
               **{f"reason_{f}": "" for f in self._reason_fields()}}
        if k > 0:
            # Built here, not stored on the class: a tensor in `_REASON_INFRA`
            # would be one object shared by every sample in the process.
            out["reason_neg_boxes"] = torch.zeros(k, 4, dtype=torch.float32)
            out["reason_neg_mask"] = torch.zeros(k, dtype=torch.float32)
        return out

    def _reason_fields(self) -> Sequence[str]:
        """Configured index fields, falling back to the v3 default set.

        The fallback is not defensive padding: every reason test builds the
        dataset with `object.__new__` to avoid touching video files, so __init__
        never runs and the attribute genuinely is absent.  Reading it directly
        turns those tests into an AttributeError that says nothing about what
        they were checking.
        """
        return getattr(self, "reason_index_fields", None) or self._REASON_DEFAULT_FIELDS

    def _reason_checked(self, out: dict) -> dict:
        """Fail here, on one sample, rather than later inside the collate.

        A shape mismatch caught in `default_collate` reports the missing key
        with no episode, no frame and no index format -- and only once some
        batch happens to straddle two shapes, which took job 358 an hour and
        twenty minutes and 32 ranks to hit.  Checking every return makes it
        deterministic and local.
        """
        expected = self._reason_empty_dict()
        if out.keys() != expected.keys():
            missing = sorted(expected.keys() - out.keys())
            extra = sorted(out.keys() - expected.keys())
            raise KeyError(
                f"reason annotation has the wrong shape: missing={missing} "
                f"extra={extra}. Every return path must carry exactly "
                f"{sorted(expected)} -- an inconsistent key set only fails once "
                "a batch mixes two of them. If this names a field you just "
                "added, add it to `reason_index_fields` too."
            )
        return out

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/omnigen2/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def _get_cached_qwen_context(self, prompt: str):
        if self.qwen_text_cache_dir is None:
            raise ValueError("qwen_text_cache_dir is not set.")
        cache_dir = self.qwen_text_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        suffix_by_format = {
            "qwen2_5_vl": "qwen2_5_vl",
            "qwen3_flux2": "qwen3_flux2",
        }
        if self.qwen_text_cache_format not in suffix_by_format:
            raise ValueError(
                f"Unsupported qwen_text_cache_format={self.qwen_text_cache_format!r}; "
                "expected 'qwen2_5_vl' or 'qwen3_flux2'."
            )
        suffix = suffix_by_format[self.qwen_text_cache_format]
        cache_path = os.path.join(cache_dir, f"{hashed}.{suffix}_len{self.qwen_context_len}.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing Qwen text embedding cache: {cache_path}. "
                "Use qwen_text_cache_format='qwen2_5_vl' with scripts/omnigen2/precompute_qwen_embeds.py, "
                "or qwen_text_cache_format='qwen3_flux2' with scripts/flux2/precompute_flux2_qwen3_embeds.py."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["text_hidden_states"]
        context_mask = payload["text_attention_mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `text_hidden_states` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `text_attention_mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.qwen_context_len:
            raise ValueError(
                f"Cached qwen_context_len mismatch: expected {self.qwen_context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.qwen_context_len:
            raise ValueError(
                f"Cached qwen mask length mismatch: expected {self.qwen_context_len}, got {context_mask.shape[0]} in {cache_path}"
            )
        return context, context_mask

    def __getitem__(self, idx):
        t0 = time.perf_counter()
        try:
            data = self._get(idx)
        except Exception as e:
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        elapsed = time.perf_counter() - t0
        if self.slow_getitem_log_sec > 0.0 and elapsed >= self.slow_getitem_log_sec:
            profile = data.get("_profile", {})
            slow_parts = []
            if isinstance(profile, dict):
                time_profile = []
                counter_profile = []
                for key, value in profile.items():
                    if not isinstance(value, (int, float)):
                        continue
                    row = (key, float(value))
                    if (
                        key.endswith(".calls")
                        or key.endswith(".requested_frames")
                        or key.endswith(".frame_span")
                        or key.endswith(".max_frame_index")
                        or key.endswith(".frame_span_per_call_max")
                        or key.endswith(".max_frame_index_per_call_max")
                        or key.endswith(".frames_decoded")
                        or key.endswith(".pyav_eof_fallbacks")
                    ):
                        counter_profile.append(row)
                    else:
                        time_profile.append(row)
                for key, value in sorted(time_profile, key=lambda item: item[1], reverse=True)[:12]:
                    slow_parts.append(f"{key}={value:.3f}s")
                remaining = max(0, 12 - len(slow_parts))
                for key, value in sorted(counter_profile, key=lambda item: item[1], reverse=True)[:remaining]:
                    slow_parts.append(f"{key}={value:.1f}")
            logger.warning(
                "[slow-getitem] idx=%s elapsed=%.3fs %s",
                idx,
                elapsed,
                " | ".join(slow_parts),
            )
        # Force glibc to return free pages periodically (no-op when disabled).
        self._mem_trim.tick()
        return data
