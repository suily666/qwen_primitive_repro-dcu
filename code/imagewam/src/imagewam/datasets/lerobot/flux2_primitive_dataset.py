"""Data for the FLUX.2 primitive stack: the WAM canvas + the primitive labels.

`PrimitiveVideoDataset` was built as "RobotVideoDataset + labels joined on
(episode, frame)"; the Qwen3-VL stack then layers a prompt builder on top.  The
FLUX.2 stack needs no prompt: the base dataset already emits what
`ImageWAM.build_inputs_flux2` consumes (the 3-view canvas in [-1, 1] and the
Qwen3 text cache), so this module only

  * builds the base dataset with FLUX.2's OWN RoboTwin geometry (the concat
    canvas 288x256: head 192x256 over two 96x128 wrist tiles, decoded at
    240x320, `configs/data/robotwin_omnigen2.yaml`) and the qwen3_flux2 text
    cache, so a checkpoint trained by the shipped FLUX.2 trainer initialises
    a model that sees the same pixels;
  * replaces the base clip's fixed-offset last frame with the frame at the END
    of the window's first element -- the WAM target is the outcome of the
    primitive whose waypoints are being predicted;
  * applies ONE photometric draw to the current and the target frame, so the
    generation target is never a photometric step away from its condition.

No recent-frame buffer (the user's call for this experiment).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torchvision.transforms.functional as TF

from .primitive_action import PrimitiveLabelStore, PrimitiveSpec, window_start
from .primitive_batch import ROBOTWIN_CAMERAS, fit_proprio_normalizer
from .malloc_trim import PeriodicTrim
from .primitive_video_dataset import PrimitiveVideoDataset, RawStateSource
from .recent_buffer import resolve_video_source
from .transforms.photometric import PhotometricJitter

#: FLUX.2's RoboTwin canvas (h, w) and the per-camera decode size, from
#: configs/data/robotwin_omnigen2.yaml -- what flux2-robotwin-069900.pt saw.
CANVAS_HW = (288, 256)
DECODE_HW = (240, 320)


def build_flux2_base_dataset(dataset_dir: str, *, qwen_text_cache_dir: str,
                             qwen_context_len: int = 128, num_frames: int = 5,
                             training: bool = True, stats_path: str | None = None,
                             canvas_hw=CANVAS_HW, decode_hw=DECODE_HW,
                             val_set_proportion: float = 0.01, episode_index_filter=None,
                             sample_index_stride: int = 1, camera_keys=ROBOTWIN_CAMERAS):
    """A `RobotVideoDataset` in FLUX.2's concat geometry, emitting the join keys.

    `num_frames=5`, not the FLUX.2 config's 17: the base clip's last frame is
    NOT the WAM target here (the dataset below decodes the element-end frame
    itself), and `endpoint_frames_only` decodes only frames 0 and 4, so the
    clip length only has to satisfy the tokenizer's (n-1) % 4 == 0.
    """
    from omegaconf import OmegaConf
    import torchvision.transforms as T

    from .processors.imagewam_processor import ImageWAMProcessor
    from .robot_video_dataset import RobotVideoDataset
    from .transforms.action_state_merger import ConcatLeftAlign
    from .transforms.image import ToTensor

    chw = [3, int(decode_hw[0]), int(decode_hw[1])]
    shape_meta = OmegaConf.create({
        "images": [{"key": k, "raw_shape": [3, 480, 640], "shape": chw} for k in camera_keys],
        "action": [{"key": "default", "raw_shape": 14, "shape": 14}],
        "state": [{"key": "default", "raw_shape": 14, "shape": 14}],
    })
    tf = [ToTensor(), T.Resize(size=[int(decode_hw[0]), int(decode_hw[1])])]
    proc = ImageWAMProcessor(
        shape_meta=shape_meta, num_obs_steps=num_frames, image_obs_steps=2,
        num_output_cameras=3, action_output_dim=14, proprio_output_dim=14,
        action_state_transforms=None, use_stepwise_action_norm=False,
        norm_default_mode="z-score", norm_exception_mode=None,
        action_state_merger=ConcatLeftAlign(), train_transforms=tf, val_transforms=tf)
    return RobotVideoDataset(
        dataset_dirs=[dataset_dir], shape_meta=shape_meta, num_frames=num_frames,
        video_size=[int(canvas_hw[0]), int(canvas_hw[1])], camera_key=None, processor=proc,
        concat_multi_camera="robotwin", robotwin_camera_mode="concat",
        robotwin_camera_geometry=[int(canvas_hw[0]), int(canvas_hw[1])],
        robotwin_decode_hw=None, robotwin_camera_layout=None,
        emit_index_keys=True, require_text_cache=False,
        qwen_text_cache_dir=qwen_text_cache_dir, qwen_context_len=int(qwen_context_len),
        qwen_text_cache_format="qwen3_flux2", endpoint_frames_only=True,
        is_training_set=training, val_set_proportion=val_set_proportion,
        pretrained_norm_stats=stats_path, video_augmentation=None,
        episode_index_filter=episode_index_filter, sample_index_stride=sample_index_stride)


class Flux2PrimitiveVideoDataset(PrimitiveVideoDataset):
    """`PrimitiveVideoDataset` + the element-end WAM target frame.

    Emits `current_frame` / `next_frame` ([3, H, W] in [-1, 1], the keys
    `build_inputs_flux2` reads) instead of the base clip's `video`, and
    `target_frame_index` for auditing.
    """

    def __init__(self, base, labels, *, camera_keys=ROBOTWIN_CAMERAS, photometric=None, **kw):
        # The parent's photometric hook re-samples per view and never sees the
        # target frame; ours draws once and applies it to both frames below.
        super().__init__(base, labels, photometric=None, **kw)
        self.wam_photometric = photometric
        self.camera_keys = ["observation.images.%s" % k for k in camera_keys]
        self.fps = float(self.store.fps)
        self._src = None
        # glibc strands this dataset's freed decoder memory in per-thread
        # arenas; see `malloc_trim` for the measurements. Without this the run
        # grows ~0.2 GiB per training step and is OOM-killed at any --mem.
        self._trim = PeriodicTrim()

    @property
    def video_source(self):
        # resolved lazily: dataloader workers are forked and each keeps its own
        if self._src is None:
            self._src = resolve_video_source(self.base)
        return self._src

    def target_frame_index(self, ep: int, fr: int) -> int:
        """The frame at the END of the element the policy is asked for at `fr`.

        Past the last element (trailing idle, the window is all DONE) the target
        is the episode's last frame: nothing is left to happen.
        """
        elems = self.store.by_episode.get(int(ep), [])
        n = int(self.store.n_frames.get(int(ep), 0))
        if n <= 0:
            n = (int(elems[-1]["t1"]) + 1) if elems else int(fr) + 1
        k = window_start(elems, int(fr))
        t1 = int(elems[k]["t1"]) if k < len(elems) else n - 1
        return int(min(max(t1, int(fr)), n - 1))

    def decode_canvas(self, ep: int, frame: int) -> torch.Tensor:
        """The 3-view canvas of one frame, composed exactly as the base composes
        the clip (per-camera tile resize, head over the two wrists, then the
        base's own resize/crop/normalise) -> [3, H, W] in [-1, 1]."""
        out = self.video_source._query_videos(
            {c: [float(frame) / self.fps] for c in self.camera_keys}, int(ep))
        # Through `compose_flux2_canvas`, which the RoboTwin deployment path
        # also calls. The composition used to live inline here; a second copy
        # at deployment that drifted by one resize would cost success rate with
        # nothing in any log to point at it.
        return compose_flux2_canvas(
            [out[c] for c in self.camera_keys],
            self.base.camera_layout.sizes_hw(),
            canvas_hw=(self.base.video_size[0], self.base.video_size[1]))

    def __getitem__(self, idx) -> dict[str, Any]:
        s = super().__getitem__(idx)
        ep, fr = int(s["episode_index"]), int(s["frame_index"])
        tf = self.target_frame_index(ep, fr)
        video = s["video"]                                            # [3, T, H, W], [-1, 1]
        cur = video[:, 0]
        tgt = self.decode_canvas(ep, tf)
        if self.wam_photometric is not None and self.training:
            jit = PhotometricJitter(self.wam_photometric, self.rng)
            cur = jit(cur, cam=0, source_range="pm1")
            tgt = jit(tgt, cam=0, source_range="pm1")
        s["current_frame"] = cur.contiguous()
        s["next_frame"] = tgt.contiguous()
        s["target_frame_index"] = tf
        # the clip is large and nothing downstream reads it once the two frames exist
        s.pop("video", None)
        s.pop("video_views", None)
        # The base emits the instruction STRING under `prompt` too; the Qwen path
        # overwrites that key with a PromptLayout and `primitive_collate` /
        # `to_device` dispatch on it. This stack has no prompt: drop the key.
        s.pop("prompt", None)
        self._trim.tick()
        return s


def build_flux2_primitive_dataset(dataset_dir: str, labels, *, spec: PrimitiveSpec | None = None,
                                  kin=None, qwen_text_cache_dir: str, training: bool = True,
                                  stats_path: str | None = None, normalizer=None,
                                  fit_normalizer_samples: int = 4096,
                                  proprio_jitter_m: float = 0.0, proprio_drop: float = 0.0,
                                  photometric=None, proprio_norm="fit",
                                  proprio_norm_samples: int = 4096, **base_kw):
    """Same contract as `primitive_batch.build_primitive_dataset`, FLUX.2 base."""
    spec = spec or PrimitiveSpec()
    store = (labels if isinstance(labels, PrimitiveLabelStore)
             else PrimitiveLabelStore(labels, spec))
    base = build_flux2_base_dataset(dataset_dir, qwen_text_cache_dir=qwen_text_cache_dir,
                                    training=training, stats_path=stats_path, **base_kw)
    src = RawStateSource(dataset_dir)
    if isinstance(proprio_norm, str):
        if proprio_norm != "fit":
            raise ValueError("proprio_norm must be a ProprioNormalizer, 'fit', or None")
        proprio_norm = (None if kin is None
                        else fit_proprio_normalizer(store, src, kin, proprio_norm_samples))
    return Flux2PrimitiveVideoDataset(base, store, spec=spec, kin=kin, normalizer=normalizer,
                                      fit_normalizer_samples=fit_normalizer_samples,
                                      proprio_jitter_m=proprio_jitter_m, proprio_drop=proprio_drop,
                                      photometric=photometric, proprio_norm=proprio_norm,
                                      state_source=src)


def to_device_flux2(batch: dict, dev, bop: int) -> dict:
    """Collated batch -> what `Flux2PrimitiveTrainStep` wants, on `dev`.

    The prim_* targets as the Qwen path builds them, plus `wam`: the two
    frames, the text cache and the proprio as ONE flat [B, 2*P] vector (the
    base sample's own `proprio` is the normalised 14-dim qpos of the clip and is
    NOT what the WAM's proprio token should carry -- it is replaced, not
    forwarded).
    """
    from .primitive_prompt import build_verb_stream

    out = {k[len("prim_"):]: v.to(dev, non_blocking=True)
           for k, v in batch.items() if k.startswith("prim_")}
    out["slots"] = out["slots"].float()
    out["anchor"] = out["anchor"].float()
    out["proprio"] = out["proprio"].float()
    out["verb_input_ids"] = build_verb_stream(out["verb_id"], int(bop))
    B = int(out["slots"].shape[0])
    out["wam"] = {
        "current_frame": batch["current_frame"].to(dev, non_blocking=True),
        "next_frame": batch["next_frame"].to(dev, non_blocking=True),
        "text_hidden_states": batch["text_hidden_states"].to(dev, non_blocking=True),
        "text_attention_mask": batch["text_attention_mask"].to(dev, non_blocking=True),
        "action": batch["action"].to(dev, non_blocking=True),
        "proprio": out["proprio"].reshape(B, -1),
    }
    return out


def compose_flux2_canvas(views01, sizes_hw, canvas_hw=CANVAS_HW):
    """Three camera views in [0, 1] -> the FLUX.2 canvas, [3, H, W] in [-1, 1].

    `views01` is [head, left wrist, right wrist], each [3, h, w] or [1, 3, h, w]
    with values in [0, 1].  `sizes_hw` is the per-camera tile size, i.e.
    `CameraLayout.sizes_hw()` for the concat geometry the training base was
    built with.

    SHARED ON PURPOSE.  `Flux2PrimitiveDataset.decode_canvas` calls this, and so
    does the RoboTwin deployment path.  A model trained on one canvas and
    evaluated on a canvas composed a few lines differently does not crash and
    does not look wrong in any log -- it just scores badly, and the cause is
    invisible.  One implementation is the only way that cannot happen.

    The transforms are stateless functions of `canvas_hw` (resize smallest side
    preserving aspect, centre crop, then normalise about 0.5), so building them
    here is equivalent to reading them off the dataset.
    """
    import torch
    import torchvision.transforms.functional as TF

    from ..dataset_utils import (
        CenterCrop, Normalize, ResizeSmallestSideAspectPreserving,
    )

    if len(views01) != 3:
        raise ValueError("the FLUX.2 canvas is head + two wrists, got %d views"
                         % len(views01))
    cams = []
    for v, size in zip(views01, sizes_hw):
        f = v if v.ndim == 4 else v.unsqueeze(0)
        cams.append(TF.resize(f, size=list(size),
                              interpolation=TF.InterpolationMode.BILINEAR, antialias=True))
    bottom = torch.cat([cams[1], cams[2]], dim=-1)
    canvas = torch.cat([cams[0], bottom], dim=-2)
    h, w = int(canvas_hw[0]), int(canvas_hw[1])
    canvas = ResizeSmallestSideAspectPreserving(args={"img_w": w, "img_h": h})(canvas)
    canvas = CenterCrop(args={"img_w": w, "img_h": h})(canvas)
    canvas = Normalize(args={"mean": 0.5, "std": 0.5})(canvas)
    return canvas[0]
