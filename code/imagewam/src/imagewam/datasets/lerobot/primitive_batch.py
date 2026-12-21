"""Real-video batches for the primitive action space: dataset -> prompt -> model.

This is the piece that turns three separate, individually tested parts --
`RobotVideoDataset` (decoding, augmentation, camera layout), the primitive
labels, and `PromptBuilder` -- into one batch the policy can be called with.

It lives in the library rather than in the training script because evaluation
needs exactly the same assembly: an eval that builds its prompt even slightly
differently from training is the failure mode this repo has already paid for
once (the eval reason loop was dead in four separate layers).

    build_primitive_dataset(...)   -> PrimitiveVideoDataset
    primitive_collate              -> a batch that keeps per-sample view lists
    assemble_prompt(batch, pb)     -> PromptLayout, on the right device

IMAGE RANGE
-----------
The dataset hands back views normalised to [-1, 1] and recent frames in [0, 1];
the Qwen3-VL processor expects 0-255 pixels and rescales by 1/255 itself.
Handing it a float already in [0, 1] would leave every image at 1/255 of its
intended brightness -- a perfectly finite, perfectly silent black frame.  Both
streams are therefore converted to uint8 here, in one place.
"""

from __future__ import annotations

import numpy as np
import torch

from .camera_layout import CameraLayout
from .primitive_video_dataset import PrimitiveVideoDataset, RawStateSource
from .recent_buffer import RecentBuffer, RecentBufferSpec

HEAD_HW = (480, 640)
WRIST_HW = (256, 320)

#: `RobotVideoDataset` wraps the task in a caption written for the VIDEO
#: generation branch ("A video recorded from a robot's point of view executing
#: the following instruction: ...").  The policy prompt has its own framing, so
#: the caption is stripped rather than nested inside it.
_VIDEO_PROMPT_PREFIX = ("A video recorded from a robot's point of view "
                        "executing the following instruction: ")


def strip_video_prompt(text: str) -> str:
    t = str(text)
    return t[len(_VIDEO_PROMPT_PREFIX):] if t.startswith(_VIDEO_PROMPT_PREFIX) else t


def _u8(x: torch.Tensor, source_range: str) -> np.ndarray:
    """[C, H, W] float -> HWC uint8, undoing whichever normalisation it carries."""
    x = x.detach().float()
    if source_range == "pm1":
        x = x * 0.5 + 0.5
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def sample_images(sample: dict, n_recent: int) -> list:
    """The image list for one sample, in the order the prompt lays them out.

    [head, left wrist, right wrist, recent_0 .. recent_{n-1}], every one a PIL
    image.  The current views come from frame 0 of the clip, which is the frame
    the labels are keyed on; taking any other frame would silently train the
    policy to act on an observation it will not have at test time.
    """
    from PIL import Image
    views = sample.get("video_views")
    if views is None:
        views = [sample["video"]]
    out = [Image.fromarray(_u8(v[:, 0], "pm1")) for v in views]
    rec = sample.get("recent_frames")
    if rec is not None:
        for k in range(min(n_recent, int(rec.shape[0]))):
            out.append(Image.fromarray(_u8(rec[k], "unit")))
    return out


def head_rgb01(batch: dict, device=None) -> "torch.Tensor":
    """The head view the STUDENT saw, [B, 3, H, W] in [0, 1].

    For the distillation teachers, which must be shown the same pixels as the
    backbone or every augmented sample is supervised against a target computed
    for a different picture.  `video_views` is already the photometrically
    jittered tensor -- `primitive_video_dataset` replaces it in place (see the
    `self.photometric` block there) -- so reading it here is what makes
    "teacher and student see the same image" true by construction rather than
    by a comment.

    Index 0 is the head view: `ROBOTWIN_CAMERAS` and `sample_images` both rely
    on that order, and a rig listing a wrist camera first would feed a wrist
    view to a head-view teacher with nothing to notice it.  Frame 0 of the
    clip, for the same reason `sample_images` takes frame 0 -- it is the frame
    the labels are keyed on.

    The stored encoding is "pm1" ([-1, 1]); the teachers want [0, 1].

    Two sources, in order. `head_rgb` is what `PrimitiveVideoDataset` emits
    under `keep_head_rgb` -- one [3, H, W] frame per sample, already collated to
    [B, 3, H, W] -- and it is the normal path, because that dataset DROPS
    `video_views` as soon as the prompt is built. `video_views` is the fallback
    for a reader that keeps them.
    """
    hr = batch.get("head_rgb")
    if hr is not None and torch.is_tensor(hr):
        x = hr.float()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = (x + 1.0) * 0.5
        return x.clamp_(0.0, 1.0).to(device) if device is not None else x.clamp_(0.0, 1.0)
    views = batch.get("video_views")
    if not views:
        raise KeyError(
            "batch has no head_rgb and no video_views; the distillation "
            "teachers need the head view the student was shown. If this is a "
            "PrimitiveVideoDataset run, set ds.keep_head_rgb = True -- the "
            "prompt-building path drops the decoded views.")
    frames = []
    for per_sample in views:
        if not per_sample:
            raise ValueError("a sample carries no camera views")
        v = per_sample[0]                       # head camera, [3, T, H, W]
        frames.append(v[:, 0] if v.dim() == 4 else v)
    x = torch.stack(frames).float()
    x = (x + 1.0) * 0.5                          # pm1 -> [0, 1]
    return x.clamp_(0.0, 1.0).to(device) if device is not None else x.clamp_(0.0, 1.0)


def views_rgb01(batch: dict, device=None) -> "torch.Tensor":
    """The camera views the STUDENT saw, [B, V, 3, H, W] in [0, 1].

    The Spatial-Forcing counterpart of `head_rgb01`: `views_rgb` is what
    `PrimitiveVideoDataset` emits under `keep_views_rgb` (frame 0 of the first
    V cameras, after photometric jitter, "pm1"), collated to [B, V, 3, H, W].
    No fallback -- that dataset drops `video_views` once the prompt is built,
    so a missing key means the opt-in was not set, and that must raise.
    """
    v = batch.get("views_rgb")
    if v is None or not torch.is_tensor(v):
        raise KeyError("batch has no views_rgb; set ds.keep_views_rgb = <n views> "
                       "-- the prompt-building path drops the decoded views")
    x = ((v.float() + 1.0) * 0.5).clamp_(0.0, 1.0)
    return x.to(device) if device is not None else x


def primitive_collate(samples: list[dict]) -> dict:
    """Stack the tensors, keep the per-sample image lists and task strings.

    `default_collate` cannot be used as-is: `video_views` is a LIST of tensors
    with different sizes per camera, which it would try to stack.
    """
    out: dict = {}
    if "prompt" in samples[0]:
        from .primitive_prompt import collate_layouts
        pb0 = samples[0]["prompt"]
        out["prompt"] = collate_layouts([s["prompt"] for s in samples],
                                        pb0.n_recent, pb0.slot_token_id)
    if "prompt_aug" in samples[0]:                 # RL consistency term (rollout_dataset)
        from .primitive_prompt import collate_layouts
        pb0 = samples[0]["prompt_aug"]
        out["prompt_aug"] = collate_layouts([s["prompt_aug"] for s in samples],
                                            pb0.n_recent, pb0.slot_token_id)
    keys = set(samples[0]) - {"prompt", "prompt_aug"}
    for k in sorted(keys):
        v = samples[0][k]
        if k in ("video_views", "instruction", "prompt", "task", "_profile"):
            out[k] = [s.get(k) for s in samples]
        elif torch.is_tensor(v):
            out[k] = torch.stack([s[k] for s in samples])
        elif isinstance(v, (int, float)):
            out[k] = torch.as_tensor([s[k] for s in samples])
        else:
            out[k] = [s.get(k) for s in samples]
    return out


#: Camera keys in RoboTwin order: head first, then left and right wrist. Other
#: embodiments name the same three cameras differently (piper: top /
#: wrist_left / wrist_right), and ORDER is load-bearing -- `CameraLayout` and
#: `sample_images` both assume index 0 is the head view, so a rig whose head
#: camera is not listed first would silently feed a wrist view where the head
#: view is expected.
ROBOTWIN_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def build_base_dataset(dataset_dir: str, *, num_frames: int = 5, training: bool = True,
                       head_hw=HEAD_HW, wrist_hw=WRIST_HW, stats_path: str | None = None,
                       video_augmentation=None, val_set_proportion: float = 0.01,
                       episode_index_filter=None, sample_index_stride: int = 1,
                       camera_keys=ROBOTWIN_CAMERAS):
    """A `RobotVideoDataset` in `separate` camera mode, emitting the join keys.

    `separate` and not `concat`: the anchor is a 2D point in the HEAD frame, and
    the projection the labels were built with is defined on the raw 480x640 head
    image.  Tiling it with the wrist views would put the anchor in a canvas
    coordinate system that nothing else uses.

    `num_frames=5` and not 2: the base dataset asserts `(num_frames - 1) % 4 ==
    0` because the video branch's tokenizer needs it.  Nothing here uses that
    branch, and `endpoint_frames_only` means only frames 0 and 4 are ever
    DECODED, so the clip length costs nothing -- the policy reads frame 0, which
    is the frame `frame_index` names and the frame the labels are keyed on.
    """
    from omegaconf import OmegaConf

    from .processors.imagewam_processor import ImageWAMProcessor
    from .robot_video_dataset import RobotVideoDataset
    from .transforms.action_state_merger import ConcatLeftAlign
    from .transforms.image import ToTensor

    geom = [list(head_hw), list(wrist_hw), list(wrist_hw)]
    layout = CameraLayout.from_config(mode="separate", geometry=geom)
    chw = layout.decode_chw()

    shape_meta = OmegaConf.create({
        "images": [{"key": k, "raw_shape": [3, 480, 640], "shape": chw}
                   for k in camera_keys],
        "action": [{"key": "default", "raw_shape": 14, "shape": 14}],
        "state": [{"key": "default", "raw_shape": 14, "shape": 14}],
    })
    import torchvision.transforms as T
    tf = [ToTensor(), T.Resize(size=list(layout.decode_hw))]
    proc = ImageWAMProcessor(
        shape_meta=shape_meta, num_obs_steps=num_frames, image_obs_steps=2,
        num_output_cameras=3, action_output_dim=14, proprio_output_dim=14,
        action_state_transforms=None, use_stepwise_action_norm=False,
        norm_default_mode="z-score", norm_exception_mode=None,
        action_state_merger=ConcatLeftAlign(), train_transforms=tf, val_transforms=tf)

    return RobotVideoDataset(
        dataset_dirs=[dataset_dir], shape_meta=shape_meta, num_frames=num_frames,
        video_size=list(layout.decode_hw), camera_key=None, processor=proc,
        concat_multi_camera="robotwin", robotwin_camera_mode="separate",
        robotwin_camera_geometry=geom, robotwin_decode_hw=None,
        robotwin_camera_layout=None,
        # the whole point of this wrapper: the labels join on these two integers
        emit_index_keys=True,
        require_text_cache=False, endpoint_frames_only=True,
        is_training_set=training, val_set_proportion=val_set_proportion,
        pretrained_norm_stats=stats_path, video_augmentation=video_augmentation,
        episode_index_filter=episode_index_filter,
        sample_index_stride=sample_index_stride)


def build_primitive_dataset(dataset_dir: str, labels: str, *, spec=None, kin=None,
                            recent: RecentBufferSpec | None = None, training: bool = True,
                            num_frames: int = 5, stats_path: str | None = None,
                            normalizer=None, fit_normalizer_samples: int = 4096,
                            proprio_jitter_m: float = 0.0, proprio_drop: float = 0.0,
                            photometric=None, proprio_norm="fit",
                            appearance_augmentation=None,
                            proprio_norm_samples: int = 4096,
                            base=None, state_source=None,
                            **base_kw) -> PrimitiveVideoDataset:
    """`proprio_norm`: a ProprioNormalizer, "fit" (the default, fitted here from
    the same raw states the labels came from), or None to feed raw metres.

    Whatever is used MUST be saved with the checkpoint and reused at evaluation.
    A model trained on standardised proprio and evaluated on raw metres does not
    crash -- it just acts as though its own hand were somewhere else.
    """
    from .primitive_action import PrimitiveLabelStore, PrimitiveSpec

    spec = spec or PrimitiveSpec()
    store = (labels if isinstance(labels, PrimitiveLabelStore)
             else PrimitiveLabelStore(labels, spec))
    if spec.is_chunk and getattr(store, "action_source", None) is None:
        # Attached HERE, and to the store rather than the dataset, because
        # `store.fit_normalizer` -> `sample_windows` -> `get` has to see chunk
        # rows: fitting the normaliser on waypoints and then training on joints
        # is a mismatch that trains perfectly smoothly.
        from .action_chunk import RawActionSource
        store.action_source = RawActionSource(dataset_dir)
    if getattr(spec, "is_window", False):
        # The window fit reads raw states through the SAME kinematics the
        # proprio uses, attached to the store for the same reason as above:
        # `fit_normalizer` has to see window rows.
        if getattr(store, "state_source", None) is None:
            # NO function-local `from .primitive_video_dataset import
            # RawStateSource` here. It is already imported at module scope, and
            # re-importing it inside this function makes the name LOCAL for the
            # WHOLE function -- so line ~232's `else RawStateSource(...)` raised
            # UnboundLocalError on every run that did not take this branch,
            # which is every non-window run reading from LeRobot (job 4452 died
            # on all 32 ranks in 91 s).
            store.state_source = (RawStateSource(state_source) if isinstance(state_source, str)
                                  else (state_source or RawStateSource(dataset_dir)))
        if getattr(store, "kin", None) is None:
            if kin is None:
                raise ValueError("spec.action_head='window' needs kin= (the FK that "
                                 "defines the world frame of the targets)")
            store.kin = kin
    # `base` / `state_source` given: a non-LeRobot reader is supplying the
    # frames. The only one today is RobotTwin2.0-Depth's HDF5 tree, where RGB,
    # depth and state share a file and a frame index -- the join the LeRobot
    # export cannot provide (1.4% frame-count match, see depth_loader.py).
    # Everything below this line is reader-agnostic on purpose.
    if base is None:
        base = build_base_dataset(dataset_dir, num_frames=num_frames, training=training,
                                  stats_path=stats_path, **base_kw)
    elif base_kw:
        raise TypeError("base= was given, so build_base_dataset is skipped and %s "
                        "would be silently ignored; pass them to the reader instead"
                        % sorted(base_kw))
    buf = None
    if recent is not None:
        # fps comes from the LABEL FILE, never from a default: robotwin2.0 runs
        # at 50 and RoboDojo at 25, and a wrong fps silently halves the motion
        # baseline while every shape stays right.
        lr = getattr(base, "lerobot_dataset", None)
        buf = RecentBuffer(lr if lr is not None else base, recent, fps=store.fps)
    src = state_source if state_source is not None else RawStateSource(dataset_dir)
    if isinstance(proprio_norm, str):
        if proprio_norm != "fit":
            raise ValueError("proprio_norm must be a ProprioNormalizer, 'fit', or None")
        if kin is None:
            proprio_norm = None          # no proprio is emitted at all
        else:
            proprio_norm = fit_proprio_normalizer(store, src, kin, proprio_norm_samples)
    return PrimitiveVideoDataset(base, store, spec=spec, kin=kin, recent=buf,
                                 proprio_norm=proprio_norm,
                                 normalizer=normalizer,
                                 fit_normalizer_samples=fit_normalizer_samples,
                                 proprio_jitter_m=proprio_jitter_m,
                                 proprio_drop=proprio_drop,
                                 photometric=photometric,
                                 appearance_augmentation=appearance_augmentation,
                                 state_source=src)


def fit_proprio_normalizer(store, state_source, kin, n: int = 4096, seed: int = 0):
    """Fit the proprio statistics from the SAME raw states the labels came from.

    Not from the dataset's own normalisation stats, and not from a second pass
    over the videos: proprio is forward kinematics of `observation.state`, and
    the labels were built from that identical column, so fitting here keeps the
    two on one set of numbers.
    """
    from ...control.proprio import ProprioNormalizer, build_proprio

    # Match the width the dataset will actually emit: only the TCP columns are
    # standardised either way, but fitting on a narrower vector than `apply`
    # later receives is the kind of agreement better made by construction.
    with_joints = bool(getattr(getattr(store, "spec", None), "is_chunk", False))
    # A camera-frame run standardises CAMERA-frame proprio: the store carries
    # the same world -> camera transform its labels go through.
    xf = getattr(store, "xform", None)
    if xf is not None:
        from ...control.camera_frame import xform_proprio
    rng = np.random.default_rng(int(seed))
    eps = np.asarray(sorted(store.by_episode))
    rows = []
    while len(rows) < int(n):
        e = int(eps[rng.integers(len(eps))])
        T = max(1, store.n_frames.get(e, 1))
        try:
            row = build_proprio(state_source(e, int(rng.integers(T))), kin, with_joints)
            rows.append(row if xf is None else xform_proprio(row, *xf))
        except (IndexError, KeyError, OSError):
            continue
    return ProprioNormalizer.fit(np.stack(rows))


def assemble_prompt(batch: dict, pb, *, device=None):
    """Batch -> `PromptLayout`, with one prompt per sample."""
    n_samples = len(batch["instruction"])
    imgs = [sample_images({"video_views": batch["video_views"][i],
                           "recent_frames": (batch["recent_frames"][i]
                                             if "recent_frames" in batch else None)},
                          pb.n_recent)
            for i in range(n_samples)]
    tasks = [strip_video_prompt(t) for t in batch["instruction"]]
    return pb.build_batch(imgs, tasks, device=device)
