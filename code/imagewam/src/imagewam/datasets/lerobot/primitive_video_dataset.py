"""RobotVideoDataset + primitive labels, joined on (episode_index, frame_index).

A thin wrapper rather than another branch inside ``RobotVideoDataset``: the
labels live in a sidecar next to the dataset and are keyed by exactly the two
integers the base sample already carries, so nothing about video decoding,
augmentation or camera layout has to change.

THE JOIN KEY IS THE DANGEROUS PART.  ``frame_index`` must be the RAW frame
index, not a rank within a filtered subset.  The base dataset's own comment
says the same thing about reason annotations: if the nonidle filter's remapping
were ever skipped, every lookup would be off by the number of dropped frames and
the labels would come out *plausible and wrong* -- which trains just as smoothly
as correct labels and is invisible in the loss curve.  This wrapper therefore
refuses to guess: if the base sample does not carry both keys, it raises.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .primitive_action import (
    VERBS, PrimitiveLabelStore, PrimitiveSpec, SlotNormalizer,
)
from .transforms.photometric import PhotometricJitter, PhotometricSpec
from .malloc_trim import PeriodicTrim
from .recent_buffer import RecentBuffer, RecentBufferSpec

PRIM_KEYS = ("verb_id", "until_id", "speed_id", "anchor", "anchor_ok",
             "slots", "slot_type", "slot_mask", "slot_weight",
             "elem_mask", "verb_mask", "history")

#: Config keys that would move a coordinate, i.e. every augmentation this
#: pipeline cannot accept.  The anchor is a pixel coordinate in the RAW head
#: frame, the CoT carries image-space boxes/points in 0-1000 head coordinates
#: (`control/camera_frame.py::transform_cot`) and `recon_depth/K/E` are for a
#: specific camera; a crop, resize, rotation or flip silently invalidates all
#: three -- the same reason `transforms/photometric.py` says "nothing geometric".
GEOMETRY_WORDS = ("crop", "rotate", "rotation", "resize", "rescale", "scale",
                  "flip", "affine", "perspective", "translate", "shear", "warp")


def assert_geometry_free_appearance_augmentation(aug) -> dict:
    """Refuse an appearance augmentation that could move a pixel.

    The anchor (`labels-*.jsonl`'s `anchor_uv`, supervised into an image-patch
    bin) and the CoT's `target_l/r` / `dest_l/r` fields are pixel-space labels.
    Applying a geometric transform to the observation while leaving those
    labels alone teaches the model a systematically wrong location, and nothing
    crashes -- which is exactly how the camera-rotation branch already handles
    it by REFUSING: `"camera-rotation augmentation and recon_targets cannot be
    combined: the depth/K/E targets are for the unrotated camera"`.

    So this checks two things and raises otherwise: the module must expose
    `config()` (an `AppearanceAugmentation` does; this is what stops a
    `VideoAugmentation`, which crops and rotates, from being dropped into the
    new slot), and no configured key may name a geometric op.

    Returns the config so the caller can log what was accepted.
    """
    from ..transforms.appearance import AppearanceAugmentation

    # The real guarantee is the CLASS: AppearanceAugmentation contains no
    # geometric op and rejects unknown sub-config keys.  An exact type check, not
    # `isinstance`, so a subclass that adds a crop cannot pass as one.
    if type(aug) is not AppearanceAugmentation:
        raise RuntimeError(
            "appearance_augmentation must be exactly an imagewam.datasets.transforms."
            f"appearance.AppearanceAugmentation, got {type(aug).__name__}. Any other "
            "module (or a subclass) may crop/rotate/resize, which would silently "
            "invalidate the anchor, the CoT image-space fields and the depth/K/E "
            "recon targets."
        )
    if not hasattr(aug, "config"):
        raise RuntimeError(
            "appearance_augmentation must be an imagewam.datasets.transforms."
            "appearance.AppearanceAugmentation (any geometry-free module that "
            f"exposes .config()), got {type(aug).__name__}. A module with "
            "crop/rotate/resize would silently invalidate the anchor, the CoT "
            "image-space fields and the depth/K/E recon targets."
        )
    cfg = dict(aug.config())
    # Belt and braces over the class check: top-level keys AND every sub-key.
    keys = list(cfg)
    for sub in cfg.values():
        if isinstance(sub, dict):
            keys.extend(sub)
    bad = sorted(k for k in keys if any(w in str(k).lower() for w in GEOMETRY_WORDS)
                 and str(k) not in _GEOMETRY_WORD_FALSE_HITS)
    if bad:
        raise RuntimeError(
            "appearance_augmentation is not geometry-free: keys %s name a geometric op. "
            "The anchor is a pixel coordinate and the CoT carries 0-1000 image-space "
            "boxes/points, neither of which survives a crop/rotate/resize." % (bad,)
        )
    return cfg


#: Appearance sub-keys that contain a geometry word but are not geometric.
_GEOMETRY_WORD_FALSE_HITS = frozenset()


def _unit_to(frames: torch.Tensor, source_range: str) -> torch.Tensor:
    return (frames + 1.0) * 0.5 if source_range == "pm1" else frames


def _unit_from(frames: torch.Tensor, source_range: str) -> torch.Tensor:
    return frames * 2.0 - 1.0 if source_range == "pm1" else frames


def apply_appearance_augmentation(aug, sample: dict, training: bool = True) -> dict:
    """Randomize the observation's PIXEL fields only, and touch nothing else.

    Deliberately narrow -- exactly three fields, the same three the photometric
    jitter takes -- because every other key in `sample` is a label:
    `anchor`/`anchor_ok` (a pixel coordinate and its validity, in the raw head
    frame), the PRIM_KEYS targets, `recon_depth/K/E/valid`, and the CoT text
    `prompt` is built from.  Nothing here reads or writes them, so an
    intensity-only augmentation cannot move a label.  That property is what the
    guard in `assert_geometry_free_appearance_augmentation` protects, and it is
    asserted field-by-field in `scripts/data/test_primitive_appearance_wiring.py`.

    Parameter sharing, in the order the two conventions meet:

      * ONE gate per observation (`augment_views_with_followers`), not one per
        view -- otherwise 0.8 per view compounds to 0.8**V per sample.
      * ONE draw per camera view, shared across that view's frames.  That is the
        clean-to-random protocol's rule ("parameters drawn separately for each
        camera view and shared by both frames"), and it deliberately differs from
        this pipeline's photometric jitter, which shares a single draw across
        views as well.  A per-view draw is what the recipe under test specifies;
        it cannot move a label, because no label depends on cross-view
        photometric consistency (the depth `agree` mask is computed before this
        point, and the anchor lives in the head frame alone).
      * The recent frames FOLLOW the head view's draw (`followers={0: ...}`),
        because they ARE the head view at earlier times.  A fresh draw for them
        would inject a photometric step between the current frame and its own
        past -- apparent change the model cannot tell from motion.

    The library works in [0, 1]; this pipeline's views/video are in [-1, 1] while
    `recent_frames` is already in [0, 1] (the two ranges the photometric jitter
    passes as `source_range="pm1"` and `"unit"`), so each field is converted in
    and back.
    """
    if aug is None or not training or float(getattr(aug, "p", 1.0)) <= 0.0:
        return sample

    views = sample.get("video_views")
    recent = sample.get("recent_frames")
    valid = sample.get("recent_valid")
    if views is not None:
        # `[C, T, h, w]` per view -> `[T, C, h, w]`, the layout the library
        # documents: the same permutation the photometric jitter needs.  The
        # library works in [0, 1] and this pipeline's views are in [-1, 1], so
        # each view goes in AND back -- a one-way conversion would hand the model
        # a [0, 1] observation while every other reader expects [-1, 1].
        permuted = [_unit_to(v.permute(1, 0, 2, 3), "pm1") for v in views]
        followers = {} if recent is None else {0: [_unit_to(recent, "unit")]}
        permuted, followed = aug.augment_views_with_followers(permuted, followers)
        sample["video_views"] = [
            _unit_from(v, "pm1").permute(1, 0, 2, 3) for v in permuted
        ]
        if recent is not None and followed:
            sample["recent_frames"] = _unit_from(followed[0], "unit")
    elif sample.get("video") is not None:
        # Tiled `video` is [C, T, H, W]; the library reads [T, C, H, W].  Without
        # the permute a T=2 clip arrives as a 2-channel image (and a T=3 clip is
        # silently treated as colour).  The recent frames follow the canvas'
        # draw, as they follow the head view's in the separate-camera path.
        canvas = _unit_to(sample["video"].permute(1, 0, 2, 3), "pm1")
        followers = {} if recent is None else {0: [_unit_to(recent, "unit")]}
        (canvas,), followed = aug.augment_views_with_followers([canvas], followers)
        sample["video"] = _unit_from(canvas, "pm1").permute(1, 0, 2, 3)
        if recent is not None and followed:
            sample["recent_frames"] = _unit_from(followed[0], "unit")
    if recent is not None and valid is not None:
        # Invalid recent slots are ZERO by contract (RecentBuffer.load) and the
        # prompt shows them as black images; AdaIN turns a constant frame into
        # a flat target colour and noise makes it non-zero.  Re-zero them, or
        # "empty slot" looks different in training than at test time.  Also
        # when this sample's gate did NOT fire: the photometric jitter before
        # us already adds noise to them, and re-zeroing only gated samples
        # would make "empty" black 80% of the time and noisy 20%.
        rf = sample["recent_frames"]
        sample["recent_frames"] = rf * torch.as_tensor(valid).to(
            device=rf.device, dtype=rf.dtype).view(-1, *([1] * (rf.dim() - 1)))
    return sample


class RawStateSource:
    """The RAW joint vector at one (episode, frame), read from the parquet.

    NOT taken from the batch's ``proprio``.  By the time a sample leaves the
    processor the state has been through the action/state transform, the
    normaliser and the merger; recovering the joints would make forward
    kinematics depend on the normalisation stats being right.  Reading the same
    column the LABELS were built from (`06_build_primitive_labels.py`) keeps
    proprio and the waypoints on one set of numbers, so a change to either
    pipeline cannot move them apart without failing loudly.

    One episode is a few hundred rows of 14 floats, so the LRU is small and the
    read is cheap; each dataloader worker keeps its own.
    """

    def __init__(self, dataset_dir: str, column: str = "observation.state", cache: int = 64):
        self.dir = str(dataset_dir)
        self.column = str(column)
        self.info = json.load(open(os.path.join(self.dir, "meta", "info.json")))
        self.cache_size = int(cache)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def episode(self, episode_index: int) -> np.ndarray:
        e = int(episode_index)
        hit = self._cache.pop(e, None)
        if hit is None:
            import pyarrow.parquet as pq
            rel = self.info["data_path"].format(
                episode_chunk=e // self.info.get("chunks_size", 1000), episode_index=e)
            hit = np.asarray(
                pq.read_table(os.path.join(self.dir, rel), columns=[self.column]
                              ).column(0).to_pylist(), dtype=np.float64)
        self._cache[e] = hit
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return hit

    def __call__(self, episode_index: int, frame_index: int) -> np.ndarray:
        st = self.episode(episode_index)
        f = int(frame_index)
        if not 0 <= f < st.shape[0]:
            raise IndexError(
                "frame %d is outside episode %d (%d rows). A frame index out of range "
                "means the join key is not what it claims to be -- do not clamp it."
                % (f, int(episode_index), st.shape[0]))
        return st[f]


class PrimitiveVideoDataset(Dataset):
    def __init__(self, base: Dataset, labels: str | PrimitiveLabelStore,
                 spec: PrimitiveSpec | None = None,
                 normalizer: SlotNormalizer | None = None,
                 fit_normalizer_samples: int = 4096,
                 strict: bool = True,
                 kin=None,
                 recent: RecentBuffer | RecentBufferSpec | None = None,
                 state_source: RawStateSource | str | None = None,
                 proprio_jitter_m: float = 0.0, proprio_drop: float = 0.0,
                 photometric: PhotometricSpec | None = None, jitter_seed: int = 0,
                 appearance_augmentation=None,
                 proprio_norm=None, prompt_builder=None):
        """`kin` enables two things that both need forward kinematics:

          * the per-arm proprio feature (TCP pose + gripper), and
          * RE-REFERENCING the first element's waypoints to the TCP at the query
            frame.  Without it the labels stay measured from the primitive's
            start while the observation is mid-primitive -- a silent ~21 cm
            offset, measured.

        `recent` enables the short-baseline motion buffer.  `state_source` is
        where the raw joint vector comes from; a string is taken as the dataset
        directory.

        `proprio_jitter_m` addresses a REAL train/test gap.  In this data the
        recorded state is bit-for-bit the previous command -- measured, max
        |action[t] - state[t+1]| = 0.000e+00 over 12 episodes -- so the training
        proprio carries EXACTLY ZERO tracking error, which no real robot and not
        even our own IK-driven executor can reproduce.  On top of that, at
        inference the pose comes from the policy's own trajectory rather than
        the expert's, so it can be somewhere the expert never was.

        Jittering the reported TCP while keeping the target's ABSOLUTE world
        position fixed teaches the one behaviour that closes both gaps: "from
        wherever you actually are, aim at the same place".  The coupling is what
        makes it work and it is easy to get backwards -- jitter proprio but
        re-reference to the TRUE pose and you have taught the model to IGNORE
        proprio, destroying the signal it was added for.  Below, `ref` is read
        back OUT of the jittered proprio for exactly that reason.

        Train only: the val split must measure the undisturbed thing.
        """
        self.base = base
        self.kin = kin
        if isinstance(recent, RecentBufferSpec):
            recent = RecentBuffer(getattr(base, "lerobot_dataset", base), recent)
        self.recent = recent
        self.state_source = (RawStateSource(state_source) if isinstance(state_source, str)
                             else state_source)
        self.spec = spec or PrimitiveSpec()
        self.store = (labels if isinstance(labels, PrimitiveLabelStore)
                      else PrimitiveLabelStore(labels, self.spec))
        if self.spec.is_chunk and getattr(self.store, "action_source", None) is None:
            raise ValueError(
                "spec.action_head=%r but the label store has no action_source. The "
                "chunk target is read from the dataset's `action` column, not from "
                "the labels; build the store with "
                "action_source=RawActionSource(dataset_dir) (build_primitive_dataset "
                "does this for you). Without it the slot tensor would be all zeros "
                "and the run would train smoothly on nothing." % self.spec.action_head)
        if getattr(self.spec, "is_window", False) and (
                getattr(self.store, "state_source", None) is None
                or getattr(self.store, "kin", None) is None):
            raise ValueError(
                "spec.action_head='window' but the label store has no state_source / "
                "kin. The window target is fitted from the dataset's raw states at "
                "sample time; build the store through build_primitive_dataset(kin=...) "
                "or set store.state_source / store.kin. See window_action.py.")
        self.norm = normalizer or self.store.fit_normalizer(fit_normalizer_samples)
        # The verb id meaning "nothing here" -- the same row the verb stream
        # uses for "nothing decoded yet", so no extra embedding is needed.
        self.history_pad = len(VERBS)
        # glibc strands the torchcodec decoder threads' freed memory in
        # per-thread arenas (see `malloc_trim` for the measurements on the
        # FLUX.2 path). This path decodes fewer videos per sample -- three
        # views plus the recent-frame buffer -- so it grows more slowly, but it
        # still grows: the clean50 distill run (4622/4645, 4 workers x 32 ranks)
        # went 288 -> 545 GiB of host memory between steps 5600 and 10000 and
        # was OOM-killed at --mem=600G. Same fix, same knob (IW_MALLOC_TRIM_EVERY).
        self._trim = PeriodicTrim()
        # Its own generator: dataloader workers are forked, and a shared global
        # numpy state would hand every worker the same history lengths.
        # Use_Deterministic=1 swaps the PID seed for a fixed seed (and derives
        # per-worker streams in _reseed_rng) so runs are reproducible.
        self._det_rng_seed = None
        if os.environ.get("Use_Deterministic", "").strip().lower() in (
                "1", "true", "yes", "on"):
            self._det_rng_seed = int(os.environ.get("IW_DATA_SEED", "1234"))
            self._rng_worker = None
            self.rng = np.random.default_rng(self._det_rng_seed)
        else:
            self.rng = np.random.default_rng(0x51F7 + os.getpid())
        self.strict = bool(strict)
        self.proprio_jitter_m = float(proprio_jitter_m)
        self.proprio_drop = float(proprio_drop)
        self.photometric = photometric
        #: Appearance-only randomization from `datasets/transforms/appearance.py`
        #: (the clean-to-random preset).  Kept as its own slot next to
        #: `photometric` so the two can be toggled independently and compared.
        #: GEOMETRY-FREE IS A HARD REQUIREMENT, checked at construction: see
        #: `assert_geometry_free_appearance_augmentation`.
        self.appearance_augmentation = appearance_augmentation
        if appearance_augmentation is not None:
            assert_geometry_free_appearance_augmentation(appearance_augmentation)
        self.proprio_norm = proprio_norm
        # Given a PromptBuilder, the processor runs HERE -- in a dataloader
        # worker -- instead of once per step in the training process. With eight
        # ranks that difference is the throughput.
        self.pb = prompt_builder
        #: Keep the head camera's current frame as `head_rgb` for the
        #: distillation teachers. Off by default: the `self.pb` block in
        #: `__getitem__` drops the decoded views once the prompt exists, and an
        #: ordinary run must not pay to ship a frame nothing reads.
        self.keep_head_rgb = False
        #: Keep the first N camera views' current frame as `views_rgb`
        #: [N, 3, H, W] (pm1) for the Spatial-Forcing teacher, which sees every
        #: supervised camera together. 0 = off, same reasoning as above.
        self.keep_views_rgb = 0
        #: ...resized (area) to this (H, W) in the worker, so views of different
        #: sizes stack -- RoboTwin's wrists decode at 256x320, the head at
        #: 480x640 -- and the pipe carries the teacher's input size, not 4x it.
        #: (240, 320) is the teacher's run size for a 15x20 head grid.
        self.views_rgb_hw = (240, 320)
        #: Ground-truth depth + cameras of the current frame for the trainable
        #: geo stream's reconstruction loss (robotwin_recon_targets.
        #: RoboTwinReconTargets). None = off. Emits recon_depth / recon_valid /
        #: recon_K / recon_E / recon_agree, for the first keep_views_rgb views.
        self.recon_targets = None
        #: "current" (default) or "verb_end": supervise VGGT's heads with the
        #: ground truth of the frame where the current element ends
        #: (`PrimitiveLabelStore.element_end`) instead of the current frame --
        #: depth AND cameras, so the wrist poses are a forecast too.
        self.recon_frame = "current"
        #: LingBot align teachers (align_queries.py): emit `align_rgb` [2, 3, *align_hw]
        #: uint8 = the head view at the current frame and at the frame where the
        #: current element ends (`PrimitiveLabelStore.element_end`), both after
        #: the paste + photometric augmentation the student saw, plus
        #: `align_fps` = data fps / frames-to-the-end (the video teacher's clip rate).
        #: Needs the recent buffer (its decoder reads the future frame). Off by default.
        self.keep_align_rgb = False
        self.align_hw = (224, 224)
        #: Latent-CoT labels (latent_cot.CotLabelStore). Set by the trainer when
        #: --latent-cot is on; the prompt then carries the CoT tail.
        self.cot_store = None
        #: Product name + SKU image (product_store.ProductStore, 2026-11-26). Set by the
        #: trainer when --product-sidecar is on: the SKU image goes right after the current
        #: views (before the recent frames) and the task gets ". product: <name>".
        self.product_store = None
        #: Object-paste augmentation (transforms/robotwin_paste.RoboTwinPaste),
        #: TRAINING only, applied to the head view and its recent frames before
        #: the photometric jitter so the pasted pixels are jittered with the scene.
        self.paste = None
        #: target_frame="cam" (control/camera_frame.py): the recording camera,
        #: and the camera-rotation augmentation (TRAINING only) -- a sample is
        #: re-rendered, with probability `cam_rot_aug_p`, as seen by the head
        #: camera turned up to `cam_rot_aug_deg` about its own centre. Set by
        #: the trainer.
        self.cam_frame = None
        if getattr(self.spec, "is_cam_frame", False):
            from ...control.camera_frame import CameraFrame
            self.cam_frame = CameraFrame.from_json(self.spec.camera_frame)
        self.cam_rot_aug_deg = 0.0
        self.cam_rot_aug_p = 0.0
        #: --stack qwen_flux3: precomputed DA3 depth (da3_depth_cache.Da3DepthCache). None = off.
        #: Emits `wam_depth_cur` (current frame) and `wam_depth_end` (where the current element
        #: ends, `PrimitiveLabelStore.element_end`), each a [288, 256] FLUX3 canvas in [-1, 1].
        self.depth_cache = None
        self._rng = np.random.default_rng(int(jitter_seed))
        self._warned = False

    @property
    def training(self) -> bool:
        return bool(getattr(self.base, "is_training_set", True))

    def __len__(self):
        return len(self.base)

    def normalizer_json(self):
        return self.norm.to_json()

    def _resample_excluded(self, idx: int, ep: int, fr: int) -> dict[str, Any]:
        """Another base sample whose (episode, frame) is not excluded."""
        T = max(1, int(self.store.n_frames.get(ep, 0)) or 1)
        spans = self.store.exclude.get(ep, [])
        ok = [f for f in range(T) if not any(a <= f <= b for a, b in spans)]
        n = len(self.base)
        for _ in range(4):
            if ok:
                f2 = int(ok[self.rng.integers(len(ok))])
                j = idx - fr + f2
                if 0 <= j < n:
                    s2 = self.base[j]
                    if (int(s2.get("episode_index", -1)) == ep
                            and int(s2.get("frame_index", -1)) == f2):
                        return s2
            j = int(self.rng.integers(n))
            s2 = self.base[j]
            e2, f2 = s2.get("episode_index"), s2.get("frame_index")
            if e2 is not None and f2 is not None and not self.store.excluded(int(e2), int(f2)):
                return s2
        return s2

    def _reseed_rng(self) -> None:
        """Use_Deterministic: per-worker stream derived from one fixed seed."""
        if self._det_rng_seed is None:
            return
        wi = torch.utils.data.get_worker_info()
        wid = 0 if wi is None else int(wi.id)
        if self._rng_worker != wid:
            self.rng = np.random.default_rng(
                np.random.SeedSequence([self._det_rng_seed, wid]))
            self._rng_worker = wid

    def __getitem__(self, idx) -> dict[str, Any]:
        self._reseed_rng()
        s = self.base[idx]
        ep, fr = s.get("episode_index"), s.get("frame_index")
        if ep is None or fr is None:
            msg = ("PrimitiveVideoDataset needs episode_index and frame_index on the "
                   "base sample to join the labels. RobotVideoDataset emits them when "
                   "`emit_index_keys=True` (or when reason_annotations_dir is set); set "
                   "one rather than falling back to a positional guess -- a wrong join "
                   "produces labels that look fine and train smoothly.")
            if self.strict:
                raise KeyError(msg)
            if not self._warned:
                print("[primitive] " + msg)
                self._warned = True
            return s

        # Labels may EXCLUDE frame spans (piper v20 `exclude_frames`: a missed
        # grasp attempt that was re-done; the object may have moved, so those
        # observations must not be paired with the final grasp's target).
        # The base dataset enumerates every frame, so an excluded one is
        # swapped for another frame of the same episode: the base index is
        # frame-contiguous per episode in practice, and the swap is VERIFIED
        # on the joined keys; if that fails, any other sample will do.
        if self.store.excluded(int(ep), int(fr)):
            s = self._resample_excluded(idx, int(ep), int(fr))
            ep, fr = s.get("episode_index"), s.get("frame_index")

        # The camera this sample is expressed in: (A, b) world -> camera for
        # the metric quantities, H for the image-space ones (None = unrotated).
        xf, H_aug = None, None
        if self.cam_frame is not None:
            from ...control import camera_frame as cf
            cam = self.cam_frame
            if (self.training and self.cam_rot_aug_deg > 0
                    and self.rng.random() < self.cam_rot_aug_p):
                R_aug = cf.random_rotation(self.rng, self.cam_rot_aug_deg)
                cam = cam.rotated(R_aug)
                H_aug = cf.rotation_homography_norm(R_aug, cam.fovy_deg, cam.ref_hw)
            xf = cam.world_to_cam()

        ref, proprio, ref_r6 = None, None, None
        if self.kin is not None:
            raw = s.get("state_raw")
            if raw is None and self.state_source is not None:
                raw = self.state_source(int(ep), int(fr))
            if raw is None:
                raise KeyError(
                    "kin was given but there is no raw state: the base sample carries "
                    "no `state_raw` and no `state_source` was configured. The proprio "
                    "feature and the waypoint re-referencing both need the RAW joint "
                    "vector at the query frame; the normalised `proprio` field is not "
                    "a substitute.")
            from ...control.proprio import F_XYZ, build_proprio
            # Joint angles ride along ONLY for a joint-space action head -- see
            # control/proprio.py's F_JOINTS for why that is an exception and not
            # a default. `proprio_dim` on the policy is derived from the same
            # spec, so the two cannot drift.
            proprio = build_proprio(np.asarray(raw), self.kin, self.spec.is_chunk)
            # Body joints (spec.body_dim, G2's waist): the raw row's columns
            # 14:14+B by convention (they follow the two 7-wide arm blocks),
            # appended to BOTH arm rows so ProprioEncoder stays per-arm. Radians,
            # unnormalised, like the joint block of the chunk ablations.
            body = None
            bd = int(getattr(self.spec, "body_dim", 0) or 0)
            if bd:
                rr = np.asarray(raw, dtype=np.float64).reshape(-1)
                if rr.size < 14 + bd:
                    raise ValueError("spec.body_dim=%d but the raw state row has %d columns "
                                     "(need the 14 arm columns + %d body joints; set the "
                                     "embodiment's state_column)" % (bd, rr.size, bd))
                body = rr[14:14 + bd].astype(np.float32)
                proprio = np.concatenate(
                    [proprio, np.broadcast_to(body, (proprio.shape[0], bd))], -1).astype(np.float32)
            # Drop the whole proprio vector sometimes.
            #
            # Measured on a trained checkpoint: blanking proprio costs 18.0
            # points of verb accuracy and blanking the image costs 15.2 -- the
            # two are REDUNDANT, either alone carries most of the decision. That
            # is fine in training, where they always agree because every
            # demonstration succeeds, and wrong in closed loop, where they come
            # apart: a closed gripper at the target pose says "the grasp
            # happened" while the image still shows the object on the table.
            # Dropping it teaches the model to fall back on what it can see.
            # Waist track (spec.n_tracks == 3, G2): the current chest pose from the raw row's waist
            # joints (columns 14:19, the same convention as body_dim) -- the waist's proprio row and
            # its HOLD "stay" target. See control/g2_waist.py.
            waist = None
            dropped = False
            if int(getattr(self.spec, "n_tracks", 2)) == 3:
                from ...control.g2_waist import WAIST_DIM, chest_from_joints
                rr = np.asarray(raw, dtype=np.float64).reshape(-1)
                if rr.size < 14 + WAIST_DIM:
                    raise ValueError("the waist track needs the waist joints at raw state columns "
                                     "14:19 (set the embodiment's state_column); got %d columns"
                                     % rr.size)
                waist = chest_from_joints(rr[14:14 + WAIST_DIM]).astype(np.float32)
            if self.proprio_drop > 0 and self.training and \
                    self.rng.random() < self.proprio_drop:
                proprio = np.zeros_like(proprio)
                dropped = True
            elif self.proprio_jitter_m > 0 and self.training:
                proprio[:, F_XYZ] += self._rng.normal(
                    0.0, self.proprio_jitter_m, size=(proprio.shape[0], 3)).astype(proprio.dtype)
            # READ BACK OUT of proprio, never from the untouched FK pose: the
            # target has to be re-referenced to the pose the MODEL IS TOLD it is
            # at, or the jitter teaches the opposite of what it is for.
            #
            # `.copy()` because this is where the two consumers part company:
            # the LABEL pipeline needs METRES (it subtracts this from a metric
            # world position), the MODEL wants the standardised input. A view
            # here plus an in-place normalise below would rescale every target
            # by 1/scale with nothing failing.
            ref = proprio[:, F_XYZ].copy()
            # v9: the idle arm's "stay" target is its current orientation --
            # only when the model is actually told that orientation (not on
            # a proprio-dropped sample, where a zero target would be a lie).
            from ...control.proprio import F_ROT6
            if bool(np.any(proprio)):
                ref_r6 = proprio[:, F_ROT6].copy()
                # `ref`/`ref_r6` stay WORLD (the labels are; the store moves
                # both together). A dropped, all-zero proprio stays zero.
                if xf is not None:
                    from ...control.camera_frame import xform_proprio
                    proprio = xform_proprio(proprio, *xf)
            if self.proprio_norm is not None:
                proprio = self.proprio_norm.apply(proprio)
            if waist is not None:
                # Appended AFTER the arm normaliser (it touches xyz dims 0:3 of every row it is
                # given and its statistics are the arms'); raw radians / metres in dims 0:5.
                wrow = np.zeros((1, proprio.shape[-1]), dtype=np.float32)
                if not dropped:
                    wrow[0, :waist.shape[0]] = waist
                proprio = np.concatenate([proprio, wrow], 0).astype(np.float32)

        extra = {}
        if self.kin is not None and body is not None:
            extra["ref_body"] = body
        if self.kin is not None and waist is not None and not dropped:
            extra["ref_waist"] = waist
        w = dict(self.store.get(int(ep), int(fr), ref_xyz=ref, ref_r6=ref_r6, xform=xf, **extra))
        if H_aug is not None:
            # The anchor is a normalised head-image point; it moves with the
            # image and is dropped from supervision once it leaves the frame.
            # anchor[..., 2] is the world height of the terminal and has no
            # pixel meaning, so it is left alone.
            from ...control.camera_frame import apply_homography, inside01
            a = w["anchor"].copy()
            uv, front = apply_homography(H_aug, a[..., 0:2].reshape(-1, 2))
            ok = w["anchor_ok"].reshape(-1) & front & inside01(uv)
            a[..., 0:2] = np.where(ok[:, None], uv, a[..., 0:2].reshape(-1, 2)
                                   ).reshape(a[..., 0:2].shape).astype(a.dtype)
            w["anchor"], w["anchor_ok"] = a, ok.reshape(w["anchor_ok"].shape)
        # How many completed elements the model is allowed to see, sampled per
        # sample rather than fixed.
        #
        # This is the test-time distribution, not augmentation: at the first
        # replan of an episode there IS no history, at the second there is one,
        # and so on. Training always-full would make the opening steps -- the
        # ones that set up everything after -- the rarest input the model sees.
        # k = 0 doubles as the dropout that keeps the visual path alive: the
        # history determines the next element 92.5% of the time, which is cheap
        # enough that gradient descent would otherwise route verb prediction
        # entirely through it and let the image features feeding the slot tower
        # go stale.
        hist = self.store.history_at(int(ep), int(fr), self.history_pad)
        keep = int(self.rng.integers(0, self.spec.n_history + 1))
        if keep < self.spec.n_history:
            hist = hist.copy()
            hist[: self.spec.n_history - keep] = self.history_pad
        w["history"] = hist
        w["slots"] = self.norm.apply(w["slots"], w["slot_type"], w["slot_mask"])
        for k in PRIM_KEYS:
            s["prim_" + k] = torch.from_numpy(np.ascontiguousarray(w[k]))
        if proprio is not None:
            s["prim_proprio"] = torch.from_numpy(np.ascontiguousarray(proprio))
        if self.recent is not None:
            frames, dt, valid = self.recent.load(int(ep), int(fr))
            s["recent_frames"] = frames
            s["recent_dt_index"] = dt
            s["recent_valid"] = valid
        if self.keep_align_rgb:
            if self.recent is None:
                raise RuntimeError("keep_align_rgb needs the recent buffer (its video "
                                   "decoder reads the element-end head frame)")
            if H_aug is not None or self.appearance_augmentation is not None:
                raise RuntimeError("keep_align_rgb is not wired for the camera-turn or "
                                   "appearance augmentations")
            tf = int(self.store.element_end(int(ep), int(fr)))
            if tf < int(fr):
                raise ValueError("element_end %d before frame %d (episode %d)" % (tf, fr, ep))
            cam = self.recent.spec.camera
            fut = self.recent.ds._query_videos({cam: [tf / self.recent.fps]}, int(ep))[cam]
            if fut.ndim == 3:
                fut = fut.unsqueeze(0)
            s["future_head"] = fut.float()                       # [1, 3, H, W], unit
            s["align_fps"] = float(self.recent.fps) / max(1, tf - int(fr))
            s["align_tf"] = tf

        # Photometric augmentation LAST, and over the whole observation at once.
        #
        # It has to sit here rather than in the base dataset's `video_augmentation`
        # because that hook never sees the recent frames -- they arrive from
        # RecentBuffer on their own path -- and it re-samples its parameters per
        # camera. Either would put a photometric STEP between the current view and
        # the frames it is supposed to be compared against, and the recent buffer's
        # entire purpose is to make motion observable. One draw, every view, every
        # frame. Noise is the exception and is drawn per frame, because shot noise
        # really is temporally uncorrelated.
        if self.paste is not None and self.training:
            self.paste.apply_sample(s, int(ep), self.rng)

        if H_aug is not None:
            # AFTER the paste (pasted objects are part of the scene the turned
            # camera sees), BEFORE the photometric jitter. Head view only: the
            # wrist cameras ride on the arms, not on the head.
            if self.recon_targets is not None:
                raise RuntimeError("camera-rotation augmentation and recon_targets "
                                   "cannot be combined: the depth/K/E targets are "
                                   "for the unrotated camera")
            from ...control.camera_frame import warp_image
            views = s.get("video_views")
            if views is not None:
                v0 = views[0]                                   # [C, T, h, w]
                s["video_views"] = [warp_image(v0.permute(1, 0, 2, 3), H_aug)
                                    .permute(1, 0, 2, 3).contiguous()] + list(views[1:])
            elif s.get("video") is not None:
                raise RuntimeError("camera-rotation augmentation needs separate "
                                   "camera views (video_views), got a tiled `video`")
            rf = s.get("recent_frames")
            if rf is not None:
                # The recent frames are the HEAD view at earlier times; the
                # turned camera saw them turned too. Invalid slots are zeros
                # and stay zeros.
                s["recent_frames"] = warp_image(rf, H_aug)

        if self.recon_targets is not None:
            # BEFORE the photometric jitter (the agreement mask compares colours)
            # and AFTER any paste (pasted pixels then fail the agreement test and
            # drop out of the depth loss instead of being taught the table's depth).
            views = s.get("video_views")
            n = int(self.keep_views_rgb)
            if not n or not views or len(views) < n:
                raise RuntimeError("recon_targets needs keep_views_rgb > 0 and that many "
                                   "camera views on the sample (got %d views, keep %d)"
                                   % (len(views) if views else 0, n))
            hw = tuple(int(x) for x in self.views_rgb_hw)
            cur = []
            for v in views[:n]:
                f = (v[:, 0] if v.dim() == 4 else v).float()
                if tuple(f.shape[-2:]) != hw:
                    f = torch.nn.functional.interpolate(f[None], size=hw, mode="area")[0]
                cur.append(((f + 1.0) * 0.5).clamp(0.0, 1.0).numpy())
            tg = self.recon_targets.get(int(ep), int(fr), views01=np.stack(cur))
            if self.recon_frame == "verb_end":
                # The model sees frame `fr` but is supervised on `tf`; there
                # is no image of `tf` to compare colours against, so the
                # agreement test runs on the CURRENT frame and only its
                # head-camera result carries over (the head camera is fixed:
                # a pasted crop covers the same pixels at `tf`; the wrists
                # move, so theirs cannot be mapped and stay unmasked).
                tf = int(self.store.element_end(int(ep), int(fr)))
                fut = self.recon_targets.get(int(ep), tf, views01=None)
                pasted = (~tg["valid"][0]) & (tg["depth"][0] > 0)
                fut["valid"][0] &= ~pasted
                fut["agree"] = tg["agree"]
                tg = fut
            elif self.recon_frame != "current":
                raise ValueError("recon_frame must be 'current' or 'verb_end', got %r"
                                 % self.recon_frame)
            s["recon_depth"] = torch.from_numpy(tg["depth"])
            s["recon_valid"] = torch.from_numpy(tg["valid"])
            s["recon_K"] = torch.from_numpy(tg["K"])
            s["recon_E"] = torch.from_numpy(tg["E"])
            s["recon_agree"] = torch.from_numpy(tg["agree"])

        if self.photometric is not None and self.training:
            jit = PhotometricJitter(self.photometric, self.rng)
            views = s.get("video_views")
            if views is not None:
                # [C, T, h, w] -- CHANNEL first, time second. torchvision reads
                # the second-to-last axis as channels, so a view handed over
                # as-is arrives as a T-channel image and is rejected (or worse,
                # silently mangled when T happens to be 3).
                s["video_views"] = [
                    jit(v.permute(1, 0, 2, 3), cam=i,
                        source_range="pm1").permute(1, 0, 2, 3)
                    for i, v in enumerate(views)]
            elif s.get("video") is not None:
                s["video"] = jit(s["video"], cam=0, source_range="pm1")
            rf = s.get("recent_frames")
            if rf is not None:
                # Camera 0: the recent frames are the HEAD view at earlier times,
                # so they take the head's offset, not one of their own.
                s["recent_frames"] = jit(rf, cam=0, source_range="unit")
            fh = s.get("future_head")
            if fh is not None:
                # the head view at the element end: same camera, same draw
                s["future_head"] = jit(fh, cam=0, source_range="unit")

        # Appearance randomization LAST, on the same three pixel fields and
        # before `pb.build` reads them, for the two reasons that put the
        # photometric jitter here: the recent frames do not pass through the
        # base dataset's hook, and the prompt/VLM teachers must see the SAME
        # image the model is trained on.  It runs after the photometric jitter
        # rather than instead of it so the two can be ablated independently.
        # No `transform_cot` here on purpose: this augmentation moves no
        # coordinate (enforced at construction), and `transform_cot` is what the
        # camera-turn branch needs for the CoT's image-space boxes/points.
        if self.appearance_augmentation is not None:
            apply_appearance_augmentation(self.appearance_augmentation, s,
                                          training=self.training)

        if self.pb is not None:
            from .primitive_batch import sample_images, strip_video_prompt
            cot = (self.cot_store.get(int(ep), int(fr))
                   if self.cot_store is not None else None)
            if cot is not None and xf is not None:
                # Same frame as every other metric quantity (`delta` is a
                # world-frame vector), same image as every other pixel.
                from ...control.camera_frame import transform_cot
                cot = transform_cot(cot, H=H_aug, A=xf[0])
            imgs = sample_images(s, self.pb.n_recent)
            task = strip_video_prompt(s.get("instruction", ""))
            if self.product_store is not None:
                n_views = len(s["video_views"]) if s.get("video_views") is not None else 1
                task, sku_img, shown = self.product_store(int(ep), task, training=self.training)
                imgs.insert(n_views, sku_img)
                s["sku_shown"] = bool(shown)
                if not getattr(self, "_product_logged", False):     # once per worker: what the prompt holds
                    self._product_logged = True
                    print("[product] ep %d: %d images (%d views + SKU %s + %d recent), task %r"
                          % (int(ep), len(imgs), n_views, "shown" if shown else "blank",
                             len(imgs) - n_views - 1, task), flush=True)
            s["prompt"] = self.pb.build(imgs, task=task, cot=cot)
            # THE DISTILLATION TEACHERS ARE THE ONE DOWNSTREAM READER, and the
            # pops below would take their input away -- job 4620 died right here
            # ("the loader yields no video_views"), and had the PCA fit not had
            # a guard it would have trained a silent no-op arm: `to_device` and
            # `PrimitiveTrainStep` BOTH skip the term when the key is absent.
            # Keep only the head view's CURRENT frame ([3, H, W], still "pm1"),
            # not three views x num_frames, so the worker->trainer pipe grows by
            # a fifteenth of the decoded observation rather than by all of it.
            # Frame 0 and view 0 for the same reasons `sample_images` uses them:
            # frame 0 is the frame the labels are keyed on, and index 0 is the
            # head camera by `ROBOTWIN_CAMERAS` order.
            if self.keep_head_rgb:
                views = s.get("video_views")
                v = views[0] if views else s.get("video")
                if v is None:
                    raise RuntimeError(
                        "keep_head_rgb is set but the sample carries neither "
                        "video_views nor video, so the distillation teachers "
                        "cannot be shown the head view the student saw")
                s["head_rgb"] = (v[:, 0] if v.dim() == 4 else v).clone()
            if self.keep_align_rgb:
                # current = the head view frame 0 the prompt was built from
                # (pm1), future = the element-end frame; both stretched to the
                # teachers' 224x224 (LingBot feeds 224x224 frames), 0..255 uint8.
                views = s.get("video_views")
                v = views[0] if views else s.get("video")
                fh = s.pop("future_head", None)
                if v is None or fh is None:
                    raise RuntimeError("keep_align_rgb: the sample lost its head view "
                                       "or its element-end frame")
                cur = ((v[:, 0] if v.dim() == 4 else v).float() + 1.0) * 0.5
                pair = torch.stack([cur, fh[0].float()])
                pair = torch.nn.functional.interpolate(
                    pair, size=tuple(int(x) for x in self.align_hw), mode="bilinear",
                    align_corners=False, antialias=True)
                s["align_rgb"] = (pair.clamp(0, 1) * 255.0).round().to(torch.uint8)
            if self.keep_views_rgb:
                # Frame 0 of each of the first N views, in ROBOTWIN_CAMERAS
                # order -- the SAME order `sample_images` lays them into the
                # prompt, which is what lets the student's k-th image grid be
                # compared with the teacher's k-th view. Taken AFTER the
                # photometric block, so teacher and student see one image.
                views = s.get("video_views")
                n = int(self.keep_views_rgb)
                if not views or len(views) < n:
                    raise RuntimeError(
                        "keep_views_rgb=%d but the sample carries %d camera views; "
                        "the alignment teacher needs every supervised camera"
                        % (n, len(views) if views else 0))
                hw = tuple(int(x) for x in self.views_rgb_hw)
                frames = []
                for v in views[:n]:
                    f = (v[:, 0] if v.dim() == 4 else v).float()
                    if tuple(f.shape[-2:]) != hw:
                        f = torch.nn.functional.interpolate(
                            f[None], size=hw, mode="area")[0]
                    frames.append(f)
                s["views_rgb"] = torch.stack(frames)
            s.pop("video_views", None)
            s.pop("video", None)
            s.pop("recent_frames", None)
            s.pop("future_head", None)
        if self.depth_cache is not None:
            tf = int(self.store.element_end(int(ep), int(fr)))
            s["wam_depth_cur"] = self.depth_cache.canvas(int(ep), int(fr))
            s["wam_depth_end"] = self.depth_cache.canvas(int(ep), tf)
        self._trim.tick()
        return s


def split_primitive_batch(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Pull the prim_* tensors back out of a collated batch."""
    return {k[len("prim_"):]: v for k, v in batch.items() if k.startswith("prim_")}
