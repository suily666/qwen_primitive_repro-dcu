"""A base dataset that serves RGB, state and DEPTH from one HDF5 frame.

This is the other half of `robotwin_depth_source.py`. Labels built there are
keyed to `(task, hdf5_episode)`; this reads the images for those same keys, so
the whole sample -- observation, proprio, label, and depth -- comes from ONE
file at ONE frame index.

WHY IT EXISTS
-------------
The depth branch currently samples a RANDOM frame from a DIFFERENT episode and
runs a SECOND backbone forward on it, with no proprio, no history and no verb
tokens. Not a design choice: the `robotwin2.0` LeRobot export and
RobotTwin2.0-Depth cannot be joined (measured frame-count match rate 1.4%, see
`depth_loader.py`), so there was no way to ask for "the depth of the frame
this batch is looking at". Reading both from the depth dataset removes the
question. Three consequences, in order of how much they matter:

  1. The depth tower's representation can be used AT INFERENCE, because the
     depth now describes the observation the policy is acting on. That is the
     one thing Faster-WAM (arXiv 2608.04404) identifies as the difference
     between an auxiliary that helps and one that does not.
  2. One backbone forward instead of two (measured 4.1 s/step -> ~1.0).
  3. The shared trunk stops being trained on two different prompt geometries.

DECODING
--------
Frames are per-frame JPEG blobs inside the HDF5, so an arbitrary frame costs
one decode and no seeking. That is why `RecentBuffer` is reused VERBATIM here
via a `_query_videos` shim rather than reimplemented: its index maths (dt
quantisation, out-of-range clamping, the validity mask) is already debugged,
and only the decoding underneath it needed to change.
"""
from __future__ import annotations

import io
import os
import threading
from collections import OrderedDict

import numpy as np
import torch

#: LeRobot camera keys -> RobotTwin2.0-Depth group names. Accepting the
#: LeRobot spelling means `RecentBufferSpec`'s default camera and
#: `ROBOTWIN_CAMERAS` keep working unchanged.
CAMERA_ALIASES = {
    "cam_high": "head_camera",
    "cam_left_wrist": "left_camera",
    "cam_right_wrist": "right_camera",
    "cam_front": "front_camera",
}
MM_PER_M = 1000.0


def resolve_camera(key: str) -> str:
    k = str(key)
    if k.startswith("observation.images."):
        k = k[len("observation.images."):]
    return CAMERA_ALIASES.get(k, k)


class _FileCache:
    """Open HDF5 handles, LRU'd per worker. h5py handles are not fork-safe, so
    this is deliberately per-instance and populated lazily AFTER the worker
    forks -- a handle opened in the parent and used in a child returns silent
    garbage rather than an error."""

    def __init__(self, size: int = 16):
        self._lock = threading.Lock()
        self._cache: OrderedDict = OrderedDict()
        self._size = int(size)
        self._pid = os.getpid()

    def get(self, path):
        import h5py
        if os.getpid() != self._pid:          # forked: drop the parent's handles
            self._cache.clear()
            self._pid = os.getpid()
        with self._lock:
            f = self._cache.pop(path, None)
            if f is not None:
                self._cache[path] = f
                return f
        f = h5py.File(path, "r")
        with self._lock:
            self._cache[path] = f
            while len(self._cache) > self._size:
                _, old = self._cache.popitem(last=False)
                try:
                    old.close()
                except Exception:             # noqa: BLE001 -- closing is best effort
                    pass
        return f


class RoboTwinDepthVideoDataset(torch.utils.data.Dataset):
    """`build_base_dataset`'s role, backed by RobotTwin2.0-Depth.

    Emits exactly what `PrimitiveVideoDataset` and `sample_images` need:
    `video_views` (head first, [-1, 1]), the `episode_index`/`frame_index` join
    keys, `instruction`, and -- free here, because it is in the same file --
    `state_raw`, which removes the need for a separate parquet state source.
    """

    def __init__(self, source, *, cameras=("cam_high", "cam_left_wrist", "cam_right_wrist"),
                 head_hw=(480, 640), wrist_hw=(256, 320), num_frames: int = 1,
                 episode_index_filter=None, sample_index_stride: int = 1,
                 training: bool = True, with_depth: bool = False,
                 depth_camera: str = "cam_high", depth_grid_hw=(15, 20),
                 file_cache: int = 16):
        self.src = source
        self.cameras = [resolve_camera(c) for c in cameras]
        self.head_hw = tuple(int(x) for x in head_hw)
        self.wrist_hw = tuple(int(x) for x in wrist_hw)
        self.num_frames = int(num_frames)
        self.is_training_set = bool(training)
        self.fps = float(source.fps)
        self.with_depth = bool(with_depth)
        self.depth_camera = resolve_camera(depth_camera)
        self.depth_grid_hw = (int(depth_grid_hw[0]), int(depth_grid_hw[1]))
        self._files = _FileCache(file_cache)
        self._len_cache: dict[int, int] = {}

        keep = None
        if episode_index_filter is not None:
            keep = {int(e) for e in episode_index_filter}
        self.episodes = [int(e["episode_index"]) for e in source.episodes()
                         if keep is None or int(e["episode_index"]) in keep]
        if not self.episodes:
            raise ValueError("episode_index_filter kept no episodes")

        stride = max(1, int(sample_index_stride))
        self.index: list[tuple[int, int]] = []
        for ep in self.episodes:
            n = self.n_frames_in_episode(ep)
            self.index.extend((ep, f) for f in range(0, n, stride))

    # ── low-level reads ──────────────────────────────────────────────────────
    def _file(self, episode_index):
        task, local = self.src.locate(int(episode_index))
        return self._files.get(self.src._path(task, local))

    def n_frames_in_episode(self, episode_index) -> int:
        e = int(episode_index)
        n = self._len_cache.get(e)
        if n is None:
            f = self._file(e)
            # The LABELS truncate the last frame (action = state[t+1] needs a
            # successor, so the LeRobot export has one fewer). Matching that
            # here is what keeps a frame index meaning the same thing on both
            # sides of the join.
            n = int(f["joint_action/vector"].shape[0]) - 1
            self._len_cache[e] = n
        return n

    def _rgb(self, episode_index, camera, frames):
        from PIL import Image
        f = self._file(episode_index)
        ds = f["observation/%s/rgb" % camera]
        out = []
        for fr in frames:
            blob = ds[int(fr)]
            out.append(np.asarray(
                Image.open(io.BytesIO(bytes(blob))).convert("RGB"), dtype=np.uint8))
        return np.stack(out)

    def state(self, episode_index, frame_index=None):
        f = self._file(episode_index)
        st = np.asarray(f["joint_action/vector"], dtype=np.float64)
        return st if frame_index is None else st[int(frame_index)]

    def __call__(self, episode_index, frame_index):
        """`RawStateSource`'s signature, so this object can BE the state source.

        One reader for frames and state rather than two pointed at two trees:
        the proprio normaliser and the label pipeline then cannot end up on
        different numbers, which is the failure `RawStateSource`'s own
        docstring exists to prevent.
        """
        return self.state(episode_index, frame_index)

    def depth_stats(self, n_samples: int = 256, seed: int = 12345):
        """(mean, std) of valid depth in METRES, for standardising the target.

        Measured from THIS dataset's own episodes -- so on the training split
        it cannot read anything the holdout contains. Seeded and drawn from
        `self.index`, so every rank derives bit-identical numbers with no
        collective.
        """
        rng = np.random.default_rng(int(seed))
        tot = tot_sq = 0.0
        n = 0
        for i in rng.integers(0, len(self.index), size=int(n_samples)):
            ep, fr = self.index[int(i)]
            d, v = self.depth(ep, fr)
            vals = d[v].astype(np.float64)
            if not vals.size:
                continue
            tot += float(vals.sum())
            tot_sq += float((vals ** 2).sum())
            n += int(vals.size)
        if n == 0:
            return 0.0, 1.0
        mean = tot / n
        var = max(tot_sq / n - mean * mean, 0.0)
        return float(mean), float(max(var ** 0.5, 1e-3))

    def depth(self, episode_index, frame_index, camera=None):
        """-> (depth in METRES [H, W], valid [H, W]). 0 is RoboTwin's invalid
        marker, as in `depth_loader.py`."""
        f = self._file(episode_index)
        raw = f["observation/%s/depth" % (camera or self.depth_camera)][int(frame_index)]
        return raw.astype(np.float32) / MM_PER_M, raw > 0

    # ── the RecentBuffer shim ────────────────────────────────────────────────
    def _query_videos(self, request: dict, episode_index: int):
        """Timestamps -> frames in [0, 1], the contract `RecentBuffer.load`
        expects from a LeRobot dataset. Reusing its `plan()` rather than
        reimplementing the dt maths is the whole point of this shim."""
        out = {}
        n = self.n_frames_in_episode(episode_index)
        for key, times in request.items():
            frames = [min(max(0, int(round(float(t) * self.fps))), n - 1) for t in times]
            arr = self._rgb(episode_index, resolve_camera(key), frames)
            t = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
            out[key] = t
        return out

    # ── Dataset ──────────────────────────────────────────────────────────────
    def __len__(self):
        return len(self.index)

    def _view(self, episode_index, camera, frame, hw):
        arr = self._rgb(episode_index, camera, [frame] * self.num_frames)
        t = torch.from_numpy(arr).permute(3, 0, 1, 2).float() / 255.0   # [C, T, H, W]
        if tuple(t.shape[-2:]) != tuple(hw):
            t = torch.nn.functional.interpolate(
                t.permute(1, 0, 2, 3), size=tuple(hw), mode="bilinear",
                align_corners=False).permute(1, 0, 2, 3)
        return t * 2.0 - 1.0          # `sample_images` decodes with source_range="pm1"

    def __getitem__(self, idx):
        ep, fr = self.index[int(idx)]
        views = [self._view(ep, cam, fr, self.head_hw if i == 0 else self.wrist_hw)
                 for i, cam in enumerate(self.cameras)]
        s = {
            "video_views": views,
            "episode_index": int(ep),
            "frame_index": int(fr),
            # Free here, and it is the SAME array the labels were built from --
            # so proprio and the waypoints cannot drift apart via a second
            # reader pointed at a different column.
            "state_raw": self.state(ep, fr).astype(np.float64),
            "instruction": self.src.pick_instruction(ep) or "",
        }
        if self.with_depth:
            from .depth_loader import pool_to_grid
            d, v = self.depth(ep, fr)
            g, gv = pool_to_grid(d, v, self.depth_grid_hw)
            s["depth"] = torch.from_numpy(g)
            s["depth_valid"] = torch.from_numpy(gv)
        return s


def build_robotwin_depth_dataset(root=None, split="aloha-agilex_clean_50", *,
                                 training: bool = True, num_frames: int = 1,
                                 head_hw=(480, 640), wrist_hw=(256, 320),
                                 episode_index_filter=None, sample_index_stride: int = 1,
                                 with_depth: bool = False, depth_grid_hw=(15, 20),
                                 cameras=("cam_high", "cam_left_wrist", "cam_right_wrist")):
    """Drop-in for `build_base_dataset` when the labels came from
    `--source robotwin_hdf5`."""
    from ..robotwin_depth_source import DEFAULT_ROOT, RoboTwinDepthSource
    src = RoboTwinDepthSource(root or DEFAULT_ROOT, split)
    return RoboTwinDepthVideoDataset(
        src, cameras=cameras, head_hw=head_hw, wrist_hw=wrist_hw,
        num_frames=num_frames, episode_index_filter=episode_index_filter,
        sample_index_stride=sample_index_stride, training=training,
        with_depth=with_depth, depth_grid_hw=depth_grid_hw)
