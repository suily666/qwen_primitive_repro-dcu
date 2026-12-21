"""The recent-frame buffer: short-baseline motion evidence.

NOT the memory keyframes.  Those are event-selected, pooled to 4x4 = 16 tokens,
and exist to carry long-horizon semantics.  This is the opposite end of the
trade: three head frames at a short, fixed stride, at full spatial detail,
whose only job is to make motion observable.

The two cannot share a mechanism.  A conveyor at 0.5 m/s moves 2 cm per frame
at 25 fps, which is 20 px at f = 717; a 4x4 pooling puts each cell at 160 px,
so that displacement is 1/8 of a cell -- not "hard to see", INVISIBLE.

WHY THE GAP IS CARRIED EXPLICITLY
---------------------------------
Speed is displacement divided by dt, and a primitive's duration varies from
half a second to two.  If the frames were indexed by BUFFER SLOT the model
would be told, implicitly and falsely, that the gap is constant, and no amount
of data would recover the true one.  `dt_index` is therefore a real time index
on a fixed quantum, and `valid` marks the slots that do not exist at all --
near the start of an episode there is nothing to look back at.

DECODING
--------
Frames come from the underlying LeRobot dataset's own `_query_videos`, which
decodes every requested timestamp of one video in a single call.  Writing a
second decoder here would mean a second set of codec bugs to chase; the eval
container is already the place where video decoding is known to work.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class RecentBufferSpec:
    n_frames: int = 3
    stride_s: float = 0.08
    """Baseline spacing in SECONDS, not frames.

    The interception-error analysis is in time (a 160-240 ms baseline is what
    keeps the velocity error under ~4%), and the two datasets run at different
    rates -- 50 fps for robotwin2.0, 25 for RoboDojo.  A stride expressed in
    frames silently halves the baseline on one of them.
    """
    camera: str = "observation.images.cam_high"
    resize_hw: tuple = (256, 320)
    time_quantum_s: float = 0.04
    max_dt_index: int = 63

    def offsets(self, fps: float):
        """Frame offsets, oldest first, for this frame rate."""
        step = max(1, int(round(self.stride_s * float(fps))))
        return [-(k + 1) * step for k in range(self.n_frames)][::-1]


def resolve_video_source(ds):
    """Find the object that actually owns `_query_videos`.

    The wrapping is three deep -- RobotVideoDataset -> BaseLerobotDataset ->
    MultiLeRobotDataset -> LeRobotDataset -- and only the innermost one decodes.
    Walking it here rather than at every call site means a caller cannot hand
    over the wrong layer and find out from inside a dataloader worker.
    """
    for _ in range(6):
        if ds is None or hasattr(ds, "_query_videos"):
            break
        nxt = getattr(ds, "lerobot_dataset", None) or getattr(ds, "multi_dataset", None)
        if nxt is None:
            subs = getattr(ds, "_datasets", None)
            if subs and len(subs) > 1:
                raise ValueError(
                    "more than one LeRobot dataset is loaded; the recent buffer would "
                    "have to know which sub-dataset an episode index belongs to, and "
                    "taking the first one silently reads the wrong video")
            nxt = subs[0] if subs else None
        ds = nxt
    if ds is None or not hasattr(ds, "_query_videos"):
        raise AttributeError("no `_query_videos` anywhere under this dataset")
    return ds


class RecentBuffer:
    def __init__(self, lerobot_ds, spec: RecentBufferSpec | None = None, fps: float | None = None):
        self.ds = resolve_video_source(lerobot_ds)
        self.spec = spec or RecentBufferSpec()
        f = fps if fps is not None else getattr(self.ds, "fps", None)
        if not f:
            raise ValueError("RecentBuffer needs the dataset's fps; it is not guessable "
                             "(robotwin2.0 is 50, RoboDojo is 25)")
        self.fps = float(f)

    # -- index maths, deliberately separable from decoding so it can be tested
    #    without a codec ---------------------------------------------------
    def plan(self, frame_index: int, n_frames_in_episode: int | None = None):
        """-> (frame ids, dt_index, valid), oldest first.

        Out-of-range slots are clamped to frame 0 and marked invalid rather than
        dropped: the tensor has to keep its shape, and a masked slot is how the
        rest of this design says "nothing here".
        """
        f = int(frame_index)
        ids, dts, valid = [], [], []
        for off in self.spec.offsets(self.fps):
            g = f + off
            ok = g >= 0
            g = max(0, g)
            if n_frames_in_episode is not None:
                g = min(g, int(n_frames_in_episode) - 1)
            dt = (f - g) / self.fps
            ids.append(g)
            dts.append(min(self.spec.max_dt_index,
                           int(round(dt / self.spec.time_quantum_s))))
            valid.append(bool(ok))
        return ids, np.asarray(dts, dtype=np.int64), np.asarray(valid, dtype=bool)

    def load(self, episode_index: int, frame_index: int,
             n_frames_in_episode: int | None = None):
        """-> (frames [n, 3, h, w] in [0,1], dt_index [n], valid [n]).

        Frames are returned in the same [0, 1] range the observation views use,
        so the caller applies the same normalisation and the buffer cannot end
        up on a different scale from the current frame.
        """
        ids, dts, valid = self.plan(frame_index, n_frames_in_episode)
        ts = [g / self.fps for g in ids]
        out = self.ds._query_videos({self.spec.camera: ts}, int(episode_index))
        frames = out[self.spec.camera]
        if frames.ndim == 3:
            frames = frames.unsqueeze(0)
        h, w = self.spec.resize_hw
        if tuple(frames.shape[-2:]) != (h, w):
            frames = torch.nn.functional.interpolate(
                frames, size=(h, w), mode="bilinear", align_corners=False)
        frames = frames * torch.from_numpy(valid).view(-1, 1, 1, 1).to(frames.dtype)
        return frames, torch.from_numpy(dts), torch.from_numpy(valid)
