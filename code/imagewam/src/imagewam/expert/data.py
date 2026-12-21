"""Training samples for the closed-loop primitive expert (doc section 4.2).

One sample = one expert CALL: (verb, arm, agent condition at the primitive's first
frame, current frame t) -> the next H joint rows of that arm relative to q_t, the
gripper switch class inside the chunk, and the outcome label.

Rows past the primitive's end are padded with the last row of the primitive
("stop"), so a finished primitive is a zero chunk: that is what the structural
completion test (chunk convergence) reads at deploy.

Episodes are decoded whole (3 cameras, PyAV, resized once on decode) so the frozen
encoder can run over an episode's frames once and every call sampled from that
episode reuses the features; see EpisodeBuffer.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

import numpy as np

D = "/cluster/scratch/users/xuzhihua/datasets/robotwin2.0"
CAMS = ("observation.images.cam_high", "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist")
HEAD_WH = (640, 480)                 # anchor_uv pixel frame of the labels
ARM_COLS = {"left": slice(0, 6), "right": slice(7, 13)}
GRIP_COL = {"left": 6, "right": 13}
EXPERT_VERBS = ("MOVE", "GRASP", "PLACE", "PRESS", "EFFECTOR")


@dataclass
class SampleSpec:
    H: int = 16                      # predicted rows per call
    n_exec: int = 8                  # rows executed per call (sets the call index)
    done_tail: int = 4               # extra "already finished" starts past t1
    point_sigma_px: float = 0.0      # oracle-agent noise on the point (head px @640x480)
    verbs: tuple = EXPERT_VERBS


@dataclass
class Episode:
    ep: int
    task: str
    state: np.ndarray                # [T, 14] commanded joint stream
    prims: list
    frames: dict = field(default_factory=dict)   # cam -> uint8 [T, h, w, 3]


def load_index(path):
    return [json.loads(l) for l in open(path)]


def decode_video(path, hw):
    import av
    out = []
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for fr in c.decode(s):
            out.append(fr.reformat(width=hw[1], height=hw[0]).to_ndarray(format="rgb24"))
    return np.stack(out)


def load_episode(row, hw=(336, 448), with_video=True) -> Episode:
    import pandas as pd
    e = int(row["ep"])
    st = np.stack(pd.read_parquet(row["parquet"], columns=["observation.state"])
                  ["observation.state"].to_numpy()).astype(np.float32)
    epi = Episode(ep=e, task=row["task"], state=st, prims=row["primitives"])
    if with_video:
        for cam in CAMS:
            p = f"{D}/videos/chunk-{e // 1000:03d}/{cam}/episode_{e:06d}.mp4"
            v = decode_video(p, hw)
            if len(v) != len(st):
                raise ValueError(f"ep {e} {cam}: {len(v)} video frames vs {len(st)} state rows")
            epi.frames[cam] = v
    return epi


def call_targets(epi: Episode, p: dict, t: int, spec: SampleSpec):
    """Labels for a call at frame t of primitive p (t may run past p['t1'])."""
    arm, t0, t1 = p["arm"], int(p["t0"]), int(p["t1"])
    T = len(epi.state)
    last = min(t1, T - 1)
    rows = np.clip(np.arange(t + 1, t + 1 + spec.H), None, last)   # pad with the end row
    q = epi.state[:, ARM_COLS[arm]]
    qt = q[min(t, T - 1)]
    dq = q[rows] - qt[None]                                          # [H, 6]
    if t >= last:
        dq[:] = 0.0                                                  # finished: stay
    sw = p.get("grip_switch")
    grip_cls = 0                                                     # 0 = no switch in chunk
    if sw is not None and t < int(sw["t"]) <= t + spec.H:
        grip_cls = int(sw["t"]) - t                                  # 1..H = switch at that row
    return {"dq": dq.astype(np.float32), "grip_cls": grip_cls,
            "grip_dir": 0 if sw is None else (1 if sw["dir"] == "close" else 2),
            "call_idx": max(0, (t - t0) // spec.n_exec), "finished": bool(t >= last)}


def condition(p: dict, rng: random.Random, spec: SampleSpec):
    """The oracle agent's tool-call arguments: a point (anchor_uv) +- noise, box optional."""
    u, v = p["anchor_uv"] if p.get("anchor_uv") else (np.nan, np.nan)
    if spec.point_sigma_px > 0:
        u, v = u + rng.gauss(0, spec.point_sigma_px), v + rng.gauss(0, spec.point_sigma_px)
    pt = np.array([u / HEAD_WH[0] * 1000.0, v / HEAD_WH[1] * 1000.0], np.float32)
    ok = bool(p.get("anchor_visible")) and np.isfinite(pt).all()
    box = np.array(p["box"], np.float32) if p.get("box") else np.zeros(4, np.float32)
    return {"point": np.clip(np.nan_to_num(pt), 0, 1000), "point_ok": ok,
            "box": box, "box_ok": p.get("box") is not None}


def episode_calls(epi: Episode, spec: SampleSpec):
    """Every (primitive index, frame) call start in the episode."""
    out = []
    for i, p in enumerate(epi.prims):
        if p.get("idle") or p["verb"] not in spec.verbs:
            continue
        t0, t1 = int(p["t0"]), int(p["t1"])
        for t in range(t0, min(t1 + spec.done_tail, len(epi.state) - 1) + 1):
            out.append((i, t))
    return out


def make_sample(epi: Episode, i: int, t: int, spec: SampleSpec, rng: random.Random):
    p = epi.prims[i]
    tt = min(t, len(epi.state) - 1)
    s = {"ep": epi.ep, "task": epi.task, "verb": p["verb"], "arm": 0 if p["arm"] == "left" else 1,
         "t0": int(p["t0"]), "t": tt, "state": epi.state[tt].copy(),
         "outcome": 0}                                               # demos are all ok
    s.update(condition(p, rng, spec))
    s.update(call_targets(epi, p, t, spec))
    return s
