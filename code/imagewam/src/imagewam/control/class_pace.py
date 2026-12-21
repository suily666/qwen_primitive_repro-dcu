"""Execute a speed CLASS as a Cartesian pace, through TOPP (opt-in, IW_PACE=class_time).

Why.  The executor used to turn a speed class into a fixed multiplier on the
planner's joint limits and let TOPP run time-optimally.  A class is a TCP speed
(SPEED_VALUES_MPS), a joint limit is not: a long transport cruises at the limit
and a short approach never reaches it, and the same joint speed is a different
TCP speed in every arm configuration.  Measured on the v9/v10 oracles
(500 episodes, exact labels): MOVE peaks ran p50 1.26x / p90 2.13x the demo
peak and up to 4x on the place_bread_basket failures, while GRASP ran at 0.55x.

How.  TOPP is time-optimal under velocity limits v and acceleration limits a.
Scaling them to (s v, s^2 a) scales the optimal trajectory in time exactly:
same path, duration T1 / s, every speed times s.  So one TOPP solve at the
BASE limits tells us everything: from its samples we read the TCP path length
L, rotation A and peak speeds, pick the target duration T the class asks for,
and hand the planner s = T1 / T.  TOPP keeps what it is good at (joint limits,
smooth ramps, singularities) and the class decides the pace.

    T = max( L / v_cls,                      # average TCP speed = class speed
             A / w_cls,                      # rotation-only elements
             T1 * v_peak / (k * v_cls),      # TCP peak <= k * class speed
             T1 * w_peak / (k * w_cls) )

`s` is clipped to [s_min, s_max]; s_max is how much faster than the planner's
own limits we allow (the legacy pace reached ~3.6x).

IW_PACE=class_cap (opt-in) -- the class as a TCP PEAK LIMIT on the legacy pace.
The oracle under class_time (5299, 10-15) showed SPEED_VALUES_MPS are not sim
m/s: measured in sim time, demo elements of class 0.15/0.33/0.60 average
0.03/0.12/0.20 m/s and peak 0.20/0.30/0.41 m/s (p50, ~1300 elements), so
class_time ran MOVE ~2x the demo and flung carried objects.  class_cap keeps
the legacy trajectory and only time-DILATES it:

    s_arm = min(s_legacy, v_ref[class] / v_peak_base)
    s     = min over the element's moving arms   (one factor: arms stay in sync)

so nothing ever runs faster (speed or acceleration) than legacy, and the TCP
peak is held to the class's demo peak.  v_ref = IW_PACE_PEAK_REF (classes 1-3,
m/s, demo-peak medians measured in sim time; dwell uses class 1).
"""

from __future__ import annotations

import os
from typing import Callable, Dict, Optional, Tuple

import numpy as np

PACE_MODE = str(os.environ.get("IW_PACE", "legacy"))          # legacy | class_time
PACE_PEAK_K = float(os.environ.get("IW_PACE_PEAK_K", "2.0"))   # TCP peak <= k * class speed
PACE_ROT_RADIUS_M = float(os.environ.get("IW_PACE_ROT_RADIUS", "0.25"))  # w_cls = v_cls / r
PACE_S_MIN = float(os.environ.get("IW_PACE_S_MIN", "0.05"))
PACE_S_MAX = float(os.environ.get("IW_PACE_S_MAX", "4.0"))
# Finite-difference window for the peak, in TOPP samples (1/250 s each): one
# sample of FK noise must not read as a speed spike.
PACE_PEAK_WIN = int(os.environ.get("IW_PACE_PEAK_WIN", "5"))
# class_cap: TCP peak limit per speed class id (1 careful, 2 fast, 3 reserved), m/s.
PACE_PEAK_REF = tuple(float(x) for x in
                      os.environ.get("IW_PACE_PEAK_REF", "0.20,0.30,0.41").split(","))


def peak_ref(cls_id: int) -> float:
    """class_cap TCP peak limit (m/s) for a speed class id; dwell (0) uses the slowest real class."""
    i = min(max(int(cls_id), 1), len(PACE_PEAK_REF)) - 1
    return PACE_PEAK_REF[i]


def class_cap_scale(prof: Dict[str, float], v_ref: float, s_legacy: float, *,
                    s_min: float = PACE_S_MIN) -> Tuple[Optional[float], Dict[str, float]]:
    """One arm's class_cap multiplier: the legacy s, lowered until the TCP peak is <= v_ref.

    `prof` is the base-limit (s = 1) profile; every speed scales linearly with s.
    Never above s_legacy. Returns (None, info) when the arm has nothing to cap.
    """
    info = dict(prof, v_ref=float(v_ref), s_legacy=float(s_legacy))
    if prof["T1"] <= 0 or s_legacy <= 0:
        return None, info
    s = float(s_legacy)
    if v_ref > 0 and prof["v_peak"] > 0:
        s = min(s, v_ref / prof["v_peak"])
    s = max(s, min(s_min, s_legacy))
    info.update(s=s, T=prof["T1"] / s, v_peak_out=prof["v_peak"] * s)
    return s, info


def _rot_angles(R: np.ndarray) -> np.ndarray:
    """Angle (rad) between consecutive rotation matrices R[i], R[i+1]."""
    rel = np.einsum("nji,njk->nik", R[:-1], R[1:])
    c = (np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0
    return np.arccos(np.clip(c, -1.0, 1.0))


def tcp_profile(pos: np.ndarray, dt: float,
                fk: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
                win: int = PACE_PEAK_WIN) -> Dict[str, float]:
    """TCP path length / rotation / peak speeds of a joint trajectory sampled every dt."""
    pos = np.asarray(pos, dtype=np.float64)
    p, R = fk(pos)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    ang = _rot_angles(R)
    w = max(1, min(int(win), len(pos) - 1))
    v_peak = w_peak = 0.0
    if len(pos) > w:
        v_peak = float(np.max(np.linalg.norm(p[w:] - p[:-w], axis=1)) / (w * dt))
        cs = np.concatenate([[0.0], np.cumsum(ang)])
        w_peak = float(np.max(cs[w:] - cs[:-w]) / (w * dt))
    return dict(T1=float((len(pos) - 1) * dt), L=float(seg.sum()), A=float(ang.sum()),
                v_peak=v_peak, w_peak=w_peak)


def class_time_scale(prof: Dict[str, float], v_cls: float, *,
                     k: float = PACE_PEAK_K, rot_radius: float = PACE_ROT_RADIUS_M,
                     s_min: float = PACE_S_MIN, s_max: float = PACE_S_MAX
                     ) -> Tuple[Optional[float], Dict[str, float]]:
    """Joint-limit multiplier s (on top of the BASE limits) that runs `prof` at class speed v_cls.

    Returns (None, info) when there is nothing to pace (no duration or no class speed).
    """
    T1 = prof["T1"]
    info = dict(prof, v_cls=float(v_cls))
    if T1 <= 0 or v_cls <= 0:
        return None, info
    w_cls = v_cls / rot_radius
    T = max(prof["L"] / v_cls, prof["A"] / w_cls,
            T1 * prof["v_peak"] / (k * v_cls), T1 * prof["w_peak"] / (k * w_cls))
    if T <= 0:
        return None, info
    s = float(np.clip(T1 / T, s_min, s_max))
    info.update(T=T1 / s, s=s, v_avg=prof["L"] * s / T1, v_peak_out=prof["v_peak"] * s)
    return s, info
