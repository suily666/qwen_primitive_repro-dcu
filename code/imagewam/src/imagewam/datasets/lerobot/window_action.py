"""Fixed-horizon WAYPOINT windows: the target for the `window` action head.

WHAT THIS IS FOR
----------------
The three action-representation runs so far vary two things at once --
how the demonstration is CUT (verb elements vs a fixed time horizon) and how
the continuous half is REPRESENTED (sparse keyposes vs a dense joint chunk):

    verb elements  x  keyposes   -> the shipped representation (72.0 / 23.9)
    verb elements  x  dense      -> chunk_verb                  (15.9 /  4.0)
    fixed 50 fr    x  dense      -> chunk_fixed                 (37.6 / 11.0)
    fixed 50 fr    x  keyposes   -> THIS MODULE

The missing cell isolates the two factors: if it lands near the baseline the
keypose representation is what buys the 34 points; if it lands near
chunk_fixed the verb segmentation is.

WHAT A WINDOW TARGET IS
-----------------------
From the query frame f, the next H frames of BOTH arms' TCP paths (H = 50 at
this data's frame rate, the same horizon and replan cadence as chunk_fixed).
Each arm's path is fitted with the labeller's own greedy max-deviation rule
(`pick_waypoints` from 06_build_primitive_labels.py: position + orientation,
4 mm budget, K a cap) -- so the number of keyposes is DYNAMIC, 5-6 at the
median and never 24 (window50_stats, 500 episodes, 2026-09-18) -- and the
result is written as K rows of

    [x y z | r6 (6) | g | tau]          WINDOW_SLOT_DIM = 11

`x y z` absolute world TCP and `r6` its 6D rotation, exactly as the waypoint
rows carry them (same normaliser exemption on dims 3:9); `g` the gripper
command AT THAT KEYPOSE; `tau` the keypose's time inside the window, in
units of H (0 < tau <= 1). Unused rows repeat the terminal keypose and are
supervised, as `_slots_for` does for the element path, so the emitted tail is
a learnable no-op rather than undefined.

THE GRIPPER IS A SEVENTH COORDINATE, NOT A TERMINAL PAIR
--------------------------------------------------------
An element's (g0, g1) pair cannot express a fixed window: measured over 9962
windows, 21-23% of them END in the middle of a gripper ramp and 8-9% contain a
whole ramp strictly inside, which a terminal pair would fire at the window's
end -- 8 frames late at the median, 17 at p90, i.e. after the arm has begun
to lift. So the ramp's start and end frames are FORCED into the keypose set
(`gripper_edges`) and every keypose carries the gripper value at its own
time; the executor then interpolates the gripper along the path with the
pose. Mid-ramp values are legitimate targets here: the channel is the
expert's commanded ramp, the next window continues it from wherever it was,
and the only thing that ever re-opened jaws was an executor re-issuing a
label's g0 as a hold -- which the window executor never does
(control/primitive_executor.py `interpolate_window`, `grip_no_reopen`).

NO VERB, NO SPEED, NO HISTORY
-----------------------------
Like chunk_fixed the discrete heads are left in the model and unsupervised
(loss weights 0), the window has n_lookahead 1 and n_history 0, and pacing
comes from `tau`, not from a speed class: 50 frames of window are 50 control
rows at the data's own rate, executed in the sim's direct mode exactly as a
chunk_fixed row sequence is.
"""
from __future__ import annotations

import numpy as np

from ...control.primitive_executor import mat_to_quat, quat_to_mat, slerp
from ...control.proprio import ARM_COLS, GRIP_COL, SIDES, rot6d_of
from .primitive_action import SLOT_PAD, SLOT_WAYPOINT, PrimitiveSpec

#: Column layout of one window row.
W_XYZ, W_R6, W_GRIP, W_TAU = slice(0, 3), slice(3, 9), 9, 10


# ── the labeller's fit, ported so a dataloader worker can run it ─────────────
def point_seg_dist(pts, a, b):
    ab = b - a
    L2 = float(ab @ ab)
    seg = pts - a
    if L2 < 1e-18:
        return np.linalg.norm(seg, axis=1)
    t = np.clip(seg @ ab / L2, 0.0, 1.0)
    return np.linalg.norm(seg - t[:, None] * ab, axis=1)


def rot_dev_deg(R, a, b):
    """Geodesic deviation (deg) of R[a+1:b] from the slerp between R[a], R[b].

    The executor slerps orientation between consecutive keyposes, so this is
    the orientation error the fit actually leaves behind -- the same quantity
    `point_seg_dist` is for position. Identical in meaning to
    06_build_primitive_labels._rot_dev, written on the executor's own
    quaternion helpers instead of transforms3d.
    """
    q0, q1 = mat_to_quat(R[a]), mat_to_quat(R[b])
    out = np.zeros(max(0, b - a - 1))
    for i in range(a + 1, b):
        Rm = quat_to_mat(slerp(q0, q1, (i - a) / float(b - a)))
        c = (float(np.trace(Rm.T @ R[i])) - 1.0) / 2.0
        out[i - a - 1] = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    return out


def time_lerp_dist(pts, a, b, i0, i1):
    """|pts[k] - lerp(pos[i0], pos[i1], (k - i0) / (i1 - i0))| for the frames
    strictly between the two keyposes: the error the executor's TIME-linear
    interpolation actually leaves, which is what `point_seg_dist` (distance to
    the segment, phase-free) is NOT. A window row carries its own `tau`, so
    the executor places a frame by time, not by arc length, and an arm that
    accelerates along a straight reach sits well off the time-linear point
    while being within 1 mm of the segment -- measured as a 35.7 mm per-frame
    error against a 2.9 mm segment error on the first real-episode test.
    """
    f = (np.arange(i0 + 1, i1, dtype=np.float64) - i0) / float(i1 - i0)
    lerp = a[None, :] + f[:, None] * (b - a)[None, :]
    return np.linalg.norm(pts - lerp, axis=1)


def pick_waypoints(pos, K, R=None, deg_per_m=250.0, tol_m=None, forced=(),
                   time_linear=True):
    """Greedy max-deviation keyposes over position AND orientation.

    Same rule as the label builder (see its docstring for the 250 deg/m
    trade), with two differences for a TIMED path:

    * `time_linear` (default): the position deviation is measured against the
      time-linear interpolation between keyposes (`time_lerp_dist`), i.e. the
      executor's own reconstruction, not against the segment. The rotation
      term was already time-linear (slerp by frame fraction).
    * `forced`: indices that are keyposes whatever the geometry says -- here
      the frames where a gripper ramp starts or ends. K caps the TOTAL
      including forced ones; the forced set is truncated first if it alone
      exceeds K, which over 9962 measured windows never happened (K 24
      against a p99 of 18 keyposes).

    Returns sorted indices into `pos`, always including 0 and n-1.
    """
    n = len(pos)
    if n <= 2:
        return list(range(n))
    keep = sorted({0, n - 1} | {int(f) for f in forced if 0 < int(f) < n - 1})
    if len(keep) > K + 1:
        keep = sorted({0, n - 1} | set(keep[1:K]))
    while len(keep) < K + 1 and len(keep) < n:
        worst_d, worst_i = -1.0, None
        for a, b in zip(keep[:-1], keep[1:]):
            if b <= a + 1:
                continue
            d = (time_lerp_dist(pos[a + 1:b], pos[a], pos[b], a, b) if time_linear
                 else point_seg_dist(pos[a + 1:b], pos[a], pos[b]))
            if R is not None:
                d = d + rot_dev_deg(R, a, b) / float(deg_per_m)
            j = int(np.argmax(d))
            if d[j] > worst_d:
                worst_d, worst_i = float(d[j]), a + 1 + j
        if worst_i is None:
            break
        if tol_m is not None and worst_d < float(tol_m):
            break
        keep.append(worst_i)
        keep.sort()
    return keep


def gripper_edges(g, eps: float = 5e-3) -> list[int]:
    """Indices where the gripper command starts or stops changing.

    The recorded channel is a commanded ramp (RoboTwin: a 200-step linspace,
    ~13 frames at the recorded rate), so "changing" is a run of consecutive
    frames whose difference exceeds `eps` (label units, 0-1). The first frame
    of a run and the first frame after it are the edges. Index 0 is never an
    edge (it is the query pose, not a target).
    """
    g = np.asarray(g, dtype=np.float64).reshape(-1)
    if g.size < 3:
        return []
    moving = np.abs(np.diff(g)) > float(eps)          # moving[i]: g[i] -> g[i+1]
    edges = set()
    for i in range(1, moving.size):
        if moving[i] and not moving[i - 1]:
            edges.add(i)                              # ramp starts at frame i
        elif moving[i - 1] and not moving[i]:
            edges.add(i)                              # ramp ended at frame i
    if moving.size and moving[-1]:
        edges.add(g.size - 1)                         # still ramping at the end
    return sorted(e for e in edges if 0 < e < g.size)


def window_frames(frame: int, T: int, H: int) -> np.ndarray:
    """Absolute frame indices frame .. min(frame+H, T-1), inclusive."""
    f = int(max(0, min(int(frame), int(T) - 1)))
    return np.arange(f, min(f + int(H), int(T) - 1) + 1, dtype=np.int64)


def fit_window(pos, R, g, H: int, K: int, tol_m: float, deg_per_m: float,
               grip_eps: float = 5e-3):
    """One arm's window path -> (rows [K, 11], n_real).

    `pos` [n, 3], `R` [n, 3, 3], `g` [n] are the frames of the window, index 0
    being the query frame (excluded from the targets, as `remaining_waypoints`
    excludes a primitive's start). `tau` is the frame offset over H, so a
    window cut short by the episode's end has a terminal tau below 1 and the
    executor holds there for the remainder.
    """
    rows = np.zeros((int(K), 11), dtype=np.float32)
    n = len(pos)
    if n < 2:
        rows[:, W_XYZ] = pos[0]
        rows[:, W_R6] = rot6d_of(R[0])
        rows[:, W_GRIP] = float(g[0])
        rows[:, W_TAU] = 1.0
        return rows, 1
    keep = pick_waypoints(pos, int(K), R=R, deg_per_m=deg_per_m, tol_m=tol_m,
                          forced=gripper_edges(g, grip_eps))
    idx = [k for k in keep if k > 0][: int(K)]
    for s, k in enumerate(idx):
        rows[s, W_XYZ] = pos[k]
        rows[s, W_R6] = rot6d_of(R[k])
        rows[s, W_GRIP] = float(g[k])
        rows[s, W_TAU] = float(k) / float(H)
    for s in range(len(idx), int(K)):
        rows[s] = rows[len(idx) - 1]
    return rows, len(idx)


def window_slots_for_frame(spec: PrimitiveSpec, episode: int, frame: int, state_source,
                           kin, n_frames: int | None = None):
    """(slots [N, 2, K, 11], slot_type [N, 2, K], slot_mask [N, 2, K], slot_weight).

    Element 0 only: the window has no element structure, so a lookahead
    beyond 1 is left masked (the mode runs with n_lookahead=1). `state_source`
    is a `RawStateSource` (the `observation.state` column the element labels
    were built from); `kin` the kinematics whose FK defines the world frame
    the proprio and the waypoint labels share.
    """
    N, S, D = spec.n_lookahead, spec.s_max, spec.slot_dim
    slots = np.zeros((N, 2, S, D), dtype=np.float32)
    stype = np.full((N, 2, S), SLOT_PAD, dtype=np.int64)
    smask = np.zeros((N, 2, S), dtype=bool)
    sweight = np.ones((N, 2, S), dtype=np.float32)
    if state_source is None or kin is None:
        raise ValueError(
            "spec.action_head='window' needs a state_source (RawStateSource) and "
            "a kinematics object on the label store; without them there is no "
            "path to fit and the slot tensor would be all zeros.")
    try:
        traj = np.asarray(state_source.episode(int(episode)), dtype=np.float64)
    except (OSError, KeyError, IndexError):
        return slots, stype, smask, sweight
    T = int(traj.shape[0]) if n_frames is None else min(int(n_frames), int(traj.shape[0]))
    if T <= 0:
        return slots, stype, smask, sweight
    H, K = int(spec.window_h), int(spec.k_waypoints)
    idx = window_frames(int(frame), T, H)
    gs = float(getattr(kin, "grip_scale", 1.0))
    for a, side in enumerate(SIDES):
        q = traj[idx][:, ARM_COLS[side]]
        pos, R = kin.fk(q, side)
        g = traj[idx, GRIP_COL[side]] / gs
        rows, _n = fit_window(np.asarray(pos, dtype=np.float64), np.asarray(R, dtype=np.float64),
                              g, H, K, float(spec.window_tol_m), float(spec.window_deg_per_m))
        slots[0, a] = rows
        stype[0, a] = SLOT_WAYPOINT
        smask[0, a] = True
    return slots, stype, smask, sweight
