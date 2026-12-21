"""AgiBot G2 waist <-> chest pose, the WAIST slot's parameters (v10 spec section 10.2 / 12.2).

The v10 WAIST row is the chest pose relative to the chassis, absolute, not joint angles, so it stays
comparable across bodies. G2's waist (genie_sim_robot_model G2.body xacro, the same chain
80_build_g2_labels.fk_waist walks) is

    j0 @ (0.102, 0, 0.144)  pitch (y)
    j1 @ (0, 0, 0.36)       pitch (y)
    j2 @ (0, 0, 0.38)       pitch (y)      <- the pitch chain ends here (j3 sits at the same point)
    j3 @ (0, 0, 0)          roll  (x)
    j4 @ (0, 0, 0.149)      yaw   (z)

so the chest is a planar 3R pitch chain followed by roll and yaw. Five joints carry five
independent quantities, and the row is

    [yaw, pitch, roll, height, fwd] = [q4, q0+q1+q2, q3, z, x]   of the pitch-chain end in base_link.

The spec lists [yaw, pitch, roll, height]; `fwd` is added because G2's pitch chain also moves the
chest forward (the chest pose is otherwise not invertible to joints). The map is exact and
invertible up to the planar 2-link elbow branch, which `joints_from_chest` resolves against a seed.
"""
from __future__ import annotations

import numpy as np

WAIST_DIM = 5
NAMES = ("yaw", "pitch", "roll", "height", "fwd")
_P0 = np.array([0.102, 0.144])      # (x, z) of j0 in base_link
_L1, _L2 = 0.36, 0.38
#: joint limits (rad), 81_g2_label_replay.py / configs/embodiments/g2a_crsB.json
LIMITS = np.array([[-1.0822, 0.0001], [-0.0001, 2.653], [-1.907, 1.039], [-0.4364, 0.4364],
                   [-3.0456, 3.0456]])


def chest_from_joints(q) -> np.ndarray:
    """waist joints [..., 5] -> chest [..., 5] = [yaw, pitch, roll, height, fwd]."""
    q = np.asarray(q, dtype=np.float64)
    a1, a2 = q[..., 0], q[..., 0] + q[..., 1]
    x = _P0[0] + _L1 * np.sin(a1) + _L2 * np.sin(a2)
    z = _P0[1] + _L1 * np.cos(a1) + _L2 * np.cos(a2)
    return np.stack([q[..., 4], q[..., 0] + q[..., 1] + q[..., 2], q[..., 3], z, x], -1)


def joints_from_chest(c, seed=None) -> np.ndarray:
    """chest [..., 5] -> waist joints [..., 5]; the elbow branch nearest `seed` (default q1 >= 0)."""
    c = np.asarray(c, dtype=np.float64)
    dx, dz = c[..., 4] - _P0[0], c[..., 3] - _P0[1]
    r2 = dx * dx + dz * dz
    cq1 = np.clip((r2 - _L1 ** 2 - _L2 ** 2) / (2 * _L1 * _L2), -1.0, 1.0)
    out = []
    for s in (1.0, -1.0):
        q1 = s * np.arccos(cq1)
        # angles are measured from +z toward +x: (x, z) = L1 (sin a1, cos a1) + L2 (sin a2, cos a2)
        q0 = np.arctan2(dx, dz) - np.arctan2(_L2 * np.sin(q1), _L1 + _L2 * np.cos(q1))
        q2 = c[..., 1] - q0 - q1
        out.append(np.stack([q0, q1, q2, c[..., 2], c[..., 0]], -1))
    a, b = out
    if seed is None:
        return a
    seed = np.asarray(seed, dtype=np.float64)
    pick_b = (np.abs(b - seed).sum(-1) < np.abs(a - seed).sum(-1))[..., None]
    return np.where(pick_b, b, a)
