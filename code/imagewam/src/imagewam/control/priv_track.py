"""Privileged object tracking: the UPPER BOUND for the mid-rate vision branch.

Spec: docs/action_space_v10_spec_20261008_zh.md §15.4 step 1. A DIAGNOSTIC, not
a method: it reads the simulator's true object poses, which a deployed policy
never has (clean2random is RGB-only). It answers one question before anything is
built: if tracking were perfect, how much success rate would it buy?

Per element, each moving arm gets an ANCHOR object: the tracked object nearest
the element's terminal waypoint, excluding the object that arm is holding. While
the element executes (Base_Task.take_action's `_iw_monitor` hook, ~10 Hz) the
anchor's pose is compared with its pose at plan time:

  retarget  displacement > retarget band  -> move the element's remaining
            waypoints by the object's rigid motion and re-run them (no new
            inference) -- "track the target";
  trigger   displacement > trigger band   -> abort the element and replan.

Displacement the arm itself causes (the anchor is in contact with this arm's
gripper: pushing a card, opening a lid) re-bases silently instead.

No sapien import at module level: the decision logic is CPU-testable
(scripts/action_space/test_priv_track.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MODES = ("retarget", "trigger", "both")


def pose_to_T(p, q_wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in q_wxyz)
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = np.asarray(p, dtype=float)
    return T


def rel_delta(T0: np.ndarray, T1: np.ndarray) -> np.ndarray:
    """World-frame rigid motion D with D @ T0 = T1."""
    return T1 @ np.linalg.inv(T0)


def delta_size(T0: np.ndarray, T1: np.ndarray) -> tuple[float, float]:
    """(object-centre displacement mm, rotation deg) between two object poses."""
    mm = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3])) * 1000.0
    R = T1[:3, :3] @ T0[:3, :3].T
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return mm, float(np.degrees(np.arccos(c)))


def pick_anchor(target_xyz, obj_xyz, tcp_xyz, grip_closed: bool,
                held_r: float = 0.12, max_d: float = 0.15) -> int:
    """Index of the anchor object for one arm's element, or -1.

    An object within `held_r` of the TCP while the gripper is closed is the one
    being carried: it moves with the arm by design, so it is never the anchor
    (a PLACE anchors on where it is going, not on what it carries).
    """
    obj_xyz = np.asarray(obj_xyz, dtype=float).reshape(-1, 3)
    if len(obj_xyz) == 0:
        return -1
    d = np.linalg.norm(obj_xyz - np.asarray(target_xyz, float)[None], axis=1)
    if grip_closed:
        held = np.linalg.norm(obj_xyz - np.asarray(tcp_xyz, float)[None], axis=1) < held_r
        d = np.where(held, np.inf, d)
    j = int(np.argmin(d))
    return j if d[j] <= max_d else -1


def xform_arm_waypoints(slots, stype, arm: int, D: np.ndarray, waypoint_type: int):
    """Apply world rigid motion D to arm `arm`'s WAYPOINT rows ([N, 2, S, 9])."""
    from .camera_frame import xform_slots
    out = np.array(slots, dtype=np.float32, copy=True)
    out[:, arm] = xform_slots(out[:, arm], np.asarray(stype)[:, arm], D[:3, :3], D[:3, 3], waypoint_type)
    return out


@dataclass
class PrivTrackConfig:
    mode: str = "both"
    retarget_mm: float = 5.0
    # Bands are on how far the element's TARGET POINT moves under the anchor's
    # rigid motion, not on the object's own rotation: a can spinning about its
    # axis rotates 7 deg per check while the grasp point stays put, and a
    # rotation band on it retargeted 12 times in one smoke episode (2026-10-08).
    # The deg bands remain as knobs; 360 = off (the default).
    retarget_deg: float = 360.0
    trigger_mm: float = 30.0
    trigger_deg: float = 360.0
    max_retargets: int = 3          # per plan; then the next excursion triggers

    @classmethod
    def from_env(cls, env) -> "PrivTrackConfig | None":
        mode = env.get("IW_PRIV_TRACK", "")
        if not mode:
            return None
        if mode not in MODES:
            raise ValueError(f"IW_PRIV_TRACK={mode!r}; expected one of {MODES}")
        f = lambda k, d: float(env.get(k, d))                      # noqa: E731
        return cls(mode=mode,
                   retarget_mm=f("IW_PRIV_RETARGET_MM", 5.0), retarget_deg=f("IW_PRIV_RETARGET_DEG", 360.0),
                   trigger_mm=f("IW_PRIV_TRIGGER_MM", 30.0), trigger_deg=f("IW_PRIV_TRIGGER_DEG", 360.0),
                   max_retargets=int(f("IW_PRIV_MAX_RETARGETS", 3)))


@dataclass
class PrivTracker:
    cfg: PrivTrackConfig
    anchors: dict = field(default_factory=dict)     # arm -> (obj index, T at baseline)
    targets: dict = field(default_factory=dict)     # arm -> terminal xyz (moves on retarget)
    last: dict = field(default_factory=dict)        # arm -> (obj index, target shift mm, obj deg)
    n_retargets: int = 0
    stats: dict = field(default_factory=lambda: {"retarget": 0, "trigger": 0, "rebase": 0,
                                                 "anchored": 0, "no_anchor": 0})

    def arm_plan(self, targets: dict, obj_T: np.ndarray, tcp: np.ndarray, grip_closed) -> None:
        """New plan. targets: {arm: terminal xyz} for arms that move."""
        self.anchors = {}
        self.targets = {}
        self.last = {}
        self.n_retargets = 0
        xyz = obj_T[:, :3, 3] if len(obj_T) else np.zeros((0, 3))
        for a, tgt in targets.items():
            j = pick_anchor(tgt, xyz, tcp[a], bool(grip_closed[a]))
            if j < 0:
                self.stats["no_anchor"] += 1
                continue
            self.anchors[a] = (j, obj_T[j].copy())
            self.targets[a] = np.asarray(tgt, dtype=float).copy()
            self.stats["anchored"] += 1

    def check(self, obj_T: np.ndarray, touched: set) -> tuple[str | None, dict]:
        """-> (None | "retarget" | "trigger", {arm: D}).

        `touched`: object indices currently in contact with ANY gripper; their
        motion is the robot's own doing, so the baseline follows them.
        """
        want_rt = self.cfg.mode in ("retarget", "both")
        want_tr = self.cfg.mode in ("trigger", "both")
        moves = {}
        for a, (j, T0) in list(self.anchors.items()):
            T1 = obj_T[j]
            if j in touched:
                if delta_size(T0, T1) != (0.0, 0.0):
                    self.stats["rebase"] += 1
                self.anchors[a] = (j, T1.copy())
                continue
            D = rel_delta(T0, T1)
            t = self.targets[a]
            mm = float(np.linalg.norm(D[:3, :3] @ t + D[:3, 3] - t)) * 1000.0   # target shift
            deg = delta_size(T0, T1)[1]
            self.last[a] = (j, mm, deg)
            big = mm > self.cfg.trigger_mm or deg > self.cfg.trigger_deg
            small = mm > self.cfg.retarget_mm or deg > self.cfg.retarget_deg
            if want_tr and big:
                self.stats["trigger"] += 1
                return "trigger", {}
            if not small:
                continue
            if want_rt and self.n_retargets < self.cfg.max_retargets:
                moves[a] = D
            elif want_tr:
                # trigger-only mode, or the retarget budget is spent: a real
                # excursion nobody corrected is a reason to look again
                self.stats["trigger"] += 1
                return "trigger", {}
        if moves:
            self.n_retargets += 1
            self.stats["retarget"] += 1
            for a, D in moves.items():
                j, _ = self.anchors[a]
                self.anchors[a] = (j, obj_T[j].copy())
                t = self.targets[a]
                self.targets[a] = D[:3, :3] @ t + D[:3, 3]     # the waypoints moved with it
            return "retarget", moves
        return None, {}


def scene_objects(task_env):
    """[(name, entity)] for every non-robot dynamic body or articulated-object link."""
    import sapien
    rb = task_env.robot
    robot_links = set()
    for ent in {id(rb.left_entity): rb.left_entity, id(rb.right_entity): rb.right_entity}.values():
        robot_links.update(l.get_name() for l in ent.get_links())
    scene = task_env.scene
    ents = scene.entities if hasattr(scene, "entities") else scene.get_entities()
    out = []
    for e in ents:
        n = e.get_name() if hasattr(e, "get_name") else e.name
        comps = e.get_components() if hasattr(e, "get_components") else e.components
        if n in robot_links:
            continue
        if any(isinstance(c, (sapien.physx.PhysxRigidDynamicComponent,
                              sapien.physx.PhysxArticulationLinkComponent)) for c in comps):
            out.append((n, e))
    return out


def object_poses(objs) -> np.ndarray:
    if not objs:
        return np.zeros((0, 4, 4))
    return np.stack([pose_to_T(e.get_pose().p, e.get_pose().q) for _, e in objs])


def gripper_touched(task_env, objs) -> set:
    """Indices of `objs` in contact with any gripper link (sim contacts)."""
    grip = set(task_env.robot.gripper_name)
    idx = {n: i for i, (n, _) in enumerate(objs)}
    hit = set()
    for c in task_env.scene.get_contacts():
        a, b = c.bodies[0].entity.name, c.bodies[1].entity.name
        if a in grip and b in idx:
            hit.add(idx[b])
        elif b in grip and a in idx:
            hit.add(idx[a])
    return hit
