"""Predicted primitives -> joint commands.

This is the execution half of the primitive action space, and it is what makes
the action space PLANNER-OPTIONAL: the policy emits the path, so nothing here
needs mplib or curobo.  On hardware there may be no planner at all, which is
the reason waypoints are carried instead of a single target pose.

    primitive (verb, arm, waypoints in the anchored frame, gripper, speed)
      -> world-frame poses
      -> densify (linear in position, SLERP in rotation)
      -> sequential IK, each solve seeded from the previous one
      -> qpos queue [T, 14]

Three deliberate choices:

* **Sequential, seeded IK.**  ARX-X5 / aloha-agilex are 6-DoF with a
  NON-spherical wrist (axis4-axis5 are 67.75 mm apart), so there is no
  closed form and multiple branches exist.  A cold start per waypoint flips
  the elbow; seeding from the previous solve does not (measured: 0 jumps
  >20 deg over 300 frames with the analytic Jacobian, versus 2 with the
  numeric one).
* **A step cap, but no guard loop.**  v1 does not evaluate `until` -- the
  simulator gives no force and the dataset has no tracking error at all
  (`action[t]` is bit-identical to `state[t+1]`).  What v1 DOES keep is
  `t_max`, because it costs five lines and converts a silent stall into a
  reported TIMEOUT.
* **Unreachable is reported, not hidden.**  `ok=False` from the solver is
  surfaced as an outcome; substituting the nearest reachable pose silently is
  exactly how a policy learns to keep asking for poses it cannot reach.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

_EGO2ROBOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "ego2robot"))


class ExecOutcome(str, Enum):
    """The one typed signal that flows back from execution to the policy."""

    OK = "ok"
    TIMEOUT = "timeout"          # the step cap fired
    UNREACHABLE = "unreachable"  # IK did not converge on some waypoint
    EMPTY = "empty"              # nothing to execute (HOLD / DONE / all-padding)


@dataclass
class Kinematics:
    """Per-arm FK/IK plus the transform into the world frame."""

    chains: dict           # side -> chain_ik.Chain
    T_world: dict          # side -> 4x4, chain-base -> world
    arm_cols: dict         # side -> column slice into the 14-dim vector
    grip_col: dict         # side -> index of the gripper column
    tool_len: float = 0.0
    #: WHICH flange axis the tool extends along. ARX-X5 is X (0); piper is
    #: Z (2). Hard-coding one offsets every TCP by the tool length ROTATED
    #: by the wrist -- a pose-dependent error that reads as noise.
    tool_col: int = 0
    n_limits_applied: int = 0
    #: Divisor for the recorded gripper channel, read by `proprio.build_proprio`.
    #: RoboTwin records ~0-1, piper an opening PERCENTAGE 0-100, and that
    #: channel is the one proprio field taken raw from the state.
    grip_scale: float = 1.0
    #: The recorded gripper channel runs OPPOSITE to the driver's.
    #:
    #: MEASURED ON HARDWARE 2026-09-17, which is what `piper_dual.json` had
    #: been waiting for: commanding 70 mm through `GripperCtrl` OPENS the jaws,
    #: so the driver's unit is opening-in-mm. But episode 0 of the piper set
    #: records approach at 2.7 mm, GRASP ramping 2.7 -> 61.5, transport held at
    #: 61.5 and PLACE falling to 0.7 -- approach closed, "grasp" opening,
    #: carry open. That is a pick-and-place run backwards, and the jaws track
    #: the command to within 0.1 mm throughout (no stall anywhere), so nothing
    #: is ever between them.
    #:
    #: The channel is the LEADER's, in a CLOSING convention, and it never went
    #: through `set_actuators`: in teleop the follower mirrors the leader over
    #: CAN directly, so the recorder logged the leader's own reading. Mirroring
    #: it about `grip_scale` turns the same episode into approach 102 mm (open),
    #: GRASP closing to 43.5 mm, carry 43.5, PLACE opening to 104 -- coherent,
    #: and 43.5 mm is a plausible width for the objects in these tasks.
    #:
    #: Everything upstream of the adapter stays in the TRAINING convention, so
    #: the model, the slot normaliser and `grip_verb_targets` are untouched.
    grip_invert: bool = False
    #: Which arms `grip_invert` applies to; None = every arm.  On the piper
    #: rig only the RIGHT channel is mirrored: the left gripper's readback is
    #: a dead constant (~1.3-1.7 mm, jaws physically open, never commanded in
    #: the data) and it is the SAME constant in the recording and on the rig,
    #: so mirroring it turns an in-distribution 0.016 into a 0.988 the model
    #: never saw -- measured 2026-09-17 as the left arm inventing MOVEs.
    grip_invert_arms: tuple | None = None
    #: Which IK implementation the chains actually ended up with, "rust" or
    #: "numpy". Recorded rather than inferred because `_apply_rust_ik` falls
    #: back SILENTLY on success-path terms: a deployment server that quietly
    #: dropped to the ~24x slower solver would show up only as latency at
    #: 30 Hz, which is a terrible way to find out. Callers that care can
    #: assert on it (`62_serve_piper_primitive.py --require-rust-ik`).
    ik_backend: str = "numpy"
    #: Verb -> (terminal gripper value, minimum travel) in LABEL units, or None
    #: to disable the guard.  GRASP/PLACE are the verbs where the gripper IS
    #: the task, and a scalar-slot prediction that ramped the wrong way (or
    #: barely at all) silently drops the object -- there is no error, the jaws
    #: are just not closed.  The guard replaces a degenerate/reversed ramp with
    #: the target; a correct-direction prediction is left alone, because the
    #: demonstrator stops AT CONTACT (piper v9: GRASP g1 p50 0.699 over 1337
    #: atoms, PLACE 0.205 over 1230 -- not the semantic extremes), so the
    #: per-object width the model predicts is real information.  Targets are
    #: per-embodiment (piper is HIGH=CLOSED; RoboTwin the opposite), which is
    #: why they live here and not in the executor: `build_kinematics` leaves
    #: this None and the guard is off.
    grip_verb_targets: dict | None = None
    #: Extra CLOSING travel added to a GRASP's terminal jaw value, in LABEL
    #: units.  The demonstrator stops AT CONTACT (piper v9: GRASP g1 p50
    #: 0.699 -- the object's width, not a semantic extreme), so a faithful
    #: prediction commands the jaws to exactly where the object already stops
    #: them: zero position error, hence zero squeeze on a position-controlled
    #: gripper, and the object slides out under its own weight.  Pushing the
    #: target a little PAST contact turns the drive's effort cap into the grip
    #: force.  Only GRASP, only towards `grip_closed_label`, clipped to
    #: [0, 1].  Zero for the simulator, whose numbers were measured without it.
    grasp_overshoot: float = 0.0
    #: What the v9 labels LOST and the executor puts back (2026-09-17).  A
    #: label carries one (start, end) jaw pair per element, so the piper
    #: demonstrator's GRASP -- open wide, descend, close on the object --
    #: became a monotonic closed -> object-width ramp, and PLACE's open-to-
    #: release-then-close became object-width -> closed.  Executed literally
    #: a GRASP descends with closed jaws and 'opens' to the object width at
    #: the bottom, and a PLACE never lets go.  `grasp_preopen` (label units,
    #: 0 = off) opens the jaws to this before the GRASP path and closes them
    #: to the label's end (minus `grasp_overshoot`) after it; `place_open`
    #: replaces PLACE's terminal jaw value.  Zero on RoboTwin, whose labels
    #: were built from a gripper that does not pre-open.
    grasp_preopen: float = 0.0
    place_open: float = 0.0
    #: Close DURING the last N path rows of a GRASP instead of after the path
    #: with the arm standing still (0 = after).  The demonstrator closes while
    #: still descending the last centimetres; the jaws take ~1 s to travel,
    #: so a close commanded only once the arm has stopped both looks wrong
    #: and lands late.
    grasp_close_rows: int = 0
    #: Cap on the GRASP's terminal jaw width (label units, 0 = none).  The
    #: piper labels end GRASP ABOVE the object (z 92-150 mm) with the jaws
    #: at roughly the object's width, and the object is taken in the NEXT
    #: element's descent -- the jaws wedge over it.  The model's width
    #: estimate on the rig ran 74-84 mm for a 64 mm mouse, which cannot
    #: wedge; a cap at the object's width can.  No overshoot with this: jaws
    #: narrower than the object stop on top of it.
    grasp_close_max: float = 0.0
    #: The LABEL-unit value that means FULLY CLOSED: 1.0 on piper (after
    #: `grip_invert` the training convention is high = closed), 0.0 on
    #: RoboTwin.  Decides which way `grasp_overshoot` pushes.
    grip_closed_label: float = 1.0
    #: MEASURED NOT TO WORK -- default off, kept as the record.
    #: The idea was that the round-trip tail (2.11 rad worst case on piper) was
    #: discrete IK BRANCH flips, curable by re-solving and keeping the solution
    #: nearest the seed.  `52_ik_branch_guard.py` over 7388 solves says
    #: otherwise: the tail does not move, and tightening the trigger makes it
    #: WORSE (gate 0.08 took p99 from 0.357 to 0.576 rad and >0.1 rad from
    #: 2.50% to 3.26%).  "Nearest the seed" is only the right preference while
    #: the seed is right; after any drift it just entrenches the error.
    #: What DOES help is re-seeding from the measured joints every primitive,
    #: which the executor already does (p95 0.0703 -> 0.0437, p99 0.357 ->
    #: 0.245).  The residual `max` sits at 1.377 rad under every setting --
    #: near-singular poses that UNDER-DETERMINE the joints, whose remedy is the
    #: null-space posture prior `chain_ik.ik` already exposes (null_target /
    #: null_gain), not proximity selection.
    #: ACCEPT a solve the solver calls non-converged when its residual is
    #: within these bounds (0 = strict, the solver's own 5 mm / 0.05 rad).
    #:
    #: The piper's home pose (all joints 0, where every demonstration and
    #: every deployment episode starts) is SINGULAR -- the Jacobian's last
    #: singular value is 0.0 -- and damped least squares out of it lands a
    #: few millimetres short of the target for a dozen rows before it
    #: converges.  Refusing those rows cut every plan to its first 10-20
    #: rows (2026-09-17, serve 4404: 24 of 24 chunks `unreachable`, the arm
    #: inching along and closing the jaws early), while the best-effort
    #: solutions were within 1-5 mm of the path -- which is what the robot
    #: had been executing, successfully, before the cut existed.  A real
    #: unreachable (tens of millimetres) is still refused.
    ik_accept_pos_m: float = 0.0
    ik_accept_rot_rad: float = 0.0
    n_ik_accepted: int = 0
    ik_accept_max_pos_m: float = 0.0
    #: Residuals of the LAST solve, whatever its verdict, so the executor can
    #: report how far a refused row actually was.
    last_ik_pos_err_m: float = 0.0
    last_ik_rot_err_rad: float = 0.0
    branch_guard: bool = False
    branch_restarts: int = 6
    branch_gate_rad: float = 0.8
    branch_gate_rad_per_m: float = 6.0
    n_branch_checked: int = 0
    n_branch_improved: int = 0
    n_branch_unresolved: int = 0

    #: The arm columns hold an END-EFFECTOR POSE `[x y z | rotvec]` instead of
    #: joints (LIBERO's recorded state; see
    #: scripts/data/convert_libero_v3_to_iw_v21.py). FK reads it, IK writes it
    #: -- exact by construction, no URDF -- and the executor's rows are then
    #: absolute EE targets for a Cartesian controller.
    pose_state: bool = False

    def fk(self, q, side):
        if self.pose_state:
            q = np.atleast_2d(np.asarray(q, dtype=np.float64))
            return q[:, 0:3].copy(), rotvec_to_mat(q[:, 3:6])
        T = self.chains[side].fk(np.atleast_2d(q))
        W = self.T_world[side]
        R = W[:3, :3] @ T[:, :3, :3]
        p = T[:, :3, 3] @ W[:3, :3].T + W[:3, 3]
        return p + R[:, :, self.tool_col] * self.tool_len, R

    def ik(self, p_world, R_world, side, seed):
        """World TCP pose -> joint vector. Returns (q, ok).

        BRANCH GUARD.  A 6-DoF arm has no null space, but it does have discrete
        IK BRANCHES -- elbow up or down, wrist rolled by pi -- and damped least
        squares lands in whichever one the seed drags it to.  Crossing a
        singularity flips the branch, and because the executor chains the seed
        from each waypoint to the next, ONE flip propagates through the rest of
        the primitive: every commanded pose is still reached, by a completely
        different route.  Measured over 60 piper episodes, an IK round trip with
        ZERO quantisation still produced a 2.11 rad worst case -- that is a
        flip, not a solver tolerance.

        The fix is deliberately NOT a threshold on the jump.  A large joint
        change can be entirely legitimate (a long reach, or a small Cartesian
        move near a singularity), so no gate separates the two cases reliably.
        What is unambiguous is the PREFERENCE: among the solutions that hit the
        pose, the one nearest the seed is the one that did not flip.  So the
        gate is only a trigger for when to spend extra solves, and the
        SELECTION is by joint proximity -- a mis-tuned gate can waste time or
        miss an improvement, but it cannot return anything worse than the
        unguarded call would have.
        """
        if self.pose_state:
            # The rotvec branch (angle in [0, pi] or the 2pi-shifted one)
            # nearest the seed, so a trajectory stays on the continuous
            # branch the recording was unwrapped onto.
            seed = np.asarray(seed, dtype=np.float64).reshape(-1)
            rv = mat_to_rotvec(np.asarray(R_world, dtype=np.float64))
            th = float(np.linalg.norm(rv))
            if th > 1e-9 and seed.size >= 6:
                alt = rv * ((th - 2.0 * np.pi) / th)
                if np.linalg.norm(alt - seed[3:6]) < np.linalg.norm(rv - seed[3:6]):
                    rv = alt
            q = np.concatenate([np.asarray(p_world, dtype=np.float64).reshape(3), rv])
            self.last_ik_pos_err_m, self.last_ik_rot_err_rad = 0.0, 0.0
            return q, True
        W = self.T_world[side]
        Rw, tw = W[:3, :3], W[:3, 3]
        flange = p_world - R_world[:, self.tool_col] * self.tool_len
        T = np.eye(4)
        T[:3, :3] = Rw.T @ R_world
        T[:3, 3] = Rw.T @ (flange - tw)
        chain = self.chains[side]
        seed = np.asarray(seed, dtype=np.float64).ravel()
        q, ok, _pe, _re = chain.ik(T[None], seed=np.atleast_2d(seed))
        q = np.asarray(q)[0]
        ok = bool(np.asarray(ok).ravel()[0])
        pe = float(np.asarray(_pe).ravel()[0])
        re = float(np.asarray(_re).ravel()[0])
        self.last_ik_pos_err_m, self.last_ik_rot_err_rad = pe, re
        if not ok and self.ik_accept_pos_m > 0:
            if pe <= self.ik_accept_pos_m and re <= self.ik_accept_rot_rad:
                ok = True
                self.n_ik_accepted += 1
                self.ik_accept_max_pos_m = max(self.ik_accept_max_pos_m, pe)
        if not (self.branch_guard and ok):
            return q, ok

        # Budget scaled by how far the TOOL actually travels: a waypoint 30 cm
        # away legitimately moves the joints a long way, one 3 mm away does not.
        p_seed, _ = self.fk(seed, side)
        dp = float(np.linalg.norm(np.asarray(p_world, float) - p_seed[0]))
        budget = self.branch_gate_rad + self.branch_gate_rad_per_m * dp
        jump = float(np.abs(q - seed).max())
        if jump <= budget:
            return q, ok

        self.n_branch_checked += 1
        lo, hi = chain.lim[:, 0], chain.lim[:, 1]
        rng = np.random.default_rng(0)
        best_q, best_d = q, jump
        for _ in range(int(self.branch_restarts)):
            s = np.clip(rng.uniform(lo, hi), lo, hi)
            qi, oki, _pe, _re = chain.ik(T[None], seed=np.atleast_2d(s))
            if not bool(np.asarray(oki).ravel()[0]):
                continue
            qi = np.asarray(qi)[0]
            d = float(np.abs(qi - seed).max())
            if d < best_d:
                best_q, best_d = qi, d
        if best_d < jump:
            self.n_branch_improved += 1
        if best_d > budget:
            # Kept anyway: the pose IS reached, and refusing it would turn a
            # cosmetic detour into an aborted primitive. Counted so a caller can
            # see how often the arm takes the long way round.
            self.n_branch_unresolved += 1
        return best_q, True


AXIS_COL = {"x": 0, "y": 1, "z": 2}


def _apply_rust_ik(chains: dict) -> bool:
    """Swap each numpy chain's hot methods for the Rust port, in place.

    Default ON (the solver is ~24x faster than numpy and parity-tested on both
    piper and aloha-agilex -- scripts/action_space/58_ik_rs_parity.py).  Set
    IMAGEWAM_IK_RS=0 to force the numpy path; if the shared library is missing
    or fails to load, this prints one notice and silently keeps numpy -- a
    missing optional accelerator must never be a hard failure.

    The numpy `Chain` object stays alive as the buffer provider and the
    reference implementation, so the swap is per-object and free to undo.
    """
    if os.environ.get("IMAGEWAM_IK_RS", "1").lower() in ("0", "false", "no", "off"):
        return False
    try:
        import chain_ik_rs  # noqa: E402  (on sys.path via _EGO2ROBOT)
        for side, ch in chains.items():
            r = chain_ik_rs.ChainRust(ch)
            ch.fk = r.fk
            ch.fk_jac = r.fk_jac
            ch.ik = r.ik
            ch.ik_multistart = r.ik_multistart
        return True
    except Exception as e:  # noqa: BLE001 -- fall back to numpy, loudly once
        print("[kinematics] Rust IK backend unavailable (%s); using numpy chain_ik"
              % e)
        return False


def build_kinematics_from_config(config_path, repo_root=None) -> "Kinematics":
    """Build `Kinematics` from an embodiment JSON (configs/embodiments/*.json).

    The RoboTwin path (`build_kinematics`) reads a vendor yml that only
    RoboTwin embodiments have, and it hard-codes the tool axis and the gripper
    unit.  Every robot after the first has neither the yml nor those defaults:
    piper's tool runs along the flange Z rather than X, and its gripper is an
    opening percentage.  Declaring those in the config and building from it
    keeps the trainer from having to special-case a robot.

    `T_world` is identity per arm.  For a rig whose two bases' relative pose is
    not recorded -- piper's is not -- that is the honest statement: each arm's
    waypoints live in its own base frame, and cross-arm geometry is unavailable
    until the rig is calibrated.

    IK backend: `_apply_rust_ik` (default on; IMAGEWAM_IK_RS=0 disables).
    """
    import json

    root = repo_root or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if _EGO2ROBOT not in sys.path:
        sys.path.insert(0, _EGO2ROBOT)
    import chain_ik            # noqa: E402
    import robot_reach as rr   # noqa: E402
    import urdf_kin as uk      # noqa: E402

    cfg = json.load(open(config_path))
    if str(cfg.get("kinematics", {}).get("mode", "urdf")) == "pose_state":
        # No URDF: the state IS the pose (see Kinematics.pose_state).
        lay = cfg["state_layout"]
        g = cfg.get("gripper", {})
        return Kinematics(
            chains={}, pose_state=True, ik_backend="pose",
            T_world={s: np.eye(4) for s in ("left", "right")},
            arm_cols={"left": slice(*lay["left_joints"]), "right": slice(*lay["right_joints"])},
            grip_col={"left": int(lay["left_gripper"]), "right": int(lay["right_gripper"])},
            tool_len=0.0, tool_col=0,
            grip_scale=float(g.get("scale", 1.0)), grip_invert=bool(g.get("invert", False)),
            grip_invert_arms=(tuple(g["invert_arms"]) if g.get("invert_arms") else None),
            grip_verb_targets=g.get("verb_targets"),
            grasp_overshoot=float(g.get("grasp_overshoot", 0.0)),
            grasp_preopen=float(g.get("grasp_preopen", 0.0)),
            grasp_close_rows=int(g.get("grasp_close_rows", 0)),
            grasp_close_max=float(g.get("grasp_close_max", 0.0)),
            place_open=float(g.get("place_open", 0.0)),
            grip_closed_label=float(g.get("closed_label_value", 1.0)))
    arm = rr.ARMS[cfg["arms_key"]]
    urdf = cfg.get("urdf") or arm["urdf"]
    if not os.path.isabs(urdf):
        urdf = os.path.join(root, urdf)
    robot = uk.load(urdf)
    n_lim = rr.apply_joint_limits(robot, arm)
    lay = cfg["state_layout"]
    chains = {s: chain_ik.Chain(robot, joints=list(arm["joints"]), tip=arm["flange"])
              for s in ("left", "right")}
    rust = _apply_rust_ik(chains)
    return Kinematics(
        chains=chains,
        ik_backend=("rust" if rust else "numpy"),
        T_world={s: np.eye(4) for s in ("left", "right")},
        arm_cols={"left": slice(*lay["left_joints"]),
                  "right": slice(*lay["right_joints"])},
        grip_col={"left": int(lay["left_gripper"]), "right": int(lay["right_gripper"])},
        tool_len=float(cfg["tool"]["tool_offset_m"]),
        tool_col=AXIS_COL[str(cfg["tool"].get("tool_axis", "x")).lower()],
        grip_scale=float(cfg.get("gripper", {}).get("scale", 1.0)),
        grip_invert=bool(cfg.get("gripper", {}).get("invert", False)),
        grip_invert_arms=(tuple(cfg["gripper"]["invert_arms"])
                          if cfg.get("gripper", {}).get("invert_arms") else None),
        grip_verb_targets=cfg.get("gripper", {}).get("verb_targets"),
        grasp_overshoot=float(cfg.get("gripper", {}).get("grasp_overshoot", 0.0)),
        grasp_preopen=float(cfg.get("gripper", {}).get("grasp_preopen", 0.0)),
        grasp_close_rows=int(cfg.get("gripper", {}).get("grasp_close_rows", 0)),
        grasp_close_max=float(cfg.get("gripper", {}).get("grasp_close_max", 0.0)),
        place_open=float(cfg.get("gripper", {}).get("place_open", 0.0)),
        grip_closed_label=float(cfg.get("gripper", {}).get("closed_label_value", 1.0)),
        n_limits_applied=n_lim)


def build_kinematics(embodiment="aloha-agilex", arms_key="aloha_agilex",
                     repo_root=None) -> Kinematics:
    """Load the URDF and build both chains.

    The solver lives under ``scripts/ego2robot`` rather than in the package, so
    it is put on ``sys.path`` here.  That is a wart, not a design: the IK was
    written for the retargeting pipeline and has not been promoted yet.
    """
    import yaml
    root = repo_root or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if _EGO2ROBOT not in sys.path:
        sys.path.insert(0, _EGO2ROBOT)
    import chain_ik            # noqa: E402
    import robot_reach as rr   # noqa: E402
    import urdf_kin as uk      # noqa: E402

    emb_path = os.path.join(root, "third_party", "RoboTwin", "assets",
                            "embodiments", embodiment, "config.yml")
    with open(emb_path, "r") as fh:
        emb = yaml.safe_load(fh)

    cfg = dict(rr.ARMS[arms_key])
    urdf = cfg["urdf"] if os.path.isabs(cfg["urdf"]) else os.path.join(root, cfg["urdf"])
    robot = uk.load(urdf)
    n_lim = rr.apply_joint_limits(robot, cfg)

    poses = emb.get("robot_pose", [[0, -0.65, 0, 1, 0, 0, 1]])
    names, mg = emb["arm_joints_name"], emb["move_group"]
    chains, T_world = {}, {}
    for k, side in enumerate(("left", "right")):
        jn, flange = list(names[k]), mg[k]
        chains[side] = chain_ik.Chain(robot, joints=jn, tip=flange)
        base = robot.joints[jn[0]].parent
        root_to_base = robot.fk({j: 0.0 for j, jj in robot.joints.items()
                                 if jj.actuated})[base]
        p = poses[0] if len(poses) == 1 else poses[k]
        w, x, y, z = p[3:7]
        n = (w * w + x * x + y * y + z * z) ** 0.5
        w, x, y, z = w / n, x / n, y / n, z / n
        T = np.eye(4)
        T[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        T[:3, 3] = np.asarray(p[:3], dtype=np.float64)
        T_world[side] = T @ root_to_base

    # The RoboTwin eval path (deploy_policy) builds its kinematics HERE, so
    # this is where the eval gets the Rust IK unless IMAGEWAM_IK_RS=0.
    rust = _apply_rust_ik(chains)

    return Kinematics(
        chains=chains, T_world=T_world,
        arm_cols={"left": slice(0, 6), "right": slice(7, 13)},
        grip_col={"left": 6, "right": 13},
        tool_len=float(emb.get("gripper_bias", 0.0)),
        n_limits_applied=n_lim,
        ik_backend=("rust" if rust else "numpy"),
    )


# ── rotation helpers ──────────────────────────────────────────────────────────
def rot6d_to_mat(r6):
    a1, a2 = np.asarray(r6[:3], float), np.asarray(r6[3:6], float)
    b1 = a1 / (np.linalg.norm(a1) + 1e-9)
    a2 = a2 - b1 * float(b1 @ a2)
    b2 = a2 / (np.linalg.norm(a2) + 1e-9)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=1)


def rotvec_to_mat(rv):
    """[3] or [N, 3] rotation vectors -> [N, 3, 3] (Rodrigues); any angle."""
    rv = np.atleast_2d(np.asarray(rv, dtype=np.float64))
    th = np.linalg.norm(rv, axis=1)
    out = np.repeat(np.eye(3)[None], rv.shape[0], axis=0)
    for i in range(rv.shape[0]):
        if th[i] < 1e-12:
            continue
        k = rv[i] / th[i]
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        out[i] = np.eye(3) + np.sin(th[i]) * K + (1 - np.cos(th[i])) * (K @ K)
    return out


def mat_to_rotvec(R):
    """[3, 3] -> rotation vector with angle in [0, pi]."""
    q = mat_to_quat(np.asarray(R, dtype=np.float64))
    w = float(np.clip(q[0], -1.0, 1.0))
    v = q[1:4]
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.zeros(3)
    th = 2.0 * np.arctan2(s, w)
    if th > np.pi:
        th, v = 2.0 * np.pi - th, -v
    return v / s * th


def mat_to_quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        v = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        v = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        v = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        v = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    v = np.asarray(v)
    return v / (np.linalg.norm(v) + 1e-12)


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, t):
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / (np.linalg.norm(q) + 1e-12)
    th0 = np.arccos(np.clip(d, -1, 1))
    q2 = q1 - q0 * d
    q2 /= np.linalg.norm(q2) + 1e-12
    return q0 * np.cos(th0 * t) + q2 * np.sin(th0 * t)


def grip_no_reopen(g_cmd: float, g_prev: float, tol: float = 0.05) -> float:
    """The second window-executor gripper rule: a predicted value that would
    open the jaws by LESS than `tol` is prediction noise around a ramp
    boundary, not a release, and is held at the previous command instead.

    The first rule -- motion rows carry the CURRENT command, never a label's
    g0 -- is what `interpolate_window` does by construction: its interpolation
    starts from `g_now`, the value last handed to the drive. Re-issuing a
    label's mid-ramp g0 as a hold is the only mechanism that ever re-opened
    jaws on this pipeline (place_empty_cup, 2026-09-13), and this function is
    the guard against the same failure entering through a noisy prediction.
    """
    g_cmd, g_prev = float(g_cmd), float(g_prev)
    if g_cmd > g_prev and (g_cmd - g_prev) < float(tol):
        return g_prev
    return g_cmd


def interpolate_window(keyposes: list, p_now, R_now, g_now: float, H: int,
                       grip_tol: float = 0.05):
    """`window` head -> H rows of (position [3], R [3, 3], gripper) at
    tau = 1/H .. 1, one per control tick.

    `keyposes` are `decode_window_path`'s dicts for ONE arm (xyz, r6, g, tau),
    sorted by tau; `(p_now, R_now, g_now)` the arm's current TCP pose and the
    gripper value last COMMANDED (not measured). Between consecutive keyposes
    position is linear, orientation slerped and the gripper linear -- the
    gripper is the seventh coordinate of the path, so a ramp that a keypose
    pair brackets fires at the keyposes' own times. Past the last keypose the
    pose and gripper hold (a window cut short by the episode's end).

    Applies `grip_no_reopen` row by row against the previous commanded value.
    """
    H = int(H)
    p_now = np.asarray(p_now, dtype=np.float64).reshape(3)
    q_now = mat_to_quat(np.asarray(R_now, dtype=np.float64))
    kp = [{"xyz": p_now, "q": q_now, "g": float(g_now), "tau": 0.0}]
    for w in keyposes:
        if float(w["tau"]) <= kp[-1]["tau"]:
            continue
        kp.append({"xyz": np.asarray(w["xyz"], dtype=np.float64).reshape(3),
                   "q": mat_to_quat(rot6d_to_mat(np.asarray(w["r6"], dtype=np.float64))),
                   "g": float(w["g"]), "tau": float(w["tau"])})
    out = []
    g_prev = float(g_now)
    j = 0
    for i in range(1, H + 1):
        tau = i / float(H)
        while j + 1 < len(kp) and kp[j + 1]["tau"] < tau:
            j += 1
        if j + 1 >= len(kp):
            a = kp[-1]
            p, q, g = a["xyz"], a["q"], a["g"]
        else:
            a, b = kp[j], kp[j + 1]
            f = (tau - a["tau"]) / max(b["tau"] - a["tau"], 1e-9)
            f = float(np.clip(f, 0.0, 1.0))
            p = a["xyz"] + f * (b["xyz"] - a["xyz"])
            q = slerp(a["q"], b["q"], f)
            g = a["g"] + f * (b["g"] - a["g"])
        g = grip_no_reopen(g, g_prev, grip_tol)
        g_prev = g
        out.append((p, quat_to_mat(q), g))
    return out


def smooth_profile(dense, boost: float = 1.5, start=None):
    """Re-time a uniformly-spaced dense path so velocity starts and ends at ZERO.

    `densify` walks each segment with `t = k / n`, i.e. CONSTANT velocity. The
    path is already one row per control tick, so it is not sparse -- but speed
    jumps 0 -> v on the first row and v -> 0 on the last, and on a real arm
    that is an acceleration spike at the start and a jolt at the end. Adding
    more rows does not help: at any density, constant velocity followed by a
    stop is the same step in velocity. Density and smoothness are different
    properties, and only the second one is wrong here.

    So this does not resample finer -- it resamples UNEVENLY, by arc length,
    under a smoothstep warp whose derivative vanishes at both ends. Same path,
    same endpoints, gentle ends.

    `boost` lengthens the queue because slowing the ends has to be paid for
    somewhere: smoothstep's peak velocity is 1.5x its mean, so 1.5x the rows
    keeps the PEAK speed equal to what the constant-velocity version used to
    run at, rather than overshooting it.

    Applied to the whole element, never per segment: easing each segment would
    bring the arm to a halt at every waypoint.

    `start` is the pose the arm is ALREADY AT, and it is not optional in
    practice. `densify` emits k = 1..n per segment, so `dense[0]` is already a
    full step away from where the arm is standing -- warping over `dense`
    alone therefore eases between the FIRST COMMANDED ROW and the last, and
    leaves the 0 -> v step at the very start exactly as it was. Prepending the
    rest pose is what makes the first commanded row a small one.
    """
    seq = ([tuple(start)] + list(dense)) if start is not None else list(dense)
    n = len(seq)
    if n < 3:
        return dense
    m = max(len(dense), int(np.ceil(float(boost) * len(dense))))
    out = []
    for k in range(1, m + 1):
        t = k / m
        s = t * t * (3.0 - 2.0 * t)          # s'(0) = s'(1) = 0
        u = s * (n - 1)
        i = min(int(np.floor(u)), n - 2)
        f = u - i
        (pa, Ra), (pb, Rb) = seq[i], seq[i + 1]
        qa, qb = mat_to_quat(Ra), mat_to_quat(Rb)
        out.append((pa * (1.0 - f) + pb * f, quat_to_mat(slerp(qa, qb, f))))
    # t = 1 lands exactly on dense[-1]; assert it rather than trust the algebra,
    # because a terminal that drifts here is a missed grasp.
    assert np.allclose(out[-1][0], dense[-1][0], atol=1e-12)
    return out


# ── executor ──────────────────────────────────────────────────────────────────
class PrimitiveExecutor:
    """One primitive -> a queue of 14-dim joint commands."""

    def __init__(self, kin: Kinematics, step_m: float = 0.005, step_rad: float = 0.05,
                 t_max: int = 200, min_steps: int = 2, control_hz: float = 25.0,
                 speed_values_mps: dict | None = None,
                 motion_profile: str = "none", profile_boost: float = 1.5):
        self.kin = kin
        self.step_m, self.step_rad = float(step_m), float(step_rad)
        self.t_max, self.min_steps = int(t_max), int(min_steps)
        self.control_hz = float(control_hz)
        #: "smooth" re-times each element so it starts and stops gently; see
        #: `smooth_profile`. Default off so the sim numbers already measured
        #: stay reproducible -- the real arm turns it on.
        self.motion_profile = str(motion_profile)
        self.profile_boost = float(profile_boost)
        # The class -> m/s table lives HERE, not in the model: the policy picks
        # a regime, we decide what the regime means.  Halving every speed for a
        # tighter safety limit is a config change, not a retrain.
        from ..datasets.lerobot.primitive_action import SPEED_VALUES_MPS
        self.speed_values = dict(speed_values_mps or SPEED_VALUES_MPS)

    def step_for(self, speed_id):
        """Commanded metres per control step for a speed class."""
        v = self.speed_values.get(int(speed_id), 0.0)
        return self.step_m if v <= 0 else max(1e-4, v / self.control_hz)

    def densify(self, poses, speed_id=None):
        """[(p, R), ...] keyposes -> a dense pose list at the configured resolution.

        The step size comes from the predicted speed CLASS through our own
        table, so the policy chooses a regime and we choose what it means.
        """
        step_m = self.step_m if speed_id is None else self.step_for(speed_id)
        out = []
        for (p0, R0), (p1, R1) in zip(poses[:-1], poses[1:]):
            q0, q1 = mat_to_quat(R0), mat_to_quat(R1)
            d_lin = float(np.linalg.norm(p1 - p0))
            d_rot = 2.0 * float(np.arccos(np.clip(abs(q0 @ q1), -1, 1)))
            n = max(self.min_steps,
                    int(np.ceil(d_lin / step_m)),
                    int(np.ceil(d_rot / self.step_rad)))
            for k in range(1, n + 1):
                t = k / n
                out.append((p0 * (1 - t) + p1 * t, quat_to_mat(slerp(q0, q1, t))))
        return out

    def execute(self, prim: dict, q_now: np.ndarray) -> tuple[np.ndarray, ExecOutcome, dict]:
        """prim: one decoded primitive. q_now: the current 14-dim joint vector.

        Returns (qpos queue [T, 14], outcome, info).  The queue always starts
        from `q_now`'s gripper values and only the acting arm's columns move --
        the other arm holds, which is what makes a (left, right) pair with one
        HOLD side执行 correctly.
        """
        side = prim.get("arm", "left")
        verb = str(prim.get("verb", "MOVE")).upper()
        q_now = np.asarray(q_now, dtype=np.float64).reshape(-1)
        cols, gcol = self.kin.arm_cols[side], self.kin.grip_col[side]
        info: dict[str, Any] = {"verb": verb, "arm": side}

        if verb in ("HOLD", "DONE"):
            return np.zeros((0, q_now.shape[0])), ExecOutcome.EMPTY, info

        p0, R0 = self.kin.fk(q_now[cols], side)
        keyposes = [(p0[0], R0[0])]
        for w in prim.get("waypoints", []):
            keyposes.append((p0[0] + np.asarray(w["dp"], float), rot6d_to_mat(w["r6"])))

        if len(keyposes) < 2:
            # GRASP is exactly this: the arm holds still and only the jaws move.
            dense = []
        else:
            dense = self.densify(keyposes, prim.get("speed_id"))
        if len(dense) > self.t_max:
            dense = dense[: self.t_max]
            info["truncated"] = True
        # AFTER the t_max clip, so the ease-out lands on the row that is
        # actually going to be the last one. Profiling first and clipping
        # second would cut the deceleration off and reintroduce the jolt it
        # exists to remove.
        if self.motion_profile == "smooth" and len(dense) >= 3:
            dense = smooth_profile(dense, self.profile_boost, start=keyposes[0])
            info["profiled"] = len(dense)

        # Gripper ramp.  `gripper=None` (the decoder's "no scalar slot came
        # through") means HOLD the current command, which for a parallel-jaw
        # gripper is the safe no-op -- the previous alternative, [0, 0],
        # commanded "close fully" and is the one silent failure with no
        # diagnostic.  A guard replaces a degenerate/reversed ramp for the
        # verbs whose gripper IS the task (see `Kinematics.grip_verb_targets`).
        g_arg = prim.get("gripper")
        if g_arg is None:
            g0 = g1 = float(q_now[gcol])
        else:
            g0, g1 = float(g_arg[0]), float(g_arg[1])
        tgt = (self.kin.grip_verb_targets or {}).get(verb)
        if tgt is not None:
            value, min_travel = float(tgt[0]), float(tgt[1])
            # Direction is signed by the TARGET'S side of the ramp: an
            # embodiment whose closed value is HIGH needs g1 > g0 to grasp.
            if (g1 - g0) * np.sign(value - g0) < min_travel:
                g0, g1 = float(q_now[gcol]), value
                info["grip_guarded"] = True
        # PLACE releases: the label's end value is what the demonstrator closed
        # to AFTER letting go, not the release itself.
        po = float(getattr(self.kin, "place_open", 0.0) or 0.0)
        if verb == "PLACE" and po > 0:
            g1 = po
            info["place_open"] = po
        # GRASP pre-opens: jaws to `grasp_preopen` BEFORE the path, then the
        # label's end value (with overshoot) after it.
        pre = None
        gp = float(getattr(self.kin, "grasp_preopen", 0.0) or 0.0)
        if verb == "GRASP" and gp > 0 and dense:
            closed = float(getattr(self.kin, "grip_closed_label", 1.0))
            # 'wider' means further from closed
            if abs(gp - closed) > abs(g0 - closed) + 1e-6:
                pre = gp
                info["grasp_preopen"] = gp
        # AFTER the guard, so a guarded ramp gets the overshoot too.  The
        # predicted (or guarded) g1 is where the object stops the jaws; the
        # command has to go PAST that or there is no squeeze.
        ov = float(getattr(self.kin, "grasp_overshoot", 0.0) or 0.0)
        if verb == "GRASP" and ov > 0:
            closed = float(getattr(self.kin, "grip_closed_label", 1.0))
            # TOWARDS closed; unchanged when the label already ends there. `closed >= g1` used to send a g1 ==
            # closed (0.0, RoboTwin-style units) the wrong way -- the GRASP opened fully (H-Bot drawer labels
            # [1.0, 0.0], scripts/hbot/check_label_exec.py 10-29); piper (closed 1.0) was saved by the clip.
            g1_cmd = float(np.clip(g1 + ov * float(np.sign(closed - g1)), 0.0, 1.0))
            if abs(g1_cmd - g1) > 1e-9:
                info["grip_overshoot"] = g1_cmd - g1
            g1 = g1_cmd
        cap = float(getattr(self.kin, "grasp_close_max", 0.0) or 0.0)
        if verb == "GRASP" and cap > 0:
            closed = float(getattr(self.kin, "grip_closed_label", 1.0))
            wider = (g1 > cap) if closed <= 0.5 else (g1 < cap)
            if wider:
                info["grip_capped"] = cap
                g1 = cap
        n_grip = max(1, int(prim.get("gripper_steps", 6))) if abs(g1 - g0) > 1e-3 else 0

        rows, seed, n_fail, first_fail = [], q_now[cols].copy(), 0, -1
        fail_mm: list = []
        if pre is not None:
            # Pre-open with the arm standing still, then the path runs with
            # the jaws at `pre`; the closing ramp below starts from `pre`.
            n_pre = max(1, int(prim.get("gripper_steps", 6)))
            for k in range(n_pre):
                row = q_now.copy()
                row[gcol] = g0 + (pre - g0) * (k + 1) / n_pre
                rows.append(row)
            g0 = pre
            n_grip = max(1, int(prim.get("gripper_steps", 6))) if abs(g1 - g0) > 1e-3 else 0
        for i, (p, R) in enumerate(dense):
            q, ok = self.kin.ik(p, R, side, seed)
            if not ok and first_fail < 0:
                first_fail = i
            if not ok:
                fail_mm.append(1e3 * float(getattr(self.kin, "last_ik_pos_err_m", 0.0)))
            n_fail += int(not ok)
            seed = q
            row = (rows[-1] if rows else q_now).copy()
            row[cols] = q
            row[gcol] = g0
            rows.append(row)
        n_path = len(rows) - (0 if pre is None else max(1, int(prim.get("gripper_steps", 6))))
        ocr = int(getattr(self.kin, "grasp_close_rows", 0) or 0)
        if verb == "GRASP" and n_grip and ocr > 0 and n_path >= ocr:
            # Blend the closing ramp into the LAST `ocr` path rows.
            for k in range(ocr):
                rows[len(rows) - ocr + k][gcol] = g0 + (g1 - g0) * (k + 1) / ocr
            info["grip_close_overlap_rows"] = ocr
        else:
            for k in range(n_grip):
                row = (rows[-1] if rows else q_now).copy()
                row[gcol] = g0 + (g1 - g0) * (k + 1) / n_grip
                rows.append(row)

        # `first_fail` counts DENSE rows (the path); the gripper ramp rows that
        # follow are still valid -- they only touch the jaw.  Path rows are
        # 1:1 with dense rows, so rows[first_fail] IS the bad row: a caller
        # cutting the queue there keeps the good prefix and drops the pose
        # nobody verified.  -1 = no failure.
        info.update(n_dense=len(dense), n_ik_fail=n_fail, n_rows=len(rows),
                    first_fail_row=first_fail)
        if fail_mm:
            # How far the refused rows really were: tolerance-level residuals
            # out of a singular pose read very differently from a target the
            # arm cannot reach, and the flag alone cannot tell them apart.
            info["ik_fail_mm_p50"] = float(np.percentile(fail_mm, 50))
            info["ik_fail_mm_max"] = float(max(fail_mm))
        if not rows:
            return np.zeros((0, q_now.shape[0])), ExecOutcome.EMPTY, info
        out = np.stack(rows)
        if n_fail:
            return out, ExecOutcome.UNREACHABLE, info
        if info.get("truncated"):
            return out, ExecOutcome.TIMEOUT, info
        return out, ExecOutcome.OK, info

    def execute_window(self, keyposes_left: list, keyposes_right: list, q_now,
                       H: int, g_now=None, grip_tol: float = 0.05):
        """`window` head: both arms' keyposes -> [H, 14] joint rows, one per tick.

        Unlike `execute`, there is no speed class and no densify-by-distance:
        the rows are the window's own frames (`tau`), so 50 frames of window
        are 50 rows, and the gripper column follows the keyposes' gripper
        values along the path (see `interpolate_window`). An IK failure on a
        row repeats the previous row (a one-tick hold) and is counted in
        `info["n_ik_fail"]`; the outcome is UNREACHABLE only if the terminal
        row failed.

        `g_now` is the last COMMANDED gripper per arm (label units); None
        falls back to the measured value in `q_now`.
        """
        q_now = np.asarray(q_now, dtype=np.float64).reshape(-1)
        H = int(H)
        rows = np.repeat(q_now[None, :], H, axis=0)
        info: dict[str, Any] = {"n_ik_fail": 0, "n_rows": H, "terminal_fail": False}
        for a, (side, kps) in enumerate((("left", keyposes_left), ("right", keyposes_right))):
            cols, gcol = self.kin.arm_cols[side], self.kin.grip_col[side]
            p0, R0 = self.kin.fk(q_now[cols], side)
            g0 = float(q_now[gcol]) if g_now is None else float(g_now[a])
            plan = interpolate_window(kps or [], p0[0], R0[0], g0, H, grip_tol)
            seed = q_now[cols].copy()
            for i, (p, R, g) in enumerate(plan):
                q, ok = self.kin.ik(p, R, side, seed)
                if ok:
                    rows[i, cols] = q
                    seed = q
                else:
                    info["n_ik_fail"] += 1
                    rows[i, cols] = rows[i - 1, cols] if i > 0 else q_now[cols]
                    if i == H - 1:
                        info["terminal_fail"] = True
                rows[i, gcol] = g
        outcome = ExecOutcome.UNREACHABLE if info["terminal_fail"] else ExecOutcome.OK
        return rows, outcome, info

    def execute_pair(self, left: dict | None, right: dict | None, q_now):
        """A (left, right) sequence element -> one interleaved queue.

        The two arms are executed into the SAME rows so simultaneity survives;
        the shorter side holds its last command while the longer one finishes.
        """
        qs, outs, infos = [], [], []
        for prim in (left, right):
            if prim is None:
                qs.append(np.zeros((0, np.asarray(q_now).size)))
                outs.append(ExecOutcome.EMPTY)
                infos.append({})
                continue
            q, o, i = self.execute(prim, q_now)
            qs.append(q)
            outs.append(o)
            infos.append(i)
        T = max((q.shape[0] for q in qs), default=0)
        if T == 0:
            return np.zeros((0, np.asarray(q_now).size)), outs, infos
        merged = np.repeat(np.asarray(q_now, float).reshape(1, -1), T, axis=0)
        for prim, q in zip((left, right), qs):
            if prim is None or q.shape[0] == 0:
                continue
            side = prim.get("arm", "left")
            cols, gcol = self.kin.arm_cols[side], self.kin.grip_col[side]
            pad = np.repeat(q[-1:], T - q.shape[0], axis=0) if q.shape[0] < T else None
            full = np.concatenate([q, pad]) if pad is not None else q
            merged[:, cols] = full[:, cols]
            merged[:, gcol] = full[:, gcol]
        return merged, outs, infos
