"""Primitive plans -> joint commands a REAL arm can be given.

`PrimitiveExecutor` already turns a primitive into a qpos queue, and in the
simulator that queue IS the command.  On hardware three things sit between the
two, and none of them belong inside the executor:

* **Units.**  The action space is trained in LABEL units -- piper's gripper is
  recorded as an opening percentage and `48_build_piper_labels.py` divides it
  by 100, so every gripper number downstream of the labels is 0-1 while every
  gripper number the robot exchanges is 0-100.  A factor of 100 on that channel
  is the difference between closing the jaws and not moving them, and it is
  invisible in simulation because RoboTwin's channel is already 0-1.  So the
  conversion is done ONCE, at this boundary, and the executor keeps speaking
  label units.
* **A rate limit.**  The executor picks its step size in CARTESIAN space from
  the predicted speed class.  Joint speed is that divided by the Jacobian, so
  near a singularity a 3 mm Cartesian step is an arbitrarily large joint step.
  The fix is to TIME-STRETCH, never to clip: clipping a joint step moves the
  TCP somewhere the policy did not ask for, which in a waypoint action space is
  the one thing that must not happen silently.  Sub-dividing keeps the path and
  spends more control periods on it.
* **Discontinuity is not slowness.**  Past some size a joint step is not a fast
  move, it is an IK branch flip (measured at 2.11 rad on piper -- see
  `Kinematics.branch_guard`).  Stretching THAT would sweep the arm through a
  different configuration at full extension.  It truncates the plan instead and
  says so.

What this module does NOT do is fix a bad plan.  An unreachable waypoint, a
flip, a rate violation -- each is reported with the row index where it happened
and the queue is cut there.  A real arm executing a partially-wrong plan slowly
is the failure mode that breaks hardware.

    robot state [14] (gripper 0-100)
      -> to_label       gripper /100
      -> PrimitiveActionSource -> [T,14] label-unit rows
      -> sanitise       joint limits, rate stretch, discontinuity cut
      -> to_robot       gripper *100
      -> [T',14] commands at control_hz
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .primitive_executor import ExecOutcome, Kinematics


class Termination(str, Enum):
    """Why the closed loop stopped. A real rig needs all four."""

    RUNNING = "running"
    DONE = "done"              # the policy said DONE, confirmed `done_streak` times
    STALLED = "stalled"        # `stall_limit` consecutive plans produced no motion
    REPLAN_CAP = "replan_cap"  # the episode budget ran out
    REFUSED = "refused"        # too many plans refused by the safety envelope


class PlanStatus(str, Enum):
    """Why a command queue ends where it does."""

    OK = "ok"
    EMPTY = "empty"                    # the policy asked for nothing (HOLD/DONE)
    CUT_UNREACHABLE = "unreachable"    # IK failed; queue holds the good prefix
    CUT_DISCONTINUITY = "discontinuity"  # joint jump too big to be a motion
    CUT_LIMIT = "limit"                # a solution sat outside the joint limits
    JOIN_FAR = "join_far"              # first row is far from where the arm IS


@dataclass
class SafetyLimits:
    """The envelope, in LABEL units, for one 14-dim command vector.

    `dq_max_rad` is per control step, so it scales with `control_hz` -- state
    it as a VELOCITY and let the adapter divide, otherwise changing the control
    rate silently changes the safety limit.
    """

    q_lo: np.ndarray                 # [14], -inf on the gripper columns
    q_hi: np.ndarray                 # [14]
    dq_max_rad_per_s: float = 1.2    # per joint; calibrate from the demos
    dgrip_per_s: float = 4.0         # label units/s (x100 = %/s on piper)
    #: Past this, a step is a branch flip, not a fast move.  Kept well above
    #: anything the demonstrations do and well below a flip (pi would be a full
    #: wrist roll; half of that is already unmistakable).
    dq_discontinuity_rad: float = 0.6
    #: How far the first commanded row may sit from the measured pose before
    #: the plan is refused.  A plan is anchored at the OBSERVATION, so some gap
    #: is expected and healthy; a large one means the arm is not where the plan
    #: thinks and joining it would be a lunge.
    join_max_rad: float = 0.35
    #: Cap on rows inserted for one step, so a pathological stretch cannot
    #: produce a multi-second creep instead of a reported failure.
    max_substeps: int = 24

    @classmethod
    def from_kinematics(cls, kin: Kinematics, n_dof: int = 14, margin_rad: float = 0.0,
                        client_limits: dict | None = None, **kw) -> "SafetyLimits":
        """Joint bounds straight from the URDF, optionally pulled in by a margin.

        MEASURED: the margin must default to ZERO.  It was 0.02 rad on the
        reasoning that commanding a joint exactly at its limit invites a
        controller fault -- but piper's demonstrations LIVE on two of their
        limits (j2 rests at exactly 0.000, its lower bound, and j5 reaches
        1.222 against a 1.220 bound), so a margin clamps the demonstrated
        motion itself: 5699 clamps over 12 episodes, 8.7% of all commanded
        joint values, none of them a real violation.  A margin is a property of
        a particular controller, so it belongs in that rig's config, not in a
        default that silently edits every pose the policy asks for.
        """
        lo = np.full(n_dof, -np.inf)
        hi = np.full(n_dof, np.inf)
        # INTERSECT with the controller's own limits when they are known.
        #
        # The URDF says what the linkage can do; the thing that actually runs
        # the arm says what it will accept, and on the 4.180 piper client the
        # two disagree in BOTH directions -- j3 the URDF allows +2.697 where
        # the client clips to 0, j6 the URDF is a full radian wider, and j5 the
        # URDF is TIGHTER than the client (and than the recording, which
        # reaches 1.222 against a 1.220 bound).
        #
        # Which way the disagreement runs decides the failure. Too WIDE is the
        # dangerous one: `ensure_safe_actuator_values` clips silently, so a
        # mirrored-elbow solution with j3 = +1.2 is executed as j3 = 0 -- a
        # completely different pose, with no error raised anywhere in the
        # stack. Too NARROW only costs reach. Solving inside the intersection
        # makes both go away, and anything the intersection refuses is refused
        # HERE, where it is reported.
        cl = client_limits or {}
        for side, cols in kin.arm_cols.items():
            lim = np.asarray(kin.chains[side].lim, dtype=np.float64).copy()
            for j in range(lim.shape[0]):
                c = cl.get("joint%d" % (j + 1))
                if c is not None:
                    lim[j, 0] = max(lim[j, 0], float(c[0]))
                    lim[j, 1] = min(lim[j, 1], float(c[1]))
            lo[cols] = lim[:, 0] + margin_rad
            hi[cols] = lim[:, 1] - margin_rad
        for side, gcol in kin.grip_col.items():
            lo[gcol], hi[gcol] = 0.0, 1.0   # label units; `to_robot` scales back
        return cls(q_lo=lo, q_hi=hi, **kw)


@dataclass
class PlanReport:
    """What happened to one plan, in enough detail to act on.

    Counters rather than a bool: on hardware the interesting question is never
    "did it succeed" but "how much of it ran and where did it stop".
    """

    status: PlanStatus = PlanStatus.OK
    n_rows_in: int = 0
    n_rows_out: int = 0
    cut_at: int = -1                  # row index of the first refusal, -1 = none
    n_stretched: int = 0              # steps that needed sub-division
    n_inserted: int = 0               # extra control periods spent on them
    n_clamped: int = 0                # joint values pulled to a limit
    clamp_by_col: dict = field(default_factory=dict)   # column -> count
    join_rad: float = 0.0
    max_dq_rad: float = 0.0
    exec_outcomes: list = field(default_factory=list)
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status in (PlanStatus.OK, PlanStatus.EMPTY)


class DeployAdapter:
    """The unit + safety boundary between the action space and the robot.

    Stateless with respect to the robot: every call takes the measured state,
    so a dropped cycle or an external stop cannot leave it believing the arm is
    somewhere it is not.
    """

    def __init__(self, kin: Kinematics, limits: SafetyLimits | None = None,
                 control_hz: float = 30.0):
        self.kin = kin
        self.control_hz = float(control_hz)
        self.limits = limits or SafetyLimits.from_kinematics(kin)

    # ── units ────────────────────────────────────────────────────────────────
    def to_label(self, q_robot) -> np.ndarray:
        """Robot state -> label units (the only place the gripper is divided).

        Also the only place the gripper POLARITY is applied. The recorded
        channel can run opposite to the driver's -- see `Kinematics.grip_invert`
        -- and mirroring it here keeps every consumer above (the model, the slot
        normaliser, `grip_verb_targets`, the executor's ramps) in the single
        convention they were trained in.
        """
        q = np.asarray(q_robot, dtype=np.float64).copy().reshape(-1)
        s = float(self.kin.grip_scale) or 1.0
        for side, gcol in self.kin.grip_col.items():
            q[gcol] = (s - q[gcol]) / s if self._inverted(side) else q[gcol] / s
        return q

    def _inverted(self, side: str) -> bool:
        """Whether `side`'s gripper channel is mirrored (see Kinematics.grip_invert_arms)."""
        if not bool(getattr(self.kin, "grip_invert", False)):
            return False
        arms = getattr(self.kin, "grip_invert_arms", None)
        return True if arms is None else side in arms

    def to_recorded(self, q_robot) -> np.ndarray:
        """Robot state in the RECORDED channel's own units -- NOT divided.

        This is what `proprio.build_proprio` expects. Training feeds it the raw
        dataset row and it divides the gripper by `grip_scale` ITSELF; handing
        it `to_label` output divides twice, and the model's gripper feature
        arrives 105x too small -- pinned near 0.0, which in the training
        convention reads as "jaws fully open", on every frame, forever.

        That is not cosmetic. The gripper channel is how the policy knows it has
        already closed on something. Told permanently that it has not, it
        re-issues GRASP after every MOVE and the jaws ratchet further shut each
        time -- the MOVE/GRASP oscillation seen on 4.180, with the arm then
        approaching with the jaws already closed.

        Polarity IS applied here, because that is a property of the channel
        rather than of the scaling.
        """
        q = np.asarray(q_robot, dtype=np.float64).copy().reshape(-1)
        s = float(self.kin.grip_scale) or 1.0
        for side, gcol in self.kin.grip_col.items():
            if self._inverted(side):
                q[gcol] = s - q[gcol]
        return q

    def to_robot(self, rows) -> np.ndarray:
        """Label-unit commands -> robot units, gripper clipped to its range."""
        out = np.asarray(rows, dtype=np.float64).copy()
        if out.ndim == 1:
            out = out[None]
        s = float(self.kin.grip_scale) or 1.0
        for side, gcol in self.kin.grip_col.items():
            v = np.clip(out[:, gcol], 0.0, 1.0)
            out[:, gcol] = (1.0 - v) * s if self._inverted(side) else v * s
        return out

    def hold_command(self, q_robot, last_grip: dict | None = None) -> np.ndarray:
        """The one-row DO-NOTHING command, in ROBOT units.

        Joints: the measured pose, the only inert target for them.  Jaws: the
        LAST COMMANDED value when one is known, NOT the measured width.

        Those differ exactly when it matters.  A gripper holding an object is
        stalled on it: the drive's target is the commanded width and the
        readback is the object's width.  Command the readback and the position
        error -- which IS the grip force on a position-controlled jaw -- drops
        to zero, and the object is released by a command that looks like
        "stay where you are".  Every HOLD, every DONE and every plan the
        envelope refuses goes through here, so this is not a corner case.

        `last_grip` is `PrimitiveActionSource.last_grip` (label units, per
        side); a side without an entry keeps the measured value, which is
        right for jaws nothing has commanded yet.
        """
        q = np.asarray(q_robot, dtype=np.float64).reshape(1, -1).copy()
        for side, gcol in self.kin.grip_col.items():
            lg = (last_grip or {}).get(side)
            if lg is None:
                continue
            lab = np.zeros(q.shape[1])
            lab[gcol] = float(lg)
            q[0, gcol] = self.to_robot(lab)[0, gcol]
        return q

    # ── safety ───────────────────────────────────────────────────────────────
    def sanitise(self, rows, q_now_label, outcomes=None, infos=None) -> tuple[np.ndarray, PlanReport]:
        """Label-unit rows -> a queue that is safe to send, plus why it ends.

        Order matters.  Limits are checked BEFORE the rate stretch, because a
        clamped row changes the step that the stretch would then be sizing; and
        the discontinuity test comes before the stretch for the same reason --
        there is no point sub-dividing a step that is going to be refused.

        `infos` is `PrimitiveExecutor.execute_pair`'s info list.  With it, an
        UNREACHABLE outcome cuts the queue at the exact row whose IK failed
        (`first_fail_row`); without it the old behaviour stands (label only).
        """
        lim = self.limits
        rep = PlanReport(exec_outcomes=list(outcomes or []))
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim == 1:
            rows = rows[None]
        rep.n_rows_in = int(rows.shape[0])
        q0 = np.asarray(q_now_label, dtype=np.float64).reshape(-1)
        if rep.n_rows_in == 0:
            rep.status = PlanStatus.EMPTY
            return np.zeros((0, q0.size)), rep

        # An UNREACHABLE outcome means some waypoint's IK did not converge, and
        # the solver's best-effort q can pass every check below (small steps,
        # in range) while the TCP is nowhere the policy asked -- commanding it
        # is how a real arm drifts along an unverified path.  The executor
        # records which row first failed; the merged pair is row-aligned across
        # arms, so the MIN over arms is the right cut for both.  Kept rows
        # include row `unreach_cut` itself only if it was already in `out` --
        # the cut drops it (the loop checks BEFORE emitting row i).
        unreachable = any(o is ExecOutcome.UNREACHABLE for o in rep.exec_outcomes)
        fail_rows = [int(i.get("first_fail_row", -1)) for i in (infos or [])
                     if i and int(i.get("first_fail_row", -1)) >= 0]
        unreach_cut = min(fail_rows) if (unreachable and fail_rows) else -1

        arm_cols = [c for c in self.kin.arm_cols.values()]

        # 1. joint limits
        clamped = np.clip(rows, lim.q_lo, lim.q_hi)
        hit = np.abs(clamped - rows) > 1e-9
        rep.n_clamped = int(hit.sum())
        if rep.n_clamped:
            # WHICH joint, not how many: one joint pinned on every row is a
            # wrong limit, a scatter across joints is a plan running out of
            # workspace, and the totals look identical.
            for c in np.flatnonzero(hit.any(0)):
                rep.clamp_by_col[int(c)] = int(hit[:, c].sum())
        rows = clamped

        # 2. per-step size, measured on the ARM columns only (the gripper has
        #    its own, much larger, allowance)
        dq_max = lim.dq_max_rad_per_s / self.control_hz
        dgrip_max = lim.dgrip_per_s / self.control_hz
        prev = q0
        out = [q0.copy()]          # seed; dropped before returning
        cut = -1
        for i in range(rows.shape[0]):
            if unreach_cut >= 0 and i >= unreach_cut:
                cut, rep.status = unreach_cut, PlanStatus.CUT_UNREACHABLE
                break
            step = rows[i] - prev
            dq = max(float(np.abs(step[c]).max()) for c in arm_cols)
            rep.max_dq_rad = max(rep.max_dq_rad, dq)
            if dq > lim.dq_discontinuity_rad:
                cut, rep.status = i, PlanStatus.CUT_DISCONTINUITY
                break
            dg = max(abs(float(step[g])) for g in self.kin.grip_col.values())
            n = max(1, int(np.ceil(dq / dq_max)), int(np.ceil(dg / dgrip_max)))
            if n > lim.max_substeps:
                cut, rep.status = i, PlanStatus.CUT_LIMIT
                break
            if n > 1:
                rep.n_stretched += 1
                rep.n_inserted += n - 1
                for k in range(1, n + 1):
                    out.append(prev + step * (k / n))
            else:
                out.append(rows[i].copy())
            prev = out[-1]

        if cut < 0 and unreachable:
            # infos absent or no first_fail_row recorded: label-only (legacy).
            rep.status = PlanStatus.CUT_UNREACHABLE

        # 3. the join: how far the first command sits from the measured pose
        if len(out) > 1:
            j = out[1] - q0
            rep.join_rad = max(float(np.abs(j[c]).max()) for c in arm_cols)
            if rep.join_rad > lim.join_max_rad:
                rep.status = PlanStatus.JOIN_FAR
                rep.cut_at = 0
                return np.zeros((0, q0.size)), rep

        rep.cut_at = cut
        queue = np.stack(out[1:]) if len(out) > 1 else np.zeros((0, q0.size))
        rep.n_rows_out = int(queue.shape[0])
        if rep.n_rows_out == 0 and rep.status is PlanStatus.OK:
            rep.status = PlanStatus.EMPTY
        return queue, rep

    # ── the whole boundary in one call ───────────────────────────────────────
    def commands(self, rows_label, q_robot, outcomes=None, infos=None):
        """Executor output + measured robot state -> (commands, report).

        The returned array is in ROBOT units and can go straight to the arm.
        """
        q_label = self.to_label(q_robot)
        safe, rep = self.sanitise(rows_label, q_label, outcomes, infos=infos)
        return self.to_robot(safe), rep


class DeployRunner:
    """Observation -> command queue, with the plan pipelined against inference.

    Thin on purpose.  Everything robot-specific is in the embodiment config and
    everything policy-specific is in `PrimitiveActionSource`; what is left here
    is the loop shape a real rig needs -- ask for a plan before the queue
    drains, keep serving commands while the model thinks, and surface the
    report rather than swallowing it.
    """

    def __init__(self, source, adapter: DeployAdapter, lead_steps: int = 8,
                 done_streak: int = 2, stall_limit: int = 8, replan_cap: int = 60,
                 refuse_limit: int = 5):
        from .primitive_decode import PipelinedQueue
        self.src = source
        self.ad = adapter
        self.q = PipelinedQueue(lead_steps=lead_steps)
        self.reports: list[PlanReport] = []
        #: Consecutive DONE predictions before the loop is allowed to stop.
        #:
        #: One is not enough on hardware.  RoboTwin's eval ended 2-3% of
        #: episodes on a premature DONE, and in simulation that costs a score;
        #: on a real arm it releases an object mid-air or walks away from a
        #: half-inserted part.  Requiring the prediction to survive one more
        #: observation costs ~1 replan at the end of a successful episode and
        #: turns a single bad frame into a non-event.  Raise it for tasks whose
        #: end state is visually ambiguous.
        self.done_streak = int(done_streak)
        #: A plan that commands no motion is normal ONCE (a real HOLD, a wait
        #: for settling). Repeated forever it is the v8 fixed point: the policy
        #: re-predicts the same do-nothing element and the arm never moves.
        #: In simulation that burns the replan budget; on hardware it looks like
        #: the robot is working when it is not, so it gets its own outcome.
        self.stall_limit = int(stall_limit)
        self.replan_cap = int(replan_cap)
        self.refuse_limit = int(refuse_limit)
        self.n_replans = 0
        self._done_seen = 0
        self._empty_seen = 0
        self._refused_seen = 0
        self.termination: Termination = Termination.RUNNING

    def wants_observation(self) -> bool:
        return self.q.should_request_observation()

    def plan(self, model_out, q_robot_at_observation, q_robot_now=None) -> PlanReport:
        """Fold a fresh prediction into the queue.

        `q_robot_at_observation` is what the MODEL saw and anchors the plan;
        `q_robot_now` is where the arm has since got to and decides where the
        queue joins it.  Passing the same vector for both is correct only when
        inference is instant.
        """
        import time
        t0 = time.perf_counter()
        q_obs_label = self.ad.to_label(q_robot_at_observation)
        now_label = (q_obs_label if q_robot_now is None
                     else self.ad.to_label(q_robot_now))
        rows = self.src.rows(model_out, q_obs_label)
        safe, rep = self.ad.sanitise(rows, now_label, self.src.last_outcomes,
                                     infos=self.src.last_info)
        rep.seconds = time.perf_counter() - t0
        if safe.shape[0]:
            self.q.replace(safe, now_label)
        self.reports.append(rep)
        self.n_replans += 1

        # Termination is decided HERE, on the plan, not by the caller polling
        # `done()`: the streak and the stall counter are state that only the
        # loop sees, and a caller that forgets them gets exactly the two
        # failure modes above.
        self._done_seen = self._done_seen + 1 if self.src.done() else 0
        self._empty_seen = self._empty_seen + 1 if rep.n_rows_out == 0 else 0
        self._refused_seen = 0 if rep.ok else self._refused_seen + 1
        if self._done_seen >= self.done_streak:
            self.termination = Termination.DONE
        elif self._refused_seen >= self.refuse_limit:
            self.termination = Termination.REFUSED
        elif self._empty_seen >= self.stall_limit:
            self.termination = Termination.STALLED
        elif self.n_replans >= self.replan_cap:
            self.termination = Termination.REPLAN_CAP
        return rep

    def next_command(self, q_robot_now=None):
        """-> one [14] command in ROBOT units, or None when the queue is dry."""
        row = self.q.pop()
        if row is None:
            return None
        return self.ad.to_robot(row)[0]

    def done(self) -> bool:
        """True once the loop should stop, for ANY reason -- read `termination`
        to find out which. A rig that only tests "did the policy say DONE"
        never notices the stall."""
        return self.termination is not Termination.RUNNING

    def reset(self):
        """Clear the queue and the termination state for a new episode.

        Separate from construction because the adapter and the policy are
        expensive to rebuild and a real session runs many episodes back to
        back; and explicit because a runner silently reused across episodes
        carries its DONE streak into the next one.
        """
        from .primitive_decode import PipelinedQueue
        self.q = PipelinedQueue(lead_steps=self.q.lead_steps)
        self.reports = []
        self.n_replans = 0
        self._done_seen = self._empty_seen = self._refused_seen = 0
        self.termination = Termination.RUNNING
