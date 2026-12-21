"""Batched FK / damped-least-squares IK for a single URDF serial chain.

S5's base search needs a feasibility rate over ~10^4 candidate base poses x ~20
keyframes per segment.  A per-solve Python loop cannot pay for that, so both FK
and IK here are vectorised over the batch with einsum: one solve and ten
thousand solves cost nearly the same per element.

Built on urdf_kin, whose FK was validated to 2.6e-13 and anchored against three
published reach specs (plan S5.1).  `selftest()` closes the loop the other way:
sample q, run FK, then IK back from a different seed and require the recovered
pose to match -- which tests the solver rather than the model.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urdf_kin as uk  # noqa: E402


class Chain:
    """A serial chain flattened into arrays so FK can run on a whole batch."""

    def __init__(self, robot: uk.Robot, joints: list[str], tip: str, base: str | None = None):
        """`base` is the frame FK is expressed in; defaults to the parent link of
        the first actuated joint.

        This matters for the three morphologies whose URDF root is not the arm
        mount: Unitree G1 (root pelvis, arm base torso_link), Zerith H1 (root
        dipan_link, arm base body_yaw_link) and Aloha-Agilex (root footprint,
        arm base fl_base_link).  Measuring from the root there would fold a
        torso or mobile-base offset into every pose, and the base search would
        then place the robot by that offset.
        """
        self.robot = robot
        self.joints = list(joints)
        self.tip = tip
        self.base = base or robot.joints[self.joints[0]].parent
        chain = robot.chain_to(tip)
        below = set(robot.chain_to(self.base))
        chain = [jn for jn in chain if jn not in below]
        jset = set(self.joints)
        missing = jset - set(chain)
        if missing:
            raise ValueError(f"{sorted(missing)} are not on the chain to {tip}")

        # Fixed/mimic joints between actuated ones collapse into constant
        # transforms, so the batched FK only ever multiplies n+1 matrices.
        self.pre = []
        self.axes = []
        self.types = []
        acc = np.eye(4)
        for jn in chain:
            j = robot.joints[jn]
            if jn in jset:
                self.pre.append(acc @ j.origin)
                self.axes.append(j.axis.copy())
                self.types.append(j.jtype)
                acc = np.eye(4)
            else:
                acc = acc @ robot.joint_transform(j, 0.0)
        self.post = acc
        self.pre = np.stack(self.pre)
        self.axes = np.stack(self.axes)
        self.n = len(self.joints)
        # Per-joint constants of the rotation formula T = I + s*K + (1-c)*K@K:
        # K depends ONLY on the joint axis, yet _joint_mats rebuilt it (and K@K)
        # every call and every iteration -- on the executor's B=1 path np.cross
        # and these rebuilds were 40%+ of a solve (profiled 2026-09-15).  Same
        # formula, same dtype: bit-identical results, no rebuild.
        self._K = np.stack([
            np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            for k in self.axes
        ])
        self._K2 = self._K @ self._K
        self._eye3 = np.eye(3)
        # Strict upper bound on |p_tip| in this frame: joint rotations never move
        # a frame's own origin, so the tip can be no further from the base than
        # the sum of the constant translations between joints.  Nothing sampled,
        # nothing fitted -- a target beyond this is unreachable as a matter of
        # geometry, and `ik` refuses it without a single FK (plan S9.30 (c)#1:
        # unconverged frames cost 22x a converged one, so not starting is the
        # whole optimisation).
        self.max_reach = float(
            sum(np.linalg.norm(P[:3, 3]) for P in self.pre) + np.linalg.norm(self.post[:3, 3])
        )
        self.lim = robot.limits(self.joints)
        # the URDF's own limits, BEFORE clamping: a joint declared +-10 rad may
        # legitimately be unwrapped past +-pi to keep a trajectory continuous
        self.lim_raw = self.lim.copy()
        for i, jn in enumerate(self.joints):  # clamp placeholder limits, as S5.1 does
            j = robot.joints[jn]
            if j.jtype in ("revolute", "continuous") and j.upper - j.lower > 2 * math.pi + 0.01:
                # +-2pi, not +-pi: a +-pi clamp forces a BRANCH FLIP whenever a
                # continuous joint crosses +-180 deg -- measured on ARX-X5 as
                # joint1 +179 / joint6 -173 deg jumps with q6 sitting at the
                # clamp.  The URDF allows +-10 rad; one extra turn is enough
                # for any segment and the post-hoc unwrap in S6 keeps the
                # exported joints continuous.  Reach measurement (robot_reach)
                # keeps its own +-pi clamp; reach does not depend on the wrap.
                self.lim[i] = (-2 * math.pi, 2 * math.pi)

    # -- kinematics ---------------------------------------------------------- #

    def _joint_mats(self, q):
        """(B,n) -> (B,n,4,4) local joint transforms."""
        B, n = q.shape
        T = np.zeros((B, n, 4, 4))
        T[..., 3, 3] = 1.0
        for i in range(n):
            if self.types[i] == "prismatic":
                k = self.axes[i]
                T[:, i, :3, :3] = self._eye3
                T[:, i, :3, 3] = q[:, i, None] * k
            else:
                c, s = np.cos(q[:, i]), np.sin(q[:, i])
                T[:, i, :3, :3] = (
                    self._eye3[None] + s[:, None, None] * self._K[i][None]
                    + (1 - c)[:, None, None] * self._K2[i][None]
                )
        return T

    def fk(self, q):
        """(B,n) -> (B,4,4) tip pose in the chain's base frame."""
        q = np.atleast_2d(q)
        J = self._joint_mats(q)
        T = np.tile(np.eye(4), (q.shape[0], 1, 1))
        for i in range(self.n):
            T = T @ self.pre[i][None] @ J[:, i]
        return T @ self.post[None]

    def fk_jac(self, q):
        """(B,n) -> tip pose (B,4,4) AND geometric Jacobian (B,6,n), one pass.

        Same convention as `_err`: the rotation error is an axis-angle vector in
        the chain BASE frame, so the angular rows are the joint axes themselves
        and the linear rows are z_i x (p_tip - p_i).  The numeric version needs
        n+1 forward passes for the same result; measured 4.5-5.0x slower, with
        the two agreeing to 2e-7 (bench_ik.py).
        """
        q = np.atleast_2d(q)
        B, n = q.shape
        Jm = self._joint_mats(q)
        T = np.tile(np.eye(4), (B, 1, 1))
        axes = np.zeros((B, n, 3))
        origins = np.zeros((B, n, 3))
        for i in range(n):
            T = T @ self.pre[i][None]
            axes[:, i] = T[:, :3, :3] @ self.axes[i]  # a joint's own rotation leaves its axis fixed
            origins[:, i] = T[:, :3, 3]
            T = T @ Jm[:, i]
        T = T @ self.post[None]
        p = T[:, :3, 3]
        J = np.zeros((B, 6, n))
        for i in range(n):
            if self.types[i] == "prismatic":
                J[:, :3, i] = axes[:, i]
            else:
                # hand-rolled cross product: np.cross spends most of its time
                # in moveaxis/normalize_axis_tuple dispatch (measured 40% of a
                # B=1 solve); this is the same formula without the dispatch.
                d = p - origins[:, i]
                a = axes[:, i]
                col = J[:, :3, i]                     # (B, 3) view, written in place
                col[:, 0] = a[:, 1] * d[:, 2] - a[:, 2] * d[:, 1]
                col[:, 1] = a[:, 2] * d[:, 0] - a[:, 0] * d[:, 2]
                col[:, 2] = a[:, 0] * d[:, 1] - a[:, 1] * d[:, 0]
                J[:, 3:, i] = a
        return T, J

    def unreachable(self, target):
        """(B,) mask of targets provably outside the workspace.  See max_reach."""
        target = np.asarray(target, dtype=np.float64)
        return np.linalg.norm(target[:, :3, 3], axis=1) > self.max_reach

    # -- IK ------------------------------------------------------------------ #

    @staticmethod
    def _err(cur, tgt):
        """(B,6) twist error: position, then rotation as an axis-angle vector."""
        e = np.zeros((len(cur), 6))
        e[:, :3] = tgt[:, :3, 3] - cur[:, :3, 3]
        R = tgt[:, :3, :3] @ cur[:, :3, :3].transpose(0, 2, 1)
        w = np.stack(
            [R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1
        )
        s = np.linalg.norm(w, axis=1) * 0.5
        c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) * 0.5, -1, 1)
        ang = np.arctan2(s, c)
        scale = np.where(s > 1e-9, ang / np.maximum(s * 2, 1e-12), 0.5)
        e[:, 3:] = w * scale[:, None]
        return e

    def jacobian(self, q):
        """(B,6,n) analytic Jacobian; `jacobian_numeric` is the reference."""
        return self.fk_jac(q)[1]

    def jacobian_numeric(self, q, eps=1e-6):
        """Numeric (B,6,n).  Kept as the reference the analytic one is checked
        against (`selftest`), since it cannot disagree with the FK it is
        differentiating."""
        B = q.shape[0]
        T0 = self.fk(q)
        J = np.zeros((B, 6, self.n))
        for i in range(self.n):
            dq = q.copy()
            dq[:, i] += eps
            J[:, :, i] = self._err(T0, self.fk(dq)) / eps
        return J

    def ik(self, target, seed=None, iters=120, lam=0.05, pos_tol=5e-3, rot_tol=0.05,
           null_target=None, null_gain=0.2, stop_frac=0.1):
        """Batched damped least squares.  Returns (q, ok, pos_err, rot_err).

        `null_target` (n,) adds a posture prior in the task null space:
        dq += null_gain * (I - J^+ J)(null_target - q).  On a 7-DoF arm that is
        the classic elbow/rest-posture term; on a 6-DoF arm the projector is
        ~0 away from singularities, so the prior only acts where the pose
        under-determines the joints -- which is exactly where solutions drift.
        """
        target = np.asarray(target, dtype=np.float64)
        B = len(target)
        lo, hi = self.lim[:, 0], self.lim[:, 1]
        q = np.clip(
            np.broadcast_to(0.5 * (lo + hi), (B, self.n)).copy() if seed is None
            else np.atleast_2d(seed).repeat(B, 0) if np.ndim(seed) == 1 else seed.copy(),
            lo, hi,
        )
        eye6 = np.eye(6)[None]
        # Three ways an element leaves the iteration, all of them measured in
        # plan S9.30(a): it converged; its target is outside the workspace; or it
        # stopped moving.  Before this, EVERY element iterated until the SLOWEST
        # one converged, so one unreachable frame in a batch of one cost the full
        # `iters` -- and an unconverged frame cost 22x a converged one.
        live = ~self.unreachable(target)
        stalled = np.zeros(B, np.int8)
        for _ in range(iters):
            if not live.any():
                break
            cur, J = self.fk_jac(q)
            e = self._err(cur, target)
            # BOTH tolerances, matching the `ok` that is returned: the old loop
            # broke on position alone, so a pose that had arrived in position but
            # not in orientation stopped being worked on and came back not-ok.
            # `stop_frac` is well inside the tolerance on purpose -- at 0.5 the
            # solver stops the moment it is barely inside and the p95 residual
            # went 0.07-1.1 mm -> 2.4 mm across the six arms (out/ab_ik.log);
            # at 0.1 it keeps polishing to the old residual and still stops long
            # before the iteration cap.
            live &= ~((np.linalg.norm(e[:, :3], axis=1) < pos_tol * stop_frac)
                      & (np.linalg.norm(e[:, 3:], axis=1) < rot_tol * stop_frac))
            if not live.any():
                break
            # Damping is annealed on the error norm: heavy damping keeps the step
            # stable far from the target and near singularities, light damping
            # lets it converge tightly once close.  A fixed lambda stalls UR5,
            # whose restricted shoulder-lift range puts many targets near a
            # singular configuration.
            en = np.linalg.norm(e, axis=1)
            lam_b = np.clip(lam * (1.0 + 20.0 * en), lam, 1.0)[:, None, None]
            A = J @ J.transpose(0, 2, 1) + (lam_b ** 2) * eye6
            Jp = np.einsum("bji,bjk->bik", J, np.linalg.inv(A))  # damped pseudo-inverse (B,n,6)
            dq = np.einsum("bik,bk->bi", Jp, e)
            if null_target is not None:
                # EXACT projector from the (rank-revealing) pseudo-inverse, not
                # from the damped one: I - Jp J with the damped Jp is not a
                # projector, and its leakage fed the prior straight into the
                # task -- measured on ARX-X5, gain 0.2 took convergence from
                # 95% to 0%.  With pinv, a full-rank 6-DoF J gives P = 0 exactly
                # and the prior only acts along directions rcond has dropped
                # (near singularities) or in a redundant arm's true null space.
                Jpi = np.linalg.pinv(J, rcond=1e-3)
                P = np.eye(self.n)[None] - Jpi @ J
                dq = dq + null_gain * np.einsum("bij,bj->bi", P, np.asarray(null_target)[None] - q)
            step = np.linalg.norm(dq, axis=1, keepdims=True)
            dq = np.where(step > 0.5, dq * (0.5 / np.maximum(step, 1e-12)), dq)
            q_new = np.clip(q + np.where(live[:, None], dq, 0.0), lo, hi)
            # measured on the ACTUAL joint change, not on dq: an element pressed
            # against a joint limit has a large dq and moves nowhere, and that is
            # exactly the pose an unreachable target drives the arm into
            moved = np.linalg.norm(q_new - q, axis=1)
            stalled = np.where(moved < 1e-4, stalled + 1, 0)
            live &= stalled < 5
            q = q_new
        cur = self.fk(q)
        e = self._err(cur, target)
        pe = np.linalg.norm(e[:, :3], axis=1)
        re = np.linalg.norm(e[:, 3:], axis=1)
        return q, (pe < pos_tol) & (re < rot_tol), pe, re

    def ik_multistart(self, target, restarts=8, seed=0, init=None, **kw):
        """Best-of-N random restarts; IK on a redundant arm is multi-modal.

        `seed` is the RNG seed for the restarts.  `init` (B,n) is a WARM START
        for restart 0 -- S5 wants the previous keyframe's solution there.  It
        used to pass that solution as `seed`, where it was silently taken as an
        integer-ish RNG seed, so the "warm start" never happened and the second
        keyframe onward simply ran with half the restarts."""
        rng = np.random.default_rng(seed)
        lo, hi = self.lim[:, 0], self.lim[:, 1]
        best_q = best_ok = None
        best_pe = None
        hopeless = self.unreachable(np.asarray(target, dtype=np.float64))
        for r in range(restarts):
            s = (init if r == 0 else rng.uniform(lo, hi, size=(len(target), self.n)))
            q, ok, pe, re = self.ik(target, seed=s, **kw)
            if best_q is None:
                best_q, best_ok, best_pe = q, ok, pe
            else:
                take = (ok & ~best_ok) | (ok & best_ok & (pe < best_pe))
                best_q = np.where(take[:, None], q, best_q)
                best_ok = best_ok | ok
                best_pe = np.where(take, pe, best_pe)
            # a restart cannot help an element whose target is outside the
            # workspace, so it does not keep the loop alive
            if (best_ok | hopeless).all():
                break
        return best_q, best_ok


def selftest(chain: Chain, n=256, seed=0):
    """FK -> IK round trip from a DIFFERENT seed, so it tests the solver."""
    rng = np.random.default_rng(seed)
    lo, hi = chain.lim[:, 0], chain.lim[:, 1]
    q_true = rng.uniform(lo, hi, size=(n, chain.n))
    T = chain.fk(q_true)
    q, ok = chain.ik_multistart(T, restarts=4, seed=seed + 1)
    got = chain.fk(q)
    pe = np.linalg.norm(got[:, :3, 3] - T[:, :3, 3], axis=1)
    # the analytic Jacobian the solver runs on, against the numeric one it
    # replaced: a silent disagreement here would show up only as a slow drift in
    # convergence rate, which is exactly the kind of thing that goes unnoticed
    jac_err = float(np.abs(chain.jacobian(q_true[:32]) - chain.jacobian_numeric(q_true[:32])).max())
    assert jac_err < 1e-4, f"analytic vs numeric Jacobian disagree by {jac_err}"
    return dict(
        solved=float(ok.mean()),
        pos_err_median_mm=float(np.median(pe[ok]) * 1000) if ok.any() else float("nan"),
        pos_err_p95_mm=float(np.percentile(pe[ok], 95) * 1000) if ok.any() else float("nan"),
        jacobian_max_abs_diff=jac_err,
        n=n,
    )
