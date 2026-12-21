"""Model output -> primitive dicts -> joint commands.

The exact inverse of ``primitive_action.encode_window``, and the only new piece
the RoboTwin adapter needs: its contract is a deque of 14-dim ``qpos`` rows
(``step`` pops one and calls ``take_action(action, action_type="qpos")``), so
everything upstream of ``_fill_action_queue`` stays as it is.

    verb logits [B,N,2,V] ─┐
    slot v_pred [B,N,2,S,D]├─> denormalise ─> primitive dicts ─> PrimitiveExecutor
    anchors     [B,N,2,3] ─┘                                        └─> [T,14] queue

Only the first M elements are executed (predict-N-execute-M): the remaining
N-M were predicted for plan coherence, and executing them would mean going
open-loop across a whole multi-second motion.
"""

from __future__ import annotations

import numpy as np

from ..datasets.lerobot.primitive_action import (
    GRIP_KEEP_VERBS, SLOT_SCALAR, SLOT_WAYPOINT, VERBS, PrimitiveSpec, SlotNormalizer,
)
from .primitive_executor import ExecOutcome, PrimitiveExecutor


def decode_element(slots, slot_type, slot_mask, verb_id, anchor, spec: PrimitiveSpec,
                   arm: str, normalizer: SlotNormalizer | None = None, speed_id: int = 0):
    """One (element, arm) -> a primitive dict the executor understands.

    Returns None for HOLD / DONE, which is what the executor treats as EMPTY.

    A slot whose 6D rotation is degenerate (an unsupervised row leaking
    through, or raw padding before the repeat-the-endpoint rule) is DROPPED,
    not decoded: `rot6d_to_mat` Gram-Schmidts an all-zero r6 into a garbage
    frame and the executor would command it.  Mirrors the guard the RoboTwin
    deploy path added after 22/32 eval workers stalled on their first element
    executing idle-arm garbage (2026-09-13).
    """
    verb = VERBS[int(verb_id)] if int(verb_id) < len(VERBS) else "MOVE"
    if verb in ("HOLD", "DONE"):
        return None
    s = np.asarray(slots, dtype=np.float32)
    if normalizer is not None:
        s = normalizer.invert(s, np.asarray(slot_type))

    wps = []
    n_rejected = 0
    for k in range(spec.k_waypoints):
        if not slot_mask[k]:
            continue
        r6 = s[k, 3:9]
        c1, c2 = r6[0:3], r6[3:6]
        n1, n2 = float(np.linalg.norm(c1)), float(np.linalg.norm(c2))
        ortho = (abs(n1 - 1.0) < 0.2 and abs(n2 - 1.0) < 0.2
                 and abs(float(c1 @ c2)) / max(n1 * n2, 1e-6) < 0.2)
        if not ortho:
            n_rejected += 1
            continue
        wps.append({"dp": s[k, 0:3].tolist(), "r6": r6.tolist()})

    sc = spec.k_waypoints
    # No scalar slot (masked, or a caller passing the training mask): hold the
    # CURRENT command rather than inventing one -- [0, 0] read as "close fully"
    # on a high=closed robot, the one silent failure with no diagnostic.
    grip = ([float(s[sc, 0]), float(s[sc, 1])] if slot_mask[sc] else None)

    out = {"verb": verb, "arm": arm, "waypoints": wps, "gripper": grip,
           "speed_id": int(speed_id), "n_slots_rejected": n_rejected,
           "anchor_uv": [float(anchor[0]) * spec.frame_hw[1],
                         float(anchor[1]) * spec.frame_hw[0]],
           "anchor_h": float(anchor[2])}
    return out


def quat_angle_deg(qa, qb) -> float:
    """Angle between two quaternions in degrees, sign-insensitive."""
    c = min(1.0, abs(float(np.dot(np.asarray(qa, dtype=np.float64),
                                  np.asarray(qb, dtype=np.float64)))))
    return float(np.degrees(2.0 * np.arccos(c)))


def duplicate_runs(pts, quats, *, pos_tol_m=0.005, rot_tol_deg=3.0):
    """Group CONSECUTIVE near-identical keys -> list of index lists.

    The labels carry a DYNAMIC number of waypoints padded out to K by REPEATING
    THE ENDPOINT, so a K=24 prediction ends in a run of copies of the terminal
    pose -- and the model emits each copy with a few mm of its own noise. To a
    max-deviation simplifier run at a 3 mm tolerance that noise is real
    deviation, so it is faithfully KEPT as separate keys. The executor then
    solves IK at a dozen poses millimetres apart, which can land in different
    branches and comes out as joint-space jitter with the arm sitting still.

    Membership is tested against the group's FIRST member, never the previous
    one: chaining would let a steady 4 mm-per-key approach merge end to end and
    swallow the whole path. With 24 keys over a 20 cm motion the natural
    spacing is ~8 mm, comfortably outside the default tolerance.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) == 0:
        return []
    groups = [[0]]
    for i in range(1, len(pts)):
        a = groups[-1][0]
        near = (float(np.linalg.norm(pts[i] - pts[a])) <= pos_tol_m
                and quat_angle_deg(quats[i], quats[a]) <= rot_tol_deg)
        if near:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def simplify_key_indices(pts, quats, p0, q0, *, tol_m=0.003, deg_per_m=250.0,
                         tol_deg=3.0, k_max=24):
    """Greedy max-deviation simplification -- returns the INDICES to keep.

    This mirrors the RoboTwin DEPLOY dedup rule (`deploy_policy._simplify_keys`)
    exactly -- same scoring, same orientation interpolation, same terminal
    guarantee. It is NOT the labeler's `pick_waypoints` rule, which is ADDITIVE
    (`d_pos + rot_dev/deg_per_m` against a single budget, tolerance 4 mm on
    piper); this one is a normalized max (`d/tol_m` vs `r/tol_deg`), a
    dedup-grade tolerance that keeps ~3x fewer keys on a pure-rotation path.
    That is deliberate: on the sim, a looser labeler-grade prune LOST episodes
    (9 of 112 paired episodes, 2026-09-13) while this 3 mm / 3 deg version only
    removes what the executor would drop as duplicates anyway. Count
    reconstruction faithful to the labels would need the additive rule; that is
    not what either deploy path wants.

    The labels never carried a "how many waypoints are valid" field:
    `06_build_primitive_labels.pick_waypoints` fits a tolerance to the
    trajectory and the count falls out of the fit, so `slot_mask` is a
    by-product of that fit rather than a quantity the model could predict.
    Running this rule on what the model emits removes the unsupervised tail
    the executor should not drive through.

    Why it matters for a JOINT-space executor: the model emits all K slots, but
    only the ones the labeler would have kept are supervised. Handing the raw K
    to `PrimitiveExecutor` asks the arm to drive through the unsupervised
    padding; measured on the piper checkpoint, that cost 6452 non-converged IK
    solves against 0 for ground-truth primitives, and pruning cut it to 2072.

    `pts` [M, 3] and `quats` [M, 4] are the predicted targets in the same frame
    as `p0`/`q0`, the pose the plan starts from. Rotation error is traded against
    position error at `deg_per_m`, and the terminal key is ALWAYS kept.
    """
    pts = np.asarray(pts, dtype=np.float64)
    quats = [np.asarray(q, dtype=np.float64) for q in quats]
    P = np.concatenate([np.asarray(p0, dtype=np.float64).reshape(1, 3), pts], axis=0)
    Q = [np.asarray(q0, dtype=np.float64)] + quats

    def ang(qa, qb):
        c = min(1.0, abs(float(np.dot(qa, qb))))
        return float(np.degrees(2.0 * np.arccos(c)))

    def lerp_q(qa, qb, t):
        if float(np.dot(qa, qb)) < 0:
            qb = -qb
        q = (1.0 - t) * qa + t * qb
        nq = float(np.linalg.norm(q))
        return q / nq if nq > 1e-9 else qa

    n = len(P)
    if n <= 1:
        return []
    keep = [0, n - 1]
    while len(keep) < k_max + 1:
        worst_s, worst_i = -1.0, None
        for a, b in zip(keep[:-1], keep[1:]):
            if b <= a + 1:
                continue
            ab = P[b] - P[a]
            L2 = float(ab @ ab)
            for i in range(a + 1, b):
                seg = P[i] - P[a]
                if L2 < 1e-18:
                    t, d = (i - a) / float(b - a), float(np.linalg.norm(seg))
                else:
                    t = min(1.0, max(0.0, float(seg @ ab) / L2))
                    d = float(np.linalg.norm(seg - t * ab))
                r = ang(Q[i], lerp_q(Q[a], Q[b], t))
                score = max(d / tol_m, r / tol_deg)
                if score > worst_s:
                    worst_s, worst_i = score, i
        if worst_i is None or worst_s <= 1.0:
            break
        keep.append(worst_i)
        keep.sort()
    return [i - 1 for i in keep[1:]]


def merge_terminal_tail(pts, quats, *, tol_m=0.006, tol_deg=6.0):
    """Collapse the trailing cluster of near-identical keys into ONE key (their mean).

    Dynamic K is encoded by repeating a short primitive's terminal keypose
    into the unused waypoint slots (`_slots_for`). A Gaussian head emits the
    conditional MEAN, so the repeats come out near-identical and the 1 mm
    duplicate test plus `simplify_key_indices` drop them. A FLOW head samples
    every slot row from its own noise and does not reproduce the repeats
    bit-exactly: measured on 3722 clean50 v9 windows
    (lingbot-vla-v2 scripts/check_prim_dynamic_k.py), iid row scatter of
    1 mm / 1 deg already leaves ~7 spurious keys per element after the 3 mm /
    3 deg simplification, ~20 at 2 mm -- a zigzag around the terminal that
    TOPP spends seconds on.

    Walks back from the last key while the key stays within `tol_m` /
    `tol_deg` of the running mean of the run, and replaces the run with that
    mean. A real final segment shorter than the tolerance is merged too
    (5% of v9 last segments are under 2.4 mm), which moves the terminal by at
    most `tol_m` toward where the repeats put it.

    Returns (pts [M', 3], quats list) with M' <= M; the input order is kept.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    quats = [np.asarray(q, dtype=np.float64) for q in quats]
    n = len(pts)
    if n <= 1:
        return pts, quats

    def ang(qa, qb):
        c = min(1.0, abs(float(np.dot(qa, qb))))
        return float(np.degrees(2.0 * np.arccos(c)))

    ref_q = quats[-1]
    sp, sq, cnt = pts[-1].copy(), ref_q.copy(), 1
    i = n - 2
    while i >= 0:
        mp = sp / cnt
        mq = sq / max(float(np.linalg.norm(sq)), 1e-12)
        q = quats[i] if float(np.dot(quats[i], ref_q)) >= 0 else -quats[i]
        if np.linalg.norm(pts[i] - mp) > tol_m or ang(q, mq) > tol_deg:
            break
        sp, sq, cnt = sp + pts[i], sq + q, cnt + 1
        i -= 1
    if cnt == 1:
        return pts, quats
    mq = sq / max(float(np.linalg.norm(sq)), 1e-12)
    return (np.concatenate([pts[: i + 1], (sp / cnt)[None]], axis=0),
            quats[: i + 1] + [mq])


def decode_window(out: dict, spec: PrimitiveSpec, normalizer: SlotNormalizer | None = None,
                  batch_index: int = 0) -> list[tuple[dict | None, dict | None]]:
    """[B,N,2,...] tensors -> N (left, right) primitive pairs."""
    verb = np.asarray(out["verb_id"] if "verb_id" in out
                      else np.argmax(out["verb_logits"], axis=-1))[batch_index]
    slots = np.asarray(out["slots"] if "slots" in out else out["v_pred"])[batch_index]
    stype = np.asarray(out["slot_type"])[batch_index]
    smask = np.asarray(out["slot_mask"])[batch_index]
    anchor = np.asarray(out["anchor"])[batch_index]
    speed = np.asarray(out["speed_id"] if "speed_id" in out
                       else np.argmax(out["speed_logits"], axis=-1))[batch_index]

    pairs = []
    for n in range(spec.n_lookahead):
        pair = []
        for a, side in enumerate(("left", "right")):
            pair.append(decode_element(slots[n, a], stype[n, a], smask[n, a],
                                       verb[n, a], anchor[n, a], spec, side, normalizer,
                                       int(speed[n, a])))
        pairs.append((pair[0], pair[1]))
    return pairs


def decode_window_path(out: dict, spec: PrimitiveSpec, normalizer: SlotNormalizer | None = None,
                       batch_index: int = 0) -> list[list[dict]]:
    """`window` head: [B, 1, 2, K, 11] slots -> per arm, a list of keyposes
    `{"xyz", "r6", "g", "tau"}` sorted by tau, ready for
    `primitive_executor.interpolate_window`.

    Rows are dropped when their 6D rotation is not orthonormal (same guard as
    `decode_element`), and when they repeat the previous keypose within 1 mm /
    0.01 of tau -- the supervised terminal padding, which is a no-op for the
    interpolation either way and only costs an IK solve.
    """
    from .primitive_executor import rot6d_to_mat  # noqa: F401  (guard parity)
    slots = np.asarray(out["slots"] if "slots" in out else out["v_pred"])[batch_index]
    stype = np.asarray(out["slot_type"])[batch_index]
    smask = np.asarray(out["slot_mask"])[batch_index]
    s = np.asarray(slots, dtype=np.float32)
    if normalizer is not None:
        s = normalizer.invert(s, stype)
    arms: list[list[dict]] = []
    for a in range(2):
        rows = []
        for k in range(spec.k_waypoints):
            if not smask[0, a, k]:
                continue
            r = s[0, a, k]
            r6 = r[3:9]
            c1, c2 = r6[0:3], r6[3:6]
            n1, n2 = float(np.linalg.norm(c1)), float(np.linalg.norm(c2))
            if not (abs(n1 - 1.0) < 0.2 and abs(n2 - 1.0) < 0.2
                    and abs(float(c1 @ c2)) / max(n1 * n2, 1e-6) < 0.2):
                continue
            rows.append({"xyz": r[0:3].astype(np.float64), "r6": r6.astype(np.float64),
                         "g": float(np.clip(r[9], 0.0, 1.0)),
                         "tau": float(np.clip(r[10], 0.0, 1.0))})
        rows.sort(key=lambda w: w["tau"])
        kept = []
        for w in rows:
            if kept and (abs(w["tau"] - kept[-1]["tau"]) < 0.01
                         and float(np.linalg.norm(w["xyz"] - kept[-1]["xyz"])) < 1e-3):
                continue
            kept.append(w)
        arms.append(kept)
    return arms


def to_absolute_targets(prim, kin, q):
    """`spec.relative_targets` slots carry DISPLACEMENTS from the pose the model
    was shown; add FK(q) so `dp` is an absolute position again and everything
    downstream (`_simplify`, `to_executor_deltas`, the grip logic) sees the one
    convention it was written for.  The exact inverse of `to_executor_deltas`,
    anchored on the same FK, so for element 0 the round trip is the identity
    and for a chained element (`q = merged[-1]`) the anchor is the previous
    element's end -- which is the label's own origin for elements 1..N-1.
    r6 is absolute in both conventions and is not touched.
    """
    if not prim or not prim.get("waypoints"):
        return
    side = prim["arm"]
    cols = kin.arm_cols[side]
    p0 = kin.fk(np.asarray(q, dtype=np.float64)[cols], side)[0][0]
    for w in prim["waypoints"]:
        w["dp"] = (np.asarray(w["dp"], dtype=np.float64) + p0).tolist()


def to_executor_deltas(prim, kin, q):
    """v9 slots carry ABSOLUTE positions (arm base frame); the executor's
    `dp` is a delta anchored at FK(q).  Converting here keeps the executor's
    delta contract and makes every caller correct without knowing the
    convention -- the piper replay's first version hand-rolled this wrongly
    and measured 261 mm terminal error with 1482 IK failures.  The r6 half is
    NOT converted: orientation is absolute in both conventions (label file
    and slots alike).

    The anchor is `kin.fk(q)` -- the SAME FK the executor re-anchors with --
    so the conversion and the execution cannot disagree about where the plan
    starts.
    """
    if not prim or not prim.get("waypoints"):
        return
    side = prim["arm"]
    cols = kin.arm_cols[side]
    p0 = kin.fk(np.asarray(q, dtype=np.float64)[cols], side)[0][0]
    for w in prim["waypoints"]:
        w["dp"] = (np.asarray(w["dp"], dtype=np.float64) - p0).tolist()


class PrimitiveActionSource:
    """Fills the RoboTwin adapter's action queue from predicted primitives.

    Drop-in for ``_fill_action_queue``: the queue it produces is the same deque
    of 14-dim rows the harness already pops, so ``step`` and
    ``should_request_observation`` are untouched.
    """

    def __init__(self, executor: PrimitiveExecutor, spec: PrimitiveSpec | None = None,
                 normalizer: SlotNormalizer | None = None, execute_m: int = 1,
                 simplify_keys: bool = False, simplify_tol_m: float = 0.003,
                 simplify_tol_deg: float = 3.0, dedup_runs: bool = True,
                 dedup_pos_tol_m: float = 0.005,
                 dedup_rot_tol_deg: float = 3.0, grip_hold_tol: float = 0.0,
                 grip_continuity: bool = True):
        self.ex = executor
        self.spec = spec or PrimitiveSpec()
        self.spec.require_world_frame("PrimitiveActionSource")
        self.norm = normalizer
        self.execute_m = int(execute_m)
        #: Prune predicted waypoints with `simplify_key_indices` before
        #: executing. OFF by default so existing callers and tests are
        #: unchanged; the piper server turns it on.
        #:
        #: The labels never carried "how many waypoints are valid":
        #: `pick_waypoints` fits a tolerance and the COUNT falls out of the
        #: fit, so `slot_mask` is not something the model can predict and
        #: inference must declare all K slots valid. Only the keys the
        #: labeller kept were ever supervised, so the tail is unsupervised
        #: padding and executing it drives the arm through poses nothing
        #: taught it. Measured on the piper checkpoint: 6452 non-converged IK
        #: solves raw, 2072 pruned, 0 for ground-truth primitives.
        self.simplify_keys = bool(simplify_keys)
        self.simplify_tol_m = float(simplify_tol_m)
        self.simplify_tol_deg = float(simplify_tol_deg)
        self.dedup_runs = bool(dedup_runs)
        self.dedup_pos_tol_m = float(dedup_pos_tol_m)
        self.dedup_rot_tol_deg = float(dedup_rot_tol_deg)
        #: A FLAT gripper prediction (|g1 - g0| <= this, label units) on a verb
        #: whose jaws are not the task re-issues the LAST COMMANDED width
        #: instead of the predicted one.  0 disables it (the sim default).
        #:
        #: Why: the model's flat value is its estimate of the CURRENT width,
        #: and it reads that from proprio, which is the MEASURED width -- on
        #: a held object, the object's width.  A GRASP that closed past
        #: contact (`Kinematics.grasp_overshoot`) is therefore followed by a
        #: carry MOVE that faithfully commands the contact width, and the
        #: squeeze it just built is released on the very next element.  "No
        #: change" is what a flat ramp means; re-issuing the last command is
        #: what "no change" is on a stalled jaw.  A ramp that actually moves
        #: passes through untouched, so PLACE and any deliberate re-grip are
        #: unaffected.
        self.grip_hold_tol = float(grip_hold_tol)
        self.n_grip_held = 0
        #: Start every ramp from the LAST COMMANDED width instead of the
        #: predicted one, keeping only the predicted TARGET.  See
        #: `_grip_command` for the measurement that motivates it.
        self.grip_continuity = bool(grip_continuity)
        self.n_grip_rebased = 0
        self.n_keys_dropped = 0
        self.n_keys_seen = 0
        self.last_outcomes: list = []
        self.last_info: list = []
        self.last_verbs: list = []
        #: Last COMMANDED gripper value per arm (label units), not the achieved
        #: one.  A parallel-jaw gripper commanded to where its jaws already ARE
        #: sets the drive target there and releases the squeeze mid-carry -- the
        #: same trap the RoboTwin path recorded (2026-09-13).  The executor is
        #: stateless by design, so this memory lives here.
        self.last_grip: dict = {}

    def _grip_command(self, prim, q):
        """What the gripper columns of this primitive should command.

        Two cases must NOT fall back to the measured value: a HOLD/PRESS (the
        jaws are holding; re-commanding the achieved value releases them) and a
        `gripper=None` decode (no scalar slot came through).  Both re-issue the
        last commanded value, which on hardware keeps the drive target where it
        was.  Everything else passes the decoded ramp through untouched.
        """
        side = prim["arm"]
        gcol = self.ex.kin.grip_col[side]
        last = self.last_grip.get(side)
        if prim["gripper"] is None:
            prim["gripper"] = [last if last is not None else float(q[gcol])] * 2
        elif prim["verb"] in GRIP_KEEP_VERBS and last is not None:
            prim["gripper"] = [last, last]
        elif (self.grip_hold_tol > 0 and last is not None
                and prim["verb"] not in ("GRASP", "PLACE")
                and abs(float(prim["gripper"][1]) - float(prim["gripper"][0]))
                <= self.grip_hold_tol):
            # Flat ramp = "keep holding"; see `grip_hold_tol`.
            prim["gripper"] = [last, last]
            self.n_grip_held += 1
        elif self.grip_continuity and last is not None:
            # CONTINUITY.  `g0` is the demonstrator's width at the start of
            # THEIR element -- a mid-ramp value on a smooth commanded channel,
            # with no reason to equal where THIS robot's jaws are now.  The
            # executor holds g0 through the whole path and only ramps to g1
            # after it, so a g0 that disagrees with the last command is a
            # visible jaw JUMP at every chunk boundary.
            #
            # Measured on the rig 2026-09-20 (serve 4516/4517): with the jaws
            # at 50.2 mm a MOVE predicted 48.2 -> 58.8 (close, then open) and
            # the GRASP that followed predicted 47.8 (close again) before its
            # path even ran -- the "extra close/open before every grasp".  The
            # 47.8 mm is also NARROWER than the 64 mm mouse being approached,
            # so the jaws close onto the object on the way in.
            #
            # The TARGET is what the model actually has to say about the jaws;
            # the start is an artefact of where the label was cut.
            if abs(float(prim["gripper"][0]) - float(last)) > 1e-9:
                self.n_grip_rebased += 1
            prim["gripper"] = [float(last), float(prim["gripper"][1])]

    def _simplify(self, prim, q):
        """Drop the waypoints the labeller's own rule would not have kept.

        MUST run BEFORE `to_executor_deltas`: `w["dp"]` is an ABSOLUTE position
        in the arm base frame until that call rebases it onto FK(q), and the
        simplifier scores positions against `p0` in one frame. Running it after
        would compare deltas with an absolute origin and prune by distance from
        the wrong point -- silently, since the result is still a shorter and
        perfectly plausible key list.
        """
        from .primitive_executor import mat_to_quat, rot6d_to_mat

        wps = prim.get("waypoints") or []
        self.n_keys_seen += len(wps)
        if len(wps) <= 1:
            return
        side = prim["arm"]
        cols = self.ex.kin.arm_cols[side]
        p_all, R_all = self.ex.kin.fk(np.asarray(q, dtype=np.float64)[cols], side)
        n_in = len(wps)
        quats = [mat_to_quat(rot6d_to_mat(np.asarray(w["r6"], dtype=np.float64)))
                 for w in wps]

        # COLLAPSE RUNS OF COPIES FIRST, then fit. The endpoint padding is a
        # run of noisy copies of one pose, and the fit below cannot tell that
        # noise from signal -- it is deviation either way.
        if self.dedup_runs:
            pts = np.asarray([w["dp"] for w in wps], dtype=np.float64)
            groups = duplicate_runs(pts, quats, pos_tol_m=self.dedup_pos_tol_m,
                                    rot_tol_deg=self.dedup_rot_tol_deg)
            if len(groups) < len(wps):
                merged = []
                for g in groups:
                    if len(g) == 1:
                        merged.append(wps[g[0]])
                        continue
                    # MEDIAN of the run, not its last member. Every copy is an
                    # independent sample of the same intended pose, so the
                    # median is a strictly better estimate than whichever one
                    # happened to come last -- and for the trailing run that
                    # estimate IS the terminal pose, the one the motion has to
                    # land on. Orientation is taken from the member nearest
                    # that median rather than averaged, so dp and r6 stay a
                    # pose the model actually predicted.
                    P = pts[g]
                    med = np.median(P, axis=0)
                    best = g[int(np.argmin(np.linalg.norm(P - med, axis=1)))]
                    w = dict(wps[best])
                    w["dp"] = med.tolist()
                    merged.append(w)
                wps = merged
                quats = [mat_to_quat(rot6d_to_mat(np.asarray(w["r6"], np.float64)))
                         for w in wps]

        if len(wps) > 1:
            idx = simplify_key_indices([w["dp"] for w in wps], quats,
                                       p_all[0], mat_to_quat(R_all[0]),
                                       tol_m=self.simplify_tol_m,
                                       tol_deg=self.simplify_tol_deg)
            if idx:                      # never hand the executor an empty plan
                wps = [wps[i] for i in idx]
        prim["waypoints"] = wps
        self.n_keys_dropped += n_in - len(wps)

    def rows(self, model_out: dict, q_at_observation, batch_index: int = 0) -> np.ndarray:
        """-> [T, 14] joint commands for the next M elements.

        The pose passed here must be the one the MODEL SAW, not the arm's pose
        when the plan comes back.  Inference takes L seconds and the arm keeps
        moving; applying a displacement measured from the observation to the
        pose L later overshoots by exactly the distance travelled -- the same
        error as measuring a training label from the primitive's start instead
        of the query frame, which was 21 cm.  Anchoring at the observation makes
        the plan a fixed WORLD-FRAME path; joining it from wherever the arm has
        got to is the executor's job, not the plan's.
        """
        pairs = decode_window(model_out, self.spec, self.norm, batch_index)
        q = np.asarray(q_at_observation, dtype=np.float64).reshape(-1)
        chunks, self.last_outcomes, self.last_info = [], [], []
        # The VERBS of element 0, kept because the outcome cannot carry them.
        # `execute` returns EMPTY for HOLD *and* for DONE -- "the arm issues no
        # motion" is true of both -- so an outcome-only `done()` reads a
        # legitimate both-arms-HOLD as task completion. That is not a corner
        # case on a rig with a parked arm: piper's left arm is always HOLD, so
        # every element is (HOLD, X) and any right-arm HOLD ends the episode.
        # It is also exactly the v8 failure mode -- the post-GRASP HOLD/HOLD
        # fixed point -- which would then be reported as success.
        self.last_verbs = self._element_verbs(model_out, batch_index)
        relative = bool(getattr(self.spec, "relative_targets", False))
        for left, right in pairs[: self.execute_m]:
            for prim in (left, right):
                if prim is not None:
                    # A relative checkpoint's dp is a displacement from the
                    # observed pose; rebase to absolute FIRST so `_simplify`
                    # scores real positions (see its docstring).
                    if relative:
                        to_absolute_targets(prim, self.ex.kin, q)
                    if self.simplify_keys:
                        self._simplify(prim, q)
                    to_executor_deltas(prim, self.ex.kin, q)
                    self._grip_command(prim, q)
            merged, outs, infos = self.ex.execute_pair(left, right, q)
            self.last_outcomes.extend(outs)
            self.last_info.extend(infos)
            if merged.shape[0] == 0:
                continue
            for side in ("left", "right"):
                self.last_grip[side] = float(merged[-1, self.ex.kin.grip_col[side]])
            chunks.append(merged)
            q = merged[-1]
        if not chunks:
            # Every element was HOLD/DONE. Returning nothing is right -- the
            # harness logs "no action generated" and asks again next step --
            # but it must not be confused with a failure, so it is reported.
            return np.zeros((0, q.shape[0]))
        return np.concatenate(chunks, axis=0)

    @staticmethod
    def _element_verbs(model_out: dict, batch_index: int = 0) -> list:
        """Verb NAMES of element 0, per arm. Same source `decode_window` uses."""
        v = model_out.get("verb_id")
        if v is None:
            v = np.argmax(np.asarray(model_out["verb_logits"]), axis=-1)
        v = np.asarray(v)[batch_index][0]
        return [VERBS[int(i)] if int(i) < len(VERBS) else str(int(i)) for i in v]

    def done(self) -> bool:
        """True when the policy said DONE on every arm of the first element.

        Reads the VERBS, not the outcomes: HOLD and DONE both execute to
        EMPTY, so an outcome-based test cannot tell "waiting" from "finished".
        A caller driving real hardware should additionally require the
        prediction to REPEAT (see `control.deploy.DeployRunner`): a single
        premature DONE stops the arm mid-task, and RoboTwin's eval measured
        2-3% of episodes ending that way.
        """
        return bool(self.last_verbs) and all(v == "DONE" for v in self.last_verbs[:2])


def join_at_closest(new_rows: np.ndarray, q_now, arm_cols=None) -> int:
    """Index on a freshly planned path to resume from, given where the arm IS.

    A plan is anchored at the observation, so by the time it lands the arm has
    already travelled part of it.  Restarting from index 0 would command the
    arm backwards; the join point is simply the nearest row.  Joint space is
    the right space to measure in here -- that is what actually gets commanded,
    and it avoids an FK call per row on the hot path.

    PASS `arm_cols` WHENEVER THE ROWS ARE IN ROBOT UNITS.  There the gripper
    columns are millimetres on a 0-105 scale while the joints are radians on
    +-2.6, so a full-width norm is ~entirely the gripper: through any
    GRASP/PLACE ramp it returns the row whose JAWS match and ignores where the
    arm is.  Measured on the 4.180 piper client, that chose join points 0.5+
    rad away from an otherwise correct plan, and it is invisible from the
    server -- its own JOIN_FAR test is on row 0, which really is close.
    Label-unit rows (gripper already divided by `grip_scale`) are comparable
    either way, which is why this defaulted to the full width and the fault
    only ever showed on hardware.
    """
    if new_rows.shape[0] == 0:
        return 0
    q = np.asarray(q_now, dtype=np.float64).reshape(1, -1)
    if arm_cols is not None:
        cols = np.asarray(arm_cols)
        d = np.linalg.norm(new_rows[:, cols] - q[:, cols], axis=1)
    else:
        d = np.linalg.norm(new_rows - q, axis=1)
    return int(np.argmin(d))


class PipelinedQueue:
    """Action queue that is REFILLED before it drains.

    Waiting for the queue to empty before observing leaves a hole exactly as
    long as inference: the arm stops, the next plan starts it again, and the
    motion stutters once per primitive.  Instead a refill is requested while
    `lead_steps` of motion remain -- enough to cover the inference latency --
    and the new plan REPLACES the tail.

    `lead_steps` should be ceil(latency / control period), measured, not
    guessed: too small and the hole comes back, too large and the policy is
    acting on staler observations than it needs to.
    """

    def __init__(self, lead_steps: int = 8):
        self.lead_steps = int(lead_steps)
        self.rows: np.ndarray = np.zeros((0, 0))
        self.i = 0
        self.n_replaced = 0
        self.n_rejected = 0
        self.n_starved = 0

    def __len__(self):
        return max(0, self.rows.shape[0] - self.i)

    def should_request_observation(self) -> bool:
        return len(self) <= self.lead_steps

    def pop(self):
        if len(self) == 0:
            self.n_starved += 1
            return None
        row = self.rows[self.i]
        self.i += 1
        return row

    def replace(self, new_rows: np.ndarray, q_now):
        """Splice a new plan in, resuming from the row nearest the current pose.

        A new plan whose join point leaves LESS motion than the queue already
        holds is not adopted.  That happens when the policy re-plans the
        primitive it is already most of the way through: the new path is the
        same path, the arm is near its end, and swapping to it would trade a
        healthy queue for an almost empty one and stall the arm -- the exact
        hole this class exists to avoid.  The next request, one primitive later,
        gets a fresh path and adopts it normally.
        """
        if new_rows.shape[0] == 0:
            return
        j = join_at_closest(new_rows, q_now)
        if new_rows.shape[0] - j < len(self):
            self.n_rejected += 1
            return
        self.rows = new_rows
        self.i = j
        self.n_replaced += 1
