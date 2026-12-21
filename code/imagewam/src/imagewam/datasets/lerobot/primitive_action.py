"""Primitive action space: label records -> model tensors.

The dataset side of the "verb + anchored parameters" action space.  Everything
here is pure numpy/torch and has no dependency on the simulator, the backbone
or a GPU, so it can be built and tested while the cluster is busy.

WHAT COMES IN
-------------
One JSONL record per episode, written by
``scripts/action_space/06_build_primitive_labels.py``::

    {"episode_index": 0, "n_frames": 139, "primitives": [
        {"verb": "MOVE", "arm": "left", "t0": 0, "t1": 54,
         "anchor_uv": [375.2, 371.4], "anchor_h": 0.776,
         "start_xyz": [...], "start_r6": [...],
         "waypoints": [{"dp": [dx,dy,dz], "r6": [...], "t": 12}, ...],
         "gripper": [0.77, 0.25], "speed": 0.013, ...}, ...]}

WHAT GOES OUT
-------------
A fixed-shape window of ``N`` sequence elements, each a ``(left, right)`` PAIR
(17.6% of RoboTwin steps and 15/33 RoboDojo tasks drive both arms at once, so a
single-arm sequence either cannot express simultaneity or pays twice the step
budget for it)::

    verb_id   int64  [N, 2]              -> VLM side, cross-entropy
    anchor    f32    [N, 2, 3]           -> VLM side; (u/W, v/H, height)
    anchor_ok bool   [N, 2]              -> anchor is inside the head camera
    slots     f32    [N, 2, S_max, D]    -> AE side, flow matching
    slot_type int64  [N, 2, S_max]       -> SLOT_* per row, PAD where unused
    slot_mask bool   [N, 2, S_max]       -> MULTIPLICATIVE zero mask, never a branch
    elem_mask bool   [N, 2]              -> this arm acts in this element

SHAPES ARE CONSTANT.  A data-dependent branch that skips a loss term removes
parameters from one rank's graph and deadlocks NCCL -- a field missing on 27% of
rows once made different ranks issue 5 and 4 gathers.  Every mask here is meant
to be multiplied in, never branched on.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ── vocabulary ────────────────────────────────────────────────────────────────
# id space is deliberately 32 wide: a new verb must not change any tensor shape.
VERBS_V9 = [
    "MOVE", "GRIPPER", "HOME", "HOLD", "DONE",      # core
    "GRASP", "PLACE",                               # sugar over the core
    "MOVE_COUPLED", "BASE_MOVE", "TORSO", "LOOK_AT",  # reserved for real hardware
    "PRESS",                                        # v9: excursion that returns (click, shake, switch)
]
# v10 (docs/action_space_v10_spec_20261008_zh.md section 2): renumbered and
# contiguous -- control, open-space arm, contact arm, body. GRIPPER is renamed
# EFFECTOR (end effector only, arm still) and MOVE_COUPLED is gone (section 9).
VERBS_V10 = [
    "HOLD", "HOME", "DONE",                         # control (HOLD is the pad verb)
    "MOVE", "GRASP", "PLACE", "EFFECTOR",           # arm, open space + end effector
    "PRESS", "SLIDE", "INSERT", "ROTATE",           # arm, contact / structured
    "BASE_MOVE", "TORSO", "LOOK_AT",                # body
]
VERB_VOCABS = {"v9": VERBS_V9, "v10": VERBS_V10}
# The vocabulary is PROCESS-WIDE and chosen before anything imports it: BOP
# (= len(VERBS)), verb-embedding init, encode_window and every decoder read
# these names at import time, so a per-call switch would leave half of them on
# the other table. Default v9 = every existing checkpoint and label set.
# PrimitiveSpec.verb_vocab records it in the checkpoint and refuses a mismatch.
VERB_VOCAB = os.environ.get("IW_VERB_VOCAB", "v9").strip() or "v9"
if VERB_VOCAB not in VERB_VOCABS:
    raise ValueError("IW_VERB_VOCAB=%r; known: %s" % (VERB_VOCAB, sorted(VERB_VOCABS)))
VERBS = list(VERB_VOCABS[VERB_VOCAB])
VERB_ID = {v: i for i, v in enumerate(VERBS)}
VERB_ID_SPACE = 32
PAD_VERB = VERB_ID["HOLD"]
#: Verbs whose gripper KEEPS the last commanded value (the jaws hold whatever
#: they hold while the arm moves). v9 has HOLD/PRESS; the v10 contact verbs
#: carry a grasped object (SLIDE a drawer, INSERT a mug, ROTATE a lid) or a
#: closed fist (PRESS), so they keep too. Names absent from the active
#: vocabulary never occur, so v9 behaviour is unchanged.
GRIP_KEEP_VERBS = ("HOLD", "PRESS", "SLIDE", "INSERT", "ROTATE")
_WARNED_UNKNOWN: set = set()


def verb_id_of(name: str) -> int:
    """Label verb name -> id in the active vocabulary.

    v9 keeps its old `VERB_ID.get(name, MOVE)` (byte-identical default) but
    says so once: that fallback silently trains a v10 label set's
    SLIDE/INSERT/ROTATE as MOVE. v10 fails instead. The one tolerated alias is
    the GRIPPER<->EFFECTOR rename.
    """
    v = VERB_ID.get(name)
    if v is None and name in ("GRIPPER", "EFFECTOR"):
        v = VERB_ID.get("EFFECTOR" if name == "GRIPPER" else "GRIPPER")
    if v is None and VERB_VOCAB == "v9":
        if name not in _WARNED_UNKNOWN:
            _WARNED_UNKNOWN.add(name)
            print("[primitive_action] WARNING: verb %r is not in the v9 vocabulary and "
                  "encodes as MOVE (legacy). v10 labels need IW_VERB_VOCAB=v10." % (name,),
                  flush=True)
        return VERB_ID["MOVE"]
    if v is None:
        raise KeyError("verb %r is not in the active vocabulary %s (%s); set "
                       "IW_VERB_VOCAB to the vocabulary the labels were built with"
                       % (name, VERB_VOCAB, VERBS))
    return v

SLOT_PAD, SLOT_WAYPOINT, SLOT_SCALAR = 0, 1, 2
#: One step of a dense JOINT-SPACE action chunk -- the pi-0.5-style baseline
#: representation, used only by the `chunk_verb` / `chunk_fixed` ablations
#: (see PrimitiveSpec.action_head and datasets/lerobot/action_chunk.py).
#: A new id rather than a reused one: SLOT_TYPE_SPACE has five free, the
#: normaliser keys its statistics on this integer, and a chunk row is metres
#: of nothing -- it is radians and a gripper fraction, which must not be
#: pooled with a waypoint row's statistics.
SLOT_CHUNK = 3
#: v10 spec section 10.4: a WAIST row of the waist track, chest pose relative to the chassis,
#: absolute, in dims 0:WAIST_DIM (G2: control/g2_waist.py), the rest zero. K rows per element,
#: PHASE-SYNCED to the lead arm's waypoints (row k = the chest pose when that arm is at its
#: waypoint k; see _waist_rows). Its own normaliser statistics, like every slot type.
SLOT_WAIST = 6
#: An element's waist verb is TORSO when its synced rows move more than this (rad / m), else HOLD.
WAIST_MOVE_RAD, WAIST_MOVE_M = 0.03, 0.01
SLOT_TYPE_SPACE = 8

#: Parallel tracks (v10 spec section 10.1). 2 = the two arms (every robot before G2, every existing
#: checkpoint); 3 adds the waist track. The track axis is the `2` of [N, 2, S, D] everywhere.
TRACKS = {2: ("left", "right"), 3: ("left", "right", "waist")}
#: Legal verbs per track type (spec section 10.1b); DONE is global. Applied as a logit mask by the
#: policy only when n_tracks > 2, so 2-track runs are untouched.
BODY_VERBS = ("BASE_MOVE", "TORSO", "LOOK_AT")
WAIST_VERBS = ("HOLD", "TORSO", "HOME", "DONE")


def track_verb_mask(n_tracks: int) -> np.ndarray:
    """[n_tracks, VERB_ID_SPACE] bool, True = legal on that track."""
    m = np.zeros((int(n_tracks), VERB_ID_SPACE), dtype=bool)
    for a, side in enumerate(TRACKS[int(n_tracks)]):
        for v, i in VERB_ID.items():
            m[a, i] = (v in WAIST_VERBS) if side == "waist" else (v not in BODY_VERBS)
    return m

# waypoint row: dp(3) + 6D rotation(6);  scalar row: the per-verb scalars,
# zero-padded to the same width so the tensor is rectangular.
SLOT_DIM = 9
#: A `window` row (see datasets/lerobot/window_action.py): the waypoint row's
#: nine dims plus the gripper AT that keypose and its time inside the window.
WINDOW_SLOT_DIM = 11
SCALAR_NAMES = ("gripper_open", "gripper_close")
"""`speed` and `duration` are both gone from the continuous row.

`duration` was the demonstrator's pace (MOVE spans p10 22 to p90 205 frames),
the executor never read it, and un-normalised it once dominated the whole slot
loss.  `speed` moved to a DISCRETE class -- see SPEED_CLASSES.
"""

# Speed is a CLASS, not a regressed number.
#
# Regressing it would put the demonstrator's pace back into the target, which is
# the spurious multimodality this action space exists to remove: measured over
# 8k episodes, only 28.6% of MOVE's speed variance is BETWEEN tasks, so ~71% is
# demo-to-demo noise (within-task CV 0.48).  A four-way classifier has no
# capacity to chase that; a regressor does.
#
# It also moves the number out of the model entirely.  The class -> m/s table is
# a DEPLOYMENT CONSTANT: a different workcell, a slower duty cycle or a tighter
# safety limit is a config change, not a retrain, and "halve every speed" becomes
# one knob.
#
# Boundaries in METRES PER SECOND, from the measured distribution:
#   32.0% / 11.8% / 33.1% / 23.2%.  The bottom class is essentially "the arm is
#   not moving" -- GRASP falls in it 100% of the time.
#
# m/s, not m/frame, on purpose: the label is per-frame and the two datasets do
# NOT share a frame rate (robotwin2.0 is 50 fps, RoboDojo is 25).  A first cut
# of this constant defaulted fps to 25 and was therefore off by exactly 2x on
# the dataset it was measured from -- the class proportions still looked right,
# because the shape of the distribution is the same either way.  Which is why
# the fps now has to COME FROM THE DATA (see PrimitiveLabelStore) instead of
# having a default at all.
# Re-fitted 2026-09-11 on 187k primitives.
#
# The class exists to ABSORB demonstrator-to-demonstrator pace differences while
# keeping the regime a task actually needs: teleop data will have operators whose
# personal speeds differ but whose successful speed band should not.  Measured
# against that job, the old cuts (0.12, 0.30) flipped 49.9% of primitives into a
# different class under a +-1 sd perturbation by their own (task, segment)
# episode-to-episode spread -- the boundary was MANUFACTURING the noise it
# exists to remove.  HOLD split 44/56 across the 0.12 cut on a mean of
# 0.129 +- 0.027, and 0.12 sat on the 25th percentile of the moving mass, the
# densest place a cut can go.  Equal-population tertiles are worse (48.7%) for
# the same reason.  ONE cut through the moving mass is what the data supports:
# 28.3%, and adding classes only pushes it back up.
#
# So class 0 is a CATEGORY, not the bottom bucket -- "no Cartesian motion",
# where GRASP lands 99.2% of the time because the arm is still and only the
# gripper moves.  No speed encoding can express "stay here for 0.16 s".
# Classes 1 and 2 carry the entire training distribution (32.6% / 35.8% after
# canonicalisation) and class 3 is deliberately EMPTY: headroom above anything
# in this data, so a faster embodiment or a dynamic task has a symbol already
# waiting instead of needing the table re-fitted and the model retrained.
SPEED_CLASSES = ("dwell", "careful", "fast", "reserved")
SPEED_BOUNDS_MPS = (0.01, 0.206, 0.55)
SPEED_ID_SPACE = 8
SPEED_VALUES_MPS = {0: 0.0, 1: 0.15, 2: 0.33, 3: 0.60}
"""class -> commanded speed. Ours to set; the model never sees these numbers."""


def speed_to_class(mps: float) -> int:
    v = float(mps)
    for i, b in enumerate(SPEED_BOUNDS_MPS):
        if v < b:
            return i
    return len(SPEED_BOUNDS_MPS)
"""`duration` used to be a fourth scalar and is gone.

It was the demonstrator's PACE -- MOVE spans p10 22 to p90 205 frames, a 10x
spread -- the executor never read it, and it is the dim whose un-normalised
z ~ 20-60 once dominated the entire slot loss.  Noisy, unused, and expensive.
"""

# `until` is carried but v1 only ever emits `pose`: the guard loop is not built
# (see the design doc), and the calibration showed the dataset has no tracking
# error at all -- `action[t]` is bit-identical to `state[t+1]`.
UNTIL = ["pose", "contact", "force", "torque", "time", "gripper_stall", "external"]
UNTIL_ID = {u: i for i, u in enumerate(UNTIL)}
UNTIL_ID_SPACE = 16


@dataclass
class PrimitiveSpec:
    """Everything about the encoding that a config may want to move."""

    # N: primitives predicted per VLM forward.
    #
    # Was 8, which bought nothing measurable: the executor ran the window's
    # FIRST element on 100% of replans, 59% of the positions were DONE padding,
    # and a window held 3.28 real elements on average. What it cost was 2N = 16
    # autoregressive decode steps, each a place to drift -- observed as a
    # MOVE/HOLD reappearing after a run of DONEs.
    #
    # 2 is "run one element, look again". The chunked alternative (execute_m 3)
    # scored 2/6 once and was briefly the only non-zero configuration, but that
    # was measured while the recent-frame buffer was feeding the model gaps of
    # seconds instead of the 80 ms it trained on -- i.e. while re-deciding was
    # crippled. With the buffer fixed an episode completes in 4 replans, so the
    # reason to hedge with a longer window is gone. Decoding is 2N steps, so
    # this is 4 instead of 16.
    n_lookahead: int = 2
    # H: COMPLETED elements shown as context, so the model can tell WHERE in the
    # plan it is instead of inferring phase from appearance alone.
    #
    # Measured on 27.5k episodes, as "given the last H element-verb pairs, is
    # the next element determined": H=1 leaves 24.6% of steps ambiguous, H=2
    # 9.2%, H=4 7.9%, H=6 7.5%. The knee is at 2, and the floor is not zero --
    # ~7.5% of decisions cannot be read off the history at any length, so the
    # hint cannot degenerate into a script that ignores the image.
    n_history: int = 2
    k_waypoints: int = 6          # K: 1cm-tolerance p90 (03_representation_error)
    n_scalar_slots: int = 1
    frame_hw: tuple = (480, 640)
    # Waypoint xyz convention. False (default, every run since the absolute
    # switch): element 0's slots are ABSOLUTE world positions and the idle
    # arm's "stay" is its current position. True: element 0's slots are
    # DISPLACEMENTS from the current TCP (`_remaining_waypoints_relative`),
    # the idle arm's stay is dp = 0, and elements 1..N-1 are measured from
    # their own start. Rotations stay absolute either way. Proprio is NOT
    # touched by this: the model is still told its absolute pose.
    # The checkpoint carries it (`spec` in the state dict) and the executor
    # reads it, so a relative model is never executed as absolute.
    relative_targets: bool = False
    # Frame of the waypoint xyz + 6D rotation AND of the proprio TCP pose
    # (docs/coordinate_frame_convention_20261008_zh.md section 8).
    # "world" (default, every run to date): RoboTwin's world frame.
    # "cam": the head camera's frame at the observation moment, see
    # control/camera_frame.py. The labels stay world on disk; the store
    # transforms them with `camera_frame` (a CameraFrame.to_json(), the camera
    # the data was recorded with), and the deploy adapter converts the decoded
    # slots back with the LIVE camera before the executor sees them.
    target_frame: str = "world"
    camera_frame: dict | None = None

    # ── action-representation ABLATIONS (see docs/primitive_action_chunk_ablation_*.md)
    #
    # "waypoint"    the shipped representation: K EE keyposes + a scalar row.
    # "chunk_verb"  discrete verb kept, but the continuous half becomes a DENSE
    #               joint-space action chunk bounded by the verb's own frame
    #               span -- isolates what the keypose abstraction buys.
    # "chunk_fixed" no discrete supervision at all, one fixed-length chunk from
    #               the query frame -- the pi-0.5-shaped floor.
    #
    # Nothing here changes the TENSOR RANK: a chunk tensor is still
    # [N, 2, S, D], with S the chunk horizon and D the per-arm action width, so
    # SlotIO / ActionTower / slot_flow_loss / SlotGaussian are reused verbatim
    # and an A/B measures the target and not two different networks. Only the
    # two numbers below move, and only when action_head is not "waypoint" --
    # the default path is byte-for-byte what it was.
    action_head: str = "waypoint"
    # Chunk steps. The horizon a `chunk_verb` run needs is NOT the segment
    # length: samples land mid-element, so the chunk covers `t1 - frame`.
    # Measured on task 23 (68_chunk_length_stats.py): p50 30, p90 76 frames, so
    # 16 fits only 30.7% of chunks and 64 fits 84.8%. 16 is the house
    # `action_horizon` and is the right number for `chunk_fixed`; a
    # `chunk_verb` run must raise it or it is not bounded by the verb at all,
    # it is just truncated.
    chunk_horizon: int = 16
    # Frames per chunk step. 1 = the data's own rate (robotwin2.0 is 50 fps).
    chunk_stride: int = 1
    # Per-arm action width: 6 joints + 1 gripper for aloha/piper. The two arms
    # stay on separate rows (the A axis), as they are for waypoints, so the
    # arm embedding keeps meaning the same thing.
    chunk_dim: int = 7
    # How much the tail-repeat padding is worth, IN REAL ROWS, per sample.
    # 1.0 = the whole padded tail counts as ONE real row. See PAD WEIGHTING in
    # datasets/lerobot/action_chunk.py for why this exists and what the other
    # values mean. Waypoint runs never read it.
    chunk_pad_weight: float = 1.0
    # "window"      the fourth cell of the ablation (2026-09-18): keyposes
    #               fitted to a FIXED horizon of `window_h` frames from the
    #               query frame, no verb, gripper and time carried per keypose.
    #               See datasets/lerobot/window_action.py. K stays the cap,
    #               `window_tol_m` / `window_deg_per_m` are the labeller's own
    #               fit budget (06_build_primitive_labels.py defaults).
    window_h: int = 50
    window_tol_m: float = 0.004
    window_deg_per_m: float = 250.0
    # Verb vocabulary the ids mean (see VERB_VOCABS). None = this process's
    # IW_VERB_VOCAB. A checkpoint stores the resolved name; a loader handing in
    # a spec dict WITHOUT the key must treat it as "v9" (everything before v10).
    verb_vocab: str | None = None
    # BODY joints carried next to the arm (AgiBot G2: the 5 waist joints; the
    # head camera rides on them, so they move the image AND the shoulders).
    # 0 = no body (every robot before G2, every existing checkpoint). With
    # body_dim B: every WAYPOINT row grows to 9 + B -- dims 9:9+B are the
    # absolute body joint targets at that keypose (label key "waist"), the
    # idle arm's "stay" rows carry the CURRENT body joints -- and the proprio
    # vector grows by the same B (the current body joints, appended to both
    # arm rows). Waypoint rows only: chunk / window heads refuse it.
    body_dim: int = 0
    # False = the body joints are an INPUT only (proprio), never a target: the waypoint rows stay
    # 9 wide and the executor solves the body itself (G2, user 10-22: chassis-frame EE targets,
    # waist from whole-body IK, frozen unless an arm cannot reach -- 85/86_g2_*.py).
    body_in_slots: bool = True
    # Parallel tracks (see TRACKS). 3 = left, right, WAIST: the waist is its own track with verbs
    # HOLD / TORSO / HOME and K SLOT_WAIST rows per element (`waist_dim` chest-pose dims) synced
    # to the lead arm's waypoints, instead of riding on both arms' rows (body_dim). Built from the
    # per-waypoint "waist" joints the v10 G2 labels already carry. Proprio grows a third row
    # (the current chest pose). Executor contract: waist row k is reached together with the lead
    # arm's waypoint k; an arm with no primitive HOLDS ITS JOINTS (rides with the torso).
    n_tracks: int = 2
    waist_dim: int = 0
    # PHASE SYNC (v10 spec section 9; user 10-22: "the waist must be synced with the arms"): every
    # waypoint / waist row gets one more column, its phase tau in [0, 1] on the ELEMENT's clock
    # (0 = element start, or the query frame for element 0; 1 = the latest waypoint of any track).
    # The executor runs all tracks on that one clock, so a chassis-frame arm waypoint meets the
    # waist pose it was recorded with. 83_g2_waist_track_replay.py: the non-lead arm in a turning
    # element 4.2% IK failures synced by index, 0.038% by time (recorded waist: 0.034%).
    # Required with n_tracks=3. Column = slot_dim - 1; scalar rows leave it 0.
    phase_sync: bool = False

    def __post_init__(self):
        if self.body_dim and (self.is_chunk or self.is_window):
            raise ValueError("body_dim is wired for the waypoint head only")
        if self.verb_vocab is None:
            self.verb_vocab = VERB_VOCAB
        if str(self.verb_vocab) != VERB_VOCAB:
            raise ValueError(
                "spec.verb_vocab=%r but this process runs IW_VERB_VOCAB=%r: verb ids "
                "would be read on the wrong table. Re-run with IW_VERB_VOCAB=%s."
                % (self.verb_vocab, VERB_VOCAB, self.verb_vocab))
        if int(self.n_tracks) not in TRACKS:
            raise ValueError("n_tracks must be one of %s" % sorted(TRACKS))
        if int(self.n_tracks) == 3:
            if self.body_dim:
                raise ValueError("n_tracks=3 carries the waist on its own track; body_dim must be 0")
            if self.is_chunk or self.is_window:
                raise ValueError("the waist track is wired for the waypoint head only")
            if self.verb_vocab != "v10" or "TORSO" not in VERB_ID:
                raise ValueError("the waist track needs the v10 vocabulary (TORSO); IW_VERB_VOCAB=v10")
            if not 0 < int(self.waist_dim) <= SLOT_DIM:
                raise ValueError("n_tracks=3 needs 0 < waist_dim <= %d" % SLOT_DIM)
            if not self.phase_sync:
                raise ValueError("n_tracks=3 needs phase_sync: the waist rows are only executable "
                                 "on the arms' clock (83_g2_waist_track_replay.py)")
        if self.phase_sync and (self.is_chunk or self.is_window or self.relative_targets):
            raise ValueError("phase_sync is wired for absolute waypoint rows only")

    @property
    def tracks(self) -> tuple:
        return TRACKS[int(self.n_tracks)]

    @property
    def is_cam_frame(self) -> bool:
        return str(self.target_frame) == "cam"

    def require_world_frame(self, where: str):
        """Raise for a camera-frame spec on a path that reads slots as world.

        A cam-frame checkpoint run through a world-frame executor does not fail
        on its own -- it aims every waypoint at a point a metre away.
        """
        if str(self.target_frame) != "world":
            raise NotImplementedError(
                "%s reads waypoint slots as WORLD poses but this spec has "
                "target_frame=%r; only experiments/robotwin/primitive_policy/"
                "deploy_policy.py converts camera-frame slots back" % (where, self.target_frame))

    @property
    def is_chunk(self) -> bool:
        return str(self.action_head) in ("chunk_verb", "chunk_fixed")

    @property
    def is_window(self) -> bool:
        return str(self.action_head) == "window"

    @property
    def s_max(self) -> int:
        if self.is_chunk:
            return int(self.chunk_horizon)
        if self.is_window:
            return int(self.k_waypoints)          # no scalar row: g rides per keypose
        return self.k_waypoints + self.n_scalar_slots

    @property
    def slot_dim(self) -> int:
        if self.is_chunk:
            return int(self.chunk_dim)
        if self.is_window:
            return WINDOW_SLOT_DIM
        return SLOT_DIM + self.slot_body_dim + int(bool(self.phase_sync))

    @property
    def slot_body_dim(self) -> int:
        """Body columns in a waypoint row (0 when the body is input-only)."""
        return int(self.body_dim) if self.body_in_slots else 0


# ── pairing ───────────────────────────────────────────────────────────────────
def pair_primitives(prims: list[dict]) -> list[dict]:
    """Group per-arm primitives into (left, right) sequence elements.

    The two arms are paired when their frame spans OVERLAP; an arm with nothing
    to do in an element gets None and is encoded as HOLD with an empty mask.
    Elements come out ordered by start frame.
    """
    left = sorted([p for p in prims if p["arm"] == "left"], key=lambda p: p["t0"])
    right = sorted([p for p in prims if p["arm"] == "right"], key=lambda p: p["t0"])
    i = j = 0
    out: list[dict] = []
    while i < len(left) or j < len(right):
        lp = left[i] if i < len(left) else None
        rp = right[j] if j < len(right) else None
        if lp is not None and rp is not None:
            overlap = min(lp["t1"], rp["t1"]) - max(lp["t0"], rp["t0"])
            if overlap > 0:
                out.append({"left": lp, "right": rp,
                            "t0": min(lp["t0"], rp["t0"]), "t1": max(lp["t1"], rp["t1"])})
                i += 1
                j += 1
                continue
            if lp["t0"] <= rp["t0"]:
                out.append({"left": lp, "right": None, "t0": lp["t0"], "t1": lp["t1"]})
                i += 1
            else:
                out.append({"left": None, "right": rp, "t0": rp["t0"], "t1": rp["t1"]})
                j += 1
        elif lp is not None:
            out.append({"left": lp, "right": None, "t0": lp["t0"], "t1": lp["t1"]})
            i += 1
        else:
            out.append({"left": None, "right": rp, "t0": rp["t0"], "t1": rp["t1"]})
            j += 1
    return out


def _chest(q):
    from ...control.g2_waist import chest_from_joints     # the only waist body so far (G2)
    return chest_from_joints(np.asarray(q, dtype=np.float64))


def _waist_rows(elem: dict, frame: int | None):
    """The waist track of one element, PHASE-SYNCED to its lead arm: (moving, rows, lead side).

    The arm waypoints are absolute in the chassis frame and were recorded while the waist moved
    along one particular path, so they are reachable only with the waist where it was at THAT
    waypoint (83_g2_waist_track_replay.py: one end-pose waist target per element made 2.9-8.3% of
    the arm waypoints unreachable). Row k is therefore the chest pose at the lead arm's waypoint
    k -- the per-waypoint "waist" joints the labels carry -- and the executor reaches the two
    together. Lead = the present arm whose waypoints span the larger waist change (ties: more
    waypoints, then left). `moving` (-> TORSO) is decided on the whole primitive, so it does not
    flip inside an element; `rows` are its waypoints still ahead of `frame`.
    """
    best = None
    for side in ("left", "right"):
        p = elem.get(side)
        if p is None or "start_waist" not in p:
            continue
        c = _chest([p["start_waist"]] + [w["waist"] for w in p.get("waypoints", [])])
        d = c.max(0) - c.min(0)
        key = (max(d[:3].max() / WAIST_MOVE_RAD, d[3:].max() / WAIST_MOVE_M),
               len(p.get("waypoints", [])), side == "left")
        if best is None or key > best[0]:
            best = (key, side, p)
    if best is None:
        return False, [], None, []
    (score, _, _), side, p = best
    wps = p.get("waypoints", [])
    if frame is not None:
        wps = [w for w in wps if int(w.get("t", -1)) > int(frame)]
    rows = _chest([w["waist"] for w in wps]) if wps else np.zeros((0, 5))
    return bool(score > 1.0), rows, side, [int(w["t"]) for w in wps]


def _element_clock(elem: dict, frame: int | None):
    """(t_start, t_end) of an element's phase clock: from the query frame (element 0) or the
    earliest arm start, to the latest waypoint of any arm in it."""
    ps = [elem.get(s) for s in ("left", "right") if elem.get(s) is not None]
    t0 = int(frame) if frame is not None else min(int(p["t0"]) for p in ps)
    t1 = max(max([int(w["t"]) for w in p.get("waypoints", [])] + [int(p["t0"])]) for p in ps)
    return t0, max(t1, t0 + 1)


def _phase(times, clock, K):
    """[K] phase column for rows at `times` (remaining waypoints, first K), tail = last value."""
    out = np.ones(K, dtype=np.float32)
    if len(times):
        t0, t1 = clock
        tau = np.clip((np.asarray(times[:K], dtype=np.float64) - t0) / float(t1 - t0), 0.0, 1.0)
        out[:len(tau)] = tau
        out[len(tau):] = tau[-1]
    return out


def window_start(elements: list[dict], frame: int) -> int:
    """Index of the element active at `frame`; len(elements) once past the end."""
    start = len(elements)
    for k, e in enumerate(elements):
        if e["t0"] > frame:
            start = k
            break
    # `start` is the first element beginning AFTER `frame`; step back onto the
    # one already running, unless `frame` sits in a gap between the two (then
    # the next one to start is the right answer, as before).
    if start > 0 and frame < elements[start - 1]["t1"]:
        start -= 1
    return start


def history_verbs(elements: list[dict], start: int, h: int, pad: int,
                  n_tracks: int = 2) -> np.ndarray:
    """[h, n_tracks] verb ids for the h elements COMPLETED before `start`, oldest first.

    The policy is otherwise stateless: it sees pixels, proprio and the task
    string, and has to infer from appearance alone which step of the plan it is
    on.  For two frames that look alike -- the arm holding the loaf, mid-carry --
    that is genuinely ambiguous, and the measured failure is the obvious one:
    the model re-predicts the element it has just finished, forever.  On two of
    four TRAINING-set episodes every replan on both arms returned MOVE, 25 times
    running, and because `dp` is relative to the CURRENT tcp the same
    displacement was re-applied each time and the arm walked below the table.

    What it needs is not a better image encoder but a phase: what did I already
    do.  `pad` fills the slots before the episode began -- the same id the verb
    stream uses for "nothing decoded yet".
    """
    out = np.full((h, int(n_tracks)), int(pad), dtype=np.int64)
    for j in range(h):
        k = start - h + j                 # oldest first, ending at start-1
        if 0 <= k < len(elements):
            e = elements[k]
            for a, side in enumerate(TRACKS[int(n_tracks)]):
                p = e.get(side)
                out[j, a] = (verb_id_of(p["verb"]) if p is not None
                             else VERB_ID["HOLD"])
    return out


def window_at(elements: list[dict], frame: int, n: int) -> list[dict | None]:
    """The N elements the policy should predict when queried at `frame`.

    The current element is the one containing `frame`, or the next one to start
    if `frame` falls in a gap.  Past the end the window is padded with None,
    which encodes as DONE.

    "Containing" is resolved against the element ORDER, not against `t1`.
    A paired element's t1 is the LATER of its two arms, so an element pairing a
    53-frame MOVE with a 103-frame HOLD spans 61..164 -- and `t0 <= f < t1`
    then keeps returning it for every frame up to 164, including the frames
    where that arm has moved on to its NEXT primitive.  Measured on task 23:
    27.9% of sampled frames got an element in which one arm had zero remaining
    waypoints, i.e. a verb with an all-pad slot row, and 1.5% had nothing to
    predict on either arm.  Elements are ordered and start-disjoint, so the
    active one is simply the last to have started.
    """
    start = window_start(elements, frame)
    win: list[dict | None] = []
    for k in range(start, start + n):
        win.append(elements[k] if k < len(elements) else None)
    return win


# ── encoding ──────────────────────────────────────────────────────────────────
def remaining_waypoints(p: dict, frame: int | None, ref_xyz=None):
    """The waypoints still AHEAD of `frame`, in ABSOLUTE world coordinates.

    `dp` is stored relative to the primitive's start; this returns
    ``start_xyz + dp``.  `ref_xyz` is accepted and ignored, kept only so callers
    that still pass it do not break.

    Absolute, not relative-to-the-current-TCP, and the reason is idempotence.
    A relative target is re-applied every time it is predicted: the policy sees
    a scene that looks like "reach for the loaf", emits the same 7 cm
    displacement, the executor adds it to wherever the arm now is, and the arm
    walks -- measured, below the table, with consecutive replans emitting
    |dp| [0.015 0.021 0.026 0.034 0.055 0.073] and [0.014 0.021 0.026 0.034
    0.054 0.073].  An absolute target repeated is a target already reached.

    That also repairs the executor's progress test.  `_first_unsatisfied` asks
    "is the arm already at this element's terminal waypoint"; under relative
    targets a repeat always looked like a fresh non-zero move, so the answer was
    always no and the window's first element ran 100% of the time. Under
    absolute targets a repeat reads as satisfied and the executor advances on
    its own, without the policy having to know which step it is on.
    """
    _ = ref_xyz
    wps = p.get("waypoints", [])
    if frame is not None:
        wps = [w for w in wps if int(w.get("t", -1)) > int(frame)]
    start = np.asarray(p.get("start_xyz", [0.0, 0.0, 0.0]), dtype=np.float64)
    return [{**w, "dp": (start + np.asarray(w["dp"], dtype=np.float64)).tolist()}
            for w in wps]


def _remaining_waypoints_relative(p: dict, frame: int | None, ref_xyz=None):
    """The previous, RELATIVE form. Used only when `spec.relative_targets`.

    A label's `dp` is measured from the primitive's START.  The dataset samples
    by FRAME, so a training sample usually lands in the MIDDLE of a primitive --
    and then the observation is mid-segment while the target is measured from
    the segment's beginning.  For a median MOVE (54 frames, ~0.26 m of path)
    that is a typical ~13 cm offset between what the model sees and what it is
    asked to output, against an executor whose own fidelity is 0.2 mm.  The loss
    cannot see it: both halves are self-consistent, just about different origins.

    Re-referencing is preferred to only sampling at primitive boundaries because
    it also covers the case inference actually produces: a primitive cut short
    by `t_max`, after which the policy must resume from wherever the arm is.

    Waypoints already behind `frame` are dropped -- asking the model to command
    a motion that has happened is not a target, it is a contradiction.
    """
    wps = p.get("waypoints", [])
    if frame is not None:
        wps = [w for w in wps if int(w.get("t", -1)) > int(frame)]
    if ref_xyz is None:
        return wps
    start = np.asarray(p.get("start_xyz", [0.0, 0.0, 0.0]), dtype=np.float64)
    ref = np.asarray(ref_xyz, dtype=np.float64)
    return [{**w, "dp": (start + np.asarray(w["dp"], dtype=np.float64) - ref).tolist()}
            for w in wps]


def _slots_for(p: dict | None, spec: PrimitiveSpec, frame=None, ref_xyz=None, ref_r6=None,
               ref_body=None):
    """(slots [S_max, D], slot_type [S_max], slot_mask [S_max]) for one arm.

    `ref_r6` (v9): the arm's CURRENT 6D rotation. With it, an ABSENT arm
    (`p is None`, the idle arm of a single-arm element) is supervised as
    "stay": every waypoint slot is dp = 0 at the current orientation, the
    same encoding a real one-waypoint HOLD gets. Without it the row stays
    masked out, which is what v8 did -- and at inference those 24
    unsupervised slots came out as dp~0 with arbitrary rotations that the
    executor had to reject (HOLD_R/HOLD_L were the top slot rejections in
    the v8 eval) and a gripper scalar it obeyed (both jaws closed on
    single-arm tasks). The scalar row is left unsupervised either way: the
    executor never re-commands a HOLD arm's gripper.
    """
    S, D = spec.s_max, spec.slot_dim
    slots = np.zeros((S, D), dtype=np.float32)
    stype = np.full((S,), SLOT_PAD, dtype=np.int64)
    smask = np.zeros((S,), dtype=bool)
    if p is None:
        # Waypoint dims 0:3 are ABSOLUTE world positions (remaining_waypoints
        # returns start_xyz + dp), so "stay" is the arm's CURRENT position,
        # not a zero displacement. The first version of this wrote zeros --
        # the world origin, ~1 m from either hand -- and the v9 job 3787
        # trained on it for five epochs before the held-out check caught it
        # (idle-arm target inverting to a constant 72.7 mm, 2026-09-14).
        if ref_r6 is not None and ref_xyz is not None:
            r6 = np.asarray(ref_r6, dtype=np.float32).reshape(6)
            # Under relative targets "stay" IS a zero displacement.
            xyz = (np.zeros(3, dtype=np.float32) if spec.relative_targets
                   else np.asarray(ref_xyz, dtype=np.float32).reshape(3))
            bd = spec.slot_body_dim
            if bd and ref_body is None:
                # Without the current body joints a "stay" row would teach
                # "waist at 0" -- leave the idle arm unsupervised instead.
                return slots, stype, smask
            for k in range(spec.k_waypoints):
                slots[k, 0:3] = xyz
                slots[k, 3:9] = r6
                if bd:
                    slots[k, SLOT_DIM:SLOT_DIM + bd] = np.asarray(ref_body, dtype=np.float32).reshape(bd)
                stype[k] = SLOT_WAYPOINT
                smask[k] = True
        return slots, stype, smask

    wps = ((_remaining_waypoints_relative if spec.relative_targets else remaining_waypoints)
           (p, frame, ref_xyz))[: spec.k_waypoints]
    bd = spec.slot_body_dim
    for k, w in enumerate(wps):
        slots[k, 0:3] = np.asarray(w["dp"], dtype=np.float32)
        slots[k, 3:9] = np.asarray(w["r6"], dtype=np.float32)
        if bd:
            if "waist" not in w:
                raise KeyError("spec.body_dim=%d but a waypoint of this %s carries no "
                               "'waist' target (labels built for a robot without a "
                               "body?)" % (bd, p.get("verb")))
            slots[k, SLOT_DIM:SLOT_DIM + bd] = np.asarray(w["waist"], dtype=np.float32).reshape(bd)
        stype[k] = SLOT_WAYPOINT
        smask[k] = True

    # Pad the unused waypoint slots by REPEATING the terminal keypose, and
    # supervise them.
    #
    # They used to be left at zero and masked out of the loss, which is fine
    # for training and fatal at inference: the policy has no channel for "this
    # primitive has one waypoint, not six", so it emits all K rows either way
    # and the executor consumes all K.  An unsupervised row decodes to dp=0 (a
    # target at the current TCP) with an all-zero 6D rotation, which
    # Gram-Schmidts into a garbage frame -- and 100% of GRASP labels have
    # exactly ONE waypoint, so every grasp was commanding five random
    # orientations in place.
    #
    # Repeating the endpoint makes the tail a no-op the executor drops as a
    # duplicate, and makes it LEARNABLE rather than undefined.
    if wps:
        last = len(wps) - 1
        for k in range(len(wps), spec.k_waypoints):
            slots[k] = slots[last]
            stype[k] = SLOT_WAYPOINT
            smask[k] = True

    g = p.get("gripper", [0.0, 0.0])
    sc = spec.k_waypoints
    slots[sc, 0] = float(g[0])
    slots[sc, 1] = float(g[1])
    # Duration is deliberately NOT a slot.
    #
    # It was tried and reverted: regressing the demonstrator's own pace bakes
    # that pace into the weights, and then deployment has no room to move.
    # Pacing stays a COARSE SYMBOL (`speed_id`) whose class -> physical table is
    # ours, so the same checkpoint can be run faster or slower, per task, by
    # editing a table the model never sees.  See SPEED_VALUES_MPS.
    stype[sc] = SLOT_SCALAR
    smask[sc] = True
    return slots, stype, smask


def _anchor_for(p: dict | None, spec: PrimitiveSpec):
    if p is None:
        return np.zeros((3,), dtype=np.float32), False
    h, w = spec.frame_hw
    uv = p.get("anchor_uv", [0.0, 0.0])
    a = np.array([uv[0] / w, uv[1] / h, p.get("anchor_h", 0.0)], dtype=np.float32)
    return a, bool(p.get("anchor_visible", False))


def encode_window(window: list[dict | None], spec: PrimitiveSpec,
                  frame: int | None = None, ref_xyz=None, ref_r6=None,
                  ref_body=None, ref_waist=None) -> dict[str, np.ndarray]:
    """`frame` / `ref_xyz` re-reference the FIRST element to the query moment.

    Only the first: elements 1..N-1 start where the previous one ended, and the
    executor chains them (`q = merged[-1]`), so their own `start_xyz` is already
    the right origin.  `ref_xyz` is [2, 3], per arm.
    """
    N, S, D = spec.n_lookahead, spec.s_max, spec.slot_dim
    A = int(spec.n_tracks)
    verb = np.full((N, A), PAD_VERB, dtype=np.int64)
    until = np.zeros((N, A), dtype=np.int64)          # v1: always `pose`
    speed = np.zeros((N, A), dtype=np.int64)          # SPEED_CLASSES index
    anchor = np.zeros((N, A, 3), dtype=np.float32)
    anchor_ok = np.zeros((N, A), dtype=bool)
    slots = np.zeros((N, A, S, D), dtype=np.float32)
    stype = np.full((N, A, S), SLOT_PAD, dtype=np.int64)
    smask = np.zeros((N, A, S), dtype=bool)
    # Per-slot loss weight, multiplied onto `slot_mask` inside the slot losses.
    # ONES on the waypoint path, always: `_slots_for`'s terminal-keypose padding
    # has the same shape of problem as the chunk tail, but re-weighting it would
    # break comparability with every result to date, so that is a separate
    # decision (docs/primitive_waypoint_loss_weighting_design_20260915.md) and
    # this stays a no-op there -- mask * 1.0 is bit-identical to mask.
    sweight = np.ones((N, A, S), dtype=np.float32)
    emask = np.zeros((N, A), dtype=bool)
    vmask = np.zeros((N, A), dtype=bool)
    first_done = N
    wd = int(spec.waist_dim)
    K = int(spec.k_waypoints)

    for n, elem in enumerate(window):
        if elem is None:
            verb[n, :] = VERB_ID["DONE"]
            first_done = min(first_done, n)
            continue
        moving = False
        fr_n = frame if n == 0 else None
        if "waist" in spec.tracks:
            moving, wrows, _lead, wtimes = _waist_rows(elem, fr_n)
        clock = _element_clock(elem, fr_n) if spec.phase_sync else None
        PH = spec.slot_dim - 1
        for a, side in enumerate(spec.tracks):
            vmask[n, a] = True          # HOLD is a DECISION, so it is supervised
            p = elem.get(side)
            if side == "waist":
                # K absolute SLOT_WAIST rows synced to the lead arm's remaining waypoints (see
                # _waist_rows), the tail padded by repeating the last, like the arm rows. Past the
                # lead arm's last waypoint (element 0 only) the row is the current chest pose.
                # TORSO when the element's waist moves, else HOLD; no anchor / speed here.
                verb[n, a] = VERB_ID["TORSO"] if moving else VERB_ID["HOLD"]
                if not len(wrows) and n == 0 and ref_waist is not None:
                    wrows = np.asarray(ref_waist, dtype=np.float64).reshape(1, wd)
                    wtimes = []
                for k in range(min(len(wrows), K)):
                    slots[n, a, k, :wd] = wrows[k]
                if len(wrows):
                    slots[n, a, len(wrows):K] = slots[n, a, min(len(wrows), K) - 1]
                    stype[n, a, :K] = SLOT_WAIST
                    smask[n, a, :K] = True
                    slots[n, a, :K, PH] = _phase(wtimes, clock, K)    # stay row: tau 1
                emask[n, a] = moving
                continue
            if p is None:
                verb[n, a] = VERB_ID["HOLD"]
                # v9: element 0's idle arm is supervised as "stay" at its
                # current orientation (see _slots_for); later elements have no
                # reference pose and stay masked.
                # Only slot_mask is set: the slot losses gate on it alone,
                # while elem_mask also gates anchor / speed, which an absent
                # arm has no target for.
                # Not while the waist turns: the executor holds an idle arm's JOINTS, so its TCP
                # rides with the torso and "stay at the current chassis-frame TCP" would be a
                # false target (83_g2_waist_track_replay: 4.6% unreachable, p50 0.2 rad of motion).
                if (n == 0 and ref_r6 is not None and ref_xyz is not None and not moving
                        and not spec.is_chunk and not spec.is_window):
                    slots[n, a], stype[n, a], smask[n, a] = _slots_for(
                        None, spec, None, np.asarray(ref_xyz)[a], np.asarray(ref_r6)[a],
                        ref_body)
                    if spec.phase_sync and smask[n, a].any():
                        slots[n, a, :K, PH] = 1.0
                continue
            verb[n, a] = verb_id_of(p["verb"])
            speed[n, a] = int(p.get("speed_id", 0))
            anchor[n, a], anchor_ok[n, a] = _anchor_for(p, spec)
            # The CONTINUOUS half is skipped entirely under a chunk action head:
            # the slot tensor is sized [.., H, 7] there, so writing a 9-wide
            # waypoint row into it does not merely waste work, it does not fit
            # (and the caller overwrites the whole tensor immediately after --
            # see PrimitiveLabelStore.get). Everything DISCRETE below is still
            # produced: chunk_verb trains on it, and chunk_fixed switches it off
            # with loss weights rather than by changing what a batch contains.
            # (`window` likewise: its rows are 11 wide and come from
            # window_action.window_slots_for_frame, written by the store.)
            if not spec.is_chunk and not spec.is_window:
                fr = frame if n == 0 else None
                rx = (None if ref_xyz is None or n != 0 else np.asarray(ref_xyz)[a])
                slots[n, a], stype[n, a], smask[n, a] = _slots_for(p, spec, fr, rx)
                if spec.phase_sync:
                    # the same waypoints _slots_for wrote (remaining after `fr`), on the element clock
                    ts = [int(w["t"]) for w in p.get("waypoints", [])
                          if fr is None or int(w.get("t", -1)) > int(fr)]
                    if ts:
                        slots[n, a, :K, PH] = _phase(ts, clock, K)
            emask[n, a] = True

    # Supervise the verb up to AND INCLUDING the first DONE, nothing after.
    #
    # Before this, `elem_mask` gated every loss and was set only on a REAL
    # primitive -- so DONE and HOLD went into the target tensor and never into
    # the loss. On this task DONE is 53% of all target slots and the model had
    # never once been trained to emit it: at evaluation it filled the tail with
    # plausible verbs and `done()` could never fire.
    #
    # Only the FIRST DONE is supervised. Positions after it are constant by
    # construction (100% DONE at window positions 5-7 here, measured), so
    # training on them spends capacity learning a constant and gives the
    # autoregressive decode more places to drift.
    if first_done < N:
        vmask[first_done, :] = True
        vmask[first_done + 1:, :] = False

    return {
        "verb_id": verb, "until_id": until, "speed_id": speed,
        "anchor": anchor, "anchor_ok": anchor_ok,
        "slots": slots, "slot_type": stype, "slot_mask": smask,
        "slot_weight": sweight,
        "elem_mask": emask, "verb_mask": vmask,
    }


# ── normalisation ─────────────────────────────────────────────────────────────
@dataclass
class SlotNormalizer:
    """Per-slot-type statistics.

    One shared action normaliser is wrong here: a waypoint row carries metres in
    dims 0:3 and a unit-norm 6D rotation in 3:9, and the scalar row carries a
    gripper fraction, a speed and a duration in frames.  Normalising them
    together puts the flow-matching noise at the wrong scale for most of them.
    Rotation dims are deliberately NOT rescaled -- they are already O(1) and
    whitening them would break the 6D parameterisation's orthogonality.  That
    exemption applies ONLY to waypoint rows: dims 3:9 mean something different
    on a scalar row, where dim 3 is a DURATION IN FRAMES.  Exempting it there
    too left duration unnormalised at z ~ 20-60, clipped to 10, contributing
    ~92 to a squared loss whose other dims contribute ~1 each -- the slot loss
    and its gradients were essentially just duration.  Found by the GPU smoke
    test: the slot term stalled around 20 while the verb term learned cleanly.
    """

    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)
    rotation_dims: tuple = (3, 9)
    clip: float = 10.0
    """Hard limit on |z|.

    Not cosmetic: the scalar row carries a duration in FRAMES, whose
    distribution is long-tailed, and an unfitted-for outlier lands at |z| ~ 77
    (measured).  Flow matching adds unit-scale noise, so a target three orders
    of magnitude outside it is pure gradient noise.  Clipping is preferred to a
    larger `eps` because it bounds the tail without flattening the body.
    """

    @staticmethod
    def fit(batches, spec: PrimitiveSpec, eps: float = 1e-3) -> "SlotNormalizer":
        """Fit per slot type over LIVE slots only.

        `batches` must be sampled over (episode, frame) pairs, not over episodes
        at frame 0: a frame-0 window is mostly the first primitive plus padding,
        so its statistics are not the ones training sees.
        """
        # SLOT_CHUNK is in here unconditionally and costs nothing on a waypoint
        # run (the accumulator stays empty and falls through to the
        # zero-mean/unit-std default below). Leaving it out instead would give
        # a chunk run an IDENTITY normaliser with nothing failing: joint
        # radians are already O(1), so the loss would look healthy while every
        # dimension kept its own offset.
        acc: dict[int, list] = {SLOT_WAYPOINT: [], SLOT_SCALAR: [], SLOT_CHUNK: [], SLOT_WAIST: []}
        for b in batches:
            s, t, m = b["slots"], b["slot_type"], b["slot_mask"]
            for k in acc:
                sel = (t == k) & m
                if sel.any():
                    acc[k].append(s[sel])
        mean, std = {}, {}
        for k, v in acc.items():
            if not v:
                mean[k] = np.zeros(spec.slot_dim, np.float32)
                std[k] = np.ones(spec.slot_dim, np.float32)
                continue
            x = np.concatenate(v, 0)
            mean[k] = x.mean(0).astype(np.float32)
            std[k] = np.maximum(x.std(0), eps).astype(np.float32)
        n = SlotNormalizer(mean, std)
        lo, hi = n.rotation_dims
        if SLOT_WAYPOINT in n.mean:            # waypoint rows only -- see above
            n.mean[SLOT_WAYPOINT][lo:hi] = 0.0
            n.std[SLOT_WAYPOINT][lo:hi] = 1.0
        return n

    def apply(self, slots, slot_type, slot_mask, return_clipped=False):
        out = np.array(slots, dtype=np.float32, copy=True)
        for k, mu in self.mean.items():
            sel = (slot_type == k) & slot_mask
            if sel.any():
                out[sel] = (out[sel] - mu) / self.std[k]
        n_clip = 0
        if self.clip and self.clip > 0:
            over = slot_mask[..., None] & (np.abs(out) > self.clip)
            n_clip = int(over.sum())
            np.clip(out, -self.clip, self.clip, out=out)
        out[~slot_mask] = 0.0            # multiplicative zero mask, not a branch
        return (out, n_clip) if return_clipped else out

    def invert(self, slots, slot_type):
        out = np.array(slots, dtype=np.float32, copy=True)
        for k, mu in self.mean.items():
            sel = slot_type == k
            if sel.any():
                out[sel] = out[sel] * self.std[k] + mu
        return out

    def to_json(self):
        return {"mean": {str(k): v.tolist() for k, v in self.mean.items()},
                "std": {str(k): v.tolist() for k, v in self.std.items()},
                "rotation_dims": list(self.rotation_dims), "clip": float(self.clip)}

    @staticmethod
    def from_json(d):
        return SlotNormalizer(
            {int(k): np.asarray(v, np.float32) for k, v in d["mean"].items()},
            {int(k): np.asarray(v, np.float32) for k, v in d["std"].items()},
            tuple(d.get("rotation_dims", (3, 9))),
            float(d.get("clip", 10.0)),
        )


# ── label store ───────────────────────────────────────────────────────────────
class PrimitiveLabelStore:
    """Reads the sidecar JSONL and serves an encoded window per (episode, frame).

    The sidecar sits NEXT TO the dataset rather than inside the parquet so the
    recorded trajectories stay untouched and the labels can be rebuilt (a
    different K, a different anchor definition) without re-exporting anything.
    """

    def __init__(self, path: str, spec: PrimitiveSpec | None = None,
                 fps: float | None = None, episodes_per_task: int | None = None,
                 action_source=None, state_source=None, kin=None):
        """`fps` converts the per-frame speed label into m/s for classification.

        `action_source` is only read when `spec.action_head` is a chunk mode:
        it is a callable `(episode, frame) -> raw action row`, i.e. a
        `RawActionSource`, and it is what turns this store's windows into dense
        joint-space targets. It lives HERE rather than on the dataset so that
        `fit_normalizer` -> `sample_windows` -> `get` sees chunks too; fitting
        the normaliser on waypoint rows and then training on chunk rows is the
        kind of mismatch that trains perfectly smoothly and means nothing.

        There is deliberately NO default.  robotwin2.0 runs at 50 fps and
        RoboDojo at 25; a plausible-looking default silently doubles or halves
        every speed, and the class histogram looks perfectly healthy either way.
        It is read from the label file, which records the rate it was built at;
        passing it explicitly overrides that.
        """
        self.spec = spec or PrimitiveSpec()
        self.fps = float(fps) if fps is not None else None
        self.action_source = action_source
        # `window` mode (see window_action.py): the path is fitted at sample
        # time from the raw `observation.state` rows (`state_source`, a
        # RawStateSource) through `kin.fk`, so both must be attached before
        # `get` is called -- `build_primitive_dataset` does it.
        self.state_source = state_source
        self.kin = kin
        self.by_episode: dict[int, list[dict]] = {}
        self.n_frames: dict[int, int] = {}
        self.task_of_episode: dict[int, int] = {}
        #: episode -> [(first, last)] inclusive frame spans the training set
        #: must not sample (piper v20: a missed grasp attempt that was
        #: re-done -- the object may have moved, so those observations must
        #: not be paired with the final grasp's target).
        self.exclude: dict[int, list[tuple[int, int]]] = {}
        #: (A, b): world -> target frame for every waypoint row `get` emits,
        #: None in the world frame. Set here, from the spec, so that
        #: `fit_normalizer` -> `sample_windows` -> `get` fits the slot
        #: statistics in the frame training sees.
        self.xform = None
        if self.spec.is_cam_frame:
            if self.spec.is_chunk or self.spec.is_window or self.spec.relative_targets:
                raise ValueError("target_frame='cam' is wired for absolute waypoint "
                                 "targets only (not chunk/window/relative_targets)")
            if not self.spec.camera_frame:
                raise ValueError("target_frame='cam' needs spec.camera_frame (the "
                                 "CameraFrame.to_json() of the recording camera)")
            from ...control.camera_frame import CameraFrame
            self.xform = CameraFrame.from_json(self.spec.camera_frame).world_to_cam()
        elif str(self.spec.target_frame) != "world":
            raise ValueError("unknown target_frame %r" % self.spec.target_frame)
        files = ([path] if os.path.isfile(path)
                 else sorted(os.path.join(path, f) for f in os.listdir(path)
                             if f.endswith(".jsonl")))
        if not files:
            raise FileNotFoundError(f"no label jsonl under {path!r}")
        raw: dict[int, list[dict]] = {}
        for fp in files:
            with open(fp, "r", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    idx = int(rec["episode_index"])
                    raw[idx] = rec.get("primitives", [])
                    self.n_frames[idx] = int(rec.get("n_frames", 0))
                    # A label file may carry its own task grouping. RoboTwin's
                    # episodes come in equal blocks so `episode // period` is
                    # enough there, but no other dataset owes us that: piper's
                    # three tasks are 171 / 175 / 100 episodes. When the record
                    # says which task it is, that wins -- the alternative is
                    # every consumer having to know the dataset's layout.
                    if rec.get("task_id") is not None:
                        self.task_of_episode[idx] = int(rec["task_id"])
                    if rec.get("exclude_frames"):
                        self.exclude[idx] = [(int(a), int(b)) for a, b in rec["exclude_frames"]]
                    if self.fps is None and rec.get("fps"):
                        self.fps = float(rec["fps"])
        if self.fps is None:
            raise ValueError(
                "no fps: the label file predates the field and none was passed. "
                "Rebuild the labels or pass fps= explicitly -- guessing it scales "
                "every speed class by the ratio of the two rates, invisibly.")
        self._canonicalise_speed(raw, episodes_per_task)
        for idx, prims in raw.items():
            for pr in prims:
                pr["speed_id"] = speed_to_class(
                    float(pr.get("speed_canon", pr.get("speed", 0.0))) * self.fps)
            self.by_episode[idx] = pair_primitives(prims)

    def _canonicalise_speed(self, raw, episodes_per_task):
        """Label each primitive with its GROUP's typical pace, not its own.

        A speed class is supposed to say "this step of this task needs a careful
        approach" -- not "this particular demonstrator happened to move at
        0.19 m/s on this take".  Episode-to-episode spread within one
        (task, arm, step, verb) is CV 0.18 median / 0.53 p90, which is enough to
        push a third of primitives across any cut; taking the group's MEDIAN
        speed and classing THAT removes the per-take component while leaving the
        structure intact -- it moves only 8.1% of instances, the class histogram
        is unchanged (entropy 1.62 -> 1.63) and the verb signature survives
        (GRASP 100% dwell, PLACE 84% careful, MOVE 60% fast).

        The median also happens to be robust to the planner's occasional
        blow-up: per-instance speeds top out at 2.433 m/s, the canonical ones at
        0.522.

        `episodes_per_task` is how episodes map to tasks (robotwin2.0 is 550 per
        task, alphabetical by envs/*.py).  It has NO default: getting it wrong
        pools unrelated tasks into one group and quietly medians across them,
        which looks exactly as healthy as the right answer.  Passing None skips
        canonicalisation entirely and falls back to per-instance speeds.
        """
        if not episodes_per_task and not self.task_of_episode:
            return
        groups: dict[tuple, list[float]] = {}
        stamped = []
        for idx, prims in raw.items():
            task = (self.task_of_episode.get(int(idx))
                    if self.task_of_episode
                    else int(idx) // int(episodes_per_task))
            per = {}
            for pr in prims:
                arm = pr.get("arm", "left")
                k = per.get(arm, 0)
                per[arm] = k + 1
                g = (task, arm, k, pr.get("verb", "MOVE"))
                groups.setdefault(g, []).append(float(pr.get("speed", 0.0)))
                stamped.append((pr, g))
        med = {g: float(np.median(v)) for g, v in groups.items()}
        for pr, g in stamped:
            pr["speed_canon"] = med[g]

    def restrict(self, lo: int, hi: int):
        """Drop every episode outside [lo, hi). Returns self.

        Not an optimisation, a REQUIREMENT for multi-worker training: this store
        is Python dicts holding 150k primitives (~1 GB), and a dataloader worker
        does not share it -- refcounting breaks copy-on-write, so each of the 48
        workers in an 8-rank run materialises its own copy. That is ~47 GB of
        host RAM spent on 49/50 of a dataset the run never touches, and it is
        half of why the first attempt was killed by the OOM killer.
        """
        keep = {e for e in self.by_episode if lo <= e < hi}
        self.by_episode = {e: v for e, v in self.by_episode.items() if e in keep}
        self.n_frames = {e: v for e, v in self.n_frames.items() if e in keep}
        return self

    def restrict_episodes(self, ids):
        """Keep exactly these episode ids. Returns self."""
        keep = {int(e) for e in ids}
        self.by_episode = {e: v for e, v in self.by_episode.items() if int(e) in keep}
        self.n_frames = {e: v for e, v in self.n_frames.items() if int(e) in keep}
        return self

    def restrict_periodic(self, period: int, keep_first: int, offset: int = 0):
        """Keep the first `keep_first` episodes of every `period`. Returns self.

        The clean/randomised split is INSIDE each task block -- RoboTwin 2.0 is
        grouped by task with period 550 and only the first 50 of each are clean --
        so "every task's clean episodes" is not a range. Same selector as
        configs/data/robotwin_clean.yaml, so this split matches the one the
        other backbones trained on.
        """
        keep = {e for e in self.by_episode
                if ((int(e) - offset) % int(period)) < int(keep_first)}
        self.by_episode = {e: v for e, v in self.by_episode.items() if e in keep}
        self.n_frames = {e: v for e, v in self.n_frames.items() if e in keep}
        return self

    def drop_idle_elements(self, grip_tol: float = 0.05) -> dict:
        """Remove PAUSES from the plan and from sampling (opt-in, trainer --drop-idle).

        A pause is an element in which every arm present is a HOLD the labeller
        flagged `idle` (arm still) AND whose gripper does not change by more than
        `grip_tol`: the expert's dwells between door pulls (55% of open_microwave's
        frames), laptop pushes, scans. The gripper clause is not cosmetic -- lift_pot
        and place_empty_cup open the gripper 1.0 -> 0.5/0.6 in an arm-still first
        element that the labeller also marks idle HOLD, and that is an action.

        The element leaves `by_episode`, so `window_at` / `history_at` step from the
        motion before it straight to the motion after it (flux2's legacy idle mode:
        the dwell is unreachable from the plan), and its frames go into `exclude`,
        so the dataset never samples them (it swaps in another frame of the episode).
        Returns counts for the log.
        """
        n_el = n_fr = 0
        by_task: dict[int, int] = {}
        for ep, els in self.by_episode.items():
            keep = []
            for el in els:
                ps = [p for p in (el.get("left"), el.get("right")) if p is not None]
                pause = bool(ps) and all(
                    p.get("verb") == "HOLD" and bool(p.get("idle"))
                    and abs(float(p.get("gripper", [0.0, 0.0])[1])
                            - float(p.get("gripper", [0.0, 0.0])[0])) <= grip_tol
                    for p in ps)
                if not pause:
                    keep.append(el)
                    continue
                a, b = int(el["t0"]), int(el["t1"]) - 1
                if b >= a:
                    self.exclude.setdefault(int(ep), []).append((a, b))
                    n_fr += b - a + 1
                n_el += 1
                t = self.task_of_episode.get(int(ep), int(ep) // 550)
                by_task[t] = by_task.get(t, 0) + 1
            self.by_episode[ep] = keep
        n_all = sum(int(v) for e, v in self.n_frames.items() if e in self.by_episode)
        return {"elements": n_el, "frames": n_fr, "frame_share": n_fr / max(1, n_all),
                "by_task": dict(sorted(by_task.items()))}

    def __len__(self):
        return len(self.by_episode)

    def excluded(self, episode: int, frame: int) -> bool:
        """True if `frame` of `episode` lies in an `exclude_frames` span."""
        spans = self.exclude.get(int(episode))
        if not spans:
            return False
        f = int(frame)
        return any(a <= f <= b for a, b in spans)

    def history_at(self, episode: int, frame: int, pad: int) -> np.ndarray:
        """[H, n_tracks] verbs of the elements completed before `frame`."""
        els = self.by_episode.get(int(episode), [])
        return history_verbs(els, window_start(els, int(frame)),
                             self.spec.n_history, pad, self.spec.n_tracks)

    def element_end(self, episode: int, frame: int) -> int:
        """Last frame of the element the policy predicts first at `frame`
        (`window_at`'s element 0: the running one, or the next one in a gap).

        A paired element's `t1` is the LATER of its two arms' ends, so this is
        the frame where BOTH current verbs are done. `t1` is exclusive, hence
        `t1 - 1`; clamped to [frame, n_frames - 1]. Past the last element it is
        the last frame."""
        f = int(frame)
        last = max(f, int(self.n_frames.get(int(episode), f + 1)) - 1)
        els = self.by_episode.get(int(episode), [])
        k = window_start(els, f)
        if k >= len(els):
            return last
        return int(min(max(int(els[k]["t1"]) - 1, f), last))

    def get(self, episode: int, frame: int, ref_xyz=None, ref_r6=None,
            xform=None, ref_body=None, ref_waist=None) -> dict[str, np.ndarray]:
        """`ref_xyz` [2, 3] is the CURRENT TCP per arm; `ref_r6` [2, 6] its
        current 6D rotation (v9: supervises the idle arm as "stay"). Both in
        the WORLD frame, like the labels.

        Pass it whenever the query frame may fall inside a primitive -- which is
        every training sample, because the dataset samples by frame.  Omitting
        it leaves the first element's displacements measured from the
        primitive's start instead of from where the arm actually is.

        `xform` (A, b) overrides `self.xform` for this call -- the dataset's
        camera-rotation augmentation passes the rotated camera's transform.
        """
        elems = self.by_episode.get(int(episode))
        if elems is None:
            return encode_window([None] * self.spec.n_lookahead, self.spec)
        win = window_at(elems, int(frame), self.spec.n_lookahead)
        out = encode_window(win, self.spec, int(frame), ref_xyz, ref_r6, ref_body, ref_waist)
        xf = xform if xform is not None else self.xform
        if xf is not None:
            # Every waypoint row, the idle arm's "stay" included: its target
            # is `ref_xyz`/`ref_r6`, i.e. world, like the rest.
            from ...control.camera_frame import xform_slots
            out["slots"] = xform_slots(out["slots"], out["slot_type"], xf[0], xf[1],
                                       SLOT_WAYPOINT)
        if self.spec.is_chunk:
            # The DISCRETE half (verb / speed / anchor / the masks) is left
            # exactly as encode_window produced it -- `chunk_verb` needs it, and
            # `chunk_fixed` switches it off with LOSS WEIGHTS, not by deleting
            # tensors, so every batch keeps one shape and one collate path.
            from .action_chunk import chunk_slots_for_window
            (out["slots"], out["slot_type"], out["slot_mask"],
             out["slot_weight"]) = chunk_slots_for_window(
                win, self.spec, int(episode), int(frame), self.action_source,
                n_frames=self.n_frames.get(int(episode)))
        elif self.spec.is_window:
            # Same division of labour as the chunk modes: the discrete half
            # stays as encode_window made it (unsupervised by loss weight),
            # the continuous half is the fixed-horizon keypose fit.
            from .window_action import window_slots_for_frame
            (out["slots"], out["slot_type"], out["slot_mask"],
             out["slot_weight"]) = window_slots_for_frame(
                self.spec, int(episode), int(frame), self.state_source, self.kin,
                n_frames=self.n_frames.get(int(episode)))
        return out

    def as_torch(self, episode: int, frame: int) -> dict[str, Any]:
        import torch
        out = self.get(episode, frame)
        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}

    def sample_windows(self, n: int, seed: int = 0) -> list[dict[str, np.ndarray]]:
        """n windows drawn over (episode, frame) -- the distribution training sees."""
        rng = np.random.default_rng(seed)
        eps = np.asarray(sorted(self.by_episode))
        if not len(eps):
            return []
        out = []
        for _ in range(n):
            e = int(eps[rng.integers(len(eps))])
            T = max(1, self.n_frames.get(e, 1))
            out.append(self.get(e, int(rng.integers(T))))
        return out

    def fit_normalizer(self, n: int = 4096, seed: int = 0, **kw) -> SlotNormalizer:
        return SlotNormalizer.fit(self.sample_windows(n, seed), self.spec, **kw)
