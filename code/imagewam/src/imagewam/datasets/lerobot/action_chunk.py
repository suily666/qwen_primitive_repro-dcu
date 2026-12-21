"""Dense joint-space action chunks: the target for the two action-space ablations.

WHAT THIS IS FOR
----------------
The shipped representation predicts K end-effector KEYPOSES per primitive
(`primitive_action._slots_for`). Two ablations ask what that abstraction is
worth, and both need the same thing this module builds -- a dense sequence of
raw joint commands, straight out of the demonstration:

  ``chunk_verb``   keep the discrete verb, the N-element window, the history
                   and every discrete head, but replace the K keyposes with a
                   chunk BOUNDED BY THE VERB'S OWN FRAME SPAN. The only thing
                   that moved is the continuous representation, so the
                   difference is what waypoints buy.
  ``chunk_fixed``  no discrete supervision at all, one fixed-length chunk from
                   the query frame. The pi-0.5-shaped floor: what the backbone
                   scores with no action abstraction whatsoever.

NOTHING ABOUT THE TENSOR SHAPE CHANGES
--------------------------------------
A slot tensor is ``[N, 2, S, D]`` -- element, arm, slot, width. A chunk tensor
is ``[N, 2, H, 7]`` -- element, arm, timestep, (6 joints + gripper). Same rank,
and the first two axes already mean the same thing, so ``SlotIO``,
``ActionTower``, ``slot_flow_loss``, ``SlotGaussian``, ``regress_slots`` and
``sample_slots`` are reused VERBATIM. That is deliberate: an A/B where the
network also changed would measure two things at once.

The one consequence is that ``SlotIO.encoder`` / ``head`` and
``slot_gauss.log_std`` are sized by D, so a chunk checkpoint and a waypoint
checkpoint are not interchangeable. They are separate runs; the spec travels in
the checkpoint (`sd["spec"]`) so the deploy side reads its own convention
rather than being told.

ABSOLUTE, NOT DELTA
-------------------
The rows are absolute joint targets, normalised per dimension by the same
``SlotNormalizer`` machinery under a slot type of their own (``SLOT_CHUNK``).
Absolute for the same reason the waypoints are absolute (see
``remaining_waypoints``): a relative target re-applied on the next replan walks
the arm, while an absolute target repeated is a target already reached. It is
also what ``take_action(rows, action_type="qpos")`` consumes directly, with no
IK in between -- which is the whole point of this baseline.

THE PADDING CONVENTION, AND WHY IT IS SUPERVISED
------------------------------------------------
A chunk shorter than H (a segment that ends, or an episode that does) has its
tail filled by REPEATING the last real row, and those rows are supervised.
Same reasoning as the waypoint tail (`_slots_for`): the model emits all H rows
whatever happens, so an unsupervised row is not "absent", it is undefined --
and an undefined joint command is a command. Repeating the terminal pose makes
the tail mean "hold", which is both correct behaviour and learnable. The
inference side then drops that tail again (`drop_trailing_hold`), exactly as
the waypoint executor drops a repeated keypose -- so the EXECUTED length is
dynamic even though the tensor is rectangular.

NOTE that a TRUNCATED chunk -- a segment longer than H * stride -- is padded
with nothing at all: `n_real` saturates at H, so the repeat loop does not run.
That matters more than it looks. Padding a truncated chunk would teach the
model to stop and hold at a point that is not a stopping point, which is a
fabricated behaviour; leaving it full means truncation only ever costs
COVERAGE (the chunk carries no verb-boundary signal for that sample, i.e. it
degenerates to the fixed-length arm's behaviour), never correctness. Which is
what makes a horizon below 100% coverage an honest setting rather than a
broken one -- and 100% is not reachable: the remaining-span distribution has
p90 107 frames and a max of 824 (68_chunk_length_stats.py, 50 tasks).
"""

from __future__ import annotations

import numpy as np

from ...control.proprio import ARM_COLS, GRIP_COL, SIDES
from .primitive_action import SLOT_CHUNK, SLOT_PAD, PrimitiveSpec

#: Per-arm slice of a raw 14-dim action row: 6 joints then the gripper.
#: Derived from the proprio module's own column map rather than written out, so
#: a change to the embodiment's layout cannot move them apart silently.
ARM_ACTION_COLS = {
    side: slice(ARM_COLS[side].start, GRIP_COL[side] + 1) for side in SIDES
}


class RawActionSource:
    """The RAW commanded joint vector at one (episode, frame), from the parquet.

    A sibling of ``RawStateSource`` -- same LRU, same "read the column the
    labels were built beside" discipline -- reading ``action`` instead of
    ``observation.state``.

    WHICH COLUMN, AND WHY IT BARELY MATTERS HERE: in this dataset the recorded
    state is bit-for-bit the previous command (measured, max
    |action[t] - state[t+1]| = 0.000e+00; see PrimitiveVideoDataset's docstring
    on proprio jitter). So the two differ only by one frame of shift. ``action``
    is the honest choice for a policy whose output IS a command, and it is what
    the house action-chunk convention uses.
    """

    def __init__(self, dataset_dir: str, column: str = "action", cache: int = 64):
        from .primitive_video_dataset import RawStateSource
        self._src = RawStateSource(dataset_dir, column=column, cache=cache)
        self.dir, self.column = self._src.dir, self._src.column

    def episode(self, episode_index: int) -> np.ndarray:
        return self._src.episode(episode_index)

    def __call__(self, episode_index: int, frame_index: int) -> np.ndarray:
        return self._src(episode_index, frame_index)


def chunk_frames(t_start: int, t_end: int, spec: PrimitiveSpec) -> tuple[np.ndarray, int]:
    """-> (frame indices [H], how many of them are REAL, not tail padding).

    `t_end` is exclusive. The step count is H whatever happens: the tensor is
    rectangular and the tail repeats (see the module docstring). A span longer
    than `H * stride` is TRUNCATED -- the policy replans, exactly as a pi-0
    policy does -- and the caller is expected to count how often, because that
    fraction is the part of the segment the chunk representation structurally
    cannot reach.
    """
    H, st = int(spec.chunk_horizon), max(1, int(spec.chunk_stride))
    idx = int(t_start) + st * np.arange(H, dtype=np.int64)
    n_real = int(np.clip(np.ceil(max(0, int(t_end) - int(t_start)) / st), 1, H))
    return idx, n_real


def chunk_slots_for_window(window, spec: PrimitiveSpec, episode: int, frame: int,
                           action_source, n_frames: int | None = None):
    """(slots [N, 2, H, D], slot_type [N, 2, H], slot_mask [N, 2, H]).

    `window` is what `window_at` returned -- the N elements the policy is asked
    to predict, `None` past the end of the episode.

    ``chunk_fixed`` ignores the element boundaries entirely: element 0 is a
    fixed-length chunk from `frame`, and any further element is left masked
    (that mode runs with n_lookahead=1 anyway; masking rather than raising keeps
    a stray config from producing a target nobody notices is duplicated).

    ``chunk_verb`` gives element 0 the span `[frame, t1)` -- what is LEFT of the
    element the query frame is inside, the same re-referencing the waypoint path
    does -- and every later element its own full `[t0, t1)`.

    THE SPAN IS THE ELEMENT'S, NOT EACH ARM'S, and that is forced by execution
    rather than chosen: a chunk row is 14 numbers handed to
    `take_action(..., "qpos")`, so the two arms must share one time axis. A
    paired element's span is the union of its two primitives (see
    `pair_primitives`), so the shorter arm's tail frames are read from whatever
    it does next in the demonstration -- which is the right target anyway, and
    is also how the idle arm gets its "stay" rows for free: an arm that is not
    moving has a recorded command that holds. No special case, unlike the
    waypoint path's `_slots_for`, where "stay" has to be synthesised.
    """
    N, H, D = spec.n_lookahead, int(spec.chunk_horizon), int(spec.chunk_dim)
    slots = np.zeros((N, 2, H, D), dtype=np.float32)
    stype = np.full((N, 2, H), SLOT_PAD, dtype=np.int64)
    smask = np.zeros((N, 2, H), dtype=bool)
    sweight = np.ones((N, 2, H), dtype=np.float32)
    if action_source is None:
        raise ValueError(
            "spec.action_head=%r needs an action_source: PrimitiveLabelStore was "
            "built without one, so there is nothing to read joint commands from. "
            "Pass action_source=RawActionSource(dataset_dir)." % spec.action_head)

    ep = int(episode)
    try:
        traj = np.asarray(action_source.episode(ep), dtype=np.float32)
    except (OSError, KeyError, IndexError):
        return slots, stype, smask, sweight
    T = int(traj.shape[0]) if n_frames is None else min(int(n_frames), int(traj.shape[0]))
    if T <= 0:
        return slots, stype, smask, sweight

    fixed = str(spec.action_head) == "chunk_fixed"
    for n, elem in enumerate(window):
        if fixed and n > 0:
            break
        if fixed:
            t0, t1 = int(frame), T
        else:
            if elem is None:
                break                      # past the end: DONE, nothing to command
            t0 = int(frame) if n == 0 else int(elem["t0"])
            t1 = int(elem["t1"])
            t0 = max(t0, 0)
            t1 = max(t1, t0 + 1)
        idx, n_real = chunk_frames(t0, t1, spec)
        # Clamp past the episode end BEFORE indexing, and shorten the real
        # count to match: a chunk that runs off the end holds the last command,
        # it does not wrap to frame 0 (which is what a negative-free numpy
        # index would quietly do) or raise. `idx` is increasing, so the count
        # of in-range entries IS the index of the first out-of-range one.
        n_real = max(1, min(n_real, int(np.count_nonzero(idx <= (T - 1)))))
        idx = np.clip(idx, 0, T - 1)
        rows = traj[idx]                                   # [H, 14]
        for a, side in enumerate(SIDES):
            arm = rows[:, ARM_ACTION_COLS[side]]
            if arm.shape[-1] != D:
                raise ValueError(
                    "chunk_dim=%d but the dataset's per-arm action slice is %d wide "
                    "(%s). These must agree -- a silent mismatch would train the "
                    "head on a truncated command." % (D, arm.shape[-1], side))
            out = np.array(arm, dtype=np.float32, copy=True)
            out[n_real:] = out[max(0, n_real - 1)]          # tail = hold, supervised
            slots[n, a] = out
            stype[n, a] = SLOT_CHUNK
            smask[n, a] = True
            sweight[n, a] = pad_weights(n_real, H, spec.chunk_pad_weight)
    return slots, stype, smask, sweight


def pad_weights(n_real: int, H: int, pad_rows_worth: float = 1.0) -> np.ndarray:
    """[H] per-row loss weight: 1.0 for real rows, the rest sharing the tail.

    PAD WEIGHTING -- why the tail cannot simply be worth what it costs.

    `slot_flow_loss` normalises per sample over the live (slot, DIM) pairs, so
    one row carries exactly 1/H of that sample's slot loss and the padded tail
    carries n_pad/H of it. Measured over 50 tasks (71_chunk_padding_share.py),
    element 0's remaining span has p50 28 steps, so at H=128 the padding is
    67.6% of the objective on average -- 84.2% for PLACE, whose spans are
    shortest. Two thirds of the gradient would be "hold at the terminal pose".

    Worse than the magnitude is the DEPENDENCE: that share grows with H, so the
    horizon would silently be a loss-shaping knob as well as a coverage knob,
    and `chunk_verb` at H=128 could not be compared with `chunk_fixed` at H=16
    (67.6% vs 16.7% padding) without confounding the thing being measured.

    Weighting the tail as `pad_rows_worth` REAL ROWS in total fixes both. At
    the default 1.0 the padding's share is 1/(n_real + 1) whatever H is: the
    tail is one behavioural fact -- "the primitive ended, hold here" -- not
    n_pad separate facts. The horizon is then free to be chosen for coverage
    alone, which is what makes raising it cheap.

    0.0 masks the tail out. NOT the default, and not recommended: the model
    emits all H rows regardless, so an unsupervised tail is undefined rather
    than absent, and `drop_trailing_hold` would have nothing consistent to
    detect -- the arm would then execute the garbage instead of stopping. This
    is the same trap `_slots_for` documents for the waypoint tail.

    A NEGATIVE value restores uniform weight-1-per-row, i.e. the behaviour
    described in the first paragraph, so that choice can itself be ablated.
    """
    w = np.ones((int(H),), dtype=np.float32)
    n_real, H = int(n_real), int(H)
    n_pad = H - n_real
    if n_pad <= 0 or float(pad_rows_worth) < 0:
        return w
    w[n_real:] = float(pad_rows_worth) / float(n_pad)
    return w


def drop_trailing_hold(rows, tol: float = 1e-3, min_rows: int = 1, mode: str = "chain",
                       grip_cols=(6, 13), grip_tol: float | None = None):
    """[H, D] predicted chunk -> its distinct PREFIX, tail hold rows removed.

    `mode` (2026-09-17):
      * "chain" -- the original: walk back while CONSECUTIVE rows agree within
        `tol`.  On a PREDICTED tail this never fires: the copies carry
        independent noise, so consecutive differences exceed any tolerance
        tight enough to keep real motion.  Measured on the H=192 and H=50
        ablation evals it trimmed nothing on 8,649 of 8,649 chunks, and TOPP
        was time-parameterising ~160 noisy near-identical rows per replan.
      * "anchor" -- walk back while rows agree with the chunk's TERMINAL pose
        (the median of the last rows) within `tol` on the joint columns and
        `grip_tol` on `grip_cols`, then replace the kept terminal row by that
        median.  Noise does not accumulate along the walk, so `tol` can sit
        just above the per-row prediction noise.  The direct analogue of the
        waypoint path's `duplicate_runs` (first-member anchoring, median
        terminal).


    The inference-side counterpart of the tail-repeat padding above, and the
    direct analogue of what the waypoint executor does with a repeated keypose
    (`_simplify_keys` / IW_ARM_HOLD). Two reasons it is not optional:

      * RoboTwin's `take_action(qpos)` vstacks the current pose with EVERY row
        and hands the whole path to TOPP in ONE piece. A repeated row is a
        ZERO-LENGTH path segment, and the documented consequence is that TOPP
        "sees a zero-length path segment and rejects the WHOLE element" -- the
        arm is then never commanded at all, motion rows included.
      * It is what makes the horizon a CAP rather than a duration. A 20-step
        primitive predicted at H=128 executes 20 rows and replans, so raising H
        costs tower compute and not sim steps -- and sim steps are the scarce
        resource here (`_eval_step_limit.yml`: 400 minimum, 500 median).

    `tol` is in the row's own units (radians for the joint columns, a fraction
    for the gripper). It cannot be exact equality: the padded rows are
    identical in the TARGET but only near-identical once a network has
    predicted them.

    `min_rows` floors the result so a collapsed prediction still commands
    something -- an empty queue reads to the harness as "the policy is
    finished", which is a different claim than "the policy barely moved".
    """
    a = np.asarray(rows, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] == 0:
        return a
    n = a.shape[0]
    floor = max(1, int(min_rows))
    if mode == "chain":
        while n > floor and float(np.abs(a[n - 1] - a[n - 2]).max()) <= tol:
            n -= 1
        return a[:n]
    if mode != "anchor":
        raise ValueError("drop_trailing_hold: mode must be 'chain' or 'anchor', got %r" % mode)
    H, D = a.shape
    gtol = float(tol if grip_tol is None else grip_tol)
    per_col = np.full(D, float(tol), dtype=np.float32)
    for c in (grip_cols or ()):
        if 0 <= int(c) < D:
            per_col[int(c)] = gtol
    # The terminal pose: median of the last few rows.  A tail shorter than
    # the window (motion right up to the end) only makes the median less
    # like any single row, i.e. fewer rows are cut -- the safe direction.
    k = max(3, H // 8)
    ref = np.median(a[-k:], axis=0)
    dev = (np.abs(a - ref[None, :]) / per_col[None, :]).max(axis=1)   # [H], 1.0 = at tol
    # Median-filter the per-row deviation (window 5) before thresholding: a
    # single noisy copy that happens to poke past `tol` must not re-open
    # the whole tail (with 160 padded rows and a 12-joint max, one such row
    # is expected at 3 sigma), while real motion -- sustained deviation --
    # survives the filter untouched.
    if H >= 5:
        from numpy.lib.stride_tricks import sliding_window_view
        dev = np.median(sliding_window_view(np.pad(dev, 2, mode="edge"), 5), axis=1)
    at_terminal = dev <= 1.0
    # Keep everything up to and including the FIRST row that is at the
    # terminal after the last row that is not.
    outside = np.flatnonzero(~at_terminal)
    n = int(outside[-1]) + 2 if outside.size else 1
    n = min(H, max(floor, n))
    out = a[:n].copy()
    if n < H:
        # More than one row sat at the terminal: the median is the better
        # estimate of it than whichever copy happened to be kept.
        out[n - 1] = ref
    return out


def chunk_span_stats(window, spec: PrimitiveSpec, frame: int) -> dict:
    """How much of element 0's span the chunk actually reaches. Diagnostics only.

    `truncated` is the number the ablation report needs: it is the fraction of
    samples whose chunk cannot reach the primitive's own terminal pose, which is
    precisely what the keypose representation claims to get for free.
    """
    if not window or window[0] is None:
        return {}
    H, st = int(spec.chunk_horizon), max(1, int(spec.chunk_stride))
    spans = []
    for side in SIDES:
        p = window[0].get(side)
        if p is not None:
            spans.append(max(1, int(p["t1"]) - max(int(frame), int(p["t0"]))))
    if not spans:
        return {}
    need = max(int(np.ceil(s / st)) for s in spans)
    return {"steps_needed": need, "truncated": bool(need > H)}
