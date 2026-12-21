"""Cross-rank forward-divergence probe (diagnostic; off unless env-gated).

Why this exists
---------------
A rank-divergent forward graph deadlocks collective training, and every
ZeRO stage reports it as a different, equally uninformative symptom:

* ZeRO-2 hangs in ``reduce_ipg_grads -> allreduce_bucket`` -- the ranks
  disagree about which gradients belong in the bucket;
* ZeRO-3 hangs in ``_ALLGATHER_BASE`` with two different ``NumelIn`` at the
  same ``SeqNum`` -- the ranks disagree about which parameters to gather.

Both are the SAME fault: some ranks ran a module the others did not. NCCL
notices only when the watchdog fires, hundreds of collectives later, and
names nothing. Eliminating candidates by re-running the job (world size,
offload, batch size, workers, ...) costs a queue slot per bit of
information. This costs one step.

Two views, because either alone is ambiguous:

* ``record()`` -- the data-dependent branch values ``build_batch`` and
  ``_forward_losses`` actually took. Answers *why* the ranks diverged.
* module forward-call counts -- which submodules each rank invoked.
  Answers *what* diverged, and keeps working under gradient checkpointing:
  the checkpointed function still RUNS in forward (it just builds no graph),
  so forward hooks fire, whereas walking ``loss.grad_fn`` would see a single
  opaque ``CheckpointFunction`` node and miss every parameter inside it.

Usage
-----
    IMAGEWAM_RANK_PROBE=1 [IMAGEWAM_RANK_PROBE_STEPS=3] <launch as usual>

It reports on the first ``STEPS`` optimizer-free forward passes and then
removes its hooks, so a probe left on in a launcher costs ~nothing after
the first few steps. The report goes through ``logger.warning`` from rank 0
so it survives whatever log level the run is using.

The probe's own ``all_gather_object`` is itself a collective, called at one
fixed site that every rank reaches unconditionally. If the probe is the
thing that hangs, that is a finding too: the divergence is upstream of the
loss, in the dataloader or ``build_batch``.
"""

from __future__ import annotations

import os
from collections import defaultdict

import torch

from imagewam.utils.logging_config import get_logger

logger = get_logger(__name__)

_TRUE = {"1", "true", "yes", "on"}


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def _dist():
    """(rank, world_size), or (0, 1) when not running under torch.distributed."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def _fmt_ranks(ranks: list[int]) -> str:
    """[0,1,2,3,7] -> '0-3,7'.  A 48-rank run otherwise prints an unreadable
    wall of indexes for the majority group."""
    out, start, prev = [], ranks[0], ranks[0]
    for r in ranks[1:]:
        if r == prev + 1:
            prev = r
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        start = prev = r
    out.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(out)


class _Absent:
    """A module never invoked on a rank has no count at all -- which is a
    stronger statement than a count of 0, and worth rendering as such."""

    def __repr__(self) -> str:
        return "<never called>"


ABSENT = _Absent()


def _group_by_value(per_rank: list[dict], key: str):
    """value -> sorted ranks holding it, for one key."""
    groups: dict[str, list[int]] = defaultdict(list)
    for r, d in enumerate(per_rank):
        groups[repr(d.get(key, ABSENT))].append(r)
    return groups


def _diff(per_rank: list[dict]) -> list[tuple[str, dict[str, list[int]]]]:
    keys = sorted({k for d in per_rank for k in d})
    diffs = []
    for k in keys:
        groups = _group_by_value(per_rank, k)
        if len(groups) > 1:
            diffs.append((k, groups))
    return diffs


def _render(diffs, limit: int = 40) -> list[str]:
    lines = []
    for key, groups in diffs[:limit]:
        # Majority group first: the interesting rank is the odd one out, and
        # putting it last keeps the line readable at 48 ranks.
        ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))
        parts = [f"ranks {_fmt_ranks(ranks)} = {val}" for val, ranks in ordered]
        lines.append(f"  {key}: " + "  |  ".join(parts))
    if len(diffs) > limit:
        lines.append(f"  ... and {len(diffs) - limit} more (raised limit via code)")
    return lines


class RankProbe:
    def __init__(self) -> None:
        self.enabled = _env_flag("IMAGEWAM_RANK_PROBE")
        try:
            self.max_steps = max(1, int(os.environ.get("IMAGEWAM_RANK_PROBE_STEPS", "3")))
        except ValueError:
            self.max_steps = 3
        self.step = 0
        self._facts: dict[str, object] = {}
        self._calls: dict[str, int] = defaultdict(int)
        self._handles: list = []
        self._installed = False
        self.dir = os.environ.get("IMAGEWAM_RANK_PROBE_DIR", "rank_probe")
        self._fh = None

    @property
    def active(self) -> bool:
        return self.enabled and self.step < self.max_steps

    # -- collection ----------------------------------------------------
    def record(self, key: str, value) -> None:
        """Record one branch fact. Values must be plain Python (they cross the
        wire through ``all_gather_object``); tensors are reduced to a shape or
        a scalar rather than shipped."""
        if not self.active:
            return
        if isinstance(value, torch.Tensor):
            value = tuple(value.shape) if value.numel() != 1 else value.item()
        self._facts[key] = value

    def _install(self, model) -> None:
        if self._installed:
            return
        self._installed = True
        calls = self._calls

        def make_hook(name):
            def _hook(_module, _inputs, _output):
                calls[name] += 1

            return _hook

        for name, mod in model.named_modules():
            # Leaf modules only: a container that is skipped entirely shows up
            # through its leaves anyway, and counting both doubles the report.
            if not name or next(mod.children(), None) is not None:
                continue
            self._handles.append(mod.register_forward_hook(make_hook(name)))
        logger.warning(
            "[rank-probe] armed on %d leaf modules for %d step(s) "
            "(IMAGEWAM_RANK_PROBE=1)",
            len(self._handles),
            self.max_steps,
        )

    def _teardown(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._calls.clear()
        self._facts.clear()

    # -- per-rank file -------------------------------------------------
    # The all-gather report below is worthless against the failure it was
    # built for: the deadlock happens INSIDE build_batch, so no rank ever
    # reaches the gather, and `logger` is configured on rank 0 only, so the
    # other 15 ranks leave no trace anywhere.  A plain per-rank file has
    # neither problem -- it needs no collective, it is written by every rank,
    # and it survives a SIGABRT because every line is flushed.  Diff the files
    # afterwards with scripts/data/diff_rank_probe.py.
    def _out(self):
        if self._fh is None:
            rank, _ = _dist()
            try:
                os.makedirs(self.dir, exist_ok=True)
                self._fh = open(
                    os.path.join(self.dir, f"rank{rank:03d}.log"), "a", buffering=1
                )
            except OSError as err:  # never let the probe kill the run
                logger.warning("[rank-probe] cannot open trace file: %s", err)
                self._fh = False
        return self._fh or None

    def _write(self, line: str) -> None:
        fh = self._out()
        if fh is None:
            return
        try:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        except OSError:
            pass

    def _trace(self, what: str) -> None:
        rank, world = _dist()
        self._write(f"step {self.step} | TRACE | {what}")
        logger.warning(
            "[rank-probe] rank %d/%d step %d: %s", rank, world, self.step, what
        )

    def checkpoint(self, tag: str) -> None:
        """Dump this rank's facts and module call counts to its own file.

        Call this at points a deadlock can plausibly sit BEHIND -- the gather
        in `end()` only reports for a forward that actually completes.  No
        collective is issued here on purpose: one would deadlock alongside the
        thing being diagnosed.
        """
        if not self.active:
            return
        self._write(f"step {self.step} | CHECKPOINT | {tag}")
        for k in sorted(self._facts):
            self._write(f"step {self.step} | {tag} | fact | {k} = {self._facts[k]!r}")
        for k in sorted(self._calls):
            self._write(f"step {self.step} | {tag} | call | {k} = {self._calls[k]}")

    # -- lifecycle -----------------------------------------------------
    def begin(self, model) -> None:
        """Call at the top of the training forward, BEFORE build_batch."""
        if not self.enabled:
            return
        if not self.active:
            if self._installed and self._handles:
                self._teardown()
                logger.warning("[rank-probe] disarmed after %d step(s)", self.max_steps)
            return
        self._install(model)
        self._facts.clear()
        self._calls.clear()
        # Arrival trace, logged from EVERY rank (the reports below come from
        # rank 0 only).  This is the half of the diagnosis a value-diff cannot
        # give: it separates "the ranks computed different things" from "some
        # ranks never got here at all".  A hang where 2 ranks sit in
        # `reduce_ipg_grads` while the rest are said to have never reached
        # backward admits both readings, and they call for opposite fixes.
        self._trace("enter-forward")

    def end(self) -> None:
        """Call after the loss is built, BEFORE backward. This is the one site
        every rank reaches unconditionally, so it is where the collectives go."""
        if not self.enabled:
            return
        if not self.active:
            return
        step = self.step
        self._trace("loss-built")
        self.checkpoint("end-of-forward")
        # The gather is OPT-IN and off by default.  It has now failed in both
        # directions: it never fires when the forward deadlocks (nothing
        # reaches it), and on 2026-08-28 it OOMed job 772 outright --
        # `all_gather_object` allocates on the CUDA device, and asking for a
        # transient buffer on a rank already holding 66 GiB kills the run the
        # probe was supposed to be observing.  A diagnostic must not be able
        # to cause the failure it is diagnosing.  The per-rank files above
        # carry the same information with no collective and no allocation.
        if not _env_flag("IMAGEWAM_RANK_PROBE_GATHER"):
            self.step += 1
            return
        self.step += 1
        facts = dict(self._facts)
        calls = dict(self._calls)
        rank, world = _dist()

        if world == 1:
            # Single-GPU sanity check: there is nothing to compare against, so
            # just show what would have been compared.
            logger.warning(
                "[rank-probe] step %d (world_size=1, nothing to compare): "
                "%d facts, %d modules called",
                step,
                len(facts),
                len(calls),
            )
            if step == 0:
                for k in sorted(facts):
                    logger.warning("[rank-probe]   %s = %r", k, facts[k])
            return

        gathered_facts: list = [None] * world
        gathered_calls: list = [None] * world
        torch.distributed.all_gather_object(gathered_facts, facts)
        torch.distributed.all_gather_object(gathered_calls, calls)
        if rank != 0:
            return

        fact_diffs = _diff(gathered_facts)
        call_diffs = _diff(gathered_calls)
        n_modules = len({k for d in gathered_calls for k in d})

        if not fact_diffs and not call_diffs:
            logger.warning(
                "[rank-probe] step %d: NO divergence across %d ranks "
                "(%d branch facts, %d modules)",
                step,
                world,
                len(facts),
                n_modules,
            )
            return

        logger.warning(
            "[rank-probe] step %d: DIVERGENT across %d ranks -- "
            "%d/%d branch fact(s), %d/%d module(s)",
            step,
            world,
            len(fact_diffs),
            len({k for d in gathered_facts for k in d}),
            len(call_diffs),
            n_modules,
        )
        if call_diffs:
            # Modules first: a module invoked on some ranks and not others is
            # the deadlock itself, whereas a differing fact may be harmless
            # (a shape that no collective depends on).
            logger.warning("[rank-probe] modules with differing call counts:")
            for line in _render(call_diffs):
                logger.warning("[rank-probe] %s", line)
        if fact_diffs:
            logger.warning("[rank-probe] branch facts that differ:")
            for line in _render(fact_diffs):
                logger.warning("[rank-probe] %s", line)


probe = RankProbe()
