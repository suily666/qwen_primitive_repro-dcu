"""Give freed memory back to the OS, because glibc will not on its own.

WHY THIS EXISTS (measured 2026-09-22, jobs 4599 / 4609 / 4610 / 4611 / 4613).

The FLUX.2 RoboTwin run grew ~0.2 GiB of host memory per training step and was
OOM-killed twice: at step 1400 with `--mem=1000G` and at step 9000 with 1700G,
the second time part-way through writing a 9.2 GB checkpoint. Raising `--mem`
only moved the death.

What it is NOT, each ruled out by measurement:

  * page cache -- the cgroup reported 329 GiB `anon` against 65 GiB `file`;
  * the training loop -- a per-process diff over 60 s showed every growing
    process was a `pt_data_worker` and no main rank grew at all;
  * the extra `decode_canvas` video query -- stubbing it out changed nothing;
  * reference cycles -- `gc.collect()` every 20 samples did not help;
  * a held Python reference -- **tracemalloc saw 0.00 of the 0.38 GiB**, live
    tensor bytes did not move, and the object histogram grew by 1680 tuples.

It is glibc arena fragmentation. Each thread gets its own arena and glibc does
not return a non-main arena's free memory to the OS. torchcodec starts decoder
threads per `VideoDecoder`, and this dataset builds six per sample -- three
cameras for the clip plus three more for the FLUX.2 target frame -- against
three on the Qwen3-VL path, which is why that path survived 109,585 steps
while this one died at 9,000.

`malloc_trim(0)` returned **100% of the growth in all three arms** of job
4613, which is the proof: the memory was free the whole time.

    default glibc            8.5 MB/sample
    MALLOC_ARENA_MAX=2       5.8 MB/sample   (only -32%, not the fix)
    malloc_trim every 20     0.9 MB/sample   (-89%)

`MALLOC_ARENA_MAX` is the usual advice and it is NOT sufficient here; it is
recorded above so nobody re-derives it.
"""
from __future__ import annotations

import ctypes
import os

_LIBC = None
_TRIED = False
#: How many calls between trims. 20 was measured; the call itself walks the
#: free lists, so doing it every sample would pay for what it saves.
DEFAULT_EVERY = int(os.environ.get("IW_MALLOC_TRIM_EVERY", "20"))


def _libc():
    global _LIBC, _TRIED
    if _TRIED:
        return _LIBC
    _TRIED = True
    try:
        lib = ctypes.CDLL("libc.so.6")
        lib.malloc_trim.argtypes = [ctypes.c_size_t]
        lib.malloc_trim.restype = ctypes.c_int
        _LIBC = lib
    except Exception:  # noqa: BLE001 -- a memory hint must never kill a run
        _LIBC = None
    return _LIBC


def malloc_trim() -> bool:
    """Ask glibc to return free heap to the OS. False if unavailable."""
    lib = _libc()
    if lib is None:
        return False
    try:
        lib.malloc_trim(0)
        return True
    except Exception:  # noqa: BLE001
        return False


class PeriodicTrim:
    """Call `malloc_trim` every `every` ticks. `every <= 0` disables it.

    One instance per dataset, so each dataloader worker gets its own counter
    after the fork -- which is what we want, since each worker has its own
    heap and its own arenas.
    """

    def __init__(self, every: int | None = None):
        self.every = DEFAULT_EVERY if every is None else int(every)
        self.n = 0
        self.trims = 0

    def tick(self) -> None:
        if self.every <= 0:
            return
        self.n += 1
        if self.n % self.every == 0 and malloc_trim():
            self.trims += 1
