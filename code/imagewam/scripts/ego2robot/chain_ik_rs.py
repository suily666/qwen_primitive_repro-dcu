"""Rust-backed drop-in for `chain_ik.Chain` -- same API, same numbers.

The numpy `Chain` stays the reference implementation and the single owner of
URDF parsing / chain flattening; this wrapper hands its already-built buffers
(`pre`/`post`/`axes`/`types`/`lim`) to `libchain_ik_rs.so` and calls the C ABI
for the hot math (FK / analytic Jacobian / the DLS solve loop).

API parity with `chain_ik.Chain` (used by `Kinematics`):
    fk(q)            -> (B,4,4)
    fk_jac(q)        -> ((B,4,4), (B,6,n))
    ik(target, seed) -> (q (B,n), ok (B,), pos_err (B,), rot_err (B,))
    ik_multistart(target, restarts, seed, init) -> (q, ok)

Enable by setting IMAGEWAM_IK_RS=1 BEFORE `build_kinematics*` -- the switch
lives in `primitive_executor.Kinematics.__post_init__`-equivalent wiring (see
`enable_rust_ik()` below).  Default is off: the queued eval (4188) and every
existing script keep the numpy path until the parity test has run on the
deployment host.

Numerical contract: FK and Jacobian must match numpy to <= 1e-12; the solve
chain must match over a 300-solve reseeded trajectory (libm vs numpy
transcendentals may differ in the last ulp, which the iteration may amplify
across hundreds of reseeded solves -- 1e-12, not 0.0, is the honest bound).
"""
from __future__ import annotations

import ctypes as C
import os
import sys

import numpy as np

_LIB = None


def load_library(path: str | None = None) -> C.CDLL:
    """Load (once) the Rust shared library."""
    global _LIB
    if _LIB is not None:
        return _LIB
    here = os.path.dirname(os.path.abspath(__file__))
    cands = ([path] if path else []) + [
        os.environ.get("CHAIN_IK_RS_LIB"),
        os.path.join(here, "chain_ik_rs", "target", "release", "libchain_ik_rs.so"),
    ]
    for c in cands:
        if c and os.path.exists(c):
            _LIB = C.CDLL(c)
            _configure(_LIB)
            return _LIB
    raise FileNotFoundError(
        "libchain_ik_rs.so not found; build with: "
        "cd scripts/ego2robot/chain_ik_rs && cargo build --release")


class _Spec(C.Structure):
    _fields_ = [
        ("n", C.c_uint32),
        ("max_reach", C.c_double),
        ("pre", C.POINTER(C.c_double)),
        ("post", C.POINTER(C.c_double)),
        ("axes", C.POINTER(C.c_double)),
        ("types", C.POINTER(C.c_uint8)),
        ("lo", C.POINTER(C.c_double)),
        ("hi", C.POINTER(C.c_double)),
        ("k_skew", C.POINTER(C.c_double)),
        ("k2", C.POINTER(C.c_double)),
    ]


def _configure(lib: C.CDLL):
    lib.cik_ik.restype = C.c_int
    lib.cik_ik.argtypes = [C.POINTER(_Spec), C.POINTER(C.c_double),
                           C.POINTER(C.c_double), C.POINTER(C.c_double),
                           C.POINTER(C.c_double)]
    lib.cik_fk.restype = None
    lib.cik_fk.argtypes = [C.POINTER(_Spec), C.POINTER(C.c_double),
                           C.c_uint32, C.POINTER(C.c_double)]
    lib.cik_fk_jac.restype = C.c_int
    lib.cik_fk_jac.argtypes = [C.POINTER(_Spec), C.POINTER(C.c_double),
                               C.c_uint32, C.POINTER(C.c_double),
                               C.POINTER(C.c_double)]


def _dp(arr):
    """Contiguous f64 buffer -> c_double pointer (keeps a ref via the array)."""
    return arr.ctypes.data_as(C.POINTER(C.c_double))


class ChainRust:
    """Mirrors `chain_ik.Chain`'s public surface over the Rust backend."""

    def __init__(self, chain):
        """`chain` is a built numpy `Chain`; its buffers are shared, not copied."""
        self.n = chain.n
        self.lim = chain.lim
        self.lim_raw = chain.lim_raw
        self.max_reach = chain.max_reach
        self.robot = chain.robot
        self.joints = chain.joints
        self.tip = chain.tip
        self.base = chain.base
        self._lib = load_library()

        # K / K2 precomputed exactly as chain_ik.Chain.__init__ does (the
        # constants of T = I + s*K + (1-c)*K@K per joint).
        K = np.stack([
            np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            for k in chain.axes
        ])
        self._pre = np.ascontiguousarray(np.asarray(chain.pre, dtype=np.float64))
        self._post = np.ascontiguousarray(np.asarray(chain.post, dtype=np.float64))
        self._axes = np.ascontiguousarray(np.asarray(chain.axes, dtype=np.float64))
        self._types = np.ascontiguousarray(
            np.array([1 if t == "prismatic" else 0 for t in chain.types],
                     dtype=np.uint8))
        self._lo = np.ascontiguousarray(chain.lim[:, 0].astype(np.float64))
        self._hi = np.ascontiguousarray(chain.lim[:, 1].astype(np.float64))
        self._kskew = np.ascontiguousarray(K)
        self._k2 = np.ascontiguousarray(K @ K)

        self._spec = _Spec(
            n=C.c_uint32(self.n),
            max_reach=C.c_double(self.max_reach),
            pre=_dp(self._pre), post=_dp(self._post), axes=_dp(self._axes),
            types=self._types.ctypes.data_as(C.POINTER(C.c_uint8)),
            lo=_dp(self._lo), hi=_dp(self._hi),
            k_skew=_dp(self._kskew), k2=_dp(self._k2))
        self._spec_p = C.pointer(self._spec)

    # -- FK / Jacobian -------------------------------------------------------
    def fk(self, q):
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        B = q.shape[0]
        out = np.zeros((B, 16), dtype=np.float64)
        self._lib.cik_fk(self._spec_p, _dp(np.ascontiguousarray(q)),
                         C.c_uint32(B), _dp(out))
        return out.reshape(B, 4, 4)

    def fk_jac(self, q):
        q = np.atleast_2d(np.asarray(q, dtype=np.float64))
        B, n = q.shape
        T = np.zeros((B, 16), dtype=np.float64)
        J = np.zeros((B, 6 * n), dtype=np.float64)
        self._lib.cik_fk_jac(self._spec_p, _dp(np.ascontiguousarray(q)),
                             C.c_uint32(B), _dp(T), _dp(J))
        # rust packs [joint][row]; numpy exposes (B, 6, n) = [row][joint]
        Jn = np.zeros((B, 6, n), dtype=np.float64)
        for i in range(n):
            Jn[:, :, i] = J[:, 6 * i:6 * i + 6]
        return T.reshape(B, 4, 4), Jn

    # -- IK -------------------------------------------------------------------
    def ik(self, target, seed=None, iters=120, lam=0.05, pos_tol=5e-3,
           rot_tol=0.05, null_target=None, null_gain=0.2, stop_frac=0.1):
        """Batched-compatible signature, but solved per element (B elements).

        `iters/lam/.../null_target` are accepted for API compatibility; the
        Rust port implements the DEFAULTS and asserts on anything else, so a
        caller cannot silently get different solver behaviour.
        """
        if (iters != 120 or lam != 0.05 or pos_tol != 5e-3 or rot_tol != 0.05
                or null_target is not None or stop_frac != 0.1):
            raise ValueError(
                "ChainRust.ik implements only chain_ik.Chain.ik's default "
                "arguments; non-default solver parameters need the numpy path")
        target = np.asarray(target, dtype=np.float64)
        if target.ndim == 2 and target.shape == (4, 4):
            target = target[None]
        B = len(target)
        n = self.n
        if seed is None:
            seed = np.tile(0.5 * (self.lim[:, 0] + self.lim[:, 1]), (B, 1))
        seed = np.atleast_2d(np.asarray(seed, dtype=np.float64))
        if seed.shape[0] == 1 and B > 1:
            seed = np.repeat(seed, B, 0)
        qs = np.zeros((B, n), dtype=np.float64)
        errs = np.zeros((B, 2), dtype=np.float64)
        # Keep every buffer in a live Python reference for the duration of the
        # FFI call: an inline `arr[i].ctypes.data_as(...)` temporary can be
        # collected before the call reads it, silently feeding the PREVIOUS
        # element's pointer (observed: batch solves all returning element 0).
        tgt_c = np.ascontiguousarray(target.reshape(B, 16))
        seed_c = np.ascontiguousarray(seed)
        ok = np.zeros(B, dtype=bool)
        for b in range(B):
            t_buf = np.ascontiguousarray(tgt_c[b])
            s_buf = np.ascontiguousarray(seed_c[b])
            q_buf = np.ascontiguousarray(qs[b])
            e_buf = np.ascontiguousarray(errs[b])
            rc = self._lib.cik_ik(self._spec_p, _dp(t_buf), _dp(s_buf),
                                  _dp(q_buf), _dp(e_buf))
            qs[b] = q_buf
            errs[b] = e_buf
            ok[b] = bool(rc)
        return qs, ok, errs[:, 0], errs[:, 1]

    def ik_multistart(self, target, restarts=8, seed=0, init=None, **kw):
        """Best-of-N random restarts, mirroring chain_ik.Chain.ik_multistart.

        The RNG schedule (draw per restart, early break on `(best_ok |
        hopeless).all()`) is IDENTICAL to the numpy version so both consume
        the same random stream; only the inner solve is Rust.
        """
        if kw:
            raise ValueError("ChainRust.ik_multistart: solver kwargs need the numpy path")
        rng = np.random.default_rng(seed)
        lo, hi = self.lim[:, 0], self.lim[:, 1]
        target = np.asarray(target, dtype=np.float64)
        best_q = best_ok = None
        best_pe = None
        hopeless = self.unreachable(target)
        for r in range(restarts):
            # EXACTLY the numpy schedule: init (None included) at r=0 -- the
            # None case seeds at the joint midrange and does NOT consume the
            # RNG; deviating here shifts every later restart's draws.
            s = (init if r == 0 else rng.uniform(lo, hi, size=(len(target), self.n)))
            q, ok, pe, re = self.ik(target, seed=s)
            if best_q is None:
                best_q, best_ok, best_pe = q, ok, pe
            else:
                take = (ok & ~best_ok) | (ok & best_ok & (pe < best_pe))
                best_q = np.where(take[:, None], q, best_q)
                best_ok = best_ok | ok
                best_pe = np.where(take, pe, best_pe)
            if (best_ok | hopeless).all():
                break
        return best_q, best_ok

    # parity helpers
    def jacobian(self, q):
        return self.fk_jac(q)[1]

    def unreachable(self, target):
        target = np.asarray(target, dtype=np.float64)
        return np.linalg.norm(target[:, :3, 3], axis=1) > self.max_reach


def enable_rust_ik() -> bool:
    """Swap `Kinematics`' chains for Rust-backed ones, in place.

    Idempotent; returns True when active.  Called by the executor when
    IMAGEWAM_IK_RS=1 is set at import time.
    """
    import chain_ik  # the numpy reference, same directory
    if getattr(chain_ik.Chain, "_rust_enabled", False):
        return True
    orig_init = chain_ik.Chain.__init__

    def rust_init(self, robot, joints, tip, base=None):
        orig_init(self, robot, joints, tip, base)
        r = ChainRust(self)
        # Replace the METHODS on this instance only (the numpy object stays
        # intact as the buffer provider and the reference implementation).
        self.fk = r.fk
        self.fk_jac = r.fk_jac
        self.ik = r.ik
        self.ik_multistart = r.ik_multistart
        self.jacobian = r.jacobian
        self.unreachable = r.unreachable
        self._rust = r

    chain_ik.Chain.__init__ = rust_init
    chain_ik.Chain._rust_enabled = True
    return True
