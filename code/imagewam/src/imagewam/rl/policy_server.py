"""Resident per-GPU policy for ONLINE RL: the trainer rank serves its own model to
the RoboTwin workers on its GPU, then trains on what they collected.

    trainer rank (DeepSpeed process, holds the policy)
      +- PolicyServer threads  <- unix socket ->  W RoboTwin workers (deploy_policy
      |                                           with IW_POLICY_SERVER: no weights)
      +- main thread: open_iteration -> wait_iteration -> train K steps -> repeat

One model per GPU, never unloaded: the workers keep their simulator alive and only
block at the start of an episode (`begin`) until the next iteration opens. Within
an iteration every decode uses the same weights (`serving` is closed while the main
thread trains), so the episodes are on-policy and pi_old can be re-scored with the
weights that sampled them.

Wire format: pickled python structures in which every tensor is replaced by
(dtype, numpy array) -- no torch shared-memory handles cross the socket.
"""

from __future__ import annotations

import os
import pickle
import threading
import time
from multiprocessing.connection import Client, Listener

import numpy as np
import torch

AUTH = b"imagewam-rl-online"


# -- wire format -----------------------------------------------------------------

class _T:
    __slots__ = ("dtype", "arr")

    def __init__(self, t: torch.Tensor):
        self.dtype = str(t.dtype).replace("torch.", "")
        t = t.detach().cpu()
        if t.dtype == torch.bfloat16:          # numpy has no bf16
            t = t.float()
        self.arr = t.numpy()


def _pack(x):
    if torch.is_tensor(x):
        return _T(x)
    if isinstance(x, dict):
        return {k: _pack(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_pack(v) for v in x)
    return x


def _unpack(x, device=None):
    if isinstance(x, _T):
        t = torch.from_numpy(np.array(x.arr)).to(getattr(torch, x.dtype))
        return t.to(device) if device is not None else t
    if isinstance(x, dict):
        return {k: _unpack(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_unpack(v, device) for v in x)
    return x


def _to_dev(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: _to_dev(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_dev(v, device) for v in x)
    return x


def _send(conn, obj):
    conn.send_bytes(pickle.dumps(_pack(obj), protocol=pickle.HIGHEST_PROTOCOL))


def _recv(conn, device=None):
    return _unpack(pickle.loads(conn.recv_bytes()), device)


# -- server (trainer side) -----------------------------------------------------------

class PolicyServer:
    """Serves `CachedPrimitiveDecoder(policy, spec).decode` to the workers on this GPU.

    `policy` is the TRAINING module (engine.module): decodes run under no_grad and
    bf16 autocast, the same numerics the trainer's own forward uses. Decodes are
    SERIALISED by `gpu_lock`: HF Qwen3-VL keeps per-call state on the module
    (`model.rope_deltas`, written at prefill and read at every decode step), so two
    concurrent decodes on one instance corrupt each other (NaN verb probabilities in
    smoke 5291). `pause()` waits for every in-flight decode.
    """

    def __init__(self, policy, spec, address: str, device, log=print, replica_base=0):
        from ..models.backbones.primitive_infer import CachedPrimitiveDecoder
        self.policy, self.spec, self.dev, self.log = policy, spec, torch.device(device), log
        self.dec = CachedPrimitiveDecoder(policy, spec)
        self.address = address
        if os.path.exists(address):
            os.unlink(address)
        self.listener = Listener(address, family="AF_UNIX", authkey=AUTH)
        self.inflight, self.max_inflight = 0, 0
        self.gpu_lock = threading.Lock()
        self.cv = threading.Condition()
        self.serving = False             # decodes allowed (closed while training)
        self.open = False                # new episodes may start
        self.version, self.iter_dir, self.quota = -1, None, 0
        self.started, self.done, self.alive = {}, {}, {}
        self.n_decodes, self.decode_s = 0, 0.0
        self._replica = 0
        self.replica_base = int(replica_base)   # 1000*rank: replicas unique across ranks
        # probe workers: their FIRST episode of every iteration is a greedy, raw-pixel,
        # unlogged probe of a fixed scene (deploy_policy reads `probe` from begin)
        self.probe_workers = set()
        self.probe_n, self.probe_succ = 0, 0
        threading.Thread(target=self._accept, daemon=True, name="policy-accept").start()

    # -- connection handling --
    def _accept(self):
        while True:
            try:
                conn = self.listener.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        wid = None
        try:
            while True:
                msg = _recv(conn)
                op = msg["op"]
                if op == "hello":
                    wid = str(msg["worker"])
                    with self.cv:
                        self.alive[wid] = True
                        self.cv.notify_all()
                    _send(conn, {"ok": True})
                elif op == "begin":
                    _send(conn, self._begin(wid))
                elif op == "decode":
                    _send(conn, self._decode(msg["kw"], msg.get("seed")))
                elif op == "end":
                    with self.cv:
                        if msg.get("version") == self.version:
                            self.done[wid] = self.done.get(wid, 0) + 1
                            if msg.get("probe"):
                                self.probe_n += 1
                                self.probe_succ += int(bool(msg.get("success")))
                        self.cv.notify_all()
                    _send(conn, {"ok": True})
                else:
                    _send(conn, {"error": "unknown op %r" % op})
        except (EOFError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            if wid is not None:
                with self.cv:
                    self.alive[wid] = False
                    self.cv.notify_all()
                self.log("[server] worker %s disconnected" % wid)

    def _begin(self, wid):
        with self.cv:
            while not (self.open and self.started.get(wid, 0) < self._q(wid)):
                self.cv.wait()
            probe = wid in self.probe_workers and self.started.get(wid, 0) == 0
            self.started[wid] = self.started.get(wid, 0) + 1
            self._replica += 1
            return {"dir": self.iter_dir, "version": self.version, "probe": probe,
                    # unique per (server, episode): names the log file and seeds the
                    # sampling generator, so the G repeats of one scene draw differently
                    "replica": self.version * 100000 + self.replica_base + self._replica}

    def _q(self, wid):
        return self.quota.get(wid, 0) if isinstance(self.quota, dict) else self.quota

    def _decode(self, kw, seed):
        with self.cv:
            while not self.serving:
                self.cv.wait()
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            return self._decode_run(kw, seed)
        finally:
            with self.cv:
                self.inflight -= 1
                self.cv.notify_all()

    def _decode_run(self, kw, seed):
        with self.gpu_lock:
            t0 = time.perf_counter()             # decode time only, not the lock wait
            out = self._decode_locked(kw, seed)
            dt = time.perf_counter() - t0
        with self.cv:
            self.n_decodes += 1
            self.decode_s += dt
        return out

    def _decode_locked(self, kw, seed):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            kw = _to_dev(kw, self.dev)
            if kw.get("sample") is not None:
                s = dict(kw["sample"])
                g = torch.Generator(device=self.dev)
                g.manual_seed(int(seed))
                s["generator"] = g
                kw["sample"] = s
            out = self.dec.decode(**kw)
            out = dict(out)
            out["slot_std"] = self.policy.slot_gauss.std_for(kw["slot_type"]).float()
            out = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in out.items()}
        return out

    # -- trainer side --
    def wait_workers(self, ids, timeout_s=1800.0):
        """Block until every worker id in `ids` has said hello (startup)."""
        t0 = time.time()
        with self.cv:
            while not all(self.alive.get(str(i)) for i in ids):
                if time.time() - t0 > timeout_s:
                    return [i for i in ids if not self.alive.get(str(i))]
                self.cv.wait(timeout=10.0)
        return []

    def open_iteration(self, version: int, iter_dir: str, quota: int, probe_workers=()):
        torch.cuda.synchronize(self.dev)        # optimizer writes land before any decode
        with self.cv:
            self.max_inflight = 0
            self.probe_workers = {str(w) for w in probe_workers}
            self.probe_n, self.probe_succ = 0, 0
            self.version, self.iter_dir = int(version), str(iter_dir)
            self.quota = dict(quota) if isinstance(quota, dict) else int(quota)
            self._replica = 0
            self.started, self.done = {}, {}
            self.open = self.serving = True
            self.cv.notify_all()

    def wait_iteration(self, timeout_s: float, poll=None):
        """Until every LIVE worker finished `quota` episodes of this version, or the
        timeout. Then closes new episodes. Returns (finished, live, timed_out)."""
        t0 = time.time()
        timed_out = False
        with self.cv:
            while True:
                live = [w for w, a in self.alive.items() if a]
                fin = sum(1 for w in live if self.done.get(w, 0) >= self._q(w))
                if live and fin == len(live):
                    break
                if time.time() - t0 > timeout_s:
                    timed_out = True
                    break
                self.cv.wait(timeout=10.0)
                if poll is not None:
                    poll()
            self.open = False
        return fin, len(live), timed_out

    def pause(self):
        """Stop serving decodes (call before the weights change)."""
        with self.cv:
            self.serving = False
            self.open = False
            while self.inflight:            # let in-flight decodes finish
                self.cv.wait(timeout=1.0)
        torch.cuda.synchronize(self.dev)


# -- client (worker side) ------------------------------------------------------------

class RemoteDecoder:
    """Drop-in for `CachedPrimitiveDecoder` inside deploy_policy (IW_POLICY_SERVER)."""

    def __init__(self, address: str, worker: str, connect_timeout_s: float = 1800.0):
        t0 = time.time()
        while True:
            try:
                self.conn = Client(address, family="AF_UNIX", authkey=AUTH)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.time() - t0 > connect_timeout_s:
                    raise
                time.sleep(2.0)
        self.worker = str(worker)
        _send(self.conn, {"op": "hello", "worker": self.worker})
        _recv(self.conn)
        self.version = -1

    def decode(self, **kw):
        dev = kw["slot_type"].device
        seed = None
        if kw.get("sample") is not None:
            s = dict(kw["sample"])
            g = s.pop("generator", None)
            if g is None:
                raise ValueError("sampled remote decode needs the per-replan generator")
            seed = int(g.initial_seed())
            kw = dict(kw, sample=s)
        _send(self.conn, {"op": "decode", "kw": kw, "seed": seed})
        out = _recv(self.conn, dev)
        if "error" in out:
            raise RuntimeError(out["error"])
        return out

    def begin_episode(self):
        _send(self.conn, {"op": "begin"})
        info = _recv(self.conn)
        self.version = int(info["version"])
        return info

    def end_episode(self, **info):
        _send(self.conn, {"op": "end", "version": self.version, **info})
        _recv(self.conn)
