"""Expert-referenced task progress Phi(s) in [0, 1] for per-decision RL credit.

SIM ONLY, TRAINING ONLY: Phi reads true object poses. It shapes the rollout's
advantage; the policy never sees it.

Reference. Every online-RL episode replays a recorded demo scene, and eval_policy
runs the RoboTwin expert on that scene first (the expert check). `StageRecorder`
snapshots the scene after every `move()` of that expert run: stage 0 = the scene
as set up, stage j = after the expert's j-th motion. Each tracked object's stage
positions form its demo PATH.

Progress. For one object, phi = (arc length of the point of its demo path nearest
to where the object is now) / (path length), damped by exp(-(d / sigma)^2) with d
the distance to that path: lifting it along the demo path raises phi, knocking it
off the path drops phi. Tracked = every object and TCP whose demo path is at least
`min_path` long; Phi = 0.75 x mean(objects) + 0.25 x mean(TCPs) (`ProgressTracker`:
the TCP term credits approach motions, which move no object yet; TCP alone for press
tasks whose objects do not move). The tracker reads each path FORWARD (its arc may
fall only 10% per update), so a path that returns near its start is not aliased.

Articulated objects (laptop lid, microwave door, drawer) carry their joint qpos
x 0.1 m/rad after the base position, so opening one is motion along its path.

v2.1 (smoke 5365): the off-path damping sigma is per key, max(sigma, sigma_frac x
path length) -- a fixed 4 cm zeroed adjust_bottle's SUCCESSES (Phi_end 0.03). A
reference with no moving object (press / click tasks: TCP only) gives NaN, i.e. no
shaping: click_alarmclock failures ended at Phi 0.83 > successes 0.72 (approach
without the press looked like progress); rollout_dataset then falls back to the
episode outcome.
"""

from __future__ import annotations

import numpy as np

QPOS_M_PER_RAD = 0.1


def _actor_class():
    try:
        from envs.utils.actor_utils import Actor, ArticulationActor  # RoboTwin, cwd on path
        return Actor, ArticulationActor
    except Exception:                                   # noqa: BLE001
        return None, None


def snapshot(task_env) -> dict:
    """{name: [floats]}: every Actor attribute of the task (position, + scaled qpos for
    articulations), actor lists as name[i], and both TCP positions as _tcp_left/_right."""
    A, AA = _actor_class()
    out = {}
    if A is not None:
        for k, v in list(vars(task_env).items()):
            if isinstance(v, A):
                items = [(k, v)]
            elif isinstance(v, (list, tuple)) and v and all(isinstance(x, A) for x in v):
                items = [("%s[%d]" % (k, i), x) for i, x in enumerate(v)]
            else:
                continue
            for name, a in items:
                try:
                    vec = [float(x) for x in np.asarray(a.get_pose().p, float).reshape(-1)[:3]]
                except Exception:                       # noqa: BLE001
                    continue
                if AA is not None and isinstance(a, AA):
                    try:
                        vec += [QPOS_M_PER_RAD * float(x)
                                for x in np.asarray(a.get_qpos(), float).reshape(-1)]
                    except Exception:                   # noqa: BLE001
                        pass
                out[name] = vec
    robot = getattr(task_env, "robot", None)
    for side in ("left", "right"):
        try:
            p = np.asarray(getattr(robot, "get_%s_tcp_pose" % side)(), float).reshape(-1)[:3]
            out["_tcp_" + side] = [float(x) for x in p]
        except Exception:                               # noqa: BLE001
            pass
    return out


class StageRecorder:
    """Wraps `task_env.move` (instance attribute shadowing the class method) for one
    expert run; `close()` removes the wrapper and returns the stage snapshots."""

    def __init__(self, task_env):
        self.env = task_env
        self.stages = [snapshot(task_env)]
        orig = task_env.move

        def move(*a, **k):
            r = orig(*a, **k)
            try:
                self.stages.append(snapshot(task_env))
            except Exception:                           # noqa: BLE001
                pass
            return r

        task_env.move = move

    def close(self):
        try:
            del self.env.move
        except AttributeError:
            pass
        return self.stages


def reference(stages, min_path=0.03):
    """Stage snapshots -> {name: path [J+1, D]} of the tracked keys: every object whose
    demo path is >= min_path, plus every TCP whose path is (keys _tcp_*)."""
    if not stages:
        return {}
    keys = [k for k in stages[0]
            if all(k in s and len(s[k]) == len(stages[0][k]) for s in stages)]
    paths = {k: np.asarray([s[k] for s in stages], float) for k in keys}

    def plen(P):
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0

    return {k: P for k, P in paths.items() if plen(P) >= min_path}


def _path_progress(P, x, s_min=0.0):
    """(arc of the nearest point of polyline P at arc >= s_min, its distance, path length)."""
    seg = np.diff(P, axis=0)
    L = np.linalg.norm(seg, axis=1)
    total = float(L.sum())
    if total <= 0:
        return 0.0, float(np.linalg.norm(x - P[0])), 0.0
    cum = np.concatenate([[0.0], np.cumsum(L)])
    s_min = float(np.clip(s_min, 0.0, total))
    best_d, best_s = None, s_min
    for i in range(len(seg)):
        if cum[i + 1] < s_min or L[i] <= 1e-9:
            continue
        t0 = max(0.0, (s_min - cum[i]) / L[i])
        t = float(np.clip(np.dot(x - P[i], seg[i]) / (L[i] ** 2), t0, 1.0))
        d = float(np.linalg.norm(x - (P[i] + t * seg[i])))
        if best_d is None or d < best_d - 1e-6:
            best_d, best_s = d, cum[i] + t * L[i]
    if best_d is None:
        best_d = float(np.linalg.norm(x - P[-1]))
    return best_s, best_d, total


class ProgressTracker:
    """Phi of an EPISODE, state by state. Stateful so that a demo path which comes back
    near its start (the expert's TCP returns home; a bottle is put back down) is read
    forward: each key's arc may only fall `back` (fraction of its path) per update.
    Phi = (1 - w_tcp) * mean(object phi) + w_tcp * mean(TCP phi); TCP alone when no
    object moves (press tasks), objects alone when no TCP path. The TCP term credits
    the approach motions that move no object yet."""

    def __init__(self, ref, sigma=0.04, back=0.1, w_tcp=0.25, sigma_frac=0.25, tcp_only=False):
        self.ref, self.sigma, self.back, self.w_tcp = ref, float(sigma), float(back), float(w_tcp)
        self.sigma_frac, self.tcp_only = float(sigma_frac), bool(tcp_only)
        self.s = {k: 0.0 for k in ref}
        self.sig = {k: max(self.sigma, self.sigma_frac * self._len(P)) for k, P in ref.items()}
        self.last = {}                                  # key -> (progress fraction, distance m)

    def has_objects(self):
        return any(not k.startswith("_tcp_") for k in self.ref)

    def update(self, state):
        if not self.ref or not (self.tcp_only or self.has_objects()):
            return float("nan")
        obj, tcp = [], []
        for k, P in self.ref.items():
            if k not in state or len(state[k]) != P.shape[1]:
                v = 0.0
            else:
                s, d, total = _path_progress(P, np.asarray(state[k], float),
                                             self.s[k] - self.back * self._len(P))
                self.s[k] = s
                v = (s / total if total > 0 else 0.0) * float(np.exp(-(d / self.sig[k]) ** 2))
                self.last[k] = (round(s / total if total > 0 else 0.0, 3), round(d, 4))
            (tcp if k.startswith("_tcp_") else obj).append(v)
        if obj and tcp:
            return float((1 - self.w_tcp) * np.mean(obj) + self.w_tcp * np.mean(tcp))
        return float(np.mean(obj or tcp))

    @staticmethod
    def _len(P):
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def progress(ref, state, sigma=0.04, **kw):
    """Stateless Phi of one state (a fresh tracker); NaN without a reference."""
    return ProgressTracker(ref, sigma=sigma, **kw).update(state)
