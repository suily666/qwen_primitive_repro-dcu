"""Online RL driver: resident policy server + RoboTwin workers per trainer rank.

Used by 12_train_primitive_ddp.py --rl-online. Each rank:

  * writes nothing but its own workers' logs; rank 0 writes `<root>/meta.pt` (the
    checkpoint dict minus the weights) that the workers build prompts from;
  * starts a `PolicyServer` on a unix socket and W worker processes
    (scripts/action_space/rl_online_worker.sh, one RoboTwin task each, pinned to
    this rank's GPU);
  * per iteration: opens quota = G episodes per worker (ONE scene repeated G times
    = one GRPO group), waits for its workers, closes, writes a done marker and
    waits for every rank's marker. The trainer then builds a RolloutDataset over
    `<root>/iter_XXXX` and trains on it.

Worker g (global index rank * W + w) runs task tasks[g % n_tasks]; its seed list
is that task's demo seeds, each repeated G times, rotated by g // n_tasks so two
workers of one task never share a scene.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import time

import torch

from .policy_server import PolicyServer

WORKER_SCRIPT = "scripts/action_space/rl_online_worker.sh"


def load_demo_seeds(path):
    d = json.load(open(path, encoding="utf-8"))
    d = d.get("tasks", d)
    return {t: sorted(int(s) for s in (v["seeds"] if isinstance(v, dict) else v))
            for t, v in d.items()}


def plan_workers(tasks, sec, G, world, W):
    """Duration-balanced worker plan. Every task runs ONE scene group (G replicas of one
    demo scene) per iteration, split evenly over k_t workers (k_t divides G). Picks the
    smallest iteration time T = max_t G*d_t/k_t with sum_t k_t <= world*W, d_t = seconds
    per episode (unknown tasks get the median). Slots are dealt heaviest-first round-robin
    over ranks. -> ({global worker id: (task, k_t)}, T). Same result on every rank."""
    divs = [k for k in range(1, G + 1) if G % k == 0]
    known = sorted(float(sec[t]) for t in tasks if t in sec) or [1.0]
    med = known[len(known) // 2]
    d = {t: float(sec.get(t, med)) for t in tasks}
    best, T = None, None
    for cand in sorted({G * d[t] / k for t in tasks for k in divs}):
        ks = {}
        for t in tasks:
            ok = [k for k in divs if G * d[t] / k <= cand + 1e-6]
            if not ok:
                break
            ks[t] = ok[0]
        if len(ks) == len(tasks) and sum(ks.values()) <= world * W:
            best, T = ks, cand
            break
    if best is None:
        raise SystemExit("%d tasks need more than %d worker slots" % (len(tasks), world * W))
    slots = sorted(((G * d[t] / best[t], t) for t in tasks for _ in range(best[t])),
                   key=lambda x: (-x[0], x[1]))
    plan = {}
    for i, (_, t) in enumerate(slots):
        plan[(i % world) * W + i // world] = (t, best[t])
    return plan, T


class OnlineCollector:
    def __init__(self, *, policy, spec, meta_blob, root, rank, world, local_rank, device,
                 n_workers, group, task_config, seeds_file, timeout_min, repo_root,
                 sample_env, only_tasks=None, task_seconds=None, probe_scenes=0, log=print):
        self.root, self.rank, self.world = os.path.abspath(str(root)), int(rank), int(world)
        self.W, self.G, self.timeout_s = int(n_workers), int(group), 60.0 * float(timeout_min)
        self.log, self.repo = log, str(repo_root)
        os.makedirs(os.path.join(self.root, "workers"), exist_ok=True)
        self.meta_path = os.path.join(self.root, "meta.pt")
        if self.rank == 0:
            tmp = self.meta_path + ".tmp"
            torch.save(meta_blob, tmp)
            os.replace(tmp, self.meta_path)
        t0 = time.time()
        while not os.path.exists(self.meta_path):
            if time.time() - t0 > 600:
                raise RuntimeError("rank 0 never wrote %s" % self.meta_path)
            time.sleep(2.0)

        seeds = load_demo_seeds(seeds_file)
        tasks = sorted(seeds)
        if only_tasks:
            keep = [t for t in only_tasks if t in seeds]
            if len(keep) != len(only_tasks):
                raise SystemExit("--rl-online-tasks not in the seed file: %s"
                                 % sorted(set(only_tasks) - set(seeds)))
            tasks = keep
        self.tasks = tasks
        job = os.environ.get("SLURM_JOB_ID", "local")
        self.address = "/tmp/iw_rl_%s_r%d.sock" % (job, self.rank)
        self.server = PolicyServer(policy, spec, self.address, device, log=log,
                                   replica_base=1000 * self.rank)

        vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x != ""]
        self.gpu = vis[local_rank] if vis else str(local_rank)
        self.task_config = str(task_config)
        self.sample_env = dict(sample_env)
        self.procs, self.specs, self.quota = {}, {}, {}
        sec = {}
        if task_seconds:
            sec = json.load(open(task_seconds, encoding="utf-8"))["sec_per_episode"]
        plan, T = plan_workers(tasks, sec, self.G, self.world, self.W)
        if self.rank == 0:
            split = {t: k for t, k in sorted(set(plan.values())) if k > 1}
            log("[online] plan: %d tasks on %d/%d worker slots, est. %.0f s/iteration; split "
                "groups %s" % (len(tasks), len(plan), self.world * self.W, T, split))
        # PROBE (probe_scenes P > 0): the task's first worker opens every iteration with
        # one greedy, raw-pixel, unlogged episode on fixed scene (sorted demo seed)
        # it % P -- the same P scenes all run long, so probe SR is comparable across
        # iterations, iteration 0 being the initial policy. Training scenes then start
        # at the P-th seed.
        P = int(probe_scenes)
        first = {}
        for g in sorted(plan):
            first.setdefault(plan[g][0], g)
        self.probe_workers = set()
        for w in range(self.W):
            g = self.rank * self.W + w
            if g not in plan:
                continue
            task, k = plan[g]
            reps = self.G // k
            # every worker of a task walks the SAME scene order (one scene per iteration),
            # each running G/k replicas: together they form that iteration's G-group
            sd = seeds[task]
            if P > 0:
                train = sd[P:] + sd[:P]
                is_probe = first[task] == g
                lst = []
                for i in range(4 * len(train)):
                    if is_probe:
                        lst.append(sd[i % P])
                    lst += [train[i % len(train)]] * reps
                if is_probe:
                    self.probe_workers.add(str(g))
                self.quota[str(g)] = reps + int(is_probe)
            else:
                lst = [x for x in sd for _ in range(reps)] * 4
                self.quota[str(g)] = reps
            sf = os.path.join(self.root, "workers", "w%03d_seeds.json" % g)
            with open(sf, "w") as fh:
                json.dump({"tasks": {task: {"seeds": lst}}}, fh)
            self.specs[str(g)] = dict(task=task, seeds_file=sf, n=len(lst))
            self._spawn(str(g))
        log("[online] rank %d: workers on GPU %s: %s; socket %s"
            % (self.rank, self.gpu, {g: (s["task"], self.quota[g]) for g, s in self.specs.items()},
               self.address))

    def _spawn(self, gid):
        sp = self.specs[gid]
        env = dict(os.environ)
        # the trainer's distributed / accelerate variables must not leak into a worker
        for k in list(env):
            if k.startswith(("ACCELERATE_", "DEEPSPEED_", "TORCHELASTIC_")) or k in (
                    "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR",
                    "MASTER_PORT", "GROUP_RANK", "ROLE_RANK", "CROSS_RANK"):
                env.pop(k)
        env.update(self.sample_env)
        env.update({
            "REPO_ROOT": self.repo, "TASK": sp["task"], "TASK_CONFIG": self.task_config,
            "EPISODES": str(sp["n"]), "SEED_LIST_FILE": sp["seeds_file"],
            "CKPT": self.meta_path, "IW_POLICY_SERVER": self.address, "IW_WORKER_ID": gid,
            "IW_GPU": self.gpu, "IW_ROLLOUT_LOG": os.path.join(self.root, "_unassigned"),
            "EVAL_OUT": os.path.join(self.root, "workers", "w%s_eval" % gid),
        })
        fh = open(os.path.join(self.root, "workers", "w%s.log" % gid), "a")
        self.procs[gid] = subprocess.Popen(["bash", os.path.join(self.repo, WORKER_SCRIPT)],
                                           env=env, stdout=fh, stderr=subprocess.STDOUT,
                                           cwd=self.repo, start_new_session=True)

    def _respawn_dead(self):
        for gid, p in list(self.procs.items()):
            if p.poll() is not None:
                self.log("[online] worker %s exited (code %s) -- respawning" % (gid, p.returncode))
                self._spawn(gid)

    def wait_ready(self, timeout_s=1800.0):
        missing = self.server.wait_workers(list(self.procs), timeout_s)
        if missing:
            raise RuntimeError("workers never connected: %s (see %s/workers/w*.log)"
                               % (missing, self.root))

    def run_iteration(self, it: int):
        """-> (iteration dir, stats dict for THIS rank). Blocks until all ranks finished."""
        self._respawn_dead()
        d = os.path.join(self.root, "iter_%04d" % it)
        os.makedirs(os.path.join(d, "_done"), exist_ok=True)
        t0 = time.time()
        n0, s0 = self.server.n_decodes, self.server.decode_s
        fin = live = 0
        to = False
        if self.procs:                          # a rank may hold no worker slot
            self.server.open_iteration(it, d, self.quota, probe_workers=self.probe_workers)
            fin, live, to = self.server.wait_iteration(self.timeout_s)
            self.server.pause()
        st = dict(rank=self.rank, finished=fin, live=live, timed_out=bool(to),
                  rollout_s=round(time.time() - t0, 1),
                  decodes=self.server.n_decodes - n0,
                  decode_s=round(self.server.decode_s - s0, 1),
                  max_inflight=self.server.max_inflight,
                  probe_n=self.server.probe_n, probe_succ=self.server.probe_succ)
        with open(os.path.join(d, "_done", "rank%03d.json" % self.rank), "w") as fh:
            json.dump(st, fh)
        while len(os.listdir(os.path.join(d, "_done"))) < self.world:
            time.sleep(3.0)
        # FREEZE the episode set: rank 0 lists this version's episodes once and every
        # rank trains on that list. A late (timed-out) episode can still land in `d`
        # while ranks scan; per-rank scans would then disagree and the samplers hang.
        lst = os.path.join(d, "_episodes.list")
        if self.rank == 0:
            keep = []
            for js in sorted(glob.glob(os.path.join(d, "*", "*.json"))):
                if not os.path.exists(js[:-5] + ".npz"):
                    continue
                try:
                    m = json.load(open(js, encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if int(m.get("version", -1)) == int(it):
                    keep.append(js)
            with open(lst + ".tmp", "w") as fh:
                fh.write("\n".join(keep) + ("\n" if keep else ""))
            os.replace(lst + ".tmp", lst)
        while not os.path.exists(lst):
            time.sleep(2.0)
        return lst, st

    def close(self):
        for p in self.procs.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, 15)
                except OSError:
                    pass
