"""Episode list + state + instructions, read straight out of RobotTwin2.0-Depth.

Exists so RGB, DEPTH and LABELS can come from ONE file at ONE frame index.
The LeRobot path cannot give that: `robotwin2.0` is a third-party export whose
episode numbering does not correspond to the independently collected depth
episodes -- measured frame-count match rate 1.4%, differences up to -186
frames (see `depth_loader.py`). That is why the depth branch currently pays
for a SECOND backbone forward on an unrelated image, with no proprio/history
tokens, and why its representation cannot be used at inference at all.

THREE FACTS WERE MEASURED BEFORE THIS WAS WRITTEN, not assumed -- each one is
a silent relabel of 2500 episodes if it is wrong
(`scripts/action_space/73_depth_hdf5_state_check.py`):

  * ``joint_action/vector`` IS ``observation.state``. Bit-identical at lag 0
    across 10 tasks (mean |d| = 0.00000); ``action`` is the same array at
    lag -1. So substituting it is safe.
  * The frame RATE is the same (T_lerobot / T_hdf5 = 0.993, not 2.0).
    `06_build_primitive_labels.py` warns that the two datasets do not share an
    fps and that a consumer who guesses "will be wrong by exactly 2x" -- that
    warning is about a different pair, and does not apply here.
  * The LeRobot export drops the LAST frame (T_hdf5 = T_lerobot + 1, exactly,
    every task), because ``action = state[t+1]`` needs a successor. Truncating
    by default keeps a rebuild comparable to v9: the only thing that changes
    is WHICH episodes, not how long they are.

INSTRUCTIONS live in ``instructions/episode{N}.json`` as a POOL -- ``seen``
and ``unseen``, 100 paraphrases each -- rather than one string. The pool is
instance-specific in the same way LeRobot's single string is (it names the
sampled objects), so the language conditioning is preserved in kind even
though the exact strings differ: the two collection runs each drew their own
descriptions of the same scene ("pink toycar" vs "pink toycar with white
bumper"). Verified on the one episode where the two datasets provably
coincide -- episode 0, which both runs reach by starting their
retry-until-success loop at seed 0.

`unseen` is NOT used: it is the held-out language split, and quietly training
on it would destroy the only language-generalisation measurement available.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

DEFAULT_ROOT = "/cluster/scratch/users/xuzhihua/datasets/RobotTwin2.0-Depth"
DEFAULT_SPLIT = "aloha-agilex_clean_50"


class RoboTwinDepthSource:
    """Presents the same three things `06_build_primitive_labels.py` needs from
    a LeRobot dataset: an `info`-like dict, an episode list, and `load_state`."""

    def __init__(self, root=DEFAULT_ROOT, split=DEFAULT_SPLIT, fps=50.0,
                 episodes_per_task=None):
        self.root, self.split, self.fps = str(root), str(split), float(fps)
        self.tasks = sorted(
            d for d in os.listdir(self.root)
            if os.path.isdir(os.path.join(self.root, d, self.split, "data")))
        if not self.tasks:
            raise FileNotFoundError(
                "no <task>/%s/data under %r" % (self.split, self.root))
        self._eps = {t: self._episode_ids(t) for t in self.tasks}
        counts = {t: len(v) for t, v in self._eps.items()}
        # A FIXED period, so a global episode_index is stable and reversible.
        # Deriving it from the max rather than assuming 50 keeps this working
        # on aloha-agilex_xera_500 without an edit; asserting uniformity keeps
        # a short task from silently shifting every index after it.
        self.period = int(episodes_per_task or max(counts.values()))
        odd = {t: n for t, n in counts.items() if n != self.period}
        if odd:
            raise ValueError(
                "episodes per task are not uniform (period %d); offenders: %s. "
                "A global index is only reversible when they are -- pass "
                "episodes_per_task explicitly if this is intended."
                % (self.period, dict(list(odd.items())[:5])))

    # ── enumeration ──────────────────────────────────────────────────────────
    def _episode_ids(self, task):
        d = os.path.join(self.root, task, self.split, "data")
        ids = []
        for name in os.listdir(d):
            m = re.fullmatch(r"episode(\d+)\.hdf5", name)
            if m:
                ids.append(int(m.group(1)))
        return sorted(ids)

    def global_index(self, task_idx, local):
        return int(task_idx) * self.period + int(local)

    def locate(self, episode_index):
        """global index -> (task name, local episode id). The inverse of
        `global_index`, so a label record can be traced back to its file."""
        ti, local = divmod(int(episode_index), self.period)
        if not 0 <= ti < len(self.tasks):
            raise IndexError("episode_index %d is outside %d tasks x %d"
                             % (episode_index, len(self.tasks), self.period))
        return self.tasks[ti], local

    def info(self):
        return {"fps": self.fps, "source": "robotwin_hdf5",
                "root": self.root, "split": self.split,
                "n_tasks": len(self.tasks), "episodes_per_task": self.period}

    def episodes(self):
        """The `meta/episodes.jsonl`-shaped list `06`'s main loop iterates."""
        out = []
        for ti, task in enumerate(self.tasks):
            for local in self._eps[task]:
                gi = self.global_index(ti, local)
                out.append({"episode_index": gi, "task_slug": task,
                            "local_episode": local, "task_index": ti})
        return out

    # ── payload ──────────────────────────────────────────────────────────────
    def _path(self, task, local):
        return os.path.join(self.root, task, self.split, "data",
                            "episode%d.hdf5" % int(local))

    def load_state(self, episode_index, keep_last_frame=False):
        """-> (T, 14) float64, the same quantity as LeRobot's observation.state."""
        import h5py
        task, local = self.locate(episode_index)
        with h5py.File(self._path(task, local), "r") as f:
            st = np.asarray(f["joint_action/vector"], dtype=np.float64)
        return st if keep_last_frame else st[:-1]

    def instructions(self, episode_index, split="seen"):
        """-> list[str]. Empty when the file is absent, which is a data problem
        worth surfacing rather than papering over with a task-generic string."""
        task, local = self.locate(episode_index)
        p = os.path.join(self.root, task, self.split, "instructions",
                         "episode%d.json" % int(local))
        if not os.path.exists(p):
            return []
        with open(p, "r", encoding="utf-8") as fh:
            j = json.load(fh)
        pool = j.get(split) or []
        return [s for s in pool if isinstance(s, str) and s.strip()]

    def pick_instruction(self, episode_index, rng=None):
        """One `seen` paraphrase, chosen deterministically from the episode
        index so a rebuild reproduces the same labels."""
        pool = self.instructions(episode_index, "seen")
        if not pool:
            return None
        r = rng if rng is not None else np.random.default_rng(0xC0FFEE + int(episode_index))
        return str(pool[int(r.integers(0, len(pool)))])
