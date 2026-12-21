"""Per-episode rollout log: every input `decode()` read, what it sampled, its log pi.

One episode = two files under <root>/<task>/:

  <task>_s<seed>_r<replica>.npz   decision t's images as `t{t}_img{j}` (uint8 HxWx3,
                                  exactly the arrays handed to PromptBuilder.build,
                                  so the re-encoded prompt is bit-identical), plus
                                  stacked per-decision arrays (see FIELDS)
  <task>_s<seed>_r<replica>.json  episode metadata and the outcome

Written ONCE, at episode end (the outcome is only known then), atomically
(tmp + rename), so a worker killed mid-episode leaves nothing half-written and
the manager's re-run of that seed simply writes the file. One file pair per
episode rather than per decision: CephFS does badly with many small files.

The schema is the robot-agnostic contract of doc section 6: the Piper server
writes the same files (`env: "piper"`), and `rollout_dataset` reads both.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

#: stacked per-decision arrays (name -> dtype)
FIELDS = {
    "replan": np.int32, "n0": np.int32,
    "proprio": np.float32, "history": np.int64,
    "recent_dt_index": np.int64, "recent_valid": np.bool_,
    "verb_id": np.int64, "slots": np.float32, "slots_mean": np.float32,
    "slot_type": np.int64,
    "logp_verb": np.float32, "logp_slot": np.float32,
}


class RolloutLogger:
    def __init__(self, root: str, env: str = "robotwin", meta: dict | None = None):
        self.root = str(root)
        self.env = str(env)
        self.meta = dict(meta or {})
        self._ep = None

    def begin(self):
        """Start a fresh episode buffer; an unfinished previous one is dropped."""
        self._ep = {"dec": [], "instruction": None, "t0": time.time()}

    def add(self, *, images, instruction, **arrays):
        """One decision. `images`: list of uint8 HxWx3 arrays in prompt order."""
        if self._ep is None:
            self.begin()
        miss = [k for k in FIELDS if k not in arrays]
        if miss:
            raise KeyError("rollout decision is missing %s" % miss)
        if self._ep["instruction"] is None:
            self._ep["instruction"] = str(instruction)
        elif str(instruction) != self._ep["instruction"]:
            raise ValueError("the instruction changed inside one episode")
        rec = {k: np.asarray(arrays[k], dtype=FIELDS[k]) for k in FIELDS}
        rec["images"] = [np.ascontiguousarray(np.asarray(im, dtype=np.uint8)) for im in images]
        self._ep["dec"].append(rec)

    def finalize(self, *, task: str, seed: int, replica: int, success: bool, **extra):
        """Write the episode. Returns the npz path, or None for an empty episode."""
        ep, self._ep = self._ep, None
        if ep is None or not ep["dec"]:
            return None
        d = os.path.join(self.root, str(task))
        os.makedirs(d, exist_ok=True)
        stem = os.path.join(d, "%s_s%d_r%d" % (task, int(seed), int(replica)))
        arrs = {}
        for t, rec in enumerate(ep["dec"]):
            for j, im in enumerate(rec["images"]):
                arrs["t%d_img%d" % (t, j)] = im
        for k in FIELDS:
            arrs[k] = np.stack([rec[k] for rec in ep["dec"]])
        tmp = stem + ".npz.tmp"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrs)
        os.replace(tmp, stem + ".npz")
        meta = dict(self.meta, env=self.env, task=str(task), seed=int(seed),
                    replica=int(replica), success=bool(success),
                    instruction=ep["instruction"], n_decisions=len(ep["dec"]),
                    n_images=len(ep["dec"][0]["images"]),
                    wall_s=round(time.time() - ep["t0"], 1), **extra)
        with open(stem + ".json.tmp", "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        os.replace(stem + ".json.tmp", stem + ".json")
        return stem + ".npz"
