"""Observation augmentation of ONLINE-RL rollouts: paste, then c2r appearance.

Clean2random-admissible (docs: robotwin-clean2random-protocol): the sim scene is the
recorded demo scene, untouched; only the pixels the POLICY sees change, built from
clean data only. The rollout log stores the augmented pixels (they are what the
action was sampled from), so the trainer's pi_old recompute sees the same input.

  * paste: `RoboTwinPaste` with the TRAINING plan of this demo episode (cut-outs of
    other tasks' clean episodes; placements avoid that episode's arm sweep), on the
    head view and its recent frames;
  * c2r: the `c2r` appearance preset (same construction as the trainer's
    `build_primitive_appearance`), one draw per camera view, recent frames follow
    the head view's draw; applied AFTER the paste, like the training pipeline.

Both are decided and drawn ONCE PER EPISODE and held for every decision: a randomized
scene keeps its look for the whole episode, and a distractor that blinks between
replans would be motion the policy could read. The c2r draw is held by re-seeding the
global torch RNG inside `fork_rng` (the preset draws from the global RNG) with the
episode's seed at every decision.
"""

from __future__ import annotations

import json
import random

import numpy as np
import torch

CLEAN_PER_TASK = 550          # merged release: task t's clean episodes are t*550 + [0, 50)


def build_c2r(ref_h=192, noise="per_frame"):
    from imagewam.datasets.transforms.appearance import AppearanceAugmentation, preset_kwargs
    kw = preset_kwargs("c2r")
    kw["p"] = 1.0                                      # gated per EPISODE here
    if float(ref_h) > 0 and kw.get("blur"):
        b = dict(kw["blur"])
        b["ref_h"] = int(ref_h)
        kw["blur"] = b
    n = dict(kw.get("gaussian_noise") or {})
    n["per_frame"] = str(noise) == "per_frame"
    kw["gaussian_noise"] = n
    aug = AppearanceAugmentation(**kw)
    if "std" not in aug.config().get("gaussian_noise", {}):
        raise SystemExit("c2r built without gaussian_noise.std")
    return aug


class RolloutAug:
    def __init__(self, *, task, seeds_file, paste_plan="", paste_p=0.0, c2r_p=0.0):
        self.paste_p, self.c2r_p = float(paste_p), float(c2r_p)
        self.paste = None
        if paste_plan and self.paste_p > 0:
            from imagewam.datasets.lerobot.transforms.robotwin_paste import RoboTwinPaste
            self.paste = RoboTwinPaste(paste_plan, prob=1.0)
        self.c2r = build_c2r() if self.c2r_p > 0 else None
        d = json.load(open(seeds_file, encoding="utf-8"))
        d = d.get("tasks", d)
        tasks = sorted(d)
        if task not in d:
            raise SystemExit("RolloutAug: task %r not in %s" % (task, seeds_file))
        self.task_idx = tasks.index(task)
        v = d[task]
        self.seeds = [int(s) for s in (v["seeds"] if isinstance(v, dict) else v)]   # demo order
        # our lerobot copy orders a task's clean episodes by FILENAME (episode0, 1, 10, ...)
        self.lex = sorted(range(len(self.seeds)), key=lambda i: "episode%d" % i)
        self.items, self.c2r_on, self.c2r_seed = None, False, 0

    def begin(self, scene_seed, replica):
        """Draw this episode's augmentation. -> json-able record of what was drawn."""
        rng = random.Random(int(scene_seed) * 1000003 + int(replica) * 7919 + 17)
        ep = None
        if int(scene_seed) in self.seeds:
            ep = self.task_idx * CLEAN_PER_TASK + self.lex.index(self.seeds.index(int(scene_seed)))
        items = self.paste.plan.get(int(ep)) if (self.paste is not None and ep is not None) else None
        self.items = items if (items and rng.random() < self.paste_p) else None
        self.c2r_on = self.c2r is not None and rng.random() < self.c2r_p
        self.c2r_seed = rng.randrange(2 ** 31 - 1)
        return {"paste": bool(self.items), "paste_n": len(self.items or []), "paste_ep": ep,
                "c2r": bool(self.c2r_on)}

    @property
    def active(self):
        return bool(self.items) or self.c2r_on

    def apply(self, imgs, n_views, recent_valid):
        """PIL list [views..., recent...] -> augmented PIL list (same sizes)."""
        if not self.active:
            return imgs
        from PIL import Image

        def t(im):
            return torch.from_numpy(np.asarray(im, np.uint8).copy()).permute(2, 0, 1).float() / 255.0

        def u8(x):
            return Image.fromarray((x.clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).numpy())

        valid = np.asarray(recent_valid, bool).reshape(-1)
        n_rec = len(imgs) - n_views
        views = [t(im).unsqueeze(0) for im in imgs[:n_views]]            # [1, C, H, W]
        rec = torch.stack([t(im) for im in imgs[n_views:]]) if n_rec else None
        if self.items:
            views[0] = self.paste.paste(views[0], self.items)
            if rec is not None:
                rec = self.paste.paste(rec, self.items)
        if self.c2r_on:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.c2r_seed)
                views, fol = self.c2r.augment_views_with_followers(
                    views, {0: [rec]} if rec is not None else {})
            if rec is not None:
                rec = fol[0] if fol else rec           # followers come back flat
        out = [u8(v[0]) for v in views]
        for k in range(n_rec):
            # an empty recent slot stays what deploy feeds (zeros), as in training
            out.append(u8(rec[k]) if valid[k] else imgs[n_views + k])
        return out
