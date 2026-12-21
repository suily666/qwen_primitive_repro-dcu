"""Rollout logs -> per-decision training samples with a scene-group advantage.

Reads what `rollout_log.RolloutLogger` wrote (one npz + json per episode) and
rebuilds, for every logged replan, the EXACT prompt the deploy decode saw:
the same uint8 images through the same `PromptBuilder.build`, the same
proprio / history / recent-frame stamps. The trainer then re-encodes it with
the sampled verbs teacher-forced (`build_verb_stream`), which is the cached
decode's computation, and re-scores the logged action with `rl.logp`.

ADVANTAGE (doc section 5.2, `A_grp`)
------------------------------------
Group = (task, scene seed): the G sampled replicas of one demo scene.
  R = success - replan_cost * replans
  A = R - mean_group(R)            (no division by the group std)
Groups whose replicas all have the same OUTCOME are dropped: their A is only the
replan-count spread, not a learning signal about success. `rule="bc_succ"`
(the U0 control) keeps every successful episode with A = 1 instead.

Decisions with n0 == -2 (executor aborted, nothing ran) are dropped.

PER-DECISION PROGRESS (`rule="ppo_phi"`, online RL v2)
-----------------------------------------------------
The episode json carries phi[t] = expert-referenced task progress at decision t
(imagewam.rl.progress; sim-only, never a policy input) and phi_end. Per decision
  delta_t = phi[t+1] - phi[t]                       (t < T-1)
  delta_T-1 = phi_end - phi[T-1] + (1 - phi_end if success else 0)
so a success sums to 1 and a failure to the progress it kept. Baseline b_t = mean
delta of this iteration's decisions of the same task in the same phi bin (quarters;
the task mean when a bin has < 8): A_t = (delta_t - b_t) / std, clipped to +-5.
A decision that loses progress (drop, knock-over) is negative, a looping decision
gets -b (small), the one that grasps / places gets the credit. No phi reference
(expert failed) -> phi = 0 throughout, i.e. only the terminal success counts.
Every group is kept (the per-decision signal does not need a mixed outcome).
Failed episodes are truncated after `noprog_cap` consecutive no-progress decisions
(|delta| < 0.01): the replan-cap loop is not data. Items carry a weight so each
EPISODE weighs the same in the loss (mean weight 1), not each decision.
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np
import torch

from .logp import N0_ABORTED


def scan_episodes(roots):
    """-> list of episode metadata dicts (with `_npz`), from one or more roots."""
    if isinstance(roots, str):
        roots = [r for r in roots.split(",") if r]
    eps = []
    for r in roots:
        # a `.list` file names the episode jsons explicitly (online RL: one frozen
        # set per iteration, identical on every rank)
        if r.endswith(".list"):
            with open(r, encoding="utf-8") as fh:
                cands = [ln.strip() for ln in fh if ln.strip()]
        else:
            cands = sorted(glob.glob(os.path.join(r, "*", "*.json")))
        for js in cands:
            npz = js[:-5] + ".npz"
            if not os.path.exists(npz):
                continue
            with open(js, encoding="utf-8") as fh:
                m = json.load(fh)
            m["_npz"] = npz
            eps.append(m)
    return eps


def _phi_series(m):
    T = int(m["n_decisions"])
    ph = m.get("phi") or []
    ok = len(ph) == T and all(x is not None for x in ph) and m.get("phi_end") is not None
    if not ok:
        return np.zeros(T), 0.0, False
    return np.asarray(ph, float), float(m["phi_end"]), True


def phi_advantages(eps, *, noprog_cap=6, eps_prog=0.01):
    """rule ppo_phi -> (kept episodes with per-decision `adv_t` / `w_t`, stats)."""
    rows = []                                     # (episode i, t, task, phi_t, delta_t)
    keep_t, n_ref, phi_end_s, phi_end_f = {}, 0, [], []
    for i, m in enumerate(eps):
        ph, pe, ok = _phi_series(m)
        n_ref += int(ok)
        succ = bool(m["success"])
        if ok:
            (phi_end_s if succ else phi_end_f).append(pe)
        T = len(ph)
        if not ok:
            # no shaping (no reference, or TCP-only reference): the episode outcome,
            # spread evenly over its decisions; baselined in its own (task, noref) bin
            delta = np.full(T, (1.0 if succ else 0.0) / max(1, T))
            keep_t[i] = np.ones(T, bool)
            for t in range(T):
                rows.append((i, t, m["task"], None, float(delta[t])))
            continue
        nxt = np.append(ph[1:], pe)
        delta = nxt - ph
        if succ:
            delta[-1] += 1.0 - pe
        keep = np.ones(T, bool)
        if not succ:
            run = 0
            for t in range(T):
                run = run + 1 if abs(delta[t]) < eps_prog else 0
                if run > noprog_cap:
                    keep[t] = False
        keep_t[i] = keep
        for t in range(T):
            if keep[t]:
                rows.append((i, t, m["task"], float(ph[t]), float(delta[t])))
    # baseline: mean delta per (task, phi quarter), task mean when the bin is thin
    def _bin(task, p):
        return (task, "noref") if p is None else (task, min(3, int(max(p, 0.0) * 4)))

    by_bin, by_task = defaultdict(list), defaultdict(list)
    for i, t, task, p, d in rows:
        by_bin[_bin(task, p)].append(d)
        if p is not None:
            by_task[task].append(d)
    adv = {}
    for i, t, task, p, d in rows:
        b = by_bin[_bin(task, p)]
        if p is None:
            base = np.mean(b)
        else:
            base = np.mean(b) if len(b) >= 8 else np.mean(by_task[task])
        adv[(i, t)] = d - base
    vals = np.asarray(list(adv.values()), float)
    sd = float(vals.std()) if len(vals) > 1 else 1.0
    sd = sd if sd > 1e-6 else 1.0
    n_items = len(rows)
    n_ep = sum(1 for k in keep_t.values() if k.any())
    kept = []
    for i, m in enumerate(eps):
        keep = keep_t[i]
        nk = int(keep.sum())
        if nk == 0:
            continue
        a = [float(np.clip(adv[(i, t)] / sd, -5, 5)) if keep[t] else 0.0 for t in range(len(keep))]
        w = [(n_items / max(1, n_ep)) / nk if keep[t] else 0.0 for t in range(len(keep))]
        kept.append(dict(m, adv=0.0, adv_t=a, w_t=w))
    dl = np.asarray([r[4] for r in rows if r[3] is not None], float)
    groups = defaultdict(list)
    for m in eps:
        groups[(m["task"], int(m["seed"]))].append(bool(m["success"]))
    n_mixed = sum(1 for g in groups.values() if 0 < sum(g) < len(g))
    stats = {"episodes": len(eps), "groups": len(groups), "mixed_groups": n_mixed,
             "mixed_share": n_mixed / max(1, len(groups)),
             "success_rate": float(np.mean([m["success"] for m in eps])) if eps else float("nan"),
             "kept_episodes": len(kept), "phi_ref_share": n_ref / max(1, len(eps)),
             "phi_end_succ": float(np.mean(phi_end_s)) if phi_end_s else float("nan"),
             "phi_end_fail": float(np.mean(phi_end_f)) if phi_end_f else float("nan"),
             "delta_pos": float((dl > eps_prog).mean()) if len(dl) else 0.0,
             "delta_neg": float((dl < -eps_prog).mean()) if len(dl) else 0.0,
             "adv_sd": sd, "truncated": int(sum((~k).sum() for k in keep_t.values())),
             "per_task_mixed": {}}
    return kept, stats


def group_advantages(eps, *, rule="ppo", replan_cost=0.005):
    """-> (kept episodes with `adv` set, stats dict)."""
    if rule == "ppo_phi":
        return phi_advantages(eps)
    groups = defaultdict(list)
    for m in eps:
        groups[(m["task"], int(m["seed"]))].append(m)
    kept, n_mixed, n_groups = [], 0, 0
    per_task = defaultdict(lambda: [0, 0])          # task -> [mixed groups, groups]
    for (task, _seed), g in groups.items():
        n_groups += 1
        succ = [bool(m["success"]) for m in g]
        mixed = len(g) >= 2 and 0 < sum(succ) < len(g)
        per_task[task][1] += 1
        if mixed:
            n_mixed += 1
            per_task[task][0] += 1
        if rule == "bc_succ":
            for m in g:
                if m["success"]:
                    kept.append(dict(m, adv=1.0))
            continue
        if not mixed:
            continue
        R = np.array([float(m["success"]) - replan_cost * int(m.get("replans", m["n_decisions"]))
                      for m in g])
        A = R - R.mean()
        for m, a in zip(g, A):
            kept.append(dict(m, adv=float(a)))
    stats = {"episodes": len(eps), "groups": n_groups, "mixed_groups": n_mixed,
             "mixed_share": n_mixed / max(1, n_groups),
             "success_rate": float(np.mean([m["success"] for m in eps])) if eps else float("nan"),
             "kept_episodes": len(kept),
             "per_task_mixed": {t: v[0] / max(1, v[1]) for t, v in sorted(per_task.items())}}
    return kept, stats


class RolloutDataset(torch.utils.data.Dataset):
    """One item = one logged replan decision of a kept episode."""

    def __init__(self, roots, pb, *, rule="ppo", replan_cost=0.005, log=print):
        self.pb = pb
        eps = scan_episodes(roots)
        if not eps:
            raise SystemExit("no rollout episodes under %s" % roots)
        noise = {m["sample"]["slot_noise"] for m in eps}
        if len(noise) != 1:
            raise SystemExit("rollouts mix slot_noise settings %s" % sorted(noise))
        self.slot_noise = noise.pop()
        ids = {tuple(m["sample"].get("verb_eps_ids", ())) for m in eps
               if float(m["sample"].get("verb_eps", 0)) > 0}
        if len(ids) > 1:
            raise SystemExit("rollouts mix verb_eps_ids %s" % sorted(ids))
        self.verb_eps_ids = list(ids.pop()) if ids else []
        #: [n_items, 2] (verb, slot) behaviour log pi recomputed by the trainer itself
        #: (fp32), replacing the logged bf16 values; set by the trainer, None = logged
        self.old_override = None
        #: [n_items] bool, set by the trainer: decisions whose recomputed pi_old is far
        #: from the logged deploy value. Their action was not drawn from the pi_old the
        #: ratio uses, and slot grad ~ (z - mu) / sigma^2 explodes on them -> adv 0.
        self.drop = None
        #: appearance augmentation (an `AppearanceAugmentation`) for the consistency
        #: term, set by the trainer AFTER the pi_old recompute: each item then also
        #: carries `prompt_aug`, the same decision on augmented pixels. The PPO
        #: ratio never reads it -- the action was sampled from the raw observation.
        self.appearance = None
        bad = [m["_npz"] for m in eps if float(m["sample"].get("verb_minp", 0)) != 0.0]
        if bad:
            raise SystemExit("%d episodes were sampled with verb_minp > 0 (e.g. %s); their "
                             "log pi cannot be re-scored" % (len(bad), bad[0]))
        kept, self.stats = group_advantages(eps, rule=rule, replan_cost=replan_cost)
        self.episodes = kept
        self.items = []
        for i, m in enumerate(kept):
            with np.load(m["_npz"]) as z:
                n0 = z["n0"]
            for t in range(int(m["n_decisions"])):
                if "w_t" in m and m["w_t"][t] <= 0:
                    continue                       # truncated replan-cap loop
                if int(n0[t]) != N0_ABORTED:
                    self.items.append((i, t))
        log("[rl-data] %d episodes, %d scene groups, %.1f%% mixed outcome, SR %.1f%% -> "
            "%d episodes / %d decisions kept (rule %s, replan cost %g, slot noise %s)"
            % (self.stats["episodes"], self.stats["groups"], 100 * self.stats["mixed_share"],
               100 * self.stats["success_rate"], len(kept), len(self.items), rule, replan_cost,
               self.slot_noise))
        if rule == "ppo_phi":
            s = self.stats
            log("[rl-data] phi: reference on %.1f%% of episodes; phi_end succ %.2f / fail %.2f; "
                "decisions with progress +%.1f%% / lost %.1f%%; adv sd %.3f; %d loop decisions "
                "truncated" % (100 * s["phi_ref_share"], s["phi_end_succ"], s["phi_end_fail"],
                               100 * s["delta_pos"], 100 * s["delta_neg"], s["adv_sd"],
                               s["truncated"]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        from PIL import Image
        i, t = self.items[idx]
        m = self.episodes[i]
        with np.load(m["_npz"]) as z:
            imgs = [Image.fromarray(z["t%d_img%d" % (t, j)]) for j in range(int(m["n_images"]))]
            row = {k: z[k][t] for k in ("n0", "proprio", "history", "recent_dt_index",
                                        "recent_valid", "verb_id", "slots", "slot_type",
                                        "logp_verb", "logp_slot")}
        lay = self.pb.build(imgs, task=str(m["instruction"]))
        lay_aug = None
        if self.appearance is not None:
            lay_aug = self.pb.build(self._augment(imgs, row["recent_valid"]),
                                    task=str(m["instruction"]))
        s = m["sample"]
        lv_old, ls_old = float(row["logp_verb"]), float(row["logp_slot"])
        if self.old_override is not None:
            lv_old, ls_old = (float(x) for x in self.old_override[idx])
        out = {
            "prompt": lay,
            "recent_dt_index": torch.from_numpy(np.asarray(row["recent_dt_index"], np.int64)),
            "recent_valid": torch.from_numpy(np.asarray(row["recent_valid"], bool)),
            "rl_proprio": torch.from_numpy(np.asarray(row["proprio"], np.float32)),
            "rl_history": torch.from_numpy(np.asarray(row["history"], np.int64)),
            "rl_verb_id": torch.from_numpy(np.asarray(row["verb_id"], np.int64)),
            "rl_slots": torch.from_numpy(np.asarray(row["slots"], np.float32)),
            "rl_slot_type": torch.from_numpy(np.asarray(row["slot_type"], np.int64)),
            "rl_n0": int(row["n0"]),
            "rl_logp_verb_old": lv_old,
            "rl_logp_slot_old": ls_old,
            "rl_logp_verb_logged": float(row["logp_verb"]),
            "rl_logp_slot_logged": float(row["logp_slot"]),
            "rl_verb_eps": float(s.get("verb_eps", 0.0)),
            "rl_adv": 0.0 if self.drop is not None and self.drop[idx] else float(
                m["adv_t"][t] if "adv_t" in m else m["adv"]),
            "rl_w": float(m["w_t"][t]) if "w_t" in m else 1.0,
            "rl_temp": float(s["verb_temp"]),
            "rl_slot_scale": float(s["slot_scale"]),
        }
        if lay_aug is not None:
            out["prompt_aug"] = lay_aug
        return out

    def _augment(self, imgs, recent_valid):
        """[current views..., recent frames...] PIL -> the same list, appearance-augmented
        with the training pipeline's convention (`apply_appearance_augmentation`): one
        gate, one draw per camera view, the recent frames FOLLOW the head view's draw.
        Empty recent slots keep their raw pixels (what deploy fed)."""
        from PIL import Image
        valid = np.asarray(recent_valid, bool).reshape(-1)
        n_rec = int(valid.shape[0])
        n_view = len(imgs) - n_rec
        if n_view < 1:
            raise ValueError("rollout decision has %d images but %d recent slots"
                             % (len(imgs), n_rec))

        def t(im):
            return torch.from_numpy(np.asarray(im, np.uint8).copy()).permute(2, 0, 1).float() / 255.0

        def u8(x):
            return Image.fromarray((x.clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).numpy())

        views = [t(im).unsqueeze(0) for im in imgs[:n_view]]                # [T=1,C,H,W]
        followers = {}
        if n_rec:
            followers = {0: [torch.stack([t(im) for im in imgs[n_view:]])]}  # [K,C,h,w]
        views, followed = self.appearance.augment_views_with_followers(views, followers)
        out = [u8(v[0]) for v in views]
        if n_rec:
            rec = followed[0] if followed else followers[0][0]
            for k in range(n_rec):
                out.append(u8(rec[k]) if valid[k] else imgs[n_view + k])
        return out


def rl_to_device(batch, dev, bop: int):
    """Collated rollout batch -> the tensors `PrimitiveTrainStep._rl_term` reads."""
    from ..datasets.lerobot.primitive_prompt import build_verb_stream
    lay = batch["prompt"].to(dev)
    out = {k[len("rl_"):]: v.to(dev) for k, v in batch.items() if k.startswith("rl_")}
    out["proprio"] = out["proprio"].float()
    out["slots"] = out["slots"].float()
    # deploy decodes with every slot live (deploy_policy._plan): same mask here, or
    # the tower attends over a different set of slot tokens than the one sampled from
    out["slot_mask"] = torch.ones_like(out["slot_type"], dtype=torch.bool)
    out["verb_positions"] = lay.verb_positions
    out["proprio_positions"] = lay.proprio_positions
    out["history_positions"] = lay.history_positions
    out["attention_mask"] = lay.attention_mask
    out["verb_input_ids"] = build_verb_stream(out["verb_id"], int(bop))
    out["lm_kwargs"] = lay.lm_kwargs(recent_dt_index=batch["recent_dt_index"].to(dev),
                                     recent_valid=batch["recent_valid"].to(dev))
    if "prompt_aug" in batch:
        la = batch["prompt_aug"].to(dev)
        # appearance ops keep every image's size, so the token layout must be
        # identical: the aug branch reuses the raw positions / mask
        if not (torch.equal(la.attention_mask, lay.attention_mask)
                and torch.equal(la.verb_positions, lay.verb_positions)):
            raise RuntimeError("augmented prompt layout differs from the raw one")
        out["lm_kwargs_aug"] = la.lm_kwargs(recent_dt_index=batch["recent_dt_index"].to(dev),
                                            recent_valid=batch["recent_valid"].to(dev))
    return out
