"""One training step of the primitive policy, as an nn.Module.

TWO REASONS THIS IS A MODULE AND NOT A FUNCTION IN THE TRAINING SCRIPT
----------------------------------------------------------------------
1. DDP synchronises gradients from hooks that its own ``forward`` arms.  The
   policy's real work is split across ``encode`` and K calls to ``denoise`` --
   calling those directly on a ``DistributedDataParallel`` bypasses the
   bookkeeping and the gradients silently stop being averaged across ranks.
   Wrapping the whole step in one ``forward`` is what makes DDP correct here.
2. The objective (flow / l2 / gauss, K_repeat, the loss weights) is the thing
   most likely to drift between the ablation harness and the real trainer.
   There is one copy, and both import it.

DTYPE POLICY
------------
The parameters are fp32 and the forward runs under autocast.  Casting the whole
policy to bf16 -- which is what the smoke script did -- loses updates outright:
a Linear(1024, 1024) weight has rms 0.031, bf16's resolution there is ~1.2e-4,
and an AdamW step at lr 1e-4 is ~1e-4, so **31.7% of updates round away**
(measured).  The log-sigma is worse: it sits near -1.0 where the resolution is
~0.004, and it never moved at all.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ...datasets.lerobot.primitive_action import SLOT_CHUNK, SLOT_WAYPOINT
from .primitive_heads import (
    PrimitiveLossWeights, anchor_bin_loss, anchor_bin_target, anchor_loss,
    depth_patch_loss, slot_flow_loss, verb_ce_loss,
)
from ..teachers.distill_teachers import (  # noqa: E402  (kept beside the losses it pairs with)
    distill_losses,
)


class PrimitiveTrainStep(nn.Module):
    def __init__(self, policy, spec, objective: str = "gauss", k_repeat: int = 8,
                 timestep_dist: str = "beta", weights: PrimitiveLossWeights | None = None,
                 anchor_rope: bool = False, grid_origin=(0, 0, 0),
                 use_proprio: bool = True, num_train_timesteps: int = 1000,
                 verb_class_weight=None, kin=None, teachers=None,
                 flow_pad_zero: bool = False):
        """The depth term is computed IFF `policy.depth_tower` exists AND the
        batch carries `depth`/`depth_valid` -- both conditions absent is the
        default (no `depth_tower_cfg` at policy build time, no `--depth-root`
        at the training script), so this class costs nothing extra for
        RGB-only runs. See DepthTower / docs/primitive_depth_branch_design_20260914.md.

        The depth sample is a DIFFERENT image than the primitive batch's own
        frame -- it comes straight from RobotTwin2.0-Depth (whose own RGB and
        depth are trivially aligned, same file, same frame index), not from
        the robotwin2.0 LeRobot dataset the primitive batch was built from (an
        earlier version tried to join the two by episode/frame index; that
        join was verified wrong at scale -- see depth_loader.py). That means
        the depth term needs its OWN `encode()` call (`batch["depth_lm_kwargs"]`
        etc., built by `depth_loader.build_depth_batch`), i.e. a SECOND
        backbone forward pass per step when the depth branch is on -- not
        free, unlike everything else this class computes off the one shared
        `enc`.
        """
        super().__init__()
        self.policy = policy
        # v9: optional per-verb loss weight (see verb_ce_loss); not persisted,
        # it is a training-time choice, not part of the model.
        self.register_buffer(
            "verb_class_weight",
            None if verb_class_weight is None
            else torch.as_tensor(verb_class_weight, dtype=torch.float32),
            persistent=False)
        self.spec = spec
        self.objective = str(objective)
        self.flow_pad_zero = bool(flow_pad_zero)
        self.k_repeat = int(k_repeat)
        self.timestep_dist = str(timestep_dist)
        self.w = weights or PrimitiveLossWeights()
        self.anchor_rope = bool(anchor_rope)
        self.grid_origin = tuple(grid_origin)
        self.use_proprio = bool(use_proprio)
        self.T = int(num_train_timesteps)
        # Forward kinematics, read ONLY by the action-chunk ablations' metric.
        # A chunk target is joint radians, and radians cannot be compared with
        # the waypoint runs' millimetres -- FK of the chunk's terminal row puts
        # the two representations back on one axis, which is the entire point
        # of running them against each other. None on a waypoint run.
        self.kin = kin
        # Frozen teachers for the distillation term, held as a PLAIN
        # attribute (object.__setattr__ past nn.Module registration) so
        # their ~5.2 GB of weights never enter this module's parameters,
        # the optimiser, a checkpoint, or DDP's gradient buckets. They
        # carry no gradients and must not look like they might.
        object.__setattr__(self, "teachers", teachers)
        # VGGT-Omega's own loss for the trainable geo stream (geo_recon_loss);
        # set by the trainer, plain attribute for the same reason as above.
        object.__setattr__(self, "recon_loss", None)
        # LingBot align teachers (lingbot_align_teachers.py); set by the trainer,
        # plain attribute for the same reason as `teachers`.
        object.__setattr__(self, "align_teachers", None)
        #: fraction of training done, for the official loss's intrinsics
        #: warm-up; the trainer updates it every step
        self.recon_progress = 0.0
        #: RL on rollout logs (imagewam.rl; docs/rl_primitive_cot_plan_20261012_zh.md).
        #: None = off. Set by the trainer: {rule, clip, coef, slot_noise}. A batch
        #: carrying `rl` then adds the policy-gradient term in the SAME forward,
        #: which is what keeps DDP / ZeRO gradient sync correct (see module doc).
        self.rl_cfg = None
        #: --obs-mask-p (docs: CoT-latent bottleneck). Per training sample, with
        #: this probability the ACTION path (proprio + verb rows, tower context)
        #: cannot read the images or the history -- only text, proprio and the
        #: latents, which still see the images. 0 = off (default, bit-identical).
        self.obs_mask_p = 0.0
        #: weight of the masked samples' slot (mean) term; sigma is calibrated
        #: on the unmasked samples only, so the deploy/RL scale is unaffected
        self.obs_mask_slot_w = 1.0

    def _timestep(self, B, device):
        """-> (integer timestep, sigma derived FROM IT).

        Derived, not the continuous draw: the tower embeds the integer, so
        interpolating with a slightly different sigma would train it against a
        conditioning signal that does not match its own input.
        """
        if self.timestep_dist == "beta":
            u = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(device)
        else:
            u = torch.rand(B, device=device)
        t = (u * self.T).long().clamp(0, self.T - 1)
        return t, (t.float() / self.T).view(B, 1, 1, 1, 1)

    def forward(self, batch: dict):
        """-> (loss, parts, aux). `batch` holds prompt tensors + prim_* targets."""
        p = self.policy
        slots = batch["slots"]
        B = slots.shape[0]
        dev = slots.device

        # SAME-FRAME depth: the batch carries `depth` but no depth prompt of
        # its own, which means the depth belongs to the observation this
        # sample is already looking at (RobotTwin2.0-Depth via
        # `robotwin_depth_dataset`). Then the depth tower reads the ACTION
        # encode's K/V and the second backbone forward disappears -- along
        # with the prompt-geometry mismatch that forward introduced, since it
        # carried no proprio, history or verb tokens.
        same_frame_depth = (p.depth_tower is not None and "depth" in batch
                            and "depth_lm_kwargs" not in batch)
        geo_views = None
        if getattr(p, "geo", None) is not None:
            # RAISE-not-skip, same rule as the distillation branches below.
            if "views_rgb01" not in batch:
                raise KeyError(
                    "the policy has a geo stream but the batch has no `views_rgb01`; "
                    "`to_device` adds it only when WANT_VIEWS_RGB is set and the "
                    "dataset kept the views (PrimitiveVideoDataset.keep_views_rgb)")
            geo_views = batch["views_rgb01"]
        om = None
        if self.obs_mask_p > 0 and p.training and torch.is_grad_enabled():
            om = torch.rand(B, device=dev) < float(self.obs_mask_p)
            if not bool(om.any()):
                om = None
        enc = p.encode(
            obs_mask=om,
            geo_views01=geo_views,
            want_depth_ctx=same_frame_depth,
            verb_positions=batch["verb_positions"],
            attention_mask=batch["attention_mask"],
            proprio=batch["proprio"] if self.use_proprio else None,
            proprio_positions=batch["proprio_positions"],
            history=batch.get("history"),
            history_positions=batch.get("history_positions"),
            verb_input_ids=batch["verb_input_ids"],
            lm_kwargs=batch["lm_kwargs"],
            cot_group=batch.get("cot_group"),
        )

        # Per-slot loss apportionment. Present on every batch (ones on the
        # waypoint path, where mask * 1.0 is bit-identical to mask) and
        # meaningful only under a chunk head, where it stops the tail-repeat
        # padding from owning the objective -- see action_chunk.pad_weights.
        sw = batch.get("slot_weight")
        direct = self.objective in ("l2", "gauss")
        if om is not None and not direct:
            raise ValueError("--obs-mask-p is wired for the gauss / l2 objectives")
        om_log = None
        if om is not None:
            mu = p.regress_slots(enc, batch["slot_type"], batch["slot_mask"],
                                 anchor=batch["anchor"], anchor_rope=self.anchor_rope,
                                 grid_origin=self.grid_origin)
            sm = batch["slot_mask"]
            shp = (B,) + (1,) * (sm.dim() - 1)
            keep = ~om
            # slot_flow_loss averages per-sample terms over B, so the two halves
            # add back to the unmasked loss exactly when the weight is 1.
            m_keep = slot_flow_loss(mu.float(), slots, sm & keep.view(shp), slot_weight=sw)
            m_om = slot_flow_loss(mu.float(), slots, sm & om.view(shp), slot_weight=sw)
            mean_term = m_keep + float(self.obs_mask_slot_w) * m_om
            if self.objective == "gauss":
                n_keep = int(keep.sum())
                sig_term = p.slot_gauss.nll(mu.detach().float(), slots, batch["slot_type"],
                                            sm & keep.view(shp), slot_weight=sw
                                            ) * (B / max(1, n_keep))
            else:
                sig_term = torch.zeros((), device=dev)
            slot_term = mean_term + sig_term
            om_log = (m_om.detach() * B / int(om.sum()), int(om.sum()))
        elif direct:
            mu = p.regress_slots(enc, batch["slot_type"], batch["slot_mask"],
                                 anchor=batch["anchor"], anchor_rope=self.anchor_rope,
                                 grid_origin=self.grid_origin)
            if self.objective == "gauss":
                slot_term, mean_term, sig_term = p.slot_gauss.decoupled_loss(
                    mu.float(), slots, batch["slot_type"], batch["slot_mask"],
                    slot_flow_loss, slot_weight=sw)
            else:
                slot_term = slot_flow_loss(mu.float(), slots, batch["slot_mask"],
                                           slot_weight=sw)
                mean_term, sig_term = slot_term, torch.zeros((), device=dev)
        else:
            slot_term = 0.0
            # `flow_pad_zero`: the tower sees NOISE in every slot and is
            # supervised on every slot (the label's zeros on pads / the absent
            # arm / DONE elements) -- the same convention deployment runs with
            # (slot_mask = ones).  With the label mask the pad tokens are
            # zero-embeddings at training and N(0,1) noise at inference: the
            # LIBERO v2 flow checkpoint decoded 45 cm off and scored 0 %
            # (job 4544, 2026-09-21) while its held-out wp error, computed
            # with the label mask, matched gauss.
            sm_flow = torch.ones_like(batch["slot_mask"]) if self.flow_pad_zero else batch["slot_mask"]
            for _ in range(max(1, self.k_repeat)):
                t, sigma = self._timestep(B, dev)
                noise = torch.randn_like(slots)
                noisy = (1 - sigma) * slots + sigma * noise
                v = p.denoise(enc, noisy, batch["slot_type"], sm_flow, t,
                              anchor=batch["anchor"], anchor_rope=self.anchor_rope,
                              grid_origin=self.grid_origin)
                slot_term = slot_term + slot_flow_loss(v.float(), noise - slots,
                                                       sm_flow,
                                                       slot_weight=sw)
            slot_term = slot_term / max(1, self.k_repeat)
            mean_term, sig_term = slot_term, torch.zeros((), device=dev)

        em = batch["elem_mask"]
        # The VERB has its own mask: HOLD and the first DONE are decisions the
        # policy must make, but neither has slots or an anchor. Gating the verb
        # loss on `elem_mask` meant neither was ever supervised.
        vm = batch.get("verb_mask", em)
        parts = {
            "slot": slot_term,
            "verb": verb_ce_loss(enc["verb_logits"].float(), batch["verb_id"], vm,
                                 class_weight=self.verb_class_weight),
            # v1 emits only `pose`; the head is trained on it so the mechanism
            # exists the day a second predicate does.
            "until": verb_ce_loss(enc["until_logits"].float(),
                                  torch.zeros_like(batch["verb_id"]), em),
            "speed": verb_ce_loss(enc["speed_logits"].float(), batch["speed_id"], em),
            "anchor": anchor_loss(enc["anchor_pred"].float(), batch["anchor"], em),
        }
        # The discrete anchor, WHEN THE POLICY BUILT ONE (TowerConfig.anchor_bin;
        # off by default since the anchor ablation).  Then it is computed on
        # EVERY batch, weight or no weight: with `anchor_bin` at 0 the term
        # still contributes a zero gradient and AnchorBinHead stays in the
        # graph on every rank, which is what keeps DDP from deadlocking on a
        # head some ranks skipped.  Absent head + nonzero weight is a config
        # error, not a silent zero.
        if p.anchor_bin_head is not None:
            a_hw = ((p.anchor_bin_head.gh, p.anchor_bin_head.gw) if self.w.anchor_bin <= 0
                    else p.check_anchor_grid(enc))
            parts["anchor_bin"] = anchor_bin_loss(
                enc["anchor_bin_logits"].float(),
                anchor_bin_target(batch["anchor"], a_hw), em)
        elif self.w.anchor_bin > 0:
            raise ValueError("anchor_bin loss weight is %g but the policy has no "
                             "anchor_bin_head; build it with TowerConfig(anchor_bin=True)"
                             % self.w.anchor_bin)
        if p.depth_tower is not None and "depth" in batch:
            # Own image, own encode() -- see __init__'s docstring for why this
            # cannot reuse `enc`. Same single-random-timestep recipe as the
            # slot flow term otherwise (see `_timestep`), just with a
            # [Bd, Hp, Wp] target instead of a typed slot tensor.
            depth_enc = enc if same_frame_depth else p.encode(
                verb_positions=batch["depth_verb_positions"],
                attention_mask=batch["depth_attention_mask"],
                lm_kwargs=batch["depth_lm_kwargs"],
                want_depth_ctx=True,
            )
            # STANDARDISED, always: the target's metre scale (mean 0.733 std
            # 0.151 on RoboTwin) is 6.6x narrower than a unit noise draw, so
            # supervising raw metres made the two ends of a flow interpolation
            # incomparable. See DepthTowerConfig.objective.
            dtgt = p.depth_tower.standardise(batch["depth"])
            if p.depth_tower.direct:
                dpred = p.predict_depth(depth_enc, standardised=True)
                parts["depth"] = depth_patch_loss(dpred.float(), dtgt,
                                                  batch["depth_valid"])
            else:
                Bd = dtgt.shape[0]
                dt, _ = self._timestep(Bd, dev)
                dnoise = torch.randn_like(dtgt)
                sigma_d = (dt.float() / self.T).view(Bd, 1, 1)
                dnoisy = (1 - sigma_d) * dtgt + sigma_d * dnoise
                v_depth = p.depth_denoise(depth_enc, dnoisy, dt)
                parts["depth"] = depth_patch_loss(v_depth.float(), dnoise - dtgt,
                                                  batch["depth_valid"])
        else:
            depth_enc = None
        if p.distill_head is not None and self.teachers is not None:
            if "head_rgb01" not in batch:
                # RAISE rather than skip. Both the head and the teachers exist,
                # so the term is meant to fire; skipping it trains an arm with
                # no distillation at all and the only symptom is two missing
                # log columns. Job 4620 is why this is an error: the dataset
                # dropped the head view three layers upstream.
                raise KeyError(
                    "the distillation head and teachers are both built but the "
                    "batch has no `head_rgb01`; `to_device` only adds it when "
                    "WANT_HEAD_RGB is set and the dataset kept the head view "
                    "(PrimitiveVideoDataset.keep_head_rgb)")
            # Feature distillation. Reuses the ACTION encode -- the head reads
            # `enc["last"]` -- so there is no second backbone forward, which is
            # the other half of why this costs ~6% of a step where the depth
            # tower cost a whole extra encode.
            #
            # `batch["head_rgb01"]` is the AUGMENTED head view, the same tensor
            # the student was given. Handing the teacher the clean image would
            # supervise every augmented sample against a target computed for a
            # different picture, and nothing about that shows up in a shape or
            # in a loss curve.
            sem_hat, depth_hat = p.distill_predict(enc)
            sem_t, depth_t, dmask = self.teachers.targets(batch["head_rgb01"])
            l_sem, l_depth = distill_losses(sem_hat, depth_hat,
                                            sem_t.to(sem_hat.dtype),
                                            depth_t.to(depth_hat.dtype), dmask)
            parts["dsem"], parts["ddepth"] = l_sem, l_depth
        if getattr(p, "align_head", None) is not None and self.teachers is not None:
            # Spatial Forcing (the "sf" recipe). Same RAISE-not-skip rule as
            # the branch above, for the same reason: a missing input would
            # otherwise train an arm with no alignment term and one missing log
            # column as the only symptom.
            if "views_rgb01" not in batch:
                raise KeyError(
                    "the sf alignment head and teachers are both built but the "
                    "batch has no `views_rgb01`; `to_device` adds it only when "
                    "WANT_VIEWS_RGB is set and the dataset kept the views "
                    "(PrimitiveVideoDataset.keep_views_rgb)")
            a_hat, grids = p.align_predict(enc)                 # [B, N, D]
            if batch["views_rgb01"].shape[1] != len(grids):
                raise ValueError("the batch carries %d views but the head "
                                 "supervises %d" % (batch["views_rgb01"].shape[1],
                                                    len(grids)))
            a_t = self.teachers.align_targets(batch["views_rgb01"], grids)
            from imagewam.models.teachers.distill_teachers import align_loss
            parts["dalign"] = align_loss(a_hat, a_t)
            # The number `dalign` has to BEAT, logged beside it and never
            # trained (not a `combine` key): each target predicted by the
            # LEAVE-ONE-OUT mean of the other samples' targets at the same view
            # and token position. That predictor knows the position embedding
            # and every per-position average and nothing about this sample's
            # image, so a student sitting at or above it has learned position,
            # not geometry. Found necessary 2026-09-23: with the backbone frozen
            # the loss fell 0.995 -> 0.20 in 60 steps, far too fast to take at
            # face value.
            Bt = a_t.shape[0]
            if Bt > 1:
                with torch.no_grad():
                    loo = (a_t.sum(0, keepdim=True) - a_t) / (Bt - 1)
                    parts["dalign_base"] = align_loss(loo, a_t)
        if getattr(getattr(p, "geo_encoder", None), "heads", False):
            # RAISE-not-skip: heads built means the term is meant to fire.
            miss = [k for k in ("recon_depth", "recon_valid", "recon_K", "recon_E")
                    if k not in batch]
            if miss or self.recon_loss is None:
                raise KeyError("the geo encoder has reconstruction heads but the step has "
                               "%s; set ds.recon_targets and PrimitiveTrainStep.recon_loss"
                               % ("no loss" if self.recon_loss is None else "no %s" % miss))
            l_rec, rlogs = self.recon_loss(p.geo_encoder.last_recon, batch["recon_depth"],
                                           batch["recon_valid"], batch["recon_K"],
                                           batch["recon_E"], self.recon_progress)
            parts["recon"] = l_rec
            parts.update(rlogs)
            if "recon_agree" in batch:
                parts["rc_agree"] = batch["recon_agree"].float().mean().detach()
        if getattr(p, "align_q", None) is not None and self.align_teachers is not None:
            parts.update(self._align_loss(p, enc, batch))
        if getattr(p, "latent_embed", None) is not None:
            parts.update(self._cot_loss(p, enc, batch))
        if self.obs_mask_p > 0:
            # logged, never combined: the masked samples' own slot MSE (what the
            # latents alone support) and how many samples were masked
            parts["slot_om"] = (om_log[0] if om_log is not None
                                else torch.zeros((), device=dev))       # read with n_om
            parts["n_om"] = torch.tensor(float(om_log[1] if om_log is not None else 0),
                                         device=dev)
        loss = self.w.combine(parts)
        if self.rl_cfg is not None and "rl" in batch:
            rl_parts = self._rl_term(p, batch["rl"])
            if self.rl_cfg.get("probe") and "rl_con" in rl_parts:
                rl_parts.update(self._rl_grad_probe(
                    p, bc=loss, ppo=float(self.rl_cfg["coef"]) * rl_parts["rl"],
                    con=rl_parts["rl_con"]))
            loss = loss + float(self.rl_cfg["coef"]) * rl_parts["rl"]
            if "rl_con" in rl_parts:
                loss = loss + float(self.rl_cfg["consist"]) * rl_parts["rl_con"]
            parts.update(rl_parts)
        # `depth_enc` rides along so a caller can reach the depth branch's
        # INFERENCE path (`policy.sample_depth`) without a second encode -- a
        # flow loss cannot be read as an error in metres, which is what
        # `run_validation` needs (same reason `waypoint_error_mm` exists).
        aux = {"enc": enc, "mean_term": mean_term, "sigma_term": sig_term,
               "depth_enc": depth_enc}
        return loss, parts, aux

    def _rl_encode(self, p, rb, lm_kwargs):
        """-> (verb_logits, slot mean) of the deploy decode on `lm_kwargs`' pixels."""
        enc = p.encode(
            verb_positions=rb["verb_positions"], attention_mask=rb["attention_mask"],
            proprio=rb["proprio"] if self.use_proprio else None,
            proprio_positions=rb["proprio_positions"],
            history=rb["history"], history_positions=rb["history_positions"],
            verb_input_ids=rb["verb_input_ids"], lm_kwargs=lm_kwargs)
        return enc["verb_logits"], p.regress_slots(enc, rb["slot_type"], rb["slot_mask"])

    def rl_logp(self, p, rb, return_dist: bool = False):
        """(logp_verb, logp_slot) [B] of the logged actions under the CURRENT policy.

        The deploy decode's computation, uncached: the sampled verbs are
        teacher-forced into the verb block (`verb_input_ids`), and the slot
        head runs with deploy's slot type / all-live mask and WITHOUT the
        training-only anchor arguments (deploy_policy calls regress_slots bare).
        Sigma is the frozen head sigma times the rollout's slot_scale.
        """
        from ...rl.logp import decision_logp
        vl, mu = self._rl_encode(p, rb, rb["lm_kwargs"])
        std = (p.slot_gauss.std_for(rb["slot_type"]).float().detach()
               * rb["slot_scale"].float().view(-1, 1, 1, 1, 1))
        lv, ls = decision_logp(vl, rb["verb_id"], mu, rb["slots"], std,
                               rb["n0"], k_waypoints=self.spec.k_waypoints,
                               verb_temp=rb["temp"].float(),
                               slot_noise=self.rl_cfg["slot_noise"],
                               verb_eps=rb["verb_eps"].float(),
                               verb_eps_ids=self.rl_cfg.get("verb_eps_ids", ()))
        return (lv, ls, vl, mu, std) if return_dist else (lv, ls)

    @staticmethod
    def _rl_grad_probe(p, **losses):
        """Per-term gradient norms over the trainable parameters (`--rl-consist-probe`;
        costs one extra backward per term, smoke only). The consistency term is
        reported at UNIT weight so its coefficient can be set from the ratio.
        Uses autograd.grad, which leaves .grad and DeepSpeed's accumulation hooks alone."""
        ps = [q for q in p.parameters() if q.requires_grad]
        flat = {}
        for k, l in losses.items():
            gs = torch.autograd.grad(l, ps, retain_graph=True, allow_unused=True)
            flat[k] = torch.cat([(g if g is not None else torch.zeros_like(q)).float().reshape(-1)
                                 for g, q in zip(gs, ps)])
        out = {"rl_g" + k: v.norm().detach() for k, v in flat.items()}
        out["rl_gcos"] = torch.nn.functional.cosine_similarity(
            flat["ppo"], flat["con"], dim=0).detach()
        return out

    def _rl_consistency(self, p, rb, vl, mu, std):
        """DrAC-style augmentation consistency on the rollout states:
        KL(pi(.|raw) || pi(.|aug)) over the executed part of the decision, the raw
        side detached (it is the observation the action was sampled from). -> (loss, logs)."""
        from ...rl.logp import decision_kl
        vl_a, mu_a = self._rl_encode(p, rb, rb["lm_kwargs_aug"])
        kv, ks = decision_kl(vl.detach(), vl_a, rb["verb_id"], mu.detach(), mu_a, std,
                             rb["n0"], k_waypoints=self.spec.k_waypoints,
                             verb_temp=rb["temp"].float(), verb_eps=rb["verb_eps"].float(),
                             verb_eps_ids=self.rl_cfg.get("verb_eps_ids", ()))
        return (kv + ks).mean(), {"rl_conv": kv.mean().detach(), "rl_cons": ks.mean().detach()}

    def _rl_term(self, p, rb):
        """Clipped PPO (rule ppo) or success-filtered BC (rule bc_succ) on rollouts.

        Mean over the batch's decisions = a CONSTANT normaliser per decision (doc
        section 3.5): a long failed episode contributes all of its replans rather
        than being averaged down to one episode's worth.
        """
        con = float(self.rl_cfg.get("consist", 0.0)) > 0 and "lm_kwargs_aug" in rb
        if con:
            lv, ls, vl, mu, std = self.rl_logp(p, rb, return_dist=True)
        else:
            lv, ls = self.rl_logp(p, rb)
        logp = lv + ls
        old = (rb["logp_verb_old"] + rb["logp_slot_old"]).float()
        A = rb["adv"].float()
        eps = float(self.rl_cfg["clip"])
        d = (logp - old)
        if self.rl_cfg["rule"] in ("ppo", "ppo_phi"):
            ratio = torch.exp(d.clamp(-20.0, 20.0))
            surr = torch.min(ratio * A, ratio.clamp(1.0 - eps, 1.0 + eps) * A)
            # ppo_phi: per-item weight = 1 / (kept decisions of its episode), mean 1
            # (rollout_dataset.phi_advantages); ppo items carry 1.0
            w = rb["w"].float() if "w" in rb else torch.ones_like(surr)
            loss = -(surr * w).mean()
            clipfrac = ((ratio - 1.0).abs() > eps).float().mean()
        elif self.rl_cfg["rule"] == "bc_succ":
            loss = -(A * logp).mean() / max(1, int(self.rl_cfg.get("bc_norm", 1)))
            clipfrac = torch.zeros((), device=logp.device)
        else:
            raise ValueError("rl rule %r" % self.rl_cfg["rule"])
        dd = d.detach().clamp(-20.0, 20.0)
        pos, neg = A > 0, A < 0
        zero = torch.zeros((), device=d.device)
        extra = {}
        if con:
            l_con, extra = self._rl_consistency(p, rb, vl, mu, std)
            extra["rl_con"] = l_con
        return {**extra, "rl": loss,
                "rl_clip": clipfrac.detach(),
                "rl_kl": (-d).mean().detach(),            # E_old[log pi_old - log pi]
                # always >= 0: E[(r - 1) - log r], the usual PPO early-stop statistic
                "rl_akl": (dd.exp() - 1.0 - dd).mean(),
                "rl_dlogp": d.abs().mean().detach(),
                # split by advantage sign: falling log pi on A<0 is the intended
                # direction; on A>0 it is drift past the trust region
                "rl_dpos": (d.detach()[pos].mean() if bool(pos.any()) else zero),
                "rl_dneg": (d.detach()[neg].mean() if bool(neg.any()) else zero),
                "rl_dverb": (lv.float() - rb["logp_verb_old"].float()).abs().mean().detach(),
                "rl_adv": A.abs().mean().detach()}

    def _align_loss(self, p, enc, batch):
        """LingBot align losses on the ACTION encode (no second backbone pass).

        RAISE-not-skip: queries + teachers built means the term must fire."""
        from .align_queries import align_losses
        from .primitive_heads import head_view_tokens
        if "align_rgb" not in batch or "align_fps" not in batch:
            raise KeyError("the align queries and teachers are built but the batch has no "
                           "`align_rgb`/`align_fps`; set ds.keep_align_rgb and WANT_ALIGN")
        if enc.get("align_hidden") is None:
            raise RuntimeError("encode() returned no align_hidden")
        img = head_view_tokens(enc["last"], enc.get("visual_pos_masks"), enc.get("grid_hw"))
        pred = p.align_q.predict(img, enc["align_hidden"])
        tgt = self.align_teachers.targets(batch["align_rgb"], batch["align_fps"])
        l_d, l_fd, l_v = align_losses(pred, tgt)
        return {"al_depth": l_d, "al_fdepth": l_fd, "al_video": l_v}

    @staticmethod
    def _cot_loss(p, enc, batch):
        """Teacher-forced CE of the CoT tail through the latent bottleneck.

        ALWAYS returns the same three keys, on every rank and every batch --
        zeros (still attached to the graph) when a batch has no CoT tokens. A
        metric key present on some ranks and absent on others is exactly what
        hung the RoboDojo trainer (loss_reason_grounding, 5 gathers vs 4).
        """
        import torch.nn.functional as F
        last = enc["last"]
        tgt = batch.get("cot_targets")
        # Through lm_head even when empty, so the head is in the graph on every
        # rank whatever this rank's batch holds (an untied lm_head would
        # otherwise get a grad on some ranks only).
        zero = p.lm.lm_head(last[:, :1]).float().sum() * 0.0
        if tgt is None:
            return {"cot": zero, "cot_a": zero.detach(), "cot_b": zero.detach()}
        tgt = tgt.to(last.device)
        sel = tgt >= 0
        if not bool(sel.any()):
            return {"cot": zero, "cot_a": zero.detach(), "cot_b": zero.detach()}
        h = last[sel]
        logits = p.lm.lm_head(h).float()
        ce = F.cross_entropy(logits, tgt[sel], reduction="none")
        w = batch["cot_weight"].to(last.device)[sel].float()
        grp = batch["cot_group"].to(last.device)[sel]
        out = {"cot": (ce * w).sum() / w.sum().clamp_min(1e-6)}
        for g, k in ((1, "cot_a"), (2, "cot_b")):
            m = grp == g
            out[k] = (ce[m].mean() if bool(m.any()) else ce.sum() * 0.0).detach()
        return out

    def _predict_slots(self, enc, batch, n_steps: int = 4):
        """The slot tensor on this objective's own INFERENCE path.

        Factored out because three metrics need it and all three used to carry
        their own copy of the same two-branch dispatch -- the kind of
        duplication where one copy eventually keeps sampling after the other
        switched to regression, and the two numbers stop being comparable.
        """
        p = self.policy
        if self.objective in ("l2", "gauss"):
            return p.regress_slots(enc, batch["slot_type"], batch["slot_mask"]).float()
        # inference mask = what deployment uses (all ones) when flow_pad_zero
        sm = torch.ones_like(batch["slot_mask"]) if self.flow_pad_zero else batch["slot_mask"]
        return p.sample_slots(enc, batch["slot_type"], sm, n_steps=n_steps).float()

    def _fk_xyz(self, joints, side):
        """[..., 6] joint radians -> [..., 3] TCP metres, via the run's kinematics."""
        import numpy as np
        flat = np.asarray(joints, dtype=np.float64).reshape(-1, joints.shape[-1])
        out = np.zeros((flat.shape[0], 3), dtype=np.float64)
        for i in range(flat.shape[0]):
            out[i] = self.kin.fk(flat[i], side)[0][0]
        return out.reshape(*joints.shape[:-1], 3)

    @torch.no_grad()
    def chunk_error_mm(self, enc, batch, normalizer, n_steps: int = 4):
        """(median, p90) TERMINAL TCP error in mm for a joint-space chunk.

        Deliberately the same two numbers, on the same axis, as
        `waypoint_error_mm` returns for the shipped representation -- the whole
        reason these ablations exist is to be compared, and a joint-radian loss
        cannot be compared with anything. The chunk's LAST row is its terminal
        commanded pose (the tail repeats, see action_chunk.py), which is the
        counterpart of the waypoint run's terminal keypose.

        Active arms only, for the reason spelled out in `waypoint_error_mm`: an
        idle arm's chunk is "hold", needs no perception, and folding it in makes
        the metric a property of how much the robot happens to be doing.
        """
        import numpy as np
        if self.kin is None:
            return float("nan"), float("nan")
        z = self._predict_slots(enc, batch, n_steps)
        st = batch["slot_type"].cpu().numpy()
        a = normalizer.invert(z.cpu().numpy(), st)
        b = normalizer.invert(batch["slots"].detach().cpu().numpy(), st)
        act = batch["elem_mask"].detach().cpu().numpy().astype(bool)
        live = act & (st[..., -1] == SLOT_CHUNK)              # [B, N, A]
        if not live.any():
            return float("nan"), float("nan")
        errs = []
        for arm, side in enumerate(("left", "right")):
            sel = live[:, :, arm]
            if not sel.any():
                continue
            # terminal row, joints only (the last column is the gripper)
            pa = self._fk_xyz(a[:, :, arm, -1, :-1][sel], side)
            pb = self._fk_xyz(b[:, :, arm, -1, :-1][sel], side)
            errs.append(1000.0 * np.linalg.norm(pa - pb, axis=-1))
        if not errs:
            return float("nan"), float("nan")
        e = np.concatenate(errs)
        return float(np.median(e)), float(np.percentile(e, 90))

    @torch.no_grad()
    def waypoint_error_mm(self, enc, batch, normalizer, n_steps: int = 4):
        """THE comparable metric across objectives.

        On a chunk run this forwards to `chunk_error_mm`, so every caller --
        `run_validation`, the training log line, the best-checkpoint test --
        keeps reading one number that means the same thing in both arms of the
        ablation. Renaming it per mode would have meant touching all of them and
        producing two log formats that cannot be plotted together.

        A flow loss and an L2 loss have different floors -- flow's is
        ~1 + Var(slots), because the noise it is asked to subtract is not
        predictable -- so the two cannot be compared on their own losses at all.
        Waypoint position error in millimetres can be, and it is what the
        executor cares about.  Measured on each objective's INFERENCE path.
        """
        import numpy as np
        if self.spec.is_chunk:
            return self.chunk_error_mm(enc, batch, normalizer, n_steps)
        z = self._predict_slots(enc, batch, n_steps)
        st = batch["slot_type"].cpu().numpy()
        sel = batch["slot_mask"].cpu().numpy() & (st == SLOT_WAYPOINT)
        if not sel.any():
            return float("nan"), float("nan")
        a = normalizer.invert(z.cpu().numpy(), st)[..., 0:3]
        b = normalizer.invert(batch["slots"].detach().cpu().numpy(), st)[..., 0:3]
        err = 1000.0 * np.linalg.norm(a - b, axis=-1)

        # ACTIVE SLOTS ONLY.
        #
        # `elem_mask` is False for an arm with nothing to do in an element, and
        # those slots are supervised as "stay" -- the target is the arm's
        # CURRENT TCP, so predicting it needs no perception and the error is
        # ~1 mm.  Averaging them in makes the metric a weighted mean of a real
        # task and a trivial one, and the weight is a property of the ROBOT, not
        # of the model: piper parks its left arm, so 51% of its supervised
        # waypoint slots are "stay" and the reported error came out ~2x better
        # than the arm that was actually working (21.8 mm reported, 30.8 mm
        # real).  A number that changes that much with the embodiment cannot be
        # compared across runs, which is the whole point of having it.
        #
        # The idle slots are still worth watching -- a "stay" target that drifts
        # is the bug that cost job 3787 five epochs -- so they are reported
        # SEPARATELY by `waypoint_breakdown`, not folded in.
        act = batch["elem_mask"].detach().cpu().numpy().astype(bool)[..., None]
        sel_a = sel & act
        if not sel_a.any():
            return float("nan"), float("nan")
        e = err[sel_a]
        return float(np.median(e)), float(np.percentile(e, 90))

    def waypoint_breakdown(self, enc, batch, normalizer, n_steps: int = 4,
                           proprio_norm=None):
        """The full waypoint picture: active, idle, and the null baseline.

        `stay_mm` is the error of "predict the current TCP for every slot".
        Waypoint dims 0:3 are ABSOLUTE positions, so it is also how far the
        targets actually travel, and `ratio = active / stay` is the only form
        of the metric that means the same thing on two different robots: a
        millimetre count is small whenever the targets are close, whatever the
        model does.  Measured on piper's holdout, GRASP sat at ratio 0.86 --
        14% better than not moving -- while its 32.8 mm looked unremarkable.

        Returns {} when the batch carries no proprio to anchor the baseline on,
        and {} on a chunk run -- the breakdown's "stay" baseline is defined by
        subtracting the current TCP from an absolute waypoint, which a joint
        chunk has no counterpart for. `chunk_error_mm` is that run's metric.
        """
        import numpy as np
        if self.spec.is_chunk:
            return {}
        z = self._predict_slots(enc, batch, n_steps)
        st = batch["slot_type"].cpu().numpy()
        sel = batch["slot_mask"].cpu().numpy() & (st == SLOT_WAYPOINT)
        act = batch["elem_mask"].detach().cpu().numpy().astype(bool)[..., None]
        a = normalizer.invert(z.cpu().numpy(), st)[..., 0:3]
        b = normalizer.invert(batch["slots"].detach().cpu().numpy(), st)[..., 0:3]
        err = 1000.0 * np.linalg.norm(a - b, axis=-1)

        def q(x, k):
            return float(np.percentile(x, k)) if x.size else float("nan")

        out = {}
        # Waist track (spec.n_tracks == 3): SLOT_WAIST rows, angles in deg (yaw/pitch/roll, max
        # over the three) and chest position in mm (height/fwd), TORSO vs HOLD "stay".
        from ...datasets.lerobot.primitive_action import SLOT_WAIST
        selw = batch["slot_mask"].cpu().numpy() & (st == SLOT_WAIST)
        if selw.any():
            zw = normalizer.invert(z.cpu().numpy(), st)
            tw = normalizer.invert(batch["slots"].detach().cpu().numpy(), st)
            dg = np.degrees(np.abs(zw[..., 0:3] - tw[..., 0:3]).max(-1))
            dm = 1000.0 * np.linalg.norm(zw[..., 3:5] - tw[..., 3:5], axis=-1)
            for k, m in (("waist_torso", selw & act), ("waist_stay", selw & ~act)):
                if m.any():
                    out[k + "_deg_mm"] = [round(q(dg[m], 50), 2), round(q(dm[m], 50), 1),
                                          int(m.sum())]
        ea, ei = err[sel & act], err[sel & ~act]
        out["active_mm"] = [q(ea, 50), q(ea, 90), int(ea.size)]
        out["idle_mm"] = [q(ei, 50), q(ei, 90), int(ei.size)]
        if "proprio" in batch:
            # ProprioNormalizer touches ONLY dims 0:3, as (x - center) / scale.
            pr = batch["proprio"].detach().float().cpu().numpy()[..., 0:3]
            if proprio_norm is not None:
                pr = pr * max(1e-6, proprio_norm.scale) + proprio_norm.center
            # proprio is [B, 2, 3] (per arm); targets are [B, N, 2, S, 3]
            ref = pr[:, None, :, None, :]
            stay = 1000.0 * np.linalg.norm(b - ref, axis=-1)
            sa = stay[sel & act]
            out["stay_mm"] = [q(sa, 50), q(sa, 90), int(sa.size)]
            out["ratio"] = round(q(ea, 50) / max(1e-9, q(sa, 50)), 3)
        return out
