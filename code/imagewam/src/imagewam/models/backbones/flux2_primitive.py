"""ImageWAM FLUX.2 + the primitive action space (verb head + waypoint slots).

The architecture is ImageWAM's FLUX.2 stack, unchanged: the FLUX.2-klein trunk
is the video expert (it predicts a future frame of the 3-view canvas from the
current canvas, the instruction and a proprio token), and a slim action DiT
runs in MIXED attention over the trunk's per-layer K/V of the stable prefix
(text + proprio | reference image).  Only the action expert's IO changes; the
trunk, the MoT mixed attention, the VAE, the schedulers and the video loss are
the shipped ones (`ImageWAM._training_loss_flux2` / `infer_action_flux2`).

Self-contained, like `qwen3vl_primitive.py`, rather than a seventh branch in
`imagewam.py`: a new pathway there is the thing that has silently disconnected
before.  `ImageWAM` is used as a library (`build_inputs_flux2`, the video
expert's `pre_dit`/`post_dit`, `MoT.prefill_flux2_video_cache` and
`forward_flux2_action_with_video_cache`), never subclassed or edited.

THE ACTION STREAM
-----------------
    [ history verbs H*2 | verb queries N*2 | slot rows N*2*S ]

* History and verb rows are CLEAN tokens (verb embeddings, no noise) and their
  adaLN modulation is the timestep-0 vector whatever sigma the slot rows are
  at.  FLUX.2's modulation is per token ([B, L, D]); `MoT._blend_flux2_fused_mods`
  already does exactly this split for the gen_fused path and is reused.
* The verb rows are autoregressive with teacher forcing -- row j's input is the
  verb before it (BOP first) under a causal mask over the verb block -- the same
  scheme as the Qwen3-VL primitive stack, where NOT feeding decoded verbs back at
  inference measured 100% -> 41% verb accuracy.  `Flux2PrimitivePolicy.encode`
  decodes them with 2N cheap expert passes over the cached prefix.
* Verb rows cannot see slot rows.  A verb read off noised waypoints would learn
  to read the answer at low sigma (a GRASP's waypoints barely move) and have
  nothing to read at inference, where the slots start as pure noise.
* Slot rows see history, verbs and the other slots plus the prefix; no action
  row ever sees the noisy target frame, as in the original mask.

THE WAM TARGET is the frame at the END of the window's first element (picked by
`flux2_primitive_dataset.Flux2PrimitiveVideoDataset`), so the imagined future is
the outcome of the primitive whose waypoints the action side is asked for.

OBJECTIVE: `flow` is FLUX.2's own action flow matching (shift-5 scheduler and
its per-sample training weight); `gauss` / `l2` are one pass with zero slots at
timestep 0 -- the same network, a different target, exactly as
`qwen3vl_primitive.regress_slots` does it.  So the objective is a flag, not an
architecture change, and the video branch is switched off with lambda_video=0.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...control.proprio import PROPRIO_DIM_PER_ARM
from ...datasets.lerobot.primitive_action import (
    SLOT_DIM, SLOT_TYPE_SPACE, UNTIL_ID_SPACE, VERB_ID_SPACE, VERBS,
)
from .action_dit_flux2 import Flux2ActionHead, SlimFlux2DoubleBlock, SlimFlux2SingleBlock
from .flux2_imports import ensure_flux2_importable
from .primitive_heads import SlotGaussian, VerbHead, slot_flow_loss, verb_ce_loss
from .primitive_train_step import PrimitiveTrainStep

#: "nothing decoded yet" / "no history here" -- the same id the Qwen stack and
#: the datasets use (`PrimitiveVideoDataset.history_pad`, 12_train's BOP).
BOP = len(VERBS)
GROUP_HIST, GROUP_VERB, GROUP_SLOT = 0, 1, 2
#: RoPE axis-0 values of the three action groups.  The trunk uses axis 0 as
#: time (ref image 10.0, target 0.0) and the shipped action stream used 2.0;
#: distinct values keep the groups apart in RoPE the way the original kept the
#: action block apart from the images.
ROPE_T = {GROUP_HIST: 2.0, GROUP_VERB: 3.0, GROUP_SLOT: 4.0}
#: FLUX.2's text prompt wrapper (robot_video_dataset.DEFAULT_PROMPT); the
#: Qwen3 text cache is keyed on the WRAPPED string.
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


class Flux2PrimitiveActionExpert(nn.Module):
    """Slim FLUX.2-shaped action DiT with primitive IO.

    The blocks, the timestep embedder and the modulation modules are byte-for-byte
    `ActionDiTFlux2`'s (so an ImageWAM checkpoint's action expert initialises
    them, see `load_wam_checkpoint`); `action_encoder`/`head.linear` are replaced
    by the typed-slot encoder, the verb/history embeddings, `VerbHead` and a
    9-wide slot head.  `head.adaLN_modulation` carries over: it conditions on the
    timestep, not on the action layout.
    """

    block_protocol = "flux2"

    def __init__(self, n_lookahead: int, n_history: int, s_max: int, *,
                 hidden_dim: int = 1024, num_heads: int = 24, attn_head_dim: int = 128,
                 num_layers_double: int = 5, num_layers_single: int = 20,
                 mlp_ratio: float = 4.0, slot_dim: int = SLOT_DIM,
                 n_slot_types: int = SLOT_TYPE_SPACE, n_verbs: int = VERB_ID_SPACE,
                 n_until: int = UNTIL_ID_SPACE, n_slot_positions: int = 64):
        super().__init__()
        ensure_flux2_importable()
        from flux2.model import MLPEmbedder, Modulation

        self.n_lookahead, self.n_history, self.s_max = int(n_lookahead), int(n_history), int(s_max)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_kv_heads = self.num_heads
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.double_layers = int(num_layers_double)
        self.single_layers = int(num_layers_single)
        self.slot_dim = int(slot_dim)
        if self.s_max > int(n_slot_positions):
            raise ValueError("s_max=%d exceeds n_slot_positions=%d" % (self.s_max, n_slot_positions))

        # -- ActionDiTFlux2's trunk-facing parts, same names so a checkpoint loads
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_dim, disable_bias=True)
        self.double_stream_modulation_img = Modulation(self.hidden_dim, double=True, disable_bias=True)
        self.single_stream_modulation = Modulation(self.hidden_dim, double=False, disable_bias=True)
        self.double_blocks = nn.ModuleList([
            SlimFlux2DoubleBlock(self.hidden_dim, self.num_heads, self.attn_head_dim, mlp_ratio)
            for _ in range(self.double_layers)])
        self.single_blocks = nn.ModuleList([
            SlimFlux2SingleBlock(self.hidden_dim, self.num_heads, self.attn_head_dim, mlp_ratio)
            for _ in range(self.single_layers)])

        # -- primitive IO
        self.slot_encoder = nn.Linear(self.slot_dim, self.hidden_dim, bias=True)
        self.type_emb = nn.Embedding(int(n_slot_types), self.hidden_dim)
        self.pos_emb = nn.Embedding(int(n_slot_positions), self.hidden_dim)
        self.arm_emb = nn.Embedding(2, self.hidden_dim)
        self.elem_emb = nn.Embedding(max(1, self.n_lookahead), self.hidden_dim)
        # Built only when there is a history: an embedding no token ever reads
        # is a parameter with no gradient, which some launchers refuse.
        self.hist_emb = nn.Embedding(self.n_history, self.hidden_dim) if self.n_history > 0 else None
        self.group_emb = nn.Embedding(3, self.hidden_dim)
        # `n_verbs + 1` rows, as the Qwen stack: the id space is reserved, so a
        # new verb changes no shape.  Row BOP (= len(VERBS)) is "nothing yet".
        self.verb_embed = nn.Embedding(int(n_verbs) + 1, self.hidden_dim)
        for e in (self.type_emb, self.pos_emb, self.arm_emb, self.elem_emb, self.group_emb,
                  self.verb_embed):
            nn.init.normal_(e.weight, std=0.02)
        if self.hist_emb is not None:
            nn.init.normal_(self.hist_emb.weight, std=0.02)
        self.verb_head = VerbHead(self.hidden_dim, n_verbs=int(n_verbs), n_until=int(n_until))
        # Same shape as ActionDiTFlux2's head (norm + adaLN(vec) + linear); the
        # linear is zero-initialised like SlotIO's, so the flow starts at v = 0.
        self.slot_head = Flux2ActionHead(self.hidden_dim, self.slot_dim)
        nn.init.zeros_(self.slot_head.linear.weight)
        self.embodiment = None

    # -- what MoT reads -------------------------------------------------------
    @property
    def blocks(self):
        return list(self.double_blocks) + list(self.single_blocks)

    # -- timestep / modulation -------------------------------------------------
    def timestep_vec(self, t_unit: torch.Tensor) -> torch.Tensor:
        """[B] in [0, 1] -> the adaLN vector [B, hidden]."""
        from flux2.model import timestep_embedding
        return self.time_in(timestep_embedding(t_unit.float(), 256))

    def modulation(self, vec):
        return self.double_stream_modulation_img(vec), self.single_stream_modulation(vec)[0]

    def t_mod(self, vec_clean, vec_t, n_clean: int, n_slot: int) -> dict:
        """Per-token modulation: the first `n_clean` rows (history + verbs) at
        the clean timestep, the trailing `n_slot` rows at the sampled one."""
        from .mot import MoT
        d0, s0 = self.modulation(vec_clean)
        if n_slot == 0:
            return {"vec": vec_clean, "double_img": d0, "single": s0}
        d1, s1 = self.modulation(vec_t)
        return {"vec": vec_t,
                "double_img": MoT._blend_flux2_fused_mods(d0, d1, n_clean, n_slot),
                "single": MoT._blend_flux2_fused_mods(s0, s1, n_clean, n_slot)}

    # -- token assembly --------------------------------------------------------
    def _clamp_verb(self, ids):
        return ids.long().clamp(0, self.verb_embed.num_embeddings - 1)

    def tokens(self, *, history, verb_in, verb_cond=None, slots=None, slot_type=None,
               slot_mask=None):
        """-> (x [B, L, hidden], rope ids [B, L, 4], layout).

        history   [B, H, 2] verb ids of the completed elements (BOP = none).
        verb_in   [B, n_verb] teacher-forced verb INPUT ids (BOP first), n_verb
                  <= N*2; a shorter block is a partial autoregressive pass.
        verb_cond [B, N, 2] the verb each slot row belongs to -- ground truth in
                  training, the decoded verb at inference -- added to the slot
                  rows the way `SlotIO` adds the verb token's hidden state.
        slots     [B, N, 2, S, D] noisy slot values, or None for a verb-only pass.
        """
        B = verb_in.shape[0]
        dev = verb_in.device
        wdt = self.slot_encoder.weight.dtype
        H, N = self.n_history, self.n_lookahead
        parts, ids = [], []
        arm2 = self.arm_emb(torch.arange(2, device=dev))                       # [2, hidden]
        gh, gv, gs = (self.group_emb.weight[GROUP_HIST], self.group_emb.weight[GROUP_VERB],
                      self.group_emb.weight[GROUP_SLOT])
        n_hist = 0
        if H > 0:
            if history is None or history.shape[1] != H:
                raise ValueError("history must be [B, %d, 2], got %s"
                                 % (H, None if history is None else tuple(history.shape)))
            n_hist = H * 2
            h = self.verb_embed(self._clamp_verb(history).reshape(B, n_hist))
            h = h + self.hist_emb(torch.arange(H, device=dev)).repeat_interleave(2, 0)[None]
            h = h + arm2.repeat(H, 1)[None] + gh
            parts.append(h)
            hid = torch.zeros(B, n_hist, 4, device=dev, dtype=torch.float32)
            hid[..., 0] = ROPE_T[GROUP_HIST]
            hid[..., 1] = torch.arange(n_hist, device=dev, dtype=torch.float32)
            ids.append(hid)
        n_verb = int(verb_in.shape[1])
        if n_verb > N * 2:
            raise ValueError("verb_in has %d rows but the window holds %d" % (n_verb, N * 2))
        r = torch.arange(n_verb, device=dev)
        v = self.verb_embed(self._clamp_verb(verb_in))
        v = v + self.elem_emb(r // 2)[None] + arm2[r % 2][None] + gv
        parts.append(v)
        vid = torch.zeros(B, n_verb, 4, device=dev, dtype=torch.float32)
        vid[..., 0] = ROPE_T[GROUP_VERB]
        vid[..., 1] = r.float()
        ids.append(vid)
        n_slot = 0
        if slots is not None:
            Bs, Ns, A, S, D = slots.shape
            if (Bs, Ns, A, D) != (B, N, 2, self.slot_dim) or S > self.pos_emb.num_embeddings:
                raise ValueError("slots must be [B, %d, 2, S<=%d, %d], got %s"
                                 % (N, self.pos_emb.num_embeddings, self.slot_dim, tuple(slots.shape)))
            x = self.slot_encoder(slots.to(wdt))
            x = x + self.type_emb(slot_type.long())
            x = x + arm2.view(1, 1, 2, 1, -1)
            x = x + self.pos_emb(torch.arange(S, device=dev)).view(1, 1, 1, S, -1)
            x = x + self.elem_emb(torch.arange(N, device=dev)).view(1, N, 1, 1, -1)
            if verb_cond is not None:
                x = x + self.verb_embed(self._clamp_verb(verb_cond)).unsqueeze(3)
            x = x + gs
            if slot_mask is not None:
                x = x * slot_mask.unsqueeze(-1).to(x.dtype)
            n_slot = N * A * S
            parts.append(x.reshape(B, n_slot, self.hidden_dim))
            sid = torch.zeros(B, N, A, S, 4, device=dev, dtype=torch.float32)
            sid[..., 0] = ROPE_T[GROUP_SLOT]
            sid[..., 1] = (torch.arange(N, device=dev).view(N, 1, 1) * 2
                           + torch.arange(A, device=dev).view(1, A, 1)).float()
            sid[..., 2] = torch.arange(S, device=dev).view(1, 1, S).float()
            ids.append(sid.reshape(B, n_slot, 4))
        x = torch.cat(parts, dim=1)
        rope = torch.cat(ids, dim=1)
        n_clean = n_hist + n_verb
        layout = {"hist": slice(0, n_hist), "verb": slice(n_hist, n_clean),
                  "slot": slice(n_clean, n_clean + n_slot),
                  "n_hist": n_hist, "n_verb": n_verb, "n_clean": n_clean, "n_slot": n_slot}
        return x, rope, layout

    def action_mask(self, B: int, n_hist: int, n_verb: int, n_slot: int, device) -> torch.Tensor:
        """[B, A, A] bool, True = may attend.  history: history only; verbs:
        history + causal verbs; slots: everything on the action side."""
        A = n_hist + n_verb + n_slot
        m = torch.zeros(A, A, dtype=torch.bool, device=device)
        m[:n_hist, :n_hist] = True
        v0 = n_hist
        m[v0:v0 + n_verb, :n_hist] = True
        m[v0:v0 + n_verb, v0:v0 + n_verb] = torch.tril(
            torch.ones(n_verb, n_verb, dtype=torch.bool, device=device))
        m[v0 + n_verb:, :] = True
        return m[None].expand(B, A, A)

    def read_heads(self, h: torch.Tensor, layout: dict, vec_t: torch.Tensor) -> dict:
        verb_h = h[:, layout["verb"]]
        vl, ul, sl = self.verb_head(verb_h)
        out = {"verb_logits": vl, "until_logits": ul, "speed_logits": sl, "verb_hidden": verb_h}
        if layout["n_slot"]:
            out["slot_out"] = self.slot_head(h[:, layout["slot"]], vec_t)
        return out


def _flow_loss_per_sample(v_pred, v_target, slot_mask, slot_weight=None) -> torch.Tensor:
    """`slot_flow_loss`'s per-sample form, so FLUX.2's per-sample timestep weight
    can be applied before the batch mean (the shipped action loss weights each
    sample by `training_weight(timestep)`)."""
    m = slot_mask.unsqueeze(-1).to(v_pred.dtype).expand_as(v_pred)
    if slot_weight is not None:
        m = m * slot_weight.unsqueeze(-1).to(m.dtype)
    se = (v_pred - v_target).pow(2) * m
    B = se.shape[0]
    return se.reshape(B, -1).sum(-1) / m.reshape(B, -1).sum(-1).clamp_min(1.0)


class Flux2PrimitivePolicy(nn.Module):
    """ImageWAM (FLUX.2) whose action expert is `Flux2PrimitiveActionExpert`.

    `wam` is the ImageWAM model (trunk + MoT + VAE + proprio encoder + the
    schedulers); everything trainable lives under it.  `expert` is an alias of
    `wam.action_expert`, deliberately NOT a second registration.
    """

    #: state_dict keys that alias `wam.mot.*` tensors (ImageWAM registers the
    #: experts twice and `Flux2VideoExpert` exposes the trunk's block lists
    #: again).  Shared storage makes them free in memory; they are dropped from
    #: exported checkpoints so a save does not materialise the trunk three
    #: times on the host.
    ALIAS_PREFIXES = ("wam.video_expert.", "wam.action_expert.", "wam.dit.",
                      "wam.mot.mixtures.video.double_blocks.",
                      "wam.mot.mixtures.video.single_blocks.")

    def __init__(self, wam, spec, *, slot_dim: int = SLOT_DIM, bop: int = BOP):
        super().__init__()
        self.wam = wam
        self.spec = spec
        self.slot_dim = int(slot_dim)
        self.bop = int(bop)
        self.proprio_dim = int(wam.proprio_dim or 0)
        self.slot_gauss = SlotGaussian(slot_dim=int(slot_dim))
        self.slot_gauss.float()
        # the trainer's guards read these; this stack has neither
        self.anchor_bin_head = None
        self.depth_tower = None

    @property
    def expert(self) -> Flux2PrimitiveActionExpert:
        return self.wam.action_expert

    def train(self, mode: bool = True):
        super().train(mode)
        vae = getattr(self.wam, "vae", None)
        if vae is not None:
            vae.eval()
        return self

    @classmethod
    def is_alias_key(cls, key: str) -> bool:
        return key.startswith(cls.ALIAS_PREFIXES)

    def export_state_dict(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not self.is_alias_key(k)}

    def load_policy_state(self, sd: dict):
        """Load a checkpoint written by `export_state_dict` (alias keys absent)."""
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not self.is_alias_key(k)]
        if bad or unexpected:
            raise RuntimeError("flux2 primitive policy: %d missing / %d unexpected keys, e.g. %s %s"
                               % (len(bad), len(unexpected), bad[:4], list(unexpected)[:4]))
        return missing, unexpected

    # -- the trunk half ------------------------------------------------------
    @staticmethod
    def _video_mask(B, txt_len, cond_len, target_len, text_mask, device):
        V = txt_len + cond_len + target_len
        x0 = txt_len + cond_len
        m = torch.zeros(B, V, V, dtype=torch.bool, device=device)
        m[:, :x0, :x0] = True            # stable prefix sees only itself
        m[:, x0:V, :V] = True            # noisy target sees prefix + itself
        m[:, :, :txt_len] &= text_mask.to(device=device, dtype=torch.bool)[:, None, :]
        return m

    def video_prefix(self, wam_batch: dict, *, with_target: bool) -> dict:
        """ONE trunk pass -> per-layer K/V of [txt+proprio | ref | (noisy target)].

        With `with_target` the target frame is noised and the video loss is
        computed (training, as `_training_loss_flux2`); without it the target
        block is empty (inference, as `infer_action_flux2`).  The action side
        reads this cache through `action_pass`, which is exactly the joint MoT
        forward split in two: video tokens never attend action tokens, so the
        prefix K/V are identical either way.
        """
        w = self.wam
        batch = dict(wam_batch)
        if not with_target and "target_latent" not in batch:
            # build_inputs_flux2 insists on a target; an EMPTY pre-tokenised one
            # is the honest statement that there is none.
            B = int(batch["current_frame"].shape[0])
            C = int(w.video_expert.transformer.in_channels)
            batch["target_latent"] = batch["current_frame"].new_zeros(B, 0, C)
            batch["target_img_ids"] = batch["current_frame"].new_zeros(B, 0, 4)
        if "action" not in batch:
            B = int(batch["current_frame"].shape[0])
            batch["action"] = batch["current_frame"].new_zeros(B, 1, 14)
        inputs = w.build_inputs_flux2(batch)
        ref, ref_ids = inputs["ref_image_latents"], inputs["ref_img_ids"]
        text, tmask = inputs["text_hidden_states"], inputs["text_attention_mask"]
        B = int(ref.shape[0])
        if with_target:
            target_latent = inputs["target_latent"]
            noise = torch.randn_like(target_latent)
            t_video = w.train_video_scheduler.sample_training_t(
                batch_size=B, device=w.device, dtype=target_latent.dtype)
            x = w.train_video_scheduler.add_noise(target_latent, noise, t_video)
            target_v = w.train_video_scheduler.training_target(target_latent, noise, t_video)
            x_ids = inputs["target_img_ids"]
            t_unit = w._scheduler_timestep_to_unit(t_video, w.train_video_scheduler)
        else:
            x = ref.new_zeros(B, 0, ref.shape[-1])
            x_ids = ref_ids.new_zeros(B, 0, ref_ids.shape[-1])
            t_unit = torch.zeros((B,), dtype=ref.dtype, device=ref.device)
        video_pre = w.video_expert.pre_dit(
            x=x, timestep=t_unit, context=text, context_mask=tmask,
            ref_image_hidden_states=ref, target_img_ids=x_ids, ref_img_ids=ref_ids)
        txt_len, cond_len, target_len = (int(video_pre["txt_len"]), int(video_pre["cond_len"]),
                                         int(video_pre["target_len"]))
        vmask = self._video_mask(B, txt_len, cond_len, target_len, video_pre["text_mask"], ref.device)
        cache = w.mot.prefill_flux2_video_cache(
            video_tokens=video_pre["tokens"], video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"], attention_mask={"double_joint": vmask, "single": vmask})
        pre = {"cache": cache, "txt_len": txt_len, "cond_len": cond_len, "target_len": target_len,
               "text_mask": video_pre["text_mask"], "batch_size": B, "device": ref.device}
        if with_target:
            pred_video = w.video_expert.post_dit(cache["final_video"], video_pre)
            per = F.mse_loss(pred_video.float(), target_v.float(), reduction="none").flatten(1).mean(1)
            wgt = w.train_video_scheduler.training_weight(t_video).to(per.device, per.dtype)
            pre["loss_video"] = (per * wgt).mean()
        return pre

    def _full_mask(self, pre: dict, amask: torch.Tensor) -> torch.Tensor:
        """[B, V+A, V+A]; only the action rows are read (the cache path slices
        them).  Action rows: text (masked) + proprio + ref, never the target."""
        B = pre["batch_size"]
        V = pre["txt_len"] + pre["cond_len"] + pre["target_len"]
        A = int(amask.shape[1])
        T = V + A
        m = torch.zeros(B, T, T, dtype=torch.bool, device=amask.device)
        x0 = pre["txt_len"] + pre["cond_len"]
        m[:, V:, :x0] = True
        m[:, V:, :pre["txt_len"]] &= pre["text_mask"].to(device=amask.device, dtype=torch.bool)[:, None, :]
        m[:, V:, V:] = amask
        return m

    def action_pass(self, pre, x, ids, t_mod, amask):
        V = pre["txt_len"] + pre["cond_len"] + pre["target_len"]
        full = self._full_mask(pre, amask)
        return self.wam.mot.forward_flux2_action_with_video_cache(
            action_tokens=x, action_ids=ids, action_t_mod=t_mod, video_kv_cache=pre["cache"],
            attention_mask={"double_joint": full, "single": full}, video_seq_len=V)

    def _action_forward(self, pre, history, verb_in, verb_cond, noisy, slot_type, slot_mask, t_unit):
        e = self.expert
        x, ids, lay = e.tokens(history=history, verb_in=verb_in, verb_cond=verb_cond,
                               slots=noisy, slot_type=slot_type, slot_mask=slot_mask)
        vec0 = e.timestep_vec(torch.zeros_like(t_unit))
        vect = e.timestep_vec(t_unit) if lay["n_slot"] else vec0
        tmod = e.t_mod(vec0, vect, lay["n_clean"], lay["n_slot"])
        amask = e.action_mask(x.shape[0], lay["n_hist"], lay["n_verb"], lay["n_slot"], x.device)
        h = self.action_pass(pre, x, ids, tmod, amask)
        return e.read_heads(h, lay, vect)

    # -- training ------------------------------------------------------------
    def train_forward(self, batch: dict, objective: str, *, t_weight: bool = True) -> dict:
        """One joint step: video loss + verb logits + the slot prediction.

        `batch` is what `to_device_flux2` builds: prim_* targets plus `wam`
        (frames, text cache, proprio).  Under `flow` the slots are noised with
        FLUX.2's action scheduler; under `gauss`/`l2` the slot rows carry zeros
        at timestep 0 and the head's output is the mean.
        """
        pre = self.video_prefix(batch["wam"], with_target=True)
        slots = batch["slots"].float()
        B = slots.shape[0]
        dev = slots.device
        sch = self.wam.train_action_scheduler
        T = float(sch.num_train_timesteps)
        if objective == "flow":
            t = sch.sample_training_t(batch_size=B, device=dev, dtype=torch.float32)
            noise = torch.randn_like(slots)
            noisy = sch.add_noise(slots, noise, t)
            target = noise - slots
            t_unit = t / T
            weight = (sch.training_weight(t).to(dev, torch.float32) if t_weight
                      else torch.ones(B, device=dev))
        else:
            noisy = torch.zeros_like(slots)
            noise = target = None
            t_unit = torch.zeros(B, device=dev, dtype=torch.float32)
            weight = torch.ones(B, device=dev)
        out = self._action_forward(pre, batch.get("history"), batch["verb_input_ids"],
                                   batch["verb_id"], noisy, batch["slot_type"],
                                   batch["slot_mask"], t_unit)
        N, A, S = slots.shape[1:4]
        out["slot_pred"] = out.pop("slot_out").reshape(B, N, A, S, self.slot_dim)
        for k in ("verb_logits", "until_logits", "speed_logits", "verb_hidden"):
            out[k] = out[k].reshape(B, N, A, -1)
        out.update({"loss_video": pre["loss_video"], "noise": noise, "target": target,
                    "t_weight": weight, "pre": pre, "history": batch.get("history"),
                    "verb_in": batch["verb_input_ids"], "verb_cond": batch["verb_id"]})
        return out

    # -- inference-path slot heads (metrics + deployment) ---------------------
    def denoise(self, enc, noisy, slot_type, slot_mask, t_unit):
        out = self._action_forward(enc["pre"], enc.get("history"), enc["verb_in"], enc["verb_cond"],
                                   noisy, slot_type, slot_mask, t_unit)
        B, N, A, S = slot_type.shape
        return out["slot_out"].reshape(B, N, A, S, self.slot_dim)

    def regress_slots(self, enc, slot_type, slot_mask):
        x = torch.zeros((*tuple(slot_type.shape), self.slot_dim), device=slot_type.device,
                        dtype=torch.float32)
        t = torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)
        return self.denoise(enc, x, slot_type, slot_mask, t)

    @torch.no_grad()
    def sample_slots(self, enc, slot_type, slot_mask, *, n_steps: int = 4, generator=None):
        """FLUX.2's own inference schedule (shift 5, `n_steps` Euler steps) over
        the cached prefix -- `infer_action_flux2`'s loop with the slot head."""
        sch = self.wam.infer_action_scheduler
        dev = slot_type.device
        shape = (*tuple(slot_type.shape), self.slot_dim)
        gdev = dev if generator is None else generator.device
        x = torch.randn(shape, device=gdev, dtype=torch.float32, generator=generator).to(dev)
        ts, deltas = sch.build_inference_schedule(int(n_steps), device=dev, dtype=torch.float32)
        B = shape[0]
        T = float(sch.num_train_timesteps)
        for t, d in zip(ts, deltas):
            v = self.denoise(enc, x, slot_type, slot_mask, (t / T).expand(B))
            x = sch.step(v.float(), d, x)
        return x * slot_mask.unsqueeze(-1).to(x.dtype)

    @torch.no_grad()
    def encode(self, wam_batch: dict, history, *, bop: int | None = None) -> dict:
        """THE EXPENSIVE HALF at inference: one trunk prefill (no target) plus
        2N verb-only expert passes, each feeding back the verb just decoded."""
        pre = self.video_prefix(wam_batch, with_target=False)
        B, dev = pre["batch_size"], pre["device"]
        N = self.spec.n_lookahead
        n2 = N * 2
        bop = self.bop if bop is None else int(bop)
        verb_in = torch.full((B, 1), bop, dtype=torch.long, device=dev)
        t0 = torch.zeros(B, device=dev, dtype=torch.float32)
        vl, ul, sl, hh = [], [], [], []
        for k in range(n2):
            out = self._action_forward(pre, history, verb_in, None, None, None, None, t0)
            vl.append(out["verb_logits"][:, -1])
            ul.append(out["until_logits"][:, -1])
            sl.append(out["speed_logits"][:, -1])
            hh.append(out["verb_hidden"][:, -1])
            if k + 1 < n2:
                nxt = vl[-1].argmax(-1).clamp(0, self.expert.verb_embed.num_embeddings - 1)
                verb_in = torch.cat([verb_in, nxt[:, None]], dim=1)
        stack = lambda xs: torch.stack(xs, 1).reshape(B, N, 2, -1)  # noqa: E731
        verb_logits = stack(vl)
        return {"pre": pre, "history": history, "verb_in": verb_in,
                "verb_cond": verb_logits.argmax(-1),
                "verb_logits": verb_logits, "until_logits": stack(ul), "speed_logits": stack(sl),
                "verb_hidden": stack(hh),
                "anchor_pred": torch.zeros(B, N, 2, 3, device=dev)}


class Flux2PrimitiveTrainStep(PrimitiveTrainStep):
    """`PrimitiveTrainStep` for the FLUX.2 stack: one joint forward per step.

    The metrics (`waypoint_error_mm`, `waypoint_breakdown`, `chunk_error_mm`)
    are inherited; `_predict_slots` routes them to this policy's own
    inference path (regression, or FLUX.2's Euler schedule).  `k_repeat` is 1
    by construction: a second noising would be a second trunk forward.
    """

    def __init__(self, policy, spec, *, objective: str = "flow", weights=None,
                 verb_class_weight=None, kin=None, lambda_video: float = 0.5,
                 slot_t_weight: bool = True, infer_steps: int = 4, flow_pad_zero: bool = False):
        super().__init__(policy, spec, objective=objective, k_repeat=1, weights=weights,
                         verb_class_weight=verb_class_weight, kin=kin, flow_pad_zero=flow_pad_zero)
        self.lambda_video = float(lambda_video)
        self.slot_t_weight = bool(slot_t_weight)
        self.infer_steps = int(infer_steps)

    def forward(self, batch: dict):
        p = self.policy
        # flow_pad_zero: noise in every slot + supervision on every slot (see
        # PrimitiveTrainStep); only the tower input / flow loss see the ones
        # mask, the metrics keep the label mask.
        sm = batch["slot_mask"]
        if self.flow_pad_zero and self.objective == "flow":
            sm = torch.ones_like(sm)
            batch_in = dict(batch); batch_in["slot_mask"] = sm
        else:
            batch_in = batch
        out = p.train_forward(batch_in, self.objective, t_weight=self.slot_t_weight)
        slots, st = batch["slots"].float(), batch["slot_type"]
        sw = batch.get("slot_weight")
        dev = slots.device
        if self.objective == "flow":
            per = _flow_loss_per_sample(out["slot_pred"].float(), out["target"], sm, sw)
            slot_term = (per * out["t_weight"].to(per.dtype)).mean()
            mean_term, sig_term = slot_term, torch.zeros((), device=dev)
        elif self.objective == "gauss":
            slot_term, mean_term, sig_term = p.slot_gauss.decoupled_loss(
                out["slot_pred"].float(), slots, st, sm, slot_flow_loss, slot_weight=sw)
        else:
            slot_term = slot_flow_loss(out["slot_pred"].float(), slots, sm, slot_weight=sw)
            mean_term, sig_term = slot_term, torch.zeros((), device=dev)
        em = batch["elem_mask"]
        vm = batch.get("verb_mask", em)
        parts = {
            "slot": slot_term,
            "verb": verb_ce_loss(out["verb_logits"].float(), batch["verb_id"], vm,
                                 class_weight=self.verb_class_weight),
            "until": verb_ce_loss(out["until_logits"].float(),
                                  torch.zeros_like(batch["verb_id"]), em),
            "speed": verb_ce_loss(out["speed_logits"].float(), batch["speed_id"], em),
            # reported, and weighted OUTSIDE `PrimitiveLossWeights.combine`
            # (which only knows the primitive terms)
            "video": out["loss_video"],
        }
        loss = self.w.combine(parts) + self.lambda_video * out["loss_video"]
        enc = {k: out[k] for k in ("pre", "history", "verb_in", "verb_cond", "verb_logits",
                                   "until_logits", "speed_logits", "verb_hidden")}
        enc["anchor_pred"] = torch.zeros(*tuple(batch["verb_id"].shape), 3, device=dev)
        aux = {"enc": enc, "mean_term": mean_term, "sigma_term": sig_term, "depth_enc": None}
        return loss, parts, aux

    def _predict_slots(self, enc, batch, n_steps: int = 4):
        p = self.policy
        if self.objective in ("l2", "gauss"):
            return p.regress_slots(enc, batch["slot_type"], batch["slot_mask"]).float()
        sm = torch.ones_like(batch["slot_mask"]) if self.flow_pad_zero else batch["slot_mask"]
        return p.sample_slots(enc, batch["slot_type"], sm, n_steps=self.infer_steps).float()


class Flux2PrimitiveDecoder:
    """Deployment decode with the same output contract as `CachedPrimitiveDecoder`.

    -> dict with verb_id / speed_id / until_id / anchor / verb_logits / slots
    [B, N, 2, S, D] (normalised) / slot_type / slot_mask / elem_mask.
    """

    def __init__(self, policy: Flux2PrimitivePolicy, spec, text_cache_dir: str | None = None,
                 qwen_context_len: int = 128):
        self.p = policy
        self.spec = spec
        self.text_cache_dir = text_cache_dir
        self.qwen_context_len = int(qwen_context_len)

    def encode_instruction(self, task: str, device) -> tuple[torch.Tensor, torch.Tensor]:
        """(text_hidden_states [1, L, D], mask [1, L]) for one task string.

        The training-time text cache first (keyed on the WRAPPED prompt, as the
        dataset does), the online Qwen3 encoder otherwise (`load_text_encoder`).
        """
        prompt = DEFAULT_PROMPT.format(task=str(task))
        if self.text_cache_dir:
            hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            path = os.path.join(self.text_cache_dir,
                                "%s.qwen3_flux2_len%d.pt" % (hashed, self.qwen_context_len))
            if os.path.exists(path):
                payload = torch.load(path, map_location="cpu")
                return (payload["text_hidden_states"][None].to(device),
                        payload["text_attention_mask"].bool()[None].to(device))
        if getattr(self.p.wam, "text_encoder", None) is None:
            raise RuntimeError("no text cache entry for %r and no online text encoder "
                               "(build the policy with load_text_encoder=True)" % task)
        h, m = self.p.wam._encode_flux2_prompts([prompt])
        return h.to(device), m.to(device)

    @torch.no_grad()
    def decode(self, *, current_frame, text_hidden_states, text_attention_mask, proprio,
               history, slot_type, slot_mask, objective: str = "flow", n_steps: int = 4,
               generator=None, bop=None, extra_wam: dict | None = None):
        """current_frame [B, 3, H, W] in [-1, 1] (the training canvas);
        proprio [B, 2, P] already through the ProprioNormalizer; history [B, H, 2].
        `extra_wam` merges more `build_inputs_flux2` keys (pre-tokenised
        `ref_image_latents` / `ref_img_ids` when there is no VAE)."""
        p = self.p
        B = int(current_frame.shape[0])
        wam_batch = {"current_frame": current_frame, "text_hidden_states": text_hidden_states,
                     "text_attention_mask": text_attention_mask,
                     "proprio": proprio.reshape(B, -1).float()}
        if extra_wam:
            wam_batch.update(extra_wam)
        enc = p.encode(wam_batch, history, bop=bop)
        if objective in ("gauss", "l2"):
            z = p.regress_slots(enc, slot_type, slot_mask)
        else:
            z = p.sample_slots(enc, slot_type, slot_mask, n_steps=n_steps, generator=generator)
        N = self.spec.n_lookahead
        return {
            "verb_id": enc["verb_cond"],
            "speed_id": enc["speed_logits"].argmax(-1),
            "until_id": enc["until_logits"].argmax(-1),
            "anchor": enc["anchor_pred"],
            "verb_logits": enc["verb_logits"],
            "slots": z.float(),
            "slot_type": slot_type, "slot_mask": slot_mask,
            "elem_mask": torch.ones(B, N, 2, dtype=torch.bool, device=current_frame.device),
        }


# ── construction ─────────────────────────────────────────────────────────────
def load_wam_checkpoint(wam, path: str, log=print) -> None:
    """Initialise the trunk and the action DiT BLOCKS from an ImageWAM FLUX.2
    checkpoint (`{"mot": mot.state_dict(), ...}`, e.g. flux2-robotwin-069900.pt).

    The trunk must load exactly.  Of the action expert, the blocks, the
    timestep embedder, the modulations and the head's adaLN carry over; the
    IO (`action_encoder`, `head.linear`) is dropped -- it spoke 14-dim joint
    chunks.  The checkpoint's proprio encoder is 14-wide raw qpos and ours is
    2 x 10 TCP features, so it stays fresh too.
    """
    sd = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    st = sd["mot"] if isinstance(sd, dict) and "mot" in sd else sd
    vid = {k[len("mixtures.video."):]: v for k, v in st.items() if k.startswith("mixtures.video.")}
    missing, unexpected = wam.video_expert.load_state_dict(vid, strict=False)
    if missing or unexpected:
        raise RuntimeError("trunk did not load exactly from %s: %d missing (%s) %d unexpected (%s)"
                           % (path, len(missing), missing[:3], len(unexpected), unexpected[:3]))
    act = {k[len("mixtures.action."):]: v for k, v in st.items() if k.startswith("mixtures.action.")}
    keep = {}
    for k, v in act.items():
        if k.startswith(("double_blocks.", "single_blocks.", "time_in.",
                         "double_stream_modulation_img.", "single_stream_modulation.")):
            keep[k] = v
        elif k.startswith("head.adaLN_modulation."):
            keep["slot_head." + k[len("head."):]] = v
    missing, unexpected = wam.action_expert.load_state_dict(keep, strict=False)
    if unexpected:
        raise RuntimeError("action expert: unexpected keys %s" % list(unexpected)[:6])
    log("[flux2] init from %s (step %s): trunk %d tensors exact; action DiT %d tensors loaded, "
        "%d fresh (%s ...)" % (path, sd.get("step") if isinstance(sd, dict) else "?", len(vid),
                               len(keep), len(missing), [m.split(".")[0] for m in missing][:6]))


def build_flux2_primitive_policy(spec, *, flux2_model_path: str, ae_model_path: str,
                                 flux2_src_path: str | None = None, qwen_context_len: int = 128,
                                 proprio_dim: int = 2 * PROPRIO_DIM_PER_ARM,
                                 init_ckpt: str | None = None, device: str = "cuda",
                                 lambda_video: float = 0.5, mot_checkpoint_mixed_attn: bool = True,
                                 param_dtype=torch.float32, load_text_encoder: bool = False,
                                 log=print) -> Flux2PrimitivePolicy:
    """Assemble the stack the way `ImageWAM.from_flux2_klein_pretrained` does
    (klein-base-4b, no LoRA, no embodiment conditioning), with the primitive
    action expert in the MoT.  Trainable parameters end up in `param_dtype`
    (fp32 + autocast is the trainer's convention); the frozen VAE stays bf16.
    """
    ensure_flux2_importable(flux2_src_path)
    from safetensors.torch import load_file as load_sft
    from flux2.autoencoder import AutoEncoder, AutoEncoderParams

    from .flux2_video_expert import Flux2VideoExpert
    from .imagewam import ImageWAM
    from .mot import MoT

    video_expert = Flux2VideoExpert.from_pretrained(
        flux2_model_path=flux2_model_path, variant="klein-base-4b",
        flux2_src_path=flux2_src_path, device=device, torch_dtype=torch.bfloat16)
    expert = Flux2PrimitiveActionExpert(
        spec.n_lookahead, spec.n_history, spec.s_max, hidden_dim=1024,
        num_heads=int(video_expert.num_heads), attn_head_dim=int(video_expert.attn_head_dim),
        num_layers_double=int(video_expert.double_layers),
        num_layers_single=int(video_expert.single_layers), mlp_ratio=4.0,
        slot_dim=int(spec.slot_dim), n_slot_positions=max(64, int(spec.s_max))).to(device)
    mot = MoT(mixtures={"video": video_expert, "action": expert},
              mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn))
    with torch.device("meta"):
        ae = AutoEncoder(AutoEncoderParams())
    ae.load_state_dict(load_sft(str(ae_model_path), device=str(device)), strict=True, assign=True)
    ae = ae.to(device=device, dtype=torch.bfloat16).eval()
    ae.requires_grad_(False)
    from ...utils.model_specs import resolve_model_spec
    # Resolve once and record it: `_load_flux2_text_encoder_for_inference` reads
    # `flux2_qwen3_model_spec` back when the encoder is loaded lazily, so a hub
    # id stored here would fail on a compute node with no network.
    spec_name = resolve_model_spec(os.environ.get("FLUX2_QWEN3_MODEL_SPEC", "Qwen/Qwen3-4B"),
                                   near=flux2_model_path)
    text_encoder = None
    if load_text_encoder:
        from types import SimpleNamespace
        from transformers import AutoModelForCausalLM, AutoTokenizer
        qwen3 = AutoModelForCausalLM.from_pretrained(spec_name, torch_dtype=torch.bfloat16).to(device).eval()
        text_encoder = SimpleNamespace(model=qwen3, tokenizer=AutoTokenizer.from_pretrained(spec_name),
                                       max_length=int(qwen_context_len))
    wam = ImageWAM(
        video_expert=video_expert, action_expert=expert, mot=mot, vae=ae,
        text_encoder=text_encoder, tokenizer=None, text_dim=7680, proprio_dim=int(proprio_dim),
        device=device, torch_dtype=torch.bfloat16,
        video_train_shift=5.0, video_infer_shift=5.0, video_num_train_timesteps=1000,
        action_train_shift=5.0, action_infer_shift=5.0, action_num_train_timesteps=1000,
        loss_lambda_video=float(lambda_video), loss_lambda_action=1.0, stack="flux2",
        qwen_context_len=int(qwen_context_len), pack_proprio_after_text=True)
    wam.model_paths = {"flux2": flux2_model_path, "flux2_src": flux2_src_path, "ae": ae_model_path,
                       "action_dit": init_ckpt, "qwen3": spec_name}
    wam.flux2_qwen3_model_spec = spec_name
    wam.flux2_act_impl = "dit"
    if init_ckpt:
        load_wam_checkpoint(wam, init_ckpt, log=log)
    wam.mot.to(param_dtype)
    wam.proprio_encoder.to(param_dtype)
    pol = Flux2PrimitivePolicy(wam, spec, slot_dim=int(spec.slot_dim))
    log("[flux2] policy: trunk %.2fB, action expert %.0fM, proprio %d -> %d, params %s"
        % (sum(p.numel() for p in video_expert.parameters()) / 1e9,
           sum(p.numel() for p in expert.parameters()) / 1e6, int(proprio_dim), 7680,
           str(param_dtype).replace("torch.", "")))
    return pol
