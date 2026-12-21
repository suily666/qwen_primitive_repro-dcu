"""Qwen3-VL primitive policy + FLUX3 Image Klein as the slot denoiser and depth world model.

Design: docs/qwen_flux2_depth_wam_design_20261022_zh.md (user decisions 10-22). `--stack qwen_flux3`.

* Qwen3-VL-4B (LoRA) is unchanged: prompt, latent CoT, VerbHead. Its ActionTower is kept as a
  frozen 1-block STUB only because older code paths read `pol.tower.*`; it is never called.
* FLUX3 Klein (5.6B, trained in full) replaces the tower, PatchWAM style: the waypoint slots are
  IMAGE-MODE tokens of the FLUX3 trunk (parameter-free repeat codec into 128 channels, the trunk's
  own `emb_in["image"]` / `final_layer["image"]`), as in the 5484 FLUX3 `act_impl=patch` stack.
* Conditioning (text mode, through the trunk's own `txt_in`): Qwen hidden states of layers
  4,8,...,32 concatenated (= FLUX3's native Qwen3-VL-4B text-encoder recipe, 20480 wide) at the
  INSTRUCTION positions (before the first image, so image-free) and the latent-CoT positions, plus
  one proprio token. Qwen's hidden states at the CURRENT VIEWS' image positions go through `vis_in`
  (initialised as a copy of `txt_in`) -- readable ONLY by the slot rows.
* image_cond mode: the DA3 depth canvas of the current frame (VAE tokens, 288).
* Training only: the DA3 depth canvas where the current element ends (noisy, own timestep) is the
  WAM target, and it reads CLEAN ground-truth action tokens (the element's slots, t = 0) so the
  end state is determined (the old flux2_wam video loss oscillated because its future never saw
  the actions). The noisy slot rows never read those clean tokens.

Groups and who reads whom (row reads column; every group reads itself):
    F future depth (noisy) : T C A F          S slots (noisy)   : T C V S
    A action cond (clean)  : T C A            C current depth   : T C
    T text/CoT/proprio     : T C              V Qwen image toks : T C V
"""
from __future__ import annotations

import os
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flux3_video_expert import (COND_AXIS3, LATENT_CHANNELS, TEXT_OUTPUT_LAYERS, Flux3VideoExpert,
                                 _block_forward, import_flux3, load_trunk)
from .primitive_train_step import PrimitiveTrainStep

G_F, G_S, G_A, G_C, G_T, G_V = range(6)
READS = {G_F: (G_T, G_C, G_A, G_F), G_S: (G_T, G_C, G_V, G_S), G_A: (G_T, G_C, G_A),
         G_C: (G_T, G_C), G_T: (G_T, G_C), G_V: (G_T, G_C, G_V)}
CANVAS_HW = (288, 256)
ACTION_ID0 = 20.0                       # RoPE axis-0 offset of the slot tokens (5484: actions at 20)
VIDEO_SHIFT = 6.93                      # 5484's FLUX3 video schedule shift
# the frozen 1-block ActionTower stub (TowerConfig fields; layer_map = first tap only); the
# trainer and deploy_policy both build it from here so the checkpoint's tower.* keys match
STUB_TOWER = {"dim": 64, "num_heads": 8, "mlp_intermediate": 128}


class Prof:
    """Opt-in CUDA-synchronised sub-phase timing (12_train IW_PROFILE_STEPS). `on` is set per
    step by the trainer; `acc` collects seconds per name; `bwd_flux_done` is the wall time at which
    the gradient reached the Qwen features (= the FLUX3 part of the backward is finished)."""
    on = False
    acc: dict = {}
    bwd_flux_done = 0.0

    @classmethod
    def timed(cls, name, fn, *a, **k):
        if not cls.on:
            return fn(*a, **k)
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        cls.acc[name] = cls.acc.get(name, 0.0) + time.perf_counter() - t
        return out

    @classmethod
    def grad_mark(cls, *tensors):
        """Record when the gradient of `tensors` arrives (latest one wins)."""
        if not cls.on or not torch.is_grad_enabled():
            return

        def hook(g):
            torch.cuda.synchronize()
            cls.bwd_flux_done = max(cls.bwd_flux_done, time.perf_counter())
            return g
        for t in tensors:
            if t is not None and t.requires_grad:
                t.register_hook(hook)


def read_matrix(device) -> torch.Tensor:
    m = torch.zeros(6, 6, dtype=torch.bool, device=device)
    for r, cols in READS.items():
        for c in cols:
            m[r, c] = True
    return m


class SlotCodec:
    """Parameter-free slot <-> 128-channel token (each of D dims repeated r = 128 // D times,
    zero-padded), decoded by averaging the copies -- the 5484 action-as-patch codec, for slots."""

    def __init__(self, slot_dim: int, width: int = LATENT_CHANNELS):
        self.d, self.width = int(slot_dim), int(width)
        self.r = self.width // self.d
        if self.r < 1:
            raise ValueError("slot_dim %d wider than %d" % (self.d, self.width))

    def encode(self, x: torch.Tensor) -> torch.Tensor:          # [..., D] -> [..., 128]
        y = x.unsqueeze(-1).expand(*x.shape, self.r).reshape(*x.shape[:-1], self.d * self.r)
        return F.pad(y, (0, self.width - self.d * self.r))

    def decode(self, y: torch.Tensor) -> torch.Tensor:          # [..., 128] -> [..., D]
        return y[..., :self.d * self.r].float().reshape(*y.shape[:-1], self.d, self.r).mean(-1)


class Flux3SlotHead(nn.Module):
    """The FLUX3 trunk + the few new projections. The VAE is a plain attribute (frozen, outside
    the checkpoint and the optimiser)."""

    def __init__(self, trunk, *, slot_dim: int, verb_dim: int, proprio_dim: int,
                 n_cur_images: int = 3):
        super().__init__()
        self.trunk = trunk
        hid = int(trunk.txt_in.out_features)
        txt_w = int(trunk.txt_in.in_features)
        self.codec = SlotCodec(slot_dim)
        self.n_cur_images = int(n_cur_images)
        self.vis_in = nn.Linear(txt_w, hid, bias=False)
        with torch.no_grad():
            self.vis_in.weight.copy_(trunk.txt_in.weight.to(self.vis_in.weight.dtype))
        self.proprio_in = nn.Linear(int(proprio_dim), txt_w, bias=False)
        self.verb_in = nn.Linear(int(verb_dim), hid, bias=False)
        nn.init.zeros_(self.verb_in.weight)
        self.arm_emb = nn.Parameter(torch.zeros(2, hid))
        object.__setattr__(self, "ae", None)
        from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
        object.__setattr__(self, "video_sched", WanContinuousFlowMatchScheduler(1000, VIDEO_SHIFT))

    # ------------------------------------------------------------------ build
    @classmethod
    def from_pretrained(cls, model_path: str, *, slot_dim: int, verb_dim: int, proprio_dim: int,
                        device, grad_checkpoint: bool = True, dtype=torch.bfloat16):
        _, f3_ae = import_flux3()
        root = model_path.rstrip("/")
        trunk, flow_map = load_trunk(root, "cpu", dtype)
        if flow_map:
            raise ValueError("%s is the flow-map checkpoint; use klein-base" % root)
        trunk.gradient_checkpointing = bool(grad_checkpoint)
        head = cls(trunk, slot_dim=slot_dim, verb_dim=verb_dim, proprio_dim=proprio_dim).to(device)
        from safetensors.torch import load_file
        ae = f3_ae.AutoEncoder()
        ae.load_state_dict(load_file(os.path.join(root, "ae.safetensors"), device="cpu"), strict=True)
        ae.requires_grad_(False)
        ae.eval()
        head.attach_ae(ae.to(device=device, dtype=torch.bfloat16))
        return head

    def attach_ae(self, ae):
        object.__setattr__(self, "ae", ae)

    # ------------------------------------------------------------------ VAE
    @torch.no_grad()
    def encode_depth(self, canvas: torch.Tensor) -> torch.Tensor:
        """[B, 288, 256] in [-1, 1] -> [B, 288, 128] tokens: gray x3 through the FLUX3 AE, same
        arithmetic as `Flux3VideoExpert.encode_image_tokens` (posterior mean, 2x2 patchify, BN)."""
        ae = self.ae
        if ae is None:
            raise RuntimeError("qwen_flux3: no autoencoder attached")
        B, H, W = canvas.shape
        h, w = Flux3VideoExpert.latent_shape(H, W)
        img = canvas.unsqueeze(1).expand(-1, 3, -1, -1)
        p0 = next(ae.parameters())
        with torch.autocast("cuda", enabled=False):
            mean, _ = ae.encoder(img.to(device=p0.device, dtype=p0.dtype)).chunk(2, dim=1)
            E = mean.shape[1]
            z = mean.reshape(B, E, h, 2, w, 2).permute(0, 1, 3, 5, 2, 4).reshape(B, LATENT_CHANNELS, h, w)
            z = F.batch_norm(z.float(), ae.bn.running_mean.float(), ae.bn.running_var.float(),
                             training=False, eps=ae.bn_eps)
        return z.permute(0, 2, 3, 1).reshape(B, h * w, LATENT_CHANNELS)

    # ------------------------------------------------------------------ Qwen features
    def qwen_features(self, pol, enc: dict, proprio: torch.Tensor) -> dict:
        """Gather Qwen hidden states (FLUX3's 8-layer recipe) at the instruction, latent-CoT and
        current-view image positions. Cached in `enc` (sampling calls denoise repeatedly)."""
        if "_f3_feats" in enc:
            return enc["_f3_feats"]
        hs = enc.get("hs")
        if hs is None:
            raise RuntimeError("qwen_flux3: encode() returned no hidden states")
        last = enc["last"]
        B, L, H = last.shape
        dev = last.device
        vis = enc["visual_pos_masks"].bool()
        am = enc["ctx_mask"].bool()
        first = torch.where(vis.any(1), vis.float().argmax(1), torch.full((B,), L, device=dev))
        pos = torch.arange(L, device=dev)[None]
        instr = (pos < first[:, None]) & am
        n_i = instr.sum(1)
        Li = max(1, int(n_i.max()))
        # left-aligned gather of the instruction tokens (in order), padded on the right
        order = torch.argsort((~instr).float() * (L + 1) + pos.float(), dim=1)[:, :Li]
        i_mask = torch.arange(Li, device=dev)[None] < n_i[:, None]
        # current views only: the first n_cur_images images of each sample
        thw = enc["image_grid_thw"]
        merge = int(enc["merge"])
        per_img = (thw[:, 0] * thw[:, 1] * thw[:, 2] // (merge * merge)).tolist()
        n_img = len(per_img) // B
        if n_img * B != len(per_img):
            raise RuntimeError("qwen_flux3: %d images over %d samples" % (len(per_img), B))
        sizes = per_img[:n_img]
        if any(per_img[b * n_img:(b + 1) * n_img] != sizes for b in range(B)):
            raise RuntimeError("qwen_flux3: image grids differ across the batch")
        n_v = int(sum(sizes[:self.n_cur_images]))
        vpos = torch.stack([torch.nonzero(vis[b]).squeeze(1)[:n_v] for b in range(B)])
        lpos = pol.latent_positions(enc["verb_positions"]) if pol.n_latent else None

        def gather(p):                                         # [B, n] -> [B, n, 8 * H]
            idx = p[..., None].expand(-1, -1, H)
            return torch.cat([hs[k].gather(1, idx) for k in TEXT_OUTPUT_LAYERS], dim=-1)

        txt, tmask = [gather(order)], [i_mask]
        if lpos is not None:
            txt.append(gather(lpos))
            tmask.append(torch.ones(lpos.shape, dtype=torch.bool, device=dev))
        prop = self.proprio_in(proprio.reshape(B, -1).to(self.proprio_in.weight.dtype))
        txt.append(prop[:, None].to(txt[0].dtype))
        tmask.append(torch.ones(B, 1, dtype=torch.bool, device=dev))
        feats = {"text": torch.cat(txt, 1), "text_mask": torch.cat(tmask, 1),
                 "vis": gather(vpos), "verb": enc["verb_hidden"][:, 0]}     # verb [B, 2, H]
        enc["_f3_feats"] = feats
        return feats

    # ------------------------------------------------------------------ trunk pass
    def joint(self, feats: dict, cond_lat: torch.Tensor, slots_noisy: torch.Tensor,
              t_slot: torch.Tensor, fut_noisy: Optional[torch.Tensor] = None,
              t_fut: Optional[torch.Tensor] = None, act_clean: Optional[torch.Tensor] = None,
              return_hidden: bool = False):
        """slots_noisy [B, 2, S, D] at t_slot [B] in [0, 1] (1 = noise); optional future depth tokens
        [B, 288, 128] at t_fut [B] with the clean action slots [B, 2, S, D].
        -> (v_slots [B, 2, S, D], v_future [B, 288, 128] or None)."""
        f3_dit, _ = import_flux3()
        tr = self.trunk
        B, A, S, D = slots_noisy.shape
        dev = slots_noisy.device
        wdt = tr.time_in.in_layer.weight.dtype
        verb = self.verb_in(feats["verb"].to(wdt))                       # [B, 2, hid]

        def slot_tokens(x):
            tok = tr.emb_in["image"](self.codec.encode(x.float()).to(wdt))   # [B, 2, S, hid]
            tok = tok + verb[:, :, None] + self.arm_emb[None, :, None].to(wdt)
            return tok.reshape(B, A * S, -1)

        def slot_ids():
            ids = torch.zeros(A, S, 4, device=dev)
            ids[..., 0] = ACTION_ID0
            ids[..., 1] = torch.arange(A, device=dev, dtype=torch.float32)[:, None]
            ids[..., 3] = torch.arange(S, device=dev, dtype=torch.float32)[None]
            return ids.reshape(1, A * S, 4).expand(B, -1, -1)

        hgt, wid = CANVAS_HW[0] // 16, CANVAS_HW[1] // 16
        img_x, img_ids, img_g = [], [], []          # image mode: [F | S | A]
        if fut_noisy is not None:
            img_x.append(tr.emb_in["image"](fut_noisy.to(wdt)))
            img_ids.append(Flux3VideoExpert.image_ids(B, hgt, wid, 0.0, dev))
            img_g.append(torch.full((fut_noisy.shape[1],), G_F, device=dev))
        img_x.append(slot_tokens(slots_noisy))
        img_ids.append(slot_ids())
        img_g.append(torch.full((A * S,), G_S, device=dev))
        if act_clean is not None:
            img_x.append(slot_tokens(act_clean))
            img_ids.append(slot_ids())
            img_g.append(torch.full((A * S,), G_A, device=dev))
        x_img, ids_img, g_img = torch.cat(img_x, 1), torch.cat(img_ids, 1), torch.cat(img_g)
        x_cond = tr.emb_in["image_cond"](cond_lat.to(wdt))  # cond mode: current depth
        ids_cond = Flux3VideoExpert.image_ids(B, hgt, wid, COND_AXIS3, dev)
        g_cond = torch.full((cond_lat.shape[1],), G_C, device=dev)
        x_t = tr.txt_in(feats["text"].to(wdt))              # text mode: [T | V]
        x_v = self.vis_in(feats["vis"].to(wdt))
        x_txt = torch.cat([x_t, x_v], 1)
        Lt = x_txt.shape[1]
        ids_txt = Flux3VideoExpert.text_ids(B, Lt, dev)
        g_txt = torch.cat([torch.full((x_t.shape[1],), G_T, device=dev),
                           torch.full((x_v.shape[1],), G_V, device=dev)])
        key_txt = torch.cat([feats["text_mask"].to(dev),
                             torch.ones(B, x_v.shape[1], dtype=torch.bool, device=dev)], 1)

        # one timestep vector per group: F at t_fut, S at t_slot, everything else at 0
        tv = {G_S: t_slot.float().reshape(B)}
        if t_fut is not None:
            tv[G_F] = t_fut.float().reshape(B)
        zero = torch.zeros(B, device=dev)
        vec0 = tr.time_in(f3_dit.timestep_embedding(zero).to(wdt))
        vecs = {g: tr.time_in(f3_dit.timestep_embedding(t).to(wdt)) for g, t in tv.items()}

        def per_token(groups, fn):
            """fn(vec [B, hid]) -> tensor or tuple of [B, hid]; laid out along `groups`."""
            uniq = sorted(set(groups.tolist()))
            outs = [fn(vecs.get(g, vec0)) for g in uniq]
            sel = torch.searchsorted(torch.tensor(uniq, device=dev), groups)
            if isinstance(outs[0], tuple):
                return tuple(torch.stack([o[i] for o in outs], 1)[:, sel] for i in range(len(outs[0])))
            return torch.stack(outs, 1)[:, sel]

        early_img = per_token(g_img, tr.early_stream_modulations["image"])
        early_cond = tuple(p.unsqueeze(1) for p in tr.early_stream_modulations["image_cond"](vec0))
        early_txt = tuple(p.unsqueeze(1) for p in tr.early_stream_modulations["txt"](vec0))
        Ni, Nc = g_img.numel(), g_cond.numel()
        s_img = per_token(g_img, tr.single_stream_modulations["image"])
        s_cond = tuple(p.unsqueeze(1).expand(-1, Nc, -1)
                       for p in tr.single_stream_modulations["image_cond"](vec0))
        s_txt = tuple(p.unsqueeze(1).expand(-1, Lt, -1)
                      for p in tr.single_stream_modulations["txt"](vec0))
        single = tuple(torch.cat([a, b, c], 1) for a, b, c in zip(s_img, s_cond, s_txt))

        R = read_matrix(dev)
        g_all = torch.cat([g_img, g_cond, g_txt])
        keys = torch.cat([torch.ones(B, Ni + Nc, dtype=torch.bool, device=dev), key_txt], 1)
        full = R[g_all][:, g_all][None] & keys[:, None, :]                    # [B, L, L]
        m_img, m_txt = full[:, :Ni, :Ni], full[:, Ni + Nc:, Ni + Nc:]
        m_img = None if bool(m_img.all()) else m_img[:, None]
        m_txt = None if bool(m_txt.all()) else m_txt[:, None]
        m_all = None if bool(full.all()) else full[:, None]

        def run(fn, *args):
            if tr.gradient_checkpointing and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                return checkpoint(fn, *args, use_reentrant=False)
            return fn(*args)

        fr_img, fr_cond, fr_txt = (f3_dit.rope_embed(ids_img), f3_dit.rope_embed(ids_cond),
                                   f3_dit.rope_embed(ids_txt))
        for d in range(len(tr.txt_mode_blocks)):
            x_img = run(_block_forward, tr.content_mode_blocks["image"][d], x_img, fr_img, m_img,
                        early_img)
            x_cond = run(_block_forward, tr.content_mode_blocks["image_cond"][d], x_cond, fr_cond,
                         None, early_cond)
            x_txt = run(_block_forward, tr.txt_mode_blocks[d], x_txt, fr_txt, m_txt, early_txt)
        h = torch.cat([x_img, x_cond, x_txt], 1)
        freqs = f3_dit.rope_embed(torch.cat([ids_img, ids_cond, ids_txt], 1))
        for block in tr.single_blocks:
            h = run(_block_forward, block, h, freqs, m_all, single)
        if return_hidden:                                                    # tests
            return h, g_all
        vec_img = per_token(g_img, lambda v: v)                              # [B, Ni, hid]
        out = tr.final_layer["image"](h[:, :Ni], vec_img)                    # [B, Ni, 128]
        n_f = 0 if fut_noisy is None else fut_noisy.shape[1]
        v_fut = out[:, :n_f] if n_f else None
        v_slots = self.codec.decode(out[:, n_f:n_f + A * S]).reshape(B, A, S, D)
        return v_slots, v_fut

    # ------------------------------------------------------------------ policy hook
    def denoise(self, pol, enc: dict, noisy_slots, slot_type, slot_mask, timestep):
        """Drop-in for the ActionTower call in `Qwen3VLPrimitivePolicy.denoise` (N = 1).

        `pol._flux3_inputs` (set by the train step / deploy decoder) carries `depth_cur`
        [B, 288, 256] and `proprio` [B, 2, P]; with `want_video` (consumed on first use) also
        `depth_end` [B, 288, 256] and `act` (the GT slots [B, N, 2, S, D])."""
        inp = getattr(pol, "_flux3_inputs", None)
        if not inp or "depth_cur" not in inp:
            raise RuntimeError("qwen_flux3: pol._flux3_inputs['depth_cur'] is not set")
        B, N = noisy_slots.shape[:2]
        if N != 1:
            raise ValueError("qwen_flux3 is built for n_lookahead = 1, got %d" % N)
        fresh = "_f3_feats" not in enc
        feats = Prof.timed("fwd_f3_feats", self.qwen_features, pol, enc, inp["proprio"])
        if fresh:
            Prof.grad_mark(feats["text"], feats["vis"], feats["verb"])
        if "_f3_cond" not in enc:
            enc["_f3_cond"] = Prof.timed("fwd_vae_cur", self.encode_depth, inp["depth_cur"])
        t_slot = timestep.float().reshape(B) / float(pol.tower.cfg.num_train_timesteps)
        fut = t_fut = act = noise = x0 = tq = None
        want = bool(inp.pop("want_video", False))
        if want:
            x0 = Prof.timed("fwd_vae_end", self.encode_depth, inp["depth_end"]).float()
            tq = self.video_sched.sample_training_t(B, x0.device, torch.float32)
            noise = torch.randn_like(x0)
            fut = self.video_sched.add_noise(x0, noise, tq)
            t_fut = tq / 1000.0
            act = inp["act"][:, 0]
        v_slots, v_fut = Prof.timed("fwd_f3_joint", self.joint, feats, enc["_f3_cond"],
                                    noisy_slots[:, 0], t_slot, fut_noisy=fut, t_fut=t_fut,
                                    act_clean=act)
        if want:
            per = F.mse_loss(v_fut.float(), noise - x0, reduction="none").flatten(1).mean(1)
            w = self.video_sched.training_weight(tq).to(per.device, per.dtype)
            pol._flux3_video_loss = (per * w).mean()
        return v_slots[:, None]


def attach_flux3(pol, head: Flux3SlotHead):
    """Register the FLUX3 head on a built Qwen3VLPrimitivePolicy and freeze its stub tower."""
    pol.flux3_head = head
    pol.tower.requires_grad_(False)
    pol._flux3_inputs = None
    pol._flux3_video_loss = None
    return pol


class QwenFlux3TrainStep(PrimitiveTrainStep):
    """PrimitiveTrainStep + the FLUX3 depth term. k_repeat is forced to 1: one joint trunk pass per
    step serves both the slot flow term and the video term."""

    def __init__(self, *a, lambda_video: float = 0.5, **k):
        k["k_repeat"] = 1
        super().__init__(*a, **k)
        self.lambda_video = float(lambda_video)

    def forward(self, batch: dict):
        p = self.policy
        want = self.lambda_video > 0 and "depth_end" in batch
        p._flux3_inputs = {"depth_cur": batch["depth_cur"], "proprio": batch["proprio"],
                           "depth_end": batch.get("depth_end"), "act": batch["slots"],
                           "want_video": want}
        p._flux3_video_loss = None
        if Prof.on:
            # time the Qwen encode() (one backbone pass) inside the parent's forward
            enc_fn = p.encode
            p.encode = lambda *a, **k: Prof.timed("fwd_qwen_encode", enc_fn, *a, **k)
            try:
                loss, parts, aux = super().forward(batch)
            finally:
                del p.encode
        else:
            loss, parts, aux = super().forward(batch)
        vl = p._flux3_video_loss
        if want:
            if vl is None:
                raise RuntimeError("qwen_flux3: the video term did not fire")
            loss = loss + self.lambda_video * vl
            parts["video"] = vl.detach()
        return loss, parts, aux
