"""VGGT-WAM: VGGT-Omega vision-action model, co-trained with FLUX 3 Klein (WAM),
with the WAM's FUTURE features distilled into VGGT.

Plan doc (source of truth): docs/vggt_backbone_flux3_reverse_distill_plan_20261020_zh.md

Deployed model = VGGT-Omega (+ text cross-attention) + a shared action expert. FLUX 3
exists only at training time:

    VGGT path   views(3 cams, 240x320) --VGGT(+text xattn)--> per-layer states
                --per-layer K/V adapters--> expert context            -> L_act_vggt
    FLUX 3 path [future canvas | current canvas | text+proprio] --trunk--> per-block K/V
                of the stable PREFIX (current canvas + text + proprio; the ImageWAM
                FLUX.2 rule: the action never reads the noisy future tokens)
                -> expert context (same expert)                       -> L_act_flux3
                trunk output on the future canvas (3 RGB + head depth) -> L_video
    VGGT recon  VGGT-Omega's own released loss on the current frame    -> L_recon (0.01)
    distill     VGGT final tokens --predictor--> flux3 future-token features (stop-grad)

The action expert is the FLUX.2 `act_impl: dit` action DiT layout (hidden 1024, 24 heads x
128, 5 double + 20 single blocks, mlp 4) = ~0.63B, re-implemented here so it does not
depend on the flux2 checkout. It is a MoT expert: its 16 action tokens attend to their own
K/V plus the backbone's K/V at the mapped layer; the backbone never reads the actions.
FLUX 3 has the same attention layout (24 x 128), so its K/V are used directly; VGGT
(16 x 64, width 1024) goes through one K/V adapter per expert layer.

Modes: `vggt_only` (E0/E1: no FLUX 3 trunk/VAE, only its text encoder) and `joint`
(E2/E3). Every extra is opt-in through the constructor; nothing here touches the 5484
FLUX 3 patch stack.

Ensemble (plan doc §10, E5; `ensemble=True`, joint only): a third expert pass reads
[VGGT context ; FLUX 3 prefix context] (source id 2) and is the deployed path
(`deploy_source="both"`: VGGT + one FLUX 3 prefix pass per chunk + 10 expert steps).
`fusion_blocks` adds VGGT -> FLUX 3 zero-init cross-attention after those single blocks
(image + condition tokens read the depth-matched VGGT state; one-way, no cycle).

Action depth input (plan doc §11, D1/D2; `action_depth_input`, default `none`): the
VGGT dense (depth) head's fused feature map -- the last features before its depth/conf
projections, 256 ch at 1/4 resolution, i.e. depth features predicted from RGB, never
simulator depth -- is pooled to the patch grid and given to the expert as extra context
tokens: `concat` = [VGGT tokens ; depth tokens] concatenated along the sequence (D1), `only` = depth tokens instead of the
VGGT tokens (D2; text + proprio stay). All three cameras, wrists included. The dense head
then runs at deploy too; with recon on, the recon depth is computed from the SAME fused map.
"""
from __future__ import annotations

import contextlib
import copy
import math
import os
import sys
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from imagewam.utils.logging_config import get_logger

from .flux3_video_expert import (COND_AXIS3, IMAGE_ROPE_SCALE, LATENT_CHANNELS, Flux3VideoExpert,
                                 import_flux3)
from .geo_encoder import TextXAttn
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)

VGGT_DIM = 1024
#: VGGT-Omega aggregator: global blocks 2/6/9/14/20 are register-only, so text goes after
#: full global blocks only.
DEFAULT_TEXT_BLOCKS = (3, 7, 11, 15, 19, 23)
ACTION_ROPE_AXIS0 = 20.0     # same action ids as the FLUX 3 patch codec: (20, 0, 0, step)


def _even_map(n_out: int, n_in: int) -> list[int]:
    """n_out indices spread evenly over range(n_in), first -> 0, last -> n_in - 1."""
    if n_out == 1:
        return [n_in - 1]
    return [int(round(j * (n_in - 1) / (n_out - 1))) for j in range(n_out)]


# ============================================================================ expert

class _RMS(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))


def _norm_rope(x, scale, freqs):
    """FLUX 3's RMSNorm + RoPE (the trunk's own arithmetic); freqs None = norm only."""
    f3_dit, _ = import_flux3()
    if freqs is None:
        xf = x.float()
        return (xf * xf.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * scale.float()).to(x.dtype)
    return f3_dit.rmsnorm_rope(x, scale, freqs)


class _DoubleBlock(nn.Module):
    """FLUX.2 slim double block (img side only), adaLN with 6 modulation vectors."""

    def __init__(self, hidden, heads, head_dim, mlp_ratio):
        super().__init__()
        self.h, self.hd = heads, head_dim
        A = heads * head_dim
        mlp = int(round(hidden * mlp_ratio))
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(hidden, 3 * A, bias=False)
        self.q_norm, self.k_norm = _RMS(head_dim), _RMS(head_dim)
        self.proj = nn.Linear(A, hidden, bias=False)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.mlp_in = nn.Linear(hidden, 2 * mlp, bias=False)
        self.mlp_out = nn.Linear(mlp, hidden, bias=False)

    def qkv_of(self, x, mod, freqs):
        (s1, c1, g1), _ = mod
        B, L, _ = x.shape
        q, k, v = self.qkv((1 + c1) * self.norm1(x) + s1).reshape(B, L, 3, self.h, self.hd) \
            .permute(2, 0, 3, 1, 4)
        return _norm_rope(q, self.q_norm.scale, freqs), _norm_rope(k, self.k_norm.scale, freqs), v

    def post(self, x, attn, mod):
        (_, _, g1), (s2, c2, g2) = mod
        x = x + g1 * self.proj(attn)
        a, b = self.mlp_in((1 + c2) * self.norm2(x) + s2).chunk(2, dim=-1)
        return x + g2 * self.mlp_out(F.silu(a) * b)


class _SingleBlock(nn.Module):
    """FLUX.2 slim single block: fused qkv+mlp in, fused attn+mlp out, 3 mod vectors."""

    def __init__(self, hidden, heads, head_dim, mlp_ratio):
        super().__init__()
        self.h, self.hd = heads, head_dim
        A = heads * head_dim
        self.mlp = int(round(hidden * mlp_ratio))
        self.A = A
        self.pre_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.linear1 = nn.Linear(hidden, 3 * A + 2 * self.mlp, bias=False)
        self.linear2 = nn.Linear(A + self.mlp, hidden, bias=False)
        self.q_norm, self.k_norm = _RMS(head_dim), _RMS(head_dim)

    def qkv_of(self, x, mod, freqs):
        s, c, _ = mod
        B, L, _ = x.shape
        y = self.linear1((1 + c) * self.pre_norm(x) + s)
        qkv, m = torch.split(y, [3 * self.A, 2 * self.mlp], dim=-1)
        self._m = m
        q, k, v = qkv.reshape(B, L, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        return _norm_rope(q, self.q_norm.scale, freqs), _norm_rope(k, self.k_norm.scale, freqs), v

    def post(self, x, attn, mod):
        _, _, g = mod
        a, b = self._m.chunk(2, dim=-1)
        self._m = None
        return x + g * self.linear2(torch.cat([attn, F.silu(a) * b], dim=-1))


class _Modulation(nn.Module):
    def __init__(self, hidden, n):
        super().__init__()
        self.n = n
        self.lin = nn.Linear(hidden, n * hidden, bias=False)

    def forward(self, vec):
        out = self.lin(F.silu(vec))[:, None, :].chunk(self.n, dim=-1)
        if self.n == 6:
            return (out[0], out[1], out[2]), (out[3], out[4], out[5])
        return out


class SharedActionExpert(nn.Module):
    """FLUX.2-layout action DiT (~0.63B at the defaults) that reads an external K/V context.

    forward(noisy_action [B,T,A], t [B] in [0,1], ctx [(k, v, mask)] * n_layers, source)
    -> velocity [B,T,A]. `ctx[l]` = (k [B,H,Lc,D], v [B,H,Lc,D], key_mask [B,Lc] bool | None),
    already normed (and roped where the backbone ropes them).
    """

    def __init__(self, action_dim=14, hidden=1024, heads=24, head_dim=128, n_double=5,
                 n_single=20, mlp_ratio=4.0, max_horizon=64, n_sources=3):
        super().__init__()
        self.action_dim, self.hidden = int(action_dim), int(hidden)
        self.heads, self.head_dim = int(heads), int(head_dim)
        self.max_horizon = int(max_horizon)
        f3_dit, _ = import_flux3()
        self.action_in = nn.Linear(self.action_dim, hidden)
        self.time_in = nn.Sequential(nn.Linear(256, hidden, bias=False), nn.SiLU(),
                                     nn.Linear(hidden, hidden, bias=False))
        self.source_embed = nn.Embedding(int(n_sources), hidden)
        nn.init.zeros_(self.source_embed.weight)
        self.double_mod = _Modulation(hidden, 6)
        self.single_mod = _Modulation(hidden, 3)
        self.double_blocks = nn.ModuleList(
            [_DoubleBlock(hidden, heads, head_dim, mlp_ratio) for _ in range(int(n_double))])
        self.single_blocks = nn.ModuleList(
            [_SingleBlock(hidden, heads, head_dim, mlp_ratio) for _ in range(int(n_single))])
        self.out_norm = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.out_mod = nn.Linear(hidden, 2 * hidden, bias=False)
        self.out = nn.Linear(hidden, self.action_dim, bias=False)

    @property
    def n_layers(self):
        return len(self.double_blocks) + len(self.single_blocks)

    def action_freqs(self, B, T, device):
        f3_dit, _ = import_flux3()
        ids = torch.zeros(B, T, 4, device=device, dtype=torch.float32)
        ids[..., 0] = ACTION_ROPE_AXIS0
        ids[..., 3] = torch.arange(T, device=device, dtype=torch.float32)
        return f3_dit.rope_embed(ids)

    def forward(self, noisy_action, t, ctx, source: int):
        f3_dit, _ = import_flux3()
        B, T, _ = noisy_action.shape
        if T > self.max_horizon:
            raise ValueError("action horizon %d > %d" % (T, self.max_horizon))
        if len(ctx) != self.n_layers:
            raise ValueError("expert has %d layers, got %d context entries" % (self.n_layers, len(ctx)))
        dt = self.action_in.weight.dtype
        x = self.action_in(noisy_action.to(dt))
        vec = self.time_in(f3_dit.timestep_embedding(t.reshape(B).float()).to(dt))
        vec = vec + self.source_embed.weight[int(source)].to(dt)[None]
        dmod, smod = self.double_mod(vec), self.single_mod(vec)
        freqs = self.action_freqs(B, T, x.device)
        blocks = [(b, dmod) for b in self.double_blocks] + [(b, smod) for b in self.single_blocks]
        for (blk, mod), (ck, cv, cmask) in zip(blocks, ctx):
            q, k, v = blk.qkv_of(x, mod, freqs)
            K = torch.cat([ck.to(k.dtype), k], dim=2)
            V = torch.cat([cv.to(v.dtype), v], dim=2)
            mask = None
            if cmask is not None and not bool(cmask.all()):
                mask = torch.cat([cmask.bool(), torch.ones(B, T, dtype=torch.bool, device=x.device)],
                                 dim=1)[:, None, None, :]
            a = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
            x = blk.post(x, a.transpose(1, 2).reshape(B, T, -1), mod)
        shift, scale = self.out_mod(F.silu(vec))[:, None, :].chunk(2, dim=-1)
        return self.out((1 + scale) * self.out_norm(x) + shift)


# ============================================================================ VGGT

class VggtBackbone(nn.Module):
    """Trainable VGGT-Omega whose aggregator also reads text (gated cross-attention after
    chosen FULL global blocks) and exposes every depth step's tokens.

    The aggregator loop below is `Aggregator.forward` verbatim (frame block, inter-frame
    block, cached-layer outputs for the heads) plus two additions: the text cross-
    attention after `text_blocks`, and `states[i]` = the tokens after depth step i.
    """

    def __init__(self, ckpt, src, text_dim=VGGT_DIM, text_blocks=DEFAULT_TEXT_BLOCKS,
                 recon_heads=False, grad_checkpoint=True, device="cuda", log=logger.info,
                 dense_head=False):
        super().__init__()
        if src and src not in sys.path:
            sys.path.insert(0, src)
        from vggt_omega.models import VGGTOmega
        from vggt_omega.models.layers.rope_position_encoding import RopePositionEmbedding

        self.recon_heads = bool(recon_heads)
        # dense_head: the depth head without the camera head (action depth input at deploy)
        self.has_dense = self.recon_heads or bool(dense_head)
        self.vggt = VGGTOmega(enable_camera=self.recon_heads, enable_depth=self.has_dense)
        res = self.vggt.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
        missing = list(getattr(res, "missing_keys", []))
        hm = [k for k in missing if k.startswith(("camera_head.", "dense_head."))]
        if hm:
            raise RuntimeError("VGGT checkpoint lacks head weights %s" % hm[:3])
        other = [k for k in missing if not k.startswith(("camera_head.", "dense_head."))]
        if other:
            raise RuntimeError("VGGT checkpoint lacks aggregator weights %s" % other[:3])
        agg = self.vggt.aggregator
        agg.use_checkpoint = bool(grad_checkpoint)
        for n, p in self.vggt.named_parameters():
            if "text" in n or "align" in n:          # released alignment tokens: unreachable
                p.requires_grad_(False)
        # RoPE periods must stay fp32 through a bf16 cast of the module (DeepSpeed bf16);
        # keep fp32 copies outside the buffer system and restore them every forward.
        self._rope_mods = [m for m in self.vggt.modules() if isinstance(m, RopePositionEmbedding)]
        self._rope_fp32 = [m.periods.detach().float().clone() for m in self._rope_mods]
        self.text_blocks = tuple(int(i) for i in text_blocks)
        types = agg.inter_frame_attention_types
        bad = [i for i in self.text_blocks if not (0 <= i < agg.depth) or types[i] != "global"]
        if bad:
            raise ValueError("text_blocks %s are not full global blocks (types %s)" % (bad, types))
        self.text_xattn = nn.ModuleDict({str(i): TextXAttn(VGGT_DIM, int(text_dim))
                                         for i in self.text_blocks})
        self.depth = int(agg.depth)
        log("[vggt] VGGT-Omega trainable %.1fM, text xattn after global blocks %s (%.1fM, "
            "zero-init out), recon heads %s, grad ckpt %s"
            % (sum(p.numel() for p in self.vggt.parameters() if p.requires_grad) / 1e6,
               list(self.text_blocks), sum(p.numel() for p in self.text_xattn.parameters()) / 1e6,
               self.recon_heads, bool(grad_checkpoint)))

    def _restore_rope(self, device):
        for m, p in zip(self._rope_mods, self._rope_fp32):
            if m.periods.dtype != torch.float32 or m.periods.device != device:
                m.periods = p.to(device)

    def low_lr_parameters(self):
        """The pretrained VGGT weights (lr x vggt_lr_scale); text xattn is NOT in here."""
        return [p for p in self.vggt.parameters() if p.requires_grad]

    def forward(self, views01, text, text_mask):
        """views01 [B,V,3,H,W] in [0,1]; text [B,T,text_dim]; -> dict(states, outs, start, V, N).

        Under bf16 autocast, as the released model runs (VGGTOmega.forward): parts of
        VGGT cast to fp32 internally and rely on autocast to meet bf16 weights."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=views01.is_cuda):
            return self._forward(views01, text, text_mask)

    def _forward(self, views01, text, text_mask):
        agg = self.vggt.aggregator
        self._restore_rope(views01.device)
        B, V, C, H, W = views01.shape
        dt = agg.camera_token.dtype
        images = (views01.to(dt) - agg._resnet_mean.to(dt)) / agg._resnet_std.to(dt)
        images = images.reshape(B * V, C, H, W)
        cam = _slice_expand(agg.camera_token, B, V)
        reg = _slice_expand(agg.register_token, B, V)
        patch = agg.patch_embed(images)
        if isinstance(patch, dict):
            patch = patch["x_norm_patchtokens"]
        tokens = torch.cat([cam, reg, patch], dim=1)
        _, N, D = tokens.shape
        with torch.no_grad():
            s, c = agg.rope_embed(H=H // agg.patch_size, W=W // agg.patch_size)
            rope = (s.to(device=tokens.device, dtype=torch.float32),
                    c.to(device=tokens.device, dtype=torch.float32))
        states, outs = [], []
        tmask = text_mask.bool()
        for i in range(agg.depth):
            tokens, frame_tokens = agg._run_frame_block(tokens, B, V, N, D, i, rope)
            tokens = agg._run_inter_frame_attention_block(tokens, B, V, N, D, i,
                                                          agg.inter_frame_attention_types[i])
            if str(i) in self.text_xattn:
                flat = tokens.reshape(B, V * N, D)
                flat = self.text_xattn[str(i)](flat, text, tmask)
                tokens = flat.reshape(B, V, N, D)
            states.append(tokens.reshape(B, V * N, D))
            outs.append(torch.cat([frame_tokens, tokens], dim=-1) if i in agg.cached_layer_indices
                        else None)
        return {"states": states, "outs": outs, "start": int(agg.patch_token_start), "V": V, "N": N,
                "images": views01}

    def recon(self, feats):
        """Camera + dense heads on the cached layers (GeoEncoder.last_recon format)."""
        if not self.recon_heads:
            raise RuntimeError("built without recon heads")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=feats["images"].is_cuda):
            return self._recon(feats)

    # -- dense head split at its fusion stages (DenseHead._forward_impl, verbatim maths)
    def dense_levels(self, feats):
        """-> (refinenet4 [B*V,256,H/16,W/16], refinenet3 [..,H/8,W/8], refinenet2 [..,H/4,W/4],
        fused [..,H/4,W/4]): the four fusion-stage outputs, coarse -> fine; `fused` (= refinenet1
        + pos embed) is the input of the depth / confidence projections. Cached in feats."""
        if not self.has_dense:
            raise RuntimeError("built without the dense head")
        if feats.get("dense_levels") is None:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=feats["images"].is_cuda):
                x = feats["images"].to(self.vggt.aggregator.camera_token.dtype)
                if self.training and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    lv = checkpoint(self._dense_levels, feats["outs"], x, feats["start"],
                                    use_reentrant=False)
                else:
                    lv = self._dense_levels(feats["outs"], x, feats["start"])
            feats["dense_levels"] = tuple(lv)
            feats["fused"] = lv[-1]
        return feats["dense_levels"]

    def dense_fused(self, feats):
        """-> fused [B*V, 256, H/4, W/4] (last of `dense_levels`)."""
        return self.dense_levels(feats)[-1]

    def _dense_levels(self, outs, images, start):
        dh = self.vggt.dense_head
        B, V, _, H, W = images.shape
        ph, pw = H // dh.patch_size, W // dh.patch_size
        ms = []
        for fi, li in enumerate(dh.intermediate_layer_idx):
            x = outs[li][:, :, start:]
            if x.dtype != torch.float32:
                x = x.float()
            x = dh.norm(x.reshape(B * V, -1, x.shape[-1]))
            x = x.permute(0, 2, 1).reshape(x.shape[0], x.shape[-1], ph, pw)
            x = dh._apply_pos_embed(dh.projects[fi](x), W, H)
            ms.append(dh.resize_layers[fi](x))
        # DenseHead.scratch_forward, keeping every fusion stage
        sc = dh.scratch
        l1, l2, l3, l4 = sc.layer1_rn(ms[0]), sc.layer2_rn(ms[1]), sc.layer3_rn(ms[2]), sc.layer4_rn(ms[3])
        r4 = sc.refinenet4(l4, size=l3.shape[2:])
        r3 = sc.refinenet3(r4, l3, size=l2.shape[2:])
        r2 = sc.refinenet2(r3, l2, size=l1.shape[2:])
        r1 = sc.refinenet1(r2, l1, size=l1.shape[2:])
        return r4, r3, r2, dh._apply_pos_embed(r1, W, H)

    def _depth_from_fused(self, fused, B, V):
        dh = self.vggt.dense_head
        d = F.pixel_shuffle(dh.proj(fused), dh.final_shuffle_factor).permute(0, 2, 3, 1)
        c = F.pixel_shuffle(dh.proj_conf(fused), dh.final_shuffle_factor).permute(0, 2, 3, 1).squeeze(-1)
        depth, conf = torch.exp(d), 1.0 + torch.exp(c)
        return (depth.view(B, V, *depth.shape[1:]).float(), conf.view(B, V, *conf.shape[1:]).float())

    def _recon(self, feats):
        x = feats["images"].float()
        start = feats["start"]
        outs = feats["outs"]
        pose_enc = self.vggt.camera_head(outs, patch_token_start=start)
        if feats.get("fused") is not None:      # action depth input already ran the dense head
            depth, conf = self._depth_from_fused(feats["fused"], x.shape[0], x.shape[1])
        elif self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            depth, conf = checkpoint(lambda o, im: self.vggt.dense_head(o, images=im,
                                                                        patch_token_start=start),
                                     outs, x.to(self.vggt.aggregator.camera_token.dtype),
                                     use_reentrant=False)
        else:
            depth, conf = self.vggt.dense_head(outs, images=x.to(self.vggt.aggregator.camera_token.dtype),
                                               patch_token_start=start)
        return {"pose_enc": pose_enc[-1] if isinstance(pose_enc, (list, tuple)) else pose_enc,
                "depth": depth, "depth_conf": conf, "images": x}


def _slice_expand(tok, B, V):
    first = tok[:, 0:1].expand(B, 1, *tok.shape[2:])
    rest = tok[:, 1:].expand(B, V - 1, *tok.shape[2:])
    return torch.cat([first, rest], dim=1).reshape(B * V, *tok.shape[2:])


class VggtKVAdapters(nn.Module):
    """One K/V projection per expert layer: [VGGT tokens | text | proprio] (1024 wide)
    -> K, V in the expert's 24 x 128 attention space. Not zero-initialised (the expert
    must see VGGT from step 0; zero-init-output-head trap)."""

    def __init__(self, n_layers, in_dim=VGGT_DIM, heads=24, head_dim=128):
        super().__init__()
        self.h, self.hd = heads, head_dim
        self.type_embed = nn.Parameter(torch.zeros(3, in_dim))
        self.norms = nn.ModuleList([nn.LayerNorm(in_dim) for _ in range(n_layers)])
        self.kv = nn.ModuleList([nn.Linear(in_dim, 2 * heads * head_dim, bias=False)
                                 for _ in range(n_layers)])
        self.k_scale = nn.ParameterList([nn.Parameter(torch.ones(head_dim)) for _ in range(n_layers)])

    def forward(self, layer, vg, text, prop):
        dt = self.kv[layer].weight.dtype       # VGGT states leave its autocast region as fp32
        x = torch.cat([vg.to(dt) + self.type_embed[0], text.to(dt) + self.type_embed[1],
                       prop.to(dt) + self.type_embed[2]], dim=1)
        B, L, _ = x.shape
        k, v = self.kv[layer](self.norms[layer](x)).reshape(B, L, 2, self.h, self.hd) \
            .permute(2, 0, 3, 1, 4)
        return _norm_rope(k, self.k_scale[layer], None), v


class DepthTokenIn(nn.Module):
    """Dense-head fused features [B*V, 256, H/4, W/4] -> depth context tokens [B, V*h*w, 1024]
    on the VGGT patch grid (4x4 average pool), + a per-camera embedding. Not zero-init."""

    def __init__(self, in_ch=256, out_dim=VGGT_DIM, n_views=3, pool=4):
        super().__init__()
        self.pool = int(pool)
        self.norm = nn.LayerNorm(in_ch)
        self.proj = nn.Linear(in_ch, out_dim)
        self.view_embed = nn.Parameter(torch.zeros(n_views, out_dim))
        self.type_embed = nn.Parameter(torch.zeros(out_dim))

    def forward(self, fused, B, V, grid=None):
        """grid = (h, w) target token grid (adaptive pool); None = `pool` x `pool` average."""
        dt = self.proj.weight.dtype
        x = F.avg_pool2d(fused.float(), self.pool) if grid is None \
            else F.adaptive_avg_pool2d(fused.float(), tuple(grid))       # [B*V, C, h, w]
        x = x.flatten(2).transpose(1, 2)                                  # [B*V, h*w, C]
        x = self.proj(self.norm(x.to(dt)))
        x = x.reshape(B, V, -1, x.shape[-1]) + self.view_embed[:V, None].to(dt)
        return x.reshape(B, -1, x.shape[-1]) + self.type_embed.to(dt)


class TextAdapter(nn.Module):
    def __init__(self, in_dim=20480, out_dim=VGGT_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim), nn.GELU(),
                                 nn.Linear(out_dim, out_dim))

    def forward(self, x):
        return self.net(x.to(self.net[1].weight.dtype))


class FutureDistillHead(nn.Module):
    """VGGT final tokens -> predicted FLUX 3 future-token features (plan §4.6)."""

    def __init__(self, n_query, in_dim=VGGT_DIM, out_dim=3072, layers=2, heads=16):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_query, in_dim) * 0.02)
        self.dec = nn.ModuleList([nn.TransformerDecoderLayer(in_dim, heads, 4 * in_dim, dropout=0.0,
                                                             batch_first=True, norm_first=True)
                                  for _ in range(int(layers))])
        self.out = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim))

    def forward(self, mem):
        mem = mem.to(self.query.dtype)
        q = self.query[None].expand(mem.shape[0], -1, -1)
        for d in self.dec:
            q = d(q, mem)
        return self.out(q)


# ============================================================================ FLUX 3 pass

def _flux3_block(block, x, freqs, attn_mask, mod):
    """`flux3_video_expert._block_forward` + its post-norm/rope K and V."""
    f3_dit, _ = import_flux3()
    shift, scale, gate = mod
    x_mod = f3_dit.layernorm_modulation(x, scale, shift)
    B, L, _ = x.shape
    H = block.heads

    def split(t):
        return t.reshape(B, L, H, -1).transpose(1, 2)

    q, k = block.norm(split(block.q_proj(x_mod)), split(block.k_proj(x_mod)), freqs)
    v = split(block.v_proj(x_mod))
    attn = F.scaled_dot_product_attention(q, k, v.to(q.dtype), attn_mask=attn_mask)
    attn = attn.transpose(1, 2).reshape(B, L, -1)
    gate_in, up = block.mlp_in(x_mod).chunk(2, dim=-1)
    return x + gate * (block.attn_out(attn) + block.mlp_out(F.silu(gate_in) * up)), k, v


def flux3_forward_kv(trunk, *, image, image_ids, cond, cond_ids, text, text_ids, text_mask,
                     timesteps, capture, hidden_at=None, prefix_kv=False, fusion=None):
    """`forward_batched` (prefix-causal, no action tokens) that also returns the K/V of the
    blocks in `capture` (global index: 0..4 per-mode, 5.. single) and the future-token
    hidden state after single block `hidden_at`.

    prefix_kv: the captured K/V cover only the stable prefix (current canvas + text +
        proprio), as the ImageWAM FLUX.2 action reads them. The prefix never reads the
        noisy block and is modulated at t=0, so these K/V do not depend on the noise level
        and equal those of the deploy pass below.
    image=None: prefix-only pass (deploy): no future tokens, returns pred None.
    fusion: {single block j: fn} -- after single block j the image + condition tokens are
        replaced by fn(tokens) (VGGT -> FLUX 3 cross-attention); text tokens untouched.

    -> (pred_image [B,Ni,128] | None, {block: (k, v, key_mask)}, hidden or None)
    """
    f3_dit, _ = import_flux3()
    if trunk.flow_map:
        raise ValueError("VGGT-WAM is wired for the BASE FLUX 3 checkpoint (no ref time)")
    has_img = image is not None
    prefix_kv = bool(prefix_kv) or not has_img
    B, Nc, Lt = cond.shape[0], cond.shape[1], text.shape[1]
    Ni = image.shape[1] if has_img else 0
    dev = cond.device
    wdt = trunk.time_in.in_layer.weight.dtype
    zero_t = torch.zeros(B, device=dev, dtype=torch.float32)
    vec_zero = trunk.time_in(f3_dit.timestep_embedding(zero_t).to(wdt))
    vec = {"image_cond": vec_zero, "text": vec_zero}
    if has_img:
        vec["image"] = trunk.time_in(f3_dit.timestep_embedding(timesteps.reshape(B)).to(wdt))
    key = {"image": "image", "image_cond": "image_cond", "text": "txt"}
    early = {m: tuple(p.unsqueeze(1) for p in trunk.early_stream_modulations[key[m]](vec[m])) for m in vec}
    single = {m: trunk.single_stream_modulations[key[m]](vec[m]) for m in vec}
    x_cond, x_txt = trunk.emb_in["image_cond"](cond), trunk.txt_in(text)
    fr_cond, fr_txt = f3_dit.rope_embed(cond_ids), f3_dit.rope_embed(text_ids)
    if has_img:
        x_img, fr_img = trunk.emb_in["image"](image), f3_dit.rope_embed(image_ids)
    tm = torch.ones(B, Lt, dtype=torch.bool, device=dev) if text_mask is None else text_mask.to(dev).bool()
    txt_attn = None if bool(tm.all()) else tm[:, None, None, :]
    keys = torch.ones(B, Ni + Nc + Lt, dtype=torch.bool, device=dev)
    keys[:, Ni + Nc:] = tm
    kv_keys = keys[:, Ni:] if prefix_kv else keys

    def run(*args):
        if trunk.gradient_checkpointing and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(_flux3_block, *args, use_reentrant=False)
        return _flux3_block(*args)

    kv = {}
    n_early = len(trunk.txt_mode_blocks)
    for d in range(n_early):
        if has_img:
            x_img, ki, vi = run(trunk.content_mode_blocks["image"][d], x_img, fr_img, None, early["image"])
        x_cond, kc, vc = run(trunk.content_mode_blocks["image_cond"][d], x_cond, fr_cond, None,
                             early["image_cond"])
        x_txt, kt, vt = run(trunk.txt_mode_blocks[d], x_txt, fr_txt, txt_attn, early["text"])
        if d in capture:
            ks, vs = ([kc, kt], [vc, vt]) if prefix_kv else ([ki, kc, kt], [vi, vc, vt])
            kv[d] = (torch.cat(ks, dim=2), torch.cat(vs, dim=2), kv_keys)
    parts = ([("image", x_img, image_ids)] if has_img else []) + \
        [("image_cond", x_cond, cond_ids), ("text", x_txt, text_ids)]
    h = torch.cat([p[1] for p in parts], dim=1)
    freqs = f3_dit.rope_embed(torch.cat([p[2] for p in parts], dim=1))
    mods = tuple(torch.cat([single[m][i].unsqueeze(1).expand(-1, x.shape[1], -1) for m, x, _ in parts], dim=1)
                 for i in range(3))
    L = Ni + Nc + Lt
    mask = keys[:, None, None, :].expand(B, 1, L, L).clone()
    mask[:, :, Ni:, :Ni] = False                       # prefix does not read the noisy block
    hidden = None
    for j, block in enumerate(trunk.single_blocks):
        h, k, v = run(block, h, freqs, mask, mods)
        if fusion is not None and j in fusion:
            h = torch.cat([fusion[j](h[:, :Ni + Nc]), h[:, Ni + Nc:]], dim=1)
        if n_early + j in capture:
            kv[n_early + j] = (k[:, :, Ni:], v[:, :, Ni:], kv_keys) if prefix_kv else (k, v, keys)
        if hidden_at is not None and j == int(hidden_at) and has_img:
            hidden = h[:, :Ni]
    pred = trunk.final_layer["image"](h[:, :Ni], vec["image"].unsqueeze(1)) if has_img else None
    return pred, kv, hidden


def merge_ctx(a, b):
    """Per-layer concatenation of two expert contexts [(k, v, key_mask)] (ensemble)."""
    out = []
    for (ka, va, ma), (kb, vb, mb) in zip(a, b):
        out.append((torch.cat([ka, kb.to(ka.dtype)], dim=2), torch.cat([va, vb.to(va.dtype)], dim=2),
                    torch.cat([ma.bool(), mb.bool()], dim=1)))
    return out


# ============================================================================ model

class _TextOnly(nn.Module):
    """FLUX 3's text encoder without its trunk (vggt_only mode)."""

    def __init__(self, text_model, processor, torch_dtype):
        super().__init__()
        self.text_model = text_model
        self.processor = processor
        self.torch_dtype = torch_dtype

    def encode_text(self, prompts):
        return Flux3VideoExpert.encode_text(self, prompts)


def load_flux3_text_encoder(flux3_model_path, device, torch_dtype):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    te = os.path.join(flux3_model_path.rstrip("/"), "text_encoder")
    try:
        vlm = Qwen3VLForConditionalGeneration.from_pretrained(te, dtype=torch_dtype)
    except TypeError:
        vlm = Qwen3VLForConditionalGeneration.from_pretrained(te, torch_dtype=torch_dtype)
    tm = vlm.model
    del vlm
    tm.requires_grad_(False)
    tm.eval()
    proc = AutoProcessor.from_pretrained(te)
    proc.tokenizer.padding_side = "right"
    return _TextOnly(tm.to(device), proc, torch_dtype)


class VggtWam(nn.Module):
    stack = "vggt_wam"

    def __init__(self, *, mode, flux3_model_path, vggt_ckpt, vggt_src, action_dim=14,
                 proprio_dim=14, action_horizon=16, device="cuda", model_dtype=torch.bfloat16,
                 expert_cfg=None, text_blocks=DEFAULT_TEXT_BLOCKS, vggt_lr_scale=0.1,
                 lambda_video=0.5, lambda_action_vggt=1.0, lambda_action_flux3=1.0,
                 lambda_recon=0.0, recon_terms="depth", lambda_distill=0.0, distill_layer=13,
                 distill_weighting="one_minus_sigma", distill_mse=0.1, distill_target="noisy",
                 distill_center=False, distill_center_momentum=0.99,
                 canvas_hw=(480, 256), video_shift=6.93, gradient_checkpointing=True,
                 load_flux3=None, flux3_expert_read="prefix", ensemble=False, fusion_blocks=(),
                 fusion_stop_grad=False, lambda_action_both=1.0, deploy_source="vggt",
                 action_depth_input="none", action_depth_levels="single"):
        super().__init__()
        self.action_depth_input = str(action_depth_input)
        if self.action_depth_input not in ("none", "concat", "only"):
            raise ValueError("action_depth_input: none | concat | only")
        self.action_depth_levels = str(action_depth_levels)
        if self.action_depth_levels not in ("single", "multi"):
            raise ValueError("action_depth_levels: single | multi")
        if self.action_depth_levels == "multi" and self.action_depth_input == "none":
            raise ValueError("action_depth_levels=multi needs action_depth_input concat | only")
        mode = str(mode)
        if mode not in ("vggt_only", "joint"):
            raise ValueError("mode must be vggt_only or joint, got %r" % mode)
        if load_flux3 is None:
            load_flux3 = mode == "joint"
        if mode == "joint" and not load_flux3:
            raise ValueError("joint mode needs the FLUX 3 trunk")
        if float(lambda_distill) > 0 and mode != "joint":
            raise ValueError("distillation needs the FLUX 3 trunk (mode=joint)")
        self.flux3_expert_read = str(flux3_expert_read)
        if self.flux3_expert_read not in ("prefix", "all"):
            raise ValueError("flux3_expert_read: prefix | all")
        self.ensemble = bool(ensemble)
        self.fusion_blocks = tuple(int(j) for j in (fusion_blocks or ()))
        self.fusion_stop_grad = bool(fusion_stop_grad)
        self.deploy_source = str(deploy_source)
        if (self.ensemble or self.fusion_blocks) and not load_flux3:
            raise ValueError("ensemble / fusion need the FLUX 3 trunk (mode=joint)")
        if self.fusion_blocks and float(lambda_distill) > 0:
            raise ValueError("VGGT -> FLUX 3 fusion with distillation closes the loop "
                             "VGGT -> FLUX 3 -> target -> VGGT; set distill.lambda=0")
        if self.deploy_source not in ("vggt", "flux3", "both"):
            raise ValueError("deploy_source: vggt | flux3 | both")
        if self.deploy_source != "vggt" and not load_flux3:
            raise ValueError("deploy_source=%s needs the FLUX 3 trunk (mode=joint)" % self.deploy_source)
        if self.deploy_source == "both" and not self.ensemble:
            raise ValueError("deploy_source=both needs ensemble=True (source id 2 is trained only then)")
        self.mode, self.device_str, self.torch_dtype = mode, str(device), model_dtype
        self.action_dim, self.action_horizon = int(action_dim), int(action_horizon)
        self.canvas_hw = (int(canvas_hw[0]), int(canvas_hw[1]))
        self.vggt_lr_scale = float(vggt_lr_scale)
        self.lam = {"video": float(lambda_video), "act_vggt": float(lambda_action_vggt),
                    "act_flux3": float(lambda_action_flux3), "recon": float(lambda_recon),
                    "distill": float(lambda_distill),
                    "act_both": float(lambda_action_both) if self.ensemble else 0.0}
        self.distill_layer, self.distill_weighting = int(distill_layer), str(distill_weighting)
        self.distill_mse = float(distill_mse)
        if self.distill_weighting not in ("one_minus_sigma", "none"):
            raise ValueError("distill_weighting: one_minus_sigma | none")
        # Plan doc §9 (10-21 diagnostic): the layer-normed noisy target is ~98% a component
        # shared by every sample (a constant predictor scores cos 0.99) and its sample-specific
        # rest is mostly the draw's noise at the training sigmas (median 0.87).
        #   distill_target=clean : target from an extra no-grad pass on the CLEAN future (t=0)
        #   distill_center       : supervise target - EMA mean (per token position)
        self.distill_target = str(distill_target)
        if self.distill_target not in ("noisy", "clean"):
            raise ValueError("distill_target: noisy | clean")
        self.distill_center = bool(distill_center)
        self.distill_center_momentum = float(distill_center_momentum)
        self._distill_mu = None            # fp32 [Ni, D], outside `dit` (no bf16 cast); saved
        self.config_dict = dict(mode=mode, action_dim=action_dim, proprio_dim=proprio_dim,
                                action_horizon=action_horizon, expert_cfg=dict(expert_cfg or {}),
                                text_blocks=list(text_blocks), canvas_hw=list(self.canvas_hw),
                                video_shift=float(video_shift), lambdas=dict(self.lam),
                                distill_layer=self.distill_layer,
                                flux3_expert_read=self.flux3_expert_read, ensemble=self.ensemble,
                                fusion_blocks=list(self.fusion_blocks),
                                fusion_stop_grad=self.fusion_stop_grad)
        if self.distill_target != "noisy" or self.distill_center:
            self.config_dict.update(distill_target=self.distill_target, distill_center=self.distill_center,
                                    distill_center_momentum=self.distill_center_momentum)
        if self.action_depth_input != "none":    # key absent = none: old checkpoints stay valid
            self.config_dict["action_depth_input"] = self.action_depth_input
            self.config_dict["action_depth_levels"] = self.action_depth_levels

        # ---- frozen parts (outside `dit`)
        self.flux3 = None
        if load_flux3:
            self.flux3 = Flux3VideoExpert.from_pretrained(
                flux3_model_path, device=device, torch_dtype=model_dtype, load_text_encoder=True,
                use_gradient_checkpointing=gradient_checkpointing)
            self.text_enc = None
        else:
            self.text_enc = load_flux3_text_encoder(flux3_model_path, device, model_dtype)
        text_dim = 20480

        # ---- trainable parts: everything under `dit` (the trainer's trainable set)
        ecfg = dict(action_dim=action_dim, hidden=1024, heads=24, head_dim=128, n_double=5,
                    n_single=20, mlp_ratio=4.0, max_horizon=64)
        ecfg.update(expert_cfg or {})
        expert = SharedActionExpert(**ecfg)
        L = expert.n_layers
        dit = nn.ModuleDict({
            "vggt": VggtBackbone(vggt_ckpt, vggt_src, text_blocks=text_blocks,
                                 recon_heads=self.lam["recon"] > 0,
                                 grad_checkpoint=gradient_checkpointing,
                                 dense_head=self.action_depth_input != "none"),
            "text_adapter": TextAdapter(text_dim, VGGT_DIM),
            "proprio_vggt": nn.Linear(int(proprio_dim), VGGT_DIM),
            "vggt_kv": VggtKVAdapters(L, VGGT_DIM, ecfg["heads"], ecfg["head_dim"]),
            "expert": expert,
        })
        if self.action_depth_input != "none" and self.action_depth_levels == "single":
            dit["depth_in"] = DepthTokenIn()
        elif self.action_depth_input != "none":
            # multi: one token projection per dense-head fusion stage (refinenet4 .. fused)
            dit["depth_in_levels"] = nn.ModuleList([DepthTokenIn() for _ in range(4)])
        if self.flux3 is not None:
            dit["flux3"] = self.flux3.transformer          # registered ONCE, here
            dit["proprio_flux3"] = nn.Linear(int(proprio_dim), text_dim)
            n_early = len(self.flux3.transformer.txt_mode_blocks)
            n_single = len(self.flux3.transformer.single_blocks)
            nd, ns = ecfg["n_double"], ecfg["n_single"]
            if nd != n_early:
                raise ValueError("expert double blocks %d != FLUX 3 per-mode blocks %d" % (nd, n_early))
            self.flux3_map = list(range(nd)) + [n_early + j for j in _even_map(ns, n_single)]
            if not 0 <= self.distill_layer < n_single:
                raise ValueError("distill_layer %d outside %d single blocks" % (self.distill_layer, n_single))
            bad = [j for j in self.fusion_blocks if not 0 <= j < n_single]
            if bad:
                raise ValueError("fusion_blocks %s outside %d single blocks" % (bad, n_single))
            if self.fusion_blocks:
                width = int(self.flux3.transformer.single_blocks[0].heads) * 128
                dit["fusion"] = nn.ModuleDict({str(j): TextXAttn(width, VGGT_DIM, num_heads=24)
                                               for j in self.fusion_blocks})
            if self.lam["distill"] > 0:
                gh, gw = self.canvas_hw[0] // 16, self.canvas_hw[1] // 16
                dit["distill"] = FutureDistillHead(gh * gw, VGGT_DIM,
                                                   int(self.flux3.transformer.single_blocks[0].heads) * 128)
        self.dit = dit.to(device=device, dtype=model_dtype)
        self.vggt_map = _even_map(L, self.dit["vggt"].depth)
        # multi: expert layer l reads fusion stage l*4//L -- shallow layers the coarsest
        # (refinenet4), deep layers the final fused map, as the VGGT states go shallow -> deep
        self.depth_level_map = [min(3, l * 4 // L) for l in range(L)]
        self.fusion_map = {}
        if self.fusion_blocks:
            n_single = len(self.flux3.transformer.single_blocks)
            dmap = _even_map(n_single, self.dit["vggt"].depth)
            self.fusion_map = {j: dmap[j] for j in self.fusion_blocks}
        self.recon_loss = None
        if self.lam["recon"] > 0:
            from .geo_recon_loss import GeoReconLoss
            rl = GeoReconLoss(vggt_src, log=logger.info, checkpoint=True)
            if recon_terms == "depth":
                cfg = copy.deepcopy(rl.cfg)
                cfg["camera"]["weight"] = 0.0
                cfg["point"]["weight"] = 0.0
                rl.loss = type(rl.loss)(**cfg)
            elif recon_terms != "all":
                raise ValueError("recon_terms: depth | all")
            self.recon_loss = rl
        self.train_sched = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=float(video_shift))
        self.infer_sched = WanContinuousFlowMatchScheduler(num_train_timesteps=1000, shift=float(video_shift))
        self._text_cache = None
        n_tr = sum(p.numel() for p in self.dit.parameters() if p.requires_grad)
        logger.info("[vggt_wam] mode %s; trainable %.1fM (expert %.1fM, vggt-kv %.1fM); lambdas %s; "
                    "expert->VGGT layers %s; FLUX 3 read %s; ensemble %s; fusion {flux3 single: vggt "
                    "depth} %s (%.1fM, stop-grad %s); deploy source %s; action depth input %s (%s%s)",
                    mode, n_tr / 1e6,
                    sum(p.numel() for p in expert.parameters()) / 1e6,
                    sum(p.numel() for p in self.dit["vggt_kv"].parameters()) / 1e6, self.lam,
                    self.vggt_map, self.flux3_expert_read, self.ensemble, self.fusion_map,
                    sum(p.numel() for p in self.dit["fusion"].parameters()) / 1e6 if "fusion" in self.dit
                    else 0.0, self.fusion_stop_grad, self.deploy_source, self.action_depth_input,
                    self.action_depth_levels,
                    ", expert layer -> stage %s" % self.depth_level_map
                    if self.action_depth_levels == "multi" else "")

    # ------------------------------------------------------------------ trainer hooks
    @property
    def device(self):
        return next(self.dit.parameters()).device

    def apply_trainable_policy(self):
        """Called after `dit.requires_grad_(True)`: re-freeze VGGT's unreachable alignment tensors."""
        for n, p in self.dit["vggt"].vggt.named_parameters():
            if "text" in n or "align" in n:
                p.requires_grad_(False)

    def optimizer_param_groups(self, lr):
        low = {id(p) for p in self.dit["vggt"].low_lr_parameters()}
        lo = [p for p in self.dit.parameters() if p.requires_grad and id(p) in low]
        hi = [p for p in self.dit.parameters() if p.requires_grad and id(p) not in low]
        logger.info("[vggt_wam] param groups: VGGT %.1fM @ %.2e (x%.2f), rest %.1fM @ %.2e",
                    sum(p.numel() for p in lo) / 1e6, lr * self.vggt_lr_scale, self.vggt_lr_scale,
                    sum(p.numel() for p in hi) / 1e6, lr)
        return [{"params": lo, "lr": lr * self.vggt_lr_scale, "name": "vggt"},
                {"params": hi, "lr": lr, "name": "rest"}]

    def save_checkpoint(self, path, optimizer=None, step=None):
        del optimizer
        sd = {k: v.detach().cpu() for k, v in self.dit.state_dict().items()}
        payload = {"state_dict": sd, "config": self.config_dict, "step": step, "stack": self.stack}
        if self._distill_mu is not None:
            payload["distill_mu"] = self._distill_mu.detach().cpu()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        del optimizer
        payload = torch.load(path, map_location="cpu")
        if payload.get("stack") != self.stack:
            raise ValueError("%s is not a vggt_wam checkpoint" % path)
        cfg = payload.get("config") or {}
        want = (str(cfg.get("action_depth_input", "none")), str(cfg.get("action_depth_levels", "single")))
        have = (self.action_depth_input, self.action_depth_levels if self.action_depth_input != "none"
                else "single")
        if want != have:
            raise ValueError("%s was trained with action_depth_input/levels=%s, this build has %s "
                             "(set model.action_depth_input / action_depth_levels)" % (path, want, have))
        if payload.get("distill_mu") is not None and self.distill_center:
            self._distill_mu = payload["distill_mu"].float().to(self.device)
        sd = payload["state_dict"]
        own = self.dit.state_dict()
        # A deploy (vggt_only, no recon) build lacks the training-only modules: drop exactly those.
        train_only = ("flux3.", "proprio_flux3.", "distill.", "fusion.", "vggt.vggt.camera_head.",
                      "vggt.vggt.dense_head.")
        drop = [k for k in sd if k not in own and k.startswith(train_only)]
        sd = {k: v for k, v in sd.items() if k not in drop}
        res = self.dit.load_state_dict(sd, strict=False)
        missing = [k for k in res.missing_keys]
        if missing or res.unexpected_keys:
            raise RuntimeError("vggt_wam load: missing %s unexpected %s" % (missing[:5], res.unexpected_keys[:5]))
        logger.info("[vggt_wam] loaded %s (step %s; dropped %d training-only tensors)",
                    path, payload.get("step"), len(drop))

    # ------------------------------------------------------------------ pieces
    def _encode_text(self, prompts):
        enc = self.flux3 if self.flux3 is not None else self.text_enc
        return enc.encode_text(list(prompts))

    def _vggt_context(self, views01, text, tmask, proprio0):
        txt = self.dit["text_adapter"](text)
        feats = self.dit["vggt"](views01, txt, tmask)
        prop = self.dit["proprio_vggt"](proprio0.to(txt.dtype))[:, None]
        B = views01.shape[0]
        V = views01.shape[1]
        dtoks = None                      # one token set per depth level actually read
        if self.action_depth_input != "none":
            vb = self.dit["vggt"]
            if self.action_depth_levels == "single":
                dtoks = [self.dit["depth_in"](vb.dense_fused(feats), B, V)]
            else:
                ph = views01.shape[-2] // vb.vggt.dense_head.patch_size
                pw = views01.shape[-1] // vb.vggt.dense_head.patch_size
                dtoks = [m(x, B, V, grid=(ph, pw))
                         for m, x in zip(self.dit["depth_in_levels"], vb.dense_levels(feats))]
        ctx = []
        for layer, d in enumerate(self.vggt_map):
            vg = feats["states"][d]
            if dtoks is not None:
                dtok = dtoks[0] if len(dtoks) == 1 else dtoks[self.depth_level_map[layer]]
                vg = torch.cat([vg.to(dtok.dtype), dtok], dim=1) if self.action_depth_input == "concat" else dtok
            k, v = self.dit["vggt_kv"](layer, vg, txt, prop)
            nv = vg.shape[1]
            mask = torch.cat([torch.ones(B, nv, dtype=torch.bool, device=k.device), tmask.bool(),
                              torch.ones(B, 1, dtype=torch.bool, device=k.device)], dim=1)
            ctx.append((k, v, mask))
        return ctx, feats

    def _fusion_fns(self, feats):
        if not self.fusion_map:
            return None
        fns = {}
        for j, d in self.fusion_map.items():
            mem = feats["states"][d]
            if self.fusion_stop_grad:
                mem = mem.detach()
            mk = torch.ones(mem.shape[0], mem.shape[1], dtype=torch.bool, device=mem.device)
            fns[j] = (lambda x, m=mem, k=mk, mod=self.dit["fusion"][str(j)]: mod(x, m, k))
        return fns

    def _flux3_inputs(self, text, tmask, proprio0):
        B = text.shape[0]
        text_f = torch.cat([text, self.dit["proprio_flux3"](proprio0)[:, None].to(text.dtype)], dim=1)
        tmask_f = torch.cat([tmask.bool(), torch.ones(B, 1, dtype=torch.bool, device=text.device)], dim=1)
        return text_f, tmask_f

    def _flux3_prefix_context(self, views01, text, tmask, proprio0, feats):
        """Deploy: one prefix-only FLUX 3 pass on the current canvas -> expert context."""
        from imagewam.datasets.robotwin_depth_c2r_dataset import current_canvas
        dev, dt = self.device, self.torch_dtype
        canvas = current_canvas(views01.float())
        if tuple(canvas.shape[-2:]) != self.canvas_hw:
            raise ValueError("canvas %s != configured %s" % (tuple(canvas.shape[-2:]), self.canvas_hw))
        B = canvas.shape[0]
        gh, gw = self.canvas_hw[0] // 16, self.canvas_hw[1] // 16
        cond_tok = self.flux3.encode_image_tokens(canvas.to(dev, dt))
        text_f, tmask_f = self._flux3_inputs(text, tmask, proprio0)
        _, kv, _ = flux3_forward_kv(
            self.flux3.transformer, image=None, image_ids=None, cond=cond_tok,
            cond_ids=self.flux3.image_ids(B, gh, gw, COND_AXIS3, dev), text=text_f,
            text_ids=self.flux3.text_ids(B, text_f.shape[1], dev), text_mask=tmask_f,
            timesteps=None, capture=set(self.flux3_map), prefix_kv=True,
            fusion=self._fusion_fns(feats) if feats is not None else None)
        return [kv[b] for b in self.flux3_map]

    @torch.no_grad()
    def _update_distill_mu(self, tgt):
        """EMA of the per-token-position target mean (all ranks agree); returns the mean to
        subtract, BEFORE this batch's update (no leak of the batch into its own centring)."""
        m = tgt.float().mean(0)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(m)
            m /= torch.distributed.get_world_size()
        if self._distill_mu is None:
            self._distill_mu = m.clone()
        mu = self._distill_mu.clone()
        if self.dit.training:             # the trainer keeps the wrapper in eval(), `dit` in train()
            self._distill_mu.mul_(self.distill_center_momentum).add_(m, alpha=1.0 - self.distill_center_momentum)
        return mu

    def _action_loss(self, pred, target, pad, weight):
        per = F.mse_loss(pred.float(), target.float(), reduction="none").mean(-1)
        valid = (~pad).float()
        per = (per * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        return (per * weight).mean()

    # ------------------------------------------------------------------ training
    def training_loss(self, sample):
        dev = self.device
        dt = self.torch_dtype
        prompts = list(sample["prompt"])
        B = len(prompts)
        action = sample["action"].to(dev, dt)
        pad = sample["action_is_pad"].to(dev).bool()
        proprio0 = sample["proprio"][:, 0].to(dev, dt)
        text, tmask = self._encode_text(prompts)
        logs, total = {}, 0.0
        sched = self.train_sched

        # ---- VGGT path
        views = sample["vggt_views"].to(dev)
        ctx_v, feats = self._vggt_context(views, text, tmask, proprio0)
        ts = sched.sample_training_t(batch_size=B, device=dev, dtype=torch.float32)
        noise = torch.randn_like(action)
        noisy = sched.add_noise(action, noise, ts)
        target = sched.training_target(action, noise, ts)
        w = sched.training_weight(ts).to(dev, torch.float32)
        pred = self.dit["expert"](noisy, ts / 1000.0, ctx_v, source=0)
        l_av = self._action_loss(pred, target, pad, w)
        total = total + self.lam["act_vggt"] * l_av
        logs["loss_act_vggt"] = float(l_av.detach())

        if self.recon_loss is not None:
            rec = self.dit["vggt"].recon(feats)
            l_rc, rlogs = self.recon_loss(rec, sample["depth"].to(dev), sample["depth_valid"].to(dev),
                                          sample["intrinsics"].to(dev), sample["extrinsics"].to(dev), 1.0)
            total = total + self.lam["recon"] * l_rc
            logs["loss_recon"] = float(l_rc.detach())
            for k, v in rlogs.items():
                logs[k] = float(v)

        # ---- FLUX 3 path
        if self.flux3 is not None:
            video = sample["video"].to(dev, dt)
            cur, fut = video[:, :, 0], video[:, :, -1]
            H, W = int(fut.shape[-2]), int(fut.shape[-1])
            if (H, W) != self.canvas_hw:
                raise ValueError("canvas %s != configured %s" % ((H, W), self.canvas_hw))
            cond_tok = self.flux3.encode_image_tokens(cur)
            tgt_tok = self.flux3.encode_image_tokens(fut)
            gh, gw = H // 16, W // 16
            text_f, tmask_f = self._flux3_inputs(text, tmask, proprio0)
            tf = sched.sample_training_t(batch_size=B, device=dev, dtype=torch.float32)
            sig = tf / 1000.0
            nv = torch.randn_like(tgt_tok)
            noisy_v = sched.add_noise(tgt_tok, nv, tf)
            tgt_v = sched.training_target(tgt_tok, nv, tf)
            capture = set(self.flux3_map)
            want_hidden = self.lam["distill"] > 0 and self.distill_target == "noisy"
            pred_v, kv, hidden = flux3_forward_kv(
                self.flux3.transformer, image=noisy_v,
                image_ids=self.flux3.image_ids(B, gh, gw, 0.0, dev), cond=cond_tok,
                cond_ids=self.flux3.image_ids(B, gh, gw, COND_AXIS3, dev), text=text_f,
                text_ids=self.flux3.text_ids(B, text_f.shape[1], dev), text_mask=tmask_f,
                timesteps=sig, capture=capture,
                hidden_at=self.distill_layer if want_hidden else None,
                prefix_kv=self.flux3_expert_read == "prefix", fusion=self._fusion_fns(feats))
            wf = sched.training_weight(tf).to(dev, torch.float32)
            lv = F.mse_loss(pred_v.float(), tgt_v.float(), reduction="none").flatten(1).mean(1)
            l_video = (lv * wf).mean()
            total = total + self.lam["video"] * l_video
            logs["loss_video"] = float(l_video.detach())
            ctx_f = [kv[b] for b in self.flux3_map]
            if self.flux3_expert_read == "prefix":
                # ImageWAM FLUX.2 rule: the action reads the stable prefix only; those K/V
                # do not depend on the video's noise level, so the action draws its own.
                ta = sched.sample_training_t(batch_size=B, device=dev, dtype=torch.float32)
            else:
                ta = tf          # reads the noisy future too: the SAME noise level (5484's shared sigma)
            na = torch.randn_like(action)
            noisy_a = sched.add_noise(action, na, ta)
            tgt_a = sched.training_target(action, na, ta)
            wa = sched.training_weight(ta).to(dev, torch.float32)
            pred_a = self.dit["expert"](noisy_a, ta / 1000.0, ctx_f, source=1)
            l_af = self._action_loss(pred_a, tgt_a, pad, wa)
            total = total + self.lam["act_flux3"] * l_af
            logs["loss_act_flux3"] = float(l_af.detach())
            if self.ensemble:
                tb = sched.sample_training_t(batch_size=B, device=dev, dtype=torch.float32)
                nb = torch.randn_like(action)
                pred_b = self.dit["expert"](sched.add_noise(action, nb, tb), tb / 1000.0,
                                            merge_ctx(ctx_v, ctx_f), source=2)
                l_ab = self._action_loss(pred_b, sched.training_target(action, nb, tb), pad,
                                         sched.training_weight(tb).to(dev, torch.float32))
                total = total + self.lam["act_both"] * l_ab
                logs["loss_act_both"] = float(l_ab.detach())
            if "fusion" in self.dit:
                logs["fusion_out_norm"] = float(sum(m.o.weight.detach().float().norm()
                                                    for m in self.dit["fusion"].values()))

            if self.lam["distill"] > 0:
                clean = self.distill_target == "clean"
                if clean:                    # extra no-grad pass on the clean future (t = 0)
                    with torch.no_grad():
                        _, _, hidden = flux3_forward_kv(
                            self.flux3.transformer, image=tgt_tok,
                            image_ids=self.flux3.image_ids(B, gh, gw, 0.0, dev), cond=cond_tok,
                            cond_ids=self.flux3.image_ids(B, gh, gw, COND_AXIS3, dev), text=text_f,
                            text_ids=self.flux3.text_ids(B, text_f.shape[1], dev), text_mask=tmask_f,
                            timesteps=torch.zeros_like(sig), capture=set(),
                            hidden_at=self.distill_layer, prefix_kv=True)
                tgt_h = F.layer_norm(hidden.detach().float(), (hidden.shape[-1],))
                pred_h = self.dit["distill"](feats["states"][-1]).float()
                if self.distill_center:
                    tgt_h = tgt_h - self._update_distill_mu(tgt_h)
                cos = F.cosine_similarity(pred_h, tgt_h, dim=-1).mean(-1)          # [B]
                mse = F.mse_loss(pred_h, tgt_h, reduction="none").mean((-1, -2))
                per = (1.0 - cos) + self.distill_mse * mse
                wd = (1.0 - sig).clamp(min=0.0) if (self.distill_weighting == "one_minus_sigma"
                                                     and not clean) else torch.ones_like(sig)
                l_d = (per * wd).sum() / wd.sum().clamp(min=1e-6)
                total = total + self.lam["distill"] * l_d
                logs["loss_distill"] = float(l_d.detach())
                logs["distill_cos"] = float(cos.mean().detach())
                if B > 1:   # shuffled-target baseline: a real distillation must beat it clearly
                    logs["distill_cos_shuf"] = float(F.cosine_similarity(
                        pred_h, tgt_h.roll(1, dims=0), dim=-1).mean().detach())
        logs["loss_total"] = float(total.detach())
        return total, logs

    # ------------------------------------------------------------------ inference (VGGT path)
    @torch.no_grad()
    def infer_action(self, prompt, input_image, action_horizon=None, proprio=None,
                     num_inference_steps=10, seed=None, rand_device="cpu", **unused):
        """Deploy path (`deploy_source`): vggt (default; no FLUX 3 loaded) | flux3 | both
        (ensemble). `input_image` = list of 3 per-camera tensors [1,3,H,W] in [-1,1] (eval
        `robotwin_camera_mode: separate`, geometry 3 x [240, 320]). The FLUX 3 prefix is run
        ONCE per call at t=0 with no future tokens (ImageWAM FLUX.2 inference)."""
        dev, dt = self.device, self.torch_dtype
        if not isinstance(input_image, (list, tuple)) or len(input_image) != 3:
            raise ValueError("vggt_wam needs the 3 cameras separately (camera mode `separate`)")
        views = torch.stack([(v.to(dev).float() + 1.0) / 2.0 for v in input_image], dim=1)  # [B,3,3,H,W]
        B = views.shape[0]
        T = int(action_horizon or self.action_horizon)
        prompts = [prompt] * B if isinstance(prompt, str) else list(prompt)
        key = tuple(prompts)
        if self._text_cache is None or self._text_cache[0] != key:
            self._text_cache = (key,) + tuple(self._encode_text(prompts))
        text, tmask = self._text_cache[1], self._text_cache[2]
        if proprio is None:
            raise ValueError("vggt_wam needs proprio")
        p0 = proprio.to(dev, dt)
        if p0.ndim == 1:
            p0 = p0[None]
        if p0.ndim == 3:
            p0 = p0[:, 0]
        src = self.deploy_source
        ctx_v = feats = None
        if src != "flux3" or self.fusion_map:
            ctx_v, feats = self._vggt_context(views, text, tmask, p0)
        if src == "vggt":
            ctx, source = ctx_v, 0
        else:
            ctx_f = self._flux3_prefix_context(views, text, tmask, p0, feats)
            ctx, source = (ctx_f, 1) if src == "flux3" else (merge_ctx(ctx_v, ctx_f), 2)
        gen = None if seed is None else torch.Generator(device=rand_device).manual_seed(int(seed))
        x = torch.randn(B, T, self.action_dim, generator=gen, device=rand_device,
                        dtype=torch.float32).to(dev, dt)
        timesteps, deltas = self.infer_sched.build_inference_schedule(
            int(num_inference_steps), device=dev, dtype=torch.float32)
        for t, d in zip(timesteps, deltas):
            v = self.dit["expert"](x, (t / 1000.0).reshape(1).expand(B), ctx, source=source)
            x = self.infer_sched.step(v, d, x)
        return {"action": x.float().cpu()}


__all__ = ["VggtWam", "SharedActionExpert", "VggtBackbone", "flux3_forward_kv", "merge_ctx"]
