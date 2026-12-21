"""LingBot-VLA 2.0 "align" query tokens, ported onto the Qwen3-VL primitive policy.

docs/align_query_port_20261014_zh.md. LingBot (modeling_lingbot_vla{,_v2}.py,
align_heads/) appends 16 learnable query tokens to the VLM prefix -- 8 "current"
and 8 "future" -- and supervises their final-layer hidden states, through small
Perceiver heads, against frozen teachers: LingBot-Depth (MoGe-2 -> MDM features)
on the current and the future head frame, and a DINOv3 video model on the same
two frames. The action path READS the tokens (they stay in the prefix at deploy);
the heads and teachers are training-only.

Parameter names mirror LingBot's (`depth_align_embs`, `current_shared_task_proj`,
`depth_align_head.projector.*`, ...) so the released lingbot-vla-v2-6b tensors
load one-to-one (`load_lingbot`).

Placement here: the 16 positions sit IMMEDIATELY BEFORE the latent-CoT block (or
before the verb block without CoT), derived from `verb_positions` exactly like
the latents, so train and deploy cannot disagree. Causal attention gives
LingBot's rule for free: current tokens precede future ones, so current cannot
see future and future sees current; the latents, verbs and the action tower
read both.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class AlignQueryConfig:
    """LingBot robotwin.yaml `align_params` (mode query), the parts that shape weights."""

    num_task_tokens: int = 8          # per kind (current / future) in the sequence
    num_backbone_tokens: int = 256    # query-bank rows = head output tokens (16x16)
    num_layers: int = 1
    num_heads: int = 4
    dim_head: int = 32
    ff_mult: float = 1.0
    dim_out: int = 1024               # teacher feature width (MDM and DINO-L)

    @property
    def n_tokens(self) -> int:
        return 2 * int(self.num_task_tokens)


# -- LingBot align_heads/resampler.py, verbatim in behaviour --------------------
def _feed_forward(dim, mult=4):
    inner = int(dim * mult)
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, inner, bias=False), nn.GELU(),
                         nn.Linear(inner, dim, bias=False))


class PerceiverAttention(nn.Module):
    def __init__(self, *, dim, dim_head=64, heads=8):
        super().__init__()
        self.dim_head, self.heads = dim_head, heads
        inner = dim_head * heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x, latents):
        x = self.norm1(x)
        latents = self.norm2(latents)
        b, l, _ = latents.shape
        q = self.to_q(latents)
        k, v = self.to_kv(torch.cat((x, latents), dim=-2)).chunk(2, dim=-1)
        sh = lambda t: t.view(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2)  # noqa: E731
        q, k, v = sh(q), sh(k), sh(v)
        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        w = (q * scale) @ (k * scale).transpose(-2, -1)
        w = torch.softmax(w.float(), dim=-1).type(w.dtype)
        out = (w @ v).permute(0, 2, 1, 3).reshape(b, l, -1)
        return self.to_out(out)


class TaskTokenResampler(nn.Module):
    def __init__(self, dim_in, dim_mid, dim_head, dim_out, num_layers, num_heads, ff_mult):
        super().__init__()
        self.proj_in1 = nn.Linear(dim_in, dim_mid)
        self.proj_in2 = nn.Linear(dim_in, dim_mid)
        self.proj_out = nn.Linear(dim_mid, dim_out)
        self.norm_out = nn.LayerNorm(dim_out)
        self.layers = nn.ModuleList([
            nn.ModuleList([PerceiverAttention(dim=dim_mid, dim_head=dim_head, heads=num_heads),
                           _feed_forward(dim_mid, mult=ff_mult)])
            for _ in range(num_layers)])

    def forward(self, x, queries):
        queries = self.proj_in1(queries)
        x = self.proj_in2(x)
        for attn, ff in self.layers:
            queries = attn(x, queries) + queries
            queries = ff(queries) + queries
        return self.norm_out(self.proj_out(queries))


class TaskTokenDepthHead(nn.Module):
    """LingBot's head wrapper: the only child is `projector` (key names match)."""

    def __init__(self, cfg: AlignQueryConfig, hidden: int):
        super().__init__()
        self.projector = TaskTokenResampler(
            dim_in=hidden, dim_mid=hidden, dim_head=cfg.dim_head, dim_out=cfg.dim_out,
            num_layers=cfg.num_layers, num_heads=cfg.num_heads, ff_mult=cfg.ff_mult)

    def forward(self, ctx, queries):
        return self.projector(ctx, queries)


HEADS = ("depth", "future_depth", "current_video", "future_video")


class AlignQueries(nn.Module):
    """The 4 query banks, the 2 shared task projections and the 4 heads."""

    def __init__(self, cfg: AlignQueryConfig, hidden: int):
        super().__init__()
        self.cfg = cfg
        n, k = int(cfg.num_backbone_tokens), int(cfg.num_task_tokens)
        if n % k:
            raise ValueError("num_backbone_tokens %d not divisible by num_task_tokens %d" % (n, k))
        # LingBot: nn.Parameter(torch.randn(256, H)) -- std 1, and each bank is
        # BOTH the source of its kind's task tokens (pooled) and its head's
        # output queries.
        for h in HEADS:
            setattr(self, h + "_align_embs", nn.Parameter(torch.randn(n, hidden)))
            setattr(self, h + "_align_head", TaskTokenDepthHead(cfg, hidden))
        self.current_shared_task_proj = nn.Linear(2 * hidden, hidden)
        self.future_shared_task_proj = nn.Linear(2 * hidden, hidden)

    def _pool(self, bank):
        k = int(self.cfg.num_task_tokens)
        return bank.view(k, bank.shape[0] // k, bank.shape[1]).mean(dim=1)

    def task_tokens(self):
        """[16, H]: 8 current then 8 future (LingBot V2 embed_prefix)."""
        cur = self.current_shared_task_proj(torch.cat(
            [self._pool(self.depth_align_embs), self._pool(self.current_video_align_embs)], -1))
        fut = self.future_shared_task_proj(torch.cat(
            [self._pool(self.future_depth_align_embs), self._pool(self.future_video_align_embs)], -1))
        return torch.cat([cur, fut], dim=0)

    def predict(self, image_tokens, task_hidden):
        """-> {head: [B, 256, dim_out]} (fp32).

        `image_tokens` [B, n_img, H]: the head camera's final-layer hidden states.
        `task_hidden` [B, 16, H]: final-layer hidden states at the 16 query positions.
        Detach rules from LingBot's robotwin.yaml: the future-depth and the
        future-video heads read a DETACHED image context
        (detach_future_image_feats / video.detach_image_feats), the current
        heads do not.
        """
        k = int(self.cfg.num_task_tokens)
        cur, fut = task_hidden[:, :k], task_hidden[:, k:2 * k]
        img_d = image_tokens.detach()
        ctx = {"depth": torch.cat([image_tokens, cur], 1),
               "future_depth": torch.cat([img_d, fut], 1),
               "current_video": torch.cat([image_tokens, cur], 1),
               "future_video": torch.cat([img_d, fut], 1)}
        out = {}
        for h in HEADS:
            c = ctx[h]
            q = getattr(self, h + "_align_embs")[None].expand(c.shape[0], -1, -1).to(c.dtype)
            out[h] = getattr(self, h + "_align_head")(c, q).float()
        return out

    def load_lingbot(self, model_dir: str, log=print) -> int:
        """Copy the 84 released `model.<name>` tensors (lingbot-vla-v2-6b) in place."""
        from safetensors import safe_open
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
        own = self.state_dict()
        want = {"model." + k: k for k in own}
        missing = [k for k in want if k not in idx]
        if missing:
            raise KeyError("lingbot checkpoint lacks %d align tensors, e.g. %s"
                           % (len(missing), missing[:3]))
        by_file = {}
        for src, dst in want.items():
            by_file.setdefault(idx[src], []).append((src, dst))
        new = {}
        for fn, pairs in by_file.items():
            with safe_open(os.path.join(model_dir, fn), framework="pt") as f:
                for src, dst in pairs:
                    t = f.get_tensor(src)
                    if tuple(t.shape) != tuple(own[dst].shape):
                        raise ValueError("%s: checkpoint %s vs model %s"
                                         % (dst, tuple(t.shape), tuple(own[dst].shape)))
                    new[dst] = t.to(own[dst].dtype)
        self.load_state_dict(new, strict=True)
        log("[align] loaded %d LingBot align tensors from %s" % (len(new), model_dir))
        return len(new)


def align_losses(pred, targets, video_mse_w=1.0, video_cos_w=0.2):
    """LingBot's align losses. -> (depth, future_depth, video) fp32 scalars.

    depth / future_depth: smooth-L1 (mean over all elements), `_emb_loss`.
    video: per branch MSE*1.0 + 0.2*(1 - mean per-token cosine), future + current
    summed (robotwin.yaml: use_smooth_l1_loss false, mse, cosine 0.2).
    """
    import torch.nn.functional as F

    def sl1(p, t):
        return F.smooth_l1_loss(p.float(), t.float().detach())

    def vid(p, t):
        t = t.float().detach()
        mse = F.mse_loss(p.float(), t)
        cos = 1.0 - F.cosine_similarity(F.normalize(p.float(), dim=-1, eps=1e-6),
                                        F.normalize(t, dim=-1, eps=1e-6), dim=-1, eps=1e-6).mean()
        return video_mse_w * mse + video_cos_w * cos

    return (sl1(pred["depth"], targets["depth"]),
            sl1(pred["future_depth"], targets["future_depth"]),
            vid(pred["future_video"], targets["future_video"])
            + vid(pred["current_video"], targets["current_video"]))
