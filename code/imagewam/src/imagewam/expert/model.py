"""Closed-loop primitive expert (doc sections 4 and 4.2).

One call: (verb, arm, the agent's point on the primitive's FIRST head frame, call index,
commanded joint state, DA3 tokens of the start head view and of the current head /
left wrist / right wrist views) ->
    * an H-row chunk of the arm's joint offsets q_{t+k} - q_t   (flow matching, K steps)
    * the gripper switch class inside the chunk                 (0 none, 1..H close at
      row k, H+1..2H open at row k)
    * the outcome class                                         (ok / unreached / empty / slip)

Tokens: [cond (verb, arm, call, state, point)] [start head] [cur head] [left] [right]
[grip query] [outcome query] [H noisy action rows]. Prefix tokens never attend to the
action rows, so the gripper / outcome heads (and the prefix KV) do not depend on the
flow noise or time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

VERBS = ("MOVE", "GRASP", "PLACE", "PRESS", "EFFECTOR")
OUTCOMES = ("ok", "fail_unreached", "fail_empty", "fail_slip")


@dataclass
class ExpertConfig:
    feat_dim: int = 1024
    n_layers_in: int = 2          # DA3 taps per token
    grid: tuple = (9, 12)         # pooled token grid per view
    width: int = 512
    depth: int = 6
    heads: int = 8
    H: int = 16
    n_joint: int = 6
    state_dim: int = 14
    max_calls: int = 16
    dropout: float = 0.0
    token_drop: float = 0.1       # training-time drop of vision tokens

    @property
    def n_grip(self):
        return 2 * self.H + 1


def sincos(x: torch.Tensor, dim: int, max_period: float = 10000.0):
    half = dim // 2
    f = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    a = x.float()[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1)


class Block(nn.Module):
    def __init__(self, w, h, p):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.o = nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.mlp = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))
        self.h, self.p = h, p

    def forward(self, x, mask):
        B, N, W = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, W // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0)
        x = x + self.o(a.transpose(1, 2).reshape(B, N, W))
        return x + self.mlp(self.n2(x))


class PrimitiveExpert(nn.Module):
    def __init__(self, cfg: ExpertConfig = ExpertConfig()):
        super().__init__()
        self.cfg = c = cfg
        W = c.width
        P = c.grid[0] * c.grid[1]
        self.in_proj = nn.ModuleList(nn.Linear(c.feat_dim, W) for _ in range(c.n_layers_in))
        self.in_norm = nn.LayerNorm(W)
        self.view_emb = nn.Parameter(torch.zeros(4, 1, W))        # start head, cur head, left, right
        self.pos_emb = nn.Parameter(torch.zeros(1, P, W))
        self.point_mark = nn.Parameter(torch.zeros(1, 1, W))       # added to start-head tokens near the point
        self.verb_emb = nn.Embedding(len(VERBS), W)
        self.arm_emb = nn.Embedding(2, W)
        self.call_emb = nn.Embedding(c.max_calls, W)
        self.state_proj = nn.Sequential(nn.Linear(c.state_dim, W), nn.GELU(), nn.Linear(W, W))
        self.point_proj = nn.Sequential(nn.Linear(64 + 1, W), nn.GELU(), nn.Linear(W, W))
        self.queries = nn.Parameter(torch.zeros(2, W))              # grip, outcome
        self.act_in = nn.Linear(c.n_joint, W)
        self.act_pos = nn.Parameter(torch.zeros(1, c.H, W))
        self.time_mlp = nn.Sequential(nn.Linear(W, W), nn.GELU(), nn.Linear(W, W))
        self.blocks = nn.ModuleList(Block(W, c.heads, c.dropout) for _ in range(c.depth))
        self.norm = nn.LayerNorm(W)
        self.act_out = nn.Linear(W, c.n_joint)
        self.grip_out = nn.Linear(W, c.n_grip)
        self.outcome_out = nn.Linear(W, len(OUTCOMES))
        for p in (self.view_emb, self.pos_emb, self.point_mark, self.queries, self.act_pos):
            nn.init.normal_(p, std=0.02)
        # grid centres in [0, 1] for the point mark
        gh, gw = c.grid
        yy, xx = torch.meshgrid((torch.arange(gh) + 0.5) / gh, (torch.arange(gw) + 0.5) / gw, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], -1).view(-1, 2), persistent=False)

    # ---- inputs -------------------------------------------------------------------
    def embed_views(self, feats):
        """feats [B, 4, P, L, C] (start head, cur head, left, right) -> [B, 4, P, W]."""
        x = sum(proj(feats[:, :, :, i].float()) for i, proj in enumerate(self.in_proj))
        return self.in_norm(x) + self.view_emb[None, :, 0][:, :, None] + self.pos_emb[:, None]

    def prefix(self, b):
        """b: dict of tensors (see train_sft.collate). Returns prefix tokens [B, Np, W]."""
        c = self.cfg
        v = self.embed_views(b["feats"])                                     # [B, 4, P, W]
        pt = b["point"].float() / 1000.0                                     # [B, 2] in [0, 1]
        ok = b["point_ok"].float()[:, None]
        d2 = ((self.grid_xy[None] - pt[:, None]) ** 2 * torch.tensor([c.grid[1] ** 2, c.grid[0] ** 2],
              device=pt.device)).sum(-1)                                     # in token cells^2
        mark = torch.exp(-0.5 * d2) * ok                                     # [B, P]
        v0 = v[:, 0] + mark[..., None] * self.point_mark
        vis = torch.cat([v0, v[:, 1:].flatten(1, 2)], 1)                     # [B, 4P, W]
        if self.training and c.token_drop > 0:
            keep = (torch.rand(vis.shape[:2], device=vis.device) > c.token_drop).float()[..., None]
            vis = vis * keep
        pe = torch.cat([sincos(pt * 100.0, 32).flatten(1), ok], -1)           # [B, 65]
        cond = torch.stack([
            self.verb_emb(b["verb"]), self.arm_emb(b["arm"]),
            self.call_emb(b["call_idx"].clamp(max=c.max_calls - 1)),
            self.state_proj(b["state"].float()), self.point_proj(pe)], 1)    # [B, 5, W]
        q = self.queries[None].expand(len(vis), -1, -1)
        return torch.cat([cond, vis, q], 1)

    def mask(self, n_pre, n_act, device):
        n = n_pre + n_act
        m = torch.ones(n, n, dtype=torch.bool, device=device)
        m[:n_pre, n_pre:] = False                                           # prefix does not see actions
        return m

    # ---- forward ------------------------------------------------------------------
    def forward(self, b, x_t, t):
        """x_t [B, H, J] noisy normalized chunk, t [B] in [0, 1].
        Returns velocity [B, H, J], grip logits [B, 2H+1], outcome logits [B, 4]."""
        pre = self.prefix(b)
        act = self.act_in(x_t) + self.act_pos + self.time_mlp(sincos(t * 1000.0, self.cfg.width))[:, None]
        x = torch.cat([pre, act], 1)
        m = self.mask(pre.shape[1], act.shape[1], x.device)
        for blk in self.blocks:
            x = blk(x, m)
        x = self.norm(x)
        n = pre.shape[1]
        return self.act_out(x[:, n:]), self.grip_out(x[:, n - 2]), self.outcome_out(x[:, n - 1])

    @torch.no_grad()
    def sample(self, b, steps: int = 4, generator=None):
        """Euler integration of the flow from noise (t=0) to the chunk (t=1).
        Returns normalized chunk [B, H, J], grip logits, outcome logits."""
        c = self.cfg
        B = b["verb"].shape[0]
        dev = b["verb"].device
        x = torch.randn(B, c.H, c.n_joint, device=dev, generator=generator)
        g = o = None
        for i in range(steps):
            t = torch.full((B,), i / steps, device=dev)
            v, g, o = self.forward(b, x, t)
            x = x + v / steps
        return x, g, o


def flow_loss(model: PrimitiveExpert, b, a1, act_w):
    """Rectified flow: x_t = t a1 + (1 - t) eps, target v = a1 - eps.
    a1 [B, H, J] normalized chunk; act_w [B] weight (0 masks perturbed samples)."""
    eps = torch.randn_like(a1)
    t = torch.rand(a1.shape[0], device=a1.device)
    t = 1 - (1 - t) ** 2                     # bias toward t near 1 (fine detail)
    x_t = t[:, None, None] * a1 + (1 - t[:, None, None]) * eps
    v, g, o = model(b, x_t, t)
    mse = ((v - (a1 - eps)) ** 2).mean((1, 2))
    l_act = (mse * act_w).sum() / act_w.sum().clamp(min=1)
    return l_act, g, o
