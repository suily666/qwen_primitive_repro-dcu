"""Learned primitive TARGET (goal-expert route, 2026-11-06).

Replaces B's "2D point + depth + per-(task, verb, segment) median offset" with a network:
one call per targeted primitive, at the episode's first head frame (the frame B lifts from):

    in : verb, arm, segment type, joint state at the primitive start, the agent's point,
         DA3 tokens of the whole head view (pooled) and of a full-resolution crop around
         the point, optionally the rendered depth z_in under the point (B's input)
    out: z  = depth of the target ray point   (z_in + dz with depth, Z0 + dz without)
         off = world-frame offset              (target = ray(u, v, z) + off)

The executor is unchanged (B's): the oracle waypoint shape shifted by target - anchor.

Optional `flow` head (2026-11-09): instead of regressing the target/shape/rotation with
Smooth-L1, train a conditional rectified-flow policy over the full action
    a_t = [z* - z_in, off(3)]                 (4)
    a_w = [wp_k - target, r6_k] k=1..10      (10 x 9)
with per-dimension standardisation buffers.  Sampling is K Euler steps from x0 (zeros =
deterministic, randn = stochastic).  The WTA rotation head is kept for the non-flow path;
the flow path models r6 continuously and relies on the executor's `rot6d_to_mat` to
orthonormalise the rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .model import Block, sincos, VERBS

SEGS = ("reach", "grasp", "transport", "retreat", "release", "press", "effector", "hold", "other")


def seg_id(s):
    return SEGS.index(s) if s in SEGS else len(SEGS) - 1


@dataclass
class TargetConfig:
    feat_dim: int = 1024
    n_layers_in: int = 2
    grid: tuple = (9, 12)          # global head tokens
    crop_grid: tuple = (12, 12)    # crop tokens
    width: int = 512
    depth: int = 6
    heads: int = 8
    state_dim: int = 14
    use_depth: bool = True
    z0: float = 0.9                # metres, prior depth without z_in
    z_scale: float = 0.1           # dz output scale (m)
    off_scale: float = 0.05        # offset output scale (m)
    token_drop: float = 0.05
    n_wp: int = 0                  # >0: also predict the waypoint SHAPE, n_wp rows of
                                   # (xyz - target) / wp_scale and r6, absolute world frame
    wp_scale: float = 0.1
    n_cur_views: int = 0           # >0: also read the CURRENT head/left/right views at the primitive
                                   # start (in-hand object pose after a grasp), pooled like feat_g
    n_rot_modes: int = 1           # >1: winner-take-all rotation hypotheses + a mode classifier
                                   # (RoboTwin grasp/carry rotations are 90/180 deg multimodal)
    flow: bool = False             # conditional flow-matching head over target + waypoint rows
    flow_steps: int = 4            # Euler steps at sampling
    verb_moe: bool = False         # independent MLP target expert per primitive verb


class TargetNet(nn.Module):
    def __init__(self, cfg: TargetConfig = TargetConfig()):
        super().__init__()
        self.cfg = c = cfg
        W = c.width
        self.in_proj = nn.ModuleList(nn.Linear(c.feat_dim, W) for _ in range(c.n_layers_in))
        self.in_norm = nn.LayerNorm(W)
        self.pos_g = nn.Parameter(torch.zeros(1, c.grid[0] * c.grid[1], W))
        self.pos_c = nn.Parameter(torch.zeros(1, c.crop_grid[0] * c.crop_grid[1], W))
        if c.n_cur_views:
            self.pos_cur = nn.Parameter(torch.zeros(1, c.n_cur_views * c.grid[0] * c.grid[1], W))
            nn.init.normal_(self.pos_cur, std=0.02)
        self.verb_emb = nn.Embedding(len(VERBS), W)
        self.arm_emb = nn.Embedding(2, W)
        self.seg_emb = nn.Embedding(len(SEGS), W)
        self.state_proj = nn.Sequential(nn.Linear(c.state_dim, W), nn.GELU(), nn.Linear(W, W))
        self.point_proj = nn.Sequential(nn.Linear(64 + 32, W), nn.GELU(), nn.Linear(W, W))
        self.query = nn.Parameter(torch.zeros(1, 1, W))
        self.blocks = nn.ModuleList(Block(W, c.heads, 0.0) for _ in range(c.depth))
        self.norm = nn.LayerNorm(W)
        self.out = nn.Linear(W, 4)
        if c.verb_moe:
            self.verb_out = nn.ModuleList(nn.Sequential(nn.Linear(W, W), nn.GELU(), nn.Linear(W, 4))
                                          for _ in range(len(VERBS)))
            for expert in self.verb_out:
                nn.init.zeros_(expert[-1].weight)
                nn.init.zeros_(expert[-1].bias)
        if c.n_wp:
            self.wp_query = nn.Parameter(torch.zeros(1, c.n_wp, W))
            nn.init.normal_(self.wp_query, std=0.02)
            self.wp_out = nn.Linear(W, 9)
            if c.n_rot_modes > 1:
                self.rot_out = nn.Linear(W, 6 * c.n_rot_modes)
                self.mode_out = nn.Linear(W, c.n_rot_modes)
        if c.flow:
            assert c.n_wp > 0, "flow needs the waypoint rows"
            self.act_in_t = nn.Linear(4, W)
            self.act_in_w = nn.Linear(9, W)
            self.act_pos_t = nn.Parameter(torch.zeros(1, 1, W))
            self.act_pos_w = nn.Parameter(torch.zeros(1, c.n_wp, W))
            self.time_mlp = nn.Sequential(nn.Linear(W, W), nn.GELU(), nn.Linear(W, W))
            self.act_out_t = nn.Linear(W, 4)
            self.act_out_w = nn.Linear(W, 9)
            self.register_buffer("t_scale", torch.ones(4))
            self.register_buffer("w_scale", torch.ones(9))
            nn.init.normal_(self.act_pos_t, std=0.02)
            nn.init.normal_(self.act_pos_w, std=0.02)
            nn.init.zeros_(self.act_out_t.weight)
            nn.init.zeros_(self.act_out_t.bias)
            nn.init.zeros_(self.act_out_w.weight)
            nn.init.zeros_(self.act_out_w.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        for p in (self.pos_g, self.pos_c, self.query):
            nn.init.normal_(p, std=0.02)

    def _vis(self, f):
        """f [B, P, L, C] -> [B, P, W]"""
        return self.in_norm(sum(proj(f[:, :, i].float()) for i, proj in enumerate(self.in_proj)))

    def _prefix(self, b):
        """Condition + visual tokens (everything before the action/query tokens)."""
        c = self.cfg
        g = self._vis(b["feat_g"]) + self.pos_g
        cr = self._vis(b["feat_c"]) + self.pos_c
        vis = [g, cr]
        if c.n_cur_views:
            f = b["feat_cur"]                                           # [B, V, Pg, L, C]
            vis.append(self._vis(f.flatten(1, 2)) + self.pos_cur)
        vis = torch.cat(vis, 1)
        if self.training and c.token_drop > 0:
            vis = vis * (torch.rand(vis.shape[:2], device=vis.device) > c.token_drop).float()[..., None]
        z_in = b["z_in"].float() if c.use_depth else torch.full_like(b["point"][:, 0], c.z0)
        pe = torch.cat([sincos(b["point"].float() * 100.0, 32).flatten(1),
                        sincos(z_in * 100.0, 32)], -1)
        cond = torch.stack([self.verb_emb(b["verb"]), self.arm_emb(b["arm"]), self.seg_emb(b["seg"]),
                            self.state_proj(b["state"].float()), self.point_proj(pe)], 1)
        return cond, vis, z_in

    def forward(self, b):
        """b: feat_g [B,Pg,L,C], feat_c [B,Pc,L,C], verb, arm, seg [B], state [B,14],
        point [B,2] in [0,1], z_in [B] (m, used if cfg.use_depth).
        Returns z [B] (m), off [B,3] (m)."""
        c = self.cfg
        cond, vis, z_in = self._prefix(b)
        qs = [self.query.expand(len(vis), -1, -1)]
        if c.n_wp:
            qs.append(self.wp_query.expand(len(vis), -1, -1))
        x = torch.cat([cond, vis] + qs, 1)
        for blk in self.blocks:
            x = blk(x, None)
        x = self.norm(x)
        nq = 1 + c.n_wp
        h_target = x[:, -nq]
        o = self.out(h_target)
        if c.verb_moe:
            routed = torch.stack([expert(h_target) for expert in self.verb_out], 1)
            o = routed[torch.arange(len(h_target), device=h_target.device), b["verb"]]
        z, off = z_in + c.z_scale * o[:, 0], c.off_scale * o[:, 1:]
        if not c.n_wp:
            return z, off
        h = x[:, -c.n_wp:]
        w = self.wp_out(h)                                               # [B, n_wp, 9]
        if c.n_rot_modes <= 1:
            return z, off, torch.cat([w[..., :3] * c.wp_scale, w[..., 3:]], -1)
        B, M = len(h), c.n_rot_modes
        r6m = self.rot_out(h).view(B, c.n_wp, M, 6).transpose(1, 2)    # [B, M, n_wp, 6]
        logits = self.mode_out(x[:, -nq])                                # [B, M]
        sel = r6m[torch.arange(B, device=h.device), logits.argmax(-1)]  # [B, n_wp, 6]
        return (z, off, torch.cat([w[..., :3] * c.wp_scale, sel], -1),
                {"r6_modes": r6m, "mode_logits": logits})

    # ---- conditional flow matching -------------------------------------------------
    def forward_flow(self, b, x_t, t):
        """x_t: {"t": [B,4] (dz, off), "w": [B,n_wp,9] (dp, r6)} in standardized units;
        t [B] in [0,1]. Returns velocity for the same two tensors."""
        c = self.cfg
        cond, vis, _ = self._prefix(b)
        n_pre = cond.shape[1] + vis.shape[1]
        te = self.time_mlp(sincos(t.float() * 1000.0, c.width))
        at = self.act_in_t(x_t["t"].float())[:, None, :] + self.act_pos_t + te[:, None]
        aw = self.act_in_w(x_t["w"].float()) + self.act_pos_w + te[:, None]
        x = torch.cat([cond, vis, at, aw], 1)
        n = x.shape[1]
        m = torch.ones(n, n, dtype=torch.bool, device=x.device)
        m[:n_pre, n_pre:] = False                      # prefix never sees the noisy action
        for blk in self.blocks:
            x = blk(x, m)
        x = self.norm(x)
        return self.act_out_t(x[:, n_pre]), self.act_out_w(x[:, n_pre + 1:])

    @torch.no_grad()
    def sample(self, b, steps=None, generator=None, x0=None):
        """Euler integration from x0 (default randn; zeros = deterministic) to the action."""
        c = self.cfg
        steps = int(steps or c.flow_steps)
        B = b["verb"].shape[0]
        dev = b["verb"].device
        if x0 is None:
            x0 = {"t": torch.randn(B, 4, device=dev, generator=generator),
                  "w": torch.randn(B, c.n_wp, 9, device=dev, generator=generator)}
        x = {k: v.clone() for k, v in x0.items()}
        for i in range(steps):
            t = torch.full((B,), i / steps, device=dev)
            v_t, v_w = self.forward_flow(b, x, t)
            x = {"t": x["t"] + v_t / steps, "w": x["w"] + v_w / steps}
        return x


def ray_point(u, v, z, K, M):
    """pixel (u, v) at depth z (metres along the view axis) -> world xyz, B's convention.
    u, v, z [B]; K [B,3,3] intrinsic_cv; M [B,4,4] cam2world_gl."""
    fx, fy, cx, cy = K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2]
    pc = torch.stack([(u - cx) / fx * z, -(v - cy) / fy * z, -z, torch.ones_like(z)], -1)
    return (M @ pc[..., None])[..., 0][:, :3]


def decode_flow(a_t, a_w, b, t_scale, w_scale, z_in=None):
    """Standardized flow outputs -> target [B,3] and absolute rows [B,n_wp,9]."""
    at = a_t.float() * t_scale.float()
    aw = a_w.float() * w_scale.float()
    z_in = b["z_in"] if z_in is None else z_in
    z = z_in.float() + at[:, 0]
    target = ray_point(b["uv"][:, 0], b["uv"][:, 1], z, b["K"], b["M"]) + at[:, 1:4]
    return target, torch.cat([target[:, None] + aw[..., :3], aw[..., 3:]], -1)