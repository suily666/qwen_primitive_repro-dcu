"""Frozen VGGT-Omega as a SECOND INPUT STREAM for the action tower.

docs/geo_stream_design_20260926.md is the design. In one line: the depth
branch and both distillation recipes tried to make the VLM's own tokens carry
geometry, and every arm was null or harmful; this hands VGGT's tokens to the
action tower directly, as a second set of keys/values beside Qwen's, so no loss
competes for the VLM's representation at all.

This module is the INPUT side only -- the frozen model and the bookkeeping that
lines its tokens up with Qwen's. The trainable half (per-block K/V projections
and the zero-init gates) is `GeoBranch` in qwen3vl_primitive.py, inside the
policy and inside its checkpoint. This one never is: hold it BESIDE the policy
(`Qwen3VLPrimitivePolicy.attach_geo_encoder`), like the distillation teachers,
so its ~4.6 GB of fp32 weights stay out of the optimiser, DDP's buckets and
every checkpoint.

Two things are inherited from `DistillTeachers` and are measurements, not
conventions:

* VGGT-Omega stays fp32 and only its aggregator runs, under bf16 autocast.
* The views are run at 240x320, where VGGT's 16-px patch grid IS the head
  view's merged Qwen grid (15x20), cell for cell. The wrists (8x10 in Qwen,
  decoded at 256x320) are area-pooled from 15x20 onto their own grid.
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


def view_token_index(visual_pos_masks, image_grid_thw, n_views, merge=2):
    """Sequence positions of the first `n_views` images' tokens, per sample.

    -> (idx [B, sum_v gh_v*gw_v] long, grids [(gh_v, gw_v)]).

    The index counterpart of `primitive_heads.view_tokens` (same cutting rule,
    same raises): images are located per sample from `visual_pos_masks` and cut
    by the processor's own `image_grid_thw`, because prompts differ in length
    and a shared offset would be right on one batch and silently wrong on the
    next. The geo stream uses it to give each VGGT token the rotary position of
    the Qwen image token in the same cell.
    """
    if visual_pos_masks is None or image_grid_thw is None:
        raise ValueError("view_token_index needs visual_pos_masks and image_grid_thw; "
                         "both are None unless the prompt actually carried images")
    B = visual_pos_masks.shape[0]
    g = image_grid_thw.tolist()
    if len(g) % B:
        raise ValueError("%d image grids for a batch of %d" % (len(g), B))
    n_img = len(g) // B
    if n_views > n_img:
        raise ValueError("asked for %d views but each sample has %d images"
                         % (n_views, n_img))
    m2 = int(merge) * int(merge)
    grids, out = None, []
    for b in range(B):
        pos = visual_pos_masks[b].nonzero(as_tuple=False).squeeze(-1)
        rows = g[b * n_img:(b + 1) * n_img]
        counts = [t * h * w // m2 for t, h, w in rows]
        if pos.numel() != sum(counts):
            raise ValueError("sample %d has %d image tokens but its grids account "
                             "for %d" % (b, int(pos.numel()), sum(counts)))
        these = [(h // int(merge), w // int(merge)) for _, h, w in rows[:n_views]]
        if grids is None:
            grids = these
        elif these != grids:
            raise ValueError("camera grids differ across the batch: %s vs %s"
                             % (grids, these))
        out.append(pos[:sum(counts[:n_views])])
    return torch.stack(out), grids


class TextXAttn(nn.Module):
    """VGGT reads text: a cross-attention from VGGT's tokens (after one global
    block) to the policy's text tokens, added residually.

    VGGT-Omega has no text INPUT -- its released `TextAlignmentHead` only reads
    an embedding OUT -- so this is new. The output projection is zero-initialised:
    an untrained adapter returns its input bit for bit, so VGGT starts as the
    released model. (Zero-init also means a test of "the text changes the output"
    must randomise `o` first -- see memory zero-init-output-head-trap.)
    """

    def __init__(self, dim: int, text_dim: int, num_heads: int = 16):
        super().__init__()
        self.h = int(num_heads)
        self.hd = int(dim) // self.h
        self.norm_x = nn.LayerNorm(int(dim))
        self.norm_t = nn.LayerNorm(int(text_dim))
        self.q = nn.Linear(int(dim), int(dim))
        self.k = nn.Linear(int(text_dim), int(dim))
        self.v = nn.Linear(int(text_dim), int(dim))
        self.o = nn.Linear(int(dim), int(dim))
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(self, x, text, text_mask):
        """x [B, M, C]; text [B, T, Ct]; text_mask [B, T] bool -> [B, M, C]."""
        B, M, C = x.shape
        T = text.shape[1]
        dt = self.q.weight.dtype
        q = self.q(self.norm_x(x.to(dt))).view(B, M, self.h, self.hd).transpose(1, 2)
        t = self.norm_t(text.to(dt))
        k = self.k(t).view(B, T, self.h, self.hd).transpose(1, 2)
        v = self.v(t).view(B, T, self.h, self.hd).transpose(1, 2)
        o = F.scaled_dot_product_attention(
            q, k.to(q.dtype), v.to(q.dtype),
            attn_mask=text_mask[:, None, None, :].to(torch.bool))
        return x + self.o(o.transpose(1, 2).reshape(B, M, C)).to(x.dtype)


class GeoEncoder(nn.Module):
    """VGGT-Omega aggregator -> {layer: [B, sum_v gh_v*gw_v, 2048]}.

    `layers` must be among the aggregator's CACHED layers (4, 11, 17, 23 on the
    released model -- the four its dense head reads); any other index comes back
    as None from the aggregator, so it is refused here instead.

    Frozen by default (the abl5_geo arm). `trainable=True` lets gradient into
    the aggregator; the policy then holds it as a SUBMODULE
    (`attach_geo_encoder`), so it is in the optimiser and the checkpoint.
    `heads=True` also builds VGGT's own camera and dense heads, loaded from the
    same released checkpoint, and every forward leaves their predictions on
    `last_recon` for the reconstruction loss (`geo_recon_loss.GeoReconLoss`).
    The heads read the same aggregator pass the tower reads -- one VGGT
    forward, not two.
    """

    def __init__(self, vggt_ckpt: str, vggt_src: str, layers=(4, 11, 17, 23),
                 run_hw=(240, 320), device="cuda", log=print,
                 trainable: bool = False, heads: bool = False,
                 grad_checkpoint: bool = False, text_dim: int = 0,
                 text_blocks=()):
        """`text_dim` / `text_blocks`: build a `TextXAttn` after each of these
        GLOBAL (inter-frame) aggregator blocks, reading `text_dim`-wide text
        tokens that every forward must then be given. Empty = no text path
        (every run before 2026-10-05), bit-identical to before."""
        super().__init__()
        self.layers = tuple(int(x) for x in layers)
        self.run_hw = (int(run_hw[0]), int(run_hw[1]))
        self.dev = torch.device(device)
        self.trainable = bool(trainable)
        self.heads = bool(heads)
        if self.heads and not self.trainable:
            raise ValueError("GeoEncoder(heads=True) is for the reconstruction loss, which "
                             "needs trainable=True (a frozen VGGT gets nothing from it)")
        if vggt_src and vggt_src not in sys.path:
            sys.path.insert(0, vggt_src)
        from vggt_omega.models import VGGTOmega

        self.vggt = VGGTOmega(enable_camera=self.heads, enable_depth=self.heads).to(self.dev)
        res = self.vggt.load_state_dict(torch.load(vggt_ckpt, map_location="cpu"),
                                        strict=False)
        if getattr(res, "missing_keys", None):
            log("[geo] VGGT: %d missing keys (heads this build does not enable), e.g. %s"
                % (len(res.missing_keys), res.missing_keys[:3]))
            if self.heads:
                hm = [k for k in res.missing_keys
                      if k.startswith(("camera_head.", "dense_head."))]
                if hm:
                    # A randomly initialised head would make the loss pull the
                    # aggregator towards whatever the head happens to need.
                    raise RuntimeError("the VGGT checkpoint has no weights for %d head "
                                       "tensors (%s ...)" % (len(hm), hm[:3]))
        #: pose_enc / depth / depth_conf of the last forward (heads=True only)
        self.last_recon = None
        if not self.trainable:
            self.vggt.eval()
            for p in self.vggt.parameters():
                p.requires_grad_(False)
        else:
            self.grad_checkpoint = bool(grad_checkpoint)
            if grad_checkpoint:
                # The aggregator's own switch (recompute each block in the
                # backward); the 4B control already sits at 67.8 of 80 GB.
                self.vggt.aggregator.use_checkpoint = True
            # The released checkpoint carries the text-alignment tokens for a
            # head this build never enables; anything the forward cannot reach
            # gets no gradient, so it is frozen rather than left to ZeRO.
            for n, p in self.vggt.named_parameters():
                if "text" in n or "align" in n:
                    p.requires_grad_(False)
            log("[geo] VGGT-Omega TRAINABLE: %.1fM params (%d frozen as unreachable)%s"
                % (sum(p.numel() for p in self.vggt.parameters() if p.requires_grad) / 1e6,
                   sum(1 for p in self.vggt.parameters() if not p.requires_grad),
                   "; camera + dense heads ON" if self.heads else ""))
        cached = set(int(i) for i in self.vggt.aggregator.cached_layer_indices)
        bad = [x for x in self.layers if x not in cached]
        if bad:
            raise ValueError("geo layers %s are not cached by the aggregator (cached: %s)"
                             % (bad, sorted(cached)))
        # Text adapters: forward hooks on the chosen global blocks, so the
        # released checkpoint's keys are untouched (the adapters are
        # `text_xattn.*`, beside `vggt.*`). A hook also runs inside the
        # aggregator's activation-checkpoint recompute, reading the same `_text`.
        self.text_blocks = tuple(int(i) for i in text_blocks)
        self.text_xattn = None
        self._text = None
        if self.text_blocks:
            if not int(text_dim):
                raise ValueError("text_blocks without text_dim")
            if not self.trainable:
                raise ValueError("the VGGT text adapters are trained: needs trainable=True")
            nblk = len(self.vggt.aggregator.inter_frame_blocks)
            bad = [i for i in self.text_blocks if not 0 <= i < nblk]
            if bad:
                raise ValueError("text_blocks %s outside the %d global blocks" % (bad, nblk))
            dim = int(self.vggt.aggregator.camera_token.shape[-1])
            self.text_xattn = nn.ModuleDict({
                str(i): TextXAttn(dim, int(text_dim)) for i in self.text_blocks}).to(self.dev)
            for i in self.text_blocks:
                self.vggt.aggregator.inter_frame_blocks[i].register_forward_hook(
                    self._text_hook(str(i)))
            log("[geo] VGGT reads TEXT: cross-attention after global blocks %s (%.1fM params, "
                "zero-init out)" % (list(self.text_blocks),
                                    sum(p.numel() for p in self.text_xattn.parameters()) / 1e6))
        self.patch = int(getattr(self.vggt.aggregator, "patch_size", 16))
        if self.run_hw[0] % self.patch or self.run_hw[1] % self.patch:
            raise ValueError("run size %s is not a multiple of VGGT's %d-px patch"
                             % (self.run_hw, self.patch))
        log("[geo] VGGT-Omega %s, layers %s at %dx%d (%dx%d patches)"
            % ("trainable" if self.trainable else "frozen", list(self.layers),
               self.run_hw[0], self.run_hw[1],
               self.run_hw[0] // self.patch, self.run_hw[1] // self.patch))

    def train(self, mode: bool = True):
        # Frozen means frozen: a parent's .train() must not flip VGGT's own
        # dropout/norm behaviour. A trainable one follows its parent.
        return super().train(bool(mode) and self.trainable)

    def _text_hook(self, key):
        def hook(module, args, out):
            if self._text is None:
                raise RuntimeError("this GeoEncoder reads text but was given none")
            text, mask = self._text
            # global blocks see [B, V*N, C]: every view's tokens read the text.
            return self.text_xattn[key](out, text, mask)
        return hook

    def forward(self, views01, grids, text=None, text_mask=None):
        """`views01` [B, V, 3, H, W] in [0, 1]; `grids` = the Qwen grid of each view.
        `text` [B, T, text_dim] / `text_mask` [B, T]: required iff text_blocks."""
        if bool(self.text_blocks) != (text is not None):
            raise ValueError("GeoEncoder text_blocks=%s but text %s given"
                             % (list(self.text_blocks), "was" if text is not None else "was not"))
        if text is not None:
            if text_mask is None:
                text_mask = torch.ones(text.shape[:2], dtype=torch.bool, device=text.device)
            # Kept after the forward on purpose: a non-reentrant activation
            # checkpoint re-runs the hooked blocks in the BACKWARD and must read
            # the same text (forward/backward pairs are sequential, also under
            # grad accumulation).
            self._text = (text.to(self.dev), text_mask.to(self.dev).bool())
        if not self.trainable:
            with torch.no_grad():
                return self._forward(views01, grids)
        return self._forward(views01, grids)

    def _forward(self, views01, grids):
        B, V, C, H, W = views01.shape
        if V != len(grids):
            raise ValueError("%d views for %d grids" % (V, len(grids)))
        rh, rw = self.run_hw
        x = views01.to(self.dev, torch.float32)
        if (H, W) != (rh, rw):
            x = F.interpolate(x.reshape(B * V, C, H, W), size=(rh, rw),
                              mode="area").reshape(B, V, C, rh, rw)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            outs, start = self.vggt.aggregator(x)
        self.last_recon = None
        if self.heads:
            # Exactly VGGTOmega.forward's head calls: fp32, autocast off.
            with torch.autocast("cuda", enabled=False):
                pose_enc = self.vggt.camera_head(outs, patch_token_start=start)
                if getattr(self, "grad_checkpoint", False) and self.training \
                        and torch.is_grad_enabled():
                    # The DPT head runs fp32 at full resolution on every view;
                    # its activations, not the aggregator's, are what the 4B
                    # recipe has no room for (preflights 4855/4861).
                    from torch.utils.checkpoint import checkpoint
                    depth, depth_conf = checkpoint(
                        lambda o, im: self.vggt.dense_head(o, images=im,
                                                           patch_token_start=start),
                        outs, x, use_reentrant=False)
                else:
                    depth, depth_conf = self.vggt.dense_head(outs, images=x,
                                                             patch_token_start=start)
            self.last_recon = {"pose_enc": pose_enc, "depth": depth,
                               "depth_conf": depth_conf, "images": x}
        gh, gw = rh // self.patch, rw // self.patch
        feats = {}
        for layer in self.layers:
            tok = outs[layer]
            if tok is None:
                raise RuntimeError("VGGT-Omega returned no tokens for layer %d" % layer)
            f = tok[:, :, int(start):].float()                   # [B, V, P, D]
            if f.shape[2] != gh * gw:
                raise RuntimeError("VGGT returned %d patch tokens per view for a %dx%d grid"
                                   % (f.shape[2], gh, gw))
            D = f.shape[-1]
            per = []
            for v, (vh, vw) in enumerate(grids):
                fv = f[:, v]
                if (vh, vw) != (gh, gw):
                    fv = F.adaptive_avg_pool2d(
                        fv.transpose(1, 2).reshape(B, D, gh, gw), (vh, vw))
                    fv = fv.reshape(B, D, vh * vw).transpose(1, 2)
                per.append(fv)
            feats[layer] = torch.cat(per, dim=1)
        return feats
