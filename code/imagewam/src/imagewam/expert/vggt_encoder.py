"""Frozen VGGT-Omega patch encoder with the DA3Encoder output contract."""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

VGGT_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "third_party", "vggt-omega"))
DEFAULT_CKPT = "/cluster/scratch/users/xuzhihua/models/vggt_omega/vggt_omega_1b_256_text.pt"


class VGGTOmegaEncoder(nn.Module):
    def __init__(self, ckpt: str = DEFAULT_CKPT, layers=(1, 3), res=(256, 352), pool: int = 2,
                 dtype=torch.bfloat16):
        super().__init__()
        if VGGT_SRC not in sys.path:
            sys.path.insert(0, VGGT_SRC)
        from vggt_omega.models import VGGTOmega
        self.backbone = VGGTOmega(enable_camera=False, enable_depth=False, autocast=False)
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        missing, _ = self.backbone.load_state_dict(sd, strict=False)
        if missing:
            raise KeyError(f"VGGT aggregator weights missing from {ckpt}: {missing[:5]}")
        self.backbone.requires_grad_(False).eval()
        assert res[0] % 16 == 0 and res[1] % 16 == 0, res
        if tuple(layers) == (1, 3):
            layers = (11, 23)
        self.layers, self.res, self.pool, self.dtype = tuple(layers), tuple(res), int(pool), dtype
        self.patch = 16
        self.grid = (res[0] // self.patch, res[1] // self.patch)
        self.out_grid = (self.grid[0] // self.pool, self.grid[1] // self.pool)

    @property
    def dim(self):
        return 1024

    def forward(self, img: torch.Tensor):
        x = img.float() / 255.0 if img.dtype == torch.uint8 else img.float()
        if tuple(x.shape[-2:]) != self.res:
            x = F.interpolate(x, size=self.res, mode="bilinear", align_corners=False, antialias=True)
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype, enabled=x.is_cuda):
            feats, patch_start = self.backbone.aggregator(x[:, None])
        out = []
        gh, gw = self.grid
        for i in self.layers:
            t = feats[i][:, 0, patch_start:, :self.dim].float()
            if self.pool > 1:
                B, P, C = t.shape
                t = t.transpose(1, 2).reshape(B, C, gh, gw)
                t = F.avg_pool2d(t, self.pool).flatten(2).transpose(1, 2)
            out.append(t.to(self.dtype))
        return out


def make_encoder(name="da3", ckpt=None, layers=(1, 3), res=(252, 336), pool=2):
    if name == "vggt_omega":
        if res == (252, 336):
            res = (256, 352)
        return VGGTOmegaEncoder(ckpt or DEFAULT_CKPT, layers=layers, res=res, pool=pool)
    if name == "da3":
        from .da3_encoder import DA3Encoder, DEFAULT_CKPT as DA3_CKPT
        return DA3Encoder(ckpt or DA3_CKPT, layers=layers, res=res, pool=pool)
    raise ValueError(f"unknown target vision encoder: {name}")
