"""Frozen DA3 ViT encoder for the action expert.

RGB in, depth-aware patch tokens out: DA3 (Depth Anything 3) fine-tunes DINOv2 for
geometry, and its DPT depth head reads four intermediate layers of the backbone
(DA3MONO-LARGE: ViT-L, layers 4/11/17/23, width 1024). We return a subset of those
layers' (normed) patch tokens, optionally average-pooled on the patch grid, and never
run the depth head.

The package lives at third_party/depth-anything-3/src (editable install in envs/da3);
in other envs put that directory on PYTHONPATH.
"""
from __future__ import annotations

import os
import sys
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

DA3_SRC = os.path.join(os.path.dirname(__file__), "..", "..", "..", "third_party", "depth-anything-3", "src")
DEFAULT_CKPT = "/cluster/scratch/users/xuzhihua/models/DA3MONO-LARGE"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH = 14


def load_backbone(ckpt: str) -> nn.Module:
    """Build only the ViT backbone from the checkpoint's config.json and load its weights.

    Bypasses depth_anything_3.api, which imports pycolmap (absent from the RoboTwin
    env torch_cu130) for its export utilities.
    """
    import json
    from depth_anything_3.cfg import create_object
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(ckpt, "config.json")))["config"]["net"]
    backbone = create_object(cfg)
    sd = load_file(os.path.join(ckpt, "model.safetensors"))
    for pre in ("model.backbone.", "backbone."):
        sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        if sub:
            break
    else:
        raise KeyError(f"no backbone weights in {ckpt}; first keys {list(sd)[:5]}")
    backbone.load_state_dict(sub, strict=True)
    return backbone


class DA3Encoder(nn.Module):
    """images uint8 [B, 3, H, W] (or float in [0, 1]) -> list of [B, h*w, C] per layer.

    layers: indices into the backbone's out_layers (0..3 = ViT blocks 4/11/17/23 for
    DA3MONO-LARGE). res: (H, W) the images are resized to; multiples of 14.
    pool: average-pool factor on the (H/14, W/14) token grid.
    """

    def __init__(self, ckpt: str = DEFAULT_CKPT, layers=(1, 3), res=(252, 336), pool: int = 2,
                 dtype=torch.bfloat16):
        super().__init__()
        src = os.path.abspath(DA3_SRC)
        if src not in sys.path:
            sys.path.insert(0, src)
        self.backbone = load_backbone(ckpt)
        self.backbone.requires_grad_(False).eval()
        self.trainable = False
        assert res[0] % PATCH == 0 and res[1] % PATCH == 0, res
        self.layers, self.res, self.pool, self.dtype = tuple(layers), tuple(res), int(pool), dtype
        self.patch = PATCH
        self.grid = (res[0] // PATCH, res[1] // PATCH)
        self.out_grid = (self.grid[0] // self.pool, self.grid[1] // self.pool)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    @property
    def dim(self) -> int:
        return int(self.backbone.pretrained.embed_dim)

    def train(self, mode: bool = True):
        self.trainable = mode
        return super().train(mode)

    def forward(self, img: torch.Tensor):
        x = img.float() / 255.0 if img.dtype == torch.uint8 else img.float()
        if tuple(x.shape[-2:]) != self.res:
            x = F.interpolate(x, size=self.res, mode="bilinear", align_corners=False, antialias=True)
        x = ((x - self.mean) / self.std)[:, None]  # [B, N=1, 3, H, W]
        with torch.no_grad() if not self.trainable else nullcontext():
            with torch.autocast("cuda", dtype=self.dtype, enabled=x.is_cuda):
                feats, _ = self.backbone(x, cam_token=None, export_feat_layers=[])
        out = []
        gh, gw = self.grid
        for i in self.layers:
            t = feats[i][0][:, 0]  # [B, P, C]
            if self.pool > 1:
                B, P, C = t.shape
                t = t.transpose(1, 2).reshape(B, C, gh, gw)
                t = F.avg_pool2d(t.float(), self.pool).flatten(2).transpose(1, 2)
            out.append(t.to(self.dtype))
        return out
