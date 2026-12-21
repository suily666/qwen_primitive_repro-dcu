"""Clean -> randomized image augmentation for the target head (RoboTwin c2r protocol: clean demos
only). Approximates demo_randomized's random_background / cluttered_table / random_light on clean
renders, on the GPU:

    background  pixels on the table plane or far away (mask from frame-0 depth) replaced by another
                sample's image (flipped, recoloured) or by smooth procedural noise
    clutter     1-4 rectangles copied from other samples, kept away from the agent's point
    light       brightness / contrast / saturation / gamma / per-channel tint, sometimes extreme

x: float [B, 3, H, W] in [0, 1]. Returns the same shape. The mask and points are optional.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def bg_mask(depth, K, M, tol=0.006, far=1.0):
    """frame-0 depth [H,W] -> bool [H,W]: table plane (|z - median z| < tol) or depth > far."""
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    d = depth.astype(np.float64)
    pc = np.stack([(u - K[0, 2]) / K[0, 0] * d, -(v - K[1, 2]) / K[1, 1] * d, -d, np.ones_like(d)], -1)
    z = (pc @ np.asarray(M, np.float64).T)[..., 2]
    ok = np.isfinite(z) & (d > 0)
    zt = np.median(z[ok & (d < far)]) if (ok & (d < far)).any() else 0.74
    return (ok & (np.abs(z - zt) < tol)) | (d > far) | ~ok


def _jitter(x, g, strong=False):
    B = x.shape[0]
    dev = x.device
    r = lambda lo, hi: torch.empty(B, 1, 1, 1, device=dev).uniform_(lo, hi, generator=g)
    if strong:
        x = x * r(0.3, 2.0) * (1 + torch.empty(B, 3, 1, 1, device=dev).uniform_(-0.4, 0.4, generator=g))
    else:
        x = x * r(0.6, 1.2) * (1 + torch.empty(B, 3, 1, 1, device=dev).uniform_(-0.1, 0.1, generator=g))
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * r(0.7, 1.3) + m
    gray = x.mean(1, keepdim=True)
    x = (x - gray) * r(0.6, 1.4) + gray
    x = x.clamp(1e-4, 1) ** r(0.75, 1.35)
    return x.clamp(0, 1)


def _noise_tex(B, H, W, g, dev):
    s = int(torch.randint(4, 32, (1,), generator=g, device=dev))
    t = torch.rand(B, 3, s, max(1, s * W // H), generator=g, device=dev)
    return F.interpolate(t, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)


def c2r_aug(x, mask=None, pts=None, g=None, p_bg=0.6, p_clutter=0.6, p_light=0.9, p_strong=0.1,
            keep_px=40, max_clutter=4):
    """x [B,3,H,W] float [0,1]; mask [B,1,H,W] bool (background); pts [B,2] pixel (u, v)."""
    B, _, H, W = x.shape
    dev = x.device
    if g is None:
        g = torch.Generator(device=dev)
        g.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,))))
    rand = lambda: float(torch.rand(1, generator=g, device=dev))
    x = x.clone()
    x_orig = x.clone()
    if mask is not None:
        perm = torch.randperm(B, generator=g, device=dev)
        tex = x[perm].flip(-1) if rand() < 0.5 else x[perm].flip(-2)
        tex = _jitter(tex[:, torch.randperm(3, generator=g, device=dev)], g, strong=True)
        noise = _noise_tex(B, H, W, g, dev)
        use_noise = (torch.rand(B, 1, 1, 1, generator=g, device=dev) < 0.35)
        tex = torch.where(use_noise, noise, tex)
        on = (torch.rand(B, 1, 1, 1, generator=g, device=dev) < p_bg) & mask
        x = torch.where(on, tex, x)
    if B > 1:
        # clutter: with a mask, copy only OBJECT pixels (not table/background) of another scene,
        # from a window centred on one of its object pixels; without, plain rectangles
        sp = torch.randperm(B, generator=g, device=dev)
        src = x_orig[sp]
        smask = mask[sp] if mask is not None else None
        for i in range(B):
            if rand() >= p_clutter:
                continue
            obj = torch.nonzero(~smask[i, 0]) if smask is not None else None
            for _ in range(int(torch.randint(1, max_clutter + 1, (1,), generator=g, device=dev))):
                h = int(torch.randint(H // 12, H // 4, (1,), generator=g, device=dev))
                w = int(torch.randint(W // 12, W // 4, (1,), generator=g, device=dev))
                y0 = int(torch.randint(0, H - h, (1,), generator=g, device=dev))
                x0 = int(torch.randint(0, W - w, (1,), generator=g, device=dev))
                if pts is not None:
                    pu, pv = float(pts[i, 0]), float(pts[i, 1])
                    if x0 - keep_px < pu < x0 + w + keep_px and y0 - keep_px < pv < y0 + h + keep_px:
                        continue
                if obj is not None and len(obj):
                    c = obj[int(torch.randint(0, len(obj), (1,), generator=g, device=dev))]
                    sy = int(min(max(int(c[0]) - h // 2, 0), H - h))
                    sx = int(min(max(int(c[1]) - w // 2, 0), W - w))
                    m = ~smask[i, :, sy:sy + h, sx:sx + w]
                    x[i, :, y0:y0 + h, x0:x0 + w] = torch.where(m, src[i, :, sy:sy + h, sx:sx + w],
                                                                x[i, :, y0:y0 + h, x0:x0 + w])
                else:
                    sy = int(torch.randint(0, H - h, (1,), generator=g, device=dev))
                    sx = int(torch.randint(0, W - w, (1,), generator=g, device=dev))
                    x[i, :, y0:y0 + h, x0:x0 + w] = src[i, :, sy:sy + h, sx:sx + w]
    if p_light > 0:
        lit = torch.rand(B, 1, 1, 1, generator=g, device=dev) < p_light
        strong = torch.rand(B, 1, 1, 1, generator=g, device=dev) < p_strong
        x = torch.where(lit, torch.where(strong, _jitter(x, g, True), _jitter(x, g)), x)
    return x


def _cam_xyz(depth, K):
    """depth [B,H,W] -> camera-frame points (OpenGL axes, as the B lift) [B,H,W,4]."""
    B, H, W = depth.shape
    v, u = torch.meshgrid(torch.arange(H, device=depth.device, dtype=depth.dtype),
                          torch.arange(W, device=depth.device, dtype=depth.dtype), indexing="ij")
    fx, fy = K[:, 0, 0, None, None], K[:, 1, 1, None, None]
    cx, cy = K[:, 0, 2, None, None], K[:, 1, 2, None, None]
    return torch.stack([(u - cx) / fx * depth, -(v - cy) / fy * depth, -depth, torch.ones_like(depth)], -1)


def project(pw, K, M):
    """world points [B,...,3] -> pixel (u, v) and depth along the view axis."""
    Minv = torch.linalg.inv(M)
    sh = pw.shape
    p = torch.cat([pw, torch.ones_like(pw[..., :1])], -1).reshape(sh[0], -1, 4)
    pc = torch.einsum("bij,bnj->bni", Minv, p)
    z = -pc[..., 2]
    u = K[:, 0, 0, None] * pc[..., 0] / z + K[:, 0, 2, None]
    v = -K[:, 1, 1, None] * pc[..., 1] / z + K[:, 1, 2, None]
    return u.reshape(sh[:-1]), v.reshape(sh[:-1]), z.reshape(sh[:-1])


def height_warp(x, depth, K, M, dz, fill_iters=4):
    """Re-render x [B,C,H,W] as if the SCENE were raised by dz [B] metres (world z), by forward
    splatting every pixel with its frame-0 depth (far first, so near pixels win) and filling the
    small holes from neighbours. Approximates demo_randomized's random_table_height on clean data."""
    B, C, H, W = x.shape
    pc = _cam_xyz(depth.float(), K.float())                                   # [B,H,W,4]
    pw = torch.einsum("bij,bhwj->bhwi", M.float(), pc)[..., :3]
    pw = pw + torch.stack([torch.zeros_like(dz), torch.zeros_like(dz), dz], -1).float()[:, None, None]
    u2, v2, z2 = project(pw, K.float(), M.float())
    ui, vi = u2.round().long(), v2.round().long()
    ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H) & (z2 > 0) & torch.isfinite(z2) & (depth > 0)
    out = torch.zeros_like(x)
    hit = torch.zeros(B, 1, H, W, device=x.device, dtype=x.dtype)
    for b in range(B):
        o = ok[b].flatten()
        src = torch.nonzero(o)[:, 0]
        dst = (vi[b].flatten() * W + ui[b].flatten())[src]
        order = torch.argsort(z2[b].flatten()[src], descending=True)          # far first
        src, dst = src[order], dst[order]
        out[b].view(C, -1)[:, dst] = x[b].reshape(C, -1)[:, src]
        hit[b].view(-1)[dst] = 1.0
    for _ in range(fill_iters):
        num = F.avg_pool2d(out * hit, 3, 1, 1)
        den = F.avg_pool2d(hit, 3, 1, 1)
        fill = num / den.clamp(min=1e-6)
        out = torch.where(hit > 0, out, fill)
        hit = torch.where(hit > 0, hit, (den > 0).to(hit.dtype))
    return out


def crop_t(img, u, v, size):
    """img [3,H,W] tensor -> [3,size,size] centred at (u, v), zero padded (train_target.crop)."""
    _, H, W = img.shape
    h = size // 2
    x0, y0 = int(round(u)) - h, int(round(v)) - h
    out = img.new_zeros(3, size, size)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + size), min(H, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        out[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[:, sy0:sy1, sx0:sx1]
    return out
