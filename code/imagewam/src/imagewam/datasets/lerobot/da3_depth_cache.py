"""Precomputed DA3 depth (scripts/da3_probe/precompute_da3_depth.py) -> FLUX3 depth canvases.

The qwen+FLUX3 depth-WAM stack (`--stack qwen_flux3`, docs/qwen_flux2_depth_wam_design_20261022_zh.md)
reads, per sample, the DA3 depth of the CURRENT frame (FLUX3 `image_cond` input) and of the frame
where the current element ends (`PrimitiveLabelStore.element_end`, the future target). Both are laid
out like FLUX3's compact_288x256 RGB canvas: head 192x256 on top, left | right wrist 96x128 below.

Normalisation is PER FRAME AND PER CAMERA TILE: DA3's absolute scale drifts frame to frame (CV
0.23-0.31 measured, logs/da3_probe/full), so each tile is mapped by its own 2/98 percentile to
[-1, 1] (near = -1). The raw cache keeps DA3's values, so this choice can change without rerunning DA3.
"""
from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
import torch

CANVAS_HW = (288, 256)
TILES = (("head", (0, 0)), ("left", (192, 0)), ("right", (192, 128)))


def normalize_tile(d: np.ndarray, pct=(2.0, 98.0)) -> np.ndarray:
    d = d.astype(np.float32)
    lo, hi = np.percentile(d, pct[0]), np.percentile(d, pct[1])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-6:
        return np.zeros_like(d)
    return np.clip((d - lo) / (hi - lo), 0.0, 1.0) * 2.0 - 1.0


class Da3DepthCache:
    """Per-worker reader with a small LRU of decompressed episodes."""

    def __init__(self, root: str, lru: int = 4):
        self.root = str(root)
        if not os.path.isdir(self.root):
            raise FileNotFoundError("DA3 depth cache not found: %s" % self.root)
        self.lru = int(lru)
        self._eps: OrderedDict = OrderedDict()

    def _episode(self, ep: int) -> dict:
        ep = int(ep)
        if ep in self._eps:
            self._eps.move_to_end(ep)
            return self._eps[ep]
        p = os.path.join(self.root, "episode_%06d.npz" % ep)
        if not os.path.exists(p):
            raise FileNotFoundError("no DA3 depth for episode %d (%s); run precompute_da3_depth.py"
                                    % (ep, p))
        with np.load(p) as z:
            arrs = {k: z[k] for k, _ in TILES}
        self._eps[ep] = arrs
        while len(self._eps) > self.lru:
            self._eps.popitem(last=False)
        return arrs

    def canvas(self, ep: int, frame: int) -> torch.Tensor:
        """[288, 256] float32 in [-1, 1] for `frame` of episode `ep`."""
        arrs = self._episode(ep)
        T = arrs["head"].shape[0]
        f = int(frame)
        if not 0 <= f < T:
            raise IndexError("frame %d outside DA3 cache of episode %d (T=%d)" % (f, int(ep), T))
        return compose_canvas({name: arrs[name][f] for name, _ in TILES})


def compose_canvas(tiles: dict) -> torch.Tensor:
    """{head [192,256], left/right [96,128]} raw DA3 depth -> [288, 256] canvas in [-1, 1]."""
    out = np.zeros(CANVAS_HW, np.float32)
    for name, (r, c) in TILES:
        tile = normalize_tile(tiles[name])
        out[r:r + tile.shape[0], c:c + tile.shape[1]] = tile
    return torch.from_numpy(out)


TILE_HW = {"head": (192, 256), "left": (96, 128), "right": (96, 128)}
DA3_INPUT_HW = (480, 640)          # the LeRobot export's camera resolution (what the cache saw)


class Da3LiveDepth:
    """Deploy-time twin of scripts/da3_probe/precompute_da3_depth.py: DA3MONO on the live head /
    left / right RGB -> the same canvas `Da3DepthCache.canvas` returns. Frames are first resized
    to the export's 480x640 so DA3 sees the same input geometry, then the depth goes through the
    same INTER_AREA resize, float16 rounding and per-tile normalisation as the cache."""

    def __init__(self, model_path: str = "/cluster/scratch/users/xuzhihua/models/DA3MONO-LARGE",
                 device="cuda", process_res: int = 504):
        from ...utils.da3_loader import import_da3
        DepthAnything3 = import_da3()
        self.model = DepthAnything3.from_pretrained(model_path).to(device).eval()
        self.process_res = int(process_res)

    @torch.no_grad()
    def canvas(self, head, left, right) -> torch.Tensor:
        """uint8 RGB [H, W, 3] x3 -> [288, 256] float32 in [-1, 1]."""
        import cv2
        H, W = DA3_INPUT_HW
        rgb = [np.ascontiguousarray(x if x.shape[:2] == (H, W)
                                    else cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR))
               for x in (head, left, right)]
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            d = np.asarray(self.model.inference(rgb, process_res=self.process_res,
                                                export_dir=None).depth, dtype=np.float32)
        tiles = {}
        for i, name in enumerate(("head", "left", "right")):
            h, w = TILE_HW[name]
            tiles[name] = cv2.resize(d[i], (w, h), interpolation=cv2.INTER_AREA).astype(np.float16)
        return compose_canvas(tiles)
