"""Object-paste augmentation for the RoboTwin primitive dataset (cam_high only).

Same plan format and the same four rules as `robodojo_paste.RoboDojoPaste`
(one plan per episode, built offline by scripts/data/94_build_robotwin_paste_plan.py;
cut-outs only from clean-50 TRAINING episodes of OTHER tasks; cam_high only;
runs before the photometric jitter). Two differences, both about this dataset:

  * the frames arrive as the head view [3, T, H, W] in [-1, 1] plus the recent
    buffer [n, 3, H, W] in [0, 1] -- both are the head camera, so both are
    pasted with the SAME plan, or the recent frames would show the distractor
    appearing and disappearing, which is motion the policy would learn to read;
  * the plan's placements avoid the whole episode's projected arm sweep, because
    a paste is drawn ON TOP of everything: an arm passing over a pasted object
    would be occluded by it. That is enforced when the plan is built.

`prob` is per SAMPLE: a clean view stays in the training distribution, which is
also what the clean evaluation split looks like.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

PLAN_W, PLAN_H = 640, 480


class RoboTwinPaste:
    def __init__(self, plan_path: str, prob: float = 0.5, shadow: float = 0.25,
                 cache_size: int = 2048):
        if not plan_path or not os.path.exists(plan_path):
            raise FileNotFoundError(f"RoboTwinPaste: no paste plan at {plan_path}")
        with open(plan_path) as fh:
            blob = json.load(fh)
        self.plan = {int(k): v for k, v in blob["episodes"].items()}
        self.cutout_dir = blob["meta"]["cutout_dir"]
        if not os.path.isdir(self.cutout_dir):
            raise FileNotFoundError(f"RoboTwinPaste: cutout_dir {self.cutout_dir!r} missing")
        self.prob = float(prob)
        self.shadow = float(shadow)
        self.cache_size = int(cache_size)
        self._cache: Dict[Tuple[str, int, int], torch.Tensor] = {}

    def __len__(self):
        return len(self.plan)

    def _load(self, name: str, h: int, w: int) -> torch.Tensor:
        key = (name, h, w)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        import numpy as np
        from PIL import Image
        arr = np.array(Image.open(os.path.join(self.cutout_dir, name)).convert("RGBA"))
        t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        t = F.interpolate(t[None], size=(h, w), mode="bilinear", align_corners=False,
                          antialias=True)[0].clamp_(0, 1)
        if len(self._cache) < self.cache_size:
            self._cache[key] = t
        return t

    def paste(self, cam: torch.Tensor, items) -> torch.Tensor:
        """cam: [T, C, H, W] in [0, 1] (modified in place and returned)."""
        _, _, H, W = cam.shape
        sx, sy = W / PLAN_W, H / PLAN_H
        for it in items:                                   # painter order from the plan
            x1, y1, x2, y2 = it["box"]
            x1, x2 = int(round(x1 * sx)), int(round(x2 * sx))
            y1, y2 = int(round(y1 * sy)), int(round(y2 * sy))
            cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                continue
            patch = self._load(it["cutout"], y2 - y1, x2 - x1).to(cam.device, cam.dtype)
            patch = patch[:, cy1 - y1: cy2 - y1, cx1 - x1: cx2 - x1]
            rgb, alpha = patch[:3], patch[3:4]
            if self.shadow > 0:
                sh = max(1, (cy2 - cy1) // 5)
                fade = torch.linspace(1.0, 1.0 - self.shadow, sh, device=cam.device,
                                      dtype=cam.dtype)[None, None, :, None]
                # RoboDojoPaste's contact shadow: the bottom fifth of the box
                band = cam[:, :, cy2 - sh: cy2, cx1: cx2]
                cam[:, :, cy2 - sh: cy2, cx1: cx2] = band * fade
            dst = cam[:, :, cy1:cy2, cx1:cx2]
            cam[:, :, cy1:cy2, cx1:cx2] = dst * (1.0 - alpha) + rgb * alpha
        return cam

    def apply_sample(self, s: dict, episode_index: int, rng) -> bool:
        """Paste into the sample's head view and recent frames. True if pasted."""
        items = self.plan.get(int(episode_index))
        if not items or rng.random() >= self.prob:
            return False
        views = s.get("video_views")
        if views:
            v = views[0]                                   # [3, T, H, W], pm1
            cam = (v.permute(1, 0, 2, 3).float() * 0.5 + 0.5)
            cam = self.paste(cam, items)
            views = list(views)
            views[0] = (cam * 2.0 - 1.0).permute(1, 0, 2, 3).to(v.dtype).contiguous()
            s["video_views"] = views
        elif s.get("video") is not None:
            v = s["video"]
            cam = (v.permute(1, 0, 2, 3).float() * 0.5 + 0.5)
            s["video"] = (self.paste(cam, items) * 2.0 - 1.0).permute(1, 0, 2, 3).to(v.dtype)
        rf = s.get("recent_frames")
        if rf is not None:                                 # [n, 3, H, W], unit range
            s["recent_frames"] = self.paste(rf.float().clone(), items).to(rf.dtype)
        fh = s.get("future_head")
        if fh is not None:          # align teachers' element-end head frame, unit
            s["future_head"] = self.paste(fh.float().clone(), items).to(fh.dtype)
        return True
