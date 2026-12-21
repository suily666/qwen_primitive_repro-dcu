"""P3.5 (online) -- paste planned distractors onto cam_high at load time.

Why this is a loader transform and not a pre-rendered set of mp4s: the four
consistency constraints of the plan (S5.4) are only cheap to guarantee here.

  1. *One set of cut-outs and positions per episode.*  The plan is built offline
     and keyed by episode, so this class has no freedom to vary it -- there is
     no per-call sampling anywhere below.
  2. *Observation frames AND generation targets must both be pasted.*  This runs
     on the whole `[num_cameras, T, C, H, W]` clip before it is split into refs
     and targets, so it cannot paste one and miss the other.  Pasting only the
     observations would teach the model to ERASE the distractor.
  3. *cam_high only.*  The wrist cameras move every frame, so a correct paste
     there needs per-frame extrinsics; and a distractor is by construction
     outside the workspace, so it is mostly out of wrist view anyway.  This is
     a known partial coverage, not an oversight -- at evaluation `_random`
     clutter appears in all three views.
  4. Grounding negatives come from the same plan; see the plan builder.

Ordering matters: this must run BEFORE `VideoAugmentation`, so the pasted
object receives the same brightness/gamma/noise as the scene it is pasted into.
Photometrically untouched cut-outs on a jittered background are a trivial tell.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

PLAN_W, PLAN_H = 640, 480          # the resolution the plan's boxes are in


class RoboDojoPaste(nn.Module):
    def __init__(
        self,
        plan_path: str,
        cutout_dir: Optional[str] = None,
        cam_index: int = 0,
        enabled: bool = True,
        shadow: float = 0.25,
        cache_size: int = 1024,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.cam_index = int(cam_index)
        self.shadow = float(shadow)
        self.cache_size = int(cache_size)
        self._cache: Dict[Tuple[str, int, int], torch.Tensor] = {}
        self.plan: Dict[int, list] = {}
        self.cutout_dir = cutout_dir

        if not self.enabled:
            return
        if not plan_path or not os.path.exists(plan_path):
            # Loud, because a silently disabled augmentation looks exactly like
            # an augmentation that did not help.
            raise FileNotFoundError(f"RoboDojoPaste: no paste plan at {plan_path}")
        with open(plan_path) as fh:
            blob = json.load(fh)
        self.plan = {int(k): v for k, v in blob["episodes"].items()}
        self.cutout_dir = cutout_dir or blob.get("meta", {}).get("cutout_dir")
        if not self.cutout_dir or not os.path.isdir(self.cutout_dir):
            raise FileNotFoundError(
                f"RoboDojoPaste: cutout_dir {self.cutout_dir!r} is not a directory")
        logger.info("RoboDojoPaste: %d episodes planned, cut-outs in %s",
                    len(self.plan), self.cutout_dir)

    # ------------------------------------------------------------------ cutouts
    def _load(self, name: str, out_h: int, out_w: int, device, dtype) -> torch.Tensor:
        """RGBA cut-out resized to (out_h, out_w), as [4, h, w] in [0, 1]."""
        key = (name, out_h, out_w)
        hit = self._cache.get(key)
        if hit is not None:
            return hit.to(device=device, dtype=dtype)

        import numpy as np
        from PIL import Image

        arr = np.asarray(Image.open(os.path.join(self.cutout_dir, name)).convert("RGBA"))
        t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        t = F.interpolate(t[None], size=(out_h, out_w), mode="bilinear",
                          align_corners=False, antialias=True)[0].clamp_(0, 1)
        if len(self._cache) < self.cache_size:
            self._cache[key] = t
        return t.to(device=device, dtype=dtype)

    # ------------------------------------------------------------------ forward
    def forward(self, video: torch.Tensor, episode_index: Optional[int]) -> torch.Tensor:
        if not self.enabled or episode_index is None:
            return video
        items = self.plan.get(int(episode_index))
        if not items:
            return video
        if video.ndim != 5:
            raise ValueError(
                f"RoboDojoPaste expects [num_cameras, T, C, H, W], got {tuple(video.shape)}")
        n_cam, _, _, H, W = video.shape
        if self.cam_index >= n_cam:
            return video

        sx, sy = W / PLAN_W, H / PLAN_H
        out = video.clone()
        cam = out[self.cam_index]                      # [T, C, H, W]
        for it in items:                               # already in painter order
            x1, y1, x2, y2 = it["box"]
            x1, x2 = int(round(x1 * sx)), int(round(x2 * sx))
            y1, y2 = int(round(y1 * sy)), int(round(y2 * sy))
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(W, x2), min(H, y2)
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                continue
            patch = self._load(it["cutout"], y2 - y1, x2 - x1, cam.device, cam.dtype)
            # Crop the patch by the same amount the box was clipped, so an
            # object running off the edge is truncated rather than squashed.
            patch = patch[:, cy1 - y1: (cy1 - y1) + (cy2 - cy1),
                          cx1 - x1: (cx1 - x1) + (cx2 - cx1)]
            rgb, alpha = patch[:3], patch[3:4]

            if self.shadow > 0:
                # A contact shadow in the bottom fifth of the footprint. Without
                # it the object reads as floating, which is a cue a model can
                # use to separate real objects from pasted ones.
                sh = max(1, (cy2 - cy1) // 5)
                band = cam[:, :, cy2 - sh: cy2, cx1: cx2]
                fade = torch.linspace(1.0, 1.0 - self.shadow, sh,
                                      device=cam.device, dtype=cam.dtype)[None, None, :, None]
                cam[:, :, cy2 - sh: cy2, cx1: cx2] = band * fade

            dst = cam[:, :, cy1:cy2, cx1:cx2]          # [T, C, h, w]
            cam[:, :, cy1:cy2, cx1:cx2] = dst * (1.0 - alpha) + rgb * alpha
        return out

    def negatives(self, episode_index: int) -> list:
        """P3.6: the boxes we added, normalised -- these are NOT the referent."""
        out = []
        for it in self.plan.get(int(episode_index), []):
            x1, y1, x2, y2 = it["box"]
            out.append([round(x1 / PLAN_W, 4), round(y1 / PLAN_H, 4),
                        round(x2 / PLAN_W, 4), round(y2 / PLAN_H, 4)])
        return out
