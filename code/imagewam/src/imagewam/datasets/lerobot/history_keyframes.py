"""Rolling pooled-keyframe history: the dataloader half (docs S8.7).

Serves the <=5 most recent keyframes STRICTLY BEFORE the observation frame, as
pixels, at the same resolution and with the same resize the observation path
uses. The model half pools each to 4x4 = 16 tokens.

Two invariants are enforced here rather than assumed, because neither shows up
in a loss curve:

  CAUSALITY   every returned frame index is < the observation frame index.  A
              frame at or after it leaks the video-generation target, which is
              exactly what the model is being asked to predict.
  DEPLOYABILITY  the selection rule is "the last k keyframes before now", which
              a host can maintain online from a stream.  Anything needing the
              whole episode -- 5 uniformly spaced frames, say -- would train
              fine and be impossible to serve.

Returns a VARIABLE number of frames (0 at an episode's start). No padding and
no learned empty slot: the prefix simply carries fewer <img> blocks, which the
attention mask already handles, and it makes "early in the episode" and
"history dropped for cost" the same code path.
"""

from __future__ import annotations

import bisect
import json
import logging
import os
import random
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


class KeyframeHistory:
    def __init__(
        self,
        root: str,
        max_frames: int = 5,
        dropout: float = 0.0,
        enabled: bool = True,
    ):
        self.enabled = bool(enabled)
        self.max_frames = int(max_frames)
        self.dropout = float(dropout)
        self.root = root
        self.index: Dict[int, List[int]] = {}
        self.view_hw = None
        if not self.enabled:
            return
        path = os.path.join(root, "index.json")
        if not os.path.exists(path):
            # Loud: a silently disabled history looks exactly like a history
            # that did not help.
            raise FileNotFoundError(
                f"KeyframeHistory: no index at {path}. Run "
                "scripts/data/extract_robodojo_keyframes.py (and its `merge`)."
            )
        with open(path) as fh:
            blob = json.load(fh)
        self.view_hw = tuple(blob.get("view_hw", (384, 512)))
        self.index = {int(k): list(v) for k, v in blob["episodes"].items()}
        logger.info(
            "KeyframeHistory: %d episodes, %d keyframes, view %s, max %d, dropout %.2f",
            len(self.index), sum(len(v) for v in self.index.values()),
            self.view_hw, self.max_frames, self.dropout,
        )

    # ------------------------------------------------------------------ lookup
    def frame_indices(self, episode_index: int, frame_index: int) -> List[int]:
        """The <= max_frames keyframes strictly before `frame_index`."""
        ks = self.index.get(int(episode_index))
        if not ks:
            return []
        # bisect_left: an entry EQUAL to the observation frame is excluded, not
        # merely unlikely.  That is the causality guard.
        cut = bisect.bisect_left(ks, int(frame_index))
        return ks[max(0, cut - self.max_frames): cut]

    def load(self, episode_index: int, frame_index: int) -> Optional[torch.Tensor]:
        """[k, 3, H, W] in [0, 1], oldest first; None when there is no history.

        [0, 1] is the range the augmentations expect, NOT the range the model
        sees.  The caller applies `normalize_transform` (mean/std 0.5 -> [-1, 1])
        afterwards, exactly as it does for the observation views -- see
        `RobotVideoDataset.__getitem__`.
        """
        if not self.enabled:
            return None
        if self.dropout > 0.0 and random.random() < self.dropout:
            return None
        idx = self.frame_indices(episode_index, frame_index)
        if not idx:
            return None
        assert all(f < int(frame_index) for f in idx), (
            f"history leak: episode {episode_index} frame {frame_index} got {idx}"
        )
        import numpy as np
        from PIL import Image

        out = []
        d = os.path.join(self.root, "frames", f"ep{int(episode_index):06d}")
        for f in idx:
            p = os.path.join(d, f"{f:06d}.jpg")
            if not os.path.exists(p):
                continue
            # np.array, not np.asarray: asarray hands back PIL's read-only
            # buffer, and `torch.from_numpy` then warns about non-writable
            # storage on EVERY dataloader worker (warning dedup is per-process,
            # so 64 workers print it 64 times and bury the training log).
            arr = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
            # [0, 1] -- the state the observation is in at the point where the
            # caller picks this up (decode + resize, before paste, photometric
            # and `normalize_transform`).  History frames bypass
            # `train_transforms`, so this has to be matched by hand: a history
            # frame must be numerically the same thing as the observation it
            # once was, at the same stage of the pipeline.
            out.append(torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0))
        if not out:
            return None
        return torch.stack(out)
