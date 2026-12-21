"""Product name + SKU image per sample for the Qwen3-VL primitive policy (Zerith, user 2026-11-26; opt-in).

Same semantics as the flux-action 8288 recipe (flux_action/training/product_dataset.py) and its LingBot port
(lingbotvla/data/vla_data/product.py), so the three packages see the product the same way:
  * sidecar ``meta/products.jsonl`` of the data tree: one row per episode with ``product_name`` (None for EDF
    exceptions) and ``sku_image`` (a white-padded square PNG relative to the data root, None when the catalog has
    no front view).
  * training: with probability ``mask`` (0.2) the product is MASKED (generic task, blank image); rows without a
    name are always masked.  Otherwise task -> "<task>. product: <name>" and the SKU image is shown unless an
    independent ``img_drop`` (0.1) draw drops it.  Validation / deploy: no masking, no drop.
  * the image is ONE extra image placed right AFTER the current camera views and BEFORE the recent frames, so the
    head view stays image 0 and the recent-frame spans (taken from the end of the image list) are unchanged.  An
    absent image is a white ``size`` x ``size`` square, so every sample has the same number of images.
Draws use torch's RNG (the DataLoader seeds every worker).
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

SEP = ". product: "


def with_product(task: str, name):
    return f"{task.rstrip('.')}{SEP}{name}" if name else task


class ProductStore:
    def __init__(self, sidecar: str, root: str | None = None, mask: float = 0.2, img_drop: float = 0.1,
                 size: int = 256):
        self.root = root or os.path.dirname(os.path.dirname(os.path.abspath(sidecar)))
        self.mask, self.img_drop, self.size = float(mask), float(img_drop), int(size)
        self.rows = {}
        for line in open(sidecar, encoding="utf-8"):
            r = json.loads(line)
            self.rows[int(r["episode_index"])] = r
        self.n_named = sum(1 for r in self.rows.values() if r.get("product_name"))
        self.n_image = sum(1 for r in self.rows.values() if r.get("product_name") and r.get("sku_image"))
        self._cache = {}

    def __len__(self):
        return len(self.rows)

    def blank(self):
        from PIL import Image
        return Image.new("RGB", (self.size, self.size), (255, 255, 255))

    def _image(self, rel):
        im = self._cache.get(rel)
        if im is None:
            from PIL import Image
            im = Image.open(os.path.join(self.root, rel)).convert("RGB")
            if im.size != (self.size, self.size):
                im = im.resize((self.size, self.size), Image.BICUBIC)
            self._cache[rel] = im
        return im.copy()

    def __call__(self, episode_index: int, task: str, training: bool):
        """-> (task, PIL image, shown: bool)."""
        r = self.rows.get(int(episode_index))
        if r is None:
            raise KeyError("episode %d has no products.jsonl row" % int(episode_index))
        masked = training and float(torch.rand(())) < self.mask
        drop = training and float(torch.rand(())) < self.img_drop
        if not r.get("product_name") or masked:
            return task, self.blank(), False
        task = with_product(task, r["product_name"])
        if r.get("sku_image") and not drop:
            return task, self._image(r["sku_image"]), True
        return task, self.blank(), False
