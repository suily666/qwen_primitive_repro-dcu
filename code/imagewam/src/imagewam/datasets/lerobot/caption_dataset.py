"""COCO caption dataset for mixed VLM+action training (LLaVA-OneVision format).

Each item is a PURE VLM sample: one image, one question, one caption.  It
shares NOTHING with the action pathway — no proprio, no reason latents, no
video frames.  `sample_kind="caption"` is what the expert's `training_loss`
routes on; action samples carry `sample_kind="action"` (set in
`RobotVideoDataset`).

Images are resized to the model's und-side canvas (640x480 by default) so the
caption forward reuses the exact same `_image_patch_pixels` encoding and
rotary slot machinery as the action samples — zero special cases downstream.
"""

from __future__ import annotations

import json
import logging
import os
import random

import torch
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

SAMPLE_KIND_CAPTION = "caption"


class CaptionDataset(Dataset):
    """LLaVA-OneVision style caption json + image folder.

    Args mirror the repo's dataset conventions: json path + image root are
    explicit, the resize target is explicit, and `__getitem__` returns a flat
    dict that the expert's caption branch can consume directly.
    """

    def __init__(
        self,
        json_path: str,
        image_root: str,
        resize_hw: tuple[int, int] = (480, 640),  # (H, W)
        caption_max_tokens: int = 512,
        seed: int = 0,
    ):
        super().__init__()
        self.image_root = str(image_root)
        self.resize_hw = (int(resize_hw[0]), int(resize_hw[1]))
        self.caption_max_tokens = int(caption_max_tokens)
        with open(json_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)
        # 每worker独立抖动采样起点, 避免各worker同步骤读取同一批图 (与动作数据
        # 的shuffle互补; DataLoader自身也会shuffle, 这里是防御性的)。
        self._offset = random.Random(seed).randrange(1 << 30)
        self._epoch = 0
        logger.info(
            "CaptionDataset: %d samples from %s (images: %s, resize=%s)",
            len(self.samples), json_path, self.image_root, self.resize_hw,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _image_path(self, item: dict) -> str:
        # LLaVA-OneVision COCO: `image` 字段全空, 用 id 拼 sharegpt4v 命名。
        name = item.get("image") or f"sharegpt4v_coco_{item['id']}.jpg"
        return os.path.join(self.image_root, name)

    def __getitem__(self, idx: int) -> dict:
        item = self.samples[(idx + self._offset) % len(self.samples)]
        path = self._image_path(item)
        image = Image.open(path).convert("RGB")
        image = image.resize((self.resize_hw[1], self.resize_hw[0]), Image.BICUBIC)
        # to tensor, [0,1], CHW —— 与动作数据的 ToTensor 一致
        img_t = torch.from_numpy(
            __import__("numpy").asarray(image).copy()
        ).permute(2, 0, 1).float().div_(255.0)

        question = item["conversations"][0]["value"].replace("<image>\n", "").strip()
        caption = item["conversations"][1]["value"].strip()
        return {
            "sample_kind": SAMPLE_KIND_CAPTION,
            "image": img_t,
            "question": question,
            "caption": caption,
            "caption_max_tokens": self.caption_max_tokens,
        }


class WeightedConcatDataset(Dataset):
    """Concatenate datasets with fixed sampling weights (e.g. action:caption = 3:1).

    An index draw picks a source dataset by weight, then an item uniformly
    within it.  Length is the WEIGHTED virtual length (`sum(len_i * w_i / w_max)`)
    rounded up to keep `len(dataset)` stable across weight choices; the actual
    visit frequency of each source is exactly `w_i / sum(w)`.

    The draw IGNORES the `idx` it is handed, so the sampler's index stream is not
    what makes samples distinct -- the RNG is.  Dataloader workers are forked and
    inherit an identical `random.Random` state, and `ResumableEpochSampler` hands
    every rank the same permutation, so a single shared RNG makes worker k of
    every rank return the same (source, item) on its n-th call: a global batch of
    `num_processes * num_workers` would hold only `local_batch_size` distinct
    samples.  `_worker_rng` reseeds per process to prevent that.
    """

    def __init__(self, datasets: list, weights: list[float], seed: int = 0):
        super().__init__()
        assert len(datasets) == len(weights) and len(datasets) >= 1
        assert all(w > 0 for w in weights), f"weights must be positive: {weights}"
        self.datasets = datasets
        self.weights = [float(w) for w in weights]
        total = sum(self.weights)
        self._probs = [w / total for w in self.weights]
        self._cum = []
        acc = 0.0
        for p in self._probs:
            acc += p
            self._cum.append(acc)
        self._cum[-1] = 1.0  # 数值安全
        max_w = max(self.weights)
        self._virtual_len = sum(
            int(round(len(ds) * w / max_w)) for ds, w in zip(self.datasets, self.weights)
        )
        self._seed = int(seed)
        self._rng = random.Random(self._seed)
        self._rng_key = None
        from imagewam.datasets.lerobot.caption_dataset import MixedCorpusCollate
        self.collate_fn = MixedCorpusCollate()

    def __len__(self) -> int:
        return self._virtual_len

    def _worker_rng(self) -> random.Random:
        """The stream for THIS process; see the class docstring."""
        import torch.utils.data as _tud
        info = _tud.get_worker_info()
        key = (os.getpid(), info.id if info is not None else -1)
        if key != self._rng_key:
            # 整型种子, 不用 hash(): 元组的 hash 依赖进程内随机化以外的因素, 这里
            # 只要 (进程, worker) 之间互不相同且可复现。
            self._rng = random.Random(self._seed * 1_000_003 + key[0] * 7919 + key[1])
            self._rng_key = key
        return self._rng

    def __getitem__(self, idx: int):
        rng = self._worker_rng()
        r = rng.random()
        for ds, cum in zip(self.datasets, self._cum):
            if r <= cum:
                return ds[rng.randrange(len(ds))]
        return self.datasets[-1][rng.randrange(len(self.datasets[-1]))]


class MixedCorpusCollate:
    """Collate for WeightedConcatDataset batches that may mix action and
    caption samples.

    Strategy: a batch is EITHER all-action or mixed.  For a mixed batch we
    cannot tensor-collate heterogeneous keys, so we keep the batch as a list
    of dicts under a reserved key and let the expert's training_loss route it
    (it already handles per-kind grouping).  For uniform action batches we
    defer to the default collate unchanged.
    """

    def __init__(self, base_collate=None):
        import torch.utils.data as _tud
        self.base = base_collate or _tud.default_collate

    def __call__(self, batch):
        kinds = {d.get("sample_kind", "action") for d in batch}
        if len(kinds) == 1 and "caption" not in kinds:
            return self.base(batch)
        # 混合 batch: caption dict 补齐 action 样本缺失的键(取第一个 action
        # 样本的键集合), None 占位; 反之亦然。default_collate 对 None 不支持,
        # 所以混合批次返回 list-of-dict, 由 expert 路由分组。
        return {"_mixed_batch": batch}
