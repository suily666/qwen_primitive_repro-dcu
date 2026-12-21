"""Shared plumbing for the VLM-only QA corpora mixed into action training.

Every corpus in this family (EgoThink / RoboBench / PhysBench, plus the
original LLaVA-OneVision COCO one in `caption_dataset.py`) emits the SAME flat
sample dict, consumed by `SenseNovaU1VideoExpert._caption_forward_losses`:

    {
      "sample_kind": "caption",      # routes the expert to the VLM path
      "image":       float32 [3, H, W] in [0, 1],
      "question":    str,            # user turn text
      "caption":     str,            # CE target (assistant turn)
      "caption_max_tokens": int,
    }

so `WeightedConcatDataset` can mix them with robot data and with each other
without a special case anywhere downstream.  What the base class centralises:

* the resize canvas -- it MUST equal the model's `caption_resize_hw`, because
  the expert derives its `<img>` block token count from that config rather than
  from the tensor it is handed, and asserts the two agree;
* the `[0, 1]` CHW tensor conversion (same pipeline as the action samples);
* the worker-jittered sampling offset (so each dataloader worker walks the
  corpus from a different phase instead of all 64 reading the same batch);
* a bounded retry around sample loading -- a handful of broken images in an
  88k-file corpus should cost a sample, not an epoch;
* the mixed-corpus collate, so a caption dataset is usable standalone as well
  as wrapped in `WeightedConcatDataset`.

The `caption_max_tokens` key is inert on the model side today: the expert
truncates with its own `caption_max_tokens` config (`sensenova_u1_video_expert
.py:2151`).  It is kept in the dict for interface parity with
`CaptionDataset`; the model config stays authoritative.
"""

from __future__ import annotations

import logging
import random
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# 单一来源: 专家端按这个值路由到 caption 分支, 不要在这里另造字面量。
from imagewam.datasets.lerobot.caption_dataset import (
    SAMPLE_KIND_CAPTION,
    MixedCorpusCollate,
)

logger = logging.getLogger(__name__)

#: 视频没有时长元数据时顺序解码的帧数上限, 避免把整段视频读进内存
#: (PhysBench 的 mp4 最长约 30 s)。
MAX_VIDEO_FRAMES = 4096


def to_chw_tensor(image: Image.Image, resize_hw: Sequence[int]) -> torch.Tensor:
    """PIL -> float32 [3, H, W] in [0, 1], stretched to exactly `resize_hw`.

    Stretched, not letterboxed: the caption canvas is a fixed patch grid and the
    expert's rotary indexes assume the whole canvas is image, so an aspect-
    preserving pad would waste tokens on a border that carries no signal.
    """
    h, w = int(resize_hw[0]), int(resize_hw[1])
    if image.size != (w, h):
        image = image.resize((w, h), Image.BICUBIC)
    arr = np.asarray(image.convert("RGB"))
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)


def grid_montage(
    images: Sequence[Image.Image],
    resize_hw: Sequence[int],
    fill: int = 0,
) -> Image.Image:
    """Pack N frames into ONE `resize_hw` canvas as an even grid.

    Video entries (74% of RoboBench, 60% of PhysBench) would otherwise lose all
    temporal content to a single frame.  A montage keeps the sequence while
    costing exactly one `<img>` block, i.e. the same tokens as a single frame --
    at the price of a smaller per-frame resolution.  Frames are laid out
    left-to-right, top-to-bottom, which is also what the question text is told.
    """
    h, w = int(resize_hw[0]), int(resize_hw[1])
    n = len(images)
    if n == 0:
        raise ValueError("grid_montage needs at least one frame")
    if n == 1:
        return images[0].convert("RGB").resize((w, h), Image.BICUBIC)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    cell_h, cell_w = max(h // rows, 1), max(w // cols, 1)
    canvas = Image.new("RGB", (w, h), (fill, fill, fill))
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        cell = img.convert("RGB").resize((cell_w, cell_h), Image.BICUBIC)
        canvas.paste(cell, (c * cell_w, r * cell_h))
    return canvas


def sample_video_frames(
    path: str,
    n: int = 1,
    mode: str = "middle",
    rng: Optional[random.Random] = None,
) -> list[Image.Image]:
    """Decode `n` frames from a video file at evenly spaced timestamps.

    One sequential decode pass, filling each target timestamp as it is reached:
    robust to missing container metadata, and cheaper than N independent seeks.
    `mode` only matters when `n == 1`; for `n > 1` the frames are spread evenly
    from start to end (`mode` is ignored).
    """
    import av  # PyAV: 训练环境已装 (av 16.x), 不额外引入 torchcodec 依赖

    rng = rng or random.Random(0)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        duration = None
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / av.time_base

        if n > 1:
            targets = (
                [duration * (i + 0.5) / n for i in range(n)]
                if duration
                else None
            )
        else:
            if duration is None or duration <= 0:
                targets = None
            elif mode == "first":
                targets = [0.0]
            elif mode == "last":
                targets = [max(duration - 1e-3, 0.0)]
            elif mode == "random":
                targets = [rng.uniform(0.0, max(duration - 1e-3, 0.0))]
            else:  # "middle"
                targets = [duration / 2.0]

        if targets is None:
            # 没有时长元数据: 顺序解码后按帧数均匀取, 但保留一个上限。
            frames = []
            for i, frame in enumerate(container.decode(stream)):
                if i >= MAX_VIDEO_FRAMES:
                    break
                frames.append(frame.to_image().convert("RGB"))
            if not frames:
                raise RuntimeError(f"no decodable video frames in {path}")
            if n == 1:
                pick = {"first": 0, "last": -1}.get(mode)
                if pick is None:
                    pick = len(frames) // 2 if mode != "random" else rng.randrange(len(frames))
                return [frames[pick]]
            step = max(len(frames) / n, 1.0)
            return [frames[min(int(i * step), len(frames) - 1)] for i in range(n)]

        out: list[Optional[Image.Image]] = [None] * len(targets)
        # 目标时刻为 0 时无需 seek; 否则先跳到第一个目标附近再顺扫。
        if targets[0] > 0:
            try:
                container.seek(int(targets[0] / stream.time_base), stream=stream)
            except Exception:
                pass  # 退化为从头解码
        idx, last = 0, None
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
            last = frame.to_image().convert("RGB")
            while idx < len(targets) and t >= targets[idx]:
                out[idx] = last
                idx += 1
            if idx >= len(targets):
                break
        if all(f is None for f in out):
            raise RuntimeError(f"no decodable video frames in {path}")
        # 视频短于预期时刻: 后面的目标用最后一帧补齐, 而不是整条样本失败。
        fallback = next((f for f in reversed(out) if f is not None), last)
        return [f if f is not None else fallback for f in out]


class VLMQADataset(Dataset):
    """Base for single-image VLM QA corpora.

    Subclasses provide `_records()` (the annotation rows, so `__len__` works
    without touching any image) and `_load(i) -> ([PIL.Image, ...], question, answer)`.
    """

    def __init__(
        self,
        resize_hw: Sequence[int] = (480, 640),
        caption_max_tokens: int = 512,
        seed: int = 0,
        limit: Optional[int] = None,
        max_load_retries: int = 8,
    ):
        super().__init__()
        assert len(resize_hw) == 2, resize_hw
        self.resize_hw = (int(resize_hw[0]), int(resize_hw[1]))
        self.caption_max_tokens = int(caption_max_tokens)
        self.limit = int(limit) if limit else None
        self.max_load_retries = int(max_load_retries)
        # 每 worker 独立抖动采样起点, 与动作数据的 shuffle 互补 (同 CaptionDataset)。
        self._offset = random.Random(seed).randrange(1 << 30)
        # 单独使用时也能正确 collate; WeightedConcatDataset 会再包一层。
        self.collate_fn = MixedCorpusCollate()

    # -- subclass hooks ----------------------------------------------------
    def _records(self) -> Sequence:
        raise NotImplementedError

    def _load(self, idx: int) -> tuple[list[Image.Image], str, str]:
        raise NotImplementedError

    # -- Dataset -----------------------------------------------------------
    def __len__(self) -> int:
        n = len(self._records())
        return min(n, self.limit) if self.limit else n

    def __getitem__(self, idx: int) -> dict:
        n = len(self)
        if n == 0:
            raise RuntimeError(f"{type(self).__name__} is empty")
        last_err: Optional[Exception] = None
        for attempt in range(self.max_load_retries):
            i = (idx + self._offset + attempt) % n
            try:
                images, question, answer = self._load(i)
                return self._sample(images, question, answer)
            except Exception as e:  # 坏图/缺文件不该让整个 epoch 挂掉
                last_err = e
                logger.warning(
                    "%s: skipping sample %d (%s: %s)",
                    type(self).__name__, i, type(e).__name__, e,
                )
        raise RuntimeError(
            f"{type(self).__name__}: {self.max_load_retries} consecutive "
            f"samples failed to load around index {idx} ({last_err!r})"
        )

    def _sample(self, images, question: str, answer: str) -> dict:
        """One or more frames -> the single-canvas caption sample.

        Several frames are packed into one montage: the expert's prefix carries
        exactly one `<img>` block whose token count is derived from
        `caption_resize_hw`, so a sample is one canvas by construction.
        """
        if isinstance(images, Image.Image):
            images = [images]
        images = list(images)
        if not images:
            raise ValueError("sample carries no images")
        canvas = images[0] if len(images) == 1 else grid_montage(images, self.resize_hw)
        question, answer = str(question).strip(), str(answer).strip()
        if not question or not answer:
            raise ValueError(f"empty question/answer (q={question!r}, a={answer!r})")
        return {
            "sample_kind": SAMPLE_KIND_CAPTION,
            "image": to_chw_tensor(canvas, self.resize_hw),
            "question": question,
            "caption": answer,
            "caption_max_tokens": self.caption_max_tokens,
        }


def pick_frames(
    paths: Sequence[str],
    frame_mode: str = "grid",
    grid_frames: int = 9,
    rng: Optional[random.Random] = None,
) -> list[str]:
    """Choose which of an entry's frame files to read.

    `grid` keeps up to `grid_frames` evenly spaced frames (the montage path);
    the rest pick a single representative one.  Reading is left to the caller so
    this stays testable without touching disk.
    """
    paths = list(paths)
    if not paths:
        raise ValueError("no frames to pick from")
    if len(paths) == 1:
        return paths
    rng = rng or random.Random(0)
    if frame_mode == "grid":
        n = min(int(grid_frames), len(paths))
        idx = [int(round(i * (len(paths) - 1) / max(n - 1, 1))) for i in range(n)]
        return [paths[i] for i in dict.fromkeys(idx)]  # 去重后保持时序
    if frame_mode == "first":
        return [paths[0]]
    if frame_mode == "last":
        return [paths[-1]]
    if frame_mode == "random":
        return [paths[rng.randrange(len(paths))]]
    return [paths[len(paths) // 2]]  # "middle"

