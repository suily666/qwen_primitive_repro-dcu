"""EgoThink egocentric VQA corpus for mixed VLM + action training.

Data layout is HF `datasets` parquet, one config per skill family::

    <root>/Activity/test-00000-of-00001.parquet
    <root>/Forecasting/test-00000-of-00001.parquet
    ... 12 families, 50-100 rows each

Each row is `{image: binary JPEG/PNG bytes, question: str, answer: str}`.  The
images are FULL-RESOLUTION egocentric frames (1440x1080 up to 2560x1920, 0.5-4
MB each) packed into a single ~60-130 MB parquet row group, so random access to
one row means decompressing the whole row group (~0.1 s).  Pulling that apart
once into a `json + image_root` layout -- the same shape `CaptionDataset` reads
-- turns every training read into a ~40 kB JPEG:

    python scripts/data/prepare_ego_think.py --out /path/to/EgoThink/prepared

`EgoThinkDataset` then reads that manifest.  It deliberately does NOT fall back
to decoding parquet per sample: in a 64-worker dataloader that is ~0.1 s of
decoding per sample, which silently taxes every step.
"""

from __future__ import annotations

import glob
import io
import json
import logging
import os
from typing import Optional, Sequence

from PIL import Image

from .vlm_qa_base import VLMQADataset

logger = logging.getLogger(__name__)

#: Manifest name written by `prepare_egothink` inside the output directory.
MANIFEST_NAME = "egothink.json"

#: HF config names, in the order the dataset card lists them.
SUBSETS = [
    "Activity",
    "Forecasting",
    "Localization_location",
    "Localization_spatial",
    "Object_affordance",
    "Object_attribute",
    "Object_existence",
    "Planning_assistance",
    "Planning_navigation",
    "Reasoning_comparing",
    "Reasoning_counting",
    "Reasoning_situated",
]


def prepare_egothink(
    root: str,
    out_dir: str,
    resize_hw: Sequence[int] = (480, 640),
    subsets: Optional[Sequence[str]] = None,
    quality: int = 92,
) -> str:
    """Decompress the EgoThink parquet shards into `<out_dir>` + a manifest.

    Idempotent: an existing manifest is returned untouched, so re-running it
    (e.g. from a slurm array of ranks) does not rewrite 700 JPEGs.  Returns the
    manifest path.
    """
    import pyarrow.parquet as pq

    out_dir = str(out_dir)
    manifest_path = os.path.join(out_dir, MANIFEST_NAME)
    if os.path.exists(manifest_path):
        logger.info("EgoThink prepared manifest already exists: %s", manifest_path)
        return manifest_path

    h, w = int(resize_hw[0]), int(resize_hw[1])
    subsets = list(subsets) if subsets else SUBSETS
    records: list[dict] = []
    for subset in subsets:
        shards = sorted(glob.glob(os.path.join(str(root), subset, "*.parquet")))
        if not shards:
            logger.warning("EgoThink: no parquet shards under %s/%s", root, subset)
            continue
        index = 0
        subset_dir = os.path.join(out_dir, "images", subset)
        os.makedirs(subset_dir, exist_ok=True)
        for shard in shards:
            table = pq.ParquetFile(shard).read()  # 一个 row group, 整读最快
            for row in range(table.num_rows):
                blob = table.column("image")[row].as_py()["bytes"]
                if not blob:
                    continue
                name = f"{index:05d}.jpg"
                dst = os.path.join(subset_dir, name)
                if not os.path.exists(dst):
                    image = Image.open(io.BytesIO(blob)).convert("RGB")
                    # 先写 .tmp 再 os.replace: 多个 rank 同时跑 prepare 时, 另一个
                    # 进程不会看到写了一半的 JPEG。
                    tmp_img = dst + ".tmp"
                    image.resize((w, h), Image.BICUBIC).save(
                        tmp_img, format="JPEG", quality=quality,
                    )
                    os.replace(tmp_img, dst)
                records.append({
                    "image": os.path.join("images", subset, name),
                    "question": table.column("question")[row].as_py(),
                    "answer": table.column("answer")[row].as_py(),
                    "subset": subset,
                })
                index += 1
        logger.info("EgoThink: %s -> %d samples", subset, index)

    os.makedirs(out_dir, exist_ok=True)
    tmp = manifest_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"resize_hw": [h, w], "samples": records}, f, ensure_ascii=False)
    os.replace(tmp, manifest_path)  # 原子落盘, 多 rank 竞争时不会读到半截文件
    logger.info("EgoThink: wrote %d samples to %s", len(records), manifest_path)
    return manifest_path


class EgoThinkDataset(VLMQADataset):
    """`json_path` + `image_root` over the output of `prepare_egothink`.

    `json_path` is the manifest (`<prepared>/egothink.json`) and `image_root` the
    directory the manifest's relative image paths hang off (i.e. `<prepared>`),
    matching `CaptionDataset`'s convention.
    """

    def __init__(
        self,
        json_path: str,
        image_root: str,
        resize_hw: Sequence[int] = (480, 640),
        caption_max_tokens: int = 512,
        seed: int = 0,
        limit: Optional[int] = None,
        max_load_retries: int = 8,
    ):
        super().__init__(
            resize_hw=resize_hw,
            caption_max_tokens=caption_max_tokens,
            seed=seed,
            limit=limit,
            max_load_retries=max_load_retries,
        )
        self.image_root = str(image_root)
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):  # 容忍裸样本列表
            payload = {"resize_hw": None, "samples": payload}
        self.samples = payload["samples"]
        prepared_hw = payload.get("resize_hw")
        if prepared_hw and tuple(prepared_hw) != tuple(self.resize_hw):
            logger.warning(
                "EgoThinkDataset: prepared images are %s but resize_hw is %s; "
                "the dataset will resize on the fly. Re-run prepare_egothink to "
                "bake in the training canvas.", prepared_hw, self.resize_hw,
            )
        logger.info(
            "EgoThinkDataset: %d samples from %s (images: %s, resize=%s)",
            len(self.samples), json_path, self.image_root, self.resize_hw,
        )

    def _records(self):
        return self.samples

    def _load(self, idx: int):
        sample = self.samples[idx]
        path = os.path.join(self.image_root, sample["image"])
        image = Image.open(path).convert("RGB")
        return [image], sample["question"], sample["answer"]
