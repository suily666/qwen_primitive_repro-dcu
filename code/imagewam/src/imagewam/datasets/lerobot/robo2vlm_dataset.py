"""Robo2VLM-1 multiple-choice VQA corpus for mixed VLM + action training.

Source layout (HF `keplerccc/Robo2VLM-1`, downloaded as-is)::

    <root>/data/train-00000-of-00262.parquet ... (678,034 rows)
    <root>/data/test-0000X-of-00003.parquet      (6,676 rows)

Each row is `{id, question, choices: str (a Python list literal), correct_answer:
int, image: {bytes, path}}`.  `id` encodes the source robot dataset, the task, the
trajectory and the question template (`droid_<task>_<traj>_q<k>`).  As with EgoThink,
images live inside ~400 MB parquet row groups, so a per-sample parquet read would
decompress a whole row group; `prepare_robo2vlm` writes every image ONCE (original
bytes, no re-encode) plus a manifest, and `Robo2VLMDataset` reads that:

    python -c "from imagewam.datasets.lerobot.robo2vlm_dataset import prepare_robo2vlm as p; \\
               p('<root>', '<out>', shard=(i, n))"     # n shards in parallel, then
    python -c "...; p('<root>', '<out>', merge=True)"  # one manifest

Prompt format (one sample = one question)::

    <question>
    Options:
    A. <choice 0>
    B. <choice 1>
    ...
    Answer with the letter of the correct option.

and the CE target is `"<letter>. <choice text>"`.
"""

from __future__ import annotations

import ast
import glob
import json
import logging
import os
from typing import Optional, Sequence

from PIL import Image

from .vlm_qa_base import VLMQADataset

logger = logging.getLogger(__name__)

MANIFEST_NAME = "robo2vlm.json"
LETTERS = "ABCDEFGHIJ"


def format_mc(question: str, choices: Sequence[str], correct: int) -> tuple[str, str]:
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    q = f"{question.strip()}\nOptions:\n{opts}\nAnswer with the letter of the correct option."
    return q, f"{LETTERS[correct]}. {choices[correct]}"


def parse_id(sample_id: str) -> dict:
    """`droid_remove_the_black_object_from_the_box_1353_q3` -> source/task/traj/qtype."""
    head, _, q = sample_id.rpartition("_q")
    src, _, rest = head.partition("_")
    task, _, traj = rest.rpartition("_")
    return {"source": src, "task": task, "traj": traj, "qtype": f"q{q}"}


def prepare_robo2vlm(root: str, out_dir: str, split: str = "train", shard: tuple[int, int] = (0, 1),
                     merge: bool = False) -> str:
    """Write images + a per-shard record list; `merge=True` joins shards into the manifest."""
    import pyarrow.parquet as pq

    out_dir = str(out_dir)
    manifest = os.path.join(out_dir, MANIFEST_NAME)
    if merge:
        recs = []
        for p in sorted(glob.glob(os.path.join(out_dir, f"_records_{split}_*.json"))):
            recs += json.load(open(p))
        tmp = manifest + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"split": split, "samples": recs}, f, ensure_ascii=False)
        os.replace(tmp, manifest)
        logger.info("Robo2VLM: %d samples -> %s", len(recs), manifest)
        return manifest
    si, sn = shard
    files = sorted(glob.glob(os.path.join(str(root), "data", f"{split}-*.parquet")))[si::sn]
    for fpath in files:
        stem = os.path.basename(fpath).split(".")[0]
        rec_path = os.path.join(out_dir, f"_records_{split}_{stem}.json")
        if os.path.exists(rec_path):
            continue
        img_dir = os.path.join(out_dir, "images", stem)
        os.makedirs(img_dir, exist_ok=True)
        recs, k = [], 0
        pf = pq.ParquetFile(fpath)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg)
            ids, qs = t.column("id").to_pylist(), t.column("question").to_pylist()
            chs, ans = t.column("choices").to_pylist(), t.column("correct_answer").to_pylist()
            imgs = t.column("image").to_pylist()
            for sid, q, ch, a, im in zip(ids, qs, chs, ans, imgs):
                blob = (im or {}).get("bytes")
                choices = ast.literal_eval(ch) if isinstance(ch, str) else list(ch)
                if not blob or not (0 <= int(a) < len(choices)):
                    continue
                ext = os.path.splitext((im or {}).get("path") or "")[1].lower() or ".jpg"
                # ids embed the full task text (up to ~400 chars): name files by row ordinal
                rel = os.path.join("images", stem, f"{k:06d}{ext}")
                k += 1
                dst = os.path.join(out_dir, rel)
                if not os.path.exists(dst):
                    with open(dst + ".tmp", "wb") as f:
                        f.write(blob)
                    os.replace(dst + ".tmp", dst)
                recs.append({"id": sid, "image": rel, "question": q, "choices": [str(c) for c in choices],
                             "answer": int(a), **parse_id(sid)})
        with open(rec_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(recs, f, ensure_ascii=False)
        os.replace(rec_path + ".tmp", rec_path)
        logger.info("Robo2VLM: %s -> %d samples", stem, len(recs))
    return out_dir


class Robo2VLMDataset(VLMQADataset):
    """`json_path` (the merged manifest) + `image_root` (the prepare output dir)."""

    def __init__(
        self,
        json_path: str,
        image_root: str,
        resize_hw: Sequence[int] = (480, 640),
        caption_max_tokens: int = 64,
        seed: int = 0,
        limit: Optional[int] = None,
        max_load_retries: int = 8,
    ):
        super().__init__(resize_hw=resize_hw, caption_max_tokens=caption_max_tokens, seed=seed,
                         limit=limit, max_load_retries=max_load_retries)
        self.image_root = str(image_root)
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.samples = payload["samples"] if isinstance(payload, dict) else payload
        logger.info("Robo2VLMDataset: %d samples from %s", len(self.samples), json_path)

    def _records(self):
        return self.samples

    def _load(self, idx: int):
        s = self.samples[idx]
        image = Image.open(os.path.join(self.image_root, s["image"])).convert("RGB")
        q, a = format_mc(s["question"], s["choices"], int(s["answer"]))
        return [image], q, a
