"""RoboBench embodied-reasoning VQA corpus for mixed VLM + action training.

Layout (88k files, downloaded as-is from `LeoFan01/RoboBench`)::

    <root>/<1_instruction_comprehension|...|5_error_analysis>/<...>/questions.json
    <root>/<...>/images/...                     # the referenced frames

Every `questions.json` is a list of items::

    {"unique_id": "<dir containing this item's frames>",
     "input_type": "image" | "video",
     "question": str,
     "gt_answer": str,          # "A" for the 1895 MCQ items, else free text
     "options": [str, ...],     # present exactly when gt_answer is a letter
     "image_urls": ["frame_00.png", ...],
     "task_type": [str, ...]}

`unique_id` is NOT a path on disk -- each subset flattens differently, and all
three layouts below occur (verified against the full file listing, 37126 image
references, zero misses)::

    A) <unique_id>/<url>                    15161 refs  per-item frame dir
    B) <dirname(unique_id)>/<url>            1231 refs  flat, url carries the name
    C) <dirname(unique_id)>/<uid minus _Qn>/<url>
                                            20734 refs  per-item dir, but the
                                                        `_Q1` question suffix is
                                                        not part of the dir name

so `_resolve` tries the three in order.  74% of items are video entries whose
`image_urls` are 2-30 sampled frames, so the default is `frame_mode="grid"`: a
montage keeps the temporal content the questions ask about at the cost of one
`<img>` block (the same tokens as a single frame).  These frames are PNGs
already on disk, so the montage costs no decoding.  One caveat: `grid_frames`
caps the montage, and the 131 `timestamp_analysis` items ask for a frame
interval in a 15-frame sequence -- raise `grid_frames` (e.g. 16) if that subset
matters more than per-frame resolution (9 cells of 3x3 give 160x213 px each,
16 give 120x160).

`dag.json` (present in some subsets) is not read: no question references it,
it is evaluation-side scaffolding.  Option lists ARE appended to the question
text -- in the json they are a separate field, so without that the answer letter
in the target would refer to nothing.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import random
import re
from typing import Optional, Sequence

from PIL import Image

from .vlm_qa_base import VLMQADataset, pick_frames

logger = logging.getLogger(__name__)

_QUESTION_SUFFIX = re.compile(r"_Q\d+$")

#: `answer_format` values, see `RoboBenchDataset._answer`.
ANSWER_FORMATS = ("letter_option", "letter", "option_text")

_OPTION_LETTERS = "ABCDEFGH"


class RoboBenchDataset(VLMQADataset):
    """`questions.json` scan + on-disk frame resolution."""

    def __init__(
        self,
        root: str,
        questions_globs: Optional[Sequence[str]] = None,
        task_types: Optional[Sequence[str]] = None,
        include_video: bool = True,
        frame_mode: str = "grid",
        grid_frames: int = 9,
        answer_format: str = "letter_option",
        append_options: bool = True,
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
        assert answer_format in ANSWER_FORMATS, (
            f"answer_format must be one of {ANSWER_FORMATS}, got {answer_format!r}"
        )
        self.root = str(root)
        self.frame_mode = str(frame_mode)
        self.grid_frames = int(grid_frames)
        self.answer_format = str(answer_format)
        self.append_options = bool(append_options)
        self._rng = random.Random(seed)

        globs = list(questions_globs) if questions_globs else [
            os.path.join(self.root, "*", "**", "questions.json"),
        ]
        files: list[str] = []
        for pattern in globs:
            files.extend(glob.glob(pattern, recursive=True))
        files = sorted(set(files))
        if not files:
            raise FileNotFoundError(
                f"no questions.json under {self.root} (patterns={globs}). "
                "Expected the LeoFan01/RoboBench download layout."
            )

        wanted = set(task_types) if task_types else None
        self.samples: list[dict] = []
        for path in files:
            with open(path, "r", encoding="utf-8") as f:
                items = json.load(f)
            if isinstance(items, dict):
                items = list(items.values())
            for item in items:
                if not include_video and item.get("input_type") == "video":
                    continue
                if wanted and "/".join(item.get("task_type") or []) not in wanted:
                    continue
                urls = list(item.get("image_urls") or [])
                if not urls:
                    continue
                self.samples.append({
                    "uid": item["unique_id"],
                    "urls": urls,
                    "input_type": item.get("input_type", "image"),
                    "question": item.get("question", ""),
                    "gt_answer": item.get("gt_answer", ""),
                    "options": list(item.get("options") or []),
                    "task_type": "/".join(item.get("task_type") or []),
                    "source": os.path.relpath(path, self.root),
                })
        if not self.samples:
            raise RuntimeError(f"RoboBench: no usable samples under {self.root}")
        logger.info(
            "RoboBenchDataset: %d samples from %d questions.json (root=%s, "
            "frame_mode=%s, answer_format=%s)",
            len(self.samples), len(files), self.root, self.frame_mode, self.answer_format,
        )

    def _records(self):
        return self.samples

    # ------------------------------------------------------------------
    # frame resolution
    # ------------------------------------------------------------------
    def _resolve(self, uid: str, url: str) -> str:
        """Map (unique_id, image_url) to a real path; see module docstring."""
        d, base = os.path.split(uid)
        stripped = _QUESTION_SUFFIX.sub("", base)
        for rel in (os.path.join(uid, url), os.path.join(d, url),
                    os.path.join(d, stripped, url)):
            path = os.path.join(self.root, rel)
            if os.path.exists(path):
                return path
        raise FileNotFoundError(
            f"RoboBench: no layout matched uid={uid!r} url={url!r} "
            f"(tried root/uid/url, root/dir/url, root/dir/{stripped}/url)"
        )

    def _answer(self, sample: dict) -> str:
        """`gt_answer` -> the assistant turn text.

        For the 1895 MCQ items the target is normally "A. <option text>" rather
        than the bare letter: the letter alone teaches nothing about the
        options, and this corpus is training data, not a scored submission.
        """
        answer = str(sample["gt_answer"]).strip()
        options = sample["options"]
        if not options or answer.upper() not in _OPTION_LETTERS:
            return answer
        letter = answer.upper()
        idx = _OPTION_LETTERS.index(letter)
        if idx >= len(options):
            return answer
        if self.answer_format == "letter":
            return letter
        if self.answer_format == "option_text":
            return str(options[idx]).strip()
        return f"{letter}. {str(options[idx]).strip()}"

    def _question(self, sample: dict) -> str:
        question = str(sample["question"]).strip()
        options = sample["options"]
        if not self.append_options or not options:
            return question
        # 选项在 json 里是独立的 list, 必须拼进文本, 否则目标里的字母无所指。
        rendered = "\n".join(
            f"{_OPTION_LETTERS[i]}. {str(opt).strip()}"
            for i, opt in enumerate(options[: len(_OPTION_LETTERS)])
        )
        return f"{question}\n{rendered}"

    def _load(self, idx: int):
        sample = self.samples[idx]
        paths = [self._resolve(sample["uid"], u) for u in sample["urls"]]
        chosen = pick_frames(
            paths, frame_mode=self.frame_mode,
            grid_frames=self.grid_frames, rng=self._rng,
        )
        images = [Image.open(p).convert("RGB") for p in chosen]
        return images, self._question(sample), self._answer(sample)
