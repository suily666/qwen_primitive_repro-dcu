"""PhysBench physical-world-understanding corpus for mixed VLM + action training.

Layout after `unzip image.zip -d image` / `unzip video.zip -d video` (both zips
are flat, so the media dirs are single-level)::

    <root>/test.json                 10002 items (9802 "test" + 200 "val")
    <root>/image/<name>.jpg|.png     10390 files
    <root>/video/<name>.mp4           3286 files

Each item::

    {"file_name": ["a.mp4"] | ["a.png"] | ["a.jpg","b.jpg",...],
     "question": "<video>\\n...\\nA. <image>\\nB. <image>...",
     "description": <see below>,
     "mode": "image&video" | "image-only" | "general",
     "idx": int, "split": "test" | "val", ...}

There is no `answer` field, and `description` is overloaded.  Of the 10002 items
only 4983 carry something that can honestly be trained on::

    list[str], all strings (3628)  [physics explanation, scene description]
                                   -> DESCRIBE
    str, not in the question (1355)  the answer itself ("left", "right",
                                   "straight")                      -> QA
    str, echoed by the question (894)  the task name the question already
                                   contains ("mix the tongs"); the real answer
                                   is a point we do not have           -> skip
    list with a dict (786)         [property name, {A: [x, y], ...}] pointing
                                   items -- no target                  -> skip
    dict (286)                     A/B/C/D pixel coords                -> skip

Those last two groups (1072 items, all `image-only`) look like free grounding
supervision and are NOT -- checked 2026-09-14, do not re-litigate:

* `test.json` carries NO `answer` key on ANY of the 10002 items (the key set is
  exactly scene/object/source/file_name/description/question/mode/idx/split).
  The README's schema block shows `answer` and `task_type`, but the published
  test file strips them: PhysBench withholds test answers and scores through
  EvalAI.  Only 14 of the 1072 are even in the `val` split (8 + 6).
* So in both groups the four coordinates are the OPTIONS, not the answer.  The
  286 `source: web` items ask "which point is nearest to the camera" -- without
  the withheld letter that is not a depth ordering, it is four unlabelled
  pixels.
* The 786 `source: simulation` items also carry `object`, a list of four names,
  which looks like a point -> name mapping.  It is not: rendering the points on
  the image and reading the labels off (`out/physbench_probe/probe_1.png`,
  file `1nFPQJy2l62z.png`) shows B tagged `football_helmet_0` sitting on a latch
  and C tagged `latch_0` sitting on an obvious football helmet.  `object` is an
  unordered set of what is in the scene, exactly as the README says ("the
  primary object in the scene"), so matching names to points requires solving
  the grounding problem it would supervise.

A point-supervision corpus should come from PixMo-Points (2.3M labelled points)
or be minted from our own simulators, where the 3D is exact.
    None (3053)                    nothing to score against            -> skip

so `task` selects what to train (`"mixed"` uses both, the default)::

    describe -> question is `describe_prompt`, target is the explanation.  The
                item's own MCQ stem must NOT be paired with it -- its options
                are not what the explanation answers, so that pairing would
                teach a false mapping.
    qa       -> question is the item's MCQ stem, target is the description text
                (option-prefixed when it matches an option).  `answers_json`
                ({idx: "A"} or {idx: {"answer": "A"}}) adds labels for the 5019
                items whose answers were withheld or are non-textual.

Figure numbering: for every one of the 10002 items the k-th `<image>`/`<video>`
placeholder in the stem corresponds to the k-th entry of `file_name` (verified),
so each placeholder becomes "picture k" and a legend explains the grid.  To keep
cell k == file k exact, a video file contributes exactly ONE frame whenever the
item has several files.

`frame_mode` governs the single-file video case: "grid" (default) decodes up to
`grid_frames` evenly spaced frames and montages them, so the temporal content the
question refers to survives; "middle"/"first"/"last"/"random" decode one frame
and are ~2x cheaper.  Image files are never subsampled -- for the 1892
image-option items they ARE options A-D, and dropping one would make the
question unanswerable.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import random
import re
from typing import Optional, Sequence

from PIL import Image

from .vlm_qa_base import VLMQADataset, sample_video_frames

logger = logging.getLogger(__name__)

_VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")
_PLACEHOLDER = re.compile(r"<(?:image|video)>")
_OPTION_LETTERS = "ABCDEFGH"

#: Fallback user turn for `task="describe"`.
DESCRIBE_PROMPT = (
    "Describe what is shown in the image and explain the underlying physical "
    "principle."
)

#: Explains the montage when a stem references more than one figure.
FIGURE_LEGEND = (
    "The image is a grid of {n} pictures, numbered left-to-right and "
    "top-to-bottom from picture 1 to picture {n}."
)

#: A `list` description must hold at least this many words to count as an
#: explanation.  The 786 `[property name, coords]` pointing items join down to a
#: single word ("brittleness") and must not be trained on as captions.
MIN_DESCRIBE_WORDS = 5

#: `task` -> which kinds of item it consumes.
TASK_KINDS = {
    "describe": ("describe",),
    "qa": ("qa",),
    "mixed": ("describe", "qa"),
}


class PhysBenchDataset(VLMQADataset):
    """`test.json` + the unpacked `image/` / `video/` dirs."""

    def __init__(
        self,
        root: str,
        json_name: str = "test.json",
        image_subdir: str = "image",
        video_subdir: str = "video",
        splits: Optional[Sequence[str]] = None,
        modes: Optional[Sequence[str]] = None,
        task: str = "mixed",
        answers_json: Optional[str] = None,
        describe_prompt: str = DESCRIBE_PROMPT,
        frame_mode: str = "grid",
        grid_frames: int = 9,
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
        assert task in TASK_KINDS, f"task must be one of {sorted(TASK_KINDS)}, got {task!r}"
        self.root = str(root)
        self.image_root = os.path.join(self.root, image_subdir)
        self.video_root = os.path.join(self.root, video_subdir)
        self.task = task
        self.describe_prompt = str(describe_prompt)
        self.frame_mode = str(frame_mode)
        self.grid_frames = int(grid_frames)
        self._rng = random.Random(seed)
        kinds = TASK_KINDS[task]

        with open(os.path.join(self.root, json_name), "r", encoding="utf-8") as f:
            items = json.load(f)
        if isinstance(items, dict):
            items = list(items.values())
        labels = self._load_labels(answers_json)

        wanted_splits = set(splits) if splits else None
        wanted_modes = set(modes) if modes else None
        self.samples: list[dict] = []
        skipped = {"no_target": 0, "kind_filtered": 0}
        for item in items:
            if wanted_splits and item.get("split") not in wanted_splits:
                continue
            if wanted_modes and item.get("mode") not in wanted_modes:
                continue
            files = [str(f) for f in (item.get("file_name") or [])]
            if not files:
                continue
            kind, target = self._target(item, labels)
            if kind is None:
                skipped["no_target"] += 1
                continue
            if kind not in kinds:
                skipped["kind_filtered"] += 1
                continue
            if kind == "qa":
                target = self._qa_answer(item, target)
                question = self._qa_question(item, len(files))
            else:
                question = self.describe_prompt
            self.samples.append({
                "files": files,
                "question": question,
                "target": target,
                "kind": kind,
                "mode": item.get("mode"),
                "split": item.get("split"),
                "idx": item.get("idx"),
            })
        if not self.samples:
            raise RuntimeError(
                f"PhysBench: no usable samples under {self.root} (task={task})"
            )
        for sub in (self.image_root, self.video_root):
            if not os.path.isdir(sub):
                logger.warning(
                    "PhysBenchDataset: %s is missing -- unpack the zips with "
                    "`unzip image.zip -d image && unzip video.zip -d video`.",
                    sub,
                )
        logger.info(
            "PhysBenchDataset: %d samples from %s (task=%s; skipped %d with no "
            "usable description, %d filtered by task; frame_mode=%s, by kind=%s)",
            len(self.samples), self.root, task, skipped["no_target"],
            skipped["kind_filtered"], self.frame_mode,
            {k: sum(1 for s in self.samples if s["kind"] == k) for k in kinds},
        )

    # ------------------------------------------------------------------
    # targets
    # ------------------------------------------------------------------
    @staticmethod
    def _load_labels(answers_json: Optional[str]) -> dict:
        if not answers_json:
            return {}
        with open(answers_json, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):  # 按下标对齐
            raw = {i: v for i, v in enumerate(raw)}
        out = {}
        for key, value in raw.items():
            if isinstance(value, dict):
                value = value.get("answer") or value.get("label") or ""
            if value:
                out[str(key)] = str(value).strip()
        return out

    @staticmethod
    def _target(item: dict, labels: dict) -> tuple[Optional[str], str]:
        """()-> ("qa"|"describe"|None, target text) for one item.

        Only 4983 of the 10002 items carry a usable target; the rest are counted
        as `no_target` rather than filled with something the model would be
        trained to answer from the question itself.  See the module docstring.
        """
        idx = str(item.get("idx"))
        if idx in labels:
            return "qa", labels[idx]
        value = item.get("description")
        if isinstance(value, (list, tuple)):
            # 786 image-only items are [property name, {A: [x, y], ...}] pointing
            # answers: the name is what the question already asks about and the
            # coords are candidate points, not a target.  Joining only the
            # strings would yield a bare "brittleness", so require a real
            # explanation (a handful of words) rather than a stray label.
            text = " ".join(
                str(v).strip() for v in value if isinstance(v, str) and str(v).strip()
            ).strip()
            if len(text.split()) < MIN_DESCRIBE_WORDS:
                return None, ""
            return "describe", text
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None, ""
            # 894 descriptions only echo the task named in the question ("mix the
            # tongs" for "To mix the tongs, which point is most suitable?"); the
            # real answer is a point we do not have, and training on an echo
            # teaches the model to copy the prompt.  The 1355 that survive are
            # genuine answers ("left" / "right" / "straight") and never appear in
            # their question.
            if text.lower() in str(item.get("question") or "").lower():
                return None, ""
            return "qa", text
        return None, ""  # None (3053) or the A/B/C/D point dict (286)

    def _qa_question(self, item: dict, n_files: int) -> str:
        """MCQ stem with the k-th placeholder labelled as figure k.

        `file_name` order == placeholder order for all 10002 items, so "picture
        k" is exactly the k-th montage cell.
        """
        counter = itertools.count(1)
        question = _PLACEHOLDER.sub(
            lambda _: "" if n_files == 1 else f"picture {next(counter)}",
            str(item.get("question") or ""),
        )
        question = "\n".join(ln.strip() for ln in question.splitlines() if ln.strip())
        if n_files == 1:
            return question
        return FIGURE_LEGEND.format(n=n_files) + "\n\n" + question

    def _qa_answer(self, item: dict, answer: str) -> str:
        """Keep the option text next to the letter; the letter alone teaches
        nothing about what it stands for (same reasoning as RoboBench)."""
        answer = answer.strip()
        options = self._options(item)
        if not options:
            return answer
        # 描述文本可能就是某个选项本身("left" / "straight"), 这时补上字母。
        for i, opt in enumerate(options):
            if opt.strip().lower() == answer.lower():
                return f"{_OPTION_LETTERS[i]}. {opt.strip()}"
        if answer.upper() in _OPTION_LETTERS:
            idx = _OPTION_LETTERS.index(answer.upper())
            if idx < len(options):
                return f"{answer.upper()}. {options[idx].strip()}"
        return answer

    @staticmethod
    def _options(item: dict) -> list[str]:
        """Options are inline in the stem as `A. ...` lines (no `options` field)."""
        found: dict[str, str] = {}
        for line in str(item.get("question") or "").splitlines():
            line = line.strip()
            if len(line) > 2 and line[0] in _OPTION_LETTERS and line[1] == ".":
                text = _PLACEHOLDER.sub("", line[2:]).strip(" .")
                if text:
                    found[line[0]] = text
        return [found[k] for k in sorted(found)]

    # ------------------------------------------------------------------
    # media
    # ------------------------------------------------------------------
    def _media_path(self, name: str) -> str:
        if name.lower().endswith(_VIDEO_EXT):
            return os.path.join(self.video_root, name)
        return os.path.join(self.image_root, name)

    def _records(self):
        return self.samples

    def _load(self, idx: int):
        sample = self.samples[idx]
        files = sample["files"]
        # 多文件条目里每个文件必须恰好对应一个画面格 (占位符 k <-> 文件 k),
        # 所以视频只解一帧; 单文件视频才展开成 K 帧的时序蒙太奇。
        n_video = 1 if (len(files) > 1 or self.frame_mode != "grid") else self.grid_frames
        frames: list[Image.Image] = []
        for name in files:
            path = self._media_path(name)
            if name.lower().endswith(_VIDEO_EXT):
                frames.extend(sample_video_frames(
                    path, n=n_video, mode=self.frame_mode, rng=self._rng,
                ))
            else:
                frames.append(Image.open(path).convert("RGB"))
        return frames, sample["question"], sample["target"]
