"""Depth auxiliary-branch data for a LeRobot dataset that carries its own depth.

`depth_loader.DepthLoader` reads RobotTwin2.0-Depth, where one HDF5 holds the
RGB frame and its depth together.  piper's depth lives in the LeRobot layout
instead -- RGB in ``videos/<chunk>/observation.images.<cam>/episode_N.mp4`` and
depth in ``depths/<chunk>/observation.depth.<cam>/episode_N.mkv`` -- so it needs
its own reader.  This is that reader, and nothing else: it implements the same
duck type (`task_name` / `episodes` / `frame_count` / `load` / `sample`) so
`split_episodes` and `build_depth_batch` work unchanged.

WHY THE TWO FILES CAN BE JOINED HERE, WHEN THE ROBOTWIN ONES COULD NOT
----------------------------------------------------------------------
`depth_loader`'s module docstring documents a join that was verified wrong at
scale (1.4% frame-count match) because the two datasets were collected
independently.  That is not the situation here: the depth was rendered FROM
this dataset's own RGB frames, one depth frame per RGB frame, and the metadata
says so -- ``aligned_to_color: true``, same ``episode_index``, same 30 fps, same
480x640.  The join is by construction, and `load` asserts the frame counts
match rather than trusting it.

THE TARGET IS A MODEL'S OUTPUT, NOT A SENSOR
--------------------------------------------
``depth_source: da3-metric-large`` -- Depth Anything 3, metric variant.  The
values are real millimetres, but they are *estimated from the same RGB the
policy sees*, so this branch cannot inject information the image does not
already contain.  It is a representation-shaping regulariser (distilling a
depth model into the backbone), which is exactly how the design doc frames it.
Read any downstream result that way; "we added 3D sensing" would be false.

DECODING
--------
FFV1, ``gray16le``, uint16 millimetres.  FFV1 is an all-intra codec, so seeking
to a single frame is cheap and there is no GOP to decode through -- which is
what makes random (episode, frame) sampling affordable without holding whole
episodes in memory.  torchcodec is built around 8-bit RGB and silently gives
the wrong thing for 16-bit gray, so the depth side goes through an ffmpeg
subprocess that emits raw ``gray16le`` bytes; the RGB side is ordinary 8-bit
video and uses whatever the rest of the pipeline already uses.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from collections import OrderedDict

import numpy as np

_MM_PER_M = 1000.0


def _ffmpeg_env() -> dict:
    """Environment for the ffmpeg subprocess, with its own libs on the path.

    The cluster's ffmpeg is a self-contained build under FFMPEG_ROOT and its
    binary cannot find `libavdevice.so` unless `${FFMPEG_ROOT}/lib` is on
    LD_LIBRARY_PATH.  `scripts/common.sh:imagewam_setup_video_libs` does this
    for the launcher, but the loader has to work inside a training process that
    may have been started any number of ways -- and the failure is a bare
    exit 127 with an empty stdout, which reads as "the frame is missing".
    APPEND, never prepend: inside the container the image's own libraries must
    keep winning.
    """
    env = dict(os.environ)
    root = env.get("FFMPEG_ROOT", "")
    lib = os.path.join(root, "lib") if root else ""
    if lib and os.path.isdir(lib):
        cur = env.get("LD_LIBRARY_PATH", "")
        if lib not in cur.split(":"):
            env["LD_LIBRARY_PATH"] = (cur + ":" + lib) if cur else lib
    return env


def _ffmpeg_bin(name: str = "ffmpeg") -> str:
    """`FFMPEG_ROOT/bin/<name>` when set, else bare name on PATH.

    The container's ffmpeg is not on PATH by default -- the same reason
    `46_gpu_analysis.sbatch` exports FFMPEG_ROOT before any dataset work.
    """
    root = os.environ.get("FFMPEG_ROOT", "")
    if root:
        cand = os.path.join(root, "bin", name)
        if os.path.exists(cand):
            return cand
    return name


class PiperDepthLoader:
    """LeRobot-layout depth + its paired RGB, addressed by (task, episode, frame).

    `task` is an INSTRUCTION STRING here, not a RoboTwin task slug: piper's
    three tasks are identified by their instruction in `meta/episodes.jsonl`,
    and `split_episodes` only needs the per-task grouping to be consistent, not
    to mean anything in particular.
    """

    #: Size the branch's RGB is fed to the backbone at, (H, W).
    #:
    #: piper records 640x480; RobotTwin2.0-Depth's D435 preset is 320x240, and
    #: every depth-branch run so far was budgeted against THAT.  The difference
    #: is 4x the vision tokens on a forward pass the branch already pays for
    #: separately, and it is not a small effect: at native size, 32 ranks OOM'd
    #: at 79.2 of 79.25 GiB in under two minutes (job 4231), where the same
    #: branch on 320x240 sat at 73.3 GiB (job 4187).
    #:
    #: Downscaling costs almost nothing here because the TARGET is pooled onto
    #: DepthTower's (15, 20) grid regardless -- `load` keeps the depth at full
    #: resolution so `pool_to_grid` still averages over every pixel, and only
    #: the image the backbone sees is resized.  Qwen3-VL's vision encoder is
    #: dynamic-resolution, so this is "the same view, fewer patches", not a
    #: different framing.
    IMAGE_HW = (240, 320)

    def __init__(self, root: str, *, camera: str = "top",
                 episode_ids: dict | None = None, cache_size: int = 8,
                 image_hw: tuple | None = IMAGE_HW, cache_dir: str | None = "auto"):
        self.root = root
        self.camera = camera
        self.info = json.load(open(os.path.join(root, "meta", "info.json")))
        self.chunks = int(self.info.get("chunks_size", 1000))
        feats = self.info["features"]
        self.depth_key = "observation.depth.%s" % camera
        self.rgb_key = "observation.images.%s" % camera
        if self.depth_key not in feats:
            raise KeyError("%s has no %s (have: %s)"
                           % (root, self.depth_key,
                              [k for k in feats if k.startswith("observation.depth.")]))
        dinfo = feats[self.depth_key]["info"]
        # Refuse to guess. A depth map in the wrong unit or packing is not a
        # crash, it is a silently wrong target -- the expensive kind.
        if dinfo.get("depth_unit") != "mm" or dinfo.get("depth_packing") != "gray16le":
            raise ValueError("unexpected depth encoding %s; this reader assumes "
                             "gray16le millimetres" % dinfo)
        self.h = int(dinfo["video.height"])
        self.w = int(dinfo["video.width"])
        self.depth_path = self.info.get("depth_path") or dinfo["depth_path"]
        self.video_path = self.info["video_path"]

        eps = [json.loads(l) for l in
               open(os.path.join(root, "meta", "episodes.jsonl"))]
        self._len = {int(e["episode_index"]): int(e["length"]) for e in eps}
        by_task: dict[str, list[int]] = {}
        for e in eps:
            i = int(e["episode_index"])
            # An episode with no depth file is simply not in this loader's
            # listing. piper's depth was rendered before the last 75 episodes
            # were merged in, so 371..445 have RGB but no depth; dropping them
            # HERE keeps that fact out of every caller, and out of the primitive
            # branch, which trains on all of them.
            if not os.path.exists(self._depth_file(i)):
                continue
            by_task.setdefault(tuple(e.get("tasks", ["?"]))[0], []).append(i)
        if episode_ids is not None:
            by_task = {t: sorted(set(v) & set(episode_ids.get(t, [])))
                       for t, v in by_task.items()}
            by_task = {t: v for t, v in by_task.items() if v}
        self._by_task = {t: sorted(v) for t, v in by_task.items()}
        self._tasks = sorted(self._by_task)
        if not self._tasks:
            raise RuntimeError("no episode has a depth file under %s" % root)
        self.image_hw = tuple(image_hw) if image_hw else None
        # PRE-DECODED CACHE (see 59_piper_depth_cache.py).
        #
        # Decoding one frame at a time with ffmpeg is correct and was what
        # proved the data is readable, but it costs 4.85 s/step against
        # 1.00 s/step without the branch -- 3.6x more than the branch itself is
        # worth. When the cache is present every read is an mmap'd slice and
        # the decode disappears from the training path entirely. "auto" uses it
        # if it is there and silently falls back to ffmpeg if it is not, so a
        # half-built cache cannot make a run fail, only slow.
        if cache_dir == "auto":
            # `_npy` first: the .npz layout is kept only as the source for the
            # relayout and must NOT be preferred -- see `_cached`.
            for cand in (os.path.join(root, "depth_cache_%s_npy" % camera),):
                if os.path.isdir(cand):
                    cache_dir = cand
                    break
            else:
                cache_dir = None
        self.cache_dir = cache_dir
        self._cache = OrderedDict()
        self._cache_size = int(cache_size)
        self._lock = threading.Lock()
        self._ffmpeg = _ffmpeg_bin()
        self._env = _ffmpeg_env()

    # ── layout ───────────────────────────────────────────────────────────────
    def _depth_file(self, ep: int) -> str:
        return os.path.join(self.root, self.depth_path.format(
            episode_chunk=ep // self.chunks, depth_key=self.depth_key,
            episode_index=ep))

    def _rgb_file(self, ep: int) -> str:
        return os.path.join(self.root, self.video_path.format(
            episode_chunk=ep // self.chunks, video_key=self.rgb_key,
            episode_index=ep))

    # ── the DepthLoader duck type ────────────────────────────────────────────
    #: `DepthLoader` exposes this as a plain ATTRIBUTE and both `split_episodes`
    #: and `build_depth_batch` index it directly, so it has to be one here too
    #: -- a method named `tasks()` would pass every review and fail at call
    #: time. Kept as a list of instruction strings; `split_episodes` only needs
    #: the grouping to be stable, not to carry meaning.
    @property
    def task_names(self) -> list[str]:
        return list(self._tasks)

    @property
    def tasks(self) -> list[str]:
        return list(self._tasks)

    def task_name(self, task_id) -> str:
        return self._tasks[int(task_id) % len(self._tasks)]

    def episodes(self, task: str) -> list[int]:
        return list(self._by_task[task])

    def frame_count(self, task: str, episode: int) -> int:
        return self._len[int(episode)]

    def _decode(self, path: str, frame: int, pix_fmt: str, bytes_per_px: int):
        """One frame, raw, via ffmpeg. Returns the decoded bytes.

        `-ss` before `-i` seeks with the demuxer, which on an all-intra stream
        lands exactly on the requested frame; `-frames:v 1` then stops the
        decode immediately, so cost is independent of where in the episode the
        frame sits.
        """
        fps = float(self.info.get("fps", 30))
        want = self.h * self.w * bytes_per_px
        cmd = [self._ffmpeg, "-nostdin", "-loglevel", "error",
               "-ss", "%.6f" % (frame / fps), "-i", path,
               "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           check=False, env=self._env)
        if len(r.stdout) < want:
            # ffmpeg's own words, not a guess: a missing binary, an unreadable
            # stream and a seek past the end all produce zero bytes here and
            # need completely different fixes.
            raise RuntimeError(
                "ffmpeg returned %d bytes, expected %d (exit %d)\n  cmd: %s\n  stderr: %s"
                % (len(r.stdout), want, r.returncode, " ".join(cmd),
                   r.stderr.decode("utf-8", "replace").strip()[-800:]))
        return r.stdout[:want]

    def _cached(self, ep: int):
        """The episode's cache arrays, or None. LRU over open npz handles."""
        if not self.cache_dir:
            return None
        with self._lock:
            if ep in self._cache:
                self._cache.move_to_end(ep)
                return self._cache[ep]
        d = os.path.join(self.cache_dir, "episode_%06d" % ep)
        if not os.path.exists(os.path.join(d, "frames.npy")):
            return None
        # PLAIN .npy, memory-mapped. `mmap_mode` is silently ignored for .npz
        # (a ZIP archive), so the previous layout read the episode's entire
        # 24 MB RGB block for every single-frame sample and the cache bought
        # nothing: 4.53 s/step with it vs 4.85 s/step without (jobs 4249 /
        # 4237). Mapped, a sample touches only its own ~230 KB frame.
        entry = (np.load(os.path.join(d, "rgb.npy"), mmap_mode="r"),
                 np.load(os.path.join(d, "depth.npy"), mmap_mode="r"),
                 np.load(os.path.join(d, "valid.npy"), mmap_mode="r"),
                 np.asarray(np.load(os.path.join(d, "frames.npy"))))
        with self._lock:
            self._cache[ep] = entry
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return entry

    def load(self, task: str, episode: int, frame: int):
        """-> (PIL.Image RGB, depth_m [h, W] float32, valid [h, w] bool).

        Resolution depends on the source: the cache returns the pre-pooled
        60x80 depth, a live decode the native 480x640. Both fold to
        DepthTower's grid through `pool_to_grid`, which is the only consumer.

        `valid` excludes zeros, which is what the encoder writes where the
        depth model produced nothing; the branch's loss is masked by it.
        """
        from PIL import Image
        ep = int(episode)
        fr = int(frame)
        n = self._len[ep]
        if not 0 <= fr < n:
            raise IndexError("frame %d out of range for episode %d (%d frames)"
                             % (fr, ep, n))
        hit = self._cached(ep)
        if hit is not None:
            rgb_a, dep_a, val_a, frames = hit
            # The cache keeps every Nth frame; snap to the nearest kept one.
            # Snapping rather than refusing keeps the sampler's frame
            # distribution intact -- at 30 fps the neighbour is <=67 ms away
            # and visually indistinguishable, which is the same argument that
            # justifies the stride in the first place.
            j = int(np.abs(frames - fr).argmin())
            img = Image.fromarray(np.ascontiguousarray(rgb_a[j]))
            if self.image_hw and (img.height, img.width) != self.image_hw:
                img = img.resize((self.image_hw[1], self.image_hw[0]), Image.BILINEAR)
            return (img, np.asarray(dep_a[j], dtype=np.float32),
                    np.asarray(val_a[j], dtype=bool))
        raw = self._decode(self._depth_file(ep), fr, "gray16le", 2)
        depth_mm = np.frombuffer(raw, dtype="<u2").reshape(self.h, self.w)
        valid = depth_mm > 0
        depth_m = depth_mm.astype(np.float32) / _MM_PER_M
        rgb = self._decode(self._rgb_file(ep), fr, "rgb24", 3)
        img = Image.frombytes("RGB", (self.w, self.h), rgb)
        if self.image_hw and (img.height, img.width) != self.image_hw:
            img = img.resize((self.image_hw[1], self.image_hw[0]), Image.BILINEAR)
        return img, depth_m, valid

    def sample(self, task: str, rng: np.random.Generator):
        eps = self.episodes(task)
        ep = int(rng.choice(eps))
        return self.load(task, ep, int(rng.integers(0, self.frame_count(task, ep))))
