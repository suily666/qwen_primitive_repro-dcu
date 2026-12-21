"""Depth auxiliary branch data: RGB + depth, both from RobotTwin2.0-Depth.

v2 DESIGN (2026-09-14) -- READ THIS BEFORE TOUCHING THE JOIN LOGIC
--------------------------------------------------------------------
The first version of this module read ONLY depth from RobotTwin2.0-Depth and
tried to JOIN it onto the robotwin2.0 LeRobot dataset's own frames by
``(episode_index, frame_index)``, via ``local_episode_index = episode_index %
episodes_per_task``. That join was VERIFIED WRONG AT SCALE: robotwin2.0 is a
third-party preprocessed release (the Fast-WAM paper's own LeRobot v2.1
export, downloaded from HuggingFace -- see its ``README.md``; ``meta/
episodes.jsonl`` has no seed/source-episode field), not something this
project built from RoboTwin raw data. There is no reason for its per-task
episode numbering to correspond to RobotTwin2.0-Depth's independently
collected ``episode{N}.hdf5`` files beyond episode 0 (both processes
plausibly start their retry-until-success collection at seed 0, so episode 0
coincides by construction; every episode after that depends on which seeds
each collection run happened to fail on). Measured: among 2500 episodes
where the join predicted depth should exist, the frame-count match rate was
1.4%, with differences up to -186 frames for `local<=7`.

THE FIX: DON'T JOIN TWO DATASETS AT ALL. RobotTwin2.0-Depth already carries
BOTH the RGB frame (``observation/<cam>/rgb``, JPEG bytes) and its depth
(``observation/<cam>/depth``) for the SAME frame in the SAME file --
trivially aligned by construction, zero risk of cross-dataset drift. The
depth branch now takes its image from HERE too, not from the robotwin2.0
LeRobot dataset the primitive slot/verb/anchor labels come from. This makes
the depth branch a fully self-contained auxiliary task: sample a RANDOM
(episode, frame) from RobotTwin2.0-Depth for the RoboTwin task currently
being trained, run its own image through its own `Qwen3VLPrimitivePolicy.
encode()` call (see `build_depth_batch` and `PrimitiveTrainStep.forward`),
and supervise `DepthTower` on that -- decoupled from whatever frame the
primitive batch happens to be using at the same step. The cost is a second
backbone forward pass per step when the depth branch is on; see
`PrimitiveTrainStep.__init__`'s docstring.

RESOLUTION (kept from v1, still applies)
-----------------------------------------
RobotTwin2.0-Depth's cameras are the base ``D435`` preset (320x240), while the
RGB training pipeline's head camera is ``Large_D435`` (640x480, see
``scripts/action_space/05_camera_projection.py``). Both share the identical
37-degree vertical FOV (confirmed against
``third_party/RoboTwin/task_config/_camera_config.yml`` and a live HDF5's own
``intrinsic_cv``) -- irrelevant to correctness now (the depth branch's image
and depth always come from the same file), but it means Qwen3-VL's own
dynamic-resolution vision encoder sees "the same view, fewer pixels" rather
than a different framing, which is why no reprojection is needed for the
image either.
"""

from __future__ import annotations

import io
import os
import threading
import warnings
from collections import OrderedDict
from typing import Mapping, Sequence

import numpy as np
import torch


def robotwin_task_names(robotwin_root: str) -> list[str]:
    """The 50 RoboTwin task names, alphabetical by ``envs/*.py`` filename.

    This is the SAME ordering ``PrimitiveLabelStore``'s ``episodes_per_task``
    convention already assumes for the primitive labels' own task blocks
    (that part is unrelated to and unaffected by the join fix above --
    ``--task N`` still needs to resolve to the same RoboTwin task name here
    as it does there). Reconstructed by globbing rather than hardcoded so a
    RoboTwin checkout with a different task set does not silently go stale.
    """
    envs_dir = os.path.join(robotwin_root, "envs")
    names = sorted(
        os.path.splitext(f)[0] for f in os.listdir(envs_dir)
        if f.endswith(".py") and not f.startswith("_"))
    if not names:
        raise FileNotFoundError(f"no task envs found under {envs_dir!r}")
    return names


class DepthLoader:
    """Samples (RGB image, depth, valid-mask) triples straight from one
    RoboTwin task's RobotTwin2.0-Depth episodes -- no join, no external
    dataset involved.

    Backed by a small LRU of open h5py File handles: episodes get read many
    times per epoch (once per sample), and re-opening the HDF5 file on every
    call would dominate the wall clock. Each DataLoader-adjacent caller
    should construct its own ``DepthLoader`` (it is cheap -- see
    ``robotwin_task_names``), so there is no cross-process sharing to worry
    about.

    ``episode_ids`` overrides the on-disk listing per task (``{task: [ids]}``).
    Pass it to give a loader the TRAINING half of a held-out split, and a
    SECOND loader the validation half -- see ``split_episodes``. Without it
    every episode on disk is fair game, which is what the branch did before
    ``split_episodes`` existed: the depth "validation" number was then a fresh
    random draw from the same pool the branch trained on, so it measured fit,
    not generalisation (see ``12_train_primitive_ddp.run_validation``).
    """

    #: RobotTwin2.0-Depth's own documented encoding (see its README):
    #: uint16 millimetres, 0 = background/invalid.
    _MM_PER_M = 1000.0

    def __init__(self, root: str, robotwin_root: str, *,
                 split: str = "aloha-agilex_clean_50", camera: str = "head_camera",
                 cache_size: int = 8, episode_ids: "Mapping[str, Sequence[int]] | None" = None):
        import h5py  # local import: only the depth path needs it
        from PIL import Image
        self._h5py = h5py
        self._Image = Image
        self.root = str(root)
        self.split = str(split)
        self.camera = str(camera)
        self.task_names = robotwin_task_names(robotwin_root)
        self._lock = threading.Lock()
        self._cache: "OrderedDict[tuple[str, int], object]" = OrderedDict()
        self._cache_size = int(cache_size)
        self._episodes_cache: dict[str, list[int]] = {}
        self._episode_ids = ({str(k): sorted(int(e) for e in v) for k, v in episode_ids.items()}
                             if episode_ids else {})

    def task_name(self, task_id: int) -> str:
        return self.task_names[int(task_id)]

    def episodes(self, task: str) -> list[int]:
        """Episode ids actually present on disk for `task` (not assumed contiguous)."""
        cached = self._episodes_cache.get(task)
        if cached is not None:
            return cached
        override = self._episode_ids.get(task)
        if override is not None:
            if not override:
                raise FileNotFoundError(
                    f"episode_ids for {task!r} is empty; a split must leave every "
                    f"sampled task at least one episode (see split_episodes)")
            self._episodes_cache[task] = list(override)
            return self._episodes_cache[task]
        data_dir = os.path.join(self.root, task, self.split, "data")
        ids = []
        for fn in os.listdir(data_dir):
            if fn.startswith("episode") and fn.endswith(".hdf5"):
                try:
                    ids.append(int(fn[len("episode"):-len(".hdf5")]))
                except ValueError:
                    continue
        if not ids:
            raise FileNotFoundError(f"no episode*.hdf5 under {data_dir!r}")
        ids.sort()
        self._episodes_cache[task] = ids
        return ids

    def _episode_path(self, task: str, episode: int) -> str:
        return os.path.join(self.root, task, self.split, "data", f"episode{episode}.hdf5")

    def _file(self, task: str, episode: int):
        key = (task, episode)
        with self._lock:
            f = self._cache.pop(key, None)
            if f is not None:
                self._cache[key] = f
                return f
        f = self._h5py.File(self._episode_path(task, episode), "r")
        with self._lock:
            self._cache[key] = f
            while len(self._cache) > self._cache_size:
                _, old = self._cache.popitem(last=False)
                old.close()
        return f

    def frame_count(self, task: str, episode: int) -> int:
        f = self._file(task, episode)
        return int(f[f"observation/{self.camera}/depth"].shape[0])

    def load(self, task: str, episode: int, frame: int):
        """-> (PIL.Image RGB, depth_m [H, W] float32, valid [H, W] bool), raw
        native resolution (320x240 for RobotTwin2.0-Depth's D435 cameras).
        Pooling depth onto ``DepthTower``'s ``grid_hw`` happens in
        ``pool_to_grid``, kept separate so this stays a pure, cacheable read.
        """
        f = self._file(task, episode)
        raw_depth = f[f"observation/{self.camera}/depth"][int(frame)]
        valid = raw_depth > 0
        depth_m = raw_depth.astype(np.float32) / self._MM_PER_M
        jpeg_bytes = f[f"observation/{self.camera}/rgb"][int(frame)]
        img = self._Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        return img, depth_m, valid

    def sample(self, task: str, rng: np.random.Generator):
        """One random (episode, frame) for `task` -> `load(...)`'s return."""
        eps = self.episodes(task)
        ep = int(rng.choice(eps))
        n = self.frame_count(task, ep)
        fr = int(rng.integers(0, n))
        return self.load(task, ep, fr)


def split_episodes(loader: DepthLoader, *, holdout_frac: float, seed: int = 42,
                   min_val: int = 1) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Per-task (train_ids, val_ids) episode split over `loader`'s own listing.

    Feed the return through ``DepthLoader(..., episode_ids=...)`` to get two
    loaders that cannot see each other's episodes -- which is the only way a
    depth metric means anything. Before this, `run_validation` sampled its
    depth batch from the same pool training drew from (documented as
    intentional when the branch was thought of as an unsupervised regulariser);
    the number it produced was a fit measure wearing a validation label.

    The split is PER TASK rather than a global shuffle of episode ids, because
    episode ids are only unique within a task (every task has its own
    ``episode0.hdf5``): a global split would take "episode 7" from every task
    at once. The rng is seeded per task so that the holdout for one task does
    not shift when another task's episode count changes.

    ``min_val`` keeps every task at >= 1 held-out episode: at 50 episodes per
    task the 1% the primitive labels use truncates to zero, which would leave
    the depth metric with nothing to score. A task with no episodes on disk is
    left out of both dicts (its loader keeps the old whole-listing behaviour,
    so a genuinely missing task still fails loudly at sample time).
    """
    train: dict[str, list[int]] = {}
    val: dict[str, list[int]] = {}
    for ti, task in enumerate(loader.task_names):
        try:
            ids = sorted(loader.episodes(task))
        except FileNotFoundError:
            continue
        if len(ids) < 2:
            continue
        shuffled = list(ids)
        np.random.default_rng(int(seed) + ti).shuffle(shuffled)
        n_val = max(int(min_val), int(round(len(ids) * float(holdout_frac))))
        n_val = min(n_val, len(ids) - 1)
        val[task] = sorted(shuffled[:n_val])
        train[task] = sorted(shuffled[n_val:])
    return train, val



def pool_to_grid(depth_m: np.ndarray, valid: np.ndarray,
                  grid_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Average-pool depth (and AND the validity) onto ``grid_hw``.

    A patch counts as valid only if EVERY pixel pooled into it was valid --
    see ``depth_flow_loss``'s docstring for why a mixed patch must not
    silently read as valid. ``grid_hw`` need not evenly divide the source
    resolution; pool boundaries are computed per cell rather than assumed to
    tile evenly, so an arbitrary (rows, cols) config works without the caller
    having to pick a divisor of 320x240.
    """
    H, W = depth_m.shape
    Hp, Wp = int(grid_hw[0]), int(grid_hw[1])
    row_edges = np.linspace(0, H, Hp + 1).round().astype(int)
    col_edges = np.linspace(0, W, Wp + 1).round().astype(int)
    out = np.zeros((Hp, Wp), dtype=np.float32)
    out_valid = np.zeros((Hp, Wp), dtype=bool)
    for i in range(Hp):
        r0, r1 = row_edges[i], max(row_edges[i] + 1, row_edges[i + 1])
        for j in range(Wp):
            c0, c1 = col_edges[j], max(col_edges[j] + 1, col_edges[j + 1])
            cell_valid = valid[r0:r1, c0:c1]
            ok = cell_valid.size > 0 and bool(cell_valid.all())
            out_valid[i, j] = ok
            if ok:
                out[i, j] = float(depth_m[r0:r1, c0:c1].mean())
    return out, out_valid


def build_depth_batch(task_id, loader: DepthLoader, prompt_builder,
                       grid_hw: tuple[int, int], batch_size: int, device,
                       rng: np.random.Generator):
    """Sample `batch_size` independent (image, depth) pairs and turn them into
    what `PrimitiveTrainStep.forward` needs.

    `task_id`: a fixed RoboTwin task index (for a training script restricted
    to one task, e.g. `12_train_primitive_ddp.py --task 23`), or ``None`` to
    draw a FRESH random task per sample (for a script whose primitive batch
    itself spans every task, e.g. `08_train_primitive.py`'s ablation harness
    -- the depth branch should then range over tasks the same way).

    Each sample is its OWN random (task if unfixed, episode, frame) -- there
    is no notion of "this step's primitive batch" here, by design (see module
    docstring): the depth branch is a fully independent auxiliary task, not a
    per-sample label on the primitive batch's own frames.

    The prompt built for each image carries NO verb/proprio/history
    conditioning (`PromptBuilder.build`'s reserved slots are left at their
    filler embedding) -- `DepthTower`'s query positions don't read them, and
    a per-sample varying task instruction would buy nothing here since depth
    is a purely visual regularizer, not a semantics-conditioned prediction.
    The RoboTwin task's slug (underscores -> spaces) is passed as `task` for
    a topically-consistent instruction string, not because its exact wording
    matters.

    Returns a dict with `depth_lm_kwargs`/`depth_attention_mask`/
    `depth_verb_positions` (for `Qwen3VLPrimitivePolicy.encode`) plus
    `depth`/`depth_valid` targets, all on `device`.
    """
    fixed_task = None if task_id is None else loader.task_name(task_id)
    imgs, tasks, depths, valids = [], [], [], []
    for _ in range(int(batch_size)):
        task = fixed_task or loader.task_names[int(rng.integers(0, len(loader.task_names)))]
        img, d, v = loader.sample(task, rng)
        imgs.append(img)
        tasks.append(task.replace("_", " "))
        dp, vp = pool_to_grid(d, v, grid_hw)
        depths.append(dp)
        valids.append(vp)
    layout = prompt_builder.build_batch([[im] for im in imgs], tasks, device=device)
    return {
        "depth_lm_kwargs": layout.lm_kwargs(),
        "depth_attention_mask": layout.attention_mask,
        "depth_verb_positions": layout.verb_positions,
        "depth": torch.from_numpy(np.stack(depths)).to(device),
        "depth_valid": torch.from_numpy(np.stack(valids)).to(device),
    }
