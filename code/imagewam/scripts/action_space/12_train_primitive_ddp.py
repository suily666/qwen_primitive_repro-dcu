#!/usr/bin/env python3
"""Multi-GPU training for the primitive action space. One node, N ranks, epochs.

    torchrun --nproc_per_node=8 scripts/action_space/12_train_primitive_ddp.py \
        --task 23 --epochs 10 --batch 4

WHAT IS DIFFERENT FROM 08 (the ablation harness)
------------------------------------------------
08 answers "which objective / which knob", on one GPU, in step counts.  This
trains: DDP, epochs over a real split, checkpoints that evaluation can load,
and resume.  The OBJECTIVE ITSELF is shared -- both import `PrimitiveTrainStep`
-- because that is the part that must not drift between the two.

DTYPE
-----
Parameters fp32, forward under autocast(bf16).  Casting the policy to bf16 --
what the smoke script did -- silently discards updates: at lr 1e-4 a Linear
weight of rms 0.031 has bf16 resolution ~1.2e-4 against an AdamW step of ~1e-4,
so 31.7% of updates round away (measured), and the Gaussian log-sigma near -1.0
never moved at all.

TASK
----
RoboTwin 2.0 is grouped by task with period 550: 27,500 episodes = 50 tasks, so
`--task 23` is episodes 12650..13199.  Verified against the instructions, which
change at exactly those boundaries.

DISTRIBUTED BACKEND
--------------------
Runs on `accelerate` rather than raw `torch.distributed`/DDP, so the SAME
script works unchanged under plain multi-GPU (`accelerate launch --multi_gpu`,
or even bare `torchrun` -- accelerate reads the same RANK/WORLD_SIZE/LOCAL_RANK
env vars) and under DeepSpeed ZeRO (`accelerate launch --config_file
scripts/accelerate_configs/accelerate_zero1_ds.yaml`).  Which one runs is a
LAUNCH-TIME choice, not a flag on this script -- see
`scripts/action_space/train_primitive_ddp.sh`, which defaults to ZeRO-1
(added because the depth auxiliary branch's extra ~165M params double the
AdamW optimiser state DDP used to replicate on every rank; ZeRO-1 shards it
instead).

Smoke-tested 2026-09-14 on the cluster (jobs 4096/4097/4098, 40 steps each,
see scripts/action_space/slurm_test_primitive_zero.sh): plain multi-GPU
(--multi_gpu), single-node ZeRO-1, and 2-node ZeRO-1 all completed without
crashing, produced finite non-NaN losses, and their final checkpoints all
round-tripped through `build_policy(...).load_state_dict(sd, strict=False)`
with 0 missing / 0 unexpected keys (892/892 tensors, including the 102
depth_tower.* ones) -- confirming the collective `accelerator.get_state_dict`
+ `policy.`-prefix-stripping save path is correct under both single- and
multi-node DeepSpeed ZeRO. Absolute loss values differed across the three
runs; that is expected (each launch random-inits the untrained heads and
shuffles data independently -- not controlled for a bitwise seed match) and
is not evidence of a problem by itself. NOT exercised by this smoke test:
`sampler.set_epoch` behaviour past epoch 0 (all runs stayed inside epoch 0),
and resume-from-checkpoint under DeepSpeed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

if os.environ.get("IW_THP_DISABLE", "1") != "0":
    # Transparent huge pages OFF for this process and everything it forks (dataloader
    # workers), before any large allocation. The nodes run THP=always (kernel 5.10): every
    # partially freed 2 MB page waits on the deferred-split queue, still charged but mapped by
    # no process -- qwen_flux3 5712 grew ~8 GB/1000 steps per node that way, released only
    # under memory pressure. memexp 2026-10-23 (5753 vs 5754, 1 node, 200 steps): +4.5 GB with
    # THP vs flat 0.1 GB without, same s/step. IW_THP_DISABLE=0 keeps the system default.
    import ctypes
    if ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0) != 0:   # PR_SET_THP_DISABLE
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_THP_DISABLE) failed")
    if os.environ.get("LOCAL_RANK", "0") == "0":
        print("[mem] transparent huge pages disabled for this process (IW_THP_DISABLE=0 keeps them)",
              flush=True)

import numpy as np
import torch
from accelerate import Accelerator

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from imagewam.datasets.lerobot.depth_loader import (  # noqa: E402
    DepthLoader, build_depth_batch, split_episodes,
)
from imagewam.datasets.lerobot.action_chunk import RawActionSource  # noqa: E402
from imagewam.datasets.lerobot.primitive_action import (  # noqa: E402
    VERB_ID, VERB_ID_SPACE, VERBS, PrimitiveLabelStore, PrimitiveSpec,
)
from imagewam.datasets.lerobot.primitive_prompt import (  # noqa: E402
    PromptBuilder, build_verb_stream,
)
from imagewam.models.backbones.primitive_heads import PrimitiveLossWeights  # noqa: E402
from imagewam.models.backbones.primitive_train_step import PrimitiveTrainStep  # noqa: E402
from imagewam.models.backbones.qwen3vl_primitive import (  # noqa: E402
    DEFAULT_DEPTH_LAYER_MAP, DEFAULT_LAYER_MAP, DepthTowerConfig, DistillConfig,
    TowerConfig,
    build_policy,
)
from imagewam.utils.run_config import dump_run_config  # noqa: E402

CKPT = "/cluster/scratch/users/xuzhihua/models/Qwen3-VL-2B-Instruct"
DATASET = "/cluster/scratch/users/xuzhihua/datasets/robotwin2.0"
ROBOTWIN_ROOT = os.path.join(REPO_ROOT, "third_party", "RoboTwin")
TASK_PERIOD = 550
BOP = len(VERBS)


def is_main():
    return int(os.environ.get("RANK", 0)) == 0


def log(*a):
    if is_main():
        print(*a, flush=True)


#: Set by main() when the distillation branch is on. A module global rather
#: than a parameter because `to_device` is called from three places and the
#: flag is a property of the RUN, not of a call site.
WANT_HEAD_RGB = False
#: Same, for the sf recipe's multi-view teacher input (`views_rgb01`).
WANT_VIEWS_RGB = False
#: Same, for the geo stream's reconstruction targets (recon_*).
WANT_RECON = False
#: Same, for the LingBot align teachers' input (align_rgb / align_fps).
WANT_ALIGN = False


def host_mem_gb():
    """(used, limit) host memory in GiB for THIS job's cgroup, or (rss, 0).

    The cgroup's `memory.current` is the number the OOM killer actually
    compares against `memory.max` -- and on this cluster all 8 local ranks
    share one cgroup, so a per-process RSS would show each rank at an eighth
    of the pressure and look fine right up to the kill.

    Job 4599 died with 1700G/node while writing a 9.2 GB checkpoint; the eight
    saves before it had succeeded, so the question this exists to answer is
    whether the baseline grows or the save spike does.
    """
    try:
        with open("/sys/fs/cgroup/memory.current") as f:
            cur = int(f.read().strip())
        lim = 0
        try:
            with open("/sys/fs/cgroup/memory.max") as f:
                v = f.read().strip()
            lim = 0 if v == "max" else int(v)
        except OSError:
            pass
        return cur / 2 ** 30, lim / 2 ** 30
    except OSError:
        pass
    try:
        import resource
        # ru_maxrss is KiB on Linux, and it is a HIGH-WATER mark, not current
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 0.0
    except Exception:  # noqa: BLE001 -- a memory probe must never kill a run
        return 0.0, 0.0


def log_host_mem(log, tag):
    used, lim = host_mem_gb()
    if used <= 0:
        return
    log("[mem] %-28s host %.1f GiB%s" % (
        tag, used, ("/%.0f (%.0f%%)" % (lim, 100 * used / lim)) if lim else ""))


def build_primitive_appearance(preset: str, *, frame_h: int, p: float = -1.0,
                               ref_h: int = 192, noise: str = "per_frame"):
    """The appearance library's named preset, retargeted at this stack's observation.

    Returns None when `preset` is empty so the caller can pass the result
    straight through, and the disabled case costs nothing.

    What is retargeted, all logged at construction:

      * **Blur sigma is quoted at `ref_h` and rescaled PER TENSOR** (the
        library's `blur.ref_h`).  The tensors here have three heights: the head
        view 480, the wrist views 256 and the recent frames 256 -- one global
        `frame_h / ref_h` factor (what this function did before) over-blurred
        the wrists and the recent frames 1.9x and, worse, blurred the recent
        frames more than the head frame they follow.  `frame_h` is now only
        logged.
      * **Noise is drawn per frame by default**, matching `PhotometricSpec`'s own
        rule ("shot noise really is temporally uncorrelated").  The preset's
        share-across-frames reading is what the RoboTwin image PAIR uses; with a
        motion-observation stack one frozen realization is a static pattern the
        model could read as texture.  `--appearance-aug-noise shared` restores
        the preset's behaviour.

    Parameter sharing follows the preset, NOT this pipeline's photometric rule:
    ONE gate per observation, an independent draw per camera VIEW, and the
    recent frames follow the head view's draw (`apply_appearance_augmentation`).
    The photometric jitter (`--photometric`) still shares one draw across views;
    the two are separate knobs.
    """
    if not preset:
        return None
    from imagewam.datasets.transforms.appearance import AppearanceAugmentation, preset_kwargs

    # Merge INTO the preset's sub-configs.  `build(preset, **overrides)` replaces
    # a sub-dict wholesale (its own `kwargs.update`), so passing
    # `gaussian_noise={"per_frame": ...}` would drop the preset's `std` -- and a
    # missing `std` is read as 0.0, i.e. the noise op becomes a silent no-op.
    # `preset_kwargs` hands back fresh copies precisely so they can be mutated.
    kwargs = preset_kwargs(preset)
    if p is not None and float(p) >= 0.0:
        kwargs["p"] = float(p)
    if float(ref_h) > 0 and kwargs.get("blur"):
        blur = dict(kwargs["blur"])
        blur["ref_h"] = int(ref_h)
        kwargs["blur"] = blur
    noise_cfg = dict(kwargs.get("gaussian_noise") or {})
    noise_cfg["per_frame"] = str(noise) == "per_frame"
    kwargs["gaussian_noise"] = noise_cfg
    aug = AppearanceAugmentation(**kwargs)
    # Fail here rather than at the first batch: the geometry-free check is what
    # keeps the anchor and the CoT labels valid, so it must fire before training.
    from imagewam.datasets.lerobot.primitive_video_dataset import (
        assert_geometry_free_appearance_augmentation,
    )
    assert_geometry_free_appearance_augmentation(aug)
    # Refuse a config the preset was supposed to supply but does not: an
    # under-specified op does not crash, it silently weakens the augmentation.
    if "std" not in aug.config().get("gaussian_noise", {}):
        raise SystemExit(
            "appearance augmentation built without `gaussian_noise.std`; the noise op "
            "would be a silent no-op (its default is 0.0), so the run would train a "
            "weaker augmentation than the log reports."
        )
    return aug


_PIXEL_KEYS = ("video_views", "video", "recent_frames", "head_rgb", "views_rgb", "align_rgb")


def _non_pixel_items(obj, prefix=""):
    """Flatten a sample (or a PromptLayout) to {path: value}, skipping pixels."""
    out = {}
    if isinstance(obj, dict):
        items = obj.items()
    elif hasattr(obj, "__dict__") and not torch.is_tensor(obj):
        items = vars(obj).items()
    else:
        return {prefix: obj}
    for key, value in items:
        if key in _PIXEL_KEYS or key in ("pixel_values", "_profile"):
            continue
        out.update(_non_pixel_items(value, f"{prefix}.{key}" if prefix else str(key)))
    return out


def _same(a, b) -> bool:
    if torch.is_tensor(a) and torch.is_tensor(b):
        return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and bool(np.array_equal(a, b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001
        return False


def run_data_smoke(ds, n: int, out_dir: str, log) -> bool:
    """`--data-smoke N`: the assembled TRAINING dataset, augmentation on vs off.

    Each index is drawn twice under identical numpy/torch seeds -- once with the
    configured appearance augmentation, once with it removed -- and every
    non-pixel field (prim_* labels, recon targets, the prompt's ids / CoT
    targets) must be bit-identical.  Also checks pixel ranges, that empty recent
    slots stay exactly zero, the fraction of samples whose pixels changed (the
    gate), and dumps head / wrist / recent-frame PNGs of both passes to `out_dir`
    for eyeballing.  Returns True when every check passed.
    """
    import random

    from PIL import Image

    aug = getattr(ds, "appearance_augmentation", None)
    os.makedirs(out_dir, exist_ok=True)
    pb = ds.pb
    idx = np.random.default_rng(1234).choice(len(ds), size=min(int(n), len(ds)), replace=False)

    def draw(i, with_aug, with_pb, seed):
        ds.appearance_augmentation = aug if with_aug else None
        ds.pb = pb if with_pb else None
        ds.rng = np.random.default_rng(seed)
        ds._rng = np.random.default_rng(seed + 1)
        np.random.seed(seed % (2 ** 32))
        random.seed(seed)
        torch.manual_seed(seed)
        return ds[int(i)]

    def u8(t, rng_pm1):
        t = t.detach().float()
        t = (t + 1) * 0.5 if rng_pm1 else t
        return (t.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()

    ok = True
    n_changed = n_label_diff = n_range_bad = n_zero_bad = 0
    try:
        for j, i in enumerate(idx):
            seed = 1000 + j
            a = draw(i, True, False, seed)
            b = draw(i, False, False, seed)
            la, lb = _non_pixel_items(a), _non_pixel_items(b)
            diff = sorted(k for k in set(la) | set(lb)
                          if k not in la or k not in lb or not _same(la[k], lb[k]))
            if pb is not None:
                pa, pbb = draw(i, True, True, seed), draw(i, False, True, seed)
                qa, qb = _non_pixel_items(pa), _non_pixel_items(pbb)
                diff += sorted("prompt:" + k for k in set(qa) | set(qb)
                               if k not in qa or k not in qb or not _same(qa[k], qb[k]))
            if diff:
                n_label_diff += 1
                log("[data-smoke] idx %d: NON-PIXEL fields differ with aug on/off: %s"
                    % (int(i), diff[:12]))
            va, vb = a.get("video_views") or [a["video"]], b.get("video_views") or [b["video"]]
            changed = any(not torch.equal(x, y) for x, y in zip(va, vb))
            ra = a.get("recent_frames")
            if ra is not None:
                changed = changed or not torch.equal(ra, b["recent_frames"])
            n_changed += int(changed)
            if any(float(v.min()) < -1 - 1e-4 or float(v.max()) > 1 + 1e-4 for v in va) or (
                    ra is not None and (float(ra.min()) < -1e-4 or float(ra.max()) > 1 + 1e-4)):
                n_range_bad += 1
            valid = a.get("recent_valid")
            if ra is not None and valid is not None:
                inval = ~torch.as_tensor(valid).bool()
                if bool(inval.any()) and float(ra[inval].abs().max()) != 0.0:
                    n_zero_bad += 1
            if j < 6:
                tiles = []
                for tag, s in (("aug", a), ("clean", b)):
                    views = s.get("video_views") or [s["video"]]
                    for k, v in enumerate(views):
                        Image.fromarray(u8(v[:, 0], True)).save(
                            os.path.join(out_dir, f"{j:02d}_idx{int(i)}_{tag}_view{k}.png"))
                    rec = s.get("recent_frames")
                    if rec is not None:
                        for k in range(int(rec.shape[0])):
                            Image.fromarray(u8(rec[k], False)).save(
                                os.path.join(out_dir, f"{j:02d}_idx{int(i)}_{tag}_recent{k}.png"))
                    tiles.append(tag)
    finally:
        ds.appearance_augmentation = aug
        ds.pb = pb
    total = len(idx)
    p = float(getattr(aug, "p", 0.0)) if aug is not None else 0.0
    log("[data-smoke] %d samples: label diffs %d, pixels changed %d (gate p=%.2f), "
        "range violations %d, non-zero empty recent slots %d; PNGs in %s"
        % (total, n_label_diff, n_changed, p, n_range_bad, n_zero_bad, out_dir))
    ok = n_label_diff == 0 and n_range_bad == 0 and n_zero_bad == 0
    if aug is not None and total >= 20:
        # p=0.8 over N samples: flag anything outside ~4 sigma.
        sd = (p * (1 - p) / total) ** 0.5
        if abs(n_changed / total - p) > 4 * sd + 0.05:
            log("[data-smoke] gate rate %.2f is far from p=%.2f" % (n_changed / total, p))
            ok = False
    log("[data-smoke] %s" % ("PASS" if ok else "FAIL"))
    return ok


def to_device(batch, dev, spec):
    """Collated batch -> the tensors `PrimitiveTrainStep` wants, on `dev`."""
    if "prompt" not in batch:
        # FLUX.2 stack (--stack flux2): no Qwen prompt; the WAM inputs (frames,
        # text cache, proprio) travel under `wam`. See flux2_primitive_dataset.
        from imagewam.datasets.lerobot.flux2_primitive_dataset import to_device_flux2
        return to_device_flux2(batch, dev, BOP)
    lay = batch["prompt"].to(dev)
    out = {k[len("prim_"):]: v.to(dev) for k, v in batch.items() if k.startswith("prim_")}
    out["slots"] = out["slots"].float()
    out["anchor"] = out["anchor"].float()
    out["proprio"] = out["proprio"].float()
    out["verb_positions"] = lay.verb_positions
    out["proprio_positions"] = lay.proprio_positions
    out["history_positions"] = lay.history_positions
    out["attention_mask"] = lay.attention_mask
    out["verb_input_ids"] = build_verb_stream(out["verb_id"], BOP)
    # Latent CoT tail (training only). Same whitelist hazard as depth below:
    # dropped here, the CE would silently never fire.
    if lay.cot_group is not None:
        out["cot_group"] = lay.cot_group
        out["cot_targets"] = lay.cot_targets
        out["cot_weight"] = lay.cot_weight
    out["lm_kwargs"] = lay.lm_kwargs(
        recent_dt_index=batch["recent_dt_index"].to(dev) if "recent_dt_index" in batch else None,
        recent_valid=batch["recent_valid"].to(dev) if "recent_valid" in batch else None)
    # SAME-FRAME depth rides in on the sample itself, so it has to be carried
    # across this whitelist explicitly. `build_depth_batch` used to be the only
    # producer and it `update()`s the batch after this returns -- which is why
    # a dataset that emitted `depth` correctly still trained with no depth term
    # at all, and the only symptom was a missing `dpt` column in the log.
    for k in ("depth", "depth_valid"):
        if k in batch and torch.is_tensor(batch[k]):
            out[k] = batch[k].to(dev)
    # --stack qwen_flux3: DA3 depth canvases (current frame, element end); same whitelist hazard
    for k_src, k_dst in (("wam_depth_cur", "depth_cur"), ("wam_depth_end", "depth_end")):
        if k_src in batch:
            out[k_dst] = batch[k_src].to(dev).float()
    # The head view the student is about to see, for the distillation teachers.
    # Same whitelist hazard as the depth keys above: leave it out and the
    # distillation term simply never fires, with no error and only a missing
    # pair of log columns to notice it by. Gated on a module flag so an ordinary
    # run does not pay to build and ship a [B, 3, 480, 640] tensor it will not
    # read.
    if WANT_HEAD_RGB:
        from imagewam.datasets.lerobot.primitive_batch import head_rgb01
        if "head_rgb" not in batch and "video_views" not in batch:
            # RAISE, do not skip. A skip here is invisible: the train step also
            # guards on the key, so the run trains with no distillation term at
            # all and the only symptom is two missing log columns.
            raise KeyError(
                "the distillation branch is on but the batch carries neither "
                "`head_rgb` nor `video_views`; PrimitiveVideoDataset needs "
                "keep_head_rgb=True (the prompt-building path drops the "
                "decoded views)")
        out["head_rgb01"] = head_rgb01(batch, device=dev)
    if WANT_VIEWS_RGB:
        # RAISES inside `views_rgb01` when the key is absent, for the same
        # reason as the head-view branch above.
        from imagewam.datasets.lerobot.primitive_batch import views_rgb01
        out["views_rgb01"] = views_rgb01(batch, device=dev)
    if WANT_ALIGN:
        # RAISE-not-skip (the 4620 lesson): the align term must fire.
        miss = [k for k in ("align_rgb", "align_fps") if k not in batch]
        if miss:
            raise KeyError("--align-queries is on but the batch has no %s; the dataset "
                           "needs keep_align_rgb" % miss)
        out["align_rgb"] = batch["align_rgb"].to(dev)
        out["align_fps"] = batch["align_fps"].to(dev).float()
    if WANT_RECON:
        miss = [k for k in ("recon_depth", "recon_valid", "recon_K", "recon_E")
                if k not in batch]
        if miss:
            raise KeyError("--geo-recon is on but the batch has no %s; the dataset "
                           "needs recon_targets" % miss)
        for k in ("recon_depth", "recon_valid", "recon_K", "recon_E", "recon_agree"):
            if k in batch:
                out[k] = batch[k].to(dev)
    return out


def _patch_deepspeed_hook_count(log):
    """Make DeepSpeed ZeRO-1/2's per-parameter gradient hook O(1) instead of O(N).

    `stage_1_and_2.grad_handling_hook` calls `count_used_parameters_in_backward`
    over EVERY parameter on EVERY hook, so one backward costs O(N^2) Python. On
    the 4B recipe + unfrozen VGGT (~3k tensors) under ZeRO-2 that was 19.5 s per
    micro-step at 1% GPU utilisation (job 4868, py-spy: all time in that
    function); ZeRO-1 never registers the hooks, which is why the control ran at
    3.1 s. With NON-reentrant checkpointing (the only kind this trainer uses) the
    set of nodes a backward executes is fixed for its whole graph task, so the
    count is cached per `_current_graph_task_id()`. The first two backwards are
    still counted fresh on every hook and compared, and a mismatch raises.
    """
    try:
        import deepspeed.runtime.zero.stage_1_and_2 as s12
    except ImportError:
        return
    if not hasattr(s12, "count_used_parameters_in_backward"):
        # older DeepSpeed (e.g. 0.18.2 das build on the DTK box) has no such per-hook count
        log("[ds] no count_used_parameters_in_backward in this DeepSpeed; hook-count patch skipped")
        return
    orig = s12.count_used_parameters_in_backward
    state = {"task": None, "n": None, "verified": 0}

    def cached(parameters):
        tid = torch._C._current_graph_task_id()
        if tid != state["task"]:
            if state["task"] is not None and state["verified"] < 2:
                state["verified"] += 1
            state["task"], state["n"] = tid, orig(parameters)
            return state["n"]
        if state["verified"] < 2:
            fresh = orig(parameters)
            if fresh != state["n"]:
                raise RuntimeError("count_used_parameters_in_backward changed within one "
                                   "backward (%d -> %d): reentrant checkpointing? the "
                                   "per-backward cache is not valid here" % (state["n"], fresh))
        return state["n"]

    s12.count_used_parameters_in_backward = cached
    log("[ds] count_used_parameters_in_backward cached per backward (O(N^2) hook cost); "
        "first 2 backwards cross-checked against the uncached count")


def _patch_deepspeed_autocast_bf16(log):
    """Backport DeepSpeed 0.18.5's torch_autocast validation to older builds.

    Up to 0.18.2 (the das/DTK build on the Hygon box) `_validate_auto_cast_settings`
    asserts autocast is never combined with bf16 mode; 0.18.5 (ulanqab, every
    --param-dtype bf16 run incl. 5668) dropped that and only rejects quantized weights.
    No-op where the check is already the 0.18.5 one.
    """
    try:
        import inspect
        import deepspeed.runtime.torch_autocast as ta
    except ImportError:
        return
    fn = getattr(ta, "_validate_auto_cast_settings", None)
    if fn is None or "bfloat16_enabled" not in inspect.getsource(fn):
        return

    def _validate(engine):
        assert not engine.zero_quantized_weights(), \
            "Cannot enable both torch autocast and zero quantized weights"

    ta._validate_auto_cast_settings = _validate
    log("[ds] torch_autocast + bf16 check relaxed to the DeepSpeed 0.18.5 rule (old build)")


def _grad_probe(step_mod, pol, loader, dev, spec, w, n_batches, log):
    """Per-layer backbone gradient of each loss GROUP, and how they align.

    Answers the question the distillation review left open: is the
    distillation term too weak to matter, or does it act mainly through the
    final layer that the verb heads also read? `pol.lm` is split into its
    decoder layers (L00..), the vision tower and the rest; for each group the
    WEIGHTED gradient of every loss group is taken separately with
    `autograd.grad` (so the weights in the log are the run's own lambdas), and
    the distillation gradients are dotted against the slot and verb-head ones.

    Norms are reported as RMS over batches (sqrt of the mean squared norm);
    cosines from the SUMMED dots and squared norms, i.e. the alignment of the
    batch-summed gradients, which is what an optimiser step sees.
    """
    layers = list(pol._decoder_layers())
    groups = [("L%02d" % i, [p for p in l.parameters() if p.requires_grad])
              for i, l in enumerate(layers)]
    seen = {id(p) for _, ps in groups for p in ps}
    vis, other = [], []
    for n, p in pol.lm.named_parameters():
        if p.requires_grad and id(p) not in seen:
            (vis if "visual" in n else other).append(p)
    groups += [("visual", vis), ("embed/norm", other)]
    # The unfrozen geo-stream VGGT (--geo-train-vggt): one group per aggregator
    # block index (its frame + global attention together), then the patch
    # embed/tokens and the two heads. These are where the reconstruction loss
    # and the action loss MEET -- the heads only ever see the former.
    ge = getattr(pol, "geo_encoder", None)
    if ge is not None and getattr(ge, "trainable", False):
        import re as _re
        vg = {}
        for n, p in ge.vggt.named_parameters():
            if not p.requires_grad:
                continue
            m = _re.match(r"aggregator\.\w*blocks\.(\d+)\.", n)
            key = ("V%02d" % int(m.group(1)) if m else
                   "V-cam" if n.startswith("camera_head.") else
                   "V-dense" if n.startswith("dense_head.") else "V-embed")
            vg.setdefault(key, []).append(p)
        groups += sorted(vg.items())
    groups = [(g, ps) for g, ps in groups if ps]
    params = [p for _, ps in groups for p in ps]
    bounds, o = [], 0
    for g, ps in groups:
        bounds.append((g, o, o + len(ps)))
        o += len(ps)
    TERMS = (("slot", ("slot",)),
             ("verbs", ("verb", "until", "speed", "anchor", "anchor_bin")),
             ("dsem", ("dsem",)),
             ("ddepth", ("ddepth",)),
             ("dalign", ("dalign",)),
             ("recon", ("recon",)),
             ("al_depth", ("al_depth",)),
             ("al_fdepth", ("al_fdepth",)),
             ("al_video", ("al_video",)),
             ("al_all", ("al_depth", "al_fdepth", "al_video")))
    sq = {}     # (term, group) -> summed squared norm
    dot = {}    # (a, b, group) -> summed dot

    def _flat(gs, lo, hi, like):
        out = [g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)
               for g, p in zip(gs[lo:hi], like[lo:hi])]
        return torch.cat(out).float()

    step_mod.train()
    it = iter(loader)
    for bi in range(int(n_batches)):
        b = to_device(next(it), dev, spec)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, parts, _ = step_mod(b)
        # The LOSS values too: a gradient ratio is only interpretable next to
        # the losses it came from (a mismatched checkpoint shows up here first).
        log("[probe] batch %d losses: %s" % (bi + 1, "  ".join(
            "%s %.4f" % (k, float(v.detach())) for k, v in sorted(parts.items())
            if torch.is_tensor(v) and v.numel() == 1)))
        vals = []
        for t, keys in TERMS:
            ks = [k for k in keys if k in parts and float(getattr(w, k)) != 0.0]
            if ks:
                vals.append((t, sum(float(getattr(w, k)) * parts[k].float() for k in ks)))
        kept = {}
        for j, (t, v) in enumerate(vals):
            gs = torch.autograd.grad(v, params, retain_graph=j < len(vals) - 1,
                                     allow_unused=True)
            for g, lo, hi in bounds:
                f = _flat(gs, lo, hi, params)
                sq[(t, g)] = sq.get((t, g), 0.0) + float(f.pow(2).sum())
                for a in ("slot", "verbs"):
                    if a in kept and t != a:
                        fa = kept[a][g].to(f.device, torch.float32)
                        dot[(a, t, g)] = dot.get((a, t, g), 0.0) + float((fa * f).sum())
                if t in ("slot", "verbs"):
                    kept.setdefault(t, {})[g] = f.to(torch.bfloat16)
            del gs
        del kept, parts, vals
        torch.cuda.empty_cache()
        log("[probe] batch %d/%d done" % (bi + 1, n_batches))

    terms = [t for t, _ in TERMS if any(k[0] == t for k in sq)]
    n = float(n_batches)
    dist = [t for t in ("dsem", "ddepth", "dalign", "recon", "al_depth", "al_fdepth",
                        "al_video", "al_all") if t in terms]
    log("[probe] weights: slot %g  verbs %g/%g/%g/%g  dsem %g  ddepth %g  dalign %g"
        % (w.slot, w.verb, w.until, w.speed, w.anchor, w.dsem, w.ddepth,
           getattr(w, "dalign", 0.0)))
    log("[probe] %-11s %10s %10s" % ("group", "|slot|", "|verbs|")
        + "".join(" | %10s %9s %8s %8s" % ("|%s|" % t, "%s/act" % t[:5],
                                             "cos(%s,S)" % t[1], "cos(%s,V)" % t[1])
                  for t in dist))

    def _cos(a, t, g):
        den = (sq.get((a, g), 0.0) * sq.get((t, g), 0.0)) ** 0.5
        return dot.get((a, t, g), 0.0) / den if den > 0 else float("nan")

    for g, *_ in bounds:
        nrm = {t: (sq.get((t, g), 0.0) / n) ** 0.5 for t in terms}
        act = ((sq.get(("slot", g), 0.0) + sq.get(("verbs", g), 0.0)
                + 2 * dot.get(("slot", "verbs", g), 0.0)) / n) ** 0.5
        log("[probe] %-11s %10.3e %10.3e" % (g, nrm.get("slot", 0.0), nrm.get("verbs", 0.0))
            + "".join(" | %10.3e %9.3g %8.3f %8.3f"
                      % (nrm[t], nrm[t] / act if act > 0 else float("nan"),
                         _cos("slot", t, g), _cos("verbs", t, g))
                      for t in dist))
    log("[probe] act = |slot + verbs| (the whole action gradient). Ratios are at "
        "the run's own lambdas; divide by lambda for the per-unit-weight share.")
    # Pooled over the shared VGGT trunk (aggregator blocks + embed) and over
    # all of VGGT: the numbers the recon weight is set from.
    for name, sel in (("VGGT aggregator", lambda g: g.startswith("V") and g not in
                       ("V-cam", "V-dense")),
                      ("VGGT all", lambda g: g.startswith("V")),
                      ("policy (non-VGGT)", lambda g: not g.startswith("V"))):
        gs = [g for g, *_ in bounds if sel(g)]
        if not gs:
            continue
        a2 = sum(sq.get(("slot", g), 0.0) + sq.get(("verbs", g), 0.0)
                 + 2 * dot.get(("slot", "verbs", g), 0.0) for g in gs) / n
        for t in dist:
            t2 = sum(sq.get((t, g), 0.0) for g in gs) / n
            log("[probe] POOLED %-18s |act| %.3e  |%s| %.3e  ratio %.4g"
                % (name, a2 ** 0.5, t, t2 ** 0.5, (t2 / a2) ** 0.5 if a2 > 0 else float("nan")))


@torch.no_grad()
def _rl_recompute_old(step_mod, pol, rl_ds, dev, bop, rank, world, batch, log, drop_gap=0.0):
    """pi_old for every rollout decision, on this trainer's own forward.

    Each rank scores items rank::world, an all-reduce sums the shards, and the
    result goes into `rl_ds.old_override` BEFORE the rollout loader's workers
    start (they receive the dataset when first iterated). The gap to the logged
    bf16 deploy values is reported: it is the round trip at full scale.
    """
    from imagewam.datasets.lerobot.primitive_batch import primitive_collate
    from imagewam.rl.rollout_dataset import rl_to_device
    n = len(rl_ds)
    mine = list(range(rank, n, world))
    sub = torch.utils.data.Subset(rl_ds, mine)
    ld = torch.utils.data.DataLoader(sub, batch_size=batch, shuffle=False, num_workers=4,
                                     collate_fn=primitive_collate)
    out = torch.zeros(n, 2, device=dev, dtype=torch.float64)
    logged = torch.zeros(n, 2, device=dev, dtype=torch.float64)
    was = pol.training
    pol.eval()
    k, t0 = 0, time.perf_counter()
    for rb in ld:
        r = rl_to_device(rb, dev, bop)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lv, ls = step_mod.rl_logp(pol, r)
        idx = torch.as_tensor(mine[k:k + lv.shape[0]], device=dev)
        out[idx, 0], out[idx, 1] = lv.double(), ls.double()
        logged[idx, 0] = r["logp_verb_logged"].double()
        logged[idx, 1] = r["logp_slot_logged"].double()
        k += lv.shape[0]
    if world > 1:
        torch.distributed.all_reduce(out)
        torch.distributed.all_reduce(logged)
    pol.train(was)
    rl_ds.old_override = out.float().cpu().numpy()
    g = (out - logged).float().cpu()
    q = lambda x, p: float(torch.quantile(x, p))  # noqa: E731
    tot = g.sum(1).abs()
    log("[rl] pi_old recomputed for %d decisions in %.0fs; gap to the logged deploy log pi: "
        "verb |med| %.4f max %.4f | slot |med| %.4f p90 %.4f max %.4f | total p99 %.3f nats"
        % (n, time.perf_counter() - t0, q(g[:, 0].abs(), .5), float(g[:, 0].abs().max()),
           q(g[:, 1].abs(), .5), q(g[:, 1].abs(), .9), float(g[:, 1].abs().max()), q(tot, .99)))
    if drop_gap > 0:
        drop = (tot > drop_gap).numpy()
        rl_ds.drop = drop
        by_task = {}
        for j in np.flatnonzero(drop):
            tk = str(rl_ds.episodes[rl_ds.items[j][0]].get("task", "?"))
            by_task[tk] = by_task.get(tk, 0) + 1
        log("[rl] %d / %d decisions (%.2f%%) have |pi_old - logged| > %.1f nats -> advantage 0; "
            "by task %s" % (int(drop.sum()), n, 100 * float(drop.mean()), drop_gap,
                            dict(sorted(by_task.items(), key=lambda kv: -kv[1])[:10])))


@torch.no_grad()
def _rl_roundtrip(step_mod, pol, rl_loader, dev, bop, n_batches, tol, log):
    """THE hard gate before an RL update (doc section 6): re-score logged decisions.

    The trainer's teacher-forced forward on the rebuilt prompt must reproduce
    the behaviour log pi the deploy decode wrote. A real bug -- a shifted verb
    stream, a different prompt, a recent-frame leak, the wrong slot mask -- is
    off by whole nats; bf16 deploy weights vs this fp32 + autocast forward is
    off by hundredths. Exits 0 when the median |gap| is within `tol`, else 3.
    """
    from imagewam.rl.rollout_dataset import rl_to_device
    pol.eval()
    drop = [m for m in pol.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    gv, gs, n = [], [], 0
    rows = []                                   # IW_RL_RT_DUMP: per-decision detail
    for rb in rl_loader:
        if n >= n_batches:
            break
        r = rl_to_device(rb, dev, bop)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lv, ls = step_mod.rl_logp(pol, r)
        gv.append((lv.float() - r["logp_verb_old"].float()).cpu())
        gs.append((ls.float() - r["logp_slot_old"].float()).cpu())
        if os.environ.get("IW_RL_RT_DUMP"):
            # The gate's summary is a median, and the median is exactly what a
            # PPO ratio does NOT care about: `ratio = exp(gap)` dies in the tail.
            # `n0` -1/-2 decisions have a structurally ZERO log pi (logp.py, no
            # slot and a saturated verb), so they must be separable from the
            # decisions the executor actually ran or they hide the tail.
            rows.append(np.stack([r["n0"].float().cpu().numpy(),
                                  r["adv"].float().cpu().numpy(),
                                  r["logp_verb_old"].float().cpu().numpy(),
                                  lv.float().cpu().numpy(),
                                  r["logp_slot_old"].float().cpu().numpy(),
                                  ls.float().cpu().numpy()], 1))
        n += 1
    if os.environ.get("IW_RL_RT_DUMP") and rows:
        # columns: n0, adv, old_verb, new_verb, old_slot, new_slot
        # through a file object: np.save silently appends .npy to any name that
        # does not already end in it (job 5166 wrote rt_step30.npz.npy)
        with open(os.environ["IW_RL_RT_DUMP"], "wb") as _fh:
            np.save(_fh, np.concatenate(rows, 0))
        log("[roundtrip] per-decision dump -> %s" % os.environ["IW_RL_RT_DUMP"])
    gv, gs = torch.cat(gv), torch.cat(gs)
    tot = (gv + gs).abs()
    q = lambda x, k: float(torch.quantile(x.float(), k))  # noqa: E731
    log("[roundtrip] %d decisions | |verb gap| med %.4f p90 %.4f max %.4f | |slot gap| med %.4f "
        "p90 %.4f max %.4f | |total| med %.4f p99 %.4f nats (dropout>0 modules: %d)"
        % (gv.numel(), q(gv.abs(), .5), q(gv.abs(), .9), float(gv.abs().max()),
           q(gs.abs(), .5), q(gs.abs(), .9), float(gs.abs().max()),
           q(tot, .5), q(tot, .99), len(drop)))
    ok = q(tot, .5) <= tol
    log("[roundtrip] %s (tolerance: median |total| <= %.3f nats)" % ("PASS" if ok else "FAIL", tol))
    return 0 if ok else 3


def _depth_target_stats(loader, task_id, n_samples: int, seed: int = 12345):
    """(mean, std) of valid depth in METRES, for standardising the target.

    Measured rather than hardcoded because the number is a property of the
    camera and the scene, not of the code: RoboTwin's head_camera sits at mean
    0.733 m / std 0.151 m, and piper's overhead `top` is a different rig
    entirely.  Supervising raw metres under a unit-noise flow interpolation is
    what made the depth term's loss `(depth_error / sigma)^2` -- see
    `DepthTowerConfig.objective`.

    Seeded independently of the training rng and called on every rank, so all
    ranks get identical numbers with no collective; `std` is floored because a
    degenerate constant-depth split must not produce a division by zero.
    """
    rng = np.random.default_rng(int(seed))
    fixed = None if task_id is None else loader.task_name(task_id)
    tot = tot_sq = 0.0
    n = 0
    for _ in range(int(n_samples)):
        task = fixed or loader.task_names[int(rng.integers(0, len(loader.task_names)))]
        _, d, v = loader.sample(task, rng)
        vals = d[v].astype(np.float64)
        if not vals.size:
            continue
        tot += float(vals.sum())
        tot_sq += float((vals ** 2).sum())
        n += int(vals.size)
    if n == 0:
        return 0.0, 1.0
    mean = tot / n
    var = max(tot_sq / n - mean * mean, 0.0)
    return float(mean), float(max(var ** 0.5, 1e-3))


def depth_metrics(pred, gt, valid):
    """Masked depth metrics on the INFERENCE path, in numpy so they are
    testable without a GPU.

    `pred`/`gt` are [B, Hp, Wp] metres (the tower's patch grid), `valid` is
    the [B, Hp, Wp] all-pixels-valid mask `build_depth_batch` supplies.

    Three numbers, the standard monocular-depth set:

      rmse_mm   sqrt(mean((p - g)^2)), in MILLIMETRES so it reads on the same
                axis as `wp_med_mm` -- the unit the rest of the logs use.
      abs_rel   mean(|p - g| / g), the scale-sensitive relative error.
      d1        share of patches within 1.25x of the truth (Eigen et al.'s
                threshold accuracy; d2/d3 are the same at 1.25^2 / 1.25^3 and
                add little at this depth range, measured).

    Plus the two numbers that make those interpretable: the same rmse and d1
    for a per-sample CONSTANT predictor (every patch = that frame's median
    depth). Measured on this data, a constant already scores d1 ~0.70 and
    rmse ~164 mm, because the valid-depth range is narrow (p5 0.39 m, p95
    0.99 m, hard ceiling 1.028 m). So `d1` alone cannot distinguish a tower
    that encodes geometry from one that outputs the mean of the scene, and the
    base_* pair is what a reader compares against. Both are reported for the
    same patches, so the comparison is exact.

    Every sample contributes equally and a sample with NO valid patch
    contributes nothing -- the same convention as `depth_flow_loss`'s
    per-sample normalisation. Returns a dict with `n_samples`; the caller
    decides whether a batch with no valid sample should be counted.
    """
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    m = np.asarray(valid).astype(bool)
    acc = np.zeros(5, dtype=np.float64)
    n = 0
    for b in range(p.shape[0]):
        mb = m[b]
        if not mb.any():
            continue
        pb, gb = p[b][mb], g[b][mb]
        ratio = np.maximum(pb / gb, gb / pb)
        cb = np.median(gb)
        base_ratio = np.maximum(cb / gb, gb / cb)
        acc += np.array([
            1000.0 * np.sqrt(np.mean((pb - gb) ** 2)),
            np.mean(np.abs(pb - gb) / gb),
            float(np.mean(ratio < 1.25)),
            1000.0 * np.sqrt(np.mean((cb - gb) ** 2)),
            float(np.mean(base_ratio < 1.25)),
        ])
        n += 1
    if n == 0:
        return {"n_samples": 0}
    acc /= n
    return {"rmse_mm": float(acc[0]), "abs_rel": float(acc[1]), "d1": float(acc[2]),
            "base_rmse_mm": float(acc[3]), "base_d1": float(acc[4]), "n_samples": n}


def sigma_chunk_mrad(pol, norm):
    """The same quantity for a joint-space chunk head, in MILLIRADIANS.

    Not a cosmetic variant. `sigma_wp_mm` reads `log_std[SLOT_WAYPOINT]` times
    the SLOT_WAYPOINT normaliser std -- and under a chunk head NEITHER exists:
    that row of log_std receives no gradient and that key of the normaliser
    falls through to std 1.0, so the log reported a constant 367.9 "mm" (the
    0.3679 init, unscaled) for the whole run. A number that never moves reads
    as a perfectly calibrated head rather than as a number about nothing, which
    is why this is a separate function and not a scale factor.

    Joint dims only (the last column is the gripper fraction, a different unit).
    """
    from imagewam.datasets.lerobot.primitive_action import SLOT_CHUNK
    sd = norm.std.get(SLOT_CHUNK) if hasattr(norm.std, "get") else None
    if sd is None:
        return float("nan")
    n_j = max(1, len(sd) - 1)
    sig = pol.slot_gauss.log_std.detach()[SLOT_CHUNK, :n_j].float().exp().cpu().numpy()
    return float(np.mean(sig * np.asarray(sd, dtype=np.float64)[:n_j]) * 1000.0)


def sigma_wp_mm(pol, norm):
    """The Gaussian head's waypoint sigma, in MILLIMETRES.

    `slot_gauss.log_std` is a global `(slot_type, slot_dim)` parameter living in
    the SlotNormalizer's z-space, so the raw number sits in the log next to a
    `wp` in mm and cannot be compared with it.  Converted, the two are directly
    readable against each other: sigma is the model's own estimate of its
    waypoint error, so sigma ~ wp means calibrated, and sigma well BELOW the
    measured wp means overconfident -- which is what drives the held-out NLL up
    while the millimetres keep falling (v9 and piper v1 both did this, and it
    was mistaken for overfitting until the mechanism was pinned down).

    Scaled per DIM and then averaged.  Multiplying the mean sigma by the mean
    std is the same thing only when the three axes have equal spread, and they
    do not -- z is the table normal and is the narrowest of the three.

    Note it is HOMOSCEDASTIC: one value for the whole dataset, not a per-sample
    prediction, so it is a residual scale, never "this grasp looks hard".
    """
    from imagewam.datasets.lerobot.primitive_action import SLOT_WAYPOINT
    sd = norm.std.get(SLOT_WAYPOINT) if hasattr(norm.std, "get") else None
    if sd is None:
        return float("nan")
    sig = pol.slot_gauss.log_std.detach()[SLOT_WAYPOINT, 0:3].float().exp().cpu().numpy()
    return float(np.mean(sig * np.asarray(sd, dtype=np.float64)[0:3]) * 1000.0)


def anchor_val(enc, b, spec):
    """(median pixel error, bin hits, rounded-continuous hits, n) for one batch.

    Two heads on one target, so the comparison is inside a single run rather
    than across two. The third number is the honest control for the second: it
    is the CONTINUOUS head scored the way the discrete head is scored, i.e.
    after `anchor_rope`'s own rounding. If it matches the bin head's top-1 then
    discretising bought nothing and the continuous head was already predicting
    the used quantity; if it does not, the gap is what the bin head is for.

    The error is a per-batch MEDIAN, like the waypoint metric: ~12% of anchors
    project outside the frame and their pixel error is unbounded, so a mean is
    a statement about those and not about the head.
    """
    import numpy as _np
    em = b["elem_mask"]
    if not bool(em.any()):
        return float("nan"), 0.0, 0.0, 0.0
    h, w = spec.frame_hw
    scale = torch.tensor([float(w), float(h)], device=em.device)
    err = ((enc["anchor_pred"][..., :2].float() - b["anchor"][..., :2].float())
           * scale).norm(dim=-1)[em]
    gh, gw = enc.get("grid_hw") or (spec.frame_hw[0] // 32, spec.frame_hw[1] // 32)
    tgt = anchor_bin_target_np(b["anchor"], (gh, gw))[em]
    # No discrete head (the default now): its top-1 is reported as 0 and the
    # val line prints it as "--"; the continuous control is still scored.
    bin_hit = ((enc["anchor_bin_logits"].argmax(-1)[em] == tgt).sum()
               if enc.get("anchor_bin_logits") is not None else torch.zeros((), device=em.device))
    cont_hit = (anchor_bin_target_np(enc["anchor_pred"].float(), (gh, gw))[em] == tgt).sum()
    return (float(_np.median(err.detach().cpu().numpy())),
            float(bin_hit), float(cont_hit), float(em.sum()))


def anchor_bin_target_np(anchor, grid_hw):
    """`primitive_heads.anchor_bin_target`, imported lazily so this module still
    loads on a checkout where the heads file is older."""
    from imagewam.models.backbones.primitive_heads import anchor_bin_target
    return anchor_bin_target(anchor, grid_hw)


def val_row(loss, hit_sum, hit_n, med, p90, d=None, a=None):
    """One validation batch -> the 13 numbers that get all-reduced.

    [loss, batches, hits, verbs, wp_med, wp_p90, wp_batches,
     d_rmse, d_rel, d_d1, d_base_rmse, d_base_d1, d_batches]

    Split out of `run_validation` because it is the part that got the NaN
    handling wrong twice and it is the part that can be tested without a GPU.
    `waypoint_error_mm` returns NaN when a batch contains no waypoint slot --
    a piper episode holds ~6 elements, so a batch drawn from the trailing DONE
    region legitimately has none -- and one NaN survives the all-reduce into
    every rank's total.  The non-finite median must therefore be SELECTED
    away, not weighted to zero: NaN * 0.0 is still NaN.

    `d` is `depth_metrics`' dict, or None when the depth branch is off or the
    batch had no valid depth patch; the 6 depth slots are then zero and the
    batch is not counted, so a run without `--depth-root` all-reduces exactly
    as it did before this argument existed.
    """
    has_wp = bool(np.isfinite(med) and np.isfinite(p90))
    row = [loss, 1.0, hit_sum, hit_n,
           float(med) if has_wp else 0.0,
           float(p90) if has_wp else 0.0,
           1.0 if has_wp else 0.0]
    if d is None:
        row = row + [0.0] * 6
    else:
        row = row + [float(d["rmse_mm"]), float(d["abs_rel"]), float(d["d1"]),
                     float(d["base_rmse_mm"]), float(d["base_d1"]), 1.0]
    # Same NaN rule as the waypoint median: SELECTED away, not weighted to zero.
    if a is None or not np.isfinite(a[0]):
        return row + [0.0, 0.0, 0.0, 0.0, 0.0]
    return row + [float(a[0]), 1.0, float(a[1]), float(a[2]), float(a[3])]


def run_validation(step_mod, loader, dev, spec, norm, accelerator,
                   depth_loader=None, depth_grid_hw=None, depth_task_id=None,
                   depth_batch=0, depth_rng=None, pb=None, depth_val_steps=4):
    """Held-out metrics on the inference path: mean loss, verb accuracy over
    supervised positions, waypoint error (mean of per-batch median / p90, mm).
    Every rank evaluates its shard and the sums are all-reduced, so this must
    be called by ALL ranks at the same step.

    The depth batch is drawn from `depth_loader`, which the caller builds over
    a HELD-OUT set of episodes (`depth_loader.split_episodes`) -- the branch's
    numbers here are the only ones in this function that could be read as a
    generalisation claim, so they must not come from the pool it trained on.
    `loss` still contains the depth flow term (parity with training, same
    weighting); `dpt_*` are the metrics, computed on the branch's INFERENCE
    path (`sample_depth`) because a flow loss is not an error in metres.
    """
    pol = step_mod.policy
    was_training = pol.training
    pol.eval()
    t0 = time.perf_counter()
    # loss, batches, hit, n, med, p90, wp_batches, then the 6 depth slots
    #
    # `wp_batches` is counted SEPARATELY from `batches` because
    # `waypoint_error_mm` returns NaN for a batch with no waypoint slot, and a
    # single NaN propagates through the all-reduce to every rank.  That is not
    # hypothetical: a piper episode holds ~6 elements, so a validation batch
    # drawn from the trailing DONE region legitimately has none, and it took
    # the whole holdout waypoint metric to NaN while loss and verb accuracy
    # kept reporting normally (job 4014).  RoboTwin episodes have enough
    # elements that it never came up.
    acc = torch.zeros(21, device=dev, dtype=torch.float64)   # +3: held-out CoT CE
    # Fixed-seed noise for the depth sampler: the ground-truth frames differ
    # between val steps anyway, and pinning the noise keeps the run-to-run
    # wobble from being attributed to the weights.
    depth_gen = torch.Generator(device=dev).manual_seed(1234)
    with torch.no_grad():
        for batch in loader:
            b = to_device(batch, dev, spec)
            if depth_loader is not None:
                b.update(build_depth_batch(depth_task_id, depth_loader, pb, depth_grid_hw,
                                           depth_batch, dev, depth_rng))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts, aux = step_mod(b)
                med, p90 = step_mod.waypoint_error_mm(aux["enc"], b, norm)
                dmet = None
                # Gated on the BATCH carrying depth, not on `depth_loader`:
                # in same-frame mode the val dataset supplies the depth
                # itself and that loader is None, which silently dropped the
                # `dpt` clause from the [val] line while the branch was in
                # fact training. The condition has to name what the metric
                # actually needs.
                if ("depth" in b and "depth_valid" in b
                        and aux.get("depth_enc") is not None):
                    dpred = pol.sample_depth(aux["depth_enc"], n_steps=depth_val_steps,
                                             generator=depth_gen)
                    dmet = depth_metrics(dpred.float().cpu().numpy(),
                                         b["depth"].float().cpu().numpy(),
                                         b["depth_valid"].cpu().numpy())
                    if not dmet.get("n_samples"):
                        dmet = None
            em = b["elem_mask"]
            hit = (aux["enc"]["verb_logits"].argmax(-1) == b["verb_id"])[em]
            acc[:18] += torch.tensor(val_row(float(loss), float(hit.sum()),
                                        float(hit.numel()), med, p90, dmet,
                                        anchor_val(aux["enc"], b, spec)),
                                device=dev, dtype=torch.float64)
            if "cot" in parts:
                acc[18] += float(parts["cot_a"])
                acc[19] += float(parts["cot_b"])
                acc[20] += 1.0
    acc = accelerator.reduce(acc, reduction="sum")
    if was_training:
        pol.train()
    nb = max(1.0, float(acc[1]))
    nwp = max(1.0, float(acc[6]))
    nd = max(1.0, float(acc[12]))
    out = {"loss": float(acc[0]) / nb, "verb_acc": float(acc[2]) / max(1.0, float(acc[3])),
           "wp_med_mm": float(acc[4]) / nwp, "wp_p90_mm": float(acc[5]) / nwp,
           "n_verb": int(acc[3]), "n_wp_batches": int(acc[6]), "n_batches": int(acc[1]),
           "seconds": round(time.perf_counter() - t0, 1)}
    if float(acc[12]) > 0:
        out.update({"dpt_rmse_mm": float(acc[7]) / nd, "dpt_abs_rel": float(acc[8]) / nd,
                    "dpt_d1": float(acc[9]) / nd,
                    # The constant-median reference for the two rows above. Kept
                    # in the jsonl (not the log line) because it is what tells a
                    # reader whether dpt_d1 is signal: on this data a constant
                    # predictor already scores ~0.70.
                    "dpt_base_rmse_mm": float(acc[10]) / nd,
                    "dpt_base_d1": float(acc[11]) / nd,
                    "n_depth_batches": int(acc[12])})
    if float(acc[14]) > 0:
        na = max(1.0, float(acc[17]))
        out.update({"anchor_px": float(acc[13]) / max(1.0, float(acc[14])),
                    "anchor_bin_top1": float(acc[15]) / na,
                    "anchor_cont_top1": float(acc[16]) / na,
                    "n_anchor": int(acc[17])})
    if float(acc[20]) > 0:
        out.update({"cot_a": float(acc[18]) / float(acc[20]),
                    "cot_b": float(acc[19]) / float(acc[20])})
    return out


def probe_verbs(step_mod, loader, dev, spec, out_path, log, max_batches=0):
    """Verb confusion on `loader` (opt-in IW_PROBE_VERB, 2026-10-22, G2 5597:
    holdout verb acc flat at 80% while training batches read 100%).

    Same forward and argmax as run_validation. Writes one npz row per
    verb_mask position: episode, element n, arm, target, prediction, and
    whether elem_mask (the [val] metric's gate) is set there.
    """
    pol = step_mod.policy
    pol.eval()
    rec = {k: [] for k in ("ep", "n", "arm", "y", "p", "em")}
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            ep = batch.get("episode_index")
            eps = (np.full(len(batch["prim_verb_id"]), -1) if ep is None else
                   (ep.cpu().numpy() if torch.is_tensor(ep) else np.asarray(ep)).reshape(-1))
            b = to_device(batch, dev, spec)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _loss, _parts, aux = step_mod(b)
            pr = aux["enc"]["verb_logits"].argmax(-1).cpu().numpy()
            y = b["verb_id"].cpu().numpy()
            vm = b["verb_mask"].cpu().numpy().astype(bool)
            em = b["elem_mask"].cpu().numpy().astype(bool)
            i, n, a = np.nonzero(vm)
            rec["ep"].append(eps[i]); rec["n"].append(n); rec["arm"].append(a)
            rec["y"].append(y[i, n, a]); rec["p"].append(pr[i, n, a]); rec["em"].append(em[i, n, a])
            if bi % 20 == 0:
                log("[probe-verb] batch %d/%d" % (bi, len(loader)))
    out = {k: np.concatenate(v) for k, v in rec.items()}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, **out)
    g = out["em"]
    log("[probe-verb] -> %s  %d positions, elem_mask acc %.1f%%, verb_mask acc %.1f%%"
        % (out_path, len(g), 100 * np.mean(out["y"][g] == out["p"][g]),
           100 * np.mean(out["y"] == out["p"])))


def probe_slots(step_mod, loader, dev, spec, norm, out_path, log, max_batches=0, pnorm=None):
    """Per-slot waypoint error + verb rows (opt-in IW_PROBE_SLOTS, 2026-10-26, G2 5777:
    holdout wp 56 mm / verb 76% while training batches read 11 mm / 99%).

    Same forward and inference path as run_validation (waypoint_error_mm), but keeps
    every waypoint slot: episode, element n, arm, slot s, verb target/pred (+ top-1
    prob), active flag, error of TWO flow samples (different noise) and their spread,
    and `stay` = distance of the target from the current TCP. The spread separates a
    model that is uncertain (multimodal targets) from one that is confidently wrong.
    """
    from imagewam.datasets.lerobot.primitive_action import SLOT_WAYPOINT
    pol = step_mod.policy
    pol.eval()
    # r6 / r6flip: rotation rows of the same slots, in RAW units (the normaliser's
    # invert is applied to all nine dims, not just xyz).  The expert lineage scored
    # TargetNet on exactly these two numbers (`wp_r6` median |d| and the >0.15 "mode
    # error" rate); the primitive policy never reported rotation at all, so a policy
    # could look pinned in mm while its grasp orientation was 90 or 180 deg off.
    keys = ("ep", "n", "arm", "s", "y", "p", "pp", "act", "e1", "e2", "spread", "stay",
            "r6", "r6flip")
    rec = {k: [] for k in keys}
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            ep = batch.get("episode_index")
            eps = (np.full(len(batch["prim_verb_id"]), -1) if ep is None else
                   (ep.cpu().numpy() if torch.is_tensor(ep) else np.asarray(ep)).reshape(-1))
            b = to_device(batch, dev, spec)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _loss, _parts, aux = step_mod(b)
                z1 = step_mod._predict_slots(aux["enc"], b, 4)
                z2 = step_mod._predict_slots(aux["enc"], b, 4)
            enc = aux["enc"]
            prob = torch.softmax(enc["verb_logits"].float(), -1)
            pp, pr = prob.max(-1)
            pp, pr = pp.cpu().numpy(), pr.cpu().numpy()
            y = b["verb_id"].cpu().numpy()
            st = b["slot_type"].cpu().numpy()
            sel = b["slot_mask"].cpu().numpy() & (st == SLOT_WAYPOINT)
            act = b["elem_mask"].cpu().numpy().astype(bool)
            ti = norm.invert(b["slots"].detach().float().cpu().numpy(), st)
            ai = norm.invert(z1.cpu().numpy(), st)
            t, a1 = ti[..., 0:3], ai[..., 0:3]
            a2 = norm.invert(z2.cpu().numpy(), st)[..., 0:3]
            r6 = np.abs(ai[..., 3:9] - ti[..., 3:9]).mean(-1)
            r6f = (r6 > 0.15).astype(np.float32)
            e1 = 1000.0 * np.linalg.norm(a1 - t, axis=-1)
            e2 = 1000.0 * np.linalg.norm(a2 - t, axis=-1)
            sp = 1000.0 * np.linalg.norm(a1 - a2, axis=-1)
            if "proprio" in b:
                prp = b["proprio"].detach().float().cpu().numpy()[:, :t.shape[2], 0:3]
                if pnorm is not None:
                    prp = prp * max(1e-6, pnorm.scale) + pnorm.center
                stay = 1000.0 * np.linalg.norm(t - prp[:, None, :, None, :], axis=-1)
            else:
                stay = np.full(e1.shape, np.nan)
            i, n, a, s = np.nonzero(sel)
            rec["ep"].append(eps[i]); rec["n"].append(n); rec["arm"].append(a); rec["s"].append(s)
            rec["y"].append(y[i, n, a]); rec["p"].append(pr[i, n, a]); rec["pp"].append(pp[i, n, a])
            rec["act"].append(act[i, n, a])
            for k, v in (("e1", e1), ("e2", e2), ("spread", sp), ("stay", stay),
                         ("r6", r6), ("r6flip", r6f)):
                rec[k].append(v[i, n, a, s].astype(np.float32))
            if bi % 20 == 0:
                log("[probe-slots] batch %d/%d" % (bi, len(loader)))
    out = {k: np.concatenate(v) for k, v in rec.items()}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, **out)
    g = out["act"]
    log("[probe-slots] -> %s  %d slots (%d active), active median %.1f mm, spread %.1f mm"
        % (out_path, len(g), int(g.sum()), float(np.median(out["e1"][g])),
           float(np.median(out["spread"][g]))))


def probe_latency(step_mod, loader, dev, spec, out_path, log, n_iter=30, warmup=5, n_steps=4):
    """Deploy-path latency per stage (opt-in IW_PROBE_LATENCY, 2026-10-26, G2 5777).

    The CACHED decoder (primitive_infer.CachedPrimitiveDecoder, what deployment runs)
    on real held-out batches of size 1, weights cast to bf16 like deploy_policy. Stages
    are timed by wrapping the modules the decoder calls, each with a CUDA sync:
    vision (get_image_features), prefix (first LM call), verb steps (every later LM
    call), tower (sample_slots), plus collate/H2D. Run on an otherwise IDLE GPU.
    """
    import json as _json
    import time as _time
    from imagewam.datasets.lerobot.primitive_action import SLOT_SCALAR, SLOT_WAYPOINT
    from imagewam.models.backbones.primitive_infer import CachedPrimitiveDecoder
    pol = step_mod.policy
    pol.eval()
    pol.to(torch.bfloat16)
    if getattr(pol, "slot_gauss", None) is not None:
        pol.slot_gauss.float()
    dec = CachedPrimitiveDecoder(pol, spec)
    vl, lm = dec.vl, dec.vl.language_model
    rec, cur = {}, {}

    def sync():
        torch.cuda.synchronize(dev)

    def wrap(obj, name, key_fn):
        f = getattr(obj, name)

        def g(*a, **k):
            sync(); t0 = _time.perf_counter()
            r = f(*a, **k)
            sync(); cur.setdefault(key_fn(), []).append(_time.perf_counter() - t0)
            return r
        setattr(obj, name, g)

    n_lm = [0]

    def lm_key():
        n_lm[0] += 1
        return "prefix (LM)" if n_lm[0] == 1 else "verb steps (LM)"
    wrap(vl, "get_image_features", lambda: "vision encoder")
    lm_fwd = lm.forward

    def lm_call(*a, **k):
        sync(); t0 = _time.perf_counter()
        r = lm_fwd(*a, **k)
        sync(); cur.setdefault(lm_key(), []).append(_time.perf_counter() - t0)
        return r
    lm.forward = lm_call
    wrap(pol, "sample_slots", lambda: "action tower")
    meta = {}
    it = iter(loader)
    with torch.no_grad():
        for i in range(n_iter + warmup):
            batch = next(it)
            cur.clear(); n_lm[0] = 0
            sync(); t0 = _time.perf_counter()
            lay = batch["prompt"].to(dev)
            pro = batch["prim_proprio"].to(dev).float()
            N, A, S = spec.n_lookahead, 2, spec.s_max
            stype = torch.full((1, N, A, S), SLOT_WAYPOINT, dtype=torch.long, device=dev)
            stype[..., spec.k_waypoints:] = SLOT_SCALAR
            smask = torch.ones(1, N, A, S, dtype=torch.bool, device=dev)
            rdt = batch["recent_dt_index"].to(dev) if "recent_dt_index" in batch else None
            rva = batch["recent_valid"].to(dev) if "recent_valid" in batch else None
            # The TRAINING layout carries the latent-CoT text targets after the verb
            # block; deployment's prompt ends at the verb block, so cut there.
            L = int(lay.verb_positions.max()) + 1
            lmk = dict(lay.lm_kwargs(recent_dt_index=rdt, recent_valid=rva))
            lmk["input_ids"] = lmk["input_ids"][:, :L]
            if lmk.get("attention_mask") is not None:
                lmk["attention_mask"] = lmk["attention_mask"][:, :L]
            am = None if lay.attention_mask is None else lay.attention_mask[:, :L]
            sync(); t_h2d = _time.perf_counter() - t0
            t1 = _time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dec.decode(
                    lm_kwargs=lmk,
                    attention_mask=am, verb_positions=lay.verb_positions,
                    proprio=pro, proprio_positions=lay.proprio_positions,
                    history=batch.get("prim_history"),
                    history_positions=lay.history_positions,
                    recent_dt_index=rdt, recent_valid=rva,
                    recent_spans=getattr(lay, "recent_mask", None), bop=BOP,
                    objective=step_mod.objective, n_steps=n_steps,
                    slot_type=stype, slot_mask=smask)
            sync(); t_dec = _time.perf_counter() - t1
            if i == 0:
                ids = lmk["input_ids"]
                meta = {"prompt_tokens": int(ids.shape[1]),
                        "train_layout_tokens": int(lay.lm_kwargs()["input_ids"].shape[1]),
                        "image_tokens": int((ids == getattr(vl.config, "image_token_id", -1)).sum()),
                        "image_grid_thw": lay.lm_kwargs().get("image_grid_thw").tolist(),
                        "verb_steps": int(lay.verb_positions.numel()), "n_steps": n_steps}
                log("[probe-latency] %s" % meta)
            if i < warmup:
                continue
            row = {k: sum(v) for k, v in cur.items()}
            row["prefix (LM)"] = row.get("prefix (LM)", 0.0)
            row["h2d"] = t_h2d
            row["decode total"] = t_dec
            row["other (embed/rope/glue)"] = t_dec - sum(v for k, v in row.items()
                                                         if k not in ("h2d", "decode total"))
            for k, v in row.items():
                rec.setdefault(k, []).append(v)
    lm.forward = lm_fwd
    res = {k: {"median_ms": 1e3 * float(np.median(v)), "p90_ms": 1e3 * float(np.percentile(v, 90))}
           for k, v in rec.items()}
    res["meta"] = meta
    res["gpu"] = torch.cuda.get_device_name(dev)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    _json.dump(res, open(out_path, "w"), indent=1)
    for k, v in res.items():
        if isinstance(v, dict) and "median_ms" in v:
            log("[probe-latency] %-26s median %7.1f ms  p90 %7.1f ms" % (k, v["median_ms"], v["p90_ms"]))
    log("[probe-latency] -> %s on %s" % (out_path, res["gpu"]))


def dump_deploy_reference(step_mod, loader, dev, spec, out_dir, log, n=8, seed=1234, n_steps=4):
    """HF reference for the vLLM port (opt-in IW_DUMP_REF, 2026-10-26).

    For the first `n` held-out samples, in the DEPLOY layout (prompt rebuilt with cot=None,
    so it ends at the verb block) and deploy numerics (bf16 weights, cached decoder):
    the raw PIL views + instruction, the prompt ids and reserved positions, the encoded
    proprio input, the history ids, the decoded verbs / until / speed, the slots from a
    seeded flow draw, and the INPUT hidden state of every tower layer over the whole
    sequence [prompt incl. BOP, v0 .. v_{n-2}] -- what a vLLM stage 0 must reproduce
    (its aux_hidden_state_layers capture exactly these).
    """
    import pickle
    from imagewam.datasets.lerobot.primitive_action import SLOT_SCALAR, SLOT_WAYPOINT
    from imagewam.models.backbones.primitive_infer import CachedPrimitiveDecoder
    from imagewam.utils.hf_compat import get_rope_index as _rope_index
    pol = step_mod.policy
    pol.eval()
    pol.to(torch.bfloat16)
    if getattr(pol, "slot_gauss", None) is not None:
        pol.slot_gauss.float()
    dec = CachedPrimitiveDecoder(pol, spec)
    vds = loader.dataset
    base_ds = getattr(vds, "dataset", vds)          # Subset -> the dataset
    pb = base_ds.pb
    captured = []
    orig_build = pb.build

    def cap(images, task, device=None, cot=None):
        captured.append((list(images), task))
        return orig_build(images, task, device=device, cot=cot)
    pb.build = cap
    os.makedirs(out_dir, exist_ok=True)
    lm = dec.vl.language_model
    lmap = list(pol.tower.layer_map)
    recs = []
    with torch.no_grad():
        for i in range(n):
            captured.clear()
            s = vds[i]
            imgs, task = captured[-1]
            batch = loader.collate_fn([s])
            lay = orig_build(imgs, task, cot=None).to(dev)
            pro = batch["prim_proprio"].to(dev).float()
            hist = batch.get("prim_history")
            hist = None if hist is None else hist.to(dev)
            N, A, S = spec.n_lookahead, 2, spec.s_max
            stype = torch.full((1, N, A, S), SLOT_WAYPOINT, dtype=torch.long, device=dev)
            stype[..., spec.k_waypoints:] = SLOT_SCALAR
            smask = torch.ones(1, N, A, S, dtype=torch.bool, device=dev)
            gen = torch.Generator(device=dev).manual_seed(seed + i)
            kw = dict(lm_kwargs=lay.lm_kwargs(), attention_mask=lay.attention_mask,
                      verb_positions=lay.verb_positions, proprio=pro,
                      proprio_positions=lay.proprio_positions, history=hist,
                      history_positions=lay.history_positions, bop=BOP,
                      objective=step_mod.objective, n_steps=n_steps,
                      slot_type=stype, slot_mask=smask, generator=gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dec.decode(**kw)
                # full-sequence input hidden states: prompt (BOP at the first verb slot)
                # + the decoded verbs fed back, exactly the decode's token stream
                emb, pos, vmask, deep = dec._embed(
                    lay.lm_kwargs(), lay.attention_mask, pro, lay.proprio_positions,
                    None, None, None, lay.verb_positions, BOP, hist, lay.history_positions)
                vp = lay.verb_positions.reshape(1, -1)
                first = int(vp.min())
                v = out["verb_id"].reshape(1, -1)
                emb = emb.clone()
                for k in range(1, vp.shape[1]):
                    emb[:, first + k] = pol.verb_embed(v[:, k - 1]).to(emb.dtype)
                ds_kw = {"visual_pos_masks": vmask, "deepstack_visual_embeds": deep} if deep else {}
                o = lm(inputs_embeds=emb, position_ids=pos, attention_mask=lay.attention_mask,
                       use_cache=False, output_hidden_states=True, return_dict=True, **ds_kw)
                hs = torch.stack([o.hidden_states[j][0] for j in lmap], 1).to(torch.bfloat16)
                last = o.last_hidden_state[0].to(torch.bfloat16)
            pro_emb = pol.proprio_encoder(pro.to(torch.bfloat16))
            rec = {"task": task, "images": [np.asarray(im.convert("RGB")) if hasattr(im, "convert")
                                            else (im.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                                            for im in imgs],
                   "input_ids": lay.input_ids[0].cpu(), "image_grid_thw": lay.image_grid_thw.cpu(),
                   "verb_positions": lay.verb_positions[0].cpu(),
                   "proprio_positions": lay.proprio_positions[0].cpu(),
                   "history_positions": lay.history_positions[0].cpu(),
                   "latent_positions": pol.latent_positions(lay.verb_positions)[0].cpu()
                   if getattr(pol, "latent_embed", None) is not None else None,
                   "position_ids": pos.cpu(), "proprio": pro[0].cpu(), "proprio_emb": pro_emb[0].float().cpu(),
                   "history": None if hist is None else hist[0].cpu(),
                   "verb_id": out["verb_id"][0].cpu(), "until_id": out["until_id"][0].cpu(),
                   "speed_id": out["speed_id"][0].cpu(), "verb_logits": out["verb_logits"][0].float().cpu(),
                   "slots": out["slots"][0].cpu(), "slot_type": stype[0].cpu(), "seed": seed + i,
                   "layer_map": lmap, "layer_hs": hs.cpu(), "last_hidden": last.cpu(),
                   "pixel_values": lay.pixel_values.cpu(), "bop": BOP,
                   "filler_id": int(lay.slot_token_id)}
            recs.append(rec)
            log("[dump-ref] %d: L=%d verbs %s until %s |hs| %s" % (
                i, lay.input_ids.shape[1], rec["verb_id"].tolist(), rec["until_id"].tolist(),
                tuple(hs.shape)))
    pb.build = orig_build
    with open(os.path.join(out_dir, "ref.pkl"), "wb") as f:
        pickle.dump(recs, f)
    log("[dump-ref] -> %s/ref.pkl (%d samples)" % (out_dir, len(recs)))


def dump_serve_reference(step_mod, loader, dev, spec, out_path, log, n=8, seed=1234, n_steps=4,
                         stride=1):
    """Deploy-server reference WITH the recent-frame buffer (opt-in IW_DUMP_SERVE_REF, 2026-10-28,
    Zerith server scripts/zerith/serve_zerith_primitive.py --selftest).

    Unlike dump_deploy_reference (vLLM port, n_recent 0) this keeps what a robot-side server has to
    rebuild itself: the RAW state row (the server's own build_proprio + body + normaliser must equal
    prim_proprio), the current views AND the recent frames as uint8 with their dt_index / valid, the
    history, and the seeded decode of the training-layout prompt (cot=None, deploy numerics: bf16
    weights, cached decoder, recent dt/valid passed exactly as the RoboTwin deploy policy does).
    Ground-truth slots/verbs are stored too, for a label-error read-out. Held-out samples
    0, stride, 2*stride, ...
    """
    import pickle
    from imagewam.datasets.lerobot.primitive_action import SLOT_SCALAR, SLOT_WAYPOINT
    from imagewam.models.backbones.primitive_infer import CachedPrimitiveDecoder
    pol = step_mod.policy
    pol.eval()
    pol.to(torch.bfloat16)
    if getattr(pol, "slot_gauss", None) is not None:
        pol.slot_gauss.float()
    dec = CachedPrimitiveDecoder(pol, spec)
    vds = loader.dataset
    base_ds = getattr(vds, "dataset", vds)          # Subset -> the dataset
    pb = base_ds.pb
    captured = []
    orig_build = pb.build

    def cap(images, task, device=None, cot=None):
        captured.append((list(images), task))
        return orig_build(images, task, device=device, cot=cot)
    pb.build = cap

    def u8(im):
        if hasattr(im, "convert"):
            return np.asarray(im.convert("RGB"))
        return (im.permute(1, 2, 0).float().cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    recs = []
    with torch.no_grad():
        for i in range(n):
            captured.clear()
            s = vds[i * int(stride)]
            imgs, task = captured[-1]
            ep, fr = int(s["episode_index"]), int(s["frame_index"])
            raw = s.get("state_raw")
            if raw is None:
                raw = base_ds.state_source(ep, fr)
            batch = loader.collate_fn([s])
            n_rec = int(pb.n_recent)
            # the server gets uint8 frames; rebuild the prompt from exactly those so the reference
            # and the server see the same pixels
            imgs8 = [u8(im) for im in imgs]
            from PIL import Image
            lay = orig_build([Image.fromarray(x) for x in imgs8], task, cot=None).to(dev)
            pro = batch["prim_proprio"].to(dev).float()
            hist = batch.get("prim_history")
            hist = None if hist is None else hist.to(dev)
            dt = batch["recent_dt_index"].to(dev) if n_rec else None
            val = batch["recent_valid"].to(dev) if n_rec else None
            N, A, S = spec.n_lookahead, 2, spec.s_max
            stype = torch.full((1, N, A, S), SLOT_WAYPOINT, dtype=torch.long, device=dev)
            stype[..., spec.k_waypoints:] = SLOT_SCALAR
            smask = torch.ones(1, N, A, S, dtype=torch.bool, device=dev)
            gen = torch.Generator(device=dev).manual_seed(seed + i)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = dec.decode(
                    lm_kwargs=lay.lm_kwargs(recent_dt_index=dt, recent_valid=val) if n_rec
                    else lay.lm_kwargs(),
                    attention_mask=lay.attention_mask, verb_positions=lay.verb_positions,
                    proprio=pro, proprio_positions=lay.proprio_positions,
                    recent_dt_index=dt, recent_valid=val, history=hist,
                    history_positions=lay.history_positions,
                    recent_spans=lay.recent_mask if n_rec else None, bop=BOP,
                    objective=step_mod.objective, n_steps=n_steps, slot_type=stype,
                    slot_mask=smask, generator=gen)
            gt = {k[5:]: v[0].cpu() for k, v in batch.items()
                  if k.startswith("prim_") and torch.is_tensor(v)}
            n_cur = len(imgs8) - n_rec
            rec = {"task": task, "episode_index": ep, "frame_index": fr,
                   "state_raw": np.asarray(raw, dtype=np.float32), "views": imgs8[:n_cur],
                   "recent": imgs8[n_cur:],
                   "recent_dt_index": None if dt is None else dt[0].cpu().numpy(),
                   "recent_valid": None if val is None else val[0].cpu().numpy(),
                   "input_ids": lay.input_ids[0].cpu(), "proprio": pro[0].cpu(),
                   "history": None if hist is None else hist[0].cpu(),
                   "verb_id": out["verb_id"][0].cpu(), "until_id": out["until_id"][0].cpu(),
                   "speed_id": out["speed_id"][0].cpu(), "slots": out["slots"][0].float().cpu(),
                   "slot_type": stype[0].cpu(), "seed": seed + i, "n_steps": n_steps,
                   "gt": gt, "bop": BOP}
            recs.append(rec)
            log("[dump-serve-ref] %d: ep %d fr %d L=%d verbs %s gt %s recent dt %s valid %s" % (
                i, ep, fr, lay.input_ids.shape[1], rec["verb_id"].tolist(),
                gt.get("verb_id", torch.zeros(0)).tolist(),
                None if dt is None else dt[0].tolist(), None if val is None else val[0].tolist()))
    pb.build = orig_build
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(recs, f)
    log("[dump-serve-ref] -> %s (%d samples)" % (out_path, len(recs)))


def probe_idle_arm(step_mod, loader, dev, spec, norm, out_path, log):
    """Per-TASK element-0 slot error, IDLE arm vs ACTIVE arm, then return.

    The [val] line scores active arms only (see waypoint_error_mm), so an idle
    arm whose "stay" prediction is off -- the arm the label leaves out, whose
    target is its own current TCP -- is invisible during training. That is what
    looped open_microwave in eval 5190 (idle-arm HOLD 4-7 cm off, |c1| 0.88).
    Per slot: position error in mm against the label, and the predicted 6D
    rotation column norms (a supervised pose decodes to ~1; the deploy guard
    rejects a column outside 1 +- 0.2). Inference path, autocast, eval mode.
    """
    import collections
    from imagewam.datasets.lerobot.primitive_action import SLOT_WAYPOINT
    pol = step_mod.policy
    pol.eval()
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            ep = batch.get("episode_index")
            if ep is None:
                raise SystemExit("IW_PROBE_IDLE: the batch carries no episode_index")
            eps = (ep.cpu().numpy() if torch.is_tensor(ep) else np.asarray(ep)).reshape(-1)
            b = to_device(batch, dev, spec)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _loss, _parts, aux = step_mod(b)
                z = step_mod._predict_slots(aux["enc"], b)
            st = b["slot_type"].cpu().numpy()
            sm = b["slot_mask"].cpu().numpy().astype(bool)
            em = b["elem_mask"].cpu().numpy().astype(bool)
            pa = norm.invert(z.float().cpu().numpy(), st)
            ta = norm.invert(b["slots"].float().cpu().numpy(), st)
            for i in range(pa.shape[0]):
                r = rows[int(eps[i]) // TASK_PERIOD]
                for a in range(2):
                    wk = sm[i, 0, a] & (st[i, 0, a] == SLOT_WAYPOINT)
                    if not wk.any():
                        continue
                    p, t = pa[i, 0, a][wk], ta[i, 0, a][wk]
                    e = 1000.0 * np.linalg.norm(p[:, 0:3] - t[:, 0:3], axis=-1)
                    c1 = np.linalg.norm(p[:, 3:6], axis=-1)
                    c2 = np.linalg.norm(p[:, 6:9], axis=-1)
                    k = "act" if em[i, 0, a] else "idle"
                    r[k + "_mm"].append(float(np.median(e)))
                    r[k + "_c1"].append(float(np.median(c1)))
                    r[k + "_c2"].append(float(np.median(c2)))
                    r[k + "_guard"].append(float(np.mean((np.abs(c1 - 1) > 0.2)
                                                         | (np.abs(c2 - 1) > 0.2))))
            if bi % 20 == 0:
                log("[probe] batch %d/%d" % (bi, len(loader)))

    def q(x, p):
        return round(float(np.percentile(x, p)), 2) if len(x) else None

    out = {}
    for task, r in sorted(rows.items()):
        out[task] = {k: {"n": len(r[k + "_mm"]), "mm_med": q(r[k + "_mm"], 50),
                         "mm_p90": q(r[k + "_mm"], 90), "c1_med": q(r[k + "_c1"], 50),
                         "c2_med": q(r[k + "_c2"], 50),
                         "guard_reject_frac": (round(float(np.mean(r[k + "_guard"])), 3)
                                               if r[k + "_guard"] else None)}
                     for k in ("idle", "act")}
    allr = collections.defaultdict(list)
    for r in rows.values():
        for k, v in r.items():
            allr[k].extend(v)
    out["all"] = {k: {"n": len(allr[k + "_mm"]), "mm_med": q(allr[k + "_mm"], 50),
                      "mm_p90": q(allr[k + "_mm"], 90), "c1_med": q(allr[k + "_c1"], 50),
                      "c2_med": q(allr[k + "_c2"], 50),
                      "guard_reject_frac": (round(float(np.mean(allr[k + "_guard"])), 3)
                                            if allr[k + "_guard"] else None)}
                  for k in ("idle", "act")}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    log("[probe] -> %s" % out_path)
    for task, m in sorted(out.items(), key=lambda kv: -(kv[1]["idle"]["mm_med"] or 0)):
        log("[probe] task %-4s idle n %4d  %7s mm (p90 %7s)  |c1| %5s |c2| %5s  guard %5s   "
            "active n %4d  %7s mm"
            % (task, m["idle"]["n"], m["idle"]["mm_med"], m["idle"]["mm_p90"],
               m["idle"]["c1_med"], m["idle"]["c2_med"], m["idle"]["guard_reject_frac"],
               m["act"]["n"], m["act"]["mm_med"]))


def _anchor_val_str(m):
    """The `anc` clause of a `[val]` line, or "" when no anchor was scored.

    `px` is the continuous head's median pixel error on the 480x640 head view.
    `bin` is the discrete head's top-1 over the 300 merged patch cells; `cont`
    is the continuous head scored the same way, which is the control that says
    whether discretising bought anything. Chance is 1/300 = 0.3%.
    """
    if "anchor_bin_top1" not in m:
        return ""
    return ("  anc %.0fpx  cell bin %s cont %.0f%%"
            % (m["anchor_px"],
               ("%.0f%%" % (100 * m["anchor_bin_top1"])) if m["anchor_bin_top1"] > 0
               else "--",
               100 * m["anchor_cont_top1"]))


def _depth_val_str(m):
    """The `dpt` clause of a `[val]` line, or "" when the branch is off.

    Three numbers: rmse in mm (same axis as `wp_med_mm`), abs_rel, and d1 --
    plus, in parentheses, the same two for a per-sample CONSTANT-median
    predictor on the same patches. The reference is not a result, but without
    it the three are unreadable on this data: the valid-depth range is narrow
    (p5 0.39 m, p95 0.99 m), so a tower that outputs the mean of the scene
    already scores d1 ~0.70 / rmse ~164 mm, and a `d1 0.72` with no reference
    beside it looks like a working depth head. Both appear in
    val_log.jsonl too (`dpt_base_*`), for plotting against the model's.
    """
    if "dpt_d1" not in m:
        return ""
    return ("  dpt %.1fmm rel %.3f d1 %.3f (base %.1fmm/%.3f)"
            % (m["dpt_rmse_mm"], m["dpt_abs_rel"], m["dpt_d1"],
               m["dpt_base_rmse_mm"], m["dpt_base_d1"]))


def _camera_frame_json(args):
    """`spec.camera_frame` for --target-frame, validated against the rest of the
    run. None in the world frame."""
    if args.target_frame == "world":
        if args.cam_rot_aug_deg > 0:
            # Not a no-op: the world targets would stay put while the image turns,
            # and with no extrinsic input the model cannot tell the camera moved.
            raise SystemExit("--cam-rot-aug-deg needs --target-frame cam")
        return None
    if args.embodiment or getattr(args, "stack", "qwen3vl") == "flux2":
        raise SystemExit("--target-frame cam is wired for the RoboTwin aloha-agilex "
                         "head camera on the qwen3vl stack only")
    if args.action_head != "waypoint" or args.relative_targets:
        raise SystemExit("--target-frame cam needs absolute waypoint targets "
                         "(--action-head waypoint, no --relative-targets)")
    if args.cam_rot_aug_deg > 0 and getattr(args, "geo_recon", False):
        raise SystemExit("--cam-rot-aug-deg cannot be combined with --geo-recon "
                         "(its depth/camera targets are for the unrotated camera)")
    from imagewam.control.camera_frame import CameraFrame
    return CameraFrame.from_robotwin_embodiment("aloha-agilex").to_json()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--layer-map", type=int, nargs="+", default=None,
                    help="tower layer map (backbone LLM layer per tower block); default: "
                         "qwen3vl_primitive.default_layer_map(num_hidden_layers), i.e. the "
                         "shipped 28-layer map or the 36-layer one for Qwen3-VL-4B")
    ap.add_argument("--tower-layout", choices=("joint", "xs"), default="joint",
                    help="joint = the shipped tower (one joint-softmax block per layer_map "
                         "entry). xs = design C for hybrid backbones (Qwen3.5): per tap a pure "
                         "cross block, then a slot-only self block; default taps = every "
                         "full-attention layer; queries at the next-token position. See "
                         "docs/qwen35_primitive_tower_design_20260928.md")
    ap.add_argument("--lin-kv", action="store_true",
                    help="hybrid backbones + joint tower: tap linear-attention layers too, via "
                         "policy-owned K/V adapters (TowerConfig.lin_kv); default taps then = "
                         "default_layer_map(num_hidden_layers), like B0")
    # Action-expert size (2026-10-01). Defaults = B0's TowerConfig (~0.2B).
    # head_dim / KV heads are the backbone's, so --tower-heads must be a
    # multiple of its KV heads; --tower-self-every adds slot-only SelfBlocks.
    ap.add_argument("--tower-dim", type=int, default=TowerConfig.dim)
    ap.add_argument("--tower-heads", type=int, default=TowerConfig.num_heads)
    ap.add_argument("--tower-mlp", type=int, default=TowerConfig.mlp_intermediate)
    ap.add_argument("--tower-self-every", type=int, default=0,
                    help="joint tower: a slot-only SelfBlock after every Nth TowerBlock (0 = none)")
    ap.add_argument("--backbone-init", default="", metavar="HF_CKPT_DIR",
                    help="Arm B of the lingbot port: replace the Qwen3-VL backbone weights "
                         "(built from --ckpt) with the VLM half of a LingBot-VLA 2.0 hf_ckpt "
                         "dir; tower/heads/labels unchanged (qwen3vl_primitive.load_lingbot_vlm)")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--labels", default=DATASET + "/primitive_labels_v1")
    ap.add_argument("--K", type=int, default=6,
                    help="waypoint slots per primitive. MUST match the cap the labels "
                         "were built with (v1..v7: 6; v8_dynk24: 24) -- encode_window "
                         "truncates silently past it. Saved into the checkpoint so "
                         "deploy_policy decodes the same number of slots.")
    # ── action-representation ablations ────────────────────────────────────
    # Off by default, in every sense: `waypoint` leaves the tensor shapes, the
    # label path, the loss weights, the policy's own widths and the deploy path
    # byte-for-byte what they were.
    ap.add_argument("--action-head", default="waypoint",
                    choices=("waypoint", "chunk_verb", "chunk_fixed", "window"),
                    help="waypoint = the shipped K-keypose representation. "
                         "chunk_verb = same model, same discrete heads, but the "
                         "continuous target becomes a dense joint-space chunk bounded "
                         "by the verb's frame span (measures what keyposes buy). "
                         "chunk_fixed = no discrete supervision, one fixed-length "
                         "chunk (the pi-0.5-shaped floor). See "
                         "datasets/lerobot/action_chunk.py. window = the fourth cell: "
                         "KEYPOSES fitted to a fixed horizon of --window-h frames, no "
                         "verb, gripper + time per keypose (datasets/lerobot/"
                         "window_action.py); isolates segmentation from representation.")
    ap.add_argument("--window-h", type=int, default=50,
                    help="window head only: horizon in frames from the query frame. 50 = "
                         "chunk_fixed's horizon, so the two fixed-horizon cells share "
                         "the replan cadence. Measured (window50_stats, 2026-09-18): "
                         "5-6 keyposes at the median, p99 18, never the K=24 cap.")
    ap.add_argument("--chunk-horizon", type=int, default=0,
                    help="chunk steps; 0 = the mode's default (16 for chunk_fixed, the "
                         "house action_horizon; 192 for chunk_verb). A CAP, not a "
                         "duration: the target ends and holds at the verb boundary and "
                         "the executor trims that tail back off, so H costs tower "
                         "compute but NOT simulator steps. Measured over 50 tasks "
                         "(68_chunk_length_stats.py), the remaining span from a random "
                         "query frame is p50 26 / p90 107 / max 824 frames, so coverage "
                         "runs 83.4%% at 64, 92.4%% at 128, 97.5%% at 192, 99.0%% at 256 -- "
                         "and 100%% is unreachable at any sane H. Truncation is benign "
                         "(no padding is written, so no fabricated hold is taught); it "
                         "only costs that sample its verb-boundary signal.")
    ap.add_argument("--chunk-stride", type=int, default=1,
                    help="frames per chunk step; 1 = the data's own rate (50 fps here)")
    ap.add_argument("--chunk-dim", type=int, default=7,
                    help="per-arm action width: 6 joints + gripper")
    ap.add_argument("--chunk-pad-weight", type=float, default=1.0,
                    help="what the tail-repeat padding is worth IN REAL ROWS, per "
                         "sample. 1.0 (default) = the whole tail counts as one row, so "
                         "the padding's share of the slot loss is 1/(n_real+1) whatever "
                         "the horizon is. Without this the share is n_pad/H: measured "
                         "over 50 tasks (71_chunk_padding_share.py) that is 67.6%% at "
                         "H=128 and 84.2%% for PLACE, and it GROWS with H -- which would "
                         "make the horizon a loss-shaping knob and chunk_verb (H=128) "
                         "incomparable with chunk_fixed (H=16). 0 masks the tail out "
                         "(not recommended: the emitted tail goes undefined and the "
                         "executor's hold-trim loses its signal); negative restores the "
                         "uniform weight-1-per-row behaviour, to ablate this choice.")
    ap.add_argument("--n-lookahead", type=int, default=0,
                    help="N elements predicted per forward; 0 = the spec default (2), "
                         "or 1 under chunk_fixed, which has no element structure")
    ap.add_argument("--n-history", type=int, default=-1,
                    help="H completed elements shown as context; -1 = the spec default "
                         "(2), or 0 under chunk_fixed, which has no verbs to remember")
    ap.add_argument("--lambda-verb", type=float, default=None,
                    help="override the verb CE weight (default 1.0, or 0 under "
                         "chunk_fixed -- that mode IS 'no discrete head')")
    ap.add_argument("--lambda-speed", type=float, default=None)
    ap.add_argument("--lambda-until", type=float, default=None)

    ap.add_argument("--stats", default=DATASET + "/dataset_stats.json")
    ap.add_argument("--task", type=int, default=23,
                    # -1 selects every task's prefix; see main().
                    help="RoboTwin task block; episodes [task*550, (task+1)*550)")
    ap.add_argument("--task-episodes", type=int, default=550,
                    help="how many of the task's 550 episodes to use. WITHIN a task "
                         "the FIRST 50 are the clean collection and the remaining 500 "
                         "are domain-randomised, so --task-episodes 50 trains the "
                         "clean split -- which is what matches a demo_clean evaluation. "
                         "Training on the mix and scoring on clean is a distribution "
                         "mismatch that nothing reports; it just looks like a worse "
                         "policy.")
    ap.add_argument("--task-offset", type=int, default=0,
                    help="first episode within the task block (50 = the randomised part)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4, help="per rank")
    ap.add_argument("--sample-stride", type=int, default=4,
                    help="keep every Nth frame. Adjacent frames are 20 ms apart at "
                         "50 fps and nearly identical, so a stride costs almost no "
                         "coverage and divides the epoch.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone-lr", type=float, default=2e-5)
    ap.add_argument("--sigma-lr", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ds-grad-clip", type=float, default=0.0,
                    help="DeepSpeed `gradient_clipping` (0 = off, the historical behaviour: under "
                         "the ZeRO launcher --clip is a no-op). RL runs need it: one decision "
                         "with a far-off slot mean gave |g| 9e5 in job 5219.")
    ap.add_argument("--rl-drop-gap", type=float, default=5.0,
                    help="with --rl-recompute-old: decisions whose recomputed pi_old differs "
                         "from the logged deploy log pi by more than this (nats) get advantage "
                         "0 (0 = keep all)")
    ap.add_argument("--rl-consist", type=float, default=0.0,
                    help="weight of the DrAC-style consistency term on the rollout states: "
                         "KL(pi(.|raw) || pi(.|appearance-augmented)) over the executed part of "
                         "each decision, raw side detached. The PPO ratio still reads only the "
                         "raw pixels. 0 = off (no augmented prompt is built)")
    ap.add_argument("--rl-consist-aug", default="c2r", choices=("c2r",),
                    help="appearance preset of the consistency branch")
    ap.add_argument("--rl-consist-p", type=float, default=1.0,
                    help="gate of the consistency branch's augmentation (a closed gate makes "
                         "the term exactly 0 for that decision)")
    ap.add_argument("--rl-consist-probe", type=int, default=0,
                    help="1: log per-term gradient norms (bc / ppo / consistency at unit weight) "
                         "and the ppo-consistency cosine every step; extra backwards, smoke only")
    ap.add_argument("--rl-online", type=int, default=0,
                    help="1: ONLINE RL (imagewam.rl.online). Every rank serves its own model to "
                         "--rl-online-workers RoboTwin workers on its GPU (resident, never "
                         "reloaded), collects one GRPO group (G episodes of one scene) per worker, "
                         "then trains --rl-epochs passes over it and repeats. Needs --init-from "
                         "and --max-steps; the LR is constant after warmup.")
    ap.add_argument("--rl-online-workers", type=int, default=2, help="RoboTwin workers per GPU")
    ap.add_argument("--rl-online-group", type=int, default=8, help="G: episodes per scene")
    ap.add_argument("--rl-online-timeout", type=float, default=60.0,
                    help="minutes; an iteration closes after this even if a worker is late "
                         "(its episode then finishes off-policy and is never read)")
    ap.add_argument("--rl-online-seeds", default="/cluster/scratch/users/xuzhihua/datasets/"
                    "robotwin2_official_clean/robotwin_clean_demo_seeds.json")
    ap.add_argument("--rl-online-task-config", default="demo_clean_large")
    ap.add_argument("--rl-online-tasks", default="", help="comma list (smoke); empty = all")
    ap.add_argument("--rl-online-task-seconds", default="logs/action_space/rl/task_episode_seconds_4923.json",
                    help="per-task seconds/episode for the duration-balanced worker plan ('' = equal)")
    ap.add_argument("--rl-online-slot-scale", type=float, default=3.0)
    ap.add_argument("--rl-online-verb-eps", type=float, default=0.05)
    # online RL v2 (all default off = the 5292 behaviour)
    ap.add_argument("--rl-online-max-replans", type=int, default=40,
                    help="replan cap of the RL rollouts (eval keeps 40)")
    ap.add_argument("--rl-online-stages", type=int, default=0,
                    help="1: record the expert's stage snapshots and log per-decision "
                         "progress phi (imagewam.rl.progress)")
    ap.add_argument("--rl-online-paste-p", type=float, default=0.0,
                    help="per-episode probability of pasting the training plan's distractors "
                         "into the rollout's head view (imagewam.rl.rollout_aug)")
    ap.add_argument("--rl-online-c2r-p", type=float, default=0.0,
                    help="per-episode probability of the c2r appearance draw (after paste)")
    ap.add_argument("--rl-online-paste-plan", default="/cluster/scratch/users/xuzhihua/datasets/"
                    "robotwin2.0/latent_cot_v1/paste_v1/paste_plan.json")
    ap.add_argument("--rl-online-probe", type=int, default=0,
                    help="P > 0: each task's first worker opens every iteration with one "
                         "greedy raw-pixel unlogged episode on fixed demo scene it %% P")
    ap.add_argument("--freeze-backbone", action="store_true")
    # Opt-in LoRA (0 = off, bit-identical to before): the whole VLM is frozen and
    # rank-r adapters on its Linear layers train at --lora-lr. Checkpoints are
    # written MERGED (plain Linear keys), so deploy/eval load them unchanged.
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=0.0, help="0 = rank (scale 1)")
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lora-targets", default="llm,vision",
                    help="comma list of llm (q/k/v/o/gate/up/down) and vision "
                         "(blocks' attn.qkv/attn.proj/mlp.linear_fc1/fc2)")
    ap.add_argument("--recent-hw", type=int, nargs=2, default=[256, 320], metavar=("H", "W"),
                    help="resize of the recent head frames; 256 320 = every earlier run. "
                         "G2's 400x640 head keeps its aspect at 200 320")
    ap.add_argument("--n-recent", type=int, default=3,
                    help="recent head frames shown alongside the current views, "
                         "to make VELOCITY observable. 0 removes them -- a fair "
                         "ablation on a quasi-static task, where nothing in the "
                         "scene moves except the arm the proprio already "
                         "reports, and it saves three images of prompt.")
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="micro-batches per optimiser step; effective batch is "
                         "batch * ranks * grad_accum")
    ap.add_argument("--compute-dtype", choices=("bf16", "fp32"), default="bf16",
                    help="forward/backward precision under DeepSpeed (parameters stay fp32). "
                         "bf16 (default) injects DeepSpeed's torch_autocast section when the "
                         "accelerate config lacks it; fp32 reproduces the pre-2026-09-22 ZeRO-1 "
                         "runs, whose autocast DeepSpeed had silently cancelled")
    ap.add_argument("--param-dtype", choices=("fp32", "bf16"), default="fp32",
                    help="parameter dtype under DeepSpeed. fp32 (default): fp32 params, bf16 "
                         "autocast, fp32 gradient all-reduce -- every run to date. bf16: "
                         "DeepSpeed bf16 mode -- the module is cast to bf16 (no per-matmul "
                         "weight casts, half the parameter/gradient memory, bf16 gradient "
                         "communication) while the ZeRO optimizer keeps FP32 MASTER weights, "
                         "so small updates are not rounded away (the module docstring's "
                         "31.7%% loss applies to casting the policy WITHOUT a master copy). "
                         "Requires a DeepSpeed launcher")
    ap.add_argument("--compile", choices=("off", "layers"), default="off",
                    help="torch.compile. layers = regional compilation of every backbone "
                         "language-model decoder layer (dynamic shapes: prompt + CoT lengths "
                         "vary per batch; identical layers share one compiled graph). Fuses "
                         "the elementwise ops around the matmuls. off (default) = eager")
    ap.add_argument("--lm-attn", choices=("sdpa", "iw_flex"), default="sdpa",
                    help="backbone language-model attention in TRAINING. iw_flex = FlexAttention "
                         "with the latent-CoT bottleneck as a block-sparse mask_mod "
                         "(flex_cot_attention.py; the dense 4D mask forces SDPA's slow kernel). "
                         "sdpa (default) = IW_ATTN as before. Checkpoints are unaffected: "
                         "deployment loads with IW_ATTN (sdpa)")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="trade ~30%% compute for activation memory; needed "
                         "above --batch 4 on an 80 GiB card")
    ap.add_argument("--slot-objective", choices=("gauss", "flow", "l2"), default="gauss")
    # ── the slotq variant (qwen3vl_primitive.SlotQueryConfig): N*T*S_max
    # learnable slot queries IN the prompt (right after the verb block) + a
    # light MLP readout, REPLACING the action tower. The A/B against the
    # shipped tower measures whether final-layer hiddens can carry sub-token
    # spatial detail once the trunk is LoRA-adapted. gauss/l2 only, waypoint
    # labels only; run with --lora-rank for the matched-budget comparison.
    ap.add_argument("--slotq", action="store_true")
    ap.add_argument("--slotq-head-hidden", type=int, default=1024,
                    help="slotq: the readout MLP's hidden width (the readout is a "
                         "width change, not a second decoder)")
    ap.add_argument("--flow-pad-zero", action="store_true",
                    help="flow only: the tower sees noise in EVERY slot and every slot is supervised (pads / the "
                         "absent arm / DONE elements to the label's zeros), i.e. the mask deployment uses. Without "
                         "it the pad tokens are zero at training and noise at inference: the LIBERO v2 flow "
                         "checkpoint scored 0 %% (job 4544) with a normal held-out wp error.")
    ap.add_argument("--k-repeat", type=int, default=8)
    # ── the FLUX.2 (ImageWAM) stack: the same primitive labels, losses and
    # metrics on ImageWAM's FLUX.2 trunk + a primitive action expert. See
    # models/backbones/flux2_primitive.py. Qwen-only flags (--ckpt, --n-recent,
    # depth, anchors, --grad-checkpoint) are ignored under it.
    ap.add_argument("--stack", choices=("qwen3vl", "flux2", "qwen_flux3"), default="qwen3vl")
    # ── --stack qwen_flux3 (docs/qwen_flux2_depth_wam_design_20261022_zh.md): the qwen3vl stack
    # with its ActionTower replaced by FLUX3 Klein (slots as trunk tokens) + a DA3-depth WAM
    # term (--lambda-video). Needs --n-lookahead 1, --slot-objective flow, --param-dtype bf16.
    ap.add_argument("--flux3-model-path",
                    default="/cluster/scratch/users/xuzhihua/models/flux-3-image-klein-base")
    ap.add_argument("--da3-depth-dir",
                    default="/cluster/scratch/users/xuzhihua/datasets/robotwin2.0/da3_depth_clean50")
    ap.add_argument("--align-param-groups", action="store_true",
                    help="split optimiser groups so DeepSpeed's flat buffers keep every weight "
                         "16-byte aligned (fast cuBLAS kernels); numerics unchanged")
    ap.add_argument("--flux3-grad-checkpoint", choices=("on", "off"), default="on",
                    help="activation checkpointing of the FLUX3 trunk blocks (with --grad-checkpoint); "
                         "off trades memory for ~1 forward of FLUX3 compute per step")
    ap.add_argument("--flux2-model-path", default=os.environ.get("FLUX2_MODEL_PATH", ""))
    ap.add_argument("--flux2-ae-path", default=os.environ.get("FLUX2_AE_MODEL_PATH", ""))
    ap.add_argument("--flux2-src", default=os.environ.get("FLUX2_SRC", ""))
    ap.add_argument("--flux2-init-ckpt", default="",
                    help="ImageWAM FLUX.2 checkpoint ({'mot': ...}) whose trunk and action "
                         "DiT blocks initialise this run, e.g. flux2-robotwin-069900.pt")
    ap.add_argument("--flux2-text-cache", default="",
                    help="qwen3_flux2 text cache dir (default <dataset>/flux2_qwen3_cache_4b)")
    ap.add_argument("--flux2-context-len", type=int, default=128)
    ap.add_argument("--lambda-video", type=float, default=0.5,
                    help="weight of the WAM's video (future-frame) loss; 0 = same "
                         "architecture without the world-model objective")
    ap.add_argument("--flux2-infer-steps", type=int, default=4,
                    help="Euler steps of the flow objective's inference path (metrics)")
    ap.add_argument("--flux2-no-t-weight", action="store_true",
                    help="drop FLUX.2's per-sample timestep weight on the slot flow loss")
    ap.add_argument("--proprio-jitter", type=float, default=0.0)
    ap.add_argument("--relative-targets", action="store_true",
                    help="element-0 waypoint xyz as DISPLACEMENTS from the current TCP "
                         "instead of absolute world positions (idle-arm stay = 0). "
                         "Proprio is unchanged. Recorded in the checkpoint spec; the "
                         "executor follows it (abs_targets auto).")
    ap.add_argument("--target-frame", choices=("world", "cam"), default="world",
                    help="frame of the waypoint slots, the proprio TCP pose and the CoT "
                         "delta. cam = the RoboTwin head camera at the observation "
                         "moment (control/camera_frame.py; docs/"
                         "coordinate_frame_convention_20261008_zh.md section 8). Recorded "
                         "in the checkpoint spec with the camera; deploy converts back.")
    ap.add_argument("--cam-rot-aug-deg", type=float, default=0.0,
                    help="max angle of the head-camera ROTATION augmentation (needs "
                         "--target-frame cam): head view, recent frames, anchor and CoT "
                         "pixels go through the exact rotation homography, the metric "
                         "quantities through the turned camera. 0 disables.")
    ap.add_argument("--cam-rot-aug-p", type=float, default=0.5,
                    help="per-sample probability of the camera-rotation augmentation")
    ap.add_argument("--drop-idle", action="store_true",
                    help="remove PAUSE elements (every arm present an idle HOLD with an "
                         "unchanged gripper) from the label plan and from sampling, in "
                         "the training AND validation stores (PrimitiveLabelStore."
                         "drop_idle_elements; flux2-style legacy idle removal). Off = "
                         "every frame sampled, as before.")
    ap.add_argument("--verb-balance", type=float, default=0.0,
                    help="v9: exponent of inverse-frequency weighting on the verb "
                         "cross-entropy (0 = off, 0.5 = inverse square root). Weights "
                         "are computed from the label store after the split filter, "
                         "clipped to [0.2, 5] and normalised to mean 1 over present verbs.")
    ap.add_argument("--photometric", type=float, default=0.0,
                    help="probability of photometrically augmenting an "
                         "observation (brightness/contrast/saturation/hue/gamma "
                         "shared across every view and every recent frame, plus "
                         "per-frame sensor noise). 0 disables. Targets the "
                         "measured clean->randomized gap; nothing geometric, "
                         "because the anchor is a pixel coordinate.")
    ap.add_argument("--appearance-aug", default="", choices=("", "c2r", "c2r_light"),
                    help="appearance-randomization preset from "
                         "imagewam.datasets.transforms.appearance, applied to the "
                         "observation's pixel fields ON TOP of --photometric (leave "
                         "--photometric at its old value to keep the comparison "
                         "single-variable). 'c2r' is the RoboTwin clean-to-random "
                         "recipe: colour jitter at p=0.8, gamma, exposure, colour "
                         "temperature, blur p=0.3, noise, AdaIN p=0.5, FFT p=0.5, and "
                         "NOTHING GEOMETRIC -- no crop, no rotation, because the "
                         "anchor is a pixel coordinate in the raw head frame and the "
                         "CoT carries image-space boxes/points. Enforced at "
                         "construction, not merely documented. Empty disables.")
    ap.add_argument("--data-smoke", type=int, default=0,
                    help="check N samples of the assembled training dataset (labels "
                         "identical with the appearance augmentation on vs off, pixel "
                         "ranges, empty recent slots stay zero, PNG dump to "
                         "<out>/data_smoke) and EXIT before training. 0 = off.")
    ap.add_argument("--appearance-aug-p", type=float, default=-1.0,
                    help="override the preset's block probability (default: the "
                         "preset's own 0.8). -1 keeps the preset value.")
    ap.add_argument("--appearance-aug-ref-h", type=int, default=192,
                    help="the height (px) the preset's PIXEL-space parameters were "
                         "calibrated at; 192 is the RoboTwin head TILE. Blur sigma is "
                         "rescaled to EACH tensor's height (head 480 -> x2.5, wrists "
                         "and recent frames 256 -> x1.33). Noise std is an amplitude "
                         "and is left alone.")
    ap.add_argument("--appearance-aug-noise", default="per_frame",
                    choices=("per_frame", "shared"),
                    help="noise realization drawn per frame (default, matching "
                         "PhotometricSpec: shot noise is temporally uncorrelated) or "
                         "one realization shared across the temporal stack.")
    ap.add_argument("--paste-plan", default="",
                    help="object-paste augmentation plan (scripts/data/"
                         "94_build_robotwin_paste_plan.py). Off when empty. Head view "
                         "and its recent frames only, training only, before photometric.")
    ap.add_argument("--paste-prob", type=float, default=0.5,
                    help="per-sample probability of applying the episode's paste plan")
    ap.add_argument("--latent-cot", default="",
                    help="latent-CoT label file (91_build_latent_cot_labels.py). Adds "
                         "--n-latent learnable queries before the verb block (kept at "
                         "deploy) and a training-only CoT tail decoded through them "
                         "(docs/latent_cot_b0_design_20260928.md). Off when empty.")
    ap.add_argument("--product-sidecar", default="",
                    help="meta/products.jsonl of the data tree (product_store.py, 2026-11-26): task + "
                         "'. product: <name>' and the SKU image as one extra image after the current "
                         "views. Off when empty.")
    ap.add_argument("--sku-root", default="",
                    help="root the sidecar's sku_image paths are relative to (default: the sidecar's "
                         "data tree, i.e. <sidecar>/../..)")
    ap.add_argument("--product-mask", type=float, default=0.2,
                    help="training: probability the product is masked (generic task, blank image)")
    ap.add_argument("--product-img-drop", type=float, default=0.1,
                    help="training: independent probability the SKU image is replaced by the blank")
    ap.add_argument("--sku-size", type=int, default=256, help="SKU image side in pixels")
    ap.add_argument("--n-latent", type=int, default=16,
                    help="latent queries (2 per key x 8 keys = 16)")
    ap.add_argument("--lambda-cot", type=float, default=0.1,
                    help="weight of the CoT CE through the latent bottleneck")
    ap.add_argument("--cot-until-step", type=int, default=0,
                    help="CoT phase-out (cot_schedule.py): supervise the CoT for this many "
                         "optimiser steps, then ramp lambda_cot to 0 over --cot-decay-steps and "
                         "train on actions alone with the CoT tail cut out of the sequence. "
                         "0 (default) = CoT for the whole run, as before")
    ap.add_argument("--cot-decay-steps", type=int, default=0,
                    help="linear ramp of lambda_cot to 0 after --cot-until-step (0 = hard stop)")
    ap.add_argument("--obs-mask-p", type=float, default=0.0,
                    help="CoT-latent bottleneck (training only): per sample, with this "
                         "probability the ACTION path (proprio + verb rows, tower context) "
                         "cannot read the images or the history -- only the instruction, "
                         "proprio and the latents, which still see the images. Needs "
                         "--latent-cot. 0 (default) = off")
    ap.add_argument("--obs-mask-slot-w", type=float, default=1.0,
                    help="weight of the masked samples' slot (mean) term; sigma is "
                         "calibrated on unmasked samples only whenever --obs-mask-p > 0")
    # ---- LingBot-VLA 2.0 align queries (docs/align_query_port_20261014_zh.md) ----
    ap.add_argument("--align-queries", action="store_true",
                    help="add LingBot-VLA 2.0's 16 align query tokens (8 current + 8 future, "
                         "before the latent/verb block, kept at deploy) and their frozen "
                         "teachers: LingBot-Depth on the current and element-end head frame, "
                         "DINO-video on both. Weights: --lambda-al-*")
    ap.add_argument("--align-init",
                    default="/cluster/scratch/users/xuzhihua/models/lingbot-vla-v2-6b",
                    help="copy the 84 released align tensors (query banks, shared task "
                         "projections, heads) from this lingbot-vla-v2 model dir; '' = "
                         "LingBot's own random init (randn banks)")
    ap.add_argument("--lambda-al-depth", type=float, default=0.0,
                    help="current-frame LingBot-Depth feature loss (smooth-L1); set from "
                         "--grad-probe (LingBot: 0.004 against its flow loss)")
    ap.add_argument("--lambda-al-fdepth", type=float, default=0.0,
                    help="element-end-frame LingBot-Depth feature loss (smooth-L1)")
    ap.add_argument("--lambda-al-video", type=float, default=0.0,
                    help="DINO-video loss, current + future (MSE + 0.2 x (1 - cos))")
    ap.add_argument("--cot-weight-b", type=float, default=0.3,
                    help="per-token weight of the decision group (left/right verbs) "
                         "relative to the state group")
    ap.add_argument("--proprio-drop", type=float, default=0.0,
                    help="probability of blanking the WHOLE proprio vector. "
                         "Measured: proprio and the image are redundant for the "
                         "verb (-18.0 and -15.2 points when blanked alone), and "
                         "they only agree because every demonstration succeeds.")
    ap.add_argument("--lambda-anchor", type=float, default=0.0)
    ap.add_argument("--depth-root", default=None, metavar="DIR",
                    help="RobotTwin2.0-Depth root (e.g. "
                         "/cluster/scratch/users/xuzhihua/datasets/RobotTwin2.0-Depth). "
                         "OFF by default: the depth auxiliary branch (see "
                         "docs/primitive_depth_branch_design_20260914.md) is not built "
                         "at all unless this is set -- no extra params, no extra "
                         "compute, no dependency on depth data existing. Uses this "
                         "dataset's OWN RGB frame (not the primitive batch's -- the two "
                         "are not joined, see depth_loader.py), so it costs a second "
                         "backbone forward pass per step.")
    ap.add_argument("--depth-split", default="aloha-agilex_clean_50",
                    help="RobotTwin2.0-Depth split name; clean_50 is the one aligned "
                         "to the official seed.txt (see the dataset's own README) and "
                         "the only one this repo's clean-split training should use")
    ap.add_argument("--depth-camera", default="head_camera")
    ap.add_argument("--depth-batch", type=int, default=0,
                    help="depth samples per step, each its OWN backbone forward pass "
                         "(0 = same as --batch).")
    ap.add_argument("--robotwin-root", default=ROBOTWIN_ROOT,
                    help="third_party/RoboTwin checkout, used only to reconstruct the "
                         "50 task names in the alphabetical order --task indexes into "
                         "(the SAME ordering the primitive labels' episodes_per_task "
                         "convention assumes for its own task blocks)")
    ap.add_argument("--depth-grid", type=int, nargs=2, default=list(DepthTowerConfig().grid_hw),
                    metavar=("ROWS", "COLS"),
                    help="depth target resolution the DepthTower is supervised at -- "
                         "coarse on purpose, this is a training-only auxiliary "
                         "regulariser, not a shipped depth estimator")
    ap.add_argument("--depth-layer-map", type=int, nargs="+", default=list(DEFAULT_DEPTH_LAYER_MAP))
    ap.add_argument("--dataset-source", default="lerobot",
                    choices=("lerobot", "robotwin_hdf5"),
                    help="where FRAMES come from. 'robotwin_hdf5' reads "
                         "RobotTwin2.0-Depth, where RGB, state and DEPTH share one "
                         "file and one frame index -- which is what lets the depth "
                         "branch reuse the action encode instead of paying for a "
                         "second backbone forward on an unrelated image. Requires "
                         "labels built with 06's matching --source")
    ap.add_argument("--hdf5-root", default=None)
    ap.add_argument("--hdf5-split", default="aloha-agilex_clean_50")
    ap.add_argument("--depth-objective", default="direct", choices=("direct", "flow"),
                    help="how the depth tower is supervised. 'direct' (default) regresses "
                         "the standardised patch grid in one forward. 'flow' is the "
                         "original flow-matching recipe, kept only so the change is "
                         "reversible: measured on job 4266 its per-sample loss is "
                         "(depth_error/sigma)^2 with a DIVERGENT E[1/sigma^2], median "
                         "0.0045 against max 1.77, the top 1%% of steps carrying 59%% "
                         "of the term -- straight into the shared backbone")
    ap.add_argument("--depth-stats-samples", type=int, default=256,
                    help="frames sampled once at startup to standardise the depth "
                         "target. Fixed seed, so every rank computes the SAME numbers "
                         "without a collective; they ride in the checkpoint as buffers")
    # ---- feature distillation (VGGT-Omega + DINOv3), docs/distill_* ----
    # A SEPARATE branch from --lambda-depth: that one weights the depth TOWER
    # reconstructing a depth image off layers 0-13 and measured -12.3 pt of
    # RoboTwin success; this one weights two Linears on the FINAL layer against
    # frozen teachers. Never share a number between them.
    ap.add_argument("--lambda-dsem", type=float, default=0.0,
                    help="semantic distillation weight (DINOv3, masked cosine). "
                         "0 = branch absent. GaussianWAM used 0.01 and never "
                         "swept it.")
    ap.add_argument("--lambda-ddepth", type=float, default=0.0,
                    help="geometric distillation weight (VGGT-Omega, masked L1 "
                         "on per-frame standardised depth). 0 = no depth term.")
    ap.add_argument("--distill-sem-dim", type=int, default=64,
                    help="teacher feature dim after PCA. 64 retained 97.7%% of "
                         "DINOv3's variance on these frames (job 4579).")
    ap.add_argument("--distill-conf-keep", type=float, default=0.7,
                    help="keep this FRACTION of tokens per frame by VGGT "
                         "confidence. A fraction, not an absolute tau: VGGT's "
                         "confidence on RoboTwin renders is all at ~1.0, where "
                         "any fixed threshold keeps everything or nothing.")
    ap.add_argument("--distill-pca-frames", type=int, default=64,
                    help="batches used to fit the 1024->sem_dim projection once "
                         "at startup, then frozen into the checkpoint.")
    # ---- Spatial Forcing recipe (docs/distill_arm_review_20260923.md) ----
    ap.add_argument("--distill-recipe", choices=("gw", "sf"), default="gw",
                    help="gw = GaussianWAM's direct row (DINOv3 semantics + VGGT "
                         "depth on the head view; --lambda-dsem/--lambda-ddepth; "
                         "job 4653). sf = Spatial Forcing: cosine-align the image "
                         "tokens at --distill-layer to VGGT-Omega's own final "
                         "aggregator tokens (+ position embedding) on "
                         "--distill-views cameras; --lambda-dalign.")
    ap.add_argument("--distill-layer", type=int, default=None,
                    help="index into hidden_states: k = the INPUT to decoder layer k "
                         "(= output of layer k-1), -1 = the final-norm output. "
                         "Default -1 for gw, 21 for sf (Spatial Forcing's 24/32 "
                         "by depth fraction on the 28-layer Qwen3-VL-2B).")
    ap.add_argument("--distill-views", type=int, default=None,
                    help="current cameras supervised, in prompt order (head, "
                         "left wrist, right wrist). Default 1 for gw (the only "
                         "value it supports), 3 for sf.")
    ap.add_argument("--lambda-dalign", type=float, default=0.0,
                    help="weight of the sf alignment loss (1 - cosine). Spatial "
                         "Forcing's best alpha was 0.5, but against a different "
                         "action loss; set it from the measured gradient share "
                         "(--grad-probe), not by copying.")
    ap.add_argument("--distill-align-hidden", type=int, default=2048,
                    help="hidden width of the sf projector's 2-layer MLP")
    ap.add_argument("--no-distill-pe", action="store_true",
                    help="sf: do NOT add the 2D position embedding to the teacher "
                         "tokens (Spatial Forcing's 'VGGT w/o PE' row)")
    # ---- VGGT geo stream (docs/geo_stream_design_20260926.md) ----
    # An INPUT to the action tower, not a loss: frozen VGGT-Omega tokens as a
    # second set of keys/values, behind per-block gates that start at 0.
    ap.add_argument("--geo-stream", action="store_true",
                    help="give the action tower a gated attention over frozen "
                         "VGGT-Omega tokens of the current views (--vggt-ckpt)")
    ap.add_argument("--geo-views", type=int, default=3,
                    help="current cameras fed to VGGT, in prompt order")
    ap.add_argument("--geo-layers", type=int, nargs="+", default=[4, 11, 17, 23],
                    help="VGGT-Omega aggregator layers read (must be cached by it); "
                         "tower blocks are split into this many contiguous groups")
    ap.add_argument("--geo-mode", choices=("gated", "joint"), default="gated",
                    help="gated: separate softmax + zero-init gate per block (every run "
                         "before 2026-10-04). joint: VGGT K/V appended to the block's own "
                         "softmax next to Qwen's context, no gate")
    ap.add_argument("--geo-gate-init", type=float, nargs=2, default=[0.0, 0.0],
                    metavar=("MEAN", "STD"),
                    help="gated geo stream: per-block gate init ~ N(MEAN, STD) (fixed seed). "
                         "0 0 (default) = the exact zero init of every earlier run")
    ap.add_argument("--geo-run-hw", type=int, nargs=2, default=[240, 320], metavar=("H", "W"),
                    help="size every view is run through VGGT at (multiples of 16); "
                         "240 320 = every earlier run")
    ap.add_argument("--geo-drop", type=float, default=0.0,
                    help="joint geo stream: per-sample probability of masking ALL VGGT keys "
                         "in training, so the branch can be dropped at inference "
                         "(deploy IW_GEO_DROP=1). 0 = off")
    ap.add_argument("--geo-text-blocks", type=int, nargs="*", default=[],
                    help="VGGT READS TEXT: zero-init cross-attention to the policy's text "
                         "tokens (instruction + element-0 verbs) after these GLOBAL aggregator "
                         "blocks (needs --geo-train-vggt). Empty = off")
    ap.add_argument("--geo-train-vggt", action="store_true",
                    help="geo stream: UNFREEZE VGGT-Omega (trained at --geo-vggt-lr, "
                         "stored in the checkpoint as geo_encoder.*)")
    ap.add_argument("--geo-vggt-lr", type=float, default=2e-5,
                    help="learning rate of the unfrozen VGGT (aggregator and heads)")
    ap.add_argument("--geo-recon", action="store_true",
                    help="with --geo-train-vggt: VGGT-Omega's own reconstruction loss "
                         "(camera + depth + point, released config) on its released "
                         "camera/dense heads, against RobotTwin2.0-Depth clean_50 ground "
                         "truth of the current frame")
    ap.add_argument("--lambda-recon", type=float, default=0.0,
                    help="weight of the --geo-recon loss (set from --grad-probe)")
    ap.add_argument("--recon-frame", choices=("current", "verb_end"), default="current",
                    help="--geo-recon target: the current frame (default), or the frame "
                         "where the current element ends (both arms' verbs done) -- VGGT "
                         "then forecasts that frame's depth and cameras from the current views")
    ap.add_argument("--recon-root",
                    default="/cluster/scratch/users/xuzhihua/datasets/RobotTwin2.0-Depth")
    ap.add_argument("--recon-rgb-tol", type=float, default=0.15,
                    help="a depth pixel is supervised only where the hdf5 render and "
                         "the training frame agree to within this (max channel, [0,1])")
    ap.add_argument("--vggt-ckpt",
                    default="/cluster/scratch/users/xuzhihua/models/vggt_omega/"
                            "vggt_omega_1b_256_text.pt")
    ap.add_argument("--vggt-src",
                    default="/cluster/scratch/users/xuzhihua/code/imagewam/"
                            "third_party/vggt-omega")
    ap.add_argument("--dino-dir",
                    default="/cluster/scratch/users/xuzhihua/models/dinov3-vitb16")
    ap.add_argument("--lambda-depth", type=float, default=0.0,
                    help="OFF by default. Whether depth-shaped representation helps "
                         "waypoint/anchor accuracy is an ABLATION (see the design doc's "
                         "staged validation plan), not an assumption.")
    ap.add_argument("--depth-holdout", type=float, default=0.04,
                    help="fraction of each task's depth EPISODES held out of the depth "
                         "branch's training pool and used for the validation metrics. "
                         "4%% = 2 of the 50 clean episodes: the 1%% the primitive labels "
                         "use truncates to zero here and would leave the metric with "
                         "nothing to score. 0 disables the split (the run then trains "
                         "and 'validates' the depth branch on the same episodes -- the "
                         "metrics still print, they just mean fit, not generalisation).")
    ap.add_argument("--depth-holdout-seed", type=int, default=42)
    ap.add_argument("--depth-val-steps", type=int, default=4,
                    help="Euler steps in `sample_depth` for the validation metrics. "
                         "Raise it to check how much of the error is the sampler "
                         "rather than the tower: the flow loss hides that split, the "
                         "metric does not.")
    ap.add_argument("--embodiment", default=None, metavar="CONFIG.JSON",
                    help="configs/embodiments/*.json for a robot that is not "
                         "RoboTwin's aloha-agilex. Supplies the kinematics "
                         "(URDF, tool axis, gripper unit) and the camera keys. "
                         "WITHOUT it the trainer builds ARX-X5 kinematics, "
                         "which on another robot does not fail -- it silently "
                         "computes proprio for the wrong arm.")
    ap.add_argument("--lambda-anchor-bin", type=float, default=0.0,
                    help="weight of the DISCRETE anchor term (AnchorBinHead: a "
                         "softmax over the head view's 15x20 merged patch grid). "
                         "The continuous head is trained on a proxy -- Huber on "
                         "(u/W, v/H) -- whose output `anchor_rope` then rounds to a "
                         "cell anyway, so this head learns the quantity that is "
                         "actually used. Train both and compare: the run logs the "
                         "continuous head's pixel error, the bin head's top-1, and "
                         "the continuous head's top-1 AFTER rounding.")
    ap.add_argument("--anchor-rope", action="store_true",
                    help="place each slot query's mrope at ITS ANCHOR'S PATCH, in "
                         "the same rotary coordinates the image tokens use, so "
                         "attention to the right region is favoured by construction. "
                         "OFF in every run to date, which is also why the origin it "
                         "depends on was never validated -- it is now derived from "
                         "the backbone's own position ids (see _forward_merged).")
    ap.add_argument("--anchor-rope-layers", type=int, default=-1,
                    help="with --anchor-rope: apply the anchored slot RoPE to only the "
                         "first N tower blocks (-1 = all, which is what job 4360 ran). "
                         "The anchored query sits ~116 mrope steps from the proprio "
                         "tokens on the real prompt layout, RoPE attention decays with "
                         "that, and waypoints are ABSOLUTE xyz -- so rope on every "
                         "block cost 8.8x on the waypoint while leaving verb accuracy "
                         "untouched. 4 keeps it on the blocks reading the backbone's "
                         "DeepStack layers and leaves the rest reachable.")
    ap.add_argument("--anchor-bins", action="store_true",
                    help="with --anchor-rope: steer the slot rope with AnchorBinHead's "
                         "argmax cell rather than the continuous head. Training still "
                         "teacher-forces the GROUND-TRUTH anchor; this is the "
                         "inference path, so it only matters once the head is good.")
    ap.add_argument("--out", default="runs/action_space/train_task23")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--val-every", type=int, default=0,
                    help="in-training validation every N optimiser steps on a HELD-OUT "
                         "periodic split (0 = off). 1000 matches --save-every. Costs "
                         "~val-samples/world forward passes per rank (~10 s at 1024/32).")
    ap.add_argument("--val-mode", default="holdout", choices=["holdout", "offset"],
                    help="holdout (default, flux2-style): shuffle the TRAINING episode "
                         "selection with --val-seed and hold out --val-holdout of it, "
                         "removed from training -- works for any split (clean, "
                         "clean+random). offset: a periodic split the run never trains "
                         "on (--val-offset/--val-episodes-per-task), e.g. offset 50 = "
                         "the randomized episodes when training on clean only.")
    ap.add_argument("--val-holdout", type=float, default=0.01,
                    help="holdout fraction of the training episodes (flux2: 0.01)")
    ap.add_argument("--val-seed", type=int, default=42)
    ap.add_argument("--val-offset", type=int, default=50,
                    help="periodic offset of the validation episodes; 50 = the first "
                         "RANDOMIZED episode of each task block (never trained on)")
    ap.add_argument("--val-episodes-per-task", type=int, default=2)
    ap.add_argument("--save-best", type=int, default=1,
                    help="keep a ckpt_best.pt at the lowest held-out waypoint error "
                         "seen so far (0 disables). This is not a nicety: these runs "
                         "OVERFIT -- piper v2's best holdout was step 5500 at 35.3 mm "
                         "while ckpt_final was 37.1 mm, and `--keep-ckpts` had already "
                         "rotated step 5500 off disk, so the only checkpoints left were "
                         "the worst ones. Costs one extra gather+save per improvement, "
                         "which is frequent early and rare later.")
    ap.add_argument("--val-samples", type=int, default=1024,
                    help="fixed random subset of the validation frames (seed 0)")
    ap.add_argument("--save-optimizer", action="store_true",
                    help="also store AdamW moments: exact resume, but the "
                         "save needs ~28 GB of HOST ram in one spike")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--resume", default="")
    # RL on rollout logs (imagewam.rl; docs/rl_primitive_cot_plan_20261012_zh.md, M1)
    ap.add_argument("--init-from", default="",
                    help="start from this checkpoint's WEIGHTS and normalisers at step 0 "
                         "with a fresh schedule (a fine-tune), unlike --resume, which "
                         "continues its step count and LR schedule")
    ap.add_argument("--rl-rollouts", default="",
                    help="comma-separated IW_ROLLOUT_LOG dirs; turns on the RL term")
    ap.add_argument("--rl-rule", default="ppo", choices=("ppo", "bc_succ", "ppo_phi"),
                    help="ppo = clipped PPO with the scene-group advantage (U3); "
                         "bc_succ = BC on the successful rollouts (U0); ppo_phi = clipped PPO "
                         "with the per-decision expert-progress advantage, episode-weighted "
                         "(rollout_dataset.phi_advantages; needs --rl-online-stages)")
    ap.add_argument("--rl-batch", type=int, default=0, help="rollout decisions per rank "
                    "per step (0 = --batch); added to the --batch demo samples")
    ap.add_argument("--rl-coef", type=float, default=1.0)
    ap.add_argument("--rl-clip", type=float, default=0.2)
    ap.add_argument("--rl-replan-cost", type=float, default=0.005)
    ap.add_argument("--rl-epochs", type=float, default=2.0,
                    help="passes over the rollout decisions; sets the step count "
                         "unless --max-steps is given")
    ap.add_argument("--rl-workers", type=int, default=4)
    ap.add_argument("--rl-roundtrip", type=int, default=0,
                    help="score N rollout batches with the --init-from weights, compare "
                         "with the logged behaviour log pi, print the gap and EXIT "
                         "(the hard gate before any RL update; single process)")
    ap.add_argument("--rl-recompute-old", type=int, default=1,
                    help="1: before training, re-score every rollout decision with the "
                         "init weights on THIS trainer's forward (fp32 + autocast) and use "
                         "that as pi_old; the logged values come from bf16 deploy weights, "
                         "whose gap reached 1.7-5 nats in the smoke's tail (sigma 2.6 mm)")
    ap.add_argument("--rl-max-clipfrac", type=float, default=0.3,
                    help="stop the run when the EMA (0.9) of the all-rank RL clip fraction "
                         "exceeds this after 20 steps: the rollouts are spent (0 = off)")
    ap.add_argument("--rl-roundtrip-tol", type=float, default=0.1,
                    help="max median |log pi - logged| (nats) for the round trip to pass")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = run the epochs")
    ap.add_argument("--grad-probe", type=int, default=0,
                    help="measure, over N training batches, the per-layer BACKBONE "
                         "gradient of each loss group (slot / verb heads / dsem / "
                         "ddepth / dalign) and their cosines, then exit without training. "
                         "Single process only; pair with --resume.")
    args = ap.parse_args()

    accelerator = Accelerator(gradient_accumulation_steps=max(1, args.grad_accum))
    rank = accelerator.process_index
    world = accelerator.num_processes
    ddp = world > 1
    dev = accelerator.device
    torch.manual_seed(1234 + rank)
    np.random.seed(1234 + rank)

    depth_loader = None
    depth_loader_val = None
    depth_grid_hw = tuple(args.depth_grid)
    depth_batch = args.depth_batch or args.batch
    depth_rng = np.random.default_rng(1234 + rank + 9973)
    # Validation draws from its own stream so that running val does not shift
    # which depth frames training sees later.
    depth_rng_val = np.random.default_rng(4321 + rank + 9973)
    # `args.task < 0` means "every task's clean split" (see restrict_periodic
    # below) -- passing -1 straight to build_depth_batch would silently index
    # loader.task_names[-1] (Python negative indexing) instead of sampling
    # across every task, so this must resolve to None (== random task per
    # sample) in that case, not the raw arg.
    depth_task_id = None if args.task < 0 else args.task
    # Recorded verbatim into config.json: the branch's effective shape is a
    # function of the split, not just of the flags.
    _hdf5 = args.dataset_source == "robotwin_hdf5"
    # SAME-FRAME mode needs no depth dataset of its own: the frames the policy
    # is already looking at carry their depth. `--depth-root` is then
    # meaningless, so the branch is switched by lambda alone -- one control
    # instead of a root that must agree with a weight.
    depth_on = bool(args.lambda_depth) if _hdf5 else bool(args.depth_root)
    depth_info = {"enabled": depth_on,
                  "coupling": "same_frame" if _hdf5 else "separate_frame"}
    if _hdf5:
        depth_stats = None                  # measured from the reader, below
        if depth_on:
            log("[depth] SAME-FRAME: depth comes from the batch's own frame "
                "(RobotTwin2.0-Depth), so the tower reads the ACTION encode and "
                "there is no second backbone forward. lambda=%.3g objective=%s"
                % (args.lambda_depth, args.depth_objective))
        else:
            log("[depth] branch OFF (--lambda-depth 0)")
    elif args.depth_root:
        # WHICH reader: RobotTwin2.0-Depth keeps RGB and depth together in one
        # HDF5 per (task, episode); a LeRobot dataset that carries its own depth
        # (piper) keeps them in two video files addressed by episode index. The
        # embodiment config is the right switch because it is already the thing
        # that says "this is not RoboTwin" -- and `--depth-root` pointing at the
        # dataset's OWN root is how a caller asks for the second one.
        _piper_depth = bool(args.embodiment) and os.path.isdir(
            os.path.join(args.depth_root, "depths"))

        def _depth_loader(episode_ids=None):
            if _piper_depth:
                from imagewam.datasets.lerobot.piper_depth_loader import PiperDepthLoader
                return PiperDepthLoader(args.depth_root, camera=args.depth_camera,
                                        episode_ids=episode_ids)
            return DepthLoader(args.depth_root, args.robotwin_root,
                               split=args.depth_split, camera=args.depth_camera,
                               episode_ids=episode_ids)

        # Held-out depth episodes, so the val `dpt_*` numbers are a
        # generalisation measure rather than a re-read of what training saw.
        # Both loaders are restricted to their half; with --depth-holdout 0 the
        # val loader IS the training loader and the metrics degrade to fit.
        depth_loader = _depth_loader()
        depth_info.update({"reader": "piper" if _piper_depth else "robotwin",
                           "root": args.depth_root, "split": args.depth_split,
                           "camera": args.depth_camera, "grid_hw": depth_grid_hw,
                           "batch": depth_batch, "lambda": args.lambda_depth,
                           "val_steps": args.depth_val_steps,
                           "task_filter": ("all" if depth_task_id is None else depth_task_id)})
        if args.depth_holdout > 0:
            d_train, d_val = split_episodes(depth_loader,
                                            holdout_frac=args.depth_holdout,
                                            seed=args.depth_holdout_seed)
            depth_loader = _depth_loader(d_train)
            depth_loader_val = _depth_loader(d_val)
            n_tr = sum(len(v) for v in d_train.values())
            n_va = sum(len(v) for v in d_val.values())
            depth_info.update({"holdout_frac": args.depth_holdout,
                               "holdout_seed": args.depth_holdout_seed,
                               "n_train_episodes": n_tr, "n_val_episodes": n_va,
                               "n_tasks_split": len(d_val),
                               "val_episodes": d_val})
            log("[depth] holdout %.3f seed %d: %d training episodes, %d held out "
                "across %d tasks (per task, not global -- episode ids are only "
                "unique within a task)"
                % (args.depth_holdout, args.depth_holdout_seed, n_tr, n_va, len(d_val)))
        else:
            depth_loader_val = depth_loader
            depth_info["holdout_frac"] = 0.0
            log("[depth] holdout OFF (--depth-holdout 0): the val depth metrics "
                "come from the episodes this branch trains on -- fit, not generalisation")
        # Standardisation, measured from the TRAINING half only (a statistic
        # read off the holdout is a leak, however small). Fixed seed and a
        # fixed sample count, so every rank derives bit-identical numbers
        # without a collective -- and they are recorded in config.json so the
        # run is reproducible from the file rather than from this code path.
        depth_stats = _depth_target_stats(depth_loader, depth_task_id,
                                          int(args.depth_stats_samples))
        depth_info.update({"objective": args.depth_objective,
                           "target_mean_m": depth_stats[0],
                           "target_std_m": depth_stats[1],
                           "stats_samples": int(args.depth_stats_samples)})
        log("[depth] target standardisation from %d training frames: mean %.4f m "
            "std %.4f m (the tower is supervised on (d - mean) / std, so lambda "
            "means the same thing on another camera)"
            % (args.depth_stats_samples, depth_stats[0], depth_stats[1]))
        log("[depth] branch ON: root=%s split=%s camera=%s grid=%s batch=%d lambda=%.3g "
            "objective=%s val_steps=%d (own RGB frame, not the primitive batch's -- "
            "see depth_loader.py)"
            % (args.depth_root, args.depth_split, args.depth_camera,
               depth_grid_hw, depth_batch, args.lambda_depth, args.depth_objective,
               args.depth_val_steps))
    else:
        depth_stats = (0.0, 1.0)

    # ── action representation ──────────────────────────────────────────
    # The mode's structural consequences are resolved HERE, once, and then
    # travel in the spec -- into the labels, the policy's widths, the loss
    # weights and the checkpoint. A flag read in three places is a flag that
    # eventually disagrees with itself.
    is_chunk = args.action_head in ("chunk_verb", "chunk_fixed")
    is_window = args.action_head == "window"
    # The two FIXED-HORIZON cells share their structural defaults: one element,
    # no history, discrete heads unsupervised.
    fixed_horizon = args.action_head in ("chunk_fixed", "window")
    # 50 for chunk_fixed: pi-0/pi-0.5's horizon, and at this data's 50 fps it is
    # exactly the 1 s of lookahead they use. (The house `action_horizon` is 16,
    # which is the same number of STEPS at a lower control rate, not the same
    # amount of time.) 192 for chunk_verb: a cap, chosen for coverage alone --
    # 96.8% of segments end before it -- which is only a free choice because the
    # pad weighting makes the horizon loss-neutral. See --chunk-pad-weight.
    chunk_h = args.chunk_horizon or (50 if args.action_head == "chunk_fixed" else 192)
    n_look = args.n_lookahead or (1 if fixed_horizon else PrimitiveSpec().n_lookahead)
    n_hist = (args.n_history if args.n_history >= 0
              else (0 if fixed_horizon else PrimitiveSpec().n_history))
    # Body joints (G2 waist) come from the embodiment config; 0 for every other robot.
    _body_dim = (int(json.load(open(args.embodiment)).get("body", {}).get("dim", 0))
                 if args.embodiment else 0)
    # Parallel tracks (v10 spec 10.1): an embodiment with a "tracks" block puts the waist on its
    # own track (G2: configs/embodiments/g2a_crsB_waist.json); absent = the two arms.
    _tracks = (json.load(open(args.embodiment)).get("tracks") or {}) if args.embodiment else {}
    spec = PrimitiveSpec(k_waypoints=int(args.K), n_lookahead=int(n_look),
                         body_dim=_body_dim,
                         body_in_slots=bool((json.load(open(args.embodiment)).get("body", {}) if args.embodiment else {}).get("in_slots", True)),
                         n_tracks=int(_tracks.get("n", 2)),
                         waist_dim=int(_tracks.get("waist_dim", 0)),
                         phase_sync=bool(_tracks.get("phase_sync", False)),
                         n_history=int(n_hist), action_head=str(args.action_head),
                         chunk_horizon=int(chunk_h), chunk_stride=int(args.chunk_stride),
                         chunk_dim=int(args.chunk_dim),
                         chunk_pad_weight=float(args.chunk_pad_weight),
                         window_h=int(args.window_h),
                         relative_targets=bool(args.relative_targets),
                         target_frame=str(args.target_frame),
                         camera_frame=_camera_frame_json(args))
    spec_json = {"n_lookahead": spec.n_lookahead, "n_history": spec.n_history,
                 "k_waypoints": spec.k_waypoints, "n_scalar_slots": spec.n_scalar_slots,
                 "action_head": spec.action_head, "chunk_horizon": spec.chunk_horizon,
                 "chunk_stride": spec.chunk_stride, "chunk_dim": spec.chunk_dim,
                 "chunk_pad_weight": spec.chunk_pad_weight,
                 "window_h": spec.window_h, "window_tol_m": spec.window_tol_m,
                 "window_deg_per_m": spec.window_deg_per_m,
                 "relative_targets": bool(spec.relative_targets),
                 "target_frame": str(spec.target_frame),
                 "camera_frame": spec.camera_frame,
                 # Verb ids change meaning between vocabularies; deploy reads this back and
                 # PrimitiveSpec refuses a process running a different IW_VERB_VOCAB.
                 "verb_vocab": str(spec.verb_vocab),
                 "body_dim": int(spec.body_dim), "body_in_slots": bool(spec.body_in_slots),
                 "n_tracks": int(spec.n_tracks), "waist_dim": int(spec.waist_dim),
                 "phase_sync": bool(spec.phase_sync)}
    if spec.n_tracks == 3:
        log("[spec] waist track ON: tracks %s, one SLOT_WAIST row of %d dims (%s), verbs %s"
            % (spec.tracks, spec.waist_dim, _tracks.get("waist_param"),
               [v for v in VERBS if v in ("HOLD", "TORSO", "HOME", "DONE")]))
    if spec.is_cam_frame:
        log("[spec] target frame: HEAD CAMERA (waypoints, proprio, CoT delta); camera %s; "
            "rotation augmentation %s"
            % (spec.camera_frame,
               ("up to %.1f deg, p=%.2f" % (args.cam_rot_aug_deg, args.cam_rot_aug_p))
               if args.cam_rot_aug_deg > 0 else "off"))
    if spec.relative_targets:
        log("[spec] waypoint targets RELATIVE to the current TCP (element 0; idle-arm "
            "stay = dp 0; elements 1.. from their own start). Proprio stays absolute.")
    # Defaults matching PrimitiveLossWeights, then the mode, then the flags.
    w_verb = 1.0 if args.lambda_verb is None else float(args.lambda_verb)
    w_until = 0.1 if args.lambda_until is None else float(args.lambda_until)
    w_speed = 1.0 if args.lambda_speed is None else float(args.lambda_speed)
    lam_anchor = float(args.lambda_anchor)
    if fixed_horizon:
        # "No discrete head" is the definition of this arm, so it is applied
        # rather than left to the launcher to remember. The heads still EXIST
        # (same parameter count, same prompt layout, so the comparison is not
        # also a model-size comparison) -- they are simply unsupervised, and
        # their verb slots degenerate into the learned action queries a pi-0
        # action expert uses. Explicit --lambda-* still wins.
        if args.lambda_verb is None:
            w_verb = 0.0
        if args.lambda_until is None:
            w_until = 0.0
        if args.lambda_speed is None:
            w_speed = 0.0
        lam_anchor = 0.0 if args.lambda_anchor == 0.0 else float(args.lambda_anchor)
    if is_window:
        log("[ablate] action_head=window  H=%d frames (%.2f s at 50 fps) K cap %d  "
            "fit tol %.1f mm / %.0f deg/m  slot_dim %d (xyz r6 g tau)  N=%d H_hist=%d"
            % (spec.window_h, spec.window_h / 50.0, spec.k_waypoints,
               spec.window_tol_m * 1000, spec.window_deg_per_m, spec.slot_dim,
               spec.n_lookahead, spec.n_history))
        log("[ablate] loss weights: slot 1.0 verb %.2f until %.2f speed %.2f anchor %.2f"
            % (w_verb, w_until, w_speed, lam_anchor))
        log("[ablate] proprio is TCP-only here (as for waypoints): the head emits "
            "Cartesian keyposes and the executor solves IK per row.")
    if is_chunk:
        log("[ablate] action_head=%s  H=%d stride=%d (%.2f s lookahead at %s) dim=%d  "
            "N=%d H_hist=%d"
            % (spec.action_head, spec.chunk_horizon, spec.chunk_stride,
               spec.chunk_horizon * spec.chunk_stride / 50.0, "50 fps", spec.chunk_dim,
               spec.n_lookahead, spec.n_history))
        log("[ablate] loss weights: slot 1.0 verb %.2f until %.2f speed %.2f anchor %.2f"
            % (w_verb, w_until, w_speed, lam_anchor))
        log("[ablate] pad weight %.3g rows: the tail-repeat padding is %s. Unweighted "
            "it would be %.0f%% of the slot loss at this horizon (median span 28 "
            "steps over 50 tasks), and that share grows with H."
            % (args.chunk_pad_weight,
               ("worth one real row in total" if args.chunk_pad_weight == 1.0 else
                "masked out" if args.chunk_pad_weight == 0 else
                "uniform, 1.0 per row (unweighted)" if args.chunk_pad_weight < 0 else
                "worth %.3g real rows in total" % args.chunk_pad_weight),
               100.0 * max(0, spec.chunk_horizon - 28) / spec.chunk_horizon))
        log("[ablate] proprio carries RAW JOINT ANGLES in this mode (16 dims/arm, not "
            "10): a joint-space head with a TCP-only state would have to solve IK "
            "blind, which would handicap the baseline and bias the ablation. See "
            "control/proprio.py F_JOINTS.")
    # episodes_per_task BEFORE restrict(), on purpose: the speed class is
    # canonicalised from the median over every episode of a (task, arm, step,
    # verb) group, and restricting first would compute that median from the 50
    # clean episodes instead of all 550.
    act_src = RawActionSource(args.dataset) if is_chunk else None
    # `window` reads raw states at sample time; its FK (`store.kin`) is
    # attached below once the kinematics exist, before anything samples.
    win_src = None
    if is_window:
        from imagewam.datasets.lerobot.primitive_video_dataset import RawStateSource
        win_src = RawStateSource(args.dataset)
    store = PrimitiveLabelStore(args.labels, spec,
                                episodes_per_task=(None if args.embodiment
                                                   else TASK_PERIOD),
                                action_source=act_src, state_source=win_src)
    n_all = len(store)
    if args.embodiment:
        # A label set built for another robot IS the training selection --
        # there is no clean/randomized split to carve out of it, and its
        # episodes are not in equal-size task blocks, so neither the periodic
        # prefix below nor the task range applies. The held-out split comes
        # from --val-mode holdout, which is a seeded shuffle and needs no
        # knowledge of the episode layout.
        ep_filter = None
        log("[data] embodiment run: all %d episodes, %.0f fps (holdout split "
            "handles validation)" % (n_all, store.fps))
    elif args.dataset_source == "robotwin_hdf5":
        # This tree has its own global index (task_idx * episodes_per_task),
        # NOT RoboTwin's 550-episode period, and the label set already IS the
        # clean selection -- there is no clean/randomized block to carve out.
        # Reusing TASK_PERIOD here would silently select the wrong episodes.
        ep_filter = None
        ids = sorted(int(e) for e in store.by_episode)
        per = (max(ids) // 50 + 1) and 50          # clean_50: 50 per task
        if args.task >= 0:
            lo, hi = args.task * per, (args.task + 1) * per
            store.restrict(lo, hi)
            log("[data] hdf5 task %d -> episodes %d..%d (%d of %d kept), %.0f fps"
                % (args.task, lo, hi - 1, len(store), n_all, store.fps))
        else:
            log("[data] hdf5: all %d episodes (period %d), %.0f fps"
                % (n_all, per, store.fps))
    elif args.task < 0:
        # EVERY task's clean split. RoboTwin 2.0 is grouped by task with period
        # 550 and the first 50 of each block are the clean ones, so this is a
        # periodic prefix rather than a range -- the same selector
        # configs/data/robotwin_clean.yaml uses, so the split matches what the
        # flux2 and sensenova-u1 runs trained on.
        keep = args.task_episodes
        ep_filter = {"mode": "periodic_prefix", "period": TASK_PERIOD,
                     "keep_first": keep, "offset": args.task_offset}
        store.restrict_periodic(TASK_PERIOD, keep, args.task_offset)
        log("[data] ALL tasks, first %d episodes of each (%d of %d kept), %.0f fps"
            % (keep, len(store), n_all, store.fps))
    else:
        lo = args.task * TASK_PERIOD + args.task_offset
        hi = min((args.task + 1) * TASK_PERIOD, lo + args.task_episodes)
        ep_filter = {"mode": "range", "start": lo, "end": hi}
        store.restrict(lo, hi)
        log("[data] task %d -> episodes %d..%d (%d of %d kept), %.0f fps"
            % (args.task, lo, hi - 1, len(store), n_all, store.fps))

    # flux2-style held-out split: a seeded shuffle of the TRAINING selection,
    # last --val-holdout of it held out and REMOVED from training (same rule
    # as base_lerobot_dataset's val_set_proportion, seed 42, 1%).
    val_ids = train_ids = None
    if args.val_every and args.val_mode == "holdout":
        ids = sorted(int(e) for e in store.by_episode)
        rng = np.random.default_rng(args.val_seed)
        # STRATIFIED BY TASK when the labels carry one. An unstratified shuffle
        # is not merely suboptimal here, it goes BLIND to whole tasks: piper's
        # seed-42 draw at 0.02 gave 5 `mouse` + 4 `cable` + ZERO `trash`, and
        # trash is 22% of the data and the longest-horizon task in the set (19
        # primitives per episode against 8.7 for mouse). Every validation
        # number ever read off that run was silent about a fifth of the corpus.
        # Raising the fraction only improves the odds; stratifying fixes it.
        by_task = {}
        for e in ids:
            by_task.setdefault(int(store.task_of_episode.get(int(e), -1)), []).append(e)
        if len(by_task) > 1:
            val_ids = []
            for t in sorted(by_task):
                g = list(by_task[t])
                rng.shuffle(g)
                # at least one per task: a task with no held-out episode is the
                # exact failure this replaces.
                k = max(1, int(round(len(g) * args.val_holdout)))
                val_ids.extend(g[:k])
            val_ids = sorted(val_ids)
            train_ids = sorted(set(ids) - set(val_ids))
        else:
            rng.shuffle(ids)
            split = int(len(ids) * (1.0 - args.val_holdout))
            split = min(split, len(ids) - 1) if len(ids) > 1 else len(ids)
            train_ids, val_ids = sorted(ids[:split]), sorted(ids[split:])
        store.restrict_episodes(train_ids)
        ep_filter = {"mode": "episodes", "episode_indices": train_ids}
        log("[val] holdout %.3f seed %d%s: %d training episodes, %d held out (%s...)"
            % (args.val_holdout, args.val_seed,
               " STRATIFIED over %d tasks" % len(by_task) if len(by_task) > 1 else "",
               len(train_ids), len(val_ids), val_ids[:6]))
        if len(by_task) > 1:
            vs = set(val_ids)
            log("[val] per task (held out / total): %s"
                % {int(t): "%d/%d" % (len([e for e in g if e in vs]), len(g))
                   for t, g in sorted(by_task.items())})

    if args.drop_idle:
        # After the split, before anything counts verbs or fits the normaliser.
        _di = store.drop_idle_elements()
        log("[data] --drop-idle: %d pause elements removed from the plan, %d frames "
            "(%.1f%%) excluded from sampling; per task %s"
            % (_di["elements"], _di["frames"], 100 * _di["frame_share"], _di["by_task"]))
    from imagewam.control import build_kinematics
    from imagewam.control.primitive_executor import build_kinematics_from_config
    from imagewam.datasets.lerobot.primitive_batch import (
        build_primitive_dataset, primitive_collate,
    )
    from imagewam.datasets.lerobot.recent_buffer import RecentBufferSpec
    from imagewam.datasets.lerobot.transforms.photometric import PhotometricSpec

    photo = PhotometricSpec(p=args.photometric) if args.photometric > 0 else None
    if photo is not None:
        log("[data] photometric augmentation p=%.2f (one draw per observation, "
            "shared across views and recent frames)" % args.photometric)

    appearance = build_primitive_appearance(
        args.appearance_aug, frame_h=int(spec.frame_hw[0]), p=args.appearance_aug_p,
        ref_h=int(args.appearance_aug_ref_h), noise=args.appearance_aug_noise)
    if appearance is not None:
        cfg = appearance.config()
        log("[data] appearance augmentation preset=%s p=%.2f on top of photometric; "
            "geometry-free (no crop/rotate/resize), so anchor / CoT image-space "
            "fields / depth-K-E targets stay valid; blur sigma quoted at h=%d and rescaled "
            "per tensor height (head %d -> x%.2f); noise %s"
            % (args.appearance_aug, cfg["p"], int(args.appearance_aug_ref_h),
               int(spec.frame_hw[0]), float(spec.frame_hw[0]) / float(args.appearance_aug_ref_h),
               args.appearance_aug_noise))
        log("[data]   blur=%s adain=%s fft=%s gaussian_noise=%s color_jitter=%s "
            "gamma=%s exposure=%s color_temperature=%s"
            % (cfg.get("blur"), cfg.get("adain"), cfg.get("fft"),
               cfg.get("gaussian_noise"), cfg.get("color_jitter"), cfg.get("gamma"),
               cfg.get("exposure"), cfg.get("color_temperature")))

    flux2 = args.stack == "flux2"
    qf3 = args.stack == "qwen_flux3"
    if qf3:
        _bad = [what for what, bad in (
            ("--n-lookahead 1", spec.n_lookahead != 1),
            ("--slot-objective flow", args.slot_objective != "flow"),
            ("--param-dtype bf16", args.param_dtype != "bf16"),
            ("no --geo-stream", bool(args.geo_stream)),
            ("no --align-queries", bool(args.align_queries)),
            ("no --depth-root", bool(args.depth_root)),
            ("no --anchor-rope", bool(args.anchor_rope)),
            ("no --obs-mask-p", float(args.obs_mask_p) > 0)) if bad]
        if _bad:
            raise SystemExit("--stack qwen_flux3 needs %s" % ", ".join(_bad))
    if args.slotq:
        # slotq replaces the tower with in-sequence queries, so everything that
        # feeds or feeds off the tower is out of scope for this arm.  Raise at
        # startup, not in the first forward: each of these would otherwise run
        # as a silently-degraded or crashing combination.
        _bad = [what for what, bad in (
            ("--stack qwen3vl", flux2 or qf3),
            ("--slot-objective gauss or l2", args.slot_objective == "flow"),
            ("--action-head waypoint", str(args.action_head) != "waypoint"),
            ("no --geo-stream", bool(args.geo_stream)),
            ("no --anchor-rope", bool(args.anchor_rope)),
            ("no --anchor-bins / --lambda-anchor-bin",
             bool(args.anchor_bins) or float(args.lambda_anchor_bin) > 0),
            ("no --latent-cot", bool(args.latent_cot)),
            ("no --align-queries", bool(args.align_queries)),
            ("no --obs-mask-p", float(args.obs_mask_p) > 0)) if bad]
        if _bad:
            raise SystemExit("--slotq needs %s" % ", ".join(_bad))
    n_lat = int(args.n_latent) if args.latent_cot else 0
    if n_lat and flux2:
        raise SystemExit("--latent-cot is wired for the qwen3vl stack only")
    align_on = bool(args.align_queries)
    align_cfg = None
    if align_on:
        if flux2:
            raise SystemExit("--align-queries is wired for the qwen3vl stack only")
        if not args.n_recent:
            raise SystemExit("--align-queries reads the element-end frame through the "
                             "recent buffer's decoder: --n-recent must be > 0")
        if (not args.grad_probe and not (args.lambda_al_depth or args.lambda_al_fdepth
                                         or args.lambda_al_video)):
            raise SystemExit("--align-queries with every --lambda-al-* at 0 builds the "
                             "teachers and trains nothing with them; set the weights "
                             "(from --grad-probe)")
        from imagewam.models.backbones.align_queries import AlignQueryConfig
        align_cfg = AlignQueryConfig()
    n_align = align_cfg.n_tokens if align_cfg is not None else 0
    proc = pb = None
    flux2_text_cache = None
    if flux2:
        if _hdf5 or args.embodiment:
            raise SystemExit("--stack flux2 is wired for the RoboTwin LeRobot tree only "
                             "(no robotwin_hdf5 source, no --embodiment) for now")
        flux2_text_cache = args.flux2_text_cache or os.path.join(args.dataset, "flux2_qwen3_cache_4b")
        log("[stack] flux2: ImageWAM FLUX.2 trunk + primitive action expert. WAM target = "
            "the frame at the END of the window's first element; no recent-frame buffer; "
            "text cache %s; lambda_video %.3g" % (flux2_text_cache, args.lambda_video))
    else:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(args.ckpt, trust_remote_code=True)
        # n_history EXPLICITLY: it defaults to PrimitiveSpec().n_history (2), which
        # is wrong the moment a run sets its own -- chunk_fixed uses 0. The prompt
        # reserves H*2 positions and the store writes an H-long tensor into them, so
        # a disagreement surfaces as a scatter shape error, which is at least loud.
        pb = PromptBuilder(proc, n_lookahead=spec.n_lookahead, n_recent=args.n_recent,
                           n_history=spec.n_history, n_latent=n_lat,
                           cot_weights=(1.0, float(args.cot_weight_b)), n_align=n_align,
                           n_proprio=spec.n_tracks, n_tracks=spec.n_tracks,
                           n_slotq=(int(spec.n_lookahead) * int(spec.n_tracks)
                                    * int(spec.s_max) if args.slotq else 0))
    cot_store = None
    if n_lat:
        from imagewam.datasets.lerobot.latent_cot import CotLabelStore
        cot_store = CotLabelStore(args.latent_cot)
        log("[cot] latent CoT ON: %d latents (A %d / B %d), lambda %.3g, B weight %.2g, "
            "labels for %d episodes from %s"
            % (n_lat, n_lat * 6 // 8, n_lat * 2 // 8, args.lambda_cot, args.cot_weight_b,
               len(cot_store), args.latent_cot))
    product_store = None
    if args.product_sidecar:
        from imagewam.datasets.lerobot.product_store import ProductStore
        product_store = ProductStore(args.product_sidecar, root=args.sku_root or None, mask=args.product_mask,
                                     img_drop=args.product_img_drop, size=args.sku_size)
        log("[product] ON: %d episodes, %d named, %d with SKU image; mask %.2f, img drop %.2f, size %d (%s)"
            % (len(product_store), product_store.n_named, product_store.n_image, args.product_mask,
               args.product_img_drop, args.sku_size, args.product_sidecar))
    paste = None
    if args.paste_plan:
        from imagewam.datasets.lerobot.transforms.robotwin_paste import RoboTwinPaste
        paste = RoboTwinPaste(args.paste_plan, prob=args.paste_prob)
        log("[paste] ON: plan for %d episodes, p=%.2f per sample, cut-outs %s"
            % (len(paste), args.paste_prob, paste.cutout_dir))

    emb = json.load(open(args.embodiment)) if args.embodiment else None
    kin = (build_kinematics_from_config(args.embodiment) if emb
           else build_kinematics())
    # An embodiment may keep the proprio/body row in its own parquet column
    # (G2: `observation.state_iw` = the 14 pose-state columns + 5 waist joints;
    # `observation.state` stays 14 wide for the base dataset's fixed shape_meta).
    emb_state_src = None
    if emb and emb.get("data", {}).get("state_column"):
        from imagewam.datasets.lerobot.primitive_video_dataset import RawStateSource
        emb_state_src = RawStateSource(args.dataset, column=str(emb["data"]["state_column"]))
        log("[data] proprio/body row from column %s (body_dim %d)"
            % (emb["data"]["state_column"], spec.body_dim))
    elif spec.body_dim:
        raise SystemExit("spec.body_dim=%d needs the embodiment's data.state_column" % spec.body_dim)
    if is_window:
        store.kin = kin
    cam_kw = ({} if not emb else
              {"camera_keys": tuple(emb["cameras"]["order"])})
    if emb and emb["cameras"].get("decode_hw"):
        # Per-embodiment decode sizes (LIBERO is 256x256; the RoboTwin defaults
        # of 480x640 / 256x320 would stretch it 1:1 -> 3:4 for nothing).
        dh = emb["cameras"]["decode_hw"]
        cam_kw["head_hw"] = tuple(int(x) for x in dh["head"])
        cam_kw["wrist_hw"] = tuple(int(x) for x in dh["wrist"])
    # The recent-frame buffer is NOT part of shape_meta -- it reads its camera
    # by name on a separate path (`RecentBuffer.load`), so changing the dataset's
    # camera keys leaves it pointed at RoboTwin's `cam_high` and every sample
    # dies on a video file that does not exist. Head camera = order[0].
    recent_cam = (None if not emb
                  else "observation.images.%s" % emb["cameras"]["order"][0])
    def _recent():
        if not args.n_recent:
            return None
        _rhw = tuple(int(x) for x in args.recent_hw)
        return (RecentBufferSpec(n_frames=args.n_recent, camera=recent_cam, resize_hw=_rhw)
                if recent_cam else RecentBufferSpec(n_frames=args.n_recent, resize_hw=_rhw))
    if emb:
        log("[data] embodiment %s | tool %.5f m along %s | gripper /%.0f | cameras %s"
            % (emb["name"], kin.tool_len, emb["tool"].get("tool_axis", "x"),
               kin.grip_scale, cam_kw["camera_keys"]))

    # After the holdout split, `train_ids` is the training selection; without
    # one the store itself is. Either way the HDF5 reader wants the explicit
    # list, because its indices are its own.
    train_ep_ids = (train_ids if train_ids is not None
                    else sorted(int(e) for e in store.by_episode))

    def _hdf5_base(ep_ids, training):
        """A RobotTwin2.0-Depth reader for an explicit episode list.

        Explicit, not `ep_filter`: that dict speaks the LeRobot base dataset's
        filter language (periodic_prefix / range / episodes), and this tree has
        its own global index. Resolving it here keeps the two vocabularies from
        being silently mixed.
        """
        from imagewam.datasets.lerobot.robotwin_depth_dataset import (
            build_robotwin_depth_dataset,
        )
        return build_robotwin_depth_dataset(
            args.hdf5_root, args.hdf5_split, training=training, num_frames=5,
            episode_index_filter=ep_ids, sample_index_stride=args.sample_stride,
            with_depth=depth_on, depth_grid_hw=depth_grid_hw)

    # Needed HERE, before the datasets are built, because the teachers' input
    # is a dataset-level opt-in (`keep_head_rgb`) and not something the
    # training loop can add later.
    distill_on = (bool(args.lambda_dsem) or bool(args.lambda_ddepth)
                  or bool(args.lambda_dalign))
    if args.distill_recipe == "sf":
        if args.lambda_dsem or args.lambda_ddepth:
            raise SystemExit("--distill-recipe sf trains the alignment term only; "
                             "drop --lambda-dsem/--lambda-ddepth (they belong to gw)")
        if not args.lambda_dalign:
            raise SystemExit("--distill-recipe sf needs --lambda-dalign > 0")
    elif args.lambda_dalign:
        raise SystemExit("--lambda-dalign is the sf recipe's weight; pass "
                         "--distill-recipe sf")
    distill_layer = (args.distill_layer if args.distill_layer is not None
                     else (21 if args.distill_recipe == "sf" else -1))
    distill_views = (args.distill_views if args.distill_views is not None
                     else (3 if args.distill_recipe == "sf" else 1))
    # WHICH input the teachers need is a dataset-construction opt-in: the head
    # view for gw, every supervised camera for sf.
    keep_head = distill_on and args.distill_recipe == "gw"
    keep_views = distill_views if (distill_on and args.distill_recipe == "sf") else 0
    if args.geo_stream:
        if flux2:
            raise SystemExit("--geo-stream is built for the qwen3vl stack only")
        if keep_views and keep_views != args.geo_views:
            raise SystemExit("--geo-views %d and the sf recipe's %d views would need two "
                             "different view tensors" % (args.geo_views, keep_views))
        keep_views = int(args.geo_views)
    if (args.geo_train_vggt or args.geo_recon) and not args.geo_stream:
        raise SystemExit("--geo-train-vggt / --geo-recon need --geo-stream")
    if args.geo_drop and args.geo_mode != "joint":
        raise SystemExit("--geo-drop is for --geo-mode joint")
    if args.geo_text_blocks and not args.geo_train_vggt:
        raise SystemExit("--geo-text-blocks trains adapters inside VGGT: add --geo-train-vggt")
    if args.recon_frame != "current" and not args.geo_recon:
        raise SystemExit("--recon-frame %s without --geo-recon does nothing" % args.recon_frame)
    if args.geo_recon and not args.geo_train_vggt:
        raise SystemExit("--geo-recon trains VGGT's heads and aggregator: add --geo-train-vggt")
    if args.geo_recon and float(args.lambda_recon) <= 0 and not args.grad_probe:
        raise SystemExit("--geo-recon with --lambda-recon 0 builds the heads and trains "
                         "nothing with them; set the weight (from --grad-probe)")
    if args.geo_recon and _hdf5:
        raise SystemExit("--geo-recon reads its targets for LEROBOT frames; the hdf5 "
                         "source is not wired")
    recon_targets = None
    if args.geo_recon:
        from imagewam.datasets.robotwin_recon_targets import RoboTwinReconTargets
        recon_targets = RoboTwinReconTargets(args.recon_root, n_views=int(args.geo_views),
                                             rgb_tol=float(args.recon_rgb_tol))
        log("[recon] targets: %s (%d tasks), lerobot ep t*550+k -> hdf5 episode lex[k]; "
            "rgb agreement tol %.2f; target frame: %s" % (args.recon_root, len(recon_targets.tasks),
                                                           args.recon_rgb_tol, args.recon_frame))

    hdf5_train = _hdf5_base(train_ep_ids, True) if _hdf5 else None
    if flux2:
        from imagewam.datasets.lerobot.flux2_primitive_dataset import (
            build_flux2_primitive_dataset,
        )
        ds = build_flux2_primitive_dataset(
            args.dataset, store, spec=spec, kin=kin, qwen_text_cache_dir=flux2_text_cache,
            qwen_context_len=args.flux2_context_len, training=True, stats_path=args.stats,
            proprio_jitter_m=args.proprio_jitter, proprio_drop=args.proprio_drop,
            photometric=photo, episode_index_filter=ep_filter,
            val_set_proportion=(0.0 if val_ids is not None else 0.01),
            sample_index_stride=args.sample_stride)
        if appearance is not None:
            # Refused rather than passed through: on this path the observation is
            # the WAM's condition/target image PAIR, and the subclass applies its
            # own `wam_photometric` to both frames afterwards ("so the generation
            # target is never a photometric step away from its condition").  That
            # is a real design decision about the target frame -- the same one the
            # RoboTwin C2R protocol answers with "shared by both frames" -- and it
            # has not been made or verified for this stack.
            raise SystemExit(
                "--appearance-aug is wired for the default primitive stack only. The "
                "--stack flux2 path has its own photometric convention over the "
                "condition/target pair; wire and verify it there before enabling."
            )
    else:
        ds = build_primitive_dataset(
            args.dataset, store, spec=spec, kin=kin,
            **({} if _hdf5 else cam_kw),
            base=hdf5_train, state_source=(hdf5_train if _hdf5 else emb_state_src),
            recent=_recent(),
            training=True, num_frames=5,
            stats_path=args.stats, proprio_jitter_m=args.proprio_jitter,
            proprio_drop=args.proprio_drop, photometric=photo,
            appearance_augmentation=appearance,
            **({} if _hdf5 else dict(
                episode_index_filter=ep_filter,
                # build_base_dataset silently holds out val_set_proportion=0.01 of
                # the filtered episodes on its own (seeded); with an explicit
                # holdout the split must be single-sourced, so switch that off.
                val_set_proportion=(0.0 if val_ids is not None else 0.01),
                sample_index_stride=args.sample_stride)))
    ds.pb = pb
    ds.cot_store = cot_store
    ds.product_store = product_store
    ds.paste = paste
    if qf3:
        from imagewam.datasets.lerobot.da3_depth_cache import Da3DepthCache
        ds.depth_cache = Da3DepthCache(args.da3_depth_dir)
    init_blob = None
    if args.init_from:
        # With --resume as well (a requeued fine-tune), the weights come from the
        # resume checkpoint and only the normalisers from here.
        init_blob = torch.load(args.init_from, map_location="cpu", weights_only=False)
        # The normalisers ARE part of the policy: rollout slots were sampled in the
        # checkpoint's normalised space, and the demo half must be supervised in the
        # same one. A refit on this run's data would be close, not equal.
        from imagewam.datasets.lerobot.primitive_action import SlotNormalizer
        from imagewam.control.proprio import ProprioNormalizer
        _fit = ds.norm.to_json()
        ds.norm = SlotNormalizer.from_json(init_blob["normalizer"])
        if init_blob.get("proprio_normalizer") is not None:
            ds.proprio_norm = ProprioNormalizer.from_json(init_blob["proprio_normalizer"])
        log("[init] normalisers from %s (this run's own fit %s the checkpoint's)"
            % (args.init_from, "MATCHES" if _fit == init_blob["normalizer"] else "differs from"))
    ds.cam_rot_aug_deg = float(args.cam_rot_aug_deg)
    ds.cam_rot_aug_p = float(args.cam_rot_aug_p)
    # Setting `pb` is what makes the dataset drop its decoded views, so the
    # teachers' opt-in belongs on the next line, not anywhere further away.
    ds.keep_head_rgb = keep_head
    ds.keep_views_rgb = keep_views
    ds.views_rgb_hw = tuple(int(x) for x in args.geo_run_hw)
    ds.keep_align_rgb = align_on
    ds.recon_targets = recon_targets
    ds.recon_frame = str(args.recon_frame)
    log("[data] %d samples (stride %d), %d ranks x batch %d = %d/step"
        % (len(ds), args.sample_stride, world, args.batch, world * args.batch))
    if int(getattr(args, "data_smoke", 0) or 0) > 0:
        # Opt-in, rank 0 only, and it EXITS: a data check, not a training run.
        if rank == 0:
            ok = run_data_smoke(ds, int(args.data_smoke),
                                os.path.join(args.out, "data_smoke"), log)
        else:
            ok = True
        raise SystemExit(0 if ok else 3)

    if align_on and rank == 0:
        # The align teachers' input, checked on real samples before step 1: the
        # element-end frame (frames ahead, clip fps) and the current/future pair
        # as the teachers will see it, saved for eyes (<out>/align_frames).
        _ar = np.random.default_rng(0)
        _rows, _ahead = [], []
        for _i in _ar.choice(len(ds), size=min(8, len(ds)), replace=False):
            _s = ds[int(_i)]
            _ahead.append(int(_s["align_tf"]) - int(_s["frame_index"]))
            _rows.append(torch.cat(list(_s["align_rgb"]), dim=-1))     # [3, 224, 448]
        _d = os.path.join(args.out, "align_frames")
        os.makedirs(_d, exist_ok=True)
        from PIL import Image as _Im
        _Im.fromarray(torch.cat(_rows, dim=-2).permute(1, 2, 0).numpy()).save(
            os.path.join(_d, "current_future.png"))
        log("[align] element-end frames ahead on 8 samples: %s (fps %.1f); pairs -> %s"
            % (_ahead, float(ds.recent.fps), _d))

    sampler = (torch.utils.data.distributed.DistributedSampler(ds, shuffle=True, drop_last=True)
               if ddp else None)
    # Use_Deterministic=1: fix the loader's generator and seed each worker's
    # torch/numpy/random RNGs (product masking and appearance augmentation draw
    # from the global torch RNG in the workers).
    use_det = os.environ.get("Use_Deterministic", "").strip().lower() in (
        "1", "true", "yes", "on")
    dl_generator, worker_init_fn = None, None
    if use_det:
        data_seed = int(os.environ.get("IW_DATA_SEED", "1234"))

        def worker_init_fn(wid):
            s = data_seed + rank + 7919 * int(wid)
            random.seed(s)
            np.random.seed(s % (2 ** 32))
            torch.manual_seed(s)

        dl_generator = torch.Generator().manual_seed(data_seed + rank)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch, sampler=sampler, shuffle=sampler is None,
        num_workers=args.workers, collate_fn=primitive_collate, drop_last=True,
        pin_memory=True, persistent_workers=bool(args.workers),
        prefetch_factor=2 if args.workers else None,
        generator=dl_generator, worker_init_fn=worker_init_fn)
    # OPTIMISER steps, not loader iterations: with accumulation the two differ,
    # and the LR schedule is built from this. Getting it wrong would run the
    # cosine decay grad_accum times too fast and end at lr 0 a quarter of the
    # way through.
    steps_per_epoch = len(loader) // max(1, args.grad_accum)
    total = args.max_steps or steps_per_epoch * args.epochs
    # `accelerate`'s OWN accumulation factor is printed next to the arg, not
    # instead of it: `args.grad_accum` is what sizes `steps_per_epoch`, while
    # `accelerator.gradient_accumulation_steps` is what actually decides how
    # often `accelerator.sync_gradients` is True -- i.e. how often `step` (and
    # only `step`) advances. When the two disagree the run takes fewer
    # optimiser steps than the schedule is built for, and since `sched.step()`
    # is called every iteration, the LR races ahead of `step` by exactly that
    # ratio (observed: 32x on 32 ranks, and the cosine then ends inside epoch
    # 0). Job 4102 and job 4130 both died this way.
    log("[data] %d steps/epoch, %d total  (effective batch %d = %d x %d ranks x %d accum; "
        "accelerate accum=%s)"
        % (steps_per_epoch, total, args.batch * world * args.grad_accum,
           args.batch, world, args.grad_accum,
           getattr(accelerator, "gradient_accumulation_steps", "?")))

    # In-training validation on a HELD-OUT periodic split (v9, 2026-09-14):
    # the trainer used to log only training-batch metrics, and two 6-hour runs
    # went by without a single held-out number. The split shares the fitted
    # normalisers with the training set (they are what the checkpoint saves).
    val_loader = None
    if args.val_every:
        vstore = PrimitiveLabelStore(args.labels, spec,
                                     episodes_per_task=(None if args.embodiment
                                                        else TASK_PERIOD),
                                     action_source=act_src, state_source=win_src,
                                     kin=(kin if is_window else None))
        if val_ids is not None:
            vstore.restrict_episodes(val_ids)
            vfilter = {"mode": "episodes", "episode_indices": list(val_ids)}
        elif _hdf5:
            # No periodic fallback here: this tree's episodes are not laid out
            # in RoboTwin's 550-blocks, so `restrict_periodic` would select a
            # different set than it names. --val-mode holdout is the only
            # supported split for this source.
            raise SystemExit("--dataset-source robotwin_hdf5 needs --val-mode holdout "
                             "(the periodic split assumes RoboTwin's 550-episode "
                             "blocks, which this tree does not have)")
        else:
            vstore.restrict_periodic(TASK_PERIOD, args.val_episodes_per_task, args.val_offset)
            vfilter = {"mode": "periodic_prefix", "period": TASK_PERIOD,
                       "keep_first": args.val_episodes_per_task, "offset": args.val_offset}
        if args.drop_idle:
            _vdi = vstore.drop_idle_elements()
            log("[val] --drop-idle: %d pause elements, %d frames excluded"
                % (_vdi["elements"], _vdi["frames"]))
        hdf5_val = _hdf5_base(sorted(int(e) for e in vstore.by_episode), False) if _hdf5 else None
        if flux2:
            vds = build_flux2_primitive_dataset(
                args.dataset, vstore, spec=spec, kin=kin, qwen_text_cache_dir=flux2_text_cache,
                qwen_context_len=args.flux2_context_len, training=False, stats_path=args.stats,
                normalizer=ds.norm, proprio_norm=ds.proprio_norm, photometric=None,
                episode_index_filter=vfilter, val_set_proportion=0.0,
                sample_index_stride=args.sample_stride)
        else:
            vds = build_primitive_dataset(
                args.dataset, vstore, spec=spec, kin=kin,
                **({} if _hdf5 else cam_kw),
                base=hdf5_val, state_source=(hdf5_val if _hdf5 else emb_state_src),
                recent=_recent(),
                training=False, num_frames=5, stats_path=args.stats,
                normalizer=ds.norm, proprio_norm=ds.proprio_norm, photometric=None,
                **({} if _hdf5 else dict(
                    episode_index_filter=vfilter,
                    # training=False would otherwise keep only the base dataset's
                    # own 1% tail of THIS list (1 episode of 25) -- the split is
                    # ours here.
                    val_set_proportion=0.0,
                    sample_index_stride=args.sample_stride)))
        vds.pb = pb
        if qf3:
            from imagewam.datasets.lerobot.da3_depth_cache import Da3DepthCache
            vds.depth_cache = Da3DepthCache(args.da3_depth_dir)
        vds.cot_store = cot_store          # held-out CoT CE; never pasted
        vds.product_store = product_store  # held-out: no mask / drop (training=False)
        vds.keep_head_rgb = keep_head
        vds.keep_views_rgb = keep_views
        vds.views_rgb_hw = tuple(int(x) for x in args.geo_run_hw)
        vds.keep_align_rgb = align_on
        vds.recon_targets = recon_targets
        vds.recon_frame = str(args.recon_frame)
        vidx = np.arange(len(vds))
        if len(vidx) > args.val_samples:
            vidx = np.sort(np.random.default_rng(0).choice(len(vidx), args.val_samples, replace=False))
        vsub = torch.utils.data.Subset(vds, vidx.tolist())
        # NO explicit DistributedSampler.
        #
        # `accelerator.prepare(val_loader)` already shards a loader across
        # processes, so adding one here shards it TWICE and the held-out metric
        # is computed on a fraction of the frames it says it is using. Measured
        # on the same config (1024 frames, 25 episodes, 4 nodes): job 3829 under
        # plain DDP reported 2364 verbs, job 4187 under Accelerate reported 294
        # -- exactly 8x fewer, with the log line still claiming 1024 frames.
        # The metric stays unbiased (a random subset), it just gets much
        # noisier than the run thinks, which is the worst kind of quiet.
        val_loader = torch.utils.data.DataLoader(
            vsub, batch_size=args.batch, shuffle=False, num_workers=2,
            collate_fn=primitive_collate, drop_last=False)
        log("[val] wp = ACTIVE-arm waypoint slots only. The idle arm's \"stay\" "
            "slots (target = its CURRENT TCP, ~1 mm, no perception needed) were "
            "folded in before 2026-09-15; on piper they are 51% of all "
            "supervised slots and made the number ~2x optimistic (21.8 vs "
            "30.8 mm). Do not compare wp across that date.")
        log("[val] every %d steps: %d held-out frames from %d episodes (%s)"
            % (args.val_every, len(vsub), len(vstore),
               ("holdout %.3f of the training selection, seed %d" % (args.val_holdout, args.val_seed))
               if val_ids is not None else
               ("periodic offset %d, %d per task" % (args.val_offset, args.val_episodes_per_task))))

    if _hdf5 and depth_on:
        # Measured from the TRAINING reader, i.e. after the holdout split, so a
        # statistic cannot be read off held-out episodes. Same fixed seed on
        # every rank -> bit-identical numbers with no collective.
        depth_stats = hdf5_train.depth_stats(int(args.depth_stats_samples))
        depth_info.update({"objective": args.depth_objective,
                           "target_mean_m": depth_stats[0],
                           "target_std_m": depth_stats[1],
                           "stats_samples": int(args.depth_stats_samples)})
        log("[depth] target standardisation from %d training frames: mean %.4f m "
            "std %.4f m" % (args.depth_stats_samples, depth_stats[0], depth_stats[1]))
    # `distill_on` was already computed above the dataset build -- the teachers'
    # input has to be opted into at dataset construction time.
    globals()["WANT_HEAD_RGB"] = keep_head
    globals()["WANT_VIEWS_RGB"] = bool(keep_views)
    globals()["WANT_RECON"] = recon_targets is not None
    globals()["WANT_ALIGN"] = align_on
    distill_cfg = None
    if distill_on:
        distill_cfg = DistillConfig(sem_dim=int(args.distill_sem_dim),
                                    lambda_sem=float(args.lambda_dsem),
                                    lambda_depth=float(args.lambda_ddepth),
                                    conf_keep=float(args.distill_conf_keep),
                                    recipe=args.distill_recipe,
                                    layer=int(distill_layer),
                                    views=int(distill_views),
                                    lambda_align=float(args.lambda_dalign),
                                    align_hidden=int(args.distill_align_hidden),
                                    align_pe=not args.no_distill_pe)
        if args.distill_recipe == "gw":
            log("[distill] ON recipe gw  sem %.4g (DINOv3 -> %d dim)  depth %.4g "
                "(VGGT-Omega)  conf_keep %.2f  grid %s  layer %d  views %d"
                % (args.lambda_dsem, args.distill_sem_dim, args.lambda_ddepth,
                   args.distill_conf_keep, tuple(distill_cfg.grid_hw),
                   distill_layer, distill_views))
        else:
            log("[distill] ON recipe sf  align %.4g  layer %d (hidden_states index: "
                "the INPUT to decoder layer %d)  views %d  pe %s  grid %s  "
                "projector BN + MLP(%d)"
                % (args.lambda_dalign, distill_layer, distill_layer, distill_views,
                   not args.no_distill_pe, tuple(distill_cfg.grid_hw),
                   args.distill_align_hidden))
    else:
        log("[distill] branch OFF (--lambda-dsem 0 --lambda-ddepth 0)")
    depth_cfg = (DepthTowerConfig(layer_map=tuple(args.depth_layer_map),
                                  grid_hw=tuple(args.depth_grid),
                                  objective=args.depth_objective,
                                  target_mean=depth_stats[0], target_std=depth_stats[1])
                 if (depth_loader is not None or (_hdf5 and depth_on)) else None)
    # fp32 parameters; the forward runs under autocast. See the module docstring.
    # `spec=spec` is what sizes SlotIO / slot_gauss / ProprioEncoder for the
    # chunk modes; on a waypoint run it resolves to the same 9 and 10 as before.
    # The discrete anchor head only when something will use it: its loss
    # (--lambda-anchor-bin) or the bin-steered slot RoPE (--anchor-bins).
    # The anchor ablation found no waypoint benefit, so the default run
    # carries no such head and its checkpoints no such tensors.
    tower_cfg = None
    if flux2:
        from imagewam.models.backbones.flux2_primitive import build_flux2_primitive_policy
        for _k in ("flux2_model_path", "flux2_ae_path"):
            if not getattr(args, _k):
                raise SystemExit("--stack flux2 needs --%s (or the FLUX2_* variables of "
                                 ".env.local)" % _k.replace("_", "-"))
        pol = build_flux2_primitive_policy(
            spec, flux2_model_path=args.flux2_model_path, ae_model_path=args.flux2_ae_path,
            flux2_src_path=args.flux2_src or None, qwen_context_len=args.flux2_context_len,
            init_ckpt=args.flux2_init_ckpt or None, device=str(dev),
            lambda_video=args.lambda_video, log=log)
        # "backbone" = the pretrained trunk (+ its proprio token), at --backbone-lr;
        # the fresh action expert and heads take --lr.
        backbone_params = (list(pol.wam.video_expert.parameters())
                           + list(pol.wam.proprio_encoder.parameters()))
    else:
        slotq_cfg = None
        if args.slotq:
            # The tower is REPLACED by in-sequence slot queries; tower_cfg stays
            # None so the layer-map sweep below (and its log line) never runs.
            from imagewam.models.backbones.qwen3vl_primitive import SlotQueryConfig
            slotq_cfg = SlotQueryConfig(head_hidden=int(args.slotq_head_hidden))
            _n_sq = int(spec.n_lookahead) * int(spec.n_tracks) * int(spec.s_max)
            log("[slotq] ON: %d in-sequence slot queries (N=%d x T=%d x S=%d) right "
                "after the verb block, readout head_hidden=%d; action tower ABSENT "
                "-- this arm measures whether final-layer hiddens carry the "
                "sub-token spatial detail the tower taps shallow layers for"
                % (_n_sq, spec.n_lookahead, spec.n_tracks, spec.s_max,
                   args.slotq_head_hidden))
        if not args.slotq:
            if args.layer_map:
                lmap = tuple(int(i) for i in args.layer_map)
            else:
                from transformers import AutoConfig
                from imagewam.models.backbones.qwen3vl_primitive import (
                    default_layer_map, full_attention_layers)
                _cfg = AutoConfig.from_pretrained(args.ckpt, trust_remote_code=True)
                _tc = getattr(_cfg, "text_config", _cfg)
                _n = int(getattr(_tc, "num_hidden_layers"))
                if args.tower_layout == "xs" or (not args.lin_kv and full_attention_layers(_tc)
                                                  != list(range(_n))):
                    lmap = tuple(full_attention_layers(_tc))
                else:
                    lmap = tuple(default_layer_map(_n))
                log("[tower] backbone has %d LLM layers -> layer map %s (%s)"
                    % (_n, list(lmap), args.tower_layout))
            if args.tower_layout == "xs" and args.anchor_rope:
                raise SystemExit("--anchor-rope is not used by --tower-layout xs (design C)")
            if args.lin_kv and args.tower_layout != "joint":
                raise SystemExit("--lin-kv is for --tower-layout joint")
            tower_cfg = TowerConfig(layer_map=lmap,
                                    rope_layers=int(args.anchor_rope_layers),
                                    anchor_bin=bool(float(args.lambda_anchor_bin) > 0
                                                    or args.anchor_bins),
                                    block_layout=args.tower_layout,
                                    query_pos=("next" if args.tower_layout == "xs" else "zero"),
                                    lin_kv=bool(args.lin_kv),
                                    dim=int(args.tower_dim), num_heads=int(args.tower_heads),
                                    mlp_intermediate=int(args.tower_mlp),
                                    self_every=int(args.tower_self_every))
            if qf3:
                # FLUX3 replaces the tower; a 1-block stub keeps `pol.tower.*` readers valid
                # (frozen and never called, see qwen_flux3_primitive.attach_flux3)
                import dataclasses as _dc
                from imagewam.models.backbones.qwen_flux3_primitive import STUB_TOWER
                tower_cfg = _dc.replace(tower_cfg, layer_map=(int(lmap[0]),), **STUB_TOWER)
        geo_cfg = None
        if args.geo_stream:
            from imagewam.models.backbones.qwen3vl_primitive import GeoStreamConfig
            geo_cfg = GeoStreamConfig(views=int(args.geo_views),
                                      vggt_layers=tuple(int(x) for x in args.geo_layers),
                                      train_vggt=bool(args.geo_train_vggt),
                                      mode=str(args.geo_mode),
                                      text_blocks=tuple(int(x) for x in args.geo_text_blocks),
                                      drop=float(args.geo_drop),
                                      run_hw=tuple(int(x) for x in args.geo_run_hw),
                                      gate_init_mean=float(args.geo_gate_init[0]),
                                      gate_init_std=float(args.geo_gate_init[1]))
        pol = build_policy(args.ckpt, tower_cfg,
                           dtype=torch.float32, depth_tower_cfg=depth_cfg,
                           distill_cfg=distill_cfg,
                           spec=spec, geo_cfg=geo_cfg, n_latent=n_lat,
                           align_cfg=align_cfg, slotq_cfg=slotq_cfg).to(dev)
        if align_cfg is not None:
            if args.align_init:
                pol.align_q.load_lingbot(args.align_init, log=log)
            log("[align] ON: %d query tokens before the %s block, %.1fM params (init %s); "
                "lambdas depth %g fdepth %g video %g; future frame = element end"
                % (pol.n_align, "latent" if n_lat else "verb",
                   sum(p.numel() for p in pol.align_q.parameters()) / 1e6,
                   args.align_init or "random", args.lambda_al_depth,
                   args.lambda_al_fdepth, args.lambda_al_video))
        if args.lm_attn == "iw_flex":
            if flux2:
                raise SystemExit("--lm-attn iw_flex is wired for the Qwen3-VL stack only")
            log("[attn] language model -> %s (vision tower unchanged)" % pol.use_flex_attention())
        elif n_lat:
            _impl = getattr(getattr(pol.lm, "config", None), "_attn_implementation", None)
            if _impl not in ("sdpa", "eager"):
                raise SystemExit("--latent-cot needs IW_ATTN=sdpa (or eager), got %r: "
                                 "flash-attention-2 ignores the 4D bottleneck mask" % _impl)
        if geo_cfg is not None:
            from imagewam.models.backbones.geo_encoder import GeoEncoder
            pol.attach_geo_encoder(GeoEncoder(
                args.vggt_ckpt, args.vggt_src, layers=geo_cfg.vggt_layers,
                run_hw=geo_cfg.run_hw, device=str(dev), log=log,
                trainable=bool(args.geo_train_vggt), heads=bool(args.geo_recon),
                grad_checkpoint=bool(args.grad_checkpoint),
                text_dim=(int(pol.verb_embed.embedding_dim) if geo_cfg.text_blocks else 0),
                text_blocks=geo_cfg.text_blocks))
            log("[geo] ON  mode %s  drop %.2f  views %d  VGGT layers %s -> tower blocks %s  "
                "(%.1fM params)" % (pol.geo.mode, pol.geo.drop, geo_cfg.views,
                                    list(geo_cfg.vggt_layers),
                                    pol.geo.block_layer,
                                    sum(p.numel() for p in pol.geo.parameters()) / 1e6))
            # joint mode: per-block attention mass on the VGGT keys, logged as
            # the analogue of the gated arm's |gate| readout.
            pol.geo.record_mass = pol.geo.mode == "joint"
        if args.backbone_init:
            # Before init_verb_embeddings: the verb table is seeded from the
            # backbone's word embeddings, which must already be lingbot's.
            from imagewam.models.backbones.qwen3vl_primitive import load_lingbot_vlm
            load_lingbot_vlm(pol.lm, args.backbone_init, log=log)
        pol.init_verb_embeddings(getattr(proc, "tokenizer", proc), VERBS)
        if n_lat:
            from imagewam.datasets.lerobot.latent_cot import latent_seed_words
            pol.init_latent_embeddings(getattr(proc, "tokenizer", proc),
                                       latent_seed_words(n_lat))
        backbone_params = list(pol.lm.parameters())
        if qf3:
            from imagewam.control.proprio import PROPRIO_DIM_PER_ARM
            from imagewam.datasets.lerobot.primitive_action import SLOT_DIM
            from imagewam.models.backbones.qwen_flux3_primitive import Flux3SlotHead, attach_flux3
            _f3 = Flux3SlotHead.from_pretrained(
                args.flux3_model_path, slot_dim=SLOT_DIM,
                verb_dim=int(pol.verb_embed.embedding_dim), proprio_dim=2 * PROPRIO_DIM_PER_ARM,
                device=dev, grad_checkpoint=bool(args.grad_checkpoint)
                and args.flux3_grad_checkpoint == "on")
            attach_flux3(pol, _f3)
            log("[qwen_flux3] FLUX3 %s: trunk %.2fB (full train), new %.1fM (vis_in/proprio_in/"
                "verb_in/arm_emb); tower stub frozen; lambda_video %g; DA3 depth %s"
                % (args.flux3_model_path, sum(p.numel() for p in _f3.trunk.parameters()) / 1e9,
                   sum(p.numel() for n, p in _f3.named_parameters() if not n.startswith("trunk."))
                   / 1e6, args.lambda_video, args.da3_depth_dir))
    if args.freeze_backbone:
        for p in backbone_params:
            p.requires_grad_(False)
    if not flux2 and not args.n_recent:
        # With no recent frames `_add_recent_dt` never runs, so this embedding
        # receives no gradient -- and DDP with find_unused_parameters=False
        # raises on the SECOND iteration ('did not receive grad ... index 786'),
        # which reads like a bug in the model rather than the ablation working
        # as specified. Freeze it: it encodes the gap between frames that are
        # not there.
        pol.dt_embed.weight.requires_grad_(False)
        log("[ablate] n_recent=0: dt embedding frozen (nothing to time-stamp)")
    rl_on = bool(args.rl_rollouts) or bool(args.rl_online)
    if rl_on:
        if flux2 or args.slot_objective != "gauss":
            raise SystemExit("--rl-rollouts is wired for the qwen3vl gauss stack only")
        # sigma defines the behaviour distribution's scale (sigma x slot_scale);
        # frozen for the whole RL run (doc section 3.2)
        pol.slot_gauss.requires_grad_(False)
        log("[rl] slot_gauss frozen (sigma is the exploration scale)")
    if args.slot_objective != "gauss":
        # Same situation, same remedy. Under `flow` / `l2` the sigma term is a
        # detached `torch.zeros(())`, so `slot_gauss.log_std` is in the module
        # tree, is requires_grad, and receives NO gradient -- and the optimiser
        # below already declines to give it a parameter group. DDP with
        # find_unused_parameters=False then raises on the SECOND iteration
        # ("Parameter indices which did not receive grad ... 788"), which reads
        # like a model bug rather than an objective that does not use the
        # parameter. Never hit before because every run to date is `gauss`, and
        # a single-GPU flow smoke has no reducer to complain.
        pol.slot_gauss.requires_grad_(False)
        log("[ablate] slot-objective=%s: slot_gauss frozen (the Gaussian head is "
            "only trained by the gauss objective's NLL term)" % args.slot_objective)
    if args.grad_checkpoint and not args.freeze_backbone and not flux2:
        # Recompute backbone activations in the backward instead of storing
        # them. Costs roughly a third more compute and is what makes a larger
        # per-rank batch fit at all: batch 4 already sat at 62.3 of 79.25 GiB,
        # so batch 8 died on allocations of 24-48 MiB.
        #
        # use_reentrant=False because the reentrant implementation does not
        # cope with DDP's autograd hooks and silently drops gradients.
        pol.lm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        pol.lm.config.use_cache = False
        log("[mem] gradient checkpointing ON")
        # GroundingPI's MoonViT encoder is a plain nn.Module stack that
        # gradient_checkpointing_enable never reaches: 27 blocks x 6 images x 1656
        # patches per sample kept every activation and 5359 OOMed (75 GB) at the first
        # backward. Wrap its blocks the same way (non-reentrant, train mode only).
        # No MoonViT in the module tree (every Qwen backbone) -> nothing changes.
        from torch.utils.checkpoint import checkpoint as _ckpt
        _vit_blocks = [b for m in pol.lm.modules() if type(m).__name__ == "MoonViT3dEncoder"
                       for b in m.blocks]
        for _blk in _vit_blocks:
            def _fwd(*a, _f=_blk.forward, _m=_blk, **kw):
                if _m.training and torch.is_grad_enabled():
                    return _ckpt(_f, *a, use_reentrant=False, **kw)
                return _f(*a, **kw)
            _blk.forward = _fwd
        if _vit_blocks:
            log("[mem] MoonViT vision tower: %d blocks checkpointed" % len(_vit_blocks))
    lora_ids, lora_scale = set(), 1.0
    if int(args.lora_rank) > 0:
        if flux2 or args.freeze_backbone:
            raise SystemExit("--lora-rank is wired for the qwen3vl stack, without "
                             "--freeze-backbone (it freezes the VLM itself)")
        from imagewam.models.backbones.lora import apply_lora_to_linear_suffixes
        _sfx_map = {"llm": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                            "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                            "mlp.down_proj"),
                    "vision": ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")}
        _sfx = tuple(s for t in args.lora_targets.split(",") for s in _sfx_map[t.strip()])
        _n_frozen = sum(p.numel() for p in pol.lm.parameters())
        for p in pol.lm.parameters():
            p.requires_grad_(False)
        _alpha = float(args.lora_alpha) or float(args.lora_rank)
        lora_scale = _alpha / float(args.lora_rank)
        _res = apply_lora_to_linear_suffixes(pol.lm, target_suffixes=_sfx,
                                             rank=int(args.lora_rank), alpha=_alpha)
        if not _res.replaced:
            raise SystemExit("--lora-rank: no Linear in the VLM matched %s" % (_sfx,))
        _lora_p = [p for n, p in pol.lm.named_parameters()
                   if n.endswith(".lora_A") or n.endswith(".lora_B")]
        lora_ids = {id(p) for p in _lora_p}
        log("[lora] VLM frozen (%.0fM); rank %d alpha %g (scale %.2f) on %d Linear layers "
            "(%s); %.1fM adapter params @ %.1e; checkpoints saved MERGED"
            % (_n_frozen / 1e6, int(args.lora_rank), _alpha, lora_scale, _res.replaced,
               args.lora_targets, sum(p.numel() for p in _lora_p) / 1e6, args.lora_lr))

    def _lora_load(sd, what):
        """Plain (merged) checkpoint keys -> LoRALinear `.base` keys; the adapters
        keep their init (B = 0), so the loaded function is exactly the checkpoint's."""
        from imagewam.models.backbones.lora import remap_plain_linear_keys_to_lora_base
        r = pol.load_state_dict(remap_plain_linear_keys_to_lora_base(pol, sd), strict=False)
        bad = [k for k in r.missing_keys
               if not (k.endswith(".lora_A") or k.endswith(".lora_B"))]
        if bad or r.unexpected_keys:
            raise SystemExit("%s: LoRA load mismatch: missing %s unexpected %s"
                             % (what, bad[:4], list(r.unexpected_keys)[:4]))
        log("[lora] %s loaded into the frozen base; %d adapter tensors at init"
            % (what, len(r.missing_keys)))

    if args.compile == "layers":
        if flux2:
            raise SystemExit("--compile layers is wired for the qwen3vl stack only")
        _lm = getattr(getattr(pol.lm, "model", pol.lm), "language_model", None)
        _layers = getattr(_lm, "layers", None)
        if not _layers:
            raise SystemExit("--compile layers: no language_model.layers on %s"
                             % type(pol.lm).__name__)
        for _layer in _layers:
            _layer.compile(dynamic=True)
        log("[compile] %d %s decoder layers compiled (dynamic shapes)"
            % (len(_layers), type(_layers[0]).__name__))
    vcw = None
    if args.verb_balance > 0:
        # (VERB_ID / VERB_ID_SPACE / VERBS are module-level imports: a local
        # import here made VERBS a local of main() and the earlier
        # init_verb_embeddings(..., VERBS) died with UnboundLocalError -- job 3743.)
        counts = np.zeros(VERB_ID_SPACE)
        for els in store.by_episode.values():
            for e in els:
                if "waist" in spec.tracks:
                    # the waist verb is derived from the arms' per-waypoint waist (_waist_rows)
                    from imagewam.datasets.lerobot.primitive_action import _waist_rows
                    counts[VERB_ID["TORSO"] if _waist_rows(e, None)[0] else VERB_ID["HOLD"]] += 1
                for side in ("left", "right"):
                    p = e.get(side)
                    counts[VERB_ID.get(p["verb"], VERB_ID["MOVE"]) if p is not None
                           else VERB_ID["HOLD"]] += 1
            counts[VERB_ID["DONE"]] += 1          # the first DONE of a window is supervised
        present = counts > 0
        vcw = np.ones(VERB_ID_SPACE)
        vcw[present] = np.clip((counts[present].mean() / counts[present]) ** args.verb_balance,
                               0.2, 5.0)
        vcw[present] /= vcw[present].mean()
        log("[verb-balance] exponent %.2f  %s" % (args.verb_balance, {
            VERBS[i]: (int(counts[i]), round(float(vcw[i]), 2))
            for i in range(len(VERBS)) if present[i]}))
    loss_weights = PrimitiveLossWeights(verb=w_verb, until=w_until, speed=w_speed,
                                        anchor=lam_anchor, depth=args.lambda_depth,
                                        anchor_bin=args.lambda_anchor_bin,
                                        dsem=args.lambda_dsem,
                                        ddepth=args.lambda_ddepth,
                                        dalign=args.lambda_dalign,
                                        cot=(float(args.lambda_cot) if n_lat else 0.0),
                                        recon=(float(args.lambda_recon)
                                               if args.geo_recon else 0.0),
                                        al_depth=float(args.lambda_al_depth),
                                        al_fdepth=float(args.lambda_al_fdepth),
                                        al_video=float(args.lambda_al_video))
    # Built before the stack branch so `distill_blob` below is defined on both
    # paths; the flux2 step does not consume it yet.
    teachers = None
    if distill_cfg is not None:
        from imagewam.models.teachers.distill_teachers import DistillTeachers
        teachers = DistillTeachers(
            vggt_ckpt=args.vggt_ckpt, dino_dir=args.dino_dir,
            vggt_src=args.vggt_src, grid_hw=tuple(distill_cfg.grid_hw),
            sem_dim=distill_cfg.sem_dim, conf_keep=distill_cfg.conf_keep,
            device=str(dev), log=log, recipe=distill_cfg.recipe,
            align_pe=distill_cfg.align_pe)
    if flux2:
        from imagewam.models.backbones.flux2_primitive import Flux2PrimitiveTrainStep
        step_mod = Flux2PrimitiveTrainStep(
            pol, spec, objective=args.slot_objective, weights=loss_weights,
            verb_class_weight=vcw, kin=kin, lambda_video=args.lambda_video,
            slot_t_weight=not args.flux2_no_t_weight,
            infer_steps=args.flux2_infer_steps, flow_pad_zero=bool(args.flow_pad_zero)).to(dev)
    elif qf3:
        from imagewam.models.backbones.qwen_flux3_primitive import QwenFlux3TrainStep
        step_mod = QwenFlux3TrainStep(
            pol, spec, objective=args.slot_objective, k_repeat=1, weights=loss_weights,
            anchor_rope=False, verb_class_weight=vcw, kin=kin, teachers=None,
            flow_pad_zero=bool(args.flow_pad_zero), lambda_video=args.lambda_video).to(dev)
        log("[qwen_flux3] train step: k_repeat 1 (one joint FLUX3 pass: slots + video)")
    else:
        step_mod = PrimitiveTrainStep(
            pol, spec, objective=args.slot_objective, k_repeat=args.k_repeat,
            weights=loss_weights,
            anchor_rope=bool(args.anchor_rope),
            verb_class_weight=vcw, kin=kin, teachers=teachers,
            flow_pad_zero=bool(args.flow_pad_zero)).to(dev)
        if align_on:
            from imagewam.models.teachers.lingbot_align_teachers import LingbotAlignTeachers
            object.__setattr__(step_mod, "align_teachers",
                               LingbotAlignTeachers(device=str(dev), log=log))
        if args.geo_recon:
            from imagewam.models.backbones.geo_recon_loss import GeoReconLoss
            object.__setattr__(step_mod, "recon_loss", GeoReconLoss(args.vggt_src, log=log,
                                                              checkpoint=bool(args.grad_checkpoint)))

    def distill_blob():
        """The frozen teacher projection, for the checkpoint. {} when off."""
        if (teachers is None or not getattr(teachers, "_proj_ready", False)
                or getattr(teachers, "proj", None) is None):
            return {}
        return {"distill_proj": {"proj": teachers.proj.detach().cpu(),
                                 "mean": teachers.proj_mean.detach().cpu(),
                                 "sem_dim": int(teachers.sem_dim)}}

    # THREE learning rates, because three things are at different stages.
    # The backbone is pretrained and wants ~2e-5: full fine-tuning a VLM at the
    # 1e-4 the fresh heads want is how you damage the representation the whole
    # design leans on. The heads are random and want the larger rate. log-sigma
    # is a handful of scalars with a well-conditioned objective and wants more
    # still (at 1e-4 it moved 0.368 -> 0.376 in 300 steps: never calibrated).
    trainable = [p for p in step_mod.parameters() if p.requires_grad]
    sig_ids = {id(p) for p in pol.slot_gauss.parameters()}
    bb_ids = {id(p) for p in backbone_params}
    # The unfrozen VGGT is pretrained like the VLM: its own (low) rate.
    # VGGT's own weights only: the text adapters (geo_encoder.text_xattn) are
    # fresh and take the head rate.
    vg_ids = ({id(p) for p in pol.geo_encoder.vggt.parameters()}
              if (not flux2 and getattr(pol, "geo", None) is not None
                  and bool(getattr(pol.geo_cfg, "train_vggt", False))) else set())
    head = [p for p in trainable
            if id(p) not in sig_ids and id(p) not in bb_ids and id(p) not in vg_ids
            and id(p) not in lora_ids]
    bb = [p for p in trainable if id(p) in bb_ids]
    vg = [p for p in trainable if id(p) in vg_ids]
    groups = [{"params": head, "lr": args.lr, "name": "head"}]
    if bb:
        groups.append({"params": bb, "lr": args.backbone_lr, "name": "backbone"})
    if lora_ids:
        lo = [p for p in trainable if id(p) in lora_ids]
        if len(lo) != len(lora_ids):
            raise SystemExit("--lora-rank: %d adapter tensors, %d trainable"
                             % (len(lora_ids), len(lo)))
        groups.append({"params": lo, "lr": args.lora_lr, "name": "lora"})
    if vg:
        groups.append({"params": vg, "lr": args.geo_vggt_lr, "name": "vggt"})
        log("[optim] VGGT-Omega unfrozen: %.0fM params @ %.1e"
            % (sum(p.numel() for p in vg) / 1e6, args.geo_vggt_lr))
    elif vg_ids:
        raise SystemExit("--geo-train-vggt but no VGGT parameter is trainable")
    if args.slot_objective == "gauss" and not rl_on:
        groups.append({"params": list(pol.slot_gauss.parameters()),
                       "lr": args.sigma_lr, "name": "sigma"})
    if args.align_param_groups:
        # DeepSpeed's ZeRO optimizer flattens each param group into ONE buffer and hands the
        # params back as views at running offsets; one tensor whose numel is not a multiple of
        # 8 (bf16: 16 bytes) shifts every later weight off 16-byte alignment, and cuBLAS then
        # picks the slow sm75 cutlass GEMMs (profile 2026-10-22: 282 / 1357 matrices, 5.6B
        # params misaligned; GEMM 3.8 s/step vs ~1.5 s aligned). Split every group into its
        # multiple-of-8 tensors and the rest, same hyperparameters, so the big matrices share a
        # buffer in which every offset is aligned. Same optimisation, different bookkeeping.
        _split = []
        for g in groups:
            ok = [p for p in g["params"] if p.numel() % 8 == 0]
            odd = [p for p in g["params"] if p.numel() % 8 != 0]
            for ps, suf in ((ok, ""), (odd, "_odd")):
                if ps:
                    _split.append(dict(g, params=ps, name=g["name"] + suf))
        log("[optim] --align-param-groups: %d groups -> %d (%s)" % (
            len(groups), len(_split),
            ", ".join("%s %d" % (g["name"], len(g["params"])) for g in _split)))
        groups = _split
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    log("[anchor] continuous %.3f | discrete(bin) %s | slot rope %s%s"
        % (lam_anchor,
           ("%.3f over %dx%d cells" % (args.lambda_anchor_bin, pol.anchor_bin_head.gh,
                                       pol.anchor_bin_head.gw))
           if pol.anchor_bin_head is not None else "head not built",
           ("ON, first %d of %d blocks" % (args.anchor_rope_layers,
                                            len(tower_cfg.layer_map) if tower_cfg else 0)
            if (args.anchor_rope and args.anchor_rope_layers >= 0)
            else "ON, every block" if args.anchor_rope else "off"),
           " (bin-steered at inference)" if (args.anchor_rope and args.anchor_bins)
           else ""))
    if args.anchor_rope:
        log("[anchor] the slot RoPE origin is DERIVED from the backbone's own "
            "position ids, not passed in -- see _forward_merged and "
            "scripts/action_space/75_anchor_grid_check.py")
    log("[optim] %.0fM head @ %.1e | %.0fM backbone @ %.1e | %d sigma @ %.1e"
        % (sum(p.numel() for p in head) / 1e6, args.lr,
           sum(p.numel() for p in bb) / 1e6, args.backbone_lr,
           sum(p.numel() for p in pol.slot_gauss.parameters()), args.sigma_lr))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup))
        # online RL: constant after warmup (the data keeps changing; no end to anneal to)
        * (1.0 if args.rl_online else
           0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))))
    log("[model] %.2fB total, %.0fM trainable, dtype %s, objective %s"
        % (sum(p.numel() for p in pol.parameters()) / 1e9,
           sum(p.numel() for p in trainable) / 1e6,
           next(p for p in pol.parameters() if p.is_floating_point()).dtype, args.slot_objective))

    step0 = 0
    if init_blob is not None and not (args.resume and os.path.exists(args.resume)):
        _isd = {k: v.float() if v.is_floating_point() else v
                for k, v in init_blob["policy"].items()}
        if align_cfg is not None and not any(k.startswith("align_q.") for k in _isd):
            # a pre-align checkpoint (e.g. the 4922 control, for --grad-probe):
            # strict on everything EXCEPT the align module, which keeps its init
            _r = pol.load_state_dict(_isd, strict=False)
            _bad = [k for k in _r.missing_keys if not k.startswith("align_q.")]
            if _bad or _r.unexpected_keys:
                raise SystemExit("--init-from mismatch beyond align_q: missing %s unexpected %s"
                                 % (_bad[:4], list(_r.unexpected_keys)[:4]))
            log("[init] checkpoint has no align module: align_q keeps its init (%d tensors)"
                % len(_r.missing_keys))
        elif lora_ids:
            _lora_load(_isd, "--init-from")
        else:
            pol.load_state_dict(_isd)              # strict: an arch mismatch must fail
        log("[init] weights from %s (its step %s), starting at step 0"
            % (args.init_from, init_blob.get("step")))
        del _isd
    init_blob = None                               # ~9 GB of host RAM per rank
    rl_loader = rl_sampler = rl_ds = None
    online = None
    if rl_on and args.rl_online:
        from imagewam.datasets.lerobot.primitive_batch import primitive_collate
        from imagewam.rl.online import OnlineCollector
        from imagewam.rl.rollout_dataset import RolloutDataset, rl_to_device
        if not args.init_from or not args.max_steps:
            raise SystemExit("--rl-online needs --init-from and --max-steps")
        if args.rl_rollouts or args.rl_roundtrip or args.rl_consist > 0:
            raise SystemExit("--rl-online excludes --rl-rollouts / --rl-roundtrip / --rl-consist")
        if args.rl_rule == "ppo_phi" and not args.rl_online_stages:
            raise SystemExit("--rl-rule ppo_phi needs --rl-online-stages 1 (no phi otherwise)")
        rl_b = int(args.rl_batch or args.batch)
        _eps_set = os.environ.get("IW_VERB_EPS_SET", "MOVE,HOLD,DONE,GRASP,PLACE,PRESS")
        step_mod.rl_cfg = {"rule": args.rl_rule, "clip": args.rl_clip, "coef": args.rl_coef,
                           "slot_noise": "shared",
                           "verb_eps_ids": [VERBS.index(v) for v in _eps_set.split(",") if v]}
        _meta = {"step": 0, "args": vars(args), "spec": spec_json,
                 "layer_map": (list(tower_cfg.layer_map) if tower_cfg else None),
                 "normalizer": ds.norm.to_json(), **distill_blob(),
                 "proprio_normalizer": (None if ds.proprio_norm is None
                                        else ds.proprio_norm.to_json()),
                 "bop": BOP}
        online = OnlineCollector(
            policy=pol, spec=spec, meta_blob=_meta, root=os.path.join(args.out, "online"),
            rank=rank, world=world, local_rank=int(os.environ.get("LOCAL_RANK", "0")),
            device=dev, n_workers=args.rl_online_workers, group=args.rl_online_group,
            task_config=args.rl_online_task_config, seeds_file=args.rl_online_seeds,
            timeout_min=args.rl_online_timeout,
            repo_root=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
            sample_env={"IW_SAMPLE": "1", "IW_VERB_TEMP": "1.0", "IW_VERB_MINP": "0",
                        "IW_SLOT_SCALE": str(args.rl_online_slot_scale),
                        "IW_SLOT_NOISE": "shared", "IW_VERB_EPS": str(args.rl_online_verb_eps),
                        "IW_VERB_EPS_SET": _eps_set,
                        "IW_MAX_REPLANS": str(args.rl_online_max_replans),
                        "IW_RL_STAGES": str(int(args.rl_online_stages)),
                        "IW_RL_PASTE_P": str(args.rl_online_paste_p),
                        "IW_RL_C2R_P": str(args.rl_online_c2r_p),
                        "IW_RL_PASTE_PLAN": str(args.rl_online_paste_plan),
                        "IW_RL_SEEDS_FILE": str(args.rl_online_seeds)},
            probe_scenes=int(args.rl_online_probe),
            only_tasks=[t for t in args.rl_online_tasks.split(",") if t] or None,
            task_seconds=(os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
                                       args.rl_online_task_seconds) if args.rl_online_task_seconds else None),
            log=log)
        _t = time.time()
        online.wait_ready()
        accelerator.wait_for_everyone()
        log("[online] %d ranks x %d workers connected in %.0f s; G=%d, %.1f passes per "
            "iteration, %d/rank/micro x %d accum x %d ranks = %d decisions/step"
            % (world, args.rl_online_workers, time.time() - _t, args.rl_online_group,
               args.rl_epochs, rl_b, max(1, args.grad_accum), world,
               rl_b * max(1, args.grad_accum) * world))

        def _online_next(it):
            """Roll out on the CURRENT weights until a trainable batch exists.
            -> (it, rl_ds, rl_loader, rl_sampler)."""
            import glob as _glob
            while True:
                _was = pol.training
                pol.eval()
                lst, st = online.run_iteration(it)       # frozen episode list of this version
                if _was:
                    pol.train()
                accelerator.wait_for_everyone()
                sts = [json.load(open(p)) for p in sorted(_glob.glob(
                    os.path.join(os.path.dirname(lst), "_done", "*.json")))]
                r = None
                if os.path.getsize(lst) > 0:
                    r = RolloutDataset(lst, pb, rule=args.rl_rule,
                                       replan_cost=args.rl_replan_cost, log=log)
                n = len(r) if r is not None else 0
                log("[online] iter %d: rollout %.0f s (max over ranks), %d decodes %.0f s, "
                    "%d/%d workers finished%s; SR %.1f%%, mixed %.1f%%, %d decisions"
                    % (it, max(s["rollout_s"] for s in sts), sum(s["decodes"] for s in sts),
                       sum(s["decode_s"] for s in sts), sum(s["finished"] for s in sts),
                       sum(s["live"] for s in sts),
                       " (TIMED OUT)" if any(s["timed_out"] for s in sts) else "",
                       100 * (r.stats["success_rate"] if r is not None else float("nan")),
                       100 * (r.stats["mixed_share"] if r is not None else 0.0), n))
                _pn = sum(int(s.get("probe_n", 0)) for s in sts)
                if _pn:
                    _ps = sum(int(s.get("probe_succ", 0)) for s in sts)
                    log("[online] iter %d PROBE (greedy, raw pixels, fixed scenes set %d): "
                        "%d/%d = %.1f%%" % (it, it % max(1, args.rl_online_probe), _ps, _pn,
                                            100.0 * _ps / _pn))
                if n >= rl_b * world * max(1, args.grad_accum):
                    break
                log("[online] iter %d: too few decisions for one step -- collecting again" % it)
                it += 1
            step_mod.rl_cfg["slot_noise"] = r.slot_noise
            step_mod.rl_cfg["verb_eps_ids"] = r.verb_eps_ids
            if args.rl_recompute_old:
                _rl_recompute_old(step_mod, pol, r, dev, BOP, rank, world, rl_b, log,
                                  drop_gap=float(args.rl_drop_gap))
            smp = (torch.utils.data.distributed.DistributedSampler(
                r, shuffle=True, drop_last=True) if ddp else None)
            ldr = torch.utils.data.DataLoader(
                r, batch_size=rl_b, sampler=smp, shuffle=smp is None,
                num_workers=args.rl_workers, collate_fn=primitive_collate, drop_last=True,
                pin_memory=True, persistent_workers=False)
            return it, r, ldr, smp
    elif rl_on:
        from imagewam.datasets.lerobot.primitive_batch import primitive_collate
        from imagewam.rl.rollout_dataset import RolloutDataset, rl_to_device
        if not args.init_from:
            raise SystemExit("--rl-rollouts needs --init-from (the policy that sampled them)")
        rl_ds = RolloutDataset(args.rl_rollouts, pb, rule=args.rl_rule,
                               replan_cost=args.rl_replan_cost, log=log)
        if len(rl_ds) == 0:
            raise SystemExit("[rl] no usable decisions (no mixed-outcome group?)")
        rl_b = int(args.rl_batch or args.batch)
        rl_sampler = (torch.utils.data.distributed.DistributedSampler(
            rl_ds, shuffle=True, drop_last=True) if ddp else None)
        rl_loader = torch.utils.data.DataLoader(
            rl_ds, batch_size=rl_b, sampler=rl_sampler, shuffle=rl_sampler is None,
            num_workers=args.rl_workers, collate_fn=primitive_collate, drop_last=True,
            pin_memory=True, persistent_workers=bool(args.rl_workers))
        step_mod.rl_cfg = {"rule": args.rl_rule, "clip": args.rl_clip, "coef": args.rl_coef,
                           "slot_noise": rl_ds.slot_noise,
                           "verb_eps_ids": rl_ds.verb_eps_ids}
        if not args.max_steps and not args.rl_roundtrip:
            # OPTIMISER steps: every micro-batch draws its own RL batch, so one pass
            # over the rollouts is len(rl_loader) / grad_accum optimiser steps
            total = max(1, int(math.ceil(args.rl_epochs * len(rl_loader) / max(1, args.grad_accum))))
            # rebuild the cosine over the RL step count (it was built from `total`
            # by value inside the lambda's closure -- `total` is read at call time)
        log("[rl] rule %s, %d decisions, %d/rank/micro x %d accum x %d ranks = %d decisions/step "
            "+ %d demo/rank/micro, clip %.2f, coef %.2f, %d steps (%.1f passes)"
            % (args.rl_rule, len(rl_ds), rl_b, max(1, args.grad_accum), world,
               rl_b * max(1, args.grad_accum) * world, args.batch, args.rl_clip,
               args.rl_coef, total, args.rl_epochs))
        if args.rl_recompute_old and not args.rl_roundtrip:
            _rl_recompute_old(step_mod, pol, rl_ds, dev, BOP, rank, world, rl_b, log,
                              drop_gap=float(args.rl_drop_gap))
        if args.rl_consist > 0 and not args.rl_roundtrip:
            # set AFTER the pi_old recompute (which must see raw pixels only) and before
            # rl_loader's workers start, which copy the dataset on their first iteration
            rl_ds.appearance = build_primitive_appearance(
                args.rl_consist_aug, frame_h=int(spec.frame_hw[0]), p=args.rl_consist_p,
                ref_h=int(args.appearance_aug_ref_h), noise=args.appearance_aug_noise)
            step_mod.rl_cfg["consist"] = float(args.rl_consist)
            step_mod.rl_cfg["probe"] = bool(args.rl_consist_probe)
            log("[rl] consistency term: weight %g, preset %s, p %.2f, probe %d -- "
                "KL(pi|raw || pi|aug) on the executed part, raw side detached"
                % (args.rl_consist, args.rl_consist_aug, args.rl_consist_p,
                   int(args.rl_consist_probe)))
        if args.rl_roundtrip:
            if ddp:
                raise SystemExit("--rl-roundtrip is single-process only")
            return _rl_roundtrip(step_mod, pol, rl_loader, dev, BOP, int(args.rl_roundtrip),
                                 float(args.rl_roundtrip_tol), log)
    if args.resume and os.path.exists(args.resume):
        sd = torch.load(args.resume, map_location="cpu", weights_only=False)
        _psd = {k: v.float() if v.is_floating_point() else v for k, v in sd["policy"].items()}
        if flux2:
            pol.load_policy_state(_psd)      # alias keys of shared tensors are absent
        elif args.grad_probe:
            # The probe may attach a head the checkpoint never had (e.g. the
            # sf align head on the no-distillation control), so it alone loads
            # non-strictly -- and says exactly what was left at init, so a
            # silently missing TRUNK tensor cannot pass for a missing head.
            res = pol.load_state_dict(_psd, strict=False)
            miss = sorted({k.split(".")[0] for k in res.missing_keys})
            log("[probe] non-strict load: missing %d keys under %s, unexpected %d"
                % (len(res.missing_keys), miss, len(res.unexpected_keys)))
            if any(m not in ("align_head", "distill_head", "geo_encoder", "align_q") for m in miss):
                raise SystemExit("the probe checkpoint is missing non-head tensors: %s"
                                 % miss)
        elif lora_ids:
            # merged checkpoint -> base; fresh adapters (B = 0): same function,
            # the optimiser moments of the adapters restart (ZeRO never saves them)
            _lora_load(_psd, "--resume")
        else:
            pol.load_state_dict(_psd)
        if "opt" in sd:
            opt.load_state_dict(sd["opt"])
            sched.load_state_dict(sd["sched"])
        else:
            log("[resume] no optimiser state in the checkpoint -- AdamW moments "
                "restart from zero, which costs a short re-warmup, not correctness")
            for _ in range(int(sd["step"])):
                sched.step()
        step0 = int(sd["step"])
        log("[resume] from %s at step %d" % (args.resume, step0))
        if (teachers is not None and teachers.recipe == "gw"
                and sd.get("distill_proj") is not None):
            dp = sd["distill_proj"]
            teachers.load_projection(dp["proj"], dp["mean"])
            log("[distill] projection RESTORED from the checkpoint, not "
                "refit -- refitting mid-run moves the target the loss is "
                "measured against, and no loss curve would show it")

    if teachers is not None and not teachers._proj_ready:
        # FIT ONCE ON RANK 0, BROADCAST, THEN FREEZE. Placed AFTER the resume
        # block so a restored projection always wins.
        #
        # This used to fit on every rank, arguing the result was "bit-identical
        # without a collective, the same argument the depth standardisation
        # uses". That argument does not hold HERE, and the difference is the
        # sampler: the depth statistics are drawn with a fixed seed from the
        # whole episode list, whereas this generator iterates `loader`, whose
        # `sampler` is a DistributedSampler -- rank k sees indices[k::world],
        # a DISJOINT slice. So every rank would PCA a different sample of
        # frames. Worse than a small rotation: SVD components carry an
        # ARBITRARY SIGN, so rank 3's basis can be rank 0's with a dozen axes
        # negated, and the masked-cosine loss against +v and -v are opposite
        # targets. The head being supervised is a single DDP parameter, so
        # those 32 disagreeing target spaces would just average into each
        # other, and only rank 0's projection reaches the checkpoint -- eval
        # would then score the head against a basis 31 of 32 ranks never
        # trained on. Nothing in a loss curve shows any of this.
        from imagewam.datasets.lerobot.primitive_batch import head_rgb01

        def _pca_frames():
            seen = 0
            for bb in loader:
                if seen >= int(args.distill_pca_frames):
                    return
                if "head_rgb" not in bb and "video_views" not in bb:
                    raise RuntimeError(
                        "the loader yields neither head_rgb nor video_views, "
                        "so the teachers cannot be shown the student's own "
                        "head view -- set ds.keep_head_rgb = True")
                yield head_rgb01(bb, device=dev)
                seen += 1

        if not ddp:
            teachers.fit_projection(_pca_frames(), log=log)
        else:
            # `proj` / `proj_mean` are preallocated fp32 CUDA buffers of a
            # fixed shape on every rank, so the broadcast needs no metadata
            # exchange. EVERY rank must reach both calls or the job hangs
            # here, which is why they sit outside the `rank == 0` branch.
            if rank == 0:
                teachers.fit_projection(_pca_frames(), log=log)
            torch.distributed.broadcast(teachers.proj, src=0)
            torch.distributed.broadcast(teachers.proj_mean, src=0)
            teachers._proj_ready = True
            log("[distill] projection fit on rank 0 over %d batches and "
                "BROADCAST to %d ranks -- the loader is sharded by a "
                "DistributedSampler, so a per-rank fit gives each rank a "
                "differently rotated and sign-flipped basis"
                % (int(args.distill_pca_frames), world))

    if args.grad_probe:
        if ddp:
            raise SystemExit("--grad-probe is single-process only")
        _grad_probe(step_mod, pol, loader, dev, spec, loss_weights,
                    int(args.grad_probe), log)
        return

    # Weights/optimiser state load into the RAW (unpartitioned) modules above,
    # on purpose: this checkpoint format is this script's own, not DeepSpeed's
    # native sharded format, so it must be applied before `prepare()` does any
    # ZeRO partitioning. `model` is the name the training loop below uses for
    # the (possibly DeepSpeed-wrapped) callable; `step_mod`/`pol` keep pointing
    # at the same underlying modules either way, which is what
    # `step_mod.waypoint_error_mm` and the checkpoint-saving code below rely on.
    #
    # `loader` and `sched` are deliberately NOT prepared, and that is a
    # correctness requirement, not an optimisation:
    #
    #   * The loader is ALREADY sharded -- `sampler` is a DistributedSampler
    #     over `len(ds)/world` batches per rank. hand accelerate a `split_batches=False`
    #     loader and it assumes the sharding is its job: `BatchSamplerShard`
    #     keeps every `world`-th batch of what it is given, so each rank walks
    #     only 1/world of its own shard per epoch and `len(loader)` overstates
    #     the epoch by exactly `world`. Measured: epoch 0 of a 2-rank run ended
    #     at 126 steps against a printed 253, and job 4130 (32 ranks) ended
    #     epoch 0 at 33 against 1064.
    #   * Same assumption, other end: `AcceleratedScheduler.step()` does
    #     `for _ in range(num_processes): self.scheduler.step()` ("the training
    #     dataloader batch size was multiplied by num_processes"), so the LR
    #     advanced `world` times per optimizer step while `step` advanced once.
    #     The cosine then ended inside epoch 0: at step 126 of the 2-rank probe
    #     the LR read 3.85e-09, which is the schedule's value at index 252 =
    #     2x126. Jobs 4102, 4128, 4130 and 4133 all died this way.
    #
    # Ours are the correct conventions for this trainer: one batch per rank (not
    # one batch split across ranks), and one LR step per optimizer step.
    # DeepSpeed's "auto" fields are resolved from a dataloader passed to
    # `prepare()` -- and this trainer deliberately never passes one: the train
    # loader is iterated raw so each rank gets its OWN batch (see the note
    # above), which is the whole reason the batch/LR conventions are hand-held
    # here. With nothing to infer from, `prepare` raises "requires you to pass
    # at least one of training or evaluation dataloaders with batch_size"
    # (job 4236, all 32 ranks, before step 1). Stating the three numbers
    # explicitly is both the fix the error message asks for and the more
    # honest encoding: they are OUR convention, not something to be guessed
    # from whichever loader happened to be handy.
    ds_plugin = getattr(accelerator.state, "deepspeed_plugin", None)
    if ds_plugin is not None:
        dsc = ds_plugin.deepspeed_config
        world = int(accelerator.num_processes)
        if dsc.get("train_micro_batch_size_per_gpu", "auto") == "auto":
            dsc["train_micro_batch_size_per_gpu"] = int(args.batch)
        if dsc.get("gradient_accumulation_steps", "auto") == "auto":
            dsc["gradient_accumulation_steps"] = int(args.grad_accum)
        if dsc.get("train_batch_size", "auto") == "auto":
            dsc["train_batch_size"] = int(args.batch) * world * int(args.grad_accum)
        if args.ds_grad_clip > 0:
            dsc["gradient_clipping"] = float(args.ds_grad_clip)
            log("[ds] gradient_clipping %.3g" % args.ds_grad_clip)
        log("[ds] micro_batch/gpu=%s accum=%s train_batch=%s over %d ranks"
            % (dsc["train_micro_batch_size_per_gpu"], dsc["gradient_accumulation_steps"],
               dsc["train_batch_size"], world))
        # bf16 compute is this trainer's contract (module docstring: fp32
        # parameters, forward under autocast(bf16)), so it must not depend on
        # which accelerate yaml the launcher passed.  DeepSpeed >= 0.16 wraps
        # engine.forward in autocast(enabled=False) unless the config carries a
        # `torch_autocast` section -- the outer `with torch.autocast(...)`
        # below is then silently cancelled and the whole forward/backward runs
        # in fp32: every ZeRO-1 Qwen run up to 2026-09-22 (4487, 4539, 4598,
        # ...) did exactly that at 2.6-4x the bf16 step time, with only the
        # WARNING "torch.autocast is enabled outside DeepSpeed but disabled
        # within the DeepSpeed engine" to show for it.  `lower_precision_safe_
        # modules: []` keeps gradient communication in fp32 (the DeepSpeed
        # default would tag every nn.Linear for bf16 all-reduce).
        # --compute-dtype fp32 reproduces the old behaviour.
        if args.compute_dtype == "bf16":
            if "torch_autocast" not in dsc:
                dsc["torch_autocast"] = {"enabled": True, "dtype": "bfloat16",
                                         "lower_precision_safe_modules": []}
                log("[ds] torch_autocast bf16 injected into the DeepSpeed config "
                    "(the accelerate yaml had none)")
            elif not dsc["torch_autocast"].get("enabled", False):
                raise SystemExit("--compute-dtype bf16 but the DeepSpeed config disables "
                                 "torch_autocast; pass --compute-dtype fp32 if that is intended")
        else:
            dsc.pop("torch_autocast", None)
            log("[ds] compute dtype fp32: DeepSpeed torch_autocast off (the trainer's "
                "outer autocast is cancelled inside the engine)")
        if args.param_dtype == "bf16":
            if args.compute_dtype != "bf16":
                raise SystemExit("--param-dtype bf16 needs --compute-dtype bf16")
            if dsc.get("fp16", {}).get("enabled", False):
                raise SystemExit("--param-dtype bf16 but the DeepSpeed config enables fp16")
            # The autocast section stays: inputs built in fp32 (slots, anchor, proprio)
            # still meet bf16 weights under autocast, and fp32-only ops keep autocast's
            # dtype policy.
            dsc["bf16"] = {"enabled": True}
            log("[ds] param dtype bf16: DeepSpeed bf16 mode (bf16 module + fp32 master "
                "weights in the ZeRO optimizer, bf16 gradient communication)")
    elif args.param_dtype == "bf16":
        raise SystemExit("--param-dtype bf16 needs a DeepSpeed launcher: without the ZeRO "
                         "optimizer's fp32 master copy bf16 parameters round updates away")
    _patch_deepspeed_hook_count(log)
    _patch_deepspeed_autocast_bf16(log)
    model, opt = accelerator.prepare(step_mod, opt)
    if os.environ.get("IW_PROFILE_STEPS", ""):
        # cuBLAS falls back to slow (sm75 cutlass) GEMM kernels on operands that are not
        # 16-byte aligned; DeepSpeed's flat parameter buffers can leave weights misaligned.
        _mis = [(n, p.numel(), p.data_ptr() % 16) for n, p in model.named_parameters()
                if p.dim() >= 2 and p.data_ptr() % 16]
        _all2 = [p for p in model.parameters() if p.dim() >= 2]
        log("[align] after prepare: %d / %d matrix params NOT 16-byte aligned (%.2fB of %.2fB "
            "elements); first: %s" % (len(_mis), len(_all2), sum(m[1] for m in _mis) / 1e9,
                                      sum(p.numel() for p in _all2) / 1e9, _mis[:4]))
    if args.ds_grad_clip > 0 and hasattr(model, "gradient_clipping"):
        log("[ds] engine gradient_clipping() = %s" % model.gradient_clipping())
    if args.param_dtype == "bf16":
        import collections
        _pd = collections.Counter(str(p.dtype) for p in model.parameters())
        _inner = getattr(opt, "optimizer", opt)
        _master = None
        for _attr in ("single_partition_of_fp32_groups", "fp32_groups_flat_partition",
                      "fp32_groups"):
            if getattr(_inner, _attr, None):
                _master = (_attr, str(getattr(_inner, _attr)[0].dtype))
                break
        log("[dtype] params %s | optimizer %s | fp32 master %s"
            % (dict(_pd), type(_inner).__name__, _master))
        if _master is None or _master[1] != "torch.float32":
            raise SystemExit("--param-dtype bf16: no fp32 master weights found in %s -- "
                             "refusing to train bf16 parameters without them"
                             % type(_inner).__name__)

    def _strip_policy(full_sd):
        """`policy.` prefix off; under flux2 also the alias keys of tensors that
        ImageWAM registers more than once (the trunk would otherwise be written
        three times)."""
        out = {k[len("policy."):]: v for k, v in full_sd.items() if k.startswith("policy.")}
        if flux2:
            out = {k: v for k, v in out.items() if not pol.is_alias_key(k)}
        if lora_ids:
            # W = W0 + scale * B @ A under the plain key: deploy builds no adapters
            for pre in [k[:-len(".lora_A")] for k in out if k.endswith(".lora_A")]:
                w0 = out.pop(pre + ".base.weight")
                a, b = out.pop(pre + ".lora_A"), out.pop(pre + ".lora_B")
                out[pre + ".weight"] = (w0.float() + lora_scale * (b.float() @ a.float())
                                        ).to(w0.dtype)
                if pre + ".base.bias" in out:
                    out[pre + ".bias"] = out.pop(pre + ".base.bias")
            left = [k for k in out if ".lora_" in k or ".base." in k]
            if left:
                raise RuntimeError("LoRA merge left wrapper keys: %s" % left[:4])
        return out
    if val_loader is not None:
        val_loader = accelerator.prepare(val_loader)

    os.makedirs(args.out, exist_ok=True)
    if accelerator.is_main_process:
        # The checkpoint carries `vars(args)` too, but only inside a ~5 GB
        # blob -- see utils/run_config.py. `spec` is here in full because
        # n_lookahead / n_history / frame_hw are dataclass defaults that
        # `argv` cannot express, and the depth entry because the branch's
        # shape depends on the holdout split as much as on its flags.
        dump_run_config(args.out, args, {
            "spec": spec,
            "data": {
                "dataset_root": args.dataset, "labels": args.labels,
                "n_train_samples": len(ds), "sample_stride": args.sample_stride,
                "n_val_frames": (len(vsub) if val_loader is not None else 0),
                "n_val_episodes": (len(vstore) if val_loader is not None else 0),
                "steps_per_epoch": steps_per_epoch, "total_steps": total,
                "effective_batch": args.batch * world * args.grad_accum,
            },
            "ablation": {
                "action_head": spec.action_head,
                "chunk_horizon": spec.chunk_horizon, "chunk_stride": spec.chunk_stride,
                "chunk_dim": spec.chunk_dim, "slot_dim": spec.slot_dim,
                "chunk_pad_weight": spec.chunk_pad_weight, "window_h": spec.window_h,
                "s_max": spec.s_max, "proprio_dim": pol.proprio_dim,
                "loss_weights": {"slot": 1.0, "verb": w_verb, "until": w_until,
                                 "speed": w_speed, "anchor": lam_anchor},
            },
            "model": {
                "backbone": args.ckpt, "backbone_init": args.backbone_init or None,
                "layer_map": (list(tower_cfg.layer_map) if tower_cfg else None),
                "slotq": ({"head_hidden": int(args.slotq_head_hidden),
                           "n_elements": int(spec.n_lookahead),
                           "n_slots": int(spec.s_max),
                           "n": int(spec.n_lookahead) * int(spec.n_tracks) * int(spec.s_max)}
                          if args.slotq else None),
                "n_params_total": sum(p.numel() for p in pol.parameters()),
                "n_params_trainable": sum(p.numel() for p in trainable),
                "dtype": str(next(p for p in pol.parameters() if p.is_floating_point()).dtype),
                "objective": args.slot_objective,
                "lr": {"head": args.lr, "backbone": args.backbone_lr, "sigma": args.sigma_lr},
                "n_depth_tower_params": (sum(p.numel() for p in pol.depth_tower.parameters())
                                        if pol.depth_tower is not None else 0),
            },
            "parallel": {"world_size": world, "rank": rank, "ddp": ddp,
                         "grad_accum": args.grad_accum,
                         "distributed_type": str(accelerator.distributed_type),
                         "zero_stage": getattr(
                             getattr(accelerator.state, "deepspeed_plugin", None),
                             "zero_stage", None)},
            "depth": depth_info,
        }, logger=log)

    hist, step = [], step0
    t_start = time.perf_counter()
    # One-element list so the closure-free inner block can rebind it; a bare
    # float would need a `global`/`nonlocal` that this flat main() cannot use.
    best_wp = [float("inf")]
    # Opt-in profiling, OFF unless IW_PROFILE_STEPS="a:b" (optimiser steps a..b inclusive):
    # CUDA-synchronised phase timing (fetch / h2d / fwd / bwd / opt) on every rank, a
    # torch.profiler operator table + chrome trace from rank 0, all under <out>/profile/.
    # The synchronisations change the timing they measure only by removing overlap, so
    # compare variants on the per-phase sums, and read the plain `%4.2fs` log column for
    # the unprofiled step time.
    # Opt-in data-path benchmark, OFF unless IW_LOADER_BENCH=<n batches>: every rank (so the
    # node's CPUs are as contended as in training) times (1) single samples in this process,
    # with and without the DA3 depth cache, and (2) n batches from the production loader with
    # NO model work, then exits.
    _lb = int(os.environ.get("IW_LOADER_BENCH", "0") or 0)
    if _lb:
        _rng = np.random.default_rng(1000 + accelerator.process_index)
        _idx = [int(i) for i in _rng.integers(0, len(ds), 24)]
        _dc = getattr(ds, "depth_cache", None)

        def _times(ids):
            out = []
            for i in ids:
                _t = time.perf_counter()
                ds[i]
                out.append(time.perf_counter() - _t)
            return out
        _t_full = _times(_idx)
        _t_base = None
        if _dc is not None:
            ds.depth_cache = None
            _t_base = _times(_idx)
            ds.depth_cache = _dc
        _it = iter(loader)
        _w = []
        for _k in range(_lb):
            _t = time.perf_counter()
            next(_it)
            _w.append(time.perf_counter() - _t)
        _ws = np.array(_w[2:]) if len(_w) > 4 else np.array(_w)
        print("[loader-bench] rank %d: sample (this process, %d samples) full mean %.3f s p90 %.3f%s | "
            "loader (%d workers, batch %d): first %.1f s, then mean %.3f s/batch p50 %.3f p90 %.3f "
            "max %.3f" % (
                accelerator.process_index, len(_idx), float(np.mean(_t_full)),
                float(np.percentile(_t_full, 90)),
                "" if _t_base is None else " | without depth mean %.3f p90 %.3f" % (
                    float(np.mean(_t_base)), float(np.percentile(_t_base, 90))),
                args.workers, args.batch, _w[0], float(_ws.mean()), float(np.percentile(_ws, 50)),
                float(np.percentile(_ws, 90)), float(_ws.max())), flush=True)
        accelerator.wait_for_everyone()
        return
    _prof_rng = os.environ.get("IW_PROFILE_STEPS", "")
    _prof_a, _prof_b = ((int(x) for x in _prof_rng.split(":")) if _prof_rng else (-1, -2))
    _prof, _prof_rows, _t_prev = None, [], time.perf_counter()
    # Opt-in memory snapshot, OFF unless IW_MEM_SNAPSHOT="a:b" (optimiser steps a..b): rank 0
    # records allocator history over those steps and dumps <out>/profile/mem_snapshot.pickle
    # (load with torch.cuda.memory / pytorch.org/memory_viz) to see WHAT holds the peak.
    _mem_rng = os.environ.get("IW_MEM_SNAPSHOT", "")
    _mem_a, _mem_b = ((int(x) for x in _mem_rng.split(":")) if _mem_rng else (-1, -2))
    _mem_on = False
    _cot_sched = bool(n_lat) and int(args.cot_until_step) > 0
    _cot_off_logged = False
    if int(args.cot_until_step) > 0:
        if not n_lat:
            raise SystemExit("--cot-until-step needs --latent-cot")
        from imagewam.datasets.lerobot.cot_schedule import cot_lambda, strip_cot_tail
        log("[cot] phase-out: lambda_cot %.3g for steps < %d, linear to 0 over %d steps, then "
            "actions only (CoT tail stripped)" % (args.lambda_cot, args.cot_until_step,
                                                  args.cot_decay_steps))
    if float(args.obs_mask_p) > 0:
        if flux2 or not n_lat:
            raise SystemExit("--obs-mask-p needs the qwen3vl stack and --latent-cot (the "
                             "latents are the only route left from the images)")
        if args.slot_objective not in ("gauss", "l2"):
            raise SystemExit("--obs-mask-p is wired for --slot-objective gauss / l2")
        if args.lm_attn != "sdpa" or getattr(args, "geo_stream", False) or align_on:
            raise SystemExit("--obs-mask-p: sdpa attention, no --geo-stream / --align-queries")
        step_mod.obs_mask_p = float(args.obs_mask_p)
        step_mod.obs_mask_slot_w = float(args.obs_mask_slot_w)
        log("[obs-mask] ON: p %.2f per sample; masked samples' action path reads text + "
            "proprio + latents only (no images, no history); slot weight %.2f; sigma on "
            "unmasked samples" % (args.obs_mask_p, args.obs_mask_slot_w))
    if args.grad_checkpoint and not args.freeze_backbone and not flux2:   # where it was enabled
        # from_pretrained leaves the HF backbone in eval mode and nothing here called
        # .train(), so GradientCheckpointingLayer (checkpoints only when self.training)
        # skipped checkpointing until validate() ended with pol.train() -- i.e. the flag
        # took effect at step VAL_EVERY (700), not step 1 (2026-10-12 probe 5148: equal
        # peak memory with and without it; 4957 step time 2.13 s -> 2.4-3.4 s after step 700).
        # Same call validate() makes, so steps >= 700 behave exactly as before.
        pol.train()
        _gc = [m for m in pol.lm.modules() if getattr(m, "gradient_checkpointing", False)]
        log("[mem] gradient checkpointing active from step 1: backbone train mode, %d layers "
            "checkpointed" % len(_gc))
    # Opt-in offline probe, OFF unless IW_PROBE_IDLE=<out.json>: score the --init-from
    # weights on the validation loader per task (idle vs active arm, see probe_idle_arm)
    # and EXIT before the first training step. Single process.
    _probe_out = os.environ.get("IW_PROBE_IDLE", "")
    if _probe_out:
        if val_loader is None or not args.init_from:
            raise SystemExit("IW_PROBE_IDLE needs --val-every > 0 and --init-from")
        probe_idle_arm(step_mod, val_loader, dev, spec, ds.norm, _probe_out, log)
        return
    # Opt-in, OFF unless IW_PROBE_SLOTS=<out_prefix>: per-slot waypoint error + verb rows
    # of the --init-from weights on the holdout and IW_PROBE_SLOTS_TRAIN_BATCHES training
    # batches, then EXIT. Single process.
    # Opt-in, OFF unless IW_PROBE_LATENCY=<out.json>: deploy-path (cached decoder, bf16,
    # batch 1 -- run with --batch 1) latency per stage on held-out batches, then EXIT.
    _dr = os.environ.get("IW_DUMP_REF", "")
    if _dr:
        if val_loader is None or not args.init_from:
            raise SystemExit("IW_DUMP_REF needs --val-every > 0 and --init-from")
        dump_deploy_reference(step_mod, val_loader, dev, spec, _dr, log,
                              n=int(os.environ.get("IW_DUMP_REF_N", "8")))
        return
    # Opt-in, OFF unless IW_DUMP_SERVE_REF=<out.pkl>: deploy-server reference incl. the recent
    # buffer and the raw state row (dump_serve_reference), then EXIT. Single process.
    _dsr = os.environ.get("IW_DUMP_SERVE_REF", "")
    if _dsr:
        if val_loader is None or not args.init_from:
            raise SystemExit("IW_DUMP_SERVE_REF needs --val-every > 0 and --init-from")
        dump_serve_reference(step_mod, val_loader, dev, spec, _dsr, log,
                             n=int(os.environ.get("IW_DUMP_REF_N", "8")),
                             stride=int(os.environ.get("IW_DUMP_REF_STRIDE", "97")))
        return
    _pl = os.environ.get("IW_PROBE_LATENCY", "")
    if _pl:
        if val_loader is None or not args.init_from:
            raise SystemExit("IW_PROBE_LATENCY needs --val-every > 0 and --init-from")
        probe_latency(step_mod, val_loader, dev, spec, _pl, log,
                      n_iter=int(os.environ.get("IW_PROBE_LATENCY_ITERS", "30")))
        return
    _ps = os.environ.get("IW_PROBE_SLOTS", "")
    if _ps:
        if val_loader is None or not args.init_from:
            raise SystemExit("IW_PROBE_SLOTS needs --val-every > 0 and --init-from")
        _pn = getattr(ds, "proprio_norm", None)
        probe_slots(step_mod, val_loader, dev, spec, ds.norm, _ps + "_val.npz", log, pnorm=_pn)
        _ntr = int(os.environ.get("IW_PROBE_SLOTS_TRAIN_BATCHES", "128"))
        if _ntr > 0:
            probe_slots(step_mod, loader, dev, spec, ds.norm, _ps + "_train.npz", log,
                        max_batches=_ntr, pnorm=_pn)
        return
    # Opt-in, OFF unless IW_PROBE_VERB=<out_prefix>: verb confusion of the --init-from
    # weights on the holdout and on IW_PROBE_VERB_TRAIN_BATCHES training batches
    # (training loader, augmentation as trained), then EXIT. Single process.
    _pv = os.environ.get("IW_PROBE_VERB", "")
    if _pv:
        if val_loader is None or not args.init_from:
            raise SystemExit("IW_PROBE_VERB needs --val-every > 0 and --init-from")
        probe_verbs(step_mod, val_loader, dev, spec, _pv + "_val.npz", log)
        _ntr = int(os.environ.get("IW_PROBE_VERB_TRAIN_BATCHES", "128"))
        if _ntr > 0:
            probe_verbs(step_mod, loader, dev, spec, _pv + "_train.npz", log, max_batches=_ntr)
        return
    rl_it, rl_epoch, rl_clip_ema, rl_clip_acc = None, -1, 0.0, []
    # online RL: pass index within the current iteration's rollouts, iteration id,
    # "end this iteration now" (clip early stop), optimiser steps on this iteration
    rl_pass, online_it, online_force, online_steps = 0, -1, False, 0
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            if step >= total:
                break
            if step + 1 == _mem_a and not _mem_on and accelerator.is_main_process:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.memory._record_memory_history(max_entries=400000)
                _mem_on = True
            _pon = _prof_a <= step + 1 <= _prof_b
            if _pon and _prof is None and accelerator.is_main_process:
                _prof = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=False, with_stack=False)
                _prof.__enter__()
            if _pon:
                torch.cuda.synchronize()
                _ph = {"fetch": time.perf_counter() - _t_prev}
                _tp = time.perf_counter()
            if qf3:
                from imagewam.models.backbones.qwen_flux3_primitive import Prof as _QF3Prof
                _QF3Prof.on, _QF3Prof.acc, _QF3Prof.bwd_flux_done = bool(_pon), {}, 0.0
            t0 = time.perf_counter()
            b = to_device(batch, dev, spec)
            if rl_loader is not None or online is not None:
                rb = next(rl_it, None) if rl_it is not None else None
                if rb is None and online is not None and (
                        rl_loader is None or online_force
                        or rl_pass + 1 >= max(1, int(round(args.rl_epochs)))):
                    # new on-policy data from the current weights
                    rl_loader = rl_it = None
                    online_it, rl_ds, rl_loader, rl_sampler = _online_next(online_it + 1)
                    rl_pass, online_force, online_steps, rl_clip_ema = -1, False, 0, -1.0
                elif rb is None and online is not None:
                    pass                             # next pass over the same rollouts
                if rb is None:                       # first step, or a pass ended
                    rl_pass += 1
                    rl_epoch += 1
                    if rl_sampler is not None:
                        rl_sampler.set_epoch(rl_epoch)
                    rl_it = iter(rl_loader)
                    rb = next(rl_it)
                b["rl"] = rl_to_device(rb, dev, BOP)
            if _cot_sched:
                _lam = cot_lambda(step, float(args.lambda_cot), int(args.cot_until_step),
                                  int(args.cot_decay_steps))
                step_mod.w.cot = _lam
                if _lam == 0.0:
                    strip_cot_tail(b)
                    if not _cot_off_logged:
                        log("[cot] phase-out complete at step %d: lambda_cot 0, CoT tail no "
                            "longer in the sequence" % step)
                        _cot_off_logged = True
            if _pon:
                torch.cuda.synchronize()
                _ph["h2d"] = time.perf_counter() - _tp
                _tp = time.perf_counter()
            # the official VGGT loss warms its intrinsics term up over the run
            step_mod.recon_progress = step / max(1, total)
            if depth_loader is not None:
                b.update(build_depth_batch(depth_task_id, depth_loader, pb, depth_grid_hw,
                                           depth_batch, dev, depth_rng))
            # `accelerator.accumulate` replaces the old manual
            # `model.no_sync()` / `accum_i` bookkeeping: it decides internally
            # whether this micro-batch should skip the gradient sync, in a way
            # that is correct for BOTH plain DDP and DeepSpeed ZeRO (DDP's
            # `no_sync()` is not the right primitive under DeepSpeed).
            with accelerator.accumulate(model):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, parts, aux = model(b)
                if _pon:
                    torch.cuda.synchronize()
                    _ph["fwd"] = time.perf_counter() - _tp
                    _tp = time.perf_counter()
                # Scale so the accumulated gradient is the MEAN over the
                # effective batch, not the sum -- otherwise the effective
                # learning rate silently scales with grad_accum too.
                accelerator.backward(loss / args.grad_accum)
                if _pon:
                    torch.cuda.synchronize()
                    _ph["bwd"] = time.perf_counter() - _tp
                    if qf3:
                        # forward sub-phases + backward split at the Qwen<->FLUX3 boundary
                        for _k, _v in _QF3Prof.acc.items():
                            _ph[_k] = _v
                        _ph["fwd_rest"] = _ph["fwd"] - sum(_QF3Prof.acc.values())
                        if _QF3Prof.bwd_flux_done > 0:
                            _ph["bwd_flux3"] = _QF3Prof.bwd_flux_done - _tp
                            _ph["bwd_rest"] = _ph["bwd"] - _ph["bwd_flux3"]
                        _QF3Prof.on = False
                    _tp = time.perf_counter()
                if (vg and step == step0 and ds_plugin is None
                        and accelerator.num_processes == 1):
                    # A parameter the forward never reaches gets no gradient; on
                    # a multi-rank run that is a reducer error or a silent ZeRO
                    # quirk. The 1-GPU smoke is where it is visible -- list it.
                    _nog = [n for n, p in pol.geo_encoder.named_parameters()
                            if p.requires_grad and p.grad is None]
                    log("[geo] unfrozen VGGT params with NO grad after the first "
                        "backward: %d %s" % (len(_nog), _nog[:6]))
                if accelerator.sync_gradients:
                    gn = accelerator.clip_grad_norm_(trainable, args.clip)
                opt.step()
                # ONE scheduler step per OPTIMISER step, never per micro-batch.
                #
                # `opt` is prepared, so `AcceleratedOptimizer.step()` already
                # no-ops while accumulating. `sched` deliberately is NOT (see
                # the prepare() note above: an AcceleratedScheduler steps
                # num_processes times per call, which is its own disaster), so
                # nothing was compensating for accumulation here and the LR ran
                # `grad_accum` times ahead of `step`. Invisible at accum=1,
                # which is every run to date; caught at accum=2 by an 8-step
                # smoke printing lr 0.00e+00 where accum=1 printed 3.09e-05,
                # i.e. a 10-epoch cosine would have bottomed out in epoch 5.
                #
                # It also has to match the RESUME path, which replays exactly
                # `sd["step"]` scheduler steps.
                if accelerator.sync_gradients:
                    sched.step()
                opt.zero_grad(set_to_none=True)
            if _pon:
                torch.cuda.synchronize()
                _ph["opt"] = time.perf_counter() - _tp
                _ph["total"] = sum(_ph[k] for k in ("fetch", "h2d", "fwd", "bwd", "opt"))
                _ph["mem_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
                _prof_rows.append(dict(step=step + 1, rank=accelerator.process_index, **_ph))
                if step + 1 == _prof_b:
                    os.makedirs(os.path.join(args.out, "profile"), exist_ok=True)
                    with open(os.path.join(args.out, "profile", "phases_rank%d.jsonl"
                                           % accelerator.process_index), "w") as fh:
                        fh.writelines(json.dumps(r) + "\n" for r in _prof_rows)
                    if _prof is not None:
                        _prof.__exit__(None, None, None)
                        with open(os.path.join(args.out, "profile", "ops_rank0.txt"), "w") as fh:
                            fh.write(_prof.key_averages().table(
                                sort_by="self_cuda_time_total", row_limit=60))
                        _prof.export_chrome_trace(os.path.join(args.out, "profile", "trace_rank0.json"))
                        _prof = None
                    log("[profile] steps %d-%d phases (rank %d, mean s): %s" % (
                        _prof_a, _prof_b, accelerator.process_index,
                        {k: round(float(np.mean([r.get(k, np.nan) for r in _prof_rows])), 3)
                         for k in _prof_rows[-1] if k not in ("step", "rank")}))
                    if os.environ.get("IW_PROFILE_EXIT", "") == "1":
                        # profiling run: stop here, no final val / checkpoint
                        accelerator.wait_for_everyone()
                        return
            _t_prev = time.perf_counter()
            if "rl_clip" in parts:
                rl_clip_acc.append(parts["rl_clip"].detach().float().reshape(1))
            if not accelerator.sync_gradients:
                continue          # still accumulating; no optimiser step happened
            step += 1
            if _mem_on and step == _mem_b:
                os.makedirs(os.path.join(args.out, "profile"), exist_ok=True)
                torch.cuda.memory._dump_snapshot(os.path.join(args.out, "profile", "mem_snapshot.pickle"))
                torch.cuda.memory._record_memory_history(enabled=None)
                _mem_on = False
                log("[mem] snapshot steps %d-%d dumped; peak allocated %.1f GiB, reserved %.1f GiB" % (
                    _mem_a, _mem_b, torch.cuda.max_memory_allocated() / 2 ** 30,
                    torch.cuda.max_memory_reserved() / 2 ** 30))
            lval = float(loss.detach())
            hist.append(lval)
            if "rl_clip" in parts:
                # all ranks see the same reduced value, so they stop together
                # mean over this step's micro-batches, then over ranks
                _c = float(accelerator.reduce(torch.cat(rl_clip_acc).mean().reshape(1), "mean"))
                rl_clip_acc = []
                rl_clip_ema = _c if (step == 1 or rl_clip_ema < 0) else 0.9 * rl_clip_ema + 0.1 * _c
                online_steps += 1
                if (online is not None and args.rl_max_clipfrac > 0 and online_steps > 5
                        and rl_clip_ema > args.rl_max_clipfrac):
                    log("[online] iter %d: clip-fraction EMA %.3f > %.3f after %d steps -- "
                        "rollouts spent, collecting the next iteration"
                        % (online_it, rl_clip_ema, args.rl_max_clipfrac, online_steps))
                    online_force, rl_it = True, None
                elif (online is None and args.rl_max_clipfrac > 0 and step > 20
                        and rl_clip_ema > args.rl_max_clipfrac):
                    log("[rl] EARLY STOP at step %d: clip-fraction EMA %.3f > %.3f -- the "
                        "policy has left the rollouts' trust region"
                        % (step, rl_clip_ema, args.rl_max_clipfrac))
                    total = step

            if not np.isfinite(lval):
                log("[FATAL] non-finite loss at step %d: %s" % (step, {k: float(v) for k, v in parts.items()}))
                accelerator.wait_for_everyone()
                sys.exit(3)

            if step % args.log_every == 0 or step < 3:
                # the step's own time, BEFORE the logging metrics below (the flow head's
                # waypoint error samples the slots -- several head passes -- and used to be
                # counted into the printed step time)
                torch.cuda.synchronize()
                _t_step = time.perf_counter() - t0
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    med, p90 = step_mod.waypoint_error_mm(aux["enc"], b, ds.norm)
                em = b["elem_mask"]
                acc = (aux["enc"]["verb_logits"].argmax(-1) == b["verb_id"])[em].float().mean()
                # Same column, different unit and different row of log_std --
                # on a chunk head the waypoint row is untrained and its
                # normaliser std is the 1.0 default, so reading it printed a
                # constant that looked like a calibrated sigma.
                if args.slot_objective != "gauss":
                    # slot_gauss is FROZEN under flow/l2 (see the ablate note
                    # above), so its log_std sits at its init forever. Printing
                    # that reads as a perfectly stable calibration rather than
                    # as a parameter nothing is training -- the same way the
                    # untrained SLOT_WAYPOINT row once printed a constant
                    # "367.9 mm" on chunk runs.
                    sd_wp, sd_unit = float("nan"), ""
                elif spec.is_chunk:
                    sd_wp, sd_unit = sigma_chunk_mrad(pol, ds.norm), "mrad"
                else:
                    sd_wp, sd_unit = sigma_wp_mm(pol, ds.norm), "mm"
                # The unit is a %s FIELD, not string concatenation: `%` binds
                # tighter than `+`, so "..." + unit + "...%4.2fs" % (...) would
                # format only the last fragment against the whole tuple.
                log("  ep %d step %5d/%d  loss %7.4f  slot %7.4f  wp %6.1f/%6.1f mm  "
                    "sd %5.1f%-4s  verb %6.4f  acc %3.0f%%  |g| %6.2f  lr %.2e  %4.2fs"
                    % (epoch, step, total, lval, float(parts["slot"].detach()), med, p90,
                       sd_wp, sd_unit, float(parts["verb"].detach()), 100 * float(acc),
                       float(gn), sched.get_last_lr()[0], _t_step)
                    # `parts` has no "depth" key when the branch is off
                    # (`--depth-root` unset), so the field is appended rather
                    # than added to the format string.
                    + ("  vid %7.4f" % float(parts["video"].detach()) if "video" in parts else "")
                    + ("  dpt %7.4f" % float(parts["depth"].detach()) if "depth" in parts else "")
                    + ("  dsem %6.4f" % float(parts["dsem"].detach())
                       if "dsem" in parts else "")
                    + ("  ddep %6.4f" % float(parts["ddepth"].detach())
                       if "ddepth" in parts else "")
                    + ("  dali %6.4f" % float(parts["dalign"].detach())
                       if "dalign" in parts else "")
                    # the position-only baseline dali must beat (see the train step)
                    + (" (base %6.4f)" % float(parts["dalign_base"].detach())
                       if "dalign_base" in parts else "")
                    # LingBot align losses, UNweighted (depth / element-end depth / video)
                    + ("  al %.4f/%.4f/%.4f" % tuple(float(parts[k].detach()) for k in
                                                     ("al_depth", "al_fdepth", "al_video"))
                       if "al_depth" in parts else "")
                    # latent-CoT CE (weighted total, then state / decision groups)
                    + ("  cot %6.4f (A %.3f B %.3f)" % (
                        float(parts["cot"].detach()), float(parts["cot_a"]),
                        float(parts["cot_b"])) if "cot" in parts else "")
                    # --obs-mask-p: masked samples' own slot MSE / how many
                    + ("  om %.4f (n %d)" % (float(parts["slot_om"]), int(parts["n_om"]))
                       if "slot_om" in parts else "")
                    # geo gates: mean |g| / max |g| over the tower blocks. 0 at
                    # init; staying ~0 means the stream is not used.
                    + ("  geo %.3f/%.3f" % (float(pol.geo.gate.detach().abs().mean()),
                                            float(pol.geo.gate.detach().abs().max()))
                       if getattr(pol, "geo", None) is not None and pol.geo.gate is not None
                       else "")
                    # joint geo: attention mass on VGGT keys, mean / min / max
                    # over blocks (of the last forward on this rank)
                    + ("  gmass %.3f/%.3f/%.3f" % (float(pol.geo.last_mass.mean()),
                                                  float(pol.geo.last_mass.min()),
                                                  float(pol.geo.last_mass.max()))
                       if getattr(pol, "geo", None) is not None
                       and getattr(pol.geo, "last_mass", None) is not None else "")
                    # VGGT-Omega's own loss (unweighted total; camera / depth /
                    # point; depth abs_rel and d1; share of pixels whose render
                    # agreed with the training frame)
                    + ("  rec %.3f (cam %.3f dep %.3f pt %.3f | absrel %.3f d1 %.3f | agree %.3f)"
                       % tuple(float(parts[k]) for k in ("recon", "rc_cam", "rc_dep", "rc_pt",
                                                         "rc_absrel", "rc_d1", "rc_agree"))
                       if "recon" in parts else "")
                    + ("  rl %7.4f (clip %.3f ema %.3f akl %.4f d+ %+.3f d- %+.3f |dverb| %.3f "
                       "|A| %.3f)" % (
                        float(parts["rl"].detach()), float(parts["rl_clip"]), rl_clip_ema,
                        float(parts["rl_akl"]), float(parts["rl_dpos"]),
                        float(parts["rl_dneg"]), float(parts["rl_dverb"]),
                        float(parts["rl_adv"]))
                       if "rl" in parts else "")
                    + ("  con %.4f (v %.4f s %.4f)" % (
                        float(parts["rl_con"].detach()), float(parts["rl_conv"]),
                        float(parts["rl_cons"]))
                       if "rl_con" in parts else "")
                    + ("  |g| bc %.3g ppo %.3g con@1 %.3g cos %+.3f" % (
                        float(parts["rl_gbc"]), float(parts["rl_gppo"]),
                        float(parts["rl_gcon"]), float(parts["rl_gcos"]))
                       if "rl_gcon" in parts else "")
                    + "  %4.1fG" % (torch.cuda.max_memory_allocated() / 2 ** 30)
                    + "  h%.0fG" % host_mem_gb()[0])

            if args.save_every and step % args.save_every == 0:
                # Bracketed because job 4599 died INSIDE this block --
                # ckpt_009000.pt stopped at 257 MB of 9.2 GB, while the
                # eight saves before it had succeeded. The pair of
                # readings separates "the save spike grew" from "the
                # baseline it lands on grew": different fixes.
                log_host_mem(log, "before save step %d" % step)
                # A resumable checkpoint is ~28 GB here (2.3B fp32 weights plus
                # two AdamW moments), so they are ROTATED. Without that, ten
                # epochs at save_every=500 writes 14 of them and fills the disk
                # somewhere in the middle of the night.
                #
                # `get_state_dict` is a COLLECTIVE call under DeepSpeed (it
                # gathers every rank's shard), so every rank must call it --
                # only the write to disk below is rank-0-only.
                full_sd = accelerator.get_state_dict(model)
                if accelerator.is_main_process:
                    policy_sd = _strip_policy(full_sd)
                    path = os.path.join(args.out, "ckpt_%06d.pt" % step)
                    # The policy goes out in bf16 and the optimiser state is OPT-IN.
                    # torch.save needs the whole thing in host RAM, and fp32 weights
                    # plus two AdamW moments is a 28 GB spike on rank 0 -- on top of
                    # every worker's own memory. That spike is what the OOM killer
                    # took the first run for.
                    blob = {"policy": {k: (v.to("cpu", torch.bfloat16) if v.is_floating_point()
                                           else v.cpu()) for k, v in policy_sd.items()},
                            "step": step, "epoch": epoch,
                            "args": vars(args), "spec": spec_json,
                            "layer_map": (list(tower_cfg.layer_map) if tower_cfg else None),
                            "normalizer": ds.norm.to_json(),
                            # The FROZEN teacher projection. Without it a
                            # resumed or re-evaluated run would refit its own
                            # PCA and two runs would be scored against
                            # different 64-dim spaces -- a difference that
                            # shows up nowhere.
                            **distill_blob(),
                            "proprio_normalizer": (None if ds.proprio_norm is None
                                                   else ds.proprio_norm.to_json()),
                            "bop": BOP}
                    if args.save_optimizer:
                        if accelerator.distributed_type == "DEEPSPEED":
                            log("[ckpt] --save-optimizer ignored under DeepSpeed: "
                                "opt.state_dict() here would be this rank's LOCAL "
                                "ZeRO shard, not the full state, and saving that as "
                                "if it were complete is worse than not saving it. "
                                "Use DeepSpeed's own checkpoint format for exact "
                                "resume under ZeRO.")
                        else:
                            blob["opt"] = opt.state_dict()
                            blob["sched"] = sched.state_dict()
                    torch.save(blob, path)
                    del blob
                    old_ckpts = sorted(g for g in os.listdir(args.out)
                                       if g.startswith("ckpt_") and g[5:11].isdigit())
                    for g in old_ckpts[:-args.keep_ckpts]:
                        os.remove(os.path.join(args.out, g))
                    log("[ckpt] %s (%.1f GB, keeping %d)"
                        % (path, os.path.getsize(path) / 2 ** 30, args.keep_ckpts))
                del full_sd
                log_host_mem(log, "after save step %d" % step)

            # ALL ranks: the metric sums are all-reduced inside.
            if val_loader is not None and step % args.val_every == 0:
                log_host_mem(log, "before val step %d" % step)
                m = run_validation(step_mod, val_loader, dev, spec, ds.norm, accelerator,
                                   depth_loader=depth_loader_val, depth_grid_hw=depth_grid_hw,
                                   depth_task_id=depth_task_id, depth_batch=depth_batch,
                                   depth_rng=depth_rng_val, pb=pb,
                                   depth_val_steps=args.depth_val_steps)
                log("[val] step %d  loss %.4f  verb acc %.1f%%  wp %.1f/%.1f mm%s  (%d verbs, %.0fs)"
                    % (step, m["loss"], 100 * m["verb_acc"], m["wp_med_mm"], m["wp_p90_mm"],
                       _depth_val_str(m) + _anchor_val_str(m)
                       + ("  cot A %.3f B %.3f" % (m["cot_a"], m["cot_b"])
                          if "cot_a" in m else ""), m["n_verb"], m["seconds"]))
                if is_main():
                    with open(os.path.join(args.out, "val_log.jsonl"), "a") as f:
                        f.write(json.dumps({"step": step, "epoch": epoch, **m}) + "\n")
                # BEST-so-far checkpoint, selected on the held-out waypoint error.
                #
                # `get_state_dict` GATHERS across ranks under ZeRO, so every rank
                # must reach it -- the decision is safe to make outside a rank
                # guard because `wp_med_mm` comes out of an all-reduce and is
                # bit-identical everywhere. Only the disk write is rank 0.
                wp_now = m.get("wp_med_mm", float("nan"))
                if args.save_best and np.isfinite(wp_now) and wp_now < best_wp[0]:
                    prev, best_wp[0] = best_wp[0], float(wp_now)
                    full_sd = accelerator.get_state_dict(model)
                    if accelerator.is_main_process:
                        pol_sd = _strip_policy(full_sd)
                        blob = {"policy": {k: (v.to("cpu", torch.bfloat16)
                                               if v.is_floating_point() else v.cpu())
                                           for k, v in pol_sd.items()},
                                "step": step, "epoch": epoch,
                                "args": vars(args), "spec": spec_json,
                            "layer_map": (list(tower_cfg.layer_map) if tower_cfg else None),
                                "normalizer": ds.norm.to_json(),
                                **distill_blob(),
                                "proprio_normalizer": (None if ds.proprio_norm is None
                                                       else ds.proprio_norm.to_json()),
                                "bop": BOP,
                                # why this one was kept, so a later reader does not
                                # have to go back to val_log.jsonl to find out
                                "val": dict(m), "selected_on": "wp_med_mm"}
                        tmp = os.path.join(args.out, "ckpt_best.pt.tmp")
                        torch.save(blob, tmp)
                        os.replace(tmp, os.path.join(args.out, "ckpt_best.pt"))
                        del blob
                        log("[ckpt] best so far: step %d, holdout wp %.1f mm "
                            "(was %s) -> ckpt_best.pt"
                            % (step, wp_now, "inf" if prev == float("inf")
                               else "%.1f" % prev))
                    del full_sd
        if step >= total:
            break

    # The run ended because the epochs ran out, not because `total` was
    # reached -- which is only correct when one epoch really is
    # `steps_per_epoch` optimiser steps. It silently was not for four separate
    # jobs (4102/4128/4130/4133): `step` advanced 1/world as fast as the loader
    # iterated, so ten epochs ended around step `total/world`, with the cosine
    # already at lr 0. Loud on purpose: nothing else in the log distinguishes
    # "trained the planned schedule" from "trained a tenth of it".
    if step < 0.98 * total:
        log("[warn] only %d of %d planned steps ran: %d epochs x %d steps/epoch "
            "ends short by %.1fx. Training is NOT the schedule the config describes "
            "-- check that `steps/epoch` matches what one pass over the loader "
            "actually produces." % (step, total, args.epochs, steps_per_epoch,
                                    total / max(1, step)))

    if val_loader is not None:
        m = run_validation(step_mod, val_loader, dev, spec, ds.norm, accelerator,
                           depth_loader=depth_loader_val, depth_grid_hw=depth_grid_hw,
                           depth_task_id=depth_task_id, depth_batch=depth_batch,
                           depth_rng=depth_rng_val, pb=pb,
                           depth_val_steps=args.depth_val_steps)
        log("[val] final step %d  loss %.4f  verb acc %.1f%%  wp %.1f/%.1f mm%s"
            % (step, m["loss"], 100 * m["verb_acc"], m["wp_med_mm"], m["wp_p90_mm"],
               _depth_val_str(m) + _anchor_val_str(m)))
        if is_main():
            with open(os.path.join(args.out, "val_log.jsonl"), "a") as f:
                f.write(json.dumps({"step": step, "final": True, **m}) + "\n")

    if online is not None:
        online.close()
    # Collective under DeepSpeed (gathers every rank's shard); every rank
    # must call it, only rank 0 writes.
    full_sd = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        policy_sd = _strip_policy(full_sd)
        path = os.path.join(args.out, "ckpt_final.pt")
        torch.save({"policy": {k: v.to(torch.bfloat16) if v.is_floating_point() else v
                               for k, v in policy_sd.items()},
                    "step": step, "args": vars(args), "spec": spec_json,
                            "layer_map": (list(tower_cfg.layer_map) if tower_cfg else None),
                    "normalizer": ds.norm.to_json(),
                    "proprio_normalizer": (None if ds.proprio_norm is None
                                           else ds.proprio_norm.to_json()),
                    # The frozen teacher projection. The periodic and best
                    # saves always carried it; this one did not, so anything
                    # resumed from ckpt_final (a fine-tune, the gradient probe)
                    # silently REFIT the basis -- a different target for the
                    # same head, found 2026-09-23 when the probe printed a PCA
                    # fit instead of "projection RESTORED".
                    **distill_blob(),
                    "bop": BOP}, path)
        log("[done] %d steps in %.1f min -> %s"
            % (step, (time.perf_counter() - t_start) / 60, path))
    accelerator.wait_for_everyone()
    return 0


if __name__ == "__main__":
    sys.exit(main())
