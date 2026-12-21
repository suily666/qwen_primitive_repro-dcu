import logging
import json
import gc
import inspect
import os
import re
import shutil
from math import ceil, isfinite
from pathlib import Path
import time

import numpy as np
import torch
from accelerate import Accelerator
from omegaconf import DictConfig
from PIL import Image
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .utils.fs import ensure_dir
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = get_logger(__name__)


# A metric `X` may be accompanied by `n_X`, the number of supervised items
# behind it on that rank.  When the pair is present the trainer reports the
# TOKEN-WEIGHTED global mean (sum of per-rank sum / sum of per-rank count)
# accumulated over the whole `log_every` window, instead of an unweighted mean
# of per-rank means.  The counts themselves are logged to W&B (they are the
# coverage curve) but kept out of the console line.
METRIC_COUNT_PREFIX = "n_"


# 名字含以下关键字的参数视为 action 分支（新初始化模块），享受全量 lr；
# 其余可训练参数视为 backbone（预训练权重），lr 乘以 backbone_lr_scale。
# 与 imagewam.py apply_trainable_policy 的 is_act 清单保持一致。
ACTION_PARAM_NAME_KEYWORDS = (
    "act_branch",
    "act_tower",
    "act_mot",
    "norm_mot_act",
    "action_token_encoder",
    "action_encoder",
    "action_head",
    "proprio_encoder",
    # Reason pathway: newly initialised, so full lr. Left out, they would be
    # scaled by backbone_lr_scale as if they were pretrained weights and
    # barely move -- without any error.
    "reason_latent_embed",
    # Embodiment conditioning (slot hypernetwork + global FiLM): newly
    # initialised for the same reason, and the FiLM branch starts at exactly
    # zero, so a backbone-scaled lr would leave it there.
    "embodiment",
)


def _batch_reason_value(value):
    """Give one reason field the shape `default_collate` would have given it.

    Training reaches the model through a DataLoader, so every reason field
    arrives as a length-B list (strings) or a [B] tensor (ints).  Evaluation
    builds its batch by hand from `val_dataset[i]`, so it has to reproduce
    that shape: the model indexes these per sample (`val[b]`), and a bare
    string handed through unbatched silently yields its b-th CHARACTER, while
    a bare int is not subscriptable at all.  Already-batched values (list, or
    tensor with a batch dim) pass through, since `_to_batched_eval_sample`
    accepts both shapes for every other field too.
    """
    if torch.is_tensor(value):
        return value if value.ndim >= 1 else value.unsqueeze(0)
    if isinstance(value, str):
        return [value]
    if isinstance(value, (bool, int, float)):
        return torch.tensor([value])
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


# Where the reason columns start in an eval metric row.  Columns 0..6 are the
# loss/PSNR/SSIM block that is mean-reduced as a slice, 7..9 are the action
# triple, 10 is the post-lambda reason aggregate, and every configured reason
# field then contributes the pair (ce * n_tokens, n_tokens).  The reduce below
# indexes by this constant, so the layout is stated once rather than twice.
REASON_COL_BASE = 11


def reason_metric_cols(info: dict, fields) -> list:
    """Per-field reason CE columns for one eval sample.

    `loss_reason_<f>` is NaN when the sample supervised none of that field,
    and `NaN * 0` is NaN, not 0 -- a single such sample would poison the
    gathered sum for that field across every rank.  So the guard is on the
    token count and the product is never formed without it.

    Every field contributes its pair unconditionally.  The rows are gathered
    as ONE tensor, so a rank whose sample happened to carry no `grounding`
    box must still emit the pair or the gather shapes disagree -- the same
    hazard that deadlocked training on 2026-08-28, one layer down.
    """
    cols = []
    for name in fields:
        n_tok = float(info.get(f"n_loss_reason_{name}", 0.0) or 0.0)
        ce = float(info.get(f"loss_reason_{name}", float("nan")))
        if n_tok > 0.0 and isfinite(ce):
            cols.extend([ce * n_tok, n_tok])
        else:
            cols.extend([0.0, 0.0])
    return cols


def reduce_reason_metrics(gathered, fields) -> dict:
    """Token-weighted per-field CE over all gathered eval rows.

    Token-weighted, not a mean of per-sample means: `plan` and `memory` are
    gated fields, so a sample holding 2 tokens must not count as much as one
    holding 200.  That is the regime where an unweighted mean is worst, and it
    is the regime these two fields are always in.

    A field the whole val split never supervised reports NaN, never 0.0 --
    0.0 is a real and excellent CE and would read as "solved".
    """
    out = {"val_loss_reason": float(gathered[:, 10].mean().item())}
    for i, name in enumerate(fields):
        ce_sum = float(gathered[:, REASON_COL_BASE + 2 * i].sum().item())
        n_sum = float(gathered[:, REASON_COL_BASE + 2 * i + 1].sum().item())
        out[f"val_reason_{name}"] = ce_sum / n_sum if n_sum > 0.0 else float("nan")
        out[f"val_reason_n_{name}"] = n_sum
    return out


def _norm_reason_text(value) -> str:
    """Whitespace-normalised comparison form for one reason field."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = value[0] if len(value) else ""
    return " ".join(str(value).split())


def _norm_host_ctx(value) -> str:
    """Unwrap the batched host context WITHOUT touching its whitespace.

    Deliberately not `_norm_reason_text`: the plan is a multi-line block whose
    newlines and `[x]/[>]/[ ]` column are what the model was trained on.
    Collapsing them would hand evaluation a layout training never saw.
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        value = value[0] if len(value) else ""
    return str(value or "")


def cot_col_base(fields) -> int:
    """Where the self-decoded-CoT triples start, after the CE pairs."""
    return REASON_COL_BASE + 2 * len(fields)


def cot_metric_cols(pred_fields, sample, fields) -> list:
    """Score the SELF-DECODED CoT against the annotation.

    The teacher-forced CE structurally cannot answer this.  It scores the next
    token given the CORRECT prefix, so a field whose template the model has
    memorised reads ~1e-4 whether or not what it writes on its own is right --
    and at deployment the model reads its OWN previous output, never the
    annotation.  Here it wrote the whole span itself, so the comparison is
    against what actually gets fed back in the loop.

    Three columns per field: scoreable (the annotation has this field at all),
    emitted (the decode produced it), exact (normalised strings match).  A
    field with no ground truth scores nothing rather than counting as a miss --
    `plan` and `memory` are gated and absent from most samples, and charging
    the model for not emitting a field nobody asked for would make the rate
    track the gating, not the model.
    """
    cols = []
    for name in fields:
        gt = _norm_reason_text(sample.get(f"reason_{name}"))
        if not gt:
            cols.extend([0.0, 0.0, 0.0])
            continue
        got = _norm_reason_text((pred_fields or {}).get(name))
        cols.extend([1.0, 1.0 if got else 0.0, 1.0 if got == gt else 0.0])
    return cols


def reduce_cot_metrics(gathered, fields) -> dict:
    """Emit/exact rates over the gathered rows, denominated in scoreable samples."""
    base = cot_col_base(fields)
    out = {}
    for i, name in enumerate(fields):
        n = float(gathered[:, base + 3 * i].sum().item())
        emit = float(gathered[:, base + 3 * i + 1].sum().item())
        exact = float(gathered[:, base + 3 * i + 2].sum().item())
        out[f"cot_n_{name}"] = n
        # NaN, not 0.0, when nothing was scoreable -- 0.0 is a real rate and
        # would read as "the model never gets this right".
        out[f"cot_emit_{name}"] = emit / n if n > 0.0 else float("nan")
        out[f"cot_exact_{name}"] = exact / n if n > 0.0 else float("nan")
    return out


def build_optimizer_param_groups(named_params, learning_rate: float, backbone_lr_scale: float):
    """Build AdamW param groups with a reduced lr for pretrained backbone weights.

    named_params: iterable of (name, param). Returns a flat param list when
    backbone_lr_scale == 1.0 (keeps optimizer state layout unchanged for
    existing runs), otherwise [backbone group, action group].
    """
    if float(backbone_lr_scale) == 1.0:
        return [p for _, p in named_params]
    backbone_params = [
        p for n, p in named_params if not any(k in n for k in ACTION_PARAM_NAME_KEYWORDS)
    ]
    action_params = [
        p for n, p in named_params if any(k in n for k in ACTION_PARAM_NAME_KEYWORDS)
    ]
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": learning_rate * float(backbone_lr_scale)})
    if action_params:
        groups.append({"params": action_params, "lr": learning_rate})
    return groups


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        # Optional dataloader knobs (default: PyTorch defaults)
        self.prefetch_factor = (
            int(cfg.prefetch_factor) if getattr(cfg, "prefetch_factor", None) is not None else None
        )
        self.persistent_workers = bool(getattr(cfg, "persistent_workers", False))
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.keep_latest_state_only = bool(getattr(cfg, "keep_latest_state_only", False))
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.eval_num_samples = max(int(getattr(cfg, "eval_num_samples", 1)), 1)
        # Decode the CoT once per eval sample WITHOUT teacher forcing, to score
        # the self-generated content.  Costs one greedy forward per token on
        # top of a ~10s eval; it is the only measurement of the thing the CE
        # cannot see.  Ignored on stacks with no reason pathway.
        self.eval_decode_reason = bool(getattr(cfg, "eval_decode_reason", False))
        self.rank_timer_every = int(getattr(cfg, "rank_timer_every", 0) or 0)
        self.rank_timer_sync_cuda = bool(getattr(cfg, "rank_timer_sync_cuda", True))
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        
        self.resume = cfg.resume
        self._weights_resume_loaded_before_prepare = False
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)
        tb_cfg = cfg.get("tensorboard")
        self.tensorboard_enabled = bool(tb_cfg and tb_cfg.get("enabled", False))

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )
        
        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            self.accelerator.state.deepspeed_plugin.deepspeed_config.get("zero_optimization", {}).get("stage", "unknown"),
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        # Opt-in: a protocol that fixes the GLOBAL batch (the PatchWAM C2R run is
        # 256) cannot be expressed by per-GPU batch_size/accumulation alone,
        # because the product depends on how many ranks the launch happened to
        # get.  Unset (the default) checks nothing.
        expected_global = getattr(cfg, "expected_global_batch_size", None)
        if expected_global is not None:
            actual_global = (int(cfg.batch_size) * self.gradient_accumulation_steps
                             * int(self.accelerator.num_processes))
            if actual_global != int(expected_global):
                raise ValueError(
                    f"expected_global_batch_size={int(expected_global)} but batch_size "
                    f"{int(cfg.batch_size)} x gradient_accumulation_steps "
                    f"{self.gradient_accumulation_steps} x world_size "
                    f"{int(self.accelerator.num_processes)} = {actual_global}. Change NNODES/"
                    f"GPU_PER_NODE or gradient_accumulation_steps.")
            logger.info("global batch %d matches expected_global_batch_size", actual_global)
        if self.accelerator.is_main_process:
            logger.info(
                "[mem-init] main pid=%d IMAGEWAM_MEM_TRIM_EVERY=%s "
                "IMAGEWAM_M_TRIM_THRESHOLD=%s IMAGEWAM_M_MMAP_THRESHOLD=%s "
                "IMAGEWAM_M_TOP_PAD=%s MALLOC_ARENA_MAX=%s",
                os.getpid(),
                os.environ.get("IMAGEWAM_MEM_TRIM_EVERY", "<unset>"),
                os.environ.get("IMAGEWAM_M_TRIM_THRESHOLD", "<unset>"),
                os.environ.get("IMAGEWAM_M_MMAP_THRESHOLD", "<unset>"),
                os.environ.get("IMAGEWAM_M_TOP_PAD", "<unset>"),
                os.environ.get("MALLOC_ARENA_MAX", "<unset>"),
            )
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # This keeps DiT (+ optional proprio encoder) as trainable when ZeRO builds optimizer state.
        self._apply_dit_only_train_mode(self.model)
        self._load_weights_checkpoint_before_prepare()
        trainable_named = [(n, p) for n, p in self.model.dit.named_parameters() if p.requires_grad]
        proprio_encoder = getattr(self.model, "proprio_encoder", None)
        if proprio_encoder is not None:
            trainable_named.extend(
                (f"proprio_encoder.{n}", p)
                for n, p in proprio_encoder.named_parameters()
                if p.requires_grad
            )
        if not trainable_named:
            raise ValueError("No trainable parameters found after applying trainable policy.")
        self.backbone_lr_scale = float(getattr(cfg, "backbone_lr_scale", 1.0))
        # Opt-in: a model that defines `optimizer_param_groups(lr)` sets its own per-module
        # rates (VGGT-WAM: pretrained VGGT at x0.1). Every other model takes the path below.
        model_param_groups = getattr(self.model, "optimizer_param_groups", None)
        if callable(model_param_groups):
            if self.backbone_lr_scale != 1.0:
                raise ValueError("backbone_lr_scale is ignored by a model with optimizer_param_groups")
            param_groups = model_param_groups(self.learning_rate)
            grouped = {id(p) for g in param_groups for p in g["params"]}
            if grouped != {id(p) for _, p in trainable_named}:
                raise ValueError("optimizer_param_groups does not cover exactly the trainable set")
        else:
            param_groups = build_optimizer_param_groups(
                trainable_named, self.learning_rate, self.backbone_lr_scale
            )
        if self.backbone_lr_scale != 1.0:
            logger.info(
                "backbone_lr_scale=%.4g: backbone %d tensors @ lr=%.2e, action %d tensors @ lr=%.2e",
                self.backbone_lr_scale,
                len(param_groups[0]["params"]) if param_groups else 0,
                param_groups[0]["lr"] if param_groups else 0.0,
                len(param_groups[1]["params"]) if len(param_groups) > 1 else 0,
                param_groups[1]["lr"] if len(param_groups) > 1 else 0.0,
            )
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )
        
        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps_cfg = getattr(cfg, "warmup_steps", None)
        warmup_steps = int(total_train_steps * 0.05) if warmup_steps_cfg is None else int(warmup_steps_cfg)
        logger.info(
            "Scheduler setup: type=%s total_train_steps=%d warmup_steps=%d",
            cfg.lr_scheduler_type,
            total_train_steps,
            warmup_steps,
        )
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self._raw_model = self.model
        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        # Optional torch.compile of the expert (opt-in via env). Done after
        # prepare so optimizer param groups / state_dict keys stay clean.
        self._torch_compile_enabled = os.environ.get("IMAGEWAM_TORCH_COMPILE", "0") == "1"
        if self._torch_compile_enabled:
            compile_mode = os.environ.get("IMAGEWAM_TORCH_COMPILE_MODE", "default")
            logger.info("torch.compile(model.dit) enabled: mode=%s dynamic=True", compile_mode)
            self._raw_model.dit = torch.compile(self._raw_model.dit, mode=compile_mode, dynamic=True)
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self.tb_writer = None
        self._init_tensorboard()
        self._resume_or_load_checkpoint()

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _unwrap_model(self):
        # accelerate's unwrap_model cannot handle nested torch.compile
        # (has_compiled_regions -> KeyError: '_orig_mod'), so when compile is
        # enabled return the pre-prepare reference (same object DS wraps).
        if getattr(self, "_torch_compile_enabled", False):
            return self._raw_model
        return self.accelerator.unwrap_model(self.model)

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _init_tensorboard(self):
        if not self.tensorboard_enabled or not self.accelerator.is_main_process:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as e:
            raise ImportError(
                "TensorBoard logging is enabled in config (`tensorboard.enabled=true`) but tensorboard is not installed."
            ) from e
        tb_dir = os.path.join(self.output_dir, "tensorboard")
        self.tb_writer = SummaryWriter(log_dir=tb_dir)
        logger.info("Initialized TensorBoard writer: %s", tb_dir)

    def _log_metrics(self, payload: dict):
        if self.wandb_run is not None:
            self.wandb_run.log(payload, step=self.global_step)
        if self.tb_writer is not None:
            for key, value in payload.items():
                self.tb_writer.add_scalar(key, value, self.global_step)

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        loader_kwargs = dict(
            dataset=dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )
        if self.num_workers > 0:
            if self.prefetch_factor is not None:
                loader_kwargs["prefetch_factor"] = self.prefetch_factor
            # persistent_workers avoids re-forking 24 workers every epoch boundary
            # (which is both slow and visually looks like a memory leak as RSS
            # ramps from ~0 again on each restart).
            loader_kwargs["persistent_workers"] = self.persistent_workers
        # 混合语料数据集自带专用 collate (action/caption 键集合不同)。
        if hasattr(dataset, "collate_fn") and dataset.collate_fn is not None:
            loader_kwargs["collate_fn"] = dataset.collate_fn
        if self.accelerator.is_main_process:
            logger.info(
                "[loader] num_workers=%d batch_size=%d pin_memory=%s "
                "prefetch_factor=%s persistent_workers=%s",
                self.num_workers,
                self.batch_size,
                loader_kwargs["pin_memory"],
                loader_kwargs.get("prefetch_factor", "<default=2>"),
                loader_kwargs.get("persistent_workers", False),
            )
        return DataLoader(**loader_kwargs)

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            # 本环境 torch 的 CosineAnnealingLR 不支持 list 形式的 eta_min,
            # 用各组最小 base lr 的 1% 作为统一地板(backbone 组仍是 0.01x,
            # action 组地板从 1e-6 变为 1e-7,差异可忽略)。
            group_lrs = [float(g["lr"]) for g in self.optimizer.param_groups]
            eta_min = min(group_lrs) * 0.01
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=eta_min,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )
    
    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _rank_timer_sync(self, enabled: bool):
        if not enabled or not self.rank_timer_sync_cuda:
            return
        if self.accelerator.device.type == "cuda":
            torch.cuda.synchronize(self.accelerator.device)

    def _gather_rank_timer_stats(self, timings: dict[str, float], device: torch.device):
        names = ("data", "forward", "backward", "optimizer", "metrics", "total")
        local = torch.tensor(
            [float(timings.get(name, 0.0)) for name in names],
            device=device,
            dtype=torch.float32,
        )
        gathered = self.accelerator.gather(local).reshape(self.accelerator.num_processes, len(names))
        return names, gathered.detach().cpu()

    @staticmethod
    def _format_rank_timer_stats(names, stats: torch.Tensor) -> str:
        parts = []
        for idx, name in enumerate(names):
            values = stats[:, idx]
            max_rank = int(torch.argmax(values).item())
            parts.append(
                f"{name}=mean:{values.mean().item():.3f}s "
                f"min:{values.min().item():.3f}s "
                f"max:r{max_rank}:{values[max_rank].item():.3f}s"
            )
        return " | ".join(parts)

    def _maybe_log_omnigen2_forward_profile(self, device: torch.device):
        model = self._unwrap_model()
        profile_tensor = getattr(model, "_last_omnigen2_forward_profile_tensor", None)
        if profile_tensor is None:
            return

        profile_tensor = profile_tensor.detach().to(device=device, dtype=torch.float32)
        gathered = self.accelerator.gather(profile_tensor)
        num_ranks = max(int(self.accelerator.num_processes), 1)
        if gathered.numel() % num_ranks != 0:
            if self.accelerator.is_main_process:
                logger.warning(
                    "Cannot format OmniGen2 forward profile: gathered shape=%s num_ranks=%d",
                    tuple(gathered.shape),
                    num_ranks,
                )
            return
        gathered = gathered.reshape(num_ranks, -1).detach().cpu()
        if not self.accelerator.is_main_process:
            return

        phase_names = list(getattr(model, "_last_omnigen2_forward_profile", {}).get("phase_names", []))
        if not phase_names:
            phase_names = ["build_inputs", "noise_sched", "video_pre", "action_pre", "mask", "mot", "post_loss"]
        num_phases = len(phase_names)
        expected = 2 * num_phases + 10
        if gathered.shape[1] < expected:
            logger.warning("OmniGen2 forward profile is too short: shape=%s expected>=%d", tuple(gathered.shape), expected)
            return

        meta = gathered[:, 2 * num_phases :]
        should_log = bool(torch.any(meta[:, 1] > 0.5).item())
        if not should_log:
            return

        durations = gathered[:, :num_phases]
        arrivals = gathered[:, num_phases : 2 * num_phases]
        parts = []
        for idx, name in enumerate(phase_names):
            values = durations[:, idx]
            arrival_values = arrivals[:, idx]
            max_rank = int(torch.argmax(values).item())
            arrival_skew = float((arrival_values.max() - arrival_values.min()).item())
            parts.append(
                f"{name}=mean:{values.mean().item():.3f}s "
                f"min:{values.min().item():.3f}s max:r{max_rank}:{values[max_rank].item():.3f}s "
                f"arr_skew:{arrival_skew:.3f}s"
            )

        total = durations.sum(dim=1)
        total_max_rank = int(torch.argmax(total).item())
        peak = meta[:, 9]
        peak_rank = int(torch.argmax(peak).item())
        logger.info(
            "[omnigen2-forward-profile] step=%d total=mean:%.3fs min:%.3fs max:r%d:%.3fs "
            "video_seq=%.0f-%.0f action_seq=%.0f-%.0f cap=%.0f-%.0f seq=%.0f-%.0f "
            "peak=max:r%d:%.2fGiB | %s",
            self.global_step,
            total.mean().item(),
            total.min().item(),
            total_max_rank,
            total[total_max_rank].item(),
            meta[:, 3].min().item(),
            meta[:, 3].max().item(),
            meta[:, 4].min().item(),
            meta[:, 4].max().item(),
            meta[:, 5].min().item(),
            meta[:, 6].max().item(),
            meta[:, 7].min().item(),
            meta[:, 8].max().item(),
            peak_rank,
            peak[peak_rank].item(),
            " | ".join(parts),
        )

    @staticmethod
    def _looks_like_weights_checkpoint(path: Path) -> bool:
        return path.suffix.lower() in {".pt", ".pth", ".bin"} or path.is_file()

    def _load_weights_checkpoint_before_prepare(self):
        resume = self.resume
        if not resume:
            return

        resume_path = Path(str(resume))
        if resume_path.is_dir():
            return
        if not resume_path.exists():
            if self._looks_like_weights_checkpoint(resume_path):
                raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
            return
        if not self._looks_like_weights_checkpoint(resume_path):
            return

        logger.info(
            "Loading weights checkpoint before accelerator.prepare so optimizer/master weights start from checkpoint: %s",
            resume,
        )
        self.model.load_checkpoint(str(resume_path), optimizer=None)
        self._weights_resume_loaded_before_prepare = True
        logger.warning("Loaded weights only; optimizer/scheduler/global step will start fresh.")

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if self._weights_resume_loaded_before_prepare:
            logger.info("Weights checkpoint was loaded before accelerator.prepare; skipping post-prepare weights load.")
            return
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        logger.info("Loading weight checkpoint only: %s", resume)
        self._unwrap_model().load_checkpoint(str(resume_path), optimizer=None)
        logger.warning(
            "Loaded weights after accelerator.prepare; optimizer/master weights may not be synchronized. "
            "Prefer loading weights-only checkpoints before prepare."
        )

    def _log_reason_sample(self, sample, n_steps: int = 3, n_rows: int = 4) -> None:
        """Print the first few reason labels together with the frame they came from.

        This exists for one failure mode that nothing else can see.  The reason
        lookup keys on (episode_index, frame_index); the nonidle filter keeps a
        raw-index <-> kept-rank remapping beside it.  Hand the lookup a filtered
        rank instead of a raw frame number and every label shifts by however
        many frames were dropped earlier in that episode -- the subtask stays a
        grammatical sentence about a plausible subgoal, the CE falls just as
        smoothly, and the run is training on labels for the wrong moments from
        the first step to the last.  No curve reveals it; only reading a few
        rows does.  So read a few rows, once, at the start.

        `frame_index` should reach close to the episode length; a maximum that
        sits well below it across many samples is the remapping bug.
        """
        if self.global_step >= n_steps or not self.accelerator.is_main_process:
            return
        if "episode_index" not in sample or "frame_index" not in sample:
            if self.global_step == 0:
                logger.info("[reason-check] batch carries no episode/frame index "
                            "(reason_annotations_dir unset?) -- nothing to verify")
            return
        eps = sample["episode_index"].tolist()
        frs = sample["frame_index"].tolist()
        subs = sample.get("reason_subtask") or []
        sups = sample.get("reason_presence")
        sups = sups.tolist() if hasattr(sups, "tolist") else [None] * len(eps)
        logger.info("[reason-check] step %d: frame_index range over this batch "
                    "= %d..%d", self.global_step, min(frs), max(frs))
        for i in range(min(n_rows, len(eps))):
            text = subs[i] if i < len(subs) else ""
            logger.info("[reason-check]   ep=%-6d frame=%-5d presence=%-5s subtask=%r",
                        eps[i], frs[i], sups[i], text)

    def _set_dit_only_train_mode(self):
        # Match DiffSynth's freeze_except("dit"): only DiT stays trainable/in-train-mode.
        logger.info("Setting DiT to train mode and freezing other model components.")
        model = self._unwrap_model()
        self._apply_dit_only_train_mode(model)

    @staticmethod
    def _apply_dit_only_train_mode(model):
        model.eval()
        model.requires_grad_(False)
        model.dit.train()
        model.dit.requires_grad_(True)
        apply_policy = getattr(model, "apply_trainable_policy", None)
        if callable(apply_policy):
            apply_policy()
        proprio_encoder = getattr(model, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.train()
            proprio_encoder.requires_grad_(True)

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        # `video_views` carries the per-camera videos in separate camera mode
        # (they may differ in resolution, hence a list rather than a tensor).
        # This dict is rebuilt from a whitelist, so it has to be forwarded
        # explicitly or the model silently sees the head camera only.
        video_views = sample.get("video_views", None)
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)
        text_hidden_states = sample.get("text_hidden_states", None)
        text_attention_mask = sample.get("text_attention_mask", None)
        dataset_name = sample.get("dataset_name", None)
        embodiment = sample.get("embodiment", None)
        # EVERY `reason_*` key, not just `reason_text`.  This dict is a
        # whitelist, so a key that is not forwarded here simply vanishes from
        # the eval batch -- and the per-field keys (`reason_grounding`,
        # `reason_subtask`, ...) are exactly what the latent pathway trains
        # on.  Job 452 trained happily for three hours and then died on its
        # first `evaluate()` with "missing ['reason_grounding',
        # 'reason_subtask'] (present: ['reason_text'])": the training batches
        # came through the DataLoader collate and were complete, the eval
        # batch is hand-built here and was not.
        reason = {
            k: _batch_reason_value(v)
            for k, v in sample.items()
            if isinstance(k, str) and k.startswith("reason_") and v is not None
        }
        # S8.7 history, and the SAME failure mode as the reason_* keys above:
        # this batch is hand-built, so any key the DataLoader's collate would
        # have carried is simply absent unless it is named here.  The model
        # treats "history configured but the batch has none" as a hard error,
        # so leaving these out turns the first evaluate() into a crash 500
        # steps in -- long after the run looks healthy.
        # NOT routed through `_batch_reason_value`: it passes any tensor with
        # ndim >= 1 straight through, which is right for a [B] reason field but
        # would hand the model an UNBATCHED [S,3,H,W] history tensor.
        history = {}
        hist_frames = sample.get("history_frames")
        if hist_frames is not None:
            history["history_frames"] = (
                hist_frames if hist_frames.ndim == 5 else hist_frames.unsqueeze(0)
            )
            hist_len = sample.get("history_len", 0)
            history["history_len"] = _batch_reason_value(hist_len)
        # VGGT-WAM (vggt_wam.py): the VGGT input views and the current-frame
        # reconstruction targets.  Same whitelist trap again -- smoke 5507
        # trained 20 steps fine and died in its first evaluate() on
        # KeyError 'vggt_views'.  Keyed on `vggt_views` so no other stack's
        # eval batch changes (other datasets also emit a `depth`).
        vggt = {}
        if sample.get("vggt_views") is not None:
            for key, unbatched_ndim in (("vggt_views", 4), ("depth", 3), ("depth_valid", 3),
                                        ("intrinsics", 3), ("extrinsics", 3)):
                value = sample.get(key)
                if value is None:
                    continue
                vggt[key] = value.unsqueeze(0) if value.ndim == unbatched_ndim else value
        action_is_pad = sample.get("action_is_pad", None)
        action_dim_is_pad = sample.get("action_dim_is_pad", None)
        image_is_pad = sample.get("image_is_pad", None)
        proprio_is_pad = sample.get("proprio_is_pad", None)
        proprio_dim_is_pad = sample.get("proprio_dim_is_pad", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}")
        if video_views is not None:
            batched_views = []
            for i, view in enumerate(video_views):
                if not isinstance(view, torch.Tensor):
                    raise TypeError(
                        f"`sample['video_views'][{i}]` must be a torch.Tensor, got {type(view)}"
                    )
                if view.ndim == 4:
                    view = view.unsqueeze(0)
                if view.ndim != 5:
                    raise ValueError(
                        f"`sample['video_views'][{i}]` must be [3,T,H,W] or [B,3,T,H,W], "
                        f"got {tuple(view.shape)}"
                    )
                batched_views.append(view)
            video_views = batched_views
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}")

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}")
        
        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}")
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")

        def _batch_mask(name: str, value, expected_ndim: int):
            if value is None:
                return None
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"`sample['{name}']` must be a torch.Tensor, got {type(value)}")
            if value.ndim == expected_ndim - 1:
                value = value.unsqueeze(0)
            if value.ndim != expected_ndim:
                raise ValueError(
                    f"`sample['{name}']` must have {expected_ndim} dims after batching, got {tuple(value.shape)}"
                )
            return value

        action_is_pad = _batch_mask("action_is_pad", action_is_pad, 2)
        action_dim_is_pad = _batch_mask("action_dim_is_pad", action_dim_is_pad, 2)
        image_is_pad = _batch_mask("image_is_pad", image_is_pad, 2)
        proprio_is_pad = _batch_mask("proprio_is_pad", proprio_is_pad, 2)
        proprio_dim_is_pad = _batch_mask("proprio_dim_is_pad", proprio_dim_is_pad, 2)

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must both exist in eval sample.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )
        if text_hidden_states is not None or text_attention_mask is not None:
            if text_hidden_states is None or text_attention_mask is None:
                raise ValueError("`text_hidden_states` and `text_attention_mask` must both exist in eval sample.")
            if text_hidden_states.ndim == 2:
                text_hidden_states = text_hidden_states.unsqueeze(0)
            if text_attention_mask.ndim == 1:
                text_attention_mask = text_attention_mask.unsqueeze(0)
            if text_hidden_states.ndim != 3 or text_attention_mask.ndim != 2:
                raise ValueError(
                    "`text_hidden_states/text_attention_mask` must be [B,L,D]/[B,L], "
                    f"got {tuple(text_hidden_states.shape)} and {tuple(text_attention_mask.shape)}"
                )

        return {
            "video": video,
            "video_views": video_views,
            "prompt": prompt,
            "instruction": prompt,
            "action": action,
            "proprio": proprio,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
            "image_is_pad": image_is_pad,
            "proprio_is_pad": proprio_is_pad,
            "proprio_dim_is_pad": proprio_dim_is_pad,
            "context": context,
            "context_mask": context_mask,
            "text_hidden_states": text_hidden_states,
            "text_attention_mask": text_attention_mask,
            "action_horizon": action_horizon,
            "dataset_name": dataset_name,
            "embodiment": [embodiment] if isinstance(embodiment, str) else embodiment,
            **reason,
            **history,
            **vggt,
        }

    @staticmethod
    def _single_eval_dataset_name(sample):
        dataset_name = sample.get("dataset_name", None)
        if dataset_name is None:
            return None
        if isinstance(dataset_name, str):
            return dataset_name
        if isinstance(dataset_name, (list, tuple)):
            if len(dataset_name) == 0:
                return None
            return str(dataset_name[0])
        return str(dataset_name)

    def _get_eval_processor(self, sample):
        if hasattr(self.val_dataset, "lerobot_dataset"):
            return self.val_dataset.lerobot_dataset.processor
        processor_by_dataset = getattr(self.val_dataset, "processor_by_dataset", None)
        if processor_by_dataset:
            dataset_name = self._single_eval_dataset_name(sample)
            if dataset_name in processor_by_dataset:
                return processor_by_dataset[dataset_name]
        processor = getattr(self.val_dataset, "processor", None)
        if processor is not None:
            return processor
        raise AttributeError(
            "Could not find a processor on val_dataset. Expected either "
            "`val_dataset.lerobot_dataset.processor` or `val_dataset.processor`."
        )

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self._unwrap_model()
        was_dit_training = model.dit.training
        model.eval()

        # Per-field reason CE on the VAL split.  The train-side curve cannot
        # answer "is the reason pathway overfitting", and neither can the
        # aggregate: template-generated fields (`plan`, `slot`) sit at ~1e-4
        # and hold most of the tokens, so the total is dragged to THEIR value
        # while a field that still carries signal moves invisibly underneath.
        # Until 2026-09-01 the eval discarded the info dict entirely, so the
        # question had no measurement at all on held-out data.
        #
        # The field list comes from the model, i.e. from config, so it is the
        # same on every rank.  That matters: every field contributes a FIXED
        # pair of columns to each metric row, and the rows are gathered as one
        # tensor -- a rank whose sample happened to supervise no `grounding`
        # must still emit the pair, or the gather shapes disagree.
        reason_expert = getattr(model, "mot", None)
        reason_fields: tuple[str, ...] = ()
        if bool(getattr(reason_expert, "reason_enabled", False)):
            reason_fields = tuple(str(f) for f in (getattr(reason_expert, "reason_fields", ()) or ()))

        model_stack = str(getattr(model, "stack", ""))
        is_omnigen2_stack = model_stack == "omnigen2"
        is_ovis_u1_stack = model_stack == "ovis_u1"
        is_sensenova_u1_stack = model_stack == "sensenova_u1"
        is_flux2_stack = model_stack == "flux2"
        is_qwen_image21_stack = model_stack == "qwen_image21"
        # FLUX 3 exposes the same encode/decode_image_tokens pair on its expert
        is_flux3_stack = model_stack == "flux3"
        is_dim_stack = model_stack == "dim"
        is_image_prediction_stack = (
            is_omnigen2_stack
            or is_ovis_u1_stack
            or is_sensenova_u1_stack
            or is_flux2_stack
            or is_qwen_image21_stack
            or is_flux3_stack
            or is_dim_stack
        )
        # Action-only stacks (VGGT-WAM): no video rollout, no VAE -- they expose
        # `infer_action` and no `infer`.  Their eval row is val loss + action
        # error (NORMALIZED space: the HDF5 dataset carries no processor to
        # denormalize with); the six video columns are NaN.  Keyed on the
        # capability, so every existing stack takes the old path unchanged.
        is_action_only_stack = (not callable(getattr(model, "infer", None))
                                and callable(getattr(model, "infer_action", None)))
        rng = torch.Generator(device="cpu").manual_seed(self.global_step + self.accelerator.process_index)
        eval_indices = torch.randint(
            0,
            len(self.val_dataset),
            (self.eval_num_samples,),
            generator=rng,
        ).tolist()

        local_metric_rows = []
        video_path = None
        val_video_augmentation = getattr(self.val_dataset, "video_augmentation", None)
        val_has_video_augmentation = hasattr(self.val_dataset, "video_augmentation")
        if val_has_video_augmentation:
            self.val_dataset.video_augmentation = None
        # Distractor pasting is augmentation too: leaving it on would make the
        # val frames disagree with the val `grounding` labels, which are written
        # for the clean scene.
        val_paste_augmentation = getattr(self.val_dataset, "paste_augmentation", None)
        val_has_paste_augmentation = hasattr(self.val_dataset, "paste_augmentation")
        if val_has_paste_augmentation:
            self.val_dataset.paste_augmentation = None
        try:
            for sample_slot, eval_index in enumerate(eval_indices):
                sample = self._to_batched_eval_sample(self.val_dataset[eval_index])

                # 1. training loss
                with self.accelerator.autocast():
                    val_loss, val_info = model.training_loss(sample)
                    val_loss = val_loss.float().item()

                if is_action_only_stack:
                    local_metric_rows.append(
                        self._action_only_eval_row(model, sample, val_loss, val_info, reason_fields))
                    continue

                prompt = sample["prompt"][0]
                video0 = sample["video"][0] # Tensor [3, T, H, W] in (-1, 1)
                action = sample["action"][0] if "action" in sample and sample["action"] is not None else None
                proprio = sample["proprio"][0, 0] if "proprio" in sample and sample["proprio"] is not None else None # from [1, T, d] to [d]
                if sample.get("video_views") is not None:
                    # separate camera mode: one reference frame per camera
                    input_image = [v[0][:, 0].unsqueeze(0) for v in sample["video_views"]]
                else:
                    input_image = video0[:, 0].unsqueeze(0)
                _, num_frames, _, _ = video0.shape

                # 2. inference and video saving
                infer_kwargs = {
                    "input_image": input_image,
                    "num_frames": num_frames,
                    "action": action,
                    "action_horizon": sample["action_horizon"],
                    "proprio": proprio,
                    "text_cfg_scale": 1.0,
                    "action_cfg_scale": 1.0,
                    "num_inference_steps": self.eval_num_inference_steps,
                    "seed": 42,
                    "tiled": False,
                }
                # Align the rollout's conditioning with training.  Until
                # 2026-09-01 this ran with 0 history frames and no host
                # context while training used 5 and a full plan, so
                # psnr_rg/action_l2 measured the model on an input
                # distribution that occurs neither in training nor at
                # deployment.  Only the SenseNova stack implements these.
                if is_sensenova_u1_stack:
                    hist = sample.get("history_frames")
                    if hist is not None:
                        # [B,S,3,H,W] -> [k,3,H,W], k = the VALID count.  The
                        # dataset zero-pads to max_frames and reports the real
                        # length separately; feeding the padding would hand the
                        # model blank frames as if they were observations.
                        hl = sample.get("history_len")
                        k = int(hl[0]) if torch.is_tensor(hl) else int(hl or 0)
                        if k > 0:
                            infer_kwargs["history_frames"] = hist[0, :k]
                    ctx = sample.get("reason_host_ctx")
                    if ctx is not None:
                        infer_kwargs["host_ctx_text"] = _norm_host_ctx(ctx)
                    if self.eval_decode_reason and reason_fields:
                        infer_kwargs["decode_reason"] = True
                if (is_omnigen2_stack or is_flux2_stack) and sample.get("text_hidden_states") is not None:
                    infer_kwargs["prompt"] = None
                    infer_kwargs["context"] = sample["text_hidden_states"][0]
                    infer_kwargs["context_mask"] = sample["text_attention_mask"][0]
                elif sample["context"] is not None:
                    infer_kwargs["prompt"] = None
                    infer_kwargs["context"] = sample["context"][0]
                    infer_kwargs["context_mask"] = sample["context_mask"][0]
                else:
                    infer_kwargs["prompt"] = prompt

                pred = model.infer(
                    **infer_kwargs,
                )

                pred_video = pred["video"]
                pred_action = pred.get("action", None)

                # 3. inference metrics against GT video
                pred_video_tensor = pil_frames_to_video_tensor(pred_video)
                gt_video_tensor = ((video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()
                if is_image_prediction_stack:
                    gt_video_tensor = gt_video_tensor[:, -1:, :, :]

                assert pred_video_tensor.shape == gt_video_tensor.shape, (
                    "Eval infer prediction/GT shape mismatch: "
                    f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
                )

                psnr_rollout_vs_gt = video_psnr(pred=pred_video_tensor, target=gt_video_tensor)
                ssim_rollout_vs_gt = video_ssim(pred=pred_video_tensor, target=gt_video_tensor)

                action_l1 = None
                action_l2 = None
                if action is not None and pred_action is not None:
                    if sample["proprio"] is None:
                        raise ValueError("Eval sample must contain `proprio` for action denormalization.")
                    proprio = sample["proprio"].detach().to(device="cpu", dtype=torch.float32)

                    processor = self._get_eval_processor(sample)

                    denorm_actions = {}
                    action_meta = processor.shape_meta["action"]
                    state_meta = processor.shape_meta["state"]
                    for action_name, raw_action in (("pred", pred_action), ("gt", action)):
                        if not isinstance(raw_action, torch.Tensor):
                            raise TypeError(f"{action_name} action must be a torch.Tensor, got {type(raw_action)}")
                        if raw_action.ndim == 2:
                            action_btd = raw_action.unsqueeze(0)
                        elif raw_action.ndim == 3 and raw_action.shape[0] == 1:
                            action_btd = raw_action
                        else:
                            raise ValueError(
                                f"{action_name} action must have shape [T, D] or [1, T, D], got {tuple(raw_action.shape)}"
                            )
                        action_btd = action_btd.detach().to(device="cpu", dtype=torch.float32)

                        batch = {
                            "action": action_btd,
                            "state": proprio,
                            "embodiment": sample.get("embodiment"),
                        }
                        batch = processor.action_state_merger.backward(batch)
                        batch = processor.normalizer.backward(batch)
                        merged_batch = {
                            "action": {meta["key"]: batch["action"][meta["key"]].squeeze(0) for meta in action_meta},
                            "state": {meta["key"]: batch["state"][meta["key"]].squeeze(0) for meta in state_meta},
                        }
                        merged_batch = processor.action_state_merger.forward(merged_batch)
                        denorm_action = merged_batch["action"].unsqueeze(0)
                        if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                            raise ValueError(
                                f"Denormalized {action_name} action must have shape [1, T, D], got {tuple(denorm_action.shape)}"
                            )
                        denorm_actions[action_name] = denorm_action

                    pred_action_denorm = denorm_actions["pred"]
                    gt_action_denorm = denorm_actions["gt"]

                    if pred_action_denorm.shape != gt_action_denorm.shape:
                        raise ValueError(
                            "Predicted action/GT action shape mismatch after denormalization: "
                            f"pred={tuple(pred_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                        )
                    action_diff = pred_action_denorm - gt_action_denorm
                    action_valid = torch.ones_like(action_diff, dtype=torch.bool)
                    action_is_pad = sample.get("action_is_pad")
                    if isinstance(action_is_pad, torch.Tensor):
                        if action_is_pad.ndim != 2 or action_is_pad.shape != action_diff.shape[:2]:
                            raise ValueError(
                                "`action_is_pad` shape mismatch for eval action metrics: "
                                f"got {tuple(action_is_pad.shape)} vs expected {tuple(action_diff.shape[:2])}"
                            )
                        action_valid &= ~action_is_pad.to(device=action_valid.device, dtype=torch.bool).unsqueeze(-1)
                    action_dim_is_pad = sample.get("action_dim_is_pad")
                    if isinstance(action_dim_is_pad, torch.Tensor):
                        if action_dim_is_pad.ndim != 2 or action_dim_is_pad.shape[0] != action_diff.shape[0] or action_dim_is_pad.shape[1] != action_diff.shape[2]:
                            raise ValueError(
                                "`action_dim_is_pad` shape mismatch for eval action metrics: "
                                f"got {tuple(action_dim_is_pad.shape)} vs expected ({action_diff.shape[0]}, {action_diff.shape[2]})"
                            )
                        action_valid &= ~action_dim_is_pad.to(device=action_valid.device, dtype=torch.bool).unsqueeze(1)
                    valid_count = action_valid.sum().clamp(min=1)
                    action_l1 = action_diff.abs().masked_select(action_valid).sum().div(valid_count).item()
                    action_l2 = action_diff.pow(2).masked_select(action_valid).sum().div(valid_count).item()

                # 4. VAE reconstruction metrics against GT target.
                # 有的 stack 根本没有 VAE，它们的 vae_video_tensor 是 NaN 占位，
                # 只能进 metrics，不能进可视化。
                vae_panel_is_placeholder = False
                if is_omnigen2_stack:
                    gt_final = video0[:, -1].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_latents = model._encode_omnigen2_image_latents(gt_final)
                    vae_image = model._decode_omnigen2_image_latents(vae_latents)[0]
                    vae_np = ((vae_image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
                    vae_video_tensor = pil_frames_to_video_tensor([Image.fromarray(vae_np)])
                elif is_ovis_u1_stack:
                    gt_final = video0[:, -1].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_tokens, _ = model._encode_ovis_u1_image_tokens(gt_final, time_value=0.0)
                    vae_image = model._decode_ovis_u1_image_tokens(
                        vae_tokens,
                        height=int(gt_final.shape[-2]),
                        width=int(gt_final.shape[-1]),
                    )[0]
                    vae_np = ((vae_image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
                    vae_video_tensor = pil_frames_to_video_tensor([Image.fromarray(vae_np)])
                elif is_flux2_stack:
                    gt_final = video0[:, -1].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_tokens, _ = model._encode_flux2_image_tokens(gt_final, time_value=0.0)
                    vae_image = model._decode_flux2_image_tokens(
                        vae_tokens,
                        height=int(gt_final.shape[-2]),
                        width=int(gt_final.shape[-1]),
                    )[0]
                    vae_np = ((vae_image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
                    vae_video_tensor = pil_frames_to_video_tensor([Image.fromarray(vae_np)])
                elif is_dim_stack:
                    gt_final = video0[:, -1].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_latents = model._encode_dim_image_latents(gt_final)
                    vae_image = model._decode_dim_image_latents(vae_latents)[0]
                    vae_np = ((vae_image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
                    vae_video_tensor = pil_frames_to_video_tensor([Image.fromarray(vae_np)])
                elif is_qwen_image21_stack or is_flux3_stack:
                    # Qwen-Image-2.1's VAE reads RGBA and normalizes nothing itself, so
                    # the round trip goes through the expert's own encode/decode pair
                    # (which appends the alpha channel and applies latents_mean/std).
                    gt_final = video0[:, -1].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_tokens = model.video_expert.encode_image_tokens(gt_final)
                    vae_image = model.video_expert.decode_image_tokens(
                        vae_tokens,
                        height=int(gt_final.shape[-2]),
                        width=int(gt_final.shape[-1]),
                    )[0]
                    vae_np = ((vae_image.detach().float().cpu().clamp(-1, 1) + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
                    vae_video_tensor = pil_frames_to_video_tensor([Image.fromarray(vae_np)])
                elif is_sensenova_u1_stack:
                    # SenseNova-U1 在像素空间做 flow matching，没有 VAE 可做重建；
                    # decode 指标无意义，用 NaN 占位：下游 psnr/ssim 得 NaN，
                    # 聚合后的 psnr_dg/ssim_dg 为 NaN，不阻塞评测与日志。
                    vae_video_tensor = torch.full_like(gt_video_tensor, float("nan"))
                    vae_panel_is_placeholder = True
                else:
                    gt_video_batch = video0.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
                    vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
                    vae_recon_video = model._decode_latents(vae_latents, tiled=False)
                    vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)

                assert vae_video_tensor.shape == gt_video_tensor.shape, (
                    "Eval VAE reconstruction/GT shape mismatch: "
                    f"vae={tuple(vae_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
                )

                psnr_decode_vs_gt = video_psnr(pred=vae_video_tensor, target=gt_video_tensor)
                ssim_decode_vs_gt = video_ssim(pred=vae_video_tensor, target=gt_video_tensor)

                psnr_rollout_vs_decode = video_psnr(pred=pred_video_tensor, target=vae_video_tensor)
                ssim_rollout_vs_decode = video_ssim(pred=pred_video_tensor, target=vae_video_tensor)

                # 只拼有意义的面板。SenseNova-U1 没有 VAE，vae_video_tensor 是全 NaN
                # 的占位（metrics 里 psnr_dg/psnr_rd 因此为 NaN，那是有意的）；把它
                # cat 进可视化会让每帧中间那三分之一变成 NaN：clamp 不消除 NaN，
                # *255 之后 astype(uint8) 是未定义行为。日志里每个 rank 一条的
                # `invalid value encountered in cast` 就是它。
                panels = [pred_video_tensor]
                if not vae_panel_is_placeholder:
                    panels.append(vae_video_tensor)
                panels.append(gt_video_tensor)
                stitched_video_tensor = torch.cat(panels, dim=2).contiguous()

                # 占位面板已经排除了，这里再有 NaN 就是 rollout 真的发散了。
                # 那是必须被看见的信号，不能被 astype 惄惄吃成垃圾像素。
                nan_count = int(torch.isnan(stitched_video_tensor).sum())
                if nan_count:
                    logger.warning(
                        "[eval] step=%d rank=%d: %d NaN in the eval video after "
                        "placeholder panels were excluded -- the rollout diverged; "
                        "those pixels are written as black.",
                        self.global_step,
                        self.accelerator.process_index,
                        nan_count,
                    )
                    stitched_video_tensor = torch.nan_to_num(stitched_video_tensor, nan=0.0)

                stitched_frames = []
                for t in range(stitched_video_tensor.shape[1]):
                    frame = (stitched_video_tensor[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
                    stitched_frames.append(Image.fromarray(frame))

                video_name = f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}"
                if self.eval_num_samples > 1:
                    video_name += f"_sample_{sample_slot:03d}"
                current_video_path = os.path.join(self.eval_dir, f"{video_name}.mp4")
                save_mp4(stitched_frames, current_video_path, fps=8)
                if video_path is None:
                    video_path = current_video_path

                action_valid = action_l2 is not None and action_l1 is not None
                # `reason_fields` is present only when a decode actually ran;
                # an absent key scores every field as not-emitted, which is the
                # honest reading of "asked for a decode and got nothing".
                cot_cols = (
                    cot_metric_cols(pred.get("reason_fields"), sample, reason_fields)
                    if (self.eval_decode_reason and reason_fields)
                    else [0.0, 0.0, 0.0] * len(reason_fields)
                )
                local_metric_rows.append(
                    [
                        float(val_loss),
                        float(psnr_rollout_vs_gt),
                        float(ssim_rollout_vs_gt),
                        float(psnr_rollout_vs_decode),
                        float(ssim_rollout_vs_decode),
                        float(psnr_decode_vs_gt),
                        float(ssim_decode_vs_gt),
                        float(action_l2) if action_valid else 0.0,
                        float(action_l1) if action_valid else 0.0,
                        1.0 if action_valid else 0.0,
                        float(val_info.get("loss_reason", 0.0)),
                    ]
                    + reason_metric_cols(val_info, reason_fields)
                    + cot_cols
                )
        finally:
            if val_has_video_augmentation:
                self.val_dataset.video_augmentation = val_video_augmentation
            if val_has_paste_augmentation:
                self.val_dataset.paste_augmentation = val_paste_augmentation
            if was_dit_training:
                self._set_dit_only_train_mode()

        local_metrics = torch.tensor(
            local_metric_rows,
            device=self.accelerator.device,
            dtype=torch.float32,
        )
        gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
        mean_metrics = gathered_metrics[:, :7].mean(dim=0)
        action_valid_count = gathered_metrics[:, 9].sum()
        action_l2_mean = None
        action_l1_mean = None
        if action_valid_count.item() > 0:
            action_l2_mean = (gathered_metrics[:, 7].sum() / action_valid_count).item()
            action_l1_mean = (gathered_metrics[:, 8].sum() / action_valid_count).item()

        result = {
            "val_loss": float(mean_metrics[0].item()),
            "psnr_rg": float(mean_metrics[1].item()),
            "ssim_rg": float(mean_metrics[2].item()),
            "psnr_rd": float(mean_metrics[3].item()),
            "ssim_rd": float(mean_metrics[4].item()),
            "psnr_dg": float(mean_metrics[5].item()),
            "ssim_dg": float(mean_metrics[6].item()),
            "video_path": video_path,
            "num_samples": int(gathered_metrics.shape[0]),
        }
        if action_l2_mean is not None:
            result["action_l2"] = float(action_l2_mean)
        if action_l1_mean is not None:
            result["action_l1"] = float(action_l1_mean)
        if reason_fields:
            # `val_loss_reason` is the post-lambda aggregate, directly
            # comparable to `loss_reason` on the training line.  The per-field
            # CEs are RAW, exactly as `loss_reason_<f>` is on the training
            # line -- the two are not on the same scale and never were.
            result.update(reduce_reason_metrics(gathered_metrics, reason_fields))
            if self.eval_decode_reason:
                result.update(reduce_cot_metrics(gathered_metrics, reason_fields))
        return result

    def _action_only_eval_row(self, model, sample, val_loss, val_info, reason_fields):
        """One `evaluate()` metric row for an action-only stack (see `is_action_only_stack`)."""
        views = sample["vggt_views"]                                    # [1, cams, 3, H, W] in [0, 1]
        input_image = [views[:, c] * 2.0 - 1.0 for c in range(views.shape[1])]
        proprio = sample.get("proprio")
        pred = model.infer_action(
            prompt=sample["prompt"],
            input_image=input_image,
            action_horizon=sample["action_horizon"],
            proprio=proprio[:, 0] if proprio is not None else None,
            num_inference_steps=self.eval_num_inference_steps,
            seed=42,
        )["action"].float().cpu()
        action_l1 = action_l2 = None
        action = sample.get("action")
        if action is not None:
            diff = pred - action.detach().float().cpu()
            valid = torch.ones_like(diff, dtype=torch.bool)
            pad = sample.get("action_is_pad")
            if isinstance(pad, torch.Tensor):
                valid &= ~pad.detach().cpu().bool().unsqueeze(-1)
            n = valid.sum().clamp(min=1)
            action_l1 = diff.abs().masked_select(valid).sum().div(n).item()
            action_l2 = diff.pow(2).masked_select(valid).sum().div(n).item()
        ok = action_l1 is not None
        nan = float("nan")
        return ([float(val_loss), nan, nan, nan, nan, nan, nan,
                 float(action_l2) if ok else 0.0, float(action_l1) if ok else 0.0, 1.0 if ok else 0.0,
                 float(val_info.get("loss_reason", 0.0))]
                + reason_metric_cols(val_info, reason_fields)
                + [0.0, 0.0, 0.0] * len(reason_fields))

    def _save_weights_checkpoint(self, step_tag: str):
        model = self._unwrap_model()
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        model.save_checkpoint(ckpt_path, optimizer=None, step=self.global_step)
        return ckpt_path

    def _save_trainer_state(self, state_path: str):
        state_file = os.path.join(state_path, "trainer_state.json")
        payload = {
            "global_step": int(self.global_step),
            "epoch": int(self.epoch),
            "batch_in_epoch": int(self.batch_in_epoch),
        }
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=True, indent=2)

    def _prune_old_state_checkpoints(self, keep_step_tag: str):
        if not self.keep_latest_state_only:
            return
        state_root = Path(self.state_dir)
        if not state_root.exists():
            return
        for path in state_root.iterdir():
            if not path.is_dir() or path.name == keep_step_tag:
                continue
            if not re.match(r"step[_-]\d+$", path.name):
                continue
            shutil.rmtree(path)
            logger.info("Removed old training state checkpoint: %s", path)

    def _release_device_cache(self, phase: str):
        """Hand the device back to NCCL before a collective.

        NCCL allocates its transport buffers with a raw ``cudaMalloc``
        (``include/alloc.h``); it cannot draw on torch's caching allocator.
        In steady state that allocator holds ~74.7 of the card's 79.3 GiB with
        ~12 MiB actually free ON THE DEVICE, so the barrier after
        ``evaluate()`` and the one opening ``save_checkpoint()`` die with
        ``Cuda failure 2 'out of memory'`` while nothing is short of *torch*
        memory.  Jobs 782, 785 and 789 all died exactly there; a short probe
        never reproduces it because the pool has not yet grown to fill the
        card.  This is why shrinking the batch did not help -- the allocator
        just grows to fill whatever it is given.

        EVERY rank must call this.  The barrier is collective, and a rank that
        skips it starves its own NCCL just the same.
        """
        if not torch.cuda.is_available():
            return
        # free BEFORE is the number that matters: it is what NCCL's cudaMalloc
        # sees.  Logging only the post-release value would leave a probe unable
        # to tell "the fix worked" from "the pool never filled up".
        free_before, total = torch.cuda.mem_get_info()
        gc.collect()
        torch.cuda.empty_cache()
        if self.accelerator.is_main_process:
            free_after, _ = torch.cuda.mem_get_info()
            logger.info(
                "[cache] %s step=%d device_free=%.2fG->%.2fG of %.1fG "
                "torch_reserved=%.1fG",
                phase,
                self.global_step,
                free_before / 1024 ** 3,
                free_after / 1024 ** 3,
                total / 1024 ** 3,
                torch.cuda.memory_reserved() / 1024 ** 3,
            )

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"

        self._release_device_cache("before-checkpoint")
        self.accelerator.wait_for_everyone()
        ckpt_path = None
        if self.accelerator.is_main_process:
            ckpt_path = self._save_weights_checkpoint(step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        state_path = os.path.join(self.state_dir, step_tag)
        ensure_dir(state_path)
        self.accelerator.save_state(output_dir=state_path)
        if self.accelerator.is_main_process:
            self._save_trainer_state(state_path)
            self._prune_old_state_checkpoints(keep_step_tag=step_tag)
        self.accelerator.wait_for_everyone()

        return {"weights_path": ckpt_path, "state_path": state_path}

    def load_training_state(self, state_dir: str):
        self.accelerator.load_state(input_dir=state_dir)
        state_file = Path(state_dir) / "trainer_state.json"
        if state_file.exists():
            with open(state_file, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.global_step = int(payload["global_step"])

            if "epoch" in payload and "batch_in_epoch" in payload:
                self.epoch = int(payload["epoch"])
                self.batch_in_epoch = int(payload["batch_in_epoch"])
                self.train_sampler.set_epoch_offset(self.epoch)
                self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
                logger.info(
                    "Restored dataloader progress: epoch=%d batch_in_epoch=%d sample_offset=%d",
                    self.epoch,
                    self.batch_in_epoch,
                    self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
                )
            else:
                self.epoch = 0
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                logger.warning(
                    "State file does not contain `epoch`/`batch_in_epoch`; "
                    "optimizer/scheduler were restored, but dataloader progress resume is skipped."
                )
            self.accelerator.wait_for_everyone()
            return

        match = re.search(r"step[_-](\d+)$", str(state_dir).rstrip("/"))
        if match:
            self.global_step = int(match.group(1))
        else:
            self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.train_sampler.clear_resume_batch_offset()
        self.accelerator.wait_for_everyone()
        logger.info("Loaded accelerate training state from %s at step=%d", state_dir, self.global_step)
        logger.warning(
            "State file `%s` is missing; dataloader progress resume is skipped.",
            state_file,
        )

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self._unwrap_model()

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            timer_active = (
                self.rank_timer_every > 0
                and (self.global_step + 1) % self.rank_timer_every == 0
            )
            step_timings = {}
            self._rank_timer_sync(timer_active)
            step_start = time.perf_counter()
            data_start = step_start
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue
            step_timings["data"] = time.perf_counter() - data_start
            self._log_reason_sample(sample)

            with self.accelerator.accumulate(self.model):
                train_model = self.model if hasattr(self.model, "training_loss") else self._unwrap_model()

                iter_training_losses = getattr(train_model, "iter_training_losses", None)
                loss = None
                loss_dict = {}
                forward_elapsed = 0.0
                backward_elapsed = 0.0

                if callable(iter_training_losses):
                    objective_iter = iter(iter_training_losses(sample))
                    objective_count = 0
                    while True:
                        objective_forward_start = time.perf_counter()
                        try:
                            with self.accelerator.autocast():
                                objective_loss, objective_loss_dict = next(objective_iter)
                        except StopIteration:
                            break
                        forward_elapsed += time.perf_counter() - objective_forward_start
                        objective_count += 1
                        loss = (
                            objective_loss.detach().float()
                            if loss is None
                            else loss + objective_loss.detach().float()
                        )
                        for key, value in objective_loss_dict.items():
                            loss_dict[key] = float(value)

                        objective_backward_start = time.perf_counter()
                        self.accelerator.backward(objective_loss)
                        backward_elapsed += time.perf_counter() - objective_backward_start

                    if objective_count <= 0:
                        raise RuntimeError("`iter_training_losses` yielded no training losses.")
                else:
                    forward_start = time.perf_counter()
                    with self.accelerator.autocast():
                        loss, loss_dict = train_model.training_loss(sample)
                    forward_elapsed = time.perf_counter() - forward_start

                    backward_start = time.perf_counter()
                    self.accelerator.backward(loss)
                    backward_elapsed = time.perf_counter() - backward_start

                self._rank_timer_sync(timer_active)
                step_timings["forward"] = forward_elapsed
                self._maybe_log_omnigen2_forward_profile(loss.device)
                step_timings["backward"] = backward_elapsed

                if self.accelerator.sync_gradients:
                    optimizer_start = time.perf_counter()
                    grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self._rank_timer_sync(timer_active)
                    step_timings["optimizer"] = time.perf_counter() - optimizer_start

                    self.global_step += 1
                    metrics_start = time.perf_counter()
                    global_loss = float(
                        self.accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                    )
                    # ONE gather over a sorted key list, not one gather per key.
                    # The old loop made the NUMBER of collectives equal to
                    # len(loss_dict), so any rank-dependent metric key
                    # deadlocked the job in NCCL -- which is exactly what
                    # happened on RoboDojo (2026-08-28): `loss_reason_grounding`
                    # was omitted on ranks whose sample had no grounding box, so
                    # 14 ranks ran 5 gathers and 2 ran 4.  It cost eight queued
                    # jobs to find, and it never reproduced on RoboTwin because
                    # every RoboTwin segment carries a box.
                    #
                    # Sorting pins the ORDER (dict insertion order is
                    # data-dependent too) and stacking pins the COUNT: one
                    # collective per step whatever the metrics are.  nanmean
                    # because a field with nothing supervised this batch now
                    # reports NaN instead of dropping its key.
                    metric_keys = sorted(loss_dict)
                    global_loss_metrics = {}
                    if metric_keys:
                        stacked = torch.tensor(
                            [float(loss_dict[k]) for k in metric_keys],
                            device=loss.device,
                            dtype=torch.float32,
                        )
                        allr = self.accelerator.gather(stacked.reshape(1, -1))
                        plain = allr.nanmean(dim=0)
                        col = {k: i for i, k in enumerate(metric_keys)}
                        # Window accumulator: a GATED field (`plan`, `memory`)
                        # is supervised on a handful of segments, so on most
                        # single steps no rank in the world has a single token
                        # of it and the honest instantaneous answer is NaN.
                        # Reported per step that gives a curve of isolated
                        # dots.  Accumulating numerator and denominator over
                        # the log_every window (10 steps x 16 ranks = 160
                        # samples here) turns it into a real number, and it is
                        # still the exact token-weighted CE -- just over a
                        # wider window than the dense metrics beside it.
                        window = getattr(self, "_metric_window", None)
                        if window is None:
                            window = self._metric_window = {}
                        for i, k in enumerate(metric_keys):
                            if k.startswith(METRIC_COUNT_PREFIX):
                                continue  # emitted below, with its metric
                            ci = col.get(METRIC_COUNT_PREFIX + k)
                            if ci is None:
                                global_loss_metrics[k] = float(plain[i])
                                continue
                            # nan_to_num BEFORE the multiply: an unsupervised
                            # rank reports NaN with count 0, and NaN * 0 is
                            # NaN, not 0.
                            cnt = allr[:, ci].nan_to_num(0.0).clamp_min(0.0)
                            acc = window.setdefault(k, [0.0, 0.0])
                            acc[0] += float((allr[:, i].nan_to_num(0.0) * cnt).sum())
                            acc[1] += float(cnt.sum())
                            global_loss_metrics[k] = (
                                acc[0] / acc[1] if acc[1] > 0 else float("nan")
                            )
                            global_loss_metrics[METRIC_COUNT_PREFIX + k] = acc[1]
                    grad_norm_tensor = torch.tensor(grad_norm, device=loss.device, dtype=torch.float32)
                    global_grad_norm = float(self.accelerator.gather(grad_norm_tensor).mean().item())
                    self._rank_timer_sync(timer_active)
                    step_timings["metrics"] = time.perf_counter() - metrics_start
                    step_timings["total"] = time.perf_counter() - step_start

                    group_lrs = [float(g["lr"]) for g in self.optimizer.param_groups]
                    current_lr = group_lrs[-1]  # 多组时最后一组为 action 分支（全量 lr）

                    should_log = self.log_every > 0 and self.global_step % self.log_every == 0
                    should_log_timer = self.rank_timer_every > 0 and self.global_step % self.rank_timer_every == 0
                    timer_names = None
                    timer_stats = None
                    if should_log_timer:
                        timer_names, timer_stats = self._gather_rank_timer_stats(step_timings, loss.device)

                    if should_log and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        # `steps_per_sec` counts OPTIMIZER steps (global_step
                        # only advances under sync_gradients), so one step is
                        # batch_size x grad_accum x world_size samples. Leaving
                        # the accumulation factor out understated throughput by
                        # exactly that factor -- invisible while every run used
                        # grad_accum=1, wrong by 2x the moment one does not.
                        samples_per_step = (
                            self.batch_size
                            * self.gradient_accumulation_steps
                            * self.accelerator.num_processes
                        )
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join([
                                f"{k}={v:.4f}"
                                for k, v in sorted(global_loss_metrics.items())
                                if not k.startswith(METRIC_COUNT_PREFIX)
                            ])
                            description += detail_str + " "
                        if len(group_lrs) > 1:
                            lr_str = "lr_backbone=%.2e lr_action=%.2e" % (group_lrs[0], group_lrs[-1])
                        else:
                            lr_str = "lr=%.2e" % current_lr
                        description += "%s speed=%.2f step/s, %.2f samples/s eta=%s" % (
                            lr_str,
                            steps_per_sec,
                            steps_per_sec * samples_per_step,
                            eta_str,
                        )
                        # True peak, not what nvidia-smi reports: the caching
                        # allocator holds freed blocks, so `memory.used` climbs
                        # to near capacity regardless of batch size and cannot
                        # be used to judge headroom.
                        if torch.cuda.is_available():
                            gib = 1024 ** 3
                            # `max_memory_allocated` is a CUMULATIVE high-water
                            # mark that nothing ever reset, so it folded in
                            # eval's peak and could only ever go up.  Job 795
                            # read 74.8G -> 75.9G -> 76.4G at steps 510/610/1010
                            # and there was no way to tell a drifting TRAINING
                            # peak from eval being recorded once; it then OOMed
                            # in backward at step 1211.  So keep the run-wide
                            # max ourselves and reset the CUDA counter every log
                            # line: `win_peak` is the peak since the last line,
                            # which is the number that answers "is the training
                            # step itself creeping up?".  `free` is what the
                            # device has left -- the quantity that actually ran
                            # out (763.81 MiB when 795 died).
                            win_alloc = torch.cuda.max_memory_allocated()
                            win_res = torch.cuda.max_memory_reserved()
                            self._run_peak_alloc = max(
                                getattr(self, "_run_peak_alloc", 0), win_alloc)
                            self._run_peak_res = max(
                                getattr(self, "_run_peak_res", 0), win_res)
                            free_now, total_now = torch.cuda.mem_get_info()
                            description += (
                                " vram_peak=%.1fG/%.1fG(reserved %.1fG)"
                                " win_peak=%.1fG free=%.2fG"
                            ) % (
                                self._run_peak_alloc / gib,
                                total_now / gib,
                                self._run_peak_res / gib,
                                win_alloc / gib,
                                free_now / gib,
                            )
                            torch.cuda.reset_peak_memory_stats()
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": steps_per_sec * samples_per_step,
                        }
                        if len(group_lrs) > 1:
                            wandb_payload["train/lr_backbone"] = group_lrs[0]
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._log_metrics(wandb_payload)

                    # Every rank clears, not just the logging one: the window
                    # is fed from the GATHERED tensor, so all ranks hold the
                    # same accumulator and must stay in step with it.
                    if should_log and getattr(self, "_metric_window", None):
                        self._metric_window.clear()

                    if should_log_timer and self.accelerator.is_main_process:
                        logger.info(
                            "[timer] step=%d rank-wise %s",
                            self.global_step,
                            self._format_rank_timer_stats(timer_names, timer_stats),
                        )

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        self._release_device_cache("before-eval")
                        metrics = self.evaluate()
                        self._release_device_cache("after-eval")
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d samples=%d val_loss=%.4f" % (
                                self.global_step,
                                metrics["num_samples"],
                                metrics["val_loss"],
                            )
                            eval_stack = str(getattr(self._unwrap_model(), "stack", ""))
                            if eval_stack == "sensenova_u1":
                                # SenseNova-U1 像素空间生成、无 VAE，psnr_rd/ssim_rd 为 NaN 占位；
                                # rollout-vs-GT 的 psnr_rg/ssim_rg 才是有效指标。
                                description += " psnr_rg=%.4f ssim_rg=%.4f" % (
                                    metrics["psnr_rg"],
                                    metrics["ssim_rg"],
                                )
                            else:
                                description += " infer_psnr=%.4f infer_ssim=%.4f" % (
                                    metrics["psnr_rd"],
                                    metrics["ssim_rd"],
                                )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            logger.info(description)
                            # Second line, not appended to the first: seven
                            # fields plus token counts is too much to read
                            # inline, and the reason curve is the one that has
                            # to be readable field by field -- the aggregate is
                            # what hid the problem in the first place.
                            if "val_loss_reason" in metrics:
                                parts = []
                                for key in sorted(metrics):
                                    if not key.startswith("val_reason_") or key.startswith("val_reason_n_"):
                                        continue
                                    name = key[len("val_reason_"):]
                                    n_tok = metrics.get(f"val_reason_n_{name}", 0.0)
                                    # %.4g, not %.4f: a template field sits at
                                    # 1e-4 and %.4f renders it as 0.0000, which
                                    # reads as "solved" rather than "no entropy
                                    # in the target".
                                    parts.append("%s=%.4g(n=%d)" % (name, metrics[key], int(n_tok)))
                                logger.info(
                                    "[eval-reason] step=%d loss_reason=%.4f | %s",
                                    self.global_step,
                                    metrics["val_loss_reason"],
                                    " ".join(parts),
                                )
                            # The self-decoded scores: exact/emit, denominated
                            # in samples whose annotation HAS the field.  This
                            # is the line to read against the CE line -- a
                            # field can sit at CE 1e-4 and still be wrong here.
                            cot_parts = [
                                "%s=%.2f/%.2f(n=%d)" % (
                                    name,
                                    metrics["cot_exact_%s" % name],
                                    metrics["cot_emit_%s" % name],
                                    int(metrics["cot_n_%s" % name]),
                                )
                                for name in sorted(
                                    k[len("cot_exact_"):] for k in metrics
                                    if k.startswith("cot_exact_")
                                )
                            ]
                            if cot_parts:
                                logger.info(
                                    "[eval-cot] step=%d exact/emit | %s",
                                    self.global_step,
                                    " ".join(cot_parts),
                                )
                            eval_payload = {
                                "eval/num_samples": int(metrics["num_samples"]),
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            if "val_loss_reason" in metrics:
                                eval_payload["eval/val_loss_reason"] = float(metrics["val_loss_reason"])
                                for key, val in metrics.items():
                                    if not key.startswith("val_reason_") or key.startswith("val_reason_n_"):
                                        continue
                                    # A NaN means the val split supervised none
                                    # of that field this round.  It belongs in
                                    # the log line, where it is legible, but not
                                    # in a scalar series -- one NaN point makes
                                    # the whole curve unplottable.
                                    if isfinite(float(val)):
                                        eval_payload["eval/%s" % key] = float(val)
                            for key, val in metrics.items():
                                if not key.startswith(("cot_exact_", "cot_emit_")):
                                    continue
                                # Same NaN rule as above: a gated field with no
                                # scoreable sample this round has no rate, and
                                # charting it as 0 would invent a regression.
                                if isfinite(float(val)):
                                    eval_payload["eval/%s" % key] = float(val)
                            self._log_metrics(eval_payload)

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return

        ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )
        
