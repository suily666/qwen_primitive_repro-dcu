import logging
import os
import inspect
from pathlib import Path
from typing import Optional

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict
from PIL import Image
import numpy as np
from einops import repeat

from .trainer import Wan22Trainer
from .utils.logging_config import get_logger, setup_logging
from .utils.video_io import save_mp4
from .utils import misc

logger = get_logger(__name__)


def _normalize_mixed_precision(mixed_precision: str) -> str:
    if not isinstance(mixed_precision, str):
        raise ValueError(f"`mixed_precision` must be str, got {type(mixed_precision)}")
    key = mixed_precision.strip().lower()
    if key not in {"no", "fp16", "bf16"}:
        raise ValueError(
            f"Unsupported mixed_precision: {mixed_precision}. "
            "Expected one of: ['no', 'fp16', 'bf16']."
        )
    return key


def _mixed_precision_to_model_dtype(mixed_precision: str) -> torch.dtype:
    precision = _normalize_mixed_precision(mixed_precision)
    if precision == "no":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    return torch.bfloat16


def create_wan22_model(
    model_id: str,
    tokenizer_model_id: str,
    dit_config,
    tokenizer_max_len: int = 512,
    train_shift: float = 5.0,
    infer_shift: float = 5.0,
    num_train_timesteps: int = 1000,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.wan22 import Wan22Core

    if isinstance(dit_config, DictConfig):
        dit_config = OmegaConf.to_container(dit_config, resolve=True)
    if not isinstance(dit_config, dict):
        raise ValueError(f"`dit_config` must resolve to a dict, got {type(dit_config)}")

    return Wan22Core.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        redirect_common_files=bool(redirect_common_files),
        dit_config=dit_config,
        train_shift=float(train_shift),
        infer_shift=float(infer_shift),
        num_train_timesteps=int(num_train_timesteps),
    )


def create_imagewam(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam import ImageWAM

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_imagewam_omnigen2(
    omnigen2_model_path: str,
    omnigen2_vae_path: str,
    qwen_path: str | None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    proprio_dim: int | None = None,
    transformer_subfolder: str | None = "transformer",
    vae_subfolder: str | None = "vae",
    load_text_encoder: bool = True,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    mot_gqa_implementation: str = "repeat",
    mot_force_flash_attention: bool = False,
    omnigen2_online_text_cache_compatible: bool = False,
    qwen_context_len: int = 128,
    pack_proprio_after_text: bool = False,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam import ImageWAM

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM OmniGen2 stack.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAM.from_omnigen2_pretrained(
        omnigen2_model_path=omnigen2_model_path,
        omnigen2_vae_path=omnigen2_vae_path,
        qwen_path=qwen_path,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        transformer_subfolder=transformer_subfolder,
        vae_subfolder=vae_subfolder,
        load_text_encoder=bool(load_text_encoder),
        device=device,
        torch_dtype=model_dtype,
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        mot_gqa_implementation=str(mot_gqa_implementation),
        mot_force_flash_attention=bool(mot_force_flash_attention),
        omnigen2_online_text_cache_compatible=bool(omnigen2_online_text_cache_compatible),
        qwen_context_len=int(qwen_context_len),
        pack_proprio_after_text=bool(pack_proprio_after_text),
    )


def create_imagewam_ovis_u1(
    ovis_u1_model_path: str,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    proprio_dim: int | None = None,
    load_condition_encoder: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    mot_gqa_implementation: str = "repeat",
    mot_force_flash_attention: bool = False,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam import ImageWAM

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM Ovis-U1 stack.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAM.from_ovis_u1_pretrained(
        ovis_u1_model_path=ovis_u1_model_path,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        load_condition_encoder=bool(load_condition_encoder),
        device=device,
        torch_dtype=model_dtype,
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        mot_gqa_implementation=str(mot_gqa_implementation),
        mot_force_flash_attention=bool(mot_force_flash_attention),
    )


def create_imagewam_flux2_klein(
    flux2_model_path: str,
    ae_model_path: str,
    flux2_src_path: str | None = None,
    variant: str = "klein-base-4b",
    qwen3_model_spec: str | None = None,
    qwen_context_len: int = 512,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    proprio_dim: int | None = None,
    load_text_encoder: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    mot_gqa_implementation: str = "repeat",
    mot_force_flash_attention: bool = False,
    pack_proprio_after_text: bool = True,
    flux2_lora_config=None,
    act_impl: str = "dit",
    embodiment_conditioning=None,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam import ImageWAM

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM FLUX.2 stack.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")
    if isinstance(flux2_lora_config, DictConfig):
        flux2_lora_config = OmegaConf.to_container(flux2_lora_config, resolve=True)
    if flux2_lora_config is None:
        flux2_lora_config = {}
    if not isinstance(flux2_lora_config, dict):
        raise ValueError(f"`flux2_lora_config` must be dict-like, got {type(flux2_lora_config)}")
    if isinstance(embodiment_conditioning, DictConfig):
        embodiment_conditioning = OmegaConf.to_container(embodiment_conditioning, resolve=True)
    if embodiment_conditioning is None:
        embodiment_conditioning = {}
    if not isinstance(embodiment_conditioning, dict):
        raise ValueError(
            f"`embodiment_conditioning` must be dict-like, got {type(embodiment_conditioning)}")
    return ImageWAM.from_flux2_klein_pretrained(
        flux2_model_path=flux2_model_path,
        ae_model_path=ae_model_path,
        flux2_src_path=flux2_src_path,
        variant=str(variant),
        qwen3_model_spec=qwen3_model_spec,
        qwen_context_len=int(qwen_context_len),
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        load_text_encoder=bool(load_text_encoder),
        device=device,
        torch_dtype=model_dtype,
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        mot_gqa_implementation=str(mot_gqa_implementation),
        mot_force_flash_attention=bool(mot_force_flash_attention),
        pack_proprio_after_text=bool(pack_proprio_after_text),
        flux2_lora_config=flux2_lora_config,
        act_impl=str(act_impl),
        embodiment_conditioning=embodiment_conditioning,
    )


def create_imagewam_qwen_image21(
    qwen_image21_model_path: str,
    action_dit_config=None,
    proprio_dim: int | None = None,
    load_text_encoder: bool = True,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    pack_proprio_after_text: bool = True,
    qwen_context_len: int = 512,
    act_impl: str = "patch",
    schedule_config=None,
    gradient_checkpointing: bool = False,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Build the ImageWAM model on the Qwen-Image-2.1 backbone.

    `action_scheduler` is accepted for config symmetry and has no effect: this stack
    samples its noise level and builds its denoising grid with the checkpoint's own
    dynamic-shift schedule (`schedule_config`), not with the backbone-agnostic
    `WanContinuousFlowMatchScheduler`.
    """
    from .models.backbones.imagewam import ImageWAM

    def _plain(value, name, default=None):
        if isinstance(value, DictConfig):
            value = OmegaConf.to_container(value, resolve=True)
        if value is None:
            return {} if default is None else default
        if not isinstance(value, dict):
            raise ValueError(f"`{name}` must resolve to a dict, got {type(value)}")
        return value

    action_dit_config = _plain(action_dit_config, "action_dit_config")
    video_scheduler = _plain(video_scheduler, "video_scheduler", {})
    action_scheduler = _plain(action_scheduler, "action_scheduler", {})
    loss = _plain(loss, "loss", {})
    schedule_config = _plain(schedule_config, "schedule_config", {})
    if action_scheduler:
        logger.warning(
            "create_imagewam_qwen_image21: `action_scheduler`=%s is ignored; the Qwen-Image-2.1 "
            "stack uses the checkpoint's dynamic-shift schedule.",
            action_scheduler,
        )
    return ImageWAM.from_qwen_image21_pretrained(
        qwen_image21_model_path=qwen_image21_model_path,
        action_dit_config=action_dit_config,
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        load_text_encoder=bool(load_text_encoder),
        device=device,
        torch_dtype=model_dtype,
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        pack_proprio_after_text=bool(pack_proprio_after_text),
        qwen_context_len=int(qwen_context_len),
        act_impl=str(act_impl),
        schedule_config=schedule_config,
        gradient_checkpointing=bool(gradient_checkpointing),
    )


def create_vggt_wam(
    mode: str,
    flux3_model_path: str,
    vggt_ckpt: str,
    vggt_src: str,
    action_dim: int = 14,
    proprio_dim: int = 14,
    action_horizon: int = 16,
    expert_cfg=None,
    text_blocks=(3, 7, 11, 15, 19, 23),
    vggt_lr_scale: float = 0.1,
    loss=None,
    distill=None,
    canvas_hw=(480, 256),
    video_scheduler=None,
    gradient_checkpointing: bool = True,
    load_text_encoder: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
    flux3_expert_read: str = "prefix",
    ensemble=None,
    deploy_source: str = "vggt",
    action_depth_input: str = "none",
    action_depth_levels: str = "single",
):
    """VGGT-Omega vision-action model co-trained with FLUX 3 (stack ``vggt_wam``).

    Plan doc: docs/vggt_backbone_flux3_reverse_distill_plan_20261020_zh.md.
    `mode`: vggt_only (E0/E1, and every deploy build) | joint (E2/E3).
    """
    from .models.backbones.vggt_wam import VggtWam

    def _plain(value):
        if isinstance(value, DictConfig) or OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
        return {} if value is None else value

    del load_text_encoder          # always loaded (the deploy policy forces it on)
    loss, distill, video_scheduler = _plain(loss), _plain(distill), _plain(video_scheduler)
    ensemble = _plain(ensemble)
    return VggtWam(
        mode=str(mode), flux3_model_path=flux3_model_path, vggt_ckpt=vggt_ckpt, vggt_src=vggt_src,
        action_dim=int(action_dim), proprio_dim=int(proprio_dim), action_horizon=int(action_horizon),
        device=device, model_dtype=model_dtype, expert_cfg=_plain(expert_cfg),
        text_blocks=tuple(int(i) for i in _plain(list(text_blocks))),
        vggt_lr_scale=float(vggt_lr_scale),
        lambda_video=float(loss.get("lambda_video", 0.5)),
        lambda_action_vggt=float(loss.get("lambda_action_vggt", 1.0)),
        lambda_action_flux3=float(loss.get("lambda_action_flux3", 1.0)),
        lambda_recon=float(loss.get("lambda_recon", 0.0)),
        recon_terms=str(loss.get("recon_terms", "depth")),
        lambda_distill=float(distill.get("lambda", 0.0)),
        distill_layer=int(distill.get("layer", 13)),
        distill_weighting=str(distill.get("weighting", "one_minus_sigma")),
        distill_mse=float(distill.get("mse", 0.1)),
        distill_target=str(distill.get("target", "noisy")),
        distill_center=bool(distill.get("center", False)),
        distill_center_momentum=float(distill.get("center_momentum", 0.99)),
        canvas_hw=tuple(int(x) for x in _plain(list(canvas_hw))),
        video_shift=float(video_scheduler.get("shift", 6.93)),
        gradient_checkpointing=bool(gradient_checkpointing),
        flux3_expert_read=str(flux3_expert_read),
        ensemble=bool(ensemble.get("enabled", False)),
        fusion_blocks=tuple(int(j) for j in (ensemble.get("fusion_blocks") or ())),
        fusion_stop_grad=bool(ensemble.get("fusion_stop_grad", False)),
        lambda_action_both=float(ensemble.get("lambda_action_both", 1.0)),
        deploy_source=str(deploy_source),
        action_depth_input=str(action_depth_input),
        action_depth_levels=str(action_depth_levels),
    )


def create_imagewam_flux3(
    flux3_model_path: str,
    action_dit_config=None,
    proprio_dim: int | None = None,
    load_text_encoder: bool = True,
    video_scheduler=None,
    loss=None,
    pack_proprio_after_text: bool = True,
    act_impl: str = "patch",
    gradient_checkpointing: bool = False,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    """Build the ImageWAM model on the FLUX 3 Image Klein backbone (stack ``flux3``).

    `video_scheduler.shift` is the model's own static sampling shift (alpha 6.93 in the
    reference sampler); it drives both the training sigma distribution and the
    inference grid, shared by the future frame and the action chunk.
    """
    from .models.backbones.imagewam import ImageWAM

    def _plain(value, name):
        if isinstance(value, DictConfig):
            value = OmegaConf.to_container(value, resolve=True)
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError(f"`{name}` must resolve to a dict, got {type(value)}")
        return value

    action_dit_config = _plain(action_dit_config, "action_dit_config")
    video_scheduler = _plain(video_scheduler, "video_scheduler")
    loss = _plain(loss, "loss")
    return ImageWAM.from_flux3_pretrained(
        flux3_model_path=flux3_model_path,
        action_dit_config=action_dit_config,
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        load_text_encoder=bool(load_text_encoder),
        device=device,
        torch_dtype=model_dtype,
        video_shift=float(video_scheduler.get("shift", 6.93)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        pack_proprio_after_text=bool(pack_proprio_after_text),
        act_impl=str(act_impl),
        gradient_checkpointing=bool(gradient_checkpointing),
    )


def create_imagewam_dim(
    dim_model_path: str,
    sana_config_path: str,
    qwen_path: str,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    proprio_dim: int | None = None,
    max_condition_length: int = 8192,
    with_latents_condition: bool = True,
    load_mllm: bool = True,
    qwen_attn_implementation: str = "flash_attention_2",
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    mot_gqa_implementation: str = "repeat",
    mot_force_flash_attention: bool = False,
    pack_proprio_after_text: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam import ImageWAM

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM DIM stack.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAM.from_dim_pretrained(
        dim_model_path=dim_model_path,
        sana_config_path=sana_config_path,
        qwen_path=qwen_path,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        max_condition_length=int(max_condition_length),
        with_latents_condition=bool(with_latents_condition),
        load_mllm=bool(load_mllm),
        qwen_attn_implementation=str(qwen_attn_implementation),
        device=device,
        torch_dtype=model_dtype,
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        mot_gqa_implementation=str(mot_gqa_implementation),
        mot_force_flash_attention=bool(mot_force_flash_attention),
        pack_proprio_after_text=bool(pack_proprio_after_text),
    )


def create_imagewam_sensenova_u1(
    sensenova_u1_model_path: str,
    sensenova_u1_src_path: str | None = None,
    action_dim: int = 14,
    action_horizon: int = 16,
    act_impl: str = "branch",
    act_context_from: str = "und",
    act_context_detach: bool | None = None,
    proprio_placement: str = "auto",
    act_mot_dim: int = 1024,
    act_mot_num_heads: int = 16,
    act_mot_num_kv_heads: int = 8,
    act_mot_mlp_intermediate: int = 2048,
    act_mot_imagine_decoupled: bool = True,
    act_mot_time_modulation: bool = True,
    act_mot_init: str = "gen_copy",
    act_branch_num_layers: int = 24,
    act_branch_num_heads: int = 16,
    act_branch_num_kv_heads: int = 8,
    act_branch_mlp_intermediate: int = 4096,
    act_branch_flux_style: bool = False,
    act_branch_flux2_src_path: str | None = None,
    act_branch_flux2_init_path: str | None = None,
    act_branch_flux_trainable_context: bool = False,
    act_branch_flux_num_layers_double: int = 5,
    act_branch_flux_num_layers_single: int = 20,
    act_branch_flux_num_heads: int = 24,
    act_branch_flux_attn_head_dim: int = 128,
    act_tower_dim: int = 1024,
    act_tower_num_heads: int = 32,
    act_tower_num_kv_heads: int = 8,
    act_tower_mlp_intermediate: int = 4096,
    act_tower_layer_map: list | None = None,  # None -> uniform interpolation
    act_tower_init: str = "random",  # "random" | "gen_copy"
    act_branch_flux_mlp_ratio: float = 4.0,
    lora_und_rank: int = 16,
    lora_gen_rank: int = 64,
    full_finetune_und: bool = False,
    full_finetune_gen: bool = False,
    full_finetune_act: bool = True,
    lora_alpha: float | None = None,
    lora_dropout: float = 0.0,
    reason_enabled: bool = False,  # matches configs/model/imagewam_sensenova_u1.yaml
    reason_fields=("grounding", "subtask"),
    reason_latent_tokens: int = 0,  # 0 = legacy in-prefix CE; v1 value is in the yaml
    reason_context_enabled: bool = False,  # render plan+memory into the und prefix
    max_host_ctx_tokens: int = 96,
    reason_latent_init: str = "random",  # "random" | "embedding"
    # Mixed-corpus caption branch (0.0 = off)
    loss_lambda_caption: float = 0.0,
    caption_resize_hw=(480, 640),
    caption_max_tokens: int = 512,
    action_instruction_prefix: str = "",
    # Freeze the first N und LLM layers (shallow-first); 0 = off
    und_frozen_layers: int = 0,
    skip_think: bool = True,
    max_reason_tokens: int = 96,
    loss=None,
    gradient_checkpointing: bool = True,
    proprio_dim: int = 14,
    qwen_context_len: int = 128,
    image_size=(288, 256),
    # Per-backbone-view (H, W). One entry in concat mode (the canvas), one per
    # camera in separate mode -- SenseNova-U1's vision tower is natively
    # variable-resolution, so the entries may differ. None -> [image_size].
    view_sizes=None,
    # Which views the generation branch predicts: "head" (the first view only)
    # or "all". The action pathway reads the cond section either way, and after
    # the gen->cond mask fix the video loss reaches every cond view even when
    # only one is generated, so "head" keeps the video token budget flat.
    gen_views: str = "head",
    # S8.7 rolling pooled-keyframe history: how many pooled past keyframes the
    # und prefix may carry (0 = OFF, and OFF is layout-identical to a build
    # without the feature), the pooled token grid per frame, and whether the
    # tower is back-propagated through them.
    history_frames: int = 0,
    history_pool_hw=(4, 4),
    history_detach: bool = True,
    action_scheduler=None,
    strip_gen_modules_for_eval: bool = False,
    # Report instead of enforce the checkpoint stamps (image geometry / reason
    # config / sequence layout) at load time. For starting a NEW run from an old
    # run's weights under a deliberately different layout; never for eval.
    # See ImageWAM._stamp_guard.
    allow_layout_change: bool = False,
    # Drop checkpoint tensors whose SHAPE disagrees with the model's, instead
    # of raising. `strict=False` does NOT cover this -- it forgives missing and
    # unexpected keys, not a size mismatch on a key both sides have. For a warm
    # start across a config change (e.g. reason_latent_tokens 4 -> 14); never
    # for eval, and never to resume a run. See ImageWAM._filter_shape_mismatch.
    allow_shape_mismatch: bool = False,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam import ImageWAM

    if not sensenova_u1_model_path:
        raise ValueError("`sensenova_u1_model_path` is required for the ImageWAM SenseNova-U1 stack.")

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        action_scheduler = {}
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")

    if isinstance(image_size, ListConfig):
        image_size = OmegaConf.to_container(image_size, resolve=True)
    if isinstance(image_size, (list, tuple)) and len(image_size) == 2:
        image_size = (int(image_size[0]), int(image_size[1]))
    else:
        raise ValueError(f"`image_size` must be a (H, W) pair, got {image_size!r}")

    if isinstance(view_sizes, ListConfig):
        view_sizes = OmegaConf.to_container(view_sizes, resolve=True)
    if view_sizes is None:
        view_sizes = [image_size]
    if not isinstance(view_sizes, (list, tuple)) or not view_sizes:
        raise ValueError(f"`view_sizes` must be a non-empty list of (H, W) pairs, got {view_sizes!r}")
    parsed_views = []
    for entry in view_sizes:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"`view_sizes` entries must be (H, W) pairs, got {entry!r}")
        parsed_views.append((int(entry[0]), int(entry[1])))
    view_sizes = tuple(parsed_views)
    if tuple(image_size) != view_sizes[0]:
        # image_size is the legacy single-view knob; keep the two consistent so
        # logs/checkpoint stamps cannot disagree with what the model built.
        logger.info(
            "image_size=%s superseded by view_sizes[0]=%s", tuple(image_size), view_sizes[0]
        )
        image_size = view_sizes[0]
    if str(gen_views) not in ("head", "all"):
        raise ValueError(f"`gen_views` must be 'head' or 'all', got {gen_views!r}")

    return ImageWAM.from_sensenova_u1_pretrained(
        sensenova_u1_model_path=sensenova_u1_model_path,
        sensenova_u1_src_path=sensenova_u1_src_path,
        action_dim=int(action_dim),
        action_horizon=int(action_horizon),
        act_impl=str(act_impl),
        act_context_from=str(act_context_from),
        act_context_detach=None if act_context_detach is None else bool(act_context_detach),
        proprio_placement=str(proprio_placement),
        act_mot_dim=int(act_mot_dim),
        act_mot_num_heads=int(act_mot_num_heads),
        act_mot_num_kv_heads=int(act_mot_num_kv_heads),
        act_mot_mlp_intermediate=int(act_mot_mlp_intermediate),
        act_mot_imagine_decoupled=bool(act_mot_imagine_decoupled),
        act_mot_time_modulation=bool(act_mot_time_modulation),
        act_mot_init=str(act_mot_init),
        act_branch_num_layers=int(act_branch_num_layers),
        act_branch_num_heads=int(act_branch_num_heads),
        act_branch_num_kv_heads=int(act_branch_num_kv_heads),
        act_branch_mlp_intermediate=int(act_branch_mlp_intermediate),
        act_branch_flux_style=bool(act_branch_flux_style),
        act_branch_flux2_src_path=act_branch_flux2_src_path,
        act_branch_flux2_init_path=act_branch_flux2_init_path,
        act_branch_flux_trainable_context=bool(act_branch_flux_trainable_context),
        act_branch_flux_num_layers_double=int(act_branch_flux_num_layers_double),
        act_branch_flux_num_layers_single=int(act_branch_flux_num_layers_single),
        act_branch_flux_num_heads=int(act_branch_flux_num_heads),
        act_branch_flux_attn_head_dim=int(act_branch_flux_attn_head_dim),
        act_branch_flux_mlp_ratio=float(act_branch_flux_mlp_ratio),
        act_tower_dim=int(act_tower_dim),
        act_tower_num_heads=int(act_tower_num_heads),
        act_tower_num_kv_heads=int(act_tower_num_kv_heads),
        act_tower_mlp_intermediate=int(act_tower_mlp_intermediate),
        act_tower_layer_map=(list(act_tower_layer_map)
                             if act_tower_layer_map is not None else None),
        act_tower_init=str(act_tower_init),
        und_frozen_layers=int(und_frozen_layers),
        lora_und_rank=int(lora_und_rank),
        lora_gen_rank=int(lora_gen_rank),
        full_finetune_und=bool(full_finetune_und),
        full_finetune_gen=bool(full_finetune_gen),
        full_finetune_act=bool(full_finetune_act),
        lora_alpha=(None if lora_alpha is None else float(lora_alpha)),
        lora_dropout=float(lora_dropout),
        reason_enabled=bool(reason_enabled),
        reason_fields=tuple(str(f) for f in (reason_fields or ())),
        reason_latent_tokens=int(reason_latent_tokens),
        reason_context_enabled=bool(reason_context_enabled),
        max_host_ctx_tokens=int(max_host_ctx_tokens),
        reason_latent_init=str(reason_latent_init),
        loss_lambda_caption=float(loss_lambda_caption),
        caption_resize_hw=tuple(caption_resize_hw),
        caption_max_tokens=int(caption_max_tokens),
        action_instruction_prefix=str(action_instruction_prefix or ""),
        skip_think=bool(skip_think),
        max_reason_tokens=int(max_reason_tokens),
        loss_lambda_video=float(loss.get("lambda_video", 0.5)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        loss_lambda_reason=float(loss.get("lambda_reason", 0.1)),
        gradient_checkpointing=bool(gradient_checkpointing),
        proprio_dim=int(proprio_dim),
        qwen_context_len=int(qwen_context_len),
        image_size=image_size,
        view_sizes=view_sizes,
        gen_views=str(gen_views),
        history_frames=int(history_frames),
        history_pool_hw=tuple(int(v) for v in history_pool_hw),
        history_detach=bool(history_detach),
        action_train_shift=float(action_scheduler.get("train_shift", 5.0)),
        action_infer_shift=float(action_scheduler.get("infer_shift", 5.0)),
        action_num_train_timesteps=int(action_scheduler.get("num_train_timesteps", 1000)),
        strip_gen_modules_for_eval=bool(strip_gen_modules_for_eval),
        allow_layout_change=bool(allow_layout_change),
        allow_shape_mismatch=bool(allow_shape_mismatch),
        device=device,
        torch_dtype=model_dtype,
    )


def create_imagewam_joint(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam_joint import ImageWAMJoint

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAMJoint.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_imagewam_idm(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam_idm import (
        ImageWAMIDM,
    )

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAMIDM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
    )


def create_imagewam_noise_idm(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    noise_idm_train_schedule: str = "joint",
    noise_idm_alternate_loss_scale: float = 2.0,
    noise_idm_ddp_zero_anchor: bool = False,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam_noise_idm import ImageWAMNoiseIDM

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM NoiseIDM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAMNoiseIDM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        noise_idm_train_schedule=str(noise_idm_train_schedule),
        noise_idm_alternate_loss_scale=float(noise_idm_alternate_loss_scale),
        noise_idm_ddp_zero_anchor=bool(noise_idm_ddp_zero_anchor),
    )


def create_imagewam_noise_idm_omnigen2(
    omnigen2_model_path: str,
    omnigen2_vae_path: str,
    qwen_path: str | None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    proprio_dim: int | None = None,
    transformer_subfolder: str | None = "transformer",
    vae_subfolder: str | None = "vae",
    load_text_encoder: bool = True,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    mot_gqa_implementation: str = "repeat",
    mot_force_flash_attention: bool = False,
    noise_idm_train_schedule: str = "joint",
    noise_idm_alternate_loss_scale: float = 2.0,
    noise_idm_ddp_zero_anchor: bool = False,
    omnigen2_online_text_cache_compatible: bool = False,
    qwen_context_len: int = 128,
    pack_proprio_after_text: bool = False,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam_noise_idm import ImageWAMNoiseIDM

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM NoiseIDM OmniGen2 stack.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAMNoiseIDM.from_omnigen2_pretrained(
        omnigen2_model_path=omnigen2_model_path,
        omnigen2_vae_path=omnigen2_vae_path,
        qwen_path=qwen_path,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        transformer_subfolder=transformer_subfolder,
        vae_subfolder=vae_subfolder,
        load_text_encoder=bool(load_text_encoder),
        device=device,
        torch_dtype=model_dtype,
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        mot_gqa_implementation=str(mot_gqa_implementation),
        mot_force_flash_attention=bool(mot_force_flash_attention),
        omnigen2_online_text_cache_compatible=bool(omnigen2_online_text_cache_compatible),
        qwen_context_len=int(qwen_context_len),
        pack_proprio_after_text=bool(pack_proprio_after_text),
        noise_idm_train_schedule=str(noise_idm_train_schedule),
        noise_idm_alternate_loss_scale=float(noise_idm_alternate_loss_scale),
        noise_idm_ddp_zero_anchor=bool(noise_idm_ddp_zero_anchor),
    )


def create_imagewam_cache_idm(
    model_id: str,
    tokenizer_model_id: str,
    video_dit_config,
    tokenizer_max_len: int = 512,
    load_text_encoder: bool = True,
    proprio_dim: int | None = None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    skip_dit_load_from_pretrain: bool = False,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    cache_idm_train_schedule: str = "sequential_micro",
    cache_idm_alternate_loss_scale: float = 1.0,
    cache_idm_ddp_zero_anchor: bool = False,
    redirect_common_files: bool = True,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam_cache_idm import ImageWAMCacheIDM

    if isinstance(video_dit_config, DictConfig):
        video_dit_config = OmegaConf.to_container(video_dit_config, resolve=True)
    if not isinstance(video_dit_config, dict):
        raise ValueError(f"`video_dit_config` must resolve to a dict, got {type(video_dit_config)}")

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM CacheIDM.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")
    required_action_scheduler_keys = {"train_shift", "infer_shift", "num_train_timesteps"}
    missing_keys = required_action_scheduler_keys - set(action_scheduler.keys())
    if missing_keys:
        raise ValueError(
            f"`action_scheduler` missing required keys: {sorted(missing_keys)}. "
            "Expected keys: train_shift, infer_shift, num_train_timesteps."
        )

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAMCacheIDM.from_wan22_pretrained(
        device=device,
        torch_dtype=model_dtype,
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        tokenizer_max_len=int(tokenizer_max_len),
        load_text_encoder=bool(load_text_encoder),
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        redirect_common_files=bool(redirect_common_files),
        video_dit_config=video_dit_config,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        skip_dit_load_from_pretrain=bool(skip_dit_load_from_pretrain),
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        cache_idm_train_schedule=str(cache_idm_train_schedule),
        cache_idm_alternate_loss_scale=float(cache_idm_alternate_loss_scale),
        cache_idm_ddp_zero_anchor=bool(cache_idm_ddp_zero_anchor),
    )


def create_imagewam_cache_idm_omnigen2(
    omnigen2_model_path: str,
    omnigen2_vae_path: str,
    qwen_path: str | None,
    action_dit_config=None,
    action_dit_pretrained_path: str | None = None,
    proprio_dim: int | None = None,
    transformer_subfolder: str | None = "transformer",
    vae_subfolder: str | None = "vae",
    load_text_encoder: bool = True,
    video_scheduler=None,
    action_scheduler=None,
    loss=None,
    mot_checkpoint_mixed_attn: bool = True,
    mot_gqa_implementation: str = "repeat",
    mot_force_flash_attention: bool = False,
    cache_idm_train_schedule: str = "sequential_micro",
    cache_idm_alternate_loss_scale: float = 1.0,
    cache_idm_ddp_zero_anchor: bool = False,
    omnigen2_online_text_cache_compatible: bool = False,
    qwen_context_len: int = 128,
    pack_proprio_after_text: bool = False,
    model_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    from .models.backbones.imagewam_cache_idm import ImageWAMCacheIDM

    if isinstance(action_dit_config, DictConfig):
        action_dit_config = OmegaConf.to_container(action_dit_config, resolve=True)
    if action_dit_config is None:
        action_dit_config = {}
    if not isinstance(action_dit_config, dict):
        raise ValueError(f"`action_dit_config` must resolve to a dict, got {type(action_dit_config)}")

    if isinstance(video_scheduler, DictConfig):
        video_scheduler = OmegaConf.to_container(video_scheduler, resolve=True)
    if video_scheduler is None:
        video_scheduler = {}
    if not isinstance(video_scheduler, dict):
        raise ValueError(f"`video_scheduler` must be dict-like, got {type(video_scheduler)}")

    if isinstance(action_scheduler, DictConfig):
        action_scheduler = OmegaConf.to_container(action_scheduler, resolve=True)
    if action_scheduler is None:
        raise ValueError("`action_scheduler` is required for ImageWAM CacheIDM OmniGen2 stack.")
    if not isinstance(action_scheduler, dict):
        raise ValueError(f"`action_scheduler` must be dict-like, got {type(action_scheduler)}")

    if isinstance(loss, DictConfig):
        loss = OmegaConf.to_container(loss, resolve=True)
    if loss is None:
        loss = {}
    if not isinstance(loss, dict):
        raise ValueError(f"`loss` must be dict-like, got {type(loss)}")

    return ImageWAMCacheIDM.from_omnigen2_pretrained(
        omnigen2_model_path=omnigen2_model_path,
        omnigen2_vae_path=omnigen2_vae_path,
        qwen_path=qwen_path,
        action_dit_config=action_dit_config,
        action_dit_pretrained_path=action_dit_pretrained_path,
        proprio_dim=(None if proprio_dim is None else int(proprio_dim)),
        transformer_subfolder=transformer_subfolder,
        vae_subfolder=vae_subfolder,
        load_text_encoder=bool(load_text_encoder),
        device=device,
        torch_dtype=model_dtype,
        mot_checkpoint_mixed_attn=bool(mot_checkpoint_mixed_attn),
        video_train_shift=float(video_scheduler.get("train_shift", 5.0)),
        video_infer_shift=float(video_scheduler.get("infer_shift", 5.0)),
        video_num_train_timesteps=int(video_scheduler.get("num_train_timesteps", 1000)),
        action_train_shift=float(action_scheduler["train_shift"]),
        action_infer_shift=float(action_scheduler["infer_shift"]),
        action_num_train_timesteps=int(action_scheduler["num_train_timesteps"]),
        loss_lambda_video=float(loss.get("lambda_video", 1.0)),
        loss_lambda_action=float(loss.get("lambda_action", 1.0)),
        mot_gqa_implementation=str(mot_gqa_implementation),
        mot_force_flash_attention=bool(mot_force_flash_attention),
        omnigen2_online_text_cache_compatible=bool(omnigen2_online_text_cache_compatible),
        qwen_context_len=int(qwen_context_len),
        pack_proprio_after_text=bool(pack_proprio_after_text),
        cache_idm_train_schedule=str(cache_idm_train_schedule),
        cache_idm_alternate_loss_scale=float(cache_idm_alternate_loss_scale),
        cache_idm_ddp_zero_anchor=bool(cache_idm_ddp_zero_anchor),
    )


def _caption_sources(train_cfg) -> tuple[Optional[list], Optional[float]]:
    """Collect the VLM-only corpora from `data.train`, without consuming them.

    Returns `(sources, action_weight)`.  Two equivalent ways to declare them:

        # inline, the original form (a single mapping or a list of them)
        train:
          caption:
            _target_: imagewam.datasets.lerobot.egothink_dataset.EgoThinkDataset
            ...
        # or by file, for the mixed-corpus set that is awkward to inline:
        #   configs/data/vlm_qa_corpora.yaml  ->  {mix_ratio_action: 3.0,
        #                                          sources: [{_target_: ...}, ...]}
        train:
          caption_config: configs/data/vlm_qa_corpora.yaml

    `action_weight` is the action dataset's weight against the union of caption
    sources; per-source `weight` (default 1.0) splits the caption mass between
    them.  With one source and no `weight`, this reproduces the historical
    `[mix_ratio_action, 1.0]` weighting exactly.
    """
    sources, action_w = None, None
    path = train_cfg.get("caption_config")
    if path is not None:
        loaded = OmegaConf.to_container(OmegaConf.load(str(path)), resolve=True)
        if isinstance(loaded, dict) and "sources" in loaded:
            sources = list(loaded["sources"])
            action_w = loaded.get("mix_ratio_action")
        else:
            sources = list(loaded) if isinstance(loaded, list) else [loaded]
    if train_cfg.get("caption") is not None:
        raw = OmegaConf.to_container(train_cfg.caption, resolve=True)
        sources = (sources or []) + (list(raw) if isinstance(raw, list) else [raw])
    if sources is None:
        return None, None
    if action_w is None:
        # 旧字段: 以前写在唯一的 caption 源上。
        action_w = sources[0].get("mix_ratio_action", 3.0)
    return sources, float(action_w)


def _build_caption_dataset(cap_cfg: dict):
    """One caption source entry -> a Dataset emitting VLM-only samples.

    Two accepted forms, so the config can name a corpus class directly (every
    corpus added since `CaptionDataset` needs its own arguments) while the
    original COCO entry keeps working unchanged:

        caption:
          _target_: imagewam.datasets.lerobot.egothink_dataset.EgoThinkDataset
          json_path: ...
          image_root: ...
        caption:                      # original form, still supported
          json_path: ...
          image_root: ...
    """
    cfg = {k: v for k, v in cap_cfg.items() if k not in ("weight", "mix_ratio_action")}
    if cfg.get("_target_"):
        return instantiate(OmegaConf.create(cfg))
    if not cfg.get("json_path"):
        raise ValueError(
            "a `caption` entry needs either `_target_` or `json_path`/`image_root`; "
            f"got keys {sorted(cap_cfg)}"
        )
    from imagewam.datasets.lerobot.caption_dataset import CaptionDataset
    return CaptionDataset(
        json_path=str(cfg["json_path"]),
        image_root=str(cfg["image_root"]),
        resize_hw=tuple(cfg.get("resize_hw", (480, 640))),
        caption_max_tokens=int(cfg.get("max_tokens", 512)),
    )


def build_datasets(data_cfg: DictConfig):
    # Mixed-corpus caption branch: `caption` 键不是 RobotVideoDataset 的参数,
    # 先从 train 配置里剥离出来单独消费, 再实例化动作数据集。
    cap_cfgs, action_w = (None, None)
    if data_cfg.get("train") is not None:
        cap_cfgs, action_w = _caption_sources(data_cfg.train)
        with open_dict(data_cfg.train):  # struct 模式不支持 pop
            data_cfg.train.pop("caption", None)
            data_cfg.train.pop("caption_config", None)
    train_ds = instantiate(data_cfg.train)
    # 配置给出 caption 数据源时, 把动作数据集包进 WeightedConcatDataset 按权重
    # 混合。caption 样本走 expert 的独立 VLM 前向, 与动作前向互不干扰。
    if cap_cfgs:
        from imagewam.datasets.lerobot.caption_dataset import WeightedConcatDataset
        cap_dss = [_build_caption_dataset(c) for c in cap_cfgs]
        cap_ws = [float(c.get("weight", 1.0)) for c in cap_cfgs]
        train_ds = WeightedConcatDataset([train_ds, *cap_dss], [action_w, *cap_ws])
        logger.info(
            "Mixed training corpus: %d caption source(s) mixed in "
            "(action:caption = %s:%s, per-source weights=%s)",
            len(cap_dss), action_w, sum(cap_ws), cap_ws,
        )
        for cfg, ds in zip(cap_cfgs, cap_dss):
            logger.info(
                "  caption source %s: %d samples",
                cfg.get("_target_", "CaptionDataset"), len(ds),
            )
    if data_cfg.get("val") is not None and data_cfg.val.get("caption") is not None:
        with open_dict(data_cfg.val):
            data_cfg.val.pop("caption")
    if data_cfg.get("val") is None:
        val_ds = train_ds
    else:
        train_stats_path = data_cfg.train.get("pretrained_norm_stats")
        default_stats_path = os.path.join(misc.get_work_dir(), "dataset_stats.json")
        val_stats_path = data_cfg.val.get("pretrained_norm_stats")
        pretrained_norm_stats = val_stats_path or train_stats_path or default_stats_path
        logger.info("Building val dataset with pretrained_norm_stats: %s", pretrained_norm_stats)
        val_ds = instantiate(data_cfg.val, pretrained_norm_stats=pretrained_norm_stats)
    return train_ds, val_ds


def _resolve_train_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    device_count = torch.cuda.device_count()
    if device_count <= 1:
        return "cuda:0"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank < 0 or local_rank >= device_count:
        return "cuda:0"
    return f"cuda:{local_rank}"


def run_training(cfg: DictConfig):
    setup_logging(
        log_level=logging.INFO,
        is_main_process=torch.distributed.get_rank() == 0 if torch.distributed.is_initialized() else True,
    )
    misc.register_work_dir(cfg.output_dir)
    config_payload = OmegaConf.to_container(cfg, resolve=True)
    with open(Path(cfg.output_dir) / "config.yaml", "w") as f:
        OmegaConf.save(config_payload, f)

    model_device = _resolve_train_device()
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    train_ds, val_ds = build_datasets(cfg.data)

    trainer = Wan22Trainer(
        cfg=cfg,
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
    )
    trainer.train()

def run_inference(cfg: DictConfig):
    setup_logging(log_level=logging.INFO)
    inference_cfg = cfg.inference
    mixed_precision = _normalize_mixed_precision(cfg.mixed_precision)
    model_dtype = _mixed_precision_to_model_dtype(mixed_precision)

    model = instantiate(cfg.model, model_dtype=model_dtype, device=str(inference_cfg.device))
    checkpoint_path = inference_cfg.get("checkpoint_path")
    if checkpoint_path:
        ckpt = Path(checkpoint_path)
        if ckpt.exists():
            logger.info("Loading finetuned checkpoint: %s", checkpoint_path)
            model.load_checkpoint(checkpoint_path)
        else:
            logger.warning("Checkpoint not found, skipping load: %s", checkpoint_path)
    model.eval()
    
    def center_crop_resize(img: Image, width: int, height: int) -> Image.Image:
        src_w, src_h = img.size
        scale = max(width / src_w, height / src_h)
        resized = img.resize((round(src_w * scale), round(src_h * scale)), resample=Image.BILINEAR)
        rw, rh = resized.size
        left = max((rw - width) // 2, 0)
        top = max((rh - height) // 2, 0)
        return resized.crop((left, top, left + width, top + height))

    input_image = Image.open(str(inference_cfg.input_image_path)).convert("RGB")
    input_image = center_crop_resize(input_image, width=inference_cfg.width, height=inference_cfg.height)
    arr = np.array(input_image, dtype=np.float32)
    x = torch.from_numpy(arr)
    x = x.to(device=model.device, dtype=model.torch_dtype)
    x = x * (2.0 / 255.0) - 1.0
    x = repeat(x, "H W C -> B C H W", B=1)
    output_mp4 = str(inference_cfg.output_mp4)

    infer_kwargs = {
        "prompt": str(inference_cfg.prompt),
        "negative_prompt": str(inference_cfg.negative_prompt),
        "text_cfg_scale": float(inference_cfg.text_cfg_scale),
        "action_cfg_scale": float(inference_cfg.action_cfg_scale),
        "input_image": x,
        "num_frames": int(inference_cfg.num_frames),
        "num_inference_steps": int(inference_cfg.num_inference_steps),
        "sigma_shift": None if inference_cfg.get("sigma_shift") is None else float(inference_cfg.sigma_shift),
        "seed": int(inference_cfg.seed),
        "rand_device": str(inference_cfg.rand_device),
        "tiled": bool(inference_cfg.tiled),
    }

    infer_out = model.infer(**infer_kwargs)
    video = infer_out["video"]
    save_mp4(video, output_mp4, fps=15)
    logger.info("Saved inference video to %s", output_mp4)
    return output_mp4
