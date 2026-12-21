"""Flux.2-style action expert on top of SenseNova-U1 context states.

This module is deliberately separate from :mod:`sensenova_u1_act_branch`.
The legacy branch keeps a 4096-wide residual stream and narrows every layer
through a 4096 -> 1024 -> 4096 bridge.  Flux.2 instead keeps an independent
1024-wide action stream and only joins it with the video expert in attention.

``FluxStyleActionBranch`` follows that latter protocol while retaining the
U1 branch interface: the U1 backbone is run on
``[und | clean-reference | noisy-target]`` and the action expert reads the
prefix/text/proprio plus clean-reference states, matching Flux2's action
context. The action expert itself is the repository's ``ActionDiTFlux2`` (25
Flux blocks, Flux timestep modulation and Flux action head).

The class is opt-in.  Existing branch/und and branch/gen checkpoints keep
using the legacy implementation unless the runtime config enables
``act_branch_flux_style``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from imagewam.utils.logging_config import get_logger

from .flux2_imports import ensure_flux2_importable
from .lora import LoRALinear


def _base_linear(module: nn.Module) -> nn.Module:
    """Return the base projection without importing the U1 model package."""
    return module.base if isinstance(module, LoRALinear) else module


def _resized_value(src: torch.Tensor, target_shape: tuple[int, ...], alpha_scaling: bool) -> torch.Tensor:
    """Flux2 preprocessing-compatible per-axis linear interpolation."""
    if tuple(src.shape) == tuple(target_shape):
        return src
    out = src.to(torch.float32)
    while out.ndim < len(target_shape):
        out = out.unsqueeze(0)
    while out.ndim > len(target_shape):
        if out.shape[0] != 1:
            raise ValueError(f"Cannot reduce tensor rank: src={tuple(src.shape)} target={target_shape}")
        out = out.squeeze(0)
    for dim, new_size in enumerate(target_shape):
        if out.shape[dim] == new_size:
            continue
        perm = [i for i in range(out.ndim) if i != dim] + [dim]
        inv = [0] * out.ndim
        for i, p in enumerate(perm):
            inv[p] = i
        flat = out.permute(*perm).contiguous().reshape(-1, 1, out.shape[dim])
        flat = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
        out = flat.reshape(*[out.shape[i] for i in perm[:-1]], new_size).permute(*inv).contiguous()
    if alpha_scaling and src.ndim >= 2 and src.shape[-1] != target_shape[-1]:
        out = out * (float(src.shape[-1]) / float(target_shape[-1])) ** 0.5
    return out.to(dtype=src.dtype)

logger = get_logger(__name__)


class FluxStyleActionBranch(nn.Module):
    """A Flux.2 action expert reading U1 generation context.

    The action residual stream is 1024-wide. U1 context states remain
    4096-wide and use the paired U1 generation K/V projections, with a
    parameter-free output interpolation to Flux's 24-head (3072-wide) K/V
    stream. This keeps the action expert state/update path structurally
    aligned with Flux2 without adding a duplicate billion-parameter adapter.
    """

    is_flux_style = True

    def __init__(
        self,
        config,
        num_backbone_layers: int,
        *,
        action_dim: int,
        action_horizon: int,
        num_layers_double: int = 5,
        num_layers_single: int = 20,
        num_heads: int = 24,
        attn_head_dim: int = 128,
        mlp_ratio: float = 4.0,
        action_init_path: str | None = None,
        flux2_src_path: str | None = None,
        trainable_context_adapters: bool = False,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        if int(num_heads) * int(attn_head_dim) != 3072:
            raise ValueError(
                "Flux-style U1 action branch currently expects Flux2 Klein-4B "
                f"attention dim 3072, got heads={num_heads} head_dim={attn_head_dim}."
            )
        if int(num_backbone_layers) < 1:
            raise ValueError("num_backbone_layers must be positive")

        # The official Flux2 implementation is imported lazily so normal U1
        # branch/und runs do not require flux2 to be importable.
        ensure_flux2_importable(flux2_src_path)
        from .action_dit_flux2 import ActionDiTFlux2
        from flux2.model import EmbedND

        self.action_hidden_dim = 1024
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_heads)  # Flux action blocks use full KV.
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.double_layers = int(num_layers_double)
        self.single_layers = int(num_layers_single)
        self.num_layers = self.double_layers + self.single_layers
        self.layer_map = self._build_layer_map(num_backbone_layers, self.num_layers)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.trainable_context_adapters = bool(trainable_context_adapters)

        action_cfg: dict[str, Any] = {
            "action_dim": self.action_dim,
            "hidden_dim": self.action_hidden_dim,
            "num_heads": self.num_heads,
            "attn_head_dim": self.attn_head_dim,
            "num_layers_double": self.double_layers,
            "num_layers_single": self.single_layers,
            "mlp_ratio": float(mlp_ratio),
            "max_action_horizon": max(64, self.action_horizon),
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
        }
        self.action_expert = ActionDiTFlux2.from_pretrained(
            action_dit_config=action_cfg,
            action_dit_pretrained_path=action_init_path,
            device="cpu",
            torch_dtype=torch.float32,
        )

        # Flux2 Klein uses four 32-wide rotary axes and theta=2000.  Action
        # ids follow ActionDiTFlux2.build_action_ids; U1 context ids map to
        # [time, height, width, 0].
        self.pe_embedder = EmbedND(dim=self.attn_head_dim, theta=2000, axes_dim=[32, 32, 32, 32])

        context_hidden = int(config.hidden_size)
        # Do not add a second 42-layer set of 4096->3072 matrices (that would
        # cost ~1.0B parameters).  Flux2 obtains context K/V from the video
        # stream's native projections.  We follow that design and reuse U1's
        # generation K/V modules, interpolating only their output activations
        # from 4096 to Flux's 3072 attention width.
        self.context_k = None
        self.context_v = None
        self._context_k_sources: list[nn.Module] = []
        self._context_v_sources: list[nn.Module] = []
        self._init_context_from_u1(config)

        # The backbone owns the rotary modules used by the legacy branch.  We
        # keep the reference for U1 context index construction only; Flux
        # action attention uses its own EmbedND above.
        self.context_hidden_dim = context_hidden
        self._action_dtype = torch.float32

        # Flux2 obtains context K/V from the video expert's native, trainable
        # projections.  The original U1 bridge used a fixed activation resize
        # from 4096 to 3072, which is useful as a no-parameter compatibility
        # path but cannot adapt the U1->Flux context interface.  Optional
        # per-action-layer adapters make that interface trainable while still
        # starting from the paired U1 generation projections.
        if self.trainable_context_adapters:
            self.context_k_adapters = nn.ModuleList(
                nn.Linear(self.context_hidden_dim, self.attn_dim, bias=False)
                for _ in range(self.num_layers)
            )
            self.context_v_adapters = nn.ModuleList(
                nn.Linear(self.context_hidden_dim, self.attn_dim, bias=False)
                for _ in range(self.num_layers)
            )
        else:
            self.context_k_adapters = None
            self.context_v_adapters = None

    @staticmethod
    def _build_layer_map(num_backbone_layers: int, num_action_layers: int) -> list[int]:
        if num_action_layers == 1:
            return [num_backbone_layers - 1]
        return [
            round(i * (num_backbone_layers - 1) / (num_action_layers - 1))
            for i in range(num_action_layers)
        ]

    def _init_context_from_u1(self, config) -> None:
        """Initialize context adapters with a stable U1 gen projection.

        Flux has no separate context adapter parameters: its video stream
        supplies K/V directly. We therefore only prepare references to U1's
        paired generation projections here; output-width interpolation is
        performed on activations in ``forward``.
        """
        del config
        # Before the backbone is available we leave the adapters at their
        # normal Linear initialization.  ``init_context_from_gen`` is called
        # by the runtime immediately after construction.

    @torch.no_grad()
    def init_context_from_gen(self, lm_model) -> dict[str, int]:
        copied = 0
        resized = 0
        self._context_k_sources = []
        self._context_v_sources = []
        for action_idx, backbone_idx in enumerate(self.layer_map):
            src_attn = lm_model.layers[backbone_idx].self_attn
            src_k = src_attn.k_proj_mot_gen
            src_v = src_attn.v_proj_mot_gen
            self._context_k_sources.append(src_k)
            self._context_v_sources.append(src_v)
            src_shape_k = tuple(_base_linear(src_k).weight.shape)
            src_shape_v = tuple(_base_linear(src_v).weight.shape)
            copied += int(src_shape_k[-2:] == (self.attn_dim, self.context_hidden_dim))
            copied += int(src_shape_v[-2:] == (self.attn_dim, self.context_hidden_dim))
            resized += 2 - int(src_shape_k[-2:] == (self.attn_dim, self.context_hidden_dim)) - int(src_shape_v[-2:] == (self.attn_dim, self.context_hidden_dim))
            if self.trainable_context_adapters:
                # Initialize the learnable U1->Flux interface with the same
                # interpolation policy as the legacy activation bridge.
                self.context_k_adapters[action_idx].weight.copy_(
                    _resized_value(
                        _base_linear(src_k).weight,
                        tuple(self.context_k_adapters[action_idx].weight.shape),
                        alpha_scaling=True,
                    )
                )
                self.context_v_adapters[action_idx].weight.copy_(
                    _resized_value(
                        _base_linear(src_v).weight,
                        tuple(self.context_v_adapters[action_idx].weight.shape),
                        alpha_scaling=True,
                    )
                )
        logger.info(
            "FluxStyleActionBranch context init: %d action layers, layer_map=%s, copied=%d resized=%d, "
            "trainable_adapters=%s",
            self.num_layers,
            self.layer_map,
            copied,
            resized,
            self.trainable_context_adapters,
        )
        return {"copied": copied, "resized": resized}

    @staticmethod
    def _resize_output(x: torch.Tensor, width: int) -> torch.Tensor:
        if x.shape[-1] == width:
            return x
        y = F.interpolate(
            x.float().reshape(-1, 1, x.shape[-1]), size=width,
            mode="linear", align_corners=True,
        )
        return y.reshape(*x.shape[:-1], width).to(dtype=x.dtype)

    def _context_ids(
        self,
        indexes: torch.Tensor,
        dtype: torch.dtype,
        context_types: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Flux2 uses zero IDs for text/state context and time=10 for the clean
        # reference image. U1's interleaved t axis is not reused verbatim.
        if context_types is None:
            image_type = torch.ones_like(indexes[:, 0], dtype=torch.bool)
        else:
            image_type = context_types == 3  # TOKEN_TYPE_COND
        time_ids = torch.where(image_type, torch.full_like(indexes[:, 0], 10), torch.zeros_like(indexes[:, 0]))
        return torch.stack(
            [
                time_ids,
                torch.where(image_type, indexes[:, 1], torch.zeros_like(indexes[:, 1])),
                torch.where(image_type, indexes[:, 2], torch.zeros_like(indexes[:, 2])),
                torch.zeros_like(indexes[:, 0]),
            ],
            dim=-1,
        ).to(dtype=dtype)

    def _rotate_context_k(self, context_k: torch.Tensor, pe: torch.Tensor, qk_norm: nn.Module) -> torch.Tensor:
        from flux2.model import apply_rope

        B, L, _ = context_k.shape
        k = context_k.view(B, L, self.num_heads, self.attn_head_dim).transpose(1, 2)
        # Flux2 applies the action block's learned QK RMSNorm before RoPE to
        # both streams.  U1's native K projection is reused, so apply the
        # corresponding Flux norm to its K activations here as well.
        dummy = torch.zeros_like(k)
        _, k = qk_norm(dummy, k, k)
        _, k = apply_rope(dummy, k, pe)
        return k.transpose(1, 2).reshape(B, L, self.attn_dim)

    def _build_attention_mask(
        self,
        context_pad_mask: torch.Tensor,
        action_len: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        B, context_len = context_pad_mask.shape
        valid = torch.cat(
            [context_pad_mask.bool(), torch.ones(B, action_len, device=context_pad_mask.device, dtype=torch.bool)],
            dim=1,
        )
        mask = torch.zeros(B, 1, action_len, context_len + action_len, device=valid.device, dtype=dtype)
        return mask.masked_fill(~valid[:, None, None, :], torch.finfo(dtype).min)

    def prepare_action(self, noisy_action: torch.Tensor, timestep: torch.Tensor) -> dict[str, Any]:
        expert_dtype = self.action_expert.action_encoder.weight.dtype
        return self.action_expert.pre_dit(
            noisy_action.to(dtype=expert_dtype), timestep.to(dtype=expert_dtype)
        )

    def forward(
        self,
        action_pre: dict[str, Any],
        layer_hiddens: list[torch.Tensor],
        context_indexes: torch.Tensor,
        context_pad_mask: torch.Tensor,
        context_types: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from flux2.model import apply_rope

        action = action_pre["tokens"]
        B, La, _ = action.shape
        action_ids = action_pre["ids"]
        action_pe = self.pe_embedder(action_ids.to(device=action.device, dtype=action.dtype))
        attention_mask = self._build_attention_mask(context_pad_mask, La, action.dtype)
        t_mod = action_pre["t_mod"]

        for layer_idx, backbone_idx in enumerate(self.layer_map):
            context = layer_hiddens[backbone_idx]
            # The caller passes the selected context slice for all layers;
            # this is valid because cond tokens have fixed length in a batch.
            context = context[:, : context_indexes.shape[-1]]
            if len(self._context_k_sources) != self.num_layers:
                raise RuntimeError("FluxStyleActionBranch.init_context_from_gen() was not called")
            if self.trainable_context_adapters:
                k_ctx = self.context_k_adapters[layer_idx](context)
                v_ctx = self.context_v_adapters[layer_idx](context)
            else:
                k_ctx = self._resize_output(self._context_k_sources[layer_idx](context), self.attn_dim)
                v_ctx = self._resize_output(self._context_v_sources[layer_idx](context), self.attn_dim)
            ctx_ids = self._context_ids(context_indexes, k_ctx.dtype, context_types)
            ctx_pe = self.pe_embedder(ctx_ids)
            if layer_idx < self.double_layers:
                block = self.action_expert.double_blocks[layer_idx]
                k_ctx = self._rotate_context_k(k_ctx, ctx_pe, block.img_attn.norm)
                state = block.prepare_qkv(action, action_pe, t_mod["double_img"])
                k_cat = torch.cat([k_ctx.to(state["k"].dtype), state["k"]], dim=1)
                v_cat = torch.cat([v_ctx.to(state["v"].dtype), state["v"]], dim=1)
                q = state["q"].view(B, La, self.num_heads, self.attn_head_dim).transpose(1, 2)
                k = k_cat.view(B, -1, self.num_heads, self.attn_head_dim).transpose(1, 2)
                v = v_cat.view(B, -1, self.num_heads, self.attn_head_dim).transpose(1, 2)
                mixed = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attention_mask, dropout_p=0.0
                ).transpose(1, 2).reshape(B, La, self.attn_dim)
                action = block.apply_post(mixed, state)
            else:
                single_idx = layer_idx - self.double_layers
                block = self.action_expert.single_blocks[single_idx]
                k_ctx = self._rotate_context_k(k_ctx, ctx_pe, block.norm)
                state = block.prepare_qkv(action, action_pe, t_mod["single"])
                k_cat = torch.cat([k_ctx.to(state["k"].dtype), state["k"]], dim=1)
                v_cat = torch.cat([v_ctx.to(state["v"].dtype), state["v"]], dim=1)
                q = state["q"].view(B, La, self.num_heads, self.attn_head_dim).transpose(1, 2)
                k = k_cat.view(B, -1, self.num_heads, self.attn_head_dim).transpose(1, 2)
                v = v_cat.view(B, -1, self.num_heads, self.attn_head_dim).transpose(1, 2)
                mixed = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attention_mask, dropout_p=0.0
                ).transpose(1, 2).reshape(B, La, self.attn_dim)
                action = block.apply_post(mixed, state)
        return action

    def post_action(self, action_hidden: torch.Tensor, action_pre: dict[str, Any]) -> torch.Tensor:
        return self.action_expert.post_dit(action_hidden, action_pre)
