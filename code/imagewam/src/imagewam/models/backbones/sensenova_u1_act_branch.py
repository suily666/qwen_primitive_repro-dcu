"""Narrow action branch for the SenseNova-U1 NEO-Unify backbone.

Action tokens never enter the backbone sequence. The backbone runs only
[und | cond | gen] tokens (``build_three_way_mask`` keeps the video/REASON
objectives identical to a run without any action branch), and a standalone
stack of narrow pre-norm layers denoises the action tokens while reading
context layer-by-layer from the backbone:

- residual stream width = backbone hidden size; each layer narrows it to
  ``num_heads * head_dim`` for attention and ``mlp_intermediate`` for the
  MLP. ``head_dim`` MUST equal the backbone head dim so the same 3-axis
  RoPE / qk-norm convention applies (t | hw split, then h | w; qk RMSNorm
  on the head_dim//2 t-chunk and hw-chunk, mirroring
  ``mixed_attention_forward``).
- Layer j of the branch attends to the context hidden states of the paired
  backbone layer ``layer_map[j]`` (residual stream, pre-final-norm; the
  ``act_context_from`` switch on the expert selects the slice — und prefix,
  gen-pathway cond section, or both concatenated — and
  ``act_context_detach`` whether gradients may flow back), projected to
  narrow K/V by the branch's OWN k/v projections
  (encoder-decoder-cross-attention style — no hooks into the backbone
  attention internals, only per-layer hidden states are needed). The act
  tokens' own K/V are appended, so act queries see [context keys | act keys]
  in one SDPA (act block bidirectional, context keys pad-masked).
- Pairing covers the full backbone depth evenly:
  ``layer_map[j] = round(j * (num_backbone_layers - 1) / (num_layers - 1))``.
- ``init_act_branch_from_gen`` initialises every narrow layer from the
  paired backbone layer's ``*_mot_gen`` weights with the interpolation +
  alpha-scaling policy of ``scripts/flux2/preprocess_action_dit_flux2.py``
  (mismatched axes are linearly interpolated in float32; when the LAST
  axis shrinks, values are scaled by sqrt(src/dst)).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from imagewam.utils.logging_config import get_logger

from .lora import LoRALinear

from sensenova_u1.models.neo_unify.modeling_qwen3 import (
    Qwen3RMSNorm,
    repeat_kv,
    rotate_half,
)
from transformers.activations import ACT2FN

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# weight interpolation (mirrors scripts/flux2/preprocess_action_dit_flux2.py)
# ---------------------------------------------------------------------------
def _interpolate_last_dim(tensor: torch.Tensor, new_size: int) -> torch.Tensor:
    if tensor.shape[-1] == new_size:
        return tensor
    flat = tensor.reshape(-1, 1, tensor.shape[-1]).to(torch.float32)
    flat = F.interpolate(flat, size=new_size, mode="linear", align_corners=True)
    return flat.reshape(*tensor.shape[:-1], new_size)


def _resize_tensor_to_shape(src: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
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
        inv_perm = [0] * out.ndim
        for i, p in enumerate(perm):
            inv_perm[p] = i
        out = _interpolate_last_dim(out.permute(*perm).contiguous(), new_size).permute(*inv_perm).contiguous()
    return out.to(dtype=src.dtype)


def _resized_value(src: torch.Tensor, target_shape: tuple[int, ...], alpha_scaling: bool) -> torch.Tensor:
    """Resize ``src`` to ``target_shape``; apply the flux2 alpha scaling
    (sqrt(src_last/dst_last)) when the last axis actually changes size."""
    value = _resize_tensor_to_shape(src, target_shape)
    if alpha_scaling and src.ndim >= 2 and src.shape[-1] != target_shape[-1]:
        alpha = (float(src.shape[-1]) / float(target_shape[-1])) ** 0.5
        value = value.to(torch.float32) * alpha
    return value.to(dtype=src.dtype)


def _base_linear(module: nn.Module) -> nn.Linear:
    """Return the frozen base Linear of a (possibly LoRA-wrapped) projection."""
    return module.base if isinstance(module, LoRALinear) else module


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary-embed ``x`` [B, H, L, D_axis] with per-token cos/sin [B, L, D_axis]
    (same formula as ``apply_rotary_pos_emb`` with unsqueeze_dim=1, but for a
    single tensor so q and k can use different position indexes)."""
    return (x * cos.unsqueeze(1)) + (rotate_half(x) * sin.unsqueeze(1))


class ActBranchLayer(nn.Module):
    """One narrow pre-norm layer of the action branch.

    Attention: q hidden->num_heads*head_dim, k/v hidden->num_kv_heads*head_dim
    (GQA), o num_heads*head_dim->hidden. K/V are computed from
    [paired backbone und hidden states | act tokens] with the branch's own
    projections. MLP: gate/up hidden->mlp_intermediate, down back.
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_intermediate: int,
        hidden_act: str,
        rms_norm_eps: float,
        attention_bias: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_key_value_groups = num_heads // num_kv_heads
        self.scaling = head_dim**-0.5

        self.input_layernorm = Qwen3RMSNorm(hidden_size, eps=rms_norm_eps)
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=attention_bias)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=attention_bias)
        # Same qk-norm convention as the backbone: RMSNorm over the t chunk
        # and the hw chunk (each head_dim // 2), applied before the h/w split.
        self.q_norm = Qwen3RMSNorm(head_dim // 2, eps=rms_norm_eps)
        self.q_norm_hw = Qwen3RMSNorm(head_dim // 2, eps=rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(head_dim // 2, eps=rms_norm_eps)
        self.k_norm_hw = Qwen3RMSNorm(head_dim // 2, eps=rms_norm_eps)

        self.post_attention_layernorm = Qwen3RMSNorm(hidden_size, eps=rms_norm_eps)
        self.gate_proj = nn.Linear(hidden_size, mlp_intermediate, bias=False)
        self.up_proj = nn.Linear(hidden_size, mlp_intermediate, bias=False)
        self.down_proj = nn.Linear(mlp_intermediate, hidden_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(
        self,
        act_hidden: torch.Tensor,
        und_hidden: torch.Tensor,
        act_indexes: torch.Tensor,
        und_indexes: torch.Tensor,
        attn_mask: torch.Tensor,
        rotary_emb: nn.Module,
        rotary_emb_hw: nn.Module,
    ) -> torch.Tensor:
        """Args:
            act_hidden: [B, La, hidden] act-token residual stream.
            und_hidden: [B, Lu, hidden] paired backbone layer's und hidden
                states (residual stream, pre-final-norm, detached).
            act_indexes / und_indexes: [B, 3, La] / [B, 3, Lu] (t, h, w).
            attn_mask: [B, 1, La, Lu + La] additive mask (0 / -inf).
            rotary_emb / rotary_emb_hw: the backbone layer-0 attention's
                rotary modules (t axis / h,w axes).
        """
        B, La, _ = act_hidden.shape
        normed_act = self.input_layernorm(act_hidden)
        kv_input = torch.cat([self.input_layernorm(und_hidden), normed_act], dim=1)
        kv_indexes = torch.cat([und_indexes, act_indexes], dim=2)  # [B, 3, Lu+La]

        query_states = self.q_proj(normed_act).view(B, La, self.num_heads, self.head_dim)
        key_states = self.k_proj(kv_input).view(B, -1, self.num_kv_heads, self.head_dim)
        value_states = self.v_proj(kv_input).view(B, -1, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # qk-norm on the t / hw chunks, then split hw into h | w (mirrors
        # mixed_attention_forward; q and k are normed/rotated separately
        # because they carry different position indexes).
        q_t, q_hw = query_states.chunk(2, dim=-1)
        k_t, k_hw = key_states.chunk(2, dim=-1)
        q_t = self.q_norm(q_t).transpose(1, 2)      # [B, H, La, D/2]
        q_hw = self.q_norm_hw(q_hw).transpose(1, 2)
        k_t = self.k_norm(k_t).transpose(1, 2)      # [B, H_kv, Lk, D/2]
        k_hw = self.k_norm_hw(k_hw).transpose(1, 2)
        q_h, q_w = q_hw.chunk(2, dim=-1)            # [B, H, La, D/4]
        k_h, k_w = k_hw.chunk(2, dim=-1)

        cos_t, sin_t = rotary_emb(act_hidden, act_indexes[:, 0])
        q_t = _apply_rope(q_t, cos_t, sin_t)
        cos_t, sin_t = rotary_emb(act_hidden, kv_indexes[:, 0])
        k_t = _apply_rope(k_t, cos_t, sin_t)
        cos_h, sin_h = rotary_emb_hw(act_hidden, act_indexes[:, 1])
        q_h = _apply_rope(q_h, cos_h, sin_h)
        cos_h, sin_h = rotary_emb_hw(act_hidden, kv_indexes[:, 1])
        k_h = _apply_rope(k_h, cos_h, sin_h)
        cos_w, sin_w = rotary_emb_hw(act_hidden, act_indexes[:, 2])
        q_w = _apply_rope(q_w, cos_w, sin_w)
        cos_w, sin_w = rotary_emb_hw(act_hidden, kv_indexes[:, 2])
        k_w = _apply_rope(k_w, cos_w, sin_w)

        query_states = torch.cat([q_t, q_h, q_w], dim=-1)   # [B, H, La, D]
        key_states = torch.cat([k_t, k_h, k_w], dim=-1)     # [B, H_kv, Lk, D]
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_output = F.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attn_mask.to(dtype=query_states.dtype),
            dropout_p=0.0,
            scale=self.scaling,
        )
        attn_output = attn_output.transpose(1, 2).reshape(B, La, self.num_heads * self.head_dim)
        act_hidden = act_hidden + self.o_proj(attn_output)

        residual = act_hidden
        normed = self.post_attention_layernorm(act_hidden)
        act_hidden = residual + self.down_proj(self.act_fn(self.gate_proj(normed)) * self.up_proj(normed))
        return act_hidden


class ActBranch(nn.Module):
    """Stack of narrow action layers reading context from backbone hidden states.

    Args:
        config: backbone llm config (hidden_size, head_dim, hidden_act,
            rms_norm_eps, attention_bias are read from it).
        num_backbone_layers: depth of the backbone the branch pairs against.
        num_layers: number of narrow act layers.
        num_heads / num_kv_heads: narrow attention head counts.
        mlp_intermediate: narrow MLP intermediate size.
        backbone_attn: the backbone layer-0 attention module; its
            ``rotary_emb`` / ``rotary_emb_hw`` are used (shared, not copied)
            for the branch's RoPE.
    """

    def __init__(
        self,
        config,
        num_backbone_layers: int,
        num_layers: int = 24,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        mlp_intermediate: int = 4096,
        backbone_attn: nn.Module | None = None,
    ):
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads={num_heads} must be a multiple of num_kv_heads={num_kv_heads}")
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_layers = int(num_layers)
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if self.num_layers == 1:
            self.layer_map = [num_backbone_layers - 1]
        else:
            self.layer_map = [
                round(j * (num_backbone_layers - 1) / (self.num_layers - 1))
                for j in range(self.num_layers)
            ]

        self.layers = nn.ModuleList(
            ActBranchLayer(
                hidden_size=config.hidden_size,
                head_dim=head_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                mlp_intermediate=mlp_intermediate,
                hidden_act=config.hidden_act,
                rms_norm_eps=config.rms_norm_eps,
                attention_bias=bool(getattr(config, "attention_bias", False)),
            )
            for _ in range(self.num_layers)
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if backbone_attn is None:
            raise ValueError("backbone_attn is required (provides the shared rotary modules)")
        # Stored via object.__setattr__ on purpose: these are REFERENCES to
        # the backbone's rotary modules. Registering them as submodules would
        # duplicate their buffers in this module's state_dict and decouple
        # them from backbone .to()/.eval() calls.
        object.__setattr__(self, "_rotary_emb", backbone_attn.rotary_emb)
        object.__setattr__(self, "_rotary_emb_hw", backbone_attn.rotary_emb_hw)

    def forward(
        self,
        act_embeds: torch.Tensor,
        und_layer_hiddens: list[torch.Tensor],
        und_pad_mask: torch.Tensor,
        act_indexes: torch.Tensor,
        und_indexes: torch.Tensor,
        gradient_checkpointing: bool = False,
    ) -> torch.Tensor:
        """Args:
            act_embeds: [B, La, hidden] noisy-action tokens (encoder + t emb).
            und_layer_hiddens: list of [B, Lu, hidden], per-backbone-layer
                context hidden states (residual stream, pre-final-norm; the
                expert picks the slice per ``act_context_from`` — und prefix,
                cond section, or both — and detaches per
                ``act_context_detach``). The historical parameter names say
                "und" but any contiguous context slice works.
            und_pad_mask: [B, Lu], 1/True for real context tokens.
            act_indexes / und_indexes: [B, 3, La] / [B, 3, Lu] (t, h, w).
            gradient_checkpointing: wrap each branch layer in
                ``torch.utils.checkpoint`` (only when the module is training).

        Returns:
            [B, La, hidden] after the branch's final norm.
        """
        B, La, _ = act_embeds.shape
        Lu = und_pad_mask.shape[1]
        # act queries attend all und keys (pad-masked) + the whole act block.
        valid_k = torch.cat(
            [und_pad_mask.bool(), torch.ones(B, La, dtype=torch.bool, device=act_embeds.device)], dim=1
        )
        attn_mask = torch.zeros(B, 1, La, Lu + La, dtype=torch.float32, device=act_embeds.device)
        attn_mask = attn_mask.masked_fill(~valid_k[:, None, None, :], float("-inf"))

        hidden = act_embeds
        for layer, backbone_idx in zip(self.layers, self.layer_map):
            und_hidden = und_layer_hiddens[backbone_idx]
            if gradient_checkpointing and self.training:
                hidden = torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden,
                    und_hidden,
                    act_indexes,
                    und_indexes,
                    attn_mask,
                    self._rotary_emb,
                    self._rotary_emb_hw,
                    use_reentrant=False,
                )
            else:
                hidden = layer(
                    hidden,
                    und_hidden,
                    act_indexes,
                    und_indexes,
                    attn_mask,
                    self._rotary_emb,
                    self._rotary_emb_hw,
                )
        return self.norm(hidden)


@torch.no_grad()
def init_act_branch_from_gen(
    act_branch: ActBranch,
    lm_model: nn.Module,
    alpha_scaling: bool = True,
) -> dict:
    """Initialise every narrow act layer from the paired backbone layer's
    ``*_mot_gen`` weights (and the final norm from ``norm_mot_gen``).

    Interpolation/alpha policy mirrors
    ``scripts/flux2/preprocess_action_dit_flux2.py``: mismatched axes are
    linearly interpolated (float32), and when the LAST axis changes size the
    values are scaled by sqrt(src_last / dst_last) (this hits o_proj and the
    MLP down_proj, whose input dims shrink). q/k/v norms (head_dim identical)
    and the two layernorms are copied directly.
    """
    stats = {"copied": 0, "resized": 0}

    def _load(dst_param: torch.Tensor, src_param: torch.Tensor) -> None:
        if tuple(src_param.shape) == tuple(dst_param.shape):
            dst_param.copy_(src_param)
            stats["copied"] += 1
        else:
            value = _resized_value(src_param, tuple(dst_param.shape), alpha_scaling)
            dst_param.copy_(value.to(dtype=dst_param.dtype))
            stats["resized"] += 1

    def _load_linear(dst: nn.Linear, src: nn.Module) -> None:
        src = _base_linear(src)
        _load(dst.weight, src.weight)
        if dst.bias is not None and getattr(src, "bias", None) is not None:
            _load(dst.bias, src.bias)

    for layer, backbone_idx in zip(act_branch.layers, act_branch.layer_map):
        src_layer = lm_model.layers[backbone_idx]
        src_attn = src_layer.self_attn
        _load_linear(layer.q_proj, src_attn.q_proj_mot_gen)
        _load_linear(layer.k_proj, src_attn.k_proj_mot_gen)
        _load_linear(layer.v_proj, src_attn.v_proj_mot_gen)
        _load_linear(layer.o_proj, src_attn.o_proj_mot_gen)
        _load(layer.q_norm.weight, src_attn.q_norm_mot_gen.weight)
        _load(layer.q_norm_hw.weight, src_attn.q_norm_hw_mot_gen.weight)
        _load(layer.k_norm.weight, src_attn.k_norm_mot_gen.weight)
        _load(layer.k_norm_hw.weight, src_attn.k_norm_hw_mot_gen.weight)
        _load(layer.input_layernorm.weight, src_layer.input_layernorm_mot_gen.weight)
        _load(layer.post_attention_layernorm.weight, src_layer.post_attention_layernorm_mot_gen.weight)
        _load_linear(layer.gate_proj, src_layer.mlp_mot_gen.gate_proj)
        _load_linear(layer.up_proj, src_layer.mlp_mot_gen.up_proj)
        _load_linear(layer.down_proj, src_layer.mlp_mot_gen.down_proj)

    _load(act_branch.norm.weight, lm_model.norm_mot_gen.weight)

    logger.info(
        "init_act_branch_from_gen: %d layers, layer_map=%s, copied=%d resized=%d tensors (alpha_scaling=%s)",
        act_branch.num_layers, act_branch.layer_map, stats["copied"], stats["resized"], alpha_scaling,
    )
    return stats
