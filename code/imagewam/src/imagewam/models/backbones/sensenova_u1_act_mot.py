"""Act-MoT pathway for the SenseNova-U1 NEO-Unify backbone (act_impl="mot").

Unlike the narrow act branch (``sensenova_u1_act_branch.py``, an external
stack reading detached per-layer hidden states), here action tokens ARE part
of the backbone sequence and each decoder layer carries a narrow ``ActMotLayer``
submodule: a true third MoT pathway whose attention runs jointly with the
backbone's native und/gen K/V.

Per layer, act tokens (a fixed-size trailing block: proprio token + noisy
action chunk) keep the 4096-wide residual stream but are processed through a
narrow bottleneck (``dim`` << hidden_size) bridged by ``proj_down`` /
``proj_up``:

    x4096 -> RMSNorm -> proj_down
          -> h += gate1 * o_proj(attn)  # q from modulated h; K/V = cat(backbone
                                        # native context K/V (optionally
                                        # detached), act's own K/V from h)
          -> h += gate2 * MLP(modulated h)
          -> x4096 + proj_up(h parts)

With ``time_modulation`` enabled (the default), each layer carries a Flux2-style
adaLN ``modulation`` Linear producing per-block shift/scale/gate for the
attention and MLP sub-blocks from the (shared, projected) action flow-matching
timestep embedding — the narrow act pathway is trained from scratch, so it does
not inherit the backbone's "timestep only at the input embedding" privilege.
Set ``time_modulation=False`` to fall back to the legacy unmodulated structure.

The layer returns the attention/MLP deltas separately (``proj_up`` is linear,
so the main flow's two residual adds stay exact). Context K/V are the layer's
native post-RoPE pre-``repeat_kv`` K/V produced by the und/clean-cond/gen
pathways — layer-internal joint attention, not a re-projection of layer
outputs. Non-act tokens never see act keys (``build_mot_mask``), so the
video/REASON objectives are bit-identical to a run without act tokens.

Act kv-head count MUST equal the backbone's (context and act K/V are
concatenated along the sequence axis); narrowness comes from ``dim`` and the
MLP. ``head_dim`` matches the backbone so the same 3-axis RoPE / qk-norm
convention applies (rotary modules are borrowed from the layer's
``self_attn`` at call time).

``init_act_mot_from_gen`` initialises every ActMotLayer from its OWN layer's
``*_mot_gen`` weights with the interpolation + alpha-scaling policy of
``scripts/flux2/preprocess_action_dit_flux2.py`` (mismatched axes linearly
interpolated in float32; last-axis shrinks scaled by sqrt(src/dst)).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from imagewam.utils.logging_config import get_logger

from sensenova_u1.models.neo_unify.modeling_qwen3 import (
    Qwen3RMSNorm,
    repeat_kv,
)
from transformers.activations import ACT2FN

from .sensenova_u1_act_branch import _apply_rope, _base_linear, _resized_value

logger = get_logger(__name__)


class ActMotLayer(nn.Module):
    """Narrow per-layer act pathway (see module docstring for the structure)."""

    def __init__(
        self,
        config,
        dim: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        mlp_intermediate: int = 2048,
        time_modulation: bool = True,
    ):
        super().__init__()
        hidden_size = config.hidden_size
        head_dim = getattr(config, "head_dim", None) or hidden_size // config.num_attention_heads
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads={num_heads} must be a multiple of num_kv_heads={num_kv_heads}")
        if num_kv_heads != config.num_key_value_heads:
            raise ValueError(
                f"act kv heads ({num_kv_heads}) must equal the backbone's "
                f"({config.num_key_value_heads}) so context/act K/V concatenate"
            )
        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_key_value_groups = num_heads // num_kv_heads
        self.head_dim = head_dim

        self.norm_in = Qwen3RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.proj_down = nn.Linear(hidden_size, dim, bias=False)
        self.q_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, dim, bias=False)
        self.q_norm = Qwen3RMSNorm(head_dim // 2, eps=config.rms_norm_eps)
        self.q_norm_hw = Qwen3RMSNorm(head_dim // 2, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(head_dim // 2, eps=config.rms_norm_eps)
        self.k_norm_hw = Qwen3RMSNorm(head_dim // 2, eps=config.rms_norm_eps)
        self.norm_mid = Qwen3RMSNorm(dim, eps=config.rms_norm_eps)
        self.gate_proj = nn.Linear(dim, mlp_intermediate, bias=False)
        self.up_proj = nn.Linear(dim, mlp_intermediate, bias=False)
        self.down_proj = nn.Linear(mlp_intermediate, dim, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.proj_up = nn.Linear(dim, hidden_size, bias=False)
        self.time_modulation = bool(time_modulation)
        if self.time_modulation:
            # Flux2-style per-block adaLN: shift/scale/gate for the attention
            # and MLP sub-blocks, driven by the shared (projected) action
            # timestep vector. Normal (non-zero) init on purpose — a
            # zero-initialised gate would starve the from-scratch act pathway
            # of gradients during the long RobotWin LR warmup.
            self.norm_attn = Qwen3RMSNorm(dim, eps=config.rms_norm_eps)
            self.modulation = nn.Linear(dim, 6 * dim, bias=True)
            # Gates start at 1.0 (functional passthrough): the modulation
            # chunk order is shift1/scale1/gate1/shift2/scale2/gate2, so the
            # gate biases live at [2d:3d] and [5d:6d]. A near-zero random gate
            # suppresses both the pathway output and its gradients (~30x),
            # which is the suspected cause of the long action-loss plateau;
            # the Flux2 action expert avoids this via pretrained modulation
            # weights, so a fresh init needs the gate opened explicitly.
            with torch.no_grad():
                self.modulation.bias[2 * dim : 3 * dim].fill_(1.0)
                self.modulation.bias[5 * dim : 6 * dim].fill_(1.0)
        else:
            self.norm_attn = None
            self.modulation = None

    def forward(
        self,
        x: torch.Tensor,
        ctx_kv: tuple[torch.Tensor, torch.Tensor],
        act_indexes: torch.Tensor,
        backbone_attn: nn.Module,
        attn_mask_4d: torch.Tensor | None = None,
        detach_context: bool = True,
        t_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Args:
            x: [B, La, hidden] residual stream at the act positions (pre-layer).
            ctx_kv: (K, V) of the non-act context, each
                [B, num_kv_heads, Lctx, head_dim], post-RoPE pre-repeat_kv —
                this layer's native K/V (from the cache on decode steps).
            act_indexes: [B, 3, La] (t, h, w) rotary indexes of the act tokens.
            backbone_attn: the layer's ``Qwen3Attention`` (borrowed rotary
                modules and SDPA scaling).
            attn_mask_4d: [B, 1, La, Lctx+La] additive mask or None.
            detach_context: detach ctx_kv so action-loss gradients never
                enter the backbone.
            t_vec: [B, dim] action flow-matching timestep vector (already
                projected by ``act_mot_t_proj``); None keeps the legacy
                unmodulated behaviour.

        Returns:
            ``(attn_delta, mlp_delta)``, each [B, La, hidden]: the act
            pathway's two residual contributions (proj_up is linear, so the
            main flow's attention/MLP residual adds stay exact).
        """
        B, La, _ = x.shape
        h = self.proj_down(self.norm_in(x))

        gate_attn = gate_mlp = None
        if t_vec is not None and self.modulation is not None:
            shift1, scale1, gate1, shift2, scale2, gate2 = (
                self.modulation(F.silu(t_vec)).chunk(6, dim=-1)
            )
            attn_in = (1 + scale1.unsqueeze(1)) * self.norm_attn(h) + shift1.unsqueeze(1)
            gate_attn = gate1.unsqueeze(1)
            shift2, scale2, gate_mlp = shift2.unsqueeze(1), scale2.unsqueeze(1), gate2.unsqueeze(1)
        else:
            attn_in = h

        q = self.q_proj(attn_in).view(B, La, self.num_heads, self.head_dim)
        k = self.k_proj(attn_in).view(B, La, self.num_kv_heads, self.head_dim)
        v = self.v_proj(attn_in).view(B, La, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # qk-norms on the t / hw chunks (same convention as the backbone).
        q_t, q_hw = q.chunk(2, dim=-1)
        k_t, k_hw = k.chunk(2, dim=-1)
        q_t = self.q_norm(q_t).transpose(1, 2)      # [B, H, La, D/2]
        q_hw = self.q_norm_hw(q_hw).transpose(1, 2)
        k_t = self.k_norm(k_t).transpose(1, 2)      # [B, H_kv, La, D/2]
        k_hw = self.k_norm_hw(k_hw).transpose(1, 2)
        q_h, q_w = q_hw.chunk(2, dim=-1)            # [B, H, La, D/4]
        k_h, k_w = k_hw.chunk(2, dim=-1)

        # 3-axis RoPE with the act tokens' own position indexes (context K/V
        # arrive already rotated).
        cos_t, sin_t = backbone_attn.rotary_emb(x, act_indexes[:, 0])
        q_t = _apply_rope(q_t, cos_t, sin_t)
        k_t = _apply_rope(k_t, cos_t, sin_t)
        cos_h, sin_h = backbone_attn.rotary_emb_hw(x, act_indexes[:, 1])
        q_h = _apply_rope(q_h, cos_h, sin_h)
        k_h = _apply_rope(k_h, cos_h, sin_h)
        cos_w, sin_w = backbone_attn.rotary_emb_hw(x, act_indexes[:, 2])
        q_w = _apply_rope(q_w, cos_w, sin_w)
        k_w = _apply_rope(k_w, cos_w, sin_w)

        q = torch.cat([q_t, q_h, q_w], dim=-1)      # [B, H, La, D]
        k = torch.cat([k_t, k_h, k_w], dim=-1)      # [B, H_kv, La, D]

        k_ctx, v_ctx = ctx_kv
        if detach_context:
            k_ctx = k_ctx.detach()
            v_ctx = v_ctx.detach()
        key_states = torch.cat([k_ctx, k], dim=2)
        value_states = torch.cat([v_ctx, v], dim=2)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_mask = None
        if attn_mask_4d is not None:
            attn_mask = attn_mask_4d.to(dtype=q.dtype)
        attn_output = F.scaled_dot_product_attention(
            q, key_states, value_states,
            attn_mask=attn_mask,
            dropout_p=0.0,
            scale=backbone_attn.scaling,
        )
        attn_output = attn_output.transpose(1, 2).reshape(B, La, self.num_heads * self.head_dim)

        attn_out_d = self.o_proj(attn_output)
        if gate_attn is not None:
            attn_out_d = gate_attn * attn_out_d
        h = h + attn_out_d
        h_norm = self.norm_mid(h)
        if gate_mlp is not None:
            h_norm = (1 + scale2) * h_norm + shift2
        mlp_out_d = self.down_proj(self.act_fn(self.gate_proj(h_norm)) * self.up_proj(h_norm))
        if gate_mlp is not None:
            mlp_out_d = gate_mlp * mlp_out_d
        # proj_up is linear: proj_up(h_final) = proj_up(attn_out_d) + proj_up(mlp_out_d),
        # so the two deltas slot into the main flow's two residual adds exactly.
        return self.proj_up(attn_out_d), self.proj_up(mlp_out_d)


@torch.no_grad()
def init_act_mot_from_gen(lm_model: nn.Module, alpha_scaling: bool = True) -> dict:
    """Initialise every layer's ``act_mot`` submodule from that layer's own
    ``*_mot_gen`` weights (and ``norm_mot_act`` from ``norm_mot_gen``), with
    the interpolation + alpha-scaling policy shared with the act branch."""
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
        _load(dst.weight, _base_linear(src).weight)

    for layer in lm_model.layers:
        act = getattr(layer, "act_mot", None)
        if act is None:
            continue
        src_attn = layer.self_attn
        _load_linear(act.proj_down, src_attn.q_proj_mot_gen)
        _load_linear(act.proj_up, src_attn.o_proj_mot_gen)
        _load_linear(act.q_proj, src_attn.q_proj_mot_gen)
        _load_linear(act.k_proj, src_attn.k_proj_mot_gen)
        _load_linear(act.v_proj, src_attn.v_proj_mot_gen)
        _load_linear(act.o_proj, src_attn.o_proj_mot_gen)
        _load(act.q_norm.weight, src_attn.q_norm_mot_gen.weight)
        _load(act.q_norm_hw.weight, src_attn.q_norm_hw_mot_gen.weight)
        _load(act.k_norm.weight, src_attn.k_norm_mot_gen.weight)
        _load(act.k_norm_hw.weight, src_attn.k_norm_hw_mot_gen.weight)
        _load(act.norm_in.weight, layer.input_layernorm_mot_gen.weight)
        _load(act.norm_mid.weight, layer.post_attention_layernorm_mot_gen.weight)
        _load_linear(act.gate_proj, layer.mlp_mot_gen.gate_proj)
        _load_linear(act.up_proj, layer.mlp_mot_gen.up_proj)
        _load_linear(act.down_proj, layer.mlp_mot_gen.down_proj)

    _load(lm_model.norm_mot_act.weight, lm_model.norm_mot_gen.weight)
    return stats


def add_act_mot_pathway(
    neo_model,
    dim: int = 1024,
    num_heads: int = 16,
    num_kv_heads: int = 8,
    mlp_intermediate: int = 2048,
    time_modulation: bool = True,
    init_mode: str = "gen_copy",
) -> None:
    """Attach a narrow ``ActMotLayer`` to every decoder layer of a NEOChatModel
    (initialised from the layer's own ``*_mot_gen`` weights) and register the
    ``norm_mot_act`` final norm. Must be called BEFORE LoRA is applied so the
    interpolation init reads plain gen weights.

    ``init_mode``: ``"gen_copy"`` (default) copies/interpolates the layer's own
    gen-pathway weights via ``init_act_mot_from_gen``; ``"random"`` keeps the
    default PyTorch init of every ActMotLayer tensor (the proj_down/proj_up
    copy is semantically mismatched, and the random-adaLN-gate suppression is
    identical either way, so a clean random start is a valid ablation).

    With ``time_modulation`` (default), each ActMotLayer also gets a per-block
    adaLN ``modulation`` head and the model registers a shared
    ``act_mot_t_proj`` (hidden_size -> dim) that projects the action
    flow-matching timestep embedding into the per-layer modulation vectors.
    The name deliberately contains ``act_mot`` so the training freeze policy
    keeps it trainable.
    """
    lm_model = neo_model.language_model.model
    config = lm_model.config
    ref_weight = lm_model.layers[-1].input_layernorm.weight
    device, dtype = ref_weight.device, ref_weight.dtype

    added = 0
    for layer_idx, layer in enumerate(lm_model.layers):
        if getattr(layer, "act_mot", None) is not None:
            logger.warning("layer %d already has an act_mot submodule; skipping", layer_idx)
            continue
        act = ActMotLayer(
            config,
            dim=int(dim),
            num_heads=int(num_heads),
            num_kv_heads=int(num_kv_heads),
            mlp_intermediate=int(mlp_intermediate),
            time_modulation=bool(time_modulation),
        ).to(device=device, dtype=dtype)
        layer.add_module("act_mot", act)
        added += sum(p.numel() for p in act.parameters())

    if not hasattr(lm_model, "norm_mot_act"):
        norm_mot_act = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm_mot_act = norm_mot_act.to(device=device, dtype=dtype)
        lm_model.add_module("norm_mot_act", norm_mot_act)
        added += norm_mot_act.weight.numel()

    if bool(time_modulation) and not hasattr(lm_model, "act_mot_t_proj"):
        act_mot_t_proj = nn.Linear(config.hidden_size, int(dim), bias=True)
        act_mot_t_proj = act_mot_t_proj.to(device=device, dtype=dtype)
        lm_model.add_module("act_mot_t_proj", act_mot_t_proj)
        added += sum(p.numel() for p in act_mot_t_proj.parameters())

    if init_mode == "gen_copy":
        stats = init_act_mot_from_gen(lm_model)
    elif init_mode == "random":
        # Zero the (linear, output-side) proj_up so the act pathway starts as an
        # exact identity on the 4096-wide residual stream. With 42 layers of
        # random init and gates opened to 1.0, the untrained pathway otherwise
        # injects a sizeable random delta per layer and early training is spent
        # undoing the init. Gradients still reach the block: dL/d(proj_up.weight)
        # depends on the (non-zero) inner activations, so this does not
        # reintroduce the gate-suppression starvation the gate bias avoids.
        # Not applied under gen_copy, where proj_up intentionally carries
        # o_proj_mot_gen.
        with torch.no_grad():
            for layer in lm_model.layers:
                act = getattr(layer, "act_mot", None)
                if act is not None:
                    act.proj_up.weight.zero_()
        stats = {"init_mode": "random", "proj_up": "zero"}
    else:
        raise ValueError(f"Unsupported act_mot init_mode: {init_mode}. Expected 'gen_copy' or 'random'.")
    logger.info(
        "add_act_mot_pathway: %d layers x (dim=%d, heads=%d, kv_heads=%d, mlp=%d), "
        "+%.3fB act params, init_stats=%s",
        len(lm_model.layers), int(dim), int(num_heads), int(num_kv_heads),
        int(mlp_intermediate), added / 1e9, stats,
    )
