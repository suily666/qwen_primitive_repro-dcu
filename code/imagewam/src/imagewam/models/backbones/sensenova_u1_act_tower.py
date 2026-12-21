"""Independent narrow action tower for the SenseNova-U1 NEO-Unify backbone
(``act_impl="tower"``), following the Flux2 action-expert blueprint adapted to
U1.5's native mechanisms.

Design (see the module-level blueprint discussion):

- Action tokens never enter the backbone sequence. The backbone runs only
  [und prefix | cond | gen] and exposes each decoder layer's NATIVE context
  K/V (its own ``k/v_proj[_mot_gen]`` outputs, post qk-norm, post RoPE,
  pre-``repeat_kv`` — exactly what the backbone itself attends to). The tower
  reads them directly, with no learned re-projection: this is the Flux2
  joint-attention computation, split into two towers (legal because backbone
  tokens never attend action tokens).
- The tower keeps its own narrow residual stream (``dim``, default 1024)
  across ``num_backbone_layers`` blocks paired 1:1 with the backbone — like
  Flux2's slim expert, whose residual (1024) is independent of the trunk's
  (3072). q is full-width (``num_heads * head_dim`` matching the backbone
  attention inner dim); the GQA kv-head count MUST equal the backbone's so
  native context K/V and tower self K/V concatenate in one SDPA.
- Time conditioning follows U1.5's native input-embedding mechanism (NOT
  Flux2's per-block AdaLN): the shared pretrained ``timestep_embedder`` is
  fed ``1 - sigma`` (sigma = t / num_train_timesteps) so its input semantics
  match the image FM convention (1 = clean, 0 = pure noise — the action
  scheduler's sigma runs the opposite way, hence the flip), projected to the
  tower width by a small ``t_proj`` and added to the input token embeddings.
- No learned step embedding: each act token gets its own h-axis rotary index
  (t = after the cond slot, h = arange(horizon), w = 0), same convention as
  the branch/mot layouts.
- ``init_act_tower_from_gen`` initialises every block from the paired
  backbone layer's ``*_mot_gen`` weights with the interpolation +
  alpha-scaling policy of ``sensenova_u1_act_branch.init_act_branch_from_gen``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from imagewam.utils.logging_config import get_logger

from .sensenova_u1_act_branch import _apply_rope, _base_linear, _resized_value
from .sensenova_u1_action_pathway import ActionHead

from sensenova_u1.models.neo_unify.modeling_qwen3 import (
    Qwen3RMSNorm,
    repeat_kv,
)
from transformers.activations import ACT2FN

logger = get_logger(__name__)


class ActTowerBlock(nn.Module):
    """One pre-norm block of the action tower.

    Structurally identical to a native backbone block (norm -> attention ->
    residual -> norm -> MLP -> residual) at a narrower residual width. The
    attention K/V are [native backbone context K/V | tower self K/V]; only
    the tower's own q/k need RoPE (the native context K/V are already
    post-RoPE).
    """

    def __init__(
        self,
        dim: int,
        head_dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_intermediate: int,
        hidden_act: str,
        rms_norm_eps: float,
    ):
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads={num_heads} must be a multiple of num_kv_heads={num_kv_heads}")
        self.dim = dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_key_value_groups = num_heads // num_kv_heads
        self.scaling = head_dim**-0.5

        self.norm1 = Qwen3RMSNorm(dim, eps=rms_norm_eps)
        self.q_proj = nn.Linear(dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, dim, bias=False)
        # Same t | hw chunk qk-norm convention as the backbone.
        self.q_norm = Qwen3RMSNorm(head_dim // 2, eps=rms_norm_eps)
        self.q_norm_hw = Qwen3RMSNorm(head_dim // 2, eps=rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(head_dim // 2, eps=rms_norm_eps)
        self.k_norm_hw = Qwen3RMSNorm(head_dim // 2, eps=rms_norm_eps)

        self.norm2 = Qwen3RMSNorm(dim, eps=rms_norm_eps)
        self.gate_proj = nn.Linear(dim, mlp_intermediate, bias=False)
        self.up_proj = nn.Linear(dim, mlp_intermediate, bias=False)
        self.down_proj = nn.Linear(mlp_intermediate, dim, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(
        self,
        act_hidden: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        act_indexes: torch.Tensor,
        attn_mask: torch.Tensor,
        rotary_emb: nn.Module,
        rotary_emb_hw: nn.Module,
    ) -> torch.Tensor:
        """Args:
            act_hidden: [B, La, dim] tower residual stream.
            ctx_k / ctx_v: [B, num_kv_heads, Lc, head_dim] paired backbone
                layer's NATIVE context K/V (post qk-norm, post RoPE,
                pre-repeat_kv; NOT detached — gradients flow into the
                backbone unless the caller detaches).
            act_indexes: [B, 3, La] (t, h, w) rotary indexes for the act
                tokens (applied to the tower's own q/k only).
            attn_mask: [B, 1, La, Lc + La] additive mask (0 / -inf).
            rotary_emb / rotary_emb_hw: the backbone layer-0 attention's
                rotary modules (shared, not copied).
        """
        B, La, _ = act_hidden.shape
        normed = self.norm1(act_hidden)
        query_states = self.q_proj(normed).view(B, La, self.num_heads, self.head_dim)
        key_states = self.k_proj(normed).view(B, La, self.num_kv_heads, self.head_dim)
        value_states = self.v_proj(normed).view(B, La, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # qk-norm on the t / hw chunks, then split hw into h | w (mirrors
        # mixed_attention_forward; ctx K/V already carry their own RoPE).
        q_t, q_hw = query_states.chunk(2, dim=-1)
        k_t, k_hw = key_states.chunk(2, dim=-1)
        q_t = self.q_norm(q_t).transpose(1, 2)      # [B, H, La, D/2]
        q_hw = self.q_norm_hw(q_hw).transpose(1, 2)
        k_t = self.k_norm(k_t).transpose(1, 2)      # [B, H_kv, La, D/2]
        k_hw = self.k_norm_hw(k_hw).transpose(1, 2)
        q_h, q_w = q_hw.chunk(2, dim=-1)            # [B, H, La, D/4]
        k_h, k_w = k_hw.chunk(2, dim=-1)

        cos_t, sin_t = rotary_emb(act_hidden, act_indexes[:, 0])
        q_t = _apply_rope(q_t, cos_t, sin_t)
        k_t = _apply_rope(k_t, cos_t, sin_t)
        cos_h, sin_h = rotary_emb_hw(act_hidden, act_indexes[:, 1])
        q_h = _apply_rope(q_h, cos_h, sin_h)
        k_h = _apply_rope(k_h, cos_h, sin_h)
        cos_w, sin_w = rotary_emb_hw(act_hidden, act_indexes[:, 2])
        q_w = _apply_rope(q_w, cos_w, sin_w)
        k_w = _apply_rope(k_w, cos_w, sin_w)

        query_states = torch.cat([q_t, q_h, q_w], dim=-1)   # [B, H, La, D]
        key_states = torch.cat([k_t, k_h, k_w], dim=-1)     # [B, H_kv, La, D]
        # Native context K/V in front, tower self K/V appended (Flux2 joint
        # attention: act queries see [context keys | act keys] in one SDPA).
        key_states = torch.cat([ctx_k, key_states], dim=2)
        value_states = torch.cat([ctx_v, value_states], dim=2)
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
        normed = self.norm2(act_hidden)
        act_hidden = residual + self.down_proj(self.act_fn(self.gate_proj(normed)) * self.up_proj(normed))
        return act_hidden


class ActTower(nn.Module):
    """Stack of narrow action blocks reading the backbone's native per-layer
    context K/V, plus the action IO modules.

    Args:
        config: backbone llm config (head_dim, num_key_value_heads,
            hidden_act, rms_norm_eps are read from it).
        num_backbone_layers: depth of the backbone the tower pairs against
            (blocks pair 1:1 when ``num_layers`` matches it).
        action_dim: action chunk dimension.
        num_train_timesteps: action scheduler range (timesteps arrive in
            [0, num_train_timesteps]; sigma = t / num_train_timesteps).
        num_layers: number of tower blocks (default = backbone depth).
        layer_map: explicit block -> backbone-layer pairing, length
            ``num_layers``, strictly increasing, every entry in
            ``[0, num_backbone_layers)``.  Default None keeps the uniform
            interpolation below.

            A uniform map is wrong for backbones that inject visual detail at
            specific depths.  Qwen3-VL adds its multi-scale DeepStack features
            to LLM layers 0/1/2 and NOWHERE ELSE
            (``modeling_qwen3_vl.py``: ``layer_idx in
            range(len(deepstack_visual_embeds))``), while the uniform map for
            14 blocks over 28 layers is
            ``[0, 2, 4, 6, 8, 10, 12, 15, 17, 19, 21, 23, 25, 27]`` -- it hits
            0 and 2 but SKIPS 1.  A tower that needs sub-token spatial detail
            has to cover that window densely and may thin out later:
            ``[0, 1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 27]``.
        dim: tower residual width (default 1024, Flux2 slim-expert style).
        num_heads / num_kv_heads: attention head counts; ``num_kv_heads``
            MUST equal the backbone's so native context K/V concatenate.
        mlp_intermediate: MLP intermediate width (ratio 4 at the default).
        backbone_attn: the backbone layer-0 attention module; its
            ``rotary_emb`` / ``rotary_emb_hw`` are shared (not copied).
        timestep_embedder: the backbone's pretrained shared
            ``fm_modules["timestep_embedder"]`` (shared, not copied).
    """

    def __init__(
        self,
        config,
        num_backbone_layers: int,
        action_dim: int = 14,
        num_train_timesteps: int = 1000,
        num_layers: int | None = None,
        layer_map: list[int] | None = None,
        dim: int = 1024,
        num_heads: int = 32,
        num_kv_heads: int = 8,
        mlp_intermediate: int = 4096,
        backbone_attn: nn.Module | None = None,
        timestep_embedder: nn.Module | None = None,
    ):
        super().__init__()
        if num_kv_heads != int(config.num_key_value_heads):
            raise ValueError(
                f"tower kv heads ({num_kv_heads}) must equal the backbone's "
                f"({config.num_key_value_heads}) so native context K/V and "
                "tower self K/V concatenate in one SDPA"
            )
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        backbone_hidden = int(config.hidden_size)
        self.dim = int(dim)
        self.num_train_timesteps = int(num_train_timesteps)
        if layer_map is not None:
            lm = [int(i) for i in layer_map]
            if not lm:
                raise ValueError("layer_map must not be empty")
            if num_layers is not None and int(num_layers) != len(lm):
                raise ValueError(
                    f"num_layers ({num_layers}) != len(layer_map) ({len(lm)}); "
                    "pass one or the other, not two disagreeing values"
                )
            bad = [i for i in lm if not 0 <= i < int(num_backbone_layers)]
            if bad:
                raise ValueError(
                    f"layer_map entries {bad} outside [0, {num_backbone_layers})"
                )
            if any(b <= a for a, b in zip(lm, lm[1:])):
                raise ValueError(
                    f"layer_map must be strictly increasing, got {lm}; a block may "
                    "not read a backbone layer at or before the previous block's"
                )
            self.num_layers = len(lm)
            self.layer_map = lm
        else:
            self.num_layers = int(num_layers) if num_layers is not None else int(num_backbone_layers)
            if self.num_layers < 1:
                raise ValueError(f"num_layers must be >= 1, got {num_layers}")
            if self.num_layers == 1:
                self.layer_map = [num_backbone_layers - 1]
            else:
                self.layer_map = [
                    round(j * (num_backbone_layers - 1) / (self.num_layers - 1))
                    for j in range(self.num_layers)
                ]

        self.action_encoder = nn.Linear(int(action_dim), self.dim, bias=True)
        # The shared pretrained embedder outputs the backbone width; t_proj
        # narrows it to the tower width. Fed 1 - sigma so the embedder input
        # matches the image FM convention (1 = clean, 0 = pure noise).
        self.t_proj = nn.Linear(backbone_hidden, self.dim, bias=False)

        self.blocks = nn.ModuleList(
            ActTowerBlock(
                dim=self.dim,
                head_dim=head_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                mlp_intermediate=mlp_intermediate,
                hidden_act=config.hidden_act,
                rms_norm_eps=config.rms_norm_eps,
            )
            for _ in range(self.num_layers)
        )
        self.norm = Qwen3RMSNorm(self.dim, eps=config.rms_norm_eps)
        self.head = ActionHead(self.dim, int(action_dim))

        if backbone_attn is None or timestep_embedder is None:
            raise ValueError("backbone_attn and timestep_embedder are required (shared references)")
        # Stored via object.__setattr__ on purpose: these are REFERENCES to
        # backbone modules. Registering them as submodules would duplicate
        # their parameters/buffers in this module's state_dict and decouple
        # them from backbone .to()/.eval() calls.
        object.__setattr__(self, "_rotary_emb", backbone_attn.rotary_emb)
        object.__setattr__(self, "_rotary_emb_hw", backbone_attn.rotary_emb_hw)
        object.__setattr__(self, "_t_embedder", timestep_embedder)

    def forward(
        self,
        noisy_action: torch.Tensor,
        timestep_action: torch.Tensor,
        ctx_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        ctx_pad_mask: torch.Tensor,
        act_indexes: torch.Tensor,
        act_key_pad: torch.Tensor | None = None,
        gradient_checkpointing: bool = False,
    ) -> torch.Tensor:
        """Args:
            noisy_action: [B, La, action_dim] noisy action chunk (float).
            timestep_action: [B] action FM timestep in [0, num_train_timesteps].
            ctx_kvs: per-backbone-layer (key, value), each
                [B, num_kv_heads, Lc, head_dim] native context K/V over
                [und prefix | cond] (post qk-norm, post RoPE).
            ctx_pad_mask: [B, Lc], 1/True for real context tokens.
            act_indexes: [B, 3, La] (t, h, w) rotary indexes for act tokens.
            act_key_pad: [B, La] bool, True for padded action steps (masked
                out as attention keys, same semantics as the other act impls).
            gradient_checkpointing: wrap each block in
                ``torch.utils.checkpoint`` (only when the module is training).

        Returns:
            [B, La, action_dim] v-prediction (float).
        """
        B, La, _ = noisy_action.shape
        Lc = ctx_pad_mask.shape[1]
        x = self.action_encoder(noisy_action.to(self.action_encoder.weight.dtype))
        sigma = timestep_action.to(device=noisy_action.device, dtype=torch.float32) / float(
            self.num_train_timesteps
        )
        t_emb = self._t_embedder(1.0 - sigma)  # [B, backbone_hidden]
        x = x + self.t_proj(t_emb).unsqueeze(1).to(x.dtype)

        # act queries attend all ctx keys (pad-masked) + the valid act keys.
        if act_key_pad is not None:
            act_valid = ~act_key_pad.to(device=noisy_action.device, dtype=torch.bool)
        else:
            act_valid = torch.ones(B, La, dtype=torch.bool, device=noisy_action.device)
        valid_k = torch.cat([ctx_pad_mask.bool(), act_valid], dim=1)
        attn_mask = torch.zeros(B, 1, La, Lc + La, dtype=torch.float32, device=noisy_action.device)
        attn_mask = attn_mask.masked_fill(~valid_k[:, None, None, :], float("-inf"))

        for block, backbone_idx in zip(self.blocks, self.layer_map):
            ctx_k, ctx_v = ctx_kvs[backbone_idx]
            if gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    block,
                    x,
                    ctx_k,
                    ctx_v,
                    act_indexes,
                    attn_mask,
                    self._rotary_emb,
                    self._rotary_emb_hw,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x,
                    ctx_k,
                    ctx_v,
                    act_indexes,
                    attn_mask,
                    self._rotary_emb,
                    self._rotary_emb_hw,
                )
        return self.head(self.norm(x)).float()


@torch.no_grad()
def init_act_tower_from_gen(
    act_tower: ActTower,
    lm_model: nn.Module,
    alpha_scaling: bool = True,
) -> dict:
    """Initialise every tower block from the paired backbone layer's
    ``*_mot_gen`` weights (and the final norm from ``norm_mot_gen``).

    Interpolation/alpha policy mirrors
    ``sensenova_u1_act_branch.init_act_branch_from_gen``: mismatched axes are
    linearly interpolated (float32), and when the LAST axis changes size the
    values are scaled by sqrt(src_last / dst_last). q/k/v norms (head_dim
    identical) are copied directly. The action encoder, t_proj and output
    head have no backbone counterpart and keep their default init.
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

    for block, backbone_idx in zip(act_tower.blocks, act_tower.layer_map):
        src_layer = lm_model.layers[backbone_idx]
        src_attn = src_layer.self_attn
        _load_linear(block.q_proj, src_attn.q_proj_mot_gen)
        _load_linear(block.k_proj, src_attn.k_proj_mot_gen)
        _load_linear(block.v_proj, src_attn.v_proj_mot_gen)
        _load_linear(block.o_proj, src_attn.o_proj_mot_gen)
        _load(block.q_norm.weight, src_attn.q_norm_mot_gen.weight)
        _load(block.q_norm_hw.weight, src_attn.q_norm_hw_mot_gen.weight)
        _load(block.k_norm.weight, src_attn.k_norm_mot_gen.weight)
        _load(block.k_norm_hw.weight, src_attn.k_norm_hw_mot_gen.weight)
        _load(block.norm1.weight, src_layer.input_layernorm_mot_gen.weight)
        _load(block.norm2.weight, src_layer.post_attention_layernorm_mot_gen.weight)
        _load_linear(block.gate_proj, src_layer.mlp_mot_gen.gate_proj)
        _load_linear(block.up_proj, src_layer.mlp_mot_gen.up_proj)
        _load_linear(block.down_proj, src_layer.mlp_mot_gen.down_proj)

    _load(act_tower.norm.weight, lm_model.norm_mot_gen.weight)

    logger.info(
        "init_act_tower_from_gen: %d blocks, layer_map=%s, copied=%d resized=%d tensors (alpha_scaling=%s)",
        act_tower.num_layers, act_tower.layer_map, stats["copied"], stats["resized"], alpha_scaling,
    )
    return stats
