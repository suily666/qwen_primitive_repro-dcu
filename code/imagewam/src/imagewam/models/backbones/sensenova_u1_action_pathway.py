"""Mixed und/gen/cond routing for the SenseNova-U1 NEO-Unify backbone.

The U1 backbone natively carries two MoT pathways (understanding / generation)
with per-type ``*_mot_gen`` parameters. This module implements the interleaved
forward over token types via **subclassing + class hot-swapping** (no vendored
copy of modeling_qwen3.py):

- ``Qwen3ActModel.forward_mixed`` runs the whole interleaved sequence
  [und prefix | cond observation tokens | noisy future-frame tokens] in a
  single pass with a 4D additive attention mask, routing each token to its
  pathway's parameters. Uniform (all-und) sequences keep using the inherited
  ``Qwen3Model.forward``, so the native generate/KV-cache path (needed for
  REASON autoregressive decoding) is untouched.
- ``enable_mixed_forward`` hot-swaps the language model's class in-place so
  ``forward_mixed`` becomes available; no layer is modified and no parameter
  is added.

Token types: 0=und (understanding pathway), 1=gen (noisy future frame,
generation pathway), 3=cond (clean observation encoded by the generation
pathway — the flux2-baseline-style action condition), 2=act (in-sequence
action tokens, used by the two in-sequence action implementations:
``act_impl="mot"`` routes them to the narrow per-layer ActMotLayer
submodules, while ``act_impl="gen_fused"`` routes them to the native
generation pathway parameters via ``act_in_gen=True``).

Per-token RoPE application mirrors ``Qwen3Attention.forward_und``
(modeling_qwen3.py:426-500) exactly: head_dim is split t | hw, hw is split
h | w, each axis chunk is qk-normed (pathway-specific norms), rotated with
its own rotary embedding (``rotary_emb`` for t, ``rotary_emb_hw`` for h/w)
and concatenated back.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from imagewam.utils.logging_config import get_logger

from sensenova_u1.models.neo_unify.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3Model,
    apply_rotary_pos_emb,
    repeat_kv,
)

logger = get_logger(__name__)

TOKEN_TYPE_UND = 0
TOKEN_TYPE_GEN = 1
# Action tokens (proprio + noisy action chunk) inside the backbone sequence —
# used by the two in-sequence action implementations: act_impl="mot"
# (processed by the narrow ActMotLayer submodule attached to each decoder
# layer, never by the suffix routing below) and act_impl="gen_fused"
# (routed to the generation pathway via ``_ROUTES_WITH_ACT_GEN``).
TOKEN_TYPE_ACT = 2
# Clean-observation tokens processed by the generation pathway (masked
# differently from the noisy future-frame gen tokens; see build_three_way_mask).
TOKEN_TYPE_COND = 3

# --- reason segment ids ----------------------------------------------------
# A SECOND axis alongside `type_tensor`.  `type_tensor` routes tokens to MoT
# pathway parameters and must keep its released meaning, but the reason layout
# needs to tell three kinds of und-typed token apart, and they differ only in
# what they may attend to.  (v1 has no history segment; when it comes back it
# becomes a fourth id and reads like a normal und token.)
SEG_UND = 0      # instruction, <img> blocks -- freely readable
SEG_LATENT = 1   # the K learnable reason tokens
SEG_COT = 2      # the CoT supervision segment at the sequence tail
# Legacy latent-imagination token type.  New MoT batches use clean COND K/V;
# this value remains routable only so older checkpoints/tools fail gracefully.
TOKEN_TYPE_IMAGINE = 4

# (token type, attribute suffix) for parameter routing inside one layer and
# for the final norm. COND and legacy IMAGINE reuse the ``*_mot_gen`` modules:
# both are generation-pathway image tokens. ACT is deliberately absent — in
# act_impl="mot" the narrow ActMotLayer handles it separately
# (sensenova_u1_act_mot.py); the act-aware code path must never fall through
# to this table (``mixed_decoder_layer_forward`` raises on that combination).
_ROUTES = (
    (TOKEN_TYPE_UND, ""),
    (TOKEN_TYPE_GEN, "_mot_gen"),
    (TOKEN_TYPE_COND, "_mot_gen"),
    (TOKEN_TYPE_IMAGINE, "_mot_gen"),
)
# act_impl="gen_fused": act tokens are processed by the native generation
# pathway parameters (``*_mot_gen``), adding no new backbone modules.
_ROUTES_WITH_ACT_GEN = _ROUTES + ((TOKEN_TYPE_ACT, "_mot_gen"),)


def mixed_attention_forward(
    attn: Qwen3Attention,
    hidden_states: torch.Tensor,
    type_tensor: torch.Tensor,
    indexes: torch.Tensor,
    attn_mask_4d: torch.Tensor | None,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    use_cache: bool = False,
    return_kv: bool = False,
    act_in_gen: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Single mixed und/gen/cond attention pass over an interleaved sequence.

    Args:
        attn: a ``Qwen3Attention`` module.
        hidden_states: [B, L, hidden] (already pathway-normed by the caller).
        type_tensor: [B, L] long, values in {0=und, 1=gen, 3=cond} (2=act is
            routable only with ``act_in_gen=True``).
        indexes: [B, 3, L] long (t, h, w) rotary position indexes per sample.
        attn_mask_4d: additive mask (0 / -inf) or None. Shape
            [B, 1, L, L_kv] where L_kv = L + past length (so a slice of the
            full-seq three-way mask works for cached decode steps).
        past_kv: optional ``(key, value)`` cached from an earlier pass, each
            [B, num_kv_heads, L_past, head_dim], post-RoPE and pre-``repeat_kv``.
            Concatenated in front of the current tokens' K/V.
        use_cache: also return the concatenated (post-RoPE, pre-``repeat_kv``)
            K/V so the caller can cache them.
        return_kv: return the K/V even without ``use_cache`` (used by the
            act-MoT pathway, which reads this layer's native K/V as context).
        act_in_gen: route act tokens (type 2) through the generation
            pathway parameters (act_impl="gen_fused"). Default False keeps
            the legacy routing table (act tokens are then expected to be
            handled by the ActMotLayer submodules instead).

    Returns:
        ``(output, present_kv)``: ``output`` is [B, L, hidden] attention
        output (pathway-specific o_proj applied); ``present_kv`` is the
        concatenated ``(key, value)`` when ``use_cache`` else None.
    """
    B, L, _ = hidden_states.shape
    config = attn.config
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = attn.head_dim
    routes = _ROUTES_WITH_ACT_GEN if act_in_gen else _ROUTES

    # --- per-type q/k/v projections, scattered back to the full sequence ---
    query_states = hidden_states.new_zeros(B, L, num_heads * head_dim)
    key_states = hidden_states.new_zeros(B, L, num_kv_heads * head_dim)
    value_states = hidden_states.new_zeros(B, L, num_kv_heads * head_dim)
    for token_type, suffix in routes:
        mask = type_tensor == token_type
        if not bool(mask.any()):
            continue
        query_states[mask] = getattr(attn, f"q_proj{suffix}")(hidden_states[mask])
        key_states[mask] = getattr(attn, f"k_proj{suffix}")(hidden_states[mask])
        value_states[mask] = getattr(attn, f"v_proj{suffix}")(hidden_states[mask])

    query_states = query_states.view(B, L, num_heads, head_dim)
    key_states = key_states.view(B, L, num_kv_heads, head_dim)
    value_states = value_states.view(B, L, num_kv_heads, head_dim).transpose(1, 2)

    # --- per-type qk-norms on the t / hw chunks (mirrors forward_und) ---
    def _norm_by_type(x: torch.Tensor, base_name: str) -> torch.Tensor:
        out = torch.zeros_like(x)
        for token_type, suffix in routes:
            mask = type_tensor == token_type
            if not bool(mask.any()):
                continue
            out[mask] = getattr(attn, f"{base_name}{suffix}")(x[mask])
        return out

    q_t, q_hw = query_states.chunk(2, dim=-1)
    k_t, k_hw = key_states.chunk(2, dim=-1)
    q_t = _norm_by_type(q_t, "q_norm").transpose(1, 2)   # [B, H, L, D/2]
    q_hw = _norm_by_type(q_hw, "q_norm_hw").transpose(1, 2)
    k_t = _norm_by_type(k_t, "k_norm").transpose(1, 2)
    k_hw = _norm_by_type(k_hw, "k_norm_hw").transpose(1, 2)
    q_h, q_w = q_hw.chunk(2, dim=-1)                     # [B, H, L, D/4]
    k_h, k_w = k_hw.chunk(2, dim=-1)

    # --- 3-axis RoPE with per-sample position indexes ---
    cos_t, sin_t = attn.rotary_emb(hidden_states, indexes[:, 0])
    q_t, k_t = apply_rotary_pos_emb(q_t, k_t, cos_t, sin_t)
    cos_h, sin_h = attn.rotary_emb_hw(hidden_states, indexes[:, 1])
    q_h, k_h = apply_rotary_pos_emb(q_h, k_h, cos_h, sin_h)
    cos_w, sin_w = attn.rotary_emb_hw(hidden_states, indexes[:, 2])
    q_w, k_w = apply_rotary_pos_emb(q_w, k_w, cos_w, sin_w)

    query_states = torch.cat([q_t, q_h, q_w], dim=-1)    # [B, H, L, D]
    key_states = torch.cat([k_t, k_h, k_w], dim=-1)      # [B, H_kv, L, D]

    if past_kv is not None:
        key_states = torch.cat([past_kv[0], key_states], dim=2)
        value_states = torch.cat([past_kv[1], value_states], dim=2)
    present_kv = (key_states, value_states) if (use_cache or return_kv) else None

    key_states = repeat_kv(key_states, attn.num_key_value_groups)
    value_states = repeat_kv(value_states, attn.num_key_value_groups)

    attn_mask = None
    if attn_mask_4d is not None:
        attn_mask = attn_mask_4d.to(dtype=query_states.dtype)

    attn_output = F.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=attn_mask,
        dropout_p=attn.attention_dropout if attn.training else 0.0,
        scale=attn.scaling,
    )
    attn_output = attn_output.transpose(1, 2).reshape(B, L, num_heads * head_dim)

    # --- per-type output projections ---
    output = torch.zeros_like(attn_output)
    for token_type, suffix in routes:
        mask = type_tensor == token_type
        if not bool(mask.any()):
            continue
        output[mask] = getattr(attn, f"o_proj{suffix}")(attn_output[mask])
    return output, present_kv


def mixed_decoder_layer_forward(
    layer: Qwen3DecoderLayer,
    hidden_states: torch.Tensor,
    type_tensor: torch.Tensor,
    indexes: torch.Tensor,
    attn_mask_4d: torch.Tensor | None,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    use_cache: bool = False,
    act_detach: bool = True,
    act_t_vec: torch.Tensor | None = None,
    act_in_gen: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """Mixed-routing decoder layer: per-type norm -> attention -> residual
    -> per-type norm -> per-type MLP -> residual (mirrors forward_und/gen).

    When the layer carries an ``act_mot`` submodule (act-MoT pathway) and the
    sequence contains act tokens — a fixed-size trailing block — the non-act
    prefix runs the standard mixed pass and its native post-RoPE K/V feed the
    act sublayer as context (detached when ``act_detach``); the act sublayer's
    attention/MLP deltas are scattered into the act positions. Non-act tokens
    never attend act keys, so their outputs are bit-identical to a run
    without act tokens.

    With ``act_in_gen=True`` (act_impl="gen_fused") and no ``act_mot``
    submodule, act tokens stay on the standard path and are routed to the
    generation pathway parameters.

    ``past_kv``/``use_cache`` are forwarded to the attention pass (the cache
    holds non-act K/V only); returns ``(hidden_states, present_kv)``."""
    act_mot = getattr(layer, "act_mot", None)
    is_act = type_tensor == TOKEN_TYPE_ACT
    if act_mot is None and bool(is_act.any()) and not act_in_gen:
        # Without an ActMotLayer and without act_in_gen routing, act tokens
        # would fall through every routing table and silently produce zeros.
        raise ValueError(
            "sequence contains act tokens but the layer has no act_mot submodule "
            "and act_in_gen=False; use act_impl='mot' (attach ActMotLayer) or "
            "act_impl='gen_fused' (act_in_gen=True)"
        )
    if act_mot is None or not bool(is_act.any()):
        routes = _ROUTES_WITH_ACT_GEN if act_in_gen else _ROUTES
        residual = hidden_states
        normed = torch.zeros_like(hidden_states)
        for token_type, suffix in routes:
            mask = type_tensor == token_type
            if not bool(mask.any()):
                continue
            normed[mask] = getattr(layer, f"input_layernorm{suffix}")(hidden_states[mask])

        attn_output, present_kv = mixed_attention_forward(
            layer.self_attn, normed, type_tensor, indexes, attn_mask_4d,
            past_kv=past_kv, use_cache=use_cache, act_in_gen=act_in_gen,
        )
        hidden_states = residual + attn_output

        residual = hidden_states
        output = torch.zeros_like(hidden_states)
        for token_type, suffix in routes:
            mask = type_tensor == token_type
            if not bool(mask.any()):
                continue
            output[mask] = getattr(layer, f"mlp{suffix}")(
                getattr(layer, f"post_attention_layernorm{suffix}")(hidden_states[mask])
            )
        return residual + output, present_kv

    # --- act-aware path: act tokens are a fixed-size trailing block ---
    L = hidden_states.shape[1]
    La = int(is_act[0].sum())
    L_na = L - La
    expected = torch.arange(L, device=type_tensor.device) >= L_na
    if not bool((is_act == expected.unsqueeze(0)).all()):
        raise ValueError("act tokens must form a trailing contiguous block of equal size per sample")

    residual = hidden_states
    present_kv = past_kv
    attn_out_na = None
    if L_na > 0:
        normed = torch.zeros_like(hidden_states[:, :L_na])
        for token_type, suffix in _ROUTES:
            mask = type_tensor[:, :L_na] == token_type
            if not bool(mask.any()):
                continue
            normed[mask] = getattr(layer, f"input_layernorm{suffix}")(hidden_states[:, :L_na][mask])
        mask_na = attn_mask_4d[:, :, :L_na, :L_na] if attn_mask_4d is not None else None
        attn_out_na, present_kv = mixed_attention_forward(
            layer.self_attn, normed, type_tensor[:, :L_na], indexes[:, :, :L_na], mask_na,
            past_kv=past_kv, use_cache=use_cache, return_kv=True,
        )

    # The act sublayer reads this layer's native context K/V (post-RoPE,
    # pre-repeat_kv; from the cache on act-only decode steps).
    act_attn_delta, act_mlp_delta = act_mot(
        hidden_states[:, L_na:],
        present_kv,
        indexes[:, :, L_na:],
        layer.self_attn,
        attn_mask_4d=attn_mask_4d[:, :, L_na:, :] if attn_mask_4d is not None else None,
        detach_context=act_detach,
        t_vec=act_t_vec,
    )
    # Concatenate non-act and act outputs instead of in-place scatter. torch.cat
    # is always autograd-safe, whereas index assignment on an intermediate
    # (output[:, L_na:] = ...) can break under use_reentrant=True checkpointing.
    if attn_out_na is not None:
        attn_output = torch.cat([attn_out_na, act_attn_delta], dim=1)
    else:
        attn_output = act_attn_delta
    hidden_states = residual + attn_output

    residual = hidden_states
    mlp_parts = []
    if L_na > 0:
        mlp_na = torch.zeros_like(hidden_states[:, :L_na])
        for token_type, suffix in _ROUTES:
            mask = type_tensor[:, :L_na] == token_type
            if not bool(mask.any()):
                continue
            mlp_na[mask] = getattr(layer, f"mlp{suffix}")(
                getattr(layer, f"post_attention_layernorm{suffix}")(hidden_states[:, :L_na][mask])
            )
        mlp_parts.append(mlp_na)
    mlp_parts.append(act_mlp_delta)
    output = torch.cat(mlp_parts, dim=1)
    return residual + output, present_kv


class Qwen3ActModel(Qwen3Model):
    """Qwen3Model with a mixed und/gen/cond forward used for training and
    joint-denoising passes.

    Only ``forward_mixed`` is added; the inherited ``forward`` (and therefore
    the native generate/KV-cache path used for REASON decoding) is unchanged.
    """

    def forward_mixed(
        self,
        inputs_embeds: torch.Tensor,
        type_tensor: torch.Tensor,
        indexes: torch.Tensor,
        attn_mask_4d: torch.Tensor | None,
        gradient_checkpointing: bool = False,
        return_layer_hidden: bool = False,
        return_layer_kv: bool = False,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        act_detach: bool = True,
        act_t_vec: torch.Tensor | None = None,
        act_in_gen: bool = False,
    ):
        """Run the interleaved sequence once and return final hidden states.

        Args:
            inputs_embeds: [B, L, hidden].
            type_tensor: [B, L] long, values in {0=und, 1=gen, 3=cond}.
            indexes: [B, 3, L] long (t, h, w) rotary position indexes.
            attn_mask_4d: [B, 1, L, L_kv] additive mask (0 / -inf) or None;
                with ``past_kvs``, L_kv = L + past length (pass the
                corresponding row/col slice of the full-seq mask).
            gradient_checkpointing: wrap each layer in
                ``torch.utils.checkpoint`` (only when the module is training;
                ignored on cached inference passes).
            return_layer_hidden: also return every layer's residual-stream
                output (pre-final-norm, full-length sequence) as a list —
                used by the narrow act branch (``sensenova_u1_act_branch``)
                as its per-layer K/V context source.
            return_layer_kv: also return every layer's native (key, value)
                tensors (post-RoPE, pre-``repeat_kv``, full-length sequence)
                as a list — used by the act tower
                (``sensenova_u1_act_tower``) as its per-layer context. Kept
                in the autograd graph (works under gradient checkpointing:
                the K/V are returned as checkpoint-segment outputs).
            past_kvs: optional per-layer cached prefix ``(key, value)`` (as
                returned with ``use_cache=True``); each layer concatenates its
                entry in front of the current tokens' K/V.
            use_cache: also return the per-layer ``(key, value)`` tensors
                (post-RoPE, pre-``repeat_kv``) for caching.
            act_detach: detach the context K/V read by the act-MoT sublayers
                (action-loss gradients stay out of the backbone; irrelevant
                when no act tokens are present).
            act_t_vec: action flow-matching timestep embedding ([B, hidden] or
                [B, 1, hidden]); projected once by the shared
                ``act_mot_t_proj`` and fed to every act-MoT sublayer's
                per-block adaLN modulation. None (or a model without
                ``act_mot_t_proj``) keeps the legacy unmodulated behaviour.
            act_in_gen: route act tokens (type 2) through the native
                generation pathway parameters (act_impl="gen_fused"),
                including the final ``norm_mot_gen``; with False they use
                ``norm_mot_act`` and are expected to be handled by the
                ActMotLayer submodules.

        Returns:
            ``output``: [B, L, hidden] after per-type final norm (norm /
            norm_mot_gen; for act tokens norm_mot_act, or norm_mot_gen when
            ``act_in_gen=True``). With
            ``return_layer_hidden=True``, a tuple
            ``(output, layer_hiddens)``; with ``use_cache=True``, a tuple
            ``(output, present_kvs)``; with both,
            ``(output, layer_hiddens, present_kvs)``.
            ``return_layer_kv=True`` inserts the layer K/V list before
            ``present_kvs`` (e.g. ``(output, layer_kvs)`` or
            ``(output, layer_hiddens, layer_kvs, present_kvs)``).
        """
        hidden_states = inputs_embeds
        layer_hiddens: list[torch.Tensor] = []
        layer_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        present_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        use_checkpoint = gradient_checkpointing and self.training and past_kvs is None and not use_cache
        if act_t_vec is not None:
            t_proj = getattr(self, "act_mot_t_proj", None)
            if t_proj is not None:
                if act_t_vec.ndim == 3:
                    act_t_vec = act_t_vec.squeeze(1)
                act_t_vec = t_proj(act_t_vec.to(t_proj.weight.dtype))
            else:
                act_t_vec = None
        for layer_idx, layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            if use_checkpoint:
                hidden_states, present_kv = torch.utils.checkpoint.checkpoint(
                    mixed_decoder_layer_forward,
                    layer,
                    hidden_states,
                    type_tensor,
                    indexes,
                    attn_mask_4d,
                    None,
                    return_layer_kv,
                    act_detach,
                    act_t_vec,
                    act_in_gen,
                    use_reentrant=False,
                )
            else:
                hidden_states, present_kv = mixed_decoder_layer_forward(
                    layer, hidden_states, type_tensor, indexes, attn_mask_4d,
                    past_kv=past_kvs[layer_idx] if past_kvs is not None else None,
                    use_cache=use_cache or return_layer_kv,
                    act_detach=act_detach,
                    act_t_vec=act_t_vec,
                    act_in_gen=act_in_gen,
                )
            if use_cache:
                present_kvs.append(present_kv)
            if return_layer_kv:
                layer_kvs.append(present_kv)
            if return_layer_hidden:
                layer_hiddens.append(hidden_states)

        output = torch.zeros_like(hidden_states)
        for token_type, suffix in _ROUTES:
            mask = type_tensor == token_type
            if not bool(mask.any()):
                continue
            output[mask] = getattr(self, f"norm{suffix}")(hidden_states[mask])
        act_mask = type_tensor == TOKEN_TYPE_ACT
        if bool(act_mask.any()):
            if act_in_gen:
                output[act_mask] = self.norm_mot_gen(hidden_states[act_mask])
            else:
                output[act_mask] = self.norm_mot_act(hidden_states[act_mask])
        result = (output,)
        if return_layer_hidden:
            result = result + (layer_hiddens,)
        if return_layer_kv:
            result = result + (layer_kvs,)
        if use_cache:
            result = result + (present_kvs,)
        return result[0] if len(result) == 1 else result


def enable_mixed_forward(neo_model) -> None:
    """Hot-swap the language model of a NEOChatModel into ``Qwen3ActModel``
    so ``forward_mixed`` becomes available.

    No decoder layer is modified and no parameter is added: the class swap
    only exposes the mixed und/gen/cond forward (the layers already carry the
    native und/gen pathway parameters). The narrow act branch lives outside
    the backbone (``sensenova_u1_act_branch``).
    """
    lm_model = neo_model.language_model.model
    if not isinstance(lm_model, Qwen3ActModel):
        # Same class layout (no __slots__); swaps in forward_mixed without
        # re-instantiating (and re-initialising) the pretrained model.
        lm_model.__class__ = Qwen3ActModel
    logger.info("enable_mixed_forward: forward_mixed enabled (und/gen/cond routing)")


class ActionTokenEncoder(nn.Module):
    """Encode a noisy action chunk [B, T, action_dim] into hidden-size tokens.

    A linear projection plus a learnable per-step embedding (by chunk
    position). The flow-matching timestep embedding is added by the caller.
    """

    def __init__(self, action_dim: int, hidden_size: int, max_steps: int = 64):
        super().__init__()
        self.proj = nn.Linear(action_dim, hidden_size)
        self.step_embedding = nn.Embedding(max_steps, hidden_size)
        self.max_steps = max_steps

    def forward(self, noisy_action: torch.Tensor) -> torch.Tensor:
        T = noisy_action.shape[1]
        if T > self.max_steps:
            raise ValueError(f"action chunk length {T} exceeds max_steps={self.max_steps}")
        steps = torch.arange(T, device=noisy_action.device)
        return self.proj(noisy_action) + self.step_embedding(steps).unsqueeze(0)


class ActionHead(nn.Module):
    """Shallow MLP action head (mirrors the shallow fm_head structure:
    Linear -> GELU -> Linear), predicting v (= noise - action) in action
    space, following the ImageWAM recipe.

    The output projection intentionally keeps the standard ``nn.Linear``
    initialization, matching the non-zero Flux2 action-head projection. A
    zero-initialized output would make the first backward pass update only
    the output layer; gradients into the action expert and encoder would be
    exactly zero until that layer moved away from zero, which is especially
    harmful during the long learning-rate warmup used by RobotWin.
    """

    def __init__(self, hidden_size: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size, bias=True),
            nn.GELU(),
            nn.Linear(hidden_size, action_dim, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_three_way_mask(
    t_indexes: torch.Tensor,
    type_tensor: torch.Tensor,
    pad_mask: torch.Tensor,
    seg_tensor: torch.Tensor | None = None,
    view_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the [B, 1, L, L] additive attention mask (0 / -inf) for the
    interleaved [und prefix | cond observation | gen future-frame] sequence.

    Rules (query i, key j):
      - und queries: keys restricted to und tokens with the block-causal rule
        of ``create_block_causal_mask`` (t_j == t_i or j <= i), which keeps
        image-patch tokens (shared t) bidirectional and text causal;
      - cond queries: all und tokens + the whole cond block (never the gen
        future block, so no future information leaks into the features the
        act branch reads);
      - gen queries (parallel per-view denoising): every NON-IMAGE und key
        (instruction text, reason latents, proprio) plus the image keys of
        the query's OWN view only -- its und <img> block, its own gen block,
        and its own cond slice when a cond section exists.  Noisy gen tokens
        of different views never see each other: native SenseNova-U1.5
        multi-image generation is strictly sequential (image N fully denoised
        and re-encoded clean before image N+1 starts,
        `interleave_gen_image_only`), so joint cross-view attention among
        simultaneously-noisy blocks is a topology the pretrained gen weights
        never ran -- under `gen_views=all` it collapsed reconstruction to
        noise texture from step 500 and never recovered (srun-job-560,
        psnr_rg 11.8 -> 9.5 over 23.5k steps).  Per-view isolation makes each
        view a native-style single-image generation conditioned on the text
        and its own clean observation.  Sequences that contain gen tokens
        MUST pass `view_tensor`.
      - padding is masked in both directions (a diagonal self-loop is kept
        on padded queries so no softmax row is fully -inf).

    With `seg_tensor` (the reason pathway) two further rules apply, and they
    are the whole mechanism by which the latent tokens become a bottleneck:

      - the CoT segment is WRITE-ONLY: no other query may read it;
      - the CoT segment reads ONLY the latent tokens plus its own causal
        prefix -- not the <img> blocks, not the instruction, not cond/gen.

    Args:
        t_indexes: [B, L] long, t-axis rotary position per token.
        type_tensor: [B, L] long, values in {0=und, 1=gen, 3=cond}.
        pad_mask: [B, L], 1/True for real tokens, 0/False for padding.
        seg_tensor: optional [B, L] long in {SEG_UND, SEG_LATENT, SEG_COT}.
        view_tensor: [B, L] long, view id (>= 0) for image tokens -- the und
            <img> blocks, the cond slices, the gen blocks -- and -1 for every
            non-image token.  Required whenever `type_tensor` contains gen
            tokens; may be None for context-only sequences (no gen queries).
    """
    B, L = type_tensor.shape
    device = type_tensor.device

    type_i = type_tensor.unsqueeze(2)  # [B, L, 1] queries
    type_j = type_tensor.unsqueeze(1)  # [B, 1, L] keys
    t_i = t_indexes.unsqueeze(2)
    t_j = t_indexes.unsqueeze(1)
    pos = torch.arange(L, device=device)
    pos_i = pos.view(1, L, 1)
    pos_j = pos.view(1, 1, L)

    allow_und = (type_j == TOKEN_TYPE_UND) & ((t_j == t_i) | (pos_j <= pos_i))
    allow_cond = (type_j == TOKEN_TYPE_UND) | (type_j == TOKEN_TYPE_COND)
    # Parallel per-view denoising (see the docstring).  A noisy gen token
    # reads (a) every non-image und key -- instruction text, reason latents,
    # proprio -- and (b) image keys of ITS OWN view only: its und <img> block
    # (with act_context_from="und" there is no cond section and the
    # und-encoded observation IS the conditioning), its own gen block, and
    # its own cond slice when one exists.  The gradient-coupling argument
    # that once justified `allow_gen` admitting the whole cond block
    # (measure_grad_balance.py: d(L_video)/d(K_cond) is exactly zero without
    # it) survives per view: the video objective still shapes the observation
    # features the act pathway reads, just view-locally.  `allow_und` /
    # `allow_cond` / the CoT rules are deliberately untouched, so the context
    # K/V the act pathway reads stay bit-identical between training and
    # cached inference.
    if view_tensor is None:
        if bool((type_tensor == TOKEN_TYPE_GEN).any()):
            raise ValueError(
                "sequences containing gen tokens must pass `view_tensor`: "
                "without it `allow_gen` would have to fall back to the joint "
                "cross-view topology that collapsed gen_views=all "
                "(srun-job-560), and that must never happen silently"
            )
        # Context-only sequence: no gen queries exist, the value below is
        # never selected by the torch.where.
        allow_gen = torch.zeros_like(allow_cond)
    else:
        view_i = view_tensor.unsqueeze(2)  # [B, L, 1] queries
        view_j = view_tensor.unsqueeze(1)  # [B, 1, L] keys
        own_view = (view_j >= 0) & (view_j == view_i)
        allow_gen = (
            ((type_j == TOKEN_TYPE_UND) & ((view_j < 0) | own_view))
            | ((type_j == TOKEN_TYPE_GEN) & own_view)
            | ((type_j == TOKEN_TYPE_COND) & own_view)
        )
    allow = torch.where(
        type_i == TOKEN_TYPE_UND,
        allow_und,
        torch.where(type_i == TOKEN_TYPE_COND, allow_cond, allow_gen),
    )

    if seg_tensor is not None:
        seg_i = seg_tensor.unsqueeze(2)  # queries
        seg_j = seg_tensor.unsqueeze(1)  # keys
        is_cot_q = seg_i == SEG_COT
        is_cot_k = seg_j == SEG_COT
        # (1) CoT is write-only.  Without this the leak is not through `und`
        # (CoT sits after everything, so `pos_j <= pos_i` already blocks it)
        # but through cond/gen: `allow_cond`/`allow_gen` admit EVERY und-typed
        # key unconditionally, and the action tower reads the cond section --
        # so the ground-truth CoT text would reach the tower during training
        # and vanish at inference.  That is exactly the train/infer collapse
        # the whole design is built to avoid.
        allow = allow & (~is_cot_k | is_cot_q)
        # (2) CoT reads only the latents (+ its own causal prefix).  Ordering
        # alone does NOT build the bottleneck: `allow_und`'s `pos_j <= pos_i`
        # clause would let CoT attend the <img> blocks directly and write
        # Grounding from the image, leaving the latents untouched while the
        # CE curve looks perfectly healthy.
        cot_keys = (seg_j == SEG_LATENT) | (is_cot_k & (pos_j <= pos_i))
        allow = torch.where(is_cot_q, cot_keys, allow)

    valid_key = pad_mask.bool().unsqueeze(1)  # [B, 1, L]
    allow = allow & valid_key
    allow = allow | torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)

    additive = torch.zeros(B, 1, L, L, dtype=torch.float32, device=device)
    additive = additive.masked_fill(~allow.unsqueeze(1), float("-inf"))
    return additive


def build_mot_mask(
    t_indexes: torch.Tensor,
    type_tensor: torch.Tensor,
    pad_mask: torch.Tensor,
) -> torch.Tensor:
    """Build the [B, 1, L, L] additive attention mask (0 / -inf) for the
    act-MoT sequence
    [und prefix | clean cond | video gen | act] (act always trailing).

    Rules (query i, key j):
      - und queries: keys restricted to und tokens with the block-causal rule
        (t_j == t_i or j <= i), same as ``build_three_way_mask``;
      - cond queries: all und + the whole cond block;
      - gen (video) queries: all und + the whole gen block + cond, so the
        video objective trains the clean-observation features the act
        pathway reads (see `build_three_way_mask`);
      - imagine queries: legacy compatibility rule; new MoT batches do not
        emit this token type;
      - act queries: all und + cond + act tokens — the clean observation
        condition is visible, while the noisy future-video block is hidden
        (no future-target leakage into actions);
      - no non-act query ever sees act keys (the video/REASON objectives are
        bit-identical to a run without act tokens);
      - padding is masked in both directions (a diagonal self-loop is kept
        on padded queries so no softmax row is fully -inf).

    Args:
        t_indexes: [B, L] long, t-axis rotary position per token.
        type_tensor: [B, L] long, values in {0=und, 1=gen, 2=act, 3=cond,
            4=imagine} (type 4 is retained only for old checkpoints).
        pad_mask: [B, L], 1/True for real tokens, 0/False for padding.
    """
    B, L = type_tensor.shape
    device = type_tensor.device

    type_i = type_tensor.unsqueeze(2)  # [B, L, 1] queries
    type_j = type_tensor.unsqueeze(1)  # [B, 1, L] keys
    t_i = t_indexes.unsqueeze(2)
    t_j = t_indexes.unsqueeze(1)
    pos = torch.arange(L, device=device)
    pos_i = pos.view(1, L, 1)
    pos_j = pos.view(1, 1, L)

    allow_und = (type_j == TOKEN_TYPE_UND) & ((t_j == t_i) | (pos_j <= pos_i))
    allow_cond = (type_j == TOKEN_TYPE_UND) | (type_j == TOKEN_TYPE_COND)
    # Generation queries also read the clean cond block. This is the only
    # path by which the video objective can shape the representation the
    # action pathway reads: the act branch/tower consumes the cond K/V, and
    # without cond in `allow_gen` the measured d(L_video)/d(K_cond) is
    # EXACTLY zero (scripts/sensenova_u1/measure_grad_balance.py), leaving
    # the two objectives coupled only through shared `*_mot_gen` weights
    # whose update directions measure as orthogonal (cos ~ 0.004).
    # This matches FLUX.2/ImageWAM, where the noisy target attends the same
    # ref tokens the action expert reads (imagewam.py `mask[:, x0:a0, t0:a0]`),
    # and SenseNova-U1's own `create_block_causal_mask`, which lets the noisy
    # image attend every preceding reference image. cond carries the
    # REFERENCE frame (video[:, :, 0]) while gen predicts the LAST frame, so
    # no future target leaks. `allow_cond` is deliberately unchanged: cond
    # hidden states still depend on [und | cond] only, so the act context
    # K/V stay bit-identical between training and cached inference.
    # NOTE: unlike `build_three_way_mask`, this keeps the legacy JOINT
    # cross-view gen rule -- the in-sequence impls (mot/gen_fused) have no
    # per-view isolation.  Do not run them with gen_views="all": that is the
    # exact topology that collapsed reconstruction in srun-job-560.
    allow_gen = (
        (type_j == TOKEN_TYPE_UND)
        | (type_j == TOKEN_TYPE_GEN)
        | (type_j == TOKEN_TYPE_COND)
    )
    allow_imagine = (type_j == TOKEN_TYPE_UND) | (type_j == TOKEN_TYPE_IMAGINE)
    # Keep the action pathway coupled to the clean condition and its own
    # tokens.  Do not make this a broad ``!= GEN`` test: a stale/accidental
    # imagine token must not silently become an action observation.
    allow_act = (type_j == TOKEN_TYPE_UND) | (type_j == TOKEN_TYPE_COND) | (type_j == TOKEN_TYPE_ACT)
    allow = torch.where(
        type_i == TOKEN_TYPE_UND,
        allow_und,
        torch.where(
            type_i == TOKEN_TYPE_COND,
            allow_cond,
            torch.where(
                type_i == TOKEN_TYPE_ACT,
                allow_act,
                torch.where(type_i == TOKEN_TYPE_IMAGINE, allow_imagine, allow_gen),
            ),
        ),
    )

    valid_key = pad_mask.bool().unsqueeze(1)  # [B, 1, L]
    allow = allow & valid_key
    allow = allow | torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)

    additive = torch.zeros(B, 1, L, L, dtype=torch.float32, device=device)
    additive = additive.masked_fill(~allow.unsqueeze(1), float("-inf"))
    return additive
