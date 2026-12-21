"""FlexAttention for the latent-CoT bottleneck mask (opt-in, training only).

WHY
---
`Qwen3VLPrimitivePolicy.cot_attention_mask` builds a dense [B, 1, L, L] bool mask. SDPA cannot
use its flash kernel with an arbitrary mask and falls back to the memory-efficient kernel
(`_efficient_attention_*` in the 2026-10-10 profile, job 5113); FA2 ignores a 4D mask outright,
which is why the CoT runs pin IW_ATTN=sdpa. FlexAttention takes the SAME rule as a `mask_mod`
and compiles it into a fused, block-sparse kernel, so the bottleneck costs about what plain
causal attention costs.

THE RULE (must equal `cot_attention_mask`, row for row)
--------------------------------------------------------
    non-CoT row q (cot_group[b, q] == 0):  kv <= q  and  valid[b, kv]
    CoT-A row   q (cot_group[b, q] == 1):  is_zA[b, kv]  or  (cot_group[b, kv] == 1 and kv <= q)
    CoT-B row   q (cot_group[b, q] == 2):  is_zB[b, kv]  or  (cot_group[b, kv] == 2 and kv <= q)
CoT rows do not consult `valid`, exactly like the dense builder (the CoT tail is never padding).

WHY NOT transformers' built-in "flex_attention"
------------------------------------------------
Its wrapper compiles with dynamic=False, and every batch here has a different length (prompt text
+ CoT tail). After torch._dynamo's recompile limit it silently falls back to the uncompiled
flex path, which is far slower than SDPA. `iw_flex` compiles with dynamic shapes instead.

USE
---
    register()                                   # once per process
    lm_text_config._attn_implementation = "iw_flex"
    mask = cot_block_mask(valid, cot_group, is_za, is_zb)      # BlockMask, pass as attention_mask
Only the language model is switched; the vision tower keeps its own implementation.
"""
from __future__ import annotations

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

NAME = "iw_flex"
_compiled = None


def _flex():
    global _compiled
    if _compiled is None:
        _compiled = torch.compile(flex_attention, dynamic=True)
    return _compiled


def cot_mask_mod(valid: torch.Tensor, cot_group: torch.Tensor,
                 is_za: torch.Tensor, is_zb: torch.Tensor):
    """mask_mod over per-sample [B, L] tensors (bool / int)."""
    def mask_mod(b, h, q, kv):
        causal = kv <= q
        g = cot_group[b, q]
        gk = cot_group[b, kv]
        base = causal & valid[b, kv]
        in_a = is_za[b, kv] | ((gk == 1) & causal)
        in_b = is_zb[b, kv] | ((gk == 2) & causal)
        return torch.where(g == 1, in_a, torch.where(g == 2, in_b, base))
    return mask_mod


def cot_block_mask(valid: torch.Tensor, cot_group: torch.Tensor | None = None,
                   is_za: torch.Tensor | None = None, is_zb: torch.Tensor | None = None,
                   block_size: int = 128) -> BlockMask:
    """BlockMask for one batch. With cot_group None it is causal + padding (non-CoT batches)."""
    B, L = valid.shape
    dev = valid.device
    valid = valid.bool()
    if cot_group is None:
        cot_group = torch.zeros(B, L, dtype=torch.int8, device=dev)
        is_za = is_zb = torch.zeros(B, L, dtype=torch.bool, device=dev)
    return create_block_mask(cot_mask_mod(valid, cot_group.to(torch.int8), is_za.bool(), is_zb.bool()),
                             B, None, L, L, device=dev, BLOCK_SIZE=block_size, _compile=True)


def dense_from_rule(valid, cot_group, is_za, is_zb):
    """The same rule materialised as a dense [B, 1, L, L] bool mask (tests only)."""
    B, L = valid.shape
    q = torch.arange(L, device=valid.device)[:, None]
    kv = torch.arange(L, device=valid.device)[None, :]
    causal = (kv <= q)[None]
    g = cot_group[:, :, None]
    gk = cot_group[:, None, :]
    base = causal & valid.bool()[:, None, :]
    in_a = is_za.bool()[:, None, :] | ((gk == 1) & causal)
    in_b = is_zb.bool()[:, None, :] | ((gk == 2) & causal)
    return torch.where(g == 1, in_a, torch.where(g == 2, in_b, base))[:, None]


def iw_flex_attention_forward(module, query, key, value, attention_mask, scaling=None,
                              dropout=0.0, **kwargs):
    """transformers AttentionInterface signature: q [B,H,L,D], k/v [B,Hkv,L,D] -> ([B,L,H,D], None)."""
    if not isinstance(attention_mask, BlockMask):
        raise TypeError("iw_flex needs a BlockMask (cot_block_mask); got %s -- the caller passed a "
                        "plain mask, which would silently drop the CoT bottleneck"
                        % type(attention_mask).__name__)
    if dropout:
        raise ValueError("iw_flex: attention dropout is not supported")
    out = _flex()(query, key, value, block_mask=attention_mask, scale=scaling,
                  enable_gqa=query.shape[1] != key.shape[1])
    return out.transpose(1, 2).contiguous(), None


def register():
    from transformers import AttentionInterface
    AttentionInterface.register(NAME, iw_flex_attention_forward)
    try:  # transformers >= 4.53: the mask builder dispatches on the impl name too
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, flex_attention_mask
        ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, flex_attention_mask)
    except Exception:  # noqa: BLE001 -- older transformers: we always pass a ready BlockMask
        pass
