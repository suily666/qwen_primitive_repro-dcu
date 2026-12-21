"""Latent-CoT phase-out (opt-in, training only): supervise the CoT for the first N optimiser
steps, ramp lambda_cot down over M more, then train on actions alone with the CoT tail cut out
of the sequence.

Why: the held-out CoT-A CE bottoms out at the FIRST validation (4957: 0.67 at step 700 -> 1.91 at
the end; the text carries episode-specific boxes/coordinates and is memorised), while what the CoT
is for -- shaping the backbone's grounding -- has to happen while the backbone is still moving.
Early supervision, then retire it.

    lam = cot_lambda(step, base, until, decay)       # base for step < until, linear to 0 over decay
    b   = strip_cot_tail(b)                           # once lam == 0: drop the tail + cot_* keys

The tail is training-only text AFTER each sample's prompt (PromptBuilder), causally invisible to
every prompt/latent/verb position and masked out of their attention, so cutting it changes no
non-CoT output (scripts/action_space/test_cot_schedule.py checks this on a tiny policy).
Deployment never sees a tail, so nothing changes there. The latents stay in the prompt.
"""
from __future__ import annotations

import torch


def cot_lambda(step: int, base: float, until: int, decay: int) -> float:
    """lambda_cot for the optimiser step about to run. until <= 0 -> always base (feature off)."""
    if until <= 0:
        return float(base)
    if step < until:
        return float(base)
    if decay > 0 and step < until + decay:
        return float(base) * (1.0 - (step - until) / float(decay))
    return 0.0


def strip_cot_tail(b: dict) -> dict:
    """Remove the CoT tail from a `to_device` batch (in place; returns it).

    Drops cot_group / cot_targets / cot_weight and truncates every [.., L] prompt tensor
    (attention_mask, lm_kwargs.input_ids, lm_kwargs.recent_spans mask) to the longest non-CoT
    prefix. Rows shorter than that become ordinary right padding. Refuses a layout where a
    non-CoT token FOLLOWS a CoT token (the tail must be the end of every sample).
    """
    cg = b.pop("cot_group", None)
    b.pop("cot_targets", None)
    b.pop("cot_weight", None)
    if cg is None:
        return b
    am = b["attention_mask"]
    keep = am.bool() & (cg.to(am.device) == 0)
    n = keep.sum(dim=1)
    L = keep.shape[1]
    prefix = torch.arange(L, device=keep.device)[None, :] < n[:, None]
    if not torch.equal(keep, prefix):
        raise ValueError("strip_cot_tail: CoT tokens are not a suffix of every sample's prompt")
    Ln = int(n.max())
    b["attention_mask"] = prefix[:, :Ln].to(am.dtype)
    lk = dict(b["lm_kwargs"])
    lk["input_ids"] = lk["input_ids"][:, :Ln]
    rs = lk.get("recent_spans")
    if torch.is_tensor(rs) and rs.shape[-1] == L:
        lk["recent_spans"] = rs[..., :Ln]
    b["lm_kwargs"] = lk
    return b
