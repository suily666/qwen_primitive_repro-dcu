"""Action-as-Patch: a parameter-free codec putting each action step in the visual token space.

Motivation (PatchWAM, "An Action Is Worth One Patch"): a continuous action can be
presented to an image-generation backbone in the *same* format as an image patch,
so the backbone's existing input/output projections process it and no trainable
action head or separate action expert is needed.

Encoder / decoder
-----------------
With ``A`` action components and token width ``D``, let ``r = D // A``.  For each
step the encoder repeats every component ``r`` times and zero-pads the remaining
``D - r*A`` entries::

    E(a) = scale * [a_1 (x r), a_2 (x r), ..., a_A (x r), 0, ..., 0]

The decoder averages each group of ``r`` copies.  Because the fixed binary
pattern ``P`` satisfies ``P^T P = r I``, the decoder is the Moore-Penrose
pseudoinverse of the encoder: it is an exact left inverse (``DE(E(a)) = a`` up to
floating point) and, for a predicted token outside the range of ``E``, it returns
the least-squares-nearest action.  No reconstruction loss is needed, no
quantization happens, and actions never pass through the image autoencoder.

For RoboTwin / RoboDojo (A=14, D=128) that is r=9, 126 carrying entries and 2
zero-padded ones; for LIBERO (A=7) it is r=18, again 126 + 2.

Notes that matter downstream
---------------------------
* The codec operates on **normalized** actions only; the dataset-specific inverse
  transform is applied after decoding.
* The two zero-padded entries are *retained* in the flow-matching regression and
  discarded only at decode time (they are deterministic zeros, so their velocity
  target is just the noise).
* Only the layout is fixed here; positional coordinates and the attention mask
  live with the token sequence in ``imagewam.py`` (see ``build_action_ids``).
"""

from __future__ import annotations

from typing import Tuple

import torch

#: FLUX.2 VAE latent channel count, i.e. the width of an image patch token.
DEFAULT_TOKEN_WIDTH = 128
#: Fixed scaling constant multiplying the encoded action.
DEFAULT_SCALE = 1.0
#: Value on the first positional axis that marks the action group.  The values
#: 10 (current frame) / 0 (future frame) / 20 (actions) only separate the groups;
#: they do not represent physical time.
ACTION_GROUP_AXIS0 = 20.0


def replication_factor(action_dim: int, token_width: int = DEFAULT_TOKEN_WIDTH) -> int:
    """``r = D // A`` -- how many entries carry each action component."""
    action_dim = int(action_dim)
    token_width = int(token_width)
    if action_dim <= 0:
        raise ValueError(f"`action_dim` must be positive, got {action_dim}")
    if token_width <= 0:
        raise ValueError(f"`token_width` must be positive, got {token_width}")
    if action_dim > token_width:
        raise ValueError(
            f"Action-as-Patch needs `action_dim` <= `token_width`; got A={action_dim}, D={token_width}"
        )
    return token_width // action_dim


def codec_layout(
    action_dim: int,
    token_width: int = DEFAULT_TOKEN_WIDTH,
) -> Tuple[int, int, int]:
    """``(r, carrying, padded)`` -- replication factor, used entries, zero padding."""
    r = replication_factor(action_dim, token_width)
    carrying = r * int(action_dim)
    return r, carrying, int(token_width) - carrying


def encode(
    actions: torch.Tensor,
    *,
    action_dim: int | None = None,
    token_width: int = DEFAULT_TOKEN_WIDTH,
    scale: float = DEFAULT_SCALE,
) -> torch.Tensor:
    """Encode ``[..., A]`` normalized actions into ``[..., D]`` patch tokens.

    ``action_dim`` defaults to the last axis of ``actions``; pass it explicitly
    to make a shape mistake fail here rather than silently change the codec.
    """
    if action_dim is not None and int(actions.shape[-1]) != int(action_dim):
        raise ValueError(
            f"`actions` last dim is {int(actions.shape[-1])}, but `action_dim`={int(action_dim)}"
        )
    action_dim = int(actions.shape[-1])
    token_width = int(token_width)
    r = replication_factor(action_dim, token_width)
    scale = float(scale)

    leading = tuple(actions.shape[:-1])
    out = actions.new_zeros(*leading, token_width)
    # `unsqueeze(-1).expand(..., A, r)` then reshape gives exactly
    # [a_1 x r, a_2 x r, ...]: component-major, copies contiguous.
    repeated = (actions * scale).unsqueeze(-1).expand(*leading, action_dim, r)
    out[..., : action_dim * r] = repeated.reshape(*leading, action_dim * r)
    return out


def decode(
    tokens: torch.Tensor,
    *,
    action_dim: int,
    token_width: int = DEFAULT_TOKEN_WIDTH,
    scale: float = DEFAULT_SCALE,
    reduce_dtype: torch.dtype | None = torch.float32,
) -> torch.Tensor:
    """Decode ``[..., D]`` patch tokens back to ``[..., A]`` normalized actions.

    ``reduce_dtype`` casts the averaged copies up before the reduction.  The
    default (float32) costs nothing measurable and matters because the group mean
    of bf16 copies is not exactly the original value, while a float32 reduction
    is.  Pass ``None`` to reduce in the input dtype.
    """
    action_dim = int(action_dim)
    token_width = int(token_width)
    r = replication_factor(action_dim, token_width)
    scale = float(scale)
    if scale == 0.0:
        raise ValueError("`scale` must be non-zero, otherwise the codec is not invertible")
    if int(tokens.shape[-1]) != token_width:
        raise ValueError(
            f"`tokens` last dim is {int(tokens.shape[-1])}, but `token_width`={token_width}"
        )
    leading = tuple(tokens.shape[:-1])
    kept = tokens[..., : action_dim * r]
    if reduce_dtype is not None:
        kept = kept.to(reduce_dtype)
    grouped = kept.reshape(*leading, action_dim, r)
    return grouped.mean(dim=-1) / scale


def build_action_ids(
    batch_size: int,
    horizon: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    group_value: float = ACTION_GROUP_AXIS0,
) -> torch.Tensor:
    """Positional coordinates for action tokens, ``[B, H, 4]``.

    The action group takes ``(20, 0, 0, h)``: the first axis separates it from the
    current (10) and future (0) frames, and the step index rides on the fourth
    axis, the same axis text tokens use for their sequence index.
    """
    if batch_size <= 0:
        raise ValueError(f"`batch_size` must be positive, got {batch_size}")
    if horizon <= 0:
        raise ValueError(f"`horizon` must be positive, got {horizon}")
    ids = torch.zeros(int(batch_size), int(horizon), 4, device=device, dtype=dtype)
    ids[..., 0] = float(group_value)
    ids[..., 3] = torch.arange(int(horizon), device=device, dtype=dtype)[None, :]
    return ids


__all__ = [
    "ACTION_GROUP_AXIS0",
    "DEFAULT_SCALE",
    "DEFAULT_TOKEN_WIDTH",
    "build_action_ids",
    "codec_layout",
    "decode",
    "encode",
    "replication_factor",
]
