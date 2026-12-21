"""Qwen-Image-2.1 trunk specialization for ImageWAM's Action-as-Patch layout.

The upstream `QwenImage21Transformer2DModel` (diffusers 0.41.x, the only releases
that ship it) consumes one joint sequence:

    [ text + condition-image slots ... ]  +  appended slots of the LAST `img_shapes` block

where every `True` entry of `img_mask` stands for a 2x2 group of latent tokens
(so it expands four-fold), the condition image's latents are scattered into the
vision-language encoder's `<|image_pad|>` slots, and the target image's latents
are scattered into the appended run.  Attention is block-causal
(`q_idx >= kv_idx or same_image_block`), text is strictly causal, and with
`causal_condition=True` text/condition tokens are modulated from a `t=0` row
while `target_token_mask` (the last block) is modulated from the sampled sigma.

ImageWAM needs the future frame **and** the action chunk as one noisy group.  Two
upstream behaviours block that, and this subclass overrides exactly those two:

1. **The appended run is sized by the last block alone**
   (`prod(img_shapes[0][-1]) // 4`), so a sequence of `[condition, action, target]`
   cannot be expressed: the run has to hold the action block too.  `forward` is
   therefore copied verbatim from upstream with that one expression replaced by
   an explicit "total image tokens minus the tokens the VLM slots already
   account for" computation.  Nothing else in the body changes; diffing it
   against `diffusers/models/transformers/transformer_qwenimage21.py` shows the
   single hunk.
2. **Only the last block reads the sampled sigma**, so an action block placed
   before the target would be modulated at `t=0` while carrying noise.
   `build_token_metadata` extends `target_token_mask` over *every* appended
   block (all but the first), which keeps the action tokens on the sampled sigma
   and — because `prefix_len` is the complement count — leaves `[action, target]`
   as the one mutually-visible tail block, i.e. PatchWAM's rule that the whole
   noisy group attends itself.

Layout this subclass expects (see `qwen_image21_video_expert.py`):

    img_shapes[0] = [(1, h_c, w_c), (1, h_a, w_a), (1, h_t, w_t)]
    hidden_states = cat([condition_latents, action_tokens, target_latents], dim=1)

The first block is the condition image whose slots already exist in the
vision-language sequence; the two appended blocks are the action chunk and the
future frame, in that order.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_qwenimage21 import (
    _IMG_TOKENS_PER_SLOT,
    QwenImage21FlexAttnProcessor,
    QwenImage21Transformer2DModel,
    _qwenimage21_prefix_segments,
    build_qwenimage21_block_causal_mask,
)

__all__ = [
    "ImageWAMQwenImage21Transformer",
    "QwenImage21FlowMatchSchedule",
    "calculate_shift",
    "time_shift",
    "stretch_shift_to_terminal",
]


class ImageWAMQwenImage21Transformer(QwenImage21Transformer2DModel):
    """Qwen-Image-2.1 trunk with the two Action-as-Patch deviations above."""

    @staticmethod
    def build_token_metadata(
        image_pad_mask: torch.Tensor, img_shapes: list[tuple[int, int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_ids, target_token_mask = QwenImage21Transformer2DModel.build_token_metadata(
            image_pad_mask, img_shapes
        )
        block_lengths = [math.prod(shape) for shape in img_shapes]
        appended = int(sum(block_lengths[1:]))
        if appended > 0:
            positions = image_pad_mask.nonzero(as_tuple=True)[0]
            target_token_mask[positions[-appended:]] = True
        return image_ids, target_token_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_shapes: list[list[tuple[int, int, int]]],
        img_mask: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        kv_cache: Any | None = None,
        kv_cache_mode: str | None = None,
        return_dict: bool = True,
    ) -> torch.Tensor | Transformer2DModelOutput:
        """Upstream body verbatim except for the appended-run length.

        `target_tokens // 4` (upstream) sizes the appended run from the last block
        alone.  Here it is `(every image token - the tokens the VLM slots carry) // 4`,
        which is the same number when there is a single appended block and the
        necessary one when the action chunk is appended as well.
        """
        batch_size = hidden_states.shape[0]
        if kv_cache is not None and not self.config.causal_condition:
            raise ValueError(
                "kv_cache requires `causal_condition=True`. The cache is only valid because text and condition-image "
                "tokens modulate from t=0, which makes their activations independent of the denoising step."
            )
        if kv_cache is not None and kv_cache_mode not in ("extract", "cached"):
            raise ValueError(
                f"kv_cache_mode must be 'extract' or 'cached' when kv_cache is provided, got {kv_cache_mode!r}."
            )
        if kv_cache is None and kv_cache_mode is not None:
            raise ValueError(f"kv_cache_mode is {kv_cache_mode!r} but no kv_cache was passed to hold the prefix.")

        hidden_states = self.img_in(hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        repeats = torch.where(img_mask, _IMG_TOKENS_PER_SLOT, 1)[0]
        image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)

        # --- the one deviation from upstream -------------------------------------
        # Tokens the vision-language sequence already provides image slots for.
        vlm_image_tokens = int(img_mask[0][: encoder_hidden_states.shape[1]].sum()) * _IMG_TOKENS_PER_SLOT
        total_image_tokens = sum(math.prod(shape) for shape in img_shapes[0])
        appended_tokens = total_image_tokens - vlm_image_tokens
        if appended_tokens < 0 or appended_tokens % _IMG_TOKENS_PER_SLOT != 0:
            raise ValueError(
                "Qwen-Image-2.1 joint layout: the appended run must be a non-negative multiple of "
                f"{_IMG_TOKENS_PER_SLOT}; got {total_image_tokens} image tokens against {vlm_image_tokens} "
                "carried by the vision-language image slots."
            )
        # ------------------------------------------------------------------------

        joint_hidden_states = torch.cat(
            [
                encoder_hidden_states,
                encoder_hidden_states.new_zeros(
                    batch_size, appended_tokens // _IMG_TOKENS_PER_SLOT, encoder_hidden_states.shape[2]
                ),
            ],
            dim=1,
        )
        joint_hidden_states = joint_hidden_states.repeat_interleave(repeats, dim=1)
        joint_hidden_states[:, image_pad_mask] = hidden_states

        rotary_emb = self.pos_embed(img_shapes[0], image_pad_mask, device=hidden_states.device)
        image_ids, target_token_mask = self.build_token_metadata(image_pad_mask, img_shapes[0])

        timestep = timestep.to(hidden_states.dtype)
        if self.config.causal_condition:
            timestep = torch.cat([timestep, timestep.new_zeros(1)], dim=0)
            modulation_mask = target_token_mask
        else:
            modulation_mask = None
        temb = self.time_text_embed(timestep, hidden_states)
        modulation = self.modulation(temb)

        joint_key_valid = None
        if encoder_hidden_states_mask is not None:
            joint_key_valid = torch.ones(
                batch_size, image_pad_mask.shape[0], dtype=torch.bool, device=hidden_states.device
            )
            text_positions = (~image_pad_mask).nonzero(as_tuple=True)[0]
            vlm_text_positions = ~img_mask[0][: encoder_hidden_states_mask.shape[1]]
            joint_key_valid[:, text_positions] = encoder_hidden_states_mask.bool()[:, vlm_text_positions]

        prefix_len = int((~target_token_mask).sum())

        if kv_cache_mode == "cached":
            joint_hidden_states = joint_hidden_states[:, prefix_len:]
            rotary_emb = rotary_emb[prefix_len:]
            modulation_mask = modulation_mask[prefix_len:]
            attention_mask = None if joint_key_valid is None else joint_key_valid[:, None, None, :]
            cache_write_slice = None
            block_segments, block_key_valid = None, None
        else:
            processors = [block.attn.processor for block in self.transformer_blocks]
            needs_block_mask = any(isinstance(processor, QwenImage21FlexAttnProcessor) for processor in processors)
            attention_mask = (
                build_qwenimage21_block_causal_mask(image_ids, joint_key_valid, batch_size, hidden_states.device)
                if needs_block_mask
                else None
            )
            block_segments = (
                None
                if all(isinstance(processor, QwenImage21FlexAttnProcessor) for processor in processors)
                else _qwenimage21_prefix_segments(image_ids, prefix_len)
            )
            cache_write_slice = slice(0, prefix_len) if kv_cache_mode == "extract" else None
            block_key_valid = joint_key_valid

        for index_block, block in enumerate(self.transformer_blocks):
            layer_cache = kv_cache.get_layer(index_block) if kv_cache is not None else None
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                joint_hidden_states = self._gradient_checkpointing_func(
                    block,
                    joint_hidden_states,
                    modulation,
                    rotary_emb,
                    attention_mask,
                    modulation_mask,
                    layer_cache,
                    kv_cache_mode,
                    cache_write_slice,
                    block_segments,
                    block_key_valid,
                )
            else:
                joint_hidden_states = block(
                    hidden_states=joint_hidden_states,
                    modulation=modulation,
                    rotary_emb=rotary_emb,
                    attention_mask=attention_mask,
                    target_token_mask=modulation_mask,
                    layer_cache=layer_cache,
                    kv_cache_mode=kv_cache_mode,
                    cache_write_slice=cache_write_slice,
                    segments=block_segments,
                    key_valid=block_key_valid,
                )

        joint_hidden_states = self.norm_out(joint_hidden_states, temb, modulation_mask)
        output = self.proj_out(joint_hidden_states)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)


def calculate_shift(
    image_seq_len: int,
    base_seq_len: int,
    max_seq_len: int,
    base_shift: float,
    max_shift: float,
) -> float:
    """diffusers' linear `mu` interpolation, used by the shipped 2.1 scheduler config."""
    m = (float(max_shift) - float(base_shift)) / (int(max_seq_len) - int(base_seq_len))
    b = float(base_shift) - m * int(base_seq_len)
    return float(image_seq_len) * m + b


def time_shift(mu: float, sigma: torch.Tensor) -> torch.Tensor:
    """Exponential shift, `exp(mu) / (exp(mu) + (1/sigma - 1))` (the 2.1 default)."""
    return math.exp(float(mu)) / (math.exp(float(mu)) + (1.0 / sigma - 1.0))


def stretch_shift_to_terminal(sigmas: torch.Tensor, shift_terminal: float) -> torch.Tensor:
    """Rescale a descending sigma grid so its last entry lands on `shift_terminal`."""
    one_minus_z = 1.0 - sigmas
    scale_factor = one_minus_z[-1] / (1.0 - float(shift_terminal))
    return 1.0 - (one_minus_z / scale_factor)


class QwenImage21FlowMatchSchedule:
    """Qwen-Image-2.1's own flow-matching schedule, with PatchWAM's loss weighting.

    The user's choice for this stack is the model's native schedule rather than the
    backbone-agnostic `WanContinuousFlowMatchScheduler`: sigmas are sampled by the
    exponential time shift whose `mu` depends on the sequence length
    (`base_image_seq_len=256`, `max_image_seq_len=8192`, `base_shift=0.5`,
    `max_shift=0.9` as shipped in the checkpoint's `scheduler_config.json`), and
    inference uses the same shift plus `stretch_shift_to_terminal(0.02)` and a
    trailing zero, exactly as `QwenImage21Pipeline` does.

    `mu` is a function of the token count, not an attribute of the schedule, so
    `set_seq_len` is called once per forward (the sequence length is fixed within a
    run) and `.shift` reports the active value for the shared code paths that log or
    compare it.

    The loss weight stays PatchWAM's Eq. 13 `w(sigma) = (exp(-2(sigma-1/2)^2) -
    y_min) / Z`, with `y_min` the grid minimum and `Z` the grid mean after that
    subtraction -- the same construction as `WanContinuousFlowMatchScheduler`,
    evaluated on the uniform `sigma` grid the paper derives it from (the paper's
    `1/Z`), so the two stacks weight their losses identically.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        base_image_seq_len: int = 256,
        max_image_seq_len: int = 8192,
        base_shift: float = 0.5,
        max_shift: float = 0.9,
        shift_terminal: float = 0.02,
        eps: float = 1e-10,
    ):
        if num_train_timesteps <= 0:
            raise ValueError(f"`num_train_timesteps` must be positive, got {num_train_timesteps}")
        self.num_train_timesteps = int(num_train_timesteps)
        self.base_image_seq_len = int(base_image_seq_len)
        self.max_image_seq_len = int(max_image_seq_len)
        self.base_shift = float(base_shift)
        self.max_shift = float(max_shift)
        self.shift_terminal = float(shift_terminal)
        self.eps = float(eps)
        self._y_min, self._weight_norm_const = self._precompute_training_weight_stats()
        #: Active `mu`; refreshed by `set_seq_len`.
        self.shift = float(base_shift)

    def mu_for(self, seq_len: int) -> float:
        return calculate_shift(
            int(seq_len),
            self.base_image_seq_len,
            self.max_image_seq_len,
            self.base_shift,
            self.max_shift,
        )

    def set_seq_len(self, seq_len: int) -> float:
        self.shift = self.mu_for(seq_len)
        return self.shift

    def _precompute_training_weight_stats(self) -> tuple[float, float]:
        steps = self.num_train_timesteps
        sigma_grid = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64)[:-1]
        y_grid = torch.exp(-2.0 * (sigma_grid - 0.5) ** 2)
        y_min = float(y_grid.min().item())
        norm_const = float((y_grid - y_min).mean().item())
        if norm_const <= 0:
            raise ValueError(
                "PatchWAM's loss weight needs a positive normalizer; the sigma grid produced "
                f"{norm_const}."
            )
        return y_min, norm_const

    def sample_training_t(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if batch_size <= 0:
            raise ValueError(f"`batch_size` must be positive, got {batch_size}")
        u = torch.rand((batch_size,), device=device, dtype=torch.float32).clamp_min(self.eps)
        sigma = time_shift(self.shift, u)
        return (sigma * float(self.num_train_timesteps)).to(dtype=dtype)

    def training_weight(self, timestep: torch.Tensor) -> torch.Tensor:
        sigma = timestep.to(dtype=torch.float32) / float(self.num_train_timesteps)
        weight = (torch.exp(-2.0 * (sigma - 0.5) ** 2) - self._y_min) / (self._weight_norm_const + self.eps)
        if weight.numel() == 1:
            return weight.reshape(())
        return weight

    def add_noise(self, original_samples: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        sigma = (timestep / float(self.num_train_timesteps)).to(
            original_samples.device, dtype=original_samples.dtype
        )
        if sigma.ndim == 0:
            return (1 - sigma) * original_samples + sigma * noise
        sigma = sigma.view(-1, *([1] * (original_samples.ndim - 1)))
        return (1 - sigma) * original_samples + sigma * noise

    @staticmethod
    def training_target(sample: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        del timestep
        return noise - sample

    def build_inference_schedule(
        self,
        num_inference_steps: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`QwenImage21Pipeline`'s grid: shifted, stretched to the terminal sigma, zero-tailed."""
        if num_inference_steps <= 0:
            raise ValueError(f"`num_inference_steps` must be positive, got {num_inference_steps}")
        sigmas = torch.linspace(1.0, 1.0 / float(num_inference_steps), int(num_inference_steps), device=device)
        sigmas = time_shift(self.shift, sigmas)
        sigmas = stretch_shift_to_terminal(sigmas, self.shift_terminal)
        sigmas = torch.cat([sigmas, sigmas.new_zeros(1)])
        timesteps = sigmas[:-1] * float(self.num_train_timesteps)
        deltas = sigmas[1:] - sigmas[:-1]
        return timesteps.to(dtype=dtype), deltas.to(dtype=dtype)

    @staticmethod
    def step(model_output: torch.Tensor, delta: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        delta = delta.to(sample.device, dtype=sample.dtype)
        if delta.ndim == 0:
            return sample + model_output * delta
        delta = delta.view(-1, *([1] * (sample.ndim - 1)))
        return sample + model_output * delta
