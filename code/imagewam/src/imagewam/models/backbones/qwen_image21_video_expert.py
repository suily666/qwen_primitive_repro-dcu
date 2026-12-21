"""Qwen-Image-2.1 backbone adapter for ImageWAM.

One class carries the whole backbone: the trunk (an `ImageWAMQwenImage21Transformer`),
the 64-channel image VAE, and the Qwen3-VL text/vision encoder.  It exists because
Qwen-Image-2.1 is a *unified generation + editing* model whose conditioning path is
not the generic text-to-image one, and three of its conventions have to be
reproduced exactly or the pretrained weights are read in the wrong regime:

* **The VAE reads RGBA at `[-1, 1]`, one frame at a time.**  Its first convolution is
  `Conv2d(4, ...)`, so a 3-channel frame raises; and `QwenImage21CausalConv3d` is the
  image specialization that refuses any temporal extent, so `encode` must be called
  with `T == 1` per frame.  The 64-entry `latents_mean` / `latents_std` are *not*
  applied inside the VAE -- normalizing with them is the caller's job, which is what
  the upstream pipeline does around `encode`/`decode`.
* **The condition frame goes through the vision tower too.**  Its pixels are handed
  to the `Qwen3VLProcessor`, the language model runs over `[image slots + prompt]`,
  and the resulting hidden states are what the trunk reads as text.  The trunk then
  *overwrites* the `<|image_pad|>` slots with VAE latents, so the vision tower's
  contribution is indirect -- it reaches the text tokens through attention -- but it
  is part of the trained recipe and skipping it changes the text conditioning.
* **Text hidden states must be the pre-final-RMSNorm ones.**  A forward hook on the
  language model's `norm` replaces its output with its input, exactly as
  `QwenImage21Pipeline` does, because from transformers 5.0 `hidden_states[-1]` is
  tied to the normalized `last_hidden_state`.

The joint sequence this adapter builds is the upstream one plus an action block:

    [ text ... | condition slots (<|image_pad|>) ... | action (16) | future frame (288) ]

`text`/`condition` are modulated from `t=0` by the trunk, and the appended
`action`+`future frame` run is the single mutually-visible block modulated from the
sampled sigma (see `qwen_image21_transformer.py`).
"""

from __future__ import annotations

import json
import logging
import math
import os
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

#: `QwenImage21Transformer2DModel._IMG_TOKENS_PER_SLOT`: one vision-language image
#: slot stands for a 2x2 group of latent tokens.
IMG_TOKENS_PER_SLOT = 4
#: Spatial compression of the 2.1 VAE.
VAE_SPATIAL_FACTOR = 16
#: The system turn both the pipeline's template and its `_drop_idx` are built from.
SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
#: Prompt template around the `<|image_pad|>` slots, verbatim from `QwenImage21Pipeline`.
PROMPT_TEMPLATE = (
    "<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n"
    "<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def action_grid(action_tokens: int) -> tuple[int, int]:
    """Factor an action chunk into a `(height, width)` grid the RoPE can lay out.

    The trunk's `QwenImage21Rope` builds `range(-(h - h // 2), h // 2)`, which is empty
    for `h == 1`, so both sides have to be at least 2.  The chunk length is also
    required to be a multiple of `IMG_TOKENS_PER_SLOT`, because the appended run is
    addressed in slots of four tokens.
    """
    action_tokens = int(action_tokens)
    if action_tokens <= 0:
        raise ValueError(f"`action_tokens` must be positive, got {action_tokens}")
    if action_tokens % IMG_TOKENS_PER_SLOT != 0:
        raise ValueError(
            f"Qwen-Image-2.1 appends image token blocks in slots of {IMG_TOKENS_PER_SLOT}, "
            f"so the action chunk must be a multiple of {IMG_TOKENS_PER_SLOT}; got {action_tokens}."
        )
    for height in range(int(math.isqrt(action_tokens)), 1, -1):
        if action_tokens % height == 0:
            width = action_tokens // height
            if width >= 2:
                return height, width
    raise ValueError(
        f"Action chunk of {action_tokens} tokens has no `(h, w)` grid with both sides >= 2; "
        "pick a chunk length of at least 4 tokens."
    )


def _alpha_channel(image: torch.Tensor) -> torch.Tensor:
    """Append the opaque alpha the 2.1 VAE expects, keeping the `[-1, 1]` range."""
    if image.shape[1] == 4:
        return image
    if image.shape[1] != 3:
        raise ValueError(f"`image` must have 3 or 4 channels, got {int(image.shape[1])}")
    alpha = image.new_ones(image.shape[0], 1, image.shape[2], image.shape[3])
    return torch.cat([image, alpha], dim=1)


def _to_pil_batch(image: torch.Tensor) -> list:
    """`[B, 3, H, W]` in `[-1, 1]` -> the RGB PIL images the vision-language encoder reads."""
    from PIL import Image as PILImage

    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError(f"`image` must be [B,3,H,W] or [3,H,W], got {tuple(image.shape)}")
    array = ((image.detach().float().cpu() * 0.5 + 0.5).clamp(0, 1) * 255.0).round().to(torch.uint8)
    return [PILImage.fromarray(array[i].permute(1, 2, 0).numpy(), mode="RGB") for i in range(array.shape[0])]


def _load_with_dtype(loader, path: str, torch_dtype: torch.dtype, **kwargs):
    """Call a HF/diffusers loader across the `torch_dtype` -> `dtype` rename."""
    try:
        return loader(path, dtype=torch_dtype, **kwargs)
    except TypeError:
        return loader(path, torch_dtype=torch_dtype, **kwargs)


class QwenImage21VideoExpert(nn.Module):
    """Trunk + VAE + vision-language encoder, and the joint sequence they share."""

    block_protocol = "qwen_image21"

    def __init__(
        self,
        *,
        transformer: nn.Module,
        vae: nn.Module,
        vlm: Optional[nn.Module] = None,
        processor: Any = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        action_token_width: int = 64,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        # `object.__setattr__`: the trunk is registered exactly once, as `ImageWAM.mot` /
        # `ImageWAM.dit` (optimizer, freeze logic and checkpointing all read it there).
        # Registering it here as well would put every trunk tensor into `state_dict()`
        # twice.  Same trick as `Flux2FusedActionAdapter.bind_trunk`.
        object.__setattr__(self, "transformer", transformer)
        self.vae = vae
        if vlm is not None:
            self.vlm = vlm
        if processor is not None:
            self.processor = processor

        self.torch_dtype = torch_dtype
        self.action_token_width = int(action_token_width)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
        #: Populated by `from_pretrained`; plain attributes, so they stay out of
        #: `state_dict()` and are moved where they are used.
        self.latents_mean = torch.zeros(0)
        self.latents_std = torch.ones(0)

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        load_text_encoder: bool = True,
        use_gradient_checkpointing: bool = False,
    ):
        """Assemble the trunk, VAE and (optionally) the Qwen3-VL encoder from a model dir.

        The trunk is built from the checkpoint's config and filled straight from the
        safetensors shards with `assign=True` / `strict=True`, the same loading
        discipline the FLUX.2 stack uses: a key or shape drift fails loudly instead of
        silently dropping weights into a `strict=False` load.
        """
        from accelerate import init_empty_weights
        from diffusers import AutoencoderKLQwenImage21, QwenImage21Transformer2DModel
        from safetensors.torch import load_file as load_safetensors

        from .qwen_image21_transformer import ImageWAMQwenImage21Transformer

        root = model_path.rstrip("/")
        transformer_dir = f"{root}/transformer"
        config = dict(QwenImage21Transformer2DModel.load_config(transformer_dir))
        config.pop("_class_name", None)
        config.pop("_diffusers_version", None)
        with init_empty_weights():
            transformer = ImageWAMQwenImage21Transformer(**config)

        index_path = f"{transformer_dir}/diffusion_pytorch_model.safetensors.index.json"
        if os.path.exists(index_path):
            with open(index_path) as handle:
                index = json.load(handle)
            shard_names = sorted(set(index["weight_map"].values()))
        else:
            shard_names = ["diffusion_pytorch_model.safetensors"]

        # The trunk is sharded (2 x ~7 GB): load one shard at a time with `assign` and
        # check the key sets once at the end.  A per-shard `strict=True` cannot work --
        # the first shard is missing every key that lives in the second -- and a plain
        # `strict=False` would silently leave a meta-initialized parameter in place,
        # which is the failure mode this check exists to prevent.
        expected_keys: set[str] = set()
        for shard in shard_names:
            state = load_safetensors(f"{transformer_dir}/{shard}", device="cpu")
            expected_keys |= set(state)
            transformer.load_state_dict(state, strict=False, assign=True)
            del state
        model_keys = set(transformer.state_dict())
        if expected_keys - model_keys:
            raise RuntimeError(
                f"Qwen-Image-2.1 checkpoint keys not present on the model "
                f"({len(expected_keys - model_keys)}): {sorted(expected_keys - model_keys)[:10]}"
            )
        if model_keys - expected_keys:
            raise RuntimeError(
                f"Trunk parameters the checkpoint does not provide, which would stay at their "
                f"meta initialization ({len(model_keys - expected_keys)}): "
                f"{sorted(model_keys - expected_keys)[:10]}"
            )

        vae = _load_with_dtype(AutoencoderKLQwenImage21.from_pretrained, f"{root}/vae", torch_dtype)
        vae.requires_grad_(False)
        vae.eval()

        vlm = None
        processor = None
        if load_text_encoder:
            from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

            processor = Qwen3VLProcessor.from_pretrained(f"{root}/processor")
            vlm = _load_with_dtype(
                Qwen3VLForConditionalGeneration.from_pretrained,
                f"{root}/text_encoder",
                torch_dtype,
            )
            vlm.requires_grad_(False)
            vlm.eval()

        transformer.to(device=device, dtype=torch_dtype)
        expert = cls(
            transformer=transformer,
            vae=vae,
            vlm=vlm,
            processor=processor,
            torch_dtype=torch_dtype,
            action_token_width=int(config["in_channels"]),
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
        expert.latents_mean = torch.tensor(vae.config.latents_mean, dtype=torch.float32)
        expert.latents_std = torch.tensor(vae.config.latents_std, dtype=torch.float32)
        expert.to(device=device)
        expert.eval()
        logger.info(
            "Qwen-Image-2.1 backbone loaded from %s: trunk %d layers x %d dim, VAE %d-channel "
            "latent at 1/%d resolution, text encoder %s.",
            root,
            int(transformer.config.num_layers),
            int(transformer.inner_dim),
            len(vae.config.latents_mean),
            VAE_SPATIAL_FACTOR,
            "loaded" if vlm is not None else "not loaded",
        )
        return expert

    # ------------------------------------------------------------------- shapes

    @staticmethod
    def latent_shape(height: int, width: int) -> tuple[int, int]:
        height, width = int(height), int(width)
        if height % VAE_SPATIAL_FACTOR or width % VAE_SPATIAL_FACTOR:
            raise ValueError(
                f"Qwen-Image-2.1 frames must be multiples of {VAE_SPATIAL_FACTOR} in both sides, got {height}x{width}."
            )
        return height // VAE_SPATIAL_FACTOR, width // VAE_SPATIAL_FACTOR

    def tokens_per_frame(self, height: int, width: int) -> int:
        latent_h, latent_w = self.latent_shape(height, width)
        return latent_h * latent_w

    def slots_per_frame(self, height: int, width: int) -> int:
        tokens = self.tokens_per_frame(height, width)
        if tokens % IMG_TOKENS_PER_SLOT:
            raise ValueError(
                f"A {height}x{width} frame gives {tokens} latent tokens, which is not a multiple of "
                f"{IMG_TOKENS_PER_SLOT}; the vision-language slots cannot address it."
            )
        return tokens // IMG_TOKENS_PER_SLOT

    # ---------------------------------------------------------------------- VAE

    @torch.no_grad()
    def encode_image_tokens(self, image: torch.Tensor) -> torch.Tensor:
        """`[B,3,H,W]` in `[-1,1]` -> `[B, H/16 * W/16, 64]` normalized latent tokens."""
        if image.ndim == 3:
            image = image.unsqueeze(0)
        if image.ndim != 4:
            raise ValueError(f"`image` must be [B,C,H,W] or [C,H,W], got {tuple(image.shape)}")
        latent_h, latent_w = self.latent_shape(image.shape[-2], image.shape[-1])
        # The VAE is a 5-D (B, C, T, H, W) image model whose temporal convolution is the
        # image specialization: it requires the axis to exist and refuses any T > 1, so
        # one frame is encoded per call with T == 1.
        pixels = _alpha_channel(image.to(device=self.vae.device, dtype=self.torch_dtype)).unsqueeze(2)
        latents = self.vae.encode(pixels).latent_dist.mode()
        if latents.ndim != 5:
            raise ValueError(f"Expected a 5-D VAE latent, got {tuple(latents.shape)}")
        if tuple(latents.shape[-2:]) != (latent_h, latent_w):
            raise ValueError(
                f"VAE produced a {tuple(latents.shape[-2:])} latent for a {image.shape[-2]}x{image.shape[-1]} frame."
            )
        latents = ((latents[:, :, 0] - self._mean()) / self._std()).to(dtype=self.torch_dtype)
        return latents.flatten(2).transpose(1, 2)

    @torch.no_grad()
    def decode_image_tokens(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """`[B,N,64]` normalized latent tokens -> `[B,3,H,W]` in `[-1,1]`."""
        latent_h, latent_w = self.latent_shape(height, width)
        batch = int(tokens.shape[0])
        latents = tokens.reshape(batch, latent_h, latent_w, tokens.shape[-1]).permute(0, 3, 1, 2)
        latents = (latents.to(device=self.vae.device, dtype=self.torch_dtype) * self._std() + self._mean()).unsqueeze(2)
        frames = self.vae.decode(latents).sample
        return frames[:, :3, 0].detach().float().clamp(-1, 1)

    def _mean(self) -> torch.Tensor:
        return self.latents_mean.view(1, -1, 1, 1).to(self.vae.device, self.torch_dtype)

    def _std(self) -> torch.Tensor:
        return self.latents_std.view(1, -1, 1, 1).to(self.vae.device, self.torch_dtype)

    # --------------------------------------------------------------------- text

    def text_dim(self) -> int:
        return int(self.vlm.config.text_config.hidden_size)

    def drop_index(self) -> int:
        cached = getattr(self, "_drop_idx", None)
        if cached is None:
            sys_message = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
            sys_tokens = self.processor.apply_chat_template(sys_message, tokenize=True, return_dict=False)
            cached = int(len(sys_tokens[0]))
            self._drop_idx = cached
        return cached

    @torch.no_grad()
    def encode_text(
        self,
        instructions: Sequence[str],
        condition_image: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Instruction (+ condition frame) -> text hidden states and the image-slot mask.

        Returns `(hidden [B,L,4096], attention_mask [B,L] bool or None, image_pad_mask [B,L] bool)`.
        `L` is the batch maximum; short prompts are right-padded with zeros, exactly as
        `QwenImage21Pipeline._get_qwen_prompt_embeds` does, and the mask comes back as
        `None` when nothing needed padding (which is what the pipeline passes on).
        """
        if self.vlm is None or self.processor is None:
            raise RuntimeError(
                "Qwen-Image-2.1 text encoding needs the vision-language encoder; build the model with "
                "`load_text_encoder=true`."
            )
        prompts = [PROMPT_TEMPLATE.format(" " if not str(text) else str(text)) for text in instructions]
        processor_kwargs: dict[str, Any] = {
            "text": prompts,
            "padding": True,
            "padding_side": "left",
            "return_tensors": "pt",
        }
        if condition_image is not None:
            images = _to_pil_batch(condition_image)
            if len(images) != len(prompts):
                raise ValueError(
                    f"Got {len(images)} condition frames for {len(prompts)} instructions; they must pair up one to one."
                )
            processor_kwargs["images"] = images

        device = self.vlm.device
        model_inputs = self.processor(**processor_kwargs).to(device)
        forward_kwargs: dict[str, Any] = {
            "input_ids": model_inputs.input_ids,
            "attention_mask": model_inputs.attention_mask,
            "output_hidden_states": True,
        }
        if condition_image is not None and hasattr(model_inputs, "pixel_values"):
            forward_kwargs.update(pixel_values=model_inputs.pixel_values, image_grid_thw=model_inputs.image_grid_thw)
        if hasattr(model_inputs, "mm_token_type_ids"):
            forward_kwargs["mm_token_type_ids"] = model_inputs.mm_token_type_ids

        # Pre-final-RMSNorm hidden states: the hook replaces the final norm's output with
        # its input, which is what the transformer was trained on (and what keeps
        # `hidden_states[-1]` from coming back normalized on transformers >= 5).
        text_model = getattr(self.vlm.model, "language_model", self.vlm.model)
        handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
        try:
            outputs = self.vlm(**forward_kwargs)
        finally:
            handle.remove()

        hidden_states = outputs.hidden_states[-1]
        mask = model_inputs.attention_mask.bool()
        lengths = mask.sum(dim=1).tolist()
        split_hidden = list(torch.split(hidden_states[mask], lengths, dim=0))
        image_token_id = self.processor.tokenizer.encode("<|image_pad|>")[0]
        # `.bool()` is load-bearing: the processor hands back an int64 mask, and an int
        # tensor used as a subscript is advanced indexing (gather by value), not a
        # selection -- with an all-ones mask every row would collapse to `ids[1]` and
        # the slot count would come out as 0 with no error anywhere.
        split_img_mask = [
            (ids[one_mask.bool()] == image_token_id)
            for ids, one_mask in zip(model_inputs.input_ids, model_inputs.attention_mask)
        ]
        drop = self.drop_index()
        split_hidden = [entry[drop:] for entry in split_hidden]
        split_img_mask = [entry[drop:] for entry in split_img_mask]

        valid_lengths = [int(entry.size(0)) for entry in split_hidden]
        max_len = max(valid_lengths)
        hidden = torch.stack(
            [torch.cat([entry, entry.new_zeros(max_len - entry.size(0), entry.size(1))]) for entry in split_hidden]
        )
        image_pad_mask = torch.stack(
            [
                torch.cat([entry, entry.new_zeros(max_len - entry.size(0), dtype=torch.bool)])
                for entry in split_img_mask
            ]
        )
        if all(length == max_len for length in valid_lengths):
            attention_mask = None
        else:
            attention_mask = torch.stack(
                [
                    torch.cat(
                        [
                            entry.new_ones(length),
                            entry.new_zeros(max_len - length, dtype=torch.bool),
                        ]
                    )
                    for entry, length in zip(split_img_mask, valid_lengths)
                ]
            )
        return hidden, attention_mask, image_pad_mask

    # ------------------------------------------------------------------- layout

    def build_joint_sequence(
        self,
        *,
        condition_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        text_image_pad_mask: torch.Tensor,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[list[tuple[int, int, int]]]]:
        """Pack `[condition | action | target]` and the layout metadata the trunk needs.

        `condition_tokens` are scattered into the vision-language `<|image_pad|>` slots,
        while the action chunk and the future frame form the appended run -- both in the
        order `img_shapes` declares, because the scatter and the block bookkeeping are
        order-based.
        """
        latent_h, latent_w = self.latent_shape(height, width)
        frame_tokens = latent_h * latent_w
        if int(target_tokens.shape[1]) != frame_tokens or int(condition_tokens.shape[1]) != frame_tokens:
            raise ValueError(
                f"A {height}x{width} frame needs {frame_tokens} latent tokens; got "
                f"{int(condition_tokens.shape[1])} condition and {int(target_tokens.shape[1])} target tokens."
            )
        slots = self.slots_per_frame(height, width)
        declared_slots = int(text_image_pad_mask[0].sum().item())
        if declared_slots != slots:
            raise ValueError(
                f"The vision-language sequence carries {declared_slots} image slots but a {height}x{width} frame "
                f"needs {slots}; the condition image and the target must share a latent grid."
            )
        action_count = int(action_tokens.shape[1])
        action_h, action_w = action_grid(action_count)

        # The VAE output sets the trunk's dtype; the action chunk arrives from the codec
        # and can legitimately be fp32 (the codec is dtype-agnostic), which outside an
        # autocast region would otherwise fail inside `img_in` with a dtype error that
        # says nothing about where the mismatch came from.
        dtype = target_tokens.dtype
        hidden_states = torch.cat(
            [
                condition_tokens.to(dtype=dtype),
                action_tokens.to(dtype=dtype),
                target_tokens,
            ],
            dim=1,
        )
        img_mask = torch.cat(
            [
                text_image_pad_mask,
                text_image_pad_mask.new_ones(
                    text_image_pad_mask.shape[0], action_count // IMG_TOKENS_PER_SLOT + slots
                ),
            ],
            dim=1,
        )
        img_shapes = [
            [(1, latent_h, latent_w), (1, action_h, action_w), (1, latent_h, latent_w)]
        ] * int(hidden_states.shape[0])
        return hidden_states, img_mask, img_shapes

    def forward_joint(
        self,
        *,
        condition_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        timestep: torch.Tensor,
        text_hidden_states: torch.Tensor,
        text_attention_mask: Optional[torch.Tensor],
        text_image_pad_mask: torch.Tensor,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One trunk pass; returns `(pred_action, pred_target)` split at the block boundary."""
        hidden_states, img_mask, img_shapes = self.build_joint_sequence(
            condition_tokens=condition_tokens,
            action_tokens=action_tokens,
            target_tokens=target_tokens,
            text_image_pad_mask=text_image_pad_mask,
            height=height,
            width=width,
        )
        prediction = self.transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=text_hidden_states,
            timestep=timestep,
            img_shapes=img_shapes,
            img_mask=img_mask,
            encoder_hidden_states_mask=text_attention_mask,
            return_dict=False,
        )[0]
        action_count = int(action_tokens.shape[1])
        target_count = int(target_tokens.shape[1])
        tail = prediction[:, -action_count - target_count :]
        return tail[:, :action_count], tail[:, action_count:]


__all__ = [
    "IMG_TOKENS_PER_SLOT",
    "PROMPT_TEMPLATE",
    "QwenImage21VideoExpert",
    "SYSTEM_PROMPT",
    "VAE_SPATIAL_FACTOR",
    "action_grid",
]
