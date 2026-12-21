"""FLUX 3 Image Klein backbone adapter for ImageWAM (stack ``flux3``).

FLUX 3 Image Klein (black-forest-labs, 5.6B image DiT) is a THREE-MODE model:

    image       the tokens being denoised (sampled time t)
    image_cond  clean reference images (time 0), told apart on the 4th RoPE axis
    text        Qwen3-VL-4B hidden states of 8 layers concatenated (20480 wide), time 0

The first 5 blocks are per-mode (each mode attends only to itself, with its own
weights); the remaining 28 are shared single-stream blocks over [image, image_cond,
text], modulated per token by its own mode's time vector.  The reference code is
``third_party/flux-3-image-klein/src/flux3`` (``dit.py`` / ``autoencoder.py`` /
``text_encoder.py``); everything here is checked against it by
``scripts/flux3/test_flux3_port.py``.

How the C2R ImageWAM layout maps onto the modes (same protocol as the FLUX.2 patch
stack, ``ImageWAM._training_loss_flux2_patch``):

    image       [ future frame (h*w tokens, ids (0, row/2, col/2, 0)) |
                  action chunk (H tokens, ids (20, 0, 0, step)) ]      <- noisy, time t
    image_cond  [ current frame (ids (0, row/2, col/2, -1)) ]          <- the reference
    text        [ instruction, padded to a multiple of 80 | proprio ]  <- ids (0, 0, 0, pos)

The action chunk goes through the trunk's own ``emb_in.image`` / ``final_layer.image``
as ordinary 128-wide tokens (the parameter-free action-as-patch codec) -- no action
pathway parameters.  In the shared blocks the noisy block [future ; action] attends
everything, while the prefix (image_cond + text) attends only the prefix: the
PatchWAM convention the FLUX.2 patch stack uses (``_build_mot_attention_mask_flux2``
with ``action_len=0``).  The per-mode blocks keep the model's own rule (a mode sees
only itself), so the future frame and the actions are mutually visible there too.

Two reference conventions that are easy to get silently wrong and are reproduced here:

* the text is padded with REAL pad tokens to a multiple of 80 and those pad tokens are
  part of the text stream (unmasked in the DiT); the Qwen3-VL position ids are
  ``cumsum(mask) - 1`` with pads parked at 1, passed as 4 identical rows;
* image ids are scaled by ``IMAGE_ROPE_SCALE = 0.5`` on the row/col axes.

A distilled (flow-map) checkpoint carries ``ref_time_in``; it is then trained and
sampled with the reference time equal to the current time (``timesteps_ref = t``),
i.e. as an instantaneous-velocity model.  The base checkpoint has no such input.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

#: 8x VAE + 2x2 patchify.
VAE_SPATIAL_FACTOR = 16
LATENT_CHANNELS = 128
IMAGE_ROPE_SCALE = 0.5
TEXT_OUTPUT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
TEXT_MAX_LENGTH = 4096
TEXT_PAD_MULTIPLE = 80
#: 4th RoPE axis of the (single) reference image: the reference code uses -(1 + index).
COND_AXIS3 = -1.0


def flux3_src_dir() -> str:
    default = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "third_party",
        "flux-3-image-klein", "src")
    return os.path.abspath(os.environ.get("FLUX3_SRC", default))


def import_flux3():
    """-> (flux3.dit, flux3.autoencoder) from the reference checkout.

    Only these two modules are imported: ``flux3.checkpoint`` pulls in the FP8 /
    NVFP4 kernels (triton, vllm), which this stack does not use.
    """
    src = flux3_src_dir()
    if not os.path.isdir(os.path.join(src, "flux3")):
        raise ImportError(
            f"FLUX 3 reference code not found under {src}; clone "
            "https://github.com/black-forest-labs/flux-3-image-klein into third_party/ "
            "or set FLUX3_SRC.")
    if src not in sys.path:
        sys.path.insert(0, src)
    from flux3 import autoencoder as f3_ae
    from flux3 import dit as f3_dit
    return f3_dit, f3_ae


# --------------------------------------------------------------------------- trunk

def _block_forward(block, x, freqs, attn_mask, mod):
    """`flux3.dit.Block.forward` for a [B, L, D] batch with an optional attention mask.

    Same arithmetic as the reference (which packs samples into one sequence and runs
    SDPA per sample with no mask); `mod` entries are [B, 1, D] or [B, L, D].
    """
    f3_dit, _ = import_flux3()
    shift, scale, gate = mod
    x_mod = f3_dit.layernorm_modulation(x, scale, shift)
    B, L, _ = x.shape
    H = block.heads

    def split(t):
        return t.reshape(B, L, H, -1).transpose(1, 2)            # B H L Dh

    q, k = block.norm(split(block.q_proj(x_mod)), split(block.k_proj(x_mod)), freqs)
    v = split(block.v_proj(x_mod))
    attn = F.scaled_dot_product_attention(q, k, v.to(q.dtype), attn_mask=attn_mask)
    attn = attn.transpose(1, 2).reshape(B, L, -1)
    gate_in, up = block.mlp_in(x_mod).chunk(2, dim=-1)
    return x + gate * (block.attn_out(attn) + block.mlp_out(F.silu(gate_in) * up))


def build_trunk_class():
    f3_dit, _ = import_flux3()

    class ImageWAMFlux3Transformer(f3_dit.DiT):
        """The reference `DiT` (identical parameter names, so the checkpoint loads
        strictly) plus a batched forward for training."""

        gradient_checkpointing = False

        def forward_batched(
            self,
            *,
            image: torch.Tensor,             # [B, Ni, 128] noisy tokens
            image_ids: torch.Tensor,         # [B, Ni, 4]
            cond: torch.Tensor,              # [B, Nc, 128] clean reference tokens
            cond_ids: torch.Tensor,          # [B, Nc, 4]
            text: torch.Tensor,              # [B, Lt, 20480]
            text_ids: torch.Tensor,          # [B, Lt, 4]
            text_mask: Optional[torch.Tensor],  # [B, Lt] bool, True = real token
            timesteps: torch.Tensor,         # [B] in [0, 1], 1 = noise
            timesteps_ref: Optional[torch.Tensor] = None,
            prefix_causal: bool = True,
            return_hidden: bool = False,
        ) -> torch.Tensor:
            if (timesteps_ref is not None) != self.flow_map:
                raise ValueError("timesteps_ref is required by, and only by, a flow-map DiT")
            B, Ni, Nc, Lt = image.shape[0], image.shape[1], cond.shape[1], text.shape[1]
            dev = image.device
            t = timesteps.reshape(B)
            zero = torch.zeros_like(t)
            # sinusoid in t's dtype (fp32), then cast to the weights: the reference relies on
            # autocast for this, training runs bf16 weights without it
            wdt = self.time_in.in_layer.weight.dtype
            vec_img = self.time_in(f3_dit.timestep_embedding(t).to(wdt))
            vec_zero = self.time_in(f3_dit.timestep_embedding(zero).to(wdt))
            vec = {"image": vec_img, "image_cond": vec_zero, "text": vec_zero}
            if timesteps_ref is not None:
                ref = self.ref_time_in(
                    f3_dit.timestep_embedding(timesteps_ref.reshape(B).to(t.dtype)).to(wdt))
                vec = {m: v + ref for m, v in vec.items()}
            key = {"image": "image", "image_cond": "image_cond", "text": "txt"}
            early = {m: tuple(p.unsqueeze(1) for p in self.early_stream_modulations[key[m]](vec[m]))
                     for m in vec}
            single = {m: self.single_stream_modulations[key[m]](vec[m]) for m in vec}

            x_img = self.emb_in["image"](image)
            x_cond = self.emb_in["image_cond"](cond)
            x_txt = self.txt_in(text)
            fr_img = f3_dit.rope_embed(image_ids)
            fr_cond = f3_dit.rope_embed(cond_ids)
            fr_txt = f3_dit.rope_embed(text_ids)
            txt_attn = None
            if text_mask is not None and not bool(text_mask.all()):
                txt_attn = text_mask[:, None, None, :].to(dev)       # key padding

            def run(fn, *args):
                if self.gradient_checkpointing and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    return checkpoint(fn, *args, use_reentrant=False)
                return fn(*args)

            for d in range(len(self.txt_mode_blocks)):
                x_img = run(_block_forward, self.content_mode_blocks["image"][d], x_img, fr_img,
                            None, early["image"])
                x_cond = run(_block_forward, self.content_mode_blocks["image_cond"][d], x_cond,
                             fr_cond, None, early["image_cond"])
                x_txt = run(_block_forward, self.txt_mode_blocks[d], x_txt, fr_txt, txt_attn,
                            early["text"])

            h = torch.cat([x_img, x_cond, x_txt], dim=1)
            freqs = f3_dit.rope_embed(torch.cat([image_ids, cond_ids, text_ids], dim=1))
            counts = (Ni, Nc, Lt)
            mods = tuple(
                torch.cat([single[m][i].unsqueeze(1).expand(-1, n, -1)
                           for m, n in zip(("image", "image_cond", "text"), counts)], dim=1)
                for i in range(3))
            L = Ni + Nc + Lt
            mask = None
            keys = torch.ones(B, L, dtype=torch.bool, device=dev)
            if text_mask is not None:
                keys[:, Ni + Nc:] = text_mask.to(dev)
            if prefix_causal or not bool(keys.all()):
                mask = keys[:, None, None, :].expand(B, 1, L, L).clone()
                if prefix_causal:
                    # the prefix (image_cond + text) does not read the noisy block
                    mask[:, :, Ni:, :Ni] = False
            for block in self.single_blocks:
                h = run(_block_forward, block, h, freqs, mask, mods)
            if return_hidden:          # tests: the full single-stream state
                return h
            # the reference conditions the last layer on vec["image"] (time [+ ref time])
            return self.final_layer["image"](h[:, :Ni], vec["image"].unsqueeze(1))

    return ImageWAMFlux3Transformer


def load_trunk(model_path: str, device: str, torch_dtype: torch.dtype):
    """Build the trunk from `<model_path>/model.safetensors`, strict on keys and shapes."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    path = os.path.join(model_path, "model.safetensors")
    with safe_open(path, "pt") as f:
        keys = set(f.keys())
    flow_map = "ref_time_in.in_layer.weight" in keys
    cls = build_trunk_class()
    with torch.device("meta"):
        trunk = cls(flow_map)
    state = load_file(path, device="cpu")
    expected = set(trunk.state_dict())
    missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
    if missing or unexpected:
        raise RuntimeError(f"{path}: missing {missing[:5]}, unexpected {unexpected[:5]}")
    trunk.load_state_dict({k: v.to(torch_dtype) for k, v in state.items()}, strict=True, assign=True)
    return trunk.to(device), flow_map


# --------------------------------------------------------------------------- expert

class Flux3VideoExpert(nn.Module):
    """Trunk + image autoencoder + Qwen3-VL text encoder, and the joint layout."""

    block_protocol = "flux3"

    def __init__(self, *, transformer, autoencoder, text_model=None, processor=None,
                 torch_dtype=torch.bfloat16, flow_map=False):
        super().__init__()
        # Registered once, as ImageWAM.mot (same trick as the Qwen-Image-2.1 expert).
        object.__setattr__(self, "transformer", transformer)
        self.autoencoder = autoencoder
        if text_model is not None:
            self.text_model = text_model
        self.processor = processor
        self.torch_dtype = torch_dtype
        self.flow_map = bool(flow_map)
        self.action_token_width = LATENT_CHANNELS

    @classmethod
    def from_pretrained(cls, model_path: str, *, device="cuda", torch_dtype=torch.bfloat16,
                        load_text_encoder=True, use_gradient_checkpointing=False):
        from safetensors.torch import load_file

        _, f3_ae = import_flux3()
        root = model_path.rstrip("/")
        transformer, flow_map = load_trunk(root, device, torch_dtype)
        transformer.gradient_checkpointing = bool(use_gradient_checkpointing)

        ae = f3_ae.AutoEncoder()
        ae_state = load_file(os.path.join(root, "ae.safetensors"), device="cpu")
        ae.load_state_dict(ae_state, strict=True)
        ae.requires_grad_(False)
        ae.eval()

        text_model = processor = None
        if load_text_encoder:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            te_dir = os.path.join(root, "text_encoder")
            try:
                vlm = Qwen3VLForConditionalGeneration.from_pretrained(te_dir, dtype=torch_dtype)
            except TypeError:
                vlm = Qwen3VLForConditionalGeneration.from_pretrained(te_dir, torch_dtype=torch_dtype)
            # Only the backbone is needed: the reference reads hidden_states, never logits.
            text_model = vlm.model
            del vlm
            text_model.requires_grad_(False)
            text_model.eval()
            processor = AutoProcessor.from_pretrained(te_dir)
            processor.tokenizer.padding_side = "right"

        expert = cls(transformer=transformer, autoencoder=ae, text_model=text_model,
                     processor=processor, torch_dtype=torch_dtype, flow_map=flow_map)
        expert.to(device=device)
        expert.eval()
        logger.info("FLUX 3 backbone loaded from %s: %s checkpoint, %d+%d blocks, text encoder %s",
                    root, "DISTILLED flow-map" if flow_map else "base",
                    len(transformer.txt_mode_blocks), len(transformer.single_blocks),
                    "loaded" if text_model is not None else "not loaded")
        if flow_map:
            logger.warning(
                "FLUX 3: %s is the distilled flow-map checkpoint (README: use Klein Base for "
                "fine-tuning). It is trained and sampled with timesteps_ref = t.", root)
        return expert

    # ------------------------------------------------------------------ shapes / ids
    @staticmethod
    def latent_shape(height: int, width: int) -> tuple[int, int]:
        if height % VAE_SPATIAL_FACTOR or width % VAE_SPATIAL_FACTOR:
            raise ValueError(f"FLUX 3 frames must be multiples of {VAE_SPATIAL_FACTOR}, "
                             f"got {height}x{width}")
        return height // VAE_SPATIAL_FACTOR, width // VAE_SPATIAL_FACTOR

    def tokens_per_frame(self, height: int, width: int) -> int:
        h, w = self.latent_shape(height, width)
        return h * w

    @staticmethod
    def image_ids(batch: int, h: int, w: int, axis3: float, device) -> torch.Tensor:
        rows, cols = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device),
                                    indexing="ij")
        ids = torch.zeros(h * w, 4, device=device, dtype=torch.float32)
        ids[:, 1] = rows.reshape(-1).float() * IMAGE_ROPE_SCALE
        ids[:, 2] = cols.reshape(-1).float() * IMAGE_ROPE_SCALE
        ids[:, 3] = float(axis3)
        return ids.unsqueeze(0).expand(batch, -1, -1)

    @staticmethod
    def text_ids(batch: int, length: int, device) -> torch.Tensor:
        ids = torch.zeros(length, 4, device=device, dtype=torch.float32)
        ids[:, 3] = torch.arange(length, device=device, dtype=torch.float32)
        return ids.unsqueeze(0).expand(batch, -1, -1)

    # ------------------------------------------------------------------ autoencoder
    @torch.no_grad()
    def encode_image_tokens(self, image: torch.Tensor) -> torch.Tensor:
        """[B,3,H,W] in [-1,1] -> [B, H/16*W/16, 128] (reference `AutoEncoder.encode`, batched)."""
        if image.ndim == 3:
            image = image.unsqueeze(0)
        ae = self.autoencoder
        dtype = next(ae.parameters()).dtype
        h, w = self.latent_shape(image.shape[-2], image.shape[-1])
        mean, _ = ae.encoder(image.to(device=next(ae.parameters()).device, dtype=dtype)).chunk(2, dim=1)
        B, E = mean.shape[0], mean.shape[1]
        z = mean.reshape(B, E, h, 2, w, 2).permute(0, 1, 3, 5, 2, 4).reshape(B, LATENT_CHANNELS, h, w)
        z = F.batch_norm(z.float(), ae.bn.running_mean.float(), ae.bn.running_var.float(),
                         training=False, eps=ae.bn_eps)
        return z.permute(0, 2, 3, 1).reshape(B, h * w, LATENT_CHANNELS).to(self.torch_dtype)

    @torch.no_grad()
    def decode_image_tokens(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """[B, N, 128] -> [B,3,H,W] in [-1,1] (reference `AutoEncoder.decode`, batched)."""
        ae = self.autoencoder
        dtype = next(ae.parameters()).dtype
        h, w = self.latent_shape(height, width)
        B = tokens.shape[0]
        z = tokens.float().reshape(B, h, w, LATENT_CHANNELS).permute(0, 3, 1, 2)
        z = z * torch.sqrt(ae.bn.running_var.float().view(1, -1, 1, 1) + ae.bn_eps) \
            + ae.bn.running_mean.float().view(1, -1, 1, 1)
        E = LATENT_CHANNELS // 4
        z = z.reshape(B, E, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(B, E, 2 * h, 2 * w)
        return ae.decoder(z.to(dtype)).float().clamp(-1, 1)

    # ------------------------------------------------------------------ text
    def text_dim(self) -> int:
        return int(self.text_model.config.text_config.hidden_size) * len(TEXT_OUTPUT_LAYERS)

    @torch.no_grad()
    def encode_text(self, instructions: Sequence[str]):
        """-> (tokens [B, L, 20480], mask [B, L] bool).

        Reference `TextEncoder.encode` per prompt: chat template, right-padded with real
        pad tokens to its own multiple of 80 (those pads are content: mask True), Qwen3-VL
        positions cumsum(mask)-1 with pads at 1, hidden states of 8 layers concatenated.
        A batch is padded further to its longest prompt; that extra tail is mask False.
        """
        if self.text_model is None or self.processor is None:
            raise RuntimeError("FLUX 3 text encoding needs load_text_encoder=true")
        tok = self.processor.tokenizer
        texts = [self.processor.apply_chat_template(
            [{"role": "user", "content": str(p)}], tokenize=False, add_generation_prompt=True)
            for p in instructions]
        own = []
        for t in texts:
            real = tok(t, return_tensors="pt", truncation=True,
                       max_length=TEXT_MAX_LENGTH)["input_ids"].shape[1]
            own.append(min(math.ceil(real / TEXT_PAD_MULTIPLE) * TEXT_PAD_MULTIPLE, TEXT_MAX_LENGTH))
        Lmax = max(own)
        enc = tok(texts, return_tensors="pt", padding="max_length", truncation=True,
                  max_length=Lmax)
        dev = self.text_model.device
        ids = enc["input_ids"].to(dev)
        am = enc["attention_mask"].to(dev)
        pos = (am.long().cumsum(-1) - 1).masked_fill(am == 0, 1)
        out = self.text_model(input_ids=ids, attention_mask=am,
                              position_ids=pos[None].expand(4, -1, -1),
                              output_hidden_states=True, use_cache=False, return_dict=True)
        stacked = torch.stack([out.hidden_states[k] for k in TEXT_OUTPUT_LAYERS], dim=2)  # B L 8 D
        B = stacked.shape[0]
        tokens = stacked.reshape(B, Lmax, -1).to(self.torch_dtype)
        mask = torch.arange(Lmax, device=dev)[None, :] < torch.tensor(own, device=dev)[:, None]
        return tokens, mask

    # ------------------------------------------------------------------ joint pass
    def forward_joint(self, *, condition_tokens, action_tokens, target_tokens, timestep,
                      text_tokens, text_mask, height, width, action_ids):
        """One trunk pass over [future ; action | current frame | text] -> (pred_action, pred_future)."""
        B = target_tokens.shape[0]
        h, w = self.latent_shape(height, width)
        dev = target_tokens.device
        dtype = target_tokens.dtype
        image = torch.cat([target_tokens, action_tokens.to(dtype)], dim=1)
        image_ids = torch.cat([self.image_ids(B, h, w, 0.0, dev),
                               action_ids.to(device=dev, dtype=torch.float32)], dim=1)
        cond_ids = self.image_ids(B, h, w, COND_AXIS3, dev)
        t = timestep.reshape(B).float()
        pred = self.transformer.forward_batched(
            image=image, image_ids=image_ids, cond=condition_tokens.to(dtype), cond_ids=cond_ids,
            text=text_tokens.to(dtype), text_ids=self.text_ids(B, text_tokens.shape[1], dev),
            text_mask=text_mask, timesteps=t,
            timesteps_ref=(t if self.flow_map else None), prefix_causal=True)
        n = target_tokens.shape[1]
        return pred[:, n:], pred[:, :n]


__all__ = ["Flux3VideoExpert", "build_trunk_class", "import_flux3", "load_trunk",
           "flux3_src_dir", "IMAGE_ROPE_SCALE", "TEXT_OUTPUT_LAYERS", "VAE_SPATIAL_FACTOR"]
