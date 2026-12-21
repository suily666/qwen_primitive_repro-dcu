from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from imagewam.utils.logging_config import get_logger

from .flux2_imports import ensure_flux2_importable

logger = get_logger(__name__)


class SlimFlux2SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, attn_head_dim: int):
        super().__init__()
        ensure_flux2_importable()
        from flux2.model import QKNorm

        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.qkv = nn.Linear(self.hidden_dim, 3 * self.attn_dim, bias=False)
        self.norm = QKNorm(self.attn_head_dim)
        self.proj = nn.Linear(self.attn_dim, self.hidden_dim, bias=False)


class SlimFlux2DoubleBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, attn_head_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        ensure_flux2_importable()
        from flux2.model import SiLUActivation

        self.hidden_size = int(hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.mlp_hidden_dim = int(round(self.hidden_dim * float(mlp_ratio)))
        self.mlp_mult_factor = 2
        self.img_norm1 = nn.LayerNorm(self.hidden_dim, elementwise_affine=False, eps=1e-6)
        self.img_attn = SlimFlux2SelfAttention(self.hidden_dim, self.num_heads, self.attn_head_dim)
        self.img_norm2 = nn.LayerNorm(self.hidden_dim, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.mlp_hidden_dim * self.mlp_mult_factor, bias=False),
            SiLUActivation(),
            nn.Linear(self.mlp_hidden_dim, self.hidden_dim, bias=False),
        )

    def prepare_qkv(self, x: torch.Tensor, pe: torch.Tensor, mod_img):
        from einops import rearrange
        from flux2.model import apply_rope

        mod1, mod2 = mod_img
        mod1_shift, mod1_scale, mod1_gate = mod1
        mod2_shift, mod2_scale, mod2_gate = mod2
        x_mod = (1 + mod1_scale) * self.img_norm1(x) + mod1_shift
        qkv = self.img_attn.qkv(x_mod)
        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.img_attn.norm(q, k, v)
        q, k = apply_rope(q, k, pe)
        return {
            "q": q.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "k": k.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "v": v.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "residual_x": x,
            "mod2_shift": mod2_shift,
            "mod2_scale": mod2_scale,
            "mod1_gate": mod1_gate,
            "mod2_gate": mod2_gate,
        }

    def apply_post(self, mixed_attn_out: torch.Tensor, state: dict) -> torch.Tensor:
        x = state["residual_x"] + state["mod1_gate"] * self.img_attn.proj(mixed_attn_out)
        x = x + state["mod2_gate"] * self.img_mlp(
            (1 + state["mod2_scale"]) * self.img_norm2(x) + state["mod2_shift"]
        )
        return x


class SlimFlux2SingleBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, attn_head_dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        ensure_flux2_importable()
        from flux2.model import QKNorm, SiLUActivation

        self.hidden_size = int(hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.mlp_hidden_dim = int(round(self.hidden_dim * float(mlp_ratio)))
        self.mlp_mult_factor = 2
        self.linear1 = nn.Linear(
            self.hidden_dim,
            3 * self.attn_dim + self.mlp_hidden_dim * self.mlp_mult_factor,
            bias=False,
        )
        self.linear2 = nn.Linear(self.attn_dim + self.mlp_hidden_dim, self.hidden_dim, bias=False)
        self.norm = QKNorm(self.attn_head_dim)
        self.pre_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp_act = SiLUActivation()

    def prepare_qkv(self, x: torch.Tensor, pe: torch.Tensor, mod):
        from einops import rearrange
        from flux2.model import apply_rope

        mod_shift, mod_scale, mod_gate = mod
        x_mod = (1 + mod_scale) * self.pre_norm(x) + mod_shift
        qkv, mlp = torch.split(
            self.linear1(x_mod),
            [3 * self.attn_dim, self.mlp_hidden_dim * self.mlp_mult_factor],
            dim=-1,
        )
        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)
        q, k = apply_rope(q, k, pe)
        return {
            "q": q.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "k": k.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "v": v.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "mlp": mlp,
            "gate": mod_gate,
            "residual_x": x,
        }

    def apply_post(self, mixed_attn_out: torch.Tensor, state: dict) -> torch.Tensor:
        output = self.linear2(torch.cat((mixed_attn_out, self.mlp_act(state["mlp"])), dim=2))
        return state["residual_x"] + state["gate"] * output


class Flux2ActionHead(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_dim, action_dim, bias=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim, bias=False))

    def forward(self, x: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=-1)
        return self.linear((1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :])


class ActionDiTFlux2(nn.Module):
    """Slim action expert with FLUX.2-compatible attention dimensions."""

    block_protocol = "flux2"

    def __init__(
        self,
        action_dim: int,
        hidden_dim: int = 1024,
        num_heads: int = 24,
        attn_head_dim: int = 128,
        num_layers_double: int = 5,
        num_layers_single: int = 20,
        mlp_ratio: float = 4.0,
        max_action_horizon: int = 64,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        ensure_flux2_importable()
        from flux2.model import MLPEmbedder, Modulation

        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_kv_heads = self.num_heads
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.double_layers = int(num_layers_double)
        self.single_layers = int(num_layers_single)
        self.max_action_horizon = int(max_action_horizon)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        self.action_encoder = nn.Linear(self.action_dim, self.hidden_dim)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_dim, disable_bias=True)
        self.double_stream_modulation_img = Modulation(self.hidden_dim, double=True, disable_bias=True)
        self.single_stream_modulation = Modulation(self.hidden_dim, double=False, disable_bias=True)
        self.double_blocks = nn.ModuleList(
            [
                SlimFlux2DoubleBlock(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                    attn_head_dim=self.attn_head_dim,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(self.double_layers)
            ]
        )
        self.single_blocks = nn.ModuleList(
            [
                SlimFlux2SingleBlock(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                    attn_head_dim=self.attn_head_dim,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(self.single_layers)
            ]
        )
        self.head = Flux2ActionHead(self.hidden_dim, self.action_dim)
        self.embodiment = None

    @property
    def blocks(self):
        return list(self.double_blocks) + list(self.single_blocks)

    def enable_embodiment_conditioning(self, conditioner) -> None:
        """Swap the fixed action encoder / head columns for generated ones.

        `action_encoder` and `head.linear` stop being parameters: their columns
        are produced from each action slot's descriptor, so a column means the
        same thing on every embodiment and a new robot needs no new weights.
        Both are therefore DROPPED from the state_dict; `head.adaLN_modulation`
        is carried across because it conditions on the timestep, not on the
        action layout, and is the part of a pretrained head that still transfers.
        """
        from .embodiment_conditioning import SlotConditionedActionHead

        head = SlotConditionedActionHead(self.hidden_dim, conditioner.slot)
        head.adaLN_modulation.load_state_dict(self.head.adaLN_modulation.state_dict())
        head.to(device=self.head.linear.weight.device, dtype=self.head.linear.weight.dtype)
        self.head = head
        self.action_encoder = None
        self.embodiment = conditioner

    @classmethod
    def from_pretrained(
        cls,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "ActionDiTFlux2":
        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required for ActionDiTFlux2.from_pretrained().")
        model = cls(**action_dit_config).to(device=device, dtype=torch_dtype)
        if skip_dit_load_from_pretrain or not action_dit_pretrained_path:
            logger.info("Initializing ActionDiTFlux2 without pretrained action weights.")
            return model
        payload = torch.load(action_dit_pretrained_path, map_location="cpu")
        state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        if not isinstance(state_dict, dict):
            raise ValueError(f"Invalid ActionDiTFlux2 checkpoint type: {type(payload)}")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning("ActionDiTFlux2 missing keys when loading: %s", missing[:20])
        if unexpected:
            logger.warning("ActionDiTFlux2 unexpected keys when loading: %s", unexpected[:20])
        return model

    @staticmethod
    def build_action_ids(
        batch_size: int,
        seq_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        ids = torch.zeros(batch_size, seq_len, 4, device=device, dtype=dtype)
        ids[..., 0] = 2.0
        ids[..., 1] = torch.arange(seq_len, device=device, dtype=dtype)[None, :]
        return ids

    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
    ) -> Dict[str, Any]:
        del context, context_mask
        if action_tokens.ndim != 3:
            raise ValueError(f"`action_tokens` must be [B,T,D], got {tuple(action_tokens.shape)}")
        batch_size, seq_len, action_dim = action_tokens.shape
        if action_dim != self.action_dim:
            raise ValueError(f"Expected action_dim={self.action_dim}, got {action_dim}")
        if seq_len > self.max_action_horizon:
            raise ValueError(f"Action length {seq_len} exceeds max_action_horizon={self.max_action_horizon}")
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be [B], got {tuple(timestep.shape)}")
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)
        if timestep.shape[0] != batch_size:
            raise ValueError(f"`timestep` length must match batch size {batch_size}, got {timestep.shape[0]}")

        from flux2.model import timestep_embedding

        desc = None if self.embodiment is None else self.embodiment.take(batch_size, action_dim)
        if desc is None:
            tokens = self.action_encoder(action_tokens)
        else:
            tokens = self.embodiment.slot.encode(action_tokens, desc["slot"], desc["live"])
        vec = self.time_in(timestep_embedding(timestep, 256)).to(dtype=tokens.dtype)
        if desc is not None:
            # FiLM on the timestep vector: it drives every block's modulation, so
            # the morphology reaches the whole stack rather than sitting in one
            # token attention is free to ignore.  Zero-initialised, so this line
            # is a no-op until it has learnt something.
            vec = vec + self.embodiment.film(
                desc["glob"], desc["joints"], desc["joints_mask"]).to(dtype=vec.dtype)
        double_mod_img = self.double_stream_modulation_img(vec)
        single_mod, _ = self.single_stream_modulation(vec)
        ids = self.build_action_ids(batch_size, seq_len, device=tokens.device, dtype=tokens.dtype)
        return {
            "tokens": tokens,
            "ids": ids,
            "t_mod": {"vec": vec, "double_img": double_mod_img, "single": single_mod},
            "context": None,
            "context_mask": None,
            "embodiment": desc,
            "meta": {"batch_size": batch_size, "seq_len": seq_len},
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        desc = pre_state.get("embodiment")
        if desc is None:
            return self.head(tokens, pre_state["t_mod"]["vec"])
        # The descriptor is carried in pre_state rather than re-taken: `take()`
        # consumes, and a second consume here would raise on a state that is
        # perfectly well defined.  It also guarantees the head decodes with the
        # SAME descriptor the encoder used.
        return self.head(tokens, pre_state["t_mod"]["vec"], desc["slot"], desc["live"])


class Flux2FusedActionAdapter(nn.Module):
    """Action IO adapter for act_impl="gen_fused" (no standalone action DiT).

    Action tokens are projected into the FLUX.2 trunk hidden width and appended
    to the trunk img stream ([ref, target, action]); the trunk's own double /
    single block img-side parameters process them (see
    ``MoT._forward_flux2_fused`` / ``MoT.forward_flux2_fused_action_with_video_cache``).
    This adapter therefore owns only the input encoder and the output head,
    while the action-timestep modulation is produced by the trunk's shared
    ``time_in`` / modulation modules (referenced, not registered, so no trunk
    parameter is duplicated into this module's state_dict).

    The public interface (``action_dim`` / ``pre_dit`` / ``post_dit`` /
    ``build_action_ids``) matches ``ActionDiTFlux2`` so the training and
    inference call sites are unchanged.
    """

    block_protocol = "flux2"

    def __init__(
        self,
        action_dim: int,
        trunk_hidden: int,
        max_action_horizon: int = 64,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.hidden_dim = int(trunk_hidden)
        self.max_action_horizon = int(max_action_horizon)
        self.action_encoder = nn.Linear(self.action_dim, self.hidden_dim)
        self.action_head = Flux2ActionHead(self.hidden_dim, self.action_dim)
        self.embodiment = None

    def enable_embodiment_conditioning(self, conditioner) -> None:
        """As ActionDiTFlux2.enable_embodiment_conditioning, on the fused adapter.

        The fused path owns only the action IO (the trunk does the compute), so
        this replaces the whole of what it owns; the FiLM term still lands on the
        trunk's `vec`, which is where the action tokens' modulation comes from.
        """
        from .embodiment_conditioning import SlotConditionedActionHead

        head = SlotConditionedActionHead(self.hidden_dim, conditioner.slot)
        head.adaLN_modulation.load_state_dict(self.action_head.adaLN_modulation.state_dict())
        w = self.action_head.linear.weight
        head.to(device=w.device, dtype=w.dtype)
        self.action_head = head
        self.action_encoder = None
        self.embodiment = conditioner

    def bind_trunk(self, transformer: nn.Module) -> None:
        """Hold an unregistered reference to the Flux2 trunk transformer.

        ``object.__setattr__`` bypasses ``nn.Module`` registration so the trunk
        parameters are not duplicated into this module's state_dict.
        """
        object.__setattr__(self, "_trunk_ref", transformer)

    # Reuse the ActionDiTFlux2 ids layout (t axis = 2.0, step index on axis 1).
    build_action_ids = staticmethod(ActionDiTFlux2.build_action_ids)

    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
    ) -> Dict[str, Any]:
        del context, context_mask
        if action_tokens.ndim != 3:
            raise ValueError(f"`action_tokens` must be [B,T,D], got {tuple(action_tokens.shape)}")
        batch_size, seq_len, action_dim = action_tokens.shape
        if action_dim != self.action_dim:
            raise ValueError(f"Expected action_dim={self.action_dim}, got {action_dim}")
        if seq_len > self.max_action_horizon:
            raise ValueError(f"Action length {seq_len} exceeds max_action_horizon={self.max_action_horizon}")
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be [B], got {tuple(timestep.shape)}")
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)
        if timestep.shape[0] != batch_size:
            raise ValueError(f"`timestep` length must match batch size {batch_size}, got {timestep.shape[0]}")

        trunk = getattr(self, "_trunk_ref", None)
        if trunk is None:
            raise RuntimeError("Flux2FusedActionAdapter requires bind_trunk() before pre_dit().")

        from flux2.model import timestep_embedding

        desc = None if self.embodiment is None else self.embodiment.take(batch_size, action_dim)
        if desc is None:
            tokens = self.action_encoder(action_tokens)
        else:
            tokens = self.embodiment.slot.encode(action_tokens, desc["slot"], desc["live"])
        vec = trunk.time_in(timestep_embedding(timestep, 256)).to(dtype=tokens.dtype)
        if desc is not None:
            vec = vec + self.embodiment.film(
                desc["glob"], desc["joints"], desc["joints_mask"]).to(dtype=vec.dtype)
        double_mod_img = trunk.double_stream_modulation_img(vec)
        single_mod, _ = trunk.single_stream_modulation(vec)
        ids = self.build_action_ids(batch_size, seq_len, device=tokens.device, dtype=tokens.dtype)
        return {
            "tokens": tokens,
            "ids": ids,
            "t_mod": {"vec": vec, "double_img": double_mod_img, "single": single_mod},
            "context": None,
            "context_mask": None,
            "embodiment": desc,
            "meta": {"batch_size": batch_size, "seq_len": seq_len},
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        desc = pre_state.get("embodiment")
        if desc is None:
            return self.action_head(tokens, pre_state["t_mod"]["vec"])
        return self.action_head(tokens, pre_state["t_mod"]["vec"], desc["slot"], desc["live"])
