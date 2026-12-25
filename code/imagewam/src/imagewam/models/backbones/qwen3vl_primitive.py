"""Qwen3-VL backbone + slim action tower, for the primitive action space.

Written as a SELF-CONTAINED module rather than another branch inside
``imagewam.py`` (274 KB, six backbones): v1 needs one clean forward, and the
existing class's per-backbone conditionals are the main reason a new pathway
gets silently disconnected -- we have already lost a feature to exactly that.

    images + instruction
        -> Qwen3-VL LM, per-layer hidden states captured
        -> per-layer context K/V recomputed with each layer's OWN projections
        -> verb tokens' hidden  ->  VerbHead   (discrete: verb, until)
        -> typed slot queries   ->  ActionTower (continuous: waypoints, scalars)

HOW THE CONTEXT K/V ARE OBTAINED
--------------------------------
The tower attends over the backbone's native per-layer K/V.  Rather than
hooking the attention internals -- which change between transformers releases
-- we ask for ``output_hidden_states=True`` (a public, free API) and re-apply
each layer's own ``input_layernorm``, ``k_proj``/``v_proj``, ``k_norm`` and
RoPE.  That is exactly what the layer itself computes, using only public module
names, and it means the capture cannot silently desync from the backbone.

WHY THE LAYER MAP IS NOT UNIFORM
--------------------------------
Qwen3-VL adds its multi-scale DeepStack features to LLM layers 0/1/2 and
nowhere else (``modeling_qwen3_vl.py``: ``layer_idx in
range(len(deepstack_visual_embeds))``).  A tower that has to regress sub-token
spatial residuals must cover that window; a uniform 14-of-28 map skips layer 1.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...control.proprio import PROPRIO_DIM_PER_ARM   # 10; no joint angles, see there
from ...control.proprio import PROPRIO_DIM_WITH_JOINTS  # 16; the chunk ablations' input
from ...datasets.lerobot.primitive_action import SLOT_DIM, VERB_ID_SPACE
from ...utils.hf_compat import get_rope_index as hf_get_rope_index
from ...utils.hf_compat import split_image_features
from .primitive_heads import (AlignHead, DepthIO, DistillHead, SlotGaussian, SlotIO,
                              VerbHead, head_view_tokens, view_tokens)

DEFAULT_LAYER_MAP = [0, 1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 27]
#: The same 14-block tower on a 36-layer backbone (Qwen3-VL-4B, which is what
#: LingBot-VLA 2.0's VLM is): DeepStack layers 0/1/2 kept, the rest spread to
#: the last layer. A checkpoint records the map it was trained with
#: (`layer_map` in the state dict); the deploy path reads it back.
DEFAULT_LAYER_MAP_36 = [0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 31, 35]


def default_layer_map(n_layers: int) -> list[int]:
    """Tower layer map for a backbone with `n_layers` LLM layers."""
    n_layers = int(n_layers)
    if n_layers == 28:
        return list(DEFAULT_LAYER_MAP)
    if n_layers == 36:
        return list(DEFAULT_LAYER_MAP_36)
    if n_layers < 14:
        return list(range(n_layers))
    rest = [int(round(3 + (n_layers - 4) * i / 10)) for i in range(11)]
    out = [0, 1, 2]
    for r in rest:
        if r not in out:
            out.append(r)
    return out


@dataclass
class TowerConfig:
    dim: int = 1024
    num_heads: int = 8
    mlp_intermediate: int = 2816
    layer_map: tuple = tuple(DEFAULT_LAYER_MAP)
    num_train_timesteps: int = 1000
    #: How many of the tower's blocks get the anchor-positioned slot RoPE.
    #: -1 = all of them, which is what job 4360 ran and what it cost: the
    #: anchored query sits ~116 mrope steps from the proprio tokens (measured),
    #: RoPE attention decays with that, and the waypoint -- absolute xyz, so it
    #: needs proprio -- came out 8.8x worse while verb accuracy, which never
    #: passes through the tower, was untouched. A small N keeps the spatial
    #: prior on the early blocks (the ones reading the DeepStack injection
    #: layers) and leaves the rest exactly as they are without an anchor.
    rope_layers: int = -1
    #: Build the DISCRETE anchor head (`AnchorBinHead`, a softmax over the
    #: head view's merged patch cells).  Off by default since 2026-09-17: the
    #: anchor experiment (memory: anchor-head-experiment-results) found anchor
    #: supervision costs ~0.8 mm at convergence and buys the waypoints nothing,
    #: and discrete vs continuous was a dead heat.  The trainer switches it on
    #: when `--lambda-anchor-bin > 0` or `--anchor-bins` asks for it.  The
    #: continuous `anchor_head` stays: it is a few hundred parameters and its
    #: output is part of the decode dict.
    anchor_bin: bool = False
    #: "joint" = the shipped tower: one block per `layer_map` entry, a joint
    #: softmax over [layer K/V | own slot tokens].  "xs" = design C for hybrid
    #: backbones (docs/qwen35_primitive_tower_design_20260928.md): per
    #: `layer_map` entry a PURE cross-attention block on that layer's K/V, then
    #: a slot-only self-attention block -- X(l0) S X(l1) S ...
    block_layout: str = "joint"
    #: Where the slot QUERIES sit in the backbone's rotary frame (xs cross
    #: blocks).  "zero" = unrotated, i.e. position 0 (the joint tower's
    #: behaviour without an anchor); "next" = the prompt's next-token position
    #: (max position + 1 per sample, all mrope axes), where the backbone's own
    #: next token would read the context from.
    query_pos: str = "zero"
    #: Hybrid backbones with the JOINT tower (2026-09-30 ablation): allow
    #: `layer_map` taps on linear-attention layers, whose K/V come from
    #: policy-owned `LinKV` adapters (k_proj / v_proj / k_norm initialised from
    #: the nearest full-attention layer above) applied to that layer's normed
    #: INPUT hidden state, with the backbone's own (partial) RoPE.  Off = taps
    #: must be full-attention layers, as before.
    lin_kv: bool = False
    #: Joint tower only (2026-10-01, the 0.6B action expert): after every
    #: `self_every`-th TowerBlock insert a slot-only SelfBlock, so the expert
    #: gets deeper without tapping more backbone layers. 0 = none (B0). The
    #: extra blocks live in `ActionTower.mixers` keyed by the index of the
    #: TowerBlock they follow, so `blocks.*` keys keep their B0 meaning.
    self_every: int = 0


def full_attention_layers(text_cfg) -> list[int]:
    """Indices of the softmax-attention layers of a (possibly hybrid) backbone.

    Qwen3.5 interleaves Gated DeltaNet linear-attention layers (no K/V cache,
    no RoPE) with full attention every 4th layer; only the latter have K/V a
    tower can attend to.  A config without `layer_types` is all full attention.
    """
    n = int(text_cfg.num_hidden_layers)
    types = getattr(text_cfg, "layer_types", None)
    if not types:
        return list(range(n))
    return [i for i, t in enumerate(types[:n]) if t == "full_attention"]


@dataclass
class SlotQueryConfig:
    """In-sequence slot queries + a light typed readout, REPLACING the tower.

    The A/B this exists for (2026-11-12): the shipped action expert decodes
    continuous slots with a 14-block tower that re-taps per-layer K/V --
    including the DeepStack injection window -- on the design belief that
    final-layer hidden states cannot carry sub-token spatial detail.  This
    variant puts N*T*S_max LEARNABLE query tokens IN the prompt, right after
    the verb block (the latents' mechanism: reserved positions the policy
    overwrites), lets the backbone's own causal attention read them, and
    decodes each position's FINAL hidden state with one small MLP.  Everything
    else -- verb head, gauss sigma, losses, val metrics, the verb stream --
    is shared, so the comparison measures the decode path and nothing else.

    gauss/l2 only: a flow objective needs the noisy slot value inside the
    decoder, and an in-sequence query cannot carry one without re-running the
    backbone per noise draw (`denoise` rejects a nonzero timestep).
    """
    #: width of the readout MLP's hidden layer; the readout is a width change,
    #: not a second decoder.
    head_hidden: int = 1024
    #: n_lookahead elements; filled from the spec by `build_policy`.
    n_elements: int = 0
    #: spec.s_max slot rows per (element, track); filled by `build_policy`.
    n_slots: int = 0


#: Depth's own default layer map. A spatial-reconstruction task wants the
#: DeepStack injection layers (0/1/2) at least as much as the action tower
#: does, and plausibly wants MORE weight on early layers -- fine spatial
#: detail decays deeper into the LM stack. Kept separate from
#: DEFAULT_LAYER_MAP (not aliased to it) so the two can be swept
#: independently without one config accidentally overriding the other.
DEFAULT_DEPTH_LAYER_MAP = [0, 1, 2, 3, 4, 5, 7, 9, 11, 13]


@dataclass
class DistillConfig:
    """Feature distillation from frozen VGGT-Omega + DINOv3 teachers.

    Follows GaussianWAM's "Direct CLIP + VGGT" row -- the one that carries
    +17.3 pt of its +19.2 before any Gaussian field -- with two deliberate
    departures, both measured on this rig 2026-09-21 (job 4579):

    * DINOv3 replaces CLIP as the semantic teacher.  Its patch features pool
      onto this policy's own 15x20 grid with no interpolation (480x640 at
      patch 16 is 30x40, exactly 2x2 per merged cell) and 64 principal
      components retain 97.7% of their variance, so `sem_dim=64` is measured
      rather than inherited.
    * The teachers see the HEAD VIEW ONLY.  Feeding VGGT all three cameras
      moves the head view's depth by a median 4.3% (pearson 0.969), so its
      cross-view attention -- the entire reason to prefer VGGT over a
      monocular teacher -- buys almost nothing on a head-plus-two-wrists rig
      while costing 3x the teacher forward.  Left as a config knob because
      that measurement is "how much it changes", not "which is right": with
      no ground-truth depth here, neither can be called better.

    Weights default to the paper's, which it never swept.  Ours is the first
    run at this scale, so they are a starting point and not a finding.
    """

    sem_dim: int = 64
    hidden: int = 256
    #: (rows, cols) the teacher targets are pooled onto; must match the head
    #: view's merged token grid, which `encode` reports as `enc["grid_hw"]`.
    grid_hw: tuple = (15, 20)
    lambda_sem: float = 0.01
    lambda_depth: float = 0.01
    #: Keep the tokens whose teacher confidence is in the top fraction OF THIS
    #: FRAME.  NOT an absolute threshold: VGGT's confidence on RoboTwin
    #: renders sits almost entirely at ~1.0 (median 1.018, 100% above 1.0 and
    #: 0% above 2.0), so any fixed tau keeps everything or nothing.  A
    #: per-frame quantile is the only form that selects anything here.
    conf_keep: float = 0.7
    #: WHICH RECIPE. "gw" = the fields above: GaussianWAM's direct row, a
    #: DINOv3 semantic head plus a VGGT depth head on the head view (job 4653).
    #: "sf" = Spatial Forcing: the student's image tokens at `layer`, through
    #: BatchNorm + a 2-layer MLP, cosine-aligned to VGGT-Omega's own final
    #: aggregator tokens (+ a 2D position embedding) on `views` cameras.
    #: docs/distill_arm_review_20260923.md is why "sf" exists: GaussianWAM's
    #: final-layer attachment was measured on a video DiT, and Spatial
    #: Forcing's ablation on an LLM-based VLA puts the best layer at 75% depth.
    recipe: str = "gw"
    #: Index into the backbone's `hidden_states` tuple, whose entry k is the
    #: INPUT to decoder layer k (= the output of layer k-1) and whose last
    #: entry is the final-norm output. -1 = that last entry, which is what the
    #: "gw" arm supervised. 21 of Qwen3-VL-2B's 28 layers is Spatial Forcing's
    #: 24-of-32 transferred by depth fraction.
    layer: int = -1
    #: How many CURRENT camera views are supervised, in prompt order (head,
    #: left wrist, right wrist). "gw" only supports 1.
    views: int = 1
    lambda_align: float = 0.0
    #: VGGT-Omega's aggregator token width (2 x 1024: frame + global halves).
    align_dim: int = 2048
    align_hidden: int = 2048
    #: Add a fixed 2D sin-cos position embedding to the teacher tokens
    #: (Spatial Forcing's E; without it their LIBERO-Long fell 94.2 -> 84.4).
    align_pe: bool = True


@dataclass
class GeoStreamConfig:
    """VGGT-Omega as a second input stream for the action tower.

    docs/geo_stream_design_20260926.md. Every tower block gets a SEPARATE
    attention over one VGGT layer's tokens (its own K/V projections and output
    projection), added to the block's update through a per-block scalar gate
    that starts at 0 -- so a policy built with this and never trained computes
    exactly what the same policy without it computes, bit for bit, and the
    gate values after training say directly whether the stream is used.

    The frozen VGGT itself is `geo_encoder.GeoEncoder`, held beside the policy.
    """

    #: Current camera views fed to VGGT, in prompt order (head, left wrist,
    #: right wrist).
    views: int = 3
    #: Aggregator layers read. The released model caches exactly these four
    #: (the ones its dense head uses). Tower blocks are split into
    #: len(vggt_layers) contiguous groups, shallow blocks reading shallow
    #: layers, the same monotone assignment `layer_map` uses for Qwen.
    vggt_layers: tuple = (4, 11, 17, 23)
    #: VGGT-Omega's aggregator token width (frame + global halves).
    feat_dim: int = 2048
    #: Size every view is run at; 16-px patches make the head grid 15x20.
    run_hw: tuple = (240, 320)
    #: Unfrozen VGGT (--geo-train-vggt): the encoder is then a SUBMODULE
    #: (`geo_encoder.*` in the state dict, the optimiser and every checkpoint)
    #: instead of an attribute held beside the policy.
    train_vggt: bool = False
    #: "gated" (default, every run before 2026-10-04): the separate softmax +
    #: zero-init gate above. "joint": VGGT's K/V are appended to the block's
    #: OWN softmax next to Qwen's context, with no output projection and no
    #: gate -- the tower reads both in one attention. Not a no-op at init, which
    #: is fine for a tower trained from scratch; the gated arm showed the gate
    #: is an escape hatch (gate-0 eval = same SR, job 4893).
    mode: str = "gated"
    #: VGGT READS TEXT (2026-10-05): global aggregator blocks after which a
    #: zero-init cross-attention (`geo_encoder.TextXAttn`) reads the policy's
    #: text tokens -- Qwen's final hidden states of the INSTRUCTION (every
    #: prompt token before the first image) plus element 0's two VERB tokens
    #: (the verbs whose end the future-frame recon forecasts). () = off.
    text_blocks: tuple = ()
    #: joint mode only (2026-10-05): per-sample probability of masking EVERY
    #: VGGT key during training, so the tower also learns to act without VGGT
    #: and the branch can be dropped at inference (deploy IW_GEO_DROP=1 skips
    #: the VGGT forward; with all keys masked the joint softmax IS the
    #: no-VGGT computation, so that is exact). VGGT itself still runs on every
    #: training sample (its recon loss does not depend on the drop). 0 = off.
    drop: float = 0.0
    #: gated mode: per-block gate init ~ N(gate_init_mean, gate_init_std).
    #: Both 0 (default) = the exact zero init above.
    gate_init_mean: float = 0.0
    gate_init_std: float = 0.0


@dataclass
class DepthTowerConfig:
    """Everything about the depth auxiliary branch that a config may want to
    move. See `qwen3vl_primitive.DepthTower` and
    `docs/primitive_depth_branch_design_20260914.md` for the design.

    Nothing here has a hidden always-on default at the POLICY level: a
    `Qwen3VLPrimitivePolicy` built without a `DepthTowerConfig` has no
    `depth_tower` attribute at all, so a checkpoint trained with it loads
    cleanly (via the existing `strict=False`) into a policy built without it
    -- which is how the branch stays training-only and inference never pays
    for it.
    """

    dim: int = 1024
    num_heads: int = 8
    mlp_intermediate: int = 2816
    layer_map: tuple = tuple(DEFAULT_DEPTH_LAYER_MAP)
    num_train_timesteps: int = 1000
    # (rows, cols) the depth target is pooled onto before supervision. Coarse
    # on purpose -- this is a training-only auxiliary regulariser, not a
    # shipped depth estimator, so patch-level supervision is enough and much
    # cheaper than full-resolution reconstruction.
    grid_hw: tuple = (15, 20)
    # Which camera(s) this tower is queried against. v1 is present-frame,
    # head camera only (see the design doc's staging plan); kept as a field
    # rather than a hardcoded string so a later future-frame or wrist-camera
    # variant is a config change, not a new class.
    camera: str = "head_camera"
    # "direct" regresses the standardised patch grid in one forward; "flow"
    # keeps the original flow-matching recipe.
    #
    # DIRECT IS THE DEFAULT, and the reason is measured, not stylistic. Under
    # flow matching the tower can recover the noise draw from its own noisy
    # input, so the residual is the depth error divided by sigma and the loss
    # is that squared -- and E[1/sigma^2] under the Beta(1.5, 1) timestep
    # schedule DIVERGES. Job 4266's logged term: median 0.0045, max 1.77
    # (394x), top 1% of steps carrying 59% of the total. At lambda 0.5 a
    # single spike is the size of the entire slot objective, and it lands on
    # the SHARED backbone. This branch is a representation regulariser, not a
    # generative model: there is nothing for it to be stochastic ABOUT, so
    # the noise schedule was pure gradient variance with no upside.
    objective: str = "direct"
    # Standardisation of the depth target, in metres: the tower is supervised
    # on (depth - mean) / std and un-standardises only in `sample_depth`, so
    # the loss is scale-free and `lambda_depth` means the same thing on a
    # different robot or camera. The defaults are MEASURED over 200 random
    # RoboTwin2.0-Depth head_camera frames; the trainer overwrites them from
    # whichever depth loader is actually in use and carries them in the
    # checkpoint as buffers, so validation cannot drift onto other stats.
    target_mean: float = 0.7330
    target_std: float = 0.1513


def _rope(x, cos, sin):
    """x [B, H, L, D] with cos/sin [B, L, R], R <= D.

    R < D is PARTIAL rotary (Qwen3.5: partial_rotary_factor 0.25, R = 64 of
    256): the first R dims rotate, the rest pass through -- the backbone's own
    `apply_rotary_pos_emb` convention.  Rotating all D with an R-wide cos/sin
    would not even broadcast; rotating a zero-padded cos would scale the pass
    dims by 0 and silently delete three quarters of every key.
    """
    r = cos.shape[-1]
    if r < x.shape[-1]:
        return torch.cat([_rope(x[..., :r], cos, sin), x[..., r:]], dim=-1)
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos.unsqueeze(1) + rot * sin.unsqueeze(1)


class LinKV(nn.Module):
    """K/V for a tower tap on a LINEAR-attention layer (TowerConfig.lin_kv).

    A Gated DeltaNet layer has no softmax K/V to read, so the policy owns a
    copy of a full-attention layer's k_proj / v_proj / k_norm and trains it:
    same output geometry (KV heads x head_dim) as the real taps, so the joint
    tower's blocks are identical for every tap.
    """

    def __init__(self, src_attn, head_dim: int):
        super().__init__()
        import copy
        self.hd = int(head_dim)
        self.k_proj = copy.deepcopy(src_attn.k_proj)
        self.v_proj = copy.deepcopy(src_attn.v_proj)
        kn = getattr(src_attn, "k_norm", None)
        self.k_norm = copy.deepcopy(kn) if kn is not None else None

    def forward(self, h):
        """h = the layer's input_layernorm(input hidden) [B, L, H] -> k, v [B, KV, L, hd] (k pre-RoPE)."""
        B, L, _ = h.shape
        k = self.k_proj(h).view(B, L, -1, self.hd)
        v = self.v_proj(h).view(B, L, -1, self.hd).transpose(1, 2)
        if self.k_norm is not None:
            k = self.k_norm(k)
        return k.transpose(1, 2), v


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep -> tower width. Qwen3-VL has no flow-matching
    modules of its own, so unlike the SenseNova path there is nothing
    pretrained to share here."""

    def __init__(self, dim: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.mlp = nn.Sequential(nn.Linear(self.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        half = self.freq_dim // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        a = t.float().unsqueeze(-1) * f.unsqueeze(0)
        return self.mlp(torch.cat([torch.cos(a), torch.sin(a)], dim=-1).to(self.mlp[0].weight.dtype))


class TowerBlock(nn.Module):
    """One narrow block: attention over [context K/V | own tokens], then SwiGLU.

    The context K/V come from the backbone and therefore fix ``head_dim`` and
    ``num_kv_heads``; only the residual width and the head count are free.
    """

    def __init__(self, dim, head_dim, num_heads, num_kv_heads, mlp_intermediate, eps=1e-6):
        super().__init__()
        self.h, self.hd, self.kv = int(num_heads), int(head_dim), int(num_kv_heads)
        self.rep = self.h // self.kv
        assert self.h % self.kv == 0, "num_heads must be a multiple of the backbone's KV heads"
        self.norm1 = nn.RMSNorm(dim, eps=eps) if hasattr(nn, "RMSNorm") else nn.LayerNorm(dim, eps=eps)
        self.norm2 = nn.RMSNorm(dim, eps=eps) if hasattr(nn, "RMSNorm") else nn.LayerNorm(dim, eps=eps)
        self.q_proj = nn.Linear(dim, self.h * self.hd, bias=False)
        self.k_proj = nn.Linear(dim, self.kv * self.hd, bias=False)
        self.v_proj = nn.Linear(dim, self.kv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.h * self.hd, dim, bias=False)
        self.gate = nn.Linear(dim, mlp_intermediate, bias=False)
        self.up = nn.Linear(dim, mlp_intermediate, bias=False)
        self.down = nn.Linear(mlp_intermediate, dim, bias=False)

    def forward(self, x, ctx_k, ctx_v, ctx_mask, slot_rope=None, geo=None):
        """`geo` = (k, v, out_proj, gate) of the geo stream for this block, or None."""
        B, L, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, L, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.kv, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.kv, self.hd).transpose(1, 2)
        if slot_rope is not None:
            # The context K already carries the backbone's mrope. For the dot
            # product to mean anything the slot queries must use the SAME
            # convention, which is why the cos/sin come from the backbone's own
            # rotary module rather than a second implementation here.
            cos_s, sin_s = slot_rope
            q = _rope(q, cos_s, sin_s)
            k = _rope(k, cos_s, sin_s)
        joint = geo is not None and geo[2] is None
        if joint:
            # Joint geo stream: VGGT's K/V sit in the SAME softmax as Qwen's
            # context, between it and the slots' own K/V.
            gk, gv, _, (branch, bi, keep) = geo
            n_geo = gk.shape[2]
            k = torch.cat([ctx_k, gk.to(ctx_k.dtype), k], dim=2)
            v = torch.cat([ctx_v, gv.to(ctx_v.dtype), v], dim=2)
            gm = keep.to(x.device)[:, None].expand(B, n_geo)
            ctx_mask = torch.cat([ctx_mask, gm], 1)
        else:
            k = torch.cat([ctx_k, k], dim=2)
            v = torch.cat([ctx_v, v], dim=2)
        k = k.repeat_interleave(self.rep, dim=1)
        v = v.repeat_interleave(self.rep, dim=1)
        # slots attend over everything: they are a SET, not a causal sequence.
        m = torch.cat([ctx_mask, torch.ones(B, L, dtype=torch.bool, device=x.device)], 1)
        if joint and branch.record_mass:
            with torch.no_grad():
                s = (q.float() @ k.float().transpose(-1, -2)) * (self.hd ** -0.5)
                s = s.masked_fill(~m[:, None, None, :], float("-inf")).softmax(-1)
                nc = ctx_k.shape[2]
                mass = s[..., nc:nc + n_geo].sum(-1).mean()
                if branch.last_mass is None or branch.last_mass.numel() != len(branch.k):
                    branch.last_mass = torch.zeros(len(branch.k), device=x.device)
                branch.last_mass[bi] = mass
        attn_mask = m[:, None, None, :].expand(B, 1, L, m.shape[1])
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        upd = self.o_proj(o.transpose(1, 2).reshape(B, L, self.h * self.hd))
        if geo is not None and not joint:
            # The geo stream: a SEPARATE softmax over VGGT's keys, not the
            # same softmax as Qwen's. Appending the keys to one softmax would
            # move attention mass off the Qwen context the moment they exist,
            # even with zeroed projections, so the untrained branch would not
            # be a no-op. Separate + a zero gate is exactly a no-op.
            gk, gv, g_out, g = geo
            gk = gk.to(q.dtype).repeat_interleave(self.rep, dim=1)
            gv = gv.to(q.dtype).repeat_interleave(self.rep, dim=1)
            og = F.scaled_dot_product_attention(q, gk, gv)
            upd = upd + g.to(upd.dtype) * g_out(og.transpose(1, 2).reshape(B, L, self.h * self.hd))
        x = x + upd
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class CrossBlock(nn.Module):
    """Design C cross block: slot queries over ONE backbone layer's K/V only.

    No own-token K/V (the slot-to-slot mixing is the neighbouring SelfBlock's
    job), so the softmax is over the prompt alone.  `head_dim` / `num_kv_heads`
    are the backbone layer's; `q_rope` = (cos, sin) [B, 1 or L, R] rotates the
    queries into the same frame as the context keys.
    """

    def __init__(self, dim, head_dim, num_heads, num_kv_heads, mlp_intermediate, eps=1e-6):
        super().__init__()
        self.h, self.hd, self.kv = int(num_heads), int(head_dim), int(num_kv_heads)
        self.rep = self.h // self.kv
        assert self.h % self.kv == 0, "num_heads must be a multiple of the backbone's KV heads"
        self.norm1 = nn.RMSNorm(dim, eps=eps)
        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.q_proj = nn.Linear(dim, self.h * self.hd, bias=False)
        self.o_proj = nn.Linear(self.h * self.hd, dim, bias=False)
        self.gate = nn.Linear(dim, mlp_intermediate, bias=False)
        self.up = nn.Linear(dim, mlp_intermediate, bias=False)
        self.down = nn.Linear(mlp_intermediate, dim, bias=False)

    def forward(self, x, ctx_k, ctx_v, ctx_mask, q_rope=None):
        B, L, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, L, self.h, self.hd).transpose(1, 2)
        if q_rope is not None:
            cos, sin = q_rope
            q = _rope(q, cos.expand(B, L, -1), sin.expand(B, L, -1))
        k = ctx_k.repeat_interleave(self.rep, dim=1)
        v = ctx_v.repeat_interleave(self.rep, dim=1)
        attn_mask = ctx_mask[:, None, None, :].expand(B, 1, L, ctx_mask.shape[1])
        o = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype), attn_mask=attn_mask)
        x = x + self.o_proj(o.transpose(1, 2).reshape(B, L, self.h * self.hd))
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class SelfBlock(nn.Module):
    """Design C self block: the slots attend among themselves -- a SET, so no
    mask and no RoPE (identity comes from SlotIO's type/position embeddings)."""

    def __init__(self, dim, num_heads, mlp_intermediate, eps=1e-6):
        super().__init__()
        self.h = int(num_heads)
        self.hd = int(dim) // self.h
        assert self.hd * self.h == int(dim), "SelfBlock: dim must be a multiple of num_heads"
        self.norm1 = nn.RMSNorm(dim, eps=eps)
        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, 3 * self.h * self.hd, bias=False)
        self.o_proj = nn.Linear(self.h * self.hd, dim, bias=False)
        self.gate = nn.Linear(dim, mlp_intermediate, bias=False)
        self.up = nn.Linear(dim, mlp_intermediate, bias=False)
        self.down = nn.Linear(mlp_intermediate, dim, bias=False)

    def forward(self, x):
        B, L, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, L, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        x = x + self.o_proj(o.transpose(1, 2).reshape(B, L, self.h * self.hd))
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class ActionTower(nn.Module):
    def __init__(self, cfg: TowerConfig, head_dim, num_kv_heads, backbone_hidden, eps=1e-6,
                 slot_dim: int = SLOT_DIM, n_slot_positions: int = 64, n_tracks: int = 2):
        """`slot_dim` is the WIDTH of one slot row, and the only thing the
        action-chunk ablations change about this module: a waypoint row is 9
        (dp3 + rot6d), a joint-chunk row is 7 (6 joints + gripper). Everything
        else -- the block stack, the timestep embedding, the query layout -- is
        identical, which is what makes the A/B measure the target rather than
        two different networks. See PrimitiveSpec.action_head."""
        super().__init__()
        self.cfg = cfg
        self.layer_map = list(cfg.layer_map)
        self.layout = str(getattr(cfg, "block_layout", "joint"))
        if self.layout == "joint":
            self.blocks = nn.ModuleList([
                TowerBlock(cfg.dim, head_dim, cfg.num_heads, num_kv_heads, cfg.mlp_intermediate, eps)
                for _ in self.layer_map])
        elif self.layout == "xs":
            # X(l0) S X(l1) S ... : even index = cross on layer_map[i // 2]
            blocks = []
            for _ in self.layer_map:
                blocks.append(CrossBlock(cfg.dim, head_dim, cfg.num_heads, num_kv_heads,
                                         cfg.mlp_intermediate, eps))
                blocks.append(SelfBlock(cfg.dim, cfg.num_heads, cfg.mlp_intermediate, eps))
            self.blocks = nn.ModuleList(blocks)
        else:
            raise ValueError("TowerConfig.block_layout must be 'joint' or 'xs', got %r" % self.layout)
        k_self = int(getattr(cfg, "self_every", 0) or 0)
        if k_self and self.layout != "joint":
            raise ValueError("TowerConfig.self_every is for the joint tower (xs already "
                             "interleaves self blocks)")
        self.mixers = nn.ModuleDict({
            str(i): SelfBlock(cfg.dim, cfg.num_heads, cfg.mlp_intermediate, eps)
            for i in range(len(self.layer_map)) if k_self and (i + 1) % k_self == 0})
        self.t_embed = TimestepEmbedder(cfg.dim)
        self.io = SlotIO(dim=cfg.dim, slot_dim=int(slot_dim), cond_dim=backbone_hidden,
                         n_positions=int(n_slot_positions), n_tracks=int(n_tracks))

    def forward(self, noisy_slots, slot_type, slot_mask, verb_hidden, timestep, ctx_kvs,
                ctx_mask, slot_rope=None, geo_ctx=None, geo_branch=None):
        """`geo_ctx` is `GeoBranch.context`'s per-block [(k, v)], `geo_branch`
        the branch holding the output projections and gates; both None = no
        geo stream."""
        x, shape = self.io.encode(noisy_slots, slot_type, verb_hidden, slot_mask)
        sigma = timestep.to(x.dtype) / float(self.cfg.num_train_timesteps)
        x = x + self.t_embed(1.0 - sigma).unsqueeze(1)
        if self.layout == "xs":
            # `slot_rope` here is the query-position rotary (TowerConfig.query_pos),
            # applied in every cross block; self blocks take none.
            if geo_ctx is not None:
                raise ValueError("the geo stream is not wired for the xs tower")
            for i, blk in enumerate(self.blocks):
                if i % 2 == 0:
                    k, v = ctx_kvs[self.layer_map[i // 2]]
                    x = blk(x, k, v, ctx_mask, slot_rope)
                else:
                    x = blk(x)
            return self.io.decode(x, shape)
        n_rope = (len(self.blocks) if int(self.cfg.rope_layers) < 0
                  else int(self.cfg.rope_layers))
        if (geo_ctx is None) != (geo_branch is None):
            raise ValueError("geo_ctx and geo_branch go together")
        keep = None
        if geo_ctx is not None and geo_branch.mode == "joint":
            # ONE per-sample draw for the whole tower pass (every block sees the
            # same samples with / without VGGT), passed as a tensor so an
            # activation-checkpoint recompute reuses it.
            Bq = noisy_slots.shape[0]
            keep = torch.ones(Bq, dtype=torch.bool, device=noisy_slots.device)
            if geo_branch.training and geo_branch.drop > 0:
                keep = torch.rand(Bq, device=noisy_slots.device) >= geo_branch.drop
            if geo_branch.mask_keys:
                keep = torch.zeros_like(keep)
        for i, (blk, idx) in enumerate(zip(self.blocks, self.layer_map)):
            k, v = ctx_kvs[idx]
            geo = None
            if geo_ctx is not None and geo_branch.mode == "joint":
                # (k, v, None, (branch, block, keep)): no out-proj / gate marks
                # the joint path; the branch carries the mass recorder.
                geo = (geo_ctx[i][0], geo_ctx[i][1], None, (geo_branch, i, keep))
            elif geo_ctx is not None:
                geo = (geo_ctx[i][0], geo_ctx[i][1], geo_branch.out[i], geo_branch.gate[i])
            # `None` past the cut is not a special case: it IS the unanchored
            # path those blocks would take with no anchor at all.
            x = blk(x, k, v, ctx_mask, slot_rope if i < n_rope else None, geo)
            if str(i) in self.mixers:
                x = self.mixers[str(i)](x)
        return self.io.decode(x, shape)


class GeoBranch(nn.Module):
    """The TRAINABLE half of the geo stream (see GeoStreamConfig).

    Per tower block: K and V projections from VGGT's 2048-d tokens to the
    backbone's KV width (so the block's own query heads attend over them with
    no new query), an output projection to the tower width, and a scalar gate
    initialised to 0. The VGGT tokens are parameter-free LayerNormed first:
    VGGT's residual stream is not normalised, and a projection learning to
    undo a few huge channels is the problem AlignHead's BatchNorm was for.

    The keys are rotated with the rotary position of the Qwen image token in
    the same grid cell -- the head view's 15x20 VGGT grid IS its merged Qwen
    grid -- so a slot query's position relation to a VGGT key is the one it has
    to the Qwen key at that pixel, with no second position scheme.
    """

    def __init__(self, cfg: GeoStreamConfig, n_blocks: int, tower_dim: int,
                 head_dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        self.cfg = cfg
        self.hd, self.kv = int(head_dim), int(num_kv_heads)
        nv = len(cfg.vggt_layers)
        if nv == 0:
            raise ValueError("GeoStreamConfig.vggt_layers is empty")
        #: which VGGT layer each tower block reads
        self.block_layer = [int(cfg.vggt_layers[min(i * nv // n_blocks, nv - 1)])
                            for i in range(n_blocks)]
        fd = int(cfg.feat_dim)
        self.mode = str(getattr(cfg, "mode", "gated"))
        if self.mode not in ("gated", "joint"):
            raise ValueError("GeoStreamConfig.mode must be 'gated' or 'joint', got %r" % self.mode)
        self.k = nn.ModuleList([nn.Linear(fd, self.kv * self.hd, bias=False)
                                for _ in range(n_blocks)])
        self.v = nn.ModuleList([nn.Linear(fd, self.kv * self.hd, bias=False)
                                for _ in range(n_blocks)])
        # Joint mode builds neither: the block's own o_proj carries VGGT's
        # share, and a parameter that never gets a gradient is a hard error
        # under DDP / ZeRO.
        self.out = None
        self.gate = None
        if self.mode == "gated":
            self.out = nn.ModuleList([nn.Linear(int(num_heads) * self.hd, int(tower_dim), bias=False)
                                      for _ in range(n_blocks)])
            #: kept fp32 by the policy (see `Qwen3VLPrimitivePolicy.__init__`)
            self.gate = nn.Parameter(torch.zeros(n_blocks))
            gm = float(getattr(cfg, "gate_init_mean", 0.0) or 0.0)
            gs = float(getattr(cfg, "gate_init_std", 0.0) or 0.0)
            if gm or gs:
                # Opt-in random gate init (G2 run 1: N(0.01, small)). A fixed
                # generator, so every rank builds the same values even before
                # the engine's parameter broadcast.
                g = torch.Generator().manual_seed(0x6E0)
                with torch.no_grad():
                    self.gate.copy_(gm + gs * torch.randn(n_blocks, generator=g))
        #: joint-mode ABLATION switch (deploy: IW_GEO_MASK=1): mask every VGGT
        #: key so the softmax renormalises onto Qwen + slots. Not an exact
        #: removal -- the tower never trained without those keys.
        self.mask_keys = False
        #: joint mode: record each block's attention mass on VGGT keys
        #: (no-grad side computation) into `last_mass`, a [n_blocks] tensor.
        self.record_mass = False
        self.last_mass = None
        #: per-sample VGGT-token drop probability in training (joint only)
        self.drop = float(getattr(cfg, "drop", 0.0) or 0.0)
        if self.drop and self.mode != "joint":
            raise ValueError("GeoStreamConfig.drop needs mode='joint'")
        #: deploy switch (IW_GEO_DROP=1): never run VGGT; the tower runs with
        #: no geo keys, which equals all-masked in joint mode
        self.skip = False

    def context(self, feats, cos, sin):
        """`feats` {layer: [B, N, feat_dim]}, `cos`/`sin` [B, N, head_dim] -> [(k, v)]."""
        normed = {}
        out = []
        dt = self.k[0].weight.dtype
        for i, layer in enumerate(self.block_layer):
            if layer not in feats:
                raise KeyError("the geo encoder returned no VGGT layer %d (got %s)"
                               % (layer, sorted(feats)))
            if layer not in normed:
                f = feats[layer].float()
                normed[layer] = F.layer_norm(f, (f.shape[-1],)).to(dt)
            x = normed[layer]
            B, N, _ = x.shape
            k = self.k[i](x).view(B, N, self.kv, self.hd).transpose(1, 2)
            v = self.v[i](x).view(B, N, self.kv, self.hd).transpose(1, 2)
            out.append((_rope(k, cos.to(k.dtype), sin.to(k.dtype)), v))
        return out



class DepthTower(nn.Module):
    """Present-frame depth reconstruction: a training-only auxiliary branch.

    Structurally a sibling of `ActionTower` -- same `TowerBlock` stack,
    attends over the backbone's own per-layer K/V -- with two differences:
    the query set is `DepthIO`'s fixed patch grid instead of a typed slot
    list, and there is no verb-hidden conditioning (a depth patch does not
    belong to a primitive the way a waypoint slot does).  See `DepthIO` for
    why the queries use learned 2D positions rather than the backbone's RoPE.

    Never called from `Qwen3VLPrimitivePolicy.forward` or from `denoise` --
    only from `depth_denoise`, which nothing on the execution path calls.
    That is what makes it safe to construct only when a `DepthTowerConfig` is
    passed in: a deploy-time policy simply never has this attribute, and a
    checkpoint's `depth_tower.*` weights are ignored by the existing
    `load_state_dict(..., strict=False)` in `deploy_policy.py` with no code
    change needed there.
    """

    def __init__(self, cfg: DepthTowerConfig, head_dim, num_kv_heads, backbone_hidden, eps=1e-6):
        super().__init__()
        self.cfg = cfg
        self.direct = str(cfg.objective) == "direct"
        self.layer_map = list(cfg.layer_map)
        self.blocks = nn.ModuleList([
            TowerBlock(cfg.dim, head_dim, cfg.num_heads, num_kv_heads, cfg.mlp_intermediate, eps)
            for _ in self.layer_map])
        # Built only for the flow objective: a direct regressor has no
        # timestep to embed, and a module whose parameters never receive a
        # gradient is a hard error under DDP and ZeRO, not a silent waste.
        self.t_embed = None if self.direct else TimestepEmbedder(cfg.dim)
        self.io = DepthIO(dim=cfg.dim, grid_hw=cfg.grid_hw, direct=self.direct)
        # Buffers rather than config reads: the two numbers that define the
        # target's units must travel WITH the weights, or a later validation
        # run silently scores the tower against a different standardisation.
        self.register_buffer("target_mean", torch.tensor(float(cfg.target_mean)))
        self.register_buffer("target_std", torch.tensor(float(cfg.target_std)))

    def standardise(self, depth_m):
        """metres [B, Hp, Wp] -> the units the tower is supervised in."""
        return (depth_m.float() - self.target_mean) / self.target_std.clamp_min(1e-6)

    def to_metres(self, standardised):
        return standardised.float() * self.target_std + self.target_mean

    def forward(self, ctx_kvs, ctx_mask, *, noisy_depth=None, timestep=None,
                batch_size=None, device=None):
        """-> [B, Hp, Wp] in STANDARDISED units.

        Direct: the standardised depth itself, from `batch_size` positional
        queries. Flow: the velocity, from the `noisy_depth` grid at
        `timestep`.
        """
        if self.direct:
            x = self.io.encode(batch_size=batch_size, device=device)
        else:
            x = self.io.encode(noisy_depth)
            sigma = timestep.to(x.dtype) / float(self.cfg.num_train_timesteps)
            x = x + self.t_embed(1.0 - sigma).unsqueeze(1)
        for blk, idx in zip(self.blocks, self.layer_map):
            k, v = ctx_kvs[idx]
            x = blk(x, k, v, ctx_mask, slot_rope=None)
        return self.io.decode(x)


class ProprioEncoder(nn.Module):
    """Per-arm state -> one token each, spliced into the prompt.

    Into the PROMPT rather than only into the tower, because both halves need
    it: the verb head has to know whether the gripper is holding something
    (GRASP vs PLACE is decided by exactly that), and the tower has to know where
    the end effector is (a waypoint's `dp` is literally anchor_3D minus the
    current TCP -- without proprio the model would have to estimate its own end
    effector's 3D position from pixels to centimetre precision, i.e. learn FK
    from images).

    The feature vector carries NO joint angles: see control/proprio.py. The
    output is already morphology-free, and conditioning the input on a specific
    arm's joint vector would leak that property straight back out. The
    action-chunk ablations are the documented exception -- their output is a
    joint vector already -- and they widen `in_dim` to 16 rather than changing
    anything here.
    """

    def __init__(self, hidden: int, in_dim: int = PROPRIO_DIM_PER_ARM, n_arms: int = 2):
        super().__init__()
        self.n_arms = int(n_arms)
        self.mlp = nn.Sequential(
            nn.Linear(int(in_dim), hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.arm_emb = nn.Embedding(self.n_arms, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, proprio):
        """proprio [B, n_arms, in_dim] -> tokens [B, n_arms, hidden]."""
        x = self.mlp(proprio)
        arm = torch.arange(self.n_arms, device=proprio.device).view(1, -1)
        return self.norm(x + self.arm_emb(arm))


class AnchorHead(nn.Module):
    """Verb hidden -> (u/W, v/H, height).

    Separate from the verb head so the anchor can be predicted BEFORE the tower
    runs: at training the ground-truth anchor is available to place the slot
    RoPE, at inference there is none until it has been predicted.  That
    chicken-and-egg is why the forward is two-stage rather than one.

    u and v are sigmoid-bounded to the frame; height is left unbounded because
    it is metres in the world frame and clamping it would quietly cap how high
    the policy can reach.
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(int(hidden))
        self.uv = nn.Linear(int(hidden), 2)
        self.h = nn.Linear(int(hidden), 1)

    def forward(self, hidden):
        x = self.norm(hidden)
        return torch.cat([torch.sigmoid(self.uv(x)), self.h(x)], dim=-1)


class AnchorBinHead(nn.Module):
    """Verb hidden -> a distribution over the head view's MERGED PATCH CELLS.

    Why discrete, and why exactly this grid: `anchor_rope` -- the only consumer
    of the anchor inside the model -- immediately quantises the continuous
    anchor onto the merged patch grid before using it.  So the quantity that is
    actually USED is a cell index, while `AnchorHead` is trained on a proxy
    (Huber on continuous u/W, v/H) whose output is then discarded to an integer
    at the point of use.  This head is trained on the used quantity directly.

    The second reason is multimodality, and it is a HYPOTHESIS here, not a
    finding: a single-point regressor converges to the conditional mean, which
    for "which of these two blocks" lands between them.  The measured fat tail
    on waypoint terminals (p90/p50 2.55 for MOVE, 3.58 for GRASP, against ~1.9
    for a unimodal residual) has that shape -- but it was measured on
    WAYPOINTS, not on anchors, because `--lambda-anchor` has been 0 in every
    run to date.  Training both heads together is what turns this into a
    measurement; see `12_train_primitive_ddp.py`'s `[val] anc` field.

    Off-frame anchors (12% of all, 40% of `retreat`) are CLAMPED to the border
    cell rather than given a class of their own: a border cell is exactly the
    "the target is that way" that an off-image anchor means, and it keeps the
    rope defined for every slot instead of needing a second code path for a
    class with no pixel.  Nothing is lost from the run -- `AnchorHead` still
    supervises the true extrapolated coordinate, so "how far outside" is still
    measured, just not by this head.
    """

    def __init__(self, hidden: int, grid_hw=(15, 20)):
        super().__init__()
        self.gh, self.gw = int(grid_hw[0]), int(grid_hw[1])
        self.norm = nn.LayerNorm(int(hidden))
        self.cell = nn.Linear(int(hidden), self.gh * self.gw)

    def forward(self, hidden):
        return self.cell(self.norm(hidden))


class SlotQueryHead(nn.Module):
    """Final hidden -> slot rows, one MLP per query position.

    The WHOLE decoder of the slotq variant.  No cross-slot mixing here: the
    queries already mixed inside the backbone's own attention (they are
    in-sequence), so the readout's only job is the width change.  Output layer
    zero-initialised, SlotIO's convention -- the model starts by predicting
    the normalisation zero, and a smoke loss must not read that as a dead head.
    """

    def __init__(self, hidden: int, head_hidden: int, slot_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(int(hidden))
        self.mlp = nn.Sequential(
            nn.Linear(int(hidden), int(head_hidden)), nn.GELU(),
            nn.Linear(int(head_hidden), int(slot_dim)))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, hidden):
        """[..., hidden] -> [..., slot_dim]."""
        lead = hidden.shape[:-1]
        out = self.mlp(self.norm(hidden.reshape(-1, hidden.shape[-1])))
        return out.reshape(*lead, out.shape[-1])


class Qwen3VLPrimitivePolicy(nn.Module):
    """The v1 model: Qwen3-VL + verb head + action tower."""

    def __init__(self, lm, tower_cfg: TowerConfig | None = None, n_verbs=VERB_ID_SPACE, n_until=16,
                 distill_cfg: DistillConfig | None = None,
                 depth_tower_cfg: DepthTowerConfig | None = None,
                 slot_dim: int = SLOT_DIM, proprio_dim: int = PROPRIO_DIM_PER_ARM,
                 n_slot_positions: int = 64, anchor_grid_hw=(15, 20),
                 geo_cfg: GeoStreamConfig | None = None, n_latent: int = 0,
                 align_cfg=None, n_tracks: int = 2,
                 slotq_cfg: SlotQueryConfig | None = None):
        """`n_tracks` (PrimitiveSpec.n_tracks): parallel tracks per element. 2 = the arms (every
        existing checkpoint); 3 adds the waist track -- a third proprio token, a third SlotIO track
        embedding, and a fixed per-track verb-legality mask on the verb logits (v10 spec 10.1b).

        `align_cfg` (align_queries.AlignQueryConfig) adds LingBot-VLA 2.0's 16
        align query tokens, reserved right before the latent/verb block and
        written at train AND deploy, plus their training-only heads. None =
        absent (docs/align_query_port_20261014_zh.md).

        `n_latent` > 0 adds the latent-CoT query table (latent_cot.py):
        n_latent reserved positions right before the verb block, written with
        learnable embeddings at train AND deploy. 0 = absent, like the other
        optional branches.

        `geo_cfg` adds the VGGT geo stream (GeoStreamConfig); None = absent,
        not disabled, like the depth and distillation branches.

        `slot_dim` / `proprio_dim` exist for the action-chunk ablations and
        default to the shipped policy's own numbers, so every existing call site
        and every existing checkpoint is unaffected. They are recorded in the
        checkpoint via `spec`, and the deploy side rebuilds from that rather
        than from a flag that could disagree with the weights.

        `anchor_grid_hw` is the head view's MERGED patch grid, i.e. the class
        space of `AnchorBinHead`. (15, 20) is 480x640 at Qwen3-VL's 16-px patch
        and merge 2; it is asserted against the processor's own
        `image_grid_thw` at the first forward rather than trusted, because a
        head view resized anywhere in the data pipeline would otherwise shift
        every cell index with nothing failing.

        `depth_tower_cfg=None` (the default) builds NO depth branch at all --
        not a disabled one, an absent one.  `self.depth_tower` then does not
        exist as an attribute, so a deploy-time policy (which never passes
        this argument) has no depth-related parameters, no depth-related
        compute, and no dependency on depth data.  Passing a config is the
        only way to opt in; see DepthTowerConfig and
        docs/primitive_depth_branch_design_20260914.md.
        """
        super().__init__()
        self.lm = lm
        text_cfg = getattr(lm.config, "text_config", lm.config)
        hidden = int(text_cfg.hidden_size)
        head_dim = int(getattr(text_cfg, "head_dim", hidden // text_cfg.num_attention_heads))
        n_layers = int(text_cfg.num_hidden_layers)
        cfg = tower_cfg or TowerConfig()
        # context_kv's head-dim fallback used to read `self.tower.blocks[0].hd`;
        # with slotq there is no tower, so hold the number here instead.
        self._attn_head_dim = head_dim
        self.slotq_cfg = slotq_cfg
        self.slotq_embed = None
        self.slotq_head = None
        self.slotq_shape = None
        # Adapters for the linear-attention taps (empty = no parameters, so every
        # existing checkpoint's state dict is unchanged).
        self.lin_kv = nn.ModuleDict()
        if slotq_cfg is not None:
            if tower_cfg is not None:
                raise ValueError("SlotQueryConfig REPLACES the action tower; pass tower_cfg=None")
            if geo_cfg is not None:
                raise ValueError("the geo stream feeds the tower's blocks; it cannot "
                                 "be combined with slotq")
            if cfg.anchor_bin:
                raise ValueError("TowerConfig.anchor_bin is a tower option; the slotq "
                                 "variant runs without it")
            N, A, S = int(slotq_cfg.n_elements), int(n_tracks), int(slotq_cfg.n_slots)
            if min(N, A, S) < 1:
                raise ValueError("SlotQueryConfig needs n_elements/n_slots >= 1 "
                                 "(build_policy fills them from the spec)")
            self.slotq_shape = (N, A, S)
            self.slotq_embed = nn.Embedding(N * A * S, hidden)
            nn.init.normal_(self.slotq_embed.weight, std=0.02)
            self.slotq_head = SlotQueryHead(hidden, int(slotq_cfg.head_hidden),
                                            int(slot_dim))
            # ABSENT, not disabled (the depth branch's rule): every tower reader
            # on the encode/denoise path is guarded on None, and a slotq
            # checkpoint cannot load into a tower policy (or vice versa) -- the
            # keys do not overlap.
            self.tower = None
        else:
            bad = [i for i in cfg.layer_map if not 0 <= i < n_layers]
            if bad:
                raise ValueError(f"layer_map entries {bad} outside [0, {n_layers}) for this backbone")
            # A tap on a linear-attention layer has no K/V to read (Qwen3.5's Gated
            # DeltaNet): `context_kv` would find no `self_attn` there.  Say so
            # here, at build time, rather than in the first forward.
            full = set(full_attention_layers(text_cfg))
            lin = [i for i in cfg.layer_map if i not in full]
            lin_kv = bool(getattr(cfg, "lin_kv", False))
            if lin and not lin_kv:
                raise ValueError(f"layer_map entries {lin} are linear-attention layers of this "
                                 f"backbone; tap only its full-attention layers {sorted(full)} "
                                 f"(or set TowerConfig.lin_kv)")
            if lin_kv and str(getattr(cfg, "block_layout", "joint")) != "joint":
                raise ValueError("TowerConfig.lin_kv is for the joint tower")
            if str(getattr(cfg, "block_layout", "joint")) == "xs" and geo_cfg is not None:
                raise ValueError("the geo stream is not wired for the xs tower")
            if lin:
                layers = self._decoder_layers()
                fl = sorted(full)
                for i in lin:
                    above = [j for j in fl if j > i]
                    src = above[0] if above else fl[-1]
                    sa = layers[src].self_attn
                    self.lin_kv[str(i)] = LinKV(sa, int(getattr(sa, "head_dim", head_dim)))
            self.tower = ActionTower(cfg, head_dim, int(text_cfg.num_key_value_heads), hidden,
                                     eps=float(getattr(text_cfg, "rms_norm_eps", 1e-6)),
                                     slot_dim=int(slot_dim),
                                     n_slot_positions=int(n_slot_positions),
                                     n_tracks=int(n_tracks))
        self.n_tracks = int(n_tracks)
        if self.n_tracks > 2:
            from ...datasets.lerobot.primitive_action import track_verb_mask
            m = torch.as_tensor(track_verb_mask(self.n_tracks))[:, :int(n_verbs)]
            # A non-persistent buffer: rebuilt from the vocabulary, never read from a checkpoint.
            self.register_buffer("track_verb_illegal", ~m, persistent=False)
        else:
            self.track_verb_illegal = None
        # Same contract as `depth_tower`: absent, not disabled, when no config
        # is given, so a checkpoint trained with it loads into a policy built
        # without it and inference never pays for the head.
        self.distill_cfg = distill_cfg
        self.distill_head = None
        self.align_head = None
        if distill_cfg is not None:
            n_hs = n_layers + 1
            if not -n_hs <= int(distill_cfg.layer) < n_hs:
                raise ValueError("DistillConfig.layer %d outside the %d hidden states"
                                 % (distill_cfg.layer, n_hs))
            if distill_cfg.recipe == "gw":
                if int(distill_cfg.views) != 1:
                    raise ValueError("the gw recipe supervises the head view only")
                self.distill_head = DistillHead(
                    hidden, sem_dim=distill_cfg.sem_dim, hidden=distill_cfg.hidden)
            elif distill_cfg.recipe == "sf":
                self.align_head = AlignHead(hidden, out_dim=distill_cfg.align_dim,
                                            hidden=distill_cfg.align_hidden)
            else:
                raise ValueError("unknown DistillConfig.recipe %r" % distill_cfg.recipe)
        # The geo stream's trainable half. Unlike the distillation heads it IS
        # on the execution path, so a checkpoint trained with it must be
        # rebuilt with it -- the deploy side reads `geo_stream` off the
        # checkpoint's args. The frozen VGGT is attached separately
        # (`attach_geo_encoder`) and never enters the state dict.
        self.geo_cfg = geo_cfg
        self.geo = None
        if geo_cfg is not None:
            self.geo = GeoBranch(geo_cfg, n_blocks=len(cfg.layer_map), tower_dim=cfg.dim,
                                 head_dim=head_dim, num_heads=cfg.num_heads,
                                 num_kv_heads=int(text_cfg.num_key_value_heads))
        object.__setattr__(self, "geo_encoder", None)
        self.depth_tower = None
        if depth_tower_cfg is not None:
            dbad = [i for i in depth_tower_cfg.layer_map if not 0 <= i < n_layers]
            if dbad:
                raise ValueError(
                    f"depth_tower_cfg.layer_map entries {dbad} outside [0, {n_layers}) "
                    "for this backbone")
            self.depth_tower = DepthTower(
                depth_tower_cfg, head_dim, int(text_cfg.num_key_value_heads), hidden,
                eps=float(getattr(text_cfg, "rms_norm_eps", 1e-6)))
        self.slot_dim = int(slot_dim)
        self.proprio_dim = int(proprio_dim)
        self.verb_head = VerbHead(hidden, n_verbs=n_verbs, n_until=n_until)
        self.anchor_head = AnchorHead(hidden)
        # Built from the CONFIG, which every rank shares, never from a per-batch
        # condition: a head whose parameters leave the autograd graph on some
        # ranks and not others deadlocks NCCL.  When it is built its loss is
        # computed on every batch, weight or no weight (see
        # primitive_train_step); when it is not, nothing references it.
        self.anchor_bin_head = (AnchorBinHead(hidden, grid_hw=anchor_grid_hw)
                                if cfg.anchor_bin else None)
        self.proprio_encoder = ProprioEncoder(hidden, in_dim=self.proprio_dim,
                                              n_arms=int(n_tracks))
        # How long ago each recent frame was taken, added to that frame's own
        # token span.  Nothing in the token stream otherwise says it: the
        # processor puts every image on the same positional footing, so a model
        # left to infer the gap from token ORDER would be told it is constant.
        # Velocity is displacement over dt, so that is not noise, it is an
        # unrecoverable quantity.  Index 0 means "no frame here".
        self.dt_embed = nn.Embedding(64, hidden)
        nn.init.zeros_(self.dt_embed.weight)
        # The verb symbols the prompt feeds back autoregressively.  OURS, not the
        # LM's vocabulary: nothing reads a verb through the LM head (the verb
        # prediction is `VerbHead` on the hidden state), so putting them in the
        # vocabulary only made the 311M embedding table trainable for the sake of
        # a dozen vectors.  `n_verbs + 1` because the last row is BOP, the "no
        # verb decoded yet" symbol; the id space is reserved, so adding a verb
        # later changes no tensor shape.
        self.verb_embed = nn.Embedding(n_verbs + 1, hidden)
        nn.init.normal_(self.verb_embed.weight, std=0.02)
        # Latent CoT queries: [z_A | z_B], seeded from key-name word embeddings
        # by init_latent_embeddings(). Absent (None) when n_latent == 0.
        self.n_latent = int(n_latent)
        self.latent_embed = None
        self.latent_split = (0, 0)
        if self.n_latent:
            from ...datasets.lerobot.latent_cot import latent_groups
            self.latent_split = latent_groups(self.n_latent)
            self.latent_embed = nn.Embedding(self.n_latent, hidden)
            nn.init.normal_(self.latent_embed.weight, std=0.02)
        # LingBot align queries: absent (None, n_align 0) unless configured.
        self.align_cfg = align_cfg
        self.align_q = None
        self.n_align = 0
        if align_cfg is not None:
            from .align_queries import AlignQueries
            self.align_q = AlignQueries(align_cfg, hidden)
            self.n_align = int(align_cfg.n_tokens)
        # The continuous half's exploration scale. Unused by the flow objective;
        # it is what makes `--slot-objective gauss` an actual POLICY (closed-form
        # log pi) rather than only a regressor, and it costs 8 x 9 parameters.
        self.slot_gauss = SlotGaussian(slot_dim=int(slot_dim))
        self.n_layers = n_layers
        # Qwen3-VL's config declares bfloat16, so a freshly built fp32 head
        # meets a bf16 hidden state and dies inside the first Linear. Match the
        # backbone rather than casting at every call site.
        self.to(self.backbone_dtype)
        # ...but NOT the log-sigma. It sits near -1.0, where bf16's 8 mantissa
        # bits give a resolution of ~0.004, so an AdamW step of 1e-4 rounds
        # straight back to where it started and sigma NEVER MOVES -- silently,
        # because the mean keeps learning and the loss keeps falling. Measured:
        # it stayed at exactly its 0.367 init for 300 steps.
        self.slot_gauss.float()
        # The geo gates too: they start at exactly 0 and every update they get
        # is ~lr, so in bf16 they would stall wherever the resolution passes
        # the step size -- the log-sigma failure again, on the one number
        # that says whether the stream is used.
        if self.geo is not None and self.geo.gate is not None:
            self.geo.gate.data = self.geo.gate.data.float()

    def attach_geo_encoder(self, encoder):
        """Hold the frozen VGGT BESIDE the policy: a plain attribute, so it is
        not a submodule -- not in `parameters()`, the optimiser, DDP's buckets,
        `state_dict()` or `.to()`. It manages its own device.

        With `geo_cfg.train_vggt` it is registered as the submodule
        `geo_encoder` instead: trained, checkpointed, and restored by
        `load_state_dict` -- so it must be attached BEFORE loading a checkpoint."""
        if self.geo is None:
            raise RuntimeError("attach_geo_encoder() on a policy built without geo_cfg")
        if bool(getattr(self.geo_cfg, "train_vggt", False)):
            if not getattr(encoder, "trainable", False):
                raise ValueError("geo_cfg.train_vggt but the encoder is frozen; build it "
                                 "with GeoEncoder(..., trainable=True)")
            self.__dict__.pop("geo_encoder", None)
            nn.Module.__setattr__(self, "geo_encoder", encoder)
        else:
            if getattr(encoder, "trainable", False):
                raise ValueError("a trainable GeoEncoder on a policy whose geo_cfg is "
                                 "frozen would train weights no checkpoint keeps")
            object.__setattr__(self, "geo_encoder", encoder)
        return encoder

    @staticmethod
    def geo_text_tokens(last, attention_mask, visual_pos_masks, verb_hidden):
        """The text VGGT reads: ([B, T, H], mask [B, T]).

        Instruction = every valid prompt token before the sample's first image
        token (the chat template's text + the task string), from `last` -- the
        backbone's final hidden states, which at deploy are the PREFIX pass's
        `last_hidden_state` (causal, so the same numbers). Then element 0's
        verb tokens, one per arm (`verb_hidden[:, 0]`). Same rule on both paths."""
        B, L, H = last.shape
        if visual_pos_masks is None:
            raise ValueError("geo text needs visual_pos_masks to find the instruction")
        vpm = visual_pos_masks[:, :L].bool()
        if not bool(vpm.any(1).all()):
            raise ValueError("a sample has no image token: cannot cut its instruction")
        first = vpm.float().argmax(1)                                   # [B]
        n = int(first.max())
        ar = torch.arange(n, device=last.device)
        tmask = ar[None] < first[:, None]
        if attention_mask is not None:
            tmask = tmask & attention_mask[:, :n].bool()
        instr = last[:, :n]
        vt = verb_hidden[:, 0].to(instr.dtype)                          # [B, 2, H]
        tok = torch.cat([instr, vt], 1)
        m = torch.cat([tmask, torch.ones(B, vt.shape[1], dtype=torch.bool,
                                         device=last.device)], 1)
        return tok, m

    def geo_context(self, geo_views01, cos, sin, visual_pos_masks, image_grid_thw, merge,
                    text=None, text_mask=None):
        """Per-block geo K/V for the tower, or None when the policy has no geo stream.

        RAISES rather than skipping when the stream exists but an input is
        missing: a skipped stream is a policy running without it, and with
        the gate trained the only symptom would be worse numbers.
        """
        if self.geo is None:
            return None
        from .geo_encoder import view_token_index
        if geo_views01 is None:
            raise ValueError("this policy has a geo stream but was given no geo_views01 "
                             "(the current camera views, [B, V, 3, H, W] in [0, 1])")
        if self.geo_encoder is None:
            raise RuntimeError("this policy has a geo stream but no encoder attached; "
                               "call attach_geo_encoder(GeoEncoder(...))")
        idx, grids = view_token_index(visual_pos_masks, image_grid_thw,
                                      int(self.geo_cfg.views), int(merge or 2))
        if geo_views01.shape[1] != len(grids):
            raise ValueError("%d geo views for %d configured" % (geo_views01.shape[1],
                                                                 len(grids)))
        if bool(getattr(self.geo_cfg, "text_blocks", ())) != (text is not None):
            raise ValueError("geo_cfg.text_blocks=%s but the geo context was %s text"
                             % (list(getattr(self.geo_cfg, "text_blocks", ())),
                                "given" if text is not None else "not given"))
        feats = (self.geo_encoder(geo_views01, grids, text=text, text_mask=text_mask)
                 if text is not None else self.geo_encoder(geo_views01, grids))
        dev = cos.device
        feats = {k: v.to(dev) for k, v in feats.items()}
        idx = idx.to(dev)
        gi = idx.unsqueeze(-1).expand(-1, -1, cos.shape[-1])
        return self.geo.context(feats, cos.gather(1, gi), sin.gather(1, gi))

    @property
    def backbone_dtype(self):
        for p in self.lm.parameters():
            if p.is_floating_point():
                return p.dtype
        return torch.float32

    # -- context K/V ----------------------------------------------------------
    def context_kv(self, hidden_states, position_embeddings, layers_needed):
        """Recompute each needed layer's K/V from its own input hidden state.

        `hidden_states[i]` is the INPUT to decoder layer i, so applying layer
        i's own input_layernorm / k_proj / v_proj / k_norm / RoPE reproduces
        exactly the K/V that layer computes.
        """
        cos, sin = position_embeddings
        layers = self._decoder_layers()
        out = {}
        for i in sorted(set(int(x) for x in layers_needed)):
            layer = layers[i]
            if str(i) in self.lin_kv:
                out[i] = self.lin_context(i, hidden_states[i], cos, sin)
                continue
            attn = layer.self_attn
            h = layer.input_layernorm(hidden_states[i])
            B, L, _ = h.shape
            # The LAYER's head_dim (Qwen3.5: 256), not a tower block's: the xs
            # tower's self blocks have their own, unrelated width.
            hd = int(getattr(attn, "head_dim", 0) or self._attn_head_dim)
            k = attn.k_proj(h).view(B, L, -1, hd)
            v = attn.v_proj(h).view(B, L, -1, hd).transpose(1, 2)
            if hasattr(attn, "k_norm") and attn.k_norm is not None:
                k = attn.k_norm(k)
            k = k.transpose(1, 2)
            out[i] = (_rope(k, cos, sin), v)
        return out

    def lin_context(self, i, layer_input, cos, sin):
        """(k, v) of a linear-attention tap `i` from that layer's INPUT hidden
        state -- the one rule shared by training (`context_kv`) and the cached
        deploy decode (`primitive_infer`)."""
        layer = self._decoder_layers()[int(i)]
        k, v = self.lin_kv[str(int(i))](layer.input_layernorm(layer_input))
        return _rope(k, cos, sin), v

    def _add_recent_dt(self, emb, spans, dt_index, valid=None):
        """Add each recent frame's dt embedding to ITS OWN token span.

        `spans` is either a list of (start, end) shared by the whole batch, or a
        bool mask [B, n_recent, L].  The mask form exists because a batch of
        real prompts does NOT share one layout: the instruction is a different
        number of tokens per task, so every sample's images sit somewhere else.
        A shared span list applied to such a batch would put each sample's dt on
        a neighbour's pixels.

        An invalid slot (nothing that far back in the episode) contributes
        nothing -- it is multiplied out rather than branched around, so every
        rank runs the same graph whatever the episode boundary happens to be.
        """
        if dt_index is None or spans is None or (not torch.is_tensor(spans) and not spans):
            return emb
        dt = dt_index.to(emb.device)
        if dt.dim() == 1:
            dt = dt.unsqueeze(0)
        v = (valid.to(emb.device) if valid is not None else torch.ones_like(dt, dtype=torch.bool))
        if v.dim() == 1:
            v = v.unsqueeze(0)
        e = self.dt_embed(dt.clamp(0, self.dt_embed.num_embeddings - 1))   # [B, n, H]
        e = e * v.to(e.dtype).unsqueeze(-1)
        if torch.is_tensor(spans):
            m = spans.to(emb.device).to(e.dtype)                           # [B, n, L]
            return emb + torch.einsum("bnl,bnh->blh", m, e).to(emb.dtype)
        for k, (a, b) in enumerate(spans):
            if k >= dt.shape[1]:
                break
            emb[:, a:b] = emb[:, a:b] + e[:, k].unsqueeze(1).to(emb.dtype)
        return emb

    # -- prompt assembly ------------------------------------------------------
    def _vl_model(self):
        """The Qwen3VLModel, when this backbone is one.  None otherwise.

        `get_rope_index` is NOT required: GroundingPI (Qwen3 text + MoonViT) has
        plain 1-D RoPE and no such method, and without it this returned None and
        the image path fell through to the text-only branch. `rope_1d` says
        which kind it is; hf_compat.get_rope_index builds the 1-D positions.
        """
        m = getattr(self.lm, "model", None)
        need = ("get_image_features", "get_placeholder_mask", "language_model")
        return m if m is not None and all(hasattr(m, a) for a in need) else None

    @property
    def rope_1d(self) -> bool:
        """True for a vision backbone with plain 1-D RoPE (GroundingPI), False
        for mrope (Qwen3-VL / Qwen3.5). Position ids are then [B, L], not
        [3, B, L]."""
        vl = self._vl_model()
        return vl is not None and not hasattr(vl, "get_rope_index")

    def query_pos_ids(self, nxt):
        """[B] next-token positions -> the position-id tensor this backbone's
        rotary takes for one query per sample: [3, B, 1] mrope, [B, 1] 1-D."""
        B = nxt.shape[0]
        if self.rope_1d:
            return nxt.view(B, 1).long()
        return nxt.view(1, B, 1).expand(3, B, 1).long()

    def init_verb_embeddings(self, tokenizer, verb_names):
        """Seed the verb table from the backbone's own word embeddings.

        The other half of the idea -- reuse existing vocabulary entries rather
        than new ones -- is right about where the signal is, and this is how to
        take it without taking the vocabulary: row `v` starts at the pretrained
        embedding of "move" / "grasp" / "place".  Multi-token names are
        mean-pooled; it is an initialisation, so that is enough.

        Using those ids directly would have meant either freezing them (the verb
        symbol could then never adapt) or training them in place (perturbing the
        model's use of the same word in ordinary text) -- and GRIPPER,
        MOVE_COUPLED, BASE_MOVE and LOOK_AT are not single tokens at all, which
        breaks the one-slot-per-verb layout.
        """
        emb = self.lm.get_input_embeddings().weight
        with torch.no_grad():
            for v, name in enumerate(verb_names):
                if v >= self.verb_embed.num_embeddings - 1:
                    break
                ids = tokenizer.encode(" " + str(name).lower().replace("_", " "),
                                       add_special_tokens=False)
                if ids:
                    row = emb[torch.as_tensor(ids, device=emb.device)].mean(0)
                    self.verb_embed.weight[v] = row.to(self.verb_embed.weight.dtype)
            self.verb_embed.weight[-1].zero_()      # BOP: nothing decoded yet
        return self.verb_embed

    def init_latent_embeddings(self, tokenizer, seed_words):
        """Seed each latent from the mean word embedding of its key's name, plus
        a little noise so the two latents of one key do not start identical."""
        if self.latent_embed is None:
            return None
        emb = self.lm.get_input_embeddings().weight
        with torch.no_grad():
            for i, w in enumerate(seed_words[: self.n_latent]):
                ids = tokenizer.encode(" " + str(w), add_special_tokens=False)
                if ids:
                    row = emb[torch.as_tensor(ids, device=emb.device)].mean(0).float()
                    row = row + 0.02 * row.std() * torch.randn_like(row)
                    self.latent_embed.weight[i] = row.to(self.latent_embed.weight.dtype)
        return self.latent_embed

    def latent_positions(self, verb_positions):
        """[B, n_latent]: the reserved block right before each sample's verb block.

        DERIVED, not passed: PromptBuilder puts the latents immediately before
        the verbs, and the cached decoder and the training forward both read
        them off verb_positions -- so no caller can hand one path a different
        layout from the other.
        """
        vp = verb_positions.reshape(verb_positions.shape[0], -1)
        first = vp.min(dim=1).values
        return first[:, None] - self.n_latent + torch.arange(
            self.n_latent, device=vp.device)[None]

    def align_positions(self, verb_positions):
        """[B, n_align]: the 16 align queries, right before the latent block
        (PromptBuilder n_align), derived from verb_positions like the latents."""
        vp = verb_positions.reshape(verb_positions.shape[0], -1)
        first = vp.min(dim=1).values
        return first[:, None] - self.n_latent - self.n_align + torch.arange(
            self.n_align, device=vp.device)[None]

    def slotq_positions(self, verb_positions):
        """[B, N, T, S]: the reserved slot-query block right AFTER the verb
        block (PromptBuilder n_slotq).  Derived from verb_positions exactly like
        the latents, so no caller can hand one path a different layout.  Flat
        order is ((n * T + t) * S + s) -- the same order `write_slotq` scatters
        `slotq_embed.weight` in and the cached decoder steps through."""
        if self.slotq_shape is None:
            raise RuntimeError("slotq_positions on a policy built without slotq")
        vp = verb_positions.reshape(verb_positions.shape[0], -1)
        first = vp.max(dim=1).values + 1
        N, A, S = self.slotq_shape
        return (first[:, None, None, None]
                + torch.arange(N * A * S, device=vp.device).view(1, N, A, S))

    def write_slotq(self, emb, verb_positions):
        """Overwrite the slot-query positions with their learnable embeddings.

        Train AND deploy, like the latents: the queries are static inputs, and
        what varies is what the backbone's attention makes of them."""
        if self.slotq_embed is None:
            return emb
        B = emb.shape[0]
        pos = self.slotq_positions(verb_positions)
        if int(pos.max()) >= emb.shape[1] or int(pos.min()) < 0:
            raise ValueError(
                "slot-query positions [%d, %d] fall outside a %d-token prompt: the "
                "PromptBuilder was built with a different n_slotq than this policy "
                "expects (%d). Nothing downstream of a wrong scatter can be trusted."
                % (int(pos.min()), int(pos.max()), emb.shape[1],
                   self.slotq_embed.num_embeddings))
        return self._write_slots(emb, self.slotq_embed.weight[None].expand(B, -1, -1),
                                 pos.reshape(B, -1))

    def write_align(self, emb, verb_positions):
        if self.align_q is None:
            return emb
        tok = self.align_q.task_tokens()
        B = emb.shape[0]
        return self._write_slots(emb, tok[None].expand(B, -1, -1),
                                 self.align_positions(verb_positions))

    def write_latents(self, emb, verb_positions):
        if self.latent_embed is None:
            return emb
        lp = self.latent_positions(verb_positions)
        B = emb.shape[0]
        return self._write_slots(emb, self.latent_embed.weight[None].expand(B, -1, -1), lp)

    def cot_attention_mask(self, attention_mask, cot_group, verb_positions):
        """[B, 1, L, L] bool: causal + padding, and the CoT BOTTLENECK rows.

        A CoT-A token reads only z_A and the CoT-A tokens before it; CoT-B reads
        only z_B and its own prefix (z_B itself reads z_A causally). Every other
        row is the ordinary causal mask -- the CoT is the tail, so causality
        already hides it from the prompt, and the tower masks it separately.
        Needs SDPA or eager: flash-attention-2 ignores a 4D mask and would let
        the CoT read the image directly, silently.
        """
        B, L = cot_group.shape
        dev = cot_group.device
        am = (attention_mask.bool() if attention_mask is not None
              else torch.ones(B, L, dtype=torch.bool, device=dev))
        causal = torch.ones(L, L, dtype=torch.bool, device=dev).tril()
        mask = causal[None] & am[:, None, :]
        lp = self.latent_positions(verb_positions)
        nA, nB = self.latent_split
        bidx = torch.arange(B, device=dev)[:, None]
        for g, sl in ((1, slice(0, nA)), (2, slice(nA, nA + nB))):
            is_z = torch.zeros(B, L, dtype=torch.bool, device=dev)
            is_z[bidx, lp[:, sl]] = True
            rows = cot_group == g
            own = rows[:, None, :] & causal[None]
            allow = is_z[:, None, :] | own
            mask = torch.where(rows[:, :, None], allow, mask)
        return mask[:, None]

    def use_flex_attention(self):
        """Opt-in (training): the LANGUAGE model's attention -> `iw_flex`
        (flex_cot_attention.py), the vision tower keeps its own. `_forward_merged`
        then passes a BlockMask for every batch -- the CoT bottleneck rule for a
        CoT batch, causal + padding otherwise -- built from the same rule as
        `cot_attention_mask` (equal element-wise, test_flex_cot_attention.py).
        Deployment never calls this: a checkpoint loads with IW_ATTN (sdpa)."""
        from .flex_cot_attention import NAME, register
        vl = self._vl_model()
        if vl is None:
            raise RuntimeError("use_flex_attention needs the Qwen3-VL image/proprio path")
        register()
        vl.language_model.config._attn_implementation = NAME
        return NAME

    def cot_block_mask(self, attention_mask, cot_group, verb_positions, L, dev):
        """BlockMask twin of `cot_attention_mask` (cot_group None -> causal + padding)."""
        from .flex_cot_attention import cot_block_mask
        B = int(verb_positions.shape[0])
        valid = (attention_mask.bool().to(dev) if attention_mask is not None
                 else torch.ones(B, L, dtype=torch.bool, device=dev))
        if cot_group is None:
            return cot_block_mask(valid)
        lp = self.latent_positions(verb_positions).to(dev)
        nA, nB = self.latent_split
        bidx = torch.arange(B, device=dev)[:, None]
        is_za = torch.zeros(B, L, dtype=torch.bool, device=dev)
        is_zb = torch.zeros(B, L, dtype=torch.bool, device=dev)
        is_za[bidx, lp[:, :nA]] = True
        is_zb[bidx, lp[:, nA:nA + nB]] = True
        return cot_block_mask(valid, cot_group.to(dev), is_za, is_zb)

    def _write_slots(self, emb, values, positions):
        """Overwrite the embeddings at `positions` [B, n] with `values` [B, n, H]."""
        idx = positions.to(emb.device).long().unsqueeze(-1).expand(-1, -1, emb.shape[-1])
        return emb.scatter(1, idx, values.to(emb.dtype))

    def observation_block(self, ids, visual_pos_masks, verb_positions,
                          proprio_positions=None, history_positions=None):
        """-> (cols, rows) [B, L] bool for `--obs-mask-p` (training only).

        cols = what the ACTION PATH may not read in a masked sample: the whole
        image block (first <|vision_start|> up to the reserved tail, so the
        vision_start/end markers between images -- which attend the images --
        go too) plus the history slots. rows = the positions of the action
        path that sit AFTER the images in the prompt and would otherwise read
        them: proprio and the verb slots. The latents are in neither: they keep
        reading the images and become the only route from pixels to action.
        The instruction text precedes the images (causal), so it is clean.
        """
        B, L = ids.shape
        dev = ids.device
        ar = torch.arange(L, device=dev)
        bidx = torch.arange(B, device=dev)[:, None]
        vl = self._vl_model()
        vs_id = getattr(getattr(vl, "config", None), "vision_start_token_id", None)
        is_vs = (ids == int(vs_id)) if vs_id is not None else visual_pos_masks.bool()
        first = torch.where(is_vs.any(1), is_vs.to(torch.uint8).argmax(1),
                            torch.full((B,), L, device=dev, dtype=torch.long))
        vp = verb_positions.reshape(B, -1).to(dev)
        starts = [vp.min(1).values]
        for t in (proprio_positions, history_positions):
            if t is not None and t.numel():
                starts.append(t.reshape(B, -1).to(dev).min(1).values)
        end = torch.stack(starts, 0).min(0).values
        cols = (ar[None] >= first[:, None]) & (ar[None] < end[:, None])
        if history_positions is not None and history_positions.numel():
            cols[bidx, history_positions.reshape(B, -1).to(dev)] = True
        rows = torch.zeros(B, L, dtype=torch.bool, device=dev)
        rows[bidx, vp] = True
        if proprio_positions is not None:
            rows[bidx, proprio_positions.reshape(B, -1).to(dev)] = True
        if self.latent_embed is not None and verb_positions is not None:
            lp = self.latent_positions(verb_positions).to(dev)
            if bool(cols[bidx, lp].any()):
                raise RuntimeError("obs mask would hide the latents from the action path")
        if bool((cols & rows).any()):
            raise RuntimeError("obs mask: a restricted row is itself a blocked column")
        return cols, rows

    def _forward_merged(self, vl, lm_kwargs, attention_mask, proprio, proprio_positions,
                        recent_spans, recent_dt, recent_valid,
                        verb_input_ids=None, verb_positions=None,
                        history=None, history_positions=None, cot_group=None,
                        obs_mask=None):
        """Embed, merge the image features, then edit the embeddings -- in that order.

        The top-level ``Qwen3VLForConditionalGeneration.forward`` cannot be used
        once anything has to be written INTO the embeddings, for two reasons
        that both fail silently rather than loudly:

          * it accepts ``input_ids`` XOR ``inputs_embeds``, and it needs
            ``input_ids`` to locate the image placeholders and to build the
            mrope index.  Handing it embeddings therefore means handing it no
            images at all.
          * ``masked_scatter`` REPLACES the placeholder embedding with the ViT
            feature.  Anything added to those positions beforehand -- which is
            exactly what the recent frames' dt embedding is -- is overwritten
            and gone.  Before this, dt was added to the placeholders and then
            discarded on every step with images: the tensor shapes were right,
            the spans were right, and the signal was zero.

        So the twenty lines of glue are reproduced here, with the edits applied
        after the scatter.  Everything still comes from the model's own public
        methods (``get_image_features`` / ``get_placeholder_mask`` /
        ``get_rope_index``), so it cannot desync from the backbone's weights.
        """
        ids = lm_kwargs.pop("input_ids", None)
        if ids is None:
            raise ValueError("the image/proprio path needs input_ids, not inputs_embeds")
        pixel_values = lm_kwargs.pop("pixel_values", None)
        grid = lm_kwargs.pop("image_grid_thw", None)

        emb = vl.get_input_embeddings()(ids)
        visual_pos_masks, deepstack = None, None
        if pixel_values is not None:
            feats, deepstack = split_image_features(
                vl.get_image_features(pixel_values.to(vl.dtype), grid))
            feats = torch.cat(feats, dim=0).to(emb.device, emb.dtype)
            mask, _ = vl.get_placeholder_mask(ids, inputs_embeds=emb, image_features=feats)
            emb = emb.masked_scatter(mask, feats)
            visual_pos_masks = mask[..., 0]

        emb = self._add_recent_dt(emb, recent_spans, recent_dt, recent_valid)

        if proprio is not None:
            if proprio_positions is None:
                raise ValueError(
                    "proprio needs `proprio_positions` on this path. The front-splice "
                    "variant drops input_ids, and Qwen3-VL locates its image "
                    "placeholders and builds its mrope index from input_ids -- so a "
                    "spliced prompt silently carries no images. Reserve a placeholder "
                    "token per arm in the prompt and pass its position instead.")
            emb = self._write_slots(emb, self.proprio_encoder(proprio.to(emb.dtype)),
                                    proprio_positions)

        if history is not None and history_positions is not None:
            # WHICH STEP OF THE PLAN AM I ON.
            #
            # The policy is otherwise stateless -- pixels, proprio, instruction --
            # and has to read its own progress off appearance. Two frames in the
            # middle of a carry look alike, and the measured failure is the
            # obvious one: it re-predicts the element it just finished, forever.
            # Written with the SAME table as the verb stream, so "a verb" has one
            # representation whether it is being remembered or predicted.
            # Flatten [B, H, 2] -> [B, H*2] BEFORE the lookup: the embedding of a
            # 3-D index tensor is 4-D, and scatter needs the same rank as the
            # destination.
            h = history.to(emb.device).long().reshape(history.shape[0], -1).clamp(
                0, self.verb_embed.num_embeddings - 1)
            emb = self._write_slots(emb, self.verb_embed(h),
                                    history_positions.reshape(h.shape[0], -1))

        if self.align_q is not None:
            emb = self.write_align(emb, verb_positions)
        if self.latent_embed is not None:
            emb = self.write_latents(emb, verb_positions)

        if verb_input_ids is not None:
            # The autoregressive verb stream, as embeddings rather than tokens.
            # Train and test write the SAME positions with the SAME table; the
            # only difference is where the ids come from (labels vs the head's
            # own argmax), so the two layouts cannot drift apart.
            v = verb_input_ids.to(emb.device).long().clamp(
                0, self.verb_embed.num_embeddings - 1)
            emb = self._write_slots(emb, self.verb_embed(v),
                                    verb_positions.reshape(v.shape[0], -1))

        if self.slotq_embed is not None:
            # The slot queries sit AFTER the verb block, so they read the
            # (teacher-forced or decoded) verbs -- the same conditioning the
            # tower got through SlotIO's cond_proj, carried by attention here.
            emb = self.write_slotq(emb, verb_positions)

        am = attention_mask
        position_ids, _ = hf_get_rope_index(
            vl, ids, grid, None, attention_mask=None if am is None else am.long())
        # WHERE THE HEAD VIEW'S TOKEN GRID STARTS, in the prompt's own mrope
        # coordinates -- read off the backbone's position ids rather than
        # passed in as a constant.
        #
        # `anchor_rope` took this as a `grid_origin` argument defaulting to
        # (0, 0, 0), with a docstring noting that a wrong value "does not
        # crash, it just puts the queries in the wrong place". Nothing ever
        # supplied it (the flag exists only on the retired 08_ trainer) and
        # `anchor_rope` had never been switched on -- so the one number the
        # whole spatial prior depends on was an unvalidated zero. Derived here
        # it cannot be wrong, and it is PER-SAMPLE, which a constant could not
        # be once prompts differ in length.
        #
        # The head camera is images[0] (PromptBuilder lays out current views
        # then recent frames, and CameraLayout requires the head view first),
        # so the first image token in the sequence is the head grid's origin.
        # 1-D RoPE backbones (GroundingPI) return [B, L]; the metadata below is
        # written for mrope's [3, B, L], so read it off a broadcast view. The
        # backbone itself still gets the 1-D ids.
        pos3 = position_ids if position_ids.dim() == 3 else position_ids.unsqueeze(0).expand(
            3, -1, -1)
        img_meta = None
        if visual_pos_masks is not None and grid is not None:
            first = visual_pos_masks.to(torch.uint8).argmax(dim=1)        # [B]
            bidx = torch.arange(first.shape[0], device=first.device)
            origin = pos3[:, bidx, first].transpose(0, 1)                 # [B,3] (t,h,w)
            merge = int(getattr(getattr(vl.config, "vision_config", vl.config),
                                "spatial_merge_size", 2))
            img_meta = {"grid_origin": origin,
                        "grid_hw": (int(grid[0, 1]) // merge, int(grid[0, 2]) // merge),
                        # Every image's (t, h, w), in batch-then-prompt order,
                        # and the merge size: what `view_tokens` needs to cut
                        # the packed image tokens into per-camera grids.
                        "image_grid_thw": grid, "merge": merge,
                        # WHICH sequence positions hold image tokens, [B, L].
                        # Carried out of here because it is the only thing that
                        # can locate the head view's patch grid inside a prompt
                        # whose length varies per sample; the distillation head
                        # attaches to exactly those positions.
                        "visual_pos_masks": visual_pos_masks}
        # DeepStack only where the backbone has it (Qwen3-VL). Qwen3.5 has none
        # and its language model takes no such arguments.
        if deepstack:
            lm_kwargs = dict(lm_kwargs, visual_pos_masks=visual_pos_masks,
                             deepstack_visual_embeds=deepstack)
        lm_mask = am
        has_cot = cot_group is not None and bool((cot_group > 0).any())
        impl = getattr(vl.language_model.config, "_attn_implementation", None)
        if has_cot and self.latent_embed is None:
            raise ValueError("the batch carries a CoT tail but the policy has no latents")
        if impl == "iw_flex":
            # use_flex_attention(): a BlockMask for EVERY batch (the kernel
            # refuses a plain mask rather than drop the bottleneck silently).
            lm_mask = self.cot_block_mask(am, cot_group if has_cot else None, verb_positions,
                                          emb.shape[1], emb.device)
        elif has_cot:
            if impl not in ("sdpa", "eager"):
                raise RuntimeError("latent CoT needs sdpa/eager attention (got %r): "
                                   "flash-attention-2 ignores the 4D bottleneck mask" % impl)
            lm_mask = self.cot_attention_mask(am, cot_group.to(emb.device), verb_positions)
        obs_cols = None
        if obs_mask is not None and bool(obs_mask.any()):
            # OBSERVATION MASK (--obs-mask-p): in the selected samples the action
            # path (proprio + verb rows here, the tower's context in `encode`)
            # cannot read the images or the history; the latents still can.
            if impl not in ("sdpa", "eager"):
                raise RuntimeError("--obs-mask-p needs sdpa/eager attention (got %r)" % impl)
            cols, rows = self.observation_block(ids, visual_pos_masks, verb_positions,
                                                proprio_positions, history_positions)
            om = obs_mask.to(emb.device).bool()[:, None]
            obs_cols, rows = cols & om, rows & om
            Lq = emb.shape[1]
            if lm_mask is None or lm_mask.dim() == 2:
                base = (lm_mask.bool() if lm_mask is not None
                        else torch.ones(emb.shape[0], Lq, dtype=torch.bool, device=emb.device))
                causal = torch.ones(Lq, Lq, dtype=torch.bool, device=emb.device).tril()
                lm_mask = (causal[None] & base[:, None, :])[:, None]
            lm_mask = lm_mask & ~(rows[:, :, None] & obs_cols[:, None, :])[:, None]
        out = vl.language_model(
            inputs_embeds=emb, position_ids=position_ids, attention_mask=lm_mask,
            output_hidden_states=True, use_cache=False, return_dict=True, **lm_kwargs)
        # The context K/V must be rotated with the SAME mrope positions the
        # backbone used.  With images those are not `arange` -- the fallback
        # would rotate the captured keys to positions the model never used, and
        # nothing about that is visible in a shape or a loss.
        pos = vl.language_model.rotary_emb(out.last_hidden_state, position_ids)
        if img_meta is None:
            img_meta = {}
        # The prompt's next-token position per sample: max over its valid
        # tokens and all mrope axes, + 1 -- where generation would continue.
        valid = (am.bool() if am is not None
                 else torch.ones(position_ids.shape[1:], dtype=torch.bool,
                                 device=position_ids.device))
        if has_cot:
            # the deploy prompt has no CoT tail: "next" is where IT would continue
            valid = valid & (cot_group.to(valid.device) == 0)
        img_meta["next_pos"] = pos3.masked_fill(~valid[None], -1).amax(dim=(0, 2)) + 1
        img_meta["obs_cols"] = obs_cols
        return out.hidden_states, pos, img_meta

    def _decoder_layers(self):
        m = self.lm
        for path in (("model", "language_model", "layers"), ("model", "layers"),
                     ("language_model", "model", "layers"), ("layers",)):
            cur = m
            ok = True
            for p in path:
                if not hasattr(cur, p):
                    ok = False
                    break
                cur = getattr(cur, p)
            if ok:
                return cur
        raise AttributeError("could not locate the decoder layers on this backbone")

    def anchor_rope(self, hidden, anchor, n_slots_per_prim, grid_origin=(0, 0, 0),
                    merged_px=32, frame_hw=(480, 640), grid_hw=None, cell=None):
        """mrope (t, h, w) for every slot query, placed AT ITS ANCHOR'S PIXEL.

        The one piece of spatial prior that costs nothing: a query asking "where
        does this waypoint go" is positioned, in the SAME rotary coordinates the
        image tokens use, on the patch it is asking about -- so attention to the
        right region is favoured by construction instead of having to be learned.
        Robust-WAM does this along time; this is the spatial version, and the
        infrastructure (3D mrope shared with the backbone) was already there.

        `anchor` is [B, N, 2, 3] as (u/W, v/H, height).  `grid_origin` is where
        the image token grid starts in the prompt's mrope coordinates.  Pass the
        [B, 3] tensor `encode` puts in `enc["grid_origin"]`, which is read off
        the backbone's own position ids; the 3-tuple form is the legacy GUESS
        and is kept only so the CPU tests can call this without a backbone.
        A wrong origin does not crash, it just puts the queries in the wrong
        place -- which is exactly the kind of silent failure worth naming.

        `cell` [B, N, 2] is a flat cell index from `AnchorBinHead`, used in
        place of `anchor` when given -- the discrete head predicts the quantity
        this function consumes, so nothing is quantised twice.
        """
        if self.rope_1d:
            raise ValueError("anchor_rope places queries in mrope (t, h, w); this backbone "
                             "has 1-D RoPE (GroundingPI) -- there is no image grid in its "
                             "positions to place them on")
        S = int(n_slots_per_prim)
        if grid_hw is None:
            H, W = frame_hw
            gh, gw = int(H) // int(merged_px), int(W) // int(merged_px)
        else:
            gh, gw = int(grid_hw[0]), int(grid_hw[1])
        if cell is not None:
            B, N, A = cell.shape
            dev = cell.device
            v = torch.div(cell, gw, rounding_mode="floor").float()
            u = (cell % gw).float()
        else:
            B, N, A, _ = anchor.shape
            dev = anchor.device
            # floor+clamp, not round: `round` maps a normalised coordinate of
            # 1.0 (and anything above 0.975 on a 20-wide grid) to cell `gw`,
            # which is one past the last column. The old form had that
            # off-by-one at the right and bottom edges; it never fired because
            # the whole function was unreachable.
            u = (anchor[..., 0].float() * gw).floor().clamp(0, gw - 1)
            v = (anchor[..., 1].float() * gh).floor().clamp(0, gh - 1)
        if torch.is_tensor(grid_origin):
            o = grid_origin.to(dev).float()                       # [B, 3] (t, h, w)
            t0 = o[:, 0].view(B, 1, 1)
            h0 = o[:, 1].view(B, 1, 1)
            w0 = o[:, 2].view(B, 1, 1)
        else:
            t0, h0, w0 = (float(x) for x in grid_origin)
        t = torch.arange(N, device=dev).view(1, N, 1).expand(B, N, A).float()
        pos = torch.stack([t + t0, v + h0, u + w0], dim=0)
        pos = pos.unsqueeze(-1).expand(3, B, N, A, S).reshape(3, B, N * A * S)
        return self._rotary(hidden, pos.clamp_min(0).long())

    def _rotary(self, hidden, position_ids):
        m = self.lm
        for path in (("model", "language_model", "rotary_emb"), ("model", "rotary_emb"),
                     ("language_model", "model", "rotary_emb")):
            cur, ok = m, True
            for q in path:
                if not hasattr(cur, q):
                    ok = False
                    break
                cur = getattr(cur, q)
            if ok:
                return cur(hidden, position_ids)
        raise AttributeError("no rotary_emb on this backbone")

    def encode(self, *, verb_positions, lm_kwargs=None, attention_mask=None,
               proprio=None, proprio_positions=None, verb_input_ids=None,
               history=None, history_positions=None, want_depth_ctx=False,
               geo_views01=None, cot_group=None, obs_mask=None):
        """THE EXPENSIVE HALF: one backbone pass, plus everything read off it.

        Split out from `forward` because the backbone dominates the cost by two
        orders of magnitude -- ~2.3B parameters over ~780 tokens against a 183M
        tower over ~112 slot queries -- while the per-layer context K/V it
        produces are CONSTANTS for the tower.  So one call here can serve many
        tower calls:

          * training: K independent noise draws per prompt (Qwen-RobotManip's
            K_repeat), which multiplies the flow-matching signal at ~1x the
            backbone cost;
          * inference: the Euler integration steps, which are tower-only.

        Returns everything `denoise` needs, plus the discrete outputs.
        """
        lm_kwargs = dict(lm_kwargs or {})
        recent_spans = lm_kwargs.pop("recent_spans", None)
        recent_dt = lm_kwargs.pop("recent_dt_index", None)
        recent_valid = lm_kwargs.pop("recent_valid", None)

        n_pro = 0
        img_meta = None
        vl = self._vl_model()
        if vl is not None and (lm_kwargs.get("pixel_values") is not None
                               or proprio_positions is not None):
            hs, pos, img_meta = self._forward_merged(
                vl, lm_kwargs, attention_mask, proprio,
                proprio_positions, recent_spans,
                recent_dt, recent_valid,
                verb_input_ids, verb_positions,
                history, history_positions, cot_group, obs_mask=obs_mask)
        else:
            if cot_group is not None or self.latent_embed is not None:
                raise ValueError("latent CoT is wired on the image/proprio path only")
            if obs_mask is not None and bool(obs_mask.any()):
                raise ValueError("--obs-mask-p is wired on the image/proprio path only")
            if self.align_q is not None:
                raise ValueError("the align queries are wired on the image/proprio path only")
            # No images: the plain path, where proprio can simply be prepended.
            # Kept because every CPU test and the --synthetic loop run here.
            lm_kwargs.update(output_hidden_states=True, use_cache=False, return_dict=True)
            ids = lm_kwargs.pop("input_ids", None)
            emb = None if ids is None else self.lm.get_input_embeddings()(ids)
            if emb is not None and history is not None and history_positions is not None:
                h = history.to(emb.device).long().reshape(
                    history.shape[0], -1).clamp(0, self.verb_embed.num_embeddings - 1)
                emb = self._write_slots(emb, self.verb_embed(h),
                                        history_positions.reshape(h.shape[0], -1))
            if emb is not None and verb_input_ids is not None:
                v = verb_input_ids.to(emb.device).long().clamp(
                    0, self.verb_embed.num_embeddings - 1)
                emb = self._write_slots(emb, self.verb_embed(v),
                                        verb_positions.reshape(v.shape[0], -1))
            if emb is not None and self.slotq_embed is not None:
                # Same unshifted positions as the verb write above: the proprio
                # splice below shifts verb_positions AFTER this point.
                emb = self.write_slotq(emb, verb_positions)
            if proprio is not None:
                if emb is None:
                    raise ValueError("proprio splicing needs input_ids (not inputs_embeds)")
                ptok = self.proprio_encoder(proprio.to(emb.dtype))
                n_pro = ptok.shape[1]
                emb = self._add_recent_dt(emb, recent_spans, recent_dt, recent_valid)
                recent_spans = None                      # consumed
                emb = torch.cat([ptok, emb], dim=1)
                if attention_mask is not None:
                    pad = torch.ones(attention_mask.shape[0], n_pro,
                                     dtype=attention_mask.dtype, device=attention_mask.device)
                    attention_mask = torch.cat([pad, attention_mask], dim=1)
                verb_positions = verb_positions + n_pro
                if history_positions is not None:
                    history_positions = history_positions + n_pro
            elif emb is not None and recent_spans is not None and recent_dt is not None:
                emb = self._add_recent_dt(emb, recent_spans, recent_dt, recent_valid)
            if emb is not None:
                lm_kwargs["inputs_embeds"] = emb
            elif ids is not None:
                lm_kwargs["input_ids"] = ids

            if attention_mask is not None:
                lm_kwargs.setdefault("attention_mask", attention_mask)
            out = self.lm(**lm_kwargs)
            hs = out.hidden_states
            pos = getattr(out, "position_embeddings", None)
            if pos is None:
                pos = self._position_embeddings(hs[-1], lm_kwargs)

        last = hs[-1]
        B = last.shape[0]
        ctx = (self.context_kv(hs, pos, self.tower.layer_map)
               if self.tower is not None else None)
        query_rope = None
        if (self.tower is not None
                and str(getattr(self.tower.cfg, "query_pos", "zero")) == "next"):
            nxt = (img_meta or {}).get("next_pos")
            if nxt is None:            # plain path (CPU tests): positions are arange
                am_ = (attention_mask if attention_mask is not None
                       else torch.ones(last.shape[:2], device=last.device))
                nxt = am_.long().sum(-1)
            query_rope = self._rotary(last, self.query_pos_ids(nxt))
        # Computed only when a depth branch exists AND the caller asked for it.
        # The ask matters: the depth term runs its OWN encode over its OWN
        # image, so the ACTION encode's copy was projected over ~10 layers of
        # K/V every single step and then never read by anything. Opt-in, not
        # "whenever the attribute exists".
        depth_ctx = (self.context_kv(hs, pos, self.depth_tower.layer_map)
                     if (want_depth_ctx and self.depth_tower is not None) else None)
        mask = (attention_mask.bool() if attention_mask is not None
                else torch.ones(last.shape[:2], dtype=torch.bool, device=last.device))
        if cot_group is not None:
            # The tower never reads the CoT tail: it does not exist at deploy.
            mask = mask & (cot_group.to(mask.device) == 0)
        obs_cols = (img_meta or {}).get("obs_cols")
        if obs_cols is not None:
            # --obs-mask-p: the tower's own read of the images / history goes too
            mask = mask & ~obs_cols.to(mask.device)

        idx = verb_positions.clamp(0, last.shape[1] - 1)
        flat = idx.reshape(B, -1, 1).expand(-1, -1, last.shape[-1])
        verb_hidden = last.gather(1, flat).reshape(*verb_positions.shape, last.shape[-1])
        slotq_hidden = None
        if self.slotq_embed is not None:
            sp = self.slotq_positions(verb_positions)
            if int(sp.max()) >= last.shape[1] or int(sp.min()) < 0:
                raise ValueError(
                    "slot-query positions [%d, %d] fall outside the %d-token hidden "
                    "state: the PromptBuilder reserved a different n_slotq than this "
                    "policy expects (%d)"
                    % (int(sp.min()), int(sp.max()), last.shape[1],
                       self.slotq_embed.num_embeddings))
            sflat = sp.reshape(B, -1, 1).expand(-1, -1, last.shape[-1])
            slotq_hidden = last.gather(1, sflat).reshape(
                B, *self.slotq_shape, last.shape[-1])
        align_hidden = None
        if self.align_q is not None:
            ap = self.align_positions(verb_positions).to(last.device)
            align_hidden = last.gather(1, ap[..., None].expand(-1, -1, last.shape[-1]))
        verb_logits, until_logits, speed_logits = self.verb_head(verb_hidden)
        if self.track_verb_illegal is not None:
            # [T, V] over verb_logits [B, N, T, V]: an illegal verb (TORSO on an arm, GRASP on the
            # waist) is never a target and is never decoded.
            verb_logits = verb_logits.masked_fill(
                self.track_verb_illegal.to(verb_logits.device), -1e4)
        anchor_pred = self.anchor_head(verb_hidden)
        anchor_bin_logits = (self.anchor_bin_head(verb_hidden)
                             if self.anchor_bin_head is not None else None)
        grid_origin = grid_hw = visual_pos_masks = image_grid_thw = merge = None
        if img_meta and "grid_origin" in img_meta:
            grid_origin, grid_hw = img_meta["grid_origin"], img_meta["grid_hw"]
            visual_pos_masks = img_meta.get("visual_pos_masks")
            image_grid_thw, merge = img_meta.get("image_grid_thw"), img_meta.get("merge")
        # The hidden state the distillation head reads. `hs[-1]` for the gw
        # arm; an intermediate one for sf. Held by reference -- `hs` is kept
        # alive for `context_kv` anyway, so this costs no memory.
        distill_hs = (hs[int(self.distill_cfg.layer)]
                      if self.distill_cfg is not None else None)
        geo_ctx = None
        if self.geo is not None and not self.geo.skip:
            gt = gm = None
            if getattr(self.geo_cfg, "text_blocks", ()):
                gt, gm = self.geo_text_tokens(last, attention_mask, visual_pos_masks,
                                              verb_hidden)
            geo_ctx = self.geo_context(geo_views01, pos[0], pos[1], visual_pos_masks,
                                       image_grid_thw, merge, text=gt, text_mask=gm)
        return {"ctx": ctx, "ctx_mask": mask, "last": last, "verb_hidden": verb_hidden,
                "geo_ctx": geo_ctx,
                "distill_hs": distill_hs, "image_grid_thw": image_grid_thw,
                "merge": merge,
                "verb_logits": verb_logits, "until_logits": until_logits,
                "speed_logits": speed_logits, "anchor_pred": anchor_pred,
                "anchor_bin_logits": anchor_bin_logits,
                "grid_origin": grid_origin, "grid_hw": grid_hw,
                "visual_pos_masks": visual_pos_masks,
                "n_proprio_tokens": n_pro, "verb_positions": verb_positions,
                "align_hidden": align_hidden, "slotq_hidden": slotq_hidden,
                "depth_ctx": depth_ctx, "query_rope": query_rope,
                # --stack qwen_flux3 only: FLUX3 reads the per-layer hidden states
                # (qwen_flux3_primitive.Flux3SlotHead.qwen_features). None otherwise.
                "hs": hs if getattr(self, "flux3_head", None) is not None else None}

    def align_predict(self, enc):
        """Spatial-Forcing student features: ([B, sum_v gh_v*gw_v, D], grids).

        The image tokens of the first `DistillConfig.views` CURRENT cameras at
        hidden state `DistillConfig.layer`, through `AlignHead`, concatenated
        view after view. Each camera's grid is located per sample from
        `image_grid_thw` (see `view_tokens`), and is returned so the teacher
        pools its features onto exactly those grids. The head view must be
        `DistillConfig.grid_hw` (the grid the teacher runs at); a mismatch
        RAISES rather than aligning token 0 with some other patch.
        """
        if self.align_head is None:
            raise RuntimeError("align_predict() on a policy built without the sf "
                               "recipe; the head is absent, not disabled.")
        cfg = self.distill_cfg
        toks, grids = view_tokens(enc["distill_hs"], enc.get("visual_pos_masks"),
                                  enc.get("image_grid_thw"), int(cfg.views),
                                  int(enc.get("merge") or 2))
        want = tuple(int(x) for x in cfg.grid_hw)
        if tuple(grids[0]) != want:
            raise ValueError("head view tokenises to %s but DistillConfig.grid_hw "
                             "is %s; the teacher is run at the latter"
                             % (grids[0], want))
        # ONE head call over every view's tokens, so BatchNorm's statistics
        # are taken over the whole supervised set rather than per camera.
        return self.align_head(torch.cat(toks, dim=1)), grids

    def distill_predict(self, enc):
        """`(sem, depth)` on the head view's grid, for the distillation loss.

        sem   [B, Hh, Wh, sem_dim]
        depth [B, Hh, Wh]

        Reads `enc["last"]` -- the FINAL layer -- and nothing else.  The depth
        branch's `depth_ctx` is a different, much heavier path and this must
        not be confused with it: see `DistillConfig` for why the final layer
        is the attachment point.
        """
        if self.distill_head is None:
            raise RuntimeError(
                "distill_predict() called on a policy built without distill_cfg; "
                "the head is absent, not disabled.")
        gh, gw = enc["grid_hw"] if enc.get("grid_hw") else self.distill_cfg.grid_hw
        want = tuple(self.distill_cfg.grid_hw)
        if (int(gh), int(gw)) != want:
            # The teacher targets are pooled onto `grid_hw`; a prompt whose
            # head view tokenises differently would line up token 0 with a
            # different patch and every loss after it would be meaningless
            # while looking perfectly healthy.
            raise ValueError(
                "head view tokenises to %dx%d but DistillConfig.grid_hw is %dx%d; "
                "the teacher targets are pooled onto the latter"
                % (int(gh), int(gw), want[0], want[1]))
        # `distill_hs` is `hs[-1]` (== enc["last"]) unless DistillConfig.layer
        # says otherwise; 4653 ran with the default.
        src = enc["distill_hs"] if enc.get("distill_hs") is not None else enc["last"]
        tok = head_view_tokens(src, enc.get("visual_pos_masks"), (gh, gw))
        sem, depth = self.distill_head(tok)
        B = sem.shape[0]
        return sem.reshape(B, int(gh), int(gw), -1), depth.reshape(B, int(gh), int(gw))

    def check_anchor_grid(self, enc):
        """Raise unless AnchorBinHead's class space IS the head view's grid.

        Called from the two places that interpret a cell index -- the discrete
        anchor loss and the rope steering -- and NOT from `encode`, which runs
        on every path including the CPU tests' shrunk images, where a 300-class
        head over a 70-cell grid is simply unused.

        Checked rather than trusted because every symptom of getting it wrong
        is silent: cross-entropy against a target built on a different grid is
        a perfectly finite number, and a cell index read on the wrong grid is a
        valid pixel somewhere else in the image.
        """
        if self.anchor_bin_head is None:
            raise ValueError(
                "this policy was built without the discrete anchor head; pass "
                "TowerConfig(anchor_bin=True) (the trainer does so for "
                "--lambda-anchor-bin > 0 or --anchor-bins).")
        ghw = enc.get("grid_hw")
        if ghw is None:
            raise ValueError(
                "the discrete anchor needs the head view's token grid, which "
                "only the image path produces -- this batch carried no images.")
        if tuple(ghw) != (self.anchor_bin_head.gh, self.anchor_bin_head.gw):
            raise ValueError(
                "head view merged grid is %s but AnchorBinHead was built for "
                "(%d, %d): rebuild the policy with anchor_grid_hw=%s, or every "
                "cell index means a different pixel in the model than in the "
                "labels." % (tuple(ghw), self.anchor_bin_head.gh,
                             self.anchor_bin_head.gw, tuple(ghw)))
        return tuple(ghw)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Accept a checkpoint that carries an `anchor_bin_head` this policy did
        not build.

        Until 2026-09-17 the discrete anchor head was built unconditionally, so
        every checkpoint from before then carries its four tensors.  The head
        is opt-in now (TowerConfig.anchor_bin), and a `strict=True` load --
        deploy_policy, the replay scripts, the trainer's --resume -- would
        otherwise refuse those checkpoints over keys nothing reads.  They are
        dropped here, with a note.  A policy that DID build the head still
        requires them, exactly as before.
        """
        if self.anchor_bin_head is None:
            drop = [k for k in state_dict if k.startswith("anchor_bin_head.")]
            if drop:
                state_dict = {k: v for k, v in state_dict.items() if k not in drop}
                print("[policy] dropped %d anchor_bin_head tensor(s) from the checkpoint: "
                      "this policy was built without the discrete anchor head "
                      "(TowerConfig.anchor_bin=False)" % len(drop), flush=True)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def denoise(self, enc, noisy_slots, slot_type, slot_mask, timestep, *,
                anchor=None, use_predicted_anchor=False, anchor_rope=False,
                grid_origin=(0, 0, 0), anchor_bins=False):
        """THE CHEAP HALF: the tower only. Call it as often as you like.

        `anchor_bins` steers the slot RoPE with `AnchorBinHead`'s argmax cell
        instead of the continuous head. At TRAINING the ground-truth `anchor`
        still wins when one is passed and `use_predicted_anchor` is False --
        teacher forcing the position, the same way the verb stream is teacher
        forced -- so the two heads can be compared without either of them
        having to be good yet.
        """
        if getattr(self, "flux3_head", None) is not None:
            # --stack qwen_flux3: the FLUX3 trunk replaces the tower (stub, never called)
            return self.flux3_head.denoise(self, enc, noisy_slots, slot_type, slot_mask, timestep)
        if self.slotq_head is not None:
            # The slotq variant's whole decode: the queries already ran through
            # the backbone inside `encode`; `noisy_slots`/`timestep` are the
            # flow objective's inputs and have no in-sequence counterpart.  A
            # nonzero timestep here means someone wired the flow objective to a
            # policy that structurally cannot run it -- raise, do not silently
            # regress (the numbers would look fine and mean nothing).
            if bool((timestep != 0).any()):
                raise ValueError(
                    "the slot-query decoder is a direct regressor (gauss/l2); a flow "
                    "timestep was passed (max %d)" % int(timestep.max()))
            if enc.get("slotq_hidden") is None:
                raise ValueError(
                    "this policy decodes slots from in-sequence queries but the enc "
                    "carries no slotq_hidden -- encode() ran on a prompt the "
                    "PromptBuilder built without n_slotq")
            return self.slotq_head(enc["slotq_hidden"])
        slot_rope = None
        if self.tower.layout == "xs":
            # design C: no anchor; the cross blocks' queries sit at the
            # next-token position (or unrotated for query_pos "zero").
            slot_rope = enc.get("query_rope")
            anchor_rope = False
        if anchor_rope:
            go = enc.get("grid_origin")
            if go is None:
                go = grid_origin
            ghw = enc.get("grid_hw")
            use_pred = anchor is None or use_predicted_anchor
            cell = None
            if anchor_bins and use_pred and enc.get("anchor_bin_logits") is not None:
                self.check_anchor_grid(enc)
                cell = enc["anchor_bin_logits"].argmax(dim=-1)
            a = enc["anchor_pred"] if use_pred else anchor
            slot_rope = self.anchor_rope(enc["last"], a.detach().float(),
                                         noisy_slots.shape[3], go,
                                         grid_hw=ghw, cell=cell)
        geo_ctx = enc.get("geo_ctx")
        if self.geo is not None and geo_ctx is None and not self.geo.skip:
            raise ValueError("this policy has a geo stream but the enc carries no geo_ctx")
        return self.tower(noisy_slots.to(enc["last"].dtype), slot_type, slot_mask,
                          enc["verb_hidden"], timestep, enc["ctx"], enc["ctx_mask"],
                          slot_rope, geo_ctx=geo_ctx,
                          geo_branch=self.geo if geo_ctx is not None else None)

    def depth_denoise(self, enc, noisy_depth, timestep):
        """THE CHEAP HALF for the depth branch: the depth tower only.

        Mirrors `denoise`; kept separate because the depth tower reads its OWN
        per-layer K/V (`enc["depth_ctx"]`, computed from `depth_tower.layer_map`
        in `encode`), which is generally a different set of layers than the
        action tower's.

        Raises rather than silently no-op-ing if the policy has no depth
        branch: calling this on a deploy-time policy is a programming error to
        surface loudly, not a code path that should ever run there.
        """
        if self.depth_tower is None:
            raise RuntimeError(
                "depth_denoise() called on a policy built without depth_tower_cfg; "
                "the depth auxiliary branch is not present on this policy.")
        if self.depth_tower.direct:
            raise RuntimeError(
                "depth_denoise() called on a DIRECT depth tower; use predict_depth().")
        self._require_depth_ctx(enc)
        return self.depth_tower(enc["depth_ctx"], enc["ctx_mask"],
                                noisy_depth=noisy_depth.to(enc["last"].dtype),
                                timestep=timestep)

    @staticmethod
    def _require_depth_ctx(enc):
        """`encode(want_depth_ctx=True)` is now opt-in, so reaching the depth
        tower with an action-path `enc` is a programming error that would
        otherwise surface as a confusing `None` subscript."""
        if enc.get("depth_ctx") is None:
            raise RuntimeError(
                "this enc carries no depth_ctx: call encode(..., want_depth_ctx=True) "
                "for the depth branch's own forward pass.")

    def predict_depth(self, enc, *, standardised=False):
        """Direct objective: the depth patch grid in ONE tower forward.

        Returns metres by default -- the unit `depth_metrics` and every log
        line read -- or the standardised units the loss is computed in when
        `standardised=True`.
        """
        if self.depth_tower is None:
            raise RuntimeError("predict_depth() called on a policy with no depth_tower.")
        if not self.depth_tower.direct:
            raise RuntimeError(
                "predict_depth() called on a FLOW depth tower; use sample_depth().")
        self._require_depth_ctx(enc)
        out = self.depth_tower(enc["depth_ctx"], enc["ctx_mask"],
                               batch_size=enc["last"].shape[0], device=enc["last"].device)
        return out if standardised else self.depth_tower.to_metres(out)

    @torch.no_grad()
    def sample_depth(self, enc, *, n_steps: int = 4, generator=None):
        """The depth branch's INFERENCE path, in METRES. Never called on the
        execution path; it exists so validation can report an error in
        millimetres (a loss value cannot be read as one).

        One entry point for both objectives, so callers do not have to branch:
        direct is a single forward and ignores `n_steps`/`generator`; flow
        Euler-integrates as before. Both un-standardise before returning.
        """
        if self.depth_tower is None:
            raise RuntimeError("sample_depth() called on a policy with no depth_tower.")
        if self.depth_tower.direct:
            return self.predict_depth(enc)
        self._require_depth_ctx(enc)
        dev = enc["last"].device
        Hp, Wp = self.depth_tower.cfg.grid_hw
        B = enc["last"].shape[0]
        x = torch.randn((B, Hp, Wp), device=dev, dtype=torch.float32, generator=generator)
        sig = torch.linspace(1.0, 0.0, int(n_steps) + 1, device=dev)
        T = self.depth_tower.cfg.num_train_timesteps
        for i in range(int(n_steps)):
            t = torch.full((B,), int(float(sig[i]) * T), device=dev,
                           dtype=torch.long).clamp(0, T - 1)
            v = self.depth_denoise(enc, x, t)
            x = x - float(sig[i] - sig[i + 1]) * v.float()
        return self.depth_tower.to_metres(x)

    def discrete_log_prob(self, enc, verb_id, speed_id=None, elem_mask=None,
                          temperature: float = 1.0):
        """Exact joint log pi over the DISCRETE half of an action.

        This half needs no approximation: verb and speed come out of softmax
        heads, so their log-probability is available in closed form and a policy
        gradient on them is ordinary PPO.  That is a real consequence of putting
        the modes in the discrete head -- a joint-space policy would have to get
        its log pi out of a diffusion chain instead.

        CORRECTNESS CONDITION, and it is the kind that breaks a PPO ratio in
        silence: the verbs are decoded AUTOREGRESSIVELY, so these logits are
        conditioned on whatever prefix `encode` was given in `verb_input_ids`.
        Scoring a sequence is only exact when the encode that produced `enc` was
        run with THAT sequence shifted right.  Re-scoring an old sequence under
        a new policy therefore needs a fresh encode, not a cached one.
        """
        lp = F.log_softmax(enc["verb_logits"].float() / float(temperature), dim=-1)
        out = lp.gather(-1, verb_id.long().unsqueeze(-1)).squeeze(-1)
        if speed_id is not None:
            sp = F.log_softmax(enc["speed_logits"].float() / float(temperature), dim=-1)
            out = out + sp.gather(-1, speed_id.long().unsqueeze(-1)).squeeze(-1)
        if elem_mask is not None:
            out = out * elem_mask.to(out.dtype)
        return out.flatten(1).sum(-1)

    def sample_discrete(self, enc, temperature: float = 1.0, generator=None):
        """Sample verb and speed from the heads (exploration for RL).

        NOT the inference path, which is argmax.  Note this samples every
        element from ONE encode, so the verbs are drawn from their
        teacher-forced conditionals rather than from the true autoregressive
        policy; a faithful rollout re-encodes after each verb.  Kept separate
        from argmax decoding so the two cannot be confused.
        """
        def _draw(logits):
            p = F.softmax(logits.float() / float(temperature), dim=-1)
            flat = p.reshape(-1, p.shape[-1])
            idx = torch.multinomial(flat, 1, generator=generator)
            return idx.reshape(p.shape[:-1])
        return _draw(enc["verb_logits"]), _draw(enc["speed_logits"])

    def continuous_log_prob(self, enc, slots, slot_type, slot_mask, **denoise_kw):
        """log pi of a continuous action under the Gaussian head -> [B].

        Together with `discrete_log_prob` this is the FULL joint log pi of one
        action, in closed form -- which is what an honest PPO ratio needs and
        what a flow policy cannot give without integrating a divergence.
        """
        mu = self.regress_slots(enc, slot_type, slot_mask, **denoise_kw)
        return self.slot_gauss.log_prob(mu.float(), slots.float(), slot_type, slot_mask)

    def regress_slots(self, enc, slot_type, slot_mask, **denoise_kw):
        """Direct conditional regression -- the ablation against flow matching.

        One tower pass with a ZERO slot channel and timestep 0, so the tower is a
        plain conditional regressor and cannot peek at a noised target.  Nothing
        structural changes, which is the point: the two objectives differ only in
        what the tower is asked to output, so an A/B between them measures the
        objective and not two different networks.

        Whether this is enough is an empirical question about OUR target, not the
        generic one about robot actions.  The discrete modes (verb, arm, speed)
        are already resolved by the VLM before this runs, and proprio pins the
        start pose -- see scripts/action_space/10_slot_multimodality.py, which
        measures how far the mean answer is from the nearest real one.
        """
        x = torch.zeros((*tuple(slot_type.shape), self.slot_dim),
                        device=enc["last"].device, dtype=torch.float32)
        t = torch.zeros(x.shape[0], device=x.device, dtype=torch.long)
        return self.denoise(enc, x, slot_type, slot_mask, t, **denoise_kw)

    @torch.no_grad()
    def sample_slots(self, enc, slot_type, slot_mask, *, n_steps: int = 4,
                     generator=None, **denoise_kw):
        """Euler-integrate the flow from noise to slots. Tower-only.

        x(sigma) = (1 - sigma) * slots + sigma * noise, so dx/dsigma is exactly
        the velocity the tower predicts, and integrating sigma from 1 down to 0
        walks pure noise back to the slots.

        `n_steps=4` follows Qwen-RobotManip; pi-0 uses 10.  The cost of a step is
        one TOWER pass, not one backbone pass -- `enc` is computed once -- so
        four steps is roughly 5% over a single-step forward, not 4x.
        """
        if self.slotq_head is not None:
            raise RuntimeError(
                "sample_slots() is the flow objective's inference path and needs the "
                "action tower; the slot-query variant is a gauss/l2 regressor")
        dev = enc["last"].device
        shape = (*tuple(slot_type.shape), self.slot_dim)
        x = torch.randn(shape, device=dev, dtype=torch.float32, generator=generator)
        sig = torch.linspace(1.0, 0.0, int(n_steps) + 1, device=dev)
        B = shape[0]
        for i in range(int(n_steps)):
            t = torch.full((B,), int(float(sig[i]) * self.tower.cfg.num_train_timesteps),
                           device=dev, dtype=torch.long).clamp(0, self.tower.cfg.num_train_timesteps - 1)
            v = self.denoise(enc, x, slot_type, slot_mask, t, **denoise_kw)
            x = x - float(sig[i] - sig[i + 1]) * v.float()
        # A masked slot has no target and no meaning; zero it rather than hand
        # the executor integrated noise.
        return x * slot_mask.unsqueeze(-1).to(x.dtype)

    def forward(self, *, noisy_slots, slot_type, slot_mask, timestep, verb_positions,
                history=None, history_positions=None,
                lm_kwargs=None, attention_mask=None, anchor=None, proprio=None,
                proprio_positions=None, verb_input_ids=None, grid_origin=(0, 0, 0),
                use_predicted_anchor=False, anchor_rope=False, geo_views01=None):
        """One stage by default; the anchor is a TRAINING-ONLY auxiliary output.

        A thin wrapper over `encode` + one `denoise`.  The anchor is not on the
        execution path -- the executor moves by metric `dp` from the current FK
        pose and never reads it -- so by default it is predicted, supervised,
        and otherwise ignored.  That is the shape five independent papers in the
        survey converge on (train-time supervision, nothing extra at inference),
        and GIFT's ablation finds feeding such a signal back into the policy as
        INPUT is actively worse.

        `anchor_rope=True` restores the two-stage variant, where the predicted
        anchor places each slot query's mrope at its own patch.  It is a
        HYPOTHESIS, not a measured win.

        verb_positions: [B, N, 2] index of each element's verb slot in
            `input_ids`.  On the no-image path proprio is spliced in at the
            FRONT and the positions are shifted here.
        verb_input_ids: [B, N*2] verb ids (NOT vocabulary tokens), shifted right
            -- see `build_verb_stream`.  Their embeddings are written into the
            reserved verb positions.
        proprio: [B, 2, PROPRIO_DIM_PER_ARM] or None.
        proprio_positions: [B, 2] index of each arm's reserved slot. REQUIRED
            whenever the prompt carries images -- see `_forward_merged`.
        """
        enc = self.encode(verb_positions=verb_positions, lm_kwargs=lm_kwargs,
                          history=history, history_positions=history_positions,
                          attention_mask=attention_mask, proprio=proprio,
                          proprio_positions=proprio_positions,
                          verb_input_ids=verb_input_ids, geo_views01=geo_views01)
        v_pred = self.denoise(enc, noisy_slots, slot_type, slot_mask, timestep,
                              anchor=anchor, use_predicted_anchor=use_predicted_anchor,
                              anchor_rope=anchor_rope, grid_origin=grid_origin)
        return {"verb_logits": enc["verb_logits"], "until_logits": enc["until_logits"],
                "speed_logits": enc["speed_logits"], "anchor_pred": enc["anchor_pred"],
                "v_pred": v_pred, "verb_hidden": enc["verb_hidden"],
                "n_proprio_tokens": enc["n_proprio_tokens"]}

    def _position_embeddings(self, hidden, lm_kwargs):
        """Fall back to the backbone's own rotary module when the forward does
        not hand the embeddings back (older transformers)."""
        m = self.lm
        for path in (("model", "language_model", "rotary_emb"), ("model", "rotary_emb"),
                     ("language_model", "model", "rotary_emb")):
            cur = m
            ok = True
            for p in path:
                if not hasattr(cur, p):
                    ok = False
                    break
                cur = getattr(cur, p)
            if ok:
                ids = lm_kwargs.get("position_ids")
                if ids is None:
                    L = hidden.shape[1]
                    ids = torch.arange(L, device=hidden.device).unsqueeze(0).expand(hidden.shape[0], L)
                    ids = ids.unsqueeze(0).expand(3, -1, -1)   # mrope wants [3, B, L]
                return cur(hidden, ids)
        raise AttributeError("no rotary_emb on this backbone and none returned by forward")


def build_policy(backbone_path: str, tower_cfg: TowerConfig | None = None,
                 dtype=torch.bfloat16, device_map=None, config_only: bool = False,
                 distill_cfg: DistillConfig | None = None,
                 depth_tower_cfg: DepthTowerConfig | None = None,
                 spec=None, slot_dim: int | None = None, proprio_dim: int | None = None,
                 n_slot_positions: int | None = None,
                 geo_cfg: GeoStreamConfig | None = None, n_latent: int = 0,
                 align_cfg=None, slotq_cfg: SlotQueryConfig | None = None):
    """Load Qwen3-VL and wrap it.

    ``spec`` is the convenience form of the two arguments after it: pass the
    `PrimitiveSpec` a run is using and the slot width and proprio width are
    read off it, so a caller cannot get the model's shape and the data's shape
    out of step. Explicit ``slot_dim`` / ``proprio_dim`` still win if given.
    All three default to None, i.e. the shipped 9 / 10.

    ``config_only=True`` builds a RANDOM-INIT model from the checkpoint's config
    instead of loading weights, so the whole forward can be smoke-tested on CPU
    with a shrunk config while the GPUs are busy.

    ``depth_tower_cfg`` is None by default: the depth auxiliary branch is
    opt-in, never built unless a caller explicitly asks for it (see
    DepthTowerConfig).
    """
    from transformers import AutoConfig

    from imagewam.utils.hf_compat import auto_model_for_vision2seq

    # NOT `from transformers import AutoModelForVision2Seq`: that name is gone
    # in transformers 5.x.  See `hf_compat` for why the choice is made by
    # capability rather than by a version test.
    auto_v2s = auto_model_for_vision2seq()
    cfg = AutoConfig.from_pretrained(backbone_path, trust_remote_code=True)
    if config_only:
        lm = auto_v2s.from_config(
            cfg, trust_remote_code=True,
            attn_implementation={"vision_config": "flash_attention_2"},
        )
    else:
        # SDPA: exact same arithmetic as eager attention, fused kernels. The
        # measured replan spends 88.5% of its 200 ms inside this forward, and
        # this is the only speedup that costs nothing -- IW_ATTN=eager restores
        # the previous path if a kernel ever misbehaves.
        kw = {}
        impl = os.environ.get("IW_ATTN", "sdpa")
        kw["attn_implementation"] = {"vision_config": "flash_attention_2"}
        if impl:
            kw["attn_implementation"].update({"": impl, "text_config": impl})
        lm = auto_v2s.from_pretrained(
            backbone_path, dtype=dtype, device_map=device_map,
            trust_remote_code=True, **kw)
    projection = lm.model.visual.patch_embed.proj
    torch.nn.utils.convert_conv3d_weight_memory_format(projection, torch.channels_last_3d)
    projection.register_forward_pre_hook(
        lambda _module, inputs: (inputs[0].contiguous(memory_format=torch.channels_last_3d),)
    )
    if slot_dim is None:
        slot_dim = SLOT_DIM if spec is None else int(spec.slot_dim)
    if proprio_dim is None:
        proprio_dim = PROPRIO_DIM_PER_ARM
        if spec is not None and getattr(spec, "is_chunk", False):
            proprio_dim = PROPRIO_DIM_WITH_JOINTS
        if spec is not None:
            proprio_dim += int(getattr(spec, "body_dim", 0) or 0)   # G2 waist, see PrimitiveSpec
    if n_slot_positions is None:
        # max(64, s_max), never just s_max: 64 is the shipped table size, and
        # shrinking it for a K=6 run would change the parameter shape of every
        # existing checkpoint for no benefit.
        n_slot_positions = 64 if spec is None else max(64, int(spec.s_max))
    if slotq_cfg is not None:
        # The slotq block's shape is a property of the DATA (how many elements
        # the labels look ahead, how many slot rows a verb owns), so it comes
        # off the spec here rather than from a caller's constant -- the same
        # rule slot_dim follows, for the same reason.
        if spec is None:
            raise ValueError("slotq_cfg needs `spec` (n_elements/n_slots come off it)")
        import dataclasses
        slotq_cfg = dataclasses.replace(
            slotq_cfg, n_elements=int(spec.n_lookahead), n_slots=int(spec.s_max))
    return Qwen3VLPrimitivePolicy(lm, tower_cfg, depth_tower_cfg=depth_tower_cfg,
                                  distill_cfg=distill_cfg,
                                  slot_dim=int(slot_dim), proprio_dim=int(proprio_dim),
                                  n_slot_positions=int(n_slot_positions),
                                  geo_cfg=geo_cfg, n_latent=int(n_latent),
                                  align_cfg=align_cfg, slotq_cfg=slotq_cfg,
                                  n_tracks=2 if spec is None else int(getattr(spec, "n_tracks", 2)))


#: Where LingBot-VLA 2.0's `LingbotVlaV2Policy` keeps its Qwen3-VL. Under this
#: prefix the names are exactly `Qwen3VLForConditionalGeneration`'s own
#: (`model.language_model.*`, `model.visual.*`); the action expert, the
#: distillation heads and the action IO live under sibling prefixes and are
#: never touched here.
LINGBOT_VLM_PREFIX = "model.qwenvl_with_expert.qwenvl."


def load_lingbot_vlm(lm, hf_ckpt_dir: str, log=print) -> int:
    """Initialise the Qwen3-VL backbone from a LingBot-VLA 2.0 `hf_ckpt` dir.

    Arm B of docs/lingbot_primitive_port_plan_20260924.md: the model is BUILT
    from the stock Qwen3-VL-4B-Instruct (config, tokenizer, processor) and only
    its weights are replaced by the VLM half of the lingbot checkpoint, so
    everything downstream (tower, heads, verb init, deploy) is byte-for-byte
    the usual stack. Call it BEFORE `init_verb_embeddings`, which seeds the
    verb table from the backbone's word embeddings.

    Strict by construction: every backbone tensor must be found in the
    checkpoint and every lingbot VLM tensor must land somewhere, except
    `lm_head.weight` when the config ties it to the embedding (lingbot does
    not save the tied copy). A resized vocabulary (lingbot's config says
    257152; the released tensors are still 151936 rows) is sliced back to the
    stock rows rather than resized, so the stock tokenizer keeps its ids.
    Reports the relative weight change on a few probe tensors so a run log
    proves the weights actually moved.
    """
    import json
    from collections import defaultdict

    from safetensors import safe_open

    d = str(hf_ckpt_dir)
    idx_path = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as fh:
            wmap = json.load(fh)["weight_map"]
    else:
        single = os.path.join(d, "model.safetensors")
        if not os.path.exists(single):
            raise FileNotFoundError("no model.safetensors(.index.json) in %s" % d)
        with safe_open(single, framework="pt", device="cpu") as fh:
            wmap = {k: "model.safetensors" for k in fh.keys()}
    by_file: dict[str, list[str]] = defaultdict(list)
    for k, f in wmap.items():
        if k.startswith(LINGBOT_VLM_PREFIX):
            by_file[f].append(k)
    if not by_file:
        raise RuntimeError("%s holds no '%s*' tensors -- not a LingBot-VLA 2.0 hf_ckpt?"
                           % (d, LINGBOT_VLM_PREFIX))

    target = lm.state_dict()
    tied = bool(getattr(lm.config, "tie_word_embeddings", False)
                or getattr(getattr(lm.config, "text_config", None), "tie_word_embeddings", False))
    probe_suffixes = ("language_model.layers.0.self_attn.q_proj.weight",
                      "language_model.layers.35.mlp.down_proj.weight",
                      "language_model.embed_tokens.weight",
                      "visual.patch_embed.proj.weight", "visual.merger.linear_fc2.weight")
    probe = {n: target[n].detach().float().cpu().clone()
             for n in target if n.endswith(probe_suffixes)}

    loaded: set[str] = set()
    unexpected: list[str] = []
    sliced: list[str] = []
    for f, keys in sorted(by_file.items()):
        shard = {}
        with safe_open(os.path.join(d, f), framework="pt", device="cpu") as fh:
            for k in keys:
                name = k[len(LINGBOT_VLM_PREFIX):]
                if name not in target:
                    unexpected.append(name)
                    continue
                t = fh.get_tensor(k)
                want = target[name].shape
                if tuple(t.shape) != tuple(want):
                    resized_vocab = (t.ndim == len(want) and t.ndim >= 1
                                     and tuple(t.shape[1:]) == tuple(want[1:])
                                     and t.shape[0] > want[0]
                                     and ("embed_tokens" in name or "lm_head" in name))
                    if not resized_vocab:
                        raise RuntimeError("%s: shape %s in the checkpoint, %s in the model"
                                           % (name, tuple(t.shape), tuple(want)))
                    t = t[: want[0]]
                    sliced.append(name)
                shard[name] = t.to(target[name].dtype)
        lm.load_state_dict(shard, strict=False)
        loaded.update(shard.keys())
        del shard
    allowed_missing = {"lm_head.weight"} if tied else set()
    missing = sorted(n for n in target if n not in loaded and n not in allowed_missing)
    if missing or unexpected:
        raise RuntimeError("lingbot VLM init from %s: %d backbone tensors not in the checkpoint (%s ...), "
                           "%d checkpoint tensors with no home (%s ...)"
                           % (d, len(missing), missing[:4], len(unexpected), unexpected[:4]))
    if tied and "lm_head.weight" not in loaded:
        lm.tie_weights()
    after = lm.state_dict()
    rel = {n: float((after[n].detach().float().cpu() - v).norm() / (v.norm() + 1e-12))
           for n, v in probe.items()}
    log("[backbone-init] LingBot-VLA 2.0 VLM from %s: %d tensors loaded, %d vocab-sliced, "
        "lm_head %s; relative change vs the stock weights: %s"
        % (d, len(loaded), len(sliced), "tied" if tied else "loaded",
           ", ".join("%s %.3f" % (n.split("model.")[-1], r) for n, r in sorted(rel.items()))))
    if rel and max(rel.values()) < 1e-6:
        raise RuntimeError("lingbot VLM init loaded but nothing changed -- the checkpoint holds "
                           "the stock weights, or the load went to a copy")
    return len(loaded)
