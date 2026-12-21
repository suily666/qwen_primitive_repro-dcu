"""SenseNova-U1 world-action-model expert.

Wraps a ``NEOChatModel`` (with ``forward_mixed`` installed via
``enable_mixed_forward``) and runs a single interleaved sequence

    [text instruction + current observation (+ REASON text) | proprio token |
     cond observation tokens (optional) | noisy future frame tokens]

through the U1 backbone with two parameter pathways:

- understanding (native ``*_proj``): text / observation / REASON / proprio
  tokens, producing the REASON autoregressive CE loss (optional; disabling it
  removes the REASON segment entirely and degenerates to ImageWAM behaviour);
- generation (native ``*_proj_mot_gen`` + ``fm_head``): future-frame pixel
  flow matching, 100% the native U1 recipe (logit-normal t, resolution-scaled
  noise, x-prediction head with v-space MSE). The optional cond section is a
  clean observation frame encoded by this same pathway (t=1), serving as the
  flux2-baseline-style action condition.

In ``act_impl="branch"``, action tokens stay outside the backbone and the
narrow branch reads per-layer hidden states.  In ``act_impl="mot"`` and
``act_impl="gen_fused"``, action tokens form an in-sequence section reading
each layer's native K/V from the und prefix plus a clean t=1
generation-condition section; noisy future video K/V are masked out.  The
two in-sequence modes differ only in which parameters process the act
tokens: "mot" attaches narrow per-layer ``ActMotLayer`` submodules, while
"gen_fused" routes act tokens to the native generation pathway
(``*_proj_mot_gen`` / ``mlp_mot_gen`` / ``norm_mot_gen``) with no extra
backbone modules.  All modes use the ImageWAM action flow-matching
recipe (uniform u + shift-5 sigma and direct v-prediction).

Sequence layout per sample (und prefix is right-padded within the batch):

    <|im_start|>user\n <img>[72 x IMG_CONTEXT]</img> instruction
    <|im_end|>\n<|im_start|>assistant\n [reason tokens + <|im_end|>]
    [proprio token] [72 cond tokens (act_context_from != "und")] [72 gen tokens]
"""

from __future__ import annotations

import contextlib
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from imagewam.utils.logging_config import get_logger

from .rank_probe import probe as rank_probe
from .sensenova_u1_action_pathway import (
    SEG_COT,
    SEG_LATENT,
    SEG_UND,
    TOKEN_TYPE_ACT,
    TOKEN_TYPE_COND,
    TOKEN_TYPE_GEN,
    ActionHead,
    ActionTokenEncoder,
    build_mot_mask,
    build_three_way_mask,
)
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler

logger = get_logger(__name__)

# --- reason fields ---------------------------------------------------------
# Which fields exist at all, and the literal that labels each one inside the
# CoT segment.  The literal doubles as the initialiser for that field's latent
# vectors: seeding them with the field name's token embedding is
# in-distribution for the pretrained LM and converges visibly faster than a
# random start.  v1 enables `grounding` + `subtask` via `reason_fields`; the
# rest of the schema is a CONFIG change, not a reserved slot -- adding a field
# means retraining, so there is no checkpoint compatibility to protect.
REASON_FIELD_SPECS = {
    "grounding": "Grounding",
    "subtask": "Subtask",
    # v4 (scripts/data/build_reason_gt_v4.py).  `phase` already existed in the
    # index and already reached the batch as `reason_phase`, but it was never
    # in `reason_fields`, so it was carried and never trained on.  `delta` is
    # new: the centimetre offset from the current TCP to the next contact
    # point, which is the RELATIVE quantity the RoboTwin failures are made of
    # -- a box in a wide-angle view cannot express "3 cm short".
    #
    # A short classification field belongs FIRST in `reason_fields`: the CoT
    # block is autoregressive, so `Phase` at the top conditions every line
    # after it, whereas the same word inside the Subtask sentence conditions
    # nothing.  That, plus per-field CE staying readable, is why it is a field
    # rather than a word in another field's text.
    "phase": "Phase",
    "delta": "Delta",
    "goal": "Goal",
    "future_state": "Future state",
    "verification": "Verification",
    # --- RoboDojo reason SFT v1 (docs/robodojo_reason_sft_v1.md S2.4) --------
    # Seven fields, ONE lm_head, one contiguous CoT block.  The "Plan head" and
    # "Memory head" of the design doc are not modules: `_build_cot_ids` omits a
    # field's whole line when its text is empty, so gating a head IS emitting or
    # not emitting that line.
    #
    # ORDER IS LOAD-BEARING, and for a second reason beyond conditioning: at
    # inference the host decodes the three short judgement fields first and only
    # continues into `plan` / `memory` when they say a re-decode is due.  That
    # is what makes the long fields cost nothing on the overwhelming majority of
    # steps, so a configured `reason_fields` MUST keep verdict/slot/pointer
    # ahead of plan/memory.
    # exec_verdict, closed set {ongoing, done, observing, failed}.  `observing`
    # is the arm deliberately holding still and watching -- without it those
    # segments read as "executing plan item <pointer>" while nothing is being
    # executed.  `failed` has no source in a success-only demo set; P5's
    # rollout is where it would come from.
    "verdict": "Verdict",
    "slot": "Slot",              # slot_state, closed set (S3.3)
    "pointer": "Pointer",        # plan_pointer
    "assignment": "Assignment",  # this chunk's per-arm division of labour
    "plan": "Plan",              # gated: full list, may hold an unexpanded `?`
    "memory": "Memory",          # gated: semi-restricted key/value store
}

# Qwen3 / NEO-Unify special token ids (see modeling_neo_chat.py docstrings and
# the released tokenizer).
IM_START_ID = 151644  # <|im_start|>
IM_END_ID = 151645    # <|im_end|>
PAD_ID = 151643       # <|endoftext|>
IMG_START_ID = 151670  # <img>
IMG_CONTEXT_ID = 151669  # <IMG_CONTEXT>
IMG_END_ID = 151671  # </img>

# Fixed response prefix that skips the thinking phase, identical to the
# official chat template's `enable_thinking=false` injection
# (chat_template.jinja:102-103) and `_build_t2i_query`'s append_text.
EMPTY_THINK_PREFIX = "<think>\n\n</think>\n\n"
# Mixed-corpus task tag: prepended to every ACTION sample's instruction so
# the model can tell the two request types apart (caption samples are tagged
# by their own question text and never carry this prefix).
ACTION_INSTRUCTION_PREFIX = "ACTION INSTRUCTION:"

# S8.7 history block markers.  Plain text so no new parameters are introduced
# and a decoded prompt reads as what it is.  "Earlier" / "Current" rather than
# a timestamp: the keyframes are unevenly spaced, so any number printed here
# would be a claim the data does not support.
HISTORY_MARKER = "Earlier frames:\n"
OBSERVATION_MARKER = "\nCurrent frames:\n"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SenseNovaU1Expert(nn.Module):
    """ImageWAM-style expert around NEOChatModel for the SenseNova-U1 stack."""

    def __init__(
        self,
        neo_model,
        tokenizer,
        *,
        action_dim: int = 14,
        action_horizon: int = 16,
        act_impl: str = "branch",
        act_context_from: str = "und",
        act_context_detach: bool | None = None,
        proprio_placement: str = "auto",
        act_mot_imagine_decoupled: bool = True,
        # Default OFF, matching configs/model/imagewam_sensenova_u1.yaml. The
        # code default used to be True while the shipped config said false --
        # harmless while the reason segment was just an extra CE term, but the
        # v1 pathway changes the SEQUENCE LAYOUT, so a caller that omits the
        # flag would silently get latent tokens and a CoT tail it never asked
        # for (and, on the in-sequence act layouts, a hard error).
        reason_enabled: bool = False,
        reason_fields=("grounding", "subtask"),
        # 0 = legacy in-prefix reason CE (no latent tokens, no bottleneck).
        # The v1 value lives in configs/model/imagewam_sensenova_u1.yaml; the code
        # default stays 0 so a caller that never asks for the bottleneck cannot
        # be handed a different sequence layout by accident.
        reason_latent_tokens: int = 0,
        # Render the host context (plan + memory) into the und prefix.  OFF by
        # default so the pre-context behaviour is what you get unless you ask:
        # with it off this class produces the identical token layout, which is
        # what makes the with/without ablation a config flip rather than two
        # code paths free to drift apart.
        reason_context_enabled: bool = False,
        max_host_ctx_tokens: int = 96,
        # Latent-query init: "random" keeps PyTorch default init (from-scratch
        # runs); "embedding" initialises each slot from its field-name text
        # embedding mean (the v1 behaviour, kept for warm-start lineages).
        reason_latent_init: str = "random",
        skip_think: bool = True,
        max_reason_tokens: int = 96,
        lambda_video: float = 0.5,
        lambda_action: float = 1.0,
        lambda_reason: float = 0.1,
        # Mixed-corpus caption branch (pure VLM path: image+question -> CE on
        # the caption text; no proprio, no reason latents, no FM heads).
        # lambda_caption=0.0 keeps the branch entirely out of the loss.
        lambda_caption: float = 0.0,
        caption_resize_hw: tuple = (480, 640),  # (H, W); 640x480 -> 30x40 patch grid
        caption_max_tokens: int = 512,
        # 任务类型标签前缀 (混合语料训练用)。空串 = 不加 (所有 2035 之前的
        # checkpoint 及其评测都必须保持空)。
        action_instruction_prefix: str = "ACTION INSTRUCTION:",
        gradient_checkpointing: bool = True,
        proprio_dim: Optional[int] = 14,
        qwen_context_len: int = 128,
        image_size: tuple[int, int] = (288, 256),
        view_sizes=None,
        gen_views: str = "head",
        # --- rolling pooled-keyframe history (S8.7) ------------------------
        # 0 = OFF, and off means the token layout is bit-identical to a build
        # that never had the feature -- an equivalence the consistency test
        # asserts rather than assumes.
        history_frames: int = 0,
        history_pool_hw: tuple[int, int] = (4, 4),
        # Detached by default: the und tower IS trained, so back-propagating
        # through five extra frames would multiply its activation memory for a
        # signal the observation path already supplies.  History is here to
        # CONDITION, not to train the tower a second time.
        history_detach: bool = True,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        act_branch: Optional[nn.Module] = None,
        act_tower: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.neo_model = neo_model
        self.tokenizer = tokenizer

        self.action_dim = action_dim
        self.action_horizon = action_horizon
        # act implementation: "branch" = external narrow branch reading
        # per-layer hidden states (action tokens stay out of the backbone);
        # "mot" = act tokens join the backbone sequence as a narrow third
        # MoT pathway (ActMotLayer per decoder layer) reading the backbone's
        # native K/V, with a latent-imagination section as condition;
        # "gen_fused" = same in-sequence layout as "mot" but act tokens are
        # processed by the native generation pathway parameters (no new
        # backbone modules); "tower" = independent narrow action tower
        # (sensenova_u1_act_tower) reading the backbone's NATIVE per-layer
        # context K/V — the Flux2 action-expert blueprint adapted to U1.5.
        if act_impl not in ("branch", "mot", "gen_fused", "tower"):
            raise ValueError(f"act_impl must be one of branch/mot/gen_fused/tower, got {act_impl!r}")
        self.act_impl = act_impl
        # Which backbone hidden-state slice feeds the act branch as its K/V
        # context: "und" ([prefix | proprio]), "gen" (cond section only), or
        # "both" (concatenated — contiguous, since cond follows the prefix).
        # Branch-mode only for "gen": the tower's context is the native K/V of
        # [0, gen_start), which always starts at the und prefix, so "skip the
        # prefix" is not expressible there and is overridden with a warning.
        # "und" IS expressible for the tower and means something specific: it
        # drops the cond section entirely (`has_cond` in `build_batch`), so the
        # generation branch conditions on the und <img> tokens the way the
        # released U1 does natively, and the tower context becomes the und
        # prefix alone.  See docs/reason_pathway_design.md 13.0f-2.  This used
        # to be coerced to "both" as well, which meant the mode could not be
        # selected at all -- the config loaded and trained WITH cond in silence.
        if act_context_from not in ("und", "gen", "both"):
            raise ValueError(f"act_context_from must be one of und/gen/both, got {act_context_from!r}")
        if act_impl == "tower" and act_context_from == "gen":
            logger.warning(
                "act_context_from='gen' cannot be expressed with act_impl='tower' "
                "(its context is the native K/V of [0, gen_start), which always "
                "starts at the und prefix); using 'both'",
            )
            act_context_from = "both"
        if act_impl not in ("branch", "tower") and act_context_from != "und":
            logger.warning(
                "act_context_from=%s is branch-only; ignored with act_impl=%r",
                act_context_from, act_impl,
            )
        self.act_context_from = act_context_from
        # Where the proprio token sits in the sequence.
        #   "auto" -- the historical, per-impl placement (DEFAULT; every
        #             checkpoint from before this knob existed was trained
        #             with it):
        #               tower         -> cond section, TOKEN_TYPE_COND, so the
        #                                GEN expert's `*_mot_gen` weights
        #                                process it;
        #               branch        -> und prefix, AFTER the reason latents;
        #               mot/gen_fused -> heads the in-sequence act block.
        #   "und"  -- und prefix, BEFORE the reason latents, TOKEN_TYPE_UND.
        #             Two consequences, both intended: the token is processed
        #             by the UND expert (the one a full-finetune run actually
        #             trains -- under `full_finetune_gen=false` the cond
        #             placement feeds proprio into frozen weights), and the
        #             reason latents can attend it, because `allow_und` is
        #             block-causal and being EARLIER is exactly what makes a
        #             key visible.
        # This changes the SEQUENCE LAYOUT, not any parameter shape, so a
        # train/eval mismatch loads clean and yields plausible-but-wrong
        # actions.  `_check_layout_config` stamps and verifies it, same as
        # image geometry and the reason config.
        if proprio_placement not in ("auto", "und"):
            raise ValueError(
                f"proprio_placement must be 'auto' or 'und', got {proprio_placement!r}"
            )
        if proprio_placement == "und" and act_impl in ("mot", "gen_fused"):
            raise NotImplementedError(
                "proprio_placement='und' is not implemented for act_impl="
                f"{act_impl!r}: there the proprio token heads the in-sequence "
                "act block, and relocating it is a separate layout change."
            )
        # `act_context_from="und"` drops the cond section entirely (see
        # `has_cond` in `build_batch`): the generation branch then conditions
        # on the und <img> tokens, which is what the released U1 does natively
        # (`_build_it2i_inputs` encodes the reference image with
        # `gen_model=False`).  For the tower that also removes the only place
        # the historical layout had to put proprio, and the tower has no
        # separate proprio input -- so this combination REQUIRES
        # proprio_placement="und".  Checked here rather than in `build_batch`
        # because eval never calls `build_batch`: otherwise training would
        # refuse but evaluation would silently run without proprioception.
        if (act_impl == "tower" and act_context_from == "und"
                and proprio_placement != "und" and proprio_dim is not None):
            raise ValueError(
                "act_impl='tower' + act_context_from='und' removes the cond "
                "section, leaving nowhere for the proprio token, and the tower "
                "has no separate proprio input -- it would be dropped in "
                "silence. Pass proprio_placement='und' (or proprio_dim=null)."
            )
        self.proprio_placement = proprio_placement
        # None (config default): resolve per act_impl — branch=True (action-loss
        # gradients never enter the backbone; it is trained by the video/reason
        # objectives only, which also saves activation memory), mot/tower=False
        # (gradients flow into the backbone through the native context K/V —
        # for the tower this IS the Flux2 joint-training semantics). Explicit
        # True/False overrides this default for branch/mot/tower. gen_fused
        # has no detach point (the action loss necessarily flows back into the
        # generation pathway that processes the act tokens), so an explicit
        # value is ignored with a warning.
        if act_impl == "gen_fused" and act_context_detach is not None:
            logger.warning(
                "act_context_detach=%s has no effect with act_impl='gen_fused' "
                "(act tokens are processed by the generation pathway itself); ignored",
                act_context_detach,
            )
        if act_context_detach is None:
            act_context_detach = act_impl == "branch"
        self.act_context_detach = bool(act_context_detach)
        # Kept as a checkpoint/config compatibility field.  MoT now always
        # uses the clean t=1 generation condition, matching Flux2/ImageWAM;
        # the old pure-noise imagine branch is no longer emitted.
        self.act_mot_imagine_decoupled = bool(act_mot_imagine_decoupled)
        if act_impl == "mot" and self.act_mot_imagine_decoupled is not True:
            logger.info("act_mot_imagine_decoupled is ignored: MoT uses clean generation condition")
        if act_impl == "branch" and act_branch is None:
            raise ValueError("act_impl='branch' requires an ActBranch module (act_branch=...)")
        if act_impl == "tower" and act_tower is None:
            raise ValueError("act_impl='tower' requires an ActTower module (act_tower=...)")
        # Narrow action branch (sensenova_u1_act_branch.py); None in mot mode
        # (the per-layer ActMotLayer submodules live on the backbone itself).
        self.act_branch = act_branch
        # Independent narrow action tower (sensenova_u1_act_tower.py); only
        # used with act_impl="tower".
        self.act_tower = act_tower
        self.flux_style_action = bool(getattr(act_branch, "is_flux_style", False))
        self.reason_enabled = reason_enabled
        self.reason_fields = tuple(str(f) for f in (reason_fields or ()))
        for f in self.reason_fields:
            if f not in REASON_FIELD_SPECS:
                raise ValueError(
                    f"unknown reason field {f!r}; known: {sorted(REASON_FIELD_SPECS)}"
                )
        self.reason_latent_tokens = int(reason_latent_tokens)
        self.reason_context_enabled = bool(reason_context_enabled)
        self.max_host_ctx_tokens = int(max_host_ctx_tokens)
        self.reason_latent_init = str(reason_latent_init)
        # `reason_latent_tokens == 0` selects the LEGACY behaviour: the reason
        # string is appended to the und prefix and scored there, with no latent
        # tokens and therefore no bottleneck.  It is kept because it is what
        # every pre-v1 checkpoint and the branch/mot/gen_fused smoke tests use;
        # it is NOT the v1 pathway and gives the action tower direct sight of
        # the ground-truth CoT text.
        self.reason_latent_mode = bool(self.reason_enabled and self.reason_latent_tokens > 0)
        if self.reason_latent_mode:
            if str(reason_latent_init) not in ("random", "embedding"):
                raise ValueError(
                    f"reason_latent_init={reason_latent_init!r}; expected 'random' or 'embedding'"
                )
            if not self.reason_fields:
                raise ValueError("reason_enabled=True needs a non-empty `reason_fields`")
            if self.reason_latent_tokens < len(self.reason_fields):
                raise ValueError(
                    f"reason_latent_tokens={self.reason_latent_tokens} < "
                    f"{len(self.reason_fields)} fields: every field needs at least "
                    "one latent vector to carry it"
                )
            if act_impl in ("mot", "gen_fused"):
                # Those layouts put action tokens INSIDE the backbone sequence,
                # so the CoT tail would sit after the act block and `build_mot_mask`
                # would need the same two rules.  Not wired yet; refuse loudly
                # rather than silently training with an unbottlenecked CoT.
                raise NotImplementedError(
                    f"reason_enabled=True is not wired for act_impl={act_impl!r} "
                    "(in-sequence act layout); use 'tower' or 'branch'"
                )
        self.skip_think = skip_think
        self.max_reason_tokens = max_reason_tokens
        self.lambda_video = lambda_video
        self.lambda_action = lambda_action
        self.lambda_reason = lambda_reason
        self.lambda_caption = float(lambda_caption)
        self.caption_resize_hw = (int(caption_resize_hw[0]), int(caption_resize_hw[1]))
        self.caption_max_tokens = int(caption_max_tokens)
        self.action_instruction_prefix = str(action_instruction_prefix or "")
        self.gradient_checkpointing = gradient_checkpointing
        self.proprio_dim = proprio_dim
        self.qwen_context_len = qwen_context_len
        self.image_size = tuple(image_size)

        config = neo_model.config
        self.hidden_size = config.llm_config.hidden_size
        self.patch_size = int(config.vision_config.patch_size)
        self.merge_size = int(1 / neo_model.downsample_ratio)
        self.token_patch_size = self.patch_size * self.merge_size

        # --- per-view geometry -------------------------------------------
        # One view in concat mode (the assembled canvas), one per camera in
        # separate mode. SenseNova-U1's vision tower is natively
        # variable-resolution (NEOVisionEmbeddings loops over a per-image
        # grid_hw), so the views may differ in size.
        if view_sizes is None:
            view_sizes = [self.image_size]
        self.view_sizes = tuple((int(h), int(w)) for h, w in view_sizes)
        if not self.view_sizes:
            raise ValueError("`view_sizes` must contain at least one (H, W) pair")
        self.num_views = len(self.view_sizes)
        for h, w in self.view_sizes:
            if h % self.token_patch_size or w % self.token_patch_size:
                raise ValueError(
                    f"view size {h}x{w} is not divisible by "
                    f"token_patch_size={self.token_patch_size}; pick a "
                    "ROBOTWIN_CAMERA_GEOMETRY whose views (the concat canvas, "
                    f"or each camera in separate mode) are multiples of "
                    f"{self.token_patch_size}"
                )
        self.image_size = self.view_sizes[0]
        # ViT patch grid and post-merge token grid, per view.
        self.view_grids_hw = tuple(
            (h // self.patch_size, w // self.patch_size) for h, w in self.view_sizes
        )
        self.view_token_grids = tuple(
            (h // self.token_patch_size, w // self.token_patch_size)
            for h, w in self.view_sizes
        )
        self.view_num_tokens = tuple(th * tw for th, tw in self.view_token_grids)
        self.num_image_tokens = sum(self.view_num_tokens)
        # Legacy single-view aliases (view 0), still used by the concat path and
        # by everything that assumes one image.
        self.grid_h, self.grid_w = self.view_grids_hw[0]
        self.token_h, self.token_w = self.view_token_grids[0]

        gen_views = str(gen_views)
        if gen_views not in ("head", "all"):
            raise ValueError(f"`gen_views` must be 'head' or 'all', got {gen_views!r}")
        self.gen_views = gen_views
        # Which views the generation branch predicts. After the gen->cond mask
        # fix the video loss reaches every cond view regardless (gen queries
        # attend the whole cond block), so "head" buys the world-model gradient
        # on all views at a flat video-token budget.
        self.gen_view_indexes = (
            tuple(range(self.num_views)) if gen_views == "all" else (0,)
        )
        self.num_gen_tokens = sum(self.view_num_tokens[i] for i in self.gen_view_indexes)

        # --- rolling pooled-keyframe history geometry (S8.7) ---------------
        # History is HEAD-VIEW ONLY and pooled: 5 frames cost 5*16 = 80 tokens
        # against the observation's 288, which is what makes "five more images"
        # affordable at all.
        self.history_frames = int(history_frames)
        self.history_detach = bool(history_detach)
        self.history_pool_hw = (int(history_pool_hw[0]), int(history_pool_hw[1]))
        self.history_enabled = self.history_frames > 0
        # 0 when disabled, so the layout stamp of a history-off build compares
        # equal to every checkpoint written before S8.7 existed.
        self.history_tokens = (
            self.history_pool_hw[0] * self.history_pool_hw[1]
            if self.history_enabled else 0
        )
        if self.history_enabled:
            _th, _tw = self.view_token_grids[0]
            _ph, _pw = self.history_pool_hw
            if _th % _ph or _tw % _pw:
                raise ValueError(
                    f"history_pool_hw={self.history_pool_hw} does not divide the "
                    f"head view's token grid {_th}x{_tw}; average pooling would "
                    "have to drop or duplicate a row of tokens"
                )
            self.history_pool_kernel = (_th // _ph, _tw // _pw)
            # `get_thw_indexes` divides grid_hw by the merge factor to recover
            # the token grid, so the ViT-patch grid a history block declares is
            # the POOLED grid times merge_size -- NOT the 24x32 the tower
            # actually saw.  Getting this wrong does not raise: it hands the
            # history tokens (h, w) rotary positions that disagree with how
            # many IMG_CONTEXT slots the block occupies, and the only symptom
            # is a model that reads history as noise.
            self.history_grid_hw = (_ph * self.merge_size, _pw * self.merge_size)
        else:
            self.history_pool_kernel = None
            self.history_grid_hw = None

        # FM hyper-parameters (defaults match the released 8B-MoT config.json).
        self.p_mean = float(getattr(config, "P_mean", -0.8))
        self.p_std = float(getattr(config, "P_std", 0.8))
        self.t_eps = float(getattr(config, "t_eps", 0.05))
        self.noise_scale = float(getattr(config, "noise_scale", 1.0))
        self.noise_scale_mode = str(getattr(config, "noise_scale_mode", "resolution"))
        self.noise_scale_base_image_seq_len = float(getattr(config, "noise_scale_base_image_seq_len", 64))
        self.noise_scale_max_value = float(getattr(config, "noise_scale_max_value", 8.0))
        self.add_noise_scale_embedding = bool(getattr(config, "add_noise_scale_embedding", False))

        # Required by get_thw_indexes / generate.
        neo_model.img_context_token_id = IMG_CONTEXT_ID

        # Legacy branch/MoT use the U1-width action IO modules.  The opt-in
        # Flux-style branch owns its 1024-wide encoder, timestep modulation,
        # and AdaLN action head inside ``ActionDiTFlux2``; the tower likewise
        # owns its 1024-wide encoder / t_proj / head inside ``ActTower``.
        # Constructing a second 4096-wide pair would both waste memory and
        # make the trainable policy accidentally optimize the wrong path.
        if self.flux_style_action or act_impl == "tower":
            self.action_token_encoder = None
            self.action_head = None
        else:
            self.action_token_encoder = ActionTokenEncoder(
                action_dim, self.hidden_size, max_steps=max(64, action_horizon)
            )
            self.action_head = ActionHead(self.hidden_size, action_dim)
        # Action flow matching follows the ImageWAM recipe (same scheduler
        # class as the flux2/omnigen2 stacks).
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps, shift=action_train_shift
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps, shift=action_infer_shift
        )
        if proprio_dim is not None:
            self.proprio_encoder = nn.Linear(proprio_dim, self.hidden_size)
        else:
            self.proprio_encoder = None
        self._build_reason_modules()
        # The expert's own modules are created in torch default fp32 while the
        # pretrained backbone is bf16 — cast them so the mixed forward runs in
        # one dtype (the backbone never goes through a dtype .to()).
        _module_dtype = self._embed_dtype()
        if self.reason_latent_embed is not None:
            self.reason_latent_embed.to(_module_dtype)
        if self.action_token_encoder is not None:
            self.action_token_encoder.to(_module_dtype)
        if self.action_head is not None:
            self.action_head.to(_module_dtype)
        if self.proprio_encoder is not None:
            self.proprio_encoder.to(_module_dtype)
        if self.act_branch is not None:
            self.act_branch.to(_module_dtype)
        if self.act_tower is not None:
            self.act_tower.to(_module_dtype)

        self.register_buffer(
            "_img_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "_img_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False
        )

    # ------------------------------------------------------------------
    # small helpers
    # ------------------------------------------------------------------
    def _device(self) -> torch.device:
        return self.neo_model.device

    def _embed_dtype(self) -> torch.dtype:
        return self.neo_model.get_input_embeddings().weight.dtype

    def _vision_dtype(self) -> torch.dtype:
        return self.neo_model.vision_model.embeddings.patch_embedding.weight.dtype

    def _lm_model(self):
        return self.neo_model.language_model.model

    def _encode_text(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _image_noise_scale(self, view: int = 0) -> float:
        """Resolution-dependent noise scale (modeling_neo_chat.py:1533-1540).

        Native U1.5 derives this from the token count of the *single* image
        being generated, so it is per-view here rather than from the total
        across views.
        """
        noise_scale = self.noise_scale
        if self.noise_scale_mode in ("resolution", "dynamic", "dynamic_sqrt"):
            scale = math.sqrt(
                self.view_num_tokens[view] / self.noise_scale_base_image_seq_len
            )
            noise_scale = scale * noise_scale
            if self.noise_scale_mode == "dynamic_sqrt":
                noise_scale = math.sqrt(noise_scale)
        return min(noise_scale, self.noise_scale_max_value)

    def _grid_hw(self, batch_size: int, device, view: int = 0) -> torch.Tensor:
        gh, gw = self.view_grids_hw[view]
        return torch.tensor([[gh, gw]] * batch_size, device=device)

    def _prefix_grid_hw(self, device, n_hist: int = 0) -> torch.Tensor:
        """[n_hist + num_views, 2] ViT patch grids, one row per <img> block in
        the und prefix -- the shape `get_thw_indexes` expects for a multi-image
        prompt.

        History blocks come FIRST and declare the pooled grid, matching the
        order `_prefix_token_ids` emits them in.  The rows are positional: a
        mismatched order silently mis-assigns every (h, w).
        """
        rows = [self.history_grid_hw] * int(n_hist) + list(self.view_grids_hw)
        return torch.tensor(rows, device=device, dtype=torch.long)

    @staticmethod
    def _as_view_list(images) -> list:
        """Accept a single [B,3,H,W] tensor, a list of per-view tensors, or a
        stacked [B,V,3,h,w] tensor (only valid when all views share a size)."""
        if isinstance(images, (list, tuple)):
            return list(images)
        if images.ndim == 5:
            return [images[:, v] for v in range(images.shape[1])]
        return [images]

    def _normalize_image(self, img: torch.Tensor) -> torch.Tensor:
        """[-1, 1] -> [0, 1] -> ImageNet-normalized (matches the official
        understanding-path preprocessing)."""
        x = (img + 1.0) / 2.0
        return (x - self._img_mean.to(x.device, x.dtype)) / self._img_std.to(x.device, x.dtype)

    def _image_patch_pixels(self, img: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] -> [B * grid_h * grid_w, 3*patch^2] channel-first patch
        vectors, the 2D layout NEOVisionModel expects (modeling_neo_vit.py:227)."""
        patches = self.neo_model.patchify(img, self.patch_size, channel_first=True)
        return patches.reshape(-1, patches.shape[-1])

    def _encode_observation(self, images) -> torch.Tensor:
        """Reference frame(s) -> [B, sum(view_num_tokens), hidden] understanding-
        path embeddings that replace the IMG_CONTEXT placeholder embeddings.

        Views are encoded one at a time and concatenated along the token axis.
        The vision tower has no cross-patch attention (``NEOVisionModel.forward``
        is patch-embed + 2D RoPE + the 2x2 merge conv), so per-view calls are
        numerically identical to one packed call with a mixed ``grid_hw`` -- and
        far easier to keep correct.
        """
        views = self._as_view_list(images)
        if len(views) != self.num_views:
            raise ValueError(
                f"expected {self.num_views} observation view(s), got {len(views)}"
            )
        feats = []
        for v, img in enumerate(views):
            B = img.shape[0]
            pixel_values = self._image_patch_pixels(self._normalize_image(img)).to(
                self._vision_dtype()
            )
            out = self.neo_model.extract_feature(
                pixel_values, grid_hw=self._grid_hw(B, img.device, view=v)
            )
            feats.append(out.view(B, self.view_num_tokens[v], -1))
        return torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]

    def _pool_history(self, feats: torch.Tensor) -> torch.Tensor:
        """[N, head_view_tokens, h] -> [N, history_tokens, h] by average pooling
        the token GRID (12x16 -> 4x4 in 3x4 blocks at the shipped geometry).

        Pooling happens after the tower, on token features, not on pixels: a
        downscaled image would change what the ViT sees, while this keeps every
        history frame's features numerically identical to the ones that frame
        produced when it WAS the observation, then averages them.  That is the
        property the train/deploy alignment argument rests on (S8.7.3).
        """
        N, n_tok, D = feats.shape
        th, tw = self.view_token_grids[0]
        assert n_tok == th * tw, f"history feats {n_tok} != head grid {th}x{tw}"
        x = feats.view(N, th, tw, D).permute(0, 3, 1, 2)
        x = F.avg_pool2d(x, kernel_size=self.history_pool_kernel)
        return x.permute(0, 2, 3, 1).reshape(N, self.history_tokens, D)

    def _encode_history(self, frames: torch.Tensor, lengths) -> list[torch.Tensor]:
        """[B, S, 3, H, W] padded history pixels -> B tensors [k_b*hist_tok, h].

        A fixed `B x history_frames` block goes through the tower in ONE call
        on every rank, whatever `lengths` says; the surplus rows are encoded
        and thrown away.  The tower has no cross-patch attention, so a packed
        call is numerically identical to per-frame calls (same argument as
        `_encode_observation`), and a fixed block keeps the call's shape --
        not just its count -- independent of the data a rank happened to draw.
        See the comment at the padding below for what that cost us.

        Returns a per-sample list, not a padded tensor, because the count is
        genuinely variable -- an episode's first step has none.  Padding never
        reaches the model; see `RobotVideoDataset._pad_history`.
        """
        B, S = int(frames.shape[0]), int(frames.shape[1])
        if S > self.history_frames:
            raise ValueError(
                f"batch carries {S} history slots but the model was built with "
                f"history_frames={self.history_frames}; the extra frames would "
                "be dropped in silence"
            )
        want = tuple(self.view_sizes[0])
        got = (int(frames.shape[-2]), int(frames.shape[-1]))
        if got != want:
            # The cache is head-view frames at the head view's final size.  In
            # concat mode "view 0" is the assembled canvas instead, so the two
            # disagree and the pooling assert downstream would report it as a
            # token-count mismatch -- true, but three steps removed from the
            # cause.
            raise ValueError(
                f"history frame size {got} != head view {want}; the keyframe "
                "cache was extracted for a different camera geometry (it is "
                "head-view, separate mode -- concat mode has no head view)"
            )
        lens = [max(0, min(int(v), S)) for v in lengths.reshape(-1).tolist()]
        device = frames.device
        empty = torch.zeros(0, self.hidden_size, device=device, dtype=self._embed_dtype())
        # ❗The tower call below must happen on EVERY rank, even when this rank's
        # whole batch happens to start at an episode boundary and carries no
        # history.  Returning early instead skips a module -- and under
        # parameter-sharded training that module's all-gather is a COLLECTIVE.
        # A rank that skips it desynchronises the whole job: NCCL then waits
        # forever on a collective the other ranks already issued, or issues one
        # with a mismatched size.  Neither raises; the job simply hangs until
        # the watchdog kills it 10 minutes later.  So: encode one throwaway
        # frame and drop the result.  `history_len` still gates what the model
        # actually SEES, which is the thing that matters numerically.
        # Encode a FIXED B x history_frames block on every rank, always.
        #
        # Making the call COUNT rank-invariant (the earlier dry-run fix) was
        # not enough: `lens` is data (4 near an episode start, 5 mid-episode)
        # and it used to set the packed tensor's LENGTH too, so the tower ran
        # on a differently shaped input per rank.  Under sharded training that
        # is not a numerical detail -- job 769 (2026-08-28) deadlocked inside
        # this call with a clean split: the 14 ranks carrying 5 frames never
        # came out, the 2 carrying 4 passed straight through, and every rank
        # agreed on every module call count at the checkpoint just before it.
        #
        # Padding costs one wasted frame-encode per short row and buys a shape
        # that cannot depend on which episode a rank happened to draw.
        # `lens` still gates what the model SEES, via the slice below.
        K = int(self.history_frames)
        if S >= K:
            padded = frames[:, :K]
        elif S == 0:
            padded = frames.new_zeros((B, K) + tuple(frames.shape[2:]))
        else:
            # Repeat the last real frame rather than zeros: a zero image is
            # far out of distribution for the tower, and these rows are
            # discarded anyway.
            padded = torch.cat(
                [frames, frames[:, -1:].expand(B, K - S, *frames.shape[2:])], dim=1
            )
        flat = padded.reshape(B * K, *tuple(frames.shape[2:]))
        gh, gw = self.view_grids_hw[0]
        n = B * K
        with torch.no_grad() if self.history_detach else contextlib.nullcontext():
            pixel_values = self._image_patch_pixels(
                self._normalize_image(flat.float())
            ).to(self._vision_dtype())
            feats = self.neo_model.extract_feature(
                pixel_values,
                grid_hw=torch.tensor([[gh, gw]] * n, device=device),
            ).view(n, self.view_num_tokens[0], -1)
            pooled = self._pool_history(feats).to(self._embed_dtype())
        # Rows are now at fixed stride K, so the slice is positional -- no
        # running offset that depends on other rows' lengths.
        out = []
        for b in range(B):
            k = lens[b]
            if not k:
                out.append(empty)
                continue
            out.append(
                pooled[b * K : b * K + k].reshape(k * self.history_tokens, -1)
            )
        return out

    def _encode_noisy_image(
        self, z_img: torch.Tensor, t: torch.Tensor, noise_scale: float, view: int = 0
    ) -> torch.Tensor:
        """Noisy image [B, 3, h, w] + timestep t [B] -> generation-path token
        embeddings [B, view_num_tokens[view], hidden] (mirrors the
        _t2i_predict_v call side, modeling_neo_chat.py:1559-1572)."""
        B = z_img.shape[0]
        n_tok = self.view_num_tokens[view]
        pixel_values = self._image_patch_pixels(z_img).to(self._vision_dtype())
        feats = self.neo_model.extract_feature(
            pixel_values, gen_model=True, grid_hw=self._grid_hw(B, z_img.device, view=view)
        ).view(B, n_tok, -1)
        t_expanded = t.repeat_interleave(n_tok)
        t_emb = self.neo_model.fm_modules["timestep_embedder"](t_expanded).view(
            B, n_tok, -1
        )
        if self.add_noise_scale_embedding:
            ns = torch.full_like(t_expanded, noise_scale / self.noise_scale_max_value)
            t_emb = t_emb + self.neo_model.fm_modules["noise_scale_embedder"](ns).view(
                B, n_tok, -1
            )
        return feats + t_emb.to(feats.dtype)

    def _apply_fm_head(self, hidden: torch.Tensor, t: torch.Tensor, view: int = 0) -> torch.Tensor:
        """hidden [B, N, hidden] -> x-prediction [B, N, 3*token_patch^2].

        `N` is a SINGLE view's token count: the pixel head is a conv stack over
        one 2D token grid, so multi-view generation must call this once per view
        rather than once on the concatenated grid.
        """
        token_h, token_w = self.view_token_grids[view]
        fm_head = self.neo_model.fm_modules["fm_head"]
        if getattr(self.neo_model, "use_pixel_head", False):
            # U1.5 ConvDecoder (pixel head): run the conv stack on the 2D
            # token grid, then fold back to per-token [p, q, c] patch
            # vectors (modeling_neo_chat.py:593-608). Layout matches
            # patchify(..., channel_first=False), so x/v targets line up.
            B, N, H = hidden.shape
            p = self.token_patch_size
            if N != token_h * token_w:
                raise ValueError(
                    f"_apply_fm_head expects one view's tokens ({token_h}x{token_w}"
                    f"={token_h * token_w}), got {N}"
                )
            img_2d = hidden.view(B, token_h, token_w, H).permute(0, 3, 1, 2).contiguous()
            decoded = fm_head(img_2d)
            decoded = decoded.view(B, 3, token_h, p, token_w, p)
            decoded = torch.einsum("b c h p w q -> b h w p q c", decoded)
            return decoded.reshape(B, N, 3 * p * p)
        if self.neo_model.use_deep_fm_head:
            B, N, H = hidden.shape
            return fm_head(hidden.reshape(B * N, H), t.repeat_interleave(N)).view(B, N, -1)
        return fm_head(hidden)

    def _sample_fm_timestep(self, batch_size: int, device) -> torch.Tensor:
        """Logit-normal timestep, one per sample (float32)."""
        u = torch.randn(batch_size, device=device, dtype=torch.float32) * self.p_std + self.p_mean
        return torch.sigmoid(u)

    # ------------------------------------------------------------------
    # reason pathway (S3 latent tokens, S2.2 mask, S4.1 fields)
    # ------------------------------------------------------------------
    def _build_reason_modules(self) -> None:
        """The only new backbone-side module is an nn.Embedding(K, hidden).

        It is a QUERY, not a bias: a single global vector would be a constant
        offset and carry nothing.  These K vectors occupy real sequence
        positions at the end of the und prefix, so they attend the image and
        the instruction, and it is their OUTPUT hidden states that the action
        tower reads (the BLIP-2 / DETR object-query role).
        """
        # REMOVED 2026-08-26: `reason_presence_head`, an nn.Linear(hidden, 2) on
        # the grounding latent.  It was the only per-field head in the codebase,
        # and per-field heads do not survive contact with pretraining: the
        # corpus there is ordinary text, which cannot supervise them, so the
        # head would arrive at that stage either dead or actively harmful.  What
        # it expressed is already in the text -- `n/a` is a SUPERVISED real
        # answer, not a missing-value marker (build_reason_index_v2.py) -- and
        # its one genuine advantage, a calibrated probability without decoding,
        # is recoverable by reading the logit of the target token at that
        # position.  See docs/robodojo_reason_sft_v1.md S2.2.
        if not self.reason_latent_mode:
            self.reason_latent_embed = None
            return
        K = self.reason_latent_tokens
        self.reason_latent_embed = nn.Embedding(K, self.hidden_size)
        self._init_reason_latents()
    def latent_field_slots(self) -> list[str]:
        """Latent slot -> field name, an even split of K over the fields.

        Grouping by field is what makes the per-group ablation (S10) possible:
        drop one group's vectors and see what the action metric loses.
        """
        n_field, K = len(self.reason_fields), self.reason_latent_tokens
        if not n_field or not K:
            return []
        return [self.reason_fields[min(i * n_field // K, n_field - 1)] for i in range(K)]

    @torch.no_grad()
    def _init_reason_latents(self) -> None:
        # random: keep nn.Embedding's default init. The slot->field mapping is
        # still what latent_field_slots() says; only the starting values differ.
        if self.reason_latent_init != "embedding":
            return
        embed = self.neo_model.get_input_embeddings()
        for slot, field in enumerate(self.latent_field_slots()):
            ids = self._encode_text(REASON_FIELD_SPECS[field])
            if not ids:
                continue
            vec = embed(torch.tensor(ids, device=embed.weight.device)).mean(0)
            self.reason_latent_embed.weight[slot].copy_(vec.to(
                self.reason_latent_embed.weight.dtype))

    @staticmethod
    def _sample_reason_fields(sample: dict, b: int) -> dict:
        """Pull one sample's per-field reason annotation out of the batch.

        The dataset emits FLAT keys (`reason_grounding`, `reason_subtask`, ...)
        rather than a nested dict so that torch's default collate keeps them as
        plain lists of strings.  An empty string means "this field is not
        supervised for this sample" -- see `_cot_token_ids`.
        """
        out = {}
        for key, val in sample.items():
            if isinstance(key, str) and key.startswith("reason_") and val is not None:
                v = val[b] if not isinstance(val, str) else val
                out[key[len("reason_"):]] = v
        return out

    def _cot_token_ids(self, fields: dict) -> tuple[list[int], list[int], list[int]]:
        """(input ids, CE labels, per-token field index) for the CoT tail.

        Layout: `<|im_start|>assistant\n` then one `Name: value\n` line per
        supervised field, then `<|im_end|>`.  The opening header is labelled
        -100 on purpose: it gives the first PREDICTED token a hidden state to
        be produced from, and that state -- being inside the CoT segment --
        can only see the latent tokens.  Without it the first field token
        would be predicted from the last GEN token's hidden state, which reads
        everything.

        A field with an empty string is OMITTED, not filled with a placeholder.
        `grounding` is empty exactly when we could not produce a usable box
        (`ignore`, or an episode-level exclusion): there is no ground truth, so
        there must be no gradient AND no invented tokens for the later lines to
        condition on.  `n/a` is a different thing entirely -- a real answer,
        supervised like any other (S4.3).
        """
        ids = [IM_START_ID] + self._encode_text("assistant\n")
        labels = [-100] * len(ids)
        field_of = [-1] * len(ids)
        for fi, name in enumerate(self.reason_fields):
            text = (fields.get(name) or "").strip()
            if not text:
                continue
            line = self._encode_text(f"{REASON_FIELD_SPECS[name]}: {text}\n")
            budget = self.max_reason_tokens - len(ids)
            if budget <= 0:
                break
            line = line[:budget]
            ids += line
            labels += line
            field_of += [fi] * len(line)
        ids.append(IM_END_ID)
        labels.append(IM_END_ID)
        field_of.append(-1)
        return ids, labels, field_of

    def _check_reason_index(self, sample) -> None:
        """Refuse a legacy reason index when the latent pathway is on.

        `_load_reason_index` picks the format by CONTENT, so pointing
        REASON_ANNOTATIONS_DIR at a v0/v1 index does not error -- it yields one
        opaque `reason_text` per segment and no per-field annotation.  Every
        CoT target would then be empty and `loss_reason` would sit at exactly
        0 while the run looked perfectly healthy.

        The discriminator is the dataset's explicit `reason_index_kind`.  The
        older test asked whether the per-field KEYS were absent, which stopped
        working once every lookup path was made to emit the same key set -- a
        change forced by job 358, where the inconsistent key set crashed
        `default_collate` after 17760 steps.
        """
        kinds = sample.get("reason_index_kind") or []
        if isinstance(kinds, str):
            kinds = [kinds]
        if any(k == "legacy" for k in kinds):
            raise ValueError(
                "reason latent mode was given a LEGACY (v0/v1) reason index: it "
                "carries one opaque `reason_text` per segment and no per-field "
                "annotation, so every CoT target would be empty and `loss_reason` "
                "would sit at exactly 0 while the run looked healthy.  Point "
                "`data.*.reason_annotations_dir` (REASON_ANNOTATIONS_DIR) at an "
                "index built by scripts/sensenova_u1/build_reason_index_v2.py."
            )
        # Belt and braces: a configured field the dataset never emits must fail
        # loudly rather than silently score nothing.
        missing = [f for f in self.reason_fields if f"reason_{f}" not in sample]
        if missing:
            present = sorted(
                k for k in sample if isinstance(k, str) and k.startswith("reason_")
            )
            raise ValueError(
                "reason latent mode needs per-field annotations, but this batch "
                f"is missing {['reason_' + f for f in missing]} (present: {present}). "
                "Two different causes look identical here:\n"
                "  * the field is not in `data.*.reason_index_fields` "
                "(REASON_INDEX_FIELDS) -- the dataset simply never emits it. "
                "`model.reason_fields` must be a SUBSET of that list.\n"
                "  * the index on disk has no such field -- e.g. `delta` needs a "
                "v4 index (scripts/data/build_reason_gt_v4.py); v2/v3 indexes "
                "carry grounding/subtask/phase/task_key only.\n"
                "Check `data.*.reason_annotations_dir` (REASON_ANNOTATIONS_DIR) "
                "points at the right build before changing the field lists."
            )

    def _prefix_token_ids(
        self, user_text: str, host_ctx_text: str = "", n_hist: int = 0
    ) -> list[int]:
        """<|im_start|>user\n <img>...IMG_CONTEXT...</img>\n text [+ host context]
        <|im_end|>\n<|im_start|>assistant\n[<think>\n\n</think>\n\n]

        The host context (plan list + memory store) goes AFTER the instruction
        and inside the SAME user turn: it is state the host is telling the
        model, not something the model said, and keeping it in one turn means
        the token layout is unchanged when the context is empty -- so enabling
        the feature cannot shift positions for the samples that have no context
        yet (every episode's first segment).
        """
        ids = [IM_START_ID] + self._encode_text("user\n")
        if n_hist:
            # Marked with TEXT, not a new learned embedding: it costs no
            # parameters, stays in the backbone's pretrained distribution, and
            # shows up verbatim when a prompt is decoded for debugging.
            # Emitted only when there IS history, so a sample with none gets a
            # prefix byte-identical to a run with the feature off -- which is
            # what makes "start of episode" and "history dropped for cost" the
            # same code path, with no empty-slot embedding to train.
            ids += self._encode_text(HISTORY_MARKER)
            for _ in range(n_hist):
                ids += (
                    [IMG_START_ID]
                    + [IMG_CONTEXT_ID] * self.history_tokens
                    + [IMG_END_ID]
                )
            ids += self._encode_text(OBSERVATION_MARKER)
        # official chat prepends '<image>\n' to the user text (modeling_neo_chat.py:1845)
        # One <img>...</img> block per view. get_thw_indexes then gives each
        # block its own `t` slot and its own (h, w) origin -- the encoding the
        # backbone was pretrained with for multi-image prompts.
        for n_tok in self.view_num_tokens:
            ids += [IMG_START_ID] + [IMG_CONTEXT_ID] * n_tok + [IMG_END_ID]
        ids += self._encode_text("\n")
        ids += self._encode_text(user_text)[: self.qwen_context_len]
        if self.reason_context_enabled and host_ctx_text:
            # Truncated, not dropped: a context that outgrew the budget is
            # still mostly right, and its FIRST lines are the plan, which is
            # what `pointer` refers to.  Dropping the whole block on overflow
            # would leave the pointer aimed at something invisible.
            ids += self._encode_text("\n" + host_ctx_text)[: self.max_host_ctx_tokens]
        ids += [IM_END_ID] + self._encode_text("\n") + [IM_START_ID] + self._encode_text("assistant\n")
        if self.skip_think:
            # Pin an empty think block as the response prefix so the model
            # skips the thinking phase (official enable_thinking=false
            # mechanism); stays in-distribution for the pretrained backbone.
            ids += self._encode_text(EMPTY_THINK_PREFIX)
        return ids

    # ------------------------------------------------------------------
    # multi-view layout helpers (shared by training and inference so the two
    # can never drift apart on the rotary ladder)
    # ------------------------------------------------------------------
    def _view_rotary_block(self, view_indexes, device) -> torch.Tensor:
        """[3, sum(n_tok)] rotary indexes for a run of image blocks.

        Row 0 is the t OFFSET (0 for the first block, 1 for the next, ...) --
        the caller adds the per-sample base. Rows 1/2 are each view's own
        (h, w) grid restarted at 0, matching `get_thw_indexes`.
        """
        t_off, hs, ws = [], [], []
        for slot, v in enumerate(view_indexes):
            th, tw = self.view_token_grids[v]
            idx = torch.arange(th * tw, device=device, dtype=torch.long)
            t_off.append(torch.full((th * tw,), slot, device=device, dtype=torch.long))
            hs.append(idx // tw)
            ws.append(idx % tw)
        return torch.stack([torch.cat(t_off), torch.cat(hs), torch.cat(ws)])

    def _proprio_slots(self, has_proprio: bool, has_cond: bool, in_seq_mode: bool):
        """(n_prop, n_prop_cond) -- proprio tokens in the und prefix vs cond.

        Pure arithmetic on the config, extracted from `build_batch` so the
        layout can be unit-tested on CPU without standing up an 8B model
        (same reason `_check_reason_index` was extracted).
        """
        if not has_proprio or in_seq_mode:
            return 0, 0  # mot/gen_fused: proprio heads the act block instead
        if self.proprio_placement == "und":
            return 1, 0
        if self.act_impl == "tower":
            if not has_cond:
                # There is no cond section to carry it and the tower has no
                # separate proprio input, so "auto" here used to drop proprio
                # in silence.  No checkpoint was ever trained this way (every
                # tower run uses act_context_from=both), so fail fast instead.
                raise ValueError(
                    "act_impl='tower' with act_context_from='und' leaves no "
                    "cond section to carry the proprio token, and the tower "
                    "has no separate proprio input -- it would be dropped "
                    "silently. Pass proprio_placement='und'."
                )
            return 0, 1
        return 1, 0

    def _prefix_offsets(self, prefix_len: int, n_latent: int, n_prop: int):
        """(latent_start, prop_slot, cond_start) for the und-prefix extension.

        The window [prefix_len, prefix_len + n_latent + n_prop) carries the
        reason latents and, when the layout puts it there, the proprio token.
        Its LENGTH is order-independent, so cond/gen/act offsets are the same
        under either placement -- the only thing the order changes is who can
        attend whom, which is the point.
        """
        prop_first = self.proprio_placement == "und"
        return (
            prefix_len + (n_prop if prop_first else 0),   # latent_start
            prefix_len if prop_first else prefix_len + n_latent,  # prop_slot
            prefix_len + n_latent + n_prop,               # cond_start
        )

    def _prefix_t_offsets(self, n_latent: int, n_prop: int):
        """(lat_t0, prop_t_off): t rungs, relative to the text-only t_max.

        The first latent sits at `text_t_max + lat_t0` and proprio at
        `text_t_max + prop_t_off`; both blocks together always consume
        n_latent + n_prop rungs, so `prefix_t_max` is placement-invariant.
        """
        if self.proprio_placement == "und":
            return 1 + n_prop, 1
        return 1, n_latent + 1

    def _t_ladder(self, prefix_t_max, has_cond: bool):
        """(cond_t, gen_t, act_t) t-axis bases.

        The cond section spans one slot per view, the gen section one slot per
        generated view, and the action block sits after both. With a single
        view this reproduces the historical ladder exactly
        (cond = t_max+1, gen = t_max+2, act = t_max+3).

        Args:
            prefix_t_max: the last t slot used by everything before the cond
                section -- i.e. the und prefix AND the proprio token when it
                gets its own slot. Callers must fold the proprio slot in
                themselves (`build_batch` does it at `prefix_t_max + n_prop`,
                `_prepare_prefix` reserves it while building the prefix);
                taking `n_prop` here as well would double-count it.
        """
        cond_t = prefix_t_max + 1
        gen_t = cond_t + (self.num_views if has_cond else 0)
        act_t = gen_t + len(self.gen_view_indexes)
        return cond_t, gen_t, act_t

    @staticmethod
    def _sample_views(sample: dict, num_views: int, device):
        """Pull the per-view videos out of a batch dict.

        `video_views` is what the separate-camera dataset path emits; `video`
        alone is the concatenated single-canvas contract. Asking for more than
        one view without `video_views` is a configuration error (the dataset
        would silently supply the head camera only), so it fails loudly.
        """
        views = sample.get("video_views")
        if views is None:
            if num_views != 1:
                raise ValueError(
                    f"model expects {num_views} views but the batch has no "
                    "`video_views`; set data.*.robotwin_camera_mode=separate"
                )
            return [sample["video"].to(device)]
        views = list(views)
        if len(views) != num_views:
            raise ValueError(
                f"model expects {num_views} views, batch has {len(views)}"
            )
        return [v.to(device) for v in views]

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def build_batch(self, sample: dict) -> dict:
        """Assemble the interleaved batch: embeddings, token types, rotary
        indexes, 4D attention mask, CE labels and FM targets."""
        device = self._device()
        videos = self._sample_views(sample, self.num_views, device)
        video = videos[0]
        B = video.shape[0]
        refs = [v[:, :, 0].float() for v in videos]
        targets = [v[:, :, -1].float() for v in videos]
        ref = refs[0]

        # --- understanding-path observation embeddings (one block per view) ---
        obs_embeds = self._encode_observation(refs)  # [B, sum(n_tok_v), h]
        rank_probe.checkpoint("post-observation")

        # --- rolling pooled-keyframe history (S8.7) ------------------------
        # Both directions are HARD ERRORS rather than silent no-ops.  The
        # failure this guards against is the one that already cost a build:
        # an artifact produced and never consumed looks exactly like an
        # artifact that did not help.
        hist_frames = sample.get("history_frames")
        if hist_frames is not None and not self.history_enabled:
            raise ValueError(
                "batch carries `history_frames` but the model was built with "
                "history_frames=0 -- the frames would be silently ignored and "
                "the run would read as 'history did not help'"
            )
        if self.history_enabled and hist_frames is None:
            raise ValueError(
                f"model was built with history_frames={self.history_frames} but "
                "the batch has no `history_frames`; set "
                "`data.*.history_keyframes` so the dataset emits it"
            )
        hist_embeds = None
        hist_lens = [0] * B
        if self.history_enabled:
            hist_lens = [
                max(0, min(int(v), int(hist_frames.shape[1])))
                for v in sample["history_len"].reshape(-1).tolist()
            ]
            if rank_probe.active:
                rank_probe.record("hist.lens", list(hist_lens))
                rank_probe.record("hist.sum", int(sum(hist_lens)))
                rank_probe.record("hist.dry_run", not any(hist_lens))
                rank_probe.record("hist.frames_shape", tuple(hist_frames.shape))
                rank_probe.checkpoint("pre-history")
            hist_embeds = self._encode_history(
                hist_frames.to(device), sample["history_len"]
            )
            rank_probe.checkpoint("post-history")

        # --- generation-path flow matching (native U1 recipe), per generated
        # view. `gen_views="head"` predicts view 0 only.  Gen attention is
        # per-view isolated (build_three_way_mask `allow_gen`): each gen view
        # reads the non-image und keys plus ITS OWN view's clean image
        # (und <img> block, and cond slice when one exists) -- never another
        # view's noisy gen block. ---
        rank_probe.checkpoint("pre-gen")
        t = self._sample_fm_timestep(B, device)
        t_img = t.view(B, 1, 1, 1)
        gen_embed_parts, z_imgs = [], []
        for v in self.gen_view_indexes:
            ns_v = self._image_noise_scale(view=v)
            noise_v = torch.randn(targets[v].shape, device=device, dtype=torch.float32) * ns_v
            z_v = t_img * targets[v] + (1 - t_img) * noise_v
            gen_embed_parts.append(self._encode_noisy_image(z_v, t, ns_v, view=v))
            z_imgs.append(z_v)
        gen_embeds = (
            torch.cat(gen_embed_parts, dim=1) if len(gen_embed_parts) > 1 else gen_embed_parts[0]
        )

        # --- clean generation condition: the reference frame encoded by the
        # generation pathway at t=1.  MoT action tokens use this section as
        # their observation K/V context, exactly like the Flux2/ImageWAM
        # action expert.  The noisy future-video block ALSO attends this
        # condition (build_mot_mask joint; build_three_way_mask per-view: each
        # gen view reads only its own cond slice), which is what makes the
        # video objective train the very features the action pathway reads --
        # the Flux2 coupling.  cond queries still never see the gen block, so
        # the act context K/V remain train/infer invariant. ---
        in_seq_mode = self.act_impl in ("mot", "gen_fused")
        has_cond = in_seq_mode or self.act_context_from != "und"
        if has_cond:
            ones = torch.ones(B, device=device)
            cond_parts = [
                self._encode_noisy_image(
                    refs[v], ones, self._image_noise_scale(view=v), view=v
                )
                for v in range(self.num_views)
            ]
            cond_embeds = torch.cat(cond_parts, dim=1) if len(cond_parts) > 1 else cond_parts[0]

        x32 = torch.cat(
            [self.neo_model.patchify(targets[v], self.token_patch_size)
             for v in self.gen_view_indexes],
            dim=1,
        )
        z32 = torch.cat(
            [self.neo_model.patchify(z, self.token_patch_size) for z in z_imgs], dim=1
        )
        v32 = (x32 - z32) / (1 - t.view(B, 1, 1)).clamp_min(self.t_eps)

        # --- action-pathway flow matching (ImageWAM recipe: uniform u with
        # shift-5 sigma, direct v-prediction target eps - action) ---
        action = sample["action"].to(device).float()
        horizon = action.shape[1]
        eps = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(B, device, torch.float32)
        z_a = self.train_action_scheduler.add_noise(action, eps, timestep_action)
        v_a = self.train_action_scheduler.training_target(action, eps, timestep_action)
        if self.flux_style_action or self.act_impl == "tower":
            # Flux2 action expert consumes raw noisy actions and an integer
            # scheduler timestep; its own ``time_in`` + per-block Modulation
            # implements the timestep conditioning. The tower likewise
            # consumes raw noisy actions (its own encoder + shared pretrained
            # timestep embedder handle the timestep conditioning).
            act_embeds = None
        else:
            act_embeds = self.action_token_encoder(z_a.to(self.action_token_encoder.proj.weight.dtype))
            # The shared U1 TimestepEmbedder was pretrained on t in [0, 1]; feed
            # sigma = timestep / num_train_timesteps to stay in-distribution.
            sigma_a = timestep_action / float(self.train_action_scheduler.num_train_timesteps)
            act_t_emb = self.neo_model.fm_modules["timestep_embedder"](sigma_a).unsqueeze(1)
            act_embeds = act_embeds + act_t_emb.to(act_embeds.dtype)

        # --- proprio token (optional, part of the und prefix) ---
        proprio = sample.get("proprio")
        has_proprio = self.proprio_encoder is not None and proprio is not None
        if has_proprio:
            proprio = proprio.to(device).float()[:, 0]  # [B, proprio_dim]
            proprio_embeds = self.proprio_encoder(
                proprio.to(self.proprio_encoder.weight.dtype)
            ).unsqueeze(1)  # [B, 1, h]

        # --- per-sample text prefix ---------------------------------------
        # The CoT supervision segment used to live HERE, appended straight to
        # the und prefix.  It now goes to the very TAIL of the sequence (S2.3):
        # once it is write-only and reads only the latents, a mid-sequence
        # position buys nothing, and the tail is the only place a cached
        # decoder could ever continue from.
        instructions = sample["instruction"]
        # 任务类型标签 (可配置, 默认空 = 不注入, 兼容所有无前缀 checkpoint):
        # 混合语料训练时设为 "ACTION INSTRUCTION:" 让模型显式区分动作/描述请求。
        _pfx = getattr(self, "action_instruction_prefix", "")
        if _pfx:
            instructions = [
                f"{_pfx} {t}" if not str(t).startswith(_pfx) else t
                for t in (instructions if isinstance(instructions, list) else [instructions])
            ]
        host_ctxs = sample.get("reason_host_ctx") or [""] * B
        prefix_ids: list[list[int]] = [
            self._prefix_token_ids(
                instructions[b], str(host_ctxs[b] or ""), n_hist=hist_lens[b]
            )
            for b in range(B)
        ]
        # Legacy path (reason_latent_tokens=0): the reason string rides in the
        # prefix and is scored there.
        prefix_labels: list[list[int]] = [[-100] * len(ids) for ids in prefix_ids]
        if self.reason_enabled and not self.reason_latent_mode:
            reason_texts = sample.get("reason_text") or [""] * B
            for b in range(B):
                text = (reason_texts[b] or "").strip()
                if not text:
                    continue
                r_ids = self._encode_text(text)[: self.max_reason_tokens] + [IM_END_ID]
                prefix_ids[b] = prefix_ids[b] + r_ids
                prefix_labels[b] = prefix_labels[b] + r_ids
        prefix_len = max(len(ids) for ids in prefix_ids)

        # --- CoT supervision segment (sequence tail) ----------------------
        cot_ids: list[list[int]] = []
        cot_labels: list[list[int]] = []
        cot_fields: list[list[int]] = []
        if self.reason_latent_mode:
            # Fail fast on the v0/v2 reason-index mismatch.  `_load_reason_index`
            # picks the format by CONTENT, so pointing REASON_ANNOTATIONS_DIR at
            # a legacy v0/v1 index does not error -- it just yields the old
            # single opaque `reason_text` and none of the per-field keys.  Every
            # CoT target would then be empty, `loss_reason` would sit at exactly
            # 0, and the run would look healthy while training no reason pathway
            # at all.  Kept in its own method so it can be unit-tested without
            # standing up an 8B model -- this defect class keeps recurring
            # precisely because nothing cheap exercises it.
            self._check_reason_index(sample)
            for b in range(B):
                c_ids, c_lab, c_fld = self._cot_token_ids(
                    self._sample_reason_fields(sample, b)
                )
                cot_ids.append(c_ids)
                cot_labels.append(c_lab)
                cot_fields.append(c_fld)
        n_cot = max((len(c) for c in cot_ids), default=0)
        # Proprio placement: see `proprio_placement` in __init__.
        n_prop, n_prop_cond = self._proprio_slots(has_proprio, has_cond, in_seq_mode)
        n_cond = (self.num_image_tokens if has_cond else 0) + n_prop_cond
        n_tok = self.num_gen_tokens
        # The latent tokens sit at the END of the und prefix: the action
        # context slice is [0, gen_start), so the tower reads them with zero
        # extra plumbing, and everything after them shifts one t rung per
        # latent (see `prefix_t_max` below).  Under proprio_placement="und"
        # the proprio token is inserted AHEAD of them; the prefix still grows
        # by exactly
        # n_latent + n_prop, so every downstream offset is unchanged and the
        # only difference is the order inside that window -- which is the
        # whole point, since that order decides whether the latents can
        # attend proprio.
        n_latent = self.reason_latent_tokens if self.reason_latent_mode else 0
        latent_start, prop_slot, cond_start = self._prefix_offsets(
            prefix_len, n_latent, n_prop
        )
        lat_t0, prop_t_off = self._prefix_t_offsets(n_latent, n_prop)
        gen_start = cond_start + n_cond
        gen_end = gen_start + n_tok
        if in_seq_mode:
            # [und prefix | clean cond | noisy future video | act (proprio +
            # noisy actions, trailing)].  This is the Flux2/ImageWAM MoT
            # layout shared by act_impl="mot" and "gen_fused": act reads
            # und+cond K/V, while video never sees cond or act.  The legacy
            # imagine/decoupled option is intentionally not part of the
            # active path (kept only for config compatibility).
            video_start, video_end = gen_start, gen_end
            n_act = (1 if has_proprio else 0) + horizon
            act_start = video_end
            seq_len = act_start + n_act
        else:
            # Action tokens never enter the backbone sequence; the backbone
            # runs [und | cond | gen] only and the narrow act branch reads
            # per-layer hidden states as its K/V context.
            video_start, video_end = gen_start, gen_end
            seq_len = gen_end + n_cot

        input_ids = torch.full((B, prefix_len), PAD_ID, dtype=torch.long)
        prefix_valid = torch.zeros(B, prefix_len, dtype=torch.bool)
        prefix_thw: list[torch.Tensor] = []
        prefix_label_rows: list[torch.Tensor] = []
        prefix_t_max = torch.zeros(B, dtype=torch.long)
        for b in range(B):
            len_b = len(prefix_ids[b])
            input_ids[b, :len_b] = torch.tensor(prefix_ids[b], dtype=torch.long)
            prefix_valid[b, :len_b] = True
            prefix_label_rows.append(torch.tensor(prefix_labels[b], dtype=torch.long))
            # t/h/w indexes of the (unpadded) text+image prefix, exactly the
            # official get_thw_indexes layout.  `grid_hw` is per-row now: rows
            # differ in how many history blocks they carry.
            grid_hw = self._prefix_grid_hw("cpu", n_hist=hist_lens[b])
            thw = self.neo_model.get_thw_indexes(torch.tensor(prefix_ids[b], dtype=torch.long), grid_hw)
            prefix_thw.append(thw)
            prefix_t_max[b] = thw[0].max()
        # Keep the text-only maximum: the latents number their own t rungs from
        # it, and the cond/gen/act ladder then starts after BOTH the latents and
        # the proprio slot.  Folding them in twice would silently collide.
        text_t_max = prefix_t_max.clone()
        prefix_t_max = prefix_t_max + n_latent + n_prop

        input_ids = input_ids.to(device)
        prefix_valid = prefix_valid.to(device)

        # --- assemble the full sequence ---
        embed_dtype = self._embed_dtype()
        inputs_embeds = torch.zeros(B, seq_len, self.hidden_size, device=device, dtype=embed_dtype)
        type_tensor = torch.zeros(B, seq_len, dtype=torch.long, device=device)
        # Second axis, orthogonal to `type_tensor` (S2.2): every reason token is
        # still TOKEN_TYPE_UND for MoT routing, but they differ in what they may
        # attend to.
        seg_tensor = torch.full((B, seq_len), SEG_UND, dtype=torch.long, device=device)
        # Per-token view id (-1 = not an image token), consumed by
        # `build_three_way_mask`'s per-view gen isolation.  Filled below for
        # the und <img> blocks, the cond image slices and the gen blocks.
        view_tensor = torch.full((B, seq_len), -1, dtype=torch.long, device=device)
        labels = torch.full((B, seq_len), -100, dtype=torch.long, device=device)
        field_ids = torch.full((B, seq_len), -1, dtype=torch.long, device=device)
        if self.reason_enabled and not self.reason_latent_mode:
            for b, row in enumerate(prefix_label_rows):
                labels[b, :row.numel()] = row.to(device)
        indexes = torch.zeros(B, 3, seq_len, dtype=torch.long, device=device)
        pad_mask = torch.ones(B, seq_len, dtype=torch.bool, device=device)
        pad_mask[:, :prefix_len] = prefix_valid

        text_embeds = self.neo_model.get_input_embeddings()(input_ids)
        ctx_mask = input_ids == IMG_CONTEXT_ID
        # Every row's prefix holds one <img> block per view, in view order
        # (`_prefix_token_ids`), preceded by its own variable number of pooled
        # history blocks.  `text_embeds[ctx_mask]` flattens row-major, so the
        # replacement has to be built in exactly that order, per row.
        n_hist_tok = self.history_tokens * sum(hist_lens)
        assert int(ctx_mask.sum()) == B * self.num_image_tokens + n_hist_tok, (
            "every prefix row must carry exactly one <img> block per view, "
            "plus history_len pooled history blocks"
        )
        prefix_view_vec = torch.cat([
            torch.full((n,), v, dtype=torch.long, device=device)
            for v, n in enumerate(self.view_num_tokens)
        ])
        if hist_embeds is None:
            img_flat = obs_embeds.reshape(-1, self.hidden_size).to(embed_dtype)
            view_flat = prefix_view_vec.repeat(B)
        else:
            img_flat = torch.cat(
                [torch.cat([hist_embeds[b].to(embed_dtype), obs_embeds[b].to(embed_dtype)], dim=0)
                 for b in range(B)],
                dim=0,
            )
            # History tokens keep view id -1, i.e. "not one of the current
            # timestep's view images".  That is not a shortcut: `view_tensor`
            # exists so a gen view cannot read ANOTHER view's clean image of
            # the frame it is being asked to predict.  A history frame is
            # strictly in the past and leaks nothing about the target, so every
            # gen view may attend it -- tagging it view 0 would instead hide the
            # head-view history from the wrist gen views for no reason.
            view_flat = torch.cat(
                [torch.cat([
                    torch.full((self.history_tokens * hist_lens[b],), -1,
                               dtype=torch.long, device=device),
                    prefix_view_vec,
                ]) for b in range(B)],
                dim=0,
            )
        text_embeds[ctx_mask] = img_flat
        inputs_embeds[:, :prefix_len] = text_embeds
        view_tensor[:, :prefix_len][ctx_mask] = view_flat
        for b in range(B):
            len_b = len(prefix_ids[b])
            indexes[b, :, :len_b] = prefix_thw[b].to(device)

        # --- reason latent tokens (S3) -------------------------------------
        # Each gets its OWN t rung.  This is not cosmetic: und attention is
        # block-bidirectional within a shared t (`t_j == t_i`), so latents
        # sharing one slot would be mutually visible AND permutation-invariant
        # -- the same trap `build_batch` already asserts against for act tokens.
        # Distinct rungs also keep them strictly after the text, so no prefix
        # token can read them backwards.
        if n_latent:
            sl_lat = slice(latent_start, latent_start + n_latent)
            # Read through the module's FORWARD, not off `.weight`.
            #
            # `nn.Embedding(K, h)` indexed by arange(K) is exactly `.weight`,
            # but DeepSpeed ZeRO-3 materialises a parameter only in its
            # module's pre-forward hook.  A parameter read as DATA stays
            # partitioned and comes back as a 0-element tensor, which killed
            # job 770 here with `expanded size (4096) must match existing size
            # (0)`.  Going through the module also keeps autograd and the
            # post-forward release working, which a manual
            # `GatheredParameters` around the read would not.
            lat_ids = torch.arange(n_latent, device=device)
            inputs_embeds[:, sl_lat] = self.reason_latent_embed(lat_ids).unsqueeze(0).to(
                embed_dtype
            )
            seg_tensor[:, sl_lat] = SEG_LATENT
            indexes[:, 0, sl_lat] = text_t_max.to(device).unsqueeze(1) + lat_t0 + torch.arange(
                n_latent, device=device, dtype=indexes.dtype
            ).unsqueeze(0)
            assert indexes[0, :, sl_lat].unique(dim=1).shape[1] == n_latent, (
                "reason latent tokens must have distinct rotary positions"
            )

        if n_prop:
            # type_tensor is already TOKEN_TYPE_UND (0) and seg_tensor SEG_UND
            # at this slot, which is what we want: proprio is routed by the und
            # expert and is an ordinary und key, not a reason token.
            inputs_embeds[:, prop_slot] = proprio_embeds[:, 0].to(embed_dtype)
            indexes[:, 0, prop_slot] = text_t_max.to(device) + prop_t_off

        prefix_t_max_dev = prefix_t_max.to(device)
        # One t slot per cond view, then one per generated view, then act.
        # Shared with inference through `_t_ladder` so the two cannot drift.
        cond_t, gen_t, act_t_base = self._t_ladder(prefix_t_max_dev, has_cond)
        cond_rot = self._view_rotary_block(range(self.num_views), device)
        gen_rot = self._view_rotary_block(self.gen_view_indexes, device)
        if has_cond:
            n_cond_img = n_cond - n_prop_cond
            sl = slice(cond_start, cond_start + n_cond_img)
            inputs_embeds[:, sl] = cond_embeds.to(embed_dtype)
            type_tensor[:, sl] = TOKEN_TYPE_COND
            indexes[:, 0, sl] = cond_t.unsqueeze(1) + cond_rot[0].unsqueeze(0)
            indexes[:, 1, sl] = cond_rot[1].unsqueeze(0)
            indexes[:, 2, sl] = cond_rot[2].unsqueeze(0)
            # Cond image slices carry their view id; the proprio slot below
            # stays -1 (non-image), so every gen view may still attend it.
            off_v = cond_start
            for v in range(self.num_views):
                view_tensor[:, off_v:off_v + self.view_num_tokens[v]] = v
                off_v += self.view_num_tokens[v]
            if n_prop_cond:
                # Proprio rides the cond section (generation pathway) on the
                # LAST cond view's t slot with a grid-external h index, so it
                # shares a slot without colliding with any image token's
                # (h, w). With one view this is the historical placement.
                last_h = self.view_token_grids[self.num_views - 1][0]
                p_slot = cond_start + n_cond_img
                inputs_embeds[:, p_slot] = proprio_embeds[:, 0].to(embed_dtype)
                type_tensor[:, p_slot] = TOKEN_TYPE_COND
                indexes[:, 0, p_slot] = cond_t + (self.num_views - 1)
                indexes[:, 1, p_slot] = last_h
                indexes[:, 2, p_slot] = 0
        # Gen blocks carry their view id (shared by both layouts below).
        off_v = gen_start
        for v in self.gen_view_indexes:
            view_tensor[:, off_v:off_v + self.view_num_tokens[v]] = v
            off_v += self.view_num_tokens[v]
        if in_seq_mode:
            sl = slice(video_start, video_end)
            inputs_embeds[:, sl] = gen_embeds.to(embed_dtype)
            type_tensor[:, sl] = TOKEN_TYPE_GEN
            indexes[:, 0, sl] = gen_t.unsqueeze(1) + gen_rot[0].unsqueeze(0)
            indexes[:, 1, sl] = gen_rot[1].unsqueeze(0)
            indexes[:, 2, sl] = gen_rot[2].unsqueeze(0)
            # act section: [proprio token | noisy action tokens]. The whole block
            # shares one t slot (after cond + video), but each act token gets its
            # own index on the h axis so RoPE can tell the horizon steps apart —
            # act tokens are mutually visible and non-causal (`build_mot_mask`),
            # so without this the chunk would be permutation-invariant in
            # attention. Mirrors the Flux2 action expert, which numbers action
            # steps via `build_action_ids` (`action_dit_flux2.py`).
            act_t = act_t_base
            if has_proprio:
                inputs_embeds[:, act_start] = proprio_embeds[:, 0].to(embed_dtype)
            inputs_embeds[:, act_start + (1 if has_proprio else 0):] = act_embeds.to(embed_dtype)
            type_tensor[:, act_start:] = TOKEN_TYPE_ACT
            indexes[:, 0, act_start:] = act_t.unsqueeze(1)
            indexes[:, 1, act_start:] = torch.arange(
                n_act, device=device, dtype=indexes.dtype
            ).unsqueeze(0)  # w stays 0
            # Guard against regressing to a single shared slot for the block.
            assert indexes[0, :, act_start:].unique(dim=1).shape[1] == n_act, (
                "act tokens must have distinct rotary positions"
            )
            act_indexes = None  # in-sequence; rotary indexes live in `indexes`
            # Padded action steps (episode-end boundary duplicates) must not
            # be visible as attention keys for the valid action tokens —
            # otherwise they leak a spurious "steps-to-go" signal. The
            # proprio slot stays valid.
            if sample.get("action_is_pad") is not None:
                pad_mask[:, act_start + (1 if has_proprio else 0):] = (
                    ~sample["action_is_pad"].to(device=device, dtype=torch.bool)
                )
        else:
            sl = slice(gen_start, gen_end)
            inputs_embeds[:, sl] = gen_embeds.to(embed_dtype)
            type_tensor[:, sl] = TOKEN_TYPE_GEN
            indexes[:, 0, sl] = gen_t.unsqueeze(1) + gen_rot[0].unsqueeze(0)
            indexes[:, 1, sl] = gen_rot[1].unsqueeze(0)
            indexes[:, 2, sl] = gen_rot[2].unsqueeze(0)

            # Act token rotary indexes feed the ActBranch directly (they never
            # enter the backbone); the act t index keeps the training convention
            # of gen_t + 1.  Each act token gets its own h-axis index so RoPE
            # can tell the horizon steps apart — the act block is bidirectional,
            # so a single shared slot would make it permutation-invariant in
            # attention (same convention as the in-sequence mot layout; the
            # learned step embedding does not give attention any relative-
            # position signal on its own).
            act_indexes = torch.zeros(B, 3, horizon, dtype=torch.long, device=device)
            act_indexes[:, 0, :] = act_t_base.unsqueeze(1)
            act_indexes[:, 1, :] = torch.arange(horizon, device=device, dtype=torch.long).unsqueeze(0)

        # --- CoT supervision segment at the sequence tail (S2.3) -----------
        cot_start, cot_end = seq_len - n_cot, seq_len
        if n_cot:
            cot_input = torch.full((B, n_cot), PAD_ID, dtype=torch.long, device=device)
            cot_valid = torch.zeros(B, n_cot, dtype=torch.bool, device=device)
            for b in range(B):
                nb = len(cot_ids[b])
                cot_input[b, :nb] = torch.tensor(cot_ids[b], dtype=torch.long, device=device)
                labels[b, cot_start:cot_start + nb] = torch.tensor(
                    cot_labels[b], dtype=torch.long, device=device)
                field_ids[b, cot_start:cot_start + nb] = torch.tensor(
                    cot_fields[b], dtype=torch.long, device=device)
                cot_valid[b, :nb] = True
            sl_cot = slice(cot_start, cot_end)
            inputs_embeds[:, sl_cot] = self.neo_model.get_input_embeddings()(cot_input).to(embed_dtype)
            seg_tensor[:, sl_cot] = SEG_COT
            pad_mask[:, sl_cot] = cot_valid
            # Ordinary causal text rungs, continuing after the act block.
            _, _, _act_t = self._t_ladder(prefix_t_max.to(device), has_cond)
            indexes[:, 0, sl_cot] = _act_t.unsqueeze(1) + 1 + torch.arange(
                n_cot, device=device, dtype=indexes.dtype
            ).unsqueeze(0)

        if in_seq_mode:
            attn_mask = build_mot_mask(indexes[:, 0], type_tensor, pad_mask)
        else:
            attn_mask = build_three_way_mask(
                indexes[:, 0], type_tensor, pad_mask, seg_tensor=seg_tensor,
                view_tensor=view_tensor,
            )

        # act context slice within the backbone sequence: "und" -> [prefix |
        # proprio]; "gen" -> cond section only; "both" -> [prefix | proprio |
        # cond] (contiguous, so a single slice covers it). Branch mode only.
        ctx_start = cond_start if self.act_context_from == "gen" else 0
        batch = {
            "inputs_embeds": inputs_embeds,
            "type_tensor": type_tensor,
            "indexes": indexes,
            "attn_mask": attn_mask,
            "labels": labels,
            "field_ids": field_ids,
            "seg_tensor": seg_tensor,
            "prefix_len": prefix_len,
            "latent_start": latent_start,
            "n_latent": n_latent,
            "cot_start": cot_start,
            "cot_end": cot_end,
            "presence": (
                sample["reason_presence"].to(device)
                if torch.is_tensor(sample.get("reason_presence")) else None
            ),
            # [B] 1.0 on samples the loader geometrically augmented. Their
            # grounding labels moved with the pixels but their joint actions
            # did not, so the action and video terms must not read them.
            # Absent (None) on every corpus and config that does not produce
            # them, which is the pre-2026-09-04 behaviour exactly.
            "perception_only": (
                sample["perception_only"].to(device).float()
                if torch.is_tensor(sample.get("perception_only")) else None
            ),
            "gen_start": gen_start,
            "gen_end": gen_end,
            "video_start": video_start,
            "video_end": video_end,
            "horizon": horizon,
            "t": t,
            "z32": z32,
            "v32": v32,
            "timestep_action": timestep_action,
            # Per-block adaLN vector for the act-MoT pathway (None for the
            # flux-style expert, which owns its time_in/Modulation stack;
            # for act_impl="gen_fused", whose act tokens carry the timestep
            # embedding on their input embeddings like the video tokens; and
            # for act_impl="tower", which owns its input-embedding timestep
            # conditioning inside ActTower).
            "act_t_vec": None if (self.flux_style_action or self.act_impl in ("gen_fused", "tower")) else act_t_emb,
            # act tokens are routed to the generation pathway parameters
            # (act_impl="gen_fused"); False keeps the legacy routing.
            "act_in_gen": self.act_impl == "gen_fused",
            "v_a": v_a,
            "action_is_pad": sample.get("action_is_pad"),
            "action_dim_is_pad": sample.get("action_dim_is_pad"),
            "image_is_pad": sample.get("image_is_pad"),
        }
        if in_seq_mode:
            # Action positions within the act section (skip the proprio slot).
            batch["act_start"] = act_start + (1 if has_proprio else 0)
            batch["act_end"] = seq_len
        else:
            if self.flux_style_action or self.act_impl == "tower":
                batch["action_noisy"] = z_a
            else:
                batch["act_embeds"] = act_embeds.to(embed_dtype)
            batch["act_indexes"] = act_indexes
            batch["ctx_start"] = ctx_start
            batch["ctx_end"] = gen_start
            batch["ctx_pad_mask"] = pad_mask[:, ctx_start:gen_start]
            batch["ctx_type_tensor"] = type_tensor[:, ctx_start:gen_start]
        for key in ("action_is_pad", "action_dim_is_pad", "image_is_pad"):
            if batch[key] is not None:
                batch[key] = batch[key].to(device)

        # --- rank-divergence probe (no-op unless IMAGEWAM_RANK_PROBE=1) ----
        # Everything here is DATA-dependent, i.e. free to differ per rank; a
        # config-only value would be identical by construction and is not
        # worth a wire round trip.  See `rank_probe` for why this beats
        # eliminating candidates one re-queued job at a time.
        if rank_probe.active:
            rank_probe.record("batch.B", B)
            rank_probe.record("batch.seq_len", seq_len)
            rank_probe.record("batch.prefix_len", prefix_len)
            rank_probe.record("batch.n_cot", n_cot)
            rank_probe.record("batch.n_cot_empty_rows", sum(1 for c in cot_ids if not c))
            rank_probe.record("batch.n_latent", n_latent)
            rank_probe.record("batch.n_prop", n_prop)
            rank_probe.record("batch.n_prop_cond", n_prop_cond)
            rank_probe.record("batch.n_cond", n_cond)
            rank_probe.record("batch.horizon", horizon)
            rank_probe.record("batch.has_cond", bool(has_cond))
            rank_probe.record("batch.has_proprio", bool(has_proprio))
            rank_probe.record("batch.in_seq_mode", bool(in_seq_mode))
            rank_probe.record("batch.hist_lens_sum", int(sum(hist_lens)))
            rank_probe.record("batch.hist_any", bool(any(hist_lens)))
            # The pad tensors flip whole loss branches between the masked and
            # unmasked reductions; None-vs-present is the part that matters.
            for key in ("action_is_pad", "action_dim_is_pad", "image_is_pad"):
                rank_probe.record(f"batch.{key}_present", batch[key] is not None)
            rank_probe.record(
                "batch.prefix_labels_any",
                any(any(x != -100 for x in row) for row in prefix_labels),
            )
            rank_probe.record(
                "batch.cot_labels_any",
                any(any(x != -100 for x in row) for row in cot_labels),
            )
        return batch

    def _forward_losses(self, batch: dict) -> tuple[torch.Tensor, dict]:
        in_seq_mode = self.act_impl in ("mot", "gen_fused")
        if in_seq_mode:
            # Backbone runs [und | clean cond | video | act]: act tokens are
            # processed in-sequence — by the per-layer ActMotLayer submodules
            # (act_impl="mot", reading the backbone's native K/V detached per
            # act_context_detach) or by the generation pathway itself
            # (act_impl="gen_fused", act_in_gen=True).
            hidden = self._lm_model().forward_mixed(
                batch["inputs_embeds"],
                batch["type_tensor"],
                batch["indexes"],
                batch["attn_mask"],
                gradient_checkpointing=self.gradient_checkpointing,
                act_detach=self.act_context_detach,
                act_t_vec=batch.get("act_t_vec"),
                act_in_gen=batch["act_in_gen"],
            )
        elif self.act_impl == "tower":
            # Backbone runs [und | cond | gen]; each layer's NATIVE context
            # K/V (post qk-norm, post RoPE; und prefix + cond slice) feed the
            # action tower — the Flux2 joint-attention computation split into
            # two towers.
            hidden, layer_kvs = self._lm_model().forward_mixed(
                batch["inputs_embeds"],
                batch["type_tensor"],
                batch["indexes"],
                batch["attn_mask"],
                gradient_checkpointing=self.gradient_checkpointing,
                return_layer_kv=True,
            )
        else:
            # Backbone runs [und | cond | gen]; per-layer residual streams
            # feed the act branch as its K/V context.
            hidden, layer_hiddens = self._lm_model().forward_mixed(
                batch["inputs_embeds"],
                batch["type_tensor"],
                batch["indexes"],
                batch["attn_mask"],
                gradient_checkpointing=self.gradient_checkpointing,
                return_layer_hidden=True,
            )
        B = hidden.shape[0]

        # --- L_video: fm_head x-prediction -> v-space MSE (official recipe,
        # modeling_sensenovavl_chat_mot.py:1445-1480; the official per-token
        # 1/sqrt(L) weights cancel in the weighted mean at fixed resolution,
        # so the batch loss is a plain token mean) ---
        gen_hidden = hidden[:, batch["video_start"] : batch["video_end"]]
        # The pixel head is a conv stack over ONE 2D token grid, so multi-view
        # generation decodes view by view and concatenates in the same order
        # `build_batch` stacked x32/z32/v32.
        if len(self.gen_view_indexes) == 1:
            x_pred = self._apply_fm_head(gen_hidden, batch["t"], view=self.gen_view_indexes[0])
        else:
            parts, off = [], 0
            for v in self.gen_view_indexes:
                n_v = self.view_num_tokens[v]
                parts.append(
                    self._apply_fm_head(gen_hidden[:, off : off + n_v], batch["t"], view=v)
                )
                off += n_v
            x_pred = torch.cat(parts, dim=1)
        v_pred = (x_pred.float() - batch["z32"]) / (1 - batch["t"].view(B, 1, 1)).clamp_min(self.t_eps)
        token_loss = F.mse_loss(v_pred, batch["v32"], reduction="none").mean(dim=-1)  # [B, n_tok]
        # Episode-end windows supervise on a duplicated final frame
        # (image_is_pad); excluding them matches the action-loss pad semantics
        # and avoids reinforcing a "predict a static terminal frame" bias.
        per_sample_video = token_loss.mean(dim=1)  # [B]
        # A MULTIPLICATIVE mask, never a branch that skips the term. When a
        # rank's whole batch is perception-only the weight is zero everywhere
        # and the loss is 0.0 -- but `action_head` and the video path still
        # produced a (zero) gradient, so every rank contributes the same
        # gradient buckets. Skipping the term instead removes those parameters
        # from the graph on that rank only, which is precisely the
        # data-dependent divergence ZeRO-2 deadlocks on (see `reason_scored`
        # below, and the 2026-08-28 note in trainer.py).
        po = batch.get("perception_only")
        keep = (1.0 - po.to(dtype=per_sample_video.dtype).reshape(-1)
                ) if po is not None else None

        image_is_pad = batch.get("image_is_pad")
        if image_is_pad is not None:
            video_valid = (~image_is_pad[:, -1]).to(dtype=per_sample_video.dtype)
        else:
            video_valid = torch.ones_like(per_sample_video)
        if keep is not None:
            video_valid = video_valid * keep
        loss_video = (per_sample_video * video_valid).sum() / video_valid.sum().clamp_min(1.0)

        # --- L_action: ActionHead direct v-prediction with the ImageWAM
        # pad-mask semantics + shift-5 training weight
        # (imagewam.py:2281-2300, 2403-2412) ---
        horizon = batch["horizon"]
        if in_seq_mode:
            # Action positions of the in-sequence act section (final hidden
            # already passed through norm_mot_act — or norm_mot_gen for
            # act_impl="gen_fused" — inside forward_mixed).
            act_hidden = hidden[:, batch["act_start"] : batch["act_end"]]
            v_pred_a = self.action_head(act_hidden)
        elif self.act_impl == "tower":
            ctx_end = batch["ctx_end"]
            ctx_kvs = [(k[:, :, :ctx_end], v[:, :, :ctx_end]) for k, v in layer_kvs]
            if self.act_context_detach:
                # Default for the tower is False (gradients flow into the
                # backbone through the native K/V — the Flux2 joint-training
                # semantics); True is available as an ablation.
                ctx_kvs = [(k.detach(), v.detach()) for k, v in ctx_kvs]
            v_pred_a = self.act_tower(
                batch["action_noisy"],
                batch["timestep_action"],
                ctx_kvs,
                batch["ctx_pad_mask"],
                batch["act_indexes"],
                act_key_pad=batch.get("action_is_pad"),
                gradient_checkpointing=self.gradient_checkpointing,
            )
        else:
            ctx_start, ctx_end = batch["ctx_start"], batch["ctx_end"]
            ctx_hiddens = [h[:, ctx_start:ctx_end] for h in layer_hiddens]
            if self.act_context_detach:
                # Action-loss gradients never enter the backbone: it is trained
                # by the video/reason objectives only (gen LoRA by the video
                # loss, und LoRA by the REASON CE), which also saves activation
                # memory. Set act_context_detach=False to let the action loss
                # train the LoRA adapters through the context slice.
                ctx_hiddens = [h.detach() for h in ctx_hiddens]
            if self.flux_style_action:
                # Flux2's action stream remains independent from the U1
                # sequence and joins only through per-layer context K/V.
                action_pre = self.act_branch.prepare_action(
                    batch["action_noisy"],
                    # Match the existing Flux2 training path exactly: pass
                    # the scheduler timestep in its native [0, 1000] scale.
                    # Flux2 inference separately converts its schedule to the
                    # unit interval, so keep that convention unchanged below.
                    batch["timestep_action"].to(batch["action_noisy"].dtype),
                )
                act_hidden = self.act_branch(
                    action_pre,
                    ctx_hiddens,
                    batch["indexes"][:, :, ctx_start:ctx_end],
                    batch["ctx_pad_mask"],
                    batch["ctx_type_tensor"],
                )
                v_pred_a = self.act_branch.post_action(act_hidden, action_pre)
            else:
                act_hidden = self.act_branch(
                    batch["act_embeds"],
                    ctx_hiddens,
                    batch["ctx_pad_mask"],
                    batch["act_indexes"],
                    batch["indexes"][:, :, ctx_start:ctx_end],
                    gradient_checkpointing=self.gradient_checkpointing,
                )
                v_pred_a = self.action_head(act_hidden)
        loss_dim = F.mse_loss(v_pred_a.float(), batch["v_a"], reduction="none")  # [B, T, D]
        dim_is_pad = batch["action_dim_is_pad"]
        if dim_is_pad is not None:
            dim_valid = (~dim_is_pad).to(loss_dim.dtype)
            dim_valid_sum = dim_valid.sum(dim=1).clamp(min=1.0).unsqueeze(1)
            loss_token = (loss_dim * dim_valid.unsqueeze(1)).sum(dim=2) / dim_valid_sum
        else:
            loss_token = loss_dim.mean(dim=2)
        step_is_pad = batch["action_is_pad"]
        if step_is_pad is not None:
            step_valid = (~step_is_pad).to(loss_token.dtype)
            step_valid_sum = step_valid.sum(dim=1).clamp(min=1.0)
            per_sample = (loss_token * step_valid).sum(dim=1) / step_valid_sum
        else:
            per_sample = loss_token.mean(dim=1)
        action_weight = self.train_action_scheduler.training_weight(batch["timestep_action"]).to(
            per_sample.device, dtype=per_sample.dtype
        )
        if keep is not None:
            k = keep.to(dtype=per_sample.dtype)
            loss_action = ((per_sample * action_weight) * k).sum() / k.sum().clamp_min(1.0)
        else:
            loss_action = (per_sample * action_weight).mean()

        # --- L_reason: autoregressive CE on the CoT tail -------------------
        # Only the tail is scored.  The shift is taken INSIDE the segment, so
        # the first predicted token is produced from the CoT header's hidden
        # state -- which, by the mask, can see nothing but the latent tokens.
        # Taking the shift across the whole sequence instead would predict it
        # from the last GEN token, whose state reads everything.
        loss_reason = torch.zeros((), device=hidden.device, dtype=torch.float32)
        reason_scored = False
        # Seeded with EVERY configured field, before any branch runs.  The key
        # set must come from config alone: the legacy branch below and the
        # `cot_end - cot_start > 1` guard are both data-reachable, and an empty
        # dict there would put us straight back in the rank-dependent-key
        # deadlock of 2026-08-28 (see `trainer.py`).
        field_ce: dict[str, float] = {f: float("nan") for f in self.reason_fields}
        field_n: dict[str, float] = {f: 0.0 for f in self.reason_fields}
        cot_start, cot_end = batch.get("cot_start", 0), batch.get("cot_end", 0)
        if self.reason_enabled and not self.reason_latent_mode:
            # Legacy: labels live in the und prefix, scored with the ordinary
            # next-token shift over that span.
            prefix_len = batch["prefix_len"]
            tgt = batch["labels"][:, 1:prefix_len].reshape(-1)
            if bool((tgt != -100).any()):
                lg = self.neo_model.lm_head(hidden[:, :prefix_len - 1]).float()
                loss_reason = F.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]), tgt, ignore_index=-100
                )
                reason_scored = True
        elif self.reason_latent_mode and cot_end - cot_start > 1:
            labels = batch["labels"]
            tgt = labels[:, cot_start + 1:cot_end].reshape(-1)
            fld = batch["field_ids"][:, cot_start + 1:cot_end].reshape(-1)
            logits = self.neo_model.lm_head(hidden[:, cot_start:cot_end - 1]).float()
            logits = logits.reshape(-1, logits.shape[-1])
            if bool((tgt != -100).any()):
                loss_reason = F.cross_entropy(logits, tgt, ignore_index=-100)
                reason_scored = True
            # Per-field CE, for monitoring only (S10): an aggregate curve hides
            # a field whose annotation is template-generated -- its CE collapses
            # to ~0 while the latents learned nothing, and the total still looks
            # like it is coming down.
            with torch.no_grad():
                for fi, name in enumerate(self.reason_fields):
                    m = (fld == fi) & (tgt != -100)
                    n_tok = int(m.sum())
                    # EVERY field gets a key, always -- NaN when this batch
                    # supervised none of it.  Omitting the key made the metric
                    # dict's SIZE depend on the data, and the trainer issues
                    # one `accelerator.gather` per key: a rank whose sample had
                    # no grounding box then ran 4 collectives while the rest
                    # ran 5, and the job deadlocked in NCCL.  See the note in
                    # `trainer.py` where those gathers happen.  NaN rather than
                    # 0.0 because 0.0 is a real, excellent CE value and would
                    # silently drag the reported average toward zero.
                    field_ce[name] = (
                        float(
                            F.cross_entropy(logits[m], tgt[m], ignore_index=-100).detach()
                        )
                        if n_tok
                        else float("nan")
                    )
                    # The token count travels with the CE so the trainer can
                    # take a TOKEN-weighted cross-rank mean instead of an
                    # unweighted mean of per-rank means.  Without it a rank
                    # holding 2 `memory` tokens counts as much as one holding
                    # 200 -- and `plan`/`memory` are gated fields that land on
                    # one rank in sixteen, which is exactly the regime where an
                    # unweighted mean is worst.
                    field_n[name] = float(n_tok)

        # (The grounding presence head lived here until 2026-08-26; see
        # `_build_reason_modules` for why it went.  `batch["presence"]` is still
        # produced by the dataset and is still useful for the [reason-check]
        # logging, it just no longer drives a loss term.)
        loss = self.lambda_video * loss_video + self.lambda_action * loss_action
        loss_reason_value = 0.0
        if self.reason_enabled:
            loss = loss + self.lambda_reason * loss_reason
            loss_reason_value = float(self.lambda_reason * loss_reason.detach())
        info = {
            "loss_video": float(self.lambda_video * loss_video.detach()),
            "loss_action": float(self.lambda_action * loss_action.detach()),
            "loss_reason": loss_reason_value,
        }
        if self.reason_enabled:
            for name, val in field_ce.items():
                info[f"loss_reason_{name}"] = val
                info[f"n_loss_reason_{name}"] = field_n.get(name, 0.0)

        # --- rank-divergence probe (no-op unless IMAGEWAM_RANK_PROBE=1) ----
        # `reason_scored` is the highest-suspicion fact in the whole model:
        # when it is False the CE term never enters the graph, so `lm_head`
        # receives NO gradient on that rank while every other rank produces
        # one -- which is exactly the gradient-bucket disagreement ZeRO-2
        # deadlocks on.  It is data-dependent (empty CoT targets after field
        # dropout), so at batch_size=1 a single unlucky sample is enough.
        if rank_probe.active:
            rank_probe.record("loss.reason_scored", bool(reason_scored))
            rank_probe.record("loss.cot_span", int(cot_end) - int(cot_start))
            rank_probe.record("loss.field_ce_keys", sorted(field_ce))
            rank_probe.record("loss.video_masked", batch.get("image_is_pad") is not None)
            rank_probe.record("loss.action_dim_masked", dim_is_pad is not None)
            rank_probe.record("loss.action_step_masked", step_is_pad is not None)
            rank_probe.record("loss.gen_view_parts", len(self.gen_view_indexes))
        return loss, info

    def training_loss(self, sample: dict) -> tuple[torch.Tensor, dict]:
        # The probe brackets the WHOLE forward: hooks must be armed before
        # build_batch (the vision towers run there) and the gather must happen
        # after the loss exists but before backward -- once backward starts,
        # the divergence has already turned into a hang.
        rank_probe.begin(self)
        if "_mixed_batch" in sample:
            # MixedCorpusCollate 送来的 list-of-dict: 按 kind 分组, action 组
            # 先用默认 collate 聚成 tensor-dict 再走 build_batch。
            import torch.utils.data as _tud
            items = sample["_mixed_batch"]
            act = [d for d in items if d.get("sample_kind", "action") == "action"]
            cap = [d for d in items if d.get("sample_kind") == "caption"]
            loss_total = torch.zeros((), device=self._device())
            info = {}
            if act:
                act_batch = _tud.default_collate(act)
                loss_a, info_a = self._forward_losses(self.build_batch(act_batch))
                loss_total = loss_total + loss_a
                info.update(info_a)
            if cap:
                loss_c, info_c = self._caption_forward_losses(
                    {"image": [d["image"] for d in cap],
                     "question": [d["question"] for d in cap],
                     "caption": [d["caption"] for d in cap]}
                )
                loss_total = loss_total + loss_c
                info.update(info_c)
            rank_probe.end()
            return loss_total, info
        kinds = sample.get("sample_kind")
        if kinds is not None and any(k == "caption" for k in kinds):
            if not any(k == "action" for k in kinds):
                # 纯 caption batch: 走 VLM 路径, 不进动作 build_batch。
                out = self._caption_forward_losses(sample)
                rank_probe.end()
                return out
            # 混合 batch: 分组各自前向后标量相加 (loss 字典保序合并)。
            act_idx = [i for i, k in enumerate(kinds) if k == "action"]
            cap_idx = [i for i, k in enumerate(kinds) if k == "caption"]
            act_sample = {key: (val[act_idx] if torch.is_tensor(val) and val.shape and val.shape[0] == len(kinds) else val) for key, val in sample.items()}
            cap_sample = {key: ([val[i] for i in cap_idx] if isinstance(val, list) and len(val) == len(kinds) else val) for key, val in sample.items()}
            loss_a, info_a = self._forward_losses(self.build_batch(act_sample))
            loss_c, info_c = self._caption_forward_losses(cap_sample)
            rank_probe.end()
            info = dict(info_a)
            info.update(info_c)
            return loss_a + loss_c, info
        batch = self.build_batch(sample)
        out = self._forward_losses(batch)
        rank_probe.end()
        return out

    def forward(self, sample: dict) -> tuple[torch.Tensor, dict]:
        return self.training_loss(sample)

    # ------------------------------------------------------------------
    # caption branch (mixed-corpus VLM path, S-mix): a PURE und sequence --
    # [user turn: one <img> block + question | assistant turn: empty think +
    # caption text] -- scored with plain CE on the caption tokens.  No
    # proprio, no reason latents, no cond/gen sections, no FM heads: the
    # caption sample shares the backbone but nothing else with the action
    # pathway, which is exactly what makes the two forwards independent.
    # ------------------------------------------------------------------
    def _caption_prefix_ids(self, question: str, n_img_tok: int) -> list[int]:
        """[im_start]user\n <img n_img_tok>\n {question} [im_end] [im_start]assistant\n
        [empty think] -- the same chat skeleton `_prefix_token_ids` builds for
        action samples, minus history/latents/proprio.  The <img> block is the
        CAPTION canvas (640x480 -> 300 tokens), not the head view geometry."""
        ids = [IM_START_ID] + self._encode_text("user\n")
        ids += [IMG_START_ID] + [IMG_CONTEXT_ID] * n_img_tok + [IMG_END_ID]
        ids += self._encode_text("\n")
        ids += self._encode_text(question)[: self.qwen_context_len * 4]
        ids += [IM_END_ID] + self._encode_text("\n") + [IM_START_ID]
        ids += self._encode_text("assistant\n")
        if self.skip_think:
            ids += self._encode_text(EMPTY_THINK_PREFIX)
        return ids

    def _caption_forward_losses(self, sample: dict) -> tuple[torch.Tensor, dict]:
        device = self._device()
        images = sample["image"]
        if not isinstance(images, (list, tuple)):
            # tensor batch [B,3,H,W] (DataLoader collate 后) 或单张 [3,H,W]
            images = [images] if images.ndim == 3 else list(images)
        B = len(images)
        # 复用 view-0 (head) 的 patch 管线: caption 图已在 dataset 侧 resize 到
        # caption_resize_hw, 其 patch grid 必须与 view_num_tokens[0] 的推导一致
        # (640x480 -> 40x30)。这里的 grid 直接按图像实际尺寸现算, 不读 view 表:
        # caption 画布独立于动作视角几何, 不受 robotwin_camera_geometry 影响。
        gh = self.caption_resize_hw[0] // self.patch_size
        gw = self.caption_resize_hw[1] // self.patch_size
        n_img_tok = gh * gw // (self.merge_size * self.merge_size)

        embed_dtype = self._embed_dtype()
        prefix_ids_rows = []
        cap_ids_rows = []
        for b in range(B):
            q = str(sample["question"][b])
            p_ids = self._caption_prefix_ids(q, n_img_tok)
            # caption 文本 + im_end: CE 目标(带结尾, 模型学会停)。
            c_ids = self._encode_text(" " + str(sample["caption"][b]))[: self.caption_max_tokens] + [IM_END_ID]
            prefix_ids_rows.append(p_ids)
            cap_ids_rows.append(c_ids)
        seq_lens = [len(p) + len(c) for p, c in zip(prefix_ids_rows, cap_ids_rows)]
        L = max(seq_lens)
        pad_id = PAD_ID

        input_ids = torch.full((B, L), pad_id, dtype=torch.long)
        pad_mask = torch.zeros(B, L, dtype=torch.bool)
        ce_mask = torch.zeros(B, L, dtype=torch.bool)  # caption 目标位置
        for b in range(B):
            p, c = prefix_ids_rows[b], cap_ids_rows[b]
            input_ids[b, :len(p)] = torch.tensor(p, dtype=torch.long)
            input_ids[b, len(p):len(p) + len(c)] = torch.tensor(c, dtype=torch.long)
            pad_mask[b, :len(p) + len(c)] = True
            # CE 目标 = caption 的每个 token (含 im_end); label 错位由下方 -1 切片实现。
            ce_mask[b, len(p):len(p) + len(c)] = True

        input_ids = input_ids.to(device)
        pad_mask = pad_mask.to(device)
        ce_mask = ce_mask.to(device)

        inputs_embeds = self.neo_model.get_input_embeddings()(input_ids).to(embed_dtype)
        # 图像特征: 与动作路径同一 extract_feature/normalize 管线。
        ctx = input_ids == IMG_CONTEXT_ID
        n_expected = int(ctx.sum())
        # dataset 侧输出 [0,1]; _normalize_image 的输入语义是 [-1,1], 先映射。
        stacked = torch.stack([img.to(device) for img in images]) * 2.0 - 1.0
        pixel_values = self._image_patch_pixels(self._normalize_image(stacked)).to(
            self._vision_dtype()
        )
        grid_hw = torch.tensor([[gh, gw]] * B, device=device)
        feats = self.neo_model.extract_feature(pixel_values, grid_hw=grid_hw)
        feats = feats.reshape(-1, self.hidden_size).to(embed_dtype)
        assert feats.shape[0] == n_expected == B * n_img_tok, (
            f"caption image tokens mismatch: feats={feats.shape[0]} expected={B * n_img_tok}"
        )
        inputs_embeds[ctx] = feats

        # rotary indexes: 全序列一个 t 槽(block-bidirectional), h/w 按官方
        # get_thw_indexes; caption 无多段结构, 单 rung 足够。
        # get_thw_indexes 是 1D 接口: 逐行算 (每行一张图, 同一 canvas grid)。
        rows = [
            self.neo_model.get_thw_indexes(input_ids[b], grid_hw[b:b+1])
            for b in range(B)
        ]
        indexes = torch.stack(rows).to(device)
        type_tensor = torch.zeros(B, L, dtype=torch.long, device=device)
        seg_tensor = torch.full((B, L), SEG_UND, dtype=torch.long, device=device)
        attn_mask = build_three_way_mask(indexes[:, 0], type_tensor, pad_mask,
                                         seg_tensor=seg_tensor)

        hidden = self._lm_model().forward_mixed(
            inputs_embeds,
            type_tensor,
            indexes,
            attn_mask,
            gradient_checkpointing=self.gradient_checkpointing,
        )
        # CE on caption positions: logits[t] 预测 t+1, 目标取 caption 段。
        tgt = input_ids[:, 1:][ce_mask[:, 1:]]
        logits = self.neo_model.lm_head(hidden[:, :-1][ce_mask[:, 1:]]).float()
        if bool(tgt.numel()):
            loss_caption = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt)
        else:
            loss_caption = torch.zeros((), device=device, dtype=torch.float32)
        loss = self.lambda_caption * loss_caption
        return loss, {
            "loss_caption": float(loss.detach().item()),
        }

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def _infer_cond_block(self, input_image, t_max, device):
        """Inference-side cond section: [1, sum(n_tok), h] embeddings and
        [3, sum(n_tok)] rotary indexes, one <img> block per view.

        Mirrors `build_batch`'s cond section exactly (same per-view encoder,
        same `_view_rotary_block`, same `cond_t = t_max + 1` base), so the
        context K/V the action pathway reads are identical to training.
        """
        if getattr(self, "_gen_modules_stripped", False):
            raise RuntimeError(
                "_infer_cond_block was called after "
                "strip_gen_modules_for_eval deleted the generation pathway. "
                "The cond section is encoded by the gen vision tower, so this "
                "path is no longer runnable. The config gate in the model "
                "factory was supposed to make this unreachable -- reaching it "
                "means the gate and the actual sequence layout disagree; fix "
                "the gate rather than the symptom."
            )
        views = self._as_view_list(input_image)
        if len(views) != self.num_views:
            raise ValueError(
                f"model expects {self.num_views} view(s), got {len(views)} "
                "input image(s)"
            )
        ones = torch.ones(1, device=device)
        parts = []
        for v, img in enumerate(views):
            img = img.to(device)
            if img.dim() == 3:
                img = img.unsqueeze(0)
            parts.append(
                self._encode_noisy_image(
                    img.float(), ones, self._image_noise_scale(view=v), view=v
                )
            )
        cond_embeds = (torch.cat(parts, dim=1) if len(parts) > 1 else parts[0])
        cond_idx = self._view_rotary_block(range(self.num_views), device).clone()
        cond_idx[0] = cond_idx[0] + t_max + 1
        return cond_embeds.to(self._embed_dtype()), cond_idx

    def _infer_proprio_index(self, t_max, device) -> torch.Tensor:
        """Rotary index of the proprio token inside the cond section: the LAST
        cond view's t slot, grid-external h. Matches `build_batch`."""
        last_h = self.view_token_grids[self.num_views - 1][0]
        return torch.tensor(
            [[t_max + self.num_views], [last_h], [0]], dtype=torch.long, device=device
        )

    def _warn_missing_host_ctx(self) -> None:
        """Say it once, loudly: this run's prefix does not match training's.

        Not an exception, because an empty context is legitimate -- it is what
        every episode's FIRST step looks like in training too, and a caller may
        deliberately be reproducing the `reason_context_enabled=false` arm.
        But 95.5% of RoboDojo training segments carry a non-empty context, so
        an inference loop that never supplies one is almost certainly the
        missing-channel bug rather than a choice.
        """
        if getattr(self, "_host_ctx_warned", False):
            return
        self._host_ctx_warned = True
        logger.warning(
            "reason_context_enabled=True but inference was called with an empty "
            "host context. Training renders plan+memory into the prefix on every "
            "step, so this run's prefix differs from the one the weights were "
            "trained on. Pass `host_ctx_text` (the eval host owns the "
            "ReasonContext across steps), or train the "
            "reason_context_enabled=false arm for an exact match."
        )

    def _prepare_prefix(
        self,
        prompt: str,
        input_image: torch.Tensor,
        proprio: Optional[torch.Tensor],
        reason_history: Optional[list[str]],
        generate_reason: bool,
        max_new_reason_tokens: Optional[int],
        history_frames: Optional[torch.Tensor] = None,
        host_ctx_text: str = "",
    ) -> dict:
        """Build the (single-sample) und prefix, optionally generating the
        REASON segment with the native understanding pathway first."""
        device = self._device()
        views = self._as_view_list(input_image)
        if len(views) != self.num_views:
            raise ValueError(
                f"model expects {self.num_views} view(s), got {len(views)} input image(s)"
            )
        imgs = []
        for img in views:
            img = img.to(device)
            if img.dim() == 3:
                img = img.unsqueeze(0)
            assert img.shape[0] == 1, "inference is single-sample"
            imgs.append(img.float())
        obs_embeds = self._encode_observation(imgs)

        # --- rolling pooled-keyframe history (S8.7) ------------------------
        # `history_frames` is [k, 3, H, W] with k in [0, history_frames], in the
        # SAME range and at the SAME resolution as `input_image`: the host owns
        # the rolling buffer and simply keeps the last k observations it already
        # fed this model.  k varies, which is exactly the training distribution;
        # nothing here needs padding.
        n_hist = 0
        hist_embeds = None
        if history_frames is not None and int(history_frames.shape[0]):
            if not self.history_enabled:
                raise ValueError(
                    "history_frames passed to a model built with "
                    "history_frames=0; it would be silently ignored"
                )
            h = history_frames.to(device).float()
            if h.dim() == 4:
                h = h.unsqueeze(0)  # [1, k, 3, H, W]
            n_hist = int(h.shape[1])
            hist_embeds = self._encode_history(
                h, torch.tensor([n_hist], device=device)
            )[0]

        user_text = prompt
        # 推理端与训练端同源注入任务标签前缀: build_batch 在训练时给每个动作
        # instruction 加 self.action_instruction_prefix, 推理若不加则 instruction
        # 分布错位 (2035 系混合语料训练的模型对此极敏感)。空前缀 = 双侧都不注入。
        _pfx = getattr(self, "action_instruction_prefix", "")
        if _pfx and not str(prompt).startswith(_pfx):
            user_text = f"{_pfx} {prompt}"
        if reason_history:
            history = "Previous steps:\n" + "".join(f"- {r}\n" for r in reason_history)
            user_text = history + prompt
        # The host context (plan + memory) has to enter the prefix HERE, in the
        # same call and the same position `build_batch` uses -- it is part of
        # the input layout, not an extra.  Training renders it every step; an
        # inference path that silently rendered nothing would shift every
        # position after the instruction, and the checkpoint stamp cannot catch
        # that (both sides agree on `reason_context_enabled`; what differs is
        # whether the DATA arrives).
        host_ctx_text = str(host_ctx_text or "")
        if self.reason_context_enabled and not host_ctx_text:
            self._warn_missing_host_ctx()
        ids = self._prefix_token_ids(user_text, host_ctx_text, n_hist=n_hist)

        reason = None
        if generate_reason and self.reason_latent_mode:
            # v1 decodes nothing on the fast path: with no cross-step history
            # the CoT text has no consumer, and `generate()` would run und-only
            # with its own position bookkeeping and a purely causal mask -- the
            # CoT would read the whole prefix, which training never allows.
            # (S7.2 / S11.5: the cached greedy loop that would make this legal
            # is deferred.)
            raise ValueError(
                "generate_reason=True is not supported with reason_enabled=True: "
                "the v1 fast path performs zero autoregressive decoding"
            )
        if generate_reason:
            if n_hist:
                # `generate()` re-derives the image blocks from `pixel_values`
                # alone, so the history frames would have to be packed into it
                # in prefix order too.  Legacy text-CoT decoding plus history is
                # a combination nothing trains, so refuse rather than emit a
                # prompt whose grids and pixels disagree.
                raise ValueError(
                    "generate_reason=True with keyframe history is not wired "
                    "(legacy text CoT); use the latent reason pathway"
                )
            ids_t = torch.tensor([ids], dtype=torch.long, device=device)
            grid_hw = self._prefix_grid_hw(device)
            # 2D packed patches, views concatenated in prefix order so they line
            # up row-for-row with `grid_hw`.
            pixel_values = torch.cat(
                [self._image_patch_pixels(self._normalize_image(v)) for v in imgs], dim=0
            ).to(self._vision_dtype())
            out_ids = self.neo_model.generate(
                pixel_values=pixel_values,
                input_ids=ids_t,
                grid_hw=grid_hw,
                attention_mask=torch.ones_like(ids_t),
                max_new_tokens=max_new_reason_tokens or self.max_reason_tokens,
                do_sample=False,
                eos_token_id=IM_END_ID,
                pad_token_id=PAD_ID,
            )
            new_ids = out_ids[0].tolist() if out_ids.dim() > 1 else out_ids.tolist()
            reason_ids: list[int] = []
            for token_id in new_ids:
                reason_ids.append(token_id)
                if token_id == IM_END_ID:
                    break
            if not reason_ids or reason_ids[-1] != IM_END_ID:
                reason_ids.append(IM_END_ID)
            reason = self.tokenizer.decode(reason_ids[:-1], skip_special_tokens=True).strip()
            ids = ids + reason_ids

        prefix_len = len(ids)
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        grid_hw = self._prefix_grid_hw(device, n_hist=n_hist)
        thw = self.neo_model.get_thw_indexes(ids_t[0], grid_hw)  # (3, L)

        embed_dtype = self._embed_dtype()
        inputs_embeds = self.neo_model.get_input_embeddings()(ids_t)
        ctx_mask = ids_t == IMG_CONTEXT_ID
        # Same order as `build_batch`: history blocks first, then the views.
        img_flat = obs_embeds.reshape(-1, self.hidden_size).to(embed_dtype)
        if hist_embeds is not None:
            img_flat = torch.cat([hist_embeds.to(embed_dtype), img_flat], dim=0)
        inputs_embeds[ctx_mask] = img_flat
        # Per-token view id of the prefix (-1 = non-image), consumed by
        # `infer_video`'s per-view gen mask.  The latent/proprio tokens
        # appended below are non-image; they get -1 via the final pad.
        # History tokens stay -1 for the reason spelled out in `build_batch`:
        # they are past frames, not a competing view of the target frame.
        view_ids = torch.full((ids_t.shape[1],), -1, dtype=torch.long, device=device)
        view_ids[ctx_mask[0]] = torch.cat([
            torch.full((self.history_tokens * n_hist,), -1, dtype=torch.long, device=device),
            *[torch.full((n,), v, dtype=torch.long, device=device)
              for v, n in enumerate(self.view_num_tokens)],
        ])

        t_max = int(thw[0].max())
        # --- reason latent tokens, same placement as `build_batch` ----------
        # They must land in the prefix here too: the action tower's context is
        # the prefix + cond slice, so a missing latent block would change both
        # the context the tower reads AND the t ladder every later section is
        # numbered from.
        n_latent = self.reason_latent_tokens if self.reason_latent_mode else 0
        # Where the latent block lands.  `_decode_cot` slices exactly this span
        # out of the cached prefix K/V, so it has to be recorded here rather
        # than recomputed from `proprio_placement` at the call site -- the two
        # would drift the moment a third placement is added.
        lat_span = {"start": -1}

        def _append_latents(embeds, thw, t_max):
            if not n_latent:
                return embeds, thw, t_max
            lat_span["start"] = int(embeds.shape[1])
            # Through the module's forward, for the reason at the training
            # call site: `.weight` is a 0-element tensor under ZeRO-3.
            lat = self.reason_latent_embed(
                torch.arange(n_latent, device=device)
            ).unsqueeze(0).to(embed_dtype)
            lat_idx = torch.zeros(3, n_latent, dtype=torch.long, device=device)
            lat_idx[0] = t_max + 1 + torch.arange(n_latent, device=device)
            return (torch.cat([embeds, lat], dim=1),
                    torch.cat([thw, lat_idx], dim=1),
                    t_max + n_latent)

        def _append_proprio(embeds, thw, t_max):
            if proprio is None or self.proprio_encoder is None:
                return embeds, thw, t_max
            p = proprio.to(device).float().reshape(-1, self.proprio_dim)[:1]
            p_embed = self.proprio_encoder(p.to(self.proprio_encoder.weight.dtype))
            prop_idx = torch.tensor([[t_max + 1], [0], [0]], dtype=torch.long, device=device)
            return (torch.cat([embeds, p_embed.unsqueeze(0).to(embed_dtype)], dim=1),
                    torch.cat([thw, prop_idx], dim=1),
                    t_max + 1)

        # Order must mirror `build_batch` exactly -- the tower reads this block
        # as its context K/V, so a swapped order is a silent train/infer skew.
        steps = ((_append_proprio, _append_latents)
                 if self.proprio_placement == "und"
                 else (_append_latents, _append_proprio))
        for step in steps:
            inputs_embeds, thw, t_max = step(inputs_embeds, thw, t_max)

        if inputs_embeds.shape[1] > view_ids.numel():
            view_ids = torch.cat([
                view_ids,
                torch.full((inputs_embeds.shape[1] - view_ids.numel(),), -1,
                           dtype=torch.long, device=device),
            ])
        return {
            "inputs_embeds": inputs_embeds,  # [1, Lp, h]
            "thw": thw,                      # (3, Lp)
            "t_max": t_max,
            "prefix_len": inputs_embeds.shape[1],
            "view_ids": view_ids,            # (Lp,), -1 = non-image
            "reason": reason,
            "latent_start": lat_span["start"],
            "n_latent": n_latent,
        }

    @staticmethod
    def _reason_result(z, prefix: dict, cot) -> dict:
        """Assemble infer_action's return value.

        `reason_fields` is present ONLY when a decode actually ran, so a caller
        can tell "the model emitted no fields" from "nobody asked it to".  The
        eval host keys its host-context update on exactly that distinction --
        `ctx.apply({})` would clear plan/memory, which is not the same thing as
        leaving them alone.
        """
        out = {"action": z[0].cpu().float(), "reason": prefix["reason"]}
        if not cot:
            return out
        out["reason"] = cot.get("text") or prefix["reason"]
        out["reason_fields"] = cot.get("fields") or {}
        out["reason_meta"] = {
            "n_tokens": int(cot.get("n_tokens", 0)),
            "truncated": bool(cot.get("truncated")),
            "unparsed": list(cot.get("unparsed") or ()),
            "gated": bool(cot.get("gated")),
        }
        return out

    def _parse_cot_text(self, text: str):
        """`Name: value` lines -> ({field: value}, [unparsed lines]).

        The inverse of the layout `_cot_token_ids` writes.  Deliberately
        STRICT: a line whose head is not a configured field is reported, never
        appended to the previous field.  Gluing a stray continuation onto
        `plan` would poison the host context for the rest of the episode --
        and unlike a dropped line, nothing downstream could ever notice.
        Splitting on the FIRST colon is what lets a value contain one.
        """
        name_to_field = {REASON_FIELD_SPECS[f]: f for f in self.reason_fields}
        fields: dict[str, str] = {}
        unparsed: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            head, sep, value = line.partition(":")
            field = name_to_field.get(head.strip()) if sep else None
            if field is None:
                unparsed.append(line)
                continue
            fields[field] = value.strip()
        return fields, unparsed

    @torch.no_grad()
    def _decode_cot(
        self,
        prefix: dict,
        ctx_kvs,
        has_cond: bool,
        max_new_tokens: Optional[int] = None,
        reason_gate=None,
    ) -> dict:
        """Greedy-decode the CoT tail from the reason latents' cached K/V.

        This is the inference half of the v1 latent pathway.  Training feeds
        the ground-truth CoT tokens (teacher forcing) and scores them with an
        ordinary shifted CE over ``cot_start:cot_end`` (`_forward_losses`); at
        inference there are no tokens to feed, so they have to be produced one
        at a time.  Until this existed, ``reason_fields`` was READ by
        `experiments/robodojo/runner.py` and WRITTEN by nothing, so the host
        context rendered "" on every step of every episode and the prefix
        differed from the trained one from the instruction onward -- exactly
        what `_warn_missing_host_ctx` kept reporting.

        Why this needs neither an attention mask nor ``neo_model.generate()``.
        `build_three_way_mask` gives a CoT query exactly two kinds of key:

            cot_keys = (seg_j == SEG_LATENT) | (is_cot_k & (pos_j <= pos_i))

        the reason latents, and its own causal prefix.  NOT the <img> blocks,
        not the instruction, not cond/gen.  So a cache holding ONLY the
        latents' K/V, plus the tokens decoded so far, IS that key set exactly,
        and "attend to everything in the cache" is then the training rule
        rather than an approximation of it.  `generate()` was refused here
        (S7.2 / S11.5) because it rebuilds a purely causal und-only sequence in
        which the CoT would read the whole prefix -- a topology training never
        runs.  Slicing the cache sidesteps that instead of fighting it.

        Two further properties make this safe to bolt onto any act_impl:

          * CoT is WRITE-ONLY (``allow & (~is_cot_k | is_cot_q)``), so decoding
            cannot perturb the action.  It may run before or after the denoise
            loop and the chunk is bit-identical either way; the CoT reaches the
            policy only through the NEXT step's host context.
          * the latents' own K/V do not depend on ``seg_tensor``.  The two seg
            rules only ever remove CoT keys or rewrite CoT queries, and an
            inference prefix contains no CoT tokens at all -- which is why the
            cache the act pathway already builds can be reused verbatim.

        ``reason_gate`` is an optional ``(parsed_fields) -> bool`` consulted
        after each COMPLETED line.  Returning False stops the decode there.
        This is mechanism only -- the expert has no opinion about what a
        `pointer` means; the policy lives in the eval host, which is the thing
        that owns the ReasonContext being compared against.  It exists because
        `reason_fields` is deliberately ordered short-judgement-first: verdict
        / slot / pointer cost ~15 tokens, and the tail (grounding, assignment,
        plan, memory) another ~104, but the host context only ever consumes
        plan / memory / pointer.  On a step where the judgement says nothing
        changed, those 104 tokens are decoded and thrown away -- measured at
        20.6 s vs 5.2 s per replan on stack_bowls.

        Returns ``{}`` when there is nothing to decode (legacy non-latent
        pathway), else ``{"text", "fields", "n_tokens", "truncated",
        "unparsed", "gated"}``.
        """
        if not self.reason_latent_mode:
            return {}
        n_latent = int(prefix.get("n_latent") or 0)
        latent_start = int(prefix.get("latent_start", -1))
        if n_latent <= 0 or latent_start < 0:
            return {}

        device = self._device()
        embed_dtype = self._embed_dtype()
        lm = self._lm_model()          # layers: forward_mixed lives here
        embed = self.neo_model.get_input_embeddings()

        # The only keys a CoT query may read (see the docstring).  K/V are
        # [B, n_kv_heads, L, head_dim] and post-RoPE, so the slice keeps each
        # latent's rotary position.
        lat_kvs = [
            (k[:, :, latent_start:latent_start + n_latent, :].contiguous(),
             v[:, :, latent_start:latent_start + n_latent, :].contiguous())
            for (k, v) in ctx_kvs
        ]

        # The same opening header `_cot_token_ids` builds, and for the reason
        # given there: it is labelled -100, i.e. it is CONTEXT, not output.
        # Decoding has to start from it, or the first predicted token comes
        # from a hidden state training never produced.
        header = [IM_START_ID] + self._encode_text("assistant\n")
        budget = int(max_new_tokens or self.max_reason_tokens)
        # Rotary t rungs, mirroring build_batch's CoT block exactly:
        # `indexes[:, 0, sl_cot] = act_t + 1 + arange(n_cot)`, h = w = 0.
        act_t = int(self._t_ladder(prefix["t_max"], has_cond)[2])

        def _run(token_ids, first_pos, past):
            n = len(token_ids)
            embeds = embed(
                torch.tensor([token_ids], dtype=torch.long, device=device)
            ).to(embed_dtype)
            idx = torch.zeros(1, 3, n, dtype=torch.long, device=device)
            idx[0, 0] = act_t + 1 + first_pos + torch.arange(
                n, device=device, dtype=torch.long
            )
            # type is TOKEN_TYPE_UND (0) -- build_batch leaves the CoT block on
            # the und routing table and only sets `seg_tensor`.
            return lm.forward_mixed(
                embeds,
                torch.zeros(1, n, dtype=torch.long, device=device),
                idx,
                None,  # the sliced cache IS the mask; see the docstring
                gradient_checkpointing=False,
                past_kvs=past,
                use_cache=True,
            )

        ids = list(header)
        out, past = _run(ids, 0, lat_kvs)          # prefill the header
        truncated = True
        gated = False
        while len(ids) < budget:
            # `self.neo_model.lm_head`, NOT `lm.lm_head`: `_lm_model()` returns
            # the inner Qwen3ActModel, which carries the layers but no head.
            # `_forward_losses` scores the CoT through `self.neo_model.lm_head`
            # for the same reason, and the decode has to use the same head or
            # it is not inverting the same objective.
            nxt = int(self.neo_model.lm_head(out[:, -1:]).float().argmax(-1)[0, 0])
            if nxt == IM_END_ID or nxt == PAD_ID:
                truncated = False
                break
            pos = len(ids)                         # rung this token will take
            ids.append(nxt)

            # Consult the gate only on a COMPLETED line.  Stopping mid-value
            # would hand the host a truncated pointer -- which parses fine, is
            # wrong, and would then be compared against the context to decide
            # whether to decode a plan.  `_cot_token_ids` terminates every line
            # with "\n", so that is the only safe place to look.
            if reason_gate is not None and not gated:
                partial = self.tokenizer.decode(
                    ids[len(header):], skip_special_tokens=True
                )
                if partial.endswith("\n"):
                    seen, _ = self._parse_cot_text(partial)
                    if not reason_gate(seen):
                        gated = True
                        truncated = False
                        break

            out, past = _run([nxt], pos, past)

        text = self.tokenizer.decode(
            ids[len(header):], skip_special_tokens=True
        ).strip()

        fields, unparsed = self._parse_cot_text(text)
        return {
            "text": text,
            "fields": fields,
            "n_tokens": len(ids) - len(header),
            "truncated": truncated,
            "unparsed": unparsed,
            "gated": gated,
        }

    @torch.no_grad()
    def infer_action(
        self,
        *,
        prompt: str,
        input_image: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        reason_history: Optional[list[str]] = None,
        history_frames: Optional[torch.Tensor] = None,
        host_ctx_text: str = "",
        action_horizon: Optional[int] = None,
        num_inference_steps: int = 16,
        max_new_reason_tokens: Optional[int] = None,
        decode_reason: bool = False,
        reason_gate=None,
        seed: Optional[int] = None,
    ) -> dict:
        """Generate REASON (if enabled) then denoise an action chunk.

        The action chunk is returned in normalized (z-score) space; the
        evaluation side un-normalizes it with the data processor, matching the
        existing ImageWAM stacks.
        """
        device = self._device()
        generator = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        prefix = self._prepare_prefix(
            prompt, input_image,
            # proprio joins the prefix when the layout puts it there: always
            # for "branch", and for every impl under proprio_placement="und".
            proprio if (self.act_impl == "branch"
                        or self.proprio_placement == "und") else None,
            reason_history,
            # LEGACY reason only.  In v1 latent mode the reason segment is K
            # latent vectors, not text: `_prepare_prefix` decodes nothing and
            # raises if asked to (S7.2/S11.5).  Passing bare `reason_enabled`
            # here made every latent-mode inference raise -- which no smoke
            # test caught, because they all call `infer_action` with reason
            # off, and training never goes through this path at all.
            generate_reason=self.reason_enabled and not self.reason_latent_mode,
            max_new_reason_tokens=max_new_reason_tokens,
            # The rolling buffer lives in the eval host, not here: this class
            # sees one step at a time and has no notion of "the last k frames".
            history_frames=history_frames,
            # Likewise the plan/memory store: `ReasonContext` is per-episode
            # state the host carries between steps.
            host_ctx_text=host_ctx_text,
        )
        horizon = action_horizon or self.action_horizon

        z = torch.randn(
            (1, horizon, self.action_dim), generator=generator, device=device, dtype=torch.float32
        )
        timesteps, deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps, device, torch.float32
        )
        enc_dtype = (
            self.action_token_encoder.proj.weight.dtype
            if self.action_token_encoder is not None
            else self._embed_dtype()
        )

        if self.act_impl in ("mot", "gen_fused"):
            # Flux2/ImageWAM-style in-sequence inference: prefill the und
            # prefix and a clean observation encoded by the generation
            # pathway, cache those native per-layer K/V, then decode only the
            # act tokens ("mot": narrow ActMotLayer sublayers; "gen_fused":
            # the generation pathway parameters, act_in_gen=True).
            embed_dtype = self._embed_dtype()
            cond_embeds, cond_idx = self._infer_cond_block(
                input_image, prefix["t_max"], device
            )
            prefix_len = prefix["prefix_len"]
            n_tok = self.num_image_tokens
            inputs_embeds = torch.cat([prefix["inputs_embeds"], cond_embeds], dim=1)
            thw = torch.cat([prefix["thw"], cond_idx], dim=1)
            seq_len = prefix_len + n_tok
            type_full = torch.zeros(1, seq_len, dtype=torch.long, device=device)
            type_full[:, prefix_len:] = TOKEN_TYPE_COND
            indexes_full = thw.unsqueeze(0)
            pad_full = torch.ones(1, seq_len, dtype=torch.bool, device=device)
            full_mask = build_mot_mask(indexes_full[:, 0], type_full, pad_full)
            _, prefix_kvs = self._lm_model().forward_mixed(
                inputs_embeds,
                type_full,
                indexes_full,
                full_mask,
                gradient_checkpointing=False,
                use_cache=True,
            )
            # CoT is write-only, so decoding here or after the denoise loop
            # gives a bit-identical chunk; doing it first surfaces a decode
            # failure before 16 denoise steps have been paid for.
            cot = (self._decode_cot(prefix, prefix_kvs, True, max_new_reason_tokens,
                                    reason_gate=reason_gate)
                   if decode_reason else None)
            # The proprio token heads the act section (training layout).
            n_prop = 0
            p_embed = None
            if proprio is not None and self.proprio_encoder is not None:
                p = proprio.to(device).float().reshape(-1, self.proprio_dim)[:1]
                p_embed = self.proprio_encoder(p.to(self.proprio_encoder.weight.dtype))
                p_embed = p_embed.unsqueeze(0).to(embed_dtype)  # [1, 1, h]
                n_prop = 1
            # Training layout reserves the future-video RoPE slot between the
            # clean condition and action tokens, even though video tokens are
            # omitted from the inference cache.
            act_t = self._t_ladder(prefix["t_max"], True)[2]
            act_type = torch.full((1, n_prop + horizon), TOKEN_TYPE_ACT, dtype=torch.long, device=device)
            act_idx = torch.zeros(1, 3, n_prop + horizon, dtype=torch.long, device=device)
            act_idx[:, 0, :] = act_t
            # Match the training layout (build_batch): each act token gets its
            # own h-axis index so RoPE can tell the horizon steps apart — the
            # act block is bidirectional, so all-zero h would make it
            # permutation-invariant and out-of-distribution vs training.
            act_idx[:, 1, :] = torch.arange(n_prop + horizon, device=device, dtype=torch.long)
            for step_i in range(num_inference_steps):
                t_a = timesteps[step_i]
                delta = deltas[step_i]
                act_tokens = self.action_token_encoder(z.to(enc_dtype))
                # Same sigma-in-[0, 1] convention as the training path.
                sigma = t_a / float(self.infer_action_scheduler.num_train_timesteps)
                act_t_emb = self.neo_model.fm_modules["timestep_embedder"](sigma.view(1)).unsqueeze(1)
                act_tokens = act_tokens + act_t_emb.to(act_tokens.dtype)
                if n_prop:
                    act_seq = torch.cat([p_embed, act_tokens.to(embed_dtype)], dim=1)
                else:
                    act_seq = act_tokens.to(embed_dtype)
                # No attention mask needed: inference is single-sample (asserted
                # in _prepare_prefix), so the cached prefix K/V contains no
                # padding. Batched inference would need a row-slice mask to
                # avoid attending to padding keys.
                hidden = self._lm_model().forward_mixed(
                    act_seq,
                    act_type,
                    act_idx,
                    None,
                    gradient_checkpointing=False,
                    past_kvs=prefix_kvs,
                    # gen_fused carries the timestep on the input embeddings
                    # (like the video tokens); the adaLN vector is mot-only.
                    act_t_vec=None if self.act_impl == "gen_fused" else act_t_emb,
                    act_in_gen=self.act_impl == "gen_fused",
                )
                v_pred = self.action_head(hidden[:, n_prop:])
                z = self.infer_action_scheduler.step(v_pred.float(), delta, z)
            return self._reason_result(z, prefix, cot)

        if self.act_impl == "tower":
            # Prefill [und prefix | cond (image tokens [+ proprio])] once and
            # cache each layer's native K/V; the denoise loop then only runs
            # the narrow tower.  Under proprio_placement="auto" proprio rides
            # the cond section (historical layout); under "und" it is already
            # in the prefix, appended by `_prepare_prefix`.
            embed_dtype = self._embed_dtype()
            # Mirror `build_batch`: with act_context_from="und" there is no
            # cond section at all, and the tower's context is the und prefix
            # alone.  Building one here regardless would hand the tower cached
            # K/V that training never produced -- a train/infer skew that
            # nothing downstream can detect.
            has_cond = self.act_context_from != "und"
            prefix_len = prefix["prefix_len"]
            cond_sections = []
            cond_idx_sections = []
            if has_cond:
                cond_embeds, cond_idx = self._infer_cond_block(
                    input_image, prefix["t_max"], device
                )
                cond_sections.append(cond_embeds)
                cond_idx_sections.append(cond_idx)
                if (proprio is not None and self.proprio_encoder is not None
                        and self.proprio_placement != "und"):
                    p = proprio.to(device).float().reshape(-1, self.proprio_dim)[:1]
                    p_embed = self.proprio_encoder(p.to(self.proprio_encoder.weight.dtype))
                    p_embed = p_embed.unsqueeze(0).to(embed_dtype)  # [1, 1, h]
                    cond_sections.append(p_embed)
                    # Grid-external h index on the last cond view's t slot
                    # (training layout, see `_infer_proprio_index`).
                    prop_idx = self._infer_proprio_index(prefix["t_max"], device)
                    cond_idx_sections.append(prop_idx)
            inputs_embeds = torch.cat([prefix["inputs_embeds"], *cond_sections], dim=1)
            thw = torch.cat([prefix["thw"], *cond_idx_sections], dim=1)
            seq_len = inputs_embeds.shape[1]
            type_full = torch.zeros(1, seq_len, dtype=torch.long, device=device)
            if has_cond:
                type_full[:, prefix_len:] = TOKEN_TYPE_COND
            indexes_full = thw.unsqueeze(0)
            pad_full = torch.ones(1, seq_len, dtype=torch.bool, device=device)
            full_mask = build_three_way_mask(indexes_full[:, 0], type_full, pad_full)
            _, ctx_kvs = self._lm_model().forward_mixed(
                inputs_embeds,
                type_full,
                indexes_full,
                full_mask,
                gradient_checkpointing=False,
                use_cache=True,
            )
            cot = (self._decode_cot(prefix, ctx_kvs, has_cond, max_new_reason_tokens,
                                    reason_gate=reason_gate)
                   if decode_reason else None)
            # act rotary indexes mirror the training layout (`_t_ladder`
            # skips the cond rungs when there is no cond section; h = arange
            # per horizon step, w = 0).
            tower_act_indexes = torch.zeros(1, 3, horizon, dtype=torch.long, device=device)
            tower_act_indexes[:, 0, :] = self._t_ladder(prefix["t_max"], has_cond)[2]
            tower_act_indexes[:, 1, :] = torch.arange(horizon, device=device, dtype=torch.long)
            ctx_pad = torch.ones(1, seq_len, dtype=torch.bool, device=device)
            for step_i in range(num_inference_steps):
                t_a = timesteps[step_i]
                delta = deltas[step_i]
                v_pred = self.act_tower(
                    z,
                    t_a.view(1),
                    ctx_kvs,
                    ctx_pad,
                    tower_act_indexes,
                    gradient_checkpointing=False,
                )
                z = self.infer_action_scheduler.step(v_pred.float(), delta, z)
            return self._reason_result(z, prefix, cot)

        # Prefix (und) + optional cond section go through the backbone exactly
        # once; the denoise loop then only runs the narrow act branch.
        has_cond = self.act_context_from != "und"
        prefix_len = prefix["prefix_len"]
        inputs_embeds = prefix["inputs_embeds"]
        thw = prefix["thw"]  # (3, Lp)
        n_tok = self.num_image_tokens if has_cond else 0
        if has_cond:
            # Clean observation encoded by the generation pathway (t=1),
            # matching the training-side cond section.
            cond_embeds, cond_idx = self._infer_cond_block(
                input_image, prefix["t_max"], device
            )
            inputs_embeds = torch.cat([inputs_embeds, cond_embeds], dim=1)
            thw = torch.cat([thw, cond_idx], dim=1)
        seq_len = prefix_len + n_tok
        branch_type = torch.zeros(1, seq_len, dtype=torch.long, device=device)
        if has_cond:
            branch_type[:, prefix_len:] = TOKEN_TYPE_COND
        branch_indexes = thw.unsqueeze(0)  # [1, 3, L]
        branch_pad = torch.ones(1, seq_len, dtype=torch.bool, device=device)
        branch_attn_mask = build_three_way_mask(branch_indexes[:, 0], branch_type, branch_pad)
        # `use_cache` on the SAME pass rather than a second forward: the
        # branch path needs per-layer hiddens for the act branch and per-layer
        # K/V for the CoT decode, and forward_mixed returns both together
        # (output, layer_hiddens, present_kvs).
        _fm = self._lm_model().forward_mixed(
            inputs_embeds,
            branch_type,
            branch_indexes,
            branch_attn_mask,
            gradient_checkpointing=False,
            return_layer_hidden=True,
            use_cache=decode_reason,
        )
        if decode_reason:
            _, branch_layer_hiddens, branch_kvs = _fm
            cot = self._decode_cot(prefix, branch_kvs, has_cond, max_new_reason_tokens,
                                   reason_gate=reason_gate)
        else:
            _, branch_layer_hiddens = _fm
            cot = None
        # act t index mirrors the training convention (gen slot + 1; the cond
        # section occupies one extra t slot when present); the h axis numbers
        # the horizon steps exactly as in training (build_batch).
        branch_act_indexes = torch.zeros(1, 3, horizon, dtype=torch.long, device=device)
        branch_act_indexes[:, 0, :] = self._t_ladder(prefix["t_max"], has_cond)[2]
        branch_act_indexes[:, 1, :] = torch.arange(horizon, device=device, dtype=torch.long).unsqueeze(0)
        # Context slice per act_context_from ("und": prefix; "gen": cond
        # section; "both": [prefix | cond] — contiguous).
        ctx_start = prefix_len if self.act_context_from == "gen" else 0
        ctx_hiddens = [h[:, ctx_start:] for h in branch_layer_hiddens]
        ctx_pad = torch.ones(1, seq_len - ctx_start, dtype=torch.bool, device=device)
        ctx_indexes = branch_indexes[:, :, ctx_start:]

        for step_i in range(num_inference_steps):
            t = timesteps[step_i]
            delta = deltas[step_i]
            if self.flux_style_action:
                action_pre = self.act_branch.prepare_action(
                    # Match Flux2 baseline inference exactly: ActionDiT's
                    # timestep embedding receives the scheduler-native
                    # [0, num_train_timesteps] value, not unit sigma.
                    z, t.view(1).to(dtype=z.dtype, device=z.device)
                )
                act_hidden = self.act_branch(
                    action_pre, ctx_hiddens, ctx_indexes, ctx_pad, branch_type[:, ctx_start:]
                )
                v_pred = self.act_branch.post_action(act_hidden, action_pre)
            else:
                act_tokens = self.action_token_encoder(z.to(enc_dtype))
                # Same sigma-in-[0, 1] convention as the training path.
                sigma = t / float(self.infer_action_scheduler.num_train_timesteps)
                act_t_emb = self.neo_model.fm_modules["timestep_embedder"](sigma.view(1)).unsqueeze(1)
                act_tokens = act_tokens + act_t_emb.to(act_tokens.dtype)

                act_hidden = self.act_branch(
                    act_tokens,
                    ctx_hiddens,
                    ctx_pad,
                    branch_act_indexes,
                    ctx_indexes,
                    gradient_checkpointing=False,
                )
                v_pred = self.action_head(act_hidden)
            z = self.infer_action_scheduler.step(v_pred.float(), delta, z)

        return self._reason_result(z, prefix, cot)

    @torch.no_grad()
    def infer_video(
        self,
        *,
        prompt: str,
        input_image: torch.Tensor,
        history_frames: Optional[torch.Tensor] = None,
        host_ctx_text: str = "",
        num_inference_steps: int = 30,
        seed: Optional[int] = None,
        use_prefix_cache: bool = True,
    ) -> dict:
        """Denoise the future-frame gen block with the native U1 recipe
        (resolution noise scale, linspace(0, 1) grid, Euler steps).

        With ``use_prefix_cache=True`` (default) the und prefix is run through
        the backbone once and its per-layer K/V are reused across denoising
        steps — mathematically identical to the full recompute, just faster."""
        device = self._device()
        generator = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        prefix = self._prepare_prefix(
            prompt, input_image, proprio=None, reason_history=None, generate_reason=False,
            history_frames=history_frames,
            host_ctx_text=host_ctx_text,
            max_new_reason_tokens=None,
        )
        # Mirror `build_batch`: a cond section exists only for the in-sequence
        # impls or act_context_from != "und".  Building one unconditionally
        # here (the old behaviour) handed generation a context block that
        # training with act_context_from="und" never produced -- a silent
        # train/infer skew on exactly the eval metric (psnr_rg) used to judge
        # the gen pathway.
        has_cond = self.act_impl in ("mot", "gen_fused") or self.act_context_from != "und"
        prefix_len = prefix["prefix_len"]
        if has_cond:
            cond_embeds, cond_idx = self._infer_cond_block(input_image, prefix["t_max"], device)
            ctx_embeds = torch.cat([prefix["inputs_embeds"], cond_embeds], dim=1)
            ctx_thw = torch.cat([prefix["thw"], cond_idx], dim=1)
        else:
            ctx_embeds = prefix["inputs_embeds"]
            ctx_thw = prefix["thw"]
        ctx_len = ctx_embeds.shape[1]

        _, gen_t, _ = self._t_ladder(prefix["t_max"], has_cond)
        gen_idx = self._view_rotary_block(self.gen_view_indexes, device).clone()
        gen_idx[0] = gen_idx[0] + gen_t
        n_gen = self.num_gen_tokens

        seq_len = ctx_len + n_gen
        type_full = torch.zeros(1, seq_len, dtype=torch.long, device=device)
        type_full[:, prefix_len:ctx_len] = TOKEN_TYPE_COND
        type_full[:, ctx_len:] = TOKEN_TYPE_GEN
        indexes_full = torch.cat([ctx_thw, gen_idx], dim=1).unsqueeze(0)
        pad_full = torch.ones(1, seq_len, dtype=torch.bool, device=device)
        # Per-token view ids: prefix <img> blocks (from `_prepare_prefix`),
        # cond image slices when present, then the gen blocks -- mirrors
        # `build_batch` so training and sampling share one mask topology.
        view_full = torch.full((1, seq_len), -1, dtype=torch.long, device=device)
        view_full[0, :prefix_len] = prefix["view_ids"].to(device)
        off_v = prefix_len
        if has_cond:
            for v in range(self.num_views):
                view_full[:, off_v:off_v + self.view_num_tokens[v]] = v
                off_v += self.view_num_tokens[v]
        off_v = ctx_len
        for v in self.gen_view_indexes:
            view_full[:, off_v:off_v + self.view_num_tokens[v]] = v
            off_v += self.view_num_tokens[v]
        full_mask = build_three_way_mask(
            indexes_full[:, 0], type_full, pad_full, view_tensor=view_full
        )

        noise_scales = [self._image_noise_scale(view=v) for v in self.gen_view_indexes]
        z_imgs = [
            ns * torch.randn(
                (1, 3, *self.view_sizes[v]),
                generator=generator, device=device, dtype=torch.float32,
            )
            for v, ns in zip(self.gen_view_indexes, noise_scales)
        ]
        timesteps = torch.linspace(0.0, 1.0, num_inference_steps + 1, device=device)

        # The context is identical across denoising steps: run it once and cache
        # per-layer K/V (post-RoPE), then each step only runs the gen block. The
        # three-way mask is block-structured by position and cond queries never
        # see gen, so the leading square slice is exactly the context-only mask.
        if use_prefix_cache:
            _, ctx_kvs = self._lm_model().forward_mixed(
                ctx_embeds,
                type_full[:, :ctx_len],
                indexes_full[:, :, :ctx_len],
                full_mask[:, :, :ctx_len, :ctx_len],
                gradient_checkpointing=False,
                use_cache=True,
            )

        for step_i in range(num_inference_steps):
            t = timesteps[step_i]
            t_next = timesteps[step_i + 1]
            parts = [
                self._encode_noisy_image(z, t.view(1), ns, view=v)
                for v, ns, z in zip(self.gen_view_indexes, noise_scales, z_imgs)
            ]
            gen_embeds = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]

            if use_prefix_cache:
                hidden = self._lm_model().forward_mixed(
                    gen_embeds.to(self._embed_dtype()),
                    type_full[:, ctx_len:],
                    indexes_full[:, :, ctx_len:],
                    full_mask[:, :, ctx_len:, :],
                    gradient_checkpointing=False,
                    past_kvs=ctx_kvs,
                )
            else:
                inputs_embeds = torch.cat(
                    [ctx_embeds, gen_embeds.to(self._embed_dtype())], dim=1
                )
                hidden = self._lm_model().forward_mixed(
                    inputs_embeds,
                    type_full,
                    indexes_full,
                    full_mask,
                    gradient_checkpointing=False,
                )[:, ctx_len:]

            # The pixel head runs on one 2D token grid, so decode view by view.
            off, stepped = 0, []
            for v, ns, z in zip(self.gen_view_indexes, noise_scales, z_imgs):
                n_v = self.view_num_tokens[v]
                x_pred = self._apply_fm_head(hidden[:, off : off + n_v], t.view(1), view=v)
                off += n_v
                z32 = self.neo_model.patchify(z, self.token_patch_size)
                v_pred = (x_pred.float() - z32) / (1 - t).clamp_min(self.t_eps)
                z32 = z32 + (t_next - t) * v_pred
                h, w = self.view_sizes[v]
                stepped.append(
                    self.neo_model.unpatchify(z32, self.token_patch_size, h, w)
                )
            z_imgs = stepped

        images = [z[0].clamp(-1.0, 1.0).cpu().float() for z in z_imgs]
        # `image` stays the first generated view (the head camera), which is what
        # the training-loop eval compares against its GT frame.
        out = {"image": images[0]}
        if len(images) > 1:
            out["images"] = images
        return out
