"""Assemble the Qwen3-VL prompt: views, recent frames, verb slots.

    [ instruction ] [ <img> head ] [ <img> wrists ] [ <img> recent x3 ]
                                                     ^^^^^^^^^^^^^^^^^
                                                     each gets a learned dt
                                                     embedding added to its
                                                     image tokens
    [ proprio_L proprio_R ] [ v_00 v_01 v_10 ... ]
      ^^^^^^^^^^^^^^^^^^^     ^^^^^^^^^^^^^^^^^^^
      RESERVED POSITIONS, not tokens.  The filler id is never read: the policy
      overwrites these embeddings with the encoded state and the verb
      embeddings from its own 33-row table.

WHY NO VERB TOKENS IN THE VOCABULARY
------------------------------------
An earlier version added <|verb_*|> to the tokenizer and called
`resize_token_embeddings`.  Nothing ever read them through the LM head -- the
verb prediction comes from `VerbHead` on the hidden states -- so the only thing
those ids did was force the 311M embedding table to be trainable for the sake
of 12 vectors, and silently reshape the released checkpoint (the table is 151936
rows, the tokenizer 151669, so resizing to len(tokenizer)+14 DROPPED 253 rows).

WHY THE RECENT FRAMES CARRY AN EXPLICIT dt
------------------------------------------
The processor lays every image out on the same positional footing; nothing in
the token stream says how long ago a frame was taken.  Primitive durations vary
from half a second to two, so a model left to infer the gap from token ORDER
would be told, falsely and consistently, that it is constant -- and velocity is
displacement over dt, so it becomes unrecoverable rather than merely noisy.
The dt embedding is added to exactly the token span of its own frame.

The spans are computed from `image_grid_thw`, which the processor returns, and
not from counting `<|image_pad|>` tokens by hand: the merge size and any future
change to the placeholder scheme live in that tensor, not in our arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

DEFAULT_INSTRUCTION = (
    "You are controlling a dual-arm robot. Task: {task}\n"
    "Emit the next primitives."
)


@dataclass
class PromptLayout:
    """Where everything ended up, so the caller never counts tokens itself."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    pixel_values: torch.Tensor | None
    image_grid_thw: torch.Tensor | None
    verb_positions: torch.Tensor          # [B, N, 2]
    history_positions: torch.Tensor | None = None      # [B, H, 2]
    recent_spans: list = field(default_factory=list)   # [(start, end)] per recent frame
    proprio_positions: torch.Tensor | None = None      # [B, 2]
    recent_mask: torch.Tensor | None = None            # [B, n_recent, L] bool
    n_images: int = 0
    slot_token_id: int = 0     # the filler the reserved positions carry
    n_recent: int = 0
    # Latent CoT (latent_cot.py). The latents are RESERVED POSITIONS right
    # before the verb block (the policy derives them from verb_positions); the
    # CoT tail is training-only text after the verb block. [B, L] each, None
    # when the prompt carries no CoT.
    n_latent: int = 0
    #: LingBot align queries reserved right before the latents (policy derives
    #: their positions from verb_positions); 0 = none.
    n_align: int = 0
    #: In-sequence slot queries (qwen3vl_primitive.SlotQueryConfig), reserved
    #: right AFTER the verb block. N*T*S_max filler positions whose embeddings
    #: the policy overwrites with its own table, exactly like the latents; the
    #: policy derives their positions from verb_positions. 0 = none (tower).
    n_slotq: int = 0
    cot_group: torch.Tensor | None = None     # 0 prompt/pad, 1 group A, 2 group B
    cot_targets: torch.Tensor | None = None   # next-token target from p, -100 = none
    cot_weight: torch.Tensor | None = None

    def lm_kwargs(self, recent_dt_index=None, recent_valid=None):
        """What goes into the policy's `lm_kwargs`.

        The recent-frame spans travel with it because the dt embedding has to be
        added AFTER the image features are merged in, which happens inside the
        policy's forward.
        """
        out = {"input_ids": self.input_ids}
        if self.pixel_values is not None:
            out["pixel_values"] = self.pixel_values
            out["image_grid_thw"] = self.image_grid_thw
        if recent_dt_index is not None:
            out["recent_spans"] = (self.recent_mask if self.recent_mask is not None
                                   else self.recent_spans)
            out["recent_dt_index"] = recent_dt_index
            out["recent_valid"] = recent_valid
        return out

    def to(self, device):
        for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw",
                  "verb_positions", "proprio_positions", "recent_mask",
                  "history_positions", "cot_group", "cot_targets", "cot_weight"):
            t = getattr(self, k)
            if t is not None:
                setattr(self, k, t.to(device))
        return self


class PromptBuilder:
    def __init__(self, processor, n_lookahead: int = 8, n_recent: int = 3,
                 n_proprio: int = 2, n_history: int | None = None,
                 instruction_template: str = DEFAULT_INSTRUCTION,
                 n_latent: int = 0, cot_weights=(1.0, 0.3), n_align: int = 0,
                 n_tracks: int = 2, n_slotq: int = 0):
        self.proc = processor
        # Parallel tracks per element (PrimitiveSpec.n_tracks): the verb and history blocks are
        # N x n_tracks reserved positions. 2 = the arms (byte-identical layout to before).
        self.n_tracks = int(n_tracks)
        # In-sequence slot queries: N x n_tracks x S_max reserved positions AFTER
        # the verb block (see Qwen3VLPrimitivePolicy.slotq_positions / SlotQueryConfig).
        # The count must equal what the policy was built with -- a mismatch
        # surfaces as the policy's slotq_positions running past the prompt.
        self.n_slotq = int(n_slotq)
        self.tok = getattr(processor, "tokenizer", processor)
        self.n_lookahead = int(n_lookahead)
        self.n_recent = int(n_recent)
        self.n_proprio = int(n_proprio)
        # Latent CoT: n_latent reserved positions IMMEDIATELY before the verb
        # block, at train and at deploy alike (the policy derives their
        # positions from verb_positions, so the two cannot disagree).
        self.n_latent = int(n_latent)
        # LingBot align queries (align_queries.py): n_align reserved positions
        # right before the latents, train and deploy alike. 0 = none.
        self.n_align = int(n_align)
        self.cot_tok = None
        if self.n_latent:
            from .latent_cot import CotTokenizer, latent_groups
            latent_groups(self.n_latent)          # validates the count
            self.cot_tok = CotTokenizer(self.tok, *cot_weights)
        # Default from PrimitiveSpec rather than a literal. The number of
        # RESERVED POSITIONS and the length of the history tensor written into
        # them are the same constant in two files; when they disagreed the
        # scatter failed with "index [4, 8, 2048] ... src [4, 4, 2048]", which
        # is only legible if you already know what both numbers mean.
        if n_history is None:
            from .primitive_action import PrimitiveSpec
            n_history = PrimitiveSpec().n_history
        self.n_history = int(n_history)
        self.template = instruction_template
        tok = self.tok
        sid = getattr(tok, "pad_token_id", None)
        if sid is None:
            sid = getattr(tok, "eos_token_id", None)
        self.slot_token_id = int(sid if sid is not None else 0)

    def install_verb_tokens(self, verb_tokens, model=None):
        """Install the verb vocabulary AND the two proprio placeholders.

        The proprio tokens are real tokens in `input_ids`, not a splice, because
        Qwen3-VL reads `input_ids` to find its image placeholders and to build
        the mrope index: a prompt handed over as embeddings carries no images at
        all.  Their embeddings are overwritten with the encoded state after the
        image features have been merged in.
        """
        raise RuntimeError(
            "install_verb_tokens() is gone: the verb and proprio slots are no longer "
            "tokens. They are RESERVED POSITIONS whose embeddings the policy writes "
            "(see PromptBuilder.build and Qwen3VLPrimitivePolicy._forward_merged). "
            "Nothing reads them through the LM head, so putting them in the "
            "vocabulary bought nothing and cost the whole 311M embedding table.")

    def build(self, images, task, device=None, cot=None):
        """`images` is [current views..., recent frames...] as PIL or [3,H,W] in [0,1].

        The tail of the prompt is `n_proprio + N*2` RESERVED POSITIONS: their ids
        are a filler the model never reads, because the policy overwrites their
        embeddings with the encoded proprio and the (teacher-forced or decoded)
        verb embeddings.

        This is what makes the train and test layouts identical BY CONSTRUCTION
        rather than by agreement.  The previous design put teacher-forced verb
        TOKENS in `input_ids`, so training and inference built the sequence from
        two different code paths -- and a one-token difference between them would
        have shifted every `verb_positions` read with nothing failing.
        """
        n_img = len(images)
        text = self.template.format(task=task) + "<|vision_start|><|image_pad|><|vision_end|>" * n_img
        enc = self.proc(text=[text], images=list(images), return_tensors="pt")
        ids = enc["input_ids"]
        B = ids.shape[0]

        T = self.n_tracks
        n_verb = self.n_lookahead * T
        n_hist = self.n_history * T
        n_lat = self.n_latent
        n_al = self.n_align
        n_extra = n_hist + self.n_proprio + n_al + n_lat + n_verb + self.n_slotq
        # Any non-vision id works: these positions are overwritten before the
        # first layer, so the filler's identity is never read. It must NOT be
        # the image or video token -- those are counted against the ViT features.
        ids = torch.cat([ids, torch.full((B, n_extra), self.slot_token_id,
                                         dtype=ids.dtype, device=ids.device)], dim=1)
        base = ids.shape[1] - n_extra
        # History FIRST, then proprio, then the verb stream. Attention is causal,
        # so "what have I already done" has to sit before the slots that answer
        # "what next" for them to see it at all; proprio before the verbs for the
        # same reason (the verb head decides GRASP vs PLACE from the gripper).
        hpos = (base + torch.arange(n_hist)).view(1, self.n_history, T).expand(B, -1, -1)
        ppos = (base + n_hist
                + torch.arange(self.n_proprio)).view(1, -1).expand(B, -1)
        vpos = (base + n_hist + self.n_proprio + n_al + n_lat
                + torch.arange(n_verb)).view(1, self.n_lookahead, T).expand(B, -1, -1)
        cot_group = cot_targets = cot_weight = None
        if cot is not None:
            if not n_lat:
                raise ValueError("a CoT label was given but this PromptBuilder has no "
                                 "latents (n_latent=0); the CoT would have nothing to read")
            from .latent_cot import shift_targets
            t_ids, t_lab, t_grp, t_w = self.cot_tok(cot)
            n0 = ids.shape[1]
            if t_ids:
                ids = torch.cat([ids, torch.as_tensor([t_ids], dtype=ids.dtype)], dim=1)
            L = ids.shape[1]
            grp = [0] * n0 + list(t_grp)
            lab = [-100] * n0 + list(t_lab)
            wts = [0.0] * n0 + list(t_w)
            cot_group = torch.as_tensor([grp], dtype=torch.int8)
            cot_targets = torch.as_tensor([shift_targets(lab, grp)], dtype=torch.long)
            cot_weight = torch.as_tensor([wts], dtype=torch.float32)
            assert cot_group.shape[1] == L
        attn = torch.ones_like(ids, dtype=torch.bool)

        spans = self._image_spans(enc)[-self.n_recent:] if self.n_recent else []
        layout = PromptLayout(
            input_ids=ids, attention_mask=attn,
            pixel_values=enc.get("pixel_values"), image_grid_thw=enc.get("image_grid_thw"),
            verb_positions=vpos.contiguous(), recent_spans=spans,
            proprio_positions=ppos.contiguous(), n_images=n_img,
            history_positions=hpos.contiguous(),
            slot_token_id=self.slot_token_id, n_recent=self.n_recent,
            n_latent=n_lat, n_align=n_al, n_slotq=self.n_slotq,
            cot_group=cot_group, cot_targets=cot_targets, cot_weight=cot_weight)
        return layout.to(device) if device is not None else layout

    def build_batch(self, images_per_sample, tasks, device=None):
        """One prompt per sample, right-padded to a common length.

        The batch does NOT share a layout: the instruction is a different number
        of tokens for every task, so each sample's images, proprio slots and
        verb block sit at different absolute positions.  Every position this
        returns is therefore PER SAMPLE, and the recent-frame spans come back as
        a [B, n_recent, L] mask rather than one list -- a shared list would put
        each sample's dt embedding on some other sample's pixels.

        Padding goes on the RIGHT, after the verb block.  Attention is causal,
        so a padded tail cannot reach any verb slot's hidden state; padding on
        the left would instead move every position by a per-sample amount.
        """
        lays = [self.build(imgs, task=t) for imgs, t in zip(images_per_sample, tasks)]
        return collate_layouts(lays, self.n_recent, self.slot_token_id, device)

    def _image_spans(self, enc):
        """[(start, end)) of every image's token block, in prompt order.

        Derived from `image_grid_thw` and the placeholder positions rather than
        assumed: the number of tokens per image depends on the merge size and on
        each image's own resolution, so hard-coding it would break the moment a
        view is resized.
        """
        ids = enc["input_ids"][0]
        grid = enc.get("image_grid_thw")
        pad_id = getattr(self.proc, "image_token_id", None)
        if pad_id is None:
            pad_id = self.tok.convert_tokens_to_ids("<|image_pad|>")
        pos = (ids == pad_id).nonzero(as_tuple=True)[0]
        if grid is None or pos.numel() == 0:
            return []
        merge = int(getattr(getattr(self.proc, "image_processor", None), "merge_size", 2))
        spans, cur = [], 0
        for t, h, w in grid.tolist():
            n = t * h * w // (merge * merge)
            spans.append((int(pos[cur]), int(pos[cur + n - 1]) + 1))
            cur += n
        return spans


def build_verb_stream(verb_id, bop_id: int):
    """[B, N, 2] verb ids -> teacher-forced verb INPUT ids [B, N*2], shifted right.

    Shifted right: slot p carries the verb BEFORE it, so a slot never sees its
    own answer.  These are VERB ids in the policy's own small table, not token
    ids in the LM vocabulary -- there is no vocabulary involved any more.
    """
    B, N, A = verb_id.shape
    flat = verb_id.reshape(B, N * A)
    bop = torch.full((B, 1), int(bop_id), dtype=flat.dtype, device=flat.device)
    return torch.cat([bop, flat[:, :-1]], dim=1)

def collate_layouts(lays, n_recent, slot_token_id, device=None):
    """Pad per-sample layouts into one batch.

    Split out of `build_batch` so the EXPENSIVE half -- the processor call that
    turns images into pixel_values -- can run in a dataloader WORKER, while only
    this cheap padding runs in the training process. With eight ranks each
    feeding a GPU, a per-step processor call in the main process is the
    bottleneck, not the model.
    """
    L = max(int(l.input_ids.shape[1]) for l in lays)
    B, n_rec = len(lays), int(n_recent)

    ids = torch.full((B, L), int(slot_token_id), dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.bool)
    rmask = torch.zeros((B, n_rec, L), dtype=torch.bool)
    for i, l in enumerate(lays):
        n = int(l.input_ids.shape[1])
        ids[i, :n] = l.input_ids[0]
        attn[i, :n] = True
        for k, (a, b) in enumerate(l.recent_spans[:n_rec]):
            rmask[i, k, a:b] = True

    cg = ct = cw = None
    if any(l.cot_group is not None for l in lays):
        # Samples without a CoT label keep an all-zero group row: their latents
        # are still in the prompt, they just get no CE this step.
        cg = torch.zeros((B, L), dtype=torch.int8)
        ct = torch.full((B, L), -100, dtype=torch.long)
        cw = torch.zeros((B, L), dtype=torch.float32)
        for i, l in enumerate(lays):
            if l.cot_group is not None:
                n = int(l.cot_group.shape[1])
                cg[i, :n] = l.cot_group[0]
                ct[i, :n] = l.cot_targets[0]
                cw[i, :n] = l.cot_weight[0]

    px = [l.pixel_values for l in lays if l.pixel_values is not None]
    grid = [l.image_grid_thw for l in lays if l.image_grid_thw is not None]
    out = PromptLayout(
        input_ids=ids, attention_mask=attn,
        pixel_values=torch.cat(px, dim=0) if px else None,
        image_grid_thw=torch.cat(grid, dim=0) if grid else None,
        verb_positions=torch.cat([l.verb_positions for l in lays], dim=0),
        recent_spans=[], recent_mask=rmask,
        proprio_positions=torch.cat([l.proprio_positions for l in lays], dim=0),
        history_positions=torch.cat([l.history_positions for l in lays], dim=0),
        n_images=lays[0].n_images, slot_token_id=int(slot_token_id),
        n_recent=n_rec, n_latent=int(lays[0].n_latent), n_align=int(lays[0].n_align),
        n_slotq=int(lays[0].n_slotq),
        cot_group=cg, cot_targets=ct, cot_weight=cw)
    return out.to(device) if device is not None else out
