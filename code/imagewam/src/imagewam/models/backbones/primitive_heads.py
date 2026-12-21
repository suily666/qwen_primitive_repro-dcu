"""Action IO and losses for the primitive action space.

Replaces ``ActTower``'s two plain ``nn.Linear`` ends -- a 14-dim action encoder
and a 14-dim head -- with the typed-slot interface the design needs:

    in   noisy slots [B, N, 2, S, D] + slot type + the verb token's hidden
         -> [B, N*2*S, dim] queries the tower attends over
    out  [B, N*2*S, dim] -> v-prediction [B, N, 2, S, D]

Three things are deliberate:

* **Typed slot queries, not a padded union vector.** A per-verb parameter
  struct would change the tensor shape every time a verb is added; a typed slot
  list changes only which ids appear.  New verb = new id + new slot-type
  combination, same geometry, no retrain of the head.
* **Conditioning comes from the verb token's backbone hidden state**, not from
  a verb embedding table.  The table carries the verb's identity; the hidden
  state carries the verb AND the context it was emitted in (which object, what
  the scene looks like) -- and the tower is already built to read backbone
  hidden states.
* **Every mask is multiplicative.** A data-dependent branch that skips a loss
  term removes parameters from one rank's graph and deadlocks NCCL; that has
  already cost us one debugging cycle on a field missing from 27% of rows.
  Nothing here is ever `if`-ed on data.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...datasets.lerobot.primitive_action import (
    SLOT_DIM, SLOT_TYPE_SPACE, SPEED_ID_SPACE, VERB_ID_SPACE,
)


def rot6d_to_matrix(r6: torch.Tensor) -> torch.Tensor:
    """[..., 6] -> [..., 3, 3] by Gram-Schmidt (Zhou et al.).

    The head regresses an unconstrained 6-vector; this is the projection back
    onto SO(3).  Applied at DECODE time only -- the flow-matching target stays
    in the unconstrained parameterisation, which is what makes it continuous.
    """
    a1, a2 = r6[..., 0:3], r6[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


class SlotIO(nn.Module):
    """Slot tensor <-> tower residual stream."""

    def __init__(self, dim: int, slot_dim: int = SLOT_DIM,
                 n_slot_types: int = SLOT_TYPE_SPACE, cond_dim: int | None = None,
                 n_positions: int = 64, n_tracks: int = 2):
        super().__init__()
        self.dim, self.slot_dim = int(dim), int(slot_dim)
        self.n_positions = int(n_positions)
        self.encoder = nn.Linear(self.slot_dim, self.dim, bias=True)
        self.type_emb = nn.Embedding(int(n_slot_types), self.dim)
        # one row per parallel track (PrimitiveSpec.n_tracks; 2 = the arms, 3 adds the waist)
        self.arm_emb = nn.Embedding(int(n_tracks), self.dim)
        # index-within-primitive, so a query knows which waypoint (or which
        # chunk timestep) it is.
        #
        # `n_positions` defaults to 64 -- the shipped size, so every existing
        # checkpoint loads unchanged -- and the action-chunk ablations raise it
        # to their horizon. 64 is not a spare margin over the waypoint layout,
        # it is EXACTLY the largest S that fits, which is why a chunk_verb run
        # at H=128 died as a bare `device-side assert triggered` out of the
        # gather kernel, several frames away from the embedding that caused it
        # (job 4327). Hence the explicit check in `encode`.
        self.pos_emb = nn.Embedding(self.n_positions, self.dim)
        self.cond_proj = (nn.Linear(int(cond_dim), self.dim, bias=False)
                          if cond_dim and int(cond_dim) != self.dim else nn.Identity())
        self.head = nn.Sequential(
            nn.LayerNorm(self.dim), nn.Linear(self.dim, self.slot_dim, bias=True))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def encode(self, slots, slot_type, verb_hidden=None, slot_mask=None):
        """slots [B,N,2,S,D] -> queries [B, N*2*S, dim] (+ the flat shape).

        `verb_hidden` [B,N,2,C] is the backbone hidden at each verb token; it is
        broadcast over that primitive's slots.  None falls back to slot type +
        arm + position only, which is what an ablation of the conditioning is.
        """
        B, N, A, S, D = slots.shape
        if S > self.n_positions:
            raise ValueError(
                "slot tensor has S=%d rows but SlotIO holds only %d position "
                "embeddings. Build the policy with n_slot_positions >= S (the "
                "spec's s_max); on CUDA this otherwise surfaces as an "
                "asynchronous device-side assert in the gather kernel, with a "
                "traceback pointing at whatever op ran next." % (S, self.n_positions))
        x = self.encoder(slots)
        x = x + self.type_emb(slot_type)
        x = x + self.arm_emb(
            torch.arange(A, device=slots.device).view(1, 1, A, 1).expand(B, N, A, S))
        x = x + self.pos_emb(
            torch.arange(S, device=slots.device).view(1, 1, 1, S).expand(B, N, A, S))
        if verb_hidden is not None:
            x = x + self.cond_proj(verb_hidden).unsqueeze(3)
        if slot_mask is not None:
            x = x * slot_mask.unsqueeze(-1).to(x.dtype)
        return x.reshape(B, N * A * S, self.dim), (B, N, A, S, D)

    def decode(self, hidden, shape):
        B, N, A, S, D = shape
        return self.head(hidden).reshape(B, N, A, S, self.slot_dim)


class DepthIO(nn.Module):
    """Dense depth-patch grid <-> tower residual stream.

    Mirrors `SlotIO`, but the query set is a fixed (H, W) patch grid rather
    than a typed list of slots: every query is "the depth at patch (row,
    col)", identified by a LEARNED 2D position rather than the backbone's own
    RoPE convention.  Deliberate, not a shortcut: reusing the backbone's RoPE
    the way `anchor_rope` does for slot queries requires `grid_origin`, the
    exact token offset of the head camera's image block inside THIS sample's
    prompt -- and that bookkeeping is flagged elsewhere in this file's sibling
    module as unresolved ("a HYPOTHESIS, not a measured win"; `anchor_rope`
    defaults to off).  Depth is a training-only auxiliary signal, not the
    thing being shipped, so it should not inherit an already-open risk from a
    different feature.  Attention over the shared K/V -- which DOES carry the
    backbone's own RoPE -- is what lets the tower find the right region,
    exactly as `ActionTower` already does by default (`anchor_rope=False`).

    `grid_hw` is a config knob, not a property of the vision tower's own patch
    merger: the depth target is downsampled/pooled onto this grid regardless
    of exactly how Qwen3-VL tokenises the image, which avoids coupling this
    auxiliary branch to ViT patch-size internals it does not need to match.

    `direct=True` is the DEFAULT objective (see `DepthTowerConfig.objective`).
    The queries then carry no depth VALUE at all -- a learned base plus the
    row/col position -- because a direct regressor is handed nothing to
    denoise.  `direct=False` keeps the flow-matching path, whose queries
    encode the noisy patch value.  The two are built with disjoint parameters
    (`base` vs `encoder`) rather than one superset, so neither objective ever
    leaves a tensor without a gradient -- an unused parameter is a hard error
    under DDP and ZeRO, not a silent waste.
    """

    def __init__(self, dim: int, grid_hw: tuple[int, int], direct: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.direct = bool(direct)
        if self.direct:
            self.base = nn.Parameter(torch.zeros(self.dim))
        else:
            self.encoder = nn.Linear(1, self.dim, bias=True)
        self.row_emb = nn.Embedding(self.grid_hw[0], self.dim)
        self.col_emb = nn.Embedding(self.grid_hw[1], self.dim)
        self.head = nn.Sequential(
            nn.LayerNorm(self.dim), nn.Linear(self.dim, 1, bias=True))
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def encode(self, patches: torch.Tensor | None = None, *, batch_size: int | None = None,
               device=None) -> torch.Tensor:
        """-> queries [B, Hp*Wp, dim].

        Flow mode takes `patches` [B, Hp, Wp] (the noisy grid). Direct mode
        takes `batch_size`/`device` instead: there is no input grid, only the
        learned positional query set.
        """
        Hp, Wp = self.grid_hw
        if self.direct:
            if batch_size is None:
                raise ValueError("direct DepthIO.encode needs batch_size")
            B = int(batch_size)
            x = self.base.view(1, 1, 1, self.dim).expand(B, Hp, Wp, self.dim)
            dev = device if device is not None else self.base.device
        else:
            if patches is None:
                raise ValueError("flow DepthIO.encode needs the noisy patch grid")
            B, ph, pw = patches.shape
            if (ph, pw) != self.grid_hw:
                raise ValueError(f"expected grid {self.grid_hw}, got {(ph, pw)}")
            x = self.encoder(patches.unsqueeze(-1))
            dev = patches.device
        row = self.row_emb(torch.arange(Hp, device=dev)).view(1, Hp, 1, self.dim)
        col = self.col_emb(torch.arange(Wp, device=dev)).view(1, 1, Wp, self.dim)
        x = x + row + col
        return x.reshape(B, Hp * Wp, self.dim)

    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        """[B, Hp*Wp, dim] -> [B, Hp, Wp]."""
        Hp, Wp = self.grid_hw
        B = hidden.shape[0]
        return self.head(hidden).reshape(B, Hp, Wp)


class VerbHead(nn.Module):
    """Verb / `until` / speed-class classification off the verb token's hidden.

    A separate small classifier rather than the backbone's `lm_head`: the verb
    vocabulary is 32 wide against a 151,936-token vocabulary, so reusing the
    language head would put >99.98% of the softmax mass on tokens that can never
    be correct and make the loss scale depend on the tokenizer.
    """

    def __init__(self, hidden_size: int, n_verbs: int = VERB_ID_SPACE, n_until: int = 16,
                 n_speed: int = SPEED_ID_SPACE):
        super().__init__()
        self.norm = nn.LayerNorm(int(hidden_size))
        self.verb = nn.Linear(int(hidden_size), int(n_verbs))
        self.until = nn.Linear(int(hidden_size), int(n_until))
        # Speed is CLASSIFIED, not regressed: the class -> m/s table is a
        # deployment constant we own, so retuning the whole cell's pace is a
        # config change rather than a retrain.
        self.speed = nn.Linear(int(hidden_size), int(n_speed))

    def forward(self, hidden):
        h = self.norm(hidden)
        return self.verb(h), self.until(h), self.speed(h)


# ── losses ────────────────────────────────────────────────────────────────────
def slot_flow_loss(v_pred, v_target, slot_mask, slot_type=None, type_weights=None,
                   per_sample: bool = True, slot_weight=None):
    """Masked flow-matching loss over the slot tensor.

    Shapes are constant and the mask is MULTIPLICATIVE: no sample is ever
    branched away, so every rank runs the same collective sequence.  The
    normaliser is per-element so a batch full of padding cannot inflate the
    reported loss.

    The denominator counts (slot, DIM) pairs, not slots.  Dividing by the slot
    count alone made this exactly `slot_dim` times the true MSE -- harmless for
    the gradient direction, but it silently rescales this term against the verb
    cross-entropy in the weighted sum, and it makes the number impossible to
    check against the target's variance.  Caught by the GPU smoke test: the slot
    term sat at 13.5 where the targets implied 1.58 (a factor of 8.5 ~ D = 9).

    `per_sample=True` (the default) normalises INSIDE each sample and then
    averages, so every sample contributes equally regardless of how many slots
    it happens to have active -- Qwen-RobotManip Eq. 11.  With one global
    denominator a bimanual element, which has twice the live slots of a
    single-arm one, silently carries twice the gradient weight; and a window of
    HOLDs contributes almost nothing.  That is an embodiment-shaped bias on the
    loss, not a property of the data we want to learn.
    `slot_weight` [B, ...] is a PER-SAMPLE, per-slot multiplier on the mask --
    unlike `type_weights`, which is one scalar per slot type for the whole run.
    It goes into the DENOMINATOR as well as the numerator, so it re-apportions
    the loss rather than rescaling it: a block of rows given total weight 1
    contributes what one row would, whatever how many rows it holds. That is
    what keeps an action chunk's tail-repeat padding from dominating a long
    horizon (see action_chunk.pad_weights). None leaves the maths untouched.
    """
    m = slot_mask.unsqueeze(-1).to(v_pred.dtype).expand_as(v_pred)
    if slot_weight is not None:
        m = m * slot_weight.unsqueeze(-1).to(m.dtype)
    if type_weights is not None and slot_type is not None:
        w = torch.zeros_like(m)
        for t, val in type_weights.items():
            w = w + (slot_type == int(t)).unsqueeze(-1).to(m.dtype) * float(val)
        m = m * w
    se = (v_pred - v_target).pow(2) * m
    if not per_sample:
        return se.sum() / m.sum().clamp_min(1.0)
    B = se.shape[0]
    num = se.reshape(B, -1).sum(-1)
    den = m.reshape(B, -1).sum(-1).clamp_min(1.0)
    return (num / den).mean()


def depth_patch_loss(pred, target, valid_mask, per_sample: bool = True):
    """Masked MSE over a dense depth-patch grid, in STANDARDISED units.

    Objective-agnostic on purpose: the direct regressor passes (prediction,
    target) and the flow path passes (velocity, velocity target).  Same recipe
    as `slot_flow_loss` -- multiplicative mask, per-sample normalisation so
    every sample contributes equally regardless of how much of its frame is
    valid depth -- just over a [B, Hp, Wp] grid instead of a typed slot tensor.

    STANDARDISED, not metres, and that is the whole point of the unit note.
    Supervising raw metres under the flow objective made the per-sample loss
    exactly `(depth_error / sigma)^2`: the tower can recover the noise draw
    from its own noisy input, so the residual is the depth error divided by
    sigma, and E[1/sigma^2] under the Beta(1.5, 1) timestep schedule DIVERGES.
    Measured on job 4266: median 0.0045, max 1.77 (394x), with the top 1% of
    steps carrying 59% of the whole term -- at lambda 0.5 a single spike is
    the size of the entire slot objective, landing on the SHARED backbone.
    An analytic simulation of `(0.030 / sigma)^2` under that schedule
    reproduces the measured median to 2%.  Standardising the target is what
    makes the two ends of the interpolation the same scale; `direct` avoids
    the 1/sigma amplification entirely and is the default.

    `valid_mask` [B, Hp, Wp] marks patches with real depth.  RoboTwin's raw
    depth is uint16 millimetres with 0 = background/invalid (see
    RobotTwin2.0-Depth's README); a patch pooled from a region that is any
    mix of valid and invalid pixels should not silently count as valid, so
    the mask is built upstream (see `depth_loader.py`) from whether EVERY
    pixel pooled into that patch was valid.  Multiplicative, never a branch:
    a batch that happens to land on all-invalid depth for one sample still
    runs the same collective op on every rank, contributing zero instead of
    vanishing from the graph.  (Measured on RoboTwin2.0-Depth's sim renders
    the mask is a no-op -- 100% of pixels and 100% of patches valid over 200
    sampled frames -- but a real sensor's holes are exactly what it is for.)
    """
    m = valid_mask.to(pred.dtype)
    se = (pred - target).pow(2) * m
    if not per_sample:
        return se.sum() / m.sum().clamp_min(1.0)
    B = se.shape[0]
    num = se.reshape(B, -1).sum(-1)
    den = m.reshape(B, -1).sum(-1).clamp_min(1.0)
    return (num / den).mean()


class SlotGaussian(nn.Module):
    """A single-Gaussian POLICY head. Not a diffusion model -- read this first.

    The Gaussian here IS the action distribution: one forward pass emits the
    mean, this module supplies the scale, and the action is a draw from
    N(mean, sigma^2).  In flow matching and in diffusion the Gaussian plays the
    opposite role -- it is the NOISE, the network outputs a velocity or a score
    rather than the action, and the action falls out of an iterative chain.

    So this is `l2` with sigma unfrozen, not a cut-down diffusion: it costs one
    extra scale parameter and has capacity for exactly ONE mode.  Whether one
    mode is enough is measured, not assumed -- see
    scripts/action_space/10_slot_multimodality.py.


    Turns the regressor into a policy with a CLOSED-FORM log-probability, which
    is what makes PPO work on the continuous half the same way it already works
    on the verb head.  A flow policy cannot offer that -- its action is an ODE
    integration, and its log-density needs the divergence of the velocity field.

    State-INDEPENDENT, which is deliberate and is what PPO conventionally does
    on continuous control: a per-state sigma head tends to collapse early, and
    the exploration scale is a property of the task, not of the frame.

    Per (slot type, dim) rather than one global number because a waypoint row's
    dim 3 is a rotation component and a scalar row's dim 3 is something else
    entirely -- the same distinction that, when it was blurred on the
    NORMALISER, made `duration` swallow the whole slot loss.
    """

    def __init__(self, slot_dim: int = SLOT_DIM, n_slot_types: int = SLOT_TYPE_SPACE,
                 init_log_std: float = -1.0, min_log_std: float = -5.0,
                 max_log_std: float = 2.0):
        super().__init__()
        self.log_std = nn.Parameter(torch.full((int(n_slot_types), int(slot_dim)),
                                               float(init_log_std)))
        self.min_log_std, self.max_log_std = float(min_log_std), float(max_log_std)

    def std_for(self, slot_type):
        ls = self.log_std.clamp(self.min_log_std, self.max_log_std)
        return ls[slot_type].exp()

    def log_prob(self, mean, value, slot_type, slot_mask):
        """Joint log N(value; mean, sigma) over the LIVE entries -> [B].

        Masked entries contribute exactly zero rather than being dropped, so the
        graph is identical on every rank whatever the batch happens to contain.
        """
        ls = self.log_std.clamp(self.min_log_std, self.max_log_std)[slot_type]
        var = (2.0 * ls).exp()
        lp = -0.5 * (((value - mean) ** 2) / var + 2.0 * ls + math.log(2.0 * math.pi))
        m = slot_mask.unsqueeze(-1).to(lp.dtype)
        return (lp * m).flatten(1).sum(-1)

    def nll(self, mean, target, slot_type, slot_mask, per_sample: bool = True,
            slot_weight=None):
        """Negative log-likelihood.  TRAIN SIGMA WITH THIS, NOT THE MEAN.

        Pass a DETACHED mean (see `SlotGaussian.decoupled_loss`).  Letting the
        NLL also drive the mean is a trap we walked into and measured: the model
        can lower the loss by INFLATING sigma instead of fitting better, and once
        sigma is large the residual term r^2/sigma^2 is down-weighted, so the
        mean's own gradient shrinks and it drifts back out.

        Measured over 1500 steps: waypoint error bottomed at 46 mm around step
        360 while sigma was FALLING (0.74 -> 0.62), then degraded monotonically
        to 90 mm as sigma climbed back to 0.85.  The loss went down the whole
        time.  Giving sigma its own (larger) learning rate is what let it win
        that race.
        """
        ls = self.log_std.clamp(self.min_log_std, self.max_log_std)[slot_type]
        var = (2.0 * ls).exp()
        nll = 0.5 * (((target - mean) ** 2) / var + 2.0 * ls + math.log(2.0 * math.pi))
        m = slot_mask.unsqueeze(-1).to(nll.dtype).expand_as(nll)
        # Sigma has to be calibrated against the SAME apportionment the mean is
        # fitted under, or a horizon full of cheap padding would teach it the
        # residual scale of "hold" -- which is near zero -- and the head would
        # come out overconfident on the rows that matter.
        if slot_weight is not None:
            m = m * slot_weight.unsqueeze(-1).to(m.dtype)
        num, den = (nll * m), m
        if not per_sample:
            return num.sum() / den.sum().clamp_min(1.0)
        B = num.shape[0]
        return (num.reshape(B, -1).sum(-1) / den.reshape(B, -1).sum(-1).clamp_min(1.0)).mean()

    def decoupled_loss(self, mean, target, slot_type, slot_mask, mean_loss_fn,
                       slot_weight=None):
        """-> (total, mean_term, sigma_term): the two are fully independent.

        The mean is trained by `mean_loss_fn` alone -- bit-identical to the `l2`
        objective -- and sigma is trained by an NLL on a DETACHED mean, so it
        can calibrate without ever taking pressure off the fit.  This is what
        makes the claim "gauss is l2 with sigma unfrozen, at the same accuracy"
        actually true instead of merely intended.
        """
        if slot_weight is None:
            m = mean_loss_fn(mean, target, slot_mask)
        else:
            m = mean_loss_fn(mean, target, slot_mask, slot_weight=slot_weight)
        sgm = self.nll(mean.detach(), target, slot_type, slot_mask,
                       slot_weight=slot_weight)
        return m + sgm, m, sgm

    def sample(self, mean, slot_type, slot_mask, generator=None):
        std = self.std_for(slot_type)
        eps = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype,
                          generator=generator)
        return (mean + std * eps) * slot_mask.unsqueeze(-1).to(mean.dtype)


def verb_ce_loss(logits, target, mask, label_smoothing: float = 0.0, class_weight=None):
    """Masked cross-entropy over the (N, 2) verb grid.

    `mask` marks positions that carry a supervised verb.  Padding positions are
    zero-weighted rather than dropped, again to keep the graph identical on
    every rank.

    `class_weight` [n_classes] (v9): per-target weight, normalised by the
    weighted mask so the loss scale does not move with the batch's verb mix.
    HOLD was 41% of v8 atoms and the eval failures were HOLD-biased at every
    position; inverse-frequency weighting is the cheap counter.
    """
    B = logits.shape[0]
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        target.reshape(-1),
        reduction="none",
        label_smoothing=float(label_smoothing),
    ).reshape(target.shape)
    w = mask.to(ce.dtype)
    if class_weight is not None:
        w = w * class_weight.to(ce.dtype)[target]
    return (ce * w).sum() / w.sum().clamp_min(1.0)


def anchor_loss(pred, target, mask, huber_delta: float = 0.05):
    """Masked Huber on the (u/W, v/H, height) anchor.

    Huber rather than L2 because ~12% of anchors fall outside the head camera
    (measured): they are still supervised -- an off-image anchor is meaningful,
    it says "the target is that way" -- but they must not dominate.
    """
    m = mask.unsqueeze(-1).to(pred.dtype)
    l = F.huber_loss(pred, target, reduction="none", delta=float(huber_delta)) * m
    return l.sum() / m.sum().clamp_min(1.0)


def anchor_bin_target(anchor, grid_hw):
    """(u/W, v/H, height) -> the flat merged-patch cell the anchor falls in.

    Clamped, not masked: ~12% of anchors project outside the head view (40% of
    `retreat`), and the border cell is the honest discrete statement of "the
    target is that way".  `anchor_loss` keeps supervising the true extrapolated
    coordinate, so how far outside is still measured -- see AnchorBinHead.
    """
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    u = (anchor[..., 0].float() * gw).floor().clamp(0, gw - 1)
    v = (anchor[..., 1].float() * gh).floor().clamp(0, gh - 1)
    return (v * gw + u).long()


def anchor_bin_loss(logits, target, mask):
    """Masked cross-entropy over the head view's patch grid.

    Masked multiplicatively like every other term here: a data-dependent branch
    would take these parameters out of one rank's graph and deadlock NCCL.
    """
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        target.reshape(-1), reduction="none",
    ).reshape(target.shape)
    w = mask.to(ce.dtype)
    return (ce * w).sum() / w.sum().clamp_min(1.0)


class PrimitiveLossWeights(nn.Module):
    """Fixed loss weights, kept in one place so a config can move them."""

    def __init__(self, slot: float = 1.0, verb: float = 1.0, until: float = 0.1,
                 speed: float = 1.0, anchor: float = 0.0, depth: float = 0.0,
                 anchor_bin: float = 0.0, dsem: float = 0.0, ddepth: float = 0.0,
                 dalign: float = 0.0, cot: float = 0.0, recon: float = 0.0,
                 al_depth: float = 0.0, al_fdepth: float = 0.0, al_video: float = 0.0):
        """`anchor`, `depth`, `dsem` and `ddepth` all default to 0: none is on
        the execution path (they are training-only auxiliary regularisers, see
        `qwen3vl_primitive.DepthTower` and `DistillHead`), so whether
        supervising them helps is an ABLATION, not an assumption.

        `dsem`/`ddepth` are the feature-distillation terms and are SEPARATE
        from `depth`: that one weights the depth TOWER reconstructing a depth
        image off layers 0-13, this one weights a two-Linear head on the final
        layer matching a frozen teacher. They cost very different amounts and
        the first one measured -12.3 pt, so they must never share a number.
        """
        super().__init__()
        self.slot, self.verb, self.until = slot, verb, until
        self.speed, self.anchor, self.depth = speed, anchor, depth
        self.anchor_bin = anchor_bin
        self.dsem, self.ddepth = dsem, ddepth
        # Spatial-Forcing alignment (the "sf" recipe): cosine to VGGT's own
        # tokens at an intermediate layer. Its own weight, never shared with
        # dsem/ddepth -- different head, different layer, different target.
        self.dalign = dalign
        # Latent-CoT CE through the bottleneck (latent_cot.py); training-only.
        self.cot = cot
        # VGGT-Omega's own reconstruction loss on the trainable geo stream's
        # heads (geo_recon_loss.py); training-only, never on the action path.
        self.recon = recon
        # LingBot-VLA 2.0 align queries (align_queries.py): current depth,
        # future (element-end) depth, current+future DINO-video. Training-only.
        self.al_depth, self.al_fdepth, self.al_video = al_depth, al_fdepth, al_video

    def combine(self, parts: dict) -> torch.Tensor:
        total = None
        for k in ("slot", "verb", "until", "speed", "anchor", "depth", "anchor_bin",
                  "dsem", "ddepth", "dalign", "cot", "recon",
                  "al_depth", "al_fdepth", "al_video"):
            if k not in parts:
                continue
            term = getattr(self, k) * parts[k]
            total = term if total is None else total + term
        return total


class DistillHead(nn.Module):
    """Semantic + depth targets read off the FINAL layer's image tokens.

    Deliberately not a tower.  The depth branch already in this file gives its
    own queries ten transformer blocks over the backbone's K/V, reads those
    K/V from layers 0-13, and cost -12.3 pt of RoboTwin success rate at
    lambda 0.05 (`docs/depth_lambda005_eval_20260920.md`).  GaussianWAM's
    ablation runs the other way: supervising layer 10 scores 67.86, layer 20
    68.44, and the FINAL layer 71.29.  So this head is two Linears on the last
    hidden state and nothing else -- the cheapest thing that can carry the
    signal, attached where the paper measured it to work.

    Outputs per image token: a `sem_dim` semantic vector (cosine-matched to a
    projected DINOv3 feature) and one depth scalar (L1-matched to VGGT).  No
    alpha/coverage head: that target is a Gaussian-rendering artefact, and it
    is worth 0.3 pt in the paper's own ablation (71.29 vs 70.99 without).

    Like `DepthIO` this is training-only; a policy built without a config has
    no such attribute and an old checkpoint loads through `strict=False`.
    """

    def __init__(self, dim: int, sem_dim: int = 64, hidden: int | None = None):
        super().__init__()
        self.dim = int(dim)
        self.sem_dim = int(sem_dim)
        h = int(hidden) if hidden else max(self.sem_dim * 4, 256)
        self.sem = nn.Sequential(
            nn.Linear(self.dim, h), nn.GELU(), nn.Linear(h, self.sem_dim))
        self.depth = nn.Sequential(
            nn.Linear(self.dim, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, tokens):
        """`tokens` [B, N, dim] -> (sem [B, N, sem_dim], depth [B, N])."""
        return self.sem(tokens), self.depth(tokens).squeeze(-1)


class AlignHead(nn.Module):
    """Spatial Forcing's student projector: BatchNorm, then a 2-layer MLP.

    `MLP(BN(x))` in their eq. 3, mapping a backbone image token to the
    teacher's width so it can be cosine-aligned with VGGT's own token. BN over
    the channel axis, statistics taken across every supervised token of the
    batch (B x views x cells), because an intermediate LLM hidden state has a
    few outlier channels orders of magnitude above the rest and a plain MLP
    would spend its first layer undoing them.

    Training-only, like `DistillHead`: a policy built without the sf recipe
    has no such attribute and a checkpoint trained with it loads through the
    deploy side's `strict=False`.
    """

    def __init__(self, dim: int, out_dim: int = 2048, hidden: int = 2048):
        super().__init__()
        self.dim, self.out_dim = int(dim), int(out_dim)
        self.bn = nn.BatchNorm1d(self.dim)
        self.mlp = nn.Sequential(nn.Linear(self.dim, int(hidden)), nn.GELU(),
                                 nn.Linear(int(hidden), self.out_dim))

    def forward(self, tokens):
        """`tokens` [..., dim] -> [..., out_dim]."""
        lead = tokens.shape[:-1]
        x = self.bn(tokens.reshape(-1, self.dim))
        return self.mlp(x).reshape(*lead, self.out_dim)


def view_tokens(hidden, visual_pos_masks, image_grid_thw, n_views, merge=2):
    """The first `n_views` images' token grids: ([B, n_v, C] per view, grids).

    `hidden` [B, L, C]; `visual_pos_masks` [B, L], True at every image token of
    every image (current views, then recent frames); `image_grid_thw` [B*n_img,
    3], one (t, h, w) row per image in batch-then-prompt order -- the
    processor's own record, so a camera resized anywhere upstream changes the
    count here instead of silently shifting every later grid. Images are cut
    per sample by cumulative token count, because the text before the first
    image differs per sample.

    Returns (a list of [B, gh_v*gw_v, C], one per view, and [(gh_v, gw_v)]).
    Views may tokenise differently -- on RoboTwin the head camera is 480x640
    (15x20 tokens) and the wrists are DECODED at 256x320 (8x10), whatever
    info.json says -- but each view's grid must be the same across the batch.
    """
    if visual_pos_masks is None or image_grid_thw is None:
        raise ValueError("view_tokens needs enc['visual_pos_masks'] and "
                         "enc['image_grid_thw']; both are None unless the prompt "
                         "actually carried images")
    B, L, C = hidden.shape
    g = image_grid_thw.tolist()
    if len(g) % B:
        raise ValueError("%d image grids for a batch of %d" % (len(g), B))
    n_img = len(g) // B
    if n_views > n_img:
        raise ValueError("asked for %d views but each sample has %d images"
                         % (n_views, n_img))
    m2 = int(merge) * int(merge)
    grids, out = None, []
    for b in range(B):
        pos = visual_pos_masks[b].nonzero(as_tuple=False).squeeze(-1)
        rows = g[b * n_img:(b + 1) * n_img]
        counts = [t * h * w // m2 for t, h, w in rows]
        if pos.numel() != sum(counts):
            raise ValueError("sample %d has %d image tokens but its grids account "
                             "for %d" % (b, int(pos.numel()), sum(counts)))
        these = [(h // int(merge), w // int(merge)) for _, h, w in rows[:n_views]]
        if grids is None:
            grids = these
        elif these != grids:
            raise ValueError("camera grids differ across the batch: %s vs %s"
                             % (grids, these))
        per, o = [], 0
        for v in range(n_views):
            per.append(hidden[b, pos[o:o + counts[v]]])
            o += counts[v]
        out.append(per)
    return [torch.stack([out[b][v] for b in range(B)]) for v in range(n_views)], grids


def head_view_tokens(last, visual_pos_masks, grid_hw):
    """The head camera's patch tokens, [B, Hh*Wh, C], out of a packed prompt.

    `visual_pos_masks` is [B, L] and True at EVERY image token -- all three
    cameras plus any recent frames.  The head view is images[0] (PromptBuilder
    lays out current views first and CameraLayout requires the head view
    first), so its grid is the FIRST Hh*Wh of them.

    Taken per sample rather than by a shared slice: prompts differ in length
    and in how much precedes the first image, so a constant offset would be
    right on one batch and silently off by a few tokens on the next.
    """
    if visual_pos_masks is None or grid_hw is None:
        raise ValueError(
            "head_view_tokens needs enc['visual_pos_masks'] and enc['grid_hw']; "
            "both are None unless the prompt actually carried images")
    B, L, C = last.shape
    n = int(grid_hw[0]) * int(grid_hw[1])
    out = last.new_empty((B, n, C))
    for b in range(B):
        pos = visual_pos_masks[b].nonzero(as_tuple=False).squeeze(-1)
        if pos.numel() < n:
            raise ValueError(
                "sample %d has %d image tokens but the head grid needs %d "
                "(grid_hw=%s) -- the layout changed under this head"
                % (b, int(pos.numel()), n, tuple(grid_hw)))
        out[b] = last[b, pos[:n]]
    return out
