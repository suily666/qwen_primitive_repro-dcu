"""Cross-morphology conditioning: tell the action expert what robot it is driving.

Two things go wrong when one action head serves many embodiments, and they need
different fixes:

  A  THE COLUMNS MEAN DIFFERENT THINGS.  The exported action vector is
     pos(3)+quat(4)+[aperture(1) | hand joints(J)] per side, padded to a common
     width.  Columns 0..6 are identical everywhere (rig-frame TCP), but column 7
     is a normalised jaw opening on a gripper line and a thumb joint angle on a
     dexterous one -- and at the corpus's real width of 28 (G1 + Dex3, bimanual)
     each of the eight 16-wide gripper lines is 42.9% pad.  A shared ``nn.Linear(D, H)`` must then learn one weight
     column serving contradictory meanings.  Fixed by GENERATING the encoder and
     head columns from a per-slot descriptor: a new robot brings a descriptor,
     not new parameters, and pad columns are generated from a pad descriptor
     instead of aliasing onto someone's thumb.

  B  THE MODEL DOES NOT KNOW WHICH ROBOT IT IS.  Fixed by FiLM: a global
     descriptor is projected and added into the action DiT's timestep vector,
     which drives every block's modulation.  This is deliberately the strong
     site rather than an extra context token -- a token can be ignored by
     attention, a modulation cannot.

Both read `out/ego2robot/embodiment_descriptors.json` (built by
`scripts/ego2robot/embodiment_descriptor.py`), which carries values, a validity
mask, and the frozen standardisation table.  Everything is emitted as
(values, valid) so "this line has no URDF" is representable: `human_ego` is an
embodiment here like any other.

INITIALISATION IS A NO-OP BY CONSTRUCTION.  `GlobalFiLM`'s last layer is
zero-initialised, so `vec` is bit-identical to the unconditioned model at step 0
and an existing checkpoint keeps its behaviour when conditioning is switched on.
The slot hypernetwork cannot be zero-initialised (it *is* the encoder), so it is
scaled to match what `nn.Linear(D, H)` would have produced.
"""

from __future__ import annotations

import json
import math
import contextlib
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn


class EmbodimentDescriptorTable:
    """The descriptor file, standardised once and served as tensors.

    Standardisation uses the mean/std FROZEN into the file rather than batch
    statistics: a single-embodiment run must standardise identically to the
    mixed run, or a checkpoint moved between them silently changes meaning.
    """

    def __init__(self, path: str, drop_prob: float = 0.0):
        with open(path) as f:
            d = json.load(f)
        self.path = path
        self.schema_version = int(d.get("schema_version", 0))
        self.slot_fields = list(d["slot_fields"])
        self.global_fields = list(d["global_fields"])
        self.joint_fields = list(d["joint_fields"])
        self.f_slot = 2 * len(self.slot_fields)
        self.f_global = 2 * len(self.global_fields)
        self.f_joint = 2 * len(self.joint_fields)
        self.drop_prob = float(drop_prob)
        self._norm = d["norm"]
        self._lines: Dict[str, Dict[str, torch.Tensor]] = {}
        for key, ln in d["lines"].items():
            self._lines[key] = dict(
                slot=self._std(ln["slot"], ln["slot_valid"], "slot", self.slot_fields),
                glob=self._std([ln["global"]], [ln["global_valid"]], "global",
                               self.global_fields)[0],
                joints=self._std(ln["joints"], ln["joints_valid"], "joints",
                                 self.joint_fields),
                names=list(ln["slot_names"]),
                action_dim=int(ln["action_dim"]),
                # Which columns are real.  Kept as its own vector because after
                # standardisation `kind_pad` is no longer 0/1 and cannot be read
                # back out of the descriptor by thresholding.
                live=torch.ones(int(ln["action_dim"]), dtype=torch.float32),
            )
        self.pad_slot = self._std([d["pad_slot"]], [d["pad_slot_valid"]], "slot",
                                  self.slot_fields)[0]

    def _std(self, values, valid, block, fields):
        v = torch.tensor(values, dtype=torch.float32).reshape(-1, len(fields))
        m = torch.tensor(valid, dtype=torch.float32).reshape(-1, len(fields))
        mean = torch.tensor(self._norm[block]["mean"], dtype=torch.float32)
        std = torch.tensor(self._norm[block]["std"], dtype=torch.float32)
        # Standardise only where the field was measured, then carry the mask
        # alongside: `concat(z * valid, valid)` lets the MLP tell "0 because
        # absent" from "0 because average", which a bare zero cannot.
        z = ((v - mean) / std) * m
        return torch.cat([z, m], dim=-1)

    def keys(self) -> Sequence[str]:
        return tuple(self._lines)

    def line(self, key: str) -> Dict[str, Any]:
        if key not in self._lines:
            raise KeyError(
                f"embodiment {key!r} has no descriptor in {self.path}; known: "
                f"{sorted(self._lines)}. Rebuild with embodiment_descriptor.py "
                f"rather than falling back to a zero descriptor."
            )
        return self._lines[key]

    def batch(self, keys: Sequence[str], action_dim: int,
              device=None, dtype=torch.float32) -> Dict[str, torch.Tensor]:
        """Descriptors for one batch, padded to the batch's action width.

        A line narrower than `action_dim` is padded with the PAD descriptor row,
        matching `action_dim_is_pad` on the action tensor itself -- the two must
        agree column for column or the hypernetwork labels real data as pad.
        """
        slots, globs, joints, jmask, live = [], [], [], [], []
        n_j = max(self.line(k)["joints"].shape[0] for k in keys)
        for k in keys:
            ln = self.line(k)
            s, lv = ln["slot"], ln["live"]
            if s.shape[0] > action_dim:
                raise ValueError(
                    f"{k} has {s.shape[0]} action columns but the batch is "
                    f"{action_dim} wide; action_output_dim is too small for this mix"
                )
            if s.shape[0] < action_dim:
                n_pad = action_dim - s.shape[0]
                s = torch.cat([s, self.pad_slot.expand(n_pad, -1)], 0)
                lv = torch.cat([lv, torch.zeros(n_pad)], 0)
            slots.append(s)
            live.append(lv)
            globs.append(ln["glob"])
            j = ln["joints"]
            pad = torch.zeros(n_j - j.shape[0], self.f_joint)
            joints.append(torch.cat([j, pad], 0) if pad.numel() else j)
            jmask.append(torch.cat([torch.ones(j.shape[0]), torch.zeros(n_j - j.shape[0])]))
        out = dict(
            slot=torch.stack(slots), live=torch.stack(live), glob=torch.stack(globs),
            joints=torch.stack(joints) if n_j else torch.zeros(len(keys), 0, self.f_joint),
            joints_mask=torch.stack(jmask) if n_j else torch.zeros(len(keys), 0),
        )
        return {k: v.to(device=device, dtype=dtype) for k, v in out.items()}

    def dropout_(self, desc: Dict[str, torch.Tensor], training: bool,
                 generator=None) -> Dict[str, torch.Tensor]:
        """Zero whole descriptors for a fraction of the batch.

        Three things at once: it gives the no-descriptor baseline inside the same
        run, it stops the model treating the descriptor as a 14-way embodiment ID
        it can memorise (which would defeat the point -- generalising to an arm
        we did not train on), and it keeps the video/proprio channel carrying
        morphology rather than outsourcing it.  Values AND mask go to zero, a
        state no real line produces.
        """
        if not training or self.drop_prob <= 0:
            return desc
        b = desc["glob"].shape[0]
        keep = (torch.rand(b, device=desc["glob"].device, generator=generator)
                >= self.drop_prob).to(desc["glob"].dtype)
        # `live` is deliberately NOT dropped: it says which columns exist, which
        # is a property of the batch's action tensor, not of the conditioning
        # being offered.  Zeroing it would change the arithmetic, not the
        # information available.
        return {
            "slot": desc["slot"] * keep[:, None, None],
            "live": desc["live"],
            "glob": desc["glob"] * keep[:, None],
            "joints": desc["joints"] * keep[:, None, None],
            "joints_mask": desc["joints_mask"] * keep[:, None],
        }


# --------------------------------------------------------------------------- #
# A -- generated action encoder / head columns
# --------------------------------------------------------------------------- #


class SlotHypernet(nn.Module):
    """Generates the per-column weights of the action encoder and head.

    Replaces ``action_encoder: Linear(D, H)`` and ``head.linear: Linear(H, D)``.
    Each action column k contributes ``a[..., k] * W[k]`` where ``W[k]`` is
    produced from column k's descriptor, so two columns with the same meaning on
    different robots share a weight vector by construction, and a column that is
    pad on this line contributes a pad-descriptor weight instead of borrowing
    whatever the previous line kept there.
    """

    def __init__(self, f_slot: int, hidden_dim: int, mlp_hidden: int = 256):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.enc = nn.Sequential(
            nn.Linear(f_slot, mlp_hidden), nn.SiLU(), nn.LayerNorm(mlp_hidden),
            nn.Linear(mlp_hidden, hidden_dim))
        self.dec = nn.Sequential(
            nn.Linear(f_slot, mlp_hidden), nn.SiLU(), nn.LayerNorm(mlp_hidden),
            nn.Linear(mlp_hidden, hidden_dim))
        self.enc_bias = nn.Parameter(torch.zeros(hidden_dim))
        # Match what `nn.Linear(D, H)` would have produced, so switching a
        # pretrained action DiT onto generated columns does not also change the
        # scale of everything downstream of the encoder.
        #
        # nn.Linear(D, H) inits uniform(+-1/sqrt(D)), so var(W) = 1/(3D) and the
        # output std is std(a)/sqrt(3) -- independent of D.  Here the 1/sqrt(D)
        # is applied to the GENERATED W instead (`_scale`), which leaves
        # std(y) = std(a) * std(W); so W itself must come out at std 1/sqrt(3).
        # The LayerNorm is what makes that reachable by construction rather than
        # by luck: it pins the pre-projection activation at unit variance, so the
        # final layer's init fixes the output scale regardless of how the
        # descriptor statistics happen to be distributed.
        for m in (self.enc[-1], self.dec[-1]):
            nn.init.normal_(m.weight, std=(3.0 * mlp_hidden) ** -0.5)
            nn.init.zeros_(m.bias)

    @staticmethod
    def _scale(live: torch.Tensor) -> torch.Tensor:
        return torch.rsqrt(live.sum(-1).clamp(min=1.0))[:, None, None]

    def encode(self, action: torch.Tensor, slot_desc: torch.Tensor,
               live: torch.Tensor) -> torch.Tensor:
        """[B,T,D] x [B,D,F] -> [B,T,H]."""
        W = self.enc(slot_desc) * self._scale(live)
        return torch.einsum("btd,bdh->bth", action * live[:, None, :], W) + self.enc_bias

    def decode(self, x: torch.Tensor, slot_desc: torch.Tensor,
               live: torch.Tensor) -> torch.Tensor:
        """[B,T,H] x [B,D,F] -> [B,T,D]."""
        W = self.dec(slot_desc) * self._scale(live)
        return torch.einsum("bth,bdh->btd", x, W) * live[:, None, :]


class SlotConditionedActionHead(nn.Module):
    """`Flux2ActionHead` with its output projection generated per column.

    Keeps the adaLN modulation and final norm identical to the unconditioned
    head; only the `linear` weight becomes a function of the slot descriptors.
    """

    def __init__(self, hidden_dim: int, hypernet: SlotHypernet):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim, bias=False))
        # referenced, not registered: the encoder and the head share one
        # hypernetwork, so a column's input and output weights stay tied to the
        # same descriptor and cannot drift apart.
        object.__setattr__(self, "_hyper", hypernet)

    def forward(self, x: torch.Tensor, vec: torch.Tensor,
                slot_desc: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=-1)
        h = (1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :]
        return self._hyper.decode(h, slot_desc, live)


# --------------------------------------------------------------------------- #
# B -- FiLM from the global descriptor
# --------------------------------------------------------------------------- #


class GlobalFiLM(nn.Module):
    """Global + pooled-chain descriptor -> an additive term on the timestep vector.

    The arm's joints are NOT action columns (the action space is EE-space), so
    the chain is conditioning rather than semantics: mean- and max-pooled over
    the joint tokens and concatenated to the global block.  Pooling rather than
    extra context tokens keeps this free; the raw sequence stays in the
    descriptor file if the token version is wanted later.

    Zero-initialised output, so at step 0 `vec` is unchanged and any existing
    action-DiT checkpoint behaves exactly as it did before conditioning.
    """

    def __init__(self, f_global: int, f_joint: int, hidden_dim: int,
                 mlp_hidden: int = 256):
        super().__init__()
        self.f_joint = int(f_joint)
        self.net = nn.Sequential(
            nn.Linear(f_global + 2 * f_joint, mlp_hidden), nn.SiLU(),
            nn.Linear(mlp_hidden, hidden_dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, glob: torch.Tensor, joints: torch.Tensor,
                joints_mask: torch.Tensor) -> torch.Tensor:
        b = glob.shape[0]
        if joints.numel() and joints_mask.sum() > 0:
            m = joints_mask[..., None]
            n = m.sum(1).clamp(min=1.0)
            mean = (joints * m).sum(1) / n
            # -inf on masked rows would poison the max for a URDF-less line
            # (human_ego has no joints at all), so mask with the minimum instead.
            filled = joints.masked_fill(m == 0, torch.finfo(joints.dtype).min)
            mx = filled.max(1).values
            mx = torch.where(joints_mask.any(1)[:, None], mx, torch.zeros_like(mx))
        else:
            mean = joints.new_zeros(b, self.f_joint)
            mx = joints.new_zeros(b, self.f_joint)
        return self.net(torch.cat([glob, mean, mx], dim=-1))


# --------------------------------------------------------------------------- #
# the bundle an expert holds
# --------------------------------------------------------------------------- #


class EmbodimentConditioner(nn.Module):
    """Everything the action expert needs, plus the set/consume discipline.

    The descriptor is per batch, but `pre_dit` is reached through eight call
    sites in `imagewam.py`; threading a new argument through all of them is how
    a per-stack parameter has silently gone missing here before.  So the
    descriptor is STATE.  But state with a SCOPE rather than a lifetime:
    ``with cond.batch(keys, D, ...)`` covers however many `pre_dit` calls the
    forward makes -- inference denoises for `num_inference_steps` and calls it
    once per step -- and OUTSIDE the scope there is nothing to read, so a forward
    that forgot to open one raises instead of silently inheriting the previous
    batch's robot.  That is the S6 intrinsics bug (`set_intrinsics` called once
    at process start, every later segment rendered with the first segment's K)
    made impossible by construction rather than by remembering.

    `require` says whether a missing descriptor raises; it is on whenever
    conditioning is enabled.
    """

    def __init__(self, table: EmbodimentDescriptorTable, hidden_dim: int,
                 mlp_hidden: int = 256, require: bool = True):
        super().__init__()
        self.table = table
        self.require = bool(require)
        self.slot = SlotHypernet(table.f_slot, hidden_dim, mlp_hidden)
        self.film = GlobalFiLM(table.f_global, table.f_joint, hidden_dim, mlp_hidden)
        self._pending: Optional[Dict[str, torch.Tensor]] = None

    @contextlib.contextmanager
    def batch(self, keys, action_dim: int, batch_size: int = 0,
              device=None, dtype=torch.float32):
        """Make one batch's descriptors readable for the duration of a forward.

        `keys` may be one label per row, or a single string broadcast over
        `batch_size` rows (what single-embodiment inference passes).  A length
        that is neither 1 nor `batch_size` is an error rather than something to
        pad or truncate: it means the labels and the tensor came from different
        batches.
        """
        if isinstance(keys, str):
            keys = [keys]
        keys = list(keys)
        if batch_size:
            if len(keys) == 1:
                keys = keys * batch_size
            elif len(keys) != batch_size:
                raise ValueError(
                    f"{len(keys)} embodiment labels for a batch of {batch_size}"
                )
        if self._pending is not None:
            raise RuntimeError(
                "an embodiment batch scope is already open; nesting would leave "
                "the inner batch's robot in place for the outer forward"
            )
        d = self.table.batch(keys, action_dim, device=device, dtype=dtype)
        self._pending = self.table.dropout_(d, self.training)
        try:
            yield self._pending
        finally:
            self._pending = None

    def take(self, batch_size: int, action_dim: int) -> Optional[Dict[str, torch.Tensor]]:
        """Read the open scope's descriptors.  Does NOT consume: one forward may
        call `pre_dit` many times (every denoising step does)."""
        d = self._pending
        if d is None:
            if self.require:
                raise RuntimeError(
                    "embodiment conditioning is enabled but this forward opened "
                    "no descriptor scope: wrap it in `with expert.embodiment."
                    "batch(sample['embodiment'], action_dim, ...)`. Refusing to "
                    "run without one -- reusing whatever was set last would "
                    "silently attribute this batch to the previous batch's robot."
                )
            return None
        if d["slot"].shape[0] != batch_size or d["slot"].shape[1] != action_dim:
            raise RuntimeError(
                f"descriptor shape {tuple(d['slot'].shape[:2])} does not match this "
                f"forward's (batch {batch_size}, action_dim {action_dim})"
            )
        return d

    @staticmethod
    def check_live(desc: Dict[str, torch.Tensor],
                   action_dim_is_pad: Optional[torch.Tensor]) -> None:
        """The descriptor's live columns must be the dataset's non-pad columns.

        Two independent statements of the same fact -- the descriptor built from
        the URDF, `action_dim_is_pad` built by the loader -- so requiring them to
        agree catches a line whose exported width has drifted from the one the
        descriptor describes.  Comparing frame i to frame i always passes; this
        does not.
        """
        if action_dim_is_pad is None:
            return
        want = 1.0 - action_dim_is_pad.to(desc["live"].dtype)
        if want.shape != desc["live"].shape or not torch.equal(want, desc["live"]):
            bad = (want != desc["live"]).any(-1).nonzero().flatten().tolist()
            raise RuntimeError(
                f"descriptor live columns disagree with action_dim_is_pad for batch "
                f"rows {bad[:8]}: the embodiment's descriptor and its exported "
                f"action width describe different robots"
            )
