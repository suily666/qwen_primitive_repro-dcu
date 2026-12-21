"""Random resized crop that reports its own affine, so labels move with it.

`VideoAugmentation` already has `random_resized_crop`, and every RoboDojo run
has left it `null`.  That is not conservatism: nothing in `transforms/`
transforms a grounding box, so turning it on silently invalidates every
`obj[...]`/`dst[...]` label in the corpus.  This module is the missing half.

Why it matters (measured on job 802, step 011755):

    grounding      train exact 98.1%   val exact 3.8%
    grounding IoU  train median 1.000  val median 0.142

The model reproduces a 4-decimal box on training episodes and puts it in the
wrong place on held-out ones.  The `latent_blind` arm of
`probe_latent_ablation.py` says why: blinding the reason latents to the image
costs grounding only +0.24 nats, while blinding the CoT to its own prefix costs
+8.09.  The box is not being read off the pixels, it is being looked up from
the object name two lines earlier -- and on a fixed training set that lookup is
exact, because for a given (episode, object) the box IS a constant.

No loss defined over that set can prevent this; the distribution has to change.
A crop that lands the same object at a different normalised coordinate every
epoch is what breaks the lookup.

**The crop always contains the referent.**  A uniform crop would push the
positive box out of frame on a large fraction of samples, and a perception
sample with no positive teaches nothing.  `sample_containing` instead draws
uniformly from the crops that keep the box (plus a margin) inside, which still
sweeps the box across nearly the whole frame -- exactly the variation wanted --
while guaranteeing a label.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

import torch
import torchvision.transforms.functional as F


class GroundingCrop:
    """One sampled crop, in NORMALISED coordinates, plus the label mapping.

    Immutable once constructed: the same instance maps the frames, the object
    box, the destination point and every negative, which is the only way those
    can be guaranteed to agree.  Construct it with `sample_containing`.
    """

    __slots__ = ("x0", "y0", "size")

    def __init__(self, x0: float, y0: float, size: float) -> None:
        # A square in NORMALISED units, i.e. the same FRACTION of width and of
        # height. Keeping it a fraction rather than a pixel square means the
        # crop has the frame's aspect ratio and the resize back is isotropic;
        # a non-isotropic crop would stretch the scene and leave the box
        # aspect ratios disagreeing with the pixels.
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.size = float(size)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"GroundingCrop(x0={self.x0:.4f}, y0={self.y0:.4f}, size={self.size:.4f})"

    @property
    def is_identity(self) -> bool:
        return self.size >= 1.0 and self.x0 == 0.0 and self.y0 == 0.0

    # -- construction ---------------------------------------------------
    @classmethod
    def identity(cls) -> "GroundingCrop":
        return cls(0.0, 0.0, 1.0)

    @classmethod
    def sample_containing(
        cls,
        box: Optional[Sequence[float]],
        rng: random.Random,
        scale: Sequence[float] = (0.5, 0.95),
        margin: float = 0.01,
    ) -> "GroundingCrop":
        """A crop of a random size that fully contains `box`.

        `box` is normalised xyxy; None draws an unconstrained crop, which is
        what a segment with no object referent (a `wait`, or a `dst`-only one)
        should get.

        The size is drawn first and grown only if the box does not fit, rather
        than drawn from the feasible sizes directly: the second form biases
        toward large crops whenever the object is large, and it is the SMALL
        crops that carry the variation this exists to create.
        """
        lo, hi = float(scale[0]), float(scale[1])
        lo, hi = max(1e-3, min(lo, hi)), min(1.0, max(lo, hi))
        size = rng.uniform(lo, hi)
        if box is None:
            return cls(rng.uniform(0.0, 1.0 - size), rng.uniform(0.0, 1.0 - size), size)

        x1, y1, x2, y2 = (min(box[0], box[2]), min(box[1], box[3]),
                          max(box[0], box[2]), max(box[1], box[3]))
        need = max(x2 - x1, y2 - y1) + 2.0 * margin
        size = min(1.0, max(size, need))

        def origin(a: float, b: float) -> float:
            # Start at or before `a - margin`, end at or after `b + margin`.
            lo_o = max(0.0, b + margin - size)
            hi_o = min(1.0 - size, a - margin)
            if hi_o < lo_o:
                # The box does not fit even at size 1.0 (it touches an edge);
                # centre on it and let `map_box` decide whether enough of it
                # survived.
                return max(0.0, min(1.0 - size, (a + b) / 2.0 - size / 2.0))
            return rng.uniform(lo_o, hi_o)

        return cls(origin(x1, x2), origin(y1, y2), size)

    # -- pixels ---------------------------------------------------------
    def apply(self, frames: torch.Tensor) -> torch.Tensor:
        """Crop and resize back, for any tensor shaped [..., C, H, W]."""
        if self.is_identity:
            return frames
        h, w = int(frames.shape[-2]), int(frames.shape[-1])
        ch = max(1, int(round(self.size * h)))
        cw = max(1, int(round(self.size * w)))
        top = min(int(round(self.y0 * h)), h - ch)
        left = min(int(round(self.x0 * w)), w - cw)
        lead = frames.shape[:-3]
        flat = frames.reshape(-1, frames.shape[-3], h, w)
        out = F.resized_crop(flat, top, left, ch, cw, [h, w], antialias=True)
        return out.reshape(*lead, frames.shape[-3], h, w)

    # -- labels ---------------------------------------------------------
    def map_point(self, pt: Sequence[float]) -> Optional[list]:
        u = (float(pt[0]) - self.x0) / self.size
        v = (float(pt[1]) - self.y0) / self.size
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        return [u, v]

    def map_box(self, box: Sequence[float], min_visible: float = 0.4) -> Optional[list]:
        """Normalised xyxy inside the crop, or None if mostly cut away.

        A box clipped to a sliver is worse than no box: it is a confident label
        for a shape the object does not have.  `min_visible` is the fraction of
        the original area that has to survive.
        """
        x1, y1, x2, y2 = (min(box[0], box[2]), min(box[1], box[3]),
                          max(box[0], box[2]), max(box[1], box[3]))
        area = (x2 - x1) * (y2 - y1)
        if area <= 0:
            return None
        cx2, cy2 = self.x0 + self.size, self.y0 + self.size
        ix1, iy1 = max(x1, self.x0), max(y1, self.y0)
        ix2, iy2 = min(x2, cx2), min(y2, cy2)
        if ix2 <= ix1 or iy2 <= iy1:
            return None
        if ((ix2 - ix1) * (iy2 - iy1)) / area < min_visible:
            return None
        out = [(ix1 - self.x0) / self.size, (iy1 - self.y0) / self.size,
               (ix2 - self.x0) / self.size, (iy2 - self.y0) / self.size]
        return [min(1.0, max(0.0, v)) for v in out]
