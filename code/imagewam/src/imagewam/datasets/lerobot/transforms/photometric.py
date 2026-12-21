"""Photometric augmentation for a whole OBSERVATION, not for one clip.

An observation here is several camera views plus a short stack of recent head
frames, and the augmentation has to respect two things the existing
`VideoAugmentation` does not:

**One draw per observation, shared across the temporal stack.**  The recent
frames exist for exactly one reason -- to make MOTION observable.  Jittering
brightness independently per frame injects apparent change that is not motion,
and the model cannot tell the two apart, so the augmentation would be corrupting
the signal it is meant to regularise.  `VideoAugmentation.forward` re-samples per
CAMERA, which is right when each camera is its own stream and wrong here, and
the recent frames do not pass through it at all -- they come from `RecentBuffer`
on a separate path.  Augmenting the current views while leaving the recent
frames untouched is the worst of the options: a guaranteed photometric step
between them on every sample.

**Sensor noise is not like lighting.**  Brightness, contrast, gamma and white
balance are properties of the scene and the camera's exposure; they drift slowly
and are shared by frames milliseconds apart.  Shot noise is temporally
uncorrelated -- it genuinely differs frame to frame.  So they are drawn
differently: the photometric parameters once per observation, the noise per
frame.

**Nothing geometric.**  The `anchor` is a pixel coordinate in the head frame and
the camera projection is calibrated against the raw 480x640 image; a crop,
rescale or rotation silently invalidates both.  A horizontal flip would also
exchange the two arms' semantics.  Only intensity is touched here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class PhotometricSpec:
    """Ranges for one observation-level draw. All are +/- fractions."""

    brightness: float = 0.25
    contrast: float = 0.25
    saturation: float = 0.20
    hue: float = 0.03
    gamma: tuple = (0.8, 1.25)
    # Per-CAMERA extra, on top of the shared draw and constant over time: a real
    # rig runs independent auto-exposure per sensor, so the views are not
    # photometrically identical -- but each camera is self-consistent across a
    # few hundred milliseconds, which is what matters for motion.
    per_camera: float = 0.06
    # Per-FRAME, because shot noise is temporally uncorrelated.
    noise_std: float = 0.01
    p: float = 0.8

    @staticmethod
    def off() -> "PhotometricSpec":
        return PhotometricSpec(0.0, 0.0, 0.0, 0.0, (1.0, 1.0), 0.0, 0.0, 0.0)


class PhotometricJitter:
    """One sampled photometric state, applicable to any view of one observation.

    Usage is deliberately two-step -- draw once, then apply to each tensor --
    so that sharing is structural rather than a convention a caller can forget.
    """

    def __init__(self, spec: PhotometricSpec, rng: np.random.Generator):
        self.spec = spec
        self.rng = rng
        self.active = float(rng.random()) < spec.p
        u = rng.uniform
        self.brightness = 1.0 + u(-spec.brightness, spec.brightness)
        self.contrast = 1.0 + u(-spec.contrast, spec.contrast)
        self.saturation = 1.0 + u(-spec.saturation, spec.saturation)
        self.hue = u(-spec.hue, spec.hue)
        self.gamma = u(*spec.gamma) if spec.gamma else 1.0

    def camera_offset(self, cam: int) -> float:
        """Deterministic per-camera brightness offset for THIS observation."""
        if self.spec.per_camera <= 0:
            return 1.0
        # Derived from the draw rather than re-sampled, so the same jitter object
        # gives the same camera the same offset however many times it is asked.
        g = np.random.default_rng(int(abs(self.brightness) * 1e6) + 977 * cam)
        return 1.0 + float(g.uniform(-self.spec.per_camera, self.spec.per_camera))

    def __call__(self, x: torch.Tensor, *, cam: int = 0, source_range: str = "unit",
                 noise: bool = True) -> torch.Tensor:
        """Apply to [..., 3, H, W]. `source_range` is 'unit' [0,1] or 'pm1'.

        Returns a tensor in the SAME range it was given: the two halves of an
        observation reach here in different ranges (the decoded views are
        normalised to [-1, 1], the recent buffer's frames are [0, 1]) and
        converting one to the other's convention here would be an invisible
        scaling bug in whichever path was not being looked at.
        """
        if not self.active:
            return x
        import torchvision.transforms.v2.functional as TF

        pm1 = source_range == "pm1"
        y = (x * 0.5 + 0.5) if pm1 else x
        y = y.clamp(0.0, 1.0)

        b = self.brightness * self.camera_offset(cam)
        if abs(b - 1.0) > 1e-3:
            y = TF.adjust_brightness(y, max(0.0, b))
        if abs(self.contrast - 1.0) > 1e-3:
            y = TF.adjust_contrast(y, max(0.0, self.contrast))
        if abs(self.saturation - 1.0) > 1e-3:
            y = TF.adjust_saturation(y, max(0.0, self.saturation))
        if abs(self.hue) > 1e-4:
            y = TF.adjust_hue(y, float(np.clip(self.hue, -0.5, 0.5)))
        if abs(self.gamma - 1.0) > 1e-3:
            y = TF.adjust_gamma(y.clamp(0.0, 1.0), gamma=max(1e-3, self.gamma))

        if noise and self.spec.noise_std > 0:
            # Independent per frame AND per pixel: unlike the exposure terms
            # above, this one is meant to differ between frames.
            y = y + torch.randn_like(y) * self.spec.noise_std

        y = y.clamp(0.0, 1.0)
        return (y - 0.5) / 0.5 if pm1 else y
