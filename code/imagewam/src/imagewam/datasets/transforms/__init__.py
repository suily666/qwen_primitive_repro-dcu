"""Stack-agnostic appearance / domain-randomisation augmentation.

The package exists so callers do not have to reach into
`imagewam.datasets.lerobot.transforms` (a lerobot-scoped path) for something that
is used by the primitive trainer and the RoboTwin dataset alike.  `appearance`
imports `torch` and `torchvision` only -- see its module docstring for the input
contract, the per-view/per-frame parameter-sharing rule and the presets.
"""

from .appearance import (
    APPLY_ORDER,
    PRESETS,
    AppearanceAugmentation,
    adain,
    available_presets,
    blur,
    build,
    color_jitter,
    color_temperature,
    exposure,
    fft_amplitude_scale,
    fft_band_index,
    gamma,
    gaussian_kernel_1d,
    gaussian_noise,
    preset_kwargs,
)

__all__ = [
    "APPLY_ORDER",
    "PRESETS",
    "AppearanceAugmentation",
    "adain",
    "available_presets",
    "blur",
    "build",
    "color_jitter",
    "color_temperature",
    "exposure",
    "fft_amplitude_scale",
    "fft_band_index",
    "gamma",
    "gaussian_kernel_1d",
    "gaussian_noise",
    "preset_kwargs",
]
