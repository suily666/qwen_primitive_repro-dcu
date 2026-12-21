"""Appearance / domain-randomisation augmentation, stack-agnostic and torch-only.

This is a small self-contained library, NOT a stack component.  It imports
`torch` and `torchvision.transforms.functional` and nothing else -- no hydra, no
lerobot, no backbone, no `imagewam.datasets.lerobot.*` -- so the same object can
be instantiated from a Hydra data config (`_target_`), from the primitive trainer
(`scripts/action_space/12_train_primitive_ddp.py`) and from the lerobot RoboTwin
dataset without dragging the training stack behind it.

INPUT CONTRACT
--------------
A float tensor in [0, 1] with layout `[..., C, H, W]`:

    [C, H, W]          one frame, one camera
    [T, C, H, W]       one camera, T frames
    [V, T, C, H, W]    V camera views, T frames each

Both the range and the dtype are validated on every call; the error message
mirrors `VideoAugmentation._validate_input_range`, because the two transforms sit
next to each other in the data pipeline and a caller hitting either one should
learn the same thing from the same wording.  Output is clamped back to [0, 1] and
has exactly the input shape.

PARAMETER SHARING  (the one rule that must not be broken)
---------------------------------------------------------
    ndim == 5  ->  one INDEPENDENT parameter set per camera view V,
                   SHARED across the T (frame) axis.
    ndim == 4  ->  one parameter set, shared across all frames.
    ndim == 3  ->  one parameter set (T == 1).

Never per frame.  The frames of a clip are a temporal sequence the model is asked
to predict through; if frame 0 and the last frame were brightened differently the
generator would be trained to reproduce a photometric step that carries no
information (`scripts/data/test_video_augmentation_frame_consistency.py` is the
repo's standing guard against exactly that for the older transform).  Camera
views are different sensors looking at the same scene: a shared draw across
cameras would be wrong in the other direction, because it makes the views
photometrically identical and hides real cross-view differences.

The sharing is structural, not conventional: `_sample_params` draws the whole
parameter set for ONE view (including any random FIELD, which it shapes with a
leading dimension of 1 so it broadcasts over T), and `_apply_params` consumes a
drawn set as a pure function.  Applying one drawn set twice is bit-identical, and
that is directly testable -- see `scripts/data/test_appearance_augmentation.py`.

The whole block sits behind a single gate `p`, drawn ONCE per call; when the draw
is >= p the INPUT OBJECT IS RETURNED UNCHANGED (not a clone), matching
`VideoAugmentation.forward`.

OPERATION ORDER (documented because nothing else fixes it)
----------------------------------------------------------
    pointwise colour (brightness/contrast/saturation/hue -> gamma -> exposure
    -> colour temperature) -> gaussian noise -> blur -> adain -> fft
see `APPLY_ORDER`.  **The paper does not specify an order**; this one exists so
that results are comparable between runs, and it is chosen for the usual reason:
pointwise ops first (they commute with nothing else only when applied to the raw
signal), then independent degradations, then the two global-statistics /
global-spectrum ops last, since they would otherwise be overwritten by anything
applied afterwards.  One consequence of that order is worth knowing before
reading a loss curve: AdaIN runs AFTER the noise, so it rescales the noise it was
handed by `target_std / sigma_frame` as a side effect of matching the frame's
statistics.  A low-contrast frame therefore comes out with visibly amplified
noise -- that follows from the prescribed order, not from a bug.  Within the
colour group the sub-op order is *randomised per draw*
(`color_jitter(order=...)`), which is what the pre-existing
`VideoAugmentation._apply_color_jitter` does and is preserved here for continuity
with the runs that already used it.

PRESETS
-------
`from_preset("c2r")` / `build("c2r")` return a configured module, so a caller
never has to copy the numbers.  `"c2r"` is the RoboTwin clean-to-random
appearance protocol; every value in it is quoted in `_C2R_PRESET` below.
"""

import torch
import torchvision.transforms.functional as F


# --------------------------------------------------------------------------- #
# 应用顺序 / application order.  The paper does not specify one; see the module
# docstring for why this order and not another.
# --------------------------------------------------------------------------- #
APPLY_ORDER: tuple = (
    "color_jitter",
    "gamma",
    "exposure",
    "color_temperature",
    "gaussian_noise",
    "blur",
    "adain",
    "fft",
)


def _ceil(value: float) -> int:
    """`math.ceil` without importing `math` (this module is torch-only)."""
    as_float = float(value)
    as_int = int(as_float)
    return as_int if as_float == as_int else as_int + 1


def _channel_target(value, channels: int, name: str) -> torch.Tensor:
    """Normalise a per-channel target to shape [1, C, 1, 1] (broadcast over T,H,W).

    Accepts a python scalar, a [C] tensor or an already-shaped [1, C, 1, 1]
    tensor, so a caller can pass `0.5` for "every channel to 0.5" without
    knowing the internal layout.
    """
    tensor = torch.as_tensor(value)
    if tensor.ndim == 0:
        return tensor.reshape(1, 1, 1, 1)
    if tensor.ndim == 1:
        if tensor.numel() != channels:
            raise ValueError(
                f"`{name}` has {tensor.numel()} entries but the input has "
                f"{channels} channels; pass a scalar, [C] or [1, C, 1, 1]."
            )
        return tensor.reshape(1, -1, 1, 1)
    return tensor


# --------------------------------------------------------------------------- #
# 单个算子 / the individual ops.  Each one is a pure function of (image, drawn
# params) -- it draws no randomness of its own unless a random FIELD is left as
# None, and it never mutates its input.  They are exposed individually so they
# can be tested and reused one at a time.
# --------------------------------------------------------------------------- #
def color_jitter(
    x: torch.Tensor,
    brightness: float | None = None,
    contrast: float | None = None,
    saturation: float | None = None,
    hue: float | None = None,
    order=None,
    shared_contrast_mean: bool = False,
    ctx: dict | None = None,
) -> torch.Tensor:
    """torchvision brightness/contrast/saturation/hue, applied in a drawn order.

    A factor left as None is SKIPPED -- not applied at a neutral value.  That
    distinction matters: `F.adjust_hue(x, 0.0)` round-trips through HSV and comes
    back ~1e-7 off, so a disabled sub-op would still perturb pixels and consume
    time.  The caller (or `_sample_params`) is responsible for drawing the
    factors; `order` is a permutation of the enabled names (None = the fixed
    order brightness, contrast, saturation, hue).

    Semantics are torchvision's, unchanged: saturation/hue need C == 3,
    brightness multiplies, contrast blends towards the frame mean (the mean is
    taken over C,H,W *per frame*, so a frame stack does get one mean per frame --
    that is torchvision's tensor path, not a choice made here), and `hue` is a
    cyclic shift in units of full turns, so 0.1 == 36 degrees.

    `shared_contrast_mean=True` replaces torchvision's per-frame contrast mean
    with ONE mean taken from frame 0 (or from `ctx["contrast_mean"]` when a
    caller hands one over, e.g. a follower reusing its view's).  torchvision's
    per-frame mean makes the contrast op a different affine map on every frame
    whose content differs, which breaks "one parameter set, shared across T" for
    a real (moving) clip even though the drawn factor is shared.

    COST, measured on a [3 views, 2 frames, 3, 384, 512] RoboTwin stack with 4 CPU
    threads: 62 ms for all four sub-ops, of which 53 ms is `hue` alone -- the
    RGB->HSV->RGB round trip has no fused kernel in torchvision and dominates the
    whole augmentation (brightness/contrast/saturation are 3.6/3.7/4.5 ms).  It
    is not a defect of this module and the pre-existing `VideoAugmentation` pays
    the same, but it is the first knob to look at if dataloader throughput
    becomes the bottleneck on a run that has hue enabled.
    """
    factors = {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "hue": hue,
    }
    names = ("brightness", "contrast", "saturation", "hue") if order is None else tuple(order)
    out = x
    for name in names:
        factor = factors.get(name)
        if factor is None:
            continue
        if name == "brightness":
            out = F.adjust_brightness(out, float(factor))
        elif name == "contrast":
            if shared_contrast_mean:
                mean = None if ctx is None else ctx.get("contrast_mean")
                if mean is None:
                    # torchvision's own definition of the mean (grayscale over
                    # C,H,W), taken on frame 0 only.
                    mean = F.rgb_to_grayscale(out[:1]).mean(dim=(-3, -2, -1), keepdim=True)
                    if ctx is not None:
                        ctx["contrast_mean"] = mean
                f = float(factor)
                out = (f * out + (1.0 - f) * mean.to(out.dtype)).clamp(0.0, 1.0)
            else:
                out = F.adjust_contrast(out, float(factor))
        elif name == "saturation":
            out = F.adjust_saturation(out, float(factor))
        elif name == "hue":
            out = F.adjust_hue(out, float(factor))
        else:
            raise ValueError(f"unknown color_jitter sub-op {name!r}")
    return out


def gamma(x: torch.Tensor, gamma_value: float) -> torch.Tensor:
    """`F.adjust_gamma` on a [0, 1] tensor: out = x ** gamma_value.

    Clamped first because `adjust_gamma` raises on negatives and a fractional
    exponent of a negative base is NaN -- the input contract already says [0, 1],
    this only keeps a -1e-7 rounding from reaching the exponentiation.
    """
    return F.adjust_gamma(x.clamp(0.0, 1.0), gamma=float(gamma_value))


def exposure(x: torch.Tensor, ev: float) -> torch.Tensor:
    """Photographic exposure in STOPS: out = x * 2**ev (ev > 0 brightens)."""
    return x * (2.0 ** float(ev))


def color_temperature(x: torch.Tensor, r_gain: float, b_gain: float) -> torch.Tensor:
    """Independent gain on the red and blue channels; green is the reference.

    Green is left alone on purpose: a white-balance change is a *relative* change
    between channels, and holding green fixed is what makes the two draws mean
    "warmer/cooler" rather than "brighter/darker" (a uniform gain would just be
    `exposure`).
    """
    if x.shape[-3] != 3:
        raise ValueError(
            f"`color_temperature` needs an RGB input (3 channels), got {x.shape[-3]}"
        )
    out = x.clone()
    out[..., 0, :, :] *= float(r_gain)
    out[..., 2, :, :] *= float(b_gain)
    return out


def gaussian_noise(x: torch.Tensor, std: float, noise: torch.Tensor | None = None) -> torch.Tensor:
    """Additive white noise: out = x + std * noise.

    `noise` is expected to be UNIT variance and is scaled here, so the drawn
    tensor and the drawn scale stay separately inspectable.  It is passed in
    (drawn by `_sample_params`) precisely so that one realization can be shared
    across a frame stack: a [1, C, H, W] noise tensor broadcasts over T and every
    frame receives the SAME pattern, which is what keeps a still scene still.
    Sensor noise is genuinely temporally uncorrelated, so `per_frame=True`
    (shaped [T, C, H, W]) is available -- but it is not the default here.
    """
    if noise is None:
        noise = torch.randn((1,) + tuple(x.shape[-3:]), device=x.device, dtype=x.dtype)
    return x + noise * float(std)


def gaussian_kernel_1d(
    sigma: float,
    radius: int | None = None,
    *,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Normalised 1-D Gaussian kernel of length 2*radius+1.

    `radius = max(1, ceil(3*sigma))` by default -- 3 sigma is where the tail is
    below 1% of the peak for a Gaussian, i.e. below the 8-bit quantisation the
    images are decoded from.  radius >= 1 keeps a (1,3,3) kernel even for tiny
    sigma so the op is never a silent no-op.
    """
    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError(f"`sigma` must be > 0, got {sigma}")
    if radius is None:
        radius = max(1, _ceil(3.0 * sigma))
    radius = int(radius)
    offsets = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    return kernel / kernel.sum()


def blur(x: torch.Tensor, sigma: float, radius: int | None = None) -> torch.Tensor:
    """Separable Gaussian blur, exact and cheap, on any [..., C, H, W] tensor.

    Written with `conv2d(groups=C)` rather than `F.gaussian_blur` so the kernel is
    literally the 1-D Gaussian above: `F.gaussian_blur` snaps sigma to an integer
    kernel size, which for a drawn sigma in [0.5, 2.0] would quantise the op into
    two or three distinct strengths and make the draw meaningless.  Two 1-D
    passes cost `O(2*k)` per pixel instead of `O(k^2)`, and a separable Gaussian
    is exact (not an approximation), so this is both cheaper and more faithful
    than a 2-D kernel.

    Padding is `replicate`, not `reflect`: reflect requires padding < the input
    size, and the radius reaches 6 for sigma = 2.0, so a small crop (or the 8x8
    tensors used in tests) would raise.  Replicate has no such constraint and,
    for a Gaussian, is the softer artifact of the two anyway.
    """
    sigma = float(sigma)
    if sigma <= 0:
        return x
    if radius is None:
        radius = max(1, _ceil(3.0 * sigma))
    radius = int(radius)

    channels = x.shape[-3]
    flat = x.reshape(-1, channels, x.shape[-2], x.shape[-1])
    kernel = gaussian_kernel_1d(sigma, radius, device=x.device, dtype=x.dtype)
    horizontal = kernel.reshape(1, 1, 1, -1).expand(channels, 1, 1, -1).contiguous()
    vertical = kernel.reshape(1, 1, -1, 1).expand(channels, 1, -1, 1).contiguous()

    out = torch.nn.functional.pad(flat, (radius, radius, 0, 0), mode="replicate")
    out = torch.nn.functional.conv2d(out, horizontal, groups=channels)
    out = torch.nn.functional.pad(out, (0, 0, radius, radius), mode="replicate")
    out = torch.nn.functional.conv2d(out, vertical, groups=channels)
    return out.reshape(x.shape)


def adain(
    x: torch.Tensor,
    target_mean,
    target_std,
    alpha: float = 1.0,
    eps: float = 1e-6,
    stats: str = "per_frame",
    ctx: dict | None = None,
) -> torch.Tensor:
    r"""Adaptive instance normalisation towards drawn per-channel targets.

    `out = (1 - alpha) * x + alpha * ((x - mu) / sigma * target_std + target_mean)`

    mu/sigma are the image's own per-channel statistics and are computed PER
    FRAME (over H, W, keeping the batch and channel axes), which is the standard
    AdaIN reading: "what this image looks like" is a property of the image.  The
    *targets*, in contrast, are the drawn, view-level parameters -- that is what
    keeps the op inside the "one draw per view, shared across T" rule, since
    frames that were identical stay identical (same mu, same sigma, same target).

    The paper only says the op "moves the mean and standard deviation of each
    colour channel toward random targets" and does NOT give the target
    distribution, so `target_mean` / `target_std` ranges are an explicit,
    configurable choice (defaults below, in `_sample_params`); alpha = 1.0 is the
    full replacement the wording implies, and anything below 1 is a blend.

    sigma is the population standard deviation (`unbiased=False`): a frame is not
    a sample of anything, and the unbiased estimator is undefined for a 1x1
    image.  `eps` floors it so a constant channel (sigma = 0) yields target_mean
    instead of a division by zero.

    `stats="first_frame"` takes mu/sigma from frame 0 only (or from
    `ctx["adain_src"]` when a caller hands its view's statistics to a follower)
    and applies that ONE affine map to every frame.  The default per-frame
    reading normalises each frame by its own statistics, so two frames whose
    content differs (the arm moved) get different colour maps -- a photometric
    step between the current and the future/recent frames that the drawn,
    "shared" targets do not prevent.
    """
    if stats not in ("per_frame", "first_frame"):
        raise ValueError(f"adain `stats` must be 'per_frame' or 'first_frame', got {stats!r}")
    channels = x.shape[-3]
    src = None if ctx is None else ctx.get("adain_src")
    if stats == "first_frame" and src is not None:
        mean, std = src
    elif stats == "first_frame":
        ref = x.reshape(-1, *x.shape[-3:])[:1]
        mean = ref.mean(dim=(-2, -1), keepdim=True)
        std = ref.std(dim=(-2, -1), keepdim=True, unbiased=False)
        if ctx is not None:
            ctx["adain_src"] = (mean, std)
    else:
        mean = x.mean(dim=(-2, -1), keepdim=True)
        std = x.std(dim=(-2, -1), keepdim=True, unbiased=False)
    target_mean = _channel_target(target_mean, channels, "target_mean")
    target_std = _channel_target(target_std, channels, "target_std")
    normalised = (x - mean) / std.clamp_min(float(eps))
    styled = normalised * target_std.to(x.dtype) + target_mean.to(x.dtype)
    if float(alpha) == 1.0:
        return styled
    return (1.0 - float(alpha)) * x + float(alpha) * styled


def fft_amplitude_scale(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    r"""Scale the amplitude spectrum, leaving the phase untouched.

    Implemented literally as F' = F * u with F = fft2(x) and u ~ U(lo, hi) drawn
    per (view, channel, frequency bin), i.e. per bin, not per band; `bands` mode
    (see `_sample_params`) groups the bins by radius instead.

    WHY u MUST BE A POSITIVE REAL TENSOR
    ------------------------------------
    Any complex F factors as F = |F| * exp(i * arg F), and the product of two
    complex numbers multiplies their moduli while ADDING their arguments.  A
    positive real u has argument 0, so

        F' = F * u = (u |F|) * exp(i * arg F)

    -- the argument of every bin is untouched, exactly, and only the magnitudes
    move.  Both ways of getting this wrong are easy to write by accident: a
    NEGATIVE factor has argument pi, so it flips the phase of the whole bin, and
    a complex one adds to it.  That is why `_sample_params` rejects a negative
    `amp_range` instead of silently rectifying it.  The DC bin is scaled along
    with everything else (u is drawn per bin, and DC is a bin); this is the
    literal reading of "scale the amplitude spectrum", and it is also why the
    mean of the image can move, exactly as it does for the colour ops.

    WHY `.real` IS REQUIRED, AND WHAT IT COSTS
    ------------------------------------------
    `ifft2` always returns a complex tensor (complex64 for a float32 input) while
    the image is real, so the complex result has to be brought back to real:
    letting it escape would silently change the dtype of every downstream tensor,
    and `.abs()` -- the plausible-looking alternative -- rectifies the result
    instead of returning it.  F came from a real image, so it is Hermitian
    (F(w) = conj F(-w)).  For a positive real u the Hermitian part of F*u is

        (F(w) u(w) + conj(F(-w) u(-w))) / 2 = F(w) * (u(w) + u(-w)) / 2,

    and `ifft2(G).real == ifft2(Hermitian part of G)` for any G.  So `.real`
    ALWAYS returns an exactly phase-preserving amplitude scaling -- by u itself
    when u is symmetric (u(w) == u(-w)), and by the symmetrised factor
    (u(w) + u(-w)) / 2 when it is not.  Nothing "image-scale" is lost; what
    changes with an asymmetric u is only the DISTRIBUTION of the effective
    factor (the mean of two uniforms is triangular, with half the variance).
      * `per_bin_sym` (what the `c2r` preset uses): u drawn U(lo, hi) on one
        member of each conjugate pair and mirrored onto the other, so every
        bin's effective factor is genuinely U(lo, hi) -- the literal reading of
        "scales the amplitude spectrum by random factors between 0.5 and 1.5
        while keeping its phase".
      * `per_bin`: u drawn independently per bin; exact phase, triangular
        effective factor (see above).  Kept for comparison.
      * `bands`: one factor per radial band -- a smooth zero-phase filter, i.e.
        a radial equaliser, much weaker as randomisation and close to what the
        blur op already does.  Kept as an ablation.
    """
    spectrum = torch.fft.fft2(x, dim=(-2, -1))
    return torch.fft.ifft2(spectrum * u, dim=(-2, -1)).real


def _conj_index(height: int, width: int, device=None):
    """Row/col index of the conjugate partner -w of every bin w."""
    rows = (-torch.arange(int(height), device=device)) % int(height)
    cols = (-torch.arange(int(width), device=device)) % int(width)
    return rows, cols


def fft_symmetrize(u: torch.Tensor) -> torch.Tensor:
    """Make a [..., H, W] factor map conjugate-symmetric WITHOUT averaging.

    Of each conjugate pair (w, -w) the member with the smaller linear index keeps
    its value and the other copies it, so the marginal of every bin is unchanged
    (a U(lo, hi) draw stays U(lo, hi)); self-conjugate bins (DC, Nyquist) keep
    their own value.
    """
    height, width = int(u.shape[-2]), int(u.shape[-1])
    rows, cols = _conj_index(height, width, device=u.device)
    mirrored = u[..., rows, :][..., :, cols]
    linear = torch.arange(height * width, device=u.device).reshape(height, width)
    partner = linear[rows][:, cols]
    keep = linear <= partner
    return torch.where(keep, u, mirrored)


def fft_map_for_size(u: torch.Tensor, height: int, width: int) -> torch.Tensor | None:
    """Re-bind a factor map to a SMALLER resized copy of the same image.

    A resize keeps the bin spacing in physical units (1/H_new cycles per new
    pixel == 1/H_old cycles per old pixel), so the smaller image's spectrum is
    exactly the central (low-frequency) H_new x W_new block of the larger one.
    Cropping that block of the fftshifted map gives the follower the SAME factor
    at the SAME physical frequency, which is what "the follower takes its view's
    parameters" means for a frequency-domain op.  Returns None when the target
    is larger in either dimension (no physical counterpart to copy).
    """
    big_h, big_w = int(u.shape[-2]), int(u.shape[-1])
    height, width = int(height), int(width)
    if height > big_h or width > big_w:
        return None
    shifted = torch.fft.fftshift(u, dim=(-2, -1))
    top = big_h // 2 - height // 2
    left = big_w // 2 - width // 2
    block = shifted[..., top:top + height, left:left + width]
    return fft_symmetrize(torch.fft.ifftshift(block, dim=(-2, -1)).contiguous())


def fft_band_index(height: int, width: int, bands: int, *, device=None, dtype=None) -> torch.Tensor:
    """Map each frequency bin to a radial band index in [0, bands - 1].

    Bands are equal-width in NORMALISED radius r/r_max, where r_max is the
    Nyquist corner (sqrt(0.5^2 + 0.5^2) cycles/sample).  Equal-width rather than
    equal-area is a choice: it puts half of the bands below the Nyquist radius,
    which is where most of an image's energy lives.

    The index map is conjugate-symmetric (index(w) == index(-w)), which is what
    makes `bands` mode an exact amplitude-only transform -- see
    `fft_amplitude_scale`.
    """
    if bands < 1:
        raise ValueError(f"`bands` must be >= 1, got {bands}")
    fy = torch.fft.fftfreq(int(height), device=device, dtype=dtype)
    fx = torch.fft.fftfreq(int(width), device=device, dtype=dtype)
    radius = torch.sqrt(fy.reshape(-1, 1) ** 2 + fx.reshape(1, -1) ** 2)
    radius = radius / float(radius.max().clamp_min(1e-12))
    return (radius * int(bands)).clamp(max=bands - 1).to(torch.long)


_OPS = {
    "color_jitter": color_jitter,
    "gamma": gamma,
    "exposure": exposure,
    "color_temperature": color_temperature,
    "gaussian_noise": gaussian_noise,
    "blur": blur,
    "adain": adain,
    "fft": fft_amplitude_scale,
}

#: The keys each op's sub-config may carry; anything else raises at construction.
_ALLOWED_KEYS = {
    "color_jitter": ("brightness", "contrast", "saturation", "hue", "shared_contrast_mean"),
    "gamma": ("range", "gamma_range"),
    "exposure": ("ev_range", "range"),
    "color_temperature": ("pct",),
    "gaussian_noise": ("std", "per_frame"),
    "blur": ("p_blur", "sigma_range", "range", "radius", "ref_h"),
    "adain": ("p", "alpha", "target_mean_range", "target_std_range", "eps", "stats"),
    "fft": ("p", "amp_range", "range", "mode", "bands", "share_channels"),
}


# --------------------------------------------------------------------------- #
# 参数校验 / config helpers
# --------------------------------------------------------------------------- #
def _config(value) -> dict:
    """Normalise a Hydra DictConfig / plain dict / None into a plain dict.

    Empty == the op is off.  `dict(cfg)` also de-OmegaConf's the container, so the
    stored config can be logged or compared without pulling hydra in here.
    """
    if value is None:
        return {}
    return {str(key): item for key, item in dict(value).items()}


def _range(cfg: dict, keys, default) -> tuple:
    """First present of `keys` as a (low, high) pair; a scalar means "fixed"."""
    value = None
    for key in keys:
        if cfg.get(key) is not None:
            value = cfg[key]
            break
    if value is None:
        return (float(default[0]), float(default[1]))
    if isinstance(value, (int, float)):
        return (float(value), float(value))
    if len(value) == 2:
        return (float(value[0]), float(value[1]))
    raise ValueError(f"expected a scalar or a (low, high) pair for {keys}, got {value!r}")


# --------------------------------------------------------------------------- #
# 主模块 / the augmentation module
# --------------------------------------------------------------------------- #
class AppearanceAugmentation(torch.nn.Module):
    """Appearance augmentation for [C,H,W] / [T,C,H,W] / [V,T,C,H,W] in [0, 1].

    Pure `nn.Module` with plain keyword args, so Hydra can build it directly:

        _target_: imagewam.datasets.transforms.appearance.AppearanceAugmentation
        p: 0.8
        color_jitter: {brightness: 0.4, contrast: 0.4, saturation: 0.4, hue: 0.1}
        gamma: {range: [0.7, 1.4]}
        exposure: {ev_range: [-0.5, 0.5]}
        color_temperature: {pct: 0.15}
        gaussian_noise: {std: 0.03}
        blur: {p_blur: 0.3, sigma_range: [0.5, 2.0]}
        adain: {p: 0.5, target_mean_range: [0.25, 0.75], target_std_range: [0.05, 0.35]}
        fft: {p: 0.5, amp_range: [0.5, 1.5]}

    A sub-config that is absent (or empty) turns that op off.  There is NO
    geometric op of any kind: no crop, no resize, no rotation, no flip.  Anything
    that moves a pixel would invalidate the pixel-space annotations the reason /
    grounding pipelines bake into text (see
    `scripts/data/test_video_augmentation_frame_consistency.py` for the incident
    that made that a rule), so it is not merely off by default -- it does not
    exist in this module.

    Args:
        p: probability that the whole block is applied; drawn once per call.  The
            complement returns the input object itself, byte for byte.
        color_jitter: brightness/contrast/saturation half-widths (factors are
            drawn uniform in [1 - w, 1 + w]) and the hue half-width in turns.
        gamma: {"range": [lo, hi]} passed to `F.adjust_gamma`.
        exposure: {"ev_range": [lo, hi]} in stops.
        color_temperature: {"pct": x} -> R and B scaled by independent draws
            uniform in [1 - x, 1 + x].
        gaussian_noise: {"std": s, "per_frame": bool}.  `per_frame=False` (the
            default) draws ONE realization broadcast over T.
        blur: {"p_blur": q, "sigma_range": [lo, hi], "radius": int | None}.
        adain: {"p": q, "alpha": a, "target_mean_range": [...],
            "target_std_range": [...], "eps": e}.  `p` gates the op on its own.
        fft: {"p": q, "amp_range": [lo, hi], "mode": "bands" (default) | "per_bin"
            | "per_bin_sym", "bands": n}.
        Opt-in keys added for the c2r preset (all off by default):
            color_jitter.shared_contrast_mean, adain.stats="first_frame",
            blur.ref_h (sigma_range quoted at that height, rescaled per tensor).
        Unknown sub-config keys raise.
        record_drawn_params: debug hook -- when True, `recorded_params` holds the
            parameter dict of every view drawn in the last call.  Off by default
            because the dicts can hold full-size random fields.
    """

    def __init__(
        self,
        p: float = 1.0,
        color_jitter: dict | None = None,
        gamma: dict | None = None,
        exposure: dict | None = None,
        color_temperature: dict | None = None,
        gaussian_noise: dict | None = None,
        blur: dict | None = None,
        adain: dict | None = None,
        fft: dict | None = None,
        record_drawn_params: bool = False,
    ):
        super().__init__()
        self.p = float(p)
        self.color_jitter = _config(color_jitter)
        self.gamma = _config(gamma)
        self.exposure = _config(exposure)
        self.color_temperature = _config(color_temperature)
        self.gaussian_noise = _config(gaussian_noise)
        self.blur = _config(blur)
        self.adain = _config(adain)
        self.fft = _config(fft)
        # Unknown sub-config keys are an error, not a no-op: `_config` /
        # `_range` read only the keys they know, so a typo (`blur: {sigma: 3}`)
        # used to fall back to the default silently and train a different
        # augmentation than the config says.
        for op_name, allowed in _ALLOWED_KEYS.items():
            unknown = sorted(set(getattr(self, op_name)) - set(allowed))
            if unknown:
                raise ValueError(
                    f"AppearanceAugmentation.{op_name}: unknown key(s) {unknown}; "
                    f"allowed: {sorted(allowed)}"
                )
        self.record_drawn_params = bool(record_drawn_params)
        #: Debug hook, filled in by `forward` when `record_drawn_params=True`.
        self.recorded_params: list = []

    # -- introspection ------------------------------------------------------ #
    def config(self) -> dict:
        """The effective configuration, for logging into a run record."""
        return {
            "p": self.p,
            "color_jitter": dict(self.color_jitter),
            "gamma": dict(self.gamma),
            "exposure": dict(self.exposure),
            "color_temperature": dict(self.color_temperature),
            "gaussian_noise": dict(self.gaussian_noise),
            "blur": dict(self.blur),
            "adain": dict(self.adain),
            "fft": dict(self.fft),
        }

    def __repr__(self) -> str:  # concise: no submodules to list
        active = [name for name in APPLY_ORDER if getattr(self, name)]
        return f"{type(self).__name__}(p={self.p}, ops={active})"

    # -- randomness --------------------------------------------------------- #
    @staticmethod
    def _uniform(low: float, high: float) -> float:
        """One uniform draw from the GLOBAL rng, so `torch.manual_seed` rules.

        Deliberately on the CPU: the throwaway scalar costs a device sync on GPU,
        and (more importantly) the same seed then reproduces a draw on any device
        for the scalar part of the parameter set.
        """
        return float(torch.empty(()).uniform_(float(low), float(high)).item())

    @classmethod
    def _bernoulli(cls, probability: float) -> bool:
        if probability <= 0.0:
            return False
        if probability >= 1.0:
            return True
        return float(torch.rand(()).item()) < float(probability)

    # -- parameter sampling ------------------------------------------------- #
    def _sample_params(self, x: torch.Tensor) -> dict:
        """Draw the ENTIRE parameter set for one camera view.

        Accepts [T,C,H,W] or [C,H,W] and reads only the shape / device / dtype --
        never a value -- so the returned dict can be applied to any tensor of that
        shape, and applying it twice is bit-identical.  That is what makes the
        "shared across the frame axis" rule testable without comparing pixels.

        Every drawn random FIELD is shaped with a leading dimension of 1 (or with
        the frame axis when `per_frame=True`), i.e. the frame axis is never
        sampled: one draw, T frames.
        """
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.ndim != 4:
            raise ValueError(
                "`_sample_params` / `_apply_params` work on ONE camera view "
                f"([T,C,H,W] or [C,H,W]); got {tuple(x.shape)}.  Use `forward` for "
                "a [V,T,C,H,W] view stack."
            )
        frames, channels, height, width = x.shape
        device, dtype = x.device, x.dtype
        params: dict = {}

        cfg = self.color_jitter
        if cfg:
            sub: dict = {}
            order: list = []
            brightness = float(cfg.get("brightness", 0.0) or 0.0)
            if brightness > 0:
                # [1 - x, 1 + x] with the low end floored at 0, as in
                # VideoAugmentation: a negative brightness factor is meaningless.
                sub["brightness"] = self._uniform(max(0.0, 1.0 - brightness), 1.0 + brightness)
                order.append("brightness")
            contrast = float(cfg.get("contrast", 0.0) or 0.0)
            if contrast > 0:
                sub["contrast"] = self._uniform(max(0.0, 1.0 - contrast), 1.0 + contrast)
                order.append("contrast")
            saturation = float(cfg.get("saturation", 0.0) or 0.0)
            if saturation > 0:
                sub["saturation"] = self._uniform(max(0.0, 1.0 - saturation), 1.0 + saturation)
                order.append("saturation")
            hue = float(cfg.get("hue", 0.0) or 0.0)
            if hue > 0:
                # 0.1 turns == 36 degrees.  Half-width capped at 0.5 because
                # torchvision rejects |hue_factor| > 0.5.
                half = min(hue, 0.5)
                sub["hue"] = self._uniform(-half, half)
                order.append("hue")
            if order:
                if len(order) > 1:
                    permutation = torch.randperm(len(order)).tolist()
                    order = [order[i] for i in permutation]
                sub["order"] = tuple(order)
                if bool(cfg.get("shared_contrast_mean", False)):
                    sub["shared_contrast_mean"] = True
                params["color_jitter"] = sub

        cfg = self.gamma
        if cfg:
            low, high = _range(cfg, ("range", "gamma_range"), (0.9, 1.1))
            params["gamma"] = {"gamma_value": self._uniform(low, high)}

        cfg = self.exposure
        if cfg:
            low, high = _range(cfg, ("ev_range", "range"), (-0.1, 0.1))
            params["exposure"] = {"ev": self._uniform(low, high)}

        cfg = self.color_temperature
        if cfg:
            pct = abs(float(cfg.get("pct", 0.15) or 0.0))
            if pct > 0:
                # 红蓝通道各自独立抽一次 / two INDEPENDENT draws: one shared
                # factor would only be a gain (i.e. `exposure`), not a cast.
                params["color_temperature"] = {
                    "r_gain": 1.0 + self._uniform(-pct, pct),
                    "b_gain": 1.0 + self._uniform(-pct, pct),
                }

        cfg = self.gaussian_noise
        if cfg:
            std = float(cfg.get("std", 0.0) or 0.0)
            if std > 0:
                params["gaussian_noise"] = {"std": std, "noise": self._noise_for(x, std)}

        cfg = self.blur
        if cfg:
            low, high = _range(cfg, ("sigma_range", "range"), (0.5, 2.0))
            if self._bernoulli(float(cfg.get("p_blur", 0.3))):
                sigma = self._uniform(low, high)
                ref_h = cfg.get("ref_h")
                if ref_h is not None:
                    # sigma_range is quoted at height ref_h; the kernel this
                    # tensor gets is the same blur in units of image height.
                    params["meta_blur"] = {"sigma_ref": sigma, "ref_h": float(ref_h)}
                    sigma = sigma * float(height) / float(ref_h)
                sub = {"sigma": sigma}
                radius = cfg.get("radius")
                if radius is not None:
                    sub["radius"] = int(radius)
                params["blur"] = sub

        cfg = self.adain
        if cfg:
            if self._bernoulli(float(cfg.get("p", 0.5))):
                mean_low, mean_high = _range(cfg, ("target_mean_range",), (0.25, 0.75))
                std_low, std_high = _range(cfg, ("target_std_range",), (0.05, 0.35))
                params["adain"] = {
                    "target_mean": torch.empty(channels, device=device, dtype=dtype)
                    .uniform_(mean_low, mean_high)
                    .reshape(1, channels, 1, 1),
                    "target_std": torch.empty(channels, device=device, dtype=dtype)
                    .uniform_(std_low, std_high)
                    .reshape(1, channels, 1, 1),
                    "alpha": float(cfg.get("alpha", 1.0)),
                    "eps": float(cfg.get("eps", 1e-6)),
                    "stats": str(cfg.get("stats", "per_frame")),
                }

        cfg = self.fft
        if cfg:
            if self._bernoulli(float(cfg.get("p", 0.5))):
                low, high = _range(cfg, ("amp_range", "range"), (0.5, 1.5))
                mode = str(cfg.get("mode", "bands") or "bands")
                # Checked before the mode dispatch: a negative factor has
                # argument pi and flips the phase of its bin (or band) in EITHER
                # mode, so the guard does not belong to one branch.
                if low < 0.0:
                    raise ValueError(
                        f"`fft.amp_range` must be non-negative (u has to be a positive "
                        f"real factor to preserve phase exactly), got [{low}, {high}]"
                    )
                if mode in ("per_bin", "per_bin_sym"):
                    u = torch.empty((1, channels, height, width), device=device, dtype=dtype)
                    u.uniform_(low, high)
                    if mode == "per_bin_sym":
                        u = fft_symmetrize(u)
                    params["fft"] = {"u": u}
                    meta = {"mode": mode, "amp_range": (low, high)}
                elif mode == "bands":
                    bands = int(cfg.get("bands", 4))
                    factors = torch.empty((channels, bands), device=device, dtype=dtype)
                    factors.uniform_(low, high)
                    if bool(cfg.get("share_channels", False)):
                        # One gain per band for ALL channels (opt-in, c2r_light): per-channel
                        # gains on the lowest band rescale each channel's mean = a colour cast
                        # (G2 sheet 10-21); shared gains are a luminance EQ only.
                        factors = factors[:1].expand(channels, bands).contiguous()
                    u = self._fft_map(factors, height, width, bands, device=device, dtype=dtype)
                    params["fft"] = {"u": u}
                    # `factors` is kept because it IS the parameter: the map is
                    # shape-bound and the factors are not, which is what lets a
                    # follower at another resolution be given the same
                    # augmentation (see `_params_for_shape`).
                    meta = {"mode": mode, "factors": factors, "bands": bands,
                            "channels": channels, "amp_range": (low, high)}
                else:
                    raise ValueError(f"unknown `fft.mode` {mode!r}; expected 'per_bin_sym', "
                                     "'per_bin' or 'bands'")
                # Stored under a key `APPLY_ORDER` never names, so it can never
                # be forwarded to the op as a keyword argument.
                params["meta_fft"] = meta
        return params

    # -- application -------------------------------------------------------- #
    def _apply_params(self, x: torch.Tensor, params: dict, ctx: dict | None = None) -> torch.Tensor:
        """Apply a drawn parameter set.  Pure: same (x, params) -> same output.

        The frame axis is never iterated here -- ops receive the whole [T,C,H,W]
        block, which is what makes a shared parameter genuinely shared.
        """
        squeeze = x.ndim == 3
        if squeeze:
            x = x.unsqueeze(0)
        out = x
        for name in APPLY_ORDER:
            spec = params.get(name)
            if spec is None:
                continue
            if name in ("color_jitter", "adain"):
                # The two ops whose map depends on image statistics take a
                # shared context: a view fills it, its followers reuse it.
                out = _OPS[name](out, **spec, ctx=ctx)
            else:
                out = _OPS[name](out, **spec)
        out = out.clamp(0.0, 1.0)
        return out[0] if squeeze else out

    def _record(self, params: dict) -> dict:
        if self.record_drawn_params:
            self.recorded_params.append(params)
        return params

    # -- validation --------------------------------------------------------- #
    @staticmethod
    def _validate_input(x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"`AppearanceAugmentation` expects a torch.Tensor, got {type(x).__name__}")
        if x.ndim not in (3, 4, 5):
            raise ValueError(
                "`AppearanceAugmentation` expects [C,H,W], [T,C,H,W] or [V,T,C,H,W], "
                f"got {tuple(x.shape)}"
            )
        if not torch.is_floating_point(x):
            raise TypeError(
                f"`AppearanceAugmentation` expects image frames, got {x.dtype} "
                "(convert to float in [0, 1] first)"
            )
        min_value = float(x.min().item())
        max_value = float(x.max().item())
        eps = 1e-6
        if min_value < -eps or max_value > 1.0 + eps:
            raise ValueError(
                "`AppearanceAugmentation` expects input frames in [0, 1] before augmentation, "
                f"got min={min_value:.6f}, max={max_value:.6f}."
            )

    # -- entry point -------------------------------------------------------- #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)
        if self.record_drawn_params:
            self.recorded_params = []
        # 整个块一次门控 / ONE gate for the whole call, drawn on the CPU like
        # `VideoAugmentation.forward` does.  Returning `x` itself (not a clone)
        # keeps the pass-through case free and lets a caller detect it by identity.
        if self.p <= 0.0 or float(torch.rand(()).item()) >= self.p:
            return x

        if x.ndim == 5:
            out = x.clone()
            for view in range(x.shape[0]):
                out[view] = self._apply_params(
                    x[view], self._record(self._sample_params(x[view]))
                )
            return out
        return self._apply_params(x, self._record(self._sample_params(x)))

    def _augment_views_impl(self, views, followers):
        """Shared core of the two `augment_views*` entry points."""
        views = list(views)
        followers = {} if followers is None else dict(followers)
        for view in views:
            self._validate_input(view)
        for index, group in followers.items():
            if not 0 <= int(index) < len(views):
                raise ValueError(
                    f"`followers` key {index} is not a view index (have {len(views)} views)"
                )
            for tensor in group:
                self._validate_input(tensor)
        if not views:
            return views, []
        if self.record_drawn_params:
            self.recorded_params = []
        if self.p <= 0.0 or float(torch.rand(()).item()) >= self.p:
            return views, [t for index in sorted(followers) for t in followers[index]]

        out_views = []
        out_followers: list = []
        for index, view in enumerate(views):
            params = self._record(self._sample_params(view))
            # The view fills `ctx` with the image statistics its
            # statistics-dependent ops used (shared contrast mean, AdaIN
            # source stats); its followers reuse them, so they get the same
            # colour map and not one recomputed from their own content.
            ctx: dict = {}
            out_views.append(self._apply_params(view, params, ctx))
            for tensor in followers.get(index, ()):
                # Same parameters, so a follower is a continuation of its view
                # rather than an independent draw -- that sharing is what keeps a
                # still scene still.  The shape-bound entries (noise realization,
                # FFT factor map, blur sigma) are re-bound to the follower's size:
                # in the primitive stack the head VIEW is 480x640 while its
                # recent frames (the followers) are 256x320.
                out_followers.append(
                    self._apply_params(tensor, self._params_for_shape(params, tensor), ctx)
                )
        return out_views, out_followers

    def _noise_for(self, like: torch.Tensor, std: float) -> torch.Tensor:
        """A fresh noise realization shaped for `like`.

        Drawn per call rather than stored, because one follower can be a
        different resolution than the view it follows (see
        `augment_views_with_followers`) and a realization drawn for one shape
        cannot be added to the other.
        """
        shape_of = like.unsqueeze(0).shape if like.ndim == 3 else like.shape
        frames, channels, height, width = shape_of
        if bool(self.gaussian_noise.get("per_frame", False)):
            shape = (frames, channels, height, width)
        else:
            shape = (1, channels, height, width)
        return torch.randn(shape, device=like.device, dtype=like.dtype)

    @staticmethod
    def _fft_map(factors: torch.Tensor, height: int, width: int, bands: int,
                 *, device=None, dtype=None) -> torch.Tensor:
        """Expand per-band factors to a [1,C,H,W] factor map for one shape."""
        index = fft_band_index(height, width, bands, device=device, dtype=dtype)
        return factors[:, index].reshape(1, factors.shape[0], height, width)

    def _params_for_shape(self, params: dict, like: torch.Tensor) -> dict:
        """`params` re-bound to `like`'s shape, for a follower at another resolution.

        Three entries are shape-bound.  Each is re-derived in the way that keeps
        the augmentation physically the same, not merely the way that avoids a
        crash:

          * FFT map -- a resized copy of an image has the same bin spacing in
            physical units, so a SMALLER follower takes the central block of the
            view's fftshifted map (`fft_map_for_size`): same factor, same physical
            frequency, every mode.  Only a LARGER follower (no counterpart)
            falls back to rebuilding from the band factors, or to a fresh draw
            in the per-bin modes.
          * blur -- with `blur.ref_h` the sigma is rescaled to the follower's
            height, i.e. the same blur in units of image height.  Without
            `ref_h` the sigma stays in pixels (the old behaviour).
          * noise -- genuinely per frame, so a fresh realization is drawn; sharing
            one would be wrong for a different number of pixels anyway.

        The statistics-dependent ops (shared contrast mean, AdaIN with
        `stats="first_frame"`) take the view's statistics through `ctx` in
        `_apply_params`, not through this dict.
        """
        out = params
        shape_of = like.unsqueeze(0).shape if like.ndim == 3 else like.shape
        _, channels, height, width = shape_of

        spec = params.get("gaussian_noise")
        if spec is not None:
            noise = spec["noise"]
            frames = shape_of[0]
            if tuple(noise.shape[-2:]) != (height, width) or (
                noise.shape[0] != 1 and noise.shape[0] != frames
            ):
                out = dict(out)
                out["gaussian_noise"] = {
                    "std": spec["std"],
                    "noise": self._noise_for(like, spec["std"]),
                }

        meta_blur = params.get("meta_blur")
        if params.get("blur") is not None and meta_blur is not None:
            out = dict(out)
            blur_spec = dict(params["blur"])
            blur_spec["sigma"] = float(meta_blur["sigma_ref"]) * float(height) / float(meta_blur["ref_h"])
            out["blur"] = blur_spec

        spec = params.get("fft")
        meta = params.get("meta_fft") or {}
        rebound = None
        if spec is not None and tuple(spec["u"].shape[-2:]) != (height, width):
            rebound = fft_map_for_size(spec["u"], height, width)
        if rebound is not None:
            out = dict(out)
            out["fft"] = {"u": rebound.to(device=like.device, dtype=like.dtype)}
            out["meta_fft"] = meta
        elif spec is not None and tuple(spec["u"].shape[-2:]) != (height, width):
            out = dict(out)
            if meta.get("factors") is not None:
                u = self._fft_map(
                    meta["factors"], height, width, int(meta["bands"]),
                    device=like.device, dtype=like.dtype,
                )
                out["fft"] = {"u": u}
            else:
                # per_bin: the factors are per frequency bin, so they do not
                # transfer to another shape; draw a fresh map from the same range.
                low, high = meta.get("amp_range", (0.5, 1.5))
                u = torch.empty((1, channels, height, width), device=like.device,
                                dtype=like.dtype)
                u.uniform_(float(low), float(high))
                if meta.get("mode") == "per_bin_sym":
                    u = fft_symmetrize(u)
                out["fft"] = {"u": u}
            out["meta_fft"] = meta
        return out

    def augment_views_with_followers(self, views, followers=None):
        """`augment_views`, plus tensors that must FOLLOW one view's parameters.

        `followers` maps a view index to extra tensors that take THAT view's
        drawn parameters verbatim instead of drawing their own.  The primitive
        stack needs it: its observation is N cameras plus a stack of EARLIER
        frames of camera 0, and a fresh draw for that stack would put a
        photometric step between the current head frame and its own past -- a
        step the model cannot tell from motion, which is exactly why
        `transforms/photometric.py` insists one draw covers the temporal stack.

        Returns `(views, followers)` in the caller's order; under a closed gate
        both are the inputs unchanged.
        """
        return self._augment_views_impl(views, followers)

    def augment_views(self, views) -> list:
        """Per-view randomization with ONE sample-level gate.

        The clean-to-random protocol is "applied to 80% of the samples, with
        parameters drawn separately for each camera view and shared by both
        frames".  Neither existing entry point can express that once the views
        have been resized to different sizes (the three RoboTwin tiles are
        192x256, 96x128 and 96x128): a single `[V,T,C,H,W]` call needs one common
        HxW for every view, while calling `forward` once per view would move the
        0.8 gate onto each VIEW -- 0.8**3 = 51% of samples fully augmented rather
        than 80%.

        So the gate is drawn once here and reused for every view, while each view
        still draws its own parameters.  Accepts any sequence of `[T,C,H,W]` (or
        `[C,H,W]`) clips and returns a list in the same order; when the gate does
        not fire the input list is returned unchanged.
        """
        return self._augment_views_impl(views, None)[0]

    # -- presets ------------------------------------------------------------ #
    @classmethod
    def from_preset(cls, name: str, **overrides) -> "AppearanceAugmentation":
        """A configured module from a named preset; `overrides` replace top-level keys."""
        return cls(**preset_kwargs(name, **overrides))


# --------------------------------------------------------------------------- #
# 预置 / presets
# --------------------------------------------------------------------------- #
_C2R_PRESET = dict(
    # RoboTwin "clean-to-random" (c2r) appearance protocol, taken verbatim from the
    # paper appendix. 每一条都在下面标了出处数字, so a reader can check them
    # against the paper without reading code:
    #
    #   * whole block applied to 80% of samples ............... p = 0.8
    #   * brightness/contrast/saturation factors in [0.6, 1.4]  -> half-width 0.4
    #     (the symmetric half-width is what this module takes; the paper writes
    #      the interval, and the two are the same statement)
    #   * hue up to 36 degrees ............................. hue = 0.1 turns
    #     (torchvision's hue factor is in turns, 36/360 = 0.1)
    #   * gamma in [0.7, 1.4]
    #   * exposure up to 0.5 stops ................ ev_range = [-0.5, 0.5]
    #   * red and blue channels scaled by up to 15% .. color_temperature pct = 0.15
    #   * blur with probability 0.3 .................. blur p_blur = 0.3
    #   * gaussian noise with std 0.03 ............... gaussian_noise std = 0.03
    #   * then AdaIN and FFT amplitude scaling, each with probability 0.5, the FFT
    #     factor drawn in [0.5, 1.5] ................. adain p = 0.5, fft p = 0.5
    #   * NO crop and NO rotation -- and indeed no geometric op exists in this
    #     module at all, so the preset cannot acquire one by configuration.
    #   * parameters drawn per camera view, shared across both frames -- enforced
    #     structurally by `_sample_params` / `_apply_params`.
    #   * unlike the baseline protocol, every op listed is applied UNCONDITIONALLY
    #     within the augmented subset: there is no "colour OR noise" switch here.
    #
    # Values the paper does NOT give, so they are this module's documented choice:
    #   * blur sigma range [0.5, 2.0] AT HEIGHT 192 (the RoboTwin head tile of
    #     the 288x256 canvas) -- the paper gives only the probability, not the
    #     kernel.  `ref_h=192` rescales it to every tensor's own height, so the
    #     96-px wrist tiles get [0.25, 1.0] and a 480-px frame [1.25, 5.0]: one
    #     blur in units of image height, not in pixels.  Radius follows sigma
    #     (max(1, ceil(3 sigma))).
    #   * AdaIN target ranges mean [0.25, 0.75] / std [0.05, 0.35] and alpha = 1.0
    #     -- the paper says "toward random targets" and stops there; these keep
    #     the result inside the [0, 1] range the rest of the pipeline expects.
    #     AdaIN statistics come from frame 0 and are applied to every frame
    #     (`stats=first_frame`), and the contrast mean likewise
    #     (`shared_contrast_mean`): "shared by both frames" then holds for the
    #     colour MAP, not only for the drawn numbers.
    #   * the op ORDER (the paper does not specify one; see the module docstring).
    #   * the FFT draw granularity: the paper says "random factors between 0.5
    #     and 1.5 ... while keeping its phase"; every mode here keeps the phase.
    #     `bands` (one factor per radial band and channel, a smooth zero-phase
    #     EQ: blur/sharpen/tint-like) is chosen over `per_bin_sym` (independent
    #     factor per bin), which is multiplicative white noise in frequency: it
    #     paints colour speckle over the small wrist tiles, a texture no deploy
    #     camera produces, and blurs the fine detail grasping needs.  Decided
    #     2026-10-08 after the smoke PNGs; `per_bin_sym` stays available.
    #     See `fft_amplitude_scale`.
    p=0.8,
    color_jitter=dict(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1,
                      shared_contrast_mean=True),
    gamma=dict(range=(0.7, 1.4)),
    exposure=dict(ev_range=(-0.5, 0.5)),
    color_temperature=dict(pct=0.15),
    gaussian_noise=dict(std=0.03),
    blur=dict(p_blur=0.3, sigma_range=(0.5, 2.0), ref_h=192),
    adain=dict(p=0.5, alpha=1.0, target_mean_range=(0.25, 0.75), target_std_range=(0.05, 0.35),
               stats="first_frame"),
    fft=dict(p=0.5, amp_range=(0.5, 1.5), mode="bands", bands=4),
)

_ROBOTWIN_BASELINE_PRESET = dict(
    # The weak photometric jitter this repo already trains RoboTwin with, at
    # `configs/data/robotwin_sensenova_u1.yaml` (`video_augmentation:`, p=0.5,
    # color_jitter 0.2/0.2/0.2/0.03, gamma [0.9, 1.1], noise std 0.01).  Offered
    # so a run can be switched between the two families without editing numbers.
    #
    # NOT a faithful reproduction of that config: the baseline also crops
    # (`random_resized_crop scale [0.95, 1.0]`) and this module has no geometric
    # op at all, so the crop is dropped.  A `robotwin_baseline` run therefore
    # differs from the historical baseline by that crop -- keep using
    # `VideoAugmentation` if bit-comparable numbers to an old run are the point.
    p=0.5,
    color_jitter=dict(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
    gamma=dict(range=(0.9, 1.1)),
    gaussian_noise=dict(std=0.01),
)

_C2R_LIGHT_PRESET = dict(
    # The c2r op set at reduced strength, for real-robot retail data (AgiBot G2,
    # 2026-10-21): product recognition reads label colour and print, so hue is
    # nearly fixed (a 36-degree turn makes a red can orange), AdaIN only BLENDS
    # toward its target (alpha 0.3, the object stays itself), the FFT EQ is
    # +-20% instead of +-50%, and blur is rarer and softer so small print
    # survives. Same structure as `c2r` (per-view draws, recent frames follow
    # the head view), so the two are a strength sweep of one augmentation.
    p=0.6,
    color_jitter=dict(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02,
                      shared_contrast_mean=True),
    gamma=dict(range=(0.85, 1.2)),
    exposure=dict(ev_range=(-0.25, 0.25)),
    color_temperature=dict(pct=0.04),
    gaussian_noise=dict(std=0.015),
    blur=dict(p_blur=0.15, sigma_range=(0.3, 1.0), ref_h=192),
    # AdaIN draws its target PER CHANNEL, so even alpha 0.3 gave visible green/cyan casts on the G2 sheet
    # (logs/agibot_dl/c2r_light_sheet.jpg, 10-21): alpha 0.15 + a narrower mean range keeps the shift a lighting change.
    adain=dict(p=0.3, alpha=0.15, target_mean_range=(0.4, 0.6), target_std_range=(0.15, 0.28),
               stats="first_frame"),
    fft=dict(p=0.3, amp_range=(0.8, 1.2), mode="bands", bands=4, share_channels=True),
)

PRESETS: dict = {
    "c2r": _C2R_PRESET,
    "c2r_light": _C2R_LIGHT_PRESET,
    "robotwin_baseline": _ROBOTWIN_BASELINE_PRESET,
}


def available_presets() -> tuple:
    """Names accepted by `build` / `from_preset`, sorted."""
    return tuple(sorted(PRESETS))


def preset_kwargs(name: str, **overrides) -> dict:
    """The constructor kwargs of a preset, as a fresh dict.

    Nested dicts are copied, so a caller mutating the result (or a Hydra
    override landing on it) cannot edit the module-level preset.
    """
    key = str(name).lower()
    if key not in PRESETS:
        raise KeyError(f"unknown appearance preset {name!r}; available: {list(available_presets())}")
    kwargs = {name_: dict(value) if isinstance(value, dict) else value
              for name_, value in PRESETS[key].items()}
    kwargs.update(overrides)
    return kwargs


def build(name: str | None = None, **overrides) -> AppearanceAugmentation:
    """Factory: `build("c2r")`, or `build(p=0.5, gamma={"range": [0.9, 1.1]})`.

    Module-level so a caller (the primitive trainer, a smoke script) can get a
    configured augmentation without knowing class or preset internals.
    """
    if name is None:
        return AppearanceAugmentation(**overrides)
    return AppearanceAugmentation.from_preset(name, **overrides)
