"""Version shims for the transformers APIs this repo touches.

The cluster env has run on transformers 4.57.x for the whole primitive-policy
line and several scripts say so in their headers.  transformers 5.x removes
names 4.x still had, so every call site that would break is routed through a
helper here instead of being pinned to one release.

The rule for everything in this module: resolve by CAPABILITY, never by a
version number.  `transformers.__version__` says nothing about a fork, a
nightly, or a backport, and a `>= 5` test silently mis-fires on all three.
`getattr(transformers, name, None)` is the check that is actually true.

Verified on 2026-09-21 against BOTH 4.57.3 and 5.17.0 in
`envs/torch_cu130` (5.17 installed to a throwaway --target dir so the live
jobs were untouched).
"""
from __future__ import annotations

from typing import Any

__all__ = [
    "get_rope_index",
    "mm_token_type_ids",
    "split_image_features",
    "auto_model_for_vision2seq",
    "transformers_version",
    "hf_hub_version",
]


def transformers_version() -> tuple[int, ...]:
    """(major, minor, patch) of the installed transformers, best effort.

    For LOGGING and for the rare case where behaviour genuinely keys off a
    release, not for picking between two API names -- see the module docstring
    for why capability checks are the right test there.
    """
    import transformers

    parts: list[int] = []
    for chunk in str(getattr(transformers, "__version__", "0")).split("."):
        digits = ""
        for ch in chunk:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or (0,)


def hf_hub_version() -> tuple[int, ...]:
    """(major, minor, patch) of huggingface_hub, best effort.

    Worth logging next to the transformers version: transformers 5 requires
    huggingface_hub >= 1.0, and that upgrade reaches accelerate, peft and timm
    as well, so "which transformers" is not the whole story when a job breaks.
    """
    try:
        import huggingface_hub
    except Exception:  # noqa: BLE001 -- a version probe must not raise
        return (0,)
    parts: list[int] = []
    for chunk in str(getattr(huggingface_hub, "__version__", "0")).split("."):
        digits = ""
        for ch in chunk:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts) or (0,)


def auto_model_for_vision2seq() -> Any:
    """The auto class for an image+text -> text model.

    `AutoModelForVision2Seq` is GONE in transformers 5.x.  Its replacement,
    `AutoModelForImageTextToText`, already exists in 4.57, and on 4.57 both
    names resolve to the SAME class for the Qwen3-VL config this repo loads
    (checked: `_model_mapping[Qwen3VLConfig]` is `Qwen3VLForConditionalGeneration`
    under either).  So preferring the old name on 4.x is not required for
    correctness -- it is here only so that a run on 4.x instantiates through
    exactly the path it always did, and any difference stays attributable to
    the upgrade rather than to this shim.
    """
    import transformers

    for name in ("AutoModelForVision2Seq", "AutoModelForImageTextToText"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    raise ImportError(
        "transformers %s has neither AutoModelForVision2Seq nor "
        "AutoModelForImageTextToText; this repo loads Qwen3-VL through one of "
        "them (src/imagewam/utils/hf_compat.py)"
        % ".".join(str(p) for p in transformers_version())
    )


def split_image_features(out: Any) -> tuple[Any, Any]:
    """`(image_embeds, deepstack_features)` out of `get_image_features`.

    transformers 4.x returns that pair directly.  5.x returns a
    `BaseModelOutputWithDeepstackFeatures`, so `feats, deepstack = ...` raises
    `ValueError: too many values to unpack`.

    **The embeddings are `pooler_output`, NOT `last_hidden_state`.**  That is
    the whole reason this is a shim and not an inline attribute access at each
    call site.  The two implementations, side by side:

        # 4.57                                  # 5.17
        embeds, deep = self.visual(...)         vo = self.visual(..., return_dict=True)
        embeds = torch.split(embeds, sizes)     embeds = vo.pooler_output
        return embeds, deep                     embeds = torch.split(embeds, sizes)
                                                vo.pooler_output = embeds
                                                return vo

    5.x carries the split per-image tuple on `pooler_output` and leaves
    `last_hidden_state` holding the vision tower's UNSPLIT output.  Reaching
    for `last_hidden_state` -- the obvious guess -- would hand the model a
    different tensor of an entirely plausible shape: no exception, just a
    silently wrong forward.

    Accepts the 4.x pair unchanged, so no call site needs a version test.
    """
    if hasattr(out, "deepstack_features"):
        pooler = getattr(out, "pooler_output", None)
        if pooler is None:
            raise RuntimeError(
                "get_image_features returned %s with pooler_output=None; the "
                "image embeddings are expected there (hf_compat)."
                % type(out).__name__)
        return pooler, out.deepstack_features
    if hasattr(out, "pooler_output"):
        # 5.x, a backbone WITHOUT DeepStack (Qwen3.5: BaseModelOutputWithPooling).
        # Same pooler_output-not-last_hidden_state rule as above.
        if out.pooler_output is None:
            raise RuntimeError("get_image_features returned %s with pooler_output=None "
                               "(hf_compat)" % type(out).__name__)
        return out.pooler_output, None
    if isinstance(out, list):
        # GroundingPI's remote code: a LIST of per-image [n_i, H] tensors and no
        # DeepStack. Never the 4.x Qwen3-VL form, which is a 2-TUPLE -- so this
        # cannot catch it, and unpacking the list below would raise (or, with
        # exactly two images, silently mis-split them).
        return out, None
    feats, deepstack = out          # transformers 4.x: a plain 2-tuple
    return feats, deepstack


def mm_token_type_ids(model: Any, input_ids: Any) -> Any:
    """transformers 5's per-token modality map: 0 text, 1 image, 2 video.

    The encoding is read off `Qwen3VLModel.get_rope_index` itself, which groups
    the sequence by this value and dispatches on
    `grid_iters = {1: image_grid_thw, 2: video_grid_thw}` with `# text == 0`.

    transformers 5 says "`mm_token_type_ids` is returned by the processor
    alongside `input_ids`", which is true for a prompt the processor built
    whole.  This repo splices its own tokens into the prompt, so the map is
    rebuilt from the placeholder ids instead -- the same thing the processor
    does, and it cannot drift out of step with an `input_ids` we edited.
    """
    import torch

    cfg = getattr(model, "config", None)
    img = getattr(cfg, "image_token_id", None)
    vid = getattr(cfg, "video_token_id", None)
    for holder in (getattr(cfg, "text_config", None), model):
        if img is None:
            img = getattr(holder, "image_token_id", None)
        if vid is None:
            vid = getattr(holder, "video_token_id", None)
    if img is None:
        raise RuntimeError(
            "no image_token_id on the model config; transformers 5 needs it to "
            "build mm_token_type_ids for M-RoPE (hf_compat)")
    out = torch.zeros_like(input_ids, dtype=torch.int32)
    out[input_ids == int(img)] = 1
    if vid is not None:
        out[input_ids == int(vid)] = 2
    return out


def get_rope_index(model: Any, input_ids: Any, image_grid_thw: Any = None,
                   video_grid_thw: Any = None, attention_mask: Any = None):
    """`model.get_rope_index(...)` across transformers 4.x and 5.x.

    5.x inserts a REQUIRED `mm_token_type_ids` as the second POSITIONAL
    parameter::

        # 4.57  (input_ids, image_grid_thw, video_grid_thw, attention_mask)
        # 5.17  (input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw,
        #        attention_mask)

    so the existing positional call `get_rope_index(ids, grid, None, mask)`
    quietly passes the IMAGE GRID as the modality map on 5.x.  It does not
    return a wrong answer -- it raises `IndexError: The shape of the mask [N]
    ... does not match the shape of the indexed tensor [3]`, where 3 is the
    number of images -- but the error names neither the argument nor the
    version, so it is worth the shim rather than four edited call sites.

    Dispatch is on the SIGNATURE, not the version: a fork or a backport that
    takes `mm_token_type_ids` is handled by the same branch.
    """
    import inspect

    fn = getattr(model, "get_rope_index", None)
    if fn is None:
        # A backbone with PLAIN 1-D RoPE (GroundingPI: Qwen3 text + MoonViT,
        # no mrope). Positions are the ones its own forward builds:
        # cumsum(mask) - 1, padding parked at 1. Returned as [B, L] -- callers
        # that need the mrope [3, B, L] shape check `dim()`. A Qwen3-VL model
        # always has get_rope_index, so it never reaches this branch.
        import torch

        if attention_mask is None:
            B, L = input_ids.shape
            pos = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, -1)
        else:
            am = attention_mask.long()
            pos = am.cumsum(-1) - 1
            pos = pos.masked_fill(am == 0, 1)
        return pos, None
    try:
        takes_mm = "mm_token_type_ids" in inspect.signature(fn).parameters
    except (TypeError, ValueError):       # C-implemented or wrapped past introspection
        takes_mm = False
    if takes_mm:
        return fn(input_ids, mm_token_type_ids(model, input_ids),
                  image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                  attention_mask=attention_mask)
    return fn(input_ids, image_grid_thw, video_grid_thw,
              attention_mask=attention_mask)
