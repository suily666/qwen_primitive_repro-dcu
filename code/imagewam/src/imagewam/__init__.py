"""ImageWAM package."""
import os as _os

# Hygon DCU (DTK 26.04, torch 2.9 das) flash-attention BUG: the backward returns a garbage dq (rel err ~1.4,
# sometimes NaN) when v's sequence stride is non-standard -- exactly the Qwen3-VL vision tower, where v is a
# slice of the packed qkv ([L,3,H,D]) while q/k come out of RoPE. Same in SDPA-flash and the das flash_attn
# package; forward, dk, dv are fine; all-contiguous inputs are fine. Repro: CFS box workspace/tests/
# repro_mixed_stride.py. Never needed on CUDA.
#   IW_SDPA_CONTIG=1   make q/k/v contiguous before every F.scaled_dot_product_attention (keeps flash; preferred)
#   IW_SDPA_NO_FLASH=1 disable the SDPA flash backend altogether (math; ~15% slower)
if _os.environ.get("IW_SDPA_CONTIG", "0") == "1":
    import torch.nn.functional as _F

    if not getattr(_F.scaled_dot_product_attention, "_iw_contig", False):
        _sdpa = _F.scaled_dot_product_attention

        def _sdpa_contig(query, key, value, *args, **kwargs):
            return _sdpa(query.contiguous(), key.contiguous(), value.contiguous(), *args, **kwargs)

        _sdpa_contig._iw_contig = True
        _F.scaled_dot_product_attention = _sdpa_contig
if _os.environ.get("IW_SDPA_NO_FLASH", "0") == "1":
    import torch as _torch
    _torch.backends.cuda.enable_flash_sdp(False)
