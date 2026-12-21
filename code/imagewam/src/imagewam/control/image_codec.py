"""Accept a client image as either a raw array or a compressed blob.

Why this exists as a seam rather than a branch inside the server: the wire
cost is the deployment's real bottleneck, and it is asymmetric by three
orders of magnitude. Measured on the piper service:

    request  (3 x 480x640x3 uint8, msgpack)   2.77 MB
    reply    (53 x 14 float32)                3.06 kB

So the uplink carries essentially the whole conversation. On a 100 Mbps link
that request alone takes ~221 ms, against a 203 ms inference -- the network
doubles the loop. The same three views as JPEG q90 are 0.83 MB of random
pixels but only 0.08 MB of real, smooth camera content (10-30x), which puts
the transfer back under 25 ms and off the critical path.

Dispatch is on TYPE, never on a flag. An existing client that sends numpy
arrays keeps working untouched; a new one just sends smaller frames. That
matters here because the 4.180 client's contract is already agreed and
changing both ends at once is exactly the kind of flag day this avoids.
"""
from __future__ import annotations

import io

import numpy as np

#: Leading bytes -> format name. Used only to make a decode failure legible;
#: the actual decode is PIL's, which sniffs for itself. Sniffed rather than
#: trusted from a "format" field because a client that mislabels its own
#: payload should still work, and the 4.180 client sends no such field.
_MAGIC = (
    (bytes.fromhex("ffd8ff"), "jpeg"),
    (bytes.fromhex("89504e470d0a1a0a"), "png"),
    (b"RIFF", "webp"),          # RIFF <4-byte size> WEBP
    (b"BM", "bmp"),
)


def sniff(raw: bytes) -> str | None:
    """Format name for a compressed blob, or None if nothing matches."""
    head = bytes(raw[:12])
    return next((name for magic, name in _MAGIC if head.startswith(magic)), None)


def decode_one(value) -> tuple[np.ndarray, int]:
    """One client image -> (uint8 [H, W, 3], bytes that were on the wire).

    Accepts:
      * numpy array / nested list      -- the original protocol, unchanged
      * raw JPEG / PNG / WebP / BMP    -- the compressed path
      * {"data": <bytes>, ...}         -- the same, wrapped, since some
                                          clients attach a format or shape

    The second return value is 0 for an array, so a caller can report how
    much a request actually cost without re-measuring the payload.
    """
    if isinstance(value, dict):
        for key in ("data", "bytes", "buffer", "image"):
            if key in value:
                return decode_one(value[key])
        raise ValueError("image dict carries none of data/bytes/buffer/image: %s"
                         % sorted(value))

    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        from PIL import Image, UnidentifiedImageError
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
        except (UnidentifiedImageError, OSError) as exc:
            name = sniff(raw)
            raise ValueError(
                "could not decode a %d-byte image blob (%s): %s"
                % (len(raw), ("header says %s" % name) if name
                   else "unrecognised header %r" % raw[:8], exc)) from exc
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return arr, len(raw)

    arr = np.asarray(value)
    if arr.dtype != np.uint8:
        # A float image is a real client bug worth naming: 0..1 floats cast to
        # uint8 collapse the whole frame to 0 and the model sees black, which
        # looks like a model failure rather than a protocol one.
        if arr.dtype.kind == "f" and float(np.nanmax(arr, initial=0.0)) <= 1.0 + 1e-6:
            raise ValueError(
                "image came as floats in 0..1; send uint8 0..255 (casting here "
                "would silently produce an all-black frame)")
        arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("image array must be [H, W, 3]; got shape %s" % (arr.shape,))
    return np.ascontiguousarray(arr[:, :, :3]), 0


def decode_images(images: dict) -> tuple[dict, int, int]:
    """-> (decoded dict, how many views were compressed, total wire bytes)."""
    out, n_enc, n_bytes = {}, 0, 0
    for key, value in images.items():
        arr, nb = decode_one(value)
        out[key] = arr
        if nb:
            n_enc += 1
            n_bytes += nb
    return out, n_enc, n_bytes
