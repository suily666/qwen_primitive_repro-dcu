"""Parse and re-render `cam_high obj[...] dst[...]`.

The corpus writes this string in `build_robodojo_grounding_gt.render_grounding`
and the loader has to write it back byte-identically after a geometric
transform, or the model sees two spellings of the same fact and spends capacity
on the difference.  Both sides therefore go through here.

Format, from the builder:

    cam_high obj[x1,y1,x2,y2] dst[u,v]      both facts
    cam_high obj n/a dst[u,v]               no object box, destination known
    cam_high obj[x1,y1,x2,y2]               object known, no destination

`obj n/a` is a SUPERVISED answer meaning "no target is in view", not a missing
value -- so it round-trips unchanged, and a crop never turns a real box into
it.  A box the crop cuts away yields `None` from the caller instead, and the
caller drops the whole grounding label rather than asserting `n/a`, which would
be a different and false claim.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

_OBJ = re.compile(r"obj\[([-\d.,\s]+)\]")
_DST = re.compile(r"dst\[([-\d.,\s]+)\]")
_OBJ_NA = "obj n/a"


def parse(text: str) -> Tuple[Optional[list], Optional[list], bool]:
    """`(obj4, dst2, obj_is_na)`; obj4/dst2 are None when absent."""
    if not text:
        return None, None, False
    obj = dst = None
    m = _OBJ.search(text)
    if m:
        try:
            v = [float(x) for x in m.group(1).split(",")]
            obj = v if len(v) == 4 else None
        except ValueError:
            obj = None
    m = _DST.search(text)
    if m:
        try:
            v = [float(x) for x in m.group(1).split(",")]
            dst = v if len(v) == 2 else None
        except ValueError:
            dst = None
    return obj, dst, (_OBJ_NA in text)


def render(obj: Optional[list], dst: Optional[list], obj_is_na: bool = False) -> str:
    """Inverse of `parse`, matching the builder's `%.4f` exactly.

    Four decimals is the pretrained convention -- SenseNova-U1 was pretrained
    on decimal coordinates -- so this is not a precision choice to revisit
    here; changing it would discard the pretrained grounding prior.
    """
    parts = []
    if obj is not None:
        parts.append("obj[" + ",".join(f"{v:.4f}" for v in obj) + "]")
    elif obj_is_na:
        parts.append(_OBJ_NA)
    if dst is not None:
        parts.append(f"dst[{dst[0]:.4f},{dst[1]:.4f}]")
    if not parts:
        return ""
    return "cam_high " + " ".join(parts)
