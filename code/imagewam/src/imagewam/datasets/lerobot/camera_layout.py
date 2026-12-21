"""Single source of truth for RoboTwin multi-camera geometry.

Two modes:

``concat``
    The three cameras are tiled into one canvas (head on top, the two wrist
    views side by side underneath) and the backbone sees a single image. The
    tile sizes are *derived* from the canvas, not looked up in a table::

        top   = (2H/3, W)
        left  = ( H/3, W/2)
        right = ( H/3, W/2)

    which reproduces both historical layouts exactly (288x256 ->
    192x256 + 96x128 x2; 384x320 -> 256x320 + 128x160 x2).

``separate``
    Each camera stays its own image. SenseNova-U1's vision tower is natively
    variable-resolution (``NEOVisionModel.forward`` asserts a 2D packed
    ``pixel_values`` and ``NEOVisionEmbeddings`` loops over a per-image
    ``grid_hw``), so the cameras may differ in resolution, and each image gets
    its own ``t`` slot plus its own ``(h, w)`` origin from
    ``get_thw_indexes`` -- the encoding the backbone was pretrained with.

A ``concat`` layout is just a ``separate`` layout with one view whose size is
the canvas, which is why :meth:`CameraLayout.view_sizes_hw` is what the model
side consumes in both modes.

This module is imported by BOTH the training dataset
(``robot_video_dataset.py``) and the evaluation policy
(``experiments/robotwin/imagewam_policy/deploy_policy.py``); before it existed
the two carried hand-maintained copies of the same table *in opposite axis
orders* (torchvision ``(h, w)`` vs PIL ``(w, h)``), which could silently
desynchronise training and evaluation geometry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

logger = logging.getLogger(__name__)

MODE_CONCAT = "concat"
MODE_SEPARATE = "separate"
_MODES = (MODE_CONCAT, MODE_SEPARATE)

#: Camera order used everywhere (dataset stacking order and RoboTwin obs keys).
CAMERA_ORDER = ("head", "left_wrist", "right_wrist")

#: Deprecated ``robotwin_camera_layout`` names -> concat canvas (h, w).
_LEGACY_CANVAS = {
    "compact": (288, 256),
    "compact_288x256": (288, 256),
    "288x256": (288, 256),
    "legacy": (384, 320),
    "legacy_384x320": (384, 320),
    "384x320": (384, 320),
}


def _as_hw(value: Any, what: str) -> tuple[int, int]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{what} must be a pair of ints, got {value!r}")
    try:
        pair = [int(v) for v in value]
    except TypeError as exc:  # not iterable
        raise TypeError(f"{what} must be a pair of ints, got {value!r}") from exc
    if len(pair) != 2:
        raise ValueError(f"{what} must have exactly 2 entries (h, w), got {value!r}")
    if pair[0] <= 0 or pair[1] <= 0:
        raise ValueError(f"{what} entries must be positive, got {value!r}")
    return (pair[0], pair[1])


def _is_pair_of_ints(value: Any) -> bool:
    if isinstance(value, (str, bytes)):
        return False
    try:
        items = list(value)
    except TypeError:
        return False
    if len(items) != 2:
        return False
    return all(isinstance(v, int) and not isinstance(v, bool) for v in items)


@dataclass(frozen=True)
class CameraLayout:
    """Resolved multi-camera geometry.

    Attributes:
        mode: ``"concat"`` or ``"separate"``.
        tiles_hw: per-camera ``(h, w)`` in :data:`CAMERA_ORDER` order. In
            ``concat`` mode these are the tiles pasted into the canvas; in
            ``separate`` mode they are the standalone image sizes.
        canvas_hw: assembled canvas ``(h, w)``; ``None`` in ``separate`` mode.
        decode_hw: the per-camera size the data processor decodes to, before
            the per-camera resize. Defaults to the elementwise max over
            ``tiles_hw`` so no camera is ever *upsampled* on the way in.
    """

    mode: str
    tiles_hw: tuple[tuple[int, int], ...]
    canvas_hw: tuple[int, int] | None
    decode_hw: tuple[int, int]

    # ------------------------------------------------------------------
    # constructors
    # ------------------------------------------------------------------
    @classmethod
    def concat(cls, canvas_hw: Any, decode_hw: Any = None) -> "CameraLayout":
        h, w = _as_hw(canvas_hw, "concat canvas")
        if h % 3 != 0:
            raise ValueError(
                f"concat canvas height must be divisible by 3 (top tile is 2H/3, "
                f"wrist tiles are H/3), got {h}"
            )
        if w % 2 != 0:
            raise ValueError(
                f"concat canvas width must be even (wrist tiles are W/2), got {w}"
            )
        tiles = ((2 * h // 3, w), (h // 3, w // 2), (h // 3, w // 2))
        return cls(
            mode=MODE_CONCAT,
            tiles_hw=tiles,
            canvas_hw=(h, w),
            decode_hw=cls._resolve_decode_hw(tiles, decode_hw),
        )

    @classmethod
    def separate(cls, sizes_hw: Any, decode_hw: Any = None) -> "CameraLayout":
        if _is_pair_of_ints(sizes_hw):
            tiles = tuple(_as_hw(sizes_hw, "separate camera size") for _ in CAMERA_ORDER)
        else:
            sizes = list(sizes_hw)
            if len(sizes) != len(CAMERA_ORDER):
                raise ValueError(
                    f"separate geometry must be one (h, w) pair or exactly "
                    f"{len(CAMERA_ORDER)} pairs (order: {', '.join(CAMERA_ORDER)}), "
                    f"got {sizes_hw!r}"
                )
            tiles = tuple(_as_hw(s, "separate camera size") for s in sizes)
        return cls(
            mode=MODE_SEPARATE,
            tiles_hw=tiles,
            canvas_hw=None,
            decode_hw=cls._resolve_decode_hw(tiles, decode_hw),
        )

    @classmethod
    def from_config(
        cls,
        mode: str | None = None,
        geometry: Any = None,
        decode_hw: Any = None,
        legacy_name: str | None = None,
    ) -> "CameraLayout":
        """Build from the ``robotwin_camera_*`` config keys.

        ``legacy_name`` is the deprecated ``robotwin_camera_layout`` string; it
        is honoured only when ``geometry`` is not given, so an explicit
        geometry always wins.
        """
        if geometry is None:
            if legacy_name is None:
                raise ValueError(
                    "camera layout needs either robotwin_camera_geometry or the "
                    "deprecated robotwin_camera_layout"
                )
            return cls.from_name(legacy_name, decode_hw=decode_hw)
        mode = MODE_CONCAT if mode is None else str(mode).strip().lower()
        if mode not in _MODES:
            raise ValueError(
                f"robotwin_camera_mode must be one of {_MODES}, got {mode!r}"
            )
        if mode == MODE_CONCAT:
            return cls.concat(geometry, decode_hw=decode_hw)
        return cls.separate(geometry, decode_hw=decode_hw)

    @classmethod
    def from_name(cls, name: str, decode_hw: Any = None) -> "CameraLayout":
        key = str(name).strip().lower()
        canvas = _LEGACY_CANVAS.get(key)
        if canvas is None:
            raise ValueError(
                f"Unsupported robotwin_camera_layout={name!r}. Known legacy names: "
                f"{sorted(set(_LEGACY_CANVAS))}. Prefer robotwin_camera_mode + "
                "robotwin_camera_geometry."
            )
        logger.warning(
            "robotwin_camera_layout=%r is deprecated; use "
            "robotwin_camera_mode=concat + robotwin_camera_geometry=%s instead.",
            name,
            list(canvas),
        )
        return cls.concat(canvas, decode_hw=decode_hw)

    @staticmethod
    def _resolve_decode_hw(
        tiles: Sequence[tuple[int, int]], decode_hw: Any
    ) -> tuple[int, int]:
        if decode_hw is not None:
            return _as_hw(decode_hw, "robotwin_decode_hw")
        # Elementwise max: every camera is downsampled (never upsampled) from
        # the decoded frame to its own tile.
        return (max(t[0] for t in tiles), max(t[1] for t in tiles))

    # ------------------------------------------------------------------
    # accessors
    # ------------------------------------------------------------------
    @property
    def num_cameras(self) -> int:
        return len(self.tiles_hw)

    @property
    def num_views(self) -> int:
        """Number of images the backbone sees (1 when concatenated)."""
        return 1 if self.mode == MODE_CONCAT else self.num_cameras

    def view_sizes_hw(self) -> tuple[tuple[int, int], ...]:
        """Per-backbone-view ``(h, w)``: the canvas in concat mode, the
        per-camera tiles in separate mode."""
        if self.mode == MODE_CONCAT:
            assert self.canvas_hw is not None
            return (self.canvas_hw,)
        return self.tiles_hw

    def sizes_hw(self) -> list[list[int]]:
        """Per-camera tile sizes in torchvision ``(h, w)`` order."""
        return [[h, w] for h, w in self.tiles_hw]

    def sizes_wh(self) -> list[tuple[int, int]]:
        """Per-camera tile sizes in PIL ``(w, h)`` order."""
        return [(w, h) for h, w in self.tiles_hw]

    def decode_chw(self) -> list[int]:
        """``[3, h, w]`` for ``shape_meta.images.*.shape``."""
        return [3, self.decode_hw[0], self.decode_hw[1]]

    def token_grid(self, token_patch_size: int) -> list[tuple[int, int]]:
        """Per-view ``(token_h, token_w)`` for a given pixels-per-token."""
        p = int(token_patch_size)
        return [(h // p, w // p) for h, w in self.view_sizes_hw()]

    def num_tokens(self, token_patch_size: int) -> int:
        return sum(th * tw for th, tw in self.token_grid(token_patch_size))

    # ------------------------------------------------------------------
    # checkpoint stamping
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "tiles_hw": [list(t) for t in self.tiles_hw],
            "canvas_hw": None if self.canvas_hw is None else list(self.canvas_hw),
            "decode_hw": list(self.decode_hw),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CameraLayout":
        return cls(
            mode=str(payload["mode"]),
            tiles_hw=tuple(_as_hw(t, "tiles_hw") for t in payload["tiles_hw"]),
            canvas_hw=(
                None if payload.get("canvas_hw") is None
                else _as_hw(payload["canvas_hw"], "canvas_hw")
            ),
            decode_hw=_as_hw(payload["decode_hw"], "decode_hw"),
        )

    def describe(self) -> str:
        tiles = ", ".join(
            f"{name}={h}x{w}" for name, (h, w) in zip(CAMERA_ORDER, self.tiles_hw)
        )
        canvas = "-" if self.canvas_hw is None else f"{self.canvas_hw[0]}x{self.canvas_hw[1]}"
        return (
            f"CameraLayout(mode={self.mode}, canvas={canvas}, {tiles}, "
            f"decode={self.decode_hw[0]}x{self.decode_hw[1]})"
        )
