import math
from pathlib import Path
from typing import Any, List, Callable, Optional
from omegaconf import OmegaConf


def _register(name: str, func: Callable) -> None:
    """Idempotently register a resolver, replacing any existing one."""
    OmegaConf.register_new_resolver(name, func, replace=True)

def _oc_load(path: str, key: Optional[str] = None) -> Any:
    """
    Load a YAML/JSON config and optionally select a key.
    Uses Hydra's to_absolute_path to honor original working dir.
    """
    try:
        from hydra.utils import to_absolute_path
    except ImportError:
        to_absolute_path = None  # should not happen in normal Hydra runs
    load_path = Path(path)
    if not load_path.is_absolute() and to_absolute_path is not None:
        load_path = Path(to_absolute_path(path))
    cfg = OmegaConf.load(load_path)
    if key is None or key == "":
        return cfg
    return OmegaConf.select(cfg, key)

def sum_shapes(shape_meta_list):
    if not shape_meta_list:
        return 0
    total = sum(int(item['shape']) for item in shape_meta_list if item["key"] is not None)
    return total


def max_action_dim(embodiment_datasets_cfg):
    max_dim = 0
    for dataset_name, dataset_cfg in embodiment_datasets_cfg.items():
        if "shape_meta" in dataset_cfg:
            action_cfg = dataset_cfg.shape_meta.action
            current_dim = sum_shapes(action_cfg)
            
            if current_dim > max_dim:
                max_dim = current_dim
                
    return max_dim

def max_state_dim(embodiment_datasets_cfg):
    max_dim = 0
    for dataset_name, dataset_cfg in embodiment_datasets_cfg.items():
        if "shape_meta" in dataset_cfg:
            state_cfg = dataset_cfg.shape_meta.state
            current_dim = sum_shapes(state_cfg)
            if current_dim > max_dim:
                max_dim = current_dim
                
    return max_dim

# ---------------------------------------------------------------------------
# RoboTwin camera geometry
#
# Every geometry-derived config value (canvas, per-camera decode size,
# shape_meta assertion shape, backbone view sizes) is computed from ONE pair of
# knobs -- robotwin_camera_mode + robotwin_camera_geometry -- so a resolution
# change is a single edit (or a single environment variable) instead of five.
# See src/imagewam/datasets/lerobot/camera_layout.py.
# ---------------------------------------------------------------------------


def _camera_layout(mode, geometry, decode_hw=None, legacy_name=None):
    from imagewam.datasets.lerobot.camera_layout import CameraLayout

    def _plain(value):
        # OmegaConf ListConfig -> plain python so the dataclass stays hashable
        if value is None or isinstance(value, (int, str)):
            return value
        try:
            return OmegaConf.to_container(value, resolve=True)
        except (ValueError, TypeError):
            return list(value)

    return CameraLayout.from_config(
        mode=None if mode is None else str(mode),
        geometry=_plain(geometry),
        decode_hw=_plain(decode_hw),
        legacy_name=(
            None
            if legacy_name is None or str(legacy_name).strip().lower() in ("", "none", "null")
            else str(legacy_name)
        ),
    )


def _as_listconfig(value):
    """Resolvers must hand back a ListConfig, not a plain list: hydra's
    `instantiate` runs `OmegaConf.resolve()` in place, and a primitive
    interpolation node cannot hold a bare python list."""
    return OmegaConf.create(value)


def camera_canvas_hw(mode, geometry, decode_hw=None, legacy_name=None):
    """``data.*.video_size``: the concat canvas, or the decode size in
    separate mode (where there is no single canvas and the value is unused)."""
    layout = _camera_layout(mode, geometry, decode_hw, legacy_name)
    return _as_listconfig(list(layout.canvas_hw if layout.canvas_hw is not None else layout.decode_hw))


def camera_decode_hw(mode, geometry, decode_hw=None, legacy_name=None):
    """``processor.{train,val}_transforms[*].size``: per-camera decode size."""
    return _as_listconfig(list(_camera_layout(mode, geometry, decode_hw, legacy_name).decode_hw))


def camera_decode_chw(mode, geometry, decode_hw=None, legacy_name=None):
    """``shape_meta.images.*.shape``: ``[3, h, w]`` post-transform assertion."""
    return _as_listconfig(_camera_layout(mode, geometry, decode_hw, legacy_name).decode_chw())


def camera_view_sizes(mode, geometry, decode_hw=None, legacy_name=None):
    """``model.view_sizes``: what the backbone sees -- one canvas-sized view in
    concat mode, one entry per camera in separate mode."""
    return _as_listconfig([list(hw) for hw in _camera_layout(mode, geometry, decode_hw, legacy_name).view_sizes_hw()])


def camera_num_views(mode, geometry, decode_hw=None, legacy_name=None):
    return _camera_layout(mode, geometry, decode_hw, legacy_name).num_views


def register_default_resolvers() -> None:
    """
    Register all resolvers commonly used across entrypoints.
    Safe to call multiple times.
    """
    _register("oc.load", _oc_load)
    _register("eval", eval) # allows arbitrary python code execution in configs using the ${eval:''} resolver
    _register("split", lambda s, idx: s.split('/')[int(idx)]) # split string
    _register("max", lambda x: max(x))
    _register("round_up", math.ceil)
    _register("round_down", math.floor)
    _register("sum_shapes", sum_shapes)
    _register("max_action_dim", max_action_dim)
    _register("max_state_dim", max_state_dim)
    _register("iw.canvas_hw", camera_canvas_hw)
    _register("iw.decode_hw", camera_decode_hw)
    _register("iw.decode_chw", camera_decode_chw)
    _register("iw.view_sizes", camera_view_sizes)
    _register("iw.num_views", camera_num_views)
