"""Resolve a Hugging Face model spec to a local snapshot when one exists.

Compute nodes on this cluster have no outbound internet, so a spec that is a
hub id (``Qwen/Qwen3-4B``) fails there while the same weights sit in the shared
models tree.  `resolve_model_spec` turns the hub id into that local directory
when it can find it, and otherwise returns the spec untouched so hosts that do
have network keep working.

Roots are searched in this order:

1. ``$IMAGEWAM_MODEL_ROOT`` (colon-separated, may list several roots)
2. ``$MODEL_ROOT`` -- the variable the ``scripts/`` shell helpers already set
3. the ancestors of `near`, a path the caller already knows points *into* the
   models tree (``<root>/flux2/FLUX.2-klein-base-4B/...``).  This is the route
   that matters for RoboTwin eval: `run_eval_primitive.sh` builds the worker
   environment from a whitelist that carries no ``FLUX2_*``, so nothing in the
   worker's env names the models tree -- but the flux2 weights path is in the
   checkpoint's saved args and reaches us as an argument.
4. the ancestors of ``$FLUX2_MODEL_PATH`` when it is set
5. ``<repo>/checkpoints`` -- the default ``MODEL_ROOT`` in the shell helpers

Each root is tried as a plain directory (``<root>/Qwen3-4B``) *and* as a
Hugging Face hub cache (``<root>/models--Qwen--Qwen3-4B/snapshots/<rev>``),
because the cluster's long-standing copy lives in the latter layout --
``/cluster/scratch/users/xuzhihua/cache/hub``, the same place
``scripts/ego2robot/42_inpaint_flux2.py`` reads.  ``$HF_HUB_CACHE`` and
``$HF_HOME/hub`` are searched too, and that default is included even when
neither is set, since the eval worker's environment carries neither.

A candidate counts as a hit only if the directory holds a ``config.json``: a
bare directory of the right name would otherwise be resolved and then fail
deep inside ``from_pretrained``.
"""
from __future__ import annotations

import os
from pathlib import Path

from .logging_config import get_logger

logger = get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Where this cluster has kept its hub cache since before any of this code
#: existed.  Hardcoded deliberately: the RoboTwin eval worker's environment is
#: an explicit whitelist that carries no HF_* variable, so there is nothing
#: else to read it from.
_DEFAULT_HUB_CACHE = Path("/cluster/scratch/users/xuzhihua/cache/hub")


def _hub_snapshot(hub_root: Path, spec: str) -> Path | None:
    """``<hub_root>/models--Qwen--Qwen3-4B/snapshots/<rev>`` for ``Qwen/Qwen3-4B``.

    When several revisions are cached, prefer the one `refs/main` names; fall
    back to sorted order (what `42_inpaint_flux2.qwen3_local` does) so the
    choice is at least deterministic rather than filesystem-order.
    """
    repo = hub_root / ("models--" + str(spec).replace("/", "--"))
    snapshots = repo / "snapshots"
    if not snapshots.is_dir():
        return None
    ref = repo / "refs" / "main"
    if ref.is_file():
        try:
            cand = snapshots / ref.read_text(encoding="utf-8").strip()
            if (cand / "config.json").is_file():
                return cand
        except OSError:
            pass
    for cand in sorted(p for p in snapshots.iterdir() if p.is_dir()):
        if (cand / "config.json").is_file():
            return cand
    return None


def _candidate_roots(near: str | os.PathLike[str] | None = None) -> list[Path]:
    roots: list[Path] = []

    def add(p: str | os.PathLike[str] | None) -> None:
        if not p:
            return
        path = Path(str(p)).expanduser()
        if path not in roots:
            roots.append(path)

    def add_ancestors(p: str | os.PathLike[str] | None) -> None:
        if not p:
            return
        try:
            resolved = Path(str(p)).expanduser().resolve()
        except OSError:
            return
        for parent in resolved.parents:
            add(parent)

    for var in ("IMAGEWAM_MODEL_ROOT", "MODEL_ROOT"):
        for part in str(os.environ.get(var, "")).split(os.pathsep):
            add(part.strip())
    add_ancestors(near)
    add_ancestors(os.environ.get("FLUX2_MODEL_PATH"))
    add(_REPO_ROOT / "checkpoints")
    return roots


def _hub_roots() -> list[Path]:
    roots: list[Path] = []

    def add(p: str | os.PathLike[str] | None) -> None:
        if not p:
            return
        path = Path(str(p)).expanduser()
        if path not in roots:
            roots.append(path)

    add(os.environ.get("HF_HUB_CACHE"))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        add(Path(hf_home) / "hub")
    # A models root may itself contain a hub cache, e.g. <root>/hub.
    for root in _candidate_roots():
        add(root / "hub")
    # The hardcoded cluster default goes LAST: anything the caller actually
    # named should beat a path baked into this file.
    add(_DEFAULT_HUB_CACHE)
    return roots


def resolve_model_spec(spec: str, *, near: str | os.PathLike[str] | None = None) -> str:
    """Return a local directory holding `spec`'s weights, or `spec` unchanged.

    `spec` may already be a local path, in which case it is returned as-is
    (validated only in that it exists).  `near` is any path known to sit inside
    the models tree -- its ancestors are searched, which is how callers that
    have no environment to read still find the snapshot.
    """
    spec = str(spec)
    as_path = Path(spec).expanduser()
    if as_path.is_dir():
        return str(as_path)
    name = as_path.name
    if not name:
        return spec
    roots = _candidate_roots(near)
    for root in roots:
        cand = root / name
        if (cand / "config.json").is_file():
            logger.info("resolved model spec %s -> local dir %s", spec, cand)
            return str(cand)
    hub_roots = _hub_roots()
    for hub_root in hub_roots:
        cand = _hub_snapshot(hub_root, spec)
        if cand is not None:
            logger.info("resolved model spec %s -> hub snapshot %s", spec, cand)
            return str(cand)
    logger.info("model spec %s left as-is (no local copy under %d dirs / %d hub caches)",
                spec, len(roots), len(hub_roots))
    return spec
