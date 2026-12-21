from __future__ import annotations

import os
import sys
from pathlib import Path

from imagewam.utils.logging_config import get_logger

logger = get_logger(__name__)


def ensure_sensenova_u1_importable(sensenova_u1_src_path: str | os.PathLike | None = None) -> Path:
    """Expose the SenseNova-U1 source tree so ``import sensenova_u1`` works.

    Importing the top-level package registers the NEO-Unify AutoClasses
    (``NEOChatConfig`` / ``NEOChatModel`` / ...), which is required before
    ``AutoModel.from_pretrained`` can load a SenseNova-U1 checkpoint.

    Candidate locations, in priority order:
      1. ``sensenova_u1_src_path`` argument (itself, or its ``src/`` child);
      2. ``SENSENOVA_U1_SRC`` environment variable (itself, or its ``src/`` child);
      3. ``<repo_root>/../SenseNova-U1`` (itself, or its ``src/`` child).

    Returns the directory that was inserted into ``sys.path``.
    """
    repo_root = Path(__file__).resolve().parents[4]

    candidates: list[Path] = []

    def _add_with_src_child(path: str | os.PathLike | None) -> None:
        if not path:
            return
        base = Path(path).expanduser()
        candidates.append(base / "src")
        candidates.append(base)

    _add_with_src_child(sensenova_u1_src_path)
    _add_with_src_child(os.environ.get("SENSENOVA_U1_SRC"))
    _add_with_src_child(repo_root.parent / "SenseNova-U1")

    for candidate in candidates:
        if (candidate / "sensenova_u1" / "__init__.py").is_file():
            resolved = candidate.resolve()
            if str(resolved) not in sys.path:
                sys.path.insert(0, str(resolved))
            break
    else:
        searched = ", ".join(str(c) for c in candidates)
        raise ImportError(
            "Could not locate the `sensenova_u1` package. Pass "
            "`sensenova_u1_src_path` or set SENSENOVA_U1_SRC to the "
            "SenseNova-U1 source tree. Searched: " + searched
        )

    import sensenova_u1  # noqa: F401  (triggers AutoClass registration)

    logger.info("sensenova_u1 imported from %s", resolved)
    return resolved
