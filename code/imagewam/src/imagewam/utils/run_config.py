"""One JSON file per run, recording what it actually trained with.

The standalone trainers (`scripts/action_space/12_train_primitive_ddp.py`,
`08_train_primitive.py`) call `dump_run_config` at startup and write
`<--out>/config.json`. The checkpoint already stores `vars(args)` -- but
reading that means loading a ~5 GB blob, so in practice nobody does, and the
question "which settings produced this run?" gets answered from slurm logs and
memory instead. Which is how a run ends up being compared against a
configuration it never used.

The dump is deliberately broader than `vars(args)`: the args are only half of
what a run is. `PrimitiveSpec.n_lookahead` / `n_history` / `frame_hw`, for
instance, are dataclass defaults that no argparse flag can move, so they never
appear in `argv` at all and are invisible to anyone reconstructing a run from
the command line. Same for the resolved dataset sizes, the depth holdout, and
the LR groups.

Never raises: a training run must not die because a log file could not be
written, and every caller is a script whose real job is the training loop.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
import platform
import socket
import subprocess
import sys


def _jsonable(obj):
    """Anything -> something `json.dumps` accepts, without losing the value.

    Reproducibility data comes from six different libraries; the alternative to
    this function is a `default=` that stringifies unknown types, which would
    quietly turn a tuple of camera geometry into the string "(480, 640)".
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if hasattr(obj, "item"):            # numpy / torch scalars
        try:
            return _jsonable(obj.item())
        except Exception:
            pass
    if hasattr(obj, "tolist"):          # numpy arrays, torch tensors
        try:
            return _jsonable(obj.tolist())
        except Exception:
            pass
    if hasattr(obj, "__fspath__"):
        return os.fspath(obj)
    return repr(obj)


def git_state(repo_root: str | None = None) -> dict:
    """{'commit': ..., 'dirty': [files] | None}. Best effort.

    'dirty' lists the paths `git status --porcelain` reports, because a run
    off a dirty tree is not reproducible from the commit alone -- and in this
    repo that is the normal case, not the exception.
    """
    root = repo_root or os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    out: dict = {"commit": None, "dirty": None, "root": root}
    try:
        cp = dict(cwd=root, capture_output=True, text=True, timeout=10)
        out["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], **cp).stdout.strip() or None
        st = subprocess.run(["git", "status", "--porcelain"], **cp).stdout.splitlines()
        out["dirty"] = sorted(l[3:].strip() for l in st if l.strip())[:100] or None
    except Exception:
        pass
    return out


def environment() -> dict:
    """The host and library versions a run happened under."""
    env = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
        "slurm_procid": os.environ.get("SLURM_PROCID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    # huggingface_hub and tokenizers are here because transformers 5 REQUIRES
    # huggingface_hub >= 1.0, and that upgrade reaches accelerate, peft and
    # timm as well -- so "which transformers" is not the whole story when a run
    # behaves differently, and the hub version is the one nobody thinks to ask.
    for mod in ("torch", "transformers", "huggingface_hub", "tokenizers",
                "accelerate", "deepspeed"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            pass
    return env


def dump_run_config(out_dir: str, args=None, extra: dict | None = None, *,
                    name: str = "config.json", logger=None) -> str | None:
    """Write `<out_dir>/config.json`; return its path, or None on failure.

    `args` is an argparse namespace (or any mapping), `extra` anything else the
    caller resolved -- dataset sizes, LR groups, the effective `PrimitiveSpec`,
    the depth split. Written atomically, and skipped silently when the
    directory cannot be created.
    """
    log = logger or (lambda *a: None)
    try:
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            "written_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "argv": list(sys.argv),
            "cwd": os.getcwd(),
            "args": _jsonable(vars(args) if hasattr(args, "__dict__") else args),
            "environment": environment(),
            "git": git_state(),
        }
        if extra:
            payload.update({k: _jsonable(v) for k, v in extra.items()})
        path = os.path.join(out_dir, name)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
        log("[config] wrote %s" % path)
        return path
    except Exception as e:                                  # never fatal
        log("[config] could not write %s/config.json: %s" % (out_dir, e))
        return None
