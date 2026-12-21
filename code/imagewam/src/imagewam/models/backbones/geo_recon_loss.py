"""VGGT-Omega's OWN training loss on the current frame, for the trainable geo stream.

The arm: the geo stream's VGGT is unfrozen, and the camera + dense heads it was
released with keep being trained on the reconstruction objective it was trained
with, against the sim's ground truth for the exact frame the policy sees
(RobotTwin2.0-Depth clean_50 == our lerobot clean episodes, joint-for-joint;
`datasets/robotwin_recon_targets.py`). The action loss can then adapt the
aggregator without having to keep it geometric on its own.

"Its own" is literal: this imports `losses.loss.MultitaskLoss` from the released
training code (third_party/vggt-omega/training) and builds it from the `loss:`
section of its released `config/default.yaml`. Only `track` is dropped -- there
are no tracks in a single-timestep, three-camera sample. Nothing is
re-implemented, so the camera / depth (+conf, grad, normal) / point terms, the
global scene normalisation and the intrinsics warm-up are the released ones.
"""
from __future__ import annotations

import copy
import importlib
import os
import sys

import torch

#: depth-loss auxiliaries (grad/normal) run only on samples marked synthetic --
#: RoboTwin is a renderer, so every sample is.
_IS_SYNTHETIC = True


def _import_official(vggt_src: str):
    """-> (MultitaskLoss, unproject_depth_to_points_torch_batch, loss config dict)."""
    import yaml
    tdir = os.path.join(vggt_src, "training")
    if not os.path.isdir(tdir):
        raise FileNotFoundError("no VGGT-Omega training code at %s" % tdir)
    if vggt_src not in sys.path:
        sys.path.insert(0, vggt_src)
    # `losses` / `train_utils` are top-level packages in that tree; make sure the
    # ones we import are THOSE, not a same-named package elsewhere on the path.
    sys.path.insert(0, tdir)
    try:
        loss_mod = importlib.import_module("losses.loss")
        unproj = importlib.import_module("losses.unprojection")
    finally:
        sys.path.remove(tdir)
    for m in (loss_mod, unproj):
        if not os.path.abspath(m.__file__).startswith(os.path.abspath(tdir)):
            raise ImportError("imported %s from %s, not from %s" % (m.__name__, m.__file__, tdir))
    cfg = yaml.safe_load(open(os.path.join(tdir, "config", "default.yaml")))["loss"]
    cfg = copy.deepcopy(cfg)
    cfg.pop("_target_", None)
    cfg.pop("track", None)
    return loss_mod.MultitaskLoss, unproj.unproject_depth_to_points_torch_batch, cfg


class GeoReconLoss:
    """Callable, not an nn.Module: it holds no parameters (the heads it supervises
    live in `GeoEncoder.vggt`), and keeping it out of the module tree keeps it out
    of DDP/ZeRO bookkeeping."""

    #: what the trainer logs, short name -> key in the official loss dict
    LOG_KEYS = (("rc_cam", "loss_camera"), ("rc_dep", "loss_depth"),
                ("rc_pt", "loss_point"), ("rc_absrel", "abs_rel"), ("rc_d1", "d1"))

    def __init__(self, vggt_src: str, log=print, checkpoint: bool = False):
        #: recompute the loss's full-resolution intermediates (the normal and
        #: gradient terms build a dozen [B*V, H, W, 3] fp32 tensors) in the backward
        self.checkpoint = bool(checkpoint)
        cls, self._unproject, cfg = _import_official(vggt_src)
        self.cfg = cfg
        self.loss = cls(**copy.deepcopy(cfg))
        log("[recon] VGGT-Omega MultitaskLoss from the released config: normalize_gt=%s "
            "camera w%s depth w%s point w%s (track dropped), intrinsics warm-up %s"
            % (cfg.get("normalize_gt"), cfg["camera"]["weight"], cfg["depth"]["weight"],
               cfg["point"]["weight"], cfg.get("intrinsics_warmup_ratio")))

    def __call__(self, recon: dict, depth, valid, K, E, progress: float):
        """`recon` = GeoEncoder.last_recon; targets [B, V, H, W] metres / bool,
        K [B, V, 3, 3], E [B, V, 3, 4] (OpenCV world->camera). -> (total, logs)."""
        if recon is None:
            raise RuntimeError("the geo encoder produced no reconstruction outputs; it must "
                               "be built with heads=True and have run this step")
        images = recon["images"]
        B, V = images.shape[:2]
        if tuple(depth.shape) != (B, V) + tuple(images.shape[-2:]):
            raise ValueError("recon targets %s do not match the VGGT input %s"
                             % (tuple(depth.shape), tuple(images.shape)))
        with torch.autocast("cuda", enabled=False):
            depth = depth.float()
            valid = valid.bool() & (depth > 0)
            K, E = K.float(), E.float()
            batch = {
                "images": images.float(),
                "depths": depth,
                "point_masks": valid,
                "intrinsics": K,
                "extrinsics": E,
                "world_points": self._unproject(depth, E, K),
                "depth_train_mask": torch.ones(B, dtype=torch.bool, device=depth.device),
                "is_synthetic": torch.full((B,), _IS_SYNTHETIC, dtype=torch.bool,
                                           device=depth.device),
            }
            names = [k for _, k in self.LOG_KEYS]

            def run(pose_enc, d_pred, d_conf):
                b = dict(batch)
                preds = {"pose_enc_list": [pose_enc.float()], "depth": d_pred.float(),
                         "depth_conf": d_conf.float()}
                out = self.loss(preds, b, float(progress))
                vals = [out.get(k, 0.0) for k in names]
                vals = [v.detach().float() if torch.is_tensor(v)
                        else torch.tensor(float(v), device=depth.device) for v in vals]
                return (out["loss_objective"], b["valid_seq_mask"].float().mean().detach(),
                        *vals)

            args = (recon["pose_enc"], recon["depth"], recon["depth_conf"])
            if self.checkpoint and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                res = checkpoint(run, *args, use_reentrant=False)
            else:
                res = run(*args)
        total, valid_frac, vals = res[0], res[1], res[2:]
        logs = {short: v for (short, _), v in zip(self.LOG_KEYS, vals)}
        logs["rc_valid"] = valid_frac
        return total, logs
