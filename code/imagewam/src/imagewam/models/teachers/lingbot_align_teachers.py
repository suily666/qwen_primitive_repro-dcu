"""LingBot-VLA 2.0's frozen align teachers, run ONLINE in the training step.

Same models, checkpoints and preprocessing as lingbot-vla-v2
(`vision_models/module_utils.py`: `build_depth_model` / `get_depth_target`,
`build_video_model` / `get_video_target`; configs/vla/robotwin/robotwin.yaml):

* depth: MoGe-2 ViT-B normal predicts metric depth from the 224x224 RGB, then
  LingBot-Depth's MDM `infer_feat(rgb, depth)` gives [B, 256, 1024] features
  (16x16 grid), for the current AND the future frame.
* video: the "lumos" DINOv3 ViT-L/16 video teacher on [current, current
  (warm-up copy), future] at 256x256, ImageNet-normalised, last block normed
  patch tokens: future = last frame, current = index 1. [B, 256, 1024] each.

Input: `rgb` [B, 2, 3, 224, 224] uint8-valued (current, future), the AUGMENTED
head view the student saw; `fps` [B] the clip's effective frame rate (LingBot
passes data_fps / (chunk - 1); here data_fps / (frames to the element end)).

Hold an instance BESIDE the policy (plain attribute): no gradients, never in
the optimiser or a checkpoint. The lingbot package's own `__init__` chain
imports its whole model zoo (and GPU-probing kernels); it is bypassed by
registering bare namespace modules for the parents of `dino_video`.
"""
from __future__ import annotations

import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

LINGBOT_ROOT = "/cluster/scratch/users/xuzhihua/code/lingbot-vla-v2"
MODELS = "/cluster/scratch/users/xuzhihua/models"
DEFAULTS = {
    "moge_path": MODELS + "/moge-2-vitb-normal/model.pt",
    "morgbd_path": MODELS + "/lingbot-vla-v2-6b/depth/model.pt",
    "video_ckpt": MODELS + "/lingbot-vla-v2-6b/dino_video/teacher_step_10000.pth",
    "video_config": MODELS + "/lingbot-vla-v2-6b/dino_video/config.yaml",
}
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _lingbot_imports(root: str = LINGBOT_ROOT):
    vm = os.path.join(root, "lingbotvla", "models", "vla", "vision_models")
    tp = os.path.join(root, "third_party")       # utils3d (MoGe), as lingbot's launcher
    if tp not in sys.path:
        sys.path.append(tp)
    for d in (os.path.join(vm, "lingbot-depth"), os.path.join(vm, "MoGe")):
        if d not in sys.path:
            sys.path.insert(0, d)
    # namespace stand-ins: `lingbotvla.models.__init__` imports the model zoo
    for name, path in (("lingbotvla", "lingbotvla"), ("lingbotvla.models", "lingbotvla/models"),
                       ("lingbotvla.models.vla", "lingbotvla/models/vla"),
                       ("lingbotvla.models.vla.vision_models",
                        "lingbotvla/models/vla/vision_models")):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [os.path.join(root, path)]
            sys.modules[name] = m
    from mdm.model.v2 import MDMModel
    from moge.model.v2 import MoGeModel
    from lingbotvla.models.vla.vision_models.dino_video import DinoVideoTeacher
    return MoGeModel, MDMModel, DinoVideoTeacher


class LingbotAlignTeachers(nn.Module):
    def __init__(self, device="cuda", log=print, **paths):
        super().__init__()
        p = dict(DEFAULTS, **{k: v for k, v in paths.items() if v})
        MoGeModel, MDMModel, DinoVideoTeacher = _lingbot_imports()
        self.dev = torch.device(device)
        moge = MoGeModel.from_pretrained(p["moge_path"])
        mdm = MDMModel.from_pretrained(p["morgbd_path"])
        for m in (moge, mdm):
            for q in m.parameters():
                q.requires_grad = False
            m.to(self.dev).eval()
        video = DinoVideoTeacher(ckpt_path=p["video_ckpt"], config_path=p["video_config"],
                                 attention_mode="flex_block_causal", input_size=256,
                                 n_blocks=1, device=self.dev, cls_pool="last",
                                 effective_fps=1.0).build()
        # plain attributes: never parameters of anything trainable
        object.__setattr__(self, "moge", moge)
        object.__setattr__(self, "mdm", mdm)
        object.__setattr__(self, "video", video)
        log("[align] teachers: MoGe-2 %s + MDM %s + DINO-video %s"
            % (p["moge_path"], p["morgbd_path"], p["video_ckpt"]))

    @torch.no_grad()
    def _depth(self, rgb255):
        """[N, 3, 224, 224] in [0, 255] -> [N, 256, 1024] (get_depth_target)."""
        x = rgb255.float() / 255.0
        out = self.moge.infer(x, resolution_level=3, num_tokens=256, apply_mask=False)
        d = out["depth"]
        if d.dim() == 2:                     # LingBot's .squeeze() at N == 1
            d = d[None]
        d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
        feat, _ = self.mdm.infer_feat(x, d, depth_down_scale=1, resolution_level=3,
                                      num_tokens=256, enable_depth_mask=False)
        feat = feat.permute(0, 2, 3, 1)
        return feat.reshape(feat.shape[0], -1, feat.shape[-1]).float()

    @torch.no_grad()
    def _video(self, cur255, fut255, fps):
        """-> (future, current) [B, 256, 1024] (get_video_target, warm-up frame on)."""
        mean = torch.tensor(_MEAN, device=cur255.device).view(1, 3, 1, 1)
        std = torch.tensor(_STD, device=cur255.device).view(1, 3, 1, 1)

        def prep(x):
            x = F.interpolate(x.float() / 255.0, size=(256, 256), mode="bilinear",
                              align_corners=False)
            return (x - mean) / std

        c, f = prep(cur255), prep(fut255)
        video = torch.stack([c.clone(), c, f], dim=2).contiguous()     # [B, 3, T, H, W]
        fut, cur = self.video.get_future_feature(video, return_current=True,
                                                 current_index=1, fps=fps)
        return fut.float(), cur.float()

    @torch.no_grad()
    def targets(self, rgb, fps):
        """`rgb` [B, 2, 3, 224, 224] (0..255), `fps` [B] -> dict of [B, 256, 1024]."""
        if rgb.dim() != 5 or rgb.shape[1] != 2:
            raise ValueError("align teachers want [B, 2 (current, future), 3, H, W], got %s"
                             % (tuple(rgb.shape),))
        rgb = rgb.to(self.dev)
        B = rgb.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            d = self._depth(rgb.reshape(B * 2, *rgb.shape[2:]))
            fv, cv = self._video(rgb[:, 0], rgb[:, 1], fps.to(self.dev).float())
        d = d.view(B, 2, *d.shape[1:])
        # MoGe / MDM run under torch.inference_mode(): their outputs are
        # inference tensors, which autograd refuses to save even as constant
        # targets. A clone made OUTSIDE inference mode is an ordinary tensor.
        return {"depth": d[:, 0].clone(), "future_depth": d[:, 1].clone(),
                "current_video": cv.clone(), "future_video": fv.clone()}
