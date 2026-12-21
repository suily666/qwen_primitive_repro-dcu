"""C2R samples for the VGGT-WAM stack, read straight out of RobotTwin2.0-Depth clean_50.

Plan doc: docs/vggt_backbone_flux3_reverse_distill_plan_20261020_zh.md (§2.2, §4.4, §5).

ONE source for everything (user decision 10-20): RGB, depth, joint actions, camera
intrinsics/extrinsics and instructions all come from the same HDF5 frame, so nothing is
joined across datasets (the LeRobot export <-> HDF5 frame join matched 1.4%).

What each sample reproduces from run 5484's `RobotVideoDataset` (so the arms stay
comparable to it), and how:

* rows / actions: the LeRobot export's convention, measured in `robotwin_depth_source.py`
  -- rows r = 0..T-2, state[r] = joint_action/vector[r], action[r] = vector[r+1];
* the non-idle filter in LEGACY mode: sampling and every temporal offset walk the
  concatenated kept rows (`scripts/vggt_wam/build_hdf5_index.py`, same rule/thresholds);
* current frame = row t, future frame = t + 16 rows, actions t..t+15, proprio t..t+15,
  clamped at the episode end with `*_is_pad` (as LeRobot's delta timestamps);
* normalisation through the processor's own `LinearNormalizer` with the SAME stats file
  (`dataset_stats_c2r_clean50.json`), so the eval-side de/normalisation is unchanged;
* the prompt template (`DEFAULT_PROMPT`) and a 1% episode hold-out for val;
* the PatchWAM OFFICIAL c2r augmentation as `video_augmentation`, per camera at
  240x320 BEFORE the tile resize -- RobotTwin2.0-Depth frames are natively 240x320.

What is new:

* `video` canvas is 256 wide x 480 tall (plan §4.4, option 1): the 5484 canvas
  (head 256x192 over two 128x96 wrists) with the head-camera DEPTH tile (256x192) below.
  Future frame: gray relative depth (2/98 percentile affine, near = bright, invalid = 0,
  then [-1,1]); current frame: the depth tile is a constant (-1) -- inputs are RGB only.
* `vggt_views` [3, 3, 240, 320] in [0, 1]: the augmented current frame per camera,
  i.e. the same pixels the flux3 canvas was tiled from, at VGGT's run size.
* VGGT reconstruction targets of the current frame for all three cameras:
  `depth` (metres), `depth_valid`, `intrinsics` (OpenCV K), `extrinsics` (OpenCV
  world->camera 3x4) -- what `geo_recon_loss.GeoReconLoss` takes.
"""
from __future__ import annotations

import io
import json
import os
import random
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from imagewam.datasets.lerobot.robotwin_depth_dataset import _FileCache
from imagewam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
CAMERAS = ("head_camera", "left_camera", "right_camera")
HEAD_HW = (192, 256)
WRIST_HW = (96, 128)
DEPTH_TILE_HW = (192, 256)
RUN_HW = (240, 320)
DEPTH_COND_FILL = -1.0


def current_canvas(views01: torch.Tensor) -> torch.Tensor:
    """[B, 3 cams (head, left, right), 3, 240, 320] in [0,1] -> the CURRENT-frame canvas
    [B, 3, 480, 256] in [-1,1] (depth tile = DEPTH_COND_FILL) -- the t == 0 branch of
    __getitem__, batched; the VGGT-WAM deploy path builds the FLUX 3 condition from it."""
    head = F.interpolate(views01[:, 0], size=HEAD_HW, mode="bilinear", antialias=True, align_corners=False)
    wl = F.interpolate(views01[:, 1], size=WRIST_HW, mode="bilinear", antialias=True, align_corners=False)
    wr = F.interpolate(views01[:, 2], size=WRIST_HW, mode="bilinear", antialias=True, align_corners=False)
    rgb = torch.cat([head, torch.cat([wl, wr], dim=-1)], dim=-2) * 2.0 - 1.0
    dt = torch.full((rgb.shape[0], 3) + DEPTH_TILE_HW, DEPTH_COND_FILL, dtype=rgb.dtype, device=rgb.device)
    return torch.cat([rgb, dt], dim=-2)


def depth_to_gray(d_mm: np.ndarray, pct=(2.0, 98.0)) -> np.ndarray:
    """uint16 mm -> float [0,1], near bright; invalid (0) -> 0. Per-frame affine."""
    d = d_mm.astype(np.float32) / 1000.0
    valid = d > 0
    if not valid.any():
        return np.zeros_like(d)
    lo, hi = np.percentile(d[valid], list(pct))
    g = 1.0 - np.clip((d - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    g[~valid] = 0.0
    return g


class RoboTwinDepthC2RDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        index_path: str,
        processor,
        pretrained_norm_stats: str,
        is_training_set: bool = True,
        video_augmentation=None,
        action_horizon: int = 16,
        future_offset: int = 16,
        val_every: int = 100,
        instruction_split: str = "seen",
        file_cache: int = 16,
        max_episodes: Optional[int] = None,
        shape_meta=None,          # config-only: read by the processor's interpolations
        num_frames=None,          # config-only: idem
    ):
        del shape_meta, num_frames
        with open(index_path) as f:
            idx = json.load(f)
        if idx.get("format") != "vggt_wam_hdf5_index_v1":
            raise ValueError("%s is not a vggt_wam_hdf5_index_v1 file" % index_path)
        self.root = idx["root"]
        self.is_training_set = bool(is_training_set)
        self.action_horizon = int(action_horizon)
        self.future_offset = int(future_offset)
        self.instruction_split = str(instruction_split)
        if self.instruction_split != "seen":
            # `unseen` is the held-out language split (robotwin_depth_source.py)
            raise ValueError("only the `seen` instruction pool may be trained on")
        self.video_augmentation = video_augmentation if self.is_training_set else None
        # 1% episode hold-out, as 5484 (val_set_proportion 0.01): every 100th episode id.
        eps = [e for e in idx["episodes"]
               if (int(e["id"]) % int(val_every) == 0) != self.is_training_set]
        if max_episodes is not None:
            eps = eps[:int(max_episodes)]
        self.episodes = eps
        self.kept, self.ep_of_kept, self.index = [], [], []
        for e in eps:
            rows = [r for s, t in e["keep"] for r in range(int(s), int(t))]
            if not rows:
                continue
            k = len(self.kept)
            self.kept.append(np.asarray(rows, dtype=np.int64))
            self.ep_of_kept.append(e)
            self.index.extend((k, p) for p in range(len(rows)))
        self._files = _FileCache(file_cache)
        self.processor = processor
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(pretrained_norm_stats))
        self.norm_stats_path = pretrained_norm_stats

    def __len__(self):
        return len(self.index)

    # ------------------------------------------------------------------ reads
    def _file(self, k):
        return self._files.get(os.path.join(self.root, self.ep_of_kept[k]["file"]))

    @staticmethod
    def _rgb(g, row):
        import cv2
        img = cv2.imdecode(np.frombuffer(g["rgb"][int(row)], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("JPEG decode failed")
        img = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
        if tuple(img.shape[-2:]) != RUN_HW:
            img = F.interpolate(img[None], size=RUN_HW, mode="bilinear", antialias=True,
                                align_corners=False)[0]
        return img

    def _instruction(self, k):
        e = self.ep_of_kept[k]
        path = os.path.join(self.root, os.path.dirname(os.path.dirname(e["file"])),
                            "instructions", "episode%d.json" % int(e["local"]))
        with open(path) as f:
            pool = json.load(f)[self.instruction_split]
        if not pool:
            raise RuntimeError("empty instruction pool: %s" % path)
        return random.choice(pool) if self.is_training_set else pool[0]

    # ------------------------------------------------------------------ sample
    def __getitem__(self, i):
        k, p = self.index[i]
        kept = self.kept[k]
        n = len(kept)
        h = self._file(k)
        vec = h["joint_action/vector"]

        fut_rank = p + self.future_offset
        rows_img = [int(kept[p]), int(kept[min(fut_rank, n - 1)])]
        image_is_pad = torch.tensor([False, fut_rank >= n])
        ranks = np.arange(p, p + self.action_horizon)
        pad = torch.from_numpy(ranks >= n)
        rows = kept[np.minimum(ranks, n - 1)]
        allv = np.asarray(vec[:], dtype=np.float32)
        action = torch.from_numpy(allv[rows + 1])               # action[r] = vector[r+1]
        state = torch.from_numpy(allv[rows])
        norm = self.processor.normalizer.forward(
            {"action": {"default": action.clone()}, "state": {"default": state.clone()}})
        action_n, state_n = norm["action"]["default"].float(), norm["state"]["default"].float()

        # frames [cam, T, C, H, W] in [0, 1] at 240x320
        video = torch.stack([torch.stack([self._rgb(h["observation/%s" % c], r) for r in rows_img])
                             for c in CAMERAS])
        if self.video_augmentation is not None:
            video = self.video_augmentation(video).clamp(0.0, 1.0)
        vggt_views = video[:, 0].contiguous()                     # [3, 3, 240, 320]

        canvases = []
        for t in range(2):
            head = F.interpolate(video[0, t][None], size=HEAD_HW, mode="bilinear",
                                 antialias=True, align_corners=False)[0]
            wl = F.interpolate(video[1, t][None], size=WRIST_HW, mode="bilinear",
                               antialias=True, align_corners=False)[0]
            wr = F.interpolate(video[2, t][None], size=WRIST_HW, mode="bilinear",
                               antialias=True, align_corners=False)[0]
            rgb = torch.cat([head, torch.cat([wl, wr], dim=-1)], dim=-2) * 2.0 - 1.0  # [3,288,256]
            if t == 0:
                dt = torch.full((3,) + DEPTH_TILE_HW, DEPTH_COND_FILL)
            else:
                g = depth_to_gray(h["observation/head_camera/depth"][rows_img[1]])
                g = F.interpolate(torch.from_numpy(g)[None, None], size=DEPTH_TILE_HW,
                                  mode="area")[0, 0]
                dt = (g * 2.0 - 1.0)[None].expand(3, -1, -1)
            canvases.append(torch.cat([rgb, dt], dim=-2))           # [3, 480, 256]
        canvas = torch.stack(canvases, dim=1)                       # [C, T, H, W]

        r0 = rows_img[0]
        depth = torch.stack([torch.from_numpy(
            h["observation/%s/depth" % c][r0].astype(np.float32) / 1000.0) for c in CAMERAS])
        K = torch.stack([torch.from_numpy(np.asarray(h["observation/%s/intrinsic_cv" % c][r0],
                                                     dtype=np.float32)) for c in CAMERAS])
        E = torch.stack([torch.from_numpy(np.asarray(h["observation/%s/extrinsic_cv" % c][r0],
                                                     dtype=np.float32)) for c in CAMERAS])
        instr = self._instruction(k)
        return {
            "video": canvas.float(),
            "vggt_views": vggt_views.float(),
            "depth": depth,
            "depth_valid": depth > 0,
            "intrinsics": K,
            "extrinsics": E,
            "action": action_n,
            "action_is_pad": pad,
            "proprio": state_n,
            "proprio_is_pad": pad.clone(),
            "image_is_pad": image_is_pad,
            "prompt": DEFAULT_PROMPT.format(task=instr),
            "instruction": instr,
            "episode_index": int(self.ep_of_kept[k]["id"]),
            "frame_index": int(r0),
        }
