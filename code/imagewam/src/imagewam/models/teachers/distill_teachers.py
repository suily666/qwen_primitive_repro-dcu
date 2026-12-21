"""Frozen VGGT-Omega + DINOv3 teachers, run ONLINE inside the training step.

Measured on an A100-80GB (jobs 4576 / 4579), head view only, 4 samples/rank:
VGGT ~35 ms and 4.58 GB of fp32 weights, DINOv3 ~30 ms and 0.61 GB -- about
6% on top of a 1.04 s policy step.  That is cheap enough that caching the
targets to disk buys nothing, and it avoids the thing caching would cost
here: the student sees a photometrically augmented image (p=0.5) while a
cache would hold the teacher's view of the UNaugmented one, so every
augmented sample would be supervised against a target for a different
picture.  Online, teacher and student see the same pixels by construction.

Two things in here are measurements, not conventions, and changing either
needs a new measurement:

* VGGT-Omega must stay fp32.  Its `forward` runs the aggregator under
  `torch.autocast(bfloat16)` and then the camera/dense heads under
  `torch.autocast(enabled=False)`; casting the module to bf16 puts bf16
  parameters inside that fp32 context and `camera_head.token_norm` dies with
  "expected scalar type Float but found BFloat16" (job 4573).
* The confidence mask is a per-frame QUANTILE.  On RoboTwin renders VGGT's
  confidence sits almost entirely at ~1.0 (median 1.018, 100% above 1.0 and
  0% above 2.0), so the paper's fixed tau keeps every token or none.
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

#: ImageNet statistics, which is what DINOv3's preprocessor_config specifies.
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class DistillTeachers(nn.Module):
    """Frozen teachers producing `(sem, depth, mask)` on the policy's grid.

    Hold an instance BESIDE the policy, never as a submodule of it: these
    carry no gradients, must not reach the optimiser, and must not enter a
    checkpoint.
    """

    def __init__(self, vggt_ckpt: str, dino_dir: str, vggt_src: str,
                 grid_hw=(15, 20), vggt_res: int = 256, sem_dim: int = 64,
                 conf_keep: float = 0.7, device="cuda", log=print,
                 recipe: str = "gw", align_pe: bool = True):
        super().__init__()
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.vggt_res = int(vggt_res)
        self.sem_dim = int(sem_dim)
        self.conf_keep = float(conf_keep)
        self.dev = torch.device(device)
        if recipe not in ("gw", "sf"):
            raise ValueError("unknown distillation recipe %r" % recipe)
        self.recipe = recipe
        self.align_pe = bool(align_pe)

        if vggt_src and vggt_src not in sys.path:
            sys.path.insert(0, vggt_src)
        from vggt_omega.models import VGGTOmega

        # The sf recipe reads the AGGREGATOR's tokens and nothing else, so its
        # heads are not built: no camera/depth compute per step, and none of
        # the fp32-context head machinery the gw path has to respect.
        heads = recipe == "gw"
        self.vggt = VGGTOmega(enable_camera=heads, enable_depth=heads).to(self.dev).eval()
        res = self.vggt.load_state_dict(
            torch.load(vggt_ckpt, map_location="cpu"), strict=False)
        if getattr(res, "missing_keys", None):
            log("[teachers] VGGT: %d missing keys (heads this build does not "
                "enable), e.g. %s" % (len(res.missing_keys), res.missing_keys[:3]))
        # fp32 on purpose -- see the module docstring.
        for p in self.vggt.parameters():
            p.requires_grad_(False)

        if recipe == "sf":
            # No semantic teacher and no PCA: the target is VGGT's own token.
            # `proj` stays None so the trainer's checkpoint blob (which saves
            # the gw projection) has nothing to save, and `_proj_ready` is
            # True so the PCA-fit block is skipped.
            self.dino = None
            self.dino_dim = 0
            self.proj = self.proj_mean = None
            self._proj_ready = True
            return

        from transformers import AutoModel

        # bf16, unlike VGGT. DINOv3 is a plain ViT with no internal fp32-only
        # head, so nothing here has the context-mismatch problem that forces
        # VGGT to stay fp32 -- and the difference is not small: measured on an
        # A100 at 4 frames of 480x640, fp32 is 215 ms against 33 ms in bf16
        # (job 4592), which is the whole gap between a 25% and an 8% step
        # surcharge. The features are cast back to fp32 before the PCA matmul.
        self.dino = AutoModel.from_pretrained(
            dino_dir, dtype=torch.bfloat16).to(self.dev).eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)
        self.dino_dim = int(self.dino.config.hidden_size)

        # Created ON `self.dev`, not on the CPU and moved later: this module is
        # never `.to(device)`d as a whole -- the two teachers are placed
        # individually above, and nothing else here would have moved these.
        # Left on the CPU they raise "Expected all tensors to be on the same
        # device" on the first normalisation (job 4588).
        self.register_buffer("_mean", torch.tensor(_MEAN, device=self.dev).view(1, 3, 1, 1))
        self.register_buffer("_std", torch.tensor(_STD, device=self.dev).view(1, 3, 1, 1))
        #: dino_dim -> sem_dim projection.  Fit once by `fit_projection` and
        #: then FROZEN into the checkpoint: two runs whose projections differ
        #: are not comparable, and refitting per run hides that difference.
        self.register_buffer("proj", torch.zeros(self.sem_dim, self.dino_dim,
                                                 device=self.dev))
        self.register_buffer("proj_mean", torch.zeros(self.dino_dim, device=self.dev))
        self._proj_ready = False

    # -- Spatial Forcing target ----------------------------------------------
    @torch.no_grad()
    def align_targets(self, views01, grids):
        """`views01` [B, V, 3, H, W] in [0, 1] -> [B, sum_v gh_v*gw_v, 2048].

        All V cameras go through VGGT-Omega TOGETHER, as one multi-view set,
        which is Spatial Forcing's recipe and the reason to use a multi-view
        geometry model at all -- so they must share one input size. Each view
        is resized to (gh*16, gw*16) of `grid_hw` (the HEAD grid: 240x320 for
        a 480x640 camera, aspect kept, close to the 256^2 the released
        checkpoint was trained at), where VGGT's 16-px patch grid IS the head
        view's merged token grid, cell for cell. Every view's feature map is
        then area-pooled onto that view's OWN student grid (`grids`, from the
        prompt): identity for the head, 15x20 -> 8x10 for RoboTwin's wrists,
        which are decoded at 256x320. Concatenated view after view, the same
        order `align_predict` returns.

        The target is the LAST aggregator layer's patch tokens (frame and global
        halves concatenated, 2048-d), parameter-free LayerNormed, plus a fixed
        2D sin-cos position embedding when `align_pe`. The LayerNorm is ours,
        not the paper's: eq. 3 adds E to the raw feature and does not say at
        what scale, and cosine alignment of `f + E` depends entirely on the
        ratio -- with unit-RMS features and an embedding of RMS ~0.7 the two
        are comparable, instead of one silently swamping the other.
        """
        B, V, C, H, W = views01.shape
        if V != len(grids):
            raise ValueError("%d views for %d student grids" % (V, len(grids)))
        gh, gw = self.grid_hw
        x = views01.to(self.dev, torch.float32)
        if (H, W) != (gh * 16, gw * 16):
            x = F.interpolate(x.reshape(B * V, C, H, W), size=(gh * 16, gw * 16),
                              mode="area").reshape(B, V, C, gh * 16, gw * 16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs, start = self.vggt.aggregator(x)
        tok = outs[-1]
        if tok is None:
            raise RuntimeError("VGGT-Omega did not cache its last aggregator layer")
        f = tok[:, :, int(start):].float()                      # [B, V, P, 2048]
        if f.shape[2] != gh * gw:
            raise RuntimeError("VGGT returned %d patch tokens per view for a %dx%d grid"
                               % (f.shape[2], gh, gw))
        D = f.shape[-1]
        out = []
        for v, (vh, vw) in enumerate(grids):
            fv = f[:, v]                                         # [B, gh*gw, D]
            if (vh, vw) != (gh, gw):
                fv = F.adaptive_avg_pool2d(
                    fv.transpose(1, 2).reshape(B, D, gh, gw), (vh, vw))
                fv = fv.reshape(B, D, vh * vw).transpose(1, 2)
            fv = F.layer_norm(fv, (D,))
            if self.align_pe:
                fv = fv + sincos_2d(vh, vw, D, fv.device).to(fv.dtype)
            out.append(fv)
        return torch.cat(out, dim=1)

    # -- teacher forwards ----------------------------------------------------
    @torch.no_grad()
    def _vggt_depth(self, rgb01):
        """`rgb01` [B, 3, H, W] in [0, 1] -> depth, confidence on `grid_hw`."""
        x = F.interpolate(rgb01.to(self.dev, torch.float32),
                          size=(self.vggt_res, self.vggt_res), mode="area")
        out = self.vggt(x[:, None])                     # [B, S=1, 3, R, R]
        d = out["depth"][:, 0, :, :, 0]                 # [B, R, R]
        c = out["depth_conf"][:, 0]                     # [B, R, R]
        d = F.adaptive_avg_pool2d(d[:, None].float(), self.grid_hw)[:, 0]
        c = F.adaptive_avg_pool2d(c[:, None].float(), self.grid_hw)[:, 0]
        return d, c

    @torch.no_grad()
    def _dino_sem(self, rgb01):
        """`rgb01` [B, 3, H, W] in [0, 1] -> [B, gh, gw, dino_dim]."""
        b, _, h, w = rgb01.shape
        h16, w16 = (h // 16) * 16, (w // 16) * 16
        x = rgb01 if (h16, w16) == (h, w) else F.interpolate(
            rgb01, size=(h16, w16), mode="area")
        # Normalise in fp32 (the statistics are small numbers and bf16 has ~3
        # decimal digits), then hand the ViT its own dtype.
        x = (x.to(self.dev, torch.float32) - self._mean) / self._std
        hs = self.dino(pixel_values=x.to(self.dino.dtype)).last_hidden_state
        gh, gw = h16 // 16, w16 // 16
        # DINOv3 prepends a CLS token AND register tokens, and how many varies
        # by checkpoint -- derived from the shape rather than assumed.
        n_special = hs.shape[1] - gh * gw
        if n_special < 0:
            raise RuntimeError("DINOv3 returned %d tokens for a %dx%d patch grid"
                               % (hs.shape[1], gh, gw))
        f = hs[:, n_special:].reshape(b, gh, gw, -1).float()
        f = F.adaptive_avg_pool2d(f.permute(0, 3, 1, 2), self.grid_hw)
        return f.permute(0, 2, 3, 1)

    # -- projection ----------------------------------------------------------
    @torch.no_grad()
    def fit_projection(self, frame_batches, log=print):
        """PCA the teacher's features down to `sem_dim`, once.

        `frame_batches` yields [B, 3, H, W] in [0, 1].  64 components retained
        97.7% of the variance on a single frame (job 4579), but one frame
        supplies only 300 patches -- fewer samples than dimensions -- so that
        figure is an upper bound and this has to see many frames.
        """
        chunks = []
        for rgb in frame_batches:
            chunks.append(self._dino_sem(rgb).reshape(-1, self.dino_dim).float().cpu())
        x = torch.cat(chunks, 0)
        if x.shape[0] < self.dino_dim:
            raise ValueError(
                "fit_projection saw %d patches for a %d-dim PCA: the projection "
                "would be rank-deficient, and silently so. Feed more frames."
                % (x.shape[0], self.dino_dim))
        mu = x.mean(0)
        _, s, vt = torch.linalg.svd(x - mu, full_matrices=False)
        var = s ** 2
        kept = float(var[:self.sem_dim].sum() / var.sum())
        self.proj.copy_(vt[:self.sem_dim].to(self.proj.device, self.proj.dtype))
        self.proj_mean.copy_(mu.to(self.proj_mean.device, self.proj_mean.dtype))
        self._proj_ready = True
        log("[teachers] PCA %d -> %d over %d patches: %.1f%% variance retained"
            % (self.dino_dim, self.sem_dim, x.shape[0], 100 * kept))
        return kept

    def load_projection(self, proj, proj_mean):
        self.proj.copy_(proj.to(self.proj.device, self.proj.dtype))
        self.proj_mean.copy_(proj_mean.to(self.proj_mean.device, self.proj_mean.dtype))
        self._proj_ready = True

    # -- what the trainer calls ---------------------------------------------
    @torch.no_grad()
    def targets(self, head_rgb01):
        """`head_rgb01` [B, 3, H, W] in [0, 1] -- the SAME tensor the student saw.

        Returns sem [B, gh, gw, sem_dim], depth [B, gh, gw], mask [B, gh, gw].
        """
        if not self._proj_ready:
            raise RuntimeError(
                "fit_projection() or load_projection() must run before targets(): "
                "an unfit projection is all zeros, which makes every cosine "
                "distance identical and the loss look perfectly flat")
        sem = self._dino_sem(head_rgb01)
        sem = (sem - self.proj_mean) @ self.proj.T
        depth, conf = self._vggt_depth(head_rgb01)
        # per-frame quantile, NOT a fixed threshold -- see the module docstring
        b = conf.shape[0]
        flat = conf.reshape(b, -1)
        thr = torch.quantile(flat, 1.0 - self.conf_keep, dim=1, keepdim=True)
        mask = (flat >= thr).reshape_as(conf)
        return sem, depth, mask


def sincos_2d(gh: int, gw: int, dim: int, device=None) -> torch.Tensor:
    """Fixed 2D sin-cos embedding, [gh*gw, dim], row-major like the token grid.

    Half the channels encode the row, half the column, each as the standard
    1D transformer embedding. Fixed rather than learned: a learned embedding
    on the TARGET side would be a free parameter the student could match
    trivially.
    """
    if dim % 4:
        raise ValueError("sincos_2d needs dim divisible by 4, got %d" % dim)
    q = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(q, device=device, dtype=torch.float32) / q))
    ys, xs = torch.meshgrid(torch.arange(gh, device=device, dtype=torch.float32),
                            torch.arange(gw, device=device, dtype=torch.float32),
                            indexing="ij")
    oy = ys.reshape(-1, 1) * omega
    ox = xs.reshape(-1, 1) * omega
    return torch.cat([oy.sin(), oy.cos(), ox.sin(), ox.cos()], dim=1)


def align_loss(pred, target):
    """Spatial Forcing's L_align: mean over tokens of (1 - cosine).

    The paper writes -mean(cos); 1 - cos has the same gradient and reads as a
    distance (0 = aligned, 1 = orthogonal). No mask: the paper supervises every
    visual token.
    """
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float(), dim=-1)
    return (1.0 - (p * t).sum(-1)).mean()


def distill_losses(sem_hat, depth_hat, sem_t, depth_t, mask):
    """Masked cosine distance on semantics, masked L1 on RAW METRIC depth.

    The depth target is NOT normalised.  That is the paper's own recipe -- it
    says only that the loss "aligns D-hat with D using an l1 loss" and
    mentions no normalisation -- and it corrects an earlier version here.

    That version standardised PER FRAME, on the reasoning that VGGT's metric
    scale moves with the scene so the gradient should chase structure rather
    than camera distance.  The reasoning was wrong in a way worth recording:
    a per-frame standardisation removes exactly the cross-frame scale a
    geometry teacher exists to supply, and it disagreed with this repo's own
    convention as well -- `DepthTower.standardise` uses a GLOBAL mean and std
    fit once over the training set, which fixes the units while keeping frames
    comparable.  Raw metres keeps all of it and matches the paper.
    """
    b = mask.shape[0]
    m = mask.reshape(b, -1).float()
    n = m.sum(dim=1).clamp(min=1)

    s_hat = F.normalize(sem_hat.reshape(b, m.shape[1], -1).float(), dim=-1)
    s_t = F.normalize(sem_t.reshape(b, m.shape[1], -1).float(), dim=-1)
    cos = 1.0 - (s_hat * s_t).sum(-1)
    l_sem = ((cos * m).sum(1) / n).mean()

    d_hat = depth_hat.reshape(b, -1).float()
    d_t = depth_t.reshape(b, -1).float()
    l_depth = (((d_hat - d_t).abs() * m).sum(1) / n).mean()
    return l_sem, l_depth
