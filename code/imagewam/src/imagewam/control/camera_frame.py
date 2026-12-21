"""Camera-frame action targets (docs/coordinate_frame_convention_20261008_zh.md section 8).

`PrimitiveSpec.target_frame = "cam"`: every METRIC quantity the policy sees or
predicts -- the waypoint slots, the proprio TCP pose, the latent-CoT `delta` --
is expressed in the head camera's frame at the observation moment instead of the
world frame. The camera's extrinsic is applied OUTSIDE the network, by the
dataset at training time and by the deploy adapter at inference, so a camera
that moves changes a known rigid transform rather than a mapping the weights
had to memorise. The executor never sees the camera frame: deploy converts the
decoded slots back to world before anything else reads them.

FRAME CONVENTION
----------------
SAPIEN's camera ENTITY frame, exactly `HeadCamera` in
scripts/action_space/05_camera_projection.py: +x forward along the optical axis,
+y LEFT, +z UP. `R_wc` has columns forward|left|up in world, and

    p_cam = R_wc^T (p_world - t_wc)
    u = cx - fx * y / x        v = cy - fy * z / x       (pixels, cx = W/2)

A rotation preserves distances and dot products, so waypoint errors in mm and
the executor's 6D-rotation guard read the same in either frame; the 6D rotation
(first two columns of R) transforms LINEARLY, half by half, so the conversion is
exact even on a non-orthonormal prediction.

CAMERA-ROTATION AUGMENTATION
----------------------------
Rotating a pinhole camera about its own centre maps the image by a homography
that does not depend on depth, so a rotated observation can be synthesised
EXACTLY from a recorded one. `CameraFrame.rotated(R)` is that camera; every
image-space quantity (head view, its recent frames, the anchor, the CoT boxes
and points) goes through `rotation_homography_norm(R)`, and every metric
quantity through the rotated camera's `world_to_cam()`. A translation has
parallax and cannot be synthesised this way, which is why only rotation is
augmented.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

import numpy as np

#: The resolution the RoboTwin head-camera labels and anchors are defined on.
REF_HW = (480, 640)

# OpenGL camera axes (x right, y up, z back) in entity coordinates are
# x_gl = -left, y_gl = up, z_gl = -forward, i.e. the columns of
# C = [[0,0,-1],[-1,0,0],[0,1,0]], so R_gl = R_entity @ C and
# R_entity = R_gl @ C^T. This is C^T (SAPIEN's own cam2world_gl constant).
_ENTITY_FROM_GL = np.array([[0.0, -1.0, 0.0],
                            [0.0, 0.0, 1.0],
                            [-1.0, 0.0, 0.0]])


def _unit(v):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return v / max(1e-12, float(np.linalg.norm(v)))


@dataclass
class CameraFrame:
    """A head camera: pose in world (`R_wc`, `t_wc`) plus its vertical fov."""

    R_wc: np.ndarray
    t_wc: np.ndarray
    fovy_deg: float
    ref_hw: tuple = REF_HW

    # -- construction ----------------------------------------------------------
    @staticmethod
    def from_axes(position, forward, left, fovy_deg, ref_hw=REF_HW) -> "CameraFrame":
        """The way RoboTwin builds a camera (envs/camera/camera.py create_camera)."""
        f, l_ = _unit(forward), _unit(left)
        R = np.stack([f, l_, np.cross(f, l_)], axis=1)
        return CameraFrame(R, np.asarray(position, dtype=np.float64).reshape(3),
                           float(fovy_deg), tuple(int(x) for x in ref_hw))

    @staticmethod
    def from_robotwin_embodiment(name: str = "aloha-agilex",
                                 head_camera_type: str = "Large_D435",
                                 robotwin_root: str | None = None) -> "CameraFrame":
        """The static head camera the RoboTwin data was recorded with.

        Same source as 05_camera_projection.head_camera_extrinsics: the
        embodiment's `static_camera_list` for the pose, `_camera_config.yml` for
        the fovy (D435 and Large_D435 share it; only w/h differ).
        """
        import yaml

        root = robotwin_root or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
            "third_party", "RoboTwin")
        with open(os.path.join(root, "assets", "embodiments", name, "config.yml")) as fh:
            emb = yaml.safe_load(fh)
        with open(os.path.join(root, "task_config", "_camera_config.yml")) as fh:
            types = yaml.safe_load(fh)
        for cam in emb.get("static_camera_list", []):
            if cam.get("name") == "head_camera":
                return CameraFrame.from_axes(cam["position"], cam["forward"], cam["left"],
                                             types[head_camera_type]["fovy"])
        raise KeyError("embodiment %r has no head_camera in static_camera_list" % name)

    @staticmethod
    def from_cam2world_gl(M, fovy_deg, ref_hw=REF_HW) -> "CameraFrame":
        """From RoboTwin's per-step `observation[<cam>]["cam2world_gl"]`
        (SAPIEN `camera.get_model_matrix()`, OpenGL axes)."""
        M = np.asarray(M, dtype=np.float64).reshape(4, 4)
        return CameraFrame(M[:3, :3] @ _ENTITY_FROM_GL, M[:3, 3].copy(), float(fovy_deg),
                           tuple(int(x) for x in ref_hw))

    def to_cam2world_gl(self) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3] = self.R_wc @ _ENTITY_FROM_GL.T
        M[:3, 3] = self.t_wc
        return M

    def to_json(self) -> dict:
        return {"R_wc": np.asarray(self.R_wc, float).tolist(),
                "t_wc": np.asarray(self.t_wc, float).tolist(),
                "fovy_deg": float(self.fovy_deg), "ref_hw": list(self.ref_hw)}

    @staticmethod
    def from_json(d: dict) -> "CameraFrame":
        return CameraFrame(np.asarray(d["R_wc"], dtype=np.float64),
                           np.asarray(d["t_wc"], dtype=np.float64),
                           float(d["fovy_deg"]), tuple(int(x) for x in d.get("ref_hw", REF_HW)))

    # -- use -------------------------------------------------------------------
    def world_to_cam(self):
        """(A, b) with p_cam = A @ p_world + b."""
        A = np.asarray(self.R_wc, dtype=np.float64).T
        return A, -A @ np.asarray(self.t_wc, dtype=np.float64)

    def rotated(self, R_aug) -> "CameraFrame":
        """This camera turned by `R_aug` about its own centre, `R_aug` expressed
        in the camera's own frame (so p_cam_new = R_aug^T p_cam)."""
        return CameraFrame(np.asarray(self.R_wc, float) @ np.asarray(R_aug, float),
                           np.asarray(self.t_wc, float).copy(), self.fovy_deg, self.ref_hw)

    def project_norm(self, p_world):
        """World points -> normalised image coords (u/W, v/H) and depth."""
        A, b = self.world_to_cam()
        pc = np.atleast_2d(np.asarray(p_world, dtype=np.float64)) @ A.T + b
        Kn = _k_entity_norm(self.fovy_deg, self.ref_hw)
        h = pc @ Kn.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return h[:, :2] / h[:, 2:3], pc[:, 0]

    def angle_to(self, other: "CameraFrame") -> tuple[float, float]:
        """(rotation deg, translation mm) between two camera poses."""
        R = np.asarray(self.R_wc).T @ np.asarray(other.R_wc)
        ang = math.degrees(math.acos(float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
        return ang, 1000.0 * float(np.linalg.norm(np.asarray(self.t_wc) - np.asarray(other.t_wc)))


def invert(A, b):
    """The inverse of p -> A p + b, for a rotation A."""
    A = np.asarray(A, dtype=np.float64)
    return A.T, -A.T @ np.asarray(b, dtype=np.float64)


# ── metric quantities ─────────────────────────────────────────────────────────
def xform_points(p, A, b):
    return np.asarray(p, dtype=np.float64) @ np.asarray(A).T + np.asarray(b)


def xform_r6(r6, A):
    """6D rotation = two columns of R; R -> A R moves each column by A."""
    r = np.asarray(r6, dtype=np.float64)
    out = np.empty_like(r)
    out[..., 0:3] = r[..., 0:3] @ np.asarray(A).T
    out[..., 3:6] = r[..., 3:6] @ np.asarray(A).T
    return out


def xform_slots(slots, slot_type, A, b, waypoint_type: int | None = None):
    """Waypoint rows of a slot tensor (dims 0:3 xyz, 3:9 6D) -> a NEW array.

    Every other row type is returned untouched: the scalar row carries the
    gripper, which has no frame.
    """
    if waypoint_type is None:
        from ..datasets.lerobot.primitive_action import SLOT_WAYPOINT as waypoint_type
    out = np.array(slots, dtype=np.float32, copy=True)
    sel = np.asarray(slot_type) == int(waypoint_type)
    if sel.any():
        rows = out[sel].astype(np.float64)
        rows[:, 0:3] = xform_points(rows[:, 0:3], A, b)
        rows[:, 3:9] = xform_r6(rows[:, 3:9], A)
        out[sel] = rows.astype(np.float32)
    return out


def xform_proprio(pro, A, b):
    """[..., 2, P] proprio -> a NEW array with the TCP pose moved; the gripper
    (and any appended joint angles) untouched."""
    from .proprio import F_ROT6, F_XYZ

    out = np.array(pro, dtype=np.float32, copy=True)
    x = out.astype(np.float64)
    out[..., F_XYZ] = xform_points(x[..., F_XYZ], A, b).astype(np.float32)
    out[..., F_ROT6] = xform_r6(x[..., F_ROT6], A).astype(np.float32)
    return out


# ── image-space quantities ────────────────────────────────────────────────────
def _k_entity_norm(fovy_deg, ref_hw=REF_HW):
    """K for entity-frame points -> homogeneous NORMALISED pixel (u/W, v/H, 1).

    Normalised, so one matrix serves every resolution the head view is resized
    to (the recent frames are 256x320 -- a different aspect -- and still map).
    """
    h, w = ref_hw
    f = (h / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
    return np.array([[0.5, -f / w, 0.0],
                     [0.5, 0.0, -f / h],
                     [1.0, 0.0, 0.0]])


def rotation_homography_norm(R_aug, fovy_deg, ref_hw=REF_HW):
    """H with (u', v', 1) ~ H (u, v, 1), normalised coords: a pixel of the
    original camera -> the same scene point in the camera turned by `R_aug`."""
    K = _k_entity_norm(fovy_deg, ref_hw)
    return K @ np.asarray(R_aug, dtype=np.float64).T @ np.linalg.inv(K)


def apply_homography(H, uv):
    """[n, 2] normalised points -> ([n, 2], in_front [n])."""
    p = np.atleast_2d(np.asarray(uv, dtype=np.float64))
    h = np.concatenate([p, np.ones((p.shape[0], 1))], 1) @ np.asarray(H).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return h[:, :2] / h[:, 2:3], h[:, 2] > 0


def inside01(uv):
    uv = np.atleast_2d(uv)
    return np.isfinite(uv).all(1) & (uv >= 0.0).all(1) & (uv <= 1.0).all(1)


def warp_image(img, H, padding: str = "border"):
    """Resample [..., C, h, w] (any range, any resolution) under H.

    Output pixel q takes the input at H^-1 q. Pixel centres sit at (i + 0.5)/w,
    the convention `u = cx - ...` with cx = W/2 implies, which is grid_sample's
    `align_corners=False`. `border` padding, so the uncovered margin repeats the
    edge instead of introducing a black or grey frame that never occurs at test
    time -- and does so the same way for the [-1, 1] views and [0, 1] recents.
    """
    import torch
    import torch.nn.functional as F

    h, w = int(img.shape[-2]), int(img.shape[-1])
    Hi = np.linalg.inv(np.asarray(H, dtype=np.float64))
    ys = (np.arange(h) + 0.5) / h
    xs = (np.arange(w) + 0.5) / w
    gx, gy = np.meshgrid(xs, ys)
    q = np.stack([gx.ravel(), gy.ravel(), np.ones(h * w)], 1) @ Hi.T
    src = q[:, :2] / q[:, 2:3]
    grid = torch.from_numpy((2.0 * src - 1.0).reshape(1, h, w, 2)).to(img.dtype)
    lead = img.shape[:-3]
    x = img.reshape(-1, *img.shape[-3:])
    out = F.grid_sample(x, grid.expand(x.shape[0], h, w, 2).to(x.device), mode="bilinear",
                        padding_mode=padding, align_corners=False)
    return out.reshape(*lead, *out.shape[-3:])


def random_rotation(rng, max_deg: float):
    """Axis uniform on the sphere, angle uniform in [0, max_deg]."""
    ax = rng.normal(size=3)
    ax /= max(1e-12, float(np.linalg.norm(ax)))
    th = math.radians(float(rng.uniform(0.0, float(max_deg))))
    return axis_angle(ax, th)


def axis_angle(axis, theta):
    k = _unit(axis)
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * Kx + (1 - math.cos(theta)) * (Kx @ Kx)


# ── latent-CoT text (scripts/action_space/91_build_latent_cot_labels.py) ──────
_BOX = re.compile(r"^(.*)\[(\d+),(\d+),(\d+),(\d+)\]\s*$")
_PT = re.compile(r"^\((\d+),(\d+)\)$")
_DELTA = re.compile(r"^dx=([+-]?\d+) dy=([+-]?\d+) dz=([+-]?\d+)$")


def _k1000(xs):
    return ",".join(str(int(round(min(1.0, max(0.0, float(x))) * 1000))) for x in xs)


def transform_cot(lab: dict, H=None, A=None) -> dict:
    """A NEW CoT label dict for a camera turned by H (image) and a frame A.

    target_l/r  "<name> [x0,y0,x1,y1]"  0-1000 head image -> the warped corners'
                bounding box, clipped; None (ignore) once its centre leaves the frame
    dest_l/r    "(x,y)"                  -> warped point; None once it leaves
    delta       "dx=.. dy=.. dz=.."      centimetres, WORLD frame (build_reason_gt_v4
                .tcp_track composes the robot base pose) -> A @ delta, clipped +-99
    "none" and None pass through; every other key is left as it was.
    """
    out = dict(lab)
    if H is not None:
        for k in ("target_l", "target_r"):
            v = out.get(k)
            m = _BOX.match(v) if isinstance(v, str) else None
            if not m:
                continue
            x0, y0, x1, y1 = (int(m.group(i)) / 1000.0 for i in range(2, 6))
            c, ok = apply_homography(H, [[x0, y0], [x1, y0], [x0, y1], [x1, y1]])
            ctr, okc = apply_homography(H, [[(x0 + x1) / 2, (y0 + y1) / 2]])
            if not (ok.all() and okc[0] and inside01(ctr)[0]):
                out[k] = None
                continue
            lo, hi = c.min(0), c.max(0)
            out[k] = "%s[%s]" % (m.group(1), _k1000([lo[0], lo[1], hi[0], hi[1]]))
        for k in ("dest_l", "dest_r"):
            v = out.get(k)
            m = _PT.match(v) if isinstance(v, str) else None
            if not m:
                continue
            p, ok = apply_homography(H, [[int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0]])
            out[k] = ("(%s)" % _k1000(p[0])) if (ok[0] and inside01(p)[0]) else None
    if A is not None:
        v = out.get("delta")
        m = _DELTA.match(v) if isinstance(v, str) else None
        if m:
            d = np.asarray([float(m.group(i)) for i in (1, 2, 3)]) @ np.asarray(A).T
            d = np.clip(np.round(d), -99, 99).astype(int)
            out["delta"] = " ".join("d%s=%+03d" % (ax, int(x)) for ax, x in zip("xyz", d))
    return out
