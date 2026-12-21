"""Ground-truth depth + cameras for the EXACT lerobot frame the policy trains on.

RobotTwin2.0-Depth `aloha-agilex_clean_50` was collected from the official clean
seeds, and it IS our lerobot clean data frame for frame once the lexicographic
episode order is applied (memory robotwin-demo-seeds-lex-order):

    lerobot episode  t*550 + k   <->   <task t>/aloha-agilex_clean_50/data/episode{lex[k]}.hdf5
    lex = sorted(range(50), key=lambda i: f"episode{i}")

Measured, not assumed (scripts/action_space/_tmp/check_depth_lex_align.py, job
4849): 2500/2500 episodes have T_hdf5 == T_lerobot + 1 and bit-identical joint
states; pixel check (job 4850): the hdf5 RGB matches the lerobot frame
area-resized to 240x320 at shift (0, 0), intrinsics fx = fy = 358.6, cx 160,
cy 120 on every camera, wrist extrinsics per frame.

Same joints does not by itself guarantee the same OBJECTS (the two runs
simulated contacts separately). Measured over 75 episodes x 8 frames x 3
cameras (job 4852): render vs training frame MAE p50 0.006, max 0.015; no frame
with more than 1.2% of pixels off by > 0.15 -- the scenes agree. Every sample
still carries an AGREEMENT mask as a guard: a pixel's depth is supervised only
where the hdf5 render and the frame the model actually sees agree in colour
(`rgb_tol` on the max channel), dilated by `dilate` px, so a moved object (or
a pasted crop) drops out instead of being taught the wrong depth. The hdf5
JPEGs decode to RGB directly with cv2 (no channel flip; flipping it failed
~40% of frames in job 4851, red labels turning blue).
"""
from __future__ import annotations

import os

import numpy as np

DEFAULT_ROOT = "/cluster/scratch/users/xuzhihua/datasets/RobotTwin2.0-Depth"
DEFAULT_SPLIT = "aloha-agilex_clean_50"
#: hdf5 camera names in the policy's view order (head, left wrist, right wrist)
CAMS = ("head_camera", "left_camera", "right_camera")


class RoboTwinReconTargets:
    def __init__(self, root=DEFAULT_ROOT, split=DEFAULT_SPLIT, period=550,
                 n_views=3, rgb_tol=0.15, dilate=2, max_open=8):
        self.root, self.split = str(root), str(split)
        self.period = int(period)
        self.cams = CAMS[: int(n_views)]
        self.rgb_tol, self.dilate = float(rgb_tol), int(dilate)
        self.tasks = sorted(d for d in os.listdir(self.root)
                            if os.path.isdir(os.path.join(self.root, d, self.split, "data")))
        if len(self.tasks) != 50:
            raise ValueError("expected the 50 RoboTwin tasks under %s/*/%s, found %d"
                             % (self.root, self.split, len(self.tasks)))
        self.lex = sorted(range(50), key=lambda i: "episode%d" % i)
        self.max_open = int(max_open)
        self._files, self._pid = {}, None

    # h5py handles are not fork-safe: open lazily, per worker process.
    def _h5(self, path):
        import h5py
        if self._pid != os.getpid():
            self._files, self._pid = {}, os.getpid()
        f = self._files.get(path)
        if f is None:
            if len(self._files) >= self.max_open:
                old = next(iter(self._files))
                self._files.pop(old).close()
            f = self._files[path] = h5py.File(path, "r")
        return f

    def path(self, episode_index: int) -> str:
        t, k = divmod(int(episode_index), self.period)
        if not 0 <= k < 50:
            raise KeyError("lerobot episode %d is not a clean episode (k = %d); the recon "
                           "targets exist for the 50 clean demos per task only"
                           % (episode_index, k))
        return os.path.join(self.root, self.tasks[t], self.split, "data",
                            "episode%d.hdf5" % self.lex[k])

    def get(self, episode_index: int, frame_index: int, views01=None):
        """-> dict of numpy arrays for frame `frame_index`:
        depth [V,H,W] f32 metres, valid [V,H,W] bool, K [V,3,3], E [V,3,4], agree [V].
        `views01` ([V,3,H,W] float in [0,1], the frames the model sees, BEFORE
        photometric jitter) switches on the agreement mask."""
        import cv2
        h = self._h5(self.path(episode_index))
        fr = int(frame_index)
        T = h["joint_action/vector"].shape[0]
        if not 0 <= fr < T - 1:
            raise IndexError("frame %d outside the %d lerobot frames of %s"
                             % (fr, T - 1, self.path(episode_index)))
        depth, valid, K, E, agree = [], [], [], [], []
        for v, cam in enumerate(self.cams):
            g = h["observation/%s" % cam]
            d = np.asarray(g["depth"][fr], dtype=np.float32) / 1000.0
            m = d > 0
            if views01 is not None:
                # The JPEGs were written from RGB arrays by cv2 (which assumes
                # BGR), so cv2's decode hands back RGB as-is: flipping it here
                # turned red labels blue and failed ~40% of frames (job 4851).
                rgb = cv2.imdecode(np.frombuffer(g["rgb"][fr], np.uint8), cv2.IMREAD_COLOR)
                rgb = rgb.astype(np.float32) / 255.0
                ours = np.asarray(views01[v], dtype=np.float32).transpose(1, 2, 0)
                if ours.shape != rgb.shape:
                    raise ValueError("view %d is %s but the hdf5 render is %s"
                                     % (v, ours.shape, rgb.shape))
                bad = (np.abs(ours - rgb).max(-1) > self.rgb_tol).astype(np.uint8)
                if self.dilate > 0:
                    k = 2 * self.dilate + 1
                    bad = cv2.dilate(bad, np.ones((k, k), np.uint8))
                m &= bad == 0
                agree.append(1.0 - float(bad.mean()))
            else:
                agree.append(1.0)
            depth.append(d)
            valid.append(m)
            K.append(np.asarray(g["intrinsic_cv"][fr], dtype=np.float32))
            E.append(np.asarray(g["extrinsic_cv"][fr], dtype=np.float32))
        return {"depth": np.stack(depth), "valid": np.stack(valid), "K": np.stack(K),
                "E": np.stack(E), "agree": np.asarray(agree, dtype=np.float32)}
