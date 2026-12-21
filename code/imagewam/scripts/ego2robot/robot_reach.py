"""Measure reach / workspace / end-effector aperture for every Ego2Robot morphology.

Replaces the Ego2Robot paper's Table 3 with values taken from the URDFs we will
actually retarget onto.  Nothing here is copied from a datasheet: every number is
sampled + optimised out of the kinematic tree.

Method per arm
    1. random-sample N joint configs inside the (clamped) limits
    2. seed L-BFGS-B from the best/worst samples to polish the extrema
    3. report reach to the flange and to the TCP, plus the workspace AABB

Method per gripper / hand
    same two-stage search over the finger DOF only, on fingertip distances

Validation
    * urdf_kin.selfcheck() gates every model (independent FK path + SE(3) invariants)
    * Franka Panda and UR5 have published reaches (855 mm / 850 mm); the measured
      flange reach is compared against them and a mismatch is reported loudly.

Usage
    python robot_reach.py --out out/ego2robot/robot_reach.json
    python robot_reach.py --only franka_panda --samples 200000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import urdf_kin as uk  # noqa: E402

RT = "third_party/RoboTwin/assets/embodiments"
G1 = "third_party/robots/extracted/g1_description/g1_description"
# source of third_party/robots/generated/zerith_h1.urdf; the shipped file is not
# loaded directly because its meshes are package:// (see the zerith_h1 entry)
ZR = "third_party/robots/extracted/ZR_H1_V3.0_25.08.17/ZR_H1_V3.0_25.08.17/urdf"
RV = "third_party/robots/extracted/Revo2_URDF Description_ROS2/Revo2_URDF Description_ROS2/revo2_description/urdf"

# External anchors, metres.  "kinematic_max" is the geometric extreme and is
# checked hard; "rated_envelope" is the conservative working radius a vendor
# guarantees and is legitimately SMALLER than the kinematic extreme, so it is
# recorded for reference only.  Franka quotes the former, Universal Robots the
# latter -- the UR5 URDF here is stock ros-industrial geometry whose true max
# radial extension is sqrt(0.9118^2 + 0.1091^2) = 0.9183 m.
# `quantity` says WHICH measurement the vendor's number refers to -- they do not
# agree.  Franka's 855 mm is the horizontal workspace radius about the joint-1
# axis; AgileX's 750 mm is the total 3-D flange extension (our two candidate
# readings are 626 mm radial / 749 mm 3-D, so the published value identifies the
# quantity unambiguously).  UR quotes a conservative rated envelope that is
# legitimately smaller than the kinematic extreme, so it is reference only.
SPEC_REACH = {
    "franka_panda": dict(value=0.855, kind="kinematic_max", quantity="radial", tol=0.02),
    "piper": dict(value=0.750, kind="kinematic_max", quantity="flange3d", tol=0.02),
    "ur5_wsg": dict(value=0.850, kind="rated_envelope", quantity="radial"),
}

# --------------------------------------------------------------------------- #
# what to measure
# --------------------------------------------------------------------------- #

# ARX-X5's URDF declares +-10 rad on joints 1-5 -- placeholders.  Solving IK
# inside them folds the wrist into the forearm and bends the elbow backwards
# (plan S9.27: 56% self-collision frames, the "flat arm" postures).  These are
# the ranges the REAL robot uses, measured over 163k frames of RoboDojo
# dual_x5 teleop (min/max, rounded outward by ~5 deg; joint5's 180 max was a
# single outlier, its p99.9 is 86):
#   joint1 -85..86  joint2 -15..164  joint3 -3..168  joint4 -127..145
#   joint5 -91..(180)  joint6 -164..162
X5_LIMITS_DEG = {
    "joint1": (-90, 90), "joint2": (-20, 170), "joint3": (-10, 172),
    "joint4": (-135, 150), "joint5": (-95, 95), "joint6": (-170, 170),
}


def apply_joint_limits(r: uk.Robot, cfg) -> int:
    """Overwrite placeholder URDF limits with cfg["joint_limits_deg"] on the
    loaded model, so FK/IK/reach/base-search all see the real robot.  Call it
    right after uk.load().  Returns how many joints were changed."""
    lim = cfg.get("joint_limits_deg") or {}
    n = 0
    for jn, (lo, hi) in lim.items():
        j = r.joints.get(jn)
        if j is None:
            continue
        j.lower, j.upper = math.radians(lo), math.radians(hi)
        n += 1
    return n


def side_cfg(cfg, side):
    """Per-side view of an ARMS entry.

    For a NATIVE-BIMANUAL model (one URDF, two arms off a shared mount) the
    chain, flange and jaws differ per side and come from cfg["arms"][side].
    Every other entry is a single-arm model that a rig mounts twice, where the
    side is carried entirely by the base pose -- there this returns cfg itself,
    so every existing caller is byte-identical.
    """
    per = (cfg.get("arms") or {}).get(side)
    return cfg if not per else {**cfg, **per}


def rest_posture(cfg):
    """Null-space posture prior for cfg["joints"], in radians, or None.

    S6's sequential_ik uses this two ways (plan S9.23 step 3): as the DLS
    null-space target, and as the tie-break when several IK branches converge.
    Its default is the MID-RANGE of the joint limits, which is not a posture
    anybody chose -- on zerith_h1 the mid-range is shoulder_roll +-45 with the
    elbow extended, i.e. arms winged out to the sides.  It went unnoticed
    because an exact null-space projector is identically zero on a full-rank
    6-DoF arm, so the prior only ever ACTED once a 7-DoF arm was rendered.

    Stored in the ARMS table as `rest_q_deg` because degrees are the only form
    anyone can check by eye; a raw-radian `rest_q` is still honoured.
    """
    q = cfg.get("rest_q")
    if q is None:
        d = cfg.get("rest_q_deg")
        if d is None:
            return None
        q = np.radians(np.asarray(d, dtype=float))
    q = np.asarray(q, dtype=float)
    if q.shape != (len(cfg["joints"]),):
        raise ValueError(f"rest posture has {q.shape} entries for "
                         f"{len(cfg['joints'])} joints {cfg['joints']}")
    return q


def root_to_base(r: uk.Robot, cfg) -> np.ndarray:
    """URDF ROOT -> arm-mount transform at q = 0.

    S5 solves, and writes T_base, in the frame of the first actuated joint's
    PARENT (chain_ik.Chain.base) -- deliberately, so a torso or mobile base is
    not folded into every pose.  SAPIEN, however, poses an articulation by its
    ROOT link.  The two coincide only when the arm mount IS the root:

        arx_x5      base_link      == root            0.000 m
        unitree_g1  torso_link     vs pelvis          0.054 m
        zerith_h1   body_yaw_link  vs dipan_link      0.317 m

    so handing T_base straight to set_root_pose displaces the whole arm by that
    much while IK still converges and every guard downstream stays green.  S6
    therefore poses the root at `T_base @ inv(root_to_base(...))`.
    """
    base = cfg.get("chain_base") or r.joints[cfg["joints"][0]].parent
    fk = r.fk({j: 0.0 for j, jj in r.joints.items() if jj.actuated})
    return fk[base]


# Measured from 149,398 frames over 2,000 robotwin2.0 episodes (p0.05 / p99.95,
# padded 5 deg).  The URDF ships PLACEHOLDER limits (+/-10 rad on most joints),
# which leaves a numerical IK free to wander into a mirrored branch: with
# placeholders the aloha arm flips the elbow 21-32 times over 300 frames, where
# ARX-X5 -- which does have measured limits installed -- flips 0.
#
# joint1 and joint6 are recorded UNWRAPPED (raw p0.05 reaches -386 and -356
# deg), so their range below is taken on the WRAPPED angle; joints 2 and 3 are
# compact raw and would be SPLIT by wrapping, so they are taken raw.  The rule
# is per joint: whichever representation has the smaller span.
#
# NOT WIRED IN YET, ON PURPOSE.  Installing these made the executor WORSE:
# waypoint error p99 went 0.0005 -> 0.21 m and two primitives became
# unreachable, because the recorded seed for joint1 really is -6.7 rad and
# clamping it into a wrapped range throws the solver onto the mirrored branch.
# Enabling them requires the wrap convention to be applied consistently to the
# seed, the command and whatever the environment expects -- a separate change
# with its own test.  Attach `joint_limits_deg=ALOHA_LIMITS_DEG` to the ARMS
# entry only together with that.
ALOHA_LIMITS_DEG = {
    "fl_joint1": (-78.0, 30.0),     # wrapped (raw span 411 deg)
    "fl_joint2": (-5.0, 182.0),
    "fl_joint3": (-5.0, 203.0),
    "fl_joint4": (-110.0, 97.0),
    "fl_joint5": (-79.0, 90.0),
    "fl_joint6": (-176.0, 175.0),   # wrapped (raw span 537 deg)
    "fr_joint1": (-163.0, 76.0),
    "fr_joint2": (-23.0, 204.0),
    "fr_joint3": (-5.0, 246.0),
    "fr_joint4": (-112.0, 102.0),
    "fr_joint5": (-86.0, 79.0),
    "fr_joint6": (-184.0, 181.0),   # wrapped
}

ARMS = {
    "arx_x5": dict(
        urdf=f"{RT}/ARX-X5/X5A.urdf",
        joints=[f"joint{i}" for i in range(1, 7)],
        flange="link6",
        fingers=("link7", "link8"),
        joint_limits_deg=X5_LIMITS_DEG,
        note="RoboTwin / RoboDojo dual-arm base unit",
    ),
    # Generated by merge_urdf.py: the two-finger jaws are REPLACED by the hand,
    # which is what an ARX-X5 + Inspire actually is.  `fingers` are the
    # fingertip links, so the gripper mask and tool_offset both refer to the
    # hand's grasp point rather than to jaws that no longer exist.
    "arx_x5_inspire": dict(
        urdf="third_party/robots/generated/arx_x5_inspire_ftp.urdf",
        joints=[f"joint{i}" for i in range(1, 7)],
        flange="link6",
        joint_limits_deg=X5_LIMITS_DEG,
        fingers=("right_thumb_force_sensor_4", "right_index_force_sensor_3",
                 "right_middle_force_sensor_3", "right_ring_force_sensor_3",
                 "right_little_force_sensor_3"),
        hand_joints=("right_thumb_1_joint", "right_thumb_2_joint",
                     "right_index_1_joint", "right_middle_1_joint",
                     "right_ring_1_joint", "right_little_1_joint"),
        hand_name="inspire_ftp",
        # the Inspire hand puts 0.26 m between flange and grasp point, so the
        # base has to stand further back for the same rho and the arm runs out
        # of workspace: FR 0.23 at 0.65, 0.52 at 0.50, 0.83 at 0.40 (plan S9.39)
        rho_target=0.40,
        note="ARX-X5 with the jaws swapped for an Inspire FTP hand (D3)",
    ),
    "ur5_wsg": dict(
        urdf=f"{RT}/ur5-wsg/ur5_wsg_gripper.urdf",
        joints=[
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ],
        flange="wrist_3_link",
        tcp="tool0",
        fingers=("finger_left", "finger_right"),
    ),
    "aloha_agilex": dict(
        urdf=f"{RT}/aloha-agilex/urdf/arx5_description_isaac.urdf",
        joints=[f"fl_joint{i}" for i in range(1, 7)],
        flange="fl_link6",
        fingers=("fl_link7", "fl_link8"),
        # joint_limits_deg=ALOHA_LIMITS_DEG,  # see the note above the constant
        rho_target=0.40,   # FR 0.90 / 0.92 / 1.00 at 0.65 / 0.50 / 0.40 (S9.39)
        note="front-left arm; fr_* is mirror-identical",
    ),
    "franka_panda": dict(
        urdf=f"{RT}/franka-panda/panda.urdf",
        joints=[f"panda_joint{i}" for i in range(1, 8)],
        flange="panda_link8",
        fingers=("panda_leftfinger", "panda_rightfinger"),
    ),
    "piper": dict(
        # NOT the RoboTwin URDF: its visual meshes are .dae, and SAPIEN cannot
        # load them -- "Triangle shape contains multiple parts with different
        # materials" on every segment, then a segfault from the broken Vulkan
        # context (96/96 S6 workers, while arx_x5 on the same launcher was
        # fine).  make_piper_stl_urdf.py points visual at the .STL collision
        # meshes; FK is bit-identical and the capsules are unchanged, so S5
        # placements computed against the original stay valid.
        urdf="third_party/robots/generated/piper_stl.urdf",
        joints=[f"joint{i}" for i in range(1, 7)],
        flange="link6",
        fingers=("link7", "link8"),
    ),
    "unitree_g1": dict(
        urdf=f"{G1}/g1_dual_arm.urdf",
        joints=[
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "left_wrist_roll_joint",
            "left_wrist_pitch_joint",
            "left_wrist_yaw_joint",
        ],
        flange="left_wrist_yaw_link",
        tcp="left_rubber_hand",
        fingers=None,
        note="7-DoF arm; native EE is the passive rubber hand (Dex3 measured separately)",
    ),
    # The Dex3-1 ships no standalone URDF -- it exists only inside the whole-body
    # g1_29dof_with_hand*.urdf under the `right_hand_` prefix -- so the hand is
    # carved out with `merge_urdf.py --extract` and grafted onto the dual-arm
    # model, replacing the passive rubber hand.  `unitree_g1` above keeps the
    # rubber hand and therefore has NO actuated end effector at all; it stays as
    # the no-gripper control rather than being redefined out from under the
    # measurements already taken against it.
    "unitree_g1_dex3": dict(
        urdf="third_party/robots/generated/unitree_g1_dex3.urdf",
        joints=[
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
        ],
        flange="right_wrist_yaw_link",
        # fingers[0]/[1] must be thumb/index for tool_offset's closing axis.
        fingers=("right_hand_thumb_2_link", "right_hand_index_1_link",
                 "right_hand_middle_1_link"),
        hand_joints=("right_hand_thumb_0_joint", "right_hand_thumb_1_joint",
                     "right_hand_thumb_2_joint",
                     "right_hand_index_0_joint", "right_hand_index_1_joint",
                     "right_hand_middle_0_joint", "right_hand_middle_1_joint"),
        hand_name="unitree_dex3",
        # FR 0.22 / 0.00 / 0.48 at 0.65 / 0.50 / 0.40 -- non-monotonic, so the
        # 400-candidate IK cap is binding here and 0.40 is the best of three
        # bad options rather than a real optimum (plan S9.39 (c)).
        rho_target=0.40,
        note="7-DoF G1 arm + Dex3-1 (3 fingers / 7 DoF), generated by merge_urdf",
    ),
    # The shipped URDF references its meshes as `package://ZR_H1_.../meshes/x.STL`.
    # robot_reach._resolve_mesh finds those by trying the URDF's grandparent, but
    # SAPIEN's own loader does not -- it would come up with an invisible robot in
    # S6 while every kinematic guard stayed green.  `merge_urdf.py --extract
    # --subtree-root dipan_link` rewrites the same 24 links / 23 joints with
    # absolute mesh paths (FK verified identical to 0.000e+00), the same trick
    # unitree_g1_dex3 already uses.
    "zerith_h1": dict(
        urdf="third_party/robots/generated/zerith_h1.urdf",
        joints=[
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "left_elbow_joint",
            "left_wrist_roll_joint",
            "left_wrist_yaw_joint",
            "left_wrist_pitch_joint",
        ],
        flange="left_wrist_pitch_link",
        fingers=("left_jaw_left_finger_link", "left_jaw_right_finger_link"),
        # ONE articulation carries BOTH arms off body_yaw_link.  Every other
        # entry here is a single-arm model that a bimanual rig mounts TWICE at
        # +-arms_dis/2 (plan S9.14), which is what a dual-ARX or Aloha rig
        # physically is; doing that to a humanoid would put two whole robots in
        # the scene and would model the right arm as a TRANSLATED copy of the
        # left rather than its mirror.  `native_bimanual` switches S5/S6 to one
        # articulation with one base and a per-side chain, and then the
        # shoulder separation comes from the URDF instead of from arms_dis.
        native_bimanual=True,
        # Where the ARM MOUNT sits relative to S3's support plane.  A
        # table-mounted arm sits ON it, which is 50_base_search.MOUNT_BAND's
        # -0.08..0.02 default; zerith_h1 stands on the FLOOR on a lift rail and
        # body_yaw_link is its TORSO, so snapping that to the tabletop would
        # bury the whole robot under the work surface.
        # Measured on the e2e2 batch: the operator's eye (the camera) is 0.555 m
        # above the support plane, so the shoulder is ~0.37 m above it
        # (eye-to-shoulder 0.19 m anthropometric).  The shoulders sit 0.168 m
        # above body_yaw_link, which puts the mount at 0.20 m +- 0.10.
        mount_band_m=(0.10, 0.30),
        # ... and the depth-based support test (S9.28) probes 5 cm BELOW the
        # mount for something solid.  That is the right test for an arm bolted
        # to the table and meaningless for a chassis standing on a floor the
        # tabletop depth map does not see, so it is off here by construction
        # rather than by a flag someone has to remember to pass.
        require_support=False,
        # A.4's base grid pitches the arm MOUNT 30-60 deg off vertical, which is
        # how an arm bolted to a plate is deployed.  This robot's torso STANDS
        # UP, and searching it at 30-60 deg leans the whole humanoid into the
        # table.  Measured on e2e2 with everything else identical (S5 FR of the
        # chosen base, 60 keyframes): 0.15 -> 0.22, 0.05 -> 0.60, 0.28 on the
        # third segment.  +-15 deg of lean is kept -- the torso has a pitch
        # joint and a real operator leans in.
        pitch_deg=(75, 90, 105),
        # This arm is where 50_base_search.RHO_TARGET was first found to be
        # wrong (see the table there): its joint limits -- elbow +-90, wrist yaw
        # +-60 -- stop it using the geometric envelope the 0.65 default assumed,
        # so the hands landed at 63-98% of the chain's hard bound.  It takes the
        # 0.50 default; 0.40 scored FR 1.00 but at 0.46 of full extension, which
        # stands the robot close enough to crowd the scene (L1_robot_too_big).
        arms={
            "left": dict(
                joints=[
                    "left_shoulder_pitch_joint",
                    "left_shoulder_roll_joint",
                    "left_shoulder_yaw_joint",
                    "left_elbow_joint",
                    "left_wrist_roll_joint",
                    "left_wrist_yaw_joint",
                    "left_wrist_pitch_joint",
                ],
                flange="left_wrist_pitch_link",
                fingers=("left_jaw_left_finger_link", "left_jaw_right_finger_link"),
                # see rest_posture(): mirrored per side, and NOT the mid-range.
                # Read out in the mount frame at this posture: elbow flexed
                # 84.5 deg, upper arm 30.2 deg off vertical, TCP 0.40 m in
                # front of and 0.08 m below the shoulder -- a person standing
                # at a work surface.  The mid-range default reads 54.5 / 65.0.
                rest_q_deg=(25, 30, 0, -30, 0, 0, 0),
            ),
            "right": dict(
                joints=[
                    "right_shoulder_pitch_joint",
                    "right_shoulder_roll_joint",
                    "right_shoulder_yaw_joint",
                    "right_elbow_joint",
                    "right_wrist_roll_joint",
                    "right_wrist_yaw_joint",
                    "right_wrist_pitch_joint",
                ],
                flange="right_wrist_pitch_link",
                fingers=("right_jaw_left_finger_link", "right_jaw_right_finger_link"),
                rest_q_deg=(25, -30, 0, -30, 0, 0, 0),
            ),
        },
        note="torso adds body_pitch/yaw + an 0.80 m daogui lift, excluded from arm reach",
    ),
}

HANDS = {
    "inspire_dfq": dict(
        urdf=f"{G1}/inspire_hand/DFQ_right_hand.urdf",
        fingers=["thumb", "index", "middle", "ring", "pinky"],
    ),
    "inspire_ftp": dict(
        urdf=f"{G1}/inspire_hand/FTP_right_hand.urdf",
        fingers=["thumb", "index", "middle", "ring", "little"],
    ),
    "revo2": dict(
        urdf=f"{RV}/revo2_right_hand.urdf",
        fingers=["thumb", "index", "middle", "ring", "pinky"],
    ),
    "unitree_dex3": dict(
        urdf=f"{G1}/g1_29dof_with_hand_rev_1_0.urdf",
        base="right_wrist_yaw_link",
        joint_prefix="right_hand_",
        fingers=["thumb", "index", "middle"],
    ),
}

# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #


# The grasp centre sits this far back from the fingertip, between the pads.
# The human p_tcp (S2) is the midpoint of the thumb tip and the virtual
# fingertip, i.e. where the object is HELD; a parallel jaw holds it on the pads,
# ~1.5 cm inboard of the tip, not at the tip's edge.
PAD_INSET_M = 0.015
MESH_EXTS = (".STL", ".stl", ".glb", ".obj", ".dae")


def _resolve_mesh(urdf_path, fn):
    """URDF mesh reference -> a file trimesh can load, or None.

    Tries the reference as written (package:// stripped) under the URDF's dir,
    its parent and grandparent (the same three bases merge_urdf.py uses), then
    the same stem with every extension in MESH_EXTS: RoboTwin references .dae
    for Piper and Aloha but ships .STL/.glb siblings, and envs/da3 has trimesh
    without pycollada.
    """
    fn = fn.replace("package://", "")
    udir = os.path.dirname(os.path.abspath(urdf_path))
    bases = [udir, os.path.dirname(udir), os.path.dirname(os.path.dirname(udir))]
    cands = []
    for b in bases:
        p = os.path.join(b, fn)
        stem = os.path.splitext(p)[0]
        # MESH_EXTS order puts .dae LAST on purpose: it is what Piper/Aloha
        # reference, and loading it needs pycollada, which envs/da3 lacks; the
        # .STL/.glb sibling of the same stem carries the same geometry.
        cands += [stem + e for e in MESH_EXTS] + [p]
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def _mesh_vertices(path):
    import trimesh

    m = trimesh.load(path, force="mesh")
    v = np.asarray(m.vertices, dtype=np.float64)
    if v.size == 0:
        raise ValueError(f"{path}: empty mesh")
    return v


def finger_extent(r: uk.Robot, cfg):
    """How far the finger MESHES reach past the finger-link origins, metres,
    along the tool axis (flange -> finger-origin midpoint), at q = 0.

    Returns (extent_m, source).  `cfg["finger_extent_m"]` overrides the mesh
    measurement; otherwise every <visual> mesh of every finger link is loaded
    and its vertices projected on the tool axis in the flange frame.  A missing
    mesh is an error, not a zero: a zero would silently put the TCP back at the
    finger origins, which is the bug this function exists to remove.
    """
    if cfg.get("finger_extent_m") is not None:
        return float(cfg["finger_extent_m"]), "config"
    import xml.etree.ElementTree as ET

    fingers = tuple(cfg["fingers"])
    fk = r.fk({j: 0.0 for j in cfg["joints"]})
    Tf_inv = np.linalg.inv(fk[cfg["flange"]])
    mid = np.mean([(Tf_inv @ fk[f])[:3, 3] for f in fingers], axis=0)
    axis = mid / max(float(np.linalg.norm(mid)), 1e-9)
    root = ET.parse(cfg["urdf"]).getroot()
    best = None
    for lk in root.findall("link"):
        if lk.get("name") not in fingers:
            continue
        Tl = Tf_inv @ fk[lk.get("name")]
        for vis in lk.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            path = _resolve_mesh(cfg["urdf"], mesh.get("filename"))
            if path is None:
                raise FileNotFoundError(
                    f"{cfg['urdf']}: finger mesh {mesh.get('filename')!r} not found; "
                    "set finger_extent_m in the embodiment config instead")
            V = _mesh_vertices(path)
            sc = mesh.get("scale")
            if sc:
                V = V * np.array([float(x) for x in sc.split()])
            To = np.eye(4)
            o = vis.find("origin")
            if o is not None:
                if o.get("rpy"):
                    # URDF rpy is fixed-axis roll-pitch-yaw = extrinsic xyz
                    To[:3, :3] = Rot.from_euler("xyz", [float(v) for v in o.get("rpy").split()]).as_matrix()
                if o.get("xyz"):
                    To[:3, 3] = [float(v) for v in o.get("xyz").split()]
            M = Tl @ To
            proj = (V @ M[:3, :3].T + M[:3, 3]) @ axis
            best = float(proj.max()) if best is None else max(best, float(proj.max()))
    if best is None:
        raise ValueError(f"{cfg['urdf']}: finger links {fingers} carry no visual mesh")
    return best - float(mid @ axis), "mesh"


def tool_offset(r: uk.Robot, cfg, tcp_at="pad") -> np.ndarray:
    """Flange -> TCP transform, read from the URDF rather than assumed.

    The IK chain ends at the FLANGE, but every action stream in this pipeline is
    a TCP pose (D1).  Handing a TCP target straight to the chain silently places
    the flange where the fingertips should be, and the whole gripper then juts
    past the object by this offset -- measured 0.0866 m on ARX-X5, and the S6
    guard puts the resulting image error at ~100 px.  Nothing catches it
    upstream: IK converges perfectly onto the wrong target.

    WHERE on the jaw the TCP sits (decided 2026-09-02, plan S9.22):
      tcp_at="pad"     midpoint of the finger-link origins, pushed along the
                       tool axis to the finger meshes' furthest extent minus
                       PAD_INSET_M -- the grasp centre between the pads.  The
                       human p_tcp is the fingertip midpoint, so this is the
                       matching point.  ARX-X5: origins at x = 0.0866, tips at
                       0.1576, pad centre 0.1426 -> +5.6 cm.
      tcp_at="origin"  the finger-link origins' midpoint, the definition used
                       until S9.21.  Its fingertips overshoot the human grasp
                       point by the whole finger length, and the +12..+21 px
                       along-axis residual in the S6 guard was exactly that.
    Dexterous hands (cfg has hand_joints) keep the origin midpoint of their
    tip links: those ARE the fingertips already.

    ROTATION (added 2026-09-02, plan S9.24).  The human grasp frame from S2
    Eq (3) is x = approach (wrist -> fingertips), z = CLOSING axis (fingertip
    -> thumb).  The URDF flange frame has its own convention: on ARX-X5 the
    jaws sit at y = +-0.0249 and joint7/8 translate along +-y, so the closing
    axis is the flange's y, while x is the approach.  With a translation-only
    T_tool the human z was mapped onto the flange z, i.e. the rendered jaws
    were ROLLED 90 deg about the approach axis relative to the operator's
    pinch -- the gripper reached the right point and closed across the wrong
    direction.  The tool frame is therefore built from the URDF geometry:
        x_tool = approach (flange -> finger-origin midpoint)
        z_tool = closing  (fingers[0] - fingers[1] origins, made orthogonal)
        y_tool = z x x
    so `T_flange = T_eef @ inv(T_tool)` puts the jaws across the thumb-finger
    line for every gripper URDF, whatever axes it happens to use.  For a
    dexterous hand fingers[0]/[1] are thumb/index, matching the human z sign
    (it points TOWARD the thumb for the right hand).
    """
    fingers = tuple(cfg.get("fingers") or ())
    T = np.eye(4)
    if not fingers:
        return T
    fk = r.fk({j: 0.0 for j in cfg["joints"]})
    Tf_inv = np.linalg.inv(fk[cfg["flange"]])
    origins = [(Tf_inv @ fk[f])[:3, 3] for f in fingers]
    mid = np.mean(origins, axis=0)
    axis = mid / max(float(np.linalg.norm(mid)), 1e-9)
    # tool-frame rotation from the gripper's own geometry.  The closing axis is
    # the line between the two finger-link origins with the jaws OPEN (finger
    # joints at their upper limit): at q = 0 Franka's and Piper's finger
    # origins coincide, and a joint's nominal axis can point anywhere the URDF
    # author liked (Piper's is parallel to the approach), but where the jaw
    # actually goes when it opens is unambiguous.
    q_open = {j: 0.0 for j in cfg["joints"]}
    for f in fingers[:2]:
        pj = r.parent_joint.get(f)
        if pj and r.joints[pj].actuated:
            q_open[pj] = r.joints[pj].upper
    fk_open = r.fk(q_open)
    o_open = [(Tf_inv @ fk_open[f])[:3, 3] for f in fingers[:2]]
    c = o_open[0] - o_open[1]
    c = c - axis * float(c @ axis)
    cn = float(np.linalg.norm(c))
    if cn < 1e-6:
        # single moving jaw: use its own closed -> open displacement
        c = o_open[0] - origins[0]
        c = c - axis * float(c @ axis)
        cn = float(np.linalg.norm(c))
    if cn < 1e-6:
        raise ValueError(f"{cfg['urdf']}: fingers {fingers[:2]} do not separate across the "
                         "approach axis when opened; cannot define the closing axis")
    z = c / cn
    y = np.cross(z, axis)
    T[:3, :3] = np.stack([axis, y, z], axis=1)
    T[:3, 3] = mid
    if tcp_at == "origin" or cfg.get("hand_joints"):
        return T
    if tcp_at != "pad":
        raise ValueError(f"tcp_at must be 'pad' or 'origin', got {tcp_at!r}")
    ext, _src = finger_extent(r, cfg)
    T[:3, 3] = mid + axis * max(ext - PAD_INSET_M, 0.0)
    return T


def gripper_stroke(r: uk.Robot, cfg) -> float:
    """Sum of the actuated finger joints' ranges, metres: the number S6 drives
    the jaws with (human width / stroke -> joint fraction) and S8 normalises
    the exported gripper action by (plan S9.26).  0.0 for a dexterous hand."""
    if cfg.get("hand_joints"):
        return 0.0
    s = 0.0
    for f in cfg.get("fingers") or ():
        pj = r.parent_joint.get(f)
        if pj and r.joints[pj].actuated:
            s += abs(r.joints[pj].upper - r.joints[pj].lower)
    return float(s)


def link_capsules(r: uk.Robot, cfg, links=None):
    """{link: (p0, p1, radius)} in each LINK's own frame, from its visual meshes.

    One capsule per link: a segment along the mesh bbox's longest axis, radius
    half the middle extent, end caps pulled in so the capsule stays inside the
    bbox.  Crude, but the paper's L1 self-collision / cross-arm test only needs
    "do these two links overlap", and a bbox capsule errs on the side of
    reporting contact -- the safe side for a curation filter.  Links with no
    mesh (pure frames) get no capsule and never collide.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(cfg["urdf"]).getroot()
    out = {}
    for lk in root.findall("link"):
        nm = lk.get("name")
        if links is not None and nm not in links:
            continue
        V = []
        for vis in lk.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            path = _resolve_mesh(cfg["urdf"], mesh.get("filename"))
            if path is None:
                continue
            v = _mesh_vertices(path)
            sc = mesh.get("scale")
            if sc:
                v = v * np.array([float(x) for x in sc.split()])
            To = np.eye(4)
            o = vis.find("origin")
            if o is not None:
                if o.get("rpy"):
                    To[:3, :3] = Rot.from_euler("xyz", [float(x) for x in o.get("rpy").split()]).as_matrix()
                if o.get("xyz"):
                    To[:3, 3] = [float(x) for x in o.get("xyz").split()]
            V.append(v @ To[:3, :3].T + To[:3, 3])
        if not V:
            continue
        V = np.concatenate(V)
        lo, hi = V.min(0), V.max(0)
        ext = hi - lo
        c = 0.5 * (lo + hi)
        ax = int(np.argmax(ext))
        e = np.eye(3)[ax]
        # radius from the two SMALLER extents (mean of their half-widths, with
        # a 0.8 margin): the middle extent alone over-inflates flat/bulged
        # links -- with it the ARX-X5 wrist read as touching the forearm on 85%
        # of frames of a perfectly ordinary trajectory
        rad = 0.8 * 0.5 * float(np.mean(np.sort(ext)[:2]))
        L = max(0.5 * float(ext[ax]) - rad, 0.0)
        # sanity: an arm link is not metres thick.  ARX-X5's camera_base mesh
        # comes out 5 m long / 33 m radius (a placeholder in the wrong units)
        # and would report contact with everything, every frame.
        if rad > 0.5 or 2 * L > 2.0:
            print(f"[link_capsules] skipping {nm}: implausible mesh extent "
                  f"(len {2*L:.2f} m, r {rad:.2f} m)", flush=True)
            continue
        out[nm] = (c - e * L, c + e * L, rad)
    return out


def segment_distance(p0, p1, q0, q1):
    """Batched closest distance between segments p0-p1 and q0-q1, shape (N,3) each.
    Ericson, Real-Time Collision Detection 5.1.9, vectorised."""
    d1 = p1 - p0
    d2 = q1 - q0
    r_ = p0 - q0
    a = np.einsum("ni,ni->n", d1, d1)
    e = np.einsum("ni,ni->n", d2, d2)
    f = np.einsum("ni,ni->n", d2, r_)
    c = np.einsum("ni,ni->n", d1, r_)
    b = np.einsum("ni,ni->n", d1, d2)
    eps = 1e-12
    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0, 1), 0.0)
    t = (b * s + f) / np.where(e > eps, e, 1.0)
    t_lo = t < 0
    t_hi = t > 1
    t = np.clip(t, 0, 1)
    s = np.where(t_lo, np.clip(-c / np.where(a > eps, a, 1.0), 0, 1), s)
    s = np.where(t_hi, np.clip((b - c) / np.where(a > eps, a, 1.0), 0, 1), s)
    cp = p0 + d1 * s[:, None]
    cq = q0 + d2 * t[:, None]
    return np.linalg.norm(cp - cq, axis=1)


def _polish(fn, x0, bounds, sign):
    """Local refine of a sampled extremum.  `sign` +1 maximises, -1 minimises."""
    res = minimize(
        lambda x: -sign * fn(x), x0, method="L-BFGS-B", bounds=bounds,
        options=dict(maxiter=400, ftol=1e-12),
    )
    return sign * -res.fun, res.x


def extremes(fn, bounds, rng, n_sample, n_seed=8, want=("max", "min")):
    """Sample then polish.  `fn` maps an (n,) config to a scalar."""
    lo, hi = bounds[:, 0], bounds[:, 1]
    X = rng.uniform(lo, hi, size=(n_sample, len(lo)))
    v = np.array([fn(x) for x in X])
    out = {}
    order = np.argsort(v)
    if "max" in want:
        best, bx = -np.inf, None
        for i in order[-n_seed:]:
            val, x = _polish(fn, X[i], bounds, +1)
            if val > best:
                best, bx = val, x
        out["max"] = (float(best), bx)
    if "min" in want:
        worst, wx = np.inf, None
        for i in order[:n_seed]:
            val, x = _polish(fn, X[i], bounds, -1)
            if val < worst:
                worst, wx = val, x
        out["min"] = (float(worst), wx)
    out["samples"] = v
    return out


def clamped_limits(r: uk.Robot, names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Joint limits with the |limit| > pi placeholders clamped, and a warning list."""
    lim = r.limits(names)
    warn = []
    for i, n in enumerate(names):
        j = r.joints[n]
        if j.jtype not in ("revolute", "continuous"):
            continue
        # Only a span wider than a full turn is a placeholder (ARX/Aloha ship
        # +-10 rad).  A tight bound that merely grazes pi -- UR5 declares
        # [-3.142, 0] -- is real, and clamping must never WIDEN a range.
        if j.upper - j.lower > 2 * math.pi + 0.01:
            warn.append(
                f"{n}: URDF limit [{j.lower:+.2f},{j.upper:+.2f}] spans >2pi, "
                f"treated as unlimited and clamped to +-pi"
            )
            lim[i] = (-math.pi, math.pi)
    return lim, warn


# --------------------------------------------------------------------------- #
# per-embodiment measurement
# --------------------------------------------------------------------------- #


def measure_arm(key, cfg, rng, n_sample):
    r = uk.load(cfg["urdf"])
    n_lim = apply_joint_limits(r, cfg)
    if n_lim:
        print(f"    {key}: {n_lim} joint limits overridden from the embodiment config")
    names = cfg["joints"]
    missing = [n for n in names if n not in r.joints]
    if missing:
        raise KeyError(f"{key}: joints not in URDF: {missing}")
    base = r.joints[names[0]].parent
    lim, warn = clamped_limits(r, names)

    tcp = cfg.get("tcp")
    fingers = cfg.get("fingers")
    # TCP through the SAME tool_offset S5/S6 drive the chain with, so reach_tcp_m
    # and the base-search grid it scales are measured to the pad centre, not to
    # the finger origins (plan S9.22).
    T_tool = tool_offset(r, cfg) if (tcp is None and fingers) else None
    tcp_info = None
    if T_tool is not None:
        if cfg.get("hand_joints"):
            tcp_info = dict(mode="tip_link_origin_midpoint (dexterous hand)")
        else:
            ext, src = finger_extent(r, cfg)
            tcp_info = dict(mode="pad_centre", finger_extent_m=round(ext, 4),
                            finger_extent_source=src, pad_inset_m=PAD_INSET_M)
        tcp_info["flange_to_tcp_m"] = [round(float(v), 4) for v in T_tool[:3, 3]]

    def poses(x):
        q = dict(zip(names, x))
        Tb = r.fk_link(base, q)
        Tbi = np.linalg.inv(Tb)
        out = {}
        for link in ([cfg["flange"]] + ([tcp] if tcp else []) + (list(fingers) if fingers else [])):
            out[link] = (Tbi @ r.fk_link(link, q))[:3, 3]
        return out

    def tcp_pos(x):
        q = dict(zip(names, x))
        Tbi = np.linalg.inv(r.fk_link(base, q))
        if tcp:
            return (Tbi @ r.fk_link(tcp, q))[:3, 3]
        if T_tool is not None:
            return (Tbi @ r.fk_link(cfg["flange"], q) @ T_tool)[:3, 3]
        return (Tbi @ r.fk_link(cfg["flange"], q))[:3, 3]

    t0 = time.time()
    flange_fn = lambda x: float(np.linalg.norm(poses(x)[cfg["flange"]]))  # noqa: E731
    tcp_fn = lambda x: float(np.linalg.norm(tcp_pos(x)))  # noqa: E731
    radial_fn = lambda x: float(np.linalg.norm(poses(x)[cfg["flange"]][:2]))  # noqa: E731
    ef = extremes(flange_fn, lim, rng, n_sample, want=("max",))
    er = extremes(radial_fn, lim, rng, n_sample, want=("max",))
    et = extremes(tcp_fn, lim, rng, n_sample, want=("max",))

    # workspace AABB of the TCP, from the samples (cheap, reused)
    X = rng.uniform(lim[:, 0], lim[:, 1], size=(min(n_sample, 40000), len(names)))
    P = np.array([tcp_pos(x) for x in X])
    aabb = np.stack([P.min(0), P.max(0)])

    res = dict(
        key=key,
        urdf=cfg["urdf"],
        base_link=base,
        flange_link=cfg["flange"],
        arm_dof=len(names),
        reach_flange_m=round(ef["max"][0], 4),
        reach_radial_m=round(er["max"][0], 4),
        reach_tcp_m=round(et["max"][0], 4),
        reach_tcp_p99_m=round(float(np.percentile(et["samples"], 99)), 4),
        reach_tcp_median_m=round(float(np.median(et["samples"])), 4),
        workspace_aabb_m=[[round(v, 4) for v in aabb[0]], [round(v, 4) for v in aabb[1]]],
        workspace_diag_m=round(float(np.linalg.norm(aabb[1] - aabb[0])), 4),
        limit_warnings=warn,
        seconds=round(time.time() - t0, 1),
    )
    if "note" in cfg:
        res["note"] = cfg["note"]
    if tcp_info is not None:
        res["tcp"] = tcp_info

    # ---- gripper aperture -------------------------------------------------- #
    if fingers:
        # A finger joint moves ONE jaw and not the other.  Matching on j.child
        # alone misses UR5 (finger_left/right hang off a fixed joint below the
        # prismatic gripper_left/right links); matching on "subtree contains a
        # fingertip" over-matches every arm joint, since the whole arm carries
        # both jaws.  Requiring exactly one is what actually isolates the jaws.
        fj = [
            j.name
            for j in r.joints.values()
            if j.actuated and sum(f in r.subtree_links(j.child) for f in fingers) == 1
        ]
        flim, _ = clamped_limits(r, fj)
        pa = r.parent_joint[fingers[0]]

        def sep(x):
            q = dict(zip(fj, x))
            a = r.fk_link(fingers[0], q)[:3, 3]
            b = r.fk_link(fingers[1], q)[:3, 3]
            return float(np.linalg.norm(a - b))

        e = extremes(sep, flim, rng, 4000, n_seed=6)
        link_stroke = e["max"][0] - e["min"][0]
        joint_stroke = float(sum(flim[:, 1] - flim[:, 0]))
        res["gripper"] = dict(
            joints=fj,
            open_m=round(e["max"][0], 4),
            closed_m=round(e["min"][0], 4),
            stroke_from_links_m=round(link_stroke, 4),
            stroke_from_joint_ranges_m=round(joint_stroke, 4),
        )
        if link_stroke < 1e-4 < joint_stroke:
            res["gripper"]["defect"] = (
                "both finger joints translate along the same axis and the finger frames "
                "coincide: this URDF encodes the jaw offset in the mesh, not the joint "
                "origin, so link-frame separation is identically zero. Use "
                "stroke_from_joint_ranges_m."
            )
        elif abs(link_stroke - joint_stroke) > 0.15 * max(joint_stroke, 1e-9):
            res["gripper"]["warning"] = (
                f"link-frame stroke {link_stroke:.4f} m disagrees with the joint-range "
                f"sum {joint_stroke:.4f} m by >15%"
            )
        res["reach_offset_flange_to_tcp_m"] = round(
            float(np.linalg.norm(tcp_pos(et["max"][1]) - poses(et["max"][1])[cfg["flange"]])), 4
        )

    if key in SPEC_REACH:
        spec = SPEC_REACH[key]
        meas = res["reach_radial_m"] if spec["quantity"] == "radial" else res["reach_flange_m"]
        err = meas - spec["value"]
        res["spec_check"] = dict(
            published_reach_m=spec["value"],
            kind=spec["kind"],
            quantity=(
                "radial (xy) flange reach about the joint-1 axis"
                if spec["quantity"] == "radial"
                else "3-D flange distance from the arm base"
            ),
            measured_m=round(meas, 4),
            alternative_reading_m=round(
                res["reach_flange_m"] if spec["quantity"] == "radial" else res["reach_radial_m"], 4
            ),
            error_mm=round(err * 1000, 1),
            pass_=(bool(abs(err) < spec["tol"]) if spec["kind"] == "kinematic_max" else None),
        )

    # Generic optimiser sanity: the polished maximum must sit between the best
    # raw sample (lower bound) and the sum of chain offsets (triangle-inequality
    # upper bound -- reachable only if every link offset could be made colinear).
    ub = 0.0
    base_chain = set(r.chain_to(base))
    for jn in r.chain_to(cfg["flange"]):
        if jn in base_chain:
            continue  # below the arm base -- torso lift, mobile platform, etc.
        j = r.joints[jn]
        ub += float(np.linalg.norm(j.origin[:3, 3]))
        if j.jtype == "prismatic":
            ub += max(abs(j.lower), abs(j.upper))
    lb = float(ef["samples"].max())
    res["bound_check"] = dict(
        sample_lower_m=round(lb, 4),
        optimised_m=res["reach_flange_m"],
        chain_upper_m=round(ub, 4),
        pass_=bool(lb - 1e-6 <= res["reach_flange_m"] <= ub + 1e-6),
    )
    return res


def _tip_of(r: uk.Robot, base: str, keyword: str) -> str | None:
    """Deepest leaf link of one finger; prefers an explicit *_tip_* link."""
    sub = r.subtree_links(base)
    cand = [l for l in sub if keyword in l.lower() and not r.children.get(l)]
    if not cand:
        return None
    tips = [l for l in cand if "tip" in l.lower()]
    pool = tips or cand
    return max(pool, key=lambda l: len(r.chain_to(l)))


def measure_hand(key, cfg, rng, n_sample):
    r = uk.load(cfg["urdf"])
    base = cfg.get("base") or r.roots()[0]
    pref = cfg.get("joint_prefix")
    names = [
        j.name
        for j in r.joints.values()
        if j.actuated and j.child in set(r.subtree_links(base)) and (pref is None or j.name.startswith(pref))
    ]
    lim, warn = clamped_limits(r, names)
    tips = {f: _tip_of(r, base, f) for f in cfg["fingers"]}
    missing = [f for f, l in tips.items() if l is None]
    if missing:
        raise KeyError(f"{key}: no tip link found for {missing}")

    def P(x):
        q = dict(zip(names, x))
        Tbi = np.linalg.inv(r.fk_link(base, q))
        return {f: (Tbi @ r.fk_link(l, q))[:3, 3] for f, l in tips.items()}

    thumb = cfg["fingers"][0]
    index = cfg["fingers"][1]
    last = cfg["fingers"][-1]

    pinch = extremes(lambda x: float(np.linalg.norm(P(x)[thumb] - P(x)[index])), lim, rng, n_sample)
    spread = extremes(lambda x: float(np.linalg.norm(P(x)[index] - P(x)[last])), lim, rng, n_sample, want=("max",))
    # hand span: palm origin -> furthest fingertip, at the most-extended config
    span = extremes(lambda x: max(float(np.linalg.norm(v)) for v in P(x).values()), lim, rng, n_sample, want=("max",))

    return dict(
        key=key,
        urdf=cfg["urdf"],
        base_link=base,
        dof_independent=len(names),
        dof_mimic=sum(1 for j in r.joints.values() if j.movable and j.mimic_joint),
        links=len(r.links),
        joints=names,
        tip_links=tips,
        pinch_max_m=round(pinch["max"][0], 4),
        pinch_min_m=round(pinch["min"][0], 4),
        pinch_stroke_m=round(pinch["max"][0] - pinch["min"][0], 4),
        spread_max_m=round(spread["max"][0], 4),
        palm_to_tip_max_m=round(span["max"][0], 4),
        limit_warnings=warn,
    )


# --------------------------------------------------------------------------- #


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/ego2robot/robot_reach.json")
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--hand-samples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    report = dict(arms={}, hands={}, selfcheck={}, failures={})
    # --only re-measures a subset INTO the existing report instead of
    # replacing it, so re-running one arm cannot drop the others
    if a.only and os.path.exists(a.out):
        old = json.load(open(a.out))
        for k in ("arms", "hands", "selfcheck"):
            report[k] = dict(old.get(k, {}))
        print(f"merging into existing {a.out}")

    print("== FK self-check ==")
    seen = {}
    for name, cfg in list(ARMS.items()) + list(HANDS.items()):
        u = cfg["urdf"]
        if u in seen:
            continue
        r = uk.load(u)
        sc = uk.selfcheck(r, np.random.default_rng(a.seed + 1))
        seen[u] = sc
        worst = max(sc.values())
        flag = "OK " if worst < 1e-9 else "FAIL"
        print(f"  [{flag}] {worst:.2e}  {os.path.basename(u)}")
        report["selfcheck"][u] = {k: float(v) for k, v in sc.items()}
        if worst >= 1e-9:
            raise SystemExit(f"self-check failed on {u}: {sc}")

    print("\n== arms ==")
    for key, cfg in ARMS.items():
        if a.only and key not in a.only:
            continue
        try:
            res = measure_arm(key, cfg, rng, a.samples)
        except Exception as e:  # keep going; a broken model must not hide the rest
            report["failures"][key] = f"{type(e).__name__}: {e}"
            print(f"  {key:14s} FAILED {e}")
            continue
        report["arms"][key] = res
        g = res.get("gripper", {})
        stroke = g.get("stroke_from_links_m")
        if g.get("defect"):
            stroke = g["stroke_from_joint_ranges_m"]
        print(
            f"  {key:14s} dof={res['arm_dof']}  reach_flange={res['reach_flange_m']:.3f}  "
            f"radial={res['reach_radial_m']:.3f}  "
            f"reach_tcp={res['reach_tcp_m']:.3f}  stroke={stroke if stroke is not None else '-'}  "
            f"({res['seconds']}s)"
        )
        b = res["bound_check"]
        print(f"    bounds: sample {b['sample_lower_m']:.3f} <= opt {b['optimised_m']:.3f} "
              f"<= chain {b['chain_upper_m']:.3f} -> {'PASS' if b['pass_'] else 'VIOLATED'}")
        if "spec_check" in res:
            sp = res["spec_check"]
            verdict = "PASS" if sp["pass_"] else ("MISMATCH" if sp["pass_"] is False else "reference only")
            print(f"    anchor ({sp['kind']}): published {sp['published_reach_m']:.3f} m, "
                  f"measured {sp['measured_m']:.3f} m, delta {sp['error_mm']:+.1f} mm -> {verdict}")
        for w in res["limit_warnings"]:
            print(f"    warn: {w}")

    print("\n== hands ==")
    for key, cfg in HANDS.items():
        if a.only and key not in a.only:
            continue
        try:
            res = measure_hand(key, cfg, rng, a.hand_samples)
        except Exception as e:
            report["failures"][key] = f"{type(e).__name__}: {e}"
            print(f"  {key:14s} FAILED {e}")
            continue
        report["hands"][key] = res
        print(
            f"  {key:14s} dof={res['dof_independent']}(+{res['dof_mimic']} mimic)  "
            f"pinch={res['pinch_min_m']:.3f}..{res['pinch_max_m']:.3f}  "
            f"spread={res['spread_max_m']:.3f}  palm->tip={res['palm_to_tip_max_m']:.3f}"
        )

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {a.out}")
    if report["failures"]:
        print("FAILURES:", report["failures"])


if __name__ == "__main__":
    main()
