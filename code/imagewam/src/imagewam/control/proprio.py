"""Per-arm proprioceptive features for the primitive action space.

    [0:3]   TCP xyz              metric, embodiment-agnostic
    [3:9]   6D rotation          embodiment-agnostic
    [9]     gripper, normalised  semantic state, not a morphology detail

Ten dimensions, and every one of them is free on any robot: this is forward
kinematics of the encoders, not a sensor.

NO JOINT ANGLES
---------------
An earlier draft had them; they are deliberately out.  Nothing in the output
depends on them -- waypoints are `dp` in the TCP frame, the anchor is in image
coordinates, the gripper is a scalar, and IK lives downstream outside the
model.  Putting them in would tie the INPUT to one morphology while the output
is already morphology-free: a 6-DoF ARX and a 7-DoF Franka have incompatible
joint vectors, their TCP poses are directly comparable.  Different joint counts
would also mean dimension masks, which is the variable-shape structure this
design keeps avoiding.  The argument for keeping them was reachability and
singularity avoidance -- real, but also exactly what binds a policy to one arm,
and in v1 an unreachable target is reported downstream as UNREACHABLE.

NO TCP IMAGE COORDINATES EITHER
-------------------------------
A draft carried the TCP projected into the head camera (u/W, v/H plus a valid
flag), on the theory that it puts "where I am" in the same units as the anchor.
Dropped, for a reason stronger than its marginal value:

    it was the ONLY thing that put hand-eye calibration on the real-robot
    DEPLOYMENT path.

Everything else needs calibration only at training time, in simulation, where
it is exact: the executor never reads the anchor (it moves by metric `dp` from
the current FK pose), and the slot RoPE consumes the model's own normalised
prediction without ever back-projecting it.  So the anchor's calibration
dependency ends at label construction -- unless proprio carries pixels, which
puts it back at inference.

The marginal value was weak anyway.  The head camera is FIXED here, so its
extrinsics are a constant the network absorbs into its weights; per-sample
correspondence points add nothing.  And the gripper is a large, salient object,
so the vision encoder can locate it in pixels on its own.  What vision cannot
provide is the METRIC TCP -- which is dims 0:3, and stays.

WHEN TO PUT IT BACK: a platform whose camera pose VARIES between episodes (a
mobile base, a head-mounted camera, a rig that gets re-mounted).  There the
pixel position is genuinely informative because it tells the model the current
camera-to-robot relationship, which no constant can capture.
"""

from __future__ import annotations

import numpy as np

PROPRIO_DIM_PER_ARM = 10
ARM_COLS = {"left": slice(0, 6), "right": slice(7, 13)}
GRIP_COL = {"left": 6, "right": 13}
SIDES = ("left", "right")

# field offsets, so a consumer never has to count
F_XYZ = slice(0, 3)
F_ROT6 = slice(3, 9)
F_GRIP = 9

#: OPT-IN joint angles, appended after the ten morphology-free dimensions.
#:
#: The block comment above says joint angles are deliberately out, and for the
#: shipped policy they stay out -- that argument is about an output that is
#: itself morphology-free. It does not survive the action-chunk ABLATIONS
#: (`PrimitiveSpec.action_head`), whose output IS a joint vector: asking a head
#: to emit joint commands while hiding the current joint configuration makes it
#: solve IK blind, and on a 6-DoF arm the TCP pose does not even determine the
#: elbow. That handicap would land entirely on the baseline and bias the
#: comparison toward the representation being defended, which is the one
#: outcome an ablation must not manufacture. pi-0 and friends feed the raw
#: state; so does this, when and only when the head is a chunk head.
#:
#: Appended rather than inserted, so every existing offset above still points
#: where it did and a 10-wide consumer reading a 16-wide vector's prefix is
#: still correct.
N_JOINTS_PER_ARM = 6
PROPRIO_DIM_WITH_JOINTS = PROPRIO_DIM_PER_ARM + N_JOINTS_PER_ARM
F_JOINTS = slice(PROPRIO_DIM_PER_ARM, PROPRIO_DIM_WITH_JOINTS)


def rot6d_of(R):
    return np.concatenate([R[:, 0], R[:, 1]])


def build_proprio(state_row, kin, with_joints: bool = False):
    """One raw joint vector -> [2, 10] per-arm features ([2, 16] with joints).

    By default the joints go in only to be turned into a TCP pose by FK; they
    are not part of the output, and no camera is involved. `with_joints=True`
    appends them raw -- see F_JOINTS for when that is the right thing and why it
    is not the default.
    """
    q = np.asarray(state_row, dtype=np.float64).reshape(-1)
    dim = PROPRIO_DIM_WITH_JOINTS if with_joints else PROPRIO_DIM_PER_ARM
    out = np.zeros((2, dim), dtype=np.float32)
    # The gripper channel is the one field taken RAW from the recorded state,
    # and its unit is embodiment-specific: RoboTwin records ~0-1, piper records
    # an opening PERCENTAGE 0-100. `ProprioNormalizer` standardises only the
    # TCP position, so an unscaled percentage would leave one proprio dimension
    # a hundred times larger than every other -- which does not crash, it just
    # makes the first layer spend its capacity on that one input. The scale
    # rides on the kinematics object so no call site has to thread it, and the
    # default leaves RoboTwin exactly as it was.
    gs = float(getattr(kin, "grip_scale", 1.0))
    for a, side in enumerate(SIDES):
        p, R = kin.fk(q[ARM_COLS[side]], side)
        out[a, F_XYZ] = p[0]
        out[a, F_ROT6] = rot6d_of(R[0])
        out[a, F_GRIP] = q[GRIP_COL[side]] / gs
        if with_joints:
            j = np.asarray(q[ARM_COLS[side]], dtype=np.float32).reshape(-1)
            if j.size != N_JOINTS_PER_ARM:
                raise ValueError(
                    "with_joints=True expects %d joints per arm, got %d for %s -- "
                    "this embodiment needs its own column map before a joint-space "
                    "action head can be trained on it."
                    % (N_JOINTS_PER_ARM, j.size, side))
            # Radians, UNSCALED. ProprioNormalizer touches only the TCP position
            # (see its docstring's exemption list) and joint angles are already
            # O(1) with a meaningful zero, so standardising them would buy the
            # same nothing it buys for the 6D rotation.
            out[a, F_JOINTS] = j
    return out


def build_proprio_batch(states, kin, with_joints: bool = False):
    return np.stack([build_proprio(s, kin, with_joints) for s in np.asarray(states)])

class ProprioNormalizer:
    """Conditioning fix for the proprio INPUT. Only the TCP position is touched.

    Measured on 480 sampled frames: TCP z has mean 0.918 and std 0.067 -- the
    mean is THIRTEEN TIMES the spread, so ~93% of what that input dimension
    contributes to the first layer is a constant the network has to learn to
    cancel before it can see the 7% that carries information.  The other two
    axes have the same problem more mildly.

    THREE DELIBERATE EXEMPTIONS
    ---------------------------
    * `rot6` is NOT rescaled.  It is already O(1), and per-dimension whitening
      would break the 6D parameterisation -- the same reason `SlotNormalizer`
      exempts the rotation dims of a waypoint row.  (And the same reason that
      exemption has to be narrow: applying it to the wrong rows is exactly how
      `duration` once ended up unnormalised and eating the whole slot loss.)
    * The gripper is NOT rescaled.  It is a semantic fraction where 0 means
      closed; shifting it would make "closed" some arbitrary number and the
      verb head reads it to choose GRASP vs PLACE.
    * The two arms SHARE one set of statistics.  Per-arm stats would map the
      same world point to different numbers for the left and the right arm --
      a per-arm coordinate frame -- and bimanual elements need the two arms'
      positions to be comparable.  The arm identity is already carried by
      `ProprioEncoder.arm_emb`, where it belongs.

    The scale is ONE number, not three: centring per axis removes the offset
    that is the actual problem, while an isotropic scale keeps a centimetre a
    centimetre in every direction rather than quietly making space anisotropic.
    """

    def __init__(self, center, scale: float, clip: float = 10.0):
        self.center = np.asarray(center, dtype=np.float32).reshape(3)
        self.scale = float(scale)
        self.clip = float(clip)

    def apply(self, proprio):
        """[..., 2, 10] -> a NEW array, xyz standardised.

        Out of place, and that is not a style choice.  `ref_xyz` -- the origin
        every waypoint target is measured from -- is a numpy VIEW of these same
        columns.  Normalising in place would rescale every label by 1/scale
        while the loss went on looking perfectly healthy.
        """
        out = np.array(proprio, dtype=np.float32, copy=True)
        z = (out[..., F_XYZ] - self.center) / max(1e-6, self.scale)
        out[..., F_XYZ] = np.clip(z, -self.clip, self.clip)
        return out

    def to_json(self):
        return {"center": self.center.tolist(), "scale": self.scale, "clip": self.clip}

    @staticmethod
    def from_json(d):
        return ProprioNormalizer(d["center"], float(d["scale"]), float(d.get("clip", 10.0)))

    @staticmethod
    def fit(samples):
        """`samples` [n, 2, P] (or [n, P]) of RAW proprio in metres.

        P is read from the data, not assumed: the joint-augmented vector
        (`build_proprio(..., with_joints=True)`) is 16 wide, and a hardcoded 10
        would silently RESHAPE it -- folding joint angles into the xyz columns
        of phantom extra samples and fitting the centre on them.
        """
        x = np.asarray(samples, dtype=np.float64)
        x = x.reshape(-1, x.shape[-1])
        xyz = x[:, F_XYZ]
        if xyz.shape[0] < 2:
            raise ValueError("ProprioNormalizer.fit needs at least 2 samples")
        sd = xyz.std(0)
        return ProprioNormalizer(xyz.mean(0), float(np.sqrt((sd ** 2).mean())))
