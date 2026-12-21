"""Minimal, dependency-free URDF kinematics.

Pure stdlib XML + numpy.  Exists because the cluster envs have no yourdfpy and we
refuse to mutate the shared torch env.  Scope is deliberately narrow: parse the
joint tree, resolve <mimic>, and do forward kinematics.  No meshes, no dynamics.

Correctness is not assumed -- `selfcheck()` re-derives every FK transform through
an independent code path and checks the rotation angle of each revolute joint
analytically.  `robot_reach.py` additionally anchors the result against the
published reach of Franka Panda (855 mm) and UR5 (850 mm).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- #
# small SE(3) helpers
# --------------------------------------------------------------------------- #


def rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw == R_z(y) @ R_y(p) @ R_x(r)."""
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def axis_angle_to_mat(axis: np.ndarray, theta: float) -> np.ndarray:
    """Rodrigues.  `axis` must already be unit-norm."""
    k = axis
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _origin(elem) -> np.ndarray:
    """Parse a <origin xyz rpy> child, defaulting to identity."""
    o = None if elem is None else elem.find("origin")
    if o is None:
        return np.eye(4)
    xyz = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
    rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()]
    return se3(rpy_to_mat(*rpy), np.asarray(xyz, dtype=np.float64))


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #


@dataclass
class Joint:
    name: str
    jtype: str  # revolute | continuous | prismatic | fixed | floating | planar
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    # <mimic joint="J" multiplier="m" offset="o">
    mimic_joint: str | None = None
    mimic_mult: float = 1.0
    mimic_off: float = 0.0

    @property
    def movable(self) -> bool:
        return self.jtype in ("revolute", "continuous", "prismatic")

    @property
    def actuated(self) -> bool:
        """Movable AND not slaved to another joint."""
        return self.movable and self.mimic_joint is None


@dataclass
class Robot:
    name: str
    links: list[str]
    joints: dict[str, Joint]
    children: dict[str, list[str]] = field(default_factory=dict)  # link -> [joint]
    parent_joint: dict[str, str] = field(default_factory=dict)  # link -> joint

    # -- structure ---------------------------------------------------------- #

    @property
    def actuated_names(self) -> list[str]:
        return [j.name for j in self.joints.values() if j.actuated]

    def roots(self) -> list[str]:
        return [l for l in self.links if l not in self.parent_joint]

    def base_link(self) -> str:
        r = self.roots()
        if len(r) != 1:
            raise ValueError(f"{self.name}: expected 1 root link, got {r}")
        return r[0]

    def chain_to(self, link: str) -> list[str]:
        """Joint names from the root down to `link`, in order."""
        out: list[str] = []
        cur = link
        while cur in self.parent_joint:
            jn = self.parent_joint[cur]
            out.append(jn)
            cur = self.joints[jn].parent
        return out[::-1]

    def subtree_links(self, link: str) -> list[str]:
        out, stack = [], [link]
        while stack:
            cur = stack.pop()
            out.append(cur)
            for jn in self.children.get(cur, []):
                stack.append(self.joints[jn].child)
        return out

    # -- kinematics --------------------------------------------------------- #

    def resolve(self, q: dict[str, float]) -> dict[str, float]:
        """Expand an actuated-joint dict into a value for every movable joint."""
        full = dict(q)
        # mimic chains are shallow in practice; iterate to a fixed point anyway
        for _ in range(8):
            changed = False
            for j in self.joints.values():
                if not j.movable or j.name in full:
                    continue
                if j.mimic_joint is None:
                    full[j.name] = 0.0
                    changed = True
                elif j.mimic_joint in full:
                    full[j.name] = j.mimic_mult * full[j.mimic_joint] + j.mimic_off
                    changed = True
            if not changed:
                break
        return full

    def joint_transform(self, j: Joint, value: float) -> np.ndarray:
        if j.jtype in ("revolute", "continuous"):
            return j.origin @ se3(axis_angle_to_mat(j.axis, value), np.zeros(3))
        if j.jtype == "prismatic":
            return j.origin @ se3(np.eye(3), j.axis * value)
        return j.origin.copy()  # fixed / unsupported -> rigid

    def fk(self, q: dict[str, float] | None = None) -> dict[str, np.ndarray]:
        """World (base-frame) pose of every link."""
        full = self.resolve(q or {})
        poses = {}
        for root in self.roots():
            poses[root] = np.eye(4)
            stack = [root]
            while stack:
                cur = stack.pop()
                for jn in self.children.get(cur, []):
                    j = self.joints[jn]
                    poses[j.child] = poses[cur] @ self.joint_transform(j, full.get(jn, 0.0))
                    stack.append(j.child)
        return poses

    def fk_link(self, link: str, q: dict[str, float] | None = None) -> np.ndarray:
        """FK for one link only -- walks just its chain.  Independent of `fk`."""
        full = self.resolve(q or {})
        T = np.eye(4)
        for jn in self.chain_to(link):
            T = T @ self.joint_transform(self.joints[jn], full.get(jn, 0.0))
        return T

    def limits(self, names: list[str], continuous_span: float = math.pi) -> np.ndarray:
        """(n, 2) lower/upper.  Continuous joints get [-span, span]."""
        out = np.zeros((len(names), 2))
        for i, n in enumerate(names):
            j = self.joints[n]
            if j.jtype == "continuous" or not np.isfinite([j.lower, j.upper]).all():
                out[i] = (-continuous_span, continuous_span)
            elif j.upper <= j.lower:  # unlimited revolute declared without limits
                out[i] = (-continuous_span, continuous_span)
            else:
                out[i] = (j.lower, j.upper)
        return out


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #


def load(path: str) -> Robot:
    root = ET.parse(path).getroot()
    links = [l.get("name") for l in root.findall("link")]
    joints: dict[str, Joint] = {}
    for je in root.findall("joint"):
        name = je.get("name")
        jtype = je.get("type")
        parent = je.find("parent").get("link")
        child = je.find("child").get("link")
        ax = je.find("axis")
        axis = np.array(
            [float(v) for v in ((ax.get("xyz") if ax is not None else None) or "1 0 0").split()],
            dtype=np.float64,
        )
        n = np.linalg.norm(axis)
        axis = axis / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])
        lim = je.find("limit")
        lower = float(lim.get("lower", "0")) if lim is not None else 0.0
        upper = float(lim.get("upper", "0")) if lim is not None else 0.0
        mim = je.find("mimic")
        joints[name] = Joint(
            name=name,
            jtype=jtype,
            parent=parent,
            child=child,
            origin=_origin(je),
            axis=axis,
            lower=lower,
            upper=upper,
            mimic_joint=mim.get("joint") if mim is not None else None,
            mimic_mult=float(mim.get("multiplier", "1")) if mim is not None else 1.0,
            mimic_off=float(mim.get("offset", "0")) if mim is not None else 0.0,
        )

    r = Robot(name=root.get("name") or "robot", links=links, joints=joints)
    for j in joints.values():
        r.children.setdefault(j.parent, []).append(j.name)
        if j.child in r.parent_joint:
            raise ValueError(f"{r.name}: link {j.child} has two parent joints")
        r.parent_joint[j.child] = j.name
    # links may be referenced by joints without a <link> element of their own
    known = set(links)
    for j in joints.values():
        for l in (j.parent, j.child):
            if l not in known:
                known.add(l)
                r.links.append(l)
    return r


# --------------------------------------------------------------------------- #
# self-check
# --------------------------------------------------------------------------- #


def selfcheck(r: Robot, rng: np.random.Generator, n: int = 24) -> dict:
    """Re-derive FK by an independent path and verify SE(3) invariants.

    1. tree-walk `fk` vs per-link chain-walk `fk_link`  (different code paths)
    2. every rotation orthonormal with det +1
    3. each revolute joint's parent->child rotation has angle exactly |q|
    4. mimic values satisfy multiplier*parent + offset
    5. q=0 FK equals the pure-origin composition
    """
    names = r.actuated_names
    lo, hi = r.limits(names).T
    worst_path = worst_orth = worst_ang = worst_mimic = worst_zero = 0.0

    for _ in range(n):
        q = dict(zip(names, rng.uniform(lo, hi)))
        full = r.resolve(q)
        poses = r.fk(q)

        for link, T in poses.items():
            worst_path = max(worst_path, float(np.abs(T - r.fk_link(link, q)).max()))
            R = T[:3, :3]
            worst_orth = max(
                worst_orth,
                float(np.abs(R @ R.T - np.eye(3)).max()),
                abs(float(np.linalg.det(R)) - 1.0),
            )

        for j in r.joints.values():
            if j.jtype != "revolute" and j.jtype != "continuous":
                continue
            if j.parent not in poses or j.child not in poses:
                continue
            Rrel = (np.linalg.inv(poses[j.parent] @ j.origin) @ poses[j.child])[:3, :3]
            ang = math.acos(max(-1.0, min(1.0, (np.trace(Rrel) - 1.0) / 2.0)))
            # acos gives the PRINCIPAL angle in [0, pi]; a joint driven past pi
            # (ARX/Aloha declare +-10 rad placeholder limits) wraps, so compare
            # against the wrapped magnitude, not the raw command
            wrapped = abs((full[j.name] + math.pi) % (2 * math.pi) - math.pi)
            worst_ang = max(worst_ang, abs(ang - wrapped))
            if j.mimic_joint is not None:
                want = j.mimic_mult * full[j.mimic_joint] + j.mimic_off
                worst_mimic = max(worst_mimic, abs(full[j.name] - want))

    zero = r.fk({})
    for link in r.links:
        chain = r.chain_to(link)
        # a mimic with a non-zero offset is *not* at 0 when its driver is, so the
        # origins-only reference does not apply to links below one
        if any(r.joints[jn].mimic_off != 0.0 for jn in chain):
            continue
        T = np.eye(4)
        for jn in chain:
            T = T @ r.joints[jn].origin  # origins only -- no joint motion at all
        if link in zero:
            worst_zero = max(worst_zero, float(np.abs(T - zero[link]).max()))

    return {
        "fk_path_agreement": worst_path,
        "orthonormality": worst_orth,
        "revolute_angle": worst_ang,
        "mimic_law": worst_mimic,
        "zero_cfg_vs_origins": worst_zero,
    }
