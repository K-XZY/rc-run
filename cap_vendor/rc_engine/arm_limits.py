from __future__ import annotations
import math
import os
import mujoco
import numpy as np
from .embodiment import ARM_JOINTS, GRIPPER_PREFIX, GRIPPERFRAME, HOME_Q
from .schema import ELBOW_SPEED_LIMIT, TCP_SPEED_LIMIT
ELBOW_BODY = 'forearm_link'
JOINT_STEP_CLAMP = 0.05
TCP_FORCE_LIMIT = 150.0
MOMENTUM_LIMIT = 25.0
POWER_LIMIT = 300.0
SAFETY_LIMITS = {'tcp_force_n': TCP_FORCE_LIMIT, 'momentum_kg_m_s': MOMENTUM_LIMIT, 'power_w': POWER_LIMIT}
SAFETY_STOP_ENV = 'RC_SAFETY_STOP'
SAFETY_STOP_MODES = ('measure', 'enforce')
SAFETY_PLANES = {'bottom': (2, -0.2, 1), 'left': (1, 0.45, -1), 'right': (1, -0.6, 1), 'back': (0, -0.5, 1), 'front': (0, 0.95, -1)}
BOX_BODIES = ('shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'tool0')
J1_RANGE = (HOME_Q[0] - math.radians(90.0), HOME_Q[0] + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
JOINT_RANGES = {'J1': (0, J1_RANGE), 'J3': (2, J3_RANGE)}
SPEED_BODIES = ('tool0',)
STOP_SPEED = 0.6

def safety_stop_mode() -> str:
    raw = os.environ.get(SAFETY_STOP_ENV, '').strip()
    mode = raw.lower() or 'measure'
    if mode not in SAFETY_STOP_MODES:
        raise ValueError(f"{SAFETY_STOP_ENV} must be one of {', '.join(SAFETY_STOP_MODES)} (or unset), got {raw!r}")
    return mode

def over_limit(means: dict[str, float]) -> tuple[str, float] | None:
    for key, limit in SAFETY_LIMITS.items():
        value = float(means.get(key, 0.0))
        if value > limit:
            return (key, value)
    return None

def joint_violation(q) -> tuple[str, float] | None:
    for name, (i, (lo, hi)) in JOINT_RANGES.items():
        if not lo <= q[i] <= hi:
            return (f'joint:{name}', math.degrees(float(q[i])))
    return None

def box_margin(points: np.ndarray, planes: dict=SAFETY_PLANES) -> float:
    return min((float((sign * (points[:, axis] - bound)).min()) for axis, bound, sign in planes.values()))

def plane_violation(points: np.ndarray) -> tuple[str, float] | None:
    for name, (axis, bound, sign) in SAFETY_PLANES.items():
        v = points[:, axis]
        worst = float(v.min() if sign > 0 else v.max())
        if sign * (worst - bound) < 0:
            return (f'plane:{name}', worst)
    return None

class SafetyBox:

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.bodies = np.array([model.body(b).id for b in BOX_BODIES])
        self.speed_bodies = [model.body(b).id for b in SPEED_BODIES]
        self.base = model.body('base_link').id
        self._v = np.zeros(6)

    def points(self, data: mujoco.MjData) -> np.ndarray:
        return data.xpos[self.bodies] - data.xpos[self.base]

    def speed(self, data: mujoco.MjData) -> float:
        top = 0.0
        for body in self.speed_bodies:
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, body, self._v, 0)
            top = max(top, float(np.linalg.norm(self._v[3:])))
        return top

    def check(self, data: mujoco.MjData) -> tuple[str, float] | None:
        if (out := (joint_violation(data.qpos[self.qadr]) or plane_violation(self.points(data)))):
            return out
        speed = self.speed(data)
        return ('speed:tcp', speed) if speed > STOP_SPEED else None

class SpeedScaler:

    def __init__(self, model: mujoco.MjModel, dt: float) -> None:
        self.model, self.dt = (model, float(dt))
        self.data = mujoco.MjData(model)
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.dofs = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.site = model.site(GRIPPERFRAME).id
        self.elbow = model.body(ELBOW_BODY).id
        self._jt = np.zeros((3, model.nv))
        self._je = np.zeros((3, model.nv))

    def speeds(self, target: np.ndarray, dq: np.ndarray) -> tuple[float, float]:
        m, d = (self.model, self.data)
        d.qpos[self.qadr] = target
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSite(m, d, self._jt, None, self.site)
        mujoco.mj_jacBody(m, d, self._je, None, self.elbow)
        dq = np.asarray(dq, dtype=float)
        tcp = float(np.linalg.norm(self._jt[:, self.dofs] @ dq)) / self.dt
        elbow = float(np.linalg.norm(self._je[:, self.dofs] @ dq)) / self.dt
        return (tcp, elbow)

    def scale_step(self, start: np.ndarray, dq: np.ndarray) -> tuple[float, bool, bool]:
        start = np.asarray(start, dtype=float)
        dq = np.asarray(dq, dtype=float)
        tcp, elbow = self.speeds(start + dq, dq)
        tcp_over, elbow_over = (tcp > TCP_SPEED_LIMIT, elbow > ELBOW_SPEED_LIMIT)
        if not (tcp_over or elbow_over):
            return (1.0, False, False)
        return (1.0 / max(tcp / TCP_SPEED_LIMIT, elbow / ELBOW_SPEED_LIMIT), tcp_over, elbow_over)

class SafetyMeter:

    def __init__(self, model: mujoco.MjModel, part_bodies: dict[str, int]) -> None:
        self.model = model
        gripper = np.array([(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or '').startswith(GRIPPER_PREFIX) for g in range(model.ngeom)])
        self.gripper_geom = gripper
        self.part_of_geom = {int(g): b for b in set(part_bodies.values()) for g in range(model.ngeom) if model.geom_bodyid[g] == b}
        self.robot_root = int(model.body_rootid[model.body('base_link').id])
        self.dofs = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.actuators = np.array([next((a for a in range(model.nu) if model.actuator_trnid[a, 0] == model.joint(j).id)) for j in ARM_JOINTS])
        self._f = np.zeros(6)

    def measure(self, data: mujoco.MjData) -> tuple[float, float, float]:
        m, d = (self.model, data)
        force = np.zeros(3)
        touched: set[int] = set()
        ncon = int(d.ncon)
        if ncon:
            geoms = np.asarray(d.contact.geom[:ncon])
            g1, g2 = (self.gripper_geom[geoms[:, 0]], self.gripper_geom[geoms[:, 1]])
            for i in np.flatnonzero(g1 != g2):
                mujoco.mj_contactForce(m, d, int(i), self._f)
                frame = np.asarray(d.contact.frame[i]).reshape(3, 3)
                world = frame.T @ self._f[:3]
                force += world if g2[i] else -world
                other = int(geoms[i, 0] if g2[i] else geoms[i, 1])
                if other in self.part_of_geom:
                    touched.add(self.part_of_geom[other])
        mujoco.mj_subtreeVel(m, d)
        root = self.robot_root
        momentum = float(m.body_subtreemass[root]) * d.subtree_linvel[root]
        for body in touched:
            momentum = momentum + float(m.body_mass[body]) * d.subtree_linvel[body]
        power = float(np.sum(np.abs(d.actuator_force[self.actuators] * d.qvel[self.dofs])))
        return (float(np.linalg.norm(force)), float(np.linalg.norm(momentum)), power)
