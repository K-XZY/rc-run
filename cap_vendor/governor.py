from __future__ import annotations
import math
import mujoco
import numpy as np
from rc_engine.embodiment import HOME_Q
DT = 0.05
SPEED_MAX = 0.45
MARGIN = 0.02
PLANES = {'bottom': (2, -0.2, 1), 'left': (1, 0.45, -1), 'right': (1, -0.6, 1), 'back': (0, -0.5, 1), 'front': (0, 0.95, -1)}
BOX_BODIES = ('shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'tool0')
ARM_JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
J1 = (HOME_Q[0] - math.radians(89.0), HOME_Q[0] + math.radians(89.0))
J3 = (math.radians(-159.0), math.radians(-31.0))

class Governor:

    def __init__(self, model: mujoco.MjModel, speed_max: float=SPEED_MAX, margin: float=MARGIN):
        self.m, self.d = (model, mujoco.MjData(model))
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.vadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.bodies = np.array([model.body(b).id for b in BOX_BODIES])
        self.base, self.tool0 = (model.body('base_link').id, model.body('tool0').id)
        self.jacp = np.zeros((3, model.nv))
        self.speed_max, self.margin = (speed_max, margin)

    def _margin(self, q) -> float:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        pts = self.d.xpos[self.bodies] - self.d.xpos[self.base]
        box = min((float((sg * (pts[:, ax] - bd)).min()) for ax, bd, sg in PLANES.values()))
        joints = min(q[0] - J1[0], J1[1] - q[0], q[2] - J3[0], J3[1] - q[2])
        return min(box, joints)

    def limit(self, q, dq) -> tuple[np.ndarray, dict]:
        q, dq = (np.asarray(q, float), np.asarray(dq, float))
        scale = 1.0
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_jacBody(self.m, self.d, self.jacp, None, self.tool0)
        v = float(np.linalg.norm(self.jacp[:, self.vadr] @ dq)) / DT
        if v > self.speed_max:
            scale = self.speed_max / v
        m_now = self._margin(q)
        floor = min(self.margin, m_now)
        if self._margin(q + scale * dq) < floor:
            lo, hi = (0.0, scale)
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if self._margin(q + mid * dq) >= floor:
                    lo = mid
                else:
                    hi = mid
            scale = lo
        return (scale * dq, {'scale': round(scale, 4), 'speed_pred': round(v * scale, 4), 'box_margin': round(m_now, 4)})
