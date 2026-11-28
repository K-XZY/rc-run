"""Safety governor for ANY expert: scale each joint step so the arm stays inside the a4979fc safety box.

Contestant pack a4979fc stops a repetition (unsuccessful) on: flange (tool0) speed > 0.6 m/s, a joint origin
(shoulder .. wrist_3, tool0; base frame) outside the box planes, J1 outside HOME +- 90 deg, J3 outside
[-160, -30] deg (engine/rc_engine/arm_limits.py). Before each `sim.step`, the recorder passes the expert's dq
through `Governor.limit`, which scales the WHOLE step (direction kept) so that
  - the predicted tool0 speed |J_tool0(q) dq| / dt stays <= SPEED_MAX (0.45 m/s), and
  - at q + dq every joint origin stays MARGIN inside the planes and J1/J3 stay inside their ranges
    (if the current pose is already closer than MARGIN, the step may not move closer).
The experts are closed-loop, so a scaled step is corrected on the next call; it only slows execution.
The recorder stores the executed (scaled) dq, and the label is the reached state, so data stay consistent.

    gov = Governor(sim.model)
    dq_exec, info = gov.limit(q_now, dq)      # info: {"scale", "speed_pred", "box_margin"}
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from rc_engine.embodiment import HOME_Q

DT = 0.05
SPEED_MAX = 0.45
MARGIN = 0.02
PLANES = {"bottom": (2, -0.20, 1), "left": (1, 0.45, -1), "right": (1, -0.60, 1), "back": (0, -0.50, 1), "front": (0, 0.95, -1)}
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link", "tool0")
ARM_JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
J1 = (HOME_Q[0] - math.radians(89.0), HOME_Q[0] + math.radians(89.0))
J3 = (math.radians(-159.0), math.radians(-31.0))


class Governor:
    def __init__(self, model: mujoco.MjModel, speed_max: float = SPEED_MAX, margin: float = MARGIN):
        self.m, self.d = model, mujoco.MjData(model)
        self.qadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in ARM_JOINTS])
        self.vadr = np.array([model.jnt_dofadr[model.joint(j).id] for j in ARM_JOINTS])
        self.bodies = np.array([model.body(b).id for b in BOX_BODIES])
        self.base, self.tool0 = model.body("base_link").id, model.body("tool0").id
        self.jacp = np.zeros((3, model.nv))
        self.speed_max, self.margin = speed_max, margin

    def _margin(self, q) -> float:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        pts = self.d.xpos[self.bodies] - self.d.xpos[self.base]
        box = min(float((sg * (pts[:, ax] - bd)).min()) for ax, bd, sg in PLANES.values())
        joints = min(q[0] - J1[0], J1[1] - q[0], q[2] - J3[0], J3[1] - q[2])  # radians; ~ metres at 1 m reach
        return min(box, joints)

    def limit(self, q, dq) -> tuple[np.ndarray, dict]:
        q, dq = np.asarray(q, float), np.asarray(dq, float)
        scale = 1.0
        # speed: tool0 linear velocity predicted from the Jacobian at q
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_jacBody(self.m, self.d, self.jacp, None, self.tool0)
        v = float(np.linalg.norm(self.jacp[:, self.vadr] @ dq)) / DT
        if v > self.speed_max:
            scale = self.speed_max / v
        # box and joint ranges at the end of the step
        m_now = self._margin(q)
        floor = min(self.margin, m_now)  # already inside the margin: may not get closer
        if self._margin(q + scale * dq) < floor:
            lo, hi = 0.0, scale
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                if self._margin(q + mid * dq) >= floor:
                    lo = mid
                else:
                    hi = mid
            scale = lo
        return scale * dq, {"scale": round(scale, 4), "speed_pred": round(v * scale, 4), "box_margin": round(m_now, 4)}
