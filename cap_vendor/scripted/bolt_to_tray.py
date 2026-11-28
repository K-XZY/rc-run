"""Scripted expert for the public task `bolt_to_tray` (M30x100 bolt or M33 washer into the fixture tray).

Grasps (all top-down, recomputed from the live part pose every step):
* washer (lying flat): pinch across its 60 mm outside diameter, fingertips just above the table;
* bolt lying or leaning: pinch across the shank 45 mm from the head, fingers opening across the shank
  (horizontal, perpendicular to the bolt axis' horizontal direction);
* bolt standing on its head: pinch the shank 35 mm below its tip.
Carry above the fixture block (115 mm tall, between the spawn area and the tray), lower the part's
lowest point to just above the tray floor (a lying bolt turned along the tray's long side), release,
retreat up, park at GOAL_ARM_Q.
"""
from __future__ import annotations

import math

import numpy as np

from .core import (
    CLOSED,
    OPEN,
    Check,
    Grip,
    MoveTo,
    Park,
    PhaseExpert,
    Wait,
    down_R,
    finger_depths,
    nearest_yaw,
    q_ref,
    wrap,
)

HOVER_Z = 0.26  # TCP height above a part before the descent
CARRY_Z = 0.36  # TCP height while carrying over the block
TIP_CLEAR = 0.003  # fingertips this far above the table at the grasp
RELEASE_GAP = 0.010  # the held part's lowest point this far above the tray floor at release
SHANK_W, WASHER_W = 0.030, 0.060


def start_label(sim) -> str:
    """washer_flat | bolt_lying | bolt_leaning | bolt_standing, from the part's current pose."""
    name = sim.goals[0].part
    part = sim.env._parts[name].part
    if part.shape != "bolt":
        return f"{part.shape}_flat"
    u = sim.env.bolt_points(name)["axis"]  # body +x: toward the head
    tilt = math.degrees(math.acos(min(1.0, abs(float(u[2])))))
    if tilt < 10:
        return "bolt_standing"
    if tilt < 70:
        return "bolt_leaning"
    return "bolt_lying"


class BoltToTray(PhaseExpert):
    version = "scripted-0.1"

    def plan(self, sim):
        env = sim.env
        self.name = sim.goals[0].part
        self.shape = env._parts[self.name].part.shape
        self.label = start_label(sim)
        self.tray = env.seats["tray"]
        self._yaw = None  # finger yaw chosen at the hover, kept through the grasp
        w = WASHER_W if self.shape == "washer" else SHANK_W
        self.pad_d, self.tip_d = finger_depths(w)
        slow, fast = 0.08, 0.30
        return [
            MoveTo("hover", self._hover, OPEN, vmax=fast, tol_pos=0.006, tol_rot=0.04, max_steps=200),
            MoveTo("descend", self._grasp_pose, OPEN, vmax=slow, tol_pos=0.003, tol_rot=0.03, max_steps=150),
            Grip("close", CLOSED, min_steps=8, max_steps=40),
            Check("grasped", self._closed_on_part, on_fail="hover", grip=CLOSED),
            MoveTo("lift", self._lift, CLOSED, vmax=0.15, tol_pos=0.01, tol_rot=0.08, max_steps=150),
            Check("lifted", self._part_lifted, on_fail="hover", grip=OPEN),
            MoveTo("carry", self._carry, CLOSED, vmax=fast, tol_pos=0.008, tol_rot=0.05, max_steps=250),
            MoveTo("lower", self._lower, CLOSED, vmax=slow, tol_pos=0.004, tol_rot=0.05, max_steps=150),
            Grip("release", OPEN, min_steps=6, max_steps=30),
            Wait("settle", 4, OPEN),
            MoveTo("retreat", self._retreat, OPEN, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=120),
            Park("park"),
        ]

    # ---------------------------------------------------------- live geometry
    def _part(self, sim):
        return sim.part_pose(self.name)

    def _grasp_point(self, sim) -> tuple[np.ndarray, float | None]:
        """World pinch point on the part and the finger yaw it wants (None: any)."""
        pos, _R = self._part(sim)
        if self.shape != "bolt":
            return pos.copy(), None
        pts = sim.env.bolt_points(self.name)
        to_tip = pts["tip"] - pts["under_head"]
        to_tip = to_tip / np.linalg.norm(to_tip)
        if abs(float(to_tip[2])) > 0.94:  # standing: below the tip
            return pts["tip"] - 0.035 * to_tip, None
        g = pts["under_head"] + 0.045 * to_tip
        return g, math.atan2(to_tip[1], to_tip[0]) + math.pi / 2

    def _finger_yaw(self, sim, want):
        if self._yaw is None:
            q = q_ref(sim, self.ref)
            if want is None:
                _p, R = self.kin.fk(q)
                want = math.atan2(R[1, 1], R[0, 1])
            self._yaw = nearest_yaw(self.kin, q, want)
        return self._yaw

    def _hover(self, sim):
        self._yaw = None
        g, want = self._grasp_point(sim)
        yaw = self._finger_yaw(sim, want)
        return np.array([g[0], g[1], max(HOVER_Z, g[2] + self.pad_d + 0.12)]), down_R(yaw)

    def _grasp_pose(self, sim):
        g, want = self._grasp_point(sim)
        yaw = self._finger_yaw(sim, want)
        z = max(g[2] + self.pad_d, TIP_CLEAR + self.tip_d)
        return np.array([g[0], g[1], z]), down_R(yaw)

    def _tcp(self, sim):
        return self.kin.fk(q_ref(sim, self.ref))

    def _closed_on_part(self, sim) -> bool:
        return sim.obs.gripper > 0.12

    def _part_lifted(self, sim) -> bool:
        pos, _R = self._part(sim)
        return float(pos[2]) > 0.10 and sim.obs.gripper > 0.10

    def _lift(self, sim):
        p, R = self._tcp(sim)
        if not hasattr(self, "_lift_xy") or self.phases[self.i].t == 0:
            self._lift_xy = p[:2].copy()
            self._lift_R = R.copy()
        return np.array([self._lift_xy[0], self._lift_xy[1], CARRY_Z]), self._lift_R

    def _held_steep(self, sim) -> bool:
        if self.shape != "bolt":
            return True
        u = sim.env.bolt_points(self.name)["axis"]
        return abs(float(u[2])) > 0.7

    def _place_yaw(self, sim, R) -> float:
        """Finger yaw at the tray. A washer or a hanging bolt: fingers open along the tray's long side (clear
        of the block face and the walls). A horizontal bolt: its axis along the long side (fingers across)."""
        cur = math.atan2(R[1, 1], R[0, 1])
        long_axis = self.tray.yaw + math.pi / 2
        if self._held_steep(sim):
            d = wrap(long_axis - cur)
        else:
            pts = sim.env.bolt_points(self.name)
            u = pts["tip"] - pts["head"]
            d = wrap(long_axis - math.atan2(u[1], u[0]))
        if abs(d) > math.pi / 2:
            d = wrap(d + math.pi)
        return cur + d

    def _held_offset(self, sim):
        """TCP minus the held part's (centre xy, lowest z)."""
        p, R = self._tcp(sim)
        pos, _r = self._part(sim)
        if self.shape == "bolt":
            pts = sim.env.bolt_points(self.name)
            centre = 0.5 * (pts["head"] + pts["tip"])
            side = math.sqrt(max(0.0, 1 - float(pts["axis"][2]) ** 2))
            low = min(float(pts["head"][2]) - 0.0265 * side, float(pts["tip"][2]) - 0.015 * side)
        else:
            centre, low = pos, float(pos[2]) - 0.0025
        return p, R, np.array([p[0] - centre[0], p[1] - centre[1], p[2] - low])

    def _carry(self, sim):
        p, R, off = self._held_offset(sim)
        yaw = self._place_yaw(sim, R)
        c = np.array(self.tray.xy)
        return np.array([c[0] + off[0], c[1] + off[1], CARRY_Z]), down_R(yaw)

    def _lower(self, sim):
        """Frozen at the start of the phase: a part that shifts in the hand on contact is not chased."""
        if self.phases[self.i].t == 0:
            p, R, off = self._held_offset(sim)
            yaw = self._place_yaw(sim, R)
            c = np.array(self.tray.xy)
            z = self.tray.floor_z + RELEASE_GAP + off[2]
            # Fingertips stay above the tray walls (the fingers never enter the tray).
            z = max(z, self.tray.top_z + 0.004 + self.tip_d)
            self._low_tgt = (np.array([c[0] + off[0], c[1] + off[1], z]), down_R(yaw))
        return self._low_tgt

    def _retreat(self, sim):
        p, R = self._tcp(sim)
        if self.phases[self.i].t == 0:
            self._ret = (p.copy(), R.copy())
        p0, R0 = self._ret
        return np.array([p0[0], p0[1], CARRY_Z]), R0
