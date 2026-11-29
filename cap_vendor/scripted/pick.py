"""Pick skill: grasp any kit part (bolt, nut, washer) in any start pose, lift it, report how it is held.

    skill = PickSkill(ex, sim, part_name, prefix="g0:")
    phases = skill.phases()          # hover, descend, close, check, lift, check (retries jump to hover)
    ...after the phases ran: skill.held  -> Held(...)

Sizes come from the engine's kit (`sim.env._parts[name].part`, loaded from
assets/fasteners/manifest.json). Every target is recomputed from the live part pose each step.

Grasps (all top-down; fingers pre-shaped to the part width + 25 mm before the descent):
* bolt lying or leaning: across the shank, 45 % of the shank from the head (at most 45 mm), fingers
  opening across the bolt axis' horizontal direction;
* bolt standing on its head: across the shank below the tip (pads may also take the head on short bolts);
* nut flat: across two flats; nut on a side flat: across its two faces (along its axis);
* washer flat: across the outside diameter, fingertips just above the table.
The free finger yaw (washer, standing bolt) is chosen clear of the other parts on the table.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import (
    CLOSED,
    OPEN,
    Check,
    Grip,
    MoveJTo,
    MoveTo,
    Wait,
    down_R,
    finger_depths,
    grip_cmd_for_gap,
    q_ref,
    retime,
    wrap,
)

HOVER_Z = 0.26
LIFT_Z = 0.36  # TCP height after the lift: clears the 115 mm fixture block with a hanging part
PRESHAPE_MARGIN = 0.025
PRESHAPE_THIN = PRESHAPE_MARGIN  # 8 mm was tried: tg002 39 -> 31 of 40, jitter 8 flips/s
SQUEEZE = 0.10  # grasp command = command for the part width minus this
SQUEEZE_THIN = 0.035  # thin washers: a hard squeeze wedges them out from under the pad edges
TILT_AWAY = math.radians(25.0)  # approach tilt away from the block for a part right beside it
# Thick (M24+) washers pinched across the rim: the pads meet the rim at heights ~4 mm apart, so the squeeze is
# a couple that turns the washer in the pinch (M33: 4 deg at the lift, ~10 deg and dropped on a long carry from
# the front right at 0.10). A softer squeeze held all of them flat enough.
SQUEEZE_WASHER = 0.04
CLOSE_RAMP_THIN = 0.02  # small thin washers: gripper command step per tick during the close
CLOSE_RAMP_OD = 0.032  # ... for washers under this outer diameter
SQUEEZE_AIR = SQUEEZE_THIN  # 0.08 once lifted was tried: the firmer squeeze wedged the washer out mid-carry


@dataclass
class Held:
    name: str
    shape: str
    width: float
    p_rel: np.ndarray  # part body origin in the TCP frame
    R_rel: np.ndarray  # part body rotation in the TCP frame
    axis_g: np.ndarray  # the part's main axis in the TCP frame (bolt: toward the head; nut/washer: body z)
    grasp: str  # which grasp was used


def part_of(sim, name):
    return sim.env._parts[name].part


def main_axis(sim, name) -> np.ndarray:
    _p, R = sim.part_pose(name)
    return R[:, 0] if part_of(sim, name).shape == "bolt" else R[:, 2]


def lowest_z(sim, name) -> float:
    """Lowest world z of the part's collider cylinders."""
    pos, R = sim.part_pose(name)
    low = math.inf
    for c in part_of(sim, name).colliders:
        a = R[:, 0] if c.along == "x" else R[:, 2]
        centre = pos + R @ np.asarray(c.pos, float)
        az = abs(float(a[2]))
        low = min(low, float(centre[2]) - c.half * az - c.radius * math.sqrt(max(0.0, 1.0 - az * az)))
    return low


def start_state(sim, name) -> str:
    """bolt_lying | bolt_leaning | bolt_standing | nut_flat | nut_on_edge | washer_flat (live pose)."""
    shape = part_of(sim, name).shape
    a = main_axis(sim, name)
    tilt = math.degrees(math.acos(min(1.0, abs(float(a[2])))))
    if shape == "bolt":
        return "bolt_standing" if tilt < 10 else ("bolt_leaning" if tilt < 70 else "bolt_lying")
    if shape == "nut":
        return "nut_flat" if tilt < 30 else "nut_on_edge"
    return f"{shape}_flat" if tilt < 30 else f"{shape}_tilted"


class PickSkill:
    def __init__(self, ex, sim, name: str, prefix: str = "", bolt_grip: str = "mid"):
        """bolt_grip: "mid" (45 % of the shank from the head) or "tip" (17 mm from the tip, for `stand`:
        the bolt then hangs head down far below the fingers). A leaning bolt is always taken mid-shank."""
        self.ex, self.name, self.prefix, self.bolt_grip = ex, name, prefix, bolt_grip
        self.part = part_of(sim, name)
        self.shape = self.part.shape
        self.others = [n for n in sim.env._parts if n != name and
                       (n in {tp.name for tp in sim.env.task.parts} or n in sim.env.active_clutter)]
        self.held: Held | None = None
        self._yaw = None
        self._plan = None

    # ------------------------------------------------------------ grasp choice
    def grasp(self, sim) -> dict:
        """Live grasp: pinch point (world), wanted yaw (None: free), pad width, fingertip clearance, kind."""
        p = self.part
        pos, R = sim.part_pose(self.name)
        if self.shape == "bolt":
            pts = sim.env.bolt_points(self.name)
            to_tip = pts["tip"] - pts["under_head"]
            to_tip /= np.linalg.norm(to_tip)
            if float(to_tip[2]) > 0.94:  # standing on its head
                g = pts["tip"] - min(0.035, 0.4 * p.length) * to_tip
                return dict(point=g, yaw=None, width=p.diameter, clear=0.003, kind="bolt_standing")
            g = pts["under_head"] + min(0.045, 0.45 * p.length) * to_tip
            if self.bolt_grip == "tip" and abs(float(to_tip[2])) < 0.34:  # lying (not leaning)
                g = pts["tip"] - 0.017 * to_tip
            elif abs(float(to_tip[2])) >= 0.34:  # leaning on the block: keep the pads off its face
                # the tip rests on the face; a pad (13.5 mm half width along the bolt) needs 21.5 mm of
                # horizontal room, so grip at least 21.5 mm / sin(tilt) + 5 mm down from the tip, never
                # closer than 8 mm to the head (a pad striking the face spiked the flange to 0.62 m/s)
                horiz = max(math.hypot(to_tip[0], to_tip[1]), 0.2)
                s_tip = min(max(0.55 * p.length, 0.0215 / horiz + 0.005), p.length - 0.008)
                g = pts["tip"] - s_tip * to_tip
            yaw = math.atan2(to_tip[1], to_tip[0]) + math.pi / 2
            return dict(point=g, yaw=yaw, width=p.diameter, clear=0.003, kind="bolt_side")
        if self.shape == "nut":
            a = R[:, 2]
            if abs(float(a[2])) > 0.7:  # flat: across two flats (flat normals at body x + k*60 deg)
                base = math.atan2(R[1, 0], R[0, 0])
                # Across two corners (30 deg off a flat normal) only when no flat grasp keeps the fingers
                # off the fixture (a nut dropped right beside the block): _choose_yaw sets _corner_pick.
                corner = getattr(self, "_corner_pick", False)
                return dict(point=pos.copy(), yaw=[base + k * math.pi / 3 for k in range(3)],
                            corner_yaw=[base + math.pi / 6 + k * math.pi / 3 for k in range(3)],
                            width=p.across_flats * (2.0 / math.sqrt(3.0) if corner else 1.0),
                            clear=min(0.0015, 0.3 * p.thickness), kind="nut_flat")
            # on a side flat: across its two faces (fingers along the axis); beside the block, where the axis
            # may point at it, across two corners instead (fingers across the axis, width 2 AF / sqrt 3)
            corner = getattr(self, "_corner_pick", False)
            ax = math.atan2(a[1], a[0])
            return dict(point=pos.copy(), yaw=[ax], corner_yaw=[ax + math.pi / 2],
                        width=p.across_flats * 2.0 / math.sqrt(3.0) if corner else p.thickness, clear=0.003,
                        kind="nut_edge")
        # Thin washers (< 4 mm): fingertips 0.5 mm into the table's soft contact, so the pad edge sits below
        # the washer's mid-plane; higher, the pads ride up over its rim and press it down instead.
        clear = -0.002 if p.thickness < 0.004 else float(np.clip(0.35 * p.thickness, 0.0008, 0.003))
        return dict(point=pos.copy(), yaw=None, width=p.outer_diameter, clear=clear, kind="washer_flat")

    def _clutter_cost(self, sim, point, yaw) -> float:
        """Smallest distance from the two open finger pads (pre-shaped) to any other part's outline."""
        gap = self._gap
        d = np.array([math.cos(yaw), math.sin(yaw)])
        pads = [point[:2] + s * (0.5 * gap + 0.01) * d for s in (-1, 1)]
        best = math.inf
        for n in self.others:
            q, _ = sim.part_pose(n)
            r = part_of(sim, n).footprint
            for pad in pads:
                best = min(best, float(np.linalg.norm(q[:2] - pad)) - r)
        return best

    def _fixture_cost(self, sim, point, yaw) -> float:
        """Smallest distance (m) from the open finger pads' outline (27 mm wide, 7.4 mm thick, plus 4 mm for
        the finger links) to the fixture footprint. A part on the table right beside the block (where a
        dropped part often lands) can only be taken with the fingers opening along the block face."""
        if lowest_z(sim, self.name) > 0.03:  # the part is on the fixture itself: its footprint is no obstacle
            return 1.0
        if self.shape == "bolt" and start_state(sim, self.name) != "bolt_lying":
            return 1.0  # a leaning or standing bolt is taken high on its shank, above the block's influence
        fx = sim.env.fixture_pose
        gap = self._gap
        d = np.array([math.cos(yaw), math.sin(yaw)])
        e = np.array([-d[1], d[0]])  # along the pad width
        best = math.inf
        # the finger envelope: pads (7.4 mm thick, 27 mm wide) and the links above them, which reach
        # ~12 mm further out and ~15 mm to each side of the pad centre line
        for sgn in (-1, 1):
            for off_d in (0.5 * gap, 0.5 * gap + 0.0074 + 0.012):
                for off_e in (-0.017, 0.0, 0.017):
                    c = np.asarray(point[:2], float) + sgn * off_d * d + off_e * e
                    best = min(best, fx.distance(c))
        return best

    def _choose_yaw(self, sim, g) -> float:
        q = q_ref(sim, self.ex.ref)
        _p, Rq = self.ex.kin.fk(q)
        cur = math.atan2(Rq[1, 1], Rq[0, 1])
        want = g["yaw"]
        corner = set()
        if want is None:
            cands = [cur + math.radians(a) for a in range(-90, 91, 15)]
        elif isinstance(want, list):
            cands = list(want)
            if g.get("corner_yaw"):
                corner = set(range(len(cands), len(cands) + len(g["corner_yaw"])))
                cands += list(g["corner_yaw"])
        else:
            cands = [want]
        # Fingers are symmetric: each candidate also as +pi. Score: wrist camera clear of the fixture
        # (counts most below 8 cm), fingers clear of other parts, then a small wrist turn.
        from .camcheck import cam_clearance_at
        best, best_score = cur, -math.inf
        tcp = np.array([g["point"][0], g["point"][1], g["point"][2] + self.pad_d])
        # head_on_x (set by a reorient that will turn a lying bolt head down from the side): only the yaw
        # with the head on the gripper's +x side, so after the turn the wrist camera is above the hand
        both = not (getattr(self, "head_on_x", False) and g.get("kind") == "bolt_side")
        best_corner = False
        for ci, c0 in enumerate(cands):
            for c in ((cur + wrap(c0 - cur), cur + wrap(c0 + math.pi - cur)) if both else (cur + wrap(c0 - cur),)):
                clear = min(self._clutter_cost(sim, g["point"], c), 0.03)
                fixture = self._fixture_cost(sim, g["point"], c)
                clear = min(clear, 0.03) if fixture >= 0.005 else -1.0  # a finger over the block: never
                from . import camcheck
                cam = 10.0 * min(camcheck.cam_clearance_at(sim, tcp, down_R(c)), 0.06) if camcheck.CAMERA_AWARE \
                    else 0.6
                score = cam + clear * 10.0 - 0.05 * abs(c - cur) - (0.5 if ci in corner else 0.0)
                if score > best_score:
                    best, best_score, best_corner = c, score, ci in corner
        self._corner_pick = best_corner
        # No upright grasp keeps the finger envelope off the fixture (a part right beside the block): tilt the
        # approach away from the block, fingers opening along its face.
        self._tilt = None
        if lowest_z(sim, self.name) <= 0.03 and self._fixture_cost(sim, g["point"], best) < 0.005:
            n = self._away_from_fixture(sim, g["point"])
            if n is not None:
                along = math.atan2(-n[0], n[1])  # opening direction parallel to the face
                c_best, d_best = best, -1.0
                for c0 in cands:
                    for c in (cur + wrap(c0 - cur), cur + wrap(c0 + math.pi - cur)):
                        dd = abs(math.cos(c - along))
                        if dd > d_best:
                            c_best, d_best = c, dd
                best, self._tilt = c_best, (n, TILT_AWAY)
        return best

    def _away_from_fixture(self, sim, point):
        """Horizontal unit vector from the fixture footprint toward `point` (None inside it)."""
        fx = sim.env.fixture_pose
        loc = fx.to_local(point[:2])
        from rc_engine.tasks.fixture import HALF_FOOTPRINT
        hx, hy = HALF_FOOTPRINT
        clamped = np.array([np.clip(loc[0], -hx, hx), np.clip(loc[1], -hy, hy)])
        v = loc - clamped
        if np.linalg.norm(v) < 1e-6:
            return None
        v = v / np.linalg.norm(v)
        c, s_ = math.cos(fx.yaw), math.sin(fx.yaw)
        w = np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])
        return np.array([w[0], w[1], 0.0])

    def _R(self, yaw):
        """Grasp orientation: top-down, or tilted away from the fixture (TILT_AWAY about the opening axis)."""
        R = down_R(yaw)
        tilt = getattr(self, "_tilt", None)
        if not tilt:
            return R
        n, th = tilt
        axis = np.cross(np.array([0.0, 0.0, -1.0]), -n)  # turns the approach from straight down toward -n
        nrm = np.linalg.norm(axis)
        if nrm < 1e-6:
            return R
        axis = axis / nrm
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        Rot = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        return Rot @ R

    # ------------------------------------------------------------ targets
    def _setup(self, sim):
        g = self.grasp(sim)
        # Thin washers: a narrow pre-shape, so the fingertips are already down at the table when the pads
        # reach the rim (closing from 25 mm wider, the tips sweep 3 mm down and the pad edges catch only the
        # rim's top: the washer then sits 20-30 deg tilted in the pinch).
        thin = self.shape == "washer" and self.part.thickness < 0.004
        self._width = g["width"]
        self._gap = g["width"] + (PRESHAPE_THIN if thin else PRESHAPE_MARGIN)
        self.preshape = min(OPEN, grip_cmd_for_gap(self._gap))
        self.pad_d, self.tip_d = finger_depths(g["width"])
        return g

    def _hover(self, sim):
        # A retry with the part still at the hand (stuck between the open fingers, or not yet fallen): rise
        # straight up and let it go, instead of chasing it with the hand.
        g = self._setup(sim)  # (sets the pre-shape the grip reads, even when this step only rises)
        p_now, R_now = self.ex.kin.fk(q_ref(sim, self.ex.ref))
        pos_now, _ = sim.part_pose(self.name)
        if lowest_z(sim, self.name) > 0.03 and np.linalg.norm(pos_now - p_now) < 0.2:
            return np.array([p_now[0], p_now[1], max(p_now[2], HOVER_Z + 0.05)]), R_now
        # Over or near the fixture (a retry from the tray): rise above the block first; a straight line at
        # hover height runs the open fingers into the block's side.
        # decided at phase entry only (re-deciding every step toggled near the lean face)
        key = ("rise", self.ex.i, id(self.ex.phases[self.ex.i]))
        if self.ex.phases[self.ex.i].t == 0 or getattr(self, "_rise_key", None) != key:
            self._rise_key = key
            gxy = g["point"][:2]
            self._rise = (sim.env.fixture_pose.distance(p_now[:2]) < 0.03 and p_now[2] < LIFT_Z - 0.03
                          and float(np.linalg.norm(p_now[:2] - gxy)) > 0.10)
        if self._rise:
            if p_now[2] >= LIFT_Z - 0.01:
                self._rise = False
            else:
                return np.array([p_now[0], p_now[1], LIFT_Z]), R_now
        self._yaw = self._choose_yaw(sim, g)
        pt = g["point"]
        Rg = self._R(self._yaw)
        tcp = self._grasp_tcp(g, Rg)
        return np.array([tcp[0], tcp[1], max(HOVER_Z, tcp[2] + 0.12)]) - Rg[:, 2] * 0.0, Rg

    def _grasp_tcp(self, g, Rg):
        """TCP for the pinch at g["point"] with orientation Rg: pad centre on the point, fingertips kept
        g["clear"] above the table."""
        pt = np.asarray(g["point"], float)
        a = Rg[:, 2]  # approach
        tcp = pt - a * self.pad_d
        tip_z = tcp[2] + a[2] * self.tip_d  # a[2] < 0: the tips are below the TCP
        if tip_z < g["clear"]:
            tcp = tcp + np.array([0.0, 0.0, g["clear"] - tip_z])
        return tcp

    def _descend(self, sim):
        g = self._setup(sim)
        if self._yaw is None:
            self._yaw = self._choose_yaw(sim, g)
        self.kind = g["kind"]
        Rg = self._R(self._yaw)
        self._desc_tgt = (self._grasp_tcp(g, Rg), Rg)
        return self._desc_tgt

    def _pre_grip(self, sim) -> float:
        """The pre-shape; with core.SIM_GRIP_PRECLOSE, over the last millimetres of the descent (latched through the
        steady tick) the command that leaves core.PRECLOSE_CLEAR per side around the part. Not for thin washers,
        whose fingertips sweep down into the table as the fingers close (their close starts from the pre-shape)."""
        from . import core
        if not core.SIM_GRIP_PRECLOSE or (self.shape == "washer" and self.part.thickness < 0.004):
            return self.preshape
        ph = self.ex.phases[self.ex.i] if 0 <= self.ex.i < len(self.ex.phases) else None
        name = ph.name if ph is not None else ""
        if not name.endswith(("pick:descend", "pick:steady")):
            return self.preshape
        if name.endswith("pick:descend") and ph.t == 0:
            self._pre_near = False
        if not getattr(self, "_pre_near", False) and core.preclose_near(sim, getattr(self, "_desc_tgt", None)):
            self._pre_near = True
        if getattr(self, "_pre_near", False):
            return min(self.preshape, core.grip_cmd_for_gap(self._width + 2.0 * core.PRECLOSE_CLEAR))
        return self.preshape

    def _lift(self, sim):
        ph = self.ex.phases[self.ex.i]
        if ph.t == 0:
            p, R = self.ex.kin.fk(q_ref(sim, self.ex.ref))
            self._lift_tgt = (np.array([p[0], p[1], LIFT_Z]), R.copy())
        return self._lift_tgt

    def _squeeze(self, sim) -> float:
        """Close to a little inside the part width, not fully: the position-servoed fingers then press
        with a moderate force (a full close squeezes small nuts and washers out from under the pads)."""
        g = self.grasp(sim)
        squeeze = SQUEEZE
        if g["kind"] == "washer_flat" and self.part.thickness < 0.004:
            squeeze = SQUEEZE_THIN
        elif g["kind"] == "washer_flat":
            squeeze = SQUEEZE_WASHER
        elif g["width"] < 0.02:  # small nuts taken across their faces
            squeeze = 0.06
        self.hold_cmd = max(0.0, grip_cmd_for_gap(g["width"]) - squeeze)
        if g["kind"] == "washer_flat" and self.part.thickness < 0.004 and self.part.outer_diameter < CLOSE_RAMP_OD:
            # Small thin washers (M12, M16): the fingers close at CLOSE_RAMP_THIN per tick from the pre-shape,
            # not in one jump. Snapped shut, the first pad to arrive flipped an M12 washer up into the finger
            # gap (it rose 1 cm and wedged against one finger: tg002 spread 37/40). An M20 washer (37 mm) is
            # better snapped shut (tg019 40/40 -> 38/40 with the ramp).
            ph = self.ex.phases[self.ex.i]
            if ph.t == 0 or not hasattr(self, "_close_cmd"):
                self._close_cmd = float(grip_cmd_for_gap(getattr(self, "_gap", g["width"] + PRESHAPE_THIN)))
            self._close_cmd = max(self.hold_cmd, self._close_cmd - CLOSE_RAMP_THIN)
            return self._close_cmd
        return self.hold_cmd

    def hold(self, _sim=None) -> float:
        """The gripper command that keeps this part held (place skills use it as their grip_fn)."""
        return getattr(self, "hold_cmd", CLOSED)

    def _closed_on_part(self, sim) -> bool:
        # Closed on a part the underactuated fingers read below the free-air table (60 mm washer: 0.45 vs
        # 0.52); closed on nothing they read 0.073.
        width = self.grasp(sim)["width"]
        self.close_meas = float(sim.obs.gripper)
        return sim.obs.gripper > max(0.095, 0.5 * grip_cmd_for_gap(width))

    def _record(self, sim) -> bool:
        pos, R = sim.part_pose(self.name)
        p, Rt = self.ex.kin.fk(q_ref(sim, self.ex.ref))
        ok = lowest_z(sim, self.name) > 0.06 and sim.obs.gripper > 0.09
        if ok:
            width = self.grasp(sim)["width"]
            self.held = Held(self.name, self.shape, width, Rt.T @ (pos - p), Rt.T @ R,
                             Rt.T @ main_axis(sim, self.name), getattr(self, "kind", ""))
            if self.shape == "washer" and self.part.thickness < 0.004:
                # Off the table a thin washer no longer wedges out from under the pads: grip it firmly so it
                # does not pivot in the rim pinch on the way (it tilted 9-27 deg and missed an M16 shank).
                self.hold_cmd = max(0.0, grip_cmd_for_gap(width) - SQUEEZE_AIR)
        return ok

    # ------------------------------------------------------------ phases
    def phases(self):
        P = self.prefix

        def pre(_sim):
            return self._pre_grip(_sim)

        hover = MoveTo(P + "pick:hover", self._hover, OPEN, vmax=0.45, tol_pos=0.008, tol_rot=0.05, max_steps=200)
        # The fingertip height matters to the millimetre on thin parts (an M12 washer is 2.5 mm thick).
        # A thin-washer target is just inside the table contact: if the arm cannot quite get there the
        # timeout (60 steps) hands over to the close anyway.
        descend = MoveTo(P + "pick:descend", self._descend, OPEN, vmax=0.08, tol_pos=0.0008, tol_rot=0.02,
                         settle=0.003, max_steps=90)
        # one tick: the descent already ends with the measured arm settled (lag < 3 mrad); a longer wait here
        # is a pause the policy would learn
        steady = Wait(P + "pick:steady", 1)
        hover.grip_fn = descend.grip_fn = steady.grip_fn = pre
        # A joint-space transit (MoveJTo) before the hover was tried for far spread starts: its IK
        # solutions put the arm where the later lift stalled (washer picks fell from 100 % to 75 %).
        lift = MoveTo(P + "pick:lift", self._lift, CLOSED,
                      vmax=retime(0.15, "lift") if self.shape == "bolt" else 0.15,
                      tol_pos=0.01, tol_rot=0.08, max_steps=150, grip_fn=self.hold)
        lift.fuse = self.shape != "washer"  # (core.SIM_FUSE: a washer's lift ends on its target)
        return [
            hover,
            descend,
            steady,
            Grip(P + "pick:close", CLOSED, min_steps=8, max_steps=40, value_fn=self._squeeze),
            Check(P + "pick:grasped", self._closed_on_part, on_fail=P + "pick:hover", grip_fn=self.hold),
            lift,  # (a nut or a washer keeps the slow lift: a small nut slipped out on the retimed one, tg028 s14)
            Check(P + "pick:held", self._record, on_fail=P + "pick:hover", grip=OPEN),
        ]
