"""Tray place skills: `sort` (the held part into the tray, any pose) and `stand` (a bolt on its head).

Two-part form (current; scripted.reorient): sort_phases / stand_phases(ex, sim, goal, prefix) ->
(phases, Reorient). Reorient to the canonical pre-place state over the tray slot (fingers along the tray's
long side; washer/nut flat, bolt head down, reference point 5-6 cm over the floor), then a straight
vertical drop, release, retreat. SortSkill / StandSkill below are the first, single-part versions.

    SortSkill(ex, sim, goal, pick, prefix).phases()   after PickSkill(...) phases
    StandSkill(ex, sim, goal, pick, prefix).phases()  pick with PickSkill(..., bolt_grip="tip")

sort: carry over the tray slot the engine would seat the part in (tabletop seated_pose), turned so a
horizontal bolt lies along the tray's long side and otherwise the fingers open along it (clear of the
block face and the side walls); lower until the part's lowest point is 10 mm over the floor, fingertips
never below the wall tops; release; retreat up.

stand: in the air, turn the gripper so the held bolt hangs head down with the approach horizontal toward
the block (palm over the open front side); lower the head to 6 mm over the tray floor; release; back the
fingers out along the approach; retreat up. A bolt already held head down (picked standing) stays top-down.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .core import (OPEN, CLOSED, TABLE_GUARD, ZERO, Check, Grip, MoveTo, Phase, Wait, down_R, finger_depths,
                   gripper_meas, hold_dq, q_ref, wrap)
from .pick import LIFT_Z, lowest_z, main_axis, part_of

RELEASE_GAP = 0.010
STAND_GAP = 0.006


def _slot_xy(sim, goal) -> np.ndarray:
    env = sim.env
    slots = env._tray_slots()
    pos, _q = env.seated_pose(goal, *slots.get(goal.part, (0, 1)))
    return np.array(pos[:2], float)


# The tray's back wall is the block's front face (115 mm tall). Over the slot, the opened fingers' upper links reach
# the block's top front edge (gripper/left_follower on fixture_box_81: 40-60 N through every drop and release in
# bolt_to_tray, impacts to 188 N; a stiffer real servo turns that into a protective stop). The hover and drop
# point moves this far from the block, toward the tray's open front (containment is pass/fail). Bolts and flat
# parts apart: a washer is released with the hand wide open, and the opening swings the links further out.
TRAY_BLOCK_CLEAR = 0.0        # bolts
TRAY_BLOCK_CLEAR_FLAT = 0.0   # washers and nuts


def _away_from_block(tray, xy, sim=None, part: str | None = None) -> np.ndarray:
    clear = TRAY_BLOCK_CLEAR
    if sim is not None and part is not None and part_of(sim, part).shape != "bolt":
        clear = TRAY_BLOCK_CLEAR_FLAT
    if not clear:
        return np.asarray(xy, float)
    _long, inward = _tray_axes(tray)
    return np.asarray(xy, float) - clear * inward[:2]


def _tray_axes(tray):
    """World unit vectors of the tray's long side (fixture y) and toward the block (fixture +x)."""
    c, s = math.cos(tray.yaw), math.sin(tray.yaw)
    return np.array([-s, c, 0.0]), np.array([c, s, 0.0])


class SortSkill:
    def __init__(self, ex, sim, goal, pick, prefix: str = ""):
        self.ex, self.goal, self.pick, self.prefix = ex, goal, pick, prefix
        self.name = goal.part
        self.tray = sim.env.seats["tray"]

    def _tcp(self, sim):
        return self.ex.kin.fk(q_ref(sim, self.ex.ref))

    def _centre(self, sim) -> np.ndarray:
        if part_of(sim, self.name).shape == "bolt":
            pts = sim.env.bolt_points(self.name)
            return 0.5 * (pts["head"] + pts["tip"])
        return sim.part_pose(self.name)[0]

    def _yaw(self, sim, R) -> float:
        cur = math.atan2(R[1, 1], R[0, 1])
        long_dir, _in = _tray_axes(self.tray)
        long_yaw = math.atan2(long_dir[1], long_dir[0])
        a = main_axis(sim, self.name)
        if part_of(sim, self.name).shape == "bolt" and abs(float(a[2])) < 0.97:
            # a lying or tilted bolt: its horizontal direction along the long side, so it settles (or
            # falls over) along the 222 mm side, not across the 95 mm one
            d = wrap(long_yaw - math.atan2(a[1], a[0]))
        else:
            d = wrap(long_yaw - cur)  # fingers along the long side
        if abs(d) > math.pi / 2:
            d = wrap(d + math.pi)
        return cur + d

    def _offset_xy(self, sim, p, R) -> np.ndarray:
        """TCP minus the held part's centre (xy), live; the pick-time offset if the live one is implausible
        (a dropped part must not drag the target away)."""
        live = p[:2] - self._centre(sim)[:2]
        held = self.pick.held
        if held is not None and np.linalg.norm(live) > 0.08:
            return -(R @ held.p_rel)[:2]
        return live

    def still_held(self, sim) -> bool:
        p, _R = self._tcp(sim)
        return lowest_z(sim, self.name) > 0.05 and np.linalg.norm(p[:2] - self._centre(sim)[:2]) < 0.1

    def _carry(self, sim):
        p, R = self._tcp(sim)
        xy = _slot_xy(sim, self.goal) + self._offset_xy(sim, p, R)
        return np.array([xy[0], xy[1], LIFT_Z]), down_R(self._yaw(sim, R))

    def _lower(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = self._tcp(sim)
            xy = _slot_xy(sim, self.goal) + self._offset_xy(sim, p, R)
            z = self.tray.floor_z + RELEASE_GAP + (p[2] - lowest_z(sim, self.name))
            width = self.pick.held.width if self.pick.held else 0.03
            z = max(z, self.tray.top_z + 0.004 + finger_depths(width)[1])
            self._low = (np.array([xy[0], xy[1], z]), down_R(self._yaw(sim, R)))
        return self._low

    def _retreat(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = self._tcp(sim)
            self._ret = (np.array([p[0], p[1], LIFT_Z]), R.copy())
        return self._ret

    def phases(self):
        P = self.prefix
        return [
            MoveTo(P + "sort:carry", self._carry, CLOSED, vmax=0.22, tol_pos=0.008, tol_rot=0.05, max_steps=250,
                   grip_fn=self.pick.hold),
            Check(P + "sort:held", self.still_held, on_fail=self.pick.prefix + "pick:hover", grip_fn=self.pick.hold),
            MoveTo(P + "sort:lower", self._lower, CLOSED, vmax=0.08, tol_pos=0.004, tol_rot=0.05, max_steps=150,
                   grip_fn=self.pick.hold),
            Grip(P + "sort:release", OPEN, min_steps=6, max_steps=30),
            Wait(P + "sort:settle", 4, OPEN),
            MoveTo(P + "sort:retreat", self._retreat, OPEN, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=120),
        ]


def _frame_map(a_from, b_from, a_to, b_to) -> np.ndarray:
    """Rotation taking a_from -> a_to and (b_from made orthogonal to a_from) -> b_to (orthogonal to a_to)."""
    def frame(a, b):
        a = a / np.linalg.norm(a)
        b = b - (b @ a) * a
        b = b / np.linalg.norm(b)
        return np.column_stack([a, b, np.cross(a, b)])
    return frame(a_to, b_to) @ frame(a_from, b_from).T


class StandSkill(SortSkill):
    """A held bolt into the tray standing on its head (goal pose 'standing')."""

    def _final_R(self, sim):
        """TCP rotation with the bolt head straight down; approach horizontal toward the block."""
        p, R = self._tcp(sim)
        head_w = main_axis(sim, self.name)  # body +x: toward the head
        a_g = R.T @ head_w
        if abs(float(a_g[2])) > 0.97:  # held along the approach (picked standing): top-down
            return down_R(self._yaw(sim, R)), True
        tilt = math.acos(float(np.clip(-head_w[2], -1.0, 1.0)))
        if tilt < math.radians(50):  # held tilted (picked leaning): the smallest turn that puts it upright
            axis = np.cross(head_w, [0.0, 0.0, -1.0])
            axis /= np.linalg.norm(axis)
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            Rot = np.eye(3) + math.sin(tilt) * K + (1 - math.cos(tilt)) * K @ K
            return Rot @ R, True
        if getattr(self, "_n", None) is None:
            long_dir, inward = _tray_axes(self.tray)
            self._n = inward
        return _frame_map(a_g, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), self._n), False

    def _target(self, sim, lift: float):
        p, R = self._tcp(sim)
        pos, _ = sim.part_pose(self.name)
        p_rel = R.T @ (pos - p)  # live (follows slip); the pick-time one if the part has left the hand
        if self.pick.held is not None and np.linalg.norm(p_rel) > 0.2:
            p_rel = self.pick.held.p_rel
        Rf, topdown = self._final_R(sim)
        seat_xy = _slot_xy(sim, self.goal)
        part = part_of(sim, self.name)
        z = self.tray.floor_z + 0.5 * (part.length + part.head_height) + STAND_GAP + lift
        want = np.array([seat_xy[0], seat_xy[1], z])
        return want - Rf @ p_rel, Rf

    def _carry(self, sim):
        p, R = self._tcp(sim)
        tgt, Rf = self._target(sim, 0.0)
        tgt[2] = max(tgt[2], LIFT_Z - 0.05)
        return tgt, Rf

    def _lower(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            self._low = self._target(sim, 0.0)
        return self._low

    def _backoff(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = self._tcp(sim)
            self._bo = (p - 0.07 * R[:, 2], R.copy())
        return self._bo

    def phases(self):
        P = self.prefix
        return [
            MoveTo(P + "stand:carry", self._carry, CLOSED, vmax=0.25, wmax=1.2, tol_pos=0.008, tol_rot=0.04,
                   max_steps=300, grip_fn=self.pick.hold),
            Check(P + "stand:held", self.still_held, on_fail=self.pick.prefix + "pick:hover", grip_fn=self.pick.hold),
            MoveTo(P + "stand:lower", self._lower, CLOSED, vmax=0.06, tol_pos=0.003, tol_rot=0.03, max_steps=200,
                   grip_fn=self.pick.hold),
            Wait(P + "stand:steady", 4, CLOSED, grip_fn=self.pick.hold),
            Grip(P + "stand:release", OPEN, min_steps=6, max_steps=30),
            Wait(P + "stand:settle", 4, OPEN),
            MoveTo(P + "stand:backoff", self._backoff, OPEN, vmax=0.08, tol_pos=0.006, tol_rot=0.1, max_steps=100),
            MoveTo(P + "stand:retreat", self._retreat, OPEN, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=120),
        ]


# ------------------------------------------------------------------ two-part form (Reorient + StraightPlace)

SORT_CANON = {"bolt": "bolt_head_down", "nut": "nut_flat", "washer": "washer_flat"}
HOVER_FLAT, DROP_FLAT = 0.060, 0.034  # flat part: bottom 6 cm over the floor, released 2.6 cm over it
HOVER_BOLT, DROP_BOLT = 0.050, 0.044  # head-down bolt: head 5 cm over the floor, released 6 mm over it


def _tray_heading(tray) -> float:
    long_dir, _in = _tray_axes(tray)
    return math.atan2(long_dir[1], long_dir[0])


def robot_fixture_clearance(kin, sim, q) -> float:
    """Smallest distance (m) from the robot's non-finger colliders near the hand (bounding spheres under
    10 cm: wrist links, camera, gripper body) to the fixture's block and tray boxes, at joints q."""
    from . import camcheck
    kin.fk(q)  # sets kin.data to q
    m, d = kin.model, kin.data
    g = getattr(kin, "_near_geoms", None)
    if g is None:
        g = np.array([i for i in kin.guard_geoms if m.geom_rbound[i] < 0.10], int)
        kin._near_geoms = g
    local = camcheck._to_fixture(sim, d.geom_xpos[g])
    r = m.geom_rbound[g]
    return float(min((camcheck._box_dist(local, camcheck.BLOCK) - r).min(),
                     (camcheck._box_dist(local, camcheck.TRAY) - r).min()))


def _stand_reorient_cls():
    from .reorient import Reorient, _frame_map as _fm, _tcp, _tcp_meas, part_of as _part_of, staging_xy

    class StandReorient(Reorient):
        """Reorient whose staging regrasp (a lying or leaning bolt stood on its head on the table) also keeps
        the wrist links and the gripper body clear of the fixture: on pack a4979fc the planned spot let
        wrist_2/wrist_3 come down onto the block (stage:lower and stage:backoff then ran out their 200 and
        100 steps against it)."""

        WRIST_CLEAR = 0.03

        def _plan_stage(self, sim, a_g) -> None:
            from . import camcheck
            env = sim.env
            fx = env.fixture_pose
            p, R = _tcp_meas(self.ex, sim)
            pos, _ = sim.part_pose(self.name)
            p_rel = R.T @ (pos - p)
            q0 = q_ref(sim, self.ex.ref)
            others = [n for n in env._parts if n != self.name and
                      (n in {tp.name for tp in env.task.parts} or n in env.active_clutter)]
            r_part = 0.5 * self.part.across_flats + 0.02
            half_len = 0.5 * (self.part.length + self.part.head_height)
            best, best_s = None, -math.inf
            for out in (0.15, 0.22, 0.29):
                for along in (0.0, -0.06, 0.06):
                    xy = np.array(fx.to_world((0.125 + out, along)))
                    if not (0.30 <= xy[0] <= 0.90 and -0.55 <= xy[1] <= 0.40 and math.hypot(*xy) <= 0.95):
                        continue
                    if fx.distance(xy) < r_part + 0.05:
                        continue
                    if min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - xy)) - _part_of(sim, n).footprint
                            for n in others), default=1.0) < r_part + 0.05:
                        continue
                    for k in range(8):
                        a = 2 * math.pi * k / 8
                        n = np.array([math.cos(a), math.sin(a), 0.0])
                        Rn = _fm(a_g, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), n)
                        for lift in (0.004, 0.012):
                            want = np.array([xy[0], xy[1], half_len + lift])
                            tgt = want - Rn @ p_rel
                            cam = camcheck.cam_clearance_at(sim, tgt, Rn)
                            if cam < 0.03:
                                continue
                            sc, hard = 0.0, cam >= 0.06
                            # down the lowering path as the follower takes it (each IK seeded from the one
                            # above): the final pose alone, solved from the carry, can be on another branch
                            qp = q0
                            for up in (0.12, 0.06, 0.0):
                                qs, ok = self.ex.kin.solve_ik(qp, tgt + np.array([0.0, 0.0, up]), Rn, iters=120,
                                                              tol_pos=0.003, tol_rot=0.03)
                                qp = qs
                                if not ok:
                                    sc = -math.inf
                                    break
                                box, table = self.ex.kin.box_margin(qs), self.ex.kin.body_clearance(qs)
                                wc = robot_fixture_clearance(self.ex.kin, sim, qs)
                                hard = hard and box >= 0.05 and table >= 0.025 and wc >= self.WRIST_CLEAR
                                sc += (min(box, 0.05) * 10 + min(table - 0.025, 0.0) * 100
                                       + min(wc - self.WRIST_CLEAR, 0.0) * 200)
                            if sc == -math.inf:
                                continue
                            face = camcheck.facing_at(sim, tgt, Rn)
                            sc += min(cam - 0.06, 0.0) * 100 + min(cam, 0.12) * 5 - 0.5 * face
                            sc -= 2.0 * out + 5.0 * (lift - 0.004)
                            if sc > best_s:
                                best, best_s = (xy, n, lift), sc
                            if hard and face <= 0.0:
                                self._mem["stage"], self._mem["n"], self._mem["stage_lift"] = xy, n, lift
                                return
                            if hard:
                                break
            if best is None:
                xy = staging_xy(sim, self.name, r_part)
                to_fx = np.append(np.array([fx.x, fx.y]) - p[:2], 0.0)
                best = (xy, to_fx / np.linalg.norm(to_fx), 0.004)
            self._mem["stage"], self._mem["n"], self._mem["stage_lift"] = best

        def _backoff(self, sim):
            """Back the open fingers out along the approach and 3 cm up: at the release the hand sits on the
            table guard (2.2 cm), and a level backoff was refused step by step (it ran out its 100 steps)."""
            if self.ex.phases[self.ex.i].t == 0:
                p, R = _tcp(self.ex, sim)
                side = abs(float(R[2, 2])) < 0.5  # approach horizontal (a side-held, lying-picked bolt)
                up = np.array([0.0, 0.0, 0.03 if side else 0.0])
                self._mem["bo"] = (p - 0.07 * R[:, 2] + up, R.copy())
            return self._mem["bo"]

        def _down(self, sim) -> bool:
            """The lowering is over: the head is at its release height, or the hand is on the table guard
            (the planned pose is not reachable: the bolt sits lower in the hand than planned)."""
            low = lowest_z(sim, self.name)
            return (low <= self._mem.get("stage_lift", 0.004) + 0.003
                    or self.ex.kin.body_clearance(data=sim.data) < TABLE_GUARD + 0.002)

        def _stand_up_phases(self):
            ph = super()._stand_up_phases()
            for k, x in enumerate(ph):
                if x.name.endswith("stage:lower"):
                    ph[k] = MoveUntil(x.name, x.target_fn, CLOSED, vmax=x.vmax, tol_pos=x.tol_pos, tol_rot=x.tol_rot,
                                      max_steps=120, grip_fn=x.grip_fn, done_fn=self._down)
                elif x.name.endswith("stage:backoff"):
                    x.max_steps = 40
            return no_pause(ph)

    return StandReorient


@dataclass
class OpenUntil(Phase):
    """Open the gripper with the arm held, done as soon as it is open: no settled-gripper wait (Grip waits 3
    still frames; rule 14 allows at most 5 idle frames before success)."""
    open_to: float = OPEN - 0.06

    def step(self, ex, sim):
        done = gripper_meas(sim) >= self.open_to
        return (ZERO.copy() if done else hold_dq(self, ex, sim)), OPEN, done


@dataclass
class CloseGrip(Grip):
    """A pick's close that lifts once the gripper has stopped (1 still frame; Grip waits 3, which with the
    grasped check and the arm's servo lag at the start of the lift made 6 idle frames)."""

    def step(self, ex, sim):
        dq, g, done = super().step(ex, sim)
        if not done and self.t >= self.min_steps and self._still >= 1:
            return ZERO.copy(), g, True
        return dq, g, done


def no_pause(phases):
    """Rule 14 (no pauses before success) on a place phase list, whoever built it: a release opens without the
    settled wait (OpenUntil), the wait before it is 1 step, the settle after it is dropped, and the backoff /
    retreat / rise that follow end on the move (no deadband stop), so the arm is never still > 5 frames."""
    out = []
    for x in phases:
        n = x.name
        if "pick:" in n:  # a pick's close stays; its steady is 2 steps (the descent's tail already waits up to 3)
            if isinstance(x, Wait) and n.endswith("pick:steady"):
                x.steps = min(x.steps, 2)
            if type(x) is Grip and n.endswith("pick:close"):
                x = CloseGrip(n, x.value, min_steps=x.min_steps, max_steps=x.max_steps, eps=x.eps,
                              value_fn=x.value_fn)
            out.append(x)
            continue
        if isinstance(x, Grip) and float(x.value) >= OPEN - 1e-6 and n.endswith("release"):
            out.append(OpenUntil(n, max_steps=30))
            continue
        if isinstance(x, Wait) and n.endswith("settle"):
            continue
        if isinstance(x, Wait) and n.endswith("steady"):
            x.steps = min(x.steps, 1)
        if isinstance(x, MoveTo) and "place:" in n and n.endswith("drop"):
            # the drop ends inside its tolerance without waiting out the servo lag: the arm creeping its last
            # millimetre counted as idle frames (< 2 mrad) before the release (9 frames, tg019 spread)
            x.settle = max(x.settle, 0.05)
        if isinstance(x, MoveTo) and n.endswith(("backoff", "retreat", "rise")):
            x.deadband = False
            x.settle = max(x.settle, 0.08)
            x.tol_pos = max(x.tol_pos, 0.012)
        out.append(x)
    return out


@dataclass
class MoveUntil(MoveTo):
    """MoveTo that also ends as soon as done_fn(sim) holds (dq = 0 on that step)."""
    done_fn: Callable = None

    def step(self, ex, sim):
        dq, g, done = super().step(ex, sim)
        if not done and self.done_fn is not None and self.done_fn(sim):
            return np.zeros(6), g, True
        return dq, g, done


def tray_phases(ex, sim, goal, prefix: str, canon_kind: str):
    from .reorient import Canon, Reorient, StraightPlace
    if canon_kind == "bolt_head_down":
        Reorient = _stand_reorient_cls()  # noqa: N806
    tray = sim.env.seats["tray"]
    bolt = canon_kind.startswith("bolt")
    h = HOVER_BOLT if bolt else HOVER_FLAT
    depth = DROP_BOLT if bolt else DROP_FLAT

    def hover(s):
        xy = _away_from_block(tray, _slot_xy(s, goal), s, goal.part)
        return np.array([xy[0], xy[1], tray.floor_z + h]), _tray_heading(tray)

    def axis(s):
        pt, _yaw = hover(s)
        return pt, np.array([0.0, 0.0, -1.0])

    _long, inward = _tray_axes(tray)
    reo = Reorient(ex, sim, goal.part, Canon(canon_kind), hover, prefix, inward=lambda s: inward)
    place = StraightPlace(ex, sim, goal.part, reo, axis, depth, prefix)
    return no_pause(reo.phases() + place.phases()), reo


def sort_phases(ex, sim, goal, prefix: str = "g0:"):
    """Sort: no in-hand reorientation (any pose counts). Natural top-down pick, carry straight to the hover
    over the tray slot (part bottom 6 cm over the floor), drop to 1 cm over the floor (6 mm for a bolt
    hanging plumb), fingertips kept 4 mm over the walls, release."""
    from .reorient import Canon, Reorient, StraightPlace
    tray = sim.env.seats["tray"]

    def hover(s):
        xy = _away_from_block(tray, _slot_xy(s, goal), s, goal.part)
        return np.array([xy[0], xy[1], tray.floor_z + HOVER_FLAT]), _tray_heading(tray)

    def axis(s):
        return hover(s)[0], np.array([0.0, 0.0, -1.0])

    reo = Reorient(ex, sim, goal.part, Canon("as_grasped"), hover, prefix)

    def depth(s):
        p, _R = reo.ex.kin.fk(q_ref(s, reo.ex.ref))
        low = lowest_z(s, goal.part)
        hanging = part_of(s, goal.part).shape == "bolt" and abs(float(main_axis(s, goal.part)[2])) > 0.97
        want = tray.floor_z + (0.006 if hanging else RELEASE_GAP)
        width = reo.pick.held.width if reo.pick.held else 0.03
        tips_ok = tray.top_z + 0.004 + finger_depths(width)[1] - (p[2] - low)  # lowest z keeping tips over walls
        return (tray.floor_z + HOVER_FLAT) - max(want, tips_ok)

    place = StraightPlace(ex, sim, goal.part, reo, axis, depth, prefix)
    return no_pause(reo.phases() + place.phases()), reo


def stand_phases(ex, sim, goal, prefix: str = "g0:"):
    return tray_phases(ex, sim, goal, prefix, "bolt_head_down")


def tray_canonical(sim, goal, form: str) -> dict:
    """The canonical pre-place state of a tray goal: canon kind, hover_fn, axis_fn, drop depth."""
    tray = sim.env.seats["tray"]
    kind = "bolt_head_down" if form == "stand" else SORT_CANON[part_of(sim, goal.part).shape]
    bolt = kind.startswith("bolt")
    h = HOVER_BOLT if bolt else HOVER_FLAT

    def hover(s):
        xy = _away_from_block(tray, _slot_xy(s, goal), s, goal.part)
        return np.array([xy[0], xy[1], tray.floor_z + h]), _tray_heading(tray)

    return dict(kind=kind, hover=hover, axis=lambda s: (hover(s)[0], np.array([0.0, 0.0, -1.0])),
                depth=DROP_BOLT if bolt else DROP_FLAT)
