"""Two-part placement skills: Reorient (any start pose -> one canonical pre-place state) + StraightPlace.

Design rule (docs 19): every placement is (1) reorient: bring the part, from whatever pose it starts in, to
a CANONICAL pre-place state defined in the seat's frame (the part held in a fixed in-hand pose, its
reference point at a fixed hover point, the gripper at a fixed heading); (2) place: a straight move along
the seat axis, release, retreat. All episode-to-episode variation sits in (1); (2) is near-identical.

API
---
Canon(kind, heading=None)
    kind        in-hand pose at the end of Reorient (gripper frame G: +z approach, +y finger opening)
    "washer_flat"     top-down, pinched across the outside diameter at the fingertips
    "nut_flat"        top-down, pinched across two flats (so G y is a flat normal)
    "bolt_head_down"  top-down, bolt hanging along the approach head down, pinched below the tip
    "bolt_shank_down" (not yet: use skills_fixture.InsertBolt's side grasp below the head)
    "as_grasped"      no in-hand reorientation (tray sort: any pose counts): the natural top-down pick; a bolt
                      not hanging plumb turns about the vertical in the carry to lie along the tray. Its
                      reference point is the part's centre (xy) at its lowest point (z).
    The reference point of the part (what `hover` and StraightPlace position) is its LOWEST point on its
    axis: a washer or nut's bottom face centre, a head-down bolt's head bottom centre.

Reorient(ex, sim, part, canon, hover_fn, prefix="g0:")
    hover_fn(sim) -> (point (3,), heading yaw) in WORLD: where the reference point goes and the finger
    yaw (G y direction) there. Re-evaluated every step (a seat may be a part that moves).
    .phases() -> phase list, names "reorient:<prefix>...". Table regrasps it inserts when the start pose
    cannot reach the canonical grasp directly:
      bolt lying / leaning, canon bolt_head_down: pick, turn head down in the hand, stand it on its head at
        a free staging spot near the fixture, release, re-pick it standing (top-down below the tip);
      nut on a side flat, canon nut_flat: topple it flat with the closed fingers, then pick it flat.
    .pick -> the PickSkill that holds the part at the end (its .hold() is the grip command to keep).

StraightPlace(ex, sim, part, reorient, axis_fn, depth, prefix="g0:")
    axis_fn(sim) -> (point (3,), unit direction (3,)) WORLD: the hover point and the seat axis (down).
    Moves the part's reference point to point + depth * direction in a straight line (live: corrects slip
    and noise), holds 3 steps, releases, settles, backs off along -direction, rises to the carry height.
    .phases() -> names "place:<prefix>...".

Both are plain phase lists for a scripted.core.PhaseExpert; scripted.__init__ composes them per goal.
Mid-task starts (scripted.starts): when the part is already between the pads at construction, Reorient
skips the pick and starts at its hover (re-centring the part), or StraightPlace starts at its drop if the
part is already partway down the axis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import (CLOSED, OPEN, Check, Grip, MoveJTo, MoveTo, Wait, down_R, finger_depths, measured_q, q_ref,
                   retime, wrap)
from .pick import LIFT_Z, PickSkill, lowest_z, main_axis, part_of, start_state

CARRY_Z = LIFT_Z
LAT_OK = 0.0012  # m: a precision drop descends only while the part is this close to the seat axis
# Lying bolt for a head-down canon: True turns it in the air held from the side (fast, ~210 steps), False
# stands it on its head at the staging spot and re-picks it from above (as a leaning one). On pack a4979fc the
# side-held carry to the tray runs the wrist into the safety box's left plane in 11-14 of 18 episodes.
SIDE_TURN = True  # where _side_feasible finds a pose inside the safety box; the staging regrasp otherwise


@dataclass(frozen=True)
class Canon:
    kind: str
    heading: float | None = None


def ref_point(sim, name) -> np.ndarray:
    """The part's reference point: the lowest point on its axis (see module doc)."""
    part = part_of(sim, name)
    pos, R = sim.part_pose(name)
    if part.shape == "bolt":
        pts = sim.env.bolt_points(name)
        a = pts["axis"]  # toward the head
        head_bottom = pts["centre"] + a * (0.5 * (part.length + part.head_height))
        tip = pts["tip"]
        return head_bottom if head_bottom[2] < tip[2] else tip
    z = R[:, 2]
    half = 0.5 * part.thickness
    return pos - half * z if z[2] > 0 else pos + half * z


def in_hand(sim, name) -> bool:
    """The part touches both finger pads (a mid-task start, or a grasp in progress)."""
    m, d = sim.model, sim.data
    b = sim.env.part_body[name]
    pads = {m.geom("gripper/right_pad1").id, m.geom("gripper/left_pad1").id}
    hit = set()
    for c in d.contact[:d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if m.geom_bodyid[g1] == b and g2 in pads:
            hit.add(g2)
        elif m.geom_bodyid[g2] == b and g1 in pads:
            hit.add(g1)
    return len(hit) == 2


def _tcp_meas(ex, sim):
    """TCP pose at the MEASURED joints. In-hand offsets (live part pose minus TCP) must use this: the
    commanded target leads the arm by the servo lag, and an offset taken against it feeds the lag back
    into the target (a limit cycle at the hover)."""
    return ex.kin.fk(measured_q(sim))


def _tcp(ex, sim):
    return ex.kin.fk(q_ref(sim, ex.ref))


def _rodrigues(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-9:
        return np.eye(3)
    axis = axis / n
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def _frame_map(a_from, b_from, a_to, b_to) -> np.ndarray:
    def frame(a, b):
        a = a / np.linalg.norm(a)
        b = b - (b @ a) * a
        b = b / np.linalg.norm(b)
        return np.column_stack([a, b, np.cross(a, b)])
    return frame(a_to, b_to) @ frame(a_from, b_from).T


def staging_xy(sim, name, radius: float) -> np.ndarray:
    """A free table spot for a regrasp, deterministic: the candidate nearest a nominal point 13 cm out from
    the fixture's lean face that keeps `radius` + 5 cm from every other part and 5 cm from the fixture."""
    env = sim.env
    fx = env.fixture_pose
    c, s = math.cos(fx.yaw), math.sin(fx.yaw)
    # the lean face is the block's fixture +x face; the parts' side of the table
    nominal = np.array(fx.to_world((0.125 + 0.13, 0.0)))
    others = [n for n in env._parts if n != name and
              (n in {tp.name for tp in env.task.parts} or n in env.active_clutter)]
    best, best_d = None, math.inf
    for dx in np.arange(-0.16, 0.161, 0.02):
        for dy in np.arange(-0.16, 0.161, 0.02):
            p = nominal + np.array([dx, dy])
            if not (0.38 <= p[0] <= 0.95 and -0.5 <= p[1] <= 0.25 and math.hypot(*p) <= 0.95):
                continue
            if fx.distance(p) < radius + 0.05:
                continue
            clear = min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - p)) - part_of(sim, n).footprint
                         for n in others), default=1.0)
            if clear < radius + 0.05:
                continue
            d = float(np.linalg.norm(p - nominal))
            if d < best_d:
                best, best_d = p, d
    if best is None:  # fall back to where the part is now
        best = sim.part_pose(name)[0][:2].copy()
    return best


class Reorient:
    def __init__(self, ex, sim, part: str, canon: Canon, hover_fn, prefix: str = "g0:",
                 tight: bool = False, inward=None):
        """tight: the hover must be exact (0.8 mm, settled) because the seat leaves no play (a washer over a
        shank); loose (5 mm, still moving slowly) otherwise. inward(sim) -> horizontal unit vector: for a
        lying bolt held from the side (stand, sort), the approach direction at the hover (palm opposite)."""
        self.tight, self.inward = tight, inward
        p_ = part_of(sim, part)
        # gentle carry (0.25 m/s): a precision seat, or a thin washer, which pivots out of its rim pinch at 0.45
        self.gentle = tight or (p_.shape == "washer" and p_.thickness < 0.004)
        self.ex, self.name, self.canon, self.hover_fn = ex, part, canon, hover_fn
        self.P = "reorient:" + prefix
        self.part = part_of(sim, part)
        self.start = start_state(sim, part)
        self.pick = PickSkill(ex, sim, part, self.P, bolt_grip="mid" if canon.kind == "as_grasped" else "tip")
        self.repick = None
        self.in_hand = in_hand(sim, part)
        if self.in_hand:  # a mid-task start: already gripped, so no pick; keep the grasp's squeeze
            self.pick._squeeze(sim)
        self._mem: dict = {}
        # A lying bolt is taken across the shank near its tip and turned head down in the air, held from the
        # side (approach horizontal), when an IK check at construction finds a side-held hover pose (and the
        # carry height above it) inside the safety box; otherwise it goes through the staging regrasp, as a
        # leaning one does. A standing one is taken from above below its tip.
        lying = canon.kind == "bolt_head_down" and self.start == "bolt_lying" and not self.in_hand
        self.side = lying and SIDE_TURN and self._side_feasible(sim)
        if not self.in_hand and canon.kind == "bolt_head_down" and (
                self.start == "bolt_leaning" or (lying and not self.side)):
            self.repick = PickSkill(ex, sim, part, self.P + "re", bolt_grip="tip")  # grasp chosen live
        # A lying bolt turned head down from the side (in the air, or at the staging spot) is picked with its
        # head on the gripper's +x side: after the turn the wrist camera is above the hand, not under it.
        self.pick.head_on_x = canon.kind == "bolt_head_down" and self.start == "bolt_lying" and not self.in_hand

    def _side_feasible(self, sim) -> bool:
        """Plan the side-held hover before the pick: the canonical in-hand pose of a tip grip (head on the
        gripper's +x, pinch 17 mm from the tip at the pad centre) gives the TCP pose for each approach heading;
        the first heading whose hover pose and the carry height above it solve inside the safety box (joint
        origins >= 5 cm from the planes, hand >= 2.5 cm over the table) is kept in _mem["side_n"]."""
        part = self.part
        point, _heading = self.hover_fn(sim)
        point = np.asarray(point, float)
        pad, _tip = finger_depths(part.diameter)
        ref_g = np.array([0.0, 0.0, pad]) + np.array([1.0, 0.0, 0.0]) * (part.length + part.head_height - 0.017)
        n0 = np.asarray(self.inward(sim), float) if self.inward else np.array([0.0, -1.0, 0.0])
        n0 = n0 / np.linalg.norm(n0)
        sa, sb = np.array([-n0[1], n0[0], 0.0]), np.array([n0[1], -n0[0], 0.0])
        away = sa if sa[:2] @ point[:2] >= sb[:2] @ point[:2] else sb
        q0 = np.array(sim.data.qpos[:6])
        # the three tray-aligned headings first, then every 45 deg; the first that passes wins
        cands = [away, n0, -away] + [np.array([np.cos(a), np.sin(a), 0.0])
                                     for a in np.arange(8) * np.pi / 4]
        for n in cands:
            if float(n @ n0) < -0.5:  # palm over the block side: no
                continue
            Rg = _frame_map(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), n)
            tgt = point - Rg @ ref_g
            good = True
            for lift in (0.0, max(0.0, CARRY_Z - tgt[2])):
                qs, ok = self.ex.kin.solve_ik(q0, tgt + np.array([0.0, 0.0, lift]), Rg, iters=200,
                                              tol_pos=0.003, tol_rot=0.03)
                if not (ok and self.ex.kin.box_margin(qs) >= 0.05 and self.ex.kin.body_clearance(qs) >= 0.025):
                    good = False
                    break
            if good:
                self._mem["side_n"] = n
                return True
        return False

    # ------------------------------------------------------------ shared targets
    def ref(self, sim) -> np.ndarray:
        """The point the hover and the drop position: the canonical reference point, or for "as_grasped"
        the part's centre (xy) at its lowest point (z)."""
        if self.canon.kind != "as_grasped":
            return ref_point(sim, self.name)
        if self.part.shape == "bolt":
            pts = sim.env.bolt_points(self.name)
            c = 0.5 * (pts["head"] + pts["tip"])
        else:
            c = sim.part_pose(self.name)[0]
        return np.array([c[0], c[1], lowest_z(sim, self.name)])

    def _level(self, sim) -> np.ndarray:
        """Rotation that turns the held part's canonical axis exactly vertical (a washer or nut flat, a
        head-down bolt plumb): a part that tilted a few degrees in the pinch is levelled by tilting the
        gripper, so the drop goes straight down the seat axis."""
        if self.canon.kind != "nut_flat":
            # Only a nut (pinched across two full flats) is levelled. A washer pinched at its rim pivots
            # about the finger axis: tilting the hand tilts it further until it drops out (measured on
            # tg018/tg019). A hanging bolt is plumb by gravity.
            return np.eye(3)
        if self.canon.kind == "bolt_head_down":
            a, want = main_axis(sim, self.name), np.array([0.0, 0.0, -1.0])
        else:
            a = main_axis(sim, self.name)
            a = a if a[2] > 0 else -a
            want = np.array([0.0, 0.0, 1.0])
        ang = math.acos(float(np.clip(a @ want, -1.0, 1.0)))
        if ang < 1e-4 or ang > math.radians(25):  # nothing to do / not a pinch tilt: leave it
            return np.eye(3)
        return _rodrigues(np.cross(a, want), ang)

    def _carry_to_hover(self, sim):
        """TCP target that puts the reference point at the hover point at the canonical heading, the part
        levelled. The target ORIENTATION is fixed at phase entry (heading turn and levelling composed once
        on the entry orientation); the position follows the live in-hand offset, turned by the rotation
        still to go. Of the two symmetric headings the least wrist turn is kept unless the other is
        clearly better for the wrist camera (camcheck.heading_score)."""
        from . import camcheck
        p, R = _tcp(self.ex, sim)
        pm, Rm = _tcp_meas(self.ex, sim)
        point, heading = self.hover_fn(sim)
        r = self.ref(sim)
        off = r - pm  # in-hand offset against the measured hand (lag-free; else the hover limit-cycles)
        if np.linalg.norm(off) > 0.25 and self.pick.held is not None:  # dropped: keep the pick-time offset
            off = Rm @ self._held_ref_rel()
        key = ("hoverR", self.ex.i)
        if key not in self._mem and self.canon.kind == "as_grasped":
            # no in-hand reorientation: keep the grasp; a bolt that is not hanging plumb turns about the
            # vertical (high, in the carry) so it lies or falls along the tray's long side
            d = 0.0
            if self.part.shape == "bolt":
                a = main_axis(sim, self.name)
                if abs(float(a[2])) < 0.97:
                    d = wrap(heading - math.atan2(a[1], a[0]))
                    if abs(d) > math.pi / 2:
                        d = wrap(d + math.pi)
            self._mem[key] = _rodrigues([0, 0, 1], d) @ R
        if key not in self._mem and self.side:  # head straight down, approach horizontal
            # Approach candidates: toward the block (palm on the open side), then along the tray's long side
            # either way. The first whose hover pose solves inside the safety box (joint origins >= 6 cm from
            # the planes, J1/J3 inside their margins) and keeps the hand off the table wins.
            head_w = main_axis(sim, self.name)
            n0 = np.asarray(self.inward(sim), float) if self.inward else np.append(-head_w[:2], 0.0)
            n0 = n0 / np.linalg.norm(n0)
            side_a, side_b = np.array([-n0[1], n0[0], 0.0]), np.array([n0[1], -n0[0], 0.0])
            point_xy = np.asarray(point, float)[:2]
            away = side_a if side_a[:2] @ point_xy >= side_b[:2] @ point_xy else side_b  # from the base outward
            # the heading planned before the pick first (_side_feasible), then palm toward the base, toward
            # the block, the other way along the tray
            cands = ([self._mem["side_n"]] if "side_n" in self._mem else []) + [away, n0, -away]
            choice, best = None, -math.inf
            a_g = R.T @ head_w
            q0 = q_ref(sim, self.ex.ref)
            for n in cands:
                Rg = _frame_map(a_g, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), n)
                tgt = np.asarray(point, float) - Rg @ Rm.T @ off
                score = math.inf
                for lift in (0.0, max(0.0, CARRY_Z - tgt[2])):  # the hover and the carry height above it
                    qs, ok = self.ex.kin.solve_ik(q0, tgt + np.array([0.0, 0.0, lift]), Rg, iters=150,
                                                  tol_pos=0.003, tol_rot=0.03)
                    sc = (min(self.ex.kin.box_margin(qs), 0.06) + min(self.ex.kin.body_clearance(qs), 0.06)
                          if ok else -1.0)
                    score = min(score, sc)
                if score > best + 1e-6:
                    choice, best = Rg, score
                if score >= 0.12 - 1e-6:
                    break
            self._mem[key] = choice
        if key not in self._mem:
            cur = math.atan2(R[1, 1], R[0, 1])
            L = self._level(sim)

            def goal_R(h):
                return L @ _rodrigues([0, 0, 1], wrap(h - cur)) @ R

            hs = sorted((heading, heading + math.pi), key=lambda h: abs(wrap(h - cur)))
            choice = hs[0]
            if camcheck.CAMERA_AWARE:
                sc = []
                for h in hs:
                    Rg = goal_R(h)
                    sc.append(camcheck.heading_score(sim, np.asarray(point, float) - Rg @ Rm.T @ off, Rg))
                choice = hs[1] if sc[1] > sc[0] + 0.25 else hs[0]
            self._mem[key] = goal_R(choice)
        Rg = self._mem[key]
        tgt = np.asarray(point, float) - Rg @ Rm.T @ off
        tgt[2] = max(tgt[2], 0.12)
        return tgt, Rg

    def _carry_high(self, sim):
        """Over the hover point, high enough that the hanging part clears the 115 mm block by 3 cm."""
        tgt, Rt = self._carry_to_hover(sim)
        p, _R = _tcp(self.ex, sim)
        hang = min(0.25, p[2] - self.ref(sim)[2])  # a dropped part must not send the target up and away
        tgt[2] = max(tgt[2], CARRY_Z, 0.145 + hang)
        return tgt, Rt

    def _held_ref_rel(self):
        held = self.pick.held
        return held.R_rel @ np.zeros(3) + held.p_rel

    def still_held(self, sim) -> bool:
        p, _R = _tcp(self.ex, sim)
        return lowest_z(sim, self.name) > 0.03 and np.linalg.norm(self.ref(sim) - p) < 0.22

    def hold(self, sim=None) -> float:
        pk = self.repick or self.pick
        return pk.hold(sim)

    # ------------------------------------------------------------ bolt: stand it up on the table
    def _upright_R(self, sim):
        """TCP rotation that turns the held bolt head-down: horizontal approach for a side-held (lying pick)
        bolt, the smallest turn for a tilted (leaning pick) one."""
        p, R = _tcp(self.ex, sim)
        head_w = main_axis(sim, self.name)
        a_g = R.T @ head_w
        tilt = math.acos(float(np.clip(-head_w[2], -1.0, 1.0)))
        if abs(float(a_g[2])) > 0.97:
            return R
        if tilt < math.radians(50):
            return _rodrigues(np.cross(head_w, [0.0, 0.0, -1.0]), tilt) @ R
        if "n" not in self._mem:
            self._plan_stage(sim, a_g)
        return _frame_map(a_g, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), self._mem["n"])

    def _plan_stage(self, sim, a_g) -> None:
        """Staging spot, approach heading and release height for standing a side-held bolt on its head,
        chosen once by IK at the final pose and 12 cm above it: inside the safety box, the hand >= 2.5 cm
        over the table, the wrist camera >= 6 cm from the fixture and looking away from it. Spots 15-29 cm
        out from the lean face, on the robot's side of the fixture; eight approach headings; head 4 or
        12 mm over the table."""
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
                if min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - xy)) - part_of(sim, n).footprint
                        for n in others), default=1.0) < r_part + 0.05:
                    continue
                for k in range(8):
                    a = 2 * math.pi * k / 8
                    n = np.array([math.cos(a), math.sin(a), 0.0])
                    Rn = _frame_map(a_g, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), n)
                    for lift in (0.004, 0.012):
                        want = np.array([xy[0], xy[1], half_len + lift])
                        tgt = want - Rn @ p_rel
                        cam = camcheck.cam_clearance_at(sim, tgt, Rn)
                        if cam < 0.03:  # cheap reject before any IK
                            continue
                        sc, hard = 0.0, cam >= 0.06
                        seed = q0
                        for up in (0.12, 0.06, 0.0):  # down the lowering path, each IK seeded from the step above
                            qs, ok = self.ex.kin.solve_ik(seed, tgt + np.array([0.0, 0.0, up]), Rn, iters=120,
                                                          tol_pos=0.003, tol_rot=0.03)
                            if not ok:
                                sc = -math.inf
                                break
                            box, table = self.ex.kin.box_margin(qs), self.ex.kin.body_clearance(qs)
                            fix = self.ex.kin.fixture_clearance(sim, qs)  # the wrist must not rest on the block
                            hard = hard and box >= 0.05 and table >= 0.025 and fix >= 0.02
                            sc += min(box, 0.05) * 10 + min(table - 0.025, 0.0) * 100 + min(fix - 0.02, 0.0) * 100
                            seed = qs  # the next sample down the path is seeded from this one
                        if sc == -math.inf:
                            continue
                        face = camcheck.facing_at(sim, tgt, Rn)
                        sc += min(cam - 0.06, 0.0) * 100 + min(cam, 0.12) * 5 - 0.5 * face
                        sc -= 2.0 * out + 5.0 * (lift - 0.004)  # then the nearer spot, the lower release
                        if sc > best_s:
                            best, best_s = (xy, n, lift), sc
                        if hard and face <= 0.0:  # all rules met, camera looking away: take it
                            self._mem["stage"], self._mem["n"], self._mem["stage_lift"] = xy, n, lift
                            return
                        if hard:
                            break  # a lower release at this heading cannot be better
        if best is None:  # nothing passed: the old choice (spot 13 cm out, approach toward the fixture)
            xy = staging_xy(sim, self.name, r_part)
            to_fx = np.append(np.array([fx.x, fx.y]) - p[:2], 0.0)
            best = (xy, to_fx / np.linalg.norm(to_fx), 0.004)
        self._mem["stage"], self._mem["n"], self._mem["stage_lift"] = best

    def _stage_target_with(self, sim, Rf, lift: float):
        p, R = _tcp_meas(self.ex, sim)
        if "stage" not in self._mem:
            self._mem["stage"] = staging_xy(sim, self.name, 0.5 * self.part.across_flats + 0.02)
        xy = self._mem["stage"]
        pos, _ = sim.part_pose(self.name)
        p_rel = R.T @ (pos - p)
        want = np.array([xy[0], xy[1], 0.5 * (self.part.length + self.part.head_height)
                         + self._mem.get("stage_lift", 0.004) + lift])
        return want - Rf @ p_rel

    def _stage_target(self, sim, lift: float):
        Rf = self._upright_R(sim)
        return self._stage_target_with(sim, Rf, lift), Rf

    def _stage_carry(self, sim):
        t, Rf = self._stage_target(sim, 0.12)
        t[2] = max(t[2], 0.25)
        return t, Rf

    def _stage_lower(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            self._mem["low"] = self._stage_target(sim, 0.0)
        return self._mem["low"]

    def _backoff(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = _tcp(self.ex, sim)
            self._mem["bo"] = (p - 0.07 * R[:, 2], R.copy())
        return self._mem["bo"]

    def _rise(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = _tcp(self.ex, sim)
            self._mem["rise"] = (np.array([p[0], p[1], 0.30]), R.copy())
        return self._mem["rise"]

    def _stand_up_phases(self):
        P = self.P
        hold = self.pick.hold
        return [
            MoveTo(P + "stage:carry", self._stage_carry, CLOSED, vmax=0.25, wmax=1.2, tol_pos=0.008,
                   tol_rot=0.04, max_steps=300, grip_fn=hold),
            MoveTo(P + "stage:lower", self._stage_lower, CLOSED, vmax=0.06, tol_pos=0.003, tol_rot=0.03,
                   max_steps=200, grip_fn=hold),
            Wait(P + "stage:steady", 1, CLOSED, grip_fn=hold),
            Grip(P + "stage:release", OPEN, min_steps=6, max_steps=30),
            Wait(P + "stage:settle", 4, OPEN),
            MoveTo(P + "stage:backoff", self._backoff, OPEN, vmax=0.08, tol_pos=0.006, tol_rot=0.1, max_steps=100),
            MoveTo(P + "stage:rise", self._rise, OPEN, vmax=retime(0.20, "up"), tol_pos=0.01, tol_rot=0.2, max_steps=120),
        ]

    # ------------------------------------------------------------ nut: topple it flat
    def _topple_side(self, sim):
        if "side" not in self._mem:
            pos, R = sim.part_pose(self.name)
            a = R[:, 2].copy()
            a[2] = 0.0
            a /= np.linalg.norm(a)
            others = [n for n in sim.env._parts if n != self.name and
                      (n in {tp.name for tp in sim.env.task.parts} or n in sim.env.active_clutter)]
            d = 0.5 * self.part.thickness + 0.025

            def clear(sgn):  # room at the push start: other parts, and the fixture block
                q = pos[:2] - sgn * a[:2] * d
                parts = min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - q)) for n in others), default=1.0)
                return min(parts, sim.env.fixture_pose.distance(q) + 0.01)
            sgn = 1.0 if clear(1.0) >= clear(-1.0) else -1.0
            self._mem["side"] = (pos.copy(), sgn * a)
        return self._mem["side"]

    def _topple_pose(self, sim, frac: float, above: float):
        pos, a = self._topple_side(sim)
        d0 = 0.5 * self.part.thickness + 0.025
        travel = self.part.thickness + 0.03
        xy = pos[:2] - a[:2] * d0 + a[:2] * travel * frac
        h = 0.75 * self.part.across_flats  # push above the centre: it tips over its bottom edge
        _pad, tip = finger_depths(0.0)
        yaw = math.atan2(a[1], a[0]) + math.pi / 2  # fingers across the push: the closed pair's broad face
        return np.array([xy[0], xy[1], h + tip + above]), down_R(yaw)

    def _topple_phases(self):
        P = self.P
        return [
            MoveTo(P + "topple:hover", lambda s: self._topple_pose(s, 0.0, 0.10), CLOSED, vmax=retime(0.3, "transit"),
                   tol_pos=0.006, tol_rot=0.05, max_steps=200),
            MoveTo(P + "topple:down", lambda s: self._topple_pose(s, 0.0, 0.0), CLOSED, vmax=0.08,
                   tol_pos=0.002, tol_rot=0.03, max_steps=100),
            MoveTo(P + "topple:push", lambda s: self._topple_pose(s, 1.0, 0.0), CLOSED, vmax=0.05,
                   tol_pos=0.002, tol_rot=0.03, max_steps=120),
            MoveTo(P + "topple:up", lambda s: self._topple_pose(s, 1.0, 0.10), OPEN, vmax=retime(0.15, "up"),
                   tol_pos=0.006, tol_rot=0.05, max_steps=100),
        ]

    # ------------------------------------------------------------ assembly
    def phases(self):
        P = self.P
        kind = self.canon.kind
        out = []
        if self.in_hand:
            out += self.pick.phases()  # kept only as the retry target if the part slips out
            self.ex.start_phase = P + "hover"
        elif kind == "bolt_head_down":
            if self.start == "bolt_standing" or (self.start == "bolt_lying" and self.side):
                out += self.pick.phases()
            else:  # leaning: stand it on its head at a staging spot, re-pick it standing
                out += self.pick.phases() + self._stand_up_phases() + self.repick.phases()
        elif kind == "nut_flat":
            if self.start == "nut_on_edge":
                out += self._topple_phases()
            out += self.pick.phases()
        elif kind in ("washer_flat", "as_grasped"):
            out += self.pick.phases()
        else:
            raise NotImplementedError(f"canon {kind!r}")
        out += [
            # a precision seat carries at 0.25 m/s: a thin washer in its light pinch tilts at 0.45
            MoveTo(P + "carry", self._carry_high, CLOSED, vmax=0.25 if self.gentle else 0.45,
                   wmax=1.5 if self.gentle else 2.0, tol_pos=0.02, tol_rot=0.08,
                   max_steps=300, grip_fn=self.hold),
            # The canonical state is tight (0.8 mm, settled): the straight drop starts from it, and a washer
            # going over an M16 shank has 0.5 mm of play.
            MoveTo(P + "hover", self._carry_to_hover, CLOSED, vmax=0.25 if self.gentle else 0.45,
                   wmax=1.5 if self.gentle else 2.0, loosen_after=80 if self.tight else 60,
                   tol_pos=0.0008 if self.tight else 0.005, tol_rot=0.02 if self.tight else 0.05,
                   settle=0.004 if self.tight else 0.03, max_steps=300, grip_fn=self.hold),
            Check(P + "held", self.still_held, on_fail=(self.repick or self.pick).prefix + "pick:hover",
                  grip_fn=self.hold),
        ]
        if self.gentle:  # a precision seat or a thin washer: carried and lowered as it is (core.SIM_FUSE)
            for ph in out[-3:-1]:
                ph.fuse = False
        return out


class StraightPlace:
    def __init__(self, ex, sim, part: str, reorient: Reorient, axis_fn, depth: float, prefix: str = "g0:",
                 release_steps: int = 6, retreat: float = 0.08, speed: float | None = None):
        """speed: drop speed (m/s); default 0.04 for a tight Reorient (no play in the seat), 0.10 otherwise."""
        self.speed = speed if speed is not None else (0.04 if reorient.tight else 0.10)
        self.ex, self.name, self.reo, self.axis_fn, self.depth = ex, part, reorient, axis_fn, depth
        self.P = "place:" + prefix
        self.release_steps, self.retreat_d = release_steps, retreat
        self._sim = sim
        self._mem: dict = {}

    def _drop(self, sim):
        """Live: TCP + (goal - reference point); the goal slides along the axis from the hover point."""
        p, R = _tcp(self.ex, sim)
        point, direction = self.axis_fn(sim)
        if self.ex.phases[self.ex.i].t == 0 or "depth" not in self._mem:
            self._mem["depth"] = float(self.depth(sim)) if callable(self.depth) else float(self.depth)
        goal = np.asarray(point, float) + self._mem["depth"] * np.asarray(direction, float)
        r = self.reo.ref(sim)
        pm, _Rm = _tcp_meas(self.ex, sim)
        if np.linalg.norm(r - pm) > 0.25:  # not in the hand any more: stay put
            return p, R
        rel = r - pm  # live: a part that swings in the pinch during the drop is followed
        if self.reo.tight:
            # Precision seat: descend only while the part is on the axis (within LAT_OK); off it, hold the
            # depth reached and correct sideways first. Under noise (DART) the hover alignment does not last
            # to the tip crossing, and a washer that meets the shank tip off-axis is knocked off.
            d = np.asarray(direction, float)
            prog = float((r - np.asarray(point, float)) @ d)
            lat = float(np.linalg.norm((r - np.asarray(point, float)) - prog * d))
            if lat > LAT_OK:
                goal = np.asarray(point, float) + max(0.0, min(prog, self._mem["depth"])) * d
        return goal - rel, R  # the TCP that puts the reference point on the goal (lag-free offset)

    def _retreat(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = _tcp(self.ex, sim)
            _pt, direction = self.axis_fn(sim)
            self._mem["ret"] = (p - self.retreat_d * np.asarray(direction, float), R.copy())
        return self._mem["ret"]

    def _rise(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = _tcp(self.ex, sim)
            self._mem["rise"] = (np.array([p[0], p[1], max(p[2], CARRY_Z)]), R.copy())
        return self._mem["rise"]

    def progress(self, sim) -> float:
        """How far (m) the part's reference point is past the hover point along the seat axis."""
        point, direction = self.axis_fn(sim)
        return float((self.reo.ref(sim) - np.asarray(point, float)) @ np.asarray(direction, float))

    def phases(self):
        P = self.P
        hold = self.reo.hold
        if self.reo.in_hand and self.progress(self._sim) > 0.005:  # a mid-task start partway down the drop
            self.ex.start_phase = P + "drop"
        return [
            MoveTo(P + "drop", self._drop, CLOSED, vmax=self.speed, tol_pos=0.001 if self.reo.tight else 0.003,
                   tol_rot=0.03 if self.reo.tight else 0.06, settle=0.006 if self.reo.tight else 0.02,
                   loosen_after=10_000 if self.reo.tight else 60,
                   max_steps=200 if self.reo.tight else 40, grip_fn=hold),
            Wait(P + "steady", 1, CLOSED, grip_fn=hold),
            Grip(P + "release", OPEN, min_steps=self.release_steps, max_steps=30),
            Wait(P + "settle", 3, OPEN),
            MoveTo(P + "retreat", self._retreat, OPEN, vmax=0.10, tol_pos=0.006, tol_rot=0.1, max_steps=100),
            MoveTo(P + "rise", self._rise, OPEN, vmax=0.20, tol_pos=0.01, tol_rot=0.2, max_steps=100),
        ]
