from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from .core import CLOSED, OPEN, Check, Grip, MoveJTo, MoveTo, Wait, down_R, finger_depths, measured_q, q_ref, retime, wrap
from .pick import LIFT_Z, PickSkill, lowest_z, main_axis, part_of, start_state
CARRY_Z = LIFT_Z
LAT_OK = 0.0012
SIDE_TURN = True

@dataclass(frozen=True)
class Canon:
    kind: str
    heading: float | None = None

def ref_point(sim, name) -> np.ndarray:
    part = part_of(sim, name)
    pos, R = sim.part_pose(name)
    if part.shape == 'bolt':
        pts = sim.env.bolt_points(name)
        a = pts['axis']
        head_bottom = pts['centre'] + a * (0.5 * (part.length + part.head_height))
        tip = pts['tip']
        return head_bottom if head_bottom[2] < tip[2] else tip
    z = R[:, 2]
    half = 0.5 * part.thickness
    return pos - half * z if z[2] > 0 else pos + half * z

def in_hand(sim, name) -> bool:
    m, d = (sim.model, sim.data)
    b = sim.env.part_body[name]
    pads = {m.geom('gripper/right_pad1').id, m.geom('gripper/left_pad1').id}
    hit = set()
    for c in d.contact[:d.ncon]:
        g1, g2 = (int(c.geom1), int(c.geom2))
        if m.geom_bodyid[g1] == b and g2 in pads:
            hit.add(g2)
        elif m.geom_bodyid[g2] == b and g1 in pads:
            hit.add(g1)
    return len(hit) == 2

def _tcp_meas(ex, sim):
    return ex.kin.fk(measured_q(sim))

def _tcp(ex, sim):
    return ex.kin.fk(q_ref(sim, ex.ref))

def _rodrigues(axis, angle) -> np.ndarray:
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-09:
        return np.eye(3)
    axis = axis / n
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K

def _frame_map(a_from, b_from, a_to, b_to) -> np.ndarray:

    def frame(a, b):
        a = a / np.linalg.norm(a)
        b = b - b @ a * a
        b = b / np.linalg.norm(b)
        return np.column_stack([a, b, np.cross(a, b)])
    return frame(a_to, b_to) @ frame(a_from, b_from).T

def staging_xy(sim, name, radius: float) -> np.ndarray:
    env = sim.env
    fx = env.fixture_pose
    c, s = (math.cos(fx.yaw), math.sin(fx.yaw))
    nominal = np.array(fx.to_world((0.125 + 0.13, 0.0)))
    others = [n for n in env._parts if n != name and (n in {tp.name for tp in env.task.parts} or n in env.active_clutter)]
    best, best_d = (None, math.inf)
    for dx in np.arange(-0.16, 0.161, 0.02):
        for dy in np.arange(-0.16, 0.161, 0.02):
            p = nominal + np.array([dx, dy])
            if not (0.38 <= p[0] <= 0.95 and -0.5 <= p[1] <= 0.25 and (math.hypot(*p) <= 0.95)):
                continue
            if fx.distance(p) < radius + 0.05:
                continue
            clear = min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - p)) - part_of(sim, n).footprint for n in others), default=1.0)
            if clear < radius + 0.05:
                continue
            d = float(np.linalg.norm(p - nominal))
            if d < best_d:
                best, best_d = (p, d)
    if best is None:
        best = sim.part_pose(name)[0][:2].copy()
    return best

class Reorient:

    def __init__(self, ex, sim, part: str, canon: Canon, hover_fn, prefix: str='g0:', tight: bool=False, inward=None):
        self.tight, self.inward = (tight, inward)
        p_ = part_of(sim, part)
        self.gentle = tight or (p_.shape == 'washer' and p_.thickness < 0.004)
        self.ex, self.name, self.canon, self.hover_fn = (ex, part, canon, hover_fn)
        self.P = 'reorient:' + prefix
        self.part = part_of(sim, part)
        self.start = start_state(sim, part)
        self.pick = PickSkill(ex, sim, part, self.P, bolt_grip='mid' if canon.kind == 'as_grasped' else 'tip')
        self.repick = None
        self.in_hand = in_hand(sim, part)
        if self.in_hand:
            self.pick._squeeze(sim)
        self._mem: dict = {}
        lying = canon.kind == 'bolt_head_down' and self.start == 'bolt_lying' and (not self.in_hand)
        self.side = lying and SIDE_TURN and self._side_feasible(sim)
        if not self.in_hand and canon.kind == 'bolt_head_down' and (self.start == 'bolt_leaning' or (lying and (not self.side))):
            self.repick = PickSkill(ex, sim, part, self.P + 're', bolt_grip='tip')
        self.pick.head_on_x = canon.kind == 'bolt_head_down' and self.start == 'bolt_lying' and (not self.in_hand)

    def _side_feasible(self, sim) -> bool:
        part = self.part
        point, _heading = self.hover_fn(sim)
        point = np.asarray(point, float)
        pad, _tip = finger_depths(part.diameter)
        ref_g = np.array([0.0, 0.0, pad]) + np.array([1.0, 0.0, 0.0]) * (part.length + part.head_height - 0.017)
        n0 = np.asarray(self.inward(sim), float) if self.inward else np.array([0.0, -1.0, 0.0])
        n0 = n0 / np.linalg.norm(n0)
        sa, sb = (np.array([-n0[1], n0[0], 0.0]), np.array([n0[1], -n0[0], 0.0]))
        away = sa if sa[:2] @ point[:2] >= sb[:2] @ point[:2] else sb
        q0 = np.array(sim.data.qpos[:6])
        cands = [away, n0, -away] + [np.array([np.cos(a), np.sin(a), 0.0]) for a in np.arange(8) * np.pi / 4]
        for n in cands:
            if float(n @ n0) < -0.5:
                continue
            Rg = _frame_map(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), n)
            tgt = point - Rg @ ref_g
            good = True
            for lift in (0.0, max(0.0, CARRY_Z - tgt[2])):
                qs, ok = self.ex.kin.solve_ik(q0, tgt + np.array([0.0, 0.0, lift]), Rg, iters=200, tol_pos=0.003, tol_rot=0.03)
                if not (ok and self.ex.kin.box_margin(qs) >= 0.05 and (self.ex.kin.body_clearance(qs) >= 0.025)):
                    good = False
                    break
            if good:
                self._mem['side_n'] = n
                return True
        return False

    def ref(self, sim) -> np.ndarray:
        if self.canon.kind != 'as_grasped':
            return ref_point(sim, self.name)
        if self.part.shape == 'bolt':
            pts = sim.env.bolt_points(self.name)
            c = 0.5 * (pts['head'] + pts['tip'])
        else:
            c = sim.part_pose(self.name)[0]
        return np.array([c[0], c[1], lowest_z(sim, self.name)])

    def _level(self, sim) -> np.ndarray:
        if self.canon.kind != 'nut_flat':
            return np.eye(3)
        if self.canon.kind == 'bolt_head_down':
            a, want = (main_axis(sim, self.name), np.array([0.0, 0.0, -1.0]))
        else:
            a = main_axis(sim, self.name)
            a = a if a[2] > 0 else -a
            want = np.array([0.0, 0.0, 1.0])
        ang = math.acos(float(np.clip(a @ want, -1.0, 1.0)))
        if ang < 0.0001 or ang > math.radians(25):
            return np.eye(3)
        return _rodrigues(np.cross(a, want), ang)

    def _carry_to_hover(self, sim):
        from . import camcheck
        p, R = _tcp(self.ex, sim)
        pm, Rm = _tcp_meas(self.ex, sim)
        point, heading = self.hover_fn(sim)
        r = self.ref(sim)
        off = r - pm
        if np.linalg.norm(off) > 0.25 and self.pick.held is not None:
            off = Rm @ self._held_ref_rel()
        key = ('hoverR', self.ex.i)
        if key not in self._mem and self.canon.kind == 'as_grasped':
            d = 0.0
            if self.part.shape == 'bolt':
                a = main_axis(sim, self.name)
                if abs(float(a[2])) < 0.97:
                    d = wrap(heading - math.atan2(a[1], a[0]))
                    if abs(d) > math.pi / 2:
                        d = wrap(d + math.pi)
            self._mem[key] = _rodrigues([0, 0, 1], d) @ R
        if key not in self._mem and self.side:
            head_w = main_axis(sim, self.name)
            n0 = np.asarray(self.inward(sim), float) if self.inward else np.append(-head_w[:2], 0.0)
            n0 = n0 / np.linalg.norm(n0)
            side_a, side_b = (np.array([-n0[1], n0[0], 0.0]), np.array([n0[1], -n0[0], 0.0]))
            point_xy = np.asarray(point, float)[:2]
            away = side_a if side_a[:2] @ point_xy >= side_b[:2] @ point_xy else side_b
            cands = ([self._mem['side_n']] if 'side_n' in self._mem else []) + [away, n0, -away]
            choice, best = (None, -math.inf)
            a_g = R.T @ head_w
            q0 = q_ref(sim, self.ex.ref)
            for n in cands:
                Rg = _frame_map(a_g, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), n)
                tgt = np.asarray(point, float) - Rg @ Rm.T @ off
                score = math.inf
                for lift in (0.0, max(0.0, CARRY_Z - tgt[2])):
                    qs, ok = self.ex.kin.solve_ik(q0, tgt + np.array([0.0, 0.0, lift]), Rg, iters=150, tol_pos=0.003, tol_rot=0.03)
                    sc = min(self.ex.kin.box_margin(qs), 0.06) + min(self.ex.kin.body_clearance(qs), 0.06) if ok else -1.0
                    score = min(score, sc)
                if score > best + 1e-06:
                    choice, best = (Rg, score)
                if score >= 0.12 - 1e-06:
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
        return (tgt, Rg)

    def _carry_high(self, sim):
        tgt, Rt = self._carry_to_hover(sim)
        p, _R = _tcp(self.ex, sim)
        hang = min(0.25, p[2] - self.ref(sim)[2])
        tgt[2] = max(tgt[2], CARRY_Z, 0.145 + hang)
        return (tgt, Rt)

    def _held_ref_rel(self):
        held = self.pick.held
        return held.R_rel @ np.zeros(3) + held.p_rel

    def still_held(self, sim) -> bool:
        p, _R = _tcp(self.ex, sim)
        return lowest_z(sim, self.name) > 0.03 and np.linalg.norm(self.ref(sim) - p) < 0.22

    def hold(self, sim=None) -> float:
        pk = self.repick or self.pick
        return pk.hold(sim)

    def _upright_R(self, sim):
        p, R = _tcp(self.ex, sim)
        head_w = main_axis(sim, self.name)
        a_g = R.T @ head_w
        tilt = math.acos(float(np.clip(-head_w[2], -1.0, 1.0)))
        if abs(float(a_g[2])) > 0.97:
            return R
        if tilt < math.radians(50):
            return _rodrigues(np.cross(head_w, [0.0, 0.0, -1.0]), tilt) @ R
        if 'n' not in self._mem:
            self._plan_stage(sim, a_g)
        return _frame_map(a_g, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), self._mem['n'])

    def _plan_stage(self, sim, a_g) -> None:
        from . import camcheck
        env = sim.env
        fx = env.fixture_pose
        p, R = _tcp_meas(self.ex, sim)
        pos, _ = sim.part_pose(self.name)
        p_rel = R.T @ (pos - p)
        q0 = q_ref(sim, self.ex.ref)
        others = [n for n in env._parts if n != self.name and (n in {tp.name for tp in env.task.parts} or n in env.active_clutter)]
        r_part = 0.5 * self.part.across_flats + 0.02
        half_len = 0.5 * (self.part.length + self.part.head_height)
        best, best_s = (None, -math.inf)
        for out in (0.15, 0.22, 0.29):
            for along in (0.0, -0.06, 0.06):
                xy = np.array(fx.to_world((0.125 + out, along)))
                if not (0.3 <= xy[0] <= 0.9 and -0.55 <= xy[1] <= 0.4 and (math.hypot(*xy) <= 0.95)):
                    continue
                if fx.distance(xy) < r_part + 0.05:
                    continue
                if min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - xy)) - part_of(sim, n).footprint for n in others), default=1.0) < r_part + 0.05:
                    continue
                for k in range(8):
                    a = 2 * math.pi * k / 8
                    n = np.array([math.cos(a), math.sin(a), 0.0])
                    Rn = _frame_map(a_g, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), n)
                    for lift in (0.004, 0.012):
                        want = np.array([xy[0], xy[1], half_len + lift])
                        tgt = want - Rn @ p_rel
                        cam = camcheck.cam_clearance_at(sim, tgt, Rn)
                        if cam < 0.03:
                            continue
                        sc, hard = (0.0, cam >= 0.06)
                        seed = q0
                        for up in (0.12, 0.06, 0.0):
                            qs, ok = self.ex.kin.solve_ik(seed, tgt + np.array([0.0, 0.0, up]), Rn, iters=120, tol_pos=0.003, tol_rot=0.03)
                            if not ok:
                                sc = -math.inf
                                break
                            box, table = (self.ex.kin.box_margin(qs), self.ex.kin.body_clearance(qs))
                            fix = self.ex.kin.fixture_clearance(sim, qs)
                            hard = hard and box >= 0.05 and (table >= 0.025) and (fix >= 0.02)
                            sc += min(box, 0.05) * 10 + min(table - 0.025, 0.0) * 100 + min(fix - 0.02, 0.0) * 100
                            seed = qs
                        if sc == -math.inf:
                            continue
                        face = camcheck.facing_at(sim, tgt, Rn)
                        sc += min(cam - 0.06, 0.0) * 100 + min(cam, 0.12) * 5 - 0.5 * face
                        sc -= 2.0 * out + 5.0 * (lift - 0.004)
                        if sc > best_s:
                            best, best_s = ((xy, n, lift), sc)
                        if hard and face <= 0.0:
                            self._mem['stage'], self._mem['n'], self._mem['stage_lift'] = (xy, n, lift)
                            return
                        if hard:
                            break
        if best is None:
            xy = staging_xy(sim, self.name, r_part)
            to_fx = np.append(np.array([fx.x, fx.y]) - p[:2], 0.0)
            best = (xy, to_fx / np.linalg.norm(to_fx), 0.004)
        self._mem['stage'], self._mem['n'], self._mem['stage_lift'] = best

    def _stage_target_with(self, sim, Rf, lift: float):
        p, R = _tcp_meas(self.ex, sim)
        if 'stage' not in self._mem:
            self._mem['stage'] = staging_xy(sim, self.name, 0.5 * self.part.across_flats + 0.02)
        xy = self._mem['stage']
        pos, _ = sim.part_pose(self.name)
        p_rel = R.T @ (pos - p)
        want = np.array([xy[0], xy[1], 0.5 * (self.part.length + self.part.head_height) + self._mem.get('stage_lift', 0.004) + lift])
        return want - Rf @ p_rel

    def _stage_target(self, sim, lift: float):
        Rf = self._upright_R(sim)
        return (self._stage_target_with(sim, Rf, lift), Rf)

    def _stage_carry(self, sim):
        t, Rf = self._stage_target(sim, 0.12)
        t[2] = max(t[2], 0.25)
        return (t, Rf)

    def _stage_lower(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            self._mem['low'] = self._stage_target(sim, 0.0)
        return self._mem['low']

    def _backoff(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = _tcp(self.ex, sim)
            self._mem['bo'] = (p - 0.07 * R[:, 2], R.copy())
        return self._mem['bo']

    def _rise(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = _tcp(self.ex, sim)
            self._mem['rise'] = (np.array([p[0], p[1], 0.3]), R.copy())
        return self._mem['rise']

    def _stand_up_phases(self):
        P = self.P
        hold = self.pick.hold
        return [MoveTo(P + 'stage:carry', self._stage_carry, CLOSED, vmax=0.25, wmax=1.2, tol_pos=0.008, tol_rot=0.04, max_steps=300, grip_fn=hold), MoveTo(P + 'stage:lower', self._stage_lower, CLOSED, vmax=0.06, tol_pos=0.003, tol_rot=0.03, max_steps=200, grip_fn=hold), Wait(P + 'stage:steady', 1, CLOSED, grip_fn=hold), Grip(P + 'stage:release', OPEN, min_steps=6, max_steps=30), Wait(P + 'stage:settle', 4, OPEN), MoveTo(P + 'stage:backoff', self._backoff, OPEN, vmax=0.08, tol_pos=0.006, tol_rot=0.1, max_steps=100), MoveTo(P + 'stage:rise', self._rise, OPEN, vmax=retime(0.2, 'up'), tol_pos=0.01, tol_rot=0.2, max_steps=120)]

    def _topple_side(self, sim):
        if 'side' not in self._mem:
            pos, R = sim.part_pose(self.name)
            a = R[:, 2].copy()
            a[2] = 0.0
            a /= np.linalg.norm(a)
            others = [n for n in sim.env._parts if n != self.name and (n in {tp.name for tp in sim.env.task.parts} or n in sim.env.active_clutter)]
            d = 0.5 * self.part.thickness + 0.025

            def clear(sgn):
                q = pos[:2] - sgn * a[:2] * d
                parts = min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - q)) for n in others), default=1.0)
                return min(parts, sim.env.fixture_pose.distance(q) + 0.01)
            sgn = 1.0 if clear(1.0) >= clear(-1.0) else -1.0
            self._mem['side'] = (pos.copy(), sgn * a)
        return self._mem['side']

    def _topple_pose(self, sim, frac: float, above: float):
        pos, a = self._topple_side(sim)
        d0 = 0.5 * self.part.thickness + 0.025
        travel = self.part.thickness + 0.03
        xy = pos[:2] - a[:2] * d0 + a[:2] * travel * frac
        h = 0.75 * self.part.across_flats
        _pad, tip = finger_depths(0.0)
        yaw = math.atan2(a[1], a[0]) + math.pi / 2
        return (np.array([xy[0], xy[1], h + tip + above]), down_R(yaw))

    def _topple_phases(self):
        P = self.P
        return [MoveTo(P + 'topple:hover', lambda s: self._topple_pose(s, 0.0, 0.1), CLOSED, vmax=retime(0.3, 'transit'), tol_pos=0.006, tol_rot=0.05, max_steps=200), MoveTo(P + 'topple:down', lambda s: self._topple_pose(s, 0.0, 0.0), CLOSED, vmax=0.08, tol_pos=0.002, tol_rot=0.03, max_steps=100), MoveTo(P + 'topple:push', lambda s: self._topple_pose(s, 1.0, 0.0), CLOSED, vmax=0.05, tol_pos=0.002, tol_rot=0.03, max_steps=120), MoveTo(P + 'topple:up', lambda s: self._topple_pose(s, 1.0, 0.1), OPEN, vmax=retime(0.15, 'up'), tol_pos=0.006, tol_rot=0.05, max_steps=100)]

    def phases(self):
        P = self.P
        kind = self.canon.kind
        out = []
        if self.in_hand:
            out += self.pick.phases()
            self.ex.start_phase = P + 'hover'
        elif kind == 'bolt_head_down':
            if self.start == 'bolt_standing' or (self.start == 'bolt_lying' and self.side):
                out += self.pick.phases()
            else:
                out += self.pick.phases() + self._stand_up_phases() + self.repick.phases()
        elif kind == 'nut_flat':
            if self.start == 'nut_on_edge':
                out += self._topple_phases()
            out += self.pick.phases()
        elif kind in ('washer_flat', 'as_grasped'):
            out += self.pick.phases()
        else:
            raise NotImplementedError(f'canon {kind!r}')
        out += [MoveTo(P + 'carry', self._carry_high, CLOSED, vmax=0.25 if self.gentle else 0.45, wmax=1.5 if self.gentle else 2.0, tol_pos=0.02, tol_rot=0.08, max_steps=300, grip_fn=self.hold), MoveTo(P + 'hover', self._carry_to_hover, CLOSED, vmax=0.25 if self.gentle else 0.45, wmax=1.5 if self.gentle else 2.0, loosen_after=80 if self.tight else 60, tol_pos=0.0008 if self.tight else 0.005, tol_rot=0.02 if self.tight else 0.05, settle=0.004 if self.tight else 0.03, max_steps=300, grip_fn=self.hold), Check(P + 'held', self.still_held, on_fail=(self.repick or self.pick).prefix + 'pick:hover', grip_fn=self.hold)]
        if self.gentle:
            for ph in out[-3:-1]:
                ph.fuse = False
        return out

class StraightPlace:

    def __init__(self, ex, sim, part: str, reorient: Reorient, axis_fn, depth: float, prefix: str='g0:', release_steps: int=6, retreat: float=0.08, speed: float | None=None):
        self.speed = speed if speed is not None else 0.04 if reorient.tight else 0.1
        self.ex, self.name, self.reo, self.axis_fn, self.depth = (ex, part, reorient, axis_fn, depth)
        self.P = 'place:' + prefix
        self.release_steps, self.retreat_d = (release_steps, retreat)
        self._sim = sim
        self._mem: dict = {}

    def _drop(self, sim):
        p, R = _tcp(self.ex, sim)
        point, direction = self.axis_fn(sim)
        if self.ex.phases[self.ex.i].t == 0 or 'depth' not in self._mem:
            self._mem['depth'] = float(self.depth(sim)) if callable(self.depth) else float(self.depth)
        goal = np.asarray(point, float) + self._mem['depth'] * np.asarray(direction, float)
        r = self.reo.ref(sim)
        pm, _Rm = _tcp_meas(self.ex, sim)
        if np.linalg.norm(r - pm) > 0.25:
            return (p, R)
        rel = r - pm
        if self.reo.tight:
            d = np.asarray(direction, float)
            prog = float((r - np.asarray(point, float)) @ d)
            lat = float(np.linalg.norm(r - np.asarray(point, float) - prog * d))
            if lat > LAT_OK:
                goal = np.asarray(point, float) + max(0.0, min(prog, self._mem['depth'])) * d
        return (goal - rel, R)

    def _retreat(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = _tcp(self.ex, sim)
            _pt, direction = self.axis_fn(sim)
            self._mem['ret'] = (p - self.retreat_d * np.asarray(direction, float), R.copy())
        return self._mem['ret']

    def _rise(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = _tcp(self.ex, sim)
            self._mem['rise'] = (np.array([p[0], p[1], max(p[2], CARRY_Z)]), R.copy())
        return self._mem['rise']

    def progress(self, sim) -> float:
        point, direction = self.axis_fn(sim)
        return float((self.reo.ref(sim) - np.asarray(point, float)) @ np.asarray(direction, float))

    def phases(self):
        P = self.P
        hold = self.reo.hold
        if self.reo.in_hand and self.progress(self._sim) > 0.005:
            self.ex.start_phase = P + 'drop'
        return [MoveTo(P + 'drop', self._drop, CLOSED, vmax=self.speed, tol_pos=0.001 if self.reo.tight else 0.003, tol_rot=0.03 if self.reo.tight else 0.06, settle=0.006 if self.reo.tight else 0.02, loosen_after=10000 if self.reo.tight else 60, max_steps=200 if self.reo.tight else 40, grip_fn=hold), Wait(P + 'steady', 1, CLOSED, grip_fn=hold), Grip(P + 'release', OPEN, min_steps=self.release_steps, max_steps=30), Wait(P + 'settle', 3, OPEN), MoveTo(P + 'retreat', self._retreat, OPEN, vmax=0.1, tol_pos=0.006, tol_rot=0.1, max_steps=100), MoveTo(P + 'rise', self._rise, OPEN, vmax=0.2, tol_pos=0.01, tol_rot=0.2, max_steps=100)]
