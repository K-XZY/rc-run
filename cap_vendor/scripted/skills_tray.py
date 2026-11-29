from __future__ import annotations
import math
from dataclasses import dataclass, field, fields
from typing import Callable
import numpy as np
from .core import OPEN, CLOSED, TABLE_GUARD, ZERO, Check, Grip, MoveTo, Phase, Wait, down_R, finger_depths, gripper_meas, hold_dq, measured_q, q_ref, rot_err, wrap
from .pick import LIFT_Z, lowest_z, main_axis, part_of
RELEASE_GAP = 0.01
STAND_GAP = 0.006
SORT_FAST = False
SORT_FAST_LIFT_V = 0.3
SORT_FAST_CLEAR = 0.03
SORT_FAST_LATCH = 0.006
SORT_FAST_HIGH = True
SORT_FAST_DESCENT_V = 0.2
SORT_FAST_PICK_STARTS = ('bolt_lying', 'nut_flat', 'washer_flat')
SORT_FAST_NEAR = 0.035

def _slot_xy(sim, goal) -> np.ndarray:
    env = sim.env
    slots = env._tray_slots()
    pos, _q = env.seated_pose(goal, *slots.get(goal.part, (0, 1)))
    return np.array(pos[:2], float)
TRAY_BLOCK_CLEAR = 0.0
TRAY_BLOCK_CLEAR_FLAT = 0.0

def _away_from_block(tray, xy, sim=None, part: str | None=None) -> np.ndarray:
    clear = TRAY_BLOCK_CLEAR
    if sim is not None and part is not None and (part_of(sim, part).shape != 'bolt'):
        clear = TRAY_BLOCK_CLEAR_FLAT
    if not clear:
        return np.asarray(xy, float)
    _long, inward = _tray_axes(tray)
    return np.asarray(xy, float) - clear * inward[:2]

def _tray_axes(tray):
    c, s = (math.cos(tray.yaw), math.sin(tray.yaw))
    return (np.array([-s, c, 0.0]), np.array([c, s, 0.0]))

class SortSkill:

    def __init__(self, ex, sim, goal, pick, prefix: str=''):
        self.ex, self.goal, self.pick, self.prefix = (ex, goal, pick, prefix)
        self.name = goal.part
        self.tray = sim.env.seats['tray']

    def _tcp(self, sim):
        return self.ex.kin.fk(q_ref(sim, self.ex.ref))

    def _centre(self, sim) -> np.ndarray:
        if part_of(sim, self.name).shape == 'bolt':
            pts = sim.env.bolt_points(self.name)
            return 0.5 * (pts['head'] + pts['tip'])
        return sim.part_pose(self.name)[0]

    def _yaw(self, sim, R) -> float:
        cur = math.atan2(R[1, 1], R[0, 1])
        long_dir, _in = _tray_axes(self.tray)
        long_yaw = math.atan2(long_dir[1], long_dir[0])
        a = main_axis(sim, self.name)
        if part_of(sim, self.name).shape == 'bolt' and abs(float(a[2])) < 0.97:
            d = wrap(long_yaw - math.atan2(a[1], a[0]))
        else:
            d = wrap(long_yaw - cur)
        if abs(d) > math.pi / 2:
            d = wrap(d + math.pi)
        return cur + d

    def _offset_xy(self, sim, p, R) -> np.ndarray:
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
        return (np.array([xy[0], xy[1], LIFT_Z]), down_R(self._yaw(sim, R)))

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
        return [MoveTo(P + 'sort:carry', self._carry, CLOSED, vmax=0.22, tol_pos=0.008, tol_rot=0.05, max_steps=250, grip_fn=self.pick.hold), Check(P + 'sort:held', self.still_held, on_fail=self.pick.prefix + 'pick:hover', grip_fn=self.pick.hold), MoveTo(P + 'sort:lower', self._lower, CLOSED, vmax=0.08, tol_pos=0.004, tol_rot=0.05, max_steps=150, grip_fn=self.pick.hold), Grip(P + 'sort:release', OPEN, min_steps=6, max_steps=30), Wait(P + 'sort:settle', 4, OPEN), MoveTo(P + 'sort:retreat', self._retreat, OPEN, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=120)]

def _frame_map(a_from, b_from, a_to, b_to) -> np.ndarray:

    def frame(a, b):
        a = a / np.linalg.norm(a)
        b = b - b @ a * a
        b = b / np.linalg.norm(b)
        return np.column_stack([a, b, np.cross(a, b)])
    return frame(a_to, b_to) @ frame(a_from, b_from).T

class StandSkill(SortSkill):

    def _final_R(self, sim):
        p, R = self._tcp(sim)
        head_w = main_axis(sim, self.name)
        a_g = R.T @ head_w
        if abs(float(a_g[2])) > 0.97:
            return (down_R(self._yaw(sim, R)), True)
        tilt = math.acos(float(np.clip(-head_w[2], -1.0, 1.0)))
        if tilt < math.radians(50):
            axis = np.cross(head_w, [0.0, 0.0, -1.0])
            axis /= np.linalg.norm(axis)
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            Rot = np.eye(3) + math.sin(tilt) * K + (1 - math.cos(tilt)) * K @ K
            return (Rot @ R, True)
        if getattr(self, '_n', None) is None:
            long_dir, inward = _tray_axes(self.tray)
            self._n = inward
        return (_frame_map(a_g, np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), self._n), False)

    def _target(self, sim, lift: float):
        p, R = self._tcp(sim)
        pos, _ = sim.part_pose(self.name)
        p_rel = R.T @ (pos - p)
        if self.pick.held is not None and np.linalg.norm(p_rel) > 0.2:
            p_rel = self.pick.held.p_rel
        Rf, topdown = self._final_R(sim)
        seat_xy = _slot_xy(sim, self.goal)
        part = part_of(sim, self.name)
        z = self.tray.floor_z + 0.5 * (part.length + part.head_height) + STAND_GAP + lift
        want = np.array([seat_xy[0], seat_xy[1], z])
        return (want - Rf @ p_rel, Rf)

    def _carry(self, sim):
        p, R = self._tcp(sim)
        tgt, Rf = self._target(sim, 0.0)
        tgt[2] = max(tgt[2], LIFT_Z - 0.05)
        return (tgt, Rf)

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
        return [MoveTo(P + 'stand:carry', self._carry, CLOSED, vmax=0.25, wmax=1.2, tol_pos=0.008, tol_rot=0.04, max_steps=300, grip_fn=self.pick.hold), Check(P + 'stand:held', self.still_held, on_fail=self.pick.prefix + 'pick:hover', grip_fn=self.pick.hold), MoveTo(P + 'stand:lower', self._lower, CLOSED, vmax=0.06, tol_pos=0.003, tol_rot=0.03, max_steps=200, grip_fn=self.pick.hold), Wait(P + 'stand:steady', 4, CLOSED, grip_fn=self.pick.hold), Grip(P + 'stand:release', OPEN, min_steps=6, max_steps=30), Wait(P + 'stand:settle', 4, OPEN), MoveTo(P + 'stand:backoff', self._backoff, OPEN, vmax=0.08, tol_pos=0.006, tol_rot=0.1, max_steps=100), MoveTo(P + 'stand:retreat', self._retreat, OPEN, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=120)]
SORT_CANON = {'bolt': 'bolt_head_down', 'nut': 'nut_flat', 'washer': 'washer_flat'}
HOVER_FLAT, DROP_FLAT = (0.06, 0.034)
HOVER_BOLT, DROP_BOLT = (0.05, 0.044)

def _tray_heading(tray) -> float:
    long_dir, _in = _tray_axes(tray)
    return math.atan2(long_dir[1], long_dir[0])

def robot_fixture_clearance(kin, sim, q) -> float:
    from . import camcheck
    kin.fk(q)
    m, d = (kin.model, kin.data)
    g = getattr(kin, '_near_geoms', None)
    if g is None:
        g = np.array([i for i in kin.guard_geoms if m.geom_rbound[i] < 0.1], int)
        kin._near_geoms = g
    local = camcheck._to_fixture(sim, d.geom_xpos[g])
    r = m.geom_rbound[g]
    return float(min((camcheck._box_dist(local, camcheck.BLOCK) - r).min(), (camcheck._box_dist(local, camcheck.TRAY) - r).min()))

def _stand_reorient_cls():
    from .reorient import Reorient, _frame_map as _fm, _tcp, _tcp_meas, part_of as _part_of, staging_xy

    class StandReorient(Reorient):
        WRIST_CLEAR = 0.03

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
                    if min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - xy)) - _part_of(sim, n).footprint for n in others), default=1.0) < r_part + 0.05:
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
                            sc, hard = (0.0, cam >= 0.06)
                            qp = q0
                            for up in (0.12, 0.06, 0.0):
                                qs, ok = self.ex.kin.solve_ik(qp, tgt + np.array([0.0, 0.0, up]), Rn, iters=120, tol_pos=0.003, tol_rot=0.03)
                                qp = qs
                                if not ok:
                                    sc = -math.inf
                                    break
                                box, table = (self.ex.kin.box_margin(qs), self.ex.kin.body_clearance(qs))
                                wc = robot_fixture_clearance(self.ex.kin, sim, qs)
                                hard = hard and box >= 0.05 and (table >= 0.025) and (wc >= self.WRIST_CLEAR)
                                sc += min(box, 0.05) * 10 + min(table - 0.025, 0.0) * 100 + min(wc - self.WRIST_CLEAR, 0.0) * 200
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

        def _backoff(self, sim):
            if self.ex.phases[self.ex.i].t == 0:
                p, R = _tcp(self.ex, sim)
                side = abs(float(R[2, 2])) < 0.5
                up = np.array([0.0, 0.0, 0.03 if side else 0.0])
                self._mem['bo'] = (p - 0.07 * R[:, 2] + up, R.copy())
            return self._mem['bo']

        def _down(self, sim) -> bool:
            low = lowest_z(sim, self.name)
            return low <= self._mem.get('stage_lift', 0.004) + 0.003 or self.ex.kin.body_clearance(data=sim.data) < TABLE_GUARD + 0.002

        def _stand_up_phases(self):
            ph = super()._stand_up_phases()
            for k, x in enumerate(ph):
                if x.name.endswith('stage:lower'):
                    ph[k] = MoveUntil(x.name, x.target_fn, CLOSED, vmax=x.vmax, tol_pos=x.tol_pos, tol_rot=x.tol_rot, max_steps=120, grip_fn=x.grip_fn, done_fn=self._down)
                elif x.name.endswith('stage:backoff'):
                    x.max_steps = 40
            return no_pause(ph)
    return StandReorient

@dataclass
class OpenUntil(Phase):
    open_to: float = OPEN - 0.06

    def step(self, ex, sim):
        from . import core
        g = gripper_meas(sim)
        done = g >= self.open_to
        if core.release_early(self, ex, sim) and core.pads_clear(self, g) and (not done):
            done = True
        return (ZERO.copy() if done else hold_dq(self, ex, sim), OPEN, done)

@dataclass
class CloseGrip(Grip):

    def step(self, ex, sim):
        dq, g, done = super().step(ex, sim)
        if not done and self.t >= self.min_steps and (self._still >= 1):
            return (ZERO.copy(), g, True)
        return (dq, g, done)

def no_pause(phases):
    out = []
    for x in phases:
        n = x.name
        if 'pick:' in n:
            if isinstance(x, Wait) and n.endswith('pick:steady'):
                x.steps = min(x.steps, 2)
            if type(x) is Grip and n.endswith('pick:close'):
                x = CloseGrip(n, x.value, min_steps=x.min_steps, max_steps=x.max_steps, eps=x.eps, value_fn=x.value_fn)
            out.append(x)
            continue
        if isinstance(x, Grip) and float(x.value) >= OPEN - 1e-06 and n.endswith('release'):
            out.append(OpenUntil(n, max_steps=30))
            continue
        if isinstance(x, Wait) and n.endswith('settle'):
            continue
        if isinstance(x, Wait) and n.endswith('steady'):
            x.steps = min(x.steps, 1)
        if isinstance(x, MoveTo) and 'place:' in n and n.endswith('drop'):
            x.settle = max(x.settle, 0.05)
        if isinstance(x, MoveTo) and n.endswith(('backoff', 'retreat', 'rise')):
            x.deadband = False
            x.settle = max(x.settle, 0.08)
            x.tol_pos = max(x.tol_pos, 0.012)
        out.append(x)
    return out

@dataclass
class FastDescend(MoveTo):
    v_fast: float = 0.0
    slow_steps: int = 10
    near: float = 0.03
    _last: object = field(default=None, init=False)

    def reset(self):
        super().reset()
        self._last = None

    @classmethod
    def of(cls, x: MoveTo, **kw) -> 'FastDescend':
        return cls(**{f.name: getattr(x, f.name) for f in fields(x) if f.init}, **kw)

    def step(self, ex, sim):
        fast = False
        if self.v_fast > self.vmax and self.t >= self.slow_steps and (self._last is not None):
            p, _R = ex.kin.fk(q_ref(sim, ex.ref))
            fast = float(np.linalg.norm(self._last - p)) > self.near
        fn, v0 = (self.target_fn, self.vmax)

        def tf(s):
            pos, R = fn(s)
            self._last = np.array(pos, float)
            return (pos, R)
        self.target_fn, self.vmax = (tf, self.v_fast if fast else v0)
        try:
            return super().step(ex, sim)
        finally:
            self.target_fn, self.vmax = (fn, v0)

@dataclass
class MoveUntil(MoveTo):
    done_fn: Callable = None

    def step(self, ex, sim):
        dq, g, done = super().step(ex, sim)
        if not done and self.done_fn is not None and self.done_fn(sim):
            return (np.zeros(6), g, True)
        return (dq, g, done)

def tray_phases(ex, sim, goal, prefix: str, canon_kind: str):
    from .reorient import Canon, Reorient, StraightPlace
    if canon_kind == 'bolt_head_down':
        Reorient = _stand_reorient_cls()
    tray = sim.env.seats['tray']
    bolt = canon_kind.startswith('bolt')
    h = HOVER_BOLT if bolt else HOVER_FLAT
    depth = DROP_BOLT if bolt else DROP_FLAT

    def hover(s):
        xy = _away_from_block(tray, _slot_xy(s, goal), s, goal.part)
        return (np.array([xy[0], xy[1], tray.floor_z + h]), _tray_heading(tray))

    def axis(s):
        pt, _yaw = hover(s)
        return (pt, np.array([0.0, 0.0, -1.0]))
    _long, inward = _tray_axes(tray)
    reo = Reorient(ex, sim, goal.part, Canon(canon_kind), hover, prefix, inward=lambda s: inward)
    place = StraightPlace(ex, sim, goal.part, reo, axis, depth, prefix)
    return (no_pause(reo.phases() + place.phases()), reo)

def sort_phases(ex, sim, goal, prefix: str='g0:'):
    from .reorient import Canon, Reorient, StraightPlace
    tray = sim.env.seats['tray']
    fast = SORT_FAST

    def release_z(s, q) -> float:
        p, _R = ex.kin.fk(q)
        low = lowest_z(s, goal.part)
        hanging = part_of(s, goal.part).shape == 'bolt' and abs(float(main_axis(s, goal.part)[2])) > 0.97
        want = tray.floor_z + (0.006 if hanging else RELEASE_GAP)
        width = reo.pick.held.width if reo.pick.held else 0.03
        tips_ok = tray.top_z + 0.004 + finger_depths(width)[1] - (p[2] - low)
        return max(want, tips_ok)

    def hover(s):
        xy = _away_from_block(tray, _slot_xy(s, goal), s, goal.part)
        z = release_z(s, measured_q(s)) if fast else tray.floor_z + HOVER_FLAT
        return (np.array([xy[0], xy[1], z]), _tray_heading(tray))

    def axis(s):
        return (hover(s)[0], np.array([0.0, 0.0, -1.0]))
    reo = Reorient(ex, sim, goal.part, Canon('as_grasped'), hover, prefix)

    def depth(s):
        return tray.floor_z + HOVER_FLAT - release_z(s, q_ref(s, ex.ref))
    place = StraightPlace(ex, sim, goal.part, reo, axis, depth, prefix)
    phases = no_pause(reo.phases() + place.phases())
    if fast:
        phases = _sort_fast(ex, goal, tray, reo, phases)
    return (phases, reo)

def _sort_fast(ex, goal, tray, reo, phases):
    from rc_engine.tasks.fixture import BLOCK_TOP_Z
    st: dict = {}

    def clear_z(s) -> float:
        pm, _R = ex.kin.fk(measured_q(s))
        hang = min(0.25, float(pm[2]) - lowest_z(s, goal.part))
        return BLOCK_TOP_Z + SORT_FAST_CLEAR + hang

    def lift(s):
        if ex.phases[ex.i].t == 0 or 'lift' not in st:
            p, R = ex.kin.fk(q_ref(s, ex.ref))
            st['lift'] = (np.array([p[0], p[1], max(float(p[2]), clear_z(s) + 0.005)]), R.copy())
        return st['lift']

    def carry(s):
        ph = ex.phases[ex.i]
        tgt, R = reo._carry_to_hover(s)
        if ph.name.endswith(':carry') and ph.t == 0:
            st['down'] = False
        if not st.get('down'):
            up = np.array(tgt, float)
            up[2] = max(float(up[2]), clear_z(s))
            if SORT_FAST_HIGH:
                return (up, R)
            p, Rq = ex.kin.fk(q_ref(s, ex.ref))
            if float(np.linalg.norm(p[:2] - up[:2])) < SORT_FAST_LATCH and float(np.linalg.norm(rot_err(R, Rq))) < 0.15:
                st['down'] = True
            else:
                return (up, R)
        return (tgt, R)
    out = []
    for x in phases:
        n = x.name
        flat = str(getattr(reo, 'start', '')) in SORT_FAST_PICK_STARTS
        if type(x) is MoveTo and n.endswith('pick:descend') and n.startswith(reo.P) and (SORT_FAST_DESCENT_V > 0):
            if flat:
                x = FastDescend.of(x, v_fast=SORT_FAST_DESCENT_V, slow_steps=10, near=SORT_FAST_NEAR)
        elif isinstance(x, MoveTo) and n.endswith('pick:lift') and n.startswith(reo.P) and (not flat):
            pass
        elif isinstance(x, MoveTo) and n.endswith('pick:lift') and n.startswith(reo.P):
            x.target_fn, x.vmax, x.settle = (lift, SORT_FAST_LIFT_V, max(x.settle, 0.08))
        elif isinstance(x, MoveTo) and n in (reo.P + 'carry', reo.P + 'hover'):
            x.target_fn = carry
        elif n.startswith('place:') and n.endswith((':drop', ':steady')):
            continue
        out.append(x)
    return out

def stand_phases(ex, sim, goal, prefix: str='g0:'):
    return tray_phases(ex, sim, goal, prefix, 'bolt_head_down')

def tray_canonical(sim, goal, form: str) -> dict:
    tray = sim.env.seats['tray']
    kind = 'bolt_head_down' if form == 'stand' else SORT_CANON[part_of(sim, goal.part).shape]
    bolt = kind.startswith('bolt')
    h = HOVER_BOLT if bolt else HOVER_FLAT

    def hover(s):
        xy = _away_from_block(tray, _slot_xy(s, goal), s, goal.part)
        return (np.array([xy[0], xy[1], tray.floor_z + h]), _tray_heading(tray))
    return dict(kind=kind, hover=hover, axis=lambda s: (hover(s)[0], np.array([0.0, 0.0, -1.0])), depth=DROP_BOLT if bolt else DROP_FLAT)
