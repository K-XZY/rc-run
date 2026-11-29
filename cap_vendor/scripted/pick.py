from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from .core import CLOSED, OPEN, Check, Grip, MoveJTo, MoveTo, Wait, down_R, finger_depths, grip_cmd_for_gap, q_ref, retime, wrap
HOVER_Z = 0.26
LIFT_Z = 0.36
PRESHAPE_MARGIN = 0.025
PRESHAPE_THIN = PRESHAPE_MARGIN
SQUEEZE = 0.1
SQUEEZE_THIN = 0.035
TILT_AWAY = math.radians(25.0)
SQUEEZE_WASHER = 0.04
CLOSE_RAMP_THIN = 0.02
CLOSE_RAMP_OD = 0.032
SQUEEZE_AIR = SQUEEZE_THIN

@dataclass
class Held:
    name: str
    shape: str
    width: float
    p_rel: np.ndarray
    R_rel: np.ndarray
    axis_g: np.ndarray
    grasp: str

def part_of(sim, name):
    return sim.env._parts[name].part

def main_axis(sim, name) -> np.ndarray:
    _p, R = sim.part_pose(name)
    return R[:, 0] if part_of(sim, name).shape == 'bolt' else R[:, 2]

def lowest_z(sim, name) -> float:
    pos, R = sim.part_pose(name)
    low = math.inf
    for c in part_of(sim, name).colliders:
        a = R[:, 0] if c.along == 'x' else R[:, 2]
        centre = pos + R @ np.asarray(c.pos, float)
        az = abs(float(a[2]))
        low = min(low, float(centre[2]) - c.half * az - c.radius * math.sqrt(max(0.0, 1.0 - az * az)))
    return low

def start_state(sim, name) -> str:
    shape = part_of(sim, name).shape
    a = main_axis(sim, name)
    tilt = math.degrees(math.acos(min(1.0, abs(float(a[2])))))
    if shape == 'bolt':
        return 'bolt_standing' if tilt < 10 else 'bolt_leaning' if tilt < 70 else 'bolt_lying'
    if shape == 'nut':
        return 'nut_flat' if tilt < 30 else 'nut_on_edge'
    return f'{shape}_flat' if tilt < 30 else f'{shape}_tilted'

class PickSkill:

    def __init__(self, ex, sim, name: str, prefix: str='', bolt_grip: str='mid'):
        self.ex, self.name, self.prefix, self.bolt_grip = (ex, name, prefix, bolt_grip)
        self.part = part_of(sim, name)
        self.shape = self.part.shape
        self.others = [n for n in sim.env._parts if n != name and (n in {tp.name for tp in sim.env.task.parts} or n in sim.env.active_clutter)]
        self.held: Held | None = None
        self._yaw = None
        self._plan = None

    def grasp(self, sim) -> dict:
        p = self.part
        pos, R = sim.part_pose(self.name)
        if self.shape == 'bolt':
            pts = sim.env.bolt_points(self.name)
            to_tip = pts['tip'] - pts['under_head']
            to_tip /= np.linalg.norm(to_tip)
            if float(to_tip[2]) > 0.94:
                g = pts['tip'] - min(0.035, 0.4 * p.length) * to_tip
                return dict(point=g, yaw=None, width=p.diameter, clear=0.003, kind='bolt_standing')
            g = pts['under_head'] + min(0.045, 0.45 * p.length) * to_tip
            if self.bolt_grip == 'tip' and abs(float(to_tip[2])) < 0.34:
                g = pts['tip'] - 0.017 * to_tip
            elif abs(float(to_tip[2])) >= 0.34:
                horiz = max(math.hypot(to_tip[0], to_tip[1]), 0.2)
                s_tip = min(max(0.55 * p.length, 0.0215 / horiz + 0.005), p.length - 0.008)
                g = pts['tip'] - s_tip * to_tip
            yaw = math.atan2(to_tip[1], to_tip[0]) + math.pi / 2
            return dict(point=g, yaw=yaw, width=p.diameter, clear=0.003, kind='bolt_side')
        if self.shape == 'nut':
            a = R[:, 2]
            if abs(float(a[2])) > 0.7:
                base = math.atan2(R[1, 0], R[0, 0])
                corner = getattr(self, '_corner_pick', False)
                return dict(point=pos.copy(), yaw=[base + k * math.pi / 3 for k in range(3)], corner_yaw=[base + math.pi / 6 + k * math.pi / 3 for k in range(3)], width=p.across_flats * (2.0 / math.sqrt(3.0) if corner else 1.0), clear=min(0.0015, 0.3 * p.thickness), kind='nut_flat')
            corner = getattr(self, '_corner_pick', False)
            ax = math.atan2(a[1], a[0])
            return dict(point=pos.copy(), yaw=[ax], corner_yaw=[ax + math.pi / 2], width=p.across_flats * 2.0 / math.sqrt(3.0) if corner else p.thickness, clear=0.003, kind='nut_edge')
        clear = -0.002 if p.thickness < 0.004 else float(np.clip(0.35 * p.thickness, 0.0008, 0.003))
        return dict(point=pos.copy(), yaw=None, width=p.outer_diameter, clear=clear, kind='washer_flat')

    def _clutter_cost(self, sim, point, yaw) -> float:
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
        if lowest_z(sim, self.name) > 0.03:
            return 1.0
        if self.shape == 'bolt' and start_state(sim, self.name) != 'bolt_lying':
            return 1.0
        fx = sim.env.fixture_pose
        gap = self._gap
        d = np.array([math.cos(yaw), math.sin(yaw)])
        e = np.array([-d[1], d[0]])
        best = math.inf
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
        want = g['yaw']
        corner = set()
        if want is None:
            cands = [cur + math.radians(a) for a in range(-90, 91, 15)]
        elif isinstance(want, list):
            cands = list(want)
            if g.get('corner_yaw'):
                corner = set(range(len(cands), len(cands) + len(g['corner_yaw'])))
                cands += list(g['corner_yaw'])
        else:
            cands = [want]
        from .camcheck import cam_clearance_at
        best, best_score = (cur, -math.inf)
        tcp = np.array([g['point'][0], g['point'][1], g['point'][2] + self.pad_d])
        both = not (getattr(self, 'head_on_x', False) and g.get('kind') == 'bolt_side')
        best_corner = False
        for ci, c0 in enumerate(cands):
            for c in (cur + wrap(c0 - cur), cur + wrap(c0 + math.pi - cur)) if both else (cur + wrap(c0 - cur),):
                clear = min(self._clutter_cost(sim, g['point'], c), 0.03)
                fixture = self._fixture_cost(sim, g['point'], c)
                clear = min(clear, 0.03) if fixture >= 0.005 else -1.0
                from . import camcheck
                cam = 10.0 * min(camcheck.cam_clearance_at(sim, tcp, down_R(c)), 0.06) if camcheck.CAMERA_AWARE else 0.6
                score = cam + clear * 10.0 - 0.05 * abs(c - cur) - (0.5 if ci in corner else 0.0)
                if score > best_score:
                    best, best_score, best_corner = (c, score, ci in corner)
        self._corner_pick = best_corner
        self._tilt = None
        if lowest_z(sim, self.name) <= 0.03 and self._fixture_cost(sim, g['point'], best) < 0.005:
            n = self._away_from_fixture(sim, g['point'])
            if n is not None:
                along = math.atan2(-n[0], n[1])
                c_best, d_best = (best, -1.0)
                for c0 in cands:
                    for c in (cur + wrap(c0 - cur), cur + wrap(c0 + math.pi - cur)):
                        dd = abs(math.cos(c - along))
                        if dd > d_best:
                            c_best, d_best = (c, dd)
                best, self._tilt = (c_best, (n, TILT_AWAY))
        return best

    def _away_from_fixture(self, sim, point):
        fx = sim.env.fixture_pose
        loc = fx.to_local(point[:2])
        from rc_engine.tasks.fixture import HALF_FOOTPRINT
        hx, hy = HALF_FOOTPRINT
        clamped = np.array([np.clip(loc[0], -hx, hx), np.clip(loc[1], -hy, hy)])
        v = loc - clamped
        if np.linalg.norm(v) < 1e-06:
            return None
        v = v / np.linalg.norm(v)
        c, s_ = (math.cos(fx.yaw), math.sin(fx.yaw))
        w = np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])
        return np.array([w[0], w[1], 0.0])

    def _R(self, yaw):
        R = down_R(yaw)
        tilt = getattr(self, '_tilt', None)
        if not tilt:
            return R
        n, th = tilt
        axis = np.cross(np.array([0.0, 0.0, -1.0]), -n)
        nrm = np.linalg.norm(axis)
        if nrm < 1e-06:
            return R
        axis = axis / nrm
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        Rot = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        return Rot @ R

    def _setup(self, sim):
        g = self.grasp(sim)
        thin = self.shape == 'washer' and self.part.thickness < 0.004
        self._width = g['width']
        self._gap = g['width'] + (PRESHAPE_THIN if thin else PRESHAPE_MARGIN)
        self.preshape = min(OPEN, grip_cmd_for_gap(self._gap))
        self.pad_d, self.tip_d = finger_depths(g['width'])
        return g

    def _hover(self, sim):
        g = self._setup(sim)
        p_now, R_now = self.ex.kin.fk(q_ref(sim, self.ex.ref))
        pos_now, _ = sim.part_pose(self.name)
        if lowest_z(sim, self.name) > 0.03 and np.linalg.norm(pos_now - p_now) < 0.2:
            return (np.array([p_now[0], p_now[1], max(p_now[2], HOVER_Z + 0.05)]), R_now)
        key = ('rise', self.ex.i, id(self.ex.phases[self.ex.i]))
        if self.ex.phases[self.ex.i].t == 0 or getattr(self, '_rise_key', None) != key:
            self._rise_key = key
            gxy = g['point'][:2]
            self._rise = sim.env.fixture_pose.distance(p_now[:2]) < 0.03 and p_now[2] < LIFT_Z - 0.03 and (float(np.linalg.norm(p_now[:2] - gxy)) > 0.1)
        if self._rise:
            if p_now[2] >= LIFT_Z - 0.01:
                self._rise = False
            else:
                return (np.array([p_now[0], p_now[1], LIFT_Z]), R_now)
        self._yaw = self._choose_yaw(sim, g)
        pt = g['point']
        Rg = self._R(self._yaw)
        tcp = self._grasp_tcp(g, Rg)
        return (np.array([tcp[0], tcp[1], max(HOVER_Z, tcp[2] + 0.12)]) - Rg[:, 2] * 0.0, Rg)

    def _grasp_tcp(self, g, Rg):
        pt = np.asarray(g['point'], float)
        a = Rg[:, 2]
        tcp = pt - a * self.pad_d
        tip_z = tcp[2] + a[2] * self.tip_d
        if tip_z < g['clear']:
            tcp = tcp + np.array([0.0, 0.0, g['clear'] - tip_z])
        return tcp

    def _descend(self, sim):
        g = self._setup(sim)
        if self._yaw is None:
            self._yaw = self._choose_yaw(sim, g)
        self.kind = g['kind']
        Rg = self._R(self._yaw)
        self._desc_tgt = (self._grasp_tcp(g, Rg), Rg)
        return self._desc_tgt

    def _pre_grip(self, sim) -> float:
        from . import core
        if not core.SIM_GRIP_PRECLOSE or (self.shape == 'washer' and self.part.thickness < 0.004):
            return self.preshape
        ph = self.ex.phases[self.ex.i] if 0 <= self.ex.i < len(self.ex.phases) else None
        name = ph.name if ph is not None else ''
        if not name.endswith(('pick:descend', 'pick:steady')):
            return self.preshape
        if name.endswith('pick:descend') and ph.t == 0:
            self._pre_near = False
        if not getattr(self, '_pre_near', False) and core.preclose_near(sim, getattr(self, '_desc_tgt', None)):
            self._pre_near = True
        if getattr(self, '_pre_near', False):
            return min(self.preshape, core.grip_cmd_for_gap(self._width + 2.0 * core.PRECLOSE_CLEAR))
        return self.preshape

    def _lift(self, sim):
        ph = self.ex.phases[self.ex.i]
        if ph.t == 0:
            p, R = self.ex.kin.fk(q_ref(sim, self.ex.ref))
            self._lift_tgt = (np.array([p[0], p[1], LIFT_Z]), R.copy())
        return self._lift_tgt

    def _squeeze(self, sim) -> float:
        g = self.grasp(sim)
        squeeze = SQUEEZE
        if g['kind'] == 'washer_flat' and self.part.thickness < 0.004:
            squeeze = SQUEEZE_THIN
        elif g['kind'] == 'washer_flat':
            squeeze = SQUEEZE_WASHER
        elif g['width'] < 0.02:
            squeeze = 0.06
        self.hold_cmd = max(0.0, grip_cmd_for_gap(g['width']) - squeeze)
        if g['kind'] == 'washer_flat' and self.part.thickness < 0.004 and (self.part.outer_diameter < CLOSE_RAMP_OD):
            ph = self.ex.phases[self.ex.i]
            if ph.t == 0 or not hasattr(self, '_close_cmd'):
                self._close_cmd = float(grip_cmd_for_gap(getattr(self, '_gap', g['width'] + PRESHAPE_THIN)))
            self._close_cmd = max(self.hold_cmd, self._close_cmd - CLOSE_RAMP_THIN)
            return self._close_cmd
        return self.hold_cmd

    def hold(self, _sim=None) -> float:
        return getattr(self, 'hold_cmd', CLOSED)

    def _closed_on_part(self, sim) -> bool:
        width = self.grasp(sim)['width']
        self.close_meas = float(sim.obs.gripper)
        return sim.obs.gripper > max(0.095, 0.5 * grip_cmd_for_gap(width))

    def _record(self, sim) -> bool:
        pos, R = sim.part_pose(self.name)
        p, Rt = self.ex.kin.fk(q_ref(sim, self.ex.ref))
        ok = lowest_z(sim, self.name) > 0.06 and sim.obs.gripper > 0.09
        if ok:
            width = self.grasp(sim)['width']
            self.held = Held(self.name, self.shape, width, Rt.T @ (pos - p), Rt.T @ R, Rt.T @ main_axis(sim, self.name), getattr(self, 'kind', ''))
            if self.shape == 'washer' and self.part.thickness < 0.004:
                self.hold_cmd = max(0.0, grip_cmd_for_gap(width) - SQUEEZE_AIR)
        return ok

    def phases(self):
        P = self.prefix

        def pre(_sim):
            return self._pre_grip(_sim)
        hover = MoveTo(P + 'pick:hover', self._hover, OPEN, vmax=0.45, tol_pos=0.008, tol_rot=0.05, max_steps=200)
        descend = MoveTo(P + 'pick:descend', self._descend, OPEN, vmax=0.08, tol_pos=0.0008, tol_rot=0.02, settle=0.003, max_steps=90)
        steady = Wait(P + 'pick:steady', 1)
        hover.grip_fn = descend.grip_fn = steady.grip_fn = pre
        lift = MoveTo(P + 'pick:lift', self._lift, CLOSED, vmax=retime(0.15, 'lift') if self.shape == 'bolt' else 0.15, tol_pos=0.01, tol_rot=0.08, max_steps=150, grip_fn=self.hold)
        lift.fuse = self.shape != 'washer'
        return [hover, descend, steady, Grip(P + 'pick:close', CLOSED, min_steps=8, max_steps=40, value_fn=self._squeeze), Check(P + 'pick:grasped', self._closed_on_part, on_fail=P + 'pick:hover', grip_fn=self.hold), lift, Check(P + 'pick:held', self._record, on_fail=P + 'pick:hover', grip=OPEN)]
