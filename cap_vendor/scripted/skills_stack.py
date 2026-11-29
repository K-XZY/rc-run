from __future__ import annotations
import math
import numpy as np
from .core import CLOSED, OPEN, Check, Grip, MoveTo, Wait, down_R, measured_q, q_ref, wrap
from .skills_tray import no_pause
from .pick import part_of
from .reorient import Canon, Reorient, StraightPlace
HOVER_ABOVE_TIP = 0.03
ENGAGE = 0.02
THIN = 0.004
LEVEL_HOVER = 0.02
LEVEL_ENGAGE = 0.012
LEVEL_CAP = math.radians(12.0)
LEVEL_CAP_SHORT = math.radians(20.0)
LEVEL_CARRY_Z = 0.28
SIM_DEEP_ENGAGE = False
DEEP_ENGAGE = 0.045
DEEP_TIP_CLEAR = 0.02

def _rmin(a, b) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = float(np.linalg.norm(v))
    if s < 1e-09:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s))

def _rot(axis, angle) -> np.ndarray:
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K

class LevelPlace:

    def __init__(self, ex, sim, goal, reo: Reorient, prefix: str):
        self.ex, self.reo, self.name, self.bolt = (ex, reo, goal.part, goal.on)
        self.part = part_of(sim, goal.part)
        self.P_reo, self.P = (reo.P, 'place:' + prefix)
        self.heading = sim.env.fixture_pose.yaw + math.pi / 2
        self._yaw = None
        self._mem: dict = {}
        self.carry_z = LEVEL_CARRY_Z
        self.cap = self.cap_final = LEVEL_CAP
        self.hover_h, self.above_h, self.fast = (LEVEL_HOVER, 0.03, False)

    def _axis(self, sim):
        tip, down = _bolt_axis(sim, self.bolt)
        bolt = part_of(sim, self.bolt)
        seated = float(getattr(bolt, 'head_height', 0.0)) + float(getattr(bolt, 'length', 0.0))
        if seated > 0.0 and float(tip[2]) > seated + 0.005:
            tip = np.array([tip[0], tip[1], seated])
        return (tip, down)

    def _hand(self, sim, point, yaw=None):
        pm, Rm = self.ex.kin.fk(measured_q(sim))
        pw, Rw = sim.part_pose(self.name)
        if np.linalg.norm(pw - pm) > 0.25:
            p, R = self.ex.kin.fk(q_ref(sim, self.ex.ref))
            return (p, R)
        if self._yaw is None and yaw is None:
            from . import camcheck
            cur = math.atan2(Rm[1, 1], Rm[0, 1])
            hs = sorted((self.heading, self.heading + math.pi), key=lambda h: abs(wrap(h - cur)))
            tip, _down = self._axis(sim)
            tcp = tip + np.array([0.0, 0.0, self.hover_h + 0.13])
            cams = [camcheck.cam_clearance_at(sim, tcp, down_R(h)) for h in hs]
            self._yaw = hs[1] if cams[0] < 0.08 and cams[1] > cams[0] + 0.02 else hs[0]
        R_t = down_R(self._yaw if yaw is None else yaw)
        n_t = R_t @ Rm.T @ Rw[:, 2]
        want = np.array([0.0, 0.0, 1.0 if n_t[2] >= 0 else -1.0])
        axis = np.cross(n_t, want)
        ang = math.atan2(float(np.linalg.norm(axis)), float(n_t @ want))
        if ang > 1e-06:
            R_t = _rot(axis / np.linalg.norm(axis), min(ang, self.cap)) @ R_t
        off = R_t @ Rm.T @ (pw - pm)
        centre = np.asarray(point, float) + np.array([0.0, 0.0, 0.5 * self.part.thickness])
        return (centre - off, R_t)

    def _carry(self, sim):
        self.cap = self.cap_final
        tip, down = self._axis(sim)
        tgt, R = self._hand(sim, tip - (self.hover_h + (self.above_h if self.fast else 0.0)) * down)
        tgt = tgt.copy()
        tgt[2] = max(tgt[2], self.carry_z)
        return (tgt, R)

    def _above(self, sim):
        self.cap = self.cap_final
        tip, down = self._axis(sim)
        return self._hand(sim, tip - (self.hover_h + self.above_h) * down)

    def _hover(self, sim):
        self.cap = self.cap_final
        tip, down = self._axis(sim)
        return self._hand(sim, tip - self.hover_h * down)

    def _drop(self, sim):
        self.cap = self.cap_final
        tip, down = self._axis(sim)
        return self._hand(sim, tip + self._engage(sim) * down)

    def _engage(self, sim) -> float:
        if 'engage' not in self._mem:
            bolt = part_of(sim, self.bolt)
            overlap = 0.5 * float(getattr(bolt, 'across_flats', 0.0)) - 0.5 * float(getattr(self.part, 'hole', 0.0))
            depth = LEVEL_ENGAGE
            if 0.0 < overlap < 0.003:
                pts = sim.env.bolt_points(self.bolt)
                shank = float(np.linalg.norm(np.asarray(pts['tip']) - np.asarray(pts['under_head'])))
                depth = max(LEVEL_ENGAGE, shank - 0.006)
            self._mem['engage'] = depth
        return self._mem['engage']

    def _retreat(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = self.ex.kin.fk(q_ref(sim, self.ex.ref))
            self._mem['ret'] = (p + np.array([0.0, 0.0, 0.1]), R.copy())
        return self._mem['ret']

    def phases(self):
        P, PR, hold = (self.P, self.P_reo, self.reo.hold)
        f = self.fast
        carry = MoveTo(PR + 'carry', self._carry, CLOSED, vmax=0.25, wmax=1.0, tol_pos=0.02, tol_rot=0.08, max_steps=300, grip_fn=hold)
        above = MoveTo(PR + 'above:carry', self._above, CLOSED, vmax=0.15, wmax=1.0, tol_pos=0.004, tol_rot=0.04, max_steps=100, grip_fn=hold)
        carry.fuse = above.fuse = False
        return [carry, above, MoveTo(PR + 'hover', self._hover, CLOSED, vmax=0.06, wmax=1.0, gain=1.0, loosen_after=10000, tol_pos=0.001 if f else 0.0008, tol_rot=0.03 if f else 0.02, settle=0.008 if f else 0.005, max_steps=40 if f else 100, grip_fn=hold), Check(PR + 'held', self.reo.still_held, on_fail=(self.reo.repick or self.reo.pick).prefix + 'pick:hover', grip_fn=hold), MoveTo(P + 'drop', self._drop, CLOSED, vmax=0.06, wmax=1.0, gain=1.0, tol_pos=0.0015, tol_rot=0.03, settle=0.008, loosen_after=10000, max_steps=50 if f else 80, grip_fn=hold), Wait(P + 'steady', 2, CLOSED, grip_fn=hold), Grip(P + 'release', OPEN, min_steps=6, max_steps=30), Wait(P + 'settle', 3, OPEN), MoveTo(P + 'retreat', self._retreat, OPEN, vmax=0.15, tol_pos=0.008, tol_rot=0.1, max_steps=100)]

def _bolt_axis(sim, bolt):
    pts = sim.env.bolt_points(bolt)
    down = pts['under_head'] - pts['tip']
    return (pts['tip'], down / np.linalg.norm(down))
STAGE_CLEAR = 0.06
TIGHT_FIT = 0.002

class _ShortLiftPick:

    @staticmethod
    def make(ex, sim, name, prefix, z_fn):
        from .pick import PickSkill

        class _P(PickSkill):

            def _lift(self, sim_):
                ph = self.ex.phases[self.ex.i]
                if ph.t == 0:
                    p, R = self.ex.kin.fk(q_ref(sim_, self.ex.ref))
                    self._lift_tgt = (np.array([p[0], p[1], max(p[2] + 0.04, z_fn(sim_))]), R.copy())
                return self._lift_tgt

            def _record(self, sim_):
                return super()._record(sim_)
        return _P(ex, sim, name, prefix)

class StageRegrasp:

    def __init__(self, ex, sim, goal, reo: Reorient, lp: LevelPlace, stage: bool=True):
        self.stage = stage
        self.ex, self.reo, self.lp, self.name, self.bolt = (ex, reo, lp, goal.part, goal.on)
        self.part = part_of(sim, goal.part)
        self.P = reo.P
        self._mem: dict = {}
        tip, _down = _bolt_axis(sim, self.bolt)
        self.tip_z = float(tip[2])
        lp.fast, lp.hover_h, lp.above_h = (True, 0.012, 0.015)
        lift = lambda s: self.tip_z + lp.hover_h + lp.above_h + 0.135
        self.repick = _ShortLiftPick.make(ex, sim, goal.part, reo.P + 're', lift)
        reo.repick = self.repick
        lp.carry_z = lift(sim)
        lp.cap_final = LEVEL_CAP_SHORT

    def spot(self, sim) -> np.ndarray:
        from . import camcheck
        if 'spot' in self._mem:
            return self._mem['spot']
        env = sim.env
        fx = env.fixture_pose
        b = sim.part_pose(self.bolt)[0][:2]
        r_w = 0.5 * self.part.outer_diameter
        others = [n for n in env._parts if n != self.name and (n in {tp.name for tp in env.task.parts} or n in env.active_clutter)]
        _p, Rm = self.ex.kin.fk(measured_q(sim))
        cur = math.atan2(Rm[1, 1], Rm[0, 1])
        best, best_s, best_h = (None, math.inf, self.lp.heading)
        tilts = [np.eye(3)] + [_rot(ax, sg * LEVEL_CAP) for ax in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])) for sg in (-1.0, 1.0)]

        def cam_at(tcp, h_):
            return min((camcheck.cam_clearance_at(sim, tcp, T @ down_R(h_)) for T in tilts))
        for rad in (0.08, 0.1, 0.12, 0.14):
            for k in range(16):
                a = 2 * math.pi * k / 16
                xy = b + rad * np.array([math.cos(a), math.sin(a)])
                if not (0.3 <= xy[0] <= 0.85 and -0.5 <= xy[1] <= 0.33 and (math.hypot(*xy) <= 0.88)):
                    continue
                near = min((float(np.linalg.norm(xy + sg * (r_w + 0.03) * np.array([math.cos(h_), math.sin(h_)]) - b)) for h_ in (self.lp.heading,) for sg in (-1.0, 1.0)))
                if near < STAGE_CLEAR:
                    continue
                if fx.distance(xy) < r_w + 0.08:
                    continue
                clear = min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - xy)) - part_of(sim, n).footprint for n in others), default=1.0)
                if clear < r_w + 0.05:
                    continue
                tcp = np.array([xy[0], xy[1], 0.004 + 0.13])
                hs = sorted((self.lp.heading, self.lp.heading + math.pi), key=lambda h_: abs(wrap(h_ - cur)))
                cams = [(cam_at(tcp, h_), h_) for h_ in hs]
                cam, h = cams[0] if cams[0][0] >= 0.09 else max(cams)
                sc = rad + 0.3 * math.hypot(*xy) + (100.0 * (0.09 - cam) if cam < 0.09 else 0.0)
                if sc < best_s:
                    best, best_s, best_h = (xy, sc, h)
        if best is None:
            best = sim.part_pose(self.name)[0][:2].copy()
        self._mem['spot'], self._mem['yaw'] = (best, best_h)
        return best

    def _carry(self, sim):
        self.lp.cap = LEVEL_CAP
        xy = self.spot(sim)
        tgt, R = self.lp._hand(sim, np.array([xy[0], xy[1], 0.004]), yaw=self._mem['yaw'])
        tgt = tgt.copy()
        tgt[2] = max(tgt[2], LEVEL_CARRY_Z)
        return (tgt, R)

    def _lower(self, sim):
        self.lp.cap = LEVEL_CAP
        xy = self.spot(sim)
        return self.lp._hand(sim, np.array([xy[0], xy[1], 0.003]), yaw=self._mem['yaw'])

    def _rise(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = self.ex.kin.fk(q_ref(sim, self.ex.ref))
            self._mem['rise'] = (p + np.array([0.0, 0.0, 0.04]), R.copy())
        return self._mem['rise']

    def phases(self):
        P, hold = (self.P, self.reo.pick.hold)
        out = [MoveTo(P + 'stage:carry', self._carry, CLOSED, vmax=0.25, wmax=1.0, tol_pos=0.01, tol_rot=0.06, max_steps=250, grip_fn=hold), MoveTo(P + 'stage:setdown', self._lower, CLOSED, vmax=0.06, wmax=1.0, tol_pos=0.003, tol_rot=0.05, max_steps=100, grip_fn=hold), Grip(P + 'stage:release', OPEN, min_steps=6, max_steps=30), Wait(P + 'stage:settle', 4, OPEN), MoveTo(P + 'stage:rise', self._rise, OPEN, vmax=0.15, tol_pos=0.006, tol_rot=0.1, max_steps=40)] if self.stage else []
        return out + self.repick.phases()

def washer_on_bolt_phases(ex, sim, goal, prefix: str='g0:'):
    bolt = goal.on
    heading = sim.env.fixture_pose.yaw + math.pi / 2

    def hover(s):
        tip, down = _bolt_axis(s, bolt)
        return (tip - HOVER_ABOVE_TIP * down, heading)

    def axis(s):
        tip, down = _bolt_axis(s, bolt)
        return (tip - HOVER_ABOVE_TIP * down, down)
    reo = Reorient(ex, sim, goal.part, Canon('washer_flat'), hover, prefix, tight=True)
    if part_of(sim, goal.part).thickness < THIN:
        lp = LevelPlace(ex, sim, goal, reo, prefix)
        out = reo.pick.phases()
        if reo.in_hand:
            ex.start_phase = reo.P + 'hover'
        else:
            bolt_part = part_of(sim, goal.on)
            if part_of(sim, goal.part).hole - bolt_part.diameter < TIGHT_FIT:
                d = float(np.linalg.norm(sim.part_pose(goal.part)[0][:2] - sim.part_pose(goal.on)[0][:2]))
                near = d < 0.13 and float(sim.part_pose(goal.part)[0][2]) < 0.02
                sr = StageRegrasp(ex, sim, goal, reo, lp, stage=not near)
                out = (out if not near else []) + sr.phases()
        return (no_pause(out + lp.phases()), reo)
    washer = part_of(sim, goal.part)

    def depth(s):
        if not SIM_DEEP_ENGAGE:
            return HOVER_ABOVE_TIP + ENGAGE
        from .core import finger_depths
        from .reorient import _tcp_meas, ref_point
        p, R = _tcp_meas(ex, s)
        d_ref = float((R.T @ (ref_point(s, goal.part) - p))[2])
        pad, tip = finger_depths(washer.outer_diameter)
        room = d_ref - (2.0 * pad - tip) - DEEP_TIP_CLEAR
        return HOVER_ABOVE_TIP + max(ENGAGE, min(DEEP_ENGAGE, room))
    place = StraightPlace(ex, sim, goal.part, reo, axis, depth, prefix, retreat=0.1)
    return (no_pause(reo.phases() + place.phases()), reo)

def washer_on_bolt_canonical(sim, goal) -> dict:
    bolt = goal.on
    heading = sim.env.fixture_pose.yaw + math.pi / 2

    def hover(s):
        tip, down = _bolt_axis(s, bolt)
        return (tip - HOVER_ABOVE_TIP * down, heading)

    def axis(s):
        tip, down = _bolt_axis(s, bolt)
        return (tip - HOVER_ABOVE_TIP * down, down)
    return dict(kind='washer_flat', hover=hover, axis=axis, depth=HOVER_ABOVE_TIP + ENGAGE, max_frac=0.5 * HOVER_ABOVE_TIP / (HOVER_ABOVE_TIP + ENGAGE))
