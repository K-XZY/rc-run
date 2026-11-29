from __future__ import annotations
import math
import os
import numpy as np
from . import core as _core
from .core import CLOSED, MAX_DQ, OPEN, Check, Grip, MoveTo, Park, Phase, PhaseExpert, Wait, down_R, q_ref, retime, rot_err, wrap
VERSION = 'skills_fixture-0.3'
OPEN_MAX = 0.8
FAST = 0.3
WMAX = 1.0
SIM_FAST_TURN = False
SIM_LIFT_RISE = 0.08
SIM_TURN_V, SIM_TURN_W = (0.2, 1.7)
SIM_SQUARE_W = 1.5
SIM_PUSH_TURN_V = 0.25
SIM_PUSH_DOWN_V, SIM_PUSH_UP_V = (0.12, 0.25)
HOVER = 0.02
SIM_WASHER_SOFT = False
WASHER_SOFT_SIDE = 0.0015
WASHER_SOFT_WAIT = 4
WASHER_SOFT_MAX_TILT = math.radians(8.0)
WASHER_SOFT_MAX_DROP = 0.015
R, P = ('reorient:', 'place:')
_INNER = np.array([0.0, 0.0053, 0.0132, 0.021, 0.0362, 0.0636])
_PADZ = np.array([0.1056, 0.1054, 0.1046, 0.1031, 0.0984, 0.0819])
_CMD = np.array([0.0, 0.2, 0.3, 0.4, 0.6, 1.0])
PAD_HALF_LEN = 0.0325
PAD_HALF_W = 0.0135
TABLE_Z = 0.0
TIP_CLEAR = 0.004
TOP_CLEAR = 0.005

def pad_depth(width: float) -> float:
    return float(np.interp(0.5 * width, _INNER, _PADZ))

def open_cmd(width: float, margin: float=0.014) -> float:
    return float(np.clip(np.interp(0.5 * width + margin, _INNER, _CMD), 0.3, OPEN_MAX))

def _rz(a: float) -> np.ndarray:
    c, s = (math.cos(a), math.sin(a))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

def _rmin(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-09:
        if c > 0:
            return np.eye(3)
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-06:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return 2 * np.outer(perp, perp) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)

def _site(sim):
    from rc_engine import embodiment as emb
    sid = sim.model.site(emb.GRIPPERFRAME).id
    return (sim.data.site_xpos[sid].copy(), sim.data.site_xmat[sid].reshape(3, 3).copy())

def _pad_low_z(sim) -> float:
    m, d = (sim.model, sim.data)
    low = np.inf
    for name in ('gripper/right_pad1', 'gripper/left_pad1'):
        g = m.geom(name).id
        R = d.geom_xmat[g].reshape(3, 3)
        ext = np.abs(R[2, :]) @ m.geom_size[g]
        low = min(low, float(d.geom_xpos[g][2] - ext))
    return low

def _contact_robot(sim, name: str) -> bool:
    return name in sim.env._contact_parts()

def _part(sim, name):
    return sim.env._parts[name].part

def _dist_to_part(sim, name: str, pt) -> float:
    pt = np.asarray(pt, float)
    if _part(sim, name).shape == 'bolt':
        pts = sim.env.bolt_points(name)
        a, ab = (pts['tip'], pts['head'] - pts['tip'])
        t = float(np.clip((pt - a) @ ab / max(float(ab @ ab), 1e-09), 0.0, 1.0))
        return float(np.linalg.norm(a + t * ab - pt))
    return float(np.linalg.norm(sim.part_pose(name)[0] - pt))

def _finger_yaw_now(ex, sim) -> float:
    _p, R = ex.kin.fk(q_ref(sim, ex.ref))
    return math.atan2(R[1, 1], R[0, 1])

def _pick_nearest(cands, ref: float) -> float:
    return min(cands, key=lambda c: abs(wrap(c - ref)))

def finger_clearance(sim, name: str, centre, yaw: float, half_span: float) -> float:
    env = sim.env
    pose = env.seats[next(iter(env.seats))].pose
    d = np.array([math.cos(yaw), math.sin(yaw)])
    c = np.asarray(centre, float)[:2]
    pads = [c + sgn * half_span * d for sgn in (-1.0, 1.0)]
    best = min((pose.distance(q) for q in pads))
    for n in env._parts:
        if n == name:
            continue
        q, _ = sim.part_pose(n)
        if q[2] > 0.3:
            continue
        r = _part(sim, n).footprint
        best = min(best, min((float(np.linalg.norm(q[:2] - pp)) - r for pp in pads)))
    return best

def clear_grasp_yaw(sim, name: str, centre, cands, ref: float, half_span: float, need: float=0.02) -> float:
    scored = [(finger_clearance(sim, name, centre, y, half_span), y) for y in cands]
    ok = [y for m, y in scored if m >= need]
    return _pick_nearest(ok, ref) if ok else max(scored)[1]
UNWIND_STEP = 0.045
STALL_TICKS = 3

def _stall_exit(ph, ex, dq):
    if getattr(ph, 'no_stall', False):
        return (dq, ph.grip, False)
    if float(np.max(np.abs(dq))) < 0.002:
        ph._still = getattr(ph, '_still', 0) + 1
        if ph._still >= STALL_TICKS:
            ex.timeouts.append('stalled:' + ph.name)
            ph._still = 0
            return (np.zeros(6), ph.grip, True)
    else:
        ph._still = 0
    return (dq, ph.grip, False)
MIN_STEP, MIN_ANG = (0.0015, 0.012)
PROGRESS_TICKS = 25

def _wrist_unwind(ph, ex, q, dr: float):
    lo, hi = (ex.kin.q_lo[5], ex.kin.q_hi[5])
    if getattr(ph, '_unwind', 0) <= 0 and dr > 0.15 and (q[5] > hi - 0.05 or q[5] < lo + 0.05):
        ph._unwind = int(math.pi / UNWIND_STEP)
    if getattr(ph, '_unwind', 0) > 0:
        ph._unwind -= 1
        dq = np.zeros(6)
        dq[5] = -math.copysign(UNWIND_STEP, q[5])
        return ex.kin.limit(q, dq)
    return None

class GripRamp(Phase):

    def __init__(self, name, value: float, steps: int=8, **kw):
        super().__init__(name, **kw)
        self.value, self.steps, self._g0 = (float(value), int(steps), None)

    def reset(self):
        super().reset()
        self._g0 = None

    def step(self, ex, sim):
        from . import core
        from .core import gripper_meas, hold_dq
        gm = float(gripper_meas(sim))
        if self._g0 is None:
            self._g0 = gm
        f = min(1.0, (self.t + 1) / self.steps)
        g = self._g0 + f * (self.value - self._g0)
        done = self.t >= self.steps
        if core.release_early(self, ex, sim) and core.pads_clear(self, gm) and (not done):
            done = True
        return (hold_dq(self, ex, sim), g, done)

class _SoftRelease(GripRamp):

    def __init__(self, name, value_fn, steps: int=5, **kw):
        super().__init__(name, 0.0, steps=steps, **kw)
        self.value_fn = value_fn

    def step(self, ex, sim):
        if self.t == 0:
            self.value = float(self.value_fn(sim))
        return super().step(ex, sim)

class Move(MoveTo):
    CORR = 0.003
    NEAR_STEPS = 8
    _carrot = None
    _near = 0

    def reset(self):
        super().reset()
        self._carrot, self._near, self._unwind, self._still = (None, 0, 0, 0)
        self._best, self._best_t = (np.inf, 0)

    def step(self, ex, sim):
        if self.t >= self.max_steps - 1:
            ex.timeouts.append(self.name)
            return (np.zeros(6), self.grip, True)
        from rc_engine.tasks.tabletop import CONTROL_DT
        from .core import measured_q
        q = q_ref(sim, ex.ref)
        pos, R = self.target_fn(sim)
        if getattr(self, 'grip_fn', None) is not None:
            self.grip = float(self.grip_fn(sim))
        p, Rq = ex.kin.fk(q)
        c = p.copy() if getattr(self, '_carrot', None) is None else self._carrot
        if self.t == 0 and _core.SIM_FUSE and ((h := _core.fuse_take(sim, self, pos)) is not None):
            c = h
        d = np.asarray(pos, float) - c
        n, run = (float(np.linalg.norm(d)), self.vmax * CONTROL_DT)
        arrived = n <= run
        c = np.asarray(pos, float).copy() if arrived else c + d * (run / n)
        self._carrot = c
        dp = float(np.linalg.norm(np.asarray(pos, float) - p))
        e_r = rot_err(R, Rq) if R is not None else np.zeros(3)
        dr = float(np.linalg.norm(e_r))
        if arrived:
            lag = float(np.max(np.abs(measured_q(sim) - q)))
            self._near = self._near + 1 if dp < 3 * self.tol_pos and dr < 3 * self.tol_rot else 0
            noisy_ok = self.tol_pos >= 0.0015 and self._near >= self.NEAR_STEPS
            if _core.SIM_FUSE and _core.fuse_out(self, ex, sim, pos, dp, dr < self.tol_rot):
                return (np.zeros(6), self.grip, True)
            if dp < self.tol_pos and dr < self.tol_rot or noisy_ok:
                return (np.zeros(6), self.grip, True)
        if (unwind := _wrist_unwind(self, ex, q, dr)) is not None:
            return (unwind, self.grip, False)
        e = dp + 0.05 * dr
        if e < getattr(self, '_best', np.inf) - 0.001:
            self._best, self._best_t = (e, self.t)
        elif self.t - getattr(self, '_best_t', 0) > PROGRESS_TICKS:
            ex.timeouts.append('stalled:' + self.name)
            return (np.zeros(6), self.grip, True)
        dc = float(np.linalg.norm(c - p))
        max_lin = min(run + self.CORR, max(self.gain * dc, min(dc, MIN_STEP)) + 0.0001)
        wcap = self.wmax if getattr(self, 'fast_turn', False) else min(self.wmax, WMAX)
        max_ang = min(wcap * CONTROL_DT, max(self.gain * dr, min(dr, MIN_ANG)) + 0.0001)
        dq = ex.kin.ik_step(q, c, R, max_lin=max_lin, max_ang=max_ang)
        return _stall_exit(self, ex, ex.kin.limit(q, dq))

class Recover(Phase):
    fuse_skip = True
    "After a drop: if the goal's pose test fails, plan the skill again from the live state (a bolt stuck\n    tilted in its hole is gripped from the side and lifted out to the pre-place pose; a nut on the pocket\n    rim or an off-centre washer is picked again), at most `MAX_RECOVER` times. Otherwise a no-op.\n    With `ok_fn`, the test is ok_fn(sim) instead (a mid-skill check whose failure means the part is no\n    longer where the plan assumed, e.g. a bolt that fell over while being approached)."

    def __init__(self, name, ok_fn=None, grip: float | None=None, **kw):
        super().__init__(name, **kw)
        self.ok_fn, self.grip = (ok_fn, grip)

    def step(self, ex, sim):
        g = ex.g_free_cmd() if self.grip is None else self.grip
        ok = ex.goal_met(sim) if self.ok_fn is None else bool(self.ok_fn(sim))
        if ok or ex.recoveries >= ex.MAX_RECOVER:
            if not ok:
                ex.failed = ex.failed or self.name
            return (np.zeros(6), g, True)
        ex.recoveries += 1
        keep = {k: ex._mem[k] for k in ('tilt', 'tilt_margin') if k in ex._mem}
        ex._mem.clear()
        ex._mem.update(keep)
        ex._mem.pop('rise', None)
        new = ex.phases_s3(sim)
        if ex.park:
            new += [Move(P + 'rise', ex._rise_before_park, OPEN_MAX, vmax=0.15, tol_pos=0.01, tol_rot=0.2, max_steps=80), Park('park')]
        ex.phases = [self] + new
        ex.i = 0
        return (np.zeros(6), g, True)

class MoveDirect(Move):
    FUSE = False

    def step(self, ex, sim):
        if self.t >= self.max_steps - 1:
            ex.timeouts.append(self.name)
            return (np.zeros(6), self.grip, True)
        from rc_engine.tasks.tabletop import CONTROL_DT
        from .core import measured_q
        q = q_ref(sim, ex.ref)
        pos, R = self.target_fn(sim)
        if getattr(self, 'grip_fn', None) is not None:
            self.grip = float(self.grip_fn(sim))
        p, Rq = ex.kin.fk(q)
        e_p, e_r = (pos - p, rot_err(R, Rq) if R is not None else np.zeros(3))
        dp, dr = (float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r)))
        if dp < self.tol_pos and dr < self.tol_rot:
            return (np.zeros(6), self.grip, True)
        if (unwind := _wrist_unwind(self, ex, q, dr)) is not None:
            return (unwind, self.grip, False)
        max_lin = min(self.vmax * CONTROL_DT, max(0.5 * dp, min(dp, MIN_STEP)) + 0.0001)
        max_ang = min(self.wmax * CONTROL_DT, max(0.5 * dr, min(dr, MIN_ANG)) + 0.0001)
        dq = ex.kin.ik_step(q, pos, R, max_lin=max_lin, max_ang=max_ang)
        return _stall_exit(self, ex, ex.kin.limit(q, dq))

class _Skill(PhaseExpert):
    version = VERSION
    park = True
    MAX_RECOVER = 3
    handles_slips = False
    SLIP_DIST = 0.03
    HELD = tuple((R + n for n in ('lift', 'lifted', 'turn', 'turn_carry', 'transit', 'held_turn', 'carry', 'preplace', 'held_preplace', 'held', 'lift_out'))) + (P + 'drop',)
    max_retries = 4

    def __init__(self, sim, goal=None, *, park: bool=True, handles_slips: bool | None=None):
        self.goal = goal if goal is not None else sim.goals[0]
        self.park = park
        if handles_slips is not None:
            self.handles_slips = handles_slips
        self.name = self.goal.part
        self.seat = sim.env.seats[self.goal.seat]
        self.p = _part(sim, self.name)
        self._mem: dict = {}
        self.recoveries = 0
        self.s3_off = bool(_core.S3_OFF)
        super().__init__(sim)

    def request_jump(self, label: str) -> None:
        if label in [ph.name for ph in self.phases]:
            return super().request_jump(label)
        self._replan = True

    def _lost(self, sim) -> str | None:
        if self.done or self.i >= len(self.phases) or self.phases[self.i].name not in self.HELD:
            self._off0 = None
            return None
        ps, Rs = _site(sim)
        off = Rs.T @ (sim.part_pose(self.name)[0] - ps)
        if getattr(self, '_off0', None) is None:
            self._off0 = off
            return None
        if float(np.linalg.norm(off - self._off0)) > self.SLIP_DIST:
            return 'slip'
        if self.p.shape != 'washer' and sim.obs is not None and (float(sim.obs.gripper) < 0.085):
            return 'empty'
        return None

    def _start_recovery(self, sim, reason: str) -> None:
        self._off0 = None
        p0, R0 = _site(sim)
        up = (np.array([p0[0], p0[1], max(p0[2] + 0.08, 0.28)]), R0)
        self.phases = [Move('recover:' + reason, lambda _s: up, OPEN_MAX, vmax=0.15, tol_pos=0.01, tol_rot=0.2, max_steps=80), Wait('recover:settle', steps=12, grip=OPEN_MAX), Recover('recover:replan', grip=OPEN_MAX)]
        self.i = 0
        self.phase = self.phases[0].name
        self.phases[0].reset()

    def act(self, sim):
        if self.handles_slips and self.recoveries < self.MAX_RECOVER and ((why := self._lost(sim)) is not None):
            self._start_recovery(sim, why)
        if getattr(self, '_replan', False):
            self._replan = False
            if self.recoveries < self.MAX_RECOVER:
                self.recoveries += 1
                keep = {k: self._mem[k] for k in ('tilt', 'tilt_margin', 'topple_try') if k in self._mem}
                self._mem.clear()
                self._mem.update(keep)
                new = self.phases_s3(sim)
                if self.park:
                    new += [Move(P + 'rise', self._rise_before_park, OPEN_MAX, vmax=0.15, tol_pos=0.01, tol_rot=0.2, max_steps=80), Park('park')]
                self.phases, self.i = (new, 0)
                self.phase = new[0].name
                new[0].reset()
        return super().act(sim)

    def phases_s3(self, sim):
        prev, _core.S3_OFF = (_core.S3_OFF, self.s3_off)
        try:
            return self.phases_for(sim)
        finally:
            _core.S3_OFF = prev

    def rt(self, v: float, kind: str) -> float:
        if self.s3_off or self.p.shape == 'washer' or getattr(self.goal, 'on', None) or (self.p.shape == 'nut' and float(self.p.across_flats) < 0.03):
            return v
        return retime(v, kind)

    def g_free_cmd(self) -> float:
        return float(getattr(self, 'g_pre', getattr(self, 'g_free', OPEN_MAX)))

    def held_now(self, sim) -> bool:
        if self.name not in sim.env._contact_parts():
            return False
        m, d = (sim.model, sim.data)
        mid = 0.5 * (d.geom_xpos[m.geom('gripper/right_pad1').id] + d.geom_xpos[m.geom('gripper/left_pad1').id])
        return _dist_to_part(sim, self.name, mid) < 0.06

    def plan(self, sim):
        if self.goal_met(sim) and (not self.held_now(sim)):
            ph = [Wait(P + 'seated', steps=1, grip=OPEN_MAX)]
        else:
            ph = self.phases_for(sim)
        if self.park:
            ph += [Move(P + 'rise', self._rise_before_park, OPEN_MAX, vmax=0.15, tol_pos=0.01, tol_rot=0.2, max_steps=80), Park('park')]
        return ph

    def _rise_before_park(self, sim):
        if 'rise' not in self._mem:
            p, R = _site(sim)
            self._mem['rise'] = (np.array([p[0], p[1], max(p[2], 0.3)]), R)
        return self._mem['rise']

    def _square_spot(self, sim, Rt, rise: float=0.08, z_min: float=0.34) -> np.ndarray:
        p, _R = _site(sim)
        home = np.array([0.5, -0.1])
        d = float(np.linalg.norm(home - p[:2]))
        best, best_m = (None, -np.inf)
        for f in np.linspace(0.0, 1.0, 6):
            xy = p[:2] + f * (home - p[:2]) * min(1.0, 0.2 / max(1e-06, d))
            t = np.array([xy[0], xy[1], max(p[2] + rise, z_min)])
            q, ok = self.kin.solve_ik(q_ref(sim, self.ref), t, Rt, iters=150)
            m = self.kin.box_margin(q) if ok else -1.0
            m = m if abs(math.sin(q[4])) >= 0.3 else min(m, 0.0)
            if m > best_m + 0.0001:
                best, best_m = (t, m)
            if m >= 0.035:
                break
        return best

    def _square(self, sim, first_fn, grip):
        _p, Rs = _site(sim)
        out = []
        if Rs[2, 2] > -0.8:

            def target(s):
                if 'square' not in self._mem:
                    self._mem['square'] = self._square_spot(s, first_fn(s)[1])
                return (self._mem['square'], first_fn(s)[1])
            sq = Move(R + 'square', target, grip, vmax=0.15, tol_pos=0.02, tol_rot=0.15, max_steps=150)
            if SIM_FAST_TURN:
                sq.wmax, sq.fast_turn = (SIM_SQUARE_W, True)
            out.append(sq)

        def over(s):
            if 'over' not in self._mem:
                p, Rn = _site(s)
                t, Rt = first_fn(s)
                hi = self.seat.top_z + 0.24
                near = any((self.seat.pose.distance(p[:2] + f * (t[:2] - p[:2])) < 0.06 for f in np.linspace(0, 1, 11)))
                far = float(np.linalg.norm(t[:2] - p[:2])) > 0.04
                self._mem['over'] = (np.array([t[0], t[1], max(p[2], hi)]), Rt) if t[2] < hi and near and far else (p.copy(), Rn)
            return self._mem['over']
        out.append(Move(R + 'over', over, grip, vmax=self.rt(FAST, 'transit'), tol_pos=0.01, tol_rot=0.08, max_steps=200))
        return out

    def phases_for(self, sim):
        raise NotImplementedError

    def goal_met(self, sim) -> bool:
        for g in sim.evaluate().goals:
            if g.goal.part == self.goal.part and g.goal.seat == self.goal.seat:
                return bool(g.pose_ok)
        return False
REAL_EDGE_CLEAR = False
REAL_EDGE_NEAR = 0.06
REAL_RISE_LOW = 0.03
REAL_RISE_NEAR = 0.08
REAL_RISE_TO = 0.06
SI_NUTTOPPLE = os.environ.get('RC_SI_NUTTOPPLE', '1') == '1'
NUTTOPPLE_SIM = True
NT_DOWN_V = 0.2
NT_PUSH_V = 0.09
NT_DIRECT = True
NT_GROW = 0.025
NT_CLEAR = 0.015
NT_LOW = 0.1

class SeatNut(_Skill):

    def phases_for(self, sim):
        out = self._nut_phases(sim)
        if REAL_EDGE_CLEAR and (not self.held_now(sim)):
            p, _Rs = _site(sim)
            if _pad_low_z(sim) < self.seat.top_z + REAL_RISE_LOW and self.seat.pose.distance(p[:2]) < REAL_RISE_NEAR:
                self._mem.pop('fx_rise', None)
                out = [Move(R + 'fx_rise', self._fx_rise, getattr(self, 'g_pre', OPEN_MAX), vmax=0.08, tol_pos=0.005, tol_rot=0.2, max_steps=80)] + out
        return out

    def _fx_rise(self, sim):
        if 'fx_rise' not in self._mem:
            p, Rs = _site(sim)
            dz = self.seat.top_z + REAL_RISE_TO - _pad_low_z(sim)
            self._mem['fx_rise'] = (np.array([p[0], p[1], p[2] + max(0.0, dz)]), Rs)
        return self._mem['fx_rise']

    def _nut_phases(self, sim):
        af, t = (self.p.across_flats, self.p.thickness)
        self.g_pre = open_cmd(af)
        fast, slow = (self.rt(FAST, 'transit'), 0.08)
        held = self.held_now(sim)
        topple = []
        if not self._flat(sim) and (not held) and self._edge_mode(sim):
            return self._square(sim, self._edge_hover, open_cmd(self._edge_width(sim))) + self._edge_phases(sim)
        lean = False
        if not self._flat(sim) and (not held) and SI_NUTTOPPLE and NUTTOPPLE_SIM:
            lean = True
            topple = [Move(R + 'topple_above', self._topple_above_lean, CLOSED, vmax=fast, tol_pos=0.006, tol_rot=0.05, max_steps=200), Move(R + 'topple_down', self._topple_down, CLOSED, vmax=NT_DOWN_V, tol_pos=0.004, tol_rot=0.05, max_steps=100), Move(R + 'topple_push', self._topple_push, CLOSED, vmax=NT_PUSH_V, tol_pos=0.004, tol_rot=0.05, max_steps=100)]
        elif not self._flat(sim) and (not held):
            topple = [Move(R + 'topple_above', self._topple_above, CLOSED, vmax=fast, tol_pos=0.006, tol_rot=0.05, max_steps=200), Move(R + 'topple_down', self._topple_down, CLOSED, vmax=slow, tol_pos=0.004, tol_rot=0.05, max_steps=100), Move(R + 'topple_push', self._topple_push, CLOSED, vmax=0.06, tol_pos=0.004, tol_rot=0.05, max_steps=100), Move(R + 'topple_up', self._topple_up, CLOSED, vmax=self.rt(0.15, 'up'), tol_pos=0.01, tol_rot=0.1, max_steps=80), Wait(R + 'topple_settle', steps=2, grip=CLOSED), Check(R + 'toppled', self._toppled, on_fail=R + 'topple_above', grip=CLOSED)]
        pick = [] if held else [Move(R + 'hover', self._hover, self.g_pre, vmax=fast, tol_pos=0.006, tol_rot=0.04, max_steps=200), Move(R + 'descend', self._grasp, self.g_pre, vmax=slow, tol_pos=0.003, tol_rot=0.03, max_steps=120), GripRamp(R + 'close', CLOSED, steps=8), Move(R + 'lift', self._lift, CLOSED, vmax=self.rt(0.15, 'lift'), tol_pos=0.01, tol_rot=0.08, max_steps=120), Check(R + 'lifted', self._lifted, on_fail=R + 'hover', grip=CLOSED)]
        if lean:
            pick.insert(1, Check(R + 'toppled', self._toppled, on_fail=R + 'topple_above', grip=self.g_pre))
        if held and self._in_entry(sim):
            return [Move(P + 'drop', self._drop, CLOSED, vmax=0.04, tol_pos=0.0015, tol_rot=0.03, max_steps=100), GripRamp(P + 'release', self.g_pre, steps=5), Wait(P + 'settle', steps=2, grip=self.g_pre), Recover(P + 'recover'), Move(P + 'retreat', self._retreat, self.g_pre, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=100)]
        first = (self._topple_above if topple else self._hover) if not held else None
        sq = self._square(sim, first, CLOSED if topple else self.g_pre) if first is not None else []
        carry = Move(R + 'carry', self._carry, CLOSED, vmax=FAST, tol_pos=0.006, tol_rot=0.03, max_steps=250)
        carry.fuse = False
        return sq + topple + pick + [carry, Move(R + 'preplace', self._preplace, CLOSED, vmax=0.05, tol_pos=0.0015, tol_rot=0.02, max_steps=80), Move(P + 'drop', self._drop, CLOSED, vmax=0.04, tol_pos=0.0015, tol_rot=0.03, max_steps=100), GripRamp(P + 'release', self.g_pre, steps=5), Wait(P + 'settle', steps=2, grip=self.g_pre), Recover(P + 'recover'), Move(P + 'retreat', self._retreat, self.g_pre, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=100)]

    def _flat(self, sim) -> bool:
        _pos, R = sim.part_pose(self.name)
        return abs(R[2, 2]) > 0.9

    def _in_entry(self, sim) -> bool:
        from rc_engine.tasks.fixture import hex_fit_yaw
        pos, R = sim.part_pose(self.name)
        err = (math.atan2(R[1, 0], R[0, 0]) - self.seat.flat_normal_yaw) % (math.pi / 3)
        bottom = float(pos[2]) - 0.5 * self.p.thickness
        return abs(R[2, 2]) > math.cos(math.radians(4.0)) and float(np.linalg.norm(pos[:2] - np.asarray(self.seat.xy))) < 0.004 and (self.seat.floor_z < bottom < self.seat.top_z + HOVER - 0.005) and (min(err, math.pi / 3 - err) <= hex_fit_yaw(self.p.across_flats, self.seat.across_flats))

    def _topple_room(self, sim):
        pos, R = sim.part_pose(self.name)
        n = R[:, 2].copy()
        n[2] = 0.0
        n /= max(1e-06, np.linalg.norm(n))
        away = pos[:2] - np.array((self.seat.pose.x, self.seat.pose.y))
        if n[:2] @ away < 0:
            n = -n

        def room(nn):
            st = pos[:2] - nn[:2] * (0.5 * self.p.thickness + 0.03)
            others = [o for o in sim.env._parts if o != self.name and sim.part_pose(o)[0][2] < 0.3]
            return min([self.seat.pose.distance(st) - 0.025] + [float(np.linalg.norm(sim.part_pose(o)[0][:2] - st)) - _part(sim, o).footprint - 0.015 for o in others])
        return (n, room)

    def _edge_mode(self, sim) -> bool:
        if self._mem.get('topple_try', 0) >= 2:
            return True
        n, room = self._topple_room(sim)
        return room(n) < 0.0

    def _topple_dir(self, sim):
        if 'tdir' not in self._mem:
            n, room = self._topple_room(sim)
            if room(n) < 0.0 <= room(-n):
                n = -n
            if self._mem.get('topple_try', 0) % 2 == 1:
                n = -n
            self._mem['tdir'] = n
        return self._mem['tdir']

    def _topple_site(self, sim, s_along: float, tip_z: float):
        pos, _R = sim.part_pose(self.name)
        n = self._topple_dir(sim)
        c = self._mem.setdefault('tc', pos.copy())
        p = c + n * s_along
        z = tip_z + _PADZ[0] + PAD_HALF_LEN
        target = np.array([p[0], p[1], z])
        if 'tyaw' not in self._mem:
            y0 = math.atan2(n[1], n[0])
            q0 = q_ref(sim, self.ref)
            best, best_m = (y0, -np.inf)
            for y in (y0, y0 + math.pi):
                q, ok = self.kin.solve_ik(q0, target, down_R(y), iters=200)
                m = self.kin.box_margin(q) if ok and hasattr(self.kin, 'box_margin') else -1.0
                if m > best_m + 0.005:
                    best, best_m = (y, m)
            self._mem['tyaw'] = best
        return (target, down_R(self._mem['tyaw']))

    def _topple_above(self, sim):
        self._mem.pop('tc', None) if self.phases[self.i].t == 0 else None
        return self._topple_site(sim, -(0.5 * self.p.thickness + 0.03), self.p.across_flats + 0.03)

    def _push_frac(self) -> float:
        return (0.62, 0.78, 0.9)[min(self._mem.get('topple_try', 0), 2)]

    def _push_past(self) -> float:
        return 0.012 if self._mem.get('topple_try', 0) == 0 else 0.022

    def _topple_down(self, sim):
        return self._topple_site(sim, -(0.5 * self.p.thickness + 0.03), self._push_frac() * self.p.across_flats)

    def _topple_push(self, sim):
        return self._topple_site(sim, 0.5 * self.p.thickness + self._push_past(), self._push_frac() * self.p.across_flats)

    def _topple_above_lean(self, sim):
        if self.phases[self.i].t == 0:
            self._mem.pop('tc', None)
            self._mem.pop('tdirect', None)
        if 'tdirect' not in self._mem:
            self._mem['tdirect'] = NT_DIRECT and self._topple_direct_ok(sim)
        if self._mem['tdirect']:
            return self._topple_down(sim)
        return self._topple_above(sim)

    def _topple_direct_ok(self, sim) -> bool:
        target, _R = self._topple_down(sim)
        p0, _Rs = _site(sim)
        pos, R = sim.part_pose(self.name)
        n = self._topple_dir(sim)[:2]
        f = np.array([-n[1], n[0]])
        rc = 0.5 * self.p.across_flats / math.cos(math.pi / 6)
        top = float(pos[2]) + rc
        tip_off = _PADZ[0] + PAD_HALF_LEN
        others = [o for o in sim.env._parts if o != self.name and sim.part_pose(o)[0][2] < 0.3]
        for u in np.linspace(0.0, 1.0, 41):
            q = p0 + u * (target - p0)
            tip = float(q[2]) - tip_off
            d = q[:2] - pos[:2]
            if abs(float(d @ n)) < 0.5 * self.p.thickness + NT_GROW and abs(float(d @ f)) < rc + NT_GROW and (tip < top + NT_CLEAR):
                return False
            if tip < NT_LOW:
                if self.seat.pose.distance(q[:2]) < NT_GROW:
                    return False
                for o in others:
                    if float(np.linalg.norm(sim.part_pose(o)[0][:2] - q[:2])) < _part(sim, o).footprint + NT_GROW:
                        return False
        return True

    def _topple_up(self, sim):
        return self._topple_site(sim, 0.5 * self.p.thickness + self._push_past(), self.p.across_flats + 0.05)

    def _toppled(self, sim) -> bool:
        ok = self._flat(sim)
        if not ok:
            self._mem.pop('tdir', None)
            self._mem.pop('tc', None)
            self._mem.pop('tyaw', None)
            self._mem['topple_try'] = self._mem.get('topple_try', 0) + 1
            if self._mem['topple_try'] >= 2:
                self._replan = True
        return ok
    EDGE_RAISE = 0.4
    EDGE_RELEASE = 0.002

    def _edge_geom(self, sim):
        pos, R = sim.part_pose(self.name)
        n = R[:, 2].copy()
        n[2] = 0.0
        n /= max(1e-06, np.linalg.norm(n))
        f = np.array([-n[1], n[0], 0.0])
        rc = 0.5 * self.p.across_flats / math.cos(math.pi / 6)
        cs = [rc * (math.cos(a) * R[:, 0] + math.sin(a) * R[:, 1]) for a in (math.pi / 6 + k * math.pi / 3 for k in range(6))]
        width = 2.0 * max((abs(float(c @ f)) for c in cs))
        low = float(pos[2]) + min((float(c[2]) for c in cs)) - 0.5 * self.p.thickness * abs(float(R[2, 2]))
        return (pos, f, width, low)

    def _edge_width(self, sim) -> float:
        return self._edge_geom(sim)[2]

    def _cam_sign(self, sim) -> float:
        if 'cam_sign' not in self._mem:
            ps, Rs = _site(sim)
            c = sim.data.geom_xpos[sim.model.geom('wrist_camera_collision').id]
            self._mem['cam_sign'] = 1.0 if float((Rs.T @ (c - ps))[0]) >= 0 else -1.0
        return self._mem['cam_sign']

    def _edge_h(self) -> float:
        return PAD_HALF_W - 0.5 * self.p.thickness + self.EDGE_RAISE * self.p.thickness

    def _edge_pick(self, sim):
        pos, f, width, _low = self._edge_geom(sim)
        if 'eyaw' not in self._mem:
            best = None
            for y in (math.atan2(f[1], f[0]), math.atan2(f[1], f[0]) + math.pi):
                x = np.array([-math.sin(y), math.cos(y), 0.0])
                up = self._cam_sign(sim) * x
                c = pos + up * self._edge_h()
                far = c + up * PAD_HALF_W
                m = min(self.seat.pose.distance(far[:2]), finger_clearance(sim, self.name, c, y, 0.5 * width + 0.014 + 0.0075))
                if best is None or m > best[0] + 0.0001:
                    best = (m, y)
            self._mem['eyaw'] = best[1]
            self._mem['gyaw'] = best[1]
        y = self._mem['eyaw']
        up = self._cam_sign(sim) * np.array([-math.sin(y), math.cos(y), 0.0])
        return (pos + up * self._edge_h(), y)

    def _edge_site_z(self, sim) -> float:
        pos, _f, width, low = self._edge_geom(sim)
        tip = low + TIP_CLEAR
        if REAL_EDGE_CLEAR and low < self.seat.top_z + TOP_CLEAR and (float(np.linalg.norm(np.asarray(pos[:2]) - np.asarray(self.seat.xy))) < REAL_EDGE_NEAR):
            tip = max(tip, self.seat.top_z + TOP_CLEAR)
        return tip + pad_depth(width) + PAD_HALF_LEN

    def _edge_hover(self, sim):
        c, y = self._edge_pick(sim)
        return (np.array([c[0], c[1], self._edge_site_z(sim) + 0.08]), down_R(y))

    def _edge_grasp(self, sim):
        c, y = self._edge_pick(sim)
        return (np.array([c[0], c[1], self._edge_site_z(sim)]), down_R(y))

    def _edge_lifted(self, sim) -> bool:
        self._mem.pop('lift', None)
        ok = self.held_now(sim) and sim.part_pose(self.name)[0][2] > 0.06
        if not ok:
            for k in ('eyaw', 'gyaw', 'ek'):
                self._mem.pop(k, None)
        return ok

    def _edge_R(self, Rh, k: int) -> np.ndarray:
        up = (1.0 if Rh[0, 2] >= 0 else -1.0) * self._mem.get('cam_sign', -1.0)
        F = np.eye(3) if up > 0 else np.diag([1.0, -1.0, -1.0])
        return _rz(self.seat.flat_normal_yaw + k * math.pi / 3) @ F @ Rh.T

    def _edge_heading(self, sim, Rh, off) -> int:
        import mujoco
        from rc_engine.tasks.fixture import is_fixture_geom
        m = sim.model
        d2 = mujoco.MjData(m)
        d2.qpos[:] = sim.data.qpos
        fx = [i for i in range(m.ngeom) if is_fixture_geom(m, i) and m.geom_contype[i] != 0]
        rob = [i for i in range(m.ngeom) if sim.env._robot_geom[i] and (m.geom_contype[i] or m.geom_conaffinity[i]) and ('pad' not in m.geom(i).name)]
        cam = m.geom('wrist_camera_collision').id
        nut = np.array([self.seat.xy[0], self.seat.xy[1], self.seat.top_z + self.EDGE_RELEASE + 0.5 * self.p.thickness])
        q0 = q_ref(sim, self.ref)
        best, best_k = (-np.inf, 0)
        for k in range(6):
            Rt = self._edge_R(Rh, k)
            q, ok = self.kin.solve_ik(q0, nut - Rt @ off, Rt, iters=200)
            if not ok:
                continue
            d2.qpos[:6] = q
            mujoco.mj_forward(m, d2)
            dist = 0.05
            for g in rob:
                for f in fx:
                    if np.linalg.norm(d2.geom_xpos[g] - d2.geom_xpos[f]) - m.geom_rbound[g] - m.geom_rbound[f] > dist:
                        continue
                    dist = min(dist, float(mujoco.mj_geomDistance(m, d2, g, f, dist, np.zeros(6))))
            camd = 0.2
            for f in fx:
                camd = min(camd, float(mujoco.mj_geomDistance(m, d2, cam, f, camd, np.zeros(6))))
            bm = self.kin.box_margin(q)
            sing = abs(math.sin(q[4]))
            score = min(bm / 0.05, (dist - 0.003) / 0.01, (camd - 0.07) / 0.03, (sing - 0.25) / 0.3)
            if score > best:
                best, best_k = (score, k)
        self._mem['edge_score'] = best
        return best_k

    def _edge_target(self, sim, nut_c):
        ps, Rs = _site(sim)
        pn, Rn = sim.part_pose(self.name)
        Rh = Rs.T @ Rn
        off = Rs.T @ (pn - ps)
        if 'ek' not in self._mem:
            self._cam_sign(sim)
            self._mem['ek'] = self._edge_heading(sim, Rh, off)
        Rt = self._edge_R(Rh, self._mem['ek'])
        return (np.asarray(nut_c, float) - Rt @ off, Rt)

    def _edge_turn(self, sim):
        if 'turn_c' not in self._mem:
            pn, _R = sim.part_pose(self.name)
            self._mem['turn_c'] = np.array([pn[0], pn[1], max(pn[2], 0.25)])
        return self._edge_target(sim, self._mem['turn_c'])

    def _edge_bottom_target(self, sim, bottom_z):
        return self._edge_target(sim, np.array([self.seat.xy[0], self.seat.xy[1], bottom_z + 0.5 * self.p.thickness]))

    def _edge_carry(self, sim):
        return self._edge_bottom_target(sim, self.seat.top_z + HOVER + 0.04)

    def _edge_preplace(self, sim):
        return self._edge_bottom_target(sim, self.seat.top_z + HOVER)

    def _edge_drop(self, sim):
        return self._edge_bottom_target(sim, self.seat.top_z + self.EDGE_RELEASE)

    def _edge_phases(self, sim):
        g = open_cmd(self._edge_width(sim))
        self.g_pre = g
        fast, slow = (self.rt(FAST, 'transit'), 0.08)
        return [Move(R + 'edge_hover', self._edge_hover, g, vmax=fast, tol_pos=0.006, tol_rot=0.04, max_steps=200), Move(R + 'edge_descend', self._edge_grasp, g, vmax=slow, tol_pos=0.003, tol_rot=0.03, max_steps=120), GripRamp(R + 'edge_close', CLOSED, steps=8), Move(R + 'lift', self._lift, CLOSED, vmax=self.rt(0.15, 'lift'), tol_pos=0.01, tol_rot=0.08, max_steps=120), Check(R + 'lifted', self._edge_lifted, on_fail=R + 'edge_hover', grip=CLOSED), Move(R + 'turn', self._edge_turn, CLOSED, vmax=0.12, tol_pos=0.01, tol_rot=0.05, max_steps=200), Move(R + 'carry', self._edge_carry, CLOSED, vmax=FAST, tol_pos=0.006, tol_rot=0.03, max_steps=250), Move(R + 'preplace', self._edge_preplace, CLOSED, vmax=0.05, tol_pos=0.0015, tol_rot=0.02, max_steps=80), Move(P + 'drop', self._edge_drop, CLOSED, vmax=0.04, tol_pos=0.0015, tol_rot=0.03, max_steps=100), GripRamp(P + 'release', g, steps=5), Wait(P + 'settle', steps=2, grip=g), Recover(P + 'recover'), Move(P + 'retreat', self._retreat, g, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=100)]

    def _flat_yaw(self, R) -> float:
        return math.atan2(R[1, 0], R[0, 0])

    def _grasp_yaw(self, ex, sim) -> float:
        pos, R = sim.part_pose(self.name)
        psi = self._flat_yaw(R)
        ref = self._mem.get('gyaw', _finger_yaw_now(ex, sim))
        half = 0.5 * self.p.across_flats + 0.014 + 0.0075
        y = clear_grasp_yaw(sim, self.name, pos, [psi + k * math.pi / 3 for k in range(6)], ref, half)
        self._mem['gyaw'] = y
        return y

    def _grasp_site_z(self, nut_bottom: float) -> float:
        tip_z = max(nut_bottom + TIP_CLEAR, nut_bottom + 0.4 * self.p.thickness)
        return tip_z + pad_depth(self.p.across_flats) + PAD_HALF_LEN

    def _hover(self, sim):
        pos, _R = sim.part_pose(self.name)
        z = self._grasp_site_z(pos[2] - 0.5 * self.p.thickness) + 0.08
        return (np.array([pos[0], pos[1], z]), down_R(self._grasp_yaw(self, sim)))

    def _grasp(self, sim):
        pos, _R = sim.part_pose(self.name)
        z = self._grasp_site_z(pos[2] - 0.5 * self.p.thickness)
        return (np.array([pos[0], pos[1], z]), down_R(self._grasp_yaw(self, sim)))

    def _lift(self, sim):
        if 'lift' not in self._mem:
            p, R = _site(sim)
            self._mem['lift'] = (np.array([p[0], p[1], max(p[2] + 0.1, 0.3)]), down_R(self._mem.get('gyaw', 0.0)))
        return self._mem['lift']

    def _lifted(self, sim) -> bool:
        self._mem.pop('lift', None)
        pos, _R = sim.part_pose(self.name)
        ok = pos[2] - 0.5 * self.p.thickness > 0.04
        if not ok:
            self._mem.pop('gyaw', None)
        return ok

    def _place_target(self, sim, nut_z: float):
        ps, Rs = _site(sim)
        pn, Rn = sim.part_pose(self.name)
        yaw_now = math.atan2(Rs[1, 1], Rs[0, 1])
        eps = (self._flat_yaw(Rn) - yaw_now + math.pi / 6) % (math.pi / 3) - math.pi / 6
        yaw_t = self.seat.flat_normal_yaw - eps
        R_t = down_R(yaw_t)
        off = _rz(wrap(yaw_t - yaw_now)) @ (pn - ps)
        target_n = np.array([self.seat.xy[0], self.seat.xy[1], nut_z])
        return (target_n - off, R_t)

    def _carry(self, sim):
        return self._place_target(sim, self.seat.top_z + 0.5 * self.p.thickness + HOVER + 0.03)

    def _preplace(self, sim):
        return self._place_target(sim, self.seat.top_z + 0.5 * self.p.thickness + HOVER)

    def _drop(self, sim):
        pn, _Rn = sim.part_pose(self.name)
        ps, _Rs = _site(sim)
        want = self.seat.floor_z + 0.5 * self.p.thickness + 0.001
        room = _pad_low_z(sim) - (self.seat.top_z + TOP_CLEAR)
        nut_z = max(want, pn[2] - room)
        return self._place_target(sim, nut_z)

    def _retreat(self, sim):
        if 'retreat' not in self._mem:
            p, R = _site(sim)
            self._mem['retreat'] = (np.array([p[0], p[1], p[2] + 0.1]), R)
        return self._mem['retreat']
BOLT_RELEASE_ABOVE = 0.001
GRASP_TOL_POS = 0.001
GRASP_TOL_ROT = 0.015
SI_SIDEINSERT = os.environ.get('RC_SI_SIDEINSERT', '1') == '1'
SIDE_INSERT_SIM = True
SI_M24SEAT = os.environ.get('RC_SI_M24SEAT', '1') == '1'
M24SEAT_SIM = True
SI_STALLFIX = os.environ.get('RC_SI_STALLFIX', '1') == '1'
STALLFIX_SIM = True

def _no_stall(m, only=True):
    if only and SI_STALLFIX and STALLFIX_SIM:
        m.no_stall = True
    return m
SIDE_MAX_DIAMETER = 0.0165
SIDE_FORCE_MAX = 90.0
SIDE_Q_MIN = 0.8
SIDE_PERTURB_DEG = 3.0
SIDE_ROLLOUT_STEPS = 600
SIDE_SLIDE_G, SIDE_SLIDE_STEPS = (0.22, 10)
SIDE_TIP_IN, SIDE_GAP = (0.015, 0.002)
_SNAP_ATTRS = ('target', 'q_cmd', 'step_count', 'hold', 'hold_quality', 'hold_quality_limit', '_first_met', 'last_eval', 'protective_stop', 'safety_peaks')
_SIDE_ROLLOUT = [False]

def _sim_snapshot(sim):
    import copy
    import mujoco
    env = sim.env
    st = np.empty(mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(env.model, env.data, st, mujoco.mjtState.mjSTATE_INTEGRATION)
    attrs = {k: copy.deepcopy(getattr(env, k)) for k in _SNAP_ATTRS if hasattr(env, k)}
    meter = getattr(getattr(env, '_safety', None), '_f', None)
    return (st, attrs, copy.deepcopy(sim.obs), None if meter is None else np.array(meter, copy=True))

def _sim_restore(sim, snap) -> None:
    import copy
    import mujoco
    st, attrs, obs, meter = snap
    env = sim.env
    mujoco.mj_setState(env.model, env.data, st, mujoco.mjtState.mjSTATE_INTEGRATION)
    for k, v in attrs.items():
        setattr(env, k, copy.deepcopy(v))
    if meter is not None:
        env._safety._f[:] = meter
    mujoco.mj_forward(env.model, env.data)
    env._refresh_scene_kinematics()
    sim.obs = obs

def _lean_bolt(sim, name: str, deg: float) -> None:
    import mujoco
    env = sim.env
    pts = env.bolt_points(name)
    a = pts['axis'] / np.linalg.norm(pts['axis'])
    axis = np.cross(a, np.array([0.0, 0.0, 1.0]))
    axis /= max(1e-09, np.linalg.norm(axis))
    pivot = np.array([pts['head'][0], pts['head'][1], 0.0])
    pos, Rb = env.part_pose(name)
    ang = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    Rr = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (Rr @ Rb).reshape(9))
    env._set_part(env.data, name, pivot + Rr @ (pos - pivot) + np.array([0.0, 0.0, 0.001]), q)
    mujoco.mj_forward(env.model, env.data)
    span = float(env.grip_open_ctrl - env.grip_closed_ctrl)
    g = float(np.clip((float(env.data.ctrl[env.grip_act]) - env.grip_closed_ctrl) / span, 0.0, 1.0)) if span else 1.0
    for _ in range(4):
        sim.step(np.zeros(6), g)

class InsertBolt(_Skill):
    APPROACH_TILT = math.radians(-25.0)

    def phases_for(self, sim):
        self.width = self.p.across_flats
        self.g_pre = open_cmd(self.width, margin=0.016)
        fast, slow = (FAST, 0.08)
        push, regrasp = ([], [])
        start = 'held' if self.held_now(sim) else self._start(sim)
        if start in ('held', 'head_up'):
            return self._upright_phases(sim, held=start == 'held')
        if start == 'leaning':
            if SI_SIDEINSERT and SIDE_INSERT_SIM and (self.p.diameter <= SIDE_MAX_DIAMETER) and (not self.goal.on) and (_SIDE_ROLLOUT[0] or self._side_plan_ok(sim)):
                return self._lean_side_phases(sim)
            from .reorient import Canon, Reorient
            rg = Reorient(self, sim, self.name, Canon('bolt_head_down'), lambda _s: (np.zeros(3), 0.0), prefix='lean:')
            regrasp = rg.pick.phases() + rg._stand_up_phases()
        if start != 'lying':
            sf = SIM_FAST_TURN
            push = [Move(R + 'push_turn', self._push_turn_spot, CLOSED, vmax=SIM_PUSH_TURN_V if sf else 0.1, tol_pos=0.02, tol_rot=0.12, max_steps=120), Move(R + 'push_above', self._push_above, CLOSED, vmax=fast, tol_pos=0.006, tol_rot=0.05, max_steps=200), Move(R + 'push_down', self._push_down, CLOSED, vmax=SIM_PUSH_DOWN_V if sf else slow, tol_pos=0.004, tol_rot=0.05, max_steps=100), Move(R + 'push', self._push, CLOSED, vmax=0.08, tol_pos=0.004, tol_rot=0.05, max_steps=100), Move(R + 'push_up', self._push_up, CLOSED, vmax=SIM_PUSH_UP_V if sf else 0.15, tol_pos=0.01, tol_rot=0.1, max_steps=80), Wait(R + 'push_settle', steps=2, grip=CLOSED), Check(R + 'pushed_over', self._pushed, on_fail=R + 'push_turn', grip=CLOSED)]
        sq = [] if regrasp else self._square(sim, self._push_above if push else self._hover, CLOSED if push else self.g_pre)
        return sq + regrasp + push + [Move(R + 'hover', self._hover, self.g_pre, vmax=fast, tol_pos=0.006, tol_rot=0.04, max_steps=200), Move(R + 'descend', self._grasp, self.g_pre, vmax=slow, tol_pos=GRASP_TOL_POS, tol_rot=GRASP_TOL_ROT, max_steps=120), GripRamp(R + 'close', CLOSED, steps=8), Move(R + 'lift', self._lift, CLOSED, vmax=0.15, tol_pos=0.01, tol_rot=0.08, max_steps=120), Check(R + 'lifted', self._lifted, on_fail=R + 'hover', grip=CLOSED), *self._turn_phases(fast), Check(R + 'held_turn', self._held, on_fail=R + 'hover', grip=CLOSED), Move(R + 'carry', self._carry, CLOSED, vmax=fast, tol_pos=0.006, tol_rot=0.03, max_steps=250), self._preplace_move(), Check(R + 'held_preplace', self._held, on_fail=R + 'hover', grip=CLOSED)] + self._place_phases()

    def _preplace_move(self):
        m = Move(R + 'preplace', self._preplace, CLOSED, vmax=0.05, tol_pos=0.0015, tol_rot=0.02, max_steps=100)
        if SI_M24SEAT and M24SEAT_SIM:
            m.no_stall = True
        return m

    def _place_phases(self):
        slide = [GripRamp(P + 'release_slide', SIDE_SLIDE_G, steps=SIDE_SLIDE_STEPS)] if self._mem.get('side_plan') else []
        return [_no_stall(Move(P + 'drop', self._drop, CLOSED, vmax=0.04, tol_pos=0.0015, tol_rot=0.03, max_steps=120), only=self.p.diameter <= SIDE_MAX_DIAMETER), *slide, GripRamp(P + 'release', self.g_pre, steps=5), Wait(P + 'settle', steps=2, grip=self.g_pre), Move(P + 'backoff', self._backoff, self.g_pre, vmax=0.1, tol_pos=0.006, tol_rot=0.1, max_steps=100), Recover(P + 'recover'), Move(P + 'retreat', self._retreat, self.g_pre, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=100)]

    def _upright_phases(self, sim, held: bool):
        self.width = self.p.across_flats
        self.g_pre = open_cmd(self.width, margin=0.016)
        if held and self._in_entry(sim):
            return self._place_phases()
        side = [] if held else [Move(R + 'side_back', lambda s: self._side_pose(s, 0.08), self.g_pre, vmax=self.rt(0.3, 'transit'), tol_pos=0.005, tol_rot=0.04, max_steps=250), Move(R + 'side_in', lambda s: self._side_pose(s, 0.0), self.g_pre, vmax=0.05, tol_pos=0.002, tol_rot=0.03, max_steps=120), GripRamp(R + 'side_close', CLOSED, steps=8), Recover(R + 'side_held', ok_fn=self._held, grip=CLOSED)]
        return side + [Move(R + 'lift_out', self._lift_out, CLOSED, vmax=0.04, tol_pos=0.004, tol_rot=0.05, max_steps=150), Move(R + 'carry', self._carry, CLOSED, vmax=0.3, tol_pos=0.006, tol_rot=0.03, max_steps=250), self._preplace_move(), Check(R + 'held_preplace', self._held, on_fail=R + 'side_back' if not held else R + 'preplace', grip=CLOSED)] + self._place_phases()

    def _lean_side_frame(self, sim):
        pts = sim.env.bolt_points(self.name)
        a = pts['axis'] / np.linalg.norm(pts['axis'])
        up = np.array([0.0, 0.0, 1.0])
        z = up - float(up @ a) * a
        z = -z / max(1e-09, np.linalg.norm(z))
        x = -a
        return (pts, a, np.column_stack([x, np.cross(z, x), z]))

    def _lean_side_pose(self, sim, back: float):
        pts, a, Rt = self._lean_side_frame(sim)
        g = pts['centre'] + a * (self.p.under_head_x - PAD_HALF_W - SIDE_GAP)
        from .core import finger_depths
        _pad, tip = finger_depths(self.p.diameter)
        low = g[2] - PAD_HALF_W * abs(float(a[2])) - SIDE_TIP_IN * abs(float(Rt[2, 2])) - 0.004
        floor = TABLE_Z + TIP_CLEAR + 0.003
        if low < floor:
            g = g - a * ((floor - low) / max(0.3, abs(float(a[2]))))
        return (g - Rt[:, 2] * (tip - SIDE_TIP_IN + back), Rt)

    def _lean_side_out(self, sim):
        if 'lso' not in self._mem:
            p, Rs = _site(sim)
            self._mem['lso'] = (p - 0.06 * Rs[:, 2] + np.array([0.0, 0.0, 0.04]), Rs.copy())
        return self._mem['lso']

    def _lean_side_phases(self, sim):
        self._mem['side_plan'] = True
        g_open = open_cmd(self.p.diameter, margin=0.016)
        fast = FAST
        from .reorient import Canon, Reorient
        rg = Reorient(self, sim, self.name, Canon('bolt_head_down'), lambda _s: (np.zeros(3), 0.0), prefix='lean:')
        hover = rg.pick.phases()[0]
        return self._square(sim, hover.target_fn, g_open) + [hover, Wait(R + 'lean_side:pick:descend', 2, g_open), Move(R + 'lean_side_back', lambda s: self._lean_side_pose(s, 0.08), g_open, vmax=0.3, tol_pos=0.005, tol_rot=0.04, max_steps=250), Move(R + 'lean_side_in', lambda s: self._lean_side_pose(s, 0.0), g_open, vmax=0.05, tol_pos=0.002, tol_rot=0.03, max_steps=120), GripRamp(R + 'lean_side_close', CLOSED, steps=8), Recover(R + 'lean_side_held', ok_fn=self._held, grip=CLOSED), Move(R + 'lean_side_out', self._lean_side_out, CLOSED, vmax=0.08, tol_pos=0.005, tol_rot=0.05, max_steps=100), *self._turn_phases(fast), Check(R + 'held_turn', self._held, on_fail=R + 'lean_side_back', grip=CLOSED), Move(R + 'carry', self._carry, CLOSED, vmax=fast, tol_pos=0.006, tol_rot=0.03, max_steps=250), self._preplace_move(), Check(R + 'held_preplace', self._held, on_fail=R + 'lean_side_back', grip=CLOSED)] + self._place_phases()

    def _side_plan_ok(self, sim) -> bool:
        env = sim.env
        if _SIDE_ROLLOUT[0]:
            return False
        log = self.side_gate = []
        snap = _sim_snapshot(sim)
        _SIDE_ROLLOUT[0] = True
        try:
            for deg in (0.0, SIDE_PERTURB_DEG, -SIDE_PERTURB_DEG):
                if deg:
                    _sim_restore(sim, snap)
                    _lean_bolt(sim, self.name, deg)
                    if self._start(sim) != 'leaning':
                        return False
                ex = InsertBolt(sim, self.goal, park=False)
                hold, qmin, ok, fmax, n, why = (0, 1.0, False, 0.0, 0, 'steps')
                for n in range(1, SIDE_ROLLOUT_STEPS + 1):
                    if ex.done or ex.retries or ex.recoveries:
                        why = 'done' if ex.done else 'retry' if ex.retries else 'recovery'
                        break
                    dq, g = ex.act(sim)
                    dq = np.clip(np.nan_to_num(np.asarray(dq, float)), -MAX_DQ, MAX_DQ)
                    peaks = getattr(env, 'safety_peaks', None)
                    if isinstance(peaks, dict):
                        env.safety_peaks = dict.fromkeys(peaks, 0.0)
                    sim.step(dq, float(np.clip(g, 0.0, 1.0)))
                    if isinstance(peaks, dict):
                        fmax = max(fmax, float(env.safety_peaks.get('tcp_force_n', 0.0)))
                        if fmax > SIDE_FORCE_MAX:
                            why = 'force'
                            break
                    if getattr(env, 'protective_stop', None) is not None:
                        why = 'pstop'
                        break
                    gs = next((s for s in sim.evaluate().goals if s.goal.part == self.goal.part and s.goal.seat == self.goal.seat), None)
                    if gs is not None and gs.met:
                        hold += 1
                        qmin = gs.quality if hold == 1 else min(qmin, gs.quality)
                        if hold >= 6:
                            ok = qmin >= SIDE_Q_MIN
                            why = 'seated'
                            break
                    else:
                        hold = 0
                log.append({'deg': deg, 'steps': n, 'ok': ok, 'why': why, 'q': round(qmin, 3) if hold else None, 'retries': ex.retries, 'recoveries': ex.recoveries, 'fmax': round(fmax, 1), 'phase': str(ex.phase)[-40:], 'timeouts': [t[-40:] for t in ex.timeouts][:4]})
                if not ok:
                    return False
            return True
        except Exception as exc:
            log.append({'error': f'{type(exc).__name__}: {exc}'[:160]})
            return False
        finally:
            _SIDE_ROLLOUT[0] = False
            _sim_restore(sim, snap)
            if os.environ.get('RC_SI_SIDEINSERT_DEBUG') == '1':
                import sys
                print('side_gate', self.name, log, file=sys.stderr, flush=True)

    def _in_entry(self, sim) -> bool:
        pts = sim.env.bolt_points(self.name)
        tip = pts['tip']
        return float(np.linalg.norm(tip[:2] - np.asarray(self.seat.xy))) < 0.003 and self.seat.top_z - self.seat.chamfer - 0.003 <= float(tip[2]) < self.seat.top_z + HOVER - 0.005 and (float(pts['axis'][2]) > math.cos(math.radians(4.0)))

    def _lift_out(self, sim):
        if 'lift_out' not in self._mem:
            ps, Rs, a_h, tip_h, _g = self._in_hand(sim)
            tip = sim.env.bolt_points(self.name)['tip']
            R_t = self._target_R(sim, a_h)
            if float(np.linalg.norm(tip[:2] - np.asarray(self.seat.xy))) < 0.06:
                t = np.array([self.seat.xy[0], self.seat.xy[1], max(self.seat.top_z + HOVER, tip[2])])
            else:
                t = np.array([tip[0], tip[1], max(tip[2] + 0.15, 0.25)])
            self._mem['lift_out'] = (t, R_t, tip_h)
        t, R_t, _tip_h0 = self._mem['lift_out']
        _ps, _Rs, _a, tip_h, _g = self._in_hand(sim)
        return (t - R_t @ tip_h, R_t)

    def _side_pose(self, sim, back: float):
        if 'tilt' not in self._mem:
            self._choose_tilt(sim, *self._canonical_in_hand())
        pts = sim.env.bolt_points(self.name)
        a = pts['axis'] / np.linalg.norm(pts['axis'])
        d = self._approach_dir(self._mem.get('tilt', self.APPROACH_TILT))
        z = d - d @ a * a
        z /= np.linalg.norm(z)
        x = -a
        Rt = np.column_stack([x, np.cross(z, x), z])
        g = pts['centre'] + a * self._grasp_x()
        near = float(np.linalg.norm(np.asarray(pts['tip'][:2]) - np.asarray(self.seat.xy))) < 0.06
        floor = (self.seat.top_z if near else TABLE_Z) + TOP_CLEAR
        low = g[2] - PAD_HALF_W * abs(a[2])
        if low < floor:
            g = g + a * min(floor - low, 0.5 * self.p.head_height + PAD_HALF_W - 0.004) / max(0.3, abs(a[2]))
        pos = g - Rt @ np.array([0.0, 0.0, pad_depth(self.width)]) - back * z
        return (pos, Rt)

    def _lying(self, sim) -> bool:
        _pos, R = sim.part_pose(self.name)
        return abs(R[2, 0]) < 0.3

    def _stage_xy(self, sim) -> np.ndarray:
        env, pose = (sim.env, self.seat.pose)
        _hx, hy = pose.to_local(self.seat.xy)
        r = 0.5 * self.p.across_flats
        from rc_engine.tasks.fixture import HALF_FOOTPRINT
        nominal = np.array(pose.to_world((-(HALF_FOOTPRINT[0] + 0.065 + r), hy)))
        others = [n for n in env._parts if n != self.name and (n in {tp.name for tp in env.task.parts} or n in env.active_clutter)]
        best, best_d = (nominal, math.inf)
        for dx in np.arange(-0.1, 0.101, 0.02):
            for dy in np.arange(-0.1, 0.101, 0.02):
                q = nominal + np.array([dx, dy])
                if not (0.3 <= q[0] <= 0.95 and math.hypot(*q) <= 0.85) or pose.distance(q) < r + 0.05:
                    continue
                clear = min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - q)) - _part(sim, n).footprint for n in others), default=1.0)
                if clear < r + 0.05:
                    continue
                d = float(np.linalg.norm(q - nominal))
                if d < best_d:
                    best, best_d = (q, d)
        return best

    def _start(self, sim) -> str:
        _pos, R = sim.part_pose(self.name)
        z = float(R[2, 0])
        if abs(z) < 0.3:
            return 'lying'
        if z > 0.94:
            tip = sim.env.bolt_points(self.name)['tip']
            near = float(np.linalg.norm(tip[:2] - np.asarray(self.seat.xy))) < 0.06 and tip[2] > self.seat.top_z - 0.06
            return 'head_up' if near else 'standing'
        return 'standing' if z < -0.95 else 'leaning'

    def _push_plan(self, sim):
        if 'push' not in self._mem:
            pts = sim.env.bolt_points(self.name)
            head_down = pts['head'][2] < pts['tip'][2]
            self._mem['push_head_down'] = bool(head_down)
            base = (pts['head'] if head_down else pts['tip']).copy()
            up = -pts['axis'] if head_down else pts['axis']
            fx = np.array([self.seat.pose.x, self.seat.pose.y])
            away = base[:2] - fx
            away /= max(1e-06, np.linalg.norm(away))
            lean = np.array([up[0], up[1]])
            if np.linalg.norm(lean) > 0.25:
                w = lean / np.linalg.norm(lean)
                n2 = np.array([-w[1], w[0]])
                if n2[0] > 0:
                    n2 = -n2
                if self._push_clear(sim, base, -n2) >= 0.0 and self._push_turn(sim, -n2, head_down) < self._push_turn(sim, n2, head_down) - 0.5:
                    n2 = -n2
                s_h = (self._push_h() - base[2]) / max(0.2, up[2])
                ph = base + up * s_h
                base = np.array([ph[0] - 0.004 * w[0], ph[1] - 0.004 * w[1], base[2]])
            else:
                n2 = self._push_dir(sim, base, away)
            self._mem['push'] = (base, np.array([n2[0], n2[1], 0.0]))
        return self._mem['push']

    def _push_turn(self, sim, n, head_down: bool) -> float:
        sgn = -1.0 if head_down else 1.0
        yaw = math.atan2(sgn * n[1], sgn * n[0]) + math.pi / 2
        return abs(wrap(yaw - _finger_yaw_now(self, sim)))

    def _push_clear(self, sim, base, n) -> float:
        pose = self.seat.pose
        r = 0.5 * self.p.across_flats
        start = np.asarray(base[:2]) - np.asarray(n[:2]) * (r + 0.035)
        land = np.asarray(base[:2]) + np.asarray(n[:2]) * (self.p.length + self.p.head_height)
        others = [o for o in sim.env._parts if o != self.name and sim.part_pose(o)[0][2] < 0.3]
        return min(pose.distance(start) - 0.02, pose.distance(land) - 0.01, *[float(np.linalg.norm(sim.part_pose(o)[0][:2] - q)) - _part(sim, o).footprint - 0.01 for o in others for q in (start, land)])

    def _push_dir(self, sim, base, away) -> np.ndarray:
        pose = self.seat.pose
        r = 0.5 * self.p.across_flats
        reach = self.p.length + self.p.head_height
        others = [n for n in sim.env._parts if n != self.name and sim.part_pose(n)[0][2] < 0.3]
        a0 = math.atan2(away[1], away[0])
        best, best_room = (np.asarray(away[:2], float), -np.inf)
        for k in sorted(range(-6, 7), key=abs):
            a = a0 + math.radians(30.0 * k)
            n = np.array([math.cos(a), math.sin(a)])
            start = np.asarray(base[:2]) - n * (r + 0.035)
            land = np.asarray(base[:2]) + n * reach
            room = min(pose.distance(start) - 0.02, pose.distance(land) - 0.01, *[float(np.linalg.norm(sim.part_pose(o)[0][:2] - q)) - _part(sim, o).footprint - 0.01 for o in others for q in (start, land)])
            if room >= 0.0:
                return n
            if room > best_room:
                best, best_room = (n, room)
        return best

    def _push_site(self, sim, along: float, tip_z: float):
        base, n = self._push_plan(sim)
        p = base + n * along
        z = tip_z + _PADZ[0] + PAD_HALF_LEN
        sgn = -1.0 if self._mem.get('push_head_down', False) else 1.0
        yaw = math.atan2(sgn * n[1], sgn * n[0]) + math.pi / 2
        return (np.array([p[0], p[1], z]), down_R(yaw))

    def _push_turn_spot(self, sim):
        above, Rt = self._push_above(sim)
        if 'push_turn' not in self._mem:
            p, Rs = _site(sim)
            xy = above[:2] if SIM_FAST_TURN else p[:2]
            flat = Rs[2, 2] < -0.8
            self._mem['push_turn'] = np.array([xy[0], xy[1], max(p[2], 0.3)]) if flat else self._square_spot(sim, Rt, rise=0.05, z_min=0.3)
            ph = self.phases[self.i] if self.i < len(self.phases) else None
            if SIM_FAST_TURN and (not flat) and (ph is not None) and (ph.name == R + 'push_turn'):
                ph.vmax = 0.1
        return (self._mem['push_turn'], Rt)

    def _push_h(self) -> float:
        return 0.6 * (self.p.length + self.p.head_height)

    def _push_above(self, sim):
        r = 0.5 * self.p.across_flats
        return self._push_site(sim, -(r + 0.035), self.p.length + self.p.head_height + 0.03)

    def _push_down(self, sim):
        r = 0.5 * self.p.across_flats
        return self._push_site(sim, -(r + 0.035), self._push_h())

    def _push(self, sim):
        return self._push_site(sim, 0.03, self._push_h())

    def _push_up(self, sim):
        return self._push_site(sim, 0.03, self.p.length + self.p.head_height + 0.05)

    def _pushed(self, sim) -> bool:
        b = sim.env.part_body[self.name]
        falling = float(np.linalg.norm(sim.data.cvel[b][:3])) > 0.5 and abs(float(sim.env.bolt_points(self.name)['axis'][2])) < 0.5
        ok = self._lying(sim) or falling
        self._mem.pop('push', None)
        if not ok:
            self._mem.pop('push_turn', None)
        return ok

    def _grasp_x(self) -> float:
        return self.p.under_head_x + 0.5 * self.p.head_height

    def _grasp_point(self, sim):
        pts = sim.env.bolt_points(self.name)
        pos, R = sim.part_pose(self.name)
        a = R[:, 0]
        return (pos + a * self._grasp_x(), a)

    def _grasp_yaw(self, ex, sim) -> float:
        _g, a = self._grasp_point(sim)
        y = math.atan2(a[1], a[0]) + math.pi / 2
        self._mem['gyaw'] = y
        return y

    def _grasp_site_z(self, axis_z: float) -> float:
        tip_z = max(TABLE_Z + TIP_CLEAR, axis_z - 0.012)
        return tip_z + pad_depth(self.width) + PAD_HALF_LEN

    def _hover(self, sim):
        g, _a = self._grasp_point(sim)
        return (np.array([g[0], g[1], self._grasp_site_z(g[2]) + 0.08]), down_R(self._grasp_yaw(self, sim)))

    def _grasp(self, sim):
        g, _a = self._grasp_point(sim)
        return (np.array([g[0], g[1], self._grasp_site_z(g[2])]), down_R(self._grasp_yaw(self, sim)))

    def _lift(self, sim):
        if 'lift' not in self._mem:
            p, R = _site(sim)
            z = p[2] + SIM_LIFT_RISE if SIM_FAST_TURN else max(p[2] + 0.12, 0.34)
            self._mem['lift'] = (np.array([p[0], p[1], z]), down_R(self._mem.get('gyaw', 0.0)))
        return self._mem['lift']

    def _lifted(self, sim) -> bool:
        self._mem.pop('lift', None)
        pts = sim.env.bolt_points(self.name)
        ok = min(pts['tip'][2], pts['head'][2]) > 0.05
        if not ok:
            self._mem.pop('gyaw', None)
        return ok

    def _held(self, sim) -> bool:
        m, d = (sim.model, sim.data)
        mid = 0.5 * (d.geom_xpos[m.geom('gripper/right_pad1').id] + d.geom_xpos[m.geom('gripper/left_pad1').id])
        g, _a = self._grasp_point(sim)
        ok = float(np.linalg.norm(g - mid)) < 0.05
        if not ok:
            for k in ('gyaw', 'turn_at', 'lift', 'transit_R'):
                self._mem.pop(k, None)
        return ok

    def _in_hand(self, sim):
        ps, Rs = _site(sim)
        pts = sim.env.bolt_points(self.name)
        a_h = Rs.T @ pts['axis']
        tip_h = Rs.T @ (pts['tip'] - ps)
        g_h = Rs.T @ (pts['centre'] + pts['axis'] * self._grasp_x() - ps)
        return (ps, Rs, a_h, tip_h, g_h)

    def _approach_dir(self, tilt: float) -> np.ndarray:
        yaw = self.seat.pose.yaw + tilt
        return np.array([math.cos(yaw), math.sin(yaw), 0.0])

    def _upright_R(self, a_h, d_app) -> np.ndarray:
        ez = np.array([0.0, 0.0, 1.0])
        u = a_h - a_h @ ez * ez
        u /= np.linalg.norm(u)
        T = np.column_stack([ez, u, np.cross(ez, u)])
        W = np.column_stack([d_app, ez, np.cross(d_app, ez)])
        Rc = W @ T.T
        return _rmin(Rc @ a_h, ez) @ Rc
    TILT_CANDIDATES = tuple((math.radians(a) for a in (-25.0, -35.0, -15.0, 0.0, 15.0, 25.0, 35.0)))
    SAFE_MARGIN = 0.035

    def _tilt_margin(self, sim, tilt: float, a_h, tip_h, turn=None) -> float:
        R_t = self._upright_R(a_h, self._approach_dir(tilt))
        tip = np.array([self.seat.xy[0], self.seat.xy[1], self.seat.top_z - 0.01])
        q, ok = self.kin.solve_ik(q_ref(sim, self.ref), tip - R_t @ tip_h, R_t, iters=300)
        if not ok:
            return -1.0
        q2, ok2 = self.kin.solve_ik(q, tip + np.array([0.0, 0.0, 0.08]) - R_t @ tip_h, R_t, iters=200)
        if not ok2 or not hasattr(self.kin, 'box_margin'):
            return -1.0 if not ok2 else 1.0
        qs = [q, q2]
        if turn is not None:
            spot, g_h = turn
            q3, ok3 = self.kin.solve_ik(q_ref(sim, self.ref), spot - R_t @ g_h, R_t, iters=200)
            if not ok3:
                return -1.0
            qs.append(q3)
        inside = all((np.all((qq >= self.kin.q_lo) & (qq <= self.kin.q_hi)) for qq in qs))
        inside = inside and min((abs(math.sin(qq[4])) for qq in qs)) >= 0.3
        return min((self.kin.box_margin(qq) for qq in qs)) if inside else -1.0

    def _choose_tilt(self, sim, a_h, tip_h) -> None:
        turn = None
        if self.held_now(sim) and abs(float(sim.env.bolt_points(self.name)['axis'][2])) < 0.5:
            ps, Rs, _a, _t, g_h = self._in_hand(sim)
            turn = (self._turn_spot(ps + Rs @ g_h), g_h)
        best, best_m = (self.APPROACH_TILT, self._tilt_margin(sim, self.APPROACH_TILT, a_h, tip_h, turn))
        if best_m < self.SAFE_MARGIN:
            for t in self.TILT_CANDIDATES[1:]:
                m = self._tilt_margin(sim, t, a_h, tip_h, turn)
                if m > best_m + 0.005:
                    best, best_m = (t, m)
        self._mem['tilt'], self._mem['tilt_margin'] = (best, best_m)

    def _canonical_in_hand(self):
        return (np.array([-1.0, 0.0, 0.0]), np.array([self._grasp_x() - self.p.tip_x, 0.0, pad_depth(self.p.across_flats)]))

    def _target_R(self, sim, a_h):
        if 'tilt' not in self._mem:
            _ps, _Rs, a_h0, tip_h, _g = self._in_hand(sim)
            self._choose_tilt(sim, a_h0, tip_h)
        return self._upright_R(a_h, self._approach_dir(self._mem['tilt']))

    def _turn(self, sim):
        ps, Rs, a_h, tip_h, g_h = self._in_hand(sim)
        R_t = self._target_R(sim, a_h)
        if 'turn_at' not in self._mem:
            self._mem['turn_at'] = self._turn_spot(ps + Rs @ g_h)
        return (self._mem['turn_at'] - R_t @ g_h, R_t)

    @staticmethod
    def _turn_spot(g_w) -> np.ndarray:
        return np.array([float(np.clip(g_w[0], 0.4, 0.55)), float(np.clip(g_w[1], -0.3, 0.05)), max(float(g_w[2]), 0.24)])

    def _tip_target(self, sim, tip_z: float):
        ps, Rs, a_h, tip_h, g_h = self._in_hand(sim)
        R_t = self._target_R(sim, a_h)
        tip = np.array([self.seat.xy[0], self.seat.xy[1], tip_z])
        return (tip - R_t @ tip_h, R_t)
    TURN_MODE = 'at_pick'

    def _turn_phases(self, fast):
        if self.TURN_MODE == 'near_hole':
            return [Move(R + 'transit', self._transit, CLOSED, vmax=fast, tol_pos=0.01, tol_rot=0.08, max_steps=250), Move(R + 'turn', self._turn, CLOSED, vmax=0.15, wmax=1.2, tol_pos=0.01, tol_rot=0.05, max_steps=200)]
        if self.TURN_MODE == 'in_transit':
            return [Move(R + 'turn_carry', self._turn_carry, CLOSED, vmax=0.25, wmax=1.2, tol_pos=0.01, tol_rot=0.05, max_steps=300)]
        v, w = (SIM_TURN_V, SIM_TURN_W) if SIM_FAST_TURN else (0.15, 1.5)
        turn = Move(R + 'turn', self._turn, CLOSED, vmax=v, wmax=w, tol_pos=0.01, tol_rot=0.05, max_steps=200)
        turn.fast_turn = True
        return [turn]

    def _transit(self, sim):
        ps, Rs, a_h, tip_h, g_h = self._in_hand(sim)
        if 'transit_R' not in self._mem:
            self._mem['transit_R'] = Rs.copy()
        d = self._approach_dir(self._mem.get('tilt', self.APPROACH_TILT))
        w = np.array([self.seat.xy[0] - 0.1 * d[0], self.seat.xy[1] - 0.1 * d[1], 0.26])
        R0 = self._mem['transit_R']
        return (w - R0 @ g_h, R0)

    def _turn_carry(self, sim):
        return self._tip_target(sim, self.seat.top_z + 0.1)

    def _carry(self, sim):
        return self._tip_target(sim, self.seat.top_z + HOVER + 0.03)

    def _preplace(self, sim):
        return self._tip_target(sim, self.seat.top_z + HOVER)

    def _drop(self, sim):
        pts = sim.env.bolt_points(self.name)
        if self.goal.on:
            wpos, _wr = sim.part_pose(self.goal.on)
            rest = float(wpos[2]) + 0.5 * _part(sim, self.goal.on).thickness
        else:
            rest = self.seat.top_z - sim.env.head_sink(self.p, self.seat)
        seated_tip = rest - (self.p.under_head_x - self.p.tip_x)
        want = seated_tip + BOLT_RELEASE_ABOVE
        room = _pad_low_z(sim) - (self.seat.top_z + TOP_CLEAR)
        return self._tip_target(sim, max(want, pts['tip'][2] - room))

    def _backoff(self, sim):
        if 'backoff' not in self._mem:
            p, R = _site(sim)
            back = -R[:, 2]
            back[2] = 0.0
            back /= max(1e-06, np.linalg.norm(back))
            up = 0.5 * self.p.head_height + PAD_HALF_W + 0.03
            self._mem['backoff'] = (p + 0.02 * back + np.array([0.0, 0.0, up]), R)
        return self._mem['backoff']

    def _retreat(self, sim):
        if 'retreat' not in self._mem:
            p, R = _site(sim)
            self._mem['retreat'] = (np.array([p[0], p[1], p[2] + 0.12]), R)
        return self._mem['retreat']

class WasherOverHole(_Skill):
    PINCH_TIP_Z = -0.002
    INNER_TIP_Z = -0.002
    CLOSED_OUTER_HALF = 0.0074

    def phases_for(self, sim):
        self.inner = self.p.hole > 2 * math.hypot(PAD_HALF_W, self.CLOSED_OUTER_HALF) + 0.003
        if self.inner:
            self.g_hold = open_cmd(self.p.hole - 2 * 0.0075, margin=0.006)
            self.g_free, self.g_carry = (CLOSED, self.g_hold)
        else:
            from .core import grip_cmd_for_gap
            from .pick import SQUEEZE, SQUEEZE_THIN
            thin = self.p.thickness < 0.004
            self.g_free = open_cmd(self.p.outer_diameter, margin=0.012)
            self.g_carry = self.g_hold = max(0.0, grip_cmd_for_gap(self.p.outer_diameter) - (SQUEEZE_THIN if thin else SQUEEZE))
            self.pinch_clear = -0.0005 if thin else float(np.clip(0.35 * self.p.thickness, 0.0008, 0.003))
        fast, slow = (0.25, 0.06)
        pick = [] if self.held_now(sim) else [MoveDirect(R + 'hover', self._hover, self.g_free, vmax=fast, tol_pos=0.006, tol_rot=0.04, max_steps=200), MoveDirect(R + 'descend', self._grasp, self.g_free, vmax=slow, tol_pos=0.0008 if not self.inner else 0.0015, tol_rot=0.02, settle=0.003, max_steps=120), Wait(R + 'steady', steps=1, grip=self.g_free), GripRamp(R + 'grip', self.g_hold, steps=8), Move(R + 'lift', self._lift, self.g_carry, vmax=0.12, tol_pos=0.01, tol_rot=0.08, max_steps=120), Check(R + 'lifted', self._lifted, on_fail=R + 'hover', grip=self.g_carry)]
        carry = Move(R + 'carry', self._carry, self.g_carry, vmax=fast, tol_pos=0.004, tol_rot=0.03, max_steps=250)
        out = pick + [carry, Check(R + 'held', self._held, on_fail=R + 'hover', grip=self.g_carry), _no_stall(Move(R + 'preplace', self._preplace, self.g_carry, vmax=0.03, tol_pos=0.0006, tol_rot=0.02, max_steps=120)), _no_stall(Move(P + 'drop', self._drop, self.g_carry, vmax=0.02, tol_pos=0.0006, tol_rot=0.02, max_steps=120))] + ([_SoftRelease(P + 'release', self._release_cmd, steps=5), _SoftRelease(P + 'settle', self._release_cmd, steps=WASHER_SOFT_WAIT), GripRamp(P + 'release_open', self.g_free, steps=3)] if SIM_WASHER_SOFT and (not self.inner) else [GripRamp(P + 'release', self.g_free, steps=5), Wait(P + 'settle', steps=2, grip=self.g_free)]) + [Recover(P + 'recover'), Move(P + 'retreat', self._retreat, self.g_free, vmax=0.12, tol_pos=0.01, tol_rot=0.1, max_steps=100)]
        for ph in out:
            ph.fuse = False
        return out

    def _yaw(self, sim) -> float:
        if 'gyaw' not in self._mem:
            pos, _R = sim.part_pose(self.name)
            ref = _finger_yaw_now(self, sim)
            half = 0.5 * self.p.outer_diameter + 0.012 + 0.0075
            cands = [ref + math.radians(k * 15.0) for k in range(-6, 7)]
            self._mem['gyaw'] = clear_grasp_yaw(sim, self.name, pos, cands, ref, half)
        return self._mem['gyaw']

    def _grasp_site_z(self, bottom: float) -> float:
        if self.inner:
            return bottom + self.INNER_TIP_Z + pad_depth(max(0.0, self.p.hole - 2 * 0.0075)) + PAD_HALF_LEN
        from .core import finger_depths
        return bottom + self.pinch_clear + finger_depths(self.p.outer_diameter)[1]

    def _hover(self, sim):
        pos, _R = sim.part_pose(self.name)
        z = self._grasp_site_z(pos[2] - 0.5 * self.p.thickness) + 0.08
        return (np.array([pos[0], pos[1], z]), down_R(self._yaw(sim)))

    def _grasp(self, sim):
        pos, _R = sim.part_pose(self.name)
        return (np.array([pos[0], pos[1], self._grasp_site_z(pos[2] - 0.5 * self.p.thickness)]), down_R(self._yaw(sim)))

    def _lift(self, sim):
        if 'lift' not in self._mem:
            p, _R = _site(sim)
            self._mem['lift'] = (np.array([p[0], p[1], max(p[2] + 0.1, 0.3)]), down_R(self._yaw(sim)))
        return self._mem['lift']

    def _near_pads(self, sim) -> bool:
        m, d = (sim.model, sim.data)
        mid = 0.5 * (d.geom_xpos[m.geom('gripper/right_pad1').id] + d.geom_xpos[m.geom('gripper/left_pad1').id])
        pos, _R = sim.part_pose(self.name)
        return float(np.linalg.norm(pos - mid)) < 0.05

    def _lifted(self, sim) -> bool:
        self._mem.pop('lift', None)
        pos, _R = sim.part_pose(self.name)
        ok = pos[2] > 0.04 and self._near_pads(sim)
        if not ok:
            self._mem.pop('gyaw', None)
        return ok

    def _held(self, sim) -> bool:
        ok = self._near_pads(sim)
        if not ok:
            self._mem.pop('gyaw', None)
        return ok

    def _place(self, sim, centre_z: float):
        ps, Rs = _site(sim)
        yaw_now = math.atan2(Rs[1, 1], Rs[0, 1])
        if not self._near_pads(sim):
            return (ps, down_R(yaw_now))
        yaw_t = self.seat.pose.yaw + math.pi / 2
        target = np.array([self.seat.xy[0], self.seat.xy[1], centre_z])
        if self.inner:
            R_t = down_R(yaw_t)
            return (target - R_t @ Rs.T @ (sim.part_pose(self.name)[0] - ps), R_t)
        return level_pinch_target(sim, self.name, down_R(yaw_t), target)

    def _carry(self, sim):
        return self._place(sim, self.seat.top_z + 0.5 * self.p.thickness + HOVER + 0.03)

    def _preplace(self, sim):
        return self._place(sim, self.seat.top_z + 0.5 * self.p.thickness + HOVER)

    def _drop(self, sim):
        pw, _R = sim.part_pose(self.name)
        if self.inner:
            return self._place(sim, self.seat.top_z + 0.5 * self.p.thickness + 0.0003)
        want = self.seat.top_z + 0.5 * self.p.thickness + 0.0015
        room = _pad_low_z(sim) - (self.seat.top_z + 0.0015)
        return self._place(sim, max(want, pw[2] - room))

    def _retreat(self, sim):
        if 'retreat' not in self._mem:
            p, R = _site(sim)
            self._mem['retreat'] = (np.array([p[0], p[1], p[2] + 0.1]), R)
        return self._mem['retreat']

    def _release_cmd(self, sim) -> float:
        if 'soft' not in self._mem:
            from .core import grip_cmd_for_gap
            pos, Rw = sim.part_pose(self.name)
            tilt = math.acos(min(1.0, abs(float(Rw[2, 2]))))
            drop = float(pos[2]) - 0.5 * self.p.thickness - self.seat.top_z
            ok = tilt <= WASHER_SOFT_MAX_TILT and drop <= WASHER_SOFT_MAX_DROP
            self._mem['soft'] = float(grip_cmd_for_gap(self.p.outer_diameter + 2.0 * WASHER_SOFT_SIDE)) if ok else float(self.g_free)
        return self._mem['soft']

def skill_for(sim, goal=None, *, park: bool=True, handles_slips: bool | None=None):
    goal = goal if goal is not None else sim.goals[0]
    seat = sim.env.seats[goal.seat]
    shape = _part(sim, goal.part).shape
    kw = dict(park=park, handles_slips=handles_slips)
    if seat.kind == 'hex_pocket' and shape == 'nut':
        return SeatNut(sim, goal, **kw)
    if seat.kind == 'hole_vertical' and shape == 'bolt' and (not goal.on):
        return InsertBolt(sim, goal, **kw)
    if seat.kind == 'hole_vertical' and shape == 'washer':
        return WasherOverHole(sim, goal, **kw)
    raise NotImplementedError(f'no fixture skill for {goal!r} ({shape} into {seat.kind})')

def level_pinch(sim, part: str, R_des: np.ndarray, p_hand=None, R_hand=None) -> tuple[np.ndarray, np.ndarray]:
    if p_hand is None or R_hand is None:
        p_hand, R_hand = _site(sim)
    pos, R = sim.part_pose(part)
    M = R_des @ np.asarray(R_hand).T
    n = M @ R[:, 2]
    R_level = _rmin(n, np.array([0.0, 0.0, 1.0 if n[2] >= 0 else -1.0])) @ R_des
    offset = R_level @ np.asarray(R_hand).T @ (pos - np.asarray(p_hand))
    return (R_level, offset)

def level_pinch_target(sim, part: str, R_des: np.ndarray, centre_target) -> tuple[np.ndarray, np.ndarray]:
    R_level, offset = level_pinch(sim, part, R_des)
    return (np.asarray(centre_target, float) - offset, R_level)

def is_held(sim, part: str) -> bool:
    if part not in sim.env._contact_parts():
        return False
    m, d = (sim.model, sim.data)
    mid = 0.5 * (d.geom_xpos[m.geom('gripper/right_pad1').id] + d.geom_xpos[m.geom('gripper/left_pad1').id])
    if _dist_to_part(sim, part, mid) > 0.06:
        return False
    return _part(sim, part).shape == 'washer' or sim.obs is None or float(sim.obs.gripper) > 0.085

def is_seated(sim, goal) -> bool:
    return bool(sim.env._goal_ok(goal))

def pre_place_ok(sim, goal, tol_pos: float=0.004, tol_tilt_deg: float=3.0) -> bool:
    if not is_held(sim, goal.part):
        return False
    seat, p = (sim.env.seats[goal.seat], _part(sim, goal.part))
    pos, R = sim.part_pose(goal.part)
    cos_tol = math.cos(math.radians(tol_tilt_deg))
    if p.shape == 'bolt':
        pts = sim.env.bolt_points(goal.part)
        if float(pts['axis'][2]) < cos_tol:
            return False
        ref, lowest = (pts['tip'], float(pts['tip'][2]))
    else:
        if abs(float(R[2, 2])) < cos_tol:
            return False
        ref, lowest = (pos, float(pos[2]) - 0.5 * p.thickness)
        if p.shape == 'nut':
            from rc_engine.tasks.fixture import hex_fit_yaw
            err = (math.atan2(R[1, 0], R[0, 0]) - seat.flat_normal_yaw) % (math.pi / 3)
            if min(err, math.pi / 3 - err) > 0.5 * hex_fit_yaw(p.across_flats, seat.across_flats):
                return False
    if float(np.linalg.norm(np.asarray(ref[:2]) - np.asarray(seat.xy))) > tol_pos:
        return False
    return seat.top_z + HOVER - 0.005 <= lowest <= seat.top_z + HOVER + 0.015

def start_label(sim) -> str:
    out = []
    for g in sim.goals:
        p = _part(sim, g.part)
        pos, R = sim.part_pose(g.part)
        if p.shape == 'bolt':
            z = R[2, 0]
            lab = 'lying' if abs(z) < 0.3 else 'standing' if z < -0.95 else 'leaning' if z < 0 else 'head_up'
        else:
            lab = 'lying' if abs(R[2, 2]) > 0.9 else 'on_edge'
        out.append(f'{g.part}:{lab}')
    return ','.join(out)
