from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Callable
import mujoco
import numpy as np
from rc_engine import embodiment as emb
from rc_engine.arm_limits import SpeedScaler
from rc_engine.schema import ELBOW_SPEED_LIMIT, TCP_SPEED_LIMIT
from rc_engine.tasks.tabletop import CONTROL_DT, GOAL_ARM_Q
VERSION = 'scripted-0.1'
MAX_DQ = 0.045
TCP_SPEED_MAX = 0.6
assert TCP_SPEED_MAX < TCP_SPEED_LIMIT and TCP_SPEED_MAX < ELBOW_SPEED_LIMIT
PAD_DEPTH = 0.1
TIP_DEPTH = 0.132
OPEN, CLOSED = (0.8, 0.0)
JOINT_MARGIN = 0.02
TABLE_GUARD = 0.022
BOX_BODIES = ('shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'tool0')
BOX_PLANES = ((2, -0.2, 1), (1, 0.45, -1), (1, -0.6, 1), (0, -0.5, 1), (0, 0.95, -1))
BOX_MARGIN = 0.022
SLIDE_COS = 0.7
J1_RANGE = (emb.HOME_Q[0] - math.radians(90.0), emb.HOME_Q[0] + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
JOINT_SAFETY_MARGIN = math.radians(5.0)
STEP_FLOOR = 0.0015
IDLE_MAX = 3
LAG_MAX = 0.08
FLANGE_SPEED_MAX = 0.4
SIM_RETIME = False
RETIME = {'transit': 0.36, 'lift': 0.25, 'up': 0.25}
S3_OFF = False

def retime(v: float, kind: str) -> float:
    return max(float(v), RETIME[kind]) if SIM_RETIME and (not S3_OFF) else v

def s3_fragile(part) -> bool:
    return part.shape == 'washer' or (part.shape == 'nut' and float(part.across_flats) < 0.03)
SIM_FUSE = False
FUSE_PASS = 0.04
FUSE_MIN_V = 0.15
FUSE_MIN_TOL = 0.004
FUSE_MIN_Z = 0.28
FUSE_MIN_PATH = 0.12
FUSE_PAIRS = {'lift': ('carry',), 'square': ('over',)}
FUSE_IN = tuple(sorted({b for bs in FUSE_PAIRS.values() for b in bs}))

def _fuse_tick(sim) -> int:
    return int(getattr(sim.env, 'step_count', -1))

def fuse_in_ok(ph) -> bool:
    return isinstance(ph, MoveTo) and getattr(type(ph), 'FUSE', True) and getattr(ph, 'fuse', True) and ((ph.name or '').rsplit(':', 1)[-1] in FUSE_IN) and (float(ph.vmax) >= FUSE_MIN_V) and (float(ph.tol_pos) >= FUSE_MIN_TOL)

def fuse_out(ph, ex, sim, pos, dp: float, rot_ok: bool) -> bool:
    a = (ph.name or '').rsplit(':', 1)[-1]
    if getattr(ex, 's3_off', False):
        return False
    if not (SIM_FUSE and rot_ok and (dp < FUSE_PASS) and getattr(type(ph), 'FUSE', True) and getattr(ph, 'fuse', True) and (a in FUSE_PAIRS) and (float(ph.tol_pos) >= FUSE_MIN_TOL) and (float(pos[2]) >= FUSE_MIN_Z)):
        return False
    nxt = None
    for p2 in ex.phases[ex.i + 1:]:
        if isinstance(p2, Check) or getattr(p2, 'fuse_skip', False):
            continue
        nxt = p2
        break
    ok = nxt is not None and fuse_in_ok(nxt) and ((nxt.name or '').rsplit(':', 1)[-1] in FUSE_PAIRS[a])
    if ok:
        sim._fuse_at = (np.array(pos, float), _fuse_tick(sim))
    return ok

def fuse_take(sim, ph, target=None):
    h = getattr(sim, '_fuse_at', None)
    if h is None:
        return None
    sim._fuse_at = None
    if h[1] != _fuse_tick(sim) or not fuse_in_ok(ph):
        return None
    if target is not None and float(np.linalg.norm(np.asarray(target, float) - h[0])) < FUSE_MIN_PATH:
        return None
    return h[0].copy()
_GRIP_TABLE = np.array([[0.0, -0.0006, 0.1381, 0.073], [0.1, -0.0004, 0.1381, 0.073], [0.2, 0.0107, 0.1379, 0.0729], [0.3, 0.0265, 0.1371, 0.072], [0.4, 0.0421, 0.1357, 0.0706], [0.5, 0.0574, 0.1337, 0.0685], [0.6, 0.0725, 0.131, 0.0658], [0.7, 0.0871, 0.1278, 0.0625], [0.8, 0.1011, 0.1239, 0.0586], [0.9, 0.1145, 0.1196, 0.0541], [1.0, 0.1272, 0.1146, 0.0492]])

def grip_cmd_for_gap(gap: float) -> float:
    t = _GRIP_TABLE[1:]
    return float(np.interp(gap, t[:, 1], t[:, 0]))

def gap_for_grip(cmd: float) -> float:
    t = _GRIP_TABLE[1:]
    return float(np.interp(cmd, t[:, 0], t[:, 1]))
SIM_GRIP_SETTLED = False
SIM_GRIP_CLEAR = False
RELEASE_CLEAR = 0.005

def pads_clear(ph, g: float) -> bool:
    if ph.t == 0 or getattr(ph, '_gap0', None) is None:
        ph._gap0 = gap_for_grip(g)
        return False
    return abs(gap_for_grip(g) - ph._gap0) >= 2.0 * RELEASE_CLEAR

def release_early(ph, ex, sim) -> bool:
    if not SIM_GRIP_CLEAR or not ph.name.endswith('release'):
        return False
    if 'stage:' in ph.name:
        return True
    if not getattr(ex, 'sim_more_goals', False):
        return False
    goal = getattr(ex, 'goal', None)
    if goal is None:
        goals = getattr(ex, '_goals', None) or []
        goal = goals[0] if goals else None
    try:
        return goal is not None and sim.env._parts[goal.part].part.shape != 'washer'
    except (AttributeError, KeyError):
        return False
SIM_GRIP_PRECLOSE = False
PRECLOSE_CLEAR = 0.006
PRECLOSE_NEAR = 0.006
PRECLOSE_LAT = 0.002

def preclose_near(sim, target) -> bool:
    if not SIM_GRIP_PRECLOSE or target is None:
        return False
    pos, R = target
    sid = sim.model.site(emb.GRIPPERFRAME).id
    p = np.asarray(sim.data.site_xpos[sid], float)
    a = np.asarray(R, float)[:, 2]
    e = np.asarray(pos, float) - p
    along = float(e @ a)
    lat = float(np.linalg.norm(e - along * a))
    return abs(along) <= PRECLOSE_NEAR and lat <= PRECLOSE_LAT

def finger_depths(width: float) -> tuple[float, float]:
    t = _GRIP_TABLE[1:]
    tip = float(np.interp(width, t[:, 1], t[:, 2]))
    top = float(np.interp(width, t[:, 1], t[:, 3]))
    return (0.5 * (tip + top), tip)

def down_R(yaw: float) -> np.ndarray:
    c, s = (math.cos(yaw), math.sin(yaw))
    return np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, -1.0]])

def tilted_R(approach, open_dir) -> np.ndarray:
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(open_dir, float)
    y = y - y @ z * z
    y = y / np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])

def rot_err(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    Re = R_target @ R.T
    cos = np.clip(0.5 * (np.trace(Re) - 1.0), -1.0, 1.0)
    angle = math.acos(cos)
    v = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    s = np.linalg.norm(v)
    if angle < 1e-06:
        return v
    if s < 1e-06:
        w, V = np.linalg.eigh(0.5 * (Re + Re.T))
        axis = V[:, np.argmax(w)]
        return axis * angle
    return v / s * angle

def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi

class Kin:

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(emb.GRIPPERFRAME).id
        jids = [model.joint(j).id for j in emb.ARM_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.dofs = np.array([model.jnt_dofadr[j] for j in jids])
        rng = np.array([model.jnt_range[j] for j in jids], float)
        lim = np.array([model.jnt_limited[j] for j in jids], bool)
        self.q_lo = np.where(lim, rng[:, 0] + JOINT_MARGIN, -np.inf)
        self.q_hi = np.where(lim, rng[:, 1] - JOINT_MARGIN, np.inf)
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))
        self._speed = SpeedScaler(model, CONTROL_DT)
        root = model.body_rootid[model.body('base_link').id]
        fingers = ('pad', 'follower', 'coupler', 'driver', 'spring_link')
        self.guard_geoms = np.array([g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == root and (model.geom_contype[g] or model.geom_conaffinity[g]) and (not any((f in model.body(model.geom_bodyid[g]).name for f in fingers)))], int)
        self._aabb_c = model.geom_aabb[self.guard_geoms, :3]
        self._aabb_h = model.geom_aabb[self.guard_geoms, 3:]
        self.q_lo[0] = max(self.q_lo[0], J1_RANGE[0] + JOINT_SAFETY_MARGIN)
        self.q_hi[0] = min(self.q_hi[0], J1_RANGE[1] - JOINT_SAFETY_MARGIN)
        self.q_lo[2] = max(self.q_lo[2], J3_RANGE[0] + JOINT_SAFETY_MARGIN)
        self.q_hi[2] = min(self.q_hi[2], J3_RANGE[1] - JOINT_SAFETY_MARGIN)
        self.box_bodies = np.array([model.body(b).id for b in BOX_BODIES])
        self.base_body = model.body('base_link').id
        self.flange = model.body('tool0').id
        self._jf = np.zeros((3, model.nv))

    def _set(self, q) -> None:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        return (self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy())

    def jac(self, q) -> np.ndarray:
        self._set(q)
        mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self.site)
        return np.vstack([self._jp[:, self.dofs], self._jr[:, self.dofs]])

    def ik_step(self, q, pos, R, *, damping: float=0.03, rot_weight: float=0.3, max_lin: float | None=None, max_ang: float | None=None) -> np.ndarray:
        p, Rq = self.fk(q)
        e_p = np.asarray(pos, float) - p
        e_r = rot_err(R, Rq) if R is not None else np.zeros(3)
        if max_lin is not None and np.linalg.norm(e_p) > max_lin:
            e_p = e_p * (max_lin / np.linalg.norm(e_p))
        if max_ang is not None and np.linalg.norm(e_r) > max_ang:
            e_r = e_r * (max_ang / np.linalg.norm(e_r))
        J = self.jac(q)
        W = np.array([1, 1, 1, rot_weight, rot_weight, rot_weight], float)
        if R is None:
            W[3:] = 0.0
        Jw = J * W[:, None]
        e = np.concatenate([e_p, e_r]) * W
        A = Jw @ Jw.T + damping ** 2 * np.eye(6)
        return Jw.T @ np.linalg.solve(A, e)

    def solve_ik(self, q0, pos, R, iters: int=200, tol_pos: float=0.001, tol_rot: float=0.01):
        q = np.array(q0, float)
        for _ in range(iters):
            q = np.clip(q + self.ik_step(q, pos, R, max_lin=0.05, max_ang=0.2), self.q_lo, self.q_hi)
            p, Rq = self.fk(q)
            if np.linalg.norm(p - pos) < tol_pos and (R is None or np.linalg.norm(rot_err(R, Rq)) < tol_rot):
                return (q, True)
        return (q, False)

    def speeds(self, q, dq) -> tuple[float, float]:
        return self._speed.speeds(np.asarray(q, float), np.asarray(dq, float))

    def body_clearance(self, q=None, data=None) -> float:
        d = data if data is not None else self.data
        if data is None:
            self._set(q)
        g = self.guard_geoms
        R = d.geom_xmat[g].reshape(-1, 3, 3)
        centre_z = d.geom_xpos[g, 2] + np.einsum('nj,nj->n', R[:, 2, :], self._aabb_c)
        reach = np.einsum('nj,nj->n', np.abs(R[:, 2, :]), self._aabb_h)
        return float(np.min(centre_z - reach))

    def fixture_clearance(self, sim, q=None, data=None) -> float:
        from .camcheck import BLOCK, TRAY, _box_dist, _to_fixture
        d = data if data is not None else self.data
        if data is None:
            self._set(q)
        g = self.guard_geoms
        R = d.geom_xmat[g].reshape(-1, 3, 3)
        signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
        pts = []
        for i in range(len(g)):
            c = d.geom_xpos[g[i]] + R[i] @ self._aabb_c[i]
            pts.append(c + signs * self._aabb_h[i] @ R[i].T)
        pts = np.vstack(pts)
        local = _to_fixture(sim, pts)
        return float(min(_box_dist(local, BLOCK).min(), _box_dist(local, TRAY).min()))

    def box_margin(self, q=None, data=None) -> float:
        d = data if data is not None else self.data
        if data is None:
            self._set(q)
        pts = d.xpos[self.box_bodies] - d.xpos[self.base_body]
        return float(min(((sign * (pts[:, axis] - bound)).min() for axis, bound, sign in BOX_PLANES)))

    def flange_speed(self, q, dq) -> float:
        self._set(q)
        mujoco.mj_jacBody(self.model, self.data, self._jf, None, self.flange)
        return float(np.linalg.norm(self._jf[:, self.dofs] @ np.asarray(dq, float))) / CONTROL_DT

    def limit(self, q, dq, max_dq: float=MAX_DQ, speed_max: float=TCP_SPEED_MAX) -> np.ndarray:
        dq = np.asarray(dq, float).copy()
        dq[~np.isfinite(dq)] = 0.0
        m = np.max(np.abs(dq))
        if m > max_dq:
            dq *= max_dq / m
        q = np.asarray(q, float)
        dq = np.clip(q + dq, self.q_lo, self.q_hi) - q
        tcp, elbow = self.speeds(q + dq, dq)
        top = max(tcp, elbow)
        if top > speed_max:
            dq *= speed_max / top
        fl = self.flange_speed(q + dq, dq)
        if fl > FLANGE_SPEED_MAX:
            dq *= FLANGE_SPEED_MAX / fl
        for measure, floor in ((self.body_clearance, TABLE_GUARD), (self.box_margin, BOX_MARGIN)):
            after = measure(q + dq)
            if after < floor:
                now = measure(q)
                eps = 0.0001
                grad = np.array([(measure(q + eps * e) - now) / eps for e in np.eye(6)])
                gd, gg = (float(grad @ dq), float(grad @ grad))
                if gd < 0.0 and gg > 1e-12:
                    slide = dq - gd / gg * grad
                    if float(slide @ dq) >= SLIDE_COS * float(dq @ dq) and measure(q + slide) >= min(floor, now) - 0.0001:
                        dq = slide
                        continue
                if now <= floor:
                    s = 1.0 if after >= now else 0.0
                else:
                    s = float(np.clip((now - floor) / max(now - after, 1e-09), 0.0, 1.0))
                dq = dq * s
        return dq

def nearest_yaw(kin: Kin, q, yaw: float) -> float:
    _p, R = kin.fk(q)
    cur = math.atan2(R[1, 1], R[0, 1])
    a = wrap(yaw - cur)
    return yaw if abs(a) <= math.pi / 2 else wrap(yaw + math.pi)

def measured_q(sim) -> np.ndarray:
    return np.array(sim.data.qpos[:6], float)

def q_ref(sim, ref: str='target') -> np.ndarray:
    if ref == 'target' and getattr(sim.env, 'target', None) is not None:
        return np.array(sim.env.target, float)
    return measured_q(sim)

def gripper_meas(sim) -> float:
    if sim.obs is not None:
        return float(sim.obs.gripper)
    env = sim.env
    q = sim.data.qpos[env.grip_qadr]
    return float(np.clip((q - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0.0, 1.0))
ZERO = np.zeros(6)

def hold_dq(ph, ex, sim) -> np.ndarray:
    q = q_ref(sim, ex.ref)
    if ph.t == 0 or getattr(ph, '_anchor', None) is None:
        ph._anchor = q.copy()
    return ex.kin.limit(q, ph._anchor - q)

@dataclass
class Phase:
    name: str
    max_steps: int = field(default=300, kw_only=True)
    t: int = field(default=0, init=False)

    def reset(self) -> None:
        self.t = 0

    def step(self, ex: 'PhaseExpert', sim) -> tuple[np.ndarray, float, bool]:
        raise NotImplementedError

@dataclass
class MoveTo(Phase):
    target_fn: Callable = None
    grip: float = OPEN
    vmax: float = 0.25
    wmax: float = 1.5
    tol_pos: float = 0.004
    tol_rot: float = 0.05
    settle: float = 0.02
    gain: float = 0.35
    grip_fn: Callable = None
    loosen_after: int = 60
    deadband: bool = True
    _blocked: int = field(default=0, init=False)
    _best: float = field(default=1000000000.0, init=False)
    _since: int = field(default=0, init=False)
    _fc: object = field(default=None, init=False)

    def reset(self):
        super().reset()
        self._blocked, self._best, self._since, self._fc = (0, 1000000000.0, 0, None)

    def step(self, ex, sim):
        q = q_ref(sim, ex.ref)
        pos, R = self.target_fn(sim)
        if self.grip_fn is not None:
            self.grip = float(self.grip_fn(sim))
        p, Rq = ex.kin.fk(q)
        e_p, e_r = (pos - p, rot_err(R, Rq) if R is not None else np.zeros(3))
        dp, dr = (np.linalg.norm(e_p), np.linalg.norm(e_r))
        lag = np.max(np.abs(measured_q(sim) - q))
        self._blocked = self._blocked + 1 if lag > 0.07 else 0
        if dp < self._best - 0.0002:
            self._best, self._since = (dp, 0)
        else:
            self._since += 1
        if self._blocked >= 6 or (self._since >= 6 and dp < 2 * self.tol_pos and (dr < 2 * self.tol_rot)):
            ex.timeouts.append(('blocked:' if self._blocked >= 6 else 'stalled:') + self.name)
            return (ZERO.copy(), self.grip, True)
        k = 3.0 if self.t >= self.loosen_after else 1.0
        if SIM_FUSE:
            if self.t == 0:
                self._fc = fuse_take(sim, self, pos)
            if self._fc is None and fuse_out(self, ex, sim, pos, dp, dr < k * self.tol_rot):
                return (ZERO.copy(), self.grip, True)
            if self._fc is not None:
                d = np.asarray(pos, float) - self._fc
                n, run = (float(np.linalg.norm(d)), self.vmax * CONTROL_DT)
                if n <= run:
                    self._fc = None
                else:
                    self._fc = self._fc + d * (run / n)
                    da = float(np.linalg.norm(self._fc - p))
                    max_lin = min(run + 0.003, max(self.gain * da, min(da, STEP_FLOOR)) + 0.0001)
                    max_ang = min(self.wmax * CONTROL_DT, max(self.gain * dr, min(dr, 0.01)) + 0.0001)
                    dq = ex.kin.ik_step(q, self._fc, R, max_lin=max_lin, max_ang=max_ang)
                    return (ex.kin.limit(q, dq), self.grip, False)
        if dp < k * self.tol_pos and dr < k * self.tol_rot and (lag < k * self.settle):
            return (ZERO.copy(), self.grip, True)
        if self.deadband and dp < 0.3 * self.tol_pos and (dr < 0.3 * self.tol_rot):
            return (ZERO.copy(), self.grip, False)
        max_lin = min(self.vmax * CONTROL_DT, max(self.gain * dp, min(dp, STEP_FLOOR)) + 0.0001)
        max_ang = min(self.wmax * CONTROL_DT, max(self.gain * dr, min(dr, 0.01)) + 0.0001)
        dq = ex.kin.ik_step(q, pos, R, max_lin=max_lin, max_ang=max_ang)
        return (ex.kin.limit(q, dq), self.grip, False)

@dataclass
class MoveJ(Phase):
    q_goal: tuple = tuple(GOAL_ARM_Q)
    grip: float = OPEN
    max_joint: float = 0.035
    tol: float = 0.01

    def step(self, ex, sim):
        q = q_ref(sim, ex.ref)
        err = np.asarray(self.q_goal, float) - q
        if np.max(np.abs(err)) < self.tol and np.max(np.abs(measured_q(sim) - q)) < 0.02:
            return (ZERO.copy(), self.grip, True)
        dq = err * min(1.0, 0.5)
        m = np.max(np.abs(dq))
        if m > self.max_joint:
            dq *= self.max_joint / m
        return (ex.kin.limit(q, dq), self.grip, False)

@dataclass
class MoveJTo(Phase):
    target_fn: Callable = None
    grip: float = OPEN
    grip_fn: Callable = None
    max_joint: float = 0.035
    tol: float = 0.03
    _goal: object = field(default=None, init=False)

    def reset(self):
        super().reset()
        self._goal = None

    def step(self, ex, sim):
        q = q_ref(sim, ex.ref)
        if self.t == 0:
            pos, R = self.target_fn(sim)
            qg, ok = ex.kin.solve_ik(q, pos, R, iters=300, tol_pos=0.004, tol_rot=0.03)
            self._goal = qg if ok else None
        g = self.grip if self.grip_fn is None else float(self.grip_fn(sim))
        if self._goal is None:
            return (ZERO.copy(), g, True)
        err = self._goal - q
        if np.max(np.abs(err)) < self.tol:
            return (ZERO.copy(), g, True)
        dq = err * min(1.0, self.max_joint / np.max(np.abs(err)))
        return (ex.kin.limit(q, dq), g, False)

@dataclass
class Grip(Phase):
    value: float = CLOSED
    min_steps: int = 6
    max_steps: int = field(default=40, kw_only=True)
    eps: float = 0.003
    value_fn: Callable = None
    _last: float = field(default=-1.0, init=False)
    _still: int = field(default=0, init=False)

    def reset(self):
        super().reset()
        self._last, self._still = (-1.0, 0)
        self._v_last = None

    def step(self, ex, sim):
        v_prev = getattr(self, '_v_last', None)
        if self.value_fn is not None:
            self.value = float(self.value_fn(sim))
        self._v_last = self.value
        g = gripper_meas(sim)
        if self.t == 0:
            self._g_start = g
        self._still = self._still + 1 if abs(g - self._last) < self.eps else 0
        self._last = g
        done = self.t >= self.min_steps and self._still >= 3
        if SIM_GRIP_SETTLED and (not done) and (self.value < g) and (self.t >= 2) and (self._still >= 1) and (v_prev is not None) and (abs(self.value - v_prev) < 1e-06) and (abs(g - getattr(self, '_g_start', g)) > self.eps):
            done = True
        if release_early(self, ex, sim) and pads_clear(self, g) and (not done):
            done = True
        return (ZERO.copy() if done else hold_dq(self, ex, sim), self.value, done)

@dataclass
class Wait(Phase):
    steps: int = 5
    grip: float = OPEN
    grip_fn: Callable = None

    def step(self, ex, sim):
        g = self.grip if self.grip_fn is None else float(self.grip_fn(sim))
        done = self.t >= self.steps
        return (ZERO.copy() if done else hold_dq(self, ex, sim), g, done)

@dataclass
class Check(Phase):
    fn: Callable = None
    on_fail: str = ''
    grip: float = OPEN
    grip_fn: Callable = None

    def step(self, ex, sim):
        ok = bool(self.fn(sim))
        if not ok:
            ex.request_jump(self.on_fail)
        return (ZERO.copy(), self.grip if self.grip_fn is None else float(self.grip_fn(sim)), True)

@dataclass
class Park(MoveJ):
    q_goal: tuple = tuple(emb.HOME_Q)
    max_steps: int = field(default=200, kw_only=True)

class PhaseExpert:
    version: str = VERSION
    ref: str = 'target'
    max_retries: int = 2

    def __init__(self, sim):
        self.kin = Kin(sim.model)
        self.done = False
        self.failed: str | None = None
        self.retries = 0
        self.steps = 0
        self.timeouts: list[str] = []
        self._idle = 0
        self._stuck = np.zeros(6, int)
        self._lag_prev = np.zeros(6)
        self._jump: str | None = None
        self.phases: list[Phase] = self.plan(sim)
        self.i = 0
        start = getattr(self, 'start_phase', None)
        if start:
            self.i = [p.name for p in self.phases].index(start)
        self.phase = self.phases[self.i].name if self.phases else 'done'

    def plan(self, sim) -> list[Phase]:
        raise NotImplementedError

    def request_jump(self, label: str) -> None:
        self._jump = label

    def _advance(self) -> None:
        if self._jump is not None:
            label, self._jump = (self._jump, None)
            if self.retries < self.max_retries:
                self.retries += 1
                names = [p.name for p in self.phases]
                self.i = names.index(label)
                for p in self.phases[self.i:]:
                    p.reset()
            else:
                self.failed = self.failed or self.phases[self.i].name
                self.i = len(self.phases) - 1 if isinstance(self.phases[-1], Park) else len(self.phases)
        else:
            self.i += 1
        if self.i >= len(self.phases):
            self.done = True
            self.phase = 'done'
        else:
            self.phase = self.phases[self.i].name
            self.phases[self.i].reset()

    def _on_fixture(self, sim) -> bool:
        m, d = (sim.model, sim.data)
        if not hasattr(self, '_fix_ids'):
            root = m.body_rootid[m.body('base_link').id]
            self._robot_root = root
            self._fix_ids = {b for b in range(m.nbody) if 'fixture' in (m.body(b).name or '')}
        if not self._fix_ids:
            return False
        for c in d.contact[:d.ncon]:
            b1, b2 = (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2])
            if b1 in self._fix_ids and m.body_rootid[b2] == self._robot_root or (b2 in self._fix_ids and m.body_rootid[b1] == self._robot_root):
                return True
        return False

    def _anti_windup(self, sim, dq: np.ndarray) -> np.ndarray:
        if getattr(sim.env, 'target', None) is None:
            return dq
        lag = np.asarray(sim.env.target, float) - measured_q(sim)
        dq = dq.copy()
        over = (np.abs(lag) > LAG_MAX) & (dq * lag > 0)
        dq[over] = 0.0
        if np.max(np.abs(lag)) > 1.5 * LAG_MAX:
            dq = -0.5 * lag
        vel = np.abs(np.asarray(sim.data.qvel[:6], float))
        held = (np.abs(lag) > 0.025) & (vel < 0.15) & (np.abs(lag) > np.abs(self._lag_prev) - 0.002)
        self._stuck = np.where(held, self._stuck + 1, 0)
        self._lag_prev = lag
        name = self.phases[self.i].name if 0 <= self.i < len(self.phases) else ''
        stuck = self._stuck >= (1 if self._on_fixture(sim) else 4)
        if stuck.any() and (not any((k in name for k in ('place:', 'insert', 'press', 'seat', 'push')))):
            dq[stuck] = -0.7 * lag[stuck]
        q = np.asarray(sim.env.target, float)
        return self.kin.limit(q, np.clip(dq, -MAX_DQ, MAX_DQ))

    def act(self, sim) -> tuple[np.ndarray, float]:
        self.steps += 1
        g = OPEN
        qm = measured_q(sim)
        moved = float(np.max(np.abs(qm - getattr(self, '_qm_last', qm))))
        self._qm_last = qm
        gm = gripper_meas(sim)
        g_still = abs(gm - getattr(self, '_gm_last', gm)) < 0.005
        self._gm_last = gm
        counted = False
        for _ in range(4):
            if self.done:
                return (ZERO.copy(), OPEN)
            ph = self.phases[self.i]
            dq, g, fin = ph.step(self, sim)
            ph.t += 1
            if not fin and ph.t >= ph.max_steps:
                self.timeouts.append(ph.name)
                fin = True
            if not fin:
                dq = self._anti_windup(sim, np.clip(dq, -MAX_DQ, MAX_DQ))
                idle = moved < 0.002 and g_still and (abs(float(g) - getattr(self, '_g_last', float(g))) < 1e-06)
                if not idle:
                    self._idle = 0
                elif not counted:
                    self._idle += 1
                counted = True
                import scripted.core as _core
                starting = ph.t <= 2 and float(np.max(np.abs(dq))) > 0.001
                if self._idle >= _core.IDLE_MAX and (not isinstance(ph, Park)) and (not starting):
                    self.timeouts.append('idle:' + ph.name)
                    self._idle = _core.IDLE_MAX - 1
                    self._advance()
                    continue
                self._g_last = float(g)
                return (dq, float(np.clip(g, 0.0, 1.0)))
            self._advance()
        return (ZERO.copy(), OPEN if self.done else float(np.clip(g, 0.0, 1.0)))
_GUARD_KIN: dict = {}

def guard_dq(sim, dq) -> np.ndarray:
    kin = _GUARD_KIN.get(id(sim.model))
    if kin is None:
        kin = _GUARD_KIN[id(sim.model)] = Kin(sim.model)
    q = q_ref(sim)
    return kin.limit(q, np.clip(np.asarray(dq, float), -MAX_DQ, MAX_DQ))
