"""Scripted-expert skill core: kinematics, a closed-loop Cartesian follower, and pick/place phases.

API (stable; bolt_to_tray.py and bolt_and_nut.py build on it)
--------------------------------------------------------------
Constants
    VERSION                 "scripted-0.1"
    MAX_DQ                  0.045 rad: our per-joint cap per 50 ms step (engine clamps at 0.05)
    TCP_SPEED_MAX           0.6 m/s: our TCP/elbow speed cap (engine scales steps above 1.5 m/s)
    PAD_DEPTH               metres from the gripperframe site to the finger-pad pinch point, along +z (approach)
    TIP_DEPTH               metres from the gripperframe site to the fingertip ends, along +z
    finger_depths(width)    (pad centre depth, fingertip depth) when closed on a part `width` wide: the
                            2F-140 pads advance ~24 mm along the approach as they close
    grip_cmd_for_gap(gap)   gripper command whose pads stand `gap` apart (pre-shaping before a descent)
    OPEN, CLOSED            gripper commands (0.8 open, 0.0 closed). The real gripper is only ever commanded to
                            0.80 open (docs/20), so sim and real actions share one range; no skill exceeds it

Frames: everything here is WORLD frame (part poses, seat poses, TCP targets). The TCP is the engine's
`gripperframe` site: +z approach, +y finger opening. `down_R(yaw)` is a top-down grasp whose fingers
open along world direction (cos yaw, sin yaw, 0).

Kin(model)                          private MjData on the engine's own model; never touches sim.data
    .fk(q) -> (pos, R)              gripperframe pose for arm joints q (6,)
    .jac(q) -> J (6, 6)             [linear; angular] site Jacobian over the 6 arm joints
    .ik_step(q, pos, R, ...) -> dq  one damped-least-squares step toward (pos, R), unclipped
    .solve_ik(q0, pos, R) -> (q, ok) iterated IK (planning / reachability checks)
    .speeds(q, dq) -> (tcp, elbow)  engine's own SpeedScaler speeds (m/s) of joint step dq ending at q
    .limit(q, dq) -> dq             per-joint cap, joint-limit clip, TCP/elbow speed cap (direction kept), flange
                                    speed cap (0.45 m/s), table guard, safety-box guard (see BOX_* below)
    .box_margin(q), .flange_speed(q, dq), .body_clearance(q)   the safety measures at joints q
    .q_lo, .q_hi                    joint limits (rad)

Helpers
    down_R(yaw)                     rotation of a top-down grasp, fingers opening along yaw
    tilted_R(approach, open_dir)    rotation with +z = approach, +y = open_dir (orthogonalised)
    rot_err(R_target, R)            rotation vector taking R to R_target (world frame)
    nearest_yaw(kin, q, yaw)        yaw or yaw + pi, whichever needs less wrist turn from the current grasp
    q_ref(sim)                      the joint reference the follower integrates from (see below)
    measured_q(sim), gripper_meas(sim)

Phases (each `.step(ex, sim) -> (dq, gripper, finished)`; they recompute from the live state every call)
    MoveTo(name, target_fn, grip, vmax, tol_pos, tol_rot, max_steps)
        target_fn(sim) -> (pos, R) world TCP target, re-evaluated EVERY step (so it follows a moving part,
        and corrects injected noise). Straight-line Cartesian motion at <= vmax m/s.
    MoveJ(name, q_goal, grip, max_steps)   joint-space move (used by park)
    MoveJTo(name, target_fn, grip, ...)     joint-space transit to the IK solution of a Cartesian target
    Grip(name, value, min_steps, max_steps, value_fn) hold the arm, command the gripper, wait until settled
    Wait(name, steps, grip)                 hold the arm for a number of steps
    Check(name, fn, on_fail)                fn(sim) -> bool; on False jump to phase label `on_fail` (retry)
    Park(name, q_goal)                      MoveJ to q_goal (default HOME_Q; see Park), then dq = 0, open

Expert contract (used by the recorder; keep it exactly)
    class PhaseExpert:  version: str, done: bool, phase: str, act(sim) -> (dq (6,), gripper float)
        Subclass and implement `plan(sim) -> list[Phase]`. After the last phase `done` is True and act()
        returns dq = 0 and an open gripper forever. A phase that hits max_steps is listed in `timeouts`
        and the expert goes on to the next phase; `failed` names the Check that ran out of retries.

Closed loop and the servo lag
    The engine integrates each dq into a joint *target* (`sim.env.target`) and servoes the arm to it
    through a 0.1 s lookahead filter and PD, so the measured joints lag the target by ~1-2 steps of
    motion. The follower computes its error at q_ref(sim) = that target (the measured state plus the
    motion already commanded and not yet executed). Using the raw measured q would integrate the lag
    and overshoot every waypoint. Noise injected into the executed dq lands in the target, so the next
    act() sees it and corrects it. Set PhaseExpert.ref = "measured" to servo on measured joints instead.
No randomness anywhere: the same state gives the same action.
"""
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

VERSION = "scripted-0.1"
MAX_DQ = 0.045
TCP_SPEED_MAX = 0.6
assert TCP_SPEED_MAX < TCP_SPEED_LIMIT and TCP_SPEED_MAX < ELBOW_SPEED_LIMIT
PAD_DEPTH = 0.100  # pad centre when closed on a ~30 mm part (0.082 open, 0.106 fully closed)
TIP_DEPTH = 0.132  # pad centre + half pad length (32.5 mm)
OPEN, CLOSED = 0.8, 0.0  # the real arm's open command is 0.80 (docs/20); 0.8 gives a 101 mm pad gap
JOINT_MARGIN = 0.02
TABLE_GUARD = 0.022  # m: the lowest non-finger robot collider stays this far above the table
# The real arm's safety configuration (pack a4979fc arm_limits.SafetyBox, always on: a violation ends the
# episode as a protective stop). Base-frame planes for the UR joint origins, J1 and J3 ranges, flange speed.
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
              "tool0")
BOX_PLANES = ((2, -0.20, 1), (1, 0.45, -1), (1, -0.60, 1), (0, -0.50, 1), (0, 0.95, -1))  # axis, bound, sign
BOX_MARGIN = 0.022  # m inside every plane: above the recorder governor's 2 cm (it must never act on this expert);
SLIDE_COS = 0.7  # a guard slide must keep this much of the step (projection / |step|^2)
# 3 cm blocked fixture drops ending 2-3 cm inside. The engine stops at 0.
J1_RANGE = (emb.HOME_Q[0] - math.radians(90.0), emb.HOME_Q[0] + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
JOINT_SAFETY_MARGIN = math.radians(5.0)
STEP_FLOOR = 0.0015  # m per tick a Cartesian move keeps until it is inside its tolerance
IDLE_MAX = 3  # ticks without motion before a phase is ended (the rule: never still > 5 frames before success)
LAG_MAX = 0.08  # rad of joint target ahead of the measured joint before anti-windup (cruise lag is ~0.05)
FLANGE_SPEED_MAX = 0.40  # m/s commanded (the stop is 0.6 instantaneous; servo transients need the margin)
# Simulation-only retiming of the free moves. Off by default: datagen and the real arm keep every speed the skills
# set. classical.policy turns it on when the scene is not the real arm. On, the skills build these free moves with
# the speeds in RETIME (never slower than their own): "transit" open-hand transits and the carries of bolts and nuts
# (still under FLANGE_SPEED_MAX), "lift" a held bolt or nut off the table, "up" the push/topple exits and the stage
# rise. Washers, every contact phase (descend, close, push, drop, release, preplace, backoff) and a goal's last moves
# (the retreat and rise after its release, which hand the arm to the next goal) keep their speeds.
SIM_RETIME = False
RETIME = {"transit": 0.36, "lift": 0.25, "up": 0.25}


# Set while the behaviour tree builds a leaf whose goal must keep base timings (scripted.bt: a fragile goal, or any
# goal while a fragile one is still to be placed); the leaf keeps it for its own re-plans (`s3_off`).
S3_OFF = False


def retime(v: float, kind: str) -> float:
    """The speed of a free move of this kind: `v`, or with SIM_RETIME the faster RETIME[kind]."""
    return max(float(v), RETIME[kind]) if SIM_RETIME and not S3_OFF else v


def s3_fragile(part) -> bool:
    """A part whose goal the S3 levers leave alone: a washer, or a nut of M16 and under (across flats < 30 mm). In
    the A/B their placements flipped whenever anything before them changed."""
    return part.shape == "washer" or (part.shape == "nut" and float(part.across_flats) < 0.030)


# Simulation-only fusion of consecutive free moves. Off by default (datagen, the real arm); classical.policy turns it
# on when the scene is not the real arm. Only corners in free space are fused: a move A of FUSE_PAIRS (a lift, the
# square turn) whose target is at least FUSE_MIN_Z high, followed (Checks skipped) by its paired move B (the carry,
# the over move; at least FUSE_MIN_V, tolerance at least FUSE_MIN_TOL), ends FUSE_PASS short of its target instead
# of decelerating onto it, and B starts its path at A's target rather than where the arm is (when B's path is at
# least FUSE_MIN_PATH long, so the rounded corner is gone well before B's end): the arm rounds the corner high over
# the table instead of stopping at it. No move that ends near a surface, part or fixture (a hover, a pre-place, a
# descent, a drop) takes part, nor a goal's last moves (retreat, rise), any washer goal (phases with `fuse = False`,
# classes with FUSE False), the bolt turn or the push-over.
SIM_FUSE = False
FUSE_PASS = 0.04
FUSE_MIN_V = 0.15
FUSE_MIN_TOL = 0.004
FUSE_MIN_Z = 0.28  # m, TCP height of the corner
FUSE_MIN_PATH = 0.12  # m, B's path from the corner to its target
FUSE_PAIRS = {"lift": ("carry",), "square": ("over",)}
FUSE_IN = tuple(sorted({b for bs in FUSE_PAIRS.values() for b in bs}))


def _fuse_tick(sim) -> int:
    return int(getattr(sim.env, "step_count", -1))


def fuse_in_ok(ph) -> bool:
    """`ph` may start at the previous free move's end point."""
    return (isinstance(ph, MoveTo) and getattr(type(ph), "FUSE", True) and getattr(ph, "fuse", True)
            and (ph.name or "").rsplit(":", 1)[-1] in FUSE_IN and float(ph.vmax) >= FUSE_MIN_V
            and float(ph.tol_pos) >= FUSE_MIN_TOL)


def fuse_out(ph, ex, sim, pos, dp: float, rot_ok: bool) -> bool:
    """SIM_FUSE: True when the free move `ph` (the expert's current phase, `dp` from its target `pos`, rotation
    inside its tolerance) hands over now; the hand-over point is left on `sim` for the next move's first step."""
    a = (ph.name or "").rsplit(":", 1)[-1]
    if getattr(ex, "s3_off", False):
        return False
    if not (SIM_FUSE and rot_ok and dp < FUSE_PASS and getattr(type(ph), "FUSE", True) and getattr(ph, "fuse", True)
            and a in FUSE_PAIRS and float(ph.tol_pos) >= FUSE_MIN_TOL and float(pos[2]) >= FUSE_MIN_Z):
        return False
    nxt = None
    for p2 in ex.phases[ex.i + 1:]:
        if isinstance(p2, Check) or getattr(p2, "fuse_skip", False):
            continue
        nxt = p2
        break
    ok = nxt is not None and fuse_in_ok(nxt) and (nxt.name or "").rsplit(":", 1)[-1] in FUSE_PAIRS[a]
    if ok:
        sim._fuse_at = (np.array(pos, float), _fuse_tick(sim))
    return ok


def fuse_take(sim, ph, target=None):
    """The hand-over point the free move before ended at in this same tick, if `ph` (heading for `target`) may start
    from it (else None: `ph` starts where the arm is, as without fusion; the corner is high, in free space)."""
    h = getattr(sim, "_fuse_at", None)
    if h is None:
        return None
    sim._fuse_at = None
    if h[1] != _fuse_tick(sim) or not fuse_in_ok(ph):
        return None
    if target is not None and float(np.linalg.norm(np.asarray(target, float) - h[0])) < FUSE_MIN_PATH:
        return None
    return h[0].copy()


# 2F-140 finger calibration, measured on this model (gripperframe site frame): gripper command (= the
# settled measured opening) -> inner gap between the pads (m), fingertip depth along +z (m), pad top depth.
_GRIP_TABLE = np.array([
    # cmd   gap      tip      pad top
    [0.0, -0.0006, 0.1381, 0.0730],
    [0.1, -0.0004, 0.1381, 0.0730],
    [0.2, 0.0107, 0.1379, 0.0729],
    [0.3, 0.0265, 0.1371, 0.0720],
    [0.4, 0.0421, 0.1357, 0.0706],
    [0.5, 0.0574, 0.1337, 0.0685],
    [0.6, 0.0725, 0.1310, 0.0658],
    [0.7, 0.0871, 0.1278, 0.0625],
    [0.8, 0.1011, 0.1239, 0.0586],
    [0.9, 0.1145, 0.1196, 0.0541],
    [1.0, 0.1272, 0.1146, 0.0492],
])


def grip_cmd_for_gap(gap: float) -> float:
    """Gripper command (and its settled measured opening) whose pad gap is `gap` metres."""
    t = _GRIP_TABLE[1:]
    return float(np.interp(gap, t[:, 1], t[:, 0]))


def gap_for_grip(cmd: float) -> float:
    """Pad gap (m) at a gripper command or measured opening (the inverse of grip_cmd_for_gap)."""
    t = _GRIP_TABLE[1:]
    return float(np.interp(cmd, t[:, 0], t[:, 1]))


# Simulation-only gripper timing. Off by default: datagen and every other user of these skills keep the timings
# below. classical/policy.py switches them on when the arm is not real (ClassicalPolicy._sim_fast), so the real arm
# runs today's timings exactly.
# (c) a closing Grip ends once its command is final and the measured opening has stopped (one still tick), not
#     after min_steps or three still ticks: in simulation the fingers are at rest on the part by then.
SIM_GRIP_SETTLED = False
# (b) a release ends as soon as the pads are RELEASE_CLEAR per side off the part (the measured pad gap has grown by
#     2 x RELEASE_CLEAR since the release began), not at the full opening; the phases after it keep commanding the
#     opening, so the fingers go on opening as the hand moves off. Only staging releases and non-washer place releases
#     with more goals to come (release_early).
SIM_GRIP_CLEAR = False
RELEASE_CLEAR = 0.005  # m per side


def pads_clear(ph, g: float) -> bool:
    """(b) The release phase `ph` has opened the pads RELEASE_CLEAR per side from where they held the part (measured
    opening g). Its first tick records the start."""
    if ph.t == 0 or getattr(ph, "_gap0", None) is None:
        ph._gap0 = gap_for_grip(g)
        return False
    return abs(gap_for_grip(g) - ph._gap0) >= 2.0 * RELEASE_CLEAR


def release_early(ph, ex, sim) -> bool:
    """(b) applies to the release phase `ph` of expert `ex` (SIM_GRIP_CLEAR on): a staging release (the part is picked
    again), or a place release of a part other than a washer when more goals are to come (scripted.bt marks the leaf,
    `sim_more_goals`). Not the last release: the success hold starts once the part is free and at rest, however long
    the release runs, so ending it early gains nothing, and in the perception A/B a last washer let go early was
    pulled 35 deg off its hole by the retreat (tg030 s10). Not washers: the hole's washer is set to the millimetre."""
    if not SIM_GRIP_CLEAR or not ph.name.endswith("release"):
        return False
    if "stage:" in ph.name:
        return True
    if not getattr(ex, "sim_more_goals", False):
        return False
    goal = getattr(ex, "goal", None)
    if goal is None:
        goals = getattr(ex, "_goals", None) or []
        goal = goals[0] if goals else None
    try:
        return goal is not None and sim.env._parts[goal.part].part.shape != "washer"
    except (AttributeError, KeyError):
        return False


# (a) over the last PRECLOSE_NEAR of a pick-skill grasp descent (scripted.pick; the measured TCP that close to the grasp
#     pose along the approach and within PRECLOSE_LAT of it sideways) the fingers close from the pre-shape to
#     PRECLOSE_CLEAR per side off the part, so the close that follows starts near the part. Not the fixture skills'
#     ramped closes: pre-closed there (expert-only screen, 29 Nov) the bolt head grasp seated bolts worse (tg006 s11
#     score 89.6 -> 81.4, bolt_and_nut -0.16 per episode) for 1-2 ticks saved.
SIM_GRIP_PRECLOSE = False
PRECLOSE_CLEAR = 0.006  # m per side
PRECLOSE_NEAR = 0.006   # m along the approach
PRECLOSE_LAT = 0.002    # m sideways


def preclose_near(sim, target) -> bool:
    """(a) The measured gripperframe is within PRECLOSE_NEAR of the grasp pose `target` = (pos, R) along its
    approach (either side of it) and within PRECLOSE_LAT of it sideways."""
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
    """(pad centre depth, fingertip depth) along the approach from the site, closed on a part `width` wide."""
    t = _GRIP_TABLE[1:]
    tip = float(np.interp(width, t[:, 1], t[:, 2]))
    top = float(np.interp(width, t[:, 1], t[:, 3]))
    return 0.5 * (tip + top), tip


# ------------------------------------------------------------------ rotations

def down_R(yaw: float) -> np.ndarray:
    """Top-down grasp: approach (site +z) = world -z, fingers open (site +y) along (cos yaw, sin yaw, 0)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[-s, c, 0.0], [c, s, 0.0], [0.0, 0.0, -1.0]])


def tilted_R(approach, open_dir) -> np.ndarray:
    """Rotation with +z = approach and +y = open_dir made orthogonal to it."""
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(open_dir, float)
    y = y - (y @ z) * z
    y = y / np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def rot_err(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """World-frame rotation vector w with exp([w]) R = R_target."""
    Re = R_target @ R.T
    cos = np.clip(0.5 * (np.trace(Re) - 1.0), -1.0, 1.0)
    angle = math.acos(cos)
    v = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    s = np.linalg.norm(v)
    if angle < 1e-6:
        return v
    if s < 1e-6:  # angle ~ pi: axis from the symmetric part
        w, V = np.linalg.eigh(0.5 * (Re + Re.T))
        axis = V[:, np.argmax(w)]
        return axis * angle
    return v / s * angle


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------ kinematics

class Kin:
    """FK, Jacobians, DLS IK and step limiting on the engine's own MjModel (private MjData)."""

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
        # Table guard: every collidable robot geom except the finger links (pads, followers, couplers,
        # drivers, spring links) must keep its lowest point TABLE_GUARD above the table (world z = 0).
        root = model.body_rootid[model.body("base_link").id]
        fingers = ("pad", "follower", "coupler", "driver", "spring_link")
        self.guard_geoms = np.array([
            g for g in range(model.ngeom)
            if model.body_rootid[model.geom_bodyid[g]] == root and (model.geom_contype[g] or model.geom_conaffinity[g])
            and not any(f in model.body(model.geom_bodyid[g]).name for f in fingers)], int)
        self._aabb_c = model.geom_aabb[self.guard_geoms, :3]
        self._aabb_h = model.geom_aabb[self.guard_geoms, 3:]
        # safety box: J1 and J3 kept JOINT_SAFETY_MARGIN inside their ranges (as joint limits, so IK and
        # every step respect them), the joint origins BOX_MARGIN inside the planes, the flange speed capped
        self.q_lo[0] = max(self.q_lo[0], J1_RANGE[0] + JOINT_SAFETY_MARGIN)
        self.q_hi[0] = min(self.q_hi[0], J1_RANGE[1] - JOINT_SAFETY_MARGIN)
        self.q_lo[2] = max(self.q_lo[2], J3_RANGE[0] + JOINT_SAFETY_MARGIN)
        self.q_hi[2] = min(self.q_hi[2], J3_RANGE[1] - JOINT_SAFETY_MARGIN)
        self.box_bodies = np.array([model.body(b).id for b in BOX_BODIES])
        self.base_body = model.body("base_link").id
        self.flange = model.body("tool0").id
        self._jf = np.zeros((3, model.nv))

    def _set(self, q) -> None:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk(self, q) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def jac(self, q) -> np.ndarray:
        self._set(q)
        mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self.site)
        return np.vstack([self._jp[:, self.dofs], self._jr[:, self.dofs]])

    def ik_step(self, q, pos, R, *, damping: float = 0.03, rot_weight: float = 0.3,
                max_lin: float | None = None, max_ang: float | None = None) -> np.ndarray:
        """One DLS step toward (pos, R) from q. The Cartesian error is first capped to max_lin / max_ang."""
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
        A = Jw @ Jw.T + (damping ** 2) * np.eye(6)
        return Jw.T @ np.linalg.solve(A, e)

    def solve_ik(self, q0, pos, R, iters: int = 200, tol_pos: float = 1e-3, tol_rot: float = 1e-2):
        q = np.array(q0, float)
        for _ in range(iters):
            q = np.clip(q + self.ik_step(q, pos, R, max_lin=0.05, max_ang=0.2), self.q_lo, self.q_hi)
            p, Rq = self.fk(q)
            if np.linalg.norm(p - pos) < tol_pos and (R is None or np.linalg.norm(rot_err(R, Rq)) < tol_rot):
                return q, True
        return q, False

    def speeds(self, q, dq) -> tuple[float, float]:
        return self._speed.speeds(np.asarray(q, float), np.asarray(dq, float))

    def body_clearance(self, q=None, data=None) -> float:
        """Lowest point (world z, m) of the non-finger robot colliders: arm, wrist mount, wrist camera,
        gripper body. At joints q (private data), or of a live MjData."""
        d = data if data is not None else self.data
        if data is None:
            self._set(q)
        g = self.guard_geoms
        R = d.geom_xmat[g].reshape(-1, 3, 3)
        centre_z = d.geom_xpos[g, 2] + np.einsum("nj,nj->n", R[:, 2, :], self._aabb_c)
        reach = np.einsum("nj,nj->n", np.abs(R[:, 2, :]), self._aabb_h)
        return float(np.min(centre_z - reach))

    def fixture_clearance(self, sim, q=None, data=None) -> float:
        """Smallest distance (m) from the non-finger robot colliders (AABB corners) to the fixture's block
        and tray boxes."""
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
            pts.append(c + (signs * self._aabb_h[i]) @ R[i].T)
        pts = np.vstack(pts)
        local = _to_fixture(sim, pts)
        return float(min(_box_dist(local, BLOCK).min(), _box_dist(local, TRAY).min()))

    def box_margin(self, q=None, data=None) -> float:
        """Smallest distance (m) of the UR joint origins inside the safety planes (negative: outside)."""
        d = data if data is not None else self.data
        if data is None:
            self._set(q)
        pts = d.xpos[self.box_bodies] - d.xpos[self.base_body]
        return float(min((sign * (pts[:, axis] - bound)).min() for axis, bound, sign in BOX_PLANES))

    def flange_speed(self, q, dq) -> float:
        """Commanded flange (tool0) speed, m/s, of joint step dq ending at q (Jacobian at the target)."""
        self._set(q)
        mujoco.mj_jacBody(self.model, self.data, self._jf, None, self.flange)
        return float(np.linalg.norm(self._jf[:, self.dofs] @ np.asarray(dq, float))) / CONTROL_DT

    def limit(self, q, dq, max_dq: float = MAX_DQ, speed_max: float = TCP_SPEED_MAX) -> np.ndarray:
        """Cap |dq| per joint (direction kept), keep q + dq inside joint limits, cap TCP/elbow speed, and
        never bring a non-finger robot collider below TABLE_GUARD (the step is shrunk, or dropped)."""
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
        # Table and safety-box guards, smooth: the step is scaled by the fraction that keeps the margin at its
        # floor (the margin taken as linear in the step), not cut in on/off halves (that chattered).
        for measure, floor in ((self.body_clearance, TABLE_GUARD), (self.box_margin, BOX_MARGIN)):
            after = measure(q + dq)
            if after < floor:
                now = measure(q)
                # First slide along the boundary: drop only the part of the step that lowers the margin (its
                # numerical gradient). Scaled to zero instead, a follower pushing into a box plane stood still
                # for good (tg027 seed 7: the nut hover blocked at the 2.2 cm floor, re-picks to the limit).
                eps = 1e-4
                grad = np.array([(measure(q + eps * e) - now) / eps for e in np.eye(6)])
                gd, gg = float(grad @ dq), float(grad @ grad)
                # Only a slide that keeps most of the step's direction (cos >= SLIDE_COS): one that turned it
                # carried the arm along the box boundary away from its target, up to 1.2 m (tg034 seed 4).
                if gd < 0.0 and gg > 1e-12:
                    slide = dq - (gd / gg) * grad
                    if float(slide @ dq) >= SLIDE_COS * float(dq @ dq) and \
                            measure(q + slide) >= min(floor, now) - 1e-4:
                        dq = slide
                        continue
                if now <= floor:  # already at or past the floor: allow only steps that do not go lower
                    s = 1.0 if after >= now else 0.0
                else:
                    s = float(np.clip((now - floor) / max(now - after, 1e-9), 0.0, 1.0))
                dq = dq * s
        return dq


def nearest_yaw(kin: Kin, q, yaw: float) -> float:
    """yaw or yaw + pi (the fingers are symmetric), whichever is closer to the current finger axis."""
    _p, R = kin.fk(q)
    cur = math.atan2(R[1, 1], R[0, 1])
    a = wrap(yaw - cur)
    return yaw if abs(a) <= math.pi / 2 else wrap(yaw + math.pi)


# ------------------------------------------------------------------ live state

def measured_q(sim) -> np.ndarray:
    return np.array(sim.data.qpos[:6], float)


def q_ref(sim, ref: str = "target") -> np.ndarray:
    if ref == "target" and getattr(sim.env, "target", None) is not None:
        return np.array(sim.env.target, float)
    return measured_q(sim)


def gripper_meas(sim) -> float:
    if sim.obs is not None:
        return float(sim.obs.gripper)
    env = sim.env
    q = sim.data.qpos[env.grip_qadr]
    return float(np.clip((q - env.grip_closed_q) / (env.grip_open_q - env.grip_closed_q), 0.0, 1.0))


# ------------------------------------------------------------------ phases

ZERO = np.zeros(6)


def hold_dq(ph, ex, sim) -> np.ndarray:
    """dq that holds the arm at the joint target it had when phase `ph` started (undoes injected noise)."""
    q = q_ref(sim, ex.ref)
    if ph.t == 0 or getattr(ph, "_anchor", None) is None:
        ph._anchor = q.copy()
    return ex.kin.limit(q, ph._anchor - q)


@dataclass
class Phase:
    name: str
    max_steps: int = field(default=300, kw_only=True)
    t: int = field(default=0, init=False)

    def reset(self) -> None:
        self.t = 0

    def step(self, ex: "PhaseExpert", sim) -> tuple[np.ndarray, float, bool]:  # pragma: no cover
        raise NotImplementedError


@dataclass
class MoveTo(Phase):
    """Straight-line Cartesian move of the TCP to target_fn(sim) = (pos, R), re-evaluated every step."""
    target_fn: Callable = None
    grip: float = OPEN
    vmax: float = 0.25  # m/s
    wmax: float = 1.5  # rad/s
    tol_pos: float = 0.004
    tol_rot: float = 0.05
    settle: float = 0.02  # |measured - target| max (rad) before the move counts as reached
    gain: float = 0.35  # fraction of the remaining error commanded per step (well damped for the lag)
    grip_fn: Callable = None  # optional grip_fn(sim) -> command, overrides `grip`
    loosen_after: int = 60  # steps; after this the tolerances triple (accept and move on)
    deadband: bool = True  # inside 0.3 x tol, command nothing and wait for the arm
    _blocked: int = field(default=0, init=False)
    _best: float = field(default=1e9, init=False)
    _since: int = field(default=0, init=False)
    _fc: object = field(default=None, init=False)  # SIM_FUSE: the fused start's running point (None: plain move)

    def reset(self):
        super().reset()
        self._blocked, self._best, self._since, self._fc = 0, 1e9, 0, None

    def step(self, ex, sim):
        q = q_ref(sim, ex.ref)
        pos, R = self.target_fn(sim)
        if self.grip_fn is not None:  # after the target: target_fn may set what grip_fn reads
            self.grip = float(self.grip_fn(sim))
        p, Rq = ex.kin.fk(q)
        e_p, e_r = pos - p, (rot_err(R, Rq) if R is not None else np.zeros(3))
        dp, dr = np.linalg.norm(e_p), np.linalg.norm(e_r)
        lag = np.max(np.abs(measured_q(sim) - q))
        # Blocked: the arm is held back (lag pinned near the anti-windup level) for 10 steps -> give up the
        # move so the caller (the tree) re-plans. Stalled: close to the target (5 x tol) with no progress for
        # 12 steps (a fingertip on the table, a part in the way) -> accept.
        self._blocked = self._blocked + 1 if lag > 0.07 else 0
        if dp < self._best - 0.0002:
            self._best, self._since = dp, 0
        else:
            self._since += 1
        if self._blocked >= 6 or (self._since >= 6 and dp < 2 * self.tol_pos and dr < 2 * self.tol_rot):
            ex.timeouts.append(("blocked:" if self._blocked >= 6 else "stalled:") + self.name)
            return ZERO.copy(), self.grip, True
        k = 3.0 if self.t >= self.loosen_after else 1.0
        if SIM_FUSE:
            if self.t == 0:
                self._fc = fuse_take(sim, self, pos)
            if self._fc is None and fuse_out(self, ex, sim, pos, dp, dr < k * self.tol_rot):
                return ZERO.copy(), self.grip, True
            if self._fc is not None:  # fused start: aim at a point running from the hand-over point to the target
                d = np.asarray(pos, float) - self._fc
                n, run = float(np.linalg.norm(d)), self.vmax * CONTROL_DT
                if n <= run:
                    self._fc = None
                else:
                    self._fc = self._fc + d * (run / n)
                    da = float(np.linalg.norm(self._fc - p))
                    max_lin = min(run + 0.003, max(self.gain * da, min(da, STEP_FLOOR)) + 1e-4)
                    max_ang = min(self.wmax * CONTROL_DT, max(self.gain * dr, min(dr, 0.01)) + 1e-4)
                    dq = ex.kin.ik_step(q, self._fc, R, max_lin=max_lin, max_ang=max_ang)
                    return ex.kin.limit(q, dq), self.grip, False
        if dp < k * self.tol_pos and dr < k * self.tol_rot and lag < k * self.settle:
            return ZERO.copy(), self.grip, True
        if self.deadband and dp < 0.3 * self.tol_pos and dr < 0.3 * self.tol_rot:  # on target: wait for the arm
            return ZERO.copy(), self.grip, False
        # step floor: the last millimetres are covered at >= STEP_FLOOR per tick (a geometric approach would
        # creep there with tiny steps, which the no-idle rule and the stall exit then cut short)
        max_lin = min(self.vmax * CONTROL_DT, max(self.gain * dp, min(dp, STEP_FLOOR)) + 1e-4)
        max_ang = min(self.wmax * CONTROL_DT, max(self.gain * dr, min(dr, 0.01)) + 1e-4)
        dq = ex.kin.ik_step(q, pos, R, max_lin=max_lin, max_ang=max_ang)
        return ex.kin.limit(q, dq), self.grip, False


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
            return ZERO.copy(), self.grip, True
        dq = err * min(1.0, 0.5)
        m = np.max(np.abs(dq))
        if m > self.max_joint:
            dq *= self.max_joint / m
        return ex.kin.limit(q, dq), self.grip, False


@dataclass
class MoveJTo(Phase):
    """Joint-space transit to the IK solution of target_fn(sim) (solved once, at entry, from the current
    joints), then hands over to the Cartesian phase that follows. Long Cartesian lines (a part far to the
    side, a carry across the table) can stall near the arm's singularities; a joint move does not."""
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
        if self._goal is None:  # no IK solution: let the Cartesian phase try
            return ZERO.copy(), g, True
        err = self._goal - q
        if np.max(np.abs(err)) < self.tol:
            return ZERO.copy(), g, True
        dq = err * min(1.0, self.max_joint / np.max(np.abs(err)))
        return ex.kin.limit(q, dq), g, False


@dataclass
class Grip(Phase):
    """Hold the arm, command the gripper, finish once the measured opening has settled."""
    value: float = CLOSED
    min_steps: int = 6
    max_steps: int = field(default=40, kw_only=True)
    eps: float = 0.003
    value_fn: Callable = None  # optional value_fn(sim) -> command, overrides `value`
    _last: float = field(default=-1.0, init=False)
    _still: int = field(default=0, init=False)

    def reset(self):
        super().reset()
        self._last, self._still = -1.0, 0
        self._v_last = None

    def step(self, ex, sim):
        v_prev = getattr(self, "_v_last", None)
        if self.value_fn is not None:
            self.value = float(self.value_fn(sim))
        self._v_last = self.value
        g = gripper_meas(sim)
        if self.t == 0:
            self._g_start = g
        self._still = self._still + 1 if abs(g - self._last) < self.eps else 0
        self._last = g
        done = self.t >= self.min_steps and self._still >= 3
        if SIM_GRIP_SETTLED and not done and self.value < g and self.t >= 2 and self._still >= 1 \
                and v_prev is not None and abs(self.value - v_prev) < 1e-6 \
                and abs(g - getattr(self, "_g_start", g)) > self.eps:
            done = True  # closing, the command final (a ramped close has reached it), the fingers moved and at rest
        if release_early(self, ex, sim) and pads_clear(self, g) and not done:
            done = True  # the pads are off the part: the next move starts (and keeps the hand opening)
        return (ZERO.copy() if done else hold_dq(self, ex, sim)), self.value, done


@dataclass
class Wait(Phase):
    steps: int = 5
    grip: float = OPEN
    grip_fn: Callable = None

    def step(self, ex, sim):
        g = self.grip if self.grip_fn is None else float(self.grip_fn(sim))
        done = self.t >= self.steps
        return (ZERO.copy() if done else hold_dq(self, ex, sim)), g, done


@dataclass
class Check(Phase):
    """fn(sim) -> bool. True: go on. False: jump to the phase named on_fail (counts a retry)."""
    fn: Callable = None
    on_fail: str = ""
    grip: float = OPEN
    grip_fn: Callable = None

    def step(self, ex, sim):
        ok = bool(self.fn(sim))
        if not ok:
            ex.request_jump(self.on_fail)
        return ZERO.copy(), (self.grip if self.grip_fn is None else float(self.grip_fn(sim))), True


@dataclass
class Park(MoveJ):
    """Joint move to the park pose, then the expert is done (dq = 0, open, forever).

    Default park pose: HOME_Q (the reset pose, TCP 0.58 m over the table). GOAL_ARM_Q (the goal picture's
    arm pose) is on the other elbow branch: a joint move there sweeps the arm over 2.4 rad of shoulder pan
    and up to 1.6 m, so it is not the default; pass q_goal=GOAL_ARM_Q to use it."""
    q_goal: tuple = tuple(emb.HOME_Q)
    max_steps: int = field(default=200, kw_only=True)


class PhaseExpert:
    """Runs a list of phases; the Expert contract (version, done, phase, act)."""

    version: str = VERSION
    ref: str = "target"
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
        # plan() may name a later phase to start from (a mid-task start with the part already in the hand)
        start = getattr(self, "start_phase", None)
        if start:
            self.i = [p.name for p in self.phases].index(start)
        self.phase = self.phases[self.i].name if self.phases else "done"

    def plan(self, sim) -> list[Phase]:  # pragma: no cover
        raise NotImplementedError

    def request_jump(self, label: str) -> None:
        self._jump = label

    def _advance(self) -> None:
        if self._jump is not None:
            label, self._jump = self._jump, None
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
            self.phase = "done"
        else:
            self.phase = self.phases[self.i].name
            self.phases[self.i].reset()

    def _on_fixture(self, sim) -> bool:
        """A robot body (arm, hand, fingers) in contact with the fixture block."""
        m, d = sim.model, sim.data
        if not hasattr(self, "_fix_ids"):
            root = m.body_rootid[m.body("base_link").id]
            self._robot_root = root
            self._fix_ids = {b for b in range(m.nbody) if "fixture" in (m.body(b).name or "")}
        if not self._fix_ids:
            return False
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in self._fix_ids and m.body_rootid[b2] == self._robot_root) or \
                    (b2 in self._fix_ids and m.body_rootid[b1] == self._robot_root):
                return True
        return False

    def _anti_windup(self, sim, dq: np.ndarray) -> np.ndarray:
        """When the arm is held back (a contact, a block), its joint target keeps running ahead; freed, it
        snaps to it (a 0.85 m/s flange spike, a protective stop on pack a4979fc). Per joint: past LAG_MAX of
        lag no further motion away from the measured joint, and past 2 x LAG_MAX the target is pulled back."""
        if getattr(sim.env, "target", None) is None:
            return dq
        lag = np.asarray(sim.env.target, float) - measured_q(sim)
        dq = dq.copy()
        over = (np.abs(lag) > LAG_MAX) & (dq * lag > 0)
        dq[over] = 0.0
        if np.max(np.abs(lag)) > 1.5 * LAG_MAX:  # held back hard: stop and bring the target back to the arm
            dq = -0.5 * lag
        # Held back while barely moving (a finger pressed on the fixture): a joint whose target has stayed
        # > 0.025 rad ahead for 4 ticks, moving < 0.15 rad/s and not closing the gap, is unloaded, its target
        # brought most of the way back, so the stored servo error cannot snap the arm forward when the contact
        # lets go (0.63 m/s flange, a stop). The 4 ticks keep it off a joint that is only starting to move
        # (unloading those froze every large move: tg021 40/40 -> 10/20). Not in place/insert phases, where
        # pressing is the point.
        vel = np.abs(np.asarray(sim.data.qvel[:6], float))
        held = (np.abs(lag) > 0.025) & (vel < 0.15) & (np.abs(lag) > np.abs(self._lag_prev) - 0.002)
        self._stuck = np.where(held, self._stuck + 1, 0)
        self._lag_prev = lag
        name = self.phases[self.i].name if 0 <= self.i < len(self.phases) else ""
        # a finger or the arm pressed on the fixture: unload from the first such tick (a topple move that ran
        # its fingers onto the block sprang free at 0.56 m/s three ticks later)
        stuck = self._stuck >= (1 if self._on_fixture(sim) else 4)
        if stuck.any() and not any(k in name for k in ("place:", "insert", "press", "seat", "push")):
            dq[stuck] = -0.7 * lag[stuck]
        q = np.asarray(sim.env.target, float)
        return self.kin.limit(q, np.clip(dq, -MAX_DQ, MAX_DQ))  # every guard applies to the result too

    def act(self, sim) -> tuple[np.ndarray, float]:
        self.steps += 1
        g = OPEN
        # idle, as the packer counts it: the measured arm moved < 2 mrad (every joint) since the last tick and
        # the gripper is still. Measured once per tick: a phase that hands over within the tick must not make
        # the next phase look idle as well (the same tick counted twice cut a home unwind's joint move, and
        # many closes, on their first tick).
        qm = measured_q(sim)
        moved = float(np.max(np.abs(qm - getattr(self, "_qm_last", qm))))
        self._qm_last = qm
        gm = gripper_meas(sim)
        g_still = abs(gm - getattr(self, "_gm_last", gm)) < 0.005
        self._gm_last = gm
        counted = False
        for _ in range(4):  # a finished phase hands over within the same step
            if self.done:
                return ZERO.copy(), OPEN
            ph = self.phases[self.i]
            dq, g, fin = ph.step(self, sim)
            ph.t += 1
            if not fin and ph.t >= ph.max_steps:  # timed out: note it and go on to the next phase
                self.timeouts.append(ph.name)
                fin = True
            if not fin:
                dq = self._anti_windup(sim, np.clip(dq, -MAX_DQ, MAX_DQ))
                # No idling: a phase that commands no motion with an unchanged gripper (a settle, a gripper
                # that has stopped, a target already reached and waiting on a tolerance) for IDLE_MAX ticks
                # is ended, so the next phase moves. A Markovian policy learns "here, do nothing" otherwise.
                # Counted across phases (a settle followed by a wait is one pause), reset by any motion.
                idle = moved < 0.002 and g_still and abs(float(g) - getattr(self, "_g_last", float(g))) < 1e-6
                if not idle:
                    self._idle = 0
                elif not counted:
                    self._idle += 1
                counted = True
                import scripted.core as _core
                # a phase that has just started and commands motion has not had a tick to show it yet (its
                # first measured motion is the previous phase's): not cut then (a home unwind's joint move,
                # after an open with the hand already open, was cut on its first tick)
                starting = ph.t <= 2 and float(np.max(np.abs(dq))) > 1e-3
                if self._idle >= _core.IDLE_MAX and not isinstance(ph, Park) and not starting:
                    self.timeouts.append("idle:" + ph.name)
                    # the pause goes on into the next phase: it gets one tick to move (or more, if it commands
                    # motion: `starting`), not a fresh IDLE_MAX (a hover's settled tail then a guard-blocked drop
                    # made a 6-7 frame pause, tg014 seed 4)
                    self._idle = _core.IDLE_MAX - 1
                    self._advance()
                    continue
                self._g_last = float(g)
                return dq, float(np.clip(g, 0.0, 1.0))
            self._advance()
        return ZERO.copy(), (OPEN if self.done else float(np.clip(g, 0.0, 1.0)))


_GUARD_KIN: dict = {}


def guard_dq(sim, dq) -> np.ndarray:
    """Every step guard of the expert (per-joint cap, joint and J1/J3 limits, TCP/elbow/flange speed, table
    clearance, safety box) applied to an arbitrary joint step, e.g. a DART-noised one, from the engine's
    current joint target. A recorder that perturbs the executed action should pass it through this: raw
    noise on top of the expert's step can cross the safety box (protective stop) or touch the table."""
    kin = _GUARD_KIN.get(id(sim.model))
    if kin is None:
        kin = _GUARD_KIN[id(sim.model)] = Kin(sim.model)
    q = q_ref(sim)
    return kin.limit(q, np.clip(np.asarray(dq, float), -MAX_DQ, MAX_DQ))
