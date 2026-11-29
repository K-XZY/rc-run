"""Fixture place skills, generic over part sizes and seats: insert a bolt head-up into its bore, seat a nut
flat in its hex pocket with the flats aligned, lay a washer flat over a hole's mouth.

    from scripted.skills_fixture import InsertBolt, SeatNut, WasherOverHole, skill_for
    ex = skill_for(sim, goal)            # a PhaseExpert (Expert contract: version, done, phase, act)

Every skill has two parts, named in `expert.phase` (the recorder stores it per frame):
  reorient:*  from any start pose to one fixed pre-place state in the seat's frame: the part in the hand
              in a fixed orientation, the gripper at a fixed heading, the part centred on the seat axis
              about 2 cm above the seat (bolt: vertical, shank down, tip 2 cm over the hole's mouth; nut:
              flat, flats aligned, 2 cm over the pocket; washer: flat, centred, 2 cm over the mouth).
              Hard start poses go through the table first (a nut on edge is toppled flat, a standing or
              leaning bolt is pushed over), then the canonical grasp.
  place:*     a straight drop along the seat axis, release, retreat.

Every size comes from the engine's part kit (sim.env._parts[name].part, built from
assets/fasteners/manifest.json) and every seat from the live fixture (sim.env.seats); nothing is
hard-coded per size. Each skill picks its own part (top-down grasp of a lying bolt / flat nut / washer)
until the shared pick skill lands; the place half reads the part's pose in the hand live every step, so
a slip or injected noise is corrected on the next call.

Bolt insertion: the bolt is gripped across the shank just below the head, lifted, turned head-up with the
approach horizontal (the gripper body over the tray, on the fixture's -x side, which is clear of the
block), carried over the bore, lowered until the shank is well inside the bore with the pads above the
block top, then released: it slides down and seats on the mouth chamfer.
"""
from __future__ import annotations

import math

import numpy as np

from . import core as _core
from .core import (CLOSED, OPEN, Check, Grip, MoveTo, Park, Phase, PhaseExpert, Wait, down_R, q_ref, retime,
                   rot_err, wrap)

VERSION = "skills_fixture-0.3"
OPEN_MAX = 0.8  # the real gripper is never commanded wider than 0.8 open
# Transit speeds. The engine stops the arm when the flange (tool0) passes 0.6 m/s; commanded steps are capped
# at 0.40 m/s (core), but a fast hand move with a wrist turn overshot to 0.52 m/s measured (tg025, a nut
# topple approach right after the first goal). Hand 0.30 m/s and wrist 1.0 rad/s keep it under 0.45.
FAST = 0.30
WMAX = 1.0
# Simulation-only timing of InsertBolt's free moves around the head-up turn (off by default: datagen and the real
# arm keep the timings below; classical/policy.py turns it on when the arm is not real). When on:
#   lift       rises only SIM_LIFT_RISE (the `lifted` check still sees the bolt off the table), and the turn takes
#              the rest of the rise to its spot over the pick (the turn is wrist-bound for 40-80 ticks; the rise
#              under it is free);
#   turn       hand SIM_TURN_V, wrist SIM_TURN_W (the commanded flange speed stays capped at 0.40 m/s by the core);
#   push-over  the push heading is taken while travelling (at 30 cm at least) to above the push start, so the
#              push_above move is only the short descent; push_down and push_up at SIM_PUSH_DOWN_V / SIM_PUSH_UP_V;
#   square     the turn back to top-down after a horizontal approach (the next skill's first move after a bolt
#              insertion) at SIM_SQUARE_W instead of WMAX (it is wrist-bound at 1.0 rad/s for ~30 ticks).
SIM_FAST_TURN = False
SIM_LIFT_RISE = 0.08
SIM_TURN_V, SIM_TURN_W = 0.20, 1.7
SIM_SQUARE_W = 1.5
SIM_PUSH_TURN_V = 0.25
SIM_PUSH_DOWN_V, SIM_PUSH_UP_V = 0.12, 0.25
HOVER = 0.02  # pre-place clearance over the seat (the part's lowest point over the seat's top face)
R, P = "reorient:", "place:"

# Finger kinematics of the 2F-140, measured in the gripperframe site (probe, 28 Nov): pad inner face
# off the site axis -> pad centre depth along +z. The pad is 65 mm along the approach, 27 mm across.
_INNER = np.array([0.0, 0.0053, 0.0132, 0.0210, 0.0362, 0.0636])
_PADZ = np.array([0.1056, 0.1054, 0.1046, 0.1031, 0.0984, 0.0819])
_CMD = np.array([0.0, 0.2, 0.3, 0.4, 0.6, 1.0])
PAD_HALF_LEN = 0.0325
PAD_HALF_W = 0.0135
TABLE_Z = 0.0
TIP_CLEAR = 0.004  # fingertips this far off the table at a grasp
TOP_CLEAR = 0.005  # fingertips (or the pad's lower edge) this far over the block top when placing


def pad_depth(width: float) -> float:
    """Pad-centre depth from the site along the approach, closed on a part `width` wide."""
    return float(np.interp(0.5 * width, _INNER, _PADZ))


def open_cmd(width: float, margin: float = 0.014) -> float:
    """Gripper command that opens the pads to `width` plus `margin` per side."""
    return float(np.clip(np.interp(0.5 * width + margin, _INNER, _CMD), 0.3, OPEN_MAX))


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rmin(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a onto unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(a, [0.0, 1.0, 0.0])
        perp /= np.linalg.norm(perp)
        return 2 * np.outer(perp, perp) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def _site(sim):
    """Measured gripperframe pose (pos, R): the frame the part's pose is measured against."""
    from rc_engine import embodiment as emb
    sid = sim.model.site(emb.GRIPPERFRAME).id
    return sim.data.site_xpos[sid].copy(), sim.data.site_xmat[sid].reshape(3, 3).copy()


def _pad_low_z(sim) -> float:
    """Lowest world z of either finger pad box (live)."""
    m, d = sim.model, sim.data
    low = np.inf
    for name in ("gripper/right_pad1", "gripper/left_pad1"):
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
    """Distance from `pt` to the part: to a bolt's axis segment (tip to head; a bolt held at its head has
    its centre half a length from the pads), else to the part's centre."""
    pt = np.asarray(pt, float)
    if _part(sim, name).shape == "bolt":
        pts = sim.env.bolt_points(name)
        a, ab = pts["tip"], pts["head"] - pts["tip"]
        t = float(np.clip((pt - a) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0))
        return float(np.linalg.norm(a + t * ab - pt))
    return float(np.linalg.norm(sim.part_pose(name)[0] - pt))


def _finger_yaw_now(ex, sim) -> float:
    _p, R = ex.kin.fk(q_ref(sim, ex.ref))
    return math.atan2(R[1, 1], R[0, 1])


def _pick_nearest(cands, ref: float) -> float:
    return min(cands, key=lambda c: abs(wrap(c - ref)))


def finger_clearance(sim, name: str, centre, yaw: float, half_span: float) -> float:
    """Smallest horizontal distance (m) from the two open finger pads of a top-down grasp at `centre` with
    the fingers opening along `yaw` (pads `half_span` off the centre) to the fixture's footprint and to the
    other parts' outlines; the wrist camera's spot (11 cm off the fingers' plane) against the footprint too."""
    env = sim.env
    pose = env.seats[next(iter(env.seats))].pose
    d = np.array([math.cos(yaw), math.sin(yaw)])
    c = np.asarray(centre, float)[:2]
    pads = [c + sgn * half_span * d for sgn in (-1.0, 1.0)]
    best = min(pose.distance(q) for q in pads)
    for n in env._parts:
        if n == name:
            continue
        q, _ = sim.part_pose(n)
        if q[2] > 0.3:  # clutter parked off the table
            continue
        r = _part(sim, n).footprint
        best = min(best, min(float(np.linalg.norm(q[:2] - pp)) - r for pp in pads))
    return best


def clear_grasp_yaw(sim, name: str, centre, cands, ref: float, half_span: float, need: float = 0.02) -> float:
    """Among candidate finger yaws, the one nearest `ref` whose pads keep `need` clear of the fixture and the
    other parts; if none does, the one with the most room."""
    scored = [(finger_clearance(sim, name, centre, y, half_span), y) for y in cands]
    ok = [y for m, y in scored if m >= need]
    return _pick_nearest(ok, ref) if ok else max(scored)[1]


UNWIND_STEP = 0.045  # rad per step
STALL_TICKS = 3  # a move whose guarded step stays below the idle threshold this long is ended (blocked)


def _stall_exit(ph, ex, dq):
    """(dq, grip, finished) for a guarded step: a move that the step guards (safety box, table, joint
    limits) hold still for STALL_TICKS ticks is ended so the next phase (or a re-plan) moves (rule 14)."""
    if float(np.max(np.abs(dq))) < 0.002:
        ph._still = getattr(ph, "_still", 0) + 1
        if ph._still >= STALL_TICKS:
            ex.timeouts.append("stalled:" + ph.name)
            ph._still = 0
            return np.zeros(6), ph.grip, True
    else:
        ph._still = 0
    return dq, ph.grip, False
MIN_STEP, MIN_ANG = 0.0015, 0.012  # m, rad per step: the slowest a move ends (above the idle threshold)
PROGRESS_TICKS = 25  # a move whose error (m + 0.05 m/rad) has not dropped 1 mm in this many ticks is ended


def _wrist_unwind(ph, ex, q, dr: float):
    """dq that turns wrist_3 back toward the middle of its range when it sits at a limit with the rotation
    still far off (the shortest turn to the target runs into the limit, so it is approached the other way
    round: half a turn back, then the DLS goes on from there). None when not needed."""
    lo, hi = ex.kin.q_lo[5], ex.kin.q_hi[5]
    if getattr(ph, "_unwind", 0) <= 0 and dr > 0.15 and (q[5] > hi - 0.05 or q[5] < lo + 0.05):
        ph._unwind = int(math.pi / UNWIND_STEP)
    if getattr(ph, "_unwind", 0) > 0:
        ph._unwind -= 1
        dq = np.zeros(6)
        dq[5] = -math.copysign(UNWIND_STEP, q[5])
        return ex.kin.limit(q, dq)
    return None


class GripRamp(Phase):
    """Close (or open) the gripper by ramping its command from where it is to `value` over `steps` ticks,
    the arm held at its target, then one more tick. A changing command is not idle (rule 14: never still
    > 5 frames before success), and the squeeze builds over the whole ramp instead of being cut short when
    the measured opening stops moving at contact."""

    def __init__(self, name, value: float, steps: int = 8, **kw):
        super().__init__(name, **kw)
        self.value, self.steps, self._g0 = float(value), int(steps), None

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
        if core.release_early(self, ex, sim) and core.pads_clear(self, gm) and not done:
            done = True  # (b) the pads are off the part: the next phase starts (it commands the full opening)
        return hold_dq(self, ex, sim), g, done


class Move(MoveTo):
    """Straight-line move that follows a carrot: a point running from the start to the (live) target at
    vmax. The TCP is servoed to the carrot at up to CORR per step, so a deviation from the path (DART noise
    injected into the executed dq) is corrected at once instead of at the phase's slow vmax. Done when the
    carrot has arrived and the TCP is within tolerance, or (noisy) within 3x tolerance for 8 steps in a row.
    Hands over with dq = 0 on its last allowed step (noted in ex.timeouts)."""

    CORR = 0.003  # m per step beyond the phase speed, for correcting injected noise
    NEAR_STEPS = 8
    _carrot = None  # class defaults: the expert's first phase is stepped without a reset()
    _near = 0

    def reset(self):
        super().reset()
        self._carrot, self._near, self._unwind, self._still = None, 0, 0, 0
        self._best, self._best_t = np.inf, 0

    def step(self, ex, sim):
        if self.t >= self.max_steps - 1:
            ex.timeouts.append(self.name)
            return np.zeros(6), self.grip, True
        from rc_engine.tasks.tabletop import CONTROL_DT
        from .core import measured_q
        q = q_ref(sim, ex.ref)
        pos, R = self.target_fn(sim)
        if getattr(self, "grip_fn", None) is not None:
            self.grip = float(self.grip_fn(sim))
        p, Rq = ex.kin.fk(q)
        c = p.copy() if getattr(self, "_carrot", None) is None else self._carrot
        if self.t == 0 and _core.SIM_FUSE and (h := _core.fuse_take(sim, self, pos)) is not None:
            c = h  # fused start: the carrot sets off from where the last free move handed over
        d = np.asarray(pos, float) - c
        n, run = float(np.linalg.norm(d)), self.vmax * CONTROL_DT
        arrived = n <= run
        c = np.asarray(pos, float).copy() if arrived else c + d * (run / n)
        self._carrot = c
        dp = float(np.linalg.norm(np.asarray(pos, float) - p))
        e_r = rot_err(R, Rq) if R is not None else np.zeros(3)
        dr = float(np.linalg.norm(e_r))
        if arrived:
            lag = float(np.max(np.abs(measured_q(sim) - q)))
            self._near = self._near + 1 if (dp < 3 * self.tol_pos and dr < 3 * self.tol_rot) else 0
            # the noisy finish only for moves whose tolerance allows it (not the sub-mm thin-washer descent)
            noisy_ok = self.tol_pos >= 0.0015 and self._near >= self.NEAR_STEPS
            if _core.SIM_FUSE and _core.fuse_out(self, ex, sim, pos, dp, dr < self.tol_rot):
                return np.zeros(6), self.grip, True
            # No waiting on the measured arm (rule 14, no pauses): the next phase starts from the target.
            if (dp < self.tol_pos and dr < self.tol_rot) or noisy_ok:
                return np.zeros(6), self.grip, True
        if (unwind := _wrist_unwind(self, ex, q, dr)) is not None:
            return unwind, self.grip, False
        # no progress toward the target for PROGRESS_TICKS (the fingers held on the fixture, the arm springing
        # against it behind its command): the move is ended (rule 14) rather than pressing to its step limit
        e = dp + 0.05 * dr
        if e < getattr(self, "_best", np.inf) - 0.001:
            self._best, self._best_t = e, self.t
        elif self.t - getattr(self, "_best_t", 0) > PROGRESS_TICKS:
            ex.timeouts.append("stalled:" + self.name)
            return np.zeros(6), self.grip, True
        dc = float(np.linalg.norm(c - p))
        # tracking the carrot at the phase speed, plus a few mm per step to take out injected noise
        # a floor on the step (1.5 mm, 0.012 rad) so the end of a move never crawls below the idle threshold
        max_lin = min(run + self.CORR, max(self.gain * dc, min(dc, MIN_STEP)) + 1e-4)
        wcap = self.wmax if getattr(self, "fast_turn", False) else min(self.wmax, WMAX)
        max_ang = min(wcap * CONTROL_DT, max(self.gain * dr, min(dr, MIN_ANG)) + 1e-4)
        dq = ex.kin.ik_step(q, c, R, max_lin=max_lin, max_ang=max_ang)
        return _stall_exit(self, ex, ex.kin.limit(q, dq))


class Recover(Phase):
    fuse_skip = True  # (core.SIM_FUSE: a no-op unless the goal failed, so a move before it may hand over past it)

    """After a drop: if the goal's pose test fails, plan the skill again from the live state (a bolt stuck
    tilted in its hole is gripped from the side and lifted out to the pre-place pose; a nut on the pocket
    rim or an off-centre washer is picked again), at most `MAX_RECOVER` times. Otherwise a no-op.
    With `ok_fn`, the test is ok_fn(sim) instead (a mid-skill check whose failure means the part is no
    longer where the plan assumed, e.g. a bolt that fell over while being approached)."""

    def __init__(self, name, ok_fn=None, grip: float | None = None, **kw):
        super().__init__(name, **kw)
        self.ok_fn, self.grip = ok_fn, grip

    def step(self, ex, sim):
        g = ex.g_free_cmd() if self.grip is None else self.grip
        ok = ex.goal_met(sim) if self.ok_fn is None else bool(self.ok_fn(sim))
        if ok or ex.recoveries >= ex.MAX_RECOVER:
            if not ok:
                ex.failed = ex.failed or self.name
            return np.zeros(6), g, True
        ex.recoveries += 1
        keep = {k: ex._mem[k] for k in ("tilt", "tilt_margin") if k in ex._mem}  # the heading stays
        ex._mem.clear()
        ex._mem.update(keep)
        ex._mem.pop("rise", None)
        new = ex.phases_s3(sim)
        if ex.park:
            new += [Move(P + "rise", ex._rise_before_park, OPEN_MAX, vmax=0.15, tol_pos=0.01, tol_rot=0.2,
                         max_steps=80), Park("park")]
        ex.phases = [self] + new  # _advance() steps on to new[0]
        ex.i = 0
        return np.zeros(6), g, True


class MoveDirect(Move):
    """The core MoveTo stepping (no carrot), ending cleanly on its last step: the washer skill's moves,
    whose sub-mm pinch height the carrot's lag made unreliable."""

    FUSE = False  # (core.SIM_FUSE: never fused)

    def step(self, ex, sim):
        """The MoveTo step as gated at 309bcac: gain 0.5, strict tolerances (no loosening, no deadband)."""
        if self.t >= self.max_steps - 1:
            ex.timeouts.append(self.name)
            return np.zeros(6), self.grip, True
        from rc_engine.tasks.tabletop import CONTROL_DT
        from .core import measured_q
        q = q_ref(sim, ex.ref)
        pos, R = self.target_fn(sim)
        if getattr(self, "grip_fn", None) is not None:
            self.grip = float(self.grip_fn(sim))
        p, Rq = ex.kin.fk(q)
        e_p, e_r = pos - p, (rot_err(R, Rq) if R is not None else np.zeros(3))
        dp, dr = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
        if dp < self.tol_pos and dr < self.tol_rot:
            return np.zeros(6), self.grip, True
        if (unwind := _wrist_unwind(self, ex, q, dr)) is not None:
            return unwind, self.grip, False
        max_lin = min(self.vmax * CONTROL_DT, max(0.5 * dp, min(dp, MIN_STEP)) + 1e-4)
        max_ang = min(self.wmax * CONTROL_DT, max(0.5 * dr, min(dr, MIN_ANG)) + 1e-4)
        dq = ex.kin.ik_step(q, pos, R, max_lin=max_lin, max_ang=max_ang)
        return _stall_exit(self, ex, ex.kin.limit(q, dq))


class _Skill(PhaseExpert):
    """A single-goal fixture skill as a standalone expert: its phases, then park."""

    version = VERSION
    park = True
    MAX_RECOVER = 3  # re-plans per goal: failed drops and parts lost from the hand together
    handles_slips = False  # in-leaf lost-part recovery; off: the behaviour tree re-ticks a lost part to Pick
    SLIP_DIST = 0.03  # m the part may move in the hand from where it sat when the lift began
    # Phases in which the part must be in the hand (after a good grasp, before the release).
    HELD = tuple(R + n for n in ("lift", "lifted", "turn", "turn_carry", "transit", "held_turn", "carry",
                                 "preplace", "held_preplace", "held", "lift_out")) + (P + "drop",)
    max_retries = 4  # Check jumps (re-grasp, re-topple higher); DART noise makes a second or third try common

    def __init__(self, sim, goal=None, *, park: bool = True, handles_slips: bool | None = None):
        self.goal = goal if goal is not None else sim.goals[0]
        self.park = park
        if handles_slips is not None:
            self.handles_slips = handles_slips
        self.name = self.goal.part
        self.seat = sim.env.seats[self.goal.seat]
        self.p = _part(sim, self.name)
        self._mem: dict = {}
        self.recoveries = 0
        self.s3_off = bool(_core.S3_OFF)  # (core.S3_OFF at construction: this goal keeps base timings)
        super().__init__(sim)

    def request_jump(self, label: str) -> None:
        """A Check's retry target may be missing from a plan that started with the part held (no pick
        phases): then plan again from the live state instead (bounded like Recover)."""
        if label in [ph.name for ph in self.phases]:
            return super().request_jump(label)
        self._replan = True

    def _lost(self, sim) -> str | None:
        """Why the part is no longer held (None while it is): moved > SLIP_DIST in the hand since the lift
        began ("slip"), or the fingers closed on nothing ("empty")."""
        if self.done or self.i >= len(self.phases) or self.phases[self.i].name not in self.HELD:
            self._off0 = None
            return None
        ps, Rs = _site(sim)
        off = Rs.T @ (sim.part_pose(self.name)[0] - ps)
        if getattr(self, "_off0", None) is None:
            self._off0 = off
            return None
        if float(np.linalg.norm(off - self._off0)) > self.SLIP_DIST:
            return "slip"
        if self.p.shape != "washer" and sim.obs is not None and float(sim.obs.gripper) < 0.085:
            return "empty"
        return None

    def _start_recovery(self, sim, reason: str) -> None:
        """Retreat clear (up, fingers open), let the part settle, then plan again from its live pose."""
        self._off0 = None
        p0, R0 = _site(sim)
        up = (np.array([p0[0], p0[1], max(p0[2] + 0.08, 0.28)]), R0)
        self.phases = [Move("recover:" + reason, lambda _s: up, OPEN_MAX, vmax=0.15, tol_pos=0.01, tol_rot=0.2,
                            max_steps=80),
                       Wait("recover:settle", steps=12, grip=OPEN_MAX),
                       Recover("recover:replan", grip=OPEN_MAX)]  # unless it fell into place anyway
        self.i = 0
        self.phase = self.phases[0].name
        self.phases[0].reset()

    def act(self, sim):
        if self.handles_slips and self.recoveries < self.MAX_RECOVER and (why := self._lost(sim)) is not None:
            self._start_recovery(sim, why)
        if getattr(self, "_replan", False):
            self._replan = False
            if self.recoveries < self.MAX_RECOVER:
                self.recoveries += 1
                keep = {k: self._mem[k] for k in ("tilt", "tilt_margin", "topple_try") if k in self._mem}
                self._mem.clear()
                self._mem.update(keep)
                new = self.phases_s3(sim)
                if self.park:
                    new += [Move(P + "rise", self._rise_before_park, OPEN_MAX, vmax=0.15, tol_pos=0.01,
                                 tol_rot=0.2, max_steps=80), Park("park")]
                self.phases, self.i = new, 0
                self.phase = new[0].name
                new[0].reset()
        return super().act(sim)

    def phases_s3(self, sim):
        """phases_for for a re-plan, with core.S3_OFF as it was when this goal's leaf was built."""
        prev, _core.S3_OFF = _core.S3_OFF, self.s3_off
        try:
            return self.phases_for(sim)
        finally:
            _core.S3_OFF = prev

    def rt(self, v: float, kind: str) -> float:
        """core.retime for this goal's free moves, except where a washer is placed, a bolt goes through one, or a
        small nut (M16 and under) is seated: those goals keep every timing (in the A/B each lost episodes)."""
        if self.s3_off or self.p.shape == "washer" or getattr(self.goal, "on", None) or \
                (self.p.shape == "nut" and float(self.p.across_flats) < 0.030):
            return v
        return retime(v, kind)

    def g_free_cmd(self) -> float:
        return float(getattr(self, "g_pre", getattr(self, "g_free", OPEN_MAX)))

    def held_now(self, sim) -> bool:
        """The part is touching the robot and sits between the pads (an in-hand or jammed-in-hand start)."""
        if self.name not in sim.env._contact_parts():
            return False
        m, d = sim.model, sim.data
        mid = 0.5 * (d.geom_xpos[m.geom("gripper/right_pad1").id] + d.geom_xpos[m.geom("gripper/left_pad1").id])
        return _dist_to_part(sim, self.name, mid) < 0.06

    def plan(self, sim):
        if self.goal_met(sim) and not self.held_now(sim):  # nothing to do (e.g. a jammed start that settled in)
            ph = [Wait(P + "seated", steps=1, grip=OPEN_MAX)]
        else:
            ph = self.phases_for(sim)
        if self.park:
            ph += [Move(P + "rise", self._rise_before_park, OPEN_MAX, vmax=0.15, tol_pos=0.01, tol_rot=0.2,
                        max_steps=80), Park("park")]
        return ph

    def _rise_before_park(self, sim):
        """Straight up to 30 cm before the joint move to park (which would sweep low past the block)."""
        if "rise" not in self._mem:
            p, R = _site(sim)
            self._mem["rise"] = (np.array([p[0], p[1], max(p[2], 0.30)]), R)
        return self._mem["rise"]

    def _square_spot(self, sim, Rt, rise: float = 0.08, z_min: float = 0.34) -> np.ndarray:
        """Where the hand turns to Rt: here, raised by `rise` (to z_min at least), where the turned wrist keeps
        >= 3.5 cm inside the safety box and off its singularity; else pulled toward the arm's comfortable zone
        in 4 cm steps (a start at the box's edge left 1.6 cm), the best of those."""
        p, _R = _site(sim)
        home = np.array([0.50, -0.10])
        d = float(np.linalg.norm(home - p[:2]))
        best, best_m = None, -np.inf
        for f in np.linspace(0.0, 1.0, 6):
            xy = p[:2] + f * (home - p[:2]) * min(1.0, 0.20 / max(1e-6, d))
            t = np.array([xy[0], xy[1], max(p[2] + rise, z_min)])
            q, ok = self.kin.solve_ik(q_ref(sim, self.ref), t, Rt, iters=150)
            m = self.kin.box_margin(q) if ok else -1.0
            m = m if abs(math.sin(q[4])) >= 0.3 else min(m, 0.0)
            if m > best_m + 1e-4:
                best, best_m = t, m
            if m >= 0.035:
                break
        return best

    def _square(self, sim, first_fn, grip):
        """[] when the hand is near top-down; otherwise one move that turns it, where it is (raised to at
        least 26 cm), to the orientation of the plan's first move. After a place with a horizontal approach
        the wrist sits in front of the hand: turning while travelling out to a far part swings it past the
        safety box's front plane, and the step guards freeze the move (tg031 spread seed 7103)."""
        _p, Rs = _site(sim)
        out = []
        if Rs[2, 2] > -0.8:
            def target(s):
                if "square" not in self._mem:  # up 8 cm (to 34 cm at least) as it turns: the fingers sweep
                    self._mem["square"] = self._square_spot(s, first_fn(s)[1])  # clear of a bolt left in its hole
                return self._mem["square"], first_fn(s)[1]
            sq = Move(R + "square", target, grip, vmax=0.15, tol_pos=0.02, tol_rot=0.15, max_steps=150)
            if SIM_FAST_TURN:  # (the wrist-bound turn back from a horizontal approach, rising 8 cm, the hand slow)
                sq.wmax, sq.fast_turn = SIM_SQUARE_W, True
            out.append(sq)

        def over(s):
            """Above the first target at a height whose fingertips clear the block (24 cm over its top),
            when the first move would end low and its straight path passes within 6 cm of the block; else
            where the hand is (the move ends at once)."""
            if "over" not in self._mem:
                p, Rn = _site(s)
                t, Rt = first_fn(s)
                hi = self.seat.top_z + 0.24
                near = any(self.seat.pose.distance(p[:2] + f * (t[:2] - p[:2])) < 0.06 for f in np.linspace(0, 1, 11))
                far = float(np.linalg.norm(t[:2] - p[:2])) > 0.04
                self._mem["over"] = ((np.array([t[0], t[1], max(p[2], hi)]), Rt) if (t[2] < hi and near and far)
                                     else (p.copy(), Rn))
            return self._mem["over"]
        out.append(Move(R + "over", over, grip, vmax=self.rt(FAST, "transit"), tol_pos=0.01, tol_rot=0.08, max_steps=200))
        return out

    def phases_for(self, sim):  # pragma: no cover
        raise NotImplementedError

    def goal_met(self, sim) -> bool:
        for g in sim.evaluate().goals:
            if g.goal.part == self.goal.part and g.goal.seat == self.goal.seat:
                return bool(g.pose_ok)
        return False


# ------------------------------------------------------------------ nut into hex pocket

class SeatNut(_Skill):
    """A lying nut, picked top-down across two flats, lowered flat into its hex pocket with the flats
    aligned (yaw = the pocket's flat normal mod 60 deg), released just above the floor."""

    def phases_for(self, sim):
        af, t = self.p.across_flats, self.p.thickness
        self.g_pre = open_cmd(af)
        fast, slow = self.rt(FAST, "transit"), 0.08
        held = self.held_now(sim)
        topple = []
        if not self._flat(sim) and not held and self._edge_mode(sim):
            return self._square(sim, self._edge_hover, open_cmd(self._edge_width(sim))) + self._edge_phases(sim)
        if not self._flat(sim) and not held:
            topple = [
                Move(R + "topple_above", self._topple_above, CLOSED, vmax=fast, tol_pos=0.006, tol_rot=0.05, max_steps=200),
                Move(R + "topple_down", self._topple_down, CLOSED, vmax=slow, tol_pos=0.004, tol_rot=0.05, max_steps=100),
                Move(R + "topple_push", self._topple_push, CLOSED, vmax=0.06, tol_pos=0.004, tol_rot=0.05, max_steps=100),
                Move(R + "topple_up", self._topple_up, CLOSED, vmax=self.rt(0.15, "up"), tol_pos=0.01, tol_rot=0.1, max_steps=80),
                Wait(R + "topple_settle", steps=2, grip=CLOSED),
                Check(R + "toppled", self._toppled, on_fail=R + "topple_above", grip=CLOSED),
            ]
        pick = [] if held else [
            Move(R + "hover", self._hover, self.g_pre, vmax=fast, tol_pos=0.006, tol_rot=0.04, max_steps=200),
            Move(R + "descend", self._grasp, self.g_pre, vmax=slow, tol_pos=0.003, tol_rot=0.03, max_steps=120),
            GripRamp(R + "close", CLOSED, steps=8),
            Move(R + "lift", self._lift, CLOSED, vmax=self.rt(0.15, "lift"), tol_pos=0.01, tol_rot=0.08, max_steps=120),
            Check(R + "lifted", self._lifted, on_fail=R + "hover", grip=CLOSED),
        ]
        if held and self._in_entry(sim):  # already partly in the pocket's entry: the drop goes on from here
            return [
                Move(P + "drop", self._drop, CLOSED, vmax=0.04, tol_pos=0.0015, tol_rot=0.03, max_steps=100),
                GripRamp(P + "release", self.g_pre, steps=5),
                Wait(P + "settle", steps=2, grip=self.g_pre),
                Recover(P + "recover"),
                Move(P + "retreat", self._retreat, self.g_pre, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=100),
            ]
        first = (self._topple_above if topple else self._hover) if not held else None
        sq = self._square(sim, first, CLOSED if topple else self.g_pre) if first is not None else []
        carry = Move(R + "carry", self._carry, CLOSED, vmax=FAST, tol_pos=0.006, tol_rot=0.03, max_steps=250)
        carry.fuse = False  # (core.SIM_FUSE: the carry onto the pocket starts from rest, as without fusion)
        return sq + topple + pick + [
            # the carry onto the pocket keeps its speed (the nut's seat; S3 retimes only the moves before it)
            carry,
            Move(R + "preplace", self._preplace, CLOSED, vmax=0.05, tol_pos=0.0015, tol_rot=0.02, max_steps=80),
            Move(P + "drop", self._drop, CLOSED, vmax=0.04, tol_pos=0.0015, tol_rot=0.03, max_steps=100),
            GripRamp(P + "release", self.g_pre, steps=5),
            Wait(P + "settle", steps=2, grip=self.g_pre),
            Recover(P + "recover"),
            Move(P + "retreat", self._retreat, self.g_pre, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=100),
        ]

    def _flat(self, sim) -> bool:
        _pos, R = sim.part_pose(self.name)
        return abs(R[2, 2]) > 0.9

    def _in_entry(self, sim) -> bool:
        """The held nut flat, within 4 mm of the pocket's axis, its bottom under the pre-place height and
        over the floor, its flats within the pocket's fit (a near-place start; a jammed nut on the rim is
        turned past the fit)."""
        from rc_engine.tasks.fixture import hex_fit_yaw
        pos, R = sim.part_pose(self.name)
        err = (math.atan2(R[1, 0], R[0, 0]) - self.seat.flat_normal_yaw) % (math.pi / 3)
        bottom = float(pos[2]) - 0.5 * self.p.thickness
        return (abs(R[2, 2]) > math.cos(math.radians(4.0))
                and float(np.linalg.norm(pos[:2] - np.asarray(self.seat.xy))) < 0.004
                and self.seat.floor_z < bottom < self.seat.top_z + HOVER - 0.005
                and min(err, math.pi / 3 - err) <= hex_fit_yaw(self.p.across_flats, self.seat.across_flats))

    def _topple_room(self, sim):
        """(n, room): the standing nut's horizontal axis signed away from the fixture, and room(nn), the
        clearance of the closed fingers' start spot behind the nut (T/2 + 3 cm back along nn) from the block
        and the other parts (negative: the descent there is blocked, e.g. next to the block's face)."""
        pos, R = sim.part_pose(self.name)
        n = R[:, 2].copy()
        n[2] = 0.0
        n /= max(1e-6, np.linalg.norm(n))
        away = pos[:2] - np.array((self.seat.pose.x, self.seat.pose.y))
        if n[:2] @ away < 0:
            n = -n

        def room(nn):
            st = pos[:2] - nn[:2] * (0.5 * self.p.thickness + 0.03)
            others = [o for o in sim.env._parts if o != self.name and sim.part_pose(o)[0][2] < 0.3]
            return min([self.seat.pose.distance(st) - 0.025] +
                       [float(np.linalg.norm(sim.part_pose(o)[0][:2] - st)) - _part(sim, o).footprint - 0.015
                        for o in others])
        return n, room

    def _edge_mode(self, sim) -> bool:
        """No clear push side for a topple (the fingers' start on the side away from the fixture is blocked,
        by the block's face or another part), or two topples failed: grip the nut across its corners and
        turn it flat in the hand instead."""
        if self._mem.get("topple_try", 0) >= 2:
            return True
        n, room = self._topple_room(sim)
        return room(n) < 0.0

    def _topple_dir(self, sim):
        """Push direction: along the standing nut's axis, the sign that moves it away from the fixture."""
        if "tdir" not in self._mem:
            n, room = self._topple_room(sim)
            if room(n) < 0.0 <= room(-n):
                n = -n
            if self._mem.get("topple_try", 0) % 2 == 1:  # the last push did not tip it (or was blocked):
                n = -n                                     # push from the other face this time
            self._mem["tdir"] = n
        return self._mem["tdir"]

    def _topple_site(self, sim, s_along: float, tip_z: float):
        pos, _R = sim.part_pose(self.name)
        n = self._topple_dir(sim)
        c = self._mem.setdefault("tc", pos.copy())
        p = c + n * s_along
        z = tip_z + _PADZ[0] + PAD_HALF_LEN
        target = np.array([p[0], p[1], z])
        if "tyaw" not in self._mem:  # the closed fingers push alike either way round; pick the one whose
            # wrist keeps the most safety-box room (far out on the table, one way puts the wrist on the
            # front plane and the step guards freeze the push)
            y0 = math.atan2(n[1], n[0])
            q0 = q_ref(sim, self.ref)
            best, best_m = y0, -np.inf
            for y in (y0, y0 + math.pi):
                q, ok = self.kin.solve_ik(q0, target, down_R(y), iters=200)
                m = self.kin.box_margin(q) if ok and hasattr(self.kin, "box_margin") else -1.0
                if m > best_m + 0.005:
                    best, best_m = y, m
            self._mem["tyaw"] = best
        return target, down_R(self._mem["tyaw"])

    def _topple_above(self, sim):
        self._mem.pop("tc", None) if self.phases[self.i].t == 0 else None
        return self._topple_site(sim, -(0.5 * self.p.thickness + 0.03), self.p.across_flats + 0.03)

    # Push height (fingertips) as a fraction of the standing nut's height; a retry (the nut slid instead of
    # tipping, as DART noise makes likely) pushes higher and further.
    def _push_frac(self) -> float:
        return (0.62, 0.78, 0.9)[min(self._mem.get("topple_try", 0), 2)]

    def _push_past(self) -> float:
        return 0.012 if self._mem.get("topple_try", 0) == 0 else 0.022

    def _topple_down(self, sim):
        return self._topple_site(sim, -(0.5 * self.p.thickness + 0.03), self._push_frac() * self.p.across_flats)

    def _topple_push(self, sim):
        return self._topple_site(sim, 0.5 * self.p.thickness + self._push_past(), self._push_frac() * self.p.across_flats)

    def _topple_up(self, sim):
        return self._topple_site(sim, 0.5 * self.p.thickness + self._push_past(), self.p.across_flats + 0.05)

    def _toppled(self, sim) -> bool:
        ok = self._flat(sim)
        if not ok:
            self._mem.pop("tdir", None)
            self._mem.pop("tc", None)
            self._mem.pop("tyaw", None)
            self._mem["topple_try"] = self._mem.get("topple_try", 0) + 1
            if self._mem["topple_try"] >= 2:
                self._replan = True  # act() plans again from the live pose: the edge grip
        return ok

    # ---- a nut on edge with no clear push side: grip across the corners, turn it flat in the hand
    # Top-down grip across the two corners that are horizontal (fingers across the nut, its axis along the
    # site's x), the pads raised along that axis so that, after a 90 deg turn about the finger axis high
    # over the table, they hold the nut's upper 60 % (pad lower edge 0.4 T over the nut's bottom face) and the
    # wrist camera is on top. The nut is then carried flat, approach horizontal, at the heading (one of the
    # pocket's six) whose gripper body and links clear the block, and released 2 mm over the block top.
    EDGE_RAISE = 0.4
    EDGE_RELEASE = 0.002  # nut bottom over the block top at the release (the finger links ~5 mm over it)

    def _edge_geom(self, sim):
        """(centre, finger axis f (horizontal, across the nut), width along f, lowest z) of a standing nut."""
        pos, R = sim.part_pose(self.name)
        n = R[:, 2].copy()
        n[2] = 0.0
        n /= max(1e-6, np.linalg.norm(n))
        f = np.array([-n[1], n[0], 0.0])
        rc = 0.5 * self.p.across_flats / math.cos(math.pi / 6)
        cs = [rc * (math.cos(a) * R[:, 0] + math.sin(a) * R[:, 1])
              for a in (math.pi / 6 + k * math.pi / 3 for k in range(6))]
        width = 2.0 * max(abs(float(c @ f)) for c in cs)
        low = float(pos[2]) + min(float(c[2]) for c in cs) - 0.5 * self.p.thickness * abs(float(R[2, 2]))
        return pos, f, width, low

    def _edge_width(self, sim) -> float:
        return self._edge_geom(sim)[2]

    def _cam_sign(self, sim) -> float:
        """Side (sign along the site's x) of the wrist camera."""
        if "cam_sign" not in self._mem:
            ps, Rs = _site(sim)
            c = sim.data.geom_xpos[sim.model.geom("wrist_camera_collision").id]
            self._mem["cam_sign"] = 1.0 if float((Rs.T @ (c - ps))[0]) >= 0 else -1.0
        return self._mem["cam_sign"]

    def _edge_h(self) -> float:
        """Pad centre over the nut centre (after the turn) along the nut's axis."""
        return PAD_HALF_W - 0.5 * self.p.thickness + self.EDGE_RAISE * self.p.thickness

    def _edge_pick(self, sim):
        """(pad centre, finger yaw) of the edge grip; of the two finger yaws, the one whose pads (and the pad
        overhang past the nut's face, on the side that turns up) keep the most room from the fixture."""
        pos, f, width, _low = self._edge_geom(sim)
        if "eyaw" not in self._mem:
            best = None
            for y in (math.atan2(f[1], f[0]), math.atan2(f[1], f[0]) + math.pi):
                x = np.array([-math.sin(y), math.cos(y), 0.0])  # down_R(y)'s site x
                up = self._cam_sign(sim) * x  # turns to +z (camera on top)
                c = pos + up * self._edge_h()
                far = c + up * PAD_HALF_W
                m = min(self.seat.pose.distance(far[:2]),
                        finger_clearance(sim, self.name, c, y, 0.5 * width + 0.014 + 0.0075))
                if best is None or m > best[0] + 1e-4:
                    best = (m, y)
            self._mem["eyaw"] = best[1]
            self._mem["gyaw"] = best[1]
        y = self._mem["eyaw"]
        up = self._cam_sign(sim) * np.array([-math.sin(y), math.cos(y), 0.0])
        return pos + up * self._edge_h(), y

    def _edge_site_z(self, sim) -> float:
        _pos, _f, width, low = self._edge_geom(sim)
        return low + TIP_CLEAR + pad_depth(width) + PAD_HALF_LEN

    def _edge_hover(self, sim):
        c, y = self._edge_pick(sim)
        return np.array([c[0], c[1], self._edge_site_z(sim) + 0.08]), down_R(y)

    def _edge_grasp(self, sim):
        c, y = self._edge_pick(sim)
        return np.array([c[0], c[1], self._edge_site_z(sim)]), down_R(y)

    def _edge_lifted(self, sim) -> bool:
        self._mem.pop("lift", None)
        ok = self.held_now(sim) and sim.part_pose(self.name)[0][2] > 0.06
        if not ok:
            for k in ("eyaw", "gyaw", "ek"):
                self._mem.pop(k, None)
        return ok

    def _edge_R(self, Rh, k: int) -> np.ndarray:
        """Site rotation that holds the nut (in-hand rotation Rh) flat, flats at the pocket's flat normal +
        k 60 deg, the camera side of the hand up."""
        up = (1.0 if Rh[0, 2] >= 0 else -1.0) * self._mem.get("cam_sign", -1.0)
        F = np.eye(3) if up > 0 else np.diag([1.0, -1.0, -1.0])
        return _rz(self.seat.flat_normal_yaw + k * math.pi / 3) @ F @ Rh.T

    def _edge_heading(self, sim, Rh, off) -> int:
        """Of the six headings, the one whose release pose (IK) keeps every robot collider but the pads
        >= 3 mm off the fixture, the camera >= 7 cm off, the wrist off its singularity, and the most box room."""
        import mujoco
        from rc_engine.tasks.fixture import is_fixture_geom
        m = sim.model
        d2 = mujoco.MjData(m)
        d2.qpos[:] = sim.data.qpos
        fx = [i for i in range(m.ngeom) if is_fixture_geom(m, i) and m.geom_contype[i] != 0]
        rob = [i for i in range(m.ngeom) if sim.env._robot_geom[i] and (m.geom_contype[i] or m.geom_conaffinity[i])
               and "pad" not in m.geom(i).name]
        cam = m.geom("wrist_camera_collision").id
        nut = np.array([self.seat.xy[0], self.seat.xy[1],
                        self.seat.top_z + self.EDGE_RELEASE + 0.5 * self.p.thickness])
        q0 = q_ref(sim, self.ref)
        best, best_k = -np.inf, 0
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
                best, best_k = score, k
        self._mem["edge_score"] = best
        return best_k

    def _edge_target(self, sim, nut_c):
        ps, Rs = _site(sim)
        pn, Rn = sim.part_pose(self.name)
        Rh = Rs.T @ Rn
        off = Rs.T @ (pn - ps)
        if "ek" not in self._mem:
            self._cam_sign(sim)
            self._mem["ek"] = self._edge_heading(sim, Rh, off)
        Rt = self._edge_R(Rh, self._mem["ek"])
        return np.asarray(nut_c, float) - Rt @ off, Rt

    def _edge_turn(self, sim):
        """The 90 deg turn about the finger axis (and the heading for the pocket), the nut kept where it is,
        at least 25 cm over the table."""
        if "turn_c" not in self._mem:
            pn, _R = sim.part_pose(self.name)
            self._mem["turn_c"] = np.array([pn[0], pn[1], max(pn[2], 0.25)])
        return self._edge_target(sim, self._mem["turn_c"])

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
        fast, slow = self.rt(FAST, "transit"), 0.08
        return [
            Move(R + "edge_hover", self._edge_hover, g, vmax=fast, tol_pos=0.006, tol_rot=0.04, max_steps=200),
            Move(R + "edge_descend", self._edge_grasp, g, vmax=slow, tol_pos=0.003, tol_rot=0.03, max_steps=120),
            GripRamp(R + "edge_close", CLOSED, steps=8),
            Move(R + "lift", self._lift, CLOSED, vmax=self.rt(0.15, "lift"), tol_pos=0.01, tol_rot=0.08, max_steps=120),
            Check(R + "lifted", self._edge_lifted, on_fail=R + "edge_hover", grip=CLOSED),
            Move(R + "turn", self._edge_turn, CLOSED, vmax=0.12, tol_pos=0.01, tol_rot=0.05, max_steps=200),
            Move(R + "carry", self._edge_carry, CLOSED, vmax=FAST, tol_pos=0.006, tol_rot=0.03, max_steps=250),
            Move(R + "preplace", self._edge_preplace, CLOSED, vmax=0.05, tol_pos=0.0015, tol_rot=0.02, max_steps=80),
            Move(P + "drop", self._edge_drop, CLOSED, vmax=0.04, tol_pos=0.0015, tol_rot=0.03, max_steps=100),
            GripRamp(P + "release", g, steps=5),
            Wait(P + "settle", steps=2, grip=g),
            Recover(P + "recover"),
            Move(P + "retreat", self._retreat, g, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=100),
        ]

    def _flat_yaw(self, R) -> float:
        return math.atan2(R[1, 0], R[0, 0])

    def _grasp_yaw(self, ex, sim) -> float:
        """Across a pair of flats, the pads clear of the fixture and the other parts (a nut next to the
        block's face otherwise gets a pad on the block), nearest the current finger heading."""
        pos, R = sim.part_pose(self.name)
        psi = self._flat_yaw(R)
        ref = self._mem.get("gyaw", _finger_yaw_now(ex, sim))
        half = 0.5 * self.p.across_flats + 0.014 + 0.0075
        y = clear_grasp_yaw(sim, self.name, pos, [psi + k * math.pi / 3 for k in range(6)], ref, half)
        self._mem["gyaw"] = y
        return y

    def _grasp_site_z(self, nut_bottom: float) -> float:
        tip_z = max(nut_bottom + TIP_CLEAR, nut_bottom + 0.4 * self.p.thickness)
        return tip_z + pad_depth(self.p.across_flats) + PAD_HALF_LEN

    def _hover(self, sim):
        pos, _R = sim.part_pose(self.name)
        z = self._grasp_site_z(pos[2] - 0.5 * self.p.thickness) + 0.08
        return np.array([pos[0], pos[1], z]), down_R(self._grasp_yaw(self, sim))

    def _grasp(self, sim):
        pos, _R = sim.part_pose(self.name)
        z = self._grasp_site_z(pos[2] - 0.5 * self.p.thickness)
        return np.array([pos[0], pos[1], z]), down_R(self._grasp_yaw(self, sim))

    def _lift(self, sim):
        if "lift" not in self._mem:
            p, R = _site(sim)
            self._mem["lift"] = (np.array([p[0], p[1], max(p[2] + 0.10, 0.30)]), down_R(self._mem.get("gyaw", 0.0)))
        return self._mem["lift"]

    def _lifted(self, sim) -> bool:
        self._mem.pop("lift", None)
        pos, _R = sim.part_pose(self.name)
        ok = pos[2] - 0.5 * self.p.thickness > 0.04
        if not ok:
            self._mem.pop("gyaw", None)
        return ok

    def _place_target(self, sim, nut_z: float):
        """Site pose that puts the held nut's centre at (seat xy, nut_z), flats aligned, with the fingers at
        one fixed heading in the pocket's frame (opening along its flat normal), whatever the grasp."""
        ps, Rs = _site(sim)
        pn, Rn = sim.part_pose(self.name)
        yaw_now = math.atan2(Rs[1, 1], Rs[0, 1])
        # the nut's flat normal relative to the finger axis (a few degrees of slip in the hand), mod 60
        eps = (self._flat_yaw(Rn) - yaw_now + math.pi / 6) % (math.pi / 3) - math.pi / 6
        yaw_t = self.seat.flat_normal_yaw - eps
        R_t = down_R(yaw_t)
        off = _rz(wrap(yaw_t - yaw_now)) @ (pn - ps)
        target_n = np.array([self.seat.xy[0], self.seat.xy[1], nut_z])
        return target_n - off, R_t

    def _carry(self, sim):
        return self._place_target(sim, self.seat.top_z + 0.5 * self.p.thickness + HOVER + 0.03)

    def _preplace(self, sim):
        return self._place_target(sim, self.seat.top_z + 0.5 * self.p.thickness + HOVER)

    def _drop(self, sim):
        pn, _Rn = sim.part_pose(self.name)
        ps, _Rs = _site(sim)
        want = self.seat.floor_z + 0.5 * self.p.thickness + 0.001
        # Keep the fingertips over the block top: the site may come down only by the pad's height over it.
        room = _pad_low_z(sim) - (self.seat.top_z + TOP_CLEAR)
        nut_z = max(want, pn[2] - room)
        return self._place_target(sim, nut_z)

    def _retreat(self, sim):
        if "retreat" not in self._mem:
            p, R = _site(sim)
            self._mem["retreat"] = (np.array([p[0], p[1], p[2] + 0.10]), R)
        return self._mem["retreat"]


# ------------------------------------------------------------------ bolt into bore

# Height of the bolt's seat at which InsertBolt releases it (m). 0.001: held almost to its seat, so it keeps the in-hand
# tilt; a few mm lets it drop the rest and seat itself in the bore's mouth chamfer.
BOLT_RELEASE_ABOVE = 0.001


# The grasp descent's tolerance. A head gripped off the pads' centre is pushed by the first pad to touch it, and the
# bolt turns about its shank's contact with the table (2-4 deg on an M16, which tilts it as much in the bore).
GRASP_TOL_POS = 0.001
GRASP_TOL_ROT = 0.015


class InsertBolt(_Skill):
    """A lying bolt, gripped top-down across its head (the pads' edge at the bearing face, so the shank
    can go all the way into the bore), turned head-up with a horizontal approach, lowered into its bore
    until the pads are just over the block top, and released a few mm above its seat."""

    # The pre-place approach heading, off the fixture's local +x (from over the tray toward the block),
    # negative toward the robot: keeps the UR wrist clear of its wrist_2 = 0 singularity (tool axis
    # along wrist_1's, which a heading straight across the arm's plane gives). Past ~35 deg the gripper
    # body would reach over the block's front face.
    APPROACH_TILT = math.radians(-25.0)

    def phases_for(self, sim):
        self.width = self.p.across_flats  # the head's collider is a cylinder across its flats
        self.g_pre = open_cmd(self.width, margin=0.016)
        fast, slow = FAST, 0.08
        push, regrasp = [], []
        start = "held" if self.held_now(sim) else self._start(sim)
        if start in ("held", "head_up"):
            return self._upright_phases(sim, held=start == "held")
        if start == "leaning":
            # Table regrasp: pick it off the face, stand it on its head at the fixed staging spot next to the
            # fixture (reorient.Reorient's stand-up), then push it over and take the canonical head grip.
            from .reorient import Canon, Reorient
            rg = Reorient(self, sim, self.name, Canon("bolt_head_down"), lambda _s: (np.zeros(3), 0.0),
                          prefix="lean:")
            # Staging spot: the core's (13 cm out from the lean face). `_stage_xy` (next to the target hole)
            # brought the wrist camera within 0-4 cm of the block during the stand-up (tray side) or failed
            # the push-over (robot side); use it once the stand-up picks a camera-clear wrist yaw.
            regrasp = rg.pick.phases() + rg._stand_up_phases()
        if start != "lying":
            sf = SIM_FAST_TURN
            push = [
                Move(R + "push_turn", self._push_turn_spot, CLOSED, vmax=SIM_PUSH_TURN_V if sf else 0.1, tol_pos=0.02,
                     tol_rot=0.12, max_steps=120),
                Move(R + "push_above", self._push_above, CLOSED, vmax=fast, tol_pos=0.006, tol_rot=0.05, max_steps=200),
                Move(R + "push_down", self._push_down, CLOSED, vmax=SIM_PUSH_DOWN_V if sf else slow, tol_pos=0.004,
                     tol_rot=0.05, max_steps=100),
                Move(R + "push", self._push, CLOSED, vmax=0.08, tol_pos=0.004, tol_rot=0.05, max_steps=100),
                Move(R + "push_up", self._push_up, CLOSED, vmax=SIM_PUSH_UP_V if sf else 0.15, tol_pos=0.01,
                     tol_rot=0.1, max_steps=80),
                Wait(R + "push_settle", steps=2, grip=CLOSED),
                Check(R + "pushed_over", self._pushed, on_fail=R + "push_turn", grip=CLOSED),
            ]
        sq = [] if regrasp else self._square(sim, self._push_above if push else self._hover,
                                             CLOSED if push else self.g_pre)
        return sq + regrasp + push + [
            # the hover over the bolt and its lift keep their speeds: the head grip they lead to sets the bolt's tilt
            # in the bore (rc_eval: bnf Q -0.06, ins Q -0.02 with them retimed)
            Move(R + "hover", self._hover, self.g_pre, vmax=fast, tol_pos=0.006, tol_rot=0.04, max_steps=200),
            Move(R + "descend", self._grasp, self.g_pre, vmax=slow, tol_pos=GRASP_TOL_POS, tol_rot=GRASP_TOL_ROT,
                 max_steps=120),
            GripRamp(R + "close", CLOSED, steps=8),
            Move(R + "lift", self._lift, CLOSED, vmax=0.15, tol_pos=0.01, tol_rot=0.08, max_steps=120),
            Check(R + "lifted", self._lifted, on_fail=R + "hover", grip=CLOSED),
            *self._turn_phases(fast),
            Check(R + "held_turn", self._held, on_fail=R + "hover", grip=CLOSED),
            # the carry onto the bore keeps its speed (the bolt hangs from its head grip into the pre-place)
            Move(R + "carry", self._carry, CLOSED, vmax=fast, tol_pos=0.006, tol_rot=0.03, max_steps=250),
            Move(R + "preplace", self._preplace, CLOSED, vmax=0.05, tol_pos=0.0015, tol_rot=0.02, max_steps=100),
            Check(R + "held_preplace", self._held, on_fail=R + "hover", grip=CLOSED),
        ] + self._place_phases()

    def _place_phases(self):
        return [
            Move(P + "drop", self._drop, CLOSED, vmax=0.04, tol_pos=0.0015, tol_rot=0.03, max_steps=120),
            GripRamp(P + "release", self.g_pre, steps=5),
            Wait(P + "settle", steps=2, grip=self.g_pre),
            Move(P + "backoff", self._backoff, self.g_pre, vmax=0.1, tol_pos=0.006, tol_rot=0.1, max_steps=100),
            Recover(P + "recover"),
            Move(P + "retreat", self._retreat, self.g_pre, vmax=0.15, tol_pos=0.01, tol_rot=0.1, max_steps=100),
        ]

    def _upright_phases(self, sim, held: bool):
        """A bolt already head-up (stuck in its hole, standing on its tip, or held): gripped from the side
        at the canonical in-hand pose (unless it is held already), lifted straight to the pre-place pose."""
        self.width = self.p.across_flats
        self.g_pre = open_cmd(self.width, margin=0.016)
        if held and self._in_entry(sim):  # already partly in the bore's entry: the drop goes on from here
            return self._place_phases()
        side = [] if held else [
            Move(R + "side_back", lambda s: self._side_pose(s, 0.08), self.g_pre, vmax=self.rt(0.3, "transit"), tol_pos=0.005,
                 tol_rot=0.04, max_steps=250),
            Move(R + "side_in", lambda s: self._side_pose(s, 0.0), self.g_pre, vmax=0.05, tol_pos=0.002,
                 tol_rot=0.03, max_steps=120),
            GripRamp(R + "side_close", CLOSED, steps=8),
            Recover(R + "side_held", ok_fn=self._held, grip=CLOSED),
        ]
        return side + [
            Move(R + "lift_out", self._lift_out, CLOSED, vmax=0.04, tol_pos=0.004, tol_rot=0.05, max_steps=150),
            Move(R + "carry", self._carry, CLOSED, vmax=0.3, tol_pos=0.006, tol_rot=0.03, max_steps=250),
            Move(R + "preplace", self._preplace, CLOSED, vmax=0.05, tol_pos=0.0015, tol_rot=0.02, max_steps=100),
            Check(R + "held_preplace", self._held, on_fail=R + "side_back" if not held else R + "preplace",
                  grip=CLOSED),
        ] + self._place_phases()

    def _in_entry(self, sim) -> bool:
        """The held bolt's tip within 3 mm of the bore's axis, between (chamfer + 3 mm) under the mouth and
        the pre-place height, tilted under 4 deg (a near-place start; not a jammed one, which is deeper)."""
        pts = sim.env.bolt_points(self.name)
        tip = pts["tip"]
        return (float(np.linalg.norm(tip[:2] - np.asarray(self.seat.xy))) < 0.003
                and self.seat.top_z - self.seat.chamfer - 0.003 <= float(tip[2]) < self.seat.top_z + HOVER - 0.005
                and float(pts["axis"][2]) > math.cos(math.radians(4.0)))

    def _lift_out(self, sim):
        """Straight up out of the hole to the pre-place height (stuck in it), or up 15 cm where it stands."""
        if "lift_out" not in self._mem:
            ps, Rs, a_h, tip_h, _g = self._in_hand(sim)
            tip = sim.env.bolt_points(self.name)["tip"]
            R_t = self._target_R(sim, a_h)
            if float(np.linalg.norm(tip[:2] - np.asarray(self.seat.xy))) < 0.06:
                t = np.array([self.seat.xy[0], self.seat.xy[1], max(self.seat.top_z + HOVER, tip[2])])
            else:
                t = np.array([tip[0], tip[1], max(tip[2] + 0.15, 0.25)])
            self._mem["lift_out"] = (t, R_t, tip_h)
        t, R_t, _tip_h0 = self._mem["lift_out"]
        _ps, _Rs, _a, tip_h, _g = self._in_hand(sim)
        return t - R_t @ tip_h, R_t

    def _side_pose(self, sim, back: float):
        """The canonical head grip for an upright bolt (live): approach along the fixed heading (or the one
        the safety box needs), the head along the site's -x, the pads' lower edge over the block top."""
        if "tilt" not in self._mem:
            self._choose_tilt(sim, *self._canonical_in_hand())
        pts = sim.env.bolt_points(self.name)
        a = pts["axis"] / np.linalg.norm(pts["axis"])
        d = self._approach_dir(self._mem.get("tilt", self.APPROACH_TILT))
        z = d - (d @ a) * a
        z /= np.linalg.norm(z)
        x = -a
        Rt = np.column_stack([x, np.cross(z, x), z])
        g = pts["centre"] + a * self._grasp_x()
        near = float(np.linalg.norm(np.asarray(pts["tip"][:2]) - np.asarray(self.seat.xy))) < 0.06
        floor = (self.seat.top_z if near else TABLE_Z) + TOP_CLEAR
        low = g[2] - PAD_HALF_W * abs(a[2])
        if low < floor:  # slide the grip up the head, keeping 4 mm of pad on it
            g = g + a * min(floor - low, 0.5 * self.p.head_height + PAD_HALF_W - 0.004) / max(0.3, abs(a[2]))
        pos = g - Rt @ np.array([0.0, 0.0, pad_depth(self.width)]) - back * z
        return pos, Rt

    # push a standing (head down) or leaning bolt over, so it lies
    def _lying(self, sim) -> bool:
        _pos, R = sim.part_pose(self.name)
        return abs(R[2, 0]) < 0.3

    def _stage_xy(self, sim) -> np.ndarray:
        """Where a leaning bolt is stood up again: beyond the tray (the fixture's -x side, the side the
        insertion approaches from), level with the target hole (fixture local y), 6.5 cm out plus the head's
        radius; the free candidate nearest that point."""
        env, pose = sim.env, self.seat.pose
        _hx, hy = pose.to_local(self.seat.xy)
        r = 0.5 * self.p.across_flats
        from rc_engine.tasks.fixture import HALF_FOOTPRINT
        nominal = np.array(pose.to_world((-(HALF_FOOTPRINT[0] + 0.065 + r), hy)))
        others = [n for n in env._parts if n != self.name and
                  (n in {tp.name for tp in env.task.parts} or n in env.active_clutter)]
        best, best_d = nominal, math.inf
        for dx in np.arange(-0.10, 0.101, 0.02):
            for dy in np.arange(-0.10, 0.101, 0.02):
                q = nominal + np.array([dx, dy])
                if not (0.30 <= q[0] <= 0.95 and math.hypot(*q) <= 0.85) or pose.distance(q) < r + 0.05:
                    continue
                clear = min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - q)) - _part(sim, n).footprint
                             for n in others), default=1.0)
                if clear < r + 0.05:
                    continue
                d = float(np.linalg.norm(q - nominal))
                if d < best_d:
                    best, best_d = q, d
        return best

    def _start(self, sim) -> str:
        """lying | standing (on its head) | head_up (within 20 deg of upright) | leaning (any other tilt, head
        up or down: against the block, or caught on a hole's mouth); a leaning bolt goes through the table
        regrasp, since a side approach knocks a steeply tilted one over."""
        _pos, R = sim.part_pose(self.name)
        z = float(R[2, 0])
        if abs(z) < 0.3:
            return "lying"
        if z > 0.94:  # head up: the side grip only in or on its hole; elsewhere the wrist would go near the table
            tip = sim.env.bolt_points(self.name)["tip"]
            near = float(np.linalg.norm(tip[:2] - np.asarray(self.seat.xy))) < 0.06 and tip[2] > self.seat.top_z - 0.06
            return "head_up" if near else "standing"
        return "standing" if z < -0.95 else "leaning"

    def _push_plan(self, sim):
        """(base point, push direction): the bolt's head on the table, pushed away from the fixture; a
        leaning bolt is pushed along the face it leans on."""
        if "push" not in self._mem:
            pts = sim.env.bolt_points(self.name)
            head_down = pts["head"][2] < pts["tip"][2]
            self._mem["push_head_down"] = bool(head_down)
            base = (pts["head"] if head_down else pts["tip"]).copy()  # the end on the table
            up = -pts["axis"] if head_down else pts["axis"]
            fx = np.array([self.seat.pose.x, self.seat.pose.y])
            away = base[:2] - fx
            away /= max(1e-6, np.linalg.norm(away))
            lean = np.array([up[0], up[1]])
            if np.linalg.norm(lean) > 0.25:  # leaning: push along the face
                w = lean / np.linalg.norm(lean)
                n2 = np.array([-w[1], w[0]])
                if n2[0] > 0:
                    n2 = -n2  # toward the robot side ...
                # ... unless the other way along the face is clear too and needs a smaller wrist turn for the
                # push and the grasp after it (a half turn of the wrist takes ~65 ticks)
                if self._push_clear(sim, base, -n2) >= 0.0 and \
                        self._push_turn(sim, -n2, head_down) < self._push_turn(sim, n2, head_down) - 0.5:
                    n2 = -n2
                # push line through the shank at the push height, kept 4 mm off the face side
                s_h = (self._push_h() - base[2]) / max(0.2, up[2])
                ph = base + up * s_h
                base = np.array([ph[0] - 0.004 * w[0], ph[1] - 0.004 * w[1], base[2]])
            else:
                n2 = self._push_dir(sim, base, away)
            self._mem["push"] = (base, np.array([n2[0], n2[1], 0.0]))
        return self._mem["push"]

    def _push_turn(self, sim, n, head_down: bool) -> float:
        """Wrist turn (rad) from the current finger heading to the push (= grasp) heading for direction n."""
        sgn = -1.0 if head_down else 1.0
        yaw = math.atan2(sgn * n[1], sgn * n[0]) + math.pi / 2
        return abs(wrap(yaw - _finger_yaw_now(self, sim)))

    def _push_clear(self, sim, base, n) -> float:
        """Room of the push's finger start and the bolt's landing from the fixture and the other parts."""
        pose = self.seat.pose
        r = 0.5 * self.p.across_flats
        start = np.asarray(base[:2]) - np.asarray(n[:2]) * (r + 0.035)
        land = np.asarray(base[:2]) + np.asarray(n[:2]) * (self.p.length + self.p.head_height)
        others = [o for o in sim.env._parts if o != self.name and sim.part_pose(o)[0][2] < 0.3]
        return min(pose.distance(start) - 0.02, pose.distance(land) - 0.01,
                   *[float(np.linalg.norm(sim.part_pose(o)[0][:2] - q)) - _part(sim, o).footprint - 0.01
                     for o in others for q in (start, land)])

    def _push_dir(self, sim, base, away) -> np.ndarray:
        """Push direction for a standing bolt: the fingers start behind it (r + 3.5 cm) and it falls ahead
        (its length); both must be clear of the fixture and the other parts. Next to the block's face, pushing
        straight away from the block puts the fingers on the block, so the direction nearest `away` whose
        start and landing are clear wins (else the one with the most room)."""
        pose = self.seat.pose
        r = 0.5 * self.p.across_flats
        reach = self.p.length + self.p.head_height
        others = [n for n in sim.env._parts if n != self.name and sim.part_pose(n)[0][2] < 0.3]
        a0 = math.atan2(away[1], away[0])
        best, best_room = np.asarray(away[:2], float), -np.inf
        for k in sorted(range(-6, 7), key=abs):
            a = a0 + math.radians(30.0 * k)
            n = np.array([math.cos(a), math.sin(a)])
            start = np.asarray(base[:2]) - n * (r + 0.035)
            land = np.asarray(base[:2]) + n * reach
            room = min(pose.distance(start) - 0.02, pose.distance(land) - 0.01,
                       *[float(np.linalg.norm(sim.part_pose(o)[0][:2] - q)) - _part(sim, o).footprint - 0.01
                         for o in others for q in (start, land)])
            if room >= 0.0:
                return n
            if room > best_room:
                best, best_room = n, room
        return best

    def _push_site(self, sim, along: float, tip_z: float):
        base, n = self._push_plan(sim)
        p = base + n * along
        z = tip_z + _PADZ[0] + PAD_HALF_LEN
        # Fingers closed, the pads' narrow edge (site x) leading along n, at the heading of the grasp that
        # follows: the bolt falls along n, its upper end ahead, so its axis (tip to head) lies along +n when
        # the head is up and -n when it is down, and the grasp wants the head along site -x. (The heading
        # nearest the hand's made the hover turn the wrist half a turn after most push-overs, ~65 ticks.)
        sgn = -1.0 if self._mem.get("push_head_down", False) else 1.0
        yaw = math.atan2(sgn * n[1], sgn * n[0]) + math.pi / 2
        return np.array([p[0], p[1], z]), down_R(yaw)

    def _push_turn_spot(self, sim):
        """The push heading taken where the hand is (raised to 30 cm at least) before travelling: the push
        heading is the grasp's, often half a turn from the hand's, and turning that while travelling fast
        overshot the TCP to 0.61 m/s (bolt_and_nut in_hand seed 4)."""
        above, Rt = self._push_above(sim)
        if "push_turn" not in self._mem:
            p, Rs = _site(sim)
            # near top-down: a yaw in place (SIM_FAST_TURN: while travelling at that height to above the push
            # start); else (a stand-up left the hand tilted or pointing up) where the turned wrist keeps inside the
            # safety box and off its singularity, as the square turn
            xy = above[:2] if SIM_FAST_TURN else p[:2]
            flat = Rs[2, 2] < -0.8
            self._mem["push_turn"] = (np.array([xy[0], xy[1], max(p[2], 0.30)]) if flat
                                      else self._square_spot(sim, Rt, rise=0.05, z_min=0.30))
            ph = self.phases[self.i] if self.i < len(self.phases) else None
            if SIM_FAST_TURN and not flat and ph is not None and ph.name == R + "push_turn":
                ph.vmax = 0.1  # a turn from a tilted hand swings the flange (0.48 m/s measured at 0.1): base speed
        return self._mem["push_turn"], Rt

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
        """Lying, or still falling (turning fast, past 60 deg from upright): the hover follows it down live."""
        b = sim.env.part_body[self.name]
        falling = (float(np.linalg.norm(sim.data.cvel[b][:3])) > 0.5
                   and abs(float(sim.env.bolt_points(self.name)["axis"][2])) < 0.5)
        ok = self._lying(sim) or falling
        self._mem.pop("push", None)
        if not ok:
            self._mem.pop("push_turn", None)
        return ok

    # grasp
    def _grasp_x(self) -> float:
        """Body-x of the grip point: the pad centre on the head's centre (contact centred on the pads; a grip
        at the pad's edge slips as the bolt is turned)."""
        return self.p.under_head_x + 0.5 * self.p.head_height

    def _grasp_point(self, sim):
        pts = sim.env.bolt_points(self.name)
        pos, R = sim.part_pose(self.name)
        a = R[:, 0]
        return pos + a * self._grasp_x(), a

    def _grasp_yaw(self, ex, sim) -> float:
        """Fingers across the bolt with the head along the site's -x: one in-hand pose in every episode. (With
        the head along +x the turn to the pre-place pose winds the wrist through its singularity.)"""
        _g, a = self._grasp_point(sim)
        y = math.atan2(a[1], a[0]) + math.pi / 2  # down_R(y) has site -x along the bolt axis, to the head
        self._mem["gyaw"] = y
        return y

    def _grasp_site_z(self, axis_z: float) -> float:
        tip_z = max(TABLE_Z + TIP_CLEAR, axis_z - 0.012)  # pads well past the axis, not pinching at the tips
        return tip_z + pad_depth(self.width) + PAD_HALF_LEN

    def _hover(self, sim):
        g, _a = self._grasp_point(sim)
        return np.array([g[0], g[1], self._grasp_site_z(g[2]) + 0.08]), down_R(self._grasp_yaw(self, sim))

    def _grasp(self, sim):
        g, _a = self._grasp_point(sim)
        return np.array([g[0], g[1], self._grasp_site_z(g[2])]), down_R(self._grasp_yaw(self, sim))

    def _lift(self, sim):
        if "lift" not in self._mem:
            p, R = _site(sim)
            z = p[2] + SIM_LIFT_RISE if SIM_FAST_TURN else max(p[2] + 0.12, 0.34)
            self._mem["lift"] = (np.array([p[0], p[1], z]), down_R(self._mem.get("gyaw", 0.0)))
        return self._mem["lift"]

    def _lifted(self, sim) -> bool:
        self._mem.pop("lift", None)
        pts = sim.env.bolt_points(self.name)
        ok = min(pts["tip"][2], pts["head"][2]) > 0.05
        if not ok:
            self._mem.pop("gyaw", None)
        return ok

    def _held(self, sim) -> bool:
        """The bolt is still between the pads (its grip point within 5 cm of the pad centres)."""
        m, d = sim.model, sim.data
        mid = 0.5 * (d.geom_xpos[m.geom("gripper/right_pad1").id] + d.geom_xpos[m.geom("gripper/left_pad1").id])
        g, _a = self._grasp_point(sim)
        ok = float(np.linalg.norm(g - mid)) < 0.05
        if not ok:
            for k in ("gyaw", "turn_at", "lift", "transit_R"):
                self._mem.pop(k, None)
        return ok

    # held geometry
    def _in_hand(self, sim):
        ps, Rs = _site(sim)
        pts = sim.env.bolt_points(self.name)
        a_h = Rs.T @ pts["axis"]
        tip_h = Rs.T @ (pts["tip"] - ps)
        g_h = Rs.T @ (pts["centre"] + pts["axis"] * self._grasp_x() - ps)
        return ps, Rs, a_h, tip_h, g_h

    def _approach_dir(self, tilt: float) -> np.ndarray:
        yaw = self.seat.pose.yaw + tilt  # fixture local +x: from over the tray toward the block
        return np.array([math.cos(yaw), math.sin(yaw), 0.0])

    def _upright_R(self, a_h, d_app) -> np.ndarray:
        """Site rotation with the approach along d_app and the held bolt axis straight up."""
        ez = np.array([0.0, 0.0, 1.0])
        u = a_h - (a_h @ ez) * ez
        u /= np.linalg.norm(u)
        T = np.column_stack([ez, u, np.cross(ez, u)])
        W = np.column_stack([d_app, ez, np.cross(d_app, ez)])
        Rc = W @ T.T
        return _rmin(Rc @ a_h, ez) @ Rc

    TILT_CANDIDATES = tuple(math.radians(a) for a in (-25.0, -35.0, -15.0, 0.0, 15.0, 25.0, 35.0))
    SAFE_MARGIN = 0.035  # m: joint origins this far inside the safety box at the drop and the pre-place pose

    def _tilt_margin(self, sim, tilt: float, a_h, tip_h, turn=None) -> float:
        """Safety-box margin of the IK solutions at the drop and 8 cm above it for approach `tilt`
        (-1 when IK fails or a joint leaves its range)."""
        R_t = self._upright_R(a_h, self._approach_dir(tilt))
        tip = np.array([self.seat.xy[0], self.seat.xy[1], self.seat.top_z - 0.01])
        q, ok = self.kin.solve_ik(q_ref(sim, self.ref), tip - R_t @ tip_h, R_t, iters=300)
        if not ok:
            return -1.0
        q2, ok2 = self.kin.solve_ik(q, tip + np.array([0.0, 0.0, 0.08]) - R_t @ tip_h, R_t, iters=200)
        if not ok2 or not hasattr(self.kin, "box_margin"):
            return -1.0 if not ok2 else 1.0
        qs = [q, q2]
        if turn is not None:  # the turn spot over the pick, where the hand ends the turn at this heading
            spot, g_h = turn
            q3, ok3 = self.kin.solve_ik(q_ref(sim, self.ref), spot - R_t @ g_h, R_t, iters=200)
            if not ok3:
                return -1.0
            qs.append(q3)
        inside = all(np.all((qq >= self.kin.q_lo) & (qq <= self.kin.q_hi)) for qq in qs)
        # wrist_2 near 0 or pi: the wrist singularity, where the turn to this heading stalls (or, at the turn
        # spot, crawls: tg031 seed 22 turned and carried at wrist_2 ~5 deg for 160 ticks)
        inside = inside and min(abs(math.sin(qq[4])) for qq in qs) >= 0.3
        return min(self.kin.box_margin(qq) for qq in qs) if inside else -1.0

    def _choose_tilt(self, sim, a_h, tip_h) -> None:
        """The fixed heading when the safety box allows it, else the candidate with the most room."""
        turn = None
        if self.held_now(sim) and abs(float(sim.env.bolt_points(self.name)["axis"][2])) < 0.5:  # a turn ahead
            ps, Rs, _a, _t, g_h = self._in_hand(sim)
            turn = (self._turn_spot(ps + Rs @ g_h), g_h)
        best, best_m = self.APPROACH_TILT, self._tilt_margin(sim, self.APPROACH_TILT, a_h, tip_h, turn)
        if best_m < self.SAFE_MARGIN:
            for t in self.TILT_CANDIDATES[1:]:
                m = self._tilt_margin(sim, t, a_h, tip_h, turn)
                if m > best_m + 0.005:
                    best, best_m = t, m
        self._mem["tilt"], self._mem["tilt_margin"] = best, best_m

    def _canonical_in_hand(self):
        """(head axis, tip) in the site frame of the canonical head grip: head along -x, tip below the pads."""
        return (np.array([-1.0, 0.0, 0.0]),
                np.array([self._grasp_x() - self.p.tip_x, 0.0, pad_depth(self.p.across_flats)]))

    def _target_R(self, sim, a_h):
        """The pre-place rotation: approach at the fixed heading (the safety box allowing; otherwise the
        candidate heading with the most room), the held bolt axis exactly vertical."""
        if "tilt" not in self._mem:
            _ps, _Rs, a_h0, tip_h, _g = self._in_hand(sim)
            self._choose_tilt(sim, a_h0, tip_h)
        return self._upright_R(a_h, self._approach_dir(self._mem["tilt"]))

    def _turn(self, sim):
        ps, Rs, a_h, tip_h, g_h = self._in_hand(sim)
        R_t = self._target_R(sim, a_h)
        if "turn_at" not in self._mem:
            self._mem["turn_at"] = self._turn_spot(ps + Rs @ g_h)
        return self._mem["turn_at"] - R_t @ g_h, R_t

    @staticmethod
    def _turn_spot(g_w) -> np.ndarray:
        """Above the pick, pulled into the arm's comfortable zone: while the bolt turns the wrist sweeps up
        to ~35 cm around the grip point, so a turn far out or far left would take it to the safety box's
        front (x 0.95) or left (y 0.45) plane."""
        return np.array([float(np.clip(g_w[0], 0.40, 0.55)), float(np.clip(g_w[1], -0.30, 0.05)), max(float(g_w[2]), 0.24)])

    def _tip_target(self, sim, tip_z: float):
        ps, Rs, a_h, tip_h, g_h = self._in_hand(sim)
        R_t = self._target_R(sim, a_h)
        tip = np.array([self.seat.xy[0], self.seat.xy[1], tip_z])
        return tip - R_t @ tip_h, R_t

    # Where the bolt is turned head-up: "near_hole" (carried as picked to a point beside the hole, turned
    # there), "in_transit" (turning on the way to the hole), "at_pick" (turned above the pick site).
    TURN_MODE = "at_pick"

    def _turn_phases(self, fast):
        if self.TURN_MODE == "near_hole":
            return [Move(R + "transit", self._transit, CLOSED, vmax=fast, tol_pos=0.01, tol_rot=0.08, max_steps=250),
                    Move(R + "turn", self._turn, CLOSED, vmax=0.15, wmax=1.2, tol_pos=0.01, tol_rot=0.05,
                         max_steps=200)]
        if self.TURN_MODE == "in_transit":
            return [Move(R + "turn_carry", self._turn_carry, CLOSED, vmax=0.25, wmax=1.2, tol_pos=0.01,
                         tol_rot=0.05, max_steps=300)]
        v, w = (SIM_TURN_V, SIM_TURN_W) if SIM_FAST_TURN else (0.15, 1.5)
        turn = Move(R + "turn", self._turn, CLOSED, vmax=v, wmax=w, tol_pos=0.01, tol_rot=0.05, max_steps=200)
        turn.fast_turn = True  # a turn in place over the pick, the hand slow: the wrist may turn at 1.5 rad/s
        return [turn]

    def _transit(self, sim):
        """Grip point to the turning point: 10 cm out from the hole along the approach's back side (over the
        tray), 26 cm up; the hand keeps the rotation it picked with."""
        ps, Rs, a_h, tip_h, g_h = self._in_hand(sim)
        if "transit_R" not in self._mem:
            self._mem["transit_R"] = Rs.copy()
        d = self._approach_dir(self._mem.get("tilt", self.APPROACH_TILT))
        w = np.array([self.seat.xy[0] - 0.10 * d[0], self.seat.xy[1] - 0.10 * d[1], 0.26])
        R0 = self._mem["transit_R"]
        return w - R0 @ g_h, R0

    def _turn_carry(self, sim):
        """Over the hole, the tip 10 cm over the block top, turning to the pre-place rotation on the way."""
        return self._tip_target(sim, self.seat.top_z + 0.10)

    def _carry(self, sim):
        return self._tip_target(sim, self.seat.top_z + HOVER + 0.03)

    def _preplace(self, sim):
        return self._tip_target(sim, self.seat.top_z + HOVER)

    def _drop(self, sim):
        pts = sim.env.bolt_points(self.name)
        if self.goal.on:  # through a washer lying over the hole: the head comes to rest on the washer
            wpos, _wr = sim.part_pose(self.goal.on)
            rest = float(wpos[2]) + 0.5 * _part(sim, self.goal.on).thickness
        else:
            rest = self.seat.top_z - sim.env.head_sink(self.p, self.seat)
        seated_tip = rest - (self.p.under_head_x - self.p.tip_x)
        want = seated_tip + BOLT_RELEASE_ABOVE
        room = _pad_low_z(sim) - (self.seat.top_z + TOP_CLEAR)
        return self._tip_target(sim, max(want, pts["tip"][2] - room))

    def _backoff(self, sim):
        """Straight up off the head (the open pads straddle it), 2 cm back along the approach at most: backing
        out along the approach swings the wrist toward the safety box's left plane."""
        if "backoff" not in self._mem:
            p, R = _site(sim)
            back = -R[:, 2]
            back[2] = 0.0
            back /= max(1e-6, np.linalg.norm(back))
            up = 0.5 * self.p.head_height + PAD_HALF_W + 0.03
            self._mem["backoff"] = (p + 0.02 * back + np.array([0.0, 0.0, up]), R)
        return self._mem["backoff"]

    def _retreat(self, sim):
        if "retreat" not in self._mem:
            p, R = _site(sim)
            self._mem["retreat"] = (np.array([p[0], p[1], p[2] + 0.12]), R)
        return self._mem["retreat"]


# ------------------------------------------------------------------ washer over a hole

class WasherOverHole(_Skill):
    """A lying washer over a hole's mouth. When the closed fingers fit through the washer's bore it is
    held from the inside: the closed pads go down into its bore and open against it, so the washer can be
    set right down on the top face, centred on the hole axis to within a millimetre (a washer barely wider
    than the mouth rests on a narrow rim), and let go by closing. Smaller washers are pinched across the
    rim with the fingertips pressed onto the table, and set down a millimetre over the face."""

    PINCH_TIP_Z = -0.002  # fingertips pressed this far into the table at a rim pinch (thin washers)
    INNER_TIP_Z = -0.002
    CLOSED_OUTER_HALF = 0.0074  # closed pads' outer faces off the site axis (2 x 7.5 mm pads)

    def phases_for(self, sim):
        # the closed pads are a 27 x 15 mm block: it must pass through the washer's bore
        self.inner = self.p.hole > 2 * math.hypot(PAD_HALF_W, self.CLOSED_OUTER_HALF) + 0.003
        if self.inner:
            # open until the pads' outer faces would be 6 mm past the bore: they press on its edge
            self.g_hold = open_cmd(self.p.hole - 2 * 0.0075, margin=0.006)
            self.g_free, self.g_carry = CLOSED, self.g_hold
        else:
            # A moderate squeeze (the core pick's finding): a full close wedges a thin washer out from under
            # the pad edges. The fingertips just inside the table's soft contact for thin ones.
            from .core import grip_cmd_for_gap
            from .pick import SQUEEZE, SQUEEZE_THIN
            thin = self.p.thickness < 0.004
            self.g_free = open_cmd(self.p.outer_diameter, margin=0.012)
            self.g_carry = self.g_hold = max(0.0, grip_cmd_for_gap(self.p.outer_diameter)
                                             - (SQUEEZE_THIN if thin else SQUEEZE))
            self.pinch_clear = -0.0005 if thin else float(np.clip(0.35 * self.p.thickness, 0.0008, 0.003))
        fast, slow = 0.25, 0.06
        pick = [] if self.held_now(sim) else [
            MoveDirect(R + "hover", self._hover, self.g_free, vmax=fast, tol_pos=0.006, tol_rot=0.04, max_steps=200),
            MoveDirect(R + "descend", self._grasp, self.g_free, vmax=slow, tol_pos=0.0008 if not self.inner else 0.0015,
                 tol_rot=0.02, settle=0.003, max_steps=120),
            Wait(R + "steady", steps=1, grip=self.g_free),
            GripRamp(R + "grip", self.g_hold, steps=8),
            Move(R + "lift", self._lift, self.g_carry, vmax=0.12, tol_pos=0.01, tol_rot=0.08, max_steps=120),
            Check(R + "lifted", self._lifted, on_fail=R + "hover", grip=self.g_carry),
        ]
        carry = Move(R + "carry", self._carry, self.g_carry, vmax=fast, tol_pos=0.004, tol_rot=0.03, max_steps=250)
        out = pick + [
            carry,
            Check(R + "held", self._held, on_fail=R + "hover", grip=self.g_carry),
            Move(R + "preplace", self._preplace, self.g_carry, vmax=0.03, tol_pos=0.0006, tol_rot=0.02, max_steps=120),
            Move(P + "drop", self._drop, self.g_carry, vmax=0.02, tol_pos=0.0006, tol_rot=0.02, max_steps=120),
            GripRamp(P + "release", self.g_free, steps=5),
            Wait(P + "settle", steps=2, grip=self.g_free),
            Recover(P + "recover"),
            Move(P + "retreat", self._retreat, self.g_free, vmax=0.12, tol_pos=0.01, tol_rot=0.1, max_steps=100),
        ]
        for ph in out:
            ph.fuse = False  # a washer goal's moves are never fused (core.SIM_FUSE)
        return out

    def _yaw(self, sim) -> float:
        """Finger heading for the pick: the current one if its pads are clear of the fixture and the other
        parts, else the clear heading nearest it (every 15 deg; a washer is round)."""
        if "gyaw" not in self._mem:
            pos, _R = sim.part_pose(self.name)
            ref = _finger_yaw_now(self, sim)
            half = 0.5 * self.p.outer_diameter + 0.012 + 0.0075
            cands = [ref + math.radians(k * 15.0) for k in range(-6, 7)]
            self._mem["gyaw"] = clear_grasp_yaw(sim, self.name, pos, cands, ref, half)
        return self._mem["gyaw"]

    def _grasp_site_z(self, bottom: float) -> float:
        if self.inner:  # pads closed at the descent; their depth when opened onto the bore edge
            return bottom + self.INNER_TIP_Z + pad_depth(max(0.0, self.p.hole - 2 * 0.0075)) + PAD_HALF_LEN
        from .core import finger_depths
        return bottom + self.pinch_clear + finger_depths(self.p.outer_diameter)[1]

    def _hover(self, sim):
        pos, _R = sim.part_pose(self.name)
        z = self._grasp_site_z(pos[2] - 0.5 * self.p.thickness) + 0.08
        return np.array([pos[0], pos[1], z]), down_R(self._yaw(sim))

    def _grasp(self, sim):
        pos, _R = sim.part_pose(self.name)
        return np.array([pos[0], pos[1], self._grasp_site_z(pos[2] - 0.5 * self.p.thickness)]), down_R(self._yaw(sim))

    def _lift(self, sim):
        if "lift" not in self._mem:
            p, _R = _site(sim)
            self._mem["lift"] = (np.array([p[0], p[1], max(p[2] + 0.10, 0.30)]), down_R(self._yaw(sim)))
        return self._mem["lift"]

    def _near_pads(self, sim) -> bool:
        m, d = sim.model, sim.data
        mid = 0.5 * (d.geom_xpos[m.geom("gripper/right_pad1").id] + d.geom_xpos[m.geom("gripper/left_pad1").id])
        pos, _R = sim.part_pose(self.name)
        return float(np.linalg.norm(pos - mid)) < 0.05

    def _lifted(self, sim) -> bool:
        self._mem.pop("lift", None)
        pos, _R = sim.part_pose(self.name)
        ok = pos[2] > 0.04 and self._near_pads(sim)
        if not ok:
            self._mem.pop("gyaw", None)
        return ok

    def _held(self, sim) -> bool:
        ok = self._near_pads(sim)
        if not ok:
            self._mem.pop("gyaw", None)
        return ok

    def _place(self, sim, centre_z: float):
        """Site pose putting the held washer's centre at (hole xy, centre_z), the fingers opening along the
        fixture's local y (one fixed heading in the seat's frame)."""
        ps, Rs = _site(sim)
        yaw_now = math.atan2(Rs[1, 1], Rs[0, 1])
        if not self._near_pads(sim):  # dropped: hold still, the next check sends it back to the pick
            return ps, down_R(yaw_now)
        yaw_t = self.seat.pose.yaw + math.pi / 2
        target = np.array([self.seat.xy[0], self.seat.xy[1], centre_z])
        if self.inner:  # held from inside its bore: rigid, no pivot
            R_t = down_R(yaw_t)
            return target - (R_t @ Rs.T) @ (sim.part_pose(self.name)[0] - ps), R_t
        # A pinched thin washer pivots about the line between the pads (grammar v1: up to 30 deg by the drop,
        # so it fell off-centre onto the block). Tilt the hand to keep the washer itself flat.
        return level_pinch_target(sim, self.name, down_R(yaw_t), target)

    def _carry(self, sim):
        return self._place(sim, self.seat.top_z + 0.5 * self.p.thickness + HOVER + 0.03)

    def _preplace(self, sim):
        return self._place(sim, self.seat.top_z + 0.5 * self.p.thickness + HOVER)

    def _drop(self, sim):
        pw, _R = sim.part_pose(self.name)
        if self.inner:  # set it down on the face: the pads go into the hole's mouth
            return self._place(sim, self.seat.top_z + 0.5 * self.p.thickness + 0.0003)
        want = self.seat.top_z + 0.5 * self.p.thickness + 0.0015
        room = _pad_low_z(sim) - (self.seat.top_z + 0.0015)
        return self._place(sim, max(want, pw[2] - room))

    def _retreat(self, sim):
        if "retreat" not in self._mem:
            p, R = _site(sim)
            self._mem["retreat"] = (np.array([p[0], p[1], p[2] + 0.10]), R)
        return self._mem["retreat"]


# ------------------------------------------------------------------ dispatch

def skill_for(sim, goal=None, *, park: bool = True, handles_slips: bool | None = None):
    """The fixture skill for `goal` (default: the task's first goal), as a standalone expert. It plans from
    the live state, whatever it is (part on the table in any pose, held, at the pre-place pose, stuck in
    or on its seat), so a behaviour tree can start it at any tick."""
    goal = goal if goal is not None else sim.goals[0]
    seat = sim.env.seats[goal.seat]
    shape = _part(sim, goal.part).shape
    kw = dict(park=park, handles_slips=handles_slips)
    if seat.kind == "hex_pocket" and shape == "nut":
        return SeatNut(sim, goal, **kw)
    if seat.kind == "hole_vertical" and shape == "bolt" and not goal.on:
        return InsertBolt(sim, goal, **kw)
    if seat.kind == "hole_vertical" and shape == "washer":
        return WasherOverHole(sim, goal, **kw)
    raise NotImplementedError(f"no fixture skill for {goal!r} ({shape} into {seat.kind})")


# ------------------------------------------------------------------ anti-pivot for pinched flat parts

def level_pinch(sim, part: str, R_des: np.ndarray, p_hand=None, R_hand=None) -> tuple[np.ndarray, np.ndarray]:
    """For a flat part (washer, nut) pinched across its rim, which pivots about the line between the pads:
    the hand rotation closest to R_des that puts the part's face normal back to vertical, and the part's
    centre offset from the hand (world frame) once the hand has that rotation.

    R_des: the gripperframe rotation you would command (e.g. core.down_R(yaw)). p_hand, R_hand: the measured
    gripperframe pose (default: read from sim). Returns (R_level, offset); command the hand to
    (centre_target - offset, R_level). Re-evaluate every step: the pivot changes as the part swings."""
    if p_hand is None or R_hand is None:
        p_hand, R_hand = _site(sim)
    pos, R = sim.part_pose(part)
    M = R_des @ np.asarray(R_hand).T  # hand: now -> R_des
    n = M @ R[:, 2]  # the face normal once the hand is at R_des
    R_level = _rmin(n, np.array([0.0, 0.0, 1.0 if n[2] >= 0 else -1.0])) @ R_des
    offset = (R_level @ np.asarray(R_hand).T) @ (pos - np.asarray(p_hand))
    return R_level, offset


def level_pinch_target(sim, part: str, R_des: np.ndarray, centre_target) -> tuple[np.ndarray, np.ndarray]:
    """(hand position, hand rotation) that puts the pinched part's centre at `centre_target`, face level."""
    R_level, offset = level_pinch(sim, part, R_des)
    return np.asarray(centre_target, float) - offset, R_level


# ------------------------------------------------------------------ predicates (behaviour-tree conditions)

def is_held(sim, part: str) -> bool:
    """`part` is in the hand: touching the robot, within 6 cm of the pads' midpoint, and the fingers not
    closed on nothing (measured opening over 0.085; a washer held from inside its bore counts too)."""
    if part not in sim.env._contact_parts():
        return False
    m, d = sim.model, sim.data
    mid = 0.5 * (d.geom_xpos[m.geom("gripper/right_pad1").id] + d.geom_xpos[m.geom("gripper/left_pad1").id])
    if _dist_to_part(sim, part, mid) > 0.06:
        return False
    return _part(sim, part).shape == "washer" or sim.obs is None or float(sim.obs.gripper) > 0.085


def is_seated(sim, goal) -> bool:
    """The engine's own pose test for `goal` (seated in its hole / pocket / over its hole). The goal also
    needs the part released and at rest to count; see sim.evaluate()."""
    return bool(sim.env._goal_ok(goal))


def pre_place_ok(sim, goal, tol_pos: float = 0.004, tol_tilt_deg: float = 3.0) -> bool:
    """The part is held at the skill's canonical pre-place state (the start of `place:drop`): centred on
    the seat axis within tol_pos, upright within tol_tilt_deg, its lowest point HOVER (2 cm) over the
    seat's top face (-0.5 cm / +1.5 cm); a bolt head up, a nut with its flats within the pocket's fit."""
    if not is_held(sim, goal.part):
        return False
    seat, p = sim.env.seats[goal.seat], _part(sim, goal.part)
    pos, R = sim.part_pose(goal.part)
    cos_tol = math.cos(math.radians(tol_tilt_deg))
    if p.shape == "bolt":
        pts = sim.env.bolt_points(goal.part)
        if float(pts["axis"][2]) < cos_tol:
            return False
        ref, lowest = pts["tip"], float(pts["tip"][2])
    else:
        if abs(float(R[2, 2])) < cos_tol:
            return False
        ref, lowest = pos, float(pos[2]) - 0.5 * p.thickness
        if p.shape == "nut":
            from rc_engine.tasks.fixture import hex_fit_yaw
            err = (math.atan2(R[1, 0], R[0, 0]) - seat.flat_normal_yaw) % (math.pi / 3)
            if min(err, math.pi / 3 - err) > 0.5 * hex_fit_yaw(p.across_flats, seat.across_flats):
                return False
    if float(np.linalg.norm(np.asarray(ref[:2]) - np.asarray(seat.xy))) > tol_pos:
        return False
    return seat.top_z + HOVER - 0.005 <= lowest <= seat.top_z + HOVER + 0.015


def start_label(sim) -> str:
    """Start pose of every goal part (lying / leaning / standing / on_edge), from the live poses."""
    out = []
    for g in sim.goals:
        p = _part(sim, g.part)
        pos, R = sim.part_pose(g.part)
        if p.shape == "bolt":
            z = R[2, 0]
            lab = "lying" if abs(z) < 0.3 else ("standing" if z < -0.95 else ("leaning" if z < 0 else "head_up"))
        else:
            lab = "lying" if abs(R[2, 2]) > 0.9 else "on_edge"
        out.append(f"{g.part}:{lab}")
    return ",".join(out)
