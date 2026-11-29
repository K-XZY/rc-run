"""Stack skills in the two-part form (scripted.reorient): Reorient to a canonical pre-place state over the
base part, then a straight drop along its axis.

washer_on_bolt_phases(ex, sim, goal, prefix) -> (phases, Reorient)
    goal {part: washer, on: bolt}: the bolt stands on its head on the table (it is not moved). Reorient the
    washer flat (top-down, fingers along the fixture's y) with its bottom face 3 cm over the bolt tip, centred
    on the bolt axis (live); drop 5 cm along the axis so the shank passes 2 cm into the bore; release: the
    washer slides down the shank onto the head.
    Thin washers (< 4 mm: M12-M20, 3 mm thick) take LevelPlace instead of Reorient's carry/hover and
    StraightPlace: pinched across the rim, such a washer turns slowly about the line between the pads (on
    M16 it reached 20-60 deg by the drop and missed the 16 mm shank through its 17 mm bore). LevelPlace
    tilts the hand live, every step, against that turn so the washer itself stays flat (the fixture builder's
    fix, cd886c6), comes straight over the bolt, lowers slowly to 2 cm over the tip (0.8 mm), drops it 1.2 cm
    onto the shank and lets go.
The bolt-through-washer goal (bolt in a hole `on` its washer) uses skills_fixture.InsertBolt for now.
"""
from __future__ import annotations

import math

import numpy as np

from .core import CLOSED, OPEN, Check, Grip, MoveTo, Wait, down_R, measured_q, q_ref, wrap
from .skills_tray import no_pause
from .pick import part_of
from .reorient import Canon, Reorient, StraightPlace

HOVER_ABOVE_TIP = 0.03
ENGAGE = 0.02
THIN = 0.004  # m: washers thinner than this take LevelPlace
LEVEL_HOVER = 0.02  # thin washer: bottom face this far over the bolt tip at the hover
LEVEL_ENGAGE = 0.012  # ... and this far below the tip at the release (the shank is through the bore)
LEVEL_CAP = math.radians(12.0)  # most hand tilt the levelling may use (a long carry: uncapped, it chases)
LEVEL_CAP_SHORT = math.radians(20.0)  # ... after a regrasp next to the bolt
LEVEL_CARRY_Z = 0.28  # TCP height of the carry (the washer at the fingertips clears the 115 mm block)


def _rmin(a, b) -> np.ndarray:
    """Smallest rotation taking unit vector a onto unit vector b (a, b not opposite)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s))


def _rot(axis, angle) -> np.ndarray:
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


class LevelPlace:
    """Carry, hover, drop and release of a thin washer over a standing bolt, the washer kept flat by the hand.

    Each step the target hand rotation is the canonical top-down one (fingers along the fixture's y) turned
    by the smallest rotation that makes the washer, moved with the hand, exactly flat; the position puts the
    washer's bottom-face centre on the bolt axis. Phase names follow Reorient/StraightPlace (reorient:...:carry
    / :hover, place:...:drop / :steady ...) so the behaviour tree sees the same holding phases."""

    def __init__(self, ex, sim, goal, reo: Reorient, prefix: str):
        self.ex, self.reo, self.name, self.bolt = ex, reo, goal.part, goal.on
        self.part = part_of(sim, goal.part)
        self.P_reo, self.P = reo.P, "place:" + prefix
        self.heading = sim.env.fixture_pose.yaw + math.pi / 2
        self._yaw = None
        self._mem: dict = {}
        self.carry_z = LEVEL_CARRY_Z
        self.cap = self.cap_final = LEVEL_CAP
        # hover height over the tip and the extra height of the point above it; fast=True (after a regrasp next
        # to the bolt): lower and quicker, because the washer keeps turning in the pinch while it waits
        self.hover_h, self.above_h, self.fast = LEVEL_HOVER, 0.03, False

    def _axis(self, sim):
        tip, down = _bolt_axis(sim, self.bolt)
        # never above the bolt's seated height: a washer jammed on the bolt lifts it with the hand on a re-pick,
        # and a live target then followed the bolt up (tg026 seed 16: hover at 1.0 m)
        bolt = part_of(sim, self.bolt)
        seated = float(getattr(bolt, "head_height", 0.0)) + float(getattr(bolt, "length", 0.0))
        if seated > 0.0 and float(tip[2]) > seated + 0.005:
            tip = np.array([tip[0], tip[1], seated])
        return tip, down

    def _hand(self, sim, point, yaw=None):
        """TCP target putting the washer's bottom-face centre at `point`, the washer flat (fingers along
        `yaw` if given, else the canonical heading)."""
        pm, Rm = self.ex.kin.fk(measured_q(sim))
        pw, Rw = sim.part_pose(self.name)
        if np.linalg.norm(pw - pm) > 0.25:  # not in the hand any more: hold still
            p, R = self.ex.kin.fk(q_ref(sim, self.ex.ref))
            return p, R
        if self._yaw is None and yaw is None:
            # the heading needing less wrist turn, unless its wrist camera over the bolt comes within 8 cm of
            # the fixture and the other heading's does not
            from . import camcheck
            cur = math.atan2(Rm[1, 1], Rm[0, 1])
            hs = sorted((self.heading, self.heading + math.pi), key=lambda h: abs(wrap(h - cur)))
            tip, _down = self._axis(sim)
            tcp = tip + np.array([0.0, 0.0, self.hover_h + 0.13])
            cams = [camcheck.cam_clearance_at(sim, tcp, down_R(h)) for h in hs]
            self._yaw = hs[1] if cams[0] < 0.08 and cams[1] > cams[0] + 0.02 else hs[0]
        R_t = down_R(self._yaw if yaw is None else yaw)
        n_t = (R_t @ Rm.T) @ Rw[:, 2]  # washer normal if the hand turned to R_t holding it as now
        # the smallest turn that makes it flat (as skills_fixture.WasherOverHole, cd886c6): the tilt is not only
        # about the pinch line (levelling about that line alone let tg018 reach 24 deg)
        # Capped at LEVEL_CAP of hand tilt: the washer also turns in the pinch as the hand turns, and an
        # uncapped servo chased it (tg018: hand 37 deg, washer 3 deg, then it fell out of the pads).
        want = np.array([0.0, 0.0, 1.0 if n_t[2] >= 0 else -1.0])
        axis = np.cross(n_t, want)
        ang = math.atan2(float(np.linalg.norm(axis)), float(n_t @ want))
        if ang > 1e-6:
            R_t = _rot(axis / np.linalg.norm(axis), min(ang, self.cap)) @ R_t
        off = (R_t @ Rm.T) @ (pw - pm)  # washer centre from the TCP once turned
        centre = np.asarray(point, float) + np.array([0.0, 0.0, 0.5 * self.part.thickness])
        return centre - off, R_t

    def _carry(self, sim):
        self.cap = self.cap_final
        tip, down = self._axis(sim)
        tgt, R = self._hand(sim, tip - (self.hover_h + (self.above_h if self.fast else 0.0)) * down)
        tgt = tgt.copy()
        tgt[2] = max(tgt[2], self.carry_z)
        return tgt, R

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
        """How far below the tip the washer is let go: LEVEL_ENGAGE, except where the washer's ring overlaps
        the bolt head by under 3 mm (an M20 washer, 21 mm bore, on an M16 head, 24 mm: 1.5 mm). There it is
        carried down the shank to 6 mm over the head first; let go 1.2 cm under the tip it fell 4 cm, landed
        off-centre and tipped over the head's edge (tg026 seeds 14, 16)."""
        if "engage" not in self._mem:
            bolt = part_of(sim, self.bolt)
            overlap = 0.5 * float(getattr(bolt, "across_flats", 0.0)) - 0.5 * float(getattr(self.part, "hole", 0.0))
            depth = LEVEL_ENGAGE
            if 0.0 < overlap < 0.003:
                pts = sim.env.bolt_points(self.bolt)
                shank = float(np.linalg.norm(np.asarray(pts["tip"]) - np.asarray(pts["under_head"])))
                depth = max(LEVEL_ENGAGE, shank - 0.006)
            self._mem["engage"] = depth
        return self._mem["engage"]

    def _retreat(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = self.ex.kin.fk(q_ref(sim, self.ex.ref))
            self._mem["ret"] = (p + np.array([0.0, 0.0, 0.10]), R.copy())
        return self._mem["ret"]

    def phases(self):
        P, PR, hold = self.P, self.P_reo, self.reo.hold
        f = self.fast
        carry = MoveTo(PR + "carry", self._carry, CLOSED, vmax=0.25, wmax=1.0, tol_pos=0.02, tol_rot=0.08,
                       max_steps=300, grip_fn=hold)
        above = MoveTo(PR + "above:carry", self._above, CLOSED, vmax=0.15, wmax=1.0, tol_pos=0.004, tol_rot=0.04,
                       max_steps=100, grip_fn=hold)  # straight over the bolt first, then a slow vertical approach
        carry.fuse = above.fuse = False  # a washer is carried as it is (core.SIM_FUSE)
        return [
            carry,
            above,
            # Hover and drop at 0.06 m/s with gain 1 (the target steps the whole remaining error, capped by vmax):
            # the core ends a phase after 3 ticks of |dq| < 2 mrad (rule 14), which cut the 0.03 m/s approach
            # and its slow final convergence short, so the drop started off-centre (tg019 spread 37/40 -> 8/11)
            MoveTo(PR + "hover", self._hover, CLOSED, vmax=0.06, wmax=1.0, gain=1.0, loosen_after=10_000,
                   tol_pos=0.001 if f else 0.0008, tol_rot=0.03 if f else 0.02, settle=0.008 if f else 0.005,
                   max_steps=40 if f else 100, grip_fn=hold),
            Check(PR + "held", self.reo.still_held, on_fail=(self.reo.repick or self.reo.pick).prefix + "pick:hover",
                  grip_fn=hold),
            MoveTo(P + "drop", self._drop, CLOSED, vmax=0.06, wmax=1.0, gain=1.0, tol_pos=0.0015, tol_rot=0.03,
                   settle=0.008, loosen_after=10_000, max_steps=50 if f else 80, grip_fn=hold),
            Wait(P + "steady", 2, CLOSED, grip_fn=hold),
            Grip(P + "release", OPEN, min_steps=6, max_steps=30),
            Wait(P + "settle", 3, OPEN),
            MoveTo(P + "retreat", self._retreat, OPEN, vmax=0.15, tol_pos=0.008, tol_rot=0.1, max_steps=100),
        ]


def _bolt_axis(sim, bolt):
    pts = sim.env.bolt_points(bolt)
    down = pts["under_head"] - pts["tip"]
    return pts["tip"], down / np.linalg.norm(down)


STAGE_CLEAR = 0.06  # m: the staging spot keeps the open fingers this far from the bolt axis
TIGHT_FIT = 0.002  # m: bore minus shank below this takes the regrasp next to the bolt (M16 on M16: 1 mm)


class _ShortLiftPick:
    """Wraps a PickSkill so its lift ends at `z` (a regrasp next to the bolt: no 36 cm lift)."""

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
                # the core check wants the part 6 cm up; after this short lift it is ~7 cm up
                return super()._record(sim_)
        return _P(ex, sim, name, prefix)


class StageRegrasp:
    """Thin washer, tight fit: set it down flat on a free spot 6-10 cm from the bolt and pick it again, so
    the time it spends pinched (and turning in the pinch) before the drop is short."""

    def __init__(self, ex, sim, goal, reo: Reorient, lp: LevelPlace, stage: bool = True):
        """stage=False: the washer already lies next to the bolt (a retry after it fell there): only the
        short-lift pick and the quick place."""
        self.stage = stage
        self.ex, self.reo, self.lp, self.name, self.bolt = ex, reo, lp, goal.part, goal.on
        self.part = part_of(sim, goal.part)
        self.P = reo.P
        self._mem: dict = {}
        tip, _down = _bolt_axis(sim, self.bolt)
        self.tip_z = float(tip[2])
        lp.fast, lp.hover_h, lp.above_h = True, 0.012, 0.015
        lift = lambda s: self.tip_z + lp.hover_h + lp.above_h + 0.135  # noqa: E731  (washer over the above point)
        self.repick = _ShortLiftPick.make(ex, sim, goal.part, reo.P + "re", lift)
        reo.repick = self.repick  # reo.hold / the retry targets follow the new grasp
        lp.carry_z = lift(sim)
        lp.cap_final = LEVEL_CAP_SHORT  # the short trip after the regrasp: more tilt allowed (tg018 hit 12 in the drop)

    def spot(self, sim) -> np.ndarray:
        from . import camcheck
        if "spot" in self._mem:
            return self._mem["spot"]
        env = sim.env
        fx = env.fixture_pose
        b = sim.part_pose(self.bolt)[0][:2]
        r_w = 0.5 * self.part.outer_diameter
        others = [n for n in env._parts if n != self.name and
                  (n in {tp.name for tp in env.task.parts} or n in env.active_clutter)]
        _p, Rm = self.ex.kin.fk(measured_q(sim))
        cur = math.atan2(Rm[1, 1], Rm[0, 1])
        best, best_s, best_h = None, math.inf, self.lp.heading
        tilts = [np.eye(3)] + [_rot(ax, sg * LEVEL_CAP) for ax in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
                               for sg in (-1.0, 1.0)]  # the set-down levels the hand by up to LEVEL_CAP

        def cam_at(tcp, h_):
            return min(camcheck.cam_clearance_at(sim, tcp, T @ down_R(h_)) for T in tilts)
        for rad in (0.08, 0.10, 0.12, 0.14):
            for k in range(16):
                a = 2 * math.pi * k / 16
                xy = b + rad * np.array([math.cos(a), math.sin(a)])
                if not (0.30 <= xy[0] <= 0.85 and -0.50 <= xy[1] <= 0.33 and math.hypot(*xy) <= 0.88):
                    continue
                # the open fingers (either heading) at least 6 cm from the bolt's axis: set down 6.5 cm off
                # centre with a finger pointing at it, the washer knocked the bolt over (tg024 seed 19)
                near = min(float(np.linalg.norm(xy + sg * (r_w + 0.03) * np.array([math.cos(h_), math.sin(h_)])
                                                - b)) for h_ in (self.lp.heading,) for sg in (-1.0, 1.0))
                if near < STAGE_CLEAR:
                    continue
                if fx.distance(xy) < r_w + 0.08:  # the open fingers and the pick's approach clear of the block
                    continue
                clear = min((float(np.linalg.norm(sim.part_pose(n)[0][:2] - xy)) - part_of(sim, n).footprint
                             for n in others), default=1.0)
                if clear < r_w + 0.05:  # room for the open fingers (washer + 25 mm) at any pick heading
                    continue
                # the wrist camera over the spot (the set-down heading, either way round, the hand tilted up
                # to LEVEL_CAP any way) >= 9 cm from the fixture, or the spot costs much more
                tcp = np.array([xy[0], xy[1], 0.004 + 0.13])
                hs = sorted((self.lp.heading, self.lp.heading + math.pi), key=lambda h_: abs(wrap(h_ - cur)))
                cams = [(cam_at(tcp, h_), h_) for h_ in hs]
                cam, h = cams[0] if cams[0][0] >= 0.09 else max(cams)  # less wrist turn unless the camera needs it
                sc = rad + 0.3 * math.hypot(*xy) + (100.0 * (0.09 - cam) if cam < 0.09 else 0.0)
                if sc < best_s:
                    best, best_s, best_h = xy, sc, h
        if best is None:
            best = sim.part_pose(self.name)[0][:2].copy()
        self._mem["spot"], self._mem["yaw"] = best, best_h
        return best

    def _carry(self, sim):
        self.lp.cap = LEVEL_CAP  # the long carry to the spot: 12 deg (20 chased the washer out of the pads, tg024)
        xy = self.spot(sim)
        tgt, R = self.lp._hand(sim, np.array([xy[0], xy[1], 0.004]), yaw=self._mem["yaw"])
        tgt = tgt.copy()
        tgt[2] = max(tgt[2], LEVEL_CARRY_Z)
        return tgt, R

    def _lower(self, sim):
        self.lp.cap = LEVEL_CAP
        xy = self.spot(sim)
        return self.lp._hand(sim, np.array([xy[0], xy[1], 0.003]), yaw=self._mem["yaw"])

    def _rise(self, sim):
        if self.ex.phases[self.ex.i].t == 0:
            p, R = self.ex.kin.fk(q_ref(sim, self.ex.ref))
            self._mem["rise"] = (p + np.array([0.0, 0.0, 0.04]), R.copy())
        return self._mem["rise"]

    def phases(self):
        P, hold = self.P, self.reo.pick.hold
        out = [
            MoveTo(P + "stage:carry", self._carry, CLOSED, vmax=0.25, wmax=1.0, tol_pos=0.01, tol_rot=0.06,
                   max_steps=250, grip_fn=hold),
            # named outside the behaviour tree's holding phases: a washer that slips out of the pads while being
            # set down lands where it should anyway (a "slipped" recovery there restarted the whole leaf)
            MoveTo(P + "stage:setdown", self._lower, CLOSED, vmax=0.06, wmax=1.0, tol_pos=0.003, tol_rot=0.05,
                   max_steps=100, grip_fn=hold),  # slower set-down (0.12 m/s knocked the bolt with it)
            Grip(P + "stage:release", OPEN, min_steps=6, max_steps=30),
            Wait(P + "stage:settle", 4, OPEN),
            MoveTo(P + "stage:rise", self._rise, OPEN, vmax=0.15, tol_pos=0.006, tol_rot=0.1, max_steps=40),
        ] if self.stage else []
        return out + self.repick.phases()


def washer_on_bolt_phases(ex, sim, goal, prefix: str = "g0:"):
    bolt = goal.on
    heading = sim.env.fixture_pose.yaw + math.pi / 2

    def hover(s):
        tip, down = _bolt_axis(s, bolt)
        return tip - HOVER_ABOVE_TIP * down, heading

    def axis(s):
        tip, down = _bolt_axis(s, bolt)
        return tip - HOVER_ABOVE_TIP * down, down

    reo = Reorient(ex, sim, goal.part, Canon("washer_flat"), hover, prefix, tight=True)
    if part_of(sim, goal.part).thickness < THIN:
        lp = LevelPlace(ex, sim, goal, reo, prefix)
        out = reo.pick.phases()
        if reo.in_hand:  # a mid-task start: already gripped, start at the hover
            ex.start_phase = reo.P + "hover"
        else:
            bolt_part = part_of(sim, goal.on)  # (not `bolt`: hover() reads that name)
            if part_of(sim, goal.part).hole - bolt_part.diameter < TIGHT_FIT:
                d = float(np.linalg.norm(sim.part_pose(goal.part)[0][:2] - sim.part_pose(goal.on)[0][:2]))
                near = d < 0.13 and float(sim.part_pose(goal.part)[0][2]) < 0.02  # lying on the table by the bolt
                sr = StageRegrasp(ex, sim, goal, reo, lp, stage=not near)
                out = (out if not near else []) + sr.phases()
        return no_pause(out + lp.phases()), reo
    place = StraightPlace(ex, sim, goal.part, reo, axis, HOVER_ABOVE_TIP + ENGAGE, prefix, retreat=0.10)
    return no_pause(reo.phases() + place.phases()), reo


def washer_on_bolt_canonical(sim, goal) -> dict:
    bolt = goal.on
    heading = sim.env.fixture_pose.yaw + math.pi / 2

    def hover(s):
        tip, down = _bolt_axis(s, bolt)
        return tip - HOVER_ABOVE_TIP * down, heading

    def axis(s):
        tip, down = _bolt_axis(s, bolt)
        return tip - HOVER_ABOVE_TIP * down, down

    return dict(kind="washer_flat", hover=hover, axis=axis, depth=HOVER_ABOVE_TIP + ENGAGE,
                max_frac=0.5 * HOVER_ABOVE_TIP / (HOVER_ABOVE_TIP + ENGAGE))
