"""Behaviour-tree expert: per goal, condition-guarded subtasks re-checked every tick from live privileged state.

    ex = BTExpert(sim)        # scripted.make_expert(sim) returns this; works from ANY state
    dq, g = ex.act(sim)       # Expert contract: version, done, phase, act; plus recoveries, failed

Tree (ticked every control step):

    for each goal in order (an ordered task: strictly in order; otherwise the first goal not placed):
        placed(goal)?            the engine's own geometric goal test (sim.evaluate() pose_ok) -> next goal
        else held(part)?         part between both finger pads (contact) and the hand not closed on nothing
            no  -> leaf PickPlace(goal) started from the live state (it picks the part from wherever it lies,
                   flat, on edge, leaning, fallen), and runs until its own end
            yes -> the leaf already running carries on (reorient / carry / place); a leaf started on a part
                   already in the hand begins at its canonical hover (Reorient in_hand) or partway down the drop
        guards every tick:
            a running leaf in a holding phase (carry, hover, staging, drop) whose part is no longer held for
            3 ticks -> abort: open, rise clear (all step guards), re-tick (a new leaf from the live state);
            a leaf that ended with its goal not placed -> re-tick (re-pick);
            a placed goal that is knocked out of its seat becomes un-placed and is redone (unordered tasks);
            at most MAX_RETRIES restarts per goal, then the expert gives up (done, failed set) and parks.
    all goals placed -> park, then done.

Leaves are the existing skills, wrapped, not rewritten: scripted.ComposedExpert (pick + Reorient +
StraightPlace for tray and washer-on-bolt goals) and skills_fixture (InsertBolt, SeatNut, WasherOverHole).
Decoys and clutter are never targeted (leaves only pick goal parts).

expert.phase = "<goal part>/<node>:<leaf phase>", node in {pick, reorient, place, recover:<reason>, park}.
"""
from __future__ import annotations

import numpy as np

from .core import OPEN, VERSION, Kin

MAX_RETRIES = 3
REPICK_CAP = 3  # re-picks of one goal's part (leaf retries and tree restarts together); then the goal is dropped
LOST_TICKS = 3
TAKEOVER_TICKS = 15  # ticks after construction with a two-sided limit on the change of dq
ACCEL_STEP = 0.012  # rad per tick: |dq| grows from 0 to the 0.045 cap over 4 ticks (0.2 s)


def _node(leaf_phase: str) -> str:
    if leaf_phase.startswith("recover:"):
        return "recover"
    if "pick:" in leaf_phase or "topple" in leaf_phase:
        return "pick"
    if leaf_phase.startswith("place:") or ":place" in leaf_phase:
        return "place"
    if leaf_phase.startswith("reorient:") or "stage:" in leaf_phase:
        return "reorient"
    return leaf_phase.split(":")[0] or "leaf"


class BTExpert:
    version = VERSION + "-bt"

    def __init__(self, sim):
        from . import goal_form
        self.goals = list(sim.goals)
        self.forms = [goal_form(sim, g) for g in self.goals]
        for g, f in zip(self.goals, self.forms):
            if f == "stack":
                raise NotImplementedError(f"goal {g!r}: stacks of this form are not supported yet")
            if f in ("hole_vertical", "hex_pocket", "bolt_through_washer"):
                from .skills_fixture import skill_for  # noqa: F401  (ImportError -> caller sees it)
        self.ordered = bool(getattr(sim.env.task, "ordered", False))
        self.kin = Kin(sim.model)
        self.done = False
        self.failed: str | None = None
        self.recoveries = 0
        self.retries = 0
        self._releases = 0
        self.picks: dict[int, int] = {}  # pick attempts per goal (entries into a pick:hover)
        self.abandoned: set[int] = set()
        self._leaf_phase = ""
        self.timeouts: list[str] = []
        self.steps = 0
        self.k: int | None = None  # goal the running leaf works on
        self.leaf = None
        self.recover = None
        self.park = None
        self.starts = [0] * len(self.goals)  # leaves started per goal
        self._lost_ticks = 0
        self._phase = "start"
        self.home = _Home(sim) if self._odd_arm(sim) else None  # DAgger / student states: unwind first

    def _odd_arm(self, sim) -> bool:
        """The arm is far from the configurations the skills plan from: the hand not pointing down within
        35 deg, the elbow nearly straight (J3 above -55 deg), J1 more than 60 deg from home, or the wrist on
        the other branch (wrist_2 below 0). A random or student policy leaves it there; the skills' local
        Cartesian follower then cannot reach the parts."""
        from rc_engine.embodiment import HOME_Q
        q = np.array(sim.data.qpos[:6], float)
        _p, R = self.kin.fk(q)
        down = float(-R[2, 2])
        return (down < np.cos(np.radians(35)) or q[2] > np.radians(-55) or abs(q[0] - HOME_Q[0]) > np.radians(60)
                or q[4] < 0.0)

    # ------------------------------------------------------------ conditions (live privileged state)
    def placed(self, sim, k: int, ev=None) -> bool:
        goal = self.goals[k]
        ev = ev if ev is not None else sim.evaluate()
        for gs in ev.goals:
            if gs.goal.part == goal.part and gs.goal.seat == goal.seat and gs.goal.on == goal.on:
                return bool(gs.pose_ok)
        return False

    def _base_standing(self, sim, k: int) -> bool:
        """The goal's base bolt stands tip up (its axis within 25 deg of vertical)."""
        base = self.goals[k].on
        if not base or base not in getattr(sim.env, "part_qpos", {}):
            return True
        try:
            pts = sim.env.bolt_points(base)
        except Exception:
            return True
        up = np.asarray(pts["tip"], float) - np.asarray(pts["under_head"], float)
        n = float(np.linalg.norm(up))
        return n < 1e-9 or float(up[2]) / n > np.cos(np.radians(25.0))

    def held(self, sim, k: int) -> bool:
        from .reorient import in_hand
        return in_hand(sim, self.goals[k].part) and float(sim.obs.gripper) > 0.07

    def _holding_phase(self) -> bool:
        """The running leaf is in a phase where its part must be in the hand."""
        from . import ComposedExpert
        if self.leaf is None or not isinstance(self.leaf, ComposedExpert):
            return False  # fixture leaves run their own place:recover
        ph = getattr(self.leaf, "phase", "") or ""
        if "pick:" in ph:
            return False
        if ph.startswith("reorient:"):
            return ph.endswith((":carry", ":hover")) or ":stage:carry" in ph or ":stage:lower" in ph
        return ph.startswith("place:") and ph.endswith((":drop", ":steady"))

    # ------------------------------------------------------------ tree
    def _goal_to_work(self, sim, ev) -> int | None:
        for k in range(len(self.goals)):
            if k in self.abandoned:
                if self.ordered:
                    return None  # an ordered task cannot skip a goal
                continue
            if not self.placed(sim, k, ev):
                return k
            # an ordered task never goes back to an earlier goal it has placed
        return None

    def _build_leaf(self, sim, k: int):
        """The leaf for goal k. With the S3 levers on (core.SIM_RETIME / SIM_FUSE), a fragile goal (core.s3_fragile)
        and every goal built while another fragile goal is still unplaced keep base timings (core.S3_OFF): the
        fragile placement then starts from the arm state and scene it has without the levers."""
        from . import core
        if not (core.SIM_RETIME or core.SIM_FUSE):
            return self._build_leaf_plain(sim, k)
        from .pick import part_of
        ev = sim.evaluate()
        off = core.s3_fragile(part_of(sim, self.goals[k].part)) or any(
            j != k and core.s3_fragile(part_of(sim, g.part)) and not self.placed(sim, j, ev)
            for j, g in enumerate(self.goals))
        prev, core.S3_OFF = core.S3_OFF, off
        try:
            leaf = self._build_leaf_plain(sim, k)
        finally:
            core.S3_OFF = prev
        if off:
            leaf.s3_off = True
        return leaf

    def _build_leaf_plain(self, sim, k: int):
        from . import ComposedExpert
        goal, form = self.goals[k], self.forms[k]
        if form in ("sort", "stand", "washer_on_bolt"):
            return ComposedExpert(sim, [goal], park=False, first_index=k)
        if form == "bolt_through_washer":
            from .skills_fixture import InsertBolt
            return InsertBolt(sim, goal, park=False)
        from .skills_fixture import skill_for
        return skill_for(sim, goal, park=False)

    def _restart(self, sim, k: int, reason: str | None) -> bool:
        """Start a new leaf for goal k from the live state (`reason` set: a retry). False when spent."""
        if self.starts[k] >= 1 + MAX_RETRIES:
            self.failed = self.failed or f"{self.goals[k].part}/{reason or 'start'}:limit"
            return False
        if reason is not None:
            self.recoveries += 1
        self._fold_leaf()
        self.starts[k] += 1
        self.k = k
        self._lost_ticks = 0
        self._reason = reason
        self.leaf = self._build_leaf(sim, k)
        from . import core
        if core.SIM_GRIP_CLEAR:  # for the simulation-only release timing (core.release_early): goals still to come
            ev = sim.evaluate()
            self.leaf.sim_more_goals = any(j != k and j not in self.abandoned and not self.placed(sim, j, ev)
                                           for j in range(len(self.goals)))
        return True

    def _fold_leaf(self):
        if self.leaf is not None:
            self.retries += getattr(self.leaf, "retries", 0)
            self.timeouts += list(getattr(self.leaf, "timeouts", []))
        self.leaf = None

    def _start_recover(self, sim, reason: str):
        from . import _Recover
        part = self.goals[self.k].part if self.k is not None else None
        self._fold_leaf()
        self.recover = _Recover(sim, reason, part)

    def _give_up(self, sim):
        from . import _ParkOnly
        self._fold_leaf()
        self.park = self.park or _ParkOnly(sim)

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def dart_scale(self) -> float:
        """Suggested DART noise scale for the current tick: 0 during a seat's final alignment and drop (the
        canonical pre-place hover of a precision seat, every place:* phase, fixture pre-place), 1 elsewhere.
        Noise there knocks a washer off a shank tip or a bolt off a bore mouth (tg017 8/20, tg021 0/20 at
        sigma 0.005 with noise everywhere)."""
        ph = self._phase
        if "/place:" in ph or "place:" in ph.split("/", 1)[-1][:12] or "preplace" in ph:
            return 0.0
        reo_tight = getattr(getattr(self.leaf, "skills", [[None]])[0][0], "tight", False) if self.leaf else False
        if reo_tight and ph.endswith(":hover") and "pick:" not in ph:
            return 0.0
        return 1.0

    def _set_phase(self, k, leaf_phase: str, node: str | None = None):
        who = f"g{k}:{self.goals[k].part}" if k is not None and k < len(self.goals) else "all"
        self._phase = f"{who}/{node or _node(leaf_phase)}:{leaf_phase}"

    def act(self, sim) -> tuple[np.ndarray, float]:
        dq, g = self._tick(sim)
        return self._ramp(sim, np.asarray(dq, float)), g

    def _ramp(self, sim, dq: np.ndarray) -> np.ndarray:
        """Acceleration limit: per joint, |dq| may grow by at most ACCEL_STEP per tick (slowing down is not
        limited). Speed caps alone let the servo overshoot at a step start (a 0.53 m/s flange peak under a
        0.40 cap). The result goes back through the step guards."""
        last = getattr(self, "_last_dq", None)
        if last is None:  # taking over a moving arm (DAgger, a student's state): start from its velocity
            last = np.array(sim.data.qvel[:6], float) * 0.05
        if self.steps <= TAKEOVER_TICKS:
            # the first ticks after construction change dq by at most 2 x ACCEL_STEP per tick either way, so
            # an arm handed over in motion is slowed and turned smoothly (an abrupt reversal spiked the
            # flange past 0.6 m/s)
            dq = last + np.clip(dq - last, -2 * ACCEL_STEP, 2 * ACCEL_STEP)
        grow = np.abs(dq) > np.abs(last) + ACCEL_STEP
        same = np.sign(dq) == np.sign(last)
        cap = np.where(same, np.abs(last) + ACCEL_STEP, ACCEL_STEP)
        out = np.where(grow, np.sign(dq) * np.minimum(np.abs(dq), cap), dq)
        out = self.kin.limit(np.array(sim.env.target, float), out) if getattr(sim.env, "target", None) is not None \
            else out
        self._last_dq = out
        return out

    def _tick(self, sim) -> tuple[np.ndarray, float]:
        self.steps += 1
        for _ in range(5):
            if self.done:
                return np.zeros(6), OPEN
            if self.home is not None:  # unwind an odd arm: rise, open, joint move to the reset pose
                if not self.home.done:
                    dq, g = self.home.act(sim)
                    self._set_phase(None, self.home.phase, "home")
                    return dq, g
                self.home = None
                continue
            if self.recover is not None:  # open, rise clear; then re-tick
                if not self.recover.done:
                    dq, g = self.recover.act(sim)
                    self._set_phase(self.k, self.recover.phase, f"recover:{self.recover.reason}")
                    return dq, g
                self.recover = None
                continue
            if self.park is not None:  # all goals placed, or given up
                if not self.park.done:
                    dq, g = self.park.act(sim)
                    self._set_phase(None, "park", "park")
                    return dq, g
                self.done = True
                continue
            if self.leaf is not None and not self.leaf.done:
                # guard: during the leaf's holding phases its part must stay in the hand
                if self._holding_phase():
                    self._lost_ticks = 0 if self.held(sim, self.k) else self._lost_ticks + 1
                    if self._lost_ticks >= LOST_TICKS:
                        reason = "empty" if float(sim.obs.gripper) < 0.07 else "slipped"
                        self._pending = reason
                        self._start_recover(sim, reason)
                        continue
                lp = getattr(self.leaf, "phase", "") or ""
                if lp.endswith("pick:hover") and not self._leaf_phase.endswith("pick:hover"):
                    self.picks[self.k] = self.picks.get(self.k, 0) + 1
                    if self.picks[self.k] > 1 + REPICK_CAP:  # the same pick keeps failing: stop looping on it
                        self.failed = self.failed or f"{self.goals[self.k].part}/repick:limit"
                        self.abandoned.add(self.k)
                        self._fold_leaf()
                        self._leaf_phase = ""
                        self._start_recover(sim, "abandon")
                        continue
                self._leaf_phase = lp
                dq, g = self.leaf.act(sim)
                self._set_phase(self.k, getattr(self.leaf, "phase", ""))
                return dq, g
            # no leaf running (start, leaf ended, or aborted): re-tick from the live state
            ev = sim.evaluate()
            k = self._goal_to_work(sim, ev)
            # Still holding another goal's part (a mid-task start whose part settled into its seat in the
            # hand, a leaf that ended closed): let go first, open and rise straight up. Moving off with it
            # gripped yanked a seated bolt out and sprang free (0.69 m/s TCP, protective stops on tg025).
            other = [j for j in range(len(self.goals)) if j != k and self.held(sim, j)]
            if other and self._releases < 2:
                self._releases += 1
                self._start_recover(sim, "release")
                continue
            if k is None:
                self._give_up(sim)  # everything placed: park
                continue
            if self.starts[k] == 0:
                reason = None
            elif getattr(self, "_pending", None):
                reason = self._pending
            else:
                reason = "unplaced"  # its leaf ended but the goal is not met (missed, bounced, knocked out)
            self._pending = None
            if self.forms[k] == "washer_on_bolt" and not self._base_standing(sim, k):
                # the washer skills need the bolt standing on its head (a random or student policy can knock it
                # over: tg017 seed 2 after a random prefix); no skill re-stands it yet, so drop the goal now
                # rather than re-pick the washer against a bolt it cannot go on
                self.failed = self.failed or f"{self.goals[k].part}/base_not_standing"
                self.abandoned.add(k)
                continue
            if not self._restart(sim, k, reason):
                self._give_up(sim)
            continue
        return np.zeros(6), OPEN


class _Home:
    """Rise straight up with the hand open, then a joint move to the reset pose (HOME_Q)."""

    def __new__(cls, sim):
        from .core import Grip, MoveJ, MoveTo, PhaseExpert
        from rc_engine.embodiment import HOME_Q

        class Home(PhaseExpert):
            def plan(self, sim):
                def rise(s):
                    if "_rise" not in self.__dict__:
                        p, R = self.kin.fk(np.array(s.env.target, float))
                        self._rise = (np.array([p[0], p[1], max(p[2], 0.30)]), R)
                    return self._rise
                return [Grip("home:open", OPEN, min_steps=2, max_steps=15),
                        MoveTo("home:rise", rise, OPEN, vmax=0.25, tol_pos=0.02, tol_rot=0.3, max_steps=80),
                        MoveJ("home:joints", tuple(HOME_Q), OPEN, max_steps=200)]
        return Home(sim)
