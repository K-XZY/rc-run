"""Scripted (privileged-state) experts: a skill library composed per task from its goals.

    from scripted import make_expert
    ex = make_expert(sim)          # sim: rcsim.Sim, after sim.reset(seed); a new expert every episode
    while not ex.done: dq, g = ex.act(sim); sim.step(dq, g)

Composer (SequenceExpert): for each goal in order (sim.goals; the task's `ordered` keeps the listed order),
one sub-expert built from the live scene when its turn comes, then park. Tray goals pick the part
(scripted.pick.PickSkill), then place it:
    seat tray                      -> skills_tray.SortSkill
    seat tray, pose standing       -> skills_tray.StandSkill (picked near the tip)
    hole_vertical / hex_pocket     -> skills_fixture.skill_for(sim, goal, park=False)  (its own pick)
    goal.on (stacks), no seat      -> NotImplementedError
Decoys and clutter are never targeted; the pick yaw keeps the fingers clear of other parts.
The skill core is scripted.core (API documented at its top).
"""
from __future__ import annotations

import numpy as np

from .core import OPEN, VERSION, Park, PhaseExpert


def goal_form(sim, goal) -> str:
    seat = sim.env.seats.get(goal.seat) if goal.seat else None
    if not goal.seat and goal.on:
        return "washer_on_bolt"
    if goal.on and seat is not None and seat.kind == "hole_vertical":
        return "bolt_through_washer"
    if goal.on or seat is None:
        return "stack"
    if seat.kind == "tray":
        return "stand" if goal.pose == "standing" else "sort"
    return seat.kind  # hole_vertical | hex_pocket


class ComposedExpert(PhaseExpert):
    """Tray goals (sort, stand) and washer-on-bolt stacks, then park. two_part=True (default): Reorient to
    the canonical pre-place state + StraightPlace (phase names "reorient:..." / "place:..."); False: the
    first single-part skills. `labels` maps each goal part to its start state."""

    two_part = True

    def __init__(self, sim, goals=None, *, park: bool = True, first_index: int = 0):
        self._goals = list(sim.goals) if goals is None else list(goals)
        self._park, self._first = park, first_index
        super().__init__(sim)

    def plan(self, sim):
        from .pick import PickSkill, start_state
        goals = self._goals
        self.forms = [goal_form(sim, g) for g in goals]
        self.labels = {g.part: start_state(sim, g.part) for g in goals}
        phases = []
        self.skills = []
        for k, (goal, form) in enumerate(zip(goals, self.forms)):
            prefix = f"g{self._first + k}:"
            if self.two_part and form in ("sort", "stand"):
                from .skills_tray import sort_phases, stand_phases
                ph, reo = (sort_phases if form == "sort" else stand_phases)(self, sim, goal, prefix)
                self.skills.append((reo, None))
                phases += ph
                continue
            if self.two_part and form == "washer_on_bolt":
                from .skills_stack import washer_on_bolt_phases
                ph, reo = washer_on_bolt_phases(self, sim, goal, prefix)
                self.skills.append((reo, None))
                phases += ph
                continue
            pick = PickSkill(self, sim, goal.part, prefix, bolt_grip="tip" if form == "stand" else "mid")
            if form == "sort":
                from .skills_tray import SortSkill
                place = SortSkill(self, sim, goal, pick, prefix)
            elif form == "stand":
                from .skills_tray import StandSkill
                place = StandSkill(self, sim, goal, pick, prefix)
            else:
                raise NotImplementedError(f"goal {goal!r}: {form} is not a tray goal")
            self.skills.append((pick, place))
            phases += pick.phases() + place.phases()
        from .pick import part_of
        if any(part_of(sim, g.part).shape == "washer" for g in goals):
            for ph in phases:
                ph.fuse = False  # a washer goal's moves are never fused (core.SIM_FUSE)
        return phases + ([Park("park")] if self._park else [])


class _ParkOnly(PhaseExpert):
    def plan(self, sim):
        return [Park("park")]


class _Recover(PhaseExpert):
    """Lost part: open the hand and rise straight up to the carry height (all step guards apply). If the part
    rose with the open hand (stuck on one finger), wipe it off: lower it onto the table, slide the hand 8 cm
    sideways across the finger plane (the table holds the part back), and rise again."""

    STUCK_DIST = 0.06  # part centre this close to the pinch point after the rise, off the table: stuck on a finger

    def __init__(self, sim, reason: str, part: str | None = None):
        self.reason, self.part, self._sim = reason, part, sim
        super().__init__(sim)

    def _advance(self) -> None:
        super()._advance()
        # not stuck: done after the rise (the unstick moves would only stand still)
        if not self.done and self.phases[self.i].name.endswith("unstick:lower") and not self._part_stuck(self._sim):
            self.i = len(self.phases)
            self.done = True
            self.phase = "done"

    def _part_stuck(self, s) -> bool:
        if "_is_stuck" not in self.__dict__:
            stuck = False
            if self.part is not None:
                from .pick import lowest_z
                p, R = self.kin.fk(np.array(s.data.qpos[:6], float))
                pinch = p + 0.125 * R[:, 2]  # between the pads (Kin.fk is 12.5 cm up the approach from there)
                pos = np.asarray(s.part_pose(self.part)[0], float)
                stuck = bool(np.linalg.norm(pos - pinch) < self.STUCK_DIST and lowest_z(s, self.part) > 0.03)
            self._is_stuck = stuck
            if stuck:
                self.unstuck = getattr(self, "unstuck", 0) + 1
        return self._is_stuck

    def plan(self, sim):
        from .core import Grip, MoveTo
        from .pick import LIFT_Z, lowest_z

        def rise(s):
            if "_rise" not in self.__dict__:
                p, R = self.kin.fk(np.array(s.env.target, float))
                self._rise = (np.array([p[0], p[1], max(p[2] + 0.05, LIFT_Z)]), R)
            return self._rise

        def here(s):
            return self.kin.fk(np.array(s.env.target, float))

        def lower(s):  # the stuck part's lowest point 4 mm over the table
            if not self._part_stuck(s):
                return here(s)
            if "_lower" not in self.__dict__:
                p, R = self.kin.fk(np.array(s.env.target, float))
                self._lower = (p - np.array([0.0, 0.0, max(0.0, lowest_z(s, self.part) - 0.004)]), R)
            return self._lower

        def wipe(s):  # 8 cm sideways, across the finger plane
            if not self._part_stuck(s):
                return here(s)
            if "_wipe" not in self.__dict__:
                p, R = self._lower
                self._wipe = (p + 0.08 * R[:, 0], R)
            return self._wipe

        def rise2(s):
            if not self._part_stuck(s):
                return here(s)
            if "_rise2" not in self.__dict__:
                p, R = self._wipe
                self._rise2 = (np.array([p[0], p[1], LIFT_Z]), R)
            return self._rise2
        P = f"recover:{self.reason}:"
        return [Grip(P + "open", OPEN, min_steps=4, max_steps=20),
                MoveTo(P + "rise", rise, OPEN, vmax=0.25, tol_pos=0.02, tol_rot=0.2, max_steps=120),
                MoveTo(P + "unstick:lower", lower, OPEN, vmax=0.15, tol_pos=0.004, tol_rot=0.2, max_steps=120),
                MoveTo(P + "unstick:wipe", wipe, OPEN, vmax=0.10, tol_pos=0.006, tol_rot=0.2, max_steps=80),
                MoveTo(P + "unstick:rise", rise2, OPEN, vmax=0.25, tol_pos=0.02, tol_rot=0.2, max_steps=120)]


MAX_RECOVERIES = 3


class SequenceExpert:
    """One sub-expert per goal, in the task's goal order (an ordered task's order), each built from the
    live scene when its turn comes; then park. Tray goals: ComposedExpert; fixture goals:
    skills_fixture.skill_for. Unsupported goal forms raise NotImplementedError at construction."""

    version = VERSION

    def __init__(self, sim):
        self.goals = list(sim.goals)
        self.forms = [goal_form(sim, g) for g in self.goals]
        for g, f in zip(self.goals, self.forms):
            if f == "stack":
                raise NotImplementedError(f"goal {g!r}: stacks are not supported yet")
            if f in ("hole_vertical", "hex_pocket", "bolt_through_washer"):
                from .skills_fixture import skill_for  # noqa: F401  (ImportError -> caller sees it)
        self.k = -1
        self.sub = None
        self.done = False
        self.steps = 0
        self.recoveries = 0  # every recovery this episode (the recorder stores it)
        self._goal_recoveries = 0
        self._recover: "_Recover | None" = None
        self._hold_ref = None  # part position in the hand frame when the hold started
        self._kin = None
        self._failed: str | None = None
        self._retries = 0
        self._timeouts: list[str] = []
        self._next(sim)

    def _build(self, sim, k):
        goal, form = self.goals[k], self.forms[k]
        if form in ("sort", "stand", "washer_on_bolt"):
            return ComposedExpert(sim, [goal], park=False, first_index=k)
        if form == "bolt_through_washer":  # the fixture insert, its head coming to rest on the washer
            from .skills_fixture import InsertBolt
            return InsertBolt(sim, goal, park=False)
        from .skills_fixture import skill_for
        return skill_for(sim, goal, park=False)

    # ------------------------------------------------------------ recovery (lost or unseated part)
    def _holding(self) -> bool:
        """The composed skill is in a phase where the goal part must be in the hand: the reorient carry and
        hover, the staging carry and lower, the place drop."""
        if not isinstance(self.sub, ComposedExpert):
            return False  # fixture skills run their own place:recover
        ph = getattr(self.sub, "phase", "") or ""
        if "pick:" in ph:
            return False
        if ph.startswith("reorient:"):
            return ph.endswith((":carry", ":hover")) or ":stage:carry" in ph or ":stage:lower" in ph
        return ph.startswith("place:") and ph.endswith((":drop", ":steady"))

    def _lost(self, sim) -> str | None:
        """'empty' (closed on nothing), 'slipped' (moved > 3 cm in the hand), or None."""
        if self._kin is None:
            from .core import Kin
            self._kin = Kin(sim.model)
        goal = self.goals[self.k]
        if not self._holding():
            self._hold_ref = None
            return None
        p, R = self._kin.fk(np.array(sim.data.qpos[:6], float))
        pos, _ = sim.part_pose(goal.part)
        rel = R.T @ (pos - p)
        if self._hold_ref is None:
            self._hold_ref = rel
        if sim.obs is not None and float(sim.obs.gripper) < 0.07:
            return "empty"
        if float(np.linalg.norm(rel - self._hold_ref)) > 0.03:
            return "slipped"
        return None

    def _start_recovery(self, sim, reason: str) -> bool:
        import scripted as _pkg
        if self._goal_recoveries >= _pkg.MAX_RECOVERIES:
            self._failed = self._failed or f"recover:{reason}:limit"
            return False
        self._goal_recoveries += 1
        self.recoveries += 1
        self._hold_ref = None
        if self.sub is not None:
            self._retries += getattr(self.sub, "retries", 0)
            self._timeouts += list(getattr(self.sub, "timeouts", []))
        self._recover = _Recover(sim, reason)
        return True

    def _goal_met(self, sim, k) -> bool:
        goal = self.goals[k]
        for gs in sim.evaluate().goals:
            if gs.goal.part == goal.part and gs.goal.seat == goal.seat and gs.goal.on == goal.on:
                return bool(gs.pose_ok)
        return True

    def _next(self, sim):
        if self.sub is not None:
            self._failed = self._failed or getattr(self.sub, "failed", None)
            self._retries += getattr(self.sub, "retries", 0)
            self._timeouts += list(getattr(self.sub, "timeouts", []))
        self.k += 1
        self._goal_recoveries = 0
        if self.k < len(self.goals):
            self.sub = self._build(sim, self.k)
        elif self.k == len(self.goals):
            self.sub = _ParkOnly(sim)
        else:
            self.sub, self.done = None, True

    @property
    def phase(self) -> str:
        if self._recover is not None:
            return self._recover.phase if self._recover.phase.startswith("recover:") else \
                f"recover:{self._recover.reason}"
        if self.done or self.sub is None:
            return "done"
        ph = self.sub.phase
        if self.k >= len(self.goals) or ph.startswith(("reorient:", "place:", f"g{self.k}:")):
            return ph
        return f"g{self.k}:{ph}"

    @property
    def failed(self):
        return self._failed or (getattr(self.sub, "failed", None) if self.sub is not None else None)

    @property
    def retries(self) -> int:
        return self._retries + (getattr(self.sub, "retries", 0) if self.sub is not None else 0)

    @property
    def timeouts(self) -> list:
        return self._timeouts + (list(getattr(self.sub, "timeouts", [])) if self.sub is not None else [])

    def act(self, sim):
        self.steps += 1
        for _ in range(4):
            if self.done:
                return np.zeros(6), OPEN
            if self._recover is not None:  # open, rise, then re-plan the goal from the live state
                if not self._recover.done:
                    return self._recover.act(sim)
                self._recover = None
                self.sub = self._build(sim, self.k)
                continue
            if self.k < len(self.goals):
                reason = self._lost(sim)
                if reason and self._start_recovery(sim, reason):
                    continue
            if not self.sub.done:
                return self.sub.act(sim)
            # a goal's skill finished: re-plan it if its part is not in the seat (missed, bounced, knocked)
            if self.k < len(self.goals) and not self._goal_met(sim, self.k) and \
                    self._start_recovery(sim, "unseated"):
                continue
            self._next(sim)
        return np.zeros(6), OPEN


def make_expert(sim, *, composer: bool = True, tree: bool = True):
    """The expert for the episode loaded in `sim` (SequenceExpert). Raises NotImplementedError for
    unsupported goals. composer=False gives the dedicated BoltToTray for bolt_to_tray (the composed skills
    measured better: 39/40 against 14/16)."""
    task_id = getattr(sim.env.task_def, "task_id", "") or getattr(sim.env.task, "task_id", "")
    if task_id == "bolt_to_tray" and not composer:
        from .bolt_to_tray import BoltToTray
        return BoltToTray(sim)
    if tree:  # the behaviour tree (scripted.bt): condition-guarded per goal, re-ticked every step
        from .bt import BTExpert
        return BTExpert(sim)
    return SequenceExpert(sim)


__all__ = ["VERSION", "ComposedExpert", "PhaseExpert", "SequenceExpert", "goal_form", "make_expert"]
# make_expert(sim) returns scripted.bt.BTExpert; tree=False gives the plain SequenceExpert.
