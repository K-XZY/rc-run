"""Faster transit for the behaviour-tree expert: the free moves (hover, carry, lift, transit, turn, over, retreat,
rise, park) run at a higher Cartesian speed and a firmer approach gain; every contact phase (descend, close, drop,
preplace, release, push, insert, settle, place) keeps the expert's own settings. The commanded flange cap is raised
from 0.40 to FLANGE m/s; the policy's governor cap is set separately (the hard stop is 0.6 m/s instantaneous)."""
from __future__ import annotations

SLOW_WORDS = ("descend", "close", "drop", "preplace", "release", "push", "insert", "settle", "place", "steady",
              "grip", "squeeze", "lower", "setdown", "topple", "square", "backoff", "seat")
_APPLIED = {}


def apply(vscale: float = 1.3, gain: float = 0.5, flange: float = 0.48, settle: float = 0.05,
          tol_scale: float = 1.5) -> None:
    if _APPLIED:
        return
    from scripted import core
    core.FLANGE_SPEED_MAX = flange
    orig = core.MoveTo.step

    def step(self, ex, sim):
        name = (self.name or "").split(":")[-1]
        fast = not any(w in name for w in SLOW_WORDS)
        if not fast:
            return orig(self, ex, sim)
        v0, g0, s0, t0 = self.vmax, self.gain, self.settle, self.tol_pos
        # a free move need not wait for the arm to settle (the next phase re-targets from where it is)
        self.vmax, self.gain, self.settle, self.tol_pos = v0 * vscale, max(g0, gain), max(s0, settle), t0 * tol_scale
        try:
            return orig(self, ex, sim)
        finally:
            self.vmax, self.gain, self.settle, self.tol_pos = v0, g0, s0, t0

    core.MoveTo.step = step
    _APPLIED.update(vscale=vscale, gain=gain, flange=flange, settle=settle, tol_scale=tol_scale)


_DESC = {}


def apply_descent(scale: float = 1.8) -> None:
    """Faster grasp descents: vmax x scale for phases named *descend (the MoveTo approach is proportional within
    ~vmax*dt/gain of the target, so only the far part of the descent speeds up; the last 1-2 cm are unchanged)."""
    if _DESC:
        return
    from scripted import core
    orig = core.MoveTo.step

    def step(self, ex, sim):
        name = (self.name or "").split(":")[-1]
        if not name.endswith("descend"):
            return orig(self, ex, sim)
        v0 = self.vmax
        self.vmax = v0 * scale
        try:
            return orig(self, ex, sim)
        finally:
            self.vmax = v0

    core.MoveTo.step = step
    _DESC.update(scale=scale)
