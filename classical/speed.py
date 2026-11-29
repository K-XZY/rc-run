from __future__ import annotations
SLOW_WORDS = ('descend', 'close', 'drop', 'preplace', 'release', 'push', 'insert', 'settle', 'place', 'steady', 'grip', 'squeeze', 'lower', 'setdown', 'topple', 'square', 'backoff', 'seat')
_APPLIED = {}

def apply(vscale: float=1.3, gain: float=0.5, flange: float=0.48, settle: float=0.05, tol_scale: float=1.5) -> None:
    if _APPLIED:
        return
    from scripted import core
    core.FLANGE_SPEED_MAX = flange
    orig = core.MoveTo.step

    def step(self, ex, sim):
        name = (self.name or '').split(':')[-1]
        fast = not any((w in name for w in SLOW_WORDS))
        if not fast:
            return orig(self, ex, sim)
        v0, g0, s0, t0 = (self.vmax, self.gain, self.settle, self.tol_pos)
        self.vmax, self.gain, self.settle, self.tol_pos = (v0 * vscale, max(g0, gain), max(s0, settle), t0 * tol_scale)
        try:
            return orig(self, ex, sim)
        finally:
            self.vmax, self.gain, self.settle, self.tol_pos = (v0, g0, s0, t0)
    core.MoveTo.step = step
    _APPLIED.update(vscale=vscale, gain=gain, flange=flange, settle=settle, tol_scale=tol_scale)
_DESC = {}

def apply_descent(scale: float=1.8) -> None:
    if _DESC:
        return
    from scripted import core
    orig = core.MoveTo.step

    def step(self, ex, sim):
        name = (self.name or '').split(':')[-1]
        if not name.endswith('descend'):
            return orig(self, ex, sim)
        v0 = self.vmax
        self.vmax = v0 * scale
        try:
            return orig(self, ex, sim)
        finally:
            self.vmax = v0
    core.MoveTo.step = step
    _DESC.update(scale=scale)
