from __future__ import annotations
import base64
import io
import os
import sys
import math
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / 'sim', HERE.parent / 'sim' / 'datagen'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
MAX_DQ = 0.05

def _decode(b64: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB'))

def _match_scene(prior, new):
    import copy
    if prior is None:
        return new
    out = copy.copy(new)
    used, parts = (set(), [])
    for pp in prior.parts:
        best, bd = (-1, 0.25)
        for j, npart in enumerate(new.parts):
            if j in used or npart.part != pp.part:
                continue
            dd = float(np.linalg.norm(np.asarray(npart.pos[:2]) - np.asarray(pp.pos[:2])))
            if dd < bd:
                best, bd = (j, dd)
        if best >= 0:
            used.add(best)
            parts.append(new.parts[best])
        else:
            q = copy.copy(pp)
            q.conf = 0.0
            parts.append(q)
    out.parts = parts
    return out

def _reset_grasp_yaw(root, part: str, depth: int=6) -> int:
    seen, n, stack = (set(), 0, [(root, 0)])
    while stack:
        o, dpt = stack.pop()
        if id(o) in seen or dpt > depth:
            continue
        seen.add(id(o))
        if isinstance(o, (list, tuple)):
            stack += [(x, dpt + 1) for x in o]
            continue
        if isinstance(o, dict):
            stack += [(x, dpt + 1) for x in o.values()]
            continue
        d = getattr(o, '__dict__', None)
        if d is None or type(o).__module__.startswith(('mujoco', 'numpy', 'rc_engine')):
            continue
        if '_yaw' in d and d.get('name') == part and (d['_yaw'] is not None):
            o._yaw = None
            n += 1
        stack += [(v, dpt + 1) for k, v in d.items() if not k.startswith('__')]
    return n

def _quat_mul_wxyz(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

def _heading_delta(q_from, q_to):
    import mujoco
    Ra, Rb = (np.zeros(9), np.zeros(9))
    mujoco.mju_quat2Mat(Ra, np.asarray(q_from, float))
    mujoco.mju_quat2Mat(Rb, np.asarray(q_to, float))
    Ra, Rb = (Ra.reshape(3, 3), Rb.reshape(3, 3))
    k = int(np.argmax([np.linalg.norm(Ra[:2, i]) for i in range(2)]))
    a, b = (Ra[:2, k], Rb[:2, k])
    if np.linalg.norm(a) < 0.3 or np.linalg.norm(b) < 0.3:
        return None
    d = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0])
    return float((d + np.pi) % (2 * np.pi) - np.pi)

def copy_scene_one(scene, j, part):
    import copy
    out = copy.deepcopy(scene)
    out.parts[j] = part
    return out

def _require_eval():
    if os.environ.get('RC_CLASSICAL_PRIVILEGED_EVAL') != '1':
        raise RuntimeError('privileged state requested outside offline evaluation')

class ClassicalPolicy:
    GRIP_TOL = 0.06
    GRIP_EMPTY = 0.1
    GRIP_CALLS = 2
    MAX_RESYNC = 6
    UNWIND_ERR = 0.03
    PERCEPTION_BUDGET_S = 30.0
    DONE_WAIT = 24
    LOOK_Q = np.array([-3.1783, -1.6369, -1.8017, -1.2738, 1.5708, 0.356])
    LOOK_VMAX = 0.04
    LOOK_SETTLE = 4
    REFINE_PHASES = (':pick:descend', 'reorient:descend', ':repick:descend')
    REFINE_EACH_DESCENT = True
    REFINE_EACH_DESCENT_KINDS = ('bolt',)
    DESCENT_REFINE2 = 10
    REFINE2_MAX_JUMP = 0.01
    REFINE_MAX_JUMP = 0.03
    REFINE_MAX_JUMP_CONF = 0.08
    REFINE_MIN_CONF = 0.5
    REFINE_XY_ONLY = 0.003
    DWELL = True
    DWELL_FORCE = False
    DWELL_START_DIFF = 0.05
    DWELL_TOL = 0.01
    DWELL_STILL = 0.006
    DWELL_HOLD = 2
    DWELL_MAX = 30
    DWELL_MOVE = 0.0001
    GRIP_PHASES = ('close', 'release', 'open', 'grip')
    FORCE_GOV = True
    FORCE_GOV_SIM = False
    FORCE_CAP = 100.0
    FORCE_HOLD = 4
    SIM_FORCE_GUARD = True
    SIM_FORCE_GUARD_CAP = 120.0
    START_SYNC_ERR = 0.005
    REAL_TRAY_BLOCK_CLEAR = 0.02
    REAL_TRAY_BLOCK_CLEAR_FLAT = 0.035
    SIM_FAST = True
    SIM_FUSE = True
    SIM_FAST_TURN = False

    def __init__(self, chunk: int=16, verbose: bool=False, resync: str='perc', look: bool=True, hover_refine: bool=True, refine_twice: bool=True, reyaw: bool=False, speed: float=0.0, crosscheck: bool=True, unwind: bool=True, bolt_drop: float=0.0, descent: float=0.0):
        self.chunk = int(chunk)
        self.use_look = bool(look)
        self.use_hover_refine = bool(hover_refine)
        self.refine_twice = bool(refine_twice)
        self.reyaw = bool(reyaw)
        self.crosscheck = bool(crosscheck)
        self.unwind = bool(unwind)
        if descent > 0:
            import speed as _speed
            _speed.apply_descent(scale=float(descent))
        if bolt_drop > 0:
            import scripted.skills_fixture as _sf
            _sf.BOLT_RELEASE_ABOVE = float(bolt_drop)
        self.speed = float(speed)
        if self.speed > 0:
            import speed as _speed
            _speed.apply(vscale=self.speed)
        self.resync_mode = resync
        self.verbose = verbose
        self._oracle = None
        self._noise = None
        self.reset()

    def reset(self):
        self.episode_id = None
        self.twin = None
        self.expert = None
        self.gov = None
        self.last_step = -1
        self.cache: dict[tuple, dict] = {}
        self.diag: list[dict] = []
        self.t_build = 0.0
        self.done = False
        self.failed = None
        self.last_g = 1.0
        self.grip_bad = 0
        self.done_step = None
        self.resyncs: list[dict] = []
        self.look_state = None
        self.look_held = 0
        self.look_steps = 0
        self.refined: dict[str, int] = {}
        self.descend_steps: dict[str, int] = {}
        self._prev_phase = ''
        self.tcp_caps, self.tcp_peak = (0, 0.0)
        self.pending_refine: str | None = None
        self.refines: list[dict] = []
        self.unwinds = 0
        self.real = False
        self.maybe_real = False
        self._moved0 = None
        self._deferred = None
        self._dwell_on = None
        self.dwell_unlike = None
        self.start_synced = None
        self._fgov_on = None
        self._twin_f = 0.0
        self._fgov_left = 0
        self.force_holds = 0
        self.force_guards = 0
        self._grip_seen = False
        self._dwell_prev = None
        self._dwell_steps = 0
        self.dwells: list[dict] = []

    def attach_oracle(self, real_sim, noise=None):
        if real_sim is not None:
            _require_eval()
        self._oracle, self._noise = (real_sim, noise)

    def refine(self, images, proprio, prior, full: bool=True):
        if getattr(self, '_refine_hook', None) is not None:
            return self._refine_hook(images, proprio, prior)
        if not full:
            from classical.perception import refine
            return refine(images, proprio, prior, None)
        if getattr(self, 'real', False):
            from classical.perception import refine
            return refine(images, proprio, prior, None)
        from classical.perception import estimate_scene
        new = estimate_scene(images, None, proprio, None)
        if self.REFINE_TABLE_BOUNDS and (not self.maybe_real):
            new.parts = [p for p in new.parts if self.TABLE_X[0] <= float(p.pos[0]) <= self.TABLE_X[1] and self.TABLE_Y[0] <= float(p.pos[1]) <= self.TABLE_Y[1]]
        self._raw_new = new
        out = _match_scene(prior, new)
        out.fixture_xy, out.fixture_yaw = (np.asarray(prior.fixture_xy, float), float(prior.fixture_yaw))
        return out

    def _resync(self, env: dict, reason: str, step: int):
        if len(self.resyncs) >= self.MAX_RESYNC or self.resync_mode == 'off' or self._over_budget():
            return
        images = {c: _decode(v) for c, v in env['images'].items()}
        prior = self.twin.current_scene(self.scene) if getattr(self, 'scene', None) is not None else None
        self._raw_new = None
        try:
            scene = self.refine(images, env['proprio'], prior, full=True)
        except Exception as exc:
            self.resyncs.append({'step': step, 'reason': reason, 'error': f'{type(exc).__name__}: {exc}'[:120]})
            return
        rematch = []
        if reason == 'not_done' and self.PARK_REMATCH and (not self.maybe_real):
            try:
                rematch = self._rematch_goals(scene, prior, getattr(self, '_raw_new', None))
            except Exception as exc:
                rematch = [f'error {type(exc).__name__}: {exc}'[:80]]
            if rematch and (not rematch[0].startswith('error')):
                self._sim_fast(True)
                self._sim_fast_turn(True)
                self._sim_grip(True)
                self._sim_sort(True)
                self._fgov_on = bool(self.FORCE_GOV)
        real_g = float(env['proprio']['gripper'])
        skip = self.twin.held_parts() if real_g > 0.07 and reason != 'grip' else set()
        skip = set(skip) | {self.twin.scene_names[j] for j, pe in enumerate(scene.parts) if j < len(self.twin.scene_names) and getattr(pe, 'conf', 1.0) <= 0.0}
        moved = self.twin.apply_scene(scene, skip=skip)
        from scripted import make_expert
        self.expert = make_expert(self.twin.sim)
        rec = {'step': step, 'reason': reason, 'moved': moved}
        if rematch:
            rec['rematch'] = rematch
        self.resyncs.append(rec)
    PARK_REMATCH = True
    REFINE_TABLE_BOUNDS = True
    REMATCH_STEAL_MOVE = 0.03
    REMATCH_FIXTURE_CLEAR = 0.06

    def _rematch_goals(self, scene, prior, new) -> list:
        import copy
        if new is None or prior is None:
            return []
        names = self.twin.scene_names
        goals = {g.part for g in getattr(self.twin.sim, 'goals', [])}

        def shape(kit) -> str:
            return str(kit).split('_', 1)[0]

        def d2(a, b) -> float:
            return float(np.linalg.norm(np.asarray(a[:2], float) - np.asarray(b[:2], float)))
        used = {id(p) for p in scene.parts}
        fp = getattr(self.twin.env, 'fixture_pose', None)
        sizes = (12, 16, 20, 24, 30, 33, 36)

        def msize(kit):
            import re
            m = re.match('[a-z]+_m(\\d+)', str(kit))
            return int(m.group(1)) if m else None

        def near_size(a, b) -> bool:
            sa, sb = (msize(a), msize(b))
            if sa is None or sb is None or sa not in sizes or (sb not in sizes):
                return sa == sb
            return abs(sizes.index(sa) - sizes.index(sb)) <= 1

        def clear(p) -> bool:
            x, y = (float(p.pos[0]), float(p.pos[1]))
            if not (self.TABLE_X[0] <= x <= self.TABLE_X[1] and self.TABLE_Y[0] <= y <= self.TABLE_Y[1]):
                return False
            try:
                return fp is None or fp.distance(np.asarray(p.pos[:2], float)) > self.REMATCH_FIXTURE_CLEAR
            except Exception:
                return False
        out = []
        for j, pe in enumerate(scene.parts):
            n = names[j] if j < len(names) else ''
            if n not in goals or getattr(pe, 'conf', 1.0) > 0.0:
                continue
            here = np.asarray(pe.pos, float)
            cands = [(d2(p.pos, here), p, None) for p in new.parts if id(p) not in used and shape(p.part) == shape(pe.part) and near_size(p.part, pe.part) and clear(p)]
            if not cands:
                for k, qk in enumerate(scene.parts):
                    nk = names[k] if k < len(names) else ''
                    if k == j or nk in goals or getattr(qk, 'conf', 1.0) <= 0.0 or (shape(qk.part) != shape(pe.part)) or (k >= len(prior.parts)):
                        continue
                    if d2(qk.pos, prior.parts[k].pos) > self.REMATCH_STEAL_MOVE and clear(qk) and near_size(qk.part, pe.part):
                        cands.append((d2(qk.pos, here), qk, k))
            if not cands:
                continue
            _d, best, k = min(cands, key=lambda c: c[0])
            q = copy.copy(best)
            q.part, q.conf = (pe.part, max(float(getattr(best, 'conf', 0.5)), 0.5))
            scene.parts[j] = q
            used.add(id(best))
            if k is not None:
                back = copy.copy(prior.parts[k])
                back.conf = 0.0
                scene.parts[k] = back
            fd = fp.distance(np.asarray(best.pos[:2], float)) if fp is not None else -1.0
            out.append(f'{n}<-{best.part}' + (f' (from {names[k]})' if k is not None else '') + f' @{float(best.pos[0]):.3f},{float(best.pos[1]):.3f},{float(best.pos[2]):.3f} fix{fd:.3f}' + f' was {float(here[0]):.3f},{float(here[1]):.3f}')
        return out
    TABLE_X = (0.3, 1.2)
    TABLE_Y = (-0.75, 0.65)

    def perceive(self, images, goal, proprio, expect=None):
        from classical.perception import estimate_scene
        if getattr(self, '_perceive_hook', None) is not None:
            return self._perceive_hook(images, goal, proprio, expect, estimate_scene)
        sc = estimate_scene(images, goal, proprio, expect)
        keep = [p for p in sc.parts if self.TABLE_X[0] <= float(p.pos[0]) <= self.TABLE_X[1] and self.TABLE_Y[0] <= float(p.pos[1]) <= self.TABLE_Y[1]]
        if len(keep) != len(sc.parts):
            self.diag.append({'off_table': [(p.part, [round(float(v), 3) for v in p.pos[:2]]) for p in sc.parts if all((p is not k for k in keep))]})
            sc.parts = keep
        self._dedupe(sc)
        return sc
    DEDUPE_MAX = 0.015

    def _dedupe(self, sc) -> None:
        import re
        parts, drop = (list(sc.parts), set())
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a, b = (parts[i], parts[j])
                if i in drop or j in drop or a.part != b.part:
                    continue
                m = re.search('_m(\\d+)', a.part)
                lim = min(self.DEDUPE_MAX, 0.00075 * float(m.group(1))) if m else self.DEDUPE_MAX
                if float(np.linalg.norm(np.asarray(a.pos[:2], float) - np.asarray(b.pos[:2], float))) < lim:
                    drop.add(j if float(getattr(a, 'conf', 1.0)) >= float(getattr(b, 'conf', 1.0)) else i)
        if drop:
            self.diag.append({'dedupe': [(parts[k].part, [round(float(v), 4) for v in parts[k].pos[:2]], round(float(getattr(parts[k], 'conf', 1.0)), 2)) for k in sorted(drop)]})
            sc.parts = [p for k, p in enumerate(parts) if k not in drop]
    GROUND_MOVED = True
    GROUND_MOVED_D = 0.03

    def _goal_moved(self, scene, images, goal):
        if not self.GROUND_MOVED or self.maybe_real or self.real or (not self.crosscheck) or (scene is None):
            return None
        try:
            if images and goal:
                from classical import goalcheck
                mv = [float(v) for v in goalcheck.observe(scene, images, goal).moved]
                self._moved0 = [(p.part.split('_')[0], np.asarray(p.pos[:2], float), v) for p, v in zip(scene.parts, mv)]
                self.diag.append({'moved0': [(p.part, None if math.isnan(v) else round(v, 2)) for p, v in zip(scene.parts, mv)]})
                return mv
            ref = getattr(self, '_moved0', None)
            if not ref:
                return None
            out = []
            for p in scene.parts:
                kind, xy = (p.part.split('_')[0], np.asarray(p.pos[:2], float))
                near = [(float(np.linalg.norm(xy - q)), v) for k, q, v in ref if k == kind]
                d, v = min(near, key=lambda t: t[0]) if near else (1.0, float('nan'))
                out.append(v if d <= self.GROUND_MOVED_D else float('nan'))
            return out
        except Exception as exc:
            self.diag.append({'moved_error': f'{type(exc).__name__}: {exc}'[:160]})
            return None

    def parse(self, instruction, scene, images=None, goal=None):
        if getattr(self, '_parse_hook', None) is not None:
            return self._parse_hook(instruction, scene)
        from classical.taskspec import parse
        try:
            moved = self._goal_moved(scene, images, goal)
            spec = parse(instruction, scene) if moved is None else parse(instruction, scene, moved=moved)
        except Exception as exc:
            spec = None
            self.diag.append({'parse_error': f'{type(exc).__name__}: {exc}'[:160]})
        if getattr(self, 'real', False):
            if spec is None:
                raise RuntimeError('no parse on the real arm')
            return spec
        if spec is not None and spec.goals:
            if images and goal and self.crosscheck:
                try:
                    from classical import goalcheck
                    spec2, chk, _ev = goalcheck.check_and_fix(spec, scene, images, goal)
                    if spec2 is not None and spec2.goals and (len(spec2.goals) == len(spec.goals)) and (len(set((g.part for g in spec2.goals))) == len(spec2.goals)):
                        changed = [(g.part, g.seat, g.on, g.pose) for g in spec2.goals] != [(g.part, g.seat, g.on, g.pose) for g in spec.goals]
                        self.diag.append({'crosscheck': round(float(getattr(chk, 'score', 0.0)), 3), 'changed': changed})
                        return spec2
                except Exception as exc:
                    self.diag.append({'crosscheck_error': f'{type(exc).__name__}: {exc}'[:160]})
            return spec
        if images and goal:
            try:
                from classical import goalcheck
                spec2, src = goalcheck.fallback(spec, scene, images, goal)
                self.diag.append({'spec_from': src})
                if spec2 is not None and spec2.goals:
                    return spec2
            except Exception as exc:
                self.diag.append({'fallback_error': f'{type(exc).__name__}: {exc}'[:160]})
        if spec is None:
            raise RuntimeError('no task from the instruction or the goal views')
        return spec

    def _build(self, env: dict):
        t0 = time.time()
        from twin import Twin
        if self._oracle is not None:
            self.twin = Twin.clone(self._oracle, self._noise)
        else:
            images = {c: _decode(v) for c, v in env['images'].items()}
            goal = {c: _decode(v) for c, v in (env.get('goal') or {}).items()}
            self.home_images, self.goal_images = (images, goal)
            t1 = time.time()
            self.scene = self.perceive(images, goal, env['proprio'], None)
            self.scene0 = self.scene
            self.real = bool(getattr(self.scene, 'real', False))
            self.maybe_real = bool(getattr(self.scene, 'maybe_real', False)) or self.real
            self._tray_clear(self.real)
            self._sim_fast(self.maybe_real)
            self._sim_fast_turn(self.maybe_real)
            self._sim_grip(self.maybe_real)
            self._sim_sort(self.maybe_real)
            self._sim_washer(self.maybe_real)
            self._real_edge(self.maybe_real)
            import scripted.skills_fixture as _sf
            _sf.SIDE_INSERT_SIM = not self.maybe_real
            import scripted.bt as _bt
            if hasattr(_bt, 'LEAN_LAST_SIM'):
                _bt.LEAN_LAST_SIM = not self.maybe_real
            _sf.NUTTOPPLE_SIM = not self.maybe_real
            self._sim_washer_soft(self.maybe_real)
            _sf.M24SEAT_SIM = not self.maybe_real
            _sf.STALLFIX_SIM = not self.maybe_real
            if self.real:
                self.crosscheck = False
                self.diag.append({'real': True})
                self._real_sizes(env.get('task_id', ''))
            t2 = time.time()
            self.spec = self.parse(env.get('instruction', ''), self.scene, images, goal)
            t3 = time.time()
            self.twin, self.spec, self.scene = self._twin_with_fallbacks(self.spec, self.scene, images, goal)
            self._sim_grip_tray()
            self.t_parts = {'perceive': round(t2 - t1, 3), 'parse': round(t3 - t2, 3), 'twin': round(time.time() - t3, 3)}
            if self.use_look and (not self.real):
                self.look_state = 'go'
        if self._oracle is not None:
            self._sim_fast(False)
            self._sim_fast_turn(False)
            self._sim_grip(False)
            self._sim_sort(False)
            self._sim_washer(False)
            self._real_edge(False)
            self._sim_washer_soft(False)
        from scripted import make_expert
        from governor import Governor
        self.expert = make_expert(self.twin.sim)
        self.gov = Governor(self.twin.env.model, speed_max=0.52 if self.speed > 0 else 0.45)
        self.t_build = time.time() - t0
    _REAL_KITS = {'bolt_to_tray': {'bolt': ['bolt_m30x100'], 'washer': ['washer_m33']}, 'bolt_and_nut_to_fixture': {'bolt': ['bolt_m16x50', 'bolt_m24x70'], 'nut': ['nut_m30']}}

    def _real_sizes(self, task_id: str):
        kits = self._REAL_KITS.get(str(task_id))
        if not kits:
            return
        by_kind: dict[str, list] = {}
        for pe in self.scene.parts:
            by_kind.setdefault(pe.part.split('_')[0], []).append(pe)
        changed = []
        for kind, parts in by_kind.items():
            want = kits.get(kind)
            if not want:
                continue
            if len(want) == 1:
                for pe in parts:
                    if pe.part != want[0]:
                        changed.append((pe.part, want[0]))
                        pe.part = want[0]
            elif len(parts) == len(want):
                from classical.kit_tables import PARTS
                size = lambda k: float(PARTS.get(k, {}).get('m', 0.0))
                ranked = sorted(parts, key=lambda pe: (size(pe.part), pe.part))
                for pe, k in zip(ranked, sorted(want, key=size)):
                    if pe.part != k:
                        changed.append((pe.part, k))
                        pe.part = k
        if changed:
            self.diag.append({'real_sizes': changed})
    _SEAT_PART = {'bore_m16': 'bolt_m16x50', 'bore_m24': 'bolt_m24x70', 'bore_m30': 'bolt_m30x100', 'hex_m24': 'nut_m24', 'hex_m30': 'nut_m30', 'hex_m36': 'nut_m36'}

    def _relabel_to_seats(self, spec, scene):
        import copy
        spec2, scene2 = (copy.deepcopy(spec), copy.deepcopy(scene))
        changed = False
        for g in spec2.goals:
            want = self._SEAT_PART.get(g.seat)
            if not want:
                continue
            pr = next((p for p in spec2.parts if p.id == g.part), None)
            if pr is None or pr.part.split('_')[0] != want.split('_')[0] or pr.part == want:
                continue
            old = pr.part
            pr.part = want
            if 0 <= pr.instance < len(scene2.parts):
                scene2.parts[pr.instance].part = want
            for g2 in spec2.goals:
                if g2.part == old:
                    g2.part = want
                if g2.on == old:
                    g2.on = want
            pr.id = want if pr.id == old else pr.id
            changed = True
        return (spec2, scene2) if changed else (None, None)

    def _twin_with_fallbacks(self, spec, scene, images, goal):
        from twin import Twin
        tries = [('parse', spec, scene)]
        errs = []
        for i in range(4):
            name, sp, sc = tries[i] if i < len(tries) else (None, None, None)
            if sp is None:
                if i == 1:
                    sp, sc = self._relabel_to_seats(spec, scene)
                    name = 'relabel'
                elif i == 2 and images and goal:
                    try:
                        from classical import goalcheck
                        sp, _chk, _ev = goalcheck.check_and_fix(spec, scene, images, goal)
                        sc, name = (scene, 'goalcheck')
                    except Exception as exc:
                        errs.append(f'goalcheck: {type(exc).__name__}: {exc}'[:120])
                        sp = None
                elif i == 3 and images and goal:
                    try:
                        from classical import goalcheck
                        sp, sc, name = (goalcheck.infer_spec(scene, images, goal), scene, 'views')
                    except Exception as exc:
                        errs.append(f'views: {type(exc).__name__}: {exc}'[:120])
                        sp = None
            if sp is None or not getattr(sp, 'goals', None):
                continue
            try:
                tw = Twin.from_estimate(sp, sc)
                if name != 'parse':
                    self.diag.append({'twin_fallback': name, 'errors': errs})
                return (tw, sp, sc)
            except Exception as exc:
                errs.append(f'{name}: {type(exc).__name__}: {exc}'[:160])
        raise RuntimeError('no buildable task: ' + ' | '.join(errs))

    def _look_chunk(self) -> list[dict]:
        acts, last = ([], np.zeros(6))
        for _ in range(self.chunk):
            self.look_steps = getattr(self, 'look_steps', 0) + 1
            if self.look_steps > 48:
                self.look_state = 'settle'
                break
            tgt = np.asarray(self.twin.env.target, float)[:6]
            err = self.LOOK_Q - tgt
            if np.abs(err).max() < 0.0001:
                if self.look_held >= self.LOOK_SETTLE:
                    self.look_state = 'settle'
                    break
                self.look_held += 1
                dq = np.zeros(6)
            else:
                v = np.clip(err, -self.LOOK_VMAX, self.LOOK_VMAX)
                v = np.sign(v) * np.minimum(np.abs(v), np.sqrt(2 * 0.012 * np.abs(err)) + 0.0001)
                v = np.where(np.abs(v) > np.abs(last) + 0.012, np.sign(v) * (np.abs(last) + 0.012), v)
                dq, _ = self.gov.limit(tgt, v)
                dq = np.clip(dq, -MAX_DQ, MAX_DQ)
            self.twin.step(dq, 1.0)
            last = dq
            acts.append({'type': 'joint_delta', 'values': [float(v) for v in dq], 'gripper': 1.0})
        return acts
    LOOK_CROSSCHECK = True
    LOOK_GHOST_MERGE = True
    FIXTURE_MEAN = True
    FIXTURE_MEAN_MAX = 0.006

    def _fixture_mean(self, scene) -> None:
        s0 = getattr(self, 'scene0', None)
        if not self.FIXTURE_MEAN or self.real or s0 is None or (s0.fixture_xy is None) or (scene.fixture_xy is None):
            return
        f0, f1 = (np.asarray(s0.fixture_xy, float), np.asarray(scene.fixture_xy, float))
        if float(np.linalg.norm(f0 - f1)) > self.FIXTURE_MEAN_MAX:
            self.diag.append({'fixture_mean': 'skipped', 'd_mm': round(float(np.linalg.norm(f0 - f1)) * 1000, 2)})
            return
        dyaw = (float(scene.fixture_yaw) - float(s0.fixture_yaw) + math.pi) % (2 * math.pi) - math.pi
        scene.fixture_xy = 0.5 * (f0 + f1)
        scene.fixture_yaw = float(s0.fixture_yaw) + 0.5 * dyaw
        self.diag.append({'fixture_mean': [round(float(v), 4) for v in scene.fixture_xy]})
    LOOK_KEEP_XCHECK = True
    LOOK_KEEP_MAX_D = 0.05

    def _look_keep_xcheck(self, spec, scene):
        import copy
        from classical import goalcheck
        s0, sc0 = (self.spec, self.scene)
        ref0 = {r.id: r for r in s0.parts}
        out, kept = (copy.deepcopy(spec), [])
        for k, g0 in enumerate(s0.goals):
            g1 = out.goals[k]
            kit1 = {r.id: r.part for r in out.parts}
            r0 = ref0.get(g0.part)
            pid0 = r0.part if r0 is not None else g0.part
            if pid0 == kit1.get(g1.part, g1.part) or g0.on or g1.on:
                continue
            i0 = r0.instance if r0 is not None else -1
            if not 0 <= i0 < len(sc0.parts):
                continue
            xy0 = np.asarray(sc0.parts[i0].pos[:2], float)
            hits = [(float(np.linalg.norm(np.asarray(p.pos[:2], float) - xy0)), i) for i, p in enumerate(scene.parts) if p.part == pid0]
            if not hits or min(hits)[0] > self.LOOK_KEEP_MAX_D:
                continue
            i = min(hits)[1]
            old = kit1.get(g1.part, g1.part)
            out = goalcheck._with_goal(out, k, scene, part_inst=i)
            for r in out.parts:
                if r.id == pid0:
                    r.instance = i
            out.goals[k].seat, out.goals[k].pose = (g0.seat, g0.pose)
            kept.append([k, old, pid0, g0.seat])
        if not kept or len({g.part for g in out.goals}) != len(out.goals):
            return spec
        out.notes = '; '.join((x for x in (out.notes, f'look: step-0 goal-view goals kept {kept}') if x))
        self.diag.append({'look_keep': kept})
        return out
    LOOK_KEEP_GOAL_PARTS = True
    LOOK_RESTORE_D = 0.03
    LOOK_RESTORE_MOVED = 0.5

    def _look_restore_goal_parts(self, scene):
        import copy
        s0, sc0, mv0 = (self.spec, self.scene, getattr(self, '_moved0', None))
        if s0 is None or sc0 is None or (not mv0) or (len(mv0) != len(sc0.parts)):
            return
        ref = {r.id: r for r in s0.parts}
        back = []
        for g in s0.goals:
            r = ref.get(g.part)
            i0 = r.instance if r is not None else -1
            if not 0 <= i0 < len(sc0.parts) or not mv0[i0][2] >= self.LOOK_RESTORE_MOVED:
                continue
            h = sc0.parts[i0]
            views = list(getattr(h, 'views', None) or [])
            if len(views) < 2 and 'wrist' not in views:
                continue
            xy0 = np.asarray(h.pos[:2], float)
            kind = h.part.split('_')[0]
            near = [(float(np.linalg.norm(np.asarray(p.pos[:2], float) - xy0)), p.part.split('_')[0]) for p in scene.parts]
            if any((d <= self.LOOK_RESTORE_D and k == kind for d, k in near)) or any((d <= 0.02 for d, _ in near)):
                continue
            scene.parts.append(copy.deepcopy(h))
            back.append((h.part, [round(float(v), 4) for v in xy0], round(float(getattr(h, 'conf', 1.0)), 2)))
        if back:
            self.diag.append({'look_restore': back})

    def _look_perceive(self, env: dict):
        from twin import Twin
        t0 = time.time()
        images = {c: _decode(v) for c, v in env['images'].items()}
        pro = env['proprio']
        target = np.array(self.twin.env.target, float)
        try:
            scene = self.perceive(images, None, pro, None)
            for pe in scene.parts:
                best, bd = (None, 0.03)
                for h in self.scene.parts:
                    if h.part.split('_')[0] != pe.part.split('_')[0]:
                        continue
                    dd = float(np.linalg.norm(np.asarray(h.pos[:2]) - np.asarray(pe.pos[:2])))
                    if dd < bd:
                        best, bd = (h, dd)
                home_wrist = 'wrist' in (getattr(best, 'views', None) or ['wrist']) if best is not None else True
                look_wrist = 'wrist' in (getattr(pe, 'views', None) or [])
                if best is not None and best.part != pe.part and (home_wrist or not look_wrist):
                    self.diag.append({'look_relabel': [pe.part, best.part]})
                    pe.part = best.part
            new_only = []
            for pe in scene.parts:
                seen = any((h.part.split('_')[0] == pe.part.split('_')[0] and float(np.linalg.norm(np.asarray(h.pos[:2]) - np.asarray(pe.pos[:2]))) < 0.05 for h in self.scene.parts))
                if not seen and float(getattr(pe, 'conf', 1.0)) < 0.7:
                    new_only.append(pe)
            if new_only:
                self.diag.append({'look_dropped': [(p.part, round(float(p.conf), 2)) for p in new_only]})
                scene.parts = [p for p in scene.parts if all((p is not q for q in new_only))]
            if self.LOOK_KEEP_GOAL_PARTS and (not self.maybe_real):
                self._look_restore_goal_parts(scene)
            if len(scene.parts) < len(self.scene.parts) - 1 and self.scene.parts:
                if not (self.LOOK_GHOST_MERGE and (not self.maybe_real)):
                    raise RuntimeError(f'look sees {len(scene.parts)} parts, home saw {len(self.scene.parts)}')
                lost = [h for h in self.scene.parts if not any((q.part.split('_')[0] == h.part.split('_')[0] and float(np.linalg.norm(np.asarray(q.pos[:2]) - np.asarray(h.pos[:2]))) < 0.05 for q in scene.parts))]
                ghost = [h for h in lost if len(getattr(h, 'views', None) or []) == 1 and 'wrist' not in (getattr(h, 'views', None) or [])]
                if not ghost:
                    raise RuntimeError(f'look sees {len(scene.parts)} parts, home saw {len(self.scene.parts)}')
                keep = [h for h in lost if all((h is not g for g in ghost))]
                scene.parts = list(scene.parts) + keep
                self.diag.append({'look_ghosts': [(h.part, [round(float(v), 3) for v in h.pos[:2]]) for h in ghost], 'look_kept': [h.part for h in keep]})
            self._fixture_mean(scene)
            if self.LOOK_CROSSCHECK and (not self.maybe_real):
                spec = self.parse(env.get('instruction', ''), scene, getattr(self, 'home_images', None), getattr(self, 'goal_images', None))
            else:
                spec = self.parse(env.get('instruction', ''), scene)
            if len(spec.goals) != len(self.spec.goals):
                raise RuntimeError('look parse differs in goal count')
            if self.LOOK_KEEP_XCHECK and (not self.maybe_real) and any((d.get('changed') for d in self.diag if 'crosscheck' in d)):
                spec = self._look_keep_xcheck(spec, scene)
            tw, spec, scene = self._twin_with_fallbacks(spec, scene, getattr(self, 'home_images', None), getattr(self, 'goal_images', None))
        except Exception as exc:
            self.diag.append({'look_error': f'{type(exc).__name__}: {exc}'[:200]})
            tw, scene, spec = (None, None, None)
        if tw is not None:
            d = tw.env.data
            d.qpos[:6] = np.asarray(pro['joint_pos'], float)
            d.qvel[:6] = np.asarray(pro['joint_vel'], float)
            tw.env.target = target.copy()
            tw.env.q_cmd = target.copy()
            import mujoco
            mujoco.mj_forward(tw.env.model, d)
            tw.env._refresh_scene_kinematics()
            tw.sim.obs = tw.env._obs()
            self.twin, self.scene, self.spec = (tw, scene, spec)
            from governor import Governor
            self.gov = Governor(self.twin.env.model, speed_max=0.52 if self.speed > 0 else 0.45)
        from scripted import make_expert
        self.expert = make_expert(self.twin.sim)
        self.look_state = 'done'
        self.t_parts['look'] = round(time.time() - t0, 3)

    def _goal_part_of_phase(self, phase: str) -> str:
        head = phase.split('/', 1)[0]
        return head.split(':', 1)[1] if ':' in head else ''

    def _hover_refine(self, env: dict, step: int):
        name = self.pending_refine
        self.pending_refine = None
        if not name or name not in self.twin.scene_names:
            return
        j = self.twin.scene_names.index(name)
        images = {c: _decode(v) for c, v in env['images'].items()}
        prior = self.twin.current_scene(self.scene)
        t0 = time.time()
        try:
            from classical.perception import refine
            new = refine(images, env['proprio'], prior, j)
        except Exception as exc:
            self.refines.append({'step': step, 'part': name, 'error': f'{type(exc).__name__}: {exc}'[:120]})
            return
        pe, pp = (new.parts[j], prior.parts[j])
        jump = float(np.linalg.norm(np.asarray(pe.pos[:2]) - np.asarray(pp.pos[:2])))
        rec = {'step': step, 'part': name, 'conf': round(float(getattr(pe, 'conf', 1.0)), 2), 'jump_mm': round(jump * 1000, 1), 's': round(time.time() - t0, 3)}
        conf = float(getattr(pe, 'conf', 1.0))
        if self.REFINE2_MAX_JUMP and (not self.maybe_real) and (self.refined.get(name, 0) >= 2) and (jump > self.REFINE2_MAX_JUMP):
            rec['rejected'] = 'second_jump'
            self.refines.append(rec)
            return
        if conf >= self.REFINE_MIN_CONF and (jump <= self.REFINE_MAX_JUMP or (jump <= self.REFINE_MAX_JUMP_CONF and conf >= 0.6)):
            if jump < self.REFINE_XY_ONLY:
                import copy as _copy
                pe = _copy.copy(pe)
                pe.pos = np.array([float(pe.pos[0]), float(pe.pos[1]), float(pp.pos[2])])
                dyaw = _heading_delta(pp.quat, pe.quat)
                if dyaw is not None and abs(dyaw) < np.radians(15):
                    pe.quat = _quat_mul_wxyz(np.array([np.cos(dyaw / 2), 0.0, 0.0, np.sin(dyaw / 2)]), np.asarray(pp.quat, float))
                    rec['dyaw_deg'] = round(float(np.degrees(dyaw)), 2)
                else:
                    pe.quat = np.asarray(pp.quat, float)
                rec['xy_only'] = True
            only = copy_scene_one(prior, j, pe)
            self.twin.apply_scene(only, skip=set(self.twin.scene_names) - {name})
            rec['applied'] = True
            if self.reyaw:
                rec['reyaw'] = _reset_grasp_yaw(self.expert, name)
        self.refines.append(rec)

    def act(self, env: dict) -> dict:
        t0 = time.perf_counter()
        try:
            return self._act(env)
        except Exception as exc:
            self.act_errors = getattr(self, 'act_errors', 0) + 1
            self.diag.append({'step': env.get('step'), 'act_error': f'{type(exc).__name__}: {exc}'[:200]})
            raise
        finally:
            if env.get('episode_id') == self.episode_id:
                self.t_act = getattr(self, 't_act', 0.0) + (time.perf_counter() - t0)

    def _over_budget(self) -> bool:
        return getattr(self, 't_act', 0.0) > self.PERCEPTION_BUDGET_S

    def _act(self, env: dict) -> dict:
        ep, step = (env.get('episode_id'), int(env.get('step', 0)))
        key = (ep, step)
        if key in self.cache:
            return self.cache[key]
        if ep != self.episode_id or step == 0:
            keep = {k: getattr(self, k, None) for k in ('_oracle', '_noise', '_perceive_hook', '_parse_hook', '_refine_hook')}
            self.reset()
            self.__dict__.update(keep)
            self.episode_id = ep
            self.t_act = 0.0
            self.build_fail = 0
            self.build_fail_calls = 0
        if self.twin is None and self.build_fail >= 3 and (self.build_fail_calls % 4 != 0):
            self.build_fail_calls += 1
            hold = {'type': 'action_chunk', 'actions': [{'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': 1.0}] * 16}
            self.cache[key] = hold
            return hold
        if self.twin is None:
            self.build_fail_calls = getattr(self, 'build_fail_calls', 0) + 1
            try:
                self._build(env)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.build_fail += 1
                self.twin = None
                self.diag.append({'step': step, 'build_error': f'{type(exc).__name__}: {exc}'[:200]})
                hold = {'type': 'action_chunk', 'actions': [{'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': 1.0}] * 2}
                self.cache[key] = hold
                return hold
        pro = env['proprio']
        if self._dwell_on is None:
            jp0 = np.asarray(pro['joint_pos'], float)
            e0 = self.twin.arm_error(jp0)
            if e0 > self.START_SYNC_ERR:
                self.twin.sync_arm(jp0, np.zeros(6))
                self.twin.env.target = jp0.copy()
                self.twin.env.q_cmd = jp0.copy()
                self.start_synced = round(float(e0), 4)
                self.diag.append({'step': step, 'start_sync': self.start_synced})
            g0 = float(pro['gripper'])
            self.dwell_unlike = abs(g0 - float(self.twin.sim.obs.gripper)) > self.DWELL_START_DIFF
            self._dwell_on = bool(self.DWELL and (self.DWELL_FORCE or self.real or self.dwell_unlike))
            self._fgov_on = bool(self.FORCE_GOV and (self.real or self.FORCE_GOV_SIM))
            if self._dwell_on:
                self.diag.append({'step': step, 'dwell_on': {'real': bool(self.real), 'unlike': self.dwell_unlike, 'g_real': round(g0, 3)}})
        jp = np.asarray(pro['joint_pos'], float)
        err = self.twin.arm_error(jp)
        d = {'step': step, 'arm_err': round(err, 5), 'grip_real': round(float(pro['gripper']), 4), 'grip_twin': round(float(self.twin.sim.obs.gripper), 4) if self.twin.sim.obs is not None else None}
        if err > 0.01:
            self.twin.sync_arm(jp, pro['joint_vel'])
            d['synced'] = True
        lead = np.asarray(self.twin.env.target, float)[:6] - jp
        if self.unwind and err > self.UNWIND_ERR and (np.abs(lead).max() > self.UNWIND_ERR):
            acts = []
            for _ in range(4):
                lead = np.asarray(self.twin.env.target, float)[:6] - np.asarray(self.twin.env.data.qpos[:6], float)
                if np.abs(lead).max() < 0.01:
                    break
                dq = np.clip(-lead, -0.04, 0.04)
                self.twin.step(dq, self.last_g)
                acts.append({'type': 'joint_delta', 'values': [float(v) for v in dq], 'gripper': float(self.last_g)})
            if acts:
                self.unwinds = getattr(self, 'unwinds', 0) + 1
                d['unwind'] = round(float(np.abs(jp - np.asarray(self.twin.env.target, float)[:6]).max()), 4)
                return self._reply(key, d, acts, 'unwind')
        g_real, g_twin = (float(pro['gripper']), float(self.twin.sim.obs.gripper))
        real_empty, twin_empty = (g_real < self.GRIP_EMPTY, g_twin < self.GRIP_EMPTY)
        if self.last_g < 0.5 and real_empty != twin_empty and (abs(g_real - g_twin) > self.GRIP_TOL):
            self.grip_bad += 1
        else:
            self.grip_bad = 0
        if self.grip_bad >= self.GRIP_CALLS:
            self._resync(env, 'grip', step)
            self.grip_bad = 0
            d['resync'] = 'grip'
        if self.expert.done:
            if self.done_step is None:
                self.done_step = step
            elif step - self.done_step >= self.DONE_WAIT:
                self._resync(env, 'not_done', step)
                self.done_step = None
                d['resync'] = 'not_done'
        if self._over_budget():
            self.pending_refine = None
            if self.look_state in ('go', 'settle'):
                self.look_state = 'done'
        if self.look_state == 'go':
            acts = self._look_chunk()
            if acts:
                return self._reply(key, d, acts, 'look')
        if self.look_state == 'settle':
            self._look_perceive(env)
            d['look'] = True
        if self.pending_refine:
            self._hover_refine(env, step)
            d['refine'] = self.refines[-1] if self.refines else None
        actions = []
        n = self.chunk
        from scripted.core import guard_dq
        g_meas = float(pro['gripper'])
        pending = None
        if self._deferred is not None:
            if self._deferred[2] is not self.expert:
                self._deferred = None
            else:
                hold = self._dwell_hold(g_meas, step)
                if hold:
                    return self._reply(key, d, hold, 'dwell')
                pending, self._deferred = (self._deferred[:2], None)
        for _ in range(n):
            if pending is not None:
                (dq, g), pending = (pending, None)
            else:
                if self.expert.done:
                    self.done = True
                    break
                try:
                    dq, g = self.expert.act(self.twin.sim)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    self.diag.append({'step': step, 'expert_error': f'{type(exc).__name__}: {exc}'[:160]})
                    self.expert_errors = getattr(self, 'expert_errors', 0) + 1
                    if self.expert_errors > 5:
                        break
                    from scripted import make_expert
                    self.expert = make_expert(self.twin.sim)
                    continue
                ph = str(getattr(self.expert, 'phase', ''))
                last = ph.rsplit(':', 1)[-1]
                if last in self.GRIP_PHASES or last.endswith('_close'):
                    self._grip_seen = True
                elif self._dwell_on and self._grip_seen and (float(np.max(np.abs(dq))) > self.DWELL_MOVE):
                    self._grip_seen = False
                    if actions:
                        self._deferred = (dq, g, self.expert)
                        break
                    hold = self._dwell_hold(g_meas, step)
                    if hold:
                        self._deferred = (dq, g, self.expert)
                        return self._reply(key, d, hold, 'dwell')
            ph = str(getattr(self.expert, 'phase', ''))
            prev_ph, self._prev_phase = (self._prev_phase, ph)
            if self.use_hover_refine and any((t in ph for t in self.REFINE_PHASES)) and actions and (self._goal_part_of_phase(ph) not in self.twin.held_parts()):
                part = self._goal_part_of_phase(ph)
                if self.REFINE_EACH_DESCENT and prev_ph != ph and part.startswith(self.REFINE_EACH_DESCENT_KINDS):
                    self.refined[part], self.descend_steps[part] = (0, 0)
                self.descend_steps[part] = self.descend_steps.get(part, 0) + 1
                second = self.refine_twice and self.refined.get(part, 0) == 1 and (self.descend_steps[part] == self.DESCENT_REFINE2)
                if part and (self.refined.get(part, 0) < 1 or second):
                    self.refined[part] = self.refined.get(part, 0) + 1
                    self.pending_refine = part
                    dq = guard_dq(self.twin.sim, np.asarray(dq, float))
                    dq, _info = self.gov.limit(np.asarray(self.twin.env.target, float)[:6], dq)
                    dq = self._tcp_cap(dq)
                    dq = np.clip(dq, -MAX_DQ, MAX_DQ)
                    g = float(np.clip(g, 0.0, 1.0))
                    if self._fguard():
                        dq, g, _f = self._guarded_step(dq, g)
                    else:
                        self.twin.step(dq, g)
                    self.last_g = g
                    actions.append({'type': 'joint_delta', 'values': [float(v) for v in dq], 'gripper': g})
                    break
            dq = guard_dq(self.twin.sim, np.asarray(dq, float))
            dq, _info = self.gov.limit(np.asarray(self.twin.env.target, float)[:6], dq)
            dq = self._tcp_cap(dq)
            dq = np.clip(dq, -MAX_DQ, MAX_DQ)
            g = float(np.clip(g, 0.0, 1.0))
            if self._fgov_on:
                if self._twin_f > self.FORCE_CAP:
                    self._fgov_left = self.FORCE_HOLD
                    self.force_holds += 1
                if self._fgov_left > 0:
                    self._fgov_left -= 1
                    lead = np.asarray(self.twin.env.target, float)[:6] - np.asarray(self.twin.env.data.qpos[:6], float)
                    dq = np.clip(-0.5 * lead, -0.04, 0.04)
                if self._fguard():
                    dq, g, self._twin_f = self._guarded_step(dq, g)
                else:
                    self._twin_f = self._twin_step_force(dq, g)
            elif self._fguard():
                dq, g, _f = self._guarded_step(dq, g)
            else:
                self.twin.step(dq, g)
            self.last_g = g
            actions.append({'type': 'joint_delta', 'values': [float(v) for v in dq], 'gripper': g})
        if not actions:
            self.twin.step(np.zeros(6), 1.0)
            actions = [{'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': 1.0}] * 8
            for _ in range(7):
                self.twin.step(np.zeros(6), 1.0)
        return self._reply(key, d, actions, str(getattr(self.expert, 'phase', '')))

    def _tray_clear(self, real: bool) -> None:
        import scripted.skills_tray as _st
        names = ('TRAY_BLOCK_CLEAR', 'TRAY_BLOCK_CLEAR_FLAT')
        if not all((hasattr(_st, n) for n in names)):
            return
        if not hasattr(ClassicalPolicy, '_tray_clear_default'):
            ClassicalPolicy._tray_clear_default = {n: float(getattr(_st, n)) for n in names}
        for n in names:
            setattr(_st, n, float(getattr(self, 'REAL_' + n)) if real else ClassicalPolicy._tray_clear_default[n])

    def _sim_fast(self, real: bool) -> None:
        from scripted import core as _core
        _core.SIM_RETIME = bool(self.SIM_FAST) and (not real)
        _core.SIM_FUSE = bool(self.SIM_FUSE) and (not real)

    def _sim_fast_turn(self, real: bool) -> None:
        import scripted.skills_fixture as _sf
        _sf.SIM_FAST_TURN = bool(self.SIM_FAST_TURN) and (not real)
    SIM_GRIP = False
    SIM_FAST_FLAGS = ('SIM_GRIP_SETTLED', 'SIM_GRIP_CLEAR', 'SIM_GRIP_PRECLOSE')
    SIM_SORT = True
    REAL_EDGE = True

    def _real_edge(self, real: bool) -> None:
        import scripted.skills_fixture as _sf
        if hasattr(_sf, 'REAL_EDGE_CLEAR'):
            _sf.REAL_EDGE_CLEAR = bool(self.REAL_EDGE) and bool(real)

    def _sim_sort(self, real: bool) -> None:
        import scripted.skills_tray as _st
        if hasattr(_st, 'SORT_FAST'):
            _st.SORT_FAST = bool(self.SIM_SORT) and (not real)
    SIM_WASHER_DEEP = False

    def _sim_washer(self, real: bool) -> None:
        import scripted.skills_stack as _ss
        if hasattr(_ss, 'SIM_DEEP_ENGAGE'):
            _ss.SIM_DEEP_ENGAGE = bool(self.SIM_WASHER_DEEP) and (not real)
    SIM_WASHER_SOFT = True

    def _sim_washer_soft(self, real: bool) -> None:
        import scripted.skills_fixture as _sf
        if hasattr(_sf, 'SIM_WASHER_SOFT'):
            _sf.SIM_WASHER_SOFT = bool(self.SIM_WASHER_SOFT) and (not real)
    TCP_SOFT = 0.4
    TCP_HARD = 0.48
    TCP_CMD_CAP = 0.36
    TCP_GUARD_TRAY_ONLY = True

    def _tcp_cap(self, dq):
        if self.real or getattr(self, 'maybe_real', False) or (not self.TCP_HARD):
            return dq
        if self.TCP_GUARD_TRAY_ONLY and (not any((getattr(g, 'seat', None) == 'tray' for g in getattr(self.twin.env.task, 'goals', [])))):
            return dq
        import mujoco
        env = self.twin.env
        m, d = (env.model, env.data)
        from rc_engine import embodiment as _emb
        jac = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jac, None, m.site(_emb.GRIPPERFRAME).id)
        dq = np.asarray(dq, float)
        nv_arm = len(self.gov.vadr)
        v_cmd = float(np.linalg.norm(jac[:, self.gov.vadr] @ dq[:nv_arm])) / 0.05
        if v_cmd > self.TCP_CMD_CAP:
            self.tcp_caps = getattr(self, 'tcp_caps', 0) + 1
            dq = dq * (self.TCP_CMD_CAP / v_cmd)
        v_now = float(np.linalg.norm(jac @ d.qvel))
        if v_now <= self.TCP_SOFT:
            return dq
        self.tcp_caps = getattr(self, 'tcp_caps', 0) + 1
        self.tcp_peak = max(getattr(self, 'tcp_peak', 0.0), v_now)
        f = max(0.0, (self.TCP_HARD - v_now) / (self.TCP_HARD - self.TCP_SOFT))
        return np.asarray(dq, float) * f
    SIM_GRIP_TRAY = True

    def _sim_grip_tray(self) -> None:
        if not self.SIM_GRIP_TRAY or self.SIM_GRIP or self.real or self.maybe_real:
            return
        try:
            tray_only = bool(self.spec.goals) and all((g.seat == 'tray' for g in self.spec.goals))
        except Exception:
            tray_only = False
        if tray_only:
            import scripted.core as _core
            for n in self.SIM_FAST_FLAGS:
                if hasattr(_core, n):
                    setattr(_core, n, True)
        self.diag.append({'grip_tray': tray_only})

    def _sim_grip(self, real: bool) -> None:
        import scripted.core as _core
        for n in self.SIM_FAST_FLAGS:
            if hasattr(_core, n):
                setattr(_core, n, bool(self.SIM_GRIP) and (not real))

    def _twin_step_force(self, dq, g) -> float:
        env = self.twin.env
        peaks = getattr(env, 'safety_peaks', None)
        if not isinstance(peaks, dict) or 'tcp_force_n' not in peaks:
            self.twin.step(dq, g)
            return 0.0
        saved = dict(peaks)
        env.safety_peaks = dict.fromkeys(saved, 0.0)
        try:
            self.twin.step(dq, g)
        finally:
            f = float(env.safety_peaks.get('tcp_force_n', 0.0))
            env.safety_peaks = {k: max(saved[k], env.safety_peaks.get(k, 0.0)) for k in saved}
        return f

    def _fguard(self) -> bool:
        return bool(self.SIM_FORCE_GUARD and (not self.real) and (not self.maybe_real))

    def _guarded_step(self, dq, g):
        from scripted.skills_fixture import _sim_restore, _sim_snapshot
        sim = self.twin.sim
        snap = _sim_snapshot(sim)
        lead = np.asarray(self.twin.env.target, float)[:6] - np.asarray(self.twin.env.data.qpos[:6], float)
        f = self._twin_step_force(dq, g)
        cap = float(self.SIM_FORCE_GUARD_CAP)
        if f <= cap:
            return (dq, g, f)
        self.force_guards += 1
        g_hold = float(np.clip(self.last_g, 0.0, 1.0))
        best = None
        for back in (0.5, 1.0):
            cand = np.clip(-back * lead, -0.04, 0.04)
            _sim_restore(sim, snap)
            fc = self._twin_step_force(cand, g_hold)
            if fc <= cap:
                return (cand, g_hold, fc)
            if best is None or fc < best[2]:
                best = (cand, g_hold, fc)
        if best[0] is not cand:
            _sim_restore(sim, snap)
            self._twin_step_force(best[0], best[1])
        return best

    def _dwell_hold(self, g_meas: float, step: int):
        g_twin = float(self.twin.sim.obs.gripper)
        caught = abs(g_meas - g_twin) < self.DWELL_TOL
        still = self._dwell_prev is not None and abs(g_meas - self._dwell_prev) < self.DWELL_STILL
        if caught or still or self._dwell_steps >= self.DWELL_MAX:
            if self._dwell_steps:
                self.dwells.append({'step': step, 'held': self._dwell_steps, 'g_real': round(g_meas, 3), 'g_twin': round(g_twin, 3)})
            self._dwell_prev, self._dwell_steps = (None, 0)
            return None
        self._dwell_prev = g_meas
        self._dwell_steps += self.DWELL_HOLD
        acts = []
        for _ in range(self.DWELL_HOLD):
            self.twin.step(np.zeros(6), self.last_g)
            acts.append({'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': float(self.last_g)})
        return acts

    def _reply(self, key, d, actions, phase):
        d['phase'] = phase
        d['n'] = len(actions)
        self.diag.append(d)
        if self.verbose:
            print(d, flush=True)
        reply = {'type': 'action_chunk', 'actions': actions}
        self.cache[key] = reply
        self.last_step = key[1]
        return reply
