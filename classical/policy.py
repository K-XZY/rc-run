"""Classical (no-VLA) policy: the BT expert, run on a digital twin of the scene, replies with action chunks.

    pol = ClassicalPolicy(chunk=16)
    pol.attach_oracle(real_sim, noise)     # privileged upper-bound modes only (eval); never in a submission
    reply_action = pol.act(envelope)       # envelope = the /act request dict (v3); returns the `action` object

Per call: decode the envelope; at step 0 build the twin (oracle clone, or task spec + perception); compare the
real proprio with the twin and correct it; run the expert on the twin for up to `chunk` steps; return them.
"""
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
for p in (HERE.parent, HERE.parent / "sim", HERE.parent / "sim" / "datagen"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

MAX_DQ = 0.05


def _decode(b64: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def _match_scene(prior, new):
    """`new`'s parts re-indexed like `prior`'s: each prior part takes the nearest unused new part of the same kit
    id (within 25 cm); a prior part with no match keeps its prior pose with conf 0 (the twin keeps it)."""
    import copy
    if prior is None:
        return new
    out = copy.copy(new)
    used, parts = set(), []
    for pp in prior.parts:
        best, bd = -1, 0.25
        for j, npart in enumerate(new.parts):
            if j in used or npart.part != pp.part:
                continue
            dd = float(np.linalg.norm(np.asarray(npart.pos[:2]) - np.asarray(pp.pos[:2])))
            if dd < bd:
                best, bd = j, dd
        if best >= 0:
            used.add(best)
            parts.append(new.parts[best])
        else:
            q = copy.copy(pp)
            q.conf = 0.0
            parts.append(q)
    out.parts = parts
    return out


def _reset_grasp_yaw(root, part: str, depth: int = 6) -> int:
    """Clear the cached grasp yaw (`_yaw`) of every pick skill working on `part` inside the expert, so the descent
    re-chooses it from the refined pose. Returns how many were reset."""
    seen, n, stack = set(), 0, [(root, 0)]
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
        d = getattr(o, "__dict__", None)
        if d is None or type(o).__module__.startswith(("mujoco", "numpy", "rc_engine")):
            continue
        if "_yaw" in d and d.get("name") == part and d["_yaw"] is not None:
            o._yaw = None
            n += 1
        stack += [(v, dpt + 1) for k, v in d.items() if not k.startswith("__")]
    return n


def _quat_mul_wxyz(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _heading_delta(q_from, q_to):
    """Turn about the world vertical that best takes q_from's heading to q_to's (rad), from the body axis with the
    larger horizontal projection; None when both axes are near vertical."""
    import mujoco
    Ra, Rb = np.zeros(9), np.zeros(9)
    mujoco.mju_quat2Mat(Ra, np.asarray(q_from, float))
    mujoco.mju_quat2Mat(Rb, np.asarray(q_to, float))
    Ra, Rb = Ra.reshape(3, 3), Rb.reshape(3, 3)
    k = int(np.argmax([np.linalg.norm(Ra[:2, i]) for i in range(2)]))
    a, b = Ra[:2, k], Rb[:2, k]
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
    """Privileged state (the real engine's poses) is for offline measurement only. The submission never sets
    RC_CLASSICAL_PRIVILEGED_EVAL, so any privileged hook fails loudly there."""
    if os.environ.get("RC_CLASSICAL_PRIVILEGED_EVAL") != "1":
        raise RuntimeError("privileged state requested outside offline evaluation")


class ClassicalPolicy:
    GRIP_TOL = 0.06      # |real - twin| measured opening while the hand is commanded closed
    GRIP_EMPTY = 0.10    # measured opening below this with the hand commanded closed: closed on nothing
    GRIP_CALLS = 2       # consecutive calls with a gripper mismatch -> re-perceive and rebuild the expert
    MAX_RESYNC = 6
    UNWIND_ERR = 0.03    # rad: real arm this far from the twin's (contact) -> pull the target back first
    PERCEPTION_BUDGET_S = 30.0   # cumulative /act seconds after which no more perception runs (the 60 s budget
                                 # ends the repetition; the twin + expert alone cost ~0.1 s per call)
    DONE_WAIT = 24       # steps after the twin's success before a still-running episode counts as failed
    # Look pose (perception worker): palm 0.56 m over (0.70, -0.20) world, pointing down; the wrist camera sees
    # the whole spawn area there, unlike at HOME where the open gripper hides the lower 40% of its view.
    LOOK_Q = np.array([-3.1783, -1.6369, -1.8017, -1.2738, 1.5708, 0.3560])
    LOOK_VMAX = 0.04     # rad per step toward the look pose
    LOOK_SETTLE = 4      # held steps at the look pose before its images are used
    # grasp descents: the pick skill's, and the reorient skill's (standing bolts, nuts, washers are picked there)
    REFINE_PHASES = (":pick:descend", "reorient:descend", ":repick:descend")
    REFINE_EACH_DESCENT = True   # the two hover refines restart at every new descent onto the part...
    REFINE_EACH_DESCENT_KINDS = ("bolt",)   # ...for bolts (a bolt pushed over or staged lies elsewhere than the twin's;
    # a thin washer's re-grasp refine lost tg024 s13 while the bolt's won tg030 s10)
    DESCENT_REFINE2 = 10      # descent steps before the second refine (refine_twice)
    REFINE_MAX_JUMP = 0.03   # m: a refine moving a part farther than this needs conf >= 0.6 ...
    REFINE_MAX_JUMP_CONF = 0.08   # ... and never farther than this
    REFINE_MIN_CONF = 0.5
    REFINE_XY_ONLY = 0.003   # m: below this jump a refine shifts the twin part in xy only
    # Gripper dwell. The real Robotiq moves about 0.04 of its range per step (the real dataset), the simulated one
    # 0.09-0.13, and the expert's grip phases end on the TWIN's hand. The first arm move after a grip phase (the
    # lift after a close, the retreat after a release) therefore waits, at a chunk boundary, until the MEASURED
    # hand has caught up with the twin's (within DWELL_TOL) or has stopped moving (DWELL_STILL over one hold).
    # It runs only on the real arm (perception's step-0 detector, or a measured hand at step 0 that does not read
    # like the twin's open hand), so the simulated episodes keep their chunk boundaries and actions unchanged
    # (an earlier chunk end moves the descent refine's image by a step).
    DWELL = True
    DWELL_FORCE = False  # offline A/B only: the dwell in simulation too (with an emulated slow hand)
    DWELL_START_DIFF = 0.05   # |measured - twin| opening at step 0 that marks a hand unlike the simulated one
    DWELL_TOL = 0.01     # |measured - twin| opening: the real hand is where the twin's is
    DWELL_STILL = 0.006  # change of the measured opening over one hold: the real hand has stopped
    DWELL_HOLD = 2       # held steps per check
    DWELL_MAX = 30       # held steps at most per dwell (1.5 s)
    DWELL_MOVE = 1e-4    # rad: an action that moves the arm
    GRIP_PHASES = ("close", "release", "open", "grip")   # last name of a gripper phase (also "*_close")
    # Twin force governor. The twin measures the TCP force of every step it plans (the engine's SafetyMeter, the
    # quantity the real arm stops on at 150 N). When a planned step pushes harder than FORCE_CAP, the next
    # FORCE_HOLD steps bring the joint target back toward the arm instead of pressing on (the expert's push and
    # descend phases have run 0.08-0.11 rad into the fixture, 517 N, bolt_and_nut seed 25). Real arm only
    # (FORCE_GOV_SIM for offline A/Bs): on the public tasks in simulation only failing episodes go that high.
    FORCE_GOV = True
    FORCE_GOV_SIM = False
    FORCE_CAP = 100.0    # N, a twin step's mean TCP force
    FORCE_HOLD = 4       # pull-back steps after a step over the cap
    START_SYNC_ERR = 0.005   # rad: a first measured arm this far from the twin's HOME restarts the twin there
    # Tray drops on the real arm: the hover and drop point this far from the block (scripted.skills_tray
    # TRAY_BLOCK_CLEAR for bolts, TRAY_BLOCK_CLEAR_FLAT for washers and nuts), so the opened fingers' upper links
    # stay off the block's top edge. Real arm only; in simulation the module's own values are kept.
    REAL_TRAY_BLOCK_CLEAR = 0.02
    REAL_TRAY_BLOCK_CLEAR_FLAT = 0.035
    # Simulation only: the expert's free moves (transits, lifts and carries of bolts and nuts, retreats) at the
    # retimed speeds of scripted.core.RETIME. Off on the real arm, which keeps the expert's own timings.
    SIM_FAST = True    # (guarded: washer goals, bolts through washers, small nuts and goal-final moves keep their timings)
    # Simulation only: consecutive free moves fused into one path (scripted.core.SIM_FUSE). Off on the real arm.
    SIM_FUSE = True    # (only high free-space corners: lift -> carry, square -> over; no washer goal)
    # Simulation only: InsertBolt's lift, head-up turn and push-over free moves retimed (scripted.skills_fixture.
    # SIM_FAST_TURN). Off on the real arm, which keeps the expert's own timings.
    SIM_FAST_TURN = False   # cand-k-sort: S5 off (net 0 on the farm gate)

    def __init__(self, chunk: int = 16, verbose: bool = False, resync: str = "perc", look: bool = True,
                 hover_refine: bool = True, refine_twice: bool = True, reyaw: bool = False,
                 speed: float = 0.0, crosscheck: bool = True, unwind: bool = True, bolt_drop: float = 0.0,
                 descent: float = 0.0):
        self.chunk = int(chunk)
        self.use_look = bool(look)
        self.use_hover_refine = bool(hover_refine)
        self.refine_twice = bool(refine_twice)
        self.reyaw = bool(reyaw)
        self.crosscheck = bool(crosscheck)
        self.unwind = bool(unwind)          # pull a commanded target that ran ahead of a blocked arm back
        if descent > 0:                     # grasp descents' speed factor (speed.apply_descent)
            import speed as _speed
            _speed.apply_descent(scale=float(descent))
        if bolt_drop > 0:                   # release a bolt this far above its seat (InsertBolt)
            import scripted.skills_fixture as _sf
            _sf.BOLT_RELEASE_ABOVE = float(bolt_drop)  # check the parse against the goal views (goalcheck.check_and_fix)
        self.speed = float(speed)          # 0: the expert's own speeds; else the transit speed factor (speed.py)
        if self.speed > 0:
            import speed as _speed
            _speed.apply(vscale=self.speed)
        self.resync_mode = resync   # perc | gt (privileged re-perception, eval only) | off
        self.verbose = verbose
        self._oracle = None
        self._noise = None
        self.reset()

    # ------------------------------------------------------------------ episode state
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
        self.look_state = None      # None (off) | "go" | "settle" | "done"
        self.look_held = 0
        self.look_steps = 0
        self.refined: dict[str, int] = {}
        self.descend_steps: dict[str, int] = {}
        self._prev_phase = ""       # the expert phase of the step before (a descent starts when it changes)
        self.tcp_caps, self.tcp_peak = 0, 0.0
        self.pending_refine: str | None = None
        self.refines: list[dict] = []
        self.unwinds = 0
        self.real = False
        self.maybe_real = False
        self._deferred = None       # (dq, g, expert): the first move after a grip phase, held for the real hand
        self._dwell_on = None       # decided at the first call with a twin: real mode or an unlike hand
        self.dwell_unlike = None
        self.start_synced = None
        self._fgov_on = None
        self._twin_f = 0.0
        self._fgov_left = 0
        self.force_holds = 0
        self._grip_seen = False
        self._dwell_prev = None
        self._dwell_steps = 0
        self.dwells: list[dict] = []

    def attach_oracle(self, real_sim, noise=None):
        """Privileged: the next episode's twin is a copy of `real_sim`'s start (plus `noise`). Offline eval only."""
        if real_sim is not None:
            _require_eval()
        self._oracle, self._noise = real_sim, noise

    def refine(self, images, proprio, prior, full: bool = True):
        """Re-perceive. full: a whole new estimate matched to the prior's parts (parts may have moved far);
        else perception.refine() around the prior poses (small corrections)."""
        if getattr(self, "_refine_hook", None) is not None:   # offline evaluation hook (eval_hooks.py)
            return self._refine_hook(images, proprio, prior)
        if not full:
            from classical.perception import refine
            return refine(images, proprio, prior, None)
        if getattr(self, "real", False):
            # real arm: a full estimate away from HOME runs the sim path (the real detector needs HOME) and, with a
            # prior, skips the fixture-phantom filters; refine around the prior instead (no new parts)
            from classical.perception import refine
            return refine(images, proprio, prior, None)
        from classical.perception import estimate_scene
        new = estimate_scene(images, None, proprio, None)
        out = _match_scene(prior, new)
        # the fixture never moves: re-fitting it mid-episode from the wrist view alone went 10-60 mm wrong
        out.fixture_xy, out.fixture_yaw = np.asarray(prior.fixture_xy, float), float(prior.fixture_yaw)
        return out

    def _resync(self, env: dict, reason: str, step: int):
        """The real scene left the twin's: re-perceive, move the twin's parts there, rebuild the expert."""
        if len(self.resyncs) >= self.MAX_RESYNC or self.resync_mode == "off" or self._over_budget():
            return
        images = {c: _decode(v) for c, v in env["images"].items()}
        prior = self.twin.current_scene(self.scene) if getattr(self, "scene", None) is not None else None
        try:
            scene = self.refine(images, env["proprio"], prior, full=True)
        except Exception as exc:  # no refine available: keep going on the twin
            self.resyncs.append({"step": step, "reason": reason, "error": f"{type(exc).__name__}: {exc}"[:120]})
            return
        real_g = float(env["proprio"]["gripper"])
        skip = self.twin.held_parts() if real_g > 0.07 and reason != "grip" else set()
        skip = set(skip) | {self.twin.scene_names[j] for j, pe in enumerate(scene.parts)
                            if j < len(self.twin.scene_names) and getattr(pe, "conf", 1.0) <= 0.0}
        moved = self.twin.apply_scene(scene, skip=skip)
        from scripted import make_expert
        self.expert = make_expert(self.twin.sim)
        self.resyncs.append({"step": step, "reason": reason, "moved": moved})

    # Parts can only be on the table in front of the arm (spawn area + fixture, generous): world x, y bounds
    TABLE_X = (0.30, 1.20)
    TABLE_Y = (-0.75, 0.65)

    def perceive(self, images, goal, proprio, expect=None):
        from classical.perception import estimate_scene
        if getattr(self, "_perceive_hook", None) is not None:   # offline evaluation hook (eval_hooks.py)
            return self._perceive_hook(images, goal, proprio, expect, estimate_scene)
        sc = estimate_scene(images, goal, proprio, expect)
        keep = [p for p in sc.parts if self.TABLE_X[0] <= float(p.pos[0]) <= self.TABLE_X[1]
                and self.TABLE_Y[0] <= float(p.pos[1]) <= self.TABLE_Y[1]]
        if len(keep) != len(sc.parts):
            self.diag.append({"off_table": [(p.part, [round(float(v), 3) for v in p.pos[:2]])
                                            for p in sc.parts if all(p is not k for k in keep)]})
            sc.parts = keep
        self._dedupe(sc)
        return sc

    DEDUPE_MAX = 0.015   # m; also at most 0.75 x the part's nominal size (M number), so touching neighbours stay apart

    def _dedupe(self, sc) -> None:
        """Two detections of one kit id closer than a part can be to another of its kind are one part: keep the more
        confident (tg034 s10: the look saw the standing M30 twice, 3 mm apart, from the wrist and the right camera;
        the twin got two interpenetrating bolts and its goal bolt was pushed off)."""
        import re
        parts, drop = list(sc.parts), set()
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a, b = parts[i], parts[j]
                if i in drop or j in drop or a.part != b.part:
                    continue
                m = re.search(r"_m(\d+)", a.part)
                lim = min(self.DEDUPE_MAX, 0.00075 * float(m.group(1))) if m else self.DEDUPE_MAX
                if float(np.linalg.norm(np.asarray(a.pos[:2], float) - np.asarray(b.pos[:2], float))) < lim:
                    drop.add(j if float(getattr(a, "conf", 1.0)) >= float(getattr(b, "conf", 1.0)) else i)
        if drop:
            self.diag.append({"dedupe": [(parts[k].part, [round(float(v), 4) for v in parts[k].pos[:2]],
                                          round(float(getattr(parts[k], "conf", 1.0)), 2)) for k in sorted(drop)]})
            sc.parts = [p for k, p in enumerate(parts) if k not in drop]

    def parse(self, instruction, scene, images=None, goal=None):
        """TaskSpec from the instruction. Only when the parser fails or finds no goal, the goal views (the finished
        scene) stand in: goalcheck.infer_spec reads which parts moved and which seats filled."""
        if getattr(self, "_parse_hook", None) is not None:      # offline evaluation hook (eval_hooks.py)
            return self._parse_hook(instruction, scene)
        from classical.taskspec import parse
        try:
            spec = parse(instruction, scene)
        except Exception as exc:
            spec = None
            self.diag.append({"parse_error": f"{type(exc).__name__}: {exc}"[:160]})
        if getattr(self, "real", False):
            if spec is None:
                raise RuntimeError("no parse on the real arm")
            return spec
        if spec is not None and spec.goals:
            if images and goal and self.crosscheck:
                # a confident but wrong parse of a new phrasing: the goal views (which parts end where) repair it
                # when a one-edit change explains them clearly better (0/382 false repairs on recorded episodes)
                try:
                    from classical import goalcheck
                    spec2, chk, _ev = goalcheck.check_and_fix(spec, scene, images, goal)
                    if spec2 is not None and spec2.goals and len(spec2.goals) == len(spec.goals) \
                            and len(set(g.part for g in spec2.goals)) == len(spec2.goals):
                        changed = [(g.part, g.seat, g.on, g.pose) for g in spec2.goals] != \
                                  [(g.part, g.seat, g.on, g.pose) for g in spec.goals]
                        self.diag.append({"crosscheck": round(float(getattr(chk, "score", 0.0)), 3),
                                          "changed": changed})
                        return spec2
                except Exception as exc:
                    self.diag.append({"crosscheck_error": f"{type(exc).__name__}: {exc}"[:160]})
            return spec
        if images and goal:
            try:
                from classical import goalcheck
                spec2, src = goalcheck.fallback(spec, scene, images, goal)
                self.diag.append({"spec_from": src})
                if spec2 is not None and spec2.goals:
                    return spec2
            except Exception as exc:
                self.diag.append({"fallback_error": f"{type(exc).__name__}: {exc}"[:160]})
        if spec is None:
            raise RuntimeError("no task from the instruction or the goal views")
        return spec

    # ------------------------------------------------------------------ build
    def _build(self, env: dict):
        t0 = time.time()
        from twin import Twin
        if self._oracle is not None:
            self.twin = Twin.clone(self._oracle, self._noise)
        else:
            images = {c: _decode(v) for c, v in env["images"].items()}
            goal = {c: _decode(v) for c, v in (env.get("goal") or {}).items()}
            self.home_images, self.goal_images = images, goal
            t1 = time.time()
            self.scene = self.perceive(images, goal, env["proprio"], None)
            self.scene0 = self.scene
            # real arm (perception's sim/real detector, decided once at step 0): the goal views are photos taken
            # at another time, so the goal-view check and fallback stay off; the parser alone sets the task
            self.real = bool(getattr(self.scene, "real", False))
            # sim-only speed-ups need BOTH real cues absent: a real scene with one cue missed must not run them
            self.maybe_real = bool(getattr(self.scene, "maybe_real", False)) or self.real
            self._tray_clear(self.real)
            self._sim_fast(self.maybe_real)
            self._sim_fast_turn(self.maybe_real)
            self._sim_grip(self.maybe_real)
            self._sim_sort(self.maybe_real)
            if self.real:
                self.crosscheck = False
                self.diag.append({"real": True})
                self._real_sizes(env.get("task_id", ""))
            t2 = time.time()
            self.spec = self.parse(env.get("instruction", ""), self.scene, images, goal)
            t3 = time.time()
            self.twin, self.spec, self.scene = self._twin_with_fallbacks(self.spec, self.scene, images, goal)
            self.t_parts = {"perceive": round(t2 - t1, 3), "parse": round(t3 - t2, 3), "twin": round(time.time() - t3, 3)}
            # real arm: no look re-estimate. On 58 real recordings a re-estimate near the look pose added ~1.7 false
            # parts per episode and lost or misplaced the target in 7 (the step-0 fixture-phantom filters need the HOME
            # view); the hover refines set each grasp from the step-0 estimate instead
            if self.use_look and not self.real:
                self.look_state = "go"
        if self._oracle is not None:   # (privileged eval modes: no perception, so never the real arm)
            self._sim_fast(False)
            self._sim_fast_turn(False)
            self._sim_grip(False)
            self._sim_sort(False)
        from scripted import make_expert
        from governor import Governor
        self.expert = make_expert(self.twin.sim)
        self.gov = Governor(self.twin.env.model, speed_max=0.52 if self.speed > 0 else 0.45)
        self.t_build = time.time() - t0

    # The real-arm final runs the two public tasks only; their part sizes are public (the task files). On the real
    # arm a part is often seen by one tripod only, so its size is the weakest estimate: sizes come from here instead.
    _REAL_KITS = {"bolt_to_tray": {"bolt": ["bolt_m30x100"], "washer": ["washer_m33"]},
                  "bolt_and_nut_to_fixture": {"bolt": ["bolt_m16x50", "bolt_m24x70"], "nut": ["nut_m30"]}}

    def _real_sizes(self, task_id: str):
        kits = self._REAL_KITS.get(str(task_id))
        if not kits:
            return
        by_kind: dict[str, list] = {}
        for pe in self.scene.parts:
            by_kind.setdefault(pe.part.split("_")[0], []).append(pe)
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
            elif len(parts) == len(want):   # two bolts: the perceived sizes keep their order
                from classical.kit_tables import PARTS
                size = lambda k: float(PARTS.get(k, {}).get("m", 0.0))
                ranked = sorted(parts, key=lambda pe: (size(pe.part), pe.part))
                for pe, k in zip(ranked, sorted(want, key=size)):
                    if pe.part != k:
                        changed.append((pe.part, k))
                        pe.part = k
        if changed:
            self.diag.append({"real_sizes": changed})

    # ------------------------------------------------------------------ twin build with fallbacks
    _SEAT_PART = {"bore_m16": "bolt_m16x50", "bore_m24": "bolt_m24x70", "bore_m30": "bolt_m30x100",
                  "hex_m24": "nut_m24", "hex_m30": "nut_m30", "hex_m36": "nut_m36"}

    def _relabel_to_seats(self, spec, scene):
        """A bolt or nut going into its own hole or pocket must be that size: when perception's size breaks the
        engine's fit rules, the seat named by the instruction decides (the scene part is relabelled with it)."""
        import copy
        spec2, scene2 = copy.deepcopy(spec), copy.deepcopy(scene)
        changed = False
        for g in spec2.goals:
            want = self._SEAT_PART.get(g.seat)
            if not want:
                continue
            pr = next((p for p in spec2.parts if p.id == g.part), None)
            if pr is None or pr.part.split("_")[0] != want.split("_")[0] or pr.part == want:
                continue
            old = pr.part
            pr.part = want
            if 0 <= pr.instance < len(scene2.parts):
                scene2.parts[pr.instance].part = want
            for g2 in spec2.goals:          # ids are kit ids: keep the goals pointing at the part
                if g2.part == old:
                    g2.part = want
                if g2.on == old:
                    g2.on = want
            pr.id = want if pr.id == old else pr.id
            changed = True
        return (spec2, scene2) if changed else (None, None)

    def _twin_with_fallbacks(self, spec, scene, images, goal):
        """Twin.from_estimate, and when the engine rejects the task (a part that does not fit its seat, a washer that
        does not fit over its bolt): the seat-fit relabel, then the goal-view repair, then the spec from the views."""
        from twin import Twin
        tries = [("parse", spec, scene)]
        errs = []
        for i in range(4):
            name, sp, sc = tries[i] if i < len(tries) else (None, None, None)
            if sp is None:
                if i == 1:
                    sp, sc = self._relabel_to_seats(spec, scene)
                    name = "relabel"
                elif i == 2 and images and goal:
                    try:
                        from classical import goalcheck
                        sp, _chk, _ev = goalcheck.check_and_fix(spec, scene, images, goal)
                        sc, name = scene, "goalcheck"
                    except Exception as exc:
                        errs.append(f"goalcheck: {type(exc).__name__}: {exc}"[:120])
                        sp = None
                elif i == 3 and images and goal:
                    try:
                        from classical import goalcheck
                        sp, sc, name = goalcheck.infer_spec(scene, images, goal), scene, "views"
                    except Exception as exc:
                        errs.append(f"views: {type(exc).__name__}: {exc}"[:120])
                        sp = None
            if sp is None or not getattr(sp, "goals", None):
                continue
            try:
                tw = Twin.from_estimate(sp, sc)
                if name != "parse":
                    self.diag.append({"twin_fallback": name, "errors": errs})
                return tw, sp, sc
            except Exception as exc:
                errs.append(f"{name}: {type(exc).__name__}: {exc}"[:160])
        raise RuntimeError("no buildable task: " + " | ".join(errs))

    # ------------------------------------------------------------------ look pose
    def _look_chunk(self) -> list[dict]:
        """Joint-space move to LOOK_Q (accel-ramped, governed), then a few held steps; the twin steps along."""
        acts, last = [], np.zeros(6)
        for _ in range(self.chunk):
            self.look_steps = getattr(self, "look_steps", 0) + 1
            if self.look_steps > 48:   # never reached (governor): use the views from here
                self.look_state = "settle"
                break
            tgt = np.asarray(self.twin.env.target, float)[:6]
            err = self.LOOK_Q - tgt
            if np.abs(err).max() < 1e-4:
                if self.look_held >= self.LOOK_SETTLE:
                    self.look_state = "settle"
                    break
                self.look_held += 1
                dq = np.zeros(6)
            else:
                v = np.clip(err, -self.LOOK_VMAX, self.LOOK_VMAX)
                # slow down near the end: |dq| <= sqrt(2 a d) with a = ACCEL per step
                v = np.sign(v) * np.minimum(np.abs(v), np.sqrt(2 * 0.012 * np.abs(err)) + 1e-4)
                v = np.where(np.abs(v) > np.abs(last) + 0.012, np.sign(v) * (np.abs(last) + 0.012), v)
                dq, _ = self.gov.limit(tgt, v)
                dq = np.clip(dq, -MAX_DQ, MAX_DQ)
            self.twin.step(dq, 1.0)
            last = dq
            acts.append({"type": "joint_delta", "values": [float(v) for v in dq], "gripper": 1.0})
        return acts

    FIXTURE_MEAN = True        # the look's fixture estimate averaged with step 0's (sim; see _fixture_mean)
    FIXTURE_MEAN_MAX = 0.006   # m: estimates further apart than this are not averaged (the look's is kept)

    def _fixture_mean(self, scene) -> None:
        """The fixture as the mean of the step-0 (HOME) and the look estimates: their errors are nearly independent
        (sim, 40 episodes: HOME 1.01 mm, look 0.83 mm, mean 0.53 mm). Not on the real arm, where real.py measures it."""
        s0 = getattr(self, "scene0", None)
        if not self.FIXTURE_MEAN or self.real or s0 is None or s0.fixture_xy is None or scene.fixture_xy is None:
            return
        f0, f1 = np.asarray(s0.fixture_xy, float), np.asarray(scene.fixture_xy, float)
        if float(np.linalg.norm(f0 - f1)) > self.FIXTURE_MEAN_MAX:
            self.diag.append({"fixture_mean": "skipped", "d_mm": round(float(np.linalg.norm(f0 - f1)) * 1000, 2)})
            return
        dyaw = (float(scene.fixture_yaw) - float(s0.fixture_yaw) + math.pi) % (2 * math.pi) - math.pi
        scene.fixture_xy = 0.5 * (f0 + f1)
        scene.fixture_yaw = float(s0.fixture_yaw) + 0.5 * dyaw
        self.diag.append({"fixture_mean": [round(float(v), 4) for v in scene.fixture_xy]})

    def _look_perceive(self, env: dict):
        """At the look pose: a new estimate from the look views; rebuild the twin from it, arm where it is."""
        from twin import Twin
        t0 = time.time()
        images = {c: _decode(v) for c, v in env["images"].items()}
        pro = env["proprio"]
        target = np.array(self.twin.env.target, float)
        try:
            scene = self.perceive(images, None, pro, None)
            # Sizes from step 0: the side views at HOME see a part's length and height; top-down at the look pose a
            # standing bolt or a nut on its face is easily one size off. A look part within 3 cm of a step-0 part of
            # the same kind takes that part's kit id (the look still sets the pose and drops step-0 false parts).
            for pe in scene.parts:
                best, bd = None, 0.03
                for h in self.scene.parts:
                    if h.part.split("_")[0] != pe.part.split("_")[0]:
                        continue
                    dd = float(np.linalg.norm(np.asarray(h.pos[:2]) - np.asarray(pe.pos[:2])))
                    if dd < bd:
                        best, bd = h, dd
                # ...unless step 0 never had the part in the wrist view and the look has (a ~10 px washer at HOME
                # is read as a nut or the wrong size; the wrist at the look sees it whole)
                home_wrist = "wrist" in (getattr(best, "views", None) or ["wrist"]) if best is not None else True
                look_wrist = "wrist" in (getattr(pe, "views", None) or [])
                if best is not None and best.part != pe.part and (home_wrist or not look_wrist):
                    self.diag.append({"look_relabel": [pe.part, best.part]})
                    pe.part = best.part
            # a part the step-0 estimate did not have (no same-kind part within 5 cm) needs a confident look
            new_only = []
            for pe in scene.parts:
                seen = any(h.part.split("_")[0] == pe.part.split("_")[0]
                           and float(np.linalg.norm(np.asarray(h.pos[:2]) - np.asarray(pe.pos[:2]))) < 0.05
                           for h in self.scene.parts)
                if not seen and float(getattr(pe, "conf", 1.0)) < 0.7:
                    new_only.append(pe)
            if new_only:
                self.diag.append({"look_dropped": [(p.part, round(float(p.conf), 2)) for p in new_only]})
                scene.parts = [p for p in scene.parts if all(p is not q for q in new_only)]
            if len(scene.parts) < len(self.scene.parts) - 1 and self.scene.parts:
                raise RuntimeError(f"look sees {len(scene.parts)} parts, home saw {len(self.scene.parts)}")
            self._fixture_mean(scene)
            spec = self.parse(env.get("instruction", ""), scene)
            if len(spec.goals) != len(self.spec.goals):
                raise RuntimeError("look parse differs in goal count")
            tw, spec, scene = self._twin_with_fallbacks(spec, scene, getattr(self, "home_images", None),
                                                        getattr(self, "goal_images", None))
        except Exception as exc:
            self.diag.append({"look_error": f"{type(exc).__name__}: {exc}"[:200]})
            tw, scene, spec = None, None, None
        if tw is not None:
            d = tw.env.data
            d.qpos[:6] = np.asarray(pro["joint_pos"], float)
            d.qvel[:6] = np.asarray(pro["joint_vel"], float)
            tw.env.target = target.copy()
            tw.env.q_cmd = target.copy()
            import mujoco
            mujoco.mj_forward(tw.env.model, d)
            tw.env._refresh_scene_kinematics()
            tw.sim.obs = tw.env._obs()
            self.twin, self.scene, self.spec = tw, scene, spec
            from governor import Governor
            self.gov = Governor(self.twin.env.model, speed_max=0.52 if self.speed > 0 else 0.45)
        from scripted import make_expert
        self.expert = make_expert(self.twin.sim)
        self.look_state = "done"
        self.t_parts["look"] = round(time.time() - t0, 3)

    # ------------------------------------------------------------------ hover refine
    def _goal_part_of_phase(self, phase: str) -> str:
        head = phase.split("/", 1)[0]          # "g0:bolt_m16x50"
        return head.split(":", 1)[1] if ":" in head else ""

    def _hover_refine(self, env: dict, step: int):
        name = self.pending_refine
        self.pending_refine = None
        if not name or name not in self.twin.scene_names:
            return
        j = self.twin.scene_names.index(name)
        images = {c: _decode(v) for c, v in env["images"].items()}
        prior = self.twin.current_scene(self.scene)
        t0 = time.time()
        try:
            from classical.perception import refine
            new = refine(images, env["proprio"], prior, j)
        except Exception as exc:
            self.refines.append({"step": step, "part": name, "error": f"{type(exc).__name__}: {exc}"[:120]})
            return
        pe, pp = new.parts[j], prior.parts[j]
        jump = float(np.linalg.norm(np.asarray(pe.pos[:2]) - np.asarray(pp.pos[:2])))
        rec = {"step": step, "part": name, "conf": round(float(getattr(pe, "conf", 1.0)), 2),
               "jump_mm": round(jump * 1000, 1), "s": round(time.time() - t0, 3)}
        conf = float(getattr(pe, "conf", 1.0))
        # a contact-rich move (a push, a topple) can leave the part far from the twin's belief: a large jump is
        # taken from a confident fit (tg007 s13: the refine saw the pushed bolt 58 mm away at conf 0.65)
        if conf >= self.REFINE_MIN_CONF and (jump <= self.REFINE_MAX_JUMP
                                              or (jump <= self.REFINE_MAX_JUMP_CONF and conf >= 0.6)):
            if jump < self.REFINE_XY_ONLY:
                # a small correction moves the part in xy only and keeps the twin's settled height and orientation:
                # re-posing a nut on its edge or a standing bolt from the fit rocked it in the twin, whose pick check
                # then failed and re-picked with an open hand while the real part was held (tg028 s10)
                import copy as _copy
                pe = _copy.copy(pe)
                pe.pos = np.array([float(pe.pos[0]), float(pe.pos[1]), float(pp.pos[2])])
                dyaw = _heading_delta(pp.quat, pe.quat)
                if dyaw is not None and abs(dyaw) < np.radians(15):   # small turn about the vertical, tilt kept
                    pe.quat = _quat_mul_wxyz(np.array([np.cos(dyaw / 2), 0.0, 0.0, np.sin(dyaw / 2)]),
                                             np.asarray(pp.quat, float))
                    rec["dyaw_deg"] = round(float(np.degrees(dyaw)), 2)
                else:
                    pe.quat = np.asarray(pp.quat, float)
                rec["xy_only"] = True
            only = copy_scene_one(prior, j, pe)
            self.twin.apply_scene(only, skip=set(self.twin.scene_names) - {name})
            rec["applied"] = True
            if self.reyaw:   # the pick fixed its grasp yaw at the hover, from the pose before this refine
                rec["reyaw"] = _reset_grasp_yaw(self.expert, name)
        self.refines.append(rec)

    # ------------------------------------------------------------------ act
    def act(self, env: dict) -> dict:
        t0 = time.perf_counter()
        try:
            return self._act(env)
        except Exception as exc:
            # counted and logged (the server turns it into a held step; an evaluator sees act_errors / the header)
            self.act_errors = getattr(self, "act_errors", 0) + 1
            self.diag.append({"step": env.get("step"), "act_error": f"{type(exc).__name__}: {exc}"[:200]})
            raise
        finally:
            if env.get("episode_id") == self.episode_id:
                self.t_act = getattr(self, "t_act", 0.0) + (time.perf_counter() - t0)

    def _over_budget(self) -> bool:
        return getattr(self, "t_act", 0.0) > self.PERCEPTION_BUDGET_S

    def _act(self, env: dict) -> dict:
        ep, step = env.get("episode_id"), int(env.get("step", 0))
        key = (ep, step)
        if key in self.cache:  # same (episode, step) -> same reply
            return self.cache[key]
        if ep != self.episode_id or step == 0:
            keep = {k: getattr(self, k, None) for k in ("_oracle", "_noise", "_perceive_hook", "_parse_hook",
                                                         "_refine_hook")}
            self.reset()
            self.__dict__.update(keep)
            self.episode_id = ep
            self.t_act = 0.0
            self.build_fail = 0
            self.build_fail_calls = 0
        if self.twin is None and self.build_fail >= 3 and (self.build_fail_calls % 4) != 0:
            self.build_fail_calls += 1
            hold = {"type": "action_chunk",
                    "actions": [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}] * 16}
            self.cache[key] = hold
            return hold
        if self.twin is None:
            self.build_fail_calls = getattr(self, "build_fail_calls", 0) + 1
            try:
                self._build(env)
            except Exception as exc:  # perception or parsing failed: hold still, try again on the next call
                import traceback
                traceback.print_exc()
                self.build_fail += 1
                self.twin = None
                self.diag.append({"step": step, "build_error": f"{type(exc).__name__}: {exc}"[:200]})
                hold = {"type": "action_chunk",
                        "actions": [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}] * 2}
                self.cache[key] = hold
                return hold
        pro = env["proprio"]
        if self._dwell_on is None:   # decided once, at the first call with a twin (step 0 unless the build failed)
            # The twin is built with its arm at HOME and its joint target there; the real arm's target starts where
            # the real arm stands. A real start off HOME (the real dataset has starts up to 0.18-0.58 rad off it)
            # would leave the two targets apart for the whole episode (every chunk lands that far off), and the
            # unwind would push the real arm further away. Start the twin's arm and target at the measured joints.
            jp0 = np.asarray(pro["joint_pos"], float)
            e0 = self.twin.arm_error(jp0)
            if e0 > self.START_SYNC_ERR:
                self.twin.sync_arm(jp0, np.zeros(6))
                self.twin.env.target = jp0.copy()
                self.twin.env.q_cmd = jp0.copy()
                self.start_synced = round(float(e0), 4)
                self.diag.append({"step": step, "start_sync": self.start_synced})
            g0 = float(pro["gripper"])
            self.dwell_unlike = abs(g0 - float(self.twin.sim.obs.gripper)) > self.DWELL_START_DIFF
            self._dwell_on = bool(self.DWELL and (self.DWELL_FORCE or self.real or self.dwell_unlike))
            self._fgov_on = bool(self.FORCE_GOV and (self.real or self.FORCE_GOV_SIM))
            if self._dwell_on:
                self.diag.append({"step": step, "dwell_on": {"real": bool(self.real), "unlike": self.dwell_unlike,
                                                             "g_real": round(g0, 3)}})
        jp = np.asarray(pro["joint_pos"], float)
        err = self.twin.arm_error(jp)
        d = {"step": step, "arm_err": round(err, 5), "grip_real": round(float(pro["gripper"]), 4),
             "grip_twin": round(float(self.twin.sim.obs.gripper), 4) if self.twin.sim.obs is not None else None}
        if err > 0.01:  # the twin drifted from the real arm: snap the arm (parts keep their twin poses)
            self.twin.sync_arm(jp, pro["joint_vel"])
            d["synced"] = True
        # Unwind: the real arm is held back by contact the twin does not have, so the commanded target has run
        # ahead of it. When the contact gives, the servo would snap the arm to the target (a 0.62 m/s flange stop
        # in a push). Bring the target back to the measured arm before the expert goes on.
        lead = np.asarray(self.twin.env.target, float)[:6] - jp
        if self.unwind and err > self.UNWIND_ERR and np.abs(lead).max() > self.UNWIND_ERR:
            acts = []
            for _ in range(4):
                lead = np.asarray(self.twin.env.target, float)[:6] - np.asarray(self.twin.env.data.qpos[:6], float)
                if np.abs(lead).max() < 0.01:
                    break
                dq = np.clip(-lead, -0.04, 0.04)
                self.twin.step(dq, self.last_g)
                acts.append({"type": "joint_delta", "values": [float(v) for v in dq], "gripper": float(self.last_g)})
            if acts:
                self.unwinds = getattr(self, "unwinds", 0) + 1
                d["unwind"] = round(float(np.abs(jp - np.asarray(self.twin.env.target, float)[:6]).max()), 4)
                return self._reply(key, d, acts, "unwind")
        g_real, g_twin = float(pro["gripper"]), float(self.twin.sim.obs.gripper)
        # A mismatch is only one hand empty (closed on nothing, ~0.073) while the other holds something. Both
        # holding at different widths (another grasp of the same part) is not a reason to re-plan.
        real_empty, twin_empty = g_real < self.GRIP_EMPTY, g_twin < self.GRIP_EMPTY
        if self.last_g < 0.5 and real_empty != twin_empty and abs(g_real - g_twin) > self.GRIP_TOL:
            self.grip_bad += 1
        else:
            self.grip_bad = 0
        if self.grip_bad >= self.GRIP_CALLS:
            self._resync(env, "grip", step)
            self.grip_bad = 0
            d["resync"] = "grip"
        # The twin's expert finished (every goal placed in the twin) but the runner still calls: the real
        # episode did not succeed (success ends it after the hold). Re-perceive and carry on from the real scene.
        if self.expert.done:
            if self.done_step is None:
                self.done_step = step
            elif step - self.done_step >= self.DONE_WAIT:
                self._resync(env, "not_done", step)
                self.done_step = None
                d["resync"] = "not_done"
        if self._over_budget():   # out of perception time: keep the current twin, drop pending perception
            self.pending_refine = None
            if self.look_state in ("go", "settle"):
                self.look_state = "done"
        if self.look_state == "go":
            acts = self._look_chunk()
            if acts:
                return self._reply(key, d, acts, "look")
        if self.look_state == "settle":
            self._look_perceive(env)
            d["look"] = True
        if self.pending_refine:
            self._hover_refine(env, step)
            d["refine"] = self.refines[-1] if self.refines else None
        actions = []
        n = self.chunk
        from scripted.core import guard_dq
        g_meas = float(pro["gripper"])
        pending = None
        if self._deferred is not None:   # the move held back at the end of the last chunk (gripper dwell)
            if self._deferred[2] is not self.expert:   # the expert was rebuilt since: its move is stale
                self._deferred = None
            else:
                hold = self._dwell_hold(g_meas, step)
                if hold:
                    return self._reply(key, d, hold, "dwell")
                pending, self._deferred = self._deferred[:2], None
        for _ in range(n):
            if pending is not None:
                (dq, g), pending = pending, None
            else:
                if self.expert.done:
                    self.done = True
                    break
                try:
                    dq, g = self.expert.act(self.twin.sim)
                except Exception as exc:  # an expert bug must not stall the episode: rebuild it from the twin state
                    import traceback
                    traceback.print_exc()
                    self.diag.append({"step": step, "expert_error": f"{type(exc).__name__}: {exc}"[:160]})
                    self.expert_errors = getattr(self, "expert_errors", 0) + 1
                    if self.expert_errors > 5:
                        break
                    from scripted import make_expert
                    self.expert = make_expert(self.twin.sim)
                    continue
                ph = str(getattr(self.expert, "phase", ""))
                last = ph.rsplit(":", 1)[-1]
                if last in self.GRIP_PHASES or last.endswith("_close"):
                    self._grip_seen = True
                elif self._dwell_on and self._grip_seen and float(np.max(np.abs(dq))) > self.DWELL_MOVE:
                    # the first arm move after a grip phase: it waits for the measured hand at a chunk boundary
                    self._grip_seen = False
                    if actions:
                        self._deferred = (dq, g, self.expert)
                        break
                    hold = self._dwell_hold(g_meas, step)
                    if hold:
                        self._deferred = (dq, g, self.expert)
                        return self._reply(key, d, hold, "dwell")
            ph = str(getattr(self.expert, "phase", ""))
            prev_ph, self._prev_phase = self._prev_phase, ph
            if (self.use_hover_refine and any(t in ph for t in self.REFINE_PHASES) and actions
                    and self._goal_part_of_phase(ph) not in self.twin.held_parts()):
                part = self._goal_part_of_phase(ph)
                # a new descent onto this part (another grasp after a push, a stage or a resync) refines again: the
                # count was per episode, so every later grasp went in blind (tg007 s10: the bolt pushed over lay
                # elsewhere than the twin's, and each grasp took its shank and lost it)
                if self.REFINE_EACH_DESCENT and prev_ph != ph and part.startswith(self.REFINE_EACH_DESCENT_KINDS):
                    self.refined[part], self.descend_steps[part] = 0, 0
                self.descend_steps[part] = self.descend_steps.get(part, 0) + 1
                # refine 1: at the start of the descent (12-30 cm over the part); refine 2 (flag): DESCENT_REFINE2
                # steps later, closer, while the part is still clear of the fingers
                second = (self.refine_twice and self.refined.get(part, 0) == 1
                          and self.descend_steps[part] == self.DESCENT_REFINE2)
                if part and (self.refined.get(part, 0) < 1 or second):
                    # end the chunk here; the next call refines this part from the wrist view, then goes on
                    self.refined[part] = self.refined.get(part, 0) + 1
                    self.pending_refine = part
                    dq = guard_dq(self.twin.sim, np.asarray(dq, float))
                    dq, _info = self.gov.limit(np.asarray(self.twin.env.target, float)[:6], dq)
                    dq = self._tcp_cap(dq)
                    dq = np.clip(dq, -MAX_DQ, MAX_DQ)
                    g = float(np.clip(g, 0.0, 1.0))
                    self.twin.step(dq, g)
                    self.last_g = g
                    actions.append({"type": "joint_delta", "values": [float(v) for v in dq], "gripper": g})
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
                if self._fgov_left > 0:   # the last planned step pressed too hard: bring the target back to the arm
                    self._fgov_left -= 1
                    lead = np.asarray(self.twin.env.target, float)[:6] - np.asarray(self.twin.env.data.qpos[:6], float)
                    dq = np.clip(-0.5 * lead, -0.04, 0.04)
                self._twin_f = self._twin_step_force(dq, g)
            else:
                self.twin.step(dq, g)
            self.last_g = g
            actions.append({"type": "joint_delta", "values": [float(v) for v in dq], "gripper": g})
        if not actions:  # parked: hold still (a full chunk, so idle calls stay few)
            self.twin.step(np.zeros(6), 1.0)
            actions = [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}] * 8
            for _ in range(7):
                self.twin.step(np.zeros(6), 1.0)
        return self._reply(key, d, actions, str(getattr(self.expert, "phase", "")))

    def _tray_clear(self, real: bool) -> None:
        """Real arm: tray drops keep REAL_TRAY_BLOCK_CLEAR(_FLAT) from the block; otherwise the module's own values."""
        import scripted.skills_tray as _st
        names = ("TRAY_BLOCK_CLEAR", "TRAY_BLOCK_CLEAR_FLAT")
        if not all(hasattr(_st, n) for n in names):
            return
        if not hasattr(ClassicalPolicy, "_tray_clear_default"):
            ClassicalPolicy._tray_clear_default = {n: float(getattr(_st, n)) for n in names}
        for n in names:
            setattr(_st, n, float(getattr(self, "REAL_" + n)) if real else ClassicalPolicy._tray_clear_default[n])

    def _sim_fast(self, real: bool) -> None:
        """Simulation: the expert's free moves retimed (scripted.core.SIM_RETIME). The real arm, and every pipeline
        that does not build this policy (datagen), keep the expert's own timings."""
        from scripted import core as _core
        _core.SIM_RETIME = bool(self.SIM_FAST) and not real
        _core.SIM_FUSE = bool(self.SIM_FUSE) and not real

    def _sim_fast_turn(self, real: bool) -> None:
        """Simulation: InsertBolt's turn, lift and push-over moves retimed (scripted.skills_fixture.SIM_FAST_TURN). The
        real arm, and every pipeline that does not build this policy (datagen), keep the expert's own timings."""
        import scripted.skills_fixture as _sf
        _sf.SIM_FAST_TURN = bool(self.SIM_FAST_TURN) and not real

    # Simulation-only gripper timing of the expert (scripted.core, off by default): on when the arm is not real, so the
    # real arm runs the expert's own timings exactly.
    SIM_GRIP = False   # cand-k-sort: S2 off (net-lost flips on the farm gate)
    SIM_FAST_FLAGS = ("SIM_GRIP_SETTLED", "SIM_GRIP_CLEAR", "SIM_GRIP_PRECLOSE")

    # Simulation only (the scene is not the real cell): the expert's faster tray-sort transit and grasp descent
    # (scripted.skills_tray.SORT_FAST). The real arm keeps the expert's own timings.
    SIM_SORT = True

    def _sim_sort(self, real: bool) -> None:
        import scripted.skills_tray as _st
        if hasattr(_st, "SORT_FAST"):
            _st.SORT_FAST = bool(self.SIM_SORT) and not real

    # Simulation only: a TCP speed guard. The engine's protective stop measures the gripper TCP's speed (0.6 m/s); the
    # governor caps tool0 at 0.45 m/s on the commanded step alone, but a wrist turn and a lagging arm catching up still
    # reached 0.607 m/s at the TCP under stress (bolt_to_tray s20). From the twin's arm velocity (the twin tracks the
    # real arm), the step is scaled down from TCP_SOFT and held (target frozen) from TCP_HARD. Off on the real arm.
    TCP_SOFT = 0.40
    TCP_HARD = 0.48
    TCP_CMD_CAP = 0.36   # m/s: the commanded step's TCP speed (the servo overshoots the command by up to ~30%)

    TCP_GUARD_TRAY_ONLY = True   # cand-k-sort: the guard acts only in episodes with a tray goal (where SORT_FAST
                                 # runs), so every other episode stays action-identical to cand-k-slow

    def _tcp_cap(self, dq):
        if self.real or getattr(self, "maybe_real", False) or not self.TCP_HARD:
            return dq
        if self.TCP_GUARD_TRAY_ONLY and not any(getattr(g, "seat", None) == "tray"
                                                for g in getattr(self.twin.env.task, "goals", [])):
            return dq
        import mujoco
        env = self.twin.env
        m, d = env.model, env.data
        from rc_engine import embodiment as _emb
        jac = np.zeros((3, m.nv))   # per call: every twin model has its own nv (its parts' free joints)
        mujoco.mj_jacSite(m, d, jac, None, m.site(_emb.GRIPPERFRAME).id)
        dq = np.asarray(dq, float)
        # the commanded step's own TCP speed (the governor caps tool0 only; a wrist turn adds speed at the TCP): the
        # stress layout bolt_to_tray s20 still stopped at 0.605 m/s TCP with 0.575 at tool0 under the reactive cap alone
        nv_arm = len(self.gov.vadr)
        v_cmd = float(np.linalg.norm(jac[:, self.gov.vadr] @ dq[:nv_arm])) / 0.05
        if v_cmd > self.TCP_CMD_CAP:
            self.tcp_caps = getattr(self, "tcp_caps", 0) + 1
            dq = dq * (self.TCP_CMD_CAP / v_cmd)
        v_now = float(np.linalg.norm(jac @ d.qvel))
        if v_now <= self.TCP_SOFT:
            return dq
        self.tcp_caps = getattr(self, "tcp_caps", 0) + 1
        self.tcp_peak = max(getattr(self, "tcp_peak", 0.0), v_now)
        f = max(0.0, (self.TCP_HARD - v_now) / (self.TCP_HARD - self.TCP_SOFT))
        return np.asarray(dq, float) * f

    def _sim_grip(self, real: bool) -> None:
        import scripted.core as _core
        for n in self.SIM_FAST_FLAGS:
            if hasattr(_core, n):
                setattr(_core, n, bool(self.SIM_GRIP) and not real)

    def _twin_step_force(self, dq, g) -> float:
        """Step the twin and return that step's mean TCP force (N); the twin's running peaks are kept."""
        env = self.twin.env
        peaks = getattr(env, "safety_peaks", None)
        if not isinstance(peaks, dict) or "tcp_force_n" not in peaks:
            self.twin.step(dq, g)
            return 0.0
        saved = dict(peaks)
        env.safety_peaks = dict.fromkeys(saved, 0.0)
        try:
            self.twin.step(dq, g)
        finally:
            f = float(env.safety_peaks.get("tcp_force_n", 0.0))
            env.safety_peaks = {k: max(saved[k], env.safety_peaks.get(k, 0.0)) for k in saved}
        return f

    def _dwell_hold(self, g_meas: float, step: int):
        """Hold steps while the measured hand is still on its way to the twin's opening; None: go on."""
        g_twin = float(self.twin.sim.obs.gripper)
        caught = abs(g_meas - g_twin) < self.DWELL_TOL
        still = self._dwell_prev is not None and abs(g_meas - self._dwell_prev) < self.DWELL_STILL
        if caught or still or self._dwell_steps >= self.DWELL_MAX:
            if self._dwell_steps:
                self.dwells.append({"step": step, "held": self._dwell_steps, "g_real": round(g_meas, 3),
                                    "g_twin": round(g_twin, 3)})
            self._dwell_prev, self._dwell_steps = None, 0
            return None
        self._dwell_prev = g_meas
        self._dwell_steps += self.DWELL_HOLD
        acts = []
        for _ in range(self.DWELL_HOLD):
            self.twin.step(np.zeros(6), self.last_g)
            acts.append({"type": "joint_delta", "values": [0.0] * 6, "gripper": float(self.last_g)})
        return acts

    def _reply(self, key, d, actions, phase):
        d["phase"] = phase
        d["n"] = len(actions)
        self.diag.append(d)
        if self.verbose:
            print(d, flush=True)
        reply = {"type": "action_chunk", "actions": actions}
        self.cache[key] = reply
        self.last_step = key[1]
        return reply
