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
    PERCEPTION_BUDGET_S = 30.0   # cumulative /act seconds after which no more perception runs (the 60 s budget
                                 # ends the repetition; the twin + expert alone cost ~0.1 s per call)
    DONE_WAIT = 24       # steps after the twin's success before a still-running episode counts as failed
    # Look pose (perception worker): palm 0.56 m over (0.70, -0.20) world, pointing down; the wrist camera sees
    # the whole spawn area there, unlike at HOME where the open gripper hides the lower 40% of its view.
    LOOK_Q = np.array([-3.1783, -1.6369, -1.8017, -1.2738, 1.5708, 0.3560])
    LOOK_VMAX = 0.04     # rad per step toward the look pose
    LOOK_SETTLE = 4      # held steps at the look pose before its images are used
    REFINE_PHASES = (":pick:descend",)
    REFINE_MAX_JUMP = 0.03   # m: a refine moving a part farther than this is not trusted
    REFINE_MIN_CONF = 0.5

    def __init__(self, chunk: int = 16, verbose: bool = False, resync: str = "perc", look: bool = True,
                 hover_refine: bool = True):
        self.chunk = int(chunk)
        self.use_look = bool(look)
        self.use_hover_refine = bool(hover_refine)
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
        self.pending_refine: str | None = None
        self.refines: list[dict] = []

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
        return sc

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
        if spec is not None and spec.goals:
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
            t2 = time.time()
            self.spec = self.parse(env.get("instruction", ""), self.scene, images, goal)
            t3 = time.time()
            self.twin, self.spec, self.scene = self._twin_with_fallbacks(self.spec, self.scene, images, goal)
            self.t_parts = {"perceive": round(t2 - t1, 3), "parse": round(t3 - t2, 3), "twin": round(time.time() - t3, 3)}
            if self.use_look:
                self.look_state = "go"
        from scripted import make_expert
        from governor import Governor
        self.expert = make_expert(self.twin.sim)
        self.gov = Governor(self.twin.env.model)
        self.t_build = time.time() - t0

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
                if best is not None and best.part != pe.part:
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
            self.gov = Governor(self.twin.env.model)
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
        if getattr(pe, "conf", 1.0) >= self.REFINE_MIN_CONF and jump <= self.REFINE_MAX_JUMP:
            only = copy_scene_one(prior, j, pe)
            self.twin.apply_scene(only, skip=set(self.twin.scene_names) - {name})
            rec["applied"] = True
        self.refines.append(rec)

    # ------------------------------------------------------------------ act
    def act(self, env: dict) -> dict:
        t0 = time.perf_counter()
        try:
            return self._act(env)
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
        jp = np.asarray(pro["joint_pos"], float)
        err = self.twin.arm_error(jp)
        d = {"step": step, "arm_err": round(err, 5), "grip_real": round(float(pro["gripper"]), 4),
             "grip_twin": round(float(self.twin.sim.obs.gripper), 4) if self.twin.sim.obs is not None else None}
        if err > 0.01:  # the twin drifted from the real arm: snap the arm (parts keep their twin poses)
            self.twin.sync_arm(jp, pro["joint_vel"])
            d["synced"] = True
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
        for _ in range(n):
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
            if self.use_hover_refine and any(t in ph for t in self.REFINE_PHASES) and actions:
                part = self._goal_part_of_phase(ph)
                if part and self.refined.get(part, 0) < 1:
                    # end the chunk here; the next call refines this part from the wrist view, then goes on
                    self.refined[part] = self.refined.get(part, 0) + 1
                    self.pending_refine = part
                    dq = guard_dq(self.twin.sim, np.asarray(dq, float))
                    dq, _info = self.gov.limit(np.asarray(self.twin.env.target, float)[:6], dq)
                    dq = np.clip(dq, -MAX_DQ, MAX_DQ)
                    g = float(np.clip(g, 0.0, 1.0))
                    self.twin.step(dq, g)
                    self.last_g = g
                    actions.append({"type": "joint_delta", "values": [float(v) for v in dq], "gripper": g})
                    break
            dq = guard_dq(self.twin.sim, np.asarray(dq, float))
            dq, _info = self.gov.limit(np.asarray(self.twin.env.target, float)[:6], dq)
            dq = np.clip(dq, -MAX_DQ, MAX_DQ)
            g = float(np.clip(g, 0.0, 1.0))
            self.twin.step(dq, g)
            self.last_g = g
            actions.append({"type": "joint_delta", "values": [float(v) for v in dq], "gripper": g})
        if not actions:  # parked: hold still (a full chunk, so idle calls stay few)
            self.twin.step(np.zeros(6), 1.0)
            actions = [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}] * 8
            for _ in range(7):
                self.twin.step(np.zeros(6), 1.0)
        return self._reply(key, d, actions, str(getattr(self.expert, "phase", "")))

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
