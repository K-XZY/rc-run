"""The policy's digital twin: its own copy of the scene, posed from an estimate, driven by the BT expert.

The twin is a headless rcsim.Sim (the engine's TabletopEnv, render off). It is built once per episode and then
stepped with exactly the actions the policy sends, so the commanded joint target is the real one. Three ways to
pose it:

    Twin.clone(real_sim)                 # privileged: a bit-exact copy of the real start (upper bound only)
    Twin.clone(real_sim, noise=...)      # privileged start + noise on the fixture and part poses (tolerance sweep)
    Twin.from_estimate(spec, scene)      # cameras + proprio only: TaskSpec + SceneEstimate (the real policy)

Everything engine-specific is behind this class (backend swap point, e.g. our own MJCF scene).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import mujoco
import numpy as np

CAMS = ("wrist", "left", "right")


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


@dataclass
class Noise:
    """Gaussian sigma per quantity, for the tolerance sweep (metres / radians)."""
    fixture_xy: float = 0.0
    fixture_yaw: float = 0.0
    part_xy: float = 0.0
    part_z: float = 0.0
    part_yaw: float = 0.0
    part_tilt: float = 0.0
    seed: int = 0

    def any(self) -> bool:
        return any(v > 0 for v in (self.fixture_xy, self.fixture_yaw, self.part_xy, self.part_z, self.part_yaw,
                                   self.part_tilt))


class Twin:
    def __init__(self, sim):
        self.sim = sim          # rcsim.Sim, render off
        self.env = sim.env
        self.log: list[dict] = []

    # ------------------------------------------------------------------ construction
    @classmethod
    def clone(cls, real_sim, noise: Noise | None = None) -> "Twin":
        """A copy of the real episode's start state. Privileged: evaluation of the upper bound only."""
        from rcsim import Sim
        env_r = real_sim.env
        sim = Sim(env_r.task_def, render=False)
        sim.env.render = False
        seed = int(env_r.episode.seed)
        sim.reset(seed)
        tw = cls(sim)
        m_r, d_r = env_r.model, env_r.data
        m, d = sim.env.model, sim.env.data
        if m_r.nq != m.nq or m_r.nv != m.nv:
            raise RuntimeError("twin model differs from the real one")
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        st = np.empty(mujoco.mj_stateSize(m_r, spec))
        mujoco.mj_getState(m_r, d_r, st, spec)
        mujoco.mj_setState(m, d, st, spec)
        sim.env.target = np.array(env_r.target, float)
        sim.env.q_cmd = np.array(env_r.q_cmd, float)
        mujoco.mj_forward(m, d)
        sim.env._refresh_scene_kinematics()
        if noise is not None and noise.any():
            tw._perturb(noise)
        sim.obs = sim.env._obs()
        tw.scene_names = [tp.name for tp in sim.env.task.parts] + list(sim.env.active_clutter)
        return tw

    def _perturb(self, nz: Noise) -> None:
        """Shift the fixture and every part by Gaussian noise, then let the parts settle (arm held at home)."""
        from rc_engine.tasks.fixture import FixturePose, seats_for, FIXTURE_SPEC
        env, d, m = self.env, self.env.data, self.env.model
        rng = np.random.default_rng(nz.seed)
        fp = env.fixture_pose
        dxy = rng.normal(0, nz.fixture_xy, 2)
        dyaw = float(rng.normal(0, nz.fixture_yaw))
        # parts leaning on the fixture move with it (rigidly about the fixture origin)
        c, s = math.cos(dyaw), math.sin(dyaw)
        new_fp = FixturePose(fp.x + dxy[0], fp.y + dxy[1], fp.yaw + dyaw)
        self.set_fixture(new_fp.x, new_fp.y, new_fp.yaw)
        for name in [tp.name for tp in env.task.parts] + list(env.active_clutter):
            adr = env.part_qpos[name]
            pos = d.qpos[adr:adr + 3].copy()
            quat = d.qpos[adr + 3:adr + 7].copy()
            rel = pos[:2] - np.array([fp.x, fp.y])
            leaning = self._leaning(name)
            if leaning:
                pos[:2] = np.array([fp.x, fp.y]) + dxy + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
                quat = _quat_mul(_yaw_quat(dyaw), quat)
            else:
                pos[:2] += rng.normal(0, nz.part_xy, 2)
                pos[2] += rng.normal(0, nz.part_z)
                quat = _quat_mul(_yaw_quat(float(rng.normal(0, nz.part_yaw))), quat)
                if nz.part_tilt > 0:
                    ax = rng.normal(0, 1, 3)
                    ax[2] = 0
                    ax /= np.linalg.norm(ax) + 1e-9
                    ang = float(rng.normal(0, nz.part_tilt))
                    qt = np.array([math.cos(ang / 2), *(math.sin(ang / 2) * ax)])
                    quat = _quat_mul(qt, quat)
            env._set_part(d, name, pos, quat / np.linalg.norm(quat))
        self.settle(40)

    def _leaning(self, name: str) -> bool:
        """A part touching the fixture at the start (leaning bolt)."""
        env, d, m = self.env, self.env.data, self.env.model
        fb = m.body("fixture").id if _has_body(m, "fixture") else -1
        pb = env.part_body[name]
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            r1, r2 = m.body_rootid[b1], m.body_rootid[b2]
            if pb in (b1, b2) and fb >= 0 and fb in (r1, r2):
                return True
        return False

    # ------------------------------------------------------------------ state edits
    def set_fixture(self, x: float, y: float, yaw: float) -> None:
        from rc_engine.tasks.fixture import FixturePose, seats_for, FIXTURE_SPEC
        env = self.env
        fp = FixturePose(float(x), float(y), float(yaw))
        env.fixture_pose = fp
        env.seats = seats_for(env.task.fixture_spec or FIXTURE_SPEC, fp)
        env.data.mocap_pos[env.fixture_mocap] = [fp.x, fp.y, 0.0]
        env.data.mocap_quat[env.fixture_mocap] = fp.quat()
        if env.episode is not None:
            env.episode.fixture = fp
        mujoco.mj_forward(env.model, env.data)

    def settle(self, n: int) -> None:
        m, d = self.env.model, self.env.data
        mujoco.mj_forward(m, d)
        for _ in range(n):
            mujoco.mj_step(m, d)
        self.env._refresh_scene_kinematics()

    # ------------------------------------------------------------------ stepping
    def step(self, dq, g: float):
        out = self.sim.step(np.asarray(dq, float), float(g))
        return out

    def arm_error(self, joint_pos) -> float:
        return float(np.abs(np.asarray(self.env.data.qpos[:6]) - np.asarray(joint_pos, float)).max())

    def sync_arm(self, joint_pos, joint_vel) -> None:
        """Put the twin's arm where the real one is (small corrections only; a held part is not moved)."""
        d = self.env.data
        d.qpos[:6] = np.asarray(joint_pos, float)
        d.qvel[:6] = np.asarray(joint_vel, float)
        mujoco.mj_forward(self.env.model, d)
        self.env._refresh_scene_kinematics()
        self.sim.obs = self.env._obs()

    def held_parts(self) -> set[str]:
        """Twin parts touching both finger pads (the expert's own held test)."""
        from scripted.reorient import in_hand
        out = set()
        for n in self.env.part_qpos:
            try:
                if in_hand(self.sim, n):
                    out.add(n)
            except Exception:
                pass
        return out

    def apply_scene(self, scene, skip: set[str] = frozenset(), min_delta: float = 0.0) -> list[str]:
        """Move twin parts to the poses in `scene` (indexed like the twin's scene_names). Parts in `skip`
        keep their twin pose. Returns the names moved."""
        env, d = self.env, self.env.data
        moved = []
        for j, pe in enumerate(scene.parts):
            n = self.scene_names[j] if j < len(self.scene_names) else ""
            if not n or n in skip:
                continue
            adr = env.part_qpos[n]
            if np.linalg.norm(d.qpos[adr:adr + 3] - pe.pos) < min_delta:
                continue
            env._set_part(d, n, np.asarray(pe.pos, float), np.asarray(pe.quat, float))
            if hasattr(env, "_start_xy") and n in env._start_xy:
                env._start_xy[n] = np.asarray(pe.pos[:2], float).copy()   # base_ok: where it now stands
            moved.append(n)
        if scene.fixture_xy is not None:
            fp = env.fixture_pose
            if abs(fp.x - scene.fixture_xy[0]) + abs(fp.y - scene.fixture_xy[1]) + abs(fp.yaw - scene.fixture_yaw) > 1e-6:
                self.set_fixture(scene.fixture_xy[0], scene.fixture_xy[1], scene.fixture_yaw)
                moved.append("fixture")
        mujoco.mj_forward(env.model, d)
        env._refresh_scene_kinematics()
        self.sim.obs = env._obs()
        return moved

    def current_scene(self, template):
        """The twin's belief as a SceneEstimate indexed like `template` (the start estimate)."""
        import copy
        env = self.env
        out = copy.deepcopy(template)
        fp = env.fixture_pose
        out.fixture_xy, out.fixture_yaw = np.array([fp.x, fp.y]), float(fp.yaw)
        for j, pe in enumerate(out.parts):
            n = self.scene_names[j] if j < len(self.scene_names) else ""
            if not n:
                continue
            p, R = env.part_pose(n)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
            pe.pos, pe.quat = np.array(p, float), q
        return out

    def part_poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for tp in self.env.task.parts:
            out[tp.name] = self.env.part_pose(tp.name)
        return out


def _has_body(m, name: str) -> bool:
    try:
        m.body(name)
        return True
    except KeyError:
        return False


# ---------------------------------------------------------------------------------------------- from estimate
# Dummy spawn slots (task-file coordinates, valid for the engine's layout checks). Every pose is overwritten
# right after the reset, so they only have to pass validation.
_SLOTS = ((0.50, -0.32), (0.75, -0.32), (1.00, -0.25), (0.47, -0.08), (0.95, -0.05))
_KINDS = {"bolt": ("lying", "standing", "leaning"), "nut": ("lying", "on_edge"), "washer": ("lying",)}


def _kind(kit_id: str) -> str:
    return kit_id.split("_")[0]


def build_task_json(spec, scene) -> tuple[dict, dict[str, int], dict[str, int]]:
    """Engine task JSON for the twin: the spec's parts (+ other perceived bolts) as task parts, the other
    perceived nuts/washers as clutter. Returns (json, part id -> scene index, clutter name -> scene index)."""
    parts, used = [], set()
    pid_scene: dict[str, int] = {}
    standing_bases = {g.on for g in spec.goals if g.on and not g.seat}
    for k, pr in enumerate(spec.parts):
        i = pr.instance
        if i < 0:   # ground by kit id: the first unused perceived part of that kit id
            i = next((j for j, pe in enumerate(scene.parts) if pe.part == pr.part and j not in used), -1)
        if i >= 0:
            used.add(i)
        pid_scene[pr.id] = i
        pose = "standing" if pr.id in standing_bases else "lying"
        parts.append({"id": pr.id, "part": pr.part,
                      "spawn": {"xy": list(_SLOTS[k]), "jitter": [0.001, 0.001], "yaw_jitter_deg": 0, "pose": pose}})
    clutter, cl_scene = [], {}
    for j, pe in enumerate(scene.parts):
        if j in used:
            continue
        if _kind(pe.part) == "bolt" and len(parts) < 4:
            pid = f"extra_bolt{j}"
            parts.append({"id": pid, "part": pe.part,
                          "spawn": {"xy": list(_SLOTS[len(parts)]), "jitter": [0.001, 0.001], "yaw_jitter_deg": 0}})
            pid_scene[pid] = j
        elif _kind(pe.part) != "bolt" and len(clutter) < 4:
            cl_scene[f"clutter{len(clutter)}"] = j
            clutter.append({"part": pe.part})
    goals = [{k: v for k, v in (("part", g.part), ("seat", g.seat), ("on", g.on), ("pose", g.pose)) if v}
             for g in spec.goals]
    js = {"task_id": "twin", "kind": "tabletop", "visibility": "public", "instruction": "twin",
          "parts": parts, "goals": goals, "ordered": bool(spec.ordered), "clutter": clutter}
    return js, pid_scene, cl_scene


_BUILT: dict[str, object] = {}


class _NoRooms:
    """Build the twin's model without the furnished rooms (visual only; 49 MB of assets, slower compile)."""

    def __enter__(self):
        import rc_engine.tasks.tabletop as T
        self.T, self.orig = T, T._build
        T._build = lambda task, clutter=(), with_rooms=True: self.orig(task, clutter, with_rooms=False)

    def __exit__(self, *exc):
        self.T._build = self.orig


def _twin_sim(js: dict):
    """A headless Sim for this task JSON (cached: the model compile costs ~1 s)."""
    import json as _json
    from rcsim import Sim
    from rc_engine.tasks.tabletop import TableTask
    key = _json.dumps(js, sort_keys=True)
    sim = _BUILT.get(key)
    if sim is None:
        task = TableTask.from_json(js, default_visibility="public")
        with _NoRooms():
            sim = Sim(task, render=False)
        sim.env.render = False
        if len(_BUILT) > 8:
            _BUILT.clear()
        _BUILT[key] = sim
    return sim


def from_estimate(spec, scene, settle: int = 40) -> Twin:
    """The twin for a TaskSpec + SceneEstimate: fixture posed, parts at their estimated poses, arm home."""
    js, pid_scene, cl_scene = build_task_json(spec, scene)
    sim = _twin_sim(js)
    sim.obs = sim.env.reset(0, {"profile": "nominal"})
    env = sim.env
    tw = Twin(sim)
    tw.task_json = js
    tw.set_fixture(float(scene.fixture_xy[0]), float(scene.fixture_xy[1]), float(scene.fixture_yaw))
    d = env.data
    for pid, j in pid_scene.items():
        if j < 0:
            continue
        pe = scene.parts[j]
        env._set_part(d, pid, np.asarray(pe.pos, float), np.asarray(pe.quat, float))
    from rc_engine.tasks.tabletop import Decoy
    for name in env.part_qpos:
        if name.startswith("clutter") and name not in cl_scene:
            pass  # stays where the reset left it (the hidden shelf)
    for name, j in cl_scene.items():
        pe = scene.parts[j]
        env._set_part(d, name, np.asarray(pe.pos, float), np.asarray(pe.quat, float))
    env.active_clutter = tuple(sorted(cl_scene, key=lambda n: int(n[len("clutter"):])))
    seats = sorted({g.seat for g in env.task.goals if g.seat})
    env._clutter_decoys = tuple(Decoy(n, tuple(seats)) for n in env.active_clutter)
    tw.settle(settle)
    # The engine records each part's start at reset (base_ok: a standing bolt a washer goes onto must stay where it
    # started; progress distances): reset saw the dummy spawn slots, so record the estimated start instead.
    env._start_xy = {tp.name: env.part_pose(tp.name)[0][:2].copy() for tp in env.task.parts}
    try:
        slots = env._tray_slots()
        env._start_dist = [env._goal_distance(g, *slots.get(g.part, (0, 1))) for g in env.task.goals]
    except Exception:
        pass
    env.target = np.array(d.qpos[:6], float)
    env.q_cmd = np.array(d.qpos[:6], float)
    env.step_count = 0
    sim.obs = env._obs()
    tw.pid_scene, tw.cl_scene = pid_scene, cl_scene
    names = [""] * len(scene.parts)
    for n, j in list(pid_scene.items()) + list(cl_scene.items()):
        if j >= 0:
            names[j] = n
    tw.scene_names = names
    return tw


Twin.from_estimate = staticmethod(from_estimate)
