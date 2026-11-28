"""Mid-task start states for the fixture skills: a failed drop to recover from.

    from scripted.starts_fixture import start_state
    sim.reset(seed)                                   # or datagen.spread.reset_spread(sim, seed)
    info = start_state(sim, seed, "jammed", np.random.default_rng(seed))
    ex = skill_for(sim)                               # the expert solves from there

kind "jammed", for the task's first fixture goal (hole or hex pocket):
  bolt   part-way into its hole, tilted a few degrees: in the bore (`in_bore`, as tilted as the bore's
         clearance allows) or with its tip on the mouth chamfer (`on_chamfer`); released, or still held
         at the canonical side grip across its head (`gripped`).
  nut    flat on the pocket's rim, its flats turned past the fit (so it cannot drop in); released, or held
         top-down across two flats.
  washer flat over the hole, 4 to 8 mm off its axis (it tips onto the mouth's chamfer); released.
kind "in_hand" (bolt or nut): the part held at the skill's canonical grasp, the hand at the canonical
  pre-place orientation, the part's lowest point 2-6 cm over the seat's top face and up to 3 cm off its
  axis, the grasp perturbed as scripted.starts does (+-2 mm across and along the fingers, +-5 deg tilt in
  the pinch plane and yaw about the approach). Bolt: the head grip, head up, approach horizontal at the
  skill's heading. Nut: top-down across two flats, the fingers along the pocket's flat normal.
kind "near_place": the part held (canonical grasp) partly lowered into its seat's entry, 1-2 mm off the
  axis and up to 3 deg off: a bolt's tip 2 mm to (chamfer + 2 mm) below the mouth, tilted; a nut flat, its
  bottom 0-3 mm below the top face, its flats turned up to 3 deg.
The state is set by qpos (part free joint; arm joints with the engine's command state `env.target` and
`env.q_cmd` synced, so the servo holds it; a held part is pinned while the fingers close on it), then
physics settles 0.4 s (the episode's step count stays 0). `settled_in` says the part fell into its seat
by itself during the settle (a trivial start).
Deterministic in `rng`. Returns a dict with a `label` (for gate tables) and the drawn parameters.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .core import down_R
from .skills_fixture import HOVER, PAD_HALF_LEN, InsertBolt, _part, pad_depth

KINDS = ("jammed", "in_hand", "near_place")
PERTURB = dict(across_mm=2.0, along_mm=2.0, tilt_deg=5.0, yaw_deg=5.0)  # in_hand grasp perturbation
SETTLE_STEPS = 80  # 0.4 s of 5 ms physics


def _fixture_goal(sim):
    for g in sim.goals:
        seat = sim.env.seats.get(g.seat) if g.seat else None
        if seat is not None and seat.kind in ("hole_vertical", "hex_pocket"):
            return g, seat
    raise ValueError("no fixture goal (hole or hex pocket) in this task")


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def _frame_from_x(x: np.ndarray, roll: float) -> np.ndarray:
    """Rotation whose body x is the unit vector x, rolled by `roll` about it."""
    x = x / np.linalg.norm(x)
    ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    y = np.cross(ref, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    c, s = math.cos(roll), math.sin(roll)
    return np.column_stack([x, c * y + s * z, -s * y + c * z])


def _set_arm(env, q, grip_ctrl: float, open_fingers: bool = True) -> None:
    d = env.data
    d.qpos[:6] = q
    d.qvel[:6] = 0.0
    d.ctrl[:6] = q
    env.target = np.array(q, float)
    env.q_cmd = np.array(q, float)
    if open_fingers:
        d.qpos[env.grip_qadr] = env.grip_open_q
    d.ctrl[env.grip_act] = grip_ctrl


def _settle(env, steps: int, pin: str | None = None) -> None:
    """Physics for `steps`; with `pin`, that part is held where it is (the fingers close on it unmoved)."""
    d = env.data
    if pin is not None:
        adr, dof = env.part_qpos[pin], env.part_dof[pin]
        q0 = d.qpos[adr:adr + 7].copy()
    for _ in range(steps):
        mujoco.mj_step(env.model, d)
        if pin is not None:
            d.qpos[adr:adr + 7] = q0
            d.qvel[dof:dof + 6] = 0.0
    env._refresh_scene_kinematics()


def _settle_rest(env, name: str, max_steps: int = 600) -> None:
    """More physics until the part is at rest (or max_steps): a part that tips off the mouth has landed
    before the expert plans from it."""
    b = env.part_body[name]
    for _ in range(0, max_steps, 10):
        if np.linalg.norm(env.data.cvel[b]) < 0.01:
            break
        _settle(env, 10)


def _goal_ok(sim, goal) -> bool:
    return bool(sim.env._goal_ok(goal))


def _bolt(sim, goal, seat, rng) -> dict:
    env, p = sim.env, _part(sim, goal.part)
    R_bore, r, c = 0.5 * seat.diameter, 0.5 * p.diameter, seat.chamfer
    variant = "in_bore" if rng.random() < 0.6 else "on_chamfer"
    phi, roll = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0, 2 * math.pi))
    if variant == "in_bore":
        H = c + float(rng.uniform(0.004, 0.02))  # tip depth below the top face
        tmax = math.atan(0.9 * (R_bore - r) / H)
        tilt = min(math.radians(float(rng.uniform(3.0, 8.0))), tmax)
        a = np.array([math.sin(tilt) * math.cos(phi), math.sin(tilt) * math.sin(phi), math.cos(tilt)])
        cross = np.array([seat.xy[0], seat.xy[1], seat.top_z])  # the axis through the mouth's centre
        tip = cross - a * (H / a[2])
    else:
        rho = R_bore + float(rng.uniform(0.3, 0.7)) * c  # tip centre over the chamfer, off the axis
        tilt = math.radians(float(rng.uniform(4.0, 10.0)))
        u = np.array([math.cos(phi), math.sin(phi), 0.0])
        a = np.array([-math.sin(tilt) * u[0], -math.sin(tilt) * u[1], math.cos(tilt)])  # head leans inward
        tip = np.array([seat.xy[0], seat.xy[1], seat.top_z]) + rho * u
        tip[2] = seat.top_z - (R_bore + c - rho) + r * math.sin(tilt) + 0.0015
    pos = tip - a * p.tip_x
    env._set_part(env.data, goal.part, pos, _quat(_frame_from_x(a, roll)))
    mujoco.mj_forward(env.model, env.data)
    env._refresh_scene_kinematics()
    gripped = bool(rng.random() < 0.5)
    if gripped:
        ex = InsertBolt(sim, goal, park=False)
        site_pos, site_R = ex._side_pose(sim, 0.0)
        q, ok = ex.kin.solve_ik(np.array(env.data.qpos[:6]), site_pos, site_R, iters=400)
        if ok:
            _set_arm(env, q, env.grip_closed_ctrl)  # the fingers close on the head, the bolt pinned meanwhile
            mujoco.mj_forward(env.model, env.data)
            _settle(env, 50, pin=goal.part)
        else:
            gripped = False
    _settle(env, SETTLE_STEPS)
    _settle_rest(env, goal.part)
    return {"kind": "jammed", "part": goal.part, "variant": variant, "gripped": gripped,
            "tilt_deg": round(math.degrees(tilt), 2), "settled_in": _goal_ok(sim, goal),
            "label": f"jammed_bolt_{variant}_{'held' if gripped else 'free'}"}


def _nut(sim, goal, seat, rng) -> dict:
    from rc_engine.tasks.fixture import hex_fit_yaw
    env, p = sim.env, _part(sim, goal.part)
    fit = hex_fit_yaw(p.across_flats, seat.across_flats)
    dyaw = float(rng.uniform(fit + math.radians(4.0), math.radians(30.0))) * (1 if rng.random() < 0.5 else -1)
    yaw = seat.flat_normal_yaw + dyaw
    off = float(rng.uniform(0.0, 0.002))
    ang = float(rng.uniform(0, 2 * math.pi))
    pos = np.array([seat.xy[0] + off * math.cos(ang), seat.xy[1] + off * math.sin(ang),
                    seat.top_z + 0.5 * p.thickness + 0.0005])
    c, s = math.cos(yaw), math.sin(yaw)
    env._set_part(env.data, goal.part, pos, _quat(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])))
    mujoco.mj_forward(env.model, env.data)
    gripped = bool(rng.random() < 0.5)
    if gripped:
        from .core import Kin
        kin = Kin(env.model)
        tip_z = pos[2] - 0.5 * p.thickness + 0.4 * p.thickness
        site = np.array([pos[0], pos[1], tip_z + pad_depth(p.across_flats) + PAD_HALF_LEN])
        q, ok = kin.solve_ik(np.array(env.data.qpos[:6]), site, down_R(yaw), iters=400)
        if ok:
            _set_arm(env, q, env.grip_closed_ctrl)
            mujoco.mj_forward(env.model, env.data)
            _settle(env, 50, pin=goal.part)
        else:
            gripped = False
    _settle(env, SETTLE_STEPS)
    _settle_rest(env, goal.part)
    return {"kind": "jammed", "part": goal.part, "variant": "on_rim", "gripped": gripped,
            "yaw_off_deg": round(math.degrees(dyaw), 2), "settled_in": _goal_ok(sim, goal),
            "label": f"jammed_nut_on_rim_{'held' if gripped else 'free'}"}


def _washer(sim, goal, seat, rng) -> dict:
    env, p = sim.env, _part(sim, goal.part)
    off = float(rng.uniform(0.004, 0.008))
    ang = float(rng.uniform(0, 2 * math.pi))
    pos = np.array([seat.xy[0] + off * math.cos(ang), seat.xy[1] + off * math.sin(ang),
                    seat.top_z + 0.5 * p.thickness + 0.0005])
    env._set_part(env.data, goal.part, pos, np.array([1.0, 0.0, 0.0, 0.0]))
    mujoco.mj_forward(env.model, env.data)
    _settle(env, SETTLE_STEPS)
    _settle_rest(env, goal.part)
    return {"kind": "jammed", "part": goal.part, "variant": "off_centre", "gripped": False,
            "off_mm": round(1000 * off, 1), "settled_in": _goal_ok(sim, goal),
            "label": "jammed_washer_off_centre_free"}


def _rot(axis, deg: float) -> np.ndarray:
    a = math.radians(deg)
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _held_check(sim, name: str) -> tuple[bool, bool, float]:
    """(between both pads, no other contact deeper than 1 mm, deepest other penetration)."""
    m, d = sim.model, sim.data
    b = sim.env.part_body[name]
    pads = {m.geom("gripper/right_pad1").id, m.geom("gripper/left_pad1").id}
    hit, worst = set(), 0.0
    for c in d.contact[:d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if m.geom_bodyid[g1] != b and m.geom_bodyid[g2] != b:
            continue
        other = g2 if m.geom_bodyid[g1] == b else g1
        if other in pads:
            hit.add(other)
        else:
            worst = min(worst, float(c.dist))
    return len(hit) == 2, worst > -0.001, worst


def _place_held(sim, goal, site_pos, site_R, part_pos, part_R) -> tuple[bool, str]:
    """Arm at the site pose (IK), the part at its pose, the fingers closed on it (pinned meanwhile), then
    0.4 s of free physics. (ok, reason)."""
    from .core import Kin
    env = sim.env
    kin = Kin(env.model)
    q, ok = kin.solve_ik(np.array(env.data.qpos[:6]), np.asarray(site_pos, float), np.asarray(site_R, float),
                         iters=400)
    if not ok:
        return False, "ik"
    env._set_part(env.data, goal.part, np.asarray(part_pos, float), _quat(part_R))
    _set_arm(env, q, env.grip_closed_ctrl)
    mujoco.mj_forward(env.model, env.data)
    _settle(env, 60, pin=goal.part)
    p0 = env.data.xpos[env.part_body[goal.part]].copy()
    _settle(env, SETTLE_STEPS)
    held, clean, worst = _held_check(sim, goal.part)
    moved = float(np.linalg.norm(env.data.xpos[env.part_body[goal.part]] - p0))
    if held and clean and moved < 0.01:
        qn = np.array(env.data.qpos[:6])
        env.target, env.q_cmd = qn.copy(), qn.copy()
        env.data.ctrl[:6] = qn
        return True, ""
    return False, f"check (held={held}, clean={clean}, worst={worst:.4f}, moved={moved:.4f})"


def _perturb(rng, near: bool) -> dict:
    if near:
        return dict(across_mm=0.0, along_mm=0.0, tilt_deg=0.0, yaw_deg=0.0)
    return {k: float(rng.uniform(-v, v)) for k, v in PERTURB.items()}


def _grasp_rel(R0, c0, pinch, pert):
    """Perturbed in-hand pose (body rotation, body origin) in the site frame: rotated about the pinch point
    (tilt about the finger axis G y, yaw about the approach G z), then offset across (G x) and along (G y)."""
    Rp = _rot([0, 1, 0], pert["tilt_deg"]) @ _rot([0, 0, 1], pert["yaw_deg"])
    off = np.array([pert["across_mm"], pert["along_mm"], 0.0]) * 1e-3
    return Rp @ R0, pinch + Rp @ (c0 - pinch) + off


def _bolt_held(sim, goal, seat, rng, near: bool) -> dict:
    p = _part(sim, goal.part)
    ex = InsertBolt(sim, goal, park=False)
    a_h0, tip_h0 = ex._canonical_in_hand()
    ex._choose_tilt(sim, a_h0, tip_h0)
    R_site0 = ex._upright_R(a_h0, ex._approach_dir(ex._mem["tilt"]))
    Rb0 = np.column_stack([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])  # body x (to the head) = -G x
    pinch = np.array([0.0, 0.0, pad_depth(p.across_flats)])  # the grip point, the head's centre
    c0 = pinch + np.array([ex._grasp_x(), 0.0, 0.0])
    pert = _perturb(rng, near)
    R_rel, c = _grasp_rel(Rb0, c0, pinch, pert)
    info = {"perturbation": pert, "tilt_heading_deg": round(math.degrees(ex._mem["tilt"]), 1)}
    if not near:
        r, phi = float(rng.uniform(0.0, 0.03)), float(rng.uniform(0, 2 * math.pi))
        lift = HOVER + float(rng.uniform(0.0, 0.04))
        tip = np.array([seat.xy[0] + r * math.cos(phi), seat.xy[1] + r * math.sin(phi), seat.top_z + lift])
        site = tip - R_site0 @ tip_h0
        R_site = R_site0
        info.update(off_axis_mm=round(1000 * r, 1), tip_over_top_mm=round(1000 * lift, 1))
    else:
        off, phi = float(rng.uniform(0.001, 0.002)), float(rng.uniform(0, 2 * math.pi))
        depth = float(rng.uniform(0.002, seat.chamfer + 0.002))
        tilt, psi = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(0, 2 * math.pi))
        R_b = _rot([math.cos(psi), math.sin(psi), 0.0], tilt) @ R_site0 @ R_rel
        tip = np.array([seat.xy[0] + off * math.cos(phi), seat.xy[1] + off * math.sin(phi), seat.top_z - depth])
        origin = tip - R_b[:, 0] * p.tip_x
        R_site = R_b @ R_rel.T
        site = origin - R_site @ c
        info.update(off_axis_mm=round(1000 * off, 2), tip_depth_mm=round(1000 * depth, 1), tilt_deg=round(tilt, 2))
    R_body = R_site @ R_rel
    pos = np.asarray(site, float) + R_site @ c
    return dict(info, _pose=(site, R_site, pos, R_body))


def _nut_held(sim, goal, seat, rng, near: bool) -> dict:
    p = _part(sim, goal.part)
    t = p.thickness
    R0 = np.column_stack([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # flat normal along G y, face up
    pinch = np.array([0.0, 0.0, pad_depth(p.across_flats)])
    c0 = np.array([0.0, 0.0, pad_depth(p.across_flats) + PAD_HALF_LEN + max(0.004, 0.4 * t) - 0.5 * t])
    pert = _perturb(rng, near)
    R_rel, c = _grasp_rel(R0, c0, pinch, pert)
    info = {"perturbation": pert}
    if not near:
        r, phi = float(rng.uniform(0.0, 0.03)), float(rng.uniform(0, 2 * math.pi))
        lift = HOVER + float(rng.uniform(0.0, 0.04))
        centre0 = np.array([seat.xy[0] + r * math.cos(phi), seat.xy[1] + r * math.sin(phi),
                            seat.top_z + lift + 0.5 * t])
        R_site = down_R(seat.flat_normal_yaw)
        site = centre0 - R_site @ c0
        info.update(off_axis_mm=round(1000 * r, 1), bottom_over_top_mm=round(1000 * lift, 1))
    else:
        off, phi = float(rng.uniform(0.001, 0.002)), float(rng.uniform(0, 2 * math.pi))
        sink = float(rng.uniform(0.0, 0.003))
        dyaw = float(rng.uniform(-3.0, 3.0))
        R_site = down_R(seat.flat_normal_yaw + math.radians(dyaw))
        centre = np.array([seat.xy[0] + off * math.cos(phi), seat.xy[1] + off * math.sin(phi),
                           seat.top_z - sink + 0.5 * t])
        site = centre - R_site @ c
        info.update(off_axis_mm=round(1000 * off, 2), sink_mm=round(1000 * sink, 1), yaw_off_deg=round(dyaw, 2))
    pos = np.asarray(site, float) + R_site @ c
    return dict(info, _pose=(site, R_site, pos, R_site @ R_rel))


def _held_start(sim, goal, seat, rng, kind: str) -> dict:
    """in_hand / near_place: up to 5 draws (a draw whose part penetrates the fixture or slips out of the
    pads is drawn again); if all fail, the state is restored and kind "none" returned."""
    env, m, d = sim.env, sim.model, sim.data
    shape = _part(sim, goal.part).shape
    saved = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
    mujoco.mj_getState(m, d, saved, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    saved_cmd = (env.target.copy(), env.q_cmd.copy(), d.ctrl.copy())
    reason = ""
    for attempt in range(5):
        mujoco.mj_setState(m, d, saved, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        env.target, env.q_cmd = saved_cmd[0].copy(), saved_cmd[1].copy()
        d.ctrl[:] = saved_cmd[2]
        mujoco.mj_forward(m, d)
        draw = (_bolt_held if shape == "bolt" else _nut_held)(sim, goal, seat, rng, kind == "near_place")
        site, R_site, pos, R_body = draw.pop("_pose")
        ok, reason = _place_held(sim, goal, site, R_site, pos, R_body)
        if ok:
            return dict(draw, kind=kind, part=goal.part, attempt=attempt, gripped=True,
                        settled_in=_goal_ok(sim, goal), label=f"{kind}_{shape}")
    mujoco.mj_setState(m, d, saved, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    env.target, env.q_cmd = saved_cmd[0], saved_cmd[1]
    d.ctrl[:] = saved_cmd[2]
    mujoco.mj_forward(m, d)
    env._refresh_scene_kinematics()
    return {"kind": "none", "requested": kind, "part": goal.part, "reason": reason, "label": "none"}


def start_state(sim, seed: int, kind: str, rng: np.random.Generator) -> dict:
    """Put the live episode (already reset) into a `kind` start state; see the module doc."""
    if kind not in KINDS:
        raise ValueError(f"unknown start kind {kind!r}; have {KINDS}")
    goal, seat = _fixture_goal(sim)
    shape = _part(sim, goal.part).shape
    if kind in ("in_hand", "near_place"):
        if not ((shape == "bolt" and seat.kind == "hole_vertical") or (shape == "nut" and seat.kind == "hex_pocket")):
            raise ValueError(f"no {kind} start for a {shape} into a {seat.kind}")
        info = _held_start(sim, goal, seat, rng, kind)
    elif shape == "bolt" and seat.kind == "hole_vertical":
        info = _bolt(sim, goal, seat, rng)
    elif shape == "nut" and seat.kind == "hex_pocket":
        info = _nut(sim, goal, seat, rng)
    elif shape == "washer" and seat.kind == "hole_vertical":
        info = _washer(sim, goal, seat, rng)
    else:
        raise ValueError(f"no jammed start for a {shape} into a {seat.kind}")
    sim.obs = sim.env._obs()
    info["seed"] = seed
    return info
