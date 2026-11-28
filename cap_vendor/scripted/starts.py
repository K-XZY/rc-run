"""Mid-task start states: put the scene into a state from the middle of the first goal's skill.

    from scripted.starts import start_state
    sim.reset(seed)  (or datagen.spread.reset_spread(sim, seed))
    info = start_state(sim, seed, "in_hand", np.random.default_rng(seed))   # dict for episode.json
    ex = make_expert(sim)          # sees the part in the hand and resumes from there

kind
    "in_hand"     the arm at the canonical pre-place hover of the first goal (scripted.reorient), the part
                  gripped with a perturbed grasp: offset across (G x) and along (G y) the fingers, tilt in
                  the pinch plane (about G y) and yaw about the approach (G z). The expert re-centres the
                  part at the hover, then does the straight drop.
    "near_place"  the same, with the part's reference point partway (25-75 %) down the drop; the expert
                  resumes the drop.
    "none"        nothing changed.
How: IK for the gripper pose, arm and part qpos set, the gripper closed to the grasp's hold command with
the part pinned for 0.6 s, then 0.3 s of free physics; the engine's command state (env.target, env.q_cmd,
ctrl) is synced to the settled arm. The result is checked (part between both pads, no contact with
anything else deeper than 1 mm, part within 1 cm of the pinned pose); a failed draw is retried with a
new perturbation (5 tries), and if all fail the state is restored and kind "none" is returned.
Supported first goals: sort, stand (tray) and washer-on-bolt; a bolt into its bore or a nut into its hex pocket
is handed to scripted.starts_fixture.start_state (in_hand, near_place); others return kind "none".
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .core import Kin, down_R, finger_depths, grip_cmd_for_gap
from .pick import SQUEEZE, SQUEEZE_THIN, part_of

PERTURB = dict(across_mm=3.0, along_mm=2.0, tilt_deg=6.0, yaw_deg=8.0)
PIN_STEPS, FREE_STEPS = 120, 60  # physics substeps (5 ms)


def _canonical(sim, goal):
    from . import goal_form
    form = goal_form(sim, goal)
    if form in ("sort", "stand"):
        from .skills_tray import tray_canonical
        return tray_canonical(sim, goal, form)
    if form == "washer_on_bolt":
        from .skills_stack import washer_on_bolt_canonical
        return washer_on_bolt_canonical(sim, goal)
    return None


def _in_hand_pose(part, kind):
    """(width, hold cmd, body rotation in G, body centre in G, reference point in G) of the canonical grasp."""
    if kind == "bolt_head_down":
        width = part.diameter
        pad, _tip = finger_depths(width)
        d = min(0.035, 0.4 * part.length)
        x = np.array([0.0, 0.0, 1.0])  # body +x (head) along the approach: head down
        R = np.column_stack([x, [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        tip_x = -0.5 * (part.length + part.head_height)
        c = np.array([0.0, 0.0, pad]) - x * (tip_x + d)
        ref = c + x * 0.5 * (part.length + part.head_height)
        squeeze = SQUEEZE
        return width, max(0.0, grip_cmd_for_gap(width) - squeeze), R, c, ref
    t = part.thickness
    if part.shape == "washer":
        width = part.outer_diameter
        clear = -0.0005 if t < 0.004 else float(np.clip(0.35 * t, 0.0008, 0.003))
        squeeze = SQUEEZE_THIN if t < 0.004 else SQUEEZE
        R = np.diag([1.0, -1.0, -1.0])  # body z up (G z is down)
    else:
        width = part.across_flats
        clear = min(0.0015, 0.3 * t)
        squeeze = 0.06 if width < 0.02 else SQUEEZE
        R = np.column_stack([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # body x (flat normal) = G y
    pad, tip = finger_depths(width)
    depth_c = min(pad, tip + clear - 0.5 * t)
    c = np.array([0.0, 0.0, depth_c])
    ref = c + np.array([0.0, 0.0, 0.5 * t])
    return width, max(0.0, grip_cmd_for_gap(width) - squeeze), R, c, ref


def _rot(axis, deg):
    a = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], float)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _contacts_ok(sim, name) -> tuple[bool, bool, float]:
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


def start_state(sim, seed: int, kind: str, rng: np.random.Generator) -> dict:
    info = {"kind": "none", "requested": kind, "seed": int(seed)}
    if kind == "none":
        return info
    goal = sim.goals[0]
    seat = sim.env.seats.get(goal.seat) if goal.seat else None
    if seat is not None and seat.kind in ("hole_vertical", "hex_pocket") and kind in ("in_hand", "near_place"):
        # a fixture goal (bolt into its bore, nut into its hex pocket): the fixture builder's held starts
        from .starts_fixture import start_state as fixture_start
        try:
            out = fixture_start(sim, seed, kind, rng)
        except ValueError as exc:  # e.g. a washer into a hole: no held start for it
            info["reason"] = f"fixture start: {exc}"
            return info
        out.setdefault("requested", kind)
        out["seed"] = int(seed)
        return out
    can = _canonical(sim, goal)
    if can is None:
        info["reason"] = "first goal form not supported"
        return info
    env, m, d = sim.env, sim.model, sim.data
    part = part_of(sim, goal.part)
    width, hold, R_rel0, c0, ref0 = _in_hand_pose(part, can["kind"])
    kin = Kin(m)
    saved = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS))
    mujoco.mj_getState(m, d, saved, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    saved_cmd = (env.target.copy(), env.q_cmd.copy(), d.ctrl.copy())
    qadr, dof = env.part_qpos[goal.part], env.part_dof[goal.part]
    grip_ctrl = env.grip_closed_ctrl + hold * (env.grip_open_ctrl - env.grip_closed_ctrl)
    for attempt in range(5):
        pert = {k: float(rng.uniform(-v, v)) for k, v in PERTURB.items()}
        frac = 0.0
        if kind == "near_place":
            frac = float(rng.uniform(0.25, min(0.75, can.get("max_frac", 0.75))))
        point, heading = can["hover"](sim)
        a_pt, a_dir = can["axis"](sim)
        target_ref = np.asarray(point, float) + frac * can["depth"] * np.asarray(a_dir, float)
        RG = down_R(heading)
        # perturbed in-hand pose: rotate about the pinch point, then offset
        pinch = np.array([0.0, 0.0, finger_depths(width)[0]])
        Rp = _rot([0, 1, 0], pert["tilt_deg"]) @ _rot([0, 0, 1], pert["yaw_deg"])
        off = np.array([pert["across_mm"], pert["along_mm"], 0.0]) * 1e-3
        R_rel = Rp @ R_rel0
        c = pinch + Rp @ (c0 - pinch) + off
        ref = pinch + Rp @ (ref0 - pinch) + off
        pG = target_ref - RG @ ref
        q, ok = kin.solve_ik(np.array(d.qpos[:6]), pG, RG, iters=400)
        if not ok:
            info["reason"] = "ik"
            continue
        pw = pG + RG @ c
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, (RG @ R_rel).ravel())
        mujoco.mj_setState(m, d, saved, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        d.qpos[:6] = q
        d.qvel[:] = 0.0
        d.ctrl[:6] = q
        d.ctrl[env.grip_act] = grip_ctrl
        for _ in range(PIN_STEPS):
            d.qpos[qadr:qadr + 3] = pw
            d.qpos[qadr + 3:qadr + 7] = quat
            d.qvel[dof:dof + 6] = 0.0
            d.qpos[:6] = q
            d.qvel[:6] = 0.0
            mujoco.mj_step(m, d)
        for _ in range(FREE_STEPS):
            mujoco.mj_step(m, d)
        env._refresh_scene_kinematics()
        held, clean, worst = _contacts_ok(sim, goal.part)
        moved = float(np.linalg.norm(d.xpos[env.part_body[goal.part]] - pw))
        if held and clean and moved < 0.01:
            q_now = np.array(d.qpos[:6])
            env.target = q_now.copy()
            env.q_cmd = q_now.copy()
            d.ctrl[:6] = q_now
            sim.obs = env._obs()
            info.update(kind=kind, goal=0, part=goal.part, canon=can["kind"], attempt=attempt,
                        perturbation=pert, drop_fraction=frac, settled_shift_mm=round(moved * 1000, 2),
                        hold_cmd=round(hold, 4), tcp=[round(float(v), 4) for v in kin.fk(q_now)[0]])
            info.pop("reason", None)
            return info
        info["reason"] = f"check (held={held}, clean={clean}, worst={worst:.4f}, moved={moved:.4f})"
    mujoco.mj_setState(m, d, saved, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    env.target, env.q_cmd = saved_cmd[0], saved_cmd[1]
    d.ctrl[:] = saved_cmd[2]
    env._refresh_scene_kinematics()
    sim.obs = env._obs()
    return info
