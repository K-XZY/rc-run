"""In-process access to the official engine, with the privileged state an oracle needs.

The engine is the pinned contestant pack in third_party/; run scripts through sim/run.sh so the
engine is importable and EGL rendering is on. Nothing here changes engine behaviour: `Sim` only
wraps `TabletopEnv` (reset/step/evaluate) and names the privileged accessors in one place.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rc_engine import cell
from rc_engine.schema import JointDelta, RawObs
from rc_engine.tasks.tabletop import TASKS, TableTask, TabletopEnv

CAMERAS = ("wrist", "left", "right")
MAX_JOINT_STEP = 0.05  # rad per 50 ms step; the engine clamps above this
# Frames: part/seat poses are WORLD frame; proprio ee_pos/ee_quat are ROBOT BASE frame (UR base_link).
# The base sits on its pedestal, unrotated: world = base + (0, 0, BASE_Z).
BASE_Z = float(cell.BASE_Z)


def world_to_base(p) -> np.ndarray:
    return np.asarray(p, dtype=float) - np.array([0.0, 0.0, BASE_Z])


def base_to_world(p) -> np.ndarray:
    return np.asarray(p, dtype=float) + np.array([0.0, 0.0, BASE_Z])


def public_task_ids() -> list[str]:
    return sorted(t for t, task in TASKS.items() if getattr(task, "visibility", "") == "public")


def load_task_json(path: str | Path) -> TableTask:
    """A task in the engine's own JSON schema (engine/rc_engine/assets/tasks/*.json)."""
    return TableTask.from_json(json.loads(Path(path).read_text()), default_visibility="public")


def make_env(task: str | TableTask, *, render: bool = True, max_steps: int | None = None) -> TabletopEnv:
    """`task`: a public task id, a TableTask, or a path to a task JSON file."""
    if isinstance(task, str) and task.endswith(".json"):
        task = load_task_json(task)
    env = TabletopEnv(task)
    if render:
        env.configure_episode("three_view", max_steps)
    return env


@dataclass
class StepOut:
    obs: RawObs
    done: bool
    success: bool
    score: float
    clamped: bool


class Sim:
    """One episode at a time over a TabletopEnv, with privileged accessors for oracles."""

    def __init__(self, task: str | TableTask, *, render: bool = True, max_steps: int | None = None):
        self.env = make_env(task, render=render, max_steps=max_steps)
        self.obs: RawObs | None = None

    # -- episode -----------------------------------------------------------
    def reset(self, seed: int) -> RawObs:
        self.obs = self.env.reset(seed)
        return self.obs

    def step(self, dq, gripper: float) -> StepOut:
        dq = np.asarray(dq, dtype=float)
        if dq.shape != (6,) or not np.isfinite(dq).all():
            raise ValueError(f"dq must be 6 finite floats, got {dq!r}")
        r = self.env.step(JointDelta(values=tuple(float(v) for v in dq), gripper=float(gripper)))
        self.obs = r.obs
        clamped = bool((r.limits or {}).get("speed_scaled", {}).get("joint_clamp", 0))
        return StepOut(r.obs, r.done, r.success, r.score, clamped)

    # -- what the policy sees ------------------------------------------------
    @property
    def instruction(self) -> str:
        ep = self.env.episode
        return ep.instruction if ep is not None and ep.instruction else self.env.task.instruction

    def goal_frames(self) -> dict[str, np.ndarray]:
        """The finished-scene views the policy receives as `goal` (uint8 HxWx3 per camera)."""
        return self.env.episode_goal.frames()

    # -- privileged state (oracle / labelling only; never at inference) --------
    @property
    def goals(self):
        return self.env.task.goals

    @property
    def parts(self):
        return self.env.task.parts

    def part_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(position xyz, 3x3 rotation matrix) of the part body, WORLD frame."""
        return self.env.part_pose(name)

    def seated_pose(self, goal) -> tuple[np.ndarray, np.ndarray]:
        """Where `goal.part` must end up: (position, quaternion wxyz), WORLD frame."""
        return self.env.seated_pose(goal)

    def evaluate(self):
        """Per-goal GoalState (met, distance, quality, wrong_seat...), decoys, order."""
        return self.env.evaluate()

    @property
    def model(self):
        return self.env.model

    @property
    def data(self):
        return self.env.data

    def close(self) -> None:
        self.env.close()
