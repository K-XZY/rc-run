from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from rc_engine import cell
from rc_engine.schema import JointDelta, RawObs
from rc_engine.tasks.tabletop import TASKS, TableTask, TabletopEnv
CAMERAS = ('wrist', 'left', 'right')
MAX_JOINT_STEP = 0.05
BASE_Z = float(cell.BASE_Z)

def world_to_base(p) -> np.ndarray:
    return np.asarray(p, dtype=float) - np.array([0.0, 0.0, BASE_Z])

def base_to_world(p) -> np.ndarray:
    return np.asarray(p, dtype=float) + np.array([0.0, 0.0, BASE_Z])

def public_task_ids() -> list[str]:
    return sorted((t for t, task in TASKS.items() if getattr(task, 'visibility', '') == 'public'))

def load_task_json(path: str | Path) -> TableTask:
    return TableTask.from_json(json.loads(Path(path).read_text()), default_visibility='public')

def make_env(task: str | TableTask, *, render: bool=True, max_steps: int | None=None) -> TabletopEnv:
    if isinstance(task, str) and task.endswith('.json'):
        task = load_task_json(task)
    env = TabletopEnv(task)
    if render:
        env.configure_episode('three_view', max_steps)
    return env

@dataclass
class StepOut:
    obs: RawObs
    done: bool
    success: bool
    score: float
    clamped: bool

class Sim:

    def __init__(self, task: str | TableTask, *, render: bool=True, max_steps: int | None=None):
        self.env = make_env(task, render=render, max_steps=max_steps)
        self.obs: RawObs | None = None

    def reset(self, seed: int) -> RawObs:
        self.obs = self.env.reset(seed)
        return self.obs

    def step(self, dq, gripper: float) -> StepOut:
        dq = np.asarray(dq, dtype=float)
        if dq.shape != (6,) or not np.isfinite(dq).all():
            raise ValueError(f'dq must be 6 finite floats, got {dq!r}')
        r = self.env.step(JointDelta(values=tuple((float(v) for v in dq)), gripper=float(gripper)))
        self.obs = r.obs
        clamped = bool((r.limits or {}).get('speed_scaled', {}).get('joint_clamp', 0))
        return StepOut(r.obs, r.done, r.success, r.score, clamped)

    @property
    def instruction(self) -> str:
        ep = self.env.episode
        return ep.instruction if ep is not None and ep.instruction else self.env.task.instruction

    def goal_frames(self) -> dict[str, np.ndarray]:
        return self.env.episode_goal.frames()

    @property
    def goals(self):
        return self.env.task.goals

    @property
    def parts(self):
        return self.env.task.parts

    def part_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        return self.env.part_pose(name)

    def seated_pose(self, goal) -> tuple[np.ndarray, np.ndarray]:
        return self.env.seated_pose(goal)

    def evaluate(self):
        return self.env.evaluate()

    @property
    def model(self):
        return self.env.model

    @property
    def data(self):
        return self.env.data

    def close(self) -> None:
        self.env.close()
