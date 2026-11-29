"""Data contracts between the parts of the classical (no-VLA) policy.

    instruction (+ perceived parts, goal views) --taskspec.parse--> TaskSpec
    camera views + proprio (+ TaskSpec)       --perception--------> SceneEstimate
    TaskSpec + SceneEstimate                  --twin.build--------> twin TabletopEnv, driven by the BT expert

Frames: every pose here is in the engine's WORLD frame (rc_engine.tasks.tabletop), the frame of
`env.part_pose(name)` and of `FixturePose`. world = base_link + (0, 0, 0.187). A part's pose is its body
pose as the engine defines it (`_add_part`): the same origin and axes that `env.part_pose` returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------------------- task spec
@dataclass
class PartRef:
    """A part the instruction is about, grounded to one kit part."""
    id: str            # task-local id used by goals, e.g. "bolt", "small_bolt", "nut"
    part: str          # kit part id (fasteners/manifest.json), e.g. "bolt_m16x50", "nut_m30", "washer_m33"
    instance: int = -1  # index into SceneEstimate.parts when grounded to a perceived part, else -1


@dataclass
class GoalSpec:
    """Same fields as the engine's Goal (tabletop.Goal); seat ids are fixture_v3 ids or "tray"."""
    part: str          # PartRef.id
    seat: str = ""     # "tray", "bore_m16|m24|m30", "hex_m24|m30|m36", or "" when `on` is a standing bolt
    on: str = ""       # PartRef.id: the washer a bolt goes through, or the standing bolt a washer goes over
    pose: str = ""     # "" or "standing" (bolt standing on its head in the tray)


@dataclass
class TaskSpec:
    parts: list[PartRef]
    goals: list[GoalSpec]           # in the order to execute them (dependencies respected)
    ordered: bool = False
    decoys: list[str] = field(default_factory=list)   # PartRef ids that must stay out of every seat
    confidence: float = 1.0
    notes: str = ""

    def to_engine_json(self, task_id: str = "twin") -> dict:
        """The engine task-JSON fields the twin needs (spawns are filled in by twin.build)."""
        return {
            "task_id": task_id,
            "parts": [{"id": p.id, "part": p.part} for p in self.parts],
            "goals": [{k: v for k, v in (("part", g.part), ("seat", g.seat), ("on", g.on), ("pose", g.pose)) if v}
                      for g in self.goals],
            "decoys": [{"part": d, "not_in": []} for d in self.decoys],
            "ordered": self.ordered,
        }


# ----------------------------------------------------------------------------- scene estimate
@dataclass
class PartEstimate:
    part: str                 # kit part id, e.g. "bolt_m24x70"
    pos: np.ndarray           # (3,) world, body origin as env.part_pose
    quat: np.ndarray          # (4,) wxyz, body orientation as env.part_pose
    start: str = "lying"      # lying | standing | leaning | on_edge  (the engine's START_POSES names)
    conf: float = 1.0
    in_seat: str = ""         # a fixture seat it already sits in, if seen there
    views: list = field(default_factory=list)  # cameras whose detections support it, e.g. ["wrist", "left"]


@dataclass
class SceneEstimate:
    fixture_xy: np.ndarray    # (2,) world, FixturePose.x / .y
    fixture_yaw: float        # rad, FixturePose.yaw
    parts: list[PartEstimate]  # every part seen on the table or fixture, clutter included
    cameras: dict = field(default_factory=dict)  # optional: refined side-camera extrinsics {name: (pos, quat)}
    seconds: float = 0.0
    real: bool = False        # frames from the real cell (perception's sim-vs-real detector at step 0)
    maybe_real: bool = False  # either real cue fired (or the detector failed): sim-only speed-ups stay off
