from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

@dataclass
class PartRef:
    id: str
    part: str
    instance: int = -1

@dataclass
class GoalSpec:
    part: str
    seat: str = ''
    on: str = ''
    pose: str = ''

@dataclass
class TaskSpec:
    parts: list[PartRef]
    goals: list[GoalSpec]
    ordered: bool = False
    decoys: list[str] = field(default_factory=list)
    confidence: float = 1.0
    notes: str = ''

    def to_engine_json(self, task_id: str='twin') -> dict:
        return {'task_id': task_id, 'parts': [{'id': p.id, 'part': p.part} for p in self.parts], 'goals': [{k: v for k, v in (('part', g.part), ('seat', g.seat), ('on', g.on), ('pose', g.pose)) if v} for g in self.goals], 'decoys': [{'part': d, 'not_in': []} for d in self.decoys], 'ordered': self.ordered}

@dataclass
class PartEstimate:
    part: str
    pos: np.ndarray
    quat: np.ndarray
    start: str = 'lying'
    conf: float = 1.0
    in_seat: str = ''
    views: list = field(default_factory=list)

@dataclass
class SceneEstimate:
    fixture_xy: np.ndarray
    fixture_yaw: float
    parts: list[PartEstimate]
    cameras: dict = field(default_factory=dict)
    seconds: float = 0.0
    real: bool = False
    maybe_real: bool = False
