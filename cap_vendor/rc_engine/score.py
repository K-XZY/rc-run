from __future__ import annotations
import math
from collections.abc import Sequence
SCORER = 'engine-v2'
COMPLETION_POINTS = 70.0
QUALITY_POINTS = 5.0
SPEED_POINTS = 10.0
SPEED_RATIO = 2.0
INCOMPLETE_POINTS = 15.0
STAGE_CREDIT = 0.7
PROGRESS_WEIGHT = 0.2
QUALITY_IDEAL_FRACTION = 0.25
PROGRESS_DEADZONE_M = 0.01

def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value

def speed_bonus(steps_used: int, step_budget: int) -> float:
    if step_budget <= 0:
        return 0.0
    t = max(int(steps_used), 1)
    return max(0.0, SPEED_POINTS * math.log(step_budget / t) / math.log(SPEED_RATIO))

def measurement_quality(err: float, pass_tol: float, ideal_fraction: float=QUALITY_IDEAL_FRACTION) -> float:
    ideal = ideal_fraction * pass_tol
    if err <= ideal:
        return 1.0
    if err >= pass_tol:
        return 0.0
    return (pass_tol - err) / (pass_tol - ideal)

def doneness_point(distance_now: float, distance_start: float, in_region: bool) -> float:
    if in_region:
        return 1.0
    reach = distance_start - PROGRESS_DEADZONE_M
    if reach <= 0.0:
        return 0.0
    return _clamp((distance_start - distance_now - PROGRESS_DEADZONE_M) / reach, 0.0, 1.0)

def completed_score(bonus: float, quality: float) -> float:
    return COMPLETION_POINTS + _clamp(quality, 0.0, 1.0) * (QUALITY_POINTS + max(bonus, 0.0))

def incomplete_score(counted: int, unmet_progress: Sequence[float], goals_total: int) -> float:
    if goals_total <= 0:
        return 0.0
    k = min(max(counted, 0), goals_total)
    progress = [_clamp(float(p), 0.0, 1.0) for p in unmet_progress]
    if k == goals_total:
        k, progress = (goals_total - 1, [1.0])
    fraction = (STAGE_CREDIT * k + PROGRESS_WEIGHT * sum(progress)) / goals_total
    return INCOMPLETE_POINTS / STAGE_CREDIT * fraction

def episode_score(success: bool, bonus: float=0.0, quality: float=1.0, counted: int=0, unmet_progress: Sequence[float]=(), goals_total: int=1) -> float:
    if success:
        return completed_score(bonus, quality)
    return incomplete_score(counted, unmet_progress, goals_total)
