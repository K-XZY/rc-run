"""Perception for the classical policy: camera views -> SceneEstimate (spec.py).

    from classical.perception import estimate_scene
    est = estimate_scene(images, goal, proprio, expect)
"""
from .estimator import SceneEstimator, estimate_scene, refine, refine_fixture  # noqa: F401
