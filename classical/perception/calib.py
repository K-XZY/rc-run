"""Per-episode refinement of the tripod cameras' poses (they are jittered every episode).

Anchors with known world geometry: the fixture (its pose comes from the exactly known wrist camera) as a
silhouette, and optionally world points located by the wrist camera (parts) with their pixels in this view.
The pose is nominal x small correction: rotation vector (camera frame) and translation (world)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import minimize

from .fixture import render_fixture
from .geometry import Camera, rotvec_to_mat


def perturbed(cam0: Camera, p: np.ndarray) -> Camera:
    R = cam0.R @ rotvec_to_mat(p[:3])
    return Camera(R, cam0.t + p[3:6], cam0.K, cam0.w, cam0.h)


GLOBAL_ROT_DEG = 10.0
GLOBAL_POS_M = 0.06


def calibrate_side(cam0: Camera, fixture_mask: np.ndarray, fixture_pose, points=None, point_weight: float = 0.002,
                   scale: float = 0.5, robot_mask: np.ndarray | None = None,
                   global_search: bool = False) -> tuple[Camera, float]:
    """`fixture_mask`: filled cyan mask of this view; `points`: optional [(world xyz, pixel uv)].
    Returns the refined camera and its final silhouette cost (1 - IoU)."""
    obs_full = fixture_mask.astype(bool)

    def make_cost(sc):
        obs = obs_full if sc == 1.0 else cv2.resize(fixture_mask, None, fx=sc, fy=sc,
                                                    interpolation=cv2.INTER_NEAREST).astype(bool)

        rob = None
        if robot_mask is not None and sc < 1.0:  # the robot pins the coarse pose; the fine stage needs only the fixture
            rob = robot_mask.astype(bool) if sc == 1.0 else cv2.resize(
                robot_mask.astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST).astype(bool)

        def cost(p):
            cam = perturbed(cam0, p)
            r = render_fixture(cam, fixture_pose, sc).astype(bool)
            inter = np.count_nonzero(r & obs)
            union = np.count_nonzero(r | obs)
            c = 1.0 - inter / max(union, 1)
            if rob is not None:
                rr = render_robot(cam, sc).astype(bool)
                c = 0.5 * c + 0.5 * (1.0 - np.count_nonzero(rr & rob) / max(np.count_nonzero(rr | rob), 1))
            if points:
                xyz = np.array([q[0] for q in points])
                uv = np.array([q[1] for q in points])
                pr, _ = cam.project(xyz)
                err = np.linalg.norm(pr - uv, axis=1)
                c += point_weight * float(np.mean(np.minimum(err, 30.0)))
            return c
        return cost

    a, b = np.radians(1.0), 0.01
    p0 = np.zeros(6)
    # a tripod moved several cm or degrees puts the fixture (and the robot) far from where the nominal pose
    # projects them, outside a local fit's reach: a global search over the 6 offsets first, at low resolution
    coarse = make_cost(0.25)
    c0 = coarse(p0)
    if c0 > 0.08 and global_search:
        from scipy.optimize import differential_evolution
        r = np.radians(GLOBAL_ROT_DEG)
        bounds = [(-r, r)] * 3 + [(-GLOBAL_POS_M, GLOBAL_POS_M)] * 3
        de = differential_evolution(coarse, bounds, maxiter=25, popsize=12, tol=1e-3, seed=0, polish=False,
                                    init="sobol", x0=p0)
        if de.fun < c0:
            p0 = de.x
    elif c0 > 0.08:
        best_c, best_p = c0, p0
        for ax in np.radians(np.arange(-12.0, 12.1, 1.5)):
            for ay in np.radians(np.arange(-12.0, 12.1, 1.5)):
                q = np.array([ax, ay, 0.0, 0.0, 0.0, 0.0])
                cq = coarse(q)
                if cq < best_c:
                    best_c, best_p = cq, q
        p0 = best_p
    best = None
    for sc, steps in ((0.25, (a, b)), (scale, (0.3 * a, 0.3 * b)), (1.0, (0.1 * a, 0.1 * b))):
        cost = make_cost(sc)
        simplex = [p0] + [p0 + np.eye(6)[i] * (steps[0] if i < 3 else steps[1]) for i in range(6)]
        best = minimize(cost, p0, method="Nelder-Mead",
                        options=dict(initial_simplex=simplex, xatol=1e-5, fatol=1e-5, maxiter=400 if sc < 1 else 300))
        p0 = best.x
    return perturbed(cam0, best.x), float(best.fun)


# ----------------------------------------------------------------------------- robot at HOME
_ROBOT = None


def robot_pieces() -> list[np.ndarray]:
    """The robot at HOME (gripper open) as convex pieces in the world frame (assets/robot_home.npz)."""
    global _ROBOT
    if _ROBOT is None:
        from pathlib import Path
        z = np.load(Path(__file__).resolve().parent / "assets" / "robot_home.npz")
        pts, lens = z["points"].astype(float), z["lens"]
        _ROBOT = np.split(pts, np.cumsum(lens)[:-1])
    return _ROBOT


def render_robot(cam: Camera, scale: float = 1.0) -> np.ndarray:
    h, w = int(round(cam.h * scale)), int(round(cam.w * scale))
    out = np.zeros((h, w), np.uint8)
    for pts in robot_pieces():
        uv, z = cam.project(pts)
        if (z <= 0.02).any():
            continue
        hull = cv2.convexHull((((uv + 0.5) * scale - 0.5) * 16).astype(np.int32))
        cv2.fillConvexPoly(out, hull, 1, lineType=cv2.LINE_8, shift=4)
    return out
