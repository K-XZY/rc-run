"""Fixture pose (x, y, yaw) from the cyan silhouette: the block + tray box model is projected into each
calibrated view and its silhouette IoU with the observed cyan mask is maximised."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import minimize

from .geometry import Camera
from .kit import FIX_NOMINAL, fixture_points


def cyan_mask(img_rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= 84) & (h <= 106) & (s >= 90) & (v >= 70)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def fill_holes(m: np.ndarray, min_area: int = 200) -> np.ndarray:
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    big = [c for c in cnts if cv2.contourArea(c) >= min_area]
    if big:
        cv2.drawContours(out, big, -1, 1, -1)
    return out


def render_fixture(cam: Camera, pose, scale: float = 1.0) -> np.ndarray:
    h, w = int(round(cam.h * scale)), int(round(cam.w * scale))
    out = np.zeros((h, w), np.uint8)
    for pts in fixture_points(*pose):
        uv, z = cam.project(pts)
        if (z <= 0.01).any():
            continue
        hull = cv2.convexHull((((uv + 0.5) * scale - 0.5) * 16).astype(np.int32))  # pixel centres at integers
        cv2.fillConvexPoly(out, hull, 1, lineType=cv2.LINE_8, shift=4)
    return out


class FixtureFitter:
    def __init__(self, views: list[tuple[Camera, np.ndarray, np.ndarray | None]], scale: float = 0.5):
        """views: (camera, cyan mask filled, valid mask or None)."""
        self.scale = scale
        self.views = []
        for cam, mask, valid in views:
            if scale != 1.0:
                mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
                valid = None if valid is None else cv2.resize(valid, None, fx=scale, fy=scale,
                                                              interpolation=cv2.INTER_NEAREST)
            self.views.append((cam, mask.astype(bool), None if valid is None else valid.astype(bool)))

    def cost(self, pose) -> float:
        total = 0.0
        for cam, obs, valid in self.views:
            r = render_fixture(cam, pose, self.scale).astype(bool)
            if valid is not None:
                r = r & valid
                o = obs & valid
            else:
                o = obs
            inter = np.count_nonzero(r & o)
            union = np.count_nonzero(r | o)
            total += 1.0 - inter / max(union, 1)
        return total / len(self.views)


def init_from_mask(cam: Camera, mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return FIX_NOMINAL[0], FIX_NOMINAL[1]
    p = cam.to_plane(np.array([[xs.mean(), ys.mean()]]), 0.07)[0]
    return float(p[0]), float(p[1])


# Mean offset of the box-model fit from the true pose, fixture frame (metres), measured on 40 wide-variation
# episodes (std 0.5 / 0.9 mm): the printed mesh is not exactly the box model.
FIT_BIAS_LOCAL = (0.0, 0.0)


def fit_fixture(views, init_xy=None, yaw0: float = FIX_NOMINAL[2], yaw_span: float = math.radians(50)):
    """Returns (x, y, yaw, cost)."""
    coarse = FixtureFitter(views, 0.25)
    if init_xy is None:
        init_xy = init_from_mask(views[0][0], views[0][1])
    best = None
    for dyaw in np.arange(-yaw_span, yaw_span + 1e-9, math.radians(10)):
        x0 = np.array([init_xy[0], init_xy[1], yaw0 + dyaw])
        res = minimize(coarse.cost, x0, method="Nelder-Mead",
                       options=dict(initial_simplex=[x0, x0 + [0.03, 0, 0], x0 + [0, 0.03, 0], x0 + [0, 0, 0.08]],
                                    xatol=2e-3, fatol=1e-3, maxiter=80))
        if best is None or res.fun < best.fun:
            best = res
    fine = FixtureFitter(views, 1.0)
    x0 = best.x
    res = minimize(fine.cost, x0, method="Nelder-Mead",
                   options=dict(initial_simplex=[x0, x0 + [0.004, 0, 0], x0 + [0, 0.004, 0], x0 + [0, 0, 0.01]],
                                xatol=2e-4, fatol=1e-5, maxiter=200))
    x, y, yaw = res.x
    c, s = math.cos(yaw), math.sin(yaw)
    bx, by = FIT_BIAS_LOCAL
    x, y = x - (c * bx - s * by), y - (s * bx + c * by)
    return float(x), float(y), float(math.atan2(math.sin(yaw), math.cos(yaw))), float(res.fun)
