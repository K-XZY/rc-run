"""Part blobs: light grey, unsaturated pixels on the table, outside the fixture and the robot."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import Camera

# The table area parts can lie on (world, z = 0), generous around the engine's spawn region.
ROI_X = (0.22, 1.15)
ROI_Y = (-0.75, 0.50)


def roi_mask(cam: Camera, step: int = 24) -> np.ndarray:
    """Pixels whose ray meets the table plane inside the ROI rectangle."""
    h, w = cam.h, cam.w
    vs, us = np.mgrid[0:h, 0:w]
    uv = np.stack([us.ravel(), vs.ravel()], 1).astype(float)
    d = cam.rays(uv)
    s = -cam.t[2] / np.where(d[:, 2] < -1e-6, d[:, 2], np.nan)
    p = cam.t[:2] + s[:, None] * d[:, :2]
    ok = (s > 0) & (p[:, 0] >= ROI_X[0]) & (p[:, 0] <= ROI_X[1]) & (p[:, 1] >= ROI_Y[0]) & (p[:, 1] <= ROI_Y[1])
    return ok.reshape(h, w)


def grey_mask(img_rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(np.int16), hsv[..., 2].astype(np.int16)
    return ((s <= 34) & (v >= 88)).astype(np.uint8)


@dataclass
class Blob:
    cam: str
    mask: np.ndarray        # bool crop
    x0: int
    y0: int
    area: int
    centroid: np.ndarray    # (u, v) full-image pixels
    contour: np.ndarray     # (N, 2) full-image pixels
    touches_border: bool = False
    extra: dict = field(default_factory=dict)


def find_blobs(img_rgb: np.ndarray, cam_name: str, valid: np.ndarray, min_area: int = 12) -> list[Blob]:
    m = grey_mask(img_rgb) & valid.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    h, w = m.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        crop = lab[y:y + bh, x:x + bw] == i
        filled = crop.astype(np.uint8)
        cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        full = np.zeros_like(filled)
        cv2.drawContours(full, [c], -1, 1, -1)
        border = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1
        out.append(Blob(cam_name, full.astype(bool), int(x), int(y), int(full.sum()),
                        np.array([cents[i][0], cents[i][1]]), c[:, 0, :] + [x, y], border))
    return out
