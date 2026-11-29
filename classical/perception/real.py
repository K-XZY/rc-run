"""Real-cell mode: a sim-vs-real detector and the real cell's calibration.

The detector looks for two things the simulator never renders: the yellow-and-black hazard tape on the real table
(wrist view, table part of the image) and the violet joint caps of the real UR arm (tripod views). Everything that
is real-specific in perception runs only when it fires; the simulator path is untouched.
"""
from __future__ import annotations

import cv2
import numpy as np


def yellow_fraction(img_rgb: np.ndarray, rows: slice = slice(0, 230)) -> float:
    """Share of saturated yellow pixels (hazard tape) in the given rows."""
    hsv = cv2.cvtColor(img_rgb[rows], cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (h >= 18) & (h <= 34) & (s >= 110) & (v >= 120)
    return float(np.mean(m))


def tape_score(img_rgb: np.ndarray) -> float:
    """Yellow tape: long thin yellow structures (column- or row-coherent), not a yellow blob in a room."""
    hsv = cv2.cvtColor(img_rgb[:230], cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h >= 18) & (h <= 34) & (s >= 110) & (v >= 120)).astype(np.uint8)
    if m.sum() < 30:
        return 0.0
    n, lab, stats, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    # tape dashes: many small yellow segments; a yellow table or wall in a sim room: few large blobs
    small = [i for i in range(1, n) if 15 <= stats[i, 4] <= 1500]
    return float(len(small))


def violet_fraction(img_rgb: np.ndarray) -> float:
    """Share of violet pixels (the real arm's joint caps) in a tripod view's upper half."""
    hsv = cv2.cvtColor(img_rgb[:180], cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (h >= 125) & (h <= 160) & (s >= 60) & (v >= 60)
    return float(np.mean(m))


def features(images: dict) -> dict:
    return {"yellow": yellow_fraction(images["wrist"]), "tape": tape_score(images["wrist"]),
            "violet": max(violet_fraction(images["left"]), violet_fraction(images["right"]))}


def is_real(images: dict) -> tuple[bool, dict]:
    """True for frames from the real cell. Both cues must agree (tape in the wrist view, violet caps in a tripod
    view), so a single odd sim room cannot flip it."""
    f = features(images)
    real = f["tape"] >= REAL_TAPE_MIN and f["violet"] >= REAL_VIOLET_MIN
    return real, f


REAL_TAPE_MIN = 6.0
REAL_VIOLET_MIN = 0.002


def expected_fixture(cam, pose, grow_px: int = 60) -> np.ndarray:
    """Where the fixture can be in a view: its silhouette at `pose`, grown by `grow_px`."""
    from .fixture import render_fixture
    m = render_fixture(cam, pose)
    return cv2.dilate(m, np.ones((2 * grow_px + 1, 2 * grow_px + 1), np.uint8)).astype(bool)


def violet_arm(img_left: np.ndarray) -> float:
    """Violet share in the tripod-left window where the real arm's violet upper link sits at HOME."""
    hsv = cv2.cvtColor(img_left[0:80, 300:480], cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return float(np.mean((h >= 125) & (h <= 160) & (s >= 50) & (v >= 50)))


def pale_yellow_tape(img_wrist: np.ndarray) -> float:
    """Pale-yellow share in the table part of the HOME wrist view (the real table's hazard tape)."""
    hsv = cv2.cvtColor(img_wrist[0:260], cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    return float(np.mean((h >= 22) & (h <= 40) & (s >= 30) & (v >= 170)))


MAYBE_VIOLET = 0.008   # either cue at its own threshold marks the scene "maybe real" (sim-only speed-ups off)
MAYBE_YELLOW = 0.003


def detect_real(images: dict) -> tuple[bool, dict]:
    """Sim-vs-real at step 0 (arm at HOME). Both cues must fire, each far above anything the simulator renders
    (613 sim frames, 4 rooms, eval-bound variation: violet max 0.0006, yellow max 0.0005; 23 real HOME frames:
    violet >= 0.028, yellow >= 0.0085)."""
    f = {"violet": violet_arm(images["left"]), "yellow": pale_yellow_tape(images["wrist"])}
    return bool(f["violet"] >= 0.008 and f["yellow"] >= 0.003), f


def real_cyan_mask(img_rgb: np.ndarray, expected: np.ndarray | None = None) -> np.ndarray:
    """The real fixture: strongly cyan seeds grown into the paler, specular cyan around them (hysteresis), so the
    lit top face is whole and the table's bluish reflections (not connected to a seed) stay out."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    strong = ((h >= 84) & (h <= 106) & (s >= 90) & (v >= 70)).astype(np.uint8)
    weak = ((h >= 80) & (h <= 110) & (s >= 30) & (v >= 90)) | strong.astype(bool)
    weak = cv2.morphologyEx(weak.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _c = cv2.connectedComponentsWithStats(weak, connectivity=8)
    keep = np.zeros(n, bool)
    seeds = np.unique(lab[strong.astype(bool)])
    for i in seeds:
        if i > 0 and stats[i, 4] >= 300:
            keep[i] = True
    if expected is not None:
        # the fixture only: the biggest seeded component inside where the fixture is expected (windows, reflections
        # and parts with a cyan cast are elsewhere)
        best, best_a = 0, 0
        for i in np.nonzero(keep)[0]:
            a = int(np.count_nonzero((lab == i) & expected))
            if a > best_a:
                best, best_a = i, a
        keep[:] = False
        if best:
            keep[best] = True
    m = keep[lab].astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    big = [c for c in cnts if cv2.contourArea(c) >= 300]
    if big:
        cv2.drawContours(out, big, -1, 1, -1)
    return out


# ----------------------------------------------------------------------------- real cell calibration
# Tripod poses fitted jointly to 21 real HOME frames (tools/real_calibrate.py), the fixture in each frame from the
# wrist view. MuJoCo convention (pos, quat wxyz), robot-base-derived world frame.
REAL_SIDE_POSES = {
    "left": ((0.9906, 0.2702, 0.2057), (0.382129, 0.316326, 0.580729, 0.645499)),
    "right": ((1.1042, -0.1887, 0.5528), (0.76794, 0.335098, 0.271511, 0.473561)),
}
# The real table between the taped workspace bounds (safety planes y = +0.45 / -0.60, front x = 0.95).
REAL_ROI_X = (0.20, 0.95)
REAL_ROI_Y = (-0.585, 0.44)


def real_part_filter(img_rgb: np.ndarray, labels: np.ndarray, cam) -> np.ndarray:
    """Real frames: part pixels only inside the taped table area and only where the image is grey (light grey
    PLA, unsaturated); the net's other part guesses (tape, people, windows, fixture pockets) become `other`."""
    out = labels.copy()
    part = labels >= 3
    if not part.any():
        return out
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    grey = (s <= 75) & (v >= 60)
    grey = cv2.dilate(grey.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    h, w = labels.shape
    vs, us = np.mgrid[0:h:4, 0:w:4]
    uv = np.stack([us.ravel(), vs.ravel()], 1).astype(float)
    d = cam.rays(uv)
    sc = -cam.t[2] / np.where(d[:, 2] < -1e-6, d[:, 2], np.nan)
    pxy = cam.t[:2] + sc[:, None] * d[:, :2]
    ok = (sc > 0) & (pxy[:, 0] >= REAL_ROI_X[0]) & (pxy[:, 0] <= REAL_ROI_X[1]) & \
         (pxy[:, 1] >= REAL_ROI_Y[0]) & (pxy[:, 1] <= REAL_ROI_Y[1])
    roi = cv2.resize(ok.reshape(vs.shape).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    roi = cv2.dilate(roi.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)  # parts stand up off the table
    out[part & ~(grey & roi)] = 0
    return out
