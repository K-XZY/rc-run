"""refine_place: the held part's pose relative to its fixture seat, measured in one wrist view at pre-place.

Both ends are measured in the same image, so camera and fixture errors largely cancel:
  seat  - the fixture's top-face edges (block outline, bore mouths, pocket mouths) are fitted to the image's
          edges by chamfer matching, locally around the prior fixture pose;
  part  - the held part's silhouette (segmenter part pixels, robot pixels don't count) is fitted with the
          kit model in its held orientation, position (x, y, z) and yaw free.
The result is the part's centre offset from the seat centre (world and fixture frame) and, for a nut, its
flat yaw off the pocket's flats."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import minimize

from .geometry import Camera, quat_mul, quat_to_mat, yaw_quat
from .kit import KIT
from .partmodel import body_pieces, render

MM = 0.001
TOP_Z = 0.115
BORES = {"bore_m24": ((7.2, 86.0), 28.0), "bore_m16": ((7.2, 3.5), 20.0), "bore_m30": ((7.2, -82.5), 35.0)}
POCKETS = {"hex_m30": ((77.35, 77.5), 51.0), "hex_m36": ((77.35, -5.0), 60.0), "hex_m24": ((77.35, -82.5), 41.0)}
BORE_CHAMFER, POCKET_LEADIN = 8.0, 4.0
BLOCK = ((-26.0, 125.0), (-115.0, 115.0))
_HEAD_UP = np.array([math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0])


def _local_edges(step_mm: float = 2.0) -> np.ndarray:
    """Fixture-local points (mm, at the top face) along the visible top-face edges, with a weight column."""
    pts = []
    (x0, x1), (y0, y1) = BLOCK
    for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        n = max(2, int(math.hypot(bx - ax, by - ay) / step_mm))
        for t in np.linspace(0.02, 0.98, n):
            pts.append((ax + t * (bx - ax), ay + t * (by - ay), 1.0))
    for (cx, cy), d in BORES.values():
        r = 0.5 * d + BORE_CHAMFER
        n = max(12, int(2 * math.pi * r / step_mm))
        for a in np.linspace(0, 2 * math.pi, n, endpoint=False):
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a), 1.5))
    for (cx, cy), af in POCKETS.values():
        R = (0.5 * af + POCKET_LEADIN) / math.cos(math.pi / 6)  # corner radius; flats face +-y: corners on +-x
        corners = [(cx + R * math.cos(k * math.pi / 3), cy + R * math.sin(k * math.pi / 3)) for k in range(6)]
        for k in range(6):
            (ax, ay), (bx, by) = corners[k], corners[(k + 1) % 6]
            n = max(4, int(math.hypot(bx - ax, by - ay) / step_mm))
            for t in np.linspace(0.05, 0.95, n):
                pts.append((ax + t * (bx - ax), ay + t * (by - ay), 1.5))
    return np.array(pts)


EDGE_PTS = _local_edges()


def seat_local(seat: str) -> tuple[np.ndarray, float]:
    """(fixture-local centre in metres, flat-normal yaw in the fixture frame) of a seat."""
    if seat in BORES:
        return np.array(BORES[seat][0]) * MM, 0.0
    return np.array(POCKETS[seat][0]) * MM, math.pi / 2


def _world(pose, local_xy_m: np.ndarray) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * local_xy_m[:, 0] - s * local_xy_m[:, 1], y + s * local_xy_m[:, 0] + c * local_xy_m[:, 1]], 1)


def edge_map(img_rgb: np.ndarray, near_cyan: np.ndarray) -> np.ndarray:
    """Distance (px) to the nearest edge of the fixture's appearance, edges kept only near cyan pixels."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    v = cv2.GaussianBlur(hsv[..., 2], (3, 3), 0)
    e = cv2.Canny(v, 30, 80) > 0
    e &= near_cyan
    return cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3)


def fit_fixture_edges(cam: Camera, dt: np.ndarray, valid: np.ndarray, prior_pose, trunc: float = 6.0):
    """Chamfer fit of the top-face edges -> (x, y, yaw, mean distance px, number of points used)."""
    local = EDGE_PTS[:, :2] * MM
    w = EDGE_PTS[:, 2]
    h, wid = dt.shape

    def project(p):
        xy = _world(p, local)
        uv, z = cam.project(np.column_stack([xy, np.full(len(xy), TOP_Z)]))
        return uv, z

    uv0, z0 = project(prior_pose)
    ui, vi = np.round(uv0[:, 0]).astype(int), np.round(uv0[:, 1]).astype(int)
    inside = (z0 > 0) & (ui >= 2) & (ui < wid - 2) & (vi >= 2) & (vi < h - 2)
    keep = inside.copy()
    keep[inside] = valid[vi[inside], ui[inside]]
    if keep.sum() < 20:
        return None

    def cost(p):
        uv, _ = project(p)
        uv = uv[keep]
        d = cv2.remap(dt, uv[:, 0].astype(np.float32).reshape(-1, 1), uv[:, 1].astype(np.float32).reshape(-1, 1),
                      cv2.INTER_LINEAR, borderValue=trunc).ravel()
        return float(np.sum(w[keep] * np.minimum(d, trunc)) / np.sum(w[keep]))

    p0 = np.asarray(prior_pose, float)
    best = None
    for start in (p0, p0 + [0.002, 0, 0], p0 + [0, 0.002, 0], p0 + [0, 0, math.radians(1.0)]):
        r = minimize(cost, start, method="Nelder-Mead",
                     options=dict(initial_simplex=[start, start + [0.002, 0, 0], start + [0, 0.002, 0],
                                                   start + [0, 0, math.radians(0.8)]],
                                  xatol=5e-5, fatol=1e-4, maxiter=200))
        if best is None or r.fun < best.fun:
            best = r
        if best.fun < 1.0:
            break
    x, y, yaw = best.x
    return float(x), float(y), float(yaw), float(best.fun), int(keep.sum())


# ----------------------------------------------------------------------------- held part
def held_pieces(part_id: str, held: str, x: float, y: float, z: float, yaw: float, tilt=(0.0, 0.0)):
    """World convex pieces of a held part: a bolt head up (axis vertical), a nut or washer flat."""
    p = KIT[part_id]
    if p.kind == "bolt":
        q = quat_mul(yaw_quat(yaw), _HEAD_UP)
    else:
        q = yaw_quat(yaw)
    if tilt[0] or tilt[1]:
        q = quat_mul(np.array([math.cos(tilt[0] / 2), math.sin(tilt[0] / 2), 0, 0]),
                     quat_mul(np.array([math.cos(tilt[1] / 2), 0, math.sin(tilt[1] / 2), 0]), q))
    R = quat_to_mat(q)
    return [v @ R.T + np.array([x, y, z]) for v in body_pieces(p)], q


def render_soft(cam: Camera, pieces, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Anti-aliased silhouette in [0, 1] (smooth in the pose, for the optimiser)."""
    out = np.zeros((h, w), np.uint8)
    for v in pieces:
        uv, z = cam.project(v)
        if (z <= 0.01).any():
            continue
        pts = ((uv - [x0, y0]) * 16).astype(np.int32)
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 255, lineType=cv2.LINE_AA, shift=4)
    return out.astype(np.float32) / 255.0


def fit_held(cam: Camera, part_mask: np.ndarray, care: np.ndarray, part_id: str, prior_xyz, prior_yaw: float,
             free_z: bool = True, z_sigma: float = 0.004):
    """Soft-IoU fit of the held part -> (x, y, z, yaw, cost). z is free but tied to the prior (z_sigma)."""
    ys, xs = np.nonzero(part_mask)
    if len(xs) < 30:
        return None
    m = 14
    x0, y0 = max(0, xs.min() - m), max(0, ys.min() - m)
    x1, y1 = min(part_mask.shape[1], xs.max() + m + 1), min(part_mask.shape[0], ys.max() + m + 1)
    obs = cv2.GaussianBlur(part_mask[y0:y1, x0:x1].astype(np.float32), (3, 3), 0.7)
    cw = (care[y0:y1, x0:x1] | part_mask[y0:y1, x0:x1]).astype(np.float32)
    kind = KIT[part_id].kind
    zp = float(prior_xyz[2])

    def cost(p):
        x, y, z, yaw = (p[0], p[1], p[2], p[3]) if free_z else (p[0], p[1], zp, p[2])
        pcs, _ = held_pieces(part_id, "", x, y, z, yaw)
        r = render_soft(cam, pcs, x0, y0, x1 - x0, y1 - y0) * cw
        inter = float(np.minimum(r, obs).sum())
        union = float(np.maximum(r, obs).sum())
        c = 1.0 - inter / max(union, 1.0)
        return c + (0.02 * ((z - zp) / z_sigma) ** 2 if free_z else 0.0)

    best = None
    yaw_seeds = [prior_yaw] if kind != "nut" else [prior_yaw + a for a in (0.0, math.radians(-12), math.radians(12))]
    for ys0 in yaw_seeds:
        p0 = np.array([prior_xyz[0], prior_xyz[1], zp, ys0]) if free_z else np.array([prior_xyz[0], prior_xyz[1], ys0])
        steps = [0.003, 0.003, 0.003, math.radians(6)] if free_z else [0.003, 0.003, math.radians(6)]
        for _ in range(2):
            simplex = [p0] + [p0 + np.eye(len(p0))[i] * steps[i] for i in range(len(p0))]
            r = minimize(cost, p0, method="Nelder-Mead",
                         options=dict(initial_simplex=simplex, xatol=2e-5, fatol=1e-6, maxiter=400))
            p0 = r.x
            steps = [s * 0.3 for s in steps]
        if best is None or r.fun < best.fun:
            best = r
    p = best.x
    if not free_z:
        p = np.array([p[0], p[1], zp, p[2]])
    return float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(best.fun)


# ----------------------------------------------------------------------------- seat from the lit top face
def _poly_px(cam: Camera, pose, local_xy_m: np.ndarray, z: float):
    xy = _world(pose, local_xy_m)
    uv, zc = cam.project(np.column_stack([xy, np.full(len(xy), z)]))
    if (zc <= 0.01).any():
        return None
    return (uv * 16).astype(np.int32)


def _circle(c, r, n=32):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def _hexagon(c, apothem):
    R = apothem / math.cos(math.pi / 6)
    a = np.arange(6) * math.pi / 3
    return np.stack([c[0] + R * np.cos(a), c[1] + R * np.sin(a)], 1)


def render_top(cam: Camera, pose, shape) -> np.ndarray:
    """0/1/2 image: 1 = lit top face, 0 = a hole's mouth, 2 = a pocket's inside (don't care; its floor is lit)."""
    out = np.zeros(shape, np.uint8)
    (x0, x1), (y0, y1) = BLOCK
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * MM
    p = _poly_px(cam, pose, quad, TOP_Z)
    if p is None:
        return out
    cv2.fillPoly(out, [p], 1, lineType=cv2.LINE_8, shift=4)
    for (c, d) in BORES.values():
        q = _poly_px(cam, pose, _circle(np.array(c) * MM, (0.5 * d + BORE_CHAMFER) * MM), TOP_Z)
        if q is not None:
            cv2.fillPoly(out, [q], 0, lineType=cv2.LINE_8, shift=4)
    for (c, af) in POCKETS.values():
        q = _poly_px(cam, pose, _hexagon(np.array(c) * MM, (0.5 * af + POCKET_LEADIN) * MM), TOP_Z)
        if q is not None:
            cv2.fillPoly(out, [q], 2, lineType=cv2.LINE_8, shift=4)
    return out


def lit_top_mask(img_rgb: np.ndarray, fixture_px: np.ndarray, frac: float = 0.8) -> np.ndarray:
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if fixture_px.sum() < 50:
        return np.zeros(g.shape, bool)
    top = np.percentile(g[fixture_px], 90)
    return fixture_px & (g > frac * top)


def fit_seat_region(cam: Camera, lit: np.ndarray, care: np.ndarray, prior_pose, seat: str,
                    half: float = 0.07):
    """Fit the fixture pose locally from the lit top face around `seat` -> (x, y, yaw, cost)."""
    h, w = lit.shape
    loc, _ = seat_local(seat)
    sq = np.array([[-half, -half], [half, -half], [half, half], [-half, half]]) + loc
    roi = np.zeros((h, w), np.uint8)
    p = _poly_px(cam, prior_pose, sq, TOP_Z)
    if p is None:
        return None
    cv2.fillPoly(roi, [p], 1, shift=4)
    roi = cv2.dilate(roi, np.ones((15, 15), np.uint8)).astype(bool) & care
    if roi.sum() < 200:
        return None
    ys, xs = np.nonzero(roi)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    obs = lit[y0:y1, x0:x1]
    roi_c = roi[y0:y1, x0:x1]
    sub = Camera(cam.R, cam.t, cam.K.copy(), w, h)
    sub.K[0, 2] -= x0
    sub.K[1, 2] -= y0

    def cost(pp):
        m = render_top(sub, pp, obs.shape)
        valid = roi_c & (m != 2)
        mm = (m == 1) & valid
        o = obs & valid
        return 1.0 - np.count_nonzero(mm & o) / max(np.count_nonzero(mm | o), 1)

    p0 = np.asarray(prior_pose, float)
    best = None
    for st in (p0,):
        r = minimize(cost, st, method="Nelder-Mead",
                     options=dict(initial_simplex=[st, st + [0.002, 0, 0], st + [0, 0.002, 0], st + [0, 0, math.radians(1)]],
                                  xatol=3e-5, fatol=1e-6, maxiter=250))
        if best is None or r.fun < best.fun:
            best = r
    x, y, yaw = best.x
    return float(x), float(y), float(yaw), float(best.fun)
