from __future__ import annotations
import math
import numpy as np
from rc_engine.tasks.fixture import FIXTURE_SPEC, MM
_B = FIXTURE_SPEC['block']
_T = FIXTURE_SPEC['tray']
BLOCK = (np.array([_B['x'][0], _B['y'][0], 0.0]) * MM, np.array([_B['x'][1], _B['y'][1], _B['top_z']]) * MM)
TRAY = (np.array([-0.5 * FIXTURE_SPEC['footprint'][0], _B['y'][0], 0.0]) * MM, np.array([_B['x'][0], _B['y'][1], _T['wall_top_z']]) * MM)
HOUSING_G = np.array([-0.1162, 0.0003, -0.0807])
HOUSING_HALF = 0.045
CAM_G = np.array([-0.1103, 0.014, -0.0665])
CAMERA_AWARE = True

def _to_fixture(sim, pts):
    fx = sim.env.fixture_pose
    c, s = (math.cos(fx.yaw), math.sin(fx.yaw))
    d = np.asarray(pts, float) - np.array([fx.x, fx.y, 0.0])
    return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]])

def _box_dist(local, box):
    lo, hi = box
    q = np.maximum(np.maximum(lo - local, local - hi), 0.0)
    return np.linalg.norm(q, axis=1)

def _housing_corners(sim):
    m, d = (sim.model, sim.data)
    g = m.geom('wrist_camera_visual').id
    c, R, h = (d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g])
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return c + signs * h @ R.T

def clearance(sim) -> float:
    local = _to_fixture(sim, _housing_corners(sim))
    return float(min(_box_dist(local, BLOCK).min(), _box_dist(local, TRAY).min()))

def cam_clearance_at(sim, p, R) -> float:
    centre = np.asarray(p, float) + np.asarray(R, float) @ HOUSING_G
    local = _to_fixture(sim, centre[None, :])
    return float(min(_box_dist(local, BLOCK)[0], _box_dist(local, TRAY)[0]) - HOUSING_HALF)

def _hull(pts):
    pts = sorted(map(tuple, pts))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = ([], [])
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]

def _clip(poly, x0, y0, x1, y1):
    for axis, bound, keep_ge in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        out = []
        n = len(poly)
        for i in range(n):
            p, q = (poly[i], poly[(i + 1) % n])
            pin = p[axis] >= bound if keep_ge else p[axis] <= bound
            qin = q[axis] >= bound if keep_ge else q[axis] <= bound
            if pin:
                out.append(p)
            if pin != qin:
                t = (bound - p[axis]) / (q[axis] - p[axis])
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        poly = out
        if not poly:
            return []
    return poly

def _area(poly):
    return 0.5 * abs(sum((p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))))

def coverage(sim, width: int=640, height: int=360) -> float:
    m, d = (sim.model, sim.data)
    cam = m.camera('wrist').id
    c, R = (d.cam_xpos[cam], d.cam_xmat[cam].reshape(3, 3))
    f = 0.5 * height / math.tan(math.radians(0.5 * float(m.cam_fovy[cam])))
    fx = sim.env.fixture_pose
    cy, sy = (math.cos(fx.yaw), math.sin(fx.yaw))
    lo, hi = BLOCK
    corners = []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                corners.append([fx.x + cy * x - sy * y, fx.y + sy * x + cy * y, z])
    cc = (np.array(corners) - c) @ R
    front = cc[:, 2] < -0.01
    if not front.any():
        return 0.0
    if not front.all():
        cc = cc[front]
    uv = [(f * p[0] / -p[2] + 0.5 * width, f * p[1] / -p[2] + 0.5 * height) for p in cc]
    poly = _clip(_hull(uv), 0.0, 0.0, float(width), float(height))
    return float(_area(poly) / (width * height)) if len(poly) >= 3 else 0.0
VIEW_G = np.array([0.3827, 0.0, 0.9239])

def facing_at(sim, p, R) -> float:
    fx = sim.env.fixture_pose
    c, s = (math.cos(fx.yaw), math.sin(fx.yaw))
    lo, hi = BLOCK
    bx, by = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]))
    block = np.array([fx.x + c * bx - s * by, fx.y + s * bx + c * by])
    cam = np.asarray(p, float) + np.asarray(R, float) @ CAM_G
    v = (np.asarray(R, float) @ VIEW_G)[:2]
    to = block - cam[:2]
    nv, nt = (np.linalg.norm(v), np.linalg.norm(to))
    if nv < 1e-06 or nt < 1e-06:
        return 0.0
    return float(v @ to / (nv * nt)) * float(nv)

def heading_score(sim, p, R) -> float:
    if not CAMERA_AWARE:
        return 0.0
    return 10.0 * min(cam_clearance_at(sim, p, R), 0.06) - 0.5 * facing_at(sim, p, R)
