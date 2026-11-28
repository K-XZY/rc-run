"""Silhouettes of kit parts in a start pose, from convex pieces (hex prisms, cylinders), and their body pose
exactly as the engine sets it (tabletop._start)."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .geometry import Camera, quat_mul, quat_to_mat, yaw_quat
from .kit import KIT, KitPart

_HEAD_DOWN = np.array([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
_ROLL_OFF_TABLE = np.array([math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0.0, 0.0])
_NSEG = 16


def _ring(r: float, n: int, phase: float = 0.0) -> np.ndarray:
    a = phase + 2 * math.pi * np.arange(n) / n
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def _prism_x(ring: np.ndarray, x0: float, x1: float) -> np.ndarray:
    """A prism along body x whose cross-section (y, z) is `ring`."""
    return np.vstack([np.column_stack([np.full(len(ring), x), ring]) for x in (x0, x1)])


def _prism_z(ring: np.ndarray, z0: float, z1: float) -> np.ndarray:
    return np.vstack([np.column_stack([ring, np.full(len(ring), z)]) for z in (z0, z1)])


def body_pieces(p: KitPart) -> list[np.ndarray]:
    """Convex pieces (vertex arrays, body frame) of the part."""
    if p.kind == "bolt":
        r_head = p.across_flats / math.sqrt(3.0)
        head = _prism_x(_ring(r_head, 6), 0.5 * p.length - 0.5 * p.head_height, 0.5 * p.length + 0.5 * p.head_height)
        shank = _prism_x(_ring(0.5 * p.diameter, _NSEG), -0.5 * p.total_length, 0.5 * (p.length - p.head_height))
        return [head, shank]
    if p.kind == "nut":
        # yaw 0: a flat's normal along +x (corners at 30 deg + k 60 deg)
        return [_prism_z(_ring(p.across_flats / math.sqrt(3.0), 6, math.pi / 6), -0.5 * p.thickness, 0.5 * p.thickness)]
    return [_prism_z(_ring(0.5 * p.outer_diameter, _NSEG), -0.5 * p.thickness, 0.5 * p.thickness)]


def start_pose(p: KitPart, start: str, x: float, y: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Body (pos, quat wxyz) of part `p` in start pose `start` at table point (x, y) and yaw."""
    if start == "standing":
        return np.array([x, y, 0.5 * p.total_length]), quat_mul(yaw_quat(yaw), _HEAD_DOWN)
    if start == "on_edge":
        q = quat_mul(yaw_quat(yaw - math.pi / 2), quat_mul(_ROLL_OFF_TABLE, yaw_quat(math.pi / 6)))
        return np.array([x, y, 0.5 * p.across_flats]), q
    if p.kind == "bolt":
        # lying on a head flat; the shank tip settles onto the table (small pitch about the body y axis)
        drop = 0.5 * (p.across_flats - p.diameter)
        span = p.total_length - p.head_height
        pitch = math.atan2(drop, span)
        q = quat_mul(yaw_quat(yaw), np.array([math.cos(-pitch / 2), 0.0, math.sin(-pitch / 2), 0.0]))
        return np.array([x, y, 0.5 * p.across_flats - 0.5 * drop * 0.9]), q
    return np.array([x, y, p.lying_radius]), yaw_quat(yaw)


def world_pieces(part_id: str, start: str, x: float, y: float, yaw: float) -> list[np.ndarray]:
    p = KIT[part_id]
    pos, q = start_pose(p, start, x, y, yaw)
    R = quat_to_mat(q)
    return [v @ R.T + pos for v in body_pieces(p)]


def render(cam: Camera, pieces: list[np.ndarray], x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Silhouette in the window [x0, x0 + w) x [y0, y0 + h) of the image."""
    out = np.zeros((h, w), np.uint8)
    for v in pieces:
        uv, z = cam.project(v)
        if (z <= 0.01).any():
            continue
        pts = ((uv - [x0, y0]) * 16).astype(np.int32)
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 1, lineType=cv2.LINE_8, shift=4)
    return out


def render_soft(cam: Camera, pieces: list[np.ndarray], x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Anti-aliased silhouette in [0, 1]: the cost becomes smooth in the pose (sub-pixel fits)."""
    out = np.zeros((h, w), np.uint8)
    for v in pieces:
        uv, z = cam.project(v)
        if (z <= 0.01).any():
            continue
        pts = ((uv - [x0, y0]) * 16).astype(np.int32)
        cv2.fillConvexPoly(out, cv2.convexHull(pts), 255, lineType=cv2.LINE_AA, shift=4)
    return out.astype(np.float32) * (1.0 / 255.0)


# ----------------------------------------------------------------------------- leaning bolt
LEAN_GAP = 0.0005
LEAN_OVER_DEG = (3.0, 8.0)
_BLOCK_X1, _BLOCK_HALF_Y = 0.125, 0.115  # the lean face: fixture-local +x face of the block (world -y at nominal)


def tip_over_angle(p: KitPart) -> float:
    return math.atan2(0.5 * p.across_flats, 0.5 * p.total_length - p.com_x)


def lean_pose(p: KitPart, fixture, u: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """tabletop.lean_pose: a bolt on its head leaning `theta` from vertical against the block's lean face at
    `u` (fixture metres along the face). `fixture` = (x, y, yaw)."""
    fx, fy, fyaw = fixture
    c0, s0 = math.cos(fyaw), math.sin(fyaw)
    point = np.array([fx + c0 * _BLOCK_X1 - s0 * u, fy + s0 * _BLOCK_X1 + c0 * u])
    inward = -np.array([c0, s0])
    n = np.append(inward, 0.0)
    up = np.array([0.0, 0.0, 1.0])
    c, s = math.cos(theta), math.sin(theta)
    xa = -c * up - s * n
    za = (n + s * xa) / c
    full = p.total_length
    face = np.append(point, 0.0)
    out = s * full - c * 0.5 * (p.across_flats - p.diameter) + LEAN_GAP
    edge = face - out * n + LEAN_GAP * up
    R = np.column_stack([xa, np.cross(za, xa), za])
    from .geometry import mat_to_quat
    return edge - 0.5 * full * xa - 0.5 * p.across_flats * za, mat_to_quat(R)


def lean_pieces(part_id: str, fixture, u: float, over_deg: float) -> list[np.ndarray]:
    p = KIT[part_id]
    pos, q = lean_pose(p, fixture, u, tip_over_angle(p) + math.radians(over_deg))
    R = quat_to_mat(q)
    return [v @ R.T + pos for v in body_pieces(p)]
