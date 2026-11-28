"""Parts in the tray or on/in the fixture block (resync mid-episode): which detections lie on the fixture, and
their poses from a free fit inside the tray (lying / standing / on edge on the tray floor) or from seat
hypotheses on the block (bolt in a bore, nut in a hex pocket, washer over a bore, washer on a seated bolt).
Seat geometry and seated poses follow the engine (fixture_v3.json, tabletop.seated_pose)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import quat_mul, quat_to_mat, yaw_quat
from .kit import KIT
from .partmodel import _HEAD_DOWN, body_pieces, start_pose

MM = 0.001
TRAY_FLOOR = 0.004
TRAY_X, TRAY_Y = (-0.121, -0.026), (-0.111, 0.111)
BLOCK_X, BLOCK_Y, BLOCK_TOP = (-0.026, 0.125), (-0.115, 0.115), 0.115
_HEAD_UP = np.array([math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0])


@dataclass(frozen=True)
class SeatGeom:
    seat_id: str
    kind: str          # bore | pocket
    xy: tuple          # fixture-local metres
    size: float        # bore diameter or pocket across flats
    chamfer: float
    floor_z: float


SEATS = (
    SeatGeom("bore_m24", "bore", (0.0072, 0.086), 0.028, 0.008, 0.040),
    SeatGeom("bore_m16", "bore", (0.0072, 0.0035), 0.020, 0.008, 0.060),
    SeatGeom("bore_m30", "bore", (0.0072, -0.0825), 0.035, 0.008, 0.010),
    SeatGeom("hex_m30", "pocket", (0.07735, 0.0775), 0.051, 0.004, 0.102),
    SeatGeom("hex_m36", "pocket", (0.07735, -0.005), 0.060, 0.004, 0.100),
    SeatGeom("hex_m24", "pocket", (0.07735, -0.0825), 0.041, 0.004, 0.105),
)


def to_local(fixture, xy) -> np.ndarray:
    x, y, yaw = fixture
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = xy[0] - x, xy[1] - y
    return np.array([c * dx + s * dy, -s * dx + c * dy])


def to_world(fixture, lxy) -> np.ndarray:
    x, y, yaw = fixture
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * lxy[0] - s * lxy[1], y + s * lxy[0] + c * lxy[1]])


def in_tray(fixture, xy, margin: float = 0.0) -> bool:
    lx, ly = to_local(fixture, xy)
    return TRAY_X[0] - margin <= lx <= TRAY_X[1] + margin and TRAY_Y[0] - margin <= ly <= TRAY_Y[1] + margin


def on_block(fixture, xy, margin: float = 0.0) -> bool:
    lx, ly = to_local(fixture, xy)
    return BLOCK_X[0] - margin <= lx <= BLOCK_X[1] + margin and BLOCK_Y[0] - margin <= ly <= BLOCK_Y[1] + margin


def tray_pose(part_id: str, start: str, x: float, y: float, yaw: float):
    pos, q = start_pose(KIT[part_id], start, x, y, yaw)
    return pos + np.array([0.0, 0.0, TRAY_FLOOR]), q


def seated_pose(part_id: str, seat: SeatGeom, fixture, dx: float = 0.0, dy: float = 0.0, dyaw: float = 0.0,
                washer_under: float = 0.0):
    """Body pose of a part seated in `seat` (engine seated_pose), shifted by (dx, dy) world and dyaw."""
    p = KIT[part_id]
    sx, sy = to_world(fixture, seat.xy)
    fyaw = fixture[2]
    if p.kind == "bolt" and seat.kind == "bore":
        if washer_under > 0:
            rest = BLOCK_TOP + washer_under
        else:
            corner = p.across_flats / math.sqrt(3.0)
            sink = float(np.clip(0.5 * seat.size + seat.chamfer - corner, 0.0, seat.chamfer))
            rest = BLOCK_TOP - sink
        z = rest - 0.5 * (p.length - p.head_height)
        return np.array([sx + dx, sy + dy, z]), quat_mul(yaw_quat(dyaw), _HEAD_UP)
    if p.kind == "nut" and seat.kind == "pocket":
        flat = fyaw + math.pi / 2
        yaw = flat - math.pi / 2 + math.pi / 6 + dyaw
        return np.array([sx + dx, sy + dy, seat.floor_z + 0.5 * p.thickness]), yaw_quat(yaw)
    if p.kind == "washer" and seat.kind == "bore":
        return np.array([sx + dx, sy + dy, BLOCK_TOP + 0.5 * p.thickness]), yaw_quat(fyaw + dyaw)
    return None


def fits_seat(part_id: str, seat: SeatGeom) -> bool:
    p = KIT[part_id]
    if seat.kind == "bore":
        if p.kind == "bolt":
            return p.diameter < seat.size
        return p.kind == "washer" and p.hole < seat.size + 2 * seat.chamfer and p.outer_diameter > seat.size
    return p.kind == "nut" and p.across_flats < seat.size


def pieces_at(part_id: str, pos, quat) -> list[np.ndarray]:
    R = quat_to_mat(quat)
    return [v @ R.T + np.asarray(pos) for v in body_pieces(KIT[part_id])]
