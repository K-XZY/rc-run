"""Kit part dimensions (engine assets/fasteners/manifest.json, pack a4979fc) and the fixture's box model
(assets/fixture/fixture_v3.json), as plain constants so perception needs no engine import. Metres."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KitPart:
    part_id: str
    kind: str                 # bolt | nut | washer
    across_flats: float = 0.0
    thickness: float = 0.0
    hole: float = 0.0
    outer_diameter: float = 0.0
    diameter: float = 0.0
    length: float = 0.0       # bolt, under the head
    head_height: float = 0.0
    com_x: float = 0.0        # bolt: centre of mass along body +x

    @property
    def lying_radius(self) -> float:
        """Body-origin height of the part lying on the table (tabletop.Part.lying_radius)."""
        return 0.5 * self.across_flats if self.kind == "bolt" else 0.5 * self.thickness

    @property
    def total_length(self) -> float:
        return self.length + self.head_height

    @property
    def top_size(self) -> tuple[float, float]:
        """(long, short) extent of the part lying, seen from above."""
        if self.kind == "bolt":
            return self.total_length, self.across_flats / math.cos(math.pi / 6)
        if self.kind == "nut":
            return self.across_flats / math.cos(math.pi / 6), self.across_flats
        return self.outer_diameter, self.outer_diameter

    @property
    def height(self) -> float:
        """Height of the part lying on the table."""
        if self.kind == "bolt":
            return self.across_flats
        return self.thickness


KIT: dict[str, KitPart] = {p.part_id: p for p in (
    KitPart("bolt_m16x50", "bolt", across_flats=0.024, diameter=0.016, length=0.05, head_height=0.01, com_x=0.006103),
    KitPart("bolt_m24x70", "bolt", across_flats=0.036, diameter=0.024, length=0.07, head_height=0.015, com_x=0.008942),
    KitPart("bolt_m30x100", "bolt", across_flats=0.046, diameter=0.03, length=0.1, head_height=0.0187, com_x=0.012175),
    KitPart("nut_m12", "nut", across_flats=0.018, thickness=0.0108, hole=0.012),
    KitPart("nut_m16", "nut", across_flats=0.024, thickness=0.0148, hole=0.016),
    KitPart("nut_m20", "nut", across_flats=0.030, thickness=0.018, hole=0.020),
    KitPart("nut_m24", "nut", across_flats=0.036, thickness=0.0215, hole=0.024),
    KitPart("nut_m30", "nut", across_flats=0.046, thickness=0.0256, hole=0.030),
    KitPart("nut_m36", "nut", across_flats=0.055, thickness=0.031, hole=0.036),
    KitPart("washer_m12", "washer", thickness=0.0025, hole=0.013, outer_diameter=0.024),
    KitPart("washer_m16", "washer", thickness=0.003, hole=0.017, outer_diameter=0.030),
    KitPart("washer_m20", "washer", thickness=0.003, hole=0.021, outer_diameter=0.037),
    KitPart("washer_m33", "washer", thickness=0.005, hole=0.034, outer_diameter=0.060),
)}

MM = 0.001
# Fixture frame: origin at the footprint centre on the table, +x away from the robot (fixture_v3.json).
FIX_BLOCK = ((-26 * MM, 125 * MM), (-115 * MM, 115 * MM), (0.0, 115 * MM))
FIX_TRAY = ((-125 * MM, -26 * MM), (-115 * MM, 115 * MM), (0.0, 22 * MM))
FIX_HALF = (0.125, 0.115)
FIX_NOMINAL = (0.594, 0.009, math.radians(-90.0))


def box_corners(box) -> np.ndarray:
    (x0, x1), (y0, y1), (z0, z1) = box
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])


FIX_BOXES = (box_corners(FIX_BLOCK), box_corners(FIX_TRAY))


def fixture_points(x: float, y: float, yaw: float) -> list[np.ndarray]:
    """World corners of the fixture's two boxes (block, tray) at pose (x, y, yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return [b @ rot.T + np.array([x, y, 0.0]) for b in FIX_BOXES]
