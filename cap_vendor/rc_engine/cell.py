from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
CELL_DIR = Path(__file__).resolve().parent / 'assets' / 'cell'
CELL: dict = json.loads((CELL_DIR / 'cell.json').read_text())
if CELL.get('version') != 1:
    raise ValueError(f"{CELL_DIR / 'cell.json'}: unsupported version {CELL.get('version')!r}")
BASE_Z = -float(CELL['table_z_in_base'])
TABLE = CELL['table']
FLOOR_Z = -float(TABLE['height'])
PEDESTAL = CELL['pedestal']
FIXTURE_RGBA = tuple(CELL['fixture']['rgba'])
FIXTURE_NOMINAL = CELL['fixture']['nominal']
SIDE_FOVY = float(CELL['cameras']['left']['fovy'])
WRIST_FOVY = float(CELL['cameras']['wrist']['fovy'])

def world(p) -> np.ndarray:
    return np.asarray(p, float) + [0.0, 0.0, BASE_Z]

def side_cameras() -> dict[str, tuple[list[float], list[float], float]]:
    return {name: (world(cam['pos']).tolist(), list(cam['xyaxes']), float(cam['fovy'])) for name, cam in CELL['cameras'].items() if name != 'wrist'}

def scan_to_world() -> tuple[np.ndarray, np.ndarray]:
    s = CELL['scan_to_robot']
    a = math.radians(s['yaw_deg'])
    rot = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    scan_table_z = json.loads((CELL_DIR / 'scan_measurements.json').read_text())['table']['top_z']
    return (rot, np.array([*s['xy'], -scan_table_z]))
