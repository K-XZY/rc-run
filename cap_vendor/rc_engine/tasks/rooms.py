from __future__ import annotations
import functools
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
import mujoco
import numpy as np
from .. import cell
ROOM_DIR = Path(__file__).resolve().parent.parent / 'assets' / 'rooms'
ROOM_NAMES: tuple[str, ...] = ('workshop', 'office', 'industrial_bay', 'real_cell')
NOMINAL_ROOM = 'workshop'
SHOWN_GROUP, HIDDEN_GROUP = (0, 5)
DATASET_FLOOR_Z = -0.75
PREFIX = 'room_'
SKY_FILE = 'exterior_sky.png'
CELL_EXTENT = 1.98
CELL_CENTER = (0.48, 0.0, -0.043)
FILL_REF = 100000.0
FILL_DIFFUSE = 0.12
FILL_DOWN = 0.5
DOME_REF = 2400.0
ROOM_ALBEDO = 0.75

@dataclass(frozen=True)
class Room:
    name: str
    root: Path
    manifest: dict

    @property
    def fill_diffuse(self) -> np.ndarray:
        fill = self.manifest.get('lighting', {}).get('fill')
        if not fill:
            return np.zeros(3)
        return FILL_DIFFUSE * math.sqrt(min(float(fill['power']) / FILL_REF, 2.0)) * np.asarray(fill['rgb'], float)

    @property
    def fill_dir(self) -> np.ndarray:
        fill = self.manifest.get('lighting', {}).get('fill') or {'dir': [0.0, 0.0, -1.0]}
        d = np.asarray(fill['dir'], float) + [0.0, 0.0, -FILL_DOWN]
        return d / np.linalg.norm(d)

    @property
    def placement(self) -> tuple[np.ndarray, np.ndarray]:
        if self.manifest.get('placement', {}).get('frame') == 'scan':
            return cell.scan_to_world()
        floor = float(self.manifest.get('placement', {}).get('floor_z', DATASET_FLOOR_Z))
        return (np.eye(3), np.array([0.0, 0.0, cell.FLOOR_Z - floor]))

    @property
    def ambient_factor(self) -> float:
        light = self.manifest.get('lighting', {})
        dome = math.sqrt(max(float(light.get('dome', DOME_REF)), 0.0) / DOME_REF)
        ceiling = 1.0 + 0.3 * min(float(light.get('ceiling', 0.0)) / FILL_REF, 1.0)
        return float(np.clip(dome * ceiling, 0.85, 1.15))

def _quat(rot: np.ndarray) -> list[float]:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rot).ravel())
    return q.tolist()

def load_room(name: str, root: Path | None=None) -> Room:
    folder = (root or ROOM_DIR) / name
    manifest = json.loads((folder / 'room.json').read_text())
    if manifest.get('room') != name or not manifest.get('materials'):
        raise ValueError(f'{folder}/room.json is not the {name} room')
    for mat in manifest['materials']:
        for key in ('mesh', 'texture'):
            if key in mat and (not (folder / mat[key]).is_file()):
                raise ValueError(f'{name}: missing {mat[key]}')
    return Room(name, folder, manifest)

def _add_visuals(spec: mujoco.MjSpec, prefix: str, folder: Path, materials: list, group: int, albedo: float=1.0, placement: tuple[np.ndarray, np.ndarray] | None=None) -> None:
    rot, pos = placement if placement is not None else (np.eye(3), np.zeros(3))
    textures: dict[str, str] = {}
    for mat in materials:
        name = f"{prefix}{mat['name']}"
        m = spec.add_material(name=name)
        m.rgba = [*(albedo * float(c) for c in mat['rgba'][:3]), float(mat['rgba'][3])]
        m.specular = float(mat['specular'])
        m.shininess = float(mat['shininess'])
        m.reflectance = 0.0
        if 'texture' in mat:
            tex = textures.get(mat['texture'])
            if tex is None:
                tex = textures[mat['texture']] = f"{prefix}tex_{Path(mat['texture']).stem}"
                spec.add_texture(name=tex, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(folder / mat['texture']))
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex
            m.texrepeat = [1.0, 1.0]
            m.texuniform = False
        mesh = spec.add_mesh(name=name, file=str(folder / mat['mesh']))
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, material=name, pos=pos.tolist(), quat=_quat(rot), contype=0, conaffinity=0, density=0, group=group)

def add_rooms(spec: mujoco.MjSpec, names: tuple[str, ...]=ROOM_NAMES, root: Path | None=None) -> tuple[str, ...]:
    added = []
    for name in names:
        try:
            room = load_room(name, root)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warnings.warn(f'room {name!r} not loaded ({exc}); its episodes use the cube-map backdrop', stacklevel=2)
            continue
        prefix = f'{PREFIX}{name}_'
        rot, pos = room.placement
        _add_visuals(spec, prefix, room.root, room.manifest['materials'], HIDDEN_GROUP, ROOM_ALBEDO, (rot, pos))
        light = spec.worldbody.add_light(name=f'{prefix}fill', type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0.6, 0.0, 2.0], dir=list(rot @ room.fill_dir), castshadow=False, diffuse=list(room.fill_diffuse), specular=[0.0, 0.0, 0.0], ambient=[0.0, 0.0, 0.0])
        light.active = False
        added.append(name)
    if added:
        spec.stat.extent = CELL_EXTENT
        spec.stat.center = list(CELL_CENTER)
    return tuple(added)

@functools.lru_cache(maxsize=4)
def exterior_faces(width: int, root: Path | None=None) -> np.ndarray | None:
    path = (root or ROOM_DIR) / SKY_FILE
    if not path.is_file():
        return None
    spec = mujoco.MjSpec()
    spec.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, file=str(path), gridsize=[2, 3], gridlayout='RLUDFB......')
    try:
        m = spec.compile()
    except ValueError as exc:
        warnings.warn(f'exterior cube map not loaded ({exc}); using the workshop backdrop', stacklevel=2)
        return None
    w = int(m.tex_width[0])
    faces = m.tex_data[:6 * w * w * 3].reshape(6, w, w, 3)
    if w != width:
        from PIL import Image
        faces = np.stack([np.asarray(Image.fromarray(f).resize((width, width), Image.BILINEAR)) for f in faces])
    faces = np.ascontiguousarray(faces)
    faces.setflags(write=False)
    return faces

class RoomSwitch:

    def __init__(self, model: mujoco.MjModel) -> None:
        self.geoms: dict[str, np.ndarray] = {}
        self.lights: dict[str, int] = {}
        self.rooms: dict[str, Room] = {}
        for name in ROOM_NAMES:
            prefix = f'{PREFIX}{name}_'
            ids = [g for g in range(model.ngeom) if model.geom(g).name.startswith(prefix)]
            if ids:
                self.geoms[name] = np.array(ids)
                self.lights[name] = model.light(f'{prefix}fill').id
                self.rooms[name] = load_room(name)
        self.shown: str | None = None

    def show(self, model: mujoco.MjModel, name: str | None, light_scale: np.ndarray | None=None) -> bool:
        for room, ids in self.geoms.items():
            model.geom_group[ids] = SHOWN_GROUP if room == name else HIDDEN_GROUP
            lid = self.lights[room]
            model.light_active[lid] = room == name
            if room == name:
                scale = np.ones(3) if light_scale is None else np.asarray(light_scale, float)
                model.light_diffuse[lid] = np.clip(self.rooms[room].fill_diffuse * scale, 0.0, 1.0)
        self.shown = name if name in self.geoms else None
        return self.shown is not None

    def ambient_factor(self) -> float:
        return self.rooms[self.shown].ambient_factor if self.shown else 1.0
