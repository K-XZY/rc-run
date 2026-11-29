from __future__ import annotations
import math
import os
from pathlib import Path
import mujoco
from .cell import WRIST_FOVY
from .schema import NUM_JOINTS
DEFAULT = 'ur12e_robotiq_2f140'
REGISTERED = frozenset({DEFAULT})
ASSETS = Path(__file__).resolve().parent / 'assets'
UR12E_XML = ASSETS / 'ur12e' / 'ur12e.xml'
GRIPPER_XML = ASSETS / 'robotiq_2f140' / '2f140.xml'
ARM_JOINTS = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
ARM_BODIES = ('base_link', 'base_link_inertia', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'flange', 'tool0')
ARM_MESH_BODIES = ARM_BODIES[1:8]
FLANGE_BODY = 'flange'
TOOL_BODY = 'tool0'
TOOL_MOUNT = 'tool_mount'
TOOL_MOUNT_YAW = 7 * math.pi / 8
TOOL_MOUNT_QUAT = (math.cos(TOOL_MOUNT_YAW / 2), 0.0, 0.0, math.sin(TOOL_MOUNT_YAW / 2))
GRIPPER_PREFIX = 'gripper/'
GRIPPER_ACTUATOR = 'gripper/fingers_actuator'
GRIPPER_JOINT = 'gripper/right_driver_joint'
GRIPPERFRAME = 'gripperframe'
GRIPPERFRAME_POS = (0.0, 0.0, 0.1)
GRIPPERFRAME_QUAT = (0.7071, 0.0, 0.0, -0.7071)
WRIST_MOUNT_STL = ASSETS / 'wrist_mount' / 'Bracket_G336_M3.stl'
BRACKET_FLANGE_Z_MM = 6.4
GRIPPER_SPACER_M = 0.0244
WRIST_CAMERA = 'wrist'
WRIST_CAMERA_POS = (0.014, 0.1103, 0.0649)
WRIST_CAMERA_XYAXES = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)
WRIST_CAMERA_FOVY = WRIST_FOVY
WRIST_CAMERA_WIDTH = 640
WRIST_CAMERA_HEIGHT = 360
_PLATE_NORMAL = (0.0, -0.38268, 0.92388)
_PLATE_CENTRE = (0.00027, 0.12209, 0.04292 - BRACKET_FLANGE_Z_MM / 1000)
CAMERA_HOUSING_HALF = (0.04475, 0.0125, 0.01535)
CAMERA_HOUSING_POS = tuple((c + n * CAMERA_HOUSING_HALF[2] for c, n in zip(_PLATE_CENTRE, _PLATE_NORMAL)))
CAMERA_HOUSING_QUAT = (0.9807853, 0.1950903, 0.0, 0.0)
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
assert len(HOME_Q) == NUM_JOINTS
CUP_R = (0.75, 0.92)
TARGET_R = (0.75, 0.92)
TOP_CAMERA_POS = (0.85, 0.0, 1.25)
TOP_CAMERA_XYAXES = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0)
TOP_CAMERA_FOVY = 55.0
ARM_KP = (2000.0, 2000.0, 2000.0, 500.0, 500.0, 500.0)
ARM_KV = (237.0, 232.0, 105.0, 13.0, 11.0, 10.0)
assert len(ARM_KP) == NUM_JOINTS and len(ARM_KV) == NUM_JOINTS
PHYSICS_DT = 0.005
SERVOJ_LOOKAHEAD = 0.1

def resolve(name: str | None=None) -> str:
    raw = (name if name is not None else os.environ.get('RC_EMBODIMENT', '')).strip() or DEFAULT
    if raw not in REGISTERED:
        raise ValueError(f"unknown RC_EMBODIMENT={raw!r}; registered: {', '.join(sorted(REGISTERED))}")
    os.environ['RC_EMBODIMENT'] = raw
    return raw

def robot_spec(*, legacy_cup_visuals: bool=False) -> mujoco.MjSpec:
    resolve()
    spec = mujoco.MjSpec.from_file(str(UR12E_XML))
    if legacy_cup_visuals:
        _use_legacy_cup_visuals(spec)
    gripper = mujoco.MjSpec.from_file(str(GRIPPER_XML))
    spacer = float(os.environ.get('RC_GRIPPER_SPACER_M', str(GRIPPER_SPACER_M)))
    if not 0 <= spacer <= 0.2:
        raise ValueError('RC_GRIPPER_SPACER_M must be between 0 and 0.2')
    mount = spec.body(TOOL_BODY).add_frame(name=TOOL_MOUNT, quat=list(TOOL_MOUNT_QUAT))
    if spacer > 0:
        mount.add_geom(name='spacer_collision', type=int(mujoco.mjtGeom.mjGEOM_CYLINDER), pos=[0, 0, spacer / 2], size=[0.0315, spacer / 2, 0], **_MOUNT_COLLISION)
    frame = mount.add_frame(name='gripper_mount', pos=[0, 0, spacer])
    spec.option.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    spec.option.impratio = 10
    spec.attach(gripper, prefix=GRIPPER_PREFIX, frame=frame)
    spec.body(f'{GRIPPER_PREFIX}base_mount').add_site(name=GRIPPERFRAME, pos=list(GRIPPERFRAME_POS), quat=list(GRIPPERFRAME_QUAT))
    _add_wrist_mount(spec, mount)
    spec.option.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    spec.option.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    spec.option.impratio = 10
    spec.option.timestep = PHYSICS_DT
    _apply_cabinet(spec)
    _apply_arm_collisions(spec)
    return spec
_MOUNT_COLLISION = dict(contype=1, conaffinity=1, condim=3, density=0, group=3, friction=[0.5, 0.005, 0.0001])

def _add_wrist_mount(spec: mujoco.MjSpec, mount: mujoco.MjsFrame) -> None:
    spec.add_mesh(name='wrist_mount', file=str(WRIST_MOUNT_STL), scale=[0.001, 0.001, 0.001])
    mount.add_geom(name='wrist_mount_visual', type=int(mujoco.mjtGeom.mjGEOM_MESH), meshname='wrist_mount', pos=[0, 0, -BRACKET_FLANGE_Z_MM / 1000], rgba=[0.15, 0.15, 0.17, 1.0], contype=0, conaffinity=0, density=0, group=1)
    mount.add_geom(name='wrist_camera_visual', type=int(mujoco.mjtGeom.mjGEOM_BOX), pos=list(CAMERA_HOUSING_POS), quat=list(CAMERA_HOUSING_QUAT), size=list(CAMERA_HOUSING_HALF), rgba=[0.08, 0.08, 0.09, 1.0], contype=0, conaffinity=0, density=0, group=1)
    mount.add_geom(name='wrist_mount_puck_collision', type=int(mujoco.mjtGeom.mjGEOM_CYLINDER), pos=[0, 0, 0.0058], size=[0.045, 0.0122, 0], **_MOUNT_COLLISION)
    mount.add_geom(name='wrist_mount_tube_collision', type=int(mujoco.mjtGeom.mjGEOM_CYLINDER), fromto=[0, 0.045, 0.0056, 0, 0.113, 0.0056], size=[0.011, 0, 0], **_MOUNT_COLLISION)
    mount.add_geom(name='wrist_mount_plate_collision', type=int(mujoco.mjtGeom.mjGEOM_BOX), pos=[0, 0.12465, 0.0136], size=[0.045, 0.01175, 0.019], **_MOUNT_COLLISION)
    mount.add_geom(name='wrist_camera_collision', type=int(mujoco.mjtGeom.mjGEOM_BOX), pos=list(CAMERA_HOUSING_POS), quat=list(CAMERA_HOUSING_QUAT), size=list(CAMERA_HOUSING_HALF), **_MOUNT_COLLISION)
    mount.add_camera(name=WRIST_CAMERA, pos=list(WRIST_CAMERA_POS), xyaxes=list(WRIST_CAMERA_XYAXES), fovy=WRIST_CAMERA_FOVY)
    for other in (*ARM_BODIES[:6], *(b.name for b in spec.bodies if b.name.startswith(GRIPPER_PREFIX))):
        spec.add_exclude(bodyname1=TOOL_BODY, bodyname2=other)

def _use_legacy_cup_visuals(spec: mujoco.MjSpec) -> None:
    for body_name in ARM_MESH_BODIES:
        body = spec.body(body_name)
        geoms = list(body.geoms)
        shell = next((geom for geom in geoms if geom.group == 3 and geom.meshname))
        visuals = [geom for geom in geoms if geom.group == 1 and geom.meshname]
        first, *remaining = visuals
        first.meshname = shell.meshname
        first.rgba = [0.5, 0.5, 0.5, 1.0]
        for geom in remaining:
            spec.delete(geom)
        shell.group = 0
    for mesh in list(spec.meshes):
        if '_visual_' in mesh.name:
            spec.delete(mesh)

def _apply_cabinet(spec: mujoco.MjSpec) -> None:
    for name in ARM_BODIES:
        spec.body(name).gravcomp = 1.0
    gains = dict(zip(ARM_JOINTS, zip(ARM_KP, ARM_KV)))
    for joint in spec.joints:
        if joint.name in gains:
            joint.damping = [0.0, 0.0, 0.0]
            joint.armature = 0.1
    for act in spec.actuators:
        pair = gains.get(act.target)
        if pair is None:
            continue
        kp, kv = pair
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -kv

def _apply_arm_collisions(spec: mujoco.MjSpec) -> None:
    for body_name in ARM_MESH_BODIES:
        for geom in spec.body(body_name).geoms:
            geom.contype = 0
            geom.conaffinity = 0
            geom.density = 0
    capsule = dict(type=int(mujoco.mjtGeom.mjGEOM_CAPSULE), contype=1, conaffinity=1, condim=3, density=0, group=3, friction=[0.5, 0.005, 0.0001])
    spec.body('shoulder_link').add_geom(name='shoulder_collision', pos=[0.0, 0.0, 0.0], size=[0.078, 0.07, 0.0], **capsule)
    spec.body('upper_arm_link').add_geom(name='upper_arm_joint_collision', pos=[0.0, 0.0, 0.08], size=[0.075, 0.07, 0.0], **capsule)
    spec.body('upper_arm_link').add_geom(name='upper_arm_collision', fromto=[-0.08, 0.0, 0.1762, -0.54, 0.0, 0.1762], size=[0.065, 0.0, 0.0], **capsule)
    spec.body('forearm_link').add_geom(name='forearm_collision', fromto=[-0.08, 0.0, 0.04, -0.48, 0.0, 0.04], size=[0.048, 0.0, 0.0], **capsule)
    spec.body('wrist_1_link').add_geom(name='wrist_1_collision', fromto=[0.0, -0.02, 0.0, 0.0, -0.1, 0.0], size=[0.045, 0.0, 0.0], **capsule)
    spec.body('wrist_2_link').add_geom(name='wrist_2_collision', fromto=[0.0, 0.02, 0.0, 0.0, 0.08, 0.0], size=[0.042, 0.0, 0.0], **capsule)
    spec.body('wrist_3_link').add_geom(name='wrist_3_collision', type=int(mujoco.mjtGeom.mjGEOM_CYLINDER), pos=[0, 0, -0.025], size=[0.045, 0.025, 0], contype=1, conaffinity=1, condim=3, density=0, group=3, friction=[0.5, 0.005, 0.0001])
