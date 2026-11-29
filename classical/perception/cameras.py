from __future__ import annotations
import functools
import numpy as np
from .geometry import Camera
HOME_Q = np.array((-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307))
SIDE_FOVY = 54.9
WRIST_FOVY = 61.1
WRIST_AT_HOME = ((0.6363928092041418, -0.053673381879619314, 0.6500340861640155), (0.6883285959716677, -0.14054922608807463, 0.14088429707373076, -0.6975681141306247))
SIDE_NOMINAL = {'left': ((1.0258, 0.3027, 0.1913), (0.3453228387255268, 0.307744396080599, 0.5928940623293938, 0.6591829447050948)), 'right': ((1.1212, -0.1976, 0.5601), (0.7783849324278586, 0.332432477780797, 0.22906076725923047, 0.4807667933503838))}

def side_nominal(name: str) -> Camera:
    pos, quat = SIDE_NOMINAL[name]
    return Camera.from_mujoco(pos, quat, SIDE_FOVY)

@functools.lru_cache(maxsize=1)
def _fk_model():
    try:
        import mujoco
        from rc_engine.embodiment import robot_spec
    except Exception:
        return None
    spec = robot_spec()
    model = spec.compile()
    return (model, mujoco.MjData(model), model.camera('wrist').id)

def palm_pose(q) -> tuple[np.ndarray, np.ndarray]:
    fk = _fk_model()
    if fk is None:
        raise RuntimeError('palm FK needs rc_engine (robot_spec) importable')
    import mujoco
    model, data, _cam = fk
    data.qpos[:] = 0.0
    data.qpos[:6] = np.asarray(q, float)
    mujoco.mj_kinematics(model, data)
    sid = model.site('gripperframe').id
    base_z = 0.187 - float(data.xpos[model.body('base_link').id][2])
    pos = data.site_xpos[sid].copy()
    pos[2] += base_z
    return (pos, data.site_xmat[sid].reshape(3, 3).copy())

def wrist_camera(q=None) -> Camera:
    if q is None or np.allclose(np.asarray(q, float), HOME_Q, atol=0.002):
        return Camera.from_mujoco(*WRIST_AT_HOME, WRIST_FOVY)
    fk = _fk_model()
    if fk is None:
        raise RuntimeError('wrist camera FK needs rc_engine (robot_spec) importable')
    import mujoco
    model, data, cam = fk
    data.qpos[:] = 0.0
    data.qpos[:6] = np.asarray(q, float)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    base_z = 0.0
    try:
        bid = model.body('base_link').id
        base_z = 0.187 - float(data.xpos[bid][2])
    except Exception:
        pass
    pos = data.cam_xpos[cam].copy()
    pos[2] += base_z
    return Camera.from_mujoco(pos, data.cam_xmat[cam].reshape(3, 3), WRIST_FOVY)
