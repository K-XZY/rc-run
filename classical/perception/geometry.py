"""Pinhole cameras in the engine's world frame, and the rigid-transform helpers perception needs.

MuJoCo cameras look along their -z with +y up; OpenCV cameras look along +z with +y down. `Camera` keeps the
OpenCV convention: R (3x3, columns = camera axes in world), t (camera centre in world), K from the vertical
field of view (square pixels, principal point at the image centre, pixel centres at integer coordinates).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

W, H = 640, 360
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def rotvec_to_mat(r) -> np.ndarray:
    r = np.asarray(r, float)
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * kx + (1 - math.cos(th)) * kx @ kx


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def intrinsics(fovy_deg: float, w: int = W, h: int = H) -> np.ndarray:
    f = 0.5 * h / math.tan(math.radians(fovy_deg) / 2)
    return np.array([[f, 0.0, 0.5 * w - 0.5], [0.0, f, 0.5 * h - 0.5], [0.0, 0.0, 1.0]])


@dataclass
class Camera:
    R: np.ndarray        # camera-to-world rotation (OpenCV axes)
    t: np.ndarray        # camera centre, world
    K: np.ndarray
    w: int = W
    h: int = H

    @classmethod
    def from_mujoco(cls, pos, quat_or_mat, fovy: float, w: int = W, h: int = H) -> "Camera":
        m = np.asarray(quat_or_mat, float)
        rot = m.reshape(3, 3) if m.size == 9 else quat_to_mat(m)
        return cls(rot @ _MJ_TO_CV, np.asarray(pos, float).copy(), intrinsics(fovy, w, h), w, h)

    def mujoco_quat(self) -> np.ndarray:
        return mat_to_quat(self.R @ _MJ_TO_CV)

    @property
    def rvec_tvec(self) -> tuple[np.ndarray, np.ndarray]:
        """OpenCV world-to-camera (rvec, tvec)."""
        import cv2
        Rcw = self.R.T
        rvec, _ = cv2.Rodrigues(Rcw)
        return rvec.ravel(), -Rcw @ self.t

    @classmethod
    def from_rvec_tvec(cls, rvec, tvec, K, w: int = W, h: int = H) -> "Camera":
        import cv2
        Rcw, _ = cv2.Rodrigues(np.asarray(rvec, float))
        return cls(Rcw.T, -Rcw.T @ np.asarray(tvec, float).ravel(), K, w, h)

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (N,3) -> pixels (N,2) and depth (N,)."""
        p = (np.asarray(pts, float).reshape(-1, 3) - self.t) @ self.R
        z = p[:, 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        uv = np.stack([self.K[0, 0] * p[:, 0] / zs + self.K[0, 2], self.K[1, 1] * p[:, 1] / zs + self.K[1, 2]], 1)
        return uv, z

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Pixels (N,2) -> unit world directions (N,3)."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        d = np.stack([(uv[:, 0] - self.K[0, 2]) / self.K[0, 0], (uv[:, 1] - self.K[1, 2]) / self.K[1, 1],
                      np.ones(len(uv))], 1) @ self.R.T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def to_plane(self, uv: np.ndarray, z: float | np.ndarray = 0.0) -> np.ndarray:
        """Pixels (N,2) -> world points on the horizontal plane at height z (N,3)."""
        d = self.rays(uv)
        s = (np.asarray(z, float) - self.t[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
        return self.t + s[:, None] * d

    def plane_homography(self, z: float = 0.0) -> np.ndarray:
        """3x3 H: world (x, y, 1) on the plane at height z -> pixel (u, v, 1)."""
        Rcw = self.R.T
        tcw = -Rcw @ self.t
        return self.K @ np.column_stack([Rcw[:, 0], Rcw[:, 1], Rcw[:, 2] * z + tcw])
