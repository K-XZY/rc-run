"""Goal-view check: does a TaskSpec explain what changes between the step-0 views and the goal views?

The engine renders each episode's goal views from the episode's own start (same fixture pose, cameras,
lighting, clutter, every non-goal part where it lies) with only the goal parts moved into their seats and the
arm parked. So `|goal - current|` is non-zero almost only where a goal part left its start spot and where it
arrived. A spec predicts both: its goal parts' start regions should change, every other part's should not; its
goal seats should fill, the other seats should stay empty.

    ev = observe(scene, views, goal_views)          # evidence, independent of any parse
    chk = score(spec, scene, ev)                    # how well one parse explains it, in [0, 1]
    best = rank([spec_a, spec_b], scene, views, goal_views)[0]
    alt = repair(spec, scene, ev)                   # a one-edit change that explains the views better, or None

Views: {camera: HxWx3 uint8 RGB} for "wrist", "left", "right" (the /act envelope's `images` and `goal`).
Cameras: anything with `.project(pts) -> (uv, depth)`, `.w`, `.h` (perception's Camera works); by default the
wrist camera at home and the side cameras at their nominal poses, or `scene.cameras[name] = (pos, quat)`.
Pure numpy; no engine.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

try:
    from .kit_tables import PARTS, SEATS
    from .spec import GoalSpec, PartEstimate, PartRef, SceneEstimate, TaskSpec
except ImportError:  # run from classical/
    from kit_tables import PARTS, SEATS  # type: ignore
    from spec import GoalSpec, PartEstimate, PartRef, SceneEstimate, TaskSpec  # type: ignore

W, H = 640, 360
MM = 0.001
BLOCK_TOP = 0.115     # fixture_v3 block top_z, fixture origin on the table (z = 0)
TRAY_FLOOR = 0.004
# Policy cameras in the contestant pack (MuJoCo pos, quat wxyz, fovy): wrist at HOME, side tripods nominal.
WRIST_AT_HOME = ((0.6363928092041418, -0.053673381879619314, 0.6500340861640155),
                 (0.6883285959716677, -0.14054922608807463, 0.14088429707373076, -0.6975681141306247), 61.1)
SIDE_NOMINAL = {
    "left": ((1.0258, 0.3027, 0.1913), (0.3453228387255268, 0.307744396080599, 0.5928940623293938, 0.6591829447050948), 54.9),
    "right": ((1.1212, -0.1976, 0.5601), (0.7783849324278586, 0.332432477780797, 0.22906076725923047, 0.4807667933503838), 54.9),
}
DIFF_THR = 28          # max-channel |goal - current| that counts as a change (JPEG noise stays below ~15)


# ============================================================================ cameras
def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class PinholeCamera:
    """Same convention as perception.geometry.Camera (OpenCV axes; MuJoCo cameras look along -z)."""

    def __init__(self, pos, quat, fovy: float, w: int = W, h: int = H):
        self.R = quat_to_mat(quat) @ np.diag([1.0, -1.0, -1.0])
        self.t = np.asarray(pos, float)
        f = 0.5 * h / math.tan(math.radians(fovy) / 2)
        self.K = np.array([[f, 0, 0.5 * w - 0.5], [0, f, 0.5 * h - 0.5], [0, 0, 1.0]])
        self.w, self.h = w, h

    def rays(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        d = np.stack([(uv[:, 0] - self.K[0, 2]) / self.K[0, 0], (uv[:, 1] - self.K[1, 2]) / self.K[1, 1],
                      np.ones(len(uv))], 1) @ self.R.T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def project(self, pts):
        p = (np.asarray(pts, float).reshape(-1, 3) - self.t) @ self.R
        z = p[:, 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        return np.stack([self.K[0, 0] * p[:, 0] / zs + self.K[0, 2], self.K[1, 1] * p[:, 1] / zs + self.K[1, 2]], 1), z


def default_cameras(scene: SceneEstimate | None = None) -> dict:
    cams = {"wrist": PinholeCamera(*WRIST_AT_HOME)}
    for name, (pos, quat, fovy) in SIDE_NOMINAL.items():
        ref = (scene.cameras or {}).get(name) if scene is not None else None
        if ref is not None and hasattr(ref, "project"):
            cams[name] = ref
        elif ref is not None:
            cams[name] = PinholeCamera(ref[0], ref[1], fovy)
        else:
            cams[name] = PinholeCamera(pos, quat, fovy)
    return cams


# ============================================================================ geometry
def _cyl(center, axis, radius, half, n_ang=20, n_len=6, n_rad=3) -> np.ndarray:
    """Points filling a cylinder (centre, unit axis, radius, half length)."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    a = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, a)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    th = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    out = []
    for s in np.linspace(-half, half, n_len):
        for r in np.linspace(radius / n_rad, radius, n_rad):
            out.append(center + s * axis + r * (np.outer(np.cos(th), u) + np.outer(np.sin(th), v)))
        out.append((center + s * axis)[None])
    return np.concatenate(out, 0)


def part_points(pid: str, pos, quat) -> np.ndarray:
    """World points over a kit part at body pose (pos, quat wxyz), from the engine's collider layout."""
    p = PARTS[pid]
    R = quat_to_mat(quat)
    pos = np.asarray(pos, float)
    if p["kind"] == "bolt":
        ax = R[:, 0]
        head = _cyl(pos + ax * p["L"] * MM / 2, ax, p["af"] * MM / math.sqrt(3), p["head"] * MM / 2)
        shank = _cyl(pos - ax * p["head"] * MM / 2, ax, p["d"] * MM / 2, p["L"] * MM / 2, n_len=10)
        return np.concatenate([head, shank], 0)
    if p["kind"] == "nut":
        return _cyl(pos, R[:, 2], p["af"] * MM / math.sqrt(3), p["t"] * MM / 2)
    return _cyl(pos, R[:, 2], p["od"] * MM / 2, max(p["t"], 3.0) * MM / 2, n_ang=28)


def _fix_to_world(fx, fy, yaw, lx, ly):
    c, s = math.cos(yaw), math.sin(yaw)
    return fx + c * lx - s * ly, fy + s * lx + c * ly


def stand_band(bolt: str) -> tuple[float, float]:
    """Heights in the tray that this bolt reaches only when it stands on its head."""
    p = PARTS[bolt]
    lying = 1.155 * p["af"] * MM          # head corner to corner
    standing = (p["L"] + p["head"]) * MM
    return 1.2 * lying, 0.92 * standing


def tray_band(fixture_xy, fixture_yaw: float, z0: float, z1: float) -> np.ndarray:
    """Points filling the tray's inner rectangle between heights z0 and z1."""
    s = SEATS["tray"]
    cx, cy = s["xy"]
    hx, hy = s["half"]
    lx = np.linspace(cx - hx + 6, cx + hx - 6, 12) * MM
    ly = np.linspace(cy - hy + 6, cy + hy - 6, 24) * MM
    return np.array([(*_fix_to_world(float(fixture_xy[0]), float(fixture_xy[1]), fixture_yaw, a, b), z)
                     for a in lx for b in ly for z in np.linspace(z0, z1, 5)])


def seat_points(sid: str, fixture_xy, fixture_yaw: float) -> np.ndarray:
    """World points over the volume a part occupies when seated in `sid`."""
    s = SEATS[sid]
    fx, fy = float(fixture_xy[0]), float(fixture_xy[1])
    if sid == "tray":
        cx, cy = s["xy"]
        hx, hy = s["half"]
        lx = np.linspace(cx - hx + 6, cx + hx - 6, 12) * MM
        ly = np.linspace(cy - hy + 6, cy + hy - 6, 24) * MM
        zs = np.linspace(TRAY_FLOOR, 0.03, 4)
        pts = [(*_fix_to_world(fx, fy, fixture_yaw, a, b), z) for a in lx for b in ly for z in zs]
        return np.array(pts)
    x, y = _fix_to_world(fx, fy, fixture_yaw, s["xy"][0] * MM, s["xy"][1] * MM)
    if s["kind"] == "hole":
        r = (0.5 * s["size"] + 0.5 * s["chamfer"]) * MM
        return _cyl(np.array([x, y, BLOCK_TOP + 0.007]), (0, 0, 1), r, 0.007)
    r = s["size"] * MM / math.sqrt(3) * 0.85
    return _cyl(np.array([x, y, BLOCK_TOP + 0.004]), (0, 0, 1), r, 0.006)


def region(cam, pts: np.ndarray, dilate: int = 3, min_px: int = 25) -> np.ndarray | None:
    """Pixel mask covered by the projected points (filled by splatting, then dilated); None if mostly out of view."""
    uv, z = cam.project(pts)
    ok = z > 0.02
    uv = np.round(uv[ok]).astype(int)
    inb = (uv[:, 0] >= 0) & (uv[:, 0] < cam.w) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.h)
    if inb.sum() < 0.5 * len(uv) or not inb.any():
        return None
    m = np.zeros((cam.h, cam.w), bool)
    m[uv[inb, 1], uv[inb, 0]] = True
    # close the splats into a solid silhouette, then grow by `dilate`
    m = _dilate(m, 2)
    m = _erode(m, 1)
    m = _dilate(m, dilate)
    return m if m.sum() >= min_px else None


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    """Disc dilation, computed on the bounding box of the mask only."""
    if r <= 0 or not m.any():
        return m.copy()
    rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    y0, y1 = max(0, rows[0] - r), min(m.shape[0], rows[-1] + r + 1)
    x0, x1 = max(0, cols[0] - r), min(m.shape[1], cols[-1] + r + 1)
    c = m[y0:y1, x0:x1]
    pad = np.zeros((c.shape[0] + 2 * r, c.shape[1] + 2 * r), bool)
    pad[r:r + c.shape[0], r:r + c.shape[1]] = c
    acc = np.zeros_like(c)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                acc |= pad[r + dy:r + dy + c.shape[0], r + dx:r + dx + c.shape[1]]
    out = m.copy()
    out[y0:y1, x0:x1] = acc
    return out


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    """Disc erosion on the mask's bounding box (pixels outside the box are background)."""
    if r <= 0 or not m.any():
        return m.copy()
    rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    c = m[y0:y1, x0:x1]
    pad = np.zeros((c.shape[0] + 2 * r, c.shape[1] + 2 * r), bool)
    pad[r:r + c.shape[0], r:r + c.shape[1]] = c
    acc = np.ones_like(c)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                acc &= pad[r + dy:r + dy + c.shape[0], r + dx:r + dx + c.shape[1]]
    out = np.zeros_like(m)
    out[y0:y1, x0:x1] = acc
    return out


def _shift(m: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(m)
    h, w = m.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = m[ys, xs]
    return out


def align(cm: np.ndarray, union: np.ndarray, max_shift: int = 16) -> tuple[int, int]:
    """The (dy, dx) that best lays the change mask onto the predicted regions (camera / fixture pose error).
    Coarse grid, then a fine search around the best; (0, 0) unless a shift explains clearly more change."""
    if cm.sum() < 30:
        return 0, 0
    def gain(dy, dx):
        return int((_shift(cm, -dy, -dx) & union).sum())
    base = gain(0, 0)
    best, bv = (0, 0), base
    for dy in range(-max_shift, max_shift + 1, 4):
        for dx in range(-max_shift, max_shift + 1, 4):
            v = gain(dy, dx)
            if v > bv:
                best, bv = (dy, dx), v
    cy, cx = best
    for dy in range(cy - 3, cy + 4):
        for dx in range(cx - 3, cx + 4):
            v = gain(dy, dx)
            if v > bv:
                best, bv = (dy, dx), v
    return best if bv > 1.15 * base + 30 else (0, 0)


def _components(m: np.ndarray, min_px: int) -> list[np.ndarray]:
    """Connected components (8-neighbour) of a bool mask, as (N, 2) pixel arrays (row, col)."""
    try:
        from scipy import ndimage
        lab, n = ndimage.label(m, structure=np.ones((3, 3)))
        return [np.argwhere(lab == k) for k in range(1, n + 1) if (lab == k).sum() >= min_px]
    except ImportError:
        pass
    seen = np.zeros_like(m)
    out = []
    for y, x in np.argwhere(m):
        if seen[y, x]:
            continue
        stack, comp = [(y, x)], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            comp.append((cy, cx))
            for ny in (cy - 1, cy, cy + 1):
                for nx in (cx - 1, cx, cx + 1):
                    if 0 <= ny < m.shape[0] and 0 <= nx < m.shape[1] and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        if len(comp) >= min_px:
            out.append(np.array(comp))
    return out


def _table_blobs(cam, loose: np.ndarray, min_px: int = 40) -> list:
    """Changed pixels no seen part or seat explains, grouped, placed on the table (z = 1 cm): where a part the
    perception missed started."""
    out = []
    for px in _components(loose, min_px):
        d = cam.rays(px[:, ::-1].astype(float))
        ok = d[:, 2] < -1e-6
        if ok.sum() < min_px // 2:
            continue
        s = (0.01 - cam.t[2]) / d[ok, 2]
        pts = cam.t[:2] + s[:, None] * d[ok, :2]
        xy = pts.mean(0)
        cov = np.cov((pts - xy).T)
        w, v = np.linalg.eigh(cov)
        major = v[:, 1]
        a = (pts - xy) @ major
        b = (pts - xy) @ v[:, 0]
        ext = (float(np.percentile(a, 97) - np.percentile(a, 3)), float(np.percentile(b, 97) - np.percentile(b, 3)))
        out.append((np.array(xy), int(len(px)), float(math.atan2(major[1], major[0])), ext))
    out.sort(key=lambda b: -b[1])
    return out


def change_mask(cur: np.ndarray, goal: np.ndarray, thr: int = DIFF_THR) -> np.ndarray:
    d = np.abs(cur.astype(np.int16) - goal.astype(np.int16)).max(-1) > thr
    # drop isolated pixels: keep a change with at least 2 changed 4-neighbours
    nb = (np.roll(d, 1, 0).astype(np.int8) + np.roll(d, -1, 0) + np.roll(d, 1, 1) + np.roll(d, -1, 1))
    return d & (nb >= 2)


# ============================================================================ evidence
@dataclass
class Evidence:
    moved: list[float]                  # per scene part: how much its start spot changed, 0..1 (nan: unseen)
    filled: dict[str, float]            # per hole / pocket: how much its mouth changed, 0..1
    tray_px: float                      # changed pixels inside the tray (median over views)
    tray_part_px: dict[int, float]      # per scene part: its own projected size at the tray, px (for tray counts)
    unexplained: float                  # changed pixels outside every part / seat region, fraction of all changes
    views: list[str] = field(default_factory=list)
    shifts: dict = field(default_factory=dict)   # per view (dy, dx) applied to the change mask
    blobs: list = field(default_factory=list)   # unexplained change: [(world xy, px, yaw, extents, view)]
    tray_high_px: dict = field(default_factory=dict)  # per bolt: changed px in the tray where only a standing bolt
                                                      # reaches (side views, max)


def _median(xs: list[float]) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.median(xs)) if xs else float("nan")


def observe(scene: SceneEstimate, views: dict, goal_views: dict, cameras: dict | None = None,
            thr: int = DIFF_THR) -> Evidence:
    cams = cameras or default_cameras(scene)
    names = [c for c in ("wrist", "left", "right") if c in views and c in goal_views and c in cams]
    fxy, fyaw = scene.fixture_xy, float(scene.fixture_yaw)
    shifts = {}
    blobs: list = []
    moved_v = [[] for _ in scene.parts]
    filled_v = {s: [] for s in SEATS if s != "tray"}
    tray_v, tray_part = [], {i: [] for i in range(len(scene.parts))}
    high_v: dict[int, list[float]] = {}
    unexpl = []
    tray_c = np.array([*_fix_to_world(fxy[0], fxy[1], fyaw, SEATS["tray"]["xy"][0] * MM, SEATS["tray"]["xy"][1] * MM)])
    for c in names:
        cam = cams[c]
        cm = change_mask(np.asarray(views[c]), np.asarray(goal_views[c]), thr)
        part_pts = [part_points(p.part, p.pos, p.quat) for p in scene.parts]
        part_reg = [region(cam, pts) for pts in part_pts]
        seat_reg = {s: region(cam, seat_points(s, fxy, fyaw), dilate=2) for s in filled_v}
        tray_reg = region(cam, seat_points("tray", fxy, fyaw), dilate=3)
        union = np.zeros_like(cm)
        tall = region(cam, tray_band(fxy, fyaw, 0.0, 0.125), dilate=2)  # a bolt may stand in the tray
        for r in [*part_reg, *seat_reg.values(), tray_reg, tall]:
            if r is not None:
                union |= r
        # the wrist camera at home is exact (forward kinematics); only the tripod cameras jitter
        dy, dx = (0, 0) if c == "wrist" and cameras is None else align(cm, union)
        shifts[c] = (dy, dx)
        if dy or dx:
            cm = _shift(cm, -dy, -dx)
        covered = np.zeros_like(cm)
        others = np.zeros_like(cm)   # hole / pocket mouths and part start spots: not tray evidence
        filled_mouths = np.zeros_like(cm)  # mouths that changed: what is seated there is not in the tray
        for i, p in enumerate(scene.parts):
            pts = part_pts[i]
            r = part_reg[i]
            if r is None:
                continue
            covered |= r
            others |= r
            sil = region(cam, pts, dilate=0, min_px=1)
            ratio = (sil.sum() / r.sum()) if sil is not None else 0.5
            moved_v[i].append(min(1.0, cm[r].mean() / max(0.25, 0.8 * ratio)))
            # the same part lying at the tray centre: how many pixels it would add to the tray
            at_tray = pts - np.array([p.pos[0], p.pos[1], 0.0]) + np.array([tray_c[0], tray_c[1], TRAY_FLOOR])
            rt = region(cam, at_tray, dilate=0, min_px=1)
            if rt is not None:
                tray_part[i].append(float(rt.sum()))
        for s in filled_v:
            r = seat_reg[s]
            if r is None:
                continue
            covered |= r
            others |= _dilate(r, 3)
            f = min(1.0, cm[r].mean() / 0.45)
            filled_v[s].append(f)
            if f > 0.3:
                filled_mouths |= _dilate(r, 6)
                x, y = _fix_to_world(fxy[0], fxy[1], fyaw, SEATS[s]["xy"][0] * MM, SEATS[s]["xy"][1] * MM)
                spill = region(cam, _cyl(np.array([x, y, BLOCK_TOP + 0.01]), (0, 0, 1), 0.034, 0.012), dilate=3)
                if spill is not None:
                    others |= spill
                    filled_mouths |= spill
        rt = tray_reg
        if rt is not None:
            covered |= rt
            tray_v.append(float((cm & rt & ~others).sum()))
        if c != "wrist":
            # a bolt standing on its head in the tray reaches L + head up; lying, its head corner is the top
            parts_only = np.zeros_like(cm)
            for r in part_reg:
                if r is not None:
                    parts_only |= r
            for i, p in enumerate(scene.parts):
                if PARTS[p.part]["kind"] != "bolt":
                    continue
                z0, z1 = stand_band(p.part)
                hi = region(cam, tray_band(fxy, fyaw, z0, z1), dilate=1)
                lo = region(cam, tray_band(fxy, fyaw, 0.0, z0 - 0.004), dilate=3)
                if hi is not None:
                    band = hi & ~(lo if lo is not None else np.zeros_like(hi)) & ~parts_only & ~filled_mouths
                    high_v.setdefault(i, []).append(float((cm & band).sum()))
        n = cm.sum()
        loose = cm & ~_dilate(covered, 4)
        unexpl.append(float(loose.sum() / n) if n > 50 else 0.0)
        if hasattr(cam, "rays"):
            blobs += [(*b, c) for b in _table_blobs(cam, loose)]
    return Evidence(moved=[_median(v) for v in moved_v], filled={s: _median(v) for s, v in filled_v.items()},
                    tray_px=_median(tray_v) if tray_v else float("nan"),
                    tray_part_px={i: _median(v) for i, v in tray_part.items()},
                    unexplained=_median(unexpl) if unexpl else 0.0, views=names, shifts=shifts,
                    tray_high_px={i: max(v) for i, v in high_v.items()}, blobs=blobs)


# ============================================================================ scoring
@dataclass
class Check:
    score: float                 # mean agreement over the parts and seats, 0..1
    worst: float                 # the lowest single agreement
    disagreements: list[str]
    terms: dict = field(default_factory=dict)


def _instance(spec: TaskSpec, scene: SceneEstimate, pid: str) -> int:
    for r in spec.parts:
        if r.id == pid:
            if 0 <= r.instance < len(scene.parts):
                return r.instance
            pid = r.part
            break
    hits = [i for i, p in enumerate(scene.parts) if p.part == pid]
    return hits[0] if hits else -1


def score(spec: TaskSpec, scene: SceneEstimate, ev: Evidence) -> Check:
    terms: dict[str, float] = {}
    bad: list[str] = []
    goal_inst, base_inst = set(), set()
    seats_used: dict[str, int] = {}
    tray_parts = []
    for g in spec.goals:
        i = _instance(spec, scene, g.part)
        if i >= 0:
            goal_inst.add(i)
        if g.seat == "tray":
            tray_parts.append(i)
        elif g.seat:
            seats_used[g.seat] = seats_used.get(g.seat, 0) + 1
        if g.on and not g.seat:  # a washer onto a standing bolt: the bolt stays, its spot changes
            b = _instance(spec, scene, g.on)
            if b >= 0:
                base_inst.add(b)
    for i, p in enumerate(scene.parts):
        m = ev.moved[i]
        if math.isnan(m):
            continue
        if i in base_inst:
            terms[f"base {p.part}#{i}"] = min(1.0, m / 0.3)
        elif i in goal_inst:
            terms[f"moves {p.part}#{i}"] = m
        else:
            terms[f"stays {p.part}#{i}"] = 1.0 - m
    for s, f in ev.filled.items():
        if math.isnan(f):
            continue
        terms[(f"fills {s}" if s in seats_used else f"empty {s}")] = f if s in seats_used else 1.0 - f
    if not math.isnan(ev.tray_px):
        sizes = [ev.tray_part_px.get(i, float("nan")) for i in tray_parts if i >= 0]
        sizes = [x for x in sizes if not math.isnan(x)]
        small = min((v for v in ev.tray_part_px.values() if not math.isnan(v)), default=60.0)
        if tray_parts:
            want = sum(sizes) if sizes else 60.0 * len(tray_parts)
            terms["fills tray"] = float(min(1.0, ev.tray_px / (0.5 * want)))
        else:
            terms["empty tray"] = float(max(0.0, 1.0 - ev.tray_px / max(30.0, 0.5 * small)))
    # standing vs lying in the tray: changes where only a standing bolt reaches (weak for the short M16)
    for g in spec.goals:
        if g.seat != "tray" or PARTS.get(g.part, {}).get("kind") != "bolt":
            continue
        i = _instance(spec, scene, g.part)
        hp = ev.tray_high_px.get(i)
        if hp is None:
            continue
        tall = (PARTS[g.part]["L"] + PARTS[g.part]["head"]) >= 80
        if g.pose == "standing":
            if hp >= 15:
                terms[f"stands {g.part}"] = 1.0
            elif tall:
                terms[f"stands {g.part}"] = hp / 15.0
        else:
            terms[f"lies {g.part}"] = 1.0 - min(1.0, hp / 15.0)
    for s_, n in seats_used.items():
        if n > 1:
            on_stack = [g for g in spec.goals if g.seat == s_]
            ok = n == 2 and any(g.on and PARTS.get(g.part, {}).get("kind") == "bolt" for g in on_stack)
            if not ok:
                terms[f"one part in {s_}"] = 0.0
    for k, v in terms.items():
        if v < 0.5:
            bad.append(f"{k}: {v:.2f}")
    vals = list(terms.values()) or [0.0]
    sc = float(np.mean(vals))
    if ev.unexplained > 0.25:
        bad.append(f"{ev.unexplained:.0%} of the change is outside every part and seat region")
    return Check(score=round(sc, 4), worst=round(float(min(vals)), 4), disagreements=bad, terms=terms)


def verify(spec: TaskSpec, scene: SceneEstimate, views: dict, goal_views: dict, cameras: dict | None = None) -> Check:
    return score(spec, scene, observe(scene, views, goal_views, cameras))


def rank(specs: list[TaskSpec], scene: SceneEstimate, views: dict, goal_views: dict,
         cameras: dict | None = None) -> list[tuple[Check, TaskSpec]]:
    """Candidate parses, best explained first (ties keep the given order, so put the parser's pick first)."""
    ev = observe(scene, views, goal_views, cameras)
    scored = [(score(s, scene, ev), k, s) for k, s in enumerate(specs)]
    scored.sort(key=lambda x: (-x[0].score, x[1]))
    return [(c, s) for c, _, s in scored]


# ============================================================================ repair
def _fits(pid: str, seat: str) -> bool:
    if seat == "tray":
        return True
    s = SEATS[seat]
    k = PARTS[pid]["kind"]
    if s["kind"] == "hole" and k == "washer":
        return PARTS[pid]["od"] > s["size"] + 2 * s["chamfer"]
    return s.get("part") == pid


def _with_goal(spec: TaskSpec, k: int, scene: SceneEstimate, part_inst: int | None = None,
               seat: str | None = None) -> TaskSpec:
    from copy import deepcopy
    new = deepcopy(spec)
    g = new.goals[k]
    if part_inst is not None:
        pid = scene.parts[part_inst].part
        old = g.part
        g.part = pid
        if all(r.id != pid for r in new.parts):
            new.parts.append(PartRef(id=pid, part=pid, instance=part_inst))
        for o in new.goals:
            if o.on == old and PARTS[old]["kind"] == "washer":
                o.on = pid
        new.decoys = [d for d in new.decoys if d != pid]
    if seat is not None:
        g.seat = seat
        if seat == "tray" or SEATS[seat]["kind"] == "pocket":
            g.on = "" if PARTS[g.part]["kind"] != "washer" else g.on
        if g.pose and seat != "tray":
            g.pose = ""
    return new


def candidates(spec: TaskSpec, scene: SceneEstimate) -> list[tuple[str, TaskSpec]]:
    """One-edit alternatives: another perceived part of the same kind for a goal, or another seat it fits."""
    out = []
    used = {_instance(spec, scene, g.part) for g in spec.goals}
    for k, g in enumerate(spec.goals):
        kind = PARTS[g.part]["kind"] if g.part in PARTS else ""
        for i, p in enumerate(scene.parts):
            if i in used or PARTS[p.part]["kind"] != kind:
                continue
            swapped = _with_goal(spec, k, scene, part_inst=i)
            out.append((f"goal {k}: {g.part} -> {p.part}#{i}", swapped))
            own_new = next((s for s in SEATS if SEATS[s].get("part") == p.part), "")
            if g.seat in SEATS and SEATS[g.seat].get("part") == g.part and own_new and own_new != g.seat:
                out.append((f"goal {k}: {g.part} -> {p.part}#{i} in its own {own_new}",
                            _with_goal(swapped, k, scene, seat=own_new)))
            # the other part, and the perceived sizes wrong: the seat the views fill names it
            if g.seat in SEATS and g.seat != "tray" and not g.on:
                for s in SEATS:
                    own = SEATS[s].get("part", "")
                    if own and PARTS[own]["kind"] == kind and own != p.part:
                        alt = _relabel(swapped, k, scene, own, s)
                        if alt is not None:
                            out.append((f"goal {k}: {g.part} -> {p.part}#{i} read as {own} in {s}", alt))
        gi = _instance(spec, scene, g.part)
        unsure = gi < 0 or float(getattr(scene.parts[gi], "conf", 1.0)) < 0.5
        if g.seat == "tray" and PARTS.get(g.part, {}).get("kind") == "bolt" and g.pose != "standing" and not unsure:
            from copy import deepcopy
            alt = deepcopy(spec)
            alt.goals[k].pose = "standing"
            out.append((f"goal {k}: pose lying -> standing", alt))
        if g.seat and not g.on:
            for s in SEATS:
                if s != g.seat and g.part in PARTS and _fits(g.part, s):
                    alt = _with_goal(spec, k, scene, seat=s)
                    out.append((f"goal {k}: {g.seat} -> {s}", alt))
                    if s == "tray" and PARTS[g.part]["kind"] == "bolt":
                        from copy import deepcopy
                        st = deepcopy(alt)
                        st.goals[k].pose = "standing"
                        out.append((f"goal {k}: {g.seat} -> {s} (standing)", st))
        # the perceived size may be wrong: the seat the goal views fill names the part ("relabel")
        if g.seat in SEATS and g.seat != "tray" and not g.on and g.part in PARTS:
            kind = PARTS[g.part]["kind"]
            for s in SEATS:
                own = SEATS[s].get("part", "")
                if s == g.seat or not own or PARTS[own]["kind"] != kind or own == g.part:
                    continue
                alt = _relabel(spec, k, scene, own, s)
                if alt is not None:
                    out.append((f"goal {k}: {g.part} is {own} (seat {g.seat} -> {s})", alt))
    return out


def _relabel(spec: TaskSpec, k: int, scene: SceneEstimate, new_part: str, seat: str) -> TaskSpec | None:
    from copy import deepcopy
    if any(r.id == new_part for r in spec.parts):  # ids stay unique: that kit id already names another part
        return None
    new = deepcopy(spec)
    g = new.goals[k]
    old = g.part
    inst = _instance(spec, scene, old)
    g.part, g.seat = new_part, seat
    new.parts = [r for r in new.parts if r.id != old] + [PartRef(id=new_part, part=new_part, instance=inst)]
    for o in new.goals:
        if o.on == old:
            o.on = new_part
    new.notes = "; ".join(x for x in (new.notes, f"perceived {old} read as {new_part}") if x)
    return new


def _structural(spec: TaskSpec, scene: SceneEstimate) -> list[tuple[str, TaskSpec]]:
    """Add a goal (a perceived part into a seat it fits) or drop one."""
    from copy import deepcopy
    out = []
    used = {_instance(spec, scene, g.part) for g in spec.goals} | {_instance(spec, scene, g.on) for g in spec.goals if g.on}
    for i, p in enumerate(scene.parts):
        if i in used or p.part not in PARTS:
            continue
        for s in SEATS:
            if not _fits(p.part, s):
                continue
            alt = deepcopy(spec)
            if all(r.id != p.part for r in alt.parts):
                alt.parts.append(PartRef(id=p.part, part=p.part, instance=i))
            alt.goals.append(GoalSpec(part=p.part, seat=s))
            alt.decoys = [d for d in alt.decoys if d != p.part]
            out.append((f"add goal: {p.part}#{i} -> {s}", alt))
    if len(spec.goals) > 1:
        for k, g in enumerate(spec.goals):
            alt = deepcopy(spec)
            alt.goals.pop(k)
            out.append((f"drop goal {k}: {g.part} -> {g.seat or g.on}", alt))
    return out


def repair(spec: TaskSpec, scene: SceneEstimate, ev: Evidence, margin: float = 0.08, structural: bool = True):
    """The best one-edit alternative if it explains the goal views better by `margin`, else None.
    Returns (description, spec, check of the alternative, check of the original)."""
    base = score(spec, scene, ev)
    best = None
    edits = [(d, a, margin) for d, a in candidates(spec, scene)]
    if structural:
        edits += [(d, a, 2 * margin) for d, a in _structural(spec, scene)]
    for desc, alt, need in edits:
        c = score(alt, scene, ev)
        if c.score > base.score + need and (best is None or c.score > best[2].score):
            best = (desc, alt, c, base)
    return best


LYING_Z = {"bolt": 0.012, "nut": 0.011, "washer": 0.002}


def missing_parts(spec: TaskSpec, scene: SceneEstimate, ev: Evidence, chk: Check) -> list[tuple[int, object]]:
    """Goal parts perception missed (no instance) or got wrong (a goal part whose start spot did not change):
    [(goal index, PartEstimate)] placed at the largest unexplained change in the wrist view. The kit id is the
    goal's, or the part made for a hole / pocket the goal views fill and no goal uses."""
    out = []
    seen_xy = [np.asarray(p.pos[:2], float) for p in scene.parts]
    raw = [b for b in ev.blobs if all(np.linalg.norm(b[0] - q) > 0.04 for q in seen_xy)]
    # the wrist view (exact pose, from above) places best; a side-view blob counts when the other side view agrees
    blobs = sorted([b for b in raw if b[4] == "wrist"], key=lambda b: -b[1])
    side = [b for b in raw if b[4] != "wrist"]
    for b in sorted(side, key=lambda b: -b[1]):
        if any(np.linalg.norm(b[0] - w[0]) < 0.06 for w in blobs):
            continue
        mates = [o for o in side if o[4] != b[4] and np.linalg.norm(o[0] - b[0]) < 0.06]
        if mates:
            xy = 0.5 * (b[0] + mates[0][0])
            blobs.append((xy, b[1], b[2], None, "side"))
    if not blobs:  # one side view alone, if the change is large
        big = [b for b in side if b[1] >= 120]
        if big:
            b = max(big, key=lambda b: b[1])
            blobs.append((b[0], b[1], b[2], None, "side"))
    used_seats = {g.seat for g in spec.goals}
    for k, g in enumerate(spec.goals):
        if not blobs:
            break
        i = _instance(spec, scene, g.part)
        if i >= 0 and (math.isnan(ev.moved[i]) or ev.moved[i] >= 0.3):
            continue
        pid = g.part
        seat = g.seat
        kind = PARTS[pid]["kind"] if pid in PARTS else ""
        if seat in SEATS and seat != "tray":
            filled = [s for s, f in ev.filled.items() if not math.isnan(f) and f > 0.5 and s not in used_seats - {seat}
                      and SEATS[s].get("part") and PARTS[SEATS[s]["part"]]["kind"] == kind]
            if filled and seat not in filled:
                seat = max(filled, key=lambda s: ev.filled[s])
                pid = SEATS[seat]["part"]
        blob = blobs.pop(0)
        xy, yaw, ext = blob[0], (blob[2] if blob[4] == "wrist" else 0.0), blob[3]
        if (seat == "tray" or seat not in SEATS or not SEATS[seat].get("part")) and ext is not None:
            pid = _kit_from_footprint(kind, ext, pid)
        quat = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        if kind == "bolt":  # body x along the bolt; which end is the head is not known from a change blob
            xy = xy - 0.0 * np.array([math.cos(yaw), math.sin(yaw)])
        est = PartEstimate(part=pid, pos=np.array([xy[0], xy[1], LYING_Z.get(kind, 0.01)]),
                           quat=quat, start="lying", conf=0.3)
        out.append((k, est, seat))
    return out


def _kit_from_footprint(kind: str, ext: tuple, default: str) -> str:
    """The kit part of `kind` whose lying footprint best matches a change blob's extents (m, major/minor)."""
    def expect(pid):
        p = PARTS[pid]
        # calibrated on the wrist view's change blobs of lying parts (382 recorded episodes)
        if kind == "bolt":
            return 0.92 * (p["L"] + p["head"]) * MM, 1.0 * p["af"] * MM
        if kind == "nut":
            return 1.36 * p["af"] * MM, 0.95 * p["af"] * MM
        return 0.92 * p["od"] * MM, 0.9 * p["od"] * MM
    cands = [q for q in PARTS if PARTS[q]["kind"] == kind]
    if not cands:
        return default
    return min(cands, key=lambda q: abs(expect(q)[0] - ext[0]) + 0.5 * abs(expect(q)[1] - ext[1]))


def patch_scene(spec: TaskSpec, scene: SceneEstimate, ev: Evidence, chk: Check):
    """Add the missed goal parts to a copy of the scene and point the spec at them; (spec, scene) or None."""
    from copy import deepcopy
    miss = missing_parts(spec, scene, ev, chk)
    if not miss:
        return None
    sc, sp = deepcopy(scene), deepcopy(spec)
    for k, est, seat in miss:
        g = sp.goals[k]
        old = g.part
        sc.parts.append(est)
        inst = len(sc.parts) - 1
        g.part, g.seat = est.part, seat
        sp.parts = [r for r in sp.parts if r.id != old and r.id != est.part] + [PartRef(id=est.part, part=est.part,
                                                                                         instance=inst)]
        for o in sp.goals:
            if o.on == old:
                o.on = est.part
        sp.notes = "; ".join(x for x in (sp.notes, f"{est.part} not perceived: placed at the goal views' change "
                                         f"({est.pos[0]:.3f}, {est.pos[1]:.3f})") if x)
        sp.confidence = min(sp.confidence, 0.5)
    return sp, sc


def check_and_fix(spec: TaskSpec, scene: SceneEstimate, views: dict, goal_views: dict, cameras: dict | None = None,
                  accept: float = 0.88, margin: float = 0.08):
    """The policy's entry point: score the parse against the goal views; if a one-edit change explains them
    clearly better, return that instead. The returned spec's confidence and notes say what happened.
    Returns (spec, check, evidence). True parses score 0.90-1.0 (1st-99th percentile on 382 recorded episodes);
    wrong ones about 0.2 lower."""
    ev = observe(scene, views, goal_views, cameras)
    spec2, chk = _fix(spec, scene, ev, accept, margin)
    miss = missing_parts(spec2, scene, ev, chk)
    if miss:
        spec2.confidence = round(min(spec2.confidence, 0.5), 3)
        spec2.notes = "; ".join(x for x in (spec2.notes, "goal views: a goal part was not perceived (see resolve())") if x)
    return spec2, chk, ev


def resolve(spec: TaskSpec, scene: SceneEstimate, views: dict, goal_views: dict, cameras: dict | None = None,
            accept: float = 0.88, margin: float = 0.08):
    """check_and_fix that also repairs the scene: a goal part perception missed (or a goal pointed at a part whose
    start spot did not change while an unexplained one did) is added to a copy of the scene at that spot.
    Returns (spec, scene, check, evidence); the scene is the input unless a part was added."""
    ev = observe(scene, views, goal_views, cameras)
    spec2, chk = _fix(spec, scene, ev, accept, margin)
    unseen = any(_instance(spec2, scene, g.part) < 0 for g in spec2.goals)
    patched = patch_scene(spec2, scene, ev, chk)
    if patched is not None:
        sp, sc = patched
        ev2 = observe(sc, views, goal_views, cameras)
        sp2, chk2 = _fix(sp, sc, ev2, accept, margin)
        if unseen or chk2.score >= chk.score:
            sp2.confidence = round(min(sp2.confidence, 0.5), 3)
            return sp2, sc, chk2, ev2
    return spec2, scene, chk, ev


def _fix(spec: TaskSpec, scene: SceneEstimate, ev: Evidence, accept: float, margin: float):
    from copy import deepcopy
    chk = score(spec, scene, ev)
    out = deepcopy(spec)
    alt = repair(spec, scene, ev, margin)
    if alt is not None:
        desc, new, c_new, _ = alt
        new = deepcopy(new)
        new.confidence = round(min(spec.confidence if spec.confidence < 1 else 1.0, c_new.score), 3)
        new.notes = "; ".join(x for x in (spec.notes, f"goal views: {desc} (score {chk.score:.2f} -> {c_new.score:.2f})") if x)
        return new, c_new
    if chk.score < accept:
        out.confidence = round(min(out.confidence, chk.score), 3)
        out.notes = "; ".join(x for x in (out.notes, "goal views disagree: " + ", ".join(chk.disagreements[:4])) if x)
    return out, chk


# ============================================================================ spec from the views alone
HOLE_IDS = ("bore_m16", "bore_m24", "bore_m30")
POCKET_IDS = ("hex_m24", "hex_m30", "hex_m36")


def _washer_fits_bolt(w: str, b: str) -> bool:
    return PARTS[b]["d"] < PARTS[w]["hole"] < PARTS[b]["af"]


def _destinations(i: int, scene: SceneEstimate, ev: Evidence, moved: list[int]) -> list[tuple]:
    """Where moved part i may have gone: (kind, seat or base instance, kit id it is read as)."""
    pid = scene.parts[i].part
    k = PARTS[pid]["kind"]
    out = []
    for s in HOLE_IDS + POCKET_IDS:
        f = ev.filled.get(s, float("nan"))
        if math.isnan(f) or f < 0.3:
            continue
        if _fits(pid, s):
            out.append(("seat", s, pid))
        elif SEATS[s].get("part") and PARTS[SEATS[s]["part"]]["kind"] == k:
            out.append(("seat", s, SEATS[s]["part"]))  # the perceived size is wrong: the seat names the part
    out.append(("seat", "tray", pid))
    if k == "bolt":
        out.append(("stand", "tray", pid))
    if k == "washer":
        for b, p in enumerate(scene.parts):
            if b != i and PARTS[p.part]["kind"] == "bolt" and (p.start == "standing") and _washer_fits_bolt(pid, p.part):
                out.append(("on", b, pid))
    if ev.moved[i] < 0.6:
        out.append(("stay", None, pid))  # a base bolt's spot changes a little when a washer drops on it
    return out


def _build(scene: SceneEstimate, assign: dict) -> TaskSpec | None:
    """{instance: destination} -> TaskSpec, or None when two parts claim one seat (a washer under a bolt excepted)."""
    ids: dict[int, str] = {}
    taken: set = set()
    for i, (kind, tgt, pid) in assign.items():
        if kind == "stay":
            continue
        uid = pid if pid not in taken else f"{pid}_{i}"
        taken.add(uid)
        ids[i] = uid
    by_seat: dict[str, list[int]] = {}
    for i, (kind, tgt, pid) in assign.items():
        if kind in ("seat", "stand") and tgt != "tray":
            by_seat.setdefault(tgt, []).append(i)
    on_bolt: dict[int, int] = {}
    for s, insts in by_seat.items():
        if len(insts) == 1:
            continue
        if len(insts) > 2 or SEATS[s]["kind"] != "hole":
            return None
        kinds = {PARTS[assign[i][2]]["kind"]: i for i in insts}
        if set(kinds) != {"bolt", "washer"}:
            return None
        on_bolt[kinds["bolt"]] = kinds["washer"]
    parts, goals, first, later = [], [], [], []
    for i, (kind, tgt, pid) in assign.items():
        if kind == "stay":
            continue
        parts.append(PartRef(id=ids[i], part=pid, instance=i))
        if kind == "on":
            b = tgt
            if b in assign and assign[b][0] != "stay":
                return None  # the base bolt has no goal of its own
            bid = f"{scene.parts[b].part}" if scene.parts[b].part not in taken else f"{scene.parts[b].part}_{b}"
            if all(r.instance != b for r in parts):
                parts.append(PartRef(id=bid, part=scene.parts[b].part, instance=b))
            first.append(GoalSpec(part=ids[i], on=bid))
        elif i in on_bolt:
            later.append(GoalSpec(part=ids[i], seat=tgt, on=ids[on_bolt[i]]))
        else:
            first.append(GoalSpec(part=ids[i], seat=tgt, pose="standing" if kind == "stand" else ""))
    if not first and not later:
        return None
    return TaskSpec(parts=parts, goals=first + later, ordered=False)


def infer_spec(scene: SceneEstimate, images: dict, goal_images: dict, cameras: dict | None = None,
               ev: Evidence | None = None, moved_thr: float = 0.2, max_combos: int = 4000) -> TaskSpec | None:
    """The spec the goal views show, without the instruction: the perceived parts whose start spot changed, each
    sent to the seat / base that best explains the change (fit rules: a bolt in its own hole, a nut in its own
    pocket, a washer over a hole it covers or around a standing bolt, a bolt through a washer, the tray, a bolt
    stood in the tray). Confidence from the score and its margin over the runner-up (at most 0.9). None when
    nothing moved."""
    import itertools
    ev = ev or observe(scene, images, goal_images, cameras)
    moved = [i for i, m in enumerate(ev.moved) if not math.isnan(m) and m >= moved_thr
             and scene.parts[i].part in PARTS]
    if not moved:
        return None
    opts = [_destinations(i, scene, ev, moved) for i in moved]
    total = 1
    for o in opts:
        total *= len(o)
    if total > max_combos:  # keep the likeliest: parts that moved most first, trimmed option lists
        opts = [o[:6] for o in opts]
    scored = []
    for combo in itertools.product(*opts):
        spec = _build(scene, dict(zip(moved, combo)))
        if spec is None:
            continue
        c = score(spec, scene, ev)
        # prefer the perceived sizes: a relabel only wins when it explains clearly more
        relabels = sum(1 for i, d in zip(moved, combo) if d[2] != scene.parts[i].part)
        scored.append((c.score - 0.02 * relabels, c.worst, spec, c))
    if not scored:
        return None
    scored.sort(key=lambda x: (-x[0], -x[1]))
    best = scored[0]
    second = next((x for x in scored[1:] if _goal_key(x[2]) != _goal_key(best[2])), None)
    margin = best[0] - second[0] if second is not None else 0.2
    conf = max(0.3, min(0.9, 0.4 + 2.5 * margin)) * min(1.0, best[0] / 0.9)
    spec = best[2]
    spec.confidence = round(conf, 3)
    spec.notes = (f"inferred from the goal views: score {best[0]:.2f}, margin {margin:.2f} over the runner-up"
                  + (f"; {', '.join(best[3].disagreements[:3])}" if best[3].disagreements else ""))
    return spec


def _goal_key(spec: TaskSpec) -> tuple:
    inst = {r.id: r.instance for r in spec.parts}
    return tuple(sorted((inst.get(g.part, -1), g.seat, inst.get(g.on, -1) if g.on else -1, g.pose) for g in spec.goals))


def fallback(spec: TaskSpec | None, scene: SceneEstimate, images: dict, goal_images: dict, cameras: dict | None = None,
             low: float = 0.5, margin: float = 0.05) -> tuple[TaskSpec | None, str]:
    """The policy's rule in one call: no parse (None, or no goals) -> infer_spec; a parse below `low` confidence
    -> infer_spec when it explains the goal views better by `margin`; else the parse. Returns (spec, source)
    with source "parse" | "views"."""
    ev = observe(scene, images, goal_images, cameras)
    if spec is None or not spec.goals:
        return infer_spec(scene, images, goal_images, cameras, ev=ev), "views"
    if spec.confidence < low:
        alt = infer_spec(scene, images, goal_images, cameras, ev=ev)
        if alt is not None and score(alt, scene, ev).score > score(spec, scene, ev).score + margin:
            return alt, "views"
    return spec, "parse"
