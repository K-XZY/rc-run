"""Step-0 scene estimate: fixture pose, side-camera refinement, then every part's identity, start pose and
body pose, by silhouette fitting of the kit models in the calibrated views.

Segmentation (per-pixel class: other, fixture, robot, bolt, nut, washer) comes from `segnet.Segmenter`
or any callable with the same output (tools use the ground-truth labels to test the geometry alone)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from classical.spec import PartEstimate, SceneEstimate

from .calib import calibrate_side
from .cameras import SIDE_FOVY, side_nominal, wrist_camera
from .fixture import cyan_mask, fill_holes, fit_fixture
from .geometry import Camera, wrap
from .kit import KIT
from . import onfixture as onfix
from .partmodel import lean_pieces, lean_pose, render, render_soft, start_pose, tip_over_angle, world_pieces  # noqa: F401

CAMS = ("wrist", "left", "right")
KINDS = {3: "bolt", 4: "nut", 5: "washer"}
_ASSETS = Path(__file__).resolve().parent / "assets"
_KIND_Z = {"bolt": 0.012, "nut": 0.008, "washer": 0.002}
VIEW_WEIGHT = {"wrist": 1.0, "right": 0.6, "left": 0.4}


@dataclass
class Det:
    cam: str
    kind: str
    kind_prob: dict
    x0: int
    y0: int
    w: int
    h: int
    mask: np.ndarray          # bool window
    care: np.ndarray          # bool window: pixels that count (not another part, not an occluder)
    area: int
    centroid: np.ndarray
    clipped: bool             # touches the border or an occluder
    world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    extra: dict = field(default_factory=dict)


def _robot_mask_wrist() -> np.ndarray:
    m = cv2.imread(str(_ASSETS / "wrist_home_robot.png"), 0)
    return m > 0 if m is not None else np.zeros((360, 640), bool)


def detections(cam_name: str, labels: np.ndarray, roi: np.ndarray | None = None, margin: int = 10,
               min_area: int = 12) -> list[Det]:
    part = (labels >= 3)
    if roi is not None:
        part &= roi
    occl = (labels == 1) | (labels == 2)
    occl_d = cv2.dilate(occl.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
    H, W = labels.shape
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(W, x + bw + margin), min(H, y + bh + margin)
        win = lab[y0:y1, x0:x1]
        m = win == i
        others = (win > 0) & ~m
        fix_w = (labels[y0:y1, x0:x1] == 1) & ~m
        care = ~(others | (occl[y0:y1, x0:x1] & ~m))
        kinds = labels[y:y + bh, x:x + bw][lab[y:y + bh, x:x + bw] == i]
        counts = {KINDS[k]: int(np.count_nonzero(kinds == k)) for k in KINDS}
        tot = max(1, sum(counts.values()))
        prob = {k: v / tot for k, v in counts.items()}
        kind = max(prob, key=prob.get)
        clipped = (x <= 1 or y <= 1 or x + bw >= W - 1 or y + bh >= H - 1
                   or bool(np.any(occl_d[y:y + bh, x:x + bw][lab[y:y + bh, x:x + bw] == i])))
        det = Det(cam_name, kind, prob, x0, y0, x1 - x0, y1 - y0, m, care, int(area), np.array(cents[i]), clipped)
        det.extra = {"fixture": fix_w}
        out.append(det)
    return out


def iou_cost(cam: Camera, det: Det, pieces, shift=None) -> float:
    if SOFT_FIT and shift is None:
        return soft_iou_cost(cam, det, pieces)
    r = render(cam, pieces, det.x0, det.y0, det.w, det.h).astype(bool)
    if shift is not None:
        ys, xs = np.nonzero(r)
        if len(xs) == 0:
            return 1.0
        dx = int(round(det.centroid[0] - det.x0 - xs.mean()))
        dy = int(round(det.centroid[1] - det.y0 - ys.mean()))
        r = np.roll(np.roll(r, dy, 0), dx, 1)
    o = det.mask
    # model pixels on the fixture count a little: a part is rarely behind the fixture (tray walls aside), so a
    # model that only "explains" its size by hiding behind the fixture should not win for free
    fx = det.extra.get("fixture")
    hidden = np.count_nonzero(r & fx) if fx is not None else 0
    r &= det.care
    inter = np.count_nonzero(r & o)
    union = np.count_nonzero(r | o) + FIXTURE_HIDDEN_WEIGHT * hidden
    return 1.0 - inter / max(union, 1)


def soft_iou_cost(cam: Camera, det: Det, pieces) -> float:
    r = render_soft(cam, pieces, det.x0, det.y0, det.w, det.h)
    o = det.extra.get("soft")
    if o is None:
        o = det.extra["soft"] = cv2.GaussianBlur(det.mask.astype(np.float32), (3, 3), 0.6)
    fx = det.extra.get("fixture")
    hidden = float(r[fx].sum()) if fx is not None else 0.0
    r = r * det.care
    inter = float(np.minimum(r, o).sum())
    union = float(np.maximum(r, o).sum()) + FIXTURE_HIDDEN_WEIGHT * hidden
    return 1.0 - inter / max(union, 1.0)


SOFT_FIT = False  # anti-aliased fit: no better on hover refine (bolts 0.50 vs 0.38 mm), kept for experiments
FIXTURE_HIDDEN_WEIGHT = 0.3
START_CHANGE_PENALTY = 0.06


@dataclass
class Hyp:
    part: str
    start: str
    params: np.ndarray     # (x, y, yaw) or, leaning, (u, over_deg); seated: (dx, dy, dyaw)
    cost: float = 1.0
    base: str = "table"    # table | tray | a seat id (seated on the block)

    def pieces(self, fixture):
        if self.start == "leaning":
            return lean_pieces(self.part, fixture, self.params[0], self.params[1])
        if self.base == "table":
            return world_pieces(self.part, self.start, *self.params)
        return onfix.pieces_at(self.part, *self.pose(fixture))

    def pose(self, fixture):
        p = KIT[self.part]
        if self.start == "leaning":
            return lean_pose(p, fixture, self.params[0], tip_over_angle(p) + math.radians(self.params[1]))
        if self.base == "tray":
            return onfix.tray_pose(self.part, self.start, *self.params)
        if self.base != "table":
            seat = next(g for g in onfix.SEATS if g.seat_id == self.base)
            return onfix.seated_pose(self.part, seat, fixture, *self.params)
        return start_pose(p, self.start, *self.params)


def _pca_yaw(cam: Camera, det: Det, z: float) -> float:
    ys, xs = np.nonzero(det.mask)
    pts = cam.to_plane(np.stack([xs + det.x0, ys + det.y0], 1).astype(float), z)[:, :2]
    if len(pts) < 5:
        return 0.0
    c = np.cov((pts - pts.mean(0)).T)
    w, v = np.linalg.eigh(c)
    return math.atan2(v[1, 1], v[0, 1])


class SceneEstimator:
    def __init__(self, segmenter=None, calibrate: bool = True, on_fixture: bool = True):
        self.segmenter = segmenter
        self.calibrate = calibrate
        self.on_fixture = on_fixture
        self.robot_wrist = _robot_mask_wrist()
        self._roi = {}
        self.notes: list[str] = []

    # ------------------------------------------------------------------ segmentation
    def segment(self, images: dict) -> dict:
        if self.segmenter is None:
            from .segnet import Segmenter
            self.segmenter = Segmenter()
        if hasattr(self.segmenter, "label_views"):
            return self.segmenter.label_views(images)
        labs, _ = self.segmenter([images[c] for c in CAMS])
        return {c: labs[i] for i, c in enumerate(CAMS)}

    # ------------------------------------------------------------------ main
    def estimate(self, images: dict, goal=None, proprio=None, expect=None,
                 prior: SceneEstimate | None = None) -> SceneEstimate:
        """Each stage falls back on failure (noted in self.notes): fixture -> nominal pose, side calibration ->
        the previous cameras, parts -> those fitted so far."""
        from .kit import FIX_NOMINAL
        t0 = time.time()
        self.notes = []
        q = None if proprio is None else proprio.get("joint_pos")
        cams = {"wrist": wrist_camera(q), "left": side_nominal("left"), "right": side_nominal("right")}
        labels = self.segment({c: images[c] for c in CAMS})
        # fixture: cyan in the wrist view (exact camera); robot pixels do not count
        # fixture pixels: HSV cyan OR the segmenter's fixture class (robust to dark or tinted light)
        cyan = {c: fill_holes((cyan_mask(images[c]) | (labels[c] == 1)).astype(np.uint8)) for c in CAMS}
        valid_w = (~cv2.dilate(self.robot_wrist.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                   ).astype(np.uint8)
        if prior is not None:
            # mid-episode: the fixture never moves and the tripods neither; keep the step-0 estimate of both
            fx, fy, fyaw = float(prior.fixture_xy[0]), float(prior.fixture_xy[1]), float(prior.fixture_yaw)
            for c in ("left", "right"):
                if c in (prior.cameras or {}):
                    cams[c] = Camera.from_mujoco(prior.cameras[c][0], prior.cameras[c][1], SIDE_FOVY)
        else:
            try:
                fx, fy, fyaw, fcost = fit_fixture([(cams["wrist"], cyan["wrist"], valid_w)])
            except Exception as exc:  # noqa: BLE001
                self.notes.append(f"fixture fit failed: {exc!r}")
                fx, fy, fyaw = FIX_NOMINAL
        fixture = (fx, fy, fyaw)
        # side cameras: fixture silhouette (pose from the wrist view)
        if self.calibrate and prior is None:
            for c in ("left", "right"):
                try:
                    if cyan[c].sum() > 500:
                        cams[c], _ = calibrate_side(cams[c], cyan[c], fixture)
                except Exception as exc:  # noqa: BLE001
                    self.notes.append(f"{c} calibration failed: {exc!r}")
        parts = []
        try:
            dets = {c: detections(c, labels[c]) for c in CAMS}
            parts, fits = self._parts(cams, dets, fixture, labels)
            if self.calibrate and prior is None and any(f["wrist"] for f in fits):
                parts = self._second_pass(cams, cyan, dets, fits, fixture)
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"parts failed: {exc!r}")
        return SceneEstimate(fixture_xy=np.array([fx, fy]), fixture_yaw=fyaw, parts=parts,
                             cameras={c: (cams[c].t.copy(), cams[c].mujoco_quat()) for c in ("left", "right")},
                             seconds=time.time() - t0)

    def _second_pass(self, cams, cyan, dets, fits, fixture):
        """Parts the wrist view located become anchors for the side cameras; then the parts only the side views
        see are fitted again in the refined cameras."""
        for c in ("left", "right"):
            pts = []
            for f in fits:
                if not f["wrist"]:
                    continue
                d = next((d for d in f["cluster"] if d.cam == c and not d.clipped), None)
                if d is None:
                    continue
                P = np.asarray(f["est"].pos, float)
                sil = render(cams[c], f["hyp"].pieces(fixture), 0, 0, cams[c].w, cams[c].h)
                ys, xs = np.nonzero(sil)
                if len(xs) < 5:
                    continue
                proj, _ = cams[c].project(P[None])
                pts.append((P, d.centroid - (np.array([xs.mean(), ys.mean()]) - proj[0])))
            if pts and cyan[c].sum() > 500:
                try:
                    cams[c], _ = calibrate_side(cams[c], cyan[c], fixture, points=pts, point_weight=0.01)
                except Exception as exc:  # noqa: BLE001
                    self.notes.append(f"{c} anchor calibration failed: {exc!r}")
        for c in CAMS:
            for d in dets[c]:
                d.world = cams[c].to_plane(d.centroid[None], _KIND_Z[d.kind])[0]
        parts = []
        for f in fits:
            if f["wrist"]:
                parts.append(f["est"])
            else:
                r = self._safe_fit(cams, f["cluster"], fixture)
                parts.append(r[0] if r is not None else f["est"])
        return parts

    # ------------------------------------------------------------------ parts
    def _region(self, cam: Camera, d: Det, lab: np.ndarray | None, fixture) -> str:
        """table | tray | block: where a detection lies, from its back-projections and the fixture pixels around it."""
        kz = _KIND_Z[d.kind]
        p_table = cam.to_plane(d.centroid[None], kz)[0][:2]
        frac = 0.0
        if lab is not None:
            win = lab[d.y0:d.y0 + d.h, d.x0:d.x0 + d.w]
            ring = cv2.dilate(d.mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~d.mask
            if ring.any():
                frac = float(np.mean(win[ring] == 1))
        inside = onfix.in_tray(fixture, p_table, 0.0) or onfix.on_block(fixture, p_table, -0.005)
        if not inside and frac < 0.5:
            return "table"
        p_tray = cam.to_plane(d.centroid[None], onfix.TRAY_FLOOR + kz)[0][:2]
        if onfix.in_tray(fixture, p_tray, 0.008):
            return "tray"
        p_top = cam.to_plane(d.centroid[None], onfix.BLOCK_TOP + 0.01)[0][:2]
        if onfix.on_block(fixture, p_top, 0.005):
            return "block"
        return "table"

    def _parts(self, cams, dets, fixture, labels=None):
        labels = labels or {}
        regions = {"table": {}, "tray": {}, "block": {}}
        for c, ds in dets.items():
            for d in ds:
                r = self._region(cams[c], d, labels.get(c), fixture) if self.on_fixture else "table"
                regions[r].setdefault(c, []).append(d)
        extra = []
        if self.on_fixture:
            extra = self._fixture_parts(cams, regions["tray"], regions["block"], fixture)
        dets = {c: regions["table"].get(c, []) for c in dets}
        for c, ds in dets.items():
            for d in ds:
                d.world = cams[c].to_plane(d.centroid[None], _KIND_Z[d.kind])[0]
        clusters: list[list[Det]] = []
        order = sorted((d for c in ("wrist", "right", "left") for d in dets[c]),
                       key=lambda d: (CAMS.index(d.cam) if d.cam == "wrist" else 1 + (d.cam == "left"), -d.area))
        for d in order:
            best, bd = None, 0.045
            for cl in clusters:
                if any(o.cam == d.cam for o in cl):
                    continue
                dist = min(np.linalg.norm(o.world[:2] - d.world[:2]) for o in cl)
                if dist < bd:
                    best, bd = cl, dist
            if best is None:
                clusters.append([d])
            else:
                best.append(d)
        out, fits = [], []
        for cl in clusters:
            # a detection seen in one side view only, small, is likely noise
            if len(cl) == 1 and cl[0].cam != "wrist" and cl[0].area < 25:
                continue
            if not any(d.cam == "wrist" for d in cl) and self._wrist_would_see(cams["wrist"], cl, labels):
                self.notes.append(f"dropped a side-only blob the wrist view should see at {np.round(cl[0].world, 3)}")
                continue
            r = self._safe_fit(cams, cl, fixture)
            if r is None or r[1].cost > 0.6:
                continue
            out.append(r[0])
            fits.append(dict(est=r[0], hyp=r[1], cluster=cl, wrist=r[2]))
        return self._dedupe(out, extra, fixture), fits

    def _dedupe(self, table: list[PartEstimate], fixed: list[PartEstimate], fixture) -> list[PartEstimate]:
        """Drop table parts outside the table area or inside the fixture's footprint (a tray or block part
        seen at the wrong height), then duplicates (one part split over views or regions): higher conf wins."""
        from .parts import ROI_X, ROI_Y
        keep_t = []
        for e in table:
            x, y = e.pos[:2]
            if not (ROI_X[0] - 0.05 <= x <= ROI_X[1] + 0.05 and ROI_Y[0] - 0.05 <= y <= ROI_Y[1] + 0.05):
                self.notes.append(f"dropped {e.part} outside the table area at {np.round(e.pos[:2], 3)}")
                continue
            if self.on_fixture and (onfix.in_tray(fixture, e.pos[:2], -0.005) or onfix.on_block(fixture, e.pos[:2], -0.01)):
                self.notes.append(f"dropped table-fitted {e.part} inside the fixture footprint")
                continue
            keep_t.append(e)
        # a part seated on the block sticks up; side views see it against the tray or the table behind it.
        # A tray or table estimate that no wrist view supports, near a seated one, is that part again.
        seated = [e for e in fixed if e.in_seat and e.in_seat != "tray"]
        cands = []
        for e in fixed + keep_t:
            if all(e is not o for o in seated) and "wrist" not in (e.views or ["wrist"]) and any(
                    np.linalg.norm(o.pos[:2] - e.pos[:2]) < 0.09 for o in seated):
                self.notes.append(f"dropped side-only {e.part} next to a seated part")
                continue
            cands.append(e)
        out: list[PartEstimate] = []
        for e in sorted(cands, key=lambda e: -e.conf):
            if any(np.linalg.norm(o.pos[:2] - e.pos[:2]) < 0.025 for o in out):
                continue
            out.append(e)
        return out

    # ------------------------------------------------------------------ parts on the fixture
    @staticmethod
    def _cluster(dets_by_cam: dict, cams, z_of, radius: float = 0.03) -> list[list[Det]]:
        clusters: list[list[Det]] = []
        for c in ("wrist", "right", "left"):
            for d in sorted(dets_by_cam.get(c, []), key=lambda d: -d.area):
                d.world = cams[c].to_plane(d.centroid[None], z_of(d))[0]
                best, bd = None, radius
                for cl in clusters:
                    if any(o.cam == c for o in cl):
                        continue
                    dist = min(np.linalg.norm(o.world[:2] - d.world[:2]) for o in cl)
                    if dist < bd:
                        best, bd = cl, dist
                (best.append(d) if best is not None else clusters.append([d]))
        return clusters

    def _fixture_parts(self, cams, tray: dict, block: dict, fixture) -> list[PartEstimate]:
        out = []
        for cl in self._cluster(tray, cams, lambda d: onfix.TRAY_FLOOR + _KIND_Z[d.kind]):
            r = self._safe_fit(cams, cl, fixture, base="tray")
            # a part seated in a bore next to the tray sticks up and back-projects into the tray: compare
            try:
                alt = self._fit_seated(cams, cl, fixture)
            except Exception:  # noqa: BLE001
                alt = None
            if alt is not None and (r is None or 1.0 - alt.conf < r[1].cost - 0.02):
                out.append(alt)
                continue
            if r is not None and r[1].cost < 0.6:
                r[0].in_seat = "tray"
                out.append(r[0])
        for cl in self._cluster(block, cams, lambda d: onfix.BLOCK_TOP + 0.01, radius=0.04):
            try:
                r = self._fit_seated(cams, cl, fixture)
            except Exception as exc:  # noqa: BLE001
                self.notes.append(f"seat fit failed: {exc!r}")
                r = None
            if r is not None:
                out.append(r)
        return out

    def _fit_seated(self, cams, cl: list[Det], fixture) -> PartEstimate | None:
        prob = {}
        for d in cl:
            for k, v in d.kind_prob.items():
                prob[k] = prob.get(k, 0.0) + v * d.area * VIEW_WEIGHT[d.cam]
        top = np.mean([cams[d.cam].to_plane(d.centroid[None], onfix.BLOCK_TOP + 0.01)[0][:2] for d in cl], axis=0)
        lxy = onfix.to_local(fixture, top)
        views = [d for d in cl if d.cam == "wrist"] or list(cl)
        best = None
        for seat in onfix.SEATS:
            if np.linalg.norm(lxy - np.array(seat.xy)) > 0.045:
                continue
            for pid, p in KIT.items():
                if not onfix.fits_seat(pid, seat) or prob.get(p.kind, 0.0) < 0.2 * sum(prob.values()):
                    continue
                h = Hyp(pid, "standing" if p.kind == "bolt" else "lying", np.zeros(3), base=seat.seat_id)

                def cost(prm, h=h):
                    h.params = prm
                    pose = h.pose(fixture)
                    if pose is None:
                        return 1.0
                    pcs = onfix.pieces_at(h.part, *pose)
                    return sum(VIEW_WEIGHT[d.cam] * iou_cost(cams[d.cam], d, pcs) for d in views) / \
                        sum(VIEW_WEIGHT[d.cam] for d in views)

                s0 = np.zeros(3)
                steps = np.array([0.002, 0.002, math.radians(10)])
                r = minimize(cost, s0, method="Nelder-Mead",
                             options=dict(initial_simplex=[s0] + [s0 + np.eye(3)[i] * steps[i] for i in range(3)],
                                          xatol=1e-4, fatol=1e-4, maxiter=60))
                h.params, h.cost = r.x, float(r.fun)
                if np.hypot(*r.x[:2]) > 0.015:
                    continue
                if best is None or h.cost < best.cost:
                    best = h
        if best is None or best.cost > 0.6:
            return None
        pos, quat = best.pose(fixture)
        est = PartEstimate(part=best.part, pos=np.asarray(pos, float), quat=np.asarray(quat, float),
                           start=best.start, conf=float(np.clip(1.0 - best.cost, 0, 1)), in_seat=best.base)
        est.views = sorted({d.cam for d in cl})
        return est

    @staticmethod
    def _wrist_would_see(cam: Camera, cl: list, labels: dict, margin: int = 15) -> bool:
        """The exact wrist view sees this place unoccluded (inside the frame, on no robot or fixture pixel),
        so a part there would have been segmented in it."""
        lab = labels.get("wrist")
        if lab is None:
            return False
        w = np.mean([d.world for d in cl], axis=0)
        uv, z = cam.project(w[None])
        u, v = uv[0]
        if z[0] <= 0 or not (margin <= u < cam.w - margin and margin <= v < cam.h - margin):
            return False
        r = 12
        win = lab[int(v) - r:int(v) + r + 1, int(u) - r:int(u) + r + 1]
        return not np.any((win == 1) | (win == 2))

    def _safe_fit(self, *a, **k):
        """_fit_cluster that never raises: a failed part is dropped (and noted) instead of losing the episode."""
        try:
            return self._fit_cluster(*a, **k)
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"part fit failed: {exc!r}")
            return None

    def _fit_cluster(self, cams, cl: list[Det], fixture, part_ids=None, prior: PartEstimate | None = None,
                     use_clipped: bool = False, base: str = "table"):
        """-> (PartEstimate, best Hyp, located by the wrist view) or None. `part_ids` restricts the identity;
        `prior` adds its own pose as a seed (refine)."""
        prob = {}
        for d in cl:
            for k, v in d.kind_prob.items():
                prob[k] = prob.get(k, 0.0) + v * d.area * VIEW_WEIGHT[d.cam]
        kind = max(prob, key=prob.get) if part_ids is None else KIT[part_ids[0]].kind
        ok_w = (lambda d: d.cam == "wrist" and (use_clipped or not d.clipped))
        anchor = next((d for d in cl if ok_w(d)), None)
        if anchor is None:
            anchor = next((d for d in cl if d.cam == "right"), None) or cl[0]
        z = _KIND_Z[kind] + (onfix.TRAY_FLOOR if base == "tray" else 0.0)
        xy0 = cams[anchor.cam].to_plane(anchor.centroid[None], z)[0][:2]
        yaw0 = _pca_yaw(cams[anchor.cam], anchor, z)
        # views used for position: the exact wrist view when it sees the part whole; otherwise calibrated sides
        pos_views = ([d for d in cl if ok_w(d)] or [d for d in cl if d.cam != "wrist"] or list(cl))
        shape_views = [d for d in cl if all(d is not p for p in pos_views)]
        if any(d.cam == "wrist" for d in pos_views):
            # the exact wrist view sees it whole: a small or clipped side blob must not decide identity or size
            shape_views = [d for d in shape_views if d.area >= 150 and not d.clipped]

        def cost_fn(h: Hyp, params) -> float:
            h.params = params
            pcs = h.pieces(fixture)
            c = sum(VIEW_WEIGHT[d.cam] * iou_cost(cams[d.cam], d, pcs) for d in pos_views)
            c /= sum(VIEW_WEIGHT[d.cam] for d in pos_views)
            return c

        cands = []
        prior_yaw = None
        if prior is not None:
            from .geometry import quat_to_mat
            Rp = quat_to_mat(prior.quat)
            ax = Rp[:, 0] if kind == "bolt" else (Rp[:, 2] if prior.start == "on_edge" else Rp[:, 0])
            prior_yaw = math.atan2(ax[1], ax[0])
        for pid, p in KIT.items():
            if p.kind != kind or (part_ids is not None and pid not in part_ids):
                continue
            starts = {"bolt": ("lying", "standing", "leaning"), "nut": ("lying", "on_edge"), "washer": ("lying",)}[kind]
            for st in starts:
                if st == "leaning" and base == "tray":
                    continue
                if st == "leaning":
                    # only near the lean face
                    c0, s0 = math.cos(fixture[2]), math.sin(fixture[2])
                    lx = c0 * (xy0[0] - fixture[0]) + s0 * (xy0[1] - fixture[1])
                    ly = -s0 * (xy0[0] - fixture[0]) + c0 * (xy0[1] - fixture[1])
                    if not (0.04 < lx < 0.35 and abs(ly) < 0.15):
                        continue
                    seeds = [np.array([ly, 5.5])]
                    steps = np.array([0.01, 2.0])
                elif kind == "bolt" and st == "lying":
                    seeds = [np.array([*xy0, yaw0]), np.array([*xy0, yaw0 + math.pi])]
                    steps = np.array([0.004, 0.004, math.radians(8)])
                elif kind == "nut" and st == "lying":
                    seeds = [np.array([*xy0, yaw0 + a]) for a in (0.0, math.radians(20), math.radians(40))]
                    steps = np.array([0.003, 0.003, math.radians(8)])
                elif kind == "nut":  # on edge: axis along yaw; the long side of the footprint is across it
                    seeds = [np.array([*xy0, yaw0 + math.pi / 2])]
                    steps = np.array([0.003, 0.003, math.radians(8)])
                else:
                    seeds = [np.array([*xy0, yaw0])]
                    steps = np.array([0.003, 0.003, math.radians(8)])
                if prior_yaw is not None and st != "leaning":
                    py = prior_yaw - (math.pi / 2 if st == "on_edge" and prior.start != "on_edge" else 0.0)
                    seeds = seeds + [np.array([*xy0, py])]
                for s in seeds:
                    h = Hyp(pid, st, s.copy(), base=base)
                    f = lambda prm, h=h: cost_fn(h, prm)
                    simplex = [s] + [s + np.eye(len(s))[i] * steps[i] for i in range(len(s))]
                    r = minimize(f, s, method="Nelder-Mead",
                                 options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-4, maxiter=80))
                    h.params, h.cost = r.x, float(r.fun)
                    cands.append(h)
        if not cands:
            return None
        # shape evidence from the other views (centroid-aligned: robust to residual calibration error)
        for h in cands:
            if shape_views:
                pcs = h.pieces(fixture)
                sc = sum(VIEW_WEIGHT[d.cam] * iou_cost(cams[d.cam], d, pcs, shift=True) for d in shape_views)
                sc /= sum(VIEW_WEIGHT[d.cam] for d in shape_views)
                h.cost = 0.6 * h.cost + 0.4 * sc
        if prior is not None:
            # refine: the start state rarely changes between looks; a different one must fit clearly better
            for h in cands:
                if h.start != prior.start:
                    h.cost += START_CHANGE_PENALTY
        cands.sort(key=lambda h: h.cost)
        best = cands[0]
        pos, quat = best.pose(fixture)
        margin = (cands[1].cost - best.cost) if len(cands) > 1 else 1.0
        conf = float(np.clip(1.0 - best.cost, 0, 1) * np.clip(0.5 + 5 * margin, 0, 1))
        est = PartEstimate(part=best.part, pos=np.asarray(pos, float), quat=np.asarray(quat, float),
                           start=best.start, conf=conf)
        est.views = sorted({d.cam for d in cl})
        return est, best, any(d.cam == "wrist" for d in pos_views)


    # ------------------------------------------------------------------ refine
    def refine(self, images: dict, proprio: dict, prior: SceneEstimate, focus=None,
               radius: float = 0.06) -> SceneEstimate:
        """Re-fit the prior's parts in the current views (arm anywhere; the wrist camera by FK). Parts keep the
        prior's order and identity; pose, start and conf are updated. A part not found keeps its prior pose with
        conf 0. `focus`: a kit part id, a part index, or None for every part.

        The wrist view goes first (exact camera; at hover range it is segmented at half resolution); the side
        views are segmented only for parts the wrist view does not fit well."""
        import copy
        t0 = time.time()
        self.notes = []
        q = None if proprio is None else proprio.get("joint_pos")
        cams = {"wrist": wrist_camera(q)}
        for c in ("left", "right"):
            if c in (prior.cameras or {}):
                pos, quat = prior.cameras[c]
                cams[c] = Camera.from_mujoco(pos, quat, SIDE_FOVY)
            else:
                cams[c] = side_nominal(c)
        fixture = (float(prior.fixture_xy[0]), float(prior.fixture_xy[1]), float(prior.fixture_yaw))
        out = copy.deepcopy(prior)
        if focus is None:
            idx = list(range(len(prior.parts)))
        elif isinstance(focus, (int, np.integer)) or (isinstance(focus, str) and focus.isdigit()):
            idx = [int(focus)] if 0 <= int(focus) < len(prior.parts) else []
        else:
            idx = [i for i, p in enumerate(prior.parts) if p.part == focus][:1]
        if not idx:
            out.seconds = time.time() - t0
            return out
        dets: dict = {}
        near = min(float(np.linalg.norm(cams["wrist"].t - prior.parts[i].pos)) for i in idx)
        # nuts need their hex outline sharp for the yaw: full resolution; other parts at half resolution up close
        nut = any(KIT[prior.parts[i].part].kind == "nut" for i in idx)
        self._refine_segment(images, ("wrist",), dets, 0.5 if (near < 0.35 and not nut) else 1.0)
        results = {i: self._refine_one(cams, dets, prior.parts[i], fixture, radius) for i in idx}
        pending = [i for i in idx if results[i] is None or results[i][1] > 0.3]
        if pending and all(c in images for c in ("left", "right")):
            self._refine_segment(images, ("left", "right"), dets, 1.0)
            for i in pending:
                r = self._refine_one(cams, dets, prior.parts[i], fixture, radius)
                if r is not None and (results[i] is None or r[1] < results[i][1]):
                    results[i] = r
        for i in idx:
            r = results[i]
            if r is None:
                out.parts[i].conf = 0.0
                continue
            est, cost = r
            out.parts[i].pos, out.parts[i].quat, out.parts[i].start = est.pos, est.quat, est.start
            out.parts[i].conf = float(np.clip(1.0 - cost, 0.0, 1.0))
        out.seconds = time.time() - t0
        return out

    def _refine_segment(self, images, views, dets, scale):
        if self.segmenter is None:
            from .segnet import Segmenter
            self.segmenter = Segmenter()
        if hasattr(self.segmenter, "label_views"):
            labs = self.segmenter.label_views(images)
            labs = {c: labs[c] for c in views}
        else:
            arr, _ = self.segmenter([images[c] for c in views], scale=scale)
            labs = {c: arr[k] for k, c in enumerate(views)}
        for c in views:
            dets[c] = detections(c, labs[c])

    def _refine_one(self, cams, dets, pp: PartEstimate, fixture, radius):
        """-> (PartEstimate, cost) or None (not found, or a poor fit)."""
        kind = KIT[pp.part].kind
        cl = []
        for c, ds in dets.items():
            best, bd = None, radius
            for d in ds:
                w = cams[c].to_plane(d.centroid[None], _KIND_Z[kind])[0]
                dist = float(np.linalg.norm(w[:2] - pp.pos[:2]))
                if dist < bd:
                    best, bd = d, dist
            if best is not None:
                cl.append(best)
        if not cl:
            return None
        r = self._safe_fit(cams, cl, fixture, part_ids=[pp.part], prior=pp, use_clipped=True)
        if r is None:
            return None
        moved = float(np.linalg.norm(r[0].pos[:2] - pp.pos[:2]))
        if r[1].cost > 0.45 or moved > radius:
            self.notes.append(f"refine {pp.part}: poor fit (cost {r[1].cost:.2f}, moved {moved * 1000:.0f} mm)")
            return None
        return r[0], r[1].cost

    def _segment_some(self, images, views):
        if self.segmenter is None:
            from .segnet import Segmenter
            self.segmenter = Segmenter()
        if hasattr(self.segmenter, "label_views"):
            labs = self.segmenter.label_views(images)
            return {c: labs[c] for c in views}
        labs, _ = self.segmenter([images[c] for c in views])
        return {c: labs[i] for i, c in enumerate(views)}


_DEFAULT: SceneEstimator | None = None


def refine(images: dict, proprio: dict, prior: SceneEstimate, focus=None) -> SceneEstimate:
    """Never raises: on any failure it returns the prior with every refined part's conf set to 0."""
    global _DEFAULT
    try:
        if _DEFAULT is None:
            _DEFAULT = SceneEstimator()
        return _DEFAULT.refine(images, proprio, prior, focus)
    except Exception as exc:  # noqa: BLE001
        import copy
        import traceback
        traceback.print_exc()
        out = copy.deepcopy(prior)
        for p in out.parts:
            if focus is None or p.part == focus or str(focus) == str(out.parts.index(p)):
                p.conf = 0.0
        if _DEFAULT is not None:
            _DEFAULT.notes.append(f"refine failed: {exc!r}")
        return out


def estimate_scene(images: dict, goal: dict | None = None, proprio: dict | None = None,
                   expect: list[str] | None = None, prior: SceneEstimate | None = None) -> SceneEstimate:
    """Never raises: on a failure of the whole pipeline it returns the nominal fixture pose and no parts."""
    global _DEFAULT
    try:
        if _DEFAULT is None:
            _DEFAULT = SceneEstimator()
        return _DEFAULT.estimate(images, goal, proprio, expect, prior)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        from .kit import FIX_NOMINAL
        if _DEFAULT is not None:
            _DEFAULT.notes.append(f"estimate failed: {exc!r}")
        return SceneEstimate(fixture_xy=np.array(FIX_NOMINAL[:2]), fixture_yaw=FIX_NOMINAL[2], parts=[])


def refine_fixture(images: dict, proprio: dict, prior: SceneEstimate, segment_robot: bool = True):
    """Fixture pose from the wrist view alone (arm anywhere, camera by FK), searched locally around the prior.
    -> (xy (2,), yaw, conf). Never raises: on failure returns the prior with conf 0."""
    global _DEFAULT
    t0 = time.time()
    try:
        if _DEFAULT is None:
            _DEFAULT = SceneEstimator()
        q = None if proprio is None else proprio.get("joint_pos")
        cam = wrist_camera(q)
        img = images["wrist"]
        mask = fill_holes(cyan_mask(img))
        valid = np.ones(mask.shape, bool)
        if segment_robot:
            est = _DEFAULT
            if est.segmenter is None:
                from .segnet import Segmenter
                est.segmenter = Segmenter()
            if hasattr(est.segmenter, "label_views"):
                lab = est.segmenter.label_views(images)["wrist"]
            else:
                lab = est.segmenter([img], scale=0.5)[0][0]
            occl = (lab == 2) | (lab >= 3)  # robot, and parts (a held part hides the fixture)
            valid &= ~cv2.dilate(occl.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        else:
            valid &= ~cv2.dilate(_robot_mask_wrist().astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if np.count_nonzero(mask & valid) < 800:
            return np.asarray(prior.fixture_xy, float), float(prior.fixture_yaw), 0.0
        from .fixture import FIT_BIAS_LOCAL, FixtureFitter
        fitter = FixtureFitter([(cam, mask, valid.astype(np.uint8))], scale=0.5)
        bx, by = FIT_BIAS_LOCAL
        y0 = float(prior.fixture_yaw)
        c, s = math.cos(y0), math.sin(y0)
        x0 = np.array([prior.fixture_xy[0] + (c * bx - s * by), prior.fixture_xy[1] + (s * bx + c * by), y0])
        r = minimize(fitter.cost, x0, method="Nelder-Mead",
                     options=dict(initial_simplex=[x0, x0 + [0.004, 0, 0], x0 + [0, 0.004, 0], x0 + [0, 0, 0.02]],
                                  xatol=2e-4, fatol=1e-5, maxiter=120))
        fine = FixtureFitter([(cam, mask, valid.astype(np.uint8))], scale=1.0)
        x1 = r.x
        r = minimize(fine.cost, x1, method="Nelder-Mead",
                     options=dict(initial_simplex=[x1, x1 + [0.0015, 0, 0], x1 + [0, 0.0015, 0], x1 + [0, 0, 0.006]],
                                  xatol=1e-4, fatol=1e-5, maxiter=120))
        x, y, yaw = r.x
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = x - (c * bx - s * by), y - (s * bx + c * by)
        moved = math.hypot(x - prior.fixture_xy[0], y - prior.fixture_xy[1])
        # how much of the fixture the view constrains: visible, unoccluded share of its projected silhouette
        from .fixture import render_fixture
        from .kit import fixture_points
        full = 0.0
        for pts in fixture_points(*r.x):
            uv, zc = cam.project(pts)
            if (zc > 0.01).all():
                full += cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))
        seen = np.count_nonzero(render_fixture(cam, r.x).astype(bool) & valid)
        frac = float(np.clip(seen / max(full, 1.0), 0.0, 1.0))
        conf = float(np.clip(1.0 - 4.0 * r.fun, 0.0, 1.0) * np.clip((frac - 0.3) / 0.4, 0.0, 1.0)) \
            if moved < 0.03 else 0.0
        _DEFAULT.notes.append(f"refine_fixture {time.time() - t0:.3f}s cost {r.fun:.3f} seen {frac:.2f} "
                              f"moved {moved * 1000:.1f} mm")
        return np.array([x, y]), float(math.atan2(math.sin(yaw), math.cos(yaw))), conf
    except Exception as exc:  # noqa: BLE001
        if _DEFAULT is not None:
            _DEFAULT.notes.append(f"refine_fixture failed: {exc!r}")
        return np.asarray(prior.fixture_xy, float), float(prior.fixture_yaw), 0.0
