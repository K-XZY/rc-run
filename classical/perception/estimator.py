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
from .fixture import cyan_mask, fill_holes, fit_fixture, render_fixture
from .geometry import Camera, wrap
from .segnet import KIND_CLASS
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


def _restats(lab: np.ndarray, n: int):
    stats = np.zeros((n, 5), np.int32)
    cents = np.zeros((n, 2))
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) == 0:
            continue
        stats[i] = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs))
        cents[i] = (xs.mean(), ys.mean())
    return stats, cents


def _split_round(labels, n, lab, stats, cents, min_area):
    """Touching nuts or washers of one kind form one blob with two distance-transform peaks (two discs): split it
    by a watershed from those peaks. Bolt blobs are left alone (their ridge has many peaks)."""
    out = lab.copy()
    next_id = n
    changed = False
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 4 * min_area:
            continue
        comp = lab[y:y + bh, x:x + bw] == i
        win_l = labels[y:y + bh, x:x + bw]
        if np.count_nonzero(comp & (win_l == 3)) > 0.3 * area:
            continue
        filled = np.zeros((bh + 2, bw + 2), np.uint8)
        cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(filled[1:-1, 1:-1], cnts, -1, 1, -1)
        dt = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
        dmax = float(dt.max())
        if dmax < 2.5:
            continue
        peaks = (dt == cv2.dilate(dt, np.ones((5, 5), np.uint8))) & (dt >= 0.6 * dmax)
        py, px = np.nonzero(peaks)
        if len(px) < 2:
            continue
        # keep peaks farther apart than the largest disc radius (one disc's plateau gives close peaks)
        order = np.argsort(-dt[py, px])
        keep = []
        for k in order:
            if all(np.hypot(px[k] - px[j], py[k] - py[j]) > 1.5 * dmax for j in keep):
                keep.append(k)
        if len(keep) < 2:
            continue
        markers = np.zeros(filled.shape, np.int32)
        for m_i, k in enumerate(keep[:3]):
            markers[py[k], px[k]] = m_i + 1
        rgb = cv2.cvtColor((filled * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(rgb, cv2.dilate(markers.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.int32))
        markers = markers[1:-1, 1:-1]
        sub = out[y:y + bh, x:x + bw]
        parts_ok = [np.count_nonzero(comp & (markers == m_i + 1)) >= min_area for m_i in range(len(keep[:3]))]
        if sum(parts_ok) < 2:
            continue
        changed = True
        sub[comp] = 0
        for m_i in range(len(keep[:3])):
            region = comp & (markers == m_i + 1)
            if np.count_nonzero(region) >= min_area:
                sub[region] = next_id
                next_id += 1
    if not changed:
        return n, lab, stats, cents
    stats2, cents2 = _restats(out, next_id)
    return next_id, out, stats2, cents2


def _split_by_kind(labels, n, lab, stats, cents, min_area):
    """Touching parts of different kinds (a clutter nut against a bolt) form one blob: split a blob in which two
    kinds each hold a substantial share into per-kind blobs (minor speckle goes to the majority kind)."""
    out = lab.copy()
    next_id = n
    changed = False
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 3 * min_area:
            continue
        win_l = labels[y:y + bh, x:x + bw]
        comp = lab[y:y + bh, x:x + bw] == i
        counts = {k: int(np.count_nonzero(comp & (win_l == k))) for k in (3, 4, 5)}
        major = [k for k, c in counts.items() if c >= max(40, 0.2 * area)]
        if len(major) < 2:
            continue
        cls = win_l.copy()
        best = max(major, key=lambda k: counts[k])
        cls[comp & ~np.isin(cls, major)] = best
        changed = True
        sub = out[y:y + bh, x:x + bw]
        sub[comp] = 0
        for k in major:
            m = (comp & (cls == k)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            nn, ll, ss, _cc = cv2.connectedComponentsWithStats(m, connectivity=8)
            for j in range(1, nn):
                if ss[j, 4] >= min_area:
                    sub[ll == j] = next_id
                    next_id += 1
    if not changed:
        return n, lab, stats, cents
    n2, lab2, stats2, cents2 = next_id, out, None, None
    stats2 = np.zeros((n2, 5), np.int32)
    cents2 = np.zeros((n2, 2))
    for i in range(1, n2):
        ys, xs = np.nonzero(lab2 == i)
        if len(xs) == 0:
            continue
        stats2[i] = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs))
        cents2[i] = (xs.mean(), ys.mean())
    return n2, lab2, stats2, cents2


def detections(cam_name: str, labels: np.ndarray, roi: np.ndarray | None = None, margin: int = 10,
               min_area: int = 12, split_kinds: bool | None = None, split_round: bool | None = None) -> list[Det]:
    part = (labels >= 3)
    if roi is not None:
        part &= roi
    occl = (labels == 1) | (labels == 2)
    occl_d = cv2.dilate(occl.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(part.astype(np.uint8), connectivity=8)
    if SPLIT_KINDS if split_kinds is None else split_kinds:
        n, lab, stats, cents = _split_by_kind(labels, n, lab, stats, cents, min_area)
    if (SPLIT_ROUND if split_round is None else split_round) and cam_name == "wrist":
        # near top-down a disc stays a disc (side views flatten it)
        n, lab, stats, cents = _split_round(labels, n, lab, stats, cents, min_area)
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
        det.extra = {"fixture": fix_w, "cls": labels[y0:y1, x0:x1]}
        out.append(det)
    return out


def iou_cost(cam: Camera, det: Det, pieces, shift=None) -> float:
    if (SOFT_FIT or det.extra.get("use_soft")) and shift is None:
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


SPLIT_KINDS = False  # a bolt's head is often labelled "nut": the per-kind split cut bolts in two (stress regressions)
SPLIT_ROUND = False  # watershed split: +found but +30 false parts on the regression sets
DROP_LEFT_ONLY = False  # dropped real parts (found 1109 -> 1074); the phantoms came from the robot calibration
WASHER_CIRCLE_FIT = False  # oracle-seg test: circle fit 0.62 mm median vs 0.13 for the 3-D silhouette fit
SMALL_BLOB_PX = 0  # both-kind fits for small rings: identity 449 -> 428 of 461 on the stress sets, off
SPLIT_RESIDUAL = True
HAND_OPEN_MIN = 0.95        # below this gripper reading at step 0 the HOME finger mask is widened by the net's hand
REAL_DETECT = True          # sim-vs-real detector at step 0 (real.detect_real)
REAL_FIXTURE_NOMINAL = False  # real cell: force the fixture to cell.json nominal instead of measuring it
REAL_KEEP_UNSEEN = False      # real: keep tripod blobs where the wrist sees nothing: off, 5 -> 28 false parts on 75 real episodes, +0 found
REAL_LEFT_ONLY_OK = False     # real: keep left-tripod-only parts: off, 5 -> 39 false parts on 75 real episodes, +0 found
REAL_CLIPPED_WRIST_RULE = True  # real: a frame-cut wrist blob neither decides the size nor duplicates a tripod part
REIDENTIFY_MARGIN = 0.05
REFINE_SPLIT_ROUND = True
REFINE_SOFT = True  # soft-probability polish: washers 0.20 -> 0.16 mm, nut p95 1.06 -> 0.84, bolt p95 1.05 -> 0.98; ~0.1 s
REFINE_KIND_PENALTY = 0.03
REFINE_HALF_RES = False  # full resolution: hover bolts xy 0.70 -> 0.54 mm mean, same time
REFINE_RESIDUAL = True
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
    def __init__(self, segmenter=None, calibrate: bool = True, on_fixture: bool = True, robot_target: bool = False):
        self.segmenter = segmenter
        self.calibrate = calibrate
        self.robot_target = robot_target
        self._robot_masks: dict = {}
        self._labels: dict = {}
        self.on_fixture = on_fixture
        self.robot_wrist = _robot_mask_wrist()
        self._roi = {}
        self.notes: list[str] = []
        self.real = False
        self._refine_cams = None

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
        from .cameras import HOME_Q
        at_home = q is None or np.allclose(np.asarray(q, float), HOME_Q, atol=2e-3)
        # sim or real cell: decided once at step 0 (arm at HOME), then carried by the prior
        maybe_real = False
        if prior is not None:
            real = bool(getattr(prior, "real", False))
            maybe_real = bool(getattr(prior, "maybe_real", False)) or real
        elif REAL_DETECT and (q is None or np.allclose(np.asarray(q, float), HOME_Q, atol=0.03)):
            from .real import detect_real, MAYBE_VIOLET, MAYBE_YELLOW
            try:
                real, feats = detect_real(images)
                # either cue alone (the real perception path still needs both): 613 sim frames reach at most
                # violet 0.0006 / yellow 0.0005, the thresholds are 13x / 6x above that
                maybe_real = bool(real or feats["violet"] >= MAYBE_VIOLET or feats["yellow"] >= MAYBE_YELLOW)
                self.notes.append(f"real detector {feats} -> {real} (maybe {maybe_real})")
            except Exception as exc:  # noqa: BLE001
                real, maybe_real = False, True
                self.notes.append(f"real detector failed: {exc!r}")
        else:
            real = False
        self.real = real
        self.maybe_real = maybe_real
        labels = self.segment({c: images[c] for c in CAMS})
        if real:
            from . import real as R
            for c in ("left", "right"):
                cams[c] = Camera.from_mujoco(*R.REAL_SIDE_POSES[c], SIDE_FOVY)
            labels = {c: R.real_part_filter(images[c], labels[c], cams[c]) for c in CAMS}
            prior_fx = (tuple(prior.fixture_xy) + (prior.fixture_yaw,)) if prior is not None else FIX_NOMINAL
            cyan = {c: fill_holes(R.real_cyan_mask(images[c], R.expected_fixture(cams[c], prior_fx, 80))) for c in CAMS}
        else:
            # fixture pixels: HSV cyan OR the segmenter's fixture class (robust to dark or tinted light)
            cyan = {c: fill_holes((cyan_mask(images[c]) | (labels[c] == 1)).astype(np.uint8)) for c in CAMS}
        valid_w = (~cv2.dilate(self.robot_wrist.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                   ).astype(np.uint8)
        grip = None if proprio is None else proprio.get("gripper")
        # the HOME finger mask is for a fully open hand (sim reads ~1.0); the real hand reads ~0.80 open, its
        # fingers stand further in: then the net's robot pixels count as the hand too, and wrist part pixels on
        # or next to the hand do not count
        # real mode only: in sim the hand opens to ~1.0, and a sim resync's re-estimate (prior None, the hand
        # possibly closed) must stay exactly as it was
        partly_closed = bool(real) and grip is not None and float(grip) < HAND_OPEN_MIN
        if partly_closed and prior is None:
            hand = cv2.dilate(((labels["wrist"] == 2) | self.robot_wrist).astype(np.uint8),
                              np.ones((9, 9), np.uint8)).astype(bool)
            valid_w = (valid_w.astype(bool) & ~hand).astype(np.uint8)
            lab = labels["wrist"].copy()
            lab[hand & (lab >= 3)] = 0
            labels["wrist"] = lab
            self.notes.append(f"hand reads {float(grip):.2f}: hand pixels from the net excluded")
        if real:
            valid_w = (valid_w.astype(bool) & ~cv2.dilate(((labels["wrist"] == 2) | (labels["wrist"] >= 3)).astype(
                np.uint8), np.ones((7, 7), np.uint8)).astype(bool)).astype(np.uint8)
        if prior is not None:
            # mid-episode: the fixture never moves and the tripods neither; keep the step-0 estimate of both
            fx, fy, fyaw = float(prior.fixture_xy[0]), float(prior.fixture_xy[1]), float(prior.fixture_yaw)
            for c in ("left", "right"):
                if c in (prior.cameras or {}):
                    cams[c] = Camera.from_mujoco(prior.cameras[c][0], prior.cameras[c][1], SIDE_FOVY)
        elif real and REAL_FIXTURE_NOMINAL:
            fx, fy, fyaw = FIX_NOMINAL
        else:
            try:
                if real:  # around nominal: the real fixture stands at its nominal spot (cm off in robot frame)
                    fx, fy, fyaw, fcost = fit_fixture([(cams["wrist"], cyan["wrist"], valid_w)], init_xy=FIX_NOMINAL[:2],
                                                      yaw0=FIX_NOMINAL[2], yaw_span=math.radians(20))
                else:
                    fx, fy, fyaw, fcost = fit_fixture([(cams["wrist"], cyan["wrist"], valid_w)])
            except Exception as exc:  # noqa: BLE001
                self.notes.append(f"fixture fit failed: {exc!r}")
                fx, fy, fyaw = FIX_NOMINAL
        fixture = (fx, fy, fyaw)
        # side cameras: fixture silhouette (pose from the wrist view); real tripods are fixed and calibrated offline
        self._robot_masks = {c: (labels[c] == 2) if (at_home and self.robot_target) else None for c in ("left", "right")}
        if self.calibrate and prior is None and not real:
            for c in ("left", "right"):
                try:
                    if cyan[c].sum() > 500:
                        cams[c], _ = calibrate_side(cams[c], cyan[c], fixture, robot_mask=self._robot_masks[c])
                except Exception as exc:  # noqa: BLE001
                    self.notes.append(f"{c} calibration failed: {exc!r}")
        if real and prior is None:
            # real, step 0: nothing sits on the fixture yet, and its pale tray floor, lettering and pockets are what
            # the sim-trained net mistakes for parts; part pixels on or right next to the fixture do not count
            for c in CAMS:
                on_fix = cv2.dilate(cyan[c], np.ones((9, 9), np.uint8)).astype(bool)
                if c == "wrist":
                    on_fix |= cv2.dilate(render_fixture(cams[c], fixture), np.ones((9, 9), np.uint8)).astype(bool)
                lab = labels[c].copy()
                lab[on_fix & (lab >= 3)] = 0
                # the fixture's faces seen edge-on (lettering, tray wall) poke out of the box outline: a part blob
                # lying mostly in a 25 px band around the fixture is the fixture
                zone = cv2.dilate(on_fix.astype(np.uint8), np.ones((51, 51), np.uint8)).astype(bool)
                n, cc, stats, _c = cv2.connectedComponentsWithStats((lab >= 3).astype(np.uint8), connectivity=8)
                for i in range(1, n):
                    comp = cc == i
                    if np.count_nonzero(comp & zone) > 0.6 * stats[i, 4]:
                        lab[comp] = 0
                labels[c] = lab
        parts = []
        try:
            dets = {c: detections(c, labels[c]) for c in CAMS}
            parts, fits = self._parts(cams, dets, fixture, labels)
            if self.calibrate and prior is None and not real and any(f["wrist"] for f in fits):
                parts = self._second_pass(cams, cyan, dets, fits, fixture)
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"parts failed: {exc!r}")
        return SceneEstimate(fixture_xy=np.array([fx, fy]), fixture_yaw=fyaw, parts=parts,
                             cameras={c: (cams[c].t.copy(), cams[c].mujoco_quat()) for c in ("left", "right")},
                             seconds=time.time() - t0, real=real, maybe_real=maybe_real)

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
        self._labels = labels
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
        if getattr(self, "real", False) and REAL_CLIPPED_WRIST_RULE:
            keep = []
            for cl in clusters:
                if len(cl) == 1 and cl[0].cam == "wrist" and cl[0].clipped and any(
                        all(o.cam != "wrist" for o in other) and other[0].kind == cl[0].kind
                        and np.linalg.norm(other[0].world[:2] - cl[0].world[:2]) < 0.08 for other in clusters if other is not cl):
                    self.notes.append(f"real: dropped a frame-cut wrist blob beside a tripod-seen part at {np.round(cl[0].world, 3)}")
                    continue
                keep.append(cl)
            clusters = keep
        out, fits = [], []
        for cl in clusters:
            # a detection seen in one side view only, small, is likely noise
            if len(cl) == 1 and cl[0].cam != "wrist" and cl[0].area < 25:
                continue
            if not (REAL_KEEP_UNSEEN and getattr(self, "real", False)) and not any(d.cam == "wrist" for d in cl) \
                    and self._wrist_would_see(cams["wrist"], cl, labels):
                self.notes.append(f"dropped a side-only blob the wrist view should see at {np.round(cl[0].world, 3)}")
                continue
            weak_real = False
            if getattr(self, "real", False) and not any(d.cam == "wrist" for d in cl) and len({d.cam for d in cl}) < 2:
                # real: a part should be seen by the wrist or by both tripods; the high right tripod alone is kept
                # (weak, conf halved: the look pose re-measures it), the grazing left tripod alone is not
                if (cl[0].cam != "right" and not REAL_LEFT_ONLY_OK) or cl[0].area < 60:
                    self.notes.append(f"real: dropped a single-tripod blob at {np.round(cl[0].world, 3)}")
                    continue
                weak_real = True
            if DROP_LEFT_ONLY and len(cl) == 1 and cl[0].cam == "left":
                # the low left tripod alone: under tripod jitter its rays land centimetres off, and a part seen
                # only there is usually another view's part placed elsewhere (a phantom); the wrist look finds
                # the real ones
                self.notes.append(f"dropped a left-only blob at {np.round(cl[0].world, 3)}")
                continue
            r = self._safe_fit(cams, cl, fixture)
            if r is None or r[1].cost > 0.6:
                continue
            if weak_real:
                r[0].conf *= 0.5
            if SPLIT_RESIDUAL and r[2]:
                try:
                    second = self._split_residual(cams, cl, r, fixture)
                except Exception as exc:  # noqa: BLE001
                    self.notes.append(f"residual split failed: {exc!r}")
                    second = None
                if second is not None:
                    r, r2 = second
                    out.append(r2[0])
                    fits.append(dict(est=r2[0], hyp=r2[1], cluster=r2[3], wrist=r2[2]))
            out.append(r[0])
            fits.append(dict(est=r[0], hyp=r[1], cluster=cl, wrist=r[2]))
        return self._dedupe(out, extra, fixture), fits

    def _split_residual(self, cams, cl, r, fixture):
        """Two touching parts of one kind form one blob: if the best single part leaves a large part of the wrist
        blob unexplained, fit a second part on that residual and refit the first without it."""
        d = next((d for d in cl if d.cam == "wrist" and not d.clipped), None)
        if d is None:
            return None
        model = render(cams["wrist"], r[1].pieces(fixture), d.x0, d.y0, d.w, d.h)
        model = cv2.dilate(model, np.ones((5, 5), np.uint8)).astype(bool)
        resid = (d.mask & ~model).astype(np.uint8)
        resid = cv2.morphologyEx(resid, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(resid, connectivity=8)
        if n < 2:
            return None
        j = 1 + int(np.argmax(stats[1:, 4]))
        if stats[j, 4] < max(60, 0.25 * d.area):
            return None
        rm = lab == j
        d2 = Det(d.cam, d.kind, d.kind_prob, d.x0, d.y0, d.w, d.h, rm, d.care & ~(d.mask & ~rm), int(rm.sum()),
                 np.array([cents[j][0] + d.x0, cents[j][1] + d.y0]), False)
        d2.extra = {"fixture": d.extra.get("fixture")}
        r2 = self._safe_fit(cams, [d2], fixture)
        if r2 is None or r2[1].cost > 0.45:
            return None
        # the first part again, without the second's pixels
        m2 = cv2.dilate(render(cams["wrist"], r2[1].pieces(fixture), d.x0, d.y0, d.w, d.h),
                        np.ones((3, 3), np.uint8)).astype(bool)
        d1 = Det(d.cam, d.kind, d.kind_prob, d.x0, d.y0, d.w, d.h, d.mask & ~m2, d.care & ~(d.mask & m2),
                 int((d.mask & ~m2).sum()), d.centroid, False)
        d1.extra = {"fixture": d.extra.get("fixture")}
        r1 = self._safe_fit(cams, [d1] + [o for o in cl if o is not d], fixture)
        if r1 is None:
            return None
        self.notes.append(f"split a touching pair: {r1[0].part} + {r2[0].part}")
        return r1, (r2[0], r2[1], r2[2], [d2])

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
        # parts the wrist sees first: a side-only estimate of the same kind within 6 cm of one is that part again,
        # placed off by the tripod's back-projection (a tall part's height, a calibration error)
        cands.sort(key=lambda e: (0 if "wrist" in (e.views or []) else 1, -e.conf))
        for e in cands:
            if "wrist" not in (e.views or ["wrist"]) and any(
                    "wrist" in (o.views or []) and KIT[o.part].kind == KIT[e.part].kind
                    and np.linalg.norm(o.pos[:2] - e.pos[:2]) < 0.06 for o in out):
                self.notes.append(f"dropped side-only {e.part}: a wrist-seen {KIT[e.part].kind} is within 6 cm")
                continue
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
            if not any(d.cam == "wrist" for d in cl) and self._wrist_sees_floor(cams["wrist"], cl, self._labels):
                # the wrist view sees that patch of tray floor bare: the side blob is something else (a seated
                # bolt's head behind the tray, a part on the wall)
                self.notes.append("dropped a side-only tray blob the wrist view sees bare")
                continue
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
    def _wrist_sees_floor(cam: Camera, cl: list, labels: dict, margin: int = 15) -> bool:
        lab = (labels or {}).get("wrist")
        if lab is None:
            return False
        w = np.mean([d.world for d in cl], axis=0)
        uv, z = cam.project(w[None])
        u, v = uv[0]
        if z[0] <= 0 or not (margin <= u < cam.w - margin and margin <= v < cam.h - margin):
            return False
        r = 6
        win = lab[int(v) - r:int(v) + r + 1, int(u) - r:int(u) + r + 1]
        return not np.any((win == 2) | (win >= 3)) and float(np.mean(win == 1)) > 0.7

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
        kinds = {kind}
        if part_ids is None and kind in ("nut", "washer"):
            # a small ring is hard to call nut or washer from its pixels: let both kinds' models compete (the
            # side views' heights separate a 11-31 mm nut from a 2.5-5 mm washer)
            tot = max(sum(prob.values()), 1e-9)
            if max(d.area for d in cl) < SMALL_BLOB_PX:
                kinds = {"nut", "washer"}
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
        if getattr(self, "real", False) and REAL_CLIPPED_WRIST_RULE:
            # real: a blob cut by the frame edge looks like a shorter part; it must not pick the size
            shape_views = [d for d in shape_views if not (d.cam == "wrist" and d.clipped)]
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
            if p.kind not in kinds or (part_ids is not None and pid not in part_ids):
                continue
            starts = {"bolt": ("lying", "standing", "leaning"), "nut": ("lying", "on_edge"), "washer": ("lying",)}[p.kind]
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
                elif p.kind == "bolt" and st == "lying":
                    seeds = [np.array([*xy0, yaw0]), np.array([*xy0, yaw0 + math.pi])]
                    steps = np.array([0.004, 0.004, math.radians(8)])
                elif p.kind == "nut" and st == "lying":
                    seeds = [np.array([*xy0, yaw0 + a]) for a in (0.0, math.radians(20), math.radians(40))]
                    steps = np.array([0.003, 0.003, math.radians(8)])
                elif p.kind == "nut":  # on edge: axis along yaw; the long side of the footprint is across it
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
               radius: float = 0.06, reidentify: bool = False) -> SceneEstimate:
        """Re-fit the prior's parts in the current views (arm anywhere; the wrist camera by FK). Parts keep the
        prior's order and identity; pose, start and conf are updated. A part not found keeps its prior pose with
        conf 0. `focus`: a kit part id, a part index, or None for every part.

        The wrist view goes first (exact camera; at hover range it is segmented at half resolution); the side
        views are segmented only for parts the wrist view does not fit well."""
        import copy
        t0 = time.time()
        self.notes = []
        self.real = bool(getattr(prior, "real", False))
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
        self._refine_cams = cams
        near = min(float(np.linalg.norm(cams["wrist"].t - prior.parts[i].pos)) for i in idx)
        # nuts need their hex outline sharp for the yaw: full resolution; other parts at half resolution up close
        nut = any(KIT[prior.parts[i].part].kind == "nut" for i in idx)
        half = REFINE_HALF_RES and near < 0.35 and not nut
        self._refine_segment(images, ("wrist",), dets, 0.5 if half else 1.0)
        results = {i: self._refine_one(cams, dets, prior.parts[i], fixture, radius, reidentify) for i in idx}
        pending = [i for i in idx if results[i] is None or results[i][1] > 0.3]
        if pending and all(c in images for c in ("left", "right")):
            self._refine_segment(images, ("left", "right"), dets, 1.0)
            for i in pending:
                r = self._refine_one(cams, dets, prior.parts[i], fixture, radius, reidentify)
                if r is not None and (results[i] is None or r[1] < results[i][1]):
                    results[i] = r
        for i in idx:
            r = results[i]
            if r is None:
                out.parts[i].conf = 0.0
                continue
            est, cost = r
            if est.part != out.parts[i].part:
                self.notes.append(f"refine re-identified part {i}: {out.parts[i].part} -> {est.part}")
                out.parts[i].part = est.part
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
            arr, prob = self.segmenter([images[c] for c in views], scale=scale, probs=REFINE_SOFT and scale == 1.0)
            labs = {c: arr[k] for k, c in enumerate(views)}
        if getattr(self, "real", False) and self._refine_cams is not None:
            from .real import real_part_filter
            labs = {c: real_part_filter(images[c], labs[c], self._refine_cams[c]) for c in views}
        for k, c in enumerate(views):
            # refine fits one known part: splitting touching rings costs no false parts here
            dets[c] = detections(c, labs[c], split_round=REFINE_SPLIT_ROUND)
            if REFINE_SOFT and not hasattr(self.segmenter, "label_views") and prob is not None:
                pp = prob[k, 3:].astype(np.float32).sum(0)  # P(any part) per pixel
                for d in dets[c]:
                    win = pp[d.y0:d.y0 + d.h, d.x0:d.x0 + d.w].copy()
                    # pixels of other blobs in the window are not this part
                    win[~d.care] = 0.0
                    win[~cv2.dilate(d.mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = 0.0
                    d.extra["soft"] = win

    def _soft_polish(self, cams, cl, fixture, r):
        """Polish the hard-silhouette fit on the segmenter's part probability (sub-pixel edges); kept only when it
        stays within 2 mm of the hard fit (a neighbour's probability must not pull it away)."""
        views = [d for d in cl if d.cam == "wrist" and "soft" in d.extra]
        if not views:
            return r
        est, h, wrist = r[0], r[1], r[2]
        if h.start == "leaning" or h.base != "table":
            return r
        p0 = np.asarray(h.params, float)

        def cost(prm):
            pcs = world_pieces(h.part, h.start, *prm)
            return sum(soft_iou_cost(cams[d.cam], d, pcs) for d in views) / len(views)

        steps = np.array([0.0008, 0.0008, math.radians(2.0)])
        res = minimize(cost, p0, method="Nelder-Mead",
                       options=dict(initial_simplex=[p0] + [p0 + np.eye(3)[i] * steps[i] for i in range(3)],
                                    xatol=2e-5, fatol=1e-6, maxiter=150))
        if np.linalg.norm(res.x[:2] - p0[:2]) > 0.002:
            return r
        h2 = Hyp(h.part, h.start, res.x, h.cost, h.base)
        pos, quat = h2.pose(fixture)
        est2 = PartEstimate(part=est.part, pos=np.asarray(pos, float), quat=np.asarray(quat, float), start=est.start,
                            conf=est.conf, in_seat=est.in_seat, views=est.views)
        return (est2, h2, wrist) + tuple(r[3:])

    @staticmethod
    def _washer_centre(cam: Camera, d: Det, p) -> np.ndarray | None:
        """Sub-pixel washer centre: a least-squares circle through its outer contour, back-projected onto the
        plane of its top face. Contour points next to occluders or other parts are left out."""
        if d.area < 250:
            return None
        cnts, _ = cv2.findContours(d.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)[:, 0, :]
        bad = cv2.dilate((~d.care).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        h, w = d.mask.shape
        keep = ~bad[np.clip(c[:, 1], 0, h - 1), np.clip(c[:, 0], 0, w - 1)]
        img_edge = (c[:, 0] + d.x0 <= 1) | (c[:, 1] + d.y0 <= 1) | (c[:, 0] + d.x0 >= cam.w - 2) | (c[:, 1] + d.y0 >= cam.h - 2)
        keep &= ~img_edge
        if keep.sum() < 20:
            return None
        uv = c[keep].astype(float) + [d.x0, d.y0]
        P = cam.to_plane(uv, p.thickness)[:, :2]
        A = np.column_stack([2 * P, np.ones(len(P))])
        bvec = (P ** 2).sum(1)
        sol, *_ = np.linalg.lstsq(A, bvec, rcond=None)
        cx, cy = sol[0], sol[1]
        rad = math.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0))
        if abs(rad - 0.5 * p.outer_diameter) > 0.15 * 0.5 * p.outer_diameter:
            return None
        return np.array([cx, cy])

    @staticmethod
    def _keep_kind(d: Det, kind: str) -> Det:
        """A ring merged with a part of another kind (a washer against a nut): keep the pixels the net gives the
        ring's kind; the rest of the blob does not count."""
        cls = d.extra.get("cls")
        if cls is None or d.kind_prob.get(kind, 1.0) > 0.85:
            return d
        k = KIND_CLASS[kind]
        own = d.mask & (cls == k)
        own = cv2.morphologyEx(own.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool) & d.mask
        if own.sum() < 0.2 * d.area or own.sum() < 30:
            return d
        n, lab, stats, _c = cv2.connectedComponentsWithStats(own.astype(np.uint8), connectivity=8)
        if n > 2:  # the largest piece of the ring's kind
            own = lab == 1 + int(np.argmax(stats[1:, 4]))
        d2 = Det(d.cam, kind, {kind: 1.0}, d.x0, d.y0, d.w, d.h, own, d.care & ~(d.mask & ~own), int(own.sum()),
                 np.array([np.nonzero(own)[1].mean() + d.x0, np.nonzero(own)[0].mean() + d.y0]), d.clipped)
        d2.extra = dict(d.extra)
        return d2

    def _refine_one(self, cams, dets, pp: PartEstimate, fixture, radius, reidentify: bool = False):
        """-> (PartEstimate, cost) or None (not found, or a poor fit)."""
        kind = KIT[pp.part].kind
        cl = []
        for c, ds in dets.items():
            best, bd = None, radius + REFINE_KIND_PENALTY
            for d in ds:
                w = cams[c].to_plane(d.centroid[None], _KIND_Z[kind])[0]
                dist = float(np.linalg.norm(w[:2] - pp.pos[:2]))
                if dist > radius:
                    continue
                # a blob the net calls another kind (a nut next to the washer) is a worse match than its distance
                score = dist + REFINE_KIND_PENALTY * (1.0 - d.kind_prob.get(kind, 0.0))
                if score < bd:
                    best, bd = d, score
            if best is not None:
                cl.append(best)
        if not cl:
            return None
        if kind in ("nut", "washer"):
            cl = [self._keep_kind(d, kind) for d in cl]
        r = self._safe_fit(cams, cl, fixture, part_ids=[pp.part], prior=pp, use_clipped=True)
        if r is not None and REFINE_RESIDUAL:
            # a touching neighbour merged into the blob pulls the fit: leave out what the fit does not explain
            d = next((d for d in cl if d.cam == "wrist"), None)
            if d is not None:
                model = render(cams["wrist"], r[1].pieces(fixture), d.x0, d.y0, d.w, d.h)
                if d.area > 1.3 * max(int(model.sum()), 1):
                    near = cv2.dilate(model, np.ones((7, 7), np.uint8)).astype(bool)
                    extra = d.mask & ~near
                    if extra.sum() > 0.15 * d.area:
                        d2 = Det(d.cam, d.kind, d.kind_prob, d.x0, d.y0, d.w, d.h, d.mask & near, d.care & ~extra,
                                 int((d.mask & near).sum()), d.centroid, d.clipped)
                        d2.extra = {"fixture": d.extra.get("fixture")}
                        r2 = self._safe_fit(cams, [d2] + [o for o in cl if o is not d], fixture, part_ids=[pp.part],
                                            prior=pp, use_clipped=True)
                        if r2 is not None:
                            r = r2
        if r is not None and REFINE_SOFT:
            r = self._soft_polish(cams, cl, fixture, r)
        if reidentify and r is not None:
            # close up the size is clear: let the other kit parts of the kind compete; switch only on a clear win
            kind = KIT[pp.part].kind
            others = [pid for pid, q in KIT.items() if q.kind == kind]
            r_all = self._safe_fit(cams, cl, fixture, part_ids=others, prior=pp, use_clipped=True)
            if r_all is not None and r_all[0].part != pp.part and r_all[1].cost < r[1].cost - REIDENTIFY_MARGIN:
                r = r_all
        if r is None:
            return None
        moved = float(np.linalg.norm(r[0].pos[:2] - pp.pos[:2]))
        if r[1].cost > 0.45 or moved > radius:
            self.notes.append(f"refine {pp.part}: poor fit (cost {r[1].cost:.2f}, moved {moved * 1000:.0f} mm)")
            return None
        if KIT[pp.part].kind == "washer" and WASHER_CIRCLE_FIT:
            d = next((d for d in cl if d.cam == "wrist"), None)
            if d is not None:
                c = self._washer_centre(cams["wrist"], d, KIT[pp.part])
                if c is not None and np.linalg.norm(c - r[0].pos[:2]) < 0.004:
                    r[0].pos = np.array([c[0], c[1], r[0].pos[2]])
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


def refine(images: dict, proprio: dict, prior: SceneEstimate, focus=None, reidentify: bool = False) -> SceneEstimate:
    """Never raises: on any failure it returns the prior with every refined part's conf set to 0.
    `reidentify`: a refined part may change kit id within its kind when another size fits clearly better
    (use close up, e.g. at the hover over a washer); default keeps the prior's identity."""
    global _DEFAULT
    try:
        if _DEFAULT is None:
            _DEFAULT = SceneEstimator()
        return _DEFAULT.refine(images, proprio, prior, focus, reidentify=reidentify)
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
        if getattr(prior, "real", False):
            from .real import expected_fixture, real_cyan_mask
            mask = fill_holes(real_cyan_mask(img, expected_fixture(
                cam, (float(prior.fixture_xy[0]), float(prior.fixture_xy[1]), float(prior.fixture_yaw)), 60)))
        else:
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
