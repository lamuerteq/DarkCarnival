"""Per-frame crate (lid) tracking for the overlay / ESP layer.

This module is an additional per-frame processing layer: game logic
(``Session`` / ``Watcher``) does not depend on it.  It detects lid-like
blobs on the *full* frame (the camera may move crates outside the nominal
``grid.roi``), attaches them to the 24-slot grid through a homography and
returns the currently visible crates in frame pixel coordinates.

Typical use::

    tracker = CrateTracker(grid)
    state = tracker.update(frame)       # decode thread
    for slot, (x, y) in tracker.state.points.items():
        ...                             # UI thread draws at frame pixels

Every ``update`` publishes a fresh ``TrackerState`` snapshot with fresh
dicts, so readers never observe half-updated data.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .vision import Grid
from .constants import (
    CRATE_AREA_MAX_FACTOR, CRATE_AREA_MIN_FACTOR, CRATE_ASPECT_MAX,
    CRATE_ASPECT_MIN, CRATE_EARLY_MAX_STEP, CRATE_LID_FILL_MIN,
    CRATE_LID_PINK_FRAC_MIN, CRATE_LID_S_LO, CRATE_LID_S_LO_FRAC_MIN,
    CRATE_LID_S_MEAN_MAX, CRATE_LOW_SIDE_MAX, CRATE_LOW_SIDE_MIN,
    CRATE_LOW_SUPPORT_POINTS, CRATE_LOW_SUPPORT_SPREAD, CRATE_MATCH_MIN_PX,
    CRATE_MATCH_SIDE_FACTOR, CRATE_MAX_BBOX_FACTOR, CRATE_MIN_BLOB_AREA,
    CRATE_MIN_VISIBLE, CRATE_PRIMARY_COMMIT_MIN, CRATE_PRIO_PRIMARY,
    CRATE_PRIO_SIM, CRATE_PRIO_STATIC, CRATE_PRIO_VOTING, CRATE_RANSAC_MIN_PX,
    CRATE_RANSAC_SIDE_FACTOR, CRATE_ROI_MARGIN_SIDE, CRATE_ROI_MAX_FRAC,
    CRATE_SCALE_MAX, CRATE_SCALE_MIN, CRATE_SCALE_SPREAD_MAX,
    CRATE_SIDE_RATIO_MAX, CRATE_SIDE_RATIO_MIN, CRATE_SIM_BATCH,
    CRATE_SIM_COMPAT_CHUNK, CRATE_SIM_DIST_HI, CRATE_SIM_DIST_LO,
    CRATE_SIM_MAX_CAND, CRATE_SIM_MAX_PAIRS, CRATE_SIM_MIN_ACCEPTED,
    CRATE_SIM_SCORE_MIN_PX, CRATE_SIM_SCORE_SIDE, CRATE_SIM_SEED,
    CRATE_SIM_SIDE_HI, CRATE_SIM_SIDE_LO, CRATE_SIM_TOP_K,
    CRATE_STEADY_EARLY_MIN, LID_S_MAX, LID_V_MAX, LID_V_MIN,
)

_OPEN_KERNEL = np.ones((3, 3), np.uint8)
# cv2.inRange is much faster than numpy boolean masks.  For 8-bit HSV:
# S < 100 -> 0..99, 45 < V < 170 -> 46..169, H is 0..179.
_LID_LO = (0, 0, LID_V_MIN + 1)
_LID_HI = (179, LID_S_MAX - 1, LID_V_MAX - 1)

_CC_ALGO = getattr(cv2, 'connectedComponentsWithStatsWithAlgorithm', None)
_CCL_FAST = getattr(cv2, 'CCL_SPAGHETTI', None)

# Пороги и параметры трекера — из constants.py (CRATE_*); приватные имена
# модуля сохранены реэкспортом для тестов и совместимости.
# Candidate blob filter, relative to the nominal lid sizes (scaled to frame).
_AREA_MIN_FACTOR = CRATE_AREA_MIN_FACTOR        # min area = 0.2 * min_side^2
_AREA_MAX_FACTOR = CRATE_AREA_MAX_FACTOR        # max area = 4.0 * max_side^2
_ASPECT_MIN = CRATE_ASPECT_MIN                  # bbox width / height
_ASPECT_MAX = CRATE_ASPECT_MAX
_MAX_BBOX_FACTOR = CRATE_MAX_BBOX_FACTOR        # reject long / huge background blobs
_MIN_BLOB_AREA = CRATE_MIN_BLOB_AREA

# Appearance gate for candidate blobs.
_LID_S_LO = CRATE_LID_S_LO                      # "low saturation" pixel threshold
_LID_S_MEAN_MAX = CRATE_LID_S_MEAN_MAX          # mean saturation of a lid blob
_LID_S_LO_FRAC_MIN = CRATE_LID_S_LO_FRAC_MIN    # fraction of pixels with S < _LID_S_LO
_LID_PINK_FRAC_MIN = CRATE_LID_PINK_FRAC_MIN    # fraction with R >= G-1 and B >= G-1
_LID_FILL_MIN = CRATE_LID_FILL_MIN              # blob area / bbox area

# Detected lid side vs transform-predicted size.
_SIDE_RATIO_MIN = CRATE_SIDE_RATIO_MIN
_SIDE_RATIO_MAX = CRATE_SIDE_RATIO_MAX

# Fits supported by fewer points overfit (a homography has 8 DOF).
_LOW_SUPPORT_POINTS = CRATE_LOW_SUPPORT_POINTS
_LOW_SUPPORT_SPREAD = CRATE_LOW_SUPPORT_SPREAD
_LOW_SIDE_MIN = CRATE_LOW_SIDE_MIN
_LOW_SIDE_MAX = CRATE_LOW_SIDE_MAX

# Prediction -> detection matching.
_MATCH_SIDE_FACTOR = CRATE_MATCH_SIDE_FACTOR    # tolerance along the lid side ...
_MATCH_MIN_PX = CRATE_MATCH_MIN_PX              # ... but never below this (reference px)

# RANSAC homography / reprojection gate.
_RANSAC_MIN_PX = CRATE_RANSAC_MIN_PX
_RANSAC_SIDE_FACTOR = CRATE_RANSAC_SIDE_FACTOR

# Sanity limits for the fitted nominal-grid -> frame homography.
_SCALE_MIN = CRATE_SCALE_MIN
_SCALE_MAX = CRATE_SCALE_MAX
_SCALE_SPREAD_MAX = CRATE_SCALE_SPREAD_MAX

# Global similarity re-acquisition (pair-invariant RANSAC).
_SIM_SIDE_LO, _SIM_SIDE_HI = CRATE_SIM_SIDE_LO, CRATE_SIM_SIDE_HI
_SIM_DIST_LO, _SIM_DIST_HI = CRATE_SIM_DIST_LO, CRATE_SIM_DIST_HI
_SIM_SCORE_SIDE = CRATE_SIM_SCORE_SIDE          # inlier gate while scoring hypotheses
_SIM_SCORE_MIN_PX = CRATE_SIM_SCORE_MIN_PX
_SIM_BATCH = CRATE_SIM_BATCH
_SIM_TOP_K = CRATE_SIM_TOP_K                    # hypotheses verified with a full homography
_SIM_MAX_PAIRS = CRATE_SIM_MAX_PAIRS            # sampled compatible pair hypotheses
_SIM_COMPAT_CHUNK = CRATE_SIM_COMPAT_CHUNK      # slot-pair rows per compatibility block
_SIM_MIN_ACCEPTED = CRATE_SIM_MIN_ACCEPTED      # evidence needed for a global re-acquire
_SIM_MAX_CAND = CRATE_SIM_MAX_CAND              # skip search on extremely cluttered frames
_SIM_SEED = CRATE_SIM_SEED

# A strong tracked fit is trusted as-is.
_PRIMARY_COMMIT_MIN = CRATE_PRIMARY_COMMIT_MIN
# В фазе покоя (SETTLED/OPENING) основной трек можно принимать раньше.
_STEADY_EARLY_MIN = CRATE_STEADY_EARLY_MIN

# Steady-state detection window around the projected slots, in max lid sides.
_ROI_MARGIN_SIDE = CRATE_ROI_MARGIN_SIDE
_ROI_MAX_FRAC = CRATE_ROI_MAX_FRAC

# Extra guard for the early-commit shortcut.
_EARLY_MAX_STEP = CRATE_EARLY_MAX_STEP          # max slot displacement, in min spacing

_NO_PTS = np.zeros((0, 2), dtype=np.float64)
_NO_SIDE = np.zeros((0,), dtype=np.float64)
_NO_CLIP = np.zeros((0,), dtype=bool)

# Hypothesis priorities (higher wins when two hypotheses accept the same count).
_PRIO_STATIC = CRATE_PRIO_STATIC
_PRIO_PRIMARY = CRATE_PRIO_PRIMARY
_PRIO_VOTING = CRATE_PRIO_VOTING
_PRIO_SIM = CRATE_PRIO_SIM


@dataclass
class TrackerState:
    """Snapshot of the currently visible crates.

    points: slot index -> lid center in frame pixels (visible crates only).
    sides:  slot index -> estimated lid size in pixels at the current position.
    count:  ``len(points)``.
    homography: 3x3 nominal-grid -> frame transform, or ``None`` when empty.
    """

    points: dict[int, tuple[float, float]]
    sides: dict[int, float]
    count: int
    homography: np.ndarray | None


def _empty_state() -> TrackerState:
    return TrackerState(points={}, sides={}, count=0, homography=None)


def _as_bgr(frame: np.ndarray) -> np.ndarray | None:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3:
        return None
    channels = frame.shape[2]
    if channels == 3:
        return frame
    if channels == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return None


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
    """Apply homography H to (N, 2) points; None if degenerate/non-finite."""
    pts = np.asarray(pts, dtype=np.float64)
    q = pts @ H[:, :2].T + H[:, 2]
    w = q[:, 2]
    if not np.all(np.isfinite(q)) or np.any(np.abs(w) < 1e-9):
        return None
    if not (np.all(w > 0.0) or np.all(w < 0.0)):
        return None
    out = q[:, :2] / w[:, None]
    if not np.all(np.isfinite(out)):
        return None
    return out


def _local_scales(H: np.ndarray, pts: np.ndarray):
    """Local linear scale (frame px per nominal px) and Jacobian sign at pts."""
    pts = np.asarray(pts, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if not np.all(np.isfinite(w)) or np.any(np.abs(w) < 1e-9):
        return None
    px = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w
    py = (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w
    a = (H[0, 0] - px * H[2, 0]) / w
    b = (H[0, 1] - px * H[2, 1]) / w
    c = (H[1, 0] - py * H[2, 0]) / w
    d = (H[1, 1] - py * H[2, 1]) / w
    det = a * d - b * c
    scale = np.sqrt(np.abs(det))
    if not np.all(np.isfinite(scale)):
        return None
    return scale, det


def _has_spread(pts: np.ndarray, ref_scale: float) -> bool:
    """True when points span a 2D area (not a line or a point)."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        return False
    centred = pts - pts.mean(axis=0)
    sv = np.linalg.svd(centred, compute_uv=False)
    if len(sv) < 2 or not np.all(np.isfinite(sv)):
        return False
    return bool(sv[1] > max(2.0 * ref_scale, 0.05 * sv[0]))


def _homographies_differ(H1: np.ndarray, H2: np.ndarray, pts: np.ndarray,
                         ref_scale: float) -> bool:
    """True when two transforms project the grid to materially different places."""
    p1 = _project(H1, pts)
    p2 = _project(H2, pts)
    if p1 is None or p2 is None:
        return True
    return bool(float(np.max(np.linalg.norm(p1 - p2, axis=1))) > 4.0 * ref_scale)


class CrateTracker:
    """Detect and track the 24 crate lids on full frames.

    Pure per-frame vision layer: ``update(frame)`` may be called from the
    decode thread while the UI reads ``tracker.state``.  Each update stores a
    new immutable-friendly snapshot, so no locks are needed.
    """

    MIN_VISIBLE = CRATE_MIN_VISIBLE

    def __init__(self, grid: Grid, min_visible: int = 4):
        self.grid = grid
        self.min_visible = max(self.MIN_VISIBLE, int(min_visible))
        # Nominal grid coordinates (grid frame) and a backup of lid sizes.
        self._nominal = np.asarray(grid.slots, dtype=np.float64).reshape(-1, 2).copy()
        self._nom_side = np.asarray(grid.side, dtype=np.float64).reshape(-1).copy()
        self._n = int(len(self._nominal))
        if len(self._nom_side) != self._n:
            # Defensive: broadcast a single size if a grid stub provides one.
            self._nom_side = np.full(self._n, float(self._nom_side.ravel()[0]), dtype=np.float64)
        self._grid_w = max(1, int(grid.w))
        self._grid_h = max(1, int(grid.h))
        self._slot_i, self._slot_j = np.triu_indices(self._n, 1)
        self._slot_dist = np.linalg.norm(
            self._nominal[self._slot_j] - self._nominal[self._slot_i], axis=1)
        # Smallest distance between distinct nominal slots (for jump detection).
        if self._n > 1:
            diff = self._nominal[:, None, :] - self._nominal[None, :, :]
            dist = np.linalg.norm(diff, axis=2)
            np.fill_diagonal(dist, np.inf)
            self._min_spacing = float(dist.min())
        else:
            self._min_spacing = 1.0
        self._rng = np.random.default_rng(_SIM_SEED)
        self._H: np.ndarray | None = None
        self._state: TrackerState = _empty_state()
        # Last update had a trusted primary lock -> try the ROI fast path next.
        self._roi_hint = False
        # Подсказка от живого режима: фаза покоя (SETTLED/OPENING), ящики
        # стоят на местах и только исчезают. В ней ранний commit основного
        # трека разрешён и при <15 видимых ящиках (см. _early_ok).
        self.steady_hint = False

    # ------------------------------------------------------------------ API

    def reset(self) -> None:
        """Forget the current transform; the next update starts from nominal."""
        self._H = None
        self._roi_hint = False
        self._rng = np.random.default_rng(_SIM_SEED)
        self._state = _empty_state()

    @property
    def state(self) -> TrackerState:
        """Latest published TrackerState snapshot (safe to read from UI thread)."""
        return self._state

    def update(self, frame: np.ndarray) -> TrackerState:
        """Process one full frame and return a new ``TrackerState`` snapshot."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.ndim < 2:
            return self._fail()
        if frame.dtype != np.uint8:
            return self._fail()
        h, w = frame.shape[:2]
        if h < 4 or w < 4:
            return self._fail()

        sx = w / float(self._grid_w)
        sy = h / float(self._grid_h)
        # Isotropic reference scale for sizes/tolerances (handles resized frames).
        ref_scale = float(np.sqrt(sx * sy))

        try:
            bgr = _as_bgr(frame)
            if bgr is None:
                return self._fail()
        except cv2.error:
            return self._fail()

        # Nominal slots expressed in frame pixels when the camera is at rest
        # (equals grid.slots for a frame matching the grid size).
        base_pts = self._nominal * np.array([sx, sy], dtype=np.float64)
        base_side = self._nom_side * ref_scale

        pred = None
        if self._H is not None:
            try:
                pred = self._predict(self._H)
            except cv2.error:
                pred = None
        was_trusted = bool(self._roi_hint)

        # 0) Steady-state fast path: detect only inside the predicted field
        #    window and commit a strong, non-jumping primary fit at once.  Any
        #    weak / lost / jumping frame falls through to the full-frame
        #    detector and the complete recovery ladder below.
        if pred is not None and self._roi_hint:
            roi = self._predict_roi(pred[0], pred[1], w, h, ref_scale)
            if roi is not None:
                x0, y0, x1, y1 = roi
                rcand = None
                try:
                    rcand = self._detect(bgr[y0:y1, x0:x1], ref_scale,
                                         (x0, y0), (h, w))
                except cv2.error:
                    rcand = None
                if rcand is not None and len(rcand[0]) >= self.min_visible:
                    res = self._solve(pred[0], pred[1], rcand[0], rcand[1],
                                      rcand[2], ref_scale)
                    if (res is not None
                            and self._early_ok(res[0], res[1].count, ref_scale,
                                               trusted=True, steady=self.steady_hint)):
                        self._roi_hint = True
                        return self._commit(*res)

        try:
            cand_xy, cand_side, cand_clipped = self._detect(bgr, ref_scale)
        except cv2.error:
            return self._fail()
        if len(cand_xy) < self.min_visible:
            return self._fail()

        best = None   # (accepted count, tie priority, (H, state))
        primary_jumped = False

        # 1) Track from the previous frame's homography.
        if self._H is not None:
            if pred is None:
                try:
                    pred = self._predict(self._H)
                except cv2.error:
                    pred = None
            if pred is not None:
                res = self._solve(pred[0], pred[1], cand_xy, cand_side, cand_clipped, ref_scale)
                if res is not None:
                    best = (res[1].count, _PRIO_PRIMARY, res)
                    if best[0] >= self._n:
                        self._roi_hint = True
                        return self._commit(*res)
                    primary_jumped = self._jumped(res[0], ref_scale)
                    # Trusted primary lock: skip the expensive fallbacks.
                    if self._early_ok(res[0], best[0], ref_scale,
                                      trusted=was_trusted, steady=self.steady_hint):
                        self._roi_hint = True
                        return self._commit(*res)

        # 2) Static re-acquisition from nominal grid positions.  Skip it when
        #    the tracked hypothesis already explains every detection (static
        #    cannot accept more candidates, and ties go to the tracked one).
        if best is None or best[0] < len(cand_xy):
            res = self._solve(base_pts, base_side, cand_xy, cand_side, cand_clipped, ref_scale)
            if res is not None and (best is None or res[1].count > best[0]):
                best = (res[1].count, _PRIO_STATIC, res)
                if best[0] >= self._n:
                    self._roi_hint = True
                    return self._commit(*res)

        # 3) Translation voting over all candidate/slot offsets.  Wins ties with
        #    the hypotheses above: when only part of the grid is visible, a
        #    periodic one-column-shift lock can accept as many crates as the
        #    true translation (the histogram peak is the dominant offset).
        if best is None or best[0] < self._n:
            shift = self._vote_translation(base_pts, cand_xy, ref_scale)
            if shift is not None:
                res = self._solve(base_pts + shift, base_side, cand_xy, cand_side,
                                  cand_clipped, ref_scale)
                if res is not None and (best is None or res[1].count >= best[0]):
                    best = (res[1].count, _PRIO_VOTING, res)

        # 4) Global similarity search when candidates are still left
        #    unexplained (abrupt combined zoom/rotation/pan, or a periodic lock
        #    that explains only part of the visible crates), when only the
        #    static guess explained everything (no motion history, prone to a
        #    periodic lock on partial views), or when the tracked transform
        #    jumped far in one frame (validate a possible periodic lock).
        best_prio = best[1] if best is not None else -1
        unexplained = len(cand_xy) - (best[0] if best is not None else 0)
        primary_jump = best_prio == _PRIO_PRIMARY and primary_jumped
        if best is None or (best[0] < self._n
                            and (unexplained >= 2 or best_prio == _PRIO_STATIC or primary_jump)):
            sim = self._reacquire_similarity(base_pts, base_side, cand_xy, cand_side,
                                             cand_clipped, ref_scale)
            if sim is not None:
                cnt = sim[1].count
                take = False
                if best is None:
                    take = True
                elif cnt > best[0]:
                    # Trust a single-frame global search only when it clearly
                    # explains more crates (or every single detection).
                    take = (cnt >= len(cand_xy) or cnt >= best[0] + 2)
                elif cnt == best[0] and (best_prio == _PRIO_STATIC or primary_jump):
                    take = _homographies_differ(sim[0], best[2][0], self._nominal, ref_scale)
                if take:
                    best = (cnt, _PRIO_SIM, sim)

        if best is None:
            return self._fail()
        early_min = _STEADY_EARLY_MIN if self.steady_hint else _PRIMARY_COMMIT_MIN
        self._roi_hint = bool(best[0] >= early_min and not primary_jumped)
        return self._commit(*best[2])

    # ------------------------------------------------------------- internals

    def _commit(self, H: np.ndarray, state: TrackerState) -> TrackerState:
        self._H = H
        self._state = state
        return state

    def _fail(self) -> TrackerState:
        # No consistent visible grid: hide the overlay and start from nominal
        # predictions on the next frame.
        self._H = None
        self._roi_hint = False
        self._state = _empty_state()
        return self._state

    def _jumped(self, new_H: np.ndarray, ref_scale: float) -> bool:
        """True when the tracked transform moved further than a plausible step."""
        prev_pts = _project(self._H, self._nominal)
        new_pts = _project(new_H, self._nominal)
        return bool(
            prev_pts is None or new_pts is None
            or float(np.max(np.linalg.norm(new_pts - prev_pts, axis=1)))
            > 0.9 * self._min_spacing * ref_scale
        )

    def _early_ok(self, new_H: np.ndarray, count: int,
                  ref_scale: float, trusted: bool = False,
                  steady: bool = False) -> bool:
        """Whether the primary fit is safe for the early-commit shortcut.

        A strong fit (>= _PRIMARY_COMMIT_MIN crates) is trusted as before.
        In steady phases (SETTLED/OPENING, ``steady=True``) crates stay on
        their slots and only disappear, so a trusted previous lock whose
        primary fit still covers >= min_visible crates with a small step is
        safe even below _PRIMARY_COMMIT_MIN: the full recovery ladder would
        only re-run static/voting/similarity hypotheses for nothing.
        """
        low_ok = trusted and steady and count >= _STEADY_EARLY_MIN
        if count < _PRIMARY_COMMIT_MIN and not low_ok:
            return False
        prev_pts = _project(self._H, self._nominal)
        new_pts = _project(new_H, self._nominal)
        if prev_pts is None or new_pts is None:
            return False
        step = float(np.max(np.linalg.norm(new_pts - prev_pts, axis=1)))
        return step <= _EARLY_MAX_STEP * self._min_spacing * ref_scale

    def _predict_roi(self, pred_pts: np.ndarray, pred_sides: np.ndarray,
                     img_w: int, img_h: int, ref_scale: float):
        """Bounding box around all projected slots (+lid margin) or None."""
        if len(pred_pts) == 0:
            return None
        max_side = float(pred_sides.max()) if len(pred_sides) else (
            float(self._nom_side.max()) * ref_scale)
        margin = max(_ROI_MARGIN_SIDE * max_side,
                     _MATCH_MIN_PX * ref_scale + max_side)
        xs, ys = pred_pts[:, 0], pred_pts[:, 1]
        x0 = max(0, int(np.floor(float(xs.min()) - margin)))
        y0 = max(0, int(np.floor(float(ys.min()) - margin)))
        x1 = min(img_w, int(np.ceil(float(xs.max()) + margin)) + 1)
        y1 = min(img_h, int(np.ceil(float(ys.max()) + margin)) + 1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        if (x1 - x0) * (y1 - y0) >= _ROI_MAX_FRAC * img_w * img_h:
            return None
        return x0, y0, x1, y1

    def _detect(self, bgr: np.ndarray, ref_scale: float, offset=None,
                full_shape=None):
        """Lid-like connected components on the full frame (or a sub-crop).

        ``offset``/``full_shape`` let a cropped detection report centroids and
        border clipping in full-frame coordinates without changing the pixel
        statistics of the appearance gate.
        """
        img_h, img_w = bgr.shape[:2]
        ox, oy = offset if offset is not None else (0, 0)
        full_h, full_w = full_shape if full_shape is not None else (img_h, img_w)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, _LID_LO, _LID_HI)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN_KERNEL)
        if _CC_ALGO is not None and _CCL_FAST is not None:
            try:
                n, labels, stats, cents = _CC_ALGO(mask, 8, cv2.CV_32S, _CCL_FAST)
            except cv2.error:
                n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        else:
            n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return _NO_PTS, _NO_SIDE, _NO_CLIP

        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        bw = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float64)
        bh = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float64)

        min_side = float(self._nom_side.min()) * ref_scale
        max_side = float(self._nom_side.max()) * ref_scale
        min_area = max(_AREA_MIN_FACTOR * min_side * min_side, _MIN_BLOB_AREA)
        max_area = _AREA_MAX_FACTOR * max_side * max_side
        aspect = bw / np.maximum(bh, 1.0)
        keep = (
            (areas >= min_area) & (areas <= max_area)
            & (aspect >= _ASPECT_MIN) & (aspect <= _ASPECT_MAX)
            & (bw <= _MAX_BBOX_FACTOR * max_side + 2.0)
            & (bh <= _MAX_BBOX_FACTOR * max_side + 2.0)
        )
        if not np.any(keep):
            return _NO_PTS, _NO_SIDE, _NO_CLIP

        cand = np.nonzero(keep)[0] + 1
        fill = areas[keep] / np.maximum(bw[keep] * bh[keep], 1.0)

        # Appearance gate: colour statistics are measured on each candidate's
        # own pixels inside its bbox.  Short-circuit order (area fill, mean
        # saturation, low-saturation fraction, pink fraction) skips clutter
        # blobs as early as possible while staying full-resolution exact.
        s_plane = hsv[:, :, 1]
        stats_l = stats.tolist()
        s_lo_min = _LID_S_LO_FRAC_MIN * 100.0
        pink_min = _LID_PINK_FRAC_MIN * 100.0
        picked = []
        for k, ci in enumerate(cand):
            if fill[k] < _LID_FILL_MIN:
                continue
            x, y, ww, hh = stats_l[ci][0], stats_l[ci][1], stats_l[ci][2], stats_l[ci][3]
            sub = labels[y:y + hh, x:x + ww] == ci
            s = s_plane[y:y + hh, x:x + ww][sub]
            npx = int(s.size)
            if npx == 0 or int(s.sum()) > _LID_S_MEAN_MAX * npx:
                continue
            if int((s < _LID_S_LO).sum()) * 100 < s_lo_min * npx:
                continue
            bgrr = bgr[y:y + hh, x:x + ww][sub]
            g_p = bgrr[:, 1]
            r_p = bgrr[:, 2]
            b_p = bgrr[:, 0]
            pink = ((r_p >= g_p) | (r_p == (g_p - np.uint8(1)))) & (
                (b_p >= g_p) | (b_p == (g_p - np.uint8(1))))
            if int(pink.sum()) * 100 < pink_min * npx:
                continue
            picked.append(k)
        if not picked:
            return _NO_PTS, _NO_SIDE, _NO_CLIP
        picked_arr = np.asarray(picked, dtype=np.intp)
        idx = cand[picked_arr]
        xy = np.ascontiguousarray(cents[idx], dtype=np.float64)
        if ox or oy:
            xy = xy + np.array([ox, oy], dtype=np.float64)
        side = np.sqrt(areas[keep][picked_arr])   # rotation-invariant for filled lids
        left = stats[idx, cv2.CC_STAT_LEFT] + ox
        top = stats[idx, cv2.CC_STAT_TOP] + oy
        right = left + bw[keep][picked_arr]
        bottom = top + bh[keep][picked_arr]
        clipped = (left <= 0) | (top <= 0) | (right >= full_w) | (bottom >= full_h)
        return xy, side, clipped

    def _predict(self, H: np.ndarray):
        proj = _project(H, self._nominal)
        if proj is None:
            return None
        sc = _local_scales(H, self._nominal)
        if sc is None:
            return None
        scale, det = sc
        if np.any(det <= 0.0) or np.any(scale <= 0.0):
            return None
        return proj, self._nom_side * scale

    def _greedy_match(self, pred: np.ndarray, cand_xy: np.ndarray, tol: np.ndarray):
        """One-to-one nearest matching (greedy by distance), slot -> candidate."""
        if len(cand_xy) == 0:
            return []
        dist = np.linalg.norm(pred[:, None, :] - cand_xy[None, :, :], axis=2)
        si, ci = np.nonzero(dist <= tol[:, None])
        if si.size == 0:
            return []
        order = np.argsort(dist[si, ci], kind="stable")
        used_s = np.zeros(len(pred), dtype=bool)
        used_c = np.zeros(len(cand_xy), dtype=bool)
        out: list[tuple[int, int]] = []
        for k in order:
            s_i = int(si[k])
            c_i = int(ci[k])
            if used_s[s_i] or used_c[c_i]:
                continue
            used_s[s_i] = True
            used_c[c_i] = True
            out.append((s_i, c_i))
            if len(out) == len(pred):
                break
        out.sort()
        return out

    def _fit(self, src: np.ndarray, dst: np.ndarray, thr: float) -> np.ndarray | None:
        """Robust homography src -> dst; similarity fallback if it fails."""
        if len(src) < 4:
            return None
        s = np.ascontiguousarray(src, dtype=np.float32)
        d = np.ascontiguousarray(dst, dtype=np.float32)
        H = None
        try:
            H, _ = cv2.findHomography(s, d, cv2.RANSAC, float(thr), maxIters=2000, confidence=0.995)
        except cv2.error:
            H = None
        if H is None or not np.all(np.isfinite(H)):
            H = None
            try:
                A, _ = cv2.estimateAffinePartial2D(
                    s, d, method=cv2.RANSAC, ransacReprojThreshold=float(thr),
                    maxIters=2000, confidence=0.995,
                )
            except cv2.error:
                A = None
            if A is not None and np.all(np.isfinite(A)):
                H = np.vstack([A, [0.0, 0.0, 1.0]])
        if H is None or not np.all(np.isfinite(H)):
            return None
        return np.asarray(H, dtype=np.float64)

    def _valid_homography(self, H: np.ndarray | None, ref_scale: float) -> bool:
        if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
            return False
        if _project(H, self._nominal) is None:
            return False
        sc = _local_scales(H, self._nominal)
        if sc is None:
            return False
        scale, det = sc
        if np.any(det <= 0.0):
            return False
        ratio = scale / max(ref_scale, 1e-9)
        if np.any(ratio < _SCALE_MIN) or np.any(ratio > _SCALE_MAX):
            return False
        if float(ratio.max()) > _SCALE_SPREAD_MAX * float(ratio.min()):
            return False
        return True

    def _accept(self, H: np.ndarray, cand_xy: np.ndarray, cand_side: np.ndarray,
                cand_clipped: np.ndarray, ref_scale: float):
        """Assign candidates to reprojected slots within tolerance (one-to-one).

        Unclipped candidates must also have a lid size compatible with the
        slot's transform-predicted size; this rejects random grey blobs that
        happen to sit near a projected slot (important for 4-point fits).
        """
        proj = _project(H, self._nominal)
        if proj is None:
            return {}, None
        sc = _local_scales(H, self._nominal)
        if sc is None:
            return {}, None
        scale, det = sc
        if np.any(det <= 0.0):
            return {}, None
        expected = self._nom_side * scale
        acc_tol = np.maximum(_RANSAC_MIN_PX * ref_scale, _RANSAC_SIDE_FACTOR * expected)
        if len(cand_xy) == 0:
            return {}, (scale, expected)
        dist = np.linalg.norm(proj[:, None, :] - cand_xy[None, :, :], axis=2)
        ratio = cand_side[None, :] / np.maximum(expected[:, None], 1e-9)
        side_ok = (cand_clipped[None, :]
                   | ((ratio >= _SIDE_RATIO_MIN) & (ratio <= _SIDE_RATIO_MAX)))
        si, ci = np.nonzero((dist <= acc_tol[:, None]) & side_ok)
        accepted: dict[int, int] = {}
        if si.size:
            order = np.argsort(dist[si, ci] / acc_tol[si], kind="stable")
            used_c = np.zeros(len(cand_xy), dtype=bool)
            for k in order:
                s_i = int(si[k])
                c_i = int(ci[k])
                if s_i in accepted or used_c[c_i]:
                    continue
                accepted[s_i] = c_i
                used_c[c_i] = True
        return accepted, (scale, expected)

    def _solve(self, pred_pts: np.ndarray, pred_sides: np.ndarray,
               cand_xy: np.ndarray, cand_sides: np.ndarray,
               cand_clipped: np.ndarray, ref_scale: float):
        """Match candidates against a prediction, fit H and build the state.

        Returns ``(H, TrackerState)`` or ``None`` when fewer than
        ``min_visible`` crates can be attached consistently.
        """
        if pred_pts is None or len(cand_xy) < self.min_visible:
            return None
        tol = np.maximum(_MATCH_SIDE_FACTOR * pred_sides, _MATCH_MIN_PX * ref_scale)
        matches = self._greedy_match(pred_pts, cand_xy, tol)
        if len(matches) < self.min_visible:
            return None

        slots = np.fromiter((m[0] for m in matches), dtype=np.intp, count=len(matches))
        cidx = np.fromiter((m[1] for m in matches), dtype=np.intp, count=len(matches))
        src = self._nominal[slots]
        dst = cand_xy[cidx]
        if not _has_spread(src, ref_scale) or not _has_spread(dst, ref_scale):
            return None

        thr = max(_RANSAC_MIN_PX * ref_scale,
                  _RANSAC_SIDE_FACTOR * float(np.median(pred_sides[slots])))
        H = self._fit(src, dst, thr)
        if H is None or not self._valid_homography(H, ref_scale):
            return None

        accepted, _ = self._accept(H, cand_xy, cand_sides, cand_clipped, ref_scale)
        if len(accepted) < self.min_visible:
            return None

        # Refit on every accepted slot/candidate pair for a tighter transform.
        acc_slots = np.array(sorted(accepted), dtype=np.intp)
        acc_cands = np.array([accepted[int(s)] for s in acc_slots], dtype=np.intp)
        # If the accepted pairing is exactly the greedy match set the first fit
        # already used, a refit on the same points cannot improve it.
        same_pairs = (len(accepted) == len(matches)
                      and bool(np.array_equal(acc_slots, slots))
                      and bool(np.array_equal(acc_cands, cidx)))
        if not same_pairs:
            P = self._nominal[acc_slots]
            Q = cand_xy[acc_cands]
            if _has_spread(P, ref_scale) and _has_spread(Q, ref_scale):
                H2 = self._fit(P, Q, thr)
                if H2 is not None and self._valid_homography(H2, ref_scale):
                    accepted2, _ = self._accept(H2, cand_xy, cand_sides, cand_clipped, ref_scale)
                    if len(accepted2) >= self.min_visible:
                        H, accepted = H2, accepted2

        if len(accepted) < _LOW_SUPPORT_POINTS and not self._low_support_ok(
                H, accepted, cand_xy, cand_sides, cand_clipped):
            return None

        state = self._make_state(H, accepted, cand_xy, cand_sides)
        if state is None:
            return None
        return H, state

    def _low_support_ok(self, H: np.ndarray, accepted: dict[int, int],
                        cand_xy: np.ndarray, cand_side: np.ndarray,
                        cand_clipped: np.ndarray) -> bool:
        """Plausibility gates for 4-5 point fits (prevents random grey blobs)."""
        sc = _local_scales(H, self._nominal)
        if sc is None:
            return False
        scale = sc[0]
        if np.any(scale <= 0.0):
            return False
        if float(scale.max()) > _LOW_SUPPORT_SPREAD * float(scale.min()):
            return False
        slots = np.array(sorted(accepted), dtype=np.intp)
        cidx = np.array([accepted[int(s)] for s in slots], dtype=np.intp)
        expected = self._nom_side[slots] * scale[slots]
        ok = (cand_clipped[cidx]
              | ((cand_side[cidx] >= _LOW_SIDE_MIN * expected)
                 & (cand_side[cidx] <= _LOW_SIDE_MAX * expected)))
        return bool(np.all(ok))

    def _make_state(self, H: np.ndarray, accepted: dict[int, int],
                    cand_xy: np.ndarray, cand_sides: np.ndarray) -> TrackerState | None:
        sc = _local_scales(H, self._nominal)
        if sc is None:
            return None
        scale, _ = sc
        points: dict[int, tuple[float, float]] = {}
        sides: dict[int, float] = {}
        for slot in sorted(accepted):
            ci = accepted[slot]
            expected = float(self._nom_side[slot] * scale[slot])
            detected = float(cand_sides[ci])
            # Detected size for full lids; transform-predicted size for clipped
            # crates at the frame border where the blob area underestimates.
            side = (detected if _SIDE_RATIO_MIN * expected <= detected <= _SIDE_RATIO_MAX * expected
                    else expected)
            points[int(slot)] = (float(cand_xy[ci, 0]), float(cand_xy[ci, 1]))
            sides[int(slot)] = float(side)
        if len(points) < self.min_visible:
            return None
        return TrackerState(points=points, sides=sides, count=len(points),
                            homography=H.copy())

    def _vote_translation(self, base_pts: np.ndarray, cand_xy: np.ndarray,
                          ref_scale: float) -> np.ndarray | None:
        """Dominant (dx, dy) translation between nominal slots and candidates.

        Recovers large camera jumps for which nearest-neighbour matching against
        both the previous prediction and the static grid fails.  Every
        candidate/slot pair votes for the offset ``candidate - slot``; the
        densest offset cluster wins (identical crates share the same shift).
        """
        if len(cand_xy) == 0:
            return None
        # (n_slots * n_cand, 2): every candidate paired with every nominal slot.
        offsets = (cand_xy[None, :, :] - base_pts[:, None, :]).reshape(-1, 2)
        min_side = float(self._nom_side.min()) * ref_scale
        cell = max(6.0 * ref_scale, 0.45 * min_side)
        origin = offsets.min(axis=0)
        ij = np.floor((offsets - origin) / cell).astype(np.int64)
        shape = ij.max(axis=0) + 1
        hist = np.zeros((int(shape[0]), int(shape[1])), dtype=np.float32)
        np.add.at(hist, (ij[:, 0], ij[:, 1]), 1.0)
        # 3x3 neighbourhood sum so clusters split by a cell border still peak.
        smooth = cv2.boxFilter(hist, -1, (3, 3), normalize=False,
                               borderType=cv2.BORDER_CONSTANT)
        if float(smooth.max()) < self.min_visible:
            return None
        ix, iy = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
        near = (np.abs(ij[:, 0] - ix) <= 1) & (np.abs(ij[:, 1] - iy) <= 1)
        sel = offsets[near]
        if len(sel) < self.min_visible:
            return None
        # Densest tight sub-cluster inside the winning neighbourhood: a loose
        # row-dependent group (e.g. a one-column shift of a compact patch)
        # must not vote as one translation.
        d = np.linalg.norm(sel[:, None, :] - sel[None, :, :], axis=2)
        counts = (d <= 0.85 * cell).sum(axis=1)
        top = int(np.argmax(counts))
        if int(counts[top]) < self.min_visible:
            return None
        cluster = sel[d[top] <= 0.85 * cell]
        return np.median(cluster, axis=0)

    def _reacquire_similarity(self, base_pts: np.ndarray, base_sides: np.ndarray,
                              cand_xy: np.ndarray, cand_side: np.ndarray,
                              cand_clipped: np.ndarray, ref_scale: float):
        """Global similarity RANSAC from candidate/slot pair invariants.

        Every compatible (slot pair, candidate pair) defines a similarity
        (complex multiplier ``z`` and offset ``t``).  Hypotheses are scored in
        batches by how many transformed slots land near a lid (tolerance from
        the slot's expected lid size); the best few are verified by a full
        homography fit.  This recovers abrupt combined pan/zoom/rotation jumps
        that translation voting cannot explain.  Returns ``(H, TrackerState)``
        or ``None`` (at least ``_SIM_MIN_ACCEPTED`` crates are required).
        """
        n_cand = len(cand_xy)
        min_needed = max(self.min_visible, _SIM_MIN_ACCEPTED)
        if n_cand < min_needed or n_cand > _SIM_MAX_CAND or self._n < 4:
            return None

        sa, sb = self._slot_i, self._slot_j
        ci, cj = np.triu_indices(n_cand, 1)
        if len(ci) == 0:
            return None

        # Slot-pair geometry (in frame-at-rest pixels) and candidate-pair geometry.
        ep = base_pts[sb] - base_pts[sa]
        el = self._slot_dist * ref_scale            # scale-invariant nominal lengths
        dp = cand_xy[cj] - cand_xy[ci]
        dl2 = (dp * dp).sum(axis=1)                 # squared candidate pair length
        side_a, side_b = base_sides[sa], base_sides[sb]
        csi, csj = cand_side[ci], cand_side[cj]

        # A compatible pair must preserve the side ratio and scale with distance.
        # Evaluate in slot-pair chunks with squared distance bounds so the
        # (276 x candidate_pairs) products stay cache-friendly and skip sqrt.
        slo, shi = _SIM_SIDE_LO, _SIM_SIDE_HI
        dlo2, dhi2 = _SIM_DIST_LO ** 2, _SIM_DIST_HI ** 2
        smin2, smax2 = _SCALE_MIN ** 2, _SCALE_MAX ** 2
        ps_parts: list[np.ndarray] = []
        qs_parts: list[np.ndarray] = []
        n_sp = len(sa)
        for a0 in range(0, n_sp, _SIM_COMPAT_CHUNK):
            a1 = min(a0 + _SIM_COMPAT_CHUNK, n_sp)
            el_c = el[a0:a1, None]
            dle2 = dl2[None, :] / (el_c * el_c)
            k1 = csi[None, :] / side_a[a0:a1, None]
            k2 = csj[None, :] / side_b[a0:a1, None]
            g2 = k1 * k2
            cond = ((g2 > smin2) & (g2 < smax2)
                    & (k1 > slo * k2) & (k1 < shi * k2)
                    & (dle2 > dlo2 * g2) & (dle2 < dhi2 * g2))
            ai, bi = np.nonzero(cond)
            if ai.size:
                ps_parts.append(ai + a0)
                qs_parts.append(bi)
        if not ps_parts:
            return None
        ps = np.concatenate(ps_parts) if len(ps_parts) > 1 else ps_parts[0]
        qs = np.concatenate(qs_parts) if len(qs_parts) > 1 else qs_parts[0]
        n_pair = len(ps)
        if n_pair > _SIM_MAX_PAIRS:
            pick = self._rng.integers(0, n_pair, size=_SIM_MAX_PAIRS)
            ps, qs = ps[pick], qs[pick]

        spc = base_pts[:, 0] + 1j * base_pts[:, 1]
        cxc = cand_xy[:, 0] + 1j * cand_xy[:, 1]
        vs = ep[ps, 0] + 1j * ep[ps, 1]
        vc = dp[qs, 0] + 1j * dp[qs, 1]
        z = vc / vs
        t = cxc[ci[qs]] - z * spc[sa[ps]]
        # Reversed pair order (a -> cj, b -> ci): rotation by 180 degrees.
        z2 = -z
        t2 = cxc[cj[qs]] - z2 * spc[sa[ps]]
        Z = np.concatenate([z, z2])
        T = np.concatenate([t, t2])

        # Score all hypotheses in batches: count slots whose transformed
        # position lands near a candidate (tolerance from expected lid size).
        n_h = len(Z)
        counts = np.zeros(n_h, dtype=np.int32)
        costs = np.zeros(n_h, dtype=np.float64)
        cx32 = cand_xy.astype(np.float32)
        cx_t = np.ascontiguousarray(cx32.T)
        c_norm = (cx32 * cx32).sum(axis=1)[None, None, :]
        sides32 = base_sides.astype(np.float32)
        tol0 = np.float32(_SIM_SCORE_MIN_PX * ref_scale)
        n_done = 0
        early_target = min(self._n, n_cand)
        for s0 in range(0, n_h, _SIM_BATCH):
            zc = Z[s0:s0 + _SIM_BATCH]
            tc = T[s0:s0 + _SIM_BATCH]
            b = len(zc)
            p = zc[:, None] * spc[None, :] + tc[:, None]
            pxy = np.empty((b, self._n, 2), dtype=np.float32)
            pxy[:, :, 0] = p.real
            pxy[:, :, 1] = p.imag
            zabs = np.abs(zc).astype(np.float32)
            tol = np.maximum(_SIM_SCORE_SIDE * sides32[None, :] * zabs[:, None], tol0)
            # squared distances |p - c|^2 = |p|^2 + |c|^2 - 2 p.c via BLAS,
            # accumulated in place to avoid several (b, n_slots, n_cand) temps
            d2 = (pxy.reshape(b * self._n, 2) @ cx_t).reshape(b, self._n, n_cand)
            d2 *= -2.0
            d2 += (pxy * pxy).sum(axis=2)[:, :, None]
            d2 += c_norm
            np.maximum(d2, 0.0, out=d2)
            mind2 = d2.min(axis=2)
            inl = mind2 <= tol * tol
            cnt = inl.sum(axis=1)
            counts[s0:s0 + b] = cnt
            norm = np.sqrt(mind2) / np.maximum(tol, 1e-6)
            costs[s0:s0 + b] = np.where(inl, norm, 0.0).sum(axis=1) / np.maximum(cnt, 1)
            n_done = s0 + b
            # A hypothesis explaining every slot (or every candidate) cannot be
            # beaten in support: verify it without scoring the remaining batches.
            if int(cnt.max()) >= early_target:
                break

        order = np.lexsort((costs[:n_done], -counts[:n_done]))
        max_extent = float(el.max())
        chosen: list[int] = []
        for idx in order:
            if counts[idx] < self.min_visible or len(chosen) >= _SIM_TOP_K:
                break
            zi, ti = Z[idx], T[idx]
            if any(abs(zi - Z[j]) * max_extent + abs(ti - T[j]) < 8.0 * ref_scale
                   for j in chosen):
                continue
            chosen.append(int(idx))

        best = None
        for idx in chosen:
            if best is not None and counts[idx] <= best[1].count:
                break
            zi, ti = Z[idx], T[idx]
            p = zi * spc + ti
            pred = np.empty((self._n, 2), dtype=np.float64)
            pred[:, 0] = p.real
            pred[:, 1] = p.imag
            res = self._solve(pred, base_sides * abs(zi), cand_xy, cand_side,
                              cand_clipped, ref_scale)
            if res is not None and (best is None or res[1].count > best[1].count):
                best = res
                if best[1].count >= n_cand:
                    break
        if best is None or best[1].count < min_needed:
            return None
        return best
