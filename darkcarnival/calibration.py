"""Авто-калибровка поля по фазам (reveal / field) без углов из config.json.

Нужна, когда арена/камера в новой игре не совпадает с эталонной сеткой:
  * reveal — тёпло-коричневые пьедесталы-дощечки -> структурная решётка 4x6
    (RANSAC строк -> арифметическая прогрессия в строке -> трапеция ->
    уточнение гомографии) -> центры кучек лута вокруг слотов -> Grid_reveal;
  * field  — серо-розовые крышки ящиков -> та же структурная решётка ->
    Grid_field (эквивалентно H трекера, спроецированной на 4 угла слота).

Обе калибровки идут редкими попытками (по умолчанию 4 Гц) и включаются только
когда обычная сетка из конфига не видит игру (см. session.py). Любая
неуверенность -> (None, None), Session остаётся на прежнем поведении.

Геометрия слотов: канонические UV = (col/5, row/3), слот 0 — левый верхний,
дальше по строке; Grid(corners=[TL, TR, BL, BR]) даёт те же центры.
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

from .vision import N_SLOTS, COLS, ROWS, REF_CORNERS, REF_W, REF_H, Grid, grid_homography
from .constants import (
    BLUE_HI, BLUE_LO, CALIB_GRID_HI_FRAC, CALIB_GRID_LO_FRAC,
    CALIB_GRID_MIN_H_FRAC, CALIB_GRID_MIN_W_FRAC, GOLD_HI, GOLD_LO, RED_HI1,
    RED_HI2, RED_LO1, RED_LO2,
)

# Канонические координаты слотов в единичном квадрате (как в Grid).
UV = np.array([[c / (COLS - 1), r / (ROWS - 1)] for r in range(ROWS) for c in range(COLS)],
              dtype=np.float64)
_CORNER_SLOTS = (0, COLS - 1, (ROWS - 1) * COLS, N_SLOTS - 1)   # TL, TR, BL, BR
_CORNER_UV = UV[list(_CORNER_SLOTS)]

# --- детекторы (HSV-пороги подобраны на 12-03-03 / эталонах)
_OPEN_KERNEL = np.ones((3, 3), np.uint8)
_CC_ALGO = getattr(cv2, 'connectedComponentsWithStatsWithAlgorithm', None)
_CCL_FAST = getattr(cv2, 'CCL_SPAGHETTI', None)

# Пороги цветовых масок — из constants.py (как в vision).
_GOLD_LO, _GOLD_HI = GOLD_LO, GOLD_HI
_RED_LO1, _RED_HI1 = RED_LO1, RED_HI1
_RED_LO2, _RED_HI2 = RED_LO2, RED_HI2
_BLUE_LO, _BLUE_HI = BLUE_LO, BLUE_HI


def _cc_stats(mask: np.ndarray):
    if _CC_ALGO is not None and _CCL_FAST is not None:
        try:
            return _CC_ALGO(mask, 8, cv2.CV_32S, _CCL_FAST)
        except cv2.error:
            pass
    return cv2.connectedComponentsWithStats(mask, 8)


# ---------------------------------------------------------------- гомографии

def apply_h(H, pts):
    """Применить гомографию H (3x3) к точкам (N,2) или (2,)."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, dtype=np.float64).T
    with np.errstate(divide='ignore', invalid='ignore'):
        return q[:, :2] / q[:, 2:3]


def _valid_H(H, frame_w=REF_W, frame_h=REF_H):
    """Гомография задаёт выпуклую 4x6-решётку правильной ориентации в кадре."""
    if H is None or not np.all(np.isfinite(H)):
        return False
    if np.linalg.det(np.asarray(H, dtype=np.float64)[:2, :2]) <= 0:
        return False
    q = np.c_[UV, np.ones(len(UV))] @ np.asarray(H, dtype=np.float64).T
    if not np.all(np.isfinite(q)) or not (np.all(q[:, 2] > 1e-9) or np.all(q[:, 2] < -1e-9)):
        return False
    pred = q[:, :2] / q[:, 2:3]
    if not np.all(np.isfinite(pred)):
        return False
    # верхние ряды выше нижних, левые колонки левее правых
    if pred[0, 1] >= pred[18, 1] or pred[5, 1] >= pred[23, 1]:
        return False
    if pred[0, 0] >= pred[5, 0] or pred[18, 0] >= pred[23, 0]:
        return False
    # выпуклость контура TL -> TR -> BR -> BL
    quad = pred[list(_CORNER_SLOTS)].reshape(-1, 2)
    order = [0, 1, 3, 2]                       # TL, TR, BR, BL
    signs = []
    for k in range(4):
        a, b, c = quad[order[k]], quad[order[(k + 1) % 4]], quad[order[(k + 2) % 4]]
        signs.append(float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])))
    if not (all(s > 0 for s in signs) or all(s < 0 for s in signs)):
        return False
    if pred[:, 0].max() - pred[:, 0].min() < CALIB_GRID_MIN_W_FRAC * frame_w:
        return False
    if pred[:, 1].max() - pred[:, 1].min() < CALIB_GRID_MIN_H_FRAC * frame_h:
        return False
    if (pred[:, 0].min() < CALIB_GRID_LO_FRAC * frame_w or pred[:, 0].max() > CALIB_GRID_HI_FRAC * frame_w
            or pred[:, 1].min() < CALIB_GRID_LO_FRAC * frame_h or pred[:, 1].max() > CALIB_GRID_HI_FRAC * frame_h):
        return False
    return True


def grid_corners_uv(grid: Grid):
    """4 угловых слота (TL, TR, BL, BR) сетки в координатах кадра."""
    return np.asarray(grid.slots, dtype=np.float64)[list(_CORNER_SLOTS)].copy()


def grid_from_corners(corners, frame_w, frame_h):
    """Grid по 4 углам-слотам TL, TR, BL, BR; None, если квадрат вырожден."""
    c = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if c.shape != (4, 2) or not np.all(np.isfinite(c)):
        return None
    try:
        H = grid_homography([tuple(p) for p in c])
    except cv2.error:
        return None
    if H is None or not np.all(np.isfinite(H)):
        return None
    # _valid_H проверяет выпуклость/ориентацию/размеры решётки в координатах кадра.
    if not _valid_H(_uv_to_frame_h(c), frame_w, frame_h):
        return None
    return Grid([tuple(p) for p in c], frame_w, frame_h)


def _uv_to_frame_h(corners):
    """Гомография канонический UV (0..1)^2 -> кадр по 4 углам (TL,TR,BL,BR)."""
    src = np.float32([[0, 0], [1, 0], [0, 1], [1, 1]])
    dst = np.float32([[corners[0][0], corners[0][1]], [corners[1][0], corners[1][1]],
                      [corners[2][0], corners[2][1]], [corners[3][0], corners[3][1]]])
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def grid_from_lattice_h(H, frame_w, frame_h):
    """Grid поля из гомографии решётки UV -> кадр (как у структурной подгонки)."""
    H = np.asarray(H, dtype=np.float64)
    if not _valid_H(H, frame_w, frame_h):
        return None
    pred = apply_h(H, _CORNER_UV)
    return grid_from_corners(pred, frame_w, frame_h)


def grid_from_tracker_homography(H, frame_w, frame_h, base_corners=None):
    """Grid поля из H трекера: H переводит номинальную сетку (base_corners) в кадр."""
    if H is None:
        return None
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None
    base = np.asarray(base_corners if base_corners is not None else REF_CORNERS, dtype=np.float64)
    q = np.c_[base.reshape(-1, 2), np.ones(4)] @ H.T
    with np.errstate(divide='ignore', invalid='ignore'):
        c = q[:, :2] / q[:, 2:3]
    return grid_from_corners(c, frame_w, frame_h)


def grids_max_corner_diff(g1: Grid, g2: Grid):
    """Макс. смещение 4 угловых слотов между сетками, px (inf, если пусто)."""
    if g1 is None or g2 is None:
        return float('inf')
    a = grid_corners_uv(g1)
    b = grid_corners_uv(g2)
    return float(np.max(np.linalg.norm(a - b, axis=1)))


def _corners_scatter(corners_list):
    """(медиана углов (4,2), макс. отклонение от медианы, px)."""
    cc = np.stack(corners_list)                # (n, 4, 2)
    med = np.median(cc, axis=0)
    dmax = float(np.max(np.linalg.norm(cc - med[None], axis=2)))
    return med, dmax


# ---------------------------------------------------------------- детектор дощечек reveal

def detect_boards(frame):
    """Тёпло-коричневые пьедесталы-дощечки (фаза показа лута).

    Возвращает (xy (N,2), side (N,), clipped (N,) bool).
    """
    bgr = frame
    img_h, img_w = bgr.shape[:2]
    sx, sy = img_w / float(REF_W), img_h / float(REF_H)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 45, 38), (23, 225, 170))
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    warm = ((r >= g + 4) & (g >= b - 2)).astype(np.uint8) * 255
    mask = cv2.bitwise_and(mask, warm)
    # HUD: верхняя табличка таймера, нижняя панель, левая панель мини-игры
    mask[:int(45 * sy), :] = 0
    mask[int(625 * sy):, :] = 0
    mask[:int(470 * sy), :int(262 * sx)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN_KERNEL)
    n, labels, stats, cents = _cc_stats(mask)
    empty = (np.zeros((0, 2)), np.zeros((0,)), np.zeros((0,), bool))
    if n <= 1:
        return empty
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    bw = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float64)
    bh = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float64)
    aspect = bw / np.maximum(bh, 1.0)
    keep = ((areas >= 90) & (areas <= 3500) & (aspect >= 0.45) & (aspect <= 2.5)
            & (bw <= 110) & (bh <= 95))
    cand = np.nonzero(keep)[0] + 1
    fill = areas[keep] / np.maximum(bw[keep] * bh[keep], 1.0)
    s_plane = hsv[:, :, 1]
    v_plane = hsv[:, :, 2]
    stats_l = stats.tolist()
    picked = []
    for k, ci in enumerate(cand):
        if fill[k] < 0.2:
            continue
        x, y, ww, hh = stats_l[ci][0], stats_l[ci][1], stats_l[ci][2], stats_l[ci][3]
        sub = labels[y:y + hh, x:x + ww] == ci
        s = s_plane[y:y + hh, x:x + ww][sub]
        v = v_plane[y:y + hh, x:x + ww][sub]
        npx = int(s.size)
        if npx == 0:
            continue
        if float(s.mean()) < 50.0 or float(v.mean()) < 42.0 or float(v.mean()) > 165.0:
            continue
        bgrr = bgr[y:y + hh, x:x + ww][sub].astype(np.int16)
        warm_frac = ((bgrr[:, 2] >= bgrr[:, 1] + 3) & (bgrr[:, 1] >= bgrr[:, 0] - 2)).mean()
        if warm_frac < 0.65:
            continue
        picked.append(k)
    if not picked:
        return empty
    pa = np.asarray(picked, dtype=np.intp)
    idx = cand[pa]
    xy = np.ascontiguousarray(cents[idx], dtype=np.float64)
    side = np.sqrt(areas[keep][pa])
    left = stats[idx, cv2.CC_STAT_LEFT]
    top = stats[idx, cv2.CC_STAT_TOP]
    right = left + bw[keep][pa]
    bottom = top + bh[keep][pa]
    clipped = (left <= 0) | (top <= 0) | (right >= img_w) | (bottom >= img_h)
    return xy, side, clipped


# ---------------------------------------------------------------- детектор крышек поля

def detect_lids(frame):
    """Серо-розовые крышки ящиков (широкий приор стороны 15..65 px)."""
    bgr = frame
    img_h, img_w = bgr.shape[:2]
    sx, sy = img_w / float(REF_W), img_h / float(REF_H)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 46), (179, 99, 169))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN_KERNEL)
    n, labels, stats, cents = _cc_stats(mask)
    empty = (np.zeros((0, 2)), np.zeros((0,)), np.zeros((0,), bool))
    if n <= 1:
        return empty
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    bw = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float64)
    bh = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float64)
    aspect = bw / np.maximum(bh, 1.0)
    keep = (areas >= 45) & (areas <= 16000) & (aspect >= 0.45) & (aspect <= 2.3)
    cand = np.nonzero(keep)[0] + 1
    fill = areas[keep] / np.maximum(bw[keep] * bh[keep], 1.0)
    s_plane = hsv[:, :, 1]
    stats_l = stats.tolist()
    x_ui, y_top, y_bot = 262 * sx, 45 * sy, 640 * sy
    picked = []
    for k, ci in enumerate(cand):
        if fill[k] < 0.25:
            continue
        x, y, ww, hh = stats_l[ci][0], stats_l[ci][1], stats_l[ci][2], stats_l[ci][3]
        if x < x_ui and y < 470 * sy:     # левая UI-панель
            continue
        if y < y_top or y > y_bot:        # верхняя табличка / нижний HUD
            continue
        sub = labels[y:y + hh, x:x + ww] == ci
        s = s_plane[y:y + hh, x:x + ww][sub]
        npx = int(s.size)
        if npx == 0 or int(s.sum()) > 54.0 * npx:
            continue
        if int((s < 50).sum()) * 100 < 28.0 * npx:
            continue
        bgrr = bgr[y:y + hh, x:x + ww][sub]
        g_p, r_p, b_p = bgrr[:, 1], bgrr[:, 2], bgrr[:, 0]
        pink = (((r_p >= g_p) | (r_p == (g_p - np.uint8(1))))
                & ((b_p >= g_p) | (b_p == (g_p - np.uint8(1)))))
        if int(pink.sum()) * 100 < 55.0 * npx:
            continue
        picked.append(k)
    if not picked:
        return empty
    pa = np.asarray(picked, dtype=np.intp)
    idx = cand[pa]
    xy = np.ascontiguousarray(cents[idx], dtype=np.float64)
    side = np.sqrt(areas[keep][pa])
    left = stats[idx, cv2.CC_STAT_LEFT]
    top = stats[idx, cv2.CC_STAT_TOP]
    right = left + bw[keep][pa]
    bottom = top + bh[keep][pa]
    clipped = (left <= 0) | (top <= 0) | (right >= img_w) | (bottom >= img_h)
    return xy, side, clipped


# ---------------------------------------------------------------- кучки лута reveal

def _warm_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 45, 38), (23, 225, 170))
    b = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    r = frame[:, :, 2].astype(np.int16)
    warm = ((r >= g + 4) & (g >= b - 2)).astype(np.uint8) * 255
    return cv2.bitwise_and(m, warm)


def loot_spots(frame):
    """Яркие кучки лута (золото/красное/синее) с опорой на тёплый пьедестал.

    Возвращает список кластеров {'x','y','area','kind','parts'}.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    H, W = hsv.shape[:2]
    sx, sy = W / float(REF_W), H / float(REF_H)
    wm = _warm_mask(frame)
    x0, x1 = int(262 * sx), int(1430 * sx)
    y0, y1 = int(60 * sy), int(618 * sy)
    gold = cv2.inRange(hsv, _GOLD_LO, _GOLD_HI) > 0
    red = (cv2.inRange(hsv, _RED_LO1, _RED_HI1) > 0) | (cv2.inRange(hsv, _RED_LO2, _RED_HI2) > 0)
    blue = cv2.inRange(hsv, _BLUE_LO, _BLUE_HI) > 0
    raw = []
    for kind, m, lo, hi in [('gold', gold, 28, 900), ('red', red, 22, 1600), ('blue', blue, 22, 1600)]:
        mm = np.zeros((H, W), np.uint8)
        mm[y0:y1, x0:x1] = m[y0:y1, x0:x1]
        n, _labels, stats, cents = cv2.connectedComponentsWithStats(mm, 8)
        for k in range(1, n):
            a = int(stats[k, cv2.CC_STAT_AREA])
            if not (lo <= a <= hi):
                continue
            w, h = int(stats[k, cv2.CC_STAT_WIDTH]), int(stats[k, cv2.CC_STAT_HEIGHT])
            if w > 70 or h > 70:
                continue
            raw.append({'kind': kind, 'x': float(cents[k, 0]), 'y': float(cents[k, 1]),
                        'area': a, 'w': w, 'h': h})
    spots = []
    for b in raw:
        x, y = b['x'], b['y']
        xa, xb = int(max(0, x - 24)), int(min(W, x + 24))
        ya, yb = int(max(0, y + 4)), int(min(H, y + 34))
        if xb - xa < 8 or yb - ya < 8:
            continue
        frac = float((wm[ya:yb, xa:xb] > 0).mean())
        xa2, xb2 = int(max(0, x - 30)), int(min(W, x + 30))
        ya2, yb2 = int(max(0, y - 18)), int(min(H, y + 36))
        frac2 = float((wm[ya2:yb2, xa2:xb2] > 0).mean())
        if frac < 0.08 and frac2 < 0.10:
            continue
        b = dict(b)
        spots.append(b)
    spots.sort(key=lambda z: -z['area'])
    used = [False] * len(spots)
    clusters = []
    for i, b in enumerate(spots):
        if used[i]:
            continue
        grp = [b]
        used[i] = True
        for j in range(i + 1, len(spots)):
            if used[j]:
                continue
            if (abs(spots[j]['x'] - b['x']) <= 22 and abs(spots[j]['y'] - b['y']) <= 22
                    and (spots[j]['kind'] == b['kind'] or b['kind'] == 'gold'
                         or spots[j]['kind'] == 'gold')):
                grp.append(spots[j])
                used[j] = True
        tot = sum(g['area'] for g in grp)
        cx = sum(g['x'] * g['area'] for g in grp) / tot
        cy = sum(g['y'] * g['area'] for g in grp) / tot
        kinds = [g['kind'] for g in grp]
        kind = 'red' if 'red' in kinds else ('blue' if 'blue' in kinds and 'gold' not in kinds else 'gold')
        clusters.append({'x': cx, 'y': cy, 'area': tot, 'kind': kind, 'parts': len(grp)})
    return clusters


# ---------------------------------------------------------------- структурная подгонка решётки

def _rows_from_points(pts, row_tol=10.0, max_slope=0.06, max_rows=5):
    """Жадный row-line RANSAC по y; возвращает строки, отсортированные по среднему y."""
    n = len(pts)
    rem = set(range(n))
    rows = []
    while len(rows) < max_rows and len(rem) >= 2:
        idx = sorted(rem)
        best = None
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                dx = pts[j, 0] - pts[i, 0]
                if abs(dx) < 1e-6:
                    continue
                slope = (pts[j, 1] - pts[i, 1]) / dx
                if abs(slope) > max_slope:
                    continue
                y0 = pts[i, 1] - slope * pts[i, 0]
                inl = [k for k in idx if abs(pts[k, 1] - (y0 + slope * pts[k, 0])) <= row_tol]
                span = (max(pts[k, 0] for k in inl) - min(pts[k, 0] for k in inl)) if inl else 0.0
                key = (len(inl), span)
                if best is None or key > best[0]:
                    best = (key, inl, slope, y0)
        if best is None or best[0][0] < 2:
            break
        inl, slope, y0 = best[1], best[2], best[3]
        ys = pts[inl, 1]
        rows.append({'idx': inl, 'y': float(np.mean(ys)), 'slope': slope, 'y0': y0})
        rem -= set(inl)
        if best[0][0] < 3 and len(rows) >= 1:
            rows.pop()
            break
    rows.sort(key=lambda r: r['y'])
    return rows


def _row_progressions(row_pts, tol_x=11.0, step_lo=60.0, step_hi=320.0, top_k=10):
    """Арифметические прогрессии x_c = a + c*step (c=0..COLS-1) для точек строки."""
    m = len(row_pts)
    if m < 2:
        return []
    xs = row_pts[:, 0]
    cands = {}
    for i in range(m):
        for j in range(i + 1, m):
            dx = xs[j] - xs[i]
            if abs(dx) < 8:
                continue
            for dcol in range(1, COLS):
                step = dx / dcol
                if not (step_lo <= step <= step_hi):
                    continue
                for c_i in range(0, COLS - dcol):
                    for sign in (1, -1):
                        st = step * sign
                        a = xs[i] - c_i * st
                        pred = a + st * np.arange(COLS)
                        D = np.abs(xs[:, None] - pred[None, :])
                        si, pi = np.nonzero(D <= tol_x)
                        if si.size == 0:
                            continue
                        order = np.argsort(D[si, pi], kind='stable')
                        us, up, res = set(), set(), []
                        for k in order:
                            s_, p_ = int(si[k]), int(pi[k])
                            if s_ in us or p_ in up:
                                continue
                            us.add(s_)
                            up.add(p_)
                            res.append((p_, s_, float(D[s_, p_])))
                        if len(res) < 2:
                            continue
                        key = (round(a / 3.0), round(st / 3.0))
                        sc = (len(res), -sum(r[2] for r in res))
                        cur = cands.get(key)
                        if cur is None or sc > cur['score']:
                            cov = sorted(p_ for p_, _, _ in res)
                            cands[key] = {'a': float(a), 'step': float(st), 'score': sc,
                                          'cols': cov, 'resid': float(sum(r[2] for r in res)),
                                          'match': {p_: s_ for p_, s_, _ in res}}
    out = sorted(cands.values(), key=lambda c: (-c['score'][0], -c['score'][1]))
    ded = []
    for c in out:
        dup = False
        for d in ded:
            if (abs(c['a'] - d['a']) < tol_x * 0.8 and abs(c['step'] - d['step']) < tol_x * 0.6
                    and c['cols'] == d['cols']):
                dup = True
                break
        if not dup:
            ded.append(c)
        if len(ded) >= top_k:
            break
    return ded


def _match_all(pred, pts, tol):
    D = np.linalg.norm(pred[:, None, :] - pts[None, :, :], axis=2)
    si, pi = np.nonzero(D <= tol)
    if si.size == 0:
        return {}
    order = np.argsort(D[si, pi], kind='stable')
    us, up, out = set(), set(), {}
    for k in order:
        s, p = int(si[k]), int(pi[k])
        if s in us or p in up:
            continue
        us.add(s)
        up.add(p)
        out[s] = (p, float(D[s, p]))
    return out


def _refine(pts, pairs, tol, frame_w, frame_h):
    """Итеративно уточняем гомографию канонический UV -> кадр по парам (слот, точка)."""
    uv32 = UV.astype(np.float32)
    p32 = pts.astype(np.float32)
    slots = sorted(pairs)
    if len(slots) < 6:
        return None
    for _it in range(6):
        s = np.array(slots)
        p = np.array([pairs[k] for k in slots])
        Hs, _ = cv2.findHomography(uv32[s], p32[p], 0)
        if Hs is None:
            return None
        H = Hs.astype(np.float64)
        if not _valid_H(H, frame_w, frame_h):
            return None
        pred = apply_h(H, UV)
        m = _match_all(pred, pts, tol)
        if len(m) < len(slots) - 1:
            break
        pairs = {k: v[0] for k, v in m.items()}
        slots = sorted(pairs)
    s = np.array(slots)
    p = np.array([pairs[k] for k in slots])
    Hs, _ = cv2.findHomography(uv32[s], p32[p], 0)
    if Hs is None:
        return None
    H = Hs.astype(np.float64)
    if not _valid_H(H, frame_w, frame_h):
        return None
    pred = apply_h(H, UV)
    m = _match_all(pred, pts, tol)
    if len(m) < 6:
        return None
    resid = np.array([v[1] for v in m.values()])
    return {'H': H, 'pred': pred, 'match': m, 'inl': len(m),
            'rms': float(np.sqrt(np.mean(resid ** 2))), 'med': float(np.median(resid)),
            'max': float(resid.max())}


def fit_lattice_struct(pts, tol=13.0, row_tol=10.0, frame_w=REF_W, frame_h=REF_H):
    """Структурная подгонка решётки 4x6 без углов: строки -> прогрессии -> трапеция -> H.

    pts: (N,2) центры кандидатов. Возвращает dict(H, pred, match, inl, rms, med, max)
    или None. Слоты row-major (0 — верхний левый).
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 8:
        return None
    rows = _rows_from_points(pts, row_tol=row_tol)
    if len(rows) < 3:
        return None
    if len(rows) > ROWS:
        rows = sorted(rows, key=lambda r: -len(r['idx']))[:ROWS]
        rows.sort(key=lambda r: r['y'])
    if len(rows) != ROWS:
        return None
    row_cands = []
    for r in rows:
        rp = pts[r['idx']]
        c = _row_progressions(rp, tol_x=tol + 2.0)
        for cc in c:
            cc['gmatch'] = {col: r['idx'][li] for col, li in cc['match'].items()}
            cc['y'] = r['y']
        row_cands.append(c)
    if any(len(c) == 0 for c in row_cands):
        return None
    best = None
    for combo in itertools.product(*[c[:6] for c in row_cands]):
        a = np.array([c['a'] for c in combo])
        step = np.array([c['step'] for c in combo])
        y = np.array([c['y'] for c in combo])
        if not np.all(np.diff(step) > 0):
            continue
        ratios = step[1:] / step[:-1]
        if np.any(ratios < 1.005) or np.any(ratios > 1.35):
            continue
        da = np.diff(a)
        if np.any(da > 0.06 * step[:-1]) or np.any(da < -0.45 * step[:-1]):
            continue
        if np.any(np.diff(y) < 40):
            continue
        total = sum(c['score'][0] for c in combo)
        resid = sum(c['resid'] for c in combo)
        da_n = da / step[:-1]
        pen = abs(da_n[1] - da_n[0]) + abs(da_n[2] - da_n[1])
        ds = np.diff(np.log(step))
        pen += 0.5 * (abs(ds[1] - ds[0]) + abs(ds[2] - ds[1])) * step.mean()
        key = total * 100.0 - resid * 2.0 - pen * 60.0
        if best is None or key > best[0]:
            best = (key, combo)
    if best is None:
        return None
    combo = best[1]
    pairs = {}
    for r, c in enumerate(combo):
        for col, gi in c['gmatch'].items():
            pairs[r * COLS + col] = gi
    return _refine(pts, pairs, tol, frame_w, frame_h)


# ---------------------------------------------------------------- reveal: сетка по кучкам лута

def build_reveal_grid(pile_frames, frame_ref=None, frame_w=REF_W, frame_h=REF_H, board_fit=None):
    """Grid_reveal: дощечки (board_fit) + медиана кучек лута по кадрам показа.

    pile_frames: список (frame, t) или просто frame. frame_ref: кадр для подгонки
    дощечек (по умолчанию первый из pile_frames). Возвращает (Grid|None, info).
    """
    frames = []
    for pf in pile_frames:
        if isinstance(pf, (tuple, list)):
            frames.append(pf[0])
        else:
            frames.append(pf)
    if not frames:
        return None, {'reason': 'no frames'}
    if frame_ref is None:
        frame_ref = frames[-1]
    if board_fit is None:
        xy, _side, _clip = detect_boards(frame_ref)
        board_fit = fit_lattice_struct(xy, tol=13.0, frame_w=frame_w, frame_h=frame_h)
    if board_fit is None or board_fit.get('inl', 0) < 12:
        return None, {'reason': 'board lattice fit failed'}
    H = board_fit['H']
    g_board = grid_from_lattice_h(H, frame_w, frame_h)
    if g_board is None:
        return None, {'reason': 'invalid board homography'}
    bslots = g_board.slots.copy()
    bside = g_board.side.copy()
    # Наблюдения кучек лута по слотам дощечек (окно поиска вокруг слота).
    obs = [[] for _ in range(N_SLOTS)]
    for fr in frames:
        spots = loot_spots(fr)
        for s in range(N_SLOTS):
            bx, by = bslots[s]
            sd = bside[s]
            xa, xb = bx - 0.85 * sd, bx + 1.85 * sd
            ya, yb = by - 1.65 * sd, by + 0.35 * sd
            best = None
            for c in spots:
                if not (xa <= c['x'] <= xb and ya <= c['y'] <= yb):
                    continue
                if best is None or c['area'] > best[0]:
                    best = (c['area'], c)
            if best is not None:
                c = best[1]
                obs[s].append((c['x'], c['y']))
    pile = np.full((N_SLOTS, 2), np.nan)
    pile_kind = [''] * N_SLOTS
    nfr = np.zeros(N_SLOTS, int)
    for s in range(N_SLOTS):
        if not obs[s]:
            continue
        xs = np.array([o[0] for o in obs[s]])
        ys = np.array([o[1] for o in obs[s]])
        mx, my = float(np.median(xs)), float(np.median(ys))
        d = np.hypot(xs - mx, ys - my)
        tol = max(8.0, 0.35 * bside[s])
        keep = d <= tol
        if keep.sum() >= 1:
            pile[s] = (float(np.median(xs[keep])), float(np.median(ys[keep])))
            nfr[s] = int(keep.sum())
            pile_kind[s] = 'loot'
    off = pile - bslots
    slots = np.zeros((N_SLOTS, 2))
    for r in range(ROWS):
        idx = [r * COLS + c for c in range(COLS)]
        have = [s for s in idx if np.isfinite(pile[s, 0])]
        if have:
            med_off = np.median(off[have], axis=0)
        else:
            med_off = np.array([0.0, -0.4 * g_board.row_side[r]])
        for s in idx:
            slots[s] = pile[s] if np.isfinite(pile[s, 0]) else bslots[s] + med_off
    g = Grid(list(g_board.corners), frame_w, frame_h)
    g.slots = slots.copy()
    # ROI должен накрывать и кучки лута (они выше дощечек).
    x0, y0, x1, y1 = g.roi
    g.roi = (x0, max(0, y0 - int(0.5 * g.row_side[0])), x1, y1)
    rx0, ry0, rx1, ry1 = g.roi
    g.small_w = max(8, int(round((rx1 - rx0) * g.k)))
    g.small_h = max(8, int(round((ry1 - ry0) * g.k)))
    n_piles = int(np.sum(np.isfinite(pile[:, 0])))
    info = {'H_board': H.tolist(), 'inl': int(board_fit.get('inl', 0)),
            'rms': float(board_fit.get('rms', 0.0)),
            'med': float(board_fit.get('med', board_fit.get('rms', 0.0))),
            'max': float(board_fit.get('max', 0.0)),
            'n_piles': n_piles, 'nfr': nfr.tolist(), 'bslots': bslots.tolist(),
            'pile': pile.tolist(), 'slots': slots.tolist(), 'kind': pile_kind}
    return g, info


# ---------------------------------------------------------------- онлайн-калибраторы

class RevealCalibrator:
    """Накопитель попыток калибровки показа лута.

    Каждые `interval` с: детектор дощечек -> структурная подгонка ->
    серия подряд валидных подгонок с дрейфом углов <= drift_px за >= stable_span ->
    сборка Grid_reveal по кучкам лута. Возвращает (Grid|None, info|None).
    """

    def __init__(self, frame_w, frame_h, interval=0.25, min_inl=20, max_rms=5.0,
                 max_resid=12.0, drift_px=4.0, stable_span=0.24, min_piles=16,
                 history=6, tol=13.0):
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self.interval = float(interval)
        self.min_inl = int(min_inl)
        self.max_rms = float(max_rms)
        self.max_resid = float(max_resid)
        self.drift_px = float(drift_px)
        self.stable_span = float(stable_span)
        self.min_piles = int(min_piles)
        self.history = int(history)
        self.tol = float(tol)
        self._last_try = -1e9
        self._fits = []          # (t, corners(4,2), frame.copy())
        self.attempts = 0
        self.last_fit = None

    def reset(self):
        """Сбросить накопленную серию кадров показа и таймер попыток."""
        self._last_try = -1e9
        self._fits = []
        self.last_fit = None

    def observe(self, frame, t):
        """Попытка калибровки показа; вернуть (Grid|None, info|None) при стабильной серии."""
        if frame is None or getattr(frame, 'ndim', 0) < 2:
            return None, None
        if t - self._last_try < self.interval - 1e-6:
            return None, None
        self._last_try = float(t)
        self.attempts += 1
        xy, _side, _clip = detect_boards(frame)
        fit = fit_lattice_struct(xy, tol=self.tol, frame_w=self.frame_w, frame_h=self.frame_h)
        ok = (fit is not None and fit['inl'] >= self.min_inl and fit['rms'] <= self.max_rms
              and fit['max'] <= self.max_resid)
        if not ok:
            self._fits.clear()
            self.last_fit = {'t': float(t), 'ok': False,
                             'inl': int(fit['inl']) if fit else 0}
            return None, None
        corners = np.asarray(fit['pred'], dtype=np.float64)[list(_CORNER_SLOTS)]
        self.last_fit = {'t': float(t), 'ok': True, 'inl': int(fit['inl']),
                         'rms': float(fit['rms']), 'max': float(fit['max'])}
        self._fits.append((float(t), corners, frame.copy()))
        while len(self._fits) > self.history:
            self._fits.pop(0)
        # Дрейф углов за ~stable_span: текущая подгонка против ближайшей
        # предыдущей, отстоящей не меньше чем на stable_span.
        old = None
        for ft, _c, _f in reversed(self._fits[:-1]):
            if t - ft >= self.stable_span - 1e-6:
                old = (ft, _c)
                break
        if old is None:
            return None, None
        drift = float(np.max(np.linalg.norm(corners - old[1], axis=1)))
        if drift > self.drift_px:
            return None, None
        # Кучки лута берём только с кадров устойчивой серии (камера уже почти
        # стояла), иначе смазанные кадры перелёта сдвигают центры кучек.
        stable = [(ft, fc, ff) for ft, fc, ff in self._fits
                  if float(np.max(np.linalg.norm(fc - corners, axis=1))) <= self.drift_px]
        pile_frames = [ff for _ft, _fc, ff in stable[-4:]]
        g, info = build_reveal_grid(pile_frames, frame_ref=frame, frame_w=self.frame_w,
                                    frame_h=self.frame_h, board_fit=fit)
        if g is None or info.get('n_piles', 0) < self.min_piles:
            return None, None
        info = dict(info)
        info.update({'drift': drift, 't': float(t), 'span': float(t - old[0]),
                     'n_fits': len(self._fits)})
        self._fits.clear()
        return g, info


class FieldCalibrator:
    """Накопитель попыток калибровки поля по крышкам ящиков.

    Источник 1 (основной, самодостаточный): detect_lids + fit_lattice_struct.
    Источник 2 (запасной): гомография CrateTracker, переданная в observe(...,
    tracker_state=...) — принимается только после той же проверки стабильности
    и согласия с крышками, если крышки в этом кадре видны.

    Замок: серия из >= min_fits подряд валидных попыток с разбросом углов
    <= scatter_px, охватом >= stable_span и не раньше min_after_drop с после
    падения ящиков (короткие «стоянки» камеры в начале падения не принимаются).
    """

    def __init__(self, frame_w, frame_h, interval=0.25, min_inl=20, max_rms=5.0,
                 max_resid=12.0, scatter_px=2.5, min_fits=3, stable_span=0.45,
                 min_after_drop=1.2, agree_px=6.0, min_tracker_count=20,
                 tracker_base_corners=None, tol=13.0, lid_min_side=15.0):
        self.frame_w = int(frame_w)
        self.frame_h = int(frame_h)
        self.interval = float(interval)
        self.min_inl = int(min_inl)
        self.max_rms = float(max_rms)
        self.max_resid = float(max_resid)
        self.scatter_px = float(scatter_px)
        self.min_fits = int(min_fits)
        self.stable_span = float(stable_span)
        self.min_after_drop = float(min_after_drop)
        self.agree_px = float(agree_px)
        self.min_tracker_count = int(min_tracker_count)
        self.tracker_base_corners = (None if tracker_base_corners is None
                                     else np.asarray(tracker_base_corners, dtype=np.float64))
        self.tol = float(tol)
        self.lid_min_side = float(lid_min_side)
        self.t_drop = None
        self._last_try = -1e9
        self._lid_run = []       # (t, corners(4,2), fit)
        self._trk_run = []       # (t, corners(4,2), count)
        self.attempts = 0
        self.last_lid = None
        self.last_tracker_count = 0

    def reset(self, t_drop=None):
        """Сбросить серии наблюдений поля; t_drop — момент падения ящиков."""
        self.t_drop = None if t_drop is None else float(t_drop)
        self._last_try = -1e9
        self._lid_run = []
        self._trk_run = []
        self.last_lid = None
        self.last_tracker_count = 0

    def _push_run(self, run, t, corners):
        """Добавить наблюдение в серию; при скачке > scatter начать серию заново."""
        if run:
            _med, dmax = _corners_scatter([c for _t, c in run] + [corners])
            if dmax > self.scatter_px:
                run.clear()
        run.append((float(t), corners))
        return run

    def _ready(self, run, t):
        if len(run) < self.min_fits:
            return None
        if t - run[0][0] < self.stable_span - 1e-6:
            return None
        med, dmax = _corners_scatter([c for _t, c in run])
        if dmax > self.scatter_px:
            return None
        return med, dmax

    def observe(self, frame, t, tracker_state=None):
        """Попытка калибровки поля. Возвращает (Grid|None, info|None)."""
        if self.t_drop is not None and t - self.t_drop < self.min_after_drop - 1e-6:
            return None, None
        if t - self._last_try < self.interval - 1e-6:
            return None, None
        self._last_try = float(t)
        self.attempts += 1
        # --- крышки: структурная подгонка
        lid_corners = None
        lid_fit = None
        if frame is not None and getattr(frame, 'ndim', 0) >= 2:
            xy, side, _clip = detect_lids(frame)
            big = side >= self.lid_min_side
            if int(big.sum()) >= 8:
                lid_fit = fit_lattice_struct(xy[big], tol=self.tol,
                                             frame_w=self.frame_w, frame_h=self.frame_h)
            if lid_fit is not None and lid_fit['inl'] >= self.min_inl and lid_fit['rms'] <= self.max_rms \
                    and lid_fit['max'] <= self.max_resid:
                lid_corners = np.asarray(lid_fit['pred'], dtype=np.float64)[list(_CORNER_SLOTS)]
                self._push_run(self._lid_run, t, lid_corners)
            else:
                self._lid_run.clear()
                if lid_fit is not None and lid_fit['inl'] < self.min_inl:
                    lid_fit = None
        else:
            self._lid_run.clear()
        self.last_lid = (None if lid_fit is None else
                         {'t': float(t), 'inl': int(lid_fit['inl']), 'rms': float(lid_fit['rms']),
                          'max': float(lid_fit['max']), 'corners': lid_corners})
        # --- трекер (если передан): H -> углы; копим только при count >= порога
        trk_corners = None
        trk_count = 0
        trk_state = tracker_state if tracker_state is not None else None
        if trk_state is None:
            # допускаем и объект CrateTracker (у него есть .state)
            st = getattr(tracker_state, 'state', None)
            trk_state = st
        if trk_state is not None:
            trk_count = int(getattr(trk_state, 'count', 0) or 0)
            H = getattr(trk_state, 'homography', None)
            g_t = None
            if trk_count >= self.min_tracker_count and H is not None:
                g_t = grid_from_tracker_homography(H, self.frame_w, self.frame_h,
                                                   self.tracker_base_corners)
                if g_t is not None:
                    trk_corners = grid_corners_uv(g_t)
                    self._push_run(self._trk_run, t, trk_corners)
            if trk_corners is None:
                self._trk_run.clear()
        self.last_tracker_count = trk_count
        # --- проверка замка
        lid_ready = self._ready(self._lid_run, t)
        trk_ready = self._ready(self._trk_run, t) if trk_corners is not None else None
        if lid_ready is not None:
            med, dmax = lid_ready
            # трекер в этом же кадре противоречит крышкам -> не запираемся
            if trk_corners is not None:
                if float(np.max(np.linalg.norm(trk_corners - med, axis=1))) > self.agree_px:
                    return None, None
            g = self._grid_from_corners(med)
            if g is not None:
                run = self._lid_run
                info = {'source': 'lids', 'inl': int(lid_fit['inl']), 'rms': float(lid_fit['rms']),
                        'max': float(lid_fit['max']), 'n': len(run),
                        'span': float(t - run[0][0]), 'scatter': dmax,
                        'corners': med.tolist()}
                self._lid_run = []
                self._trk_run = []
                return g, info
        if trk_ready is not None:
            med, dmax = trk_ready
            # если крышки в этом кадре валидны, они должны соглашаться с трекером
            if lid_corners is not None:
                if float(np.max(np.linalg.norm(lid_corners - med, axis=1))) > self.agree_px:
                    return None, None
            g = self._grid_from_corners(med)
            if g is not None:
                run = self._trk_run
                info = {'source': 'tracker', 'count': trk_count, 'n': len(run),
                        'span': float(t - run[0][0]), 'scatter': dmax,
                        'corners': med.tolist()}
                self._lid_run = []
                self._trk_run = []
                return g, info
        return None, None

    def _grid_from_corners(self, corners):
        return grid_from_corners(corners, self.frame_w, self.frame_h)
