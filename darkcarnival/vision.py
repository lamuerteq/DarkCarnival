"""Геометрия поля и всё, что считается по пикселям одного кадра.

Только пиксели экрана: ничего не читаем из памяти игры и ничего не нажимаем.

Координаты: пиксели клиентской области окна Dota (или кадра записи).
Слоты 0..23 идут рядами слева направо, 0 — верхний левый.
"""
from __future__ import annotations

import cv2
import numpy as np
import base64
import zlib
from typing import Any, Mapping, Sequence

COLS, ROWS = 6, 4
N_SLOTS = COLS * ROWS

# Small binary glyph template of the game's Russian «НАЧАЛИ», not a screenshot.
# Match only the announcement area, after at least one decoded shuffle burst.
_START_GLYPHS = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(
    'eJyVkDFqAzEQRf9EkGkWbetCaK/gdDIx5Cp7BFVhDYGMceFrjUnhLmeYLl3YKpWxMpu4D5lCQmL+nz8P+LtoOe5ujx5bTEFmMgztoBHGwlIzMqjNE2mC0RxJWFFyRAmS8ES6xgUc9sqoQaKVezwKrBayiErvDOWCFBkv5KYPais6w/ttkOI/qxRQRowl8cwodDjIGCM6t/z0CKi1dHRSEqs7HZp1zEcpCesUcwntEsRe5+iTw/58XCLUyF+kbl03tkTIpNDKWEeekg90DVZ98030GpYIrUkI7eqaQbzPvSvG6noOtlBgMLqElGG/FMxBvEk4SvqhkAv8NmzsRuEM0j7B1562sIydItEH8Iyendm/6xsMEGxE'
)), dtype=np.uint8))[:28 * 131].reshape(28, 131).astype(np.float32)

# English UI «BEGIN» in the same announcement area (28x90 binary glyphs,
# extracted from the 1440x810 frame at 27.5 s of 2026-12-22 18-09-29.mp4
# after the identical ROI resize/white mask). Same packing as _START_GLYPHS.
_EN_START_GLYPHS = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(
    'eNqFjzFuw1AIhv8npHqDNUOUXIOhUq7SI2S0FCkm4gC5UAdL3nsGLA9Z3+jByitp56oMDPDBB8DfET95GIeV2m0JVNnkSS36Hu90dy91xwJGRPZAHmSqCs3JFcHM2AN6gpK7dQBzMOZILOHPhKu+HPGwkFW2nNMsUSq4ezIfGI+xTdbcfTLtE9ZU1WDhlOxUD0q3yRhvzPSFOEcZS6oupnvFGR8Raew4T0y4rJRraHzddcUSS73K5CY21NMmbZ6j1GOVht8H8W98A51rYWo='
)), dtype=np.uint8))[:28 * 90].reshape(28, 90).astype(np.float32)

_START_TEMPLATES = (_START_GLYPHS, _EN_START_GLYPHS)
START_SIGNAL_MIN = 0.68


def start_signal_score(frame: np.ndarray) -> float:
    """Best template-match score of «НАЧАЛИ» / «BEGIN» in the announcement ROI."""
    h, w = frame.shape[:2]
    roi = frame[int(130 * h / 810):int(195 * h / 810),
                int(600 * w / 1440):int(845 * w / 1440)]
    if roi.size == 0:
        return 0.0
    roi = cv2.resize(roi, (245, 65), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] < 85) & (hsv[:, :, 2] > 145)).astype(np.float32)
    best = 0.0
    for tpl in _START_TEMPLATES:
        score = cv2.matchTemplate(mask, tpl, cv2.TM_CCOEFF_NORMED)
        best = max(best, float(score.max()))
    return best


def start_signal(frame: np.ndarray) -> bool:
    """Recognise «НАЧАЛИ» (RU) or «BEGIN» (EN) without OCR (16:9 UI scale)."""
    return bool(start_signal_score(frame) > START_SIGNAL_MIN)

# Эталон: запись 1440x810 (16:9), камера мини-игры. Центры крышек 4 угловых ящиков.
REF_W, REF_H = 1440, 810
REF_CORNERS = [(408.0, 101.0), (1035.0, 103.0), (271.0, 440.0), (1170.0, 438.0)]
# Размер крышки ящика по рядам (px на эталоне) и шаг между слотами в ряду.
REF_ROW_SIDE = np.array([24.9, 28.8, 35.9, 47.7])
REF_ROW_STEP = np.array([125.4, 139.4, 157.2, 179.8])

# Маска крышки ящика: серо-розовая, малонасыщенная, средней яркости.
LID_S_MAX = 100
LID_V_MIN, LID_V_MAX = 45, 170
# cv2.inRange по HSV (8-бит: H 0..179, S/V 0..255): S < 100, 45 < V < 170.
_LID_LO = (0, 0, LID_V_MIN + 1)
_LID_HI = (179, LID_S_MAX - 1, LID_V_MAX - 1)
# Целевой размер крышки верхнего ряда на уменьшенной карте (px).
EVIDENCE_SIDE = 12.5

# Пороги цветовых масок лута (HSV, как в loot_metrics/patch_metrics).
_GOLD_LO, _GOLD_HI = (10, 90, 105), (34, 255, 255)
_RED_LO1, _RED_HI1 = (0, 140, 110), (7, 255, 255)
_RED_LO2, _RED_HI2 = (172, 140, 110), (179, 255, 255)
_BLUE_LO, _BLUE_HI = (90, 90, 80), (130, 255, 255)

_CC_ALGO = getattr(cv2, 'connectedComponentsWithStatsWithAlgorithm', None)
_CCL_FAST = getattr(cv2, 'CCL_SPAGHETTI', None)


def _cc_with_stats(mask: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """8-связная CCL со статистикой; быстрый алгоритм OpenCV, если доступен."""
    if _CC_ALGO is not None and _CCL_FAST is not None:
        try:
            return _CC_ALGO(mask, 8, cv2.CV_32S, _CCL_FAST)
        except cv2.error:
            pass
    return cv2.connectedComponentsWithStats(mask, 8)


def grid_homography(corners: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    src = np.float32([[0, 0], [1, 0], [0, 1], [1, 1]])
    return cv2.getPerspectiveTransform(src, np.float32(corners))


def _apply(H: np.ndarray, u: float, v: float) -> tuple[float, float]:
    q = H @ np.array([u, v, 1.0])
    return float(q[0] / q[2]), float(q[1] / q[2])


class Grid:
    """24 слота поля для конкретного размера кадра."""

    corners: list[tuple[float, float]]
    w: int
    h: int
    H: np.ndarray
    slots: np.ndarray
    row_side: np.ndarray
    side: np.ndarray
    roi: tuple[int, int, int, int]
    k: float
    small_w: int
    small_h: int

    def __init__(self, corners: Sequence[Sequence[float]], frame_w: int, frame_h: int) -> None:
        self.corners = [tuple(map(float, p)) for p in corners]
        self.w, self.h = int(frame_w), int(frame_h)
        H = grid_homography(self.corners)
        self.H = H
        pts = [_apply(H, c / (COLS - 1), r / (ROWS - 1)) for r in range(ROWS) for c in range(COLS)]
        self.slots = np.array(pts, dtype=np.float64)              # центры крышек
        rows = np.arange(N_SLOTS) // COLS
        step = np.array([np.linalg.norm(self.slots[r * COLS + COLS - 1] - self.slots[r * COLS]) / (COLS - 1)
                         for r in range(ROWS)])
        self.row_side = REF_ROW_SIDE * step / REF_ROW_STEP
        self.side = self.row_side[rows]                           # размер крышки у каждого слота
        # область поля (с запасом) — всё зрение работает только в ней
        m = 0.12
        quad = np.array([_apply(H, u, v) for u, v in ((-m, -m), (1 + m, -m), (1 + m, 1 + m), (-m, 1 + m))])
        x0, y0 = np.floor(quad.min(0) - [0, 1.2 * self.row_side[0]]).astype(int)
        x1, y1 = np.ceil(quad.max(0) + [0, 2.0 * self.row_side[-1]]).astype(int)
        self.roi = (max(0, x0), max(0, y0), min(self.w, x1), min(self.h, y1))
        self.k = min(1.0, EVIDENCE_SIDE / float(self.row_side[0]))   # масштаб карты улик
        rx0, ry0, rx1, ry1 = self.roi
        self.small_w = max(8, int(round((rx1 - rx0) * self.k)))
        self.small_h = max(8, int(round((ry1 - ry0) * self.k)))

    # ---- перевод координат в уменьшенную карту
    def to_small(self, pts: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        return (pts - [self.roi[0], self.roi[1]]) * self.k

    def side_at_y(self, y: float | np.ndarray) -> np.ndarray | float:
        """Размер крышки на высоте y (интерполяция по рядам)."""
        ys = self.slots[::COLS, 1]
        return np.interp(y, ys, self.row_side)

    @staticmethod
    def from_config(cfg: Mapping[str, Any], frame_w: int, frame_h: int) -> Grid:
        cw = float(cfg.get('client_w') or REF_W)
        ch = float(cfg.get('client_h') or REF_H)
        sx, sy = frame_w / cw, frame_h / ch
        corners = [(float(x) * sx, float(y) * sy) for x, y in cfg.get('corners') or REF_CORNERS]
        return Grid(corners, frame_w, frame_h)


# ---------------------------------------------------------------- улики крышек

class Evidence:
    """Карта «здесь крышка ящика» одного кадра + быстрые средние по окнам."""

    map: np.ndarray
    ii: np.ndarray
    hsv: np.ndarray
    grid: Grid

    def __init__(self, frame: np.ndarray, grid: Grid) -> None:
        x0, y0, x1, y1 = grid.roi
        roi = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # cv2.inRange + масштабирование на месте: тот же float32 0/1, что и
        # ((s < S) & (v > V0) & (v < V1)).astype(float32), но без медленной
        # булевой маски numpy по всему ROI.
        m = cv2.inRange(hsv, _LID_LO, _LID_HI).astype(np.float32)
        m *= np.float32(1.0 / 255.0)
        if grid.k < 1.0:
            m = cv2.resize(m, (grid.small_w, grid.small_h), interpolation=cv2.INTER_AREA)
        self.map = m
        self.ii = cv2.integral(m, sdepth=cv2.CV_64F)
        self.hsv = hsv
        self.grid = grid

    @staticmethod
    def _box_indices(pts_small: np.ndarray, half: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Индексы интегральной карты для окон box_mean (не зависят от кадра)."""
        p = np.asarray(pts_small, dtype=np.float64).reshape(-1, 2)
        hh = np.maximum(1.0, np.asarray(half, dtype=np.float64).reshape(-1))
        x0 = np.clip(np.round(p[:, 0] - hh), 0, w).astype(np.intp)
        x1 = np.clip(np.round(p[:, 0] + hh) + 1, 0, w).astype(np.intp)
        y0 = np.clip(np.round(p[:, 1] - hh), 0, h).astype(np.intp)
        y1 = np.clip(np.round(p[:, 1] + hh) + 1, 0, h).astype(np.intp)
        area = np.maximum(1, (x1 - x0) * (y1 - y0)).astype(np.float64)
        valid = (x1 > x0) & (y1 > y0)
        return x0, x1, y0, y1, area, valid

    def box_mean(self, pts_small: np.ndarray, half: np.ndarray) -> np.ndarray:
        """Средняя доля «крышки» в квадратах с центрами pts_small и полуразмером half."""
        h, w = self.map.shape
        return self.box_mean_at(self._box_indices(pts_small, half, w, h))

    def box_mean_at(self, idx: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
        """box_mean по предвычисленным индексам (быстрый путь для BurstDecoder)."""
        x0, x1, y0, y1, area, valid = idx
        ii = self.ii
        s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
        return np.where(valid, s / area, 0.0)

    def occupancy(self) -> np.ndarray:
        """Доля крышки в центре каждого слота (ящик стоит ≈ 0.6-1, пусто ≈ 0-0.2)."""
        g = self.grid
        return self.box_mean(g.to_small(g.slots), 0.34 * g.side * g.k)


# ---------------------------------------------------------------- лут

class _LootLayout:
    """Окна лута 24 слотов, упакованные в один холст.

    HSV-маски gold/red/blue и CCL считаются пачкой: 4 вызова inRange + 1 CCL
    на кадр вместо 24 split + булевых масок + 24 CCL по слотам. Окна разделены
    нулевыми строками/столбцами, поэтому связные компоненты не выходят за своё
    окно, а нулевой фон не попадает ни в одну из цветовых масок. Буферы
    переиспользуются; вызывать из одного потока (декодер).
    """

    def __init__(self, grid: Grid) -> None:
        x0r, y0r = int(grid.roi[0]), int(grid.roi[1])
        Wr, Hr = int(grid.roi[2]) - x0r, int(grid.roi[3]) - y0r
        self.roi_w, self.roi_h = Wr, Hr
        rows = []
        for r in range(ROWS):
            row = []
            for c in range(COLS):
                k = r * COLS + c
                x, y = grid.slots[k]
                sd = grid.side[k]
                # те же границы окон, что и в исходном loot_metrics
                xa = int(max(0, x - 1.3 * sd - x0r)); xb = int(min(Wr, x + 1.3 * sd - x0r))
                ya = int(max(0, y - 0.6 * sd - y0r)); yb = int(min(Hr, y + 1.8 * sd - y0r))
                if xb - xa < 4 or yb - ya < 4:
                    continue
                row.append((k, xa, xb, ya, yb, 1.0 / (float(sd) * float(sd))))
            rows.append(row)

        self.bands = []          # (k, dx, dy, ww, hh, inv, xa, ya, xb, yb)
        self.band_starts = []    # верхняя строка полосы на холсте
        self.band_xstarts = []   # x-начала окон полосы (для привязки компонент)
        self.band_slots = []     # слоты окон полосы
        self.band_invs = []      # 1/side^2 окон полосы
        y = 0
        max_w = 0
        for row in rows:
            if not row:
                continue
            ch = max(w[4] - w[3] for w in row)
            wsum = sum(w[2] - w[1] + 1 for w in row)
            max_w = max(max_w, wsum)
            x = 0
            xs, slots, invs = [], [], []
            for k, xa, xb, ya, yb, inv in row:
                ww, hh = xb - xa, yb - ya
                self.bands.append((k, x, y, ww, hh, inv, xa, ya, xb, yb))
                xs.append(x); slots.append(k); invs.append(inv)
                x += ww + 1
            self.band_starts.append(y)
            self.band_xstarts.append(np.asarray(xs, dtype=np.intp))
            self.band_slots.append(np.asarray(slots, dtype=np.intp))
            self.band_invs.append(np.asarray(invs, dtype=np.float64))
            y += ch + 1
        self.band_starts = np.asarray(self.band_starts, dtype=np.intp)
        self.canvas_h = max(1, y)
        self.canvas_w = max(1, max_w)
        # переиспользуемые буферы (один поток)
        self.buf = np.zeros((self.canvas_h, self.canvas_w, 3), np.uint8)
        self.gm = np.empty((self.canvas_h, self.canvas_w), np.uint8)
        self.r1 = np.empty_like(self.gm)
        self.r2 = np.empty_like(self.gm)
        self.rm = np.empty_like(self.gm)
        self.bm = np.empty_like(self.gm)


def _loot_metrics_slow(evid: Evidence) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Исходный поэлементный расчёт (запасной путь при несовпадении ROI)."""
    g = evid.grid
    hsv = evid.hsv
    x0r, y0r = g.roi[0], g.roi[1]
    H, W = hsv.shape[:2]
    gold = np.zeros(N_SLOTS)
    red = np.zeros(N_SLOTS)
    blue = np.zeros(N_SLOTS)
    for k, (x, y) in enumerate(g.slots):
        sd = g.side[k]
        xa = int(max(0, x - 1.3 * sd - x0r)); xb = int(min(W, x + 1.3 * sd - x0r))
        ya = int(max(0, y - 0.6 * sd - y0r)); yb = int(min(H, y + 1.8 * sd - y0r))
        if xb - xa < 4 or yb - ya < 4:
            continue
        h, s, v = cv2.split(hsv[ya:yb, xa:xb])
        gm = ((h >= 10) & (h <= 34) & (s >= 90) & (v >= 105)).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(gm, 8)
        if n > 1:
            gold[k] = st[1:, cv2.CC_STAT_AREA].max() / (sd * sd)
        red[k] = float((((h <= 7) | (h >= 172)) & (s >= 140) & (v >= 110)).sum()) / (sd * sd)
        blue[k] = float(((h >= 90) & (h <= 130) & (s >= 90) & (v >= 80)).sum()) / (sd * sd)
    return gold, red, blue


def loot_metrics(evid: Evidence) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Площади пятен лута у каждого пьедестала (в долях side²).

    gold — самое большое жёлтое пятно (куча золота),
    red  — красное (сердце), blue — синее (книга).
    """
    g = evid.grid
    hsv = evid.hsv
    H, W = hsv.shape[:2]
    layout = getattr(g, '_loot_layout', None)
    if layout is None:
        layout = _LootLayout(g)
        g._loot_layout = layout
    if layout.roi_h != H or layout.roi_w != W:
        return _loot_metrics_slow(evid)

    canvas = layout.buf
    canvas.fill(0)
    for k, dx, dy, ww, hh, inv, xa, ya, xb, yb in layout.bands:
        canvas[dy:dy + hh, dx:dx + ww] = hsv[ya:yb, xa:xb]

    gold = np.zeros(N_SLOTS)
    red = np.zeros(N_SLOTS)
    blue = np.zeros(N_SLOTS)
    cv2.inRange(canvas, _GOLD_LO, _GOLD_HI, layout.gm)
    n, _, stats, _ = _cc_with_stats(layout.gm)
    if n > 1:
        top = stats[1:, cv2.CC_STAT_TOP]
        left = stats[1:, cv2.CC_STAT_LEFT]
        area = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        band = np.searchsorted(layout.band_starts, top, side='right') - 1
        for b in range(len(layout.band_starts)):
            sel = band == b
            if not sel.any():
                continue
            xs = layout.band_xstarts[b]
            win = np.searchsorted(xs, left[sel], side='right') - 1
            ok = (win >= 0) & (win < len(xs))
            if not ok.all():
                sel_idx = np.flatnonzero(sel)[ok]
                win = win[ok]
            else:
                sel_idx = np.flatnonzero(sel)
            if sel_idx.size == 0:
                continue
            slot = layout.band_slots[b][win]
            inv = layout.band_invs[b][win]
            np.maximum.at(gold, slot, area[sel_idx] * inv)

    cv2.inRange(canvas, _RED_LO1, _RED_HI1, layout.r1)
    cv2.inRange(canvas, _RED_LO2, _RED_HI2, layout.r2)
    cv2.bitwise_or(layout.r1, layout.r2, layout.rm)
    cv2.inRange(canvas, _BLUE_LO, _BLUE_HI, layout.bm)
    rm, bm = layout.rm, layout.bm
    for k, dx, dy, ww, hh, inv, xa, ya, xb, yb in layout.bands:
        red[k] = np.count_nonzero(rm[dy:dy + hh, dx:dx + ww]) * inv
        blue[k] = np.count_nonzero(bm[dy:dy + hh, dx:dx + ww]) * inv
    return gold, red, blue


def loot_visible(gold: np.ndarray, red: np.ndarray, blue: np.ndarray) -> np.ndarray:
    return (gold > 0.03) | (red > 0.10) | (blue > 0.05)


# итоговые метки
BIG = 'big'        # большой мешок 500
HEART = 'heart'
OTHER = 'other'    # малый мешок / книга / пусто — неважно
UNKNOWN = 'unknown'

LOOT_RU = {BIG: 'МЕШОК 500', HEART: 'СЕРДЦЕ', OTHER: '—', UNKNOWN: '?'}


# Окно лута у пьедестала, приведённое к одному размеру для всех рядов:
# x = центр ± 1.3·side, y = центр − 0.6·side … + 1.8·side.
PATCH_W, PATCH_H = 64, 60
PATCH_SIDE = PATCH_W / 2.6
GOLD_MAX_W = 0.40       # куча золота не шире/не выше этих долей окна
GOLD_MAX_H = 0.29
# Допуск привязки кучи к месту мешка (доли окна). По вертикали вниз он больше:
# лут на пьедесталах рисуется ниже центров крышек сетки (и камера/раскладка
# могут сдвигать его ещё), поэтому жёсткий допуск 0.11 терял край кучи.
# Вверх/в стороны допуск умеренный, чтобы не ловить жёлтые части героев.
ANCHOR_TOL_X = 0.20
ANCHOR_TOL_UP = 0.18
ANCHOR_TOL_DOWN = 0.26
ANCHOR_TOL = ANCHOR_TOL_X     # прежнее имя (горизонтальный допуск)

# Геометрия окна в единицах стороны крышки (side): ширина окна 2.6·side,
# поэтому side = PATCH_W / 2.6 пикселей патча.
_PATCH_SIDE_PX = PATCH_W / 2.6
_PATCH_AREA_S2 = _PATCH_SIDE_PX * _PATCH_SIDE_PX

# Сердце — компактное красное пятно (на эталонах 0.39-0.85 side², bbox ≤ 1.8 side).
# Крупные красные блобы-окклюдеры/эффекты (2.3-4.6 side²) сердцем не считаются.
HEART_MIN_AREA = 0.15
HEART_MAX_AREA = 1.4       # потолок суммарной красной площади, side²
HEART_MAX_CC = 1.3         # потолок крупнейшей красной компоненты, side²
HEART_MAX_EXTENT = 2.0     # потолок стороны bbox красного пятна, side

# Инородный окклюдер поверх слота: большой однотонный блоб чужого цвета
# (палитра эффектов: яркие красный/синий/зелёный/жёлтый/пурпурный, белый,
# серый, тёмно-серый). Пороги — площадь крупнейшей компоненты в side².
# На чистых кадрах всех эталонных записей максимумы: яркий насыщенный 1.27,
# белый 0.06, серый 0.38, тёмный нейтральный 0.81 side² — запас ≥ 1.8x.
OCCLUDED_CONF = 0.3
FOREIGN_BLOB_CHECKS = (
    (1.8, 0.4),    # (S >= 80, V >= 80) — яркий насыщенный цвет
    (0.6, 0.4),    # (S < 60, V >= 150) — белый
    (0.9, 0.4),    # (S < 65, 60 <= V < 170) — серый
    (1.5, 0.4),    # (S < 70, V < 100) — тёмный нейтральный (не зелёный фон)
)


def _largest_cc_norm(mask: np.ndarray) -> tuple[float, float, float, float]:
    """(площадь/side², ширина/side, высота/side, заполненность bbox) крупнейшей 8-CC."""
    n, _, st, _ = _cc_with_stats(mask.astype(np.uint8))
    if n <= 1:
        return 0.0, 0.0, 0.0, 0.0
    areas = st[1:, cv2.CC_STAT_AREA]
    i = 1 + int(np.argmax(areas))
    area_px = float(st[i, cv2.CC_STAT_AREA])
    w_px = float(st[i, cv2.CC_STAT_WIDTH])
    h_px = float(st[i, cv2.CC_STAT_HEIGHT])
    return (area_px / _PATCH_AREA_S2,
            w_px / _PATCH_SIDE_PX,
            h_px / _PATCH_SIDE_PX,
            area_px / max(1.0, w_px * h_px))


def _foreign_occluded_hsv(hsv: np.ndarray) -> bool:
    """Слот закрыт крупным инородным (не лут) однотонным блобом-окклюдером."""
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    masks = (
        (s >= 80) & (v >= 80),
        (s < 60) & (v >= 150),
        (s < 65) & (v >= 60) & (v < 170),
        (s < 70) & (v < 100),
    )
    for mask, (thr_area, thr_fill) in zip(masks, FOREIGN_BLOB_CHECKS):
        area, w, h, fill = _largest_cc_norm(mask)
        if area >= thr_area and fill >= thr_fill and max(w, h) >= 1.0:
            return True
    return False


def _foreign_occluded(patch: np.ndarray) -> bool:
    return _foreign_occluded_hsv(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))


def _heart_blob_valid_hsv(hsv: np.ndarray) -> bool:
    """Красное пятно слота похоже на компактное сердце, а не на красный окклюдер."""
    rm = cv2.bitwise_or(cv2.inRange(hsv, _RED_LO1, _RED_HI1),
                        cv2.inRange(hsv, _RED_LO2, _RED_HI2))
    total = float(cv2.countNonZero(rm)) / _PATCH_AREA_S2
    if total < HEART_MIN_AREA or total > HEART_MAX_AREA:
        return False
    n, _, st, _ = _cc_with_stats(rm)
    if n <= 1:
        return False
    max_cc = float(st[1:, cv2.CC_STAT_AREA].max()) / _PATCH_AREA_S2
    if max_cc > HEART_MAX_CC:
        return False
    x, y, w, h = cv2.boundingRect(rm)
    if max(w, h) / _PATCH_SIDE_PX > HEART_MAX_EXTENT:
        return False
    return True


def _heart_blob_valid(patch: np.ndarray) -> bool:
    return _heart_blob_valid_hsv(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))


def loot_patches(frame: np.ndarray, grid: Grid) -> np.ndarray:
    """24 окна лута (BGR, PATCH_H x PATCH_W) из полного кадра."""
    out = np.zeros((N_SLOTS, PATCH_H, PATCH_W, 3), np.uint8)
    H, W = frame.shape[:2]
    for k, (x, y) in enumerate(grid.slots):
        sd = grid.side[k]
        xa, xb = int(round(x - 1.3 * sd)), int(round(x + 1.3 * sd))
        ya, yb = int(round(y - 0.6 * sd)), int(round(y + 1.8 * sd))
        p = frame[max(0, ya):min(H, yb), max(0, xa):min(W, xb)]
        if p.shape[0] >= 4 and p.shape[1] >= 4:
            out[k] = cv2.resize(p, (PATCH_W, PATCH_H), interpolation=cv2.INTER_AREA)
    return out


def bag_anchor(k: int) -> tuple[float, float]:
    """Где в окне лута лежит куча золота большого мешка у слота k (доли окна).
    Подогнано по обеим записям (ошибка < 0.025): камера мини-игры фиксирована."""
    r, c = divmod(k, COLS)
    return 0.6685 - 0.0807 * c, 0.7067 - 0.1039 * r


def _gold_pair_hsv(hsv: np.ndarray, anchor: tuple[float, float] | None = None) -> tuple[float, float]:
    """(gold с привязкой к месту, gold без привязки) из одной HSV-картинки.

    Один inRange + один CCL на патч; фильтры те же, что в patch_metrics.
    Куски одной кучи рядом с якорем (трава/UI могут её разрезать) суммируются.
    """
    gm = cv2.inRange(hsv, _GOLD_LO, _GOLD_HI)
    n, _, st, cen = _cc_with_stats(gm)
    a = PATCH_SIDE * PATCH_SIDE
    gold_anchor = 0.0
    gold_free = 0.0
    for i in range(1, n):
        # Куча золота у мешка компактная (≈0.2-0.33 x 0.13-0.25 окна).
        # Жёлтые части героя (плюмаж, оружие) длиннее/шире — не считаем.
        w_ = st[i, cv2.CC_STAT_WIDTH] / PATCH_W
        h_ = st[i, cv2.CC_STAT_HEIGHT] / PATCH_H
        if w_ > GOLD_MAX_W or h_ > GOLD_MAX_H or not (0.6 <= w_ / max(h_, 1e-3) <= 2.8):
            continue
        ar = float(st[i, cv2.CC_STAT_AREA]) / a
        if ar > gold_free:
            gold_free = ar
        if anchor is None:
            continue
        dx = cen[i][0] / PATCH_W - anchor[0]
        dy = cen[i][1] / PATCH_H - anchor[1]
        if abs(dx) > ANCHOR_TOL_X or dy < -ANCHOR_TOL_UP or dy > ANCHOR_TOL_DOWN:
            continue
        gold_anchor += ar
    return (gold_anchor if anchor is not None else gold_free), gold_free


def _patch_metrics_full(patch: np.ndarray, anchor: tuple[float, float] | None = None) -> tuple[float, float, float, float]:
    """(gold_anchor, gold_free, red, blue) одного окна за один проход."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    gold, gold_free = _gold_pair_hsv(hsv, anchor)
    a = PATCH_SIDE * PATCH_SIDE
    r1 = cv2.inRange(hsv, _RED_LO1, _RED_HI1)
    r2 = cv2.inRange(hsv, _RED_LO2, _RED_HI2)
    red = float(cv2.countNonZero(r1) + cv2.countNonZero(r2)) / a
    blue = float(cv2.countNonZero(cv2.inRange(hsv, _BLUE_LO, _BLUE_HI))) / a
    return gold, gold_free, red, blue


def patch_metrics(patch: np.ndarray, anchor: tuple[float, float] | None = None) -> tuple[float, float, float]:
    """(gold, red, blue) одного окна лута в долях side².

    anchor=(x, y) — ожидаемое место кучи золота: тогда считаем только кучу
    рядом с ним (жёлтые части героев в стороне не мешают)."""
    gold, _, red, blue = _patch_metrics_full(patch, anchor)
    return gold, red, blue


def _median_u8(stack: np.ndarray) -> np.ndarray:
    """Попиксельная медиана uint8-стека (n,H,W,C) == np.median(...).astype(uint8)."""
    n = stack.shape[0]
    if n % 2 == 1:
        return np.partition(stack, n // 2, axis=0)[n // 2].copy()
    part = np.partition(stack, (n // 2 - 1, n // 2), axis=0)
    out = part[n // 2 - 1].astype(np.uint16)
    out += part[n // 2]
    out >>= 1
    return out.astype(np.uint8)


def _median_batch_u8(arr: np.ndarray) -> np.ndarray:
    """Медиана по оси 1 стека (k,m,H,W,C) — пачкой для нескольких окон."""
    m = arr.shape[1]
    if m == 1:
        return arr[:, 0].copy()
    if m % 2 == 1:
        return np.partition(arr, m // 2, axis=1)[:, m // 2].copy()
    part = np.partition(arr, (m // 2 - 1, m // 2), axis=1)
    out = part[:, m // 2 - 1].astype(np.uint16)
    out += part[:, m // 2]
    out >>= 1
    return out.astype(np.uint8)


def _window_gold(stack: np.ndarray, anchor: tuple[float, float] | None = None) -> list[float]:
    """gold по 5 временным отрезкам показа: медиана отрезка -> patch_metrics."""
    n = stack.shape[0]
    q, r = divmod(n, 5)
    H, W, C = stack.shape[1:]
    wins = []
    if r:
        meds = _median_batch_u8(stack[:r * (q + 1)].reshape(r, q + 1, H, W, C))
        for j in range(r):
            hsv = cv2.cvtColor(np.ascontiguousarray(meds[j]), cv2.COLOR_BGR2HSV)
            wins.append(_gold_pair_hsv(hsv, anchor)[0])
    if 5 - r:
        meds = _median_batch_u8(stack[r * (q + 1):].reshape(5 - r, q, H, W, C))
        for j in range(5 - r):
            hsv = cv2.cvtColor(np.ascontiguousarray(meds[j]), cv2.COLOR_BGR2HSV)
            wins.append(_gold_pair_hsv(hsv, anchor)[0])
    return wins


def _clean_fraction(stack: np.ndarray, med: np.ndarray) -> float:
    """Доля кадров, где слот виден чисто (отличие от медианы ниже порога)."""
    # |a - b| == max(a,b) - min(a,b) в uint8: без приведения всего стека к int16.
    diff = (np.maximum(stack, med).sum(axis=(1, 2, 3), dtype=np.uint32)
            - np.minimum(stack, med).sum(axis=(1, 2, 3), dtype=np.uint32))
    d = diff.astype(np.float64) / stack[0].size
    return float((d < max(6.0, 1.5 * float(np.median(d)))).mean())


class LootAccumulator:
    """Копит окна лута за показ «ЗАПОМИНАЙТЕ» и классифицирует слоты.

    Герои ходят по полю и закрывают лут. Лут не двигается, поэтому для
    каждого слота берём попиксельную МЕДИАНУ окна по кадрам показа: герой,
    который стоит на слоте меньше половины времени, из медианы исчезает.
    Медиана пересчитывается по одному слоту за кадр (дёшево), при падении
    ящиков ответ уже готов.

    Большой мешок от малого отличаем по площади кучи золота на медиане
    (у большого в 2-5 раз больше). Число предметов в раздаче постоянное
    (обе записи: 12 больших мешков, 1 сердце) — это ограничение помогает
    при спорных слотах. Уверенность по слоту — запас до порога + доля
    кадров, где слот был виден чисто.
    """

    n_big: int
    n_heart: int
    samples: list[np.ndarray]
    median: np.ndarray
    metrics: np.ndarray
    full_gold: np.ndarray
    free_gold: np.ndarray
    clean: np.ndarray
    foreign: np.ndarray
    red_ok: np.ndarray

    BIG_MIN = 0.09        # абсолютный минимум для большого мешка (доля side²)
    BIG_PROMOTE_MIN = 0.045   # порог «пограничного» золота для добора по количеству
    HEART_MIN = HEART_MIN_AREA
    SAMPLE_EVERY_S = 1.0 / 6.0
    MAX_SAMPLES = 40
    MIN_SAMPLES = 3
    # На finalize слоты, посчитанные на текущем поколении выборки и отстающие
    # не больше чем на столько сэмплов, не пересчитываются: их метрики уже
    # практически финальны (разница ≤ пары сэмплов), а полный пересчёт всех 24
    # слотов на кадре падения ящиков — это сотни миллисекунд.
    FINALIZE_MAX_STALENESS = 3

    def __init__(self, n_big: int = 12, n_heart: int = 1) -> None:
        self.n_big = int(n_big) if n_big else 0
        self.n_heart = int(n_heart) if n_heart is not None else 1
        self.samples = []          # list of (24, PH, PW, 3) uint8
        self._last_t = -1e9
        self.median = np.zeros((N_SLOTS, PATCH_H, PATCH_W, 3), np.uint8)
        self.metrics = np.zeros((N_SLOTS, 3))
        self.full_gold = np.zeros(N_SLOTS)
        self.free_gold = np.zeros(N_SLOTS)    # без привязки к месту (проверка калибровки)
        self.clean = np.zeros(N_SLOTS)
        # постоянный (по медиане) инородный окклюдер закрывает слот
        self.foreign = np.zeros(N_SLOTS, bool)
        # красное пятно слота валидно как сердце (компактное, не гигантский блоб)
        self.red_ok = np.zeros(N_SLOTS, bool)
        self._fresh = np.zeros(N_SLOTS, bool)
        self._rr = 0
        # версия выборки слота: (поколение, число сэмплов) на момент расчёта
        self._gen = 0
        self._slot_gen = np.full(N_SLOTS, -1, dtype=np.int64)
        self._slot_n = np.zeros(N_SLOTS, dtype=np.int64)

    @property
    def frames(self) -> int:
        return len(self.samples)

    def sample_due(self, t: float) -> bool:
        """Пора ли брать новый сэмпл показа (6 Гц)."""
        return t - self._last_t >= self.SAMPLE_EVERY_S * 0.98

    def feed_frame(self, frame: np.ndarray, grid: Grid, t: float) -> None:
        """Добавить кадр (если пора) и обновить медиану одного слота."""
        if self.sample_due(t):
            self._last_t = t
            self.samples.append(loot_patches(frame, grid))
            if len(self.samples) > self.MAX_SAMPLES:
                del self.samples[0:len(self.samples):2]      # прореживаем равномерно
                self.SAMPLE_EVERY_S *= 2
                self._gen += 1
            self._fresh[:] = False
        if self.samples:
            k = self._rr % N_SLOTS
            self._rr += 1
            self._update_slot(k)

    def _update_slot(self, k: int) -> None:
        stack = np.stack([s[k] for s in self.samples])
        n = len(stack)
        anchor = bag_anchor(k)
        med = _median_u8(stack)
        self.median[k] = med
        full_g, free_g, red, blue = _patch_metrics_full(med, anchor)
        hsv_med = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
        self.foreign[k] = _foreign_occluded_hsv(hsv_med)
        self.red_ok[k] = _heart_blob_valid_hsv(hsv_med)
        self.full_gold[k] = full_g
        self.free_gold[k] = free_g
        gold = full_g
        if n >= 10:
            # Медианы по 5 отрезкам показа, берём ВТОРУЮ по величине кучу золота:
            # мешок лежит весь показ (виден минимум в двух отрезках, даже если
            # половину времени его закрывал баннер или герой), а герой, простоявший
            # на слоте один отрезок, второй раз не попадётся.
            wins = _window_gold(stack, anchor)
            gold = float(np.sort(wins)[-2])
        self.metrics[k] = (gold, red, blue)
        if n >= 3:
            self.clean[k] = _clean_fraction(stack, med)
        else:
            self.clean[k] = 0.5
        self._fresh[k] = True
        self._slot_gen[k] = self._gen
        self._slot_n[k] = n

    def finalize(self) -> None:
        if not self.samples:
            return
        n = len(self.samples)
        for k in range(N_SLOTS):
            if (self._slot_gen[k] != self._gen
                    or n - int(self._slot_n[k]) > self.FINALIZE_MAX_STALENESS):
                self._update_slot(k)

    def classify(self, full: bool = False) -> tuple[list[str], float, list[float]]:
        """(labels, доля известных, conf[24]).

        Классификация с глобальным ограничением по составу раздачи (n_big
        больших мешков, n_heart сердец). Для каждого слота считается combined-
        оценка «большой мешок»: золото с привязкой к месту, слегка штрафуемое
        за расхождение с полной медианой (full_gold) и за постоянный инородный
        окклюдер. Слоты с достаточным золотом (g >= BIG_MIN) выбираются в BIG
        по убыванию оценки, но не больше n_big; лишние сильные кандидаты
        получают низкую уверенность. Если сильных меньше n_big, дефицит
        сначала объясняется закрытыми окклюдером слотами: их нельзя уверенно
        назвать ни BIG, ни OTHER, поэтому они остаются OTHER с низкой
        уверенностью, а не выбираются наугад. Если окклюдеров не хватает для
        объяснения дефицита, добираются лучшие видимые пограничные слоты
        (тоже с низкой уверенностью); если улик нет вовсе — граница только
        флагуется. Сердце — только валидный компактный красный кандидат;
        несколько/отсутствие кандидатов трактуются консервативно.
        """
        labels = [UNKNOWN] * N_SLOTS
        conf = [0.0] * N_SLOTS
        if self.frames < self.MIN_SAMPLES:
            return labels, 0.0, conf
        if full:
            self.finalize()
        g, r, b = self.metrics[:, 0].copy(), self.metrics[:, 1], self.metrics[:, 2]
        occ = np.asarray(self.foreign, bool)
        # Сетка откалибрована иначе и места мешков «уехали»: золото без привязки
        # к месту есть, а с привязкой — почти нет. Тогда берём без привязки.
        if self.n_big and (g >= self.BIG_MIN).sum() < self.n_big / 2 <= (self.free_gold >= self.BIG_MIN).sum():
            g = self.free_gold.copy()
        # Кандидаты в сердце — только компактные красные пятна. Огромный красный
        # блоб-окклюдер (ref2 4.55/2.98, en_120445 2.32 vs настоящее сердце 0.5)
        # отбрасывается по площади/вытянутости и не крадёт метку HEART.
        red_ok = (np.asarray(self.red_ok, bool)
                  & (r >= self.HEART_MIN) & (r <= HEART_MAX_AREA))
        cands = [k for k in range(N_SLOTS) if red_ok[k]]
        heart = -1
        heart_amb = False
        heart_other = set()
        heart_missing = False
        if cands:
            if len(cands) > 1:
                # несколько валидных красных пятен: предпочитаем не закрытый
                # окклюдером и более крупный, но метку не делаем уверенной
                cands.sort(key=lambda k: (bool(occ[k]), -float(r[k])))
                heart = cands[0]
                heart_amb = True
                heart_other = set(cands[1:])
            else:
                heart = cands[0]
        elif self.n_heart > 0:
            # сердце не найдено (закрыто не красным блобом и т.п.): OTHER-слоты
            # не могут быть уверенно «не сердце» — помечаем их низкой уверенностью
            heart_missing = True
        others = [k for k in range(N_SLOTS) if k != heart]

        # Комбинированная оценка «большой мешок»: якорное золото — основной
        # сигнал, поддержка median/full_gold и видимость (не окклюдер) —
        # поправки для ранжирования при выборе top-n_big.
        support = np.clip(self.full_gold / np.maximum(g, 1e-6), 0.0, 1.0)
        score = g * (0.75 + 0.25 * support)
        score = np.where(occ, score * 0.85, score)

        def rank_key(k: int) -> tuple[float, float, float, int]:
            return (float(score[k]), float(g[k]), float(self.clean[k]), -k)

        if self.n_big > 0:
            strong = [k for k in others if g[k] >= self.BIG_MIN]
            strong.sort(key=rank_key, reverse=True)
            selected = set()
            excess = set()
            forced = set()
            boundary = set()
            if len(strong) >= self.n_big:
                # сильных кандидатов достаточно: ровно top-n_big по оценке
                selected = set(strong[:self.n_big])
                excess = set(strong[self.n_big:])
            else:
                # все сильные входят; дефицит объясняем окклюдерами, а если их
                # не хватает — добираем видимую пограничную границу с флагом
                selected = set(strong)
                deficit = self.n_big - len(strong)
                unknown_occ = [k for k in others if k not in selected and occ[k]]
                remain = deficit - len(unknown_occ)
                if remain > 0:
                    pool = [k for k in others if k not in selected
                            and not occ[k] and score[k] >= self.BIG_PROMOTE_MIN]
                    pool.sort(key=rank_key, reverse=True)
                    forced = set(pool[:min(remain, len(pool))])
                    selected |= forced
                    alt_pool = [k for k in others if k not in selected and not occ[k]]
                    alt_pool.sort(key=rank_key, reverse=True)
                    boundary = set(alt_pool[:min(remain, len(alt_pool))])
            # Остаточный дефицит, который не объяснить даже всеми закрытыми
            # слотами: флагуем ближайшую видимую границу (сильнейшие OTHER).
            shortfall = self.n_big - len(selected)
            if shortfall > 0:
                unknown_occ = [k for k in others if k not in selected and occ[k]]
                unexplained = shortfall - len(unknown_occ)
                if unexplained > 0:
                    pool = [k for k in others if k not in selected and not occ[k]]
                    pool.sort(key=rank_key, reverse=True)
                    boundary |= set(pool[:min(unexplained, len(pool))])
            # Порог уверенности — по фактическому разрыву в золоте (между
            # сильными BIG и остальными); спорная граница количества дополнительно
            # режется флагами excess/forced/boundary ниже.
            thr = self._big_threshold(g[others])
        else:
            # количество неизвестно — прежняя эвристика по разрыву в золоте
            thr = self._big_threshold(g[others])
            selected = {k for k in others if g[k] >= thr}
            excess = forced = boundary = set()

        nsamp = min(1.0, self.frames / 12.0)
        for k in range(N_SLOTS):
            vis = 0.5 + 0.5 * self.clean[k]
            if k == heart:
                labels[k] = HEART
                second = max((float(r[j]) for j in cands if j != heart), default=0.0)
                c = float(min(1.0, max(0.0, (r[k] - second) / 0.15))) * vis * nsamp
                if heart_amb:
                    c = min(c, 0.5)
                if occ[k]:
                    c = min(c, OCCLUDED_CONF)
                conf[k] = float(c)
                continue
            labels[k] = BIG if k in selected else OTHER
            ratio = abs(np.log(max(g[k], 1e-3) / thr)) / np.log(1.5)
            # медиана за весь показ говорит другое — слот долго был закрыт
            agree = 1.0 if (self.full_gold[k] >= thr) == (g[k] >= thr) else 0.55
            c = float(min(1.0, ratio)) * vis * nsamp * agree
            if occ[k]:
                # слот стабильно закрыт инородным блобом: «нет золота» здесь
                # не доказательство «не мешок» — уверенность режется
                c = min(c, OCCLUDED_CONF)
            if heart_amb and k in heart_other:
                c = min(c, 0.35)
            if heart_missing and labels[k] != BIG:
                c = min(c, 0.35)
            if k in excess or k in forced or k in boundary:
                # спорная граница количества: сильный кандидат не влез в top-n,
                # добор по дефициту или соседняя граница — не уверены
                c = min(c, 0.35)
            conf[k] = float(c)
        known = sum(1 for v in labels if v != UNKNOWN)
        return labels, known / N_SLOTS, conf

    def _big_threshold(self, g: np.ndarray) -> float:
        """Порог «большой мешок»: при известном числе мешков — между n-м и (n+1)-м
        по площади (если разрыв заметный), иначе самый большой разрыв (в разах)."""
        vals = np.sort(np.maximum(np.asarray(g, float), 0.0))[::-1]
        if len(vals) == 0 or vals[0] < self.BIG_MIN:
            return 1e9
        floor = 0.01                      # «нет золота» ≈ 0
        n = self.n_big
        if 0 < n < len(vals):
            hi, lo = vals[n - 1], max(vals[n], floor)
            if hi >= self.BIG_MIN and hi / lo >= 1.4:
                return max(self.BIG_MIN, float(np.sqrt(hi * lo)))
        gap_thr, best = None, 0.0
        for i in range(len(vals) - 1):
            hi, lo = vals[i], max(vals[i + 1], floor)
            if hi < self.BIG_MIN:
                break
            if hi / lo > best:
                best, gap_thr = hi / lo, float(np.sqrt(hi * lo))
        if gap_thr is None or best < 1.6:
            return max(self.BIG_MIN, float(vals[0]) * 0.6)
        return max(self.BIG_MIN, gap_thr)


# ---------------------------------------------------------------- калибровка

def lid_mask(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    return ((s < LID_S_MAX) & (v > LID_V_MIN) & (v < LID_V_MAX)).astype(np.uint8)


def snap_to_lid(frame: np.ndarray, x: float, y: float, expected_side: float) -> tuple[float, float, bool]:
    """Подтянуть клик к центру ближайшей крышки ящика (если она рядом и похожа по размеру)."""
    h, w = frame.shape[:2]
    r = int(max(8, 1.2 * expected_side))
    x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
    x1, y1 = min(w, int(x) + r + 1), min(h, int(y) + r + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return x, y, False
    m = lid_mask(frame[y0:y1, x0:x1])
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m, 8)
    best = None
    a_exp = expected_side * expected_side
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if not (0.3 * a_exp <= a <= 2.5 * a_exp):
            continue
        cx, cy = cen[i][0] + x0, cen[i][1] + y0
        d = (cx - x) ** 2 + (cy - y) ** 2
        if d <= (0.8 * expected_side) ** 2 and (best is None or d < best[0]):
            best = (d, cx, cy)
    if best is None:
        return x, y, False
    return float(best[1]), float(best[2]), True
