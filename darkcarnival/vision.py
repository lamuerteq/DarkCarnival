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

COLS, ROWS = 6, 4
N_SLOTS = COLS * ROWS

# Small binary glyph template of the game's Russian «НАЧАЛИ», not a screenshot.
# Match only the announcement area, after at least one decoded shuffle burst.
_START_GLYPHS = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(
    'eJyVkDFqAzEQRf9EkGkWbetCaK/gdDIx5Cp7BFVhDYGMceFrjUnhLmeYLl3YKpWxMpu4D5lCQmL+nz8P+LtoOe5ujx5bTEFmMgztoBHGwlIzMqjNE2mC0RxJWFFyRAmS8ES6xgUc9sqoQaKVezwKrBayiErvDOWCFBkv5KYPais6w/ttkOI/qxRQRowl8cwodDjIGCM6t/z0CKi1dHRSEqs7HZp1zEcpCesUcwntEsRe5+iTw/58XCLUyF+kbl03tkTIpNDKWEeekg90DVZ98030GpYIrUkI7eqaQbzPvSvG6noOtlBgMLqElGG/FMxBvEk4SvqhkAv8NmzsRuEM0j7B1562sIydItEH8Iyendm/6xsMEGxE'
)), dtype=np.uint8))[:28 * 131].reshape(28, 131).astype(np.float32)


def start_signal(frame):
    """Recognise «НАЧАЛИ» without OCR or extra dependencies (16:9 UI scale)."""
    h, w = frame.shape[:2]
    roi = frame[int(130 * h / 810):int(195 * h / 810),
                int(600 * w / 1440):int(845 * w / 1440)]
    if roi.size == 0:
        return False
    roi = cv2.resize(roi, (245, 65), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] < 85) & (hsv[:, :, 2] > 145)).astype(np.float32)
    score = cv2.matchTemplate(mask, _START_GLYPHS, cv2.TM_CCOEFF_NORMED)
    return bool(score.max() > 0.68)

# Эталон: запись 1440x810 (16:9), камера мини-игры. Центры крышек 4 угловых ящиков.
REF_W, REF_H = 1440, 810
REF_CORNERS = [(408.0, 101.0), (1035.0, 103.0), (271.0, 440.0), (1170.0, 438.0)]
# Размер крышки ящика по рядам (px на эталоне) и шаг между слотами в ряду.
REF_ROW_SIDE = np.array([24.9, 28.8, 35.9, 47.7])
REF_ROW_STEP = np.array([125.4, 139.4, 157.2, 179.8])

# Маска крышки ящика: серо-розовая, малонасыщенная, средней яркости.
LID_S_MAX = 100
LID_V_MIN, LID_V_MAX = 45, 170
# Целевой размер крышки верхнего ряда на уменьшенной карте (px).
EVIDENCE_SIDE = 12.5


def grid_homography(corners) -> np.ndarray:
    src = np.float32([[0, 0], [1, 0], [0, 1], [1, 1]])
    return cv2.getPerspectiveTransform(src, np.float32(corners))


def _apply(H, u, v):
    q = H @ np.array([u, v, 1.0])
    return float(q[0] / q[2]), float(q[1] / q[2])


class Grid:
    """24 слота поля для конкретного размера кадра."""

    def __init__(self, corners, frame_w: int, frame_h: int):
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
    def to_small(self, pts):
        pts = np.asarray(pts, dtype=np.float64)
        return (pts - [self.roi[0], self.roi[1]]) * self.k

    def side_at_y(self, y):
        """Размер крышки на высоте y (интерполяция по рядам)."""
        ys = self.slots[::COLS, 1]
        return np.interp(y, ys, self.row_side)

    @staticmethod
    def from_config(cfg, frame_w, frame_h):
        cw = float(cfg.get('client_w') or REF_W)
        ch = float(cfg.get('client_h') or REF_H)
        sx, sy = frame_w / cw, frame_h / ch
        corners = [(float(x) * sx, float(y) * sy) for x, y in cfg.get('corners') or REF_CORNERS]
        return Grid(corners, frame_w, frame_h)


# ---------------------------------------------------------------- улики крышек

class Evidence:
    """Карта «здесь крышка ящика» одного кадра + быстрые средние по окнам."""

    def __init__(self, frame: np.ndarray, grid: Grid):
        x0, y0, x1, y1 = grid.roi
        roi = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        m = ((s < LID_S_MAX) & (v > LID_V_MIN) & (v < LID_V_MAX)).astype(np.float32)
        if grid.k < 1.0:
            m = cv2.resize(m, (grid.small_w, grid.small_h), interpolation=cv2.INTER_AREA)
        self.map = m
        self.ii = cv2.integral(m, sdepth=cv2.CV_64F)
        self.hsv = hsv
        self.grid = grid

    def box_mean(self, pts_small: np.ndarray, half: np.ndarray) -> np.ndarray:
        """Средняя доля «крышки» в квадратах с центрами pts_small и полуразмером half."""
        h, w = self.map.shape
        p = np.asarray(pts_small, dtype=np.float64).reshape(-1, 2)
        hh = np.maximum(1.0, np.asarray(half, dtype=np.float64).reshape(-1))
        x0 = np.clip(np.round(p[:, 0] - hh), 0, w).astype(np.intp)
        x1 = np.clip(np.round(p[:, 0] + hh) + 1, 0, w).astype(np.intp)
        y0 = np.clip(np.round(p[:, 1] - hh), 0, h).astype(np.intp)
        y1 = np.clip(np.round(p[:, 1] + hh) + 1, 0, h).astype(np.intp)
        ii = self.ii
        area = np.maximum(1, (x1 - x0) * (y1 - y0))
        s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
        return np.where((x1 > x0) & (y1 > y0), s / area, 0.0)

    def occupancy(self) -> np.ndarray:
        """Доля крышки в центре каждого слота (ящик стоит ≈ 0.6-1, пусто ≈ 0-0.2)."""
        g = self.grid
        return self.box_mean(g.to_small(g.slots), 0.34 * g.side * g.k)


# ---------------------------------------------------------------- лут

def loot_metrics(evid: Evidence):
    """Площади пятен лута у каждого пьедестала (в долях side²).

    gold — самое большое жёлтое пятно (куча золота),
    red  — красное (сердце), blue — синее (книга).
    """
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


def loot_visible(gold, red, blue) -> np.ndarray:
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
ANCHOR_TOL = 0.11       # куча золота не дальше этого от места мешка (доли окна)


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


def bag_anchor(k):
    """Где в окне лута лежит куча золота большого мешка у слота k (доли окна).
    Подогнано по обеим записям (ошибка < 0.025): камера мини-игры фиксирована."""
    r, c = divmod(k, COLS)
    return 0.6685 - 0.0807 * c, 0.7067 - 0.1039 * r


def patch_metrics(patch: np.ndarray, anchor=None):
    """(gold, red, blue) одного окна лута в долях side².

    anchor=(x, y) — ожидаемое место кучи золота: тогда считаем только кучу
    рядом с ним (жёлтые части героев в стороне не мешают)."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    a = PATCH_SIDE * PATCH_SIDE
    gm = ((h >= 10) & (h <= 34) & (s >= 90) & (v >= 105)).astype(np.uint8)
    n, _, st, cen = cv2.connectedComponentsWithStats(gm, 8)
    gold = 0.0
    for i in range(1, n):
        # Куча золота у мешка компактная (≈0.2-0.33 x 0.13-0.25 окна).
        # Жёлтые части героя (плюмаж, оружие) длиннее/шире — не считаем.
        w_, h_ = st[i, cv2.CC_STAT_WIDTH] / PATCH_W, st[i, cv2.CC_STAT_HEIGHT] / PATCH_H
        if w_ > GOLD_MAX_W or h_ > GOLD_MAX_H or not (0.6 <= w_ / max(h_, 1e-3) <= 2.8):
            continue
        if anchor is not None and (abs(cen[i][0] / PATCH_W - anchor[0]) > ANCHOR_TOL
                                   or abs(cen[i][1] / PATCH_H - anchor[1]) > ANCHOR_TOL):
            continue
        gold = max(gold, float(st[i, cv2.CC_STAT_AREA]) / a)
    red = float((((h <= 7) | (h >= 172)) & (s >= 140) & (v >= 110)).sum()) / a
    blue = float(((h >= 90) & (h <= 130) & (s >= 90) & (v >= 80)).sum()) / a
    return gold, red, blue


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

    BIG_MIN = 0.09        # абсолютный минимум для большого мешка (доля side²)
    HEART_MIN = 0.15
    SAMPLE_EVERY_S = 1.0 / 6.0
    MAX_SAMPLES = 40
    MIN_SAMPLES = 3

    def __init__(self, n_big=12, n_heart=1):
        self.n_big = int(n_big) if n_big else 0
        self.n_heart = int(n_heart) if n_heart is not None else 1
        self.samples = []          # list of (24, PH, PW, 3) uint8
        self._last_t = -1e9
        self.median = np.zeros((N_SLOTS, PATCH_H, PATCH_W, 3), np.uint8)
        self.metrics = np.zeros((N_SLOTS, 3))
        self.full_gold = np.zeros(N_SLOTS)
        self.free_gold = np.zeros(N_SLOTS)    # без привязки к месту (проверка калибровки)
        self.clean = np.zeros(N_SLOTS)
        self._fresh = np.zeros(N_SLOTS, bool)
        self._rr = 0

    @property
    def frames(self):
        return len(self.samples)

    def feed_frame(self, frame, grid, t):
        """Добавить кадр (если пора) и обновить медиану одного слота."""
        if t - self._last_t >= self.SAMPLE_EVERY_S * 0.98:
            self._last_t = t
            self.samples.append(loot_patches(frame, grid))
            if len(self.samples) > self.MAX_SAMPLES:
                del self.samples[0:len(self.samples):2]      # прореживаем равномерно
                self.SAMPLE_EVERY_S *= 2
            self._fresh[:] = False
        if self.samples:
            k = self._rr % N_SLOTS
            self._rr += 1
            self._update_slot(k)

    def _update_slot(self, k):
        stack = np.stack([s[k] for s in self.samples])
        n = len(stack)
        anchor = bag_anchor(k)
        med = np.median(stack, axis=0).astype(np.uint8)
        self.median[k] = med
        full = patch_metrics(med, anchor)
        self.full_gold[k] = full[0]
        self.free_gold[k] = patch_metrics(med)[0]
        gold = full[0]
        if n >= 10:
            # Медианы по 5 отрезкам показа, берём ВТОРУЮ по величине кучу золота:
            # мешок лежит весь показ (виден минимум в двух отрезках, даже если
            # половину времени его закрывал баннер или герой), а герой, простоявший
            # на слоте один отрезок, второй раз не попадётся.
            wins = [patch_metrics(np.median(stack[ix], axis=0).astype(np.uint8), anchor)[0]
                    for ix in np.array_split(np.arange(n), 5)]
            gold = float(np.sort(wins)[-2])
        self.metrics[k] = (gold, full[1], full[2])
        if n >= 3:
            d = np.abs(stack.astype(np.int16) - med.astype(np.int16)).mean(axis=(1, 2, 3))
            self.clean[k] = float((d < max(6.0, 1.5 * float(np.median(d)))).mean())
        else:
            self.clean[k] = 0.5
        self._fresh[k] = True

    def finalize(self):
        for k in range(N_SLOTS):
            if not self._fresh[k] and self.samples:
                self._update_slot(k)

    def classify(self, full=False):
        """(labels, доля известных, conf[24])."""
        labels = [UNKNOWN] * N_SLOTS
        conf = [0.0] * N_SLOTS
        if self.frames < self.MIN_SAMPLES:
            return labels, 0.0, conf
        if full:
            self.finalize()
        g, r, b = self.metrics[:, 0].copy(), self.metrics[:, 1], self.metrics[:, 2]
        # Сетка откалибрована иначе и места мешков «уехали»: золото без привязки
        # к месту есть, а с привязкой — почти нет. Тогда берём без привязки.
        if self.n_big and (g >= self.BIG_MIN).sum() < self.n_big / 2 <= (self.free_gold >= self.BIG_MIN).sum():
            g = self.free_gold.copy()
        heart = int(np.argmax(r)) if r.max() >= self.HEART_MIN else -1
        others = [k for k in range(N_SLOTS) if k != heart]
        thr = self._big_threshold(g[others])
        nsamp = min(1.0, self.frames / 12.0)
        for k in range(N_SLOTS):
            vis = 0.5 + 0.5 * self.clean[k]
            if k == heart:
                labels[k] = HEART
                second = np.sort(r)[-2] if N_SLOTS > 1 else 0.0
                conf[k] = float(min(1.0, (r[k] - second) / 0.15)) * vis * nsamp
                continue
            labels[k] = BIG if g[k] >= thr else OTHER
            ratio = abs(np.log(max(g[k], 1e-3) / thr)) / np.log(1.5)
            # медиана за весь показ говорит другое — слот долго был закрыт
            agree = 1.0 if (self.full_gold[k] >= thr) == (g[k] >= thr) else 0.55
            conf[k] = float(min(1.0, ratio)) * vis * nsamp * agree
        known = sum(1 for v in labels if v != UNKNOWN)
        return labels, known / N_SLOTS, conf

    def _big_threshold(self, g):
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


def snap_to_lid(frame: np.ndarray, x: float, y: float, expected_side: float):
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
