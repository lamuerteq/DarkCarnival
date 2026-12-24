"""Разбор перемешивания: волны попарных обменов.

Как устроено перемешивание (проверено по эталонной записи вручную):
  * ящики меняются местами «волнами» (в записи их 7), между волнами пауза;
  * каждая волна — набор непересекающихся пар соседних слотов (10 пар,
    4 ящика стоят); два ящика пары едут по прямой навстречу друг другу,
    проходят сквозь середину не останавливаясь и встают на места друг друга.

Ящики одинаковые, поэтому покадровый трекинг ненадёжен. Вместо этого для
каждой возможной пары (i, j) копим «симметричное покрытие»: для уровней
s = 0.10 … 0.42 смотрим, был ли за волну кадр, в котором крышки стоят
одновременно в точках  p_i + s·(p_j − p_i)  и  p_j − s·(p_j − p_i).
Настоящая пара проходит все уровни (покрытие ≈ 0.7-0.85), чужие ящики —
почти никогда (≤ 0.3). В конце волны выбираем паросочетание максимального
веса среди слотов, которые на время волны опустели, и меняем содержимое.
"""
from __future__ import annotations

import itertools

import numpy as np

from .vision import N_SLOTS, COLS, HEART, Grid, Evidence

S_LEVELS = np.linspace(0.10, 0.42, 8)       # уровни, которые пара обязана пройти
S_FINE = np.linspace(0.02, 0.50, 25)        # где реально ищем крышки (шаг 0.02)
SPEED_60 = 0.06                              # быстрая волна: ~0.06 длины пары за кадр при 60 FPS
EMPTY_OCC = 0.35          # occupancy ниже — слот пуст
START_EMPTY = 4           # столько пустых слотов (кроме открытых) — волна началась
END_EMPTY = 2             # не больше стольких пустых — волна закончилась
END_HOLD_S = 0.10         # ...и держится столько секунд
MIN_BURST_S = 0.12
MAX_BURST_S = 3.0         # дольше — это не перемешивание (ящики открывают)
W_ACCEPT = 0.36           # минимальный вес пары
MIN_PAIRS = 2             # волна без обменов не считается
W_STRONG = 0.55           # пара принимается, даже если слот «не пустел» (закрыл герой)
W_LONELY = 0.28           # добивание пары из двух одиноких соседей (ниже W_ACCEPT)
# Волна с неположительным запасом или почти нулевым качеством — обычно
# артефакт окклюдеров/обрывков (negative margin, q=0): не применяем обмены и
# режем уверенность затронутых слотов. Валидные слабые волны (margin 0.118,
# q 0.471 на 30 fps) остаются принятыми.
WAVE_MIN_MARGIN = 0.0
WAVE_MIN_QUALITY = 0.10
TAINT_CONF = 0.35


def _neighbours(i, j):
    ri, ci = divmod(i, COLS)
    rj, cj = divmod(j, COLS)
    return max(abs(ri - rj), abs(ci - cj)) == 1


def best_matching(W: np.ndarray, allowed: np.ndarray):
    """Точное паросочетание максимального веса по разрешённым рёбрам (граф маленький)."""
    edges = [(i, j) for i in range(N_SLOTS) for j in range(i + 1, N_SLOTS) if allowed[i, j]]
    adj = {k: [] for k in range(N_SLOTS)}
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    nodes = sorted({k for e in edges for k in e})
    memo = {}

    def solve(rem):
        if not rem:
            return 0.0, ()
        key = rem
        if key in memo:
            return memo[key]
        u = min(rem)
        rest = rem - {u}
        best = solve(rest)                          # u без пары
        for v in adj[u]:
            if v in rest:
                sc, pr = solve(rest - {v})
                sc += W[u, v]
                if sc > best[0] + 1e-12:
                    best = (sc, pr + ((u, v),))
        memo[key] = best
        return best

    return sorted(solve(frozenset(nodes))[1])


class BurstDecoder:
    """Потоковый разбор волн. Кормить каждым кадром (Evidence) с отметкой времени."""

    def __init__(self, grid: Grid):
        self.grid = grid
        self._set_geometry(grid)
        self.reset()

    def _set_geometry(self, grid: Grid):
        """Предвычислить геометрию пар/окон под сетку (без сброса состояния волн)."""
        n = N_SLOTS
        # в записи все 70 обменов — между соседями (по стороне или диагонали);
        # дальние пары не рассматриваем: через них проходят крышки стоящих ящиков
        self.pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if _neighbours(i, j)]
        P = np.array(self.pairs)
        a = grid.slots[P[:, 0]]
        b = grid.slots[P[:, 1]]
        d = b - a
        q1 = a[:, None, :] + S_FINE[None, :, None] * d[:, None, :]
        q2 = b[:, None, :] - S_FINE[None, :, None] * d[:, None, :]
        self._q1 = grid.to_small(q1.reshape(-1, 2))
        self._q2 = grid.to_small(q2.reshape(-1, 2))
        self._h1 = 0.30 * grid.side_at_y(q1.reshape(-1, 2)[:, 1]) * grid.k
        self._h2 = 0.30 * grid.side_at_y(q2.reshape(-1, 2)[:, 1]) * grid.k
        # Индексы интегральной карты крышек не зависят от кадра — считаем один
        # раз; _accumulate берёт box_mean_at вместо повторных round/clip на кадре.
        self._map_shape = (grid.small_h, grid.small_w)
        self._idx1 = Evidence._box_indices(self._q1, self._h1, grid.small_w, grid.small_h)
        self._idx2 = Evidence._box_indices(self._q2, self._h2, grid.small_w, grid.small_h)

    def set_grid(self, grid: Grid):
        """Сменить сетку поля без потери состояния: индексы слотов те же.

        Используется после фазовой авто-калибровки (Grid_reveal -> Grid_field):
        content/classes/slot_conf/bursts/excluded и прочее сохраняются.
        """
        self.grid = grid
        self._set_geometry(grid)
        return self

    def reset(self, classes=None):
        self.content = list(range(N_SLOTS))   # content[slot] = исходный слот, чей лут сейчас тут
        # классы лута исходных слотов (reveal); None — неизвестны, тогда любой
        # возможный пропущенный обмен считается способным изменить метку
        self.classes = list(classes) if classes is not None else None
        self.slot_conf = np.ones(N_SLOTS)      # уверенность, что метка слота верна
        self.bursts = []                       # разобранные волны
        self.in_burst = False
        self.last_burst_end = None
        self.excluded = np.zeros(N_SLOTS, bool)   # открытые ящики
        self._cov = None
        self._t0 = None
        self._end_since = None
        self._vacated = None
        self._minocc = None
        self.empty_now = np.zeros(N_SLOTS, bool)
        self.aborted = 0
        self._t_prev = None
        self._dt = None

    # ------------------------------------------------------------------
    def update(self, evid: Evidence, t: float, occ=None):
        """Обработать кадр. Возвращает 'start' | 'end' | 'void' | 'abort' | None."""
        if occ is None:
            occ = evid.occupancy()
        if self._t_prev is not None and t > self._t_prev:
            dt = t - self._t_prev
            self._dt = dt if self._dt is None else 0.9 * self._dt + 0.1 * min(dt, 0.2)
        self._t_prev = t
        empty = (occ < EMPTY_OCC) & ~self.excluded
        self.empty_now = empty
        ne = int(empty.sum())
        if not self.in_burst:
            if ne >= START_EMPTY:
                self.in_burst = True
                self._t0 = t
                self._end_since = None
                self._cov = np.zeros(len(self.pairs) * len(S_FINE))
                self._vacated = empty.copy()
                self._minocc = np.asarray(occ, float).copy()
                self._accumulate(evid)
                return 'start'
            return None

        self._vacated |= empty
        np.minimum(self._minocc, occ, out=self._minocc)
        self._accumulate(evid)
        if ne <= END_EMPTY:
            if self._end_since is None:
                self._end_since = t
            if t - self._end_since >= END_HOLD_S:
                return self._finish(t)
        else:
            self._end_since = None
        if t - self._t0 > MAX_BURST_S:
            self.in_burst = False
            self.aborted += 1
            return 'abort'
        return None

    def _accumulate(self, evid):
        if (isinstance(evid, Evidence)
                and evid.map.shape == self._map_shape
                and evid.ii.shape == (self._map_shape[0] + 1, self._map_shape[1] + 1)):
            m1 = evid.box_mean_at(self._idx1)
            m2 = evid.box_mean_at(self._idx2)
        else:
            m1 = evid.box_mean(self._q1, self._h1)
            m2 = evid.box_mean(self._q2, self._h2)
        np.maximum(self._cov, np.minimum(m1, m2), out=self._cov)

    def _finish(self, t):
        self.in_burst = False
        dur = t - self._t0
        self.last_burst_end = t
        if dur < MIN_BURST_S:
            return None
        covf = self._cov.reshape(len(self.pairs), len(S_FINE))
        # между двумя кадрами ящик проезжает до SPEED_60·(60/FPS) длины пары —
        # уровень считается пройденным, если крышки видели в пределах половины шага
        fps = 1.0 / self._dt if self._dt else 60.0
        delta = min(0.12, 0.5 * SPEED_60 * 60.0 / max(5.0, fps))
        cov = np.stack([covf[:, np.abs(S_FINE - s) <= delta + 0.011].max(axis=1) for s in S_LEVELS], axis=1)
        low2 = np.sort(cov, axis=1)[:, :2].mean(axis=1)
        W = np.zeros((N_SLOTS, N_SLOTS))
        for (i, j), w in zip(self.pairs, low2):
            W[i, j] = W[j, i] = w
        vac = self._vacated
        ok = (W >= W_ACCEPT) & ~self.excluded[:, None] & ~self.excluded[None, :]
        moved_both = vac[:, None] & vac[None, :]
        allowed = ok & (moved_both | (W >= W_STRONG))
        pairs = best_matching(W, allowed)
        if len(pairs) < MIN_PAIRS:
            return 'void'          # ящики пропадали, но обменов нет (герои, открытие)
        matched = {k for p in pairs for k in p}
        lonely = [k for k in range(N_SLOTS) if vac[k] and k not in matched]
        # классы лута по слотам до обменов: по ним видно, может ли пропущенный
        # обмен вообще изменить метку (обмен однотипных ящиков метки не меняет)
        cls = [self.classes[c] for c in self.content] if self.classes is not None else None
        # Два одиноких соседа — почти наверняка недосмотренная пара (герой закрыл
        # середину, кадры 30 FPS): добиваем её, если вес не совсем нулевой.
        completed_pair = None
        if (len(pairs) < 10 and len(lonely) == 2
                and _neighbours(lonely[0], lonely[1])
                and not self.excluded[lonely[0]] and not self.excluded[lonely[1]]
                and W[lonely[0], lonely[1]] >= W_LONELY):
            completed_pair = (lonely[0], lonely[1])
            pairs = sorted(pairs + [completed_pair])
            matched.update(completed_pair)
            lonely = []
        pair_conf = self._pair_conf(W, pairs)
        margin = self._margin(W, pairs)
        q = (1.0 - min(1.0, len(lonely) / 4.0)) * min(1.0, margin / 0.25)
        if margin <= WAVE_MIN_MARGIN or q < WAVE_MIN_QUALITY:
            # Недостоверная волна: обмены не применяем, а уверенность всех
            # слотов режем — карта перемешивания больше не заслуживает доверия.
            self.slot_conf[:] = np.minimum(self.slot_conf, TAINT_CONF)
            return 'void'
        for (i, j), c in zip(pairs, pair_conf):
            if (i, j) == completed_pair and cls is not None and cls[i] == cls[j]:
                # у добранной пары обмен однотипного лута не меняет метки —
                # не занижаем уверенность меток из-за сомнительной идентичности
                c = 1.0
            self.content[i], self.content[j] = self.content[j], self.content[i]
            ci, cj = self.slot_conf[i], self.slot_conf[j]
            self.slot_conf[i], self.slot_conf[j] = min(cj, c), min(ci, c)
        # Одинокий ящик уезжал, а пару ему не нашли. Метка под вопросом только
        # тогда, когда пропущенный обмен мог поменять класс лута.
        def nb_slots(k):
            return [j for j in range(N_SLOTS) if _neighbours(k, j) and not self.excluded[j]]

        def label_safe(k):
            if cls is None:
                return False
            nbs = nb_slots(k)
            return bool(nbs) and all(cls[j] == cls[k] for j in nbs)

        # Два одиноких соседа — это недобранная пара: либо обмен между ними
        # однотипен (метки не меняются), либо обе метки под вопросом. Если же
        # одинокий слот один (партнёр не «просел» — закрыт героем или выпал
        # из кадров), под вопросом и его разнотипные соседи, но не вся статика.
        lonely_pair = (len(lonely) == 2 and _neighbours(lonely[0], lonely[1])
                       and not self.excluded[lonely[0]] and not self.excluded[lonely[1]])
        safe_lonely = set()
        partner_taint = set()
        if lonely_pair:
            li, lj = lonely
            if cls is not None and cls[li] == cls[lj]:
                safe_lonely.update(lonely)
            else:
                for k in lonely:
                    self.slot_conf[k] = min(self.slot_conf[k], 0.3)
        else:
            for k in lonely:
                if label_safe(k):
                    safe_lonely.add(k)
                    continue
                self.slot_conf[k] = min(self.slot_conf[k], 0.3)
                if cls is not None:
                    for j in nb_slots(k):
                        if j in matched or j in lonely:
                            continue
                        if cls[j] != cls[k]:
                            partner_taint.add(j)
        # Каждая волна — одинаковое число пар (в записях 10 пар + 4 стоят).
        # Нашли меньше — часть обменов не увидели (герой закрыл, пропали кадры):
        # под вопросом неразобранные ящики, которые за волну «проседали», и
        # разнотипные соседи одиноких. Однотипные соседи метку не меняют.
        expected = int(np.median([len(b['pairs']) for b in self.bursts])) if len(self.bursts) >= 2 else 10
        uncertain = []
        if len(pairs) < expected:
            for k in range(N_SLOTS):
                if k in matched or self.excluded[k]:
                    continue
                if k in safe_lonely:
                    continue
                if not (k in lonely or k in partner_taint or self._minocc[k] < 0.6):
                    continue
                if k not in lonely and k not in partner_taint and label_safe(k):
                    safe_lonely.add(k)
                    continue
                self.slot_conf[k] = min(self.slot_conf[k], 0.35)
                uncertain.append(k)
        # Сердце осталось без пары/слота в этой волне: его реальный путь мог
        # пройти через любой пустовавший слот (и через следующие волны), поэтому
        # все участники волны получают низкую уверенность.
        if cls is not None and any(cls[k] == HEART for k in lonely):
            for k in set(matched) | set(lonely) | {int(x) for x in np.flatnonzero(vac)}:
                self.slot_conf[k] = min(self.slot_conf[k], TAINT_CONF)
        weights = [float(W[i, j]) for i, j in pairs]
        self.bursts.append({
            't0': self._t0, 't1': t,
            'pairs': [(int(i), int(j)) for i, j in pairs],
            'weights': weights,
            'vacated': [int(k) for k in np.flatnonzero(vac)],
            'lonely': lonely,
            'uncertain': uncertain,
            'margin': margin,
            'quality': float(max(0.0, q)),
        })
        return 'end'

    @staticmethod
    def _pair_conf(W, pairs):
        """Уверенность каждой пары: насколько она сильнее альтернатив своих слотов."""
        out = []
        for i, j in pairs:
            alt = 0.0
            for k in (i, j):
                row = W[k].copy()
                row[[i, j]] = 0
                alt = max(alt, float(row.max()))
            out.append(0.3 + 0.7 * float(np.clip((W[i, j] - alt) / 0.2, 0.0, 1.0)))
        return out

    @staticmethod
    def _margin(W, pairs):
        """Насколько выбранные пары сильнее лучшей альтернативы для их слотов."""
        if not pairs:
            return 0.0
        worst = 1.0
        for i, j in pairs:
            alt = 0.0
            for k in (i, j):
                row = W[k].copy()
                row[[i, j]] = 0
                alt = max(alt, float(row.max()))
            worst = min(worst, float(W[i, j]) - alt)
        return worst

    # ------------------------------------------------------------------
    def quality(self) -> float:
        if not self.bursts:
            return 0.0
        return float(min(b['quality'] for b in self.bursts))
