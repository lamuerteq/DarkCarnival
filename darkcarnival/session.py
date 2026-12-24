"""Машина фаз мини-игры «Игра в ящики». Один и тот же код для игры и для записи.

Фазы (только по картинке):
  idle     — ждём. Прошлый ответ (если был) остаётся на экране.
  reveal   — «ЗАПОМИНАЙТЕ»: лут лежит на пьедесталах, ящиков нет; копим замеры.
             Новая игра «фиксируется» только когда упали ящики, поэтому
             ложный reveal (например, показ лута в конце игры) ничего не стирает.
  drop     — ящики падают на пьедесталы.
  shuffle  — идут волны обменов (BurstDecoder). Карта обновляется после каждой.
  settled  — подтверждён конец заданного числа волн: ГОТОВО, авто-пауза.
             Если вдруг начнётся ещё волна — вернёмся в shuffle без потери данных.
  opening  — игроки открывают ящики: открытые слоты отмечаются и выпадают из
             подсказки, ответ остаётся до следующей игры.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque

import numpy as np

from . import vision
from .vision import N_SLOTS, BIG, HEART, UNKNOWN, Grid, Evidence, LootAccumulator
from .shuffle import BurstDecoder, EMPTY_OCC, START_EMPTY
from .trigger import DIGITS, TITLE

import cv2

IDLE, REVEAL, DROP, SHUFFLE, SETTLED, OPENING = 'idle', 'reveal', 'drop', 'shuffle', 'settled', 'opening'

PHASE_RU = {
    IDLE: 'ожидание мини-игры',
    REVEAL: 'запоминаю лут',
    DROP: 'ящики падают',
    SHUFFLE: 'перемешивают',
    SETTLED: 'ГОТОВО — выбирай',
    OPENING: 'открывают ящики',
}

REVEAL_LOOT_MIN = 14      # слотов с видимым лутом, чтобы начать reveal
REVEAL_KEEP_MIN = 8       # кадр годится для замера, если лут виден хотя бы на стольких
REVEAL_ENTER_S = 0.15
REVEAL_LOST_S = 1.5       # столько без лута — reveal отменяется
REVEAL_MIN_FRAMES = 8
CRATES_FEW = 4            # «ящиков нет»
CRATES_DROP = 12          # столько ящиков — значит упали
DROP_SETTLE_S = 0.30      # все стоят столько — начинаем следить за волнами
DROP_ABORT_S = 1.0        # ящики пропали во время падения — отмена
OPEN_TAU_S = 0.35         # сглаживание «слот пуст»
OPEN_ON = 0.85            # сглаженная пустота выше — ящик открыт (≈0.7 с пустоты)
OPEN_OFF = 0.10           # ниже — «открытый» снова стоит (его закрывал герой)
GAME_OVER_S = 1.5         # ящиков ≤ 2 столько — игра закончилась
NO_REVEAL_S = 15.0        # старт по таймеру, но лута нет столько — ложный старт
CAMERA_STILL_PX = 1.2     # сдвиг камеры между кадрами меньше — камера стоит
CAMERA_STILL_S = 0.2
LOOT_EVERY_S = 0.05       # как часто пересчитывать loot_metrics в IDLE/REVEAL (≈20 Гц)
LOW_CONF = 0.6            # ниже — слот в схеме помечается «?»


@dataclass
class Result:
    t: float = 0.0
    phase: str = IDLE
    labels: list = field(default_factory=lambda: [UNKNOWN] * N_SLOTS)   # что лежит в слоте сейчас
    reveal: list = field(default_factory=lambda: [UNKNOWN] * N_SLOTS)   # что показали на reveal
    preview: list = field(default_factory=lambda: [UNKNOWN] * N_SLOTS)  # разметка во время показа
    opened: list = field(default_factory=list)
    picks: list = field(default_factory=list)
    bursts: int = 0
    in_burst: bool = False
    quality: float = 0.0
    reveal_conf: float = 0.0
    crates: int = 0
    loot_seen: int = 0
    has_answer: bool = False
    note: str = ''
    paused: bool = False
    mouse_locked: bool = False
    finished: bool = False
    stage: str = 'game'                                                  # idle | armed | game
    conf: list = field(default_factory=lambda: [0.0] * N_SLOTS)          # уверенность labels[k]
    bursts_expected: int = 7


def make_picks(labels, opened=(), n=3, conf=None):
    """Лучшие ящики: сердце, затем мешки 500; уверенные раньше сомнительных."""
    def ok(k):
        return conf is None or conf[k] >= LOW_CONF
    free = [k for k in range(N_SLOTS) if k not in opened]
    order = [k for k in free if labels[k] == HEART and ok(k)]
    order += [k for k in free if labels[k] == BIG and ok(k)]
    order += [k for k in free if labels[k] == HEART and not ok(k)]
    order += [k for k in free if labels[k] == BIG and not ok(k)]
    return order[:n]


class Session:
    def __init__(self, grid: Grid, cfg=None, simulate=True, log=None):
        self.cfg = cfg or {}
        self.simulate = simulate
        self.grid = grid
        self.decoder = BurstDecoder(grid)
        self.phase = IDLE
        self.t = 0.0
        self.labels = [UNKNOWN] * N_SLOTS
        self.reveal = [UNKNOWN] * N_SLOTS
        self.reveal_conf = 0.0
        self.has_answer = False
        self.opened = set()
        self.log = log if log is not None else []     # (t, текст) — для отчёта/консоли
        self._acc = None
        self._since = {}
        self._empty_ema = np.zeros(N_SLOTS)
        self._last_t = None
        self.crates = 0
        self.loot_seen = 0
        self.preview = [UNKNOWN] * N_SLOTS   # разметка лута по ходу показа
        self.paused = False
        self._paused_at = None
        self.mouse_locked = False
        self.finished = False
        self._lock_started = None
        self._unlocked_at = None
        self.triggered_at = None      # старт по табличке таймера (фоновый режим)
        self.aborted = False          # ложный старт: лута так и не было
        self.reveal_slot_conf = [0.0] * N_SLOTS
        self._prev_gray = None
        self._hann = None
        self._still = False
        self._still_since = None
        self._settled = False
        self._timer_title = False
        self._timer_digits = 0
        self._watch_at = -1e9
        self._signal_at = -1e9
        self._loot_at = -1e9
        self._selection_started = False
        self._history = deque()
        self._recover_after_pause = False

    def _lock(self):
        if self._lock_started is not None:
            return                      # блокировка уже была в этой игре — не переблокируем
        self._lock_started = self.t
        self._unlocked_at = None
        self._selection_started = False
        if self.cfg.get('lock_mouse', True):
            self.mouse_locked = True
            suffix = ' (симуляция)' if self.simulate else ''
            self._say(f'мышь заблокирована{suffix}; F8 — разблокировать и поставить на паузу')

    def _unlock(self, reason):
        if self.mouse_locked:
            self.mouse_locked = False
            suffix = ' (симуляция)' if self.simulate else ''
            self._say(f'мышь разблокирована{suffix}: {reason}')
        if self._lock_started is not None and self._unlocked_at is None:
            self._unlocked_at = self.t

    def _cancel_lock(self, reason):
        """Показ лута отменён. После старта по таймеру блокировку держим
        (лут вот-вот покажут), иначе освобождаем мышь."""
        if self.triggered_at is not None:
            return
        self._unlock(reason)
        self._lock_started = self._unlocked_at = None

    def start_game(self, why):
        """Старт по табличке таймера: блокируем мышь сразу, до показа лута."""
        if self.triggered_at is None:
            self.triggered_at = self.t
            self._say(f'СТАРТ: {why}')
            self._lock()

    def note_timer(self, state):
        """Табличка таймера во время игры: «надпись → цифры» = начался выбор (НАЧАЛИ)."""
        if state == TITLE:
            self._timer_title = True
            self._timer_digits = 0
        elif state == DIGITS and self._timer_title:
            self._timer_digits += 1
            if (self._timer_digits >= 2 and not self._selection_started
                    and self.phase in (SHUFFLE, SETTLED) and self.decoder.bursts):
                self._selection_started = True
                self.pause('запущен таймер выбора (НАЧАЛИ)')

    def pause(self, reason='F8', recover=False):
        """Same pause path for F8, burst completion, hook fail-safe and timeout."""
        self._unlock(reason)
        self._recover_after_pause = recover
        if not self.paused:
            self.paused = True
            self._paused_at = self.t
            self._say(f'ПАУЗА: {reason}; лёгкое наблюдение за открытиями продолжается')
        if self.decoder.bursts:
            self.has_answer = True
            if self.phase == SHUFFLE and not self.decoder.in_burst:
                self._set_phase(SETTLED, reason)

    def _resume(self):
        """Выход из паузы: время паузы не должно съедать окно ложного старта."""
        self.paused = False
        if self._paused_at is not None:
            if self.triggered_at is not None:
                self.triggered_at += max(0.0, self.t - self._paused_at)
            self._paused_at = None

    def toggle_pause(self):
        if self.mouse_locked or not self.paused:
            self.pause('F8')
        else:
            self._resume()
            self._history.clear()
            self._say('продолжаю (мышь остаётся свободной)')

    def _finish(self, why):
        if not self.finished:
            self._unlock(why)
            self.finished = True
            self.paused = True
            suffix = ' (симуляция)' if self.simulate else ''
            self._say(f'ИГРА ЗАКОНЧИЛАСЬ{suffix}: {why}')

    # ------------------------------------------------------------------
    def _say(self, text):
        self.log.append((self.t, text))

    def _timer(self, name, cond):
        """Сколько секунд подряд держится условие."""
        if cond:
            if name not in self._since:
                self._since[name] = self.t
            return self.t - self._since[name]
        self._since.pop(name, None)
        return 0.0

    def _set_phase(self, ph, why=''):
        if ph != self.phase:
            self.phase = ph
            self._since.clear()
            self._say(f'→ {PHASE_RU[ph]}' + (f' ({why})' if why else ''))

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray, t: float) -> Result:
        self.t = float(t)
        if self.finished:
            return self.result()
        if (self._lock_started is not None and self._unlocked_at is None
                and self.t - self._lock_started >= float(self.cfg.get('max_mouse_lock_s', 30))):
            self.pause('предельное время блокировки')
        if (self.triggered_at is not None and self.phase == IDLE and not self.decoder.bursts
                and not self.aborted and not self.paused
                and self.t - self.triggered_at >= NO_REVEAL_S):
            self.aborted = True
            self.triggered_at = None
            self._unlock('лут так и не показали — ложный старт')
            self._lock_started = self._unlocked_at = None
            self._say('ложный старт — снова жду')
            return self.result()
        if (self._unlocked_at is not None
                and self.t - self._unlocked_at >= float(self.cfg.get('close_after_unlock_s', 60))):
            self._finish('таймер после разблокировки')
            return self.result()
        # Announcements are cheap; check at 5 Hz, including after automatic pause.
        if self.decoder.bursts and not self._selection_started and self.t - self._signal_at >= 0.2:
            self._signal_at = self.t
            if vision.start_signal(frame):
                self._selection_started = True
                self.pause('обнаружено «НАЧАЛИ»')
        # Before НАЧАЛИ use a cheap per-frame occupancy gate and retain 0.6 s of
        # evidence. An unexpected 8th burst resumes/replays the full decoder.
        # After selection starts, even occupancy runs only at 5 Hz.
        if self.paused and (self._selection_started or not self.has_answer or not self._recover_after_pause):
            if self.t - self._watch_at < 0.2:
                return self.result()
            self._watch_at = self.t
        evid = Evidence(frame, self.grid)
        occ = evid.occupancy()
        self.crates = int((occ >= EMPTY_OCC).sum())
        if self.paused:
            if self.phase not in (SHUFFLE, SETTLED, OPENING):
                return self.result()
            if (self._recover_after_pause and not self._selection_started
                    and self.phase != OPENING
                    and len(self.decoder.bursts) < self.bursts_expected()):
                self._history.append((self.t, evid, occ))
                while self._history and self.t - self._history[0][0] > 0.6:
                    self._history.popleft()
                if int(((occ < EMPTY_OCC) & ~self.decoder.excluded).sum()) >= START_EMPTY:
                    self._say('ВНИМАНИЕ: движение после паузы — возможно, волн больше; перепроверяю ответ')
                    self._resume()
                    self.has_answer = False
                    self._set_phase(SHUFFLE, 'дополнительная волна после паузы')
                    history = list(self._history)
                    self._history.clear()
                    for ht, he, ho in history:
                        self.t = ht
                        self._update_field(he, ho)
                    self.t = float(t)
                    return self.result()
            self._update_openings(occ)
            return self.result()
        ph = self.phase

        if ph in (IDLE, REVEAL):
            # loot_metrics дорогой (HSV/CCL по 24 окнам): в IDLE и в REVEAL
            # считаем его ~20 раз/с, а не каждый кадр. Исключение — кадр, на
            # котором LootAccumulator берёт новый сэмпл показа (6 Гц): там
            # loot_seen обязан быть свежим, чтобы отбор кадров не изменился.
            # Переход REVEAL→DROP идёт по счётчику ящиков (свежий каждый кадр).
            sample_due = (ph == REVEAL and self._settled and self._acc is not None
                          and self._acc.sample_due(self.t))
            if sample_due or self.t - self._loot_at >= LOOT_EVERY_S - 1e-9:
                self._loot_at = self.t
                gold, red, blue = vision.loot_metrics(evid)
                self.loot_seen = int(vision.loot_visible(gold, red, blue).sum())
            self._camera_motion(frame)
        else:
            self.loot_seen = 0
            self._prev_gray = None
            self._loot_at = -1e9

        if ph == IDLE:
            ok = self.loot_seen >= REVEAL_LOOT_MIN and self.crates <= CRATES_FEW
            if self._timer('reveal', ok) >= REVEAL_ENTER_S:
                counts = self.cfg.get('loot_counts') or {}
                self._acc = LootAccumulator(counts.get('big', 12), counts.get('heart', 1))
                self._settled = False
                self.preview = [UNKNOWN] * N_SLOTS
                self._set_phase(REVEAL, f'лут виден на {self.loot_seen} слотах')
                self._lock()
        elif ph == REVEAL:
            self._update_reveal(frame)
        elif ph == DROP:
            settled = self._timer('drop_ok', int((occ < EMPTY_OCC).sum()) <= 2)
            lost = self._timer('drop_lost', self.crates <= CRATES_FEW)
            if settled >= DROP_SETTLE_S:
                self.decoder.reset(self.reveal)
                self._set_phase(SHUFFLE, 'все 24 ящика на местах')
            elif lost >= DROP_ABORT_S:
                self._set_phase(IDLE, 'ящики пропали')
                self._cancel_lock('падение ящиков отменено')
        else:
            self._update_field(evid, occ)
        return self.result()

    # ------------------------------------------------------------------
    def _camera_motion(self, frame):
        """Камера стоит? Пока она едет к полю, слоты не на своих местах."""
        if self._settled:
            # Покой камеры уже подтверждён в этом показе: phaseCorrelate больше
            # не нужен (кадры показа нужны все, а герои в кадре сбивают оценку).
            self._still = True
            return
        x0, y0, x1, y1 = self.grid.roi
        g = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        k = 320.0 / max(1, x1 - x0)
        g = cv2.resize(g, (320, max(16, int(round((y1 - y0) * k)))), interpolation=cv2.INTER_AREA).astype(np.float32)
        prev, self._prev_gray = self._prev_gray, g
        if prev is None or prev.shape != g.shape:
            self._still = self._settled
            self._still_since = None
            return
        if self._hann is None or self._hann.shape != g.shape:
            self._hann = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(prev, g, self._hann)
        px = float(np.hypot(dx, dy)) / k * 810.0 / max(1, self.grid.h)     # px на кадре 810p
        still = px < CAMERA_STILL_PX and resp > 0.2
        if not still:
            self._still_since = None
        elif self._still_since is None:
            self._still_since = self.t
        # камера должна постоять хотя бы 0.2 с (в конце пролёта она ещё «доезжает»);
        # дальше камера мини-игры зафиксирована — снова не проверяем (герои
        # в кадре сбивают оценку сдвига, а кадры показа нужны все)
        if self.phase == REVEAL and still and self.t - self._still_since >= CAMERA_STILL_S:
            self._settled = True
        self._still = self._settled

    def _update_reveal(self, frame):
        if self.crates <= CRATES_FEW and self.loot_seen >= REVEAL_KEEP_MIN and self._still:
            self._acc.feed_frame(frame, self.grid, self.t)
            # Предварительная разметка в отдельном окне-схеме.
            if self._acc.frames >= 3 and self._acc._rr % 12 == 0:
                self.preview = self._acc.classify()[0]
        if self.crates >= CRATES_DROP:
            if self._acc.frames >= LootAccumulator.MIN_SAMPLES:
                labels, conf, slot_conf = self._acc.classify(full=True)
                self._new_game(labels, conf, slot_conf)
                self._set_phase(DROP, 'ящики падают')
            else:
                self._set_phase(IDLE, 'слишком короткий показ лута')
                self._cancel_lock('слишком короткий показ лута')
            return
        if self._timer('lost', self.loot_seen < REVEAL_KEEP_MIN) >= REVEAL_LOST_S:
            self._set_phase(IDLE, 'показ лута без ящиков — это не новая игра')
            self._cancel_lock('показ лута отменён')

    def _new_game(self, labels, conf, slot_conf=None):
        self.reveal = list(labels)
        self.labels = list(labels)
        self.reveal_conf = conf
        self.reveal_slot_conf = list(slot_conf) if slot_conf is not None else [1.0] * N_SLOTS
        self.has_answer = False
        self.opened = set()
        self.decoder.reset(labels)
        self._empty_ema[:] = 0.0
        nb = sum(1 for v in labels if v == BIG)
        nh = sum(1 for v in labels if v == HEART)
        self._say(f'новая игра: мешков 500 = {nb}, сердец = {nh}, '
                  f'слоты 500: {[k for k in range(N_SLOTS) if labels[k] == BIG]}, '
                  f'сердце: {[k for k in range(N_SLOTS) if labels[k] == HEART]}')

    # ------------------------------------------------------------------
    def _update_field(self, evid, occ):
        dec = self.decoder
        # После первого открытого ящика перемешивания уже не бывает (открывать можно
        # только после «НАЧАЛИ»): пустеющие слоты — это открытия и герои, не волны.
        # После ожидаемого числа волн карта заморожена навсегда: декодер больше
        # не кормим, иначе открытия ящиков/герои могут дать фантомную волну.
        ev = (dec.update(evid, self.t, occ)
              if self.phase != OPENING and not self._answer_frozen() else None)
        if ev == 'start' and self.phase == SETTLED:
            self.has_answer = False
            self._set_phase(SHUFFLE, 'ещё одна волна')
        if ev == 'end':
            if self.phase == SETTLED:
                self._set_phase(SHUFFLE, 'ещё одна волна')
            b = dec.bursts[-1]
            self._recompute()
            self._say(f'волна {len(dec.bursts)}: {len(b["pairs"])} пар {b["pairs"]}'
                      + (f'; без пары: {b["lonely"]}' if b['lonely'] else '')
                      + f'; запас {b["margin"]:.2f}')
            if len(dec.bursts) >= self.bursts_expected():
                self.has_answer = True
                self.pause(f'волна {len(dec.bursts)} подтверждена — перемешивание окончено', recover=True)
            if self.phase == OPENING:
                self._say('внимание: волна во время открытия ящиков')
        elif ev == 'abort':
            self._say('ящики пропадают без обменов — это не волна')

        self._update_openings(occ)

    def _update_openings(self, occ):
        dec = self.decoder
        # открытые ящики (только после «готово»: до команды «НАЧАЛИ» открывать нельзя).
        # Пустоту сглаживаем (обломки ящика и герои мигают), открыт = пуст устойчиво.
        dt = min(0.5, max(0.0, self.t - self._last_t)) if self._last_t is not None else 0.0
        self._last_t = self.t
        # во время волны (даже после «готово») слоты пустеют из-за обменов — это не открытия
        if (self.phase == OPENING
                or (self.phase == SETTLED and (not dec.in_burst or self._answer_frozen()))):
            a = 1.0 - np.exp(-dt / OPEN_TAU_S)
            self._empty_ema += a * ((occ < EMPTY_OCC).astype(float) - self._empty_ema)
            for k in range(N_SLOTS):
                e = self._empty_ema[k]
                if k not in self.opened and e >= OPEN_ON:
                    self.opened.add(k)
                    dec.excluded[k] = True
                    self._say(f'открыт ящик #{k} ({vision.LOOT_RU[self.labels[k]]})')
                    if self.phase == SETTLED:
                        self._set_phase(OPENING)
                        self._selection_started = True
                        self._history.clear()
                elif k in self.opened and e <= OPEN_OFF:
                    self.opened.discard(k)
                    dec.excluded[k] = False
                    self._say(f'#{k} снова закрыт — это был герой')
        else:
            self._empty_ema[:] = 0.0
        if self.phase in (OPENING, SETTLED) and self._unlocked_at is not None:
            # A sustained empty field or practically all crates opened. A short
            # disappearance during a shuffle cannot satisfy either condition.
            if (self._timer('over', self.crates <= 2) >= GAME_OVER_S
                    or self._timer('all_open', len(self.opened) >= 22) >= 0.5):
                self._finish('ящики открыты / поле исчезло')

    def _answer_frozen(self):
        """Все ожидаемые волны разобраны и ответ выдан — карта больше не меняется."""
        return (len(self.decoder.bursts) >= self.bursts_expected()
                and self.has_answer)

    def _recompute(self):
        if self._answer_frozen():
            return
        c = self.decoder.content
        self.labels = [self.reveal[c[k]] for k in range(N_SLOTS)]

    def bursts_expected(self):
        return int(self.cfg.get('bursts_per_game', 7))

    def slot_conf(self):
        c = self.decoder.content
        sc = self.decoder.slot_conf
        return [float(self.reveal_slot_conf[c[k]] * sc[k]) for k in range(N_SLOTS)]

    # ------------------------------------------------------------------
    def result(self) -> Result:
        dec = self.decoder
        show = self.phase in (SETTLED, OPENING) or (self.phase == IDLE and self.has_answer)
        return Result(
            t=self.t,
            phase=self.phase,
            labels=list(self.labels),
            reveal=list(self.reveal),
            preview=list(self.preview) if self.phase == REVEAL else [UNKNOWN] * N_SLOTS,
            opened=sorted(self.opened),
            picks=make_picks(self.labels, self.opened, conf=self.slot_conf()) if show else [],
            bursts=len(dec.bursts),
            in_burst=bool(dec.in_burst),
            quality=dec.quality(),
            reveal_conf=self.reveal_conf,
            crates=self.crates,
            loot_seen=self.loot_seen,
            has_answer=show,
            paused=self.paused,
            mouse_locked=self.mouse_locked,
            finished=self.finished,
            conf=self.slot_conf() if self.phase not in (IDLE, REVEAL) or self.has_answer else
            [1.0] * N_SLOTS,
            bursts_expected=self.bursts_expected(),
        )
