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
from . import calibration
from .vision import N_SLOTS, BIG, HEART, UNKNOWN, Grid, Evidence, LootAccumulator
from .shuffle import BurstDecoder, EMPTY_OCC, START_EMPTY
from .trigger import DIGITS, TITLE

import cv2

_REAL_EVIDENCE = Evidence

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
OPEN_TAU_S = 0.35         # сглаживание «слот пуст» (старая оценка, без Evidence)
OPEN_ON = 0.85            # сглаженная пустота выше — ящик открыт (≈0.7 с пустоты)
OPEN_OFF = 0.10           # ниже — «открытый» снова стоит (его закрывал герой)
# Открытие по Evidence: мало занятости + мало «крышки» в центре/кольце, а
# цветной герой перед целым ящиком не копит пустоту.
OPEN_HOLD_S = 0.25        # столько держится подтверждённая пустота — ящик открыт
OPEN_CLOSE_S = 0.70       # столько открытый слот снова «стоит» — это был герой
OPEN_BACK_OCC = 0.46      # занятость/доля крышки снова высокие — слот закрыт
OPEN_BACK_L55 = 0.42
OPEN_DEEP_OCC = 0.165     # центр пуст: занятость, крышка 0.55 и 0.85
OPEN_DEEP_L55 = 0.17
OPEN_DEEP_L85 = 0.17
OPEN_REL_OCC = 0.25       # центр пуст, но по краю обломки/герой (l85 > 0.17)
OPEN_REL_L55 = 0.21
OPEN_REL_L85 = 0.18
OPEN_REL_SAT = 0.33       # ...и в центре тёмная малокрасочная поверхность
OPEN_REL_DARK = 0.35
OPEN_HERO_OCC = 0.30      # цветной герой в центре слота — пустоту не копим
OPEN_HERO_SAT = 0.36
OPEN_HERO_DARK = 0.42
OPEN_HERO_SAT2 = 0.42
OPEN_HERO_DARK2 = 0.20
OPEN_FLASH_SLOTS = 1      # столько «белых крышек»/чёрных слотов — кадр вспышки/затемнения
OPEN_FLASH_OCC = 0.88
OPEN_FLASH_L55 = 0.82
OPEN_BLACK_OCC = 0.04
OPEN_BLACK_L55 = 0.05
OPEN_BLACK_MV = 12.0
GAME_OVER_S = 1.5         # ящиков ≤ 2 столько — игра закончилась
NO_REVEAL_S = 15.0        # старт по таймеру, но лута нет столько — ложный старт
CAMERA_STILL_PX = 1.2     # сдвиг камеры между кадрами меньше — камера стоит
CAMERA_STILL_S = 0.2
LOOT_EVERY_S = 0.05       # как часто пересчитывать loot_metrics в IDLE/REVEAL (≈20 Гц)
LOW_CONF = 0.6            # ниже — слот в схеме помечается «?»

# Авто-калибровка поля по фазам (calibration.py). Включается ТОЛЬКО когда
# обычная сетка из config.json не видит игру: сначала всегда обычный путь.
AUTO_PROBE_DELAY_S = 2.5      # столько от старта игры обычная сетка пробует show первой
AUTO_FAIL_LOOT = 4            # «лут виден» для фиксации провала обычной сетки
AUTO_FAIL_S = 0.5             # столько подряд провал обычной сетки — можно калибровать
AUTO_REVEAL_MIN_SAMPLES = 6   # меньше выборок показа к падению — не доверяем разметке
AUTO_DROP_LIDS_S = 0.10       # столько подряд крышек >= CRATES_DROP — ящики упали
AUTO_DROP_LOW_S = 0.25        # столько подряд лута < AUTO_DROP_LOOT_LOW — ящики упали
AUTO_DROP_LOOT_LOW = 6
AUTO_LID_MIN_SIDE = 15.0      # широкая сторона крышки для детектора поля
AUTO_FIELD_TIMEOUT_S = 10.0   # поле не откалибровалось — откат к обычной сетке
AUTO_GRID_CHANGE_PX = 6.0     # сдвиг устойчивой сетки поля, при котором её меняем
AUTO_REFINE_WINDOW_S = 8.0    # уточняем сетку поля только до первой волны/окна
AUTO_MAX_REVEAL_LOCKS = 2     # столько замков показа без падения — и хватит
AUTO_LATE_LOCK_S = 2.5        # поле заперлось позже — ранние волны могли пройти мимо
AUTO_LATE_CONF = 0.5          # ...тогда уверенность слотов не выше этого (< LOW_CONF)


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
    incomplete: bool = False
    checking_gap: bool = False
    samples: int = 0
    wave_quality: list = field(default_factory=list)


def make_picks(labels, opened=(), n=3, conf=None, mode=None):
    """Rank unopened bags by confidence for Studio, preserve legacy console ordering."""
    def ok(k):
        return conf is None or conf[k] >= LOW_CONF
    free = [k for k in range(N_SLOTS) if k not in opened]
    if mode in ('loot', 'bags'):
        bags = [k for k in free if labels[k] == BIG and ok(k)]
        if conf is not None:
            bags.sort(key=lambda k: -conf[k])
        return bags[:n]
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
        self.decoder.recover_weak = self.cfg.get('rewind',False)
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
        self._open_armed = np.zeros(N_SLOTS, dtype=bool)
        self._open_conf = np.zeros(N_SLOTS)
        self._open_close_for = np.zeros(N_SLOTS)
        self._open_crops = None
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
        # --- фазовая авто-калибровка (включается только при провале сетки конфига)
        self._base_grid = grid                # номинальная сетка из конфига (откат/трекер)
        self._auto_on = bool(self.cfg.get('auto_calibrate', True))
        self._auto_mode = None                # None | 'reveal' | 'drop' | 'shuffle'
        self._config_route_ok = False         # обычная сетка уже сработала в этой игре
        self._auto_reveal_cal = None          # calibration.RevealCalibrator
        self._auto_field = None               # calibration.FieldCalibrator
        self._auto_drop_t = None
        self._auto_lid_count = 0
        self._auto_lid_at = -1e9
        self._auto_fail_since = None
        self._auto_reveal_locks = 0
        self._auto_late_lock = False
        self._drop_fit = None
        self._position_lost = self._checking_gap = False
        self._registration = None
        self._model = None
        if self.cfg.get('use_model',False):
            from .learning import load
            self._model = load()

    def _clear_transient(self):
        """Discard incomplete measurements, never the loot or confirmed swaps."""
        self._since.clear()
        self._history.clear()
        self._last_t = self._drop_fit = self._prev_gray = self._still_since = None
        self._timer_digits = 0
        self._loot_at = -1e9
        self._empty_ema[:] = 0.
        if self.opened:
            self._empty_ema[list(self.opened)] = 1.
        self._open_armed[:] = False
        self._open_conf[:] = self._open_close_for[:] = 0.

    def resize(self, base):
        old = self.grid
        self.grid = (base if old is self._base_grid else
                     Grid([(x * base.w / old.w, y * base.h / old.h) for x, y in old.corners],
                          base.w, base.h))
        self._base_grid = base
        self.decoder.set_grid(self.grid)
        self.decoder.motion = {}
        self._open_crops = self._hann = self._auto_reveal_cal = None
        self._registration = None
        if self._auto_field is not None:
            self._auto_field = calibration.FieldCalibrator(base.w, base.h, tracker_base_corners=base.corners)
            self._auto_field.reset(self._auto_drop_t)
        self._clear_transient()
        self._say(f'Размер поля {old.w}×{old.h} → {base.w}×{base.h}; сохранено волн: {len(self.decoder.bursts)}')

    def mark_frame_gap(self, missed, elapsed):
        if elapsed < .25:
            return
        self._clear_transient()
        self._registration = None
        self._say(f'Перерыв {elapsed:.2f} с, пропуск кадров: {missed}; фаза {self.phase}, '
                  f'выборок: {self._acc.frames if self._acc else 0}, волн: {len(self.decoder.bursts)}')
        if (self.phase not in (DROP, SHUFFLE) or self._answer_frozen()
                or self._selection_started or self._position_lost):
            return
        if elapsed < .5 and not self.decoder.in_burst:
            self._checking_gap = True
            self._say('Проверяю число волн после короткого перерыва')
        else:
            self._checking_gap = False
            self._position_lost = True
            self._say('Позиция потеряна — подсказки скрыты до следующей игры')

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
        if len(self.decoder.bursts) >= self.bursts_expected() or self._selection_started:
            self._checking_gap = False
            self.has_answer = True
            if self.phase == SHUFFLE:
                self._set_phase(SETTLED, reason)

    def _resume(self):
        """Выход из паузы: время паузы не должно съедать окно ложного старта."""
        self.paused = False
        if self._paused_at is not None:
            paused_s = max(0.0, self.t - self._paused_at)
            if self.triggered_at is not None:
                self.triggered_at += paused_s
            if self._auto_drop_t is not None:
                self._auto_drop_t += paused_s
            self._auto_fail_since = None
            self._paused_at = None

    def toggle_pause(self):
        if self.mouse_locked or not self.paused:
            self.pause('F8')
        else:
            if self._paused_at is not None:
                self.mark_frame_gap(0, self.t - self._paused_at)
            self._resume()
            self._history.clear()
            self._say('продолжаю (мышь остаётся свободной)')

    def resume_after_focus(self, t):
        self.t = t
        self._resume()
        self._clear_transient()
        self._say('Фокус вернулся — продолжаю с нового кадра, мышь свободна')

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
    def update(self, frame: np.ndarray, t: float, tracker_state=None) -> Result:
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
        if (self.cfg.get('stabilize_camera', False) and not self.paused
                and self.phase == SHUFFLE and self._auto_mode != 'drop'):
            from .registration import Registration
            if self._registration is None:
                self._registration = Registration()
            shifted = self._registration.update(frame, self.grid, self.t)
            if shifted is not None:
                self.grid = shifted
                self.decoder.set_grid(shifted)
                self._open_crops = None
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
            self._update_openings(occ, evid)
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
                self._config_route_ok = True
                counts = self.cfg.get('loot_counts') or {}
                self._acc = LootAccumulator(counts.get('big', 12), counts.get('heart', 1))
                self._settled = False
                self.preview = [UNKNOWN] * N_SLOTS
                self._set_phase(REVEAL, f'лут виден на {self.loot_seen} слотах')
                self._lock()
            elif self._auto_probe_enabled(ok, t):
                g, info = self._auto_reveal_observer().observe(frame, t)
                if g is not None:
                    self._enter_auto_reveal(g, info, t)
        elif ph == REVEAL:
            if self._auto_mode == 'reveal':
                self._update_reveal_auto(frame, t)
            else:
                self._update_reveal(frame)
        elif ph == DROP:
            if self._auto_mode == 'drop':
                self._update_drop_auto(frame, t, tracker_state=tracker_state)
            else:
                settled = self._timer('drop_ok', int((occ < EMPTY_OCC).sum()) <= 2)
                lost = self._timer('drop_lost', self.crates <= CRATES_FEW)
                if settled >= DROP_SETTLE_S:
                    self.decoder.reset(self.reveal)
                    self._set_phase(SHUFFLE, 'все 24 ящика на местах')
                elif self._auto_on and self.crates < N_SLOTS - 2 and self._recover_drop(evid, t):
                    return self.result()
                elif lost >= DROP_ABORT_S:
                    self._set_phase(IDLE, 'ящики пропали')
                    self._cancel_lock('падение ящиков отменено')
        else:
            if (self._auto_mode == 'shuffle' and ph == SHUFFLE
                    and not self.decoder.bursts and not self.paused):
                if self._auto_refine_field(frame, t, tracker_state=tracker_state):
                    evid = Evidence(frame, self.grid)
                    occ = evid.occupancy()
                    self.crates = int((occ >= EMPTY_OCC).sum())
            self._update_field(evid, occ)
        return self.result()

    # ------------------------------------------------------------------
    # Авто-калибровка поля по фазам: обычная сетка конфига всегда пробует
    # первой; авто включается только когда она не видит лут/ящики.
    # ------------------------------------------------------------------
    def _recover_drop(self, evid, t):
        """Search a small zoom range using the existing lid integral image."""
        if not isinstance(evid, _REAL_EVIDENCE):
            return False
        g = self.grid
        center = np.array([g.w, g.h]) * 0.5
        scales = np.linspace(0.90, 1.10, 41)
        slots = center + (g.slots - center) * scales[:, None, None]
        half = 0.34 * g.side * g.k * scales[:, None]
        scores = evid.box_mean(g.to_small(slots.reshape(-1, 2)), half.ravel()).reshape(-1, N_SLOTS)
        best = int(scores.mean(axis=1).argmax())
        count = int((scores[best] >= EMPTY_OCC).sum())
        if count < max(22, self.crates + 3):
            self._drop_fit = None
            return False
        scale = float(scales[best])
        if self._drop_fit is None or abs(scale - self._drop_fit[0]) > 0.01:
            self._drop_fit = (scale, t)
            return False
        if t - self._drop_fit[1] < 0.18:
            return False
        corners = center + (np.asarray(g.corners) - center) * scale
        self.grid = Grid(corners, g.w, g.h)
        self._auto_reset_grid_tracking()
        self.decoder.set_grid(self.grid)
        self.decoder.reset(self.reveal)
        self._set_phase(SHUFFLE, f'масштаб поля {scale:.1%}, крышек {count}/24')
        self._drop_fit = None
        return True

    def _auto_probe_enabled(self, ok, t):
        """Можно ли пробовать калибровку показа лута (обычная сетка провалилась)."""
        if self._auto_not_probing(ok):
            return False
        if self.loot_seen >= AUTO_FAIL_LOOT:
            if self._auto_fail_since is None:
                self._auto_fail_since = t
            fail_s = t - self._auto_fail_since
        else:
            self._auto_fail_since = None
            fail_s = 0.0
        if fail_s < AUTO_FAIL_S:
            return False
        return (t - self.triggered_at) >= AUTO_PROBE_DELAY_S

    def _auto_not_probing(self, ok):
        if (not self._auto_on or self._config_route_ok or self._auto_mode is not None
                or self.triggered_at is None or self.paused or ok):
            self._auto_fail_since = None
            return True
        return False

    def _auto_reveal_observer(self):
        if self._auto_reveal_cal is None:
            self._auto_reveal_cal = calibration.RevealCalibrator(
                self._base_grid.w, self._base_grid.h)
        return self._auto_reveal_cal

    def _auto_reset_grid_tracking(self):
        self._open_crops = None

    def _final_loot(self, acc):
        if self.cfg.get('studio'):
            # Recheck all slots on the latest median before committing the map.
            for k in range(N_SLOTS):
                if acc._slot_n[k] < acc.frames or acc._slot_gen[k] != acc._gen:
                    acc._update_slot(k)
            labels, confidence, slots = acc.classify()
        else:
            labels, confidence, slots = acc.classify(full=True)
        if self._model is not None:
            from .learning import augment
            labels, slots = augment(self._model, acc, labels, slots)
        return labels, confidence, slots

    def _enter_auto_reveal(self, g, info, t):
        self._auto_reveal_locks += 1
        self.grid = g
        self._auto_reset_grid_tracking()
        self.decoder.set_grid(g)
        self.decoder.reset(None)
        counts = self.cfg.get('loot_counts') or {}
        self._acc = LootAccumulator(counts.get('big', 12), counts.get('heart', 1))
        self._settled = True                  # камера подтверждена гейтом дрейфа
        self._still = True
        self._still_since = t
        self.preview = [UNKNOWN] * N_SLOTS
        self._auto_mode = 'reveal'
        self._auto_lid_count = 0
        self._auto_lid_at = -1e9
        self.loot_seen = 0
        self._loot_at = -1e9
        self._prev_gray = None
        tl, br = g.slots[0], g.slots[N_SLOTS - 1]
        self._say(f'авто-сетка показа: дощечки {info.get("inl", 0)}/24, '
                  f'rms {info.get("rms", 0.0):.2f} px, дрейф {info.get("drift", 0.0):.1f} px, '
                  f'кучек {info.get("n_piles", 0)}, '
                  f'TL=({tl[0]:.0f},{tl[1]:.0f}) BR=({br[0]:.0f},{br[1]:.0f})')
        self._set_phase(REVEAL, 'авто-калибровка сетки показа')

    def _update_reveal_auto(self, frame, t):
        acc = self._acc
        loot = self.loot_seen
        if acc is not None and loot >= REVEAL_KEEP_MIN:
            acc.feed_frame(frame, self.grid, t)
            if acc.frames >= 3 and acc._rr % 12 == 0:
                self.preview = acc.classify()[0]
        low = loot < REVEAL_KEEP_MIN
        if low:
            # Лут пропал — вероятно, ящики уже падают: дешёвый детектор крышек.
            if t - self._auto_lid_at >= 0.05 - 1e-9:
                self._auto_lid_at = t
                try:
                    _xy, side, _clip = calibration.detect_lids(frame)
                    self._auto_lid_count = int((side >= AUTO_LID_MIN_SIDE).sum())
                except Exception:
                    self._auto_lid_count = 0
            lids_n = self._auto_lid_count
        else:
            self._auto_lid_count = 0
            lids_n = 0
        drop_lids = self._timer('auto_drop_lids', lids_n >= CRATES_DROP) >= AUTO_DROP_LIDS_S
        drop_loot = self._timer('auto_drop_loot', loot < AUTO_DROP_LOOT_LOW) >= AUTO_DROP_LOW_S
        if drop_lids or drop_loot:
            if acc is not None and acc.frames >= AUTO_REVEAL_MIN_SAMPLES:
                labels, conf, slot_conf = self._final_loot(acc)
                self._new_game(labels, conf, slot_conf)
                self._auto_mode = 'drop'
                self._auto_drop_t = t
                self._auto_lid_count = 0
                self._auto_lid_at = -1e9
                self._auto_field = calibration.FieldCalibrator(
                    self._base_grid.w, self._base_grid.h,
                    tracker_base_corners=self._base_grid.corners)
                self._auto_field.reset(t)
                self._set_phase(DROP, f'ящики падают (авто-сетка, выборок {acc.frames})')
                return
            self._auto_reveal_lost('слишком короткий показ лута (авто-сетка)')
            return
        if self._timer('lost', low) >= REVEAL_LOST_S:
            self._auto_reveal_lost('показ лута без ящиков — отмена авто-сетки')

    def _auto_reveal_lost(self, why):
        """Авто-показ не завершился падением: вернуть обычную сетку и ждать."""
        self.grid = self._base_grid
        self._auto_reset_grid_tracking()
        self.decoder.set_grid(self.grid)
        self.decoder.reset(None)
        self.reveal = [UNKNOWN] * N_SLOTS
        self.labels = [UNKNOWN] * N_SLOTS
        self._acc = None
        self.preview = [UNKNOWN] * N_SLOTS
        self.loot_seen = 0
        self._loot_at = -1e9
        self._auto_mode = None
        self._auto_lid_count = 0
        self._auto_lid_at = -1e9
        self._auto_fail_since = None
        self._auto_drop_t = None
        self._auto_field = None
        if self._auto_reveal_locks >= AUTO_MAX_REVEAL_LOCKS:
            self._config_route_ok = True      # больше не пробуем в этой сессии
        self._set_phase(IDLE, why)
        self._cancel_lock(why)

    def _update_drop_auto(self, frame, t, tracker_state=None):
        if self._auto_field is None:
            self._auto_field = calibration.FieldCalibrator(
                self._base_grid.w, self._base_grid.h,
                tracker_base_corners=self._base_grid.corners)
            self._auto_field.reset(self._auto_drop_t)
        if self._auto_drop_t is not None and t - self._auto_drop_t > AUTO_FIELD_TIMEOUT_S:
            self._auto_abort_fallback('поле не откалибровалось — возврат к обычной сетке')
            return
        g, info = self._auto_field.observe(frame, t, tracker_state=tracker_state)
        if g is not None:
            self._enter_auto_shuffle(g, info, t)

    def _enter_auto_shuffle(self, g, info, t):
        self.grid = g
        self._auto_reset_grid_tracking()
        self.decoder.set_grid(g)
        self.decoder.reset(self.reveal)
        self.labels = list(self.reveal)
        self._empty_ema[:] = 0.0
        self._open_armed[:] = False
        self._open_conf[:] = 0.0
        self._open_close_for[:] = 0.0
        self._auto_mode = 'shuffle'
        self._auto_late_lock = (self._auto_drop_t is not None
                                and t - self._auto_drop_t > AUTO_LATE_LOCK_S)
        tl, br = g.slots[0], g.slots[N_SLOTS - 1]
        if info.get('source') == 'lids':
            extra = (f'крышки {info.get("inl", 0)}/24, rms {info.get("rms", 0.0):.2f} px, '
                     f'разброс {info.get("scatter", 0.0):.2f} px')
        else:
            extra = (f'трекер, ящиков {info.get("count", 0)}, '
                     f'разброс {info.get("scatter", 0.0):.2f} px')
        self._say(f'авто-сетка поля ({extra}, устойчива {info.get("span", 0.0):.2f} с): '
                  f'TL=({tl[0]:.0f},{tl[1]:.0f}) BR=({br[0]:.0f},{br[1]:.0f})')
        if self._auto_late_lock:
            self._say(f'сетка поля заперлась через {t - self._auto_drop_t:.1f} с после падения — '
                      f'ранние волны могли быть пропущены, уверенность слотов снижена')
        self._auto_apply_late_flag()
        self._set_phase(SHUFFLE, 'сетка поля откалибрована')

    def _auto_apply_late_flag(self):
        if self._auto_late_lock:
            self.decoder.slot_conf[:] = np.minimum(self.decoder.slot_conf, AUTO_LATE_CONF)

    def _auto_refine_field(self, frame, t, tracker_state=None):
        """Пока не разобрана первая волна — проверить, не уехала ли сетка поля."""
        if self._auto_field is None or self._auto_drop_t is None:
            return False
        if t - self._auto_drop_t > AUTO_REFINE_WINDOW_S:
            return False
        g, info = self._auto_field.observe(frame, t, tracker_state=tracker_state)
        if g is None:
            return False
        diff = calibration.grids_max_corner_diff(g, self.grid)
        if diff <= AUTO_GRID_CHANGE_PX:
            return False
        self.grid = g
        self._auto_reset_grid_tracking()
        self.decoder.set_grid(g)
        self.decoder.reset(self.reveal)
        self.labels = list(self.reveal)
        self._empty_ema[:] = 0.0
        self._open_armed[:] = False
        self._open_conf[:] = 0.0
        self._open_close_for[:] = 0.0
        self._auto_apply_late_flag()
        tl, br = g.slots[0], g.slots[N_SLOTS - 1]
        self._say(f'авто-сетка поля уточнена (сдвиг {diff:.1f} px): '
                  f'TL=({tl[0]:.0f},{tl[1]:.0f}) BR=({br[0]:.0f},{br[1]:.0f})')
        return True

    def _auto_abort_fallback(self, why):
        """Авто-калибровка не удалась: вернуть обычную сетку и обычное поведение."""
        self.grid = self._base_grid
        self._auto_reset_grid_tracking()
        self.decoder.set_grid(self.grid)
        self.decoder.reset(None)
        self.reveal = [UNKNOWN] * N_SLOTS
        self.labels = [UNKNOWN] * N_SLOTS
        self.reveal_conf = 0.0
        self.reveal_slot_conf = [0.0] * N_SLOTS
        self.has_answer = False
        self._acc = None
        self.preview = [UNKNOWN] * N_SLOTS
        self._auto_mode = None
        self._auto_field = None
        self._auto_drop_t = None
        self._auto_lid_count = 0
        self._auto_lid_at = -1e9
        self._auto_fail_since = None
        self._auto_late_lock = False
        self._config_route_ok = True
        self._empty_ema[:] = 0.0
        self._open_armed[:] = False
        self._open_conf[:] = 0.0
        self._open_close_for[:] = 0.0
        self._set_phase(IDLE, why)
        self._cancel_lock(why)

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
                labels, conf, slot_conf = self._final_loot(self._acc)
                self._new_game(labels, conf, slot_conf)
                self._set_phase(DROP, 'ящики падают')
            else:
                self._set_phase(IDLE, f'слишком короткий показ лута: {self._acc.frames}/{LootAccumulator.MIN_SAMPLES} выборок')
                self._cancel_lock('слишком короткий показ лута')
            return
        if self._timer('lost', self.loot_seen < REVEAL_KEEP_MIN) >= REVEAL_LOST_S:
            self._set_phase(IDLE, 'показ лута без ящиков — это не новая игра')
            self._cancel_lock('показ лута отменён')

    def _new_game(self, labels, conf, slot_conf=None):
        self._position_lost = self._checking_gap = False
        self._drop_fit = None
        self.reveal = list(labels)
        self.labels = list(labels)
        self.reveal_conf = conf
        self.reveal_slot_conf = list(slot_conf) if slot_conf is not None else [1.0] * N_SLOTS
        self.has_answer = False
        self.opened = set()
        self.decoder.reset(labels)
        self._empty_ema[:] = 0.0
        self._open_armed[:] = False
        self._open_conf[:] = 0.0
        self._open_close_for[:] = 0.0
        nb = sum(1 for v in labels if v == BIG)
        nh = sum(1 for v in labels if v == HEART)
        self._say(f'новая игра: мешков 500 = {nb}, сердец = {nh}, выборок: {self._acc.frames if self._acc else 0}, '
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

        self._update_openings(occ, evid)

    # ------------------------------------------------------------------
    def _open_crop_slices(self):
        """Окна 0.55 и 0.85 от центра слота в координатах HSV-ROI (кэш)."""
        if self._open_crops is not None:
            return self._open_crops
        g = self.grid
        x0r, y0r, x1r, y1r = (int(v) for v in g.roi)
        W, H = x1r - x0r, y1r - y0r
        crops = []
        for k in range(N_SLOTS):
            x, y = g.slots[k]
            sd = float(g.side[k])

            def sl(rf):
                r = int(round(rf * sd))
                xa = min(max(int(round(x - r)) - x0r, 0), W - 1)
                xb = min(max(int(round(x + r)) - x0r + 1, xa + 1), W)
                ya = min(max(int(round(y - r)) - y0r, 0), H - 1)
                yb = min(max(int(round(y + r)) - y0r + 1, ya + 1), H)
                return (slice(ya, yb), slice(xa, xb))

            crops.append((sl(0.55), sl(0.85)))
        self._open_crops = crops
        return crops

    def _open_features(self, evid):
        """HSV-признаки слотов (как в probes): крышка 0.55/0.85, цвет и темнота 0.55."""
        hsv = evid.hsv
        l55 = np.empty(N_SLOTS)
        l85 = np.empty(N_SLOTS)
        s55 = np.empty(N_SLOTS)
        d55 = np.empty(N_SLOTS)
        mv55 = np.empty(N_SLOTS)
        for k, ((ys, xs), (ys2, xs2)) in enumerate(self._open_crop_slices()):
            c = hsv[ys, xs]
            s = c[:, :, 1]
            v = c[:, :, 2]
            l55[k] = ((s < 100) & (v > 45) & (v < 170)).mean()
            s55[k] = ((s >= 110) & (v >= 70)).mean()
            d55[k] = (v <= 55).mean()
            mv55[k] = v.mean()
            c2 = hsv[ys2, xs2]
            s2 = c2[:, :, 1]
            v2 = c2[:, :, 2]
            l85[k] = ((s2 < 100) & (v2 > 45) & (v2 < 170)).mean()
        return l55, l85, s55, d55, mv55

    def _update_openings(self, occ, evid=None):
        dec = self.decoder
        # открытые ящики (только после «готово»: до команды «НАЧАЛИ» открывать нельзя).
        # Сначала копим «пусто» по признакам кадра (тёмный/малокрасочный пьедестал,
        # мало крышки), цветной герой перед целым ящиком пустоту не копит; открыт =
        # подтверждённая пустота держится OPEN_HOLD_S. Без Evidence (тесты/прямой
        # вызов) — прежняя оценка по одной занятости.
        dt = min(0.5, max(0.0, self.t - self._last_t)) if self._last_t is not None else 0.0
        self._last_t = self.t
        # во время волны (даже после «готово») слоты пустеют из-за обменов — это не открытия
        if (self.phase == OPENING
                or (self.phase == SETTLED and (not dec.in_burst or self._answer_frozen()))):
            if isinstance(evid, _REAL_EVIDENCE):
                l55, l85, s55, d55, mv55 = self._open_features(evid)
                # вспышка/затемнение: слоты выглядят «белыми крышками» или чёрными —
                # это не доказательство открытия (dt уже поглощён, состояние не копим)
                sf_cnt = int(((occ > OPEN_FLASH_OCC) & (l55 > OPEN_FLASH_L55)).sum())
                pb_cnt = int(((occ < OPEN_BLACK_OCC) & (l55 < OPEN_BLACK_L55)
                              & (mv55 < OPEN_BLACK_MV)).sum())
                if sf_cnt >= OPEN_FLASH_SLOTS or pb_cnt >= OPEN_FLASH_SLOTS:
                    return
                closed = (occ >= OPEN_BACK_OCC) | (l55 >= OPEN_BACK_L55)
                deep = (((occ < OPEN_DEEP_OCC) & (l55 < OPEN_DEEP_L55) & (l85 < OPEN_DEEP_L85))
                        | ((occ < OPEN_REL_OCC) & (l55 < OPEN_REL_L55) & (l85 > OPEN_REL_L85)
                           & (s55 < OPEN_REL_SAT) & (d55 >= OPEN_REL_DARK)))
                hero = (((occ < OPEN_HERO_OCC) & (s55 >= OPEN_HERO_SAT) & (d55 < OPEN_HERO_DARK))
                        | ((s55 >= OPEN_HERO_SAT2) & (d55 < OPEN_HERO_DARK2)))
                self._open_armed[closed] = False
                self._open_conf[closed] = 0.0
                self._open_armed |= deep
                for k in range(N_SLOTS):
                    if k in self.opened:
                        if not closed[k]:
                            self._open_close_for[k] = 0.0
                            continue
                        self._open_close_for[k] += dt
                        if self._open_close_for[k] >= OPEN_CLOSE_S:
                            self.opened.discard(k)
                            dec.excluded[k] = False
                            self._open_close_for[k] = 0.0
                            self._say(f'#{k} снова закрыт — это был герой')
                        continue
                    self._open_close_for[k] = 0.0
                    if closed[k] or not self._open_armed[k]:
                        continue
                    if hero[k]:
                        self._open_conf[k] = max(0.0, self._open_conf[k] - dt * 0.5)
                        continue
                    self._open_conf[k] += dt
                    if self._open_conf[k] >= OPEN_HOLD_S:
                        self.opened.add(k)
                        dec.excluded[k] = True
                        self._open_conf[k] = 0.0
                        self._say(f'открыт ящик #{k} ({vision.LOOT_RU[self.labels[k]]})')
                        if self.phase == SETTLED:
                            self._set_phase(OPENING)
                            self._selection_started = True
                            self._history.clear()
            else:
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
            self._open_armed[:] = False
            self._open_conf[:] = 0.0
            self._open_close_for[:] = 0.0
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
        incomplete = (self._position_lost or self._checking_gap or
                      (self._selection_started and len(dec.bursts) < self.bursts_expected()))
        return Result(
            incomplete=incomplete,
            checking_gap=self._checking_gap,
            samples=self._acc.frames if self._acc else 0,
            wave_quality=['ok' if b.get('quality', 0) >= .45 else 'degraded' for b in dec.bursts],
            t=self.t,
            phase=self.phase,
            labels=list(self.labels),
            reveal=list(self.reveal),
            preview=list(self.preview) if self.phase == REVEAL else [UNKNOWN] * N_SLOTS,
            opened=sorted(self.opened),
            picks=make_picks(self.labels, self.opened, conf=self.slot_conf(),
                             mode=self.cfg.get('marker_mode')) if show and not incomplete else [],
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
