"""Статические константы DarkCarnival: пороги, таймауты, ROI, палитра.

Листовой модуль: импортирует только stdlib/numpy и ничего из пакета
``darkcarnival`` (циклических импортов нет). Значения перенесены 1:1 из
профильных модулей; сами модули реэкспортируют прежние имена, поэтому
публичный API, тесты и поведение не меняются.

Группы:
  * захват экрана и вспомогательные таймауты;
  * триггер: панель мини-игры и табличка таймера;
  * watcher: игровой таймер, панель, удержание «Спасайтесь!»;
  * сетка/зрение/лут: HSV-пороги, ROI, геометрия окон, классификация;
  * сессия: reveal/drop/opening, авто-калибровка;
  * перемешивание: волны, веса пар, уровни;
  * трекер ящиков (ESP);
  * оверлей/UI: палитра, размеры, шрифты;
  * конфиг/приложение: строковые имена и режимы;
  * main/live: петля наблюдателя и таймауты.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Захват экрана / вспомогательные таймауты
# ---------------------------------------------------------------------------
PREFERRED = 'auto'                # 'auto' | 'bettercam' | 'mss' (ставит main из config)
NO_FRAME_SWITCH_S = 2.0           # bettercam молчит дольше — переходим на mss
GA_ROOT = 2                       # GetAncestor(..., GA_ROOT)
CAPTURE_FPS_MIN = 5
CAPTURE_FPS_MAX = 240
CAPTURE_JOIN_TIMEOUT_S = 1.5
GRAB_ONCE_RETRIES = 20
GRAB_ONCE_POLL_S = 0.05
PROCESS_LIST_TIMEOUT_S = 2        # tasklist в _process_running
SCREEN_FALLBACK_W = 1920
SCREEN_FALLBACK_H = 1080

# ---------------------------------------------------------------------------
# Триггер: панель «ИГРА В ЯЩИКИ» / «MYSTERY SHUFFLE» и табличка «САЙДШОУ N»
# ---------------------------------------------------------------------------
PANEL_MIN = 0.70                  # порог строгой оценки заголовка панели
PANEL_EVERY_S = 0.25              # как часто проверять панель в IDLE/ARMED
TIMER_EVERY_S = 0.0               # 0.0 — табличку в ARMED смотрим на каждом кадре
TRIGGER_EPS = 1e-6                # допуск float при сравнении времени
PANEL_ON = 2                      # столько проверок подряд с панелью -> ARMED
PANEL_GONE_S = 8.0                # панели нет столько -> обратно в IDLE
DIGITS_MIN = 2                    # цифры видели хотя бы столько раз…
DIGITS_RECENT_S = 3.0             # …и последний раз не раньше чем столько назад
TITLE_ON = 2                      # надпись подряд столько проверок -> старт
RETRY_COOLDOWN_S = 6.0            # пауза после ложного старта перед новым стартом
PANEL_SCALES = (0.90, 0.925, 0.95, 0.975, 1.0, 1.025, 1.05, 1.075, 1.10)
TIMER_INV_SCALES = (0.975, 0.95, 0.925, 0.90)   # компенсация зума <1 вокруг центра
TRIGGER_REF_H = 810.0             # эталонная высота кадра для масштаба UI
PANEL_TPL_H = 24
PANEL_TPL_W = 115                 # «ИГРА В ЯЩИКИ» (115x24 px @ 1440x810)
PANEL_EN_TPL_W = 135              # «MYSTERY SHUFFLE» (135x24 px @ 1440x810)
PANEL_ROI_X0 = 0
PANEL_ROI_Y0 = 40
PANEL_ROI_X1 = 280
PANEL_ROI_Y1 = 260
PANEL_ROI_MIN_H = 30
PANEL_ROI_MIN_W = 120
TITLE_BAND_H = 128                # заголовок при ±10% зуме в верхних 128 строках ROI
EARLY_EXIT = 0.85                 # уверенное совпадение: остальные масштабы не проверяем
TEXT_TH = 80.0                    # «светлый текст» русского заголовка
TEXT_SPLIT = 56                   # колонка начала слова «ЯЩИКИ»
TEXT_TH_EN = 70.0                 # у английской ленты штрихи чуть тусклее
EN_SPLIT = 70                     # колонка начала слова «SHUFFLE»
TIMER_ROI_W = 128
TIMER_ROI_H = 44
TIMER_ROI_HALF_W = 64
TIMER_MAIN_V_MIN = 150            # маска основной строки таблички: V > 150
TIMER_MAIN_S_MAX = 120            # ...и S < 120
TIMER_LABEL_V_MIN = 100           # мелкая подпись: V > 100
TIMER_LABEL_S_MAX = 120           # ...и S < 120
TIMER_DARK_V_MAX = 45             # «тёмный фон» основной строки: V < 45
TIMER_FALLBACK_DARK = 0.80        # пусто и темно — пробуем обратный масштаб зума
TIMER_LABEL_ON = 0.15             # порог доли подписи для END/DIGITS
TIMER_END_EXTENT = (46, 118)      # ширина текста «Спасайтесь!» / «Escape!»
TIMER_END_DARK = 0.35
TIMER_END_GLYPHS = 6              # групп знаков у слова (у цифр 3–4)
TIMER_DIGITS_EXTENT = (20, 62)
TIMER_DIGITS_DARK = 0.45
TIMER_TITLE_LABEL_MAX = 0.04      # у TITLE верхней подписи нет
TIMER_TITLE_EXTENT = (72, 108)
TIMER_TITLE_DARK = 0.55

# ---------------------------------------------------------------------------
# Watcher: игровой цикл, панель, удержание «Спасайтесь!»
# ---------------------------------------------------------------------------
GAME_TIMER_EVERY_S = 0.2          # опрос таблички в GAME
GAME_PANEL_EVERY_S = 1.0          # опрос панели в GAME
GAME_PANEL_GONE_S = 10.0          # до показа лута панель пропала столько — отмена
END_HOLD_S = 0.30                 # «Спасайтесь!» держится столько подряд — конец игры
WATCHER_END_EPS = 1e-6
WANTS_FPS_IDLE = 4                # к/с в IDLE
WANTS_FPS_ARMED_MAX = 60          # потолок к/с в ARMED

# ---------------------------------------------------------------------------
# Сетка / зрение / лут
# ---------------------------------------------------------------------------
COLS = 6
ROWS = 4
N_SLOTS = COLS * ROWS
START_SIGNAL_MIN = 0.68           # порог шаблона «НАЧАЛИ» / «BEGIN»
START_ROI_Y0 = 130                # ROI объявления в координатах 1440x810
START_ROI_Y1 = 195
START_ROI_X0 = 600
START_ROI_X1 = 845
START_ROI_W = 245
START_ROI_H = 65
START_WHITE_S_MAX = 85            # белый текст объявления: S < 85
START_WHITE_V_MIN = 145           # ...и V > 145
START_TPL_H = 28                  # высота бинарного шаблона объявления
START_TPL_W = 131                 # ширина «НАЧАЛИ»
START_EN_TPL_W = 90               # ширина «BEGIN»
REF_W, REF_H = 1440, 810          # эталонный кадр 16:9
REF_CORNERS = [(408.0, 101.0), (1035.0, 103.0), (271.0, 440.0), (1170.0, 438.0)]
REF_ROW_SIDE = np.array([24.9, 28.8, 35.9, 47.7])
REF_ROW_STEP = np.array([125.4, 139.4, 157.2, 179.8])
GRID_ROI_MARGIN = 0.12            # запас ROI поля в долях квадрата сетки
GRID_ROI_PAD_TOP = 1.2            # добавка сверху в row_side[0]
GRID_ROI_PAD_BOTTOM = 2.0         # добавка снизу в row_side[-1]
GRID_SMALL_MIN = 8                # минимальный размер уменьшенной карты
# Маска крышки ящика: серо-розовая, малонасыщенная, средней яркости.
LID_S_MAX = 100
LID_V_MIN, LID_V_MAX = 45, 170
EVIDENCE_SIDE = 12.5              # целевой размер крышки верхнего ряда на карте улик
OCCUPANCY_HALF_FACTOR = 0.34      # полуразмер окна занятости слота в side
# Пороги цветовых масок лута (HSV).
GOLD_LO = (10, 90, 105)
GOLD_HI = (34, 255, 255)
RED_LO1 = (0, 140, 110)
RED_HI1 = (7, 255, 255)
RED_LO2 = (172, 140, 110)
RED_HI2 = (179, 255, 255)
BLUE_LO = (90, 90, 80)
BLUE_HI = (130, 255, 255)
LOOT_VISIBLE_GOLD = 0.03          # loot_visible: gold > 0.03
LOOT_VISIBLE_RED = 0.10           # ...red > 0.10
LOOT_VISIBLE_BLUE = 0.05          # ...blue > 0.05
# Окно лута у пьедестала: x = центр ± 1.3·side, y = центр − 0.6·side … + 1.8·side.
PATCH_W, PATCH_H = 64, 60
PATCH_SIDE = PATCH_W / 2.6
LOOT_WIN_X_FRAC = 1.3
LOOT_WIN_UP_FRAC = 0.6
LOOT_WIN_DOWN_FRAC = 1.8
LOOT_WIN_MIN_PX = 4
GOLD_MAX_W = 0.40                 # куча золота не шире/не выше этих долей окна
GOLD_MAX_H = 0.29
GOLD_MIN_ASPECT = 0.6             # допустимое отношение сторон кучи
GOLD_MAX_ASPECT = 2.8
GOLD_ASPECT_EPS = 1e-3
ANCHOR_TOL_X = 0.20               # допуск привязки кучи к месту мешка (доли окна)
ANCHOR_TOL_UP = 0.18
ANCHOR_TOL_DOWN = 0.26
HEART_MIN_AREA = 0.15             # сердце — компактное красное пятно, side²
HEART_MAX_AREA = 1.4
HEART_MAX_CC = 1.3
HEART_MAX_EXTENT = 2.0
OCCLUDED_CONF = 0.3               # потолок уверенности закрытого окклюдером слота
FOREIGN_BLOB_CHECKS = (
    (1.8, 0.4),    # (S >= 80, V >= 80) — яркий насыщенный цвет
    (0.6, 0.4),    # (S < 60, V >= 150) — белый
    (0.9, 0.4),    # (S < 65, 60 <= V < 170) — серый
    (1.5, 0.4),    # (S < 70, V < 100) — тёмный нейтральный (не зелёный фон)
)
FOREIGN_BRIGHT_S_MIN = 80
FOREIGN_BRIGHT_V_MIN = 80
FOREIGN_WHITE_S_MAX = 60
FOREIGN_WHITE_V_MIN = 150
FOREIGN_GREY_S_MAX = 65
FOREIGN_GREY_V_MIN = 60
FOREIGN_GREY_V_MAX = 170
FOREIGN_DARK_S_MAX = 70
FOREIGN_DARK_V_MAX = 100
FOREIGN_MIN_EXTENT = 1.0          # max(w, h) >= 1.0 side
BAG_ANCHOR_X0 = 0.6685            # положение кучи золота в окне лута: x = X0 - DX*c
BAG_ANCHOR_DX = 0.0807
BAG_ANCHOR_Y0 = 0.7067            # y = Y0 - DY*r
BAG_ANCHOR_DY = 0.1039
# LootAccumulator: накопление и классификация показа
LOOT_BIG_MIN = 0.09               # абсолютный минимум для большого мешка (доля side²)
LOOT_BIG_PROMOTE_MIN = 0.045      # порог «пограничного» золота для добора по количеству
LOOT_SAMPLE_EVERY_S = 1.0 / 6.0   # частота сэмплов показа (6 Гц)
LOOT_MAX_SAMPLES = 40
LOOT_MIN_SAMPLES = 3
LOOT_FINALIZE_MAX_STALENESS = 3   # допустимое отставание слота на finalize
SAMPLE_DUE_FACTOR = 0.98          # sample_due: SAMPLE_EVERY_S * 0.98
WINDOW_GOLD_PARTS = 5             # 5 временных отрезков показа
WINDOW_GOLD_MIN_SAMPLES = 10      # минимум сэмплов для медиан по отрезкам
WINDOW_GOLD_RANK = -2             # вторая по величине куча золота
CLEAN_MIN_SAMPLES = 3             # минимум сэмплов для оценки чистоты слота
CLEAN_DEFAULT = 0.5               # чистота по умолчанию при малом числе сэмплов
CLEAN_DIFF_MIN = 6.0              # порог отличия кадра от медианы
CLEAN_MEDIAN_FACTOR = 1.5
SUPPORT_EPS = 1e-6                # eps в support = full_gold / max(g, eps)
SCORE_FULL_WEIGHT = 0.75          # score = g * (0.75 + 0.25 * support)
SCORE_SUPPORT_WEIGHT = 0.25
SCORE_OCCLUDED_FACTOR = 0.85      # штраф score за окклюдер
NSAMP_FULL_FRAMES = 12.0          # nsamp = min(1, frames / 12)
VIS_BASE = 0.5                    # vis = 0.5 + 0.5 * clean
VIS_CLEAN = 0.5
HEART_CONF_SCALE = 0.15           # разрыв красной площади для уверенности сердца
HEART_AMB_CONF = 0.5              # потолок уверенности при нескольких кандидатах
GOLD_RATIO_FLOOR = 1e-3
GOLD_RATIO_BASE = 1.5             # ratio = |ln(g/thr)| / ln(1.5)
AGREE_LOW = 0.55                  # согласие медианы и полной медианы не совпало
BORDERLINE_CONF = 0.35            # потолок уверенности спорной границы
BIG_THRESHOLD_FLOOR = 0.01        # «нет золота» ≈ 0
BIG_THRESHOLD_GAP = 1.4           # заметный разрыв между n-м и (n+1)-м
BIG_THRESHOLD_MIN_GAP = 1.6       # минимальный разрыв для эвристики
BIG_THRESHOLD_FALLBACK = 0.6      # доля от максимума, если разрыва нет
BIG_THRESHOLD_NONE = 1e9          # порог «ничего не большой мешок»
SNAP_R_MIN = 8                    # snap_to_lid: радиус поиска
SNAP_R_FACTOR = 1.2
SNAP_MIN_PX = 5
SNAP_AREA_MIN = 0.3               # допустимая площадь крышки относительно ожидаемой
SNAP_AREA_MAX = 2.5
SNAP_DIST_FACTOR = 0.8

# ---------------------------------------------------------------------------
# Сессия: reveal / drop / opening / авто-калибровка
# ---------------------------------------------------------------------------
REVEAL_LOOT_MIN = 14              # слотов с видимым лутом, чтобы начать reveal
REVEAL_KEEP_MIN = 8               # кадр годится для замера, если лут виден хотя бы на стольких
REVEAL_ENTER_S = 0.15
REVEAL_LOST_S = 1.5               # столько без лута — reveal отменяется
REVEAL_MIN_FRAMES = 8
CRATES_FEW = 4                    # «ящиков нет»
CRATES_DROP = 12                  # столько ящиков — значит упали
DROP_SETTLE_S = 0.30              # все стоят столько — начинаем следить за волнами
DROP_ABORT_S = 1.0                # ящики пропали во время падения — отмена
OPEN_TAU_S = 0.35                 # сглаживание «слот пуст» (старая оценка, без Evidence)
OPEN_ON = 0.85                    # сглаженная пустота выше — ящик открыт
OPEN_OFF = 0.10                   # ниже — «открытый» снова стоит
OPEN_HOLD_S = 0.25                # столько держится подтверждённая пустота — ящик открыт
OPEN_CLOSE_S = 0.70               # столько открытый слот снова «стоит» — это был герой
OPEN_BACK_OCC = 0.46              # занятость/доля крышки снова высокие — слот закрыт
OPEN_BACK_L55 = 0.42
OPEN_DEEP_OCC = 0.165             # центр пуст: занятость, крышка 0.55 и 0.85
OPEN_DEEP_L55 = 0.17
OPEN_DEEP_L85 = 0.17
OPEN_REL_OCC = 0.25               # центр пуст, но по краю обломки/герой
OPEN_REL_L55 = 0.21
OPEN_REL_L85 = 0.18
OPEN_REL_SAT = 0.33
OPEN_REL_DARK = 0.35
OPEN_HERO_OCC = 0.30              # цветной герой в центре слота — пустоту не копим
OPEN_HERO_SAT = 0.36
OPEN_HERO_DARK = 0.42
OPEN_HERO_SAT2 = 0.42
OPEN_HERO_DARK2 = 0.20
OPEN_FLASH_SLOTS = 1              # столько «белых крышек»/чёрных слотов — кадр вспышки
OPEN_FLASH_OCC = 0.88
OPEN_FLASH_L55 = 0.82
OPEN_BLACK_OCC = 0.04
OPEN_BLACK_L55 = 0.05
OPEN_BLACK_MV = 12.0
OPEN_CROP_R55 = 0.55              # радиусы окон признаков открытия в side
OPEN_CROP_R85 = 0.85
OPEN_FEAT_SAT_MIN = 110           # s55: S >= 110
OPEN_FEAT_SAT_V_MIN = 70          # ...и V >= 70
OPEN_FEAT_DARK_V_MAX = 55         # d55: V <= 55
OPEN_HERO_DECAY_PER_S = 0.5       # скорость спада уверенности открытия при герое
OPEN_DT_MAX = 0.5                 # максимум dt за кадр в _update_openings
GAME_OVER_S = 1.5                 # ящиков ≤ 2 столько — игра закончилась
GAME_OVER_CRATES = 2
ALL_OPEN_MIN = 22                 # столько открытых слотов — поле исчезло
ALL_OPEN_HOLD_S = 0.5
NO_REVEAL_S = 15.0                # старт по таймеру, но лута нет столько — ложный старт
CAMERA_STILL_PX = 1.2             # сдвиг камеры между кадрами меньше — камера стоит
CAMERA_STILL_S = 0.2
CAMERA_STILL_RESP = 0.2           # минимальная корреляция phaseCorrelate
CAMERA_MOTION_W = 320             # ширина уменьшенного кадра для оценки сдвига
CAMERA_MOTION_MIN_H = 16
LOOT_EVERY_S = 0.05               # частота пересчёта loot_metrics в IDLE/REVEAL (≈20 Гц)
LOW_CONF = 0.6                    # ниже — слот помечается «?» / низкая уверенность
SESSION_EPS = 1e-9                # допуск float в таймерах сессии
SELECTION_DIGITS_MIN = 2          # цифр после TITLE для паузы «НАЧАЛИ»
SIGNAL_EVERY_S = 0.2              # опрос start_signal (5 Гц)
WATCH_EVERY_S = 0.2               # опрос в лёгкой паузе (5 Гц)
HISTORY_KEEP_S = 0.6              # сколько секунд держим историю Evidence на паузе
AUTO_LID_EVERY_S = 0.05           # опрос detect_lids в авто-режиме показа
PREVIEW_MIN_FRAMES = 3            # минимум сэмплов для предварительной разметки
PREVIEW_EVERY = 12                # как часто обновлять preview (каждый 12-й сэмпл)
# Авто-калибровка поля по фазам (calibration.py)
AUTO_PROBE_DELAY_S = 2.5          # столько от старта игры обычная сетка пробует show первой
AUTO_FAIL_LOOT = 4                # «лут виден» для фиксации провала обычной сетки
AUTO_FAIL_S = 0.5                 # столько подряд провал обычной сетки — можно калибровать
AUTO_REVEAL_MIN_SAMPLES = 6       # меньше выборок показа к падению — не доверяем разметке
AUTO_DROP_LIDS_S = 0.10           # столько подряд крышек >= CRATES_DROP — ящики упали
AUTO_DROP_LOW_S = 0.25            # столько подряд лута < AUTO_DROP_LOOT_LOW — ящики упали
AUTO_DROP_LOOT_LOW = 6
AUTO_LID_MIN_SIDE = 15.0          # широкая сторона крышки для детектора поля
AUTO_FIELD_TIMEOUT_S = 10.0       # поле не откалибровалось — откат к обычной сетке
AUTO_GRID_CHANGE_PX = 6.0         # сдвиг устойчивой сетки поля, при котором её меняем
AUTO_REFINE_WINDOW_S = 8.0        # уточняем сетку поля только до первой волны/окна
AUTO_MAX_REVEAL_LOCKS = 2         # столько замков показа без падения — и хватит
AUTO_LATE_LOCK_S = 2.5            # поле заперлось позже — ранние волны могли пройти мимо
AUTO_LATE_CONF = 0.5              # ...тогда уверенность слотов не выше этого

# ---------------------------------------------------------------------------
# Перемешивание: волны попарных обменов
# ---------------------------------------------------------------------------
S_LEVEL_START = 0.10              # уровни, которые пара обязана пройти: linspace(0.10, 0.42, 8)
S_LEVEL_STOP = 0.42
S_LEVEL_COUNT = 8
S_FINE_START = 0.02               # где реально ищем крышки: linspace(0.02, 0.50, 25)
S_FINE_STOP = 0.50
S_FINE_COUNT = 25
S_LEVELS = np.linspace(S_LEVEL_START, S_LEVEL_STOP, S_LEVEL_COUNT)
S_FINE = np.linspace(S_FINE_START, S_FINE_STOP, S_FINE_COUNT)
SPEED_60 = 0.06                   # быстрая волна: ~0.06 длины пары за кадр при 60 FPS
EMPTY_OCC = 0.35                  # occupancy ниже — слот пуст
START_EMPTY = 4                   # столько пустых слотов — волна началась
END_EMPTY = 2                     # не больше стольких пустых — волна закончилась
SHUFFLE_END_HOLD_S = 0.10         # ...и держится столько секунд (END_HOLD_S в shuffle.py)
MIN_BURST_S = 0.12
MAX_BURST_S = 3.0                 # дольше — это не перемешивание (ящики открывают)
W_ACCEPT = 0.36                   # минимальный вес пары
MIN_PAIRS = 2                     # волна без обменов не считается
W_STRONG = 0.55                   # пара принимается, даже если слот «не пустел»
W_LONELY = 0.28                   # добивание пары из двух одиноких соседей
WAVE_MIN_MARGIN = 0.0             # волна с неположительным запасом — артефакт
WAVE_MIN_QUALITY = 0.10           # ...или почти нулевым качеством
TAINT_CONF = 0.35                 # потолок уверенности слотов недостоверной волны
WAVE_PAIRS = 10                   # ожидаемое/максимальное число пар в волне (4 стоят)
DT_EMA = 0.9                      # сглаживание dt: 0.9*dt + 0.1*min(dt, DT_MAX)
DT_EMA_NEW = 0.1
DT_MAX = 0.2
BURST_LID_HALF_FACTOR = 0.30      # полуразмер окна крышки в side при разборе волны
DELTA_MAX = 0.12                  # максимум допуска по уровню s
DELTA_TOL = 0.011                 # допуск на шаг s
MIN_FPS = 5.0                     # нижняя граница fps в оценке delta
LOW_LEVELS = 2                    # два худших уровня задают вес пары
LONELY_NORM = 4.0                 # нормализация числа одиноких слотов в качестве волны
MARGIN_NORM = 0.25                # нормализация запаса margin в качестве волны
UNCERTAIN_MIN_OCC = 0.6           # слот «проседал», если minocc < 0.6
LONELY_TAINT_CONF = 0.3           # потолок уверенности одинокого слота
PAIR_CONF_BASE = 0.3              # pair_conf = 0.3 + 0.7 * clip((w - alt) / 0.2)
PAIR_CONF_SPAN = 0.7
PAIR_CONF_SCALE = 0.2
PAIRING_EPS = 1e-12               # допуск сравнения весов в best_matching

# ---------------------------------------------------------------------------
# Трекер ящиков (ESP)
# ---------------------------------------------------------------------------
CRATE_AREA_MIN_FACTOR = 0.2       # min area = 0.2 * min_side^2
CRATE_AREA_MAX_FACTOR = 4.0       # max area = 4.0 * max_side^2
CRATE_ASPECT_MIN = 0.5            # bbox width / height
CRATE_ASPECT_MAX = 2.2
CRATE_MAX_BBOX_FACTOR = 3.0       # reject long / huge background blobs
CRATE_MIN_BLOB_AREA = 4.0
CRATE_LID_S_LO = 50               # "low saturation" pixel threshold
CRATE_LID_S_MEAN_MAX = 54.0       # mean saturation of a lid blob
CRATE_LID_S_LO_FRAC_MIN = 0.28    # fraction of pixels with S < _LID_S_LO
CRATE_LID_PINK_FRAC_MIN = 0.55    # fraction with R >= G-1 and B >= G-1
CRATE_LID_FILL_MIN = 0.25         # blob area / bbox area
CRATE_SIDE_RATIO_MIN = 0.6        # detected lid side vs predicted size
CRATE_SIDE_RATIO_MAX = 1.8
CRATE_LOW_SUPPORT_POINTS = 6      # fits supported by fewer points overfit
CRATE_LOW_SUPPORT_SPREAD = 2.2
CRATE_LOW_SIDE_MIN = 0.7
CRATE_LOW_SIDE_MAX = 1.43
CRATE_MATCH_SIDE_FACTOR = 1.6     # prediction -> detection tolerance along lid side
CRATE_MATCH_MIN_PX = 30.0
CRATE_RANSAC_MIN_PX = 8.0         # RANSAC homography / reprojection gate
CRATE_RANSAC_SIDE_FACTOR = 0.35
CRATE_SCALE_MIN = 0.2             # sanity limits for fitted homography
CRATE_SCALE_MAX = 5.0
CRATE_SCALE_SPREAD_MAX = 8.0
CRATE_SIM_SIDE_LO = 0.80          # global similarity re-acquisition bounds
CRATE_SIM_SIDE_HI = 1.25
CRATE_SIM_DIST_LO = 0.80
CRATE_SIM_DIST_HI = 1.25
CRATE_SIM_SCORE_SIDE = 0.8        # inlier gate while scoring hypotheses
CRATE_SIM_SCORE_MIN_PX = 8.0
CRATE_SIM_BATCH = 128
CRATE_SIM_TOP_K = 2               # hypotheses verified with a full homography
CRATE_SIM_MAX_PAIRS = 320         # sampled compatible pair hypotheses
CRATE_SIM_COMPAT_CHUNK = 32       # slot-pair rows per compatibility block
CRATE_SIM_MIN_ACCEPTED = 6        # evidence needed for a global re-acquire
CRATE_SIM_MAX_CAND = 48           # skip search on extremely cluttered frames
CRATE_SIM_SEED = 0x0C0FFEE
CRATE_PRIMARY_COMMIT_MIN = 15     # strong tracked fit accepted as-is
CRATE_STEADY_EARLY_MIN = 10       # early commit in SETTLED/OPENING
CRATE_ROI_MARGIN_SIDE = 1.5       # steady-state detection window around slots
CRATE_ROI_MAX_FRAC = 0.85
CRATE_EARLY_MAX_STEP = 0.5        # max slot displacement for early-commit shortcut
CRATE_PRIO_STATIC = 0             # hypothesis priorities (higher wins)
CRATE_PRIO_PRIMARY = 1
CRATE_PRIO_VOTING = 2
CRATE_PRIO_SIM = 3
CRATE_MIN_VISIBLE = 4             # CrateTracker.MIN_VISIBLE

# ---------------------------------------------------------------------------
# Оверлей / UI: палитра, размеры, шрифты
# ---------------------------------------------------------------------------
COLOR_BG = '#140b1f'              # фон окна: почти чёрный фиолетовый
COLOR_PANEL = '#1c1029'           # тёмная плашка / панель
COLOR_PURPLE = '#8f5cff'          # фиолетовый контур ящика
COLOR_DIM = '#5d4a78'             # приглушённый открытый ящик
COLOR_RED = '#ff4d6d'             # сердце
COLOR_GOLD = '#f5c542'            # большой мешок «500»
COLOR_MUTED = '#9a86b8'           # подсказки / пауза
COLOR_GREEN = '#5fe3a1'           # высокая уверенность / «игра»
OVERLAY_KEY = '#010203'           # цвет-ключ прозрачности оверлея
WARN_BG = '#3b2a10'               # фон значка «?»
BADGE_WHITE = '#ffffff'
BADGE_INK = '#2a1600'
OVERLAY_CONF_TRACK = '#2a1b40'    # фон полоски уверенности под ящиком (overlay)
CONF_HIGH = 0.80                  # >= 0.80 — зелёная уверенность
CONF_BAR_H = 4.0                  # толщина полоски уверенности, px
CONF_BAR_GAP = 3.0                # отступ полоски вниз от рамки ящика, px
DEFAULT_SIDE = 30.0
MIN_HALF = 12.0
HALF_SCALE = 0.85
GLOW_PAD = 5
PILL_H = 24.0
PILL_GAP = 3.0
PILL_MIN_W = 24.0
TOP_CONTENT_FONT = 12
BOTTOM_CONTENT_FONT = 10
TOPMOST_INTERVAL = 0.5            # как часто переподнимать окно поверх игры, сек
OVERLAY_FONT = 'Segoe UI'

# ---------------------------------------------------------------------------
# Конфиг / приложение: строковые имена и режимы
# ---------------------------------------------------------------------------
APP_NAME = 'DarkCarnival'
OLD_APP_NAME = 'DarkCarnaval'     # прежнее имя папки настроек (миграция v1.2.4)
CONFIG_NAME = 'config.json'
DISPLAY_MODES = ('window', 'overlay', 'both')
DISPLAY_MODE_LABELS = {
    'window': 'окно поверх игры',
    'overlay': 'поверх Dota (ESP)',
    'both': 'оба (окно + ESP)',
}
DEFAULT_DISPLAY_MODE = 'both'
AFTER_GAME_MODES = ('wait', 'exit', 'menu')
DEFAULT_AFTER_GAME = 'wait'

# ---------------------------------------------------------------------------
# main / live: петля наблюдателя и таймауты
# ---------------------------------------------------------------------------
TRACKER_MIN_INTERVAL_S = 1.0 / 30.0   # не чаще ~30 обновлений трекера в секунду
VK_F8 = 0x77
VK_ESCAPE = 0x1B
FOCUS_FULL_CHECK_S = 0.5          # полный поиск окна Dota — 2 раза в секунду
CAPTURE_RETRY_S = 1.0             # пауза перед пересозданием умершего захвата
LIVE_RESUME_PAUSE_S = 1.0         # пауза перед авто-возвратом в ожидание (wait)
LIVE_EPS = 1e-9                   # допуск float в троттлинге трекера
LIVE_INACTIVE_FPS = 4             # к/с, когда Dota не в фокусе
LIVE_INACTIVE_SLEEP_S = 0.02
LIVE_IDLE_SLEEP_S = 0.02          # сон цикла в IDLE при отсутствии нового кадра
LIVE_ACTIVE_SLEEP_S = 0.002       # сон цикла в ARMED/GAME
LIVE_JOIN_TIMEOUT_S = 2.0         # join потока декодера в LiveRunner.stop
LIVE_FPS_WINDOW_S = 1.0           # окно подсчёта фактического FPS
F8_REPEAT_GUARD_S = 0.5           # защита от повторной обработки того же F8
LOOP_HEARTBEAT_STALE_S = 0.25     # свежесть heartbeat цикла для inputlock
GRID_POS_MARGIN_PX = 10           # зазор при размещении схемы справа от окна
GRID_POS_TOP_PX = 60              # смещение схемы вниз при размещении справа
GRID_POS_SIDE_MARGIN_PX = 12      # отступ схемы от правого края окна
GRID_POS_FRAC_Y = 0.68            # положение схемы под полем ящиков (доля высоты)

# ---------------------------------------------------------------------------
# Калибровка (calibration.py): гейты валидности решётки
# ---------------------------------------------------------------------------
CALIB_GRID_MIN_W_FRAC = 0.17      # минимальная ширина решётки в долях кадра
CALIB_GRID_MIN_H_FRAC = 0.08      # минимальная высота решётки в долях кадра
CALIB_GRID_LO_FRAC = -0.35        # допустимый выход решётки за левый/верхний край кадра
CALIB_GRID_HI_FRAC = 1.35         # ...и за правый/нижний край кадра
