"""Фоновый запуск: боковая панель «ИГРА В ЯЩИКИ» / «MYSTERY SHUFFLE» и табличка таймера «САЙДШОУ N».

Только пиксели экрана. Координаты интерфейса Dota считаются от высоты кадра
(интерфейс масштабируется по высоте): панель привязана к левому краю,
табличка таймера — к центру сверху. Эталон — кадр 1440x810.

Панель мини-игры распознаётся в русском («ИГРА В ЯЩИКИ») и английском
(«MYSTERY SHUFFLE») интерфейсе: раскладка ленты и шрифт те же, отличается текст.

Состояния таблички таймера:
  DIGITS — маленькая подпись «SIDESHOW N» сверху + крупные цифры (0:20, 0:45 …);
  TITLE  — только крупная надпись «SIDESHOW N», подписи сверху нет:
           обратный отсчёт закончился, сейчас покажут лут;
  END    — подпись «SIDESHOW N» + широкая надпись «Спасайтесь!» / «Escape!»:
           мини-игра закончилась (наблюдение сворачивается, ждём следующую мини-игру);
  OTHER  — не распознано.
Номер раунда не важен: сравниваем только раскладку текста, не буквы.
"""
from __future__ import annotations

import base64
import zlib

import cv2
import numpy as np

from .constants import (
    DIGITS_MIN, DIGITS_RECENT_S, EARLY_EXIT, EN_SPLIT, PANEL_EN_TPL_W,
    PANEL_EVERY_S, PANEL_GONE_S, PANEL_MIN, PANEL_ON, PANEL_ROI_MIN_H,
    PANEL_ROI_MIN_W, PANEL_ROI_X0, PANEL_ROI_X1, PANEL_ROI_Y0, PANEL_ROI_Y1,
    PANEL_SCALES, PANEL_TPL_H, PANEL_TPL_W, RETRY_COOLDOWN_S, TEXT_SPLIT,
    TEXT_TH, TEXT_TH_EN, TIMER_DARK_V_MAX, TIMER_DIGITS_DARK,
    TIMER_DIGITS_EXTENT, TIMER_END_DARK, TIMER_END_EXTENT, TIMER_END_GLYPHS,
    TIMER_EVERY_S, TIMER_FALLBACK_DARK, TIMER_INV_SCALES, TIMER_LABEL_ON,
    TIMER_LABEL_S_MAX, TIMER_LABEL_V_MIN, TIMER_MAIN_S_MAX, TIMER_MAIN_V_MIN,
    TIMER_ROI_H, TIMER_ROI_HALF_W, TIMER_ROI_W, TIMER_TITLE_DARK,
    TIMER_TITLE_EXTENT, TIMER_TITLE_LABEL_MAX, TITLE_BAND_H, TITLE_ON,
    TRIGGER_EPS, TRIGGER_REF_H,
)

DIGITS, TITLE, END, OTHER = 'digits', 'title', 'end', 'other'

# Серый фрагмент заголовка «ИГРА В ЯЩИКИ» (115x24 px на кадре 1440x810).
_PANEL_TPL = np.frombuffer(zlib.decompress(base64.b64decode(
    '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'
)), dtype=np.uint8).reshape(PANEL_TPL_H, PANEL_TPL_W).astype(np.float32)
# Шаблоны заголовка на масштабах 0.90..1.10 (шаг 0.025): цифровой зум/масштаб HUD
# ±10% больше не роняет обнаружение панели. Ресайз делается один раз при импорте;
# порядок — от 1.0 к краям, чтобы обычный кадр подтверждался одним сравнением.
_PANEL_SCALES = PANEL_SCALES
_SCALE_ORDER = sorted(_PANEL_SCALES, key=lambda sc: (abs(sc - 1.0), sc))


def _scaled_templates(tpl):
    return {sc: cv2.resize(tpl, None, fx=sc, fy=sc,
                           interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
            for sc in _SCALE_ORDER}


_TPL_SCALES = _scaled_templates(_PANEL_TPL)
# Серый фрагмент английского заголовка «MYSTERY SHUFFLE» (135x24 px на кадре 1440x810:
# x 45..179, y 58..81 в ROI 280x220; текст в строках 6..15, как у русского эталона).
_PANEL_EN_TPL = np.frombuffer(zlib.decompress(base64.b64decode(
    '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'
)), dtype=np.uint8).reshape(PANEL_TPL_H, PANEL_EN_TPL_W).astype(np.float32)
_EN_TPL_SCALES = _scaled_templates(_PANEL_EN_TPL)
# PANEL_MIN импортирован из constants.py (порог строгой оценки заголовка).
_TITLE_BAND_H = TITLE_BAND_H   # заголовок при ±10% зуме остаётся в верхних 128 строках ROI
_EARLY_EXIT = EARLY_EXIT       # уверенное совпадение: остальные масштабы можно не проверять
_TEXT_TH = TEXT_TH             # «светлый текст»: фон ленты < 62, штрихи букв > 100
_TEXT_SPLIT = TEXT_SPLIT       # с этой колонки эталона начинается слово «ЯЩИКИ»
_TEXT_TH_EN = TEXT_TH_EN       # у английской ленты штрихи чуть тусклее
_EN_SPLIT = EN_SPLIT           # с этой колонки английского эталона начинается слово «SHUFFLE»


def _scale(frame):
    return frame.shape[0] / TRIGGER_REF_H


def _dice(a, b) -> float:
    """Коэффициент Сёренсена–Дайса для двух булевых масок."""
    s = int(a.sum()) + int(b.sum())
    if not s:
        return 0.0
    return 2.0 * float(np.logical_and(a, b).sum()) / s


def _roi_gray(frame):
    """Левый верхний угол кадра (ROI 280x220 в координатах 1440x810), серый float32."""
    s = _scale(frame)
    roi = frame[int(PANEL_ROI_Y0 * s):int(PANEL_ROI_Y1 * s), PANEL_ROI_X0:int(PANEL_ROI_X1 * s)]
    if roi.shape[0] < PANEL_ROI_MIN_H or roi.shape[1] < PANEL_ROI_MIN_W:
        return None
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (PANEL_ROI_X1 - PANEL_ROI_X0, PANEL_ROI_Y1 - PANEL_ROI_Y0),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def _strict_score(gb, t, loc, th, parts, corr) -> float:
    """Минимум из корреляции и Dice масок светлого текста целиком и по частям."""
    x, y = loc
    h, w = t.shape
    a = t > th
    b = gb[y:y + h, x:x + w] > th
    scores = [corr, _dice(a, b)]
    for x0, x1 in parts:
        scores.append(_dice(a[:, x0:x1], b[:, x0:x1]))
    return min(scores)


def _title_score(g, scales, th, parts) -> float:
    """Строгая оценка заголовка по серому ROI 280x220.

    Серым шаблоном (TM_CCOEFF_NORMED, масштабы 0.90..1.10 с шагом 0.025) ищем
    заголовок в верхней полосе ROI; для каждого масштаба, прошедшего порог по
    корреляции, сравниваем двоичные маски светлого текста целиком и отдельно по
    частям parts (слова заголовка). Возвращает лучшую строгую оценку; при
    уверенном совпадении (>= _EARLY_EXIT) выходит сразу.
    """
    gb = g[:_TITLE_BAND_H]
    best, best_t, best_loc, best_strict = -1.0, None, None, -1.0
    for t in scales.values():
        r = cv2.matchTemplate(gb, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        mx = float(mx)
        if mx > best:
            best, best_t, best_loc = mx, t, loc
        if mx < PANEL_MIN:
            continue
        strict = _strict_score(gb, t, loc, th, parts, mx)
        if strict >= _EARLY_EXIT:
            return strict
        if strict > best_strict:
            best_strict = strict
    if best_strict >= 0.0:
        return best_strict
    if best_t is None:
        return best
    return _strict_score(gb, best_t, best_loc, th, parts, best)


def panel_score(frame) -> float:
    """Строгая оценка заголовка панели мини-игры в левой верхней части кадра.

    Понимает русскую панель «ИГРА В ЯЩИКИ» и английскую «MYSTERY SHUFFLE» (та же
    лента и шрифт) при масштабе HUD/зуме 0.90..1.10. Серый шаблон находит место
    заголовка, затем двоичные маски светлого текста сравниваются целиком и по
    словам: у русского заголовка отдельно проверяется «ЯЩИКИ», у английского —
    оба слова «MYSTERY» и «SHUFFLE». Чужие заголовки с тем же началом/одним
    словом отсекаются низким Dice. Возвращает лучшую из строгих оценок;
    >= PANEL_MIN — панель подтверждена.
    """
    g = _roi_gray(frame)
    if g is None:
        return 0.0
    ru = _title_score(g, _TPL_SCALES, _TEXT_TH, ((_TEXT_SPLIT, None),))
    if ru >= PANEL_MIN:
        return ru
    en = _title_score(g, _EN_TPL_SCALES, _TEXT_TH_EN, ((0, _EN_SPLIT), (_EN_SPLIT, None)))
    return max(ru, en)


def panel_visible(frame) -> bool:
    """True, если заголовок панели мини-игры подтверждён (оценка >= PANEL_MIN)."""
    return panel_score(frame) >= PANEL_MIN


_TIMER_INV_SCALES = TIMER_INV_SCALES  # компенсация зума <1 вокруг центра кадра


def _timer_features_roi(roi):
    """Признаки таблички по ROI 128x44 (BGR): подпись, ширина, фон, группы знаков."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = (hsv[:, :, 2] > TIMER_MAIN_V_MIN) & (hsv[:, :, 1] < TIMER_MAIN_S_MAX)
    # мелкая подпись тонкая: после масштабирования тускнеет, порог ниже
    label = float(((hsv[2:12, 40:88, 2] > TIMER_LABEL_V_MIN) & (hsv[2:12, 40:88, 1] < TIMER_LABEL_S_MAX)).mean())
    cols_on = m[14:39, 10:118].sum(0) >= 2
    cols = np.flatnonzero(cols_on)
    extent = int(cols[-1] - cols[0]) if len(cols) else 0
    # цифры «0:45» дают 3–4 группы знаков, слова «Escape!» — 6–7, «Спасайтесь!» — 11
    glyphs = int(cols_on[0] + (cols_on[1:] & ~cols_on[:-1]).sum()) if cols_on.size else 0
    dark = float((hsv[14:39, 22:106, 2] < TIMER_DARK_V_MAX).mean())
    return label, extent, dark, glyphs


def _timer_scaled_roi(frame, zoom):
    """ROI таблички 128x44 с компенсацией цифрового зума zoom вокруг центра кадра.

    При зуме <1 (например 0.95) верхняя табличка съезжает вниз и уменьшается;
    обратное преобразование возвращает её в канонические координаты 128x44.
    """
    h, w = frame.shape[:2]
    s = _scale(frame)
    x0, x1 = int(round(w / 2 - TIMER_ROI_HALF_W * s)), int(round(w / 2 + TIMER_ROI_HALF_W * s))
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = 0, max(1, int(round(TIMER_ROI_H * s)))
    sx = max(1, x1 - x0) / TIMER_ROI_W
    sy = max(1, y1 - y0) / TIMER_ROI_H
    cx, cy = w / 2.0, h / 2.0
    m = np.float32([
        [zoom * sx, 0.0, cx + zoom * (x0 + 0.5 * sx - 0.5 - cx)],
        [0.0, zoom * sy, cy + zoom * (y0 + 0.5 * sy - 0.5 - cy)],
    ])
    return cv2.warpAffine(frame, m, (TIMER_ROI_W, TIMER_ROI_H),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _timer_state_of(label, extent, dark, glyphs) -> str:
    # Подпись «SIDESHOW N» + «Спасайтесь!» / «Escape!» — мини-игра закончилась.
    # Английское «Escape!» уже русского «Спасайтесь!» (ширина ~53), поэтому его
    # отличаем от цифр по числу групп знаков: у цифр 3–4, у слова 6–7.
    # Белый курсор мыши поверх цифр «0:40» даёт лишнюю группу знаков (5) и
    # ширину 62–75 — это НЕ конец игры, поэтому порог glyphs >= 6.
    if (label >= TIMER_LABEL_ON and TIMER_END_EXTENT[0] <= extent <= TIMER_END_EXTENT[1]
            and dark >= TIMER_END_DARK and glyphs >= TIMER_END_GLYPHS):
        return END
    if (label >= TIMER_LABEL_ON and TIMER_DIGITS_EXTENT[0] <= extent <= TIMER_DIGITS_EXTENT[1]
            and dark >= TIMER_DIGITS_DARK):
        return DIGITS
    if (label <= TIMER_TITLE_LABEL_MAX and TIMER_TITLE_EXTENT[0] <= extent <= TIMER_TITLE_EXTENT[1]
            and dark >= TIMER_TITLE_DARK):
        return TITLE
    return OTHER


def timer_features(frame):
    """(доля подписи сверху, ширина текста в основной строке px@810, доля тёмного
    фона, число раздельных групп знаков в основной строке)."""
    h, w = frame.shape[:2]
    s = _scale(frame)
    x0, x1 = int(round(w / 2 - TIMER_ROI_HALF_W * s)), int(round(w / 2 + TIMER_ROI_HALF_W * s))
    roi = frame[0:max(1, int(round(TIMER_ROI_H * s))), max(0, x0):min(w, x1)]
    if roi.size == 0:
        return 0.0, 0, 0.0, 0
    roi = cv2.resize(roi, (TIMER_ROI_W, TIMER_ROI_H), interpolation=cv2.INTER_AREA)
    feat = _timer_features_roi(roi)
    if _timer_state_of(*feat) != OTHER:
        return feat
    # Если в обычном окне пусто и темно, а верхняя табличка сдвинута/уменьшена
    # цифровым зумом (0.90..1.0), пробуем выровнять ROI обратным масштабом.
    if feat[0] == 0.0 and feat[1] == 0 and feat[3] == 0 and feat[2] >= TIMER_FALLBACK_DARK:
        for zoom in _TIMER_INV_SCALES:
            cand = _timer_features_roi(_timer_scaled_roi(frame, zoom))
            if _timer_state_of(*cand) != OTHER:
                return cand
    return feat


def timer_state(frame) -> str:
    """Состояние таблички таймера: DIGITS | TITLE | END | OTHER."""
    return _timer_state_of(*timer_features(frame))


# ----------------------------------------------------------------------
IDLE, ARMED, GAME = 'idle', 'armed', 'game'
STAGE_RU = {IDLE: 'ожидание мини-игры', ARMED: 'мини-игра найдена — жду начала', GAME: 'игра идёт'}
# Пауза после ложного старта перед правом на новый старт (сек); RETRY_COOLDOWN_S из constants.


class GameTrigger:
    """IDLE → (подтверждённая панель «ИГРА В ЯЩИКИ» / «MYSTERY SHUFFLE») → ARMED → старт.

    Старт — когда на одном и том же кадре подтверждена панель мини-игры
    и табличка показывает TITLE (цепочка из TITLE_ON кадров). Цифры обратного
    отсчёта перед TITLE не требуются: при раннем старте (игроки встали на кнопки)
    отсчёт может мелькнуть <0.2 с или не появиться вовсе.

    update() вызывается с любым шагом; сам решает, что проверять:
      IDLE  — панель раз в PANEL_EVERY_S (4 к/с в живом режиме → ARM за ~0.25–0.5 с);
      ARMED — панель раз в PANEL_EVERY_S, табличку таймера на каждом кадре
              (до 60 к/с: короткий TITLE в 2 кадра при 60 к/с = 33 мс успевает
              дать TITLE_ON=2 подряд).
    Возвращает 'armed' | 'idle' | 'start' | None.

    После сброса с need_fresh=True (ложный старт/панель пропала) в ARMED
    старт не срабатывает на том же залипшем TITLE: нужно сначала увидеть
    не-TITLE табличку (DIGITS/OTHER/END) или пропажу панели, а также переждать
    cooldown (retry_cooldown секунд от now).
    """

    PANEL_EVERY_S = PANEL_EVERY_S
    # 0.0 — в ARMED проверять табличку на каждом обработанном кадре. При 60 к/с
    # (ARMED fps = min(game_fps, 60)) это позволяет поймать TITLE длиной 2 кадра
    # (33 мс) двумя проверками подряд; прежние 0.06 с на 60 к/с опрашивали лишь
    # каждый ~4-й кадр (TITLE в 2–3 кадра проскакивал между опросами).
    TIMER_EVERY_S = TIMER_EVERY_S
    _EPS = TRIGGER_EPS      # допуск на погрешность float при сравнении времени
    PANEL_ON = PANEL_ON     # столько проверок подряд с панелью → ARMED
    PANEL_GONE_S = PANEL_GONE_S   # панели нет столько → обратно в IDLE
    DIGITS_MIN = DIGITS_MIN        # цифры видели хотя бы столько раз…
    DIGITS_RECENT_S = DIGITS_RECENT_S  # …и последний раз не раньше чем столько назад
    TITLE_ON = TITLE_ON            # надпись подряд столько проверок → старт

    def __init__(self):
        self.reset()

    def reset(self, retry_cooldown=0.0, now=None, need_fresh=False):
        """Сброс в IDLE.

        retry_cooldown/now — до какого времени (now + retry_cooldown) старт
        запрещён; need_fresh — требовать смены таблички/пропажи панели перед
        следующим стартом (чтобы не перезапускаться на том же залипшем TITLE).
        Обычный сброс (после нормального конца игры) — без ограничений.
        """
        self.stage = IDLE
        self._panel_at = -1e9
        self._timer_at = -1e9
        self._panel_hits = 0
        self._panel_seen_t = None
        self._digits_n = 0
        self._digits_t = -1e9
        self._title_n = 0
        self.timer = OTHER
        self.panel = False
        self._need_fresh = bool(need_fresh)
        self._cooldown_until = (-1e9 if not retry_cooldown or now is None
                                else float(now) + float(retry_cooldown))
        self._last_t = float(now) if now is not None else -1e9

    @property
    def retry_cooldown_left(self):
        """Оставшееся время cooldown (для диагностики/логов)."""
        return max(0.0, self._cooldown_until - self._last_t)

    def due(self, t) -> bool:
        """Нужен ли этот кадр (чтобы не тратить процессор в простое)."""
        if t - self._panel_at >= self.PANEL_EVERY_S - self._EPS:
            return True
        return self.stage == ARMED and t - self._timer_at >= self.TIMER_EVERY_S - self._EPS

    def update(self, frame, t):
        """Обработать кадр в момент t; вернуть 'armed' | 'idle' | 'start' | None."""
        ev = None
        self._last_t = t
        panel_checked = False           # self.panel снят с этого же кадра
        if t - self._panel_at >= self.PANEL_EVERY_S - self._EPS:
            panel_checked = True
            self._panel_at = t
            self.panel = panel_visible(frame)
            if self.panel:
                self._panel_seen_t = t
                self._panel_hits += 1
            else:
                self._panel_hits = 0
                self._title_n = 0
                # Панель пропала/отсутствует — это уже не тот же залипший экран.
                self._need_fresh = False
            if self.stage == IDLE and self._panel_hits >= self.PANEL_ON:
                self.stage = ARMED
                self._digits_n = self._title_n = 0
                self._digits_t = -1e9
                ev = 'armed'
            elif (self.stage == ARMED and self._panel_seen_t is not None
                  and t - self._panel_seen_t >= self.PANEL_GONE_S):
                self.stage = IDLE
                return 'idle'
        if self.stage == ARMED and t - self._timer_at >= self.TIMER_EVERY_S - self._EPS:
            self._timer_at = t
            st = timer_state(frame)
            self.timer = st
            if st != TITLE:
                # DIGITS/OTHER/END: табличка сменилась — это не тот же залипший
                # TITLE, с которого сорвался ложный старт.
                self._need_fresh = False
            if st == DIGITS:
                self._digits_n += 1
                self._digits_t = t
                self._title_n = 0
            elif st == TITLE:
                # Панель мини-игры на этом же кадре. Цифры обратного отсчёта
                # НЕ обязательны: игроки могут запустить мини-игру раньше (став на
                # кнопки), тогда отсчёт мелькает <0.2 с или не показывается вовсе.
                if not panel_checked:
                    panel_checked = True
                    self.panel = panel_visible(frame)
                    if self.panel:
                        self._panel_seen_t = t
                if self.panel:
                    self._title_n += 1
                    if (self._title_n >= self.TITLE_ON and not self._need_fresh
                            and t - self._cooldown_until >= -self._EPS):
                        self.stage = GAME
                        return 'start'
                else:
                    self._title_n = 0
                    self._need_fresh = False
            else:
                # END («Спасайтесь!» / «Escape!») и OTHER не запускают игру; TITLE после них
                # может быть началом следующей мини-игры (в т.ч. без отсчёта).
                self._title_n = 0
                self._digits_n = 0
                self._digits_t = -1e9
        return ev
