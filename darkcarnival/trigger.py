"""Фоновый запуск: боковая панель «ИГРА В ЯЩИКИ» и табличка таймера «САЙДШОУ N».

Только пиксели экрана. Координаты интерфейса Dota считаются от высоты кадра
(интерфейс масштабируется по высоте): панель привязана к левому краю,
табличка таймера — к центру сверху. Эталон — кадр 1440x810.

Состояния таблички таймера:
  DIGITS — маленькая подпись «САЙДШОУ N» сверху + крупные цифры (0:20, 0:45 …);
  TITLE  — только крупная надпись «САЙДШОУ N», подписи сверху нет:
           обратный отсчёт закончился, сейчас покажут лут;
  END    — подпись «САЙДШОУ N» + широкая надпись «Спасайтесь!»: мини-игра
           закончилась (наблюдение сворачивается, ждём следующую мини-игру);
  OTHER  — не распознано.
Номер раунда не важен: сравниваем только раскладку текста, не буквы.
"""
from __future__ import annotations

import base64
import zlib

import cv2
import numpy as np

DIGITS, TITLE, END, OTHER = 'digits', 'title', 'end', 'other'

# Серый фрагмент заголовка «ИГРА В ЯЩИКИ» (115x24 px на кадре 1440x810).
_PANEL_TPL = np.frombuffer(zlib.decompress(base64.b64decode(
    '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'
)), dtype=np.uint8).reshape(24, 115).astype(np.float32)
_TPL_SCALES = {sc: cv2.resize(_PANEL_TPL, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
               for sc in (0.88, 1.0, 1.12)}
PANEL_MIN = 0.70          # порог строгой оценки заголовка (чужие заголовки и фон ≤ 0.62)
_TEXT_TH = 80.0           # «светлый текст»: фон ленты < 62, штрихи букв > 100
_TEXT_SPLIT = 56          # с этой колонки эталона начинается слово «ЯЩИКИ» (после «ИГРА В»)


def _scale(frame):
    return frame.shape[0] / 810.0


def _dice(a, b) -> float:
    """Коэффициент Сёренсена–Дайса для двух булевых масок."""
    s = int(a.sum()) + int(b.sum())
    if not s:
        return 0.0
    return 2.0 * float(np.logical_and(a, b).sum()) / s


def panel_score(frame) -> float:
    """Строгая оценка заголовка «ИГРА В ЯЩИКИ» в левой верхней части кадра.

    Серым шаблоном (TM_CCOEFF_NORMED, масштабы 0.88/1.0/1.12) находим лучшее место,
    затем сравниваем двоичные маски светлого текста в этом месте: целиком и отдельно
    слово «ЯЩИКИ». Чужие заголовки с тем же началом «ИГРА В» дают низкое совпадение
    слова «ЯЩИКИ» и отсекаются. Возвращает минимум из трёх оценок (корреляция,
    совпадение всего заголовка, совпадение «ЯЩИКИ»); >= PANEL_MIN — панель подтверждена.
    """
    s = _scale(frame)
    roi = frame[int(40 * s):int(260 * s), 0:int(280 * s)]
    if roi.shape[0] < 30 or roi.shape[1] < 120:
        return 0.0
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (280, 220), interpolation=cv2.INTER_AREA).astype(np.float32)
    best, best_t, best_loc = -1.0, None, None
    for t in _TPL_SCALES.values():
        r = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx > best:
            best, best_t, best_loc = float(mx), t, loc
    if best < PANEL_MIN or best_t is None:
        return best
    x, y = best_loc
    h, w = best_t.shape
    a = best_t > _TEXT_TH
    b = g[y:y + h, x:x + w] > _TEXT_TH
    whole = _dice(a, b)
    word = _dice(a[:, _TEXT_SPLIT:], b[:, _TEXT_SPLIT:])
    return min(best, whole, word)


def panel_visible(frame) -> bool:
    return panel_score(frame) >= PANEL_MIN


def timer_features(frame):
    """(доля подписи сверху, ширина текста в основной строке px@810, доля тёмного фона)."""
    h, w = frame.shape[:2]
    s = _scale(frame)
    x0, x1 = int(round(w / 2 - 64 * s)), int(round(w / 2 + 64 * s))
    roi = frame[0:max(1, int(round(44 * s))), max(0, x0):min(w, x1)]
    if roi.size == 0:
        return 0.0, 0, 0.0
    roi = cv2.resize(roi, (128, 44), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m = (hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 120)
    # мелкая подпись тонкая: после масштабирования тускнеет, порог ниже
    label = float(((hsv[2:12, 40:88, 2] > 100) & (hsv[2:12, 40:88, 1] < 120)).mean())
    cols = np.flatnonzero(m[14:39, 10:118].sum(0) >= 2)
    extent = int(cols[-1] - cols[0]) if len(cols) else 0
    dark = float((hsv[14:39, 22:106, 2] < 45).mean())
    return label, extent, dark


def timer_state(frame) -> str:
    label, extent, dark = timer_features(frame)
    if label >= 0.15 and 20 <= extent <= 62 and dark >= 0.45:
        return DIGITS
    if label <= 0.04 and 72 <= extent <= 108 and dark >= 0.55:
        return TITLE
    # «САЙДШОУ N» + широкая надпись «Спасайтесь!» — мини-игра закончилась.
    if label >= 0.15 and 66 <= extent <= 118 and dark >= 0.35:
        return END
    return OTHER


# ----------------------------------------------------------------------
IDLE, ARMED, GAME = 'idle', 'armed', 'game'
STAGE_RU = {IDLE: 'ожидание мини-игры', ARMED: 'мини-игра найдена — жду начала', GAME: 'игра идёт'}


class GameTrigger:
    """IDLE → (подтверждённая панель «ИГРА В ЯЩИКИ») → ARMED → старт.

    Старт — когда на одном и том же кадре подтверждена панель «ИГРА В ЯЩИКИ»
    и табличка показывает TITLE (цепочка из TITLE_ON кадров). Цифры обратного
    отсчёта перед TITLE не требуются: при раннем старте (игроки встали на кнопки)
    отсчёт может мелькнуть <0.2 с или не появиться вовсе.

    update() вызывается с любым шагом; сам решает, что проверять:
      IDLE  — панель раз в PANEL_EVERY_S;
      ARMED — панель раз в PANEL_EVERY_S, табличку таймера каждые TIMER_EVERY_S.
    Возвращает 'armed' | 'idle' | 'start' | None.
    """

    PANEL_EVERY_S = 0.5
    TIMER_EVERY_S = 0.1
    PANEL_ON = 2            # столько проверок подряд с панелью → ARMED
    PANEL_GONE_S = 8.0      # панели нет столько → обратно в IDLE
    DIGITS_MIN = 2          # цифры видели хотя бы столько раз…
    DIGITS_RECENT_S = 3.0   # …и последний раз не раньше чем столько назад
    TITLE_ON = 2            # надпись подряд столько проверок → старт

    def __init__(self):
        self.reset()

    def reset(self):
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

    def due(self, t) -> bool:
        """Нужен ли этот кадр (чтобы не тратить процессор в простое)."""
        if t - self._panel_at >= self.PANEL_EVERY_S:
            return True
        return self.stage == ARMED and t - self._timer_at >= self.TIMER_EVERY_S

    def update(self, frame, t):
        ev = None
        panel_checked = False           # self.panel снят с этого же кадра
        if t - self._panel_at >= self.PANEL_EVERY_S:
            panel_checked = True
            self._panel_at = t
            self.panel = panel_visible(frame)
            if self.panel:
                self._panel_seen_t = t
                self._panel_hits += 1
            else:
                self._panel_hits = 0
            if self.stage == IDLE and self._panel_hits >= self.PANEL_ON:
                self.stage = ARMED
                self._digits_n = self._title_n = 0
                self._digits_t = -1e9
                ev = 'armed'
            elif (self.stage == ARMED and self._panel_seen_t is not None
                  and t - self._panel_seen_t >= self.PANEL_GONE_S):
                self.stage = IDLE
                return 'idle'
        if self.stage == ARMED and t - self._timer_at >= self.TIMER_EVERY_S:
            self._timer_at = t
            st = timer_state(frame)
            self.timer = st
            if st == DIGITS:
                self._digits_n += 1
                self._digits_t = t
                self._title_n = 0
            elif st == TITLE:
                # Панель «ИГРА В ЯЩИКИ» на этом же кадре. Цифры обратного отсчёта
                # НЕ обязательны: игроки могут запустить мини-игру раньше (став на
                # кнопки), тогда отсчёт мелькает <0.2 с или не показывается вовсе.
                if not panel_checked:
                    panel_checked = True
                    self.panel = panel_visible(frame)
                    if self.panel:
                        self._panel_seen_t = t
                if self.panel:
                    self._title_n += 1
                    if self._title_n >= self.TITLE_ON:
                        self.stage = GAME
                        return 'start'
                else:
                    self._title_n = 0
            else:
                # END («Спасайтесь!») и OTHER не запускают игру; TITLE после них
                # может быть началом следующей мини-игры (в т.ч. без отсчёта).
                self._title_n = 0
                self._digits_n = 0
                self._digits_t = -1e9
        return ev
