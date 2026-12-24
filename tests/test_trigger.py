"""Фоновый старт без видео: кусочки кадров из записей вклеены в пустой кадр."""
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from darkcarnival import trigger
from darkcarnival.trigger import GameTrigger, DIGITS, TITLE, END, OTHER

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')


def _img(name):
    im = cv2.imread(os.path.join(FIX, name))
    assert im is not None, name
    return im


def frame(panel=True, timer='timer_digits', size=None):
    f = np.full((810, 1440, 3), 18, np.uint8)
    if isinstance(panel, np.ndarray):
        f[40:260, 0:280] = panel
    elif isinstance(panel, str):
        f[40:260, 0:280] = _img(panel)
    else:
        f[40:260, 0:280] = _img('panel_tl.jpg' if panel else 'no_panel.jpg')
    if timer:
        f[0:44, 656:784] = _img(timer + '.png')
    if size:
        f = cv2.resize(f, size, interpolation=cv2.INTER_AREA if size[0] < 1440 else cv2.INTER_LINEAR)
    return f


def zoomed(f, zoom, anchor='roi'):
    """Масштаб HUD/цифровой зум: контент ROI 280x220 вокруг центра ROI (anchor='roi')
    или вокруг центра кадра (anchor='frame', как цифровой зум в tools/augment.py)."""
    if zoom == 1.0:
        return f
    cx, cy = (140.0, 150.0) if anchor == 'roi' else (720.0, 405.0)
    m = np.float32([[zoom, 0, cx * (1 - zoom)], [0, zoom, cy * (1 - zoom)]])
    fill = tuple(int(v) for v in np.clip(np.rint(f.reshape(-1, 3).mean(0)), 0, 255))
    return cv2.warpAffine(
        f, m, (f.shape[1], f.shape[0]),
        flags=cv2.INTER_LINEAR if zoom > 1 else cv2.INTER_AREA,
        borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def noisy_720p_frame(panel_name, timer='timer_digits'):
    """Как стресс-клип demos/augmented/ref2_noisy_720p.mp4: zoom 0.95 вокруг центра
    кадра, шум σ6, яркость −18 и уменьшение 1440x810 → 1280x720."""
    base = frame(panel_name, timer)
    h, w = base.shape[:2]
    zoom = 0.95
    nw, nh = int(round(w * zoom)), int(round(h * zoom))
    resized = cv2.resize(base, (nw, nh), interpolation=cv2.INTER_AREA)
    fill = np.rint(base.reshape(-1, 3).mean(0)).astype(np.uint8)
    canvas = np.empty_like(base)
    canvas[:] = fill
    dx0, dy0 = (w - nw) // 2, (h - nh) // 2
    canvas[dy0:dy0 + nh, dx0:dx0 + nw] = resized
    rng = np.random.default_rng(303)
    noisy = (canvas.astype(np.float32)
             + rng.standard_normal(canvas.shape, dtype=np.float32) * np.float32(6.0) - 18.0)
    noisy = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    return cv2.resize(noisy, (1280, 720), interpolation=cv2.INTER_AREA)


_ZOOM_FACTORS = (0.92, 0.95, 0.97, 1.05, 1.08, 1.10)
_ZOOM_ACCEPT = (0.90,) + _ZOOM_FACTORS


# Заголовок «ИГРА В ЯЩИКИ» в ROI 280x220 (кадр 1440x810): эталон 115x24 в точке (55, 58);
# слово «ЯЩИКИ» начинается с колонки 56 эталона.
_TITLE_X, _TITLE_Y = 55, 58
_WORD_X = _TITLE_X + 56


def _ribbon_bg(panel):
    """Цвет тёмной ленты под заголовком (без светлых букв)."""
    return tuple(int(v) for v in np.median(panel[84:96, 100:180].reshape(-1, 3), axis=0))


def panel_without_title_word():
    """Панель «ИГРА В ...»: слово «ЯЩИКИ» затёрто цветом ленты."""
    p = _img('panel_tl.jpg').copy()
    p[_TITLE_Y + 5:_TITLE_Y + 23, _WORD_X - 1:_TITLE_X + 115] = _ribbon_bg(p)
    return p


def panel_wrong_word():
    """Панель с тем же началом «ИГРА В», но другим словом: вместо «ЯЩИКИ» вклеено «ИГРА В».

    Серый шаблон целиком даёт корреляцию ~0.71 (старая проверка ложно срабатывала),
    а строгая проверка слова «ЯЩИКИ» отклоняет такую панель.
    """
    p = panel_without_title_word()
    src = p[_TITLE_Y + 5:_TITLE_Y + 23, _TITLE_X + 7:_TITLE_X + 55].copy()
    p[_TITLE_Y + 5:_TITLE_Y + 23, _WORD_X + 6:_WORD_X + 6 + src.shape[1]] = src
    return p


# Английский заголовок «MYSTERY SHUFFLE» в ROI 280x220 (кадр 1440x810): эталон
# 135x24 в точке (45, 58); текст в строках 64..73: «MYSTERY» — колонки 52..112,
# «SHUFFLE» — колонки 117..172 (проверяется отдельно, как «ЯЩИКИ» у русского).
_EN_TITLE_Y = 62
_EN_WORD_X = 115
_EN_TITLE_END = 180


def _en_ribbon_bg(panel):
    """Цвет тёмной английской ленты над заголовком (без светлых букв)."""
    return tuple(int(v) for v in np.median(panel[60:64, 60:170].reshape(-1, 3), axis=0))


def panel_en_without_word():
    """Английская панель «MYSTERY ...»: слово «SHUFFLE» затёрто цветом ленты."""
    p = _img('panel_en.jpg').copy()
    p[_EN_TITLE_Y:_EN_TITLE_Y + 14, _EN_WORD_X - 1:_EN_TITLE_END] = _en_ribbon_bg(p)
    return p


def panel_en_wrong_word():
    """Английская панель «MYSTERY MYSTERY»: вместо «SHUFFLE» вклеено «MYSTERY»."""
    p = panel_en_without_word()
    src = p[_EN_TITLE_Y:_EN_TITLE_Y + 14, 50:114].copy()      # слово «MYSTERY»
    p[_EN_TITLE_Y:_EN_TITLE_Y + 14, _EN_WORD_X:_EN_WORD_X + src.shape[1]] = src
    return p


def panel_en_wrong_first_word():
    """Английская панель «SHUFFLE SHUFFLE»: первое слово заменено на «SHUFFLE»."""
    p = _img('panel_en.jpg').copy()
    p[_EN_TITLE_Y:_EN_TITLE_Y + 14, 46:_EN_WORD_X] = _en_ribbon_bg(p)
    src = p[_EN_TITLE_Y:_EN_TITLE_Y + 14, 115:173].copy()     # слово «SHUFFLE»
    p[_EN_TITLE_Y:_EN_TITLE_Y + 14, 50:50 + src.shape[1]] = src
    return p


class PixelTests(unittest.TestCase):
    def test_panel_title_found_only_where_it_is(self):
        self.assertTrue(trigger.panel_visible(frame(True)))
        self.assertFalse(trigger.panel_visible(frame(False)))
        self.assertLess(trigger.panel_score(frame(False)), 0.6)

    def test_prefix_only_title_rejected(self):
        # лента та же, «ИГРА В» на месте, а «ЯЩИКИ» нет — это не наша мини-игра
        f = frame(panel_without_title_word())
        self.assertFalse(trigger.panel_visible(f))
        self.assertLess(trigger.panel_score(f), trigger.PANEL_MIN)

    def test_wrong_mini_game_title_rejected(self):
        # «ИГРА В … ИГРА В»: то же начало и шрифт, но другое слово — не наша панель
        f = frame(panel_wrong_word())
        self.assertFalse(trigger.panel_visible(f))
        self.assertLess(trigger.panel_score(f), trigger.PANEL_MIN)
        for size in ((1920, 1080), (1280, 720), (2560, 1440)):
            self.assertFalse(trigger.panel_visible(frame(panel_wrong_word(), size=size)), size)
            self.assertTrue(trigger.panel_visible(frame(True, size=size)), size)

    def test_timer_states(self):
        self.assertEqual(trigger.timer_state(frame(timer='timer_digits')), DIGITS)
        self.assertEqual(trigger.timer_state(frame(timer='timer_game')), DIGITS)
        self.assertEqual(trigger.timer_state(frame(timer='timer_title')), TITLE)
        self.assertEqual(trigger.timer_state(frame(timer='timer_end')), END)
        self.assertEqual(trigger.timer_state(frame(timer=None)), OTHER)

    def test_timer_end_at_resolutions(self):
        for size in (None, (1920, 1080), (1280, 720), (2560, 1440)):
            self.assertEqual(trigger.timer_state(frame(timer='timer_end', size=size)), END, size)

    def test_other_resolutions(self):
        for size in ((1920, 1080), (1280, 720), (2560, 1440)):
            self.assertTrue(trigger.panel_visible(frame(True, size=size)), size)
            self.assertEqual(trigger.timer_state(frame(timer='timer_digits', size=size)), DIGITS, size)
            self.assertEqual(trigger.timer_state(frame(timer='timer_title', size=size)), TITLE, size)
            self.assertEqual(trigger.timer_state(frame(timer='timer_end', size=size)), END, size)

    def test_english_panel_found_and_scored(self):
        # английский интерфейс: та же лента с заголовком «MYSTERY SHUFFLE»
        for size in (None, (1920, 1080), (1280, 720), (2560, 1440)):
            f = frame('panel_en.jpg', size=size)
            self.assertTrue(trigger.panel_visible(f), size)
            self.assertGreaterEqual(trigger.panel_score(f), trigger.PANEL_MIN, size)

    def test_english_prefix_only_title_rejected(self):
        # «MYSTERY» на месте, а «SHUFFLE» нет — это не наша мини-игра
        f = frame(panel_en_without_word())
        self.assertFalse(trigger.panel_visible(f))
        self.assertLess(trigger.panel_score(f), trigger.PANEL_MIN)

    def test_english_wrong_mini_game_title_rejected(self):
        # «MYSTERY MYSTERY» и «SHUFFLE SHUFFLE»: одно слово на месте, второе чужое
        for panel in (panel_en_wrong_word(), panel_en_wrong_first_word()):
            f = frame(panel)
            self.assertFalse(trigger.panel_visible(f))
            self.assertLess(trigger.panel_score(f), trigger.PANEL_MIN)
            for size in ((1920, 1080), (1280, 720), (2560, 1440)):
                self.assertFalse(trigger.panel_visible(frame(panel, size=size)), size)
                self.assertTrue(trigger.panel_visible(frame('panel_en.jpg', size=size)), size)

    def test_unrelated_real_panel_rejected(self):
        # настоящая чужая панель «OBJECTIVES» из английской записи
        for size in (None, (1920, 1080), (1280, 720), (2560, 1440)):
            f = frame('panel_other.jpg', size=size)
            self.assertFalse(trigger.panel_visible(f), size)
            self.assertLess(trigger.panel_score(f), trigger.PANEL_MIN, size)

    def test_scaled_panel_titles_accepted_ru_and_en(self):
        # масштаб HUD/цифровой зум ±10%: заголовок остаётся узнаваемым на 0.90..1.10
        for name in ('panel_tl.jpg', 'panel_en.jpg'):
            base = frame(name)
            for z in _ZOOM_ACCEPT:
                with self.subTest(panel=name, zoom=z):
                    f = zoomed(base, z)
                    self.assertTrue(trigger.panel_visible(f))
                    self.assertGreaterEqual(trigger.panel_score(f), trigger.PANEL_MIN)
            # вокруг центра кадра (как в augment.py) — пока заголовок целиком в кадре
            for z in (0.90, 0.92, 0.95, 0.97, 1.0, 1.05):
                with self.subTest(panel=name, zoom=z, anchor='frame'):
                    f = zoomed(base, z, anchor='frame')
                    self.assertTrue(trigger.panel_visible(f))
                    self.assertGreaterEqual(trigger.panel_score(f), trigger.PANEL_MIN)

    def test_wrong_panels_rejected_at_scaled_titles(self):
        # чужие/префиксные заголовки отклоняются и при масштабе 0.92..1.10
        wrong = [
            ('ru_no_word', panel_without_title_word()),
            ('ru_wrong_word', panel_wrong_word()),
            ('en_no_word', panel_en_without_word()),
            ('en_wrong_word', panel_en_wrong_word()),
            ('en_wrong_first', panel_en_wrong_first_word()),
            ('other', _img('panel_other.jpg')),
        ]
        for name, panel in wrong:
            base = frame(panel)
            for z in _ZOOM_FACTORS:
                with self.subTest(panel=name, zoom=z):
                    f = zoomed(base, z)
                    self.assertFalse(trigger.panel_visible(f))
                    self.assertLess(trigger.panel_score(f), trigger.PANEL_MIN)

    def test_noisy_720p_zoomed_panel_detected(self):
        # регрессия demos/augmented/ref2_noisy_720p.mp4: zoom 0.95 + шум 6 +
        # яркость −18 + 720p не должны ронять оценку панели ниже порога
        for name in ('panel_tl.jpg', 'panel_en.jpg'):
            f = noisy_720p_frame(name)
            self.assertGreaterEqual(trigger.panel_score(f), trigger.PANEL_MIN, name)
            self.assertTrue(trigger.panel_visible(f), name)
            # табличка TITLE тоже сдвинута вниз зумом — должна распознаваться
            ft = noisy_720p_frame(name, 'timer_title')
            self.assertEqual(trigger.timer_state(ft), TITLE, name)

    def test_noisy_720p_stress_clip_panel_visible_if_present(self):
        path = os.path.normpath(os.path.join(FIX, '..', '..', 'demos', 'augmented',
                                             'ref2_noisy_720p.mp4'))
        if not os.path.exists(path):
            self.skipTest('нет demos/augmented/ref2_noisy_720p.mp4')
        cap = cv2.VideoCapture(path)
        try:
            ok, f = cap.read()
            self.assertTrue(ok)
            self.assertGreaterEqual(trigger.panel_score(f), trigger.PANEL_MIN)
            self.assertTrue(trigger.panel_visible(f))
            # На 6.2 с табличка «САЙДШОУ» (зум 0.95 сдвинул её вниз): TITLE и старт.
            fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(6.2 * fps)))
            ok, title = cap.read()
        finally:
            cap.release()
        if not ok:
            self.skipTest('не удалось перемотать ref2_noisy_720p.mp4 на 6.2 с')
        self.assertTrue(trigger.panel_visible(title))
        self.assertEqual(trigger.timer_state(title), TITLE)
        g = GameTrigger()
        self.assertIsNone(g.update(title, 0.0))
        self.assertEqual(g.update(title, 0.5), 'armed')
        self.assertEqual(g.update(title, 0.56), 'start')
        self.assertEqual(g.stage, trigger.GAME)

    def test_english_timer_states(self):
        # «Escape!» — узкое END (ширина как у цифр), отличается числом групп знаков
        self.assertEqual(trigger.timer_state(frame('panel_en.jpg', timer='timer_digits_en')), DIGITS)
        self.assertEqual(trigger.timer_state(frame('panel_en.jpg', timer='timer_end_en')), END)
        for size in (None, (1920, 1080), (1280, 720), (2560, 1440)):
            self.assertEqual(trigger.timer_state(frame('panel_en.jpg', timer='timer_end_en', size=size)), END, size)
            self.assertEqual(trigger.timer_state(frame('panel_en.jpg', timer='timer_digits_en', size=size)), DIGITS, size)
            self.assertEqual(trigger.timer_state(frame('panel_en.jpg', timer='timer_title', size=size)), TITLE, size)

    def test_timer_end_thresholds_reject_cursor_on_digits(self):
        # Регрессия 2026-12-24 (12-04-45 EN и 11-10-48 RU): белый курсор мыши
        # поверх цифр «0:40» добавляет лишнюю группу знаков (glyphs=5) и
        # расширяет строку до 62–75 px — такой кадр НЕ «Спасайтесь!»/«Escape!».
        f = frame(True, 'timer_digits')
        real_end = [(0.3625, 92, 0.5019, 11), (0.3625, 53, 0.6395, 7),
                    (0.3604, 53, 0.5952, 6), (0.3521, 92, 0.4362, 12),
                    (0.369, 92, 0.498, 12), (0.365, 53, 0.641, 6)]
        cursor = [(0.3625, 62, 0.612, 5), (0.365, 62, 0.609, 5),
                  (0.365, 65, 0.640, 5), (0.367, 68, 0.641, 5),
                  (0.358, 75, 0.611, 5), (0.358, 61, 0.611, 5)]
        for feat in real_end:
            with patch.object(trigger, 'timer_features', return_value=feat):
                self.assertEqual(trigger.timer_state(f), END, feat)
        for feat in cursor:
            with patch.object(trigger, 'timer_features', return_value=feat):
                self.assertNotEqual(trigger.timer_state(f), END, feat)
        # Граница порога: 5 групп знаков — ещё не конец, 6 — уже конец.
        with patch.object(trigger, 'timer_features', return_value=(0.36, 53, 0.64, 5)):
            self.assertNotEqual(trigger.timer_state(f), END)
        with patch.object(trigger, 'timer_features', return_value=(0.36, 53, 0.64, 6)):
            self.assertEqual(trigger.timer_state(f), END)
        # Настоящие фикстуры по-прежнему END.
        self.assertEqual(trigger.timer_state(frame(True, 'timer_end')), END)
        self.assertEqual(trigger.timer_state(frame('panel_en.jpg', 'timer_end_en')), END)


def run(seq, dt=0.05, g=None, start=0.0):
    """seq: [(секунд, кадр)] → список (t, событие)."""
    if g is None:
        g = GameTrigger()
    t = start
    events = []
    for dur, f in seq:
        end = t + dur
        while t < end:
            if g.due(t):
                ev = g.update(f, t)
                if ev:
                    events.append((round(t, 2), ev))
            t += dt
    return g, events


class TriggerTests(unittest.TestCase):
    def test_countdown_then_title_starts(self):
        g, ev = run([(2.0, frame(True, 'timer_digits')), (1.0, frame(True, 'timer_title'))])
        self.assertEqual([e for _, e in ev], ['armed', 'start'])
        self.assertLess(ev[1][0] - 2.0, 0.35)          # не позже 0.35 с после смены

    def test_no_panel_never_arms(self):
        g, ev = run([(3.0, frame(False, 'timer_digits')), (3.0, frame(False, 'timer_title'))])
        self.assertEqual(ev, [])
        self.assertEqual(g.stage, trigger.IDLE)

    def test_wrong_mini_game_never_arms_or_starts(self):
        # чужая мини-игра: своя панель с тем же началом «ИГРА В», цифры → «САЙДШОУ N»
        for panel in (panel_without_title_word(), panel_wrong_word()):
            g, ev = run([(2.0, frame(panel, 'timer_digits')), (1.0, frame(panel, 'timer_title'))])
            self.assertEqual(ev, [])
            self.assertEqual(g.stage, trigger.IDLE)

    def test_title_without_countdown_starts(self):
        # ранний старт: игроки встали на кнопки, отсчёт не показывался — панель + TITLE
        g, ev = run([(4.0, frame(True, 'timer_title'))])
        self.assertEqual([e for _, e in ev], ['armed', 'start'])
        self.assertEqual(g.stage, trigger.GAME)

    def test_short_single_digits_poll_then_title_starts(self):
        # как в записи 17-13-26: DIGITS мелькнул ~0.1 с, затем TITLE
        g, ev = run([(0.6, frame(True, 'timer_digits')),
                     (0.12, frame(True, 'timer_digits')),
                     (1.2, frame(True, 'timer_title'))])
        self.assertIn('start', [e for _, e in ev])
        self.assertEqual(g.stage, trigger.GAME)
        t_start = [t for t, e in ev if e == 'start'][0]
        self.assertLess(t_start - 0.72, 0.45)

    def test_title_short_window_at_30fps_starts_at_any_poll_phase(self):
        # Регрессия 2026-12-24 11-10-48 (30 к/с): TITLE держится 4–6 кадров
        # (0.13–0.20 с). Два опроса таймера обязаны попасть в такое окно при
        # любом его сдвиге относительно сетки опроса.
        digits = frame(True, 'timer_digits')
        title = frame(True, 'timer_title')
        for title_frames in (4, 5, 6):
            for phase in (0, 1, 2, 3):
                g = GameTrigger()
                t = 0.0
                events = []
                seq = [digits] * (90 + phase) + [title] * title_frames + [digits] * 60
                for f in seq:
                    ev = g.update(f, t) if g.due(t) else None
                    if ev:
                        events.append((t, ev))
                    t += 1.0 / 30.0
                self.assertEqual([e for _, e in events], ['armed', 'start'],
                                 (title_frames, phase))
                self.assertEqual(g.stage, trigger.GAME)
                title_t0 = (90 + phase) / 30.0
                start_t = events[1][0]
                self.assertGreaterEqual(start_t, title_t0 - 1e-9)
                self.assertLessEqual(start_t,
                                     title_t0 + (title_frames - 1) / 30.0 + 1e-9)

    def test_title_short_window_at_60fps_starts_at_any_poll_phase(self):
        # 60 к/с: TITLE может держаться всего 2 кадра (33 мс), 3 (50 мс) или
        # 4–6. В ARMED табличка проверяется на каждом кадре (TIMER_EVERY_S=0),
        # поэтому даже 2 кадра TITLE дают TITLE_ON=2 подряд при любом сдвиге.
        digits = frame(True, 'timer_digits')
        title = frame(True, 'timer_title')
        for title_frames in (2, 3, 4, 6):
            for phase in range(4):
                g = GameTrigger()
                t = 0.0
                events = []
                seq = [digits] * (45 + phase) + [title] * title_frames + [digits] * 30
                for f in seq:
                    ev = g.update(f, t) if g.due(t) else None
                    if ev:
                        events.append((t, ev))
                    t += 1.0 / 60.0
                self.assertEqual([e for _, e in events], ['armed', 'start'],
                                 (title_frames, phase))
                self.assertEqual(g.stage, trigger.GAME)
                title_t0 = (45 + phase) / 60.0
                start_t = events[1][0]
                self.assertGreaterEqual(start_t, title_t0 - 1e-9)
                self.assertLessEqual(start_t, title_t0 + 1.0 / 60.0 + 1e-9)

    def test_title_already_visible_on_arm_starts(self):
        # панель распозналась, когда TITLE уже горит (игра началась без отсчёта)
        g, ev = run([(3.0, frame(True, 'timer_title'))], dt=0.05)
        self.assertEqual([e for _, e in ev], ['armed', 'start'])

    def test_title_with_hidden_panel_does_not_start(self):
        # цифры при видимой панели, затем TITLE, но панель на этом же кадре скрыта
        g, ev = run([(2.0, frame(True, 'timer_digits')), (1.0, frame(False, 'timer_title'))])
        self.assertEqual([e for _, e in ev], ['armed'])
        self.assertEqual(g.stage, trigger.ARMED)

    def test_panel_hidden_before_title_does_not_start(self):
        # панель пропала на один кадр, а TITLE пришёл, пока панели всё ещё нет:
        # старого _panel_seen_t недостаточно, нужна подтверждённая панель в текущем кадре
        g, ev = run([(2.0, frame(True, 'timer_digits')),
                     (0.05, frame(False, 'timer_digits')),
                     (1.0, frame(False, 'timer_title'))])
        self.assertNotIn('start', [e for _, e in ev])
        self.assertEqual(g.stage, trigger.ARMED)

    def test_end_does_not_start_but_next_title_starts_next_game(self):
        # «Спасайтесь!» сама по себе не старт; следующая игра может начаться
        # без отсчёта (TITLE после END) — тогда старт срабатывает
        g, ev = run([(2.0, frame(True, 'timer_game')), (2.0, frame(True, 'timer_end'))])
        self.assertEqual([e for _, e in ev], ['armed'])
        self.assertEqual(g.stage, trigger.ARMED)
        _, ev2 = run([(1.0, frame(True, 'timer_title'))], g=g, start=4.0)
        self.assertEqual([e for _, e in ev2], ['start'])
        self.assertEqual(g.stage, trigger.GAME)

    def test_digits_end_title_starts_next_game(self):
        # DIGITS → END → TITLE (следующая игра без нового отсчёта): старт по панели+TITLE
        g, ev = run([(2.0, frame(True, 'timer_digits')),
                     (0.5, frame(True, 'timer_end')),
                     (1.0, frame(True, 'timer_title'))])
        self.assertEqual([e for _, e in ev], ['armed', 'start'])
        self.assertEqual(g.stage, trigger.GAME)

    def test_digits_end_digits_title_still_starts(self):
        # после END новая мини-игра начинается заново с DIGITS → TITLE
        g, ev = run([(2.0, frame(True, 'timer_digits')),
                     (0.5, frame(True, 'timer_end')),
                     (2.0, frame(True, 'timer_digits')),
                     (1.0, frame(True, 'timer_title'))])
        self.assertEqual([e for _, e in ev], ['armed', 'start'])
        self.assertEqual(g.stage, trigger.GAME)

    def test_digits_other_title_starts_next_game(self):
        # OTHER (пустая табличка) не мешает старту следующей игры по панели+TITLE
        g, ev = run([(2.0, frame(True, 'timer_digits')),
                     (0.5, frame(True, None)),
                     (1.0, frame(True, 'timer_title'))])
        self.assertEqual([e for _, e in ev], ['armed', 'start'])
        self.assertEqual(g.stage, trigger.GAME)

    def test_reset_after_start_allows_next_mini_game(self):
        # первая мини-игра стартовала; после конца наблюдатель сбрасывает триггер,
        # и следующая мини-игра снова проходит DIGITS → TITLE
        g, ev = run([(2.0, frame(True, 'timer_digits')),
                     (1.0, frame(True, 'timer_title'))])
        self.assertEqual([e for _, e in ev], ['armed', 'start'])
        self.assertEqual(g.stage, trigger.GAME)
        g.reset()
        self.assertEqual(g.stage, trigger.IDLE)
        self.assertEqual(g.timer, OTHER)
        _, ev2 = run([(2.0, frame(True, 'timer_digits')),
                      (1.0, frame(True, 'timer_title'))], g=g, start=10.0)
        self.assertEqual([e for _, e in ev2], ['armed', 'start'])
        self.assertEqual(g.stage, trigger.GAME)

    def test_end_without_panel_never_arms_or_starts(self):
        g, ev = run([(3.0, frame(False, 'timer_end')),
                     (2.0, frame(False, 'timer_title'))])
        self.assertEqual(ev, [])
        self.assertEqual(g.stage, trigger.IDLE)

    def test_end_with_panel_arms_but_does_not_start(self):
        g, ev = run([(3.0, frame(True, 'timer_end'))])
        self.assertEqual([e for _, e in ev], ['armed'])
        self.assertEqual(g.stage, trigger.ARMED)

    def test_panel_gone_returns_to_idle(self):
        g, ev = run([(2.0, frame(True, 'timer_digits')), (10.0, frame(False, None))])
        self.assertEqual([e for _, e in ev], ['armed', 'idle'])

    def test_idle_is_cheap(self):
        g = GameTrigger()
        checks = sum(1 for i in range(600) if g.due(i / 60) and g.update(frame(False, None), i / 60) is None)
        self.assertLessEqual(checks, 41)            # 10 с при 60 к/с → ~4 проверки в секунду (0.25 с)

    def test_armed_checks_timer_every_frame(self):
        # В ARMED табличка опрашивается на каждом кадре (TIMER_EVERY_S=0).
        g = GameTrigger()
        self.assertTrue(g.update(frame(True, 'timer_digits'), 0.0) is None)
        self.assertEqual(g.update(frame(True, 'timer_digits'), 0.25), 'armed')
        for i in range(1, 10):
            self.assertTrue(g.due(0.25 + i / 60.0))
        g.update(frame(True, 'timer_title'), 0.5)
        self.assertEqual(g.update(frame(True, 'timer_title'), 0.5 + 1.0 / 60.0), 'start')

    # --- анти-перезапуск после ложного старта ---------------------------
    def test_reset_cooldown_and_fresh_block_lingering_title(self):
        # Тот же залипший TITLE после сброса с cooldown+fresh: даже когда
        # cooldown истёк, без смены таблички/пропажи панели старта нет.
        g = GameTrigger()
        g.reset(retry_cooldown=6.0, now=0.0, need_fresh=True)
        _, ev = run([(8.0, frame(True, 'timer_title'))], g=g, start=0.0)
        self.assertEqual([e for _, e in ev], ['armed'])
        self.assertEqual(g.stage, trigger.ARMED)
        self.assertTrue(g._need_fresh)

    def test_reset_fresh_state_any_non_title_timer_allows_start(self):
        for timer in ('timer_digits', None, 'timer_end'):
            with self.subTest(timer=timer):
                g = GameTrigger()
                g.reset(retry_cooldown=6.0, now=0.0, need_fresh=True)
                _, ev = run([(7.0, frame(True, 'timer_title'))], g=g, start=0.0)
                self.assertEqual([e for _, e in ev], ['armed'])
                # Панель на месте, табличка сменилась на DIGITS/OTHER/END —
                # состояние свежее, следующий TITLE запускает игру.
                _, ev2 = run([(0.3, frame(True, timer)),
                              (0.3, frame(True, 'timer_title'))], g=g, start=7.0)
                self.assertEqual([e for _, e in ev2], ['start'], timer)
                self.assertEqual(g.stage, trigger.GAME)

    def test_reset_fresh_cleared_by_panel_disappearing(self):
        g = GameTrigger()
        g.reset(retry_cooldown=6.0, now=0.0, need_fresh=True)
        _, ev = run([(7.0, frame(True, 'timer_title'))], g=g, start=0.0)
        self.assertEqual([e for _, e in ev], ['armed'])
        # Панель пропала на 0.3 с и вернулась с TITLE — это уже свежий экран.
        _, ev2 = run([(0.3, frame(False, 'timer_title')),
                      (0.4, frame(True, 'timer_title'))], g=g, start=7.0)
        self.assertEqual([e for _, e in ev2], ['start'])
        self.assertEqual(g.stage, trigger.GAME)

    def test_reset_cooldown_blocks_even_after_fresh_state(self):
        g = GameTrigger()
        g.reset(retry_cooldown=6.0, now=10.0, need_fresh=True)
        # DIGITS при видимой панели снимает fresh, но cooldown ещё до 16.0.
        _, ev = run([(0.6, frame(True, 'timer_digits')),
                     (1.0, frame(True, 'timer_title'))], g=g, start=10.0)
        self.assertEqual([e for _, e in ev], ['armed'])
        self.assertEqual(g.stage, trigger.ARMED)
        # TITLE держится дальше: старт только после истечения cooldown.
        _, ev2 = run([(5.0, frame(True, 'timer_title'))], g=g, start=11.6)
        self.assertEqual([e for _, e in ev2], ['start'])
        self.assertGreaterEqual(ev2[0][0], 16.0 - 1e-6)
        self.assertEqual(g.stage, trigger.GAME)

    def test_plain_reset_has_no_cooldown_or_fresh_requirement(self):
        # Обычный сброс (после нормального конца игры) не тормозит следующую игру.
        g = GameTrigger()
        g.reset()
        self.assertFalse(g._need_fresh)
        self.assertEqual(g._cooldown_until, -1e9)

    # --- английский интерфейс: панель «MYSTERY SHUFFLE» -----------------
    def test_english_countdown_then_title_starts(self):
        g, ev = run([(2.0, frame('panel_en.jpg', 'timer_digits')),
                     (1.0, frame('panel_en.jpg', 'timer_title'))])
        self.assertEqual([e for _, e in ev], ['armed', 'start'])
        self.assertLess(ev[1][0] - 2.0, 0.35)
        self.assertEqual(g.stage, trigger.GAME)

    def test_english_title_without_countdown_starts(self):
        # ранний старт в английском интерфейсе: панель + TITLE, цифр отсчёта не было
        g, ev = run([(4.0, frame('panel_en.jpg', 'timer_title'))])
        self.assertEqual([e for _, e in ev], ['armed', 'start'])
        self.assertEqual(g.stage, trigger.GAME)

    def test_english_wrong_mini_game_never_arms_or_starts(self):
        for panel in (panel_en_without_word(), panel_en_wrong_word(), panel_en_wrong_first_word()):
            g, ev = run([(2.0, frame(panel, 'timer_digits_en')),
                         (1.0, frame(panel, 'timer_title'))])
            self.assertEqual(ev, [])
            self.assertEqual(g.stage, trigger.IDLE)

    def test_english_unrelated_panel_never_arms(self):
        g, ev = run([(3.0, frame('panel_other.jpg', 'timer_digits')),
                     (3.0, frame('panel_other.jpg', 'timer_title'))])
        self.assertEqual(ev, [])
        self.assertEqual(g.stage, trigger.IDLE)

    def test_english_end_does_not_start_but_next_title_starts(self):
        # «Escape!» — это END, а не DIGITS: сама по себе не старт; следующая игра
        # (панель + TITLE без отсчёта) стартует
        g, ev = run([(2.0, frame('panel_en.jpg', 'timer_digits_en')),
                     (2.0, frame('panel_en.jpg', 'timer_end_en'))])
        self.assertEqual([e for _, e in ev], ['armed'])
        self.assertEqual(g.stage, trigger.ARMED)
        self.assertEqual(g.timer, END)
        _, ev2 = run([(1.0, frame('panel_en.jpg', 'timer_title'))], g=g, start=4.0)
        self.assertEqual([e for _, e in ev2], ['start'])
        self.assertEqual(g.stage, trigger.GAME)

    def test_scaled_panel_arms_and_starts(self):
        # та же цепочка IDLE → ARMED → GAME при масштабе панели 0.95 (RU) и 1.10 (EN)
        for name, timer_prefix, z in (('panel_tl.jpg', '', 0.95),
                                      ('panel_en.jpg', '_en', 1.10)):
            digits = zoomed(frame(name, 'timer_digits' + timer_prefix), z)
            title = zoomed(frame(name, 'timer_title'), z)
            digits[0:44, 656:784] = _img('timer_digits' + timer_prefix + '.png')
            title[0:44, 656:784] = _img('timer_title.png')
            with self.subTest(panel=name, zoom=z):
                g, ev = run([(1.5, digits), (1.0, title)])
                self.assertEqual([e for _, e in ev], ['armed', 'start'])
                self.assertEqual(g.stage, trigger.GAME)


if __name__ == '__main__':
    unittest.main()
