"""Watcher gate tests: start only via panel+timer trigger, END banner finishes game."""
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from darkcarnival import config, trigger
from darkcarnival.session import IDLE as PH_IDLE, SETTLED as PH_SETTLED, SHUFFLE as PH_SHUFFLE
from darkcarnival.trigger import ARMED, DIGITS, END, GAME, IDLE, TITLE
from darkcarnival.vision import Grid
from darkcarnival.watcher import END_HOLD_S, RETRY_COOLDOWN_S, Watcher

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')
DT = 0.05
END_HOLD_DRIVE = END_HOLD_S + DT      # серия кадров END, перекрывающая END_HOLD_S


def _img(name):
    im = cv2.imread(os.path.join(FIX, name))
    assert im is not None, name
    return im


def frame(panel=True, timer='timer_digits', loot=False):
    f = np.full((810, 1440, 3), 18, np.uint8)
    if isinstance(panel, np.ndarray):
        f[40:260, 0:280] = panel
    else:
        f[40:260, 0:280] = _img('panel_tl.jpg' if panel else 'no_panel.jpg')
    if timer:
        f[0:44, 656:784] = _img(timer + '.png')
    if loot:
        rng = np.random.RandomState(7)
        f[120:720, 300:1250] = rng.randint(0, 255, (600, 950, 3), dtype=np.uint8)
    return f


def make_watcher(**opts):
    cfg = config.default_config()
    cfg.update(opts)
    grid = Grid.from_config(cfg, 1440, 810)
    return Watcher(grid, cfg, simulate=True, background=True)


def drive(w, f, t, duration, dt=DT):
    end = t + duration
    res = None
    while t < end - 1e-9:
        res = w.update(f, t)
        t += dt
    return t, res


def start_real(w, t=0.0):
    t, _ = drive(w, frame(True, 'timer_digits'), t, 2.0)
    t, res = drive(w, frame(True, 'timer_title'), t, 0.6)
    return t, res


def start_mock(w, t=0.0, f=None):
    if f is None:
        f = frame(True, 'timer_digits')
    with patch.object(w.trigger, 'due', return_value=True), \
            patch.object(w.trigger, 'update', return_value='start'):
        return w.update(f, t)


class WatcherGateTests(unittest.TestCase):
    def test_wants_fps_by_stage(self):
        w = make_watcher()
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(w.wants_fps(), 4)
        self.assertEqual(w.wants_fps(30), 4)
        w.stage = ARMED
        self.assertEqual(w.wants_fps(), 60)        # до 60 к/с: ловим короткий TITLE
        self.assertEqual(w.wants_fps(60), 60)
        self.assertEqual(w.wants_fps(30), 30)
        self.assertEqual(w.wants_fps(120), 60)     # выше 60 в ARMED не нужно
        w.stage = GAME
        self.assertEqual(w.wants_fps(), 60)
        self.assertEqual(w.wants_fps(42), 42)
        self.assertEqual(w.wants_fps(120), 120)

    def test_idle_never_starts_by_loot_or_calls_session_update(self):
        w = make_watcher(lock_mouse=True)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(w.wants_fps(), 4)
        loot = frame(False, None, loot=True)
        with patch.object(w.session, 'update', wraps=w.session.update) as su:
            drive(w, loot, 0.0, 2.0, dt=0.25)
            self.assertEqual(w.stage, IDLE)
            su.assert_not_called()
        self.assertFalse(w.mouse_locked)
        self.assertEqual(w.session.phase, PH_IDLE)
        self.assertFalse(any('СТАРТ' in txt for _, txt in w.log))

    def test_armed_never_starts_by_loot_or_calls_session_update(self):
        w = make_watcher(lock_mouse=True)
        f = frame(True, 'timer_digits', loot=True)
        self.assertTrue(trigger.panel_visible(f))
        self.assertEqual(trigger.timer_state(f), trigger.DIGITS)
        with patch.object(w.session, 'update', wraps=w.session.update) as su:
            t, _ = drive(w, f, 0.0, 2.0, dt=DT)
            self.assertEqual(w.stage, ARMED)
            self.assertEqual(w.trigger.stage, ARMED)
            self.assertEqual(w.wants_fps(), 60)
            t, _ = drive(w, f, t, 1.5, dt=DT)
            self.assertEqual(w.stage, ARMED)
            su.assert_not_called()
        self.assertFalse(w.mouse_locked)
        self.assertFalse(any('СТАРТ' in txt for _, txt in w.log))

    def test_background_false_is_still_gated_and_starts_in_idle(self):
        cfg = config.default_config()
        cfg['lock_mouse'] = True
        grid = Grid.from_config(cfg, 1440, 810)
        w = Watcher(grid, cfg, simulate=True, background=False)
        self.assertFalse(w.background)
        self.assertEqual(w.stage, IDLE)
        f = frame(True, 'timer_digits', loot=True)
        with patch.object(w.session, 'update', wraps=w.session.update) as su:
            drive(w, f, 0.0, 2.0, dt=DT)
        self.assertEqual(w.stage, ARMED)
        su.assert_not_called()
        self.assertFalse(w.mouse_locked)
        self.assertFalse(any('СТАРТ' in txt for _, txt in w.log))
        # TITLE при видимой панели после DIGITS — вот теперь старт
        t, res = drive(w, frame(True, 'timer_title'), 2.0, 0.8, dt=DT)
        self.assertEqual(w.stage, GAME)
        self.assertEqual(w.trigger.stage, GAME)
        self.assertEqual(res.stage, GAME)
        self.assertIsNotNone(w.session.triggered_at)
        self.assertTrue(w.mouse_locked)
        self.assertTrue(any('СТАРТ' in txt for _, txt in w.log))

    def test_trigger_start_enters_game_and_logs_start(self):
        w = make_watcher(lock_mouse=True)
        t, _ = drive(w, frame(True, 'timer_digits'), 0.0, 2.0)
        self.assertEqual(w.stage, ARMED)
        self.assertFalse(w.mouse_locked)
        t, res = drive(w, frame(True, 'timer_title'), t, 0.8)
        self.assertEqual(w.stage, GAME)
        self.assertEqual(res.stage, GAME)
        self.assertIsNotNone(w.session.triggered_at)
        self.assertTrue(w.session.mouse_locked)
        self.assertTrue(res.mouse_locked)
        self.assertEqual(w.wants_fps(42), 42)
        self.assertTrue(any('СТАРТ' in txt for _, txt in w.log))
        self.assertEqual(w.games, 0)
        self.assertIsNone(w.last_game)

    def test_end_banner_wait_mode_finishes_and_returns_to_idle(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        self.assertEqual(w.stage, GAME)
        old = w.session
        self.assertTrue(old.mouse_locked)
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            t, res = drive(w, frame(False, None), t + 0.3, END_HOLD_DRIVE)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(res.stage, IDLE)
        self.assertEqual(res.phase, PH_IDLE)
        self.assertFalse(res.has_answer)
        self.assertFalse(res.finished)
        self.assertFalse(res.mouse_locked)
        self.assertFalse(res.paused)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)
        self.assertIsNot(w.session, old)
        self.assertEqual(w.session.phase, PH_IDLE)
        self.assertFalse(w.session.has_answer)
        self.assertFalse(w.session.mouse_locked)
        self.assertFalse(w.finished)
        self.assertTrue(old.finished)
        self.assertFalse(old.mouse_locked)
        self.assertEqual(w.trigger.stage, IDLE)
        texts = [txt for _, txt in w.log]
        self.assertTrue(any('Спасайтесь!' in x for x in texts))
        self.assertTrue(any('игра окончена, жду следующую' in x for x in texts))
        # результат watcher после возврата в ожидание — тоже idle
        r2 = w.result()
        self.assertEqual(r2.stage, IDLE)
        self.assertFalse(r2.has_answer)
        self.assertFalse(r2.finished)

    def test_end_banner_finishes_paused_session_without_bursts(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        start_mock(w, t=0.0)
        old = w.session
        self.assertEqual(w.stage, GAME)
        self.assertTrue(old.mouse_locked)
        old.toggle_pause()                      # F8: разблокировали и поставили на паузу
        self.assertTrue(old.paused)
        self.assertFalse(old.mouse_locked)
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            _, res = drive(w, frame(False, None), 40.0, END_HOLD_DRIVE)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)
        self.assertTrue(old.finished)
        self.assertFalse(old.mouse_locked)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(res.stage, IDLE)
        self.assertFalse(res.finished)
        self.assertFalse(res.mouse_locked)
        self.assertFalse(res.has_answer)
        self.assertFalse(w.finished)
        self.assertEqual(w.session.phase, PH_IDLE)
        self.assertFalse(w.session.mouse_locked)
        self.assertTrue(any('игра окончена, жду следующую' in x for _, x in w.log))
        self.assertTrue(any('Спасайтесь!' in x for _, x in w.log))

    def test_end_banner_exit_mode_finishes_watcher(self):
        w = make_watcher(after_game='exit', lock_mouse=True)
        start_mock(w, t=0.0)
        old = w.session
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            _, res = drive(w, frame(False, None), 0.0, END_HOLD_DRIVE)
        self.assertTrue(w.finished)
        self.assertTrue(res.finished)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)
        self.assertTrue(old.finished)
        self.assertFalse(old.mouse_locked)
        self.assertFalse(res.mouse_locked)
        self.assertTrue(res.paused)
        self.assertEqual(res.phase, PH_IDLE)
        res2 = w.update(frame(True, 'timer_title'), 10.0)
        self.assertTrue(res2.finished)
        self.assertEqual(w.stage, GAME)
        self.assertEqual(w.games, 1)

    def test_second_game_can_start_after_end_in_wait_mode(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        self.assertEqual(w.stage, GAME)
        first = w.session
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            t, _ = drive(w, frame(False, None), t + 0.3, END_HOLD_DRIVE)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, first)
        second = w.session
        self.assertIsNot(second, first)
        t, _ = drive(w, frame(True, 'timer_digits'), t, 2.0)
        self.assertEqual(w.stage, ARMED)
        self.assertIs(w.session, second)
        self.assertFalse(second.mouse_locked)
        t, res = drive(w, frame(True, 'timer_title'), t, 0.8)
        self.assertEqual(w.stage, GAME)
        self.assertEqual(res.stage, GAME)
        self.assertIs(w.session, second)
        self.assertIsNotNone(second.triggered_at)
        self.assertTrue(second.mouse_locked)
        self.assertEqual(len([txt for _, txt in w.log if 'СТАРТ' in txt]), 2)
        self.assertEqual(w.games, 1)

    def test_end_banner_in_idle_and_armed_never_starts(self):
        w = make_watcher(lock_mouse=True)
        end_f = frame(True, 'timer_end')
        self.assertEqual(trigger.timer_state(end_f), END)
        with patch.object(w.session, 'update', wraps=w.session.update) as su:
            t, _ = drive(w, end_f, 0.0, 0.2, dt=DT)     # < PANEL_EVERY_S: ещё IDLE
            self.assertEqual(w.stage, IDLE)
            t, _ = drive(w, end_f, t, 1.2, dt=DT)       # панель подтверждена → ARMED
            self.assertEqual(w.stage, ARMED)
        self.assertNotEqual(w.stage, GAME)
        self.assertFalse(w.mouse_locked)
        su.assert_not_called()
        self.assertFalse(any('СТАРТ' in txt for _, txt in w.log))

        w2 = make_watcher(lock_mouse=True)
        t, _ = drive(w2, frame(True, 'timer_digits'), 0.0, 2.0, dt=DT)
        self.assertEqual(w2.stage, ARMED)
        with patch.object(w2.session, 'update', wraps=w2.session.update) as su:
            t, _ = drive(w2, end_f, t, 2.0, dt=DT)
            self.assertEqual(w2.stage, ARMED)
            su.assert_not_called()
        self.assertFalse(w2.mouse_locked)
        self.assertFalse(any('СТАРТ' in txt for _, txt in w2.log))
        # Следующая мини-игра может начаться сразу с TITLE (без отсчёта):
        # панель «ИГРА В ЯЩИКИ» + TITLE на одном кадре = старт.
        with patch.object(w2.session, 'update', wraps=w2.session.update) as su2:
            t, _ = drive(w2, frame(True, 'timer_title'), t, 1.0, dt=DT)
            self.assertEqual(w2.stage, GAME)
            self.assertTrue(w2.mouse_locked)
            su2.assert_called()
        self.assertEqual(len([txt for _, txt in w2.log if 'СТАРТ' in txt]), 1)

    # --- анти-перезапуск после ложного старта ---------------------------
    def _abort_current(self, w):
        """Сымитировать ложный старт (Session.aborted) и обработать его Watcher'ом."""
        old = w.session
        old.aborted = True
        self.assertTrue(w._after_session())
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(w.trigger.stage, IDLE)
        self.assertTrue(w.trigger._need_fresh)
        self.assertIsNot(w.session, old)
        return old

    def test_false_start_abort_no_restart_on_lingering_panel_title(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        self.assertEqual(w.stage, GAME)
        self._abort_current(w)
        abort_t = w.t
        starts_before = len([x for _, x in w.log if 'СТАРТ' in x])
        self.assertEqual(starts_before, 1)
        self.assertTrue(any('ложный старт' in x for _, x in w.log))
        self.assertTrue(any('пауза' in x and 'смены таблички' in x for _, x in w.log))
        # Панель и TITLE остались на экране: в течение cooldown рестарта нет.
        t, res = drive(w, frame(True, 'timer_title'), t, RETRY_COOLDOWN_S - 0.5, dt=DT)
        self.assertEqual(w.stage, ARMED)
        self.assertNotEqual(res.stage, GAME)
        self.assertFalse(w.session.mouse_locked)
        self.assertEqual(len([x for _, x in w.log if 'СТАРТ' in x]), starts_before)
        # Cooldown истёк, но табличка так и не сменилась и панель не пропадала:
        # тот же залипший TITLE по-прежнему не запускает игру.
        t, res = drive(w, frame(True, 'timer_title'), t, 8.0, dt=DT)
        self.assertGreaterEqual(t, abort_t + RETRY_COOLDOWN_S)
        self.assertEqual(w.stage, ARMED)
        self.assertFalse(w.session.mouse_locked)
        self.assertEqual(len([x for _, x in w.log if 'СТАРТ' in x]), starts_before)

    def test_after_abort_fresh_timer_state_then_title_starts(self):
        for timer in ('timer_digits', None):        # DIGITS и OTHER
            with self.subTest(timer=timer):
                w = make_watcher(after_game='wait', lock_mouse=True)
                t, _ = start_real(w)
                self._abort_current(w)
                # Cooldown пережит на залипшем TITLE — старта нет.
                t, _ = drive(w, frame(True, 'timer_title'), t,
                             RETRY_COOLDOWN_S + 1.0, dt=DT)
                self.assertEqual(w.stage, ARMED)
                # Табличка сменилась (DIGITS/OTHER) при видимой панели — fresh.
                t, _ = drive(w, frame(True, timer), t, 0.3, dt=DT)
                self.assertEqual(w.stage, ARMED)
                self.assertFalse(w.trigger._need_fresh)
                # Следующий TITLE (панель видна) запускает игру.
                starts_before = len([x for _, x in w.log if 'СТАРТ' in x])
                t, res = drive(w, frame(True, 'timer_title'), t, 0.6, dt=DT)
                self.assertEqual(w.stage, GAME)
                self.assertEqual(res.stage, GAME)
                self.assertTrue(w.session.mouse_locked)
                self.assertEqual(len([x for _, x in w.log if 'СТАРТ' in x]),
                                 starts_before + 1)

    def test_after_abort_fresh_state_does_not_bypass_cooldown(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        self._abort_current(w)
        abort_t = w.t
        # Сразу после abort табличка DIGITS (fresh снят), затем TITLE — но
        # cooldown ещё идёт: старт не раньше abort_t + RETRY_COOLDOWN_S.
        t, _ = drive(w, frame(True, 'timer_digits'), t, 0.4, dt=DT)
        self.assertFalse(w.trigger._need_fresh)
        t, _ = drive(w, frame(True, 'timer_title'), t, RETRY_COOLDOWN_S - 1.0, dt=DT)
        self.assertEqual(w.stage, ARMED)
        self.assertEqual(len([x for _, x in w.log if 'СТАРТ' in x]), 1)
        # TITLE всё ещё висит; после истечения cooldown старт срабатывает.
        t, res = drive(w, frame(True, 'timer_title'), t, 1.5, dt=DT)
        self.assertEqual(w.stage, GAME)
        self.assertEqual(res.stage, GAME)
        start_t = [lt for lt, txt in w.log if 'СТАРТ' in txt][-1]
        self.assertGreaterEqual(start_t, abort_t + RETRY_COOLDOWN_S - 1e-6)

    def test_after_abort_panel_disappears_then_title_starts(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        self._abort_current(w)
        t, _ = drive(w, frame(True, 'timer_title'), t,
                     RETRY_COOLDOWN_S + 1.0, dt=DT)
        self.assertEqual(w.stage, ARMED)
        self.assertEqual(len([x for _, x in w.log if 'СТАРТ' in x]), 1)
        # Панель пропала на 0.5 с (меньше PANEL_GONE_S) и вернулась с TITLE:
        # пропажа панели — свежее состояние, старт срабатывает.
        t, _ = drive(w, frame(False, 'timer_title'), t, 0.5, dt=DT)
        self.assertEqual(w.stage, ARMED)
        self.assertFalse(w.trigger._need_fresh)
        t, res = drive(w, frame(True, 'timer_title'), t, 0.6, dt=DT)
        self.assertEqual(w.stage, GAME)
        self.assertEqual(res.stage, GAME)
        self.assertTrue(w.session.mouse_locked)
        self.assertEqual(len([x for _, x in w.log if 'СТАРТ' in x]), 2)

    def test_wait_mode_end_next_game_starts_promptly_without_cooldown(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            t, _ = drive(w, frame(False, None), t + 0.3, END_HOLD_DRIVE)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(w.games, 1)
        t0 = t
        # Следующая мини-игра сразу с TITLE (без DIGITS): после нормального END
        # никакого cooldown/требования свежести быть не должно.
        t, res = drive(w, frame(True, 'timer_title'), t, 0.7, dt=DT)
        self.assertEqual(w.stage, GAME)
        self.assertEqual(res.stage, GAME)
        start_t = [lt for lt, txt in w.log if 'СТАРТ' in txt][-1]
        self.assertLess(start_t - t0, 0.7)
        self.assertEqual(len([x for _, x in w.log if 'СТАРТ' in x]), 2)

    def test_panel_gone_abort_is_kept_as_secondary_safety(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        start_mock(w, t=0.0)
        old = w.session
        self.assertEqual(w.stage, GAME)
        # панели нет, лута нет, волн нет: через GAME_PANEL_GONE_S — ложный старт
        t = 0.3
        with patch('darkcarnival.watcher.timer_state', return_value=trigger.OTHER):
            while t < 12.0 and w.stage == GAME:
                w.update(frame(False, None), t)
                t += 0.5
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(w.games, 0)
        self.assertIsNone(w.last_game)
        self.assertTrue(old.aborted)
        self.assertFalse(old.finished)
        self.assertFalse(old.mouse_locked)
        self.assertIsNot(w.session, old)
        self.assertTrue(any('ложный старт' in txt for _, txt in w.log))
        # После abort — cooldown и требование свежего состояния.
        abort_t = w.trigger._cooldown_until - RETRY_COOLDOWN_S
        self.assertTrue(w.trigger._need_fresh)
        # Панели нет → IDLE-проверка снимает fresh; панель вернулась с TITLE,
        # но cooldown ещё идёт — старта нет.
        before_starts = len([txt for _, txt in w.log if 'СТАРТ' in txt])
        t, _ = drive(w, frame(False, None), t, 0.5, dt=DT)
        self.assertEqual(w.stage, IDLE)
        self.assertFalse(w.trigger._need_fresh)
        t, _ = drive(w, frame(True, 'timer_title'), t, 2.0, dt=DT)
        self.assertEqual(w.stage, ARMED)
        self.assertEqual(len([txt for _, txt in w.log if 'СТАРТ' in txt]), before_starts)
        # После окончания cooldown (TITLE всё ещё висит) старт срабатывает.
        t, res = drive(w, frame(True, 'timer_title'), t, RETRY_COOLDOWN_S, dt=DT)
        self.assertEqual(w.stage, GAME)
        start_t = [lt for lt, txt in w.log if 'СТАРТ' in txt][-1]
        self.assertGreaterEqual(start_t, abort_t + RETRY_COOLDOWN_S - 1e-6)
        self.assertTrue(any('пауза' in txt and 'смены таблички' in txt
                            for _, txt in w.log))

    def test_end_banner_at_abort_boundary_wins_without_false_start(self):
        # Ровно на 15-й секунде без лута Session готов отметить ложный старт.
        # Если на этом же кадре табличка показывает «Спасайтесь!», END должен
        # выиграть чисто: без abort и без «ложный старт» в логе.
        w = make_watcher(after_game='exit', lock_mouse=True)
        start_mock(w, t=0.0)
        old = w.session
        self.assertEqual(w.stage, GAME)
        self.assertTrue(old.mouse_locked)
        t = 0.0
        with patch('darkcarnival.watcher.timer_state', return_value=trigger.OTHER):
            while t < 15.0 - 1e-9:
                w.update(frame(True, 'timer_digits'), t)
                t += DT
        self.assertEqual(w.stage, GAME)
        self.assertFalse(old.aborted)
        self.assertFalse(old.finished)
        self.assertEqual(w.games, 0)
        end_f = frame(True, 'timer_end')
        self.assertTrue(trigger.panel_visible(end_f))
        self.assertEqual(trigger.timer_state(end_f), END)
        with patch.object(old, 'update', wraps=old.update) as su:
            # Первый кадр END только запускает удержание: сессию не трогаем,
            # ложный старт на 15 с не срабатывает, но и конца игры ещё нет.
            res = w.update(end_f, 15.25)
            self.assertEqual(w.stage, GAME)
            self.assertFalse(old.aborted)
            self.assertFalse(old.finished)
            t = 15.25 + DT
            limit = 15.25 + END_HOLD_DRIVE
            while t < limit - 1e-9:
                res = w.update(end_f, t)
                t += DT
            su.assert_not_called()        # END обработан до Session.update
        self.assertFalse(old.aborted)
        self.assertTrue(old.finished)
        self.assertFalse(old.mouse_locked)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)
        self.assertTrue(w.finished)
        self.assertTrue(res.finished)
        self.assertTrue(res.paused)
        self.assertFalse(res.mouse_locked)
        texts = [txt for _, txt in w.log]
        self.assertFalse(any('ложный старт' in x for x in texts))
        ended = [x for x in texts if 'ИГРА ЗАКОНЧИЛАСЬ' in x]
        self.assertEqual(len(ended), 1)
        self.assertTrue(any('Спасайтесь!' in x for x in ended))

    def test_end_banner_between_timer_polls_wins_at_abort_boundary(self):
        # Сетка кадров 0.03 с не выровнена с опросом таймера раз в 0.2 с:
        # последний опрос — на 14.91, следующий был бы только на 15.12.
        # На 15.0 Session уже готов отметить ложный старт, но на кадре
        # «Спасайтесь!» — END обязан выиграть на не-опросном кадре.
        w = make_watcher(after_game='exit', lock_mouse=True)
        start_mock(w, t=0.0)
        old = w.session
        self.assertEqual(w.stage, GAME)
        self.assertTrue(old.mouse_locked)
        f_other = frame(True, None)
        self.assertEqual(trigger.timer_state(f_other), trigger.OTHER)
        t = 0.0
        while t < 14.99:
            w.update(f_other, t)
            t += 0.03
        self.assertAlmostEqual(t, 15.0, places=6)      # последний кадр был ~14.97
        self.assertAlmostEqual(w._timer_at, 14.91, places=6)
        self.assertLess(15.0 - w._timer_at, 0.2 - 1e-9)  # опрос на 15.0 НЕ должен был случиться
        self.assertFalse(old.aborted)
        self.assertFalse(old.finished)
        self.assertEqual(w.games, 0)
        end_f = frame(True, 'timer_end')
        self.assertTrue(trigger.panel_visible(end_f))
        self.assertEqual(trigger.timer_state(end_f), END)
        with patch.object(old, 'update', wraps=old.update) as su:
            # END обязан не дать Session.update отметить ложный старт; конец
            # игры наступает после удержания END_HOLD_S подряд.
            res = w.update(end_f, 15.0)
            self.assertEqual(w.stage, GAME)
            self.assertFalse(old.aborted)
            self.assertFalse(old.finished)
            t = 15.0 + DT
            limit = 15.0 + END_HOLD_DRIVE
            while t < limit - 1e-9:
                res = w.update(end_f, t)
                t += DT
            su.assert_not_called()        # END обработан до Session.update
        self.assertFalse(old.aborted)
        self.assertTrue(old.finished)
        self.assertFalse(old.mouse_locked)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)
        self.assertTrue(w.finished)
        self.assertTrue(res.finished)
        self.assertTrue(res.paused)
        self.assertFalse(res.mouse_locked)
        texts = [txt for _, txt in w.log]
        self.assertFalse(any('ложный старт' in x for x in texts))
        ended = [x for x in texts if 'ИГРА ЗАКОНЧИЛАСЬ' in x]
        self.assertEqual(len(ended), 1)
        self.assertTrue(any('Спасайтесь!' in x for x in ended))

    def test_abort_at_boundary_with_timer_other_still_resets_without_game(self):
        # Тот же не-опросный кадр на 15.0, но табличка OTHER (не END):
        # обычный ложный старт обязан сработать и не засчитать игру.
        w = make_watcher(after_game='wait', lock_mouse=True)
        start_mock(w, t=0.0)
        old = w.session
        f_other = frame(True, None)
        self.assertEqual(trigger.timer_state(f_other), trigger.OTHER)
        t = 0.0
        while t < 14.99:
            w.update(f_other, t)
            t += 0.03
        self.assertAlmostEqual(t, 15.0, places=6)
        self.assertAlmostEqual(w._timer_at, 14.91, places=6)
        self.assertEqual(w.stage, GAME)
        self.assertFalse(old.aborted)
        res = w.update(f_other, 15.0)
        self.assertTrue(old.aborted)
        self.assertFalse(old.finished)
        self.assertFalse(old.mouse_locked)
        self.assertEqual(w.games, 0)
        self.assertIsNone(w.last_game)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(w.trigger.stage, IDLE)
        self.assertIsNot(w.session, old)
        self.assertEqual(w.session.phase, PH_IDLE)
        self.assertFalse(w.session.mouse_locked)
        self.assertFalse(w.finished)
        self.assertFalse(res.finished)
        self.assertEqual(res.stage, IDLE)
        self.assertFalse(res.mouse_locked)
        texts = [txt for _, txt in w.log]
        self.assertTrue(any('ложный старт' in x for x in texts))
        self.assertFalse(any('Спасайтесь!' in x for x in texts))
        self.assertFalse(any('ИГРА ЗАКОНЧИЛАСЬ' in x for x in texts))

    def test_stale_result_is_refreshed_when_timer_pauses_session(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        start_mock(w, t=0.0)
        sess = w.session
        self.assertEqual(w.stage, GAME)
        self.assertTrue(sess.mouse_locked)
        self.assertFalse(sess.paused)
        sess.phase = PH_SHUFFLE
        sess.decoder.bursts = [dict(quality=1)]
        sess.decoder.in_burst = False
        # ровное серое поле: все крышки «на месте», волна не стартует
        f = np.full((810, 1440, 3), 100, np.uint8)
        f[40:260, 0:280] = _img('panel_tl.jpg')
        f[0:44, 656:784] = _img('timer_title.png')
        with patch('darkcarnival.watcher.timer_state', return_value=TITLE):
            r0 = w.update(f, 0.25)
        self.assertFalse(r0.paused)
        self.assertTrue(r0.mouse_locked)
        self.assertEqual(r0.phase, PH_SHUFFLE)
        with patch('darkcarnival.watcher.timer_state', return_value=DIGITS):
            r1 = w.update(f, 0.5)
            self.assertFalse(r1.paused)
            self.assertEqual(r1.phase, PH_SHUFFLE)
            self.assertTrue(r1.mouse_locked)
            # второй кадр DIGITS после TITLE запускает выбор → note_timer паузит
            res = w.update(f, 0.75)
        self.assertTrue(sess.paused)
        self.assertTrue(res.paused)
        self.assertFalse(res.mouse_locked)
        self.assertIn(res.phase, (PH_SETTLED, 'settled'))
        self.assertTrue(res.has_answer)
        self.assertFalse(res.finished)

    def test_real_end_fixture_with_panel_finishes_once_and_never_restarts_tracking(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        self.assertEqual(w.stage, GAME)
        old = w.session
        self.assertTrue(old.mouse_locked)
        end_f = frame(True, 'timer_end')
        self.assertTrue(trigger.panel_visible(end_f))
        self.assertEqual(trigger.timer_state(end_f), END)
        # END при видимой панели: опрос таймера раз в 0.2 с должен увидеть надпись
        res = None
        limit = t + 2.0
        while t < limit and w.games == 0:
            res = w.update(end_f, t)
            t += DT
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)
        self.assertTrue(old.finished)
        self.assertFalse(old.aborted)
        self.assertFalse(old.mouse_locked)
        new = w.session
        self.assertIsNot(new, old)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(res.stage, IDLE)
        self.assertEqual(res.phase, PH_IDLE)
        self.assertFalse(res.has_answer)
        self.assertFalse(res.finished)
        self.assertFalse(res.mouse_locked)
        texts = [txt for _, txt in w.log]
        self.assertEqual(len([x for x in texts if 'ИГРА ЗАКОНЧИЛАСЬ' in x]), 1)
        self.assertTrue(any('Спасайтесь!' in x for x in texts))
        # повторные кадры панели с END не запускают игру, но следующая игра может
        # начаться сразу с TITLE (без отсчёта) — панель + TITLE = старт новой сессии
        starts_before = len([x for x in texts if 'СТАРТ' in x])
        with patch.object(new, 'update', wraps=new.update) as su:
            t, r = drive(w, end_f, t, 2.0, dt=DT)
            self.assertEqual(w.stage, ARMED)
            self.assertNotEqual(w.stage, GAME)
            su.assert_not_called()
        self.assertIs(w.session, new)
        self.assertIsNone(new.triggered_at)
        self.assertFalse(new.mouse_locked)
        with patch.object(new, 'update', wraps=new.update) as su2:
            t, r = drive(w, frame(True, 'timer_title'), t, 1.0, dt=DT)
            self.assertEqual(w.stage, GAME)
            su2.assert_called()
        self.assertIs(w.session, new)
        self.assertIsNotNone(new.triggered_at)
        self.assertTrue(new.mouse_locked)
        self.assertEqual(w.games, 1)
        texts = [txt for _, txt in w.log]
        self.assertEqual(len([x for x in texts if 'СТАРТ' in x]), starts_before + 1)
        self.assertEqual(len([x for x in texts if 'ИГРА ЗАКОНЧИЛАСЬ' in x]), 1)

    # --- регрессии 2026-12-24: курсор на таймере и удержание END -----------
    def test_cursor_end_blip_shorter_than_hold_does_not_end_game(self):
        # 12-04-45 / 11-10-48: белый курсор поверх цифр «0:40» давал ложный
        # END на 0.17–0.22 с. Блип короче END_HOLD_S не должен завершать игру.
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        old = w.session
        self.assertEqual(w.stage, GAME)
        self.assertTrue(old.mouse_locked)
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            t, _ = drive(w, frame(False, None), t, 0.20, dt=DT)
        self.assertEqual(w.stage, GAME)
        self.assertIs(w.session, old)
        self.assertFalse(old.finished)
        self.assertFalse(old.aborted)
        self.assertTrue(old.mouse_locked)
        self.assertEqual(w.games, 0)
        self.assertFalse(any('Спасайтесь!' in x for _, x in w.log))
        self.assertFalse(any('ИГРА ЗАКОНЧИЛАСЬ' in x for _, x in w.log))
        # Блип закончился (снова DIGITS) — сессия жива и продолжает работу.
        with patch('darkcarnival.watcher.timer_state', return_value=DIGITS):
            t, res = drive(w, frame(False, None), t, 0.3, dt=DT)
        self.assertEqual(w.stage, GAME)
        self.assertIs(w.session, old)
        self.assertFalse(res.finished)
        self.assertEqual(res.stage, GAME)
        self.assertTrue(old.mouse_locked)

    def test_cursor_on_digits_features_never_end_session(self):
        # Полный путь Watcher→trigger.timer_state на реальных фичах кадров с
        # курсором из обоих реплеев (label, extent, dark, glyphs): не END.
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        old = w.session
        cursor_feats = [(0.365, 62, 0.609, 5), (0.365, 65, 0.640, 5),
                        (0.367, 68, 0.641, 5), (0.358, 75, 0.611, 5)]
        with patch.object(trigger, 'timer_features') as tf:
            for feat in cursor_feats:
                tf.return_value = feat
                self.assertNotEqual(trigger.timer_state(frame(True, 'timer_digits')), END, feat)
                t, res = drive(w, frame(True, 'timer_digits'), t, 0.4, dt=DT)
                self.assertEqual(w.stage, GAME, feat)
                self.assertIs(w.session, old, feat)
                self.assertFalse(old.finished, feat)
                self.assertEqual(w.games, 0, feat)
                self.assertEqual(res.stage, GAME, feat)
        self.assertFalse(any('Спасайтесь!' in x for _, x in w.log))

    def test_persistent_end_finishes_once_after_hold_and_returns_to_wait(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        old = w.session
        self.assertEqual(w.stage, GAME)
        # Меньше END_HOLD_S подряд — игра ещё не закончена.
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            t, _ = drive(w, frame(False, None), t, END_HOLD_S - DT, dt=DT)
        self.assertEqual(w.stage, GAME)
        self.assertIs(w.session, old)
        self.assertFalse(old.finished)
        self.assertEqual(w.games, 0)
        # Надпись держится дальше — ровно один конец игры и возврат в ожидание.
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            t, res = drive(w, frame(False, None), t, 2 * DT + 0.01, dt=DT)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)
        self.assertTrue(old.finished)
        self.assertFalse(old.aborted)
        self.assertFalse(old.mouse_locked)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(w.trigger.stage, IDLE)
        self.assertIsNot(w.session, old)
        self.assertEqual(w.session.phase, PH_IDLE)
        self.assertFalse(w.session.mouse_locked)
        self.assertFalse(w.finished)
        self.assertEqual(res.stage, IDLE)
        self.assertFalse(res.finished)
        self.assertFalse(res.mouse_locked)
        texts = [txt for _, txt in w.log]
        self.assertEqual(len([x for x in texts if 'ИГРА ЗАКОНЧИЛАСЬ' in x]), 1)
        self.assertTrue(any('Спасайтесь!' in x for x in texts))
        # Дальнейшие кадры END не завершают игру повторно и не стартуют её.
        t, _ = drive(w, frame(True, 'timer_end'), t, 2.0, dt=DT)
        self.assertEqual(w.games, 1)
        self.assertEqual(w.stage, ARMED)
        self.assertFalse(w.mouse_locked)
        texts = [txt for _, txt in w.log]
        self.assertEqual(len([x for x in texts if 'ИГРА ЗАКОНЧИЛАСЬ' in x]), 1)
        self.assertEqual(len([x for x in texts if 'СТАРТ' in x]), 1)

    def test_english_escape_end_fixture_finishes_after_hold(self):
        # Английская надпись «Escape!» (фикстура timer_end_en) — тоже END и
        # завершает игру после удержания END_HOLD_S.
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        old = w.session
        end_f = frame(_img('panel_en.jpg'), 'timer_end_en')
        self.assertEqual(trigger.timer_state(end_f), END)
        t, _ = drive(w, end_f, t, END_HOLD_S - DT)
        self.assertEqual(w.stage, GAME)
        self.assertFalse(old.finished)
        t, res = drive(w, end_f, t, 2 * DT + 0.01)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)
        self.assertTrue(old.finished)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(res.stage, IDLE)
        self.assertTrue(any('Спасайтесь!' in x for _, x in w.log))

    def test_end_hold_resets_when_end_interrupted(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t, _ = start_real(w)
        old = w.session
        # END 0.20 с, затем кадр DIGITS — серия прервана, счёт с нуля.
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            t, _ = drive(w, frame(False, None), t, 0.20, dt=DT)
        self.assertIsNotNone(w._end_since)
        self.assertEqual(w.stage, GAME)
        with patch('darkcarnival.watcher.timer_state', return_value=DIGITS):
            t, _ = drive(w, frame(False, None), t, DT, dt=DT)
        self.assertIsNone(w._end_since)
        self.assertEqual(w.stage, GAME)
        self.assertFalse(old.finished)
        # Снова END, но уже меньше END_HOLD_S — не конец.
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            t, _ = drive(w, frame(False, None), t, 0.20, dt=DT)
        self.assertEqual(w.stage, GAME)
        self.assertFalse(old.finished)
        self.assertEqual(w.games, 0)
        # Ещё немного END подряд — теперь удержание набрано.
        with patch('darkcarnival.watcher.timer_state', return_value=END):
            t, res = drive(w, frame(False, None), t, 2 * DT + 0.01, dt=DT)
        self.assertEqual(w.games, 1)
        self.assertEqual(w.stage, IDLE)
        self.assertTrue(old.finished)

    # --- автопродолжение после игры (wait) --------------------------------
    def test_invalid_after_game_values_behave_as_wait_across_games(self):
        # Битый/пустой/null after_game не должен останавливать наблюдение после
        # первой игры: ведём себя как в 'wait' и запускаем следующую игру.
        for bad in (None, '', 'bogus', 0, [], ' WAIT '):
            with self.subTest(after_game=bad):
                cfg = config.default_config()
                cfg['lock_mouse'] = True
                cfg['after_game'] = bad
                grid = Grid.from_config(cfg, 1440, 810)
                w = Watcher(grid, cfg, simulate=True, background=True)
                t, _ = start_real(w)
                self.assertEqual(w.stage, GAME)
                with patch('darkcarnival.watcher.timer_state', return_value=END):
                    t, res = drive(w, frame(False, None), t + 0.3, END_HOLD_DRIVE)
                self.assertEqual(w.games, 1)
                self.assertEqual(w.stage, IDLE)
                self.assertFalse(res.finished)
                self.assertFalse(w.finished)
                self.assertEqual(w.trigger.stage, IDLE)
                # следующая игра стартует как обычно, без cooldown/need_fresh
                self.assertFalse(w.trigger._need_fresh)
                self.assertLessEqual(w.trigger.retry_cooldown_left, 0.0)
                t, res2 = start_real(w, t)
                self.assertEqual(w.stage, GAME)
                self.assertEqual(res2.stage, GAME)
                self.assertTrue(w.session.mouse_locked)
                self.assertFalse(w.finished)

    def test_wait_mode_runs_many_games_automatically_without_stopping(self):
        w = make_watcher(after_game='wait', lock_mouse=True)
        t = 0.0
        for n in range(1, 4):
            t, res = start_real(w, t)
            self.assertEqual(w.stage, GAME, n)
            self.assertEqual(res.stage, GAME, n)
            self.assertEqual(w.games, n - 1, n)
            self.assertTrue(w.session.mouse_locked, n)
            with patch('darkcarnival.watcher.timer_state', return_value=END):
                t, res = drive(w, frame(False, None), t + 0.3, END_HOLD_DRIVE)
            self.assertEqual(w.games, n, n)
            self.assertEqual(w.stage, IDLE, n)
            self.assertEqual(res.stage, IDLE, n)
            self.assertFalse(res.finished, n)
            self.assertFalse(w.finished, n)
            self.assertEqual(w.trigger.stage, IDLE, n)
            self.assertFalse(w.trigger._need_fresh, n)
            self.assertLessEqual(w.trigger.retry_cooldown_left, 0.0, n)
            self.assertEqual(w.session.phase, PH_IDLE, n)
            self.assertFalse(w.session.mouse_locked, n)
            self.assertFalse(w.session.paused, n)
        starts = [txt for _, txt in w.log if 'СТАРТ' in txt]
        ends = [txt for _, txt in w.log if 'ИГРА ЗАКОНЧИЛАСЬ' in txt]
        self.assertEqual(len(starts), 3)
        self.assertEqual(len(ends), 3)
        # и после третьей игры четвёртая стартует так же автоматически
        t, res = start_real(w, t)
        self.assertEqual(w.stage, GAME)
        self.assertEqual(w.games, 3)
        self.assertFalse(w.finished)
        self.assertEqual(len([txt for _, txt in w.log if 'СТАРТ' in txt]), 4)

    def test_finished_session_outside_game_resets_to_wait(self):
        # Защита от «мёртвой» сессии: если сессия завершилась, пока watcher не
        # в GAME, в wait она заменяется новой, а не блокирует следующую игру.
        w = make_watcher(after_game='wait', lock_mouse=True)
        old = w.session
        old._finish('внешнее завершение')
        self.assertEqual(w.stage, IDLE)
        res = w.update(frame(False, None), 0.1)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)
        self.assertIsNot(w.session, old)
        self.assertFalse(w.session.finished)
        self.assertEqual(w.stage, IDLE)
        self.assertEqual(res.stage, IDLE)
        self.assertFalse(res.finished)
        self.assertFalse(w.finished)
        self.assertEqual(w.trigger.stage, IDLE)
        # следующая игра стартует без ограничений
        t, res2 = start_real(w, 0.2)
        self.assertEqual(w.stage, GAME)
        self.assertEqual(res2.stage, GAME)
        self.assertEqual(w.games, 1)

    def test_finished_session_outside_game_exit_mode_finishes(self):
        w = make_watcher(after_game='exit', lock_mouse=True)
        old = w.session
        old._finish('внешнее завершение')
        res = w.result()
        self.assertTrue(w.finished)
        self.assertTrue(res.finished)
        self.assertEqual(w.games, 1)
        self.assertIs(w.last_game, old)


if __name__ == '__main__':
    unittest.main()
