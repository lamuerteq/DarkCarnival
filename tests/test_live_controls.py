"""Live adapter safety paths without capture, GUI or Windows."""
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from darkcarnival import config, console
from darkcarnival.main import (
    LiveRunner, TRACKED_PHASES, TRACKER_MIN_INTERVAL_S,
    _live_should_finish, _update_check_start, _update_notice,
)
from darkcarnival.session import (
    DROP, IDLE as PH_IDLE, OPENING, REVEAL, SETTLED, SHUFFLE,
)
from darkcarnival.trigger import ARMED, GAME
from darkcarnival.vision import Grid
from darkcarnival.watcher import Watcher


class FakeTracker:
    """Counting CrateTracker stand-in with real reset()/state semantics."""

    def __init__(self):
        self.state = self._empty()
        self.updates = []
        self.resets = 0

    @staticmethod
    def _empty():
        return SimpleNamespace(points={}, sides={}, count=0, homography=None)

    def reset(self):
        self.resets += 1
        self.state = self._empty()

    def update(self, frame):
        n = len(self.updates)
        self.updates.append(frame)
        self.state = SimpleNamespace(
            points={0: (10.0 + n, 20.0)}, sides={0: 30.0},
            count=1, homography=None,
        )
        return self.state


class FakeInputLock:
    """Recording stand-in for MouseLock (no Windows hooks)."""

    def __init__(self, locked=False, last_reason='ready', on_unlock=None):
        self.locked = locked
        self.last_reason = last_reason
        self.on_unlock = on_unlock
        self.calls = []

    def lock(self):
        self.calls.append(('lock',))
        self.locked = True
        self.last_reason = 'locked'
        return True

    def unlock(self, reason=''):
        self.calls.append(('unlock', reason))
        self.locked = False
        self.last_reason = reason
        if self.on_unlock is not None:
            self.on_unlock(reason)
        return True

    def heartbeat(self):
        self.calls.append(('heartbeat',))

    def close(self):
        self.calls.append(('close',))
        self.locked = False
        self.last_reason = 'closed'


class LiveControlTests(unittest.TestCase):
    def make(self):
        runner = LiveRunner.__new__(LiveRunner)
        runner.cfg = config.default_config()
        runner.grid = Grid.from_config(runner.cfg, 1440, 810)
        runner.watcher = Watcher(runner.grid, runner.cfg, simulate=True, background=True)
        runner.watcher.stage = GAME
        runner._wall_session = None
        runner.session.t = 4.5
        runner.session._lock()
        runner.inputlock = Mock(locked=False, last_reason='f8')
        runner._lock_requested = True
        runner._mutex = threading.Lock()
        runner._stop = threading.Event()
        runner._thread = None
        runner._t0 = None
        runner._unlocked_wall = None
        runner._f8_pause_at = -1e9
        runner.result = runner.watcher.result()
        runner.cap = Mock()
        return runner

    def test_hook_f8_and_ui_f8_do_not_resume_same_press(self):
        runner = self.make()
        with patch('darkcarnival.main.os.name', 'nt'), patch('darkcarnival.main.time.monotonic', return_value=10):
            runner.maintenance()
            runner.toggle_pause()
        self.assertTrue(runner.paused)
        self.assertFalse(runner.session.mouse_locked)

    def test_fallback_close_even_without_capture_frames(self):
        runner = self.make()
        runner.cfg['after_game'] = 'exit'
        with patch('darkcarnival.main.os.name', 'nt'), patch('darkcarnival.main.time.monotonic', return_value=10):
            runner.maintenance()
        with patch('darkcarnival.main.time.monotonic', return_value=71):
            runner.maintenance()
        self.assertTrue(runner.result.finished)
        self.assertTrue(runner.live_done())
        self.assertTrue(runner.watcher.finished)

    def test_fallback_close_in_wait_mode_returns_to_idle(self):
        runner = self.make()
        with patch('darkcarnival.main.os.name', 'nt'), patch('darkcarnival.main.time.monotonic', return_value=10):
            runner.maintenance()
        with patch('darkcarnival.main.time.monotonic', return_value=71):
            runner.maintenance()
        self.assertFalse(runner.result.finished)
        self.assertEqual(runner.stage, 'idle')
        self.assertFalse(runner.session.mouse_locked)
        self.assertFalse(runner.live_done())
        self.assertFalse(runner.watcher.finished)
        # В wait конец игры никогда не считается завершением наблюдения.
        self.assertFalse(_live_should_finish(runner.cfg, runner))
        # Сессия заменена новой — можно принимать следующую игру.
        self.assertEqual(runner.watcher.games, 1)
        self.assertEqual(runner.watcher.trigger.stage, 'idle')
        self.assertFalse(runner.watcher.trigger._need_fresh)
        self.assertLessEqual(runner.watcher.trigger.retry_cooldown_left, 0.0)

    def test_wait_mode_stale_finished_session_recovers_on_maintenance(self):
        # Сессия завершилась «снаружи» (например, таймер без кадров), а в
        # runner.result мог остаться старый finished=True: maintenance обязан
        # вернуть watcher в ожидание, а не оставить live завершённым.
        runner = self.make()
        runner.watcher.stage = GAME
        old = runner.session
        old._finish('внешнее завершение')
        runner.result = old.result()
        self.assertTrue(runner.result.finished)
        with patch('darkcarnival.main.os.name', 'nt'), \
                patch('darkcarnival.main.time.monotonic', return_value=10):
            runner.maintenance()
        self.assertFalse(runner.result.finished)
        self.assertEqual(runner.stage, 'idle')
        self.assertIsNot(runner.session, old)
        self.assertFalse(runner.session.finished)
        self.assertEqual(runner.watcher.games, 1)
        self.assertFalse(runner.live_done())
        self.assertFalse(_live_should_finish(runner.cfg, runner))

    def test_live_should_finish_in_wait_ignores_finished_flags(self):
        runner = self.make()
        runner.result.finished = True
        runner.watcher.finished = True
        self.assertFalse(_live_should_finish(runner.cfg, runner))
        self.assertFalse(_live_should_finish({'after_game': 'bogus'}, runner))
        self.assertTrue(_live_should_finish({'after_game': 'exit'}, runner))
        self.assertTrue(_live_should_finish({'after_game': 'menu'}, runner))
        # после возврата флага watcher.finished=False решает watcher, а не
        # устаревший runner.result.finished
        runner.watcher.finished = False
        runner.result.finished = True
        self.assertFalse(_live_should_finish({'after_game': 'exit'}, runner))

    def test_f8_while_waiting_does_not_pause_watching(self):
        runner = self.make()
        runner.session.toggle_pause()          # unlock the test lock
        runner.watcher.stage = 'idle'
        runner.toggle_pause()
        self.assertEqual(runner.watcher.stage, 'idle')

    def test_stop_closes_lock_before_capture(self):
        runner = self.make()
        calls = []
        runner.inputlock.close.side_effect = lambda: calls.append('unlock')
        runner.cap.stop.side_effect = lambda: calls.append('capture')
        runner.stop()
        self.assertEqual(calls, ['unlock', 'capture'])

    def test_decode_exception_closes_lock(self):
        runner = self.make()
        runner.cap.latest_with_seq.return_value = (np.zeros((10, 10, 3), np.uint8), 1, 0)
        runner._loop()
        self.assertIn('не совпадает', runner.error)
        self.assertTrue(runner.paused)
        self.assertFalse(runner.session.mouse_locked)
        runner.inputlock.close.assert_called()

    def test_ui_f8_race_pauses_once_then_second_press_resumes(self):
        runner = self.make()
        runner._active = True
        clock = [100.0]
        race = {'fired': False}

        def decoder_loop_syncs_after_ui_unlock(reason):
            if reason == 'F8' and not race['fired']:
                race['fired'] = True
                # Simulate the decoder loop entering _sync_lock right after
                # the UI unlock used to overwrite the hook's 'f8' reason.
                runner._sync_lock()

        fake = FakeInputLock(locked=False, last_reason='f8',
                             on_unlock=decoder_loop_syncs_after_ui_unlock)
        runner.inputlock = fake
        with patch('darkcarnival.main.os.name', 'nt'), \
                patch('darkcarnival.main.time.monotonic', side_effect=lambda: clock[0]):
            runner.toggle_pause()
        self.assertTrue(race['fired'])
        self.assertTrue(runner.paused)
        self.assertFalse(runner.session.mouse_locked)
        self.assertFalse(runner._lock_requested)
        self.assertFalse(fake.locked)
        self.assertTrue(runner.result.paused)

        clock[0] += 1.0
        with patch('darkcarnival.main.os.name', 'nt'), \
                patch('darkcarnival.main.time.monotonic', side_effect=lambda: clock[0]):
            runner.toggle_pause()
        self.assertFalse(runner.paused)
        self.assertFalse(runner.session.mouse_locked)
        self.assertFalse(runner._lock_requested)
        self.assertFalse(fake.locked)
        self.assertFalse(runner.result.paused)

    def test_invalid_fps_config_still_closes_inputlock(self):
        runner = self.make()
        runner.cfg['fps'] = 'not-a-number'
        runner._loop()
        self.assertIn('ValueError', runner.error)
        self.assertTrue(runner.paused)
        self.assertFalse(runner.session.mouse_locked)
        runner.inputlock.close.assert_called_once()

    # ------------------------------------------------------------------
    # ESP crate tracker is opt-in and updated per processed frame
    def test_live_runner_default_creates_no_crate_tracker(self):
        cfg = config.default_config()
        cfg['lock_mouse'] = False
        runner = LiveRunner((0, 0, 1440, 810), cfg, background=True)
        try:
            self.assertIsNone(runner.tracker)
            self.assertIsNone(runner.tracker_state)
        finally:
            runner.inputlock.close()

    def test_live_runner_track_crates_creates_tracker_and_updates_state(self):
        cfg = config.default_config()
        cfg['lock_mouse'] = False
        empty = SimpleNamespace(points={}, sides={}, count=0, homography=None)
        drawn = SimpleNamespace(points={5: (120.0, 240.0)}, sides={5: 30.0},
                                count=1, homography=None)
        fake_tracker = Mock()
        fake_tracker.state = empty
        fake_tracker.update.return_value = drawn
        with patch('darkcarnival.main.CrateTracker',
                   return_value=fake_tracker) as tracker_cls:
            runner = LiveRunner((10, 20, 1440, 810), cfg, background=True,
                                track_crates=True)
        try:
            tracker_cls.assert_called_once_with(runner.grid)
            self.assertIs(runner.tracker, fake_tracker)
            self.assertIs(runner.tracker_state, empty)
            fake_tracker.update.assert_not_called()

            runner._active = True
            runner._active_since = 0.0
            runner._t0 = None
            runner._stop = threading.Event()
            runner._mutex = threading.Lock()
            runner._thread = None
            runner._lock_requested = False
            runner._wall_session = None
            runner._unlocked_wall = None
            runner._f8_pause_at = -1e9
            runner.inputlock = Mock(locked=False, last_reason='ready')
            runner.watcher.stage = GAME
            runner.watcher.session.phase = SHUFFLE
            runner.watcher.update = Mock(return_value=runner.watcher.result())
            runner.result = runner.watcher.result()
            runner._loop_heartbeat = -123.0
            frame = np.zeros((810, 1440, 3), np.uint8)
            seq = {'n': 0}

            def latest():
                if seq['n'] == 0:
                    seq['n'] += 1
                    return frame, 1, time.perf_counter()
                return None, -1, 0.0

            runner.cap = Mock()
            runner.cap.error = None
            runner.cap.alive.return_value = True
            runner.cap.latest_with_seq.side_effect = latest
            th = threading.Thread(target=runner._loop, daemon=True)
            th.start()
            deadline = time.monotonic() + 1.0
            while runner.tracker_state is not drawn and time.monotonic() < deadline:
                time.sleep(0.005)
            runner._stop.set()
            th.join(timeout=1.0)
            self.assertFalse(th.is_alive())
            self.assertIsNone(runner.error)
            fake_tracker.update.assert_called_once()
            self.assertIs(fake_tracker.update.call_args[0][0], frame)
            self.assertIs(runner.tracker_state, drawn)
        finally:
            runner.inputlock.close()

    def test_new_runner_without_tracker_attr_still_decodes_frames(self):
        runner = self.make()
        self.assertFalse(hasattr(runner, 'tracker'))
        runner._active = True
        runner._active_since = 0.0
        runner._t0 = None
        frame = np.zeros((810, 1440, 3), np.uint8)
        seq = {'n': 0}

        def latest():
            if seq['n'] == 0:
                seq['n'] += 1
                return frame, 1, time.perf_counter()
            return None, -1, 0.0

        runner.cap.latest_with_seq.side_effect = latest
        runner.watcher.update = Mock(return_value=runner.result)
        th = threading.Thread(target=runner._loop, daemon=True)
        th.start()
        deadline = time.monotonic() + 1.0
        while not runner.watcher.update.called and time.monotonic() < deadline:
            time.sleep(0.005)
        runner._stop.set()
        th.join(timeout=1.0)
        runner.watcher.update.assert_called_once()
        self.assertFalse(hasattr(runner, 'tracker_state'))

    def test_loop_uses_high_capture_fps_in_armed(self):
        # ARMED: захват до 60 к/с (min(game_fps, 60)), чтобы короткий TITLE
        # в 2 кадра при 60 к/с не проскакивал между кадрами.
        runner = self.make()
        runner.watcher.stage = ARMED
        runner._active = True
        runner._active_since = 0.0
        runner._t0 = None
        frame = np.zeros((810, 1440, 3), np.uint8)
        seq = {'n': 0}

        def latest():
            if seq['n'] == 0:
                seq['n'] += 1
                return frame, 1, time.perf_counter()
            return None, -1, 0.0

        runner.cap = Mock()
        runner.cap.error = None
        runner.cap.fps = 4
        runner.cap.alive.return_value = True
        runner.cap.latest_with_seq.side_effect = latest
        runner.watcher.update = Mock(return_value=runner.result)
        th = threading.Thread(target=runner._loop, daemon=True)
        th.start()
        deadline = time.monotonic() + 1.0
        while not runner.watcher.update.called and time.monotonic() < deadline:
            time.sleep(0.005)
        fps_seen = runner.cap.fps
        runner._stop.set()
        th.join(timeout=1.0)
        self.assertFalse(th.is_alive())
        self.assertEqual(fps_seen, 60)
        runner.watcher.update.assert_called_once()

    # ------------------------------------------------------------------
    # ESP crate tracker gating by phase/stage and ~30 Hz throttling
    def _tracker_runner(self, phase=SHUFFLE, stage=GAME):
        runner = self.make()
        runner.tracker = FakeTracker()
        runner.tracker_state = runner.tracker.state
        runner._last_tracker_t = -1e9
        runner.watcher.stage = stage
        runner.watcher.session.phase = phase
        return runner

    def test_tracked_phases_constant(self):
        self.assertEqual(TRACKED_PHASES, frozenset({DROP, SHUFFLE, SETTLED, OPENING}))
        self.assertNotIn(PH_IDLE, TRACKED_PHASES)
        self.assertNotIn(REVEAL, TRACKED_PHASES)
        self.assertGreater(TRACKER_MIN_INTERVAL_S, 0.0)
        self.assertAlmostEqual(TRACKER_MIN_INTERVAL_S, 1.0 / 30.0)

    def test_tracker_skipped_outside_game_and_tracked_phases(self):
        runner = self._tracker_runner(phase=PH_IDLE, stage=GAME)
        frame = object()
        runner._update_tracker(frame, 0.0)
        runner._update_tracker(frame, 0.1)
        self.assertEqual(runner.tracker.updates, [])
        self.assertEqual(runner.tracker.resets, 0)

        # REVEAL: лута/ящиков ещё нет — трекер не зовём
        runner.session.phase = REVEAL
        runner._update_tracker(frame, 0.2)
        self.assertEqual(runner.tracker.updates, [])

        # даже в фазе с ящиками вне GAME (ARMED/IDLE) трекер не зовём
        runner.session.phase = SHUFFLE
        for stage in (ARMED, PH_IDLE, 'armed', 'idle'):
            runner.watcher.stage = stage
            runner._update_tracker(frame, 0.3)
        self.assertEqual(runner.tracker.updates, [])

        # GAME + drop/shuffle/settled/opening — трекер обновляется
        runner.watcher.stage = GAME
        for i, ph in enumerate((DROP, SHUFFLE, SETTLED, OPENING)):
            runner.session.phase = ph
            runner._update_tracker(frame, 10.0 * (i + 1))
            self.assertEqual(len(runner.tracker.updates), i + 1, ph)
        self.assertEqual(runner.tracker_state.points, {0: (13.0, 20.0)})

    def test_tracker_resets_once_on_leaving_tracked_phase(self):
        runner = self._tracker_runner(phase=SHUFFLE)
        runner._update_tracker('f1', 0.0)
        self.assertEqual(len(runner.tracker.updates), 1)
        self.assertTrue(runner.tracker_state.points)

        # ушли в reveal: один reset, состояние пустое, дальше reset не повторяется
        runner.session.phase = REVEAL
        runner._update_tracker('f2', 0.5)
        self.assertEqual(runner.tracker.resets, 1)
        self.assertEqual(runner.tracker_state.points, {})
        self.assertIs(runner.tracker_state, runner.tracker.state)
        self.assertEqual(len(runner.tracker.updates), 1)
        for frame in ('f3', 'f4'):
            runner._update_tracker(frame, 0.6)
        self.assertEqual(runner.tracker.resets, 1)
        self.assertEqual(len(runner.tracker.updates), 1)

        # при возврате в отслеживаемую фазу первый же кадр обновляет трекер
        runner.session.phase = DROP
        runner._update_tracker('f5', 0.61)
        self.assertEqual(len(runner.tracker.updates), 2)
        self.assertIs(runner.tracker.updates[-1], 'f5')
        self.assertTrue(runner.tracker_state.points)

        # вышли и вернулись меньше чем через 1/30 с — всё равно обновляем сразу
        runner.session.phase = REVEAL
        runner._update_tracker('f6', 0.615)
        self.assertEqual(runner.tracker.resets, 2)
        runner.session.phase = SHUFFLE
        runner._update_tracker('f7', 0.616)
        self.assertEqual(len(runner.tracker.updates), 3)
        self.assertIs(runner.tracker.updates[-1], 'f7')

    def test_tracker_throttled_to_30hz_and_reuses_last_state(self):
        runner = self._tracker_runner(phase=SHUFFLE)
        runner._update_tracker('f0', 0.0)          # первый кадр — сразу
        self.assertEqual(len(runner.tracker.updates), 1)

        # между обновлениями состояние переиспользуется, reset не зовётся
        state_before = runner.tracker_state
        runner._update_tracker('f_throttled', 0.001)
        self.assertEqual(len(runner.tracker.updates), 1)
        self.assertIs(runner.tracker_state, state_before)
        self.assertEqual(runner.tracker.resets, 0)

        runner._update_tracker('f1', 0.016)
        self.assertEqual(len(runner.tracker.updates), 1)   # 16 мс < 33.3 мс
        runner._update_tracker('f2', 0.034)
        self.assertEqual(len(runner.tracker.updates), 2)   # 34 мс >= 33.3 мс
        self.assertEqual(runner.tracker.updates[-1], 'f2')
        state_after = runner.tracker_state
        self.assertIsNot(state_after, state_before)
        # на пропущенном кадре состояние то же самое (не сбрасывается)
        runner._update_tracker('f2b', 0.050)
        runner._update_tracker('f2c', 0.060)
        self.assertEqual(len(runner.tracker.updates), 2)
        self.assertIs(runner.tracker_state, state_after)
        self.assertEqual(runner.tracker.resets, 0)

        # 60 fps в течение секунды: ровно 30 обновлений трекера (каждый 2-й кадр)
        runner2 = self._tracker_runner(phase=SHUFFLE)
        for i in range(60):
            runner2._update_tracker(f'f{i}', i / 60.0)
        self.assertEqual(len(runner2.tracker.updates), 30)
        self.assertEqual(runner2.tracker.resets, 0)
        self.assertEqual(runner2.tracker.updates[-1], 'f58')

    def test_loop_gates_and_throttles_tracker_over_frames(self):
        runner = self._tracker_runner(phase=PH_IDLE)
        runner._active = True
        runner._active_since = 0.0
        runner._t0 = None
        frames = [np.zeros((810, 1440, 3), np.uint8) for _ in range(10)]
        base = 100.0
        # 2 кадра IDLE (t=0.00, 0.02), затем 8 кадров SHUFFLE (t=0.04..0.18, шаг 20 мс)
        plan = [(frames[i], i + 1, base + i * 0.02) for i in range(10)]
        seen_t = []

        def fake_watcher_update(frame, t):
            seen_t.append(t)
            if t >= 0.04 - 1e-9:
                runner.session.phase = SHUFFLE
            return runner.result

        runner.watcher.update = Mock(side_effect=fake_watcher_update)

        def latest():
            if not plan:
                return None, -1, 0.0
            return plan.pop(0)

        runner.cap.latest_with_seq.side_effect = latest
        runner.inputlock.close = Mock()
        th = threading.Thread(target=runner._loop, daemon=True)
        th.start()
        deadline = time.monotonic() + 2.0
        while runner.watcher.update.call_count < 10 and time.monotonic() < deadline:
            time.sleep(0.002)
        runner._stop.set()
        th.join(timeout=1.0)
        self.assertFalse(th.is_alive())
        self.assertIsNone(getattr(runner, 'error', None))
        self.assertEqual(runner.watcher.update.call_count, 10)
        self.assertEqual(len(seen_t), 10)
        # IDLE-кадры трекер не трогали; в SHUFFLE (t=0.04..0.18) обновления
        # на 0.04, 0.08, 0.12, 0.16 -> 4 вызова, состояние переиспользуется
        self.assertEqual(len(runner.tracker.updates), 4)
        self.assertIs(runner.tracker.updates[0], frames[2])
        self.assertIs(runner.tracker.updates[-1], frames[8])
        self.assertEqual(runner.tracker.resets, 0)
        self.assertIs(runner.tracker_state, runner.tracker.state)
        self.assertTrue(runner.tracker_state.points)


class UpdateCheckLiveControlTests(unittest.TestCase):
    def setUp(self):
        p = patch('darkcarnival.main._UPDATE_HANDLE', None)
        p.start()
        self.addCleanup(p.stop)

    def test_start_check_called_once_when_enabled_not_called_when_disabled(self):
        class Handle:
            def notice(self):
                return None

        handle = Handle()
        with patch('darkcarnival.updater.start_check', return_value=handle) as sc:
            cfg = config.default_config()
            self.assertTrue(cfg['check_updates'])
            self.assertIs(_update_check_start(cfg), handle)
            self.assertIs(_update_check_start(cfg), handle)
            sc.assert_called_once_with()
        off = config.default_config()
        off['check_updates'] = False
        with patch('darkcarnival.main._UPDATE_HANDLE', None), \
                patch('darkcarnival.updater.start_check') as sc2:
            self.assertIsNone(_update_check_start(off))
            self.assertIsNone(_update_notice(off))
        sc2.assert_not_called()

    def test_start_check_is_fail_silent(self):
        class Broken:
            def notice(self):
                raise ValueError('boom')

        with patch('darkcarnival.main._UPDATE_HANDLE', Broken()):
            self.assertIsNone(_update_notice())
            self.assertIsNone(_update_notice(config.default_config()))
        with patch('darkcarnival.updater.start_check', side_effect=OSError('net')):
            self.assertIsNone(_update_check_start(config.default_config()))

    def test_console_update_line_plain_text_and_empty(self):
        line = console.update_line('Доступно обновление: v1.2.4 — https://example.test')
        plain = console._ANSI.sub('', line)
        self.assertIn('Доступно обновление: v1.2.4', plain)
        self.assertIn('https://example.test', plain)
        self.assertEqual(console.update_line(''), '')
        self.assertEqual(console.update_line(None), '')


if __name__ == '__main__':
    unittest.main()
