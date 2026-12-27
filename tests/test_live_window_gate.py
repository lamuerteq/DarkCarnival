"""Живой режим: только окно Dota 2; вне фокуса кадры не разбираются."""
import io
import threading
import time
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from darkcarnival import config, main as main_mod, updater
from darkcarnival.main import (
    LiveRunner, _can_start_runner, _capture_dead, _cycle_display_mode,
    _display_mode, _display_mode_label, _dota_window, _drop_runner,
    _esc_quits_live, _f8_edge, _grid_focused, _grid_visible, _live_should_finish,
    _log_printer, _missing_wait_text, _overlay_visible, _presence_only,
    _presence_text, _replace_capture, _run_live_until_stopped, _runner_dead,
    _startup_wait_line, _switch_flush, _update_active, _update_check_start,
    _update_notice, _updates_enabled, _wait_for_dota_window, _window_focus,
    _window_status, banner, menu, run_live,
)
from darkcarnival.trigger import ARMED, GAME, IDLE
from darkcarnival.vision import Grid
from darkcarnival.watcher import Watcher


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


class LiveWindowGateTests(unittest.TestCase):
    def make(self):
        runner = LiveRunner.__new__(LiveRunner)
        runner.cfg = config.default_config()
        runner.grid = Grid.from_config(runner.cfg, 1440, 810)
        runner.watcher = Watcher(runner.grid, runner.cfg, simulate=True, background=True)
        runner.watcher.stage = 'game'
        runner._wall_session = None
        runner.session.t = 4.5
        runner.session._lock()
        runner.inputlock = Mock(locked=False, last_reason='ready')
        runner._lock_requested = True
        runner._mutex = threading.Lock()
        runner._stop = threading.Event()
        runner._thread = None
        runner._t0 = None
        runner._unlocked_wall = None
        runner._f8_pause_at = -1e9
        runner.result = runner.watcher.result()
        runner.cap = Mock()
        runner.cap.fps = 60
        runner._active = False
        runner._active_since = 0.0
        runner.fps = 10.0
        runner.error = None
        runner._loop_heartbeat = time.monotonic()
        return runner

    def test_dota_window_missing_is_not_fullscreen(self):
        with patch('darkcarnival.capture.find_game_window', return_value=None):
            self.assertEqual(_dota_window({'window_title': 'Dota 2'}), (None, None))

    def test_dota_window_returns_client_rect(self):
        with patch('darkcarnival.capture.find_game_window', return_value=(7, 10, 20, 1440, 810)):
            self.assertEqual(_dota_window({'window_title': 'Dota 2'}), (7, (10, 20, 1440, 810)))

    def test_focus_loss_unlocks_and_pauses_game(self):
        runner = self.make()
        runner.set_active(True)
        self.assertTrue(runner._active)
        runner.set_active(False)
        self.assertFalse(runner._active)
        runner.inputlock.unlock.assert_called_with('окно Dota не в фокусе')
        self.assertTrue(runner.session.paused)
        self.assertFalse(runner.session.mouse_locked)
        self.assertFalse(runner._lock_requested)
        self.assertTrue(runner.result.paused)

    def test_inactive_loop_skips_all_frames(self):
        runner = self.make()
        runner._active = False
        runner.cap.latest_with_seq.return_value = (np.zeros((810, 1440, 3), np.uint8), 1, time.perf_counter())
        runner.inputlock.close = Mock()
        runner.watcher.update = Mock()
        th = threading.Thread(target=runner._loop, daemon=True)
        th.start()
        time.sleep(0.08)
        runner._stop.set()
        th.join(timeout=1.0)
        runner.watcher.update.assert_not_called()
        self.assertEqual(runner.cap.fps, 4)
        self.assertFalse(runner.session.paused)

    def test_frames_captured_before_focus_return_are_skipped(self):
        runner = self.make()
        runner._active = True
        runner._active_since = 100.0
        runner.cap.latest_with_seq.return_value = (np.zeros((810, 1440, 3), np.uint8), 1, 50.0)
        runner.inputlock.close = Mock()
        runner.watcher.update = Mock(return_value=runner.result)
        th = threading.Thread(target=runner._loop, daemon=True)
        th.start()
        time.sleep(0.06)
        runner._stop.set()
        th.join(timeout=1.0)
        runner.watcher.update.assert_not_called()

    # ------------------------------------------------------------------
    # Bug 8: grid window visibility in IDLE / ARMED / GAME
    def test_grid_visible_only_in_game_or_with_answer(self):
        no = SimpleNamespace(has_answer=False)
        yes = SimpleNamespace(has_answer=True)
        self.assertFalse(_grid_visible(True, IDLE, no))
        self.assertFalse(_grid_visible(True, ARMED, no))
        self.assertTrue(_grid_visible(True, GAME, no))
        self.assertFalse(_grid_visible(False, GAME, no))
        self.assertFalse(_grid_visible(False, GAME, yes))
        self.assertTrue(_grid_visible(True, IDLE, yes))
        self.assertFalse(_grid_visible(True, ARMED, None))

    # ------------------------------------------------------------------
    # Bug 2: focal loss race with lock acquisition under _mutex
    def test_focus_loss_during_lock_acquisition_releases_physical_mouse(self):
        runner = self.make()
        race = {'fired': False}

        def decoder_locks_after_ui_unlock(reason):
            if reason == 'окно Dota не в фокусе' and not race['fired']:
                race['fired'] = True
                # Decoder loop already saw session.mouse_locked=True and now
                # acquires the physical lock; old code did unlock outside mutex
                # and then never unlocked after entering the mutex.
                runner._apply_lock()

        fake = FakeInputLock(locked=False, on_unlock=decoder_locks_after_ui_unlock)
        runner.inputlock = fake
        runner.set_active(True)
        runner._lock_requested = False       # loop is about to lock for mouse_locked=True
        runner.set_active(False)
        self.assertTrue(race['fired'])
        self.assertFalse(fake.locked)
        self.assertIn(('unlock', 'окно Dota не в фокусе'), fake.calls)
        self.assertFalse(runner._active)
        self.assertTrue(runner.session.paused)
        self.assertFalse(runner.session.mouse_locked)
        self.assertFalse(runner._lock_requested)

    def test_apply_lock_refuses_to_lock_while_inactive(self):
        runner = self.make()
        fake = FakeInputLock()
        runner.inputlock = fake
        runner._active = False
        runner.session.mouse_locked = True
        runner._lock_requested = False
        runner._apply_lock()
        self.assertFalse(fake.locked)
        self.assertNotIn(('lock',), fake.calls)

    # ------------------------------------------------------------------
    # Bug 3: foreground check helper called every tick
    def test_only_dota_focus_enables_live_capture(self):
        with patch('darkcarnival.main.capture.window_active', return_value=True) as wa, \
                patch('darkcarnival.main._grid_focused', return_value=False):
            self.assertTrue(_window_focus(0x100))
            wa.assert_called_once_with(0x100)
        with patch('darkcarnival.main.capture.window_active', return_value=False), \
                patch('darkcarnival.main._grid_focused', return_value=True) as gf:
            self.assertFalse(_window_focus(0x100))
            gf.assert_not_called()
        with patch('darkcarnival.main.capture.window_active', return_value=False), \
                patch('darkcarnival.main._grid_focused', return_value=False):
            self.assertFalse(_window_focus(0x100))
        with patch('darkcarnival.main.capture.window_active',
                   side_effect=OSError('boom')), \
                patch('darkcarnival.main._grid_focused', return_value=True):
            self.assertFalse(_window_focus(0x100))
        with patch('darkcarnival.main.capture.window_active') as wa:
            self.assertFalse(_window_focus(None))
            wa.assert_not_called()

    def test_update_active_on_loss_pauses_unlocks_hides_and_resets_f8(self):
        runner = self.make()
        fake = FakeInputLock(locked=True, last_reason='locked')
        runner.inputlock = fake
        runner.set_active(True)
        state = {'running': True, 'active': True, 'shown': True, 'f8': True}
        self.assertEqual(_update_active(state, runner, False), 'lost')
        self.assertFalse(state['active'])
        self.assertFalse(state['f8'])
        self.assertFalse(fake.locked)
        self.assertTrue(runner.session.paused)
        self.assertFalse(runner.session.mouse_locked)
        self.assertTrue(runner.result.paused)
        # Hidden grid: focus is gone, even though the game stage is active.
        self.assertFalse(_grid_visible(state['active'], runner.stage, runner.result))
        # Same state again: no duplicate set_active call.
        self.assertIsNone(_update_active(state, runner, False))
        self.assertEqual(_update_active(state, runner, True), 'gained')
        self.assertTrue(state['active'])
        self.assertFalse(_update_active({'running': False, 'active': False}, runner, True))

    # ------------------------------------------------------------------
    # Bug 4: dead/stalled capture detection and heartbeat
    def test_capture_dead_detection_and_retry_policy(self):
        runner = self.make()
        runner._active = True
        cap = Mock()
        cap.error = None
        cap.alive.return_value = True
        runner.cap = cap
        self.assertFalse(_capture_dead(runner))
        # Информационный error при живом потоке (fallback bettercam -> mss)
        # не должен считаться смертью захвата.
        for info in ('bettercam: boom',
                     'bettercam замолчал, переключился на mss'):
            cap.error = info
            cap.alive.return_value = True
            self.assertFalse(_capture_dead(runner))
            cap.alive.return_value = False
            self.assertTrue(_capture_dead(runner))
        cap.error = None
        cap.alive.return_value = False
        self.assertTrue(_capture_dead(runner))
        # alive() упал -> считаем захват мёртвым.
        cap.alive.side_effect = RuntimeError('bad state')
        self.assertTrue(_capture_dead(runner))
        cap.alive.side_effect = None
        # Старые/мок-реализации без alive(): смотрим на error.
        runner.cap = SimpleNamespace(error=None)       # old capture without alive()
        self.assertFalse(_capture_dead(runner))
        runner.cap = SimpleNamespace(error='mss: boom')
        self.assertTrue(_capture_dead(runner))
        runner.cap = SimpleNamespace()                  # нет ни alive, ни error
        self.assertFalse(_capture_dead(runner))

        state = {'running': True, 'active': True, 'shown': True, 'f8': True, 'retry_at': 0.0}
        runner.stop = Mock()
        _drop_runner(state, runner, now=100.0, retry=True)
        runner.stop.assert_called_once_with()
        self.assertFalse(state['running'])
        self.assertFalse(state['active'])
        self.assertIsNone(state['shown'])
        self.assertFalse(state['f8'])
        self.assertEqual(state['retry_at'], 101.0)
        self.assertFalse(_can_start_runner(state, 100.5))
        self.assertTrue(_can_start_runner(state, 101.0))
        state['running'] = True
        self.assertFalse(_can_start_runner(state, 102.0))

    def test_runner_dead_detects_decoder_error_with_live_capture(self):
        runner = self.make()
        runner._active = True
        runner.error = 'RuntimeError: boom'
        runner._stop.set()
        cap = Mock()
        cap.error = None
        cap.alive.return_value = True
        runner.cap = cap
        self.assertFalse(_capture_dead(runner))       # захват-то жив
        self.assertTrue(_runner_dead(runner))         # а декодер уже упал

        state = {'running': True, 'active': True, 'shown': True, 'f8': True,
                 'retry_at': 0.0, 'cap_err': None}
        runner.stop = Mock()
        _drop_runner(state, runner, now=100.0, retry=True)
        runner.stop.assert_called_once_with()
        self.assertFalse(state['running'])
        self.assertFalse(state['active'])
        self.assertIsNone(state['shown'])
        self.assertFalse(state['f8'])
        self.assertEqual(state['retry_at'], 101.0)
        self.assertFalse(_can_start_runner(state, 100.5))
        self.assertTrue(_can_start_runner(state, 101.0))

    def test_runner_dead_detects_exited_decoder_thread_without_error(self):
        runner = self.make()
        runner.error = None
        thread = Mock()
        thread.is_alive.return_value = False
        runner._thread = thread
        runner._stop.set()
        cap = Mock()
        cap.error = None
        cap.alive.return_value = True
        runner.cap = cap
        self.assertTrue(_runner_dead(runner))
        thread.is_alive.return_value = True
        self.assertFalse(_runner_dead(runner))

    def test_informational_capture_error_with_live_runner_is_not_dead(self):
        runner = self.make()
        runner.error = None
        thread = Mock()
        thread.is_alive.return_value = True
        runner._thread = thread
        cap = Mock()
        cap.alive.return_value = True
        for info in ('bettercam: boom',
                     'bettercam замолчал, переключился на mss'):
            cap.error = info
            self.assertFalse(_capture_dead(runner))
            self.assertFalse(_runner_dead(runner))
        # Упавший декодер всё равно обнаруживается, даже если cap.error пустой.
        cap.error = None
        runner.error = 'RuntimeError: boom'
        self.assertTrue(_runner_dead(runner))

    def test_loop_mismatched_frame_stops_capture(self):
        runner = self.make()
        runner._active = True
        runner._active_since = 0.0
        runner.inputlock = Mock(locked=False, last_reason='ready')
        runner.cap.latest_with_seq.return_value = (
            np.zeros((10, 10, 3), np.uint8), 1, 0.0)
        runner._loop()
        self.assertIn('не совпадает', runner.error)
        self.assertTrue(runner.paused)
        self.assertTrue(runner._stop.is_set())
        runner.inputlock.close.assert_called()
        runner.cap.stop.assert_called_once_with()
        self.assertTrue(_runner_dead(runner))

    def test_loop_heartbeat_advances_only_on_processed_frame(self):
        runner = self.make()
        runner._active = True
        runner._active_since = 0.0
        runner._t0 = None
        runner._loop_heartbeat = -123.0
        runner.inputlock = Mock(locked=True, last_reason='locked')
        runner._lock_requested = True
        runner.cap.latest_with_seq.return_value = (None, -1, 0.0)
        runner.watcher.update = Mock(return_value=runner.result)
        th = threading.Thread(target=runner._loop, daemon=True)
        th.start()
        time.sleep(0.06)
        runner._stop.set()
        th.join(timeout=1.0)
        self.assertFalse(th.is_alive())
        self.assertEqual(runner._loop_heartbeat, -123.0)
        runner.watcher.update.assert_not_called()

        runner2 = self.make()
        runner2._active = True
        runner2._active_since = 0.0
        runner2._t0 = None
        runner2._loop_heartbeat = -123.0
        runner2.inputlock = Mock(locked=True, last_reason='locked')
        runner2._lock_requested = True
        frame = np.zeros((810, 1440, 3), np.uint8)
        runner2.cap.latest_with_seq.return_value = (frame, 1, time.perf_counter())
        runner2.watcher.update = Mock(return_value=runner2.result)
        th2 = threading.Thread(target=runner2._loop, daemon=True)
        th2.start()
        deadline = time.monotonic() + 1.0
        while runner2._loop_heartbeat == -123.0 and time.monotonic() < deadline:
            time.sleep(0.005)
        runner2._stop.set()
        th2.join(timeout=1.0)
        self.assertGreater(runner2._loop_heartbeat, -123.0)
        runner2.watcher.update.assert_called_once()

    # ------------------------------------------------------------------
    # Bug 5: moving Dota window while inactive must rebuild capture
    def test_moving_window_rebuilds_capture_even_when_inactive(self):
        runner = self.make()
        runner._active = False
        old = Mock()
        new = Mock()
        runner.cap = old
        with patch('darkcarnival.main.capture.ScreenCapture', return_value=new) as cap_cls:
            got = _replace_capture(runner, (100, 200, 1440, 810), {'fps': 60})
        old.stop.assert_called_once_with()
        cap_cls.assert_called_once_with((100, 200, 1440, 810), fps=60)
        new.start.assert_called_once_with()
        self.assertIs(got, new)
        self.assertIs(runner.cap, new)

    # ------------------------------------------------------------------
    # Bug 6: pointer-sized GetForegroundWindow for _grid_focused
    def test_grid_focused_compares_pointer_sized_foreground_handle(self):
        high = 0x1_0000_1234
        u = Mock()
        win = SimpleNamespace(hwnd=high)
        with patch('darkcarnival.main.os.name', 'nt'), \
                patch('darkcarnival.main.capture._user32', return_value=u):
            u.GetForegroundWindow.return_value = high
            self.assertTrue(_grid_focused(win))
            u.GetForegroundWindow.return_value = 0x2_0000_5678
            self.assertFalse(_grid_focused(win))
            u.GetForegroundWindow.return_value = None
            self.assertFalse(_grid_focused(win))
        with patch('darkcarnival.main.os.name', 'posix'), \
                patch('darkcarnival.main.capture._user32') as u2:
            self.assertFalse(_grid_focused(win))
            u2.assert_not_called()
        with patch('darkcarnival.main.os.name', 'nt'):
            self.assertFalse(_grid_focused(None))

    # ------------------------------------------------------------------
    # Bug 7: F8 edge is ignored/reset while Dota is not focused
    def test_f8_edge_ignored_while_inactive(self):
        self.assertEqual(_f8_edge(False, True, True, False), (False, False))
        self.assertEqual(_f8_edge(False, True, False, True), (False, False))
        self.assertEqual(_f8_edge(True, True, True, False), (True, True))
        self.assertEqual(_f8_edge(True, True, True, True), (False, True))
        self.assertEqual(_f8_edge(True, True, False, True), (False, False))
        self.assertEqual(_f8_edge(True, False, True, False), (False, False))

    # ------------------------------------------------------------------
    # Runner replacement must drain the old watcher log before rebinding flush.
    def test_switch_flush_drains_old_pending_lines_before_new(self):
        old_src = SimpleNamespace(log=[(0.1, 'old-line-1')])
        new_src = SimpleNamespace(log=[])
        old_flush = _log_printer(old_src)
        with redirect_stdout(io.StringIO()) as out:
            old_flush()
        self.assertIn('old-line-1', out.getvalue())
        old_src.log.append((0.2, 'old-pending-line'))
        new_src.log.append((0.3, 'new-line-1'))
        with redirect_stdout(io.StringIO()) as out:
            flush = _switch_flush(old_flush, new_src)
            flush()
        text = out.getvalue()
        self.assertNotIn('old-line-1', text)
        self.assertIn('old-pending-line', text)
        self.assertIn('new-line-1', text)
        self.assertLess(text.index('old-pending-line'), text.index('new-line-1'))

    def test_switch_flush_survives_old_flush_error(self):
        new_src = SimpleNamespace(log=[(0.1, 'new-after-error')])

        def broken():
            raise RuntimeError('old watcher gone')

        flush = _switch_flush(broken, new_src)
        with redirect_stdout(io.StringIO()) as out:
            flush()
        self.assertIn('new-after-error', out.getvalue())

    def test_resize_replacement_flushes_old_pending_lines_same_tick(self):
        class FakeRoot:
            def __init__(self):
                self.callbacks = []

            def withdraw(self):
                pass

            def report_callback_exception(self, *args):
                pass

            def after(self, delay, cb):
                self.callbacks.append(cb)

            def mainloop(self):
                for _ in range(4):
                    if not self.callbacks:
                        break
                    self.callbacks.pop(0)()

            def destroy(self):
                pass

        class FakeWatcher:
            def __init__(self):
                self.log = []
                self.stage = 'idle'

        class FakeCap:
            error = None

        class FakeRunner:
            instances = []

            def __init__(self, region, cfg, background=True, track_crates=False):
                self.region = region
                self.track_crates = track_crates
                self.cap = FakeCap()
                self.watcher = FakeWatcher()
                self.inputlock = SimpleNamespace(heartbeat=lambda: None)
                self._loop_heartbeat = float('inf')
                self.result = SimpleNamespace(finished=False, paused=False, has_answer=False)
                self.fps = 0.0
                self.paused = False
                self.error = None
                self._thread = None
                self.stopped = False
                self.first = not FakeRunner.instances
                FakeRunner.instances.append(self)
                if self.first:
                    # Строка, накопившаяся ещё до тика замены.
                    self.watcher.log.append((0.1, 'old-pending-line'))

            @property
            def stage(self):
                return self.watcher.stage

            def set_active(self, active):
                pass

            def start(self):
                if not self.first:
                    self.watcher.log.append((0.4, 'new-runner-line'))

            def stop(self):
                if self.first and not self.stopped:
                    # Эмуляция pause/unlock/finished, которые _drop_runner
                    # дописывает в журнал старого watcher.
                    self.watcher.log.append((0.2, 'old-stop-line'))
                self.stopped = True

            def maintenance(self):
                pass

            def toggle_pause(self):
                pass

        class FakeGridWindow:
            def __init__(self, *args, **kwargs):
                self.win = SimpleNamespace(bind=lambda *a: None)
                self.hidden_from_capture = True

            def size(self):
                return (200, 100)

            def place(self, x, y):
                pass

            def show(self):
                pass

            def hide(self):
                pass

            def render(self, *args):
                pass

            def destroy(self):
                pass

        FakeRunner.instances = []
        cfg = config.default_config()
        cfg['grid_x'] = 0
        cfg['grid_y'] = 0
        root = FakeRoot()
        initial = (10, 20, 1440, 810)
        resized = (10, 20, 1600, 900)
        window_calls = {'n': 0}

        def fake_dota_window(_cfg):
            window_calls['n'] += 1
            if window_calls['n'] == 1:
                return 0x100, initial
            return 0x100, resized

        clock = {'t': 0.0}

        def fake_monotonic():
            clock['t'] += 1.0
            return clock['t']

        with patch('tkinter.Tk', return_value=root), \
                patch('darkcarnival.ui.GridWindow', FakeGridWindow), \
                patch('darkcarnival.main.LiveRunner', FakeRunner), \
                patch('darkcarnival.main._dota_window', side_effect=fake_dota_window), \
                patch('darkcarnival.main.capture.window_active', return_value=True), \
                patch('darkcarnival.main.capture.backend_name', return_value='test'), \
                patch('darkcarnival.main._key_down', return_value=False), \
                patch('darkcarnival.main.time.monotonic', side_effect=fake_monotonic), \
                patch('darkcarnival.main._UPDATE_HANDLE', None), \
                patch('darkcarnival.updater.start_check',
                      return_value=SimpleNamespace(notice=lambda: None)), \
                redirect_stdout(io.StringIO()) as out:
            run_live(cfg)

        text = out.getvalue()
        self.assertEqual(len(FakeRunner.instances), 2)
        self.assertIn('old-pending-line', text)
        self.assertIn('old-stop-line', text)
        self.assertIn('new-runner-line', text)
        self.assertLess(text.index('old-pending-line'), text.index('old-stop-line'))
        self.assertLess(text.index('old-stop-line'), text.index('new-runner-line'))


# ======================================================================
# Dota presence/status: свёрнутая/запущенная игра — это «найдено»
# ======================================================================
class DotaStatusTextTests(unittest.TestCase):
    def test_presence_status_matrix(self):
        cfg = config.default_config()
        with patch('darkcarnival.main._dota_window',
                   return_value=(7, (10, 20, 1440, 810))), \
                patch('darkcarnival.main.capture.game_presence') as gp:
            text, presence, region = _window_status(cfg)
            self.assertEqual(presence, 'ready')
            self.assertEqual(region, (10, 20, 1440, 810))
            self.assertIn('найдено 1440x810', text)
            self.assertIn('найдено 1440x810', _presence_text(cfg))
            gp.assert_not_called()
        with patch('darkcarnival.main._dota_window', return_value=(None, None)):
            cases = [
                ('minimized', 'найдена (свёрнута)', 'не найдено'),
                ('running', 'запущена (окно ещё не на экране)', 'не найдено'),
                ('none', 'не найдено', None),
                ('ready', 'запущена', 'не найдено'),   # гонка: окно уже валидно
            ]
            for gp_value, expected, forbidden in cases:
                with patch('darkcarnival.main.capture.game_presence',
                           return_value=gp_value):
                    text, presence, region = _window_status(cfg)
                    self.assertIsNone(region)
                    self.assertIn(expected, text)
                    if forbidden is not None:
                        self.assertNotIn(forbidden, text)
                    self.assertIn(expected, _presence_text(cfg))
            with patch('darkcarnival.main.capture.game_presence', return_value='minimized'):
                self.assertEqual(_window_status(cfg)[1], 'minimized')
            with patch('darkcarnival.main.capture.game_presence', return_value='running'):
                self.assertEqual(_window_status(cfg)[1], 'running')
            with patch('darkcarnival.main.capture.game_presence', return_value='none'):
                self.assertEqual(_window_status(cfg)[1], 'none')
        with patch('darkcarnival.main._dota_window', return_value=(None, None)), \
                patch('darkcarnival.main.capture.game_presence',
                      side_effect=RuntimeError('boom')):
            text, presence, region = _window_status(cfg)
            self.assertEqual(presence, 'none')
            self.assertIn('не найдено', text)
            self.assertIn('запусти игру', text)

    def test_startup_and_missing_wait_lines(self):
        self.assertIn('Dota 2 найдена (свёрнута)', _startup_wait_line('minimized'))
        self.assertIn('жду, когда окно игры будет на экране', _startup_wait_line('minimized'))
        self.assertNotIn('не найдено', _startup_wait_line('minimized'))
        self.assertIn('Dota 2 запущена', _startup_wait_line('running'))
        self.assertIn('жду, когда окно игры появится на экране', _startup_wait_line('running'))
        self.assertNotIn('не найдено', _startup_wait_line('running'))
        self.assertIn('Окно Dota 2 не найдено', _startup_wait_line('none'))
        self.assertEqual(_missing_wait_text('minimized'), 'Dota 2 свёрнута — жду…')
        self.assertEqual(_missing_wait_text('running'),
                         'Dota 2 запущена (окно ещё не на экране) — жду…')
        self.assertEqual(_missing_wait_text('none'), 'окно Dota 2 не найдено — жду игру…')

    def test_run_live_startup_wait_prints_once_per_presence_change(self):
        cfg = config.default_config()
        ready = (0x100, (10, 20, 1440, 810))
        seq = [(None, None), (None, None), (None, None), (None, None), ready]
        calls = {'n': 0}

        def fake_window(_cfg):
            i = min(calls['n'], len(seq) - 1)
            calls['n'] += 1
            return seq[i]

        presences = iter(['minimized', 'minimized', 'running', 'none'])
        sleeps = []
        with patch('darkcarnival.main._dota_window', side_effect=fake_window), \
                patch('darkcarnival.main.capture.game_presence',
                      side_effect=lambda _t='Dota 2': next(presences, 'none')), \
                patch('darkcarnival.main.time.sleep',
                      side_effect=lambda s: sleeps.append(s)), \
                redirect_stdout(io.StringIO()) as out:
            got = _wait_for_dota_window(cfg)
        text = out.getvalue()
        self.assertEqual(got, ready)
        self.assertEqual(len(sleeps), 4)
        self.assertTrue(all(0 < s <= 0.5 for s in sleeps))
        self.assertEqual(text.count('Dota 2 найдена (свёрнута)'), 1)
        self.assertEqual(text.count('Dota 2 запущена'), 1)
        self.assertEqual(text.count('Окно Dota 2 не найдено'), 1)

    def test_banner_shows_minimized_as_found_and_display_mode(self):
        cfg = config.default_config()
        cfg['display_mode'] = 'overlay'
        seen = {}

        def fake_print(version, lines, options):
            seen['version'] = version
            seen['lines'] = list(lines)
            seen['options'] = list(options)

        with patch('darkcarnival.main._dota_window', return_value=(None, None)), \
                patch('darkcarnival.main.capture.game_presence', return_value='minimized'), \
                patch('darkcarnival.main.capture.backend_name', return_value='mss'), \
                patch('darkcarnival.main.console.print_banner', side_effect=fake_print):
            banner(cfg)
        text = '\n'.join(seen['lines'])
        self.assertIn('найдена (свёрнута)', text)
        self.assertNotIn('не найдено', text)
        self.assertIn('Отображение: поверх Dota (ESP)', text)
        self.assertEqual([k for k, _ in seen['options']], ['1', '2', '3', '0'])
        self.assertEqual(dict(seen['options'])['3'],
                         'Отображение: поверх Dota (ESP) (окно / поверх Dota / оба)')


# ======================================================================
# Режимы отображения: window / overlay / both
# ======================================================================
class DisplayModeTests(unittest.TestCase):
    def test_default_and_fallback(self):
        cfg = config.default_config()
        self.assertEqual(cfg['display_mode'], 'overlay')
        self.assertEqual(_display_mode(cfg), 'overlay')
        self.assertEqual(_display_mode({}), 'overlay')
        self.assertEqual(_display_mode(None), 'overlay')
        self.assertEqual(_display_mode({'display_mode': 'bogus'}), 'overlay')
        for mode in ('window', 'overlay', 'both'):
            self.assertEqual(_display_mode({'display_mode': mode}), mode)

    def test_labels(self):
        self.assertEqual(_display_mode_label('window'), 'окно поверх игры')
        self.assertEqual(_display_mode_label('overlay'), 'поверх Dota (ESP)')
        self.assertEqual(_display_mode_label('both'), 'оба (окно + ESP)')
        self.assertEqual(_display_mode_label('bogus'), 'поверх Dota (ESP)')

    def test_cycle_order_window_overlay_both(self):
        cfg = {'display_mode': 'window'}
        self.assertEqual(_cycle_display_mode(cfg), 'overlay')
        self.assertEqual(cfg['display_mode'], 'overlay')
        self.assertEqual(_cycle_display_mode(cfg), 'both')
        self.assertEqual(cfg['display_mode'], 'both')
        self.assertEqual(_cycle_display_mode(cfg), 'window')
        self.assertEqual(cfg['display_mode'], 'window')
        # отсутствующий/битый режим трактуется как 'overlay' -> следующий 'both'
        cfg = {}
        self.assertEqual(_cycle_display_mode(cfg), 'both')
        cfg = {'display_mode': 'nope'}
        self.assertEqual(_cycle_display_mode(cfg), 'both')

    def test_menu_3_cycles_and_saves_display_mode(self):
        cfg = config.default_config()
        cfg['display_mode'] = 'both'
        saved = []
        banners = []
        with patch('darkcarnival.main.cfgmod.load', return_value=cfg), \
                patch('darkcarnival.main.cfgmod.save',
                      side_effect=lambda base, c: saved.append(c['display_mode'])), \
                patch('darkcarnival.main.banner',
                      side_effect=lambda c: banners.append(c['display_mode'])), \
                patch('builtins.input', side_effect=['3', '3', '0']):
            menu()
        self.assertEqual(saved, ['window', 'overlay'])
        self.assertEqual(banners[:3], ['both', 'window', 'overlay'])
        self.assertEqual(cfg['display_mode'], 'overlay')


# ======================================================================
# Решение о показе ESP-меток (чистая функция)
# ======================================================================
class OverlayVisibleDecisionTests(unittest.TestCase):
    def test_overlay_visible_matrix(self):
        res = SimpleNamespace(has_answer=False)
        empty = SimpleNamespace(points={}, sides={}, count=0, homography=None)
        drawn = SimpleNamespace(points={2: (10.0, 20.0)}, sides={2: 30.0},
                                count=1, homography=None)
        zero_count = SimpleNamespace(points={2: (10.0, 20.0)}, sides={2: 30.0},
                                     count=0, homography=None)
        no_count = SimpleNamespace(points={2: (10.0, 20.0)})

        self.assertTrue(_overlay_visible(True, GAME, res, drawn))
        self.assertFalse(_overlay_visible(False, GAME, res, drawn))
        self.assertFalse(_overlay_visible(True, IDLE, res, drawn))
        self.assertFalse(_overlay_visible(True, ARMED, res, drawn))
        self.assertFalse(_overlay_visible(True, GAME, None, drawn))
        self.assertFalse(_overlay_visible(True, GAME, res, None))
        self.assertFalse(_overlay_visible(True, GAME, res, empty))
        self.assertFalse(_overlay_visible(True, GAME, res, zero_count))
        self.assertTrue(_overlay_visible(True, GAME, res, no_count))


# ======================================================================
# Интеграция run_live: оверлей, схема, трекер ящиков (без Tk)
# ======================================================================
class _FakeRoot:
    def __init__(self):
        self.callbacks = []
        self.ticks = 0
        self.before_tick = None

    def withdraw(self):
        pass

    def report_callback_exception(self, *args):
        pass

    def after(self, delay, cb):
        self.callbacks.append(cb)

    def mainloop(self):
        while self.callbacks:
            if self.before_tick:
                self.before_tick(self.ticks)
            self.callbacks.pop(0)()
            self.ticks += 1

    def destroy(self):
        pass


class _FakeWatcher:
    def __init__(self):
        self.log = []
        self.stage = 'game'


class _FakeCap:
    def __init__(self):
        self.error = None
        self.fps = 60
        self.stopped = False

    def alive(self):
        return not self.stopped

    def stop(self):
        self.stopped = True


class _FakeRunner:
    instances = []

    def __init__(self, region, cfg, background=True, track_crates=False):
        self.region = region
        self.track_crates = track_crates
        self.cap = _FakeCap()
        self.watcher = _FakeWatcher()
        self.inputlock = SimpleNamespace(heartbeat=lambda: None, close=lambda: None)
        self._loop_heartbeat = float('inf')
        self.result = SimpleNamespace(finished=False, paused=False, has_answer=False)
        self.fps = 30.0
        self.paused = False
        self.error = None
        self.active = None
        self.stopped = False
        self.tracker_state = SimpleNamespace(
            points={0: (100.0, 200.0)}, sides={0: 30.0}, count=1, homography=None)
        _FakeRunner.instances.append(self)

    @property
    def stage(self):
        return self.watcher.stage

    def set_active(self, active):
        self.active = bool(active)

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def maintenance(self):
        pass

    def toggle_pause(self):
        pass


class _FakeGridWindow:
    instances = []

    def __init__(self, *args, **kwargs):
        self.win = SimpleNamespace(bind=lambda *a: None)
        self.hidden_from_capture = True
        self.shown = False
        self.destroyed = False
        self.renders = 0
        _FakeGridWindow.instances.append(self)

    def size(self):
        return (200, 100)

    def place(self, x, y):
        pass

    def show(self):
        self.shown = True

    def hide(self):
        self.shown = False

    def render(self, *args):
        self.renders += 1

    def destroy(self):
        self.destroyed = True


class _FakeOverlay:
    instances = []

    def __init__(self, master, title='Dark Carnival — ESP'):
        self.master = master
        self.hidden_from_capture = True
        self.region = None
        self.shown = False
        self.destroyed = False
        self.calls = []
        _FakeOverlay.instances.append(self)

    def place_region(self, region):
        self.region = region
        self.calls.append(('place_region', region))
        return True

    def show(self):
        self.shown = True
        self.calls.append(('show',))
        return True

    def hide(self):
        self.shown = False
        self.calls.append(('hide',))

    def destroy(self):
        self.destroyed = True
        self.calls.append(('destroy',))

    def render(self, res, tracker_state, paused=False, extra=''):
        self.calls.append(('render', tracker_state))
        points = getattr(tracker_state, 'points', None) if tracker_state is not None else None
        return bool(points)


class LiveOverlayModeTests(unittest.TestCase):
    def setUp(self):
        _FakeRunner.instances = []
        _FakeGridWindow.instances = []
        _FakeOverlay.instances = []

    def _run(self, mode, overlay_new=_FakeOverlay, os_name=None):
        region = (10, 20, 1440, 810)
        cfg = config.default_config()
        cfg['display_mode'] = mode
        cfg['grid_x'] = 0
        cfg['grid_y'] = 0
        root = _FakeRoot()
        keys = {'esc': False}
        empty_state = SimpleNamespace(points={}, sides={}, count=0, homography=None)

        def before_tick(n):
            # После первого тика (метки показаны) трекер перестаёт видеть ящики.
            if n == 1 and _FakeRunner.instances:
                _FakeRunner.instances[0].tracker_state = empty_state
            if n >= 3:
                keys['esc'] = True

        root.before_tick = before_tick

        def fake_key(vk):
            return bool(keys['esc']) if vk == 0x1b else False

        patches = [
            patch('tkinter.Tk', return_value=root),
            patch('darkcarnival.ui.GridWindow', _FakeGridWindow),
            patch('darkcarnival.main.OverlayWindow', new=overlay_new),
            patch('darkcarnival.main.LiveRunner', _FakeRunner),
            patch('darkcarnival.main._dota_window', return_value=(0x100, region)),
            patch('darkcarnival.main.capture.window_active',
                  side_effect=lambda _h: not keys['esc']),
            patch('darkcarnival.main.capture.backend_name', return_value='test'),
            patch('darkcarnival.main._key_down', side_effect=fake_key),
            patch('darkcarnival.main._UPDATE_HANDLE', None),
            patch('darkcarnival.updater.start_check',
                  return_value=SimpleNamespace(notice=lambda: None)),
        ]
        if os_name is not None:
            patches.append(patch('darkcarnival.main.os.name', os_name))
        for p in patches:
            p.start()
        try:
            with redirect_stdout(io.StringIO()) as out:
                run_live(cfg)
        finally:
            for p in reversed(patches):
                p.stop()
        return out.getvalue()

    def test_overlay_only_mode_never_shows_grid_and_tracks_show_hide(self):
        self._run('overlay')
        runner = _FakeRunner.instances[0]
        self.assertTrue(runner.track_crates)
        self.assertEqual(_FakeGridWindow.instances, [])
        self.assertEqual(len(_FakeOverlay.instances), 1)
        ov = _FakeOverlay.instances[0]
        self.assertEqual(ov.region, (10, 20, 1440, 810))
        self.assertTrue(ov.destroyed)
        self.assertFalse(ov.shown)
        names = [c[0] for c in ov.calls]
        self.assertEqual(names[:2], ['place_region', 'hide'])
        self.assertEqual(names.count('show'), 1)
        show_i = names.index('show')
        self.assertIn('hide', names[show_i + 1:])
        self.assertIn('destroy', names)
        renders = [c[1] for c in ov.calls if c[0] == 'render']
        self.assertEqual(len(renders), 3)
        self.assertTrue(renders[0].points)
        self.assertEqual(renders[1].points, {})

    def test_both_mode_grid_and_overlay_are_independent(self):
        self._run('both')
        self.assertTrue(_FakeRunner.instances[0].track_crates)
        grid = _FakeGridWindow.instances[0]
        self.assertTrue(grid.shown)
        self.assertGreaterEqual(grid.renders, 3)
        ov = _FakeOverlay.instances[0]
        self.assertTrue(ov.destroyed)
        self.assertFalse(ov.shown)
        names = [c[0] for c in ov.calls]
        self.assertEqual(names.count('show'), 1)
        show_i = names.index('show')
        self.assertIn('hide', names[show_i + 1:])

    def test_window_mode_has_no_overlay_and_no_crate_tracker(self):
        self._run('window')
        self.assertFalse(_FakeRunner.instances[0].track_crates)
        self.assertEqual(_FakeOverlay.instances, [])
        grid = _FakeGridWindow.instances[0]
        self.assertTrue(grid.shown)
        self.assertGreaterEqual(grid.renders, 1)

    def test_invalid_display_mode_falls_back_to_overlay(self):
        self._run('bogus')
        self.assertTrue(_FakeRunner.instances[0].track_crates)
        self.assertEqual(len(_FakeOverlay.instances), 1)
        self.assertEqual(_FakeGridWindow.instances, [])

    def test_overlay_creation_failure_falls_back_to_grid(self):
        text = self._run('overlay', overlay_new=Mock(side_effect=RuntimeError('no tk')))
        self.assertIn('ESP-оверлей недоступен', text)
        self.assertIn('no tk', text)
        grid = _FakeGridWindow.instances[0]
        self.assertTrue(grid.shown)
        self.assertGreater(grid.renders, 0)
        self.assertEqual(_FakeOverlay.instances, [])

    def test_native_show_failure_uses_grid(self):
        with patch.object(_FakeOverlay, 'show', return_value=False):
            self._run('overlay')
        self.assertTrue(_FakeOverlay.instances[0].destroyed)
        self.assertGreater(_FakeGridWindow.instances[0].renders, 0)

    def test_overlay_warns_on_windows_when_not_excluded_from_capture(self):
        def make_overlay(master, title='Dark Carnival — ESP'):
            ov = _FakeOverlay(master, title)
            ov.hidden_from_capture = False
            return ov

        text = self._run('both', overlay_new=make_overlay, os_name='nt')
        self.assertIn('Windows не исключил ESP-оверлей из захвата', text)

    def test_tick_missing_window_prints_presence_wait_once_and_resets(self):
        cfg = config.default_config()
        cfg['display_mode'] = 'window'
        cfg['grid_x'] = 0
        cfg['grid_y'] = 0
        region = (10, 20, 1440, 810)
        root = _FakeRoot()
        keys = {'esc': False}
        root.before_tick = lambda n: keys.__setitem__('esc', n >= 6)

        def fake_key(vk):
            return bool(keys['esc']) if vk == 0x1b else False

        calls = {'window': 0}
        window_plan = [None, None, region, None, None, None]
        presence_plan = {1: 'minimized', 2: 'minimized', 4: 'minimized',
                         5: 'running', 6: 'none', 7: 'none'}

        def fake_window(_cfg):
            i = calls['window']
            calls['window'] += 1
            if i == 0:
                return 0x100, region
            j = i - 1
            if j < len(window_plan) and window_plan[j] is not None:
                return 0x100, window_plan[j]
            return None, None

        def fake_presence(_title='Dota 2'):
            return presence_plan.get(calls['window'] - 1, 'none')

        clock = {'t': 0.0}

        def fake_monotonic():
            clock['t'] += 1.0
            return clock['t']

        with patch('tkinter.Tk', return_value=root), \
                patch('darkcarnival.ui.GridWindow', _FakeGridWindow), \
                patch('darkcarnival.main.LiveRunner', _FakeRunner), \
                patch('darkcarnival.main._dota_window', side_effect=fake_window), \
                patch('darkcarnival.main.capture.game_presence', side_effect=fake_presence), \
                patch('darkcarnival.main.capture.window_active', return_value=True), \
                patch('darkcarnival.main.capture.backend_name', return_value='test'), \
                patch('darkcarnival.main._key_down', side_effect=fake_key), \
                patch('darkcarnival.main.time.monotonic', side_effect=fake_monotonic), \
                patch('darkcarnival.main._UPDATE_HANDLE', None), \
                patch('darkcarnival.updater.start_check',
                      return_value=SimpleNamespace(notice=lambda: None)), \
                redirect_stdout(io.StringIO()) as out:
            run_live(cfg)
        text = out.getvalue()
        self.assertEqual(len(_FakeRunner.instances), 2)
        self.assertEqual(text.count('Dota 2 свёрнута — жду…'), 2)
        self.assertEqual(text.count('Dota 2 запущена (окно ещё не на экране) — жду…'), 1)
        self.assertEqual(text.count('окно Dota 2 не найдено — жду игру…'), 1)
        self.assertNotIn('Окно Dota 2 не найдено', text)


class _FakeUpdateHandle:
    def __init__(self, notice=None, error=None):
        self._notice = notice
        self._error = error
        self.calls = 0

    def notice(self):
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._notice

    @property
    def done(self):
        return True


class _SequenceUpdateHandle:
    """notice() отдаёт значения по очереди (последнее — навсегда)."""

    def __init__(self, notices):
        self._notices = list(notices)
        self.calls = 0

    def notice(self):
        i = self.calls
        self.calls += 1
        if i < len(self._notices):
            return self._notices[i]
        return self._notices[-1] if self._notices else None

    @property
    def done(self):
        return self.calls >= len(self._notices)


class UpdateCheckStartupTests(unittest.TestCase):
    NOTICE = ('Доступно обновление: v9.9.9 (у вас v1.2.4) — '
              'https://example.test/releases/v9.9.9')

    def setUp(self):
        self._hp = patch('darkcarnival.main._UPDATE_HANDLE', None)
        self._hp.start()
        self.addCleanup(self._hp.stop)

    # ---- helpers -----------------------------------------------------------
    def test_start_check_once_when_enabled_and_idempotent(self):
        handle = _FakeUpdateHandle()
        cfg = config.default_config()
        self.assertTrue(cfg['check_updates'])
        with patch('darkcarnival.updater.start_check', return_value=handle) as sc:
            h1 = _update_check_start(cfg)
            h2 = _update_check_start(cfg)
            h3 = _update_check_start(None)
        self.assertIs(h1, handle)
        self.assertIs(h2, handle)
        self.assertIs(h3, handle)
        sc.assert_called_once_with()

    def test_start_check_skipped_when_disabled(self):
        cfg = config.default_config()
        cfg['check_updates'] = False
        with patch('darkcarnival.updater.start_check') as sc:
            self.assertFalse(_updates_enabled(cfg))
            self.assertIsNone(_update_check_start(cfg))
            self.assertIsNone(_update_notice(cfg))
        sc.assert_not_called()
        # если handle уже был — при выключенной проверке уведомление не показываем
        handle = _FakeUpdateHandle(notice=self.NOTICE)
        with patch('darkcarnival.main._UPDATE_HANDLE', handle):
            self.assertIsNone(_update_notice(cfg))
            self.assertIsNone(_update_check_start(cfg))
            self.assertEqual(_update_notice(config.default_config()), self.NOTICE)

    def test_env_override_disables_update_check(self):
        cfg = config.default_config()
        with patch.dict('os.environ', {'DC_NO_UPDATE_CHECK': '1'}), \
                patch('darkcarnival.updater.start_check') as sc:
            self.assertFalse(_updates_enabled(cfg))
            self.assertIsNone(_update_check_start(cfg))
        sc.assert_not_called()
        with patch.dict('os.environ', {'DC_UPDATE_CHECK': '0'}), \
                patch('darkcarnival.updater.start_check') as sc:
            self.assertIsNone(_update_check_start(cfg))
        sc.assert_not_called()

    def test_start_check_error_does_not_crash(self):
        with patch('darkcarnival.updater.start_check',
                   side_effect=RuntimeError('boom')) as sc:
            self.assertIsNone(_update_check_start(config.default_config()))
            self.assertIsNone(_update_notice())
        self.assertEqual(sc.call_count, 1)

    def test_notice_never_raises_on_broken_handle(self):
        with patch('darkcarnival.main._UPDATE_HANDLE',
                   _FakeUpdateHandle(error=RuntimeError('broken'))):
            self.assertIsNone(_update_notice())
        with patch('darkcarnival.main._UPDATE_HANDLE', object()):
            self.assertIsNone(_update_notice())
        with patch('darkcarnival.main._UPDATE_HANDLE', _FakeUpdateHandle(notice=123)):
            self.assertIsNone(_update_notice())

    # ---- banner ------------------------------------------------------------
    def _banner_lines(self, cfg):
        seen = {}

        def fake_print(version, lines, options):
            seen['lines'] = list(lines)
            seen['options'] = list(options)

        with patch('darkcarnival.main._dota_window', return_value=(None, None)), \
                patch('darkcarnival.main.capture.game_presence', return_value='none'), \
                patch('darkcarnival.main.capture.backend_name', return_value='mss'), \
                patch('darkcarnival.main.console.print_banner', side_effect=fake_print):
            banner(cfg)
        return '\n'.join(seen['lines'])

    def test_banner_shows_update_line_from_fake_handle_notice(self):
        info = updater.UpdateInfo(
            current='1.2.4', latest='v1.2.4',
            url='https://example.test/release/v1.2.4', available=True,
        )
        notice = updater.format_update_notice(info)
        self.assertIsNotNone(notice)
        handle = _FakeUpdateHandle(notice=notice)
        with patch('darkcarnival.main._UPDATE_HANDLE', handle):
            text = self._banner_lines(config.default_config())
        self.assertIn(notice, text)
        self.assertIn('v1.2.4', text)          # latest
        self.assertIn('v1.2.4', text)          # current
        self.assertIn('https://example.test/release/v1.2.4', text)   # url

    def test_banner_hides_update_line_when_disabled_or_handle_errors(self):
        cfg = config.default_config()
        good = _FakeUpdateHandle(notice=self.NOTICE)
        with patch('darkcarnival.main._UPDATE_HANDLE', good):
            text = self._banner_lines(cfg)
        self.assertIn(self.NOTICE, text)

        off = dict(cfg)
        off['check_updates'] = False
        with patch('darkcarnival.main._UPDATE_HANDLE', good):
            text = self._banner_lines(off)
        self.assertNotIn(self.NOTICE, text)

        with patch('darkcarnival.main._UPDATE_HANDLE',
                   _FakeUpdateHandle(error=RuntimeError('broken'))):
            text = self._banner_lines(cfg)
        self.assertNotIn('Доступно обновление', text)
        # остальные строки шапки на месте
        self.assertIn('Отображение:', text)

    # ---- main --------------------------------------------------------------
    def test_main_starts_check_after_cfg_load_before_menu_or_live(self):
        cfg = config.default_config()
        events = []

        def fake_start():
            events.append('start')
            return _FakeUpdateHandle()

        with patch('darkcarnival.main.cfgmod.load',
                   side_effect=lambda base: (events.append('cfg'), cfg)[1]), \
                patch('darkcarnival.updater.start_check', side_effect=fake_start) as sc, \
                patch('darkcarnival.main.menu',
                      side_effect=lambda: events.append('menu')), \
                patch('darkcarnival.ui.enable_dpi_awareness'):
            rc = main_mod.main([])
        self.assertEqual(rc, 0)
        self.assertEqual(events, ['cfg', 'start', 'menu'])
        sc.assert_called_once_with()

        events.clear()
        def fake_run(c):
            events.append(('live', c))
            return 'exit'

        with patch('darkcarnival.main._UPDATE_HANDLE', None), \
                patch('darkcarnival.main.cfgmod.load',
                      side_effect=lambda base: (events.append('cfg'), cfg)[1]), \
                patch('darkcarnival.updater.start_check', side_effect=fake_start) as sc2, \
                patch('darkcarnival.main.run_live', side_effect=fake_run), \
                patch('darkcarnival.ui.enable_dpi_awareness'):
            rc = main_mod.main(['live'])
        self.assertEqual(rc, 0)
        self.assertEqual(events[:2], ['cfg', 'start'])
        self.assertEqual(events[2], ('live', cfg))
        sc2.assert_called_once_with()

        # выключено в конфиге — start_check не зовём
        off = dict(cfg)
        off['check_updates'] = False
        with patch('darkcarnival.main._UPDATE_HANDLE', None), \
                patch('darkcarnival.main.cfgmod.load', return_value=off), \
                patch('darkcarnival.updater.start_check') as sc3, \
                patch('darkcarnival.main.menu') as menu_mock, \
                patch('darkcarnival.ui.enable_dpi_awareness'):
            rc = main_mod.main([])
        self.assertEqual(rc, 0)
        sc3.assert_not_called()
        menu_mock.assert_called_once_with()

    # ---- run_live ----------------------------------------------------------
    def _run_live_with_updates(self, cfg, start_check=None):
        _FakeRunner.instances = []
        _FakeGridWindow.instances = []
        root = _FakeRoot()
        keys = {'esc': False}
        root.before_tick = lambda n: keys.__setitem__('esc', n >= 2)

        def fake_key(vk):
            return bool(keys['esc']) if vk == 0x1b else False

        region = (10, 20, 1440, 810)
        patches = [
            patch('tkinter.Tk', return_value=root),
            patch('darkcarnival.ui.GridWindow', _FakeGridWindow),
            patch('darkcarnival.main.LiveRunner', _FakeRunner),
            patch('darkcarnival.main._dota_window', return_value=(0x100, region)),
            patch('darkcarnival.main.capture.window_active',
                  side_effect=lambda _h: not keys['esc']),
            patch('darkcarnival.main.capture.backend_name', return_value='test'),
            patch('darkcarnival.main._key_down', side_effect=fake_key),
        ]
        if start_check is not None:
            patches.append(patch('darkcarnival.updater.start_check',
                                 side_effect=start_check))
        for p in patches:
            p.start()
        try:
            with redirect_stdout(io.StringIO()) as out:
                run_live(cfg)
        finally:
            for p in reversed(patches):
                p.stop()
        return out.getvalue()

    def _live_cfg(self):
        cfg = config.default_config()
        cfg['display_mode'] = 'window'
        cfg['grid_x'] = 0
        cfg['grid_y'] = 0
        return cfg

    def test_run_live_starts_check_and_prints_ready_notice_once(self):
        handle = _FakeUpdateHandle(notice=self.NOTICE)
        with patch('darkcarnival.updater.start_check',
                   return_value=handle) as sc:
            text = self._run_live_with_updates(self._live_cfg())
        sc.assert_called_once_with()
        self.assertEqual(text.count(self.NOTICE), 1)
        self.assertGreaterEqual(handle.calls, 1)

    def test_run_live_prints_notice_when_it_becomes_ready_during_ticks(self):
        # первые два вызова (до ожидания окна и после) — None, затем готово
        handle = _SequenceUpdateHandle([None, None, self.NOTICE])
        with patch('darkcarnival.updater.start_check', return_value=handle) as sc:
            text = self._run_live_with_updates(self._live_cfg())
        sc.assert_called_once_with()
        self.assertEqual(text.count(self.NOTICE), 1)
        self.assertGreaterEqual(handle.calls, 3)

    def test_run_live_disabled_config_skips_start_and_hides_notice(self):
        cfg = self._live_cfg()
        cfg['check_updates'] = False
        with patch('darkcarnival.main._UPDATE_HANDLE',
                   _FakeUpdateHandle(notice=self.NOTICE)), \
                patch('darkcarnival.updater.start_check') as sc:
            text = self._run_live_with_updates(cfg)
        sc.assert_not_called()
        self.assertNotIn(self.NOTICE, text)

    def test_run_live_reuses_already_started_check(self):
        cfg = self._live_cfg()
        handle = _FakeUpdateHandle(notice=self.NOTICE)
        with patch('darkcarnival.updater.start_check', return_value=handle) as sc:
            self.assertIs(_update_check_start(cfg), handle)
            text = self._run_live_with_updates(cfg)
        sc.assert_called_once_with()
        self.assertEqual(text.count(self.NOTICE), 1)


# ======================================================================
# Автопродолжение после игры: wait никогда не выходит в меню сам
# ======================================================================
class LiveAutoResumeTests(unittest.TestCase):
    def setUp(self):
        _FakeRunner.instances = []
        _FakeGridWindow.instances = []
        _FakeOverlay.instances = []

    # ---- чистые решения ----------------------------------------------------
    def test_esc_quits_only_outside_dota_or_on_our_grid(self):
        grid = SimpleNamespace(hwnd=1)
        with patch('darkcarnival.main._grid_focused', return_value=False):
            # Dota в фокусе: Esc — игровая клавиша, живой режим не трогаем
            self.assertFalse(_esc_quits_live(True, grid))
            self.assertFalse(_esc_quits_live(True, None))
            # фокус не в Dota (консоль/другое окно) — явный выход
            self.assertTrue(_esc_quits_live(False, grid))
        with patch('darkcarnival.main._grid_focused', return_value=True):
            # фокус на нашей схеме — явный выход
            self.assertTrue(_esc_quits_live(True, grid))

    def test_live_should_finish_never_true_in_wait_even_with_finished_flags(self):
        runner = SimpleNamespace(
            watcher=SimpleNamespace(finished=True),
            result=SimpleNamespace(finished=True),
        )
        for bad in ('wait', None, '', 'bogus', ' WAIT '):
            with self.subTest(after_game=bad):
                self.assertFalse(
                    _live_should_finish({'after_game': bad}, runner))
        self.assertFalse(_live_should_finish({}, runner))
        self.assertFalse(_live_should_finish(None, runner))
        # exit/menu — единственные режимы, где завершение watcher закрывает live
        self.assertTrue(_live_should_finish({'after_game': 'exit'}, runner))
        self.assertTrue(_live_should_finish({'after_game': 'menu'}, runner))
        # старый/упрощённый runner без watcher.finished — по result.finished
        fake = SimpleNamespace(result=SimpleNamespace(finished=True))
        self.assertFalse(_live_should_finish({'after_game': 'wait'}, fake))
        self.assertFalse(_live_should_finish({'after_game': 'bogus'}, fake))
        self.assertTrue(_live_should_finish({'after_game': 'exit'}, fake))
        self.assertTrue(_live_should_finish({'after_game': 'menu'}, fake))
        self.assertFalse(_live_should_finish(
            {'after_game': 'exit'}, SimpleNamespace(result=None)))

    def test_live_done_wait_false_exit_true(self):
        cfg = config.default_config()
        cfg['lock_mouse'] = False
        runner = LiveRunner((0, 0, 1440, 810), cfg, background=True)
        try:
            self.assertFalse(runner.live_done())
            runner.watcher.finished = True
            self.assertTrue(runner.live_done())
            # wait-настройка важнее случайно взведённого флага watcher
            self.assertFalse(_live_should_finish(cfg, runner))
        finally:
            runner.inputlock.close()

    # ---- цикл пункта 1 / live ---------------------------------------------
    def test_run_live_until_stopped_auto_resumes_wait_after_unexpected_return(self):
        calls = []
        sleeps = []
        actions = iter([None, None, 'quit'])

        def run(cfg):
            calls.append(cfg)
            return next(actions)

        cfg = {'after_game': 'wait'}
        with redirect_stdout(io.StringIO()) as out:
            action = _run_live_until_stopped(cfg, run=run,
                                             sleep=sleeps.append, pause_s=0.25)
        self.assertEqual(action, 'quit')
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(c is cfg for c in calls))
        self.assertEqual(sleeps, [0.25, 0.25])
        text = out.getvalue()
        self.assertEqual(text.count('автоматически продолжаю ждать'), 2)

    def test_run_live_until_stopped_explicit_actions_do_not_restart(self):
        for action in ('exit', 'menu', 'quit'):
            with self.subTest(action=action):
                calls = []
                sleeps = []

                def run(cfg, _a=action):
                    calls.append(cfg)
                    return _a

                with redirect_stdout(io.StringIO()) as out:
                    got = _run_live_until_stopped(
                        {'after_game': 'wait'}, run=run,
                        sleep=sleeps.append, pause_s=0.25)
                self.assertEqual(got, action)
                self.assertEqual(len(calls), 1)
                self.assertEqual(sleeps, [])
                self.assertEqual(out.getvalue(), '')

    def test_run_live_until_stopped_invalid_after_game_auto_resumes(self):
        calls = []
        actions = iter([None, 'menu'])

        def run(cfg):
            calls.append(cfg)
            return next(actions)

        with redirect_stdout(io.StringIO()):
            got = _run_live_until_stopped(
                {'after_game': 'bogus'}, run=run,
                sleep=lambda _s: None, pause_s=0)
        self.assertEqual(got, 'menu')
        self.assertEqual(len(calls), 2)

    def test_run_live_until_stopped_non_wait_unexpected_return_goes_to_menu(self):
        for mode in ('exit', 'menu'):
            with self.subTest(after_game=mode):
                calls = []
                sleeps = []

                def run(cfg):
                    calls.append(cfg)
                    return None

                with redirect_stdout(io.StringIO()) as out:
                    got = _run_live_until_stopped(
                        {'after_game': mode}, run=run,
                        sleep=sleeps.append, pause_s=0.25)
                self.assertEqual(got, 'menu')
                self.assertEqual(len(calls), 1)
                self.assertEqual(sleeps, [])
                self.assertEqual(out.getvalue(), '')

    def test_menu_option_1_auto_resumes_in_wait_without_enter_or_second_1(self):
        cfg = config.default_config()
        cfg['after_game'] = 'wait'
        calls = []
        actions = iter([None, 'menu'])       # неожиданный возврат, затем штатный menu
        banners = []
        sleeps = []
        inputs = iter(['1', '0'])            # Enter/повторный «1» не требуются

        def fake_run(c):
            calls.append(c)
            return next(actions)

        with patch('darkcarnival.main.cfgmod.load', return_value=cfg), \
                patch('darkcarnival.main.banner',
                      side_effect=lambda c: banners.append(c['after_game'])), \
                patch('darkcarnival.main.run_live', side_effect=fake_run), \
                patch('darkcarnival.main.time.sleep',
                      side_effect=lambda s: sleeps.append(s)), \
                patch('builtins.input', side_effect=lambda *a: next(inputs)) as inp, \
                redirect_stdout(io.StringIO()) as out:
            menu()
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(banners), 2)
        self.assertEqual(len(sleeps), 1)
        self.assertIn('автоматически продолжаю ждать', out.getvalue())
        # прочитаны ровно «1» и «0»; никакого «Enter — назад в меню» не было
        self.assertEqual(inp.call_count, 2)

    # ---- run_live: Esc в Dota не выходит, явный Esc выходит ----------------
    def _run_live_script(self, cfg, before_tick):
        region = (10, 20, 1440, 810)
        cfg['display_mode'] = 'window'
        cfg['grid_x'] = 0
        cfg['grid_y'] = 0
        root = _FakeRoot()
        keys = {'esc': False, 'active': True}
        root.before_tick = lambda n: before_tick(n, keys)

        def fake_key(vk):
            return bool(keys['esc']) if vk == 0x1b else False

        def fake_active(_hwnd):
            return bool(keys['active'])

        with patch('tkinter.Tk', return_value=root), \
                patch('darkcarnival.ui.GridWindow', _FakeGridWindow), \
                patch('darkcarnival.main.LiveRunner', _FakeRunner), \
                patch('darkcarnival.main._dota_window', return_value=(0x100, region)), \
                patch('darkcarnival.main.capture.window_active',
                      side_effect=fake_active), \
                patch('darkcarnival.main.capture.backend_name', return_value='test'), \
                patch('darkcarnival.main._key_down', side_effect=fake_key), \
                patch('darkcarnival.main.time.sleep', return_value=None), \
                patch('darkcarnival.main._UPDATE_HANDLE', None), \
                patch('darkcarnival.updater.start_check',
                      return_value=SimpleNamespace(notice=lambda: None)), \
                redirect_stdout(io.StringIO()) as out:
            ret = run_live(cfg)
        return ret, root.ticks, out.getvalue()

    def test_run_live_ignores_esc_while_dota_focused_then_exits_on_explicit_esc(self):
        cfg = config.default_config()
        cfg['after_game'] = 'wait'
        seen = {'ticks_at_esc': []}

        def before_tick(n, keys):
            # Тики 1..4: Esc зажат в Dota (фокус в игре) — выходить нельзя.
            # Тик 5: фокус ушёл в консоль, Esc — явный выход из live.
            if 1 <= n <= 4:
                keys['esc'] = True
                keys['active'] = True
                seen['ticks_at_esc'].append(n)
            elif n >= 5:
                keys['esc'] = True
                keys['active'] = False

        ret, ticks, text = self._run_live_script(cfg, before_tick)
        self.assertEqual(ret, 'quit')
        self.assertEqual(seen['ticks_at_esc'], [1, 2, 3, 4])
        self.assertEqual(ticks, 6)            # тики 0..5, выход только на 5-м
        self.assertIn('Dota 2 не в фокусе', text)

    def test_run_live_wait_ignores_finished_result_and_waits_for_next_game(self):
        # Даже если result.finished ошибочно/устаревше True, в wait после игры
        # live не завершается: ждём явного Esc (здесь — из консоли на тике 4).
        cfg = config.default_config()
        cfg['after_game'] = 'wait'

        def before_tick(n, keys):
            if _FakeRunner.instances:
                _FakeRunner.instances[0].result.finished = True
            if n >= 4:
                keys['esc'] = True
                keys['active'] = False

        ret, ticks, _ = self._run_live_script(cfg, before_tick)
        self.assertEqual(ret, 'quit')
        self.assertEqual(ticks, 5)            # 0..4: три полных тика с «finished»

    def test_run_live_returns_exit_or_menu_only_for_configured_after_game(self):
        for mode in ('exit', 'menu'):
            with self.subTest(after_game=mode):
                _FakeRunner.instances = []
                _FakeGridWindow.instances = []
                cfg = config.default_config()
                cfg['after_game'] = mode

                def before_tick(n, keys):
                    if _FakeRunner.instances:
                        _FakeRunner.instances[0].result.finished = True

                ret, ticks, _ = self._run_live_script(cfg, before_tick)
                self.assertEqual(ret, mode)
                self.assertEqual(ticks, 1)

    def test_run_live_ctrl_c_is_explicit_quit(self):
        cfg = config.default_config()
        cfg['after_game'] = 'wait'
        region = (10, 20, 1440, 810)
        cfg['display_mode'] = 'window'
        cfg['grid_x'] = 0
        cfg['grid_y'] = 0

        class _InterruptRoot(_FakeRoot):
            def mainloop(self):
                raise KeyboardInterrupt

        root = _InterruptRoot()
        with patch('tkinter.Tk', return_value=root), \
                patch('darkcarnival.ui.GridWindow', _FakeGridWindow), \
                patch('darkcarnival.main.LiveRunner', _FakeRunner), \
                patch('darkcarnival.main._dota_window', return_value=(0x100, region)), \
                patch('darkcarnival.main.capture.window_active', return_value=True), \
                patch('darkcarnival.main.capture.backend_name', return_value='test'), \
                patch('darkcarnival.main._key_down', return_value=False), \
                patch('darkcarnival.main._UPDATE_HANDLE', None), \
                patch('darkcarnival.updater.start_check',
                      return_value=SimpleNamespace(notice=lambda: None)), \
                redirect_stdout(io.StringIO()) as out:
            ret = run_live(cfg)
        self.assertEqual(ret, 'quit')
        self.assertIn('Ctrl+C', out.getvalue())
        self.assertTrue(_FakeRunner.instances[0].stopped)


if __name__ == '__main__':
    unittest.main()
