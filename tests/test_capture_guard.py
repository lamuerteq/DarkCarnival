"""Guard-тесты захвата: анализируем только активное окно Dota 2.

Все проверки идут через подменённые win32gui/user32: реальные окна,
хуки и захват экрана не используются.
"""
import ctypes
import subprocess
import sys
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

from darkcarnaval import capture


class FakeUser32:
    """Управляемый user32 для window_active/window_present."""

    def __init__(self, hwnd=0x100, foreground=None, visible=True,
                 iconic=False, valid=True, roots=None):
        self.hwnd = hwnd
        self.foreground = hwnd if foreground is None else foreground
        self.visible = visible
        self.iconic = iconic
        self.valid = valid
        self.roots = dict(roots or {})
        self.calls = []

    def IsWindow(self, hwnd):
        self.calls.append(('IsWindow', hwnd))
        return int(self.valid and hwnd == self.hwnd)

    def IsWindowVisible(self, hwnd):
        self.calls.append(('IsWindowVisible', hwnd))
        return int(self.visible and hwnd == self.hwnd)

    def IsIconic(self, hwnd):
        self.calls.append(('IsIconic', hwnd))
        return int(self.iconic and hwnd == self.hwnd)

    def GetForegroundWindow(self):
        self.calls.append(('GetForegroundWindow',))
        return self.foreground

    def GetAncestor(self, hwnd, flag):
        self.calls.append(('GetAncestor', hwnd, flag))
        if flag != capture.GA_ROOT:
            raise AssertionError(f'неожиданный флаг GetAncestor: {flag}')
        return self.roots.get(hwnd, hwnd)


class FakeWin32Gui:
    """Управляемый win32gui для find_game_window."""

    def __init__(self, windows=(), rects=None, origins=None, enum_error=None,
                 fail_text=None, fail_rect=None, fail_origin=None, iconic=None):
        self.windows = list(windows)      # (hwnd, title, visible)
        self.rects = dict(rects or {})
        self.origins = dict(origins or {})
        self.enum_error = enum_error
        self.fail_text = set(fail_text or ())
        self.fail_rect = set(fail_rect or ())
        self.fail_origin = set(fail_origin or ())
        self.iconic = set(iconic or ())
        self.iconic_calls = []

    def IsWindowVisible(self, hwnd):
        for h, _title, visible in self.windows:
            if h == hwnd:
                return bool(visible)
        return False

    def IsIconic(self, hwnd):
        self.iconic_calls.append(hwnd)
        return hwnd in self.iconic

    def GetWindowText(self, hwnd):
        if hwnd in self.fail_text:
            raise RuntimeError('окно уже закрыто')
        for h, title, _visible in self.windows:
            if h == hwnd:
                return title
        return ''

    def EnumWindows(self, cb, extra):
        if self.enum_error is not None:
            raise self.enum_error
        for hwnd, _title, _visible in self.windows:
            if cb(hwnd, extra) is False:
                break

    def GetClientRect(self, hwnd):
        if hwnd in self.fail_rect:
            raise RuntimeError('GetClientRect failed')
        return self.rects[hwnd]

    def ClientToScreen(self, hwnd, pt):
        if hwnd in self.fail_origin:
            raise RuntimeError('ClientToScreen failed')
        return self.origins.get(hwnd, pt)


class WindowActiveTests(unittest.TestCase):
    def active(self, fake, hwnd=0x100):
        with mock.patch.object(capture, '_user32', return_value=fake), \
                mock.patch.object(capture.os, 'name', 'nt'):
            return capture.window_active(hwnd)

    def test_foreground_same_window_is_active(self):
        fake = FakeUser32(hwnd=0x100, foreground=0x100)
        self.assertTrue(self.active(fake, 0x100))
        self.assertIn(('GetAncestor', 0x100, capture.GA_ROOT), fake.calls)
        self.assertIn(('GetForegroundWindow',), fake.calls)

    def test_foreground_child_of_same_root_is_active(self):
        # Передний план — дочернее окно игры: корневой предок совпадает.
        fake = FakeUser32(hwnd=0x100, foreground=0x200, roots={0x200: 0x100})
        self.assertTrue(self.active(fake, 0x100))
        self.assertIn(('GetAncestor', 0x200, capture.GA_ROOT), fake.calls)

    def test_foreground_other_app_is_not_active(self):
        fake = FakeUser32(hwnd=0x100, foreground=0x300, roots={0x300: 0x300})
        self.assertFalse(self.active(fake, 0x100))

    def test_foreground_zero_is_not_active(self):
        fake = FakeUser32(hwnd=0x100, foreground=0)
        self.assertFalse(self.active(fake, 0x100))
        self.assertNotIn(('GetAncestor', 0x100, capture.GA_ROOT), fake.calls)

    def test_minimized_is_not_active(self):
        fake = FakeUser32(hwnd=0x100, foreground=0x100, iconic=True)
        self.assertFalse(self.active(fake, 0x100))

    def test_invisible_is_not_active(self):
        fake = FakeUser32(hwnd=0x100, foreground=0x100, visible=False)
        self.assertFalse(self.active(fake, 0x100))

    def test_invalid_window_is_not_active(self):
        fake = FakeUser32(hwnd=0x100, foreground=0x100, valid=False)
        self.assertFalse(self.active(fake, 0x100))

    def test_none_hwnd_is_not_active_without_user32(self):
        with mock.patch.object(capture, '_user32') as user32:
            self.assertFalse(capture.window_active(None))
        user32.assert_not_called()

    def test_zero_negative_and_garbage_hwnd_are_not_active(self):
        for bad in (0, -1, '', 'abc', object()):
            with self.subTest(hwnd=bad):
                with mock.patch.object(capture, '_user32') as user32, \
                        mock.patch.object(capture.os, 'name', 'nt'):
                    self.assertFalse(capture.window_active(bad))
                user32.assert_not_called()

    def test_high_64bit_handles_are_compared_exactly(self):
        game = 0x1_0000_1234
        child = 0x2_0000_5678
        fake = FakeUser32(hwnd=game, foreground=child, roots={child: game})
        self.assertTrue(self.active(fake, game))

    def test_zero_root_falls_back_to_window_itself(self):
        fake = FakeUser32(hwnd=0x100, foreground=0x100, roots={0x100: 0})
        self.assertTrue(self.active(fake, 0x100))

    def test_non_windows_returns_true_without_user32(self):
        with mock.patch.object(capture, '_user32', side_effect=AssertionError('не должен зваться')):
            with mock.patch.object(capture.os, 'name', 'posix'):
                self.assertTrue(capture.window_active(0x1234))
                self.assertFalse(capture.window_active(None))

    def test_user32_load_error_returns_false(self):
        with mock.patch.object(capture, '_user32', side_effect=OSError('нет user32')), \
                mock.patch.object(capture.os, 'name', 'nt'):
            self.assertFalse(capture.window_active(0x100))

    def test_method_exceptions_are_swallowed(self):
        for method in ('IsWindow', 'IsWindowVisible', 'IsIconic',
                       'GetForegroundWindow', 'GetAncestor'):
            with self.subTest(method=method):
                fake = FakeUser32(hwnd=0x100, foreground=0x100)
                setattr(fake, method, mock.Mock(side_effect=OSError('boom')))
                self.assertFalse(self.active(fake, 0x100))

    @unittest.skipUnless(capture.os.name == 'nt', 'только Windows')
    def test_native_declarations_are_pointer_sized(self):
        u = capture._user32()
        ptr = ctypes.sizeof(ctypes.c_void_p)
        self.assertEqual(ctypes.sizeof(u.GetForegroundWindow.restype), ptr)
        self.assertEqual(ctypes.sizeof(u.GetAncestor.restype), ptr)
        for fn in (u.GetAncestor, u.IsWindow, u.IsWindowVisible, u.IsIconic):
            self.assertEqual(ctypes.sizeof(fn.argtypes[0]), ptr)
        self.assertEqual(ctypes.sizeof(u.IsWindow.restype), ctypes.sizeof(ctypes.c_long))
        self.assertEqual(len(u.GetAncestor.argtypes), 2)


class WindowPresentTests(unittest.TestCase):
    def present(self, fake, hwnd=0x100):
        with mock.patch.object(capture, '_user32', return_value=fake), \
                mock.patch.object(capture.os, 'name', 'nt'):
            return capture.window_present(hwnd)

    def test_present_window_without_focus_check(self):
        fake = FakeUser32(hwnd=0x100, foreground=0x999)
        self.assertTrue(self.present(fake, 0x100))
        self.assertNotIn(('GetForegroundWindow',), fake.calls)

    def test_not_present_when_minimized_invisible_or_invalid(self):
        for kwargs in ({'iconic': True}, {'visible': False}, {'valid': False}):
            with self.subTest(**kwargs):
                self.assertFalse(self.present(FakeUser32(hwnd=0x100, **kwargs), 0x100))

    def test_none_and_garbage_are_not_present(self):
        with mock.patch.object(capture, '_user32') as user32, \
                mock.patch.object(capture.os, 'name', 'nt'):
            for bad in (None, 0, -3, 'xxx', object()):
                self.assertFalse(capture.window_present(bad))
        user32.assert_not_called()

    def test_non_windows_returns_true(self):
        with mock.patch.object(capture, '_user32', side_effect=AssertionError('не должен зваться')):
            with mock.patch.object(capture.os, 'name', 'posix'):
                self.assertTrue(capture.window_present(0x1234))
                self.assertFalse(capture.window_present(None))

    def test_exceptions_return_false(self):
        fake = FakeUser32(hwnd=0x100)
        fake.IsWindow = mock.Mock(side_effect=OSError('boom'))
        self.assertFalse(self.present(fake, 0x100))
        with mock.patch.object(capture, '_user32', side_effect=OSError('boom')), \
                mock.patch.object(capture.os, 'name', 'nt'):
            self.assertFalse(capture.window_present(0x100))


_DEFAULT_TITLE = object()


class FindGameWindowTests(unittest.TestCase):
    def find(self, fake, title_part=_DEFAULT_TITLE):
        with mock.patch.dict(sys.modules, {'win32gui': fake}):
            if title_part is _DEFAULT_TITLE:
                return capture.find_game_window()
            return capture.find_game_window(title_part)

    def test_exact_title_selected_and_browser_tab_ignored(self):
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2 wiki — браузер', True),
                     (20, 'Dota 2', True),
                     (30, 'Dota 2', False)],
            rects={10: (0, 0, 1280, 720), 20: (0, 0, 1600, 900)},
            origins={10: (100, 100), 20: (50, 70)})
        self.assertEqual(self.find(fake), (20, 50, 70, 1600, 900))

    def test_substring_only_windows_return_none_even_when_visible(self):
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2 wiki — браузер', True),
                     (11, 'Dota 2 - main', True),
                     (12, 'My Dota 2 stream', True),
                     (13, 'Dota 2', False)],
            rects={10: (0, 0, 1280, 720), 11: (0, 0, 800, 600),
                   12: (0, 0, 640, 480)},
            origins={10: (100, 100), 11: (10, 10), 12: (20, 20)})
        self.assertIsNone(self.find(fake))

    def test_case_insensitive_and_custom_title(self):
        fake = FakeWin32Gui(
            windows=[(40, '  DOTA 2  ', True), (41, 'Блокнот', True)],
            rects={40: (0, 0, 1920, 1080), 41: (0, 0, 640, 480)},
            origins={40: (-1920, 0), 41: (5, 5)})
        self.assertEqual(self.find(fake), (40, -1920, 0, 1920, 1080))
        self.assertEqual(self.find(fake, 'dota 2'), (40, -1920, 0, 1920, 1080))
        self.assertEqual(self.find(fake, 'блокнот'), (41, 5, 5, 640, 480))
        self.assertEqual(self.find(fake, '  БЛОКНОТ '), (41, 5, 5, 640, 480))
        # подстрока пользовательского заголовка тоже не подходит
        self.assertIsNone(self.find(fake, 'Блок'))

    def test_empty_whitespace_or_none_title_returns_none(self):
        fake = FakeWin32Gui(
            windows=[(60, '', True), (61, '   ', True), (62, 'Dota 2', True)],
            rects={60: (0, 0, 800, 600), 61: (0, 0, 800, 600),
                   62: (0, 0, 1600, 900)},
            origins={60: (1, 1), 61: (2, 2), 62: (3, 3)})
        for bad in ('', '   ', '\t\n', None):
            with self.subTest(title=bad):
                self.assertIsNone(self.find(fake, bad))

    def test_minimized_exact_window_is_skipped(self):
        # Свёрнутое окно остаётся IsWindowVisible, а клиентский rect у него
        # иконный (160x28 на -32000,-32000) — IsIconic обязателен.
        fake = FakeWin32Gui(
            windows=[(20, 'Dota 2', True), (11, 'Dota 2 wiki', True)],
            rects={20: (0, 0, 160, 28), 11: (0, 0, 800, 600)},
            origins={20: (-32000, -32000), 11: (5, 6)},
            iconic={20})
        self.assertIsNone(self.find(fake))
        self.assertIn(20, fake.iconic_calls)

    def test_minimized_window_skipped_but_normal_exact_window_selected(self):
        fake = FakeWin32Gui(
            windows=[(20, 'Dota 2', True), (21, 'Dota 2', True)],
            rects={20: (0, 0, 160, 28), 21: (0, 0, 1600, 900)},
            origins={20: (-32000, -32000), 21: (11, 22)},
            iconic={20})
        self.assertEqual(self.find(fake), (21, 11, 22, 1600, 900))

    def test_no_window_or_only_hidden_returns_none(self):
        self.assertIsNone(self.find(FakeWin32Gui()))
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2', False), (11, 'Dota 2 wiki', True)],
            rects={10: (0, 0, 1600, 900), 11: (0, 0, 800, 600)},
            origins={11: (5, 6)})
        # Скрытое точное окно не участвует; на вкладку браузера не откатываемся.
        self.assertIsNone(self.find(fake))

    def test_missing_win32gui_returns_none(self):
        with mock.patch.dict(sys.modules, {'win32gui': None}):
            self.assertIsNone(capture.find_game_window())

    def test_enum_windows_error_returns_none(self):
        fake = FakeWin32Gui(enum_error=RuntimeError('EnumWindows failed'))
        self.assertIsNone(self.find(fake))

    def test_rect_and_origin_errors_return_none(self):
        windows = [(20, 'Dota 2', True)]
        rects = {20: (0, 0, 1600, 900)}
        self.assertIsNone(self.find(FakeWin32Gui(windows, rects, fail_rect={20})))
        self.assertIsNone(self.find(FakeWin32Gui(windows, rects, fail_origin={20})))

    def test_zero_or_negative_client_area_returns_none(self):
        for rect in ((0, 0, 0, 0), (0, 0, -10, 100), (0, 0, 100, -1)):
            with self.subTest(rect=rect):
                fake = FakeWin32Gui(windows=[(20, 'Dota 2', True)],
                                    rects={20: rect})
                self.assertIsNone(self.find(fake))

    def test_broken_window_is_skipped(self):
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2', True), (20, 'Dota 2', True)],
            rects={10: (0, 0, 800, 600), 20: (0, 0, 1600, 900)},
            origins={20: (11, 22)},
            fail_text={10})
        self.assertEqual(self.find(fake), (20, 11, 22, 1600, 900))

    def test_zero_rect_first_exact_window_falls_through_to_next_valid(self):
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2', True), (20, 'Dota 2', True)],
            rects={10: (0, 0, 0, 0), 20: (0, 0, 1600, 900)},
            origins={20: (11, 22)})
        self.assertEqual(self.find(fake), (20, 11, 22, 1600, 900))

    def test_negative_rect_first_exact_window_falls_through_to_next_valid(self):
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2', True), (20, 'Dota 2', True)],
            rects={10: (0, 0, -10, 100), 20: (0, 0, 1600, 900)},
            origins={20: (11, 22)})
        self.assertEqual(self.find(fake), (20, 11, 22, 1600, 900))

    def test_first_exact_window_rect_error_falls_through_to_next_valid(self):
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2', True), (20, 'Dota 2', True)],
            rects={10: (0, 0, 800, 600), 20: (0, 0, 1600, 900)},
            origins={20: (11, 22)},
            fail_rect={10})
        self.assertEqual(self.find(fake), (20, 11, 22, 1600, 900))

    def test_first_exact_window_origin_error_falls_through_to_next_valid(self):
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2', True), (20, 'Dota 2', True)],
            rects={10: (0, 0, 800, 600), 20: (0, 0, 1600, 900)},
            origins={20: (11, 22)},
            fail_origin={10})
        self.assertEqual(self.find(fake), (20, 11, 22, 1600, 900))

    def test_all_exact_candidates_broken_returns_none(self):
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2', True), (11, 'Dota 2', True),
                     (12, 'Dota 2', True)],
            rects={10: (0, 0, 0, 0), 11: (0, 0, 800, 600),
                   12: (0, 0, 800, 600)},
            origins={12: (11, 22)},
            fail_rect={11},
            fail_origin={12})
        self.assertIsNone(self.find(fake))


class ScreenCaptureApiTests(unittest.TestCase):
    def test_public_fields_and_fps_clamp(self):
        cap = capture.ScreenCapture((10, 20, 300, 200), fps=1)
        self.assertEqual(cap.region, (10, 20, 300, 200))
        self.assertEqual(cap.fps, 5)
        self.assertIsNone(cap.error)
        self.assertEqual(capture.ScreenCapture((0, 0, 1, 1), fps=999).fps, 240)

    def test_latest_with_seq_initially_empty_then_returns_last_frame(self):
        cap = capture.ScreenCapture((0, 0, 10, 10))
        self.assertEqual(cap.latest_with_seq(), (None, -1, 0.0))
        frame = np.zeros((4, 5, 3), np.uint8)
        with cap._lock:
            cap._frame, cap._seq, cap._ts = frame, 7, 1.5
        got_frame, seq, ts = cap.latest_with_seq()
        self.assertIs(got_frame, frame)
        self.assertEqual((seq, ts), (7, 1.5))

    def test_start_without_backend_raises(self):
        cap = capture.ScreenCapture((0, 0, 100, 100))
        with mock.patch.object(capture, '_HAS_BETTERCAM', False), \
                mock.patch.object(capture, '_HAS_MSS', False):
            with self.assertRaises(RuntimeError):
                cap.start()
        self.assertIsNone(cap._thread)

    def test_start_rejects_empty_region_without_thread(self):
        for region in ((0, 0, 0, 100), (0, 0, 100, -1), None, (1, 2, 3)):
            with self.subTest(region=region):
                cap = capture.ScreenCapture(region)
                with mock.patch.object(capture, '_HAS_BETTERCAM', False), \
                        mock.patch.object(capture, '_HAS_MSS', True), \
                        mock.patch.object(capture.threading, 'Thread') as thread:
                    self.assertIs(cap.start(), cap)
                thread.assert_not_called()
                self.assertIsNone(cap._thread)
                self.assertIn('область захвата', cap.error)

    def test_start_is_idempotent_while_running(self):
        created = []

        class FakeThread:
            def __init__(self, target=None, daemon=None):
                self.target, self.daemon = target, daemon
                self.started = False
                created.append(self)

            def start(self):
                self.started = True

            def is_alive(self):
                return self.started

            def join(self, timeout=None):
                pass

        cap = capture.ScreenCapture((10, 20, 300, 200))
        with mock.patch.object(capture, '_HAS_BETTERCAM', False), \
                mock.patch.object(capture, '_HAS_MSS', True), \
                mock.patch.object(capture.threading, 'Thread', FakeThread):
            self.assertIs(cap.start(), cap)
            self.assertIs(cap.start(), cap)
        self.assertEqual(len(created), 1)
        self.assertTrue(created[0].started)
        self.assertTrue(created[0].daemon)
        self.assertEqual(cap.region, (10, 20, 300, 200))
        cap.stop()
        self.assertTrue(cap._stop.is_set())

    def test_alive_before_start_during_run_and_after_stop(self):
        cap = capture.ScreenCapture((0, 0, 16, 16), fps=60)
        self.assertFalse(cap.alive())

        def blocking_loop():
            cap._stop.wait(2.0)

        with mock.patch.object(capture, '_use_bettercam', return_value=False), \
                mock.patch.object(capture, '_HAS_MSS', True), \
                mock.patch.object(cap, '_loop_mss', side_effect=blocking_loop):
            self.assertIs(cap.start(), cap)
            self.assertTrue(cap.alive())
            cap.stop()
        self.assertFalse(cap.alive())

    def test_alive_false_after_thread_exits_on_its_own(self):
        cap = capture.ScreenCapture((0, 0, 16, 16), fps=60)

        def quick_loop():
            return None

        with mock.patch.object(capture, '_use_bettercam', return_value=False), \
                mock.patch.object(capture, '_HAS_MSS', True), \
                mock.patch.object(cap, '_loop_mss', side_effect=quick_loop):
            cap.start()
            cap._thread.join(2.0)
        self.assertFalse(cap.alive())

    def test_start_after_stop_timeout_starts_new_generation(self):
        cap = capture.ScreenCapture((0, 0, 8, 6), fps=60)
        old_entered = threading.Event()
        second_entered = threading.Event()
        release_old = threading.Event()
        release_new = threading.Event()
        grab_threads = []
        grab_lock = threading.Lock()

        def on_grab(_mon):
            with grab_lock:
                idx = len(grab_threads)
                grab_threads.append(threading.get_ident())
            if idx == 0:
                old_entered.set()
                release_old.wait(5.0)      # старый поток завис в захвате
            elif idx == 1:
                second_entered.set()       # новый поток отдаст один кадр
            else:
                release_new.wait(5.0)      # и остановится перед следующим

        ctx = FakeMssContext(on_grab=on_grab)
        real_join = capture.threading.Thread.join

        def short_join(thread, timeout=None):
            return real_join(thread, 0.05 if timeout is not None else None)

        try:
            with mock.patch.dict(sys.modules, {'mss': mss_module(ctx)}), \
                    mock.patch.object(capture, '_use_bettercam', return_value=False), \
                    mock.patch.object(capture, '_HAS_MSS', True):
                cap.start()
                old_thread = cap._thread
                old_stop = cap._stop
                self.assertTrue(old_entered.wait(2.0))
                self.assertTrue(cap.alive())
                with mock.patch.object(capture.threading.Thread, 'join', short_join):
                    cap.stop()             # join истёк, старый поток ещё жив
                self.assertTrue(old_stop.is_set())
                self.assertTrue(old_thread.is_alive())

                with cap._lock:
                    cap._frame = np.ones((6, 8, 3), np.uint8)
                    cap._seq = 42
                    cap._ts = 123.0
                cap.error = 'старая ошибка'
                cap.backend = 'bettercam'

                self.assertIs(cap.start(), cap)
                new_thread = cap._thread
                new_stop = cap._stop
                self.assertIsNot(new_thread, old_thread)
                self.assertIsNot(new_stop, old_stop)
                self.assertNotEqual(new_thread.ident, old_thread.ident)
                self.assertFalse(new_stop.is_set())
                self.assertTrue(cap.alive())
                self.assertTrue(second_entered.wait(2.0))
                self.assertEqual(grab_threads[0], old_thread.ident)
                self.assertEqual(grab_threads[1], new_thread.ident)

                deadline = time.monotonic() + 2.0
                while cap.latest_with_seq()[1] < 1 and time.monotonic() < deadline:
                    time.sleep(0.005)
                frame, seq, _ts = cap.latest_with_seq()
                self.assertIsNotNone(frame)
                self.assertEqual(seq, 1)       # старые seq=42 сброшены
                self.assertIsNone(cap.error)
                self.assertEqual(cap.backend, 'mss')
                self.assertIs(cap._thread, new_thread)
                self.assertTrue(cap.alive())

                # Старый поток доработал grab и вышел: новое состояние не тронуто.
                release_old.set()
                old_thread.join(2.0)
                self.assertFalse(old_thread.is_alive())
                self.assertTrue(cap.alive())
                self.assertIs(cap._thread, new_thread)
                self.assertIs(cap._stop, new_stop)
                self.assertEqual(cap.latest_with_seq(), (frame, 1, _ts))
                self.assertIsNone(cap.error)
                self.assertEqual(cap.backend, 'mss')

                release_new.set()
                cap.stop()
                self.assertFalse(cap.alive())
                self.assertTrue(new_stop.is_set())
        finally:
            release_old.set()
            release_new.set()
            # не оставляем фоновые потоки теста, если проверка упала раньше
            for thread in (cap._thread,):
                if thread is not None and thread.is_alive():
                    cap.stop()

    def test_start_after_full_stop_resets_stale_state(self):
        cap = capture.ScreenCapture((0, 0, 16, 16), fps=60)
        entered = threading.Event()

        def idle_loop():
            entered.set()
            cap._active_stop().wait(2.0)

        with mock.patch.object(capture, '_use_bettercam', return_value=False), \
                mock.patch.object(capture, '_HAS_MSS', True), \
                mock.patch.object(cap, '_loop_mss', side_effect=idle_loop):
            cap.start()
            self.assertTrue(entered.wait(2.0))
            with cap._lock:
                cap._frame = np.ones((4, 5, 3), np.uint8)
                cap._seq = 7
                cap._ts = 9.5
            cap.error = 'старая ошибка'
            cap.backend = 'bettercam'
            cap.stop()
            self.assertFalse(cap.alive())
            # stop() кадр не обязан чистить, а вот новый start() — обязан.
            self.assertIsNotNone(cap.error)
            self.assertEqual(cap.latest_with_seq()[1], 7)

            second_entered = threading.Event()

            def second_loop():
                second_entered.set()
                cap._active_stop().wait(2.0)

            with mock.patch.object(cap, '_loop_mss', side_effect=second_loop):
                self.assertIs(cap.start(), cap)
                self.assertEqual(cap.latest_with_seq(), (None, -1, 0.0))
                self.assertIsNone(cap.error)
                self.assertIsNone(cap.backend)
                self.assertTrue(second_entered.wait(2.0))
                self.assertTrue(cap.alive())
                self.assertEqual(cap.latest_with_seq(), (None, -1, 0.0))
                self.assertIsNone(cap.error)
                self.assertIsNone(cap.backend)
                cap.stop()
                self.assertFalse(cap.alive())


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class FakeBetterCam:
    def __init__(self, on_grab=None, grab_error=None):
        self.on_grab = on_grab
        self.grab_error = grab_error
        self.grabs = []
        self.released = 0

    def grab(self, region=None):
        self.grabs.append(region)
        if self.on_grab is not None:
            self.on_grab(region)
        if self.grab_error is not None:
            raise self.grab_error
        return np.zeros((region[3] - region[1], region[2] - region[0], 3), np.uint8)

    def release(self):
        self.released += 1


class FakeMssContext:
    def __init__(self, on_grab=None, grab_error=None):
        self.on_grab = on_grab
        self.grab_error = grab_error
        self.grabs = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def grab(self, mon):
        self.grabs.append(dict(mon))
        if self.on_grab is not None:
            self.on_grab(mon)
        if self.grab_error is not None:
            raise self.grab_error
        return np.zeros((mon['height'], mon['width'], 4), np.uint8)


def bettercam_module(cam):
    return types.SimpleNamespace(create=mock.Mock(return_value=cam))


def mss_module(ctx):
    return types.SimpleNamespace(mss=mock.Mock(return_value=ctx))


class ScreenCaptureLoopTests(unittest.TestCase):
    def test_bettercam_ts_is_grab_start_and_cam_released_on_stop(self):
        cap = capture.ScreenCapture((0, 0, 8, 6), fps=60)
        clock = FakeClock(1000.0)

        def slow_grab(_region):
            clock.now += 50.0          # grab занял 50 секунд условного времени
            cap._stop.set()

        cam = FakeBetterCam(on_grab=slow_grab)
        with mock.patch.dict(sys.modules, {'bettercam': bettercam_module(cam)}), \
                mock.patch.object(capture.time, 'perf_counter', clock), \
                mock.patch.object(capture, '_HAS_MSS', False):
            cap._loop_bettercam()

        frame, seq, ts = cap.latest_with_seq()
        self.assertEqual((seq, ts), (1, 1000.0))   # время ДО grab, не 1050.0
        self.assertEqual(frame.shape, (6, 8, 3))
        self.assertEqual(cam.grabs, [(0, 0, 8, 6)])
        self.assertEqual(cam.released, 1)
        self.assertEqual(cap.backend, 'bettercam')

    def test_bettercam_cam_released_when_stopped_before_first_grab(self):
        cap = capture.ScreenCapture((0, 0, 8, 6), fps=60)
        cap._stop.set()
        cam = FakeBetterCam()
        with mock.patch.dict(sys.modules, {'bettercam': bettercam_module(cam)}), \
                mock.patch.object(capture, '_HAS_MSS', False):
            cap._loop_bettercam()
        self.assertEqual(cam.grabs, [])
        self.assertEqual(cam.released, 1)

    def test_bettercam_fallback_releases_cam_once_before_mss(self):
        cap = capture.ScreenCapture((0, 0, 8, 6), fps=60)
        cam = FakeBetterCam(grab_error=RuntimeError('dd lost'))
        cap._loop_mss = mock.Mock(return_value='mss-fallback')
        with mock.patch.dict(sys.modules, {'bettercam': bettercam_module(cam)}), \
                mock.patch.object(capture, '_HAS_MSS', True):
            result = cap._loop_bettercam()
        self.assertEqual(result, 'mss-fallback')
        self.assertEqual(cam.released, 1)     # без двойного release в finally
        cap._loop_mss.assert_called_once_with()
        self.assertIn('bettercam', cap.error)

    def test_mss_ts_is_grab_start_time(self):
        cap = capture.ScreenCapture((10, 20, 8, 6), fps=60)
        clock = FakeClock(2000.0)

        def slow_grab(_mon):
            clock.now += 75.0
            cap._stop.set()

        ctx = FakeMssContext(on_grab=slow_grab)
        with mock.patch.dict(sys.modules, {'mss': mss_module(ctx)}), \
                mock.patch.object(capture.time, 'perf_counter', clock):
            cap._loop_mss()

        frame, seq, ts = cap.latest_with_seq()
        self.assertEqual((seq, ts), (1, 2000.0))   # не 2075.0 (время после grab)
        self.assertEqual(frame.shape, (6, 8, 3))
        self.assertTrue(ctx.closed)
        self.assertEqual(ctx.grabs,
                         [{'left': 10, 'top': 20, 'width': 8, 'height': 6}])
        self.assertEqual(cap.backend, 'mss')


class GrabOnceTests(unittest.TestCase):
    def test_bettercam_returns_frame_and_releases_cam(self):
        cam = FakeBetterCam()
        with mock.patch.dict(sys.modules, {'bettercam': bettercam_module(cam)}), \
                mock.patch.object(capture, '_use_bettercam', return_value=True), \
                mock.patch.object(capture, '_HAS_MSS', False):
            img = capture.grab_once((5, 6, 8, 6))
        self.assertEqual(img.shape, (6, 8, 3))
        self.assertEqual(cam.grabs, [(5, 6, 13, 12)])
        self.assertEqual(cam.released, 1)

    def test_bettercam_exception_releases_cam(self):
        cam = FakeBetterCam(grab_error=OSError('dd lost'))
        with mock.patch.dict(sys.modules, {'bettercam': bettercam_module(cam)}), \
                mock.patch.object(capture, '_use_bettercam', return_value=True), \
                mock.patch.object(capture, '_HAS_MSS', False):
            with self.assertRaises(RuntimeError):
                capture.grab_once((0, 0, 8, 6))
        self.assertEqual(cam.released, 1)

    def test_mss_returns_frame_with_mocked_backend(self):
        ctx = FakeMssContext()
        with mock.patch.dict(sys.modules, {'mss': mss_module(ctx)}), \
                mock.patch.object(capture, '_use_bettercam', return_value=False), \
                mock.patch.object(capture, '_HAS_MSS', True):
            img = capture.grab_once((1, 2, 8, 6))
        self.assertEqual(img.shape, (6, 8, 3))
        self.assertTrue(ctx.closed)
        self.assertEqual(ctx.grabs,
                         [{'left': 1, 'top': 2, 'width': 8, 'height': 6}])


class PresenceTests(unittest.TestCase):
    """game_presence: ready / minimized / running / none без реальных окон и процессов."""

    def presence(self, fake, title_part=_DEFAULT_TITLE, process=False, platform='nt'):
        with mock.patch.dict(sys.modules, {'win32gui': fake}), \
                mock.patch.object(capture.os, 'name', platform), \
                mock.patch.object(capture, '_process_running', return_value=process) as proc:
            if title_part is _DEFAULT_TITLE:
                result = capture.game_presence()
            else:
                result = capture.game_presence(title_part)
        return result, proc

    def test_usable_exact_window_is_ready_without_process_query(self):
        fake = FakeWin32Gui(
            windows=[(20, 'Dota 2', True)],
            rects={20: (0, 0, 1600, 900)},
            origins={20: (50, 70)})
        result, proc = self.presence(fake, process=True)
        self.assertEqual(result, 'ready')
        proc.assert_not_called()

    def test_iconic_exact_window_is_minimized_without_process_query(self):
        fake = FakeWin32Gui(
            windows=[(20, 'Dota 2', True)],
            rects={20: (0, 0, 160, 28)},
            origins={20: (-32000, -32000)},
            iconic={20})
        result, proc = self.presence(fake, process=True)
        self.assertEqual(result, 'minimized')
        proc.assert_not_called()

    def test_zero_or_negative_rect_exact_window_is_minimized(self):
        for rect in ((0, 0, 0, 0), (0, 0, -10, 100), (0, 0, 100, -1)):
            with self.subTest(rect=rect):
                fake = FakeWin32Gui(
                    windows=[(20, 'Dota 2', True)],
                    rects={20: rect})
                result, proc = self.presence(fake, process=True)
                self.assertEqual(result, 'minimized')
                proc.assert_not_called()

    def test_hidden_exact_window_is_minimized(self):
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2', False)],
            rects={10: (0, 0, 1600, 900)},
            origins={10: (5, 6)})
        result, proc = self.presence(fake, process=True)
        self.assertEqual(result, 'minimized')
        proc.assert_not_called()

    def test_custom_title_minimized_window_is_minimized(self):
        fake = FakeWin32Gui(
            windows=[(40, '  БЛОКНОТ  ', False)],
            rects={40: (0, 0, 640, 480)})
        result, proc = self.presence(fake, 'блокнот', process=True)
        self.assertEqual(result, 'minimized')
        proc.assert_not_called()

    def test_no_window_but_running_process_is_running(self):
        result, proc = self.presence(FakeWin32Gui(), process=True)
        self.assertEqual(result, 'running')
        proc.assert_called_once_with('dota2.exe')

    def test_no_window_and_no_process_is_none(self):
        result, proc = self.presence(FakeWin32Gui(), process=False)
        self.assertEqual(result, 'none')
        proc.assert_called_once_with('dota2.exe')

    def test_empty_none_whitespace_title_is_none_without_process_query(self):
        fake = FakeWin32Gui(
            windows=[(20, 'Dota 2', True)],
            rects={20: (0, 0, 1600, 900)},
            origins={20: (5, 6)})
        for bad in ('', '   ', '\t\n', None):
            with self.subTest(title=bad):
                result, proc = self.presence(fake, bad, process=True)
                self.assertEqual(result, 'none')
                proc.assert_not_called()

    def test_browser_tab_is_not_minimized_and_falls_through(self):
        # Точное совпадение заголовка действует и для minimized-детекции:
        # вкладка браузера «Dota 2 wiki» не считается окном игры.
        fake = FakeWin32Gui(
            windows=[(10, 'Dota 2 wiki — браузер', True),
                     (11, 'Dota 2 - main', True),
                     (12, 'My Dota 2 stream', True)],
            rects={10: (0, 0, 1280, 720), 11: (0, 0, 800, 600),
                   12: (0, 0, 640, 480)},
            origins={10: (100, 100), 11: (10, 10), 12: (20, 20)})
        result, proc = self.presence(fake, process=False)
        self.assertEqual(result, 'none')
        proc.assert_called_once_with('dota2.exe')
        result, proc = self.presence(fake, process=True)
        self.assertEqual(result, 'running')
        proc.assert_called_once_with('dota2.exe')

    def test_custom_non_dota_title_skips_process_check(self):
        result, proc = self.presence(FakeWin32Gui(), 'Блокнот', process=True)
        self.assertEqual(result, 'none')
        proc.assert_not_called()

    def test_enum_windows_error_is_swallowed(self):
        fake = FakeWin32Gui(enum_error=RuntimeError('EnumWindows failed'))
        result, _proc = self.presence(fake, process=False)
        self.assertEqual(result, 'none')
        result, _proc = self.presence(fake, process=True)
        self.assertEqual(result, 'running')

    def test_find_game_window_exception_is_swallowed(self):
        with mock.patch.object(capture, 'find_game_window', side_effect=OSError('boom')), \
                mock.patch.object(capture.os, 'name', 'nt'), \
                mock.patch.object(capture, '_process_running') as proc:
            self.assertEqual(capture.game_presence(), 'none')
        proc.assert_not_called()

    def test_process_helper_exception_is_swallowed(self):
        fake = FakeWin32Gui()
        with mock.patch.dict(sys.modules, {'win32gui': fake}), \
                mock.patch.object(capture.os, 'name', 'nt'), \
                mock.patch.object(capture, '_process_running', side_effect=OSError('tasklist failed')):
            self.assertEqual(capture.game_presence(), 'none')

    def test_missing_win32gui_falls_through_to_process_check(self):
        with mock.patch.dict(sys.modules, {'win32gui': None}), \
                mock.patch.object(capture.os, 'name', 'nt'), \
                mock.patch.object(capture, '_process_running', return_value=True) as proc:
            self.assertEqual(capture.game_presence(), 'running')
        proc.assert_called_once_with('dota2.exe')

    def test_non_windows_ready_or_none_without_process_or_fallback(self):
        usable = FakeWin32Gui(
            windows=[(20, 'Dota 2', True)],
            rects={20: (0, 0, 1600, 900)},
            origins={20: (11, 22)})
        result, proc = self.presence(usable, process=True, platform='posix')
        self.assertEqual(result, 'ready')
        proc.assert_not_called()

        minimized = FakeWin32Gui(
            windows=[(20, 'Dota 2', True)],
            rects={20: (0, 0, 160, 28)},
            origins={20: (-32000, -32000)},
            iconic={20})
        with mock.patch.dict(sys.modules, {'win32gui': minimized}), \
                mock.patch.object(capture.os, 'name', 'posix'), \
                mock.patch.object(capture, '_process_running') as proc, \
                mock.patch.object(capture, '_exact_title_window_exists') as exact:
            self.assertEqual(capture.game_presence(), 'none')
        exact.assert_not_called()
        proc.assert_not_called()

    def test_process_running_parses_tasklist_output(self):
        completed = types.SimpleNamespace(
            stdout='dota2.exe                    1234 Console                    1    500 000 K\r\n')
        with mock.patch.object(capture.os, 'name', 'nt'), \
                mock.patch('subprocess.run', return_value=completed) as run:
            self.assertTrue(capture._process_running('dota2.exe'))
        cmd = run.call_args[0][0]
        self.assertEqual(cmd[:4], ['tasklist', '/FI', 'IMAGENAME eq dota2.exe', '/NH'])
        kwargs = run.call_args[1]
        self.assertEqual(kwargs.get('timeout'), 2)
        self.assertTrue(kwargs.get('capture_output'))
        self.assertTrue(kwargs.get('text'))

        with mock.patch.object(capture.os, 'name', 'nt'), \
                mock.patch('subprocess.run', return_value=types.SimpleNamespace(
                    stdout='INFO: No tasks are running which match the specified criteria.')):
            self.assertFalse(capture._process_running('dota2.exe'))

    def test_process_running_errors_and_non_windows_return_false(self):
        with mock.patch.object(capture.os, 'name', 'nt'), \
                mock.patch('subprocess.run', side_effect=subprocess.TimeoutExpired('tasklist', 2)):
            self.assertFalse(capture._process_running('dota2.exe'))
        with mock.patch.object(capture.os, 'name', 'nt'), \
                mock.patch('subprocess.run', side_effect=OSError('tasklist missing')):
            self.assertFalse(capture._process_running('dota2.exe'))
        with mock.patch.object(capture.os, 'name', 'posix'), \
                mock.patch('subprocess.run') as run:
            self.assertFalse(capture._process_running('dota2.exe'))
        run.assert_not_called()
        with mock.patch.object(capture.os, 'name', 'nt'), \
                mock.patch('subprocess.run') as run:
            self.assertFalse(capture._process_running(''))
        run.assert_not_called()

    def test_dota_process_running_checks_dota2_exe(self):
        with mock.patch.object(capture, '_process_running', return_value=True) as proc:
            self.assertTrue(capture._dota_process_running())
        proc.assert_called_once_with('dota2.exe')


if __name__ == '__main__':
    unittest.main()
