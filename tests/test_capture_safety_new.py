"""Проверки без настоящего экрана, Win32 hook и блокировки мыши."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from darkcarnival import capture
from darkcarnival.inputlock import MouseLock, _WindowsBackend


class LockSafetyTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.backend = Mock()
        self.backend.call.side_effect = lambda fn: fn()
        self.backend.f8_down.return_value = False
        self.lock = MouseLock(backend=self.backend, clock=lambda: self.now,
                              max_lock_s=10**400, watchdog_s='120', logger=None)
        self.addCleanup(self.lock.close)

    def test_hard_limits(self):
        self.assertTrue(self.lock.lock())
        self.now = 2.0
        self.lock.heartbeat()
        self.assertEqual(self.lock.last_reason, 'watchdog')
        self.assertTrue(self.lock.lock())
        for self.now in range(3, 32):
            self.lock.heartbeat()
            self.assertTrue(self.lock.locked)
        self.now = 32.0
        self.assertFalse(self.lock.lock())
        self.assertEqual(self.lock.last_reason, 'max_lock')
        self.assertEqual(self.backend.release.call_count, 2)

    def test_bad_values_are_rejected_before_backend_start(self):
        for value in (None, {}, True, 'oops', 'NaN', 'inf', -1, 0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                MouseLock(backend=self.backend, max_lock_s=value)
        self.backend.start.assert_called_once()

    def test_f8_during_acquire_and_repeated_lock(self):
        self.backend.f8_down.side_effect = [False, True, False, False, True]
        self.assertFalse(self.lock.lock())
        self.assertEqual(self.lock.last_reason, 'f8')
        self.assertTrue(self.lock.lock())
        self.assertFalse(self.lock.lock())
        self.assertEqual(self.lock.last_reason, 'f8')
        self.assertEqual(self.backend.release.call_count, 2)

    def test_cleanup_attempts_all_native_resources(self):
        backend = _WindowsBackend.__new__(_WindowsBackend)
        backend._u, backend._k = Mock(), Mock()
        backend.release = Mock(side_effect=OSError())
        backend._timer, backend._hook = 7, 8
        backend._console_callback, backend._console_registered = object(), True
        with self.assertRaises(OSError):
            backend._cleanup()
        backend._u.KillTimer.assert_called_once_with(None, 7)
        backend._u.UnhookWindowsHookEx.assert_called_once_with(8)
        backend._k.SetConsoleCtrlHandler.assert_called_once_with(backend._console_callback, False)


class CaptureSafetyTests(unittest.TestCase):
    def setUp(self):
        self.cap = capture.ScreenCapture((0, 0, 3, 2))

    def test_bounded_ordered_snapshots_with_reused_storage(self):
        cap = self.cap
        self.assertEqual(cap.buffer_size, 1)
        cap.buffer_size = 100
        self.assertEqual(cap.buffer_size, 16)
        cap.buffer_size = 6
        img = np.empty((2, 3, 3), np.uint8)
        for seq in range(1, 9):
            img.fill(seq)
            cap._commit_frame(*cap._loop_context(), img, seq / 10)
        img.fill(0)
        self.assertEqual([(int(f[0, 0, 0]), n, t) for f, n, t in cap.frames_after(-1)],
                         [(n, n, n / 10) for n in range(3, 9)])
        self.assertEqual([n for _, n, _ in cap.frames_after(6)], [7, 8])
        self.assertEqual(cap.frames_after(8), [])
        cap.buffer_size = 2
        self.assertEqual([n for _, n, _ in cap.frames_after(0)], [7, 8])
        for size in (0, -1, None, 'bad', float('inf')):
            cap.buffer_size = size
            self.assertEqual(cap.buffer_size, 1)
        self.assertEqual(cap.frames_after(0), [cap.latest_with_seq()])

    def test_pause_discards_inflight_grab_without_reusing_sequence(self):
        cap = self.cap
        args = (*cap._loop_context(), np.zeros((2, 3, 4), np.uint8)[:, :, :3])
        cap._commit_frame(*args, 1.0)
        cap.suspended = True
        cap._commit_frame(*args, 2.0)
        self.assertEqual(cap.latest_with_seq(), (None, -1, 0.0))
        with patch.object(capture.time, 'perf_counter', return_value=4.0):
            cap.suspended = False
        cap._commit_frame(*args, 3.0)
        self.assertEqual(cap.frames_after(0), [])
        cap._commit_frame(*args, 5.0)
        frame, seq, ts = cap.latest_with_seq()
        self.assertTrue(frame.flags.c_contiguous)
        self.assertEqual((seq, ts), (2, 5.0))

    def test_both_loops_wait_without_grabbing_while_suspended(self):
        for name in ('bettercam', 'mss'):
            cap = capture.ScreenCapture((0, 0, 3, 2))
            cap.suspended = True
            cam = MagicMock()
            cam.__enter__.return_value = cam
            module = SimpleNamespace(create=lambda **kw: cam, mss=lambda: cam)
            with patch.dict(sys.modules, {name: module}), \
                    patch.object(cap._stop, 'wait', side_effect=lambda dt: cap._stop.set()), \
                    patch.object(cap._stop, 'is_set', side_effect=[False, True]):
                getattr(cap, '_loop_' + name)()
            cam.grab.assert_not_called()

    def test_per_monitor_v2_and_window_state(self):
        hwnd = 2**40 + 1
        dll = Mock()
        u = dll.user32
        u.GetDpiForWindow.side_effect = [144, 0, OSError()]
        u.IsIconic.return_value = True
        with patch.object(capture.os, 'name', 'nt'), patch('ctypes.windll', dll, create=True), \
                patch.object(capture, '_user32', return_value=u):
            capture.enable_dpi_awareness()
            u.SetProcessDpiAwarenessContext.assert_called_once_with(-4)
            dll.shcore.SetProcessDpiAwareness.assert_not_called()
            self.assertEqual(capture.window_dpi(hwnd), 144)
            u.GetDpiForWindow.assert_called_once_with(hwnd)
            self.assertEqual(capture.window_dpi(hwnd), 96)
            self.assertEqual(capture.window_dpi(hwnd), 96)
            self.assertTrue(capture.window_minimized(hwnd))
            self.assertFalse(capture.window_present(hwnd))
            self.assertFalse(capture.window_active(hwnd))
