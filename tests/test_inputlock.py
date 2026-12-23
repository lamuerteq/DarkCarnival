"""Dependency-free: python -m unittest discover -s dev -p test_inputlock.py -v.

Works both in the delivery folder and after inputlock.py is copied into
darkcarnaval/. No native DLL or actual input suppression is used on Linux.
"""
# Worker test threads must report every exception back to unittest.
# ruff: noqa: BLE001
import importlib.util
import pathlib
import threading
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "inputlock.py"
if not SOURCE.exists():
    SOURCE = ROOT / "darkcarnaval" / "inputlock.py"
spec = importlib.util.spec_from_file_location("inputlock_under_test", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
MouseLock = module.MouseLock


class Clock:
    def __init__(self):
        self.now = 100.

    def __call__(self):
        return self.now


class Backend:
    def __init__(self):
        self.active = False
        self.f8 = False
        self.acquires = self.releases = self.stops = 0
        self.fail_acquire = self.fail_start = self.fail_release = False

    def start(self, tick, ended):
        self.tick, self.ended = tick, ended
        if self.fail_start:
            raise RuntimeError("start failed")

    def call(self, fn):
        return fn()

    def acquire(self):
        self.acquires += 1
        self.active = True
        if self.fail_acquire:
            raise RuntimeError("acquire failed")

    def release(self):
        self.releases += 1
        self.active = False
        if self.fail_release:
            raise RuntimeError("release failed")

    def f8_down(self):
        return self.f8

    def stop(self):
        self.stops += 1
        self.release()
        self.ended()


class LockTests(unittest.TestCase):
    def setUp(self):
        self.b, self.clock = Backend(), Clock()
        self.logs = []
        self.lock = MouseLock(backend=self.b, clock=self.clock,
                              logger=self.logs.append)
        self.addCleanup(self.lock.close)

    def test_lock_unlock_and_reason(self):
        self.assertFalse(self.lock.locked)
        self.assertTrue(self.lock.lock())
        self.assertTrue(self.b.active)
        self.lock.unlock("burst7")
        self.assertFalse(self.lock.locked)
        self.assertFalse(self.b.active)
        self.assertEqual(self.lock.last_reason, "burst7")
        self.assertIn("F8", self.logs[0])

    def test_repeated_lock_does_not_extend_max(self):
        self.lock.lock()
        for _ in range(24):
            self.clock.now += 1
            self.lock.heartbeat()
            self.assertTrue(self.lock.lock())
        self.assertEqual(self.b.acquires, 1)
        self.clock.now += 1
        self.b.tick()  # independent backend timer; no main-loop call
        self.assertFalse(self.lock.locked)
        self.assertEqual(self.lock.last_reason, "max_lock")

    def test_watchdog_without_heartbeat(self):
        self.lock.lock()
        self.clock.now += 2
        self.b.tick()
        self.assertFalse(self.b.active)
        self.assertEqual(self.lock.last_reason, "watchdog")

    def test_heartbeat_refreshes_only_watchdog(self):
        self.lock.lock()
        self.clock.now += 1.9
        self.lock.heartbeat()
        self.clock.now += 1.9
        self.b.tick()
        self.assertTrue(self.lock.locked)
        self.clock.now += .11
        self.b.tick()
        self.assertEqual(self.lock.last_reason, "watchdog")

    def test_timer_unlock_notice_is_logged_on_next_main_call(self):
        self.lock.lock()
        self.clock.now += 3
        self.b.tick()
        self.assertEqual(len(self.logs), 1)  # timer does not call user logging
        self.lock.heartbeat()
        self.assertIn("РАЗБЛОКИРОВАНА: нет сигнала", self.logs[-1])

    def test_late_heartbeat_cannot_revive_lock(self):
        self.lock.lock()
        self.clock.now += 3
        self.lock.heartbeat()
        self.assertFalse(self.lock.locked)
        self.assertEqual(self.lock.last_reason, "watchdog")

    def test_f8_on_timer_and_while_acquiring(self):
        self.lock.lock()
        self.b.f8 = True
        self.b.tick()
        self.assertFalse(self.lock.locked)
        self.assertEqual(self.lock.last_reason, "f8")
        self.assertFalse(self.lock.lock())
        self.b.f8 = False
        self.assertTrue(self.lock.lock())

    def test_backend_failure_rolls_back_partial_acquire(self):
        self.b.fail_acquire = True
        self.assertFalse(self.lock.lock())
        self.assertFalse(self.b.active)
        self.assertFalse(self.lock.locked)
        self.assertIn("acquire failed", self.lock.last_reason)

    def test_release_failure_does_not_leave_logical_gate_closed(self):
        self.lock.lock()
        self.b.fail_release = True
        self.lock.unlock("test")
        self.assertFalse(self.lock.locked)
        self.assertTrue(self.lock.last_reason.startswith("error:"))
        self.b.fail_release = False
        self.lock.unlock()

    def test_close_is_idempotent_and_prevents_relock(self):
        self.lock.lock()
        self.lock.close()
        self.lock.close()
        self.assertEqual(self.b.stops, 1)
        self.assertFalse(self.b.active)
        self.assertFalse(self.lock.lock())
        self.lock.heartbeat()
        self.assertEqual(self.lock.last_reason, "closed")

    def test_pump_exit_is_reflected(self):
        self.lock.lock()
        self.b.release()
        self.b.ended()
        self.assertFalse(self.lock.locked)
        self.assertEqual(self.lock.last_reason, "backend_exit")

    def test_disabled_never_starts_backend(self):
        b = Backend()
        with mock.patch.object(b, "start") as start:
            lock = MouseLock(enabled=False, backend=b)
            self.assertFalse(lock.lock())
            lock.heartbeat()
            lock.close()
            start.assert_not_called()

    def test_start_failure_is_inert(self):
        b = Backend()
        b.fail_start = True
        lock = MouseLock(backend=b, logger=None)
        self.assertFalse(lock.lock())
        self.assertIn("start failed", lock.last_reason)
        self.assertEqual(b.stops, 1)
        lock.close()

    def test_non_windows_never_constructs_native_backend(self):
        with mock.patch.object(module.os, "name", "posix"), \
                mock.patch.object(module, "_WindowsBackend") as native:
            lock = MouseLock(logger=None)
            self.assertFalse(lock.lock())
            self.assertEqual(lock.last_reason, "unsupported")
            lock.close()
            native.assert_not_called()

    def test_invalid_deadlines(self):
        for key in ("max_lock_s", "watchdog_s"):
            for value in (0, -1, float("inf"), float("nan")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    MouseLock(**{key: value})

    def test_logger_failure_cannot_break_unlock(self):
        self.lock._logger = mock.Mock(side_effect=RuntimeError("logger"))
        self.assertTrue(self.lock.lock())
        self.lock.unlock()
        self.assertFalse(self.lock.locked)

    def test_exit_registration(self):
        b = Backend()
        with mock.patch.object(module.atexit, "register") as register, \
                mock.patch.object(module.atexit, "unregister") as unregister:
            lock = MouseLock(backend=b, logger=None)
            register.assert_called_once_with(lock.close)
            lock.close()
            unregister.assert_called_once_with(lock.close)


class PumpTests(unittest.TestCase):
    def test_simulation_watchdog_runs_without_main_calls(self):
        with mock.patch.object(module, "_WindowsBackend") as native:
            lock = MouseLock(simulate=True, watchdog_s=.05, logger=None)
            self.addCleanup(lock.close)
            self.assertTrue(lock.lock())
            limit = time.monotonic() + 2
            while lock.locked and time.monotonic() < limit:
                threading.Event().wait(.01)
            self.assertFalse(lock.locked)
            self.assertEqual(lock.last_reason, "watchdog")
            native.assert_not_called()

    def test_simulation_hard_max_runs_without_heartbeat(self):
        lock = MouseLock(simulate=True, max_lock_s=.05, watchdog_s=1, logger=None)
        self.addCleanup(lock.close)
        self.assertTrue(lock.lock())
        limit = time.monotonic() + 2
        while lock.locked and time.monotonic() < limit:
            threading.Event().wait(.01)
        self.assertFalse(lock.locked)
        self.assertEqual(lock.last_reason, "max_lock")

    def test_simulation_commands_serialize_across_threads(self):
        lock = MouseLock(simulate=True, logger=None)
        self.addCleanup(lock.close)
        errors = []

        def run():
            try:
                for _ in range(10):
                    lock.lock()
                    lock.heartbeat()
                    lock.unlock("thread")
            except BaseException as exc:
                errors.append(exc)
        workers = [threading.Thread(target=run) for _ in range(4)]
        for thread in workers:
            thread.start()
        for thread in workers:
            thread.join(3)
            self.assertFalse(thread.is_alive())
        lock.close()
        self.assertEqual(errors, [])
        self.assertFalse(lock.locked)


class NativeContractTests(unittest.TestCase):
    """Mock DLLs check declarations/callback/lifecycle, not Windows behavior."""
    def setUp(self):
        import ctypes
        self.c = ctypes
        self.u, self.k = mock.MagicMock(), mock.MagicMock()
        self.u.ClipCursor.return_value = 1
        self.u.GetCursorPos.return_value = 1
        self.u.GetAsyncKeyState.return_value = 0
        self.u.CallNextHookEx.return_value = 123
        self.k.GetCurrentThreadId.return_value = 1234
        self.k.GetModuleHandleW.return_value = 0x123456789
        self.u.SetWindowsHookExW.return_value = 0x234567890
        self.u.SetTimer.return_value = 0x345678901
        dll = lambda name, **kwargs: self.u if name == "user32" else self.k
        self.patches = [
            mock.patch.object(ctypes, "WinDLL", side_effect=dll, create=True),
            mock.patch.object(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, create=True),
            mock.patch.object(ctypes, "WinError",
                              side_effect=lambda n: OSError("winerror"), create=True),
            mock.patch.object(ctypes, "get_last_error", return_value=5, create=True)]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.b = module._WindowsBackend()
        self.b._tick = mock.Mock()
        self.addCleanup(self.b._cleanup)

    def test_pointer_sized_declarations(self):
        c = self.c
        self.assertEqual(c.sizeof(self.u.CallNextHookEx.restype), c.sizeof(c.c_void_p))
        self.assertEqual(c.sizeof(self.u.SetWindowsHookExW.restype), c.sizeof(c.c_void_p))
        for t in self.u.CallNextHookEx.argtypes[2:]:
            self.assertEqual(c.sizeof(t), c.sizeof(c.c_void_p))
        self.assertEqual(c.sizeof(self.u.SetTimer.restype), c.sizeof(c.c_void_p))
        self.assertIs(self.u.GetAsyncKeyState.restype, c.c_short)
        self.assertIs(self.u.DispatchMessageW.restype, c.c_ssize_t)

    def test_hook_forwards_negative_and_unlocked_messages(self):
        self.assertEqual(self.b._mouse(0, 0x200, 0), 123)
        self.b._active = True
        self.assertEqual(self.b._mouse(-1, 0x200, 0), 123)
        for message in (0x200, 0x201, 0x202, 0x204, 0x205, 0x207, 0x208,
                        0x20A, 0x20B, 0x20C, 0x20E):
            self.assertEqual(self.b._mouse(0, message, 0), 1)
        self.assertEqual(self.u.CallNextHookEx.call_count, 2)

    def test_setup_and_cleanup_keep_high_handles(self):
        self.b._setup()
        self.u.SetWindowsHookExW.assert_called_once_with(
            14, self.b._callback, 0x123456789, 0)
        self.assertEqual(self.b._hook, 0x234567890)
        self.b._cleanup()
        self.u.UnhookWindowsHookEx.assert_called_once_with(0x234567890)
        self.u.KillTimer.assert_called_once_with(None, 0x345678901)
        self.assertEqual(self.k.SetConsoleCtrlHandler.call_count, 2)

    def test_point_clip_and_idempotent_release(self):
        def point(ptr):
            p = self.c.cast(ptr, self.c.POINTER(self.b._w.POINT)).contents
            p.x, p.y = -20, 101
            return 1
        rectangles = []
        def clip(ptr):
            if ptr is not None:
                r = self.c.cast(ptr, self.c.POINTER(self.b._w.RECT)).contents
                rectangles.append((r.left, r.top, r.right, r.bottom))
            return 1
        self.u.GetCursorPos.side_effect = point
        self.u.ClipCursor.side_effect = clip
        self.b.acquire()
        self.assertTrue(self.b._active)
        self.assertEqual(rectangles, [(-20, 101, -19, 102)])
        self.b.release()
        self.b.release()
        self.assertFalse(self.b._active)
        self.assertEqual(self.u.ClipCursor.call_count, 2)
        self.u.ClipCursor.assert_called_with(None)

    def test_failed_clip_releases_partial_state(self):
        self.u.ClipCursor.side_effect = [0, 1]
        with self.assertRaises(OSError):
            self.b.acquire()
        self.b.release()
        self.assertFalse(self.b._active)
        self.u.ClipCursor.assert_called_with(None)

    def test_console_events_release_and_request_quit(self):
        self.b._tid = 1234
        for event in (0, 1, 2, 5, 6):
            self.b._stopping.clear()
            self.b.acquire()
            self.assertFalse(self.b._console(event))
            self.assertFalse(self.b._active)
            self.assertTrue(self.b._stopping.is_set())
            self.u.PostThreadMessageW.assert_called_with(1234, 0x12, 0, 0)

    def test_timer_enforces_tick_inside_getmessage_loop(self):
        self.b._timer = 0x345678901
        count = [0]
        def get_message(ptr, *args):
            msg = self.c.cast(ptr, self.c.POINTER(self.b._w.MSG)).contents
            count[0] += 1
            if count[0] == 1:
                msg.message = 0x113
                msg.wParam = self.b._timer
                return 1
            return 0
        self.u.GetMessageW.side_effect = get_message
        self.b._loop()
        self.assertGreaterEqual(self.b._tick.call_count, 1)

    def test_getmessage_error_is_not_treated_as_message(self):
        self.u.GetMessageW.return_value = -1
        with self.assertRaises(OSError):
            self.b._loop()

    def test_f8_uses_down_bit_not_unreliable_low_bit(self):
        self.u.GetAsyncKeyState.return_value = 1
        self.assertFalse(self.b.f8_down())
        self.u.GetAsyncKeyState.return_value = -32768
        self.assertTrue(self.b.f8_down())
        self.u.GetAsyncKeyState.assert_called_with(0x77)

    def test_cleanup_unhooks_even_if_unclip_fails(self):
        self.b._setup()
        self.b.acquire()
        self.u.ClipCursor.return_value = 0
        with self.assertRaises(OSError):
            self.b._cleanup()
        self.u.UnhookWindowsHookEx.assert_called_once()
        self.u.ClipCursor.return_value = 1


if __name__ == "__main__":
    unittest.main()
