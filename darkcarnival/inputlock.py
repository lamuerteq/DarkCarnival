"""Best-effort Windows mouse suppression; NOT a raw-input/anti-cheat bypass.

Integration: call heartbeat() once per live-loop iteration; always close() in
finally. A false `locked` with last_reason == "f8" should also pause the session.
Repeated lock() does not extend either deadline. After a safety unlock, the
caller must explicitly decide when a NEW reveal permits another lock().

simulate=True exercises state/deadlines without loading any Windows DLL.
Other non-Windows instances are inert. No keyboard hook or BlockInput is used.
The hook-thread WM_TIMER, not heartbeat(), enforces deadlines and polls F8.
Timers are best effort: Python GIL starvation, suspended/hung processes, secure
desktop switches and forced termination cannot be made safe by Python cleanup.

Private backend seam (for tests): start(tick, ended), call(fn), acquire(),
release(), f8_down(), stop(). call serializes state changes on its pump thread.
release must be idempotent and safe on the console-handler thread too.
"""
# Fail-open cleanup intentionally catches arbitrary backend/logger exceptions.
# ruff: noqa: BLE001, S110
import atexit
import ctypes
import math
import os
import queue
import threading
import time


def _deadline(name, value, limit):
    # Validate before starting the hook. Even an oversized JSON integer must
    # not overflow float conversion or raise the hard limit.
    try:
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, int):
            value = min(value, limit)
        seconds = float(value)
        if math.isfinite(seconds) and seconds > 0:
            return min(seconds, limit)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(name + " must be finite and positive")


class MouseLock:
    """Fail-open lock. lock() returns success; no-op/error returns False.

    Reasons: disabled, unsupported, simulated, locked, f8, max_lock, watchdog,
    closed, backend_exit, error:<detail>, or caller-provided unlock reason.
    A safety unlock does NOT pause the tracker: the caller owns that decision.
    """

    def __init__(self, enabled=True, simulate=False, max_lock_s=25.0,
                 watchdog_s=2.0, logger=print, backend=None,
                 clock=time.monotonic, pause_vk=0x77):
        self._clock = clock
        self._max = _deadline("max_lock_s", max_lock_s, 30.0)
        self._watchdog = _deadline("watchdog_s", watchdog_s, 2.0)
        self._logger = logger
        self._locked = False
        self._closed = False
        self._started_at = self._beat_at = 0.0
        self._backend = None
        self._reason = "disabled"
        self._pending_notice = ""
        self._pause_name = f'F{pause_vk - 0x70 + 1}'
        if not enabled:
            return
        if backend is None and not simulate and os.name != "nt":
            self._reason = "unsupported"
            self._log("Блокировка мыши недоступна на этой системе (ввод не изменяется).")
            return
        self._simulate = bool(simulate)
        try:
            self._backend = backend if backend is not None else (
                _SimulationBackend() if simulate else _WindowsBackend(pause_vk))
            self._backend.start(self._tick, self._ended)
        except Exception as exc:
            self._fail(exc)
            if self._backend is not None:
                try:
                    self._backend.stop()
                except Exception:
                    pass
            self._backend = None
            return
        self._reason = "simulated" if simulate else "ready"
        atexit.register(self.close)

    @property
    def locked(self):
        return self._locked

    @property
    def last_reason(self):
        return self._reason

    def _log(self, text):
        # Never invoke user logging from the low-level hook or its timer.
        try:
            if self._logger is not None:
                self._logger(text)
        except Exception:
            pass

    def _flush_notice(self):
        notice, self._pending_notice = self._pending_notice, ""
        if notice:
            names = {"f8": "F8", "watchdog": f"нет сигнала от трекера ≥ {self._watchdog:g} с",
                     "max_lock": "предельное время блокировки", "closed": "завершение"}
            self._log("Мышь РАЗБЛОКИРОВАНА: " + names.get(notice, notice))

    def _ended(self):
        was_locked = self._locked
        self._locked = False
        if self._reason in ("locked", "simulated", "ready"):
            self._reason = "backend_exit"
        if was_locked:
            self._pending_notice = self._reason

    def _release(self, reason):
        # Open the hook gate before any OS call; still retry ClipCursor(NULL)
        # even if already unlocked (e.g. a previous release failed).
        was_locked = self._locked
        self._locked = False
        self._reason = reason
        self._backend.release()
        if was_locked:
            # Report on the next public call, never block the native pump on I/O.
            self._pending_notice = reason

    def _fail(self, exc):
        self._locked = False
        self._reason = "error:" + str(exc)
        if self._backend is not None:
            try:
                self._backend.release()
            except Exception:
                pass

    def _invoke(self, fn):
        if self._backend is None or self._closed:
            return False
        try:
            return self._backend.call(fn)
        except Exception as exc:
            self._fail(exc)
            self._log("Ошибка блокировки; мышь освобождена: " + str(exc))
            return False
        except BaseException:
            # Includes Ctrl+C during a synchronous command.
            self._fail(RuntimeError("interrupted"))
            self._backend.stop()
            raise

    def lock(self):
        self._flush_notice()

        def apply():
            if self._locked:
                self._tick()
                return self._locked
            if self._backend.f8_down():
                self._release("f8")
                return False
            now = self._clock()
            self._backend.acquire()
            self._started_at = self._beat_at = now
            self._reason = "simulated" if self._simulate else "locked"
            self._locked = True
            self._tick()  # F8 or a deadline may have fired during acquire().
            return self._locked
        was_locked = self._locked
        result = bool(self._invoke(apply))
        if result and not was_locked:
            mode = " (симуляция)" if self._simulate else ""
            keys = 'F8' if self._pause_name == 'F8' else f'{self._pause_name} / F8'
            self._log(f"Мышь ЗАБЛОКИРОВАНА{mode}. {keys} — освободить; максимум {self._max:.1f} с; "
                      f"защита при зависании {self._watchdog:.1f} с.")
        return result

    def unlock(self, reason=""):
        result = self._invoke(lambda: self._release(reason or "unlock"))
        self._flush_notice()
        return result

    def heartbeat(self):
        def apply():
            # Check BEFORE refreshing: a late heartbeat cannot revive a lock.
            self._tick()
            if self._locked:
                self._beat_at = self._clock()
        self._invoke(apply)
        self._flush_notice()

    def _tick(self):
        if not self._locked:
            return
        try:
            now = self._clock()
            if self._backend.f8_down():
                self._release("f8")
            elif now - self._started_at >= self._max:
                self._release("max_lock")
            elif now - self._beat_at >= self._watchdog:
                self._release("watchdog")
        except Exception as exc:
            self._fail(exc)

    def close(self):
        if self._closed:
            return
        try:
            if self._backend is not None:
                self.unlock("closed")
        finally:
            self._closed = True
            self._locked = False
            if self._backend is not None:
                try:
                    self._backend.stop()
                except Exception as exc:
                    self._fail(exc)
            atexit.unregister(self.close)


class _Pump:
    """Serialize commands; each real pump supplies its own independent timer."""
    def __init__(self):
        self._commands = queue.Queue()
        self._ready = threading.Event()
        self._stopping = threading.Event()
        self._thread = None
        self._error = None

    def start(self, tick, ended):
        self._tick = tick
        self._ended = ended
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="MouseLock")
        self._thread.start()
        if not self._ready.wait(3):
            self.stop()
            raise RuntimeError("mouse pump startup timed out")
        if self._error:
            raise self._error

    def _run(self):
        try:
            self._setup()
            self._ready.set()
            self._loop()
        except BaseException as exc:
            self._error = exc
        finally:
            self._stopping.set()
            try:
                self._cleanup()
            finally:
                self._ended()
                self._ready.set()
                self._drain()

    def _drain(self):
        # Bound each batch, so a flood of commands cannot starve WM_TIMER.
        for _ in range(64):
            try:
                fn, done, result, cancelled = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                if not cancelled.is_set():
                    if self._stopping.is_set():
                        raise RuntimeError("mouse pump stopped")
                    result.append((True, fn()))
            except BaseException as exc:
                result.append((False, exc))
            finally:
                done.set()

    def call(self, fn):
        if self._stopping.is_set():
            raise RuntimeError("mouse pump stopped")
        if threading.current_thread() is self._thread:
            return fn()
        done, cancelled, result = threading.Event(), threading.Event(), []
        self._commands.put((fn, done, result, cancelled))
        try:
            self._wake()
        except BaseException:
            cancelled.set()
            self.stop()
            raise
        if not done.wait(3):
            cancelled.set()
            self.stop()
            raise RuntimeError("mouse pump command timed out")
        if not result:
            raise RuntimeError("mouse pump command cancelled")
        ok, value = result[0]
        if not ok:
            raise value
        return value

    def stop(self):
        self._stopping.set()
        # Fail open without waiting for a stuck message loop.
        try:
            self.release()
        finally:
            self._wake_stop()
            if self._thread and threading.current_thread() is not self._thread:
                self._thread.join(1)


class _SimulationBackend(_Pump):
    def __init__(self):
        super().__init__()
        self._event = threading.Event()

    def _setup(self):
        pass

    def _loop(self):
        while not self._stopping.is_set():
            self._event.wait(.025)
            self._event.clear()
            self._drain()
            self._tick()

    def _wake(self):
        self._event.set()

    _wake_stop = _wake

    def acquire(self):
        pass

    def release(self):
        pass

    _cleanup = release

    def f8_down(self):
        return False


class _WindowsBackend(_Pump):
    WH_MOUSE_LL = 14
    WM_QUIT = 0x0012
    WM_TIMER = 0x0113
    WM_COMMAND = 0x8001  # WM_APP + 1: thread message, no HWND

    def __init__(self, pause_vk=0x77):
        super().__init__()
        self._pause_vk = pause_vk
        from ctypes import wintypes as w
        self._w = w
        self._u = ctypes.WinDLL("user32", use_last_error=True)
        self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        # LONG remains 32-bit on Win64; all handles and *PARAM are pointer-size.
        self._LRESULT = ctypes.c_ssize_t
        self._UINT_PTR = ctypes.c_size_t
        self._HOOKPROC = ctypes.WINFUNCTYPE(
            self._LRESULT, ctypes.c_int, ctypes.c_size_t, ctypes.c_ssize_t)
        self._CTRLPROC = ctypes.WINFUNCTYPE(w.BOOL, w.DWORD)
        self._hook = self._timer = self._tid = None
        self._active = False
        self._owns_clip = False
        self._clip_guard = threading.RLock()
        self._console_registered = False
        self._callback = self._HOOKPROC(self._mouse)
        self._console_callback = self._CTRLPROC(self._console)

        def bind(dll, name, args, result):
            f = getattr(dll, name)
            f.argtypes, f.restype = args, result
        bind(self._u, "SetWindowsHookExW",
             [ctypes.c_int, self._HOOKPROC, w.HINSTANCE, w.DWORD], w.HHOOK)
        bind(self._u, "CallNextHookEx",
             [w.HHOOK, ctypes.c_int, ctypes.c_size_t, ctypes.c_ssize_t],
             self._LRESULT)
        bind(self._u, "UnhookWindowsHookEx", [w.HHOOK], w.BOOL)
        bind(self._u, "GetMessageW",
             [ctypes.POINTER(w.MSG), w.HWND, w.UINT, w.UINT], w.BOOL)
        bind(self._u, "PeekMessageW",
             [ctypes.POINTER(w.MSG), w.HWND, w.UINT, w.UINT, w.UINT], w.BOOL)
        bind(self._u, "TranslateMessage", [ctypes.POINTER(w.MSG)], w.BOOL)
        bind(self._u, "DispatchMessageW", [ctypes.POINTER(w.MSG)], self._LRESULT)
        bind(self._u, "PostThreadMessageW",
             [w.DWORD, w.UINT, ctypes.c_size_t, ctypes.c_ssize_t], w.BOOL)
        bind(self._u, "SetTimer",
             [w.HWND, self._UINT_PTR, w.UINT, ctypes.c_void_p], self._UINT_PTR)
        bind(self._u, "KillTimer", [w.HWND, self._UINT_PTR], w.BOOL)
        bind(self._u, "ClipCursor", [ctypes.POINTER(w.RECT)], w.BOOL)
        bind(self._u, "GetCursorPos", [ctypes.POINTER(w.POINT)], w.BOOL)
        bind(self._u, "GetAsyncKeyState", [ctypes.c_int], ctypes.c_short)
        bind(self._k, "GetModuleHandleW", [w.LPCWSTR], w.HMODULE)
        bind(self._k, "GetCurrentThreadId", [], w.DWORD)
        bind(self._k, "SetConsoleCtrlHandler", [self._CTRLPROC, w.BOOL], w.BOOL)

    def _check(self, result):
        if not result:
            raise ctypes.WinError(ctypes.get_last_error())
        return result

    def _mouse(self, code, wparam, lparam):
        # No logging, clocks, locks, allocation of event structures or I/O.
        if code >= 0 and self._active:
            return 1
        return self._u.CallNextHookEx(self._hook, code, wparam, lparam)

    def _setup(self):
        self._tid = self._k.GetCurrentThreadId()
        msg = self._w.MSG()
        self._u.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # create queue
        if self._stopping.is_set():
            return
        module = self._check(self._k.GetModuleHandleW(None))
        self._hook = self._check(self._u.SetWindowsHookExW(
            self.WH_MOUSE_LL, self._callback, module, 0))
        self._timer = self._check(self._u.SetTimer(None, 0, 25, None))
        # No console is possible (pythonw); atexit/finally still apply.
        self._console_registered = bool(
            self._k.SetConsoleCtrlHandler(self._console_callback, True))

    def _loop(self):
        msg = self._w.MSG()
        while not self._stopping.is_set():
            status = self._u.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if status == -1:
                raise ctypes.WinError(ctypes.get_last_error())
            if status == 0:
                break
            if msg.message == self.WM_COMMAND:
                self._drain()
            elif msg.message == self.WM_TIMER and msg.wParam == self._timer:
                # ClipCursor(NULL) may have failed during a desktop switch.
                if self._owns_clip and not self._active:
                    try:
                        self.release()
                    except OSError:
                        pass  # keep retrying until the desktop is available
            else:
                self._u.TranslateMessage(ctypes.byref(msg))
                self._u.DispatchMessageW(ctypes.byref(msg))
            # WM_TIMER is low priority: also check after EVERY message.
            self._tick()
            if not self._commands.empty():
                self._wake()

    def _wake(self):
        if self._tid:
            self._check(self._u.PostThreadMessageW(
                self._tid, self.WM_COMMAND, 0, 0))

    def _wake_stop(self):
        if self._tid:
            self._u.PostThreadMessageW(self._tid, self.WM_QUIT, 0, 0)

    def acquire(self):
        # The console handler may race with acquisition. Serialize ClipCursor
        # ownership, but NEVER take this lock in the low-level mouse callback.
        with self._clip_guard:
            if self._stopping.is_set():
                raise RuntimeError("mouse pump stopped")
            point = self._w.POINT()
            self._check(self._u.GetCursorPos(ctypes.byref(point)))
            # A 1x1 RECT is a single pixel (right/bottom exclusive).
            rect = self._w.RECT(point.x, point.y, point.x + 1, point.y + 1)
            self._owns_clip = True  # release even if clipping partially fails
            self._check(self._u.ClipCursor(ctypes.byref(rect)))
            self._active = not self._stopping.is_set()
            if not self._active:
                self.release()
                raise RuntimeError("mouse pump stopped")

    def release(self):
        self._active = False
        with self._clip_guard:
            if self._owns_clip:
                self._check(self._u.ClipCursor(None))
                self._owns_clip = False

    def f8_down(self):
        vk = getattr(self, '_pause_vk', 0x77)
        return bool(self._u.GetAsyncKeyState(0x77) & 0x8000
                    or (vk != 0x77 and self._u.GetAsyncKeyState(vk) & 0x8000))

    def _console(self, event):
        if event in (0, 1, 2, 5, 6):  # Ctrl+C, break, close, logoff, shutdown
            self._stopping.set()
            try:
                self.release()
            finally:
                self._wake_stop()
        # Do not swallow Ctrl+C or replace the process's normal exit behavior.
        return False

    def _cleanup(self):
        try:
            self.release()
        finally:
            try:
                if self._timer:
                    self._u.KillTimer(None, self._timer)
                    self._timer = None
            finally:
                try:
                    if self._hook:
                        self._u.UnhookWindowsHookEx(self._hook)
                        self._hook = None
                finally:
                    if self._console_registered:
                        self._k.SetConsoleCtrlHandler(self._console_callback, False)
                        self._console_registered = False
