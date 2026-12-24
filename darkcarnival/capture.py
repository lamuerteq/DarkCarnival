"""Захват экрана: лучше через bettercam (Desktop Duplication), иначе mss."""
from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

from .constants import (
    CAPTURE_FPS_MAX, CAPTURE_FPS_MIN, CAPTURE_JOIN_TIMEOUT_S, GA_ROOT,
    GRAB_ONCE_POLL_S, GRAB_ONCE_RETRIES, NO_FRAME_SWITCH_S, PREFERRED,
    PROCESS_LIST_TIMEOUT_S, SCREEN_FALLBACK_H, SCREEN_FALLBACK_W,
)
from .logging_setup import get_logger

logger = get_logger(__name__)


# bettercam (через comtypes) на Python 3.11+/Windows 11 при потере доступа к
# Desktop Duplication (alt-tab, смена режима, оверлеи) печатает
# "Exception ignored in _compointer_base.__del__ ... access violation".
# Это предупреждение сборщика мусора, а не ошибка трекера: глушим только его,
# а сам захват при пропаже кадров переключаем на mss (см. ниже).
_COM_NOISE = 0
_prev_unraisable = sys.unraisablehook


def _unraisable(u: Any) -> None:
    global _COM_NOISE
    obj = getattr(u, 'object', None)
    where = f"{getattr(obj, '__qualname__', '')} {obj!r} {getattr(u, 'err_msg', '') or ''}"
    if '_compointer_base.__del__' in where and isinstance(u.exc_value, OSError):
        _COM_NOISE += 1
        return
    _prev_unraisable(u)


sys.unraisablehook = _unraisable

try:
    import bettercam  # type: ignore
    _HAS_BETTERCAM = True
except Exception:
    _HAS_BETTERCAM = False

try:
    import mss  # type: ignore
    _HAS_MSS = True
except Exception:
    _HAS_MSS = False


# PREFERRED, NO_FRAME_SWITCH_S, GA_ROOT и таймауты захвата — из constants.py.


def _use_bettercam() -> bool:
    return _HAS_BETTERCAM and PREFERRED in ('auto', 'bettercam')


def backend_name() -> str:
    """Имя активного бэкенда захвата: bettercam (с запасным mss), mss или «нет»."""
    if _use_bettercam():
        return 'bettercam' + (' (запасной mss)' if _HAS_MSS else '')
    return 'mss' if _HAS_MSS else 'нет'


def screen_size() -> tuple[int, int]:
    """Размер экрана в пикселях; при ошибке — запасные 1920x1080."""
    try:
        import ctypes
        u = ctypes.windll.user32
        return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    except Exception:
        return SCREEN_FALLBACK_W, SCREEN_FALLBACK_H


_USER32 = None


def _user32() -> Any:
    """user32 с явными типами (64-бит: HWND — указатель c_void_p, а не int32)."""
    global _USER32
    if _USER32 is None:
        import ctypes
        from ctypes import wintypes
        u = ctypes.WinDLL('user32', use_last_error=True)
        u.GetForegroundWindow.argtypes = []
        u.GetForegroundWindow.restype = wintypes.HWND
        u.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        u.GetAncestor.restype = wintypes.HWND
        u.IsWindow.argtypes = [wintypes.HWND]
        u.IsWindow.restype = wintypes.BOOL
        u.IsWindowVisible.argtypes = [wintypes.HWND]
        u.IsWindowVisible.restype = wintypes.BOOL
        u.IsIconic.argtypes = [wintypes.HWND]
        u.IsIconic.restype = wintypes.BOOL
        _USER32 = u
    return _USER32


def _as_hwnd(hwnd: Any) -> int | None:
    """Приводит дескриптор к положительному int; None/мусор -> None."""
    try:
        h = int(hwnd)
    except (TypeError, ValueError):
        return None
    return h if h > 0 else None


def _window_state_ok(u: Any, h: int) -> bool:
    """Окно h существует, видимо и не свёрнуто (без проверки фокуса)."""
    return bool(u.IsWindow(h) and u.IsWindowVisible(h) and not u.IsIconic(h))


def window_present(hwnd: Any) -> bool:
    """Окно ещё есть, оно видимо и не свёрнуто. Фокус не проверяется.

    None или любая ошибка -> False; вне Windows -> True (кроме None).
    """
    if hwnd is None:
        return False
    if os.name != 'nt':
        return True
    h = _as_hwnd(hwnd)
    if h is None:
        return False
    try:
        return _window_state_ok(_user32(), h)
    except Exception:
        return False


def window_active(hwnd: Any) -> bool:
    """True, только если окно hwnd существует, видимо, не свёрнуто и активно:
    окно переднего плана принадлежит тому же корневому окну (GetAncestor GA_ROOT).

    Подходит для borderless/windowed Dota: EnumWindows и GetForegroundWindow дают
    один и тот же top-level hwnd. Фокус на дочернем окне игры тоже считается
    активностью. None и любые ошибки -> False (исключения не пробрасываются).
    Вне Windows -> True (кроме None).
    """
    if hwnd is None:
        return False
    if os.name != 'nt':
        return True
    h = _as_hwnd(hwnd)
    if h is None:
        return False
    try:
        u = _user32()
        if not _window_state_ok(u, h):
            return False
        fg = u.GetForegroundWindow()
        if not fg:
            return False
        root = u.GetAncestor(h, GA_ROOT) or h
        fg_root = u.GetAncestor(int(fg), GA_ROOT) or int(fg)
        return bool(root) and int(root) == int(fg_root)
    except Exception:
        return False


def find_game_window(title_part: str = 'Dota 2') -> tuple[int, int, int, int, int] | None:
    """Ищет окно игры по точному заголовку (без учёта регистра и крайних пробелов).
    Возвращает (hwnd, left, top, width, height) клиентской области.

    Возвращает top-level hwnd из EnumWindows. Свёрнутые окна пропускаются
    (IsIconic), пустой/None title_part -> None. Подстрочных совпадений нет:
    вкладка браузера «Dota 2 wiki» не считается окном игры. Фокус здесь не
    проверяется: для анализа только активного окна вызывай ещё и window_active.
    """
    if title_part is None:
        return None
    needle = str(title_part).strip().lower()
    if not needle:
        return None
    try:
        import win32gui
    except Exception:
        return None
    found = []

    def cb(hwnd: Any, _: Any) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            if win32gui.IsIconic(hwnd):  # свёрнутое окно отдаёт иконный rect, не захватываем
                return True
            t = win32gui.GetWindowText(hwnd) or ''
            if t.strip().lower() != needle:
                return True
            # Валидируем каждого кандидата по очереди (в z-порядке EnumWindows):
            # битое окно с тем же заголовком не должно скрывать следующее валидное.
            cl, ct, cr, cb_ = win32gui.GetClientRect(hwnd)
            w, h = int(cr - cl), int(cb_ - ct)
            if w <= 0 or h <= 0:        # свёрнутое/скрытое окно — клиентской области нет
                return True
            sx, sy = win32gui.ClientToScreen(hwnd, (0, 0))
            found.append((hwnd, int(sx), int(sy), w, h))
            return False                # первый валидный кандидат найден
        except Exception:
            pass                        # чужое/уже закрытое окно — пропускаем
        return True

    try:
        win32gui.EnumWindows(cb, None)
    except Exception:
        return None
    return found[0] if found else None


def _exact_title_window_exists(needle: str) -> bool:
    """Есть ли top-level окно с точным заголовком needle.

    Не требует видимости/несвёрнутости: скрытое, свёрнутое (iconic) или окно
    с нулевой/отрицательной клиентской областью тоже считается существующим.
    Сравнение заголовка — то же, что в find_game_window (strip + lower, точно).
    Любые ошибки win32gui проглатываются.
    """
    needle = str(needle or '').strip().lower()
    if not needle:
        return False
    try:
        import win32gui
    except Exception:
        return False
    found = []

    def cb(hwnd: Any, _: Any) -> bool:
        try:
            t = win32gui.GetWindowText(hwnd) or ''
            if t.strip().lower() == needle:
                found.append(hwnd)
                return False
        except Exception:
            pass
        return True

    try:
        win32gui.EnumWindows(cb, None)
    except Exception:
        pass
    return bool(found)


def _process_running(exe: str) -> bool:
    """True, если процесс exe (например, 'dota2.exe') запущен.

    Только Windows; без новых зависимостей (tasklist). Любая ошибка/таймаут -> False.
    """
    if os.name != 'nt':
        return False
    name = str(exe or '').strip()
    if not name:
        return False
    try:
        import subprocess
        proc = subprocess.run(
            ['tasklist', '/FI', f'IMAGENAME eq {name}', '/NH'],
            capture_output=True, text=True, errors='replace', timeout=PROCESS_LIST_TIMEOUT_S,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        return name.lower() in (proc.stdout or '').lower()
    except Exception:
        return False


def _dota_process_running() -> bool:
    """True, если запущен процесс dota2.exe."""
    return _process_running('dota2.exe')


def game_presence(title_part: str = 'Dota 2') -> str:
    """'ready' | 'minimized' | 'running' | 'none'

    ready     — есть пригодное для захвата окно (find_game_window вернул info);
    minimized — пригодного окна нет, но окно с точным заголовком существует
                (свёрнуто/скрыто/нулевая или отрицательная клиентская область);
    running   — окна с точным заголовком нет, но запущен процесс dota2.exe
                (только для стандартного заголовка Dota);
    none      — иначе. Никогда не бросает исключений.
    """
    try:
        if title_part is None:
            return 'none'
        needle = str(title_part).strip().lower()
        if not needle:
            return 'none'
        if find_game_window(title_part):
            return 'ready'
        if os.name != 'nt':
            return 'none'
        if _exact_title_window_exists(needle):
            return 'minimized'
        if 'dota' in needle and _dota_process_running():
            return 'running'
        return 'none'
    except Exception:
        return 'none'


class ScreenCapture:
    """Потоковый захват области экрана с доступом к последнему кадру."""

    region: tuple[int, int, int, int]
    fps: int
    error: str | None
    backend: str | None

    def __init__(self, region: tuple[int, int, int, int], fps: int = 60) -> None:
        self.region = region  # (left, top, width, height)
        self.fps = max(CAPTURE_FPS_MIN, min(int(fps), CAPTURE_FPS_MAX))
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._stop = threading.Event()
        self._generation = 0
        self._tls = threading.local()   # (generation, stop) текущего потока-захватчика
        self._thread = None
        self.error = None
        self.backend = None

    def _loop_context(self) -> tuple[int, threading.Event]:
        """(generation, stop) для этого потока или текущего поколения."""
        stop = getattr(self._tls, 'stop', None)
        if stop is None:
            return self._generation, self._stop
        return self._tls.generation, stop

    def _active_stop(self) -> threading.Event:
        """Stop-event этого потока-захватчика (для новых поколений — свой)."""
        return self._loop_context()[1]

    def _is_current(self, generation: int, stop: threading.Event) -> bool:
        return generation == self._generation and stop is self._stop

    def _commit_frame(self, generation: int, stop: threading.Event, img: np.ndarray, ts: float) -> bool:
        with self._lock:
            if not self._is_current(generation, stop):
                return False
            self._frame = np.ascontiguousarray(img)
            self._ts = ts
            self._seq += 1
            return True

    def _set_error(self, generation: int, stop: threading.Event, msg: str) -> None:
        current = False
        with self._lock:
            if self._is_current(generation, stop):
                self.error = msg
                current = True
        if current:
            try:
                logger.debug('capture error: %s', msg)
            except Exception:
                pass

    def _set_backend(self, generation: int, stop: threading.Event, name: str) -> None:
        with self._lock:
            if self._is_current(generation, stop):
                self.backend = name

    # ------------------------------------------------------------------
    def _loop_bettercam(self) -> None:
        import bettercam
        generation, stop = self._loop_context()
        left, top, w, h = self.region
        try:
            cam = bettercam.create(output_color='BGR')
        except Exception as e:
            self._set_error(generation, stop, f'bettercam: {e}')
            if _HAS_MSS:
                return self._loop_mss()
            return
        self._set_backend(generation, stop, 'bettercam')
        last_new = time.perf_counter()
        try:
            while not stop.is_set():
                t0 = time.perf_counter()
                grab_t0 = time.perf_counter()   # время НАЧАЛА захвата (не завершения)
                try:
                    img = cam.grab(region=(left, top, left + w, top + h))
                except Exception as e:
                    self._set_error(generation, stop, f'bettercam: {e}')
                    if _HAS_MSS:            # например, игра на втором мониторе
                        self._drop_cam(cam)
                        cam = None
                        return self._loop_mss()
                    break
                if img is not None:          # None = экран не менялся с прошлого кадра
                    last_new = time.perf_counter()
                    if not self._commit_frame(generation, stop, img, grab_t0):
                        break
                elif _HAS_MSS and time.perf_counter() - last_new > NO_FRAME_SWITCH_S:
                    # Дота всегда анимирована: долгое молчание = Desktop Duplication
                    # потерял доступ (alt-tab и т.п.). mss работает без COM.
                    self._set_error(generation, stop, 'bettercam замолчал, переключился на mss')
                    self._drop_cam(cam)
                    cam = None
                    return self._loop_mss()
                dt = time.perf_counter() - t0
                rest = 1.0 / self.fps - dt
                if rest > 0:
                    stop.wait(rest)
        finally:
            if cam is not None:
                self._drop_cam(cam)

    @staticmethod
    def _drop_cam(cam: Any) -> None:
        try:
            cam.release()
        except Exception:
            pass

    def _loop_mss(self) -> None:
        import mss
        generation, stop = self._loop_context()
        left, top, w, h = self.region
        self._set_backend(generation, stop, 'mss')
        with mss.mss() as sct:
            mon = {'left': left, 'top': top, 'width': w, 'height': h}
            while not stop.is_set():
                t0 = time.perf_counter()
                grab_t0 = time.perf_counter()   # время НАЧАЛА захвата (не завершения)
                try:
                    img = np.asarray(sct.grab(mon))[:, :, :3]
                except Exception as e:
                    self._set_error(generation, stop, f'mss: {e}')
                    break
                if not self._commit_frame(generation, stop, img, grab_t0):
                    break
                dt = time.perf_counter() - t0
                rest = 1.0 / self.fps - dt
                if rest > 0:
                    stop.wait(rest)

    # ------------------------------------------------------------------
    def alive(self) -> bool:
        """True, если поток захвата создан и ещё выполняется."""
        with self._lock:
            t = self._thread
        if t is None:
            return False
        try:
            return bool(t.is_alive())
        except Exception:
            return False

    @staticmethod
    def _make_runner(owner: ScreenCapture, generation: int, stop_event: threading.Event, target: Callable[[], None]) -> Callable[[], None]:
        def _run() -> None:
            owner._tls.generation = generation
            owner._tls.stop = stop_event
            try:
                try:
                    target()
                except BaseException:
                    try:
                        logger.exception('capture thread failed')
                    except Exception:
                        pass
                    raise
            finally:
                owner._tls.generation = None
                owner._tls.stop = None
        return _run

    def start(self) -> ScreenCapture:
        """Запустить поток захвата (идемпотентно); вернуть self."""
        with self._start_lock:
            thread = self._thread
            if thread is not None and not self._stop.is_set():
                try:
                    if thread.is_alive():
                        return self            # уже запущен — второй поток не нужен
                except Exception:
                    pass
            if _use_bettercam():
                target = self._loop_bettercam
            elif _HAS_MSS:
                target = self._loop_mss
            else:
                raise RuntimeError('Нет ни bettercam, ни mss. Установи: pip install bettercam mss')
            try:
                _l, _t, w, h = self.region
                valid = w > 0 and h > 0
            except Exception:
                valid = False
            if not valid:
                self.error = f'некорректная область захвата: {self.region!r}'
                return self
            stop_event = threading.Event()
            with self._lock:
                # Старое поколение (если ещё доживает) получает свой set-event;
                # новое поколение стартует с чистым состоянием и собственным event.
                self._stop.set()
                self._generation += 1
                generation = self._generation
                self._stop = stop_event
                self._frame = None
                self._seq = 0
                self._ts = 0.0
                self.error = None
                self.backend = None
            runner = self._make_runner(self, generation, stop_event, target)
            new_thread = threading.Thread(target=runner, daemon=True)
            self._thread = new_thread
            new_thread.start()
            return self

    def latest_with_seq(self) -> tuple[np.ndarray | None, int, float]:
        """(кадр, номер, время начала захвата perf_counter). Кадр не копируем: поток захвата
        каждый раз создаёт новый массив и старый не меняет."""
        with self._lock:
            return (None, -1, 0.0) if self._frame is None else (self._frame, self._seq, self._ts)

    def stop(self) -> None:
        """Остановить поток захвата и дождаться его завершения."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=CAPTURE_JOIN_TIMEOUT_S)


def grab_once(region: tuple[int, int, int, int]) -> np.ndarray:
    """Один кадр (для калибровки)."""
    if _use_bettercam():
        import bettercam
        left, top, w, h = region
        cam = None
        try:
            cam = bettercam.create(output_color='BGR')
            img = None
            for _ in range(GRAB_ONCE_RETRIES):       # первый grab иногда None
                img = cam.grab(region=(left, top, left + w, top + h))
                if img is not None:
                    return np.ascontiguousarray(img)
                time.sleep(GRAB_ONCE_POLL_S)
        except Exception:
            pass
        finally:
            if cam is not None:
                ScreenCapture._drop_cam(cam)
    if _HAS_MSS:
        import mss
        left, top, w, h = region
        with mss.mss() as sct:
            img = np.asarray(sct.grab({'left': left, 'top': top, 'width': w, 'height': h}))[:, :, :3]
            return np.ascontiguousarray(img)
    raise RuntimeError('Нет доступного бэкенда захвата экрана')
