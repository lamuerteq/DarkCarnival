"""Захват экрана: лучше через bettercam (Desktop Duplication), иначе mss."""
from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque

import numpy as np


# bettercam (через comtypes) на Python 3.11+/Windows 11 при потере доступа к
# Desktop Duplication (alt-tab, смена режима, оверлеи) печатает
# "Exception ignored in _compointer_base.__del__ ... access violation".
# Это предупреждение сборщика мусора, а не ошибка трекера: глушим только его,
# а сам захват при пропаже кадров переключаем на mss (см. ниже).
_COM_NOISE = 0
_prev_unraisable = sys.unraisablehook


def _unraisable(u):
    global _COM_NOISE
    obj = getattr(u, 'object', None)
    where = f"{getattr(obj, '__qualname__', '')} {obj!r} {getattr(u, 'err_msg', '') or ''}"
    if '_compointer_base.__del__' in where and isinstance(u.exc_value, OSError):
        _COM_NOISE += 1
        return
    _prev_unraisable(u)


sys.unraisablehook = _unraisable


def enable_dpi_awareness():
    """Установить Per Monitor v2 до загрузки захватчиков и создания окон."""
    if os.name != 'nt':
        return
    import ctypes
    try:
        set_context = ctypes.windll.user32.SetProcessDpiAwarenessContext
        set_context.argtypes = [ctypes.c_void_p]
        set_context.restype = ctypes.c_int
        if set_context(-4):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            return
    except (AttributeError, OSError):
        pass
    try:
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


enable_dpi_awareness()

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


PREFERRED = 'auto'        # 'auto' | 'bettercam' | 'mss' (ставит main из config)
NO_FRAME_SWITCH_S = 2.0   # bettercam молчит дольше — переходим на mss


def _use_bettercam():
    return _HAS_BETTERCAM and PREFERRED in ('auto', 'bettercam')


def backend_name():
    if _use_bettercam():
        return 'bettercam' + (' (запасной mss)' if _HAS_MSS else '')
    return 'mss' if _HAS_MSS else 'нет'


def screen_size():
    try:
        import ctypes
        u = ctypes.windll.user32
        return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    except Exception:
        return 1920, 1080


GA_ROOT = 2
_USER32 = None


def _user32():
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
        if hasattr(u, 'GetDpiForWindow'):
            u.GetDpiForWindow.argtypes = [wintypes.HWND]
            u.GetDpiForWindow.restype = wintypes.UINT
        _USER32 = u
    return _USER32


def _as_hwnd(hwnd):
    """Приводит дескриптор к положительному int; None/мусор -> None."""
    try:
        h = int(hwnd)
    except (TypeError, ValueError, OverflowError):
        return None
    return h if h > 0 else None


def window_dpi(hwnd) -> int:
    """DPI окна или 96 на старых системах и для недоступного окна."""
    h = _as_hwnd(hwnd)
    if os.name == 'nt' and h:
        try:
            dpi = int(_user32().GetDpiForWindow(h))
            if dpi > 0:
                return dpi
        except Exception:
            pass
    return 96


def window_minimized(hwnd) -> bool:
    """True, если существующее окно свёрнуто (IsIconic)."""
    h = _as_hwnd(hwnd)
    if os.name != 'nt' or not h:
        return False
    try:
        u = _user32()
        return bool(u.IsWindow(h) and u.IsIconic(h))
    except Exception:
        return False


def _window_state_ok(u, h) -> bool:
    """Окно h существует, видимо и не свёрнуто (без проверки фокуса)."""
    return bool(u.IsWindow(h) and u.IsWindowVisible(h) and not u.IsIconic(h))


def window_present(hwnd) -> bool:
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


def window_active(hwnd) -> bool:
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


def find_game_window(title_part: str = 'Dota 2'):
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

    def cb(hwnd, _):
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

    def cb(hwnd, _):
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
            capture_output=True, text=True, errors='replace', timeout=2,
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

    def __init__(self, region, fps=60):
        self.region = region  # (left, top, width, height)
        self.fps = max(5, min(int(fps), 240))
        self._frame = None
        self._ts = 0.0
        self._seq = 0
        self._lock = threading.Lock()
        self._frames = deque(maxlen=1)
        self._suspended = False
        self._resume_at = 0.0
        self._start_lock = threading.Lock()
        self._stop = threading.Event()
        self._generation = 0
        self._tls = threading.local()   # (generation, stop) текущего потока-захватчика
        self._thread = None
        self.error = None
        self.backend = None

    @property
    def buffer_size(self):
        with self._lock:
            return self._frames.maxlen

    @buffer_size.setter
    def buffer_size(self, size):
        try:
            size = max(1, min(int(size), 16))
        except (TypeError, ValueError, OverflowError):
            size = 1
        with self._lock:
            if size != self._frames.maxlen:
                self._frames = deque(self._frames, maxlen=size)

    @property
    def suspended(self):
        with self._lock:
            return self._suspended

    @suspended.setter
    def suspended(self, value):
        value = bool(value)
        with self._lock:
            if value == self._suspended:
                return
            self._suspended = value
            if value:
                self._frames.clear()
                self._frame = None
                self._ts = 0.0
            else:
                # Отбросить grab, который начался до паузы и ещё не завершился.
                self._resume_at = time.perf_counter()

    def frames_after(self, seq):
        """Снимок доступных (кадр, номер, время) с номером > seq, от старых к новым."""
        with self._lock:
            return [item for item in self._frames if item[1] > seq]

    def _loop_context(self):
        """(generation, stop) для этого потока или текущего поколения."""
        stop = getattr(self._tls, 'stop', None)
        if stop is None:
            return self._generation, self._stop
        return self._tls.generation, stop

    def _active_stop(self):
        """Stop-event этого потока-захватчика (для новых поколений — свой)."""
        return self._loop_context()[1]

    def _is_current(self, generation, stop):
        return generation == self._generation and stop is self._stop

    def _commit_frame(self, generation, stop, img, ts):
        # Даже C-contiguous массив может быть рабочим буфером следующего grab.
        # За один проход отделяем его от захватчика и упаковываем BGR от mss.
        frame = np.array(img, copy=True, order='C')
        with self._lock:
            if not self._is_current(generation, stop):
                return False
            if self._suspended or ts < self._resume_at:
                return True
            self._frame = frame
            self._ts = ts
            self._seq += 1
            self._frames.append((frame, self._seq, ts))
            # Keep rewind under 128 MiB at 2K/4K; live buffers are never unbounded.
            budget = max(1, (128 * 1024**2) // max(1, frame.nbytes))
            while len(self._frames) > budget:
                self._frames.popleft()
            return True

    def _set_error(self, generation, stop, msg):
        with self._lock:
            if self._is_current(generation, stop):
                self.error = msg

    def _set_backend(self, generation, stop, name):
        with self._lock:
            if self._is_current(generation, stop):
                self.backend = name

    # ------------------------------------------------------------------
    def _loop_bettercam(self):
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
                if self.suspended:
                    stop.wait(.05)
                    last_new = time.perf_counter()
                    continue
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
                elif self.suspended or grab_t0 < self._resume_at:
                    last_new = time.perf_counter()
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
    def _drop_cam(cam):
        try:
            cam.release()
        except Exception:
            pass

    def _loop_mss(self):
        import mss
        generation, stop = self._loop_context()
        left, top, w, h = self.region
        self._set_backend(generation, stop, 'mss')
        with mss.mss() as sct:
            mon = {'left': left, 'top': top, 'width': w, 'height': h}
            while not stop.is_set():
                if self.suspended:
                    stop.wait(.05)
                    continue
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
    def _make_runner(owner, generation, stop_event, target):
        def _run():
            owner._tls.generation = generation
            owner._tls.stop = stop_event
            try:
                target()
            finally:
                owner._tls.generation = None
                owner._tls.stop = None
        return _run

    def start(self):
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
                self._frames.clear()
                self._frame = None
                self._seq = 0
                self._ts = 0.0
                self.error = None
                self.backend = None
            runner = self._make_runner(self, generation, stop_event, target)
            new_thread = threading.Thread(target=runner, daemon=True)
            try:
                new_thread.start()
            except RuntimeError:
                stop_event.set()
                raise
            self._thread = new_thread
            return self

    def latest_with_seq(self):
        """(кадр, номер, время начала захвата perf_counter). Кадр не копируем: поток захвата
        каждый раз создаёт новый массив и старый не меняет."""
        with self._lock:
            return (None, -1, 0.0) if self._frame is None else (self._frame, self._seq, self._ts)

    def stop(self):
        with self._start_lock:
            self._stop.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.5)


def grab_once(region):
    """Один кадр (для калибровки)."""
    if _use_bettercam():
        import bettercam
        left, top, w, h = region
        cam = None
        try:
            cam = bettercam.create(output_color='BGR')
            img = None
            for _ in range(20):       # первый grab иногда None
                img = cam.grab(region=(left, top, left + w, top + h))
                if img is not None:
                    return np.array(img, copy=True, order='C')
                time.sleep(0.05)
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
