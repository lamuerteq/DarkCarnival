"""Dark Carnival Tracker — меню в консоли и живой режим.

Запуск:  DarkCarnival.bat            (меню)
         DarkCarnival_fon.bat        (сразу фоновый режим, окно консоли свёрнуто)
         python -m darkcarnival.main live [--background]

Только пиксели экрана: ничего не читаем из памяти игры, ничего не нажимаем.
"""
from __future__ import annotations

import os
import sys
import threading
import time

from . import __version__
from . import capture
from . import config as cfgmod
from . import console
from . import updater
from . import hotkeys, telemetry
from .config import (_after_game_mode, _cycle_display_mode, _display_mode,
                     _display_mode_label)
from .crate_tracker import CrateTracker, TrackerState
from .logging_utils import get_logger
try:
    from .overlay import OverlayWindow
except Exception:                  # нет tkinter — оверлей недоступен, трекер работает
    OverlayWindow = None
from .session import (
    DROP as PH_DROP, SHUFFLE as PH_SHUFFLE, SETTLED as PH_SETTLED,
    OPENING as PH_OPENING,
)
from .trigger import IDLE as ST_IDLE, GAME as ST_GAME
from .vision import BIG, HEART, Grid
from .watcher import Watcher

# ESP-трекер ящиков нужен только в фазах, где ящики реально есть на экране
# (в idle/armed/reveal их нет — не тратим ~13 мс на кадр вхолостую).
TRACKED_PHASES = frozenset({PH_DROP, PH_SHUFFLE, PH_SETTLED, PH_OPENING})
TRACKER_MIN_INTERVAL_S = 1.0 / 30.0   # не чаще ~30 обновлений трекера в секунду

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Собранный exe (PyInstaller): config.json рядом с exe, а не во временной папке.
if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))

try:
    import colorama
    colorama.just_fix_windows_console() if hasattr(colorama, 'just_fix_windows_console') else colorama.init()
    from colorama import Fore, Style
    C_A, C_OK, C_WARN, C_BAD, C_DIM, C_R = (
        Fore.CYAN + Style.BRIGHT, Fore.GREEN + Style.BRIGHT, Fore.YELLOW + Style.BRIGHT,
        Fore.RED + Style.BRIGHT, Style.DIM, Style.RESET_ALL)
except Exception:
    C_A = C_OK = C_WARN = C_BAD = C_DIM = C_R = ''

VK_F8 = 0x77


def _key_down(vk):
    try:
        import ctypes
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
    except Exception:
        return False


def _log_printer(src):
    """Печатает в консоль новые строки журнала (Watcher или Session: у обоих есть .log)."""
    state = {'n': 0}

    def flush():
        log = src.log if src else []
        while state['n'] < len(log):
            t, txt = log[state['n']]
            state['n'] += 1
            get_logger().info('[t=%.3f] %s', t, txt)
            console.print_line(console.log_line(t, txt))
    return flush


def _switch_flush(old_flush, new_src):
    """Допечатать строки старого журнала и переключиться на новый watcher."""
    try:
        old_flush()
    except Exception:
        pass
    return _log_printer(new_src)


# ======================================================================
# Проверка обновлений (фоновая, не блокирует запуск)
# ======================================================================
_UPDATE_LOCK = threading.Lock()
_UPDATE_HANDLE = None


def _updates_enabled(cfg=None):
    """Проверять ли обновления: config.check_updates + env-переключатели."""
    try:
        if cfg is not None and not bool(cfg.get('check_updates', True)):
            return False
    except Exception:
        pass
    try:
        off = (os.environ.get('DC_NO_UPDATE_CHECK') or '').strip().lower()
        if off in ('1', 'true', 'yes', 'on'):
            return False
        flag = (os.environ.get('DC_UPDATE_CHECK') or '').strip().lower()
        if flag in ('0', 'false', 'no', 'off'):
            return False
    except Exception:
        pass
    return True


def _update_check_start(cfg=None):
    """Запустить фоновую проверку обновлений один раз (idempotent, fail-silent)."""
    global _UPDATE_HANDLE
    if not _updates_enabled(cfg):
        return None
    if _UPDATE_HANDLE is not None:
        return _UPDATE_HANDLE
    with _UPDATE_LOCK:
        if _UPDATE_HANDLE is not None:
            return _UPDATE_HANDLE
        try:
            handle = updater.start_check()
        except Exception:
            return None
        _UPDATE_HANDLE = handle
        return handle


def _update_notice(cfg=None):
    """Готовая строка уведомления об обновлении или None (никогда не падает)."""
    if cfg is not None and not _updates_enabled(cfg):
        return None
    handle = _UPDATE_HANDLE
    if handle is None:
        return None
    try:
        notice = handle.notice()
    except Exception:
        return None
    if isinstance(notice, str):
        notice = notice.strip()
        if notice:
            return notice
    return None


# ======================================================================
# Живой режим
# ======================================================================
def restore_heart(state, nominal, slot, opened):
    """Use the current board transform when one lid is obscured by a hero."""
    if slot in opened or slot in state.points or state.count < 16 or state.homography is None:
        return state
    x, y = nominal.slots[slot]
    u, v, z = state.homography @ (x, y, 1.0)
    if abs(z) < 1e-8 or not (0 <= u/z < nominal.w and 0 <= v/z < nominal.h):
        return state
    points = {**state.points, slot: (float(u/z), float(v/z))}
    sides = {**state.sides, slot: float(nominal.side[slot])}
    return TrackerState(points, sides, len(points), state.homography)


def restore_loot(state, nominal, labels, opened):
    """Project obscured valuables only from a well-supported board transform."""
    if len(labels) != 24 or state.count < 16 or state.homography is None:
        return state
    for slot, item in enumerate(labels):
        if item in (BIG, HEART):
            state = restore_heart(state, nominal, slot, opened)
    return state


def field_positions(session):
    grid = session.grid
    decoder = session.decoder
    moving = decoder.motion if decoder.in_burst else {}
    points = {i: moving.get(i, tuple(xy)) for i, xy in enumerate(grid.slots)}
    sides = dict(enumerate(grid.side))
    return TrackerState(points, sides, len(points), None)


class LiveRunner:
    """Захват окна Dota + Watcher (фон: панель → таймер → Session) в потоке.
    UI только читает self.result."""

    def __init__(self, region, cfg, background=True, track_crates=False):
        self.region = region
        self.cfg = cfg
        self.keys = hotkeys.load(cfg.get('binds'))
        self.cap = capture.ScreenCapture(region, fps=int(cfg.get('fps', 60)))
        self.cap.suspended = True
        l, t, w, h = region
        self.grid = _grid_for(cfg, w, h)
        self.watcher = Watcher(self.grid, cfg, simulate=False, background=background)
        from .inputlock import MouseLock
        self.inputlock = MouseLock(enabled=cfg.get('lock_mouse', True),
                                   max_lock_s=cfg.get('max_mouse_lock_s', 30),
                                   pause_vk=hotkeys.parse(self.keys['pause'])[2], logger=console.print_line)
        self.tracker = None
        self.tracker_state = None
        if track_crates:
            self.tracker = CrateTracker(self.grid)
            self.tracker_state = self.tracker.state
        self._last_tracker_t = -1e9   # время (сек от _t0) последнего update трекера
        self._lock_requested = False
        self._mutex = threading.Lock()
        self.result = None
        self.fps = 0.0
        self.error = None
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None
        self._loop_heartbeat = time.monotonic()
        self._unlocked_wall = None
        self._wall_session = None
        self._f8_pause_at = -1e9
        self._active = False
        self._active_since = 0.0
        self._resume_on_frame = None
        self._snapshot = (None, None)
        self._await_frame = True
        self._profile_cap = None
        self._pressure = None
        self._cost_ema = None
        self._last_fresh = None
        self._meter = self._meter_session = None
        self._reported = None
        self._clip_requested = threading.Event()
        self.calibration_frame = None
        self.hwnd = None
        self.recorder = None
        if cfg.get('record_errors', False) or (cfg.get('studio', False) and self.keys['record'] != 'Off'):
            from .recorder import Recorder
            self.recorder = Recorder(automatic=cfg.get('record_errors', False))

    @property
    def session(self):
        return self.watcher.session

    @property
    def stage(self):
        return self.watcher.stage

    def start(self):
        try:
            self.cap.start()
            thread = threading.Thread(target=self._loop, daemon=True)
            thread.start()
            self._thread = thread
        except BaseException:
            self.stop()
            raise

    def set_active(self, active):
        """Окно Dota 2 в фокусе? Нет — мышь свободна и кадры не анализируем."""
        active = bool(active)
        with self._mutex:
            if active == getattr(self, '_active', False):
                return
            self.cap.suspended = not active
            if active:
                # кадры, снятые до возврата фокуса в Dota, не берём в работу
                self._active_since = time.perf_counter()
                self._last_fresh = time.monotonic()
                self._active = True
                return
            # Всё под _mutex: цикл не успеет заблокировать мышь после снятия фокуса.
            self._active = False
            self._snapshot = (None, None)
            self._await_frame = True
            self.fps = 0.0
            self._lock_requested = False
            if getattr(self, 'tracker', None) is not None:
                self.tracker.reset()
                self.tracker_state = self.tracker.state
                self._last_tracker_t = -1e9
            if self.watcher.stage == ST_GAME and not self.session.finished and not self.session.paused:
                self._resume_on_frame = self.session
                self.session.pause('окно Dota не в фокусе')
            self.inputlock.unlock('окно Dota не в фокусе')
            self.result = self.watcher.result()

    def _sync_lock(self):
        """Состояние мыши Session → настоящая блокировка (и обратно: F8/защита в хуке)."""
        if not getattr(self, '_active', True):
            return
        if (os.name == 'nt' and self._lock_requested and self.session.mouse_locked
                and not self.inputlock.locked):
            reason = str(getattr(self.inputlock, 'last_reason', '') or '')
            if reason.lower() == 'f8':
                self._f8_pause_at = time.monotonic()
            self.session.pause('защита мыши: ' + reason)

    def _apply_lock(self):
        if not getattr(self, '_active', True):
            # Фокус уже потерян: физическую мышь не блокируем, а старую — отпускаем.
            if getattr(self, '_lock_requested', False):
                self.inputlock.unlock('окно Dota не в фокусе')
                self._lock_requested = False
            return
        if self.session.mouse_locked and not self._lock_requested:
            self.inputlock.lock()
            self._lock_requested = True
            if os.name == 'nt' and not self.inputlock.locked:
                if self.inputlock.last_reason == 'f8':
                    self._sync_lock()
                else:
                    self.session._unlock('блокировка недоступна; продолжаю наблюдение')
                self._lock_requested = False
        elif not self.session.mouse_locked and self._lock_requested:
            self.inputlock.unlock('пауза / конец перемешивания')
            self._lock_requested = False

    def _tracker_phase(self):
        """True, если сейчас GAME и в сессии есть ящики (drop/shuffle/settled/opening)."""
        watcher = getattr(self, 'watcher', None)
        if watcher is None or getattr(watcher, 'stage', None) != ST_GAME:
            return False
        session = getattr(watcher, 'session', None)
        return getattr(session, 'phase', None) in TRACKED_PHASES

    def _tracker_steady(self):
        """True в фазах покоя: ящики стоят на местах (SETTLED/OPENING)."""
        watcher = getattr(self, 'watcher', None)
        if watcher is None or getattr(watcher, 'stage', None) != ST_GAME:
            return False
        session = getattr(watcher, 'session', None)
        return getattr(session, 'phase', None) in (PH_SETTLED, PH_OPENING)

    def _update_tracker(self, frame, t):
        """Обновить ESP-трекер с учётом фазы и троттлинга (~30 Гц); под _mutex.

        Вне отслеживаемых фаз трекер не вызывается; если до этого он что-то
        видел — сбрасываем его один раз, чтобы оверлей/схема не держали
        устаревшие маркеры. Между обновлениями tracker_state переиспользуется.
        """
        tracker = getattr(self, 'tracker', None)
        if tracker is None:
            return
        # Grid tracking on still frames skips the lids in transit. During
        # reveal and shuffle use the exact grid the decoder calibrated, with
        # its provisional trajectories. Never feed projections back to vision.
        session = self.session
        labels = getattr(session, 'preview' if session.phase == 'reveal' else 'labels', ())
        if (self.stage == ST_GAME and session.phase in ('reveal', PH_DROP, PH_SHUFFLE)
                and (HEART in labels or BIG in labels)):
            self.tracker_state = field_positions(session)
            self._last_tracker_t = -1e9
            return
        if not self._tracker_phase():
            state = getattr(self, 'tracker_state', None)
            if state is not None and getattr(state, 'points', None):
                try:
                    tracker.reset()
                    self.tracker_state = tracker.state
                except Exception:
                    pass
            elif state is None:
                self.tracker_state = getattr(tracker, 'state', None)
            # первый кадр следующей отслеживаемой фазы обновим сразу
            self._last_tracker_t = -1e9
            return
        last_t = getattr(self, '_last_tracker_t', -1e9)
        # допуск 1e-9 с: ровно 2 кадра при 60 к/с не должны «съедаться» ошибкой
        # округления float (иначе трекер обновлялся бы реже ~30 Гц)
        if t - last_t >= TRACKER_MIN_INTERVAL_S - 1e-9:
            try:
                tracker.steady_hint = self._tracker_steady()
            except Exception:
                pass
            detected = tracker.update(frame)
            if self._tracker_steady() and (HEART in labels or BIG in labels):
                detected = restore_loot(detected, tracker.grid, labels, session.opened)
            self.tracker_state = detected
            self._last_tracker_t = t

    def _process_frame(self, frame, t):
        # Feed only a measured transform from this frame into calibration.
        # field_positions() includes predicted motion and is for display only.
        field = getattr(self.session, '_auto_field', None)
        if (field is not None and getattr(self, 'tracker', None) is not None
                and not self.session.decoder.bursts and self._tracker_phase() and field.due(t)):
            self.tracker.steady_hint = False
            measured = self.tracker.update(frame)
            self.tracker_state, self._last_tracker_t = measured, t
            result = self.watcher.update(frame, t, tracker_state=measured)
        else:
            result = self.watcher.update(frame, t)
        self._update_tracker(frame, t)
        return result

    def request_clip(self):
        if self.recorder is None:
            return False
        self._clip_requested.set()
        return True

    def _adapt_rate(self, now, cost, wanted):
        if not self.cfg.get('adaptive_fps', False):
            return
        if self.stage != ST_GAME or wanted <= 30:
            self._profile_cap = self._pressure = self._cost_ema = None
            return
        self._cost_ema = cost if self._cost_ema is None else .15*cost + .85*self._cost_ema
        target = self._profile_cap or wanted
        loaded = self._cost_ema * target > 1.12
        free = self._cost_ema * wanted < .7
        decision = -1 if loaded and target > 30 else 1 if free and target < wanted else 0
        previous = self._pressure
        if not decision:
            self._pressure = None
        elif previous is None or previous[0] != decision:
            self._pressure = decision, now
        elif now - previous[1] > (1.3 if loaded else 4.):
            self._profile_cap = min(wanted, max(30, target + 10*decision))
            self._pressure = None

    def _measure(self, session, cost, delay, missed, recovered, gap):
        if not self.cfg.get('studio', False):
            return
        if self._meter_session is not session:
            self._meter_session, self._meter = session, telemetry.Meter()
        self._meter.frame(cost, delay, missed, recovered, gap)

    def _report(self, session, backend, *, stopped=False):
        if (self.cfg.get('studio', False) and self._reported is not session
                and self._meter_session is session and not session.aborted
                and (session.phase != 'idle' or session.has_answer)):
            self._reported = session
            try:
                report = self._meter.report(session, session.result(), backend)
                report['stopped'] = stopped
                telemetry.save_round(report)
            except (OSError, ValueError):
                get_logger().exception('Не сохранён отчёт раунда')

    def _loop(self):
        last = -1
        last_ts = last_cap = None
        times = []
        try:
            game_fps = int(self.cfg.get('fps', 60))
            while not self._stop.is_set():
                if not getattr(self, '_active', True):
                    # Dota не в фокусе: ничего не разбираем, захват почти спит
                    self.cap.fps = 4
                    time.sleep(0.02)
                    continue
                # в простое захват почти не нужен: 4 к/с, панель найдена — до 60
                # (ловим короткий TITLE), игра — полный
                wanted = self.watcher.wants_fps(game_fps)
                self.cap.fps = min(wanted, getattr(self, '_profile_cap', None) or wanted)
                cap = self.cap
                cap.buffer_size = (12 if self.cfg.get('rewind', False) else 4) if self.watcher.stage == ST_GAME else 1
                frame, seq, ts = cap.latest_with_seq()
                recovered = False
                if (isinstance(cap, capture.ScreenCapture) and cap is last_cap
                        and seq > last + 1 and self.watcher.stage == ST_GAME):
                    window = .200 if self.cfg.get('rewind', False) else .100
                    for item in cap.frames_after(last):
                        if item[2] >= max(ts - window, self._active_since):
                            recovered = item[1] < seq
                            frame, seq, ts = item
                            break
                if (frame is None or (cap is last_cap and seq == last)
                        or (isinstance(cap, capture.ScreenCapture) and time.perf_counter() - ts > .75)
                        or ts < getattr(self, '_active_since', 0.0)):
                    # В ARMED новый кадр (60 к/с ≈ 16.7 мс) ждём без 20-мс сна:
                    # иначе короткий TITLE в 2 кадра проскакивает между выборками.
                    time.sleep(0.02 if self.watcher.stage == ST_IDLE else 0.002)
                    continue
                started = time.perf_counter()
                with self._mutex:
                    if (cap is not self.cap or self._stop.is_set() or not getattr(self, '_active', True)
                            or ts < getattr(self, '_active_since', 0.0)):
                        continue
                    if self._t0 is None:
                        self._t0 = ts
                    if frame.shape[1] != self.grid.w or frame.shape[0] != self.grid.h:
                        raise RuntimeError(f'кадр {frame.shape[1]}x{frame.shape[0]} не совпадает с окном')
                    frame_t = ts - self._t0
                    missed = max(0, seq - last - 1) if cap is last_cap else 0
                    gap = last_ts is not None and ts - last_ts >= .25
                    if gap:
                        self.watcher.mark_frame_gap(missed, ts - last_ts)
                    last_cap, last, last_ts = cap, seq, ts
                    if getattr(self, '_resume_on_frame', None) is self.session:
                        self._resume_on_frame = None
                        if not self.session.finished and self.session.paused:
                            self.session.resume_after_focus(frame_t)
                    self._sync_lock()
                    session = self.session
                    in_game = self.stage == ST_GAME
                    result = self._process_frame(frame, frame_t)
                    self.result = result
                    self._await_frame = False
                    self._snapshot = (result, getattr(self, 'tracker_state', None))
                    if self.cfg.get('studio') and result.phase in (PH_SETTLED, PH_OPENING):
                        self.calibration_frame = frame
                    if not self._stop.is_set():
                        self._apply_lock()
                self._last_fresh = time.monotonic()
                cost = time.perf_counter() - started
                self._adapt_rate(self._last_fresh, cost, wanted)
                if self.stage == ST_GAME or (in_game and session.finished):
                    self._measure(session, cost, started - ts, missed, recovered, gap)
                if session.finished:
                    self._report(session, getattr(cap, 'backend', ''))
                recorder = getattr(self, 'recorder', None)
                if recorder is not None and self.hwnd and self._active and capture.window_active(self.hwnd):
                    try:
                        recorder.observe(frame, session, session.result() if session is not self.session else result,
                                         self.fps, cap.backend)
                        if getattr(self, '_clip_requested', None) and self._clip_requested.is_set():
                            self._clip_requested.clear()
                            if not recorder.incident('Ручная запись', manual=True):
                                recorder.error = recorder.error or 'Нет свежих кадров поля для сохранения'
                    except Exception as exc:
                        recorder.error = str(exc)
                # Только по реально обработанному кадру: если захват завис,
                # tick перестанет слать heartbeat и watchdog освободит мышь.
                self._loop_heartbeat = time.monotonic()
                now = time.perf_counter()
                times.append(now)
                while times and now - times[0] > 1.0:
                    times.pop(0)
                self.fps = float(len(times))
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'
            get_logger().exception('Ошибка обработки кадра')
            with self._mutex:
                self.session.pause('ошибка обработки')
            self._stop.set()
        finally:
            self.inputlock.close()
            session = getattr(self, '_meter_session', None)
            if session is not None:
                self._report(session, getattr(self.cap,'backend',''), stopped=not session.finished)
            # Декодер мог умереть от исключения (например, кадр не совпал с окном):
            # обязательно гасим поток захвата, иначе runner останется «зомби».
            # stop() у ScreenCapture идемпотентен и ждёт поток с таймаутом.
            try:
                cap = getattr(self, 'cap', None)
                if cap is not None:
                    cap.stop()
            except Exception:
                pass

            recorder = getattr(self, 'recorder', None)
            if recorder is not None:
                if self.error:
                    recorder.incident('Ошибка обработки', error=self.error[:160])
                recorder.close()

    @property
    def paused(self):
        return self.session.paused

    def toggle_pause(self):
        with self._mutex:
            self._resume_on_frame = None
            # Не трогаем reason до _sync_lock: хук мог сам снять блокировку по F8,
            # и этот же нажим уже поставил сессию на паузу.
            if self.watcher.stage == ST_GAME:
                self._sync_lock()
                same_press = (self.session.paused and not self.session.mouse_locked
                              and time.monotonic() - self._f8_pause_at < 0.5)
                if same_press:
                    # Этот F8 уже обработан хуком — не снимаем паузу тем же нажатием.
                    self._f8_pause_at = -1e9
                    self.session.pause('F8')
                else:
                    self.session.toggle_pause()
            self.inputlock.unlock('F8')
            self._lock_requested = False
            self.result = self.watcher.result()

    def live_done(self):
        """True — watcher завершил наблюдение по after_game ('exit'/'menu').

        Конец отдельной игры в режиме 'wait' сюда не относится: watcher сам
        сбрасывает сессию и продолжает ждать следующую.
        """
        with self._mutex:
            return bool(getattr(self.watcher, 'finished', False))

    def maintenance(self):
        """Safety state and fallback close also progress when capture is silent."""
        if not self._mutex.acquire(blocking=False):
            return
        try:
            self._sync_lock()
            if getattr(self, '_meter', None) is not None:
                self._meter.process()
            if self._wall_session is not self.session:
                self._wall_session = self.session
                self._unlocked_wall = None
            if self.session._unlocked_at is not None and self._unlocked_wall is None:
                self._unlocked_wall = time.monotonic()
            if (self._unlocked_wall is not None and not self.session.finished and time.monotonic() - self._unlocked_wall
                    >= float(self.cfg.get('close_after_unlock_s', 60))):
                self.session._finish('таймер после разблокировки')
                self._report(self.session, getattr(self.cap, 'backend', ''))
            if self.result is not None and not getattr(self, '_await_frame', False):
                self.result = self.watcher.result()
                self._snapshot = (self.result, getattr(self, 'tracker_state', None))
        finally:
            self._mutex.release()

    def stop(self):
        self._stop.set()
        self.inputlock.close()
        if self._thread:
            self._thread.join(timeout=2.0)
        if not self._thread or self._thread.is_alive():
            self.cap.stop()
        if not self._thread and getattr(self, 'recorder', None) is not None:
            self.recorder.close()


def _dota_window(cfg):
    """(hwnd, (left, top, w, h)) клиентской области Dota 2 или (None, None)."""
    info = capture.find_game_window(cfg.get('window_title', 'Dota 2'))
    if not info:
        return None, None
    try:
        hwnd, l, t, w, h = info
        if int(w) <= 0 or int(h) <= 0:
            return None, None
        return hwnd, (int(l), int(t), int(w), int(h))
    except Exception:
        return None, None


def _presence_only(cfg):
    """'minimized' | 'running' | 'none' по capture.game_presence (окна ещё нет).

    'ready' здесь невозможен по смыслу (окно уже проверено _dota_window), но
    при гонке между вызовами трактуем его как 'running' (окно вот-вот появится).
    """
    try:
        presence = capture.game_presence(cfg.get('window_title', 'Dota 2'))
    except Exception:
        presence = 'none'
    if presence == 'minimized':
        return 'minimized'
    if presence in ('running', 'ready'):
        return 'running'
    return 'none'


def _dota_presence(cfg):
    """('ready'|'minimized'|'running'|'none', region|None).

    Сначала пробуем пригодное окно (_dota_window), затем уточняем состояние:
    свёрнуто / процесс запущен без окна / игры нет.
    """
    _hwnd, region = _dota_window(cfg)
    if region is not None:
        return 'ready', region
    return _presence_only(cfg), None


def _presence_label(presence, region=None):
    """Цветная строка статуса Dota 2 для шапки меню."""
    if presence == 'ready' and region is not None:
        return f'{C_OK}найдено {region[2]}x{region[3]}{C_R}'
    if presence == 'minimized':
        return f'{C_OK}найдена (свёрнута){C_R}'
    if presence == 'running':
        return f'{C_WARN}запущена (окно ещё не на экране){C_R}'
    return f'{C_BAD}не найдено{C_R} (запусти игру)'


def _presence_text(cfg):
    """Цветной текст статуса окна Dota 2 (свёрнутая/запущенная игра — найдена)."""
    presence, region = _dota_presence(cfg)
    return _presence_label(presence, region)


def _window_status(cfg):
    """(цветной текст статуса, presence, region) — для шапки и тестов."""
    presence, region = _dota_presence(cfg)
    return _presence_label(presence, region), presence, region


def _startup_wait_line(presence):
    """Строка ожидания на старте run_live для текущего presence."""
    if presence == 'minimized':
        return f'{C_OK}Dota 2 найдена (свёрнута){C_R} — жду, когда окно игры будет на экране…'
    if presence == 'running':
        return f'{C_WARN}Dota 2 запущена{C_R} — жду, когда окно игры появится на экране…'
    return f'{C_BAD}Окно Dota 2 не найдено{C_R} — жду запуск игры…'


def _missing_wait_text(presence):
    """Короткая строка ожидания в тике, когда пригодное окно пропало."""
    if presence == 'minimized':
        return 'Dota 2 свёрнута — жду…'
    if presence == 'running':
        return 'Dota 2 запущена (окно ещё не на экране) — жду…'
    return 'окно Dota 2 не найдено — жду игру…'


def _wait_for_dota_window(cfg, poll_s=0.4):
    """Ждать пригодное (несвёрнутое) окно Dota 2, опрашивая _dota_window.

    Сообщение печатается один раз на каждое изменение presence
    (minimized / running / none), а не каждые 0.4 с.
    """
    hwnd, region = _dota_window(cfg)
    last = None
    while region is None:
        presence = _presence_only(cfg)
        if presence != last:
            last = presence
            console.print_line(f'{_startup_wait_line(presence)} (Ctrl+C — выход)')
        time.sleep(poll_s)
        hwnd, region = _dota_window(cfg)
    return hwnd, region


def _grid_focused(win):
    """Фокус на нашем окне-схеме (его тащат мышью) — Dota за ним считается активной."""
    if os.name != 'nt' or win is None or getattr(win, 'hwnd', None) is None:
        return False
    try:
        fg = capture._user32().GetForegroundWindow()
        return fg is not None and int(fg) == int(win.hwnd)
    except Exception:
        return False


FOCUS_FULL_CHECK_S = 0.5      # полный поиск окна Dota (позиция/размер) — 2 раза в секунду
CAPTURE_RETRY_S = 1.0         # пауза перед пересозданием умершего захвата


def _grid_visible(active, stage, res):
    """Схема видна только в идущей игре или когда уже есть готовый ответ.

    В IDLE и ARMED (после «Спасайтесь!»/панели ожидания) схема скрыта.
    """
    return bool(active) and (stage == ST_GAME or bool(res and res.has_answer))


def _overlay_visible(active, stage, res, tracker_state):
    """Показывать ли ESP-метки в этом тике (чистое решение без Tk).

    Только идущая игра (GAME), Dota в фокусе, есть результат и трекер реально
    видит хотя бы один ящик (points не пуст и count >= 1). В IDLE/ARMED,
    без фокуса, без res или при пустом трекере оверлей скрыт.
    """
    if not active or stage != ST_GAME or res is None or tracker_state is None:
        return False
    try:
        if not getattr(tracker_state, 'points', None):
            return False
        count = getattr(tracker_state, 'count', None)
        if count is not None and int(count) < 1:
            return False
    except Exception:
        return False
    return True


def _window_focus(hwnd):
    """Фокус только на Dota: единая проверка для захвата, мыши и HUD."""
    if hwnd is None:
        return False
    try:
        return capture.window_active(hwnd)
    except Exception:
        return False


def _update_active(state, runner, active_now):
    """Применить смену фокуса к runner; вернуть 'gained' | 'lost' | None."""
    active_now = bool(active_now)
    if not state.get('running') or active_now == state.get('active'):
        return None
    state['active'] = active_now
    runner.set_active(active_now)
    if not active_now:
        state['f8'] = False
    return 'gained' if active_now else 'lost'


def _capture_dead(runner):
    """Поток захвата уже не жив (alive() — авторитетный признак).

    Информационный cap.error (например, переключение bettercam -> mss) сам по
    себе не означает смерть захвата. Только если alive() нет (моки/старые
    реализации), падаем обратно на проверку cap.error.
    """
    cap = getattr(runner, 'cap', None)
    if cap is None:
        return False
    try:
        alive = getattr(cap, 'alive', None)
        if callable(alive):
            return not bool(alive())
        return bool(getattr(cap, 'error', None))
    except Exception:
        return True


def _runner_dead(runner):
    """Декодер или захват мёртв: runner нужно пересоздать.

    Ошибка декодера (runner.error) или завершившийся поток декодера считаются
    смертью runner, даже если поток захвата ещё жив (alive() == True).
    Информационный cap.error при живом захвате сам по себе не смерть — это
    правило остаётся в _capture_dead.
    """
    if getattr(runner, 'error', None):
        return True
    thread = getattr(runner, '_thread', None)
    if thread is not None:
        try:
            if not thread.is_alive():
                return True
        except Exception:
            return True
    return _capture_dead(runner)


def _drop_runner(state, runner, now=None, retry=False):
    """Остановить runner и согласовать состояние UI (без GUI)."""
    try:
        runner.set_active(False)
    except Exception:
        pass
    runner.stop()
    state['running'] = False
    state['active'] = False
    state['shown'] = None
    state['f8'] = False
    if retry:
        state['retry_at'] = (time.monotonic() if now is None else now) + CAPTURE_RETRY_S
    return state


def _can_start_runner(state, now):
    """Пересоздавать runner можно только после задержки retry_at."""
    return not state.get('running') and now >= state.get('retry_at', 0.0)


def _grid_for(cfg, width, height):
    from .vision import default_grid
    return default_grid(cfg, width, height)


def _replace_capture(runner, region, cfg, grid=None):
    """Пересоздать захват под новую область окна (даже пока Dota не в фокусе)."""
    cap = capture.ScreenCapture(region, fps=int(cfg.get('fps', 60)))
    with runner._mutex:
        old = runner.cap
        cap.suspended = not runner._active
        runner.region = region
        if grid is not None:
            runner.grid = runner.watcher.grid = grid
            runner.session.resize(grid)
            if getattr(runner, 'tracker', None) is not None:
                runner.tracker = CrateTracker(grid)
                runner.tracker_state = runner.tracker.state
                runner._last_tracker_t = -1e9
        runner._snapshot = (None, None)
        runner._await_frame = True
        runner._last_fresh = time.monotonic()
        runner.cap = cap
    if old is not None:
        try:
            old.stop()
        except Exception:
            pass
    cap.start()
    return cap


def _f8_edge(active, running, down, prev):
    """F8 срабатывает по фронту и только когда Dota в фокусе."""
    if not running or not active:
        return False, False
    down = bool(down)
    return bool(down and not prev), down


def _esc_quits_live(active, grid_win):
    """Esc завершает живой режим только вне окна Dota (консоль или схема).

    В самой Dota Esc — игровая клавиша (меню, закрыть экран после мини-игры).
    Раньше глобальный опрос Esc выводил из живого режима прямо во время игры
    в Dota / сразу после неё, и трекер «останавливался» до повторного пункта 1.
    Теперь Esc в Dota игнорируется; явный выход — Esc при фокусе на консоли
    (Dota не активна) или на окне-схеме, закрытие схемы, Ctrl+C.
    """
    return (not active) or _grid_focused(grid_win)


def _live_should_finish(cfg, runner):
    """Наблюдение завершено по настройке after_game ('exit'/'menu'), а не просто
    закончилась очередная игра.

    В режиме 'wait' (и для битого/пустого after_game) — всегда False: конец
    игры никогда не должен закрывать живой режим.
    """
    if _after_game_mode(cfg) == 'wait':
        return False
    watcher = getattr(runner, 'watcher', None)
    if watcher is not None and hasattr(watcher, 'finished'):
        check = getattr(runner, 'live_done', None)
        if callable(check):
            try:
                return bool(check())
            except Exception:
                pass
        return bool(watcher.finished)
    res = getattr(runner, 'result', None)
    return bool(res and getattr(res, 'finished', False))


LIVE_RESUME_PAUSE_S = 1.0     # пауза перед авто-возвратом в ожидание (wait)


def _run_live_until_stopped(cfg, run=None, sleep=None, pause_s=LIVE_RESUME_PAUSE_S):
    """Пункт 1 меню и `live`: в режиме wait не выходим в меню после игры.

    run_live сам после каждой игры возвращается в фоновое ожидание. Если же он
    всё-таки завершился не по явной команде пользователя ('quit' — Esc в консоли
    / на схеме, Ctrl+C) и не по after_game 'exit'/'menu', в режиме 'wait'
    автоматически запускаем его снова (после короткой паузы), без меню,
    Enter и повторного нажатия 1.
    """
    run = run_live if run is None else run
    sleep = time.sleep if sleep is None else sleep
    while True:
        try:
            action = run(cfg)
        except KeyboardInterrupt:
            raise
        if action == 'exit':
            return 'exit'
        if action in ('menu', 'quit'):
            return action
        if _after_game_mode(cfg) != 'wait':
            return 'menu'
        console.print_line(f'  {C_DIM}наблюдение прервалось — автоматически продолжаю ждать '
                           f'следующую игру…{C_R}')
        sleep(pause_s)


def run_live(cfg, background=True, *, launcher=None, window=None):
    """Живой фоновый режим: только окно Dota 2 и только когда оно в фокусе.

    Старт — по совокупности: панель «ИГРА В ЯЩИКИ» (проверенный заголовок)
    и смена таймера «САЙДШОУ N» с цифр на надпись. Пока Dota не в фокусе,
    кадры не анализируются, мышь свободна, схема скрыта.
    """
    import tkinter as tk
    from . import ui
    background = True                    # старт всегда по панели и таймеру
    if not launcher:
        _update_check_start(cfg)         # Studio ведёт свою фоновую проверку
    notice_printed = False

    def show_update_notice():
        """Напечатать уведомление об обновлении один раз, когда оно готово."""
        nonlocal notice_printed
        if launcher or notice_printed:
            return False
        notice = _update_notice(cfg)
        if not notice:
            return False
        notice_printed = True
        line = console.update_line(notice)
        if line:
            console.print_line(line)
        return True

    show_update_notice()
    mode = _display_mode(cfg)
    window_mode = mode in ('window', 'both')
    overlay_mode = mode in ('overlay', 'both')
    cfg = dict(cfg)
    hwnd, region = window or _wait_for_dota_window(cfg)
    show_update_notice()
    l, t, w, h = region
    console.print_line(f'{C_OK}Окно Dota 2 найдено:{C_R} {w}x{h} в ({l},{t})')
    console.print_line(f'Захват: только окно Dota 2 ({capture.backend_name()}).  {C_A}F8{C_R} — разблокировать мышь и пауза,  '
          f'{C_A}Esc{C_R} / Ctrl+C — выход.')
    nb = cfg.get('bursts_per_game', 7)
    console.print_line('Фоновый режим: старт только когда видны панель «ИГРА В ЯЩИКИ» и фаза «САЙДШОУ N» без таймера; '
          'пока Dota не в фокусе, ничего не читаю. Окно консоли можно свернуть.')
    lock_msg = (f'Мышь блокируется до конца {nb}-й волны. ' if cfg.get('lock_mouse', True)
                else 'Мышь свободна. ')
    console.print_line(lock_msg
          + ('После игры — снова ожидание следующей (трекер не останавливается).'
             if _after_game_mode(cfg) == 'wait'
             else 'После игры — авто-закрытие.'))
    console.print_line('Ход игры:')
    root = launcher.root if launcher else tk.Tk()
    if not launcher:
        root.withdraw()
    done_var = tk.BooleanVar(root) if launcher else None
    old_handler = getattr(root, 'report_callback_exception', None)
    failure = None
    job = None
    grid_win = None
    active = capture.window_active(hwnd)
    runner = LiveRunner(region, cfg, background=True, track_crates=overlay_mode)
    runner.hwnd = hwnd
    runner.set_active(active)
    state = {'quit': False, 'explicit_stop': False, 'f8': False, 'region': region,
             'hwnd': hwnd, 'active': active,
             'running': True, 'last_check': time.monotonic(), 'shown': None,
             'overlay_shown': False,
             'missing_notified': False, 'missing_presence': None,
             'retry_at': 0.0, 'cap_err': None}
    overlay = None
    keys = None
    if cfg.get('studio'):
        keys = hotkeys.Edges(cfg.get('binds'))
    overlay_enabled = True
    diagnostic = bool(cfg.get('diagnostics', False))
    start_mode = cfg.get('marker_mode', 'heart')
    display_cfg = dict(cfg)

    def apply_display(updated):
        nonlocal keys, diagnostic, window_mode, grid_win
        display_cfg.update(updated)
        if overlay is not None:
            try:
                overlay.configure_ui(dict(display_cfg,binds=dict(display_cfg['binds'],pause=runner.keys['pause'])))
            except Exception as exc:
                fallback_grid(exc)
        diagnostic = bool(display_cfg.get('diagnostics', False))
        # Lock has its own watchdog. Changes to pause are applied on next start.
        pause = runner.keys['pause']
        pause_vk = hotkeys.parse(pause)[2]
        mapping = {k: ('Off' if k != 'pause' and hotkeys.parse(v)[2] == pause_vk else v)
                   for k,v in display_cfg['binds'].items()}
        mapping['pause'] = pause
        keys = hotkeys.Edges(mapping)
        keys.poll(_key_down, False)
        if overlay is not None:
            window_mode = updated['display_mode'] == 'both'
            if window_mode and grid_win is None and state['region'] is not None:
                create_grid()
                state['shown'] = None
            elif not window_mode and grid_win is not None:
                grid_win.destroy()
                grid_win = None
                state['shown'] = None

    def stop(*_):
        state['quit'] = True
        state['explicit_stop'] = True

    def save_pos(x, y):
        cfg['grid_x'], cfg['grid_y'] = int(x), int(y)
        if launcher:
            launcher.save()
            return
        try:
            disk = cfgmod.load(BASE_DIR)
            disk['grid_x'], disk['grid_y'] = int(x), int(y)
            cfgmod.save(BASE_DIR, disk)
        except Exception:
            pass

    def close_overlay():
        nonlocal overlay
        ov, overlay = overlay, None
        if ov is not None:
            try:
                ov.destroy()
            except Exception:
                pass

    def callback_error(exc, value, tb):
        nonlocal failure
        if launcher:
            failure = value
            done_var.set(True)
            return
        runner.stop()
        close_overlay()
        import traceback
        traceback.print_exception(exc, value, tb)
        root.destroy()

    root.report_callback_exception = callback_error

    def create_grid():
        nonlocal grid_win
        grid_win = ui.GridWindow(root, on_close=hide_grid if launcher else stop, on_move=save_pos)
        if launcher:
            grid_win.marker_mode = display_cfg.get('marker_mode')
            if hasattr(grid_win,'configure_studio'):
                grid_win.configure_studio(display_cfg)
        grid_win.hide()
        l, t, w, h = state['region'] or region
        if cfg.get('grid_x') is not None and cfg.get('grid_y') is not None:
            gx, gy = cfg['grid_x'], cfg['grid_y']
        else:
            # На второй монитор справа; иначе под полем ящиков.
            sw, _sh = capture.screen_size()
            gw, _gh = grid_win.size()
            if l + w + 10 + gw <= sw:
                gx, gy = l + w + 10, t + 60
            else:
                gx, gy = l + w - gw - 12, t + int(0.68 * h)
        grid_win.place(gx, gy)
        grid_win.win.bind('<Escape>', hide_grid if launcher else stop)
        if os.name == 'nt' and not grid_win.hidden_from_capture:
            console.print_line(f'{C_BAD}Windows не исключил схему из захвата — перенеси её за пределы поля ящиков.{C_R}')

    def hide_grid(*_):
        if grid_win is not None:
            grid_win.hide()
            # Leave shown flag set to prevent immediate reopen in this round.

    def fallback_grid(error):
        nonlocal window_mode
        close_overlay()
        state['overlay_shown'] = False
        get_logger().warning('ESP-оверлей недоступен: %s', error)
        console.print_line(f'{C_BAD}ESP-оверлей недоступен: {error}{C_R} — включена резервная схема.')
        if grid_win is None:
            create_grid()
        window_mode = True

    try:
        if window_mode:
            create_grid()
        if overlay_mode:
            ov = None
            try:
                if OverlayWindow is None:
                    raise RuntimeError('модуль tkinter недоступен')
                ov = OverlayWindow(root)
                ov.marker_mode = cfg.get('marker_mode', 'heart')
                if hasattr(ov, 'configure_ui'):
                    ov.configure_ui(display_cfg)
                ov.place_region(region)
                ov.hide()
                if os.name == 'nt' and not getattr(ov, 'hidden_from_capture', False):
                    console.print_line(f'{C_BAD}Windows не исключил ESP-оверлей из захвата — маркеры могут попасть в кадр.{C_R}')
                overlay = ov
            except Exception as e:
                if ov is not None:
                    try:
                        ov.destroy()
                    except Exception:
                        pass
                fallback_grid(e)
        flush = _log_printer(runner.watcher)
    except BaseException:
        close_overlay()
        runner.stop()
        if launcher:
            root.report_callback_exception = old_handler
            if grid_win:
                grid_win.destroy()
        else:
            root.destroy()
        raise

    def tick():
        # Both the UI and decoding loop must be responsive. A still-running UI
        # must not mask a stalled decoder from the hook's independent watchdog.
        nonlocal runner, flush, job, diagnostic, overlay_enabled
        job = None
        if launcher and state['quit']:
            done_var.set(True)
            return
        show_update_notice()
        now = time.monotonic()
        if now - state['last_check'] >= FOCUS_FULL_CHECK_S:
            state['last_check'] = now
            win_hwnd, reg = _dota_window(cfg)
            if reg is None:
                # Окно Dota пропало/свернулось: останавливаем захват и ждём его снова.
                if state['running']:
                    _drop_runner(state, runner)
                state['region'] = None
                state['hwnd'] = None
                state['active'] = False
                state['shown'] = None
                state['f8'] = False
                state['retry_at'] = 0.0
                if overlay is not None and state.get('overlay_shown'):
                    overlay.hide()
                    state['overlay_shown'] = False
                presence = _presence_only(cfg)
                if presence != state.get('missing_presence'):
                    state['missing_presence'] = presence
                    state['missing_notified'] = True
                    console.print_line(f'  {C_DIM}{_missing_wait_text(presence)}{C_R}')
            else:
                state['missing_notified'] = False
                state['missing_presence'] = None
                active_hint = _window_focus(win_hwnd)
                if not state['running']:
                    if _can_start_runner(state, now):
                        runner = LiveRunner(reg, dict(cfg, marker_mode=display_cfg.get('marker_mode',start_mode)),
                                            background=True, track_crates=overlay_mode)
                        runner.hwnd = win_hwnd
                        runner.set_active(active_hint)
                        flush = _switch_flush(flush, runner.watcher)
                        runner.start()
                        state['running'] = True
                        state['active'] = active_hint
                        state['region'] = reg
                        state['hwnd'] = win_hwnd
                        state['cap_err'] = None
                        state['shown'] = None
                        state['retry_at'] = 0.0
                        if overlay is not None:
                            overlay.place_region(reg)
                elif win_hwnd != state['hwnd'] or (reg[2:] != state['region'][2:] and runner.stage != ST_GAME):
                    # Не переносить состояние в другую копию окна игры.
                    _drop_runner(state, runner)
                    runner = LiveRunner(reg, dict(cfg, marker_mode=display_cfg.get('marker_mode',start_mode)),
                                        background=True, track_crates=overlay_mode)
                    runner.hwnd = win_hwnd
                    runner.set_active(active_hint)
                    flush = _switch_flush(flush, runner.watcher)
                    runner.start()
                    state['running'] = True
                    state['active'] = active_hint
                    state['region'] = reg
                    state['hwnd'] = win_hwnd
                    state['cap_err'] = None
                    state['shown'] = None
                    if overlay is not None:
                        overlay.place_region(reg)
                        if state.get('overlay_shown'):
                            overlay.hide()
                            state['overlay_shown'] = False
                    console.print_line(f'  {C_DIM}окно Dota изменилось — наблюдение запущено заново{C_R}')
                else:
                    if reg != state['region']:
                        grid = _grid_for(cfg, *reg[2:]) if reg[2:] != state['region'][2:] else None
                        _replace_capture(runner, reg, cfg, grid)
                        state['region'] = reg
                        state['cap_err'] = None
                        if overlay is not None:
                            overlay.place_region(reg)

        fresh = getattr(runner, '_last_fresh', None)
        stalled = (state['running'] and state['active'] and fresh is not None and now - fresh > 4.
                   and _window_focus(state['hwnd']))
        if stalled and not state.get('stall_retry') and not getattr(runner,'error',None):
            state['stall_retry'] = True
            get_logger().warning('Захват завис — меняю источник кадров, сохраняя раунд')
            _replace_capture(runner,state['region'],cfg)
            stalled = False
        elif fresh is not None and now-fresh < .35 and not getattr(runner,'_await_frame',False):
            state['stall_retry'] = False
        if state['running'] and (stalled or _runner_dead(runner)):
            err = (getattr(runner, 'error', None)
                   or getattr(runner.cap, 'error', None)
                   or ('нет свежих кадров 4 с' if stalled else 'поток захвата остановлен'))
            if err != state.get('cap_err'):
                state['cap_err'] = err
                get_logger().warning('Захват остановлен: %s', err)
                console.print_line(f'  {C_DIM}захват остановлен: {err}{C_R}')
            _drop_runner(state, runner, now=now, retry=True)
        elif state['running']:
            # Фокус проверяем на КАЖДОМ тике (~40 мс), а не раз в 200 мс:
            # Alt+Tab сразу ставит на паузу, отпускает мышь и прячет схему.
            active_now = _window_focus(state['hwnd'])
            transition = _update_active(state, runner, active_now)
            if transition == 'gained':
                console.print_line(f'  {C_DIM}Dota 2 в фокусе — наблюдаю{C_R}')
            elif transition == 'lost':
                console.print_line(f'  {C_DIM}Dota 2 не в фокусе — наблюдение приостановлено{C_R}')

        if state['running']:
            if time.monotonic() - runner._loop_heartbeat < 0.25:
                runner.inputlock.heartbeat()
            runner.maintenance()
            # Конец очередной игры в wait — не повод выходить: watcher уже
            # сбросил сессию в ожидание. Завершаем только при after_game
            # exit/menu либо по явному Esc вне окна Dota (консоль/схема).
            done = _live_should_finish(cfg, runner)
            esc = not launcher and bool(_key_down(0x1b)) and _esc_quits_live(state['active'], grid_win)
            if done or esc:
                state['quit'] = True
                if not done:
                    state['explicit_stop'] = True
        elif not launcher and bool(_key_down(0x1b)) and _esc_quits_live(state['active'], grid_win):
            state['quit'] = True
            state['explicit_stop'] = True

        if state['quit']:
            if launcher:
                done_var.set(True)
                return
            if state['running']:
                runner.stop()
            close_overlay()
            if grid_win:
                grid_win.destroy()
            root.destroy()
            return

        if keys is not None:
            actions = keys.poll(_key_down, state['running'] and state['active'])
            if 'pause' in actions:
                runner.toggle_pause()
            if 'overlay' in actions:
                overlay_enabled = not overlay_enabled
            if 'diagnostics' in actions:
                diagnostic = not diagnostic
            for mode in ('heart', 'bags'):
                if mode in actions:
                    current = display_cfg.get('marker_mode', start_mode)
                    mode = (start_mode if current == mode and start_mode != mode else
                            'loot' if current == mode else mode)
                    display_cfg['marker_mode'] = mode
                    if overlay is not None:
                        overlay.marker_mode = mode
                    if grid_win is not None:
                        grid_win.marker_mode = mode
                    runner.cfg = dict(runner.cfg, marker_mode=mode)
                    with runner._mutex:
                        runner.watcher.cfg = runner.cfg
                        runner.session.cfg = runner.cfg
            if 'record' in actions and runner.stage == ST_GAME:
                runner.request_clip()
            if 'settings' in actions and launcher is not None:
                runner.set_active(False)
                state['active'] = False
                launcher.open_preferences()
        elif state['running']:
            edge, state['f8'] = _f8_edge(state['active'], True, _key_down(VK_F8), state['f8'])
            if edge:
                runner.toggle_pause()
        else:
            state['f8'] = False

        cerr = runner.cap.error if state['running'] else None
        if cerr and cerr != state.get('cap_err'):
            state['cap_err'] = cerr
            console.print_line(f'  {C_DIM}захват: {cerr}{C_R}')
        snapshot = getattr(runner, '_snapshot', None) if state['running'] else None
        if isinstance(snapshot, tuple):
            res, positions = snapshot
        else:
            res = runner.result if state['running'] else None
            positions = getattr(runner, 'tracker_state', None)
        # в фоне схема спрятана, пока мини-игры нет; вне фокуса Dota — тоже скрыта;
        # в режиме 'overlay' схема не показывается никогда
        if window_mode and grid_win is None and state['region'] is not None:
            create_grid()
        show = window_mode and res is not None and _grid_visible(state['active'], runner.stage, res)
        if grid_win and show != state['shown']:
            state['shown'] = show
            grid_win.show() if show else grid_win.hide()
        drawn = False
        if overlay is not None:
            try:
                if (overlay_enabled and state['running'] and state['active'] and res is not None
                        and getattr(res, 'stage', runner.stage) == ST_GAME):
                    meter = getattr(runner, '_meter', None)
                    if hasattr(overlay, '_pool'):
                        overlay.diagnostics = meter.diagnostic() if diagnostic and meter is not None else ''
                    drawn = bool(overlay.render(res, positions, paused=res.paused,
                                                extra=f'{runner.fps:.0f} FPS'))
                if drawn and not state['overlay_shown']:
                    if not overlay.show():
                        raise RuntimeError('Windows не подтвердил показ ESP без активации')
                    state['overlay_shown'] = True
                elif not drawn and state['overlay_shown']:
                    overlay.hide()
                    state['overlay_shown'] = False
            except Exception as exc:
                fallback_grid(exc)
        extra = f'обработка {runner.fps:4.0f} к/с'
        if runner.stage == ST_GAME and runner.fps and runner.fps < 15:
            extra += '  (мало! закрой лишнее)'
        if runner.error:
            extra += f'  ошибка: {runner.error[:40]}'
        if grid_win and show:
            grid_win.render(res, res.paused and not res.has_answer, extra)
        flush()
        if launcher:
            launcher.status(state, runner, res, overlay is not None)
        job = root.after(12 if drawn and getattr(res, "in_burst", False) else 40, tick)

    try:
        runner.start()
        job = root.after(40, tick)
        if launcher:
            if hasattr(launcher, 'apply_live'):
                launcher.apply_live = apply_display
                launcher.runner = lambda: runner
            launcher.stop_live = stop
            root.wait_variable(done_var)
        else:
            root.mainloop()
    except KeyboardInterrupt:
        state['explicit_stop'] = True
        console.print_line('\n  Ctrl+C — выхожу, мышь освобождена')
    finally:
        runner.stop()
        close_overlay()
        if launcher:
            if hasattr(launcher, 'apply_live'):
                launcher.apply_live = launcher.runner = None
            launcher.stop_live = None
            root.report_callback_exception = old_handler
            if job is not None:
                root.after_cancel(job)
            if grid_win is not None:
                grid_win.destroy()
        else:
            try:
                root.destroy()
            except tk.TclError:
                pass
    if failure:
        raise failure
    flush()
    mode = _after_game_mode(cfg)
    if mode != 'wait' and (_live_should_finish(cfg, runner)
                           or (runner.result and runner.result.finished)):
        return 'menu' if mode == 'menu' else 'exit'
    if state.get('explicit_stop'):
        return 'quit'
    return None


# ======================================================================
# Меню
# ======================================================================
def banner(cfg):
    capture.PREFERRED = cfg.get('capture', 'auto')
    st = _presence_text(cfg)
    mode_label = _display_mode_label(_display_mode(cfg))
    on = lambda b: f'{C_OK}вкл{C_R}' if b else f'{C_DIM}выкл{C_R}'
    lines = [f'Окно Dota 2: {st}',
             f'Захват: {capture.backend_name()}',
             f'Отображение: {mode_label}',
             f'Блокировка мыши: {on(cfg.get("lock_mouse", True))}']
    notice = _update_notice(cfg)
    if notice:
        line = console.update_line(notice)
        if line:
            lines.append(line)
    options = [
        ('1', 'Запустить трекер (фоновый режим)'),
        ('2', 'Блокировка мыши: вкл/выкл'),
        ('3', f'Отображение: {mode_label} (окно / поверх Dota / оба)'),
        ('0', 'Выход'),
    ]
    console.print_banner(__version__, lines, options)


def menu():
    cfg = cfgmod.load(BASE_DIR)
    while True:
        banner(cfg)
        ch = input(console.safe('  Выбор: ')).strip()
        try:
            if ch == '1':
                action = _run_live_until_stopped(cfg)
                if action == 'exit':
                    return
                if action in ('menu', 'quit'):
                    if action == 'menu':
                        continue
                    # Явный выход из живого режима (Esc в консоли/на схеме,
                    # Ctrl+C) — возвращаемся в меню без лишнего «Enter».
                    cfg = cfgmod.load(BASE_DIR)
                    continue
            elif ch == '2':
                cfg['lock_mouse'] = not cfg.get('lock_mouse', True)
                cfgmod.save(BASE_DIR, cfg)
                continue
            elif ch == '3':
                _cycle_display_mode(cfg)
                cfgmod.save(BASE_DIR, cfg)
                continue
            elif ch in ('0', 'q', 'й'):
                return
            else:
                continue
        except KeyboardInterrupt:
            console.print_line('\n  прервано')
        except Exception as e:
            import traceback
            traceback.print_exc()
            console.print_line(f'{C_BAD}Ошибка: {e}{C_R}')
        cfg = cfgmod.load(BASE_DIR)
        input(console.safe(f'\n  {C_DIM}Enter — назад в меню{C_R}'))


def main(argv=None):
    from . import ui
    ui.enable_dpi_awareness()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ['gui']:
        from .launcher import launch
        launch()
        return 0
    if argv[0:1] == ['review']:
        from .replays import launch as review
        review(argv[1] if len(argv)>1 else None)
        return 0
    cfg = cfgmod.load(BASE_DIR)
    _update_check_start(cfg)             # в самом начале после загрузки настроек
    capture.PREFERRED = cfg.get('capture', 'auto')
    if not argv:
        menu()
        return 0
    if argv[0] == 'live':
        try:
            _run_live_until_stopped(cfg)
        except KeyboardInterrupt:
            console.print_line('\n  Ctrl+C — выход')
        return 0
    console.print_line('Использование: python -m darkcarnival.main [live [--background]]')
    return 2


if __name__ == '__main__':
    sys.exit(main())
