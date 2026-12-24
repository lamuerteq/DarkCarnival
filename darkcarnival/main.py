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
from . import safe_ops
from . import updater
from .logging_setup import get_logger, setup_logging
from .config import (_after_game_mode, _cycle_display_mode, _display_mode,
                     _display_mode_label)
from .crate_tracker import CrateTracker
try:
    from .overlay import OverlayWindow
except Exception:                  # нет tkinter — оверлей недоступен, трекер работает
    OverlayWindow = None
from .session import (
    DROP as PH_DROP, SHUFFLE as PH_SHUFFLE, SETTLED as PH_SETTLED,
    OPENING as PH_OPENING,
)
from .trigger import IDLE as ST_IDLE, GAME as ST_GAME
from .vision import Grid
from .watcher import Watcher
from .constants import (
    CAPTURE_RETRY_S, F8_REPEAT_GUARD_S, FOCUS_FULL_CHECK_S, GRID_POS_FRAC_Y,
    GRID_POS_MARGIN_PX, GRID_POS_SIDE_MARGIN_PX, GRID_POS_TOP_PX,
    LIVE_ACTIVE_SLEEP_S, LIVE_EPS, LIVE_FPS_WINDOW_S, LIVE_IDLE_SLEEP_S,
    LIVE_INACTIVE_FPS, LIVE_INACTIVE_SLEEP_S, LIVE_JOIN_TIMEOUT_S,
    LIVE_RESUME_PAUSE_S, LOOP_HEARTBEAT_STALE_S, TRACKER_MIN_INTERVAL_S,
    VK_ESCAPE, VK_F8,
)

# ESP-трекер ящиков нужен только в фазах, где ящики реально есть на экране
# (в idle/armed/reveal их нет — не тратим ~13 мс на кадр вхолостую).
TRACKED_PHASES = frozenset({PH_DROP, PH_SHUFFLE, PH_SETTLED, PH_OPENING})
# TRACKER_MIN_INTERVAL_S, VK_F8, FOCUS_FULL_CHECK_S, CAPTURE_RETRY_S,
# LIVE_RESUME_PAUSE_S и тайминги live-петли — из constants.py.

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

logger = get_logger(__name__)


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
            print(console.safe(console.log_line(t, txt)), flush=True)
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
class LiveRunner:
    """Захват окна Dota + Watcher (фон: панель → таймер → Session) в потоке.
    UI только читает self.result."""

    def __init__(self, region, cfg, background=True, track_crates=False):
        self.region = region
        self.cfg = cfg
        self.cap = capture.ScreenCapture(region, fps=int(cfg.get('fps', 60)))
        l, t, w, h = region
        self.grid = Grid.from_config(cfg, w, h)
        self.watcher = Watcher(self.grid, cfg, simulate=False, background=background)
        from .inputlock import MouseLock
        self.inputlock = MouseLock(enabled=cfg.get('lock_mouse', True),
                                   max_lock_s=float(cfg.get('max_mouse_lock_s', 30)))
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

    @property
    def session(self):
        """Текущая сессия Watcher (Session)."""
        return self.watcher.session

    @property
    def stage(self):
        """Текущая стадия Watcher (IDLE | ARMED | GAME)."""
        return self.watcher.stage

    def start(self):
        """Запустить захват и поток декодера LiveRunner."""
        self.cap.start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_active(self, active):
        """Окно Dota 2 в фокусе? Нет — мышь свободна и кадры не анализируем."""
        active = bool(active)
        with self._mutex:
            if active == getattr(self, '_active', False):
                return
            if active:
                # кадры, снятые до возврата фокуса в Dota, не берём в работу
                self._active_since = time.perf_counter()
                self._active = True
                return
            # Всё под _mutex: цикл не успеет заблокировать мышь после снятия фокуса.
            self._active = False
            self.fps = 0.0
            self._lock_requested = False
            if self.watcher.stage == ST_GAME and not self.session.finished:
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
                self.session.pause('не удалось заблокировать мышь; проверь права запуска')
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
        if t - last_t >= TRACKER_MIN_INTERVAL_S - LIVE_EPS:
            try:
                tracker.steady_hint = self._tracker_steady()
            except Exception:
                pass
            self.tracker_state = tracker.update(frame)
            self._last_tracker_t = t

    def _loop(self):
        last = -1
        times = []
        try:
            game_fps = int(self.cfg.get('fps', 60))
            while not self._stop.is_set():
                if not getattr(self, '_active', True):
                    # Dota не в фокусе: ничего не разбираем, захват почти спит
                    self.cap.fps = LIVE_INACTIVE_FPS
                    time.sleep(LIVE_INACTIVE_SLEEP_S)
                    continue
                # в простое захват почти не нужен: 4 к/с, панель найдена — до 60
                # (ловим короткий TITLE), игра — полный
                self.cap.fps = self.watcher.wants_fps(game_fps)
                frame, seq, ts = self.cap.latest_with_seq()
                if (frame is None or seq == last
                        or ts < getattr(self, '_active_since', 0.0)):
                    # В ARMED новый кадр (60 к/с ≈ 16.7 мс) ждём без 20-мс сна:
                    # иначе короткий TITLE в 2 кадра проскакивает между выборками.
                    time.sleep(LIVE_IDLE_SLEEP_S if self.watcher.stage == ST_IDLE else LIVE_ACTIVE_SLEEP_S)
                    continue
                last = seq
                if self._t0 is None:
                    self._t0 = ts
                if frame.shape[1] != self.grid.w or frame.shape[0] != self.grid.h:
                    raise RuntimeError(f'кадр {frame.shape[1]}x{frame.shape[0]} не совпадает с окном')
                frame_t = ts - self._t0
                with self._mutex:
                    self._sync_lock()
                    self.result = self.watcher.update(frame, frame_t)
                    self._update_tracker(frame, frame_t)
                    self._apply_lock()
                # Только по реально обработанному кадру: если захват завис,
                # tick перестанет слать heartbeat и watchdog освободит мышь.
                self._loop_heartbeat = time.monotonic()
                now = time.perf_counter()
                times.append(now)
                while times and now - times[0] > LIVE_FPS_WINDOW_S:
                    times.pop(0)
                self.fps = float(len(times))
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'
            logger.error('live loop error: %s', self.error, exc_info=True)
            with self._mutex:
                self.session.pause('ошибка обработки')
            self._stop.set()
        finally:
            self.inputlock.close()
            # Декодер мог умереть от исключения (например, кадр не совпал с окном):
            # обязательно гасим поток захвата, иначе runner останется «зомби».
            # stop() у ScreenCapture идемпотентен и ждёт поток с таймаутом.
            try:
                cap = getattr(self, 'cap', None)
                if cap is not None:
                    cap.stop()
            except Exception:
                pass

    @property
    def paused(self):
        """True, если текущая сессия на паузе."""
        return self.session.paused

    def toggle_pause(self):
        """F8: переключить паузу сессии и снять блокировку мыши."""
        with self._mutex:
            # Не трогаем reason до _sync_lock: хук мог сам снять блокировку по F8,
            # и этот же нажим уже поставил сессию на паузу.
            if self.watcher.stage == ST_GAME:
                self._sync_lock()
                same_press = (self.session.paused and not self.session.mouse_locked
                              and time.monotonic() - self._f8_pause_at < F8_REPEAT_GUARD_S)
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
            if self._wall_session is not self.session:
                self._wall_session = self.session
                self._unlocked_wall = None
            if self.session._unlocked_at is not None and self._unlocked_wall is None:
                self._unlocked_wall = time.monotonic()
            if (self._unlocked_wall is not None and not self.session.finished and time.monotonic() - self._unlocked_wall
                    >= float(self.cfg.get('close_after_unlock_s', 60))):
                self.session._finish('таймер после разблокировки')
            if self.result is not None:
                self.result = self.watcher.result()
        finally:
            self._mutex.release()

    def stop(self):
        """Остановить поток декодера, освободить мышь и погасить захват."""
        self.inputlock.close()
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=LIVE_JOIN_TIMEOUT_S)
        self.cap.stop()


def _dota_window(cfg):
    """(hwnd, (left, top, w, h)) клиентской области Dota 2 или (None, None)."""
    info = safe_ops.safe_find_game_window(cfg.get('window_title', 'Dota 2'))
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
        presence = safe_ops.safe_game_presence(cfg.get('window_title', 'Dota 2'))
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
            print(f'{_startup_wait_line(presence)} (Ctrl+C — выход)', flush=True)
            logger.info('waiting for Dota 2 window: presence=%s', presence)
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


def _window_focus(hwnd, grid_win):
    """Dota в фокусе или фокус на нашей схеме (её тащат мышью)."""
    if hwnd is None:
        return False
    try:
        if safe_ops.safe_window_active(hwnd):
            return True
    except Exception:
        pass
    return _grid_focused(grid_win)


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


def _replace_capture(runner, region, cfg):
    """Пересоздать захват под новую область окна (даже пока Dota не в фокусе)."""
    old = getattr(runner, 'cap', None)
    if old is not None:
        try:
            old.stop()
        except Exception:
            pass
    runner.cap = capture.ScreenCapture(region, fps=int(cfg.get('fps', 60)))
    runner.cap.start()
    return runner.cap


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
        print(f'  {C_DIM}наблюдение прервалось — автоматически продолжаю ждать '
              f'следующую игру…{C_R}', flush=True)
        logger.info('live interrupted; auto-continuing to wait for next game')
        sleep(pause_s)


def run_live(cfg, background=True):
    """Живой фоновый режим: только окно Dota 2 и только когда оно в фокусе.

    Старт — по совокупности: панель «ИГРА В ЯЩИКИ» (проверенный заголовок)
    и смена таймера «САЙДШОУ N» с цифр на надпись. Пока Dota не в фокусе,
    кадры не анализируются, мышь свободна, схема скрыта.
    """
    import tkinter as tk
    from . import ui
    background = True                    # старт всегда по панели и таймеру
    _update_check_start(cfg)             # фоновая проверка обновлений, не блокирует
    logger.info('live start: version=%s display_mode=%s after_game=%s',
                __version__, _display_mode(cfg), _after_game_mode(cfg))
    notice_printed = False

    def show_update_notice():
        """Напечатать уведомление об обновлении один раз, когда оно готово."""
        nonlocal notice_printed
        if notice_printed:
            return False
        notice = _update_notice(cfg)
        if not notice:
            return False
        notice_printed = True
        line = console.update_line(notice)
        if line:
            print(line, flush=True)
        logger.info('update available: %s', notice)
        return True

    show_update_notice()
    mode = _display_mode(cfg)
    window_mode = mode in ('window', 'both')
    overlay_mode = mode in ('overlay', 'both')
    hwnd, region = _wait_for_dota_window(cfg)
    show_update_notice()
    l, t, w, h = region
    print(f'{C_OK}Окно Dota 2 найдено:{C_R} {w}x{h} в ({l},{t})')
    logger.info('Dota 2 window found: %dx%d at (%d,%d)', w, h, l, t)
    print(f'Захват: только окно Dota 2 ({capture.backend_name()}).  {C_A}F8{C_R} — разблокировать мышь и пауза,  '
          f'{C_A}Esc{C_R} / Ctrl+C — выход.')
    nb = cfg.get('bursts_per_game', 7)
    print('Фоновый режим: старт только когда видны панель «ИГРА В ЯЩИКИ» и фаза «САЙДШОУ N» без таймера; '
          'пока Dota не в фокусе, ничего не читаю. Окно консоли можно свернуть.')
    print(f'Мышь блокируется со старта до конца {nb}-й волны; затем авто-пауза. '
          + ('После игры — снова ожидание следующей (трекер не останавливается).'
             if _after_game_mode(cfg) == 'wait'
             else 'После игры — авто-закрытие.'))
    print('Ход игры:')
    root = tk.Tk()
    root.withdraw()
    active = safe_ops.safe_window_active(hwnd)
    runner = LiveRunner(region, cfg, background=True, track_crates=overlay_mode)
    runner.set_active(active)
    state = {'quit': False, 'explicit_stop': False, 'f8': False, 'region': region,
             'hwnd': hwnd, 'active': active,
             'running': True, 'last_check': time.monotonic(), 'shown': None,
             'overlay_shown': False,
             'missing_notified': False, 'missing_presence': None,
             'retry_at': 0.0, 'cap_err': None}
    stage_log = {'last': None}
    overlay = None

    def stop(*_):
        state['quit'] = True
        state['explicit_stop'] = True

    def save_pos(x, y):
        cfg['grid_x'], cfg['grid_y'] = int(x), int(y)
        try:
            disk = safe_ops.safe_load_config(BASE_DIR)
            disk['grid_x'], disk['grid_y'] = int(x), int(y)
            safe_ops.safe_save_config(BASE_DIR, disk)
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
        runner.stop()
        close_overlay()
        import traceback
        traceback.print_exception(exc, value, tb)
        root.destroy()

    root.report_callback_exception = callback_error

    try:
        grid_win = ui.GridWindow(root, on_close=stop, on_move=save_pos)
        if not window_mode:
            # режим 'overlay': схема не должна даже мелькнуть на экране
            grid_win.hide()
        if cfg.get('grid_x') is not None and cfg.get('grid_y') is not None:
            gx, gy = cfg['grid_x'], cfg['grid_y']
        else:
            # На второй монитор справа; иначе под полем ящиков.
            sw, _sh = capture.screen_size()
            gw, _gh = grid_win.size()
            if l + w + GRID_POS_MARGIN_PX + gw <= sw:
                gx, gy = l + w + GRID_POS_MARGIN_PX, t + GRID_POS_TOP_PX
            else:
                gx, gy = l + w - gw - GRID_POS_SIDE_MARGIN_PX, t + int(GRID_POS_FRAC_Y * h)
        grid_win.place(gx, gy)
        grid_win.win.bind('<Escape>', stop)
        if os.name == 'nt' and not grid_win.hidden_from_capture:
            print(f'{C_BAD}Windows не исключил схему из захвата — перенеси её за пределы поля ящиков.{C_R}')
        if overlay_mode:
            ov = None
            try:
                if OverlayWindow is None:
                    raise RuntimeError('модуль tkinter недоступен')
                ov = OverlayWindow(root)
                ov.place_region(region)
                ov.hide()
                if os.name == 'nt' and not getattr(ov, 'hidden_from_capture', False):
                    print(f'{C_BAD}Windows не исключил ESP-оверлей из захвата — маркеры могут попасть в кадр.{C_R}')
                overlay = ov
            except Exception as e:
                if ov is not None:
                    try:
                        ov.destroy()
                    except Exception:
                        pass
                overlay = None
                print(f'{C_BAD}ESP-оверлей недоступен: {e}{C_R} — продолжаю без него.', flush=True)
                logger.warning('ESP overlay unavailable: %s', e)
        flush = _log_printer(runner.watcher)
    except BaseException:
        close_overlay()
        runner.stop()
        root.destroy()
        raise

    def tick():
        # Both the UI and decoding loop must be responsive. A still-running UI
        # must not mask a stalled decoder from the hook's independent watchdog.
        nonlocal runner, flush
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
                    print(f'  {C_DIM}{_missing_wait_text(presence)}{C_R}', flush=True)
                    logger.debug('Dota 2 window missing: presence=%s', presence)
            else:
                state['missing_notified'] = False
                state['missing_presence'] = None
                active_hint = _window_focus(win_hwnd, grid_win)
                if not state['running']:
                    if _can_start_runner(state, now):
                        runner = LiveRunner(reg, cfg, background=True, track_crates=overlay_mode)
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
                elif reg[2:] != state['region'][2:]:
                    # Размер окна изменился — пересоздаём сетку/сессию и захват.
                    _drop_runner(state, runner)
                    runner = LiveRunner(reg, cfg, background=True, track_crates=overlay_mode)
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
                    print(f'  {C_DIM}размер окна Dota изменился — наблюдение запущено заново{C_R}', flush=True)
                else:
                    if reg != state['region']:
                        # окно сдвинули при том же размере: сетка та же,
                        # захват — по новым координатам (даже пока Dota не в фокусе)
                        _replace_capture(runner, reg, cfg)
                        state['region'] = reg
                        state['cap_err'] = None
                        if overlay is not None:
                            overlay.place_region(reg)
                    if win_hwnd != state['hwnd']:
                        state['hwnd'] = win_hwnd

        if state['running'] and _runner_dead(runner):
            err = (getattr(runner, 'error', None)
                   or getattr(runner.cap, 'error', None)
                   or 'поток захвата остановлен')
            if err != state.get('cap_err'):
                state['cap_err'] = err
                print(f'  {C_DIM}захват остановлен: {err}{C_R}', flush=True)
                logger.warning('capture stopped: %s', err)
            _drop_runner(state, runner, now=now, retry=True)
        elif state['running']:
            # Фокус проверяем на КАЖДОМ тике (~40 мс), а не раз в 200 мс:
            # Alt+Tab сразу ставит на паузу, отпускает мышь и прячет схему.
            active_now = _window_focus(state['hwnd'], grid_win)
            transition = _update_active(state, runner, active_now)
            if transition == 'gained':
                print(f'  {C_DIM}Dota 2 в фокусе — наблюдаю{C_R}', flush=True)
                logger.debug('Dota 2 focus gained')
            elif transition == 'lost':
                print(f'  {C_DIM}Dota 2 не в фокусе — наблюдение приостановлено{C_R}', flush=True)
                logger.debug('Dota 2 focus lost')

        if state['running']:
            if time.monotonic() - runner._loop_heartbeat < LOOP_HEARTBEAT_STALE_S:
                runner.inputlock.heartbeat()
            runner.maintenance()
            # Конец очередной игры в wait — не повод выходить: watcher уже
            # сбросил сессию в ожидание. Завершаем только при after_game
            # exit/menu либо по явному Esc вне окна Dota (консоль/схема).
            done = _live_should_finish(cfg, runner)
            esc = bool(_key_down(VK_ESCAPE)) and _esc_quits_live(state['active'], grid_win)
            if done or esc:
                state['quit'] = True
                if not done:
                    state['explicit_stop'] = True
        elif bool(_key_down(VK_ESCAPE)) and _esc_quits_live(state['active'], grid_win):
            state['quit'] = True
            state['explicit_stop'] = True

        if state['quit']:
            if state['running']:
                runner.stop()
            close_overlay()
            if grid_win:
                grid_win.destroy()
            root.destroy()
            return

        if state['running']:
            edge, state['f8'] = _f8_edge(state['active'], True, _key_down(VK_F8), state['f8'])
            if edge:
                runner.toggle_pause()
        else:
            state['f8'] = False

        cerr = runner.cap.error if state['running'] else None
        if cerr and cerr != state.get('cap_err'):
            state['cap_err'] = cerr
            print(f'  {C_DIM}захват: {cerr}{C_R}')
            logger.warning('capture: %s', cerr)
        res = runner.result if state['running'] else None
        stage_now = runner.stage if state['running'] else None
        if stage_now != stage_log['last']:
            logger.debug('stage: %r -> %r (active=%s)',
                         stage_log['last'], stage_now, state.get('active'))
            stage_log['last'] = stage_now
        # в фоне схема спрятана, пока мини-игры нет; вне фокуса Dota — тоже скрыта;
        # в режиме 'overlay' схема не показывается никогда
        show = window_mode and _grid_visible(state['active'], runner.stage, res)
        if grid_win and show != state['shown']:
            state['shown'] = show
            grid_win.show() if show else grid_win.hide()
        if overlay is not None:
            drawn = False
            if (state['running'] and state['active'] and runner.stage == ST_GAME
                    and res is not None):
                drawn = bool(overlay.render(res, getattr(runner, 'tracker_state', None),
                                            paused=runner.paused))
            if drawn:
                if not state['overlay_shown']:
                    overlay.show()
                    state['overlay_shown'] = True
            elif state['overlay_shown']:
                overlay.hide()
                state['overlay_shown'] = False
        extra = f'обработка {runner.fps:4.0f} к/с'
        if runner.stage == ST_GAME and runner.fps and runner.fps < 15:
            extra += '  (мало! закрой лишнее)'
        if runner.error:
            extra += f'  ошибка: {runner.error[:40]}'
        if grid_win and show:
            grid_win.render(res, runner.paused, extra)
        flush()
        root.after(40, tick)

    try:
        runner.start()
        root.after(40, tick)
        root.mainloop()
    except KeyboardInterrupt:
        state['explicit_stop'] = True
        print('\n  Ctrl+C — выхожу, мышь освобождена')
    finally:
        runner.stop()
        close_overlay()
        try:
            root.destroy()
        except tk.TclError:
            pass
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
    """Напечатать баннер меню с состоянием окна, захвата и настроек."""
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
    """Интерактивное консольное меню (пункты 1/2/3/0)."""
    cfg = safe_ops.safe_load_config(BASE_DIR)
    while True:
        banner(cfg)
        ch = input('  Выбор: ').strip()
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
                    cfg = safe_ops.safe_load_config(BASE_DIR)
                    continue
            elif ch == '2':
                cfg['lock_mouse'] = not cfg.get('lock_mouse', True)
                safe_ops.safe_save_config(BASE_DIR, cfg)
                continue
            elif ch == '3':
                _cycle_display_mode(cfg)
                safe_ops.safe_save_config(BASE_DIR, cfg)
                continue
            elif ch in ('0', 'q', 'й'):
                return
            else:
                continue
        except KeyboardInterrupt:
            print('\n  прервано')
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f'{C_BAD}Ошибка: {e}{C_R}')
        cfg = safe_ops.safe_load_config(BASE_DIR)
        input(f'\n  {C_DIM}Enter — назад в меню{C_R}')


def main(argv=None):
    """Точка входа: меню без аргументов или `live` для фонового режима."""
    try:
        setup_logging()
    except Exception:
        pass
    from . import ui
    ui.enable_dpi_awareness()
    argv = list(sys.argv[1:] if argv is None else argv)
    logger.info('app start: version=%s argv=%s', __version__, argv)
    cfg = safe_ops.safe_load_config(BASE_DIR)
    _update_check_start(cfg)             # в самом начале после загрузки настроек
    capture.PREFERRED = cfg.get('capture', 'auto')
    if not argv:
        menu()
        return 0
    if argv[0] == 'live':
        try:
            _run_live_until_stopped(cfg)
        except KeyboardInterrupt:
            print('\n  Ctrl+C — выход')
        return 0
    print('Использование: python -m darkcarnival.main [live [--background]]')
    return 2


if __name__ == '__main__':
    sys.exit(main())
