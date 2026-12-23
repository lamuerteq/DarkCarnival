"""Headless-проверка живого фонового режима (Linux + Xvfb).

Захват экрана подменён «экраном» из записей в реальном времени; всё остальное —
настоящий run_live: Watcher (панель → таймер → игра), схема, лог, блокировка
(на Linux — заглушка). Плейлист: пауза без мини-игры → запись 1 → пауза → запись 2.
Фокус окна Dota подменён: старт «не в фокусе», затем фокус возвращается; в паузе
между играми фокус снова теряется (alt-tab) и возвращается.

    xvfb-run -a python tools/fake_live.py "<видео1>" "<видео2>"

Проверяет: idle → armed → игра → снова ожидание, дважды; вне фокуса кадры не
разбираются, старта и блокировки нет; после возврата фокуса разбор продолжается;
схема спрятана в ожидании и показана в игре; в отрезках без мини-игры старта нет.
"""
import os, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
from darkcarnaval import capture, main as m, config as cfgmod, ui

VIDEOS = sys.argv[1:] or []
GAP_S = 4.0
FOCUS_DELAY_S = 1.0     # старт «не в фокусе» → возврат фокуса
BLUR_S = 1.2            # потеря фокуса (alt-tab) в паузе между играми
FOCUS = {'active': False, 'initial_at': None, 'lost_at': None, 'resumed_at': None}


def blur_then_focus():
    """В паузе после первой игры теряем фокус (alt-tab), затем возвращаем."""
    deadline = time.monotonic() + 2.0
    idle = False
    while time.monotonic() < deadline:
        if RUNNERS and RUNNERS[0].watcher.games >= 1 and RUNNERS[0].watcher.stage == 'idle':
            idle = True
            break
        time.sleep(0.05)
    if not idle:                    # не успели — не ломаем плейлист, проверка фокуса упадёт
        return
    FOCUS['active'] = False
    FOCUS['lost_at'] = time.perf_counter()
    MARKS.append((FOCUS['lost_at'], 'фокус потерян (alt-tab)'))
    time.sleep(BLUR_S)
    FOCUS['active'] = True
    FOCUS['resumed_at'] = time.perf_counter()
    MARKS.append((FOCUS['resumed_at'], 'фокус возвращён'))


def no_game_frame(src):
    f = src.copy()
    f[40:260, 0:280] = cv2.GaussianBlur(f[40:260, 0:280], (41, 41), 0)   # нет панели
    f[0:44, 656:784] = 25                                                # нет таблички
    return f


class FakeCap:
    done = threading.Event()

    def __init__(self, region, fps=60):
        self.region = region; self._f = None; self._seq = 0; self._ts = 0.0; self.fps = fps
        self._stop = threading.Event(); self.error = None; self.backend = 'video'

    def start(self):
        def regain_focus():
            time.sleep(FOCUS_DELAY_S)
            FOCUS['active'] = True
            FOCUS['initial_at'] = time.perf_counter()
            MARKS.append((FOCUS['initial_at'], 'фокус Dota (старт)'))
        threading.Thread(target=regain_focus, daemon=True).start()

        def play_frames(gen, fps=60.0):
            t0 = time.perf_counter(); i = 0
            for f in gen:
                if self._stop.is_set():
                    return
                i += 1
                lag = t0 + i / fps - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)
                self._f, self._ts = f, time.perf_counter(); self._seq += 1

        def video(path):
            cap = cv2.VideoCapture(path)
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                yield f

        def still(f, sec):
            for _ in range(int(sec * 60)):
                yield f

        def loop():
            first = next(video(VIDEOS[0]))
            play_frames(still(no_game_frame(first), GAP_S))
            for i, p in enumerate(VIDEOS):
                MARKS.append((time.perf_counter(), 'video ' + os.path.basename(p)))
                holder = []

                def keep(gen):
                    for f in gen:
                        holder[:] = [f]
                        yield f
                play_frames(keep(video(p)))
                if self._stop.is_set():
                    return
                last = holder[0]
                MARKS.append((time.perf_counter(), 'gap'))
                if i == 0:
                    threading.Thread(target=blur_then_focus, daemon=True).start()
                play_frames(still(no_game_frame(last), GAP_S))
            FakeCap.done.set()
        threading.Thread(target=loop, daemon=True).start(); return self

    def latest_with_seq(self):
        return (self._f, self._seq, self._ts) if self._f is not None else (None, -1, 0.0)

    def stop(self): self._stop.set()


MARKS = []
RUNNERS = []
SHOWS = []
capture.ScreenCapture = FakeCap
capture.find_game_window = lambda title='': (1, 0, 0, 1440, 810)
capture.window_active = lambda hwnd: FOCUS['active']
capture.screen_size = lambda: (2100, 1000)
m._grid_focused = lambda win: False
_orig_init = m.LiveRunner.__init__


def _init(self, *a, **k):
    _orig_init(self, *a, **k)
    RUNNERS.append(self)


m.LiveRunner.__init__ = _init
_show, _hide = ui.GridWindow.show, ui.GridWindow.hide
ui.GridWindow.show = lambda self: (SHOWS.append((time.perf_counter(), 'show')), _show(self))[1]
ui.GridWindow.hide = lambda self: (SHOWS.append((time.perf_counter(), 'hide')), _hide(self))[1]
_key = m._key_down
done_at = {}


def key(vk):                       # Esc через 2 с после конца плейлиста
    if vk == 0x1b and FakeCap.done.is_set():
        done_at.setdefault('t', time.perf_counter())
        return time.perf_counter() - done_at['t'] > 2.0
    return False


m._key_down = key
watchdog = threading.Timer(400, lambda: os._exit(2)); watchdog.daemon = True; watchdog.start()
cfg = cfgmod.default_config()
# Headless Xvfb: проверяем схему/фокус, без ESP-оверлея и crate_tracker.
cfg['display_mode'] = 'window'
t_start = time.perf_counter()
FPS = []
SAMPLES = []                        # (t, focus, runner_active, stage, fps, watcher_t, len(log))


def sample_fps():
    while not FakeCap.done.is_set():
        time.sleep(0.1)
        if RUNNERS:
            r = RUNNERS[0]
            if r.stage == 'game' and FOCUS['active']:
                FPS.append(r.fps)
            SAMPLES.append((time.perf_counter(), FOCUS['active'], r._active, r.stage,
                            r.fps, r.watcher.t, len(r.watcher.log)))


threading.Thread(target=sample_fps, daemon=True).start()
m.run_live(cfg, background=True)
watchdog.cancel()
w = RUNNERS[0].watcher
starts = [t for t, txt in w.log if txt.startswith('СТАРТ')]
ends = [t for t, txt in w.log if 'игра окончена' in txt]
locks = [t for t, txt in w.log if 'мышь заблокирована' in txt]
unlocks = [t for t, txt in w.log if 'мышь разблокирована' in txt]
print('\n=== ИТОГ fake_live ===')
t0 = RUNNERS[0]._t0 or t_start
for t, what in MARKS:
    print(f'  [{t - t0:7.2f}s] плейлист: {what}')
print('  показы/скрытия схемы:', [(round(t - t0, 1), s) for t, s in SHOWS])
print('  игр завершено:', w.games, ' стартов:', [round(x, 2) for x in starts], ' конец игр:', [round(x, 2) for x in ends])
print('  обработка в игре, к/с: медиана', np.median(FPS) if FPS else '-', ' минимум', min(FPS) if FPS else '-')
print('  блокировки:', [round(x, 2) for x in locks], ' разблокировки:', [round(x, 2) for x in unlocks])
# Вне фокуса: старт — до возврата фокуса; alt-tab — после возврата в IDLE,
# с запасом 0.3 с на применение set_active в tick.
initial = [s for s in SAMPLES if FOCUS['initial_at'] is not None and s[0] < FOCUS['initial_at']]
mid = [s for s in SAMPLES if FOCUS['lost_at'] is not None and FOCUS['resumed_at'] is not None
       and FOCUS['lost_at'] + 0.3 <= s[0] <= FOCUS['resumed_at'] and not s[1] and not s[2]]
focus_ok = (FOCUS['initial_at'] is not None and FOCUS['resumed_at'] is not None
            and RUNNERS[0]._t0 is not None and RUNNERS[0]._t0 >= FOCUS['initial_at']
            and bool(initial) and all(s[3] == 'idle' and s[4] == 0.0 and s[5] == 0.0 and s[6] == 0
                                      for s in initial)
            and bool(mid) and all(s[3] == 'idle' and s[4] == 0.0 for s in mid)
            and len({(s[5], s[6]) for s in mid}) == 1)
print('  вне фокуса: старт', len(initial), 'проб, alt-tab', len(mid), 'проб; фокус ок:',
      focus_ok, '; первый кадр разобран после возврата фокуса:',
      RUNNERS[0]._t0 is not None and FOCUS['initial_at'] is not None and RUNNERS[0]._t0 >= FOCUS['initial_at'])
ok = (w.games == 2 and len(starts) == 2 and len(locks) == 2 and len(unlocks) == 2
      and [s for _, s in SHOWS][:1] == ['hide'] and 'show' in [s for _, s in SHOWS]
      and not RUNNERS[0].session.mouse_locked and focus_ok)
print('FAKE_LIVE_BACKGROUND_OK' if ok else 'FAKE_LIVE_BACKGROUND_FAILED', flush=True)
sys.exit(0 if ok else 1)
