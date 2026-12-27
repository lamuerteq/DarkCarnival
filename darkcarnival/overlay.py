"""ESP-оверлей поверх клиентской области Dota 2 (оконный/безрамочный режим).

Отдельное от схемы GridWindow окно: прозрачный фон по цветовому ключу, клики
проходят сквозь окно в игру, окно не забирает фокус, всегда поверх игры и
исключено из захвата экрана (WDA_EXCLUDEFROMCAPTURE). Маркеры рисуются только
у видимых ящиков, координаты которых сообщает crate_tracker (duck typing, без
жёсткого импорта).

Использование:
    ov = OverlayWindow(root)
    ov.place_region((left, top, width, height))   # клиентская область игры
    ov.show()
    ov.render(res, tracker_state, paused=False)
    ov.hide() / ov.destroy()

Ограничение: в эксклюзивном полноэкранном режиме окно не видно — Dota 2 должна
работать в оконном/безрамочном (borderless windowed) режиме.
"""
from __future__ import annotations

import ctypes
import math
import sys
import time
import tkinter as tk
from . import visual

IS_WIN = sys.platform.startswith('win')

# --- палитра / ключ прозрачности --------------------------------------------
KEY = '#010203'           # цвет-ключ прозрачности; им нельзя рисовать
CRATE_COLOR = '#8f5cff'   # фиолетовый контур обычного (скрытого) ящика
OPENED_COLOR = '#5d4a78'  # приглушённый открытый ящик
HEART_COLOR = '#ff4d6d'   # сердце
BIG_COLOR = '#f5c542'     # большой мешок «500»
MUTED = '#9a86b8'         # подсказки / пауза
BADGE_DARK = '#140b1f'    # обводка значков
PILL_BG = '#1c1029'       # тёмная плашка под значением лута
WARN_BG = '#3b2a10'       # фон значка «?»
BADGE_WHITE = '#ffffff'
BADGE_INK = '#2a1600'

HEART = 'heart'           # совпадает с vision.HEART
BIG = 'big'               # совпадает с vision.BIG
REVEAL = 'reveal'         # совпадает с session.REVEAL
LIVE_PHASES = ('shuffle', 'settled', 'opening')
ICON_OF_KIND = {
    'heart': 'heart', 'big': 'bag', 'crate': 'crate', 'opened': 'opened',
}
LOW_CONF = 0.6
CONF_HIGH = 0.80          # >= 0.80 — зелёная уверенность
CONF_GREEN = '#5fe3a1'
CONF_GOLD = '#f5c542'
CONF_RED = '#ff4d6d'
CONF_TRACK = '#2a1b40'    # фон полоски уверенности под ящиком
CONF_BAR_H = 4.0          # толщина полоски уверенности, px
CONF_BAR_GAP = 3.0        # отступ полоски вниз от рамки ящика, px
DEFAULT_SIDE = 30.0
MIN_HALF = 12.0
HALF_SCALE = 0.85
GLOW_PAD = 5
PILL_H = 24.0
PILL_GAP = 3.0
PILL_MIN_W = 24.0
TOP_CONTENT_FONT = 12
BOTTOM_CONTENT_FONT = 10
TOPMOST_INTERVAL = 0.5   # как часто переподнимать окно поверх игры, сек
_CACHE_UNCACHED = object()   # кэш отрисовки ещё не инициализирован (__new__ в тестах)
FONT = 'Segoe UI'

# --- Win32-константы ----------------------------------------------------------
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
GWL_EXSTYLE = -20
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_KEEP = SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE
SWP_SHOWWINDOW = 0x0040
WDA_EXCLUDEFROMCAPTURE = 0x11

# Win32-функции настраиваются один раз с явными argtypes/restype (64-бит safe).
_W32 = None
if IS_WIN:
    try:
        from ctypes import wintypes

        _user32 = ctypes.WinDLL('user32', use_last_error=True)

        _get_parent = _user32.GetParent
        _get_parent.argtypes = [wintypes.HWND]
        _get_parent.restype = wintypes.HWND

        _set_window_pos = _user32.SetWindowPos
        _set_window_pos.argtypes = [
            wintypes.HWND, wintypes.HWND,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.UINT,
        ]
        _set_window_pos.restype = wintypes.BOOL

        _get_long = getattr(_user32, 'GetWindowLongPtrW', None) or _user32.GetWindowLongW
        _get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        _get_long.restype = ctypes.c_ssize_t

        _set_long = getattr(_user32, 'SetWindowLongPtrW', None) or _user32.SetWindowLongW
        _set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        _set_long.restype = ctypes.c_ssize_t

        _set_affinity = _user32.SetWindowDisplayAffinity
        _set_affinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        _set_affinity.restype = wintypes.BOOL

        _W32 = True
    except Exception:
        _W32 = None


# --- Win32-обёртки (все безопасны на не-Windows и при ошибках) ---------------
def _ex_style_flags(base=0):
    """Расширенные стили окна: layered + click-through + no-activate + toolwindow."""
    return int(base) | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW


def _hwnd_of(win):
    """HWND верхнего уровня для Tk-окна (или None)."""
    if not _W32:
        return None
    try:
        wid = int(win.winfo_id())
        parent = _get_parent(wid)
        return int(parent) if parent else wid
    except Exception:
        return None


def _apply_ex_style(hwnd, flags=None):
    """Добавить расширенные стили и вернуть итоговый ex-style (0 при ошибке)."""
    if not _W32 or not hwnd:
        return 0
    try:
        old = int(_get_long(hwnd, GWL_EXSTYLE))
        new = old | (_ex_style_flags() if flags is None else flags)
        if new != old:
            _set_long(hwnd, GWL_EXSTYLE, new)
        return int(_get_long(hwnd, GWL_EXSTYLE))
    except Exception:
        return 0


def _exclude_from_capture(hwnd):
    """Исключить окно из захвата экрана; True при успехе."""
    if not _W32 or not hwnd:
        return False
    try:
        if _set_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            return True
    except Exception:
        pass
    # WDA_MONITOR would replace the entire field with black pixels.
    return False


def _set_pos(hwnd, left, top, width, height, flags, insert_after=HWND_TOPMOST):
    """SetWindowPos с 64-битным HWND; False при ошибке."""
    if not _W32 or not hwnd:
        return False
    try:
        return bool(_set_window_pos(
            hwnd, ctypes.c_void_p(insert_after),
            int(left), int(top), int(width), int(height), int(flags),
        ))
    except Exception:
        return False


def _show_no_activate(hwnd, region=None):
    """Map the wrapper in one operation; Tk state('normal') can take focus."""
    if region is None:
        return _set_pos(hwnd, 0, 0, 0, 0, SWP_KEEP | SWP_SHOWWINDOW)
    return _set_pos(hwnd, *region, SWP_NOACTIVATE | SWP_SHOWWINDOW)


# --- чистые помощники (тестируются без Tk) -----------------------------------
def _clamp_conf(conf):
    """Уверенность как float 0..1; None для отсутствующего/битого значения."""
    if conf is None:
        return None
    try:
        v = float(conf)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return min(1.0, max(0.0, v))


def conf_color(conf):
    """Цвет индикатора уверенности: зелёный >= 0.80, золотой >= 0.60, иначе красный."""
    c = _clamp_conf(conf)
    if c is None:
        return MUTED
    if c >= CONF_HIGH:
        return CONF_GREEN
    if c >= LOW_CONF:
        return CONF_GOLD
    return CONF_RED


def conf_text(conf):
    """Уверенность в процентах: 0.94 -> '94%'; для некорректного значения '?'."""
    c = _clamp_conf(conf)
    if c is None:
        return '?'
    return f'{int(round(c * 100))}%'


def conf_key(conf):
    """Ключ кэша для уверенности: реагирует на смену процента или цвета."""
    c = _clamp_conf(conf)
    if c is None:
        return None
    return (round(c, 2), conf_color(c))


def _view(res):
    """Повторяет ui.view(res): (labels, picks, mode)."""
    if getattr(res, 'phase', None) == REVEAL:
        preview = getattr(res, 'preview', None)
        return (list(preview) if preview is not None else []), [], 'reveal'
    if getattr(res, 'has_answer', False):
        labels = getattr(res, 'labels', None)
        picks = getattr(res, 'picks', None)
        return (
            list(labels) if labels is not None else [],
            list(picks) if picks is not None else [],
            'answer',
        )
    return [], [], 'hidden'


def marker_specs(res, tracker_state, marker_mode='all'):
    """Спеки маркеров для видимых ящиков (чистая функция, без Tk).

    Каждый элемент — dict: slot, x, y, half, color, width, text, pick,
    low_conf, opened, kind, icon, conf. Содержимое (heart/big) показывается по
    res.labels уже во время shuffle (даже при has_answer=False), а также в
    settled/opening; в reveal используется res.preview (уверенность там не
    применяется, conf=1.0); в idle с ответом — res.labels. conf — уверенность
    0..1 (default 1.0), имеет смысл только у heart/big не в reveal/opened.
    Слоты, которых нет в tracker_state.points, опускаются; при пустом
    res/трекере/points/count<1 возвращается [].
    """
    if res is None or tracker_state is None or getattr(res, 'incomplete', False):
        return []
    points = getattr(tracker_state, 'points', None)
    if not points:
        return []
    count = getattr(tracker_state, 'count', None)
    if count is not None:
        try:
            if int(count) < 1:
                return []
        except (TypeError, ValueError):
            pass
    sides = getattr(tracker_state, 'sides', None) or {}

    phase = getattr(res, 'phase', None)
    has_answer = bool(getattr(res, 'has_answer', False))
    if phase == REVEAL:
        preview = getattr(res, 'preview', None)
        labels = list(preview) if preview is not None else []
        mode = 'reveal'
    elif phase in LIVE_PHASES or (phase == 'drop' and marker_mode != 'all'):
        labels = list(getattr(res, 'labels', None) or [])
        mode = 'live'
    elif has_answer:
        labels = list(getattr(res, 'labels', None) or [])
        mode = 'answer'
    else:
        labels = []
        mode = 'hidden'

    picks_raw = getattr(res, 'picks', None) or ()
    try:
        picks = list(picks_raw) if (mode in ('live', 'answer') and has_answer) else []
    except TypeError:
        picks = []
    opened_enabled = mode in ('live', 'answer') and (has_answer or phase == 'opening')
    opened = set()
    if opened_enabled:
        try:
            opened = set(getattr(res, 'opened', None) or ())
        except TypeError:
            opened = set()
    conf = getattr(res, 'conf', None) or []
    if not isinstance(conf, (list, tuple)):
        try:
            conf = list(conf)
        except TypeError:
            conf = []
    pick_of = {}
    if picks:
        for i, p in enumerate(picks):
            pick_of.setdefault(p, i + 1)

    try:
        keys = sorted(points)
    except TypeError:
        keys = list(points)

    specs = []
    for raw_k in keys:
        try:
            k = int(raw_k)
        except (TypeError, ValueError):
            continue
        pt = points[raw_k]
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        try:
            side = float(sides.get(k, sides.get(raw_k, DEFAULT_SIDE)))
        except (TypeError, ValueError):
            side = DEFAULT_SIDE
        half = max(MIN_HALF, HALF_SCALE * side)
        lab = labels[k] if 0 <= k < len(labels) else None

        is_opened = bool(opened_enabled and k in opened)
        color, width, text, kind = CRATE_COLOR, 2, '', 'crate'
        pick = None
        if mode in ('live', 'answer') and not is_opened:
            pick = pick_of.get(k)
        if is_opened:
            color, width, text, kind = OPENED_COLOR, 2, '', 'opened'
            pick = None
        elif mode in ('live', 'answer', 'reveal') and lab == HEART:
            color, width, text, kind = HEART_COLOR, 3, '♥', 'heart'
        elif mode in ('live', 'answer', 'reveal') and lab == BIG:
            color, width, text, kind = BIG_COLOR, 3, '500', 'big'

        low_conf = False
        conf_val = 1.0
        if (mode in ('live', 'answer') and not is_opened
                and lab in (HEART, BIG) and 0 <= k < len(conf)):
            c = _clamp_conf(conf[k])
            if c is not None:
                conf_val = c
                low_conf = c < LOW_CONF

        if marker_mode == 'bags' and kind != 'big':
            continue
        if marker_mode == 'heart' and kind != 'heart':
            continue
        if marker_mode == 'loot' and kind not in ('heart', 'big'):
            continue
        if marker_mode == 'heart' or (marker_mode in ('loot', 'bags') and kind != 'big'):
            pick = None
        specs.append({
            'slot': k, 'x': x, 'y': y, 'half': half,
            'color': color, 'width': width, 'text': text,
            'pick': pick, 'low_conf': low_conf, 'opened': is_opened,
            'kind': kind, 'icon': ICON_OF_KIND[kind], 'conf': conf_val,
        })
    return specs


def colors_for(cfg):
    import re
    palette = visual.palette(cfg)
    colors = {HEART_COLOR: palette.get(visual.RED,'#ff527d'), BIG_COLOR: palette.get(visual.GOLD,'#ffd276'),
              CRATE_COLOR: '#867c92', BADGE_DARK: '#101118', PILL_BG: '#191b25', CONF_TRACK: '#403645'}
    for key, role in (('heart_color',HEART_COLOR),('bag_color',BIG_COLOR)):
        value = cfg.get(key)
        if isinstance(value,str) and re.fullmatch(r'#[0-9a-fA-F]{6}',value) and value.casefold()!=KEY:
            colors[role] = value
    return colors


def ui_scale(cfg):
    return {'compact':.82,'large':1.18}.get(cfg.get('ui_scale'),1.)


def _brackets(cv, x, y, half, color, width, kind, dash=()):
    arm = max(6, half * .52)
    for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        bx, by = x + dx * half, y + dy * half
        coords = (bx - dx * arm, by, bx, by, bx, by - dy * arm)
        tags = ('corner', kind, 'box') if dx == dy == -1 else ('corner', kind)
        cv.create_line(*coords, fill=BADGE_DARK, width=width + 2, joinstyle='miter', tags=('shadow',))
        cv.create_line(*coords, fill=color, width=width, joinstyle='miter', dash=dash, tags=tags)


def _pill_position(x, y, half, width, viewport, placed):
    w, h = viewport
    cx = max(width/2 + 2, min(x, w - width/2 - 2))
    cy = max(PILL_H/2 + 1, min(h - PILL_H/2 - 1, y - half - PILL_GAP - PILL_H/2))
    for step in range(6):
        delta = half + PILL_GAP + PILL_H/2 + step * (PILL_H + 3)
        for candidate in (y - delta, y + delta + CONF_BAR_H):
            if not PILL_H/2 + 1 <= candidate <= h - PILL_H/2 - 1:
                continue
            if all(abs(candidate - py) >= PILL_H + 2 or abs(cx - px) >= (width + pw)/2 + 2
                   for px, py, pw in placed):
                return cx, candidate
    return cx, cy


def draw_markers(cv, specs, *, viewport=None, pulse=0, flash=0, scale=1., crown=False):
    """Нарисовать маркеры на tk.Canvas (или совместимом объекте).

    Возвращает число нарисованных рамок. Цвет-ключ KEY не используется.
    Для heart/big поверх рамки рисуется контрастная тёмная плашка с крупным
    символом «♥» / «500», чтобы содержимое читалось на любом фоне игры.
    """
    drawn = 0
    placed = []
    for s in specs or ():
        if hasattr(cv, 'slot'):
            cv.slot = s.get('slot')
        try:
            x = float(s['x'])
            y = float(s['y'])
            half = max(1.0, float(s.get('half', MIN_HALF)))
        except (KeyError, TypeError, ValueError):
            continue
        color = str(s.get('color') or CRATE_COLOR)
        if color.strip().lower() == KEY:
            color = CRATE_COLOR
        try:
            width = max(1, int(s.get('width', 2)))
        except (TypeError, ValueError):
            width = 2
        kind = str(s.get('kind') or 'crate')
        if viewport:
            half *= scale
        if viewport and kind == 'opened' and not s.get('fade'):
            continue
        icon = s.get('icon')
        if not icon:
            icon = ICON_OF_KIND.get(kind, kind)
        icon = str(icon)
        pick = s.get('pick')
        if viewport and s.get('low_conf'):
            color, pick = BIG_COLOR, None
        elif viewport and kind == 'heart':
            color = visual.mix(getattr(cv, 'colors', {}).get(color, color), '#ffffff', pulse * .045)
        x0, y0, x1, y1 = x - half, y - half, x + half, y + half
        if s.get('fade'):
            _brackets(cv,x,y,half,visual.mix(BADGE_DARK,color,s['fade']),1,'opened',dash=(3,3))
            drawn += 1
            continue
        trail = s.get('trail',())
        for i,(a,b) in enumerate(zip(trail, [*trail[1:], (x,y)])):
            ink = visual.mix(BADGE_DARK, getattr(cv,'colors',{}).get(color,color), (i+1)/(len(trail)+2))
            cv.create_line(*a,*b,fill=ink,width=min(3,1+i),tags=('trail',kind))
        # уверенность показываем только у меток содержимого (♥ / 500),
        # не у обычных контуров и не у открытых ящиков
        conf_val = None
        if icon in ('heart', 'bag') and s.get('conf') is not None:
            conf_val = _clamp_conf(s.get('conf'))

        # внешнее свечение выбранного ящика
        if pick is not None:
            pad = GLOW_PAD + flash * .55
            cv.create_rectangle(
                x0 - pad, y0 - pad, x1 + pad, y1 + pad,
                fill='', outline=color, width=3 if flash > 4 else 2, tags=('glow', kind),
            )
        if viewport and kind in ('big', 'heart'):
            _brackets(cv, x, y, half, color, width if pick or kind == 'heart' else 2, kind,
                      dash=(4,3) if s.get('low_conf') else ())
        else:
            cv.create_rectangle(x0, y0, x1, y1, fill='', outline=color,
                                width=1 if viewport else width, tags=('box', kind))
        drawn += 1

        # тонкая полоска силы уверенности под рамкой ящика
        if conf_val is not None:
            by0 = y1 + CONF_BAR_GAP
            by1 = by0 + CONF_BAR_H
            cv.create_rectangle(
                x0, by0, x1, by1,
                fill=CONF_TRACK, outline='', tags=('conf-track', kind),
            )
            fill_x = x0 + (x1 - x0) * conf_val
            if fill_x > x0:
                cv.create_rectangle(
                    x0, by0, fill_x, by1,
                    fill=conf_color(conf_val), outline='', tags=('conf-bar', kind),
                )

        # содержимое: тёмная плашка с ярким «♥» или «500» над ящиком
        if icon == 'opened' or kind == 'opened':
            # открытый ящик: приглушённый крестик внутри рамки
            pad = max(2.0, min(6.0, half * 0.25))
            draw_line = getattr(cv, 'create_line', None)
            if callable(draw_line):
                try:
                    draw_line(
                        x0 + pad, y0 + pad, x1 - pad, y1 - pad,
                        fill=color, width=2, tags=('opened-x', kind),
                    )
                    draw_line(
                        x1 - pad, y0 + pad, x0 + pad, y1 - pad,
                        fill=color, width=2, tags=('opened-x', kind),
                    )
                except Exception:
                    pass
        elif icon in ('heart', 'bag'):
            default_text = '♥' if icon == 'heart' else '500'
            label = str(s.get('text') or '') or default_text
            if viewport and s.get('low_conf'):
                label = '?'  # do not assert a prize type at an uncertain slot
            elif conf_val is not None:
                label = f'{label} {conf_text(conf_val)}'
            fs = max(BOTTOM_CONTENT_FONT, min(
                TOP_CONTENT_FONT, int(round(half * 0.45)),
            ))
            pill_w = max(PILL_MIN_W, 14.0 + 8.0 * max(1, len(label)))
            pill_x = x
            pill_cy = max(PILL_H/2 + 1, y0 - PILL_GAP - PILL_H/2)
            if viewport:
                fs = -round(max(12, min(16, half * .56))*scale)
                pill_w = max(PILL_MIN_W, 12 + abs(fs) * .64 * len(label))
                pill_x, pill_cy = _pill_position(x, y, half, pill_w, viewport, placed)
                placed.append((pill_x, pill_cy, pill_w))
                cv.create_line(pill_x, pill_cy, x, y0 if pill_cy < y else y1,
                               fill=color, width=1, tags=('pointer', kind))
            cv.create_rectangle(
                pill_x - pill_w / 2.0, pill_cy - PILL_H / 2.0,
                pill_x + pill_w / 2.0, pill_cy + PILL_H / 2.0,
                fill=PILL_BG, outline=color, width=1 if viewport else 2, tags=('pill', kind),
            )
            cv.create_text(
                pill_x, pill_cy, text=label, fill=color,
                font=(FONT, fs, 'bold'), tags=('label', kind, 'content'),
            )

        # номер выбора: кружок в левом верхнем углу
        if pick is not None:
            r = max(9.0, min(12.0, half * 0.45))
            bx, by = x0 + r, y0 + r
            if icon == 'heart' or kind == 'heart' or color.lower() == HEART_COLOR:
                bfill, bink = HEART_COLOR, BADGE_WHITE
            else:
                bfill, bink = BIG_COLOR, BADGE_INK
            cv.create_oval(
                bx - r, by - r, bx + r, by + r,
                fill=bfill, outline=BADGE_DARK, width=2, tags=('badge', kind),
            )
            cv.create_text(
                bx, by, text=str(pick), fill=bink,
                font=(FONT, -round(r * 1.25) if viewport else max(8, int(round(r * 0.95))), 'bold'),
                tags=('badge-text', kind),
            )
            if crown and pick == 1:
                xx, yy = x1-r, y0+r
                lift = pulse*.4
                p = (xx-11,yy+5-lift,xx-13,yy-6-lift,xx-5,yy-1-lift,xx,yy-10-lift,
                     xx+5,yy-1-lift,xx+13,yy-6-lift,xx+11,yy+5-lift)
                cv.create_polygon(*p,fill=bfill,outline=BADGE_DARK,width=2,tags=('crown',))

        # «?» в правом верхнем углу при низкой уверенности
        if s.get('low_conf'):
            r2 = 8.0
            qx, qy = x1 - r2 - 1.0, y0 + r2 + 1.0
            cv.create_oval(
                qx - r2, qy - r2, qx + r2, qy + r2,
                fill=WARN_BG, outline=BIG_COLOR, width=1, tags=('warn', kind),
            )
            cv.create_text(
                qx, qy, text='?', fill=BIG_COLOR,
                font=(FONT, -12, 'bold'), tags=('warn-text', kind),
            )
    return drawn


def _hud_state(res, mode, paused, fps, *, pause_key='F8', diagnostics=''):
    titles = {'idle': 'Жду показ лута', REVEAL: 'Запоминаю лут', 'drop': 'Ящики падают',
              'shuffle': 'Перемешивание', 'settled': 'Выбирай ящики', 'opening': 'Открытие ящиков'}
    title, accent = titles.get(res.phase, 'Слежу за полем'), BIG_COLOR
    if res.checking_gap:
        title = 'Проверяю волны'
    elif res.incomplete:
        title, accent = 'Позиция потеряна', HEART_COLOR
    elif paused:
        title = f'Пауза  /  {pause_key}'
    elif res.has_answer:
        accent = CONF_GREEN
        if mode == 'heart' and not any(v == HEART and i not in res.opened for i,v in enumerate(res.labels)):
            title, accent = 'Сердце не найдено', BIG_COLOR
        elif mode != 'heart' and not res.picks:
            title, accent = 'Нет точных меток', BIG_COLOR
    if res.phase == REVEAL:
        detail = f'Выборок: {res.samples}'
    elif res.incomplete or res.phase == 'idle':
        detail = '—'
    else:
        left = [lab for k, lab in enumerate(res.labels) if k not in res.opened]
        detail = '     '.join(([f'♥  {left.count(HEART)}'] if mode != 'bags' else []) +
                              ([f'500  ×  {left.count(BIG)}'] if mode != 'heart' else []))
    if res.mouse_locked:
        detail += '     F8 ↗'
    return title, accent, detail, fps, visual.progress(res), res.bursts, diagnostics


def _draw_hud(cv, hud, viewport, pulse, ui_zoom=1.):
    title, accent, detail, fps, states, done, diagnostics = hud
    w, h = viewport
    scale = min(1.6, max(.85, h / 900)*ui_zoom, w / 265, h / 140)
    def x(n): return w - round((247 - n) * scale)
    def y(n): return round((16 + n) * scale)
    def text(dx, dy, value, size, fill, anchor='w', tag='detail'):
        cv.create_text(x(dx), y(dy), text=value, fill=fill, anchor=anchor,
                       font=(FONT, -max(8, round(size * scale)), 'bold'), tags=(tag,))
    cv.slot = 'hud'
    bottom = 115 if diagnostics else 92
    cv.create_polygon(x(0), y(0), x(231), y(0), x(231), y(bottom-9), x(222), y(bottom),
                      x(0), y(bottom), fill=BADGE_DARK, outline='#43394d', tags=('panel',))
    cv.create_rectangle(x(0), y(0), x(3), y(bottom), width=0, fill=accent, tags=('accent',))
    visual.draw_mask(cv, x(22), y(17), 11 * scale)
    text(39, 17, 'DARK CARNIVAL', 11, BIG_COLOR)
    text(217, 17, fps, 11, '#b5b7cb', 'e')
    text(14, 40, title, 16, '#f9f7f9', tag='hud')
    text(217, 40, f'{done} / {len(states)}', 14, accent, 'e')
    visual.draw_progress(cv, states, x(14), y(59), 206 * scale, pulse)
    text(14, 76, detail, 12, '#b5b7cb')
    if diagnostics:
        text(14, 97, diagnostics, 10, '#b5b7cb',tag='diagnostics')


# --- окно оверлея -------------------------------------------------------------
class MarkerMotion:
    """Interpolate screen positions between vision samples, independently of decoding."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.targets = {}
        self.wave = self.sample = None

    def apply(self, specs, res, now):
        if not specs or not getattr(res, 'in_burst', False) or getattr(res, 'paused', False):
            self.reset()
            return specs
        if self.wave != res.bursts:
            self.reset()
            self.wave = res.bursts
        fresh = self.sample != res.t
        duration = min(0.045, max(0.012, res.t - self.sample)) if self.sample is not None else 0
        current = {}
        for spec in specs:
            # Preserve identities across a slot change only for a unique item.
            key = 'heart' if spec['kind'] == 'heart' else (spec['slot'], spec['kind'])
            goal = (spec['x'], spec['y'])
            old = self.targets.get(key)
            if old is None or now - old[2] > 0.15:
                old = (goal, goal, now, 0)
            start, end, stamp, span = old
            f = min(1., max(0., (now-stamp)/span)) if span else 1.
            point = tuple(a + f*(b-a) for a, b in zip(start, end))
            if fresh and goal != end:
                if math.dist(point, goal) > 7 * spec['half']:
                    point = goal
                old = (point, goal, now, duration)
            current[key] = old
            spec['x'], spec['y'] = point
        self.targets = current
        self.sample = res.t
        return specs


class OverlayWindow:
    """Прозрачное click-through окно поверх клиентской области игры."""

    _ex_style_flags = staticmethod(_ex_style_flags)

    def __init__(self, master, title='Dark Carnival — ESP'):
        self.motion = MarkerMotion()
        self.win = tk.Toplevel(master)
        self.win.withdraw()          # сразу скрыто, без мигания при старте
        self.win.title(title)
        self.win.overrideredirect(True)
        if IS_WIN:
            try:
                self.win.attributes('-transparentcolor', KEY)
            except tk.TclError:
                self.win.destroy()
                raise
        self.win.configure(bg=KEY)
        self.cv = tk.Canvas(self.win, bg=KEY, highlightthickness=0, bd=0)
        self.cv.pack(fill='both', expand=True)
        self._pool = visual.CanvasPool(self.cv, colors_for({}))
        self._highlight = visual.Highlight()
        self._ui = {}
        self._trails, self._fades, self._prizes = {}, {}, {}
        self._last_sample = None
        try:
            self.win.update_idletasks()
        except tk.TclError:
            pass

        self._destroyed = False
        self.hwnd = _hwnd_of(self.win)
        self.ex_style = 0
        self.hidden_from_capture = False
        self._region = None
        self._visible = False
        self._key = KEY
        self._topmost_at = 0.0
        self._render_key = None      # ключ последнего нарисованного кадра (кэш)
        self._apply_styles()

    def configure_ui(self, cfg):
        self._ui = visual.ui_options(cfg)
        self._pool.colors.clear()
        self._pool.colors.update(colors_for(self._ui))
        self.win.attributes('-alpha', max(45, min(100, int(cfg.get('opacity', 100)))) / 100)
        if IS_WIN and not self._apply_styles():
            raise RuntimeError('Windows не применил защиту фокуса и пропуск кликов')
        self._render_key = _CACHE_UNCACHED

    # --- Win32-стили ----------------------------------------------------------
    def _apply_styles(self):
        """Применить ex-стили и исключение из захвата (True, если стили стоят)."""
        if not IS_WIN or self._destroyed:
            return False
        self.hwnd = _hwnd_of(self.win)
        if not self.hwnd:
            return False
        style = _apply_ex_style(self.hwnd)
        self.ex_style = style
        self.hidden_from_capture = _exclude_from_capture(self.hwnd)
        need = _ex_style_flags()
        return bool(style) and (style & need) == need

    # --- геометрия --------------------------------------------------------------
    def place_region(self, region):
        """Поместить оверлей ровно на клиентскую область (left, top, width, height)."""
        if self._destroyed:
            return False
        try:
            left, top, width, height = region
            left, top = int(round(left)), int(round(top))
            width, height = int(round(width)), int(round(height))
        except (TypeError, ValueError):
            return False
        width, height = max(1, width), max(1, height)
        self._region = (left, top, width, height)
        try:
            self.cv.configure(width=width, height=height)
        except tk.TclError:
            pass
        try:
            if hasattr(self, '_pool'):
                self._pool.begin().end()
                self.motion.reset()
            else:
                self.cv.delete('all')
        except tk.TclError:
            pass
        self._render_key = None      # геометрия изменилась — следующий render перерисует
        if IS_WIN and self.hwnd:
            if _set_pos(self.hwnd, left, top, width, height, SWP_NOACTIVATE):
                return True
        try:
            # на не-Windows (или если Win32 не сработал) — штатная геометрия Tk;
            # «+-N» корректно задаёт отрицательные координаты мультимонитора
            self.win.geometry(f'{width}x{height}+{left}+{top}')
            return True
        except tk.TclError:
            return False

    # --- видимость ---------------------------------------------------------------
    def show(self):
        """Показать окно, не забирая фокус, и поднять поверх игры."""
        if self._destroyed:
            return False
        self._render_key = None      # окно показано заново — первый render перерисует
        try:
            if IS_WIN:
                self.win.update_idletasks()
                if not self._apply_styles() or not _show_no_activate(self.hwnd, self._region):
                    return False
            else:
                self.win.attributes('-topmost', True)
                self.win.deiconify()
            self._visible = True
            self._topmost_at = time.monotonic()
        except tk.TclError:
            return False
        return True

    def hide(self):
        if hasattr(self, 'motion'):
            self.motion.reset()
        if hasattr(self, '_highlight'):
            self._highlight.step((), self._ui, True)
            self._trails.clear()
            self._fades.clear()
            self._prizes.clear()
            self._last_sample = None
        self._visible = False
        self._render_key = None      # после показа окно должно перерисоваться заново
        if self._destroyed:
            return
        try:
            self.win.withdraw()
        except Exception:
            pass

    def destroy(self):
        self._visible = False
        self._destroyed = True
        self._render_key = None
        try:
            self.win.destroy()
        except Exception:
            pass

    def _keep_on_top(self):
        """Не чаще ~0.5 с переподнимать окно поверх игры без активации."""
        if getattr(self, '_destroyed', False):
            return False
        now = time.monotonic()
        if now - getattr(self, '_topmost_at', 0.0) < TOPMOST_INTERVAL:
            return False
        self._topmost_at = now
        win = getattr(self, 'win', None)
        if win is not None and not IS_WIN:
            try:
                win.attributes('-topmost', True)
            except Exception:
                pass
        hwnd = getattr(self, 'hwnd', None)
        if IS_WIN and hwnd:
            return _set_pos(hwnd, 0, 0, 0, 0, SWP_KEEP)
        return False

    # --- отрисовка ---------------------------------------------------------------
    def _animate(self, specs, res, now):
        from collections import deque
        if not visual.motion_enabled(self._ui) or res.incomplete:
            self._trails.clear()
            self._fades.clear()
            self._prizes.clear()
            return
        fresh = self._last_sample != res.t
        self._last_sample = res.t
        if not res.in_burst:
            self._trails.clear()
        elif self._ui.get('trails',False):
            for s in specs:
                if s['kind'] in ('heart','big'):
                    trail = self._trails.setdefault(s['slot'],deque(maxlen=5))
                    point = (round(s['x']),round(s['y']))
                    if fresh and (not trail or trail[-1]!=point):
                        trail.append(point)
                    if len(trail)>1:
                        s['trail'] = list(trail)[:-1]
        if self._ui.get('fade',False) and res.has_answer:
            for k in res.opened:
                if k in self._prizes:
                    self._fades[k] = now,self._prizes.pop(k)
            for s in specs:
                if s['kind'] in ('heart','big'):
                    self._prizes[s['slot']] = dict(s)
                    self._fades.pop(s['slot'],None)
            for k,(started,spec) in list(self._fades.items()):
                phase = round(5*(1-(now-started)/.33))/5
                if phase <= 0:
                    del self._fades[k]
                else:
                    specs.append(dict(spec,kind='opened',fade=phase,pick=None))
        else:
            self._prizes.clear()
            self._fades.clear()

    def render(self, res, tracker_state, paused=False, extra=''):
        """Перерисовать маркеры. True, если видны метки или игровой HUD.

        Кэш по визуальному ключу: координаты округляются до 1 px, плюс цвета,
        тексты, выборы, low_conf/opened и HUD (пауза/extra). Если ключ совпал с
        последним нарисованным — холст не трогаем. Пустой результат очищает
        холст один раз; повторные пустые вызовы ничего не делают.
        """
        if getattr(self, '_destroyed', False):
            return False
        if getattr(self, '_visible', False):
            self._keep_on_top()
        cv = self.cv
        pool = getattr(self, '_pool', None)
        viewport = self._region[2:] if self._region else None
        live = viewport and getattr(res, 'stage', None) == 'game'
        mode = getattr(self, 'marker_mode', 'all')
        prev = getattr(self, '_render_key', _CACHE_UNCACHED)
        if res is None or tracker_state is None:
            specs = []
        else:
            specs = marker_specs(res, tracker_state, mode)
        if live and res.phase == REVEAL:
            for spec in specs:
                spec['conf'] = None
        if hasattr(self, 'motion'):
            self.motion.apply(specs, res, time.monotonic())
        if not specs and not live:
            if prev is None:
                return False
            try:
                if pool is None:
                    cv.delete('all')
                else:
                    pool.begin().end()
            except Exception:
                return False
            self._render_key = None
            return False

        auto_done = (getattr(res, 'has_answer', False)
                     and getattr(res, 'bursts', 0) >= getattr(res, 'bursts_expected', 7))
        p = bool(paused or getattr(res, 'paused', False)) and not auto_done
        parts = []
        if p:
            parts.append('ПАУЗА')
        if extra is not None and str(extra).strip():
            parts.append(str(extra).strip())
        hud = '  ·  '.join(parts)
        pulse = flash = 0
        if live:
            self._animate(specs,res,time.monotonic())
            hud = _hud_state(res, mode, p, extra, pause_key=self._ui.get('binds',{}).get('pause','F8'),
                             diagnostics=getattr(self,'diagnostics',''))
            if res.in_burst or any(s['kind'] == 'heart' or s['pick'] == 1 for s in specs):
                pulse = visual.pulse(self._ui, p)
            picks = tuple((s['slot'], s['pick']) for s in specs if s['pick'] is not None)
            flash = self._highlight.step(picks, self._ui, p)
        key = (hud, pulse, flash, tuple(
            (s['slot'], round(float(s['x'])), round(float(s['y'])),
             round(float(s['half']), 1), s['color'], s['width'], s['text'],
             s['pick'], bool(s['low_conf']), bool(s['opened']), s['kind'],
             s['icon'], conf_key(s.get('conf')), tuple(s.get('trail',())), s.get('fade'))
            for s in specs
        ))
        if prev == key:
            return True
        if pool is None:
            cv.delete('all')
        else:
            cv = pool.begin()
        if live:
            _draw_hud(cv, hud, viewport, pulse, ui_scale(self._ui))
        elif hud:
            try:
                cv.create_text(
                    8, 8, text=hud, anchor='nw', fill=MUTED,
                    font=(FONT, 9, 'bold'), tags=('hud',),
                )
            except Exception:
                pass
        drawn = draw_markers(cv, specs, viewport=viewport, pulse=pulse, flash=flash,
                             scale=ui_scale(getattr(self,'_ui',{})),
                             crown=getattr(self,'_ui',{}).get('crown',False)) > 0 or bool(live)
        if pool is not None:
            pool.end()
        self._render_key = key if drawn else None
        return drawn
