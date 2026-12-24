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
from typing import Any, Iterable, Mapping

from .constants import (
    BADGE_INK, BADGE_WHITE, BOTTOM_CONTENT_FONT, COLOR_BG, COLOR_DIM,
    COLOR_GOLD, COLOR_GREEN, COLOR_MUTED, COLOR_PANEL, COLOR_PURPLE,
    COLOR_RED, CONF_BAR_GAP, CONF_BAR_H, CONF_HIGH, DEFAULT_SIDE, GLOW_PAD,
    HALF_SCALE, LOW_CONF, MIN_HALF, OVERLAY_CONF_TRACK, OVERLAY_FONT,
    OVERLAY_KEY, PILL_GAP, PILL_H, PILL_MIN_W, TOPMOST_INTERVAL,
    TOP_CONTENT_FONT, WARN_BG,
)

IS_WIN = sys.platform.startswith('win')

# --- палитра / ключ прозрачности (значения — из constants.py) ---------------
KEY = OVERLAY_KEY            # цвет-ключ прозрачности; им нельзя рисовать
CRATE_COLOR = COLOR_PURPLE   # фиолетовый контур обычного (скрытого) ящика
OPENED_COLOR = COLOR_DIM     # приглушённый открытый ящик
HEART_COLOR = COLOR_RED      # сердце
BIG_COLOR = COLOR_GOLD       # большой мешок «500»
MUTED = COLOR_MUTED          # подсказки / пауза
BADGE_DARK = COLOR_BG        # обводка значков
PILL_BG = COLOR_PANEL        # тёмная плашка под значением лута

HEART = 'heart'           # совпадает с vision.HEART
BIG = 'big'               # совпадает с vision.BIG
REVEAL = 'reveal'         # совпадает с session.REVEAL
LIVE_PHASES = ('shuffle', 'settled', 'opening')
ICON_OF_KIND = {
    'heart': 'heart', 'big': 'bag', 'crate': 'crate', 'opened': 'opened',
}
CONF_GREEN = COLOR_GREEN
CONF_GOLD = COLOR_GOLD
CONF_RED = COLOR_RED
CONF_TRACK = OVERLAY_CONF_TRACK    # фон полоски уверенности под ящиком
# CONF_BAR_H, CONF_BAR_GAP, DEFAULT_SIDE, MIN_HALF, HALF_SCALE, GLOW_PAD,
# PILL_H, PILL_GAP, PILL_MIN_W, TOP_CONTENT_FONT, BOTTOM_CONTENT_FONT,
# TOPMOST_INTERVAL, LOW_CONF, CONF_HIGH, WARN_BG, BADGE_WHITE, BADGE_INK —
# импортированы из constants.py.
_CACHE_UNCACHED = object()   # кэш отрисовки ещё не инициализирован (__new__ в тестах)
FONT = OVERLAY_FONT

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
WDA_MONITOR = 0x01
WDA_EXCLUDEFROMCAPTURE = 0x11
SW_SHOWNOACTIVATE = 4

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

        _show_window = _user32.ShowWindow
        _show_window.argtypes = [wintypes.HWND, ctypes.c_int]
        _show_window.restype = wintypes.BOOL

        _W32 = True
    except Exception:
        _W32 = None


# --- Win32-обёртки (все безопасны на не-Windows и при ошибках) ---------------
def _ex_style_flags(base: int = 0) -> int:
    """Расширенные стили окна: layered + click-through + no-activate + toolwindow."""
    return int(base) | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW


def _hwnd_of(win: Any) -> int | None:
    """HWND верхнего уровня для Tk-окна (или None)."""
    if not _W32:
        return None
    try:
        wid = int(win.winfo_id())
        parent = _get_parent(wid)
        return int(parent) if parent else wid
    except Exception:
        return None


def _apply_ex_style(hwnd: int | None) -> int:
    """Добавить расширенные стили и вернуть итоговый ex-style (0 при ошибке)."""
    if not _W32 or not hwnd:
        return 0
    try:
        old = int(_get_long(hwnd, GWL_EXSTYLE))
        new = _ex_style_flags(old)
        if new != old:
            _set_long(hwnd, GWL_EXSTYLE, new)
        return int(_get_long(hwnd, GWL_EXSTYLE))
    except Exception:
        return 0


def _exclude_from_capture(hwnd: int | None) -> bool:
    """Исключить окно из захвата экрана; True при успехе."""
    if not _W32 or not hwnd:
        return False
    try:
        if _set_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            return True
    except Exception:
        pass
    try:
        return bool(_set_affinity(hwnd, WDA_MONITOR))
    except Exception:
        return False


def _set_pos(hwnd: int | None, left: float, top: float, width: float, height: float, flags: int, insert_after: int = HWND_TOPMOST) -> bool:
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


def _show_no_activate(hwnd: int | None) -> bool:
    if not _W32 or not hwnd:
        return False
    try:
        return bool(_show_window(hwnd, SW_SHOWNOACTIVATE))
    except Exception:
        return False


# --- чистые помощники (тестируются без Tk) -----------------------------------
def _clamp_conf(conf: Any) -> float | None:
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


def conf_color(conf: Any) -> str:
    """Цвет индикатора уверенности: зелёный >= 0.80, золотой >= 0.60, иначе красный."""
    c = _clamp_conf(conf)
    if c is None:
        return MUTED
    if c >= CONF_HIGH:
        return CONF_GREEN
    if c >= LOW_CONF:
        return CONF_GOLD
    return CONF_RED


def conf_text(conf: Any) -> str:
    """Уверенность в процентах: 0.94 -> '94%'; для некорректного значения '?'."""
    c = _clamp_conf(conf)
    if c is None:
        return '?'
    return f'{int(round(c * 100))}%'


def conf_key(conf: Any) -> tuple[float, str] | None:
    """Ключ кэша для уверенности: реагирует на смену процента или цвета."""
    c = _clamp_conf(conf)
    if c is None:
        return None
    return (round(c, 2), conf_color(c))


def _view(res: Any) -> tuple[list[Any], list[Any], str]:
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


def marker_specs(res: Any, tracker_state: Any) -> list[dict[str, Any]]:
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
    if res is None or tracker_state is None:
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
    elif phase in LIVE_PHASES:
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

        specs.append({
            'slot': k, 'x': x, 'y': y, 'half': half,
            'color': color, 'width': width, 'text': text,
            'pick': pick, 'low_conf': low_conf, 'opened': is_opened,
            'kind': kind, 'icon': ICON_OF_KIND[kind], 'conf': conf_val,
        })
    return specs


def draw_markers(cv: Any, specs: Iterable[Mapping[str, Any]] | None) -> int:
    """Нарисовать маркеры на tk.Canvas (или совместимом объекте).

    Возвращает число нарисованных рамок. Цвет-ключ KEY не используется.
    Для heart/big поверх рамки рисуется контрастная тёмная плашка с крупным
    символом «♥» / «500», чтобы содержимое читалось на любом фоне игры.
    """
    drawn = 0
    for s in specs or ():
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
        icon = s.get('icon')
        if not icon:
            icon = ICON_OF_KIND.get(kind, kind)
        icon = str(icon)
        pick = s.get('pick')
        x0, y0, x1, y1 = x - half, y - half, x + half, y + half
        # уверенность показываем только у меток содержимого (♥ / 500),
        # не у обычных контуров и не у открытых ящиков
        conf_val = None
        if icon in ('heart', 'bag') and s.get('conf') is not None:
            conf_val = _clamp_conf(s.get('conf'))

        # внешнее свечение выбранного ящика
        if pick is not None:
            cv.create_rectangle(
                x0 - GLOW_PAD, y0 - GLOW_PAD, x1 + GLOW_PAD, y1 + GLOW_PAD,
                fill='', outline=color, width=2, tags=('glow', kind),
            )
        # рамка ящика
        cv.create_rectangle(
            x0, y0, x1, y1,
            fill='', outline=color, width=width, tags=('box', kind),
        )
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
            if conf_val is not None:
                label = f'{label} {conf_text(conf_val)}'
            fs = max(BOTTOM_CONTENT_FONT, min(
                TOP_CONTENT_FONT, int(round(half * 0.45)),
            ))
            pill_w = max(PILL_MIN_W, 14.0 + 8.0 * max(1, len(label)))
            pill_cy = y0 - PILL_GAP - PILL_H / 2.0
            if pill_cy - PILL_H / 2.0 < 1.0:
                # у верхнего края экрана плашку зажимаем внутрь кадра
                pill_cy = PILL_H / 2.0 + 1.0
            cv.create_rectangle(
                x - pill_w / 2.0, pill_cy - PILL_H / 2.0,
                x + pill_w / 2.0, pill_cy + PILL_H / 2.0,
                fill=PILL_BG, outline=color, width=2, tags=('pill', kind),
            )
            cv.create_text(
                x, pill_cy, text=label, fill=color,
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
                font=(FONT, max(8, int(round(r * 0.95))), 'bold'),
                tags=('badge-text', kind),
            )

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
                font=(FONT, 9, 'bold'), tags=('warn-text', kind),
            )
    return drawn


# --- окно оверлея -------------------------------------------------------------
class OverlayWindow:
    """Прозрачное click-through окно поверх клиентской области игры."""

    win: tk.Toplevel
    cv: tk.Canvas
    hwnd: int | None
    ex_style: int
    hidden_from_capture: bool
    _destroyed: bool
    _region: tuple[int, int, int, int] | None
    _visible: bool
    _render_key: Any

    _ex_style_flags = staticmethod(_ex_style_flags)

    def __init__(self, master: Any, title: str = 'Dark Carnival — ESP') -> None:
        self.win = tk.Toplevel(master)
        self.win.withdraw()          # сразу скрыто, без мигания при старте
        self.win.title(title)
        self.win.overrideredirect(True)
        try:
            self.win.attributes('-topmost', True)
        except tk.TclError:
            pass
        if IS_WIN:
            try:
                self.win.attributes('-transparentcolor', KEY)
            except tk.TclError:
                pass
        self.win.configure(bg=KEY)
        self.cv = tk.Canvas(self.win, bg=KEY, highlightthickness=0, bd=0)
        self.cv.pack(fill='both', expand=True)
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

    # --- Win32-стили ----------------------------------------------------------
    def _apply_styles(self) -> bool:
        """Применить ex-стили и исключение из захвата (True, если стили стоят)."""
        if not IS_WIN or self._destroyed:
            return False
        if not self.hwnd:
            self.hwnd = _hwnd_of(self.win)
        if not self.hwnd:
            return False
        style = _apply_ex_style(self.hwnd)
        self.ex_style = style
        self.hidden_from_capture = _exclude_from_capture(self.hwnd)
        need = _ex_style_flags()
        return bool(style) and (style & need) == need

    # --- геометрия --------------------------------------------------------------
    def place_region(self, region: tuple[float, float, float, float]) -> bool:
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
    def show(self) -> bool:
        """Показать окно, не забирая фокус, и поднять поверх игры."""
        if self._destroyed:
            return False
        self._render_key = None      # окно показано заново — первый render перерисует
        try:
            self.win.deiconify()
            if IS_WIN:
                try:
                    self.win.attributes('-transparentcolor', KEY)
                except tk.TclError:
                    pass
            try:
                self.win.attributes('-topmost', True)
            except tk.TclError:
                pass
            try:
                self.win.lift()
            except tk.TclError:
                pass
            self._visible = True
            if IS_WIN and self.hwnd:
                if self._region:
                    left, top, width, height = self._region
                    _set_pos(self.hwnd, left, top, width, height, SWP_NOACTIVATE)
                self._apply_styles()
                _show_no_activate(self.hwnd)
            self._topmost_at = 0.0
            self._keep_on_top()
        except tk.TclError:
            return False
        return True

    def hide(self) -> None:
        """Скрыть окно оверлея (сбросить ключ отрисовки)."""
        self._visible = False
        self._render_key = None      # после показа окно должно перерисоваться заново
        if self._destroyed:
            return
        try:
            self.win.withdraw()
        except Exception:
            pass

    def destroy(self) -> None:
        """Уничтожить окно оверлея (повторный вызов безопасен)."""
        self._visible = False
        self._destroyed = True
        self._render_key = None
        try:
            self.win.destroy()
        except Exception:
            pass

    def _keep_on_top(self) -> bool:
        """Не чаще ~0.5 с переподнимать окно поверх игры без активации."""
        if getattr(self, '_destroyed', False):
            return False
        now = time.monotonic()
        if now - getattr(self, '_topmost_at', 0.0) < TOPMOST_INTERVAL:
            return False
        self._topmost_at = now
        win = getattr(self, 'win', None)
        if win is not None:
            try:
                win.attributes('-topmost', True)
            except Exception:
                pass
        hwnd = getattr(self, 'hwnd', None)
        if IS_WIN and hwnd:
            return _set_pos(hwnd, 0, 0, 0, 0, SWP_KEEP)
        return False

    # --- отрисовка ---------------------------------------------------------------
    def render(self, res: Any, tracker_state: Any, paused: bool = False, extra: str | None = '') -> bool:
        """Перерисовать маркеры. True, если нарисована хотя бы одна рамка.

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
        prev = getattr(self, '_render_key', _CACHE_UNCACHED)
        if res is None or tracker_state is None:
            specs = []
        else:
            specs = marker_specs(res, tracker_state)
        if not specs:
            if prev is None:
                return False
            try:
                cv.delete('all')
            except Exception:
                return False
            self._render_key = None
            return False

        p = bool(paused or getattr(res, 'paused', False))
        parts = []
        if p:
            parts.append('ПАУЗА')
        if extra is not None and str(extra).strip():
            parts.append(str(extra).strip())
        hud = '  ·  '.join(parts)
        key = (hud, tuple(
            (s['slot'], round(float(s['x'])), round(float(s['y'])),
             round(float(s['half']), 1), s['color'], s['width'], s['text'],
             s['pick'], bool(s['low_conf']), bool(s['opened']), s['kind'],
             s['icon'], conf_key(s.get('conf')))
            for s in specs
        ))
        if prev == key:
            return True
        try:
            cv.delete('all')
        except Exception:
            return False
        if hud:
            try:
                cv.create_text(
                    8, 8, text=hud, anchor='nw', fill=MUTED,
                    font=(FONT, 9, 'bold'), tags=('hud',),
                )
            except Exception:
                pass
        drawn = draw_markers(cv, specs) > 0
        self._render_key = key if drawn else None
        return drawn
