"""Отдельная схема поля 4x6 в стиле Dark Carnival (без рисования поверх игры).

Показываем только то, что нужно: СЕРДЦЕ и большие мешки (500); лучшие 3 ящика
пронумерованы крупными значками (сердце первым). Малые мешки и книги не рисуем.
Иконки нарисованы примитивами Canvas — без картинок и без Pillow.
"""
from __future__ import annotations

import ctypes
import math
import re
import sys
import time
import tkinter as tk
import tkinter.font as tkfont

from .session import REVEAL, DROP, SHUFFLE, SETTLED, OPENING
from .vision import N_SLOTS, COLS, BIG, HEART

# --- палитра Dark Carnival -------------------------------------------------
BG = '#140b1f'        # фон окна: почти чёрный фиолетовый
BG2 = '#231433'       # ячейки / панели
FG = '#f3e9ff'
MUTED = '#9a86b8'
GOLD = '#f5c542'
RED = '#ff4d6d'
GREEN = '#5fe3a1'
BLUE = '#9db4ff'
PURPLE = '#8f5cff'

_PANEL = '#1c1029'
_EDGE = '#3a2452'
_DIM = '#5d4a78'
_CELL_OPEN = '#170d22'
_HEART_DARK = '#b3123a'
_BAG = '#e9b949'
_BAG_DARK = '#8a5a12'
_BAG_TIE = '#6b3f0c'

LOW_CONF = 0.6
CONF_HIGH = 0.80
ROWS = N_SLOTS // COLS
_CONF_TRACK = '#4a3862'   # фон полоски уверенности внутри ячейки

IS_WIN = sys.platform.startswith('win')


def enable_dpi_awareness():
    """Координаты окна игры и захвата — в физических пикселях, в том числе
    при масштабе Windows 125–150%."""
    if not IS_WIN:
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _exclude_from_capture(tk_win):
    """Windows 10 2004+: схема не попадает в захват экрана.
    На старых системах возвращает False."""
    if not IS_WIN:
        return False
    try:
        user32 = ctypes.windll.user32
        from ctypes import wintypes
        user32.GetParent.argtypes = [wintypes.HWND]
        user32.GetParent.restype = wintypes.HWND
        user32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
        hwnd = user32.GetParent(tk_win.winfo_id()) or tk_win.winfo_id()
        return bool(user32.SetWindowDisplayAffinity(hwnd, 0x11))   # WDA_EXCLUDEFROMCAPTURE
    except Exception:
        return False


def _virtual_screen(win):
    """(x, y, w, h) всех мониторов вместе."""
    if IS_WIN:
        try:
            gsm = ctypes.windll.user32.GetSystemMetrics
            x, y, w, h = gsm(76), gsm(77), gsm(78), gsm(79)
            if w > 0 and h > 0:
                return x, y, w, h
        except Exception:
            pass
    return 0, 0, win.winfo_screenwidth(), win.winfo_screenheight()


# --- что показывать ---------------------------------------------------------
def view(res):
    """Что показывать в схеме: (labels, picks, режим)."""
    if res is None:
        return [None] * N_SLOTS, [], 'none'
    if getattr(res, 'incomplete', False):
        return [None] * N_SLOTS, [], 'hidden'
    if res.phase == REVEAL:
        return res.preview, [], 'reveal'
    if res.phase in (DROP, SHUFFLE) and not res.has_answer:
        return res.labels, [], 'live'
    if res.has_answer:
        return res.labels, list(res.picks), 'answer'
    return [None] * N_SLOTS, [], 'hidden'


def _wave(res):
    """(текущая волна, ожидаемо волн)."""
    n = int(getattr(res, 'bursts', 0) or 0) + (1 if getattr(res, 'in_burst', False) else 0)
    m = int(getattr(res, 'bursts_expected', 7) or 7)
    return n, m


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
        return GREEN
    if c >= LOW_CONF:
        return GOLD
    return RED


def conf_text(conf):
    """Уверенность в процентах: 0.94 -> '94%'; для некорректного значения '?'."""
    c = _clamp_conf(conf)
    if c is None:
        return '?'
    return f'{int(round(c * 100))}%'


def _conf_list(res):
    conf = getattr(res, 'conf', None)
    if conf is None:
        return []
    try:
        return list(conf)
    except TypeError:
        return []


def _conf_at(conf, k):
    """Уверенность слота k из списка conf (0..1) или None."""
    if conf is None:
        return None
    try:
        if k < 0 or k >= len(conf):
            return None
        value = conf[k]
    except (TypeError, IndexError, KeyError):
        return None
    return _clamp_conf(value)


def _conf_cache_key(conf):
    """Ключ кэша списка уверенностей: меняется при смене % или цвета."""
    try:
        values = list(conf or [])
    except TypeError:
        values = []
    out = []
    for value in values:
        c = _clamp_conf(value)
        out.append(None if c is None else (round(c, 2), conf_color(c)))
    return tuple(out)


def overall_conf(res, labels=None, opened=None, mode=None):
    """Средняя уверенность по ценным неоткрытым слотам (0..1) или None."""
    if res is None:
        return None
    if mode is None:
        mode = view(res)[2]
    if mode == 'reveal':
        return None
    conf = _conf_list(res)
    if not conf:
        return None
    if labels is None:
        labels = getattr(res, 'labels', None) or []
    if opened is None:
        opened = getattr(res, 'opened', ()) or ()
    try:
        opened_set = set(opened)
    except TypeError:
        opened_set = set()
    vals = []
    for k, lab in enumerate(labels):
        if lab in (HEART, BIG) and k not in opened_set:
            c = _conf_at(conf, k)
            if c is not None:
                vals.append(c)
    if not vals:
        return None
    return sum(vals) / len(vals)


def _pick_names(res):
    labels = res.labels
    conf = _conf_list(res)
    out = []
    for k in res.picks:
        name = ('♥' + f' #{k}') if labels[k] == HEART else f'500 #{k}'
        c = _conf_at(conf, k)
        if c is not None:
            name += ' ' + conf_text(c)
        out.append(name)
    return out


def _status(res, paused=False):
    """(заголовок, подробности, цвет) — общий источник для окна и status_text."""
    if res is None:
        return 'жду кадры…', '', MUTED
    paused = paused or bool(getattr(res, 'paused', False))
    if getattr(res, 'checking_gap', False):
        return 'Проверяю волны', 'Пропуск кадров', GOLD
    if getattr(res, 'incomplete', False):
        return 'Позиция не подтверждена', 'Удалось разобрать не все волны', GOLD
    ph = res.phase
    stage = getattr(res, 'stage', None)
    picks = '   '.join(_pick_names(res)) if res.has_answer else ''
    if getattr(res, 'finished', False):
        return 'конец', ('итог: ' + picks) if picks else 'игра закончилась', MUTED
    if paused and not res.has_answer:
        return 'ПАУЗА', 'F8 — продолжить', MUTED
    if ph == REVEAL:
        nb = sum(1 for v in res.preview if v == BIG)
        nh = sum(1 for v in res.preview if v == HEART)
        return 'показ лута — запоминаю', f'500: {nb}    ♥: {nh}', BLUE
    if ph == DROP:
        return 'ящики падают', 'сейчас начнут перемешивать', GOLD
    if ph == SHUFFLE:
        n, m = _wave(res)
        return f'волна {n} из {m}', 'перемешивают — слежу за обменами', GOLD
    if res.has_answer and ph == SETTLED:
        return 'ГОТОВО — выбирай', picks or 'нечего брать', GREEN
    if res.has_answer and ph == OPENING:
        return 'открывают ящики', picks or 'всё ценное открыто', GREEN
    if stage == 'armed':
        return 'мини-игра найдена — жду начала', 'сейчас покажут лут', PURPLE
    if res.has_answer:
        return 'ожидание мини-игры', 'прошлая игра: ' + (picks or 'всё открыто'), MUTED
    return 'ожидание мини-игры', 'открой «Игра в ящики» — схема заполнится сама', MUTED


def status_text(res, paused=False, fps=None):
    """Одна строка состояния и её цвет (для окна записи и т.п.)."""
    head, detail, col = _status(res, paused)
    txt = f'{head}:  {detail}' if detail and col in (GREEN,) else (f'{head}  ·  {detail}' if detail else head)
    if res is not None and not res.has_answer and (paused or getattr(res, 'paused', False)) and head != 'ПАУЗА':
        txt = 'ПАУЗА · ' + txt
    return txt, col


# --- рисование --------------------------------------------------------------
def _mix(c1, c2, a):
    """Смешать цвета #rrggbb: a=0 → c1, a=1 → c2."""
    p = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    q = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(x + (y - x) * a):02x}' for x, y in zip(p, q))


def _round_rect(c, x0, y0, x1, y1, r, **kw):
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
           x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return c.create_polygon(pts, smooth=True, splinesteps=8, **kw)


_HEART_PTS = []
for _i in range(40):
    _t = 2 * math.pi * _i / 40
    _HEART_PTS.append((16 * math.sin(_t) ** 3,
                       -(13 * math.cos(_t) - 5 * math.cos(2 * _t) - 2 * math.cos(3 * _t) - math.cos(4 * _t))))


def draw_heart(c, cx, cy, size, fill=RED, outline=_HEART_DARK, shine=True):
    s = size / 34.0
    pts = []
    for x, y in _HEART_PTS:
        pts += [cx + x * s, cy + (y + 1.5) * s]
    c.create_polygon(pts, fill=fill, outline=outline, width=max(1, round(1.5 * s)))
    if shine:
        c.create_oval(cx - 11 * s, cy - 8 * s, cx - 5 * s, cy - 3 * s, fill=_mix(fill, '#ffffff', 0.55), outline='')


def draw_bag(c, cx, cy, size, fill=_BAG, dark=_BAG_DARK, tie=_BAG_TIE, text='500', font=None, shine=True):
    s = size / 34.0
    body = [cx - 6 * s, cy - 8 * s, cx - 15 * s, cy + 1 * s, cx - 16 * s, cy + 12 * s,
            cx - 10 * s, cy + 17 * s, cx + 10 * s, cy + 17 * s, cx + 16 * s, cy + 12 * s,
            cx + 15 * s, cy + 1 * s, cx + 6 * s, cy - 8 * s]
    c.create_polygon(body, smooth=True, fill=fill, outline=dark, width=max(1, round(1.5 * s)))
    # горловина и завязка
    c.create_polygon([cx - 8 * s, cy - 17 * s, cx - 3 * s, cy - 11 * s, cx, cy - 14 * s,
                      cx + 3 * s, cy - 11 * s, cx + 8 * s, cy - 17 * s, cx + 4 * s, cy - 8 * s,
                      cx - 4 * s, cy - 8 * s], fill=fill, outline=dark, width=max(1, round(s)))
    c.create_line(cx - 7 * s, cy - 8 * s, cx + 7 * s, cy - 8 * s, fill=tie, width=max(2, round(3 * s)),
                  capstyle='round')
    if shine:
        c.create_oval(cx - 12 * s, cy - 1 * s, cx - 8 * s, cy + 4 * s, fill=_mix(fill, '#ffffff', 0.45), outline='')
    if text:
        c.create_text(cx, cy + 7 * s, text=text, fill=tie, font=font)


def draw_crate(c, cx, cy, size, col):
    """Закрытый ящик (контур) — пока ответ скрыт."""
    h = size / 2
    v = h * 0.85
    c.create_rectangle(cx - h, cy - v, cx + h, cy + v, fill=_mix(col, BG2, 0.55), outline=col, width=1)
    c.create_line(cx - h, cy - v / 3, cx + h, cy - v / 3, fill=col)
    c.create_line(cx - h, cy + v / 3, cx + h, cy + v / 3, fill=col)
    c.create_line(cx - h + 3, cy - v, cx - h + 3, cy + v, fill=col)
    c.create_line(cx + h - 3, cy - v, cx + h - 3, cy + v, fill=col)


def _family(root, *names):
    try:
        fams = set(tkfont.families(root))
    except Exception:
        fams = set()
    for n in names:
        if n in fams:
            return n
    return names[-1]


class GridWindow:
    """Окно-схема 4x6: сердце и мешки 500, лучшие 3 пронумерованы.

    Всегда поверх, перетаскивается за любое место, позиция сообщается через
    on_move(x, y) после перетаскивания."""

    W = 404
    CW, CH = 64, 56
    PAD = 10

    def __init__(self, master, title='Dark Carnival — схема поля', on_close=None, on_move=None):
        self.on_close = on_close
        self.on_move = on_move
        self.win = tk.Toplevel(master)
        self.win.withdraw()
        self.win.title(title)
        self.win.configure(bg=BG)
        self.win.resizable(False, False)
        self.win.protocol('WM_DELETE_WINDOW', self._close)
        self.win.bind('<Escape>', self._close, add='+')

        ui = _family(self.win, 'Segoe UI', 'DejaVu Sans', 'TkDefaultFont')
        mono = _family(self.win, 'Consolas', 'DejaVu Sans Mono', 'TkFixedFont')
        self.f_title = (ui, 13, 'bold')
        self.f_detail = (ui, 9)
        self.f_brand = (ui, 9, 'bold')
        self.f_badge = (ui, 8, 'bold')
        self.f_num = (ui, 12, 'bold')
        self.f_slot = (mono, 7)
        self.f_bag = (ui, 7, 'bold')
        self.f_q = (ui, 9, 'bold')
        self.f_conf = (ui, 7, 'bold')

        W = self.W
        # шапка: бренд + значки состояния
        self.head = tk.Canvas(self.win, width=W, height=28, bg=BG, highlightthickness=0)
        self.head.pack(fill='x')
        # статус: крупная строка + подробности + полоска волн
        self.stat_cv = tk.Canvas(self.win, width=W, height=56, bg=BG, highlightthickness=0)
        self.stat_cv.pack(fill='x')
        # поле
        gw = self.CW * COLS + 2 * self.PAD
        gh = self.CH * ROWS + 8
        self.cv = tk.Canvas(self.win, width=gw, height=gh, bg=BG, highlightthickness=0)
        self.cv.pack()
        self.stat = tk.Label(self.win, text='', bg=BG, fg=_DIM, font=self.f_slot[:1] + (8,), anchor='w', justify='left', wraplength=W - 24)
        self.stat.pack(fill='x', padx=self.PAD + 2, pady=(2, 0))
        self.hint = tk.Label(self.win, text='F8 — мышь / пауза   •   Esc — выход   •   окно можно тащить',
                             bg=BG, fg=_DIM, font=(ui, 8), anchor='w', wraplength=W - 24, justify='left')
        self.hint.pack(fill='x', padx=self.PAD + 2, pady=(0, 8))

        # перетаскивание за любое место (bind на Toplevel ловит и дочерние виджеты)
        self._drag = None
        self._known_pos = None
        self._cfg_job = None
        self.win.bind('<ButtonPress-1>', self._drag_start, add='+')
        self.win.bind('<B1-Motion>', self._drag_move, add='+')
        self.win.bind('<ButtonRelease-1>', self._drag_end, add='+')
        self.win.bind('<Configure>', self._on_configure, add='+')
        self.win.configure(cursor='fleur')

        self.win.update_idletasks()
        self.hwnd = None
        if IS_WIN:
            try:
                from ctypes import wintypes
                u = ctypes.windll.user32
                u.GetParent.argtypes = [wintypes.HWND]
                u.GetParent.restype = wintypes.HWND
                self.hwnd = int(u.GetParent(self.win.winfo_id()) or self.win.winfo_id())
            except Exception:
                self.hwnd = None
        self.hidden_from_capture = _exclude_from_capture(self.win)
        self._key = None
        self._topmost_at = 0.0
        self._draw_head(False, False)

    # --- окно ---------------------------------------------------------------
    def _close(self, *_):
        if self.on_close:
            self.on_close()
        else:
            self.destroy()

    def size(self):
        self.win.update_idletasks()
        return self.win.winfo_reqwidth(), self.win.winfo_reqheight()

    def _pos(self):
        m = re.match(r'\d+x\d+([+-]-?\d+)([+-]-?\d+)', self.win.geometry())
        if not m:
            return self.win.winfo_x(), self.win.winfo_y()
        return int(m.group(1).replace('+-', '-').lstrip('+')), int(m.group(2).replace('+-', '-').lstrip('+'))

    def place(self, x, y):
        vx, vy, vw, vh = _virtual_screen(self.win)
        w, h = self.size()
        x = min(max(int(x), vx), vx + vw - min(w, 80))
        y = min(max(int(y), vy), vy + vh - min(h, 60))
        self.win.geometry(f'+{x}+{y}')
        self._known_pos = (x, y)

    def show(self):
        try:
            if IS_WIN:
                from .overlay import _apply_ex_style, _hwnd_of, _show_no_activate, WS_EX_NOACTIVATE
                self.win.update_idletasks()
                self.hwnd = _hwnd_of(self.win)
                if not (_apply_ex_style(self.hwnd, WS_EX_NOACTIVATE) & WS_EX_NOACTIVATE
                        and _show_no_activate(self.hwnd)):
                    raise RuntimeError('Не удалось показать схему без переключения фокуса')
            else:
                self.win.attributes('-topmost', True)
                self.win.deiconify()
            self._key = None
            self._topmost_at = 0.0
        except tk.TclError:
            pass

    def configure_studio(self, cfg):
        from . import studio
        self._studio_cfg = cfg
        self.win.title('Dark Carnival Studio · Поле')
        self.win.configure(bg=studio.BG)
        for canvas in (self.head,self.stat_cv,self.cv):
            canvas.configure(bg=studio.BG)
        self.stat.configure(bg=studio.BG,fg=studio.DIM)
        self.hint.configure(bg=studio.BG,fg=studio.DIM,
                            text=f'{cfg.get("binds",{}).get("pause","F8")} · пауза    /    перетащите за любую область')
        self._key = None

    def _render_studio(self, res, paused, extra):
        from . import studio, visual
        labels, picks, mode = view(res)
        marker_mode = getattr(self,'marker_mode','loot')
        labels = [v if v == HEART and marker_mode != 'bags' or v == BIG and marker_mode != 'heart' else None
                  for v in labels]
        opened = tuple(getattr(res,'opened',()))
        picks = [k for k in picks if labels[k] == BIG and k not in opened]
        conf = getattr(res,'conf',())
        states = visual.progress(res) if res is not None else ()
        title, detail, color = _status(res, paused)
        key = (tuple(labels), opened, tuple(picks), tuple(round(c,2) for c in conf),
               title,detail,color,states,extra)
        if key == self._key:
            return
        self._key = key
        self.head.delete('all')
        studio.text(self.head,12,14,'DARK CARNIVAL   /   ПОЛЕ',11,studio.ROSE,True)
        studio.text(self.head,self.W-13,14,'4 × 6',11,studio.DIM,True,'e')
        self.stat_cv.delete('all')
        studio.box(self.stat_cv,9,0,self.W-18,54,studio.PANEL,10)
        studio.text(self.stat_cv,17,17,title,15,studio.TEXT,True)
        studio.text(self.stat_cv,17,34,detail,10,studio.DIM)
        visual.draw_progress(self.stat_cv,states,17,47,self.W-36)
        self.cv.delete('all')
        for k,lab in enumerate(labels):
            row,col = divmod(k,6)
            x,y = self.PAD+col*self.CW,4+row*self.CH
            color = studio.ROSE if lab==HEART else studio.GOLD if lab==BIG else studio.DIM
            bg = '#3b2232' if lab==HEART else '#362a26' if lab==BIG else studio.PANEL
            studio.box(self.cv,x+2,y+2,self.CW-4,self.CH-4,bg,9,outline=studio.EDGE)
            studio.text(self.cv,x+7,y+9,str(k+1),8,studio.DIM)
            if k in opened:
                studio.text(self.cv,x+32,y+26,'×',16,studio.DIM,True,'center')
            elif lab:
                symbol = ('?' if mode != 'reveal' and k<len(conf) and conf[k]<.6 else '♥' if lab==HEART else '500')
                studio.text(self.cv,x+32,y+26,symbol,18,color,True,'center')
                if mode != 'reveal' and k<len(conf):
                    studio.text(self.cv,x+32,y+44,f'{conf[k]:.0%}' if conf[k]>=.6 else '?',9,color,True,'center')
                if k in picks:
                    studio.text(self.cv,x+54,y+10,str(picks.index(k)+1),12,studio.MINT,True,'e')
        self.stat.configure(text=extra)

    def hide(self):
        try:
            self.win.withdraw()
        except tk.TclError:
            pass

    def destroy(self):
        try:
            if self._cfg_job:
                self.win.after_cancel(self._cfg_job)
                self._cfg_job = None
            self.win.destroy()
        except Exception:
            pass

    def _drag_start(self, e):
        x, y = self._pos()
        self._drag = (e.x_root - x, e.y_root - y, False)

    def _drag_move(self, e):
        if not self._drag:
            return
        dx, dy, _ = self._drag
        self._drag = (dx, dy, True)
        self.win.geometry(f'+{e.x_root - dx}+{e.y_root - dy}')

    def _drag_end(self, e):
        d, self._drag = self._drag, None
        if d and d[2]:
            self._report_pos()

    def _on_configure(self, e):
        # окно сдвинули за родной заголовок — сообщим после паузы
        if e.widget is not self.win or self._drag:
            return
        if self._cfg_job:
            self.win.after_cancel(self._cfg_job)
        self._cfg_job = self.win.after(600, self._report_pos)

    def _report_pos(self):
        self._cfg_job = None
        try:
            if self.win.state() != 'normal':
                return
            pos = self._pos()
        except tk.TclError:
            return
        if pos == self._known_pos:
            return
        self._known_pos = pos
        if self.on_move:
            try:
                self.on_move(*pos)
            except Exception:
                pass

    def _keep_on_top(self):
        if time.monotonic() - self._topmost_at <= 1.0:
            return
        self._topmost_at = time.monotonic()
        if IS_WIN:
            from .overlay import _set_pos, SWP_KEEP
            _set_pos(self.hwnd, 0, 0, 0, 0, SWP_KEEP)

    # --- рисование ----------------------------------------------------------
    def _badge(self, c, x_right, y, text, fill, fg, lock=False):
        f = tkfont.Font(font=self.f_badge)
        pad = 22 if lock else 8
        w = f.measure(text) + pad + 8
        _round_rect(c, x_right - w, y, x_right, y + 18, 8, fill=fill, outline='')
        c.create_text(x_right - 8, y + 9, text=text, anchor='e', fill=fg, font=self.f_badge)
        if lock:
            lx, ly = x_right - w + 12, y + 10
            c.create_arc(lx - 3.5, ly - 8, lx + 3.5, ly - 1, start=0, extent=180, style='arc', outline=fg, width=2)
            c.create_line(lx - 3.5, ly - 4.5, lx - 3.5, ly - 1, fill=fg, width=2)
            c.create_line(lx + 3.5, ly - 4.5, lx + 3.5, ly - 1, fill=fg, width=2)
            c.create_rectangle(lx - 5, ly - 2, lx + 5, ly + 5, fill=fg, outline='')
        return x_right - w - 6

    def _draw_head(self, locked, paused):
        c = self.head
        c.delete('all')
        W = self.W
        # маленький ромб-«маска» карнавала
        cx, cy = self.PAD + 7, 14
        c.create_polygon(cx, cy - 7, cx + 7, cy, cx, cy + 7, cx - 7, cy, fill=GOLD, outline='')
        c.create_polygon(cx, cy - 3, cx + 3, cy, cx, cy + 3, cx - 3, cy, fill=PURPLE, outline='')
        c.create_text(cx + 13, cy, text='DARK CARNIVAL', anchor='w', fill=GOLD, font=self.f_brand)
        x = W - self.PAD
        if paused:
            x = self._badge(c, x, 5, 'ПАУЗА', '#4b3a63', FG)
        if locked:
            x = self._badge(c, x, 5, 'мышь заблокирована · F8', '#6a1435', '#ffd6e0', lock=True)
        c.create_line(self.PAD, 27, W - self.PAD, 27, fill=_EDGE)

    def _draw_status(self, head, detail, col, res):
        c = self.stat_cv
        c.delete('all')
        W, P = self.W, self.PAD
        _round_rect(c, P, 6, W - P, 52, 10, fill=_PANEL, outline=_mix(col, BG, 0.55))
        c.create_rectangle(P + 1, 14, P + 5, 44, fill=col, outline='')
        c.create_text(P + 14, 20, text=head, anchor='w', fill=col, font=self.f_title)
        c.create_text(P + 14, 40, text=detail, anchor='w', fill=_mix(FG, BG, 0.25), font=self.f_detail)
        if res is not None and res.phase == SHUFFLE and not getattr(res, 'finished', False):
            n, m = _wave(res)
            r, gap = 5, 15
            x0 = W - P - 12 - (m - 1) * gap
            for i in range(m):
                x = x0 + i * gap
                if i < n - 1 or (i == n - 1 and not getattr(res, 'in_burst', False)):
                    c.create_oval(x - r, 20 - r, x + r, 20 + r, fill=GOLD, outline='')
                elif i == n - 1:
                    c.create_oval(x - r - 2, 20 - r - 2, x + r + 2, 20 + r + 2, fill='', outline=GOLD, width=2)
                    c.create_oval(x - r + 1, 20 - r + 1, x + r - 1, 20 + r - 1, fill=GOLD, outline='')
                else:
                    c.create_oval(x - r, 20 - r, x + r, 20 + r, fill='', outline=_DIM, width=1)

    def render(self, res, paused=False, extra=''):
        if hasattr(self,'_studio_cfg'):
            self._keep_on_top()
            self._render_studio(res, paused and not getattr(res,'has_answer',False), extra)
            return
        self._keep_on_top()
        labels, picks, mode = view(res)
        if getattr(self, 'marker_mode', None) == 'bags':
            labels = [item if item == BIG else None for item in labels]
        paused = bool(paused or getattr(res, 'paused', False)) and not getattr(res, 'has_answer', False)
        locked = bool(res is not None and getattr(res, 'mouse_locked', False))
        head, detail, col = _status(res, paused)
        if getattr(self, 'marker_mode', None) in ('loot', 'bags') and res is not None:
            count = sum(label == BIG and k not in res.opened for k, label in enumerate(labels))
            if mode == 'reveal':
                detail = f'Мешки 500: {count}'
            elif mode == 'answer' and not picks and not paused:
                detail = 'Нет уверенных меток 500' if count else 'Нет доступных мешков 500'
        if head == 'ПАУЗА':
            head, detail = 'ожидание мини-игры', 'на паузе — F8, чтобы продолжить'
        opened = tuple(res.opened) if res is not None else ()
        raw_conf = getattr(res, 'conf', None) if res is not None else None
        try:
            conf = list(raw_conf) if raw_conf is not None else []
        except TypeError:
            conf = []
        avg = overall_conf(res, labels, opened, mode) if res is not None else None
        stat = extra
        if res is not None:
            n, m = _wave(res)
            stat = f'ящики {res.crates}/24  ·  волны {res.bursts}/{m}'
            if avg is not None:
                stat += f'  ·  уверенность {conf_text(avg)}'
            if extra:
                stat += f'  ·  {" ".join(str(extra).split())}'
        key = (tuple(labels), tuple(picks), mode, head, detail, col, stat, opened, locked, paused,
               _conf_cache_key(conf), res.phase if res else None, getattr(res, 'in_burst', None),
               getattr(res, 'bursts', None))
        if key == self._key:
            return
        self._key = key
        self._draw_head(locked, paused)
        self._draw_status(head, detail, col, res)
        self.stat.config(text=stat)
        self._draw_grid(labels, picks, mode, opened, conf, res)

    def _draw_grid(self, labels, picks, mode, opened, conf, res):
        c = self.cv
        c.delete('all')
        P = self.PAD
        hidden_crates = mode == 'hidden' and res is not None and res.phase in (DROP, SHUFFLE)
        # сначала фон и обычные ячейки, затем выбранные — чтобы свечение было сверху
        order = [k for k in range(N_SLOTS) if k not in picks] + [k for k in picks]
        for k in order:
            r, cc = divmod(k, COLS)
            x0, y0 = P + cc * self.CW + 2, r * self.CH + 4
            x1, y1 = x0 + self.CW - 4, y0 + self.CH - 4
            mx = (x0 + x1) / 2 - 2
            lab = labels[k]
            is_open = k in opened
            is_pick = k in picks and not is_open
            # уверенность показываем только для реальных меток (не в REVEAL)
            cval = None
            if mode != 'reveal' and not is_open and lab in (HEART, BIG):
                cval = _conf_at(conf, k)
            low = cval is not None and cval < LOW_CONF
            my = (y0 + y1) / 2 + 1 - (6 if cval is not None else 0)
            fill, outline, width = BG2, _EDGE, 1
            if lab == HEART:
                fill = '#3a0f24'
            elif lab == BIG:
                fill = '#33230e'
            if mode == 'reveal' and lab in (HEART, BIG):
                fill = _mix(fill, BG2, 0.35)
            if is_open:
                fill, outline = _CELL_OPEN, '#24172f'
            if is_pick:
                glow = RED if lab == HEART else GOLD
                _round_rect(c, x0 - 2, y0 - 2, x1 + 2, y1 + 2, 9, fill='', outline=_mix(glow, BG, 0.6), width=3)
                outline, width = glow, 2
            _round_rect(c, x0, y0, x1, y1, 8, fill=fill, outline=outline, width=width)
            c.create_text(x1 - 4, y1 - 3, text=str(k), anchor='se', font=self.f_slot,
                          fill=_mix(MUTED, BG, 0.45 if not is_open else 0.7))
            dim = 0.72 if is_open else (0.45 if low else (0.15 if mode == 'reveal' else 0.0))
            size = 26 if cval is not None else (28 if mode == 'reveal' else 31)
            if lab == HEART:
                draw_heart(c, mx, my, size, fill=_mix(RED, fill, dim), outline=_mix(_HEART_DARK, fill, dim),
                           shine=dim < 0.3)
            elif lab == BIG:
                draw_bag(c, mx, my, size, fill=_mix(_BAG, fill, dim), dark=_mix(_BAG_DARK, fill, dim),
                         tie=_mix(_BAG_TIE, fill, dim * 0.6), font=self.f_bag, shine=dim < 0.3)
            elif hidden_crates and not is_open:
                draw_crate(c, mx, my, 22, '#4a3366')
            if cval is not None:
                # полоска силы уверенности внизу ячейки + процент слева от индекса
                col = conf_color(cval)
                bx0, bx1 = x0 + 8, x0 + 45
                by0, by1 = y1 - 7, y1 - 4
                c.create_rectangle(bx0, by0, bx1, by1, fill=_CONF_TRACK, outline='', width=0,
                                   tags=('conf-track',))
                fill_x = bx0 + (bx1 - bx0) * cval
                if fill_x > bx0:
                    c.create_rectangle(bx0, by0, fill_x, by1, fill=col, outline='', width=0,
                                       tags=('conf-bar',))
                c.create_text(x0 + 7, y1 - 9, text=conf_text(cval), anchor='sw', fill=col,
                              font=self.f_conf, tags=('conf-text',))
            if low and not is_open:
                c.create_oval(x1 - 17, y0 + 3, x1 - 3, y0 + 17, fill='#3b2a10', outline=GOLD, width=1)
                c.create_text(x1 - 10, y0 + 10, text='?', font=self.f_q, fill=GOLD)
            if is_open:
                xc = '#7a3a52'
                c.create_line(x0 + 9, y0 + 9, x1 - 9, y1 - 9, fill=xc, width=3, capstyle='round')
                c.create_line(x0 + 9, y1 - 9, x1 - 9, y0 + 9, fill=xc, width=3, capstyle='round')
            if is_pick:
                n = picks.index(k) + 1
                bf, tf = (RED, '#ffffff') if lab == HEART else (GOLD, '#2a1600')
                bx, by, br = x0 + 7, y0 + 7, 12
                c.create_oval(bx - br, by - br, bx + br, by + br, fill=bf, outline=BG, width=2)
                c.create_text(bx, by, text=str(n), font=self.f_num, fill=tf)
