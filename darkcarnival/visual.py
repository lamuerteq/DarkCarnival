"""Общие настройки, индикаторы и повторное использование Canvas без зависимости от Tk."""
from __future__ import annotations

import math
import time
from typing import NamedTuple


BG, BG2, PANEL, EDGE = '#171310', '#231a15', '#30231b', '#735740'
FG, MUTED, DIM = '#f4e7d3', '#c3ac92', '#937e6d'
RED, GOLD, GREEN, LIGHT_GREEN = '#ed7768', '#eec567', '#9ac89c', '#bad7a8'
CONF_LOW = '#ee8d76'
BLUE, BRONZE = '#9bb9c6', '#c8925a'
VELVET, INK = '#49221f', '#1b130d'
LOW_CONF, CONF_GOOD, CONF_HIGH = .60, .75, .90


class Size(NamedTuple):
    cw: int
    ch: int
    pad: int
    font: int  # пиксели, независимо от системного DPI
    border: int


SIZES = {
    'minimal': Size(48, 42, 5, 10, 2),
    'compact': Size(56, 49, 7, 11, 2),
    'normal': Size(64, 56, 10, 13, 3),
    'large': Size(80, 70, 13, 16, 3),
}


def ui_options(cfg):
    ui = cfg.get('ui', cfg) if isinstance(cfg, dict) else None
    return dict(ui) if isinstance(ui, dict) else {}


def size(ui, window):
    name = str(ui.get(window + '_size', ui.get('size', ui.get('ui_scale', 'normal')))).lower()
    return SIZES.get(name, SIZES['normal'])


# Базовая палитра остаётся общей с существующими публичными константами окон.
THEMES = {
    'dark': {},
    'high_contrast': {
        BG: '#000000', BG2: '#141414', PANEL: '#080808', EDGE: '#aaaaaa',
        MUTED: '#eeeeee', DIM: '#bcbcbc', FG: '#ffffff', GOLD: '#ffff00', RED: '#ff627d',
        BLUE: '#80dfff', BRONZE: '#ffffff', GREEN: '#57ff7a',
        LIGHT_GREEN: '#ccff99', VELVET: '#242424', CONF_LOW: '#ff8392',
    },
    'colorblind': {
        RED: '#ff8945', GREEN: '#56b4e9', GOLD: '#f0e442', BRONZE: '#e6b796',
        LIGHT_GREEN: '#9fe3ff', CONF_LOW: '#ff9970',
    },
    'light': {
        BG: '#f6eee2', BG2: '#fffaf3', PANEL: '#eee0cc', EDGE: '#a38263',
        MUTED: '#614c3b', DIM: '#705a48', FG: '#271b14', GOLD: '#855606', RED: '#a42d21',
        BRONZE: '#86502d', GREEN: '#28643e', BLUE: '#365d73', VELVET: '#edd0c5',
        LIGHT_GREEN: '#416d37', CONF_LOW: '#a8432e', INK: '#ffffff',
    },
}


def palette(ui):
    name = str(ui.get('theme', 'dark')).lower().replace('-', '_')
    return THEMES.get('high_contrast' if name == 'contrast' else name, THEMES['dark'])


def mix(c1, c2, amount):
    """Interpolate two Tk colors in #rrggbb form."""
    rgb = []
    for i in (1, 3, 5):
        a, b = int(c1[i:i + 2], 16), int(c2[i:i + 2], 16)
        rgb.append(f'{round(a + (b - a) * amount):02x}')
    return '#' + ''.join(rgb)


def draw_mask(cv, x, y, size, colors=None):
    """A small engraved carnival mask, shared by the launcher and grid."""
    colors = colors or {}

    def polygon(points, fill, outline=''):
        cv.create_polygon(*(v for px, py in points for v in (x + px * size, y + py * size)),
                          fill=colors.get(fill, fill), outline=colors.get(outline, outline))

    polygon(((0, -1), (.88, -.52), (.88, .52), (0, 1), (-.88, .52), (-.88, -.52)),
            VELVET, BRONZE)
    polygon(((-.7, -.37), (-.37, -.17), (0, -.32), (.37, -.17), (.7, -.37),
             (.53, .34), (0, .66), (-.53, .34)), GOLD)
    for sign in (-1, 1):
        polygon(((sign * .08, .16), (sign * .55, -.03), (sign * .42, .26)), INK)
    polygon(((0, -.78), (.13, -.62), (0, -.46), (-.13, -.62)), GOLD)


def loot(label):
    return {'big_gold': 'big', 'small': 'small_bag', 'other': 'unknown'}.get(label, label)


def lost_slots(res):
    slots = getattr(res, 'lost_slots', None) or ()
    if getattr(res, 'position_lost', False) and not slots:
        return frozenset(range(24))
    return frozenset(slots)


def top_picks(res, labels):
    unavailable = lost_slots(res).union(getattr(res, 'opened', None) or ())
    picks = []
    for k in getattr(res, 'picks', None) or ():
        if (k not in unavailable and k not in picks and 0 <= k < len(labels)
                and loot(labels[k]) in ('heart', 'big')):
            picks.append(k)
            if len(picks) == 3:
                break
    return picks


def clamp_conf(conf):
    try:
        v = float(conf)
    except (TypeError, ValueError, OverflowError):
        return None
    return min(1., max(0., v)) if math.isfinite(v) else None


def conf_color(conf, lost=False):
    c = clamp_conf(conf)
    if lost or c is None:
        return MUTED
    if c >= CONF_HIGH:
        return GREEN
    if c >= CONF_GOOD:
        return LIGHT_GREEN
    if c >= LOW_CONF:
        return GOLD
    return CONF_LOW


def conf_text(conf, lost=False):
    if lost:
        return '—'
    c = clamp_conf(conf)
    if c is None or c < LOW_CONF:
        return '?'
    # Округление не должно переносить значение в следующий цветовой диапазон.
    pct = round(c * 100)
    if c < CONF_GOOD:
        return f'~{min(74, pct)}%'
    return f'{min(89, pct) if c < CONF_HIGH else pct}%'


def conf_key(conf):
    c = clamp_conf(conf)
    return None if c is None else (round(c * 100), conf_color(c))


def lock_text(res):
    try:
        seconds = float(getattr(res, 'lock_remaining', None))
    except (TypeError, ValueError):
        return ''
    return f'{max(0.0, seconds):.1f} с' if math.isfinite(seconds) else ''


def lock_badge(res):
    if not getattr(res, 'mouse_locked', False):
        return ''
    return ' · '.join(filter(None, ('Блокировка', lock_text(res), 'F8')))


def progress(res):
    """Состояния сегментов: завершённые волны, текущая волна, ожидание."""
    total = max(1, int(getattr(res, 'bursts_expected', 7) or 7))
    done = max(0, int(getattr(res, 'bursts', 0) or 0))
    quality = getattr(res, 'wave_quality', None) or ()
    active = getattr(res, 'in_burst', False)
    return tuple((quality[i] if i < len(quality) else 'ok') if i < done else
                 'active' if i == done and active else 'pending' for i in range(total))


def motion_enabled(ui):
    return bool(ui.get('animations', True) and not ui.get('reduced_motion', False))


def pulse(ui, paused, now=None):
    """A soft, one-second pulse quantized for the live UI's existing ticks."""
    if paused or not motion_enabled(ui):
        return 0
    tick = int((time.monotonic() if now is None else now) * 10) % 10
    return min(tick, 10 - tick)


class Highlight:
    """Короткая подсветка при смене выбора; координаты всегда из текущего кадра."""

    def __init__(self):
        self.key = None
        self.until = 0.

    def step(self, key, ui, paused, now=None):
        now = time.monotonic() if now is None else now
        if key != self.key:
            self.key, self.until = key, now + .28 if key else 0.
        if paused or not motion_enabled(ui):
            self.until = 0.
        return min(7, max(0, round((self.until - now) * 25)))


def draw_progress(cv, states, x, y, width, step=0):
    if not states:
        return
    colors = {'ok': GREEN, 'degraded': BRONZE, 'lost': RED,
              'active': GOLD, 'pending': EDGE}
    stride = width / len(states)
    for i, state in enumerate(states):
        left = x + i * stride
        h = 2 + step * .45 if state == 'active' else 2
        cv.create_rectangle(left, y - h, left + stride - min(3, stride / 4), y + h,
                            width=0, fill=colors.get(state, colors['pending']),
                            tags=('wave', state))


class CanvasPool:
    """Устойчивые id по слоту, назначению и типу примитива. Скрываем лишние."""

    def __init__(self, canvas, colors):
        self.cv = canvas
        self.colors = colors
        self.items = {}
        self.visible = []
        self.reusable = hasattr(canvas, 'coords') and hasattr(canvas, 'itemconfigure')

    def begin(self):
        self.slot = None
        self.counts = {}
        self.order = []
        if not self.reusable and hasattr(self.cv, 'delete'):
            self.cv.delete('dc-pool')
        return self

    def end(self):
        if not self.reusable:
            return
        if self.visible == self.order:
            return
        used = set(self.order)
        for key in self.visible:
            if key not in used:
                ident, args, _ = self.items[key]
                self.cv.itemconfigure(ident, state='hidden', tags=())
                self.items[key] = ident, args, None
        if self.visible and hasattr(self.cv, 'tag_raise'):
            for key in self.order:
                self.cv.tag_raise(self.items[key][0])
        self.visible = self.order

    def __getattr__(self, name):
        if not name.startswith('create_'):
            raise AttributeError(name)
        create = getattr(self.cv, name)

        def draw(*args, **kw):
            for field in ('fill', 'outline'):
                if field in kw:
                    kw[field] = self.colors.get(kw[field], kw[field])
            if not self.reusable:
                kw['tags'] = (*kw.get('tags', ()), 'dc-pool')
                return create(*args, **kw)
            group = (self.slot, name, kw.get('tags', ('',))[0], tuple(kw))
            index = self.counts.get(group, 0)
            self.counts[group] = index + 1
            key = group, index
            self.order.append(key)
            if key in self.items:
                ident, coords, opts = self.items[key]
                if coords != args:
                    self.cv.coords(ident, *args)
                if opts is None:
                    self.cv.itemconfigure(ident, state='normal', **kw)
                elif opts != kw:
                    self.cv.itemconfigure(ident, **kw)
            else:
                ident = create(*args, **kw)
            self.items[key] = ident, args, kw
            return ident

        setattr(self, name, draw)
        return draw
