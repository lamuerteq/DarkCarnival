"""Single-window Studio navigation and toolbar glyphs."""
import math

from .settings_widgets import Control, RAISED, SELECTED, PINK
from .studio import DIM, EDGE, TEXT


class History:
    def __init__(self, start):
        self.pages = [start]
        self.index = 0

    @property
    def current(self):
        return self.pages[self.index]

    def go(self, page):
        if page != self.current:
            self.pages[self.index+1:] = [page]
            self.index += 1

    def available(self, step):
        return 0 <= self.index + step < len(self.pages)

    def step(self, direction):
        if self.available(direction):
            self.index += direction


class IconButton(Control):
    def __init__(self, parent, glyph, action, hint, *, enabled=lambda: True, selected=lambda: False):
        self.glyph, self.command, self.hint = glyph, action, hint
        self.enabled, self.selected = enabled, selected
        super().__init__(parent, 36, 34)
        self.bind('<Enter>', lambda _: self.hint(True), add='+')
        self.bind('<Leave>', lambda _: self.hint(False), add='+')
        self.bind('<FocusIn>', lambda _: self.hint(True), add='+')
        self.bind('<FocusOut>', lambda _: self.hint(False), add='+')
        self.paint()

    def activate(self, x=None):
        if self.enabled():
            self.command()

    def paint(self):
        active = self.enabled()
        picked = self.selected()
        hover = active and (self.hover or self.focused)
        self.configure(cursor='hand2' if active else '', takefocus=active)
        self.frame(RAISED if hover else SELECTED if picked else self.cget('bg'),
                   EDGE if hover or picked else '')
        color = PINK if picked else TEXT if hover else DIM if active else '#555a6c'
        def line(*points):
            self.create_line(*points, fill=color, width=1.8, joinstyle='round', capstyle='round')
        if self.glyph in ('back','forward'):
            direction = -1 if self.glyph=='back' else 1
            line(18-direction*7,17,18+direction*6,17)
            line(18+direction,12,18+direction*6,17,18+direction,22)
        elif self.glyph=='home':
            line(10,17,18,10,26,17)
            line(12,16,12,24,16,24,16,20,20,20,20,24,24,24,24,16)
        elif self.glyph=='tray':
            line(18,8,18,18)
            line(14,14,18,18,22,14)
            line(10,19,10,25,26,25,26,19)
        elif self.glyph=='update':
            self.create_oval(9,8,27,26,outline=PINK,width=1.5)
            line(18,22,18,12)
            line(14,16,18,12,22,16)
        elif self.glyph=='settings':
            points = []
            for j in range(32):
                radius = 8.5 if j % 4 in (1,2) else 6.6
                a = j*math.pi/16
                points.extend((18+math.cos(a)*radius,17+math.sin(a)*radius))
            self.create_polygon(*points, fill='', outline=color, width=1.35)
            self.create_oval(15.5,14.5,20.5,19.5,outline=color,width=1.35)
