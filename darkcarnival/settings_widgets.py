"""Keyboard-accessible settings controls drawn in the Studio palette."""
import tkinter as tk

from .studio import BG, DIM, EDGE, GOLD, ROSE, SOFT, TEXT, box, text

RAISED = '#2c3040'
SELECTED = '#382231'
PINK = '#ff92a7'
INK = '#251320'


class Control(tk.Canvas):
    def __init__(self, parent, width, height):
        super().__init__(parent, width=width, height=height, bg=parent.cget('bg'),
                         highlightthickness=0, bd=0, takefocus=True, cursor='hand2')
        self.w, self.h = width, height
        self.hover = self.focused = False
        for event, attr, value in (('<Enter>', 'hover', True), ('<Leave>', 'hover', False),
                                   ('<FocusIn>', 'focused', True), ('<FocusOut>', 'focused', False)):
            self.bind(event, lambda _, a=attr, v=value: self.state_changed(a, v))
        self.bind('<Button-1>', self.mouse)
        for key in ('Return', 'space', 'Left', 'Right', 'Home', 'End'):
            self.bind(f'<{key}>', self.key)

    def state_changed(self, attr, value):
        setattr(self, attr, value)
        self.paint()

    def mouse(self, event):
        self.focus_set()
        self.activate(event.x)

    def key(self, event):
        if event.keysym in ('Return', 'space'):
            self.activate()
            return 'break'

    def frame(self, fill, outline='', radius=9):
        self.delete('all')
        box(self, 1, 1, self.w-2, self.h-2, fill, radius,
            outline=PINK if self.focused else outline)

    def watch(self, var):
        token = var.trace_add('write', lambda *_: self.paint())
        self.bind('<Destroy>', lambda _: var.trace_remove('write', token), add='+')


class Button(Control):
    def __init__(self, parent, title, command, width=130, height=34, *, primary=False,
                 icon='', selected=None):
        self.title, self.command = title, command
        self.primary, self.icon, self.selected = primary, icon, selected
        super().__init__(parent, width, height)
        self.paint()

    def activate(self, x=None):
        self.command()

    def paint(self):
        selected = self.selected is not None and self.selected()
        nav = self.selected is not None
        fill = ('#ff829a' if self.hover else ROSE) if self.primary else (
            SELECTED if selected else RAISED if self.hover else self.cget('bg') if nav else SOFT)
        self.frame(fill, '#583145' if selected else '' if nav or self.primary else EDGE)
        if self.icon:
            text(self, 14, self.h/2, self.icon, 12, PINK if selected else GOLD, True)
            text(self, 37, self.h/2, self.title, 13, TEXT if selected or self.hover else DIM, True)
        else:
            text(self, self.w/2, self.h/2, self.title, 13, INK if self.primary else TEXT, True, 'center')


class Switch(Control):
    def __init__(self, parent, var):
        self.var = var
        super().__init__(parent, 46, 27)
        self.watch(var)
        self.paint()

    def activate(self, x=None):
        self.var.set(not self.var.get())

    def paint(self):
        on = self.var.get()
        self.delete('all')
        if self.focused:
            self.create_line(13, 13, 33, 13, fill=PINK, width=24, capstyle='round')
        color = PINK if on and self.hover else ROSE if on else RAISED if self.hover else SOFT
        self.create_line(13, 13, 33, 13, fill=color, width=21, capstyle='round')
        x = 33 if on else 13
        self.create_oval(x-7, 6, x+7, 20, fill=TEXT if on else DIM, outline='')


class Segment(Control):
    def __init__(self, parent, var, options, width=288):
        self.var, self.options = var, options
        super().__init__(parent, width, 33)
        self.watch(var)
        self.paint()

    def index(self):
        return next((i for i,(code,_) in enumerate(self.options) if str(code) == self.var.get()), -1)

    def activate(self, x=None):
        count = len(self.options)
        selected = (self.index()+1) % count if x is None else min(count-1, max(0, x*count//self.w))
        self.var.set(self.options[selected][0])

    def key(self, event):
        if event.keysym in ('Left','Right'):
            i = (self.index() + (1 if event.keysym == 'Right' else -1)) % len(self.options)
            self.var.set(self.options[i][0])
            return 'break'
        return super().key(event)

    def paint(self):
        self.frame(BG, EDGE)
        width = (self.w-6)/len(self.options)
        for i,(_,label) in enumerate(self.options):
            x = 3+i*width
            active = i == self.index()
            if active:
                box(self, x+1, 3, width-2, self.h-6, SELECTED, 7)
            text(self, x+width/2, self.h/2, label, 12, PINK if active else DIM, active, 'center')


class Slider(Control):
    def __init__(self, parent, var, low, high, width=288):
        self.var, self.low, self.high = var, low, high
        super().__init__(parent, width, 30)
        self.bind('<B1-Motion>', lambda event: self.activate(event.x))
        self.watch(var)
        self.paint()

    def activate(self, x=None):
        if x is not None:
            fraction = max(0, min(1, (x-9)/(self.w-18)))
            self.var.set(round(self.low+(self.high-self.low)*fraction))

    def key(self, event):
        key = event.keysym
        if key in ('Left','Right','Home','End'):
            value = {'Home':self.low, 'End':self.high}.get(key, int(self.var.get()) + (1 if key == 'Right' else -1))
            self.var.set(max(self.low, min(self.high, value)))
            return 'break'
        return super().key(event)

    def paint(self):
        self.frame(self.cget('bg'))
        y = self.h/2
        x = 9 + (self.w-18)*(int(self.var.get())-self.low)/(self.high-self.low)
        self.create_line(9,y,self.w-9,y,fill=EDGE,width=5,capstyle='round')
        if x > 9:
            self.create_line(9,y,x,y,fill=ROSE,width=5,capstyle='round')
        self.create_oval(x-6,y-6,x+6,y+6,fill=TEXT,outline=PINK,width=1)
