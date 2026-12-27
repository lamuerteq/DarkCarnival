"""Studio settings, live preview, field calibration and round history."""
import copy
import os
import re
import tkinter as tk
from tkinter import filedialog
from pathlib import Path
import queue
import threading

import cv2
from PIL import Image, ImageTk

from . import __version__, hotkeys, install_update, overlay, telemetry, visual, vision
from .crate_tracker import TrackerState
from .session import Result
from .studio import BG, DIM, EDGE, GOLD, MINT, PANEL, ROSE, SOFT, TEXT, text
from .settings_widgets import Button, PINK, Segment, Slider, Switch

PAGES = (
    ('Визуал', '◆', 'Настройте метки, их движение и отдельную схему.'),
    ('Бинды', '⌘', 'Назначьте клавиши и сочетания для управления в Dota.'),
    ('Распознавание', '◎', 'Захват кадров, компенсация камеры и калибровка поля.'),
    ('Статистика', '▤', 'Отчёты последних раундов и качество захвата.'),
    ('Модель', '✦', 'Локальное обучение на проверенной разметке.'),
    ('Обновления', '↑', 'Версия Studio и проверка новых релизов.'),
)
UPDATES_PAGE = len(PAGES)-1


def dark_caption(win):
    """Keep the native title bar and request dark Windows chrome where supported."""
    if not overlay.IS_WIN:
        return
    import ctypes
    from ctypes import wintypes
    try:
        hwnd = overlay._hwnd_of(win)
        if not hwnd:
            return
        attr = ctypes.windll.dwmapi.DwmSetWindowAttribute
        attr.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        attr.restype = ctypes.c_long
        enabled = wintypes.BOOL(True)
        for key in (20,19):
            if attr(hwnd,key,ctypes.byref(enabled),ctypes.sizeof(enabled)) == 0:
                break
    except (OSError,AttributeError):
        pass


class Preferences:
    def __init__(self, app):
        self.app = app
        self.pending = copy.deepcopy(app.cfg)
        self.win = app.root
        self.vars, self.binds = {}, {}
        self.binding_rows = {}
        self.capturing = None
        self.color_editor = None
        self.calibration_tab = None
        self.info = tk.StringVar(self.win)
        self.tabs, self.nav = [], []
        self.current = None
        self.last_page = 0
        layout = self.panel = tk.Frame(app.body, width=960, height=618, bg=BG)
        side = tk.Frame(layout, bg='#15161f', width=176, height=618)
        side.place(x=0, y=0)
        tk.Frame(layout, bg=EDGE).place(x=175, y=0, width=1, relheight=1)
        self.label(side, 'РАЗДЕЛЫ', 10, DIM, True).place(x=20,y=21)
        self.heading = self.label(layout, '', 23, bold=True)
        self.heading.place(x=196, y=10)
        self.subtitle = self.label(layout, '', 12, DIM)
        self.subtitle.place(x=198, y=41)
        for i, ((title, glyph, _), build) in enumerate(zip(PAGES, (self.visual_tab, self.key_tab,
                                          self.engine_tab, self.history_tab, self.model_tab, self.updates_tab))):
            b = Button(side, title, lambda i=i: self.app.go(i), 155, 42, icon=glyph,
                       selected=lambda i=i: self.current == i)
            b.place(x=10, y=47+i*48)
            self.nav.append(b)
            area = tk.Frame(layout, width=740, height=512, bg=BG)
            self.tabs.append(area)
            build(area)
        self.label(side, 'Только локально', 11, DIM).place(x=20, y=580)
        tk.Frame(layout, bg=EDGE).place(x=196, y=576, width=740, height=1)
        self.status = self.label(layout, '', 12, MINT, textvariable=self.info, wraplength=548)
        self.status.place(x=198, y=596, anchor='w')
        Button(layout, 'Сохранить', self.save, width=142, height=33, primary=True).place(x=794, y=580)
        self.preview()

    @staticmethod
    def page_title(page):
        return 'Калибровка' if page == 'calibration' else PAGES[page][0]

    def select(self, page):
        if self.current == 'calibration' and self.calibration_tab is not None:
            self.calibration_tab.place_forget()
        elif self.current is not None:
            self.tabs[self.current].place_forget()
        self.current = page
        title = self.page_title(page)
        if page == 'calibration':
            self.calibration_tab.place(x=196, y=61)
            description = 'Укажите центры четырёх угловых ящиков на снимке.'
        else:
            self.last_page = page
            self.tabs[page].place(x=196, y=61)
            description = PAGES[page][2]
        self.heading.configure(text=title)
        self.subtitle.configure(text=description)
        for b in self.nav:
            b.paint()
        if title == 'Статистика':
            self.paint_history(reset=True)
        elif page == UPDATES_PAGE:
            self.update_status()

    def cycle(self):
        self.app.go((self.last_page+1) % len(self.tabs))

    @staticmethod
    def label(parent, value, size=13, color=TEXT, bold=False, **kw):
        return tk.Label(parent, text=value, font=('Segoe UI', -size, 'bold' if bold else 'normal'),
                        bg=parent.cget('bg'), fg=color, anchor='w', justify='left', bd=0, padx=0, pady=0, **kw)

    def card(self, parent, x, y, width, height, title, tag=''):
        c = tk.Frame(parent, width=width, height=height, bg=PANEL, highlightthickness=1,
                     highlightbackground=EDGE, bd=0)
        c.place(x=x, y=y)
        self.label(c, title, 14, bold=True).place(x=15, y=13)
        if tag:
            self.label(c, tag, 10, GOLD, True).place(x=width-16, y=17, anchor='ne')
        return c

    def separator(self, parent, y, width):
        tk.Frame(parent, bg=EDGE).place(x=15, y=y, width=width-30, height=1)

    def switch_row(self, parent, y, title, var, width=348):
        label = self.label(parent, title)
        label.place(x=16, y=y+13, anchor='w')
        label.bind('<Button-1>', lambda _: var.set(not var.get()))
        label.configure(cursor='hand2')
        Switch(parent, var).place(x=width-64, y=y)

    def variable(self, key, preview=False):
        value = self.pending[key]
        value_type = type(value)
        var = tk.BooleanVar(self.win,value) if value_type is bool else tk.StringVar(self.win,value)
        self.vars[key] = (var, value_type)
        if preview:
            var.trace_add('write', lambda *_: self.preview())
        return var

    def visual_tab(self, tab):
        appearance = self.card(tab, 0, 0, 348, 218, 'Оформление', 'ESP')
        opacity = self.variable('opacity', preview=True)
        self.label(appearance, 'Непрозрачность').place(x=16, y=43)
        self.opacity_label = self.label(appearance, f'{opacity.get()}%', 12, PINK, True)
        self.opacity_label.place(x=328, y=43, anchor='ne')
        opacity.trace_add('write', lambda *_: self.opacity_label.configure(text=f'{opacity.get()}%'))
        Slider(appearance, opacity, 45, 100, 316).place(x=15, y=62)
        self.label(appearance, 'Размер меток').place(x=16, y=98)
        Segment(appearance, self.variable('ui_scale', preview=True),
                (('compact','Компактный'), ('normal','Обычный'), ('large','Крупный')), 316).place(x=15, y=118)
        self.label(appearance, 'Палитра').place(x=16, y=157)
        Segment(appearance, self.variable('theme', preview=True),
                (('dark','Studio'), ('high_contrast','Контраст'), ('colorblind','Дальтонизм')), 316).place(x=15, y=177)
        motion = self.card(tab, 0, 231, 348, 281, 'Метки и схема', 'В ИГРЕ')
        for i,(key,title) in enumerate((('animations','Анимации'), ('trails','След обмена'),
                                       ('fade','Плавное исчезновение меток'), ('crown','Корона первого приоритета'),
                                       ('diagnostics','Подробный HUD'))):
            self.switch_row(motion, 43+i*33, title, self.variable(key, preview=True))
        self.separator(motion, 210, 348)
        self.grid = tk.BooleanVar(self.win,self.pending['display_mode']=='both')
        self.switch_row(motion, 220, 'Отдельная схема поля', self.grid)
        self.label(motion, 'Компактная панель 4 × 6 рядом с игрой', 11, DIM).place(x=16, y=252)
        preview = self.card(tab, 362, 0, 378, 512, 'Предпросмотр ESP', 'ПРИМЕР')
        self.canvas = tk.Canvas(preview, width=346, height=315, bg='#13151f',
                                highlightthickness=1, highlightbackground=EDGE, bd=0)
        self.canvas.place(x=14, y=44)
        self.label(preview, 'Цвет акцентов', 13, bold=True).place(x=15, y=378)
        self.swatches = {}
        for i,k in enumerate(('heart_color','bag_color')):
            x = 14+i*176
            Button(preview, 'Сердце' if i==0 else 'Мешки 500', lambda k=k: self.color(k),
                   width=134, height=36).place(x=x+36,y=406)
            swatch = tk.Canvas(preview, width=30, height=36, bg=PANEL, highlightthickness=0, cursor='hand2')
            swatch.place(x=x,y=406)
            swatch.bind('<Button-1>', lambda _, k=k: self.color(k))
            self.swatches[k] = swatch
        self.label(preview, 'Изменения появятся в игре после сохранения.', 11, DIM).place(x=15, y=473)

    def color(self, key):
        self.cancel_color()
        role = overlay.HEART_COLOR if key=='heart_color' else overlay.BIG_COLOR
        initial = overlay.colors_for(self.effective())[role]
        editor = self.color_editor = self.card(self.tabs[0],376,53,348,169,
                                               'Цвет сердца' if key=='heart_color' else 'Цвет мешков')
        value = tk.StringVar(editor,initial)
        entry = self.entry(editor,value)
        entry.place(x=16,y=47,width=104,height=32)
        def apply():
            hx = value.get().strip().lower()
            if not re.fullmatch(r'#[0-9a-f]{6}',hx) or hx==overlay.KEY:
                self.info.set('Введите цвет в формате #RRGGBB')
                return
            self.pending[key] = hx
            self.cancel_color()
            self.preview()
        for i,hx in enumerate(('#ff527d','#ffd276','#ff8e64','#abd7ff','#5fe3a1','#cca7ff','#f9f7f9')):
            c = tk.Canvas(editor,width=29,height=29,bg=PANEL,bd=0,highlightthickness=0,cursor='hand2')
            c.place(x=16+i*36,y=92)
            c.create_oval(3,3,26,26,fill=hx,outline=EDGE,width=2)
            c.bind('<Button-1>',lambda _, hx=hx: value.set(hx))
        Button(editor,'Применить',apply,width=104,height=32,primary=True).place(x=129,y=47)
        Button(editor,'Отмена',self.cancel_color,width=85,height=32).place(x=243,y=47)
        Button(editor,'Цвет палитры',lambda: self.reset_color(key),width=118,height=29).place(x=16,y=131)
        entry.bind('<Return>',lambda _: apply() or 'break')
        entry.focus_set()
        entry.selection_range(0,'end')

    def reset_color(self,key):
        self.pending[key] = ''
        self.cancel_color()
        self.preview()

    def cancel_color(self):
        if self.color_editor is not None:
            self.color_editor.destroy()
            self.color_editor = None
            return True
        return False

    @staticmethod
    def entry(parent,var):
        return tk.Entry(parent,textvariable=var,bg=BG,fg=PINK,insertbackground=TEXT,
                        selectbackground='#583145',selectforeground=TEXT,justify='center',
                        font=('Segoe UI',-13,'bold'),relief='flat',bd=4,highlightthickness=1,
                        highlightbackground=EDGE,highlightcolor=PINK)

    def effective(self):
        cfg = dict(self.app.cfg)
        for key in ('field_profiles','heart_color','bag_color'):
            cfg[key] = copy.deepcopy(self.pending[key])
        cfg.update({k: kind(v.get()) for k,(v,kind) in self.vars.items()})
        cfg['display_mode'] = 'both' if self.grid.get() else 'overlay'
        return cfg

    def preview(self):
        if not hasattr(self,'canvas'):
            return
        cv, cfg = self.canvas, self.effective()
        cv.delete('all')
        text(cv,17,20,'ИГРОВОЕ ПОЛЕ',10,DIM,True)
        for x in range(0,347,22):
            cv.create_line(x,126,x,315,fill='#232634')
        for y in range(126,316,22):
            cv.create_line(0,y,346,y,fill='#232634')
        res = Result(phase='settled',labels=['heart','big','big']+['other']*21,
                     conf=[.96,.89,.45]+[0.]*21,picks=[1],bursts=7,has_answer=True)
        coords = {0:(66,192),1:(182,208),2:(278,245)}
        state = TrackerState(coords,{k:26 for k in coords},3,None)
        colors = overlay.colors_for(cfg)
        pool = visual.CanvasPool(cv,colors).begin()
        specs = overlay.marker_specs(res,state,'loot')
        if cfg['trails'] and cfg['animations']:
            specs[0]['trail'] = [(26,247),(36,230),(50,215)]
        diag = '12/19 мс   CPU 6%   210 МБ' if cfg['diagnostics'] else ''
        overlay._draw_hud(pool, overlay._hud_state(res,'loot',False,'60 FPS',diagnostics=diag),
                          (346,315),0,overlay.ui_scale(cfg))
        overlay.draw_markers(pool,specs,viewport=(346,315),scale=overlay.ui_scale(cfg),crown=cfg['crown'])
        pool.end()
        text(cv,17,299,f'Непрозрачность в игре: {cfg["opacity"]}%',11,DIM)
        for k,role in (('heart_color',overlay.HEART_COLOR),('bag_color',overlay.BIG_COLOR)):
            swatch = self.swatches[k]
            swatch.delete('all')
            swatch.create_oval(4,7,25,28,fill=colors[role],outline=EDGE,width=2)

    def key_tab(self, tab):
        card = self.card(tab, 0, 0, 740, 416, 'Управление в игре', 'СОЧЕТАНИЯ')
        for i, action in enumerate(hotkeys.ACTIONS):
            y = 44+i*47
            self.label(card, f'{i+1:02}', 11, GOLD, True).place(x=18, y=y+17, anchor='w')
            self.label(card, action.title, 14).place(x=54, y=y+17, anchor='w')
            var = self.binds[action.key] = tk.StringVar(self.win,self.pending['binds'][action.key])
            entry = self.entry(card,var)
            entry.place(x=426, y=y+1, width=138, height=32)
            button = Button(card,'Назначить',lambda v=var: self.listen(v),width=128)
            button.place(x=592,y=y)
            self.binding_rows[str(var)] = entry, button
            if i < len(hotkeys.ACTIONS)-1:
                self.separator(card, y+40, 740)
        Button(card,'Сбросить бинды',self.reset_keys,width=150,height=31).place(x=17,y=368)
        hint = self.card(tab, 0, 430, 740, 82, 'F8 всегда освобождает мышь')
        self.label(hint,'Примеры: Ctrl+F9, Shift+G, F11 или Off. Новый бинд паузы применяется после перезапуска трекера.',
                   12,DIM,wraplength=702).place(x=15,y=40)

    def listen(self, var):
        entry, button = self.binding_rows[str(var)]
        if self.capturing is not None and self.capturing[0] is entry:
            self.cancel_capture()
            return
        self.cancel_capture()
        def capture(event):
            if event.keysym == 'Escape':
                self.cancel_capture()
                return 'break'
            key = hotkeys.from_event(event)
            if key:
                var.set(key)
                self.cancel_capture()
                self.info.set(f'Назначено: {key} · нажмите «Сохранить»')
            return 'break'
        key_id = entry.bind('<KeyPress>',capture,add='+')
        def check_focus():
            if (self.capturing is not None and self.capturing[0] is entry
                    and self.win.focus_get() not in (entry,button)):
                self.cancel_capture()
        focus_id = entry.bind('<FocusOut>',lambda _: entry.after_idle(check_focus),add='+')
        self.capturing = entry, button, key_id, focus_id
        entry.configure(bg='#332331')
        button.title = 'Отмена · Esc'
        button.paint()
        self.info.set('Нажмите клавишу или сочетание · Esc — отмена')
        entry.focus_set()

    def cancel_capture(self):
        if self.capturing is None:
            return False
        entry, button, key_id, focus_id = self.capturing
        self.capturing = None
        entry.unbind('<KeyPress>',key_id)
        entry.unbind('<FocusOut>',focus_id)
        entry.configure(bg=BG)
        button.title = 'Назначить'
        button.paint()
        self.info.set('')
        return True

    def reset_keys(self):
        for k,v in self.binds.items():
            v.set(hotkeys.DEFAULTS[k])

    def engine_tab(self, tab):
        card = self.card(tab,0,0,740,294,'Захват и обработка','ПРОИЗВОДИТЕЛЬНОСТЬ')
        self.label(card,'Предел кадров/с').place(x=16,y=52)
        Segment(card,self.variable('fps'),tuple((n,str(n)) for n in (30,45,60,90)),336).place(x=387,y=43)
        self.separator(card,91,740)
        for i,(key,title) in enumerate((('adaptive_fps','Адаптивная нагрузка'),
                    ('rewind','Восстановление из буфера кадров'),('stabilize_camera','Компенсация сдвига камеры'),
                    ('auto_calibrate','Автокалибровка поля'))):
            y = 101+i*43
            self.switch_row(card,y,title,self.variable(key),740)
            if i < 3:
                self.separator(card,y+35,740)
        calibration = self.card(tab,0,308,740,170,'Калибровка поля','4 УГЛА')
        self.label(calibration,'Используйте последний кадр выбора или откройте\nснимок игрового поля. Профиль сохраняется\nдля текущего соотношения сторон.',13,DIM).place(x=16,y=46)
        Button(calibration,'Указать 4 угла',self.calibrate,width=162,primary=True).place(x=557,y=61)
        self.label(calibration,'Настройки захвата и профиль применяются при следующем запуске трекера.',11,DIM).place(x=16,y=132)

    def calibrate(self):
        runner = self.app.runner() if self.app.runner else None
        frame = runner.calibration_frame if runner else None
        if frame is None:
            path = filedialog.askopenfilename(parent=self.win,title='Снимок игрового поля',
                                              filetypes=[('Изображения','*.png *.jpg *.bmp')])
            if not path:
                return
            import numpy as np
            try:
                frame = cv2.imdecode(np.fromfile(path,dtype='uint8'),cv2.IMREAD_COLOR)
            except (OSError,cv2.error):
                frame = None
        if frame is None:
            self.info.set('Не удалось открыть кадр')
            return
        self.prepare_calibration(frame)
        self.app.go('calibration')

    def prepare_calibration(self, frame):
        old = self.calibration_tab
        tab = self.calibration_tab = tk.Frame(self.panel,width=740,height=512,bg=BG)
        if old is not None:
            old.destroy()
        h,w = frame.shape[:2]
        scale = min(714/w,418/h,1)
        sw,sh = max(1,round(w*scale)),max(1,round(h*scale))
        card = self.card(tab,0,0,740,510,'Карта поля','4 ТОЧКИ')
        prompt = self.label(card,'',12,DIM)
        prompt.place(x=15,y=42)
        cv = tk.Canvas(card,width=sw,height=sh,bg=BG,bd=0,highlightthickness=0,cursor='crosshair')
        cv.place(x=(740-sw)//2,y=65)
        Button(card,'Назад к распознаванию',lambda: self.app.step(-1),width=177,height=30).place(x=549,y=7)
        rgb = cv2.cvtColor(cv2.resize(frame,(sw,sh)),cv2.COLOR_BGR2RGB)
        cv.image = ImageTk.PhotoImage(Image.fromarray(rgb),master=cv)
        cv.create_image(0,0,image=cv.image,anchor='nw')
        points = []
        names = ('верхний левый','верхний правый','нижний левый','нижний правый')
        def show_prompt():
            prompt.configure(text=f'{len(points)+1} / 4  ·  {names[len(points)]}')
        def reset():
            points.clear()
            cv.delete('mark')
            show_prompt()
        Button(card,'Сбросить точки',reset,width=128,height=25).place(x=15,y=482)
        def click(e):
            if len(points)==4 or not (0<=e.x<sw and 0<=e.y<sh):
                return
            points.append((e.x/sw,e.y/sh))
            cv.create_oval(e.x-6,e.y-6,e.x+6,e.y+6,outline=GOLD,width=2,tags='mark')
            if len(points) < 4:
                show_prompt()
                return
            tl,tr,bl,br = points
            if min(tr[0]-tl[0],br[0]-bl[0],bl[1]-tl[1],br[1]-tr[1]) < .08:
                reset()
                self.info.set('Проверьте порядок и положение углов')
                return
            self.pending['field_profiles'][vision.aspect_key(w,h)] = points[:]
            prompt.configure(text='4 / 4  ·  Координаты готовы')
            self.app.step(-1)
            self.info.set('Калибровка готова • нажмите «Сохранить»')
        cv.bind('<Button-1>',click)
        show_prompt()

    def history_tab(self, tab):
        card = self.card(tab,0,0,740,442,'Последние раунды','ЛОКАЛЬНЫЙ ЖУРНАЛ')
        self.history = tk.Canvas(card, width=708, height=345, bg=PANEL, bd=0, highlightthickness=0,
                                 takefocus=True)
        self.history.place(x=15,y=42)
        self.history_index = 0
        self.history_label = self.label(card,'',11,DIM)
        self.history_label.place(x=16,y=413,anchor='w')
        self.previous = Button(card,'‹ Назад',lambda: self.turn_history(-1),width=96)
        self.next = Button(card,'Далее ›',lambda: self.turn_history(1),width=96)
        self.history.bind('<MouseWheel>', lambda e: self.turn_history(-1 if e.delta>0 else 1))
        self.history.bind('<Prior>', lambda _: self.turn_history(-1))
        self.history.bind('<Next>', lambda _: self.turn_history(1))
        self.label(tab,'* Раунд прерван или позиция не подтверждена.',11,DIM).place(x=0,y=459)
        self.label(tab,'Уверенность — оценка алгоритма, а не измеренная точность.',11,DIM).place(x=0,y=480)
        def folder():
            path = telemetry.history_path().parent
            path.mkdir(parents=True,exist_ok=True)
            os.startfile(path)
        Button(tab,'Папка диагностики',folder,width=166).place(x=574,y=462)

    def turn_history(self, direction):
        new = self.history_index + direction
        if 0 <= new < max(1, (len(self.rows)+9)//10):
            self.history_index = new
            self.paint_history()

    def paint_history(self, reset=False):
        if reset:
            self.rows = telemetry.rounds()
            self.history_index = 0
        c = self.history
        c.delete('all')
        cols = (14,240,326,419,535,650)
        c.create_rectangle(1,0,707,35,fill=SOFT,outline='')
        for x,title in zip(cols,('Время','Волны','500 / ♥','Увер.','− / + кадры','FPS / мс')):
            text(c,x,17,title,12,DIM,True,'w' if x==14 else 'center')
        start = self.history_index*10
        for i,r in enumerate(self.rows[start:start+10]):
            conf = r.get('confidence')
            date = str(r['time']).replace('T',' ')
            status = ' *' if r.get('stopped') or r.get('incomplete') else ''
            values = (date, f'{r.get("waves")}/{r.get("expected")}{status}',
                      f'{r.get("bags")} / {"♥" if r.get("heart") else "—"}',
                      f'{conf:.0%}' if isinstance(conf,(int,float)) else '—',
                      f'{r.get("skipped")} / {r.get("recovered")}',f'{r.get("fps")} / {r.get("delay_ms")}')
            y = 39+i*30
            if i%2 == 0:
                c.create_rectangle(1,y,707,y+30,fill='#1f212c',outline='')
            for x,value in zip(cols,values):
                text(c,x,y+15,value,12,GOLD if x==240 and status else TEXT,
                     anchor='w' if x==14 else 'center')
        if not self.rows:
            text(c,354,161,'Пока нет отчётов',17,TEXT,True,'center')
            text(c,354,188,'Отчёт появится после первого раунда.',12,DIM,False,'center')
        self.history_label.configure(text=f'{start+1}–{min(start+10,len(self.rows))} из {len(self.rows)}' if self.rows else '0 раундов')
        if start:
            self.previous.place(x=510,y=396)
        else:
            self.previous.place_forget()
        if start+10<len(self.rows):
            self.next.place(x=626,y=396)
        else:
            self.next.place_forget()

    def model_tab(self, tab):
        top = self.card(tab,0,0,740,134,'Распознавание лута','НА ЭТОМ ПК')
        self.switch_row(top,44,'Использовать проверенную локальную модель',self.variable('use_model'),740)
        self.label(top,'Модель подключится при следующем запуске трекера.',12,DIM).place(x=16,y=99)
        train = self.card(tab,0,148,740,258,'Обучение на разметке','JSON / NPZ')
        self.label(train,'Выберите папку с экспортами разметки JSON или патчами NPZ.\n'
                         'Для разметки видео доступна команда Studio review.\n'
                         'Отчёт сравнит модель и базовый детектор на других записях.',13,DIM).place(x=16,y=48)
        Button(train,'Выбрать набор и обучить',self.train,width=208,primary=True).place(x=16,y=125)
        self.model_status = self.label(train,'',12,MINT,wraplength=697)
        self.model_status.place(x=16,y=179)

    def updates_tab(self, tab):
        card = self.card(tab,0,0,740,263,'Обновления Studio','GITHUB RELEASES')
        self.switch_row(card,44,'Проверять при запуске Studio',self.variable('check_updates'),740)
        self.switch_row(card,81,'Скачивать в фоне и устанавливать при выходе',self.variable('auto_install'),740)
        self.label(card,f'Установленная версия: {__version__}',12,DIM).place(x=16,y=125)
        self.update_label = self.label(card,'',13,TEXT,wraplength=690)
        self.update_label.place(x=16,y=151)
        Button(card,'Проверить сейчас',self.app.updates.check,width=155).place(x=16,y=208)
        Button(card,'Открыть релиз ↗',self.app.updates.open_release,width=158).place(x=183,y=208)
        self.download_button = Button(card,'Скачать обновление',self.app.updates.prepare,width=220,primary=True)
        self.restart_button = Button(card,'Перезапустить и обновить',self.app.restart_for_update,width=220,primary=True)
        note = ('Установка не прерывает игру: Studio заменит EXE только после полного выхода.'
                if install_update.packaged() else 'При запуске из исходников доступны проверка и переход на GitHub. Автоустановка работает в сборке EXE.')
        self.label(tab,note,12,DIM,wraplength=708).place(x=1,y=282)
        self.update_status()

    def update_status(self):
        self.update_label.configure(text=self.app.updates.status(self.app.cfg['check_updates']),
                                    fg=MINT if self.app.updates.available else TEXT)
        updates = self.app.updates
        self.download_button.place_forget()
        self.restart_button.place_forget()
        if updates.payload:
            self.restart_button.place(x=354,y=208)
        elif (install_update.packaged() and updates.available and updates.download is None
              and install_update.TAG.fullmatch(updates.info.latest or '')):
            self.download_button.place(x=354,y=208)

    def train(self):
        if self.app.running:
            self.info.set('Для обучения остановите трекер')
            return
        if getattr(self,'training',False):
            return
        folder = filedialog.askdirectory(parent=self.win,title='Папка с разметкой / патчами')
        if not folder:
            return
        from . import learning
        messages = queue.SimpleQueue()
        self.training = True
        self.model_status.configure(text='Обучение…')
        def work():
            try:
                report = learning.train(Path(folder))
                messages.put(f'Проверка: {report["test"]} патчей · базовый {report["baseline"]:.1%} · модель {report["model"]:.1%}\n'
                             f'{"Модель сохранена" if report["accepted"] else "Модель не улучшила результат"}')
            except Exception as exc:
                messages.put(str(exc))
        def poll():
            try:
                self.model_status.configure(text=messages.get_nowait())
                self.training = False
            except queue.Empty:
                self.win.after(250,poll)
        threading.Thread(target=work,daemon=True).start()
        self.win.after(250,poll)

    def save(self):
        try:
            cfg = self.effective()
            cfg['binds'] = hotkeys.validate({k:v.get() for k,v in self.binds.items()})
            old = dict(self.app.cfg)
            self.app.cfg.update(cfg)
            try:
                self.app.save()
            except OSError:
                self.app.cfg.clear()
                self.app.cfg.update(old)
                raise
            if self.app.apply_live:
                self.app.apply_live(cfg)
            else:
                self.app.refresh()
            if any(old[key] != cfg[key] for key in ('check_updates','auto_install')):
                self.app.updates.configure(cfg['check_updates'],cfg['auto_install'])
            self.info.set('Сохранено • параметры захвата и паузы — при следующем старте')
            self.status.configure(fg=MINT)
        except (ValueError,OSError) as exc:
            self.info.set(str(exc))
            self.status.configure(fg=PINK)
