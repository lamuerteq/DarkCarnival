"""Desktop controls for the passive overlay. Only the launcher accepts focus."""
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

from . import __version__, config, hotkeys, main
from .session import PHASE_RU

from .studio import BG, DIM, TEXT, PANEL, MINT, GOLD, SOFT, EDGE, ROSE as CORAL
from .studio import clear_page, bind, board, box, button, icon, text
from .navigation import History, IconButton
from .studio_updates import StudioUpdates

MODES = [('loot', 'Мешки 500 и сердце'), ('bags', 'Только мешки 500'), ('heart', 'Только сердце')]
OPTIONS = dict(opacity=100, ui_scale='normal', theme='dark', heart_color='', bag_color='', animations=True, trails=True,
               fade=True, crown=True, diagnostics=False, stabilize_camera=True, rewind=True,
               auto_calibrate=True, adaptive_fps=True, fps=60, field_profiles={}, use_model=False, auto_install=True)
PREFS = ('version', 'marker_mode', 'display_mode', 'lock_mouse', 'grid_x', 'grid_y',
         'record_errors', 'check_updates', 'binds', *OPTIONS)


def settings(path):
    cfg = config.default_config()
    cfg.update(OPTIONS, studio=True, binds=dict(hotkeys.DEFAULTS), marker_mode='loot',
               display_mode='overlay', lock_mouse=False, record_errors=True)
    try:
        saved = json.loads(path.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return cfg
    if not isinstance(saved, dict):
        return cfg
    if isinstance(saved.get('marker_mode'), str) and saved['marker_mode'] in dict(MODES):
        cfg['marker_mode'] = saved['marker_mode']
    if saved.get('version') == cfg['version'] and saved.get('display_mode') == 'both':
        cfg['display_mode'] = 'both'
    cfg['record_errors'] = saved.get('record_errors', True) is True
    cfg['lock_mouse'] = saved.get('lock_mouse') is True
    cfg['check_updates'] = saved.get('check_updates') is not False
    for k in ('grid_x', 'grid_y'):
        if isinstance(saved.get(k), int):
            cfg[k] = saved[k]
    cfg['binds'] = hotkeys.load(saved.get('binds'))
    for k, default in OPTIONS.items():
        value = saved.get(k)
        if type(value) is type(default):
            cfg[k] = value
    cfg['opacity'] = max(45, min(100, cfg['opacity']))
    cfg['fps'] = min((30, 45, 60, 90), key=lambda n: abs(n-cfg['fps']))
    return cfg


class Launcher:
    def __init__(self, root):
        self.root = root
        self.path = Path(config.data_dir()) / 'studio.json'
        self.cfg = settings(self.path)
        if not self.path.exists():
            legacy = settings(self.path.with_name('heart.json'))
            for key in PREFS:
                if key != 'marker_mode':
                    self.cfg[key] = legacy[key]
        self.running = self.closing = False
        self.stop_live = self.job = None
        self.apply_live = self.runner = self.preferences = self.tray = None
        self.last = self.board_key = None
        self.updates = StudioUpdates(root, self.update_changed)
        root.title(f'Dark Carnival Studio {__version__}')
        root.configure(bg=BG)
        root.resizable(False, False)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.navigation = History('home')
        self.shell = tk.Frame(root,width=960,height=680,bg=BG)
        self.shell.pack()
        self.body = tk.Frame(self.shell,width=960,height=618,bg=BG,takefocus=True)
        self.body.place(x=0,y=62)
        self.c = tk.Canvas(self.body, width=960, height=558, bg=BG, highlightthickness=0, bd=0)
        self.c.place(x=0,y=0)
        self.build_toolbar()
        for seq, command in (('<Alt-Left>',lambda: self.step(-1)), ('<Alt-Right>',lambda: self.step(1)),
                             ('<Escape>',self.escape), ('<Control-s>',self.save_page), ('<Control-Tab>',self.cycle)):
            root.bind(seq, lambda _, command=command: command() or 'break')
        self.refresh()
        self.updates.configure(self.cfg['check_updates'],self.cfg['auto_install'])
        root.bind('<Destroy>', lambda e: self.updates.close() if e.widget is root else None, add='+')

    def build_toolbar(self):
        from .preferences import dark_caption
        bg = '#15161f'
        bar = self.toolbar = tk.Frame(self.shell,width=960,height=62,bg=bg)
        bar.place(x=0,y=0)
        c = tk.Canvas(bar,width=960,height=62,bg=bg,highlightthickness=0,bd=0)
        c.place(x=0,y=0)
        c.logo = ImageTk.PhotoImage(icon('heart').resize((29,27), Image.Resampling.LANCZOS),master=c)
        c.create_image(33,31,image=c.logo)
        self.root.iconphoto(True,c.logo)
        text(c,57,24,'Dark Carnival',17,TEXT,True)
        text(c,57,43,'STUDIO',10,CORAL,True)
        c.create_line(188,14,188,48,fill=EDGE)
        c.create_line(316,14,316,48,fill=EDGE)
        c.create_line(0,61,960,61,fill=EDGE)
        self.breadcrumb = text(c,332,31,'',14,TEXT,True)
        self.toolbar_info = text(c,798,31,'',12,DIM,False,'e')
        self.bar_canvas = c
        self.hint = ''
        self.toolbar_buttons = []
        items = ((199,'back','Назад  ·  Alt+←',lambda: self.step(-1),lambda: self.navigation.available(-1)),
                 (237,'forward','Вперёд  ·  Alt+→',lambda: self.step(1),lambda: self.navigation.available(1)),
                 (275,'home','На главную',lambda: self.go('home'),lambda: self.navigation.current!='home'),
                 (806,'update','Доступна новая версия',self.open_updates,lambda: self.updates.available),
                 (850,'settings','Настройки',self.open_preferences,lambda: True),
                 (900,'tray','Свернуть в системный трей',self.to_tray,lambda: True))
        for x,glyph,description,action,enabled in items:
            b = IconButton(bar,glyph,action,lambda on,s=description: self.toolbar_hint(s,on),enabled=enabled,
                           selected=lambda g=glyph: g=='settings' and self.navigation.current!='home')
            b.place(x=x,y=14)
            self.toolbar_buttons.append(b)
            if glyph == 'update':
                self.update_button = b
        self.root.bind('<Map>',lambda e: dark_caption(self.root) if e.widget is self.root else None,add='+')
        self.update_toolbar()

    def toolbar_hint(self, description, show):
        if show:
            self.hint = description
        elif self.hint == description:
            self.hint = ''
        self.update_toolbar()

    def update_toolbar(self):
        page = self.navigation.current
        crumb = 'Трекер' if page=='home' else f'Настройки  /  {self.preferences.page_title(page)}'
        self.bar_canvas.itemconfigure(self.breadcrumb,text=crumb)
        status = '●  Трекер включён' if self.running else '○  Трекер выключен'
        self.bar_canvas.itemconfigure(self.toolbar_info,text=self.hint or status,
                                     fill=DIM if self.hint or not self.running else MINT)
        for b in self.toolbar_buttons:
            b.paint()
        if self.updates.available:
            self.update_button.place(x=806,y=14)
        else:
            self.update_button.place_forget()

    def update_changed(self):
        self.update_toolbar()
        if self.preferences is not None:
            self.preferences.update_status()

    def settings_panel(self):
        if self.preferences is None:
            from .preferences import Preferences
            self.preferences = Preferences(self)
        return self.preferences

    def go(self, page):
        if page != 'home':
            self.settings_panel()
        if page != self.navigation.current:
            self.navigation.go(page)
            self.show_page()

    def step(self, direction):
        if self.navigation.available(direction):
            self.navigation.step(direction)
            self.show_page()

    def show_page(self):
        page = self.navigation.current
        if self.preferences is not None:
            self.preferences.cancel_capture()
            self.preferences.cancel_color()
        if page == 'home':
            if self.preferences is not None:
                self.preferences.panel.place_forget()
            self.c.place(x=0,y=0)
        else:
            self.c.place_forget()
            self.preferences.panel.place(x=0,y=0)
            self.preferences.select(page)
        self.body.focus_set()
        self.hint = ''
        self.update_toolbar()

    def escape(self):
        if self.navigation.current != 'home' and not (self.preferences.cancel_capture() or self.preferences.cancel_color()):
            if self.navigation.current == 'calibration':
                self.step(-1)
            else:
                self.go('home')

    def save_page(self):
        if self.navigation.current != 'home':
            self.preferences.save()

    def cycle(self):
        if self.navigation.current != 'home':
            self.preferences.cycle()

    def refresh(self):
        c = self.c
        clear_page(c)
        self.update_toolbar()
        self.last = self.board_key = None
        self.dot = c.create_oval(31,102,41,112, fill=MINT, outline='')
        self.head = text(c,53,106,'',21,TEXT,True)
        self.detail = text(c,30,138,'',14,DIM)
        text(c,930,108,f'{self.cfg["binds"]["pause"]}    Пауза и освобождение мыши',13,DIM,False,'e')
        if self.running:
            text(c,930,135,'Настройки визуала доступны во время работы',12,DIM,False,'e')
        box(c,28,168,556,422)
        text(c,48,196,'Игровое поле',17,TEXT,True)
        self.caption = text(c,563,197,'',12,DIM,True,'e')
        self.board_item = c.create_image(306,374)
        self.stats = []
        metric = 'Уверенность ♥' if self.cfg['marker_mode']=='heart' else 'Ср. уверенность 500'
        for i, label in enumerate(('Обработка','Завершено волн',metric)):
            x=48+i*179
            text(c,x,545,label,12,DIM)
            self.stats.append(text(c,x,569,'—',16,TEXT,True))
        box(c,602,168,330,422)
        text(c,624,196,'Метки поверх игры',17,TEXT,True)
        for i,(key,label) in enumerate(MODES):
            y=215+i*34
            chosen = self.cfg['marker_mode']==key
            bg = '#392331' if chosen else SOFT
            items = [box(c,622,y,290,30,bg,9)]
            items.append(text(c,639,y+15,label,14,'#ff91a3' if chosen else TEXT,chosen))
            items.append(c.create_oval(879,y+8,893,y+22,outline=CORAL if chosen else DIM,width=1.5))
            if chosen:
                items.append(c.create_oval(883,y+12,889,y+18,fill=CORAL,outline=''))
            if not self.running:
                bind(c,items,lambda k=key:self.change('marker_mode',k),items[0],bg)
        c.create_line(624,353,910,353,fill=EDGE)
        for y,label,key in [(377,'Блокировка мыши','lock_mouse'), (414,'Запись ошибок','record_errors')]:
            on = self.cfg[key] in (True,'both')
            knob=897 if on else 880
            items = [text(c,624,y,label,14,TEXT),
                     box(c,869,y-10,39,20,CORAL if on else '#404353',10),
                     c.create_oval(knob-7,y-7,knob+7,y+7,outline='',fill=TEXT)]
            if not self.running:
                bind(c,items,lambda k=key:self.change(k))
        self.record_info = text(c,624,480,'8 с поля  •  без звука  •  только на ПК' if self.cfg['record_errors']
                                else 'Только ручная запись по бинду',12,DIM)
        button(c,622,514,290,54,'■    Остановить' if self.running else '▶    Запустить трекер',
               self.toggle,SOFT if self.running else CORAL,TEXT if self.running else '#21121c',16)
        self.render_board(None)
        self.message('Трекер выключен','Нажмите «Запустить трекер» и вернитесь в Dota 2.',DIM)
        c.move('all',0,-60)

    def render_board(self, res, fps=0, mode=None):
        mode = mode or self.cfg['marker_mode']
        demo = not self.running
        labels = ['unknown']*24
        opened = ()
        conf = None
        if demo:
            labels[9]='heart'
            for k in (1,3,4,6,8,11,13,14,16,19,21,22):
                labels[k]='big'
        elif res and res.stage=='game' and not res.incomplete:
            labels=list(res.preview if res.phase=='reveal' else res.labels)
            opened=tuple(res.opened)
        target = 'heart' if mode=='heart' else 'big'
        active = [k for k, label in enumerate(labels) if label == target and k not in opened]
        if res and active and res.phase != 'reveal' and not demo:
            conf = sum(res.conf[k] for k in active) / len(active)
        key = (tuple(labels), opened, demo, mode, getattr(res, 'incomplete', False))
        if key!=self.board_key:
            self.board_key = key
            self.field = board(self.c, labels, opened, mode)
            self.c.itemconfigure(self.board_item,image=self.field)
            caption = 'ПРИМЕР' if demo else 'ТРЕКЕР'
            if target == 'big' and (demo or (res and res.stage=='game' and not res.incomplete)):
                caption += f'    •    Мешки 500: {len(active)}'
            self.c.itemconfigure(self.caption,text=caption)
        values = [f'{fps:.0f} кадр/с' if fps else '—',
                  f'{res.bursts} / {res.bursts_expected}' if res else '—',
                  f'{conf:.0%}' if conf is not None else '—']
        for label,value in zip(self.stats,values):
            self.c.itemconfigure(label,text=value)


    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        payload = {k:self.cfg[k] for k in PREFS}
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf8')
        os.replace(tmp, self.path)

    def change(self, key, value=None):
        if self.running:
            return
        if key == 'display_mode':
            value = 'overlay' if self.cfg[key] == 'both' else 'both'
        if key in ('lock_mouse', 'record_errors'):
            value = not self.cfg[key]
        self.cfg[key] = value
        self.refresh()
        try:
            self.save()
        except OSError as exc:
            messagebox.showerror('Настройки', str(exc), parent=self.root)

    def message(self, title, detail, color=MINT):
        if (title, detail, color) == self.last:
            return
        self.last = title, detail, color
        self.c.itemconfigure(self.dot, fill=color)
        self.c.itemconfigure(self.head, text=title)
        self.c.itemconfigure(self.detail, text=detail)

    def open_preferences(self):
        panel = self.settings_panel()
        if self.tray and self.root.state() == 'withdrawn':
            self.restore()
        if self.navigation.current == 'home':
            self.go(panel.last_page)
        self.body.focus_force()

    def open_updates(self):
        from .preferences import UPDATES_PAGE
        self.go(UPDATES_PAGE)

    def to_tray(self):
        if self.tray:
            if self.tray.ready:
                self.tray.hide()
            return
        from .tray import Tray
        try:
            self.tray = Tray(self.root, self.restore, self.close)
        except Exception:
            self.toolbar_hint('Не удалось свернуть в трей',True)
            return

    def restore(self):
        self.root.deiconify()
        self.root.lift()

    def status(self, state, runner, res, overlay):
        mode = getattr(runner,'cfg',self.cfg).get('marker_mode','loot')
        self.render_board(res if state['active'] else None, runner.fps, mode)
        recorder = getattr(runner,'recorder',None)
        if recorder is not None and (recorder.error or recorder.saved):
            label = str(recorder.error)[:40] if recorder.error else 'Повтор сохранён в архив'
            self.c.itemconfigure(self.record_info,text=label,fill=CORAL if recorder.error else MINT)
        if not state['running']:
            self.message('Жду окно Dota 2', 'Захват остановлен. Повторяю поиск…', DIM)
        elif not state['active']:
            self.message('Dota 2 в фоне', 'Вернитесь в игру для продолжения.', DIM)
        elif not overlay:
            self.message('Включена резервная схема', 'Оверлей недоступен. Подробности в журнале.', CORAL)
        elif getattr(res, 'checking_gap', False):
            self.message('Проверяю волны', 'Пропуск кадров. Жду подтверждения всех волн.', GOLD)
        elif getattr(res, 'incomplete', False):
            self.message('Позиция не подтверждена', 'Не все волны распознаны. Подсказка скрыта.', CORAL)
        else:
            title = {'idle':'Жду мини-игру', 'armed':'Жду начало раунда'}.get(
                runner.stage, PHASE_RU.get(getattr(res,'phase',None), 'Наблюдаю').capitalize())
            if (getattr(res, 'has_answer', False) and mode == 'heart'
                    and 'heart' not in res.labels):
                title = 'Сердце не распознано'
            if runner.paused and not getattr(res, 'has_answer', False):
                title = f'Пауза   /   {self.cfg["binds"]["pause"]} для продолжения'
            wave = getattr(res, 'bursts', 0)
            self.message(title, f'{runner.cap.backend or "Захват"}    •    {runner.fps:.0f} кадр/с    •    Волн завершено: {wave}')

    def toggle(self):
        if self.stop_live:
            self.stop_live()
            return
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None
        self.running = not self.running
        self.refresh()
        if self.running:
            self.wait()
        else:
            self.message('Трекер выключен', 'Захват остановлен.', DIM)

    def wait(self):
        self.job = None
        try:
            window = main._dota_window(self.cfg)
            if window[1] is None:
                self.message('Жду окно Dota 2', 'Откройте игру в оконном или безрамочном режиме.', DIM)
                self.job = self.root.after(600, self.wait)
                return
            main.run_live(self.cfg, launcher=self, window=window)
            self.message('Трекер выключен', 'Захват остановлен.', DIM)
        except Exception as exc:
            self.message('Ошибка трекера', str(exc)[:52], CORAL)
        self.running = False
        info = self.last
        if self.closing:
            self.root.destroy()
        else:
            self.refresh()
            self.message(*info)

    def restart_for_update(self):
        if self.updates.install(restart=True):
            self.close(install=False)
        else:
            self.updates.download_error = 'Не удалось запустить установку. Можно открыть релиз вручную.'
            self.update_changed()

    def close(self, *, install=True):
        if install and self.cfg['check_updates'] and self.cfg['auto_install'] and not self.closing:
            self.updates.install()
        self.updates.close()
        if self.tray:
            self.tray.close()
            self.tray = None
        self.closing = True
        if self.stop_live:
            self.stop_live()
        else:
            if self.job is not None:
                self.root.after_cancel(self.job)
            self.root.destroy()


def launch():
    root = tk.Tk()
    Launcher(root)
    root.mainloop()
