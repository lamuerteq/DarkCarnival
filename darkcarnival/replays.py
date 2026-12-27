"""Video library and frame-accurate local review. Labels use normalized frame coordinates."""
import json
import os
from pathlib import Path
import threading
import time
from tkinter import filedialog, messagebox
import zlib

import cv2
import numpy as np
from PIL import Image, ImageTk

from . import config, recorder
from .studio import listen, clear_page, DIM, EDGE, GOLD, MINT, PANEL, ROSE, SOFT, TEXT, box, button, header, text
from .vision import Grid, grid_homography
from .watcher import Watcher


def load_json(path):
    try:
        data = json.loads(path.read_text(encoding='utf8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
    tmp.replace(path)


def notes_path(video):
    identity = f'{video.resolve()}|{video.stat().st_size}|{video.stat().st_mtime_ns}'
    return Path(config.data_dir())/'annotations'/f'{zlib.crc32(identity.encode()):08x}.json'


def slot_at(corners, x, y):
    if not corners:
        return None
    try:
        h = np.linalg.inv(grid_homography(corners))
        u, v, w = h @ (x,y,1)
        if abs(w) < 1e-9:
            return None
        col, row = round(5*u/w), round(3*v/w)
        return row*6+col if 0<=col<6 and 0<=row<4 else None
    except (ValueError, TypeError, cv2.error, np.linalg.LinAlgError):
        return None


class Analysis:
    """Independent from Tk; closing a video cancels its reader."""
    def __init__(self, path):
        self.path = path
        self.stop = threading.Event()
        self.frames = []
        self.error = None
        self.done = False

    def run(self):
        cap = cv2.VideoCapture(str(self.path))
        try:
            if not cap.isOpened():
                raise ValueError('Видео недоступно')
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            watcher = None
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if watcher is None:
                    cfg = dict(config.default_config(), lock_mouse=False)
                    watcher = Watcher(Grid.from_config(cfg, w, h), cfg, simulate=True)
                result = watcher.update(frame, len(self.frames)/fps)
                self.frames.append(recorder.summary(watcher.session, result, (0,0,w,h)))
        except Exception as exc:
            self.error = str(exc)
        finally:
            cap.release()
            self.done = True


class ReplayDesk:
    X, Y, W, H = 26, 142, 640, 360
    types = [('heart','Сердце',ROSE),('gold','500',GOLD),('other','Другое',MINT)]
    speeds = (1, .5, .25, .1)

    def __init__(self, canvas, go):
        self.c, self.go = canvas, go
        self.cap = self.job = self.poll = self.analysis = None
        self.bindings = []
        self.page = 0
        self.library()

    def close(self):
        self.pause()
        if self.analysis:
            self.analysis.stop.set()
            self.analysis = None
        if self.poll:
            self.c.after_cancel(self.poll)
            self.poll = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        for event, code in self.bindings:
            self.c.winfo_toplevel().unbind(event,code)
        self.bindings.clear()
        self.photo = self.frame = None

    def base(self):
        clear_page(self.c)
        header(self.c)

    def library(self):
        self.close()
        self.base()
        c = self.c
        text(c,29,110,'Архив повторов',23,TEXT,True)
        text(c,30,141,'События трекера хранятся на этом компьютере. Можно открыть и свою запись.',14,DIM)
        button(c,564,99,166,42,'Папка записей',self.folder)
        button(c,743,99,189,42,'＋  Открыть видео',self.pick,ROSE,'#21121c')
        files=sorted(recorder.library().glob('*/replay.avi'),reverse=True)
        if not files:
            box(c,28,174,904,378)
            box(c,440,246,80,64,'#38212f')
            text(c,480,278,'▶',27,ROSE,True,'center')
            text(c,480,346,'Здесь появятся записи ошибок',20,TEXT,True,'center')
            text(c,480,384,'Откройте видео, чтобы проверить трекинг или разметить кадры.',15,DIM,False,'center')
            button(c,380,420,200,44,'Выбрать файл',self.pick)
            return
        start = self.page*5
        if start>=len(files):
            self.page=0
            start=0
        for i,path in enumerate(files[start:start+5]):
            y=174+i*74
            box(c,28,y,904,64)
            reason=load_json(path.with_name('events.json')).get('reason','Запись')
            text(c,49,y+31,str(reason)[:38],16,TEXT,True)
            text(c,430,y+31,path.parent.name[:19].replace('_','   '),14,DIM)
            if notes_path(path).exists():
                text(c,670,y+31,'Есть метки',13,MINT)
            button(c,780,y+13,132,38,'Просмотреть',lambda p=path:self.open(p))
        text(c,29,575,f'Записей  {len(files)}     •     Страница  {self.page+1}',14,DIM)
        if start:
            button(c,689,557,112,38,'Назад',lambda:self.turn(-1))
        if start+5<len(files):
            button(c,813,557,119,38,'Далее',lambda:self.turn(1))

    def folder(self):
        try:
            recorder.library().mkdir(parents=True,exist_ok=True)
            os.startfile(recorder.library())
        except OSError as exc:
            messagebox.showerror('Архив',str(exc),parent=self.c)

    def turn(self, n):
        self.page+=n
        self.library()

    def pick(self):
        file=filedialog.askopenfilename(parent=self.c,title='Открыть запись',
                filetypes=[('Видео','*.mp4 *.mkv *.avi *.mov *.webm')])
        if file:
            self.open(Path(file))

    def open(self, path):
        self.close()
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(path))
        ok, frame = self.cap.read()
        if not ok:
            self.library()
            messagebox.showerror('Повторы','Не удалось прочитать видео',parent=self.c)
            return
        self.frame = frame
        self.i = self.speed = self.tool = 0
        self.count = max(1,int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.notes = notes_path(self.path)
        self.marks = load_json(self.notes).get('marks',{})
        if not isinstance(self.marks,dict):
            self.marks={}
        events = load_json(self.path.with_name('events.json')) if self.path.name=='replay.avi' else {}
        self.recorded = events.get('frames',[]) if self.path.parent.parent == recorder.library() else []
        if not isinstance(self.recorded,list):
            self.recorded=[]
        self.show_auto = True
        self.base()
        c=self.c
        button(c,26,90,108,35,'‹  Архив',self.library)
        text(c,149,106,str(events.get('reason') or self.path.name)[:48],16,TEXT,True)
        self.progress=text(c,930,106,'',13,MINT,False,'e')
        box(c,686,142,248,452)
        text(c,704,171,'Разметка',18,TEXT,True)
        text(c,704,199,'Выберите предмет и нажмите',13,DIM)
        text(c,704,217,'на нужный ящик в кадре.',13,DIM)
        self.tools=[]
        for n,(_,label,color) in enumerate(self.types):
            self.tools.append(button(c,705,235+n*38,210,32,label,lambda n=n:self.select(n)))
        self.select(1)
        button(c,705,357,101,34,'Отменить',self.undo)
        button(c,813,357,102,34,'К метке  ›',self.next_mark)
        self.total=text(c,705,411,'',13,DIM)
        c.create_line(705,433,915,433,fill=EDGE)
        self.analysis_btn=button(c,705,449,210,34,'Анализировать видео',self.analyze)
        self.info=text(c,705,503,'',13,MINT)
        button(c,705,535,210,39,'Экспорт JSON',self.export,ROSE,'#21121c')
        self.play_btn=button(c,26,550,67,43,'▶',self.toggle,ROSE,'#21121c',18)
        button(c,101,550,55,43,'◀|',lambda:self.step(-1))
        button(c,164,550,55,43,'|▶',lambda:self.step(1))
        self.rate=button(c,227,550,72,43,'1×',self.cycle)
        self.counter=text(c,665,571,'',14,TEXT,True,'e')
        for event,fn in (('<space>',self.toggle),('<Left>',lambda:self.step(-1)),
                         ('<Right>',lambda:self.step(1)),('<Shift-Left>',lambda:self.step(-max(1,int(self.fps)))),
                         ('<Shift-Right>',lambda:self.step(max(1,int(self.fps)))),('<Control-z>',self.undo)):
            code=c.winfo_toplevel().bind(event,lambda e,f=fn:f(),add='+')
            self.bindings.append((event,code))
        listen(c,'picture','<Button-1>',self.mark)
        listen(c,'seek','<Button-1>',self.seek)
        self.paint()
        self.update_analysis()

    def select(self,n):
        self.tool=n
        for j, (rect,label) in enumerate(self.tools):
            self.c.itemconfigure(label, text=('●  ' if n==j else '')+self.types[j][1],
                                 fill=self.types[j][2] if n==j else DIM)

    def metadata(self):
        frames = self.analysis.frames if self.analysis else self.recorded
        return frames[self.i] if self.i < len(frames) and isinstance(frames[self.i],dict) else {}

    def paint(self):
        c = self.c
        c.delete('video')
        h,w=self.frame.shape[:2]
        ratio=min(self.W/w,self.H/h)
        sw,sh=max(1,round(w*ratio)),max(1,round(h*ratio))
        ox,oy=self.X+(self.W-sw)//2,self.Y+(self.H-sh)//2
        self.bounds=ox,oy,sw,sh
        rgb=cv2.cvtColor(cv2.resize(self.frame,(sw,sh)),cv2.COLOR_BGR2RGB)
        self.photo=ImageTk.PhotoImage(Image.fromarray(rgb),master=c)
        c.create_image(ox,oy,image=self.photo,anchor='nw',tags=('video','picture'))
        data=self.metadata()
        def dot(x,y,color,label):
            a,b=ox+x*sw,oy+y*sh
            c.create_oval(a-13,b-13,a+13,b+13,outline='#15141b',width=5,tags=('video','picture'))
            c.create_oval(a-13,b-13,a+13,b+13,outline=color,width=2,tags=('video','picture'))
            c.create_text(a,b-23,text=label,font=('Segoe UI',-14,'bold'),fill=color,tags=('video','picture'))
        if self.show_auto:
            for bag in data.get('bags', []):
                x, y = bag['point']
                a,b = ox+x*sw,oy+y*sh
                uncertain = bag['confidence'] is not None and bag['confidence'] < .6
                color = ROSE if uncertain else GOLD
                c.create_rectangle(a-15,b-9,a+15,b+9,fill='#241d19',outline=color,tags=('video','picture'))
                c.create_text(a,b,text='500?' if uncertain else '500',font=('Segoe UI',-11,'bold'),
                              fill=color,tags=('video','picture'))
        if self.show_auto and data.get('heart'):
            dot(*data['heart'], MINT,'♥ авто')
        for item in self.marks.get(str(self.i),[]):
            _,label,color=next(t for t in self.types if t[0]==item['type'])
            dot(item['x'],item['y'],color,label)
        tags=('video','seek')
        c.create_rectangle(26,507,666,543,fill='#101118',outline='',tags=tags)
        f=self.i/max(1,self.count-1)
        c.create_line(26,525,666,525,fill=EDGE,width=5,tags=tags)
        c.create_line(26,525,26+640*f,525,fill=ROSE,width=5,tags=tags)
        for index in self.marks:
            x=26+640*int(index)/max(1,self.count-1)
            c.create_line(x,518,x,532,fill=GOLD,width=2,tags=tags)
        c.create_oval(20+640*f,519,32+640*f,531,fill=ROSE,outline='',tags=tags)
        c.itemconfigure(self.counter,text=f'{self.i/self.fps:05.2f} с     Кадр {self.i+1} / {self.count}')
        c.itemconfigure(self.total,text=f'Размечено кадров: {len(self.marks)}')
        slot=data.get('slot')
        info = 'Метки сохраняются на ПК'
        if data:
            info = f'Волн: {data.get("wave",0)}    ♥  ' + (f'#{slot}' if slot is not None else '—')
            if 'bags' in data:
                info = f'Мешки 500: {len(data["bags"])}    •    Волн: {data.get("wave",0)}'
            elif data.get('confidence') is not None:
                info += f'    {data["confidence"]:.0%}'
        c.itemconfigure(self.info,text=info)

    def goto(self, index):
        index=max(0,min(self.count-1,index))
        if index!=self.i:
            if index!=self.i+1:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok, frame = self.cap.read()
            if not ok:
                self.pause()
                return
            self.frame,self.i=frame,index
        self.paint()

    def seek(self,e):
        self.pause()
        self.goto(round((e.x-26)/640*(self.count-1)))

    def step(self,n):
        self.pause()
        self.goto(self.i+n)

    def pause(self):
        if self.job:
            self.c.after_cancel(self.job)
            self.job=None
        if self.cap is not None and hasattr(self,'play_btn'):
            self.c.itemconfigure(self.play_btn[1], text='▶')

    def toggle(self):
        if self.job:
            self.pause()
            return
        if self.i>=self.count-1:
            self.goto(0)
        self.c.itemconfigure(self.play_btn[1],text='Ⅱ')
        self.deadline=time.monotonic()
        self.schedule()

    def schedule(self):
        self.deadline+=1/(self.fps*self.speeds[self.speed])
        self.job=self.c.after(max(1,round((self.deadline-time.monotonic())*1000)),self.tick)

    def tick(self):
        self.job=None
        before=self.i
        self.goto(self.i+1)
        if self.i==before or self.i>=self.count-1:
            self.pause()
        else:
            self.schedule()

    def cycle(self):
        self.speed=(self.speed+1)%len(self.speeds)
        self.c.itemconfigure(self.rate[1],text=f'{self.speeds[self.speed]}×')

    def mark(self,e):
        self.pause()
        ox,oy,sw,sh=self.bounds
        x,y=(e.x-ox)/sw,(e.y-oy)/sh
        if not (0<=x<=1 and 0<=y<=1):
            return
        key=str(self.i)
        marks=self.marks.setdefault(key,[])
        kind=self.types[self.tool][0]
        if kind=='heart':
            marks[:]=[m for m in marks if m['type']!='heart']
        marks.append(dict(type=kind,x=x,y=y,slot=slot_at(self.metadata().get('corners'),x,y)))
        self.save()

    def undo(self):
        self.pause()
        key=str(self.i)
        if self.marks.get(key):
            self.marks[key].pop()
            if not self.marks[key]:
                del self.marks[key]
            self.save()

    def next_mark(self):
        if self.marks:
            self.pause()
            indexes=sorted(map(int,self.marks))
            self.goto(next((j for j in indexes if j>self.i),indexes[0]))

    def save(self):
        try:
            write_json(self.notes,self.payload())
        except OSError as exc:
            messagebox.showerror('Разметка',str(exc),parent=self.c)
        self.paint()

    def payload(self):
        return dict(version=1,video=self.path.name,fps=self.fps,frame_base=0,marks=self.marks)

    def export(self):
        self.pause()
        path=filedialog.asksaveasfilename(parent=self.c,defaultextension='.json',
            initialfile=self.path.stem+'.labels.json',filetypes=[('JSON','*.json')])
        if path:
            try:
                payload=self.payload()
                payload['video_path'] = str(self.path.resolve())
                frames=self.analysis.frames if self.analysis else self.recorded
                payload['predictions']={k:frames[int(k)] for k in self.marks if int(k)<len(frames)}
                write_json(Path(path),payload)
            except OSError as exc:
                messagebox.showerror('Экспорт',str(exc),parent=self.c)

    def analyze(self):
        if self.analysis or self.recorded:
            self.show_auto=not self.show_auto
            self.paint()
            self.update_analysis()
            return
        self.pause()
        self.analysis=Analysis(self.path)
        threading.Thread(target=self.analysis.run,daemon=True).start()
        self.update_analysis()

    def update_analysis(self):
        if self.poll:
            self.c.after_cancel(self.poll)
            self.poll=None
        if self.analysis or self.recorded:
            label='Скрыть прогноз' if self.show_auto else 'Показать прогноз'
            self.c.itemconfigure(self.analysis_btn[1],text=label)
        title='Запись трекера' if self.recorded else 'Пробел — пауза    ← →  по кадрам'
        if self.analysis:
            if not self.analysis.done:
                title=f'Анализ   {len(self.analysis.frames)/self.count:.0%}'
                self.poll=self.c.after(350,self.update_analysis)
            else:
                title=('Ошибка анализа' if self.analysis.error else 'Анализ завершён')
            if self.job is None:
                self.paint()
        self.c.itemconfigure(self.progress,text=title)


def launch(path=None):
    import tkinter as tk
    from .studio import BG
    root = tk.Tk()
    root.title('Dark Carnival · Разметка для диагностики')
    canvas = tk.Canvas(root,width=960,height=618,bg=BG,highlightthickness=0)
    canvas.pack()
    desk = ReplayDesk(canvas,lambda _: None)
    def close():
        desk.close()
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    if path:
        desk.open(Path(path))
    root.mainloop()
