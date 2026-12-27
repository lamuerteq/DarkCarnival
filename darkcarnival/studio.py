"""Shared desktop palette, controls and high-resolution board artwork."""
from functools import lru_cache
from PIL import Image, ImageDraw, ImageTk, ImageFilter

BG = '#101118'
PANEL = '#191b25'
SOFT = '#222530'
EDGE = '#303441'
TEXT = '#f9f7f9'
DIM = '#a3a7bb'
ROSE = '#ff637c'
MINT = '#60dfbd'
GOLD = '#f7bf72'


def text(c, x, y, value, size=14, color=TEXT, bold=False, anchor='w', **kw):
    return c.create_text(x, y, text=value, font=('Segoe UI', -size, 'bold' if bold else 'normal'),
                         fill=color, anchor=anchor, **kw)


def box(c, x, y, w, h, fill=PANEL, radius=14, **kw):
    r = min(radius, h/2, w/2)
    a,b=x+w,y+h
    return c.create_polygon(x+r,y,a-r,y,a,y,a,y+r,a,b-r,a,b,a-r,b,x+r,b,x,b,x,b-r,
                            x,y+r,x,y,smooth=True,splinesteps=18,fill=fill, **kw)


def button(c, x, y, w, h, title, command, bg=SOFT, fg=TEXT, size=14, active=True, radius=10):
    rect = box(c,x,y,w,h,bg,radius)
    label = text(c,x+w/2,y+h/2,title,size,fg,True,'center')
    if active:
        bind(c, [rect,label], command, rect, bg)
    return rect,label


def listen(c, item, event, callback):
    code = c.tag_bind(item, event, callback)
    c.handlers.append((item, event, code))


def clear_page(c):
    for item, event, code in getattr(c, 'handlers', ()):
        c.tag_unbind(item, event, code)
    c.handlers = []
    c.delete('all')


def bind(c, items, command, rect=None, bg=None):
    def hover(inside):
        c.configure(cursor='hand2' if inside else '')
        if rect:
            c.itemconfigure(rect,fill=('#ff8295' if bg == ROSE else '#393744') if inside else bg)
    for item in items:
        listen(c, item, '<Enter>', lambda e:hover(True))
        listen(c, item, '<Leave>', lambda e:hover(False))
        listen(c, item, '<ButtonRelease-1>', lambda e:command())


@lru_cache(maxsize=12)
def icon(kind):
    im=Image.new('RGBA',(176,160))
    d=ImageDraw.Draw(im)
    def poly(coords,fill):
        d.polygon([(4*x,4*y) for x,y in coords],fill)
    if kind=='heart':
        pts=[(22,9),(15,3),(7,4),(2,11),(4,19),(22,37),(40,19),(42,11),(37,4),(29,3),
             (12,14),(32,14),(22,23)]
        for face,color in [('012a','#ff9aab'),('23a','#ffd5cd'),('34a','#fc6879'),('45a','#e52c56'),
                           ('a5c','#b4113c'),('0ac','#ff4564'),('09b','#f54a65'),('98b','#ff9c92'),
                           ('87b','#ff616a'),('76b','#e6244b'),('65b','#b0173c'),('b5c','#870c32'),
                           ('0bc','#df1745')]:
            poly([pts[int(ch,16)] for ch in face],color)
    else:
        gold = kind=='gold'
        base,light,mid,shadow = (('#905529','#ffe2a0','#dc9651','#4c3126') if gold else
                                 ('#47465f','#b0aec4','#787993','#26263a'))
        poly([(4,13),(22,5),(40,13),(40,29),(22,38),(4,29)],shadow)
        poly([(4,12),(22,4),(40,12),(22,20)],mid)
        poly([(4,12),(22,20),(22,36),(4,28)],base)
        poly([(22,20),(40,12),(40,28),(22,36)],shadow)
        for offset in [4,13]:
            u=4+offset
            v=12+offset*4/9
            poly([(u,v),(u+18,v-8),(u+20,v-7),(u+2,v+1)],light)
            poly([(u,v),(u+2,v+1),(u+2,v+17),(u,v+16)],mid)
        poly([(4,16),(22,24),(40,16),(40,18),(22,26),(4,18)],light)
        poly([(19,22),(25,22),(25,28),(19,28)],mid)
        d.ellipse((84,96,92,104),fill=shadow)
    return im.resize((44,40),Image.Resampling.LANCZOS)


@lru_cache(maxsize=1)
def backdrop():
    im=Image.new('RGB',(540,306),'#151623')
    d=ImageDraw.Draw(im)
    for i in range(245,0,-1):
        a=(1-i/245)**2
        d.ellipse((230-i,145-i,230+i,145+i),fill=(int(21+77*a),int(22+3*a),int(35+32*a)))
    for x in range(-300,600,32):
        d.line((x,306,x+306,0),fill='#272435')
        d.line((x,0,x+306,306),fill='#272435')
    return im


def board(assets, labels, opened, mode, demo=False):
    im = backdrop().copy()
    d = ImageDraw.Draw(im)
    for k, lab in enumerate(labels):
        row,col = divmod(k,6)
        x,y = 54+col*86, 48+row*70
        heart = lab=='heart' and mode!='bags' and k not in opened
        gold = lab=='big' and mode!='heart' and k not in opened
        if heart:
            glow = Image.new('RGBA',(126,110))
            ImageDraw.Draw(glow).rounded_rectangle((28,26,98,84),12,fill='#ff315788')
            glow=glow.filter(ImageFilter.GaussianBlur(13))
            im.paste(glow,(x-63,y-55),glow)
        d.rounded_rectangle((x-36,y-29,x+36,y+29),10,
                            fill='#482032' if heart else '#302627' if gold else '#212331',
                            outline=ROSE if heart else '#9e7045' if gold else '#353749',
                            width=2 if heart else 1)
        if k in opened:
            d.line((x-8,y-8,x+8,y+8),fill=DIM,width=2)
            d.line((x-8,y+8,x+8,y-8),fill=DIM,width=2)
        else:
            tile = icon('heart' if heart else 'gold' if gold else 'crate')
            im.paste(tile,(x-22,y-21),tile)
    return ImageTk.PhotoImage(im, master=assets)


def header(c):
    c.configure(cursor='')
    c.create_rectangle(0,0,960,72,fill='#15161f',outline='')
    c.create_line(0,71,960,71,fill=EDGE)
    c.logo = ImageTk.PhotoImage(icon('heart').resize((35,32),Image.Resampling.LANCZOS),master=c)
    c.create_image(43,36,image=c.logo)
    text(c,70,35,'Dark Carnival',20,TEXT,True)
    text(c,208,37,'STUDIO',11,ROSE,True)
    text(c,930,36,'DOTA 2    /    MYSTERY SHUFFLE',11,DIM,True,'e')
