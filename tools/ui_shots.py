"""Скриншоты окна-схемы для фиктивных состояний (под Xvfb).

  xvfb-run -s '-screen 0 1280x900x24' python dev/ui_shots.py --root <пакетный каталог> --prefix after
Нужен mss + numpy + opencv (захват X-экрана).
"""
import argparse
import os
import sys
from types import SimpleNamespace as NS

HEART, BIG, OTHER, UNK = 'heart', 'big', 'other', 'unknown'


def base_labels():
    lab = [OTHER] * 24
    for k in (3, 10, 14, 20, 22):
        lab[k] = BIG
    lab[7] = HEART
    return lab


def make(**kw):
    d = dict(t=0.0, phase='idle', labels=[UNK] * 24, reveal=[UNK] * 24, preview=[UNK] * 24, opened=[],
             picks=[], bursts=0, in_burst=False, quality=0.0, reveal_conf=0.0, crates=0, loot_seen=0,
             has_answer=False, note='', paused=False, mouse_locked=False, finished=False,
             stage='idle', conf=[1.0] * 24, bursts_expected=7)
    d.update(kw)
    return NS(**d)


def states():
    lab = base_labels()
    conf = [0.95] * 24
    conf[20] = 0.45
    prev = base_labels()
    return [
        ('idle', make(), False, ''),
        ('armed', make(stage='armed', crates=0), False, ''),
        ('reveal', make(stage='game', phase='reveal', preview=prev, loot_seen=24, mouse_locked=True), False,
         'обработка   58 к/с'),
        ('shuffle', make(stage='game', phase='shuffle', bursts=2, in_burst=True, crates=24, mouse_locked=True),
         False, 'обработка   60 к/с'),
        ('settled', make(stage='game', phase='settled', labels=lab, conf=conf, picks=[7, 3, 10], bursts=7,
                         crates=24, has_answer=True, paused=True), True, 'обработка   60 к/с'),
        ('opening', make(stage='game', phase='opening', labels=lab, picks=[10, 14, 20], opened=[7, 3], bursts=7,
                         crates=22, has_answer=True), False, ''),
        ('finished', make(stage='done', phase='idle', labels=lab, picks=[], opened=[7, 3, 10, 14, 20, 22],
                          bursts=7, crates=2, has_answer=True, finished=True, paused=True), True, ''),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--scale', type=int, default=2)
    a = ap.parse_args()
    sys.path.insert(0, a.root)
    import tkinter as tk
    import mss
    import numpy as np
    import cv2
    from darkcarnaval import ui
    root = tk.Tk()
    root.withdraw()
    os.makedirs(a.out, exist_ok=True)
    for name, res, paused, extra in states():
        g = ui.GridWindow(root)
        g.place(40, 40)
        g.render(res, paused, extra)
        for _ in range(10):
            root.update()
        root.after(150)
        root.update()
        x, y = g.win.winfo_rootx(), g.win.winfo_rooty()
        w, h = g.win.winfo_width(), g.win.winfo_height()
        with mss.mss() as s:
            img = np.array(s.grab({'left': x, 'top': y, 'width': w, 'height': h}))[:, :, :3]
        if a.scale > 1:
            img = cv2.resize(img, (w * a.scale, h * a.scale), interpolation=cv2.INTER_NEAREST)
        p = os.path.join(a.out, f'{a.prefix}_{name}.png')
        cv2.imwrite(p, img)
        print(p, w, h)
        g.destroy()
    root.destroy()


if __name__ == '__main__':
    main()
