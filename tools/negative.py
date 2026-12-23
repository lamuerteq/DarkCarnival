"""Отрезки без начала мини-игры не должны запускать игру/блокировку.

    python tools/negative.py
"""
import os, sys
import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from darkcarnival import config as cfgmod, analyzer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1 = os.path.join(ROOT, '2026-12-21 17-13-48.mp4')
V2 = os.path.join(ROOT, '2026-12-22 15-54-25.mp4')
if not os.path.exists(V2):
    V2_LEGACY = os.path.join(ROOT, '2026-12-22_15-54-25.mp4')
    if os.path.exists(V2_LEGACY):
        V2 = V2_LEGACY


def seg(path, a, b, mask_panel=False, mask_timer=False):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, int(a * 60)); i = int(a * 60)
    while i < b * 60:
        ok, f = cap.read()
        if not ok: break
        if mask_panel:
            f[40:260, 0:280] = cv2.GaussianBlur(f[40:260, 0:280], (31, 31), 0)
        if mask_timer:
            f[0:44, 656:784] = 20
        yield i / 60.0, f
        i += 1


cases = [
    ('v2 0-5.9 s: отсчёт идёт, старта ещё нет', V2, 0.0, 5.9, {}),
    ('v2 43.8-48.6 s: после игры (0:00 → «Спасайтесь!»)', V2, 43.8, 48.6, {}),
    ('v1 36.0-42.8 s: после игры', V1, 36.0, 42.8, {}),
    ('v2 0-5.9 s без панели', V2, 0.0, 5.9, dict(mask_panel=True)),
    ('v2 25-43 s: середина игры, программа запущена поздно', V2, 25.0, 43.0, {}),
]
bad = 0
for name, path, a, b, kw in cases:
    out = []
    sess, *_ = analyzer.run_frames(seg(path, a, b, **kw), cfgmod.default_config(), watcher_out=out)
    w = out[0]
    starts = [(round(t, 2), txt) for t, txt in w.log if 'СТАРТ' in txt or 'игра идёт' in txt or 'заблокирована' in txt]
    print(f'{name}: стадия в конце = {w.stage}; старты/блокировки: {starts or "нет"}')
    bad += bool(starts)
print('NEGATIVE OK' if not bad else f'NEGATIVE FAILED: {bad}')
sys.exit(1 if bad else 0)
