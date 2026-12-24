"""Проверка на записи: тот же Session, что и в живом режиме, но кадры из файла.

    python -m darkcarnival.analyzer "запись.mp4" [--gt ground_truth.json] [--out папка] [--step N]

Печатает ход игры, итоговую карту и сохраняет картинку-отчёт.
--step N — брать каждый N-й кадр (проверка, как трекер переживёт низкий FPS).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

from . import config as cfgmod
from .session import SETTLED, LOW_CONF, make_picks
from .watcher import Watcher
from .vision import N_SLOTS, COLS, BIG, HEART, LOOT_RU, Grid

GT_CODE = {'B': BIG, 'H': HEART, 'S': 'other', 'T': 'other'}


def iter_video(path, step=1):
    """Итератор (t, кадр BGR) из видеофайла; step — брать каждый N-й кадр."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f'не открывается видео: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                yield i / fps, frame
            i += 1
    finally:
        cap.release()


def run(path, cfg, step=1, on_frame=None, background=True):
    """Прогнать запись через Watcher/Session. Возвращает (session, снимок кадра «готово», результат)."""
    return run_frames(iter_video(path, step), cfg, on_frame, background)


def run_frames(frames, cfg, on_frame=None, background=True, watcher_out=None):
    """Любой поток (t, кадр BGR) через Watcher + Session — ровно как в живом режиме.

    Watcher всегда стартует игру только по цепочке «панель „ИГРА В ЯЩИКИ“ → таймер
    „САЙДШОУ N“» (IDLE → ARMED → GAME), независимо от background: параметр оставлен
    только для совместимости сигнатуры. run_frames принудительно ставит
    after_game='exit', поэтому анализ останавливается в конце первой игры.
    Возвращает (session игры, кадр «ГОТОВО», его Result, последний Result).
    """
    cfg = dict(cfg)
    cfg['after_game'] = 'exit'
    w = None
    snap = None
    snap_res = None
    res = None
    for t, frame in frames:
        if w is None:
            h, wd = frame.shape[:2]
            w = Watcher(Grid.from_config(cfg, wd, h), cfg, simulate=True, background=background)
            if watcher_out is not None:
                watcher_out.append(w)
        res = w.update(frame, t)
        if res.phase == SETTLED and snap is None:
            snap, snap_res = frame.copy(), res
        if on_frame:
            on_frame(t, frame, res)
        if res.finished:
            break
    if w is None:
        raise RuntimeError('в записи нет кадров')
    sess = w.last_game or w.session
    return sess, snap, snap_res, res


def compare_gt(sess, gt):
    """Сравнение с ground truth: reveal, волны, итог."""
    out = {}
    rev_gt = [GT_CODE[c] for c in gt['reveal']['loot']]
    out['reveal_ok'] = sum(1 for k in range(N_SLOTS) if rev_gt[k] == sess.reveal[k])
    per = []
    for i, b in enumerate(gt['bursts']):
        want = {tuple(sorted(p)) for p in b['pairs']}
        got = set(tuple(sorted(p)) for p in sess.decoder.bursts[i]['pairs']) if i < len(sess.decoder.bursts) else set()
        per.append((i + 1, len(want & got), len(want), sorted(got - want), sorted(want - got)))
    out['bursts'] = per
    out['n_bursts'] = (len(sess.decoder.bursts), len(gt['bursts']))
    fin_gt = [GT_CODE[c] for c in gt['final']['loot']]
    out['final_ok'] = sum(1 for k in range(N_SLOTS) if fin_gt[k] == sess.labels[k])
    conf = sess.slot_conf()
    out['final_wrong_flagged'] = [k for k in range(N_SLOTS) if fin_gt[k] != sess.labels[k] and conf[k] < LOW_CONF]
    out['final_wrong_unflagged'] = [k for k in range(N_SLOTS) if fin_gt[k] != sess.labels[k] and conf[k] >= LOW_CONF]
    out['flagged'] = [k for k in range(N_SLOTS) if conf[k] < LOW_CONF]
    out['final_gt'] = fin_gt
    return out


# ---------------------------------------------------------------- картинка

def draw_markers(img, grid, labels, picks, opened=()):
    """Нарисовать на кадре метки лута, выбор и открытые слоты."""
    for k, (x, y) in enumerate(grid.slots):
        lab = labels[k]
        r = int(max(10, 0.8 * grid.side[k]))
        p = (int(x), int(y))
        if lab == HEART:
            cv2.circle(img, p, r, (80, 80, 255), 3, cv2.LINE_AA)
            cv2.putText(img, 'HP', (p[0] - 12, p[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 255), 2, cv2.LINE_AA)
        elif lab == BIG:
            cv2.circle(img, p, r, (40, 200, 255), 2, cv2.LINE_AA)
            cv2.putText(img, '500', (p[0] - 16, p[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 200, 255), 2, cv2.LINE_AA)
        if k in picks:
            cv2.circle(img, p, r + 7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f'{picks.index(k) + 1}', (p[0] + r + 4, p[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if k in opened:
            cv2.line(img, (p[0] - r, p[1] - r), (p[0] + r, p[1] + r), (120, 120, 120), 2)
        cv2.putText(img, str(k), (p[0] - r, p[1] - r), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)


def grid_panel(labels, picks, title, gt=None, cw=86, ch=58):
    """Собрать панель-сетку 4x6 с метками (и X при расхождении с gt)."""
    img = np.full((ch * 4 + 34, cw * COLS + 8, 3), (20, 17, 13), np.uint8)
    cv2.putText(img, title, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    for k in range(N_SLOTS):
        r, c = divmod(k, COLS)
        x0, y0 = 4 + c * cw, 30 + r * ch
        lab = labels[k]
        col = {HEART: (60, 60, 200), BIG: (20, 120, 170)}.get(lab, (45, 40, 36))
        cv2.rectangle(img, (x0 + 2, y0 + 2), (x0 + cw - 3, y0 + ch - 3), col, -1)
        if k in picks:
            cv2.rectangle(img, (x0 + 1, y0 + 1), (x0 + cw - 2, y0 + ch - 2), (255, 255, 255), 2)
        txt = {HEART: 'HEART', BIG: '500'}.get(lab, '')
        cv2.putText(img, str(k), (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1, cv2.LINE_AA)
        cv2.putText(img, txt, (x0 + 18, y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if gt is not None and gt[k] != lab:
            cv2.putText(img, 'X', (x0 + cw - 20, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return img


def report_image(path_out, sess, snap, res_final, cmp=None, title=''):
    """Сохранить PNG-отчёт: кадр с метками, панели reveal/итог и лог волн."""
    grid = sess.grid
    base = snap if snap is not None else np.zeros((grid.h, grid.w, 3), np.uint8)
    img = base.copy()
    picks = make_picks(sess.labels, (), conf=sess.slot_conf())
    draw_markers(img, grid, sess.labels, picks)
    scale = 1100.0 / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gt = cmp['final_gt'] if cmp else None
    p1 = grid_panel(sess.reveal, [], 'reveal (ZAPOMINAITE)', None)
    p2 = grid_panel(sess.labels, picks, 'after shuffle (tracker)', gt)
    lines = [title, f'bursts decoded: {len(sess.decoder.bursts)}   picks: {picks}']
    for i, b in enumerate(sess.decoder.bursts):
        lines.append(f'B{i + 1} {b["t0"]:.2f}-{b["t1"]:.2f}s  {len(b["pairs"])} pairs  margin {b["margin"]:.2f}')
    if cmp:
        lines.append(f'vs ground truth: reveal {cmp["reveal_ok"]}/24, final {cmp["final_ok"]}/24')
        for n, ok, tot, extra, miss in cmp['bursts']:
            lines.append(f'  B{n}: {ok}/{tot} pairs' + (f'  extra {extra}' if extra else '') + (f'  missed {miss}' if miss else ''))
    side_w = max(p1.shape[1], 520)
    txt = np.full((max(img.shape[0] - p1.shape[0] - p2.shape[0], 30 + 19 * len(lines)), side_w, 3), (20, 17, 13), np.uint8)
    for i, ln in enumerate(lines):
        cv2.putText(txt, ln, (8, 20 + 19 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

    def padw(a):
        return cv2.copyMakeBorder(a, 0, 0, 0, side_w - a.shape[1], cv2.BORDER_CONSTANT, value=(20, 17, 13))
    col = np.vstack([padw(p1), padw(p2), txt])
    h = max(col.shape[0], img.shape[0])
    col = cv2.copyMakeBorder(col, 0, h - col.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 17, 13))
    img = cv2.copyMakeBorder(img, 0, h - img.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 17, 13))
    out = np.hstack([img, col])
    cv2.imwrite(path_out, out)
    return path_out


# ---------------------------------------------------------------- CLI

def analyze(path, base_dir, gt_path=None, out_dir=None, step=1, quiet=False):
    """Прогнать запись через Watcher/Session, сверить с gt и сохранить отчёт."""
    cfg = cfgmod.load(base_dir)
    t0 = time.perf_counter()
    sess, snap, snap_res, res = run(path, cfg, step)
    dt = time.perf_counter() - t0
    if not quiet:
        for t, txt in sess.log:
            print(f'[{t:6.2f}s] {txt}')
        print()
        conf = sess.slot_conf()
        print('Итог (что лежит в ящиках после перемешивания; ? — низкая уверенность):')
        for r in range(4):
            row = []
            for c in range(COLS):
                k = r * COLS + c
                q = '?' if conf[k] < LOW_CONF else ' '
                row.append(f'#{k:<2} {LOOT_RU[sess.labels[k]]:<9}{q}')
            print('   ' + ' | '.join(row))
        print('Лучшие:', ', '.join(f'#{k} {LOOT_RU[sess.labels[k]]}' for k in make_picks(sess.labels, conf=conf)) or '—')
        print(f'обработано за {dt:.1f} с')
    cmp = None
    if gt_path:
        with open(gt_path, encoding='utf-8') as f:
            gt = json.load(f)
        cmp = compare_gt(sess, gt)
        if not quiet:
            print(f'\nСверка с эталоном: reveal {cmp["reveal_ok"]}/24, волн {cmp["n_bursts"][0]}/{cmp["n_bursts"][1]}, '
                  f'итог {cmp["final_ok"]}/24')
            for n, ok, tot, extra, miss in cmp['bursts']:
                print(f'  волна {n}: {ok}/{tot} пар' + (f', лишние {extra}' if extra else '') + (f', пропущены {miss}' if miss else ''))
    out_png = None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0]
        out_png = report_image(os.path.join(out_dir, f'report_{name}.png'), sess, snap, res, cmp,
                               title=os.path.basename(path) + (f'  (every {step}th frame)' if step > 1 else ''))
        if not quiet:
            print('отчёт:', out_png)
    return sess, cmp, out_png


def main(argv=None):
    """CLI-точка входа анализатора видео."""
    ap = argparse.ArgumentParser(prog='python -m darkcarnival.analyzer')
    ap.add_argument('video')
    ap.add_argument('--gt')
    ap.add_argument('--out')
    ap.add_argument('--step', type=int, default=1)
    a = ap.parse_args(argv)
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    analyze(a.video, base, a.gt, a.out or os.path.join(base, 'out'), a.step)
    return 0


if __name__ == '__main__':
    sys.exit(main())
