"""Устойчивость: тот же Watcher+Session на искажённых вариантах записи.

    python tools/robust.py "<видео>" <ground_truth.json> [--quick]

Ожидаемые моменты (старт/разблокировка/конец) берутся из EXPECT по имени файла.
"""
import json, sys, os, random
import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from darkcarnival import config as cfgmod, analyzer

EXPECT = {   # lock = смена таймера → «САЙДШОУ»; unlock = конец 7-й волны; close = поле опустело
    '2026-12-21 17-13-48.mp4': dict(lock=(1.9, 2.5), unlock=(21.0, 21.8), close=(34.0, 37.5)),
    '2026-12-22 15-54-25.mp4': dict(lock=(6.0, 6.6), unlock=(24.7, 25.6), close=(42.0, 45.5)),
    '2026-12-22_15-54-25.mp4': dict(lock=(6.0, 6.6), unlock=(24.7, 25.6), close=(42.0, 45.5)),
}
VID = sys.argv[1]
with open(sys.argv[2], 'r', encoding='utf-8') as _f:
    GT = json.load(_f)
QUICK = '--quick' in sys.argv
EXP = EXPECT[os.path.basename(VID)]
cfg = cfgmod.default_config()


def frames(keep=1.0, seed=0, size=None, gain=1.0, offset=0, step=1):
    rng = random.Random(seed)
    cap = cv2.VideoCapture(VID); i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        t = i / 60.0; i += 1
        if (i - 1 - offset) % step: continue
        if keep < 1.0 and rng.random() > keep: continue
        if size: f = cv2.resize(f, size, interpolation=cv2.INTER_AREA if size[0] < 1440 else cv2.INTER_LINEAR)
        if gain != 1.0: f = cv2.convertScaleAbs(f, alpha=gain)
        yield t, f


variants = [
  ('60fps', {}),
  ('30fps offset1', dict(step=2, offset=1)),
  ('20fps offset2', dict(step=3, offset=2)),
  ('15fps offset3', dict(step=4, offset=3)),
  ('12fps offset4', dict(step=5, offset=4)),
  ('random 50% drop s1', dict(keep=0.5, seed=1)),
  ('random 50% drop s2', dict(keep=0.5, seed=2)),
  ('random 67% drop s3', dict(keep=0.33, seed=3)),
  ('random 67% drop s4', dict(keep=0.33, seed=4)),
  ('1920x1080', dict(size=(1920, 1080))),
  ('1280x720', dict(size=(1280, 720))),
  ('1280x720 30fps', dict(size=(1280, 720), step=2)),
  ('darker x0.85', dict(gain=0.85)),
  ('brighter x1.15', dict(gain=1.15)),
]
if QUICK:
    variants = variants[:1]
which = os.environ.get('VARIANT')
if which:
    variants = [v for v in variants if v[0] == which]
fails = []
for name, kw in variants:
    sess, *_ = analyzer.run_frames(frames(**kw), cfg)
    c = analyzer.compare_gt(sess, GT)
    pairs = sum(b[1] for b in c['bursts']); total = sum(b[2] for b in c['bursts'])
    extra = sum(len(b[3]) for b in c['bursts'])
    log = sess.log
    locks = [round(t, 2) for t, txt in log if 'мышь заблокирована' in txt]
    unlocks = [round(t, 2) for t, txt in log if 'мышь разблокирована' in txt]
    closes = [round(t, 2) for t, txt in log if 'ИГРА ЗАКОНЧИЛАСЬ' in txt]
    starts = [round(t, 2) for t, txt in log if txt.startswith('СТАРТ')]
    per = ' '.join(f'{b[1]}/{b[2]}' for b in c['bursts'])
    print(f'{name:22s} reveal {c["reveal_ok"]}/24  bursts {c["n_bursts"][0]}/{c["n_bursts"][1]} [{per}] '
          f'(+{extra} extra)  final {c["final_ok"]}/24  start {starts} lock {locks} unlock {unlocks} close {closes}',
          flush=True)
    print(f'{"":22s} flagged «?»: {c["flagged"]}  wrong&flagged {c["final_wrong_flagged"]}  '
          f'WRONG UNFLAGGED {c["final_wrong_unflagged"]}', flush=True)
    strict = c['reveal_ok'] == c['final_ok'] == 24 and pairs == total and extra == 0
    if not strict and not c['final_wrong_unflagged'] and c['reveal_ok'] == 24:
        print(f'{"":22s} (ошибки только в слотах, помеченных «?» — честно)', flush=True)
    ok = (c['reveal_ok'] == 24 and not c['final_wrong_unflagged']
          and len(locks) == len(unlocks) == len(closes) == 1
          and EXP['lock'][0] <= locks[0] <= EXP['lock'][1]
          and EXP['unlock'][0] <= unlocks[0] <= EXP['unlock'][1]
          and EXP['close'][0] <= closes[0] <= EXP['close'][1])
    if not ok:
        fails.append(name)
        acc = getattr(sess, '_acc', None)
        if acc is not None and c['reveal_ok'] < 24:
            gtr = [analyzer.GT_CODE[x] for x in GT['reveal']['loot']]
            g = acc.metrics[:, 0]
            srt = sorted(range(24), key=lambda k: -g[k])
            print('   samples', acc.frames, 'sorted gold:', ' '.join(f'{k}{GT["reveal"]["loot"][k]}:{g[k]:.3f}/{acc.full_gold[k]:.3f}' for k in srt[:15]))
            print('   wrong:', [(k, gtr[k], sess.reveal[k]) for k in range(24) if gtr[k] != sess.reveal[k]])
print('FAILED:' if fails else 'ALL OK', fails)
sys.exit(1 if fails else 0)
