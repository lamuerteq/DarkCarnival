"""Сквозная проверка на эталонных записях (видео в git не входят).

Положи `2026-12-21 17-13-48.mp4` и/или `2026-12-22 15-54-25.mp4` в корень
репозитория — иначе тест пропускается."""
import json
from pathlib import Path
import unittest

from darkcarnival import analyzer, config

ROOT = Path(__file__).resolve().parents[1]
CASES = [('2026-12-21 17-13-48.mp4', 'ground_truth.json', (1.9, 2.5), (21.0, 21.8)),
         ('2026-12-22 15-54-25.mp4', 'ground_truth_2.json', (6.0, 6.6), (24.7, 25.6))]
# Старое имя с подчёркиванием вместо пробела — поддерживаем как запасной вариант.
LEGACY_NAMES = {'2026-12-22 15-54-25.mp4': '2026-12-22_15-54-25.mp4'}


class ReferenceVideoTests(unittest.TestCase):
    def test_reference_videos(self):
        ran = 0
        for video, gt_name, lock_win, unlock_win in CASES:
            path = ROOT / video
            if not path.exists() and video in LEGACY_NAMES:
                path = ROOT / LEGACY_NAMES[video]
            if not path.exists():
                continue
            ran += 1
            with self.subTest(video=video):
                sess, *_ = analyzer.run(str(path), config.default_config())
                gt = json.loads((ROOT / 'tools' / gt_name).read_text(encoding='utf-8'))
                c = analyzer.compare_gt(sess, gt)
                self.assertEqual(c['reveal_ok'], 24)
                self.assertEqual(c['final_ok'], 24)
                self.assertEqual(c['n_bursts'], (7, 7))
                lock = [t for t, x in sess.log if 'мышь заблокирована' in x]
                unlock = [t for t, x in sess.log if 'мышь разблокирована' in x]
                self.assertTrue(lock_win[0] <= lock[0] <= lock_win[1])
                self.assertTrue(unlock_win[0] <= unlock[0] <= unlock_win[1])
        if not ran:
            self.skipTest('эталонных видео нет в корне репозитория')


if __name__ == '__main__':
    unittest.main()
