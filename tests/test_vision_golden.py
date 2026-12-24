"""Golden-тесты зрения на реальных кадрах записи (без внешнего видео).

Кадры лежат в tests/fixtures/golden/*.jpg (1440x810, JPEG q90, <300 КБ),
эталонные значения — в tests/fixtures/golden/vision_golden.json. Проверяем
Grid/Evidence/loot_metrics/loot_visible/occupancy/start_signal/panel/timer:
любое незаметное изменение алгоритма или констант зрения ломает тест.
"""
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from darkcarnival import config, constants, trigger, vision

GOLDEN = Path(__file__).resolve().parent / 'fixtures' / 'golden'
GOLDEN_JSON = GOLDEN / 'vision_golden.json'

# Допуски: метрики/заполненность — доли side² (устойчивы к округлению JSON и
# различиям декодера JPEG), оценки шаблонов — корреляции 0..1.
METRICS_ATOL = 2e-3
OCCUPANCY_ATOL = 2e-3
SCORES_ATOL = 1e-3
SLOTS_ATOL = 1e-3      # пиксели кадра 1440x810
GRID_ATOL = 1e-4
MAX_FRAME_BYTES = 300 * 1024
N_SLOTS = 24


def _norm(section):
    return {
        'gold': np.asarray(section['loot_metrics']['gold'], dtype=np.float64),
        'red': np.asarray(section['loot_metrics']['red'], dtype=np.float64),
        'blue': np.asarray(section['loot_metrics']['blue'], dtype=np.float64),
        'loot_visible': np.asarray(section['loot_visible'], dtype=bool),
        'occupancy': np.asarray(section['occupancy'], dtype=np.float64),
    }


class VisionGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(GOLDEN_JSON, 'r', encoding='utf-8') as f:
            cls.data = json.load(f)
        cls.W, cls.H = cls.data['meta']['frame_size']
        cls.cfg = config.default_config()
        cls.grid = vision.Grid.from_config(cls.cfg, cls.W, cls.H)
        cls.frames = {}
        cls.computed = {}
        for item in cls.data['frames']:
            path = GOLDEN / item['file']
            frame = cv2.imread(str(path))
            if frame is None:
                raise RuntimeError(f'cannot read golden frame: {path}')
            cls.frames[item['file']] = frame
            ev = vision.Evidence(frame, cls.grid)
            gold, red, blue = vision.loot_metrics(ev)
            cls.computed[item['file']] = {
                'evidence': ev,
                'gold': gold,
                'red': red,
                'blue': blue,
                'loot_visible': vision.loot_visible(gold, red, blue),
                'occupancy': ev.occupancy(),
                'start_signal_score': vision.start_signal_score(frame),
                'start_signal': vision.start_signal(frame),
                'panel_score': trigger.panel_score(frame),
                'panel_visible': trigger.panel_visible(frame),
                'timer_state': trigger.timer_state(frame),
            }

    # ---- сами фикстуры ------------------------------------------------

    def test_golden_frames_are_small_1440x810_jpegs(self):
        self.assertGreaterEqual(len(self.data['frames']), 3)
        self.assertEqual((self.W, self.H), (1440, 810))
        seen = set()
        for item in self.data['frames']:
            path = GOLDEN / item['file']
            with self.subTest(frame=item['file']):
                self.assertTrue(path.is_file(), f'missing golden frame: {path}')
                self.assertNotIn(item['file'], seen)
                seen.add(item['file'])
                size = path.stat().st_size
                self.assertLess(size, MAX_FRAME_BYTES,
                                f'{item["file"]}: {size} bytes (limit {MAX_FRAME_BYTES})')
                frame = self.frames[item['file']]
                self.assertEqual(frame.shape, (self.H, self.W, 3))
                self.assertEqual(frame.dtype, np.uint8)
                # Кадры не пустые/не однотонные.
                self.assertGreater(float(frame.std()), 5.0)

    def test_golden_json_meta_matches_runtime(self):
        self.assertEqual(self.data['meta']['frame_size'], [vision.REF_W, vision.REF_H])
        self.assertEqual(self.data['meta']['config'], 'config.default_config()')
        self.assertEqual(self.cfg['corners'], [list(p) for p in vision.REF_CORNERS])

    # ---- сетка и слоты ------------------------------------------------

    def test_grid_slot_anchors_locked_to_golden(self):
        g = self.data['grid']
        self.assertEqual(self.grid.corners, [tuple(p) for p in g['corners']])
        self.assertEqual(list(self.grid.roi), g['roi'])
        self.assertEqual(self.grid.small_w, g['small_w'])
        self.assertEqual(self.grid.small_h, g['small_h'])
        self.assertAlmostEqual(self.grid.k, g['k'], delta=1e-6)
        np.testing.assert_allclose(self.grid.row_side, g['row_side'],
                                   rtol=0.0, atol=GRID_ATOL)
        np.testing.assert_allclose(self.grid.side, g['side'],
                                   rtol=0.0, atol=GRID_ATOL)
        np.testing.assert_allclose(self.grid.slots, g['slots'],
                                   rtol=0.0, atol=SLOTS_ATOL)

    def test_grid_slot_centers_sanity(self):
        grid = self.grid
        self.assertEqual(grid.slots.shape, (N_SLOTS, 2))
        self.assertEqual(grid.side.shape, (N_SLOTS,))
        self.assertTrue(np.isfinite(grid.slots).all())
        self.assertTrue(np.isfinite(grid.side).all())
        # Все 24 якоря внутри кадра, ряды сверху вниз, слева направо.
        self.assertTrue(((grid.slots[:, 0] >= 0) & (grid.slots[:, 0] <= self.W)).all())
        self.assertTrue(((grid.slots[:, 1] >= 0) & (grid.slots[:, 1] <= self.H)).all())
        rows = grid.slots.reshape(constants.ROWS, constants.COLS, 2)
        for r in range(constants.ROWS):
            xs = rows[r, :, 0]
            self.assertTrue((np.diff(xs) > 0).all(), f'row {r} not left-to-right: {xs}')
            ys = rows[r, :, 1]
            # Ряды почти горизонтальны (лёгкий наклон перспективы эталонных углов).
            self.assertLess(float(np.ptp(ys)), 5.0, f'row {r} is not horizontal: {ys}')
        self.assertTrue((np.diff(rows[:, 0, 1]) > 0).all(), 'rows must go top-down')
        # side = row_side[ряд], row_side растёт сверху вниз (перспектива).
        self.assertTrue((grid.row_side > 0).all())
        self.assertTrue((np.diff(grid.row_side) > 0).all())
        np.testing.assert_allclose(
            grid.side, np.repeat(grid.row_side, constants.COLS), rtol=0, atol=1e-12)
        # side_at_y на центрах рядов совпадает с row_side.
        for r in range(constants.ROWS):
            y = rows[r, 0, 1]
            self.assertAlmostEqual(float(grid.side_at_y(y)), float(grid.row_side[r]),
                                   places=9)
        # Якоря — это гомография H, применённая к сетке (c/(COLS-1), r/(ROWS-1)).
        for r in range(constants.ROWS):
            for c in range(constants.COLS):
                q = grid.H @ np.array([c / (constants.COLS - 1), r / (constants.ROWS - 1), 1.0])
                expected = q[:2] / q[2]
                np.testing.assert_allclose(grid.slots[r * constants.COLS + c], expected,
                                           rtol=0.0, atol=1e-6)
        # from_config(default_config) == Grid(REF_CORNERS); ROI в пределах кадра.
        plain = vision.Grid(vision.REF_CORNERS, self.W, self.H)
        np.testing.assert_allclose(grid.slots, plain.slots, rtol=0.0, atol=1e-9)
        x0, y0, x1, y1 = grid.roi
        self.assertTrue(0 <= x0 < x1 <= self.W and 0 <= y0 < y1 <= self.H)

    # ---- метрики лута -------------------------------------------------

    def test_loot_metrics_match_golden(self):
        for item in self.data['frames']:
            exp = _norm(item)
            got = self.computed[item['file']]
            with self.subTest(frame=item['file']):
                for key in ('gold', 'red', 'blue'):
                    arr = np.asarray(got[key], dtype=np.float64)
                    self.assertEqual(arr.shape, (N_SLOTS,), key)
                    self.assertTrue(np.isfinite(arr).all(), key)
                    self.assertTrue((arr >= 0.0).all(), key)
                    np.testing.assert_allclose(arr, exp[key], rtol=0.0,
                                               atol=METRICS_ATOL, err_msg=key)

    def test_loot_visible_matches_golden_exactly(self):
        for item in self.data['frames']:
            exp = _norm(item)['loot_visible']
            got = self.computed[item['file']]
            gold, red, blue = got['gold'], got['red'], got['blue']
            with self.subTest(frame=item['file']):
                vis = np.asarray(got['loot_visible'])
                self.assertEqual(vis.dtype, np.bool_)
                self.assertEqual(vis.shape, (N_SLOTS,))
                np.testing.assert_array_equal(vis, exp)
                # Та же маска, посчитанная по порогам constants.py.
                derived = ((gold > constants.LOOT_VISIBLE_GOLD)
                           | (red > constants.LOOT_VISIBLE_RED)
                           | (blue > constants.LOOT_VISIBLE_BLUE))
                np.testing.assert_array_equal(vis, derived)
        # Контрольные точки сюжета записи: 3 кадра показа лута, старт и конец.
        vis_by_file = {item['file']: self.computed[item['file']]['loot_visible']
                       for item in self.data['frames']}
        self.assertEqual(int(np.sum(vis_by_file['reveal_08_0s.jpg'])), 15)
        self.assertEqual(int(np.sum(vis_by_file['reveal_09_5s.jpg'])), 24)
        self.assertEqual(int(np.sum(vis_by_file['reveal_12_0s.jpg'])), 24)
        self.assertLessEqual(int(np.sum(vis_by_file['start_27_0s.jpg'])), 4)
        self.assertLessEqual(int(np.sum(vis_by_file['end_47_0s.jpg'])), 4)

    # ---- оценки старта/панели/таймера --------------------------------

    def test_start_signal_scores_match_golden(self):
        for item in self.data['frames']:
            got = self.computed[item['file']]
            with self.subTest(frame=item['file']):
                self.assertAlmostEqual(float(got['start_signal_score']),
                                       float(item['start_signal_score']),
                                       delta=SCORES_ATOL)
                self.assertIs(got['start_signal'], item['start_signal'])
                self.assertIs(type(got['start_signal']), bool)
                self.assertEqual(got['start_signal'],
                                 got['start_signal_score'] > constants.START_SIGNAL_MIN)
        # На реальном старте («НАЧАЛИ», 27.0 с) сигнал уверенно выше порога,
        # на показе лута и в конце игры — ниже.
        by_file = {item['file']: self.computed[item['file']]
                   for item in self.data['frames']}
        self.assertIs(by_file['start_27_0s.jpg']['start_signal'], True)
        self.assertGreater(by_file['start_27_0s.jpg']['start_signal_score'], 0.8)
        for name in ('reveal_08_0s.jpg', 'reveal_09_5s.jpg', 'reveal_12_0s.jpg',
                     'end_47_0s.jpg'):
            self.assertIs(by_file[name]['start_signal'], False)
            self.assertLess(by_file[name]['start_signal_score'],
                            constants.START_SIGNAL_MIN)

    def test_panel_scores_match_golden(self):
        for item in self.data['frames']:
            got = self.computed[item['file']]
            with self.subTest(frame=item['file']):
                self.assertAlmostEqual(float(got['panel_score']),
                                       float(item['panel_score']),
                                       delta=SCORES_ATOL)
                self.assertIs(got['panel_visible'], item['panel_visible'])
                self.assertIs(type(got['panel_visible']), bool)
                self.assertEqual(got['panel_visible'],
                                 got['panel_score'] >= constants.PANEL_MIN)
                # Во всех пяти кадрах панель «ИГРА В ЯЩИКИ» реально видна.
                self.assertGreater(got['panel_score'], 0.95)
                self.assertIs(got['panel_visible'], True)

    def test_timer_state_matches_golden(self):
        expected = {item['file']: item['timer_state'] for item in self.data['frames']}
        for item in self.data['frames']:
            got = self.computed[item['file']]
            with self.subTest(frame=item['file']):
                self.assertIsInstance(got['timer_state'], str)
                self.assertEqual(got['timer_state'], item['timer_state'])
        self.assertEqual(expected, {
            'reveal_08_0s.jpg': trigger.TITLE,
            'reveal_09_5s.jpg': trigger.TITLE,
            'reveal_12_0s.jpg': trigger.TITLE,
            'start_27_0s.jpg': trigger.DIGITS,
            'end_47_0s.jpg': trigger.END,
        })

    # ---- Evidence / occupancy -----------------------------------------

    def test_evidence_occupancy_matches_golden(self):
        for item in self.data['frames']:
            exp = _norm(item)['occupancy']
            got = self.computed[item['file']]
            ev = got['evidence']
            occ = np.asarray(got['occupancy'], dtype=np.float64)
            with self.subTest(frame=item['file']):
                self.assertEqual(occ.shape, (N_SLOTS,))
                self.assertTrue(np.isfinite(occ).all())
                self.assertTrue(((occ >= 0.0) & (occ <= 1.0)).all())
                np.testing.assert_allclose(occ, exp, rtol=0.0,
                                           atol=OCCUPANCY_ATOL)
                # Повторный вызов (кэш индексов оккупации на сетке) — тот же ответ.
                np.testing.assert_array_equal(ev.occupancy(), occ)
                # Карта улик Evidence согласована с сеткой.
                self.assertEqual(ev.map.shape, (self.grid.small_h, self.grid.small_w))
                self.assertEqual(ev.ii.shape, (self.grid.small_h + 1, self.grid.small_w + 1))
                rx0, ry0, rx1, ry1 = self.grid.roi
                self.assertEqual(ev.hsv.shape, (ry1 - ry0, rx1 - rx0, 3))
                # float32 INTER_AREA может дать 1.0000002 на краях [0, 1].
                self.assertTrue((ev.map >= -1e-5).all())
                self.assertTrue((ev.map <= 1.0 + 1e-5).all())

    def test_occupancy_slot_centers_sanity(self):
        # На старте раунда (27.0 с) ящики стоят на всех 24 слотах сетки:
        # occupancy у центров крышек высокий почти везде.
        start_occ = np.asarray(self.computed['start_27_0s.jpg']['occupancy'])
        self.assertGreater(float(start_occ.mean()), 0.5)
        self.assertGreaterEqual(int(np.sum(start_occ > 0.4)), 20)
        # Во время показа лута (8.0/9.5/12.0 с) ящиков на поле уже нет —
        # средняя заполненность центров низкая.
        for name in ('reveal_08_0s.jpg', 'reveal_09_5s.jpg', 'reveal_12_0s.jpg'):
            occ = np.asarray(self.computed[name]['occupancy'])
            self.assertLess(float(occ.mean()), 0.1, name)
            self.assertLess(float(occ.max()), 0.35, name)
        # Ручная проверка occupancy через box_mean по тем же центрам слотов.
        ev = self.computed['start_27_0s.jpg']['evidence']
        pts = self.grid.to_small(self.grid.slots)
        half = constants.OCCUPANCY_HALF_FACTOR * self.grid.side * self.grid.k
        direct = ev.box_mean(pts, half)
        np.testing.assert_allclose(direct, start_occ, rtol=0.0, atol=1e-9)


if __name__ == '__main__':
    unittest.main()
