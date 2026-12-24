"""Регрессии кэширования статичных шаблонов и констант (поведение не изменено).

Шаблоны trigger/vision собираются один раз при импорте; индексы окон занятости
Evidence кэшируются на Grid; цвета/шрифт схемы ui не пересоздаются на вызов.
"""
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from darkcarnival import config, trigger, ui, vision
from darkcarnival.shuffle import BurstDecoder
from darkcarnival.vision import Evidence, Grid

FIX = Path(__file__).resolve().parent / 'fixtures'


def make_grid(w=1440, h=810):
    return Grid.from_config(config.default_config(), w, h)


class TriggerTemplateCacheTests(unittest.TestCase):
    def _panel_frame(self, name):
        im = cv2.imread(str(FIX / name))
        self.assertIsNotNone(im, name)
        frame = np.full((810, 1440, 3), 18, np.uint8)
        frame[40:260, 0:280] = im
        return frame

    @staticmethod
    def _snapshot():
        return (
            trigger._TPL_SCALES,
            tuple(trigger._TPL_SCALES.keys()),
            tuple(id(v) for v in trigger._TPL_SCALES.values()),
            trigger._EN_TPL_SCALES,
            tuple(trigger._EN_TPL_SCALES.keys()),
            tuple(id(v) for v in trigger._EN_TPL_SCALES.values()),
        )

    def test_panel_score_reuses_import_time_templates(self):
        before = self._snapshot()
        with patch.object(trigger, '_scaled_templates',
                          side_effect=AssertionError('templates rebuilt')):
            ru = trigger.panel_score(self._panel_frame('panel_tl.jpg'))
            en = trigger.panel_score(self._panel_frame('panel_en.jpg'))
        self.assertGreaterEqual(ru, trigger.PANEL_MIN)
        self.assertGreaterEqual(en, trigger.PANEL_MIN)
        after = self._snapshot()
        self.assertIs(after[0], before[0])
        self.assertIs(after[3], before[3])
        self.assertEqual(after[1], before[1])
        self.assertEqual(after[2], before[2])
        self.assertEqual(after[4], before[4])
        self.assertEqual(after[5], before[5])

    def test_scaled_templates_match_declared_sizes(self):
        for scales, w in ((trigger._TPL_SCALES, trigger.PANEL_TPL_W),
                          (trigger._EN_TPL_SCALES, trigger.PANEL_EN_TPL_W)):
            self.assertEqual(set(scales), set(trigger._SCALE_ORDER))
            for sc, tpl in scales.items():
                self.assertEqual(tpl.dtype, np.float32)
                self.assertEqual(tpl.shape[0], max(1, int(round(trigger.PANEL_TPL_H * sc))))
                self.assertEqual(tpl.shape[1], max(1, int(round(w * sc))))


class VisionTemplateCacheTests(unittest.TestCase):
    def test_start_templates_are_same_module_objects(self):
        templates = vision._START_TEMPLATES
        self.assertIsInstance(templates, tuple)
        self.assertEqual(len(templates), 2)
        self.assertIs(templates[0], vision._START_GLYPHS)
        self.assertIs(templates[1], vision._EN_START_GLYPHS)
        before = tuple(id(t) for t in templates)
        for name in ('start_ru.png', 'start_en.png'):
            crop = cv2.imread(str(FIX / name))
            self.assertIsNotNone(crop, name)
            frame = np.zeros((810, 1440, 3), np.uint8)
            frame[130:130 + crop.shape[0], 600:600 + crop.shape[1]] = crop
            self.assertGreater(vision.start_signal_score(frame), vision.START_SIGNAL_MIN)
            self.assertIs(vision.start_signal(frame), True)
            self.assertIs(vision._START_TEMPLATES, templates)
            self.assertEqual(tuple(id(t) for t in vision._START_TEMPLATES), before)


class VisionGridCacheTests(unittest.TestCase):
    def test_grid_precomputes_static_arrays(self):
        grid = make_grid()
        self.assertEqual(grid.H.shape, (3, 3))
        self.assertEqual(grid.slots.shape, (vision.N_SLOTS, 2))
        self.assertEqual(grid.row_side.shape, (vision.ROWS,))
        self.assertEqual(grid.side.shape, (vision.N_SLOTS,))

    def test_occupancy_box_indices_cached_per_grid(self):
        grid = make_grid()
        rng = np.random.default_rng(123)
        f1 = rng.integers(0, 256, size=(grid.h, grid.w, 3), dtype=np.uint8)
        f2 = rng.integers(0, 256, size=(grid.h, grid.w, 3), dtype=np.uint8)
        half = vision.OCCUPANCY_HALF_FACTOR * grid.side * grid.k

        ev1 = Evidence(f1, grid)
        occ1 = ev1.occupancy()
        self.assertIn('_occ_idx_cache', grid.__dict__)
        cached = grid._occ_idx_cache
        self.assertEqual(cached[0], ev1.map.shape)
        ref1 = ev1.box_mean(ev1.grid.to_small(ev1.grid.slots), half)
        np.testing.assert_array_equal(occ1, ref1)

        ev2 = Evidence(f2, grid)
        ref2 = ev2.box_mean(ev2.grid.to_small(ev2.grid.slots), half)
        with patch.object(vision.Evidence, '_box_indices',
                          side_effect=AssertionError('box indices recomputed')):
            occ2 = ev2.occupancy()
        self.assertIs(grid._occ_idx_cache, cached)
        np.testing.assert_array_equal(occ2, ref2)

    def test_loot_layout_cached_on_grid_and_buffers_reused(self):
        grid = make_grid()
        frame = np.zeros((grid.h, grid.w, 3), np.uint8)
        ev = Evidence(frame, grid)
        self.assertIsNone(getattr(grid, '_loot_layout', None))
        out1 = vision.loot_metrics(ev)
        layout = grid._loot_layout
        buf = layout.buf
        out2 = vision.loot_metrics(ev)
        self.assertIs(grid._loot_layout, layout)
        self.assertIs(layout.buf, buf)
        for a, b in zip(out1, out2):
            np.testing.assert_array_equal(a, b)

    def test_burst_decoder_geometry_precomputed_once_per_grid(self):
        grid = make_grid()
        dec = BurstDecoder(grid)
        idx1, idx2 = dec._idx1, dec._idx2
        q1, q2 = dec._q1, dec._q2
        h1, h2 = dec._h1, dec._h2
        self.assertGreater(len(dec.pairs), 0)
        frame = np.zeros((grid.h, grid.w, 3), np.uint8)
        ev = Evidence(frame, grid)
        dec.update(ev, 1.0)
        self.assertIs(dec._idx1, idx1)
        self.assertIs(dec._idx2, idx2)
        self.assertIs(dec._q1, q1)
        self.assertIs(dec._q2, q2)
        self.assertIs(dec._h1, h1)
        self.assertIs(dec._h2, h2)


class UiCacheTests(unittest.TestCase):
    def test_mix_caches_pure_color_result(self):
        ui._mix.cache_clear()
        first = ui._mix('#000000', '#646464', 0.5)
        info1 = ui._mix.cache_info()
        second = ui._mix('#000000', '#646464', 0.5)
        info2 = ui._mix.cache_info()
        self.assertEqual(first, '#323232')
        self.assertIs(second, first)
        self.assertEqual(info2.hits, info1.hits + 1)
        self.assertEqual(ui._mix('#112233', '#aabbcc', 0), '#112233')
        self.assertEqual(ui._mix('#112233', '#aabbcc', 1), '#aabbcc')

    def test_badge_reuses_window_font_without_recreating(self):
        gw = ui.GridWindow.__new__(ui.GridWindow)
        gw.f_badge = ('Segoe UI', 8, 'bold')
        measure_font = Mock()
        measure_font.measure.return_value = 40
        gw._f_badge_font = measure_font
        canvas = Mock()
        with patch.object(ui.tkfont, 'Font',
                          side_effect=AssertionError('Tk font recreated')):
            x = gw._badge(canvas, 200, 5, 'ПАУЗА', '#4b3a63', ui.FG)
        measure_font.measure.assert_called_once_with('ПАУЗА')
        self.assertEqual(x, 200 - (40 + 8 + 8) - 6)
        canvas.create_text.assert_called_once()

    def test_heart_points_precomputed_module_level(self):
        pts = ui._HEART_PTS
        snapshot = tuple(pts)
        canvas = Mock()
        ui.draw_heart(canvas, 50, 50, 30)
        self.assertIs(ui._HEART_PTS, pts)
        self.assertEqual(tuple(ui._HEART_PTS), snapshot)
        self.assertEqual(len(pts), 40)


if __name__ == '__main__':
    unittest.main()
