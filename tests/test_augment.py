"""Быстрые unit-тесты для tools/augment.py (без реальных видео)."""
import contextlib
import io
import unittest
from dataclasses import replace

import numpy as np

from tools import augment as aug


def make_frame(w=320, h=180, seed=0):
    """Синтетический BGR-кадр с градиентом и лёгким шумом."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    frame = np.zeros((h, w, 3), np.uint8)
    frame[..., 0] = (x * 255 // max(1, w - 1))
    frame[..., 1] = (y * 255 // max(1, h - 1))
    frame[..., 2] = 120
    noise = rng.integers(-8, 9, size=(h, w, 3))
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class FakeGrid:
    """Объект с .slots в стиле darkcarnival.vision.Grid (24 слота, 8x3)."""

    def __init__(self, w=320, h=180):
        xs = np.linspace(40.0, 280.0, 8)
        ys = np.linspace(60.0, 140.0, 3)
        cx, cy = np.meshgrid(xs, ys)
        self.slots = np.stack([cx.ravel(), cy.ravel()], axis=1).astype(np.float64)


class TestAugmentFrame(unittest.TestCase):
    def test_deterministic_same_seed_and_differs_other_seed(self):
        frame = make_frame(seed=1)
        params = aug.AugmentParams(
            obstacles=4, occlude_slots=[0, 5, 12], occluder_mode="moving",
            noise=3.0, brightness=8.0, seed=42,
        )
        a = aug.augment_frame(frame, 1.0, params=params)
        b = aug.augment_frame(frame, 1.0, params=params)
        self.assertTrue(np.array_equal(a, b))
        other = aug.augment_frame(frame, 1.0, params=replace(params, seed=43))
        self.assertFalse(np.array_equal(a, other))

    def test_input_not_modified(self):
        frame = make_frame(seed=2)
        original = frame.copy()
        params = aug.AugmentParams(obstacles=3, occlude_slots=[0, 1], noise=5.0, seed=1)
        _ = aug.augment_frame(frame, 0.5, params=params)
        self.assertTrue(np.array_equal(frame, original))

    def test_shape_and_dtype_preserved_uint8(self):
        frame = make_frame()
        params = aug.AugmentParams(
            obstacles=3, occlude_slots=[0, 5, 12], occluder_mode="moving",
            noise=6.0, brightness=15.0, scale=1.2, seed=7,
        )
        for t in (0.0, 0.35, 2.5):
            out = aug.augment_frame(frame, t, grid=None, params=params)
            self.assertEqual(out.shape, frame.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertGreaterEqual(int(out.min()), 0)
            self.assertLessEqual(int(out.max()), 255)

    def test_grayscale_and_bgra_shape_preserved(self):
        frame = make_frame()
        gray = frame[..., 0].copy()
        params = aug.AugmentParams(obstacles=2, occlude_slots=[0, 3], noise=4.0, seed=5)
        out_gray = aug.augment_frame(gray, 0.2, params=params)
        self.assertEqual(out_gray.shape, gray.shape)
        self.assertEqual(out_gray.dtype, np.uint8)
        self.assertFalse(np.array_equal(out_gray, gray))

        bgra = np.dstack([frame, np.full(frame.shape[:2], 255, np.uint8)])
        out_bgra = aug.augment_frame(bgra, 0.2, params=params)
        self.assertEqual(out_bgra.shape, bgra.shape)
        self.assertEqual(out_bgra.dtype, np.uint8)
        self.assertTrue(np.all(out_bgra[..., 3] == 255))

    def test_obstacles_change_pixels(self):
        frame = make_frame(seed=3)
        params = aug.AugmentParams(obstacles=3, seed=11)
        out = aug.augment_frame(frame, 0.0, params=params)
        changed = np.any(out != frame, axis=2)
        self.assertGreater(int(changed.sum()), 200)
        # Часть кадра должна остаться нетронутой (препятствия не заливают всё).
        self.assertGreater(int((~changed).sum()), 0)
        # Статические препятствия не зависят от t.
        out2 = aug.augment_frame(frame, 3.7, params=params)
        self.assertTrue(np.array_equal(out, out2))

    def test_occluders_on_explicit_slots_static(self):
        frame = make_frame(seed=4)
        params = aug.AugmentParams(occlude_slots=[0, 5, 12], occluder_mode="static",
                                   occluder_opacity=1.0, seed=9)
        out = aug.augment_frame(frame, 0.0, params=params)
        self.assertGreater(int(np.any(out != frame, axis=2).sum()), 100)
        s0 = aug.augment_frame(frame, 0.0, params=params)
        s1 = aug.augment_frame(frame, 0.4, params=params)
        self.assertTrue(np.array_equal(s0, s1))
        # Другой набор слотов даёт другой результат.
        other = aug.augment_frame(frame, 0.0, params=replace(params, occlude_slots=[1, 2, 3]))
        self.assertFalse(np.array_equal(out, other))

    def test_occlude_fraction(self):
        frame = make_frame(seed=5)
        params = aug.AugmentParams(occlude_fraction=0.25, occluder_opacity=1.0, seed=3)
        out = aug.augment_frame(frame, 0.0, params=params)
        self.assertGreater(int(np.any(out != frame, axis=2).sum()), 50)
        out_same = aug.augment_frame(make_frame(seed=5), 0.0, params=params)
        self.assertTrue(np.array_equal(out, out_same))

    def test_moving_occluder_differs_between_frames(self):
        frame = make_frame(seed=6)
        params = aug.AugmentParams(occlude_slots=[0, 5, 12], occluder_mode="moving",
                                   occluder_opacity=1.0, seed=13)
        a = aug.augment_frame(frame, 0.0, params=params)
        b = aug.augment_frame(frame, 0.5, params=params)
        self.assertFalse(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, frame))
        self.assertFalse(np.array_equal(b, frame))

    def test_grid_object_places_occluder_at_slot(self):
        grid = FakeGrid()
        zero = np.zeros((180, 320, 3), np.uint8)
        params = aug.AugmentParams(occlude_slots=[0], occluder_mode="static",
                                   occluder_opacity=1.0, seed=1)
        out = aug.augment_frame(zero, 0.0, grid=grid, params=params)
        cx, cy = grid.slots[0]
        self.assertGreater(int(out[int(round(cy)), int(round(cx))].max()), 0)
        # Слот 1 не выбран — его центр должен остаться чёрным.
        cx1, cy1 = grid.slots[1]
        self.assertEqual(int(out[int(round(cy1)), int(round(cx1))].max()), 0)

    def test_grid_none_works_and_uses_24_slots(self):
        zero = np.zeros((180, 320, 3), np.uint8)
        params = aug.AugmentParams(occlude_slots=[23], occluder_opacity=1.0, seed=2)
        out = aug.augment_frame(zero, 0.0, grid=None, params=params)
        self.assertGreater(int(out.max()), 0)
        slots, radii = aug._slot_circles(None, 320, 180)
        self.assertEqual(len(slots), 24)
        self.assertEqual(len(radii), 24)
        self.assertTrue(np.all(radii > 0))

    def test_negative_seed_and_grid_array(self):
        frame = make_frame(seed=7)
        slots_arr = FakeGrid().slots
        params = aug.AugmentParams(obstacles=2, occlude_slots=[0, 4], seed=-5)
        out = aug.augment_frame(frame, 0.0, grid=slots_arr, params=params)
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_from_to_window(self):
        frame = make_frame(seed=8)
        params = aug.AugmentParams(obstacles=2, brightness=40.0, from_s=1.0, to_s=2.0, seed=4)
        before = aug.augment_frame(frame, 0.5, params=params)
        during = aug.augment_frame(frame, 1.5, params=params)
        after = aug.augment_frame(frame, 2.5, params=params)
        self.assertTrue(np.array_equal(before, frame))
        self.assertTrue(np.array_equal(after, frame))
        self.assertFalse(np.array_equal(during, frame))

    def test_brightness_and_clipping(self):
        zero = np.zeros((180, 320, 3), np.uint8)
        out = aug.augment_frame(zero, 0.0, params=aug.AugmentParams(brightness=80.0))
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(int(out.min()), 80)
        self.assertEqual(int(out.max()), 80)

        low = np.full((180, 320, 3), 30, np.uint8)
        out_low = aug.augment_frame(low, 0.0, params=aug.AugmentParams(brightness=-50.0))
        self.assertEqual(int(out_low.max()), 0)

        frame = make_frame(seed=9)
        out_high = aug.augment_frame(frame, 0.0, params=aug.AugmentParams(brightness=300.0))
        self.assertEqual(int(out_high.max()), 255)

    def test_noise_changes_pixels_and_is_deterministic(self):
        frame = np.full((180, 320, 3), 128, np.uint8)
        params = aug.AugmentParams(noise=10.0, seed=6)
        a = aug.augment_frame(frame, 0.1, params=params)
        b = aug.augment_frame(frame, 0.1, params=params)
        c = aug.augment_frame(frame, 0.2, params=params)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, frame))
        self.assertFalse(np.array_equal(a, c))

    def test_scale_preserves_shape(self):
        frame = make_frame(seed=10)
        for scale in (0.8, 1.25):
            params = aug.AugmentParams(scale=scale, seed=1)
            out = aug.augment_frame(frame, 0.0, params=params)
            self.assertEqual(out.shape, frame.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertFalse(np.array_equal(out, frame))

    def test_invalid_mode_raises(self):
        frame = make_frame()
        with self.assertRaises(ValueError):
            aug.augment_frame(frame, 0.0, params=aug.AugmentParams(occluder_mode="bogus"))


class TestParsingAndCli(unittest.TestCase):
    def test_parse_occlude_slots_explicit(self):
        self.assertEqual(aug.parse_occlude_slots("0,5,12"), [0, 5, 12])
        self.assertEqual(aug.parse_occlude_slots("12, 0; 5"), [0, 5, 12])
        self.assertEqual(aug.parse_occlude_slots("2-5"), [2, 3, 4, 5])
        self.assertEqual(aug.parse_occlude_slots("0, 99, 5, -3"), [0, 5])
        self.assertEqual(aug.parse_occlude_slots(""), [])
        self.assertEqual(aug.parse_occlude_slots(None), [])
        self.assertEqual(aug.parse_occlude_slots([3, 1, 3]), [1, 3])

    def test_parse_occlude_slots_fraction(self):
        a = aug.parse_occlude_slots("0.25", 24, seed=5)
        b = aug.parse_occlude_slots("0.25", 24, seed=5)
        self.assertEqual(len(a), 6)
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 6)
        self.assertTrue(all(0 <= s < 24 for s in a))
        all_slots = aug.parse_occlude_slots("1.0", 24)
        self.assertEqual(all_slots, list(range(24)))
        self.assertEqual(aug.parse_occlude_slots("0.0", 24), [])

    def test_cli_parser_and_params(self):
        parser = aug.build_parser()
        args = parser.parse_args([
            "--input", "in.mp4", "--output", "out.mp4",
            "--obstacles", "2", "--occlude-slots", "0,5,12",
            "--occluder-mode", "moving", "--from", "1.5", "--to", "4",
            "--noise", "8", "--brightness", "10", "--scale", "1.2",
            "--fps", "30", "--start", "0.5", "--end", "3", "--seed", "7",
        ])
        params = aug.params_from_args(args)
        self.assertIsInstance(params, aug.AugmentParams)
        self.assertEqual(params.obstacles, 2)
        self.assertEqual(params.occlude_slots, [0, 5, 12])
        self.assertEqual(params.occluder_mode, "moving")
        self.assertAlmostEqual(params.from_s, 1.5)
        self.assertAlmostEqual(params.to_s, 4.0)
        self.assertAlmostEqual(params.noise, 8.0)
        self.assertAlmostEqual(params.brightness, 10.0)
        self.assertAlmostEqual(params.scale, 1.2)
        self.assertEqual(params.seed, 7)
        self.assertAlmostEqual(args.start, 0.5)
        self.assertAlmostEqual(args.end, 3.0)
        self.assertAlmostEqual(args.fps, 30.0)

    def test_cli_defaults_and_fraction(self):
        parser = aug.build_parser()
        args = parser.parse_args(["--input", "a.mp4", "--output", "b.mp4"])
        params = aug.params_from_args(args)
        self.assertEqual(params.obstacles, 0)
        self.assertEqual(params.occlude_slots, [])
        self.assertEqual(params.occluder_mode, "static")
        self.assertAlmostEqual(params.from_s, 0.0)
        self.assertIsNone(params.to_s)
        self.assertEqual(params.seed, 0)
        self.assertAlmostEqual(args.start, 0.0)
        self.assertIsNone(args.end)
        self.assertAlmostEqual(args.fps, 0.0)

        args = parser.parse_args([
            "--input", "a.mp4", "--output", "b.mp4",
            "--occlude-slots", "0.25", "--opacity", "0.5", "--seed", "3",
        ])
        params = aug.params_from_args(args)
        self.assertEqual(len(params.occlude_slots), 6)
        self.assertAlmostEqual(params.occluder_opacity, 0.5)

        # Некорректный режим окклюдера отсекается argparse.
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parser.parse_args(["--input", "a.mp4", "--output", "b.mp4", "--occluder-mode", "bad"])


if __name__ == "__main__":
    unittest.main()
