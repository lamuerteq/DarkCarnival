"""Unit tests for phase-static auto-calibration (no video / GUI required).

Covers homography helpers, structured lattice fitting, reveal/field calibrator
gates, reveal pile-centered Grid construction, and dynamic grid switching in
BurstDecoder (set_grid equivalence on synthetic Evidence).
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from darkcarnival import calibration as cal
from darkcarnival import config
from darkcarnival.shuffle import BurstDecoder, S_LEVELS, S_FINE, EMPTY_OCC
from darkcarnival.vision import Grid, Evidence, REF_CORNERS, N_SLOTS

FRAME_W, FRAME_H = 1440, 810
# Реалистичный трапециевидный четырёхугольник 4x6 (как на 12-03-03).
QUAD = np.array([[520.0, 205.0], [1122.0, 200.0], [446.0, 569.0], [1284.0, 566.0]])


def _h_from_quad(quad=QUAD):
    return cal._uv_to_frame_h(quad)


def _fit_from_h(H, inl=22, rms=3.0, resid_max=9.0):
    pred = cal.apply_h(H, cal.UV)
    return {'H': np.asarray(H, float), 'pred': pred, 'inl': inl, 'rms': rms, 'max': resid_max}


def _config_grid():
    return Grid.from_config(config.default_config(), FRAME_W, FRAME_H)


class HomographyGridTests(unittest.TestCase):
    def test_apply_h_identity_and_projective(self):
        pts = np.array([[0.0, 0.0], [10.0, 20.0], [100.0, 50.0]])
        np.testing.assert_allclose(cal.apply_h(np.eye(3), pts), pts)
        H = _h_from_quad()
        got = cal.apply_h(H, [[0, 0], [1, 0], [0, 1], [1, 1]])
        np.testing.assert_allclose(got, QUAD, atol=1e-6)

    def test_grid_from_corners_matches_grid_constructor(self):
        g = cal.grid_from_corners(QUAD, FRAME_W, FRAME_H)
        self.assertIsNotNone(g)
        ref = Grid([tuple(p) for p in QUAD], FRAME_W, FRAME_H)
        np.testing.assert_allclose(g.slots, ref.slots, atol=1e-9)
        np.testing.assert_allclose(g.side, ref.side, atol=1e-9)

    def test_grid_from_lattice_h_matches_projected_slots(self):
        H = _h_from_quad()
        g = cal.grid_from_lattice_h(H, FRAME_W, FRAME_H)
        self.assertIsNotNone(g)
        np.testing.assert_allclose(g.slots, cal.apply_h(H, cal.UV), atol=1e-6)

    def test_grid_from_tracker_homography_identity_and_perspective(self):
        g_id = cal.grid_from_tracker_homography(np.eye(3), FRAME_W, FRAME_H)
        self.assertIsNotNone(g_id)
        np.testing.assert_allclose(cal.grid_corners_uv(g_id), np.array(REF_CORNERS), atol=1e-9)
        nominal = _config_grid()
        # H трекера переводит номинальную сетку (frame-space координаты) в кадр.
        H_t = np.array([[1.05, 0.02, 20.0], [-0.01, 0.98, 15.0], [1e-5, 2e-5, 1.0]])
        g = cal.grid_from_tracker_homography(H_t, FRAME_W, FRAME_H)
        self.assertIsNotNone(g)
        want = cal.apply_h(H_t, nominal.slots)
        np.testing.assert_allclose(g.slots, want, atol=1e-6)
        # произвольные углы-номинал (не только REF) тоже поддерживаются
        base = np.array([[300.0, 80.0], [1100.0, 90.0], [200.0, 500.0], [1200.0, 510.0]])
        g2 = cal.grid_from_tracker_homography(np.eye(3), FRAME_W, FRAME_H, base_corners=base)
        np.testing.assert_allclose(cal.grid_corners_uv(g2), base, atol=1e-9)

    def test_grid_from_corners_rejects_degenerate_or_inverted(self):
        self.assertIsNone(cal.grid_from_corners([[900, 300], [500, 300], [900, 600], [500, 600]],
                                                FRAME_W, FRAME_H))
        self.assertIsNone(cal.grid_from_corners([[500, 300], [500, 300], [500, 600], [500, 600]],
                                                FRAME_W, FRAME_H))
        self.assertIsNone(cal.grid_from_corners([[500, 300], [510, 300], [520, 300], [530, 300]],
                                                FRAME_W, FRAME_H))
        self.assertIsNone(cal.grid_from_corners([[np.nan, 0], [1, 0], [0, 1], [1, 1]],
                                                FRAME_W, FRAME_H))

    def test_grid_from_tracker_homography_none_for_bad_h(self):
        self.assertIsNone(cal.grid_from_tracker_homography(None, FRAME_W, FRAME_H))
        bad = np.full((3, 3), np.nan)
        self.assertIsNone(cal.grid_from_tracker_homography(bad, FRAME_W, FRAME_H))

    def test_grids_max_corner_diff(self):
        a = _config_grid()
        b = Grid(list(np.array(a.corners) + [10.0, 0.0]), FRAME_W, FRAME_H)
        self.assertAlmostEqual(cal.grids_max_corner_diff(a, a), 0.0)
        self.assertAlmostEqual(cal.grids_max_corner_diff(a, b), 10.0, places=6)
        self.assertEqual(cal.grids_max_corner_diff(a, None), float('inf'))


class LatticeFitTests(unittest.TestCase):
    def test_structured_fit_on_synthetic_projected_lattice_with_outliers(self):
        H_true = _h_from_quad()
        pts = cal.apply_h(H_true, cal.UV)
        rng = np.random.default_rng(1)
        noisy = pts + rng.normal(0.0, 1.0, pts.shape)
        keep = [k for k in range(N_SLOTS) if k not in (4, 19)]      # два пропущенных слота
        inp = np.vstack([noisy[keep], [[700.0, 80.0], [1400.0, 300.0], [300.0, 380.0]]])
        fit = cal.fit_lattice_struct(inp, tol=13.0, frame_w=FRAME_W, frame_h=FRAME_H)
        self.assertIsNotNone(fit)
        self.assertGreaterEqual(fit['inl'], 20)
        self.assertLess(fit['rms'], 2.0)
        self.assertLess(fit['max'], 6.0)
        np.testing.assert_allclose(fit['pred'][[0, 5, 18, 23]], QUAD, atol=2.0)
        self.assertNotIn(4, fit['match'])
        self.assertNotIn(19, fit['match'])
        # пропущенные слоты всё равно предсказаны гомографией
        self.assertEqual(fit['pred'].shape, (N_SLOTS, 2))

    def test_structured_fit_rejects_noise_and_too_few_points(self):
        rng = np.random.default_rng(7)
        noise = rng.uniform([0.0, 0.0], [FRAME_W, FRAME_H], size=(35, 2))
        self.assertIsNone(cal.fit_lattice_struct(noise, frame_w=FRAME_W, frame_h=FRAME_H))
        pts = cal.apply_h(_h_from_quad(), cal.UV)
        self.assertIsNone(cal.fit_lattice_struct(pts[:5], frame_w=FRAME_W, frame_h=FRAME_H))

    def test_structured_fit_rejects_non_trapezoid_lattice(self):
        # левый край уходит вправо книзу — не перспективная трапеция 4x6
        bad_quad = np.array([[350.0, 205.0], [950.0, 200.0], [500.0, 569.0], [1300.0, 566.0]])
        pts = cal.apply_h(cal._uv_to_frame_h(bad_quad), cal.UV)
        self.assertIsNone(cal.fit_lattice_struct(pts, frame_w=FRAME_W, frame_h=FRAME_H))


class BuildRevealGridTests(unittest.TestCase):
    def _fake_spots(self, bslots, bside, present):
        """Кучки лута над дощечками: слот (r,c) -> (bx + 2, by - 0.9*side)."""
        spots = []
        for s in present:
            bx, by = bslots[s]
            sd = bside[s]
            spots.append({'kind': 'gold', 'x': float(bx + 0.08 * sd), 'y': float(by - 0.9 * sd),
                          'area': 120})
        return spots

    def test_build_reveal_grid_places_slots_at_piles_and_falls_back(self):
        H = _h_from_quad()
        fit = _fit_from_h(H)
        g_board = Grid([tuple(p) for p in QUAD], FRAME_W, FRAME_H)
        present_missing = [k for k in range(N_SLOTS) if k not in (3, 15, 22)]
        frames = [np.zeros((FRAME_H, FRAME_W, 3), np.uint8) for _ in range(2)]
        spots = self._fake_spots(g_board.slots, g_board.side, present_missing)
        with patch.object(cal, 'loot_spots', return_value=spots):
            g, info = cal.build_reveal_grid(frames, frame_ref=frames[-1],
                                            frame_w=FRAME_W, frame_h=FRAME_H, board_fit=fit)
        self.assertIsNotNone(g)
        self.assertEqual(info['n_piles'], len(present_missing))
        # наблюдаемые слоты — в центрах кучек
        for s in present_missing:
            bx, by = g_board.slots[s]
            sd = g_board.side[s]
            self.assertAlmostEqual(g.slots[s, 0], bx + 0.08 * sd, places=5)
            self.assertAlmostEqual(g.slots[s, 1], by - 0.9 * sd, places=5)
        # пропущенные — дощечка + медианный сдвиг строки
        for s in (3, 15, 22):
            r = s // 6
            row = [k for k in range(r * 6, r * 6 + 6) if k in present_missing]
            off = np.median(g.slots[row] - g_board.slots[row], axis=0)
            np.testing.assert_allclose(g.slots[s], g_board.slots[s] + off, atol=1e-9)
        # ROI расширен вверх под кучки, размеры уменьшенной карты пересчитаны
        self.assertEqual(info['inl'], fit['inl'])
        self.assertEqual(g.roi[1], max(0, Grid([tuple(p) for p in QUAD], FRAME_W, FRAME_H).roi[1]
                                       - int(0.5 * g.row_side[0])))
        self.assertEqual(g.small_w, max(8, int(round((g.roi[2] - g.roi[0]) * g.k))))
        self.assertEqual(g.small_h, max(8, int(round((g.roi[3] - g.roi[1]) * g.k))))
        # стороны/форма остаются от решётки дощечек (Grid-геометрия)
        np.testing.assert_allclose(g.side, g_board.side, atol=1e-9)

    def test_build_reveal_grid_none_when_fit_failed(self):
        g, info = cal.build_reveal_grid([np.zeros((FRAME_H, FRAME_W, 3), np.uint8)],
                                        frame_w=FRAME_W, frame_h=FRAME_H,
                                        board_fit={'H': None, 'inl': 8})
        self.assertIsNone(g)
        self.assertIn('reason', info)


class RevealCalibratorTests(unittest.TestCase):
    def setUp(self):
        self.frames = [np.zeros((FRAME_H, FRAME_W, 3), np.uint8) for _ in range(8)]
        self.g_rev = cal.grid_from_lattice_h(_h_from_quad(), FRAME_W, FRAME_H)
        self.build_info = {'inl': 22, 'rms': 3.0, 'max': 9.0, 'n_piles': 22}

    def _drive(self, rc, times, fit_seq, build_side_effect=None):
        """fit_seq — результат fit_lattice_struct на каждую ДУЮ попытку (None = провал)."""
        it = iter(fit_seq)
        seen = {'boards': 0}

        def fake_boards(frame):
            seen['boards'] += 1
            return np.zeros((20, 2)), np.ones(20), np.zeros(20, bool)

        def fake_fit(pts, tol=13.0, row_tol=10.0, frame_w=FRAME_W, frame_h=FRAME_H):
            return next(it)

        if build_side_effect is None:
            build_side_effect = lambda frames, **kw: (self.g_rev, dict(self.build_info))

        out = []
        with patch.object(cal, 'detect_boards', side_effect=fake_boards), \
                patch.object(cal, 'fit_lattice_struct', side_effect=fake_fit), \
                patch.object(cal, 'build_reveal_grid', side_effect=build_side_effect) as build:
            for i, t in enumerate(times):
                out.append(rc.observe(self.frames[i % len(self.frames)], t))
        self.assertEqual(seen['boards'], rc.attempts)
        return out, build

    def test_lock_after_stable_span_and_rate_limit(self):
        rc = cal.RevealCalibrator(FRAME_W, FRAME_H)
        H = _h_from_quad()
        res, build = self._drive(rc, [0.0, 0.10, 0.25, 0.50], [_fit_from_h(H), _fit_from_h(H), _fit_from_h(H)])
        # t=0.10 отброшен rate-limit'ом (interval 0.25): попыток всего 3
        self.assertEqual(rc.attempts, 3)
        self.assertIsNone(res[0][0])
        self.assertIsNone(res[1][0])
        # второй валидный фит отстоит от первого на 0.25 с -> дрейф 0 -> замок
        self.assertIsNotNone(res[2][0])
        self.assertIs(res[2][0], self.g_rev)
        self.assertEqual(res[2][1]['drift'], 0.0)
        self.assertEqual(res[2][1]['n_piles'], 22)
        self.assertEqual(build.call_count, 1)
        self.assertIsNone(res[3][0])                       # после замка серия очищена

    def test_drifting_camera_does_not_lock_until_stable(self):
        rc = cal.RevealCalibrator(FRAME_W, FRAME_H)
        H = _h_from_quad()
        H_shift = _h_from_quad(QUAD + [6.0, 0.0])          # сдвиг 6 px (> drift_px=4)
        H_far = _h_from_quad(QUAD + [18.0, 0.0])
        res, build = self._drive(rc, [0.0, 0.25, 0.50],
                                 [_fit_from_h(H), _fit_from_h(H_shift), _fit_from_h(H_shift)])
        # 0.0 -> 0.25: дрейф 6 px (>4) -> не замок; 0.25 -> 0.50: стабильно -> замок
        self.assertIsNone(res[1][0])
        self.assertIsNotNone(res[2][0])
        self.assertLessEqual(res[2][1]['drift'], 4.0)
        self.assertEqual(build.call_count, 1)
        # одиночный кадр не запирается
        rc2 = cal.RevealCalibrator(FRAME_W, FRAME_H)
        res2, _ = self._drive(rc2, [0.0, 0.25], [_fit_from_h(H), _fit_from_h(H_far)])
        self.assertIsNone(res2[0][0])
        self.assertIsNone(res2[1][0])

    def test_gates_reject_weak_fit_and_clear_history(self):
        H = _h_from_quad()
        # inl ниже порога 20 -> попытка невалидна, серия пуста, сборки нет
        rc = cal.RevealCalibrator(FRAME_W, FRAME_H)
        res, build = self._drive(rc, [0.0, 0.25], [_fit_from_h(H, inl=19), _fit_from_h(H, inl=19)])
        self.assertIsNone(res[0][0])
        self.assertIsNone(res[1][0])
        self.assertEqual(build.call_count, 0)
        self.assertEqual(len(rc._fits), 0)
        # слабая подгонка между хорошими очищает серию: замок только на 4-й попытке
        rc2 = cal.RevealCalibrator(FRAME_W, FRAME_H)
        seq = [_fit_from_h(H, inl=22), _fit_from_h(H, inl=17),
               _fit_from_h(H, inl=22), _fit_from_h(H, inl=22)]
        res2, build2 = self._drive(rc2, [0.0, 0.25, 0.50, 0.75], seq)
        self.assertIsNone(res2[0][0])
        self.assertIsNone(res2[1][0])
        self.assertIsNone(res2[2][0])
        self.assertIsNotNone(res2[3][0])
        self.assertEqual(build2.call_count, 1)

    def test_gates_reject_low_rms_max_and_min_piles(self):
        H = _h_from_quad()
        for gate in ({'rms': 5.5}, {'resid_max': 13.0}):
            rc = cal.RevealCalibrator(FRAME_W, FRAME_H)
            res, build = self._drive(rc, [0.0, 0.25], [_fit_from_h(H, **gate), _fit_from_h(H, **gate)])
            self.assertIsNone(res[1][0])
            self.assertEqual(build.call_count, 0)
        rc = cal.RevealCalibrator(FRAME_W, FRAME_H, min_piles=16)
        low = lambda frames, **kw: (self.g_rev, dict(self.build_info, n_piles=10))
        res, build = self._drive(rc, [0.0, 0.25, 0.50],
                                 [_fit_from_h(H), _fit_from_h(H), _fit_from_h(H)],
                                 build_side_effect=low)
        self.assertIsNone(res[1][0])
        self.assertIsNone(res[2][0])                       # кучек мало — не запираемся
        self.assertEqual(build.call_count, 2)              # но попытки сборки идут

    def test_only_stable_pile_frames_are_used(self):
        # Камера стояла на A, потом уехала на B (дрейф > 4px) и стабилизировалась.
        rc = cal.RevealCalibrator(FRAME_W, FRAME_H)
        HA = _fit_from_h(_h_from_quad(QUAD + [-40.0, 0.0]))
        HB = _fit_from_h(_h_from_quad(QUAD))
        seen = {}

        def fake_build(frames, frame_ref=None, frame_w=FRAME_W, frame_h=FRAME_H, board_fit=None):
            seen['nframes'] = len(frames)
            seen['ref_is_last'] = np.array_equal(frame_ref, frames[-1])
            return self.g_rev, dict(self.build_info, n_piles=22)

        res, build = self._drive(rc, [0.0, 0.25, 0.50, 0.75], [HA, HB, HB, HB],
                                 build_side_effect=fake_build)
        self.assertIsNone(res[0][0])
        self.assertIsNone(res[1][0])                       # скачок > 4px -> не замок
        self.assertIsNotNone(res[2][0])                    # HB стабильно 0.25 с -> замок
        self.assertEqual(seen['nframes'], 2)               # кучки только с HB-кадров (0.25, 0.50)
        self.assertTrue(seen['ref_is_last'])
        self.assertEqual(build.call_count, 1)


class FieldCalibratorTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
        self.H = _h_from_quad()
        self.pred = cal.apply_h(self.H, cal.UV)
        self.good_lids = (np.zeros((24, 2)), np.full(24, 25.0), np.zeros(24, bool))
        self.empty_lids = (np.zeros((0, 2)), np.zeros((0,)), np.zeros((0,), bool))

    def _run(self, fc, entries, tracker_states=None):
        """entries: список (t, mode); mode: 'good' | 'fail' | 'empty' | 'tracker' | H(ndarray)."""
        out = []
        ts_list = tracker_states or {}
        cur = {'mode': 'good'}

        def fake_lids(frame):
            mode = cur['mode']
            empty = isinstance(mode, str) and mode in ('empty', 'tracker')
            return self.empty_lids if empty else self.good_lids

        def fake_fit(pts, **kw):
            mode = cur['mode']
            if isinstance(mode, str) and mode in ('fail', 'empty', 'tracker'):
                return None
            H = mode if isinstance(mode, np.ndarray) else self.H
            return _fit_from_h(H)

        with patch.object(cal, 'detect_lids', side_effect=fake_lids), \
                patch.object(cal, 'fit_lattice_struct', side_effect=fake_fit):
            for i, (t, mode) in enumerate(entries):
                cur['mode'] = mode
                out.append(fc.observe(self.frame, t, tracker_state=ts_list.get(i)))
        return out

    def _tracker(self, quad=None, count=23):
        """TrackerState с H, проецирующей номинальную сетку конфига в quad."""
        nominal = _config_grid()
        H_dst = cal._uv_to_frame_h(QUAD if quad is None else np.asarray(quad, float))
        H_tracker = H_dst @ np.linalg.inv(np.asarray(nominal.H, dtype=np.float64))
        return SimpleNamespace(count=count, homography=H_tracker)

    def test_lock_from_lid_lattice_with_time_gates(self):
        fc = cal.FieldCalibrator(FRAME_W, FRAME_H)
        fc.reset(0.0)
        entries = [(0.0, 'good'), (0.5, 'good'), (1.0, 'good'), (1.2, 'good'),
                   (1.45, 'good'), (1.70, 'good')]
        res = self._run(fc, entries)
        # до t_drop + min_after_drop (1.2 с) попыток нет вообще
        for r in res[:3]:
            self.assertIsNone(r[0])
        self.assertEqual(fc.attempts, 3)
        self.assertIsNone(res[3][0])                       # 1-й валидный фит
        self.assertIsNone(res[4][0])                       # 2-й: мало (min_fits=3)
        self.assertIsNotNone(res[5][0])
        g, info = res[5]
        self.assertEqual(info['source'], 'lids')
        self.assertEqual(info['inl'], 22)
        self.assertGreaterEqual(info['span'], 0.45 - 1e-6)
        self.assertLessEqual(info['scatter'], 2.5)
        np.testing.assert_allclose(cal.grid_corners_uv(g), QUAD, atol=1e-6)
        # после замка серия очищена
        self.assertIsNone(fc.observe(self.frame, 1.95)[0])

    def test_rate_limit_between_attempts(self):
        fc = cal.FieldCalibrator(FRAME_W, FRAME_H, min_after_drop=0.0)
        fc.reset(0.0)
        entries = [(0.0, 'good'), (0.10, 'good'), (0.25, 'good'), (0.50, 'good'), (0.75, 'good')]
        res = self._run(fc, entries)
        self.assertEqual(fc.attempts, 4)                   # 0.10 отброшен
        self.assertIsNone(res[2][0])                       # 2 фитa
        self.assertIsNotNone(res[3][0])                    # 3 фитa на 0.50 -> замок
        self.assertIsNone(res[4][0])                       # после замка серия очищена

    def test_scatter_jump_restarts_run(self):
        fc = cal.FieldCalibrator(FRAME_W, FRAME_H, min_after_drop=0.0)
        fc.reset(0.0)
        H_b = _h_from_quad(QUAD + [10.0, 0.0])
        entries = [(0.0, self.H), (0.25, H_b), (0.50, H_b), (0.75, H_b)]
        res = self._run(fc, entries)
        self.assertIsNone(res[0][0])
        self.assertIsNone(res[1][0])                       # скачок 10px -> серия заново
        self.assertIsNone(res[2][0])                       # 2 фитa
        self.assertIsNotNone(res[3][0])                    # 3 фитa, span 0.5 с
        np.testing.assert_allclose(cal.grid_corners_uv(res[3][0]), QUAD + [10.0, 0.0], atol=1e-6)

    def test_failed_fit_clears_run(self):
        fc = cal.FieldCalibrator(FRAME_W, FRAME_H, min_after_drop=0.0)
        fc.reset(0.0)
        entries = [(0.0, 'good'), (0.25, 'good'), (0.50, 'fail'), (0.75, 'good'),
                   (1.00, 'good'), (1.25, 'good')]
        res = self._run(fc, entries)
        self.assertIsNone(res[4][0])                       # провал на 0.50 очистил серию
        self.assertIsNotNone(res[5][0])                    # 0.75, 1.00, 1.25 -> замок

    def test_tracker_fallback_and_count_gate(self):
        # Крышки не видны (fit=None), но трекер даёт устойчивую H и count>=20.
        fc = cal.FieldCalibrator(FRAME_W, FRAME_H)
        fc.reset(0.0)
        entries = [(1.2, 'tracker'), (1.45, 'tracker'), (1.70, 'tracker')]
        ts = {i: self._tracker(count=23) for i in range(3)}
        res = self._run(fc, entries, ts)
        self.assertIsNone(res[0][0])
        self.assertIsNone(res[1][0])
        self.assertIsNotNone(res[2][0])
        g, info = res[2]
        self.assertEqual(info['source'], 'tracker')
        self.assertEqual(info['count'], 23)
        np.testing.assert_allclose(cal.grid_corners_uv(g), QUAD, atol=1e-6)
        # count ниже порога -> трекер не копит серию
        fc2 = cal.FieldCalibrator(FRAME_W, FRAME_H)
        fc2.reset(0.0)
        ts_low = {i: self._tracker(count=12) for i in range(3)}
        res2 = self._run(fc2, entries, ts_low)
        self.assertTrue(all(r[0] is None for r in res2))

    def test_tracker_contradiction_blocks_lid_lock_until_agree(self):
        fc = cal.FieldCalibrator(FRAME_W, FRAME_H)
        fc.reset(0.0)
        entries = [(1.2, 'good'), (1.45, 'good'), (1.70, 'good'), (1.95, 'good')]
        # в момент готовности серии крышек трекер показывает сетку на 25 px правее
        ts = {2: self._tracker(QUAD + [25.0, 0.0], count=23)}
        res = self._run(fc, entries, ts)
        self.assertIsNone(res[2][0])
        self.assertIsNotNone(res[3][0])                    # без трекера серия уже устойчива
        self.assertEqual(res[3][1]['source'], 'lids')

    def test_tracker_agreeing_with_lids_does_not_block(self):
        fc = cal.FieldCalibrator(FRAME_W, FRAME_H)
        fc.reset(0.0)
        entries = [(1.2, 'good'), (1.45, 'good'), (1.70, 'good')]
        ts = {i: self._tracker(QUAD + [2.0, -1.0], count=23) for i in range(3)}  # в пределах agree_px=6
        res = self._run(fc, entries, ts)
        self.assertIsNotNone(res[2][0])
        self.assertEqual(res[2][1]['source'], 'lids')
        np.testing.assert_allclose(cal.grid_corners_uv(res[2][0]), QUAD, atol=1e-6)

    def test_lid_fit_below_gates_clears_run(self):
        fc = cal.FieldCalibrator(FRAME_W, FRAME_H, min_after_drop=0.0, min_inl=20)
        fc.reset(0.0)
        fit_gate = {'inl': 19}

        def fake_fit(pts, **kw):
            return _fit_from_h(self.H, **fit_gate)

        with patch.object(cal, 'detect_lids', return_value=self.good_lids), \
                patch.object(cal, 'fit_lattice_struct', side_effect=fake_fit):
            self.assertIsNone(fc.observe(self.frame, 0.0)[0])
            self.assertIsNone(fc.observe(self.frame, 0.25)[0])
        self.assertEqual(len(fc._lid_run), 0)


class _FakeEvid:
    """Неподдельная улика для BurstDecoder (не Evidence): box_mean по матрице весов."""

    def __init__(self, weights):
        self.flat = np.asarray(weights, dtype=np.float64).reshape(-1).copy()

    def box_mean(self, pts, half):
        assert len(pts) == len(self.flat)
        return self.flat


def _weights(n_pairs, pair_weights):
    """Матрица (n_pairs * len(S_FINE)): вес пары на уровнях S_LEVELS, иначе 0."""
    W = np.zeros((n_pairs, len(S_FINE)))
    for (i, j), w in pair_weights.items():
        p = None
        for idx, (a, b) in enumerate(_PAIR_LIST):
            if (a, b) == (min(i, j), max(i, j)):
                p = idx
                break
        assert p is not None, (i, j)
        W[p, np.abs(S_FINE[:, None] - S_LEVELS[None, :]).argmin(axis=0)] = w
    return W.reshape(-1)


_PAIR_LIST = [(i, j) for i in range(N_SLOTS) for j in range(i + 1, N_SLOTS)
              if max(abs(i // 6 - j // 6), abs(i % 6 - j % 6)) == 1]


class DecoderGridSwitchTests(unittest.TestCase):
    def _grid_a(self):
        return _config_grid()

    def _grid_b(self):
        return cal.grid_from_lattice_h(_h_from_quad(), FRAME_W, FRAME_H)

    def _feed_first_burst(self, dec):
        """Синтетическая волна из 4 пар; возвращает события update."""
        classes = ['other'] * N_SLOTS
        classes[1] = classes[3] = classes[5] = classes[7] = 'big'
        classes[4] = 'heart'
        dec.reset(classes)
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
        vac = [k for p in pairs for k in p]
        occ_full = np.full(N_SLOTS, 0.85)
        occ_open = occ_full.copy()
        occ_open[vac] = 0.05
        ev = _FakeEvid(_weights(len(dec.pairs), {p: 0.86 for p in pairs}))
        evs = []
        evs.append(dec.update(ev, 0.0, occ_full))
        evs.append(dec.update(ev, 0.10, occ_open))
        evs.append(dec.update(ev, 0.20, occ_open))
        evs.append(dec.update(ev, 0.40, occ_full))         # _end_since = 0.40
        evs.append(dec.update(ev, 0.55, occ_full))         # 0.15 с пусто -> end
        return evs, pairs, classes

    @staticmethod
    def _integral_evidence(grid, seed=3):
        rng = np.random.default_rng(seed)
        ev = object.__new__(Evidence)
        ev.grid = grid
        ev.map = rng.random((grid.small_h, grid.small_w)).astype(np.float32)
        ev.ii = cv2.integral(ev.map, sdepth=cv2.CV_64F)
        ev.hsv = None
        return ev

    def test_set_grid_preserves_state_and_matches_fresh_geometry(self):
        ga, gb = self._grid_a(), self._grid_b()
        dec = BurstDecoder(ga)
        evs, pairs, classes = self._feed_first_burst(dec)
        self.assertEqual(evs, [None, 'start', None, None, 'end'])
        self.assertEqual(len(dec.bursts), 1)
        self.assertEqual(dec.bursts[0]['pairs'], pairs)
        state = (list(dec.content), list(dec.classes), dec.slot_conf.copy(),
                 [dict(b) for b in dec.bursts], dec.excluded.copy(), dec.aborted)

        dec.set_grid(gb)
        self.assertIs(dec.grid, gb)
        self.assertEqual(dec.content, state[0])
        self.assertEqual(dec.classes, state[1])
        np.testing.assert_allclose(dec.slot_conf, state[2])
        self.assertEqual(dec.bursts, state[3])
        np.testing.assert_array_equal(dec.excluded, state[4])
        self.assertEqual(dec.aborted, state[5])

        fresh = BurstDecoder(gb)
        self.assertEqual(dec.pairs, fresh.pairs)
        self.assertEqual(dec._map_shape, fresh._map_shape)
        for name in ('_q1', '_q2', '_h1', '_h2'):
            np.testing.assert_allclose(getattr(dec, name), getattr(fresh, name))
        for name in ('_idx1', '_idx2'):
            a, b = getattr(dec, name), getattr(fresh, name)
            self.assertEqual(len(a), len(b))
            for x, y in zip(a[:-1], b[:-1]):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_allclose(a[-1], b[-1])

    def test_box_results_on_synthetic_evidence_identical_after_switch(self):
        ga, gb = self._grid_a(), self._grid_b()
        dec = BurstDecoder(ga)
        self._feed_first_burst(dec)
        dec.set_grid(gb)
        fresh = BurstDecoder(gb)
        fresh.reset(list(dec.classes))
        fresh.content = list(dec.content)
        fresh.slot_conf = dec.slot_conf.copy()
        fresh.bursts = [dict(b) for b in dec.bursts]

        ev = self._integral_evidence(gb)
        # быстрый путь box_mean_at по предвычисленным индексам даёт одинаковые числа
        m1a, m1b = ev.box_mean_at(dec._idx1), ev.box_mean_at(fresh._idx1)
        m2a, m2b = ev.box_mean_at(dec._idx2), ev.box_mean_at(fresh._idx2)
        np.testing.assert_allclose(m1a, m1b)
        np.testing.assert_allclose(m2a, m2b)
        # и совпадают с медленным box_mean по геометрии
        np.testing.assert_allclose(m1a, ev.box_mean(dec._q1, dec._h1), atol=1e-9)
        # одинаковые волны после переключения: _cov и события совпадают
        pairs = [(8, 9), (10, 11), (12, 13), (14, 15)]
        vac = [k for p in pairs for k in p]
        occ_full = np.full(N_SLOTS, 0.85)
        occ_open = occ_full.copy()
        occ_open[vac] = 0.05
        seq = [(0.0, occ_full), (0.10, occ_open), (0.20, occ_open), (0.40, occ_full), (0.55, occ_full)]
        evs_a, evs_b = [], []
        for i, (t, occ) in enumerate(seq):
            ea = dec.update(ev, t, occ)
            eb = fresh.update(ev, t, occ)
            evs_a.append(ea)
            evs_b.append(eb)
            if i >= 1:
                self.assertIsNotNone(dec._cov)
                np.testing.assert_allclose(dec._cov, fresh._cov)
        self.assertEqual(evs_a, evs_b)
        self.assertEqual(evs_a[1], 'start')
        self.assertEqual(list(dec.content), list(fresh.content))
        np.testing.assert_allclose(dec.slot_conf, fresh.slot_conf)
        self.assertEqual(dec.bursts[-1]['pairs'], fresh.bursts[-1]['pairs'])

    def test_set_grid_during_inflight_burst_does_not_reset_and_reset_works(self):
        ga, gb = self._grid_a(), self._grid_b()
        dec = BurstDecoder(ga)
        dec.reset(['big'] * N_SLOTS)
        ev_old = _FakeEvid(np.zeros(len(dec.pairs) * len(S_FINE)))
        occ_full = np.full(N_SLOTS, 0.85)
        occ_open = occ_full.copy()
        occ_open[:6] = 0.0
        self.assertIsNone(dec.update(ev_old, 0.0, occ_full))
        self.assertEqual(dec.update(ev_old, 0.1, occ_open), 'start')
        self.assertTrue(dec.in_burst)
        dec.set_grid(gb)
        self.assertTrue(dec.in_burst)                      # состояние волны сохранено
        self.assertIs(dec.grid, gb)
        # сброс после смены сетки работает и сохраняет новую геометрию
        dec.reset(['other'] * N_SLOTS)
        self.assertFalse(dec.in_burst)
        self.assertEqual(dec.bursts, [])
        self.assertEqual(dec.content, list(range(N_SLOTS)))
        self.assertEqual(dec.classes, ['other'] * N_SLOTS)
        self.assertIs(dec.grid, gb)
        fresh = BurstDecoder(gb)
        np.testing.assert_allclose(dec._h1, fresh._h1)


if __name__ == '__main__':
    unittest.main()
