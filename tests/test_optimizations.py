"""Регрессии оптимизаций: быстрые пути не меняют результат/поведение."""
import types
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from darkcarnival import config, ui, vision
from darkcarnival.crate_tracker import CrateTracker
from darkcarnival.main import LiveRunner
from darkcarnival.session import (
    DROP, IDLE, OPENING, REVEAL, SETTLED, SHUFFLE, Result, Session,
)
from darkcarnival.shuffle import BurstDecoder, S_FINE
from darkcarnival.trigger import GAME as ST_GAME
from darkcarnival.vision import (
    BIG, HEART, PATCH_H, PATCH_W, UNKNOWN, Evidence, Grid, LootAccumulator,
    _loot_metrics_slow, bag_anchor, loot_metrics, loot_patches, patch_metrics,
)


def make_grid(w=1440, h=810):
    cfg = config.default_config()
    return cfg, Grid.from_config(cfg, w, h)


def loot_frame(grid, seed=1):
    """Синтетический кадр с лутом (жёлтые кучи, сердце, книга) у слотов."""
    rng = np.random.default_rng(seed)
    frame = rng.integers(0, 45, size=(grid.h, grid.w, 3), dtype=np.uint8)
    for k, (x, y) in enumerate(grid.slots):
        sd = grid.side[k]
        ww, hh = max(4, int(0.45 * sd)), max(4, int(0.35 * sd))
        xa, ya = int(x - ww / 2), int(y - hh / 2)
        if k == 13:
            col = (0, 0, 220)           # красный -> сердце
        elif k % 2 == 0:
            col = (0, 200, 255)         # жёлтый -> куча золота
        else:
            col = (220, 100, 0)         # синий -> книга
        frame[ya:ya + hh, xa:xa + ww] = col
    return frame


class EvidenceAndLootTests(unittest.TestCase):
    def test_evidence_map_matches_boolean_reference(self):
        _, grid = make_grid(900, 720)
        rng = np.random.default_rng(7)
        frame = rng.integers(0, 256, size=(720, 900, 3), dtype=np.uint8)
        ev = Evidence(frame, grid)
        x0, y0, x1, y1 = grid.roi
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        ref = ((s < vision.LID_S_MAX) & (v > vision.LID_V_MIN)
               & (v < vision.LID_V_MAX)).astype(np.float32)
        if grid.k < 1.0:
            ref = cv2.resize(ref, (grid.small_w, grid.small_h), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(ev.map, ref)

    def test_loot_metrics_fast_matches_slow_reference(self):
        _, grid = make_grid()
        frame = loot_frame(grid)
        ev = Evidence(frame, grid)
        fast = loot_metrics(ev)
        slow = _loot_metrics_slow(ev)
        for a, b in zip(fast, slow):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
        self.assertGreater(int((fast[0] > 0.03).sum()), 0)
        self.assertGreater(float(fast[1][13]), 0.10)

    def test_loot_acc_slot_update_matches_reference_formulas(self):
        _, grid = make_grid()
        samples = []
        for i in range(12):
            f = loot_frame(grid, seed=i % 3)
            # немного шума, чтобы медиана была нетривиальной
            noise = np.random.default_rng(100 + i).integers(0, 12, size=f.shape, dtype=np.uint8)
            samples.append(loot_patches(np.clip(f.astype(np.int16) + noise, 0, 255).astype(np.uint8), grid))
        acc = LootAccumulator()
        acc.samples = samples
        k = 0
        acc._update_slot(k)
        stack = np.stack([s[k] for s in samples])
        n = len(stack)
        anchor = bag_anchor(k)
        med = np.median(stack, axis=0).astype(np.uint8)
        full = patch_metrics(med, anchor)
        free = patch_metrics(med)
        wins = [patch_metrics(np.median(stack[ix], axis=0).astype(np.uint8), anchor)[0]
                for ix in np.array_split(np.arange(n), 5)]
        gold = float(np.sort(wins)[-2])
        d = np.abs(stack.astype(np.int16) - med.astype(np.int16)).mean(axis=(1, 2, 3))
        clean = float((d < max(6.0, 1.5 * float(np.median(d)))).mean())
        np.testing.assert_array_equal(acc.median[k], med)
        np.testing.assert_allclose(acc.metrics[k], (gold, full[1], full[2]), rtol=0, atol=1e-12)
        self.assertAlmostEqual(float(acc.full_gold[k]), full[0], places=12)
        self.assertAlmostEqual(float(acc.free_gold[k]), free[0], places=12)
        self.assertAlmostEqual(float(acc.clean[k]), clean, places=12)
        self.assertTrue(acc._fresh[k])

    def test_finalize_skips_near_fresh_slots_and_keeps_stale(self):
        acc = LootAccumulator()
        acc.samples = [np.zeros((vision.N_SLOTS, PATCH_H, PATCH_W, 3), np.uint8)] * 12
        acc._gen = 2
        acc._slot_gen[:] = 2
        acc._slot_n[:] = 10                     # отставание 2 <= FINALIZE_MAX_STALENESS
        with patch.object(acc, '_update_slot') as upd:
            acc.finalize()
            upd.assert_not_called()
            acc._slot_n[3] = 5                  # отставание 7 > 3 -> пересчёт
            acc._slot_gen[4] = 1                # старое поколение -> пересчёт
            acc.finalize()
            self.assertEqual(sorted(c.args[0] for c in upd.call_args_list), [3, 4])

    def test_finalize_respects_thinning_generation(self):
        acc = LootAccumulator()
        acc.samples = [np.zeros((vision.N_SLOTS, PATCH_H, PATCH_W, 3), np.uint8)] * 5
        acc._gen = 0
        acc._slot_gen[:] = 0
        acc._slot_n[:] = 5
        # прореживание увеличивает поколение -> все слоты пересчитываются
        acc._gen += 1
        with patch.object(acc, '_update_slot') as upd:
            acc.finalize()
            self.assertEqual(upd.call_count, vision.N_SLOTS)


class ShuffleFastPathTests(unittest.TestCase):
    def test_precomputed_box_mean_matches_evidence_box_mean(self):
        _, grid = make_grid()
        frame = loot_frame(grid)
        ev = Evidence(frame, grid)
        dec = BurstDecoder(grid)
        np.testing.assert_array_equal(ev.box_mean(dec._q1, dec._h1), ev.box_mean_at(dec._idx1))
        np.testing.assert_array_equal(ev.box_mean(dec._q2, dec._h2), ev.box_mean_at(dec._idx2))

    def test_accumulate_uses_fast_path_for_evidence_and_fallback_for_mock(self):
        _, grid = make_grid()
        frame = loot_frame(grid)
        ev = Evidence(frame, grid)
        dec = BurstDecoder(grid)
        dec._cov = np.zeros(len(dec.pairs) * len(S_FINE))
        dec._accumulate(ev)
        m1 = ev.box_mean(dec._q1, dec._h1)
        m2 = ev.box_mean(dec._q2, dec._h2)
        np.testing.assert_array_equal(dec._cov, np.minimum(m1, m2))
        # мок без Evidence работает через прежний box_mean
        mock_ev = Mock()
        mock_ev.box_mean.side_effect = lambda pts, half: np.zeros(len(pts))
        dec._cov[:] = 0
        dec._accumulate(mock_ev)
        self.assertEqual(mock_ev.box_mean.call_count, 2)


class SessionOptimizationTests(unittest.TestCase):
    def test_camera_motion_is_skipped_after_settled(self):
        cfg, grid = make_grid()
        s = Session(grid, cfg)
        s.phase = REVEAL
        frame = np.zeros((grid.h, grid.w, 3), np.uint8)
        frame[100:300, 200:600] = 180
        with patch('darkcarnival.session.cv2.phaseCorrelate',
                   return_value=((0.0, 0.0), 0.9)) as pc:
            s.t = 1.0
            s._camera_motion(frame)             # первый кадр: только prev_gray
            s.t = 1.0
            s._camera_motion(frame)             # still, но 0.2 с ещё не прошло
            self.assertFalse(s._settled)
            self.assertFalse(s._still)
            s.t = 1.3
            s._camera_motion(frame)             # 0.3 с покоя -> settled
            self.assertTrue(s._settled)
            self.assertTrue(s._still)
            self.assertEqual(pc.call_count, 2)
            s.t = 1.6
            s._camera_motion(frame)             # после settled phaseCorrelate не нужен
            self.assertEqual(pc.call_count, 2)
            self.assertTrue(s._still)

    def test_loot_metrics_throttled_but_enters_reveal_and_tracks_loss(self):
        cfg, grid = make_grid()
        s = Session(grid, cfg)
        frame = loot_frame(grid)
        loot = (np.ones(vision.N_SLOTS), np.zeros(vision.N_SLOTS), np.zeros(vision.N_SLOTS))
        zero = (np.zeros(vision.N_SLOTS), np.zeros(vision.N_SLOTS), np.zeros(vision.N_SLOTS))
        state = {'loot': loot, 'calls': 0}

        def fake_metrics(evid):
            state['calls'] += 1
            return state['loot']

        dt = 1.0 / 60.0
        with patch('darkcarnival.vision.loot_metrics', side_effect=fake_metrics):
            t = 0.0
            frames = 0
            while t <= 0.9 + 1e-9:
                s.update(frame, t)
                t += dt
                frames += 1
            self.assertEqual(s.phase, REVEAL)
            self.assertEqual(s.loot_seen, vision.N_SLOTS)
            self.assertGreaterEqual(s._acc.frames, 2)
            self.assertLess(state['calls'] * 2, frames)      # заметно реже кадров
            # пропажа лута замечается в пределах интервала троттлинга (~0.05 с)
            state['loot'] = zero
            for _ in range(4):
                s.update(frame, t)
                t += dt
            self.assertEqual(s.loot_seen, 0)
            self.assertEqual(s.phase, REVEAL)                # 1.5 с ещё не прошло

    def test_sample_due_forces_fresh_loot_check_when_settled(self):
        cfg, grid = make_grid()
        s = Session(grid, cfg)
        frame = loot_frame(grid)
        loot = (np.ones(vision.N_SLOTS), np.zeros(vision.N_SLOTS), np.zeros(vision.N_SLOTS))
        calls = []

        def fake_metrics(evid):
            calls.append(s.t)
            return loot

        with patch('darkcarnival.vision.loot_metrics', side_effect=fake_metrics):
            s.phase = REVEAL
            s._settled = True
            s._still = True
            s._acc = LootAccumulator()
            s._acc._last_t = 0.40
            s._loot_at = 0.54
            s.update(frame, 0.55)                # 0.01 < 0.05 и не sample_due: пропуск
            self.assertEqual(calls, [])
            s.update(frame, 0.57)                # sample_due (0.57-0.40 >= 1/6*0.98)
            self.assertEqual(calls, [0.57])


class CrateTrackerSteadyTests(unittest.TestCase):
    def test_steady_early_ok_thresholds(self):
        cfg, grid = make_grid()
        tr = CrateTracker(grid)
        tr._H = grid.H.copy()
        H = grid.H.copy()
        self.assertFalse(tr.steady_hint)
        # сильный фит (>=15) принимается как раньше, без подсказки
        self.assertTrue(tr._early_ok(H, 15, 1.0))
        self.assertTrue(tr._early_ok(H, 24, 1.0, trusted=False, steady=False))
        # слабый фит — только в фазе покоя и при доверии к прошлому кадру
        self.assertFalse(tr._early_ok(H, 12, 1.0, trusted=True, steady=False))
        self.assertFalse(tr._early_ok(H, 12, 1.0, trusted=False, steady=True))
        self.assertTrue(tr._early_ok(H, 12, 1.0, trusted=True, steady=True))
        self.assertTrue(tr._early_ok(H, 10, 1.0, trusted=True, steady=True))
        self.assertFalse(tr._early_ok(H, 9, 1.0, trusted=True, steady=True))

    def test_steady_early_ok_rejects_big_jump(self):
        cfg, grid = make_grid()
        tr = CrateTracker(grid)
        tr._H = grid.H.copy()
        corners = [(x + 220.0, y + 90.0) for x, y in grid.corners]
        H2 = Grid(corners, grid.w, grid.h).H
        self.assertFalse(tr._early_ok(H2, 20, 1.0, trusted=True, steady=True))

    def test_live_runner_sets_steady_hint_by_phase(self):
        class DummyTracker:
            def __init__(self):
                self.state = types.SimpleNamespace(points={})
                self.updates = []
                self.steady_hint = None

            def update(self, frame):
                self.updates.append(frame)
                return self.state

            def reset(self):
                pass

        r = LiveRunner.__new__(LiveRunner)
        r.tracker = DummyTracker()
        r.tracker_state = r.tracker.state
        r._last_tracker_t = -1e9
        for i, (ph, want) in enumerate(((OPENING, True), (SETTLED, True), (SHUFFLE, False),
                                        (DROP, False), (IDLE, False))):
            r.watcher = types.SimpleNamespace(
                stage=ST_GAME, session=types.SimpleNamespace(phase=ph))
            r._update_tracker('frame', 10.0 + 0.1 * i)
            self.assertIs(r.tracker.steady_hint, want, ph)

    def test_pink_gate_uint8_matches_int16_formula(self):
        rng = np.random.default_rng(5)
        bgr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        g = bgr[:, :, 1]
        r = bgr[:, :, 2]
        b = bgr[:, :, 0]
        ref = ((r.astype(np.int16) >= g.astype(np.int16) - 1)
               & (b.astype(np.int16) >= g.astype(np.int16) - 1))
        got = ((r >= g) | (r == (g - np.uint8(1)))) & ((b >= g) | (b == (g - np.uint8(1))))
        np.testing.assert_array_equal(got, ref)
        # крайние значения каналов
        edge = np.array([0, 1, 127, 254, 255], dtype=np.uint8)
        for gv in edge:
            for rv in edge:
                gg = np.array([[gv]], np.uint8)
                rr = np.array([[rv]], np.uint8)
                exp = rv.astype(np.int16) >= gv.astype(np.int16) - 1
                self.assertEqual(bool((rr >= gg)[0, 0] or (rr == gg - np.uint8(1))[0, 0]), exp, (gv, rv))


class GridWindowCacheTests(unittest.TestCase):
    def make_window(self):
        gw = ui.GridWindow.__new__(ui.GridWindow)
        gw._key = None
        gw.stat = Mock()
        gw._keep_on_top = Mock()
        gw._draw_head = Mock()
        gw._draw_status = Mock()
        gw._draw_grid = Mock()
        return gw

    def test_grid_render_skips_unchanged_state(self):
        gw = self.make_window()
        res = Result(phase=SETTLED, labels=[BIG] * vision.N_SLOTS,
                     picks=[0, 1, 2], conf=[1.0] * vision.N_SLOTS, has_answer=True)
        gw.render(res, False, 'fps 60')
        self.assertEqual(gw._draw_grid.call_count, 1)
        gw.render(res, False, 'fps 60')
        self.assertEqual(gw._draw_grid.call_count, 1)
        gw.render(res, False, 'fps 45')
        self.assertEqual(gw._draw_grid.call_count, 2)
        self.assertEqual(gw._draw_head.call_count, 2)


if __name__ == '__main__':
    unittest.main()
