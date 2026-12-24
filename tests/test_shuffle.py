"""Small decoder/matching regressions, replacing obsolete prototype tests."""
import unittest
from unittest.mock import Mock

import numpy as np

from darkcarnival import config
from darkcarnival.shuffle import BurstDecoder, best_matching, S_FINE
from darkcarnival.vision import Grid

# Реальная волна 4 записи 2026-12-24 11-17-43: 9 пар + одинокая пара (9, 16),
# которую герой закрыл в середине перелёта (W=0.350 чуть ниже W_ACCEPT=0.36).
B4_PAIRS = [(0, 6), (1, 2), (3, 8), (4, 10), (5, 11),
            (12, 18), (13, 19), (15, 22), (17, 23)]
B4_STATIC = [7, 14, 20, 21]


def _decoder(classes=None):
    d = BurstDecoder(Grid.from_config(config.default_config(), 1440, 810))
    d.reset(classes)
    return d


def _run_burst(dec, weights, vacated, minocc=None, dt=1 / 30.0):
    """Синтетическая волна: weights — постоянное покрытие для пар-соседей."""
    n = 24
    dec.in_burst = True
    dec._t0 = 0.0
    dec._dt = dt
    vac = np.zeros(n, bool)
    vac[list(vacated)] = True
    dec._vacated = vac
    occ = np.full(n, 0.85) if minocc is None else np.asarray(minocc, float).copy()
    if minocc is None:
        occ[vac] = 0.0
    dec._minocc = occ
    covf = np.zeros((len(dec.pairs), len(S_FINE)))
    for (i, j), w in weights.items():
        covf[dec.pairs.index((min(i, j), max(i, j))), :] = w
    dec._cov = covf.reshape(-1)
    return dec._finish(0.4)


def _b4_weights(lonely_w):
    w = {p: 0.8 for p in B4_PAIRS}
    w[(9, 16)] = lonely_w
    w[(16, 21)] = 0.232          # сильнейшая ложная альтернатива слота 16
    return w


B4_VACATED = [k for p in B4_PAIRS for k in p] + [9, 16]


class ShuffleTests(unittest.TestCase):
    def test_matching_chooses_global_not_greedy_maximum(self):
        weights = np.zeros((24, 24))
        for a, b, weight in ((0, 1, .9), (0, 2, .8), (1, 3, .8)):
            weights[a, b] = weights[b, a] = weight
        self.assertEqual(best_matching(weights, weights > 0), [(0, 2), (1, 3)])

    def test_matching_handles_no_edges(self):
        weights = np.zeros((24, 24))
        self.assertEqual(best_matching(weights, weights > 0), [])

    def test_long_disappearance_aborts_without_changing_map(self):
        decoder = BurstDecoder(Grid.from_config(config.default_config(), 1440, 810))
        evidence = Mock()
        evidence.box_mean.side_effect = lambda pts, half: np.zeros(len(pts))
        self.assertIsNone(decoder.update(evidence, 0, np.ones(24)))
        self.assertEqual(decoder.update(evidence, 1, np.zeros(24)), 'start')
        self.assertEqual(decoder.update(evidence, 4.1, np.zeros(24)), 'abort')
        self.assertFalse(decoder.in_burst)
        self.assertEqual(decoder.content, list(range(24)))
        self.assertEqual(decoder.bursts, [])

    # --- одинокая пара: добивание и аккуратный taint ---------------------
    def test_lonely_neighbour_pair_completed_below_accept(self):
        d = _decoder(['other'] * 24)
        self.assertEqual(_run_burst(d, _b4_weights(0.35), B4_VACATED), 'end')
        b = d.bursts[-1]
        self.assertEqual(len(b['pairs']), 10)
        self.assertIn((9, 16), b['pairs'])
        self.assertEqual(b['lonely'], [])
        self.assertEqual(b['uncertain'], [])
        # обмен применён; однотипный (T<->T) добранный обмен не занижает метки
        self.assertEqual(d.content[9], 16)
        self.assertEqual(d.content[16], 9)
        self.assertEqual(d.slot_conf[9], 1.0)
        self.assertEqual(d.slot_conf[16], 1.0)
        # запас волны теперь определяется добранной парой (0.350 - 0.232)
        self.assertAlmostEqual(b['margin'], 0.118, places=6)
        self.assertAlmostEqual(b['quality'], 0.118 / 0.25, places=6)

    def test_completed_lonely_pair_different_classes_gets_softer_confidence(self):
        classes = ['other'] * 24
        classes[16] = 'big'
        d = _decoder(classes)
        self.assertEqual(_run_burst(d, _b4_weights(0.35), B4_VACATED), 'end')
        b = d.bursts[-1]
        self.assertIn((9, 16), b['pairs'])
        self.assertEqual(b['lonely'], [])
        expected = 0.3 + 0.7 * ((0.35 - 0.232) / 0.2)
        self.assertAlmostEqual(float(d.slot_conf[9]), expected, places=6)
        self.assertAlmostEqual(float(d.slot_conf[16]), expected, places=6)
        self.assertGreaterEqual(float(d.slot_conf[9]), 0.6)
        self.assertEqual(d.content[9], 16)
        self.assertEqual(d.content[16], 9)

    def test_unmatched_lonely_pair_same_class_not_tainted(self):
        d = _decoder(['other'] * 24)
        self.assertEqual(_run_burst(d, _b4_weights(0.20), B4_VACATED), 'end')
        b = d.bursts[-1]
        self.assertEqual(len(b['pairs']), 9)
        self.assertEqual(b['lonely'], [9, 16])
        self.assertEqual(b['uncertain'], [])
        self.assertEqual(d.content[9], 9)
        self.assertEqual(d.content[16], 16)
        self.assertTrue(np.allclose(d.slot_conf, 1.0))

    def test_unmatched_lonely_pair_different_classes_flagged_static_neighbours_clean(self):
        classes = ['other'] * 24
        classes[16] = 'big'
        d = _decoder(classes)
        self.assertEqual(_run_burst(d, _b4_weights(0.20), B4_VACATED), 'end')
        b = d.bursts[-1]
        self.assertEqual(len(b['pairs']), 9)
        self.assertEqual(b['lonely'], [9, 16])
        self.assertEqual(b['uncertain'], [9, 16])
        self.assertAlmostEqual(float(d.slot_conf[9]), 0.3)
        self.assertAlmostEqual(float(d.slot_conf[16]), 0.3)
        # 14 и 21 — статика рядом с одинокими (minocc 0.85), их метки не трогаем
        for k in B4_STATIC:
            self.assertEqual(float(d.slot_conf[k]), 1.0)
        self.assertEqual(d.content[9], 9)
        self.assertEqual(d.content[16], 16)

    def test_lonely_pair_not_completed_when_slot_excluded(self):
        d = _decoder(['other'] * 24)
        d.excluded[16] = True
        self.assertEqual(_run_burst(d, _b4_weights(0.35), B4_VACATED), 'end')
        b = d.bursts[-1]
        self.assertEqual(len(b['pairs']), 9)
        self.assertNotIn((9, 16), b['pairs'])
        self.assertEqual(b['lonely'], [9, 16])
        self.assertEqual(d.content[9], 9)
        self.assertEqual(d.content[16], 16)

    def test_ten_matched_pairs_never_gain_an_eleventh(self):
        pairs = [(0, 6), (2, 7), (4, 9), (5, 10), (8, 14),
                 (12, 18), (13, 19), (15, 22), (16, 23), (20, 21)]
        classes = ['big'] * 24
        classes[17] = 'other'
        d = _decoder(classes)
        weights = {p: 0.8 for p in pairs}
        weights[(11, 17)] = 0.30
        vac = [k for p in pairs for k in p] + [11, 17]
        self.assertEqual(_run_burst(d, weights, vac), 'end')
        b = d.bursts[-1]
        self.assertEqual(len(b['pairs']), 10)
        self.assertNotIn((11, 17), b['pairs'])
        self.assertEqual(b['lonely'], [11, 17])
        self.assertEqual(d.content[11], 11)
        self.assertEqual(d.content[17], 17)
        self.assertAlmostEqual(float(d.slot_conf[11]), 0.3)
        self.assertAlmostEqual(float(d.slot_conf[17]), 0.3)
        self.assertAlmostEqual(b['quality'], 0.5, places=6)

    def test_single_lonely_slot_class_safe_only_when_all_neighbours_match_class(self):
        pairs = [(0, 6), (2, 7), (4, 9), (5, 10), (8, 14),
                 (12, 18), (13, 19), (15, 22), (16, 23), (20, 21)]
        weights = {p: 0.8 for p in pairs}
        vac = [k for p in pairs for k in p] + [17]
        occ = np.full(24, 0.85)
        occ[list(vac)] = 0.0
        occ[17] = 0.14
        # все соседи 17 (10, 11, 12, 16, 18, 22, 23) того же класса — метка не меняется
        d = _decoder(['big'] * 24)
        self.assertEqual(_run_burst(d, weights, vac, occ), 'end')
        b = d.bursts[-1]
        self.assertEqual(len(b['pairs']), 10)
        self.assertEqual(b['lonely'], [17])
        self.assertEqual(b['uncertain'], [])
        self.assertEqual(float(d.slot_conf[17]), 1.0)
        self.assertAlmostEqual(b['quality'], 0.75, places=6)
        # один из соседей другого класса — возможный обмен меняет метку → 0.3
        classes = ['big'] * 24
        classes[22] = 'other'
        d2 = _decoder(classes)
        self.assertEqual(_run_burst(d2, weights, vac, occ), 'end')
        self.assertAlmostEqual(float(d2.slot_conf[17]), 0.3)
        self.assertEqual(d2.bursts[-1]['lonely'], [17])

    def test_single_lonely_taints_only_mismatched_neighbours_and_dipped_slots(self):
        pairs = [(0, 7), (1, 8), (2, 9), (3, 10), (6, 13), (12, 19), (14, 20)]
        weights = {p: 0.75 for p in pairs}
        classes = ['big'] * 24
        classes[4] = classes[11] = 'other'     # 4 одинок; 11 — его однотипный сосед
        d = _decoder(classes)
        # 5 — сосед 4 иного класса, не проседал (закрыт/вне кадра); 16,17 просели
        occ = np.full(24, 0.85)
        occ[[k for p in pairs for k in p] + [4]] = 0.0
        occ[5] = 0.8
        occ[16] = occ[17] = 0.2
        vac = [k for p in pairs for k in p] + [4]
        self.assertEqual(_run_burst(d, weights, vac, occ), 'end')
        b = d.bursts[-1]
        self.assertEqual(len(b['pairs']), 7)
        self.assertEqual(b['lonely'], [4])
        self.assertEqual(b['uncertain'], [4, 5, 16, 17])
        self.assertAlmostEqual(float(d.slot_conf[4]), 0.3)
        self.assertAlmostEqual(float(d.slot_conf[5]), 0.35)   # разнотипный сосед
        self.assertAlmostEqual(float(d.slot_conf[16]), 0.35)  # просел, классы вокруг разные
        self.assertAlmostEqual(float(d.slot_conf[17]), 0.35)
        self.assertEqual(float(d.slot_conf[11]), 1.0)         # однотипный статичный сосед
        for k in (15, 18, 21, 22, 23):                        # прочая статика не тронута
            self.assertEqual(float(d.slot_conf[k]), 1.0)

    # --- недостоверные волны (окклюдеры/обрывки): отклонение и taint -------
    def test_negative_margin_zero_quality_wave_rejected_and_tainted(self):
        d = _decoder(['other'] * 24)
        weights = _b4_weights(0.35)
        weights[(16, 21)] = 0.50      # сильная альтернатива, но ребро не допущено в matching
        res = _run_burst(d, weights, B4_VACATED)
        self.assertEqual(res, 'void')
        self.assertEqual(d.bursts, [])
        self.assertEqual(d.content, list(range(24)))
        self.assertTrue(np.all(d.slot_conf <= 0.35 + 1e-9))

    def test_low_quality_wave_below_threshold_rejected(self):
        # 2 пары с хорошим весом, но 4 одиноких слота -> quality = 0
        d = _decoder(['other'] * 24)
        pairs = [(0, 7), (1, 8)]
        weights = {p: 0.80 for p in pairs}
        vac = [0, 7, 1, 8, 2, 3, 14, 20]
        self.assertEqual(_run_burst(d, weights, vac), 'void')
        self.assertEqual(d.bursts, [])
        self.assertEqual(d.content, list(range(24)))
        self.assertTrue(np.all(d.slot_conf <= 0.35 + 1e-9))

    def test_valid_weak_wave_remains_accepted(self):
        d = _decoder(['other'] * 24)
        res = _run_burst(d, _b4_weights(0.35), B4_VACATED)
        self.assertEqual(res, 'end')
        self.assertEqual(len(d.bursts), 1)
        b = d.bursts[-1]
        self.assertAlmostEqual(b['margin'], 0.118, places=6)
        self.assertAlmostEqual(b['quality'], 0.118 / 0.25, places=6)
        self.assertEqual(len(b['pairs']), 10)
        self.assertEqual(d.content[9], 16)
        self.assertEqual(d.content[16], 9)


if __name__ == '__main__':
    unittest.main()
