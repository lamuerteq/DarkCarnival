"""Reveal confidence regressions: heart shape validation + occluder-aware confidence."""
import unittest

import cv2
import numpy as np

from darkcarnival.vision import (
    BIG, HEART, OTHER, OCCLUDED_CONF, PATCH_H, PATCH_W, LootAccumulator,
    _foreign_occluded, _heart_blob_valid, bag_anchor,
)


def _bundle(heart_slots=(14,), red_blob_slots=(), hidden_slots=(),
            visible_big_slots=None, occluder_color=(225, 70, 40)):
    """24 синтетических патча лута (60x64 BGR) на тёмном фоне."""
    if visible_big_slots is None:
        visible_big_slots = list(range(11)) + [11] if not hidden_slots else list(range(11))
    patches = np.zeros((24, PATCH_H, PATCH_W, 3), np.uint8)
    patches[:] = (34, 22, 12)                    # тёмный сине-зелёный грунт
    for k in visible_big_slots:
        ax, ay = bag_anchor(k)
        cx, cy = int(round(ax * PATCH_W)), int(round(ay * PATCH_H))
        cv2.ellipse(patches[k], (cx, cy), (9, 5), 0, 0, 360, (0, 200, 255), -1)
    for k in hidden_slots:                       # мешок есть, но закрыт окклюдером
        ax, ay = bag_anchor(k)
        cx, cy = int(round(ax * PATCH_W)), int(round(ay * PATCH_H))
        cv2.ellipse(patches[k], (cx, cy), (9, 5), 0, 0, 360, (0, 200, 255), -1)
        cv2.ellipse(patches[k], (PATCH_W // 2, PATCH_H // 2), (31, 29), 0, 0, 360,
                    occluder_color, -1)
    for k in heart_slots:                        # компактное красное сердце ≈0.4 side²
        cv2.ellipse(patches[k], (PATCH_W // 2, PATCH_H // 2 - 2), (10, 8), 0, 0, 360,
                    (0, 0, 230), -1)
    for k in red_blob_slots:                     # гигантский красный блоб ≈4 side²
        cv2.ellipse(patches[k], (PATCH_W // 2, PATCH_H // 2), (31, 29), 0, 0, 360,
                    (40, 40, 225), -1)
    return patches


def _classify(patches, n_big=12, n_heart=1, frames=12):
    acc = LootAccumulator(n_big=n_big, n_heart=n_heart)
    acc.samples = [patches.copy() for _ in range(frames)]
    labels, known, conf = acc.classify(full=True)
    return acc, labels, conf


class LootConfidenceTests(unittest.TestCase):
    def test_clean_synthetic_bundle_stays_confident(self):
        patches = _bundle(visible_big_slots=list(range(12)))
        acc, labels, conf = _classify(patches)
        self.assertEqual(labels[14], HEART)
        for k in range(12):
            self.assertEqual(labels[k], BIG)
            self.assertGreaterEqual(conf[k], 0.6)
        self.assertGreaterEqual(conf[14], 0.6)
        self.assertFalse(acc.foreign.any())
        self.assertGreaterEqual(min(conf), 0.6)

    def test_oversized_red_blob_does_not_beat_compact_heart(self):
        patches = _bundle(heart_slots=(14,), red_blob_slots=(15,), visible_big_slots=list(range(12)))
        self.assertTrue(_heart_blob_valid(patches[14]))
        self.assertFalse(_heart_blob_valid(patches[15]))
        self.assertTrue(_foreign_occluded(patches[15]))
        acc, labels, conf = _classify(patches)
        self.assertEqual(labels[14], HEART)
        self.assertNotEqual(labels[15], HEART)
        self.assertGreaterEqual(conf[14], 0.6)
        self.assertLess(conf[15], 0.6)          # окклюдер не может быть уверенным OTHER
        self.assertLessEqual(conf[15], OCCLUDED_CONF + 1e-9)

    def test_hidden_occluded_slot_gets_low_confidence(self):
        # 11 видимых больших + 1 большой под синим окклюдером = 12
        patches = _bundle(heart_slots=(14,), hidden_slots=(16,),
                          visible_big_slots=list(range(11)))
        self.assertTrue(_foreign_occluded(patches[16]))
        acc, labels, conf = _classify(patches)
        self.assertTrue(bool(acc.foreign[16]))
        self.assertNotEqual(labels[16], BIG)    # золото закрыто, но метка не уверенная
        self.assertLessEqual(conf[16], OCCLUDED_CONF + 1e-9)
        self.assertLess(conf[16], 0.6)
        self.assertEqual(labels[14], HEART)
        for k in range(11):
            self.assertEqual(labels[k], BIG)
            self.assertGreaterEqual(conf[k], 0.6)

    def test_heart_validation_rejects_tiny_and_giant_red(self):
        clean = _bundle(heart_slots=(), visible_big_slots=list(range(12)))
        tiny = clean.copy()
        cv2.circle(tiny[15], (PATCH_W // 2, PATCH_H // 2), 2, (0, 0, 230), -1)
        self.assertFalse(_heart_blob_valid(tiny[15]))
        self.assertFalse(_heart_blob_valid(clean[13]))
        giant = clean.copy()
        cv2.ellipse(giant[15], (PATCH_W // 2, PATCH_H // 2), (31, 29), 0, 0, 360,
                    (40, 40, 225), -1)
        self.assertFalse(_heart_blob_valid(giant[15]))

    def test_multiple_heart_candidates_are_low_confidence(self):
        patches = _bundle(heart_slots=(14, 15), visible_big_slots=list(range(12)))
        acc, labels, conf = _classify(patches)
        hearts = [k for k in range(24) if labels[k] == HEART]
        self.assertEqual(len(hearts), 1)
        self.assertLessEqual(conf[hearts[0]], 0.5 + 1e-9)
        other = 15 if hearts[0] == 14 else 14
        self.assertNotEqual(labels[other], HEART)
        self.assertLess(conf[hearts[0]], 0.6)
        self.assertLessEqual(conf[other], 0.35 + 1e-9)

    def test_missing_heart_does_not_give_confident_other(self):
        patches = _bundle(heart_slots=(), visible_big_slots=list(range(12)))
        acc, labels, conf = _classify(patches)
        self.assertNotIn(HEART, labels)
        for k in range(24):
            if labels[k] == OTHER:
                self.assertLess(conf[k], 0.6)
                self.assertLessEqual(conf[k], 0.35 + 1e-9)
        for k in range(12):
            self.assertEqual(labels[k], BIG)

    def test_foreign_occluder_detected_for_all_palette_colors(self):
        base = _bundle(heart_slots=(), visible_big_slots=[])
        self.assertFalse(_foreign_occluded(base[0]))
        colors = [
            (40, 40, 225),    # красный
            (225, 70, 40),    # синий
            (50, 200, 70),    # зелёный
            (30, 210, 235),   # жёлтый
            (210, 60, 210),   # пурпурный
            (235, 235, 235),  # белый
            (95, 95, 95),     # серый
            (25, 25, 25),     # тёмный серый
        ]
        for col in colors:
            p = base[0].copy()
            cv2.ellipse(p, (PATCH_W // 2, PATCH_H // 2), (31, 29), 0, 0, 360, col, -1)
            self.assertTrue(_foreign_occluded(p), f'color {col} not detected')

    def test_small_foreign_blob_does_not_flag_clean_slot(self):
        base = _bundle(heart_slots=(14,), visible_big_slots=list(range(12)))
        self.assertFalse(_foreign_occluded(base[14]))
        for k in range(12):
            self.assertFalse(_foreign_occluded(base[k]))


if __name__ == '__main__':
    unittest.main()
