"""Count-constrained reveal loot assignment (n_big=12, n_heart=1)."""
import unittest

import cv2
import numpy as np

from darkcarnival.vision import (
    BIG, HEART, OTHER, UNKNOWN, OCCLUDED_CONF, PATCH_H, PATCH_W,
    LootAccumulator, bag_anchor,
)


def _bundle(big_slots=(), weak_big_slots=(), mid_slots=(), heart_slots=(),
            occluded_slots=(), occluder_color=(225, 70, 40)):
    """24 synthetic loot patches (60x64 BGR) on dark ground.

    big_slots       — full gold pile (strong BIG evidence);
    weak_big_slots  — smaller pile still above BIG_MIN (weaker strong);
    mid_slots       — borderline pile between BIG_PROMOTE_MIN and BIG_MIN;
    occluded_slots  — full foreign occluder drawn last over the slot content.
    """
    patches = np.zeros((24, PATCH_H, PATCH_W, 3), np.uint8)
    patches[:] = (34, 22, 12)
    for k in list(big_slots) + list(weak_big_slots):
        ax, ay = bag_anchor(k)
        cx, cy = int(round(ax * PATCH_W)), int(round(ay * PATCH_H))
        rad = (9, 5) if k in big_slots else (7, 3)
        cv2.ellipse(patches[k], (cx, cy), rad, 0, 0, 360, (0, 200, 255), -1)
    for k in mid_slots:
        ax, ay = bag_anchor(k)
        cx, cy = int(round(ax * PATCH_W)), int(round(ay * PATCH_H))
        cv2.ellipse(patches[k], (cx, cy), (5, 2), 0, 0, 360, (0, 200, 255), -1)
    for k in heart_slots:
        cv2.ellipse(patches[k], (PATCH_W // 2, PATCH_H // 2 - 2), (10, 8), 0, 0, 360,
                    (0, 0, 230), -1)
    for k in occluded_slots:
        cv2.ellipse(patches[k], (PATCH_W // 2, PATCH_H // 2), (31, 29), 0, 0, 360,
                    occluder_color, -1)
    return patches


def _classify(patches, n_big=12, n_heart=1, frames=12):
    acc = LootAccumulator(n_big=n_big, n_heart=n_heart)
    acc.samples = [patches.copy() for _ in range(frames)]
    labels, known, conf = acc.classify(full=True)
    return acc, labels, known, conf


class LootAssignmentTests(unittest.TestCase):
    def test_excess_strong_candidates_choose_exactly_n_big(self):
        # 12 full piles + 1 smaller strong pile (13 strong), plus heart
        patches = _bundle(big_slots=list(range(12)), weak_big_slots=(13,),
                          heart_slots=(14,))
        acc, labels, known, conf = _classify(patches)
        self.assertGreaterEqual(acc.metrics[13, 0], acc.BIG_MIN)
        bigs = [k for k in range(24) if labels[k] == BIG]
        self.assertEqual(bigs, list(range(12)))       # weaker 13th ranked out
        self.assertEqual(labels[13], OTHER)
        self.assertLessEqual(conf[13], 0.35 + 1e-9)   # excluded strong -> flagged
        for k in bigs:
            self.assertGreaterEqual(conf[k], 0.6)
        self.assertEqual(labels[14], HEART)
        self.assertEqual(known, 1.0)
        self.assertTrue(all(v in (BIG, HEART, OTHER) for v in labels))

    def test_identical_excess_candidates_still_exactly_n_big(self):
        # 13 identical strong piles: deterministic tie-break still keeps 12,
        # the dropped one is low-confidence rather than confident OTHER.
        patches = _bundle(big_slots=list(range(13)), heart_slots=(14,))
        acc, labels, known, conf = _classify(patches)
        bigs = [k for k in range(24) if labels[k] == BIG]
        self.assertEqual(len(bigs), 12)
        dropped = [k for k in range(13) if labels[k] != BIG]
        self.assertEqual(len(dropped), 1)
        self.assertEqual(labels[dropped[0]], OTHER)
        self.assertLessEqual(conf[dropped[0]], 0.35 + 1e-9)
        for k in bigs:
            self.assertGreaterEqual(conf[k], 0.6)

    def test_borderline_deficit_promotes_top_visible_slot_with_low_conf(self):
        # 11 strong + 1 borderline (visible, not occluded) + heart: count says
        # one more BIG is somewhere; pick the best visible candidate but flag it.
        patches = _bundle(big_slots=list(range(11)), mid_slots=(12,),
                          heart_slots=(14,))
        acc, labels, known, conf = _classify(patches)
        g12 = float(acc.metrics[12, 0])
        self.assertGreaterEqual(g12, acc.BIG_PROMOTE_MIN)
        self.assertLess(g12, acc.BIG_MIN)
        bigs = [k for k in range(24) if labels[k] == BIG]
        self.assertEqual(len(bigs), 12)
        self.assertEqual(labels[12], BIG)
        self.assertLessEqual(conf[12], 0.35 + 1e-9)
        for k in range(11):
            self.assertEqual(labels[k], BIG)
            self.assertGreaterEqual(conf[k], 0.6)
        self.assertEqual(labels[14], HEART)

    def test_occluded_boundary_is_flagged_not_forced_to_big(self):
        # 8 strong visible + 7 occluded slots (4 hidden big, 3 hidden other)
        # => deficit 4 is fully explainable by occluders, so none is forced.
        visible_big = [0, 3, 4, 5, 6, 7, 18, 19]
        hidden_big = [14, 15, 16, 23]
        occluded = [1, 2, 12, 14, 15, 16, 23]
        patches = _bundle(big_slots=visible_big + hidden_big, heart_slots=(13,),
                          occluded_slots=occluded)
        acc, labels, known, conf = _classify(patches)
        self.assertTrue(all(bool(acc.foreign[k]) for k in occluded))
        for k in visible_big:
            self.assertEqual(labels[k], BIG)
            self.assertGreaterEqual(conf[k], 0.6)
        for k in occluded:
            self.assertEqual(labels[k], OTHER)
            self.assertLessEqual(conf[k], OCCLUDED_CONF + 1e-9)
            self.assertLess(conf[k], 0.6)             # boundary slots flagged
        self.assertEqual(labels[13], HEART)
        self.assertGreaterEqual(conf[13], 0.6)
        self.assertEqual(sum(1 for v in labels if v == BIG), len(visible_big))
        # visible non-big, non-heart slots are unambiguous and stay confident
        for k in range(24):
            if k not in visible_big and k not in occluded and k != 13:
                self.assertEqual(labels[k], OTHER)
                self.assertGreaterEqual(conf[k], 0.6)

    def test_hidden_heart_is_absent_and_other_is_conservative(self):
        # Heart covered by an opaque foreign occluder: no HEART label, all
        # non-BIG slots capped low, but visible BIG bags stay confident.
        patches = _bundle(big_slots=list(range(12)), heart_slots=(14,),
                          occluded_slots=(14,))
        acc, labels, known, conf = _classify(patches)
        self.assertTrue(bool(acc.foreign[14]))
        self.assertNotIn(HEART, labels)
        for k in range(24):
            if labels[k] == OTHER:
                self.assertLessEqual(conf[k], 0.35 + 1e-9)
                self.assertLess(conf[k], 0.6)
        for k in range(12):
            self.assertEqual(labels[k], BIG)
            self.assertGreaterEqual(conf[k], 0.6)
        self.assertTrue(all(v in (BIG, HEART, OTHER) for v in labels))

    def test_multiple_valid_hearts_choose_one_with_low_conf(self):
        patches = _bundle(big_slots=list(range(12)), heart_slots=(14, 15))
        acc, labels, known, conf = _classify(patches)
        hearts = [k for k in range(24) if labels[k] == HEART]
        self.assertEqual(len(hearts), 1)
        self.assertLessEqual(conf[hearts[0]], 0.5 + 1e-9)
        other = 15 if hearts[0] == 14 else 14
        self.assertEqual(labels[other], OTHER)
        self.assertLessEqual(conf[other], 0.35 + 1e-9)
        self.assertEqual(sum(1 for v in labels if v == BIG), 12)

    def test_hidden_occluded_big_stays_unforced_and_flagged(self):
        # 11 visible strong + 1 occluded slot = deficit 1; do not guess under
        # the occluder, keep it OTHER with low confidence (boundary flagged).
        patches = _bundle(big_slots=list(range(11)) + [16], heart_slots=(14,),
                          occluded_slots=(16,))
        acc, labels, known, conf = _classify(patches)
        self.assertTrue(bool(acc.foreign[16]))
        self.assertNotEqual(labels[16], BIG)
        self.assertLessEqual(conf[16], OCCLUDED_CONF + 1e-9)
        self.assertEqual(sum(1 for v in labels if v == BIG), 11)
        self.assertEqual(labels[14], HEART)

    def test_unknown_labels_before_min_samples(self):
        acc = LootAccumulator(n_big=12, n_heart=1)
        acc.samples = [_bundle().copy()]
        labels, known, conf = acc.classify()
        self.assertEqual(labels, [UNKNOWN] * 24)
        self.assertEqual(known, 0.0)
        self.assertEqual(conf, [0.0] * 24)


if __name__ == '__main__':
    unittest.main()
