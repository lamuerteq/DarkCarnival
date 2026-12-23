"""Small decoder/matching regressions, replacing obsolete prototype tests."""
import unittest
from unittest.mock import Mock

import numpy as np

from darkcarnaval import config
from darkcarnaval.shuffle import BurstDecoder, best_matching
from darkcarnaval.vision import Grid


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


if __name__ == '__main__':
    unittest.main()
