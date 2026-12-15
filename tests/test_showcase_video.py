"""Regressions for the showcase-video target sampler."""

import unittest

import numpy as np

from scripts.showcase_video import chained_target, random_target


class ChainedTargetTest(unittest.TestCase):
    COVARIANCES = np.stack([np.diag([2.0, 1.0, 0.3])] * 3)

    def test_a_chain_inside_the_box_holds(self):
        means = np.array([[-10.0, 0.0, 3.5], [0.0, 3.0, 3.5], [10.0, 0.0, 3.5]])
        self.assertTrue(chained_target(means, self.COVARIANCES))

    def test_an_isolated_mode_or_a_shell_through_the_floor_fails(self):
        isolated = np.array([[-14.0, 0.0, 3.5], [-4.0, 0.0, 3.5], [15.0, 0.0, 3.5]])
        self.assertFalse(chained_target(isolated, self.COVARIANCES))
        low = np.array([[-10.0, 0.0, 1.0], [0.0, 3.0, 3.5], [10.0, 0.0, 3.5]])
        self.assertFalse(chained_target(low, self.COVARIANCES))

    def test_a_chained_draw_satisfies_the_check(self):
        means, covariances, weights = random_target(np.random.default_rng(0),
                                                    lambda mean: True, chained=True)
        self.assertTrue(chained_target(means, covariances))
        np.testing.assert_allclose(weights.sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
