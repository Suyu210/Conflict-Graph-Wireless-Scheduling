"""Independent enumeration checks for path messages and local certificates."""
from itertools import product
import unittest

import numpy as np

from rrmbg.locality import (
    local_advantage_interval,
    path_advantages,
    path_messages,
    path_mwis_value,
)


def enumerate_path(weights, left_boundary=0.0, right_boundary=0.0):
    """Enumerate feasible subsets; do not reuse a message or DP recurrence."""
    n = len(weights)
    forced_in = np.full(n, -np.inf)
    forced_out = np.full(n, -np.inf)
    best = 0.0
    for mask in range(1 << n):
        if mask & (mask << 1):
            continue
        chosen = [(mask >> i) & 1 for i in range(n)]
        value = sum(weight for weight, take in zip(weights, chosen) if take)
        if n and chosen[0]:
            value -= left_boundary
        if n and chosen[-1]:
            value -= right_boundary
        best = max(best, value)
        for i, take in enumerate(chosen):
            target = forced_in if take else forced_out
            target[i] = max(target[i], value)
    return best, forced_in - forced_out


class PathLocalityTests(unittest.TestCase):
    def test_empty_singleton_and_asymmetric_messages(self):
        left, right = path_messages([])
        self.assertEqual(left.size, 0)
        self.assertEqual(right.size, 0)
        self.assertEqual(path_advantages([]).size, 0)
        self.assertEqual(path_mwis_value([]), 0.0)
        np.testing.assert_array_equal(path_advantages([0.0]), [0.0])
        np.testing.assert_array_equal(path_advantages([2.0]), [2.0])
        left, right = path_messages([0.2, 0.9, 0.4, 0.6])
        np.testing.assert_allclose(left, [0.0, 0.2, 0.7, 0.0])
        np.testing.assert_allclose(right, [0.9, 0.0, 0.6, 0.0])
        # The incoming message at each vertex excludes that vertex's weight.
        np.testing.assert_allclose(path_advantages([0.2, 0.9, 0.4, 0.6]),
                                   [-0.7, 0.7, -0.9, 0.6])

    def test_exact_advantages_and_value_against_exhaustive_subsets(self):
        for n in range(7):
            for weights in product((0.0, 0.4, 1.0), repeat=n):
                best, advantages = enumerate_path(weights)
                np.testing.assert_allclose(path_advantages(weights), advantages,
                                           atol=1e-12, rtol=0)
                self.assertAlmostEqual(path_mwis_value(weights), best)

    def test_exterior_penalties_and_fixed_outside_selection(self):
        cases = ([0.0], [0.8], [0.0, 0.9], [0.8, 0.2, 0.7],
                 [0.3, 0.0, 0.5, 0.9, 0.4])
        # +inf represents an exterior neighbor fixed selected; 0 means absent
        # or fixed unselected. Finite costs test arbitrary exterior subpaths.
        for weights, left, right in product(cases, (0.0, 0.25, 2.0, np.inf),
                                             (0.0, 0.6, 2.0, np.inf)):
            with self.subTest(weights=weights, left=left, right=right):
                best, advantages = enumerate_path(weights, left, right)
                np.testing.assert_allclose(path_advantages(weights, left, right),
                                           advantages, atol=1e-12, rtol=0)
                self.assertAlmostEqual(path_mwis_value(weights, left, right), best)

    def test_intervals_contain_exact_advantage_and_nest(self):
        rng = np.random.default_rng(314159)
        for weights in [np.zeros(9), np.ones(9), *rng.uniform(size=(12, 13))]:
            exact = path_advantages(weights)
            for root in range(len(weights)):
                for known_ends in (True, False):
                    previous = (-np.inf, np.inf)
                    for radius in range(len(weights) + 1):
                        lo, hi = local_advantage_interval(
                            weights, root, radius, known_ends=known_ends
                        )
                        self.assertLessEqual(lo, exact[root] + 1e-12)
                        self.assertGreaterEqual(hi, exact[root] - 1e-12)
                        self.assertGreaterEqual(lo + 1e-12, previous[0])
                        self.assertLessEqual(hi, previous[1] + 1e-12)
                        previous = (lo, hi)
                    if known_ends:
                        self.assertAlmostEqual(previous[0], exact[root])
                        self.assertAlmostEqual(previous[1], exact[root])

    def test_bound_respects_nonunit_weight_scale_and_zero_upper(self):
        weights = np.array([0.3, 0.9, 0.2, 0.5, 0.1])
        interval = local_advantage_interval(weights, 2, 1)
        scaled = local_advantage_interval(7.0 * weights, 2, 1, weight_upper=7.0)
        np.testing.assert_allclose(scaled, 7.0 * np.array(interval))
        self.assertEqual(local_advantage_interval([0.0], 0, 0, 0.0, False),
                         (0.0, 0.0))
        np.testing.assert_allclose(local_advantage_interval([0.7], 0, 0),
                                   (0.7, 0.7))
        np.testing.assert_allclose(local_advantage_interval([0.7], 0, 0,
                                                            known_ends=False),
                                   (-1.3, 0.7))

    def test_interval_extremes_are_attainable_by_exterior_paths(self):
        weights = [0.3, 0.8, 0.6, 0.2, 0.9]
        lo, hi = local_advantage_interval(weights, 2, 2, known_ends=False)
        # A single exterior vertex of weight 0 or 1 supplies the endpoint
        # message 0 or 1. Monotone/antitone compositions attain both extremes.
        observed = [path_advantages([a, *weights, b])[3]
                    for a, b in product((0.0, 1.0), repeat=2)]
        self.assertAlmostEqual(lo, min(observed))
        self.assertAlmostEqual(hi, max(observed))

    def test_random_low_high_low_barrier_resets_all_boundary_messages(self):
        rng = np.random.default_rng(271828)
        for _ in range(100):
            a, c = rng.uniform(0.0, 0.24, size=2)
            b = rng.uniform(0.51, 1.0)
            root_weight = rng.uniform()
            # b > a+c forces the outgoing message after a,b,c to zero,
            # independently of every incoming message in [0,1].
            weights = [a, b, c, root_weight, c, b, a]
            interval = local_advantage_interval(weights, 3, 3, known_ends=False)
            np.testing.assert_allclose(interval, [root_weight, root_weight],
                                       atol=1e-12, rtol=0)
            for left, right in product((0.0, 0.2, 0.8, 1.0), repeat=2):
                self.assertAlmostEqual(path_advantages(weights, left, right)[3],
                                       root_weight)

    def test_equal_weights_preserve_uncertainty_and_boundary_parity(self):
        for radius in range(9):
            self.assertEqual(local_advantage_interval(np.ones(21), 10, radius,
                                                      known_ends=False),
                             (-1.0, 1.0))
        # Identical radius-8 rooted neighborhoods have opposite exact signs.
        self.assertEqual(path_advantages(np.ones(19))[9], -1.0)
        self.assertEqual(path_advantages(np.ones(21))[10], 1.0)

    def test_invalid_inputs_fail_explicitly(self):
        for weights in ([-1.0], [np.nan], [np.inf], [[1.0]]):
            for function in (path_messages, path_advantages, path_mwis_value):
                with self.subTest(function=function.__name__, weights=weights):
                    with self.assertRaises(ValueError):
                        function(weights)
        for boundary in (-1.0, -np.inf, np.nan):
            for function in (path_messages, path_advantages, path_mwis_value):
                with self.assertRaises(ValueError):
                    function([0.5], left_boundary=boundary)
                with self.assertRaises(ValueError):
                    function([0.5], right_boundary=boundary)
        for upper in (-1.0, np.inf, np.nan):
            with self.assertRaises(ValueError):
                local_advantage_interval([0.0], 0, 0, weight_upper=upper)
        with self.assertRaises(ValueError):
            local_advantage_interval([1.1], 0, 0)
        with self.assertRaises(ValueError):
            local_advantage_interval([0.5], 0, -1)
        with self.assertRaises(IndexError):
            local_advantage_interval([], 0, 0)
        with self.assertRaises(IndexError):
            local_advantage_interval([0.5], 1, 0)
        with self.assertRaises(TypeError):
            local_advantage_interval([0.5], 0, 0.5)


if __name__ == '__main__':
    unittest.main()
