"""Independent enumeration checks for resource-count dynamic programming."""
from itertools import product
import unittest

import numpy as np

from rrmbg.resource_chain import (
    ChainInstance,
    block_tables,
    candidate_advantage,
    evaluate_assignment,
    outside_values,
    dominant_block_states,
    exact_value,
    local_advantage_interval,
)


def brute_force(instance, left=0, right=0):
    """Enumerate choices and calculate rewards/penalties without library helpers."""
    b_count, q = instance.weights.shape[:2]
    included = np.full(instance.weights.shape, -np.inf)
    excluded = np.full(instance.weights.shape, -np.inf)
    best = -np.inf
    for flat in product(range(4), repeat=b_count * q):
        choices = np.array(flat).reshape(b_count, q)
        loads = [0] * (b_count + 1)
        loads[0], loads[-1] = left, right
        value = 0.0
        for b in range(b_count):
            for u in range(q):
                choice = choices[b, u]
                if choice:
                    value += instance.weights[b, u, choice - 1]
                if choice in (1, 3):
                    loads[b] += 1
                if choice in (2, 3):
                    loads[b + 1] += 1
        for load in loads:
            value -= instance.eta * load * (load - 1) / 2
            value -= instance.lam * max(0, load - instance.threshold) ** 2
        best = max(best, value)
        for b in range(b_count):
            for u in range(q):
                for option in (1, 2, 3):
                    target = included if choices[b, u] == option else excluded
                    target[b, u, option - 1] = max(target[b, u, option - 1], value)
    return best, included, excluded


class ResourceChainTests(unittest.TestCase):
    def test_exact_optima_and_candidate_advantages_against_enumeration(self):
        rng = np.random.default_rng(1729)
        for b_count, q in product((1, 2, 3), (1, 2)):
            weights = rng.uniform(0.0, 2.0, (b_count, q, 3))
            for eta, lam, threshold in ((0.0, 0.0, 2), (0.2, 0.8, 1),
                                        (0.0, 1.5, 2)):
                instance = ChainInstance(weights, eta, lam, threshold)
                expected, included, excluded = brute_force(instance)
                self.assertAlmostEqual(exact_value(instance), expected)
                for b, u, option in product(range(b_count), range(q), (1, 2, 3)):
                    with self.subTest(shape=(b_count, q), eta=eta, lam=lam,
                                      candidate=(b, u, option)):
                        self.assertAlmostEqual(
                            exact_value(instance, (b, u, option, True)),
                            included[b, u, option - 1],
                        )
                        self.assertAlmostEqual(
                            exact_value(instance, (b, u, option, False)),
                            excluded[b, u, option - 1],
                        )
                        self.assertAlmostEqual(
                            candidate_advantage(instance, b, u, option),
                            included[b, u, option - 1] - excluded[b, u, option - 1],
                        )

    def test_nonzero_boundary_loads_against_independent_enumeration(self):
        rng = np.random.default_rng(271828)
        for q in (1, 2):
            instance = ChainInstance(rng.uniform(size=(2, q, 3)), .2, .4, .5)
            for left, right in product(range(q + 1), repeat=2):
                expected, included, excluded = brute_force(instance, left, right)
                self.assertAlmostEqual(exact_value(instance, left_count=left,
                                                   right_count=right), expected)
                for selected, values in ((True, included), (False, excluded)):
                    self.assertAlmostEqual(
                        exact_value(instance, (0, 0, 3, selected), left, right),
                        values[0, 0, 2],
                    )

    def test_block_tables_and_forced_option_exclusion(self):
        instance = ChainInstance([[[2.0, 5.0, 7.0]]])
        np.testing.assert_array_equal(block_tables(instance)[0], [[0, 5], [2, 7]])
        excluded = block_tables(instance, (0, 0, 3, False))[0]
        np.testing.assert_array_equal(excluded, [[0, 5], [2, -np.inf]])
        # Excluding LR leaves the profitable R alternative available.
        self.assertEqual(exact_value(instance, (0, 0, 3, False)), 5.0)
        included = block_tables(instance, (0, 0, 3, True))[0]
        np.testing.assert_array_equal(included, [[-np.inf, -np.inf], [-np.inf, 7]])
        self.assertEqual(candidate_advantage(instance, 0, 0, 3), 2.0)

    def test_direct_evaluation_and_aggregate_penalty(self):
        weights = np.zeros((2, 2, 3))
        weights[:, :, 2] = 10.0
        instance = ChainInstance(weights, .3, 1.0, 2)
        # Four LR actions give resource loads (2, 4, 2).
        self.assertAlmostEqual(evaluate_assignment(instance, np.full((2, 2), 3)),
                               40 - .3 * 8 - 4)
        self.assertAlmostEqual(evaluate_assignment(instance, np.zeros((2, 2), int),
                                                  left_count=2, right_count=1), -.3)
        # Check every assignment with an independent scalar calculation.
        for flat in product(range(4), repeat=4):
            choices = np.array(flat).reshape(2, 2)
            loads = [0, 0, 0]
            reward = 0.0
            for b, u in product(range(2), repeat=2):
                option = choices[b, u]
                if option:
                    reward += weights[b, u, option - 1]
                loads[b] += int(option in (1, 3))
                loads[b + 1] += int(option in (2, 3))
            expected = reward - sum(.3 * k * (k - 1) / 2 + max(0, k - 2) ** 2
                                    for k in loads)
            self.assertAlmostEqual(evaluate_assignment(instance, choices), expected)

    def test_interval_uses_matched_boundary_conditions(self):
        instance = ChainInstance([[[.7, .8, 1.2], [.3, .9, 1.4]]], .2, .7, 2)
        differences = []
        for left, right in product(range(3), repeat=2):
            _, included, excluded = brute_force(instance, left, right)
            differences.append(included[0, 0, 2] - excluded[0, 0, 2])
        np.testing.assert_allclose(
            local_advantage_interval(instance, 0, 0, 3, 0, known_ends=False),
            [min(differences), max(differences)], atol=1e-12,
        )
        exact = candidate_advantage(instance, 0, 0, 3)
        np.testing.assert_allclose(local_advantage_interval(instance, 0, 0, 3, 0),
                                   [exact, exact], atol=1e-12)

    def test_intervals_contain_nest_and_collapse(self):
        rng = np.random.default_rng(314159)
        for q in (1, 2):
            cases = [ChainInstance(np.zeros((7, q, 3)), .2, .5, 2),
                     ChainInstance(np.ones((7, q, 3)), 0, 1, 1),
                     ChainInstance(rng.uniform(size=(7, q, 3)), .2, .4, 2),
                     ChainInstance(rng.uniform(size=(7, q, 3)), 0, 0, 2)]
            for instance in cases:
                for root, option in product(range(7), (1, 3)):
                    exact = candidate_advantage(instance, root, 0, option)
                    for known_ends in (False, True):
                        previous = (-np.inf, np.inf)
                        for radius in range(8):
                            lo, hi = local_advantage_interval(
                                instance, root, 0, option, radius, known_ends
                            )
                            self.assertLessEqual(lo, exact + 1e-11)
                            self.assertGreaterEqual(hi, exact - 1e-11)
                            self.assertGreaterEqual(lo + 1e-11, previous[0])
                            self.assertLessEqual(hi, previous[1] + 1e-11)
                            previous = (lo, hi)
                        if known_ends:
                            np.testing.assert_allclose(previous, [exact, exact],
                                                       atol=1e-11, rtol=0)

    def test_unknown_ends_bound_arbitrary_exterior_blocks(self):
        rng = np.random.default_rng(42)
        weights = rng.uniform(size=(3, 2, 3))
        window = ChainInstance(weights, .3, 1, 2)
        bounds = local_advantage_interval(window, 1, 0, 3, 1, known_ends=False)
        for _ in range(20):
            extended = ChainInstance(np.concatenate((rng.uniform(0, 10, (2, 2, 3)),
                                                       weights,
                                                       rng.uniform(0, 10, (2, 2, 3)))),
                                     window.eta, window.lam, window.threshold)
            exact = candidate_advantage(extended, 3, 0, 3)
            self.assertLessEqual(bounds[0], exact + 1e-11)
            self.assertGreaterEqual(bounds[1], exact - 1e-11)

    def test_input_copy_and_reward_scale(self):
        weights = np.array([[[.2, .8, 1.1]], [[.7, .3, .9]]])
        instance = ChainInstance(weights, .2, .3, 1)
        weights[0, 0, 0] = 100
        self.assertEqual(instance.weights[0, 0, 0], .2)
        with self.assertRaises(ValueError):
            instance.weights[0, 0, 0] = 5
        scaled = ChainInstance(instance.weights * 7, 7 * instance.eta,
                               7 * instance.lam, instance.threshold)
        self.assertAlmostEqual(exact_value(scaled), 7 * exact_value(instance))
        np.testing.assert_allclose(
            local_advantage_interval(scaled, 0, 0, 3, 0),
            7 * np.array(local_advantage_interval(instance, 0, 0, 3, 0)),
        )

    def test_exterior_profiles_reconstruct_values_and_advantages(self):
        rng = np.random.default_rng(505)
        for b_count, q in product((1, 2, 4), (1, 2, 3)):
            instance = ChainInstance(rng.uniform(size=(b_count, q, 3)), .2, .4, 1.5)
            for root in range(b_count):
                left, right = outside_values(instance, root)
                self.assertEqual(left.shape, (q + 1,))
                self.assertEqual(right.shape, (q + 1,))
                table = block_tables(instance)[root]
                self.assertAlmostEqual(np.max(table + left[:, None] + right[None, :]),
                                       exact_value(instance))
                for option in (1, 2, 3):
                    included = block_tables(instance, (root, 0, option, True))[root]
                    excluded = block_tables(instance, (root, 0, option, False))[root]
                    difference = np.max(included + left[:, None] + right[None, :])
                    difference -= np.max(excluded + left[:, None] + right[None, :])
                    self.assertAlmostEqual(difference,
                                           candidate_advantage(instance, root, 0, option))
                if root == 0:
                    np.testing.assert_allclose(left, -instance.penalty(np.arange(q + 1)))
                if root == b_count - 1:
                    np.testing.assert_allclose(right, -instance.penalty(np.arange(q + 1)))

    def test_one_linear_price_reverses_candidate_advantage(self):
        # Root users compete on the middle resource with the exterior block.
        weights = np.zeros((2, 2, 3))
        weights[0, :, 1] = [.30, .25]
        weights[1, :, 0] = [.90, .40]
        instance = ChainInstance(weights, lam=.2, threshold=2)
        left, right = outside_values(instance, 0)
        np.testing.assert_allclose(right, [1.3, 1.1, .7], atol=1e-12)
        exact = candidate_advantage(instance, 0, 1, 2)
        self.assertAlmostEqual(exact, -.05)
        # Retaining only the first increment replaces the curved profile by an
        # affine one. The sign reversal is specific to this price compression.
        linear = right[0] + np.arange(3) * (right[1] - right[0])
        included = block_tables(instance, (0, 1, 2, True))[0]
        excluded = block_tables(instance, (0, 1, 2, False))[0]
        approximate = np.max(included + left[:, None] + linear[None, :])
        approximate -= np.max(excluded + left[:, None] + linear[None, :])
        self.assertAlmostEqual(approximate, .05)
        _, brute_in, brute_out = brute_force(instance)
        self.assertAlmostEqual(brute_in[0, 1, 1] - brute_out[0, 1, 1], exact)

    def test_dominant_block_pattern_separates_both_sides(self):
        rng = np.random.default_rng(606)
        for _ in range(20):
            weights = rng.uniform(0.0, 2.0, (5, 2, 3))
            for separator in (1, 3):
                weights[separator] = rng.uniform(0.0, .1, (2, 3))
                weights[separator, 0, 0] = rng.uniform(.9, 1.2)
                weights[separator, 1, 1] = rng.uniform(.9, 1.2)
            instance = ChainInstance(weights, eta=.18, lam=.35, threshold=2)
            states = dominant_block_states(instance)
            self.assertEqual(states[1], (1, 1))
            self.assertEqual(states[3], (1, 1))
            for user, option in product(range(2), (1, 2, 3)):
                interval = local_advantage_interval(instance, 2, user, option, 1)
                exact = candidate_advantage(instance, 2, user, option)
                np.testing.assert_allclose(interval, [exact, exact], atol=1e-11, rtol=0)
        # All states tie at zero costs and rewards: no strict certificate.
        self.assertEqual(dominant_block_states(ChainInstance(np.zeros((1, 2, 3)))),
                         [None])
        # Scores separated only at rounding scale also receive no certificate.
        near_tie = ChainInstance([[[1e-11, 0, 0]]])
        self.assertEqual(dominant_block_states(near_tie), [None])

    def test_invalid_instances_and_options_fail_explicitly(self):
        for weights in ([], np.zeros((0, 1, 3)), np.zeros((1, 0, 3)),
                        np.zeros((1, 2, 4)), [[[-1, 0, 0]]], [[[np.nan, 0, 0]]],
                        [[[np.inf, 0, 0]]]):
            with self.assertRaises(ValueError):
                ChainInstance(weights)
        for name in ("eta", "lam", "threshold"):
            for value in (-1, np.inf, np.nan):
                with self.assertRaises(ValueError):
                    ChainInstance(np.ones((1, 1, 3)), **{name: value})
        instance = ChainInstance(np.ones((1, 1, 3)))
        for candidate in ((1, 0, 1), (0, 1, 1), (-1, 0, 1)):
            with self.assertRaises(IndexError):
                candidate_advantage(instance, *candidate)
        for option in (0, 4):
            with self.assertRaises(ValueError):
                candidate_advantage(instance, 0, 0, option)
        with self.assertRaises(TypeError):
            candidate_advantage(instance, .5, 0, 1)
        with self.assertRaises(TypeError):
            block_tables(instance, (0, 0, 1, 1))
        for radius in (-1,):
            with self.assertRaises(ValueError):
                local_advantage_interval(instance, 0, 0, 1, radius)
        with self.assertRaises(TypeError):
            local_advantage_interval(instance, 0, 0, 1, .5)
        with self.assertRaises(TypeError):
            local_advantage_interval(instance, 0, 0, 1, 0, known_ends=1)
        for boundary in (-1, 2):
            with self.assertRaises(ValueError):
                exact_value(instance, left_count=boundary)
        for choices in ([[1.5]], [[-1]], [[4]], [[1, 2]]):
            with self.assertRaises(ValueError):
                evaluate_assignment(instance, choices)
        for load in (-1, .5):
            with self.assertRaises(ValueError):
                instance.penalty(load)


if __name__ == '__main__':
    unittest.main()
