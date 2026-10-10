"""Independent assignment enumeration and sequential loss checks."""
from itertools import product
import unittest

import numpy as np

from rrmbg.resource_chain import ChainInstance, evaluate_assignment
from rrmbg.local_scheduler import (
    constrained_block_tables,
    exact_constrained_value,
    exact_schedule,
    local_schedule,
    marginal_greedy,
    reward_greedy,
)


def direct_value(instance, choices):
    """Scalar objective calculation independent of all message implementations."""
    loads = [0] * (instance.n_blocks + 1)
    value = 0.0
    for block in range(instance.n_blocks):
        for user in range(instance.users_per_block):
            option = choices[block, user]
            if option:
                value += instance.weights[block, user, option - 1]
            if option in (1, 3):
                loads[block] += 1
            if option in (2, 3):
                loads[block + 1] += 1
    return value - sum(instance.eta * load * (load - 1) / 2
                       + instance.lam * max(0, load - instance.threshold) ** 2
                       for load in loads)


def enumerate_optimum(instance, allowed=None):
    shape = instance.weights.shape[:2]
    if allowed is None:
        allowed = np.ones((*shape, 4), bool)
    options = [np.flatnonzero(row) for row in allowed.reshape(-1, 4)]
    best = -np.inf
    for flat in product(*options):
        choices = np.array(flat).reshape(shape)
        best = max(best, direct_value(instance, choices))
    return float(best)


def direct_marginal_greedy(instance):
    """Recompute the entire objective for every possible next greedy choice."""
    choices = np.zeros(instance.weights.shape[:2], dtype=int)
    available = np.ones(choices.shape, bool)
    while True:
        current = direct_value(instance, choices)
        best_gain, best = 0.0, None
        for block, user in zip(*np.nonzero(available)):
            for option in (3, 1, 2):
                proposal = choices.copy()
                proposal[block, user] = option
                gain = direct_value(instance, proposal) - current
                if gain > best_gain:
                    best_gain, best = gain, (block, user, option)
        if best is None:
            return choices
        block, user, option = best
        choices[block, user] = option
        available[block, user] = False


class LocalSchedulerTests(unittest.TestCase):
    def assert_valid_result(self, instance, result, allowed=None):
        self.assertEqual(result.choices.shape, instance.weights.shape[:2])
        self.assertTrue(np.all((result.choices >= 0) & (result.choices <= 3)))
        if allowed is not None:
            self.assertTrue(np.all(np.take_along_axis(
                allowed, result.choices[:, :, None], axis=2
            )))
        self.assertAlmostEqual(result.objective, direct_value(instance, result.choices))
        self.assertAlmostEqual(result.objective, evaluate_assignment(instance, result.choices))

    def test_exact_and_adaptive_schedules_against_exhaustive_assignments(self):
        rng = np.random.default_rng(707)
        for b_count, q in product((1, 2, 3), (1, 2)):
            weights = rng.uniform(size=(b_count, q, 3))
            for eta, lam, threshold in ((0, 0, 2), (.2, .6, 1), (0, .8, 2)):
                instance = ChainInstance(weights, eta, lam, threshold)
                optimum = enumerate_optimum(instance)
                self.assertAlmostEqual(exact_constrained_value(instance), optimum)
                for result in (exact_schedule(instance), local_schedule(instance)):
                    self.assert_valid_result(instance, result)
                    self.assertAlmostEqual(result.objective, optimum)
                    self.assertAlmostEqual(result.loss_bound, 0.0)

    def test_restricted_masks_and_traceback(self):
        rng = np.random.default_rng(808)
        for _ in range(12):
            instance = ChainInstance(rng.uniform(size=(3, 2, 3)), .2, .4, 1.5)
            allowed = rng.uniform(size=(3, 2, 4)) > .5
            for row in allowed.reshape(-1, 4):
                if not row.any():
                    row[rng.integers(4)] = True
            original = allowed.copy()
            optimum = enumerate_optimum(instance, allowed)
            self.assertAlmostEqual(exact_constrained_value(instance, allowed), optimum)
            for result in (exact_schedule(instance, allowed),
                           local_schedule(instance, allowed=allowed)):
                self.assert_valid_result(instance, result, allowed)
                self.assertAlmostEqual(result.objective, optimum)
                self.assertAlmostEqual(result.loss_bound, 0)
            np.testing.assert_array_equal(allowed, original)
        # No off options and impossible count states must remain valid inputs.
        allowed = np.zeros((1, 2, 4), bool)
        allowed[0, 0, 1] = allowed[0, 1, 2] = True
        singleton = ChainInstance([[[1, 0, 0], [0, 1, 0]]], .2, 1, 0)
        tables = constrained_block_tables(singleton, allowed)
        self.assertEqual(np.isfinite(tables).sum(), 1)
        result = local_schedule(singleton, allowed=allowed)
        np.testing.assert_array_equal(result.choices, [[1, 2]])
        self.assertEqual(result.decision_count, 0)
        self.assertEqual(result.blocks_visited, 0)
        self.assertAlmostEqual(result.objective, enumerate_optimum(singleton, allowed))

    def test_budgeted_certificates_against_exact_regret(self):
        rng = np.random.default_rng(909)
        positive_regrets = 0
        for _ in range(20):
            instance = ChainInstance(rng.uniform(size=(3, 2, 3)), .2, .8, 2)
            optimum = enumerate_optimum(instance)
            for cap in (0, 1, 2):
                result = local_schedule(instance, radius_cap=cap)
                self.assert_valid_result(instance, result)
                regret = optimum - result.objective
                self.assertGreaterEqual(regret, -1e-10)
                self.assertLessEqual(regret, result.loss_bound + 1e-10)
                self.assertLessEqual(result.loss_bound,
                                    sum((d.upper - d.lower) / 2 for d in result.decisions)
                                    + 1e-10)
                self.assertLessEqual(result.max_radius, cap)
                self.assertAlmostEqual(result.loss_bound,
                                       sum(d.loss_bound for d in result.decisions))
                positive_regrets += regret > 1e-6
                if cap == 2:
                    self.assertAlmostEqual(regret, 0.0)
        self.assertGreater(positive_regrets, 0, "Test must exercise genuinely suboptimal cap choices")

    def test_each_sequential_envelope_uses_current_constraints(self):
        rng = np.random.default_rng(1001)
        for cap in (0, 1, None):
            for _ in range(4):
                instance = ChainInstance(rng.uniform(size=(2, 2, 3)), .1, .6, 1.5)
                result = local_schedule(instance, radius_cap=cap)
                allowed = np.ones((2, 2, 4), bool)
                losses = []
                for decision in result.decisions:
                    b, u, option = decision.block, decision.user, decision.option
                    before = enumerate_optimum(instance, allowed)
                    include, exclude = allowed.copy(), allowed.copy()
                    include[b, u] = False
                    include[b, u, option] = True
                    exclude[b, u, option] = False
                    selected_value = enumerate_optimum(instance, include)
                    excluded_value = enumerate_optimum(instance, exclude)
                    exact_d = selected_value - excluded_value
                    self.assertLessEqual(decision.lower, exact_d + 1e-10)
                    self.assertGreaterEqual(decision.upper, exact_d - 1e-10)
                    allowed = include if decision.selected else exclude
                    chosen_value = selected_value if decision.selected else excluded_value
                    loss = before - chosen_value
                    losses.append(loss)
                    self.assertLessEqual(loss, decision.loss_bound + 1e-10)
                    expected_loss = max(0, -decision.lower) if decision.selected else max(0, decision.upper)
                    self.assertAlmostEqual(decision.loss_bound, expected_loss)
                    if decision.sign_certified:
                        self.assertAlmostEqual(loss, 0.0)
                    self.assertEqual(decision.evaluated_radii[0], 0)
                    self.assertEqual(decision.evaluated_radii[-1], decision.radius)
                    visits = sum(2 * (min(instance.n_blocks, b + r + 1) - max(0, b - r))
                                 for r in decision.evaluated_radii)
                    self.assertEqual(decision.blocks_visited, visits)
                np.testing.assert_array_equal(np.argmax(allowed, axis=2), result.choices)
                self.assertAlmostEqual(sum(losses), enumerate_optimum(instance) - result.objective)
                self.assertEqual(result.blocks_visited, sum(d.blocks_visited for d in result.decisions))
                self.assertEqual(result.full_fallback_count, sum(d.full_window for d in result.decisions))

    def test_large_random_constrained_budget_bounds(self):
        rng = np.random.default_rng(1102)
        for q in (1, 2, 3):
            for _ in range(5):
                instance = ChainInstance(rng.uniform(size=(7, q, 3)), .15, .7, 2)
                allowed = rng.uniform(size=(7, q, 4)) > .25
                allowed[:, :, 0] = True
                optimum = exact_constrained_value(instance, allowed)
                adaptive = local_schedule(instance, allowed=allowed)
                self.assertAlmostEqual(adaptive.objective, optimum)
                for cap in (0, 1, 2):
                    result = local_schedule(instance, cap, allowed)
                    self.assert_valid_result(instance, result, allowed)
                    self.assertLessEqual(optimum - result.objective, result.loss_bound + 1e-10)

    def test_baselines_use_the_same_full_objective(self):
        rng = np.random.default_rng(1203)
        for _ in range(12):
            # Dyadic numbers keep direct re-evaluation and marginal updates exact
            # even in ties, allowing a meaningful assignment-level comparison.
            instance = ChainInstance(rng.integers(0, 9, (3, 2, 3)) / 8, .125, .5, 2)
            reward = reward_greedy(instance)
            marginal = marginal_greedy(instance)
            for result in (reward, marginal):
                self.assert_valid_result(instance, result)
                self.assertIsNone(result.loss_bound)
            np.testing.assert_array_equal(marginal.choices, direct_marginal_greedy(instance))
            self.assertGreaterEqual(marginal.objective, 0)
            self.assertLessEqual(marginal.objective, exact_constrained_value(instance) + 1e-10)
            expected = np.argmax(np.concatenate((np.zeros((3, 2, 1)), instance.weights), axis=2), axis=2)
            np.testing.assert_array_equal(reward.choices, expected)

    def test_zero_ties_are_deterministic_and_select_branch(self):
        instance = ChainInstance(np.zeros((5, 2, 3)))
        for result in (local_schedule(instance), local_schedule(instance, 0)):
            np.testing.assert_array_equal(result.choices, np.full((5, 2), 3))
            self.assertEqual(result.objective, 0)
            self.assertEqual(result.loss_bound, 0)
            self.assertTrue(all(d.selected for d in result.decisions))
        # The exact DP may select a different equally optimal assignment.
        self.assertEqual(exact_schedule(instance).objective, 0)
        np.testing.assert_array_equal(reward_greedy(instance).choices, np.zeros((5, 2)))
        np.testing.assert_array_equal(marginal_greedy(instance).choices, np.zeros((5, 2)))

    def test_invalid_masks_and_caps_fail_explicitly(self):
        instance = ChainInstance(np.ones((1, 2, 3)))
        for mask in (np.ones((1, 2, 3), bool), np.ones((1, 2, 4)), np.zeros((1, 2, 4), bool)):
            for function in (constrained_block_tables, exact_constrained_value, exact_schedule):
                with self.assertRaises(ValueError):
                    function(instance, mask)
            with self.assertRaises(ValueError):
                local_schedule(instance, allowed=mask)
        with self.assertRaises(ValueError):
            local_schedule(instance, -1)
        with self.assertRaises(TypeError):
            local_schedule(instance, .5)


if __name__ == '__main__':
    unittest.main()
