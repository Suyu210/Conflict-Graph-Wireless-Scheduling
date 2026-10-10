"""Independent checks of count-message geometry and the nonlocal pair."""
from itertools import product
import unittest

import numpy as np

from rrmbg.message_geometry import (
    boundary_profiles, influence_bound, maxplus_product, nonlocal_pair,
    projective_diameter, segment_transfer, transfer_tables,
    cut_reset_certificate, two_block_reset_witness,
)
from rrmbg.resource_chain import (
    ChainInstance, block_tables, candidate_advantage, local_advantage_interval,
)


def enumerated_values(instance, left=0, right=0, root=None):
    """Direct assignment enumeration; no count-message or evaluator helpers."""
    blocks, users = instance.weights.shape[:2]
    best = np.full(2, -np.inf) if root is not None else -np.inf
    for flat in product(range(4), repeat=blocks * users):
        choices = np.asarray(flat).reshape(blocks, users)
        loads = [0] * (blocks + 1)
        loads[0], loads[-1] = left, right
        value = 0.0
        for b, u in product(range(blocks), range(users)):
            option = choices[b, u]
            if option:
                value += instance.weights[b, u, option - 1]
            loads[b] += int(option in (1, 3))
            loads[b + 1] += int(option in (2, 3))
        value -= sum(instance.eta * k * (k - 1) / 2
                     + instance.lam * max(0, k - instance.threshold) ** 2
                     for k in loads)
        if root is None:
            best = max(best, value)
        else:
            b, u, option = root
            branch = int(choices[b, u] == option)
            best[branch] = max(best[branch], value)
    return best


class MessageGeometryTests(unittest.TestCase):
    def test_maxplus_rectangular_product_and_associativity(self):
        rng = np.random.default_rng(11)
        p, q, r = (rng.normal(size=shape) for shape in ((2, 3), (3, 4), (4, 2)))
        expected = np.array([[max(p[i, j] + q[j, k] for j in range(3))
                              for k in range(4)] for i in range(2)])
        np.testing.assert_allclose(maxplus_product(p, q), expected)
        np.testing.assert_allclose(
            maxplus_product(maxplus_product(p, q), r),
            maxplus_product(p, maxplus_product(q, r)), atol=1e-12,
        )

    def test_diameter_equals_worst_distance_of_finite_output_messages(self):
        rng = np.random.default_rng(12)
        for shape in ((1, 4), (4, 1), (2, 3), (4, 3)):
            matrix = rng.uniform(-3, 3, shape)
            rows, columns = shape
            # Large but finite messages make each chosen column dominate.
            height = 2 * np.max(np.abs(matrix)) + 1
            outputs = []
            for selected in range(columns):
                message = np.zeros(columns)
                message[selected] = height
                outputs.append(np.max(matrix + message[None, :], axis=1))
            attained = max(np.ptp(x - y) for x in outputs for y in outputs)
            four_index = max(matrix[i, j] - matrix[k, j]
                             - matrix[i, ell] + matrix[k, ell]
                             for i, k in product(range(rows), repeat=2)
                             for j, ell in product(range(columns), repeat=2))
            self.assertAlmostEqual(projective_diameter(matrix), attained)
            self.assertAlmostEqual(projective_diameter(matrix), four_index)
            for _ in range(10):
                x, y = rng.normal(size=(2, columns)) * 20
                px = np.max(matrix + x[None, :], axis=1)
                py = np.max(matrix + y[None, :], axis=1)
                self.assertLessEqual(np.ptp(px - py), attained + 1e-11)

    def test_products_cannot_increase_either_diameter(self):
        rng = np.random.default_rng(13)
        for rows, middle, columns in ((1, 3, 2), (3, 1, 4), (3, 4, 2), (4, 3, 5)):
            for _ in range(10):
                p = rng.normal(size=(rows, middle))
                q = rng.normal(size=(middle, columns))
                delta = projective_diameter(maxplus_product(p, q))
                self.assertLessEqual(delta, min(projective_diameter(p),
                                                projective_diameter(q)) + 1e-11)

    def test_rank_one_and_row_column_gauge_invariance(self):
        rows, columns = np.array([2., -1., 5.]), np.array([3., 0., -4., 7.])
        rank_one = rows[:, None] + columns[None, :]
        self.assertEqual(projective_diameter(rank_one), 0)
        p = np.array([[1., 4., -2., 0.], [3., 0., -1., 2.], [7., 2., 1., 1.]])
        shifted = p + rows[:, None] + columns[None, :]
        self.assertAlmostEqual(projective_diameter(p), projective_diameter(shifted))
        self.assertGreater(projective_diameter(p), 0)

    def test_transfer_segment_against_direct_assignment_enumeration(self):
        rng = np.random.default_rng(14)
        for users in (1, 2):
            instance = ChainInstance(rng.uniform(size=(4, users, 3)), .17, .43, 1.5)
            tables = transfer_tables(instance)
            for start, stop in ((0, 1), (1, 3), (2, 4)):
                actual = segment_transfer(instance, start, stop)
                expected = np.full((users + 1, users + 1), -np.inf)
                weights = instance.weights[start:stop]
                blocks = stop - start
                for flat in product(range(4), repeat=blocks * users):
                    choices = np.asarray(flat).reshape(blocks, users)
                    internal_loads = [0] * blocks
                    reward, outgoing = 0., 0
                    for b, u in product(range(blocks), range(users)):
                        option = choices[b, u]
                        if option:
                            reward += weights[b, u, option - 1]
                        internal_loads[b] += int(option in (1, 3))
                        if b + 1 < blocks:
                            internal_loads[b + 1] += int(option in (2, 3))
                        else:
                            outgoing += int(option in (2, 3))
                    for incoming in range(users + 1):
                        loads = internal_loads.copy()
                        loads[0] += incoming
                        score = reward - sum(.17 * k * (k - 1) / 2
                                             + .43 * max(0, k - 1.5) ** 2
                                             for k in loads)
                        expected[incoming, outgoing] = max(expected[incoming, outgoing], score)
                np.testing.assert_allclose(actual, expected, atol=1e-12)
                if stop - start == 1:
                    np.testing.assert_allclose(actual, tables[start], atol=1e-12)

    def test_boundary_profiles_reconstruct_enumerated_conditional_values(self):
        rng = np.random.default_rng(15)
        for blocks, users in ((1, 2), (3, 1), (3, 2)):
            instance = ChainInstance(rng.uniform(size=(blocks, users, 3)), .2, .6, 1.5)
            root = blocks // 2
            left, right = boundary_profiles(instance, root, blocks, known_ends=False)
            included = block_tables(instance, (root, 0, 3, True))[root]
            excluded = block_tables(instance, (root, 0, 3, False))[root]
            for a, b in product(range(users + 1), repeat=2):
                exact = enumerated_values(instance, a, b, (root, 0, 3))
                for selected, table in ((1, included), (0, excluded)):
                    predicted = np.max(table + left[a, :, None] + right[None, :, b])
                    self.assertAlmostEqual(predicted, exact[selected])
            fixed_left, fixed_right = boundary_profiles(instance, root, blocks)
            np.testing.assert_allclose(fixed_left, left[:1])
            np.testing.assert_allclose(fixed_right, right[:, :1])

    def test_influence_diameters_bound_all_root_envelope_widths(self):
        rng = np.random.default_rng(16)
        for users in (1, 2, 3):
            instance = ChainInstance(rng.uniform(size=(5, users, 3)), .18, .35, 2)
            for root, radius, known in product((0, 2, 4), (0, 1, 5), (False, True)):
                dl, dr = influence_bound(instance, root, radius, known)
                for user, option in product(range(users), (1, 2, 3)):
                    lo, hi = local_advantage_interval(instance, root, user, option,
                                                       radius, known)
                    self.assertLessEqual(hi - lo, dl + dr + 1e-10)
                if known and radius == 5:
                    self.assertLessEqual(dl + dr, 1e-10)

    def test_root_cancellation_does_not_require_zero_arm_diameter(self):
        # Root R uses only the physical-end resource: its value is independent
        # of the unknown left exterior. Other (unused) load states still differ.
        weights = np.zeros((2, 2, 3))
        weights[0, :, :] = .4
        weights[1, 1, 1] = .5
        instance = ChainInstance(weights, lam=.2, threshold=2)
        dl, dr = influence_bound(instance, 1, 0)
        self.assertGreater(dl, .1)
        self.assertEqual(dr, 0)
        np.testing.assert_allclose(local_advantage_interval(instance, 1, 1, 2, 0),
                                   [.5, .5], atol=1e-12)

    def test_nonlocal_pair_has_same_local_input_and_opposite_exact_advantages(self):
        for radius in (0, 1, 2, 3, 6, 15, 31, 127):
            high, low = nonlocal_pair(radius)
            root = radius + 1
            self.assertEqual(high.weights.shape, (2 * radius + 3, 2, 3))
            np.testing.assert_array_equal(high.weights[1:-1], low.weights[1:-1])
            self.assertEqual(np.count_nonzero(high.weights != low.weights), 1)
            dh = candidate_advantage(high, root, 1, 3)
            dl = candidate_advantage(low, root, 1, 3)
            expected = (-1) ** (radius + 1) * .05
            self.assertAlmostEqual(dh, expected, places=10)
            self.assertAlmostEqual(dl, -expected, places=10)
            self.assertTrue(np.all((high.weights >= 0) & (high.weights <= 1)))
            if radius == 0:
                for instance, actual in ((high, dh), (low, dl)):
                    values = enumerated_values(instance, root=(root, 1, 3))
                    self.assertAlmostEqual(actual, values[1] - values[0])

    def test_nonlocal_pair_persists_under_shared_small_reward_perturbations(self):
        rng = np.random.default_rng(2407)
        delta = .05
        for radius in (0, 1, 2, 6, 31, 64, 127):
            pair = nonlocal_pair(radius)
            eps = delta / (4 * (2 * radius + 1))
            perturbation = rng.uniform(-eps, eps, pair[0].n_blocks)
            perturbation[[0, -1]] = 0
            values = []
            for instance in pair:
                weights = instance.weights.copy()
                weights[:, 1, 2] += perturbation
                perturbed = ChainInstance(weights, instance.eta, instance.lam,
                                           instance.threshold)
                values.append(candidate_advantage(perturbed, radius + 1, 1, 3))
            self.assertLess(values[0] * values[1], 0)
            self.assertAlmostEqual(abs(values[0] - values[1]), 2 * delta, places=10)
            self.assertLessEqual(abs(sum(values) / 2),
                                 (2 * radius + 1) * eps + 1e-10)

    def test_two_block_witness_has_strict_cut_reset_but_no_single_block_reset(self):
        instance = two_block_reset_witness()
        counts = np.arange(3)
        edge = -instance.penalty(counts[:, None] + counts[None, :])
        singles = [maxplus_product(t, edge) for t in transfer_tables(instance)]
        np.testing.assert_allclose([projective_diameter(p) for p in singles],
                                   [.44, .44], atol=1e-12)
        full = maxplus_product(segment_transfer(instance, 0, 2), edge)
        self.assertLessEqual(projective_diameter(full), 1e-12)
        state, margin, diameter = cut_reset_certificate(instance, 1)
        self.assertEqual(state, 1)
        self.assertAlmostEqual(margin, .28)
        self.assertLessEqual(diameter, 1e-12)
        for a, b in product(range(3), repeat=2):
            self.assertAlmostEqual(full[a, b], enumerated_values(instance, a, b))
        with self.assertRaises(ValueError):
            cut_reset_certificate(instance, 0)
        with self.assertRaises(ValueError):
            cut_reset_certificate(instance, 2)

    def test_two_block_reset_survives_the_claimed_reward_box(self):
        rng = np.random.default_rng(20261009)
        nominal = two_block_reset_witness()
        for _ in range(128):
            instance = ChainInstance(nominal.weights + rng.uniform(-.03, .03, (2, 2, 3)),
                                     nominal.eta, nominal.lam, nominal.threshold)
            state, margin, diameter = cut_reset_certificate(instance, 1)
            self.assertEqual(state, 1)
            self.assertGreaterEqual(margin, .04 - 1e-12)
            self.assertLessEqual(diameter, 1e-11)
            counts = np.arange(3)
            edge = -instance.penalty(counts[:, None] + counts[None, :])
            for table in transfer_tables(instance):
                self.assertGreaterEqual(projective_diameter(maxplus_product(table, edge)),
                                        .20 - 1e-12)

    def test_invalid_geometry_inputs_are_rejected(self):
        invalid = ([], [[]], [1, 2], np.zeros((0, 2)), [[np.inf]], [[np.nan]], [[-np.inf]])
        for value in invalid:
            with self.assertRaises(ValueError):
                projective_diameter(value)
            with self.assertRaises(ValueError):
                maxplus_product(value, [[0.]])
        with self.assertRaises(ValueError):
            maxplus_product(np.ones((2, 3)), np.ones((2, 2)))
        instance = ChainInstance(np.ones((3, 2, 3)), lam=.2)
        for start, stop in ((0, 0), (-1, 2), (0, 4), (2, 1)):
            with self.assertRaises(ValueError):
                segment_transfer(instance, start, stop)
        with self.assertRaises(TypeError):
            segment_transfer(instance, .5, 2)
        for block, radius in ((-1, 0), (3, 0), (1, -1)):
            with self.assertRaises(ValueError):
                boundary_profiles(instance, block, radius)
        with self.assertRaises(TypeError):
            boundary_profiles(instance, 1, 1, known_ends=1)
        with self.assertRaises(TypeError):
            nonlocal_pair(.5)
        for kwargs in ({'radius': -1}, {'radius': 0, 'delta': 0},
                       {'radius': 0, 'delta': .1}, {'radius': 0, 'coupling': 0},
                       {'radius': 0, 'dummy_reward': .59},
                       {'radius': 0, 'dummy_reward': 1.1},
                       {'radius': 0, 'delta': np.nan},
                       {'radius': 0, 'coupling': np.inf}):
            with self.assertRaises(ValueError):
                nonlocal_pair(**kwargs)


if __name__ == '__main__':
    unittest.main()