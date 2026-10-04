from __future__ import annotations

import unittest

import numpy as np

from rrmbg.algorithms import exact_mwis, run_all_algorithms
from rrmbg.config import DISTRIBUTED_PRESETS, PRESETS
from dataclasses import replace

from rrmbg.distributed import build_boundary_exchange, build_cell_neighbors, flatten_cell_candidates
from rrmbg.distributed import run_distributed_coordination_sweep, summarize_distributed_rows
from rrmbg.graph import build_conflict_matrix, build_conflict_model, candidates_conflict, is_independent
from rrmbg.incremental_graph import IncrementalConflictGraphBuilder
from rrmbg.metrics import evaluate_solution
from rrmbg.synthetic import Candidate, PUSCH_MU2, generate_slot_candidates, make_user_state


class CoreModelTests(unittest.TestCase):
    def test_prb_overlap_creates_conflict(self) -> None:
        left = Candidate(0, 0, (0,), "PUSCH_SU", 2, 3, 1.0, (1.0,))
        right = Candidate(1, 0, (1,), "PUSCH_SU", 4, 2, 1.0, (1.0,))
        self.assertTrue(candidates_conflict(left, right))

    def test_user_overlap_creates_conflict(self) -> None:
        left = Candidate(0, 0, (0,), "PUSCH_SU", 0, 2, 1.0, (1.0,))
        right = Candidate(1, 0, (0, 1), PUSCH_MU2, 5, 2, 1.0, (1.0, 1.0))
        self.assertTrue(candidates_conflict(left, right))

    def test_all_heuristics_return_independent_sets(self) -> None:
        config = PRESETS["toy"]
        rng = np.random.default_rng(0)
        users = make_user_state(config, rng)
        candidates = generate_slot_candidates(config, users, 0, rng)
        model = build_conflict_model(candidates, config, users)

        for result in run_all_algorithms(candidates, model):
            self.assertTrue(result.selected)
            self.assertTrue(is_independent(result.selected, model.adjacency), result.name)

    def test_mask_matrix_baseline_matches_feasibility(self) -> None:
        from rrmbg.algorithms import mask_matrix

        config = PRESETS["default-a"]
        rng = np.random.default_rng(1)
        users = make_user_state(config, rng)
        candidates = generate_slot_candidates(config, users, 0, rng)
        model = build_conflict_model(candidates, config, users)

        result = mask_matrix(candidates, model)
        self.assertTrue(is_independent(result.selected, model.adjacency))

    def test_mu_candidates_respect_correlation_threshold(self) -> None:
        config = PRESETS["default-a"]
        rng = np.random.default_rng(0)
        users = make_user_state(config, rng)
        candidates = generate_slot_candidates(config, users, 0, rng)
        mu_candidates = [cand for cand in candidates if cand.channel == PUSCH_MU2]

        self.assertTrue(mu_candidates)
        for cand in mu_candidates:
            self.assertLessEqual(cand.rho, config.rho_max + 1e-12)

    def test_exact_mwis_matches_tiny_known_solution(self) -> None:
        candidates = [
            Candidate(0, 0, (0,), "PUSCH_SU", 0, 1, 3.0, (3.0,)),
            Candidate(1, 0, (1,), "PUSCH_SU", 0, 1, 4.0, (4.0,)),
            Candidate(2, 0, (2,), "PUSCH_SU", 2, 1, 5.0, (5.0,)),
        ]
        config = PRESETS["toy"]
        rng = np.random.default_rng(0)
        users = make_user_state(config, rng)
        model = build_conflict_model(candidates, config, users)
        result = exact_mwis(candidates, model)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(set(result.selected), {1, 2})

    def test_soft_interference_overlap_becomes_penalty_not_hard_conflict(self) -> None:
        config = replace(PRESETS["toy"], condition="soft_interference")
        rng = np.random.default_rng(2)
        users = make_user_state(config, rng)
        candidates = [
            Candidate(0, 0, (0,), "PUSCH_SU", 0, 3, 3.0, (3.0,)),
            Candidate(1, 0, (1,), "PUSCH_SU", 1, 3, 3.0, (3.0,)),
        ]
        model = build_conflict_model(candidates, config, users)

        self.assertFalse(model.adjacency[0, 1])
        self.assertGreater(model.soft_penalty[0, 1], 0.0)

    def test_higher_order_penalty_records_aggregate_sharing(self) -> None:
        config = replace(PRESETS["toy"], condition="higher_order", higher_order_threshold=2)
        rng = np.random.default_rng(3)
        users = make_user_state(config, rng)
        candidates = [
            Candidate(0, 0, (0,), "PUSCH_SU", 0, 3, 3.0, (3.0,)),
            Candidate(1, 0, (1,), "PUSCH_SU", 0, 3, 3.0, (3.0,)),
            Candidate(2, 0, (2,), "PUSCH_SU", 0, 3, 3.0, (3.0,)),
        ]
        model = build_conflict_model(candidates, config, users)
        metrics = evaluate_solution(candidates, [0, 1, 2], model, config)

        self.assertGreater(metrics["higher_order_penalty"], 0.0)

    def test_incremental_graph_matches_full_rebuild(self) -> None:
        config = replace(PRESETS["default-a"], condition="soft_interference", candidate_reuse_probability=0.8)
        rng = np.random.default_rng(4)
        users = make_user_state(config, rng)
        builder = IncrementalConflictGraphBuilder()
        previous = None

        for slot in range(5):
            candidates = generate_slot_candidates(
                config,
                users,
                slot,
                rng,
                previous_candidates=previous,
                reuse_probability=config.candidate_reuse_probability,
            )
            full = build_conflict_model(candidates, config, users)
            incremental, stats = builder.update(candidates, config, users)

            np.testing.assert_array_equal(incremental.adjacency, full.adjacency)
            np.testing.assert_allclose(incremental.pressure, full.pressure)
            np.testing.assert_allclose(incremental.soft_penalty, full.soft_penalty)
            if slot > 0:
                self.assertGreater(stats.pair_reused, 0)
            previous = candidates

    def test_incremental_graph_reuses_shape_when_weights_change(self) -> None:
        config = replace(PRESETS["toy"], condition="soft_interference")
        rng = np.random.default_rng(5)
        users = make_user_state(config, rng)
        builder = IncrementalConflictGraphBuilder()
        slot0 = [
            Candidate(0, 0, (0,), "PUSCH_SU", 0, 3, 2.0, (2.0,)),
            Candidate(1, 0, (1,), "PUSCH_SU", 1, 3, 3.0, (3.0,)),
            Candidate(2, 0, (0,), "PUCCH_SU", 5, 1, 1.0, (0.0,)),
        ]
        slot1 = [
            Candidate(0, 1, (0,), "PUSCH_SU", 0, 3, 7.0, (7.0,)),
            Candidate(1, 1, (1,), "PUSCH_SU", 1, 3, 8.0, (8.0,)),
            Candidate(2, 1, (0,), "PUCCH_SU", 5, 1, 2.0, (0.0,)),
        ]

        builder.update(slot0, config, users)
        full = build_conflict_model(slot1, config, users)
        incremental, stats = builder.update(slot1, config, users)

        np.testing.assert_array_equal(incremental.adjacency, full.adjacency)
        np.testing.assert_allclose(incremental.soft_penalty, full.soft_penalty)
        self.assertEqual(stats.pair_reused, 3)
        self.assertEqual(stats.pair_evals, 0)

    def test_center6_topology_has_expected_neighbors(self) -> None:
        neighbors = build_cell_neighbors(7, "center6")

        self.assertEqual(set(neighbors[0]), {1, 2, 3, 4, 5, 6})
        self.assertIn(2, neighbors[1])
        self.assertIn(6, neighbors[1])

    def test_boundary_exchange_respects_zero_budget(self) -> None:
        config = replace(DISTRIBUTED_PRESETS["distributed-c"], num_slots=1, seeds=1)
        local_candidates = [
            [
                Candidate(0, 0, (0,), "PUSCH_SU", 0, 3, 2.0, (2.0,)),
                Candidate(1, 0, (1,), "PUSCH_SU", 4, 2, 1.0, (1.0,)),
            ],
            [
                Candidate(0, 0, (0,), "PUSCH_SU", 1, 3, 2.0, (2.0,)),
            ],
        ]
        neighbors = {0: (1,), 1: (0,)}
        flattened = flatten_cell_candidates(local_candidates)
        exchange = build_boundary_exchange(flattened, config, neighbors, budget_bytes=0)

        self.assertEqual(exchange.effective_rounds, 0)
        self.assertEqual(exchange.bytes_per_slot, 0)

    def test_distributed_sweep_produces_all_schemes(self) -> None:
        config = replace(
            DISTRIBUTED_PRESETS["distributed-c"],
            name="distributed-test",
            num_cells=3,
            users_per_cell=4,
            num_prbs=16,
            num_slots=2,
            seeds=1,
            topology="line",
            communication_budgets_bytes=(0, 2048),
        )
        rows = run_distributed_coordination_sweep(config)
        summary = summarize_distributed_rows(rows)
        schemes = {str(row["scheme"]) for row in summary}

        self.assertEqual(
            schemes,
            {
                "local_only",
                "centralized_conflict_graph",
                "distributed_conflict_graph",
                "distributed_mask_matrix",
            },
        )
        self.assertTrue(all(float(row["objective"]) == float(row["objective"]) for row in summary))


if __name__ == "__main__":
    unittest.main()
