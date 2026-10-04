from __future__ import annotations

from contextlib import redirect_stderr
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rrmbg.algorithms import exact_mwis, run_all_algorithms
from rrmbg.compute_profile import profile_all_algorithms
from rrmbg.config import PRESETS
from rrmbg.experiment import run_compute_profiles, run_scenario
from rrmbg.graph import build_conflict_model, is_independent
from rrmbg.reporting import plot_demo_slot
from rrmbg.synthetic import generate_slot_candidates, make_user_state
from run_experiment import parse_args


class PublicContractTests(unittest.TestCase):
    def test_empty_candidates_produce_empty_schedules_and_profiles(self) -> None:
        config = PRESETS["toy"]
        users = make_user_state(config, np.random.default_rng(0))
        model = build_conflict_model([], config, users)
        results = run_all_algorithms([], model, include_exact=True)
        self.assertEqual(len(results), 5)
        for result in results:
            self.assertEqual(result.selected, [], result.name)
        for profile in profile_all_algorithms([], model):
            self.assertEqual(profile.total_ops, 0.0, profile.algorithm)

    def test_exact_reference_rejects_penalized_conditions(self) -> None:
        for condition in ("soft_interference", "higher_order"):
            with self.subTest(condition=condition):
                config = replace(PRESETS["toy"], condition=condition, num_slots=1)
                rng = np.random.default_rng(0)
                users = make_user_state(config, rng)
                candidates = generate_slot_candidates(config, users, 0, rng)
                model = build_conflict_model(candidates, config, users)
                with self.assertRaisesRegex(ValueError, "hard_binary"):
                    exact_mwis(candidates, model)
                with self.assertRaisesRegex(ValueError, "hard_binary"):
                    run_scenario(config, include_exact=True)
                with self.assertRaisesRegex(ValueError, "hard_binary"):
                    run_compute_profiles(config, include_exact=True)
                with self.assertRaisesRegex(ValueError, "hard_binary"):
                    profile_all_algorithms(candidates, model, include_exact=True)

    def test_cli_rejects_penalized_exact_and_invalid_reuse(self) -> None:
        for args in (
            ["--exact", "--condition", "soft_interference"],
            ["--exact", "--condition", "higher_order"],
            ["--candidate-reuse", "1.1"],
            ["--candidate-reuse", "-0.1"],
            ["--candidate-reuse", "nan"],
            ["--demo-slot", "-1"],
        ):
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    parse_args(args)
                self.assertEqual(caught.exception.code, 2)
        self.assertTrue(parse_args(["--exact", "--condition", "hard_binary"]).exact)

    def test_hard_mask_and_weight_orderings_agree(self) -> None:
        config = PRESETS["default-a"]
        for seed in range(3):
            rng = np.random.default_rng(seed)
            users = make_user_state(config, rng)
            candidates = generate_slot_candidates(config, users, 0, rng)
            model = build_conflict_model(candidates, config, users)
            results = {result.name: result.selected for result in run_all_algorithms(candidates, model)}
            self.assertEqual(results["mask_matrix"], results["greedy_weight"])

    def test_relaxed_heuristics_preserve_hard_feasibility(self) -> None:
        for condition in ("soft_interference", "higher_order"):
            config = replace(PRESETS["toy"], condition=condition)
            rng = np.random.default_rng(6)
            users = make_user_state(config, rng)
            candidates = generate_slot_candidates(config, users, 0, rng)
            model = build_conflict_model(candidates, config, users)
            for result in run_all_algorithms(candidates, model):
                self.assertTrue(is_independent(result.selected, model.adjacency), result.name)

    def test_demo_replays_experiment_candidate_history(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        config = replace(PRESETS["toy"], candidate_reuse_probability=0.8)
        rng = np.random.default_rng(0)
        users = make_user_state(config, rng)
        expected = None
        for slot in range(4):
            expected = generate_slot_candidates(
                config,
                users,
                slot,
                rng,
                previous_candidates=expected,
                reuse_probability=config.candidate_reuse_probability,
            )
        with tempfile.TemporaryDirectory() as folder:
            with patch("rrmbg.algorithms.run_all_algorithms", wraps=run_all_algorithms) as run:
                plot_demo_slot(Path(folder), config, seed=0, slot=3)
            self.assertEqual(run.call_args.args[0], expected)
            self.assertEqual(len(list(Path(folder).glob("*.png"))), 2)


if __name__ == "__main__":
    unittest.main()
