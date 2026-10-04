from __future__ import annotations

from collections import defaultdict
import math
from statistics import mean
from time import perf_counter

import numpy as np

from .algorithms import run_all_algorithms
from .compute_profile import ComputeProfile, profile_all_algorithms
from .config import ScenarioConfig
from .graph import GraphBuildStats, build_conflict_model
from .incremental_graph import IncrementalConflictGraphBuilder
from .metrics import evaluate_solution
from .synthetic import generate_slot_candidates, make_user_state


def run_scenario(
    config: ScenarioConfig,
    include_exact: bool = False,
    exact_max_candidates: int = 26,
    graph_update: str = "full",
) -> list[dict[str, float | str | int]]:
    if include_exact and config.condition != "hard_binary":
        raise ValueError("Exact MWIS comparison is available only for hard_binary")
    rows: list[dict[str, float | str | int]] = []

    for seed in range(config.seeds):
        rng = np.random.default_rng(seed)
        user_state = make_user_state(config, rng)
        incremental_builder = IncrementalConflictGraphBuilder()
        previous_candidates = None

        for slot in range(config.num_slots):
            candidates = generate_slot_candidates(
                config,
                user_state,
                slot,
                rng,
                previous_candidates=previous_candidates,
                reuse_probability=config.candidate_reuse_probability,
            )
            model, graph_stats = build_graph_for_slot(
                candidates,
                config,
                user_state,
                graph_update,
                incremental_builder,
            )
            previous_candidates = candidates
            results = run_all_algorithms(
                candidates,
                model,
                include_exact=include_exact,
                exact_max_candidates=exact_max_candidates,
            )

            slot_rows: list[dict[str, float | str | int]] = []
            for result in results:
                metrics = evaluate_solution(
                    candidates,
                    result.selected,
                    model,
                    config,
                )
                slot_rows.append(
                    {
                        "preset": config.name,
                        "condition": config.condition,
                        "graph_update": graph_update,
                        "seed": seed,
                        "slot": slot,
                        "algorithm": result.name,
                        "num_candidates": len(candidates),
                        "graph_build_ms": graph_stats.build_ms,
                        "graph_pair_evals": graph_stats.pair_evals,
                        "graph_pair_reused": graph_stats.pair_reused,
                        "graph_vertices_reused": graph_stats.vertices_reused,
                        "graph_vertices_added": graph_stats.vertices_added,
                        "graph_vertices_removed": graph_stats.vertices_removed,
                        "runtime_ms": result.runtime_ms,
                        **metrics,
                    }
                )

            exact_objectives = [
                float(row["objective"]) for row in slot_rows if row["algorithm"] == "exact_mwis"
            ]
            exact_objective = exact_objectives[0] if exact_objectives else math.nan
            for row in slot_rows:
                if math.isfinite(exact_objective) and exact_objective > 0:
                    row["exact_gap"] = max(0.0, exact_objective - float(row["objective"])) / exact_objective
                else:
                    row["exact_gap"] = math.nan
            rows.extend(slot_rows)

    return rows


def summarize_rows(rows: list[dict[str, float | str | int]]) -> list[dict[str, float | str]]:
    grouped: dict[str, list[dict[str, float | str | int]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["algorithm"])].append(row)

    metric_names = [
        "num_candidates",
        "graph_build_ms",
        "graph_pair_evals",
        "graph_pair_reused",
        "graph_vertices_reused",
        "graph_vertices_added",
        "graph_vertices_removed",
        "objective",
        "base_objective",
        "throughput",
        "utilization",
        "spatial_reuse",
        "jain_fairness",
        "conflict_count",
        "soft_penalty",
        "higher_order_penalty",
        "selected_count",
        "selected_mu2",
        "runtime_ms",
        "exact_gap",
    ]

    summary: list[dict[str, float | str]] = []
    for algorithm, group_rows in grouped.items():
        item: dict[str, float | str] = {
            "algorithm": algorithm,
            "condition": str(group_rows[0].get("condition", "")),
            "graph_update": str(group_rows[0].get("graph_update", "")),
        }
        for metric in metric_names:
            values = [float(row[metric]) for row in group_rows if math.isfinite(float(row[metric]))]
            if values:
                item[metric] = mean(values)
        summary.append(item)

    return sorted(summary, key=lambda row: str(row["algorithm"]))


def run_compute_profiles(
    config: ScenarioConfig,
    include_exact: bool = False,
    exact_max_candidates: int = 26,
    graph_update: str = "full",
) -> list[ComputeProfile]:
    if include_exact and config.condition != "hard_binary":
        raise ValueError("Exact MWIS comparison is available only for hard_binary")
    profiles: list[ComputeProfile] = []
    for seed in range(config.seeds):
        rng = np.random.default_rng(seed)
        user_state = make_user_state(config, rng)
        incremental_builder = IncrementalConflictGraphBuilder()
        previous_candidates = None
        for slot in range(config.num_slots):
            candidates = generate_slot_candidates(
                config,
                user_state,
                slot,
                rng,
                previous_candidates=previous_candidates,
                reuse_probability=config.candidate_reuse_probability,
            )
            model, _ = build_graph_for_slot(candidates, config, user_state, graph_update, incremental_builder)
            previous_candidates = candidates
            profiles.extend(
                profile_all_algorithms(
                    candidates,
                    model,
                    include_exact=include_exact,
                    exact_max_candidates=exact_max_candidates,
                )
            )
    return profiles


def build_comprehensive_comparison(
    summary_rows: list[dict[str, float | str]],
    profile_rows: list[dict[str, float | str]],
) -> list[dict[str, float | str]]:
    profiles_by_algorithm = {str(row["algorithm"]): row for row in profile_rows}
    rows: list[dict[str, float | str]] = []

    for summary in summary_rows:
        algorithm = str(summary["algorithm"])
        profile = profiles_by_algorithm.get(algorithm, {})
        rows.append(
            {
                "algorithm": algorithm,
                "condition": str(summary.get("condition", "")),
                "graph_update": str(summary.get("graph_update", "")),
                "objective": float(summary.get("objective", 0.0)),
                "base_objective": float(summary.get("base_objective", 0.0)),
                "throughput": float(summary.get("throughput", 0.0)),
                "utilization": float(summary.get("utilization", 0.0)),
                "spatial_reuse": float(summary.get("spatial_reuse", 0.0)),
                "jain_fairness": float(summary.get("jain_fairness", 0.0)),
                "selected_mu2": float(summary.get("selected_mu2", 0.0)),
                "conflict_count": float(summary.get("conflict_count", 0.0)),
                "soft_penalty": float(summary.get("soft_penalty", 0.0)),
                "higher_order_penalty": float(summary.get("higher_order_penalty", 0.0)),
                "runtime_ms": float(summary.get("runtime_ms", 0.0)),
                "graph_build_ms": float(summary.get("graph_build_ms", 0.0)),
                "graph_pair_evals": float(summary.get("graph_pair_evals", 0.0)),
                "graph_pair_reused": float(summary.get("graph_pair_reused", 0.0)),
                "graph_vertices_reused": float(summary.get("graph_vertices_reused", 0.0)),
                "scalar_share": float(profile.get("scalar_share", 0.0)),
                "vector_share": float(profile.get("vector_share", 0.0)),
                "tensor_share": float(profile.get("tensor_share", 0.0)),
                "gpu_affinity": float(profile.get("gpu_affinity", 0.0)),
                "mac_ops": float(profile.get("mac_ops", 0.0)),
                "matrix_element_ops": float(profile.get("matrix_element_ops", 0.0)),
                "reduction_ops": float(profile.get("reduction_ops", 0.0)),
                "mask_element_ops": float(profile.get("mask_element_ops", 0.0)),
                "scalar_branch_ops": float(profile.get("scalar_branch_ops", 0.0)),
                "sort_comparisons": float(profile.get("sort_comparisons", 0.0)),
                "primary_role": _algorithm_role(algorithm),
                "math_structure": _algorithm_math_structure(algorithm),
            }
        )

    return rows


def _algorithm_role(algorithm: str) -> str:
    roles = {
        "first_fit": "simple feasibility baseline",
        "greedy_weight": "throughput-heavy greedy baseline",
        "mask_matrix": "Aerial-style matrixized mask baseline",
        "greedy_wdr": "conflict-graph independent-set heuristic",
        "exact_mwis": "toy exact reference",
    }
    return roles.get(algorithm, "unknown")


def _algorithm_math_structure(algorithm: str) -> str:
    structures = {
        "first_fit": "ordered scalar feasibility scan",
        "greedy_weight": "weighted independent-set greedy",
        "mask_matrix": "candidate-user/PRB incidence mask update",
        "greedy_wdr": "weighted degree-ratio independent-set selection",
        "exact_mwis": "branch-and-bound maximum weighted independent set",
    }
    return structures.get(algorithm, "unknown")


def build_graph_for_slot(
    candidates,
    config: ScenarioConfig,
    user_state,
    graph_update: str,
    incremental_builder: IncrementalConflictGraphBuilder,
):
    if graph_update == "incremental":
        return incremental_builder.update(candidates, config, user_state)

    start = perf_counter()
    model = build_conflict_model(candidates, config, user_state)
    build_ms = (perf_counter() - start) * 1000.0
    n = len(candidates)
    stats = GraphBuildStats(
        method="full",
        pair_evals=n * (n - 1) // 2,
        pair_reused=0,
        vertices_reused=0,
        vertices_added=n,
        vertices_removed=0,
        build_ms=build_ms,
    )
    return model, stats
