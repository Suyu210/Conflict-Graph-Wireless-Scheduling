from __future__ import annotations

import numpy as np

from .config import ScenarioConfig
from .graph import ConflictModel, conflict_count
from .synthetic import Candidate


def jain_index(values: np.ndarray) -> float:
    total = float(values.sum())
    if total <= 0.0:
        return 0.0
    denom = float(len(values) * np.square(values).sum())
    if denom <= 0.0:
        return 0.0
    return float((total * total) / denom)


def evaluate_solution(
    candidates: list[Candidate],
    selected: list[int],
    model: ConflictModel,
    config: ScenarioConfig,
) -> dict[str, float]:
    selected_candidates = [candidates[i] for i in selected]

    per_user_throughput = np.zeros(config.num_users, dtype=float)
    occupied_prbs: set[int] = set()

    base_objective = 0.0
    throughput = 0.0
    allocated_prb_units = 0
    selected_mu2 = 0

    for cand in selected_candidates:
        base_objective += cand.weight
        if cand.is_mu2:
            selected_mu2 += 1
        allocated_prb_units += cand.length
        for prb in range(cand.start_prb, cand.end_prb):
            occupied_prbs.add(prb)
        if cand.is_pusch:
            for user, rate in zip(cand.users, cand.rates):
                per_user_throughput[user] += rate
                throughput += rate

    soft_penalty = pair_soft_penalty(selected, model)
    higher_order_penalty = higher_order_penalty_for_selection(candidates, selected, config)
    objective = base_objective - soft_penalty - higher_order_penalty

    return {
        "objective": objective,
        "base_objective": base_objective,
        "throughput": throughput,
        "utilization": len(occupied_prbs) / max(1, config.num_prbs),
        "spatial_reuse": allocated_prb_units / max(1, config.num_prbs),
        "jain_fairness": jain_index(per_user_throughput),
        "conflict_count": float(conflict_count(selected, model.adjacency)),
        "soft_penalty": soft_penalty,
        "higher_order_penalty": higher_order_penalty,
        "selected_count": float(len(selected)),
        "selected_mu2": float(selected_mu2),
    }


def pair_soft_penalty(selected: list[int], model: ConflictModel) -> float:
    total = 0.0
    for pos, i in enumerate(selected):
        for j in selected[pos + 1 :]:
            total += float(model.soft_penalty[i, j])
    return total


def higher_order_penalty_for_selection(
    candidates: list[Candidate],
    selected: list[int],
    config: ScenarioConfig,
) -> float:
    if config.condition != "higher_order":
        return 0.0

    penalty = 0.0
    for prb in range(config.num_prbs):
        sharing_count = 0
        for idx in selected:
            cand = candidates[idx]
            if cand.is_pusch and cand.start_prb <= prb < cand.end_prb:
                sharing_count += 1
        excess = max(0, sharing_count - config.higher_order_threshold)
        penalty += config.higher_order_lambda * (excess * excess)
    return float(penalty)
