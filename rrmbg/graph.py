from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ScenarioConfig
from .synthetic import Candidate
from .synthetic import PUSCH_MU2, PUSCH_SU, UserState


@dataclass(frozen=True)
class ConflictModel:
    adjacency: np.ndarray
    pressure: np.ndarray
    soft_penalty: np.ndarray
    condition: str


@dataclass(frozen=True)
class PairRelation:
    hard_conflict: bool
    soft_penalty: float


@dataclass(frozen=True)
class GraphBuildStats:
    method: str
    pair_evals: int
    pair_reused: int
    vertices_reused: int
    vertices_added: int
    vertices_removed: int
    build_ms: float


def prb_overlap(left: Candidate, right: Candidate) -> bool:
    return left.start_prb < right.end_prb and right.start_prb < left.end_prb


def candidates_conflict(left: Candidate, right: Candidate) -> bool:
    if left.slot != right.slot:
        return False
    if set(left.users).intersection(right.users):
        return True
    if prb_overlap(left, right):
        return True
    return False


def build_conflict_matrix(candidates: list[Candidate]) -> np.ndarray:
    n = len(candidates)
    adjacency = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if candidates_conflict(candidates[i], candidates[j]):
                adjacency[i, j] = True
                adjacency[j, i] = True
    return adjacency


def build_conflict_model(
    candidates: list[Candidate],
    config: ScenarioConfig,
    user_state: UserState,
) -> ConflictModel:
    n = len(candidates)
    adjacency = np.zeros((n, n), dtype=bool)
    soft_penalty = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            relation = candidate_pair_relation(candidates[i], candidates[j], config, user_state)
            if relation.hard_conflict:
                adjacency[i, j] = True
                adjacency[j, i] = True
            if relation.soft_penalty:
                soft_penalty[i, j] = relation.soft_penalty
                soft_penalty[j, i] = relation.soft_penalty

    pressure = adjacency.astype(float) + soft_penalty
    return ConflictModel(
        adjacency=adjacency,
        pressure=pressure,
        soft_penalty=soft_penalty,
        condition=config.condition,
    )


def build_conflict_model_with_stats(
    candidates: list[Candidate],
    config: ScenarioConfig,
    user_state: UserState,
    build_ms: float = 0.0,
) -> tuple[ConflictModel, GraphBuildStats]:
    model = build_conflict_model(candidates, config, user_state)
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


def candidate_pair_relation(
    left: Candidate,
    right: Candidate,
    config: ScenarioConfig,
    user_state: UserState,
) -> PairRelation:
    if left.slot != right.slot:
        return PairRelation(False, 0.0)

    if set(left.users).intersection(right.users):
        return PairRelation(True, 0.0)

    overlap_count = prb_overlap_count(left, right)
    if overlap_count <= 0:
        return PairRelation(False, 0.0)

    if config.condition == "hard_binary":
        return PairRelation(True, 0.0)

    penalty = pair_soft_penalty(left, right, overlap_count, config, user_state)
    return PairRelation(False, penalty)


def candidate_key(candidates: list[Candidate]) -> list[tuple]:
    seen: dict[tuple, int] = {}
    keys: list[tuple] = []
    for cand in candidates:
        base = (
            cand.users,
            cand.channel,
            cand.start_prb,
            cand.length,
        )
        occurrence = seen.get(base, 0)
        seen[base] = occurrence + 1
        keys.append((base, occurrence))
    return keys


def prb_overlap_count(left: Candidate, right: Candidate) -> int:
    start = max(left.start_prb, right.start_prb)
    end = min(left.end_prb, right.end_prb)
    return max(0, end - start)


def pair_soft_penalty(
    left: Candidate,
    right: Candidate,
    overlap_count: int,
    config: ScenarioConfig,
    user_state: UserState,
) -> float:
    if not (left.is_pusch and right.is_pusch):
        return 0.0

    corr_values = [
        float(user_state.correlations[user_a, user_b])
        for user_a in left.users
        for user_b in right.users
        if user_a != user_b
    ]
    avg_corr = float(np.mean(corr_values)) if corr_values else 0.0
    return config.soft_interference_lambda * overlap_count * avg_corr


def conflict_count(selected: list[int], adjacency: np.ndarray) -> int:
    count = 0
    for pos, i in enumerate(selected):
        for j in selected[pos + 1 :]:
            if adjacency[i, j]:
                count += 1
    return count


def is_independent(selected: list[int], adjacency: np.ndarray) -> bool:
    return conflict_count(selected, adjacency) == 0
