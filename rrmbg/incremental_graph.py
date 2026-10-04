from __future__ import annotations

from time import perf_counter

import numpy as np

from .config import ScenarioConfig
from .graph import (
    ConflictModel,
    GraphBuildStats,
    PairRelation,
    candidate_key,
    candidate_pair_relation,
)
from .synthetic import Candidate, UserState


class IncrementalConflictGraphBuilder:
    def __init__(self) -> None:
        self._previous_keys: list[tuple] = []
        self._pair_cache: dict[tuple[tuple, tuple], PairRelation] = {}
        self._context_key: tuple | None = None

    def update(
        self,
        candidates: list[Candidate],
        config: ScenarioConfig,
        user_state: UserState,
    ) -> tuple[ConflictModel, GraphBuildStats]:
        start = perf_counter()
        context_key = build_context_key(config, user_state)
        if self._context_key != context_key:
            self._previous_keys = []
            self._pair_cache = {}
            self._context_key = context_key

        keys = candidate_key(candidates)
        n = len(candidates)
        previous_key_set = set(self._previous_keys)
        current_key_set = set(keys)

        adjacency = np.zeros((n, n), dtype=bool)
        soft_penalty = np.zeros((n, n), dtype=float)
        next_cache: dict[tuple[tuple, tuple], PairRelation] = {}

        pair_evals = 0
        pair_reused = 0

        for i in range(n):
            for j in range(i + 1, n):
                pair_key = normalized_pair_key(keys[i], keys[j])
                cached = self._pair_cache.get(pair_key)
                if cached is not None:
                    relation = cached
                    pair_reused += 1
                else:
                    relation = candidate_pair_relation(candidates[i], candidates[j], config, user_state)
                    pair_evals += 1

                next_cache[pair_key] = relation
                if relation.hard_conflict:
                    adjacency[i, j] = True
                    adjacency[j, i] = True
                if relation.soft_penalty:
                    soft_penalty[i, j] = relation.soft_penalty
                    soft_penalty[j, i] = relation.soft_penalty

        self._previous_keys = keys
        self._pair_cache = next_cache

        pressure = adjacency.astype(float) + soft_penalty
        build_ms = (perf_counter() - start) * 1000.0
        model = ConflictModel(
            adjacency=adjacency,
            pressure=pressure,
            soft_penalty=soft_penalty,
            condition=config.condition,
        )
        stats = GraphBuildStats(
            method="incremental",
            pair_evals=pair_evals,
            pair_reused=pair_reused,
            vertices_reused=len(previous_key_set.intersection(current_key_set)),
            vertices_added=len(current_key_set.difference(previous_key_set)),
            vertices_removed=len(previous_key_set.difference(current_key_set)),
            build_ms=build_ms,
        )
        return model, stats


def normalized_pair_key(left: tuple, right: tuple) -> tuple[tuple, tuple]:
    return (left, right) if left <= right else (right, left)


def build_context_key(config: ScenarioConfig, user_state: UserState) -> tuple:
    return (
        config.condition,
        round(config.soft_interference_lambda, 12),
        round(config.higher_order_lambda, 12),
        config.higher_order_threshold,
        id(user_state.correlations),
        user_state.correlations.shape,
    )
