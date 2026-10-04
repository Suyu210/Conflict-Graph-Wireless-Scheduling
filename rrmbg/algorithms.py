from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .graph import ConflictModel
from .synthetic import Candidate, PUCCH_SU


@dataclass(frozen=True)
class AlgorithmResult:
    name: str
    selected: list[int]
    runtime_ms: float


def _timed(name: str, fn):
    start = perf_counter()
    selected = fn()
    elapsed_ms = (perf_counter() - start) * 1000.0
    return AlgorithmResult(name=name, selected=selected, runtime_ms=elapsed_ms)


def first_fit(candidates: list[Candidate], model: ConflictModel) -> AlgorithmResult:
    def run() -> list[int]:
        adjacency = model.adjacency
        selected: list[int] = []
        order = sorted(
            range(len(candidates)),
            key=lambda i: (
                0 if candidates[i].channel == PUCCH_SU else 1,
                candidates[i].start_prb,
                -candidates[i].weight,
            ),
        )
        for idx in order:
            if all(not adjacency[idx, chosen] for chosen in selected):
                selected.append(idx)
        return selected

    return _timed("first_fit", run)


def greedy_weight(candidates: list[Candidate], model: ConflictModel) -> AlgorithmResult:
    def run() -> list[int]:
        adjacency = model.adjacency
        active = np.ones(len(candidates), dtype=bool)
        weights = np.array([c.weight for c in candidates], dtype=float)
        selected: list[int] = []

        while active.any():
            active_indices = np.flatnonzero(active)
            idx = int(active_indices[np.argmax(weights[active_indices])])
            selected.append(idx)
            active[idx] = False
            active[adjacency[idx]] = False

        return selected

    return _timed("greedy_weight", run)


def _incidence_matrices(candidates: list[Candidate]) -> tuple[np.ndarray, np.ndarray]:
    num_candidates = len(candidates)
    num_users = max((user for cand in candidates for user in cand.users), default=-1) + 1
    num_prbs = max((cand.end_prb for cand in candidates), default=0)

    user_incidence = np.zeros((num_candidates, num_users), dtype=bool)
    prb_incidence = np.zeros((num_candidates, num_prbs), dtype=bool)

    for row, cand in enumerate(candidates):
        user_incidence[row, list(cand.users)] = True
        prb_incidence[row, cand.start_prb : cand.end_prb] = True

    return user_incidence, prb_incidence


def mask_matrix(candidates: list[Candidate], model: ConflictModel) -> AlgorithmResult:
    """Aerial-inspired matrix/mask baseline.

    This is not a reproduction of NVIDIA cuMAC. It models the common matrixized
    scheduler pattern: maintain feasibility masks over candidate-user and
    candidate-PRB incidence matrices, select the highest current score, then
    update masks with matrix-vector operations.
    """

    def run() -> list[int]:
        user_incidence, prb_incidence = _incidence_matrices(candidates)
        weights = np.array([c.weight for c in candidates], dtype=float)
        active = np.ones(len(candidates), dtype=bool)
        selected: list[int] = []

        while active.any():
            masked_scores = np.where(active, weights, -np.inf)
            idx = int(np.argmax(masked_scores))
            if not np.isfinite(masked_scores[idx]):
                break

            selected.append(idx)
            used_users = user_incidence[idx]
            used_prbs = prb_incidence[idx]

            user_conflict = user_incidence @ used_users
            prb_conflict = prb_incidence @ used_prbs
            active &= ~(user_conflict | prb_conflict)

        return selected

    return _timed("mask_matrix", run)


def greedy_wdr(candidates: list[Candidate], model: ConflictModel) -> AlgorithmResult:
    def run() -> list[int]:
        adjacency = model.adjacency
        pressure = model.pressure
        active = np.ones(len(candidates), dtype=bool)
        weights = np.array([c.weight for c in candidates], dtype=float)
        selected: list[int] = []

        while active.any():
            active_indices = np.flatnonzero(active)
            active_pressure = pressure[np.ix_(active_indices, active_indices)]
            conflict_pressure = active_pressure.sum(axis=1)
            score = weights[active_indices] / (1.0 + conflict_pressure)
            idx = int(active_indices[np.argmax(score)])
            selected.append(idx)
            active[idx] = False
            active[adjacency[idx]] = False

        return selected

    return _timed("greedy_wdr", run)


def exact_mwis(
    candidates: list[Candidate],
    model: ConflictModel,
    max_candidates: int = 26,
) -> AlgorithmResult | None:
    """Solve the additive hard-binary objective on a small candidate set.

    Pair and higher-order penalties are not included in this solver, so it must
    not be used as an optimum or gap reference for the relaxed conditions.
    """
    if model.condition != "hard_binary":
        raise ValueError("exact_mwis supports only the hard_binary objective")
    if len(candidates) > max_candidates:
        return None

    def run() -> list[int]:
        adjacency = model.adjacency
        n = len(candidates)
        weights = [float(c.weight) for c in candidates]
        neighbors = [0] * n
        for i in range(n):
            mask = 0
            for j in range(n):
                if adjacency[i, j]:
                    mask |= 1 << j
            neighbors[i] = mask

        best_weight = 0.0
        best_set = 0

        def mask_weight(mask: int) -> float:
            total = 0.0
            m = mask
            while m:
                bit = m & -m
                idx = bit.bit_length() - 1
                total += weights[idx]
                m ^= bit
            return total

        def search(remaining: int, chosen: int, chosen_weight: float) -> None:
            nonlocal best_weight, best_set
            if remaining == 0:
                if chosen_weight > best_weight:
                    best_weight = chosen_weight
                    best_set = chosen
                return

            if chosen_weight + mask_weight(remaining) <= best_weight + 1e-9:
                return

            # Branch on the highest-weight remaining candidate.
            best_idx = -1
            best_idx_weight = -1.0
            m = remaining
            while m:
                bit = m & -m
                idx = bit.bit_length() - 1
                if weights[idx] > best_idx_weight:
                    best_idx = idx
                    best_idx_weight = weights[idx]
                m ^= bit

            bit = 1 << best_idx
            search(remaining & ~bit & ~neighbors[best_idx], chosen | bit, chosen_weight + weights[best_idx])
            search(remaining & ~bit, chosen, chosen_weight)

        search((1 << n) - 1, 0, 0.0)
        return [idx for idx in range(n) if best_set & (1 << idx)]

    return _timed("exact_mwis", run)


def run_all_algorithms(
    candidates: list[Candidate],
    model: ConflictModel,
    include_exact: bool = False,
    exact_max_candidates: int = 26,
) -> list[AlgorithmResult]:
    results = [
        first_fit(candidates, model),
        mask_matrix(candidates, model),
        greedy_weight(candidates, model),
        greedy_wdr(candidates, model),
    ]
    if include_exact:
        exact = exact_mwis(candidates, model, max_candidates=exact_max_candidates)
        if exact is not None:
            results.append(exact)
    return results
