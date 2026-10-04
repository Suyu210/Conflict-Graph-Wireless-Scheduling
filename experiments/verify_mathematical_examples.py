"""Recheck finite examples behind the mathematical discussion.

Run from any directory: python /path/to/CGWS/experiments/verify_mathematical_examples.py
The checks read the local implementation and write no files. They verify the
examples; the general statements depend on the proofs in docs/02,03,06.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from rrmbg.algorithms import exact_mwis, greedy_wdr, greedy_weight, mask_matrix
from rrmbg.config import PRESETS
from rrmbg.graph import build_conflict_model
from rrmbg.synthetic import Candidate, PUSCH_SU, generate_slot_candidates, make_user_state


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def close(actual: float, expected: float, label: str) -> None:
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9),
            f"{label}: got {actual}, expected {expected}")


def resources(candidate: Candidate) -> frozenset[tuple[str, int]]:
    return frozenset(
        [("user", user) for user in candidate.users]
        + [("prb", prb) for prb in range(candidate.start_prb, candidate.end_prb)]
    )


def selected_weight(candidates: list[Candidate], selected: list[int]) -> float:
    require(len(set(selected)) == len(selected), "Repeated selected candidate")
    require(all(0 <= i < len(candidates) for i in selected), "Invalid selected index")
    occupied: set[tuple[str, int]] = set()
    for index in selected:
        current = resources(candidates[index])
        require(not occupied.intersection(current), "Selected typed resources overlap")
        occupied.update(current)
    return math.fsum(candidates[index].weight for index in selected)


def resource_optimum(candidates: list[Candidate]) -> float:
    """Independent reference: dynamic programming on occupied typed resources.

    This uses neither graph adjacency, solver pressure, exact_mwis, nor its
    reward-bound pruning. Every resource-feasible include/skip choice is covered.
    """
    require(len({c.slot for c in candidates}) <= 1, "Reference requires one slot")
    sets = [resources(candidate) for candidate in candidates]
    universe = sorted(set().union(*sets))
    bit_for = {resource: 1 << i for i, resource in enumerate(universe)}
    masks = [sum(bit_for[resource] for resource in current) for current in sets]

    @lru_cache(maxsize=None)
    def value(index: int, occupied: int) -> float:
        if index == len(candidates):
            return 0.0
        skip = value(index + 1, occupied)
        if occupied & masks[index]:
            return skip
        take = candidates[index].weight + value(index + 1, occupied | masks[index])
        return max(skip, take)

    return value(0, 0)


def check_stars() -> list[dict]:
    config = replace(PRESETS["toy"], num_users=4, num_prbs=6)
    state = make_user_state(config, np.random.default_rng(0))
    rows = []
    for name, weights, expected_wdr in (
        ("wdr_improves", (9, 5, 5, 5), 15),
        ("wdr_loses", (9, 5, 1, 1), 7),
    ):
        intervals = ((0, 6), (0, 2), (2, 2), (4, 2))
        candidates = [
            Candidate(i, 0, (i,), PUSCH_SU, start, length, float(weight), (float(weight),))
            for i, ((start, length), weight) in enumerate(zip(intervals, weights))
        ]
        model = build_conflict_model(candidates, config, state)
        expected_edges = {(0, 1), (0, 2), (0, 3)}
        actual_edges = {(i, j) for i in range(4) for j in range(i + 1, 4)
                        if model.adjacency[i, j]}
        require(actual_edges == expected_edges, f"{name}: expected star graph")
        outputs = {solver.__name__: solver(candidates, model)
                   for solver in (greedy_weight, mask_matrix, greedy_wdr)}
        exact = exact_mwis(candidates, model)
        require(exact is not None, "Four-action exact result was skipped")
        values = {key: selected_weight(candidates, result.selected)
                  for key, result in outputs.items()}
        values["exact_mwis"] = selected_weight(candidates, exact.selected)
        optimum = resource_optimum(candidates)
        close(values["greedy_weight"], 9, name)
        close(values["mask_matrix"], 9, name)
        close(values["greedy_wdr"], expected_wdr, name)
        close(values["exact_mwis"], optimum, name)
        require(outputs["greedy_wdr"].selected == [1, 2, 3], f"{name}: WDR order changed")
        rows.append({"case": name, "weights": weights, "values": values,
                     "resource_optimum": optimum})
    return rows


def check_weight_greedy_bound() -> list[dict]:
    config = replace(PRESETS["toy"], num_slots=4, seeds=3, condition="hard_binary",
                     candidate_reuse_probability=0.0)
    rows = []
    for seed in range(config.seeds):
        rng = np.random.default_rng(seed)
        state = make_user_state(config, rng)
        for slot in range(config.num_slots):
            candidates = generate_slot_candidates(config, state, slot, rng)
            require(all(c.weight >= 0 and resources(c) for c in candidates),
                    "Set-packing bound assumptions failed")
            model = build_conflict_model(candidates, config, state)
            greedy = greedy_weight(candidates, model)
            greedy_value = selected_weight(candidates, greedy.selected)
            optimum = resource_optimum(candidates)
            exact = exact_mwis(candidates, model)
            require(exact is not None, f"Exact reference skipped seed={seed}, slot={slot}")
            close(selected_weight(candidates, exact.selected), optimum, "Exact/resource reference")
            b = max(len(resources(c)) for c in candidates)
            require(b * greedy_value + 1e-9 >= optimum,
                    f"1/b bound failed seed={seed}, slot={slot}")
            rows.append({"seed": seed, "slot": slot, "candidates": len(candidates), "b": b,
                         "greedy": greedy_value, "optimum": optimum,
                         "ratio": greedy_value / optimum, "bound": 1 / b})
    require(len(rows) == 12, "Expected 12 toy instances")
    return rows


def check_set_function() -> dict:
    # A deliberately small mathematical fixture, not a sampled wireless trace.
    # All arithmetic below is rational: no tolerance masks an inequality failure.
    n = 6
    weights = tuple(Fraction(x, 10) for x in (9, 13, 1, 17, 4, 21))
    intervals = ((0, 3), (0, 2), (1, 3), (0, 1), (2, 4), (1, 4))
    hard_edges = {(0, 1), (2, 3), (4, 5)}
    covers = [frozenset(range(start, end)) for start, end in intervals]
    pair_cost = {}
    approximate_cost = {}
    for i, j in itertools.combinations(range(n), 2):
        overlap = len(covers[i] & covers[j])
        cost = Fraction(overlap * ((i + j) % 5 + 1), 20)
        if (i, j) in hard_edges:
            cost = Fraction(0)
        pair_cost[i, j] = cost
        # Omit some costs and slightly overestimate other positive costs.
        approximate_cost[i, j] = (cost + Fraction(1, 20)
                                  if cost and (i + j) % 2 == 0 else Fraction(0))

    subsets = [frozenset(i for i in range(n) if mask & (1 << i))
               for mask in range(1 << n)]

    def score(selected: frozenset[int], costs: dict) -> Fraction:
        reward = sum((weights[i] for i in selected), Fraction(0))
        pairs = sum((costs[i, j] for i, j in itertools.combinations(sorted(selected), 2)),
                    Fraction(0))
        excess = sum(max(0, sum(prb in covers[i] for i in selected) - 2) ** 2
                     for prb in range(4))
        return reward - pairs - Fraction(7, 20) * excess

    values = {s: score(s, pair_cost) for s in subsets}
    approximate = {s: score(s, approximate_cost) for s in subsets}
    comparisons = 0
    strict_comparisons = 0
    for smaller in subsets:
        for larger in subsets:
            if not smaller <= larger:
                continue
            for i in set(range(n)) - larger:
                left = values[smaller | {i}] - values[smaller]
                right = values[larger | {i}] - values[larger]
                require(left >= right, f"Diminishing returns failed: {smaller}, {larger}, {i}")
                comparisons += 1
                strict_comparisons += left > right
    require(comparisons == n * 3 ** (n - 1) == 1458, "Incomplete marginal enumeration")
    negative_marginal = values[frozenset({0, 2, 5})] - values[frozenset({0, 5})]
    require(negative_marginal < 0, "Expected nonmonotone fixture")

    epsilon = sum((abs(pair_cost[pair] - approximate_cost[pair]) for pair in pair_cost),
                  Fraction(0))
    errors = [abs(values[s] - approximate[s]) for s in subsets]
    for selected, error in zip(subsets, errors):
        require(error <= epsilon, f"Uniform information bound failed: {selected}")
    feasible = [s for s in subsets if not any({i, j} <= s for i, j in hard_edges)]
    require(len(feasible) == 27, "Expected 27 feasible subsets of three disjoint hard edges")
    true_optimum = max(values[s] for s in feasible)
    true_maximizers = [s for s in feasible if values[s] == true_optimum]
    approximate_optimum = max(approximate[s] for s in feasible)
    approximate_maximizers = [s for s in feasible if approximate[s] == approximate_optimum]
    for selected in feasible:
        delta = approximate_optimum - approximate[selected]
        regret = true_optimum - values[selected]
        require(delta >= 0 and regret <= 2 * epsilon + delta,
                f"2 epsilon + delta transfer failed: {selected}")
    best_approximate = approximate_maximizers[0]
    require(approximate_optimum - approximate[frozenset()] > 0,
            "Expected a nonzero-delta example")
    return {
        "subsets": len(subsets), "diminishing_returns_checks": comparisons,
        "strict_diminishing_returns": strict_comparisons,
        "negative_marginal_add_2_to_0_5": str(negative_marginal),
        "uniform_error_checks": len(errors), "epsilon": str(epsilon),
        "maximum_observed_error": str(max(errors)), "feasible_subsets": len(feasible),
        "transfer_checks_with_exact_delta": len(feasible),
        "true_optimum": str(true_optimum), "approximate_optimum": str(approximate_optimum),
        "true_maximizers": [sorted(s) for s in true_maximizers],
        "approximate_maximizers": [sorted(s) for s in approximate_maximizers],
        "approximate_optimizer_true_regret": str(true_optimum - values[best_approximate]),
        "zero_delta_transfer_bound": str(2 * epsilon),
        "empty_set_delta": str(approximate_optimum), "empty_set_true_regret": str(true_optimum),
        "pair_costs": {f"{i},{j}": str(cost) for (i, j), cost in pair_cost.items()},
        "approximate_pair_costs": {f"{i},{j}": str(cost)
                                   for (i, j), cost in approximate_cost.items()},
    }


def check_combinatorial_distinctions() -> dict:
    star_edges = {(0, 1), (0, 2), (0, 3)}
    subsets = [frozenset(i for i in range(4) if mask & (1 << i)) for mask in range(16)]
    independent = [s for s in subsets if not any({i, j} <= s for i, j in star_edges)]
    maximal = [s for s in independent if not any(s < other for other in independent)]
    require(frozenset({1}) in independent and frozenset({1}) not in maximal,
            "Independent/maximal distinction failed")
    require(set(maximal) == {frozenset({0}), frozenset({1, 2, 3})}, "Star maximal sets changed")
    require(max(map(len, independent)) == 3, "Star maximum cardinality changed")
    require(not any(frozenset({0, i}) in independent for i in (1, 2, 3)),
            "Expected matroid augmentation counterexample")

    # Exhaust all simple graphs on three vertices; none allows every proper
    # subset but excludes only the full triple.
    pairs = list(itertools.combinations(range(3), 2))
    all_subsets = [frozenset(i for i in range(3) if mask & (1 << i)) for mask in range(8)]
    target = {s for s in all_subsets if len(s) < 3}
    for edge_mask in range(8):
        edges = [pair for k, pair in enumerate(pairs) if edge_mask & (1 << k)]
        family = {s for s in all_subsets if not any(set(edge) <= s for edge in edges)}
        require(family != target, "Unexpected ordinary graph representation of a forbidden triple")
    return {"star_independent_subsets": len(independent),
            "star_maximal_subsets": [sorted(s) for s in maximal],
            "graphs_checked_for_forbidden_triple": 8}


def main() -> None:
    result = {
        "status": "PASS",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scope": "Finite checks of greedy examples, set-function properties, and conditional error bounds",
        "stars": check_stars(),
        "toy_weight_greedy_bound": check_weight_greedy_bound(),
        "set_function": check_set_function(),
        "combinatorial_distinctions": check_combinatorial_distinctions(),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
