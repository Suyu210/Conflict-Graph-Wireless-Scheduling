"""Boundary-conditioned improvements of the original single-slot CGWS objective.

Regions share one branch-and-bound kernel and start from unchanged greedy_wdr.
Bounds concern a frozen outside selection, never global optimality. Payload
counts describe hypothetical sufficient statistics; execution is entirely local.
"""
from __future__ import annotations

from dataclasses import dataclass
import operator
from time import perf_counter

import numpy as np

from .algorithms import greedy_wdr
from .config import CONDITIONS, ScenarioConfig
from .graph import ConflictModel
from .metrics import evaluate_solution
from .synthetic import Candidate, PUCCH_SU, PUSCH_SU, PUSCH_MU2


@dataclass(frozen=True)
class BoundaryProblem:
    region: tuple[int, ...]
    outside: tuple[int, ...]
    warm_start: tuple[int, ...]
    effective_weights: np.ndarray
    blocked: np.ndarray
    adjacency: np.ndarray
    soft_penalty: np.ndarray
    incidence: np.ndarray
    outside_load: np.ndarray
    higher_lambda: float
    threshold: float
    payload: dict


@dataclass(frozen=True)
class RegionResult:
    selected: tuple[int, ...]
    conditional_value: float
    old_value: float
    complete: bool
    nodes: int
    upper_bound: float
    gap: float
    stop_reason: str


@dataclass(frozen=True)
class Event:
    elapsed_ms: float
    objective: float
    selected: tuple[int, ...]
    kind: str


@dataclass(frozen=True)
class RegionRecord:
    elapsed_ms: float
    root: int
    region: tuple[int, ...]
    outside: tuple[int, ...]
    before_selected: tuple[int, ...]
    after_selected: tuple[int, ...]
    conditional_old_value: float
    conditional_new_value: float
    conditional_accepted_value: float
    complete: bool
    nodes: int
    upper_bound: float
    gap: float
    accepted: bool
    stop_reason: str
    boundary: dict
    boundary_payload_bytes: int
    feedback_payload_bytes: int


@dataclass(frozen=True)
class BoundaryScheduleResult:
    selected: list[int]
    objective: float
    runtime_ms: float
    events: tuple[Event, ...]
    regions_attempted: int = 0
    regions_completed: int = 0
    nodes: int = 0
    accepted_steps: int = 0
    region_sizes: tuple[int, ...] = ()
    changed_candidates: int = 0
    stop_reason: str = "finished"
    region_records: tuple[RegionRecord, ...] = ()
    initial_wdr_ms: float = 0.0
    initialization_ms: float = 0.0
    preprocessing_ms: float = 0.0
    boundary_payload_bytes: int = 0
    feedback_payload_bytes: int = 0
    actual_network_bytes: int = 0
    deadline_overshoot_ms: float = 0.0
    validation_ms: float = 0.0
    region_build_ms: float = 0.0
    region_solve_ms: float = 0.0
    full_evaluate_ms: float = 0.0


def _indices(indices, n, name):
    result = tuple(operator.index(i) for i in indices)
    if len(set(result)) != len(result) or any(i < 0 or i >= n for i in result):
        raise ValueError(f"{name} must contain distinct candidate positions")
    return tuple(sorted(result))


def _validate(candidates, model, config):
    n = len(candidates)
    if config.condition not in CONDITIONS or config.condition != model.condition:
        raise ValueError("config and model must have the same supported condition")
    for name in ("num_users", "num_prbs", "num_slots"):
        if operator.index(getattr(config, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    for name in ("soft_interference_lambda", "higher_order_lambda", "higher_order_threshold"):
        value = float(getattr(config, name))
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    h, c, p = map(np.asarray, (model.adjacency, model.soft_penalty, model.pressure))
    if any(x.shape != (n, n) for x in (h, c, p)) or h.dtype != np.dtype(bool):
        raise ValueError("model arrays must be square and adjacency must be boolean")
    if (not np.array_equal(h, h.T) or np.any(np.diag(h))
            or not np.isfinite(c).all() or np.any(c < 0)
            or not np.allclose(c, c.T, rtol=0, atol=1e-12) or np.any(np.diag(c))
            or not np.isfinite(p).all() or not np.allclose(p, h.astype(float)+c)):
        raise ValueError("invalid hard, soft, or pressure matrix")
    slots = set()
    for cand in candidates:
        slots.add(cand.slot)
        expected_users = 2 if cand.channel == PUSCH_MU2 else 1
        if (cand.channel not in (PUCCH_SU, PUSCH_SU, PUSCH_MU2)
                or len(cand.users) != expected_users or len(set(cand.users)) != expected_users
                or len(cand.rates) != expected_users
                or any(u < 0 or u >= config.num_users for u in cand.users)
                or cand.slot < 0 or cand.slot >= config.num_slots
                or cand.start_prb < 0 or cand.length <= 0 or cand.end_prb > config.num_prbs
                or not np.isfinite(cand.weight) or cand.weight < 0
                or not np.isfinite(cand.rates).all() or np.any(np.asarray(cand.rates) < 0)):
            raise ValueError("candidate dimensions, channel, resources, or values are invalid")
    if len(slots) > 1:
        raise ValueError("only a single candidate slot is supported")
    users = np.zeros((n, config.num_users), dtype=bool)
    for i, candidate in enumerate(candidates):
        users[i, list(candidate.users)] = True
    starts = np.array([candidate.start_prb for candidate in candidates])
    ends = np.array([candidate.end_prb for candidate in candidates])
    overlaps = (starts[:, None] < ends[None, :]) & (starts[None, :] < ends[:, None])
    expected_hard = users @ users.T
    if config.condition == "hard_binary":
        expected_hard |= overlaps
    np.fill_diagonal(expected_hard, False)
    if not np.array_equal(h, expected_hard):
        raise ValueError("adjacency does not match candidate user/resource constraints")
    pusch = np.array([candidate.is_pusch for candidate in candidates], dtype=bool)
    allowed_soft = (~expected_hard & overlaps & pusch[:, None] & pusch[None, :]
                    & (config.condition != "hard_binary"))
    # Preserve the original lower-triangle check after symmetry validation.
    if np.any((np.tril(c, -1) > 0) & ~allowed_soft):
        raise ValueError("soft penalty is inconsistent with candidate relations")


def _incidence(candidates, config):
    incidence = np.zeros((len(candidates), config.num_prbs), dtype=np.int8)
    for i, candidate in enumerate(candidates):
        if candidate.is_pusch:
            incidence[i, candidate.start_prb:candidate.end_prb] = 1
    return incidence


def _selection(selected, n, adjacency):
    selected = _indices(selected, n, "selected")
    if selected and np.any(adjacency[np.ix_(selected, selected)]):
        raise ValueError("selected candidates must satisfy hard constraints")
    return selected


def _boundary(candidates, model, config, incidence, selected, region):
    outside = tuple(i for i in selected if i not in set(region))
    warm = tuple(i for i in selected if i in set(region))
    m = len(region)
    cross_h = model.adjacency[np.ix_(region, outside)]
    cross_c = model.soft_penalty[np.ix_(region, outside)]
    blocked = cross_h.any(axis=1)
    prices = cross_c.sum(axis=1)
    touched = np.flatnonzero(incidence[list(region)].any(axis=0)) if (
        config.condition == "higher_order" and m) else np.array([], dtype=int)
    local_incidence = incidence[np.ix_(region, touched)].astype(np.int64)
    outside_load = incidence[np.ix_(outside, touched)].sum(axis=0, dtype=np.int64)
    related = (cross_h | (cross_c > 0)).any(axis=0)
    if len(touched):
        related |= incidence[np.ix_(outside, touched)].any(axis=1)
    # IDs: uint32; blocked flags: uint8; external prices: float64;
    # PRB IDs and external loads: uint32. Static model and headers are excluded.
    payload = {"region_candidate_ids": m, "blocked_flags": m,
               "external_soft_prices": m, "prb_ids": len(touched),
               "outside_load_counts": len(touched), "outside_selected_count": len(outside),
               "interacting_outside_count": int(related.sum()),
               "logical_scalar_count": 3*m+2*len(touched),
               "hypothetical_bytes": 13*m+8*len(touched), "actual_network_bytes": 0}
    return BoundaryProblem(region, outside, warm,
        np.array([candidates[i].weight for i in region])-prices, blocked,
        model.adjacency[np.ix_(region, region)], model.soft_penalty[np.ix_(region, region)],
        local_incidence, outside_load,
        config.higher_order_lambda if config.condition == "higher_order" else 0.0,
        config.higher_order_threshold, payload)


def build_boundary(candidates: list[Candidate], model: ConflictModel, config: ScenarioConfig,
                   selected, region) -> BoundaryProblem:
    """Construct sufficient boundary fields for a frozen outside selection.

    All indices refer to list positions, not Candidate.id. MU2 contributes one
    PUSCH action to each covered PRB; PUCCH contributes no aggregate load.
    """
    _validate(candidates, model, config)
    selected = _selection(selected, len(candidates), model.adjacency)
    region = _indices(region, len(candidates), "region")
    return _boundary(candidates, model, config, _incidence(candidates, config), selected, region)


def conditional_value(problem: BoundaryProblem, selected) -> float:
    """Evaluate f_T(X)=F(T union X)-F(T), requiring local feasibility."""
    selected = tuple(selected)
    if len(set(selected)) != len(selected) or any(i not in problem.region for i in selected):
        raise ValueError("local selection must be a unique subset of region positions")
    local = [problem.region.index(i) for i in selected]
    if np.any(problem.blocked[local]) or np.any(problem.adjacency[np.ix_(local, local)]):
        raise ValueError("local selection conflicts with its region or frozen outside")
    value = float(problem.effective_weights[local].sum())
    value -= float(np.triu(problem.soft_penalty[np.ix_(local, local)], 1).sum())
    load = problem.incidence[local].sum(axis=0) if local else np.zeros_like(problem.outside_load)
    value -= problem.higher_lambda * float(np.sum(
        np.maximum(0, problem.outside_load+load-problem.threshold)**2
        - np.maximum(0, problem.outside_load-problem.threshold)**2))
    return value


def solve_boundary(problem: BoundaryProblem, *, node_limit: int = 4096,
                   deadline: float | None = None) -> RegionResult:
    """Branch and bound with retained frontier bounds and an incumbent warm start.

    deadline is an absolute perf_counter time. Nodes count actual popped search
    states. Every node bound drops future nonnegative pair/aggregate interactions:
    f_T(Y)+sum_remaining max(0, marginal_i(T union Y)). Partial searches retain
    max(incumbent, all frontier bounds); a zero remaining gap proves conditional
    optimality only. Bounds are evaluated in floating point without outward rounding.
    """
    node_limit = operator.index(node_limit)
    if node_limit < 0 or (deadline is not None and not np.isfinite(deadline)):
        raise ValueError("node_limit must be nonnegative and deadline finite")
    m = len(problem.region)
    neighbors = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in problem.adjacency]
    old = conditional_value(problem, problem.warm_start)
    best, best_mask = max(0.0, old), 0
    if old >= 0:
        best_mask = sum(1 << problem.region.index(i) for i in problem.warm_start)

    def gains(remaining, chosen, load):
        indices = [i for i in range(m) if remaining & (1 << i)]
        selected = [i for i in range(m) if chosen & (1 << i)]
        g = problem.effective_weights[indices].copy()
        if selected:
            g -= problem.soft_penalty[np.ix_(indices, selected)].sum(axis=1)
        if indices and problem.incidence.shape[1]:
            base = problem.outside_load + load
            extra = np.maximum(0, base[None, :]+problem.incidence[indices]-problem.threshold)**2
            extra -= np.maximum(0, base-problem.threshold)[None, :]**2
            g -= problem.higher_lambda * extra.sum(axis=1)
        return indices, g

    remaining = sum(1 << i for i in range(m) if not problem.blocked[i])
    load = np.zeros_like(problem.outside_load)
    _, g = gains(remaining, 0, load)
    stack = [(remaining, 0, 0.0, load, float(np.maximum(0, g).sum()))]
    nodes, reason = 0, "complete"
    while stack:
        if nodes >= node_limit:
            reason = "node_limit"
            break
        if deadline is not None and perf_counter() >= deadline:
            reason = "time_budget"
            break
        remaining, chosen, value, load, upper = stack.pop()
        nodes += 1
        if upper <= best:
            continue
        if value > best:
            best, best_mask = value, chosen
        if not remaining:
            continue
        indices, g = gains(remaining, chosen, load)
        position = int(np.argmax(g))
        idx, gain = indices[position], float(g[position])
        bit = 1 << idx
        excluded = remaining & ~bit
        bound = value + float(np.maximum(0, np.delete(g, position)).sum())
        if bound > best:
            stack.append((excluded, chosen, value, load, bound))
        if gain > 0:
            included = excluded & ~neighbors[idx]
            next_load = load + problem.incidence[idx]
            next_value = value + gain
            if next_value > best:
                best, best_mask = next_value, chosen | bit
            _, next_g = gains(included, chosen | bit, next_load)
            bound = next_value + float(np.maximum(0, next_g).sum())
            if bound > best:
                stack.append((included, chosen | bit, next_value, next_load, bound))
    frontier = max((state[4] for state in stack), default=best)
    upper = max(best, frontier)
    complete = not stack or upper <= best
    chosen = tuple(problem.region[i] for i in range(m) if best_mask & (1 << i))
    verified = conditional_value(problem, chosen)
    if abs(verified-best) > 1e-8 or verified < old-1e-8:
        raise AssertionError("conditional incumbent check failed")
    upper = max(upper, verified)
    return RegionResult(chosen, verified, old, complete, nodes, upper,
                        max(0.0, upper-verified), "complete" if complete else reason)


def _region(root, selected, adjacency, related, weights, max_size):
    incumbent = set(selected)
    region = {root, *[i for i in selected if adjacency[root, i]]}
    if len(region) > max_size:
        return None
    while len(region) < max_size:
        pool = np.flatnonzero(related[list(region)].any(axis=0))
        pool = [int(i) for i in pool if i not in region]
        pool.sort(key=lambda i: (-int(related[i, list(region)].sum()), -weights[i], i))
        found = False
        for i in pool:
            bundle = {i, *[j for j in incumbent if adjacency[i, j]]} - region
            if len(region)+len(bundle) <= max_size:
                region.update(bundle)
                found = True
                break
        if not found:
            break
    return tuple(sorted(region))


def boundary_local_schedule(candidates: list[Candidate], model: ConflictModel, config: ScenarioConfig,
                            *, policy="guided", max_regions=32, max_region_size=14,
                            node_limit=4096, seed=0, time_budget_ms=None,
                            detailed=True) -> BoundaryScheduleResult:
    """Improve WDR using identical conditional kernels under three root policies.

    The cooperative clock starts at entry, including validation, unchanged WDR,
    preprocessing, region construction, solving and full-objective verification.
    Initialization can overrun a tiny budget; its event retains its real timestamp.
    Later improvements finishing after the deadline are not accepted. A completed
    scan or region budget is not a certificate of global optimality.
    """
    start = perf_counter()
    max_regions, max_region_size, node_limit = map(operator.index, (max_regions, max_region_size, node_limit))
    if policy not in ("guided", "random", "cyclic") or max_regions < 0 or max_region_size < 1 or node_limit < 0:
        raise ValueError("invalid policy or work budgets")
    if time_budget_ms is not None and (not np.isfinite(time_budget_ms) or time_budget_ms < 0):
        raise ValueError("time_budget_ms must be finite and nonnegative")
    deadline = None if time_budget_ms is None else start+time_budget_ms/1000
    validation_start = perf_counter()
    _validate(candidates, model, config)
    validation_ms = (perf_counter()-validation_start)*1000
    seed_result = greedy_wdr(candidates, model)
    selected = tuple(sorted(seed_result.selected))
    evaluation_start = perf_counter()
    objective = evaluate_solution(candidates, list(selected), model, config)["objective"]
    full_evaluate_ms = (perf_counter()-evaluation_start)*1000
    region_build_ms = region_solve_ms = 0.0
    initial_ms = (perf_counter()-start)*1000
    events = [Event(initial_ms, objective, selected, "initial_wdr")]
    records, sizes = [], []
    attempts = completed = nodes = accepted = changed = payload_bytes = feedback_bytes = 0
    preprocessing_ms = 0.0
    reason = "region_limit"
    if deadline is not None and perf_counter() >= deadline:
        reason = "time_budget"
    elif max_regions:
        prep_start = perf_counter()
        incidence = _incidence(candidates, config)
        weights = np.array([c.weight for c in candidates])
        starts = np.array([candidate.start_prb for candidate in candidates])
        ends = np.array([candidate.end_prb for candidate in candidates])
        pusch = np.array([candidate.is_pusch for candidate in candidates], dtype=bool)
        shared_pusch = ((starts[:, None] < ends[None, :])
                        & (starts[None, :] < ends[:, None])
                        & pusch[:, None] & pusch[None, :])
        related = model.adjacency | (model.soft_penalty > 0) | shared_pusch
        np.fill_diagonal(related, False)
        rng = np.random.default_rng(seed)
        attempted_roots = set()
        preprocessing_ms = (perf_counter()-prep_start)*1000
        while attempts < max_regions:
            if deadline is not None and perf_counter() >= deadline:
                reason = "time_budget"
                break
            candidates_left = [i for i in range(len(candidates)) if i not in selected and i not in attempted_roots
                               and 1+int(model.adjacency[i, list(selected)].sum()) <= max_region_size]
            if not candidates_left:
                reason = "scan_exhausted" if attempted_roots else "no_eligible_region"
                break
            region_start = perf_counter()
            if policy == "guided":
                scores = []
                for i in candidates_left:
                    region = tuple(sorted({i, *[j for j in selected if model.adjacency[i, j]]}))
                    boundary = _boundary(candidates, model, config, incidence, selected, region)
                    gain = conditional_value(boundary, (i,))-conditional_value(boundary, boundary.warm_start)
                    scores.append((gain, weights[i], -i))
                root = candidates_left[max(range(len(scores)), key=scores.__getitem__)]
            elif policy == "random":
                root = int(rng.choice(candidates_left))
            else:
                root = candidates_left[0]
            if deadline is not None and perf_counter() >= deadline:
                region_build_ms += (perf_counter()-region_start)*1000
                reason = "time_budget"
                break
            attempted_roots.add(root)
            region = _region(root, selected, model.adjacency, related, weights, max_region_size)
            if region is None:
                continue
            boundary = _boundary(candidates, model, config, incidence, selected, region)
            region_build_ms += (perf_counter()-region_start)*1000
            before = selected
            solve_start = perf_counter()
            answer = solve_boundary(boundary, node_limit=node_limit, deadline=deadline)
            region_solve_ms += (perf_counter()-solve_start)*1000
            proposed = tuple(sorted((*boundary.outside, *answer.selected)))
            evaluation_start = perf_counter()
            metrics = evaluate_solution(candidates, list(proposed), model, config)
            full_evaluate_ms += (perf_counter()-evaluation_start)*1000
            if metrics["conflict_count"] != 0 or len(set(proposed)) != len(proposed):
                raise AssertionError("region search returned an infeasible schedule")
            if abs((metrics["objective"]-objective)-(answer.conditional_value-answer.old_value)) > 1e-7:
                raise AssertionError("boundary objective does not match full evaluator")
            elapsed = (perf_counter()-start)*1000
            on_time = deadline is None or perf_counter() <= deadline
            improve = metrics["objective"] > objective+1e-10
            accept = bool(improve and on_time)
            if accept:
                selected, objective = proposed, metrics["objective"]
                events.append(Event(elapsed, objective, selected, "region_improvement"))
                accepted += 1
                changed += len(set(before).symmetric_difference(selected))
                attempted_roots.clear()
            attempts += 1
            completed += int(answer.complete)
            nodes += answer.nodes
            sizes.append(len(region))
            request_bytes = boundary.payload["hypothetical_bytes"]
            response_bytes = 4*len(answer.selected)
            payload_bytes += request_bytes
            feedback_bytes += response_bytes
            if detailed:
                records.append(RegionRecord(elapsed, root, region, boundary.outside, before, selected,
                    answer.old_value, answer.conditional_value,
                    answer.conditional_value if accept else answer.old_value,
                    answer.complete, answer.nodes, answer.upper_bound, answer.gap, accept,
                    answer.stop_reason, boundary.payload, request_bytes, response_bytes))
            if not on_time:
                reason = "time_budget"
                break
    elapsed = (perf_counter()-start)*1000
    return BoundaryScheduleResult(list(selected), objective, elapsed, tuple(events), attempts, completed,
        nodes, accepted, tuple(sizes), changed, reason, tuple(records), seed_result.runtime_ms,
        initial_ms, preprocessing_ms, payload_bytes, feedback_bytes, 0,
        max(0.0, elapsed-time_budget_ms) if time_budget_ms is not None else 0.0,
        validation_ms, region_build_ms, region_solve_ms, full_evaluate_ms)


def marginal_greedy(candidates: list[Candidate], model: ConflictModel, config: ScenarioConfig,
                    *, priority_noise=0.0, seed=0) -> BoundaryScheduleResult:
    """Greedy positive gains of the true objective; optional priority perturbation.

    Noise changes only positive-gain ordering through fixed lognormal multipliers.
    It never changes objective values, feasibility, or the positive-gain test.
    """
    start = perf_counter()
    if not np.isfinite(priority_noise) or priority_noise < 0:
        raise ValueError("priority_noise must be finite and nonnegative")
    _validate(candidates, model, config)
    incidence = _incidence(candidates, config)
    weights = np.array([c.weight for c in candidates])
    multipliers = np.random.default_rng(seed).lognormal(0, priority_noise, len(candidates))
    active = np.ones(len(candidates), bool)
    loads = np.zeros(config.num_prbs, dtype=int)
    costs = np.zeros(len(candidates))
    selected, events = [], []
    prep_ms = (perf_counter()-start)*1000
    events.append(Event(prep_ms, 0.0, (), "empty"))
    objective = 0.0
    while active.any():
        gains = weights-costs
        if config.condition == "higher_order":
            increment = config.higher_order_lambda*(
                np.maximum(0, loads+1-config.higher_order_threshold)**2
                - np.maximum(0, loads-config.higher_order_threshold)**2)
            gains -= incidence @ increment
        scores = np.where(active & (gains > 0), gains*multipliers, -np.inf)
        idx = int(np.argmax(scores))
        if not np.isfinite(scores[idx]):
            break
        selected.append(idx)
        active[idx] = False
        active[model.adjacency[idx]] = False
        costs += model.soft_penalty[idx]
        loads += incidence[idx]
        objective = evaluate_solution(candidates, selected, model, config)["objective"]
        events.append(Event((perf_counter()-start)*1000, objective, tuple(sorted(selected)), "greedy_addition"))
    return BoundaryScheduleResult(sorted(selected), objective, (perf_counter()-start)*1000, tuple(events),
                                  accepted_steps=len(selected), preprocessing_ms=prep_ms,
                                  stop_reason="no_positive_feasible_gain")
