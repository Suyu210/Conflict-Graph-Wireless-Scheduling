"""Adaptive boundary portfolios and bounded compatibility-graph improvement.

The original batch scheduler remains a separate reference. This module adds a
cheaper portfolio kernel, bounded allocation of extra proposals, and strict
one-for-two exchanges in the compatibility packing. It uses the same objective,
candidate model, WDR seed and proposal random streams.
"""
from __future__ import annotations

from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
import operator
import struct
from time import perf_counter

import numpy as np

from .algorithms import greedy_wdr
from .batch_scheduler import (
    BatchProposal, BatchRegionRecord, BatchRoundRecord, BatchScheduleResult,
    _make_region, compatible_proposals, encode_boundary_request, encode_commit,
    encode_proposal_response,
)
from .boundary_scheduler import (
    BoundaryProblem, Event, _boundary, _incidence, _validate, conditional_value,
)
from .config import ScenarioConfig
from .graph import ConflictModel
from .metrics import evaluate_solution
from .synthetic import Candidate


@dataclass(frozen=True)
class PortfolioResult:
    proposals: tuple[BatchProposal, ...]
    duration_ms: float
    scored_candidates: int


@dataclass(frozen=True)
class PackingResult:
    proposals: tuple[BatchProposal, ...]
    initial_gain: float
    final_gain: float
    pair_checks: int
    improvements: int
    duration_ms: float


@dataclass(frozen=True)
class RegionAllocationRecord:
    round_id: int
    region_id: int
    upper_gain: float
    pilot_best_gain: float
    final_best_gain: float
    proposals: int
    bound_closed: bool


@dataclass(frozen=True)
class AdaptiveBatchScheduleResult(BatchScheduleResult):
    allocation: str = "adaptive"
    packing: str = "exchange"
    pilot_ms: float = 0.0
    refinement_ms: float = 0.0
    packing_ms: float = 0.0
    allocation_ms: float = 0.0
    pilot_proposals: int = 0
    refinement_proposals: int = 0
    refined_regions: int = 0
    packing_improvements: int = 0
    packing_pair_checks: int = 0
    proposals_per_round: tuple[int, ...] = ()
    deadline_guard_stops: int = 0
    supplemental_request_messages: int = 0
    supplemental_request_bytes: int = 0
    upper_gain_bounds: tuple[float, ...] = ()
    worker_exchange_waves: int = 0
    bound_closed_regions: int = 0
    region_allocation_records: tuple[RegionAllocationRecord, ...] = ()


def encode_refinement_request(*, round_id: int, region_id: int,
                              proposal_offset: int, num_proposals: int) -> bytes:
    """20-byte cached-boundary request: version, round, region, offset, count.

    The initial request already identifies the seed, local root and complete
    boundary. The same round/region cache entry must remain valid until commit.
    """
    return struct.pack("<IIIII", 1, round_id, region_id, proposal_offset, num_proposals)


def conditional_gain_upper_bound(problem: BoundaryProblem) -> float:
    """A hard-clique-cover upper bound on the best conditional single gain.

    Unblocked positive effective weights are partitioned into hard cliques.
    At most one vertex per clique can be selected. Dropping nonnegative soft
    and aggregate penalties leaves an upper bound. Reaching it certifies the
    best local value, not that all lower-gain alternatives lack packing value.
    """
    eligible = sorted((int(i) for i in np.flatnonzero(
        ~problem.blocked & (problem.effective_weights > 0))),
        key=lambda i: (-float(problem.effective_weights[i]), i))
    cliques: list[list[int]] = []
    maxima = []
    for idx in eligible:
        for group in cliques:
            if problem.adjacency[idx, group].all():
                group.append(idx)
                break
        else:
            cliques.append([idx])
            maxima.append(float(problem.effective_weights[idx]))
    return max(0., sum(maxima)-conditional_value(problem, problem.warm_start))


def generate_portfolio(problem: BoundaryProblem, root: int, region_id: int,
                       round_id: int, seed: int, proposal_ids, touched_resources,
                       num_resources: int, deadline: float | None = None) -> PortfolioResult:
    """Generate original batch trajectories using global, prefix-stable IDs.

    The final conditional values, removed/added masks and resource deltas are
    evaluated in arrays. This avoids one set construction and one complete
    conditional evaluator per proposal. Split ID batches preserve each stream.
    """
    start = perf_counter()
    proposal_ids = tuple(operator.index(i) for i in proposal_ids)
    if len(set(proposal_ids)) != len(proposal_ids) or any(i < 0 for i in proposal_ids):
        raise ValueError("proposal IDs must be distinct and nonnegative")
    if not proposal_ids:
        return PortfolioResult((), (perf_counter()-start)*1000, 0)
    m, k = len(problem.region), len(proposal_ids)
    chosen = np.zeros((k, m), dtype=bool)
    multipliers = np.ones((k, m), dtype=float)
    root_local = problem.region.index(root)
    warm_local = np.array([problem.region.index(i) for i in problem.warm_start], dtype=int)
    warm_mask = np.zeros(m, dtype=bool)
    warm_mask[warm_local] = True
    for row, pid in enumerate(proposal_ids):
        if pid == 0:
            continue
        rng = np.random.default_rng(np.random.SeedSequence([seed, round_id, root, pid]))
        if pid == 1:
            if not problem.blocked[root_local]:
                chosen[row, root_local] = True
        else:
            multipliers[row] = rng.lognormal(0, .45+.2*(pid % 4), m)
            if pid % 3 == 2:
                chosen[row, warm_local[rng.random(len(warm_local)) < .5]] = True
            elif pid % 3 == 0:
                eligible = np.flatnonzero(~problem.blocked)
                if len(eligible):
                    chosen[row, int(rng.choice(eligible))] = True
    chosen[:, problem.blocked] = False
    costs = chosen.astype(float) @ problem.soft_penalty
    loads = chosen.astype(np.int64) @ problem.incidence
    active = (~chosen & ~problem.blocked[None, :]
              & ((chosen.astype(np.int64) @ problem.adjacency.astype(np.int64)) == 0))
    scored = 0
    for _ in range(m):
        if deadline is not None and perf_counter() >= deadline:
            break
        if not active.any():
            break
        gains = problem.effective_weights[None, :]-costs
        if problem.higher_lambda and problem.incidence.shape[1]:
            base = problem.outside_load[None, :]+loads
            increments = problem.higher_lambda*(
                np.maximum(0, base+1-problem.threshold)**2
                - np.maximum(0, base-problem.threshold)**2)
            gains = gains-increments @ problem.incidence.T
        scored += k*m
        scores = np.where(active & (gains > 1e-12), gains*multipliers, -np.inf)
        best = np.argmax(scores, axis=1)
        rows = np.flatnonzero(np.isfinite(scores[np.arange(k), best]))
        if not len(rows):
            break
        cols = best[rows]
        chosen[rows, cols] = True
        active[rows, cols] = False
        active[rows] &= ~problem.adjacency[cols]
        costs[rows] += problem.soft_penalty[cols]
        loads[rows] += problem.incidence[cols]
        active[~np.isfinite(scores[np.arange(k), best])] = False
    numeric = chosen.astype(float)
    values = (numeric*problem.effective_weights[None, :]).sum(axis=1)
    values -= .5*(numeric*costs).sum(axis=1)
    if problem.higher_lambda and problem.incidence.shape[1]:
        values -= problem.higher_lambda*(
            np.maximum(0, problem.outside_load[None, :]+loads-problem.threshold)**2
            - np.maximum(0, problem.outside_load-problem.threshold)[None, :]**2).sum(axis=1)
    old_value = conditional_value(problem, problem.warm_start)
    old_load = (problem.incidence[warm_local].sum(axis=0, dtype=np.int64)
                if len(warm_local) else np.zeros(len(touched_resources), dtype=np.int64))
    load_deltas = np.zeros((k, num_resources), dtype=np.int64)
    if len(touched_resources):
        load_deltas[:, list(touched_resources)] = loads-old_load[None, :]
    region = np.asarray(problem.region)
    removed = warm_mask[None, :] & ~chosen
    added = ~warm_mask[None, :] & chosen
    proposals = tuple(BatchProposal(region_id, pid,
        tuple(int(i) for i in region[removed[row]]),
        tuple(int(i) for i in region[added[row]]), float(values[row]-old_value),
        tuple(int(x) for x in load_deltas[row]))
        for row, pid in enumerate(proposal_ids))
    return PortfolioResult(proposals, (perf_counter()-start)*1000, scored)


def pack_compatible_proposals(proposals, model: ConflictModel, *, packing="exchange",
                             pair_limit=4096, commit_limit=None,
                             deadline: float | None = None) -> PackingResult:
    """Start from the original greedy packing, then make strict one-for-two moves.

    Pair tests across all passes are capped. Each accepted move increases both
    total gain and selected cardinality; at most Q-|A0| moves can occur. A cache
    avoids repeated compatibility checks. This is a bounded packing heuristic.
    """
    start = perf_counter()
    pair_limit = operator.index(pair_limit)
    if packing not in ("greedy", "exchange") or pair_limit < 0:
        raise ValueError("invalid packing policy or pair limit")
    if commit_limit is not None and operator.index(commit_limit) < 1:
        raise ValueError("commit_limit must be positive or None")
    ordered = sorted((p for p in proposals if p.gain > 1e-10),
                     key=lambda p: (-p.gain, p.region_id, p.proposal_id))
    unique, signatures = [], set()
    for proposal in ordered:
        signature = (proposal.removed, proposal.added)
        if signature not in signatures:
            unique.append(proposal)
            signatures.add(signature)
    cache = {}
    def compatible(i, j):
        key = (min(i, j), max(i, j))
        if key not in cache:
            cache[key] = compatible_proposals(unique[i], unique[j], model)
        return cache[key]
    selected = []
    for i in range(len(unique)):
        if all(compatible(i, j) for j in selected):
            selected.append(i)
            if commit_limit is not None and len(selected) >= commit_limit:
                break
    initial_gain = sum(unique[i].gain for i in selected)
    checks = improvements = 0
    if packing == "exchange":
        while checks < pair_limit and selected and (
                commit_limit is None or len(selected) < commit_limit):
            if deadline is not None and perf_counter() >= deadline:
                break
            available = [i for i in range(len(unique)) if i not in selected]
            conflicts = {i: tuple(j for j in selected if not compatible(i, j))
                         for i in available}
            best_move, best_delta = None, 1e-10
            exhausted = False
            for out in selected:
                eligible = [i for i in available if not conflicts[i] or conflicts[i] == (out,)]
                for p, first in enumerate(eligible):
                    for second in eligible[p+1:]:
                        if checks >= pair_limit or (deadline is not None and perf_counter() >= deadline):
                            exhausted = True
                            break
                        checks += 1
                        delta = unique[first].gain+unique[second].gain-unique[out].gain
                        if delta > best_delta and compatible(first, second):
                            best_move, best_delta = (out, first, second), delta
                    if exhausted:
                        break
                if exhausted:
                    break
            if best_move is None:
                break
            out, first, second = best_move
            selected = [i for i in selected if i != out]+[first, second]
            selected.sort()
            improvements += 1
            if exhausted:
                break
    result = tuple(unique[i] for i in selected)
    final_gain = sum(p.gain for p in result)
    if final_gain < initial_gain-1e-10:
        raise AssertionError("packing refinement reduced gain")
    return PackingResult(result, initial_gain, final_gain, checks, improvements,
                         (perf_counter()-start)*1000)


def _refinement_order(answers, bounds):
    """Exploit observed improvements and reserve half the shortlist for exploration."""
    eligible = []
    for region_id, answer in enumerate(answers):
        best = max((p.gain for p in answer.proposals), default=0.)
        gap = max(0., bounds[region_id]-max(0., best))
        if gap > 1e-9:
            novelty = len({(p.removed, p.added) for p in answer.proposals})
            eligible.append((region_id, max(0., best), novelty, gap))
    slots = min(len(eligible), (len(answers)+1)//2)
    exploit_slots = (slots+1)//2
    exploit = sorted(eligible, key=lambda row: (-row[1], -row[2], -row[3], row[0]))
    chosen = [row[0] for row in exploit[:exploit_slots]]
    explore = sorted((row for row in eligible if row[0] not in chosen),
                     key=lambda row: (-row[3], -row[2], row[0]))
    chosen.extend(row[0] for row in explore[:slots-len(chosen)])
    return chosen



def adaptive_boundary_batch_schedule(candidates: list[Candidate], model: ConflictModel,
                            config: ScenarioConfig, *, max_rounds=4,
                            max_regions_per_round=8, max_region_size=16,
                            num_proposals=8, seed=0, time_budget_ms=None,
                            backend="serial", executor: Executor | None = None,
                            max_workers=None, commit_limit=None,
                            share_boundary=True, detailed=True,
                            allocation="adaptive", packing="exchange",
                            pilot_proposals=2, proposal_budget_per_round=None,
                            packing_pair_limit=4096, deadline_guard=True
                            ) -> AdaptiveBatchScheduleResult:
    """Bounded allocation and packing over the original boundary proposal family.

    Fixed allocation reproduces K proposal streams per region. Adaptive first
    runs min(pilot,K), then refines at most ceil(R/2) regions; half the shortlist
    exploits observed gains and the rest explores remaining clique-bound gaps.
    The explicit per-round cap includes pilot and refinement proposals. A zero
    local gap stops extra search for local value, without a batch-optimality claim.

    All timing includes original validation and WDR, request encoding, worker
    completion, packing and full objective verification. A cooperative deadline
    guard may skip refinement using measured pilot cost and evaluation reserve.
    Static model caches and locally encoded protocol bytes are not network traffic.
    """
    start = perf_counter()
    max_rounds, max_regions_per_round, max_region_size, num_proposals, seed, pilot_proposals = map(
        operator.index, (max_rounds, max_regions_per_round, max_region_size,
                         num_proposals, seed, pilot_proposals))
    if (max_rounds < 0 or max_regions_per_round < 0 or max_region_size < 1
            or num_proposals < 1 or pilot_proposals < 1 or seed < 0 or seed >= 2**64):
        raise ValueError("invalid work budgets or seed")
    if allocation not in ("fixed", "adaptive") or packing not in ("greedy", "exchange"):
        raise ValueError("invalid allocation or packing policy")
    cap = max_regions_per_round*num_proposals if proposal_budget_per_round is None else operator.index(
        proposal_budget_per_round)
    packing_pair_limit = operator.index(packing_pair_limit)
    if cap < 0 or packing_pair_limit < 0:
        raise ValueError("proposal and packing budgets must be nonnegative")
    if backend not in ("serial", "thread") or (executor is not None and backend != "thread"):
        raise ValueError("invalid executor backend")
    if max_workers is not None and operator.index(max_workers) < 1:
        raise ValueError("max_workers must be positive")
    if commit_limit is not None:
        commit_limit = operator.index(commit_limit)
        if commit_limit < 1:
            raise ValueError("commit_limit must be positive or None")
    if time_budget_ms is not None and (not np.isfinite(time_budget_ms) or time_budget_ms < 0):
        raise ValueError("time_budget_ms must be finite and nonnegative")
    deadline = None if time_budget_ms is None else start+time_budget_ms/1000
    mark = perf_counter()
    _validate(candidates, model, config)
    validation_ms = (perf_counter()-mark)*1000
    warm = greedy_wdr(candidates, model)
    selected = tuple(sorted(warm.selected))
    mark = perf_counter()
    objective = float(evaluate_solution(candidates, list(selected), model, config)["objective"])
    full_evaluate_ms = (perf_counter()-mark)*1000
    initialization_ms = (perf_counter()-start)*1000
    events = [Event(initialization_ms, objective, selected, "initial_wdr")]
    counts = dict(rounds=0, regions_attempted=0, proposals=0, scored_candidates=0,
                  accepted_steps=0, changed_candidates=0, request_messages=0,
                  response_messages=0, commit_messages=0, request_bytes=0,
                  response_bytes=0, commit_bytes=0)
    times = dict(preprocessing_ms=0., construction_ms=0., kernel_ms=0.,
                 arbitration_ms=0., communication_encode_ms=0.)
    extra = dict(pilot_ms=0., refinement_ms=0., packing_ms=0., allocation_ms=0.,
                 pilot_proposals=0, refinement_proposals=0, refined_regions=0,
                 packing_improvements=0, packing_pair_checks=0,
                 deadline_guard_stops=0, supplemental_request_messages=0,
                 supplemental_request_bytes=0, worker_exchange_waves=0, bound_closed_regions=0)
    sizes, batch_sizes, worker_durations, records, round_records = [], [], [], [], []
    per_round, all_bounds, allocation_records = [], [], []
    static_model_bytes = 0
    reason = "round_limit"
    owned_executor, pool = None, executor
    previous_round_cost_ms = 0.
    try:
        if deadline is not None and perf_counter() >= deadline:
            reason = "time_budget"
        elif max_rounds and max_regions_per_round and cap and candidates:
            mark = perf_counter()
            incidence = _incidence(candidates, config)
            weights = np.array([c.weight for c in candidates], dtype=float)
            related = model.adjacency | (model.soft_penalty > 0)
            if config.condition == "higher_order" and config.higher_order_lambda:
                related |= (incidence.astype(np.int64) @ incidence.T.astype(np.int64)) > 0
            np.fill_diagonal(related, False)
            static_model_bytes = 9*len(candidates)**2+incidence.size+12*len(candidates)
            attempted_roots = set()
            times["preprocessing_ms"] = (perf_counter()-mark)*1000
            if backend == "thread" and pool is None:
                owned_executor = ThreadPoolExecutor(max_workers=max_workers)
                pool = owned_executor
            for round_id in range(max_rounds):
                round_start = perf_counter()
                if deadline is not None and perf_counter() >= deadline:
                    reason = "time_budget"
                    break
                if (deadline_guard and deadline is not None and previous_round_cost_ms
                        and (deadline-perf_counter())*1000 < .6*previous_round_cost_ms+full_evaluate_ms):
                    extra["deadline_guard_stops"] += 1
                    reason = "deadline_guard"
                    break
                mark = perf_counter()
                selected_mask = np.zeros(len(candidates), dtype=bool)
                selected_mask[list(selected)] = True
                blocker_count = model.adjacency @ selected_mask.astype(np.int64)
                blocker_weights = model.adjacency @ (selected_mask*weights)
                external_prices = model.soft_penalty @ selected_mask.astype(float)
                add_cost = remove_saving = np.zeros(len(candidates))
                if config.condition == "higher_order" and config.higher_order_lambda:
                    load = incidence[list(selected)].sum(axis=0, dtype=np.int64)
                    g = np.maximum(0, load-config.higher_order_threshold)**2
                    plus = np.maximum(0, load+1-config.higher_order_threshold)**2-g
                    minus = g-np.maximum(0, load-1-config.higher_order_threshold)**2
                    add_cost = config.higher_order_lambda*(incidence @ plus)
                    remove_saving = config.higher_order_lambda*(incidence @ minus)
                scores = np.where(selected_mask, external_prices+remove_saving-weights,
                                  weights-blocker_weights-external_prices-add_cost)
                roots = [i for i in range(len(candidates)) if i not in attempted_roots
                         and 1+int(blocker_count[i]) <= max_region_size]
                roots.sort(key=lambda i: (-float(scores[i]), -float(weights[i]), i))
                jobs, seen, covered = [], set(), set()
                initial_k = num_proposals if allocation == "fixed" else min(pilot_proposals, num_proposals)
                region_limit = min(max_regions_per_round, max(1, cap//initial_k))
                for spread in (True, False):
                    for root in roots:
                        if len(jobs) >= region_limit:
                            break
                        if root in attempted_roots or (spread and root in covered):
                            continue
                        attempted_roots.add(root)
                        region = _make_region(root, selected, model.adjacency, related, weights, max_region_size)
                        if region is None or region in seen:
                            continue
                        seen.add(region)
                        covered.update(region)
                        boundary = _boundary(candidates, model, config, incidence, selected, region)
                        touched = (tuple(int(r) for r in np.flatnonzero(incidence[list(region)].any(axis=0)))
                                   if config.condition == "higher_order" else ())
                        jobs.append((root, boundary, touched))
                        if deadline is not None and perf_counter() >= deadline:
                            break
                    if len(jobs) >= region_limit or (deadline is not None and perf_counter() >= deadline):
                        break
                times["construction_ms"] += (perf_counter()-mark)*1000
                if not jobs:
                    reason = "scan_exhausted"
                    break
                if deadline is not None and perf_counter() >= deadline:
                    reason = "time_budget"
                    break
                requests, responses = [0]*len(jobs), [0]*len(jobs)
                worker_by_region = [0.]*len(jobs)
                generated_count = 0

                def run_stage(assignments, refinement):
                    nonlocal generated_count
                    extra["worker_exchange_waves"] += 1
                    mark = perf_counter()
                    for region_id, ids in assignments:
                        root, boundary, touched = jobs[region_id]
                        if refinement and share_boundary:
                            packets = [encode_refinement_request(round_id=round_id, region_id=region_id,
                                proposal_offset=ids[0], num_proposals=len(ids))]
                            extra["supplemental_request_messages"] += 1
                            extra["supplemental_request_bytes"] += len(packets[0])
                        else:
                            offsets = (ids[0],) if share_boundary else ids
                            packets = [encode_boundary_request(boundary, root=root, round_id=round_id,
                                region_id=region_id, num_proposals=len(ids) if share_boundary else 1,
                                seed=seed, touched_resources=touched, proposal_offset=offset)
                                for offset in offsets]
                        byte_count = sum(map(len, packets))
                        requests[region_id] += byte_count
                        counts["request_bytes"] += byte_count
                        counts["request_messages"] += len(packets)
                    times["communication_encode_ms"] += (perf_counter()-mark)*1000
                    mark = perf_counter()
                    arguments = [(jobs[rid][1], jobs[rid][0], rid, round_id, seed, ids,
                                  jobs[rid][2], config.num_prbs, deadline) for rid, ids in assignments]
                    if pool is None:
                        stage_answers = [generate_portfolio(*args) for args in arguments]
                    else:
                        futures = [pool.submit(generate_portfolio, *args) for args in arguments]
                        stage_answers = [future.result() for future in futures]
                    elapsed = (perf_counter()-mark)*1000
                    times["kernel_ms"] += elapsed
                    extra["refinement_ms" if refinement else "pilot_ms"] += elapsed
                    mark = perf_counter()
                    for (region_id, ids), answer in zip(assignments, stage_answers):
                        generated_count += len(answer.proposals)
                        counts["proposals"] += len(answer.proposals)
                        counts["scored_candidates"] += answer.scored_candidates
                        extra["refinement_proposals" if refinement else "pilot_proposals"] += len(answer.proposals)
                        worker_by_region[region_id] += answer.duration_ms
                        worker_durations.append(answer.duration_ms)
                        if share_boundary:
                            packets = [encode_proposal_response(answer.proposals,
                                       round_id=round_id, region_id=region_id)]
                        else:
                            packets = [encode_proposal_response([p], round_id=round_id,
                                       region_id=region_id) for p in answer.proposals]
                        byte_count = sum(map(len, packets))
                        responses[region_id] += byte_count
                        counts["response_bytes"] += byte_count
                        counts["response_messages"] += len(packets)
                    times["communication_encode_ms"] += (perf_counter()-mark)*1000
                    return stage_answers


                remaining = cap
                assignments = []
                for region_id in range(len(jobs)):
                    lanes = min(initial_k, remaining)
                    if lanes:
                        assignments.append((region_id, tuple(range(lanes))))
                        remaining -= lanes
                answers = run_stage(assignments, False)
                pilot_best = [max(0., max((p.gain for p in answer.proposals), default=0.))
                              for answer in answers]
                bounds = []
                if allocation == "adaptive" and initial_k < num_proposals and remaining:
                    mark = perf_counter()
                    bounds = [conditional_gain_upper_bound(boundary) for _, boundary, _ in jobs]
                    extra["bound_closed_regions"] += sum(
                        upper-best <= 1e-9 for upper, best in zip(bounds, pilot_best))
                    shortlist = _refinement_order(answers, bounds)
                    refinements = []
                    for region_id in shortlist:
                        first = len(answers[region_id].proposals)
                        lanes = min(num_proposals-first, remaining)
                        if not lanes:
                            continue
                        predicted_ms = max(.05, answers[region_id].duration_ms)*lanes/max(1, first)
                        reserve_ms = max(.2, full_evaluate_ms/max(1, counts["rounds"]+1))
                        queued_ms = sum(max(.05, answers[rid].duration_ms)*len(ids)
                                        /max(1, len(answers[rid].proposals)) for rid, ids in refinements)
                        if (deadline_guard and deadline is not None
                                and (deadline-perf_counter())*1000 < 1.25*(predicted_ms+queued_ms)+reserve_ms):
                            extra["deadline_guard_stops"] += 1
                            continue
                        refinements.append((region_id, tuple(range(first, first+lanes))))
                        remaining -= lanes
                    extra["allocation_ms"] += (perf_counter()-mark)*1000
                    if refinements:
                        refined = run_stage(refinements, True)
                        extra["refined_regions"] += len(refinements)
                        for (region_id, _), answer in zip(refinements, refined):
                            pilot = answers[region_id]
                            answers[region_id] = PortfolioResult(pilot.proposals+answer.proposals,
                                pilot.duration_ms+answer.duration_ms,
                                pilot.scored_candidates+answer.scored_candidates)
                all_bounds.extend(bounds)
                counts["rounds"] += 1
                counts["regions_attempted"] += len(jobs)
                per_round.append(generated_count)
                sizes.extend(len(boundary.region) for _, boundary, _ in jobs)
                packed = pack_compatible_proposals(
                    [p for answer in answers for p in answer.proposals], model, packing=packing,
                    pair_limit=packing_pair_limit, commit_limit=commit_limit, deadline=deadline)
                times["arbitration_ms"] += packed.duration_ms
                extra["packing_ms"] += packed.duration_ms
                extra["packing_improvements"] += packed.improvements
                extra["packing_pair_checks"] += packed.pair_checks
                accepted = list(packed.proposals)
                before = objective
                predicted_gain = sum(p.gain for p in accepted)
                on_time = deadline is None or perf_counter() < deadline
                if accepted and on_time:
                    removed = {i for p in accepted for i in p.removed}
                    added = {i for p in accepted for i in p.added}
                    proposed = tuple(sorted((set(selected)-removed) | added))
                    mark = perf_counter()
                    metrics = evaluate_solution(candidates, list(proposed), model, config)
                    full_evaluate_ms += (perf_counter()-mark)*1000
                    if metrics["conflict_count"] != 0:
                        raise AssertionError("compatible adaptive batch violated hard feasibility")
                    if not np.isclose(metrics["objective"]-objective, predicted_gain, rtol=1e-9, atol=1e-8):
                        raise AssertionError("adaptive batch conditional gains did not add")
                    if metrics["objective"] <= objective:
                        raise AssertionError("adaptive batch did not improve original objective")
                    accepted_at = perf_counter()
                    on_time = deadline is None or accepted_at <= deadline
                    if on_time:
                        selected, objective = proposed, float(metrics["objective"])
                        counts["accepted_steps"] += len(accepted)
                        counts["changed_candidates"] += len(removed)+len(added)
                        batch_sizes.append(len(accepted))
                        attempted_roots.clear()
                        events.append(Event((accepted_at-start)*1000, objective, selected, "adaptive_batch"))
                        mark = perf_counter()
                        packet = encode_commit(accepted, round_id=round_id)
                        recipients = len({p.region_id for p in accepted})
                        counts["commit_messages"] += recipients
                        counts["commit_bytes"] += len(packet)*recipients
                        times["communication_encode_ms"] += (perf_counter()-mark)*1000
                if not on_time:
                    accepted, predicted_gain = [], 0.
                if detailed:
                    for region_id, ((root, boundary, _), answer) in enumerate(zip(jobs, answers)):
                        records.append(BatchRegionRecord(round_id, root, boundary.region,
                            tuple(p.gain for p in answer.proposals),
                            tuple(p.proposal_id for p in accepted if p.region_id == region_id),
                            worker_by_region[region_id], requests[region_id], responses[region_id]))
                        if bounds:
                            allocation_records.append(RegionAllocationRecord(round_id, region_id,
                                bounds[region_id], pilot_best[region_id],
                                max(0., max((p.gain for p in answer.proposals), default=0.)),
                                len(answer.proposals), bounds[region_id]-pilot_best[region_id] <= 1e-9))
                    round_records.append(BatchRoundRecord(round_id, before, objective, predicted_gain,
                        tuple(accepted), len(jobs), (perf_counter()-start)*1000))
                previous_round_cost_ms = (perf_counter()-round_start)*1000
                if not on_time:
                    reason = "time_budget"
                    break
        elif not candidates:
            reason = "empty"
    finally:
        if owned_executor is not None:
            owned_executor.shutdown(wait=True)
    elapsed = (perf_counter()-start)*1000
    return AdaptiveBatchScheduleResult(list(selected), objective, elapsed, tuple(events),
        **counts, **times, **extra, batch_sizes=tuple(batch_sizes), region_sizes=tuple(sizes),
        stop_reason=reason, validation_ms=validation_ms, initial_wdr_ms=warm.runtime_ms,
        initialization_ms=initialization_ms, full_evaluate_ms=full_evaluate_ms,
        worker_durations_ms=tuple(worker_durations),
        communication_bytes=counts["request_bytes"]+counts["response_bytes"]+counts["commit_bytes"],
        static_model_bytes=static_model_bytes, actual_network_bytes=0,
        deadline_overshoot_ms=max(0., elapsed-time_budget_ms) if time_budget_ms is not None else 0.,
        region_records=tuple(records), round_records=tuple(round_records), backend=backend,
        share_boundary=bool(share_boundary), allocation=allocation, packing=packing,
        proposals_per_round=tuple(per_round), upper_gain_bounds=tuple(all_bounds),
        region_allocation_records=tuple(allocation_records))
