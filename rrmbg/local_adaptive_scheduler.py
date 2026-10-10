"""Prepared boundary reuse and worker-local adaptive portfolios.

Central coordination is a cache-only semantic control for the previous adaptive
scheduler. Local coordination assigns quotas before dispatch: each worker uses
its own bound gap to refine, and returns once. All caches are round-scoped.
"""
from __future__ import annotations

from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
import operator
import struct
from time import perf_counter

import numpy as np

from .algorithms import greedy_wdr
from .adaptive_batch_scheduler import (
    AdaptiveBatchScheduleResult, PortfolioResult, RegionAllocationRecord,
    _refinement_order, encode_refinement_request, pack_compatible_proposals,
)
from .batch_scheduler import (
    BatchProposal, BatchRegionRecord, BatchRoundRecord, _make_region,
    encode_boundary_request, encode_commit, encode_proposal_response,
)
from .boundary_scheduler import (
    BoundaryProblem, Event, _boundary, _incidence, _validate, conditional_value,
)
from .config import ScenarioConfig
from .graph import ConflictModel
from .metrics import evaluate_solution
from .synthetic import Candidate


@dataclass(frozen=True)
class PreparedBoundary:
    problem: BoundaryProblem
    root: int
    touched_resources: tuple[int, ...]
    num_resources: int
    warm_local: np.ndarray
    warm_mask: np.ndarray
    old_value: float
    old_load: np.ndarray
    int_adjacency: np.ndarray
    region_array: np.ndarray
    upper_gain: float


@dataclass(frozen=True)
class LocalWorkerResult:
    proposals: tuple[BatchProposal, ...]
    duration_ms: float
    scored_candidates: int
    pilot_proposals: int
    refinement_proposals: int
    pilot_ms: float
    refinement_ms: float
    pilot_best_gain: float
    bound_closed: bool
    guard_stopped: bool
    transmitted_proposals: tuple[BatchProposal, ...]


@dataclass(frozen=True)
class QuotaRecord:
    round_id: int
    region_id: int
    quota: int
    generated: int
    transmitted: int


@dataclass(frozen=True)
class WireProposalRecord:
    region_id: int
    proposal_id: int
    removed: tuple[int, ...]
    added: tuple[int, ...]
    gain: float


@dataclass(frozen=True)
class ProposalTransmissionRecord:
    round_id: int
    region_id: int
    quota: int
    generated: tuple[WireProposalRecord, ...]
    transmitted: tuple[WireProposalRecord, ...]
    request_packets: int
    response_packets: int
    request_bytes: int
    response_bytes: int


@dataclass(frozen=True)
class LocalAdaptiveScheduleResult(AdaptiveBatchScheduleResult):
    coordination: str = "local"
    response_compaction: bool = True
    preparation_calls: int = 0
    preparation_ms: float = 0.0
    incumbent_value_evaluations: int = 0
    cache_reuses: int = 0
    generated_proposals: int = 0
    transmitted_proposals: int = 0
    quota_records: tuple[QuotaRecord, ...] = ()
    proposal_transmission_records: tuple[ProposalTransmissionRecord, ...] = ()


def prepare_boundary(problem: BoundaryProblem, root: int, touched_resources,
                     num_resources: int) -> PreparedBoundary:
    """Prepare immutable local state once for one region and one frozen round."""
    warm_local = np.array([problem.region.index(i) for i in problem.warm_start], dtype=int)
    warm_mask = np.zeros(len(problem.region), dtype=bool)
    warm_mask[warm_local] = True
    old_value = conditional_value(problem, problem.warm_start)
    old_load = (problem.incidence[warm_local].sum(axis=0, dtype=np.int64)
                if len(warm_local) else np.zeros(len(touched_resources), dtype=np.int64))
    eligible = sorted((int(i) for i in np.flatnonzero(
        ~problem.blocked & (problem.effective_weights > 0))),
        key=lambda i: (-float(problem.effective_weights[i]), i))
    cliques, maxima = [], []
    for idx in eligible:
        for group in cliques:
            if problem.adjacency[idx, group].all():
                group.append(idx)
                break
        else:
            cliques.append([idx])
            maxima.append(float(problem.effective_weights[idx]))
    return PreparedBoundary(problem, root, tuple(touched_resources), num_resources,
        warm_local, warm_mask, old_value, old_load, problem.adjacency.astype(np.int64),
        np.asarray(problem.region), max(0., sum(maxima)-old_value))


def compact_proposals(proposals) -> tuple[BatchProposal, ...]:
    """Losslessly compact a completed packing pool, with the original tie order.

    Central pilot novelty and offset allocation must use the complete stream;
    this routine is applied only after a local worker finishes its allocation.
    """
    ordered = sorted((p for p in proposals if p.gain > 1e-10),
                     key=lambda p: (-p.gain, p.region_id, p.proposal_id))
    kept, seen = [], set()
    for proposal in ordered:
        key = (proposal.removed, proposal.added)
        if key not in seen:
            kept.append(proposal)
            seen.add(key)
    return tuple(kept)


def allocate_quotas(num_regions: int, num_proposals: int, pilot_proposals: int,
                    proposal_budget: int | None = None) -> tuple[int, ...]:
    """Balanced deterministic quotas bounded by both K and a round-wide cap.

    Default total is p*J+(K-p)*ceil(J/2), where p=min(pilot,K). Lower explicit
    caps remain binding. Remaining units are assigned round-robin in root order.
    """
    j, k, p = map(operator.index, (num_regions, num_proposals, pilot_proposals))
    if j < 0 or k < 1 or p < 1:
        raise ValueError("invalid quota dimensions")
    p = min(p, k)
    default = p*j+(k-p)*((j+1)//2)
    budget = default if proposal_budget is None else min(default, operator.index(proposal_budget))
    if budget < 0:
        raise ValueError("proposal budget must be nonnegative")
    quota = [0]*j
    for _ in range(k):
        for rid in range(j):
            if budget <= 0:
                return tuple(quota)
            quota[rid] += 1
            budget -= 1
    return tuple(quota)


def encode_local_request(prepared: PreparedBoundary, *, round_id: int, region_id: int,
                         seed: int, quota: int, pilot_proposals: int,
                         response_compaction: bool = True) -> bytes:
    """48+14m+8r bytes: old boundary request plus three uint32 policy fields.

    The original K field carries the preassigned quota. Trailer: local policy
    version 2, pilot size and response-compaction flag. No later request is needed.
    """
    return encode_boundary_request(prepared.problem, root=prepared.root, round_id=round_id,
        region_id=region_id, num_proposals=quota, seed=seed,
        touched_resources=prepared.touched_resources) + struct.pack(
            "<III", 2, min(pilot_proposals, quota), bool(response_compaction))


def run_local_worker(prepared: PreparedBoundary, region_id: int, round_id: int,
                     seed: int, quota: int, pilot_proposals: int,
                     deadline: float | None = None, deadline_guard=True,
                     response_compaction=True) -> LocalWorkerResult:
    """One worker decides its own refinement from the local conditional bound."""
    start = perf_counter()
    pilot_count = min(quota, pilot_proposals)
    pilot = generate_prepared_portfolio(prepared, region_id, round_id, seed,
                                        range(pilot_count), deadline)
    best = max(0., max((p.gain for p in pilot.proposals), default=0.))
    closed = prepared.upper_gain-best <= 1e-9
    remaining = quota-pilot_count
    refine = PortfolioResult((), 0., 0)
    guard_stopped = False
    if remaining and not closed:
        estimate = max(.05, pilot.duration_ms)*remaining/max(1, pilot_count)
        if (deadline_guard and deadline is not None
                and (deadline-perf_counter())*1000 < 1.25*estimate+.2):
            guard_stopped = True
        else:
            refine = generate_prepared_portfolio(prepared, region_id, round_id, seed,
                range(pilot_count, quota), deadline)
    complete = pilot.proposals+refine.proposals
    visible = compact_proposals(complete) if response_compaction else complete
    return LocalWorkerResult(complete, (perf_counter()-start)*1000,
        pilot.scored_candidates+refine.scored_candidates,
        len(pilot.proposals), len(refine.proposals), pilot.duration_ms, refine.duration_ms,
        best, closed, guard_stopped, visible)


def generate_prepared_portfolio(prepared: PreparedBoundary, region_id: int,
                       round_id: int, seed: int, proposal_ids,
                       deadline: float | None = None) -> PortfolioResult:
    """Original proposal streams with one prepared boundary reused by all stages."""
    problem, root = prepared.problem, prepared.root
    touched_resources, num_resources = prepared.touched_resources, prepared.num_resources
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
    warm_local = prepared.warm_local
    warm_mask = prepared.warm_mask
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
              & ((chosen.astype(np.int64) @ prepared.int_adjacency) == 0))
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
    old_value = prepared.old_value
    old_load = prepared.old_load
    load_deltas = np.zeros((k, num_resources), dtype=np.int64)
    if len(touched_resources):
        load_deltas[:, list(touched_resources)] = loads-old_load[None, :]
    region = prepared.region_array
    removed = warm_mask[None, :] & ~chosen
    added = ~warm_mask[None, :] & chosen
    proposals = tuple(BatchProposal(region_id, pid,
        tuple(int(i) for i in region[removed[row]]),
        tuple(int(i) for i in region[added[row]]), float(values[row]-old_value),
        tuple(int(x) for x in load_deltas[row]))
        for row, pid in enumerate(proposal_ids))
    return PortfolioResult(proposals, (perf_counter()-start)*1000, scored)


def local_adaptive_boundary_batch_schedule(candidates: list[Candidate], model: ConflictModel,
                            config: ScenarioConfig, *, max_rounds=4,
                            max_regions_per_round=8, max_region_size=16,
                            num_proposals=8, seed=0, time_budget_ms=None,
                            backend="serial", executor: Executor | None = None,
                            max_workers=None, commit_limit=None,
                            share_boundary=True, detailed=True,
                            allocation="adaptive", packing="exchange",
                            pilot_proposals=2, proposal_budget_per_round=None,
                            packing_pair_limit=4096, deadline_guard=True,
                            coordination='local', response_compaction=None
                            ) -> LocalAdaptiveScheduleResult:
    """Reuse prepared boundaries under centralized or worker-local allocation.

    Central mode preserves the earlier adaptive policy and full response stream.
    Local mode assigns balanced quotas before a single dispatch wave; each worker
    decides refinement using its own clique-bound gap. Complete worker logs are
    retained, while only positive unique proposals need be returned for packing.
    Preparation is round-scoped and never reused across a committed snapshot.
    """
    start = perf_counter()
    max_rounds, max_regions_per_round, max_region_size, num_proposals, seed, pilot_proposals = map(
        operator.index, (max_rounds, max_regions_per_round, max_region_size,
                         num_proposals, seed, pilot_proposals))
    if (max_rounds < 0 or max_regions_per_round < 0 or max_region_size < 1
            or num_proposals < 1 or pilot_proposals < 1 or seed < 0 or seed >= 2**64):
        raise ValueError("invalid work budgets or seed")
    if coordination not in ("central", "local"):
        raise ValueError("coordination must be central or local")
    if response_compaction is None:
        response_compaction = coordination == "local"
    if coordination == "central" and response_compaction:
        raise ValueError("central allocation requires the complete pilot response stream")
    if coordination == "local" and (allocation != "adaptive" or not share_boundary):
        raise ValueError("local coordination requires adaptive allocation and one shared request")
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
                 supplemental_request_bytes=0, worker_exchange_waves=0, bound_closed_regions=0,
                 preparation_calls=0, preparation_ms=0., incumbent_value_evaluations=0,
                 cache_reuses=0, transmitted_proposals=0)
    sizes, batch_sizes, worker_durations, records, round_records = [], [], [], [], []
    per_round, all_bounds, allocation_records, quota_records = [], [], [], []
    transmission_records = []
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
                mark = perf_counter()
                prepared = [prepare_boundary(boundary, root, touched, config.num_prbs)
                            for root, boundary, touched in jobs]
                extra["preparation_calls"] += len(prepared)
                extra["incumbent_value_evaluations"] += len(prepared)
                extra["preparation_ms"] += (perf_counter()-mark)*1000
                quotas = tuple(num_proposals for _ in jobs)
                transmitted_by_region = [0]*len(jobs)
                request_packets = [0]*len(jobs)
                response_packets = [0]*len(jobs)
                visible_by_region = [() for _ in jobs]
                requests, responses = [0]*len(jobs), [0]*len(jobs)
                worker_by_region = [0.]*len(jobs)
                generated_count = 0

                def run_stage(assignments, refinement):
                    nonlocal generated_count
                    extra["worker_exchange_waves"] += 1
                    if refinement:
                        extra["cache_reuses"] += len(assignments)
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
                        request_packets[region_id] += len(packets)
                    times["communication_encode_ms"] += (perf_counter()-mark)*1000
                    mark = perf_counter()
                    arguments = [(prepared[rid], rid, round_id, seed, ids, deadline)
                                 for rid, ids in assignments]
                    if pool is None:
                        stage_answers = [generate_prepared_portfolio(*args) for args in arguments]
                    else:
                        futures = [pool.submit(generate_prepared_portfolio, *args) for args in arguments]
                        stage_answers = [future.result() for future in futures]
                    elapsed = (perf_counter()-mark)*1000
                    times["kernel_ms"] += elapsed
                    extra["refinement_ms" if refinement else "pilot_ms"] += elapsed
                    mark = perf_counter()
                    for (region_id, ids), answer in zip(assignments, stage_answers):
                        generated_count += len(answer.proposals)
                        extra["transmitted_proposals"] += len(answer.proposals)
                        transmitted_by_region[region_id] += len(answer.proposals)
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
                        response_packets[region_id] += len(packets)
                    times["communication_encode_ms"] += (perf_counter()-mark)*1000
                    return stage_answers



                if coordination == "local":
                    quotas = allocate_quotas(len(jobs), num_proposals, pilot_proposals, cap)
                    mark = perf_counter()
                    for region_id, item in enumerate(prepared):
                        packet = encode_local_request(item, round_id=round_id, region_id=region_id,
                            seed=seed, quota=quotas[region_id], pilot_proposals=pilot_proposals,
                            response_compaction=bool(response_compaction))
                        requests[region_id] = len(packet)
                        counts["request_messages"] += 1
                        request_packets[region_id] += 1
                        counts["request_bytes"] += len(packet)
                    times["communication_encode_ms"] += (perf_counter()-mark)*1000
                    mark = perf_counter()
                    args = [(item, rid, round_id, seed, quotas[rid], pilot_proposals,
                             deadline, deadline_guard, response_compaction)
                            for rid, item in enumerate(prepared)]
                    if pool is None:
                        answers = [run_local_worker(*arg) for arg in args]
                    else:
                        futures = [pool.submit(run_local_worker, *arg) for arg in args]
                        answers = [future.result() for future in futures]
                    times["kernel_ms"] += (perf_counter()-mark)*1000
                    extra["worker_exchange_waves"] += 1
                    # These phase fields are sums of worker-stage wall durations;
                    # kernel_ms remains actual dispatch-to-completion wall time.
                    extra["pilot_ms"] += sum(a.pilot_ms for a in answers)
                    extra["refinement_ms"] += sum(a.refinement_ms for a in answers)
                    extra["pilot_proposals"] += sum(a.pilot_proposals for a in answers)
                    extra["refinement_proposals"] += sum(a.refinement_proposals for a in answers)
                    extra["refined_regions"] += sum(a.refinement_proposals > 0 for a in answers)
                    extra["cache_reuses"] += sum(a.refinement_proposals > 0 for a in answers)
                    extra["bound_closed_regions"] += sum(a.bound_closed for a in answers)
                    extra["deadline_guard_stops"] += sum(a.guard_stopped for a in answers)
                    generated_count = sum(len(a.proposals) for a in answers)
                    counts["proposals"] += generated_count
                    counts["scored_candidates"] += sum(a.scored_candidates for a in answers)
                    pilot_best = [a.pilot_best_gain for a in answers]
                    bounds = [item.upper_gain for item in prepared]
                    mark = perf_counter()
                    for region_id, answer in enumerate(answers):
                        worker_by_region[region_id] = answer.duration_ms
                        worker_durations.append(answer.duration_ms)
                        visible = answer.transmitted_proposals
                        visible_by_region[region_id] = visible
                        transmitted_by_region[region_id] = len(visible)
                        extra["transmitted_proposals"] += len(visible)
                        packet = encode_proposal_response(visible, round_id=round_id, region_id=region_id)
                        responses[region_id] = len(packet)
                        counts["response_bytes"] += len(packet)
                        counts["response_messages"] += 1
                        response_packets[region_id] += 1
                    times["communication_encode_ms"] += (perf_counter()-mark)*1000
                else:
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
                        bounds = [item.upper_gain for item in prepared]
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
                if coordination == "central":
                    visible_by_region = [answer.proposals for answer in answers]
                packing_pool = [p for visible in visible_by_region for p in visible]
                packed = pack_compatible_proposals(
                    packing_pool, model, packing=packing,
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
                        quota_records.append(QuotaRecord(round_id, region_id, quotas[region_id],
                            len(answer.proposals), transmitted_by_region[region_id]))
                        def wire_record(p):
                            return WireProposalRecord(p.region_id, p.proposal_id,
                                                      p.removed, p.added, p.gain)
                        transmission_records.append(ProposalTransmissionRecord(
                            round_id, region_id, quotas[region_id],
                            tuple(wire_record(p) for p in answer.proposals),
                            tuple(wire_record(p) for p in visible_by_region[region_id]),
                            request_packets[region_id], response_packets[region_id],
                            requests[region_id], responses[region_id]))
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
    return LocalAdaptiveScheduleResult(list(selected), objective, elapsed, tuple(events),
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
        region_allocation_records=tuple(allocation_records),
        coordination=coordination, response_compaction=bool(response_compaction),
        generated_proposals=counts["proposals"], quota_records=tuple(quota_records),
        proposal_transmission_records=tuple(transmission_records))
