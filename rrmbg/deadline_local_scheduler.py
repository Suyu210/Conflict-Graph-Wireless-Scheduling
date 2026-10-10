"""Transport-aware deadlines for one-wave local boundary portfolios.

This independent controller keeps prepared boundaries, proposal streams, balanced
quotas, response compaction and compatible packing from the previous scheduler.
Transport latency is an explicit local emulation, never measured network traffic.
"""
from __future__ import annotations

from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
import operator
import struct
from time import perf_counter, sleep

import numpy as np

from .algorithms import greedy_wdr
from .adaptive_batch_scheduler import (
    PortfolioResult, RegionAllocationRecord, _refinement_order,
    encode_refinement_request, pack_compatible_proposals,
)
from .batch_scheduler import (
    BatchRegionRecord, BatchRoundRecord, _make_region, encode_boundary_request,
    encode_commit, encode_proposal_response,
)
from .boundary_scheduler import Event, _boundary, _incidence, _validate
from .config import ScenarioConfig
from .graph import ConflictModel
from .metrics import evaluate_solution
from .synthetic import Candidate
from .local_adaptive_scheduler import (
    LocalAdaptiveScheduleResult, LocalWorkerResult, PreparedBoundary,
    ProposalTransmissionRecord, QuotaRecord, WireProposalRecord,
    allocate_quotas, encode_local_request, generate_prepared_portfolio,
    prepare_boundary, run_local_worker,
)


@dataclass(frozen=True)
class BudgetDecision:
    admitted: bool
    remaining_ms: float
    worker_allowance_ms: float
    transport_reserve_ms: float
    acceptance_reserve_ms: float
    return_reserve_ms: float
    minimum_compute_ms: float
    reason: str


@dataclass(frozen=True)
class RoundBudgetRecord:
    round_id: int
    phase: str
    remaining_ms: float
    compute_estimate_ms: float
    worker_allowance_ms: float
    rtt_reserve_ms: float
    commit_reserve_ms: float
    acceptance_reserve_ms: float
    return_reserve_ms: float
    admitted: bool
    reason: str


@dataclass(frozen=True)
class TransportRecord:
    round_id: int
    phase: str
    planned_ms: float
    elapsed_ms: float
    start_elapsed_ms: float
    end_elapsed_ms: float


@dataclass(frozen=True)
class CommitAttemptRecord:
    round_id: int
    removed: tuple[int, ...]
    added: tuple[int, ...]
    objective_before: float
    objective_after: float
    conditional_gain: float
    validation_complete_ms: float
    commit_complete_ms: float | None
    packet_bytes: int
    recipients: int
    accepted: bool


@dataclass(frozen=True)
class DeadlineLocalScheduleResult(LocalAdaptiveScheduleResult):
    controller: str = "reserved"
    time_budget_ms: float | None = None
    acceptance_reserve_ms: float = 1.0
    return_reserve_ms: float = .25
    rtt_bound_ms: float = 0.0
    commit_delay_ms: float = 0.0
    injected_wait_ms: float = 0.0
    planned_transport_ms: float = 0.0
    transport_waves: int = 0
    commit_notices: int = 0
    deadline_packet_bytes: int = 0
    admission_rejections: int = 0
    refinement_guard_stops: int = 0
    worker_start_rejections: int = 0
    precommit_rejections: int = 0
    late_batch_discards: int = 0
    quota_reductions: int = 0
    round_budget_records: tuple[RoundBudgetRecord, ...] = ()
    transport_records: tuple[TransportRecord, ...] = ()
    commit_attempt_records: tuple[CommitAttemptRecord, ...] = ()


def admit_round(remaining_ms: float, *, rtt_bound_ms: float, commit_delay_ms: float,
                acceptance_reserve_ms: float, return_reserve_ms: float,
                min_compute_ms: float = .5) -> BudgetDecision:
    """Reserve one reply RTT, one commit notice, acceptance and returning."""
    values = (remaining_ms, rtt_bound_ms, commit_delay_ms, acceptance_reserve_ms,
              return_reserve_ms, min_compute_ms)
    if not all(np.isfinite(v) for v in values) or any(v < 0 for v in values[1:]):
        raise ValueError("budgets must be finite and reserves nonnegative")
    transport = rtt_bound_ms+commit_delay_ms
    allowance = remaining_ms-transport-acceptance_reserve_ms-return_reserve_ms
    admitted = allowance >= min_compute_ms
    return BudgetDecision(admitted, float(remaining_ms), max(0., float(allowance)),
        transport, acceptance_reserve_ms, return_reserve_ms, min_compute_ms,
        "admitted" if admitted else "insufficient_completion_budget")


def encode_deadline_request(prepared: PreparedBoundary, *, round_id: int,
                            region_id: int, seed: int, quota: int,
                            pilot_proposals: int, response_compaction=True,
                            worker_allowance_ms: float | None = None,
                            rtt_bound_ms=0., acceptance_reserve_ms=0.,
                            commit_delay_ms=0., return_reserve_ms=0.) -> bytes:
    """Old local packet, plus 44 bytes only when a deadline allowance is sent.

    The extension is uint32 policy version 3 and five float64 values: worker
    allowance, reply RTT, acceptance reserve, commit delay and return reserve.
    Relative allowances do not require synchronized clocks across workers.
    """
    packet = encode_local_request(prepared, round_id=round_id, region_id=region_id,
        seed=seed, quota=quota, pilot_proposals=pilot_proposals,
        response_compaction=response_compaction)
    if worker_allowance_ms is not None:
        packet += struct.pack("<I5d", 3, max(0., worker_allowance_ms), rtt_bound_ms,
                              acceptance_reserve_ms, commit_delay_ms, return_reserve_ms)
    return packet


def run_deadline_worker(prepared, region_id, round_id, seed, quota, pilot_proposals,
                        stage_deadline, deadline_guard, response_compaction, clock):
    """Translate the controller's remaining duration into the kernel's clock."""
    begin = perf_counter()
    remaining = None if stage_deadline is None else stage_deadline-clock()
    if remaining is not None and remaining <= 0:
        return LocalWorkerResult((), (perf_counter()-begin)*1000, 0, 0, 0,
            0., 0., 0., prepared.upper_gain <= 1e-9, True, ())
    kernel_deadline = None if remaining is None else perf_counter()+remaining
    return run_local_worker(prepared, region_id, round_id, seed, quota, pilot_proposals,
                            kernel_deadline, deadline_guard, response_compaction)


def deadline_local_boundary_schedule(candidates: list[Candidate], model: ConflictModel,
                            config: ScenarioConfig, *, max_rounds=4,
                            max_regions_per_round=8, max_region_size=16,
                            num_proposals=8, seed=0, time_budget_ms=None,
                            backend="serial", executor: Executor | None = None,
                            max_workers=None, commit_limit=None,
                            share_boundary=True, detailed=True,
                            allocation="adaptive", packing="exchange",
                            pilot_proposals=2, proposal_budget_per_round=None,
                            packing_pair_limit=4096, deadline_guard=True,
                            coordination='local', response_compaction=None,
                            controller='reserved', rtt_bound_ms=0.,
                            acceptance_reserve_ms=1., return_reserve_ms=.25,
                            commit_delay_ms=None, clock=None, wait=None
                            ) -> DeadlineLocalScheduleResult:
    """One-wave local scheduling with explicit RTT and completion reserves.

    Reserved mode budgets reply RTT, compatible packing/full evaluation, commit
    notice and returning before dispatch and before refinement. Legacy mode uses
    the previous compute-only guard with exactly the same injected transport.
    With no time budget all proposal streams and quotas are unchanged.

    rtt_bound_ms is waited once after every dispatched worker wave. A positive
    batch incurs commit_delay_ms (default RTT/2) only after validation and a
    precommit admission check. Actual sleep time is included in runtime/events.
    Injection is local emulation; actual_network_bytes remains zero.
    """
    clock_fn = perf_counter if clock is None else clock
    wait_fn = sleep if wait is None else wait
    start = clock_fn()
    if controller not in ("reserved", "legacy") or coordination != "local":
        raise ValueError("controller must be reserved/legacy and coordination local")
    if commit_delay_ms is None:
        commit_delay_ms = .5*rtt_bound_ms
    if any(not np.isfinite(x) or x < 0 for x in
           (rtt_bound_ms, acceptance_reserve_ms, return_reserve_ms, commit_delay_ms)):
        raise ValueError("transport and completion reserves must be finite and nonnegative")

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
    mark = clock_fn()
    _validate(candidates, model, config)
    validation_ms = (clock_fn()-mark)*1000
    warm = greedy_wdr(candidates, model)
    selected = tuple(sorted(warm.selected))
    mark = clock_fn()
    objective = float(evaluate_solution(candidates, list(selected), model, config)["objective"])
    full_evaluate_ms = (clock_fn()-mark)*1000
    initialization_ms = (clock_fn()-start)*1000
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
    budget_records, transport_records, commit_attempts = [], [], []
    transport = dict(injected_wait_ms=0., planned_transport_ms=0.,
        transport_waves=0, commit_notices=0, deadline_packet_bytes=0,
        admission_rejections=0, refinement_guard_stops=0, worker_start_rejections=0, precommit_rejections=0,
        late_batch_discards=0, quota_reductions=0)
    acceptance_estimate_ms = max(acceptance_reserve_ms, 1.25*full_evaluate_ms)
    previous_stage_ms, previous_stage_proposals = 0., 0

    def inject_transport(round_id, phase, planned_ms):
        begin = clock_fn()
        if planned_ms > 0:
            wait_fn(planned_ms/1000.)
        end = clock_fn()
        measured = max(0., (end-begin)*1000) if planned_ms > 0 else 0.
        transport["injected_wait_ms"] += measured
        transport["planned_transport_ms"] += planned_ms
        transport_records.append(TransportRecord(round_id, phase, planned_ms, measured,
            (begin-start)*1000, (end-start)*1000))

    static_model_bytes = 0
    reason = "round_limit"
    owned_executor, pool = None, executor
    previous_round_cost_ms = 0.
    try:
        if deadline is not None and clock_fn() >= deadline:
            reason = "time_budget"
        elif max_rounds and max_regions_per_round and cap and candidates:
            mark = clock_fn()
            incidence = _incidence(candidates, config)
            weights = np.array([c.weight for c in candidates], dtype=float)
            related = model.adjacency | (model.soft_penalty > 0)
            if config.condition == "higher_order" and config.higher_order_lambda:
                related |= (incidence.astype(np.int64) @ incidence.T.astype(np.int64)) > 0
            np.fill_diagonal(related, False)
            static_model_bytes = 9*len(candidates)**2+incidence.size+12*len(candidates)
            attempted_roots = set()
            times["preprocessing_ms"] = (clock_fn()-mark)*1000
            if backend == "thread" and pool is None:
                owned_executor = ThreadPoolExecutor(max_workers=max_workers)
                pool = owned_executor
            for round_id in range(max_rounds):
                round_start = clock_fn()
                if deadline is not None and clock_fn() >= deadline:
                    reason = "time_budget"
                    break
                if (controller == "legacy" and deadline_guard and deadline is not None and previous_round_cost_ms
                        and (deadline-clock_fn())*1000 < .6*previous_round_cost_ms+full_evaluate_ms):
                    extra["deadline_guard_stops"] += 1
                    reason = "deadline_guard"
                    break
                if controller == "reserved" and deadline is not None:
                    remaining_ms = (deadline-clock_fn())*1000
                    decision = admit_round(remaining_ms, rtt_bound_ms=rtt_bound_ms,
                        commit_delay_ms=commit_delay_ms,
                        acceptance_reserve_ms=acceptance_estimate_ms,
                        return_reserve_ms=return_reserve_ms, min_compute_ms=.5)
                    budget_records.append(RoundBudgetRecord(round_id, "round_start",
                        remaining_ms, .5,
                        decision.worker_allowance_ms, rtt_bound_ms, commit_delay_ms,
                        acceptance_estimate_ms, return_reserve_ms,
                        decision.admitted, decision.reason))
                    if not decision.admitted:
                        transport["admission_rejections"] += 1
                        reason = "completion_budget"
                        break
                mark = clock_fn()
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
                        if deadline is not None and clock_fn() >= deadline:
                            break
                    if len(jobs) >= region_limit or (deadline is not None and clock_fn() >= deadline):
                        break
                times["construction_ms"] += (clock_fn()-mark)*1000
                if not jobs:
                    reason = "scan_exhausted"
                    break
                if deadline is not None and clock_fn() >= deadline:
                    reason = "time_budget"
                    break
                mark = clock_fn()
                prepared = [prepare_boundary(boundary, root, touched, config.num_prbs)
                            for root, boundary, touched in jobs]
                extra["preparation_calls"] += len(prepared)
                extra["incumbent_value_evaluations"] += len(prepared)
                extra["preparation_ms"] += (clock_fn()-mark)*1000
                quotas = tuple(num_proposals for _ in jobs)
                transmitted_by_region = [0]*len(jobs)
                request_packets = [0]*len(jobs)
                response_packets = [0]*len(jobs)
                visible_by_region = [() for _ in jobs]
                requests, responses = [0]*len(jobs), [0]*len(jobs)
                worker_by_region = [0.]*len(jobs)
                generated_count = 0

                quotas = allocate_quotas(len(jobs), num_proposals, pilot_proposals, cap)
                stage_deadline = deadline
                worker_allowance_ms = None
                stage_estimate_ms = max(.5*len(jobs),
                    previous_stage_ms*sum(quotas)/max(1, previous_stage_proposals))
                if deadline is not None:
                    remaining_ms = (deadline-clock_fn())*1000
                    if controller == "reserved":
                        decision = admit_round(remaining_ms, rtt_bound_ms=rtt_bound_ms,
                            commit_delay_ms=commit_delay_ms,
                            acceptance_reserve_ms=acceptance_estimate_ms,
                            return_reserve_ms=return_reserve_ms,
                            min_compute_ms=.5*len(jobs))
                        worker_allowance_ms = decision.worker_allowance_ms
                        stage_deadline = clock_fn()+worker_allowance_ms/1000
                        admitted, why = decision.admitted, decision.reason
                        if admitted and stage_estimate_ms > worker_allowance_ms:
                            target = max(len(jobs)*min(pilot_proposals, num_proposals),
                                int(sum(quotas)*worker_allowance_ms/stage_estimate_ms))
                            revised = allocate_quotas(len(jobs), num_proposals,
                                                      pilot_proposals, min(cap, target))
                            transport["quota_reductions"] += sum(quotas)-sum(revised)
                            quotas = revised
                    else:
                        worker_allowance_ms = max(0., remaining_ms)
                        admitted, why = remaining_ms > 0, "legacy_compute_only"
                    budget_records.append(RoundBudgetRecord(round_id, "dispatch", remaining_ms,
                        stage_estimate_ms, worker_allowance_ms, rtt_bound_ms, commit_delay_ms,
                        acceptance_estimate_ms if controller == "reserved" else 0.,
                        return_reserve_ms if controller == "reserved" else 0., admitted, why))
                    if not admitted:
                        transport["admission_rejections"] += 1
                        reason = "completion_budget"
                        break
                mark = clock_fn()
                for region_id, item in enumerate(prepared):
                    packet = encode_deadline_request(item, round_id=round_id, region_id=region_id,
                        seed=seed, quota=quotas[region_id], pilot_proposals=pilot_proposals,
                        response_compaction=bool(response_compaction),
                        worker_allowance_ms=worker_allowance_ms, rtt_bound_ms=rtt_bound_ms,
                        acceptance_reserve_ms=acceptance_estimate_ms if controller == "reserved" else 0.,
                        commit_delay_ms=commit_delay_ms,
                        return_reserve_ms=return_reserve_ms if controller == "reserved" else 0.)
                    if worker_allowance_ms is not None:
                        transport["deadline_packet_bytes"] += 44
                    requests[region_id] = len(packet)
                    counts["request_messages"] += 1
                    request_packets[region_id] += 1
                    counts["request_bytes"] += len(packet)
                times["communication_encode_ms"] += (clock_fn()-mark)*1000
                mark = clock_fn()
                args = [(item, rid, round_id, seed, quotas[rid], pilot_proposals,
                         stage_deadline, deadline_guard, response_compaction, clock_fn)
                        for rid, item in enumerate(prepared)]
                if pool is None:
                    answers = [run_deadline_worker(*arg) for arg in args]
                else:
                    futures = [pool.submit(run_deadline_worker, *arg) for arg in args]
                    answers = [future.result() for future in futures]
                stage_elapsed_ms = (clock_fn()-mark)*1000
                times["kernel_ms"] += stage_elapsed_ms
                previous_stage_ms = max(.5*len(jobs), 1.15*stage_elapsed_ms)
                previous_stage_proposals = max(1, sum(len(a.proposals) for a in answers))
                transport["transport_waves"] += 1
                inject_transport(round_id, "worker_reply", rtt_bound_ms)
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
                transport["refinement_guard_stops"] += sum(a.guard_stopped and a.pilot_proposals > 0 for a in answers)
                transport["worker_start_rejections"] += sum(a.pilot_proposals == 0 for a in answers)
                generated_count = sum(len(a.proposals) for a in answers)
                counts["proposals"] += generated_count
                counts["scored_candidates"] += sum(a.scored_candidates for a in answers)
                pilot_best = [a.pilot_best_gain for a in answers]
                bounds = [item.upper_gain for item in prepared]
                mark = clock_fn()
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
                times["communication_encode_ms"] += (clock_fn()-mark)*1000
                all_bounds.extend(bounds)
                counts["rounds"] += 1
                counts["regions_attempted"] += len(jobs)
                per_round.append(generated_count)
                sizes.extend(len(boundary.region) for _, boundary, _ in jobs)
                if coordination == "central":
                    visible_by_region = [answer.proposals for answer in answers]
                packing_pool = [p for visible in visible_by_region for p in visible]
                acceptance_start = clock_fn()
                packing_deadline = None
                if deadline is not None:
                    packing_allowance = max(0., (deadline-clock_fn())*1000)
                    if controller == "reserved":
                        packing_allowance = max(0., packing_allowance-commit_delay_ms
                            -return_reserve_ms-max(.25, acceptance_estimate_ms*.35))
                    packing_deadline = perf_counter()+packing_allowance/1000
                packed = pack_compatible_proposals(
                    packing_pool, model, packing=packing,
                    pair_limit=packing_pair_limit, commit_limit=commit_limit, deadline=packing_deadline)
                times["arbitration_ms"] += packed.duration_ms
                extra["packing_ms"] += packed.duration_ms
                extra["packing_improvements"] += packed.improvements
                extra["packing_pair_checks"] += packed.pair_checks
                accepted = list(packed.proposals)
                before = objective
                predicted_gain = sum(p.gain for p in accepted)
                on_time = deadline is None or clock_fn() < deadline
                if accepted and on_time:
                    removed = {i for p in accepted for i in p.removed}
                    added = {i for p in accepted for i in p.added}
                    proposed = tuple(sorted((set(selected)-removed) | added))
                    mark = clock_fn()
                    metrics = evaluate_solution(candidates, list(proposed), model, config)
                    full_evaluate_ms += (clock_fn()-mark)*1000
                    if metrics["conflict_count"] != 0:
                        raise AssertionError("compatible adaptive batch violated hard feasibility")
                    if not np.isclose(metrics["objective"]-objective, predicted_gain, rtol=1e-9, atol=1e-8):
                        raise AssertionError("adaptive batch conditional gains did not add")
                    if metrics["objective"] <= objective:
                        raise AssertionError("adaptive batch did not improve original objective")
                    attempt_packet_bytes, attempt_recipients = 0, 0
                    notice_complete_ms = None
                    evaluated_at = clock_fn()
                    on_time = deadline is None or evaluated_at <= deadline
                    if on_time:
                        remaining_ms = float("inf") if deadline is None else (deadline-evaluated_at)*1000
                        required_ms = commit_delay_ms+(return_reserve_ms if controller == "reserved" else 0.)
                        can_commit = remaining_ms >= required_ms
                        if deadline is not None:
                            budget_records.append(RoundBudgetRecord(round_id, "precommit", remaining_ms,
                                0., 0., 0., commit_delay_ms, 0.,
                                return_reserve_ms if controller == "reserved" else 0.,
                                can_commit, "commit_admitted" if can_commit else "insufficient_commit_budget"))
                        if not can_commit:
                            transport["precommit_rejections"] += 1
                            on_time = False
                        else:
                            mark = clock_fn()
                            packet = encode_commit(accepted, round_id=round_id)
                            recipients = len({p.region_id for p in accepted})
                            attempt_packet_bytes, attempt_recipients = len(packet), recipients
                            counts["commit_messages"] += recipients
                            counts["commit_bytes"] += len(packet)*recipients
                            times["communication_encode_ms"] += (clock_fn()-mark)*1000
                            transport["commit_notices"] += 1
                            inject_transport(round_id, "commit_notice", commit_delay_ms)
                            accepted_at = clock_fn()
                            notice_complete_ms = (accepted_at-start)*1000
                            on_time = deadline is None or accepted_at <= deadline
                            if on_time:
                                selected, objective = proposed, float(metrics["objective"])
                                counts["accepted_steps"] += len(accepted)
                                counts["changed_candidates"] += len(removed)+len(added)
                                batch_sizes.append(len(accepted))
                                attempted_roots.clear()
                                events.append(Event((accepted_at-start)*1000, objective, selected,
                                                    "deadline_local_batch"))
                    commit_attempts.append(CommitAttemptRecord(round_id,
                        tuple(sorted(removed)), tuple(sorted(added)), before,
                        float(metrics["objective"]), predicted_gain,
                        (evaluated_at-start)*1000, notice_complete_ms,
                        attempt_packet_bytes, attempt_recipients, bool(on_time)))
                acceptance_cost = max(0., (clock_fn()-acceptance_start)*1000
                    -(commit_delay_ms if accepted and on_time else 0.))
                acceptance_estimate_ms = max(acceptance_reserve_ms, 1.25*acceptance_cost)
                if not on_time:
                    if accepted and deadline is not None and clock_fn() > deadline:
                        transport["late_batch_discards"] += 1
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
                        tuple(accepted), len(jobs), (clock_fn()-start)*1000))
                previous_round_cost_ms = (clock_fn()-round_start)*1000
                if not on_time:
                    reason = "time_budget"
                    break
        elif not candidates:
            reason = "empty"
    finally:
        if owned_executor is not None:
            owned_executor.shutdown(wait=True)
    elapsed = (clock_fn()-start)*1000
    return DeadlineLocalScheduleResult(list(selected), objective, elapsed, tuple(events),
        **counts, **times, **extra, **transport, batch_sizes=tuple(batch_sizes), region_sizes=tuple(sizes),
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
        proposal_transmission_records=tuple(transmission_records),
        controller=controller, time_budget_ms=time_budget_ms,
        acceptance_reserve_ms=acceptance_reserve_ms, return_reserve_ms=return_reserve_ms,
        rtt_bound_ms=rtt_bound_ms, commit_delay_ms=commit_delay_ms,
        round_budget_records=tuple(budget_records), transport_records=tuple(transport_records),
        commit_attempt_records=tuple(commit_attempts))
