"""Finite-bandwidth transport with unchanged local portfolio and packing logic.

Both codecs send, decode and consume actual packets. Request, response and
commit serialization share one declared aggregate bottleneck; CPU and transport
phases are sequential. Earlier scheduler modules remain unchanged.
"""
from __future__ import annotations

from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
import operator
from time import perf_counter, sleep

import numpy as np

from .algorithms import greedy_wdr
from .adaptive_batch_scheduler import RegionAllocationRecord, pack_compatible_proposals
from .batch_scheduler import (
    BatchRegionRecord, BatchRoundRecord, _make_region,
    encode_commit, encode_proposal_response,
)
from .boundary_scheduler import Event, _boundary, _incidence, _validate, conditional_value
from .config import ScenarioConfig
from .graph import ConflictModel
from .metrics import evaluate_solution
from .synthetic import Candidate
from .local_adaptive_scheduler import (
    PreparedBoundary, ProposalTransmissionRecord, QuotaRecord, WireProposalRecord,
    allocate_quotas, prepare_boundary,
)
from .deadline_local_scheduler import (
    CommitAttemptRecord, DeadlineLocalScheduleResult, RoundBudgetRecord,
    TransportRecord, admit_round, encode_deadline_request, run_deadline_worker,
)


from .completion_budget_scheduler import (
    CompletionBudgetScheduleResult, PhaseBudgetRecord, admit_phase,
    build_region_with_budget, prepare_boundary_with_budget,
)



from .slack_aware_scheduler import SlackAwareScheduleResult, value_gate_decision
from .boundary_wire import (
    BoundaryWireContext, LinkTransport, encode_request_wave, decode_request_wave,
    encode_response_wave, decode_response_wave, encode_commit_packet,
    decode_commit_packet, response_wave_upper_bound, commit_packet_upper_bound,
)

@dataclass(frozen=True)
class BandwidthBudgetRecord:
    round_id: int
    phase: str
    remaining_ms: float | None
    request_bytes: int
    reply_bytes_bound: int
    commit_bytes_bound: int
    request_serialization_ms: float
    reply_serialization_ms: float
    commit_serialization_ms: float
    unpaid_propagation_ms: float
    worker_allowance_ms: float | None
    admitted: bool

@dataclass(frozen=True)
class BandwidthWireRecord:
    round_id: int
    phase: str
    codec: str
    packet_hex: tuple[str, ...]

@dataclass(frozen=True)
class BandwidthScheduleResult(SlackAwareScheduleResult):
    codec: str = 'reference'
    bandwidth_admission: bool = True
    rate_mbps: float | None = None
    codec_encode_ms: float = 0.
    codec_decode_ms: float = 0.
    serialization_ms: float = 0.
    propagation_ms: float = 0.
    link_wait_ms: float = 0.
    physical_packets: int = 0
    wire_context_ms: float = 0.
    link_records: tuple = ()
    wire_budget_records: tuple[BandwidthBudgetRecord, ...] = ()
    wire_records: tuple[BandwidthWireRecord, ...] = ()

def bandwidth_boundary_schedule(candidates: list[Candidate], model: ConflictModel,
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
                            commit_delay_ms=None, construction_reserve_ms=.5,
                            preparation_reserve_ms=.5, packaging_reserve_ms=.5,
                            external_validation_reserve_ms=1., clock=None, wait=None,
                            value_gate=True, min_exploration_rounds=2,
                            min_relative_gain_per_ms=.0001, history_decay=.5,
                            link=None, codec="reference", bandwidth_admission=True
                            ) -> BandwidthScheduleResult:
    """Use the original search through real, finite-rate logical transfers.

    With no deadline, zero RTT and infinite bandwidth, reference and compact
    codecs retain the original fixed-work trajectory. Finite deadlines include
    encoding, request transport, worker work, reply decoding and commit delivery.
    bandwidth_admission=False keeps propagation-only prediction but still pays
    every transmitted byte at the same declared rate.
    """
    if codec not in ('reference', 'compact'):
        raise ValueError("codec must be reference or compact")
    if link is None:
        link = LinkTransport(rate_mbps=float('inf'), rtt_ms=rtt_bound_ms,
                             clock=clock, wait=wait)
    clock_fn = link.clock
    start = clock_fn()
    link_start = len(link.records)
    rtt_bound_ms = link.rtt_ms
    wire_context = None
    wire_records, wire_budget_records = [], []
    wire_times = dict(codec_encode_ms=0., codec_decode_ms=0., wire_context_ms=0.)
    min_exploration_rounds = operator.index(min_exploration_rounds)
    if min_exploration_rounds < 0 or not np.isfinite(min_relative_gain_per_ms) or min_relative_gain_per_ms < 0:
        raise ValueError("exploration count and relative gain price must be nonnegative")
    if not np.isfinite(history_decay) or not 0 <= history_decay <= 1:
        raise ValueError("history_decay must be in [0, 1]")
    if controller != "reserved" or coordination != "local":
        raise ValueError("completion control requires reserved local coordination")
    if commit_delay_ms is None:
        commit_delay_ms = .5*rtt_bound_ms
    if any(not np.isfinite(x) or x < 0 for x in
           (rtt_bound_ms, acceptance_reserve_ms, return_reserve_ms, commit_delay_ms,
            construction_reserve_ms, preparation_reserve_ms, packaging_reserve_ms,
            external_validation_reserve_ms)):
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
    deadline = (None if time_budget_ms is None else
                start+max(0., time_budget_ms-external_validation_reserve_ms)/1000)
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
    phase_records = []
    completion = dict(construction_admission_rejections=0, preparation_admission_rejections=0,
        construction_truncated_regions=0, preparation_truncated_regions=0, record_assembly_ms=0.)
    # Dimension-based cold estimates are fixed policy, not fitted to the runs.
    n, m, r = len(candidates), min(max_region_size, len(candidates)), config.num_prbs
    construction_estimate_ms = max(construction_reserve_ms, .00004*n*m)
    preparation_estimate_ms = max(preparation_reserve_ms, .00001*m*m*min(r, 4*m))
    ranking_estimate_ms = max(.25, .000005*n*n+.00001*n*r)
    preprocessing_estimate_ms = max(.25, .000002*n*n+.000001*n*r)
    effective_return_ms = return_reserve_ms+packaging_reserve_ms
    maximum_record_ms = 0.
    gate_records, observed_gains = [], []
    gate_counts = dict(value_gate_checks=0, history_gate_stops=0,
                       local_bound_gate_stops=0, value_gate_ms=0.)
    initial_objective = objective

    def check_value(round_id, prepared=None):
        gate_start = clock_fn()
        record = value_gate_decision(round_id=round_id,
            completed_waves=extra["worker_exchange_waves"],
            initial_objective=initial_objective, rtt_bound_ms=rtt_bound_ms,
            commit_delay_ms=commit_delay_ms, recent_gains=observed_gains[-2:],
            current_region_upper_bounds=None if prepared is None else tuple(p.upper_gain for p in prepared),
            prepared_roots=() if prepared is None else tuple(p.root for p in prepared),
            prepared_sizes=() if prepared is None else tuple(len(p.problem.region) for p in prepared),
            prepared_regions=() if prepared is None else tuple(p.problem.region for p in prepared),
            remaining_ms=None if deadline is None else (deadline-gate_start)*1000,
            value_gate=value_gate, min_exploration_rounds=min_exploration_rounds,
            min_relative_gain_per_ms=min_relative_gain_per_ms, history_decay=history_decay)
        gate_records.append(record)
        gate_counts["value_gate_checks"] += 1
        gate_counts["value_gate_ms"] += (clock_fn()-gate_start)*1000
        return record.admitted

    cold_wire_bounds = {}
    def predicted_serialization(job_count):
        if not bandwidth_admission or not np.isfinite(link.rate_mbps):
            return 0.
        j = max(1, job_count)
        if j not in cold_wire_bounds:
            # Shape-only safe envelopes before actual regions exist. They use
            # exactly this codec's fields and conditional resource dimensions.
            vsize = lambda value: max(1, (int(value).bit_length()+6)//7)
            bmask = (m+7)//8
            wire_r = r if config.condition == 'higher_order' else 0
            allocated = allocate_quotas(j, num_proposals, pilot_proposals, cap)
            support = min(n, j*m)
            if codec == 'reference':
                request = 16+j*(112+14*m+8*wire_r)
                reply = 16+sum(20+q*(20+4*m) for q in allocated)
                commit = j*(28+4*support)
            else:
                weights_size = 0 if config.condition == 'hard_binary' else 8*m
                fields_size = vsize(j-1)+vsize(m)+vsize(max(m-1, 0))+vsize(num_proposals)
                request = 70+j*(fields_size+1+m*vsize(max(n-1, 0))+2*bmask
                                +weights_size+16+wire_r*vsize(n))
                reply = 16+sum(vsize(rid)+vsize(q)+q*(vsize(max(q-1, 0))+8+bmask)
                               for rid, q in enumerate(allocated))
                commit = j*(17+min(2*vsize(support)+support*vsize(max(n-1, 0)),
                                   2*((n+7)//8)))
            cold_wire_bounds[j] = request+reply+commit
        return link.serialization_ms(cold_wire_bounds[j])

    def suffix_reserve(job_count):
        return (rtt_bound_ms+commit_delay_ms+acceptance_estimate_ms
                +effective_return_ms+.5*max(1, job_count)+predicted_serialization(job_count))

    def pay_link(packets, round_id, phase, propagation_ms):
        record = link.send(packets, phase=phase, round_id=round_id,
                           propagation_ms=propagation_ms)
        transport["injected_wait_ms"] += record.actual_wait_ms
        transport["planned_transport_ms"] += record.planned_wait_ms
        transport_records.append(TransportRecord(round_id, phase, record.planned_wait_ms,
            record.actual_wait_ms, record.started_ms+(link.origin-start)*1000, record.completed_ms+(link.origin-start)*1000))
        if detailed:
            wire_records.append(BandwidthWireRecord(round_id, phase, codec,
                                                   tuple(p.hex() for p in packets)))
        return record

    static_model_bytes = 0
    reason = "round_limit"
    owned_executor, pool = None, executor
    previous_round_cost_ms = 0.
    try:
        if deadline is not None and clock_fn() >= deadline:
            reason = "time_budget"
        elif max_rounds and max_regions_per_round and cap and candidates:
            if deadline is not None:
                remaining_ms = (deadline-clock_fn())*1000
                tail = (suffix_reserve(1)+ranking_estimate_ms
                        +construction_estimate_ms+preparation_estimate_ms)
                admitted = admit_phase(remaining_ms, preprocessing_estimate_ms, tail)
                phase_records.append(PhaseBudgetRecord(-1, -1, "preprocessing",
                    remaining_ms, preprocessing_estimate_ms, tail, admitted, 0., False))
                if not admitted:
                    transport["admission_rejections"] += 1
                    reason = "completion_budget"
            if reason != "completion_budget":
                mark = clock_fn()
                wire_mark = clock_fn()
                wire_context = BoundaryWireContext(candidates, model, config, validate=False)
                wire_times['wire_context_ms'] = (clock_fn()-wire_mark)*1000
                incidence = wire_context.incidence
                weights = np.array([c.weight for c in candidates], dtype=float)
                related = model.adjacency | (model.soft_penalty > 0)
                if config.condition == "higher_order" and config.higher_order_lambda:
                    related |= (incidence.astype(np.int64) @ incidence.T.astype(np.int64)) > 0
                np.fill_diagonal(related, False)
                static_model_bytes = 9*len(candidates)**2+incidence.size+12*len(candidates)
                attempted_roots = set()
                times["preprocessing_ms"] = (clock_fn()-mark)*1000
                if deadline is not None:
                    previous = phase_records[-1]
                    phase_records[-1] = PhaseBudgetRecord(previous.round_id, previous.root,
                        previous.phase, previous.remaining_ms, previous.stage_estimate_ms,
                        previous.tail_reserve_ms, True, times["preprocessing_ms"], False)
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
                            return_reserve_ms=effective_return_ms,
                            min_compute_ms=.5+ranking_estimate_ms+construction_estimate_ms+preparation_estimate_ms+predicted_serialization(1))
                        budget_records.append(RoundBudgetRecord(round_id, "round_start",
                            remaining_ms, .5+ranking_estimate_ms+construction_estimate_ms+preparation_estimate_ms+predicted_serialization(1),
                            decision.worker_allowance_ms, rtt_bound_ms, commit_delay_ms,
                            acceptance_estimate_ms, effective_return_ms,
                            decision.admitted, decision.reason))
                        if not decision.admitted:
                            transport["admission_rejections"] += 1
                            reason = "completion_budget"
                            break
                    if value_gate and not check_value(round_id):
                        gate_counts["history_gate_stops"] += 1
                        reason = "historical_value_gate"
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
                    ranking_elapsed = (clock_fn()-mark)*1000
                    if deadline is not None:
                        phase_records.append(PhaseBudgetRecord(round_id, -1, "ranking",
                            remaining_ms, ranking_estimate_ms,
                            construction_estimate_ms+preparation_estimate_ms+suffix_reserve(1),
                            True, ranking_elapsed, False))
                    ranking_estimate_ms = max(ranking_estimate_ms, 1.25*ranking_elapsed)
                    jobs, seen, covered = [], set(), set()
                    prepared_by_region = {}
                    construction_stopped = False
                    preparation_before = extra["preparation_ms"]
                    initial_k = num_proposals if allocation == "fixed" else min(pilot_proposals, num_proposals)
                    region_limit = min(max_regions_per_round, max(1, cap//initial_k))
                    for spread in (True, False):
                        for root in roots:
                            if len(jobs) >= region_limit:
                                break
                            if root in attempted_roots or (spread and root in covered):
                                continue
                            build_deadline = None
                            if deadline is not None:
                                remaining_ms = (deadline-clock_fn())*1000
                                tail = preparation_estimate_ms+suffix_reserve(len(jobs)+1)
                                admitted = admit_phase(remaining_ms, construction_estimate_ms, tail)
                                if not admitted:
                                    completion["construction_admission_rejections"] += 1
                                    phase_records.append(PhaseBudgetRecord(round_id, root, "construction",
                                        remaining_ms, construction_estimate_ms, tail, False, 0., False))
                                    construction_stopped = True
                                    break
                                build_deadline = deadline-tail/1000
                            attempted_roots.add(root)
                            build_start = clock_fn()
                            region, truncated = build_region_with_budget(root, selected,
                                model.adjacency, related, weights, max_region_size,
                                deadline=build_deadline, clock=clock_fn)
                            if region is None or region in seen:
                                continue
                            seen.add(region)
                            covered.update(region)
                            boundary = _boundary(candidates, model, config, incidence, selected, region)
                            touched = (tuple(int(r) for r in np.flatnonzero(incidence[list(region)].any(axis=0)))
                                       if config.condition == "higher_order" else ())
                            observed_build = (clock_fn()-build_start)*1000
                            if deadline is not None:
                                phase_records.append(PhaseBudgetRecord(round_id, root, "construction",
                                    remaining_ms, construction_estimate_ms, tail, True, observed_build, truncated))
                                completion["construction_truncated_regions"] += int(truncated)
                                construction_estimate_ms = max(construction_estimate_ms, 1.25*observed_build)
                                remaining_ms = (deadline-clock_fn())*1000
                                tail = suffix_reserve(len(jobs)+1)
                                admitted = admit_phase(remaining_ms, preparation_estimate_ms, tail)
                                if not admitted:
                                    completion["preparation_admission_rejections"] += 1
                                    phase_records.append(PhaseBudgetRecord(round_id, root, "preparation",
                                        remaining_ms, preparation_estimate_ms, tail, False, 0., False))
                                    construction_stopped = True
                                    break
                                prepare_start = clock_fn()
                                item, prep_truncated = prepare_boundary_with_budget(boundary,
                                    root, touched, config.num_prbs,
                                    deadline=deadline-tail/1000, clock=clock_fn)
                                observed_prepare = (clock_fn()-prepare_start)*1000
                                extra["preparation_ms"] += observed_prepare
                                phase_records.append(PhaseBudgetRecord(round_id, root, "preparation",
                                    remaining_ms, preparation_estimate_ms, tail, True,
                                    observed_prepare, prep_truncated))
                                preparation_estimate_ms = max(preparation_estimate_ms, 1.25*observed_prepare)
                                completion["preparation_truncated_regions"] += int(prep_truncated)
                                if item is None:
                                    construction_stopped = True
                                    break
                                extra["preparation_calls"] += 1
                                extra["incumbent_value_evaluations"] += 1
                                prepared_by_region[region] = item
                            jobs.append((root, boundary, touched))
                            if deadline is not None and clock_fn() >= deadline:
                                construction_stopped = True
                                break
                        if len(jobs) >= region_limit or construction_stopped:
                            break
                    times["construction_ms"] += max(0., (clock_fn()-mark)*1000
                        -(extra["preparation_ms"]-preparation_before))
                    if not jobs:
                        reason = "completion_budget" if construction_stopped else "scan_exhausted"
                        break
                    if deadline is not None and clock_fn() >= deadline:
                        reason = "time_budget"
                        break
                    if deadline is None:
                        mark = clock_fn()
                        prepared = [prepare_boundary(boundary, root, touched, config.num_prbs)
                                    for root, boundary, touched in jobs]
                        extra["preparation_calls"] += len(prepared)
                        extra["incumbent_value_evaluations"] += len(prepared)
                        extra["preparation_ms"] += (clock_fn()-mark)*1000
                    else:
                        prepared = [prepared_by_region[boundary.region] for _, boundary, _ in jobs]
                    if value_gate and not check_value(round_id, prepared):
                        gate_counts["local_bound_gate_stops"] += 1
                        reason = "current_region_value_gate"
                        break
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

                    def request_packets_for(allowance):
                        return encode_request_wave(wire_context, prepared, codec=codec,
                            round_id=round_id, seed=seed, quotas=quotas,
                            pilot_proposals=pilot_proposals,
                            response_compaction=bool(response_compaction),
                            worker_allowance_ms=allowance, rtt_bound_ms=rtt_bound_ms,
                            acceptance_reserve_ms=acceptance_estimate_ms,
                            commit_delay_ms=commit_delay_ms, return_reserve_ms=effective_return_ms)

                    mark = clock_fn()
                    packets = request_packets_for(None if deadline is None else 0.)
                    encode_elapsed = (clock_fn()-mark)*1000
                    wire_times['codec_encode_ms'] += encode_elapsed
                    times['communication_encode_ms'] += encode_elapsed
                    request_wire_bytes = sum(map(len, packets))
                    reply_bound = response_wave_upper_bound(wire_context, prepared, quotas, codec=codec)
                    commit_bound = commit_packet_upper_bound(wire_context, prepared, codec=codec)*len(jobs)
                    request_serial = link.serialization_ms(request_wire_bytes)
                    reply_serial = link.serialization_ms(reply_bound)
                    commit_serial = link.serialization_ms(commit_bound)
                    serialization_reserve = request_serial+reply_serial+commit_serial if bandwidth_admission else 0.
                    if deadline is not None:
                        remaining_ms = (deadline-clock_fn())*1000
                        decision = admit_round(remaining_ms, rtt_bound_ms=rtt_bound_ms,
                            commit_delay_ms=commit_delay_ms,
                            acceptance_reserve_ms=acceptance_estimate_ms,
                            return_reserve_ms=effective_return_ms+serialization_reserve,
                            min_compute_ms=.5*len(jobs))
                        worker_allowance_ms = decision.worker_allowance_ms
                        admitted, why = decision.admitted, decision.reason
                        if admitted and stage_estimate_ms > worker_allowance_ms:
                            target = max(len(jobs)*min(pilot_proposals, num_proposals),
                                int(sum(quotas)*worker_allowance_ms/stage_estimate_ms))
                            revised = allocate_quotas(len(jobs), num_proposals,
                                                      pilot_proposals, min(cap, target))
                            transport['quota_reductions'] += sum(quotas)-sum(revised)
                            quotas = revised
                        # Fixed-size allowance fields do not change request size.
                        mark = clock_fn()
                        packets = request_packets_for(max(0., worker_allowance_ms))
                        encode_elapsed = (clock_fn()-mark)*1000
                        wire_times['codec_encode_ms'] += encode_elapsed
                        times['communication_encode_ms'] += encode_elapsed
                        request_wire_bytes = sum(map(len, packets))
                        reply_bound = response_wave_upper_bound(wire_context, prepared, quotas, codec=codec)
                        request_serial = link.serialization_ms(request_wire_bytes)
                        reply_serial = link.serialization_ms(reply_bound)
                        budget_records.append(RoundBudgetRecord(round_id, 'dispatch', remaining_ms,
                            stage_estimate_ms, worker_allowance_ms, rtt_bound_ms, commit_delay_ms,
                            acceptance_estimate_ms, effective_return_ms+serialization_reserve, admitted, why))
                    else:
                        remaining_ms, admitted = None, True
                    if deadline is not None and admitted:
                        # Encoding and its checks consume the same budget. A final
                        # check prevents sending after that setup used the reserve.
                        remaining_ms = (deadline-clock_fn())*1000
                        unpaid = rtt_bound_ms+commit_delay_ms+acceptance_estimate_ms+effective_return_ms
                        if bandwidth_admission:
                            unpaid += request_serial+reply_serial+commit_serial
                        admitted = remaining_ms >= unpaid+.5*len(jobs)
                    wire_budget_records.append(BandwidthBudgetRecord(round_id, 'dispatch', remaining_ms,
                        request_wire_bytes, reply_bound, commit_bound, request_serial, reply_serial,
                        commit_serial, rtt_bound_ms+commit_delay_ms, worker_allowance_ms, admitted))
                    if not admitted:
                        transport['admission_rejections'] += 1
                        reason = 'completion_budget'
                        break
                    # One envelope carries all logical region requests; shared envelope
                    # bytes are attributed to region zero in the per-region trace.
                    requests[0] = request_wire_bytes
                    request_packets[0] = len(packets)
                    counts['request_bytes'] += request_wire_bytes
                    counts['request_messages'] += len(jobs)
                    pay_link(packets, round_id, 'worker_request', .5*rtt_bound_ms)
                    transport['transport_waves'] += 1
                    mark = clock_fn()
                    decoded_requests = decode_request_wave(wire_context, packets)
                    wire_times['codec_decode_ms'] += (clock_fn()-mark)*1000
                    if deadline is not None:
                        after_request = (deadline-clock_fn())*1000
                        unpaid = .5*rtt_bound_ms+commit_delay_ms+acceptance_estimate_ms+effective_return_ms
                        if bandwidth_admission:
                            unpaid += reply_serial+commit_serial
                        allowance_after_request = max(0., after_request-unpaid)
                        decoded_allowances = [req.worker_allowance_ms for req in decoded_requests]
                        if any(value is None for value in decoded_allowances):
                            raise AssertionError('timed request omitted its worker allowance')
                        allowance_after_request = min(allowance_after_request, *decoded_allowances)
                        stage_deadline = clock_fn()+allowance_after_request/1000
                        wire_budget_records.append(BandwidthBudgetRecord(round_id, 'request_arrived',
                            after_request, 0, reply_bound, commit_bound, 0., reply_serial, commit_serial,
                            .5*rtt_bound_ms+commit_delay_ms, allowance_after_request,
                            allowance_after_request > 0))
                    mark = clock_fn()
                    args = [(req.prepared, req.region_id, req.round_id, req.seed, req.quota,
                             req.pilot_proposals, stage_deadline, deadline_guard,
                             req.response_compaction, clock_fn) for req in decoded_requests]
                    if pool is None:
                        answers = [run_deadline_worker(*arg) for arg in args]
                    else:
                        futures = [pool.submit(run_deadline_worker, *arg) for arg in args]
                        answers = [future.result() for future in futures]
                    stage_elapsed_ms = (clock_fn()-mark)*1000
                    times['kernel_ms'] += stage_elapsed_ms
                    previous_stage_ms = max(.5*len(jobs), 1.15*stage_elapsed_ms)
                    previous_stage_proposals = max(1, sum(len(a.proposals) for a in answers))
                    mark = clock_fn()
                    reply_packets = encode_response_wave(wire_context, decoded_requests,
                        [a.transmitted_proposals for a in answers], codec=codec)
                    encode_elapsed = (clock_fn()-mark)*1000
                    wire_times['codec_encode_ms'] += encode_elapsed
                    times['communication_encode_ms'] += encode_elapsed
                    response_wire_bytes = sum(map(len, reply_packets))
                    if response_wire_bytes > reply_bound:
                        raise AssertionError('actual response exceeds admitted wire upper bound')
                    responses[0] = response_wire_bytes
                    response_packets[0] = len(reply_packets)
                    counts['response_bytes'] += response_wire_bytes
                    counts['response_messages'] += len(jobs)
                    pay_link(reply_packets, round_id, 'worker_reply', .5*rtt_bound_ms)
                    mark = clock_fn()
                    decoded_responses = decode_response_wave(wire_context, decoded_requests, reply_packets)
                    wire_times['codec_decode_ms'] += (clock_fn()-mark)*1000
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
                        visible = decoded_responses[region_id]
                        visible_by_region[region_id] = visible
                        transmitted_by_region[region_id] = len(visible)
                        extra['transmitted_proposals'] += len(visible)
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
                                -effective_return_ms-max(.25, acceptance_estimate_ms*.35)
                                -(commit_serial if bandwidth_admission else 0.))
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
                            mark = clock_fn()
                            commit_packet = encode_commit_packet(wire_context, accepted,
                                round_id=round_id, codec=codec)
                            recipients = len({p.region_id for p in accepted})
                            commit_packets = tuple(commit_packet for _ in range(recipients))
                            actual_commit_bytes = len(commit_packet)*recipients
                            commit_wire_serial = link.serialization_ms(actual_commit_bytes)
                            encode_elapsed = (clock_fn()-mark)*1000
                            wire_times['codec_encode_ms'] += encode_elapsed
                            times['communication_encode_ms'] += encode_elapsed
                            required_ms = commit_delay_ms+effective_return_ms
                            if bandwidth_admission:
                                required_ms += commit_wire_serial
                            remaining_ms = float('inf') if deadline is None else (deadline-clock_fn())*1000
                            can_commit = remaining_ms >= required_ms
                            wire_budget_records.append(BandwidthBudgetRecord(round_id, 'precommit',
                                None if deadline is None else remaining_ms, 0, 0, actual_commit_bytes,
                                0., 0., commit_wire_serial, commit_delay_ms, 0., can_commit))
                            if deadline is not None:
                                budget_records.append(RoundBudgetRecord(round_id, "precommit", remaining_ms,
                                    0., 0., 0., commit_delay_ms, 0.,
                                    effective_return_ms if controller == "reserved" else 0.,
                                    can_commit, "commit_admitted" if can_commit else "insufficient_commit_budget"))
                            if not can_commit:
                                transport["precommit_rejections"] += 1
                                on_time = False
                            else:
                                attempt_packet_bytes, attempt_recipients = len(commit_packet), recipients
                                counts['commit_messages'] += recipients
                                counts['commit_bytes'] += actual_commit_bytes
                                transport['commit_notices'] += 1
                                pay_link(commit_packets, round_id, 'commit_notice', commit_delay_ms)
                                mark = clock_fn()
                                commit = decode_commit_packet(wire_context, commit_packet)
                                if (tuple(commit.removed) != tuple(sorted(removed)) or
                                        tuple(commit.added) != tuple(sorted(added))):
                                    raise AssertionError('commit decoding changed the accepted update')
                                wire_times['codec_decode_ms'] += (clock_fn()-mark)*1000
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
                        -((commit_delay_ms+commit_wire_serial) if accepted and on_time else 0.))
                    acceptance_estimate_ms = max(acceptance_reserve_ms, 1.25*acceptance_cost)
                    if not on_time:
                        if accepted and deadline is not None and clock_fn() > deadline:
                            transport["late_batch_discards"] += 1
                        accepted, predicted_gain = [], 0.
                    if value_gate:
                        observed_gains.append(max(0., objective-before))
                        if len(observed_gains) > 2:
                            del observed_gains[:-2]
                    record_start = clock_fn()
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
                    record_elapsed = (clock_fn()-record_start)*1000
                    completion["record_assembly_ms"] += record_elapsed
                    maximum_record_ms = max(maximum_record_ms, record_elapsed)
                    effective_return_ms = return_reserve_ms+max(packaging_reserve_ms, 1.25*maximum_record_ms)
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
    packaging_start = clock_fn()
    own_link_records = tuple(link.records[link_start:])
    result = BandwidthScheduleResult(list(selected), objective, elapsed, tuple(events),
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
        commit_attempt_records=tuple(commit_attempts), **completion,
        construction_reserve_ms=construction_reserve_ms,
        preparation_reserve_ms=preparation_reserve_ms,
        packaging_reserve_ms=packaging_reserve_ms,
        external_validation_reserve_ms=external_validation_reserve_ms,
        phase_budget_records=tuple(phase_records), **gate_counts,
        value_gate=bool(value_gate), min_exploration_rounds=min_exploration_rounds,
        min_relative_gain_per_ms=min_relative_gain_per_ms, history_decay=history_decay,
        gate_records=tuple(gate_records), codec=codec,
        bandwidth_admission=bool(bandwidth_admission), rate_mbps=link.rate_mbps if np.isfinite(link.rate_mbps) else None,
        **wire_times, serialization_ms=sum(r.serialization_ms for r in own_link_records),
        propagation_ms=sum(r.propagation_ms for r in own_link_records),
        link_wait_ms=sum(r.actual_wait_ms for r in own_link_records),
        physical_packets=sum(len(r.packet_lengths) for r in own_link_records),
        link_records=own_link_records, wire_budget_records=tuple(wire_budget_records),
        wire_records=tuple(wire_records))
    finished = clock_fn()
    elapsed = (finished-start)*1000
    object.__setattr__(result, "runtime_ms", elapsed)
    object.__setattr__(result, "packaging_ms", (finished-packaging_start)*1000)
    object.__setattr__(result, "deadline_overshoot_ms",
        max(0., elapsed-time_budget_ms) if time_budget_ms is not None else 0.)
    object.__setattr__(result, "remaining_external_budget_ms",
        max(0., time_budget_ms-elapsed) if time_budget_ms is not None else None)
    return result
