"""Bounded multi-proposal search with exact, compatible batch acceptance.

Every call starts from the unchanged WDR baseline. Region tasks share a frozen
selection, generate feasible alternatives in a vectorized kernel, and return
their actual conditional gains. A coordinator commits only factor-compatible
changes. The original full evaluator checks every committed batch.

Communication counters measure an explicit packed logical protocol with static
model caches. Execution is local: serial NumPy or an actual executor. Counters
must not be described as network measurements.
"""
from __future__ import annotations

from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
import operator
import struct
from time import perf_counter

import numpy as np

from .algorithms import greedy_wdr
from .boundary_scheduler import (
    BoundaryProblem, Event, _boundary, _incidence, _validate, conditional_value,
)
from .config import ScenarioConfig
from .graph import ConflictModel
from .metrics import evaluate_solution
from .synthetic import Candidate


@dataclass(frozen=True)
class BatchProposal:
    region_id: int
    proposal_id: int
    removed: tuple[int, ...]
    added: tuple[int, ...]
    gain: float
    load_delta: tuple[int, ...]

    @property
    def support(self) -> tuple[int, ...]:
        return tuple(sorted((*self.removed, *self.added)))


@dataclass(frozen=True)
class BatchRegionRecord:
    round_id: int
    root: int
    region: tuple[int, ...]
    proposal_gains: tuple[float, ...]
    accepted_proposal_ids: tuple[int, ...]
    worker_ms: float
    request_bytes: int
    response_bytes: int


@dataclass(frozen=True)
class BatchRoundRecord:
    round_id: int
    before_objective: float
    after_objective: float
    predicted_gain: float
    accepted_proposals: tuple[BatchProposal, ...]
    regions: int
    elapsed_ms: float


@dataclass(frozen=True)
class BatchScheduleResult:
    selected: list[int]
    objective: float
    runtime_ms: float
    events: tuple[Event, ...]
    rounds: int = 0
    regions_attempted: int = 0
    proposals: int = 0
    scored_candidates: int = 0
    accepted_steps: int = 0
    batch_sizes: tuple[int, ...] = ()
    region_sizes: tuple[int, ...] = ()
    changed_candidates: int = 0
    stop_reason: str = "round_limit"
    validation_ms: float = 0.0
    initial_wdr_ms: float = 0.0
    initialization_ms: float = 0.0
    preprocessing_ms: float = 0.0
    construction_ms: float = 0.0
    kernel_ms: float = 0.0
    arbitration_ms: float = 0.0
    full_evaluate_ms: float = 0.0
    communication_encode_ms: float = 0.0
    worker_durations_ms: tuple[float, ...] = ()
    request_messages: int = 0
    response_messages: int = 0
    commit_messages: int = 0
    request_bytes: int = 0
    response_bytes: int = 0
    commit_bytes: int = 0
    communication_bytes: int = 0
    static_model_bytes: int = 0
    actual_network_bytes: int = 0
    deadline_overshoot_ms: float = 0.0
    region_records: tuple[BatchRegionRecord, ...] = ()
    round_records: tuple[BatchRoundRecord, ...] = ()
    backend: str = "serial"
    share_boundary: bool = True


@dataclass(frozen=True)
class _WorkerResult:
    proposals: tuple[BatchProposal, ...]
    duration_ms: float
    scored_candidates: int


def compatible_proposals(left: BatchProposal, right: BatchProposal,
                         model: ConflictModel) -> bool:
    """Sufficient additive-gain condition for proposals from one snapshot.

    The changed supports, rather than entire regions, must be disjoint and have
    no cross hard/soft edge. No resource may have a nonzero net load change in
    both proposals. Unchanged shared candidates and zero-net-load resources are
    allowed. The caller is responsible for a common feasible snapshot and each
    proposal's individual feasibility.
    """
    a, b = left.support, right.support
    if set(a).intersection(b):
        return False
    if a and b and (model.adjacency[np.ix_(a, b)].any()
                    or (model.soft_penalty[np.ix_(a, b)] != 0).any()):
        return False
    if len(left.load_delta) != len(right.load_delta):
        raise ValueError("proposal load vectors must share the same resource space")
    return not any(x != 0 and y != 0 for x, y in zip(left.load_delta, right.load_delta))


def encode_boundary_request(problem: BoundaryProblem, *, root: int, round_id: int,
                            region_id: int, num_proposals: int, seed: int,
                            touched_resources, proposal_offset: int = 0) -> bytes:
    """Little-endian request: 36-byte header + 14m + 8r bytes.

    Header: round, region, m, r (uint32), seed (uint64), K, local-root and
    proposal offset (uint32).
    Per candidate: global list position uint32, hard-blocked uint8, effective
    weight float64, incumbent uint8. Per resource: PRB id and load uint32.
    H, C and candidate/resource incidence are predeployed static model data.
    """
    touched_resources = tuple(touched_resources)
    if len(touched_resources) != len(problem.outside_load):
        raise ValueError("resource IDs must match boundary load fields")
    packet = bytearray(struct.pack("<IIIIQIII", round_id, region_id, len(problem.region),
        len(touched_resources), seed, num_proposals, problem.region.index(root), proposal_offset))
    warm = set(problem.warm_start)
    for j, idx in enumerate(problem.region):
        packet.extend(struct.pack("<IBdB", idx, bool(problem.blocked[j]),
                                  float(problem.effective_weights[j]), idx in warm))
    for resource, load in zip(touched_resources, problem.outside_load):
        packet.extend(struct.pack("<II", int(resource), int(load)))
    return bytes(packet)


def encode_proposal_response(proposals, *, round_id: int, region_id: int) -> bytes:
    """Response: 16-byte header + sum(20 + 4|removed| + 4|added|).

    Header: protocol version, round, region, K (uint32). Proposal header: id
    uint32, conditional gain float64, remove/add counts uint32; then uint32 IDs.
    Net resource deltas are reconstructed from the cached incidence matrix.
    """
    proposals = tuple(proposals)
    packet = bytearray(struct.pack("<IIII", 1, round_id, region_id, len(proposals)))
    for proposal in proposals:
        packet.extend(struct.pack("<IdII", proposal.proposal_id, proposal.gain,
                                  len(proposal.removed), len(proposal.added)))
        for idx in (*proposal.removed, *proposal.added):
            packet.extend(struct.pack("<I", idx))
    return bytes(packet)


def encode_commit(proposals, *, round_id: int) -> bytes:
    """Commit: round/remove-count/add-count uint32, followed by changed IDs.

    A copy is delivered to each distinct accepted region-task owner. Rejected
    tasks receive no commit; future requests carry a fresh full boundary. This
    excludes transport headers, acknowledgments and hardware-specific routing.
    """
    proposals = tuple(proposals)
    removed = tuple(sorted(i for p in proposals for i in p.removed))
    added = tuple(sorted(i for p in proposals for i in p.added))
    packet = bytearray(struct.pack("<III", round_id, len(removed), len(added)))
    for idx in (*removed, *added):
        packet.extend(struct.pack("<I", idx))
    return bytes(packet)


def _make_region(root, selected, adjacency, related, weights, max_size):
    """One related-neighbor ranking, closing each addition over hard blockers."""
    incumbent = list(selected)
    region = {root}
    region.update(int(i) for i in incumbent if adjacency[root, i])
    if len(region) > max_size:
        return None
    relation_count = related[:, list(region)].sum(axis=1)
    pool = [int(i) for i in np.flatnonzero(relation_count) if i not in region]
    pool.sort(key=lambda i: (-int(relation_count[i]), -float(weights[i]), i))
    for idx in pool:
        bundle = {idx}
        bundle.update(int(j) for j in incumbent if adjacency[idx, j])
        bundle.difference_update(region)
        if len(region) + len(bundle) <= max_size:
            region.update(bundle)
        if len(region) >= max_size:
            break
    return tuple(sorted(region))


def _generate_proposals(problem, root, region_id, round_id, seed, num_proposals,
                        touched_resources, num_resources, deadline):
    """K feasible greedy completions, vectorized across proposals and candidates.

    Proposal 0 uses exact positive marginal gains from empty. Proposal 1 anchors
    the root before completion. Later proposals alternate randomized priorities
    and partial incumbent retention/repair. Each proposal has its own RNG, so
    increasing K preserves all earlier trajectories for the same boundary.
    """
    start = perf_counter()
    m, k = len(problem.region), num_proposals
    chosen = np.zeros((k, m), dtype=bool)
    multipliers = np.ones((k, m), dtype=float)
    root_local = problem.region.index(root)
    warm_local = np.array([problem.region.index(i) for i in problem.warm_start], dtype=int)
    for pid in range(1, k):
        rng = np.random.default_rng(np.random.SeedSequence([seed, round_id, root, pid]))
        if pid == 1:
            if not problem.blocked[root_local]:
                chosen[pid, root_local] = True
        else:
            multipliers[pid] = rng.lognormal(0, .45 + .2 * (pid % 4), m)
            if pid % 3 == 2:
                retained = warm_local[rng.random(len(warm_local)) < .5]
                chosen[pid, retained] = True
            elif pid % 3 == 0:
                eligible = np.flatnonzero(~problem.blocked)
                if len(eligible):
                    anchor = int(rng.choice(eligible))
                    chosen[pid, anchor] = True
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
        gains = problem.effective_weights[None, :] - costs
        if problem.higher_lambda and problem.incidence.shape[1]:
            base = problem.outside_load[None, :] + loads
            increments = problem.higher_lambda * (
                np.maximum(0, base + 1 - problem.threshold) ** 2
                - np.maximum(0, base - problem.threshold) ** 2)
            gains = gains - increments @ problem.incidence.T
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
        inactive_rows = np.setdiff1d(np.arange(k), rows, assume_unique=True)
        active[inactive_rows] = False
    old = conditional_value(problem, problem.warm_start)
    old_set = set(problem.warm_start)
    old_load = (problem.incidence[warm_local].sum(axis=0, dtype=np.int64)
                if len(warm_local) else np.zeros(len(touched_resources), dtype=np.int64))
    proposals = []
    for pid in range(k):
        new = tuple(problem.region[j] for j in np.flatnonzero(chosen[pid]))
        new_set = set(new)
        gain = conditional_value(problem, new) - old
        delta = np.zeros(num_resources, dtype=np.int64)
        if len(touched_resources):
            delta[list(touched_resources)] = (
                problem.incidence[chosen[pid]].sum(axis=0, dtype=np.int64) - old_load)
        proposals.append(BatchProposal(region_id, pid, tuple(sorted(old_set-new_set)),
            tuple(sorted(new_set-old_set)), float(gain), tuple(int(x) for x in delta)))
    return _WorkerResult(tuple(proposals), (perf_counter()-start)*1000, scored)


def boundary_batch_schedule(candidates: list[Candidate], model: ConflictModel,
                            config: ScenarioConfig, *, max_rounds=4,
                            max_regions_per_round=8, max_region_size=16,
                            num_proposals=8, seed=0, time_budget_ms=None,
                            backend="serial", executor: Executor | None = None,
                            max_workers=None, commit_limit=None,
                            share_boundary=True, detailed=True) -> BatchScheduleResult:
    """Improve unchanged WDR with bounded multi-proposal compatible batches.

    Work budget is at most rounds*regions*K*m greedy addition steps; each step
    scores K*m entries together, and resource marginal arithmetic is explicit.
    Region construction, boundary extraction, the original WDR and validation
    have separate costs and are included in measured runtime.

    Fixed-work results are deterministic across serial and executor execution.
    Clock budgets are cooperative, include initialization and completion, and
    reject batches whose verification finishes past the deadline. Running tasks
    finish before return; deadline overshoot is reported. No global optimum or
    finite-round local optimum is claimed.

    share_boundary=False repeats the encoded request for every proposal and
    separates the response packets. It is a protocol-volume ablation using the
    same vectorized computation, not a second independent search algorithm.
    """
    start = perf_counter()
    max_rounds, max_regions_per_round, max_region_size, num_proposals, seed = map(
        operator.index, (max_rounds, max_regions_per_round, max_region_size,
                         num_proposals, seed))
    if (max_rounds < 0 or max_regions_per_round < 0 or max_region_size < 1
            or num_proposals < 1 or seed < 0 or seed >= 2**64):
        raise ValueError("invalid work budgets or seed")
    if backend not in ("serial", "thread"):
        raise ValueError("backend must be serial or thread")
    if executor is not None and backend != "thread":
        raise ValueError("external executor requires backend='thread'")
    if max_workers is not None and operator.index(max_workers) < 1:
        raise ValueError("max_workers must be positive")
    if commit_limit is not None:
        commit_limit = operator.index(commit_limit)
        if commit_limit < 1:
            raise ValueError("commit_limit must be positive or None")
    if time_budget_ms is not None and (not np.isfinite(time_budget_ms) or time_budget_ms < 0):
        raise ValueError("time_budget_ms must be finite and nonnegative")
    deadline = None if time_budget_ms is None else start + time_budget_ms/1000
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
    sizes, batch_sizes, worker_durations, records, round_records = [], [], [], [], []
    static_model_bytes = 0
    reason = "round_limit"
    owned_executor = None
    pool = executor
    try:
        if deadline is not None and perf_counter() >= deadline:
            reason = "time_budget"
        elif max_rounds and max_regions_per_round and candidates:
            mark = perf_counter()
            incidence = _incidence(candidates, config)
            weights = np.array([c.weight for c in candidates], dtype=float)
            related = model.adjacency | (model.soft_penalty > 0)
            if config.condition == "higher_order" and config.higher_order_lambda:
                related |= (incidence.astype(np.int64) @ incidence.T.astype(np.int64)) > 0
            np.fill_diagonal(related, False)
            static_model_bytes = 9*len(candidates)**2 + incidence.size + 12*len(candidates)
            attempted_roots = set()
            times["preprocessing_ms"] = (perf_counter()-mark)*1000
            if backend == "thread" and pool is None:
                owned_executor = ThreadPoolExecutor(max_workers=max_workers)
                pool = owned_executor
            for round_id in range(max_rounds):
                if deadline is not None and perf_counter() >= deadline:
                    reason = "time_budget"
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
                # A first pass spreads root regions; a second fills the work budget.
                for spread in (True, False):
                    for root in roots:
                        if len(jobs) >= max_regions_per_round:
                            break
                        if root in attempted_roots or (spread and root in covered):
                            continue
                        attempted_roots.add(root)
                        region = _make_region(root, selected, model.adjacency,
                                              related, weights, max_region_size)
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
                    if len(jobs) >= max_regions_per_round or (
                            deadline is not None and perf_counter() >= deadline):
                        break
                times["construction_ms"] += (perf_counter()-mark)*1000
                if not jobs:
                    reason = "scan_exhausted"
                    break
                if deadline is not None and perf_counter() >= deadline:
                    reason = "time_budget"
                    break
                mark = perf_counter()
                requests = []
                for region_id, (root, boundary, touched) in enumerate(jobs):
                    offsets = (0,) if share_boundary else range(num_proposals)
                    packets = [encode_boundary_request(boundary, root=root, round_id=round_id,
                        region_id=region_id, num_proposals=num_proposals if share_boundary else 1,
                        seed=seed, touched_resources=touched, proposal_offset=offset)
                        for offset in offsets]
                    requests.append(sum(map(len, packets)))
                    counts["request_bytes"] += requests[-1]
                    counts["request_messages"] += len(packets)
                times["communication_encode_ms"] += (perf_counter()-mark)*1000
                mark = perf_counter()
                arguments = [(boundary, root, region_id, round_id, seed, num_proposals,
                              touched, config.num_prbs, deadline)
                             for region_id, (root, boundary, touched) in enumerate(jobs)]
                if pool is None:
                    answers = [_generate_proposals(*args) for args in arguments]
                else:
                    futures = [pool.submit(_generate_proposals, *args) for args in arguments]
                    answers = [future.result() for future in futures]
                times["kernel_ms"] += (perf_counter()-mark)*1000
                counts["rounds"] += 1
                counts["regions_attempted"] += len(jobs)
                counts["proposals"] += sum(len(a.proposals) for a in answers)
                counts["scored_candidates"] += sum(a.scored_candidates for a in answers)
                sizes.extend(len(boundary.region) for _, boundary, _ in jobs)
                worker_durations.extend(a.duration_ms for a in answers)
                mark = perf_counter()
                responses = []
                for region_id, answer in enumerate(answers):
                    if share_boundary:
                        packets = [encode_proposal_response(answer.proposals,
                                   round_id=round_id, region_id=region_id)]
                    else:
                        packets = [encode_proposal_response([p], round_id=round_id,
                                   region_id=region_id) for p in answer.proposals]
                    responses.append(sum(map(len, packets)))
                    counts["response_bytes"] += responses[-1]
                    counts["response_messages"] += len(packets)
                times["communication_encode_ms"] += (perf_counter()-mark)*1000
                mark = perf_counter()
                positive = [p for answer in answers for p in answer.proposals if p.gain > 1e-10]
                positive.sort(key=lambda p: (-p.gain, p.region_id, p.proposal_id))
                accepted = []
                seen_supports = set()
                for proposal in positive:
                    signature = (proposal.removed, proposal.added)
                    if signature in seen_supports:
                        continue
                    seen_supports.add(signature)
                    if all(compatible_proposals(proposal, prior, model) for prior in accepted):
                        accepted.append(proposal)
                        if commit_limit is not None and len(accepted) >= commit_limit:
                            break
                times["arbitration_ms"] += (perf_counter()-mark)*1000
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
                    if metrics["conflict_count"] != 0 or len(proposed) != len(set(proposed)):
                        raise AssertionError("compatible batch violated hard feasibility")
                    if not np.isclose(metrics["objective"]-objective, predicted_gain,
                                      rtol=1e-9, atol=1e-8):
                        raise AssertionError("batch gains did not add under original objective")
                    if metrics["objective"] <= objective:
                        raise AssertionError("positive batch did not improve original objective")
                    accepted_at = perf_counter()
                    on_time = deadline is None or accepted_at <= deadline
                    if on_time:
                        selected, objective = proposed, float(metrics["objective"])
                        counts["accepted_steps"] += len(accepted)
                        counts["changed_candidates"] += len(removed)+len(added)
                        batch_sizes.append(len(accepted))
                        attempted_roots.clear()
                        events.append(Event((accepted_at-start)*1000, objective, selected,
                                            "compatible_batch"))
                        mark = perf_counter()
                        packet = encode_commit(accepted, round_id=round_id)
                        recipients = len({p.region_id for p in accepted})
                        counts["commit_messages"] += recipients
                        counts["commit_bytes"] += len(packet)*recipients
                        times["communication_encode_ms"] += (perf_counter()-mark)*1000
                if not on_time:
                    accepted = []
                    predicted_gain = 0.0
                if detailed:
                    for region_id, ((root, boundary, _), answer) in enumerate(zip(jobs, answers)):
                        records.append(BatchRegionRecord(round_id, root, boundary.region,
                            tuple(p.gain for p in answer.proposals),
                            tuple(p.proposal_id for p in accepted if p.region_id == region_id),
                            answer.duration_ms, requests[region_id], responses[region_id]))
                    round_records.append(BatchRoundRecord(round_id, before, objective,
                        predicted_gain, tuple(accepted), len(jobs), (perf_counter()-start)*1000))
                if not on_time:
                    reason = "time_budget"
                    break
        elif not candidates:
            reason = "empty"
    finally:
        if owned_executor is not None:
            owned_executor.shutdown(wait=True)
    elapsed = (perf_counter()-start)*1000
    return BatchScheduleResult(list(selected), objective, elapsed, tuple(events), **counts,
        **times, batch_sizes=tuple(batch_sizes), region_sizes=tuple(sizes),
        stop_reason=reason, validation_ms=validation_ms, initial_wdr_ms=warm.runtime_ms,
        initialization_ms=initialization_ms, full_evaluate_ms=full_evaluate_ms,
        worker_durations_ms=tuple(worker_durations),
        communication_bytes=counts["request_bytes"]+counts["response_bytes"]+counts["commit_bytes"],
        static_model_bytes=static_model_bytes, actual_network_bytes=0,
        deadline_overshoot_ms=max(0., elapsed-time_budget_ms) if time_budget_ms is not None else 0.,
        region_records=tuple(records), round_records=tuple(round_records),
        backend=backend, share_boundary=bool(share_boundary))
