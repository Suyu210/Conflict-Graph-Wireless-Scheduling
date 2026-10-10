"""MU validity contracts around an unchanged scheduling objective.

A cache authorizes joint candidates only while a normalized-channel certificate
covers the scheduled use window. Refreshes sample before a real emulated RTT.
The receiver audit uses current local CSI; no stored combiner is reused.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import operator
import struct
from time import perf_counter, sleep

import numpy as np

from .algorithms import greedy_wdr
from .boundary_scheduler import _validate
from .graph import ConflictModel
from .metrics import evaluate_solution
from .mu_orthogonality import MUGroupCertificate, certify_mu_group, zero_forcing_combiner


@dataclass(frozen=True)
class GroupLease:
    users: tuple[int, ...]
    sampled_at_ms: float
    certificate: MUGroupCertificate

    @property
    def expires_at_ms(self):
        age = self.certificate.max_age_ms
        return None if age is None else self.sampled_at_ms + age

    def covers(self, physical_time_ms):
        age = physical_time_ms - self.sampled_at_ms
        return age >= 0 and self.certificate.valid_at(age)


@dataclass
class MULeaseCache:
    entries: dict[tuple[int, ...], GroupLease] = field(default_factory=dict)
    scope: str | None = None
    provider: object | None = field(default=None, repr=False)
    policy: str | None = None
    last_start_time_ms: float | None = None
    last_finish_time_ms: float | None = None
    refresh_cpu_per_group_ms: float = 0.


@dataclass(frozen=True)
class RefreshRecord:
    groups: tuple[tuple[int, ...], ...]
    sampled_at_ms: float
    completed_at_ms: float
    planned_rtt_ms: float
    measured_wait_ms: float
    request_bytes: int
    response_bytes: int


@dataclass(frozen=True)
class GroupAvailability:
    users: tuple[int, ...]
    sampled_at_ms: float | None
    expires_at_ms: float | None
    coupling: float | None
    coupling_drift_per_ms: float | None
    initially_admissible: bool
    eligible: bool
    refreshed: bool


@dataclass(frozen=True)
class ReceiverAudit:
    users: tuple[int, ...]
    sampled_at_ms: float
    lease_sampled_at_ms: float
    expires_at_ms: float | None
    coupling: float
    eigenvalue_min: float
    cancellation_residual: float
    noise_amplification: float
    certificate_valid: bool


@dataclass(frozen=True)
class MULeaseScheduleResult:
    selected: list[int]
    objective: float
    runtime_ms: float
    policy: str
    allowed_indices: tuple[int, ...]
    solver_result: object | None
    su_selected: tuple[int, ...]
    su_objective: float
    solver_objective: float | None
    start_time_ms: float
    planned_use_end_ms: float
    availability_use_end_ms: float
    actual_use_time_ms: float
    actual_use_end_ms: float
    hold_ms: float
    time_budget_ms: float
    refresh_rtt_ms: float
    refreshed_groups: int
    reused_groups: int
    denied_groups: int
    refresh_skipped_budget: bool
    final_removed_mu: tuple[int, ...]
    used_su_fallback: bool
    fallback_reason: str
    refresh_request_messages: int
    refresh_response_messages: int
    refresh_request_bytes: int
    refresh_response_bytes: int
    refresh_wait_ms: float
    communication_bytes: int
    actual_network_bytes: int
    refresh_records: tuple[RefreshRecord, ...]
    availability_records: tuple[GroupAvailability, ...]
    receiver_records: tuple[ReceiverAudit, ...]
    final_validity_records: tuple[GroupAvailability, ...]
    preparation_ms: float
    refresh_cpu_ms: float
    refresh_compute_estimate_ms: float
    refresh_admission_remaining_ms: float
    restriction_ms: float
    solver_ms: float
    final_validation_ms: float
    packaging_ms: float
    lease_return_guard_ms: float
    final_certificate_check_end_ms: float


def restrict_problem(candidates, model, allowed_indices):
    """Return a principal subproblem and an explicit local-to-original map."""
    indices = tuple(operator.index(i) for i in allowed_indices)
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(candidates) for i in indices):
        raise ValueError("allowlist must contain distinct original candidate positions")
    indices = tuple(sorted(indices))
    take = np.ix_(indices, indices)
    h = model.adjacency[take].copy()
    c = model.soft_penalty[take].copy()
    return [candidates[i] for i in indices], ConflictModel(
        h, model.pressure[take].copy(), c, model.condition), indices


def encode_refresh_request(groups, sampled_at_ms):
    groups = tuple(groups)
    return struct.pack("<IId", 1, len(groups), sampled_at_ms) + b"".join(
        struct.pack("<II", *group) for group in groups)


def encode_refresh_response(leases, sampled_at_ms):
    leases = tuple(leases)
    return struct.pack("<IId", 1, len(leases), sampled_at_ms) + b"".join(
        struct.pack("<IIddB", *entry.users, entry.certificate.coupling,
                    entry.certificate.coupling_drift_per_ms,
                    entry.certificate.initially_admissible)
        for entry in leases)


def _scope(candidates, model, config, snapshot_key, drift, coupling_limit):
    value = hashlib.sha256()
    value.update(snapshot_key.encode("utf-8"))
    value.update(repr((config, tuple(candidates), tuple(drift), coupling_limit)).encode("utf-8"))
    for array in (model.adjacency, model.soft_penalty, model.pressure):
        value.update(np.asarray(array).tobytes())
    return value.hexdigest()


def _availability(group, entry, use_end, refreshed=False):
    return GroupAvailability(group,
        None if entry is None else entry.sampled_at_ms,
        None if entry is None else entry.expires_at_ms,
        None if entry is None else entry.certificate.coupling,
        None if entry is None else entry.certificate.coupling_drift_per_ms,
        False if entry is None else entry.certificate.initially_admissible,
        False if entry is None else entry.covers(use_end), refreshed)


def mu_lease_schedule(candidates, model, config, *, cache: MULeaseCache,
                      snapshot_key: str, channels_at, start_time_ms: float,
                      time_budget_ms: float, drift_per_ms, policy="lease",
                      refresh_rtt_ms=0., hold_ms=0., coupling_limit=.5,
                      refresh_compute_reserve_ms=.25, solver_reserve_ms=1.,
                      final_validation_reserve_ms=1., clock=None, wait=None,
                      scheduler=None, scheduler_kwargs=None):
    """Schedule using fresh or reusable MU group contracts.

    channels_at receives absolute physical milliseconds. Each policy/trajectory
    stream owns a separate cache and reuses the same callable object. Candidate
    weights and the original hard, pair and aggregate objective remain fixed.
    Nested solver indices refer to allowed_indices; selected uses original ones.

    The final use timestamp is the measured certificate-validation checkpoint.
    A receiver must enforce the returned leases at application and update its
    combiner from current CSI. Holding a group does not authorize a stale combiner.
    """
    now = perf_counter if clock is None else clock
    waiter = sleep if wait is None else wait
    begun = now()
    physical = lambda: start_time_ms + (now()-begun)*1000.
    if policy not in ("lease", "refresh"):
        raise ValueError("policy must be lease or refresh")
    values = (start_time_ms, time_budget_ms, refresh_rtt_ms, hold_ms,
              refresh_compute_reserve_ms, solver_reserve_ms, final_validation_reserve_ms)
    if any(not np.isfinite(x) or x < 0 for x in values):
        raise ValueError("times and reserves must be finite and nonnegative")
    if not isinstance(snapshot_key, str) or not snapshot_key:
        raise ValueError("snapshot_key must be a nonempty trajectory/snapshot identifier")
    if not callable(channels_at) or not isinstance(cache, MULeaseCache):
        raise ValueError("a channel provider and an independent MULeaseCache are required")
    if not np.isfinite(coupling_limit) or not 0 < coupling_limit < 1:
        raise ValueError("coupling_limit must be between zero and one")
    _validate(candidates, model, config)
    drift = np.asarray(drift_per_ms, dtype=float)
    if drift.ndim == 0:
        drift = np.full(config.num_users, float(drift))
    if drift.shape != (config.num_users,) or not np.isfinite(drift).all() or (drift < 0).any():
        raise ValueError("supply one nonnegative drift bound per user")
    scope = _scope(candidates, model, config, snapshot_key, drift, coupling_limit)
    if cache.scope is None:
        if cache.entries:
            raise ValueError("an unbound cache must be empty")
        cache.scope, cache.provider, cache.policy = scope, channels_at, policy
    elif (cache.scope != scope or cache.provider is not channels_at or cache.policy != policy):
        raise ValueError("cache belongs to a different problem, trajectory, drift or policy")
    if cache.last_start_time_ms is not None and start_time_ms < cache.last_start_time_ms:
        raise ValueError("cache calls must follow nondecreasing physical start times")
    if cache.last_finish_time_ms is not None and start_time_ms < cache.last_finish_time_ms:
        raise ValueError("serial cache stream cannot start before its previous call completed")
    cache.last_start_time_ms = start_time_ms

    groups = tuple(sorted({tuple(sorted(c.users)) for c in candidates if c.is_mu2}))
    planned_end = start_time_ms + time_budget_ms + hold_ms
    su_indices = tuple(i for i, c in enumerate(candidates) if not c.is_mu2)
    su_candidates, su_model, su_map = restrict_problem(candidates, model, su_indices)
    warm = greedy_wdr(su_candidates, su_model)
    su_selected = tuple(sorted(su_map[i] for i in warm.selected))
    su_metrics = evaluate_solution(candidates, list(su_selected), model, config)
    su_objective = float(su_metrics["objective"])

    preparation_ms = (now()-begun)*1000.
    due = tuple(g for g in groups if policy == "refresh" or g not in cache.entries
                or not cache.entries[g].covers(planned_end))
    refresh_records = []
    refreshed = set()
    skipped = False
    refresh_cpu_ms = 0.
    remaining = time_budget_ms-(now()-begun)*1000.
    # A declared cold cost model and this stream's measured high-water mark.
    # These are admission estimates, not execution-time guarantees.
    cold_ms = len(due)*(.05+.0001*config.num_users*config.channel_dim)
    refresh_estimate = max(refresh_compute_reserve_ms, cold_ms,
                           1.25*cache.refresh_cpu_per_group_ms*len(due)) if due else 0.
    refresh_admission_remaining = remaining
    if due:
        remaining = time_budget_ms-(now()-begun)*1000.
        refresh_admission_remaining = remaining
        required = refresh_rtt_ms+refresh_estimate+solver_reserve_ms+final_validation_reserve_ms
        if remaining >= required:
            compute_begin = now()
            sampled = physical()
            channels = np.asarray(channels_at(sampled))
            if channels.ndim != 2 or channels.shape[0] != config.num_users:
                raise ValueError("channel provider must return one unit vector per user")
            leases = tuple(GroupLease(g, sampled, certify_mu_group(
                channels, g, drift, coupling_limit=coupling_limit)) for g in due)
            request = encode_refresh_request(due, sampled)
            response = encode_refresh_response(leases, sampled)
            refresh_cpu_ms = (now()-compute_begin)*1000.
            cache.refresh_cpu_per_group_ms = max(cache.refresh_cpu_per_group_ms,
                                                refresh_cpu_ms/len(due))
            before_wait = now()
            if refresh_rtt_ms:
                waiter(refresh_rtt_ms/1000.)
            measured_wait = max(0., (now()-before_wait)*1000.)
            completed = physical()
            for entry in leases:
                cache.entries[entry.users] = entry
            refreshed.update(due)
            refresh_records.append(RefreshRecord(due, sampled, completed,
                refresh_rtt_ms, measured_wait, len(request), len(response)))
        else:
            skipped = True
    restriction_begin = now()
    availability_end = max(planned_end, physical()+hold_ms)
    availability = tuple(_availability(g, cache.entries.get(g), availability_end, g in refreshed)
                         for g in groups)
    if policy == "refresh":
        availability = tuple(replace(r, eligible=False) if r.users not in refreshed else r
                             for r in availability)
    eligible_groups = {r.users for r in availability if r.eligible}
    allowed = tuple(i for i, c in enumerate(candidates)
                    if not c.is_mu2 or tuple(sorted(c.users)) in eligible_groups)
    filtered, sub_model, index_map = restrict_problem(candidates, model, allowed)
    restriction_ms = (now()-restriction_begin)*1000.
    if scheduler is None:
        from .completion_budget_scheduler import completion_budget_boundary_schedule
        scheduler = completion_budget_boundary_schedule
    kwargs = dict(scheduler_kwargs or {})
    for key in ("time_budget_ms", "clock", "wait"):
        if key in kwargs:
            raise ValueError(f"{key} is owned by the outer MU budget")
    requested_external = kwargs.get("external_validation_reserve_ms", final_validation_reserve_ms)
    if not np.isfinite(requested_external) or requested_external < 0:
        raise ValueError("external validation reserve must be finite and nonnegative")
    kwargs["external_validation_reserve_ms"] = max(requested_external, final_validation_reserve_ms)
    remaining = max(0., time_budget_ms-(now()-begun)*1000.)
    solver_begin = now()
    inner = scheduler(filtered, sub_model, config, time_budget_ms=remaining,
                      clock=now, wait=waiter, **kwargs)
    solver_ms = (now()-solver_begin)*1000.
    final_begin = now()
    local_selected = tuple(operator.index(i) for i in inner.selected)
    if len(set(local_selected)) != len(local_selected) or any(
            i < 0 or i >= len(index_map) for i in local_selected):
        raise AssertionError("inner scheduler returned invalid local indices")
    selected = tuple(sorted(index_map[i] for i in local_selected))
    metrics = evaluate_solution(candidates, list(selected), model, config)
    if metrics["conflict_count"] != 0:
        raise AssertionError("restricted schedule violates original hard constraints")
    solver_objective = float(metrics["objective"])
    removed = []
    audits = []
    # Recheck before computing fresh local receivers. A delayed solver can no
    # longer rely solely on the planning horizon used to construct its allowlist.
    use_end = physical()+hold_ms
    for idx in selected:
        c = candidates[idx]
        if c.is_mu2 and not cache.entries[tuple(sorted(c.users))].covers(use_end):
            removed.append(idx)
    selected = tuple(i for i in selected if i not in removed)
    selected_groups = tuple(sorted({tuple(sorted(candidates[i].users))
                                    for i in selected if candidates[i].is_mu2}))
    if selected_groups:
        sampled = physical()
        current = np.asarray(channels_at(sampled))
        for group in selected_groups:
            entry = cache.entries[group]
            vectors = current[list(group)]
            gram = vectors.conj() @ vectors.T
            off = np.abs(gram)
            np.fill_diagonal(off, 0.)
            coupling = float(off.sum(axis=1).max())
            # A violated supplied envelope or a bad provider must not silently
            # turn a stale certificate into permission to transmit.
            bounded = coupling <= entry.certificate.coupling_bound(
                sampled-entry.sampled_at_ms)+1e-9
            if not bounded:
                raise ValueError("channel trajectory violates the supplied drift certificate")
            receiver = zero_forcing_combiner(vectors)
            residual = float(np.linalg.norm(receiver @ vectors.T-np.eye(len(group)), "fro"))
            noise = float(np.linalg.norm(receiver, "fro")**2)
            eigenvalue = float(np.linalg.eigvalsh(gram)[0])
            if residual > 1e-8 or eigenvalue < 1-coupling_limit-1e-8:
                raise AssertionError("fresh MU receiver fails its conditioning contract")
            audits.append(ReceiverAudit(group, sampled, entry.sampled_at_ms,
                entry.expires_at_ms, coupling, eigenvalue, residual, noise,
                entry.covers(sampled+hold_ms)))
    metrics = evaluate_solution(candidates, list(selected), model, config)
    objective = float(metrics["objective"])
    fallback = objective < su_objective
    reason = "su_baseline_better" if fallback else ("expired_mu_removed" if removed else "")
    if fallback:
        selected, objective = su_selected, su_objective
        audits = []
    # This final checkpoint follows all channel/receiver work and full objective
    # checks. If those costs consume a lease, use the already validated SU plan.
    actual_use = physical()
    final_end = actual_use+hold_ms
    invalid = [i for i in selected if candidates[i].is_mu2 and not
               cache.entries[tuple(sorted(candidates[i].users))].covers(final_end)]
    if invalid:
        removed.extend(invalid)
        selected, objective, audits = su_selected, su_objective, []
        fallback, reason = True, "expired_during_final_validation"
    final_groups = tuple(sorted({tuple(sorted(candidates[i].users))
                                 for i in selected if candidates[i].is_mu2}))
    final_records = tuple(_availability(g, cache.entries[g], final_end, g in refreshed)
                          for g in final_groups)
    final_validation_ms = (now()-final_begin)*1000.
    request_bytes = sum(r.request_bytes for r in refresh_records)
    reply_bytes = sum(r.response_bytes for r in refresh_records)
    inner_bytes = getattr(inner, "communication_bytes", 0)
    packaging_begin = now()
    result = MULeaseScheduleResult(list(selected), objective, 0.,
        policy, index_map, inner, su_selected, su_objective, solver_objective,
        start_time_ms, planned_end, availability_end, actual_use, final_end, hold_ms, time_budget_ms,
        refresh_rtt_ms, len(refreshed), len(eligible_groups-refreshed),
        len(groups)-len(eligible_groups), skipped, tuple(sorted(set(removed))),
        fallback, reason, len(refresh_records), len(refresh_records),
        request_bytes, reply_bytes, sum(r.measured_wait_ms for r in refresh_records),
        inner_bytes+request_bytes+reply_bytes, 0, tuple(refresh_records), availability,
        tuple(audits), final_records, preparation_ms, refresh_cpu_ms, refresh_estimate,
        refresh_admission_remaining, restriction_ms, solver_ms, final_validation_ms, 0., 0., 0.)
    packaged_at = now()
    completed_use = start_time_ms+(packaged_at-begun)*1000.
    lease_return_guard = max(.05, final_validation_reserve_ms)
    completed_end = completed_use+hold_ms+lease_return_guard
    invalid = [i for i in result.selected if candidates[i].is_mu2 and not
               cache.entries[tuple(sorted(candidates[i].users))].covers(completed_end)]
    if invalid:
        object.__setattr__(result, "selected", list(su_selected))
        object.__setattr__(result, "objective", su_objective)
        object.__setattr__(result, "receiver_records", ())
        object.__setattr__(result, "final_removed_mu",
                           tuple(sorted(set((*result.final_removed_mu, *invalid)))))
        object.__setattr__(result, "used_su_fallback", True)
        object.__setattr__(result, "fallback_reason", "expired_during_packaging")
    elif groups and not eligible_groups:
        object.__setattr__(result, "used_su_fallback", True)
        object.__setattr__(result, "fallback_reason", "no_eligible_mu")
    final_groups = sorted({tuple(sorted(candidates[i].users)) for i in result.selected
                           if candidates[i].is_mu2})
    object.__setattr__(result, "final_validity_records", tuple(
        _availability(g, cache.entries[g], completed_end, g in refreshed) for g in final_groups))
    # Include construction of the final records and their updates in the
    # complete checkpoint. The short guard covers this last check itself.
    finished = now()
    actual_finished = start_time_ms+(finished-begun)*1000.
    if final_groups and actual_finished+hold_ms > completed_end:
        removed_final = [i for i in result.selected if candidates[i].is_mu2]
        object.__setattr__(result, "selected", list(su_selected))
        object.__setattr__(result, "objective", su_objective)
        object.__setattr__(result, "receiver_records", ())
        object.__setattr__(result, "final_validity_records", ())
        object.__setattr__(result, "final_removed_mu",
                           tuple(sorted(set((*result.final_removed_mu, *removed_final)))))
        object.__setattr__(result, "used_su_fallback", True)
        object.__setattr__(result, "fallback_reason", "return_guard_exhausted")
        finished = now()
        actual_finished = start_time_ms+(finished-begun)*1000.
    object.__setattr__(result, "runtime_ms", (finished-begun)*1000.)
    object.__setattr__(result, "actual_use_time_ms", actual_finished)
    object.__setattr__(result, "actual_use_end_ms", actual_finished+hold_ms)
    object.__setattr__(result, "packaging_ms", (finished-packaging_begin)*1000.)
    object.__setattr__(result, "lease_return_guard_ms", lease_return_guard)
    object.__setattr__(result, "final_certificate_check_end_ms", completed_end)
    cache.last_finish_time_ms = actual_finished
    return result
