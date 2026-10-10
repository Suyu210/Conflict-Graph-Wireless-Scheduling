"""Bandwidth-aware local scheduling with finite-age MU group contracts.

The scheduling objective, local proposal kernel and MU drift certificate are
unchanged. Request and reply payloads share a serialized bottleneck; channel
sampling follows request delivery. All codecs and transfers are timed inside
the original completion deadline.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
import operator
import struct
from time import perf_counter, sleep
import numpy as np

from .algorithms import greedy_wdr
from .boundary_scheduler import _validate
from .metrics import evaluate_solution
from .mu_orthogonality import MUGroupCertificate, certify_mu_group, zero_forcing_combiner
from .mu_lease_scheduler import (MULeaseCache, MULeaseScheduleResult, GroupLease,
    RefreshRecord, ReceiverAudit, restrict_problem, encode_refresh_request,
    encode_refresh_response, _scope, _availability)
from .mu_slack_scheduler import MUSlackCache, MUSlackScheduleResult, outer_tail_estimate
from .boundary_wire import LinkTransport

MUBandwidthCache = MUSlackCache


@dataclass(frozen=True)
class MUBandwidthScheduleResult(MUSlackScheduleResult):
    link_rate_mbps: float
    link_origin_elapsed_ms: float
    codec: str
    bandwidth_admission: bool
    link_records: tuple
    link_serialization_ms: float
    link_propagation_ms: float
    link_actual_wait_ms: float
    mu_wire_encode_ms: float
    mu_wire_decode_ms: float
    mu_wire_packets: tuple


def decode_refresh_request(packet, num_users):
    if len(packet) < 16:
        raise ValueError("truncated MU refresh request")
    version, count, timestamp = struct.unpack_from("<IId", packet)
    if version != 1 or len(packet) != 16+8*count or not np.isfinite(timestamp):
        raise ValueError("invalid MU refresh request")
    groups = tuple(struct.unpack_from("<II", packet, 16+8*i) for i in range(count))
    if (len(set(groups)) != count or any(a >= b or b >= num_users for a,b in groups)):
        raise ValueError("invalid MU request groups")
    return groups, timestamp


def decode_refresh_response(packet, expected_groups, coupling_limit):
    if len(packet) < 16:
        raise ValueError("truncated MU refresh response")
    version, count, sampled = struct.unpack_from("<IId", packet)
    if (version != 1 or count != len(expected_groups) or len(packet) != 16+25*count
            or not np.isfinite(sampled) or sampled < 0):
        raise ValueError("invalid MU refresh response")
    leases = []
    for i, expected in enumerate(expected_groups):
        a,b,eta,kappa,admitted = struct.unpack_from("<IIddB", packet, 16+25*i)
        if ((a,b) != expected or not np.isfinite(eta) or not np.isfinite(kappa)
                or eta < 0 or kappa < 0 or admitted not in (0,1)
                or bool(admitted) != (eta <= coupling_limit)):
            raise ValueError("invalid MU certificate response")
        age = (max(0., (coupling_limit-eta)/kappa) if kappa else
               None if admitted else 0.)
        certificate = MUGroupCertificate(expected, eta, kappa, float(coupling_limit), age, bool(admitted))
        leases.append(GroupLease(expected, sampled, certificate))
    return tuple(leases)


def _transport_mu_lease_schedule(candidates, model, config, *, cache: MULeaseCache,
                      snapshot_key: str, channels_at, start_time_ms: float,
                      time_budget_ms: float, drift_per_ms, policy="lease",
                      refresh_rtt_ms=0., hold_ms=0., coupling_limit=.5,
                      refresh_compute_reserve_ms=.25, solver_reserve_ms=1.,
                      final_validation_reserve_ms=1., clock=None, wait=None,
                      scheduler=None, scheduler_kwargs=None, link=None, bandwidth_admission=True):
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
        refresh_wire_bytes = 32+33*len(due)
        serialization_reserve = (8*refresh_wire_bytes/(1000*link.rate_mbps)
                                 if bandwidth_admission else 0.)
        required = (refresh_rtt_ms+serialization_reserve+refresh_estimate+
                    solver_reserve_ms+final_validation_reserve_ms)
        if remaining >= required:
            codec_begin = now()
            request = encode_refresh_request(due, physical())
            request_encode_ms = (now()-codec_begin)*1000.
            link.mu_wire_encode_ms += request_encode_ms
            request_transfer = link.send([request], phase="mu_request")
            codec_begin = now()
            received_groups, _ = decode_refresh_request(request, config.num_users)
            request_decode_ms = (now()-codec_begin)*1000.
            link.mu_wire_decode_ms += request_decode_ms
            compute_begin = now()
            # Channel state is acquired only after the query reaches its owner.
            sampled = physical()
            channels = np.asarray(channels_at(sampled))
            if channels.ndim != 2 or channels.shape[0] != config.num_users:
                raise ValueError("channel provider must return one unit vector per user")
            leases = tuple(GroupLease(g, sampled, certify_mu_group(
                channels, g, drift, coupling_limit=coupling_limit)) for g in received_groups)
            codec_begin = now()
            response = encode_refresh_response(leases, sampled)
            link.mu_wire_encode_ms += (now()-codec_begin)*1000.
            refresh_cpu_ms = (now()-compute_begin)*1000.+request_decode_ms+request_encode_ms
            response_transfer = link.send([response], phase="mu_response")
            codec_begin = now()
            received_leases = decode_refresh_response(response, received_groups, coupling_limit)
            response_decode_ms = (now()-codec_begin)*1000.
            link.mu_wire_decode_ms += response_decode_ms
            refresh_cpu_ms += response_decode_ms
            cache.refresh_cpu_per_group_ms = max(cache.refresh_cpu_per_group_ms,
                                                refresh_cpu_ms/len(due))
            measured_wait = request_transfer.actual_wait_ms+response_transfer.actual_wait_ms
            completed = physical()
            link.mu_wire_packets.append({"request_hex":request.hex(),"response_hex":response.hex()})
            for entry in received_leases:
                cache.entries[entry.users] = entry
            refreshed.update(received_groups)
            refresh_records.append(RefreshRecord(received_groups, sampled, completed,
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


def mu_bandwidth_schedule(candidates, model, config, *, cache: MUSlackCache,
                      snapshot_key, channels_at, start_time_ms, time_budget_ms,
                      drift_per_ms, policy="lease", refresh_rtt_ms=0., hold_ms=0.,
                      coupling_limit=.5, refresh_compute_reserve_ms=.25,
                      solver_reserve_ms=1., final_validation_reserve_ms=1.,
                      caller_validation_reserve_ms=1., retained_fraction=.5,
                      reserve_outer_tail=True, outer_tail_floor_ms=1.,
                      value_gate=True, clock=None, wait=None,
                      scheduler=None, scheduler_kwargs=None, link_rate_mbps=float("inf"),
                      codec="compact", bandwidth_admission=True):
    """Split caller, MU-tail and retained-reuse reserves without double counting.

    At inner dispatch, reserve C + H + retained_fraction*S exactly once through
    external_validation_reserve_ms. C is the caller reserve, H predicts the MU
    wrapper tail, and S estimates genuinely avoided refresh work. A skipped
    refresh caused by insufficient budget does not count as a saved RTT.

    Setting reserve_outer_tail=False, retained_fraction=0 and value_gate=False
    restores the original budget allocation. It still measures this wrapper's
    output packaging and enforces the original lease at its later return.
    """
    now = perf_counter if clock is None else clock
    begun = now()
    link = LinkTransport(link_rate_mbps, refresh_rtt_ms, clock=now, wait=wait)
    link.mu_wire_encode_ms = 0.
    link.mu_wire_decode_ms = 0.
    link.mu_wire_packets = []
    if codec not in ("reference", "compact"):
        raise ValueError("codec must be reference or compact")
    if not isinstance(cache, MUSlackCache):
        raise ValueError("an independent MUSlackCache is required")
    numeric = (caller_validation_reserve_ms, retained_fraction, outer_tail_floor_ms,
               final_validation_reserve_ms, refresh_compute_reserve_ms)
    if any(not np.isfinite(v) or v < 0 for v in numeric) or retained_fraction > 1:
        raise ValueError("reserves must be finite and nonnegative; retained_fraction must be in [0, 1]")
    kwargs = dict(scheduler_kwargs or {})
    if "value_gate" in kwargs:
        raise ValueError("value_gate is owned by the MU slack wrapper")
    external = kwargs.get("external_validation_reserve_ms", 0.)
    if not np.isfinite(external) or external < 0:
        raise ValueError("external validation reserve must be finite and nonnegative")
    caller = max(caller_validation_reserve_ms, final_validation_reserve_ms, external)
    settings = (retained_fraction, bool(reserve_outer_tail), outer_tail_floor_ms,
                caller, bool(value_gate), link_rate_mbps, codec, bool(bandwidth_admission))
    if cache.slack_scope is not None and cache.slack_scope != settings:
        raise ValueError("cache belongs to a different slack policy")
    if not np.isfinite(cache.outer_tail_high_water_ms) or cache.outer_tail_high_water_ms < 0:
        raise ValueError("cache tail history must be finite and nonnegative")
    groups = tuple(sorted({tuple(sorted(c.users)) for c in candidates if c.is_mu2}))
    entering = {g: cache.entries.get(g) for g in groups}
    planned_end = start_time_ms + time_budget_ms + hold_ms
    due_at_entry = tuple(g for g in groups if policy == "refresh" or entering[g] is None
                         or not entering[g].covers(planned_end))
    history = cache.outer_tail_high_water_ms
    cold, tail = outer_tail_estimate(len(candidates), len(groups),
        floor_ms=outer_tail_floor_ms, history_ms=history)
    predicted_tail = tail if reserve_outer_tail else 0.
    previous_cert_unit = cache.refresh_cpu_per_group_ms
    cold_cert_unit = .05 + .0001*config.num_users*config.channel_dim
    def certification_cost(count):
        return max(refresh_compute_reserve_ms, cold_cert_unit*count,
                   1.25*previous_cert_unit*count) if count else 0.
    dispatch = {}
    inner_finished = None
    if scheduler is None:
        from .bandwidth_scheduler import bandwidth_boundary_schedule
        scheduler = bandwidth_boundary_schedule

    def schedule_allowed(filtered, submodel, subconfig, **inner_kwargs):
        nonlocal inner_finished
        eligible = {tuple(sorted(c.users)) for c in filtered if c.is_mu2}
        reused = {g for g in eligible if entering.get(g) is not None
                  and cache.entries.get(g) is entering[g]}
        saved_cpu = max(0., certification_cost(len(groups))-
                        certification_cost(len(groups)-len(reused))) if policy == "lease" else 0.
        saved_rtt = refresh_rtt_ms if policy == "lease" and reused and not due_at_entry else 0.
        saved = saved_cpu + saved_rtt
        retained = retained_fraction*saved
        total = caller + predicted_tail + retained
        inner_kwargs["external_validation_reserve_ms"] = total
        inner_kwargs["value_gate"] = value_gate
        inner_kwargs["link"] = link
        inner_kwargs["codec"] = codec
        inner_kwargs["bandwidth_admission"] = bandwidth_admission
        # The closure's reuse accounting also consumes the original deadline.
        budget = min(inner_kwargs["time_budget_ms"],
                     max(0., time_budget_ms-(now()-begun)*1000.))
        inner_kwargs["time_budget_ms"] = budget
        dispatch.update(savings_reused_groups=len(reused),
            saved_refresh_rtt_estimate_ms=saved_rtt,
            saved_certification_estimate_ms=saved_cpu, saved_refresh_estimate_ms=saved,
            retained_savings_ms=retained, total_external_reserve_ms=total,
            inner_budget_ms=budget, effective_search_budget_ms=max(0., budget-total),
            margin_limited=total > caller, reserve_exhausted=budget <= total)
        answer = scheduler(filtered, submodel, subconfig, **inner_kwargs)
        inner_finished = now()
        return answer

    # Replaying the entry timestamp only for the old wrapper's first read makes
    # its elapsed time include our setup, without shifting physical channel age
    # or silently giving the nested call a fresh deadline.
    first_read = True
    def anchored_clock():
        nonlocal first_read
        if first_read:
            first_read = False
            return begun
        return now()

    kwargs["external_validation_reserve_ms"] = caller
    base = _transport_mu_lease_schedule(candidates, model, config, cache=cache,
        snapshot_key=snapshot_key, channels_at=channels_at, start_time_ms=start_time_ms,
        time_budget_ms=time_budget_ms, drift_per_ms=drift_per_ms, policy=policy,
        refresh_rtt_ms=refresh_rtt_ms, hold_ms=hold_ms, coupling_limit=coupling_limit,
        refresh_compute_reserve_ms=refresh_compute_reserve_ms,
        solver_reserve_ms=solver_reserve_ms+predicted_tail,
        final_validation_reserve_ms=caller, clock=anchored_clock, wait=wait,
        scheduler=schedule_allowed, scheduler_kwargs=kwargs, link=link,
        bandwidth_admission=bandwidth_admission)
    packaging_begin = now()
    result = MUBandwidthScheduleResult(
        **{f.name: getattr(base, f.name) for f in fields(MULeaseScheduleResult)},
        retained_fraction=retained_fraction, reserve_outer_tail=bool(reserve_outer_tail),
        value_gate=bool(value_gate), caller_validation_reserve_ms=caller,
        outer_tail_cold_estimate_ms=cold, outer_tail_history_ms=history,
        predicted_outer_tail_ms=predicted_tail, **dispatch,
        actual_outer_tail_ms=0., outer_tail_prediction_error_ms=0.,
        slack_packaging_ms=0., remaining_caller_budget_ms=0., caller_reserve_shortfall_ms=0.,
        link_rate_mbps=link_rate_mbps, link_origin_elapsed_ms=(link.origin-begun)*1000.,
        codec=codec, bandwidth_admission=bool(bandwidth_admission),
        link_records=tuple(link.records),
        link_serialization_ms=sum(r.serialization_ms for r in link.records),
        link_propagation_ms=sum(r.propagation_ms for r in link.records),
        link_actual_wait_ms=sum(r.actual_wait_ms for r in link.records),
        mu_wire_encode_ms=link.mu_wire_encode_ms, mu_wire_decode_ms=link.mu_wire_decode_ms,
        mu_wire_packets=tuple(link.mu_wire_packets))

    def fallback(reason):
        invalid = [i for i in result.selected if candidates[i].is_mu2]
        object.__setattr__(result, "selected", list(result.su_selected))
        object.__setattr__(result, "objective", result.su_objective)
        object.__setattr__(result, "receiver_records", ())
        object.__setattr__(result, "final_validity_records", ())
        object.__setattr__(result, "final_removed_mu",
            tuple(sorted(set((*result.final_removed_mu, *invalid)))))
        object.__setattr__(result, "used_su_fallback", True)
        object.__setattr__(result, "fallback_reason", reason)

    checked_at = now()
    check_end = start_time_ms + (checked_at-begun)*1000. + hold_ms + max(.05, caller)
    final_groups = {tuple(sorted(candidates[i].users)) for i in result.selected if candidates[i].is_mu2}
    if any(not cache.entries[g].covers(check_end) for g in final_groups):
        fallback("expired_during_slack_packaging")
        final_groups = set()
    else:
        object.__setattr__(result, "final_validity_records", tuple(
            replace(r, eligible=cache.entries[r.users].covers(check_end))
            for r in result.final_validity_records))
    object.__setattr__(result, "final_certificate_check_end_ms", check_end)
    cache.completed_calls += 1
    cache.slack_scope = settings
    finished = now()
    physical_finish = start_time_ms + (finished-begun)*1000.
    if final_groups and physical_finish+hold_ms > check_end:
        fallback("slack_return_guard_exhausted")
        finished = now()
        physical_finish = start_time_ms + (finished-begun)*1000.
    runtime = (finished-begun)*1000.
    actual_tail = (finished-inner_finished)*1000.
    # Result construction, lease checks and non-time bookkeeping precede the
    # final timestamp. Only the necessary time-dependent stamp follows it.
    result.__dict__.update(runtime_ms=runtime, actual_use_time_ms=physical_finish,
        actual_use_end_ms=physical_finish+hold_ms, actual_outer_tail_ms=actual_tail,
        outer_tail_prediction_error_ms=actual_tail-predicted_tail,
        slack_packaging_ms=(finished-packaging_begin)*1000.,
        remaining_caller_budget_ms=max(0., time_budget_ms-runtime),
        caller_reserve_shortfall_ms=max(0., caller-(time_budget_ms-runtime)))
    cache.__dict__.update(outer_tail_high_water_ms=max(history, actual_tail),
                          last_finish_time_ms=physical_finish)
    return result