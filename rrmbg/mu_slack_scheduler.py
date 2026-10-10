"""Keep part of a MU lease's saved work as complete-return margin.

The lease contract, refreshed channels, original objective and receiver audit
are supplied by mu_lease_scheduler. This layer only allocates the remaining
inner budget and accounts for its own final result construction.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from time import perf_counter

import numpy as np

from .mu_lease_scheduler import MULeaseCache, MULeaseScheduleResult, mu_lease_schedule


@dataclass
class MUSlackCache(MULeaseCache):
    outer_tail_high_water_ms: float = 0.
    completed_calls: int = 0
    slack_scope: tuple | None = None


@dataclass(frozen=True)
class MUSlackScheduleResult(MULeaseScheduleResult):
    retained_fraction: float
    reserve_outer_tail: bool
    value_gate: bool
    caller_validation_reserve_ms: float
    outer_tail_cold_estimate_ms: float
    outer_tail_history_ms: float
    predicted_outer_tail_ms: float
    savings_reused_groups: int
    saved_refresh_rtt_estimate_ms: float
    saved_certification_estimate_ms: float
    saved_refresh_estimate_ms: float
    retained_savings_ms: float
    total_external_reserve_ms: float
    inner_budget_ms: float
    effective_search_budget_ms: float
    margin_limited: bool
    reserve_exhausted: bool
    actual_outer_tail_ms: float
    outer_tail_prediction_error_ms: float
    slack_packaging_ms: float
    remaining_caller_budget_ms: float
    caller_reserve_shortfall_ms: float


def outer_tail_estimate(num_candidates, num_groups, *, floor_ms=1., history_ms=0.):
    """Declared cold size model and previous-call high-water estimate, in ms.

    Coefficients are admission estimates, not worst-case execution bounds.
    Dense objective validation and small receiver solves both contribute.
    """
    cold = max(float(floor_ms), .25 + .000005*num_candidates**2 + .02*num_groups)
    return cold, max(cold, 1.25*float(history_ms))


def mu_slack_schedule(candidates, model, config, *, cache: MUSlackCache,
                      snapshot_key, channels_at, start_time_ms, time_budget_ms,
                      drift_per_ms, policy="lease", refresh_rtt_ms=0., hold_ms=0.,
                      coupling_limit=.5, refresh_compute_reserve_ms=.25,
                      solver_reserve_ms=1., final_validation_reserve_ms=1.,
                      caller_validation_reserve_ms=1., retained_fraction=.5,
                      reserve_outer_tail=True, outer_tail_floor_ms=1.,
                      value_gate=True, clock=None, wait=None,
                      scheduler=None, scheduler_kwargs=None):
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
                caller, bool(value_gate))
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
        from .slack_aware_scheduler import slack_aware_boundary_schedule
        scheduler = slack_aware_boundary_schedule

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
    base = mu_lease_schedule(candidates, model, config, cache=cache,
        snapshot_key=snapshot_key, channels_at=channels_at, start_time_ms=start_time_ms,
        time_budget_ms=time_budget_ms, drift_per_ms=drift_per_ms, policy=policy,
        refresh_rtt_ms=refresh_rtt_ms, hold_ms=hold_ms, coupling_limit=coupling_limit,
        refresh_compute_reserve_ms=refresh_compute_reserve_ms,
        solver_reserve_ms=solver_reserve_ms+predicted_tail,
        final_validation_reserve_ms=caller, clock=anchored_clock, wait=wait,
        scheduler=schedule_allowed, scheduler_kwargs=kwargs)
    packaging_begin = now()
    result = MUSlackScheduleResult(
        **{f.name: getattr(base, f.name) for f in fields(MULeaseScheduleResult)},
        retained_fraction=retained_fraction, reserve_outer_tail=bool(reserve_outer_tail),
        value_gate=bool(value_gate), caller_validation_reserve_ms=caller,
        outer_tail_cold_estimate_ms=cold, outer_tail_history_ms=history,
        predicted_outer_tail_ms=predicted_tail, **dispatch,
        actual_outer_tail_ms=0., outer_tail_prediction_error_ms=0.,
        slack_packaging_ms=0., remaining_caller_budget_ms=0., caller_reserve_shortfall_ms=0.)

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