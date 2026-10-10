"""Keep WDR unless a fully checked true-marginal schedule improves its value."""
from __future__ import annotations

from time import perf_counter
import numpy as np

from .algorithms import greedy_wdr
from .boundary_scheduler import (
    BoundaryScheduleResult, Event, _selection, _validate, marginal_greedy,
)
from .metrics import evaluate_solution


def guarded_marginal(candidates, model, config, *, time_budget_ms=None) -> BoundaryScheduleResult:
    """Run unchanged WDR, then one independent full-objective marginal pass.

    Only an improvement exceeding 1e-10 is accepted; ties retain the WDR set.
    An optional cooperative deadline is checked between complete stages. A
    marginal pass that finishes or validates too late is discarded, so a call
    can overrun its deadline. Partial marginal trajectories are not replayed or
    backdated. Every event timestamp is measured from this wrapper's entry.
    """
    start = perf_counter()
    if time_budget_ms is not None and (not np.isfinite(time_budget_ms) or time_budget_ms < 0):
        raise ValueError("time_budget_ms must be finite and nonnegative")
    deadline = None if time_budget_ms is None else start + time_budget_ms / 1000
    validation_start = perf_counter()
    _validate(candidates, model, config)
    validation_ms = (perf_counter() - validation_start) * 1000
    seed = greedy_wdr(candidates, model)
    selected = _selection(seed.selected, len(candidates), model.adjacency)
    evaluation_start = perf_counter()
    objective = evaluate_solution(candidates, list(selected), model, config)["objective"]
    evaluation_ms = (perf_counter() - evaluation_start) * 1000
    initialization_ms = (perf_counter() - start) * 1000
    events = [Event(initialization_ms, objective, selected, "initial_wdr")]
    accepted, changed, preprocessing_ms = 0, 0, 0.0
    reason = "wdr_retained"
    if deadline is not None and perf_counter() >= deadline:
        reason = "time_budget"
    else:
        proposal = marginal_greedy(candidates, model, config)
        preprocessing_ms = proposal.preprocessing_ms
        candidate = _selection(proposal.selected, len(candidates), model.adjacency)
        evaluation_start = perf_counter()
        value = evaluate_solution(candidates, list(candidate), model, config)["objective"]
        evaluation_ms += (perf_counter() - evaluation_start) * 1000
        if abs(value - proposal.objective) > 1e-8:
            raise AssertionError("marginal candidate failed independent objective validation")
        accepted_time = perf_counter()
        if deadline is not None and accepted_time > deadline:
            reason = "time_budget"
        elif value > objective + 1e-10:
            changed = len(set(selected).symmetric_difference(candidate))
            selected, objective, accepted = candidate, value, 1
            events.append(Event((accepted_time-start)*1000, objective, selected, "guarded_marginal_improvement"))
            reason = "marginal_improved"
    elapsed = (perf_counter() - start) * 1000
    return BoundaryScheduleResult(list(selected), objective, elapsed, tuple(events),
        accepted_steps=accepted, changed_candidates=changed, stop_reason=reason,
        initial_wdr_ms=seed.runtime_ms, initialization_ms=initialization_ms,
        preprocessing_ms=preprocessing_ms, validation_ms=validation_ms,
        full_evaluate_ms=evaluation_ms,
        deadline_overshoot_ms=max(0.0, elapsed-time_budget_ms) if time_budget_ms is not None else 0.0)
