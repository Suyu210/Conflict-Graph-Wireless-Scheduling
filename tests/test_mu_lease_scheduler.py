"""Independent contracts for MU reuse, refresh cost and safe SU fallback."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import rrmbg.mu_lease_scheduler as lease_module
import struct
import unittest

import numpy as np

from rrmbg.algorithms import greedy_wdr
from rrmbg.config import ScenarioConfig
from rrmbg.graph import build_conflict_model
from rrmbg.metrics import evaluate_solution
from rrmbg.mu_lease_scheduler import (
    MULeaseCache, encode_refresh_request, encode_refresh_response,
    mu_lease_schedule, restrict_problem,
)
from rrmbg.synthetic import Candidate, PUSCH_SU, PUSCH_MU2, UserState
from tests.test_deadline_local_scheduler import FakeClock


def make_mu_case(condition="hard_binary"):
    config = ScenarioConfig("mu-contract", 2, 2, 1, 1, condition=condition,
                            soft_interference_lambda=.2, higher_order_lambda=.3,
                            higher_order_threshold=1)
    candidates = [
        Candidate(100, 0, (0,), PUSCH_SU, 0, 1, 2., (2.,)),
        Candidate(700, 0, (0, 1), PUSCH_MU2, 0, 1, 6., (3., 3.)),
        Candidate(300, 0, (1,), PUSCH_SU, 0, 1, 2., (2.,)),
    ]
    state = UserState(np.eye(2), np.ones(2), np.ones(2), np.eye(2))
    return candidates, build_conflict_model(candidates, config, state), config


def choose_wdr(candidates, model, config, **kwargs):
    return SimpleNamespace(selected=greedy_wdr(candidates, model).selected,
                           communication_bytes=11)


class MUContractTests(unittest.TestCase):
    def invoke(self, data=None, cache=None, provider=None, clock=None, **kwargs):
        data = make_mu_case() if data is None else data
        cache = MULeaseCache() if cache is None else cache
        provider = (lambda t: np.eye(2)) if provider is None else provider
        clock = FakeClock() if clock is None else clock
        options = dict(cache=cache, snapshot_key="same-trajectory", channels_at=provider,
                       start_time_ms=0., time_budget_ms=5., drift_per_ms=0.,
                       hold_ms=1., clock=clock, wait=clock.wait, scheduler=choose_wdr)
        options.update(kwargs)
        return mu_lease_schedule(*data, **options)

    def test_principal_subproblem_retains_weights_and_global_positions(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            candidates, model, config = make_mu_case(condition)
            sub, reduced, mapping = restrict_problem(candidates, model, [2, 0])
            self.assertEqual(mapping, (0, 2))
            self.assertEqual([c.id for c in sub], [100, 300])
            self.assertEqual([c.weight for c in sub], [2., 2.])
            np.testing.assert_array_equal(reduced.adjacency, model.adjacency[np.ix_(mapping, mapping)])
            np.testing.assert_array_equal(reduced.soft_penalty, model.soft_penalty[np.ix_(mapping, mapping)])
            np.testing.assert_array_equal(reduced.pressure, reduced.adjacency.astype(float)+reduced.soft_penalty)
            for selected in ([0], [1], []):
                original = [mapping[i] for i in selected]
                self.assertAlmostEqual(evaluate_solution(sub, selected, reduced, config)["objective"],
                    evaluate_solution(candidates, original, model, config)["objective"])
        pressure = model.pressure.copy()
        pressure[0, 2] += 1e-10
        pressure[2, 0] += 1e-10
        adjusted = replace(model, pressure=pressure)
        _, retained, mapping = restrict_problem(candidates, adjusted, [0, 2])
        np.testing.assert_array_equal(retained.pressure, pressure[np.ix_(mapping, mapping)])
        for invalid in ([0, 0], [-1], [3]):
            with self.assertRaises(ValueError):
                restrict_problem(candidates, model, invalid)

    def test_cold_refresh_is_paid_and_zero_drift_reuses_forever(self):
        provider = lambda t: np.eye(2)
        cache, clock = MULeaseCache(), FakeClock()
        first = self.invoke(cache=cache, provider=provider, clock=clock,
                            time_budget_ms=10., refresh_rtt_ms=2.)
        second = self.invoke(cache=cache, provider=provider, clock=clock,
                             start_time_ms=10000., time_budget_ms=10., refresh_rtt_ms=2.)
        self.assertEqual(first.selected, [1])
        self.assertEqual(second.selected, first.selected)
        self.assertEqual(first.refreshed_groups, 1)
        self.assertEqual(second.refreshed_groups, 0)
        self.assertEqual(second.reused_groups, 1)
        self.assertEqual(clock.waits, [.002])
        self.assertIsNone(cache.entries[(0, 1)].expires_at_ms)
        self.assertEqual(first.refresh_request_bytes, 24)
        self.assertEqual(first.refresh_response_bytes, 41)
        self.assertEqual(first.communication_bytes, 11+24+41)
        self.assertEqual(second.communication_bytes, 11)

    def test_per_call_policy_really_refreshes_each_frame(self):
        provider = lambda t: np.eye(2)
        cache, clock = MULeaseCache(), FakeClock()
        results = [self.invoke(cache=cache, provider=provider, clock=clock,
                    policy="refresh", start_time_ms=150.*frame,
                    time_budget_ms=10., refresh_rtt_ms=2.) for frame in range(3)]
        self.assertEqual(clock.waits, [.002]*3)
        self.assertTrue(all(r.refreshed_groups == 1 for r in results))
        self.assertTrue(all(r.selected == [1] for r in results))
        self.assertEqual([r.refresh_records[0].sampled_at_ms for r in results], [0., 150., 300.])

    def test_sampling_precedes_wait_and_age_includes_transport(self):
        cache, clock = MULeaseCache(), FakeClock()
        result = self.invoke(cache=cache, clock=clock, drift_per_ms=.01,
                             time_budget_ms=10., refresh_rtt_ms=3., start_time_ms=100.)
        record = result.refresh_records[0]
        self.assertEqual(record.sampled_at_ms, 100.)
        self.assertEqual(record.completed_at_ms, 103.)
        self.assertEqual(record.measured_wait_ms, 3.)
        self.assertEqual(cache.entries[(0, 1)].expires_at_ms, 125.)
        self.assertEqual(result.actual_use_time_ms, 103.)
        self.assertEqual(result.actual_use_end_ms, 104.)

    def test_horizon_covers_deadline_and_hold_not_just_call_start(self):
        provider = lambda t: np.eye(2)
        cache = MULeaseCache()
        self.invoke(cache=cache, provider=provider, drift_per_ms=.01)
        # Existing certificate expires at 25: current age 20 is valid, but
        # 20+5+1=26 is not. Renewal must happen now.
        result = self.invoke(cache=cache, provider=provider, drift_per_ms=.01,
                             start_time_ms=20., time_budget_ms=5.)
        self.assertEqual(result.refreshed_groups, 1)
        self.assertEqual(result.planned_use_end_ms, 26.)
        self.assertEqual(cache.entries[(0, 1)].sampled_at_ms, 20.)
        self.assertEqual(result.selected, [1])

    def test_insufficient_refresh_time_filters_mu_and_maps_su_indices(self):
        result = self.invoke(time_budget_ms=1., refresh_rtt_ms=2.)
        self.assertTrue(result.refresh_skipped_budget)
        self.assertEqual(result.refresh_request_messages, 0)
        self.assertEqual(result.allowed_indices, (0, 2))
        self.assertTrue(all(i != 1 for i in result.selected))
        self.assertEqual(result.objective, result.su_objective)
        self.assertEqual(result.refresh_wait_ms, 0.)

    def test_solver_overshoot_cannot_return_an_expired_mu_action(self):
        clock = FakeClock()
        def late(*args, **kwargs):
            answer = choose_wdr(*args, **kwargs)
            clock.advance(40.)
            return answer
        result = self.invoke(clock=clock, drift_per_ms=.01, scheduler=late)
        self.assertEqual(result.allowed_indices, (0, 1, 2))
        self.assertEqual(result.final_removed_mu, (1,))
        self.assertEqual(result.selected, list(result.su_selected))
        self.assertEqual(result.objective, result.su_objective)
        self.assertTrue(result.used_su_fallback)
        self.assertEqual(result.actual_use_end_ms, 41.)

    def test_final_receiver_cost_also_cannot_outlive_a_lease(self):
        clock = FakeClock()
        calls = []
        def provider(t):
            calls.append(t)
            if len(calls) > 1:
                clock.advance(40.)
            return np.eye(2)
        result = self.invoke(clock=clock, provider=provider, drift_per_ms=.01)
        self.assertEqual(result.final_removed_mu, (1,))
        self.assertTrue(result.used_su_fallback)
        self.assertEqual(result.fallback_reason, "expired_during_final_validation")
        self.assertEqual(result.receiver_records, ())
        self.assertGreater(result.runtime_ms, result.time_budget_ms)

    def test_refresh_reply_that_arrives_after_expiry_cannot_authorize_mu(self):
        clock = FakeClock()
        def slow_wait(seconds):
            clock.wait(seconds)
            clock.advance(40.)
        result = self.invoke(clock=clock, wait=slow_wait, time_budget_ms=10.,
                             refresh_rtt_ms=2., drift_per_ms=.01)
        self.assertEqual(result.refreshed_groups, 1)
        self.assertGreater(result.refresh_wait_ms, 40.)
        self.assertNotIn(1, result.selected)
        self.assertEqual(result.objective, result.su_objective)

    def test_controlled_unit_direction_drift_causes_renewal_then_su_fallback(self):
        speed = .01
        def provider(t):
            return np.array([[np.cos(speed*t), np.sin(speed*t)], [0., 1.]])
        cache = MULeaseCache()
        first = self.invoke(cache=cache, provider=provider, drift_per_ms=speed)
        middle = self.invoke(cache=cache, provider=provider, drift_per_ms=speed,
                             start_time_ms=20.)
        end = self.invoke(cache=cache, provider=provider, drift_per_ms=speed,
                          start_time_ms=60.)
        self.assertEqual(first.selected, [1])
        self.assertEqual(middle.selected, [1])
        self.assertEqual(middle.refreshed_groups, 1)
        self.assertNotIn(1, end.selected)
        self.assertFalse(end.availability_records[0].initially_admissible)
        for a, b in ((0., 20.), (20., 60.)):
            self.assertLessEqual(np.linalg.norm(provider(b)[0]-provider(a)[0]),
                                 speed*(b-a)+1e-12)

    def test_fresh_receiver_checks_original_objective_for_all_conditions(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            data = make_mu_case(condition)
            result = self.invoke(data=data)
            self.assertEqual(result.selected, [1])
            self.assertEqual(len(result.receiver_records), 1)
            audit = result.receiver_records[0]
            self.assertLess(audit.cancellation_residual, 1e-12)
            self.assertAlmostEqual(audit.noise_amplification, 2.)
            self.assertGreaterEqual(audit.eigenvalue_min, .5)
            self.assertTrue(audit.certificate_valid)
            self.assertTrue(all(r.eligible for r in result.final_validity_records))
            measured = evaluate_solution(data[0], result.selected, data[1], data[2])
            self.assertEqual(result.objective, measured["objective"])
            self.assertEqual(measured["conflict_count"], 0.)

    def test_cache_rejects_problem_policy_drift_provider_and_time_mismatch(self):
        provider = lambda t: np.eye(2)
        cache = MULeaseCache()
        self.invoke(cache=cache, provider=provider, start_time_ms=10.)
        for changes in ({"snapshot_key": "other"}, {"policy": "refresh"},
                        {"drift_per_ms": .01}, {"coupling_limit": .4},
                        {"provider": lambda t: np.eye(2)}, {"start_time_ms": 9.}):
            options = dict(cache=cache, provider=provider, start_time_ms=20.)
            options.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.invoke(**options)
        data = make_mu_case()
        altered = ([replace(data[0][0], weight=3.), *data[0][1:]], data[1], data[2])
        with self.assertRaises(ValueError):
            self.invoke(data=altered, cache=cache, provider=provider, start_time_ms=20.)

    def test_serial_stream_rejects_a_frame_before_prior_delivery_completed(self):
        provider = lambda t: np.eye(2)
        cache, clock = MULeaseCache(), FakeClock()
        first = self.invoke(cache=cache, provider=provider, clock=clock,
                            time_budget_ms=10., refresh_rtt_ms=2.)
        self.assertEqual(cache.last_finish_time_ms, 2.)
        with self.assertRaises(ValueError):
            self.invoke(cache=cache, provider=provider, clock=clock, start_time_ms=1.)
        next_call = self.invoke(cache=cache, provider=provider, clock=clock,
                                start_time_ms=2.)
        self.assertEqual(next_call.selected, first.selected)
        self.assertEqual(next_call.refreshed_groups, 0)

    def test_violated_channel_envelope_is_not_silently_accepted(self):
        def provider(t):
            return np.eye(2) if t < 50 else np.array([[1., 0.], [.8, .6]])
        cache = MULeaseCache()
        self.invoke(cache=cache, provider=provider)
        with self.assertRaises(ValueError):
            self.invoke(cache=cache, provider=provider, start_time_ms=100.)

    def test_real_completion_scheduler_integrates_with_original_index_mapping(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            data = make_mu_case(condition)
            result = self.invoke(data=data, scheduler=None, time_budget_ms=1000.,
                                 scheduler_kwargs=dict(max_rounds=2, max_regions_per_round=2,
                                                       max_region_size=3))
            self.assertEqual(result.selected, [1])
            self.assertAlmostEqual(result.objective,
                evaluate_solution(data[0], result.selected, data[1], data[2])["objective"])
            self.assertEqual(result.solver_result.selected, [1])
            self.assertTrue(result.final_validity_records[0].eligible)

    def test_packaging_cost_is_included_and_rechecks_selected_leases(self):
        clock = FakeClock()
        original = lease_module.MULeaseScheduleResult
        def package(*args, **kwargs):
            result = original(*args, **kwargs)
            clock.advance(40.)
            return result
        with patch.object(lease_module, "MULeaseScheduleResult", side_effect=package):
            result = self.invoke(clock=clock, drift_per_ms=.01)
        self.assertEqual(result.selected, list(result.su_selected))
        self.assertEqual(result.fallback_reason, "expired_during_packaging")
        self.assertEqual(result.final_removed_mu, (1,))
        self.assertEqual(result.runtime_ms, 40.)
        self.assertEqual(result.packaging_ms, 40.)
        self.assertEqual(result.actual_use_end_ms, 41.)

    def test_final_record_work_can_exhaust_the_return_guard(self):
        clock = FakeClock()
        original = lease_module._availability
        calls = []
        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            calls.append(True)
            if len(calls) == 3:
                clock.advance(40.)
            return result
        with patch.object(lease_module, "_availability", side_effect=record):
            result = self.invoke(clock=clock, drift_per_ms=.01)
        self.assertEqual(result.fallback_reason, "return_guard_exhausted")
        self.assertEqual(result.selected, list(result.su_selected))
        self.assertEqual(result.runtime_ms, 40.)
        self.assertEqual(result.final_validity_records, ())
        self.assertEqual(result.receiver_records, ())
        self.assertEqual(result.final_removed_mu, (1,))

    def test_refresh_cost_history_is_used_before_spending_more_budget(self):
        clock = FakeClock()
        def provider(t):
            clock.advance(3.)
            return np.eye(2)
        cache = MULeaseCache()
        first = self.invoke(cache=cache, provider=provider, clock=clock, policy="refresh",
                            time_budget_ms=10.)
        self.assertEqual(first.refresh_cpu_ms, 3.)
        self.assertEqual(cache.refresh_cpu_per_group_ms, 3.)
        second = self.invoke(cache=cache, provider=provider, clock=clock, policy="refresh",
                             start_time_ms=100., time_budget_ms=4.)
        self.assertTrue(second.refresh_skipped_budget)
        self.assertEqual(second.refreshed_groups, 0)
        self.assertEqual(second.refresh_compute_estimate_ms, 3.75)
        self.assertEqual(second.refresh_request_bytes, 0)
        self.assertEqual(second.allowed_indices, (0, 2))
        self.assertTrue(second.used_su_fallback)

    def test_codec_records_and_outer_budget_forwarding_are_exact(self):
        cache, clock = MULeaseCache(), FakeClock()
        seen = []
        def observe(candidates, model, config, **kwargs):
            seen.append(kwargs)
            return choose_wdr(candidates, model, config, **kwargs)
        result = self.invoke(cache=cache, clock=clock, time_budget_ms=10.,
                             refresh_rtt_ms=2., scheduler=observe)
        self.assertAlmostEqual(seen[0]["time_budget_ms"], 8.)
        self.assertEqual(seen[0]["external_validation_reserve_ms"], 1.)
        self.invoke(scheduler=observe, scheduler_kwargs={"external_validation_reserve_ms": 0.})
        self.assertEqual(seen[-1]["external_validation_reserve_ms"], 1.)
        entry = cache.entries[(0, 1)]
        request = encode_refresh_request(((0, 1),), 0.)
        response = encode_refresh_response((entry,), 0.)
        self.assertEqual(struct.unpack("<IIdII", request), (1, 1, 0., 0, 1))
        self.assertEqual(struct.unpack("<IId", response[:16]), (1, 1, 0.))
        self.assertEqual(struct.unpack("<IIddB", response[16:]), (0, 1, 0., 0., 1))
        self.assertEqual(result.actual_network_bytes, 0)
        with self.assertRaises(ValueError):
            self.invoke(scheduler_kwargs={"time_budget_ms": 3.})


if __name__ == "__main__":
    unittest.main()
