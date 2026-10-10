"""Budget separation, causal reuse savings and final-return lease safety."""
from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np

import rrmbg.mu_slack_scheduler as slack_module
from rrmbg.config import ScenarioConfig
from rrmbg.graph import build_conflict_model
from rrmbg.metrics import evaluate_solution
from rrmbg.mu_lease_scheduler import MULeaseCache, mu_lease_schedule
from rrmbg.mu_slack_scheduler import MUSlackCache, mu_slack_schedule
from rrmbg.synthetic import Candidate, PUSCH_SU, PUSCH_MU2, UserState
from tests.test_deadline_local_scheduler import FakeClock
from tests.test_mu_lease_scheduler import make_mu_case, choose_wdr


class MUSlackTests(unittest.TestCase):
    def invoke(self, data=None, cache=None, provider=None, clock=None, **kwargs):
        data = make_mu_case() if data is None else data
        clock = FakeClock() if clock is None else clock
        options = dict(cache=MUSlackCache() if cache is None else cache,
            snapshot_key="slack-contract", channels_at=(lambda t: np.eye(2)) if provider is None else provider,
            start_time_ms=0., time_budget_ms=20., drift_per_ms=0., hold_ms=1.,
            clock=clock, wait=clock.wait, scheduler=choose_wdr)
        options.update(kwargs)
        return mu_slack_schedule(*data, **options)

    def test_caller_tail_and_retained_savings_are_deducted_once(self):
        clock, cache = FakeClock(), MUSlackCache()
        provider = lambda t: np.eye(2)
        seen = []
        def observe(*args, **kwargs):
            seen.append(kwargs)
            return choose_wdr(*args, **kwargs)
        cold = self.invoke(clock=clock, cache=cache, provider=provider,
                           refresh_rtt_ms=2., scheduler=observe)
        warm = self.invoke(clock=clock, cache=cache, provider=provider,
                           start_time_ms=100., refresh_rtt_ms=2., scheduler=observe)
        self.assertEqual(cold.retained_savings_ms, 0.)
        self.assertEqual(cold.saved_refresh_estimate_ms, 0.)
        self.assertEqual(seen[0]["time_budget_ms"], 18.)
        self.assertEqual(seen[0]["external_validation_reserve_ms"], 2.)
        self.assertEqual(warm.saved_refresh_rtt_estimate_ms, 2.)
        self.assertEqual(warm.saved_certification_estimate_ms, .25)
        self.assertEqual(warm.retained_savings_ms, 1.125)
        self.assertEqual(warm.total_external_reserve_ms, 3.125)
        self.assertEqual(seen[1]["time_budget_ms"], 20.)
        self.assertEqual(warm.effective_search_budget_ms, 20.-3.125)
        self.assertEqual(seen[1]["external_validation_reserve_ms"], 3.125)
        self.assertEqual(clock.waits, [.002])

    def test_explicit_caller_reserve_is_not_overwritten_or_counted_twice(self):
        result = self.invoke(caller_validation_reserve_ms=2.,
            scheduler_kwargs={"external_validation_reserve_ms":3.})
        self.assertEqual(result.caller_validation_reserve_ms, 3.)
        self.assertEqual(result.predicted_outer_tail_ms, 1.)
        self.assertEqual(result.total_external_reserve_ms, 4.)

    def test_observed_tail_only_updates_next_call_prediction(self):
        clock, cache, calls = FakeClock(), MUSlackCache(), []
        def provider(t):
            calls.append(t)
            if len(calls)>1:
                clock.advance(3.)
            return np.eye(2)
        first = self.invoke(clock=clock, cache=cache, provider=provider)
        self.assertEqual(first.outer_tail_history_ms, 0.)
        self.assertEqual(first.predicted_outer_tail_ms, 1.)
        self.assertAlmostEqual(first.actual_outer_tail_ms, 3.)
        second = self.invoke(clock=clock, cache=cache, provider=provider, start_time_ms=100.)
        self.assertAlmostEqual(second.outer_tail_history_ms, 3.)
        self.assertAlmostEqual(second.predicted_outer_tail_ms, 3.75)
        self.assertEqual(cache.completed_calls, 2)

    def test_new_setup_cost_uses_original_deadline_and_physical_origin(self):
        clock = FakeClock()
        original = slack_module.outer_tail_estimate
        def expensive(*args, **kwargs):
            clock.advance(2.)
            return original(*args, **kwargs)
        with patch.object(slack_module, "outer_tail_estimate", side_effect=expensive):
            result = self.invoke(clock=clock, refresh_rtt_ms=2.)
        self.assertEqual(result.refresh_records[0].sampled_at_ms, 2.)
        self.assertEqual(result.inner_budget_ms, 16.)
        self.assertEqual(result.runtime_ms, 4.)
        self.assertEqual(result.start_time_ms, 0.)
        self.assertEqual(result.time_budget_ms, 20.)
        self.assertEqual(result.planned_use_end_ms, 21.)
        self.assertEqual(result.actual_use_time_ms, 4.)

    def test_wrapper_packaging_is_timed_and_expired_mu_is_replaced(self):
        clock, cache = FakeClock(), MUSlackCache()
        original = slack_module.MUSlackScheduleResult
        def slow_pack(*args, **kwargs):
            result = original(*args, **kwargs)
            clock.advance(40.)
            return result
        with patch.object(slack_module, "MUSlackScheduleResult", side_effect=slow_pack):
            result = self.invoke(clock=clock, cache=cache, drift_per_ms=.01,
                                 time_budget_ms=10.)
        self.assertEqual(result.runtime_ms, 40.)
        self.assertEqual(result.slack_packaging_ms, 40.)
        self.assertEqual(result.actual_outer_tail_ms, 40.)
        self.assertEqual(result.selected, list(result.su_selected))
        self.assertEqual(result.fallback_reason, "expired_during_slack_packaging")
        self.assertEqual(result.final_validity_records, ())
        self.assertEqual(cache.last_finish_time_ms, 40.)
        self.assertEqual(cache.outer_tail_high_water_ms, 40.)

    def test_final_record_cost_can_exhaust_the_new_return_guard(self):
        clock = FakeClock()
        original = slack_module.replace
        def slow_record(*args, **kwargs):
            result = original(*args, **kwargs)
            clock.advance(40.)
            return result
        with patch.object(slack_module, "replace", side_effect=slow_record):
            result = self.invoke(clock=clock, drift_per_ms=.01, time_budget_ms=10.)
        self.assertEqual(result.fallback_reason, "slack_return_guard_exhausted")
        self.assertEqual(result.runtime_ms, 40.)
        self.assertEqual(result.selected, list(result.su_selected))

    def test_all_controls_off_matches_original_contract_with_controlled_clock(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            data = make_mu_case(condition)
            provider = lambda t: np.eye(2)
            old_clock, new_clock = FakeClock(), FakeClock()
            old_cache, new_cache = MULeaseCache(), MUSlackCache()
            for frame in range(2):
                common = dict(snapshot_key="slack-contract", channels_at=provider,
                    start_time_ms=100.*frame, time_budget_ms=20., drift_per_ms=0.,
                    refresh_rtt_ms=2., hold_ms=1., scheduler=choose_wdr)
                old = mu_lease_schedule(*data, cache=old_cache, clock=old_clock,
                                        wait=old_clock.wait, **common)
                new = mu_slack_schedule(*data, cache=new_cache, clock=new_clock,
                    wait=new_clock.wait, retained_fraction=0., reserve_outer_tail=False,
                    value_gate=False, **common)
                for name in ("selected", "objective", "allowed_indices", "refreshed_groups",
                             "reused_groups", "communication_bytes", "refresh_records",
                             "runtime_ms", "actual_use_time_ms", "receiver_records"):
                    self.assertEqual(getattr(old,name), getattr(new,name), name)
                self.assertEqual(new.total_external_reserve_ms, 1.)

    def test_fresh_policy_claims_no_reuse_savings(self):
        cache = MUSlackCache()
        provider = lambda t: np.eye(2)
        for frame in range(2):
            result = self.invoke(cache=cache, provider=provider, policy="refresh",
                                 start_time_ms=100.*frame, refresh_rtt_ms=2.)
            self.assertEqual(result.saved_refresh_estimate_ms, 0.)
            self.assertEqual(result.savings_reused_groups, 0)
            self.assertEqual(result.refresh_request_messages, 1)

    def test_partial_renewal_can_save_cpu_but_does_not_save_a_wave(self):
        config = ScenarioConfig("partial-slack", 3, 3, 1, 1, condition="hard_binary")
        candidates = [Candidate(i,0,(i,),PUSCH_SU,0,1,1.,(1.,)) for i in range(3)]
        candidates += [Candidate(10,0,(0,1),PUSCH_MU2,0,1,3.,(1.5,1.5)),
                       Candidate(11,0,(1,2),PUSCH_MU2,0,1,3.,(1.5,1.5))]
        state = UserState(np.eye(3),np.ones(3),np.ones(3),np.eye(3))
        data = candidates,build_conflict_model(candidates,config,state),config
        clock,cache = FakeClock(),MUSlackCache()
        calls=[]
        def provider(t):
            calls.append(t)
            if len(calls) in (1,3):
                clock.advance(4.)
            return np.eye(3)
        self.invoke(data=data,clock=clock,cache=cache,provider=provider,
                    drift_per_ms=[0.,0.,.02], refresh_rtt_ms=2.)
        result = self.invoke(data=data,clock=clock,cache=cache,provider=provider,
            drift_per_ms=[0.,0.,.02],refresh_rtt_ms=2.,start_time_ms=20.,time_budget_ms=10.)
        self.assertEqual(result.refreshed_groups,1)
        self.assertEqual(result.savings_reused_groups,1)
        self.assertEqual(result.saved_refresh_rtt_estimate_ms,0.)
        self.assertAlmostEqual(result.saved_certification_estimate_ms,2.5)
        self.assertEqual(result.refresh_request_messages,1)

    def test_insufficient_budget_refresh_is_not_reported_as_saved_rtt(self):
        result = self.invoke(time_budget_ms=1., refresh_rtt_ms=2.)
        self.assertTrue(result.refresh_skipped_budget)
        self.assertEqual(result.saved_refresh_estimate_ms,0.)
        self.assertTrue(result.reserve_exhausted)
        self.assertEqual(result.objective,result.su_objective)
        self.assertEqual(result.refresh_request_messages,0)

    def test_separate_mu_tail_leaves_the_declared_caller_budget(self):
        def run(new):
            clock,calls = FakeClock(),[]
            def provider(t):
                calls.append(t)
                if len(calls)>1:
                    clock.advance(1.)
                return np.eye(2)
            def fill_budget(*args,**kwargs):
                result=choose_wdr(*args,**kwargs)
                clock.advance(max(0.,kwargs["time_budget_ms"]-kwargs["external_validation_reserve_ms"]))
                return result
            common=dict(snapshot_key="tail",channels_at=provider,start_time_ms=0.,time_budget_ms=20.,
                drift_per_ms=0.,hold_ms=1.,clock=clock,wait=clock.wait,scheduler=fill_budget)
            result=(mu_slack_schedule(*make_mu_case(),cache=MUSlackCache(),**common) if new else
                    mu_lease_schedule(*make_mu_case(),cache=MULeaseCache(),**common))
            clock.advance(1.)  # The independent caller actually performs its check.
            return result,clock()
        old,old_end=run(False)
        new,new_end=run(True)
        self.assertEqual(old_end,.021)
        self.assertEqual(new_end,.020)
        self.assertEqual(new.remaining_caller_budget_ms,1.)
        self.assertEqual(new.caller_reserve_shortfall_ms,0.)
        self.assertEqual(new.objective,old.objective)

    def test_original_objective_and_protocol_survive_margin_changes(self):
        for condition in ("hard_binary","soft_interference","higher_order"):
            data=make_mu_case(condition)
            result=self.invoke(data=data,refresh_rtt_ms=2.)
            metrics=evaluate_solution(data[0],result.selected,data[1],data[2])
            self.assertEqual(result.objective,metrics["objective"])
            self.assertGreaterEqual(result.objective,result.su_objective)
            self.assertEqual(metrics["conflict_count"],0.)
            self.assertEqual(result.communication_bytes,11+24+41)
            self.assertEqual(result.actual_network_bytes,0)
            self.assertLess(result.receiver_records[0].cancellation_residual,1e-12)

    def test_policy_and_physical_stream_guards_are_retained(self):
        cache,clock=MUSlackCache(),FakeClock()
        provider=lambda t:np.eye(2)
        self.invoke(cache=cache,clock=clock,provider=provider,refresh_rtt_ms=2.)
        for change in ({"snapshot_key":"changed"},{"drift_per_ms":.01},
                       {"provider":lambda t:np.eye(2)},{"retained_fraction":0.},
                       {"value_gate":False},{"start_time_ms":1.}):
            options=dict(cache=cache,clock=clock,provider=provider,start_time_ms=100.)
            options.update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.invoke(**options)

    def test_real_value_gate_scheduler_preserves_the_original_objective(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            data = make_mu_case(condition)
            result = self.invoke(data=data, scheduler=None, time_budget_ms=1000.,
                scheduler_kwargs={"max_rounds":2, "max_regions_per_round":2,
                                  "max_region_size":3, "num_proposals":3})
            self.assertEqual(result.selected,[1])
            self.assertAlmostEqual(result.objective,
                evaluate_solution(data[0],result.selected,data[1],data[2])["objective"])
            self.assertEqual(result.solver_result.selected,[1])
            self.assertTrue(result.final_validity_records[0].eligible)
            self.assertAlmostEqual(result.solver_result.external_validation_reserve_ms,
                                   result.total_external_reserve_ms)

    def test_zero_retained_fraction_keeps_the_estimate_but_not_its_reserve(self):
        cache = MUSlackCache()
        provider = lambda t: np.eye(2)
        self.invoke(cache=cache,provider=provider,retained_fraction=0.,value_gate=False,
                    refresh_rtt_ms=2.)
        result = self.invoke(cache=cache,provider=provider,retained_fraction=0.,
            value_gate=False,start_time_ms=100.,refresh_rtt_ms=2.)
        self.assertEqual(result.saved_refresh_estimate_ms,2.25)
        self.assertEqual(result.retained_savings_ms,0.)
        self.assertEqual(result.total_external_reserve_ms,2.)
        self.assertFalse(result.value_gate)
    def test_invalid_options_fail_before_protocol_work(self):
        for option in ({"retained_fraction":-1.},{"retained_fraction":1.1},
                       {"caller_validation_reserve_ms":float("nan")},
                       {"outer_tail_floor_ms":-1.},{"cache":MULeaseCache()},
                       {"scheduler_kwargs":{"value_gate":False}}):
            with self.subTest(option=option),self.assertRaises(ValueError):
                self.invoke(**option)


if __name__=="__main__":
    unittest.main()