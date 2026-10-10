"""Value-of-interaction decisions, bounded local opportunity and baseline parity."""
from dataclasses import replace
from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np

import rrmbg.slack_aware_scheduler as slack
import rrmbg.completion_budget_scheduler as reference
from rrmbg.algorithms import greedy_wdr
from rrmbg.batch_scheduler import BatchProposal, compatible_proposals
from rrmbg.boundary_scheduler import conditional_value
from rrmbg.config import ScenarioConfig
from rrmbg.graph import build_conflict_model
from rrmbg.synthetic import Candidate, PUSCH_SU, UserState
from tests.test_adaptive_batch_scheduler import make_case, independent_value, apply_changes
from tests.test_local_adaptive_scheduler import eight_stars, prepare_case, event_values
from tests.test_deadline_local_scheduler import FakeClock, full_worker


def independent_actions(n=8):
    config = ScenarioConfig('value-gate-independent', n, n, 1, 1, condition='hard_binary')
    candidates = [Candidate(100+i, 0, (i,), PUSCH_SU, i, 1, 1., (1.,)) for i in range(n)]
    state = UserState(np.zeros((n, 1)), np.ones(n), np.ones(n), np.eye(n))
    return candidates, build_conflict_model(candidates, config, state), config


class GateDecisionTests(unittest.TestCase):
    def decision(self, **kwargs):
        args = dict(round_id=2, completed_waves=2, initial_objective=100.,
                    rtt_bound_ms=10., commit_delay_ms=5., recent_gains=(.1, .04))
        args.update(kwargs)
        return slack.value_gate_decision(**args)

    def test_history_prediction_and_declared_transport_price(self):
        decision = self.decision()
        self.assertEqual(decision.opportunity_kind, 'historical_prediction')
        self.assertEqual(decision.transport_cost_ms, 15.)
        self.assertAlmostEqual(decision.threshold_gain, .15)
        self.assertAlmostEqual(decision.historical_prediction, .05)
        self.assertEqual(decision.opportunity_gain, decision.historical_prediction)
        self.assertFalse(decision.admitted)
        self.assertEqual(decision.reason, 'low_historical_prediction')
        self.assertEqual(decision.current_region_upper_bounds, ())

    def test_protection_counts_completed_waves_not_loop_round_number(self):
        for waves in (0, 1):
            record = self.decision(round_id=20, completed_waves=waves, recent_gains=(0., 0.))
            self.assertTrue(record.protected)
            self.assertTrue(record.admitted)
            self.assertEqual(record.reason, 'protected_exploration')
        self.assertFalse(self.decision(completed_waves=2, recent_gains=(0., 0.)).admitted)

    def test_zero_reply_rtt_and_disabled_gate_always_continue(self):
        no_rtt = self.decision(rtt_bound_ms=0., commit_delay_ms=5.)
        self.assertTrue(no_rtt.admitted)
        self.assertEqual(no_rtt.reason, 'zero_rtt')
        disabled = self.decision(value_gate=False)
        self.assertTrue(disabled.admitted)
        self.assertEqual(disabled.reason, 'gate_disabled')

    def test_threshold_equality_and_scale_are_explicit(self):
        record = self.decision(initial_objective=-100., recent_gains=(0., .15))
        self.assertTrue(record.admitted)
        self.assertEqual(record.objective_scale, 100.)
        low_scale = self.decision(initial_objective=.001)
        self.assertEqual(low_scale.objective_scale, 1.)
        self.assertAlmostEqual(low_scale.threshold_gain, .0015)

    def test_recent_strong_gain_prevents_premature_history_stop(self):
        record = self.decision(recent_gains=(100., .4, 0.))
        self.assertEqual(record.recent_gains, (.4, 0.))
        self.assertAlmostEqual(record.historical_prediction, .2)
        self.assertTrue(record.admitted)
        self.assertEqual(record.reason, 'sufficient_prediction')

    def test_current_region_bound_is_distinct_from_the_forecast(self):
        record = self.decision(recent_gains=(10., 9.),
            current_region_upper_bounds=(.04, .06), prepared_roots=(2, 7), prepared_sizes=(3, 5))
        self.assertEqual(record.opportunity_kind, 'certified_current_regions')
        self.assertEqual(record.historical_prediction, 9.)
        self.assertAlmostEqual(record.opportunity_gain, .1)
        self.assertFalse(record.admitted)
        self.assertEqual(record.reason, 'low_current_region_bound')
        self.assertEqual(record.prepared_roots, (2, 7))

    def test_invalid_gate_controls_are_rejected(self):
        for change in ({'history_decay': -1}, {'history_decay': 1.1},
                       {'min_relative_gain_per_ms': -1}, {'recent_gains': (float('nan'),)},
                       {'recent_gains': (-1.,)}, {'min_exploration_rounds': -1},
                       {'rtt_bound_ms': float('inf')}, {'current_region_upper_bounds': (1.,)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decision(**change)


class LocalOpportunityBoundTests(unittest.TestCase):
    def test_multiple_compatible_proposals_from_one_region_share_one_local_bound(self):
        data = make_case('hard_binary')
        prepared, selected = prepare_case(data)
        self.assertEqual(sorted(selected), [0, 3])
        left = BatchProposal(7, 0, (0,), (1, 2), 1., (0,)*data[2].num_prbs)
        right = BatchProposal(7, 1, (3,), (4, 5), 1., (0,)*data[2].num_prbs)
        self.assertTrue(compatible_proposals(left, right, data[1]))
        union = apply_changes(selected, (left, right))
        gain = conditional_value(prepared.problem, union)-prepared.old_value
        self.assertAlmostEqual(gain, left.gain+right.gain)
        self.assertLessEqual(gain, prepared.upper_gain+1e-10)
        record = slack.value_gate_decision(round_id=2, completed_waves=2,
            initial_objective=100., rtt_bound_ms=10., commit_delay_ms=5.,
            recent_gains=(1., 1.), current_region_upper_bounds=(prepared.upper_gain,),
            prepared_roots=(prepared.root,), prepared_sizes=(len(prepared.problem.region),))
        self.assertEqual(record.opportunity_gain, prepared.upper_gain)
        self.assertEqual(len(record.current_region_upper_bounds), 1)

    def test_prepared_bounds_cover_all_local_subsets_for_each_objective(self):
        for condition in ('hard_binary', 'soft_interference', 'higher_order'):
            data = make_case(condition, 7)
            prepared, selected = prepare_case(data, (0, 1, 2, 3))
            problem = prepared.problem
            for count in range(len(problem.region)+1):
                for subset in combinations(problem.region, count):
                    indices = [problem.region.index(i) for i in subset]
                    if problem.blocked[indices].any() or problem.adjacency[np.ix_(indices, indices)].any():
                        continue
                    gain = conditional_value(problem, subset)-prepared.old_value
                    self.assertLessEqual(gain, prepared.upper_gain+1e-9)
            # The record identifies this region family, not the unscanned graph.
            decision = slack.value_gate_decision(round_id=2, completed_waves=2,
                initial_objective=independent_value(data, selected), rtt_bound_ms=5., commit_delay_ms=2.5,
                current_region_upper_bounds=(prepared.upper_gain,), prepared_roots=(prepared.root,),
                prepared_sizes=(4,), recent_gains=(0., 0.))
            self.assertEqual(decision.opportunity_kind, 'certified_current_regions')
            self.assertEqual(decision.prepared_sizes, (4,))


class SchedulingControlTests(unittest.TestCase):
    def test_history_stop_avoids_an_extra_exchange_after_two_protected_waves(self):
        data = independent_actions()
        clock = FakeClock()
        result = slack.slack_aware_boundary_schedule(*data, max_rounds=6,
            max_regions_per_round=1, max_region_size=1, rtt_bound_ms=2.,
            clock=clock, wait=clock.wait)
        self.assertEqual(result.transport_waves, 2)
        self.assertEqual(result.worker_exchange_waves, 2)
        self.assertEqual(result.history_gate_stops, 1)
        self.assertEqual(result.local_bound_gate_stops, 0)
        self.assertEqual(result.stop_reason, 'historical_value_gate')
        self.assertEqual(clock.waits, [.002, .002])
        self.assertEqual(result.request_messages, 2)
        self.assertEqual(result.response_messages, 2)
        self.assertEqual(result.objective, result.events[0].objective)
        last = result.gate_records[-1]
        self.assertEqual(last.completed_waves, 2)
        self.assertEqual(last.recent_gains, (0., 0.))
        self.assertFalse(last.admitted)
        self.assertEqual(result.value_gate_checks, len(result.gate_records))
        self.assertTrue(all(r.protected for r in result.gate_records[:-1]))

    def test_prepared_bound_can_stop_after_history_admits_a_later_wave(self):
        n = 8
        config = ScenarioConfig('one-star-and-singletons', n, n, 1, 1, condition='hard_binary')
        specifications = [(0, 2, 3.), (0, 1, 2.), (1, 1, 2.)]
        specifications += [(i-1, 1, 1.) for i in range(3, n)]
        candidates = [Candidate(100+i, 0, (i,), PUSCH_SU, start, length, weight, (weight,))
                      for i, (start, length, weight) in enumerate(specifications)]
        state = UserState(np.zeros((n, 1)), np.ones(n), np.ones(n), np.eye(n))
        model = build_conflict_model(candidates, config, state)
        clock = FakeClock()
        result = slack.slack_aware_boundary_schedule(candidates, model, config,
            max_rounds=5, max_regions_per_round=1, max_region_size=3,
            rtt_bound_ms=2., clock=clock, wait=clock.wait)
        self.assertEqual(result.local_bound_gate_stops, 1)
        self.assertEqual(result.history_gate_stops, 0)
        self.assertEqual(result.worker_exchange_waves, 2)
        self.assertEqual(result.preparation_calls, 3)
        self.assertEqual(result.stop_reason, 'current_region_value_gate')
        before, after = result.gate_records[-2:]
        self.assertEqual(before.opportunity_kind, 'historical_prediction')
        self.assertTrue(before.admitted)
        self.assertEqual(before.recent_gains, (1., 0.))
        self.assertEqual(before.historical_prediction, .5)
        self.assertEqual(after.opportunity_kind, 'certified_current_regions')
        self.assertFalse(after.admitted)
        self.assertEqual(after.current_region_upper_bounds, (0.,))
        self.assertEqual(result.request_messages, 2)
        self.assertEqual(result.response_messages, 2)
        self.assertAlmostEqual(result.objective-result.events[0].objective, 1.)

    def test_gate_trace_construction_is_included_in_return_packaging_time(self):
        clock = FakeClock()
        constructor = slack.SlackAwareScheduleResult
        def package(*args, **kwargs):
            self.assertTrue(kwargs['gate_records'])
            result = constructor(*args, **kwargs)
            clock.advance(3.)
            return result
        with patch.object(slack, 'SlackAwareScheduleResult', side_effect=package):
            result = slack.slack_aware_boundary_schedule(*independent_actions(),
                max_rounds=5, max_regions_per_round=1, max_region_size=1,
                rtt_bound_ms=2., clock=clock, wait=clock.wait)
        self.assertEqual(result.packaging_ms, 3.)
        self.assertEqual(result.runtime_ms, 7.)
        self.assertEqual(result.injected_wait_ms, 4.)
        for record in result.gate_records:
            if record.phase == 'prepared_regions':
                self.assertEqual(len(record.prepared_regions), len(record.current_region_upper_bounds))
                self.assertEqual(tuple(map(len, record.prepared_regions)), record.prepared_sizes)
                self.assertTrue(all(root in region for root, region in
                                    zip(record.prepared_roots, record.prepared_regions)))

    def test_gate_disabled_preserves_completion_path_work_and_wire(self):
        fields = ('selected', 'proposals', 'scored_candidates', 'request_bytes',
                  'response_bytes', 'commit_bytes', 'preparation_calls',
                  'worker_exchange_waves', 'cache_reuses')
        for condition in ('hard_binary', 'soft_interference', 'higher_order'):
            for seed in (0, 7):
                data = make_case(condition, seed)
                options = dict(max_rounds=4, max_regions_per_round=3, max_region_size=4, seed=seed)
                old = reference.completion_budget_boundary_schedule(*data, **options)
                new = slack.slack_aware_boundary_schedule(*data, value_gate=False, **options)
                self.assertEqual(event_values(new), event_values(old))
                for field in fields:
                    self.assertEqual(getattr(new, field), getattr(old, field), field)
                self.assertEqual(new.gate_records, ())
                self.assertEqual(new.value_gate_checks, 0)

    def test_zero_rtt_preserves_search_even_with_gate_enabled(self):
        data = independent_actions()
        options = dict(max_rounds=6, max_regions_per_round=1, max_region_size=1)
        old = reference.completion_budget_boundary_schedule(*data, **options)
        new = slack.slack_aware_boundary_schedule(*data, **options)
        self.assertEqual(new.selected, old.selected)
        self.assertEqual(new.worker_exchange_waves, old.worker_exchange_waves)
        self.assertEqual(new.communication_bytes, old.communication_bytes)
        self.assertEqual(new.history_gate_stops+new.local_bound_gate_stops, 0)
        self.assertTrue(all(r.reason == 'zero_rtt' for r in new.gate_records))

    def test_serial_thread_gate_decisions_are_fixed_work_deterministic(self):
        data = eight_stars()
        def run(backend):
            clock = FakeClock()
            return slack.slack_aware_boundary_schedule(*data, max_rounds=5,
                max_regions_per_round=4, max_region_size=3, rtt_bound_ms=2.,
                clock=clock, wait=clock.wait, backend=backend, max_workers=2)
        serial, threaded = run('serial'), run('thread')
        self.assertEqual(event_values(serial), event_values(threaded))
        self.assertEqual(serial.proposals, threaded.proposals)
        self.assertEqual(serial.communication_bytes, threaded.communication_bytes)
        self.assertEqual(serial.gate_records, threaded.gate_records)
        selected = list(serial.events[0].selected)
        for row in serial.round_records:
            selected = apply_changes(selected, row.accepted_proposals)
            self.assertAlmostEqual(independent_value(data, selected), row.after_objective)
        self.assertEqual(selected, serial.selected)
        self.assertGreater(serial.objective, serial.events[0].objective)

    def test_no_gate_or_message_for_zero_budget_and_negative_controls_fail(self):
        data = make_case()
        result = slack.slack_aware_boundary_schedule(*data, time_budget_ms=0.)
        self.assertEqual(result.selected, sorted(greedy_wdr(data[0], data[1]).selected))
        self.assertEqual(result.value_gate_checks, 0)
        self.assertEqual(result.communication_bytes, 0)
        for change in ({'min_exploration_rounds': -1}, {'history_decay': 2.},
                       {'min_relative_gain_per_ms': -1}):
            with self.assertRaises(ValueError):
                slack.slack_aware_boundary_schedule(*data, **change)

    def test_expired_worker_cannot_commit_even_during_protected_exploration(self):
        clock = FakeClock()
        def late(*args, **kwargs):
            result = full_worker(*args, **kwargs)
            clock.advance(100.)
            return result
        with patch.object(slack, 'run_deadline_worker', side_effect=late):
            result = slack.slack_aware_boundary_schedule(*make_case('hard_binary'),
                time_budget_ms=30., max_rounds=4, max_regions_per_round=1,
                max_region_size=3, rtt_bound_ms=2., clock=clock, wait=clock.wait)
        self.assertEqual(len(result.events), 1)
        self.assertEqual(result.accepted_steps, 0)
        self.assertEqual(result.commit_messages, 0)
        self.assertTrue(all(r.protected for r in result.gate_records))


if __name__ == '__main__':
    unittest.main()
