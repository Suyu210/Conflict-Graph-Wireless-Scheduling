"""Full-stage admission, cached-prefix safety and end-to-end accounting."""
from itertools import combinations
import unittest
from unittest.mock import patch

import numpy as np

import rrmbg.completion_budget_scheduler as completion
import rrmbg.deadline_local_scheduler as previous
from rrmbg.algorithms import greedy_wdr
from rrmbg.boundary_scheduler import conditional_value
from tests.test_adaptive_batch_scheduler import make_case, apply_changes, independent_value
from tests.test_local_adaptive_scheduler import eight_stars, prepare_case, event_values
from tests.test_deadline_local_scheduler import FakeClock, full_worker


class FullStageAdmissionTests(unittest.TestCase):
    def test_phase_admission_is_explicit_and_rejects_invalid_costs(self):
        self.assertFalse(completion.admit_phase(3.99, 1., 3.))
        self.assertTrue(completion.admit_phase(4., 1., 3.))
        self.assertFalse(completion.admit_phase(-1., 0., 0.))
        for values in ((1., -1., 0.), (1., 0., -1.), (float('nan'), 0., 0.)):
            with self.assertRaises(ValueError):
                completion.admit_phase(*values)

    def test_zero_budget_keeps_wdr_without_optional_preprocessing_or_executor(self):
        data = make_case('hard_binary')
        for options in ({'time_budget_ms': 0}, {'time_budget_ms': .5},
                        {'max_rounds': 0}, {'proposal_budget_per_round': 0}):
            with patch.object(completion, '_incidence', side_effect=AssertionError), \
                    patch.object(completion, 'ThreadPoolExecutor', side_effect=AssertionError):
                result = completion.completion_budget_boundary_schedule(
                    *data, backend='thread', **options)
            self.assertEqual(result.selected, sorted(greedy_wdr(data[0], data[1]).selected))
            self.assertEqual(result.communication_bytes, 0)
            self.assertEqual(result.preparation_calls, 0)

    def test_cold_budget_reserves_construction_preparation_and_external_return(self):
        clock = FakeClock()
        with patch.object(completion, '_incidence', side_effect=AssertionError):
            result = completion.completion_budget_boundary_schedule(
                *make_case('hard_binary'), time_budget_ms=4., clock=clock)
        self.assertEqual(result.admission_rejections, 1)
        self.assertEqual(result.worker_exchange_waves, 0)
        record, = result.phase_budget_records
        self.assertEqual(record.phase, 'preprocessing')
        self.assertFalse(record.admitted)
        self.assertAlmostEqual(record.remaining_ms, 3.)
        self.assertGreater(record.stage_estimate_ms+record.tail_reserve_ms, record.remaining_ms)
        self.assertEqual(result.remaining_external_budget_ms, 4.)

    def test_prepared_prefix_can_dispatch_after_next_construction_is_denied(self):
        clock = FakeClock()
        build = completion.build_region_with_budget
        def expensive_build(*args, **kwargs):
            answer = build(*args, **kwargs)
            clock.advance(2.)
            return answer
        with patch.object(completion, 'build_region_with_budget', side_effect=expensive_build), \
                patch.object(completion, 'run_deadline_worker', side_effect=full_worker):
            result = completion.completion_budget_boundary_schedule(
                *eight_stars(), max_rounds=1, max_regions_per_round=8,
                max_region_size=3, time_budget_ms=10., clock=clock, wait=clock.wait)
        self.assertEqual(result.preparation_calls, 2)
        self.assertEqual(result.regions_attempted, 2)
        self.assertEqual(result.construction_admission_rejections, 1)
        self.assertEqual(result.worker_exchange_waves, 1)
        self.assertGreater(result.objective, result.events[0].objective)
        decisions = [r for r in result.phase_budget_records if r.phase == 'construction']
        self.assertTrue(decisions[0].admitted)
        self.assertEqual(decisions[0].observed_ms, 2.)
        self.assertEqual(decisions[1].stage_estimate_ms, 2.5)
        self.assertFalse(decisions[-1].admitted)
        self.assertLessEqual(result.runtime_ms, 9.)

    def test_preparation_worst_observation_updates_next_construction_reserve(self):
        clock = FakeClock()
        prepare = completion.prepare_boundary_with_budget
        def expensive_prepare(*args, **kwargs):
            answer = prepare(*args, **kwargs)
            clock.advance(3.)
            return answer
        with patch.object(completion, 'prepare_boundary_with_budget', side_effect=expensive_prepare), \
                patch.object(completion, 'run_deadline_worker', side_effect=full_worker):
            result = completion.completion_budget_boundary_schedule(
                *eight_stars(), max_rounds=1, max_regions_per_round=8,
                max_region_size=3, time_budget_ms=13., clock=clock, wait=clock.wait)
        self.assertEqual(result.preparation_calls, 2)
        self.assertEqual(result.preparation_ms, 6.)
        self.assertEqual(result.incumbent_value_evaluations, 2)
        prepares = [r for r in result.phase_budget_records if r.phase == 'preparation']
        self.assertEqual(prepares[0].stage_estimate_ms, .5)
        self.assertEqual(prepares[1].stage_estimate_ms, 3.75)
        builds = [r for r in result.phase_budget_records if r.phase == 'construction']
        self.assertFalse(builds[-1].admitted)
        self.assertGreaterEqual(builds[-1].tail_reserve_ms, 3.75)
        self.assertEqual(result.worker_exchange_waves, 1)

    def test_atomic_boundary_overrun_stops_before_preparation(self):
        clock = FakeClock()
        boundary = completion._boundary
        def expensive_boundary(*args, **kwargs):
            result = boundary(*args, **kwargs)
            clock.advance(9.)
            return result
        with patch.object(completion, '_boundary', side_effect=expensive_boundary), \
                patch.object(completion, 'prepare_boundary_with_budget', side_effect=AssertionError):
            result = completion.completion_budget_boundary_schedule(
                *eight_stars(), time_budget_ms=12., clock=clock, wait=clock.wait)
        self.assertEqual(result.preparation_admission_rejections, 1)
        self.assertEqual(result.preparation_calls, 0)
        self.assertEqual(result.transport_waves, 0)
        self.assertEqual(result.selected, list(result.events[0].selected))
        self.assertGreaterEqual(result.remaining_external_budget_ms, 1.)

    def test_reserve_inputs_are_checked(self):
        for name in ('construction_reserve_ms', 'preparation_reserve_ms',
                     'packaging_reserve_ms', 'external_validation_reserve_ms'):
            for value in (-1., float('inf'), float('nan')):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    completion.completion_budget_boundary_schedule(
                        *make_case(), **{name: value})


class CooperativeHelpersTests(unittest.TestCase):
    def test_partial_region_retains_all_selected_hard_blockers(self):
        adjacency = np.zeros((5, 5), bool)
        for a, b in ((0, 1), (0, 2), (3, 4)):
            adjacency[a, b] = adjacency[b, a] = True
        related = np.ones((5, 5), bool)
        np.fill_diagonal(related, False)
        ticks = iter((0., .002))
        region, stopped = completion.build_region_with_budget(
            0, (1, 2, 4), adjacency, related, np.ones(5), 5,
            deadline=.001, clock=lambda: next(ticks))
        self.assertTrue(stopped)
        self.assertEqual(region, (0, 1, 2))
        expired, stopped = completion.build_region_with_budget(
            0, (1, 2), adjacency, related, np.ones(5), 5,
            deadline=0., clock=lambda: 0.)
        self.assertIsNone(expired)
        self.assertTrue(stopped)

    def test_truncated_clique_cover_keeps_a_valid_conditional_gain_upper_bound(self):
        data = make_case('higher_order', 7)
        reference, _ = prepare_case(data)
        ticks = iter((0., .002))
        prepared, truncated = completion.prepare_boundary_with_budget(
            reference.problem, reference.root, reference.touched_resources,
            reference.num_resources, deadline=.001, clock=lambda: next(ticks))
        self.assertTrue(truncated)
        self.assertGreaterEqual(prepared.upper_gain+1e-10, reference.upper_gain)
        problem = prepared.problem
        for size in range(len(problem.region)+1):
            for selected in combinations(problem.region, size):
                local_ids = [problem.region.index(i) for i in selected]
                if problem.blocked[local_ids].any():
                    continue
                if problem.adjacency[np.ix_(local_ids, local_ids)].any():
                    continue
                gain = conditional_value(problem, selected)-prepared.old_value
                self.assertLessEqual(gain, prepared.upper_gain+1e-9)
        np.testing.assert_array_equal(prepared.warm_mask, reference.warm_mask)
        self.assertEqual(prepared.old_value, reference.old_value)
        expired, truncated = completion.prepare_boundary_with_budget(
            reference.problem, reference.root, reference.touched_resources,
            reference.num_resources, deadline=0., clock=lambda: 0.)
        self.assertIsNone(expired)
        self.assertTrue(truncated)

    def test_ample_helper_budget_matches_reference_without_truncation(self):
        reference, _ = prepare_case(make_case('higher_order', 7))
        prepared, truncated = completion.prepare_boundary_with_budget(
            reference.problem, reference.root, reference.touched_resources,
            reference.num_resources, deadline=100., clock=lambda: 0.)
        self.assertFalse(truncated)
        self.assertEqual(prepared.upper_gain, reference.upper_gain)
        self.assertEqual(prepared.old_value, reference.old_value)
        np.testing.assert_array_equal(prepared.int_adjacency, reference.int_adjacency)


class CompletedReturnTests(unittest.TestCase):
    def test_result_packaging_time_is_in_runtime_and_remaining_external_budget(self):
        clock = FakeClock()
        constructor = completion.CompletionBudgetScheduleResult
        def package(*args, **kwargs):
            result = constructor(*args, **kwargs)
            clock.advance(2.)
            return result
        with patch.object(completion, 'CompletionBudgetScheduleResult', side_effect=package):
            result = completion.completion_budget_boundary_schedule(
                *make_case(), max_rounds=0, time_budget_ms=10., clock=clock)
        self.assertEqual(result.packaging_ms, 2.)
        self.assertEqual(result.runtime_ms, 2.)
        self.assertEqual(result.remaining_external_budget_ms, 8.)
        self.assertEqual(result.deadline_overshoot_ms, 0.)

    def test_dispatch_allowance_excludes_external_and_packaging_reserves(self):
        clock = FakeClock()
        with patch.object(completion, 'run_deadline_worker', side_effect=full_worker):
            result = completion.completion_budget_boundary_schedule(
                *make_case('hard_binary'), time_budget_ms=30., rtt_bound_ms=4.,
                external_validation_reserve_ms=3., packaging_reserve_ms=2.,
                return_reserve_ms=.5, max_rounds=1, clock=clock, wait=clock.wait)
        record = next(r for r in result.round_budget_records if r.phase == 'dispatch')
        self.assertEqual(record.remaining_ms, 27.)
        self.assertEqual(record.return_reserve_ms, 2.5)
        self.assertAlmostEqual(record.worker_allowance_ms+record.rtt_reserve_ms+
            record.commit_reserve_ms+record.acceptance_reserve_ms+
            record.return_reserve_ms, record.remaining_ms)
        self.assertEqual(result.deadline_packet_bytes, 44*result.request_messages)
        self.assertEqual(clock.waits, [.004, .002])
        self.assertEqual(result.transport_waves, 1)
        self.assertEqual(result.commit_notices, 1)
        self.assertEqual(result.runtime_ms, 6.)
        self.assertEqual(result.remaining_external_budget_ms, 24.)
        self.assertEqual(result.actual_network_bytes, 0)

    def test_worker_finishing_after_reserved_deadline_cannot_commit(self):
        clock = FakeClock()
        def late_worker(*args, **kwargs):
            answer = full_worker(*args, **kwargs)
            clock.advance(20.)
            return answer
        with patch.object(completion, 'run_deadline_worker', side_effect=late_worker):
            result = completion.completion_budget_boundary_schedule(
                *make_case('hard_binary'), time_budget_ms=20.,
                external_validation_reserve_ms=3., max_rounds=1, clock=clock)
        self.assertEqual(result.accepted_steps, 0)
        self.assertEqual(result.commit_messages, 0)
        self.assertEqual(result.selected, list(result.events[0].selected))
        self.assertEqual(result.worker_exchange_waves, 1)

    def test_commit_oversleep_counts_sent_packet_without_accepting_selection(self):
        clock = FakeClock()
        def oversleep(seconds):
            clock.wait(seconds)
            if len(clock.waits) == 2:
                clock.advance(100.)
        with patch.object(completion, 'run_deadline_worker', side_effect=full_worker):
            result = completion.completion_budget_boundary_schedule(
                *make_case('hard_binary'), time_budget_ms=30., rtt_bound_ms=4.,
                max_rounds=1, clock=clock, wait=oversleep)
        self.assertEqual(result.commit_notices, 1)
        self.assertGreater(result.commit_bytes, 0)
        self.assertEqual(result.late_batch_discards, 1)
        self.assertFalse(result.commit_attempt_records[0].accepted)
        self.assertEqual(len(result.events), 1)


class FixedWorkPreservationTests(unittest.TestCase):
    def test_no_budget_keeps_reference_trajectory_work_and_protocol(self):
        for condition in ('hard_binary', 'soft_interference', 'higher_order'):
            for seed in (0, 7, 19):
                data = make_case(condition, seed)
                options = dict(max_rounds=3, max_regions_per_round=4, max_region_size=4,
                               num_proposals=8, seed=seed, deadline_guard=False)
                old = previous.deadline_local_boundary_schedule(*data, **options)
                new = completion.completion_budget_boundary_schedule(*data, **options)
                self.assertEqual(event_values(new), event_values(old))
                for field in ('selected', 'proposals', 'scored_candidates',
                              'request_bytes', 'response_bytes', 'commit_bytes',
                              'worker_exchange_waves', 'preparation_calls',
                              'incumbent_value_evaluations', 'cache_reuses'):
                    self.assertEqual(getattr(new, field), getattr(old, field), field)
                self.assertEqual(new.deadline_packet_bytes, 0)
                self.assertEqual(new.phase_budget_records, ())
                self.assertIsNone(new.remaining_external_budget_ms)
                self.assertGreaterEqual(new.runtime_ms, new.packaging_ms)

    def test_serial_thread_parity_and_round_objective_replay(self):
        data = eight_stars()
        options = dict(max_rounds=3, max_regions_per_round=8,
                       max_region_size=3, seed=17, deadline_guard=False)
        serial = completion.completion_budget_boundary_schedule(*data, **options)
        threaded = completion.completion_budget_boundary_schedule(
            *data, backend='thread', max_workers=2, **options)
        self.assertEqual(event_values(serial), event_values(threaded))
        self.assertEqual(serial.proposals, threaded.proposals)
        self.assertEqual(serial.communication_bytes, threaded.communication_bytes)
        selected = list(serial.events[0].selected)
        for record in serial.round_records:
            self.assertAlmostEqual(independent_value(data, selected), record.before_objective)
            selected = apply_changes(selected, record.accepted_proposals)
            self.assertAlmostEqual(independent_value(data, selected), record.after_objective)
            self.assertAlmostEqual(record.after_objective-record.before_objective,
                                   sum(p.gain for p in record.accepted_proposals))
        self.assertEqual(selected, serial.selected)
        self.assertGreater(serial.objective, serial.events[0].objective)


if __name__ == '__main__':
    unittest.main()
