"""Controlled-clock properties of feedback-aware complete-return budgets."""
from dataclasses import replace
from itertools import combinations
import struct
import unittest
from unittest.mock import patch

import numpy as np

import rrmbg.deadline_local_scheduler as deadline
import rrmbg.local_adaptive_scheduler as local
from rrmbg.algorithms import greedy_wdr
from rrmbg.batch_scheduler import compatible_proposals
from tests.test_adaptive_batch_scheduler import (
    apply_changes, independent_value, make_case,
)
from tests.test_local_adaptive_scheduler import prepare_case, event_values, eight_stars


class FakeClock:
    def __init__(self):
        self.seconds = 0.
        self.waits = []

    def __call__(self):
        return self.seconds

    def advance(self, milliseconds):
        self.seconds += milliseconds / 1000.

    def wait(self, seconds):
        self.waits.append(seconds)
        self.seconds += seconds


def full_worker(prepared, region_id, round_id, seed, quota, pilot_proposals,
                stage_deadline, deadline_guard, response_compaction, clock):
    # Controller tests use deterministic complete portfolios, without asking
    # the real CPU clock to represent a virtual execution speed.
    return local.run_local_worker(prepared, region_id, round_id, seed, quota,
                                  pilot_proposals, None, False, response_compaction)


class CompletionBudgetTests(unittest.TestCase):
    def test_admission_reserves_reply_commit_acceptance_and_return(self):
        args = dict(rtt_bound_ms=4., commit_delay_ms=2.,
                    acceptance_reserve_ms=1., return_reserve_ms=.5,
                    min_compute_ms=2.)
        denied = deadline.admit_round(9.49, **args)
        admitted = deadline.admit_round(9.5, **args)
        self.assertFalse(denied.admitted)
        self.assertTrue(admitted.admitted)
        self.assertEqual(admitted.worker_allowance_ms, 2.)
        self.assertEqual(admitted.transport_reserve_ms, 6.)
        for remaining in (-3., 0., 5., 10., 100.):
            decision = deadline.admit_round(remaining, **args)
            self.assertEqual(decision.admitted, remaining >= 9.5)
            if decision.admitted:
                total = (decision.worker_allowance_ms + decision.transport_reserve_ms
                         + decision.acceptance_reserve_ms + decision.return_reserve_ms)
                self.assertAlmostEqual(total, remaining)
        for change in ({"rtt_bound_ms": -1}, {"commit_delay_ms": -1},
                       {"return_reserve_ms": float("nan")},
                       {"acceptance_reserve_ms": float("inf")}):
            with self.assertRaises(ValueError):
                deadline.admit_round(10., **(args | change))

    def test_request_extension_carries_relative_budget_without_clock_origin(self):
        prepared, _ = prepare_case(make_case(seed=7), (0, 1, 2))
        args = dict(round_id=3, region_id=2, seed=17, quota=5, pilot_proposals=2)
        original = local.encode_local_request(prepared, **args)
        unbudgeted = deadline.encode_deadline_request(prepared, **args)
        encoded = deadline.encode_deadline_request(
            prepared, **args, worker_allowance_ms=12., rtt_bound_ms=4.,
            acceptance_reserve_ms=1., commit_delay_ms=2., return_reserve_ms=.5)
        self.assertEqual(unbudgeted, original)
        self.assertEqual(encoded[:-44], original)
        self.assertEqual(len(encoded), 92+14*3+8*len(prepared.touched_resources))
        self.assertEqual(struct.unpack("<I5d", encoded[-44:]), (3, 12., 4., 1., 2., .5))

    def test_clock_bridge_passes_remaining_duration_to_real_kernel(self):
        prepared, _ = prepare_case(make_case())
        clock = FakeClock()
        clock.seconds = 10.
        sentinel = object()
        with patch.object(deadline, "perf_counter", return_value=1000.), \
                patch.object(deadline, "run_local_worker", return_value=sentinel) as worker:
            actual = deadline.run_deadline_worker(
                prepared, 2, 3, 17, 5, 2, 10.012, True, True, clock)
            self.assertIs(actual, sentinel)
            self.assertAlmostEqual(worker.call_args.args[6], 1000.012)
            calls_before = worker.call_count
            expired = deadline.run_deadline_worker(
                prepared, 2, 3, 17, 5, 2, 9., True, True, clock)
            self.assertEqual(worker.call_count, calls_before)
            self.assertEqual(expired.proposals, ())
            self.assertEqual(expired.scored_candidates, 0)
            self.assertTrue(expired.guard_stopped)
            deadline.run_deadline_worker(
                prepared, 2, 3, 17, 5, 2, None, True, True, clock)
            self.assertIsNone(worker.call_args.args[6])

    def test_insufficient_cold_budget_sends_nothing_and_keeps_wdr(self):
        data = make_case("hard_binary")
        clock = FakeClock()
        with patch.object(deadline, "prepare_boundary",
                          side_effect=AssertionError("must stop before region preparation")):
            result = deadline.deadline_local_boundary_schedule(
                *data, time_budget_ms=7., rtt_bound_ms=5.,
                clock=clock, wait=clock.wait)
        self.assertEqual(result.selected, sorted(greedy_wdr(data[0], data[1]).selected))
        self.assertEqual(result.admission_rejections, 1)
        self.assertEqual(result.transport_waves, 0)
        self.assertEqual(result.request_messages, 0)
        self.assertEqual(result.communication_bytes, 0)
        self.assertEqual(clock.waits, [])
        self.assertEqual(result.round_budget_records[0].phase, "round_start")
        self.assertFalse(result.round_budget_records[0].admitted)


class TransportAndCommitTests(unittest.TestCase):
    def run_virtual(self, controller="reserved", **kwargs):
        clock = kwargs.pop("clock", FakeClock())
        wait = kwargs.pop("wait", clock.wait)
        options = dict(max_rounds=1, max_regions_per_round=1, max_region_size=3,
                       time_budget_ms=100., rtt_bound_ms=4., deadline_guard=False,
                       clock=clock, wait=wait, controller=controller)
        options.update(kwargs)
        with patch.object(deadline, "run_deadline_worker", side_effect=full_worker):
            result = deadline.deadline_local_boundary_schedule(
                *make_case("hard_binary"), **options)
        return result, clock

    def test_legacy_and_reserved_really_wait_for_identical_transport(self):
        for controller in ("legacy", "reserved"):
            result, clock = self.run_virtual(controller)
            self.assertEqual(result.transport_waves, 1)
            self.assertEqual(result.commit_notices, 1)
            self.assertEqual(clock.waits, [.004, .002])
            self.assertAlmostEqual(result.runtime_ms, 6.)
            self.assertAlmostEqual(result.injected_wait_ms, 6.)
            self.assertEqual(result.planned_transport_ms, 6.)
            self.assertEqual([t.phase for t in result.transport_records],
                             ["worker_reply", "commit_notice"])
            self.assertEqual([t.planned_ms for t in result.transport_records], [4., 2.])
            self.assertAlmostEqual(result.events[-1].elapsed_ms, 6.)
            self.assertGreater(result.objective, result.events[0].objective)
            self.assertEqual(result.worker_exchange_waves, result.rounds)
            self.assertEqual(result.supplemental_request_messages, 0)
            self.assertEqual(result.request_messages, result.regions_attempted)
            self.assertEqual(result.response_messages, result.regions_attempted)
            self.assertEqual(result.actual_network_bytes, 0)

    def test_latency_is_applied_before_later_admission_not_added_after_run(self):
        clock = FakeClock()
        def expensive_worker(*args, **kwargs):
            answer = full_worker(*args, **kwargs)
            clock.advance(2.)
            return answer

        with patch.object(deadline, "run_deadline_worker", side_effect=expensive_worker):
            result = deadline.deadline_local_boundary_schedule(
                *make_case("hard_binary"), max_rounds=4, max_regions_per_round=1,
                max_region_size=3, time_budget_ms=11., rtt_bound_ms=4.,
                clock=clock, wait=clock.wait, deadline_guard=False)
        self.assertEqual(result.rounds, 1)
        self.assertEqual(result.transport_waves, 1)
        self.assertEqual(result.commit_notices, 1)
        self.assertEqual(clock.waits, [.004, .002])
        last = result.round_budget_records[-1]
        self.assertEqual(last.phase, "round_start")
        self.assertFalse(last.admitted)
        self.assertAlmostEqual(last.remaining_ms, 3.)
        self.assertAlmostEqual(result.runtime_ms, 8.)

    def test_precommit_reserve_refuses_delivery_that_would_use_return_budget(self):
        clock = FakeClock()
        evaluate = deadline.evaluate_solution
        calls = []
        def validation(*args, **kwargs):
            result = evaluate(*args, **kwargs)
            calls.append(True)
            if len(calls) > 1:
                clock.advance(3.)
            return result
        with patch.object(deadline, "evaluate_solution", side_effect=validation):
            result, _ = self.run_virtual(
                clock=clock, time_budget_ms=10., rtt_bound_ms=2.,
                acceptance_reserve_ms=.5, return_reserve_ms=5.)
        self.assertEqual(result.precommit_rejections, 1)
        self.assertEqual(result.commit_notices, 0)
        self.assertEqual(result.commit_messages, 0)
        self.assertEqual(len(result.events), 1)
        self.assertEqual(result.selected, list(result.events[0].selected))
        last = result.round_budget_records[-1]
        self.assertEqual(last.phase, "precommit")
        self.assertFalse(last.admitted)
        self.assertAlmostEqual(last.remaining_ms, 5.)

    def test_validation_finishing_late_cannot_publish_a_new_incumbent(self):
        clock = FakeClock()
        evaluate = deadline.evaluate_solution
        calls = []
        def late_validation(*args, **kwargs):
            metrics = evaluate(*args, **kwargs)
            calls.append(True)
            if len(calls) > 1:
                clock.advance(200.)
            return metrics
        with patch.object(deadline, "evaluate_solution", side_effect=late_validation):
            result, _ = self.run_virtual(clock=clock)
        self.assertEqual(result.late_batch_discards, 1)
        self.assertEqual(result.commit_messages, 0)
        self.assertEqual(len(result.events), 1)
        self.assertEqual(result.selected, list(result.events[0].selected))
        self.assertEqual(result.round_records[0].accepted_proposals, ())

    def test_overslept_commit_is_counted_but_not_exposed_as_accepted(self):
        clock = FakeClock()
        def oversleep(seconds):
            clock.wait(seconds)
            if len(clock.waits) == 2:
                clock.advance(200.)
        result, _ = self.run_virtual(clock=clock, wait=oversleep)
        self.assertEqual(result.transport_waves, 1)
        self.assertEqual(result.commit_notices, 1)
        self.assertGreater(result.commit_messages, 0)
        self.assertGreater(result.commit_bytes, 0)
        self.assertEqual(result.late_batch_discards, 1)
        self.assertEqual(len(result.events), 1)
        self.assertEqual(result.selected, list(result.events[0].selected))
        self.assertEqual(result.round_records[0].accepted_proposals, ())
        self.assertAlmostEqual(result.injected_wait_ms, 206.)
        self.assertEqual(result.planned_transport_ms, 6.)
        self.assertGreater(result.deadline_overshoot_ms, 0.)
        self.assertEqual(len(result.commit_attempt_records), 1)
        attempt = result.commit_attempt_records[0]
        self.assertFalse(attempt.accepted)
        self.assertAlmostEqual(attempt.validation_complete_ms, 4.)
        self.assertAlmostEqual(attempt.commit_complete_ms, 206.)
        self.assertEqual(result.commit_bytes, attempt.packet_bytes * attempt.recipients)
        self.assertEqual(result.commit_messages, attempt.recipients)
        self.assertGreater(attempt.objective_after, attempt.objective_before)

    def test_history_reduces_quotas_before_dispatch_without_an_extra_wave(self):
        clock = FakeClock()
        def measured_worker(*args, **kwargs):
            answer = full_worker(*args, **kwargs)
            clock.advance(.2 * args[4])
            return answer
        with patch.object(deadline, "run_deadline_worker", side_effect=measured_worker):
            result = deadline.deadline_local_boundary_schedule(
                *eight_stars(), max_rounds=2, max_regions_per_round=8, max_region_size=3,
                num_proposals=8, proposal_budget_per_round=40, time_budget_ms=26.,
                rtt_bound_ms=4., clock=clock, wait=clock.wait, deadline_guard=False)
        dispatches = [r for r in result.round_budget_records if r.phase == "dispatch"]
        self.assertEqual(len(dispatches), 2)
        self.assertLess(dispatches[1].worker_allowance_ms, dispatches[1].compute_estimate_ms)
        self.assertGreater(result.quota_reductions, 0)
        first = sum(r.quota for r in result.quota_records if r.round_id == 0)
        second = sum(r.quota for r in result.quota_records if r.round_id == 1)
        self.assertEqual(first, 40)
        self.assertLess(second, first)
        self.assertTrue(all(r.quota >= 2 for r in result.quota_records))
        self.assertEqual(result.transport_waves, 2)
        self.assertEqual(result.supplemental_request_messages, 0)
        self.assertLessEqual(result.runtime_ms, 26.)
        for record in result.proposal_transmission_records:
            self.assertEqual([p.proposal_id for p in record.generated],
                             list(range(len(record.generated))))

    def test_each_dispatch_accounts_for_budget_packets_and_compacted_replies(self):
        result, _ = self.run_virtual(max_regions_per_round=2)
        self.assertEqual(result.deadline_packet_bytes, 44*result.request_messages)
        self.assertEqual(result.worker_exchange_waves, 1)
        self.assertEqual(result.transport_waves, 1)
        requests = replies = 0
        for record, region in zip(result.proposal_transmission_records, result.region_records):
            request = 92+14*len(region.region)
            response = 16+sum(20+4*(len(p.removed)+len(p.added))
                              for p in record.transmitted)
            self.assertEqual(record.request_bytes, request)
            self.assertEqual(record.response_bytes, response)
            self.assertEqual((record.request_packets, record.response_packets), (1, 1))
            requests += request
            replies += response
        self.assertEqual(result.request_bytes, requests)
        self.assertEqual(result.response_bytes, replies)
        self.assertEqual(result.communication_bytes, requests+replies+result.commit_bytes)
        dispatch = next(r for r in result.round_budget_records if r.phase == "dispatch")
        self.assertTrue(dispatch.admitted)
        self.assertAlmostEqual(
            dispatch.worker_allowance_ms+dispatch.rtt_reserve_ms+dispatch.commit_reserve_ms
            +dispatch.acceptance_reserve_ms+dispatch.return_reserve_ms,
            dispatch.remaining_ms)


class DeadlineSearchTests(unittest.TestCase):
    def test_unbudgeted_zero_latency_preserves_old_local_work_and_wire(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            for seed in (0, 7, 19):
                data = make_case(condition, seed)
                options = dict(max_rounds=3, max_regions_per_round=4, max_region_size=4,
                               num_proposals=8, seed=seed, deadline_guard=False)
                old = local.local_adaptive_boundary_batch_schedule(*data, **options)
                for controller in ("legacy", "reserved"):
                    new = deadline.deadline_local_boundary_schedule(
                        *data, controller=controller, **options)
                    self.assertEqual(event_values(new), event_values(old))
                    for name in ("selected", "proposals", "scored_candidates",
                                 "request_bytes", "response_bytes", "commit_bytes",
                                 "worker_exchange_waves", "preparation_calls"):
                        self.assertEqual(getattr(new, name), getattr(old, name), name)
                    self.assertEqual(new.deadline_packet_bytes, 0)

    def test_caches_are_round_scoped_and_all_batches_match_original_objective(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            data = make_case(condition, 7)
            prepared_objects = []
            prepare = deadline.prepare_boundary
            def observe(*args, **kwargs):
                item = prepare(*args, **kwargs)
                prepared_objects.append(item)
                return item
            with patch.object(deadline, "prepare_boundary", side_effect=observe):
                result = deadline.deadline_local_boundary_schedule(
                    *data, max_rounds=3, max_regions_per_round=4, max_region_size=4,
                    num_proposals=8, seed=17, deadline_guard=False)
            self.assertEqual(len({id(p) for p in prepared_objects}), len(prepared_objects))
            self.assertEqual(result.preparation_calls, len(prepared_objects))
            self.assertEqual(result.incumbent_value_evaluations, len(prepared_objects))
            before = list(result.events[0].selected)
            for record in result.round_records:
                self.assertAlmostEqual(independent_value(data, before), record.before_objective)
                for a, b in combinations(record.accepted_proposals, 2):
                    self.assertTrue(compatible_proposals(a, b, data[1]))
                after = apply_changes(before, record.accepted_proposals)
                self.assertAlmostEqual(independent_value(data, after), record.after_objective)
                self.assertAlmostEqual(record.after_objective-record.before_objective,
                                       sum(p.gain for p in record.accepted_proposals))
                before = after
            self.assertEqual(before, result.selected)
            self.assertGreaterEqual(result.objective, result.events[0].objective)

    def test_serial_thread_fixed_work_parity_and_baseline_protection(self):
        data = eight_stars()
        options = dict(max_rounds=3, max_regions_per_round=8, max_region_size=3,
                       num_proposals=8, seed=17, deadline_guard=False)
        serial = deadline.deadline_local_boundary_schedule(*data, **options)
        threaded = deadline.deadline_local_boundary_schedule(
            *data, backend="thread", max_workers=2, **options)
        self.assertEqual(event_values(serial), event_values(threaded))
        self.assertEqual(serial.proposals, threaded.proposals)
        self.assertEqual(serial.communication_bytes, threaded.communication_bytes)
        self.assertEqual(serial.objective, independent_value(data, serial.selected))
        self.assertGreater(serial.objective, serial.events[0].objective)

    def test_zero_budgets_do_not_dispatch_and_invalid_reserves_are_rejected(self):
        data = make_case("hard_binary")
        for options in ({"time_budget_ms": 0}, {"max_rounds": 0},
                        {"proposal_budget_per_round": 0}, {"max_regions_per_round": 0}):
            clock = FakeClock()
            result = deadline.deadline_local_boundary_schedule(
                *data, clock=clock, wait=clock.wait, rtt_bound_ms=5., **options)
            self.assertEqual(result.selected, sorted(greedy_wdr(data[0], data[1]).selected))
            self.assertEqual(result.communication_bytes, 0)
            self.assertEqual(clock.waits, [])
        for options in ({"time_budget_ms": -1}, {"rtt_bound_ms": -1},
                        {"commit_delay_ms": -1}, {"acceptance_reserve_ms": -1},
                        {"return_reserve_ms": float("nan")}, {"controller": "other"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                deadline.deadline_local_boundary_schedule(*data, **options)


if __name__ == "__main__":
    unittest.main()
