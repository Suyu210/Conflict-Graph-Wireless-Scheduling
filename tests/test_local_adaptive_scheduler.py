"""Properties of round-scoped caches, local quotas and compact batch replies."""
from dataclasses import replace
from itertools import combinations
import struct
import unittest
from unittest.mock import patch

import numpy as np

import rrmbg.adaptive_batch_scheduler as adaptive
import rrmbg.local_adaptive_scheduler as local
from rrmbg.algorithms import greedy_wdr
from rrmbg.batch_scheduler import BatchProposal, compatible_proposals, encode_proposal_response
from rrmbg.boundary_scheduler import build_boundary
from rrmbg.config import ScenarioConfig
from rrmbg.graph import build_conflict_model
from rrmbg.synthetic import Candidate, PUSCH_SU, UserState
from tests.test_adaptive_batch_scheduler import (
    apply_changes, compare_proposals, independent_value, make_case, resources,
)


def prepare_case(data, region=None, root=None, before=None):
    region = tuple(range(len(data[0]))) if region is None else tuple(region)
    before = greedy_wdr(data[0], data[1]).selected if before is None else before
    boundary = build_boundary(*data, before, region)
    prepared = local.prepare_boundary(
        boundary, region[0] if root is None else root,
        resources(data, region), data[2].num_prbs)
    return prepared, before


def eight_stars():
    n = 24
    config = ScenarioConfig("local-quota", n, 16, 1, 1, condition="hard_binary")
    candidates = []
    for block in range(8):
        for offset, (start, length, weight) in enumerate(((0, 2, 3.), (0, 1, 2.), (1, 1, 2.))):
            i = block * 3 + offset
            candidates.append(Candidate(100+i, 0, (i,), PUSCH_SU, 2*block+start,
                                        length, weight, (weight,)))
    state = UserState(np.zeros((n, 1)), np.ones(n), np.ones(n), np.eye(n))
    return candidates, build_conflict_model(candidates, config, state), config


def event_values(result):
    return [(event.selected, event.objective) for event in result.events]


class PreparedBoundaryTests(unittest.TestCase):
    def test_cached_kernel_preserves_proposals_and_full_objective(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            for seed in (0, 19, 41):
                data = make_case(condition, seed)
                for region in ((0, 1, 2), (1, 3, 4), tuple(range(6))):
                    prepared, before = prepare_case(data, region)
                    actual = local.generate_prepared_portfolio(prepared, 2, 3, seed, range(8))
                    expected = adaptive.generate_portfolio(
                        prepared.problem, prepared.root, 2, 3, seed, range(8),
                        prepared.touched_resources, prepared.num_resources)
                    compare_proposals(self, actual.proposals, expected.proposals)
                    for proposal in actual.proposals:
                        self.assertAlmostEqual(
                            independent_value(data, apply_changes(before, [proposal]))
                            - independent_value(data, before), proposal.gain, places=10)

    def test_stages_reuse_incumbent_value_and_preserve_prefix_and_arrays(self):
        data = make_case(seed=13)
        original = local.conditional_value
        with patch.object(local, "conditional_value", wraps=original) as value:
            prepared, _ = prepare_case(data)
            snapshots = {name: getattr(prepared, name).copy() for name in (
                "warm_local", "warm_mask", "old_load", "int_adjacency", "region_array")}
            whole = local.generate_prepared_portfolio(prepared, 3, 2, 17, range(8))
            pilot = local.generate_prepared_portfolio(prepared, 3, 2, 17, (0, 1))
            refine = local.generate_prepared_portfolio(prepared, 3, 2, 17, range(2, 8))
            self.assertEqual(value.call_count, 1)
        compare_proposals(self, whole.proposals, pilot.proposals + refine.proposals)
        for name, old in snapshots.items():
            np.testing.assert_array_equal(getattr(prepared, name), old)

    def test_cached_upper_bound_matches_reference_and_all_feasible_subsets(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            data = make_case(condition, 7)
            for region in ((0, 1, 2), (1, 3, 4), tuple(range(6))):
                prepared, before = prepare_case(data, region)
                self.assertAlmostEqual(prepared.upper_gain,
                                       adaptive.conditional_gain_upper_bound(prepared.problem))
                initial = independent_value(data, before)
                for mask in range(1 << len(region)):
                    chosen = [region[j] for j in range(len(region)) if mask & (1 << j)]
                    try:
                        gain = independent_value(data, [*prepared.problem.outside, *chosen]) - initial
                    except AssertionError:
                        continue
                    self.assertLessEqual(gain, prepared.upper_gain + 1e-10)

    def test_closed_local_bound_retains_lower_gain_batch_alternative(self):
        data = make_case("hard_binary")
        prepared, _ = prepare_case(data, (0, 1), root=1, before=[])
        answer = local.run_local_worker(prepared, 0, 0, 0, 8, 2, deadline_guard=False)
        self.assertTrue(answer.bound_closed)
        self.assertEqual(answer.refinement_proposals, 0)
        self.assertEqual({p.added for p in answer.transmitted_proposals}, {(0,), (1,)})
        # The gain-2 proposal combines with c to improve the gain-3 local best.
        c = BatchProposal(1, 0, (), (2,), 2., (0, 0, 0, 0))
        packed = adaptive.pack_compatible_proposals((*answer.transmitted_proposals, c), data[1])
        self.assertEqual(packed.final_gain, 4.)


class LocalQuotaAndProtocolTests(unittest.TestCase):
    def test_quota_conserves_cap_and_balances_before_worker_feedback(self):
        for j in (0, 1, 2, 3, 8):
            for k in (1, 3, 8):
                for pilot in (1, 2, 10):
                    for budget in (0, 1, 3, 7, 40, 100):
                        quota = local.allocate_quotas(j, k, pilot, budget)
                        p = min(pilot, k)
                        limit = min(budget, p*j + (k-p)*((j+1)//2))
                        self.assertEqual(len(quota), j)
                        self.assertEqual(sum(quota), limit)
                        self.assertTrue(all(0 <= q <= k for q in quota))
                        if quota:
                            self.assertLessEqual(max(quota)-min(quota), 1)
                            self.assertEqual(list(quota), sorted(quota, reverse=True))
        self.assertEqual(local.allocate_quotas(8, 8, 2, 40), (5,)*8)
        with self.assertRaises(ValueError):
            local.allocate_quotas(8, 8, 2, -1)

    def test_request_contains_complete_local_policy_and_exact_bytes(self):
        prepared, _ = prepare_case(make_case(seed=7), (0, 1, 2))
        packet = local.encode_local_request(
            prepared, round_id=4, region_id=2, seed=17, quota=5, pilot_proposals=2)
        self.assertEqual(len(packet), 48+14*3+8*len(prepared.touched_resources))
        header = struct.unpack_from("<IIIIQIII", packet)
        self.assertEqual(header, (4, 2, 3, len(prepared.touched_resources), 17, 5, 0, 0))
        self.assertEqual(struct.unpack_from("<III", packet, len(packet)-12), (2, 2, 1))
        raw = local.encode_local_request(
            prepared, round_id=4, region_id=2, seed=17, quota=1, pilot_proposals=2,
            response_compaction=False)
        self.assertEqual(struct.unpack_from("<III", raw, len(raw)-12), (2, 1, 0))

    def test_compaction_commutes_with_global_packing_and_saves_record_bytes(self):
        data = make_case("hard_binary")
        a = BatchProposal(2, 7, (), (0,), 3., (0,)*4)
        b = BatchProposal(1, 2, (), (1,), 2., (0,)*4)
        c = BatchProposal(0, 2, (), (2,), 2., (0,)*4)
        pool = [a, b, replace(a, region_id=0, proposal_id=4), c,
                replace(b, proposal_id=0), replace(c, gain=0.),
                replace(c, gain=-2.), replace(c, gain=1e-10)]
        groups = [pool[:3], pool[3:]]
        compacted = [p for group in groups for p in local.compact_proposals(group)]
        self.assertEqual(local.compact_proposals(pool), local.compact_proposals(compacted))
        for packing in ("greedy", "exchange"):
            full = adaptive.pack_compatible_proposals(pool, data[1], packing=packing)
            short = adaptive.pack_compatible_proposals(compacted, data[1], packing=packing)
            compare_proposals(self, full.proposals, short.proposals)
        compact = local.compact_proposals(pool)
        raw_packet = encode_proposal_response(pool, round_id=2, region_id=1)
        packet = encode_proposal_response(compact, round_id=2, region_id=1)
        self.assertEqual(struct.unpack_from("<IIII", packet), (1, 2, 1, len(compact)))
        self.assertEqual(len(packet), 16+sum(20+4*len(p.support) for p in compact))
        self.assertEqual(len(raw_packet)-len(packet), 24*(len(pool)-len(compact)))

    def test_worker_cache_prefix_quota_and_all_wire_counters(self):
        data = eight_stars()
        calls = []
        original = local.generate_prepared_portfolio

        def observe(prepared, region_id, round_id, seed, proposal_ids, deadline=None):
            answer = original(prepared, region_id, round_id, seed, proposal_ids, deadline)
            calls.append((prepared, region_id, round_id, tuple(proposal_ids), answer))
            return answer

        with patch.object(local, "generate_prepared_portfolio", side_effect=observe), \
                patch.object(local, "_refinement_order",
                             side_effect=AssertionError("local workers require no central shortlist")):
            result = local.local_adaptive_boundary_batch_schedule(
                *data, max_rounds=3, max_regions_per_round=8, max_region_size=3,
                num_proposals=8, pilot_proposals=2, proposal_budget_per_round=40,
                seed=17, deadline_guard=False)
        seen, prepared_by_key = {}, {}
        for prepared, rid, rnd, ids, answer in calls:
            key = rnd, rid
            previous = seen.setdefault(key, [])
            self.assertFalse(set(previous).intersection(ids))
            previous.extend(ids)
            if key in prepared_by_key:
                self.assertIs(prepared, prepared_by_key[key])
            else:
                prepared_by_key[key] = prepared
        self.assertTrue(all(ids == list(range(len(ids))) for ids in seen.values()))
        self.assertEqual(len({id(x) for x in prepared_by_key.values()}), len(prepared_by_key))
        self.assertEqual(result.preparation_calls, len(prepared_by_key))
        self.assertEqual(result.incumbent_value_evaluations, result.preparation_calls)
        self.assertEqual(result.cache_reuses, len(calls)-len(prepared_by_key))
        self.assertGreater(result.cache_reuses, 0)
        self.assertEqual(result.proposals, result.generated_proposals)
        self.assertEqual(result.proposals, sum(len(ids) for ids in seen.values()))
        self.assertEqual(result.worker_exchange_waves, result.rounds)
        self.assertEqual(result.supplemental_request_messages, 0)
        self.assertEqual(result.supplemental_request_bytes, 0)
        self.assertEqual(result.request_messages, len(prepared_by_key))
        self.assertEqual(result.response_messages, len(prepared_by_key))
        self.assertTrue(all(q.quota == 5 and q.generated <= 5 for q in result.quota_records))
        self.assertTrue(all(count <= 40 for count in result.proposals_per_round))
        self.assertLessEqual(result.scored_candidates, result.proposals * 3**2)
        request_bytes = response_bytes = 0
        generated = transmitted = 0
        for record in result.proposal_transmission_records:
            prepared = prepared_by_key[record.round_id, record.region_id]
            expected_request = 48+14*len(prepared.problem.region)+8*len(prepared.touched_resources)
            expected_reply = 16+sum(20+4*(len(p.removed)+len(p.added)) for p in record.transmitted)
            self.assertEqual(record.request_bytes, expected_request)
            self.assertEqual(record.response_bytes, expected_reply)
            self.assertEqual((record.request_packets, record.response_packets), (1, 1))
            self.assertTrue(all(p.gain > 1e-10 for p in record.transmitted))
            self.assertEqual(len({(p.removed, p.added) for p in record.transmitted}),
                             len(record.transmitted))
            request_bytes += expected_request
            response_bytes += expected_reply
            generated += len(record.generated)
            transmitted += len(record.transmitted)
        self.assertEqual((result.generated_proposals, result.transmitted_proposals),
                         (generated, transmitted))
        self.assertEqual(result.request_bytes, request_bytes)
        self.assertEqual(result.response_bytes, response_bytes)
        commit_bytes = commit_messages = 0
        for record in result.round_records:
            accepted = record.accepted_proposals
            if accepted:
                owners = len({p.region_id for p in accepted})
                commit_messages += owners
                commit_bytes += owners*(12+4*sum(len(p.support) for p in accepted))
        self.assertEqual(result.commit_messages, commit_messages)
        self.assertEqual(result.commit_bytes, commit_bytes)
        self.assertEqual(result.communication_bytes, request_bytes+response_bytes+commit_bytes)
        self.assertEqual(result.actual_network_bytes, 0)


class LocalScheduleTests(unittest.TestCase):
    def test_central_cached_control_preserves_previous_adaptive_path(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            for seed in (0, 7, 19):
                data = make_case(condition, seed)
                args = dict(max_rounds=3, max_regions_per_round=4, max_region_size=4,
                            num_proposals=8, seed=seed, deadline_guard=False,
                            proposal_budget_per_round=13)
                before = adaptive.adaptive_boundary_batch_schedule(*data, **args)
                cached = local.local_adaptive_boundary_batch_schedule(
                    *data, coordination="central", **args)
                self.assertEqual(cached.selected, before.selected)
                self.assertEqual(event_values(cached), event_values(before))
                for name in ("proposals", "scored_candidates", "worker_exchange_waves",
                             "request_bytes", "response_bytes", "commit_bytes",
                             "refinement_proposals", "pilot_proposals"):
                    self.assertEqual(getattr(cached, name), getattr(before, name), name)
                self.assertFalse(cached.response_compaction)
        with self.assertRaises(ValueError):
            local.local_adaptive_boundary_batch_schedule(
                *make_case(), coordination="central", response_compaction=True)

    def test_compacted_and_full_replies_preserve_serial_and_thread_results(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            data = make_case(condition, 7)
            args = dict(max_rounds=3, max_regions_per_round=4, max_region_size=4,
                        num_proposals=8, seed=17, deadline_guard=False)
            serial = local.local_adaptive_boundary_batch_schedule(*data, **args)
            raw = local.local_adaptive_boundary_batch_schedule(
                *data, response_compaction=False, **args)
            threaded = local.local_adaptive_boundary_batch_schedule(
                *data, backend="thread", max_workers=2, **args)
            for other in (raw, threaded):
                self.assertEqual(event_values(serial), event_values(other))
                self.assertEqual(serial.proposals, other.proposals)
                self.assertEqual(serial.selected, other.selected)
            self.assertEqual(raw.generated_proposals, raw.transmitted_proposals)
            self.assertLessEqual(serial.response_bytes, raw.response_bytes)
            self.assertEqual(serial.communication_bytes, threaded.communication_bytes)

    def test_all_conditions_have_feasible_additive_monotone_batches(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            for seed in (0, 3, 17, 29):
                data = make_case(condition, seed)
                result = local.local_adaptive_boundary_batch_schedule(
                    *data, max_rounds=3, max_regions_per_round=4, max_region_size=4,
                    num_proposals=8, seed=seed, deadline_guard=False)
                before = list(result.events[0].selected)
                initial = independent_value(data, before)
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
                self.assertAlmostEqual(result.objective, independent_value(data, before))
                self.assertGreaterEqual(result.objective, initial-1e-10)

    def test_zero_budgets_return_unchanged_baseline_without_preparation(self):
        data = make_case("hard_binary")
        before = greedy_wdr(data[0], data[1]).selected
        for args in ({"time_budget_ms": 0}, {"proposal_budget_per_round": 0},
                     {"max_rounds": 0}, {"max_regions_per_round": 0}):
            with patch.object(local, "prepare_boundary", side_effect=AssertionError("no work")):
                result = local.local_adaptive_boundary_batch_schedule(*data, **args)
            self.assertEqual(result.selected, sorted(before))
            self.assertEqual(result.objective, independent_value(data, before))
            self.assertEqual(result.proposals, 0)
            self.assertEqual(result.communication_bytes, 0)

    def test_negative_work_and_time_budgets_are_rejected(self):
        for args in ({"time_budget_ms": -1}, {"proposal_budget_per_round": -1},
                     {"max_rounds": -1}, {"packing_pair_limit": -1}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                local.local_adaptive_boundary_batch_schedule(*make_case(), **args)

    def test_late_worker_cannot_commit_using_a_controlled_clock(self):
        data = make_case("hard_binary")
        before = greedy_wdr(data[0], data[1]).selected
        clock = [0.]
        original = local.generate_prepared_portfolio

        def late(*args, **kwargs):
            answer = original(*args, **kwargs)
            clock[0] = 2.
            return answer

        with patch.object(local, "perf_counter", side_effect=lambda: clock[0]), \
                patch.object(adaptive, "perf_counter", side_effect=lambda: clock[0]), \
                patch.object(local, "generate_prepared_portfolio", side_effect=late):
            result = local.local_adaptive_boundary_batch_schedule(
                *data, max_rounds=1, max_regions_per_round=1, max_region_size=3,
                time_budget_ms=1000, deadline_guard=False)
        self.assertEqual(result.selected, sorted(before))
        self.assertEqual(result.objective, independent_value(data, before))
        self.assertEqual(len(result.events), 1)
        self.assertFalse(any(record.accepted_proposals for record in result.round_records))
        self.assertGreaterEqual(result.deadline_overshoot_ms, 1000)

    def test_worker_and_round_guards_use_controlled_cost_and_keep_incumbent(self):
        data = make_case("hard_binary")
        clock = [0.]
        original = local.generate_prepared_portfolio
        calls = []

        def expensive_pilot(*args, **kwargs):
            answer = original(*args, **kwargs)
            calls.append(tuple(args[4]))
            clock[0] = .7
            return replace(answer, duration_ms=700.)

        with patch.object(local, "perf_counter", side_effect=lambda: clock[0]), \
                patch.object(adaptive, "perf_counter", side_effect=lambda: clock[0]), \
                patch.object(local, "generate_prepared_portfolio", side_effect=expensive_pilot):
            result = local.local_adaptive_boundary_batch_schedule(
                *data, max_rounds=3, max_regions_per_round=1, max_region_size=3,
                time_budget_ms=1000, deadline_guard=True)
        self.assertEqual(calls, [(0, 1)])
        self.assertEqual(result.refinement_proposals, 0)
        self.assertEqual(result.rounds, 1)
        self.assertEqual(result.stop_reason, "deadline_guard")
        self.assertGreaterEqual(result.deadline_guard_stops, 2)
        self.assertGreaterEqual(result.objective, result.events[0].objective)
        self.assertEqual(result.deadline_overshoot_ms, 0)


if __name__ == "__main__":
    unittest.main()
