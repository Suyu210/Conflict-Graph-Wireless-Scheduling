"""Independent guarantees for adaptive portfolios and bounded batch exchanges."""
from itertools import combinations
import inspect
import struct
import unittest
from unittest.mock import patch

import numpy as np

import rrmbg.adaptive_batch_scheduler as adaptive
from rrmbg.algorithms import greedy_wdr
from rrmbg.batch_scheduler import (
    BatchProposal, _generate_proposals, boundary_batch_schedule, compatible_proposals,
)
from rrmbg.boundary_scheduler import build_boundary
from rrmbg.config import ScenarioConfig
from rrmbg.graph import build_conflict_model
from rrmbg.synthetic import Candidate, PUSCH_SU, UserState


def make_case(condition="higher_order", seed=0):
    rng = np.random.default_rng(seed)
    starts = [0, 0, 1, 2, 2, 3]
    lengths = [2, 1, 1, 2, 1, 1]
    weights = [3., 2., 2., 3., 2., 2.] if seed == 0 else rng.uniform(.2, 4, 6)
    config = ScenarioConfig("adaptive-check", 6, 4, 1, 1, condition=condition,
                            soft_interference_lambda=.3, higher_order_lambda=.7,
                            higher_order_threshold=1)
    candidates = [Candidate(100 + i, 0, (i,), PUSCH_SU, starts[i], lengths[i],
                            float(weights[i]), (float(weights[i]),))
                  for i in range(6)]
    state = UserState(np.zeros((6, 1)), np.ones(6), np.ones(6),
                      .5 * np.ones((6, 6)) + .5 * np.eye(6))
    return candidates, build_conflict_model(candidates, config, state), config


def independent_value(data, selected):
    candidates, model, config = data
    chosen = sorted(selected)
    if len(chosen) != len(set(chosen)):
        raise AssertionError("duplicate action")
    if any(model.adjacency[i, j] for i, j in combinations(chosen, 2)):
        raise AssertionError("hard-infeasible action set")
    result = sum(candidates[i].weight for i in chosen)
    result -= sum(float(model.soft_penalty[i, j]) for i, j in combinations(chosen, 2))
    if config.condition == "higher_order":
        for r in range(config.num_prbs):
            load = sum(candidates[i].is_pusch and
                       candidates[i].start_prb <= r < candidates[i].end_prb
                       for i in chosen)
            result -= config.higher_order_lambda * max(0, load - config.higher_order_threshold) ** 2
    return result


def apply_changes(before, proposals):
    removed = {i for p in proposals for i in p.removed}
    added = {i for p in proposals for i in p.added}
    return sorted((set(before) - removed) | added)


def resources(data, region):
    candidates, _, config = data
    return tuple(sorted({r for i in region if candidates[i].is_pusch
                         for r in range(candidates[i].start_prb, candidates[i].end_prb)})) \
        if config.condition == "higher_order" else ()


def compare_proposals(test, left, right):
    test.assertEqual(len(left), len(right))
    for a, b in zip(left, right):
        test.assertEqual((a.region_id, a.proposal_id, a.removed, a.added, a.load_delta),
                         (b.region_id, b.proposal_id, b.removed, b.added, b.load_delta))
        test.assertAlmostEqual(a.gain, b.gain, places=10)


def single_action_proposals(data):
    candidates, _, config = data
    result = []
    for i, candidate in enumerate(candidates):
        load = tuple(int(candidate.start_prb <= r < candidate.end_prb)
                     if config.condition == "higher_order" else 0
                     for r in range(config.num_prbs))
        result.append(BatchProposal(i, 0, (), (i,),
                                    independent_value(data, [i]), load))
    return result


class OptimizedPortfolioTests(unittest.TestCase):
    def test_fast_portfolio_retains_reference_trajectories(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            for seed in (0, 19, 41):
                data = make_case(condition, seed)
                before = greedy_wdr(data[0], data[1]).selected
                for region in ((0, 1, 2), (1, 3, 4), tuple(range(6))):
                    boundary = build_boundary(*data, before, region)
                    touched = resources(data, region)
                    reference = _generate_proposals(boundary, region[0], 0, 2, seed, 8,
                                                    touched, data[2].num_prbs, None)
                    actual = adaptive.generate_portfolio(
                        boundary, region[0], 0, 2, seed, tuple(range(8)),
                        touched, data[2].num_prbs)
                    compare_proposals(self, actual.proposals, reference.proposals)
                    for item in actual.proposals:
                        after = apply_changes(before, [item])
                        self.assertAlmostEqual(independent_value(data, after)
                                               - independent_value(data, before), item.gain,
                                               places=10)

    def test_staged_offsets_preserve_the_complete_prefix(self):
        data = make_case(seed=13)
        before = greedy_wdr(data[0], data[1]).selected
        region = tuple(range(6))
        boundary = build_boundary(*data, before, region)
        args = (boundary, 1, 3, 2, 17)
        tail = (resources(data, region), data[2].num_prbs)
        whole = adaptive.generate_portfolio(*args, tuple(range(8)), *tail)
        pilot = adaptive.generate_portfolio(*args, (0, 1), *tail)
        extra = adaptive.generate_portfolio(*args, tuple(range(2, 8)), *tail)
        compare_proposals(self, pilot.proposals + extra.proposals, whole.proposals)
        self.assertEqual([p.proposal_id for p in extra.proposals], list(range(2, 8)))

    def test_fast_fixed_schedule_preserves_old_fixed_schedule(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            data = make_case(condition, 11)
            kwargs = dict(max_rounds=3, max_regions_per_round=4, max_region_size=4,
                          num_proposals=8, seed=23)
            reference = boundary_batch_schedule(*data, **kwargs)
            actual = adaptive.adaptive_boundary_batch_schedule(
                *data, allocation="fixed", packing="greedy", deadline_guard=False, **kwargs)
            self.assertEqual(actual.selected, reference.selected)
            self.assertAlmostEqual(actual.objective, reference.objective)
            self.assertEqual([(e.selected, e.objective) for e in actual.events],
                             [(e.selected, e.objective) for e in reference.events])


class ConditionalBoundTests(unittest.TestCase):
    def test_clique_upper_bound_covers_every_feasible_local_subset(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            for seed in (0, 7, 19):
                data = make_case(condition, seed)
                before = greedy_wdr(data[0], data[1]).selected
                initial = independent_value(data, before)
                for region in ((0, 1, 2), (1, 3, 4), tuple(range(6))):
                    boundary = build_boundary(*data, before, region)
                    upper = adaptive.conditional_gain_upper_bound(boundary)
                    best = -float("inf")
                    for mask in range(1 << len(region)):
                        local = [region[j] for j in range(len(region)) if mask & (1 << j)]
                        whole = sorted([*boundary.outside, *local])
                        try:
                            gain = independent_value(data, whole) - initial
                        except AssertionError:
                            continue
                        best = max(best, gain)
                    self.assertGreaterEqual(best, -1e-10)
                    self.assertGreaterEqual(upper, best - 1e-10)

    def test_tight_local_bound_does_not_close_batch_alternative_value(self):
        data = make_case("hard_binary")
        # a has weight 3 and conflicts with b,c, each of weight 2; b,c coexist.
        # The local region {a,b} is a hard clique with exact optimum 3.
        boundary = build_boundary(*data, [], [0, 1])
        upper = adaptive.conditional_gain_upper_bound(boundary)
        self.assertEqual(upper, 3)
        self.assertEqual(independent_value(data, [0]), upper)
        self.assertLess(independent_value(data, [1]), upper)

        def phi(pool):
            best = 0.
            for mask in range(1 << len(pool)):
                chosen = [pool[j] for j in range(len(pool)) if mask & (1 << j)]
                try:
                    best = max(best, independent_value(data, chosen))
                except AssertionError:
                    pass
            return best

        # A known local optimum does not eliminate lower-gain packing choices.
        self.assertEqual(phi([0, 2]), 3)
        self.assertEqual(phi([0, 1, 2]), 4)
        # A={a} is contained in B={a,c}; adding b has increasing marginal value.
        self.assertEqual(phi([0, 1]) - phi([0]), 0)
        self.assertEqual(phi([0, 1, 2]) - phi([0, 2]), 1)

class PackingExchangeTests(unittest.TestCase):
    def test_one_for_two_recovers_joint_gain_three_to_four(self):
        data = make_case("hard_binary")
        candidates, model, config = data
        options = single_action_proposals(data)[:3]
        greedy = adaptive.pack_compatible_proposals(options, model, packing="greedy")
        improved = adaptive.pack_compatible_proposals(options, model, packing="exchange")
        self.assertEqual(greedy.initial_gain, 3)
        self.assertEqual(improved.initial_gain, 3)
        self.assertEqual(improved.final_gain, 4)
        self.assertEqual({p.added for p in improved.proposals}, {(1,), (2,)})
        self.assertEqual(improved.improvements, 1)
        self.assertTrue(all(compatible_proposals(a, b, model)
                            for a, b in combinations(improved.proposals, 2)))

    def test_pair_and_commit_limits_keep_the_greedy_incumbent(self):
        data = make_case("hard_binary")
        options = single_action_proposals(data)[:3]
        for kwargs in ({"pair_limit": 0}, {"commit_limit": 1}):
            result = adaptive.pack_compatible_proposals(options, data[1], **kwargs)
            self.assertEqual(result.final_gain, 3)
            self.assertEqual(result.improvements, 0)
        bounded = adaptive.pack_compatible_proposals(options, data[1], pair_limit=1)
        self.assertLessEqual(bounded.pair_checks, 1)
        self.assertGreaterEqual(bounded.final_gain, bounded.initial_gain)

    def test_successful_exchange_count_is_bounded_by_cardinality_growth(self):
        data = make_case("hard_binary")
        options = single_action_proposals(data)
        initial = adaptive.pack_compatible_proposals(options, data[1], packing="greedy")
        result = adaptive.pack_compatible_proposals(options, data[1], packing="exchange")
        self.assertEqual(result.final_gain, 8)
        self.assertEqual(len(result.proposals) - len(initial.proposals), result.improvements)
        self.assertLessEqual(result.improvements, len(options) - len(initial.proposals))
        self.assertGreaterEqual(result.final_gain, result.initial_gain)

    def test_random_packing_has_nondecreasing_exact_batch_gain(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            for seed in (3, 5, 9, 21):
                data = make_case(condition, seed)
                options = single_action_proposals(data)
                result = adaptive.pack_compatible_proposals(options, data[1],
                                                            pair_limit=100)
                self.assertGreaterEqual(result.final_gain, result.initial_gain - 1e-10)
                self.assertLessEqual(result.pair_checks, 100)
                for a, b in combinations(result.proposals, 2):
                    self.assertTrue(compatible_proposals(a, b, data[1]))
                self.assertAlmostEqual(independent_value(data, apply_changes([], result.proposals)),
                                       result.final_gain)


class AdaptiveScheduleTests(unittest.TestCase):
    def test_zero_budgets_keep_the_original_wdr(self):
        data = make_case("hard_binary")
        before = greedy_wdr(data[0], data[1]).selected
        for kwargs in ({"proposal_budget_per_round": 0}, {"time_budget_ms": 0},
                       {"max_rounds": 0}, {"max_regions_per_round": 0}):
            result = adaptive.adaptive_boundary_batch_schedule(*data, **kwargs)
            self.assertEqual(result.selected, sorted(before))
            self.assertEqual(result.objective, independent_value(data, before))
            self.assertEqual(len(result.events), 1)

    def test_negative_budgets_are_rejected(self):
        data = make_case()
        for kwargs in ({"proposal_budget_per_round": -1}, {"packing_pair_limit": -1},
                       {"time_budget_ms": -1}, {"max_rounds": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                adaptive.adaptive_boundary_batch_schedule(*data, **kwargs)

    def test_adaptive_budget_offsets_and_protocol_are_accounted_exactly(self):
        data = make_case("higher_order", 7)
        calls = []
        original = adaptive.generate_portfolio
        signature = inspect.signature(original)

        def observe(*args, **kwargs):
            bound = signature.bind(*args, **kwargs).arguments
            answer = original(*args, **kwargs)
            calls.append((dict(bound), answer))
            return answer

        rounds, budget = 3, 13
        with patch.object(adaptive, "generate_portfolio", side_effect=observe):
            result = adaptive.adaptive_boundary_batch_schedule(
                *data, max_rounds=rounds, max_regions_per_round=4,
                max_region_size=4, num_proposals=8, pilot_proposals=2,
                proposal_budget_per_round=budget, deadline_guard=False, seed=7)
        self.assertLessEqual(result.proposals, rounds * budget)
        self.assertLessEqual(result.scored_candidates, result.proposals * 4 * 4)
        self.assertEqual(sum(len(answer.proposals) for _, answer in calls), result.proposals)
        seen, request_bytes, response_bytes = {}, 0, 0
        per_round = {}
        for args, answer in calls:
            key = args["round_id"], args["region_id"]
            ids = list(args["proposal_ids"])
            self.assertEqual(ids, [p.proposal_id for p in answer.proposals])
            previous = seen.setdefault(key, [])
            self.assertFalse(set(previous).intersection(ids))
            if previous:
                request_bytes += 20
            else:
                problem = args["problem"]
                request_bytes += 36 + 14 * len(problem.region) + 8 * len(args["touched_resources"])
            previous.extend(ids)
            per_round[key[0]] = per_round.get(key[0], 0) + len(ids)
            response_bytes += 16 + sum(20 + 4 * len(p.support) for p in answer.proposals)
        self.assertTrue(all(count <= budget for count in per_round.values()))
        self.assertTrue(all(ids == list(range(len(ids))) for ids in seen.values()))
        self.assertEqual(result.request_bytes, request_bytes)
        self.assertEqual(result.response_bytes, response_bytes)
        self.assertEqual(result.communication_bytes,
                         result.request_bytes + result.response_bytes + result.commit_bytes)
        self.assertEqual(result.actual_network_bytes, 0)
        waves = {(args["round_id"], min(args["proposal_ids"]) > 0)
                 for args, _ in calls}
        refinements = [(args, answer) for args, answer in calls
                       if min(args["proposal_ids"]) > 0]
        self.assertEqual(result.worker_exchange_waves, len(waves))
        self.assertEqual(result.refined_regions, len(refinements))
        self.assertEqual(result.refinement_proposals,
                         sum(len(answer.proposals) for _, answer in refinements))
        self.assertEqual(result.pilot_proposals + result.refinement_proposals,
                         result.proposals)
        self.assertEqual(result.supplemental_request_messages, len(refinements))
        self.assertEqual(result.supplemental_request_bytes, 20 * len(refinements))
        self.assertEqual(result.bound_closed_regions,
                         sum(record.bound_closed for record in result.region_allocation_records))
        for record in result.region_allocation_records:
            self.assertLessEqual(record.pilot_best_gain, record.final_best_gain + 1e-10)
            self.assertLessEqual(record.final_best_gain, record.upper_gain + 1e-8)
            if record.bound_closed:
                self.assertLessEqual(record.proposals, 2)

    def test_random_conditions_preserve_full_objective_and_replay_batches(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            for seed in (3, 17, 29):
                data = make_case(condition, seed)
                result = adaptive.adaptive_boundary_batch_schedule(
                    *data, max_rounds=3, max_regions_per_round=4, max_region_size=4,
                    num_proposals=6, seed=seed, deadline_guard=False)
                before = list(result.events[0].selected)
                initial = independent_value(data, before)
                for record in result.round_records:
                    self.assertAlmostEqual(independent_value(data, before), record.before_objective)
                    after = apply_changes(before, record.accepted_proposals)
                    self.assertAlmostEqual(independent_value(data, after), record.after_objective)
                    self.assertAlmostEqual(record.after_objective - record.before_objective,
                                           sum(p.gain for p in record.accepted_proposals))
                    before = after
                self.assertEqual(before, result.selected)
                self.assertGreaterEqual(result.objective, initial - 1e-10)
                self.assertAlmostEqual(result.objective, independent_value(data, result.selected))

    def test_repeat_and_wire_sharing_do_not_change_fixed_work_search(self):
        data = make_case("higher_order", 7)
        kwargs = dict(max_rounds=3, max_regions_per_round=4, max_region_size=4,
                      num_proposals=6, seed=17, deadline_guard=False)
        first = adaptive.adaptive_boundary_batch_schedule(*data, **kwargs)
        second = adaptive.adaptive_boundary_batch_schedule(*data, **kwargs)
        unshared = adaptive.adaptive_boundary_batch_schedule(*data, share_boundary=False, **kwargs)
        for other in (second, unshared):
            self.assertEqual(first.selected, other.selected)
            self.assertEqual(first.objective, other.objective)
            self.assertEqual(first.proposals, other.proposals)
        self.assertLess(first.communication_bytes, unshared.communication_bytes)

    def test_late_worker_is_rejected_using_a_controlled_clock(self):
        data = make_case("hard_binary")
        before = greedy_wdr(data[0], data[1]).selected
        clock = [0.]
        original = adaptive.generate_portfolio
        calls = []

        def finish_late(*args, **kwargs):
            answer = original(*args, **kwargs)
            calls.append(True)
            clock[0] = 2.
            return answer

        with patch.object(adaptive, "perf_counter", side_effect=lambda: clock[0]), \
                patch.object(adaptive, "generate_portfolio", side_effect=finish_late):
            result = adaptive.adaptive_boundary_batch_schedule(
                *data, allocation="fixed", max_rounds=1, max_regions_per_round=1,
                max_region_size=3, num_proposals=4, time_budget_ms=1000,
                deadline_guard=False)
        self.assertTrue(calls)
        self.assertEqual(result.selected, sorted(before))
        self.assertEqual(result.objective, independent_value(data, before))
        self.assertEqual(len(result.events), 1)
        self.assertGreaterEqual(result.deadline_overshoot_ms, 1000)


class AdaptiveProtocolTests(unittest.TestCase):
    def test_refinement_request_identifies_only_new_proposal_ids(self):
        packet = adaptive.encode_refinement_request(
            round_id=4, region_id=2, proposal_offset=3, num_proposals=5)
        self.assertIsInstance(packet, bytes)
        self.assertEqual(len(packet), 20)
        self.assertEqual(struct.unpack("<IIIII", packet), (1, 4, 2, 3, 5))


if __name__ == "__main__":
    unittest.main()
