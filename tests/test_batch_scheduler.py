"""Independent objective, compatibility, and execution tests for batch exchanges."""
from dataclasses import replace
from itertools import combinations
import unittest

import numpy as np

from rrmbg.algorithms import greedy_wdr
from rrmbg.batch_scheduler import (
    BatchProposal, boundary_batch_schedule, compatible_proposals,
    encode_boundary_request, encode_commit, encode_proposal_response,
)
from rrmbg.boundary_scheduler import build_boundary
from rrmbg.config import ScenarioConfig
from rrmbg.graph import ConflictModel, build_conflict_model
from rrmbg.metrics import evaluate_solution
from rrmbg.synthetic import Candidate, PUSCH_SU, UserState


def instance(weights, starts, *, users=None, lengths=None, condition="higher_order",
             soft_lambda=0.0, higher_lambda=0.7, threshold=1):
    """Build actual candidate semantics rather than arbitrary conflict matrices."""
    n = len(weights)
    users = list(range(n)) if users is None else list(users)
    lengths = [1] * n if lengths is None else list(lengths)
    config = ScenarioConfig("batch-check", max(users) + 1,
                            max(a + b for a, b in zip(starts, lengths)), 1, 1,
                            condition=condition, soft_interference_lambda=soft_lambda,
                            higher_order_lambda=higher_lambda,
                            higher_order_threshold=threshold)
    candidates = [
        Candidate(100 + i, 0, (users[i],), PUSCH_SU, starts[i], lengths[i],
                  float(weights[i]), (float(weights[i]),))
        for i in range(n)
    ]
    count = config.num_users
    state = UserState(np.zeros((count, 1)), np.ones(count), np.ones(count),
                      0.5 * np.ones((count, count)) + 0.5 * np.eye(count))
    return candidates, build_conflict_model(candidates, config, state), config


def value(data, selected):
    candidates, model, config = data
    return evaluate_solution(candidates, sorted(selected), model, config)["objective"]


def feasible(data, selected):
    candidates, model, config = data
    return evaluate_solution(candidates, sorted(selected), model, config)["conflict_count"] == 0


def proposal(data, before, after, *, region_id=0, proposal_id=0):
    candidates, _, config = data
    before, after = set(before), set(after)
    added, removed = after - before, before - after
    load_delta = [0] * config.num_prbs
    if config.condition == "higher_order":
        for sign, indices in ((1, added), (-1, removed)):
            for i in indices:
                candidate = candidates[i]
                if candidate.is_pusch:
                    for r in range(candidate.start_prb, candidate.end_prb):
                        load_delta[r] += sign
    return BatchProposal(region_id, proposal_id, tuple(sorted(removed)),
                         tuple(sorted(added)), value(data, after) - value(data, before),
                         tuple(load_delta))


def merge(before, proposals):
    answer = set(before)
    for item in proposals:
        answer.difference_update(item.removed)
    for item in proposals:
        answer.update(item.added)
    return sorted(answer)


def exchange_toy():
    # Independent stars: WDR takes each center (weight 3); each leaf pair totals 4.
    return instance([3, 2, 2, 3, 2, 2], [0, 0, 1, 2, 2, 3],
                    lengths=[2, 1, 1, 2, 1, 1], condition="hard_binary")


class BatchCompatibilityTests(unittest.TestCase):
    def test_soft_edges_prevent_false_additivity(self):
        data = instance([3, 3], [0, 0], condition="soft_interference")
        candidates, model, config = data
        soft = np.array([[0.0, 8.0], [8.0, 0.0]])
        model = ConflictModel(model.adjacency, model.adjacency.astype(float) + soft,
                              soft, model.condition)
        data = candidates, model, config
        left, right = proposal(data, [], [0]), proposal(data, [], [1], region_id=1)
        self.assertEqual(left.gain, 3)
        self.assertEqual(right.gain, 3)
        self.assertEqual(value(data, [0, 1]), -2)
        self.assertFalse(compatible_proposals(left, right, model))

    def test_higher_order_factor_prevents_false_additivity(self):
        data = instance([1, 1], [0, 0], higher_lambda=4, threshold=1)
        left, right = proposal(data, [], [0]), proposal(data, [], [1], region_id=1)
        self.assertFalse(np.any(data[1].adjacency))
        self.assertFalse(np.any(data[1].soft_penalty))
        self.assertEqual((left.gain, right.gain), (1, 1))
        self.assertEqual(value(data, [0, 1]), -2)
        self.assertFalse(compatible_proposals(left, right, data[1]))

    def test_new_hard_conflict_is_rejected(self):
        data = instance([1, 1], [0, 1], users=[0, 0])
        left, right = proposal(data, [], [0]), proposal(data, [], [1], region_id=1)
        self.assertTrue(feasible(data, [0]))
        self.assertTrue(feasible(data, [1]))
        self.assertFalse(feasible(data, [0, 1]))
        self.assertFalse(compatible_proposals(left, right, data[1]))

    def test_zero_net_load_allows_a_shared_resource(self):
        data = instance([1, 3, 4], [0, 0, 0], users=[0, 0, 1],
                        higher_lambda=0.5, threshold=1)
        before = [0]
        exchange = proposal(data, before, [1])
        addition = proposal(data, before, [0, 2], region_id=1)
        self.assertEqual(exchange.load_delta, (0,))
        self.assertEqual(addition.load_delta, (1,))
        self.assertTrue(compatible_proposals(exchange, addition, data[1]))
        combined = merge(before, [exchange, addition])
        self.assertTrue(feasible(data, combined))
        self.assertAlmostEqual(value(data, combined) - value(data, before),
                               exchange.gain + addition.gain)

    def test_overlapping_regions_with_disjoint_changes_are_allowed(self):
        data = instance([1, 2, 3], [0, 1, 2])
        before = [0]
        # Both independently considered regions can contain unchanged candidate 0.
        left = proposal(data, before, [0, 1], region_id=0)
        right = proposal(data, before, [0, 2], region_id=1)
        self.assertTrue(compatible_proposals(left, right, data[1]))
        self.assertAlmostEqual(value(data, merge(before, [left, right])) - value(data, before),
                               left.gain + right.gain)

    def test_duplicate_changes_are_rejected(self):
        data = instance([1, 2], [0, 1])
        left = proposal(data, [], [0])
        right = proposal(data, [], [0, 1], region_id=1)
        self.assertFalse(compatible_proposals(left, right, data[1]))

    def test_three_way_batch_has_additive_gain(self):
        data = instance([1, 2, 3, 4], [0, 1, 2, 3])
        before = [0]
        changes = [proposal(data, before, [0, i], region_id=i) for i in (1, 2, 3)]
        self.assertTrue(all(compatible_proposals(a, b, data[1])
                            for a, b in combinations(changes, 2)))
        combined = merge(before, changes)
        self.assertTrue(feasible(data, combined))
        self.assertAlmostEqual(value(data, combined) - value(data, before),
                               sum(item.gain for item in changes))
    def test_random_feasible_exchanges_match_the_full_objective(self):
        rng = np.random.default_rng(7381)
        accepted = {condition: 0 for condition in
                    ("hard_binary", "soft_interference", "higher_order")}
        for condition in accepted:
            for trial in range(8):
                starts = [0, 0, 1, 1, 2, 2]
                data = instance(rng.uniform(0.2, 4, 6), starts,
                                users=[0, 1, 2, 3, 4, 5], condition=condition,
                                soft_lambda=0.3, higher_lambda=0.4)
                n = len(data[0])
                options = [set(i for i in range(n) if bits & (1 << i))
                           for bits in range(1 << n)]
                options = [choice for choice in options if feasible(data, choice)]
                before = options[int(rng.integers(len(options)))]
                alternatives = [choice for choice in options
                                if 0 < len(before.symmetric_difference(choice)) <= 2]
                proposals = [proposal(data, before, choice, region_id=j)
                             for j, choice in enumerate(alternatives)]
                for left, right in combinations(proposals, 2):
                    if not compatible_proposals(left, right, data[1]):
                        continue
                    combined = merge(before, [left, right])
                    self.assertTrue(feasible(data, combined))
                    self.assertAlmostEqual(value(data, combined) - value(data, before),
                                           left.gain + right.gain, places=10)
                    accepted[condition] += 1
        self.assertTrue(all(count > 10 for count in accepted.values()), accepted)


class BatchScheduleTests(unittest.TestCase):
    def test_joint_exchange_improves_the_unchanged_wdr_seed(self):
        data = exchange_toy()
        baseline = greedy_wdr(data[0], data[1])
        self.assertEqual(sorted(baseline.selected), [0, 3])
        self.assertEqual(value(data, baseline.selected), 6)
        result = boundary_batch_schedule(*data, max_rounds=4, max_regions_per_round=6,
                                         max_region_size=3, num_proposals=4, seed=3)
        single = boundary_batch_schedule(*data, max_rounds=4, max_regions_per_round=6,
                                         max_region_size=3, num_proposals=1, seed=3)
        self.assertEqual(single.objective, 6)
        self.assertGreater(result.objective, single.objective)
        self.assertEqual(result.selected, [1, 2, 4, 5])
        self.assertEqual(result.objective, 8)
        self.assertEqual(result.events[0].selected, (0, 3))
        self.assertEqual(result.events[0].objective, 6)
        self.assertEqual(result.actual_network_bytes, 0)
        for event in result.events:
            self.assertTrue(feasible(data, event.selected))
            self.assertAlmostEqual(value(data, event.selected), event.objective)

    def test_zero_work_and_time_budgets_retain_wdr(self):
        data = exchange_toy()
        baseline = greedy_wdr(data[0], data[1])
        for options in ({"max_rounds": 0}, {"max_regions_per_round": 0},
                        {"time_budget_ms": 0}):
            result = boundary_batch_schedule(*data, **options)
            self.assertEqual(result.selected, sorted(baseline.selected))
            self.assertEqual(result.objective, value(data, baseline.selected))
            self.assertEqual(len(result.events), 1)
            self.assertGreaterEqual(result.runtime_ms, 0)

    def test_serial_thread_and_repeat_results_agree(self):
        data = exchange_toy()
        kwargs = dict(max_rounds=3, max_regions_per_round=6, max_region_size=3,
                      num_proposals=6, seed=19)
        serial = boundary_batch_schedule(*data, backend="serial", **kwargs)
        repeated = boundary_batch_schedule(*data, backend="serial", **kwargs)
        threaded = boundary_batch_schedule(*data, backend="thread", max_workers=2, **kwargs)
        for result in (repeated, threaded):
            self.assertEqual(result.selected, serial.selected)
            self.assertEqual(result.objective, serial.objective)
            self.assertEqual([(e.selected, e.objective) for e in result.events],
                             [(e.selected, e.objective) for e in serial.events])

    def test_original_objective_never_decreases_across_conditions(self):
        for condition in ("hard_binary", "soft_interference", "higher_order"):
            data = instance([3, 2, 2, 3, 1, 2], [0, 0, 1, 2, 2, 3],
                            lengths=[2, 1, 1, 2, 1, 1], condition=condition,
                            soft_lambda=0.4, higher_lambda=0.8)
            before = greedy_wdr(data[0], data[1]).selected
            result = boundary_batch_schedule(*data, max_rounds=3, max_regions_per_round=4,
                                             max_region_size=4, num_proposals=5, seed=7)
            self.assertGreaterEqual(result.objective, value(data, before) - 1e-10)
            gains = [event.objective for event in result.events]
            self.assertEqual(gains, sorted(gains))
            for event in result.events:
                self.assertTrue(feasible(data, event.selected))
                self.assertAlmostEqual(event.objective, value(data, event.selected))
            self.assertEqual(result.actual_network_bytes, 0)

    def test_recorded_batches_replay_and_respect_work_limits(self):
        data = exchange_toy()
        rounds, regions, size, alternatives = 4, 6, 3, 5
        result = boundary_batch_schedule(*data, max_rounds=rounds,
                                         max_regions_per_round=regions,
                                         max_region_size=size, num_proposals=alternatives)
        self.assertLessEqual(result.rounds, rounds)
        self.assertLessEqual(result.regions_attempted, rounds * regions)
        self.assertEqual(result.proposals, alternatives * result.regions_attempted)
        self.assertTrue(all(m <= size for m in result.region_sizes))
        self.assertLessEqual(result.scored_candidates,
                             sum(alternatives * m * m for m in result.region_sizes))
        selected = list(result.events[0].selected)
        commit_bytes = 0
        for record in result.round_records:
            self.assertAlmostEqual(value(data, selected), record.before_objective)
            for left, right in combinations(record.accepted_proposals, 2):
                self.assertTrue(compatible_proposals(left, right, data[1]))
            selected = merge(selected, record.accepted_proposals)
            self.assertTrue(feasible(data, selected))
            self.assertAlmostEqual(value(data, selected), record.after_objective)
            self.assertAlmostEqual(record.after_objective - record.before_objective,
                                   record.predicted_gain)
            if record.accepted_proposals:
                packet = encode_commit(record.accepted_proposals, round_id=record.round_id)
                commit_bytes += len(packet) * len(
                    {p.region_id for p in record.accepted_proposals})
        self.assertEqual(selected, result.selected)
        self.assertEqual(commit_bytes, result.commit_bytes)
        self.assertEqual(result.accepted_steps, sum(result.batch_sizes))
        self.assertEqual(result.request_bytes, sum(r.request_bytes for r in result.region_records))
        self.assertEqual(result.response_bytes, sum(r.response_bytes for r in result.region_records))
        self.assertEqual(result.communication_bytes,
                         result.request_bytes + result.response_bytes + result.commit_bytes)

    def test_sharing_boundary_reduces_protocol_volume_without_changing_search(self):
        data = exchange_toy()
        kwargs = dict(max_rounds=2, max_regions_per_round=6, max_region_size=3,
                      num_proposals=6, seed=17)
        shared = boundary_batch_schedule(*data, share_boundary=True, **kwargs)
        separate = boundary_batch_schedule(*data, share_boundary=False, **kwargs)
        self.assertEqual(shared.selected, separate.selected)
        self.assertEqual(shared.objective, separate.objective)
        self.assertEqual(shared.proposals, separate.proposals)
        self.assertEqual(shared.scored_candidates, separate.scored_candidates)
        self.assertEqual(separate.request_bytes, shared.request_bytes * 6)
        self.assertEqual(separate.request_messages, shared.request_messages * 6)
        self.assertEqual(separate.response_messages, shared.response_messages * 6)
        self.assertEqual(separate.response_bytes - shared.response_bytes,
                         16 * 5 * shared.regions_attempted)
        self.assertLess(shared.communication_bytes, separate.communication_bytes)
        self.assertEqual(shared.actual_network_bytes, 0)
        self.assertGreater(shared.static_model_bytes, 0)
    def test_invalid_budgets_are_rejected(self):
        data = exchange_toy()
        for options in ({"max_rounds": -1}, {"max_regions_per_round": -1},
                        {"max_region_size": 0}, {"num_proposals": 0},
                        {"time_budget_ms": -1}, {"time_budget_ms": np.nan},
                        {"backend": "unknown"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                boundary_batch_schedule(*data, **options)


class BatchWireTests(unittest.TestCase):
    def test_payload_lengths_follow_the_declared_protocol(self):
        data = instance([1, 3, 4], [0, 0, 0], users=[0, 0, 1])
        before, region = [0], [0, 1, 2]
        problem = build_boundary(*data, before, region)
        request = encode_boundary_request(problem, root=1, round_id=0, region_id=0,
                                          num_proposals=2, seed=7, touched_resources=(0,))
        self.assertIsInstance(request, bytes)
        self.assertEqual(len(request), 36 + 14 * len(region) + 8)
        proposals = [proposal(data, before, [1]),
                     proposal(data, before, [0, 2], region_id=1)]
        response = encode_proposal_response(proposals, round_id=0, region_id=0)
        self.assertIsInstance(response, bytes)
        changed = sum(len(item.removed) + len(item.added) for item in proposals)
        self.assertEqual(len(response), 16 + 20 * len(proposals) + 4 * changed)
        commit = encode_commit(proposals, round_id=0)
        self.assertIsInstance(commit, bytes)
        self.assertEqual(len(commit), 12 + 4 * changed)


if __name__ == "__main__":
    unittest.main()
