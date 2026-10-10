"""Wire bytes must preserve worker mathematics and incur one physical wait."""
from dataclasses import replace
from hashlib import sha256
import math
import struct
import unittest

import numpy as np

from rrmbg.adaptive_batch_scheduler import pack_compatible_proposals
from rrmbg.batch_scheduler import BatchProposal
from rrmbg.boundary_wire import (
    BoundaryWireContext, LinkTransport, encode_request_wave, decode_request_wave,
    encode_response_wave, decode_response_wave, encode_commit_packet,
    decode_commit_packet, response_wave_upper_bound, commit_packet_upper_bound,
)
from rrmbg.config import ScenarioConfig
from rrmbg.graph import build_conflict_model
from rrmbg.local_adaptive_scheduler import run_local_worker
from rrmbg.synthetic import Candidate, PUSCH_SU, UserState
from tests.test_adaptive_batch_scheduler import make_case, apply_changes, independent_value
from tests.test_deadline_local_scheduler import FakeClock
from tests.test_local_adaptive_scheduler import prepare_case


CONDITIONS = ('hard_binary', 'soft_interference', 'higher_order')
CODECS = ('reference', 'compact')


def bits(value):
    return np.asarray(value, dtype='<f8').tobytes()


def requests_for(data, prepared, codec, *, quota=8, **kwargs):
    context = BoundaryWireContext(*data)
    packets = encode_request_wave(context, prepared, codec=codec,
        round_id=3, seed=91, quotas=[quota]*len(prepared), pilot_proposals=2, **kwargs)
    return context, packets, decode_request_wave(context, packets)


def proposal_signature(proposals):
    return tuple((p.region_id, p.proposal_id, p.removed, p.added, bits(p.gain), p.load_delta)
                 for p in proposals)


class BoundaryWireTests(unittest.TestCase):
    def test_every_consumed_boundary_field_roundtrips_exactly(self):
        for condition in CONDITIONS:
            data = make_case(condition, 17)
            for region in ((0, 1, 2), (1, 3, 4), tuple(range(6))):
                original, _ = prepare_case(data, region)
                # A preparation deadline may return a looser upper bound. It
                # must be transmitted, never silently recomputed by the codec.
                original = replace(original, upper_gain=original.upper_gain+1.23456789)
                for codec in CODECS:
                    _, _, requests = requests_for(data, [original], codec,
                        worker_allowance_ms=7.25, rtt_bound_ms=2.5,
                        acceptance_reserve_ms=.8, commit_delay_ms=1.25,
                        return_reserve_ms=.3)
                    request, actual = requests[0], requests[0].prepared
                    self.assertEqual((request.seed, request.round_id, request.region_id,
                                      request.quota, request.pilot_proposals), (91, 3, 0, 8, 2))
                    self.assertEqual((request.worker_allowance_ms, request.rtt_bound_ms,
                        request.acceptance_reserve_ms, request.commit_delay_ms,
                        request.return_reserve_ms), (7.25, 2.5, .8, 1.25, .3))
                    for name in ('root', 'touched_resources', 'num_resources'):
                        self.assertEqual(getattr(actual, name), getattr(original, name))
                    for name in ('warm_local', 'warm_mask', 'old_load', 'int_adjacency', 'region_array'):
                        np.testing.assert_array_equal(getattr(actual, name), getattr(original, name))
                    for name in ('old_value', 'upper_gain'):
                        self.assertEqual(bits(getattr(actual, name)), bits(getattr(original, name)))
                    a, b = actual.problem, original.problem
                    self.assertEqual((a.region, a.warm_start, a.higher_lambda, a.threshold),
                                     (b.region, b.warm_start, b.higher_lambda, b.threshold))
                    for name in ('blocked', 'adjacency', 'soft_penalty', 'incidence', 'outside_load'):
                        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
                    self.assertEqual(bits(a.effective_weights), bits(b.effective_weights))
                    self.assertEqual(a.outside, ())

    def test_wave_rejects_integer_payload_instead_of_allocating_bytes(self):
        context = BoundaryWireContext(*make_case())
        for packet in (100, 1 << 40, 'not encoded'):
            with self.assertRaises(ValueError):
                decode_request_wave(context, [packet])

    def test_reference_size_accounts_for_both_worker_metadata_doubles(self):
        data = make_case('higher_order')
        prepared, _ = prepare_case(data, (0, 1, 2))
        m, r = len(prepared.problem.region), len(prepared.touched_resources)
        for allowance in (None, 20.):
            _, packets, _ = requests_for(data, [prepared], 'reference', worker_allowance_ms=allowance)
            self.assertEqual(len(packets[0]), 16+4+48+14*m+8*r+16+(44 if allowance is not None else 0))

    def test_signed_zero_and_neighbouring_floats_are_not_quantized(self):
        data = make_case('soft_interference')
        prepared, _ = prepare_case(data, (0, 1, 2))
        weights = np.array([-0., np.nextafter(1., 2.), np.nextafter(1., 0.)])
        prepared = replace(prepared, problem=replace(prepared.problem, effective_weights=weights),
                           old_value=-0., upper_gain=np.nextafter(9., 10.))
        for codec in CODECS:
            _, _, requests = requests_for(data, [prepared], codec)
            self.assertEqual(bits(requests[0].prepared.problem.effective_weights), bits(weights))
            self.assertEqual(bits(requests[0].prepared.old_value), bits(-0.))

    def test_general_nonzero_blocking_and_hard_static_weight_fallback(self):
        data = make_case('hard_binary')
        prepared, _ = prepare_case(data, (0, 1, 2), before=[0])
        # General boundary test, independent of production hard-closed regions.
        boundary = replace(prepared.problem, blocked=np.array([False, True, False]))
        prepared = replace(prepared, problem=boundary)
        context, packet, decoded = requests_for(data, [prepared], 'compact')
        np.testing.assert_array_equal(decoded[0].prepared.problem.blocked, boundary.blocked)
        altered = replace(prepared, problem=replace(boundary, effective_weights=boundary.effective_weights-.25))
        _, dynamic, decoded = requests_for(data, [altered], 'compact')
        self.assertEqual(len(dynamic[0])-len(packet[0]), 8*3)
        self.assertEqual(bits(decoded[0].prepared.problem.effective_weights), bits(altered.problem.effective_weights))

    def test_decoded_workers_retain_every_proposal_and_compatible_choice(self):
        for condition in CONDITIONS:
            for seed in (0, 11, 21):
                data = make_case(condition, seed)
                boundaries = [prepare_case(data, r)[0] for r in ((0, 1, 2), (3, 4, 5))]
                before = prepare_case(data)[1]
                expected = [run_local_worker(p, rid, 3, 91, 8, 2, None, False, False)
                            for rid, p in enumerate(boundaries)]
                for codec in CODECS:
                    context, _, requests = requests_for(data, boundaries, codec, response_compaction=False)
                    actual = [run_local_worker(r.prepared, r.region_id, r.round_id, r.seed,
                              r.quota, r.pilot_proposals, None, False, r.response_compaction)
                              for r in requests]
                    for old, new in zip(expected, actual):
                        self.assertEqual(proposal_signature(old.proposals), proposal_signature(new.proposals))
                        self.assertEqual((old.scored_candidates, old.bound_closed),
                                         (new.scored_candidates, new.bound_closed))
                    responses = [worker.transmitted_proposals for worker in actual]
                    packets = encode_response_wave(context, requests, responses, codec=codec)
                    decoded = decode_response_wave(context, requests, packets)
                    self.assertEqual([proposal_signature(p) for p in decoded],
                                     [proposal_signature(p) for p in responses])
                    flat = [p for row in decoded for p in row]
                    selected = pack_compatible_proposals(flat, data[1]).proposals
                    reference = pack_compatible_proposals([p for w in expected for p in w.proposals], data[1]).proposals
                    self.assertEqual(proposal_signature(selected), proposal_signature(reference))
                    self.assertAlmostEqual(independent_value(data, apply_changes(before, selected))
                        -independent_value(data, before), sum(p.gain for p in selected), places=10)

    def test_response_order_signed_zero_and_load_delta(self):
        for condition in CONDITIONS:
            data = make_case(condition)
            p, _ = prepare_case(data, before=[0])
            for codec in CODECS:
                context, _, requests = requests_for(data, [p], codec)
                zero = (0,)*data[2].num_prbs
                delta = tuple(map(int, context.incidence[1]-context.incidence[0])) if condition == 'higher_order' else zero
                proposals = (BatchProposal(0, 7, (0,), (1,), -0., delta),
                             BatchProposal(0, 2, (), (), np.nextafter(0., 1.), zero))
                packets = encode_response_wave(context, requests, [proposals], codec=codec)
                actual = decode_response_wave(context, requests, packets)[0]
                self.assertEqual(proposal_signature(actual), proposal_signature(proposals))
                with self.assertRaises(ValueError):
                    encode_response_wave(context, requests, [(replace(proposals[0], load_delta=(5,)*4),)], codec=codec)

    def test_commit_roundtrip_and_bounds_for_sparse_and_dense_changes(self):
        data = make_case('higher_order')
        p, _ = prepare_case(data)
        context = BoundaryWireContext(*data)
        for removed, added in (((), (1,)), ((0, 2, 4), (1, 3, 5)), ((), ())):
            proposal = BatchProposal(0, 0, removed, added, 2., (0,)*4)
            for codec in CODECS:
                packet = encode_commit_packet(context, [proposal], round_id=9, codec=codec)
                decoded = decode_commit_packet(context, packet)
                self.assertEqual((decoded.round_id, decoded.removed, decoded.added), (9, removed, added))
                self.assertLessEqual(len(packet), commit_packet_upper_bound(context, [p], codec=codec))
        with self.assertRaises(ValueError):
            encode_commit_packet(context, [replace(proposal, added=(1,), removed=(1,))], round_id=1)

    def test_response_upper_bounds_cover_all_quotas_and_full_support(self):
        data = make_case('hard_binary')
        p, _ = prepare_case(data, before=[0, 3])
        for quota in (1, 2, 5, 130):
            for codec in CODECS:
                context, _, requests = requests_for(data, [p], codec, quota=quota)
                proposals = [BatchProposal(0, i, (0, 3), (1, 2, 4, 5), 1., (0,)*4) for i in range(quota)]
                packet = encode_response_wave(context, requests, [proposals], codec=codec)
                self.assertLessEqual(len(packet[0]), response_wave_upper_bound(context, [p], [quota], codec=codec))
                self.assertEqual(len(decode_response_wave(context, requests, packet)[0]), quota)

    def test_large_candidate_positions_and_max_uint32_proposal_ids(self):
        n = 300
        config = ScenarioConfig('wide-dictionary', n, n, 1, 1, condition='hard_binary')
        candidates = [Candidate(10000+i, 0, (i,), PUSCH_SU, i, 1, 1., (1.,)) for i in range(n)]
        state = UserState(np.zeros((n, 1)), np.ones(n), np.ones(n), np.eye(n))
        data = candidates, build_conflict_model(candidates, config, state), config
        p, _ = prepare_case(data, (0, 127, 128, 299), before=[127])
        for codec in CODECS:
            context, _, requests = requests_for(data, [p], codec, quota=(1 << 32)-1)
            proposal = BatchProposal(0, (1 << 32)-2, (127,), (0, 128, 299), 2., (0,)*n)
            packet = encode_response_wave(context, requests, [[proposal]], codec=codec)
            self.assertEqual(proposal_signature(decode_response_wave(context, requests, packet)[0]),
                             proposal_signature([proposal]))
            with self.assertRaises(ValueError):
                encode_response_wave(context, requests, [[replace(proposal, proposal_id=1 << 32)]], codec=codec)

    def test_truncation_trailing_and_headers_are_rejected(self):
        data = make_case()
        p, _ = prepare_case(data)
        for codec in CODECS:
            context, packets, requests = requests_for(data, [p], codec)
            packet = packets[0]
            for end in range(len(packet)):
                with self.assertRaises(ValueError):
                    decode_request_wave(context, (packet[:end],))
            for offset, value in ((0, 1), (4, 9), (5, 2), (6, 7), (7, 1)):
                corrupt = bytearray(packet)
                corrupt[offset] = value
                with self.assertRaises(ValueError):
                    decode_request_wave(context, [corrupt])
            with self.assertRaises(ValueError):
                decode_request_wave(context, [packet+b'\x00'])
            response = encode_response_wave(context, requests, [()], codec=codec)[0]
            with self.assertRaises(ValueError):
                decode_response_wave(context, requests, [response[:-1]])
            with self.assertRaises(ValueError):
                decode_response_wave(context, requests, [response+b'\x00'])
            commit = encode_commit_packet(context, (), round_id=1, codec=codec)
            with self.assertRaises(ValueError):
                decode_commit_packet(context, commit[:-1])

    def test_noncanonical_varints_bitmap_padding_and_nonfinite_metadata(self):
        data = make_case('hard_binary')
        p, _ = prepare_case(data, (0, 1, 2), before=[0])
        context, packets, _ = requests_for(data, [p], 'compact')
        packet = packets[0]
        # Compact shared header is 14B after the 16B envelope; rid is first varint.
        with self.assertRaises(ValueError):
            decode_request_wave(context, [packet[:30]+b'\x80\x00'+packet[31:]])
        # Four 1B integer fields, flags, three delta IDs, then 1B warm mask.
        malformed = bytearray(packet)
        malformed[38] |= 128
        with self.assertRaises(ValueError):
            decode_request_wave(context, [malformed])
        malformed = bytearray(packet)
        malformed[-16:-8] = struct.pack('<d', float('nan'))
        with self.assertRaises(ValueError):
            decode_request_wave(context, [malformed])
        for value in (-1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                requests_for(data, [p], 'compact', worker_allowance_ms=value)

    def test_response_rejects_wrong_warm_support_duplicate_ids_and_trailing(self):
        data = make_case('hard_binary')
        p, _ = prepare_case(data, (0, 1, 2), before=[0])
        for codec in CODECS:
            context, _, requests = requests_for(data, [p], codec)
            good = BatchProposal(0, 0, (0,), (1,), 1., (0,)*4)
            for bad in (replace(good, removed=(2,)), replace(good, added=(0,)),
                        replace(good, added=(3,)), replace(good, added=(1, 1)),
                        replace(good, gain=float('nan')), replace(good, region_id=1)):
                with self.assertRaises(ValueError):
                    encode_response_wave(context, requests, [(bad,)], codec=codec)
            with self.assertRaises(ValueError):
                encode_response_wave(context, requests, [(good, good)], codec=codec)


class LinkTransportTests(unittest.TestCase):
    def test_serializes_all_packets_and_charges_propagation_once_per_phase(self):
        clock = FakeClock()
        link = LinkTransport(1., 4., clock, clock.wait)
        first = link.send([b'a'*50, b'b'*75], phase='request', round_id=2)
        second = link.send(b'c'*250, phase='response', round_id=2)
        self.assertEqual(first.packet_lengths, (50, 75))
        self.assertEqual(first.packet_hashes, (sha256(b'a'*50).hexdigest(), sha256(b'b'*75).hexdigest()))
        self.assertEqual((first.payload_bytes, first.serialization_ms, first.propagation_ms), (125, 1., 2.))
        self.assertAlmostEqual(first.actual_wait_ms, 3.)
        self.assertAlmostEqual(second.completed_ms, 7.)
        self.assertEqual(clock.waits, [.003, .004])
        self.assertEqual(len(link.records), 2)
        self.assertEqual(link.estimate_serialization_ms(125), 1.)

    def test_infinite_bandwidth_zero_rtt_and_empty_phase_never_sleep(self):
        clock = FakeClock()
        link = LinkTransport(math.inf, 0., clock, clock.wait)
        sent = link.send([b'x', b'y'], phase='zero')
        empty = link.send([], phase='empty', propagation_ms=10.)
        self.assertEqual(clock.waits, [])
        self.assertEqual((sent.planned_wait_ms, sent.actual_wait_ms, sent.rate_mbps), (0., 0., None))
        self.assertEqual(empty.planned_wait_ms, 0.)
        self.assertEqual(len(link.records), 1)

    def test_shared_mu_and_worker_phases_are_causal_and_overshoot_is_measured(self):
        clock = FakeClock()
        def wait(seconds):
            clock.wait(seconds+.0002)
        link = LinkTransport(2., 2., clock, wait)
        for phase in ('mu_request', 'mu_response', 'worker_request', 'worker_response', 'commit'):
            link.send([b'a'*100], phase=phase, round_id=0)
            clock.advance(.3)  # Real computation between barriers.
        for a, b in zip(link.records, link.records[1:]):
            self.assertAlmostEqual(b.started_ms-a.completed_ms, .3)
        for record in link.records:
            self.assertAlmostEqual(record.actual_wait_ms-record.planned_wait_ms, .2)
        self.assertEqual(len(clock.waits), 5)
        self.assertAlmostEqual(link.records[-1].completed_ms, 9.2)

    def test_commit_recipient_copies_share_propagation_but_all_consume_bandwidth(self):
        clock = FakeClock()
        link = LinkTransport(1., 8., clock, clock.wait)
        record = link.send((b'x'*125,)*3, phase='commit')
        self.assertEqual((record.serialization_ms, record.propagation_ms, record.planned_wait_ms), (3., 4., 7.))
        self.assertEqual(clock.waits, [.007])

    def test_early_wakeup_completes_only_the_unpaid_remainder(self):
        clock = FakeClock()
        calls = []
        def interrupted_wait(seconds):
            calls.append(seconds)
            clock.seconds += seconds/2 if len(calls) == 1 else seconds
        link = LinkTransport(1., 2., clock, interrupted_wait)
        record = link.send(b'x'*125, phase='request')
        self.assertEqual(calls, [.002, .001])
        self.assertAlmostEqual(record.actual_wait_ms, 2.)
        self.assertAlmostEqual(record.planned_wait_ms, 2.)

    def test_invalid_transport_parameters_and_packets_are_rejected(self):
        for bandwidth in (-1., 0., float('nan'), -float('inf')):
            with self.assertRaises(ValueError):
                LinkTransport(bandwidth)
        for rtt in (-1., float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                LinkTransport(1., rtt)
        clock = FakeClock()
        link = LinkTransport(None, 0., clock, clock.wait)
        with self.assertRaises(ValueError):
            link.send([125], phase='bad')
        with self.assertRaises(ValueError):
            link.send([b'x'], phase='bad', propagation_ms=-1.)
        with self.assertRaises(ValueError):
            link.serialization_ms(-1)


if __name__ == '__main__':
    unittest.main()