"""Lossless scheduling paths and causally paid finite-bandwidth transport."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import rrmbg.bandwidth_scheduler as bandwidth
import rrmbg.slack_aware_scheduler as original
from rrmbg.algorithms import greedy_wdr
from rrmbg.boundary_wire import BoundaryWireContext, LinkTransport, decode_request_wave, decode_response_wave
from tests.test_adaptive_batch_scheduler import make_case, independent_value, apply_changes
from tests.test_local_adaptive_scheduler import eight_stars, event_values
from tests.test_deadline_local_scheduler import FakeClock, full_worker
from tests.test_slack_aware_scheduler import independent_actions


class BandwidthSchedulingTests(unittest.TestCase):
    def run_virtual(self, data=None, **kwargs):
        data = make_case('hard_binary') if data is None else data
        clock = kwargs.pop('clock', FakeClock())
        rate = kwargs.pop('rate_mbps', 2.)
        rtt = kwargs.pop('rtt_ms', 2.)
        link = LinkTransport(rate_mbps=rate, rtt_ms=rtt, clock=clock, wait=clock.wait)
        options = dict(max_rounds=3, max_regions_per_round=2, max_region_size=3,
                       value_gate=False, link=link)
        options.update(kwargs)
        with patch.object(bandwidth, 'run_deadline_worker', side_effect=full_worker):
            result = bandwidth.bandwidth_boundary_schedule(*data, **options)
        return result, link, clock

    def test_infinite_bandwidth_preserves_original_proposals_events_and_work(self):
        for condition in ('hard_binary', 'soft_interference', 'higher_order'):
            for seed in (0, 7):
                data = make_case(condition, seed)
                options = dict(max_rounds=4, max_regions_per_round=3, max_region_size=4,
                               seed=seed, value_gate=False)
                expected = original.slack_aware_boundary_schedule(*data, **options)
                for codec in ('reference', 'compact'):
                    actual = bandwidth.bandwidth_boundary_schedule(*data, codec=codec, **options)
                    self.assertEqual(event_values(actual), event_values(expected))
                    for field in ('selected', 'objective', 'proposals', 'scored_candidates',
                                  'worker_exchange_waves', 'preparation_calls', 'cache_reuses'):
                        self.assertEqual(getattr(actual, field), getattr(expected, field), field)
                    self.assertEqual([r.proposal_gains for r in actual.region_records],
                                     [r.proposal_gains for r in expected.region_records])
                    self.assertEqual([r.accepted_proposals for r in actual.round_records],
                                     [r.accepted_proposals for r in expected.round_records])
                    self.assertEqual(actual.serialization_ms, 0.)
                    self.assertEqual(actual.propagation_ms, 0.)

    def test_compact_changes_bytes_not_selected_actions_or_proposal_stream(self):
        data = eight_stars()
        reference, _, _ = self.run_virtual(data, codec='reference', max_region_size=3)
        compact, _, _ = self.run_virtual(data, codec='compact', max_region_size=3)
        self.assertEqual(event_values(reference), event_values(compact))
        self.assertEqual(reference.proposals, compact.proposals)
        self.assertEqual(reference.scored_candidates, compact.scored_candidates)
        self.assertLess(compact.communication_bytes, reference.communication_bytes)
        self.assertLess(compact.serialization_ms, reference.serialization_ms)
        self.assertEqual(compact.propagation_ms, reference.propagation_ms)

    def test_all_bytes_are_paid_before_next_consumer_with_no_extra_full_rtt(self):
        result, link, clock = self.run_virtual(codec='compact', max_rounds=1)
        self.assertEqual([r.phase for r in link.records],
                         ['worker_request', 'worker_reply', 'commit_notice'])
        self.assertEqual(result.physical_packets, sum(len(r.packet_lengths) for r in link.records))
        self.assertEqual(result.communication_bytes, sum(r.payload_bytes for r in link.records))
        self.assertEqual(result.communication_bytes,
                         result.request_bytes+result.response_bytes+result.commit_bytes)
        self.assertAlmostEqual(result.propagation_ms, 3.)
        self.assertAlmostEqual(result.serialization_ms, 8*result.communication_bytes/(2.*1000))
        self.assertAlmostEqual(result.runtime_ms, result.propagation_ms+result.serialization_ms)
        self.assertAlmostEqual(sum(clock.waits)*1000, result.link_wait_ms)
        self.assertAlmostEqual(result.events[-1].elapsed_ms, result.runtime_ms)

    def test_worker_consumes_decoded_prepared_state_after_request_delivery(self):
        data = make_case('higher_order', 13)
        clock = FakeClock()
        link = LinkTransport(rate_mbps=2., rtt_ms=4., clock=clock, wait=clock.wait)
        consumed = []
        def worker(*args):
            prepared = args[0]
            self.assertEqual(link.records[-1].phase, 'worker_request')
            self.assertGreater(clock(), 0.)
            # Outside IDs are intentionally not sent: the exact sufficient
            # conditional fields and transmitted incumbent value drive work.
            self.assertEqual(prepared.problem.outside, ())
            consumed.append(prepared)
            return full_worker(*args)
        with patch.object(bandwidth, 'run_deadline_worker', side_effect=worker):
            result = bandwidth.bandwidth_boundary_schedule(*data, link=link, codec='compact',
                max_rounds=1, max_region_size=4, max_regions_per_round=2, value_gate=False)
        self.assertTrue(consumed)
        self.assertEqual(len(consumed), result.regions_attempted)

    def test_packet_traces_decode_and_drive_exact_transmitted_pool(self):
        data = make_case('higher_order', 17)
        context = BoundaryWireContext(*data)
        result, _, _ = self.run_virtual(data, codec='compact', max_region_size=4)
        requests = {}
        decoded = {}
        for record in result.wire_records:
            packets = tuple(bytes.fromhex(p) for p in record.packet_hex)
            if record.phase == 'worker_request':
                requests[record.round_id] = decode_request_wave(context, packets)
            elif record.phase == 'worker_reply':
                decoded[record.round_id] = decode_response_wave(context, requests[record.round_id], packets)
        for row in result.proposal_transmission_records:
            actual = decoded[row.round_id][row.region_id]
            self.assertEqual([(p.proposal_id,p.removed,p.added,p.gain) for p in actual],
                             [(p.proposal_id,p.removed,p.added,p.gain) for p in row.transmitted])
        selected = list(result.events[0].selected)
        for row in result.round_records:
            selected = apply_changes(selected, row.accepted_proposals)
            self.assertAlmostEqual(independent_value(data, selected), row.after_objective)
        self.assertEqual(selected, result.selected)

    def test_zero_budget_initializes_wdr_without_link_or_region_work(self):
        data = make_case()
        result, link, _ = self.run_virtual(data, time_budget_ms=0.)
        self.assertEqual(result.selected, sorted(greedy_wdr(data[0], data[1]).selected))
        self.assertFalse(link.records)
        self.assertEqual(result.proposals, 0)
        self.assertEqual(result.communication_bytes, 0)

    def test_tiny_bandwidth_denies_before_sending(self):
        result, link, _ = self.run_virtual(time_budget_ms=30., rate_mbps=.001)
        self.assertFalse(link.records)
        self.assertEqual(result.proposals, 0)
        self.assertEqual(result.selected, list(result.events[0].selected))
        self.assertEqual(result.stop_reason, 'completion_budget')

    def test_unaware_control_still_pays_bandwidth_and_discards_late_reply(self):
        result, link, _ = self.run_virtual(time_budget_ms=30., rate_mbps=.001,
                                         bandwidth_admission=False)
        self.assertTrue(link.records)
        self.assertGreater(result.runtime_ms, 30.)
        self.assertEqual(result.selected, list(result.events[0].selected))
        self.assertEqual(result.accepted_steps, 0)
        self.assertFalse(any(r.phase == 'commit_notice' for r in link.records))

    def test_request_arrival_allowance_subtracts_only_unpaid_transport(self):
        result, _, _ = self.run_virtual(time_budget_ms=100., max_rounds=1, codec='compact')
        dispatch, arrival = result.wire_budget_records[:2]
        self.assertEqual(dispatch.phase, 'dispatch')
        self.assertEqual(arrival.phase, 'request_arrived')
        self.assertEqual(arrival.request_bytes, 0)
        self.assertEqual(arrival.request_serialization_ms, 0.)
        self.assertAlmostEqual(arrival.worker_allowance_ms, dispatch.worker_allowance_ms, places=9)
        self.assertAlmostEqual(dispatch.unpaid_propagation_ms-arrival.unpaid_propagation_ms, 1.)

    def test_request_oversleep_reduces_worker_window_and_cannot_create_late_commit(self):
        data = make_case()
        clock = FakeClock()
        def late_wait(seconds):
            clock.wait(seconds)
            if len(clock.waits) == 1:
                clock.advance(200.)
        link = LinkTransport(rate_mbps=2., rtt_ms=2., clock=clock, wait=late_wait)
        result = bandwidth.bandwidth_boundary_schedule(*data, link=link, time_budget_ms=100.,
            max_rounds=1, max_region_size=3, max_regions_per_round=1, value_gate=False)
        arrival = next(r for r in result.wire_budget_records if r.phase == 'request_arrived')
        self.assertEqual(arrival.worker_allowance_ms, 0.)
        self.assertEqual(result.worker_start_rejections, 1)
        self.assertEqual(result.proposals, 0)
        self.assertEqual(result.accepted_steps, 0)

    def test_commit_payload_is_delivered_to_all_distinct_accepted_owners(self):
        result, link, _ = self.run_virtual(eight_stars(), max_regions_per_round=4,
                                         max_rounds=1, codec='compact')
        commit = next(r for r in link.records if r.phase == 'commit_notice')
        attempt = result.commit_attempt_records[0]
        self.assertGreater(attempt.recipients, 1)
        self.assertEqual(len(commit.packet_lengths), attempt.recipients)
        self.assertEqual(commit.payload_bytes, attempt.packet_bytes*attempt.recipients)

    def test_shared_link_history_is_not_credited_to_inner_result(self):
        clock = FakeClock()
        link = LinkTransport(rate_mbps=2., rtt_ms=2., clock=clock, wait=clock.wait)
        before = link.send((b'earlier refresh',), phase='refresh_reply')
        result = bandwidth.bandwidth_boundary_schedule(*make_case(), link=link, max_rounds=0)
        self.assertEqual(result.link_records, ())
        self.assertEqual(result.link_wait_ms, 0.)
        self.assertEqual(result.runtime_ms, 0.)
        self.assertEqual(len(link.records), 1)

    def test_thread_and_serial_paths_preserve_fixed_work_selection(self):
        data = eight_stars()
        options = dict(max_rounds=3, max_regions_per_round=4, max_region_size=3,
                       codec='compact', value_gate=False)
        serial = bandwidth.bandwidth_boundary_schedule(*data, **options)
        threaded = bandwidth.bandwidth_boundary_schedule(*data, backend='thread', max_workers=2, **options)
        self.assertEqual(event_values(serial), event_values(threaded))
        self.assertEqual(serial.communication_bytes, threaded.communication_bytes)
        self.assertEqual(serial.proposals, threaded.proposals)

    def test_result_construction_cost_is_counted(self):
        clock = FakeClock()
        constructor = bandwidth.BandwidthScheduleResult
        def package(*args, **kwargs):
            result = constructor(*args, **kwargs)
            clock.advance(3.)
            return result
        with patch.object(bandwidth, 'BandwidthScheduleResult', side_effect=package):
            result, _, _ = self.run_virtual(clock=clock, max_rounds=0)
        self.assertEqual(result.runtime_ms, 3.)
        self.assertEqual(result.packaging_ms, 3.)

    def test_bandwidth_does_not_add_an_extra_value_gate_wave(self):
        result, link, _ = self.run_virtual(independent_actions(), value_gate=True,
            max_rounds=6, max_regions_per_round=1, max_region_size=1)
        self.assertEqual(result.worker_exchange_waves, 2)
        self.assertEqual(result.history_gate_stops, 1)
        self.assertEqual(len(link.records), 4)
        self.assertEqual([r.phase for r in link.records], ['worker_request','worker_reply']*2)

    def test_encoding_overrun_denies_before_a_request_is_sent(self):
        clock = FakeClock()
        encoder = bandwidth.encode_request_wave
        def delayed_encode(*args, **kwargs):
            packet = encoder(*args, **kwargs)
            clock.advance(60.)
            return packet
        with patch.object(bandwidth, 'encode_request_wave', side_effect=delayed_encode):
            result, link, _ = self.run_virtual(clock=clock, time_budget_ms=100., max_rounds=1)
        self.assertFalse(link.records)
        self.assertEqual(result.proposals, 0)
        self.assertEqual(result.stop_reason, 'completion_budget')
        self.assertFalse(result.wire_budget_records[-1].admitted)

    def test_commit_arrival_after_deadline_is_not_applied(self):
        clock = FakeClock()
        link = LinkTransport(rate_mbps=2., rtt_ms=2., clock=clock, wait=clock.wait)
        original_send = link.send
        def delayed_commit(packets, **kwargs):
            result = original_send(packets, **kwargs)
            if kwargs['phase'] == 'commit_notice':
                clock.advance(150.)
            return result
        with patch.object(link, 'send', side_effect=delayed_commit), \
                patch.object(bandwidth, 'run_deadline_worker', side_effect=full_worker):
            result = bandwidth.bandwidth_boundary_schedule(*make_case("hard_binary"), link=link,
                time_budget_ms=100., max_rounds=1, max_regions_per_round=1,
                max_region_size=3, value_gate=False)
        self.assertEqual(result.accepted_steps, 0)
        self.assertEqual(result.selected, list(result.events[0].selected))
        self.assertEqual(result.commit_notices, 1)
        self.assertGreater(result.commit_bytes, 0)
        self.assertFalse(result.commit_attempt_records[0].accepted)

    def test_decoded_worker_allowance_is_used_as_the_actual_cap(self):
        clock = FakeClock()
        decoder = bandwidth.decode_request_wave
        def closed_window(*args, **kwargs):
            return tuple(replace(request, worker_allowance_ms=0.)
                         for request in decoder(*args, **kwargs))
        link = LinkTransport(rate_mbps=2., rtt_ms=2., clock=clock, wait=clock.wait)
        with patch.object(bandwidth, 'decode_request_wave', side_effect=closed_window):
            result = bandwidth.bandwidth_boundary_schedule(*make_case('hard_binary'),
                link=link, time_budget_ms=100., max_rounds=1, max_regions_per_round=1,
                max_region_size=3, value_gate=False)
        self.assertEqual(result.proposals, 0)
        self.assertEqual(result.worker_start_rejections, 1)
        self.assertEqual(result.accepted_steps, 0)
        self.assertEqual(result.wire_budget_records[1].worker_allowance_ms, 0.)

    def test_unknown_codec_rejected_before_any_transport(self):
        with self.assertRaises(ValueError):
            bandwidth.bandwidth_boundary_schedule(*make_case(), codec='approximate')


if __name__ == '__main__':
    unittest.main()
