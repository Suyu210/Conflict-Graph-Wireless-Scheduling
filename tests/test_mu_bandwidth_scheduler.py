"""Causal MU acquisition, payload timing, budget admission and return safety."""
from dataclasses import replace
import struct
import unittest
from unittest.mock import patch
import numpy as np
import rrmbg.mu_bandwidth_scheduler as module
from rrmbg.mu_bandwidth_scheduler import (mu_bandwidth_schedule, decode_refresh_request,
    decode_refresh_response)
from rrmbg.mu_lease_scheduler import (GroupLease, encode_refresh_request,
    encode_refresh_response)
from rrmbg.mu_orthogonality import certify_mu_group
from rrmbg.mu_slack_scheduler import MUSlackCache, mu_slack_schedule
from tests.test_deadline_local_scheduler import FakeClock
from tests.test_mu_lease_scheduler import make_mu_case, choose_wdr


class MUBandwidthTests(unittest.TestCase):
    def invoke(self, *, clock=None, cache=None, provider=None, data=None, **kwargs):
        clock = FakeClock() if clock is None else clock
        options = dict(cache=MUSlackCache() if cache is None else cache,
            snapshot_key="bandwidth-contract", channels_at=(lambda t: np.eye(2)) if provider is None else provider,
            start_time_ms=0., time_budget_ms=20., drift_per_ms=0., hold_ms=1.,
            clock=clock, wait=clock.wait, scheduler=choose_wdr)
        options.update(kwargs)
        return mu_bandwidth_schedule(*(make_mu_case() if data is None else data), **options)

    def test_acquisition_occurs_after_serialized_request(self):
        clock, seen = FakeClock(), []
        def provider(t):
            seen.append(t)
            return np.eye(2)
        result = self.invoke(clock=clock, provider=provider, refresh_rtt_ms=4., link_rate_mbps=2.)
        # One group: request24 B, reply41 B, half RTT per direction.
        self.assertAlmostEqual(seen[0], 2.+24*.008/2)
        self.assertAlmostEqual(result.refresh_records[0].sampled_at_ms, seen[0])
        self.assertAlmostEqual(result.runtime_ms, 4.+65*.008/2)
        self.assertAlmostEqual(result.link_serialization_ms, 65*.008/2)
        self.assertAlmostEqual(result.link_propagation_ms, 4.)
        self.assertEqual([r.phase for r in result.link_records], ["mu_request","mu_response"])
        self.assertAlmostEqual(sum(clock.waits)*1000, result.runtime_ms)

    def test_worker_receives_post_transfer_remaining_budget(self):
        seen = []
        def observe(*args, **kwargs):
            seen.append(kwargs)
            return choose_wdr(*args, **kwargs)
        result = self.invoke(scheduler=observe, refresh_rtt_ms=2., link_rate_mbps=1.)
        self.assertAlmostEqual(seen[0]["time_budget_ms"],20.-2.-65*.008)
        self.assertEqual(seen[0]["external_validation_reserve_ms"], 2.)
        self.assertIsNotNone(seen[0]["link"])
        self.assertEqual(result.retained_savings_ms,0.)

    def test_serialization_changes_refresh_admission(self):
        aware = self.invoke(time_budget_ms=5.,link_rate_mbps=.1,bandwidth_admission=True)
        unaware = self.invoke(time_budget_ms=5.,link_rate_mbps=.1,bandwidth_admission=False)
        self.assertTrue(aware.refresh_skipped_budget)
        self.assertFalse(unaware.refresh_skipped_budget)
        self.assertEqual(aware.refreshed_groups,0)
        self.assertEqual(aware.link_records,())
        self.assertGreater(unaware.runtime_ms,5.)
        self.assertEqual(aware.selected,list(aware.su_selected))

    def test_infinite_bandwidth_and_zero_rtt_match_original(self):
        for condition in ("hard_binary","soft_interference","higher_order"):
            data = make_mu_case(condition)
            provider = lambda t: np.eye(2)
            old_clock,new_clock=FakeClock(),FakeClock()
            common=dict(snapshot_key="bandwidth-contract",channels_at=provider,start_time_ms=0.,
                        time_budget_ms=20.,drift_per_ms=0.,hold_ms=1.,scheduler=choose_wdr)
            old=mu_slack_schedule(*data,cache=MUSlackCache(),clock=old_clock,wait=old_clock.wait,**common)
            new=mu_bandwidth_schedule(*data,cache=MUSlackCache(),clock=new_clock,wait=new_clock.wait,**common)
            for name in ("selected","objective","allowed_indices","refreshed_groups",
                         "runtime_ms","refresh_records","availability_records","receiver_records"):
                self.assertEqual(getattr(old,name),getattr(new,name),name)
            self.assertEqual(new.link_serialization_ms,0.)
            self.assertEqual(new_clock.waits,[])

    def test_reused_groups_do_not_transmit_refresh_again(self):
        clock,cache=FakeClock(),MUSlackCache()
        provider=lambda t: np.eye(2)
        cold=self.invoke(clock=clock,cache=cache,provider=provider,refresh_rtt_ms=2.,link_rate_mbps=1.)
        warm=self.invoke(clock=clock,cache=cache,provider=provider,refresh_rtt_ms=2.,link_rate_mbps=1.,start_time_ms=100.)
        self.assertEqual(len(cold.link_records),2)
        self.assertEqual(warm.link_records,())
        self.assertEqual(warm.reused_groups,1)
        self.assertEqual(warm.saved_refresh_rtt_estimate_ms,2.)
        self.assertEqual(warm.retained_savings_ms,1.125)

    def test_wire_response_is_consumed_by_cache(self):
        original = module.decode_refresh_response
        seen=[]
        def capture(*args):
            answer=original(*args)
            seen.extend(answer)
            return answer
        cache=MUSlackCache()
        with patch.object(module,"decode_refresh_response",side_effect=capture):
            self.invoke(cache=cache)
        self.assertIs(cache.entries[(0,1)],seen[0])

    def test_refresh_codec_preserves_certificate_values(self):
        certificate=certify_mu_group(np.eye(2),(0,1),.0002)
        lease=GroupLease((0,1),12.25,certificate)
        req=encode_refresh_request([(0,1)],10.5)
        self.assertEqual(decode_refresh_request(req,2),(((0,1),),10.5))
        response=encode_refresh_response([lease],12.25)
        self.assertEqual(decode_refresh_response(response,((0,1),),.5),(lease,))
        for packet in (b"",response[:-1],response+b"x",b"\x02"+response[1:]):
            with self.assertRaises(ValueError):decode_refresh_response(packet,((0,1),),.5)
        for packet in (b"",req[:-1],req+b"x",struct.pack("<IIdII",1,1,0.,1,0)):
            with self.assertRaises(ValueError):decode_refresh_request(packet,2)

    def test_return_packaging_still_enforces_lease(self):
        clock=FakeClock()
        original=module.MUBandwidthScheduleResult
        def slow(*args,**kwargs):
            result=original(*args,**kwargs)
            clock.advance(40.)
            return result
        with patch.object(module,"MUBandwidthScheduleResult",side_effect=slow):
            result=self.invoke(clock=clock,drift_per_ms=.01,time_budget_ms=10.)
        self.assertEqual(result.selected,list(result.su_selected))
        self.assertEqual(result.runtime_ms,40.)
        self.assertEqual(result.fallback_reason,"expired_during_slack_packaging")

    def test_cache_is_bound_to_link_policy(self):
        cache=MUSlackCache()
        provider=lambda t: np.eye(2)
        self.invoke(cache=cache,provider=provider,link_rate_mbps=2.)
        for option in (dict(link_rate_mbps=5.),dict(codec="reference",link_rate_mbps=2.),
                       dict(bandwidth_admission=False,link_rate_mbps=2.)):
            with self.assertRaises(ValueError):
                self.invoke(cache=cache,provider=provider,start_time_ms=100.,**option)

    def test_nonfinite_or_invalid_link_parameters(self):
        for rate in (0.,-1.,float("nan"),float("-inf")):
            with self.assertRaises(ValueError):self.invoke(link_rate_mbps=rate)
        with self.assertRaises(ValueError):self.invoke(codec="unknown")


if __name__ == "__main__":
    unittest.main()
