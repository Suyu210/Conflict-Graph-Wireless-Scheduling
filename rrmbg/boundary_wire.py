"""Lossless boundary messages and one ordered, rate-limited local link.

Both formats share a static candidate/model dictionary for one snapshot. Dynamic
worker inputs are decoded from bytes; no coordinator-side boundary object is
needed by the decoder. Transfer delays are local emulation, not network traffic.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import operator
import struct
from time import perf_counter, sleep

import numpy as np

from .batch_scheduler import BatchProposal, encode_commit, encode_proposal_response
from .boundary_scheduler import BoundaryProblem, _incidence, _validate
from .deadline_local_scheduler import encode_deadline_request
from .local_adaptive_scheduler import PreparedBoundary

_HEADER = struct.Struct('<4sBBBBII')
_MAGIC = b'CGBW'
_CODECS = {'reference': 0, 'compact': 1}
_U32 = (1 << 32)-1


def _uint(value, maximum=_U32):
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError('wire integer required') from exc
    if not 0 <= result <= maximum:
        raise ValueError('wire integer out of range')
    return result


def _finite(value, nonnegative=False):
    value = float(value)
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError('invalid wire floating point value')
    return value


def _varint(value):
    value = _uint(value)
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _vsize(value):
    return max(1, (_uint(value).bit_length()+6)//7)


class _Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    @property
    def remaining(self):
        return len(self.data)-self.pos

    def take(self, count):
        if count < 0 or count > self.remaining:
            raise ValueError('truncated wire packet')
        result = self.data[self.pos:self.pos+count]
        self.pos += count
        return result

    def unpack(self, fmt):
        item = struct.Struct(fmt)
        return item.unpack(self.take(item.size))

    def varint(self):
        value = 0
        for i in range(5):
            byte = self.unpack('<B')[0]
            value |= (byte & 127) << (7*i)
            if not byte & 128:
                if value > _U32 or (i and byte == 0):
                    raise ValueError('noncanonical or oversized variable integer')
                return value
        raise ValueError('oversized variable integer')

    def finish(self):
        if self.remaining:
            raise ValueError('trailing wire data')


def _envelope(kind, codec, round_id, count):
    if codec not in _CODECS:
        raise ValueError('unsupported codec')
    return _HEADER.pack(_MAGIC, 1, kind, _CODECS[codec], 0,
                        _uint(round_id), _uint(count))


def _open(data, expected_kind):
    reader = _Reader(data)
    magic, version, kind, code, reserved, round_id, count = reader.unpack('<4sBBBBII')
    if (magic != _MAGIC or version != 1 or kind != expected_kind
            or code not in (0, 1) or reserved):
        raise ValueError('invalid boundary wire header')
    return reader, ('reference' if code == 0 else 'compact'), round_id, count


def _one_packet(packets):
    if isinstance(packets, (bytes, bytearray, memoryview)):
        return bytes(packets)
    packets = tuple(packets)
    if len(packets) != 1:
        raise ValueError('a wave requires exactly one envelope')
    if not isinstance(packets[0], (bytes, bytearray, memoryview)):
        raise ValueError('wire envelope must be encoded bytes')
    return bytes(packets[0])


def _mask(values):
    result = bytearray((len(values)+7)//8)
    for i, value in enumerate(values):
        if value:
            result[i//8] |= 1 << (i % 8)
    return bytes(result)


def _read_mask(reader, count):
    data = reader.take((count+7)//8)
    if count % 8 and data and data[-1] >> (count % 8):
        raise ValueError('nonzero padding bits')
    return np.array([bool(data[i//8] & (1 << (i % 8)))
                     for i in range(count)], dtype=bool)


def _ids(values, n):
    values = tuple(_uint(i) for i in values)
    if any(i >= n for i in values) or any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError('candidate positions must be sorted, distinct and in range')
    return values


def _delta_ids(values):
    result = bytearray()
    previous = 0
    for index, value in enumerate(values):
        result.extend(_varint(value if index == 0 else value-previous))
        previous = value
    return result


def _read_delta_ids(reader, count, n):
    if count > n or count > reader.remaining:
        raise ValueError('invalid candidate count')
    result, previous = [], 0
    for index in range(count):
        delta = reader.varint()
        value = delta if index == 0 else previous+delta
        if (index and delta == 0) or value >= n:
            raise ValueError('invalid delta candidate position')
        result.append(value)
        previous = value
    return tuple(result)


class BoundaryWireContext:
    """One-call static dictionary; candidate positions, never Candidate.id.

    A caller which has already run the identical core validation may pass
    validate=False. Context construction and incidence construction still occur
    inside that call and are charged to its runtime.
    """
    def __init__(self, candidates, model, config, *, validate=True):
        if validate:
            _validate(candidates, model, config)
        self.candidates = tuple(candidates)
        self.model = model
        self.config = config
        self.num_candidates = len(candidates)
        self.num_resources = config.num_prbs
        self.weights = np.array([c.weight for c in candidates], dtype=np.float64)
        self.adjacency = np.asarray(model.adjacency)
        self.soft_penalty = np.asarray(model.soft_penalty)
        self.incidence = _incidence(candidates, config)

    def resources(self, region):
        if self.config.condition != 'higher_order' or not region:
            return ()
        return tuple(int(i) for i in np.flatnonzero(self.incidence[list(region)].any(axis=0)))


@dataclass(frozen=True)
class DecodedRequest:
    prepared: PreparedBoundary
    round_id: int
    region_id: int
    seed: int
    quota: int
    pilot_proposals: int
    response_compaction: bool
    worker_allowance_ms: float | None
    rtt_bound_ms: float = 0.
    acceptance_reserve_ms: float = 0.
    commit_delay_ms: float = 0.
    return_reserve_ms: float = 0.


@dataclass(frozen=True)
class DecodedCommit:
    round_id: int
    removed: tuple[int, ...]
    added: tuple[int, ...]


def _check_prepared(context, prepared):
    p = prepared.problem
    region = _ids(p.region, context.num_candidates)
    if not region or prepared.root not in region:
        raise ValueError('nonempty region and its root are required')
    warm = _ids(p.warm_start, context.num_candidates)
    if not set(warm).issubset(region):
        raise ValueError('incumbent is outside region')
    touched = context.resources(region)
    take = np.ix_(region, region)
    if (prepared.num_resources != context.num_resources
            or tuple(prepared.touched_resources) != touched
            or not np.array_equal(p.adjacency, context.adjacency[take])
            or not np.array_equal(p.soft_penalty, context.soft_penalty[take])
            or not np.array_equal(p.incidence, context.incidence[np.ix_(region, touched)])
            or len(p.blocked) != len(region)
            or len(p.effective_weights) != len(region)
            or not np.isfinite(p.effective_weights).all()
            or len(p.outside_load) != len(touched)):
        raise ValueError('boundary disagrees with static dictionary')
    for load in p.outside_load:
        _uint(load)
    _finite(prepared.upper_gain, True)
    _finite(prepared.old_value)
    return region, warm, touched


def _restore(context, region, root_local, warm_mask, blocked, weights, loads,
             upper_gain, old_value):
    if not region or root_local >= len(region):
        raise ValueError('invalid region root')
    if len(weights) != len(region) or not np.isfinite(weights).all():
        raise ValueError('invalid boundary weights')
    _finite(upper_gain, True)
    _finite(old_value)
    touched = context.resources(region)
    if len(loads) != len(touched):
        raise ValueError('invalid resource loads')
    warm_local = np.flatnonzero(warm_mask)
    warm = tuple(region[i] for i in warm_local)
    take = np.ix_(region, region)
    h = context.adjacency[take].copy()
    c = context.soft_penalty[take].copy()
    incidence = context.incidence[np.ix_(region, touched)].astype(np.int64)
    old_load = (incidence[warm_local].sum(axis=0, dtype=np.int64) if len(warm_local)
                else np.zeros(len(touched), dtype=np.int64))
    problem = BoundaryProblem(region, (), warm, np.array(weights, dtype=np.float64),
        blocked, h, c, incidence, np.asarray(loads, dtype=np.int64),
        context.config.higher_order_lambda if context.config.condition == 'higher_order' else 0.,
        context.config.higher_order_threshold, {})
    return PreparedBoundary(problem, region[root_local], touched, context.num_resources,
        warm_local, warm_mask, old_value, old_load, h.astype(np.int64),
        np.asarray(region), upper_gain)


def encode_request_wave(context, prepared, *, codec='reference', round_id, seed,
                        quotas, pilot_proposals, response_compaction=True,
                        worker_allowance_ms=None, rtt_bound_ms=0.,
                        acceptance_reserve_ms=0., commit_delay_ms=0., return_reserve_ms=0.):
    """Encode one wave; reference extends the old packets by two exact doubles."""
    prepared, quotas = tuple(prepared), tuple(_uint(q) for q in quotas)
    if len(prepared) != len(quotas):
        raise ValueError('one quota per boundary is required')
    seed, pilot = _uint(seed, (1 << 64)-1), _uint(pilot_proposals)
    if not pilot or any(q == 0 for q in quotas):
        raise ValueError('dispatched quota and pilot must be positive')
    reserves = tuple(_finite(v, True) for v in (rtt_bound_ms, acceptance_reserve_ms,
                                               commit_delay_ms, return_reserve_ms))
    if worker_allowance_ms is not None:
        worker_allowance_ms = _finite(worker_allowance_ms, True)
    packet = bytearray(_envelope(1, codec, round_id, len(prepared)))
    if codec == 'compact':
        packet.extend(struct.pack('<QIBB', seed, pilot, bool(response_compaction),
                                  worker_allowance_ms is not None))
        if worker_allowance_ms is not None:
            packet.extend(struct.pack('<5d', worker_allowance_ms, *reserves))
    for rid, (p, quota) in enumerate(zip(prepared, quotas)):
        region, warm, touched = _check_prepared(context, p)
        if codec == 'reference':
            data = encode_deadline_request(p, round_id=round_id, region_id=rid,
                seed=seed, quota=quota, pilot_proposals=pilot,
                response_compaction=response_compaction, worker_allowance_ms=worker_allowance_ms,
                rtt_bound_ms=reserves[0], acceptance_reserve_ms=reserves[1],
                commit_delay_ms=reserves[2], return_reserve_ms=reserves[3])
            data += struct.pack('<dd', p.upper_gain, p.old_value)
            packet.extend(struct.pack('<I', len(data)))
            packet.extend(data)
        else:
            static_weights = (context.config.condition == 'hard_binary'
                and p.problem.effective_weights.astype('<f8', copy=False).tobytes()
                    == context.weights[list(region)].astype('<f8', copy=False).tobytes())
            has_blocked = bool(np.any(p.problem.blocked))
            for value in (rid, len(region), region.index(p.root), quota):
                packet.extend(_varint(value))
            packet.append(int(has_blocked) | (int(static_weights) << 1))
            packet.extend(_delta_ids(region))
            packet.extend(_mask([i in warm for i in region]))
            if has_blocked:
                packet.extend(_mask(p.problem.blocked))
            if not static_weights:
                packet.extend(np.asarray(p.problem.effective_weights, dtype='<f8').tobytes())
            packet.extend(struct.pack('<dd', p.upper_gain, p.old_value))
            for load in p.problem.outside_load:
                packet.extend(_varint(load))
    return (bytes(packet),)


def decode_request_wave(context, packets):
    reader, codec, round_id, count = _open(_one_packet(packets), 1)
    if count > reader.remaining:
        raise ValueError('impossible region count')
    result = []
    if codec == 'compact':
        seed, pilot, compact, timed = reader.unpack('<QIBB')
        if not pilot or compact > 1 or timed > 1:
            raise ValueError('invalid shared worker policy')
        allowance, *reserves = reader.unpack('<5d') if timed else (None, 0., 0., 0., 0.)
        for value in (() if allowance is None else (allowance, *reserves)):
            _finite(value, True)
    for rid in range(count):
        if codec == 'reference':
            length = reader.unpack('<I')[0]
            local = _Reader(reader.take(length))
            wire_round, wire_rid, m, r, seed, quota, root_local, offset = local.unpack('<IIIIQIII')
            if (wire_round != round_id or wire_rid != rid or offset or not quota
                    or m > context.num_candidates or r > context.num_resources
                    or m*14+r*8+28 > local.remaining):
                raise ValueError('invalid reference boundary header')
            values = [local.unpack('<IBdB') for _ in range(m)]
            region = _ids((v[0] for v in values), context.num_candidates)
            if any(v[1] > 1 or v[3] > 1 for v in values):
                raise ValueError('invalid boolean field')
            blocked = np.array([v[1] for v in values], dtype=bool)
            weights = np.array([v[2] for v in values], dtype=np.float64)
            warm_mask = np.array([v[3] for v in values], dtype=bool)
            resources = [local.unpack('<II') for _ in range(r)]
            if tuple(v[0] for v in resources) != context.resources(region):
                raise ValueError('resource dictionary mismatch')
            loads = [v[1] for v in resources]
            version, pilot, compact = local.unpack('<III')
            if version != 2 or not 0 < pilot <= quota or compact > 1:
                raise ValueError('invalid reference worker policy')
            allowance, reserves = None, (0., 0., 0., 0.)
            if local.remaining == 60:
                version, allowance, *reserves = local.unpack('<I5d')
                if version != 3:
                    raise ValueError('invalid deadline policy version')
                for value in (allowance, *reserves):
                    _finite(value, True)
            upper, old = local.unpack('<dd')
            local.finish()
        else:
            wire_rid, m, root_local, quota = (reader.varint() for _ in range(4))
            flags = reader.unpack('<B')[0]
            if wire_rid != rid or not quota or flags & ~3:
                raise ValueError('invalid compact boundary header')
            region = _read_delta_ids(reader, m, context.num_candidates)
            warm_mask = _read_mask(reader, m)
            blocked = _read_mask(reader, m) if flags & 1 else np.zeros(m, dtype=bool)
            if flags & 2:
                if context.config.condition != 'hard_binary':
                    raise ValueError('dynamic prices cannot be omitted')
                weights = context.weights[list(region)].copy()
            else:
                weights = np.frombuffer(reader.take(8*m), dtype='<f8').copy()
            upper, old = reader.unpack('<dd')
            loads = [reader.varint() for _ in context.resources(region)]
        p = _restore(context, region, root_local, warm_mask, blocked, weights, loads, upper, old)
        result.append(DecodedRequest(p, round_id, rid, seed, quota, min(pilot, quota),
            bool(compact), allowance, *reserves))
    reader.finish()
    return tuple(result)


def _proposal(context, request, pid, gain, removed, added):
    pid = _uint(pid)
    if pid >= request.quota:
        raise ValueError('proposal id exceeds assigned quota')
    _finite(gain)
    removed, added = _ids(removed, context.num_candidates), _ids(added, context.num_candidates)
    warm, region = set(request.prepared.problem.warm_start), set(request.prepared.problem.region)
    if (not set(removed).issubset(warm) or set(added) & warm
            or not set(added).issubset(region) or set(removed) & set(added)):
        raise ValueError('proposal changes disagree with incumbent boundary')
    loads = np.zeros(context.num_resources, dtype=np.int64)
    if context.config.condition == 'higher_order':
        if added:
            loads += context.incidence[list(added)].sum(axis=0, dtype=np.int64)
        if removed:
            loads -= context.incidence[list(removed)].sum(axis=0, dtype=np.int64)
    return BatchProposal(request.region_id, pid, removed, added, gain, tuple(map(int, loads)))


def encode_response_wave(context, requests, responses, *, codec='reference'):
    requests, responses = tuple(requests), tuple(tuple(p) for p in responses)
    if len(requests) != len(responses):
        raise ValueError('one response per request is required')
    round_id = requests[0].round_id if requests else 0
    packet = bytearray(_envelope(2, codec, round_id, len(requests)))
    for rid, (request, proposals) in enumerate(zip(requests, responses)):
        if request.region_id != rid or request.round_id != round_id or len(proposals) > request.quota:
            raise ValueError('response/request mismatch')
        ids = set()
        for p in proposals:
            checked = _proposal(context, request, p.proposal_id, p.gain, p.removed, p.added)
            if p.region_id != rid or p.proposal_id in ids or tuple(p.load_delta) != checked.load_delta:
                raise ValueError('invalid proposal metadata')
            ids.add(p.proposal_id)
        if codec == 'reference':
            data = encode_proposal_response(proposals, round_id=round_id, region_id=rid)
            packet.extend(struct.pack('<I', len(data)))
            packet.extend(data)
        else:
            packet.extend(_varint(rid))
            packet.extend(_varint(len(proposals)))
            region = request.prepared.problem.region
            for p in proposals:
                packet.extend(_varint(p.proposal_id))
                packet.extend(struct.pack('<d', p.gain))
                support = set(p.removed) | set(p.added)
                packet.extend(_mask([i in support for i in region]))
    return (bytes(packet),)


def decode_response_wave(context, requests, packets):
    requests = tuple(requests)
    reader, codec, round_id, count = _open(_one_packet(packets), 2)
    if count != len(requests):
        raise ValueError('response count mismatch')
    result = []
    for rid, request in enumerate(requests):
        if request.round_id != round_id or request.region_id != rid:
            raise ValueError('response request identity mismatch')
        if codec == 'reference':
            local = _Reader(reader.take(reader.unpack('<I')[0]))
            version, wr, wi, size = local.unpack('<IIII')
            if version != 1 or wr != round_id or wi != rid or size > local.remaining//20:
                raise ValueError('invalid reference response header')
        else:
            local = reader
            wi, size = local.varint(), local.varint()
            if wi != rid or size > local.remaining//9:
                raise ValueError('invalid compact response header')
        if size > request.quota:
            raise ValueError('too many proposals')
        proposals, ids = [], set()
        for _ in range(size):
            if codec == 'reference':
                pid, gain, nr, na = local.unpack('<IdII')
                if nr+na > len(request.prepared.problem.region):
                    raise ValueError('oversized change set')
                removed = local.unpack('<'+'I'*nr) if nr else ()
                added = local.unpack('<'+'I'*na) if na else ()
            else:
                pid = local.varint()
                gain = local.unpack('<d')[0]
                region = request.prepared.problem.region
                support = _read_mask(local, len(region))
                warm = request.prepared.warm_mask
                removed = tuple(region[i] for i in np.flatnonzero(support & warm))
                added = tuple(region[i] for i in np.flatnonzero(support & ~warm))
            if pid in ids:
                raise ValueError('duplicate proposal id')
            ids.add(pid)
            proposals.append(_proposal(context, request, pid, gain, removed, added))
        if codec == 'reference':
            local.finish()
        result.append(tuple(proposals))
    reader.finish()
    return tuple(result)


def encode_commit_packet(context, proposals, *, round_id, codec='reference'):
    proposals = tuple(proposals)
    removed = _ids(sorted(i for p in proposals for i in p.removed), context.num_candidates)
    added = _ids(sorted(i for p in proposals for i in p.added), context.num_candidates)
    if set(removed) & set(added):
        raise ValueError('overlapping commit changes')
    packet = bytearray(_envelope(3, codec, round_id, 1))
    if codec == 'reference':
        packet.extend(encode_commit(proposals, round_id=round_id))
    else:
        delta = _varint(len(removed))+_varint(len(added))+_delta_ids(removed)+_delta_ids(added)
        size = (context.num_candidates+7)//8
        masks = bytearray(2*size)
        for offset, ids in ((0, removed), (size, added)):
            for idx in ids:
                masks[offset+idx//8] |= 1 << (idx % 8)
        packet.append(0 if len(delta) <= len(masks) else 1)
        packet.extend(delta if len(delta) <= len(masks) else masks)
    return bytes(packet)


def decode_commit_packet(context, packet):
    reader, codec, round_id, count = _open(packet, 3)
    if count != 1:
        raise ValueError('invalid commit count')
    if codec == 'reference':
        wr, nr, na = reader.unpack('<III')
        if wr != round_id or nr+na > context.num_candidates:
            raise ValueError('invalid reference commit')
        removed = _ids(reader.unpack('<'+'I'*nr) if nr else (), context.num_candidates)
        added = _ids(reader.unpack('<'+'I'*na) if na else (), context.num_candidates)
    else:
        mode = reader.unpack('<B')[0]
        if mode == 0:
            nr, na = reader.varint(), reader.varint()
            removed = _read_delta_ids(reader, nr, context.num_candidates)
            added = _read_delta_ids(reader, na, context.num_candidates)
        elif mode == 1:
            removed = tuple(map(int, np.flatnonzero(_read_mask(reader, context.num_candidates))))
            added = tuple(map(int, np.flatnonzero(_read_mask(reader, context.num_candidates))))
        else:
            raise ValueError('invalid commit encoding mode')
    if set(removed) & set(added):
        raise ValueError('overlapping commit changes')
    reader.finish()
    return DecodedCommit(round_id, removed, added)


def response_wave_upper_bound(context, prepared, quotas, *, codec='reference'):
    prepared, quotas = tuple(prepared), tuple(_uint(q) for q in quotas)
    if codec not in _CODECS or len(prepared) != len(quotas):
        raise ValueError('invalid response bound arguments')
    total = 16
    for rid, (p, q) in enumerate(zip(prepared, quotas)):
        m = len(p.problem.region)
        total += (20+q*(20+4*m) if codec == 'reference' else
                  _vsize(rid)+_vsize(q)+q*(_vsize(max(q-1, 0))+8+(m+7)//8))
    return total


def commit_packet_upper_bound(context, prepared, *, codec='reference'):
    if codec not in _CODECS:
        raise ValueError('invalid codec')
    count = min(context.num_candidates, sum(len(p.problem.region) for p in prepared))
    if codec == 'reference':
        return 28+4*count
    delta = 2*_vsize(count)+count*_vsize(max(context.num_candidates-1, 0))
    return 17+min(delta, 2*((context.num_candidates+7)//8))


@dataclass(frozen=True)
class TransferRecord:
    phase: str
    round_id: int
    packet_lengths: tuple[int, ...]
    packet_hashes: tuple[str, ...]
    payload_bytes: int
    rate_mbps: float | None
    serialization_ms: float
    propagation_ms: float
    planned_wait_ms: float
    actual_wait_ms: float
    started_ms: float
    completed_ms: float


class LinkTransport:
    """A synchronous phase barrier over one ordered logical bottleneck.

    Bytes in a phase serialize consecutively, then propagation is charged once.
    Request and reply are separate sends, each with half an RTT by default.
    Propagation is not charged once per packet. No old transport sleep is added.
    Times in records are relative to origin, in milliseconds. This class performs
    actual waits but does not open a network connection or send network bytes.
    """
    def __init__(self, rate_mbps=math.inf, rtt_ms=0., clock=None, wait=None):
        self.rate_mbps = math.inf if rate_mbps is None else float(rate_mbps)
        if math.isnan(self.rate_mbps) or self.rate_mbps <= 0:
            raise ValueError('bandwidth must be positive or infinity')
        self.rtt_ms = _finite(rtt_ms, True)
        self.clock, self.wait = clock or perf_counter, wait or sleep
        self.origin = self.clock()
        self.records = []

    def serialization_ms(self, byte_count):
        count = operator.index(byte_count)
        if count < 0:
            raise ValueError('byte count must be nonnegative')
        return count*.008/self.rate_mbps

    estimate_serialization_ms = serialization_ms

    def send(self, packets, *, phase, round_id=-1, propagation_ms=None):
        if isinstance(packets, (bytes, bytearray, memoryview)):
            packets = (packets,)
        packets = tuple(packets)
        if any(not isinstance(p, (bytes, bytearray, memoryview)) for p in packets):
            raise ValueError('transport requires encoded byte packets')
        lengths = tuple(len(p) for p in packets)
        payload = sum(lengths)
        serial = self.serialization_ms(payload)
        propagation = self.rtt_ms/2 if propagation_ms is None else _finite(propagation_ms, True)
        if not packets:
            propagation = 0.
        planned = serial+propagation
        hashes = tuple(sha256(p).hexdigest() for p in packets)
        begin = self.clock()
        if planned > 0:
            self.wait(planned/1000.)
        end = self.clock()
        target = begin+planned/1000.
        while target-end > 1e-12:
            previous = end
            self.wait(target-end)
            end = self.clock()
            if end <= previous:
                raise ValueError('transport wait did not advance its clock')
        if end < begin:
            raise ValueError('transport clock moved backwards')
        record = TransferRecord(str(phase), operator.index(round_id), lengths, hashes, payload,
            None if math.isinf(self.rate_mbps) else self.rate_mbps, serial, propagation,
            planned, (end-begin)*1000., (begin-self.origin)*1000., (end-self.origin)*1000.)
        if packets:
            self.records.append(record)
        return record