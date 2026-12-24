"""Test-only await and diagnostic views of actual native runtime owners.

No production path imports this module. These views expose native snapshots and
carriers; scheduling, ordering, leases, buckets and lifecycle stay in Rust.
"""
from __future__ import annotations
import asyncio
import weakref
from dataclasses import dataclass
from enum import Enum, IntEnum
from functools import cached_property
from typing import Any, Mapping, Generic, TypeVar
from dataclasses import field
from types import SimpleNamespace
from omni_flow.control_flow import native
from omni_flow.control_flow._native import GroupPlan, WorkLedgerInvariantError, WorkLedgerCapacityError
from omni_flow.control_flow.sdk.protocol import RequestKey, PathToken, TerminalStatus, ResultEnvelope, ResultKind, ActivationOutcome, make_lease_id
from omni_flow.control_flow.sdk.execution import ObjectBoundary
from omni_flow.control_flow.sdk.execution import GraphCallContext
from omni_flow.control_flow.sdk.payload import BucketKey
from omni_flow.control_flow.sdk.payload import encode_event, decode_event, encode_action, decode_action, encode_fields, decode_fields
from omni_flow.control_flow.tests.reducer_diagnostics import bounded, runtime_diagnostic, runtime_diagnostics_enabled, _drain

class Milestone(IntEnum):
    OBSERVED = 0
    CONTRIBUTION_COMMITTED = 1
    ACTIVATION_SETTLED = 2


class BucketState(str, Enum):
    COLLECTING = 'COLLECTING'
    READY = 'READY'
    ORDER_WAIT = 'ORDER_WAIT'
    RUNNING = 'RUNNING'
    IMPOSSIBLE = 'IMPOSSIBLE'
    DONE = 'DONE'


@dataclass(frozen=True)
class ContributionRecord:
    event: Any
    fields: Any
    arrival_index: int


class _IdleView:

    def __init__(self, owner):
        self.owner = owner

    def is_set(self):
        return self.owner.idle

class WorkLedger:

    def __init__(self, root_work_id, *, max_work_items=100000, max_records=100000):
        self._native = native().WorkLedger(root_work_id, max_work_items, max_records)
        self._idle_event = _IdleView(self)

    def _snapshot(self):
        return self._native.snapshot()

    @property
    def root_work_id(self):
        return self._snapshot()['root_work_id']

    @property
    def max_work_items(self):
        return self._snapshot()['max_work_items']

    @property
    def max_records(self):
        return self._snapshot()['max_records']

    @property
    def root_closed(self):
        return self._snapshot()['root_closed']

    @property
    def idle(self):
        return self._snapshot()['idle']

    @property
    def _opened(self):
        return set(self._snapshot()['opened'])

    @property
    def _closed(self):
        return set(self._snapshot()['closed'])

    @property
    def _pending(self):
        return set(self._snapshot()['pending'])

    @property
    def _unknown_closed(self):
        return set(self._snapshot()['unknown_closed'])

    @property
    def _records(self):
        return {key: (frozenset(opened), frozenset(closed)) for key, (opened, closed) in self._snapshot()['records'].items()}

    def apply(self, record_id, opened=(), closed=()):
        return self._native.apply(record_id, opened, closed)

    async def wait_idle(self):
        await self._native.wait_idle()

class ActivityLedger:

    def __init__(self):
        self._native = native().ActivityLedger()

    def _snapshot(self):
        return self._native.snapshot()

    @property
    def counts(self):
        return self._snapshot()['counts']

    @property
    def idle(self):
        return self._snapshot()['idle']

    @property
    def _idle_event(self):
        return _IdleView(self) if self._snapshot()['notified_once'] else None

    @property
    def terminal(self):
        value = self._snapshot()['terminal']
        return TerminalStatus(value) if value is not None else None

    def acquire(self, kind, count=1):
        self._native.acquire(kind, count)

    def release(self, kind, count=1):
        self._native.release(kind, count)

    def close_source(self):
        self._native.close_source()

    def fix_terminal(self, status):
        return TerminalStatus(self._native.fix_terminal(status.value))

    async def wait_idle(self):
        await self._native.wait_idle()

class ResultStream:

    def __init__(self, request):
        self.request = request
        self._native = native().ResultStream(request)
        self._boundary = ObjectBoundary()
        self._frames = {}

    def _frame(self, raw):
        identity = raw.result_id
        if identity not in self._frames:
            fields = raw.stream_fields()
            self._frames[identity] = ResultEnvelope(
                **{name: fields[name] for name in ('result_id', 'sequence', 'success', 'error')},
                request=self.request, kind=ResultKind(fields['kind']),
                terminal_status=TerminalStatus(fields['terminal_status']) if fields['terminal_status'] else None,
                data=decode_fields(self._boundary, self.request, fields['data']))
        return self._frames[identity]

    def _transition(self, action, **arguments):
        event = arguments.get('event')
        if event is not None:
            arguments['event'] = self._boundary._arena.encode_stream_result(event, encode_fields(self._boundary, self.request, event.data))
        if 'data' in arguments:
            arguments['data'] = encode_fields(self._boundary, self.request, arguments['data'])
        result = self._native.transition(action, arguments)
        return self._frame(result) if type(result) is native().ResultEnvelopeCarrier else result

    def _snapshot(self):
        return self._native.snapshot()

    @property
    def next_sequence(self):
        return self._snapshot()['next_sequence']

    @property
    def results(self):
        return tuple((self._frame(raw) for raw in self._snapshot()['results']))

    @property
    def finished(self):
        return self._snapshot()['finished']

    @property
    def state(self):
        return self._snapshot()['state']

    @property
    def has_error(self):
        return self._snapshot()['has_error']

    def emit(self, kind, data, *, error=None):
        return self._transition('emit', kind=kind.value, data=data, error=error)

    def accept(self, event, *, internal=False):
        return self._transition('accept', event=event, internal=internal)

    def begin_closing(self):
        return self._transition('begin_closing')

    def finish(self, status, *, error=None):
        return self._transition('finish', status=status.value, error=error)

    def reserve_finish(self, status, *, error=None):
        return self._transition('reserve_finish', status=status.value, error=error)

    def commit_finish(self, result):
        return self._transition('commit_finish', event=result)

    def commit_terminal_error(self, event):
        return self._transition('commit_terminal_error', event=event)

    async def wait_finished(self):
        await asyncio.wrap_future(self._native.wait())
        return self.results

    async def wait_for_change(self, index):
        await asyncio.wrap_future(self._native.wait(index))

@dataclass(frozen=True)
class GraphSettled:
    request: RequestKey
    terminal_status: TerminalStatus
    terminal_result: ResultEnvelope

    @property
    def system_finish(self):
        return self.terminal_result if self.terminal_result.kind is ResultKind.SYSTEM_FINISH else None

class GraphLifecycle:

    def __init__(self, request):
        self.request = request
        self.activity = ActivityLedger()
        self._native = native().GraphLifecycle(request)
        self._settled = None
        self._stream_view = None

    @cached_property
    def results(self):
        if self._stream_view is None:
            self._stream_view = ResultStream(self.request)
        return self._stream_view

    def _transition(self, action, **arguments):
        stream = vars(self).get('results') or self._stream_view
        if stream is None:
            stream = self._stream_view = ResultStream(self.request)
        if arguments.get('payload') is not None:
            arguments['payload'] = encode_fields(stream._boundary, self.request, arguments['payload'])
        result = self._native.transition(self.activity._native, stream._native, action, arguments)
        if isinstance(result, dict) and 'terminal_result' in result:
            if self._settled is None:
                self._settled = GraphSettled(self.request, TerminalStatus(result['terminal_status']), stream._frame(result['terminal_result']))
            return self._settled
        return result

    def fail(self, error, *, payload=None):
        return self._transition('fail', error=error, payload=payload)

    def cancel(self, reason):
        return self._transition('cancel', reason=reason)

    def close_source(self):
        self.activity.close_source()

    def fix_terminal(self):
        return TerminalStatus(self._transition('fix_terminal'))

    @property
    def terminal_error(self):
        return self._native.snapshot()['terminal_error']

    @property
    def terminal_error_payload(self):
        raw = self._native.snapshot()['terminal_error_payload']
        stream = vars(self).get('results') or self._stream_view
        return None if raw is None else decode_fields(stream._boundary, self.request, raw)

    async def wait_ready(self):
        await self.activity.wait_idle()

    async def freeze_settled(self):
        return self._transition('freeze_settled')

    async def wait_settled(self):
        await self.wait_ready()
        return self._transition('settle')


class GCScheduler:
    def __init__(self): self._native = native().GCScheduler()
    @classmethod
    def _from_native(cls, owner):
        scheduler=cls.__new__(cls)
        scheduler._native=owner
        return scheduler
    async def admit(self, session_id, gc_id):
        try:
            future = self._native.admit(session_id or '', gc_id)
            if future.done():
                return future.result()
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            self._native.finish(session_id or '', gc_id)
            raise
    async def on_gc_finished(self, session_id, gc_id): self._native.finish(session_id or '', gc_id)
    async def cancel(self, session_id, gc_id=None): return self._native.cancel(session_id or '', gc_id)
    async def prior_gc_ids(self, session_id, gc_id): return self._native.prior_gc_ids(session_id or '', gc_id)
    def gc_ids_for_session(self, session_id): return self._native.gc_ids_for_session(session_id or '')
    def queue_depth(self, session_id): return self._native.queue_depth(session_id or '')
    def head_of(self, session_id): return self._native.head_of(session_id or '')


T = TypeVar('T')


@dataclass(frozen=True)
class PendingDelivery(Generic[T]):
    delivery_id: str
    predecessor_delivery_id: str
    required: Milestone
    value: T
    arrival_index: int


class PredecessorLedger(Generic[T]):
    def __init__(self): self._native = native().PredecessorLedger()
    def milestone(self, delivery_id):
        value = self._native.milestone(delivery_id)
        return Milestone(value) if value is not None else None
    def admit(self, *, delivery_id, predecessor_delivery_id, required, value):
        return self._native.admit(delivery_id, predecessor_delivery_id, int(required), value)
    def mark(self, delivery_id, milestone): return self._native.mark(delivery_id, int(milestone))
    def settle_all(self, milestone=Milestone.ACTIVATION_SETTLED): return self._native.settle_all(int(milestone))
    def unresolved_predecessors(self): return set(self._native.unresolved_predecessors())
    def close(self): self._native.close()
    def discard(self, delivery_id): self._native.discard(delivery_id)
    def forget(self, delivery_ids): self._native.forget(tuple(delivery_ids))
    def pending_values(self, delivery_ids=None):
        return tuple(self._native.pending_values(None if delivery_ids is None else tuple(delivery_ids)))
    def has_pending(self, delivery_ids): return self._native.has_pending(tuple(delivery_ids))
    def __len__(self): return len(self._native)


@dataclass
class BarrierRecord:
    request: RequestKey
    node_key: str
    lane_id: str
    order_event_id: str
    expected_groups: set[str]
    delivery_ids: set[str] = field(default_factory=set)
    settled_groups: dict = field(default_factory=dict)
    activation_ids: set[str] = field(default_factory=set)

class OrderBarrier:

    def __init__(self):
        self._native = native().OrderBarrier()

    def register(self, *, request, node_key, lane_id, order_event_id, group_id, delivery_id, expected_groups=()):
        self._native.register(request, node_key, lane_id, order_event_id, group_id, delivery_id, list(expected_groups))

    def settle_group(self, *, request, node_key, lane_id, order_event_id, group_id, outcome, activation_id=None, reason=None):
        result = self._native.settle_group(request, node_key, lane_id, order_event_id, group_id, outcome.value, activation_id, reason)
        return (result['event'].decode() if result['event'] is not None else None, tuple(result['deliveries']))

    def discard_request(self, request):
        return self._native.discard_request(request)

    def __len__(self):
        return len(self._native)

    @property
    def _records(self):
        result = {}
        for item in self._native.snapshot():
            request = RequestKey(**item['request'])
            record = item['record']
            key = (item['node_key'], item['lane_id'], item['order_event_id'])
            result.setdefault(request, {})[key] = BarrierRecord(request, *key, set(record['expected_groups']), set(record['delivery_ids']), {name: ActivationOutcome(value) for name, value in record['settled_groups'].items()}, set(record['activation_ids']))
        return result

    @_records.setter
    def _records(self, value):
        if value != self._records:
            raise ValueError('native order records are a diagnostic view')


class LeaseState(str, Enum):
    OPEN = 'OPEN'
    SEALED = 'SEALED'
    RESOLVED = 'RESOLVED'

@dataclass
class LeaseRecord:
    lease_id: str
    request: object | None = None
    scope_id: str | None = None
    occurrence_key: str | None = None
    slot_id: str | None = None
    children: set = field(default_factory=set)
    parents: set = field(default_factory=set)
    seal: object | None = None
    state: LeaseState = LeaseState.OPEN
    root_key: tuple | None = None

class _LeaseRecordView(LeaseRecord):

    def __init__(self, owner, lease_id):
        self._owner, self.lease_id = (owner, lease_id)

    def __getattribute__(self, name):
        if name in LeaseRecord.__dataclass_fields__ and name != 'lease_id':
            return self.__getattr__(name)
        return object.__getattribute__(self, name)

    def __getattr__(self, name):
        value = self._owner._native.record(self.lease_id)[name]
        if name == 'state':
            return LeaseState(value)
        if name in ('children', 'parents'):
            return set(value)
        if name == 'request' and value is not None:
            return RequestKey(**value)
        if name == 'seal' and value is not None:
            return value.decode()
        if name == 'root_key' and value is not None:
            return (RequestKey(**value[0]), *value[1:])
        return value

class LeaseRegistry:

    def __init__(self):
        self._native = native().LeaseRegistry()

    def record(self, lease_id):
        self._native.record(lease_id)
        return _LeaseRecordView(self, lease_id)

    def seal(self, event):
        return tuple(self._native.seal(native().protocol_reducer_event(event)))

    def state(self, lease_id):
        return LeaseState(self._native.state(lease_id))

    def is_resolved(self, lease_id):
        return self._native.is_resolved(lease_id)

    def scope_slot_resolved(self, scope_id, occurrence_key, slot_id, request=None):
        return self._native.scope_slot_resolved(scope_id, occurrence_key, slot_id, request)

    def unresolved(self):
        return tuple(self._native.unresolved())

    def discard_request(self, request):
        return self._native.discard_request(request)

    def __len__(self):
        return len(self._native)


def _core_event(boundary, event):
    return encode_event(boundary, event)

def _key(raw):
    return BucketKey(**{**raw, 'request': RequestKey(**raw['request'])})

class DirectGroup:

    def __init__(self, plan):
        self.plan = plan
        native().validate_direct_group(plan)

    def accept(self, event):
        boundary = ObjectBoundary()
        return decode_action(boundary, native().direct_group_accept(self.plan, encode_event(boundary, event)))

class _ContributionView:

    def __init__(self, bucket):
        self._registry, self._key, self._pin = (bucket._registry, bucket.key, bucket._pin)

    def _payload_boundary(self):
        detached = self._pin.boundary()
        if detached is None:
            return self._registry._boundary
        if not hasattr(self, '_detached_boundary'):
            self._detached_boundary = ObjectBoundary.__new__(ObjectBoundary)
            self._detached_boundary._arena = detached
        return self._detached_boundary

    def records(self, slot_id=None):
        detached = self._pin.snapshot()
        records = detached.get('records', []) if detached is not None else self._registry._call('bucket_records', key=self._key, slot=slot_id)
        if records is None:
            records = []
        boundary = self._payload_boundary()
        return tuple((ContributionRecord(decode_event(boundary, record['event'], 'data_event'), decode_fields(boundary, self._key.request, record['fields']), record['arrival_index']) for record in records if slot_id is None or record['event'].slot_id == slot_id))

    def fields(self):
        if self._pin.metadata() is not None:
            return {field for record in self.records() for field in record.fields}
        fields = self._registry._call('bucket_fields', key=self._key)
        return set(fields) if fields is not None else {field for record in self.records() for field in record.fields}

    def merged(self, records=None):
        boundary = self._payload_boundary()
        if records is None:
            detached = self._pin.snapshot()
            if detached is not None:
                merged = native().merge_contribution_records(detached.get('records', []))
                return decode_fields(boundary, self._key.request, merged)
            value = self._registry._call('bucket_merged', key=self._key)
            if value is not None:
                return decode_fields(boundary, self._key.request, value)
        chosen = self.records() if records is None else tuple(records)
        raw = [dict(event=_core_event(boundary, record.event), fields=encode_fields(boundary, record.event.request, record.fields), arrival_index=record.arrival_index) for record in chosen]
        merged = native().merge_contribution_records(raw)
        return decode_fields(boundary, self._key.request, merged)

    def __len__(self):
        detached = self._pin.metadata()
        if detached is not None:
            return detached['record_count']
        count = self._registry._call('bucket_record_count', key=self._key)
        return count if count is not None else 0

class PrefixBucket:

    def __init__(self, key, plan, occurrence_prefix, store=None, state=BucketState.COLLECTING, order_lane_id=None, order_event_id=None, predecessor_delivery_id=None):
        registry = PrefixBucketRegistry()
        self._registry, self.key = (registry, key)
        self._last = registry._native.create_prefix(key, plan, occurrence_prefix)
        self._pin = registry._pin(self.key, self._last)
        self._store = _ContributionView(self)
        if store is not None:
            for record in store.records():
                self.append(record.event)
        registry._call('bucket_configure_order', key=key, order_lane_id=order_lane_id, order_event_id=order_event_id, predecessor_delivery_id=predecessor_delivery_id)
        if state is not BucketState.COLLECTING:
            self.state = state

    @classmethod
    def _view(cls, registry, raw):
        value = registry._views.get(_key(raw['key']))
        if value is None:
            value = cls.__new__(cls)
            value._registry, value.key = (registry, _key(raw['key']))
            value._pin = registry._pin(value.key, raw)
            value._store = _ContributionView(value)
            registry._views[value.key] = value
        value._last = {**getattr(value, '_last', {}), **raw}
        return value

    def _snapshot(self):
        detached = self._pin.snapshot()
        if detached is not None:
            self._last = detached
            return self._last
        raw = self._registry._call('bucket_snapshot', key=self.key)
        if raw is None:
            return self._last
        if 'plan' in raw:
            self._last = raw
        else:
            self._last = {**self._last, **raw}
        return self._last

    def _metadata(self):
        detached = self._pin.metadata()
        if detached is not None:
            self._last = {**self._last, **detached}
            return self._last
        raw = self._registry._call('bucket_metadata', key=self.key)
        if raw is not None:
            self._last = {**self._last, **raw}
        return self._last

    def _payload_boundary(self):
        detached = self._pin.boundary()
        if detached is None:
            return self._registry._boundary
        if not hasattr(self, '_detached_boundary'):
            self._detached_boundary = ObjectBoundary.__new__(ObjectBoundary)
            self._detached_boundary._arena = detached
        return self._detached_boundary

    @property
    def plan(self):
        return GroupPlan.from_wire(self._metadata()['plan'])

    @property
    def occurrence_prefix(self):
        return tuple((PathToken(**token) for token in self._metadata()['occurrence_prefix']))

    @property
    def store(self):
        return self._store

    @property
    def scope_id(self):
        return self._metadata()['scope_id']

    @property
    def state(self):
        return BucketState(self._metadata()['state'])

    @state.setter
    def state(self, value):
        self._registry._call('bucket_state', key=self.key, state=value.value)

    @property
    def order_lane_id(self):
        return self._metadata()['order_lane_id']

    @property
    def order_event_id(self):
        return self._metadata()['order_event_id']

    @property
    def predecessor_delivery_id(self):
        return self._metadata()['predecessor_delivery_id']

    def append(self, event):
        self._registry._call('bucket_append', key=self.key, event=encode_event(self._registry._boundary, event))

    def _observe_logical_order(self, event):
        self._registry._call('bucket_observe_order', key=self.key, event=encode_event(self._registry._boundary, event))

    def all_slots_closed(self, leases):
        return self._registry._call('bucket_slots_closed', key=self.key, leases=leases)

    def finalize(self, leases):
        value = self._registry._call('bucket_finalize', key=self.key, leases=leases)
        return decode_action(self._registry._boundary, value) if value is not None else None

class PrefixBucketRegistry:

    def __init__(self, node_owner=None):
        self._owner = node_owner
        self._native = native().RuntimeBuckets() if node_owner is None else None
        self._boundary = ObjectBoundary() if node_owner is None else node_owner._boundary
        self._views = weakref.WeakValueDictionary()

    def _pin(self, key, initial):
        key_value, initial_value = (key, initial)
        if self._owner is None:
            return self._native.pin_prefix(key_value, initial_value, self._boundary._arena)
        return native().runtime_pin_prefix(self._owner._native, key_value, initial_value, self._boundary._arena)

    def _call(self, operation, *, leases=None, request=None, **args):
        raw = args
        if self._owner is None:
            result = self._native.call('prefix', operation, raw, leases._native if leases is not None else None, request)
        else:
            result = native().runtime_bucket_call(self._owner._native, 'prefix', operation, raw, leases._native if leases is not None else None, request)
        return result

    def _details(self):
        return self._call('snapshot')

    @property
    def buckets(self):
        return {_key(raw['key']): PrefixBucket._view(self, raw) for raw in self._details()['buckets']}

    @property
    def _buckets(self):
        return self.buckets

    @_buckets.setter
    def _buckets(self, value):
        if value != self.buckets:
            raise ValueError('bucket diagnostic replacement changes native state')

    @property
    def _requests(self):
        current = self.buckets
        return {RequestKey(**request): {_key(key): current[_key(key)] if state is not None else None for key, state in keys} for request, keys in self._details()['requests']}

    @_requests.setter
    def _requests(self, value):
        if value != self._requests:
            raise ValueError('request diagnostic replacement changes native state')

    @property
    def _collecting(self):
        current = self.buckets
        return {RequestKey(**request): {_key(key): current[_key(key)] for key in keys} for request, keys in self._details()['collecting']}

    def key_for(self, plan, event):
        key, path = native().prefix_key_for_sdk(plan, encode_event(self._boundary, event))
        return (_key(key), tuple((PathToken(**token) for token in path)))

    def accept(self, plan, event, *, resolved_key=None):
        raw = self._call('accept', plan=plan, event=encode_event(self._boundary, event), resolved_key=[resolved_key[0], resolved_key[1]] if resolved_key else None)
        return PrefixBucket._view(self, raw)

    def observe_settlement(self, plan, event):
        return PrefixBucket._view(self, self._call('observe_settlement', plan=plan, event=encode_event(self._boundary, event)))

    def finalize_ready(self, leases, request=None):
        return tuple((decode_action(self._boundary, raw) for raw in self._call('finalize_ready', leases=leases, request=request if request is not None else None)))

    def drain_impossible(self):
        return tuple((PrefixBucket._view(self, raw) for raw in self._call('drain_impossible')))

    def mark_running(self, key):
        self._call('mark_running', key=key)

    def mark_done(self, key):
        self._call('mark_done', key=key)

    def state(self, key):
        return BucketState(self._call('state', key=key))

    def has_request(self, request):
        return self._call('has_request', request=request)

    def discard_request(self, request):
        self._call('discard_request', request=request)
        if self._owner is None:
            self._boundary.retire_request(request)

    def enable_native_trace(self, enabled=True):
        self._call('trace', enabled=enabled)

    def native_trace(self):
        raw = self._details()
        return {'match_count': raw['match_count'], 'scans': tuple(((RequestKey(**request) if request is not None else None, tuple((_key(key) for key in keys))) for request, keys in raw['scan_trace']))}

@dataclass
class ABCEntry:
    event: object
    facet_id: str
    fields: object
    arrival_index: int

def _decode_dynamic_threshold(value):
    return native().decode_dynamic_threshold(value)

class ABCBucketRegistry:

    def __init__(self, node_owner=None):
        self._owner = node_owner
        self._native = native().RuntimeBuckets() if node_owner is None else None
        self._boundary = ObjectBoundary() if node_owner is None else node_owner._boundary

    def _call(self, operation, *, request=None, **args):
        raw = args
        return self._native.call('abc', operation, raw, None, request) if self._owner is None else native().runtime_bucket_call(self._owner._native, 'abc', operation, raw, None, request)

    @property
    def _buckets(self):
        return {RequestKey(**request): dict(entries) for request, entries in self._call('snapshot')['buckets']}

    @_buckets.setter
    def _buckets(self, value):
        if value != self._buckets:
            raise ValueError('ABC diagnostic replacement changes native state')

    def accept(self, plan, event):
        raw = self._call('accept', plan=plan, event=encode_event(self._boundary, event))
        return decode_action(self._boundary, raw) if raw is not None else None

    def fired(self, request, node):
        return self._call('fired', request=request, node=node)

    def discard_request(self, request):
        self._call('discard_request', request=request)
        if self._owner is None:
            self._boundary.retire_request(request)

class ABCBucket:
    """Independent native ABC bucket with diagnostic SDK field views."""

    def __init__(self, request, plan, thresholds, dynamic_sources, static_counts, dynamic_values=None, entries=None, selected=None, selected_event_ids=None, selection_cursors=None, frozen_fields=None, fired=False):
        self._boundary = ObjectBoundary()
        self.request = request
        original = list(entries or ())
        indexes = {}
        all_entries = list(original)
        for items in (selected or {}).values():
            for entry in items:
                if not any((entry is candidate for candidate in all_entries)):
                    all_entries.append(entry)
        for index, entry in enumerate(all_entries):
            indexes[id(entry)] = index
        encoded = [dict(event=_core_event(self._boundary, entry.event), facet_id=entry.facet_id, fields=encode_fields(self._boundary, request, entry.fields), arrival_index=entry.arrival_index) for entry in all_entries]
        self._native = native().ABCBucket(request, plan, dict(thresholds=thresholds, dynamic_sources=dynamic_sources, static_counts=static_counts, dynamic_values=dynamic_values or {}, entries=encoded, selected={key: [indexes[id(entry)] for entry in items] for key, items in (selected or {}).items()}, selected_event_ids={key: sorted(items) for key, items in (selected_event_ids or {}).items()}, selection_cursors=selection_cursors or {}, frozen_fields=sorted(frozen_fields or ()), fired=fired))

    def _snapshot(self):
        return self._native.snapshot()

    @property
    def plan(self):
        return GroupPlan.from_wire(self._snapshot()['plan'])

    def _entry(self, raw):
        event = decode_event(self._boundary, raw['event'], 'data_event')
        return ABCEntry(event, raw['facet_id'], decode_fields(self._boundary, event.request, raw['fields']), raw['arrival_index'])

    def __getattr__(self, name):
        raw = self._snapshot()
        if name == 'entries':
            return [self._entry(item) for item in raw[name]]
        if name == 'selected':
            return {key: [self._entry(item) for item in items] for key, items in raw[name].items()}
        if name == 'frozen_fields':
            return set(raw[name])
        if name == 'selected_event_ids':
            return {key: set(items) for key, items in raw[name].items()}
        if name == 'dynamic_sources':
            return {key: tuple(items) for key, items in raw[name].items()}
        if name in raw:
            return raw[name]
        raise AttributeError(name)

    def _learn_dynamic(self, fields):
        self._native.learn_dynamic(encode_fields(self._boundary, self.request, fields))

    def _refresh_selected(self):
        self._native.refresh_selected()

    def accept(self, event, arrival_index):
        raw = self._native.accept(encode_event(self._boundary, event), arrival_index)
        return decode_action(self._boundary, raw) if raw is not None else None

    def try_fire(self):
        raw = self._native.try_fire()
        return decode_action(self._boundary, raw) if raw is not None else None
__all__ = ['DirectGroup', 'PrefixBucket', 'PrefixBucketRegistry', 'ABCBucket', 'ABCBucketRegistry', 'ABCEntry']



class ContributionStore:

    def __init__(self):
        self._native = native().ContributionStore()
        self._boundary = ObjectBoundary()

    def _record(self, raw):
        event = decode_event(self._boundary, raw['event'], 'data_event')
        return ContributionRecord(event, decode_fields(self._boundary, event.request, raw['fields']), raw['arrival_index'])

    def append(self, slot_id, event, fields):
        raw = self._native.append(slot_id, encode_event(self._boundary, event), encode_fields(self._boundary, event.request, fields))
        return self._record(raw) if raw is not None else None

    def records(self, slot_id=None):
        return tuple((self._record(raw) for raw in self._native.records(slot_id)))

    def fields(self):
        return set(self._native.fields())

    def merged(self, records=None):
        values = self.records() if records is None else tuple(records)
        if not values:
            return {}
        raw = None if records is None else [{'event': _core_event(self._boundary, record.event), 'fields': encode_fields(self._boundary, record.event.request, record.fields), 'arrival_index': record.arrival_index} for record in values]
        return decode_fields(self._boundary, values[0].event.request, self._native.merged(raw))

    def clear(self):
        self._native.clear()
        self._boundary = ObjectBoundary()

    def __len__(self):
        return len(self._native)


class _NativeCount:

    def __init__(self, owner, name):
        self.owner, self.name = (owner, name)

    def __len__(self):
        return self.owner._details()[self.name]

class _NodeLeases:
    """Inspection of the shared reducer's actual causal lease indexes."""

    def __init__(self, owner):
        self.owner = owner

    def _snapshot(self):
        return self.owner._details()['leases']

    @property
    def _records(self):

        def record(raw):
            values = dict(raw)
            values['request'] = RequestKey(**raw['request']) if raw['request'] else None
            values['state'] = LeaseState(raw['state'])
            values['children'], values['parents'] = (set(raw['children']), set(raw['parents']))
            values['root_key'] = (RequestKey(**raw['root_key'][0]), *raw['root_key'][1:]) if raw['root_key'] else None
            values['seal'] = raw['seal'].decode() if raw['seal'] else None
            return LeaseRecord(**values)
        return {identity: record(raw) for identity, raw in self._snapshot()['records'].items()}

    @property
    def _request_ids(self):
        return {RequestKey(**request): set(identities) for request, identities in self._snapshot()['request_ids']}

    def _root_index(self, name):
        return {(RequestKey(**key[0]), *key[1:]): value for key, value in self._snapshot()[name]}

    @property
    def _roots(self):
        return self._root_index('roots')

    @property
    def _root_ids(self):
        return self._root_index('root_ids')

class _LedgerView:

    def __init__(self, owner, name):
        self.owner, self.name = (owner, name)

    def _snapshot(self):
        return self.owner._details()[self.name]

    def __len__(self):
        return len(self._snapshot()['pending'])

    def milestone(self, delivery):
        value = self._snapshot()['milestones'].get(delivery)
        return Milestone(value) if value is not None else None

    def _value(self, raw):
        return decode_action(self.owner._boundary, raw) if self.name == 'activation_gates' else decode_event(self.owner._boundary, raw)

    def pending_values(self, delivery_ids=None):
        pending = self._snapshot()['pending']
        if delivery_ids is not None:
            by_id = {entry['delivery_id']: entry for entry in pending}
            pending = [by_id[identity] for identity in delivery_ids if identity in by_id]
        return tuple((self._value(entry['value']) for entry in pending))

    @property
    def _pending(self):
        return {entry['delivery_id']: PendingDelivery(**{**entry, 'required': Milestone(entry['required']), 'value': self._value(entry['value'])}) for entry in self._snapshot()['pending']}

    @_pending.setter
    def _pending(self, value):
        if value != self._pending:
            raise ValueError('pending diagnostic replacement changes native state')

    @property
    def _by_predecessor(self):
        return self._snapshot()['by_predecessor']

class _RequestStateView:

    def __init__(self, owner, request):
        self.owner, self.request = (owner, request)

    def __eq__(self, other):
        return isinstance(other, _RequestStateView) and self.owner is other.owner and (self.request == other.request)

    def __getattr__(self, name):
        entry = next((entry for entry in self.owner._details()['requests'] if RequestKey(**entry['request']) == self.request))
        value = entry[name]
        if name in ('deliveries', 'activations'):
            return set(value)
        if name == 'settled_orders':
            return None if value is None else {(self.request, *key) for key in value}
        if name == 'order_deliveries':
            return {(self.request, *key): set(ids) for key, ids in value}
        return value

class NodeRuntime:

    @classmethod
    def _from_shared(cls, plan, node_key, owner, boundary):
        runtime = cls.__new__(cls)
        runtime.plan, runtime.node_key, runtime._native = (plan, node_key, owner)
        runtime._boundary, runtime._owner_loop = (boundary, None)
        runtime.prefix_buckets = PrefixBucketRegistry(runtime)
        runtime.abc_buckets = ABCBucketRegistry(runtime)
        runtime.leases = _NodeLeases(runtime)
        runtime.order_barrier = _NativeCount(runtime, 'order_count')
        runtime.predecessors = _LedgerView(runtime, 'predecessors')
        runtime.activation_gates = _LedgerView(runtime, 'activation_gates')
        return runtime

    def __init__(self, plan, node_key=None):
        self.plan, self.node_key = (plan, node_key)
        self._native = native().NodeRuntime(plan, node_key)
        self._boundary = ObjectBoundary()
        self._owner_loop = None
        self.prefix_buckets = PrefixBucketRegistry(self)
        self.abc_buckets = ABCBucketRegistry(self)
        self.leases = _NodeLeases(self)
        self.order_barrier = _NativeCount(self, 'order_count')
        self.predecessors = _LedgerView(self, 'predecessors')
        self.activation_gates = _LedgerView(self, 'activation_gates')

    def _details(self):
        return self._native.diagnostic_state()

    @property
    def _running(self):
        return {key: decode_action(self._boundary, value) for key, value in self._details()['running'].items()}

    @_running.setter
    def _running(self, value):
        if value != self._running:
            raise ValueError('running diagnostic replacement changes native state')

    @property
    def _requests(self):
        return {RequestKey(**item['request']): _RequestStateView(self, RequestKey(**item['request'])) for item in self._details()['requests']}

    @_requests.setter
    def _requests(self, value):
        if value != self._requests:
            raise ValueError('request diagnostic replacement changes native state')

    @property
    def _delivery_requests(self):
        return {key: RequestKey(**value) for key, value in self._details()['delivery_requests'].items()}

    @_delivery_requests.setter
    def _delivery_requests(self, value):
        if value != self._delivery_requests:
            raise ValueError('delivery diagnostic replacement changes native state')

    @property
    def _fenced(self):
        return {RequestKey(**key): (ActivationOutcome(value[0]), value[1]) for key, value in self._details()['fenced']}

    def _emit_or_gate(self, action):
        try:
            return list(self._actions(self._native.emit_or_gate(encode_action(self._boundary, action))))
        finally:
            _drain(self._native)

    async def start(self):
        if self._owner_loop is None:
            self._owner_loop = asyncio.get_running_loop()

    async def _owner(self):
        await self.start()
        if self._native.closed:
            raise RuntimeError('NodeRuntime is closed')
        if asyncio.get_running_loop() is not self._owner_loop:
            raise RuntimeError('use submit_threadsafe from a non-owner event loop')

    def _actions(self, raw):
        return tuple((decode_action(self._boundary, value) for value in raw))

    async def handle(self, event):
        await self._owner()
        try:
            return self._actions(self._native.handle(encode_event(self._boundary, event)))
        finally:
            _drain(self._native)

    async def complete_activation(self, activation_id, outcome=ActivationOutcome.DONE, reason=None, expected_request=None):
        await self._owner()
        try:
            return self._actions(self._native.complete_activation(activation_id, outcome.value, reason, expected_request))
        finally:
            _drain(self._native)

    async def discard_request(self, request):
        await self._owner()
        self._native.discard_request(request)
        self._boundary.retire_request(request)

    async def release_request_tombstone(self, request):
        await self._owner()
        self._native.release_request_tombstone(request)

    async def fence_request(self, request, outcome=ActivationOutcome.CANCELLED, reason=None):
        await self._owner()
        self._native.fence_request(request, outcome.value, reason)

    def submit_threadsafe(self, event):
        if self._owner_loop is None:
            raise RuntimeError('NodeRuntime.start() has not been called')
        return asyncio.run_coroutine_threadsafe(self.handle(event), self._owner_loop)

    async def close(self):
        if self._owner_loop is not None:
            await self._owner()
            self._native.close()
            self._boundary._arena.retire_all()

    async def close_threadsafe(self):
        owner = self._owner_loop
        if owner is None or asyncio.get_running_loop() is owner:
            await self.close()
        elif owner.is_closed() or not owner.is_running():
            self._native.close()
            self._boundary._arena.retire_all()
        else:
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self.close(), owner))

    @property
    def running_activations(self):
        return self._actions(self._native.running_activations())

    def retains_request_data(self, request):
        return self._native.retains_request_data(request)

    def snapshot(self):
        return self._native.snapshot()


class NodeExecutionCoordinator:
    def __init__(self, context, node_key, runtime):
        self.node_key, self.runtime = node_key, runtime
        if isinstance(context, GraphCallContext):
            self._context_ref, self._native = weakref.ref(context), context._native
            self._boundary = context.engine.boundary
        else:
            self._context_ref, self._native = lambda: context, None
    @property
    def context(self):
        context = self._context_ref()
        if context is None: raise RuntimeError('Python context view was released')
        return context

    async def receive(self, event):
        if self._native is not None:
            from omni_flow.control_flow.sdk.payload import encode_event
            return self._native.receive(encode_event(self._boundary, event), self.node_key)
        actions = await self.runtime.handle(event)
        return await self._run_actions(actions)

    async def complete(self, activation_id, outcome=ActivationOutcome.DONE, reason=None):
        if self._native is not None:
            return self._native.complete(self.node_key, activation_id, outcome.value, reason)
        # An explicitly injected SDK reducer is a business boundary, never a
        # replacement executor. It receives the same request guard.
        actions = await self.runtime.complete_activation(activation_id, outcome, reason,
                                                         expected_request=self.context.request)
        return await self._run_actions(actions)

    async def _run_actions(self, actions):
        if actions:
            raise TypeError('SDK reducer actions require a native graph-call context')

    async def fence(self, outcome, reason):
        await self.runtime.fence_request(self.context.request, outcome, reason)


_RUNTIME_VIEWS = weakref.WeakKeyDictionary()


def coordinators(context):
    """Explicit diagnostics retain the native per-engine runtime sharing."""
    engine = context.engine
    views = _RUNTIME_VIEWS.setdefault(engine, {})
    result = {}
    for node in context._native.coordinator_nodes():
        runtime = views.get(node)
        if runtime is None:
            runtime = views[node] = NodeRuntime._from_shared(
                engine.plan, node, context._native.coordinator_runtime(node), engine.boundary)
        result[node] = NodeExecutionCoordinator(context, node, runtime)
    return result


def runtime_pool(engine):
    owners = engine._native.contexts()
    for owner in owners:
        coordinators(engine._context_view(owner))
    contexts = [set(context.coordinator_nodes()) for context in owners]
    # Native engine retains its fixed node owners after close; each owner marks
    # itself closed. A closed owner is no longer an available pooled runtime.
    return {node: SimpleNamespace(runtime=runtime, users=sum(node in nodes for nodes in contexts))
            for node, runtime in _RUNTIME_VIEWS.get(engine, {}).items() if not runtime._native.closed}


def scheduler(engine):
    return GCScheduler._from_native(engine.gc_scheduler)


@dataclass(frozen=True)
class OrderMembership:
    """Explicit logical order fact propagated from an anchor occurrence."""
    scope_id: str
    slot_id: str
    sink_node: str
    target_slice: tuple[str, ...]
    lane_id: str
    order_event_id: str
    predecessor_order_event_id: str | None
    expected_groups: tuple[str, ...]

    def to_wire(self) -> dict[str, Any]:
        return {'scope_id': self.scope_id, 'slot_id': self.slot_id, 'sink_node': self.sink_node, 'target_slice': list(self.target_slice), 'lane_id': self.lane_id, 'order_event_id': self.order_event_id, 'predecessor_order_event_id': self.predecessor_order_event_id, 'expected_groups': list(self.expected_groups)}

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> 'OrderMembership':
        predecessor = value.get('predecessor_order_event_id')
        return cls(scope_id=str(value['scope_id']), slot_id=str(value['slot_id']), sink_node=str(value['sink_node']), target_slice=tuple((str(item) for item in value['target_slice'])), lane_id=str(value['lane_id']), order_event_id=str(value['order_event_id']), predecessor_order_event_id=None if predecessor is None else str(predecessor), expected_groups=tuple((str(item) for item in value['expected_groups'])))



from omni_flow.control_flow.tests.context_diagnostics import context_diagnostics
