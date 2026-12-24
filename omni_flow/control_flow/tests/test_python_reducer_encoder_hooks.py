"""Actual reducer encoder hooks keep their historical caller and phase order.

The indexed SDK codec encoded event fields before dataclass replacement, and
encoded action payload before its header snapshot, contributions, bucket and
metadata. These cases exercise those boundaries with the real native arena.
"""
import pytest

from test_python_roles import run_python
from test_python_reducer_carriers import BOOT


@pytest.mark.parametrize('override', ['subclass', 'instance'])
def test_event_encoder_hooks_observe_each_business_field_and_original_request(override):
    run_python(BOOT + f'override = {override!r}\n' + '''
opaque = object()
source = replace(source, payload={'payload': opaque}, user_meta={'user_meta': opaque})
result_id = make_result(request=source.request, sequence=1,
                        kind=ResultKind.WAIT, data={}).result_id
result = ResultEnvelope(source.request, result_id, 1, ResultKind.WAIT,
                        data={'data': opaque})
calls = []
failure = ValueError('actual event encoder failed')
failed_field = None
def encode(self, request, value):
    assert request is source.request and threading.get_ident() == owner
    field = next(iter(value))
    calls.append(field)
    if field == failed_field:
        raise failure
    return ObjectBoundary.encode(self, request, value)
if override == 'subclass':
    class CustomBoundary(ObjectBoundary):
        encode = encode
    custom = CustomBoundary()
else:
    custom = ObjectBoundary()
    custom.encode = lambda request, value: encode(custom, request, value)
data_carrier = encode_event(custom, source)
result_carrier = encode_event(custom, result)
assert calls == ['payload', 'user_meta', 'data'], calls
assert type(data_carrier) is native.NativeReducerEvent
assert type(result_carrier) is native.ResultEnvelopeCarrier
plain = ObjectBoundary(); plain._arena = custom._arena
assert decode_event(plain, data_carrier).payload['payload'] is opaque
assert decode_event(plain, data_carrier).user_meta['user_meta'] is opaque
assert decode_event(plain, result_carrier).data['data'] is opaque
# A later encoder exception stops before constructing an encoded event and
# returns the same exception, including its original cause.
cause = RuntimeError('actual encoder cause')
failure.__cause__ = cause
failed_field = 'user_meta'
calls.clear()
try: encode_event(custom, source)
except ValueError as caught:
    assert caught is failure and caught.__cause__ is cause
else: raise AssertionError('event encoder failure was suppressed')
assert calls == ['payload', 'user_meta']
''')


def test_native_event_encoder_calls_real_fields_without_python_constructor():
    run_python(BOOT + '''
opaque = object()
source = replace(source, payload={'payload': opaque}, user_meta={'user_meta': opaque})
trace = []
original_class = events.DataEvent
def forbidden(*args, **kwargs): raise AssertionError('native encoder called Python constructor')
class CustomBoundary(ObjectBoundary):
    def encode(self, request, value):
        assert threading.get_ident() == owner
        trace.append(next(iter(value)))
        if value is source.payload:
            events.DataEvent = forbidden
        return super().encode(request, value)
custom = CustomBoundary()
try:
    carrier = encode_event(custom, source)
    assert trace == ['payload', 'user_meta'], trace
finally:
    events.DataEvent = original_class
plain = ObjectBoundary(); plain._arena = custom._arena
assert decode_event(plain, carrier).payload['payload'] is opaque
assert decode_event(plain, carrier).user_meta['user_meta'] is opaque
''')


@pytest.mark.parametrize('override', ['subclass', 'instance'])
def test_action_encoder_keeps_payload_header_contribution_bucket_metadata_order(override):
    run_python(BOOT + f'override = {override!r}\n' + '''
from omni_flow.control_flow.sdk.graph import GroupKind
from omni_flow.control_flow.sdk.payload import ActivationRequest, BucketKey
opaque = object()
source = replace(source, payload={'contribution': opaque}, user_meta={'user_meta': opaque})
trace = []
failure = ValueError('actual action encoder failed')
failed_field = None
bucket = BucketKey(source.request, source.target_node, source.group_id, 'occurrence')
action = ActivationRequest(source.request, 'encoder-activation', source.target_node,
    source.group_id, GroupKind.DIRECT, {'payload': opaque}, source.path, (source,),
    bucket_key=bucket, metadata={'metadata': opaque})
initial_node = action.node_key
def encode(self, request, value):
    assert request is source.request and threading.get_ident() == owner
    field = next(iter(value))
    trace.append(field)
    if field == 'contribution':
        # Headers now live in Rust and remain immutable during callbacks.
        try: object.__setattr__(action, 'node_key', 'mutated-during-contribution')
        except (AttributeError, TypeError): pass
        else: raise AssertionError('native action header became mutable')
    if field == failed_field:
        raise failure
    return ObjectBoundary.encode(self, request, value)
if override == 'subclass':
    class CustomBoundary(ObjectBoundary):
        encode = encode
    custom = CustomBoundary()
else:
    custom = ObjectBoundary()
    custom.encode = lambda request, value: encode(custom, request, value)
carrier = encode_action(custom, action)
assert trace == ['payload', 'contribution', 'user_meta', 'metadata'], trace
plain = ObjectBoundary(); plain._arena = custom._arena
decoded = decode_action(plain, carrier)
assert decoded.node_key == initial_node
assert decoded.payload['payload'] is opaque
assert decoded.contributing_events[0].payload['contribution'] is opaque
assert decoded.contributing_events[0].user_meta['user_meta'] is opaque
assert decoded.metadata['metadata'] is opaque
assert decoded.bucket_key == BucketKey(source.request, source.target_node, source.group_id, 'occurrence')
for field, expected in (
    ('payload', ['payload']),
    ('contribution', ['payload', 'contribution']),
    ('metadata', ['payload', 'contribution', 'user_meta', 'metadata']),
):
    assert action.node_key == initial_node
    trace.clear(); failed_field = field
    try: encode_action(custom, action)
    except ValueError as caught: assert caught is failure
    else: raise AssertionError('action encoder failure was suppressed')
    assert trace == expected, trace
''')


def test_grouped_action_calls_real_arena_encoder_and_keeps_boundary_facets_separate():
    run_python(BOOT + '''
from omni_flow.control_flow.sdk.graph import GroupKind
from omni_flow.control_flow.sdk.payload import ActivationRequest, GroupedInputs
opaque = object()
source = replace(source, payload={'contribution': opaque}, user_meta={'user_meta': opaque})
groups = GroupedInputs([{'group': [opaque]}], extras={'extra': opaque})
action = ActivationRequest(source.request, 'grouped-encoder-activation', source.target_node,
    source.group_id, GroupKind.ABC, groups, source.path, (source,), metadata={'metadata': opaque})
trace = []
original = native.PayloadBoundary.encode_grouped
def grouped(self, request, actual_groups, extras):
    assert self is custom._arena and request is source.request
    assert threading.get_ident() == owner
    assert actual_groups == list(groups) and extras is groups._extras
    trace.append('grouped')
    return original(self, request, actual_groups, extras)
class CustomBoundary(ObjectBoundary):
    def encode(self, request, value):
        assert request is source.request and threading.get_ident() == owner
        assert value is not groups and 'group' not in value and 'extra' not in value
        trace.append(next(iter(value)))
        return super().encode(request, value)
custom = CustomBoundary()
native.PayloadBoundary.encode_grouped = grouped
try:
    carrier = encode_action(custom, action)
    assert trace == ['grouped', 'contribution', 'user_meta', 'metadata'], trace
finally: native.PayloadBoundary.encode_grouped = original
plain = ObjectBoundary(); plain._arena = custom._arena
decoded = decode_action(plain, carrier)
assert isinstance(decoded.payload, GroupedInputs)
assert decoded.payload[0]['group'][0] is opaque
assert decoded.payload._extras['extra'] is opaque
assert decoded.metadata['metadata'] is opaque
''')


def test_trusted_encoded_fields_do_not_reread_original_business_mapping():
    run_python(BOOT + '''
from collections import UserDict
opaque = object()
class Once(UserDict):
    def __init__(self, values):
        super().__init__(values)
        self.calls = 0
    def items(self):
        assert threading.get_ident() == owner
        self.calls += 1
        if self.calls != 1:
            raise AssertionError('original business Mapping was read after encoding')
        return super().items()
payload = Once({'payload': opaque})
metadata = Once({'user_meta': opaque})
# Native construction validates the supplied mapping once. Reset the observer
# for the separate encoding phase; the encoder must not reread after encoding.
source = source.replace(payload=payload, user_meta=metadata)
assert payload.calls == metadata.calls == 1
payload.calls = metadata.calls = 0
carrier = encode_event(boundary, source)
assert payload.calls == metadata.calls == 1
decoded = decode_event(boundary, carrier)
assert decoded.payload['payload'] is opaque
assert decoded.user_meta['user_meta'] is opaque
assert payload.calls == metadata.calls == 1
''')
