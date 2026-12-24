"""Native runtime headers retain business identities without DTO reflection."""
from test_python_roles import run_python
from test_python_reducer_carriers import BOOT


def test_native_action_roundtrip_uses_headers_and_retains_opaque_encoder_values():
    run_python(BOOT + '''
from omni_flow.control_flow.sdk.graph import GroupKind
from omni_flow.control_flow.sdk.payload import ActivationRequest, BucketKey
from omni_flow.control_flow.sdk.protocol import canonical_serialize
import dataclasses
opaque = object()
key = BucketKey(source.request, source.target_node, source.group_id, 'occurrence')
action = ActivationRequest(source.request, 'activation', source.target_node,
    source.group_id, GroupKind.DIRECT, {'opaque': opaque}, source.path, (),
    bucket_key=key, metadata={'opaque': opaque})
assert type(action) is native.ActivationRequest
assert action.request is source.request
assert action.kind is GroupKind.DIRECT
assert not dataclasses.is_dataclass(action)
assert not hasattr(action, '__dict__')
assert hash(key) == hash(BucketKey(source.request, source.target_node, source.group_id, 'occurrence'))
assert b'omni_flow.control_flow.runtime.models.BucketKey' in canonical_serialize(key)
try: action.node_key = 'changed'
except AttributeError: pass
else: raise AssertionError('native action header mutable')
boundary = ObjectBoundary()
# No event contribution here: action control fields must never use dataclass reflection.
def forbidden(*args, **kwargs): raise AssertionError('runtime DTO reflected into Python')
old_asdict, old_fields = dataclasses.asdict, dataclasses.fields
dataclasses.asdict = dataclasses.fields = forbidden
try:
    decoded = decode_action(boundary, encode_action(boundary, action))
finally:
    dataclasses.asdict, dataclasses.fields = old_asdict, old_fields
assert decoded.bucket_key == key
assert decoded.payload['opaque'] is opaque
assert decoded.metadata['opaque'] is opaque
assert decoded.base_path == source.path
assert decoded == action
''')


def test_native_action_defaults_skipped_sources_and_business_cycle_collection():
    run_python(BOOT + '''
import gc, weakref
from omni_flow.control_flow.sdk.graph import GroupKind
from omni_flow.control_flow.sdk.payload import ActivationRequest, GroupSkipped
args = (source.request, 'activation', source.target_node, source.group_id,
        GroupKind.DIRECT, {}, source.path, ())
a = ActivationRequest(*args)
b = ActivationRequest(*args)
assert a.metadata == {} and a.metadata is not b.metadata
assert ActivationRequest(*args, metadata=None).metadata is None
skipped = GroupSkipped(source.request, source.target_node, source.group_id,
                       source.delivery_id, 'test', source_event=source)
assert skipped.source_events == (source,) and skipped.source_event is source
assert skipped.lease_ids == ()
class Payload(dict): pass
payload = Payload()
ref = weakref.ref(payload)
cycle = ActivationRequest(source.request, 'cycle', source.target_node, source.group_id,
                          GroupKind.DIRECT, payload, source.path, ())
payload['action'] = cycle
del payload, cycle
gc.collect()
assert ref() is None, 'opaque payload cycle retained by native action'
''')
