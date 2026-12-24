"""Native payload adapters preserve ownership and deduplicate physical MM copies."""
from test_python_roles import BLOCK_OLD, run_python

BOOT = BLOCK_OLD + '''
from omni_flow.control_flow.sdk.protocol import event_from_wire
def materialize_wire(wire, plan):
    # Wire inspection is explicit; materialization owns a typed native event.
    carrier = native.protocol_reducer_event(event_from_wire(wire))
    return boundary.materialize(carrier, plan).encoded()
def materialize_inline_wire(wire, devices):
    carrier = native.protocol_reducer_event(event_from_wire(wire))
    return boundary.materialize_inline(carrier, devices).encoded()

import json, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from omni_flow.control_flow import _native as native
from omni_flow.data_flow.client.types import AllocationInfo
boundary = native.PayloadBoundary()
event = json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())['events'][0]
request = native.RequestKey(**event['request'])
plan = native.CompiledGraph({'interface_nodes': {'sink': {'role': 'worker', 'interface_name': 'sink', 'inputs_or': [[{'source': 'Placeholder(name="x")', 'local_name': 'x'}]]}}})
'''


def test_plain_json_inbound_preserves_event_without_loading_or_calling_sdk():
    run_python(BLOCK_OLD + '''
import importlib.abc, json, sys
from pathlib import Path
from omni_flow.control_flow import _native as native

from omni_flow.control_flow.sdk.protocol import event_from_wire
def materialize_wire(wire, plan):
    return boundary.materialize(native.protocol_reducer_event(event_from_wire(wire)), plan).encoded()
def materialize_inline_wire(wire, devices):
    return boundary.materialize_inline(native.protocol_reducer_event(event_from_wire(wire)), devices).encoded()

class BlockMaterializationSDK(importlib.abc.MetaPathFinder):

    def find_spec(self, fullname, path=None, target=None):
        if fullname in {'omni_flow.data_flow.client.types', 'omni_flow.data_flow.client.media'}:
            raise AssertionError('plain JSON tried to load a materialization SDK')
sys.meta_path.insert(0, BlockMaterializationSDK())

class Memory:

    def copy_output_to_input(self, *args, **kwargs):
        raise AssertionError('plain JSON tried to copy an MM resource')

class Media:

    def localize_media_tree(self, *args, **kwargs):
        raise AssertionError('plain JSON tried to acquire a media resource')
boundary = native.PayloadBoundary()
boundary.configure_memory(Memory())
try:
    boundary.configure_media(Media())
except TypeError as error:
    assert 'native_inbound_service' in str(error)
else:
    raise AssertionError('Python media runtime accepted without native capability')
plan = native.CompiledGraph({'interface_nodes': {'sink': {'role': 'worker', 'interface_name': 'sink', 'inputs_or': [[{'source': 'Placeholder(name="x")', 'local_name': 'x'}]]}}})
event = json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())['events'][0]
for payload in ({}, {'x': {'values': [None, True, 2 ** 128, 1.25, {'text': 'omniflow-media://ordinary-string'}]}}):
    event['payload'] = payload
    received = materialize_wire(event, plan)
    assert received == event, (received, event)
    assert materialize_inline_wire(event, {}) == event
assert 'omni_flow.data_flow.client.types' not in sys.modules
assert 'omni_flow.data_flow.client.media' not in sys.modules
''')


def test_native_payload_roundtrip_and_explicit_wire_adapters():
    run_python(BOOT + '''
value = object()

class Integer(int):
    pass
subclass = Integer(42)
assert boundary.decode(request, boundary.encode(request, subclass)) is subclass
encoded = boundary.encode(request, {'opaque': value, 'integer': 2 ** 128})
assert boundary.decode(request, encoded)['opaque'] is value
assert boundary.decode(request, encoded)['integer'] == 2 ** 128
reserved = {'__omni_transport_adapter_v1__': 'business'}
assert boundary.decode(request, boundary.encode(request, reserved)) is reserved
meta = AllocationInfo([2, 3], 'float32', 'cpu', source={'name': 'fixture', 'endpoint': 'local', 'epoch': 1})
event['payload'] = boundary.encode(request, {'x': [meta]})
wire = boundary.adapt_outbound(event)
assert '__omni_flow_python_object__' not in json.dumps(wire)
other = native.PayloadBoundary()
received = other.decode(request, wire['payload'])
assert received['x'][0] == meta
assert received['x'][0] is not meta
collision = {'__omni_flow_python_object__': 'a user value'}
event['payload'] = boundary.encode(request, {'x': collision})
wire = boundary.adapt_outbound(event)
assert other.decode(request, wire['payload']) == {'x': collision}
event['payload'] = boundary.encode(request, {'x': [float('nan'), float('inf'), -float('inf')]})
try:
    boundary.adapt_outbound(event)
except RuntimeError as exc:
    assert 'non-finite wire float' in str(exc)
else:
    raise AssertionError('non-finite floats are forbidden by the existing wire codec')
event['payload'] = boundary.encode(request, {'x': value})
local = boundary.adapt_outbound(event, False)
assert boundary.decode(request, local['payload'])['x'] is value
try:
    boundary.adapt_outbound(event)
except RuntimeError as exc:
    assert 'no explicit wire adapter' in str(exc)
else:
    raise AssertionError('unregistered business object escaped to another process')
''')


def test_native_inbound_singleflight_and_failure_retry():
    run_python(BOOT + '''
class Memory:

    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()
        self.fail = False

    def copy_output_to_input(self, gc_id, session_id, payload, **kwargs):
        assert kwargs == {'target_residencies': {'x': 'cpu'}, 'managed_cleanup': True}
        with self.lock:
            self.calls += 1
        time.sleep(0.03)
        if self.fail:
            raise RuntimeError('copy failed')
        return {'x': output}
output = object()
memory = Memory()
boundary.configure_memory(memory)
producer = native.PayloadBoundary()
meta = AllocationInfo([2, 3], 'float32', 'cpu', source={'name': 'fixture', 'endpoint': 'local', 'epoch': 1})
event['payload'] = producer.encode(request, {'x': [meta]})
wire = producer.adapt_outbound(event)
with ThreadPoolExecutor(max_workers=16) as pool:
    results = list(pool.map(lambda _: materialize_wire(wire, plan), range(32)))
assert memory.calls == 1, memory.calls
assert all((boundary.decode(request, result['payload'])['x'] is output for result in results))
boundary.release(request)
memory.fail = True
try:
    materialize_wire(wire, plan)
except RuntimeError as exc:
    assert 'copy failed' in str(exc)
else:
    raise AssertionError('failed MM copy admitted an input')
memory.fail = False
result = materialize_wire(wire, plan)
assert memory.calls == 3
assert boundary.decode(request, result['payload'])['x'] is output
''')


def test_python_inbound_localization_requires_native_startup_capability():
    run_python(BOOT + '''
class Media:
    def localize_media_tree(self, *args, **kwargs):
        raise AssertionError('Python localization must not execute')
try:
    boundary.configure_media(Media())
except TypeError as error:
    assert 'native_inbound_service' in str(error)
else:
    raise AssertionError('Python media IO silently bypassed')
assert boundary.inbound_snapshot()[0] == []
''')

def test_native_allocation_projection_needs_no_python_mm_conversion():
    run_python(BOOT + """
from omni_flow.data_flow.client.types import AllocationInfo
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
import omni_flow.data_flow.client.types as types
assert not hasattr(types,'Tensor'+'Meta')
assert not hasattr(DataFlowV2Tmp,'alloc_info_list_to_'+'tensor_meta')
alloc=AllocationInfo([1],'float32','cpu',source={'name':'buffer'})
class Memory: pass
boundary.configure_memory(Memory())
event['payload']=boundary.encode(request,{'x':alloc,'plain':1})
wire=boundary.adapt_outbound(event)
assert native.PayloadBoundary().decode(request,wire['payload'])=={'x':[alloc],'plain':1}
assert boundary.decode(request,event['payload'])['x'] is alloc
local=boundary.decode(request,boundary.adapt_outbound(event,False)['payload'])['x'][0]
assert local==alloc and local is not alloc
assert local.shape is not alloc.shape and local.source is alloc.source
""")


def test_remote_metadata_never_leaks_process_local_object_references():
    run_python(BOOT + '''
event['payload'] = {'x': 1}
event['user_meta'] = boundary.encode(request, {'opaque': object()})
try:
    boundary.adapt_outbound(event)
except RuntimeError as exc:
    assert 'unsupported value type' in str(exc)
else:
    raise AssertionError('foreign receiver could resolve a sender-local opaque ID')
metadata = {'nested': {'__omni_flow_python_object__': 'ordinary user data'}, 'adapter': {'__omni_transport_adapter_v1__': 'ordinary metadata'}}
event['user_meta'] = boundary.encode(request, metadata)
wire = boundary.adapt_outbound(event)
assert native.PayloadBoundary().decode(request, wire['user_meta']) == metadata
''')


def test_envelope_field_names_are_never_interpreted_as_opaque_reference_tags():
    run_python(BOOT + '''
key = '__omni_flow_python_object__'
value = object()
fields = {key: value}
encoded = boundary.encode_envelope(request, fields)
assert list(encoded) == [key]
assert boundary.decode_envelope(request, encoded)[key] is value
grouped = {'groups': [encoded], 'extras': encoded}
decoded = boundary.decode_envelope(request, grouped, True)
assert decoded['groups'][0][key] is value
assert decoded['extras'][key] is value
event['payload'] = boundary.encode_envelope(request, {key: 'ordinary field value'})
wire = boundary.adapt_outbound(event)
assert native.PayloadBoundary().decode_envelope(request, wire['payload']) == {key: 'ordinary field value'}
event['payload'] = boundary.encode_envelope(request, {'__omni_transport_adapter_v1__': 'business'})
assert boundary.adapt_outbound(event, False)['payload'] == event['payload']
try:
    boundary.adapt_outbound(event)
except RuntimeError as exc:
    assert 'reserved adapter key' in str(exc)
else:
    raise AssertionError('reserved wire adapter field accepted as a business field')
from omni_flow.control_flow.sdk.payload import GroupedInputs
inputs = GroupedInputs([{key: value}], extras={'other': 1})
assert inputs[key] is value and inputs['other'] == 1
assert inputs.with_extras({'another': value})['another'] is value
assert inputs.with_extras({'another': value})[0][key] is value
''')


def test_native_mm_copy_binds_request_timeline_and_restores_caller_context_on_failure():
    run_python(BOOT + '''
from omni_flow.control_flow.sdk import timeline as timeline
from omni_flow.control_flow.sdk.protocol import RequestKey
seen = []

class Memory:
    fail = False

    def copy_output_to_input(self, gc_id, session_id, payload, **kwargs):
        seen.append(timeline.get_current_span())
        if self.fail:
            raise ValueError('copy error retains its original cause')
        return {'x': object()}
memory = Memory()
boundary.configure_memory(memory)
recorder = timeline.TimelineRecorder('actual-owning-role')
boundary.configure_timeline(recorder)
timeline.set_enabled(True)
prior = timeline.SpanKey('outer-call', 'outer-role', 'outer-node', 'outer-activation')
token = timeline.set_current_span(prior)
event['payload'] = boundary.encode_envelope(request, {'x': [AllocationInfo([1], 'float32', 'cpu', value=[1.0])]})
try:
    for failed in (False, True):
        memory.fail = failed
        try:
            materialize_inline_wire(event, {})
        except ValueError as error:
            assert failed and str(error) == 'copy error retains its original cause'
        else:
            assert not failed
        assert timeline.get_current_span() is prior
    expected = timeline.SpanKey.for_request(RequestKey(**event['request']), 'actual-owning-role', event['target_node'], event['event_id'])
    assert seen == [expected, expected]
finally:
    timeline.reset_current_span(token)
    timeline.set_enabled(False)
''')


def test_legacy_scalar_envelope_preserves_object_identity_and_business_lists():
    run_python(BOOT + '''
from omni_flow.data_flow.client.types import AllocationInfo
import torch
for scalar in (1, 2 ** 128, "encoder-content-hash"):
    item = AllocationInfo(shape=[], dtype='int64', device='cpu', value=scalar, is_tensor=False)
    for outer in ([item], (item,)):
        encoded = boundary.encode(request, outer)
        assert encoded['__omni_flow_control_scalar__'] == scalar
        assert boundary.decode(request, encoded) is outer
ordinary = [{'dtype': 'int64', 'value': 1}]
encoded = boundary.encode(request, ordinary)
assert isinstance(encoded, list) and encoded == ordinary
assert boundary.decode(request, encoded) == ordinary
''')


def test_native_runtime_dto_traversal_preserves_opaque_grouped_and_metadata_values():
    run_python(BOOT + '''
from dataclasses import replace
from omni_flow.control_flow.sdk.protocol import event_from_wire
from omni_flow.control_flow.sdk.graph import GroupKind
from omni_flow.control_flow.sdk.payload import ActivationRequest, BucketKey, GroupedInputs
from omni_flow.control_flow.sdk.payload import encode_action, decode_action, encode_event, decode_event
from omni_flow.control_flow.sdk.execution import ObjectBoundary
sdk_boundary = ObjectBoundary()
opaque = object()
cyclic = []
cyclic.append(cyclic)
pair = (opaque,)
framework = {'tuple': (1, 2), 'nested': {'value': 3}}
source = replace(event_from_wire(event), payload={'x': opaque, 'cycle': cyclic},
                 user_meta={'item': opaque}, framework_meta=framework)
wire = encode_event(sdk_boundary, source)
received = decode_event(sdk_boundary, wire)
assert received.payload['x'] is opaque
assert received.payload['cycle'] is cyclic
assert received.user_meta['item'] is opaque
assert received.framework_meta is framework
payload = GroupedInputs([{'x': [opaque], 'pair': pair}], extras={'more': cyclic})
action = ActivationRequest(source.request, 'activation', source.target_node,
    source.group_id, GroupKind.ABC, payload, source.path, (source,),
    bucket_key=BucketKey(source.request, source.target_node, source.group_id, 'occurrence'),
    metadata={'item': opaque, 'pair': pair})
encoded = encode_action(sdk_boundary, action)
assert type(encoded) is native.NativeReducerAction
decoded = decode_action(sdk_boundary, encoded)
assert decoded.request == source.request and decoded.base_path == source.path
assert decoded.bucket_key == action.bucket_key
assert decoded.payload[0]['x'][0] is opaque
assert decoded.payload[0]['pair'] is pair
assert decoded.payload._extras['more'] is cyclic
assert decoded.metadata['item'] is opaque and decoded.metadata['pair'] is pair
assert decoded.contributing_events[0].payload['cycle'] is cyclic
assert decoded.contributing_events[0].framework_meta is framework
''')


def test_python_media_release_requires_explicit_native_lease_capability():
    run_python(BOOT + '''
class Lease:
    def release(self):
        raise AssertionError('Python resource release must not execute')
for install in (lambda lease: boundary.retain_media_lease(request, lease),
                lambda lease: boundary.set_media_leases(request, [lease])):
    try:
        install(Lease())
    except TypeError as error:
        assert 'native release capability' in str(error)
    else:
        raise AssertionError('Python media release accepted without native capability')
assert boundary.inbound_snapshot()[0] == []
''')

def test_async_inbound_copy_uses_owner_dispatch_and_one_physical_singleflight():
    run_python(BOOT + '''
import asyncio
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, completion_scope, join_owned
from omni_flow.utils.native_runtime.hook_adapters import async_implementation

async def scenario():
    entered = asyncio.Event()
    release = asyncio.Event()
    loop_thread = threading.get_ident()
    output = object()
    class Memory:
        calls = 0
        def copy_output_to_input(self, *args, **kwargs):
            raise AssertionError('async materialization called sync MM')
        @async_implementation(copy_output_to_input)
        async def copy_output_to_input_async(self, gc_id, session_id, payload, **kwargs):
            assert threading.get_ident() == loop_thread
            self.calls += 1
            entered.set()
            await release.wait()
            return {'x': output}
    memory = Memory()
    boundary.configure_memory(memory)
    producer = native.PayloadBoundary()
    meta = AllocationInfo([2, 3], 'float32', 'cpu', source={'name': 'fixture', 'endpoint': 'local', 'epoch': 1})
    event['payload'] = producer.encode(request, {'x': [meta]})
    wire = producer.adapt_outbound(event)
    carrier = native.protocol_reducer_event(event_from_wire(wire))
    loop = asyncio.get_running_loop()
    binding = CallbackDispatcher(loop, native.NativeDispatchPort, native.NativeCompletionPort)
    try:
        with completion_scope(native.NativeCompletionPort) as port:
            futures = [boundary.materialize_async(carrier, {}, event_loop=loop, port=port, dispatcher=binding.port) for _ in range(32)]
            await asyncio.wait_for(entered.wait(), 2)
            await asyncio.sleep(0.01)
            assert memory.calls == 1
            assert all(not future.done() for future in futures)
            futures[0].cancel()
            release.set()
            results = await asyncio.wait_for(asyncio.gather(*futures[1:]), 3)
            assert memory.calls == 1
            assert all(boundary.decode(request, value.encoded()['payload'])['x'] is output for value in results)
    finally:
        await binding.close()
asyncio.run(scenario())
''')


def test_async_inbound_c32_distinct_copies_do_not_wait_for_payload_workers():
    run_python(BOOT + '''
import asyncio, copy
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, completion_scope
from omni_flow.utils.native_runtime.hook_adapters import async_implementation
async def scenario():
    all_entered = asyncio.Event()
    class Memory:
        calls = 0
        def copy_output_to_input(self, *args, **kwargs):
            raise AssertionError('native IO placed on a synchronous payload worker')
        @async_implementation(copy_output_to_input)
        async def copy_output_to_input_async(self, gc_id, session_id, payload, **kwargs):
            self.calls += 1
            if self.calls == 32: all_entered.set()
            await asyncio.wait_for(all_entered.wait(), 3)
            return {'x': self.calls}
    memory = Memory()
    boundary.configure_memory(memory)
    producer = native.PayloadBoundary()
    meta = AllocationInfo([2, 3], 'float32', 'cpu', source={'name': 'fixture', 'endpoint': 'local', 'epoch': 1})
    event['payload'] = producer.encode(request, {'x': [meta]})
    wire = producer.adapt_outbound(event)
    loop = asyncio.get_running_loop()
    binding = CallbackDispatcher(loop, native.NativeDispatchPort, native.NativeCompletionPort)
    try:
        with completion_scope(native.NativeCompletionPort) as port:
            futures = []
            for index in range(32):
                current = copy.deepcopy(wire)
                from omni_flow.control_flow.sdk.protocol import event_id, delivery_id
                current['event_id'] = event_id(current['activation_id'], current['source_node'], index)
                current['path'][-1]['yield_ordinal'] = index
                current['path'][-1]['event_id'] = current['event_id']
                current['delivery_id'] = delivery_id(current['event_id'], current['route_id'], current['target_node'], current['group_id'], current['slot_id'], current['broadcast_ordinal'])
                carrier = native.protocol_reducer_event(event_from_wire(current))
                futures.append(boundary.materialize_async(carrier, {}, event_loop=loop, port=port, dispatcher=binding.port))
            await asyncio.wait_for(asyncio.gather(*futures), 5)
            assert memory.calls == 32
    finally:
        await binding.close()
asyncio.run(scenario())
''')


def test_async_plain_boundary_prepares_in_one_owner_dispatch():
    run_python(BOOT + '''
import asyncio
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, completion_scope
async def scenario():
    value = object()
    event['payload'] = boundary.encode(request, {'x': value})
    carrier = native.protocol_reducer_event(event_from_wire(event))
    loop = asyncio.get_running_loop()
    binding = CallbackDispatcher(loop, native.NativeDispatchPort, native.NativeCompletionPort)
    drains = []
    def drain():
        drains.append(threading.get_ident())
        binding.port.drain()
    loop.add_reader(binding.port.fileno(), drain)
    try:
        with completion_scope(native.NativeCompletionPort) as port:
            result = await asyncio.wait_for(boundary.materialize_async(
                carrier, {}, event_loop=loop, port=port, dispatcher=binding.port), 3)
        assert boundary.decode(request, result.encoded()['payload'])['x'] is value
        assert drains == [threading.get_ident()], drains
    finally:
        await binding.close()
asyncio.run(scenario())
''')


def test_paired_python_media_localization_is_not_a_native_provider():
    run_python(BOOT + '''
from omni_flow.utils.native_runtime.hook_adapters import async_implementation
class Media:
    def localize_media_tree(self, *args, **kwargs):
        raise AssertionError('sync localization must not execute')
    @async_implementation(localize_media_tree)
    async def localize_media_tree_async(self, *args, **kwargs):
        raise AssertionError('async Python wrapper is not native media IO')
try:
    boundary.configure_media(Media())
except TypeError as error:
    assert 'native_inbound_service' in str(error)
else:
    raise AssertionError('paired Python lifecycle silently accepted')
''')

def test_media_descriptor_structure_is_identical_locally_and_on_wire():
    run_python(BOOT + '''
source = {"url": "https://invalid.example/media", "id": "asset:v2", "fps": 2}
for value in [source, {"nested": [source]}, [AllocationInfo([], "str", "cpu", value=source, is_tensor=False)]]:
    event['payload'] = boundary.encode(request, {'x': value})
    local = boundary.decode(request, event['payload'])['x']
    assert local == value
    wire = boundary.adapt_outbound(event)
    other = native.PayloadBoundary()
    received = other.decode(request, wire['payload'])['x']
    if isinstance(value, list): received = received[0].value
    elif isinstance(value, dict) and 'nested' in value: received = received['nested'][0]
    assert received == source
''')


def test_async_inbound_complete_and_partial_copy_preserve_fields():
    run_python(BOOT + '''
import asyncio
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, completion_scope
from omni_flow.utils.native_runtime.hook_adapters import async_implementation
async def scenario():
    opaque = object()
    replacement = object()
    class Memory:
        def copy_output_to_input(self, *args, **kwargs):
            raise AssertionError('async copy used synchronous hook')
        @async_implementation(copy_output_to_input)
        async def copy_output_to_input_async(self, request, session, payload, **kwargs):
            await asyncio.sleep(0)
            # A partial custom result must not discard unreturned metadata.
            return {'x': replacement, 'extra': 17}
    boundary.configure_memory(Memory())
    loop = asyncio.get_running_loop()
    binding = CallbackDispatcher(loop, native.NativeDispatchPort, native.NativeCompletionPort)
    try:
        with completion_scope(native.NativeCompletionPort) as port:
            for mode in ('complete', 'partial', 'mixed'):
                meta = AllocationInfo([1], 'int64', 'cpu', value=[3], is_tensor=True)
                payload = {'x': [meta]}
                if mode == 'partial': payload['y'] = [meta]
                if mode == 'mixed': payload['opaque'] = opaque
                event['payload'] = boundary.encode(request, payload)
                carrier = native.protocol_reducer_event(event_from_wire(event))
                result = await boundary.materialize_async(carrier, {}, event_loop=loop,
                    port=port, dispatcher=binding.port)
                decoded = boundary.decode(request, result.encoded()['payload'])
                assert decoded['x'] is replacement and decoded['extra'] == 17
                if mode == 'partial': assert decoded['y'][0].value == [3]
                if mode == 'mixed': assert decoded['opaque'] is opaque
    finally:
        await binding.close()
asyncio.run(scenario())
''')


def test_tensor_capacity_detection_distinguishes_inline_null_from_resources():
    run_python(BOOT + '''
plain = AllocationInfo([], 'object', 'cpu', value=None, is_tensor=False)
assert not boundary.tensor_copy_may_allocate({'x': [plain]})
assert not boundary.tensor_copy_may_allocate({'x': []})
for resource in (
    AllocationInfo([1], 'float32', 'cpu', value=[1.0], is_tensor=True),
    AllocationInfo([1], 'float32', 'cpu', source={'name': 'resource'}, is_tensor=True),
):
    assert boundary.tensor_copy_may_allocate({'x': [resource]})
    assert boundary.tensor_copy_may_allocate({'x': [plain, resource]})
''')
