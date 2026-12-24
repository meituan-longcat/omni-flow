"""Real native empty-resource ABI and owner lifecycle; no MM stand-in."""
from test_python_roles import BLOCK_OLD, run_python


def test_default_inline_role_uses_native_capabilities_and_rejects_real_resource_inputs():
    run_python(BLOCK_OLD + '''
import json
from pathlib import Path
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
from omni_flow.control_flow.sdk.protocol import event_from_wire
n = native()
role = RoleImpl('inline', '', _test_mode=True)
assert role._native_physical_resources is False
memory = role.memory_manager
assert n.memory_has_physical_resources(memory) is False
boundary = n.PayloadBoundary()
boundary.configure_memory(memory)
event = json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())['events'][0]
def receive(payload, subscribers=None):
    event['payload'] = payload
    event['framework_meta'] = {} if subscribers is None else {'global_parameter_subscribers': subscribers}
    carrier = n.protocol_reducer_event(event_from_wire(event))
    return boundary.materialize_inline(carrier, {}).encoded()
assert receive({'text': 'hello', 'ids': [1,2]})['payload'] == {'text': 'hello', 'ids': [1,2]}
assert receive({'text': 'hello'}, {'unused': []})['payload'] == {'text': 'hello'}
for payload, subscribers in [
    ({'x': {'__omni_transport_adapter_v1__': {'type': 'tensor'}}}, None),
    ({'x': 'omniflow-media://v2/resource'}, None),
    ({}, {'history': ['remote']}),
    ({}, {'history': None}),
]:
    try:
        receive(payload, subscribers)
    except RuntimeError as error:
        assert 'inline-only native resource provider' in str(error), error
    else:
        raise AssertionError('resource acquisition accepted without an MM provider')
class Legacy(NullMemoryManager):
    async def release_tmp_cache_async(self, *args):
        raise AssertionError('business cleanup must not be ignored')
try:
    Legacy()
except TypeError as error:
    assert 'release_tmp_cache_async' in str(error)
else:
    raise AssertionError('legacy cleanup override was silently ignored')
''')


def test_empty_provider_lifecycle_still_joins_original_native_release_and_finalize():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import NullMemoryManager
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native
async def main():
    n = native()
    dispatch = CallbackDispatcher(asyncio.get_running_loop(), n.NativeDispatchPort, n.NativeCompletionPort)
    resources = n.RequestResourceCoordinator()
    active = n.ActiveCancelInterfaces('inline')
    lifecycle = n.RoleLifecycle(NullMemoryManager(), resources, active, dispatch.port)
    resources.set_native_lifecycle(lifecycle, True)
    try:
        for cancelled in (False, True):
            request = RequestKey('empty', 'cancelled' if cancelled else 'normal')
            if cancelled:
                active.mark_cancelled(request, 'test cancellation')
            await call_native(lifecycle.release_request_async, n.NativeCompletionPort, request=request)
            await call_native(lifecycle.finalize_async, n.NativeCompletionPort, request=request, origin=False)
    finally:
        await dispatch.close()
asyncio.run(main())
''')


def test_resource_free_projection_preserves_values_and_rejects_hidden_resources():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow import native
n = native()
values = {'text': 'hello', 'nested': [None, True, 3, 1.5, {'x': 'ok'}]}
result = n.resource_free_values(values)
assert result == values and result is values
assert result['nested'] is values['nested']
assert n.resource_free_values({'tuple': (1., 2.)}) == {'tuple': (1., 2.)}
cyclic = []
cyclic.append(cyclic)
class Custom(dict):
    def items(self):
        raise AssertionError('custom object callback must not run')
for value in (object(), Custom(), cyclic,
              {'__omni_flow_python_object__': 'foreign'},
              {'__omni_transport_adapter_v1__': {'type': 'tensor'}},
              'omniflow-media://v2/resource', float('nan')):
    try:
        n.resource_free_values({'value': value})
    except (TypeError, ValueError):
        pass
    else:
        raise AssertionError('unsupported resource accepted')
''')


def test_inline_arena_accepts_owned_business_objects_but_rejects_resource_wrappers():
    run_python(BLOCK_OLD + '''
import json, gc, weakref
from pathlib import Path
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import NullMemoryManager
from omni_flow.control_flow.sdk.protocol import event_from_wire
from omni_flow.data_flow.client.types import AllocationInfo
import torch
n = native()
boundary = n.PayloadBoundary()
boundary.configure_memory(NullMemoryManager())
event = json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())['events'][0]
request = n.RequestKey(**event['request'])
def receive(value):
    event['payload'] = boundary.encode_fields(request, {'x': value}).encoded()
    carrier = n.protocol_reducer_event(event_from_wire(event))
    return boundary.materialize_inline(carrier, {}).encoded()['payload']
class Business:
    pass
value = Business()
reference = weakref.ref(value)
cycle = [value]
cycle.append(cycle)
received = receive(cycle)
decoded = boundary.decode(request, received)['x']
assert decoded is cycle and decoded[0] is value and decoded[1] is decoded
for resource in (torch.ones(1),
                 [AllocationInfo([1], 'torch.float32', 'cpu')],
                 (AllocationInfo([1], 'torch.float32', 'cpu'),),
                 ({'nested': 'omniflow-media://v2/object'},),
                 ({'__omni_transport_adapter_v1__': 'tensor'},)):
    try:
        receive(resource)
    except RuntimeError:
        pass
    else:
        raise AssertionError('local reference hid an MM/media resource')
foreign = n.RequestKey('foreign', 'foreign')
event['request'] = {'session_id': 'foreign', 'gc_id': 'foreign'}
event['payload'] = received
try:
    boundary.materialize_inline(n.protocol_reducer_event(event_from_wire(event)), {})
except RuntimeError:
    pass
else:
    raise AssertionError('reference escaped its original request')
del value, decoded, cycle
boundary.release(request)
gc.collect()
assert reference() is None
''')


def test_resource_free_plan_materialization_validates_preload_only_events():
    run_python(BLOCK_OLD + '''
import json
from pathlib import Path
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import NullMemoryManager
from omni_flow.control_flow.sdk.protocol import event_from_wire
n = native()
boundary = n.PayloadBoundary()
boundary.configure_memory(NullMemoryManager())
plan = n.CompiledGraph({'interface_nodes': {'sink': {'role': 'worker', 'interface_name': 'sink', 'inputs_or': [[{'source': 'Placeholder(name="x")', 'local_name': 'x'}]]}}})
event = json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())['events'][0]
event['payload'] = {'x': 1}
event['framework_meta'] = {'global_parameter_subscribers': {'history': ['remote']}}
try:
    boundary.materialize(n.protocol_reducer_event(event_from_wire(event)), plan)
except RuntimeError as error:
    assert 'inline-only native resource provider' in str(error)
else:
    raise AssertionError('plain payload bypassed the native preload contract')
''')
