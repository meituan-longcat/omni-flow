"""Exercise installed native graph and reducer entry points in fresh processes."""
from __future__ import annotations

from test_python_roles import run_python


BLOCK_OLD = '''
import importlib.abc
import sys
class BlockOldBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        legacy = ('omni_flow.control_flow_api', 'omni_flow.control_flow_rust',
                  'omni_flow.control_flow.roles', 'omni_flow.control_flow.graph',
                  'omni_flow.control_flow.runtime', 'omni_flow.control_flow.execution',
                  'omni_flow.control_flow.discovery', 'omni_flow.control_flow.transport',
                  'omni_flow.control_flow.protocol', 'omni_flow.control_flow.timeline')
        if any(fullname == p or fullname.startswith(p + '.') for p in legacy):
            raise AssertionError('native adapter attempted old backend import: ' + fullname)
sys.meta_path.insert(0, BlockOldBackend())
'''


def test_graph_parser_and_compiler_run_independently_on_real_graphs():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow.sdk.graph import GraphParser, compile_graph, validate_static_plan
for source in (
    'benchmark/control_flow/graph.py',
    'omni_flow/examples/qwen3_omni/graph.py',
    'omni_flow/examples/cosmos3/graph_forward.py',
):
    parser = GraphParser(source)
    plan = compile_graph(parser)
    assert plan.nodes
    assert validate_static_plan(plan) == []
    assert plan.to_json()
assert not any(name.startswith('omni_flow.control_flow_api') or name.startswith('omni_flow.control_flow_rust') for name in sys.modules)
''')


def test_native_wire_validation_covers_fixture_events_and_missing_fields():
    run_python(BLOCK_OLD + '''
import json
from pathlib import Path
from omni_flow.control_flow import _native as native
fixtures = json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())
for event in fixtures['events']:
    assert native.validate_event(event) == event
invalid = dict(fixtures['events'][0])
invalid.pop('lease_id')
try:
    native.validate_event(invalid)
except native.ProtocolInvariantError:
    pass
else:
    raise AssertionError('missing nullable wire field accepted')
''')


def test_python_protocol_values_use_native_validation_and_roundtrip():
    run_python(BLOCK_OLD + '''
import json
from pathlib import Path
from omni_flow.control_flow.sdk.protocol import PathToken, event_from_wire, event_to_wire, ProtocolCodecError
fixtures = json.loads(Path('omni_flow/control_flow/tests/fixtures/protocol.json').read_text())
wire = next(event for event in fixtures['events'] if event['message_type'] == 'data_event')
event = event_from_wire(wire)
assert event_to_wire(event) == wire
assert event.path[0].node_key == wire['path'][0]['node_key']
assert event.request.session_id == wire['request']['session_id']
invalid = {**wire, 'delivery_id': 'noncanonical'}
try:
    event_from_wire(invalid)
except ProtocolCodecError:
    pass
else:
    raise AssertionError('Python object adapter bypassed native canonical ID checks')
for ordinal in (-1, True):
    try:
        PathToken('node', 'activation', ordinal, 'event')
    except ValueError:
        pass
    else:
        raise AssertionError('Python token adapter bypassed native type checks')
''')


def test_native_reducer_handles_duplicate_completion_fence_and_parallel_ingress():
    run_python(BLOCK_OLD + '''
from concurrent.futures import ThreadPoolExecutor
import json
from omni_flow.control_flow import _native as native
from omni_flow.control_flow.sdk.protocol import event_from_wire
from omni_flow.control_flow.sdk.execution import ObjectBoundary
boundary = ObjectBoundary()
def carrier(wire):
    return native.protocol_reducer_event(event_from_wire(wire))
source = 'worker.interface.source'
sink = 'worker.interface.sink'
external = {'source': 'Placeholder(name="seed")', 'local_name': 'seed'}
shared = {'source': source, 'source_output': 'x', 'local_name': sink + '.x'}
graph = {'interface_nodes': {source: {'role': 'worker', 'interface_name': 'source', 'inputs_or': [[external]]}, sink: {'role': 'worker', 'interface_name': 'sink', 'inputs_or': [[shared]]}}}
plan = native.CompiledGraph(graph)
slots = plan.query('group_plan', sink, 'input_0').slots
slot = slots[0].slot_id

def event(index):
    activation = 'source-activation-' + str(index)
    event_id = native.event_id(activation, source, 0)
    return {'version': native.PROTOCOL_VERSION, 'message_type': 'data_event', 'request': {'session_id': 'session-' + str(index), 'gc_id': 'call'}, 'event_id': event_id, 'delivery_id': native.delivery_id(event_id, 'route', sink, 'input_0', slot), 'activation_id': activation, 'source_node': source, 'target_node': sink, 'route_id': 'route', 'group_id': 'input_0', 'slot_id': slot, 'path': [{'node_key': source, 'activation_id': activation, 'yield_ordinal': 0, 'event_id': event_id}], 'payload': {'x': index}, 'order_lane_id': 'lane', 'predecessor_delivery_id': None, 'order_event_id': None, 'broadcast_ordinal': 0, 'lease_id': None, 'user_meta': {}, 'framework_meta': {}}
runtime = native.NodeRuntime(plan, sink)
first = event(0)
action = runtime.handle(carrier(first))[0].decode(boundary)
assert action.payload == {'x': 0}
try: runtime.handle(carrier(first))
except native.RuntimeInvariantError: pass
else: raise AssertionError('duplicate activation accepted')
request = native.RequestKey(**first['request'])
try:
    runtime.discard_request(request)
except native.RuntimeInvariantError:
    pass
else:
    raise AssertionError('active request discarded')
assert runtime.complete_activation(action.activation_id) == []
runtime.discard_request(request)
assert runtime.running_activations() == []

def submit(index):
    item = event(index)
    actions = runtime.handle(carrier(item))
    assert len(actions) == 1
    return (actions[0].decode(boundary).activation_id, item)
with ThreadPoolExecutor(max_workers=16) as pool:
    admitted = list(pool.map(submit, range(1, 65)))
assert len(runtime.running_activations()) == 64
for activation_id, item in admitted:
    request = native.RequestKey(**item['request'])
    runtime.fence_request(request, reason='cancel')
    assert runtime.handle(carrier(item)) == []
    assert runtime.complete_activation(activation_id, request=request) == []
    assert runtime.retains_request_data(request) is False
    runtime.release_request_tombstone(request)
assert runtime.running_activations() == []
runtime.close()
try:
    runtime.handle(carrier(first))
except native.RuntimeInvariantError:
    pass
else:
    raise AssertionError('closed runtime accepted event')
''')


def test_local_runtime_boundaries_use_native_keys_and_objects_without_json():
    run_python(BLOCK_OLD + '''
import json
from omni_flow.control_flow import _native as native
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind, TerminalStatus
from omni_flow.control_flow.tests.runtime_diagnostics import ResultStream, GraphLifecycle
from omni_flow.control_flow.sdk.payload import GroupedInputs
request = RequestKey('direct-object-boundary', 'call')
plan = native.CompiledGraph({'interface_nodes': {}})
# Explicit persistence keeps its separate string contract.
stored = plan.to_json()
assert isinstance(stored, str)
assert native.CompiledGraph.from_json(stored).query('nodes') == frozenset()

def no_json(*args, **kwargs):
    raise AssertionError('a local native object boundary called a JSON codec')
json.dumps = json.loads = no_json
boundary = native.PayloadBoundary()
opaque = object()
large = 2**128 + 1
encoded = boundary.encode_envelope(request, {'opaque': opaque, 'large': large})
assert boundary.decode_envelope(request, encoded) == {'opaque': opaque, 'large': large}
assert boundary.decode_envelope(request, encoded)['opaque'] is opaque
assert request.as_dict() == {'session_id': request.session_id, 'gc_id': request.gc_id}
stream = ResultStream(request)
frame = stream.emit(ResultKind.WAIT, {'opaque': opaque, 'large': large})
assert frame.data['opaque'] is opaque and frame.data['large'] == large
assert stream.results[0] is frame
stream.finish(TerminalStatus.SUCCEEDED)
assert stream.finished
lifecycle = GraphLifecycle(request)
lifecycle.fail('failed', payload={'opaque': opaque})
assert lifecycle.terminal_error_payload['opaque'] is opaque
values = GroupedInputs([{'x': [opaque]}, {'x': [large]}], extras={'other': opaque})
assert values['x'] == [opaque, large] and values['other'] is opaque
assert values.with_extras({'more': opaque})['more'] is opaque
runtime = native.NodeRuntime(plan)
assert runtime.snapshot()['pending_predecessors'] == 0
assert runtime.retains_request_data(request) is False
for value in (request.to_json(), request.as_dict()):
    try:
        runtime.retains_request_data(value)
    except TypeError:
        pass
    else:
        raise AssertionError('a removed string/mapping RequestKey ABI was accepted')
''')


def test_grouped_python_views_preserve_the_original_container_and_identity_semantics():
    run_python(BLOCK_OLD + '''
import json
from omni_flow.control_flow.sdk.payload import GroupedInputs
opaque = object()
pair = (opaque,)
class ListWithIterator(list):
    def __iter__(self):
        yield opaque
        yield 17
values = GroupedInputs([{1: pair, 'items': ListWithIterator([23])}, {'items': [29]}],
                      extras={'preferred': opaque})
assert values.get(1) is pair
assert values['items'] == [opaque, 17, 29]
assert values['preferred'] is opaque
merged = values.with_extras({'preferred': 31, 'added': pair})
assert merged['preferred'] is opaque and merged['added'] is pair
assert 'added' not in values._extras
class CustomGroups(GroupedInputs):
    def __iter__(self):
        raise AssertionError('flat must use list.__iter__, as the original implementation does')
custom = CustomGroups([{'x': opaque}])
assert custom['x'] is opaque
cycle = []
cycle.append(cycle)
assert GroupedInputs([{'x': cycle}])['x'] is cycle
# Grouped lookup/merge operate on SDK references, requiring no request or arena.
def no_json(*args, **kwargs):
    raise AssertionError('grouped SDK lookup called JSON')
json.dumps = json.loads = no_json
assert values.get(1) is pair
assert values.with_extras({'more': opaque})['more'] is opaque
''')
