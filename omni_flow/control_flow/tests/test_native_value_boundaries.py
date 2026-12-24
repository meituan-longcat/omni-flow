"""Local execution must not depend on a JSON text compatibility layer."""
from test_python_roles import BLOCK_OLD, run_python


def test_local_role_execution_and_cancellation_do_not_encode_json_text():
    run_python(BLOCK_OLD + '''
import asyncio
import json
from unittest.mock import patch
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl

plan = GraphParser('benchmark/control_flow/graph.py').compile()
async def main():
    entered = asyncio.Event()
    closed = []
    async def forward(inputs):
        if inputs['request'] == 'blocked':
            try:
                entered.set()
                await asyncio.Future()
            finally:
                closed.append('physical')
        return {'value': inputs['request']}
    def unexpected(*args, **kwargs):
        raise AssertionError('local control flow serialized JSON text')
    with patch.object(json, 'dumps', unexpected), patch.object(json, 'loads', unexpected):
        role = RoleImpl('entry', '', _test_mode=True, _compiled_plans={'run': plan},
                        _stub_forward_fns={'worker.interface.constant': forward})
        role.start()
        try:
            async def execute(index):
                handle = await role.start_graph_call('run', f's-{index}', {'request': index},
                                                     cancel_pre_call=False)
                result = await handle.drain()
                assert any(frame.wait_outputs_or == {'value': index} for frame in result)
            await asyncio.gather(*(execute(index) for index in range(4)))
            blocked = await role.start_graph_call('run', 'cancel', {'request': 'blocked'},
                                                   cancel_pre_call=False)
            await entered.wait()
            await blocked.cancel('stop')
            await blocked.drain()
            assert closed == ['physical']
        finally:
            await role.stop_async()
        assert role._resources.generation_count == role._resources.physical_count == 0
        assert role._admission.retained_count == 0
asyncio.run(asyncio.wait_for(main(), 10))
''')


def test_native_timeline_keeps_nonfinite_values_and_literal_marker_dictionaries():
    run_python(BLOCK_OLD + '''
import json
import math
from unittest.mock import patch
from omni_flow.control_flow.sdk.timeline import SpanKey
from omni_flow.control_flow.sdk.timeline import TimelineRecorder
from omni_flow.control_flow.sdk import timeline as config
from omni_flow.control_flow.sdk.timeline import RunningStat
from omni_flow.control_flow.sdk.protocol import _canonical_value, canonical_serialize
from omni_flow.control_flow.sdk.protocol import RequestKey

request = RequestKey('session', 'graph')
expected = json.loads(canonical_serialize(request))
def unexpected(*args, **kwargs):
    raise AssertionError('local value conversion serialized JSON text')
literal = {'__omni_flow_timeline_float__': 'nan'}
with patch.object(json, 'dumps', unexpected), patch.object(json, 'loads', unexpected):
    assert _canonical_value(request) == expected
    stat = RunningStat()
    stat.add(1e308)
    stat.add(1e308)
    copied = RunningStat.from_dict(stat.to_dict())
    assert math.isinf(copied.to_dict()['total'])
    config.set_enabled(True)
    recorder = TimelineRecorder('role')
    key = SpanKey('g', 'role', 'node', 'act', 'input', 's')
    recorder.record(key, '_start', attrs={'literal': literal}, ts=float('inf'))
    event = recorder.active_spans()[key].events[0]
    assert math.isinf(event.ts)
    assert event.attrs['literal'] == literal
    recorder.close_span(key)
''')


def test_native_path_token_preserves_historical_canonical_bytes_and_digest():
    run_python(BLOCK_OLD + '''
import pickle
from omni_flow.control_flow import _native
from omni_flow.control_flow.sdk.protocol import PathToken
from omni_flow.control_flow.sdk.protocol import canonical_serialize, deterministic_id, as_token_path
from omni_flow.control_flow.sdk.protocol import compare_paths, PathOrder

assert PathToken is _native.PathToken
ordinal = 18446744073709551617
value = PathToken('node', 'activation', ordinal, 'event')
expected = b'["dataclass","omni_flow.control_flow.protocol.ids.PathToken",[["node_key",["str","node"]],["activation_id",["str","activation"]],["yield_ordinal",["int","18446744073709551617"]],["event_id",["str","event"]]]]'
assert canonical_serialize(value) == expected
assert deterministic_id('native-path-parity', value) == '6640c2a247ca061b96eee822a4d82b4a'
assert value.yield_ordinal == ordinal
assert value.to_dict() == dict(node_key='node', activation_id='activation', yield_ordinal=ordinal, event_id='event')
assert {value: 1}[PathToken(**value.to_dict())] == 1
assert pickle.loads(pickle.dumps(value)) == value
assert as_token_path([value]) == (value,)
assert compare_paths((value,), (PathToken('node', 'activation', ordinal + 1, 'event-2'),)) is PathOrder.BEFORE
for bad in (-1, True, 1.5):
    try: PathToken('node', 'activation', bad, 'event')
    except ValueError: pass
    else: raise AssertionError('invalid path ordinal accepted')
for name in ('node_key', 'activation_id', 'event_id'):
    fields = value.to_dict(); fields[name] = ''
    try: PathToken(**fields)
    except ValueError: pass
    else: raise AssertionError('empty path identity accepted')
try: value.yield_ordinal = 0
except (AttributeError, TypeError): pass
else: raise AssertionError('native path identity is mutable')
''')
