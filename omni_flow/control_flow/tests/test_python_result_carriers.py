"""Native results are decoded once on their SDK consumer, with real hooks kept."""
from test_python_roles import BLOCK_OLD, run_python

BOOT = BLOCK_OLD + '''
import asyncio, threading
from omni_flow.control_flow import _native as native
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.execution import ObjectBoundary, EngineGraphCall
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind, TerminalStatus
from omni_flow.control_flow.sdk.payload import decode_event
path = 'benchmark/control_flow/graph.py'
'''


def test_native_result_carrier_preserves_opaque_objects_and_interned_sdk_identity():
    run_python(BOOT + '''
async def main():
    opaque = object()
    async def forward(inputs): return {'value': inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(), {'worker.interface.constant': forward})
    request = RequestKey('carrier', 'opaque')
    fields = engine.boundary._arena.encode_fields(request, {'request': opaque})
    assert type(fields) is native.NativeEncodedFields
    lease = engine.boundary._arena.lease(request)
    owner = engine._native.start_graph_call(request, 'run', fields,
        engine.boundary._arena.encode_fields(request, {}))
    handle = EngineGraphCall(owner, engine.boundary, lease, engine)
    await handle._drain_internal()
    raw = handle._native.results()
    assert raw and all(type(frame) is native.ResultEnvelopeCarrier for frame in raw)
    # A trusted native result neither reconstructs wire DTOs nor validates them
    # a second time. Public SDK construction keeps its original validation.
    old_from_wire, old_validate = native.protocol_from_wire, native.protocol_validate
    def forbidden(*args): raise AssertionError('native result converted back through wire DTO validation')
    native.protocol_from_wire = native.protocol_validate = forbidden
    try:
        frames = tuple(decode_event(engine.boundary, frame) for frame in raw)
        assert frames[0].data['value'] is opaque
        assert frames[0].request == request
        assert frames[0].kind is ResultKind.WAIT
        assert frames[-1].terminal_status is TerminalStatus.SUCCEEDED
        assert all(decode_event(engine.boundary, frame) is expected for frame, expected in zip(raw, frames))
        assert all(a is b for a, b in zip(handle.results, frames))
        assert all(a is b for a, b in zip(await handle.wait(), frames))
        assert all(a is b for a, b in zip(await handle.drain(), frames))
    finally:
        native.protocol_from_wire, native.protocol_validate = old_from_wire, old_validate
    await engine.close()
asyncio.run(main())
''')


def test_native_result_identity_and_custom_decoder_hooks_execute_on_every_read():
    run_python(BOOT + '''
from omni_flow.control_flow.sdk import protocol as events
async def main():
    async def forward(inputs): return {'value': inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(), {'worker.interface.constant': forward})
    handle = engine.start_graph_call(RequestKey('carrier', 'hooks'), 'run', {'request': 7})
    await handle._drain_internal()
    carrier = handle._native.results()[0]
    owner = threading.get_ident()
    first = decode_event(engine.boundary, carrier)
    second = decode_event(engine.boundary, carrier)
    assert first is second
    assert type(first) is native.ResultEnvelope
    assert not hasattr(first, '__dataclass_fields__')
    calls = []
    class CustomBoundary(ObjectBoundary):
        def decode(self, request, value, *, grouped=False):
            assert threading.get_ident() == owner
            calls.append(value)
            return super().decode(request, value, grouped=grouped)
    custom = CustomBoundary()
    custom._arena = engine.boundary._arena
    assert decode_event(custom, carrier) is first
    assert decode_event(custom, carrier) is first
    assert len(calls) == 2
    class ArenaProxy:
        def __init__(self, arena):
            self.arena, self.interned = arena, []
        def __getattr__(self, name): return getattr(self.arena, name)
        def intern_result_event(self, request, wire, event):
            self.interned.append(event)
            return self.arena.intern_result_event(request, wire, event)
    proxy = ArenaProxy(engine.boundary._arena)
    custom._arena = proxy
    assert decode_event(custom, carrier) is first
    assert decode_event(custom, carrier) is first
    assert len(calls) == 4 and len(proxy.interned) == 2
    failure = ValueError('custom decoder original exception')
    def fail(*args, **kwargs): raise failure
    custom.decode = fail
    try: decode_event(custom, carrier)
    except ValueError as caught: assert caught is failure
    else: raise AssertionError('interning suppressed a real decoder failure')
    await engine.close()
asyncio.run(main())
''')


def test_native_result_adapter_hooks_run_on_consumer_even_when_envelope_is_interned():
    run_python(BOOT + '''
from omni_flow.data_flow.client.types import AllocationInfo
async def main():
    gate = asyncio.Event()
    async def forward(inputs):
        await gate.wait()
        return {'value': inputs['request']}
    engine = ControlFlowEngine(GraphParser(path).compile(), {'worker.interface.constant': forward})
    handle = engine.start_graph_call(RequestKey('carrier', 'adapters'), 'run', {'request': 3})
    await handle.wait_started()
    meta = AllocationInfo([2, 3], 'float32', 'cpu', source={'name': 'fixture', 'endpoint': 'local', 'epoch': 1})
    data = {'nested': [{'__omni_transport_adapter_v1__': 'omni.tensor-meta/v1', 'value': meta.to_dict()}]}
    owner = threading.get_ident()
    calls = []
    original = AllocationInfo.from_json
    original_descriptor = vars(AllocationInfo)['from_json']
    def from_json(value):
        calls.append(threading.get_ident())
        return original(value)
    AllocationInfo.from_json = staticmethod(from_json)
    try:
        from omni_flow.utils.native_runtime.asyncio import await_native, completion_scope
        with completion_scope(native.NativeCompletionPort) as port:
            carrier = await await_native(handle._native.context.publish_result_async(
                'wait', data, ('adapter-fixture',), asyncio.get_running_loop(), port))
        assert calls == []  # completion threads only carry the native event
        first = decode_event(engine.boundary, carrier)
        second = decode_event(engine.boundary, carrier)
        assert first is second
        assert first.data['nested'][0] == meta
        assert calls == [owner, owner]
        failure = ValueError('adapter original exception')
        def fail(value): raise failure
        AllocationInfo.from_json = staticmethod(fail)
        try: decode_event(engine.boundary, carrier)
        except ValueError as caught: assert caught is failure
        else: raise AssertionError('cached result suppressed adapter failure')
    finally:
        AllocationInfo.from_json = original_descriptor
        gate.set()
        await handle.drain()
        await engine.close()
asyncio.run(main())
''')


def test_native_result_adapter_repeats_and_preserves_exceptions_before_interning():
    run_python(BOOT + '''
from omni_flow.control_flow.sdk import protocol as events
from omni_flow.data_flow.client.types import AllocationInfo
boundary = ObjectBoundary()
request = RequestKey('carrier', 'adapter-constructor')
meta = AllocationInfo([2, 3], 'float32', 'cpu', source={'name': 'fixture', 'endpoint': 'local', 'epoch': 1})
data = {'nested': [{'__omni_transport_adapter_v1__': 'omni.tensor-meta/v1', 'value': meta.to_dict()}]}
carrier = native.protocol_reducer_event(events.make_result(request=request, sequence=0, kind=ResultKind.WAIT, data=data))
assert type(carrier) is native.ResultEnvelopeCarrier
owner = threading.get_ident()
original_adapter = AllocationInfo.from_json
original_descriptor = vars(AllocationInfo)['from_json']
calls = []
failure = None
def from_json(value):
    assert threading.get_ident() == owner
    calls.append('adapter')
    if failure is not None: raise failure
    return original_adapter(value)
AllocationInfo.from_json = staticmethod(from_json)
try:
    first = decode_event(boundary, carrier)
    assert first.data['nested'][0] == meta
    assert calls == ['adapter']
    calls.clear()
    second = decode_event(boundary, carrier)
    assert second is first
    assert calls == ['adapter']
    calls.clear()
    failure = ValueError('actual adapter exception after previous interning')
    cause = RuntimeError('adapter cause'); failure.__cause__ = cause
    try: decode_event(boundary, carrier)
    except ValueError as caught: assert caught is failure and caught.__cause__ is cause
    else: raise AssertionError('interning suppressed an adapter failure')
    assert calls == ['adapter']
    failure = None
    calls.clear()
    assert decode_event(boundary, carrier) is first
    assert calls == ['adapter']
finally:
    AllocationInfo.from_json = original_descriptor
    boundary.release(request)
''')
