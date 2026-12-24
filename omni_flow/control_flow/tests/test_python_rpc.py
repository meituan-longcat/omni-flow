"""Generic RPC values retain JSON key coercion without local text codecs."""

import pytest

from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize("deferred", [False, True])
def test_rpc_preserves_json_key_coercion_on_request_and_reply(deferred):
    run_python(BLOCK_OLD + f"\ndeferred = {deferred!r}\n" + '''
import builtins
import json
import math
from unittest.mock import patch
from omni_flow.control_flow import native

class IntKey(int):
    def __str__(self):
        raise AssertionError('JSON keys use int.__repr__, not a subclass __str__')
class FloatKey(float):
    def __str__(self):
        raise AssertionError('JSON keys use float.__repr__, not a subclass __str__')
class IntValue(int):
    def __str__(self):
        raise AssertionError('JSON integer values ignore a subclass __str__')
    def __repr__(self):
        raise AssertionError('JSON integer values use the base int.__repr__')
payload = {
    IntKey(7): 'integer',
    FloatKey(2.5): 'float',
    True: 'boolean',
    None: [{False: 'nested', -3: 'negative'}],
    'colliding': {1: 'earlier', '1': 'later', None: 'earlier-null', 'null': 'later-null'},
    'integer-values': [IntValue(7), IntValue(2**128 + 9), {'negative': IntValue(-(2**80 + 3))}],
    'builtin-values': (-(2**63) - 1, -(2**63), -1, 0, 1, 2**63 - 1,
                       2**63, 2**64 - 1, 2**64, 2**128 + 3, True, False, -0.0),
}
expected = {
    '7': 'integer',
    '2.5': 'float',
    'true': 'boolean',
    'null': [{'false': 'nested', '-3': 'negative'}],
    'colliding': {'1': 'later', 'null': 'later-null'},
    'integer-values': [7, 2**128 + 9, {'negative': -(2**80 + 3)}],
    'builtin-values': [-(2**63) - 1, -(2**63), -1, 0, 1, 2**63 - 1,
                      2**63, 2**64 - 1, 2**64, 2**128 + 3, True, False, -0.0],
}
observed = []

def response(path, request):
    assert path == '/numeric-keys'
    assert request == expected
    observed.append(request)
    # Exercise server completion independently from request conversion.
    return {9: request, False: 'reply-bool', None: {4.5: 'reply-float'},
            'integer-values': [IntValue(2**128 + 1), {'negative': IntValue(-17)}]}

def dispatch(path, request, *reply):
    result = response(path, request)
    if deferred:
        reply[0].complete(result)
    else:
        return result

def text_codec(*args, **kwargs):
    raise AssertionError('local RPC values used a Python JSON text codec')

original_import = builtins.__import__
def import_without_mapping_reflection(name, *args, **kwargs):
    if name == 'collections.abc':
        raise AssertionError('exact builtin containers used Mapping reflection')
    return original_import(name, *args, **kwargs)

server = native().NativeRpcServer(['tcp://127.0.0.1:*'], 2, 16, dispatch, deferred)
try:
    with patch.object(json, 'dumps', text_codec), patch.object(json, 'loads', text_codec), \
         patch.object(builtins, '__import__', import_without_mapping_reflection):
        result = native().native_rpc_call(server.endpoints[0], '/numeric-keys', payload, 3000)
    assert result == {'9': expected, 'false': 'reply-bool', 'null': {'4.5': 'reply-float'},
                      'integer-values': [2**128 + 1, {'negative': -17}]}
    assert observed == [expected]
    assert math.copysign(1.0, result['9']['builtin-values'][-1]) == -1.0
finally:
    server.close()
    native().close_native_rpc_clients()
''')


def test_rpc_container_fast_paths_preserve_subclass_hooks_and_dynamic_mutation():
    run_python(BLOCK_OLD + '''
import pytest
from collections.abc import Mapping
from omni_flow.control_flow import native

class ListView(list):
    def __iter__(self):
        return iter([7, 8])
class TupleView(tuple):
    def __iter__(self):
        return iter([9, 10])
class DictView(dict):
    def items(self):
        return [('list', ListView([0])), ('tuple', TupleView((0,)))]
class MappingView(Mapping):
    def __getitem__(self, key):
        assert key == 'mapping'
        return DictView(hidden='not emitted')
    def __iter__(self):
        return iter(['mapping'])
    def __len__(self):
        return 1
class MutatingItems(dict):
    def __init__(self, mutation):
        self.mutation = mutation
    def items(self):
        self.mutation()
        return []

expected = {'mapping': {'list': [7, 8], 'tuple': [9, 10]}}
observed = []
def dispatch(path, request):
    observed.append(request)
    return request
server = native().NativeRpcServer(['tcp://127.0.0.1:*'], 2, 16, dispatch)
try:
    assert native().native_rpc_call(server.endpoints[0], '/subclasses', MappingView(), 3000) == expected
    values = []
    values.append(MutatingItems(lambda: values.append(11)))
    assert native().native_rpc_call(server.endpoints[0], '/append', values, 3000) == [{}, 11]
    shrinking = []
    shrinking.extend([MutatingItems(lambda: shrinking.pop()), 'removed'])
    assert native().native_rpc_call(server.endpoints[0], '/delete', shrinking, 3000) == [{}]
    dictionary = {}
    dictionary['hook'] = MutatingItems(lambda: dictionary.update(new='added'))
    with pytest.raises(RuntimeError, match='dictionary changed size during iteration'):
        native().native_rpc_call(server.endpoints[0], '/dict-mutation', dictionary, 3000)
    assert observed == [expected, [{}, 11], [{}]]
finally:
    server.close()
    native().close_native_rpc_clients()
''')


CONTROL_RPC_BOOT = '''
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.transport_zmq import ZmqServer
from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport

def production_transport(cls=ZmqTransport):
    # Exercise the real native receiver without requiring a Redis service.
    transport = object.__new__(cls)
    transport._production = True
    transport._native = native().NativeTransport({
        'role': 'worker', 'instance_id': 'worker', 'boot_id': 'boot',
        'ip': '127.0.0.1', 'port': 0, 'ipc_path': '', 'dp_idx': None,
    }, lambda request, node: None)
    return transport

path = '/_control_flow_unknown_'
payload = {'proof': [2**128 + 7, {'value': 2**100 + 3}]}
expected_error = {'success': False, 'error': 'protocol invariant: unknown control-flow route'}
'''


@pytest.mark.parametrize('bind_before_start', [False, True])
def test_default_control_rpc_keeps_wire_native_and_explicitly_rebinds_overrides(bind_before_start):
    run_python(BLOCK_OLD + CONTROL_RPC_BOOT + f'\nbind_before_start={bind_before_start!r}\n' + '''
import builtins
from unittest.mock import patch
server = ZmqServer('127.0.0.1', role_name='native-control')
transport = production_transport()
try:
    if bind_before_start:
        server._transport = transport
    server.start()
    endpoint = server._native.endpoints[0]
    if not bind_before_start:
        assert native().native_rpc_call(endpoint, path, {}) == {
            'success': False, 'error': 'role transport is not initialized'}
        server._transport = transport

    original_import = builtins.__import__
    def forbid_wire_boxing(name, *args, **kwargs):
        # Boxing either large integer calls builtins.int. The original wire
        # must reach NativeTransport without constructing Python containers.
        if name == 'builtins':
            raise AssertionError('control RPC boxed its native wire payload')
        return original_import(name, *args, **kwargs)
    with patch.object(builtins, '__import__', forbid_wire_boxing):
        assert native().native_rpc_call(endpoint, path, payload) == expected_error

    calls = []
    transport.receive = lambda route, value: calls.append(('instance', route, value)) or {'via': 'instance'}
    assert native().native_rpc_call(endpoint, path, payload) == expected_error
    assert calls == [], 'bare monkeypatch changed an installed native binding'
    server.rebind_transport()
    assert native().native_rpc_call(endpoint, path, payload) == {'via': 'instance'}
    del transport.receive
    server.rebind_transport()
    original_receive = ZmqTransport.receive
    def class_receive(self, route, value):
        calls.append(('class', route, value))
        return {'via': 'class'}
    try:
        ZmqTransport.receive = class_receive
        assert native().native_rpc_call(endpoint, path, payload) == expected_error
        server.rebind_transport()
        assert native().native_rpc_call(endpoint, path, payload) == {'via': 'class'}
    finally:
        ZmqTransport.receive = original_receive
        server.rebind_transport()
    with patch.object(builtins, '__import__', forbid_wire_boxing):
        assert native().native_rpc_call(endpoint, path, payload) == expected_error

    class DescriptorTransport(ZmqTransport):
        @property
        def receive(self):
            calls.append(('descriptor',))
            return lambda route, value: {'via': 'descriptor', 'value': value}
    server._transport = production_transport(DescriptorTransport)
    assert native().native_rpc_call(endpoint, path, payload) == {'via': 'descriptor', 'value': payload}
    assert calls == [('instance', path, payload), ('class', path, payload), ('descriptor',)]

    server.register_route('/ordinary', lambda value: {'ordinary': value})
    assert native().native_rpc_call(endpoint, '/ordinary', payload) == {'ordinary': payload}
finally:
    server.stop()
    native().close_native_rpc_clients()
''')


def test_custom_server_dispatch_retains_control_rpc_callback():
    run_python(BLOCK_OLD + CONTROL_RPC_BOOT + '''
calls = []
class CustomServer(ZmqServer):
    def _dispatch(self, route, value, reply):
        calls.append((route, value))
        reply.complete({'custom': value})
server = CustomServer('127.0.0.1', role_name='custom-control')
try:
    server._transport = production_transport()
    server.start()
    assert native().native_rpc_call(server._native.endpoints[0], path, payload) == {'custom': payload}
    assert calls == [(path, payload)]
finally:
    server.stop()
    native().close_native_rpc_clients()
''')


def test_server_import_cannot_classify_an_existing_receive_override_as_default():
    run_python(BLOCK_OLD + CONTROL_RPC_BOOT + '''
import importlib
import omni_flow.control_flow.sdk.transport_zmq as server_module
calls = []
original_receive = ZmqTransport.receive
def overridden_receive(self, route, value):
    calls.append((route, value))
    return {'imported_override': value}
server = None
try:
    ZmqTransport.receive = overridden_receive
    importlib.reload(server_module)
    server = server_module.ZmqServer('127.0.0.1', role_name='imported-control-override')
    server._transport = production_transport()
    server.start()
    assert native().native_rpc_call(server._native.endpoints[0], path, payload) == {
        'imported_override': payload}
    assert calls == [(path, payload)]
finally:
    if server is not None:
        server.stop()
    ZmqTransport.receive = original_receive
    importlib.reload(server_module)
    native().close_native_rpc_clients()
''')


def test_receiver_rebinding_and_concurrent_close_join_captured_physical_request():
    run_python(BLOCK_OLD + CONTROL_RPC_BOOT + '''
import threading
entered, release, closing = (threading.Event() for _ in range(3))
closed = [threading.Event(), threading.Event()]
transport = production_transport()
result, failures = [], []
def old_callback(route, value, reply):
    entered.set()
    assert release.wait(5)
    reply.complete({'old': value})
def unexpected(*args):
    raise AssertionError('native control RPC reached the Python payload callback')
server = native().NativeRpcServer(['tcp://127.0.0.1:*'], 2, 16, old_callback, True)
def request():
    try:
        result.append(native().native_rpc_call(server.endpoints[0], path, payload, 5000))
    except BaseException as error:
        failures.append(error)
def close(index):
    closing.set()
    server.close()
    closed[index].set()
requester = threading.Thread(target=request)
closers = [threading.Thread(target=close, args=(index,)) for index in range(2)]
try:
    requester.start()
    assert entered.wait(3)
    # The handler already captured old_callback. Rebinding routes only newly
    # entering handlers, even while the old physical callback is suspended.
    server.bind_receiver(unexpected, transport._native)
    assert native().native_rpc_call(server.endpoints[0], path, payload) == expected_error
    for closer in closers: closer.start()
    assert closing.wait(3)
    assert all(not done.wait(.05) for done in closed), 'concurrent close bypassed physical drain'
    import pytest
    with pytest.raises(RuntimeError, match='closed'):
        server.bind_receiver(unexpected, transport._native)
finally:
    release.set()
    requester.join(5)
    for closer in closers:
        if closer.ident is not None: closer.join(5)
    server.close()
    native().close_native_rpc_clients()
assert not requester.is_alive() and all(not closer.is_alive() for closer in closers)
assert all(done.is_set() for done in closed) and not failures
assert result == [{'old': payload}]
''')


def test_inherited_default_and_custom_dispatch_bindings_are_explicit_snapshots():
    run_python(BLOCK_OLD + CONTROL_RPC_BOOT + '''
class InheritedServer(ZmqServer): pass
class InheritedTransport(ZmqTransport): pass
server = InheritedServer('127.0.0.1', role_name='inherited-native')
try:
    server._transport = production_transport(InheritedTransport)
    server.start()
    endpoint = server._native.endpoints[0]
    assert native().native_rpc_call(endpoint, path, payload) == expected_error
    server._dispatch = lambda route, value, reply: reply.complete({'dispatch': value})
    assert native().native_rpc_call(endpoint, path, payload) == expected_error
    server.rebind_transport()
    assert native().native_rpc_call(endpoint, path, payload) == {'dispatch': payload}
    del server._dispatch
    server.rebind_transport()
    assert native().native_rpc_call(endpoint, path, payload) == expected_error
finally:
    server.stop()
    native().close_native_rpc_clients()
''')


def test_native_control_binding_requires_deferred_dispatch_at_every_binding():
    run_python(BLOCK_OLD + CONTROL_RPC_BOOT + '''
import pytest
transport = production_transport()
callback = lambda path, payload: payload
with pytest.raises(ValueError, match='deferred'):
    native().NativeRpcServer(['tcp://127.0.0.1:*'], 1, 8, callback,
                             control_transport=transport._native)
server = native().NativeRpcServer(['tcp://127.0.0.1:*'], 1, 8, callback)
try:
    with pytest.raises(ValueError, match='deferred'):
        server.bind_receiver(callback, transport._native)
    assert native().native_rpc_call(server.endpoints[0], '/ordinary', payload) == payload
finally:
    server.close()
    native().close_native_rpc_clients()
''')


def test_native_bound_rpc_completes_while_client_holds_gil_with_python_negative_control():
    run_python(BLOCK_OLD + CONTROL_RPC_BOOT + r'''
import ctypes, ctypes.util, json, pathlib, sys
import zmq
# PyDLL deliberately keeps the GIL for both send and recv. The client and
# socket I/O are native, so an idle Python requester cannot fake this proof.
libraries = list(pathlib.Path(zmq.__file__).parent.parent.glob('pyzmq.libs/libzmq*'))
if libraries:
    library = str(libraries[0])
else:
    library = ctypes.util.find_library('zmq')
    if not library:
        raise AssertionError('GIL isolation test requires the pyzmq native library')
raw = ctypes.PyDLL(library, use_errno=True)
raw.zmq_send.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
raw.zmq_recv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
raw.zmq_send.restype = raw.zmq_recv.restype = ctypes.c_int
calls = []
def callback(route, value, reply):
    calls.append(route)
    reply.complete({'python': True})
transport = production_transport()
server = native().NativeRpcServer(['tcp://127.0.0.1:*'], 2, 16, callback, True,
                                  transport._native)
context = zmq.Context()
def exchange(route):
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, 250)
    socket.setsockopt(zmq.SNDTIMEO, 1000)
    socket.connect(server.endpoints[0])
    data = json.dumps({'__path__': route, 'data': payload}).encode()
    response = ctypes.create_string_buffer(65536)
    previous = sys.getswitchinterval()
    try:
        sys.setswitchinterval(60)
        assert raw.zmq_send(socket.underlying, data, len(data), 0) == len(data)
        size = raw.zmq_recv(socket.underlying, response, len(response), 0)
        return None if size < 0 else json.loads(response.raw[:size])
    finally:
        sys.setswitchinterval(previous)
        socket.close()
try:
    for _ in range(4):
        assert exchange(path) == expected_error
    assert not calls, 'native receiver invoked Python'
    # The same held-GIL native caller must time out for a real Python route.
    assert exchange('/python-control') is None
finally:
    server.close()
    context.term()
    native().close_native_rpc_clients()
assert calls == ['/python-control']
''')


def test_native_receiver_snapshot_survives_rebind_and_close_during_async_admission():
    run_python(BLOCK_OLD + CONTROL_RPC_BOOT + r'''
import asyncio, threading
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
from omni_flow.control_flow.sdk.protocol import RequestKey, PathToken, DataEvent, event_id, delivery_id
from omni_flow.control_flow.sdk.transport import Endpoint, TransportWireCodec, MessageFamily
server = ZmqServer('127.0.0.1', role_name='native-inflight')
entered, closed = threading.Event(), threading.Event()
allow = asyncio.Event()
completed = []
async def admission(request, node, graph):
    entered.set()
    try:
        await allow.wait()
    finally:
        completed.append((request, node, graph))
binding = CallbackDispatcher(server.worker_loop, native().NativeDispatchPort, native().NativeCompletionPort)
transport = production_transport()
transport._native.install_admission_callback(admission, binding.port)
server._transport = transport
server.start()
request = RequestKey('native-inflight', 'request')
eid = event_id('activation', 'A', 0)
event = DataEvent(request=request, event_id=eid,
    delivery_id=delivery_id(eid, 'route', 'B', 'group', 'slot', 0),
    activation_id='activation', source_node='A', target_node='B', route_id='route',
    group_id='group', slot_id='slot', path=(PathToken('A', 'activation', 0, eid),),
    payload={'value': 1}, order_lane_id='lane', predecessor_delivery_id=None, order_event_id='order')
wire = TransportWireCodec().encode(event, family=MessageFamily.DATA, graph_id='graph',
    target_node='B', sender_boot_id='sender', target_boot_id='boot',
    origin=Endpoint('entry', 'entry', 'origin', ip='127.0.0.1', port=1))
results, failures = [], []
def send():
    try:
        results.append(native().native_rpc_call(server._native.endpoints[0], '/_omni_flow_', wire, 5000))
    except BaseException as error:
        failures.append(error)
def close():
    server._native.close()
    closed.set()
sender = threading.Thread(target=send)
closer = threading.Thread(target=close)
try:
    sender.start()
    assert entered.wait(3), failures
    server._transport = production_transport()
    del transport
    closer.start()
    assert not closed.wait(.05), 'close abandoned native receive/admission owner'
finally:
    server.worker_loop.call_soon_threadsafe(allow.set)
    sender.join(5)
    if closer.ident is not None: closer.join(5)
    asyncio.run_coroutine_threadsafe(binding.close(), server.worker_loop).result(5)
    server.stop()
    native().close_native_rpc_clients()
assert not sender.is_alive() and not closer.is_alive()
assert closed.is_set() and completed == [(request, 'B', 'graph')]
# No business handler is installed in this focused fixture. Admission must
# physically complete before the expected missing-handler rejection is sent.
assert not failures and len(results) == 1 and results[0]['success'] is False, (results, failures)
''')


def test_rpc_quiesce_joins_queued_work_and_deferred_reply_after_full_rejection():
    run_python(BLOCK_OLD + '''
import concurrent.futures as futures
import queue
import threading
from omni_flow.control_flow import native

entered = queue.Queue()
physical = queue.Queue()
release = threading.Event()

def dispatch(path, request, reply):
    index = request['index']
    entered.put(index)
    if index < 4:
        assert release.wait(5), 'test failed to release accepted ingress'
    if index == 0:
        # Return the worker while retaining the original physical reply owner.
        physical.put(reply)
    else:
        reply.complete({'index': index})

server = native().NativeRpcServer(['tcp://127.0.0.1:*'], 4, 1, dispatch, True)
pool = futures.ThreadPoolExecutor(max_workers=7)
pending = []
closing = None
held = None
try:
    endpoint = server.endpoints[0]
    def request(index):
        return native().native_rpc_call(endpoint, '/owned', {'index': index}, 5000)
    pending = [pool.submit(request, index) for index in range(4)]
    assert {entered.get(timeout=3) for _ in range(4)} == set(range(4))
    extra = [pool.submit(request, index) for index in (4, 5)]
    pending.extend(extra)
    completed, queued = futures.wait(extra, timeout=3, return_when=futures.FIRST_COMPLETED)
    assert len(completed) == 1 and len(queued) == 1, 'same queue capacity must reject exactly one excess call'
    rejected = next(iter(completed))
    assert isinstance(rejected.exception(), RuntimeError)
    assert 'overloaded' in str(rejected.exception())
    assert entered.empty(), 'queued work ran while all four consumers were blocked'
    closing_started = threading.Event()
    def close():
        closing_started.set()
        server.close()
    closing = pool.submit(close)
    assert closing_started.wait(3)
    try:
        closing.result(timeout=.05)
        raise AssertionError('quiesce abandoned accepted workers')
    except futures.TimeoutError:
        pass
    release.set()
    held = physical.get(timeout=3)
    for index in (1, 2, 3):
        assert pending[index].result(timeout=3) == {'index': index}
    accepted_extra = next(iter(queued))
    assert accepted_extra.result(timeout=3)['index'] in (4, 5)
    # Every ingress worker can now exit, but the retained ReplyHandle still
    # owns a real accepted operation and must keep close physically pending.
    try:
        closing.result(timeout=.05)
        raise AssertionError('quiesce ignored the deferred physical reply')
    except futures.TimeoutError:
        pass
    held.complete({'index': 0})
    held = None
    assert pending[0].result(timeout=3) == {'index': 0}
    closing.result(timeout=3)
finally:
    release.set()
    if held is None:
        try:
            held = physical.get(timeout=.2)
        except queue.Empty:
            pass
    if held is not None:
        held.complete({'index': 0})
    if closing is None:
        server.close()
    else:
        closing.result(timeout=5)
    pool.shutdown(wait=True)
    native().close_native_rpc_clients()
''')
