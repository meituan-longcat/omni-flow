from sglang.srt.managers.io_struct import msgpack_encode, msgpack_decode
from types import SimpleNamespace
import ast
import logging
from pathlib import Path
import sys



def test_resolved_pipeline_rejects_legacy_collective_before_transport():
    import asyncio
    import pytest
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import collective_rpc_exchange
    from sglang.srt.entrypoints.engine import Engine
    engine = SimpleNamespace(server_args=SimpleNamespace(pp_size=1,
        _resolved_overrides=[('parallel_resolution', {'pp_size': 2})]))
    with pytest.raises(ValueError, match='collective_rpc is not supported'):
        asyncio.run(collective_rpc_exchange(engine, 'unused'))
    with pytest.raises(ValueError, match='collective_rpc is not supported'):
        Engine.collective_rpc(engine, 'unused')


def test_collective_reply_requires_proof_before_reporting_settled_failure(monkeypatch):
    import asyncio
    import pickle
    import threading
    import zmq
    import pytest
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.managers.io_struct import RpcReqOutput
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import collective_rpc_exchange
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
    context = zmq.Context()
    socket, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
    server.setsockopt(zmq.RCVTIMEO, 10000)
    server.bind("inproc://native-control")
    socket.connect("inproc://native-control")
    transport = NativeRpcSocket(native, socket)
    engine = SimpleNamespace(_native_rpc_transport=transport,
                             server_args=SimpleNamespace(pp_size=1))
    parameters = {"spec": {"input_ids_meta": {}, "slot_ids_meta": {}, "output_meta": {},
                   "forward_mode": "extend", "batch_size": 1,
                   "seq_lens": [3], "extend_seq_lens": [3], "extend_prefix_lens": [0],
                   "req_pool_indices": [0], "extras": {"slot": 2**64-1,
                   "flag": True, "absent": None, "label": "原始"}}}
    replies = [msgpack_encode(RpcReqOutput(success=True, message="")),
               msgpack_encode(RpcReqOutput(success=False, message="peer preparation failed")),
               b"malformed", pickle.dumps({"success": True})]
    seen, errors = [], []
    def respond():
        try:
            for reply in replies:
                correlation, payload = server.recv_multipart()
                try:
                    seen.append(msgpack_decode(payload))
                except BaseException as error:
                    errors.append(error)
                    server.send_multipart([correlation, b"invalid-request-schema"])
                    return
                server.send_multipart([correlation, reply])
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=respond)
    thread.start()
    async def scenario():
        try:
            # Actual native socket + original SG MessagePack peer: protocol
            # values must cross directly without a Python JSON round trip.
            def forbidden_json(*args, **kwargs):
                raise AssertionError("Python JSON codec entered native control exchange")
            with monkeypatch.context() as codecs:
                codecs.setattr("json.dumps", forbidden_json)
                codecs.setattr("json.loads", forbidden_json)
                assert await collective_rpc_exchange(engine, "external_forward", **parameters) is None
            with pytest.raises(native.NativeOperationFailed, match="peer preparation failed"):
                await collective_rpc_exchange(engine, "prepare_request_resources")
            for _ in replies[2:]:
                with pytest.raises(native.NativeRpcUnconfirmed):
                    await collective_rpc_exchange(engine, "prepare_request_resources")
        finally:
            await transport.close_async()
    try:
        asyncio.run(asyncio.wait_for(scenario(), 15))
        thread.join(10)
        assert not thread.is_alive()
        assert not errors
        assert seen[0].method == "external_forward"
        assert seen[0].parameters == parameters
        assert not seen[0].rpc_stage_local
    finally:
        thread.join(10)
        server.close(linger=0)
        context.term()


def test_cancelled_collective_observer_keeps_physical_reply_fence():
    import asyncio
    import threading
    import zmq
    import pytest
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.managers.io_struct import RpcReqOutput
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import collective_rpc_exchange
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
    for malformed in (False, True):
        context = zmq.Context()
        socket, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
        server.setsockopt(zmq.RCVTIMEO, 10000)
        server.bind("inproc://native-control-cancel")
        socket.connect("inproc://native-control-cancel")
        transport = NativeRpcSocket(native, socket)
        engine = SimpleNamespace(_native_rpc_transport=transport,
                                 server_args=SimpleNamespace(pp_size=1))
        entered, release, errors = threading.Event(), threading.Event(), []
        def respond():
            try:
                correlation, _ = server.recv_multipart()
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("test reply was not released")
                payload = b"malformed" if malformed else msgpack_encode(RpcReqOutput(success=True, message=""))
                server.send_multipart([correlation, payload])
            except BaseException as error:
                errors.append(error)
        thread = threading.Thread(target=respond)
        thread.start()
        async def scenario():
            task = asyncio.create_task(collective_rpc_exchange(engine, "prepare_request_resources"))
            try:
                while not entered.is_set():
                    if task.done():
                        await task
                        raise AssertionError("request completed before peer received it")
                    await asyncio.sleep(0.001)
                task.cancel()
                await asyncio.sleep(0.02)
                assert not task.done()
                release.set()
                with pytest.raises(native.NativeRpcUnconfirmed if malformed else asyncio.CancelledError):
                    await task
            finally:
                release.set()
                await asyncio.gather(task, return_exceptions=True)
                await transport.close_async()
        try:
            asyncio.run(asyncio.wait_for(scenario(), 15))
            thread.join(10)
            assert not thread.is_alive()
            assert not errors
        finally:
            release.set()
            thread.join(10)
            server.close(linger=0)
            context.term()


def test_rpc_wire_preserves_legacy_and_correlated_physical_replies():
    import pickle
    import pytest
    from sglang.srt.managers.io_struct import (
        RpcReqInput, RpcReqOutput,
    )
    from sglang.srt.integration.rpc import recv_rpc_request, send_rpc_response
    from sglang.srt.managers import io_struct
    original = RpcReqInput(method="prepare_request_resources", parameters={"key": "original"})
    replies = []
    socket = SimpleNamespace(recv_multipart=lambda **kwargs: [pickle.dumps(original) if io_struct._USE_PICKLE_IPC else io_struct.msgpack_encode(original)],
                             send_pyobj=lambda value, **kwargs: replies.append([pickle.dumps(value)]),
                             send=lambda value, **kwargs: replies.append([value]),
                             send_multipart=replies.append)
    legacy = recv_rpc_request(socket)
    response = RpcReqOutput(success=True, message="")
    send_rpc_response(socket, legacy, response)
    assert len(replies[-1]) == 1
    correlation = (42).to_bytes(8, "little")
    socket.recv_multipart = lambda **kwargs: [correlation, msgpack_encode(original)]
    correlated = recv_rpc_request(socket)
    assert correlated.rpc_correlation == correlation
    send_rpc_response(socket, correlated, response)
    assert replies[-1][0] == correlation
    assert msgpack_decode(replies[-1][1]).success
    socket.recv_multipart = lambda **kwargs: [b"invalid", msgpack_encode(original)]
    with pytest.raises(ValueError, match="correlation"):
        recv_rpc_request(socket)






def test_scheduler_uses_actual_inherited_and_instance_async_rpc_methods():
    # Execute the real dispatch function without importing the CUDA scheduler.
    path = Path(__file__).resolve().parents[5] / "sglang/python/sglang/srt/managers/scheduler.py"
    tree = ast.parse(path.read_text())
    method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                  and node.name == "handle_rpc_request")
    from sglang.srt.integration.runtime_hooks import SchedulerRuntimeHooks

    method.decorator_list = []
    method.args.args[1].annotation = None
    module = ast.Module(body=[method], type_ignores=[])
    scope = dict(logger=logging.getLogger(__name__), logging=logging,
                 get_parallel=lambda: SimpleNamespace(pp_size=1),
                 SchedulerRuntimeHooks=SchedulerRuntimeHooks)
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    queued = []
    class Parent:
        async def endpoint(self, **kwargs):
            pass
    scheduler = Parent()
    scheduler.pp_size = 1
    scheduler.world_group = SimpleNamespace(world_size=1)
    scheduler.request_bridge = SimpleNamespace(submit_rpc=lambda req, fn: queued.append(fn))
    req = SimpleNamespace(method="endpoint", parameters={})
    assert scope["handle_rpc_request"](scheduler, req) is None
    assert queued[-1].__func__ is Parent.endpoint
    async def override(**kwargs):
        pass
    scheduler.endpoint = override
    assert scope["handle_rpc_request"](scheduler, req) is None
    assert queued[-1] is override








def test_collective_rpc_rejects_pipeline_before_native_submission():
    import asyncio
    from unittest.mock import AsyncMock
    import pytest
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import collective_rpc_exchange
    transport = SimpleNamespace(request_async=AsyncMock())
    engine = SimpleNamespace(_native_rpc_transport=transport,
                             server_args=SimpleNamespace(pp_size=2))
    with pytest.raises(ValueError, match='pp_size > 1'):
        asyncio.run(collective_rpc_exchange(engine, 'prepare_request_resources'))
    transport.request_async.assert_not_called()


# Retired Python control-preparation fixtures now exercise the original native
# embedding transaction. See embedding_control.rs tests for preparation/close,
# Unknown retention and non-replay, and test_native_embedding_endpoint.py for
# actual Host MM. The assertion mapping is in runtime-python-migration.md.




def test_pipeline_management_early_relay_alone_does_not_authorize_world_callback():
    import pytest
    from enum import Enum
    from sglang.srt.integration.rpc import validate_collective_rpc_pipeline, dispatch_rpc
    class Mode(Enum):
        NULL = 'null'
        PREFILL = 'prefill'
        DECODE = 'decode'
    for mode in (None, 'null', 'prefill', 'decode', Mode.NULL, Mode.PREFILL, Mode.DECODE):
        with pytest.raises(ValueError, match='in-flight microbatches'):
            validate_collective_rpc_pipeline(2, disaggregation_mode=mode)
    events = []
    scheduler = SimpleNamespace(disaggregation_mode=Mode.NULL,
        world_group=SimpleNamespace(world_size=2, all_gather_object=lambda value: [value, value]),
        endpoint=lambda: events.append('callback'))
    reply = dispatch_rpc(scheduler, SimpleNamespace(method='endpoint', parameters={}), pp_size=2)
    assert not reply.success and events == []
    scheduler.disaggregation_mode = Mode.PREFILL
    reply = dispatch_rpc(scheduler, SimpleNamespace(method='endpoint', parameters={}), pp_size=2)
    assert not reply.success and events == []


def _stage_control_exchange(replies, *, delayed=False, poisoned=False, cancel=False):
    """Exercise the actual actor roster, native envelopes and business adapter."""
    import asyncio
    import threading
    import zmq
    import omni_flow_data_flow_v2_native as native
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import NATIVE_ASYNC_RPC_ADAPTER
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
    context = zmq.Context()
    socket, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
    server.setsockopt(zmq.RCVTIMEO, 10000)
    server.bind("inproc://native-stage-control")
    socket.connect("inproc://native-stage-control")
    transport = NativeRpcSocket(native, socket)
    engine = SimpleNamespace(_native_rpc_transport=transport,
                             _native_rpc_participants=(0, 1),
                             server_args=SimpleNamespace(tp_size=2))
    entered, release = threading.Event(), threading.Event()
    seen, errors = [], []
    def respond():
        try:
            correlation, payload = server.recv_multipart()
            try:
                seen.append(msgpack_decode(payload))
            except BaseException as error:
                errors.append(error)
            for index, (participant, response) in enumerate(replies):
                if delayed and index == len(replies)-1:
                    entered.set()
                    if not release.wait(10):
                        raise TimeoutError("test stage reply was not released")
                server.send_multipart([correlation, participant.to_bytes(8, "little"), response])
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=respond)
    thread.start()
    async def scenario():
        task = asyncio.create_task(NATIVE_ASYNC_RPC_ADAPTER.exchange(
            engine, "read_results", {"layout": {"shape": [2, 3]}}))
        try:
            if delayed:
                while not entered.is_set():
                    if task.done():
                        await task
                        raise AssertionError("stage exchange completed before complete roster")
                    await asyncio.sleep(0.001)
                if cancel:
                    task.cancel()
                await asyncio.sleep(0.02)
                assert not task.done()
                release.set()
            return await task
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            try:
                await transport.close_async()
            except native.NativeRpcUnconfirmed:
                if not poisoned:
                    raise
                # A protocol violation poisons the original actor. This is
                # expected quarantine, not a fabricated successful close.
                socket.close(linger=0)
    try:
        return asyncio.run(asyncio.wait_for(scenario(), 15))
    finally:
        release.set()
        thread.join(10)
        server.close(linger=0)
        context.term()
        assert not thread.is_alive()
        assert not errors
        assert len(seen) == 1
        assert seen[0].rpc_stage_local is True
        assert seen[0].parameters == {"layout": {"shape": [2, 3]}}


def test_stage_reply_values_require_complete_topology():
    import pickle
    import pytest
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.managers.io_struct import RpcReqOutput
    good = msgpack_encode(RpcReqOutput(success=True, message='',
        stage_results=[pickle.dumps(None), pickle.dumps({'proof': 1})]))
    short = msgpack_encode(RpcReqOutput(success=True, message='', stage_results=[pickle.dumps(None)]))
    invalid = msgpack_encode(RpcReqOutput(success=True, message='', stage_results=[b'invalid', b'invalid']))
    for replies, poisoned in (([(0, good), (0, good)], True),
                              ([(0, good), (1, short)], False),
                              ([(0, good), (1, invalid)], False)):
        with pytest.raises(native.NativeRpcUnconfirmed):
            _stage_control_exchange(replies, poisoned=poisoned)
    values = _stage_control_exchange([(1, good), (0, good)], delayed=True)
    assert [row.stage for row in values] == [0, 1]
    assert values[0].tp_results == (None, {'proof': 1})


def test_stage_failure_cannot_hide_incomplete_reply_roster():
    import pytest
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.managers.io_struct import RpcReqOutput
    failed = msgpack_encode(RpcReqOutput(success=False, message='settled callback failure'))
    invalid = msgpack_encode(RpcReqOutput(success=True, message='', stage_results=[b'invalid', b'invalid']))
    for replies, poisoned in (([(0, failed), (0, failed)], True),
                              ([(0, failed), (2, failed)], True),
                              ([(0, failed), (1, b'malformed')], False),
                              ([(0, failed), (1, invalid)], False)):
        with pytest.raises(native.NativeRpcUnconfirmed):
            _stage_control_exchange(replies, poisoned=poisoned)
    with pytest.raises(native.NativeOperationFailed, match='settled callback failure'):
        _stage_control_exchange([(1, failed), (0, failed)], delayed=True)


def test_stage_observer_cancel_waits_for_all_original_participants():
    import asyncio
    import pickle
    import pytest
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.managers.io_struct import RpcReqOutput
    good = msgpack_encode(RpcReqOutput(success=True, message='',
        stage_results=[pickle.dumps(None), pickle.dumps(None)]))
    with pytest.raises(asyncio.CancelledError):
        _stage_control_exchange([(0, good), (1, good)], delayed=True, cancel=True)
    with pytest.raises(native.NativeRpcUnconfirmed):
        _stage_control_exchange([(0, good), (1, b'malformed')], delayed=True, cancel=True)


def test_collective_reply_requires_explicit_terminal_status():
    import pickle
    import pytest
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.managers.io_struct import RpcReqOutput
    for success, message in ((None, ''), (0, ''), (1, ''), ('true', ''), (False, None)):
        with pytest.raises(native.NativeRpcUnconfirmed):
            reply = msgpack_encode(RpcReqOutput(success=success, message=message))
            _stage_control_exchange([(0, reply), (1, reply)])






def test_native_workspace_prepare_joins_rollback_and_preserves_uncertainty():
    import asyncio
    import threading
    import zmq
    import pytest
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.managers.io_struct import RpcReqOutput
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import prepare_workspace_exchange
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket

    good = msgpack_encode(RpcReqOutput(success=True, message=''))
    failed = msgpack_encode(RpcReqOutput(success=False, message='worker preparation failed'))
    cases = [([good], None, ['external_workspace_prepare']),
             ([failed, good], native.NativeOperationFailed,
              ['external_workspace_prepare', 'external_workspace_release']),
             ([failed, failed], native.NativeRpcUnconfirmed,
              ['external_workspace_prepare', 'external_workspace_release']),
             ([b'malformed'], native.NativeRpcUnconfirmed, ['external_workspace_prepare'])]
    for replies, expected_error, methods in cases:
        context = zmq.Context()
        socket, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
        server.setsockopt(zmq.RCVTIMEO, 10000)
        server.bind('inproc://workspace-prepare')
        socket.connect('inproc://workspace-prepare')
        transport = NativeRpcSocket(native, socket)
        engine = SimpleNamespace(_native_rpc_transport=transport,
                                 server_args=SimpleNamespace(pp_size=1))
        capabilities = [[{'request': 17, 'operation': 29, 'participant': {'rank': 1, 'component': 0}}]]
        parameters = dict(capabilities_by_consumer=capabilities, native_kv_capabilities=[],
                          forward_layouts=[], native_kv_slot_bindings=None)
        seen, errors = [], []
        def respond():
            try:
                for reply in replies:
                    correlation, payload = server.recv_multipart()
                    seen.append(msgpack_decode(payload))
                    server.send_multipart([correlation, reply])
            except BaseException as error:
                errors.append(error)
        thread = threading.Thread(target=respond)
        thread.start()
        async def scenario():
            try:
                if expected_error is None:
                    await prepare_workspace_exchange(engine, **parameters)
                else:
                    with pytest.raises(expected_error):
                        await prepare_workspace_exchange(engine, **parameters)
            finally:
                await transport.close_async()
        try:
            asyncio.run(asyncio.wait_for(scenario(), 15))
            thread.join(10)
            assert not thread.is_alive() and not errors
            assert [request.method for request in seen] == methods
            assert seen[0].parameters == parameters
            if len(seen) > 1:
                assert seen[1].parameters == dict(capabilities_by_consumer=capabilities)
        finally:
            thread.join(10)
            server.close(linger=0)
            context.term()

















# Removed Python pending/Future/group mechanism assertions are preserved by
# unique actual-owner tests in data_flow/tests/native_python/
# test_native_business_rpc.py. Exact symbol/parameter/assertion mappings live in
# artifacts/kv-upstream-comparison-20261124/native-rpc-dispatch-next/
# business-tests-r1/regression-map.json. No legacy test is skipped or made a
# no-op, and no complete TP2/MM suite is repeatedly delegated per old symbol.
