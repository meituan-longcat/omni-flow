from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from omni_flow.compute_flow.utils.flow_match import batched_flow_euler_step
from omni_flow.compute_flow.llm import resident_forward_spec as forward_spec
from omni_flow.compute_flow.llm.resident_forward_spec import build_flow_euler_extras


def _transport():
    from omni_flow.compute_flow.llm.backends.sglang import external_forward as sglang_external_forward

    return sglang_external_forward


@pytest.mark.parametrize('separate_loop', [False, True])
def test_external_profiler_reaches_tokenizer_on_engine_loop(separate_loop):
    import asyncio
    import threading
    from unittest.mock import AsyncMock
    runtime = object.__new__(_transport().SglangExternalForwardRuntime)
    async def scenario():
        loop = asyncio.new_event_loop() if separate_loop else asyncio.get_running_loop()
        thread = None
        if separate_loop:
            ready = threading.Event()
            def _run():
                asyncio.set_event_loop(loop)
                loop.call_soon(ready.set)
                loop.run_forever()
            thread = threading.Thread(target=_run, daemon=True)
            thread.start()
            ready.wait(5)
        seen = []
        async def start(**kwargs):
            seen.append(asyncio.get_running_loop())
            assert kwargs['with_stack'] is False and kwargs['record_shapes'] is False
        async def stop():
            seen.append(asyncio.get_running_loop())
        runtime._engine = SimpleNamespace(loop=loop, tokenizer_manager=SimpleNamespace(
            start_profile=AsyncMock(side_effect=start), stop_profile=AsyncMock(side_effect=stop)),
            collective_rpc=lambda *_args, **_kwargs: pytest.fail('must not share inference socket'))
        try:
            body = {'action':'start', 'session':'capture', 'activities':['CPU']}
            await runtime.profiler_control(body)
            await runtime.profiler_control(body)
            await runtime.profiler_control({'action':'stop', 'session':'old'})
            assert runtime._profiler_session == 'capture'
            await runtime.profiler_control({'action':'stop', 'session':'capture'})
            assert runtime._profiler_session is None
            assert seen == [loop, loop]
        finally:
            if separate_loop:
                loop.call_soon_threadsafe(loop.stop)
                thread.join(5)
                loop.close()
    asyncio.run(scenario())


def _spec(transport, **overrides):
    values = {
        "input_ids_meta": {},
        "output_meta": {},
        "slot_ids_meta": {},
        "forward_mode": "extend",
        "batch_size": 2,
        "seq_lens": [5, 3],
        "extend_seq_lens": [2, 3],
        "extend_prefix_lens": [3, 0],
        "req_pool_indices": [0, 1],
        "prefix_slot_ids_meta": {"present": True},
    }
    values.update(overrides)
    from omni_flow.compute_flow.llm.resident_forward_spec import ForwardSpec
    return ForwardSpec(**values)


def test_forward_spec_rejects_unsafe_packed_layouts() -> None:
    transport = _transport()
    _spec(transport).validate()
    with pytest.raises(ValueError, match="unique"):
        _spec(transport, req_pool_indices=[0, 0]).validate()
    with pytest.raises(ValueError, match="extend_len must be positive"):
        _spec(
            transport, seq_lens=[3, 0], extend_seq_lens=[0, 0]
        ).validate()
    with pytest.raises(ValueError, match="prefix_slot_ids_meta is missing"):
        _spec(transport, prefix_slot_ids_meta=None).validate()
    with pytest.raises(ValueError, match="output_rank"):
        _spec(transport, output_rank=-1).validate()
    with pytest.raises(ValueError, match="output_rank"):
        _spec(transport, output_rank=True).validate()


def test_external_extras_recursively_resolve_original_native_capabilities() -> None:
    from omni_flow.data_flow.client.forward import external as native
    tensor = torch.arange(4)
    session = SimpleNamespace(resolve=lambda meta: meta["value"])
    token = native._ACTIVE.set(session)
    try:
        wire = {"nested": [{"tensor": {native.CONSUMERS: [
            {"native_tmp": {}, "value": tensor}]}}], "scalar": 3}
        resolved = native.resolve_values(wire)
        assert resolved["nested"][0]["tensor"] is tensor
        assert resolved["scalar"] == 3
    finally:
        native._ACTIVE.reset(token)


def test_tp_consumer_envelope_selects_independent_original_grants() -> None:
    from omni_flow.data_flow.client.forward import external as native
    tensor = torch.arange(4)
    first = {"native_tmp": {"capability": {"operation": 11}}, "value": tensor}
    second = {"native_tmp": {"capability": {"operation": 12}}, "value": tensor + 1}
    envelope = {native.CONSUMERS: [first, second]}
    token = native._ACTIVE.set(SimpleNamespace(resolve=lambda meta: meta["value"]))
    try:
        torch.testing.assert_close(native.resolve_values(envelope, consumer_index=0), tensor)
        torch.testing.assert_close(native.resolve_values(envelope, consumer_index=1), tensor + 1)
        assert native.select_consumer(envelope, 0) is first
        assert native.select_consumer(envelope, 1) is second
        for invalid in (True, -1, 2):
            with pytest.raises(ValueError, match="outside"):
                native.select_consumer(envelope, invalid)
    finally:
        native._ACTIVE.reset(token)


def test_native_wire_preserves_dtype_strides_and_device_without_pointer() -> None:
    from omni_flow.data_flow.client.forward.external import _wire
    spec = {"dtype": "bf16", "shape": [2, 3], "strides": [5, 1], "offset": 0}
    bundles = [dict(capability=dict(owner=dict(epoch=7, id=9), request=1,
                                    operation=rank + 1, participant=dict(rank=0, component=0)),
                    specs=[spec], read_only=True, device=f"cuda:{rank}") for rank in range(2)]
    wires = [_wire(bundle, 0) for bundle in bundles]
    assert [wire["device"] for wire in wires] == ["cuda:0", "cuda:1"]
    assert all(wire["native_tmp"]["spec"] == spec for wire in wires)
    assert all(wire["native_tmp"]["read_only"] for wire in wires)
    assert all("address" not in str(wire) and "buffer_name" not in wire for wire in wires)


def test_external_tensor_rebuild_requires_active_original_grant() -> None:
    from omni_flow.data_flow.client.forward.external import resolve_tensor
    with pytest.raises(RuntimeError, match="active endpoint"):
        resolve_tensor({"native_tmp": {}})


def test_native_packet_requires_parent_scope_and_declared_devices() -> None:
    from omni_flow.data_flow.client.forward.external import NativeForwardPacket
    with pytest.raises(RuntimeError, match="original native request"):
        import asyncio
        asyncio.run(NativeForwardPacket.create_async(None, {}, ("cpu",), (1,), torch.float32, "cpu"))


def test_external_output_copy_requires_an_exact_shape() -> None:
    from omni_flow.compute_flow.llm.backends.sglang.external_forward_cache import (
        _copy_hidden_states_to_output,
    )

    hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    output = torch.empty(2, 3, dtype=torch.bfloat16)
    _copy_hidden_states_to_output(output, hidden)
    torch.testing.assert_close(output.float(), hidden)

    oversized = torch.empty(3, 3)
    with pytest.raises(RuntimeError, match="output buffer mismatch"):
        _copy_hidden_states_to_output(oversized, hidden)


def test_flow_euler_lowering_is_model_and_modality_neutral() -> None:
    transport = _transport()
    state = torch.ones((2, 3, 2, 2), dtype=torch.float32)
    extras = build_flow_euler_extras(
        {"conditioning": "kept"},
        state=state,
        model_input_key="video_latents",
        model_timestep_key="noise_level",
        sigmas=[[1.0, 0.9], [0.5, 0.4]],
        deltas=[[-0.5, -0.25], [-0.5, -0.4]],
    )
    assert extras[forward_spec.FLOW_EULER_STATE_KEY] is state
    assert extras[forward_spec.FLOW_EULER_MODEL_INPUT_KEY] == "video_latents"
    assert extras[forward_spec.FLOW_EULER_MODEL_TIMESTEP_KEY] == "noise_level"
    assert extras["conditioning"] == "kept"


def test_common_flow_euler_step_supports_ragged_state_axes() -> None:
    transport = _transport()
    state = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    velocity = torch.ones_like(state)

    result = batched_flow_euler_step(
        state, velocity, [-0.25, -0.5]
    )

    torch.testing.assert_close(
        result,
        state + torch.tensor([-0.25, -0.5]).reshape(2, 1, 1),
    )


def test_flow_euler_lowering_rejects_ambiguous_wire_contracts() -> None:
    transport = _transport()
    state = torch.ones((2, 4))
    with pytest.raises(ValueError, match=r"\[steps, batch\]"):
        build_flow_euler_extras(
            {},
            state=state,
            model_input_key="latents",
            sigmas=[[1.0]],
            deltas=[[-0.5]],
        )
    with pytest.raises(ValueError, match="reserved keys"):
        build_flow_euler_extras(
            {forward_spec.FLOW_EULER_STATE_KEY: state},
            state=state,
            model_input_key="latents",
            sigmas=[[1.0, 1.0]],
            deltas=[[-0.5, -0.5]],
        )
    with pytest.raises(ValueError, match="model keys.*reserved"):
        build_flow_euler_extras(
            {},
            state=state,
            model_input_key=forward_spec.FLOW_EULER_STATE_KEY,
            sigmas=[[1.0, 1.0]],
            deltas=[[-0.5, -0.5]],
        )
    with pytest.raises(ValueError, match="model-owned keys"):
        build_flow_euler_extras(
            {"latents": state},
            state=state,
            model_input_key="latents",
            sigmas=[[1.0, 1.0]],
            deltas=[[-0.5, -0.5]],
        )
    with pytest.raises(ValueError, match=r"\[steps, batch\]"):
        build_flow_euler_extras(
            {},
            state=state,
            model_input_key="latents",
            sigmas=[1.0],
            deltas=[[-0.5, -0.5]],
        )


def test_external_forward_numerical_callback_does_not_resolve_or_claim_resources() -> None:
    from omni_flow.compute_flow.llm.backends.sglang.external_forward_cache import RequestCache
    callback = RequestCache._external_forward_compute_impl.__func__.__code__
    assert "inference_mode" in callback.co_names
    assert "synchronize" in callback.co_names
    assert not {"resolve_tensor", "resolve_values", "NativeWorkerForward", "NativeTensorSession"}.intersection(callback.co_names)


def _native_external_startup(monkeypatch, *, kv_enabled=False, device="cpu"):
    # Startup parameter projection only. Real Client/receipt/fence behavior is
    # exercised by test_native_external_forward, never by these sentinels.
    import sys
    from omni_flow.compute_flow.llm.backends.sglang.external_forward_cache import RequestCache
    calls = []
    def bind(*args):
        calls.append(args)
        return (lambda **kwargs: None), (lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, "omni_flow_data_flow_v2_native", SimpleNamespace(
        bind_external_worker_endpoints=bind,
        bind_external_release_endpoints=lambda *args: ((lambda **kwargs: None), (lambda **kwargs: None))))
    monkeypatch.setattr(RequestCache, "get_instance", classmethod(lambda cls: SimpleNamespace(
        enable_omni_kv_cache=kv_enabled, params_manager=SimpleNamespace(_native_client=object()))))
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=SimpleNamespace(device=device)))
    monkeypatch.setattr("sglang.srt.runtime_context.get_parallel", lambda: SimpleNamespace(tp_rank=0))
    RequestCache.register_scheduler_endpoints(scheduler)
    return scheduler, calls


def test_shared_adapter_exposes_canonical_scheduler_endpoint(monkeypatch) -> None:
    scheduler, calls = _native_external_startup(monkeypatch)
    assert callable(scheduler.external_forward_ping)
    assert callable(scheduler.external_forward)
    assert callable(scheduler.external_workspace_prepare)
    assert len(calls) == 1 and calls[0][1:4] == (0, "cpu", False)


@pytest.mark.parametrize("by_rank", [{"0": [1]}, {"0": [1], "1": []}])
def test_incomplete_rank_map_never_starts_partial_collective(monkeypatch, by_rank):
    # Rank validation moved from the old runtime.forward SDK hook into the
    # original native prepared endpoint. Exercise that actual preflight with
    # full MM-issued capabilities; no partial numerical callback may start.
    import asyncio
    import omni_flow_data_flow_v2_native as native
    from omni_flow.data_flow.tests.native_python import test_native_client as base
    from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
    from omni_flow.data_flow.client.resources import DataFlowV2Resources
    from omni_flow.utils.native_runtime.asyncio import call_native
    assert base.native is not None and base.daemon_binary is not None, (
        'native rank-map test requires matched OMNI_FLOW_V2_DAEMON/native build')
    def configure(config):
        config['pools'].append(dict(name='prepared_outputs', slots=64, page_bytes=64,
                                    storage=dict(medium='host')))
        config.setdefault('pool_domains', {})['prepared_outputs'] = 'tmp'
    with base.fixture(configure=configure, metadata_mode='local') as (client, _config):
        manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                      model='rank-map-preflight', revision='v1')
        request = client.begin_request('rank-map-preflight')
        called = []
        def partial_collective(*args):
            called.append(args)
            pytest.fail('partial collective')
        prepare, _forward = native.bind_external_worker_endpoints(client, 0, 'cpu', False,
            partial_collective, partial_collective, None)
        async def scenario():
            workspace = await PreparedForwardWorkspace.create_async((manager, request),
                ['cpu', 'cpu'], 1024, 64, 0,
                executor=native.NativeBusinessSession().export_native_executor())
            before = base.call(client, 'health')['tmp_used_bytes']
            receipt = prepare(capabilities_by_consumer=workspace.peer_caps,
                native_kv_capabilities=[], forward_layouts=[],
                native_kv_slot_bindings={'page_size': 4, 'canonical': [1], 'by_rank': by_rank})
            assert receipt.done(), 'pure native preflight must reject before IO admission'
            with pytest.raises(ValueError, match='slot mapping|rank slot'):
                await call_native(receipt.wait_async, native.NativeCompletionPort)
            assert called == []
            assert base.call(client, 'health')['tmp_used_bytes'] == before
            await workspace.close_async()
            await manager.close_resources_async()
            assert base.call(client, 'health')['tmp_used_bytes'] == 0
        asyncio.run(scenario())
        client.end_request_named('rank-map-preflight')


def test_external_releases_share_one_native_rpc_owner():
    import asyncio
    import threading
    import time
    import zmq
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.managers.io_struct import RpcReqOutput, msgpack_encode, msgpack_decode
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
    context = zmq.Context()
    socket, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
    server.setsockopt(zmq.RCVTIMEO, 10000)
    server.bind('inproc://external-release-owner')
    socket.connect('inproc://external-release-owner')
    transport = NativeRpcSocket(native, socket)
    runtime = object.__new__(_transport().SglangExternalForwardRuntime)
    runtime._engine = SimpleNamespace(server_args=SimpleNamespace(pp_size=1),
        _native_rpc_transport=transport,
        collective_rpc=lambda *_a, **_kw: pytest.fail('must share the original native actor'))
    methods = ['external_forward', 'external_forward_release'] * 8
    calls, correlations, threads, errors = [], [], set(), []
    def respond():
        try:
            for _ in methods:
                correlation, payload = server.recv_multipart()
                request = msgpack_decode(payload)
                assert request.method == 'external_forward_release'
                assert not request.rpc_stage_local
                correlations.append(correlation)
                threads.add(threading.get_ident())
                calls.append(request.parameters['capabilities'][0])
                time.sleep(.002)
                server.send_multipart([correlation, msgpack_encode(RpcReqOutput(success=True, message=''))])
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=respond)
    worker.start()
    async def scenario():
        try:
            original = transport._actor
            await asyncio.gather(*(runtime.release_native_kv_async([method]) for method in methods))
            assert transport._actor is original
        finally:
            await transport.close_async()
    try:
        asyncio.run(asyncio.wait_for(scenario(), 15))
        worker.join(10)
        assert not worker.is_alive() and not errors
        assert len(threads) == 1 and threading.get_ident() not in threads
        assert len(calls) == 16 and sorted(calls) == sorted(methods)
        assert len(set(correlations)) == 16
    finally:
        worker.join(10)
        server.close(linger=0)
        context.term()


def test_external_rpc_cancellation_waits_for_physical_callback():
    import asyncio
    import threading
    import zmq
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.managers.io_struct import RpcReqOutput, msgpack_encode, msgpack_decode
    from omni_flow.utils.native_runtime.zmq_rpc import NativeRpcSocket
    context = zmq.Context()
    socket, server = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
    server.setsockopt(zmq.RCVTIMEO, 10000)
    server.bind('inproc://external-release-cancel')
    socket.connect('inproc://external-release-cancel')
    transport = NativeRpcSocket(native, socket)
    runtime = object.__new__(_transport().SglangExternalForwardRuntime)
    runtime._engine = SimpleNamespace(server_args=SimpleNamespace(pp_size=1),
        _native_rpc_transport=transport)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    errors = []
    def respond():
        try:
            correlation, payload = server.recv_multipart()
            request = msgpack_decode(payload)
            assert request.method == 'external_forward_release' and request.parameters == {'capabilities': []}
            entered.set()
            assert release.wait(10), 'physical original peer reply was not released'
            server.send_multipart([correlation, msgpack_encode(RpcReqOutput(success=True, message=''))])
            finished.set()
        except BaseException as error:
            errors.append(error)
    worker = threading.Thread(target=respond)
    worker.start()
    async def scenario():
        task = asyncio.create_task(runtime.release_native_kv_async([]))
        try:
            while not entered.is_set():
                if task.done():
                    await task
                    raise AssertionError('request returned before original peer accepted it')
                await asyncio.sleep(.001)
            task.cancel()
            await asyncio.sleep(.02)
            assert not task.done() and not finished.is_set(), 'cancel returned before the original socket physically drained'
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert finished.is_set()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await transport.close_async()
    try:
        asyncio.run(asyncio.wait_for(scenario(), 15))
        worker.join(10)
        assert not worker.is_alive() and not errors
    finally:
        release.set()
        worker.join(10)
        server.close(linger=0)
        context.term()


def test_borrowed_wire_preserves_complete_serialized_protocol():
    import pickle
    transport = _transport()
    caps = [{"owner": {"epoch": 1, "id": 2}, "request": 3, "operation": 4,
             "participant": {"rank": rank, "component": component}}
            for rank in range(2) for component in range(144)]
    spec = _spec(transport, native_kv_capabilities=caps,
                 native_kv_slot_bindings={"page_size": 4, "canonical": [1, 2],
                                          "by_rank": {"0": [1, 2], "1": [4, 5]}})
    wire = spec.to_wire()
    remote = pickle.loads(pickle.dumps(wire))
    assert remote == spec.to_dict()
    remote['native_kv_capabilities'][0]['operation'] = 99
    assert spec.native_kv_capabilities[0]['operation'] == 4


def test_prepared_forward_spec_requires_one_ownership_protocol():
    transport=_transport()
    anchor={"owner":{"epoch":1,"id":1},"request":1,"operation":2,
            "participant":{"rank":1,"component":0}}
    valid=dict(native_kv_retained=True,native_kv_workspaces=[anchor],native_kv_slot_bindings={})
    _spec(transport,**valid).validate()
    with pytest.raises(ValueError,match="exclusive retained"):
        _spec(transport,**dict(valid,native_kv_capabilities=[anchor])).validate()
    with pytest.raises(ValueError,match="exclusive retained"):
        _spec(transport,**dict(valid,native_kv_retained=False)).validate()
    # A tensor workspace can accompany engine-owned KV. Worker admission
    # separately requires original capabilities when external KV is enabled.
    _spec(transport,**dict(valid,native_kv_slot_bindings=None)).validate()


def test_prepared_forward_serializes_pack_through_readback(monkeypatch):
    import asyncio
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.gates import KeyedGate
    from omni_flow.utils.native_runtime import asyncio as bridge_asyncio
    runtime = object.__new__(_transport().SglangExternalForwardRuntime)
    runtime._loaded, runtime._model_config = True, {"hidden_size": 1}
    runtime._tp_size, runtime._device = 1, torch.device('cpu')
    runtime._tp_devices, runtime._output_rank = ('cpu',), 0
    runtime._startup_probe_pending = False
    runtime._rpc_session = native.NativeBusinessSession()
    runtime._rpc_gate = KeyedGate(native)
    runtime._workspace_transport = lambda: {"transport": "native"}
    events = []
    lock = asyncio.Lock()
    async def fake_call_native(op, port, **kwargs):
        async with lock:
            events.append(('forward', kwargs['parameters']['output_rank'], kwargs['transport']))
            await asyncio.sleep(.01)
            return torch.zeros(1, 1)
    monkeypatch.setattr(bridge_asyncio, "call_native", fake_call_native)
    class Workspace:
        _native = SimpleNamespace(forward_async=object())
    async def scenario():
        async def forward():
            await runtime.forward_async(input_ids=torch.ones(1, dtype=torch.int32),
                seq_lens=[1], extend_prefix_lens=[0], extend_seq_lens=[1],
                slot_ids=torch.zeros(1, dtype=torch.int64), req_pool_indices=[0],
                native_kv_retained=True, native_kv_slot_bindings={"page_size": 1, "canonical": [0], "by_rank": {"0": [0]}},
                prepared_workspace=Workspace())
        await asyncio.gather(forward(), forward())
    asyncio.run(scenario())
    assert events == [('forward', 0, 'native')] * 2


def test_external_kv_requirement_is_bound_once_to_native_prepare(monkeypatch):
    scheduler, calls = _native_external_startup(monkeypatch, kv_enabled=True)
    assert calls[0][3] is True
    # Empty original-capability rejection is tested in the real native endpoint
    # fixture, not in a Python coroutine that could bypass import accounting.
    assert callable(scheduler.external_workspace_prepare)


def test_external_forward_keeps_reconstructed_ipc_inputs():
    from omni_flow.compute_flow.llm.backends.sglang.external_forward_cache import RequestCache
    adapter = object.__new__(RequestCache)
    inputs = {"audio": object()}
    batch = SimpleNamespace(_omni_external_forward=True, request_cache_input=inputs)
    adapter.read_from_request_cache_wrapper(batch)
    assert batch.request_cache_input is inputs


def test_external_adapter_rejects_ordinary_generation_batches():
    from omni_flow.compute_flow.llm.backends.sglang.external_forward_cache import RequestCache
    adapter = object.__new__(RequestCache)
    with pytest.raises(RuntimeError, match="external-forward batches"):
        adapter.read_from_request_cache_wrapper(SimpleNamespace())


def test_external_worker_has_no_python_claim_or_finish_hooks():
    from omni_flow.compute_flow.llm.backends.sglang.external_forward_cache import RequestCache
    # The actual ModelRunner wrapper now checks the typed EndpointScope in its
    # native bounded driver. Retired callbacks must not remain a second owner.
    assert not hasattr(RequestCache, "begin_native_forward")
    assert not hasattr(RequestCache, "finish_native_forward")
    assert not hasattr(RequestCache, "_external_forward_impl")


def test_workspace_startup_binds_actual_unindexed_cuda_device(monkeypatch):
    import sys
    import torch
    from omni_flow.compute_flow.llm.backends.sglang.external_forward_cache import RequestCache
    client = object()
    captured = []
    def bind(*args):
        captured.append(args)
        return object(), object()
    fake = SimpleNamespace(bind_external_worker_endpoints=bind,
        bind_external_release_endpoints=lambda *args: (object(), object()))
    monkeypatch.setitem(sys.modules, "omni_flow_data_flow_v2_native", fake)
    monkeypatch.setattr(RequestCache, "get_instance", classmethod(lambda cls: SimpleNamespace(
        params_manager=SimpleNamespace(_native_client=client), enable_omni_kv_cache=True)))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr("sglang.srt.runtime_context.get_parallel", lambda: SimpleNamespace(tp_rank=1))
    scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=SimpleNamespace(device="cuda")))
    RequestCache.register_scheduler_endpoints(scheduler)
    assert captured[0][:4] == (client, 1, "cuda:1", True)
    assert scheduler.external_workspace_prepare is not scheduler.external_forward


def test_retained_worker_requires_explicit_native_scope_before_compute(monkeypatch):
    import sys
    from unittest.mock import Mock
    from omni_flow.data_flow.client.forward import NativeWorkerForward
    class Scope:
        pass
    monkeypatch.setitem(sys.modules, 'omni_flow_data_flow_v2_native',
                        SimpleNamespace(NativeEndpointScope=Scope))
    client = Mock()
    with pytest.raises(TypeError, match='explicit native completion scope'):
        NativeWorkerForward(client, [], device='cpu', rank=0, retained=True,
                            prepared_capability=[{'anchor': 1}, {'anchor': 2}])
    client.claim_workspace_forward.assert_not_called()
    client.begin_retained_forward.assert_not_called()


def test_prepared_endpoint_rejects_legacy_attach_before_mm():
    from unittest.mock import Mock
    from omni_flow.data_flow.client.forward.external import NativeTensorSession
    client = Mock()
    session = NativeTensorSession(client, 'cpu', prepared_only=True)
    with pytest.raises(ValueError, match='request-prepared'):
        session.resolve({'native_tmp': {'capability': {}, 'prepared': False}})
    assert not client.mock_calls


@pytest.mark.parametrize('bad_ack', [False, True])
def test_resident_forward_uses_native_schema_and_original_group(bad_ack):
    """Fault the original pipe ACK after the real parent MM/pack transaction.

    These children deliberately implement only the peer protocol so this test
    can corrupt completion. Real worker/Registry/Tensor fences are covered by
    test_native_resident_service.py. A corrupt ACK must retain the parent MM
    owner; child EOF/reap below is OS isolation and cannot authorize release.
    """
    import asyncio
    import json
    import sys
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.asyncio import call_native_owned
    from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
    from omni_flow.data_flow.client.resources import DataFlowV2Resources, _spec
    from omni_flow.data_flow.tests.native_python import test_native_client as base
    assert base.native is not None and base.daemon_binary is not None, (
        'real parent workspace test requires matched OMNI_FLOW_V2_DAEMON/native build')

    def configure(config):
        config['pools'].append(dict(name='prepared_outputs', slots=64, page_bytes=64,
                                    storage=dict(medium='host')))
        config.setdefault('pool_domains', {})['prepared_outputs'] = 'tmp'

    # Original transport is real. Only the reply bytes are fault injection;
    # no fake Future, Group handle, allocation or parent receipt is supplied.
    worker_template = r"""
import json, struct, sys
expected = EXPECTED
ack = ACK
reader, writer = sys.stdin.buffer, sys.stdout.buffer
sequence = 0
while True:
    header = reader.read(16)
    if not header:
        break
    assert len(header) == 16
    version, current, length = struct.unpack('<IQI', header)
    sequence += 1
    assert version == 1 and current == sequence and length <= 65536
    payload = reader.read(length)
    assert len(payload) == length
    message = json.loads(payload)
    assert message['version'] == 1 and message['command'] == 'forward'
    assert message['arguments'] == {'spec': expected}
    writer.write(struct.pack('<IQI', version, current, len(ack)) + ack)
    writer.flush()
"""
    with base.fixture(configure=configure, metadata_mode='local') as (client, _config):
        manager = DataFlowV2Resources(client, {'cpu': dict(weight='cpu', tmp='prepared_outputs')},
                                      model='resident-forward-wire', revision='v1')
        request = client.begin_request('resident-forward-wire')
        async def scenario():
            workspace = await PreparedForwardWorkspace.create_async((manager, request),
                ['cpu', 'cpu'], 1024, 64, 0,
                executor=native.NativeBusinessSession().export_native_executor())
            values = dict(input_ids=torch.tensor([1], dtype=torch.int64),
                slot_ids=torch.tensor([0], dtype=torch.int32), extras={},
                input_embeds=None, prefix_slot_ids=None)
            packed, output = await workspace.pack_async(values, (1, 4), torch.float32)
            expected = dict(input_ids_meta=packed['input_ids'],
                slot_ids_meta=packed['slot_ids'], model_extras={},
                input_embeds_meta=None, prefix_slot_ids_meta=None, output_meta=output,
                forward_mode='extend', seq_lens=[1], extend_seq_lens=[1],
                extend_prefix_lens=[0], req_pool_indices=[0], capture_hidden_mode='all',
                rid='row', output_rank=0, native_kv_workspaces=workspace.input_caps,
                native_kv_retained=True, native_kv_slot_bindings=None,
                native_kv_capabilities=[], prepared_layout_index=None, batch_size=1)
            worker = worker_template.replace('EXPECTED', repr(expected)).replace(
                'ACK', repr(json.dumps(dict(version=1, completed=not bad_ack)).encode()))
            group = native.NativeComputeGroup(sys.executable,
                [['-u', '-c', worker] for _ in range(2)], 2, 65536)
            parameters = dict(forward_mode='extend', seq_lens=[1], extend_seq_lens=[1],
                extend_prefix_lens=[0], req_pool_indices=[0], capture_hidden_mode='all',
                rid='row', output_rank=0, native_kv_retained=True,
                native_kv_slot_bindings=None)
            try:
                pending = call_native_owned(workspace._native.forward_async,
                    native.NativeCompletionPort, group=group, tp_size=2, values=values,
                    output_spec=_spec((1, 4), torch.float32), parameters=parameters)
                if bad_ack:
                    with pytest.raises(native.NativeQuarantined, match='completion envelope'):
                        await pending
                    with pytest.raises(native.NativeQuarantined):
                        await manager.release_tmp_cache_async(request)
                    assert base.call(client, 'health')['tmp_used_bytes'] > 0
                else:
                    result = await pending
                    assert tuple(result.shape) == (1, 4) and result.dtype == torch.float32
                    del result
                    await workspace.close_async()
                    await manager.close_resources_async()
                    assert base.call(client, 'health')['tmp_used_bytes'] == 0
            finally:
                assert await call_native_owned(group.close_async, native.NativeCompletionPort) == [0, 0]
        asyncio.run(scenario())
        if not bad_ack:
            client.end_request_named('resident-forward-wire')
