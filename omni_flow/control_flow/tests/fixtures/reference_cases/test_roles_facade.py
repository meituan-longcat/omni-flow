from __future__ import annotations

import asyncio
import concurrent.futures
import base64
from contextlib import asynccontextmanager
import inspect
import os
import threading
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.roles import (
    CancelReceipt,
    CancelReceiptState,
)
from omni_flow.control_flow.graph import compile_graph
from omni_flow.control_flow.graph.graph_parser import (
    Dependency,
    BatchingStrategyInfo,
    Graph,
    GraphCallNode,
    InterfaceNode,
)
from omni_flow.control_flow.protocol import (
    PathToken,
    RequestKey,
    ResultKind,
    TerminalStatus,
    make_result,
    make_system_finish,
    delivery_id,
    event_id,
)
from omni_flow.control_flow.protocol.events import DataEvent
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.data_flow.media_blob import (
    LocalizedMediaUri,
    MediaBlobRef,
    MediaBlobStore,
    read_media_bytes,
)
from omni_flow.control_flow.roles import (
    GraphCallResult,
    RequestMeta,
    RoleImpl,
)
from omni_flow.control_flow.roles.role import (
    _AllocationInfoAdapter,
    _ServiceRouteResolver,
    _TensorMetaAdapter,
    _RequestResourceReleaseGate,
)
from omni_flow.control_flow.roles.cancellation import (
    ActivationCancelProbe,
    CancelHookInvoker,
    InterfaceCancelContext,
    bind_cancel_hook,
)
from omni_flow.control_flow.support import ContinueBatchingManager
from omni_flow.control_flow.transport import (
    AdapterRegistry,
    HandlerSet,
    ROUTE_CANCEL_GRAPH_CALL,
    ZmqTransport,
)
from omni_flow.control_flow import timeline


def _release_state(role, request):
    matches = [
        (gate, flight)
        for gate, flight in role._request_resource_release_flights.get(request.session_id, {}).items()
        if gate.request == request
    ]
    assert len(matches) == 1
    return matches[0]


def test_activation_cancel_probe_collapses_active_checks_and_pins_cancelled():
    request = RequestKey("session", "gc")
    checks = []

    def checker(item):
        checks.append(item)
        return len(checks) > 1

    probe = ActivationCancelProbe(checker, active_cache_ms=1000)
    assert probe(request) is False
    assert probe(request) is False
    assert checks == [request]

    probe.mark_cancelled(request)
    assert probe(request) is True
    assert checks == [request]


def test_cancel_hook_invoker_propagates_owner_cancellation_and_wakes_waiters():
    async def run():
        entered = asyncio.Event()

        class Target:
            async def cancel_generate(self, context):
                entered.set()
                await asyncio.Event().wait()

        invoker = CancelHookInvoker()
        context = InterfaceCancelContext(
            RequestKey("session", "gc"), "cancel", "stop", "worker", "generate"
        )
        hook = bind_cancel_hook(Target(), "generate")
        owner = asyncio.create_task(invoker.invoke(hook, context))
        await entered.wait()
        waiter = asyncio.create_task(invoker.invoke(hook, context))
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        result = await asyncio.wait_for(waiter, 1.0)
        assert not result.ok
        assert not invoker._running

    asyncio.run(run())


def test_cancel_hook_invoker_keeps_async_hook_on_event_loop_thread():
    async def run():
        event_loop_thread = threading.get_ident()
        called_from = []

        class Target:
            async def cancel_generate(self, context):
                called_from.append(threading.get_ident())
                # Async business hooks retain their explicit owner-loop thread.
                assert asyncio.get_event_loop() is asyncio.get_running_loop()

        context = InterfaceCancelContext(
            RequestKey("session", "gc"), "cancel", "stop", "worker", "generate"
        )
        result = await CancelHookInvoker().invoke(
            bind_cancel_hook(Target(), "generate"), context
        )
        assert result.ok
        assert called_from == [event_loop_thread]

    asyncio.run(run())


@dataclass
class _Plan:
    graph_call_nodes: dict
    interface_nodes: dict
    nodes: set

    @staticmethod
    def input_devices(_node, _group):
        return {}






class _MemoryManager:
    supports_media = False
    def __init__(self):
        self.lifecycle = []
        self.releases = []
        self.finalizations = 0
        self.stops = 0

    async def session_global_params_lifecycle_async(self, **kwargs):
        self.lifecycle.append(kwargs)
        return True

    async def release_tmp_cache_async(self, gc_id, session_id):
        self.releases.append((gc_id, session_id))

    def global_params_final_handle(self):
        self.finalizations += 1

    async def stop_async(self):
        self.stops += 1

    def get_real_tensor(self, value):
        return value


class _Parser:
    def get_reachable_nodes_for_graph_call(self, role, name):
        return ["kv_cache"], []


class _CancelRegistry:
    """Small synchronous stand-in for the Redis cancellation index."""

    ip = "127.0.0.1"
    port = 7000

    def __init__(self):
        self.active = set()
        self.marked = set()
        self.endpoints = []
        self.events = []

    def register_cancel_graph_call(self, session_id, gc_id):
        self.events.append(("register_graph", session_id, gc_id))
        self.marked.discard((session_id, gc_id))
        self.active.add((session_id, gc_id))

    def remove_cancel_graph_call(self, session_id, gc_id):
        self.events.append(("remove_graph", session_id, gc_id))
        self.active.discard((session_id, gc_id))

    async def get_cancel_graph_calls_async(self, session_id, gc_id=None):
        return self.get_cancel_graph_calls(session_id, gc_id)

    async def mark_cancelled_graph_calls_async(self, session_id, gc_ids):
        self.mark_cancelled_graph_calls(session_id, gc_ids)

    async def get_cancel_interfaces_async(self, session_id, gc_id=None):
        return self.get_cancel_interfaces(session_id, gc_id)

    def get_cancel_graph_calls(self, session_id, gc_id=None):
        self.events.append(("get_graphs", session_id, gc_id))
        return sorted(
            candidate_gc_id for candidate_session, candidate_gc_id in self.active
            if candidate_session == session_id
            and (gc_id is None or candidate_gc_id == gc_id)
        )

    def mark_cancelled_graph_calls(self, session_id, gc_ids):
        self.events.append(("mark", session_id, tuple(gc_ids)))
        self.marked.update((session_id, gc_id) for gc_id in gc_ids)

    def is_cancelled_graph_call(self, session_id, gc_id):
        return (session_id, gc_id) in self.marked

    def register_cancel_interface(
        self, session_id, gc_id, interface, route_path,
    ):
        endpoint = {
            "session_id": session_id,
            "gc_id": gc_id,
            "role": "worker",
            "ip": self.ip,
            "port": self.port,
            "ipc_path": None,
            "interface": interface,
            "route_path": route_path,
        }
        self.events.append(("register_interface", session_id, gc_id, interface))
        if endpoint not in self.endpoints:
            self.endpoints.append(endpoint)
        return self.is_cancelled_graph_call(session_id, gc_id)

    def get_cancel_interfaces(self, session_id, gc_id=None):
        self.events.append(("get_interfaces", session_id, gc_id))
        return [
            endpoint for endpoint in self.endpoints
            if endpoint["session_id"] == session_id
            and (gc_id is None or endpoint["gc_id"] == gc_id)
        ]




def _metadata_role(memory_manager=None):
    """Native Role owners for tests which never execute a compiled graph."""
    plan = _Plan(graph_call_nodes={"entry.graph_call.generate": object()},
                 interface_nodes={}, nodes={"entry.graph_call.generate"})
    role = RoleImpl("entry", "", _compiled_plans={"generate": plan},
                    memory_manager=memory_manager, _test_mode=True)
    role.graph_parsers = {"generate": _Parser()}
    if memory_manager is not None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            role._ensure_native_lifecycle()
    return role


def _resource_role(memory_manager):
    # These tests exercise resource ownership directly, without graph execution.
    # Use the native coordinator fixture instead of a fake Python engine.
    from omni_flow.control_flow.tests.test_resource_admission import _resource_role as build
    return build(memory_manager)


def test_request_meta_uses_canonical_gc_id_and_serializes_it():
    meta = RequestMeta(session_id="s", gc_id="g")
    assert meta.gc_id == "g"
    assert meta.request_key == RequestKey("s", "g")
    assert meta.to_dict()["gc_id"] == "g"
    meta.gc_id = "other"
    assert meta.request_key == RequestKey("s", "other")


def test_graph_call_result_releases_exactly_once():
    calls = []
    result = GraphCallResult(True, "s", "g", resource_free_fn=calls.append)
    result.release()
    result.release()
    assert calls == [result]
    assert result.to_dict() == {
        "success": True,
        "kind": "wait",
        "session_id": "s",
        "gc_id": "g",
        "wait_outputs_or": {},
        "finish_flags_or": {},
        "error": None,
    }








def test_idle_request_resource_release_does_not_block_role_event_loop():
    async def run():
        entered = asyncio.Event()
        allowed = asyncio.Event()

        class BlockingMemory(_MemoryManager):
            async def release_tmp_cache_async(self, gc_id, session_id):
                entered.set()
                assert await asyncio.wait_for(allowed.wait(), 1.0)
                await super().release_tmp_cache_async(gc_id, session_id)

        memory = BlockingMemory()
        role = _resource_role(memory)
        request = RequestKey("session", "nonblocking-release")
        release = asyncio.create_task(
            role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        )
        while not entered.is_set():
            await asyncio.sleep(0)

        # The blocking MM call is in a worker thread, so this loop turn must
        # remain available before that call is allowed to finish.
        ticked = False

        def tick():
            nonlocal ticked
            ticked = True

        asyncio.get_running_loop().call_soon(tick)
        await asyncio.sleep(0)
        assert ticked
        assert not release.done()

        allowed.set()
        await release
        assert memory.releases == [("nonblocking-release", "session")]

    asyncio.run(run())


def test_request_resource_release_is_singleflight_for_one_idle_epoch():
    async def run():
        entered = asyncio.Event()
        allowed = asyncio.Event()

        class BlockingMemory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = 0

            async def release_tmp_cache_async(self, gc_id, session_id):
                self.calls += 1
                if self.calls == 1:
                    entered.set()
                    assert await asyncio.wait_for(allowed.wait(), 1.0)
                await super().release_tmp_cache_async(gc_id, session_id)

        memory = BlockingMemory()
        role = _resource_role(memory)
        request = RequestKey("multi-epoch-session", "stable-rid")
        gate = _RequestResourceReleaseGate(request)

        first = asyncio.create_task(role._release_idle_request_resources_async(gate))
        assert await asyncio.wait_for(entered.wait(), 0.5)
        overlapping = asyncio.create_task(
            role._release_idle_request_resources_async(gate)
        )
        await asyncio.sleep(0.02)
        assert memory.calls == 1

        allowed.set()
        await asyncio.gather(first, overlapping)
        assert memory.releases == [(request.gc_id, request.session_id)]

        # Terminal cleanup joins the same generation's completed idle release.
        await role._release_terminal_resources(gate)
        assert memory.releases == [(request.gc_id, request.session_id)]

        # Terminal cleanup belongs to that same context generation as well.
        await role._release_terminal_resources(gate)
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert not role._request_resource_release_flights

        # A new graph-context generation gets a distinct gate even when its
        # stable RequestKey is reused. A delayed callback holding the old gate
        # cannot release this new generation.
        next_gate = _RequestResourceReleaseGate(request)
        await role._release_idle_request_resources_async(next_gate)
        assert memory.releases == [
            (request.gc_id, request.session_id),
            (request.gc_id, request.session_id),
        ]
        gate, flight = _release_state(role, request)
        assert gate is next_gate
        assert flight.done()

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_context_gate_releases_each_idle_epoch_and_fences_delayed_finalizer():
    async def run():
        memory = _MemoryManager()
        role = _resource_role(memory)
        request = RequestKey("stable-session", "stable-gc")
        old_gate = _RequestResourceReleaseGate(request)

        await role._release_idle_request_resources_async(old_gate)
        await role._release_idle_request_resources_async(old_gate)
        assert memory.releases == [
            (request.gc_id, request.session_id),
            (request.gc_id, request.session_id),
        ]

        # Admission consumes only the process-wide barrier entry. The old
        # context keeps its completed generation gate for delayed callbacks.
        await role._await_session_request_resource_release_flights(request.session_id)
        new_gate = _RequestResourceReleaseGate(request)
        await role._release_idle_request_resources_async(new_gate)
        assert len(memory.releases) == 3

        # The old terminal finalizer must join old_gate, not infer generation
        # from the reused RequestKey and release the new allocation epoch.
        await role._release_terminal_resources(old_gate)
        assert len(memory.releases) == 3
        await role._release_terminal_resources(new_gate)
        assert len(memory.releases) == 3
        assert not role._request_resource_release_flights
        assert not role._resource_cleanup_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))








def test_cancel_marks_tombstone_before_one_remote_endpoint_snapshot():
    async def run():
        registry = _CancelRegistry()
        registry.active.add(("s", "g"))
        registry.endpoints.append({
            "session_id": "s",
            "gc_id": "g",
            "role": "worker",
            "ip": "10.0.0.9",
            "port": 9009,
            "ipc_path": "/tmp/worker.sock",
            "interface": "generate",
            "route_path": ROUTE_CANCEL_GRAPH_CALL,
        })
        sent = []

        class HttpServer:
            async def send_request(self, **kwargs):
                assert ("s", "g") in registry.marked
                sent.append(kwargs)
                return {
                    "result": {"success": True, "cancelled_gc_ids": ["g"]},
                    "error": None,
                }

        role = _metadata_role()
        role.server_register = registry
        role.http_server = HttpServer()

        cancelled = await role.cancel_graph_call(
            "s", "g", cancel_id="cancel-1", reason="stop",
        )

        assert cancelled == ["g"]
        event_names = [event[0] for event in registry.events]
        assert event_names == ["get_graphs", "mark", "get_interfaces"]
        assert sent[0]["path"] == ROUTE_CANCEL_GRAPH_CALL
        assert sent[0]["json_data"] == {
            "session_id": "s",
            "gc_id": "g",
            "interface": "generate",
            "cancel_id": "cancel-1",
            "reason": "stop",
            "wait_for_drain": False,
        }
        assert len(sent) == 1

    asyncio.run(run())


def test_role_lifecycle_and_protocol_capability_gate():
    checked = []
    role = _metadata_role()
    role._capability_checker = lambda versions: checked.append(versions) or True
    role.start()
    assert role.is_alive()
    assert checked == []
    role.stop()
    assert role.is_alive()




async def _verify_native_capabilities(compatible):
    from omni_flow.control_flow_rust.sdk.transport_zmq import ZmqServer
    from omni_flow.control_flow.protocol import PROTOCOL_VERSION
    servers, probed = {}, []
    role = None
    try:
        for name in ('worker', 'memory_manager_collision', 'metrics'):
            server = ZmqServer(host='127.0.0.1', port=0, role_name=name)
            def status(_body, name=name):
                probed.append(name)
                return {'capabilities': [PROTOCOL_VERSION] if compatible or name != 'worker' else []}
            server.register_route('/_role_status_', status)
            server.start()
            servers[name] = server
        registry = _CancelRegistry()
        registry.get_all_roles = lambda: {
            name: {'one': SimpleNamespace(ip='127.0.0.1', port=server.get_actual_port(), ipc_path=None)}
            for name, server in servers.items()
        }
        extra = GraphCallNode(role='memory_manager_collision', call_name='unused')
        extra_plan = compile_graph(Graph(roles=['memory_manager_collision'],
            graph_call_nodes={extra.full_name: extra}, interface_nodes={}, all_nodes=[extra]))
        class Worker(RoleImpl):
            async def double(self, meta, inputs):
                return {'answer': inputs['request'] * 2}
        role = Worker('worker', '', _compiled_plans={'run': _real_plan(), 'extra': extra_plan},
            http_server=SimpleNamespace(worker_loop=asyncio.get_running_loop(), stop=lambda: None),
            service_registry=registry, _test_mode=True)
        if compatible:
            handle = await role.start_graph_call('run', 'capabilities', {'request': 3}, cancel_pre_call=False)
            results = await handle.drain()
            assert results[0].wait_outputs_or == {'answer': 6}
            assert set(probed) == {'worker', 'memory_manager_collision'} and len(probed) == 2
        else:
            with pytest.raises(RuntimeError, match='role worker@.*cannot mix'):
                await role.start_graph_call('run', 'capabilities', {'request': 3}, cancel_pre_call=False)
            assert probed == ['worker']
            assert not registry.active
    finally:
        if role is not None:
            await role.stop_async()
        for server in servers.values():
            server.stop()


def test_registry_capability_gate_probes_only_graph_participants():
    asyncio.run(_verify_native_capabilities(True))


def test_registry_capability_gate_rejects_incompatible_graph_participant():
    asyncio.run(_verify_native_capabilities(False))


def test_role_start_finalizes_mm_and_stop_stops_mm_and_clears_batch_managers():
    class Manager:
        def __init__(self):
            self.stops = 0

        async def close(self):
            self.stops += 1

    memory = _MemoryManager()
    role = _metadata_role(memory_manager=memory)
    dynamic = Manager()
    continuing = Manager()
    role._batching_managers["dynamic"] = dynamic
    role._continue_batching_managers["continue"] = continuing

    role.start()
    assert memory.finalizations == 0
    role.stop()

    assert memory.stops == 1
    assert dynamic.stops == 1
    assert continuing.stops == 1
    assert role._batching_managers == {}
    assert role._continue_batching_managers == {}


def test_role_stop_before_start_preserves_legacy_noop():
    memory = _MemoryManager()
    role = _metadata_role(memory_manager=memory)
    role.stop()
    assert memory.stops == 0
    assert role._status == "initializing"
    assert role.is_alive()




def test_is_alive_preserves_pre_start_and_checks_enabled_runtime_threads():
    class Thread:
        def __init__(self, alive=True):
            self.alive = alive

        def is_alive(self):
            return self.alive

    role = _metadata_role()
    assert role.is_alive()
    role._started = True
    role._status = "ready"
    role.http_server = SimpleNamespace(
        _running=True,
        _tcp_thread=Thread(),
        _ipc_thread=Thread(),
        _worker_thread=Thread(),
    )
    role.session_job_cleaner_stop_event = threading.Event()
    role.session_job_cleaner_thread = Thread()
    assert role.is_alive()

    role.http_server._worker_thread.alive = False
    assert not role.is_alive()
    role.http_server._worker_thread.alive = True
    role.session_job_cleaner_thread.alive = False
    assert not role.is_alive()
    role._started = False
    role._status = "stopped"
    assert role.is_alive()
    role._status = "failed"
    assert role.is_alive()




def test_entry_token_split_keeps_tail_fields_on_last_token():
    assert EntryImpl._split_merged_tokens({
        "output_tokens": [1, 2], "step": [4, 5],
        "output_text": "中文a", "finish": True,
    }) == [
        {"output_tokens": [1], "output_text": "中文", "step": 4},
        {"output_tokens": [2], "output_text": "a", "step": 5, "finish": True},
    ]


def test_entry_http_input_preserves_structured_graph_values():
    import json

    image = "data:image/jpeg;base64,/9j/4AAQ"
    body = json.dumps({
        "name": "send_request",
        "input_params": {
            "input_request": {
                "messages": [{
                    "role": "user",
                    "content": [{
                        "type": "image_url",
                        "image_url": {
                            "url": image
                        },
                    }],
                }],
            },
        },
    }).encode()

    parsed = EntryImpl._parse_graph_http_body(body)
    prepared = dict(parsed["input_params"])

    assert isinstance(prepared["input_request"], dict)
    assert prepared["input_request"]["messages"][0]["content"][0][
        "image_url"
    ]["url"] == image


def test_fill_from_env_preserves_explicit_values(monkeypatch):
    monkeypatch.setenv("OMNI_FLOW_ROLE", "worker")
    monkeypatch.setenv("OMNI_FLOW_GRAPH_PATH", "a.py;b.py")
    values = RoleImpl.fill_from_env(redis_port=6380, business=None)
    assert values["name"] == "worker"
    assert values["graph_path"] == ["a.py", "b.py"]
    assert values["redis_port"] == 6380
    assert "business" in values and values["business"] is None


def test_memory_wire_adapters_round_trip_tensor_meta_and_allocation_info():
    import torch
    from omni_flow.data_flow.client.types import TensorMeta
    from omni_flow.data_flow.client.types import AllocationInfo

    registry = AdapterRegistry((_TensorMetaAdapter(), _AllocationInfoAdapter()))
    values = {
        "meta": TensorMeta([2], "float16", "cuda:0", value=None),
        "alloc": AllocationInfo([2], "float16", "cpu", source={"name": "x", "offset": 4}),
    }
    decoded = registry.decode(registry.encode(values))
    assert isinstance(decoded["meta"], TensorMeta)
    assert decoded["meta"].shape == [2]
    assert isinstance(decoded["alloc"], AllocationInfo)
    assert decoded["alloc"].dtype == "float16"
    assert list(decoded["alloc"].shape) == [2]


def _data_event(payload, *, user_meta=None, ordinal=0, route="route"):
    request = RequestKey("copy-session", "copy-gc")
    activation = "copy-activation"
    eid = event_id(activation, "source", ordinal)
    did = delivery_id(eid, route, "target", "group", "slot", 0)
    return DataEvent(
        request=request,
        event_id=eid,
        delivery_id=did,
        activation_id=activation,
        source_node="source",
        target_node="target",
        route_id=route,
        group_id="group",
        slot_id="slot",
        path=(PathToken("source", activation, ordinal, eid),),
        payload=payload,
        order_lane_id="lane",
        predecessor_delivery_id=None,
        order_event_id=eid,
        user_meta=user_meta or {},
    )


def test_inbound_all_tensor_meta_copy_runs_off_loop():
    from omni_flow.data_flow.client.types import TensorMeta

    async def run():
        loop_thread = threading.get_ident()
        called = []
        copy_entered = threading.Event()
        release_copy = threading.Event()

        class Memory(_MemoryManager):
            def copy_output_to_input(
                self, gc_id, session_id, payload, target_residencies=None, *, managed_cleanup=False
            ):
                called.append((
                    threading.get_ident(), gc_id, session_id, payload,
                ))
                copy_entered.set()
                release_copy.wait(1)
                return {
                    "tensor": ["allocation"],
                }

        role = _metadata_role(memory_manager=Memory())
        meta = TensorMeta([1], "float32", "cpu", value=[1.0])
        event = _data_event({"tensor": [meta]})
        task = asyncio.create_task(role._copy_inbound_tensor_meta(event))
        await asyncio.to_thread(copy_entered.wait, 1)
        # The owner loop remains runnable while the synchronous MM/RDMA call
        # waits in its executor thread.
        await asyncio.sleep(0)
        assert not task.done()
        release_copy.set()
        copied = await task

        assert called[0][0] != loop_thread
        assert called[0][1:3] == ("copy-gc", "copy-session")
        assert called[0][3] == {
            "tensor": [meta],
        }
        assert copied.payload == {
            "tensor": ["allocation"],
        }

    asyncio.run(run())


def test_inbound_duplicate_route_reuses_one_tensor_materialization():
    from omni_flow.data_flow.client.types import TensorMeta

    async def run():
        copy_entered = threading.Event()
        release_copy = threading.Event()

        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.copy_payloads = []

            def copy_output_to_input(
                self, _gc_id, _session_id, payload, target_residencies=None, *, managed_cleanup=False
            ):
                self.copy_payloads.append(payload)
                if "tensor" in payload:
                    copy_entered.set()
                    release_copy.wait(1)
                return {name: [f"{name}-allocation"] for name in payload}

        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        meta = TensorMeta(
            [8, 16], "float16", "cuda:0", source={"name": "fixture", "endpoint": "local", "epoch": 1},
        )
        inline = TensorMeta([1], "int32", "cpu", value=[7])
        payload = {"tensor": [meta], "grid": [inline]}
        first = asyncio.create_task(
            role._copy_inbound_tensor_meta(_data_event(payload))
        )
        await asyncio.to_thread(copy_entered.wait, 1)
        second = asyncio.create_task(
            role._copy_inbound_tensor_meta(_data_event(payload))
        )
        await asyncio.sleep(0)
        release_copy.set()

        first_result, second_result = await asyncio.gather(first, second)
        # The owner retains the source optimization: reusable + inline fields
        # use one top-level copy call. Only the duplicate waiter copies its own
        # inline value.
        assert memory.copy_payloads == [payload, {"grid": [inline]}]
        assert first_result.payload == second_result.payload == {
            "tensor": ["tensor-allocation"],
            "grid": ["grid-allocation"],
        }

    asyncio.run(run())


def test_inbound_singleflight_survives_owner_cancellation_and_drains_before_release():
    from omni_flow.data_flow.client.types import TensorMeta

    async def run():
        copy_entered = threading.Event()
        release_copy = threading.Event()

        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.copy_calls = 0

            def copy_output_to_input(
                self, _gc_id, _session_id, payload, target_residencies=None, *, managed_cleanup=False
            ):
                self.copy_calls += 1
                copy_entered.set()
                release_copy.wait(1)
                return {name: [f"{name}-allocation"] for name in payload}

        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        meta = TensorMeta(
            [8, 16], "float16", "cuda:0", source={"name": "fixture", "endpoint": "local", "epoch": 1},
        )
        event = _data_event({"tensor": [meta]})
        owner = asyncio.create_task(role._copy_inbound_tensor_meta(event))
        await asyncio.to_thread(copy_entered.wait, 1)
        waiter = asyncio.create_task(role._copy_inbound_tensor_meta(event))
        await asyncio.sleep(0)

        owner.cancel()
        await asyncio.sleep(0)
        owner.cancel()
        await asyncio.sleep(0)
        # Cancellation is fenced behind the executor copy.  Otherwise request
        # cleanup could release tmp cache before that thread allocates locally.
        assert not owner.done()
        release_copy.set()

        with pytest.raises(asyncio.CancelledError):
            await owner
        copied = await asyncio.wait_for(waiter, 1)
        assert copied.payload == {"tensor": ["tensor-allocation"]}
        assert memory.copy_calls == 1

        request = event.request
        await role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        assert not role._inbound_tensor_copy_flights
        assert memory.releases == [(request.gc_id, request.session_id)]

    asyncio.run(run())


def test_inbound_singleflight_identity_tracks_event_and_transfer_semantics():
    from omni_flow.data_flow.client.types import TensorMeta

    async def run():
        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = []

            def copy_output_to_input(
                self, _gc_id, _session_id, payload, target_residencies=None, *, managed_cleanup=False
            ):
                self.calls.append(payload)
                return {name: [f"allocation-{len(self.calls)}"] for name in payload}

        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        common = dict(
            shape=[8], dtype="float16", device="cuda:0", source={"name": "fixture", "endpoint": "local", "epoch": 1},
            replica_group="replicas",
            replica_index=0,
        )
        first_meta = TensorMeta(**common)
        first = await role._copy_inbound_tensor_meta(
            _data_event({"tensor": [first_meta]}, route="first")
        )
        duplicate = await role._copy_inbound_tensor_meta(
            _data_event({"tensor": [first_meta]}, route="duplicate")
        )
        later = await role._copy_inbound_tensor_meta(
            _data_event({"tensor": [first_meta]}, ordinal=1)
        )
        changed_meta = TensorMeta(**{
            **common,
            "source": {"name": "fixture", "endpoint": "local", "epoch": 2},
            "replica_index": 1,
        })
        changed = await role._copy_inbound_tensor_meta(
            _data_event({"tensor": [changed_meta]}, ordinal=1, route="changed")
        )

        assert len(memory.calls) == 3
        assert first.payload == duplicate.payload == {"tensor": ["allocation-1"]}
        assert later.payload == {"tensor": ["allocation-2"]}
        assert changed.payload == {"tensor": ["allocation-3"]}

    asyncio.run(run())


def test_failed_inbound_singleflight_is_popped_without_owner_bookkeeping():
    from omni_flow.data_flow.client.types import TensorMeta

    async def run():
        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def copy_output_to_input(
                self, _gc_id, _session_id, payload, target_residencies=None, *, managed_cleanup=False
            ):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("copy failed")
                return {"tensor": ["allocation"]}

        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        event = _data_event({
            "tensor": [TensorMeta(
                [8], "float16", "cuda:0", source={"name": "fixture", "endpoint": "local", "epoch": 1},
            )],
        })
        # Acceptance certifies receiver ownership: failed copying must NACK,
        # never expose the original remote address as a successful fallback.
        with pytest.raises(RuntimeError, match="input resource acquisition failed"):
            await role._copy_inbound_tensor_meta(event)
        assert not role._inbound_tensor_copy_flights
        assert (await role._copy_inbound_tensor_meta(event)).payload == {
            "tensor": ["allocation"]
        }
        assert memory.calls == 2

    asyncio.run(run())


def test_inbound_singleflight_release_isolates_sessions_and_reopens_epoch():
    from dataclasses import replace
    from omni_flow.data_flow.client.types import TensorMeta

    async def run():
        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = []

            def copy_output_to_input(self, gc_id, session_id, payload, **kwargs):
                self.calls.append((session_id, gc_id))
                return {"tensor": [f"{session_id}-{len(self.calls)}"]}

        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        first = _data_event({"tensor": [TensorMeta(
            [8], "float16", "cuda:0", source={"name": "fixture", "endpoint": "local", "epoch": 1},
        )]})
        peer = replace(first, request=RequestKey("peer-session", first.request.gc_id))
        first_result = await role._copy_inbound_tensor_meta(first)
        peer_result = await role._copy_inbound_tensor_meta(peer)
        assert first_result.payload != peer_result.payload
        await role._release_idle_request_resources_async(_RequestResourceReleaseGate(first.request))
        assert set(role._inbound_tensor_copy_flights) == {peer.request}
        assert (await role._copy_inbound_tensor_meta(peer)).payload == peer_result.payload
        reopened = await role._copy_inbound_tensor_meta(first)
        assert reopened.payload != first_result.payload
        assert memory.calls == [
            (first.request.session_id, first.request.gc_id),
            (peer.request.session_id, peer.request.gc_id),
            (first.request.session_id, first.request.gc_id),
        ]
        assert memory.releases == [(first.request.gc_id, first.request.session_id)]

    asyncio.run(run())


def test_delayed_failed_copy_callback_preserves_new_epoch_flight():
    from omni_flow.data_flow.client.types import TensorMeta

    async def run():
        entered, finish = threading.Event(), threading.Event()

        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def copy_output_to_input(self, gc_id, session_id, payload, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    entered.set()
                    assert finish.wait(2)
                    raise RuntimeError("copy failed")
                return {"tensor": ["new-allocation"]}

        role = _metadata_role(memory_manager=Memory())
        event = _data_event({"tensor": [TensorMeta(
            [8], "float16", "cuda:0", source={"name": "fixture", "endpoint": "local", "epoch": 1},
        )]})
        owner = asyncio.create_task(role._copy_inbound_tensor_meta(event))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            old_flight = next(iter(role._inbound_tensor_copy_flights[event.request].values()))
            callback = next(fn for fn, _ in old_flight._callbacks if fn.__name__ == "discard_failed")
            old_flight.remove_done_callback(callback)
        finally:
            finish.set()
        with pytest.raises(RuntimeError, match="input resource acquisition failed"):
            await owner
        await role._release_idle_request_resources_async(_RequestResourceReleaseGate(event.request))
        await role._copy_inbound_tensor_meta(event)
        new_flight = next(iter(role._inbound_tensor_copy_flights[event.request].values()))
        callback(old_flight)
        assert list(role._inbound_tensor_copy_flights[event.request].values()) == [new_flight]
        assert (await role._copy_inbound_tensor_meta(event)).payload == {"tensor": ["new-allocation"]}
        assert role.memory_manager.calls == 2

    asyncio.run(run())


def test_zmq_late_tensor_delivery_opens_a_new_role_release_epoch():
    from omni_flow.data_flow.client.types import TensorMeta

    async def run():
        registered = []
        transport = object.__new__(ZmqTransport)
        transport.register_handlers = lambda request, node, handlers, loop=None: (
            registered.append((request, node, handlers, loop))
        )
        memory = _MemoryManager()
        memory.copy_output_to_input = lambda *_args, **_kwargs: {
            "tensor": ["allocation"]
        }
        role = _metadata_role(memory_manager=memory)
        role.transport = transport
        role._install_inbound_materialization_handler()
        event = _data_event({
            "tensor": [TensorMeta(
                [8], "float16", "cuda:0", source={"name": "fixture", "endpoint": "local", "epoch": 1},
            )],
        })
        await role._release_idle_request_resources_async(_RequestResourceReleaseGate(event.request))
        role.transport.register_handlers(
            event.request,
            event.target_node,
            HandlerSet(
                on_data=lambda _event: None,
                on_resource_activity=lambda: None,
            ),
        )
        await registered[0][2].on_data(event)
        await role._release_idle_request_resources_async(_RequestResourceReleaseGate(event.request))

        assert memory.releases == [
            (event.request.gc_id, event.request.session_id),
            (event.request.gc_id, event.request.session_id),
        ]
        assert not role._inbound_tensor_copy_flights

    asyncio.run(run())


def test_unified_allocation_inputs_preserve_custom_materialization():
    import torch
    from omni_flow.data_flow.client.types import AllocationInfo

    tensor = torch.tensor([3.0])
    local = torch.tensor([7])
    class Memory(_MemoryManager):
        def __init__(self):
            super().__init__()
            self.copy_calls = 0

        def copy_output_to_input(self, _gc_id, _session_id, payload,
                                            target_residencies=None, *, managed_cleanup=False):
            self.copy_calls += 1
            assert payload["tensor"][0].source == {"name": "x"}
            return {**payload, "tensor": [AllocationInfo([1], "float32", "cpu", value=tensor)]}

    async def run():
        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        event = _data_event({
            "tensor": [AllocationInfo([1], "float32", "cpu", source={"name": "x"})],
            "inline": [AllocationInfo([1], "int64", "cpu", value=local)],
            "ordinary": ["plain-list"],
        })
        copied = await role._copy_inbound_tensor_meta(event)
        assert memory.copy_calls == 1
        assert copied.payload["tensor"][0].value is tensor
        assert copied.payload["inline"][0].value is local
        assert copied.payload["ordinary"] == ["plain-list"]
        assert event.payload["tensor"][0].source == {"name": "x"}

    asyncio.run(run())


def test_inbound_custom_control_converter_runs_on_business_worker():
    import threading
    from omni_flow.data_flow.client.types import TensorMeta, AllocationInfo

    class Memory(_MemoryManager):
        def copy_output_to_input(self, _gc_id, _session_id, parameters, **_kwargs):
            self.copy_thread = threading.get_ident()
            return {name: [AllocationInfo(item.shape, item.dtype, "cpu", value=item.value, is_tensor=item.is_tensor)
                           for item in items] for name, items in parameters.items()}

    async def run():
        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        event = _data_event({
            "text": [TensorMeta([], "str", "cpu", value="hello", is_tensor=False)],
            "tokens": [TensorMeta([], "list", "cpu", value=[3, 7], is_tensor=False)],
            "empty": [TensorMeta([], "None", "cpu", value=None, is_tensor=False)],
            "ordinary": {"value": 1},
        })
        copied = await role._copy_inbound_tensor_meta(event)
        assert memory.copy_thread != threading.get_ident()
        assert copied.payload["text"][0].value == "hello"
        assert copied.payload["tokens"][0].value == [3, 7]
        assert copied.payload["empty"][0].value is None
        assert copied.payload["ordinary"] == {"value": 1}
        assert not role._inbound_tensor_copy_flights

    asyncio.run(run())


def test_inbound_inline_control_conversion_failure_still_rejects_delivery():
    from omni_flow.data_flow.client.types import TensorMeta
    from omni_flow.control_flow.transport import DeliveryFailed

    class Memory(_MemoryManager):
        def copy_output_to_input(self, *args, **kwargs):
            raise ValueError("invalid inline control value")

    async def run():
        role = _metadata_role(memory_manager=Memory())
        event = _data_event({"text": [TensorMeta([], "str", "cpu", value="x", is_tensor=False)]})
        with pytest.raises(DeliveryFailed, match="input resource acquisition failed") as caught:
            await role._copy_inbound_tensor_meta(event)
        assert isinstance(caught.value.__cause__, ValueError)

    asyncio.run(run())


def test_inbound_mixed_payload_copies_only_tensor_meta_keys_and_merges():
    from omni_flow.data_flow.client.types import TensorMeta

    class Memory(_MemoryManager):
        def __init__(self):
            super().__init__()
            self.calls = []

        def copy_output_to_input(
            self, _gc_id, _session_id, payload, target_residencies=None, *, managed_cleanup=False
        ):
            self.calls.append(payload)
            return {"tensor": ["allocation"]}

    async def run():
        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        meta = TensorMeta([1], "float32", "cpu", value=[1.0])
        event = _data_event({
            "tensor": [meta],
            "ordinary": ["plain-list"],
            "scalar": "plain-scalar",
        })
        copied = await role._copy_inbound_tensor_meta(event)

        assert memory.calls == [{"tensor": [meta]}]
        assert copied.payload == {
            "tensor": ["allocation"],
            "ordinary": ["plain-list"],
            "scalar": "plain-scalar",
        }

    asyncio.run(run())


def test_inbound_tensor_meta_copy_failure_rejects_admission():
    from omni_flow.data_flow.client.types import TensorMeta

    class Memory(_MemoryManager):
        def copy_output_to_input(
            self, _gc_id, _session_id, _payload, target_residencies=None, *, managed_cleanup=False
        ):
            raise RuntimeError("copy failed")

    async def run():
        memory = Memory()
        role = _metadata_role(memory_manager=memory)
        registered = []
        executed = []
        transport = object.__new__(ZmqTransport)
        transport.register_handlers = lambda request, node, handlers, loop=None: (
            registered.append(handlers)
        )
        role.transport = transport
        role._install_inbound_materialization_handler()
        event = _data_event({
            "tensor": [TensorMeta([1], "float32", "cpu", value=[1.0])],
        })
        role.transport.register_handlers(
            event.request,
            event.target_node,
            HandlerSet(on_data=lambda value: executed.append(value)),
        )
        with pytest.raises(RuntimeError, match="input resource acquisition failed") as error:
            await registered[0].on_data(event)
        assert str(error.value.__cause__) == "copy failed"
        assert not executed
        # Copy failure must not mark the resource epoch as already released.
        await role._release_idle_request_resources_async(_RequestResourceReleaseGate(event.request))
        assert memory.releases == [(event.request.gc_id, event.request.session_id)]
        assert not role._inbound_tensor_copy_flights

    asyncio.run(run())


def test_zmq_handler_decoration_copies_before_execution_handler():
    from omni_flow.data_flow.client.types import TensorMeta

    async def run():
        seen = []
        resource_marks = []
        registered = []

        class Memory(_MemoryManager):
            def copy_output_to_input(
                self, _gc_id, _session_id, _payload, target_residencies=None, *, managed_cleanup=False
            ):
                return {"tensor": ["allocation"]}

        transport = object.__new__(ZmqTransport)

        def register(request, node_key, handlers, *, loop=None):
            registered.append((request, node_key, handlers, loop))

        transport.register_handlers = register
        role = _metadata_role(memory_manager=Memory())
        role.transport = transport
        role._install_inbound_materialization_handler()

        async def execute(event):
            seen.append(event.payload)

        event = _data_event({
            "tensor": [TensorMeta([1], "float32", "cpu", value=[1.0])],
        })
        role.transport.register_handlers(
            event.request,
            event.target_node,
            HandlerSet(
                on_data=execute,
                on_resource_activity=lambda: resource_marks.append("tensor-copy"),
            ),
        )
        await registered[0][2].on_data(event)
        assert resource_marks == ["tensor-copy"]
        assert seen == [{"tensor": ["allocation"]}]

    asyncio.run(run())






def test_zmq_scalar_data_does_not_mark_mm_resource_activity():
    async def run():
        resource_marks = []
        registered = []
        transport = object.__new__(ZmqTransport)

        def register(request, node_key, handlers, *, loop=None):
            registered.append((request, node_key, handlers, loop))

        transport.register_handlers = register
        role = _metadata_role(memory_manager=_MemoryManager())
        role.transport = transport
        role._install_inbound_materialization_handler()
        event = _data_event({"ordinary": ["plain-list"]})
        role.transport.register_handlers(
            event.request,
            event.target_node,
            HandlerSet(
                on_data=lambda _event: None,
                on_resource_activity=lambda: resource_marks.append("unexpected"),
            ),
        )

        await registered[0][2].on_data(event)
        assert resource_marks == []

    asyncio.run(run())








def _real_plan(*, dynamic=False, strategy=None):
    marker = 'Placeholder(name="request")'
    root = GraphCallNode(
        role="entry", call_name="run",
        inputs_or=[[Dependency(source=marker, local_name=marker)]],
    )
    worker = InterfaceNode(
        role="worker", interface_name="double",
        inputs_or=[[Dependency(
            source=root.full_name, source_output="request", local_name="request",
        )]],
        config={"model": "unit"},
        batching_strategy=(
            BatchingStrategyInfo(strategy or "DynamicBatching")
            if dynamic or strategy else None
        ),
    )
    root.wait_outputs_or = [[Dependency(
        source=worker.full_name, source_output="answer", local_name="answer",
    )]]
    graph = Graph(
        roles=["entry", "worker"],
        interface_nodes={worker.full_name: worker},
        graph_call_nodes={root.full_name: root},
        all_nodes=[root, worker],
    )
    return compile_graph(graph)


def test_cancel_interface_hook_only_runs_inside_forward_window():
    async def run():
        from omni_flow.control_flow.execution.invocation import (
            ForwardInvocation,
            _CURRENT,
        )

        entered = asyncio.Event()
        release = asyncio.Event()
        hook_contexts = []
        hook_entered = asyncio.Event()

        class WorkerRole(RoleImpl):
            async def double(self, meta, inputs):
                entered.set()
                await release.wait()
                return {"answer": inputs["request"] * 2}

            async def cancel_double(self, context):
                hook_contexts.append(context)
                hook_entered.set()

        registry = _CancelRegistry()
        role = WorkerRole(
            "worker", "", _compiled_plans={"run": _real_plan()},
            service_registry=registry, _test_mode=True,
        )
        role.ip, role.port = registry.ip, registry.port
        request = RequestKey("active", "gc_id")
        invocation = ForwardInvocation(
            request=request,
            node_key="worker.interface.double",
            activation_id="activation",
            group_id="group",
            user_meta={"dp_room": 3},
            config={"model": "unit"},
            base_path=(),
        )
        current_token = _CURRENT.set(invocation)
        try:
            stream = role._forward_fns["worker.interface.double"]({"request": 4})
            next_item = asyncio.create_task(anext(stream))
        finally:
            _CURRENT.reset(current_token)

        await entered.wait()
        assert (request, "double") in role._active_cancel_interfaces
        cancel_task = asyncio.create_task(role._cancel_active_interface(
            request, "double", cancel_id="cancel-active", reason="stop",
            wait=True,
        ))
        await asyncio.wait_for(hook_entered.wait(), 1)
        assert not cancel_task.done()
        assert len(hook_contexts) == 1
        assert hook_contexts[0].request == request
        assert hook_contexts[0].node_keys == ("worker.interface.double",)
        assert hook_contexts[0].activation_ids == ("activation",)
        assert hook_contexts[0].dp_indices == (3,)

        release.set()
        assert await next_item == {"answer": 8}
        await stream.aclose()
        assert await cancel_task == ("gc_id",)
        assert (request, "double") not in role._active_cancel_interfaces
        assert await role._cancel_active_interface(
            request,
            "double",
            cancel_id="cancel-after-finish",
            reason="late",
            wait=False,
        ) == ()
        assert role._local_cancel_reason(request) == "late"
        assert len(hook_contexts) == 1

    asyncio.run(run())




def test_cancel_timeout_identifies_request_and_preserves_exception_type():
    async def run():
        registry = _CancelRegistry()
        registry.active.add(("timeout-session", "timeout-gc"))
        role = RoleImpl("worker", "", _compiled_plans={}, _test_mode=True)
        role.server_register = registry
        cancelled = asyncio.Event()
        release = asyncio.Event()

        async def blocked_drain(*args, **kwargs):
            try:
                await release.wait()
            finally:
                cancelled.set()

        # Exercise a real coordinator endpoint wait, not a removed private
        # Python orchestration hook that the native coordinator never calls.
        registry.endpoints.append({
            'session_id': 'timeout-session', 'gc_id': 'timeout-gc',
            'role': 'remote', 'ip': '127.0.0.1', 'port': 9000, 'ipc_path': None,
            'interface': 'generate', 'route_path': ROUTE_CANCEL_GRAPH_CALL,
        })
        role.http_server = SimpleNamespace(send_request=blocked_drain)
        with pytest.raises(TimeoutError) as error:
            await role.cancel_graph_call(
                "timeout-session", "timeout-gc", wait=True,
                cancel_id="timeout-cancel", timeout=0.01,
            )
        # Timing out the observer must not stand in for physical callback drain.
        release.set()
        await asyncio.wait_for(cancelled.wait(), 0.5)
        assert isinstance(error.value.__cause__, TimeoutError)
        for expected in ("0.01s", "timeout-session", "timeout-gc", "timeout-cancel", "wait=True"):
            assert expected in str(error.value)

    asyncio.run(asyncio.wait_for(run(), 1.0))


def test_public_wait_receipt_exposes_endpoint_background_drain_failure():
    async def run():
        registry = _CancelRegistry()
        registry.active.add(("s", "g"))
        registry.endpoints.append({
            "session_id": "s",
            "gc_id": "g",
            "role": "worker",
            "ip": "10.0.0.9",
            "port": 9009,
            "interface": "generate",
            "route_path": ROUTE_CANCEL_GRAPH_CALL,
        })

        class HttpServer:
            async def send_request(self, **kwargs):
                if kwargs["json_data"]["wait_for_drain"]:
                    return {
                        "result": {
                            "success": False,
                            "error": "RuntimeError: remote drain exploded",
                        },
                        "error": None,
                    }
                return {
                    "result": {
                        "success": True,
                        "cancelled_gc_ids": ["g"],
                        "accepted": True,
                        "drain_pending": True,
                    },
                    "error": None,
                }

        role = _metadata_role()
        role.server_register = registry
        role.http_server = HttpServer()
        with pytest.raises(RuntimeError, match="remote drain exploded"):
            await role.cancel_graph_call(
                "s", "g", cancel_id="tracked", reason="stop", wait=True,
            )

    asyncio.run(run())


def test_public_wait_skips_remote_drain_when_endpoint_was_already_inactive():
    async def run():
        registry = _CancelRegistry()
        registry.active.add(("s", "g"))
        registry.endpoints.append({
            "session_id": "s",
            "gc_id": "g",
            "role": "worker",
            "ip": "10.0.0.9",
            "port": 9009,
            "interface": "generate",
            "route_path": ROUTE_CANCEL_GRAPH_CALL,
        })

        class HttpServer:
            def __init__(self):
                self.requests = []

            async def send_request(self, **kwargs):
                self.requests.append(kwargs["json_data"])
                return {
                    "result": {
                        "success": True,
                        "cancelled_gc_ids": [],
                        "accepted": False,
                        "drain_pending": False,
                    },
                    "error": None,
                }

        http_server = HttpServer()
        role = _metadata_role()
        role.server_register = registry
        role.http_server = http_server
        cancelled_gc_ids = await role.cancel_graph_call(
            "s", "g", cancel_id="late", reason="stop", wait=True,
        )

        assert cancelled_gc_ids == ["g"]
        assert len(http_server.requests) == 1
        assert http_server.requests[0]["wait_for_drain"] is False

    asyncio.run(run())


def test_late_interface_registration_observes_tombstone_before_business():
    async def run():
        from omni_flow.control_flow.execution.invocation import (
            ForwardInvocation,
            _CURRENT,
        )

        business_calls = []
        hook_calls = []

        class WorkerRole(RoleImpl):
            async def double(self, meta, inputs):
                business_calls.append((meta, inputs))
                return {"answer": 1}

            async def cancel_double(self, context):
                hook_calls.append(context)

        registry = _CancelRegistry()
        registry.marked.add(("late", "gc_id"))
        role = WorkerRole(
            "worker", "", _compiled_plans={"run": _real_plan()},
            service_registry=registry, _test_mode=True,
        )
        request = RequestKey("late", "gc_id")
        invocation = ForwardInvocation(
            request=request,
            node_key="worker.interface.double",
            activation_id="activation",
            group_id="group",
            user_meta={},
            config={},
            base_path=(),
        )
        current_token = _CURRENT.set(invocation)
        try:
            stream = role._forward_fns["worker.interface.double"]({"request": 1})
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
        finally:
            _CURRENT.reset(current_token)

        assert business_calls == []
        assert hook_calls == []
        assert role._active_cancel_interfaces == {}
        assert role._local_cancel_reason(request) == "cancelled before interface start"

    asyncio.run(run())


def test_legacy_request_limit_helper_and_start_graph_call_share_one_limiter():
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        class Worker(RoleImpl):
            async def double(self, meta, inputs):
                entered.set()
                await release.wait()
                return {"answer": inputs["request"] * 2}
        role = Worker("worker", "", _compiled_plans={"run": _real_plan()}, _test_mode=True)
        role.session_request_count_limit = 1
        legacy = role._acquire_request_cache_limit_lock("legacy-session")
        assert legacy is not None
        assert role.request_limiter.active_session_count == 1

        with pytest.raises(RuntimeError, match="limit"):
            await role.start_graph_call("run", "new-session", {"request": 1}, gc_id="blocked")

        legacy.__exit__(None, None, None)
        assert role.request_limiter.active_session_count == 0
        handle = await role.start_graph_call(
            "run", "new-session", {"request": 1}, gc_id="accepted"
        )
        assert role.request_limiter.active_session_count == 1
        assert role._acquire_request_cache_limit_lock("third-session") is None
        await entered.wait()
        release.set()
        await handle.drain()
        assert role.request_limiter.active_session_count == 0
        await role.stop_async()

    asyncio.run(run())


def test_continue_batching_role_selection_preserves_each_backend_frame():
    async def run():
        class WorkerRole(RoleImpl):
            async def double(self, meta, inputs):
                yield {"answer": inputs["request"] * 2}
                await asyncio.sleep(0)
                yield {"answer": inputs["request"] * 3}

        role = WorkerRole(
            "worker", "",
            _compiled_plans={"run": _real_plan(strategy="ContinueBatching")},
            _test_mode=True,
        )
        handle = await role.start_graph_call(
            "run", "continue", {"request": 4}, gc_id="gc"
        )
        results = [item async for item in handle]
        assert [
            item.wait_outputs_or["answer"]
            for item in results if item.wait_outputs_or
        ] == [8, 12]
        manager = role._continue_batching_managers["double"]
        assert isinstance(manager, ContinueBatchingManager)
        assert RequestKey("continue", "gc") not in manager._cancelled

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_real_engine_streams_and_injects_request_meta_without_payload_pollution():
    async def run():
        seen = []

        class WorkerRole(RoleImpl):
            async def double(self, meta, inputs):
                seen.append((meta, inputs))
                return {"answer": inputs["request"] * 2}

        role = WorkerRole(
            "worker", "", _compiled_plans={"run": _real_plan()}, _test_mode=True,
        )
        handle = await role.start_graph_call(
            "run", "session", {"request": 6}, gc_id="actual",
            meta={"trace": "t"}, user_meta={"tenant": "u"},
        )
        results = [item async for item in handle]
        assert results[0].wait_outputs_or == {"answer": 12}
        assert results[-1].is_system_finish
        meta, inputs = seen[0]
        assert meta.request_key == RequestKey("session", "actual")
        assert meta.meta == {"trace": "t"}
        assert meta.user_meta == {"tenant": "u"}
        assert meta.config_from_graph == {"model": "unit"}
        assert inputs == {"request": 6, "model": "unit"}
        engine = role._engines["run"]
        await handle._drain_internal()
        assert RequestKey("session", "actual") not in engine._contexts

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_ray_keyword_only_trace_signature_registers_as_legacy_forward():
    """Ray's actor wrapper must not hide the old two-positional Role ABI."""

    async def run():
        seen = []

        class WorkerRole(RoleImpl):
            # This is the bound signature produced in a real Ray actor for a
            # ``@torch.no_grad()``-decorated async-generator Role method.
            def double(self, meta, inputs, *, _ray_trace_ctx=None):
                seen.append((meta, inputs, _ray_trace_ctx))

                async def frames():
                    yield {"answer": inputs["request"] * 2}

                return frames()

        role = WorkerRole(
            "worker", "", _compiled_plans={"run": _real_plan()}, _test_mode=True,
        )
        assert tuple(inspect.signature(role.double).parameters) == (
            "meta", "inputs", "_ray_trace_ctx",
        )
        registered = role._forward_fns["worker.interface.double"]
        assert not inspect.ismethod(registered)
        assert tuple(inspect.signature(registered).parameters) == ("payload",)

        handle = await role.start_graph_call(
            "run", "ray-signature", {"request": 9}, gc_id="vision-like",
        )
        results = await handle.wait()

        assert results[0].wait_outputs_or == {"answer": 18}
        meta, inputs, trace_context = seen[0]
        assert meta.request_key == RequestKey("ray-signature", "vision-like")
        assert inputs == {"request": 9, "model": "unit"}
        assert trace_context is None

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_real_engine_uses_local_fifo_for_same_session():
    async def run():
        entered = asyncio.Event()
        release_second = asyncio.Event()

        class WorkerRole(RoleImpl):
            async def double(self, meta, inputs):
                entered.set()
                if meta.gc_id == "first":
                    await asyncio.Event().wait()
                await release_second.wait()
                return {"answer": inputs["request"] * 2}

        role = WorkerRole(
            "worker", "", _compiled_plans={"run": _real_plan()},
            _test_mode=True,
        )
        first = await role.start_graph_call(
            "run", "same", {"request": 1}, gc_id="first",
            cancel_pre_call=False,
        )
        await entered.wait()
        second_task = asyncio.create_task(role.start_graph_call(
            "run", "same", {"request": 2}, gc_id="second",
            cancel_pre_call=False,
        ))
        await asyncio.sleep(0.02)
        assert not second_task.done()
        cancelled = await role.cancel_graph_call(
            "same", "first", cancel_id="fixed", wait=True,
        )
        assert cancelled == ["first"]
        first_results = await first.wait()
        assert first_results[-1].error == "user_cancel"
        second = await second_task
        release_second.set()
        second_results = await second.wait()
        assert second_results[0].wait_outputs_or == {"answer": 4}
        assert second_results[-1].is_system_finish

    asyncio.run(asyncio.wait_for(run(), 3.0))


@pytest.mark.parametrize("running_limit", [1, 16])
def test_role_cancel_reaches_graph_waiting_for_engine_admission(running_limit):
    async def run():
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        class WorkerRole(RoleImpl):
            async def double(self, meta, inputs):
                if meta.gc_id == "first":
                    first_entered.set()
                    await release_first.wait()
                return {"answer": inputs["request"] * 2}

        role = WorkerRole(
            "worker", "", config={"max_running_requests": running_limit},
            _compiled_plans={"run": _real_plan()},
            _test_mode=True,
        )
        first = await role.start_graph_call(
            "run", "same", {"request": 1}, gc_id="first",
            cancel_pre_call=False,
        )
        await first_entered.wait()
        pending = asyncio.create_task(role.start_graph_call(
            "run", "same", {"request": 2}, gc_id="second",
            cancel_pre_call=False,
        ))
        await asyncio.sleep(0)

        receipt = await role.cancel_graph_call(
            "same", "second", cancel_id="cancel-pending", wait=True,
        )

        assert receipt == ["second"]
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert role._engines["run"].gc_scheduler.gc_ids_for_session("same") == ["first"]
        assert RequestKey("same", "second") not in role._engines["run"]._contexts

        release_first.set()
        assert (await first.wait())[-1].is_system_finish

    asyncio.run(asyncio.wait_for(run(), 3.0))












def test_real_dynamic_batching_preserves_request_meta_and_result_owner():
    async def run():
        seen = []

        class WorkerRole(RoleImpl):
            async def double(self, batch, batch_rid):
                seen.append((batch, batch_rid))
                return {
                    dispatch: {"answer": inputs["request"] * 2}
                    for dispatch, (_meta, inputs) in batch.items()
                }

        role = WorkerRole(
            "worker", "", _compiled_plans={"run": _real_plan(dynamic=True)},
            config={"dynamic_batching": {"double": {"max_wait_ms": 1}}},
            _test_mode=True,
        )
        handle = await role.start_graph_call(
            "run", "batch-session", {"request": 7}, gc_id="batch-gc",
        )
        results = await handle.wait()
        assert results[0].wait_outputs_or == {"answer": 14}
        batch, batch_rid = seen[0]
        meta, payload = next(iter(batch.values()))
        assert meta.request_key == RequestKey("batch-session", "batch-gc")
        assert payload == {"request": 7, "model": "unit"}
        assert batch_rid.startswith("batch::double::")
        role.stop()

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_same_role_parse_frame_reaches_global_parameters_with_legacy_tensor_types():
    """Exercise parse output -> local delivery -> merge/history write types."""

    import torch

    from omni_flow.data_flow.client.types import TensorMeta
    from omni_flow.data_flow.client.types import AllocationInfo

    class InlineMemoryManager(_MemoryManager):
        appended = None

        def wrap_output_for_return(self, values):
            result = {}
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    result[key] = [AllocationInfo(
                        device="cpu", dtype=str(value.dtype), shape=list(value.shape),
                        value=value.tolist(),
                    )]
                elif isinstance(value, list):
                    if all(isinstance(item, int) for item in value):
                        dtype = str(torch.int64)
                    elif all(isinstance(item, str) for item in value):
                        dtype = "str"
                    else:  # pragma: no cover - outside this regression's shapes
                        raise TypeError(type(value))
                    result[key] = [AllocationInfo(
                        device="cpu", dtype=dtype, shape=[len(value)], value=value,
                    )]
                else:  # pragma: no cover - this test only exercises the two wire shapes
                    raise TypeError(type(value))
            return result

        def get_real_tensor(self, values):
            return {key: items[0].value for key, items in values.items()}

        def append_to_global_parameters(
            self, _name, _session_id, _req_id, update_tensor_dict, **_kwargs,
        ):
            # This is the production MemoryManager contract that failed in the
            # real t2t stack at preprocess._write_one_page.
            assert all(
                isinstance(value, torch.Tensor)
                for value in update_tensor_dict.values()
            )
            self.appended = update_tensor_dict

    memory_manager = InlineMemoryManager()
    role = _metadata_role(memory_manager=memory_manager)
    original = torch.tensor([[11, 12], [13, 14]], dtype=torch.int64)
    inline_tensor = memory_manager.wrap_output_for_return(
        {"sequence_input_ids": original}
    )["sequence_input_ids"]
    parse_text_ids = [21, 22]
    ordinary_control_list = ["keep", "as-list"]
    remote_meta = TensorMeta(
        shape=[1], dtype="torch.int64", device="cpu", value=[31],
        is_tensor=True,
    )

    wrapped = role._wrap_legacy_inputs({
        "sequence_input_ids": inline_tensor,
        # This is the exact intermediate shape emitted by parse_request:
        # prompt_ids is list[int], then wrap_output_for_return is called.
        "text_ids": memory_manager.wrap_output_for_return(
            {"text_ids": parse_text_ids}
        )["text_ids"],
        "control_tags": ordinary_control_list,
        "remote_tensor": [remote_meta],
    })
    decoded = memory_manager.get_real_tensor({
        "sequence_input_ids": wrapped["sequence_input_ids"],
        "text_ids": wrapped["text_ids"],
        "control_tags": wrapped["control_tags"],
    })

    # Simulate merge_input -> _write_one_page -> history_info append.  The
    # production client asserts that every history value is a torch.Tensor.
    memory_manager.append_to_global_parameters(
        "history_info", "session", "gc",
        {
            "sequence_input_ids": decoded["text_ids"],
            "sequence_hash_ids": decoded["text_ids"],
        },
    )

    assert isinstance(decoded["sequence_input_ids"], torch.Tensor)
    assert decoded["sequence_input_ids"].dtype == torch.int64
    assert decoded["sequence_input_ids"].shape == original.shape
    assert torch.equal(decoded["sequence_input_ids"], original)
    assert isinstance(decoded["text_ids"], torch.Tensor)
    assert decoded["text_ids"].tolist() == parse_text_ids
    assert decoded["control_tags"] == ordinary_control_list
    assert not isinstance(decoded["control_tags"], torch.Tensor)
    assert memory_manager.appended is not None
    # An inline unified allocation is materialized just like other local tensors.
    # Physical descriptors with a source remain covered by native input tests.
    assert isinstance(wrapped["remote_tensor"][0].value, torch.Tensor)
    assert wrapped["remote_tensor"][0].value.tolist() == [31]
    assert remote_meta.value == [31]


def test_legacy_input_wrapper_flattens_abc_selected_allocation_frames():
    import torch
    from omni_flow.data_flow.client.types import AllocationInfo

    class Memory(_MemoryManager):
        @staticmethod
        def wrap_output_for_return(_values):
            raise AssertionError("already wrapped ABC values must not be re-wrapped")

    first = AllocationInfo("pool", 0, 4, torch.float32, (1,))
    second = AllocationInfo("pool", 4, 4, torch.float32, (1,))
    role = _metadata_role(memory_manager=Memory())

    assert role._wrap_legacy_inputs({
        "image_embeds": [[first], [second]],
    }) == {"image_embeds": [first, second]}


def test_legacy_input_wrapper_preserves_abc_input_facets():
    import torch
    from omni_flow.control_flow.runtime import GroupedInputs
    from omni_flow.data_flow.client.types import AllocationInfo

    class Memory(_MemoryManager):
        @staticmethod
        def wrap_output_for_return(_values):
            raise AssertionError("already wrapped ABC values must not be re-wrapped")

    first = AllocationInfo("pool", 0, 4, torch.float32, (1,))
    second = AllocationInfo("pool", 4, 4, torch.float32, (1,))
    role = _metadata_role(memory_manager=Memory())
    grouped = GroupedInputs([
        {"modality_emb": [[first]]},
        {"modality_emb": [[second]]},
    ])

    wrapped = role._wrap_legacy_inputs(grouped)

    assert isinstance(wrapped, list)
    assert wrapped == [
        {"modality_emb": [first]},
        {"modality_emb": [second]},
    ]


def test_legacy_input_wrapper_keeps_nested_request_envelope_like_baseline():
    import torch

    class Memory(_MemoryManager):
        @staticmethod
        def wrap_output_for_return(_values):
            raise AssertionError("nested request envelope is not an MM field")

    tensor = torch.arange(4, dtype=torch.int32)
    input_request = {
        "input_ids": tensor,
        "ext_embs": [tensor],
        "sampling_params": {"max_new_tokens": 1},
    }
    role = _metadata_role(memory_manager=Memory())

    wrapped = role._wrap_legacy_inputs({"input_request": input_request})

    assert wrapped["input_request"] is input_request
    assert wrapped["input_request"]["input_ids"] is tensor


def test_compat_timeout_cancels_and_releases_actual_engine_once():
    async def run():
        cancel_calls = []

        class WorkerRole(RoleImpl):
            async def double(self, meta, inputs):
                await asyncio.Event().wait()

        role = WorkerRole(
            "worker", "", _compiled_plans={"run": _real_plan()}, _test_mode=True,
        )
        await role.graph_call_with_cancel(
            "run", "timeout-session", {"request": 1},
            lambda result: True,
            timeout=0.02,
            on_cancel=lambda: cancel_calls.append("cancel"),
            gc_id="timeout-gc",
        )
        assert cancel_calls == ["cancel"]
        assert role._active_cancel_interfaces.control_count == 0
        assert all(engine.context_count == 0 for engine in role._engines.values())
        assert not role._resource_cleanup_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_resource_cleanup_singleflight_is_reusable_for_rebootstrap_generation():
    async def run():
        memory = _MemoryManager()
        role = _resource_role(memory)
        request = RequestKey("rebootstrap-session", "rebootstrap-gc")
        gate = _RequestResourceReleaseGate(request)

        await asyncio.gather(
            role._release_terminal_resources(gate),
            role._release_terminal_resources(gate),
        )
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert not role._resource_cleanup_flights

        # Repeated cleanup before another admission is still the same epoch.
        await role._release_terminal_resources(gate)
        assert memory.releases == [(request.gc_id, request.session_id)]

        # A rebootstrap generation owns a distinct release gate even when its
        # stable RequestKey is reused.
        next_gate = _RequestResourceReleaseGate(request)
        await role._release_terminal_resources(next_gate)
        assert memory.releases == [
            (request.gc_id, request.session_id),
            (request.gc_id, request.session_id),
        ]
        assert not role._resource_cleanup_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))




def test_cancelled_session_release_waiter_does_not_cancel_shared_flight():
    async def run():
        release_entered = asyncio.Event()
        release_allowed = asyncio.Event()

        class BlockingMemory(_MemoryManager):
            async def release_tmp_cache_async(self, gc_id, session_id):
                release_entered.set()
                assert await asyncio.wait_for(release_allowed.wait(), 1.0)
                await super().release_tmp_cache_async(gc_id, session_id)

        role = _resource_role(BlockingMemory())
        request = RequestKey("cancel-waiter-session", "previous")
        release = asyncio.create_task(
            role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        )
        assert await asyncio.wait_for(release_entered.wait(), 0.5)
        release_gate, shared_flight = _release_state(role, request)

        waiter = asyncio.create_task(
            role._await_session_request_resource_release_flights(request.session_id)
        )
        await asyncio.sleep(0.02)
        assert not waiter.done()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        assert not shared_flight.cancelled()
        assert not release.done()
        release_allowed.set()
        await release
        assert shared_flight.done()
        assert role._request_resource_release_flights[request.session_id][release_gate] is shared_flight

        # A later admission still observes and consumes the completed flight.
        await role._await_session_request_resource_release_flights(request.session_id)
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_cancelled_release_owner_keeps_queued_worker_and_shared_flight_alive():
    async def run():
        release_entered = asyncio.Event()
        release_allowed = asyncio.Event()

        class BlockingMemory(_MemoryManager):
            async def release_tmp_cache_async(self, gc_id, session_id):
                release_entered.set()
                assert await asyncio.wait_for(release_allowed.wait(), 1.0)
                await super().release_tmp_cache_async(gc_id, session_id)

        memory = BlockingMemory()
        role = _resource_role(memory)
        request = RequestKey("cancel-owner-session", "previous")
        owner = asyncio.create_task(
            role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        )
        while not release_entered.is_set():
            await asyncio.sleep(0)
        _release_gate, shared_flight = _release_state(role, request)
        assert not shared_flight.done()
        assert memory.releases == []

        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        assert not shared_flight.cancelled()
        assert not shared_flight.done()

        barrier = asyncio.create_task(
            role._await_session_request_resource_release_flights(request.session_id)
        )
        await asyncio.sleep(0.02)
        assert not barrier.done()

        release_allowed.set()
        await asyncio.wait_for(barrier, 0.5)
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert shared_flight.done()
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_release_worker_schedule_failure_is_observable_and_retryable():
    async def run():
        memory = _MemoryManager()
        role = _resource_role(memory)
        request = RequestKey("schedule-failure-session", "previous")
        class FailingExecutor:
            def submit(self, *_args, **_kwargs):
                raise RuntimeError("worker submission unavailable")

            def shutdown(self, *, wait=True):
                pass

        role._request_resource_release_executor = FailingExecutor()
        release = role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        with pytest.raises(
            RuntimeError, match="failed to schedule request resource release"
        ):
            await release
        _release_gate, failed_flight = _release_state(role, request)
        assert failed_flight.done()
        assert not failed_flight.cancelled()
        assert memory.releases == []

        role._request_resource_release_executor = None
        await role._await_session_request_resource_release_flights(
            request.session_id
        )
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_role_stop_drains_background_release_before_stopping_memory_manager():
    async def run():
        release_entered = asyncio.Event()
        release_allowed = asyncio.Event()

        class BlockingMemory(_MemoryManager):
            async def release_tmp_cache_async(self, gc_id, session_id):
                release_entered.set()
                assert await asyncio.wait_for(release_allowed.wait(), 1.0)
                await super().release_tmp_cache_async(gc_id, session_id)

            async def stop_async(self):
                assert self.releases == [("previous", "stop-session")]
                await super().stop_async()

        memory = BlockingMemory()
        role = _resource_role(memory)
        role.start()
        request = RequestKey("stop-session", "previous")
        owner = asyncio.create_task(
            role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        )
        while not release_entered.is_set():
            await asyncio.sleep(0)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner

        stopping = asyncio.create_task(role.stop_async())
        await asyncio.sleep(0.02)
        assert not stopping.done()
        assert memory.stops == 0
        follower = asyncio.create_task(role.stop_async())
        await asyncio.sleep(0.02)
        assert not follower.done()

        release_allowed.set()
        await asyncio.gather(stopping, follower)
        assert memory.stops == 1
        assert role._status == "stopped"

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_failed_shutdown_attempt_is_retryable_and_never_stays_stopping():
    async def run():
        memory = _MemoryManager()
        role = _resource_role(memory)
        role.start()
        attempts = 0

        async def stop_backend():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("backend shutdown failed once")

        role._stop_backend_before_infrastructure = stop_backend

        with pytest.raises(RuntimeError, match="failed once"):
            await role.stop_async()
        assert role._status == "failed"
        assert memory.stops == 0

        await role.stop_async()
        assert attempts == 2
        assert memory.stops == 1
        assert role._status == "stopped"

    asyncio.run(asyncio.wait_for(run(), 3.0))






def test_concurrent_synchronous_stop_callers_join_one_shutdown_flight():
    memory = _MemoryManager()
    role = _resource_role(memory)
    role.start()
    with role._engine_lock:
        role._engines.clear()
    backend_entered = threading.Event()
    backend_allowed = threading.Event()
    backend_calls = 0

    async def stop_backend():
        nonlocal backend_calls
        backend_calls += 1
        backend_entered.set()
        while not backend_allowed.is_set():
            await asyncio.sleep(0.001)

    role._stop_backend_before_infrastructure = stop_backend
    failures = []
    follower_started = threading.Event()

    def stop_role(started=None):
        if started is not None:
            started.set()
        try:
            role.stop()
        except BaseException as exc:
            failures.append(exc)

    owner = threading.Thread(target=stop_role)
    owner.start()
    assert backend_entered.wait(1.0)
    follower = threading.Thread(target=stop_role, args=(follower_started,))
    follower.start()
    assert follower_started.wait(1.0)
    follower.join(0.02)
    assert follower.is_alive()
    backend_allowed.set()
    owner.join(1.0)
    follower.join(1.0)

    assert not failures
    assert not owner.is_alive() and not follower.is_alive()
    assert backend_calls == 1
    assert memory.stops == 1
    assert role._status == "stopped"






def test_session_release_barrier_returns_immediately_without_active_flight():
    async def run():
        role = _resource_role(_MemoryManager())
        await asyncio.wait_for(
            role._await_session_request_resource_release_flights("idle-session"),
            0.1,
        )
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_async_request_resource_release_publishes_flight_before_worker_submission():
    async def run():
        role = _resource_role(_MemoryManager())
        request = RequestKey("publish-session", "previous")

        release_awaitable = role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        # The intent is visible synchronously. Admission cannot slip through
        # merely because the default executor has not started this worker yet.
        release_gate, published_flight = _release_state(role, request)
        assert release_gate.request == request

        await release_awaitable
        assert published_flight.done()
        await role._await_session_request_resource_release_flights(request.session_id)
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_session_release_barrier_retries_observed_mm_failure_once():
    async def run():
        release_entered = asyncio.Event()
        release_allowed = asyncio.Event()

        class FailOnceMemory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = 0

            async def release_tmp_cache_async(self, gc_id, session_id):
                self.calls += 1
                if self.calls == 1:
                    release_entered.set()
                    assert await asyncio.wait_for(release_allowed.wait(), 1.0)
                    raise RuntimeError("MM release failed once")
                await super().release_tmp_cache_async(gc_id, session_id)

        memory = FailOnceMemory()
        role = _resource_role(memory)
        request = RequestKey("retry-release-session", "previous")
        release = asyncio.create_task(
            role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        )
        assert await asyncio.wait_for(release_entered.wait(), 0.5)
        barrier = asyncio.create_task(
            role._await_session_request_resource_release_flights(request.session_id)
        )
        release_allowed.set()
        with pytest.raises(RuntimeError, match="MM release failed once"):
            await release
        await barrier
        assert memory.calls == 2
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_session_release_barrier_retries_media_lease_failure_once():
    async def run():
        class FailOnceLease:
            calls = 0

            def release(self):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("media release failed once")

        role = _resource_role(_MemoryManager())
        request = RequestKey("media-release-session", "previous")
        lease = FailOnceLease()
        role._inbound_media_leases[request] = [lease]

        with pytest.raises(RuntimeError, match="media release failed once"):
            await role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        await role._await_session_request_resource_release_flights(
            request.session_id
        )

        assert lease.calls == 2
        assert request not in role._inbound_media_leases
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_session_release_barrier_retries_already_completed_mm_failure():
    async def run():
        class FailOnceMemory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = 0

            async def release_tmp_cache_async(self, gc_id, session_id):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("MM release failed before admission")
                await super().release_tmp_cache_async(gc_id, session_id)

        memory = FailOnceMemory()
        role = _resource_role(memory)
        request = RequestKey("late-retry-session", "previous")

        with pytest.raises(RuntimeError, match="failed before admission"):
            await role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))
        _release_gate, failed_flight = _release_state(role, request)
        assert failed_flight.done()

        # A later admission must still observe and retry the failed release.
        await role._await_session_request_resource_release_flights(request.session_id)
        assert memory.calls == 2
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_concurrent_session_barrier_cannot_pass_before_retry_is_published():
    async def run():
        class FailOnceMemory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = 0

            async def release_tmp_cache_async(self, gc_id, session_id):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("MM release failed before concurrent admission")
                await super().release_tmp_cache_async(gc_id, session_id)

        memory = FailOnceMemory()
        role = _resource_role(memory)
        request = RequestKey("atomic-retry-session", "previous")
        with pytest.raises(RuntimeError, match="concurrent admission"):
            await role._release_idle_request_resources_async(_RequestResourceReleaseGate(request))

        retry_entered = asyncio.Event()
        allow_retry_publication = asyncio.Event()
        original_release = role._release_request_resources_async

        async def delay_before_retry_publication(gate, *, new_idle_epoch):
            # Widen the exact scheduler gap under review.  The failed Future
            # must remain in the process-wide map until original_release enters
            # `_claim_request_resource_release` and replaces it with a pending retry
            # under `_active_lock`.
            retry_entered.set()
            await allow_retry_publication.wait()
            return await original_release(
                gate, new_idle_epoch=new_idle_epoch
            )

        role._release_request_resources_async = delay_before_retry_publication
        first_admission = asyncio.create_task(
            role._await_session_request_resource_release_flights(request.session_id)
        )
        await retry_entered.wait()

        second_admission = asyncio.create_task(
            role._await_session_request_resource_release_flights(request.session_id)
        )
        await asyncio.sleep(0)
        assert not second_admission.done()
        assert memory.calls == 1

        allow_retry_publication.set()
        await asyncio.gather(first_admission, second_admission)
        assert memory.calls == 2
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_session_mm_barrier_does_not_wait_unrelated_terminal_cleanup_tail():
    async def run():
        role = _resource_role(_MemoryManager())
        request = RequestKey("tail-session", "retiring-context")
        terminal_tail: concurrent.futures.Future[None] = (
            concurrent.futures.Future()
        )
        gate = _RequestResourceReleaseGate(request)
        role._resource_cleanup_flights[gate] = terminal_tail

        # Context/global-parameter finalization may outlive public terminal or
        # a remote idle TTL. It is intentionally not the MM admission gate.
        await asyncio.wait_for(
            role._await_session_request_resource_release_flights(request.session_id),
            0.1,
        )
        assert not terminal_tail.done()
        role._resource_cleanup_flights.pop(gate)

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_terminal_resource_cleanup_is_independent_from_batch_retirement():
    async def run():
        class Manager:
            def __init__(self):
                self.calls = 0

            def forget_request(self, request):
                self.calls += 1
                raise AssertionError("terminal cleanup must not retire batch inputs")

        memory = _MemoryManager()
        role = _resource_role(memory)
        manager = Manager()
        role._batching_managers["manager"] = manager
        request = RequestKey("cleanup-session", "cleanup-gc")

        await role._release_terminal_resources(_RequestResourceReleaseGate(request))
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert manager.calls == 0
        assert not role._request_resource_release_flights
        await role._await_session_request_resource_release_flights(request.session_id)
        assert not role._request_resource_release_flights
        assert not role._resource_cleanup_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_global_parameter_groups_share_the_original_request_identity():
    async def run():
        calls = []

        class LifecycleRecorder:
            @asynccontextmanager
            async def _session_global_params_lifecycle(self, **kwargs):
                calls.append(("enter", kwargs))
                try:
                    yield
                finally:
                    calls.append(("exit", kwargs))

        request = RequestKey("conversation", "generation")
        resources = [
            (["thinker_history_info", "thinker_kv_cache"], [{"role": "thinker"}]),
            (["talker_history_info", "talker_kv_cache"], [{"role": "talker"}]),
        ]
        recorder = LifecycleRecorder()
        async with RoleImpl._global_param_groups_lifecycle(
            recorder,
            request=request,
            resources=resources,
        ):
            entered = [kwargs for action, kwargs in calls if action == "enter"]
            assert len(entered) == 2
            assert all(item["request"] == request for item in entered)
            assert entered[0]["param_names"] == resources[0][0]
            assert entered[1]["param_names"] == resources[1][0]
            assert entered[0]["subscribers"] == resources[0][1]
            assert entered[1]["subscribers"] == resources[1][1]

        assert [action for action, _kwargs in calls] == [
            "enter", "enter", "exit", "exit",
        ]

    asyncio.run(run())


def test_service_route_resolver_verifies_each_registered_incarnation_once():
    from omni_flow.control_flow.discovery.utils import RoleRouteCandidate
    from omni_flow.control_flow.protocol import PROTOCOL_VERSION

    class Registry:
        def get_route_candidates(self, *_args, **_kwargs):
            return {"vision_encoder": {"vision_encoder.interface.encode": [
                RoleRouteCandidate(
                    role="vision_encoder", instance_id="vision-1",
                    boot_id="vision-boot", ip="127.0.0.1", port=9001,
                    dp_idx=0, ipc_path="/tmp/vision.ipc",
                )
            ]}}

    class Http:
        calls = 0

        async def send_request(self, **_kwargs):
            self.calls += 1
            return {"result": {
                "instance_id": "vision-1",
                "boot_id": "vision-boot",
                "capabilities": [PROTOCOL_VERSION],
            }, "error": None}

    async def run():
        http = Http()
        role = SimpleNamespace(
            name="llm", plans={}, server_register=Registry(), http_server=http
        )
        resolver = _ServiceRouteResolver(
            role,
            SimpleNamespace(),
        )
        endpoint = await resolver.resolve_candidate(
            RequestKey("session", "gc-1"), "vision_encoder.interface.encode", 0,
        )
        again = await resolver.resolve_candidate(
            RequestKey("session", "gc-2"), "vision_encoder.interface.encode", 0,
        )
        assert endpoint.boot_id == "vision-boot"
        assert endpoint.ipc_path == "/tmp/vision.ipc"
        assert again == endpoint
        assert http.calls == 1

        scheduled = []
        asyncio.get_running_loop().call_soon(scheduled.append, True)
        assert await resolver._verify_candidate(endpoint) == endpoint
        assert scheduled == []

    asyncio.run(run())


def test_service_route_resolver_retries_malformed_local_ipc_status_over_tcp():
    from omni_flow.control_flow.protocol import PROTOCOL_VERSION
    from omni_flow.control_flow.transport import Endpoint

    class Http:
        calls = []

        async def send_request(self, **kwargs):
            self.calls.append(kwargs["ipc_path"])
            if kwargs["ipc_path"]:
                return {"result": None, "error": None}
            return {"result": {
                "instance_id": "decoder-1",
                "boot_id": "decoder-boot",
                "capabilities": [PROTOCOL_VERSION],
            }, "error": None}

    async def run():
        http = Http()
        resolver = _ServiceRouteResolver(SimpleNamespace(http_server=http), None)
        verified = await resolver._probe_candidate(Endpoint(
            role="vae_decoder",
            instance_id="decoder-1",
            boot_id="decoder-boot",
            ip="127.0.0.1",
            port=9001,
            ipc_path="/tmp/decoder.ipc",
            dp_idx=0,
        ))
        assert verified == ("decoder-1", "decoder-boot")
        assert http.calls == ["/tmp/decoder.ipc", None]

    asyncio.run(run())


def test_service_route_resolver_supports_legacy_four_tuple_registry():
    from omni_flow.control_flow.protocol import PROTOCOL_VERSION

    class LegacyRegistry:
        def get_route_path(
            self, _session, _query, _role_level, _meta, *, request_key,
        ):
            assert isinstance(request_key, RequestKey)
            return {"llm": {"llm.interface.generate": [
                ("127.0.0.1", 9002, 0, None)
            ]}}

    class Http:
        async def send_request(self, **_kwargs):
            return {"result": {
                "instance_id": "legacy-llm",
                "boot_id": "legacy-boot",
                "capabilities": [PROTOCOL_VERSION],
            }, "error": None}

    async def run():
        role = SimpleNamespace(
            name="entry", plans={}, server_register=LegacyRegistry(),
            http_server=Http(),
        )
        endpoint = await _ServiceRouteResolver(
            role, SimpleNamespace(),
        ).resolve_candidate(
            RequestKey("session", "gc"), "llm.interface.generate", 0,
        )
        assert endpoint.instance_id == "legacy-llm"
        assert endpoint.boot_id == "legacy-boot"

    asyncio.run(run())


def test_service_route_resolver_validates_two_replicas_independently():
    from omni_flow.control_flow.discovery.utils import RoleRouteCandidate
    from omni_flow.control_flow.protocol import PROTOCOL_VERSION

    class Registry:
        def get_route_candidates(self, *_args, **_kwargs):
            return {"vision": {"vision.interface.encode": [
                RoleRouteCandidate(
                    role="vision", instance_id="vision-a", boot_id="boot-a",
                    ip="10.0.0.1", port=9001, dp_idx=0,
                ),
                RoleRouteCandidate(
                    role="vision", instance_id="vision-b", boot_id="boot-b",
                    ip="10.0.0.2", port=9001, dp_idx=0,
                ),
            ]}}

    class Http:
        calls = []

        async def send_request(self, **kwargs):
            self.calls.append(kwargs["host"])
            suffix = "a" if kwargs["host"] == "10.0.0.1" else "b"
            return {"result": {
                "instance_id": f"vision-{suffix}",
                "boot_id": f"boot-{suffix}",
                "capabilities": [PROTOCOL_VERSION],
            }, "error": None}

    async def run():
        http = Http()
        role = SimpleNamespace(
            name="llm", plans={}, server_register=Registry(), http_server=http,
        )
        resolver = _ServiceRouteResolver(role, SimpleNamespace())
        request = RequestKey("session", "gc")
        first, second = await asyncio.gather(
            resolver.resolve_candidate(request, "vision.interface.encode", 0),
            resolver.resolve_candidate(request, "vision.interface.encode", 1),
        )
        assert {first.instance_id, second.instance_id} == {"vision-a", "vision-b"}
        assert sorted(http.calls) == ["10.0.0.1", "10.0.0.2"]

    asyncio.run(run())


def test_service_route_resolver_keeps_dp_slot_when_verification_is_cached():
    from omni_flow.control_flow.discovery.utils import RoleRouteCandidate
    from omni_flow.control_flow.protocol import PROTOCOL_VERSION

    class Registry:
        def get_route_candidates(self, *_args, **_kwargs):
            candidates = [
                RoleRouteCandidate(
                    role="llm", instance_id="llm-1", boot_id="boot-1",
                    ip="10.0.0.1", port=9001, dp_idx=dp_idx,
                )
                for dp_idx in (0, 1)
            ]
            return {"llm": {"llm.interface.generate": candidates}}

    class Http:
        calls = 0

        async def send_request(self, **_kwargs):
            self.calls += 1
            return {"result": {
                "instance_id": "llm-1", "boot_id": "boot-1",
                "capabilities": [PROTOCOL_VERSION],
            }, "error": None}

    async def run():
        http = Http()
        resolver = _ServiceRouteResolver(SimpleNamespace(
            name="entry", plans={}, server_register=Registry(), http_server=http,
        ), SimpleNamespace())
        request = RequestKey("session", "gc")
        dp0 = await resolver.resolve_candidate(
            request, "llm.interface.generate", 0,
        )
        dp1 = await resolver.resolve_candidate(
            request, "llm.interface.generate", 1,
        )
        assert (dp0.dp_idx, dp1.dp_idx) == (0, 1)
        assert http.calls == 1

    asyncio.run(run())


def test_service_route_resolver_revalidates_restarted_incarnation():
    from omni_flow.control_flow.discovery.utils import RoleRouteCandidate
    from omni_flow.control_flow.protocol import PROTOCOL_VERSION

    class Registry:
        boot_id = "boot-1"

        def get_route_candidates(self, *_args, **_kwargs):
            return {"vision": {"vision.interface.encode": [
                RoleRouteCandidate(
                    role="vision", instance_id="vision-1",
                    boot_id=self.boot_id, ip="10.0.0.1", port=9001,
                    dp_idx=0,
                )
            ]}}

    class Http:
        async def send_request(self, **_kwargs):
            capabilities = (
                [PROTOCOL_VERSION] if registry.boot_id == "boot-1" else []
            )
            return {"result": {
                "instance_id": "vision-1", "boot_id": registry.boot_id,
                "capabilities": capabilities,
            }, "error": None}

    async def run():
        resolver = _ServiceRouteResolver(SimpleNamespace(
            name="llm", plans={}, server_register=registry, http_server=Http(),
        ), SimpleNamespace())
        await resolver.resolve_candidate(
            RequestKey("session", "gc-1"), "vision.interface.encode", 0,
        )
        registry.boot_id = "boot-2"
        with pytest.raises(RuntimeError, match="does not support"):
            await resolver.resolve_candidate(
                RequestKey("session", "gc-2"), "vision.interface.encode", 0,
            )

    registry = Registry()
    asyncio.run(run())


def test_running_request_limit_waits_before_forward_and_recovers_after_release():
    async def run():
        first_running, release_first = asyncio.Event(), asyncio.Event()
        seen = []

        class Worker(RoleImpl):
            async def double(self, meta, inputs):
                seen.append(meta.gc_id)
                if meta.gc_id == "first":
                    first_running.set()
                    await release_first.wait()
                yield {"answer": inputs["request"] * 2}

        role = Worker("worker", "", config={"max_running_requests": 1},
                      _compiled_plans={"run": _real_plan()}, _test_mode=True)
        first = await role.start_graph_call("run", "s1", {"request": 2}, gc_id="first")
        await first_running.wait()
        second_start = asyncio.create_task(role.start_graph_call("run", "s2", {"request": 3}, gc_id="second"))
        await asyncio.sleep(0.02)
        assert not second_start.done()
        assert seen == ["first"]
        assert role.running_limiter.active_request_count == 1
        release_first.set()
        await first.wait()
        second = await second_start
        await second.wait()
        assert seen == ["first", "second"]
        await asyncio.gather(first._drain_internal(), second._drain_internal())
        assert role.running_limiter.active_request_count == 0
        await role.stop_async()

    asyncio.run(asyncio.wait_for(run(), 3))






def test_session_release_barrier_does_not_scan_unrelated_sessions():
    async def run():
        role = _resource_role(_MemoryManager())
        other = _RequestResourceReleaseGate(RequestKey("other", "previous"))
        target = _RequestResourceReleaseGate(RequestKey("target", "previous"))
        other_flight, _ = role._claim_request_resource_release(
            other, new_idle_epoch=False
        )
        target_flight, _ = role._claim_request_resource_release(
            target, new_idle_epoch=False
        )
        target_flight.set_result(None)

        class NoGlobalIteration(dict):
            def items(self):
                raise AssertionError("admission scanned all sessions")

            def __iter__(self):
                raise AssertionError("admission scanned all sessions")

        role._request_resource_release_flights = NoGlobalIteration(
            role._request_resource_release_flights
        )
        await role._await_session_request_resource_release_flights("absent")
        await role._await_session_request_resource_release_flights("target")
        assert role._request_resource_release_flights == {
            "other": {other: other_flight}
        }
        assert not other_flight.done()
        other_flight.set_result(None)
        role._request_resource_release_flights = dict(role._request_resource_release_flights)
        await role._drain_request_resource_release_flights()
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_release_session_index_preserves_replacement_generation():
    role = _resource_role(_MemoryManager())
    gate = _RequestResourceReleaseGate(RequestKey("session", "gc"))
    first, _ = role._claim_request_resource_release(gate, new_idle_epoch=False)
    first.set_result(None)
    second, owner = role._claim_request_resource_release(gate, new_idle_epoch=True)
    assert owner and second is not first
    # Native resource indices synchronize internally; no Python owner lock exists.
    role._remove_request_resource_release_flight_locked(gate, first)
    assert role._request_resource_release_flights == {"session": {gate: second}}
    assert role._request_resource_release_flights[gate.request.session_id][gate] is second
    second.set_result(None)
    role._remove_request_resource_release_flight_locked(gate, second)
    assert not role._request_resource_release_flights


def test_receiver_defaults_and_interface_overrides():
    role = RoleImpl("entry", "", _test_mode=True,
        config={"data_delivery": {"timeout_s": 9}}, global_config={
        "decoder": {"data_delivery": {
            "timeout_s": 3,
            "interfaces": {"decode": {"timeout_s": 5}, "finish": {"timeout_s": 3}},
        }},
    })
    assert role._data_delivery_policy("decoder.interface.decode") == 5.0
    assert role._data_delivery_policy("decoder.interface.finish") == 3.0
    assert role._data_delivery_policy("decoder.interface.other") == 3.0
    assert role._data_delivery_policy("entry.interface.receive") == 9.0
    assert role._data_delivery_policy("unknown.interface.receive") == 3.0
    assert role._data_delivery_policy("__result_owner__") == 3.0


def test_receiver_extends_and_local_configuration():
    role = RoleImpl("decoder", "", _test_mode=True,
        config={"data_delivery": {}}, global_config={
        "base": {"data_delivery": {
            "timeout_s": 4,
            "interfaces": {"decode": {"timeout_s": 6}},
        }},
        "decoder": {"__extends__": "base"},
        "encoder": {"__extends__": "base", "data_delivery": {"timeout_s": 2}},
    })
    assert role._data_delivery_policy("decoder.interface.decode") == 6.0
    assert role._data_delivery_policy("decoder.interface.other") == 4.0
    assert role._data_delivery_policy("encoder.interface.decode") == 6.0
    assert role._data_delivery_policy("encoder.interface.other") == 2.0


@pytest.mark.parametrize("invalid", [
    None, [], {"timeout_s": 0}, {"timeout_s": -1}, {"timeout_s": True},
    {"timeout_s": float("inf")}, {"timeout_s": float("nan")},
    {"max_retries": -1}, {"max_retries": True}, {"max_retries": 1.5},
    {"interfaces": []}, {"interfaces": {"decode": {"timeout_s": 0}}},
    {"interfaces": {"": {}}}, {"timeout": 2},
])
def test_invalid_target_policy_fails_at_role_startup(invalid):
    with pytest.raises(ValueError, match="decoder.data_delivery"):
        RoleImpl("entry", "", _test_mode=True, global_config={
            "decoder": {"data_delivery": invalid},
        })


def test_role_installs_default_policy():
    role = RoleImpl("entry", "", _test_mode=True)
    assert role._data_delivery_policy("decoder.interface.decode") == 3.0


@pytest.mark.parametrize("ipc", [False, True])
@pytest.mark.parametrize("copy_fails", [False, True])
def test_real_rpc_returns_only_after_role_resource_acquisition(tmp_path, monkeypatch, ipc, copy_fails):
    from omni_flow.control_flow.transport import CanonicalRouteCache, DeliveryFailed, Endpoint
    from omni_flow.control_flow.tests.test_transport_zmq import DirectInstaller, Resolver, memory_codec
    from omni_flow.data_flow.client.types import TensorMeta
    from omni_flow.data_flow.client.types import AllocationInfo
    from omni_flow.control_flow_rust.sdk.transport_zmq import ZmqServer

    monkeypatch.setenv("__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__", "0")

    async def run():
        entered, finish = threading.Event(), threading.Event()
        seen = []
        allocation = AllocationInfo([1], "float32", "cpu", value=[7.0])

        class Memory(_MemoryManager):
            def copy_output_to_input(self, gc_id, session_id, payload,
                                     target_residencies=None, *, managed_cleanup=False):
                assert managed_cleanup
                entered.set()
                if not finish.wait(5):
                    raise RuntimeError("test did not release resource acquisition")
                if copy_fails:
                    raise RuntimeError("injected acquisition failure")
                return {"tensor": [allocation]}

        server = ZmqServer("127.0.0.1", 0, role_name="resource-return",
                           ipc_path=str(tmp_path / "resource.ipc"))
        server.start()
        sending = None
        try:
            origin = Endpoint("entry", "origin", "origin-boot", ip="127.0.0.1", port=1)
            target = Endpoint("worker", "receiver", "receiver-boot", ip="127.0.0.1",
                              port=server.actual_port, ipc_path=server.ipc_path if ipc else "")
            cache = CanonicalRouteCache(Resolver({}), DirectInstaller())
            sender = ZmqTransport(server, local_endpoint=origin, route_cache=cache,
                                  codec=memory_codec(), delivery_timeout=3)
            receiver = ZmqTransport(server, local_endpoint=target, route_cache=cache,
                                    codec=memory_codec())
            role = _metadata_role(memory_manager=Memory())
            role.transport = receiver
            role._install_inbound_materialization_handler()
            event = _data_event({"tensor": [TensorMeta([1], "float32", "cpu", value=[7.0])]})
            sender.bind_graph(event.request, "generate")
            receiver.bind_graph(event.request, "generate")
            receiver.register_handlers(event.request, event.target_node,
                HandlerSet(on_data=lambda received: seen.append(received.payload["tensor"][0])),
                loop=asyncio.get_running_loop())
            receiver.register_routes(run_in_worker=True)
            sending = asyncio.create_task(sender.send_data(event, endpoint=target))
            assert await asyncio.to_thread(entered.wait, 2)
            assert not sending.done(), "RPC returned while receiver was still acquiring resources"
            assert not seen, "unacquired resources reached the execution handler"
            finish.set()
            if copy_fails:
                with pytest.raises(DeliveryFailed, match="input resource acquisition failed"):
                    await sending
                assert not seen
            else:
                assert await sending is None
                assert seen == [allocation]
        finally:
            finish.set()
            if sending is not None:
                await asyncio.gather(sending, return_exceptions=True)
            server.stop()

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["success", "release_failure", "cancel_waiter", "cancel_request"])
def test_inbound_admission_waits_for_physical_release(outcome):
    async def run():
        role = _resource_role(_MemoryManager())
        request = RequestKey("admission", "release")
        release = concurrent.futures.Future()
        role._physical_resource_release_flights[request] = release
        admission = asyncio.create_task(role._admit_inbound_data(
            request, "worker.interface.double", "run"
        ))
        await asyncio.sleep(0)
        assert not admission.done()
        assert role.running_limiter.active_request_count == 0
        if outcome == "cancel_waiter":
            admission.cancel()
            with pytest.raises(asyncio.CancelledError):
                await admission
            assert not release.cancelled()
        elif outcome == "cancel_request":
            role._local_cancel_reason = lambda _: "cancelled"
        role._physical_resource_release_flights.pop(request)
        if outcome == "release_failure":
            release.set_exception(RuntimeError("release failed"))
        else:
            release.set_result(None)
        if outcome == "release_failure":
            with pytest.raises(RuntimeError, match="release failed"):
                await admission
        elif outcome == "cancel_request":
            with pytest.raises(asyncio.CancelledError):
                await admission
        elif outcome == "success":
            await admission
            assert role.running_limiter.active_request_count == 1
            role.running_limiter.release(request)
        assert role.running_limiter.active_request_count == 0

    asyncio.run(asyncio.wait_for(run(), 2))


@pytest.mark.parametrize("active_cache_ms", [0, 1000])
def test_cancel_mark_wins_over_inflight_negative_read(active_cache_ms):
    request_key = RequestKey("session", "graph-call")
    entered, release = threading.Event(), threading.Event()

    def checker(request):
        assert request == request_key
        entered.set()
        assert release.wait(5)
        return False

    probe = ActivationCancelProbe(checker, active_cache_ms=active_cache_ms)
    with concurrent.futures.ThreadPoolExecutor(1) as executor:
        result = executor.submit(probe, request_key)
        try:
            assert entered.wait(2)
            probe.mark_cancelled(request_key)
            expiry = probe._cache[request_key][1]
            release.set()
            assert result.result(2) is True
            assert probe(request_key) is True
            assert probe._cache[request_key][1] == expiry
        finally:
            release.set()


@pytest.mark.parametrize("registered", [False, True])
def test_empty_preload_cleanup_does_not_dispatch(monkeypatch, registered):
    async def run():
        role = _metadata_role()
        request = RequestKey("session", "gc")
        if registered:
            role._preload_subscribed_by_gc[request] = set()

        async def unexpected(*args, **kwargs):
            raise AssertionError("empty cleanup dispatched a worker")

        monkeypatch.setattr(asyncio, "to_thread", unexpected)
        assert await role._unregister_preload_subscribers_async("session", gc_id="gc")
        assert not role._preload_subscribed_by_gc

    asyncio.run(run())


def test_preload_cleanup_does_not_block_loop_on_registration_lock():
    async def run():
        role = _metadata_role()
        locked = threading.Event()
        release = threading.Event()

        def hold():
            with role._preload_subscribers_lock:
                locked.set()
                release.wait(2)

        worker = threading.Thread(target=hold)
        worker.start()
        assert locked.wait(1)
        try:
            cleanup = asyncio.create_task(
                role._unregister_preload_subscribers_async("session", gc_id="gc")
            )
            await asyncio.sleep(0.02)
            assert not cleanup.done()
            release.set()
            assert await asyncio.wait_for(cleanup, 1)
        finally:
            release.set()
            worker.join()

    asyncio.run(run())


def test_preload_cleanup_retains_failed_rpc_for_retry():
    async def run():
        calls = []
        loop_thread = threading.get_ident()

        async def remove(**kwargs):
            assert threading.get_ident() == loop_thread
            calls.append(kwargs)
            return {"weights": len(calls) > 1}

        role = _metadata_role(memory_manager=SimpleNamespace(remove_session_subscribers_async=remove))
        request = RequestKey("session", "gc")
        endpoint = ("session", "worker", "127.0.0.1", 1234, None, ("weights",))
        role._preload_subscribed_by_gc[request] = {endpoint}
        role._preload_subscriber_refs[endpoint] = 1
        assert not await role._unregister_preload_subscribers_async("session", gc_id="gc")
        assert role._preload_subscriber_refs[endpoint] == 1
        assert await role._unregister_preload_subscribers_async("session", gc_id="gc")
        assert not role._preload_subscribed_by_gc
        assert not role._preload_subscriber_refs
        assert len(calls) == 2

    asyncio.run(run())
