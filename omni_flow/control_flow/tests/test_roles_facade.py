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
        for gate, flight in role._request_resource_release_flights.items()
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


def test_cancel_hook_invoker_keeps_sync_hook_on_event_loop_thread():
    async def run():
        event_loop_thread = threading.get_ident()
        called_from = []

        class Target:
            def cancel_generate(self, context):
                called_from.append(threading.get_ident())
                # Match synchronous backend hooks such as SGLang abort_request,
                # which require an event loop to be installed in this thread.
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


class _EngineHandle:
    def __init__(self, request, envelopes, idle_resource_releaser=None):
        self.request = request
        self._envelopes = list(envelopes)
        self._idle_resource_releaser = idle_resource_releaser
        self._idle_released = False
        self.cancel_reasons = []

    async def _release_idle(self):
        if self._idle_released:
            return
        self._idle_released = True
        if self._idle_resource_releaser is not None:
            result = self._idle_resource_releaser()
            if inspect.isawaitable(result):
                await result

    async def _iterate(self):
        for envelope in self._envelopes:
            await asyncio.sleep(0)
            if envelope.kind in {ResultKind.ERROR, ResultKind.SYSTEM_FINISH}:
                await self._release_idle()
            yield envelope

    def __aiter__(self):
        return self._iterate()

    async def wait(self):
        await self._release_idle()
        return tuple(self._envelopes)

    async def cancel(self, reason="user_cancel"):
        self.cancel_reasons.append(reason)


class _Engine:
    def __init__(self):
        self.started = []
        self.handles = {}
        self.gc_cancelled = []
        self.session_cancelled = []

    async def start_graph_call(
        self, request, graph_call, inputs, *, user_meta=None, cancel_pre_call=True,
        idle_resource_releaser=None,
        pre_finish_finalizers=(),
    ):
        self.started.append((request, graph_call, inputs, user_meta, cancel_pre_call))
        envelopes = [
            make_result(
                request=request, sequence=0, kind=ResultKind.WAIT,
                data={"token": 1},
            ),
            make_result(
                request=request, sequence=1, kind=ResultKind.BUSINESS_FINISH,
                data={"finish": True},
            ),
            make_system_finish(
                request=request, sequence=2,
                terminal_status=TerminalStatus.SUCCEEDED,
            ),
        ]
        handle = _EngineHandle(request, envelopes, idle_resource_releaser)
        self.handles[request] = handle
        return handle

    async def cancel_gc(self, request, reason="user_cancel", *, cancel_id=None):
        self.gc_cancelled.append((request, reason))
        return CancelReceipt(
            "cancel-gc", CancelReceiptState.DRAINED,
            target_gc_ids=(request.gc_id,),
        )

    async def cancel_session(self, session_id, reason="user_cancel", *, cancel_id=None):
        self.session_cancelled.append((session_id, reason))
        ids = tuple(key.gc_id for key in self.handles if key.session_id == session_id)
        return CancelReceipt("cancel-session", CancelReceiptState.DRAINED, ids)

    async def close(self):
        pass


class _MemoryManager:
    def __init__(self):
        self.lifecycle = []
        self.releases = []
        self.finalizations = 0
        self.stops = 0

    def session_global_params_lifecycle(self, **kwargs):
        self.lifecycle.append(kwargs)
        return True

    def release_tmp_cache(self, gc_id, session_id):
        self.releases.append((gc_id, session_id))

    def global_params_final_handle(self):
        self.finalizations += 1

    def stop(self):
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


def _role(engine=None, memory_manager=None):
    plan = _Plan(
        graph_call_nodes={"entry.graph_call.generate": object()},
        interface_nodes={},
        nodes={"entry.graph_call.generate"},
    )
    role = RoleImpl(
        "entry", "", _compiled_plans={"generate": plan},
        engine=engine or _Engine(), memory_manager=memory_manager,
        _test_mode=True,
    )
    role.graph_parsers = {"generate": _Parser()}
    return role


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
        "session_id": "s",
        "gc_id": "g",
        "wait_outputs_or": {},
        "finish_flags_or": {},
        "error": None,
    }


def test_start_iterates_legacy_results_and_releases_request_resources():
    async def run():
        engine = _Engine()
        memory = _MemoryManager()
        role = _role(engine, memory)
        handle = await role.start_graph_call(
            "generate", "session", {"prompt": "hello"}, gc_id="gc",
            cancel_pre_call=False,
        )
        results = [item async for item in handle]
        assert [item.wait_outputs_or for item in results] == [
            {"token": 1}, {}, {},
        ]
        assert results[-1].is_system_finish
        assert engine.started[0][-1] is False
        assert memory.lifecycle[0]["action"] == "acquire"
        assert memory.lifecycle[-1]["action"] == "release"
        # Idle and terminal cleanup belong to the same allocation epoch and
        # therefore join one completed release flight.
        assert memory.releases == [("gc", "session")]
        # Successful terminal cleanup retires the admission-barrier entry;
        # the context-owned gate remains available to any delayed callback.
        assert not role._request_resource_release_flights
        assert role.request_limiter.active_request_count == 0

    asyncio.run(run())


def test_graph_call_transport_owns_attachment_until_terminal(tmp_path):
    async def run():
        engine = _Engine()
        role = _role(engine)
        store = MediaBlobStore(
            owner_boot_id="boot",
            owner_host="127.0.0.1",
            root=tmp_path,
            fetch_port=1,
            start_server=False,
        )
        role._media_store = store
        role._media_staging_enabled = True
        encoded = base64.b64encode(b"audio").decode("ascii")

        handle = await role.start_graph_call(
            "generate",
            "session",
            {"input_request": {
                "audio": f"data:audio/wav;base64,{encoded}",
            }},
            gc_id="attachments",
        )
        staged = engine.started[0][2]
        uri = staged["input_request"]["audio"]
        assert MediaBlobRef.from_uri(uri).kind == "audio"
        assert store.used_bytes > 0

        assert [item async for item in handle]
        assert store.used_bytes == 0
        role._close_media_store()

    asyncio.run(run())


def test_attachment_staging_absorbs_repeated_cancel_before_scope_rollback(tmp_path):
    async def run():
        entered = threading.Event()
        allowed = threading.Event()

        class BlockingStore(MediaBlobStore):
            def stage_tree(self, scope_id, value):
                entered.set()
                assert allowed.wait(1)
                return super().stage_tree(scope_id, value)

        role = _role(_Engine())
        store = BlockingStore(
            owner_boot_id="boot",
            owner_host="127.0.0.1",
            root=tmp_path,
            fetch_port=1,
            start_server=False,
        )
        role._media_store = store
        role._media_staging_enabled = True
        encoded = base64.b64encode(b"audio").decode("ascii")
        start = asyncio.create_task(role.start_graph_call(
            "generate",
            "session",
            {"input_request": {
                "audio": f"data:audio/wav;base64,{encoded}",
            }},
            gc_id="staging-cancel",
        ))
        await asyncio.to_thread(entered.wait, 1)

        start.cancel()
        await asyncio.sleep(0)
        start.cancel()
        await asyncio.sleep(0)
        assert not start.done()

        # Scope ownership belongs to the store instance that created it, even
        # if Role shutdown clears its mutable store reference in the meantime.
        role._close_media_store()
        assert role._media_store is None
        allowed.set()
        with pytest.raises(asyncio.CancelledError):
            await start
        assert store.used_bytes == 0
        assert not (tmp_path / "boot").exists()

    asyncio.run(run())


def test_idle_request_resource_release_does_not_block_role_event_loop():
    async def run():
        entered = threading.Event()
        allowed = threading.Event()

        class BlockingMemory(_MemoryManager):
            def release_tmp_cache(self, gc_id, session_id):
                entered.set()
                assert allowed.wait(1.0)
                super().release_tmp_cache(gc_id, session_id)

        memory = BlockingMemory()
        role = _role(_Engine(), memory)
        request = RequestKey("session", "nonblocking-release")
        release = asyncio.create_task(
            role._release_idle_request_resources_async(request)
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
        entered = threading.Event()
        allowed = threading.Event()

        class BlockingMemory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def release_tmp_cache(self, gc_id, session_id):
                self.calls += 1
                if self.calls == 1:
                    entered.set()
                    assert allowed.wait(1.0)
                super().release_tmp_cache(gc_id, session_id)

        memory = BlockingMemory()
        role = _role(_Engine(), memory)
        request = RequestKey("multi-epoch-session", "stable-rid")

        first = asyncio.create_task(role._release_idle_request_resources_async(request))
        assert await asyncio.to_thread(entered.wait, 0.5)
        overlapping = asyncio.create_task(
            role._release_idle_request_resources_async(request)
        )
        await asyncio.sleep(0.02)
        assert memory.calls == 1

        allowed.set()
        await asyncio.gather(first, overlapping)
        assert memory.releases == [(request.gc_id, request.session_id)]

        # Later callbacks for the same idle epoch join its completed tombstone.
        await role._release_idle_request_resources_async(request)
        assert memory.releases == [(request.gc_id, request.session_id)]

        # Terminal cleanup belongs to that same context generation as well.
        await role._release_terminal_resources(request)
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert not role._request_resource_release_flights

        # A new graph-context generation gets a distinct gate even when its
        # stable RequestKey is reused. A delayed callback holding the old gate
        # cannot release this new generation.
        next_gate = _RequestResourceReleaseGate(request)
        await role._release_idle_request_resources_async(
            request, release_gate=next_gate
        )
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
        role = _role(_Engine(), memory)
        request = RequestKey("stable-session", "stable-gc")
        old_gate = _RequestResourceReleaseGate(request)

        await role._release_idle_request_resources_async(
            request, release_gate=old_gate
        )
        await role._release_idle_request_resources_async(
            request, release_gate=old_gate
        )
        assert memory.releases == [
            (request.gc_id, request.session_id),
            (request.gc_id, request.session_id),
        ]

        # Admission consumes only the process-wide barrier entry. The old
        # context keeps its completed generation gate for delayed callbacks.
        await role._await_session_request_resource_release_flights(request.session_id)
        new_gate = _RequestResourceReleaseGate(request)
        await role._release_idle_request_resources_async(
            request, release_gate=new_gate
        )
        assert len(memory.releases) == 3

        # The old terminal finalizer must join old_gate, not infer generation
        # from the reused RequestKey and release the new allocation epoch.
        await role._release_terminal_resources(
            request, release_gate=old_gate
        )
        assert len(memory.releases) == 3
        await role._release_terminal_resources(
            request, release_gate=new_gate
        )
        assert len(memory.releases) == 3
        assert not role._request_resource_release_flights
        assert not role._resource_cleanup_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_role_start_graph_call_injects_framework_owned_request_trace_metadata():
    async def run():
        engine = _Engine()
        role = _role(engine)
        role._timeline.begin_profile_session("profile")
        try:
            handle = await role.start_graph_call(
                "generate",
                "session",
                {},
                gc_id="gc",
                meta={"request_id": "request-42"},
                user_meta={
                    "tenant": "customer",
                    "_tl_request_trace_id": "client-spoofed",
                },
            )
            assert [item async for item in handle]
            propagated = engine.started[0][3]
            assert propagated["tenant"] == "customer"
            assert propagated["_tl_request_trace_id"] == "session:gc"
            assert propagated["_tl_request_id"] == "request-42"
            assert role._timeline.request_trace("session:gc") is not None
        finally:
            role._timeline.end_profile_session("profile")
            role._timeline.stop()
            timeline.config.set_enabled(False)
            timeline.config.set_request_trace_enabled(False)

    asyncio.run(run())


def test_compat_callback_false_cancels_but_still_delivers_system_finish():
    async def run():
        engine = _Engine()
        role = _role(engine)
        seen = []

        async def callback(result):
            seen.append(result)
            return not bool(result.wait_outputs_or)

        await role.graph_call_with_cancel(
            "generate", "session", {}, callback, gc_id="gc"
        )
        assert engine.handles[RequestKey("session", "gc")].cancel_reasons == [
            "on_result returned false"
        ]
        assert seen[-1].is_system_finish
        assert sum(item.is_system_finish for item in seen) == 1

    asyncio.run(run())


def test_cancel_facades_use_active_rid_registry_not_engine_cancel_api():
    async def run():
        engine = _Engine()
        role = _role(engine)
        registry = _CancelRegistry()
        role.server_register = registry

        await role.start_graph_call("generate", "s", {}, gc_id="g")
        gc_receipt = await role.cancel_graph_call("s", "g", reason="stop", wait=True)
        await role.start_graph_call("generate", "s", {}, gc_id="g2")
        session_receipt = await role.cancel_session("s", reason="shutdown", wait=True)

        assert gc_receipt == ["g"]
        assert session_receipt == ["g2"]
        assert engine.handles[RequestKey("s", "g")].cancel_reasons == ["stop"]
        assert engine.handles[RequestKey("s", "g2")].cancel_reasons == [
            "shutdown"
        ]
        assert engine.gc_cancelled == []
        assert engine.session_cancelled == []
        assert ("s", "g") in registry.marked
        assert ("s", "g2") in registry.marked
        assert registry.active == set()

    asyncio.run(run())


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

        role = _role()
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
    role = _role()
    role._capability_checker = lambda versions: checked.append(versions) or True
    role.start()
    assert role.is_alive()
    assert checked == []
    role.stop()
    assert role.is_alive()


def test_cancel_pre_call_ignores_discovery_only_prior_like_baseline():
    async def run():
        class UnavailableRole(RoleImpl):
            cancel_calls = 0

            async def cancel_graph_call(self, *args, **kwargs):
                self.cancel_calls += 1
                raise RuntimeError("control-plane unavailable")

        engine = _Engine()
        registry = _CancelRegistry()
        registry.active.add(("session", "prior"))
        role = UnavailableRole(
            "worker",
            "",
            _compiled_plans={"run": _Plan(
                graph_call_nodes={"worker.graph_call.generate": object()},
                interface_nodes={},
                nodes={"worker.graph_call.generate"},
            )},
            engine=engine,
            service_registry=registry,
            _test_mode=True,
        )

        handle = await role.start_graph_call(
            "generate", "session", {}, gc_id="next", cancel_pre_call=True,
        )
        assert [item async for item in handle]
        assert engine.started
        assert engine.started[-1][-1] is True
        assert role.cancel_calls == 0
        assert role.request_limiter.active_request_count == 0
        assert RequestKey("session", "next") not in role._active_graph_calls
        assert ("session", "prior") in registry.active

    asyncio.run(run())


def test_registry_capability_gate_probes_only_graph_participants():
    from omni_flow.control_flow.protocol import PROTOCOL_VERSION

    async def run():
        probed = []

        class Register:
            def get_all_roles(self):
                return {
                    "worker": {"one": SimpleNamespace(ip="worker", port=1)},
                    "metrics": {"one": SimpleNamespace(ip="metrics", port=2)},
                    "memory_manager_collision": {
                        "one": SimpleNamespace(ip="collision", port=3)
                    },
                }

        class HttpServer:
            async def send_request(self, **kwargs):
                probed.append(kwargs["host"])
                return {"capabilities": [PROTOCOL_VERSION]}

        role = _role()
        role.plans["other"] = _Plan(
            graph_call_nodes={}, interface_nodes={},
            nodes={"worker.run", "memory_manager_collision.run"},
        )
        role.server_register = Register()
        role.http_server = HttpServer()

        await role._verify_cluster_capabilities()

        assert probed == ["worker", "collision"]

    asyncio.run(run())


def test_registry_capability_gate_rejects_incompatible_graph_participant():
    async def run():
        class Register:
            def get_all_roles(self):
                return {
                    "worker": {"one": SimpleNamespace(ip="worker", port=1)},
                    "unrelated": {"one": SimpleNamespace(ip="unrelated", port=2)},
                }

        class HttpServer:
            async def send_request(self, **kwargs):
                if kwargs["host"] == "unrelated":
                    raise AssertionError("non-participant must not be probed")
                return {"capabilities": []}

        role = _role()
        role.plans["other"] = _Plan(
            graph_call_nodes={}, interface_nodes={}, nodes={"worker.run"},
        )
        role.server_register = Register()
        role.http_server = HttpServer()

        with pytest.raises(RuntimeError, match="role worker@worker:1 cannot mix"):
            await role._verify_cluster_capabilities()

    asyncio.run(run())


def test_role_start_finalizes_mm_and_stop_stops_mm_and_clears_batch_managers():
    class Manager:
        def __init__(self):
            self.stops = 0

        async def close(self):
            self.stops += 1

    memory = _MemoryManager()
    role = _role(memory_manager=memory)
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
    role = _role(memory_manager=memory)
    role.stop()
    assert memory.stops == 0
    assert role._status == "initializing"
    assert role.is_alive()


def test_default_infrastructure_advertises_instance_ipc_mm_and_wires_mm(
    monkeypatch,
):
    import omni_flow.control_flow.discovery.register as discovery_module
    import omni_flow.control_flow.roles.role as role_module
    import omni_flow.data_flow.memory_manager_client as mm_module
    import omni_flow.utils.zmq_server as zmq_module

    order = []

    class Server:
        ipc_path = "/tmp/role.ipc"

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self._running = False
            order.append("server:init")

        def start(self):
            self._running = True
            order.append("server:start")

        def stop(self):
            self._running = False
            order.append("http:stop")

        def register_route(self, path, *_args, **_kwargs):
            assert not self._running
            order.append(f"route:{path}")

        @staticmethod
        def get_local_ip():
            return "10.0.0.8"

        def get_actual_port(self):
            assert self._running
            order.append("server:actual-port")
            return 4321

    class Memory:
        _mm_port = 5432
        _mm_ipc_path = "/tmp/mm.ipc"

        def __init__(self, *, http_server):
            assert http_server._running
            self.http_server = http_server
            order.append("memory:init")

        def global_params_final_handle(self):
            order.append("memory:finalize")

        def stop(self):
            order.append("memory:stop")

    class Registry:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            order.append("registry:start")

        def stop(self):
            order.append("registry:stop")

    class Transport:
        def __init__(self, server, **kwargs):
            self.server = server
            self.kwargs = kwargs

        def set_bootstrap(self, callback):
            self.bootstrap = callback

        def register_routes(self):
            order.append("transport:routes")

    monkeypatch.setattr(zmq_module, "ZmqServer", Server)
    monkeypatch.setattr(mm_module, "MemoryManagerClient", Memory)
    monkeypatch.setattr(discovery_module, "ServiceRegistry", Registry)
    monkeypatch.setattr(role_module, "ZmqTransport", Transport)
    monkeypatch.setattr(
        role_module,
        "apply_cpu_affinity_from_env",
        lambda **_kwargs: order.append("affinity"),
    )
    monkeypatch.setenv("__OMNI_FLOW_SEND_TIMEOUT__", "321")

    plan = _Plan(
        graph_call_nodes={"entry.graph_call.generate": object()},
        interface_nodes={},
        nodes={"entry.graph_call.generate"},
    )

    class BusinessRole(RoleImpl):
        def _add_http_route_path(self, _server):
            order.append("business:routes")

        def __init__(self):
            super().__init__(
                "entry",
                "",
                _compiled_plans={"generate": plan},
            )
            assert isinstance(self.memory_manager, Memory)
            order.append("business:after-super")

    role = BusinessRole()
    role._build_default_infrastructure()

    assert order[0:2] == ["affinity", "server:init"]
    assert order.index("business:routes") < order.index("server:start")
    assert order.index("server:start") < order.index("server:actual-port")
    assert order.index("server:actual-port") < order.index("memory:init")
    assert order.index("memory:init") < order.index("business:after-super")
    assert role.instance_id == "10.0.0.8:4321"
    assert os.environ["__OMNI_FLOW_INSTANCE_ID__"] == role.instance_id
    assert role.server_register.kwargs["ipc_path"] == "/tmp/role.ipc"
    assert role.server_register.kwargs["memory_manager_port"] == 5432
    assert role.server_register.kwargs["memory_manager_ipc_path"] == "/tmp/mm.ipc"
    assert role.server_register.kwargs["boot_id"] == role.boot_id
    assert role.transport.kwargs["memory_manager"] is role.memory_manager
    assert role.transport.kwargs["local_endpoint"].ipc_path == "/tmp/role.ipc"
    assert role.transport.kwargs["send_timeout"] == 321.0
    assert f"route:{ROUTE_CANCEL_GRAPH_CALL}" in order
    assert not hasattr(role, "cancel_store")
    assert not hasattr(role, "_local_cancel_registry")
    assert not hasattr(role, "_outbox_dispatcher")
    assert not hasattr(role.transport, "cancel_handler")
    class Manager:
        def __init__(self, name):
            self.name = name

        async def close(self):
            order.append(self.name)

    role._batching_managers["dynamic"] = Manager("dynamic:stop")
    role._continue_batching_managers["continue"] = Manager("continue:stop")
    role._start_session_job_cleaner = lambda: None
    role._stop_session_job_cleaner = lambda: order.append("cleaner:stop")
    role.start()
    assert order.count("server:start") == 1
    role.stop()
    stop_order = [
        "registry:stop",
        "dynamic:stop",
        "continue:stop",
        "memory:stop",
        "http:stop",
        "cleaner:stop",
    ]
    assert [item for item in order if item in stop_order] == stop_order


def test_is_alive_preserves_pre_start_and_checks_enabled_runtime_threads():
    class Thread:
        def __init__(self, alive=True):
            self.alive = alive

        def is_alive(self):
            return self.alive

    role = _role()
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


def test_wait_lower_order_roles_uses_resource_replica_barrier_and_stops_probe(
    monkeypatch,
):
    import omni_flow.control_flow.discovery.register as discovery_module

    probes = []

    class Probe:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.calls = []
            self.stopped = False
            probes.append(self)

        def _load_role_from_redis(self, role_name):
            self.calls.append(role_name)
            return {
                "worker": [object()] * 6,
                "preprocessor": [object()],
            }[role_name]

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(discovery_module, "ServiceRegistry", Probe)
    role = _role()
    role.graph_parsers = {
        "run": SimpleNamespace(structured_graph=SimpleNamespace(
            roles=["entry", "worker", "preprocessor"],
            role_launch_orders={"worker": 0, "preprocessor": 1, "entry": 2},
        ))
    }
    role.resource_config = {
        "resources": {"resource_groups": [{
            "min_group_count": 2,
            "roles": [
                {"name": "worker", "resource": {"replicas": 3}},
                {"name": "entry", "resource": {"replicas": 9}},
            ],
        }]}
    }

    role.wait_lower_order_roles_ready(timeout=0.1, poll_interval=0.001)

    assert probes[0].kwargs["dp_size"] == 0
    assert probes[0].calls == ["preprocessor", "worker"] or set(
        probes[0].calls
    ) == {"preprocessor", "worker"}
    assert probes[0].stopped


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
    from omni_flow.data_flow.tensor_meta import TensorMeta
    from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

    registry = AdapterRegistry((_TensorMetaAdapter(), _AllocationInfoAdapter()))
    values = {
        "meta": TensorMeta([2], "float16", "cuda:0", value=None),
        "alloc": AllocationInfo("x", 4, 8, torch.float16, (2,)),
    }
    decoded = registry.decode(registry.encode(values))
    assert isinstance(decoded["meta"], TensorMeta)
    assert decoded["meta"].shape == [2]
    assert isinstance(decoded["alloc"], AllocationInfo)
    assert decoded["alloc"].dtype is torch.float16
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
    from omni_flow.data_flow.tensor_meta import TensorMeta

    async def run():
        loop_thread = threading.get_ident()
        called = []
        copy_entered = threading.Event()
        release_copy = threading.Event()

        class Memory(_MemoryManager):
            def copy_output_to_input(
                self, gc_id, session_id, payload, target_residencies=None
            ):
                called.append((
                    threading.get_ident(), gc_id, session_id, payload,
                ))
                copy_entered.set()
                release_copy.wait(1)
                return {
                    "tensor": ["allocation"],
                }

        role = _role(memory_manager=Memory())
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
    from omni_flow.data_flow.tensor_meta import TensorMeta

    async def run():
        copy_entered = threading.Event()
        release_copy = threading.Event()

        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.copy_payloads = []

            def copy_output_to_input(
                self, _gc_id, _session_id, payload, target_residencies=None
            ):
                self.copy_payloads.append(payload)
                if "tensor" in payload:
                    copy_entered.set()
                    release_copy.wait(1)
                return {name: [f"{name}-allocation"] for name in payload}

        memory = Memory()
        role = _role(memory_manager=memory)
        meta = TensorMeta(
            [8, 16], "float16", "cuda:0", source_ptr=123456,
            source_ip="127.0.0.1", transfer_session_id="transfer",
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
    from omni_flow.data_flow.tensor_meta import TensorMeta

    async def run():
        copy_entered = threading.Event()
        release_copy = threading.Event()

        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.copy_calls = 0

            def copy_output_to_input(
                self, _gc_id, _session_id, payload, target_residencies=None
            ):
                self.copy_calls += 1
                copy_entered.set()
                release_copy.wait(1)
                return {name: [f"{name}-allocation"] for name in payload}

        memory = Memory()
        role = _role(memory_manager=memory)
        meta = TensorMeta(
            [8, 16], "float16", "cuda:0", source_ptr=123456,
            source_ip="127.0.0.1", transfer_session_id="transfer",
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
        role._release_idle_request_resources(request)
        assert not role._inbound_tensor_copy_flights
        assert memory.releases == [(request.gc_id, request.session_id)]

    asyncio.run(run())


def test_inbound_singleflight_identity_tracks_event_and_transfer_semantics():
    from omni_flow.data_flow.tensor_meta import TensorMeta

    async def run():
        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = []

            def copy_output_to_input(
                self, _gc_id, _session_id, payload, target_residencies=None
            ):
                self.calls.append(payload)
                return {name: [f"allocation-{len(self.calls)}"] for name in payload}

        memory = Memory()
        role = _role(memory_manager=memory)
        common = dict(
            shape=[8], dtype="float16", device="cuda:0", source_ptr=123456,
            source_ip="127.0.0.1", transfer_session_id="transfer",
            source_transfer_chunk_lengths=[16], replica_group="replicas",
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
            "source_transfer_chunk_lengths": [8, 8],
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
    from omni_flow.data_flow.tensor_meta import TensorMeta

    async def run():
        class Memory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def copy_output_to_input(
                self, _gc_id, _session_id, payload, target_residencies=None
            ):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("copy failed")
                return {"tensor": ["allocation"]}

        memory = Memory()
        role = _role(memory_manager=memory)
        event = _data_event({
            "tensor": [TensorMeta(
                [8], "float16", "cuda:0", source_ptr=123456,
                source_ip="127.0.0.1", transfer_session_id="transfer",
            )],
        })
        assert await role._copy_inbound_tensor_meta(event) is event
        assert not role._inbound_tensor_copy_flights
        assert (await role._copy_inbound_tensor_meta(event)).payload == {
            "tensor": ["allocation"]
        }
        assert memory.calls == 2

    asyncio.run(run())


def test_zmq_late_tensor_delivery_opens_a_new_role_release_epoch():
    from omni_flow.data_flow.tensor_meta import TensorMeta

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
        role = _role(memory_manager=memory)
        role.transport = transport
        role._install_inbound_materialization_handler()
        event = _data_event({
            "tensor": [TensorMeta(
                [8], "float16", "cuda:0", source_ptr=123456,
                source_ip="127.0.0.1", transfer_session_id="transfer",
            )],
        })
        role._release_idle_request_resources(event.request)
        role.transport.register_handlers(
            event.request,
            event.target_node,
            HandlerSet(
                on_data=lambda _event: None,
                on_resource_activity=lambda: None,
            ),
        )
        await registered[0][2].on_data(event)
        role._release_idle_request_resources(event.request)

        assert memory.releases == [
            (event.request.gc_id, event.request.session_id),
            (event.request.gc_id, event.request.session_id),
        ]
        assert not role._inbound_tensor_copy_flights

    asyncio.run(run())


def test_inbound_local_allocation_info_bypasses_memory_manager_copy():
    import torch
    from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

    class Memory(_MemoryManager):
        def __init__(self):
            super().__init__()
            self.copy_calls = 0

        def copy_output_to_input(
            self, _gc_id, _session_id, _payload, target_residencies=None
        ):
            self.copy_calls += 1
            raise AssertionError("local AllocationInfo must bypass MM receive copy")

    async def run():
        memory = Memory()
        role = _role(memory_manager=memory)
        event = _data_event({
            "tensor": [
                AllocationInfo("x", 0, 4, torch.float32, (1,))
            ],
            "inline": [
                AllocationInfo("", 0, None, torch.int64, (1,), value=[7])
            ],
            "ordinary": ["plain-list"],
        })

        assert await role._copy_inbound_tensor_meta(event) is event
        assert memory.copy_calls == 0

    asyncio.run(run())


def test_inbound_mixed_payload_copies_only_tensor_meta_keys_and_merges():
    from omni_flow.data_flow.tensor_meta import TensorMeta

    class Memory(_MemoryManager):
        def __init__(self):
            super().__init__()
            self.calls = []

        def copy_output_to_input(
            self, _gc_id, _session_id, payload, target_residencies=None
        ):
            self.calls.append(payload)
            return {"tensor": ["allocation"]}

    async def run():
        memory = Memory()
        role = _role(memory_manager=memory)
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


def test_inbound_tensor_meta_copy_failure_keeps_legacy_raw_payload():
    from omni_flow.data_flow.tensor_meta import TensorMeta

    class Memory(_MemoryManager):
        def copy_output_to_input(
            self, _gc_id, _session_id, _payload, target_residencies=None
        ):
            raise RuntimeError("copy failed")

    async def run():
        role = _role(memory_manager=Memory())
        event = _data_event({
            "tensor": [TensorMeta([1], "float32", "cpu", value=[1.0])],
        })
        assert await role._copy_inbound_tensor_meta(event) is event

    asyncio.run(run())


def test_zmq_handler_decoration_copies_before_execution_handler():
    from omni_flow.data_flow.tensor_meta import TensorMeta

    async def run():
        seen = []
        resource_marks = []
        registered = []

        class Memory(_MemoryManager):
            def copy_output_to_input(
                self, _gc_id, _session_id, _payload, target_residencies=None
            ):
                return {"tensor": ["allocation"]}

        transport = object.__new__(ZmqTransport)

        def register(request, node_key, handlers, *, loop=None):
            registered.append((request, node_key, handlers, loop))

        transport.register_handlers = register
        role = _role(memory_manager=Memory())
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


def test_inbound_media_is_request_owned_before_transport_handler_runs(tmp_path):
    async def run():
        source = MediaBlobStore(
            owner_boot_id="source",
            owner_host="127.0.0.1",
            root=tmp_path,
            capacity_bytes=1024,
            fetch_port=1,
            start_server=False,
        )
        consumer = MediaBlobStore(
            owner_boot_id="consumer",
            owner_host="127.0.0.1",
            root=tmp_path,
            capacity_bytes=1024,
            fetch_port=1,
            start_server=False,
        )
        source_scope = source.new_scope_id()
        payload = b"realtime-audio"
        uri = source.stage_tree(
            source_scope,
            "data:audio/wav;base64," + base64.b64encode(payload).decode("ascii"),
        )
        registered = []
        transport = object.__new__(ZmqTransport)
        transport.register_handlers = (
            lambda request, node, handlers, loop=None:
            registered.append((request, node, handlers, loop))
        )
        role = _role(memory_manager=_MemoryManager())
        role._media_store = consumer
        role.transport = transport
        role._install_inbound_materialization_handler()
        event = _data_event({"audio": uri})
        entered = asyncio.Event()
        release_handler = asyncio.Event()
        seen = []

        async def execute(local_event):
            seen.append(local_event.payload["audio"])
            entered.set()
            await release_handler.wait()

        role.transport.register_handlers(
            event.request,
            event.target_node,
            HandlerSet(on_data=execute, on_resource_activity=lambda: None),
        )
        delivery = asyncio.create_task(registered[0][2].on_data(event))
        await entered.wait()
        localized = seen[0]
        assert isinstance(localized, LocalizedMediaUri)

        source.release_scope(source_scope)
        assert read_media_bytes(localized) == payload

        delivery.cancel()
        with pytest.raises(asyncio.CancelledError):
            await delivery
        assert read_media_bytes(localized) == payload

        role._release_idle_request_resources(event.request)
        assert consumer.used_bytes == 0
        assert event.request not in role._inbound_media_leases
        source.close()
        consumer.close()

    asyncio.run(run())


def test_inbound_media_inside_inline_tensor_meta_is_localized(tmp_path):
    from omni_flow.data_flow.tensor_meta import TensorMeta
    from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

    async def run():
        source = MediaBlobStore(
            owner_boot_id="source",
            owner_host="127.0.0.1",
            root=tmp_path,
            capacity_bytes=1024,
            fetch_port=1,
            start_server=False,
        )
        consumer = MediaBlobStore(
            owner_boot_id="consumer",
            owner_host="127.0.0.1",
            root=tmp_path,
            capacity_bytes=1024,
            fetch_port=1,
            start_server=False,
        )
        source_scope = source.new_scope_id()
        payload = b"inline-realtime-audio"
        uri = source.stage_tree(
            source_scope,
            "data:audio/wav;base64," + base64.b64encode(payload).decode("ascii"),
        )

        class Memory(_MemoryManager):
            def copy_output_to_input(
                self, _gc_id, _session_id, values, target_residencies=None
            ):
                item = values["audio"][0]
                return {
                    "audio": [
                        AllocationInfo(
                            "", 0, None, item.dtype, item.shape, value=item.value
                        )
                    ]
                }

        registered = []
        transport = object.__new__(ZmqTransport)
        transport.register_handlers = (
            lambda request, node, handlers, loop=None:
            registered.append((request, node, handlers, loop))
        )
        role = _role(memory_manager=Memory())
        role._media_store = consumer
        role.transport = transport
        role._install_inbound_materialization_handler()
        event = _data_event({
            "audio": [
                TensorMeta([], "str", "cpu", value=uri, is_tensor=False)
            ]
        })
        seen = []

        async def execute(local_event):
            seen.append(local_event.payload["audio"][0].value)

        role.transport.register_handlers(
            event.request,
            event.target_node,
            HandlerSet(on_data=execute, on_resource_activity=lambda: None),
        )
        await registered[0][2].on_data(event)
        localized = seen[0]
        assert isinstance(localized, LocalizedMediaUri)

        source.release_scope(source_scope)
        assert read_media_bytes(localized) == payload
        role._release_idle_request_resources(event.request)
        assert consumer.used_bytes == 0
        source.close()
        consumer.close()

    asyncio.run(run())


def test_zmq_scalar_data_does_not_mark_mm_resource_activity():
    async def run():
        resource_marks = []
        registered = []
        transport = object.__new__(ZmqTransport)

        def register(request, node_key, handlers, *, loop=None):
            registered.append((request, node_key, handlers, loop))

        transport.register_handlers = register
        role = _role(memory_manager=_MemoryManager())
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


def test_zmq_traced_handler_propagates_context_into_copy_worker(monkeypatch):
    from omni_flow.control_flow import function_tracing
    from omni_flow.data_flow.tensor_meta import TensorMeta

    async def run():
        loop_thread = threading.get_ident()
        starts = []
        attached_threads = []
        copy_contexts = []
        handler_contexts = []
        registered = []

        monkeypatch.setattr(
            function_tracing,
            "start",
            lambda trace_id, **kwargs: starts.append((trace_id, kwargs)) or True,
        )
        monkeypatch.setattr(
            function_tracing,
            "attach_current_thread",
            lambda: attached_threads.append(threading.get_ident()) or True,
        )

        class Memory(_MemoryManager):
            def copy_output_to_input(
                self, _gc_id, _session_id, _payload, target_residencies=None
            ):
                copy_contexts.append(function_tracing.current_metadata())
                return {"tensor": ["allocation"]}

        transport = object.__new__(ZmqTransport)

        def register(request, node_key, handlers, *, loop=None):
            registered.append((request, node_key, handlers, loop))

        transport.register_handlers = register
        role = _role(memory_manager=Memory())
        role.transport = transport
        role._install_inbound_materialization_handler()

        async def execute(_event):
            handler_contexts.append(function_tracing.current_metadata())

        event = _data_event(
            {"tensor": [TensorMeta([1], "float32", "cpu", value=[1.0])]},
            user_meta={
                "_request_meta": {"function_trace_id": "remote-trace"},
            },
        )
        role.transport.register_handlers(
            event.request,
            event.target_node,
            HandlerSet(on_data=execute),
        )
        await registered[0][2].on_data(event)

        expected = {
            "trace_id": "remote-trace",
            "gc_id": "copy-gc",
            "session_id": "copy-session",
        }
        assert starts == [("remote-trace", {"request_key": event.request})]
        assert attached_threads and attached_threads[0] != loop_thread
        assert copy_contexts == [expected]
        assert handler_contexts == [expected]
        assert function_tracing.current_metadata() == {}

    asyncio.run(run())


def test_zmq_untraced_handler_does_not_start_or_attach_trace(monkeypatch):
    from omni_flow.control_flow import function_tracing
    from omni_flow.data_flow.tensor_meta import TensorMeta

    async def run():
        registered = []

        monkeypatch.setattr(
            function_tracing,
            "start",
            lambda *_args, **_kwargs: pytest.fail(
                "an untraced request must not start function tracing"
            ),
        )
        monkeypatch.setattr(
            function_tracing,
            "attach_current_thread",
            lambda: pytest.fail(
                "an untraced request must not attach the executor worker"
            ),
        )

        class Memory(_MemoryManager):
            def copy_output_to_input(
                self, _gc_id, _session_id, _payload, target_residencies=None
            ):
                assert function_tracing.current_metadata() == {}
                return {"tensor": ["allocation"]}

        transport = object.__new__(ZmqTransport)

        def register(request, node_key, handlers, *, loop=None):
            registered.append((request, node_key, handlers, loop))

        transport.register_handlers = register
        role = _role(memory_manager=Memory())
        role.transport = transport
        role._install_inbound_materialization_handler()

        async def execute(_event):
            assert function_tracing.current_metadata() == {}

        event = _data_event({
            "tensor": [TensorMeta([1], "float32", "cpu", value=[1.0])],
        })
        role.transport.register_handlers(
            event.request,
            event.target_node,
            HandlerSet(on_data=execute),
        )
        await registered[0][2].on_data(event)

    asyncio.run(run())


def test_role_default_in_memory_transport_uses_explicit_wire_adapters(monkeypatch):
    import omni_flow.control_flow.execution.engine as engine_module

    captured = {}

    class Engine:
        def __init__(self, *_args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(engine_module, "ControlFlowEngine", Engine)
    role = _role()
    role._engines.clear()
    role._engine_factory = None

    assert isinstance(role._engine_for("generate"), Engine)
    registry = AdapterRegistry(captured["transport_adapters"])
    encoded = registry.encode(_data_event({"value": 1}).payload)
    assert encoded == {"value": 1}

    from omni_flow.data_flow.tensor_meta import TensorMeta
    encoded_meta = registry.encode(
        TensorMeta([1], "float32", "cpu", value=[1.0])
    )
    assert encoded_meta["__omni_transport_adapter_v1__"] == "omni.tensor-meta/v1"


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

        class WorkerRole(RoleImpl):
            async def double(self, meta, inputs):
                entered.set()
                await release.wait()
                return {"answer": inputs["request"] * 2}

            async def cancel_double(self, context):
                hook_contexts.append(context)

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
        await asyncio.sleep(0)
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


def test_cancel_endpoint_fences_before_hook_and_acks_before_engine_drain():
    async def run():
        from omni_flow.control_flow.execution.invocation import (
            ForwardInvocation,
            _CURRENT,
        )

        business_release = asyncio.Event()
        drain_entered = asyncio.Event()
        drain_release = asyncio.Event()
        hook_contexts = []

        class Engine(_Engine):
            async def cancel_gc(
                self, request, reason="user_cancel", *, cancel_id=None,
            ):
                drain_entered.set()
                await drain_release.wait()
                return CancelReceipt(
                    cancel_id or "cancel",
                    CancelReceiptState.DRAINED,
                    target_gc_ids=(request.gc_id,),
                )

        class WorkerRole(RoleImpl):
            async def double(self, meta, inputs):
                await business_release.wait()
                return {"answer": inputs["request"] * 2}

            async def cancel_double(self, context):
                assert self._local_cancel_reason(context.request) == context.reason
                hook_contexts.append(context)

        class HttpRequest:
            async def json(self):
                return {
                    "session_id": "endpoint",
                    "gc_id": "gc_id",
                    "interface": "double",
                    "cancel_id": "accepted-cancel",
                    "reason": "stop backend",
                    "wait": True,
                }

        role = WorkerRole(
            "worker",
            "",
            _compiled_plans={"run": _real_plan()},
            engine=Engine(),
            _test_mode=True,
        )
        request = RequestKey("endpoint", "gc_id")
        invocation = ForwardInvocation(
            request=request,
            node_key="worker.interface.double",
            activation_id="activation",
            group_id="group",
            user_meta={},
            config={"model": "unit"},
            base_path=(),
        )
        current_token = _CURRENT.set(invocation)
        try:
            stream = role._forward_fns["worker.interface.double"]({"request": 4})
            next_item = asyncio.create_task(anext(stream))
        finally:
            _CURRENT.reset(current_token)
        await asyncio.sleep(0)

        response = await asyncio.wait_for(
            role._handle_cancel_graph_call(HttpRequest()), 0.5
        )
        assert response == {
            "success": True,
            "cancelled_gc_ids": ["gc_id"],
            "accepted": True,
            "drain_pending": True,
        }
        assert len(hook_contexts) == 1
        assert role._local_cancel_reason(request) == "stop backend"
        await asyncio.wait_for(drain_entered.wait(), 0.5)
        cancel_tasks = tuple(role._cancel_tasks)
        assert cancel_tasks and not all(task.done() for task in cancel_tasks)

        class DrainRequest:
            async def json(self):
                return {
                    "session_id": "endpoint",
                    "gc_id": "gc_id",
                    "interface": "double",
                    "cancel_id": "accepted-cancel",
                    "reason": "stop backend",
                    "wait_for_drain": True,
                }

        status_task = asyncio.create_task(
            role._handle_cancel_graph_call(DrainRequest())
        )
        await asyncio.sleep(0)
        assert not status_task.done()

        drain_release.set()
        await asyncio.gather(*cancel_tasks)
        assert await status_task == {
            "success": True,
            "cancelled_gc_ids": ["gc_id"],
            "accepted": True,
            "drained": True,
        }
        business_release.set()
        assert await next_item == {"answer": 8}
        await stream.aclose()

    asyncio.run(run())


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

        role = _role()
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
        role = _role()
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
        role = _role()
        role.session_request_count_limit = 1
        legacy = role._acquire_request_cache_limit_lock("legacy-session")
        assert legacy is not None
        assert role.request_limiter.active_session_count == 1

        with pytest.raises(RuntimeError, match="limit"):
            await role.start_graph_call("generate", "new-session", {}, gc_id="blocked")

        legacy.__exit__(None, None, None)
        assert role.request_limiter.active_session_count == 0
        handle = await role.start_graph_call(
            "generate", "new-session", {}, gc_id="accepted"
        )
        assert role.request_limiter.active_session_count == 1
        assert role._acquire_request_cache_limit_lock("third-session") is None
        await handle.wait()
        assert role.request_limiter.active_session_count == 0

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


def test_role_cancel_reaches_graph_waiting_for_engine_admission():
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
            "worker", "", _compiled_plans={"run": _real_plan()},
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
        assert RequestKey("same", "second") not in role._active_graph_calls

        release_first.set()
        assert (await first.wait())[-1].is_system_finish

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_role_publishes_cancel_engine_before_global_lifecycle_admission():
    async def run():
        lifecycle_entered = asyncio.Event()
        release_lifecycle = asyncio.Event()

        class BlockedLifecycle:
            async def __aenter__(self):
                lifecycle_entered.set()
                await release_lifecycle.wait()

            async def __aexit__(self, *_args):
                return None

        engine = _Engine()
        role = _role(engine)
        role._global_param_groups_lifecycle = (
            lambda **_kwargs: BlockedLifecycle()
        )
        pending = asyncio.create_task(role.start_graph_call(
            "generate", "blocked-session", {}, gc_id="blocked-gc",
            cancel_pre_call=False,
        ))
        await lifecycle_entered.wait()

        request = RequestKey("blocked-session", "blocked-gc")
        control = role._active_graph_calls[request]
        assert control.engine_ready.done()
        assert control.engine_ready.result() is engine

        release_lifecycle.set()
        handle = await pending
        await handle.wait()

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_role_cancel_interrupts_global_lifecycle_admission_and_notifies_callback():
    async def run():
        lifecycle_entered = asyncio.Event()
        lifecycle_cancelled = asyncio.Event()
        cancel_callback_entered = asyncio.Event()
        release_cancel_callback = asyncio.Event()

        class BlockedLifecycle:
            async def __aenter__(self):
                lifecycle_entered.set()
                try:
                    await asyncio.Future()
                finally:
                    lifecycle_cancelled.set()

            async def __aexit__(self, *_args):
                raise AssertionError("an unentered lifecycle must not be exited")

        engine = _Engine()
        role = _role(engine)
        role._global_param_groups_lifecycle = (
            lambda **_kwargs: BlockedLifecycle()
        )
        cancel_notifications = []

        async def on_cancel():
            cancel_notifications.append("cancelled")
            cancel_callback_entered.set()
            await release_cancel_callback.wait()

        graph_call = asyncio.create_task(role.graph_call_with_cancel(
            "generate",
            "blocked-session",
            {},
            gc_id="blocked-gc",
            cancel_pre_call=False,
            on_result=lambda _result: True,
            on_cancel=on_cancel,
        ))
        await lifecycle_entered.wait()

        cancel_task = asyncio.create_task(role.cancel_graph_call(
            "blocked-session",
            "blocked-gc",
            cancel_id="cancel-during-admission",
            reason="stop before admission",
            wait=True,
        ))

        await cancel_callback_entered.wait()
        await asyncio.sleep(0.01)
        assert not cancel_task.done()
        assert not graph_call.done()

        release_cancel_callback.set()
        cancelled = await cancel_task

        assert cancelled == ["blocked-gc"]
        await graph_call
        assert lifecycle_cancelled.is_set()
        assert cancel_notifications == ["cancelled"]
        assert engine.started == []
        assert RequestKey("blocked-session", "blocked-gc") not in role._active_graph_calls

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_caller_cancel_does_not_orphan_global_lifecycle_admission():
    async def run():
        lifecycle_entered = asyncio.Event()
        lifecycle_cancelled = asyncio.Event()

        class BlockedLifecycle:
            async def __aenter__(self):
                lifecycle_entered.set()
                try:
                    await asyncio.Future()
                finally:
                    lifecycle_cancelled.set()

            async def __aexit__(self, *_args):
                raise AssertionError("an unentered lifecycle must not be exited")

        role = _role(_Engine())
        role._global_param_groups_lifecycle = (
            lambda **_kwargs: BlockedLifecycle()
        )
        request = RequestKey("caller-cancel-session", "caller-cancel-gc")
        pending = asyncio.create_task(role.start_graph_call(
            "generate",
            request.session_id,
            {},
            gc_id=request.gc_id,
            cancel_pre_call=False,
        ))
        await lifecycle_entered.wait()

        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending

        assert lifecycle_cancelled.is_set()
        assert request not in role._active_graph_calls

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_role_cancel_at_lifecycle_admission_releases_acquired_lifecycle():
    async def run():
        lifecycle_exited = asyncio.Event()
        request = RequestKey("simultaneous-session", "simultaneous-gc")

        class CancelAsEnteredLifecycle:
            async def __aenter__(self):
                await role._cancel_request_local(
                    request,
                    cancel_id="cancel-as-entered",
                    reason="stop as lifecycle enters",
                )
                return self

            async def __aexit__(self, *_args):
                lifecycle_exited.set()
                return None

        engine = _Engine()
        role = _role(engine)
        role._global_param_groups_lifecycle = (
            lambda **_kwargs: CancelAsEnteredLifecycle()
        )
        cancel_notifications = []

        await role.graph_call_with_cancel(
            "generate",
            request.session_id,
            {},
            gc_id=request.gc_id,
            cancel_pre_call=False,
            on_result=lambda _result: True,
            on_cancel=lambda: cancel_notifications.append("cancelled"),
        )

        assert lifecycle_exited.is_set()
        assert cancel_notifications == ["cancelled"]
        assert engine.started == []
        assert request not in role._active_graph_calls

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_interface_cancel_bridges_to_engine_owner_event_loop():
    owner_loop = asyncio.new_event_loop()
    ready = threading.Event()

    def serve():
        asyncio.set_event_loop(owner_loop)
        ready.set()
        owner_loop.run_forever()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    ready.wait(timeout=1.0)
    request = RequestKey("cross-loop-cancel", "gc")
    seen = []

    class Engine(_Engine):
        def __init__(self):
            super().__init__()
            self._context_lock = threading.RLock()
            self._context_flights = {}
            self._contexts = {
                request: SimpleNamespace(coordinators={
                    "worker.interface.double": SimpleNamespace(
                        runtime=SimpleNamespace(_owner_loop=owner_loop)
                    )
                })
            }

        async def cancel_gc(
            self, current, reason="user_cancel", *, cancel_id=None,
        ):
            seen.append((asyncio.get_running_loop(), current, reason, cancel_id))
            return CancelReceipt(
                cancel_id or "cancel",
                CancelReceiptState.DRAINED,
                target_gc_ids=(current.gc_id,),
            )

        async def cancel_gc_threadsafe(
            self, current, reason="user_cancel", *, cancel_id=None,
        ):
            future = asyncio.run_coroutine_threadsafe(
                self.cancel_gc(current, reason, cancel_id=cancel_id), owner_loop
            )
            return await asyncio.wrap_future(future)

    try:
        async def run():
            role = _role(Engine())
            await role._cancel_existing_engines_local(
                request,
                cancel_id="cross-loop-id",
                reason="cross-loop-reason",
            )

        asyncio.run(asyncio.wait_for(run(), 2.0))
        assert seen == [(
            owner_loop,
            request,
            "cross-loop-reason",
            "cross-loop-id",
        )]
    finally:
        owner_loop.call_soon_threadsafe(owner_loop.stop)
        thread.join(timeout=1.0)
        owner_loop.close()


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

    from omni_flow.data_flow.tensor_meta import TensorMeta
    from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

    class InlineMemoryManager(_MemoryManager):
        appended = None

        def wrap_output_for_return(self, values):
            result = {}
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    result[key] = [AllocationInfo(
                        tensor_name="", offset=0, size=value.nbytes,
                        dtype=value.dtype, shape=tuple(value.shape),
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
                        tensor_name="", offset=0, size=None,
                        dtype=dtype, shape=(len(value),), value=value,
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
    role = _role(memory_manager=memory_manager)
    original = torch.tensor([[11, 12], [13, 14]], dtype=torch.int64)
    inline_tensor = memory_manager.wrap_output_for_return(
        {"history_input_ids": original}
    )["history_input_ids"]
    parse_text_ids = [21, 22]
    ordinary_control_list = ["keep", "as-list"]
    remote_meta = TensorMeta(
        shape=[1], dtype="torch.int64", device="cpu", value=[31],
        is_tensor=True,
    )

    wrapped = role._wrap_legacy_inputs({
        "history_input_ids": inline_tensor,
        # This is the exact intermediate shape emitted by parse_request:
        # prompt_ids is list[int], then wrap_output_for_return is called.
        "text_ids": memory_manager.wrap_output_for_return(
            {"text_ids": parse_text_ids}
        )["text_ids"],
        "control_tags": ordinary_control_list,
        "remote_tensor": [remote_meta],
    })
    decoded = memory_manager.get_real_tensor({
        "history_input_ids": wrapped["history_input_ids"],
        "text_ids": wrapped["text_ids"],
        "control_tags": wrapped["control_tags"],
    })

    # Simulate merge_input -> _write_one_page -> history_info append.  The
    # production client asserts that every history value is a torch.Tensor.
    memory_manager.append_to_global_parameters(
        "history_info", "session", "gc",
        {
            "history_input_ids": decoded["text_ids"],
            "history_input_hash_ids": decoded["text_ids"],
        },
    )

    assert isinstance(decoded["history_input_ids"], torch.Tensor)
    assert decoded["history_input_ids"].dtype == torch.int64
    assert decoded["history_input_ids"].shape == original.shape
    assert torch.equal(decoded["history_input_ids"], original)
    assert isinstance(decoded["text_ids"], torch.Tensor)
    assert decoded["text_ids"].tolist() == parse_text_ids
    assert decoded["control_tags"] == ordinary_control_list
    assert not isinstance(decoded["control_tags"], torch.Tensor)
    assert memory_manager.appended is not None
    assert wrapped["remote_tensor"] == [remote_meta]
    assert wrapped["remote_tensor"][0] is remote_meta


def test_legacy_input_wrapper_flattens_abc_selected_allocation_frames():
    import torch
    from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

    class Memory(_MemoryManager):
        @staticmethod
        def wrap_output_for_return(_values):
            raise AssertionError("already wrapped ABC values must not be re-wrapped")

    first = AllocationInfo("pool", 0, 4, torch.float32, (1,))
    second = AllocationInfo("pool", 4, 4, torch.float32, (1,))
    role = _role(memory_manager=Memory())

    assert role._wrap_legacy_inputs({
        "image_embeds": [[first], [second]],
    }) == {"image_embeds": [first, second]}


def test_legacy_input_wrapper_preserves_abc_input_facets():
    import torch
    from omni_flow.control_flow.runtime import GroupedInputs
    from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

    class Memory(_MemoryManager):
        @staticmethod
        def wrap_output_for_return(_values):
            raise AssertionError("already wrapped ABC values must not be re-wrapped")

    first = AllocationInfo("pool", 0, 4, torch.float32, (1,))
    second = AllocationInfo("pool", 4, 4, torch.float32, (1,))
    role = _role(memory_manager=Memory())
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
    role = _role(memory_manager=Memory())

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
        assert not role._active_handles
        assert not role._resource_cleanup_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_resource_cleanup_singleflight_is_reusable_for_rebootstrap_generation():
    async def run():
        memory = _MemoryManager()
        role = _role(memory_manager=memory)
        request = RequestKey("rebootstrap-session", "rebootstrap-gc")

        await asyncio.gather(
            role._release_terminal_resources(request),
            role._release_terminal_resources(request),
        )
        assert memory.releases == [(request.gc_id, request.session_id)]
        assert not role._resource_cleanup_flights

        # Repeated cleanup before another admission is still the same epoch.
        await role._release_terminal_resources(request)
        assert memory.releases == [(request.gc_id, request.session_id)]

        # A rebootstrap generation owns a distinct release gate even when its
        # stable RequestKey is reused.
        next_gate = _RequestResourceReleaseGate(request)
        await role._release_terminal_resources(
            request, release_gate=next_gate
        )
        assert memory.releases == [
            (request.gc_id, request.session_id),
            (request.gc_id, request.session_id),
        ]
        assert not role._resource_cleanup_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_role_admission_waits_only_for_same_session_resource_release():
    async def run():
        release_entered = threading.Event()
        release_allowed = threading.Event()

        class BlockingMemory(_MemoryManager):
            def release_tmp_cache(self, gc_id, session_id):
                if gc_id == "previous":
                    release_entered.set()
                    assert release_allowed.wait(1.0)
                super().release_tmp_cache(gc_id, session_id)

        engine = _Engine()
        memory = BlockingMemory()
        role = _role(engine, memory)
        predecessor = RequestKey("same-session", "previous")
        release = asyncio.create_task(
            role._release_idle_request_resources_async(predecessor)
        )
        assert await asyncio.to_thread(release_entered.wait, 0.5)

        same_session = asyncio.create_task(role.start_graph_call(
            "generate",
            "same-session",
            {},
            gc_id="next",
            cancel_pre_call=False,
        ))
        await asyncio.sleep(0.02)
        assert not same_session.done()
        assert not engine.started
        assert not memory.lifecycle

        # A different session does not join this physical MM release flight.
        other = await role.start_graph_call(
            "generate",
            "other-session",
            {},
            gc_id="other",
            cancel_pre_call=False,
        )
        assert [item[0] for item in engine.started] == [
            RequestKey("other-session", "other")
        ]

        release_allowed.set()
        await release
        following = await same_session
        assert [item[0] for item in engine.started] == [
            RequestKey("other-session", "other"),
            RequestKey("same-session", "next"),
        ]

        await other.wait()
        await following.wait()
        # Successful terminal cleanup must not retain one Future per inactive
        # session in the long-lived Role.
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_cancelled_session_release_waiter_does_not_cancel_shared_flight():
    async def run():
        release_entered = threading.Event()
        release_allowed = threading.Event()

        class BlockingMemory(_MemoryManager):
            def release_tmp_cache(self, gc_id, session_id):
                release_entered.set()
                assert release_allowed.wait(1.0)
                super().release_tmp_cache(gc_id, session_id)

        role = _role(_Engine(), BlockingMemory())
        request = RequestKey("cancel-waiter-session", "previous")
        release = asyncio.create_task(
            role._release_idle_request_resources_async(request)
        )
        assert await asyncio.to_thread(release_entered.wait, 0.5)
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
        assert role._request_resource_release_flights[release_gate] is shared_flight

        # A later admission still observes and consumes the completed flight.
        await role._await_session_request_resource_release_flights(request.session_id)
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_cancelled_release_owner_keeps_queued_worker_and_shared_flight_alive():
    async def run():
        release_entered = threading.Event()
        release_allowed = threading.Event()

        class BlockingMemory(_MemoryManager):
            def release_tmp_cache(self, gc_id, session_id):
                release_entered.set()
                assert release_allowed.wait(1.0)
                super().release_tmp_cache(gc_id, session_id)

        memory = BlockingMemory()
        role = _role(_Engine(), memory)
        request = RequestKey("cancel-owner-session", "previous")
        owner = asyncio.create_task(
            role._release_idle_request_resources_async(request)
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
        role = _role(_Engine(), memory)
        request = RequestKey("schedule-failure-session", "previous")
        class FailingExecutor:
            def submit(self, *_args, **_kwargs):
                raise RuntimeError("worker submission unavailable")

            def shutdown(self, *, wait=True):
                pass

        role._request_resource_release_executor = FailingExecutor()
        release = role._release_idle_request_resources_async(request)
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
        release_entered = threading.Event()
        release_allowed = threading.Event()

        class BlockingMemory(_MemoryManager):
            def release_tmp_cache(self, gc_id, session_id):
                release_entered.set()
                assert release_allowed.wait(1.0)
                super().release_tmp_cache(gc_id, session_id)

            def stop(self):
                assert self.releases == [("previous", "stop-session")]
                super().stop()

        memory = BlockingMemory()
        role = _role(_Engine(), memory)
        role.start()
        request = RequestKey("stop-session", "previous")
        owner = asyncio.create_task(
            role._release_idle_request_resources_async(request)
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
        role = _role(_Engine(), memory)
        role.start()
        attempts = 0

        def stop_backend():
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


def test_shutdown_claim_rejects_late_local_graph_admission():
    async def run():
        close_entered = asyncio.Event()
        close_allowed = asyncio.Event()

        class BlockingCloseEngine(_Engine):
            async def close(self):
                close_entered.set()
                await close_allowed.wait()

        memory = _MemoryManager()
        engine = BlockingCloseEngine()
        role = _role(engine, memory)
        role.start()
        stopping = asyncio.create_task(role.stop_async())
        await close_entered.wait()
        with pytest.raises(RuntimeError, match="not accepting graph work"):
            await role.start_graph_call(
                "generate", "late-session", {"prompt": "late"}
            )
        assert engine.started == []
        close_allowed.set()
        await stopping

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_shutdown_waits_for_inflight_local_admission_before_engine_snapshot():
    async def run():
        capability_entered = asyncio.Event()
        capability_allowed = asyncio.Event()

        async def check_capabilities(_versions):
            capability_entered.set()
            await capability_allowed.wait()
            return True

        memory = _MemoryManager()
        engine = _Engine()
        role = _role(engine, memory)
        role._capability_checker = check_capabilities
        role.start()
        admission = asyncio.create_task(role.start_graph_call(
            "generate", "inflight-session", {"prompt": "wait"},
            gc_id="inflight-gc",
        ))
        await capability_entered.wait()

        stopping = asyncio.create_task(role.stop_async())
        await asyncio.sleep(0.02)
        assert not stopping.done()
        assert memory.stops == 0

        capability_allowed.set()
        handle = await admission
        assert handle.request == RequestKey("inflight-session", "inflight-gc")
        await stopping
        assert len(engine.started) == 1
        assert memory.stops == 1

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_concurrent_synchronous_stop_callers_join_one_shutdown_flight():
    memory = _MemoryManager()
    role = _role(_Engine(), memory)
    role.start()
    with role._engine_lock:
        role._engines.clear()
    backend_entered = threading.Event()
    backend_allowed = threading.Event()
    backend_calls = 0

    def stop_backend():
        nonlocal backend_calls
        backend_calls += 1
        backend_entered.set()
        assert backend_allowed.wait(1.0)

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


def test_remote_role_bootstrap_waits_for_same_session_resource_release():
    async def run():
        release_entered = threading.Event()
        release_allowed = threading.Event()

        class BlockingMemory(_MemoryManager):
            def release_tmp_cache(self, gc_id, session_id):
                if gc_id == "previous":
                    release_entered.set()
                    assert release_allowed.wait(1.0)
                super().release_tmp_cache(gc_id, session_id)

        class RemoteEngine(_Engine):
            def __init__(self):
                super().__init__()
                self.bootstrapped = []
                self.finalizers = ()

            async def bootstrap_remote_handler(
                self,
                request,
                node_key,
                graph_id,
                origin,
                *,
                idle_resource_releaser=None,
                pre_finish_finalizers=(),
            ):
                self.bootstrapped.append((request, node_key, graph_id, origin))
                self.finalizers = tuple(pre_finish_finalizers)

        engine = RemoteEngine()
        memory = BlockingMemory()
        role = _role(engine, memory)
        role._bound_global_param_names = lambda: set()
        predecessor = RequestKey("remote-session", "previous")
        release = asyncio.create_task(
            role._release_idle_request_resources_async(predecessor)
        )
        assert await asyncio.to_thread(release_entered.wait, 0.5)
        request = RequestKey("remote-session", "next")
        pending = asyncio.create_task(role._bootstrap_remote_handler(
            request,
            "entry.graph_call.generate",
            "generate",
            None,
        ))
        await asyncio.sleep(0.02)
        assert not pending.done()
        assert not engine.bootstrapped
        assert not memory.lifecycle

        release_allowed.set()
        await release
        await pending
        assert engine.bootstrapped == [(
            request,
            "entry.graph_call.generate",
            "generate",
            None,
        )]
        assert engine.finalizers
        await engine.finalizers[0]()
        assert not role._request_resource_release_flights
        await role._await_session_request_resource_release_flights(request.session_id)
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_session_release_barrier_returns_immediately_without_active_flight():
    async def run():
        role = _role(_Engine(), _MemoryManager())
        await asyncio.wait_for(
            role._await_session_request_resource_release_flights("idle-session"),
            0.1,
        )
        assert not role._request_resource_release_flights

    asyncio.run(asyncio.wait_for(run(), 3.0))


def test_async_request_resource_release_publishes_flight_before_worker_submission():
    async def run():
        role = _role(_Engine(), _MemoryManager())
        request = RequestKey("publish-session", "previous")

        release_awaitable = role._release_idle_request_resources_async(request)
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
        release_entered = threading.Event()
        release_allowed = threading.Event()

        class FailOnceMemory(_MemoryManager):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def release_tmp_cache(self, gc_id, session_id):
                self.calls += 1
                if self.calls == 1:
                    release_entered.set()
                    assert release_allowed.wait(1.0)
                    raise RuntimeError("MM release failed once")
                super().release_tmp_cache(gc_id, session_id)

        memory = FailOnceMemory()
        role = _role(_Engine(), memory)
        request = RequestKey("retry-release-session", "previous")
        release = asyncio.create_task(
            role._release_idle_request_resources_async(request)
        )
        assert await asyncio.to_thread(release_entered.wait, 0.5)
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

        role = _role(_Engine(), _MemoryManager())
        request = RequestKey("media-release-session", "previous")
        lease = FailOnceLease()
        role._inbound_media_leases[request] = [lease]

        with pytest.raises(RuntimeError, match="media release failed once"):
            await role._release_idle_request_resources_async(request)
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

            def release_tmp_cache(self, gc_id, session_id):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("MM release failed before admission")
                super().release_tmp_cache(gc_id, session_id)

        memory = FailOnceMemory()
        role = _role(_Engine(), memory)
        request = RequestKey("late-retry-session", "previous")

        with pytest.raises(RuntimeError, match="failed before admission"):
            await role._release_idle_request_resources_async(request)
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

            def release_tmp_cache(self, gc_id, session_id):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("MM release failed before concurrent admission")
                super().release_tmp_cache(gc_id, session_id)

        memory = FailOnceMemory()
        role = _role(_Engine(), memory)
        request = RequestKey("atomic-retry-session", "previous")
        with pytest.raises(RuntimeError, match="concurrent admission"):
            await role._release_idle_request_resources_async(request)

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
        role = _role(memory_manager=_MemoryManager())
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
        role = _role(memory_manager=memory)
        manager = Manager()
        role._batching_managers["manager"] = manager
        request = RequestKey("cleanup-session", "cleanup-gc")

        await role._release_terminal_resources(request)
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
