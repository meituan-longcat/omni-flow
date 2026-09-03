from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from omni_flow.control_flow.protocol import RequestKey, ResultKind, make_result
from omni_flow.control_flow.roles import RoleImpl
from omni_flow.control_flow.transport import HandlerSet, InMemoryTransport, MessageFamily


@dataclass
class _Plan:
    graph_call_nodes: dict
    interface_nodes: dict
    nodes: set


class _BootstrapEngine:
    def __init__(self, transport, graph_id):
        self.transport = transport
        self.graph_id = graph_id
        self.calls = []

    async def bootstrap_remote_handler(
        self, request, node_key, graph_id, origin, *,
        idle_resource_releaser=None, pre_finish_finalizers=(),
    ):
        self.calls.append((
            request, node_key, graph_id, origin,
            idle_resource_releaser, pre_finish_finalizers,
        ))
        self.transport.bind_graph(request, graph_id)
        self.transport.register_handlers(
            request, node_key, HandlerSet(on_result=lambda _event: None)
        )


def test_process_dispatcher_is_http_independent_multi_graph_and_single_flight():
    async def scenario():
        transport = InMemoryTransport()
        plans = {
            "graph-a": _Plan(
                {"entry.graph_call.a": object()},
                {"worker.interface.a": object()},
                {"entry.graph_call.a", "worker.interface.a"},
            ),
            "graph-b": _Plan(
                {"entry.graph_call.b": object()},
                {"worker.interface.b": object()},
                {"entry.graph_call.b", "worker.interface.b"},
            ),
        }
        created = {}

        def factory(_plan, _forwards, **kwargs):
            graph_id = kwargs["graph_id"]
            engine = _BootstrapEngine(transport, graph_id)
            created[graph_id] = engine
            return engine

        role = RoleImpl(
            "worker", "", _compiled_plans=plans, transport=transport,
            engine_factory=factory, _test_mode=True,
        )
        assert role.http_server is None
        role.start()
        role._install_process_dispatcher()
        try:
            request_a = RequestKey("dispatcher", "a")
            first = make_result(
                request=request_a, sequence=0, kind=ResultKind.WAIT,
                data={"value": 1},
            )
            second = make_result(
                request=request_a, sequence=1, kind=ResultKind.WAIT,
                data={"value": 2},
            )
            await asyncio.gather(
                transport.handlers.dispatch(
                    request_a, "worker.interface.a", MessageFamily.RESULT,
                    first, graph_id="graph-a",
                ),
                transport.handlers.dispatch(
                    request_a, "worker.interface.a", MessageFamily.RESULT,
                    second, graph_id="graph-a",
                ),
            )
            assert len(created["graph-a"].calls) == 1

            request_b = RequestKey("dispatcher", "b")
            await transport.handlers.dispatch(
                request_b, "worker.interface.b", MessageFamily.RESULT,
                make_result(
                    request=request_b, sequence=0, kind=ResultKind.WAIT,
                    data={"value": 3},
                ),
                graph_id="graph-b",
            )
            assert set(created) == {"graph-a", "graph-b"}
            assert role._engines["graph-a"] is created["graph-a"]
            assert role._engines["graph-b"] is created["graph-b"]

            with pytest.raises(KeyError, match="unknown graph_id"):
                await role._bootstrap_remote_handler(
                    RequestKey("dispatcher", "unknown"),
                    "worker.interface.a", "missing", None,
                )
            with pytest.raises(ValueError, match="not owned"):
                bad = _Plan(
                    {"entry.graph_call.bad": object()},
                    {"other.interface.bad": object()},
                    {"entry.graph_call.bad", "other.interface.bad"},
                )
                role.plans["bad"] = bad
                await role._bootstrap_remote_handler(
                    RequestKey("dispatcher", "bad"),
                    "other.interface.bad", "bad", None,
                )
        finally:
            await role.stop_async()

    asyncio.run(scenario())
