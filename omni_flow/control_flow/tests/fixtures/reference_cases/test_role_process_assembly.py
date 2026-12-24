from __future__ import annotations

import asyncio

import pytest

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.protocol import RequestKey
from omni_flow.control_flow.roles import RoleImpl
from omni_flow.control_flow.transport import InMemoryTransport
from omni_flow.control_flow.tests.test_execution_engine import ROOT, dep, iface, make_plan, n


def test_process_bootstrap_is_http_independent_multi_graph_and_single_flight():
    async def scenario():
        transport = InMemoryTransport()
        plans = {
            f"graph-{name}": make_plan(
                iface(name, [dep(ROOT, "request", "request")]),
                waits=([dep(n(name), "answer", "answer")],),
            )
            for name in ("a", "b")
        }
        created = {}

        def factory(plan, forwards, **kwargs):
            engine = ControlFlowEngine(plan, forwards, **kwargs)
            assert kwargs["graph_id"] not in created
            created[kwargs["graph_id"]] = engine
            return engine

        role = RoleImpl(
            "worker", "", _compiled_plans=plans, transport=transport,
            engine_factory=factory, _test_mode=True,
        )
        role._forward_fns.update({
            n(name): lambda value: {"answer": value["request"] + 1}
            for name in ("a", "b")
        })
        assert role.http_server is None
        role.start()
        role._install_process_dispatcher()
        try:
            request_a = RequestKey("dispatcher", "a")
            await asyncio.gather(*(
                role._bootstrap_remote_handler(request_a, n("a"), "graph-a", None)
                for _ in range(2)
            ))
            assert len(created["graph-a"]._contexts) == 1
            assert transport.handlers.has_handler(request_a, n("a"))

            request_b = RequestKey("dispatcher", "b")
            await role._bootstrap_remote_handler(request_b, n("b"), "graph-b", None)
            assert len(created["graph-b"]._contexts) == 1
            assert transport.handlers.has_handler(request_b, n("b"))
            assert set(created) == {"graph-a", "graph-b"}
            assert all(role._engines[gid] is engine for gid, engine in created.items())
            assert role.http_server is None

            with pytest.raises(KeyError, match="unknown graph_id"):
                await role._bootstrap_remote_handler(
                    RequestKey("dispatcher", "unknown"), n("a"), "missing", None,
                )
            with pytest.raises(ValueError, match="not owned"):
                await role._bootstrap_remote_handler(
                    RequestKey("dispatcher", "bad"), ROOT, "graph-a", None,
                )
        finally:
            await role.stop_async()

    asyncio.run(asyncio.wait_for(scenario(), 10))
