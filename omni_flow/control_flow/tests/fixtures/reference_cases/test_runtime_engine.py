from __future__ import annotations

import asyncio

from omni_flow.control_flow.graph.compiler import GroupKind, compile_graph
from omni_flow.control_flow.graph.graph_parser import Dependency, Graph, GraphCallNode, InterfaceNode
from omni_flow.control_flow.protocol import RequestKey, direct_activation_id
from omni_flow.control_flow.runtime import ActivationRequest, DeterministicEngine


def test_deterministic_engine_runs_linear_direct_graph_without_prefetch_or_wire_assumptions():
    asyncio.run(_scenario())


async def _scenario():
    root = GraphCallNode(
        role="entry",
        call_name="start",
        inputs_or=[[Dependency(source='Placeholder(name="request")', local_name='Placeholder(name="request")')]],
    )
    a = InterfaceNode(
        role="worker",
        interface_name="a",
        inputs_or=[[Dependency(source=root.full_name, source_output="request", local_name="request")]],
    )
    b = InterfaceNode(
        role="worker",
        interface_name="b",
        inputs_or=[[Dependency(source=a.full_name, source_output="a_out", local_name="value")]],
    )
    structured = Graph(
        roles=["entry", "worker"],
        graph_call_nodes={root.full_name: root},
        interface_nodes={a.full_name: a, b.full_name: b},
        all_nodes=[root, a, b],
    )
    plan = compile_graph(structured)
    engine = DeterministicEngine(
        plan,
        {
            a.full_name: lambda payload: {"a_out": payload["request"] + 1},
            b.full_name: lambda payload: {"done": payload["value"] * 2},
        },
    )
    request = RequestKey("session", "linear")
    source = ActivationRequest(
        request=request,
        activation_id=direct_activation_id(request, a.full_name, "input_0", "source"),
        node_key=a.full_name,
        group_id="input_0",
        kind=GroupKind.DIRECT,
        payload={"request": 3},
        base_path=(),
        contributing_events=(),
    )
    await engine.start()
    try:
        await engine.execute(source)
        assert len(engine.transport.pending) == 1
        actions = await engine.transport.deliver(engine.receive)
        assert len(actions) == 1 and actions[0].payload == {"value": 4}
        await engine.run_ready()
        assert engine.completed[-1].node_key == b.full_name
        assert engine.completed[-1].payload == {"value": 4}
    finally:
        await engine.close()
