from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from omni_flow.control_flow.execution import ControlFlowEngine
from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import (
    Dependency,
    Graph,
    GraphCallNode,
    InterfaceNode,
    LoadBalanceInfo,
)
from omni_flow.control_flow.protocol import RequestKey


ROOT = "entry.graph_call.run"


def node(name: str) -> str:
    return f"worker.interface.{name}"


def dependency(source: str, source_field: str, target_field: str) -> Dependency:
    return Dependency(
        source=source,
        source_output=source_field,
        local_name=target_field,
    )


def external(name: str) -> Dependency:
    marker = f'Placeholder(name="{name}")'
    return Dependency(source=marker, local_name=marker)


def interface(
    name: str,
    *groups: Sequence[Dependency],
    abc: Mapping[str, Any] | None = None,
    slb: bool = False,
    input_name_map: Mapping[str, str] | None = None,
    output_name_map: Mapping[str, str] | None = None,
    name_map_pairs: Sequence[str] = (),
    passthrough_keys: Mapping[str, Mapping[str, Any]] | None = None,
    config: Mapping[str, Any] | None = None,
) -> InterfaceNode:
    return InterfaceNode(
        role="worker",
        interface_name=name,
        inputs_or=[list(group) for group in groups],
        activate_by_count=dict(abc or {}),
        load_balance=(
            LoadBalanceInfo(
                "SessionLoadBalance", {"keep_sequential_order": True}
            )
            if slb
            else None
        ),
        input_name_map=dict(input_name_map or {}),
        output_name_map=dict(output_name_map or {}),
        name_map_pairs=list(name_map_pairs),
        passthrough_keys={
            key: dict(value) for key, value in (passthrough_keys or {}).items()
        },
        config=dict(config or {}),
    )


def make_plan(
    *interfaces: InterfaceNode,
    input_fields: Sequence[str] = ("request",),
    waits: Iterable[Sequence[Dependency]] = (),
    finishes: Iterable[Sequence[Dependency]] = (),
):
    call = GraphCallNode(
        role="entry",
        call_name="run",
        inputs_or=[[external(field) for field in input_fields]],
        wait_outputs_or=[list(group) for group in waits],
        finish_flags_or=[list(group) for group in finishes],
    )
    graph = Graph(
        roles=["entry", "worker"],
        interface_nodes={item.full_name: item for item in interfaces},
        graph_call_nodes={call.full_name: call},
        all_nodes=[call, *interfaces],
    )
    return compile_graph(graph)


def run(coroutine, timeout: float = 5.0):
    return asyncio.run(asyncio.wait_for(coroutine, timeout))


async def execute(
    plan,
    forwards,
    *,
    inputs: Any,
    session_id: str = "session",
    gc_id: str = "gc",
    engine_options: Mapping[str, Any] | None = None,
):
    engine = ControlFlowEngine(plan, forwards, **dict(engine_options or {}))
    handle = await engine.start_graph_call(
        RequestKey(session_id, gc_id), ROOT, inputs, cancel_pre_call=False
    )
    return engine, handle, await handle.wait()
