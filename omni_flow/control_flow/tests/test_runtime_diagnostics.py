from __future__ import annotations

import asyncio
from unittest.mock import patch

from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.runtime import NodeRuntime
from omni_flow.control_flow.runtime import buckets as buckets_module
from omni_flow.control_flow.runtime import diagnostics as diagnostics_module
from omni_flow.control_flow.runtime import node as node_module
from omni_flow.control_flow.tests.test_runtime_groups import (
    ROOT,
    dep,
    event,
    gc,
    graph,
    interface,
    n,
)


def _direct_runtime() -> tuple[NodeRuntime, object]:
    start = gc()
    source = interface("diag_source", [dep(ROOT, "request", "request")])
    target = interface("diag_target", [dep(n("diag_source"), "x", "x")])
    plan = compile_graph(graph(start, source, target))
    slot = plan.group_plan(n("diag_target"), "input_0").slots[0].slot_id
    incoming = event(
        source=n("diag_source"),
        target=n("diag_target"),
        group="input_0",
        slot=slot,
        payload={"x": 1},
    )
    return NodeRuntime(plan, n("diag_target")), incoming


def _ordered_runtime() -> tuple[NodeRuntime, object, object]:
    start = gc()
    source = interface("ordered_source", [dep(ROOT, "request", "request")])
    target = interface(
        "ordered_target", [dep(n("ordered_source"), "x", "x")], slb=True
    )
    plan = compile_graph(graph(start, source, target))
    slot = plan.group_plan(n("ordered_target"), "input_0").slots[0].slot_id
    first = event(
        source=n("ordered_source"), target=n("ordered_target"),
        group="input_0", slot=slot, payload={"x": 1}, ordinal=0,
    )
    second = event(
        source=n("ordered_source"), target=n("ordered_target"),
        group="input_0", slot=slot, payload={"x": 2}, ordinal=1,
        predecessor=first.delivery_id,
    )
    return NodeRuntime(plan, n("ordered_target")), first, second


async def _disabled_is_silent() -> None:
    runtime, incoming = _direct_runtime()
    try:
        with (
            patch.dict("os.environ", {"OMNI_FLOW_RUNTIME_DIAGNOSTICS": ""}),
            patch.object(diagnostics_module.logger, "info") as info,
            patch.object(node_module, "bounded") as node_bounded,
            patch.object(buckets_module, "bounded") as bucket_bounded,
        ):
            actions = await runtime.handle(incoming)
            await runtime.complete_activation(actions[0].activation_id)
        info.assert_not_called()
        node_bounded.assert_not_called()
        bucket_bounded.assert_not_called()
    finally:
        await runtime.close()


def test_runtime_diagnostics_disabled_has_zero_log_or_detail_construction():
    asyncio.run(_disabled_is_silent())


async def _enabled_logs_key_events() -> None:
    runtime, incoming = _direct_runtime()
    ordered_runtime, first, second = _ordered_runtime()
    try:
        with (
            patch.dict("os.environ", {"OMNI_FLOW_RUNTIME_DIAGNOSTICS": "1"}),
            patch.object(diagnostics_module.logger, "info") as info,
        ):
            actions = await runtime.handle(incoming)
            await runtime.complete_activation(actions[0].activation_id)
            assert await ordered_runtime.handle(second) == ()
            ordered_actions = await ordered_runtime.handle(first)
            released = await ordered_runtime.complete_activation(
                ordered_actions[0].activation_id
            )
            await ordered_runtime.complete_activation(released[0].activation_id)
        rendered = "\n".join(
            str(call.args[0]) % tuple(call.args[1:]) for call in info.call_args_list
        )
        assert "runtime node receive" in rendered
        assert "payload_fields=('x',)" in rendered
        assert "runtime bucket direct" in rendered
        assert "transition=COLLECTING->FIRE" in rendered
        assert "runtime order delivery" in rendered
        assert "decision=WAIT_START" in rendered
        assert "runtime order release" in rendered
        assert "runtime activation start" in rendered
        assert "runtime activation end" in rendered
        assert "payload={'x': 1}" not in rendered
    finally:
        await runtime.close()
        await ordered_runtime.close()


def test_runtime_diagnostics_enabled_logs_fields_and_transitions_only():
    asyncio.run(_enabled_logs_key_events())
