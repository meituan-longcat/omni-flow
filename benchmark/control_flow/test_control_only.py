import math
from types import SimpleNamespace

import pytest

from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.sdk.role import NullMemoryManager
from benchmark.control_flow.control_only import (
    ControlOnlyMemory, configure_control_only,
)


def test_normal_mode_does_not_replace_memory_or_constructor(monkeypatch):
    monkeypatch.delenv("MINIMAL_GRAPH_CONTROL_ONLY", raising=False)
    marker = object()
    kwargs = {"memory_manager": marker}
    configure_control_only(kwargs)
    assert kwargs == {"memory_manager": marker}
    empty = {}
    configure_control_only(empty)
    assert empty == {}


def test_control_only_guard_prevents_real_client_construction(monkeypatch):
    from omni_flow.data_flow.client.manager import NativeDataFlowManager

    monkeypatch.setenv("MINIMAL_GRAPH_CONTROL_ONLY", "1")
    original = NativeDataFlowManager.__init__
    # Register restoration before the benchmark's process-scoped assignment.
    monkeypatch.setattr(NativeDataFlowManager, "__init__", original)
    kwargs = {}
    configure_control_only(kwargs)
    assert isinstance(kwargs["memory_manager"], ControlOnlyMemory)
    with pytest.raises(AssertionError, match="construction"):
        NativeDataFlowManager()


def test_inline_boundary_preserves_control_values_without_data_wrapping():
    memory = ControlOnlyMemory()
    assert memory and not isinstance(memory, NullMemoryManager)
    assert not hasattr(memory, "wrap_output_for_return")
    payload = {"request": 0, "nested": [None, True, "", {"value": 1}]}
    assert memory.get_real_tensor(payload) is payload
    assert RoleImpl._wrap_legacy_inputs(SimpleNamespace(memory_manager=memory), payload) == payload
    assert memory.release_tmp_cache("gc", "session") is True
    assert memory.calls["empty_resource_release"] == 1
    for operation in ("copy_output_to_input",
                      "session_global_params_lifecycle", "_send_request"):
        with pytest.raises(AttributeError):
            getattr(memory, operation)


@pytest.mark.parametrize("value", [object(), b"tensor", {"x": object()}, math.nan])
def test_non_control_values_cannot_silently_pass(value):
    with pytest.raises(TypeError):
        ControlOnlyMemory().get_real_tensor(value)


def test_omni_join_graph_covers_sequential_abc_and_diamond_prefix_join():
    from omni_flow.control_flow.sdk.graph import (
        GraphParser,
        GroupKind,
        compile_graph,
    )

    graph = GraphParser("benchmark/control_flow/graph_omni_join.py").structured_graph
    compiled = compile_graph(graph)
    kinds_by_group = {
        (node, group): plan.kind
        for (node, group), plan in compiled.groups.items()
    }
    kinds = set(kinds_by_group.values())
    assert GroupKind.DIRECT in kinds
    assert GroupKind.ABC in kinds
    assert GroupKind.PREFIX_JOIN in kinds
    wait_plan = compiled.group_plan("entry.graph_call.run", "wait_0")
    assert wait_plan.kind == GroupKind.PREFIX_JOIN
    assert wait_plan.join_scope is not None
    assert wait_plan.join_scope.anchor_port.node_key == "worker.interface.generate"
    assert {slot.source_node for slot in wait_plan.slots} == {
        "worker.interface.generate",
        "audio_decoder.interface.decode",
    }
