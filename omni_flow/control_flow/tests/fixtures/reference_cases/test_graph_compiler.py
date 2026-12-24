from __future__ import annotations

import textwrap

import pytest

from omni_flow.control_flow.graph.graph_parser import (
    Dependency,
    Graph,
    GraphCallNode,
    InterfaceNode,
    LoadBalanceInfo,
)
from omni_flow.control_flow.graph.compiler import (
    ABC_MERGE_GROUP,
    AmbiguousJoinScopeError,
    DeadStronglyConnectedComponentError,
    FoldedPathAnchorError,
    GroupKind,
    GraphCompileError,
    compile_graph,
)
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.protocol.ids import PathToken


def dep(
    source: str, source_field: str, target: str, *, device: str = "cpu"
) -> Dependency:
    return Dependency(
        source=source,
        source_output=source_field,
        local_name=target,
        device=device,
    )


def external(name: str) -> Dependency:
    return Dependency(source=f'Placeholder(name="{name}")', local_name=f'Placeholder(name="{name}")')


def gc(name: str = "start", fields=("request",)) -> GraphCallNode:
    return GraphCallNode(
        role="entry",
        call_name=name,
        inputs_or=[[external(field) for field in fields]],
    )


def interface(name: str, *groups, abc=None, slb=False) -> InterfaceNode:
    return InterfaceNode(
        role="worker",
        interface_name=name,
        inputs_or=[list(group) for group in groups],
        activate_by_count=dict(abc or {}),
        load_balance=(
            LoadBalanceInfo("SessionLoadBalance", {"keep_sequential_order": True})
            if slb
            else None
        ),
    )


def graph(*nodes) -> Graph:
    graph_calls = {node.full_name: node for node in nodes if isinstance(node, GraphCallNode)}
    interfaces = {node.full_name: node for node in nodes if isinstance(node, InterfaceNode)}
    return Graph(
        roles=["entry", "worker"],
        interface_nodes=interfaces,
        graph_call_nodes=graph_calls,
        all_nodes=list(nodes),
    )


def n(name: str) -> str:
    return f"worker.interface.{name}"


def g(name: str = "start") -> str:
    return f"entry.graph_call.{name}"


def test_linear_groups_are_direct_and_public_metadata_is_retained():
    start = gc()
    a = interface("a", [dep(g(), "request", "request")])
    b = interface(
        "b", [dep(n("a"), "a_out", "a_out", device="accelerator")], slb=True
    )
    b.input_name_map = {"a_out": "value"}
    b.output_name_map = {"result": "b_out"}
    b.passthrough_keys = {"trace": {"return_none_if_missing": True}}
    b.config = {"temperature": 0.0}

    plan = compile_graph(graph(start, a, b))

    assert plan.group_kind(n("a"), "input_0") is GroupKind.DIRECT
    assert plan.group_kind(n("b"), "input_0") is GroupKind.DIRECT
    assert plan.direct_predecessors(n("b"), "input_0") == {n("a")}
    assert plan.is_slb(n("b"))
    assert plan.input_name_map(n("b")) == {"a_out": "value"}
    assert plan.input_devices(n("b"), "input_0") == {"a_out": "accelerator"}
    assert plan.output_name_map(n("b")) == {"result": "b_out"}
    assert plan.passthrough_keys(n("b"))["trace"]["return_none_if_missing"]
    assert plan.config_for(n("b")) == {"temperature": 0.0}


def test_input_edge_rejects_invalid_or_conflicting_devices():
    start = gc()
    target = interface(
        "target", [dep(g(), "request", "request", device="cuda:0")]
    )
    with pytest.raises(GraphCompileError, match="invalid device"):
        compile_graph(graph(start, target))

    target = interface(
        "target",
        [
            dep(g(), "request", "request", device="cpu"),
            dep(g(), "request", "request", device="accelerator"),
        ],
    )
    with pytest.raises(GraphCompileError, match="conflicting input devices"):
        compile_graph(graph(start, target))


def test_abc_facet_delivery_preserves_per_facet_input_residency():
    start = gc(fields=("left", "right"))
    target = interface(
        "target",
        [dep(g(), "left", "value", device="accelerator")],
        [dep(g(), "right", "value", device="cpu")],
        abc={"value": 1},
    )

    plan = compile_graph(graph(start, target))

    assert plan.input_devices(n("target"), "input_0")["value"] == "accelerator"
    assert plan.input_devices(n("target"), "input_1")["value"] == "cpu"
    assert plan.input_devices(n("target"), ABC_MERGE_GROUP) == {}


def test_diamond_compiles_unique_anchor_target_slices_and_rightmost_match():
    start = gc()
    b = interface("b", [dep(g(), "request", "request")])
    c = interface("c", [dep(g(), "request", "request")])
    d = interface(
        "d",
        [dep(n("b"), "b_out", "b_out"), dep(n("c"), "c_out", "c_out")],
    )

    plan = compile_graph(graph(start, b, c, d))
    group = plan.group_plan(n("d"), "input_0")

    assert group.kind is GroupKind.PREFIX_JOIN
    assert group.join_scope is not None
    assert group.join_scope.anchor_port.node_key == g()
    assert {slot.source_node for slot in group.slots} == {n("b"), n("c")}
    assert next(slot for slot in group.slots if slot.source_node == n("b")).target_slice == {
        g(), n("b")
    }

    matcher = next(slot.route_matcher for slot in group.slots if slot.source_node == n("b"))
    def token(node_key, ordinal):
        return PathToken(node_key, f"activation-{ordinal}", ordinal, f"event-{ordinal}")

    path = (token(g(), 0), token(n("b"), 0), token(g(), 1), token(n("b"), 1))
    assert matcher is not None
    assert matcher.locate_anchor(path) == 2
    assert matcher.occurrence_prefix(path) == path[:3]


def test_nested_diamond_uses_inner_join_as_outer_anchor():
    start = gc()
    b = interface("b", [dep(g(), "request", "request")])
    c = interface("c", [dep(g(), "request", "request")])
    inner = interface(
        "inner",
        [dep(n("b"), "b_out", "b_out"), dep(n("c"), "c_out", "c_out")],
    )
    left = interface("left", [dep(n("inner"), "inner_out", "inner_out")])
    right = interface("right", [dep(n("inner"), "inner_out", "inner_out")])
    outer = interface(
        "outer",
        [dep(n("left"), "left_out", "left_out"), dep(n("right"), "right_out", "right_out")],
    )

    plan = compile_graph(graph(start, b, c, inner, left, right, outer))

    assert plan.join_scope_for(n("inner"), "input_0").anchor_port.node_key == g()
    assert plan.join_scope_for(n("outer"), "input_0").anchor_port.node_key == n("inner")


def test_overlapping_diamonds_keep_outer_root():
    start = gc()
    b = interface("b", [dep(g(), "request", "request")])
    c = interface("c", [dep(g(), "request", "request")])
    d = interface(
        "d",
        [dep(n("b"), "b_out", "b_out"), dep(n("c"), "c_out", "c_out")],
    )
    e = interface("e", [dep(n("c"), "c_out", "c_out")])
    f = interface(
        "f",
        [dep(n("d"), "d_out", "d_out"), dep(n("e"), "e_out", "e_out")],
    )

    plan = compile_graph(graph(start, b, c, d, e, f))

    assert plan.join_scope_for(n("d"), "input_0").anchor_port.node_key == g()
    assert plan.join_scope_for(n("f"), "input_0").anchor_port.node_key == g()


def test_rooted_loop_is_condensed_but_dead_loop_is_rejected():
    start = gc()
    b = interface(
        "b",
        [dep(g(), "request", "request")],
        [dep(n("c"), "c_out", "c_out")],
    )
    c = interface("c", [dep(n("b"), "b_out", "b_out")])
    rooted = compile_graph(graph(start, b, c))
    assert rooted.component_of[n("b")] == rooted.component_of[n("c")]

    dead_b = interface("b", [dep(n("c"), "c_out", "c_out")])
    dead_c = interface("c", [dep(n("b"), "b_out", "b_out")])
    with pytest.raises(DeadStronglyConnectedComponentError, match="no graph-call/external root"):
        compile_graph(graph(dead_b, dead_c))


def test_prefix_join_inside_loop_rejects_cyclic_occurrence_anchor():
    start = gc()
    loop_head = interface(
        "loop_head",
        [dep(g(), "request", "request")],
        [dep(n("join"), "feedback", "feedback")],
    )
    left = interface("left", [dep(n("loop_head"), "value", "value")])
    right = interface("right", [dep(n("loop_head"), "value", "value")])
    join = interface(
        "join",
        [dep(n("left"), "x", "x"), dep(n("right"), "y", "y")],
    )

    with pytest.raises(
        AmbiguousJoinScopeError,
        match=r"join#input_0.*nearest common dominator is cyclic component",
    ):
        compile_graph(graph(start, loop_head, left, right, join))


def test_two_independent_roots_make_prefix_join_ambiguous():
    start_a = gc("a", ("a",))
    start_b = gc("b", ("b",))
    left = interface("left", [dep(g("a"), "a", "a")])
    right = interface("right", [dep(g("b"), "b", "b")])
    join = interface(
        "join",
        [dep(n("left"), "left", "left"), dep(n("right"), "right", "right")],
    )

    with pytest.raises(AmbiguousJoinScopeError, match="virtual graph root"):
        compile_graph(graph(start_a, start_b, left, right, join))


def test_abc_merges_only_input_groups_and_normalizes_thresholds():
    start = gc()
    a = interface("a", [dep(g(), "request", "request")])
    b = interface("b", [dep(g(), "request", "request")])
    merge = interface(
        "merge",
        [dep(n("a"), "a1", "a1"), dep(n("a"), "a2", "a2")],
        [dep(n("b"), "b1", "b1")],
        abc={"a1": 2, "b1": 0},
    )
    # Turn it into a GraphCallNode-like result sink too: compiler must keep
    # wait/finish groups independent from ABC.  A real GraphCall case follows.
    sink = GraphCallNode(
        role="entry",
        call_name="sink",
        inputs_or=[[dep(n("a"), "a1", "a1")], [dep(n("b"), "b1", "b1")]],
        wait_outputs_or=[[dep(n("merge"), "result", "result")]],
        finish_flags_or=[[dep(n("merge"), "done", "done")]],
        activate_by_count={"a1": 2, "b1": 0},
    )

    plan = compile_graph(graph(start, a, b, merge, sink))

    abc = plan.group_plan(n("merge"), ABC_MERGE_GROUP)
    assert abc.kind is GroupKind.ABC
    assert abc.count_thresholds == {"a1": 2, "b1": 0}
    assert len(abc.slots) == 2
    assert plan.or_groups(g("sink")) == [ABC_MERGE_GROUP, "wait_0", "finish_0"]
    assert plan.group_kind(g("sink"), "wait_0") is GroupKind.DIRECT
    assert plan.gc_sink_kind(g("sink"), "wait_0") == "wait"
    assert plan.gc_sink_kind(g("sink"), "finish_0") == "finish"


def test_abc_thresholds_are_independent_per_trigger_field():
    start = gc()
    a = interface("a", [dep(g(), "request", "request")])
    merge = interface(
        "merge",
        [dep(n("a"), "a1", "a1"), dep(n("a"), "a2", "a2")],
        abc={"a1": 1, "a2": 2},
    )
    plan = compile_graph(graph(start, a, merge))
    assert plan.group_plan(n("merge"), ABC_MERGE_GROUP).count_thresholds == {
        "a1": 1,
        "a2": 2,
    }


def test_abc_compiler_preserves_facet_requirements_and_trigger_ownership():
    start = gc()
    parse = interface("parse", [dep(g(), "request", "request")])
    encode = interface("encode", [dep(n("parse"), "audio", "audio")])
    merge = interface(
        "merge",
        [dep(n("encode"), "emb", "emb"), dep(n("parse"), "meta", "meta")],
        [dep(n("parse"), "text", "text"), dep(n("parse"), "count", "count")],
        abc={"emb": dep(n("parse"), "count", "count"), "text": 1},
    )

    abc = compile_graph(graph(start, parse, encode, merge)).group_plan(
        n("merge"), ABC_MERGE_GROUP
    )

    facets = {facet.group_id: facet for facet in abc.abc_facets}
    assert facets["input_0"].required_fields == frozenset({"emb", "meta"})
    assert facets["input_0"].trigger_fields == frozenset({"emb"})
    assert facets["input_1"].required_fields == frozenset({"text", "count"})
    assert facets["input_1"].trigger_fields == frozenset({"text"})
    assert set(facets["input_0"].slot_ids) == {
        slot.slot_id for slot in abc.slots if slot.source_group == "input_0"
    }


def test_existing_static_abc_fixture_preserves_field_level_counts(tmp_path):
    fixture = (
        __import__("pathlib").Path(__file__).parent
        / "fixtures"
        / "legacy_graphs"
        / "activate_by_count_static.py"
    )
    migrated = tmp_path / fixture.name
    migrated.write_text(fixture.read_text())

    parsed = GraphParser(str(migrated)).structured_graph
    plan = compile_graph(parsed)

    assert plan.group_plan("worker.interface.merge", ABC_MERGE_GROUP).count_thresholds == {
        "emb": 2,
        "meta": 1,
        "opt": 0,
    }


def test_dynamic_abc_fixture_accepts_list_threshold_syntax(tmp_path):
    fixture = (
        __import__("pathlib").Path(__file__).parent
        / "fixtures"
        / "legacy_graphs"
        / "activate_by_count_dynamic.py"
    )
    migrated = tmp_path / fixture.name
    source = fixture.read_text().replace(
        "\"emb\": vit_count", "\"emb\": [vit_count]"
    )
    migrated.write_text(source)

    parsed = GraphParser(str(migrated)).structured_graph
    plan = compile_graph(parsed)

    assert plan.group_plan(
        "worker.interface.merge", ABC_MERGE_GROUP
    ).count_thresholds == {"emb": ("vit_count",)}
    assert plan.field_dynamic_count("worker.interface.merge") == {
        "emb": ("vit_count",)
    }


def test_abc_fold_that_can_erase_downstream_anchor_is_rejected():
    start = gc()
    b = interface("b", [dep(g(), "request", "request")])
    c = interface("c", [dep(g(), "request", "request")])
    merge = interface(
        "merge",
        [dep(n("b"), "b_out", "b_out")],
        [dep(n("c"), "c_out", "c_out")],
        abc={"b_out": 1, "c_out": 1},
    )
    downstream = interface(
        "downstream",
        [dep(n("merge"), "merged", "merged"), dep(n("c"), "c_out", "c_out")],
    )

    with pytest.raises(FoldedPathAnchorError, match="can erase anchor"):
        compile_graph(graph(start, b, c, merge, downstream))


def test_public_v2_dsl_and_parser_keep_existing_interface_arguments(tmp_path):
    source = textwrap.dedent(
        """
        from omni_flow.control_flow.graph.graph_define import (
            BatchingStrategy, GlobalParameters, Graph, Placeholder, Role,
            SessionLoadBalance,
        )

        entry = Role(launch_order=1)
        worker = Role(needs_kv_pool_barrier=True)
        cache = GlobalParameters()
        request = Placeholder()
        value = worker.run(
            inputs=[request.attr(device="accelerator")],
            batching_strategy=BatchingStrategy.DynamicBatching,
            global_parameters=[cache],
            load_balance=SessionLoadBalance(),
            input_name_map={"request": "input_value"},
            output_name_map={"raw": "value"},
            name_map_pairs=["request->input_value:raw->value"],
            passthrough_keys={"trace": {"return_none_if_missing": True}},
            config={"model": "test"},
        )
        entry._graph_call(
            name="serve",
            inputs=[request],
            wait_outputs=[value],
        )
        graph = Graph(roles=[entry, worker], global_parameters=[cache])
        """
    )
    path = tmp_path / "graph.py"
    path.write_text(source)

    parsed = GraphParser(str(path)).structured_graph
    plan = compile_graph(parsed)

    node = "worker.interface.run"
    assert node in plan.nodes
    assert plan.batching_strategy(node) == "DynamicBatching"
    assert plan.is_slb(node)
    assert plan.input_name_map(node) == {"request": "input_value"}
    assert plan.input_devices(node, "input_0") == {"request": "accelerator"}
    assert plan.output_name_map(node) == {"raw": "value"}
    assert plan.config_for(node) == {"model": "test"}


def test_attr_is_per_consumer_and_allows_accelerator_cpu_fanout(tmp_path):
    source = textwrap.dedent(
        """
        from omni_flow.control_flow.graph.graph_define import Graph, Placeholder, Role

        entry = Role()
        producer = Role()
        accelerator_consumer = Role()
        cpu_consumer = Role()
        request = Placeholder()

        value = producer.run(inputs=[request])
        accelerator_result = accelerator_consumer.run(
            inputs=[value.attr(device="accelerator")]
        )
        cpu_result = cpu_consumer.run(inputs=[value])
        entry._graph_call(
            name="serve",
            inputs=[request],
            wait_outputs=[accelerator_result, cpu_result],
        )
        graph = Graph(
            roles=[entry, producer, accelerator_consumer, cpu_consumer],
            global_parameters=[],
        )
        """
    )
    path = tmp_path / "graph.py"
    path.write_text(source)

    plan = compile_graph(GraphParser(str(path)).structured_graph)

    assert plan.input_devices("accelerator_consumer.interface.run", "input_0") == {
        "value": "accelerator"
    }
    assert plan.input_devices("cpu_consumer.interface.run", "input_0") == {
        "value": "cpu"
    }
