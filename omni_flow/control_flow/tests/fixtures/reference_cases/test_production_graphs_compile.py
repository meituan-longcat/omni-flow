"""Production-graph compatibility audit for the token-path compiler.

These tests deliberately compile the graph files themselves.  A hand-written
lookalike is not sufficient here: graph parsing, the staged DSL import alias,
ABC normalisation, and graph-call result ports are all part of the cutover
contract.
"""

from __future__ import annotations

import ast
import io
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from omni_flow.control_flow.graph.compiler import (
    ABC_MERGE_GROUP,
    AmbiguousJoinScopeError,
    GraphCompileError,
    GroupKind,
    compile_graph,
)
from omni_flow.control_flow.tests.legacy_graph_parser import GraphParser
from omni_flow.control_flow.graph.graph_parser import (
    Dependency,
    Graph,
    GraphCallNode,
    InterfaceNode,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES_ROOT = REPO_ROOT / "omni_flow" / "examples"
FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "legacy_graphs"


# This is an audit manifest, not just test data.  The AST inventory test below
# fails when an activate_by_count production graph is added without being
# reviewed and added here.
PRODUCTION_GRAPHS = {
    "bagel_pipeline/graph_generate.py": {
        "abc_node": "diffusion.interface.generate_image",
        "thresholds": {
            "prefill_kv_len": 1,
            "joined_input_ids": 1,
            "dynamic_input_ids": 1,
            "diffusion_params": 1,
        },
        "input_group_count": 4,
        "wait_groups": {"entry.graph_call.send_request": 1},
        "finish_groups": {},
    },
    "bagel_pipeline/graph_understand.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"image_emb": "vit_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.understand": 1},
        "finish_groups": {},
    },
    "cosmos3/graph_action.py": {
        "abc_node": "diffusion.interface.generate",
        "thresholds": {
            "prefix_kv_len": 1,
            "condition_latents": "condition_video_count",
        },
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.predict_action": 1},
        "finish_groups": {},
    },
    "cosmos3/graph_action_standalone.py": {
        "abc_node": "diffusion.interface.generate",
        "thresholds": {
            "prefix_kv_len": 1,
            "condition_latents": "condition_video_count",
        },
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.predict_action": 1},
        "finish_groups": {},
    },
    "cosmos3/graph_forward.py": {
        "abc_node": "diffusion.interface.generate",
        "thresholds": {
            "prefix_kv_len": 1,
            "condition_latents": 1,
            "action_latents": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.forward_dynamics": 1},
        "finish_groups": {},
    },
    "cosmos3/graph_reasoner.py": {
        "abc_node": "reasoner_llm.interface.generate",
        "thresholds": {
            "image_grid_thw": "image_count",
            "video_grid_thw": "video_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.reason": 1},
        "finish_groups": {},
    },
    "cosmos3/graph_reasoner_edge.py": {
        "abc_node": "reasoner_llm.interface.generate",
        "thresholds": {
            "image_grid_thw": "image_count",
            "video_grid_thw": "video_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.reason": 1},
        "finish_groups": {},
    },
    "cosmos3/graph_video.py": {
        "abc_node": "diffusion.interface.generate",
        "thresholds": {
            "prefix_kv_len": 1,
            "condition_latents": "condition_video_count",
        },
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.generate_video": 1},
        "finish_groups": {},
    },
    "fish_speech_s2_pro/graph.py": {
        "abc_node": "talker.interface.generate",
        "thresholds": {"modality_emb": "modality_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.speech": 1},
        "finish_groups": {},
    },
    "llama_asr/graph.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"modality_emb": "modality_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.send_request": 1},
        "finish_groups": {"entry.graph_call.send_request": 1},
    },
    "llama_moe_asr/graph.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"modality_emb": "modality_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.send_request": 1},
        "finish_groups": {"entry.graph_call.send_request": 1},
    },
    "llama_moe_asr/graph_history.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"modality_emb": "modality_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.send_request": 1},
        "finish_groups": {"entry.graph_call.send_request": 1},
    },
    "longcat_lion/stream/graph.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"ext_emb": "modality_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"triton.graph_call.send_request": 1},
        "finish_groups": {},
    },
    "longcat_lion/stream/graph_pd.py": {
        "abc_node": "llm_prefill.interface.generate",
        "thresholds": {"ext_emb": "modality_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"triton.graph_call.send_request": 2},
        "finish_groups": {},
    },
    "lance_pipeline/graph_image.py": {
        "abc_node": "diffusion.interface.generate_image",
        "thresholds": {
            "prefill_kv_len": 1,
            "joined_input_ids": 1,
            "dynamic_input_ids": 1,
            "diffusion_params": 1,
            "vae_spatial_shapes": "vae_count",
        },
        "input_group_count": 6,
        "wait_groups": {"entry.graph_call.generate_image": 1},
        "finish_groups": {},
    },
    "lance_pipeline/graph_understand.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"image_emb": "vit_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.understand": 1},
        "finish_groups": {},
    },
    "lance_pipeline/graph_video.py": {
        "abc_node": "diffusion.interface.generate_image",
        "thresholds": {
            "prefill_kv_len": 1,
            "joined_input_ids": 1,
            "dynamic_input_ids": 1,
            "diffusion_params": 1,
            "vae_spatial_shapes": "vae_count",
            "vae_raw_latents": "init_vae_count",
        },
        "input_group_count": 8,
        "wait_groups": {"entry.graph_call.generate_video": 1},
        "finish_groups": {},
    },
    "longcat_lion/chunk/graph_nonstream.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {
            "image_emb": "vision_count",
            "audio_emb": "audio_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.generate": 1},
        "finish_groups": {},
    },
    "longcat_lion/chunk/graph_chunk_triton.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {
            "image_emb": "vision_count",
            "audio_emb": "audio_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"triton.graph_call.generate": 1},
        "finish_groups": {},
    },
    "longcat_next/graph.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {
            "image_emb": "image_count",
            "audio_emb": "audio_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.send_request": 1},
        "finish_groups": {"entry.graph_call.send_request": 2},
    },
    "longcat_next/graph_multi_llm.py": {
        "abc_node": "llm_text.interface.generate",
        "thresholds": {
            "image_emb": "image_count",
            "audio_emb": "audio_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.send_request": 3},
        "finish_groups": {"entry.graph_call.send_request": 2},
    },
    "hunyuan_image3_pipeline/e2e/graph_auto_llm.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {
            "image_embeds": "modality_count",
            "vae_latents": "modality_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.auto_llm": 1},
        "finish_groups": {},
    },
    "hunyuan_image3_pipeline/e2e/graph_auto_dit.py": {
        "abc_node": "diffusion.interface.generate_image",
        "thresholds": {
            "full_text_ids": 1,
            "prompt_uncond_input_ids": "uncond_count",
            "diffusion_params": 1,
            "image_embeds": "vit_count",
            "vae_latents": "vae_count",
        },
        "input_group_count": 6,
        "wait_groups": {"entry.graph_call.auto_dit": 1},
        "finish_groups": {},
    },
    "hunyuan_image3_pipeline/e2e/graph_generate.py": {
        "abc_node": "diffusion.interface.generate_image",
        "thresholds": {
            "full_text_ids": 1,
            "prompt_uncond_input_ids": 1,
            "diffusion_params": 1,
            "image_embeds": 0,
            "vae_latents": 0,
        },
        "input_group_count": 5,
        "wait_groups": {"entry.graph_call.generate": 1},
        "finish_groups": {},
    },
    "hunyuan_image3_pipeline/e2e/graph_understand.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {
            "image_embeds": "modality_count",
            "vae_latents": "modality_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.understand": 1},
        "finish_groups": {},
    },
    "minicpmo_4_5/graph.py": {
        "abc_node": "thinker.interface.generate",
        "thresholds": {
            "image_emb": "visual_count",
            "audio_emb": "audio_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.send_request": 2},
        "finish_groups": {},
    },
    "openvla/graph.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"image_emb": "vit_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.predict_action": 1},
        "finish_groups": {},
    },
    "openvla/graph_oft.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"image_emb": "vit_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.predict_action": 1},
        "finish_groups": {},
    },
    "qwen3_asr/graph.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"audio_emb": "modality_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.send_request": 1},
        "finish_groups": {"entry.graph_call.send_request": 1},
    },
    "qwen3_omni/graph.py": {
        "abc_node": "thinker.interface.generate",
        "thresholds": {
            "image_grid_thw": "image_count",
            "video_grid_thw": "video_count",
            "audio_emb": "audio_count",
            "full_text_ids": 1,
        },
        "input_group_count": 4,
        "wait_groups": {"entry.graph_call.chat": 2},
        "finish_groups": {},
    },
    "qwen3_tts/graph.py": {
        "abc_node": "talker.interface.generate",
        "thresholds": {"modality_emb": "modality_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.speech": 1},
        "finish_groups": {},
    },
    "qwen3_vl/graph.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {
            "image_grid_thw": "image_count",
            "video_grid_thw": "video_count",
            "full_text_ids": 1,
        },
        "input_group_count": 3,
        "wait_groups": {"entry.graph_call.send_request": 1},
        "finish_groups": {},
    },
    "smolvla/graph.py": {
        "abc_node": "llm.interface.generate",
        "thresholds": {"image_emb": "modality_count", "full_text_ids": 1},
        "input_group_count": 2,
        "wait_groups": {"entry.graph_call.predict_action": 1},
        "finish_groups": {},
    },
}


EXPECTED_LEGACY_GRAPH_FIXTURES = {
    "activate_by_count_cross_group.py",
    "activate_by_count_cross_group_dynamic.py",
    "activate_by_count_dynamic.py",
    "activate_by_count_same_src_multi_group.py",
    "activate_by_count_static.py",
    "deepseek_v2_llm_only_legacy.py",
    "diamond_empty_return_b.py",
    "diamond_empty_return_deep_chain.py",
    "diamond_multi_indirect.py",
    "diamond_nested_chain.py",
    "diamond_nested_same_source.py",
    "example_deepseek.py",
    "example_flux.py",
    "example_hunyuan_und.py",
    "gc_sink_multi_producer.py",
    "linear_chain_five.py",
    "multi_modal_join_slb.py",
    "mutil_modal_loop.py",
    "mutil_modal_loop_full.py",
    "presink_two_field_last_frame.py",
    "simple_llm.py",
}


def _has_activate_by_count_call(path: Path) -> bool:
    source = path.read_text(encoding="utf-8")
    if "activate_by_count" not in source:
        return False
    tree = ast.parse(source, filename=str(path))
    return any(
        isinstance(node, ast.Call)
        and any(keyword.arg == "activate_by_count" for keyword in node.keywords)
        for node in ast.walk(tree)
    )


def _parse(path: Path):
    # GraphParser still prints a human trace for command-line callers.  Keep the
    # audit readable without changing parser behaviour.
    with redirect_stdout(io.StringIO()):
        return GraphParser(str(path)).structured_graph


def _compile(path: Path):
    parsed = _parse(path)
    return parsed, compile_graph(parsed)


def _assert_result_groups_are_preserved(parsed, plan, expected):
    actual_wait = {}
    actual_finish = {}
    for node_key, node in parsed.graph_call_nodes.items():
        if node.wait_outputs_or:
            actual_wait[node_key] = len(node.wait_outputs_or)
        if node.finish_flags_or:
            actual_finish[node_key] = len(node.finish_flags_or)
    _assert_all_result_ports(parsed, plan)
    assert actual_wait == expected["wait_groups"]
    assert actual_finish == expected["finish_groups"]


def _assert_all_result_ports(parsed, plan):
    for node_key, node in parsed.graph_call_nodes.items():
        for kind, groups in (
            ("wait", node.wait_outputs_or),
            ("finish", node.finish_flags_or),
        ):
            for index in range(len(groups)):
                group = f"{kind}_{index}"
                assert plan.group_plan(node_key, group).kind in {
                    GroupKind.DIRECT,
                    GroupKind.PREFIX_JOIN,
                }
                assert plan.gc_sink_kind(node_key, group) == kind


def test_activate_by_count_production_inventory_is_complete():
    discovered = {
        path.relative_to(EXAMPLES_ROOT).as_posix()
        for path in EXAMPLES_ROOT.rglob("*.py")
        if _has_activate_by_count_call(path)
    }
    assert discovered == set(PRODUCTION_GRAPHS), (
        "activate_by_count production graph inventory changed; audit every new "
        "graph and add its exact ABC contract to PRODUCTION_GRAPHS"
    )


@pytest.mark.parametrize("relative_path", sorted(PRODUCTION_GRAPHS))
def test_production_graph_parses_compiles_and_preserves_abc_contract(relative_path):
    expected = PRODUCTION_GRAPHS[relative_path]
    parsed, plan = _compile(EXAMPLES_ROOT / relative_path)

    abc_node = expected["abc_node"]
    abc = plan.group_plan(abc_node, ABC_MERGE_GROUP)
    source_node = parsed.interface_nodes[abc_node]

    assert abc.kind is GroupKind.ABC
    assert plan.is_abc_merge_node(abc_node)
    assert dict(abc.count_thresholds) == expected["thresholds"]
    assert plan.field_count_thresholds(abc_node) == {
        field: count
        for field, count in expected["thresholds"].items()
        if isinstance(count, int)
    }
    assert plan.field_dynamic_count(abc_node) == {
        field: count_field
        for field, count_field in expected["thresholds"].items()
        if isinstance(count_field, str)
    }

    # ABC is one node-level plan, but its original OR-group facets must survive
    # for field-level accounting/deduplication.  They must not be converted to
    # unrelated ordinary prefix buckets or silently collapsed into one facet.
    expected_groups = tuple(
        f"input_{index}" for index in range(expected["input_group_count"])
    )
    assert len(source_node.inputs_or) == expected["input_group_count"]
    assert abc.source_groups == expected_groups
    assert {slot.source_group for slot in abc.slots} == set(expected_groups)
    assert not any(
        node == abc_node and group.startswith("input_")
        for node, group in plan.groups
    )

    _assert_result_groups_are_preserved(parsed, plan, expected)


@pytest.mark.parametrize(
    ("family", "relative_path", "trigger_field"),
    [
        ("llama_moe_asr", "llama_moe_asr/graph.py", "modality_emb"),
        ("longcat_lion", "longcat_lion/stream/graph.py", "ext_emb"),
        (
            "hunyuan_image3",
            "hunyuan_image3_pipeline/e2e/graph_auto_dit.py",
            "image_embeds",
        ),
    ],
)
@pytest.mark.parametrize("threshold", [0, 1, 3], ids=["zero", "one", "many"])
def test_each_product_family_compiles_zero_one_and_many_thresholds(
    family, relative_path, trigger_field, threshold
):
    del family  # Included in the test id so failures identify the product family.
    # Native graph views are immutable; mutate an explicit detached export.
    parsed = _parse(EXAMPLES_ROOT / relative_path).to_dict()
    node_name = PRODUCTION_GRAPHS[relative_path]["abc_node"]
    node = parsed["interface_nodes"][node_name]
    node["activate_by_count"][trigger_field] = threshold

    plan = compile_graph(Graph(**parsed))

    assert plan.group_plan(node_name, ABC_MERGE_GROUP).count_thresholds[
        trigger_field
    ] == threshold


def test_all_existing_control_flow_graph_fixtures_parse_and_compile():
    discovered = {path.name for path in FIXTURE_ROOT.glob("*.py")}
    assert discovered == EXPECTED_LEGACY_GRAPH_FIXTURES, (
        "legacy graph fixture inventory changed; classify and audit the new fixture"
    )

    failures = {}
    for name in sorted(discovered):
        try:
            parsed, plan = _compile(FIXTURE_ROOT / name)
            _assert_all_result_ports(parsed, plan)
        except Exception as exc:  # Collect all failures in one actionable report.
            failures[name] = f"{type(exc).__name__}: {exc}"
    assert failures == {}


def _dep(source: str, source_field: str, target_field: str) -> Dependency:
    return Dependency(
        source=source,
        source_output=source_field,
        local_name=target_field,
    )


def _external(name: str) -> Dependency:
    value = f'Placeholder(name="{name}")'
    return Dependency(source=value, local_name=value)


def _invalid_graph(*nodes) -> Graph:
    return Graph(
        roles=["entry", "worker"],
        interface_nodes={
            node.full_name: node for node in nodes if isinstance(node, InterfaceNode)
        },
        graph_call_nodes={
            node.full_name: node for node in nodes if isinstance(node, GraphCallNode)
        },
        all_nodes=list(nodes),
    )


def test_intentionally_invalid_fixture_negative_abc_threshold_fails_exactly():
    start = GraphCallNode(
        role="entry", call_name="start", inputs_or=[[_external("request")]]
    )
    merge = InterfaceNode(
        role="worker",
        interface_name="merge",
        inputs_or=[
            [_dep(start.full_name, "request", "request")],
        ],
        activate_by_count={"request": -1},
    )

    with pytest.raises(
        GraphCompileError,
        match=r"activate_by_count threshold must be >= 0, got -1",
    ):
        compile_graph(_invalid_graph(start, merge))


def test_intentionally_invalid_fixture_unknown_abc_field_fails_exactly():
    start = GraphCallNode(
        role="entry", call_name="start", inputs_or=[[_external("request")]]
    )
    merge = InterfaceNode(
        role="worker",
        interface_name="merge",
        inputs_or=[
            [_dep(start.full_name, "request", "request")],
        ],
        activate_by_count={"missing": 1},
    )

    with pytest.raises(
        GraphCompileError,
        match=r"trigger fields are not present in inputs_or: \['missing'\]",
    ):
        compile_graph(_invalid_graph(start, merge))


def test_intentionally_invalid_fixture_ambiguous_join_fails_exactly():
    root_a = GraphCallNode(
        role="entry", call_name="a", inputs_or=[[_external("a")]]
    )
    root_b = GraphCallNode(
        role="entry", call_name="b", inputs_or=[[_external("b")]]
    )
    left = InterfaceNode(
        role="worker",
        interface_name="left",
        inputs_or=[[_dep(root_a.full_name, "a", "a")]],
    )
    right = InterfaceNode(
        role="worker",
        interface_name="right",
        inputs_or=[[_dep(root_b.full_name, "b", "b")]],
    )
    join = InterfaceNode(
        role="worker",
        interface_name="join",
        inputs_or=[
            [
                _dep(left.full_name, "left", "left"),
                _dep(right.full_name, "right", "right"),
            ]
        ],
    )

    with pytest.raises(
        AmbiguousJoinScopeError,
        match=(
            r"cannot infer occurrence root for worker\.interface\.join#input_0; "
            r"providers=.*providers only share the virtual graph root"
        ),
    ):
        compile_graph(_invalid_graph(root_a, root_b, left, right, join))
