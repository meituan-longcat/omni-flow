import contextlib
import io
from pathlib import Path

from omni_flow.control_flow.sdk.graph import ABC_MERGE_GROUP, compile_graph, validate_static_plan
from omni_flow.control_flow.sdk.graph import GraphParser


def _qwen3_vl_plan():
    graph_path = Path(__file__).resolve().parents[1] / "graph.py"
    with contextlib.redirect_stdout(io.StringIO()):
        parser = GraphParser(str(graph_path), cur_role=None)
    return compile_graph(parser.structured_graph)


def test_join_input_counts_common_and_modality_specific_fields_separately():
    plan = _qwen3_vl_plan()
    node = "llm.interface.generate"

    assert validate_static_plan(plan) == []
    assert plan.field_dynamic_count(node) == {
        "image_grid_thw": "image_count",
        "video_grid_thw": "video_count",
    }
    assert plan.field_count_thresholds(node) == {
        "full_text_ids": 1,
    }


def test_vision_edges_do_not_require_inactive_modality_grid():
    plan = _qwen3_vl_plan()
    vision_node = "vision_encoder.interface.encode"
    join_node = "llm.interface.generate"
    group = plan.group_plan(join_node, ABC_MERGE_GROUP)

    expected_vision_slots = {
        "input_0": frozenset(
            {"image_emb", "input_deepstack_embeds", "video_grid_thw",
             "modality_token_ids", "modality_source_context"}
        ),
        "input_1": frozenset(
            {"image_emb", "input_deepstack_embeds", "image_grid_thw"}
        ),
    }
    vision_slots = {
        slot.source_group: frozenset(
            mapping.target_field for mapping in slot.fields
        )
        for slot in group.slots
        if slot.source_node == vision_node
    }
    assert vision_slots == expected_vision_slots

    facet_triggers = {
        facet.group_id: facet.trigger_fields for facet in group.abc_facets
    }
    assert facet_triggers == {
        "input_0": frozenset({"video_grid_thw"}),
        "input_1": frozenset({"image_grid_thw"}),
        "input_2": frozenset({"full_text_ids"}),
    }

    image_output_keys = {
        "image_emb",
        "input_deepstack_embeds",
        "image_grid_thw",
    }
    video_output_keys = {
        "image_emb",
        "input_deepstack_embeds",
        "video_grid_thw",
        "modality_token_ids",
        "modality_source_context",
    }
    assert expected_vision_slots["input_1"] <= image_output_keys
    assert not expected_vision_slots["input_0"] <= image_output_keys
    assert expected_vision_slots["input_0"] <= video_output_keys
    assert not expected_vision_slots["input_1"] <= video_output_keys


def test_join_facets_follow_source_input_residency():
    plan = _qwen3_vl_plan()
    node = "llm.interface.generate"

    for facet in ("input_0", "input_1"):
        devices = plan.input_devices(node, facet)
        assert devices["image_emb"] == "auto"
        assert devices["input_deepstack_embeds"] == "auto"
