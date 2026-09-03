from pathlib import Path

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph import (
    compile_graph,
    validate_static_plan,
)


EXAMPLE_DIR = Path(__file__).resolve().parent


def test_simple_graph_uses_full_ids_and_kv_only():
    parser = GraphParser(str(EXAMPLE_DIR / "graph_simple.py"), cur_role="llm")
    plan = compile_graph(parser.structured_graph)

    assert validate_static_plan(plan) == []
    assert set(plan.interface_nodes) == {
        "llm.interface.parse_request",
        "llm.interface.generate",
    }
    assert plan.config_for("llm.interface.parse_request") == {"join_mode": True}
    assert plan.input_name_map("llm.interface.generate") == {
        "full_text_ids": "input_ids"
    }

    generate = parser.structured_graph.interface_nodes["llm.interface.generate"]
    assert {gp.name for gp in generate.global_parameters} == {"kv_cache"}
    generate_inputs = {
        dep.source_output
        for group in generate.inputs_or
        for dep in group
    }
    assert generate_inputs == {
        "full_text_ids",
        "max_new_tokens",
        "sampling_params",
        "input_extra_infos",
    }


def test_pd_simple_graph_passes_prefill_handoff_to_decode_and_uses_kv_only():
    parser = GraphParser(str(EXAMPLE_DIR / "graph_pd_simple.py"), cur_role=None)
    plan = compile_graph(parser.structured_graph)

    assert validate_static_plan(plan) == []
    assert set(plan.interface_nodes) == {
        "llm_prefill.interface.parse_request",
        "llm_prefill.interface.generate",
        "llm.interface.generate",
    }
    assert plan.input_name_map("llm.interface.generate") == {
        "full_text_ids": "input_ids",
        "prefill_output_tokens": "append_input_ids",
        "decode_prefill_len": "prefill_len",
        "decode_kv_prefix_len": "kv_prefix_len",
        "prefill_remaining_tokens": "max_new_tokens",
    }

    for node in parser.structured_graph.interface_nodes.values():
        if node.interface_name != "generate":
            assert not node.global_parameters
            continue
        assert {gp.name for gp in node.global_parameters} == {"kv_cache"}
