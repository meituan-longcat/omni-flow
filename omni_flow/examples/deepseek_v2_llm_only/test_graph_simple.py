from pathlib import Path
import asyncio

from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.graph import compile_graph, validate_static_plan


EXAMPLE_DIR = Path(__file__).resolve().parent


def test_simple_graph_uses_full_ids_and_kv_only():
    parser = GraphParser(str(EXAMPLE_DIR / "graph_simple.py"), cur_role="llm")
    plan = compile_graph(parser.structured_graph)

    assert validate_static_plan(plan) == []
    assert set(plan.interface_nodes) == {
        "entry.interface.parse_request",
        "llm.interface.generate",
    }
    assert plan.config_for("entry.interface.parse_request")["join_mode"] is True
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
        "entry.interface.parse_request",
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
    assert plan.config_for("llm.interface.generate")["assembled_input_concat_map"] == {
        "input_ids": ["input_ids", "append_input_ids"]
    }

    for node in parser.structured_graph.interface_nodes.values():
        if node.interface_name != "generate":
            assert not node.global_parameters
            continue
        assert {gp.name for gp in node.global_parameters} == {"kv_cache"}


def test_pd_producers_declare_prefill_on_compiled_requests():
    graphs = [
        EXAMPLE_DIR / "graph_pd_simple.py",
        EXAMPLE_DIR / "graph_pd_native.py",
    ]
    optional_lion_pd = EXAMPLE_DIR.parent / "longcat_lion" / "stream" / "graph_pd.py"
    if optional_lion_pd.is_file():
        graphs.append(optional_lion_pd)
    for graph in graphs:
        plan = GraphParser(str(graph)).compile()
        assert validate_static_plan(plan) == [], graph
        assert plan.config_for("llm_prefill.interface.generate")["as_llm_prefill"] is True, graph
        assert not plan.config_for("llm.interface.generate").get("as_llm_prefill", False), graph


def test_pd_graph_streams_sample_and_waits_for_completed_input_boundary():
    from omni_flow.control_flow.sdk.execution import ControlFlowEngine
    from omni_flow.control_flow.sdk.protocol import RequestKey
    from omni_flow.compute_flow.llm.sampling import _control_value

    async def run():
        release = asyncio.Event()
        first_output = asyncio.Event()
        calls = []

        async def parse(inputs):
            return dict(full_text_ids=[1, 2, 3], max_new_tokens=2,
                        sampling_params={}, input_extra_infos={})

        async def prefill(inputs):
            yield dict(output_text="p", output_tokens=[4], step=[4],
                       prefill_len=4, max_new_tokens=1)
            await release.wait()
            yield dict(kv_prefix_len=3)

        async def decode(inputs):
            assert release.is_set()
            assert _control_value(inputs, "kv_prefix_len", None) == 3
            assert _control_value(inputs, "prefill_output_text", None) == "p"
            assert _control_value(inputs, "prefill_step", None) == 4
            calls.append(inputs)
            return dict(output_text="pd", output_tokens=[4, 5], step=[4, 5])

        engine = ControlFlowEngine(GraphParser(str(EXAMPLE_DIR / "graph_pd_simple.py")).compile(), {
            "entry.interface.parse_request": parse,
            "llm_prefill.interface.generate": prefill,
            "llm.interface.generate": decode,
        })
        try:
            handle = engine.start_graph_call(RequestKey("graph-prefill", "request"),
                                             "send_request", {"input_request": "prompt"})
            frames = []

            async def consume():
                async for frame in handle:
                    frames.append(frame)
                    if frame.data.get("output_tokens") == [4, 5]:
                        first_output.set()

            consumer = asyncio.create_task(consume())
            await asyncio.sleep(0.2)
            assert not calls, "decode cannot use an unfinished input boundary"
            assert not first_output.is_set(), "entry waits for decode handoff output"
            release.set()
            await asyncio.wait_for(first_output.wait(), 3)
            await asyncio.wait_for(consumer, 5)
            assert len(calls) == 1
            assert any(frame.data.get("output_tokens") == [4, 5] for frame in frames)
            assert engine.context_count == 0
        finally:
            release.set()
            await engine.close()

    asyncio.run(asyncio.wait_for(run(), 10))
