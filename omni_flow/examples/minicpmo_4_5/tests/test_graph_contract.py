from __future__ import annotations

from pathlib import Path


GRAPH = Path(__file__).parents[1] / "graph.py"
TALKER = Path(__file__).parents[1] / "role_impl" / "talker.py"


def test_graph_declares_split_towers_and_cache_namespaces():
    source = GRAPH.read_text()
    assert "vision_encoder = Role" in source
    assert "audio_encoder = Role" in source
    for name in (
        "thinker_history_info",
        "thinker_kv_cache",
        "talker_history_info",
        "talker_kv_cache",
    ):
        equivalent = "history_info" if name.endswith("history_info") else "kv_cache"
        if equivalent == "kv_cache":
            assert (
                f"{name} = GlobalParameters(\n"
                '    equivalent="kv_cache", recomputable=True,'
            ) in source
        else:
            assert (
                f'{name} = GlobalParameters(equivalent="{equivalent}")'
                in source
            )
    assert "session_id_suffix" not in source
    assert "with context(" not in source


def test_entry_does_not_manage_model_session_cache_lifecycle():
    source = (GRAPH.parent / "entry.py").read_text(encoding="utf-8")
    assert "GRAPH_HTTP_SESSION_PAGE_NAMES" not in source
    assert "release_global_cache" not in source


def test_graph_uses_native_hidden_bridge_and_real_talker_join():
    source = GRAPH.read_text()
    for name in (
        "tts_token_ids",
        "tts_hidden_states",
        "bridge_sequence_no",
        "bridge_is_final",
        "bridge_generation_id",
        "decoder_checkpoint_metadata",
    ):
        assert name in source
    talker_source = TALKER.read_text()
    assert "await self.prepare_conditioning(" in talker_source
    assert "self.join_input(meta, join_inputs)" in talker_source
    assert "iterator = SglangBackend.generate(self, meta, params)" in talker_source
    assert "global_parameters=[thinker_history_info, thinker_kv_cache]" in source
    assert "global_parameters=[talker_history_info, talker_kv_cache]" in source
    # Graph completion follows the runtime activity ledger. An Entry-side
    # false finish branch can race a Thinker -> Talker chunk handoff and
    # publish SYSTEM_FINISH before Talker history/generation has registered.
    assert "entry.finish_request" not in source
    assert "finish_flags_or=" not in source
    assert "decoder_finish," in source
    assert "talker.generate(" in source
    assert "generate_from_bridge" not in source
    assert '"decoder_checkpoint_metadata": "decoder_metadata"' in source
    # join_input owns the exact logical-history/KV seam.  Thinker must forward
    # that value instead of making generate infer that all prefill rows already
    # have KV (or rounding the boundary to the 64-token page size).
    join_outputs = source.split(") = thinker.join_input(", 1)[0]
    assert "kv_prefix_len," in join_outputs
    generate_inputs = source.split(") = thinker.generate(", 1)[1].split(
        "input_name_map=", 1
    )[0]
    assert generate_inputs.count("kv_prefix_len,") == 2
    # The composite Talker uses the same common join/generate contract.
    assert "self.join_input(meta, join_inputs)" in talker_source
    assert "SglangBackend.generate(self, meta, params)" in talker_source


def test_video_only_request_activates_visual_tower():
    source = GRAPH.read_text()
    assert '"image_emb": visual_count' in source
    assert "visual_count" in source


def test_graph_compiles():
    from omni_flow.control_flow.graph import compile_graph
    from omni_flow.control_flow.graph.graph_parser import GraphParser

    compiled = compile_graph(str(GRAPH))
    assert compiled is not None
    runtime_compiled = compile_graph(GraphParser(str(GRAPH)).structured_graph)
    assert runtime_compiled is not None
