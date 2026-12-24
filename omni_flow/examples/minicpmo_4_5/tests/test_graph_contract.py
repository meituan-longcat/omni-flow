from __future__ import annotations

import ast
from pathlib import Path


GRAPH = Path(__file__).parents[1] / "graph.py"
TALKER = Path(__file__).parents[1] / "role_impl" / "talker.py"


def test_graph_declares_split_towers_and_cache_namespaces():
    source = GRAPH.read_text()
    declarations = {
        node.targets[0].id: node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
    }
    assert "vision_encoder = Role" in source
    assert "audio_encoder = Role" in source
    for name in (
        "thinker_kv_cache",
        "talker_kv_cache",
    ):
        equivalent = "kv_cache"
        declaration = declarations[name]
        assert isinstance(declaration.func, ast.Name)
        assert declaration.func.id == "GlobalParameters"
        keywords = {item.arg: ast.literal_eval(item.value) for item in declaration.keywords}
        assert keywords["equivalent"] == equivalent
        assert "recomputable" not in keywords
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
    assert "def _native_business_hook" in talker_source
    assert "talker_service" in talker_source
    assert "_generate_with_inputs" not in talker_source
    assert "global_parameters=[thinker_kv_cache]" in source
    assert "global_parameters=[talker_kv_cache]" in source
    # Graph completion follows the runtime activity ledger. An Entry-side
    # false finish branch can race a Thinker -> Talker chunk handoff and
    # publish SYSTEM_FINISH before Talker history/generation has registered.
    assert "entry.finish_request" not in source
    assert "finish_flags_or=" not in source
    assert "decoder_finish," in source
    assert "talker.generate(" in source
    assert "generate_from_bridge" not in source
    assert '"decoder_checkpoint_metadata": "decoder_metadata"' in source
    # Assembly now belongs to the shared generate activation. Keep the
    # logical-history/KV seam inside its resource owner, without a graph hop.
    thinker_calls = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "thinker"
    ]
    assert [node.func.attr for node in thinker_calls] == ["generate"]
    config = next(item.value for item in thinker_calls[0].keywords if item.arg == "config")
    assert ast.literal_eval(config)["assemble_input"] is True
    # The composite Talker uses the same common join/generate contract.
    assert "_assemble_generate_input_async" not in talker_source
    assert "_generate_with_inputs" not in talker_source


def test_video_only_request_activates_visual_tower():
    source = GRAPH.read_text()
    assert '"image_emb": visual_count' in source
    assert "visual_count" in source


def test_graph_compiles():
    from omni_flow.control_flow.sdk.graph import compile_graph
    from omni_flow.control_flow.sdk.graph import GraphParser

    parser = GraphParser(str(GRAPH))
    compiled = compile_graph(parser)
    assert compiled is not None
    runtime_compiled = compile_graph(parser.structured_graph)
    assert runtime_compiled is not None
