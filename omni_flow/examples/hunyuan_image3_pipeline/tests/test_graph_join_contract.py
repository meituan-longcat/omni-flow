from pathlib import Path
import ast


ROOT = Path(__file__).parents[1]
GRAPH_FILES = (
    ROOT / "e2e/graph_understand.py",
    ROOT / "e2e/graph_auto_llm.py",
    ROOT / "e2e/graph_auto_dit.py",
    ROOT / "e2e/graph_generate.py",
)


def test_hunyuan_graphs_have_no_legacy_merge_or_embedding_nodes():
    sources = {path.name: path.read_text(encoding="utf-8") for path in GRAPH_FILES}
    assert all(".merge_input(" not in source for source in sources.values())
    assert all(".embedding_lookup(" not in source for source in sources.values())
    for name in sources:
        if name != "graph_generate.py":
            assert ".generate(" in sources[name]
        tree = ast.parse(sources[name])
        parse = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Attribute) and node.func.attr == "parse_request")
        assert parse.func.value.id == "entry"
        config = ast.literal_eval(next(kw.value for kw in parse.keywords if kw.arg == "config"))
        assert config["join_mode"] is True


def test_hunyuan_join_graph_carries_offsets_for_both_encoder_facets():
    for name in ("graph_understand.py", "graph_auto_llm.py", "graph_auto_dit.py"):
        source = (ROOT / "e2e" / name).read_text(encoding="utf-8")
        tree = ast.parse(source)
        generate = next(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute) and node.func.attr == "generate")
        groups = next(kw.value for kw in generate.keywords if kw.arg == "inputs_or")
        for facet in groups.elts[:2]:
            names = {node.id for node in ast.walk(facet) if isinstance(node, ast.Name)}
            assert {"modality_offset", "modality_source_length"} <= names
        assert '"image_embeds": "image_emb"' in source
        assert '"vae_latents": "vae_emb"' in source


def test_auto_dit_recomputes_the_official_full_condition_row():
    source = (ROOT / "e2e/graph_auto_dit.py").read_text(encoding="utf-8")
    generate_image = source.split("latent_handle, latents_summary, latents =", 1)[1]
    assert "[full_text_ids]" in generate_image
    assert '"full_text_ids": "cond_input_ids"' in generate_image
    assert "[prefill_kv_len, prefill_max_new_tokens]" not in generate_image
    assert '"dynamic_input_ids": "cond_input_ids"' not in generate_image


def test_hunyuan_kv_is_recomputable_from_each_graph_request():
    source = (ROOT / "e2e/graph_auto_dit.py").read_text(encoding="utf-8")
    assert "kv_cache = GlobalParameters()" in source
    # The diffusion consumer receives both complete CFG rows, so an evicted
    # provider never requires an LLM-only artifact to reconstruct it.
    generate_image = source.split("latent_handle, latents_summary, latents =", 1)[1]
    assert "[full_text_ids]" in generate_image
    assert "[prompt_uncond_input_ids]" in generate_image
