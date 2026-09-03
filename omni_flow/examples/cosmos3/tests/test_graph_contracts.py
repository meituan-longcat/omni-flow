import ast
import json
from pathlib import Path

import yaml

from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.examples.cosmos3.role_impl.reasoner_llm import (
    Cosmos3ReasonerBackend,
)


ROOT = Path(__file__).parents[1]


def test_graphs_are_explicit_and_do_not_use_monolithic_predict():
    for name in ("graph_video.py", "graph_action.py", "graph_forward.py"):
        source = (ROOT / name).read_text()
        ast.parse(source)
        assert ".predict(" not in source
        assert "build_generator_prefix(llm, input_request, kv_cache)" in source
        assert "diffusion.generate(" in source
        assert "global_parameters=[kv_cache]" in source
        assert "history_info" not in source
        assert "cond_input_ids" not in source
    prefix = (ROOT / "generator_prefix.py").read_text()
    ast.parse(prefix)
    assert "llm.parse_request(" in prefix
    assert "llm.generate(" in prefix
    assert "llm.join_input(" not in prefix
    assert 'config={"as_llm_prefill": True}' in prefix
    assert "global_parameters=[kv_cache]" in prefix


def test_all_graphs_parse_and_compile():
    for name in (
        "graph_video.py",
        "graph_action.py",
        "graph_forward.py",
        "graph_reasoner.py",
        "graph_reasoner_edge.py",
    ):
        parsed = GraphParser(str(ROOT / name), cur_role=None).structured_graph
        compile_graph(parsed)


def test_generator_prefix_output_names_match_backend_frames():
    expected_parse = {
        "positive_input_ids",
        "negative_input_ids",
        "condition_video",
        "condition_video_count",
        "condition_action",
        "diffusion_params",
        "decode_context",
    }
    expected_prefill = {
        "prefix_kv_len",
        "llm_diffusion_params",
        "llm_decode_context",
        "prefix_hash_ids",
        "negative_input_ids_after_prefill",
    }
    for name in ("graph_video.py", "graph_action.py", "graph_forward.py"):
        parsed = GraphParser(str(ROOT / name), cur_role=None).structured_graph
        parse_node = parsed.interface_nodes["llm.interface.parse_request"]
        prefill_node = parsed.interface_nodes["llm.interface.generate"]
        assert {value[0] for value in parse_node.outputs.values()} == expected_parse
        assert {value[0] for value in prefill_node.outputs.values()} == expected_prefill
        assert [item.name for item in prefill_node.global_parameters] == ["kv_cache"]


def test_reasoner_is_a_split_vit_join_ar_graph():
    for name in ("graph_reasoner.py", "graph_reasoner_edge.py"):
        source = (ROOT / name).read_text()
        ast.parse(source)
        assert ".predict(" not in source
        assert "vision_encoder.encode(" in source
        assert "BatchingStrategy.DynamicBatching" in source
        assert "reasoner_llm.join_input(" in source
        assert "reasoner_llm.reason(" in source
        assert "diffusion." not in source
        assert "global_parameters=[reasoner_history_info, reasoner_kv_cache]" in source
        assert (
            'reasoner_history_info = GlobalParameters(equivalent="history_info")'
            in source
        )
        assert 'equivalent="kv_cache", recomputable=True' in source
        assert "entry = RoleRef()" in source


def test_reasoner_direct_answer_request_disables_checkpoint_thinking_template():
    calls = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return [1, 2, 3]

    backend = object.__new__(Cosmos3ReasonerBackend)
    ids = backend._messages_to_prompt_ids(
        [{"role": "user", "content": "answer directly"}],
        Tokenizer(),
        request={"enable_thinking": False},
    )

    assert ids == [1, 2, 3]
    assert calls[0][1]["enable_thinking"] is False


def test_only_nano_reasoner_persists_deepstack_rows():
    nano = (ROOT / "graph_reasoner.py").read_text()
    edge = (ROOT / "graph_reasoner_edge.py").read_text()
    assert "input_deepstack_embeds_joined" in nano
    assert "input_deepstack_embeds_joined" not in edge


def test_reasoner_encoder_owns_aligned_timestamp_layout():
    for name in ("graph_reasoner.py", "graph_reasoner_edge.py"):
        source = (ROOT / name).read_text()
        assert "ext_input_ids" in source
        assert '"ext_input_ids": "pad_token_id"' in source
        assert '"ext_hash_ids": "hash_id"' in source
        assert "video_frame_timestamps" not in source


def test_reasoner_variant_selection_and_interleaved_mrope_are_explicit():
    start = (ROOT / "start.sh").read_text()
    assert (
        "edge) MODEL_NAME=Cosmos3-Edge; REASONER_GRAPH=graph_reasoner_edge.py" in start
    )
    assert "nano) MODEL_NAME=Cosmos3-Nano; REASONER_GRAPH=graph_reasoner.py" in start
    for name in ("sglang_config_edge.json", "sglang_config_nano.json"):
        config = json.loads((ROOT / name).read_text())
        assert config["rope_scaling"]["mrope_interleaved"] is True


def test_reasoner_loads_nested_transformer_weights_with_variant_config():
    config = (ROOT / "config.yaml").read_text()
    assert "model_path: ${OMNI_FLOW_MODEL_ROOT}/transformer" in config
    assert "image_token_id:" not in config
    edge = json.loads((ROOT / "sglang_config_edge.json").read_text())
    nano = json.loads((ROOT / "sglang_config_nano.json").read_text())
    assert (edge["image_token_id"], edge["video_token_id"]) == (19, 18)
    assert (nano["image_token_id"], nano["video_token_id"]) == (151655, 151656)
    assert edge["vision_config"]["deepstack_visual_indexes"] == []
    assert nano["vision_config"]["deepstack_visual_indexes"] == [8, 16, 24]


def test_generator_disables_cross_request_radix_prefix_reuse():
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    assert config["llm"]["backend_params"]["disable_radix_cache"] is True


def test_generator_roles_advertise_the_same_shared_kv_budget():
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    expected = "${OMNI_FLOW_COSMOS_MAX_TOTAL_TOKENS}"
    assert config["llm"]["backend_params"]["max_total_tokens"] == expected
    assert config["diffusion"]["llm_backbone_params"]["max_total_tokens"] == expected
    assert config["llm"]["backend_params"]["max_running_requests"] == (
        "${OMNI_FLOW_COSMOS_MAX_RUNNING_REQUESTS}"
    )
    assert config["diffusion"]["llm_backbone_params"]["max_running_requests"] == (
        "${OMNI_FLOW_COSMOS_MAX_RUNNING_REQUESTS}"
    )
    assert config["diffusion"]["max_inflight_requests"] == (
        "${OMNI_FLOW_COSMOS_MAX_INFLIGHT_REQUESTS}"
    )
    start = (ROOT / "start.sh").read_text()
    assert (
        'export OMNI_FLOW_COSMOS_MAX_TOTAL_TOKENS="'
        '${OMNI_FLOW_COSMOS_MAX_TOTAL_TOKENS:-131072}"' in start
    )
    assert (
        'export OMNI_FLOW_COSMOS_MAX_RUNNING_REQUESTS="'
        '${OMNI_FLOW_COSMOS_MAX_RUNNING_REQUESTS:-4}"' in start
    )
    assert (
        'export OMNI_FLOW_COSMOS_MAX_INFLIGHT_REQUESTS="'
        '${OMNI_FLOW_COSMOS_MAX_INFLIGHT_REQUESTS:-32}"' in start
    )


def test_video_decoder_serializes_high_resolution_materialization():
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    decode = config["vae_decoder"]["dynamic_batching"]["decode"]
    assert decode == {
        "max_batch_size": 1,
        "max_wait_ms": 5,
        "max_concurrent_batches": 1,
    }


def test_nano_generator_perf_uses_official_quality_configuration():
    ci = (ROOT / "ci" / "ci.yaml").read_text()
    assert 'assets/example_t2v_prompt.json' in ci
    assert 'assets/example_i2v_input.jpg' in ci
    assert 'assets/example_i2v_prompt.json' in ci
    assert ci.count('assets/negative_prompt.json') >= 3
    assert ci.count('--steps 35 --frames 189 --height 384 --width 672') >= 2
    assert ci.count('--guidance 6 --flow-shift 10') >= 2
    assert '--command-timeout-s 10800' in ci
    assert 'a modern robotic arm' in ci
    assert 'dashcam view of a coastal mountain road' in ci


def test_official_i2v_pairwise_judge_samples_temporal_state_changes():
    manifest = yaml.safe_load((ROOT / "ci" / "ci.yaml").read_text())
    suite = next(
        item
        for item in manifest["suites"]
        if item["id"] == "diffusion_v2_official_i2v_ab"
    )
    evaluator = suite["runs"][0]["assertions"]["evaluators"][0]
    assert evaluator["sample_size"] == 16


def test_edge_i2v_judge_preserves_the_conditioning_flower_identity():
    manifest = yaml.safe_load((ROOT / "ci" / "ci.yaml").read_text())
    suite = next(item for item in manifest["suites"] if item["id"] == "edge_contract")
    run = next(item for item in suite["runs"] if item["id"] == "image_to_video")
    evaluator = run["assertions"]["evaluators"][0]
    assert "green stem and a red-and-yellow flower" in evaluator["prompt"]
    assert "do not constitute replacement" in evaluator["prompt"]


def test_cosmos_resources_use_the_ci_selected_ib_device():
    start = (ROOT / "start.sh").read_text()
    assert 'COSMOS3_CI_IB_DEVICE:-mlx5_0' in start
    for name in (
        "resource.yaml",
        "resource_generator.yaml",
        "resource_action.yaml",
        "resource_reasoner.yaml",
    ):
        resource = yaml.safe_load((ROOT / name).read_text())
        memory = resource["resources"]["resource_groups"][0]["memory_manager"]
        assert memory["disaggregation_ib_device"] == "${OMNI_FLOW_IB_DEVICE}"
        assert memory["offload_timeout_s"] == 30
    manifest = yaml.safe_load((ROOT / "ci" / "ci.yaml").read_text())
    for deployment in manifest["deployments"].values():
        requirements = deployment.get("required_environment", [])
        assert any(
            item.get("name") == "COSMOS3_CI_IB_DEVICE"
            and item.get("kind") == "infiniband_device"
            for item in requirements
        )


def test_entry_does_not_duplicate_role_owned_page_cleanup():
    # Global parameters are discovered from the compiled graphs. Diffusion V2
    # releases request KV through its paged planner and the control-flow tail
    # barrier releases Reasoner state, so Entry must not hard-code either set.
    source = (ROOT / "entry.py").read_text()
    assert "release_tmp_cache" not in source
    assert "reasoner_history_info" not in source
    assert "reasoner_kv_cache" not in source


def test_webui_multi_turn_matches_http_lifecycle():
    for name in ("model_edge.yaml", "model_nano.yaml"):
        source = (ROOT / "webui" / name).read_text()
        # Two Reasoner cards retain client-side multi-turn messages. Generator
        # cards advertise no hidden conversation state.
        assert source.count("multi_turn: true") == 2
        assert source.count("multi_turn: false") >= 3


def test_action_graphs_use_common_encoder_and_decoder_interfaces():
    forward = (ROOT / "graph_forward.py").read_text()
    policy = (ROOT / "graph_action.py").read_text()
    assert "action_encoder.encode(" in forward
    assert 'output_name_map={"action_emb": "action_latents"}' in forward
    assert "BatchingStrategy.DynamicBatching" in forward
    assert "action_decoder.decode(" in policy
    assert "BatchingStrategy.DynamicBatching" in policy
    assert "wait_outputs=[action_response]" in policy
    assert "video_response" not in policy


def test_video_graphs_preserve_the_diffusion_decode_context_name():
    for name in ("graph_video.py", "graph_forward.py"):
        source = (ROOT / name).read_text()
        assert "video_decode_context" in source
        assert '"video_decode_context": "decode_metadata_json"' in source
        assert 'generated_latents.attr(device="accelerator")' in source


def test_video_decoder_uses_shared_3d_convolution_layout():
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    params = config["vae_decoder"]["backend_params"]
    assert params["vae_memory_format"] == "channels_last_3d"
    assert params["cudnn_benchmark"] is True


def test_video_encoder_tiles_full_length_720p_conditions():
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    params = config["vae_encoder"]["backend_params"]
    assert params["vae_enable_tiling"] is True
    assert params["vae_tile_sample_min_height"] == 512
    assert params["vae_tile_sample_min_width"] == 512
    assert params["vae_tile_sample_stride_height"] == 384
    assert params["vae_tile_sample_stride_width"] == 384


def test_encoder_branches_are_payload_driven_and_counts_gate_the_join():
    for name in ("graph_video.py", "graph_action.py", "graph_forward.py"):
        source = (ROOT / name).read_text()
        assert "inputs_or=[[condition_video," in source
    for name in ("graph_video.py", "graph_action.py"):
        source = (ROOT / name).read_text()
        assert '"condition_latents": condition_video_count' in source
    forward = (ROOT / "graph_forward.py").read_text()
    assert "inputs_or=[[condition_action," in forward
    assert '"condition_latents": 1' in forward
    assert '"action_latents": 1' in forward


def test_cosmos_runtime_does_not_import_reference_frameworks():
    files = list(ROOT.rglob("*.py"))
    forbidden = ("vllm_omni", "diffusers", "transformers", "lerobot", "openvla")
    for path in files:
        source = path.read_text()
        for module in forbidden:
            assert f"import {module}" not in source, (path, module)
            assert f"from {module}" not in source, (path, module)
