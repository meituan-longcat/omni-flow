from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import yaml

from omni_flow.compute_flow.realtime.vad import (
    resolve_server_vad_options,
)

from omni_flow.compute_flow.llm.tts.test_support import (
    complete_tts_request_cache_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]

from omni_flow.data_flow.memory_manager_client import MemoryManagerClient
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.graph_define import (
    GlobalParameters,
    GlobalParametersRef,
)
from omni_flow.control_flow.roles.role import RoleImpl


ROOT = Path(__file__).parents[1]


def test_role_resolves_equivalent_capability_to_distinct_graph_resource():
    parser = GraphParser(str(ROOT / "graph.py"))
    role = RoleImpl.__new__(RoleImpl)
    role.graph_parsers = {"minicpmo": parser}

    role.name = "thinker"
    assert role._bound_global_param_equivalents() == {
        "history_info": "thinker_history_info",
        "kv_cache": "thinker_kv_cache",
    }
    assert role._bound_global_param_recomputability() == {
        "thinker_history_info": False,
        "thinker_kv_cache": True,
    }
    role.name = "talker"
    assert role._bound_global_param_equivalents() == {
        "history_info": "talker_history_info",
        "kv_cache": "talker_kv_cache",
    }
    assert role._bound_global_param_recomputability() == {
        "talker_history_info": False,
        "talker_kv_cache": True,
    }


def test_role_resolves_capabilities_from_definition_across_graph_ref():
    definition = GlobalParameters(
        name="model_kv",
        equivalent="kv_cache",
        recomputable=True,
    )
    reference = GlobalParametersRef(name="model_kv")
    definition_parser = SimpleNamespace(
        structured_graph=SimpleNamespace(
            global_parameters=[
                SimpleNamespace(name="model_kv", params=definition)
            ],
            all_nodes=[],
        )
    )
    reference_parser = SimpleNamespace(
        structured_graph=SimpleNamespace(
            global_parameters=[
                SimpleNamespace(name="model_kv", params=reference)
            ],
            all_nodes=[
                SimpleNamespace(
                    role="consumer",
                    global_parameters=[
                        SimpleNamespace(name="model_kv", params=reference)
                    ],
                )
            ],
        )
    )
    role = RoleImpl.__new__(RoleImpl)
    role.graph_parsers = {
        "definition": definition_parser,
        "reference": reference_parser,
    }
    role.name = "consumer"

    assert role._bound_global_param_equivalents() == {"kv_cache": "model_kv"}
    assert role._bound_global_param_recomputability() == {"model_kv": True}


def test_role_pushes_both_global_parameter_capability_maps():
    parser = GraphParser(str(ROOT / "graph.py"))
    role = RoleImpl.__new__(RoleImpl)
    role.graph_parsers = {"minicpmo": parser}
    role.name = "thinker"

    class Recorder:
        equivalents = None
        recomputability = None

        def set_global_parameter_equivalents(self, value):
            self.equivalents = value

        def set_global_parameter_recomputability(self, value):
            self.recomputability = value

    role.memory_manager = Recorder()
    role._configure_global_parameter_capabilities()

    assert role.memory_manager.equivalents == {
        "history_info": "thinker_history_info",
        "kv_cache": "thinker_kv_cache",
    }
    assert role.memory_manager.recomputability == {
        "thinker_history_info": False,
        "thinker_kv_cache": True,
    }


def test_external_kv_negotiation_honors_configured_token_limit():
    # SGLang owns this implementation.  Audit the checked-out integration
    # without requiring OmniFlow-specific helpers in the upstream module.
    source_path = (
        PROJECT_ROOT
        / "sglang/python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py"
    )
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    assignment = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "sync_token_capacity"
            for target in node.targets
        )
    )
    expression = ast.unparse(assignment.value)
    assert expression.startswith("min(")
    assert "local_token_capacity" in expression
    assert "max_total_tokens" in expression


def test_graph_equivalents_cover_all_mm_rpc_parameter_spellings(monkeypatch):
    monkeypatch.delenv(
        MemoryManagerClient._GLOBAL_PARAMETER_EQUIVALENTS_ENV, raising=False
    )
    client = MemoryManagerClient.__new__(MemoryManagerClient)
    client.role_name = "thinker"
    client.instance_id = "local:test"
    client.set_global_parameter_equivalents(
        {
            "history_info": "thinker_history_info",
            "kv_cache": "thinker_kv_cache",
        }
    )

    by_name = client._build_request_data("get_page_count", name="kv_cache")
    by_param_name = client._build_request_data(
        "match_session_prefix", param_name="history_info"
    )
    history_plan = client._build_request_data(
        "get_history_page_plan", param_name="history_info"
    )
    lifecycle = client._build_request_data(
        "session_global_params_lifecycle",
        param_names=["thinker_history_info", "thinker_kv_cache"],
    )

    assert by_name["params"]["name"] == "thinker_kv_cache"
    assert by_param_name["params"]["param_name"] == "thinker_history_info"
    assert history_plan["params"]["param_name"] == "thinker_history_info"
    assert lifecycle["params"]["param_names"] == [
        "thinker_history_info",
        "thinker_kv_cache",
    ]

    inherited = MemoryManagerClient.__new__(MemoryManagerClient)
    inherited.role_name = "thinker-engine"
    inherited.instance_id = "local:engine"
    assert inherited._build_request_data(
        "get_page_count", name="kv_cache"
    )["params"]["name"] == "thinker_kv_cache"


def test_thinker_and_talker_need_no_environment_aliases():
    resource = yaml.safe_load((ROOT / "resource.yaml").read_text(encoding="utf-8"))
    roles = {
        role["name"]: role
        for role in resource["resources"]["resource_groups"][0]["roles"]
    }
    thinker_env = roles["thinker"]["ray_actor_options"]["env_vars"]
    talker_env = roles["talker"]["ray_actor_options"]["env_vars"]
    assert "OMNI_FLOW_HISTORY_GLOBAL_PARAMETER" not in thinker_env
    assert "OMNI_FLOW_KV_GLOBAL_PARAMETER" not in thinker_env
    assert "OMNI_FLOW_HISTORY_GLOBAL_PARAMETER" not in talker_env
    assert "OMNI_FLOW_KV_GLOBAL_PARAMETER" not in talker_env


def test_local_profile_disables_unbounded_cpu_l2_mirror():
    resource = yaml.safe_load((ROOT / "resource.yaml").read_text(encoding="utf-8"))
    memory_manager = resource["resources"]["resource_groups"][0][
        "memory_manager"
    ]

    # MiniCPM-o's Thinker/Talker KV layouts are large.  The local profile does
    # not need a lower-tier replica, and enabling ratio > 1 would allocate it
    # in addition to cpu_capacity_gb, outside that fixed tmp-buffer budget.
    assert memory_manager["global_params_cpu_radio"] == 0.0
    assert memory_manager["global_params_ssd_radio"] == 0.0
    assert memory_manager["cpu_capacity_gb"] == 8
    assert memory_manager["transfer_engine_chunk_size_limit_gb"] == 4


def test_concurrent_kv_offload_timeouts_allow_real_transfers_to_finish():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    resource = yaml.safe_load((ROOT / "resource.yaml").read_text(encoding="utf-8"))
    offload_timeout = resource["resources"]["resource_groups"][0][
        "memory_manager"
    ]["offload_timeout_s"]

    assert offload_timeout == 30
    for role_name in ("thinker", "talker"):
        allocation_timeout = config[role_name]["backend_params"][
            "kv_allocation_timeout"
        ]
        assert allocation_timeout == 60
        assert allocation_timeout > offload_timeout


def test_talker_uses_native_paged_kv_model_contract():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    params = config["talker"]["backend_params"]
    override = params["json_model_override_args"]

    assert override["omni_architectures"] == ["MiniCPMO45SglangTalker"]
    assert override["hidden_size"] == 768
    assert override["num_hidden_layers"] == 20
    assert override["num_attention_heads"] == 12
    assert override["num_key_value_heads"] == 12
    assert override["vocab_size"] == 6562
    assert params["attention_backend"] == "triton"
    assert params["skip_tokenizer_init"] is None
    expected_cache = complete_tts_request_cache_config(
        hidden_size=768, audio_code_width=1
    )
    expected_cache["request_cache_name_dtype_dim"].extend(
        [
            "minicpm_talker_text_token_ids,int32,1",
            "minicpm_talker_thinker_hidden,bfloat16,4096",
            "minicpm_talker_input_mode,int32,1",
        ]
    )
    expected_cache["request_cache_input_names"].extend(
        [
            "minicpm_talker_text_token_ids",
            "minicpm_talker_thinker_hidden",
            "minicpm_talker_input_mode",
        ]
    )
    expected_cache["request_cache_input_defaults"] = {
        "minicpm_talker_input_mode": 0
    }
    assert params["request_cache_config"] == expected_cache
    assert params["streaming_segment_max_new_tokens"] == 500
    assert params["max_total_tokens"] == 81920
    assert params["disable_overlap_schedule"] is None


def test_thinker_bridge_matches_official_streaming_chunk_size():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    params = config["thinker"]["backend_params"]

    assert params["talker_bridge_streaming_enabled"] is True
    assert params["talker_bridge_chunk_tokens"] == 10
    assert params["disable_overlap_schedule"] is None


def test_realtime_backend_policy_is_not_in_webui_catalog():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    catalog = yaml.safe_load(
        (ROOT / "webui" / "model.yaml").read_text(encoding="utf-8")
    )
    runtime = config["entry"]["realtime"]
    public = catalog["models"][0]["realtime"]

    assert runtime["video"]["provider"] == "sampled_frames"
    assert runtime["vad"]["provider"] == "silero"
    mobile_options, mobile_profile = resolve_server_vad_options(
        runtime["vad"], client_profile="mobile", requested_profile="auto"
    )
    assert mobile_profile == "noise_resistant"
    assert mobile_options["threshold"] == 0.72
    assert mobile_options["negative_threshold"] == 0.52
    assert mobile_options["min_speech_ms"] == 256
    assert mobile_options["min_silence_ms"] == 1280
    assert runtime["sampling_params"]["max_new_tokens"] == 512
    assert runtime["prefill"] == {
        "enabled": True,
        "interval_ms": 1000,
        "min_audio_ms": 1000,
        "min_audio_growth_ms": 800,
        "min_video_frames": 0,
        "min_video_growth_frames": 0,
        "max_prefills_per_turn": 16,
    }
    assert "prefill" not in public
    assert "provider" not in public["video"]
    assert public["vad"]["location"] == "server"
    assert public["vad"]["client_barge_in"] == {
        "enabled": True,
        "confirmation": "client_energy",
        "energy_threshold": 0.045,
        "echo_energy_ratio": 0.65,
        "min_speech_ms": 256,
        "mobile": {
            "energy_threshold": 0.06,
            "echo_energy_ratio": 0.8,
            "min_speech_ms": 320,
        },
    }
    assert public["audio_processing"]["denoise"] == {
        "enabled": True,
        "high_pass_hz": 100,
        "min_noise_floor": 0.008,
        "max_noise_floor": 0.025,
        "noise_floor_ratio": 1.8,
        "playback_echo_ratio": 0.65,
        "playback_min_energy": 0.01,
        "playback_release_ms": 400,
        "attenuation": 0.03,
        "mobile": {
            "high_pass_hz": 140,
            "min_noise_floor": 0.012,
            "max_noise_floor": 0.04,
            "noise_floor_ratio": 2.4,
            "playback_echo_ratio": 0.8,
            "playback_min_energy": 0.008,
            "playback_release_ms": 600,
            "attenuation": 0.01,
        },
    }
    desktop_options, desktop_profile = resolve_server_vad_options(
        runtime["vad"], client_profile="desktop", requested_profile="auto"
    )
    assert desktop_profile == "standard"
    assert desktop_options["threshold"] == 0.62
    assert desktop_options["negative_threshold"] == 0.42
    assert desktop_options["min_speech_ms"] == 192
    assert desktop_options["min_silence_ms"] == 960
    assert public["transport"]["mode"] == "websocket_turns"
    assert public["video"]["sample_fps"] == runtime["video"]["sample_fps"]

    entry = (ROOT / "entry.py").read_text(encoding="utf-8")
    assert "barge_in_candidate_generation_id=" in entry
    assert '"unconfirmed_playback_overlap"' in entry
    assert "generation_still_playing" in entry
    assert 'barge_in["confirmed"] = True' in entry
    assert "async def settle_prefill" in entry
    assert "await settle_prefill()" in entry
    assert 'request.query.get("client_profile")' in entry
    assert 'request.query.get("vad_profile")' in entry
    assert '"input_audio_buffer.speech_stopped"' in entry
    assert "audio=base64.b64encode(" in entry
    run_prefill = entry.split("async def run_prefill", 1)[1].split(
        "def maybe_schedule_prefill", 1
    )[0]
    assert '{"input_request": graph_request}' in run_prefill
    assert "json.dumps(" not in run_prefill


def test_talker_model_contains_official_condition_boundaries():
    source = (ROOT / "role_impl" / "modeling" / "talker.py").read_text(encoding="utf-8")
    role_source = (ROOT / "role_impl" / "talker.py").read_text(encoding="utf-8")
    assert "projected[prompt_mask] = self.emb_text(prompt_ids)" in source
    assert "projected[semantic_mask] += semantic" in source
    assert "[self.talker_text_eos_id, self.talker_audio_bos_id]" in role_source
    assert "engine.embedding_lookup" not in role_source
    assert "HISTORY_INPUT_EMBS_KEY" in source
    assert "resolve_decode_feedback_embeddings" in source
    assert "audio_codes" in source
    # MiniCPM's TTS Llama input embedding remains 32k, independently of its
    # 6562-way codec output head.
    assert "MINICPM_TTS_BACKBONE_VOCAB_SIZE = 32000" in source
    assert "self.model.embed_tokens = VocabParallelEmbedding" in source
    assert "self.lm_head.weight.weight_loader" in source


def test_llms_extend_pure_text_sglang_models_only():
    thinker = (ROOT / "role_impl" / "modeling" / "thinker.py").read_text(
        encoding="utf-8"
    )
    talker = (ROOT / "role_impl" / "modeling" / "talker.py").read_text(
        encoding="utf-8"
    )
    assert "Qwen3ForCausalLM" in thinker
    assert "Qwen2ForCausalLM" in thinker
    assert "LlamaForCausalLM" in talker
    for forbidden in (
        "MiniCPMOForCausalLM",
        "Qwen3OmniMoeForConditionalGeneration",
        "Qwen3OmniMoeThinkerForConditionalGeneration",
    ):
        assert forbidden not in thinker
        assert forbidden not in talker


def test_model_differences_are_compute_flow_hooks():
    encoders = (ROOT / "role_impl" / "encoders.py").read_text(encoding="utf-8")
    decoder = (ROOT / "role_impl" / "decoder.py").read_text(encoding="utf-8")
    talker = (ROOT / "role_impl" / "talker.py").read_text(encoding="utf-8")
    assert "class MiniCPMO45VisionEncoderHook(VisionEncoderHook)" in encoders
    assert "class MiniCPMO45AudioEncoderHook(AudioEncoderHook)" in encoders
    assert "class MiniCPMO45AudioDecoderHook(AudioDecoderHook)" in decoder
    assert "class MiniCPMO45TalkerRole(TtsSglangBackend)" in talker
    assert "def prepare_conditioning" in talker
    assert "def codec_decoder_context" in talker


def test_audio_decoder_orphan_state_cleanup_is_bounded():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    backend = config["audio_decoder"]["backend_params"]
    assert backend["state_ttl_seconds"] == 10.0
    assert backend["state_sweep_interval_seconds"] == 1.0
