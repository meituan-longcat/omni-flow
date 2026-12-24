from __future__ import annotations

import ast
from pathlib import Path

import yaml

from omni_flow.compute_flow.entry.realtime.vad import (
    resolve_server_vad_options,
)

from omni_flow.compute_flow.llm.tts.test_support import (
    complete_tts_request_cache_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]

from omni_flow.data_flow.client.manager import NativeDataFlowManager
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.graph import GlobalParameters, GlobalParametersRef
from omni_flow.control_flow.sdk.role import RoleImpl


ROOT = Path(__file__).parents[1]


def test_role_resolves_equivalent_capability_to_distinct_graph_resource():
    parser = GraphParser(str(ROOT / "graph.py"))
    role = RoleImpl.__new__(RoleImpl)
    role.graph_parsers = {"minicpmo": parser}

    role.name = "thinker"
    assert role._bound_global_param_equivalents() == {
        "kv_cache": "thinker_kv_cache",
    }
    role.name = "talker"
    assert role._bound_global_param_equivalents() == {
        "kv_cache": "talker_kv_cache",
    }


def test_role_resolves_capabilities_from_definition_across_graph_ref(tmp_path):
    definition_path = tmp_path / "definition.py"
    definition_path.write_text(
        "from omni_flow.control_flow.sdk.graph import GlobalParameters\n"
        'model_kv = GlobalParameters(name="model_kv", equivalent="kv_cache")\n',
        encoding="utf-8",
    )
    reference_path = tmp_path / "reference.py"
    reference_path.write_text(
        "from omni_flow.control_flow.sdk.graph import GlobalParametersRef, Role, Placeholder\n"
        'model_kv = GlobalParametersRef(name="model_kv")\n'
        "consumer = Role()\n"
        "request = Placeholder()\n"
        "result = consumer.consume(inputs=[request], global_parameters=[model_kv])\n",
        encoding="utf-8",
    )
    definition_parser = GraphParser(str(definition_path))
    reference_parser = GraphParser(str(reference_path))
    role = RoleImpl.__new__(RoleImpl)
    role.graph_parsers = {
        "definition": definition_parser,
        "reference": reference_parser,
    }
    role.name = "consumer"

    assert role._bound_global_param_equivalents() == {"kv_cache": "model_kv"}


def test_role_pushes_both_global_parameter_capability_maps():
    parser = GraphParser(str(ROOT / "graph.py"))
    role = RoleImpl.__new__(RoleImpl)
    role.graph_parsers = {"minicpmo": parser}
    role.name = "thinker"

    class Recorder:
        equivalents = None

        def set_global_parameter_equivalents(self, value):
            self.equivalents = value

    role.memory_manager = Recorder()
    role._configure_global_parameter_capabilities()

    assert role.memory_manager.equivalents == {
        "kv_cache": "thinker_kv_cache",
    }


def test_external_kv_negotiation_honors_configured_token_limit(monkeypatch):
    from types import SimpleNamespace
    from sglang.srt.integration import kv_capacity
    from sglang.srt.mem_cache import kv_cache_configurator as kv_config
    from sglang.srt.mem_cache import request_cache
    from sglang.srt.model_executor import pool_configurator

    proposals = []

    class Cache:
        @classmethod
        def get_instance(cls):
            return cls()

        def negotiate_global_params_page_count(self, **kwargs):
            proposals.append(kwargs)
            return kwargs["proposed_page_count"]

    class Configurator:
        def calculate_pool_sizes(self, budget, page_size):
            return SimpleNamespace(max_total_num_tokens=128)

        def calculate_pool_sizes_from_max_tokens(self, tokens, page_size):
            return SimpleNamespace(max_total_num_tokens=tokens // page_size * page_size)

        def external_bytes_per_token(self):
            return 16

    schedule = SimpleNamespace(max_total_tokens=65, page_size=16,
                               mem_fraction_static=0.8)
    parallel = SimpleNamespace(tp_rank=0, pp_size=1)
    configurator = Configurator()
    monkeypatch.setattr(kv_config, "get_schedule", lambda: schedule)
    monkeypatch.setattr(kv_config, "get_parallel", lambda: parallel)
    monkeypatch.setattr(kv_config, "get_memory", lambda: SimpleNamespace(enable_unified_memory=False))
    monkeypatch.setattr(kv_capacity, "get_schedule", lambda: schedule)
    monkeypatch.setattr(kv_capacity, "get_parallel", lambda: parallel)
    monkeypatch.setattr(request_cache, "RequestCache", Cache)
    monkeypatch.setattr(pool_configurator, "create_memory_pool_configurator", lambda _: configurator)
    runner = object.__new__(kv_config.KVCacheConfigurator)
    runner.server_args = SimpleNamespace(enable_omni_kv_cache=True)
    runner.page_size, runner.gpu_id, runner.device = 16, 0, "cuda"
    for limit, expected in ((65, 64), (None, 128)):
        schedule.max_total_tokens = limit
        # .21 applies the real user constraint before negotiating page counts.
        config = runner.config_from_budget(2048)
        result = kv_capacity.negotiate_capacity(runner, configurator, config)
        assert result.max_total_num_tokens == expected
        assert proposals[-1]["proposed_page_count"] == expected // 16


def test_graph_equivalents_resolve_native_parameter_identity(monkeypatch):
    from unittest.mock import Mock

    client = NativeDataFlowManager.__new__(NativeDataFlowManager)
    client.model = "model"
    client.revision = "test-revision"
    client._native_client = Mock()
    monkeypatch.setattr(client, "model_pool_device_ordinals", lambda: {"cuda:0": 0})
    client._equivalents = {}
    client._models = {}
    client._sequence_provider = None
    from threading import RLock
    client._model_lock = RLock()
    client._sequence_initializing = None
    client._history_cursor_providers = {}
    client.config = {}
    monkeypatch.setenv("OMNI_FLOW_V2_CLIENT_CONFIG_JSON", "{}")
    client.set_global_parameter_equivalents({
        "history_info": "thinker_history_info", "kv_cache": "thinker_kv_cache"})
    assert client.parameter_name("history_info") == "model:thinker_history_info"
    assert client.parameter_name("kv_cache") == "model:thinker_kv_cache"
    assert client.parameter_name("thinker_kv_cache") == "model:thinker_kv_cache"
    client._native_client.configure_load_models.assert_called_once_with(
        [("model:thinker_kv_cache", "test-revision")], devices=[0]
    )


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
    assert "transfer_engine_chunk_size_limit_gb" not in memory_manager


def test_kv_capacity_wait_keeps_physical_transfer_deadline():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    resource = yaml.safe_load((ROOT / "resource.yaml").read_text(encoding="utf-8"))
    memory_manager = resource["resources"]["resource_groups"][0][
        "memory_manager"
    ]
    assert "offload_timeout_s" not in memory_manager
    for role_name in ("thinker", "talker"):
        assert "kv_allocation_timeout" not in config[role_name]["backend_params"]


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
    assert params["mem_fraction_static"] == 0.70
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
    assert "RustHttpRoute(" in entry
    assert "'minicpmo.realtime.v1'" in entry
    assert "speech_assets(" in entry
    turns_rs = (
        ROOT.parents[1]
        / "compute_flow"
        / "entry"
        / "realtime_native"
        / "src"
        / "turns.rs"
    ).read_text(encoding="utf-8")
    assert "barge_in_candidate_generation_id" in turns_rs
    assert '"unconfirmed_playback_overlap"' in turns_rs
    assert '"input_audio_buffer.speech_stopped"' in turns_rs
    assert '"client_profile"' in turns_rs


def test_talker_model_contains_official_condition_boundaries():
    source = (ROOT / "role_impl" / "modeling" / "talker.py").read_text(encoding="utf-8")
    role_source = (ROOT / "role_impl" / "talker.py").read_text(encoding="utf-8")
    assert "projected[prompt_mask] = self.emb_text(prompt_ids)" in source
    assert "projected[semantic_mask] += semantic" in source
    # Boundary order is exercised by the native conditioning/segmentation tests.
    assert "text_eos=int(tts.text_eos_token_id)" in role_source
    assert "audio_bos=int(tts.audio_bos_token_id)" in role_source
    assert "engine.embedding_lookup" not in role_source
    assert "SEQUENCE_INPUT_EMBS_KEY" in source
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
    assert "def _native_business_hook" in talker
    assert "def _generate_with_inputs" not in talker
    assert "def cancel_generate" not in talker


def test_audio_decoder_orphan_state_cleanup_is_bounded():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    backend = config["audio_decoder"]["backend_params"]
    assert backend["state_ttl_seconds"] == 10.0
    assert backend["state_sweep_interval_seconds"] == 1.0
