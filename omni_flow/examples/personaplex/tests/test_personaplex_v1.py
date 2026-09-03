from __future__ import annotations

import asyncio
import ast
import base64
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.encoder.audio_encoder.base import AudioReferenceArtifact
from omni_flow.deploy.webui.catalog.types import ServiceDefinition
from omni_flow.deploy.webui.server import _is_realtime_only_service

from omni_flow.examples.personaplex.role_impl.alignment import (
    AgentDelayState,
    align_agent,
    align_user,
    code_row,
)
from omni_flow.examples.personaplex.role_impl.model_contract import (
    validate_sample_tensors,
)
from omni_flow.examples.personaplex.role_impl.conditioning import (
    optional_voice_embeddings,
    prefill_placeholder_ids,
)
from omni_flow.examples.personaplex.role_impl.mimi import (
    PersonaPlexMimiDecoderHook,
    _pcm_frame,
)
from omni_flow.examples.personaplex.role_impl.encoder import PersonaPlexMimiEncoderRole
from omni_flow.examples.personaplex.role_impl.moshi import (
    PersonaPlexMoshiRole,
    _positive_config_int,
)
from omni_flow.examples.personaplex.role_impl.modeling.personaplex import (
    OmniPersonaPlexForCausalLM,
)
from omni_flow.examples.personaplex.role_impl.protocol import (
    CODEBOOKS,
    FRAME_SAMPLES,
    normalize_request,
)
from omni_flow.examples.personaplex.role_impl.policy import AUDIO_INITIAL_TOKEN


ROOT = Path(__file__).parents[1]


def test_user_and_agent_rows_use_the_documented_delay_direction():
    previous_user = torch.arange(10, 18)
    current_user = torch.arange(20, 28)
    assert align_user(current_user, previous_user).tolist() == [20, 11, 12, 13, 14, 15, 16, 17]

    current_agent = torch.arange(30, 38)
    successor_agent = torch.arange(40, 48)
    assert align_agent(current_agent, successor_agent).tolist() == [30, 41, 42, 43, 44, 45, 46, 47]


def test_mimi_user_codes_use_inline_transport_instead_of_mm_copy():
    role = object.__new__(PersonaPlexMimiEncoderRole)
    frame = {}
    role._publish_reference(
        AudioReferenceArtifact(
            tensors={"user_codes": torch.arange(8, dtype=torch.int64)},
            kind="personaplex_user_codes",
            token_count=1,
            frame_count=1,
        ),
        SimpleNamespace(),
        frame,
    )
    assert frame == {"user_codes": list(range(8))}


def test_live_join_completes_pending_tail_without_adding_a_position():
    raw, effective, aligned = PersonaPlexMoshiRole._complete_pending_audio_rows(
        model_codes=torch.arange(30, 38),
        previous_user_codes=torch.arange(10, 18),
        current_user_codes=torch.arange(20, 28),
        pending_from_first_frame=False,
    )
    assert raw.tolist() == list(range(30, 38))
    assert effective.tolist() == list(range(30, 38))
    assert aligned.tolist() == [20, 11, 12, 13, 14, 15, 16, 17]


def test_live_join_preserves_initial_delayed_codebooks_for_first_pending_row():
    raw, effective, aligned = PersonaPlexMoshiRole._complete_pending_audio_rows(
        model_codes=torch.arange(30, 38),
        previous_user_codes=torch.arange(10, 18),
        current_user_codes=torch.arange(20, 28),
        pending_from_first_frame=True,
    )
    assert raw.tolist() == list(range(30, 38))
    assert effective.tolist() == [30] + [AUDIO_INITIAL_TOKEN] * 7
    assert aligned.tolist() == [20] + [AUDIO_INITIAL_TOKEN] * 7


def test_first_agent_frame_is_warmup_and_successor_releases_it():
    state = AgentDelayState()
    assert state.push(torch.arange(8)) is None
    sequence_no, codes = state.push(torch.arange(10, 18))
    assert sequence_no == 0
    assert codes.tolist() == [0, 11, 12, 13, 14, 15, 16, 17]


def test_delay_state_owns_rows_instead_of_aliasing_transport_memory():
    transport_slot = torch.arange(8)
    owned = code_row(transport_slot)
    state = AgentDelayState()
    assert state.push(transport_slot) is None

    # Simulate the transport pool reusing its output slot after the graph call.
    transport_slot.fill_(777)
    assert owned.tolist() == list(range(8))

    released = state.push(torch.arange(10, 18))
    assert released is not None
    _, codes = released
    assert codes.tolist() == [0, 11, 12, 13, 14, 15, 16, 17]


def test_flush_inserts_a_real_silence_successor():
    request = normalize_request(
        {"sequence_no": 7, "operation": "flush"}, session_id="session-1"
    )
    assert request.session_final
    assert not request.requested_prefill
    assert len(request.audio) == FRAME_SAMPLES
    assert set(request.audio) == {0.0}


def test_mimi_accepts_compact_pcm_frame_without_float_json_expansion():
    expected = torch.linspace(-1.0, 1.0, FRAME_SAMPLES, dtype=torch.float32)
    payload = "pcm_f32le;base64," + base64.b64encode(
        expected.numpy().tobytes()
    ).decode("ascii")

    actual = _pcm_frame(payload)

    assert torch.equal(actual, expected)


def test_mimi_rejects_malformed_compact_pcm_frame():
    with pytest.raises(ValueError, match="not valid base64"):
        _pcm_frame("pcm_f32le;base64,%%%")
    with pytest.raises(ValueError, match="requires 7680 bytes"):
        _pcm_frame(
            "pcm_f32le;base64," + base64.b64encode(b"short").decode("ascii")
        )


def test_sample_contract_has_two_rows_on_one_batch_position():
    values = {
        "moshi_user_codes": torch.zeros(2, 8, dtype=torch.long),
        "moshi_model_codes": torch.ones(2, 8, dtype=torch.long),
        "audio_codes": torch.ones(2, 8, dtype=torch.long),
        "history_input_embs": torch.zeros(2, 16),
        "history_input_hash_ids": torch.zeros(2, dtype=torch.long),
    }
    validate_sample_tensors(values, batch_size=2, hidden_size=16)
    with pytest.raises(ValueError, match="moshi_user_codes"):
        validate_sample_tensors(
            {**values, "moshi_user_codes": torch.zeros(2, 9)},
            batch_size=2,
            hidden_size=16,
        )


def test_mixed_session_first_frame_patch_is_row_local():
    model = object.__new__(OmniPersonaPlexForCausalLM)
    torch.nn.Module.__init__(model)
    user_cb0 = torch.nn.Embedding(32, 2)
    with torch.no_grad():
        values = torch.arange(32, dtype=torch.float32)
        user_cb0.weight.copy_(torch.stack((values, values * 2), dim=1))
    object.__setattr__(
        model,
        "input_embeddings",
        SimpleNamespace(audio_emb=[None] * CODEBOOKS + [user_cb0]),
    )
    feedback = torch.zeros(2, 2)
    current = torch.zeros(2, CODEBOOKS, dtype=torch.long)
    previous = torch.zeros_like(current)
    current[:, 0] = torch.tensor([7, 10])
    previous[:, 0] = torch.tensor([3, 1])
    first = torch.tensor([True, False])

    patched = model._patch_live_user_feedback(
        feedback, current, previous, first
    )

    assert patched[0].tolist() == [0.0, 0.0]
    assert patched[1].tolist() == [9.0, 18.0]


def test_code_rows_returns_host_first_frame_predicate():
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(
                input_extra_infos={
                    "moshi_current_user_codes": [1] * CODEBOOKS,
                    "moshi_previous_user_codes": [2] * CODEBOOKS,
                    "moshi_first_live_frame": False,
                }
            ),
            SimpleNamespace(
                input_extra_infos={
                    "moshi_current_user_codes": [3] * CODEBOOKS,
                    "moshi_previous_user_codes": [4] * CODEBOOKS,
                    "moshi_first_live_frame": True,
                }
            ),
        ]
    )

    current, previous, first, any_first = (
        OmniPersonaPlexForCausalLM._code_rows(batch, torch.device("cpu"))
    )

    assert current.tolist() == [[1] * CODEBOOKS, [3] * CODEBOOKS]
    assert previous.tolist() == [[2] * CODEBOOKS, [4] * CODEBOOKS]
    assert first.tolist() == [False, True]
    assert any_first is True


def test_personaplex_batches_sessions_without_speculative_schedule_overlap():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    params = config["moshi"]["backend_params"]

    assert params["max_running_requests"] == 16
    assert params["max_total_tokens"] == 2 * params["context_length"]
    assert params["page_size"] == 64
    assert params["history_info_page_count"] == (
        "${OMNI_FLOW_PERSONAPLEX_HISTORY_PAGE_COUNT}"
    )
    start = (ROOT / "start.sh").read_text(encoding="utf-8")
    assert 'OMNI_FLOW_PERSONAPLEX_HISTORY_PAGE_COUNT:=32768' in start
    assert params["disable_overlap_schedule"] is True


def test_personaplex_normalizes_environment_expanded_history_page_count():
    assert _positive_config_int("32768", name="history_info_page_count") == 32768
    for invalid in (None, True, 0, -1, "", "1.5", 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            _positive_config_int(invalid, name="history_info_page_count")


def test_personaplex_serializes_embedding_lookups_across_sessions():
    class Engine:
        def __init__(self):
            self.active = 0
            self.maximum_active = 0

        async def embedding_lookup(self, *, rid, **kwargs):
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            self.active -= 1
            return {"rid": rid, **kwargs}

    async def scenario():
        role = object.__new__(PersonaPlexMoshiRole)
        role._embedding_lookup_lock = asyncio.Lock()
        role.engine = Engine()
        results = await asyncio.gather(
            *(
                role._embedding_lookup(rid=f"request-{index}", input_ids_list=[[index]])
                for index in range(8)
            )
        )
        return role.engine.maximum_active, results

    maximum_active, results = asyncio.run(scenario())
    assert maximum_active == 1
    assert [item["rid"] for item in results] == [
        f"request-{index}" for index in range(8)
    ]


def test_personaplex_tmp_pool_uses_four_gib_transfer_boundaries():
    resource = yaml.safe_load((ROOT / "resource.yaml").read_text(encoding="utf-8"))
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]

    assert memory["cpu_capacity_gb"] == 4
    assert memory["transfer_engine_chunk_size_limit_gb"] == 4


def test_personaplex_concurrent_kv_offload_has_bounded_completion_headroom():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    resource = yaml.safe_load((ROOT / "resource.yaml").read_text(encoding="utf-8"))
    allocation_timeout = config["moshi"]["backend_params"][
        "kv_allocation_timeout"
    ]
    offload_timeout = resource["resources"]["resource_groups"][0][
        "memory_manager"
    ]["offload_timeout_s"]

    assert allocation_timeout == 60
    assert offload_timeout == 30
    assert allocation_timeout > offload_timeout


def test_full_duplex_ci_declares_all_fixed16_audio_outputs():
    manifest = yaml.safe_load(
        (ROOT / "ci" / "ci.yaml").read_text(encoding="utf-8")
    )
    suite = next(
        suite for suite in manifest["suites"]
        if suite["id"] == "realtime_quality"
    )
    run = next(
        run for run in suite["runs"]
        if run["id"] == "full_duplex_bench_v1"
    )

    assert run["output_cardinality"] == {"text": 1, "audio": 16}
    assert "--limit \"${PERSONAPLEX_CI_FULL_DUPLEX_LIMIT:-16}\"" in run["command"]
    assert "--concurrency 8" in run["command"]


def test_personaplex_declares_complete_history_feedback_schema():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cache = config["moshi"]["backend_params"]["request_cache_config"]
    layout = {
        name: (dtype, int(dim))
        for name, dtype, dim in (
            entry.split(",") for entry in cache["request_cache_name_dtype_dim"]
        )
    }

    assert layout == {
        "history_input_ids": ("int32", 1),
        "history_input_hash_ids": ("int32", 1),
        "history_input_embs": ("bfloat16", 4096),
    }
    assert cache["request_cache_input_names"] == [
        "history_input_ids",
        "history_input_embs",
    ]
    assert cache["request_cache_output_names"] == [
        "history_input_ids",
        "history_input_hash_ids",
        "history_input_embs",
    ]
    assert cache["request_cache_server_output_names"] == []
    assert cache["request_cache_feedback_names"] == ["history_input_embs"]


def test_graph_is_finite_and_uses_framework_termination():
    source = (ROOT / "graph.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert 'name="duplex_step"' in source
    assert "history_info = GlobalParameters()" in source
    assert "kv_cache = GlobalParameters(recomputable=True)" in source
    assert "wait_outputs_or=" in source
    assert "moshi.join_input(" in source
    assert "prefill_len, kv_prefix_len, actual_prefill" in source
    for removed in ("run_session", "join_step", "finish_flags_or"):
        assert removed not in source


def test_entry_queues_same_session_frames_without_pre_cancel():
    source = (ROOT / "entry.py").read_text(encoding="utf-8")
    assert "cancel_pre_call: bool = False" in source
    assert "cancel_pre_call=cancel_pre_call" in source
    # A distributed graph wrapper can consume CancelledError while draining
    # terminal ACKs. The old runner still needs a local epoch fence before it
    # mutates opened/reset_pending for the newly admitted epoch.
    assert "if work.epoch != frames.epoch:" in source


def test_entry_serializes_realtime_sessions_without_chat_or_a_service_wide_lock():
    source = (ROOT / "entry.py").read_text(encoding="utf-8")
    assert "_duplex_session_locks" in source
    assert "release_global_cache" not in source
    assert "GRAPH_HTTP_SESSION_PAGE_NAMES" not in source
    assert "self._forget_realtime_session(session_id)" in source
    assert "_duplex_replica_lock" not in source
    assert "_chat_session_locks" not in source
    assert '"/v1/chat/completions"' not in source
    assert 'WEBUI_API = "realtime_only"' in source


def test_roles_reuse_native_compute_flow_backends():
    moshi = (ROOT / "role_impl" / "moshi.py").read_text(encoding="utf-8")
    decoder = (ROOT / "role_impl" / "decoder.py").read_text(encoding="utf-8")
    resource = (ROOT / "resource.yaml").read_text(encoding="utf-8")
    encoder = (ROOT / "role_impl" / "encoder.py").read_text(encoding="utf-8")
    assert "class PersonaPlexMoshiRole(SglangBackend):" in moshi
    assert "class PersonaPlexMimiDecoderRole(TtsAudioDecoderRole):" in decoder
    assert "class PersonaPlexMimiEncoderRole(BatchedAudioEncoderRole):" in encoder
    assert "role_impl.encoder.PersonaPlexMimiEncoderRole" in resource


def test_streaming_codec_replaces_prefix_recompute():
    source = (ROOT / "role_impl" / "mimi.py").read_text(encoding="utf-8")
    assert "encode_frame" in source
    assert "decode_frame" in source
    assert "recomputed_prefix_samples" not in source


def test_mimi_decoder_rejects_special_or_corrupt_codes_before_cuda():
    valid = PersonaPlexMimiDecoderHook._current(
        SimpleNamespace(codes=torch.arange(8))
    )
    assert valid.shape == (1, 8)
    with pytest.raises(ValueError, match=r"\[0, 2047\]"):
        PersonaPlexMimiDecoderHook._current(
            SimpleNamespace(codes=torch.tensor([0, 1, 2, 3, 4, 5, 6, 2048]))
        )


def test_local_model_package_owns_temporal_depformer_and_feedback():
    source = (
        ROOT / "role_impl" / "modeling" / "personaplex.py"
    ).read_text(encoding="utf-8")
    assert "class OmniPersonaPlexForCausalLM(LlamaForCausalLM):" in source
    assert "PersonaPlexDepformer" in source
    for field in (
        "USER_CODES_KEY",
        "MODEL_CODES_KEY",
        "AUDIO_CODES_KEY",
        "HISTORY_INPUT_EMBS_KEY",
    ):
        assert field in source


def test_realtime_entry_has_independent_capture_and_graph_worker():
    source = (ROOT / "entry.py").read_text(encoding="utf-8")
    assert '"/v1/realtime"' in source
    assert "OrderedRealtimeGraphQueue(" in source
    assert "PcmFrameBuffer(" in source
    assert "RealtimeJsonWriter(" in source
    assert '"response.cancel"' in source


def test_example_has_no_other_omni_runtime_or_hub_download_imports():
    forbidden = ("vllm_omni", "sglang_omni", "huggingface_hub")
    for path in ROOT.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        assert not any(
            name == prefix or name.startswith(prefix + ".")
            for name in imported
            for prefix in forbidden
        ), path


def test_scripts_and_native_webui_contract_are_present():
    for name in ("start.sh", "request.sh", "request.py"):
        path = ROOT / name
        assert path.is_file()
        assert os.access(path, os.X_OK)

    config_path = ROOT / "webui" / "model.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    EntryImpl._validate_webui_models(config["models"], config_path)
    realtime = config["models"][0]["realtime"]
    assert realtime["transport"]["mode"] == "full_duplex"
    assert realtime["transport"]["endpoint"] == "/v1/realtime"
    assert realtime["vad"]["selectable"] is False
    assert realtime["vad"]["stream_continuously"] is True
    capabilities = config["models"][0]["capabilities"]
    assert capabilities["realtime_only"] is True
    assert capabilities["chat"] is False
    assert "request_defaults" not in config["models"][0]
    assert config["models"][0]["constraints"]["attachments"]["audio"]["max"] == 0

    webui = (ROOT.parents[1] / "deploy" / "webui" / "static" / "app.js").read_text(
        encoding="utf-8"
    )
    assert "class NativePcmDuplex" in webui
    assert '$("tab-chat").disabled = !chatSupported' in webui
    assert "input_audio_buffer.append" in webui
    assert "input_audio_buffer.commit" in webui


def test_webui_catalog_marks_personaplex_as_realtime_only():
    service = ServiceDefinition(
        service_id="personaplex-local",
        base_url="http://127.0.0.1:8181",
        source="http://127.0.0.1:8181/webui/config",
        extra={"_entry_managed": True, "_entry_api": "realtime_only"},
    )
    assert _is_realtime_only_service(service)


def test_original_moshiko_checkpoint_does_not_require_voice_bundle(tmp_path):
    # The original model has a fixed voice and starts from one official initial
    # tick; persona text is not a conditioner for this legacy checkpoint.
    (tmp_path / "tokenizer_spm_32k_3.model").touch()
    assert optional_voice_embeddings(str(tmp_path), "NATF2.pt") is None
    ids = prefill_placeholder_ids(
        str(tmp_path), "NATF2.pt", "", prompt_token_ids=[10, 11]
    )
    assert len(ids) == 1
