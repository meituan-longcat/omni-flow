from __future__ import annotations

import asyncio
import ast
import base64
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
import yaml

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderResult,
    AudioReferenceArtifact,
)
from omni_flow.compute_flow.encoder.role import (
    BatchedEncoderRoleBase,
    EncoderBatchMember,
)
from omni_flow.control_flow.sdk.batching import DynamicBatchAdmission
from omni_flow.deploy.webui.catalog.types import ServiceDefinition
from omni_flow.deploy.webui.server import _is_realtime_only_service

from omni_flow.examples.personaplex.role_impl.alignment import code_row
from omni_flow.examples.personaplex.role_impl.model_contract import (
    validate_sample_tensors,
)
from omni_flow.examples.personaplex.role_impl.conditioning import (
    optional_voice_embeddings,
    prefill_placeholder_ids,
)
from omni_flow.examples.personaplex.role_impl.mimi import (
    PersonaPlexMimiDecoderHook,
    PersonaPlexMimiEncoderHook,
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




def test_mimi_user_codes_use_inline_transport_instead_of_mm_copy():
    role = object.__new__(PersonaPlexMimiEncoderRole)
    role.memory_manager = SimpleNamespace(
        get_real_tensor=lambda value: value,
        create_outputs=lambda specs: [] if not specs else pytest.fail("inline codes allocated MM outputs"),
        wrap_output_for_return=lambda value: value,
    )
    member = role._prepare_member({
        "audio": "same-frame.wav", "stream_id": "stream", "frame_sequence_no": 1,
    })
    assert member.cache_key is None
    frame = role._wrap_result(
        SimpleNamespace(),
        AudioReferenceArtifact(
            tensors={"user_codes": torch.arange(8, dtype=torch.int64)},
            kind="personaplex_user_codes",
            token_count=1,
            frame_count=1,
        ),
    )
    assert frame == {"user_codes": list(range(8))}


def test_mimi_admission_awaits_base_without_preparing_stream_state(monkeypatch):
    role = object.__new__(PersonaPlexMimiEncoderRole)
    role._request_stream_lock = threading.RLock()
    role._request_streams = {}
    role.hook = SimpleNamespace(
        prepare_in_admission=PersonaPlexMimiEncoderHook.prepare_in_admission,
        prepare=lambda *_args: pytest.fail("stateful prepare ran at admission"),
    )
    member = EncoderBatchMember("frame.wav", {"stream_id": "stream-a"}, None)
    monkeypatch.setattr(
        BatchedEncoderRoleBase,
        "_prepare_dynamic_batch_async",
        AsyncMock(return_value=DynamicBatchAdmission.enqueue(member)),
    )
    meta = SimpleNamespace(session_id="session", gc_id="request")

    admission = asyncio.run(role._prepare_dynamic_batch("encode", meta, {}))

    assert admission is not None and not admission.completed
    assert admission.input_params is member
    assert role._request_streams[("session", "request")] == "stream-a"



@pytest.mark.parametrize("fails", [False, True])
def test_mimi_batch_preserves_owner_and_cleans_stream_tracking(monkeypatch, fails):
    role = object.__new__(PersonaPlexMimiEncoderRole)
    role._request_stream_lock = threading.RLock()
    role._request_streams = {("session", "request"): "stream"}
    batch = {"dispatch": (SimpleNamespace(session_id="session", gc_id="request"), {})}
    owner = object()
    async def encode(self, received, batch_rid):
        assert received is batch and batch_rid is owner
        if fails:
            raise RuntimeError("compute failed")
        return {"dispatch": {"user_codes": [0] * 8}}
    monkeypatch.setattr(BatchedEncoderRoleBase, "_encode_dynamic_batch", encode)
    if fails:
        with pytest.raises(RuntimeError, match="compute failed"):
            asyncio.run(role._encode_dynamic_batch(batch, owner))
    else:
        assert asyncio.run(role._encode_dynamic_batch(batch, owner))["dispatch"]["user_codes"] == [0] * 8
    assert not role._request_streams


def test_mimi_inline_reference_keeps_ordinary_output_in_pool():
    allocations = []
    role = object.__new__(PersonaPlexMimiEncoderRole)
    role.output_name = "audio_emb"
    role.memory_manager = SimpleNamespace(
        has_local_tmp_pool=lambda device: torch.device(device).type == "cpu",
        create_outputs=lambda specs: [
            allocations.append(spec["param_name"])
            or torch.empty(spec["shape"], dtype=spec["dtype"])
            for spec in specs
        ],
        wrap_output_for_return=lambda value: value,
    )
    result = AudioEncoderResult(
        embedding=torch.ones(2, 3), token_count=2,
        reference_artifact=AudioReferenceArtifact(
            tensors={"user_codes": torch.arange(8, dtype=torch.int64)},
            kind="personaplex_user_codes",
        ),
    )
    meta = SimpleNamespace(session_id="session", gc_id="request")

    frame = role._wrap_result(meta, result)

    assert allocations == ["audio_emb"]
    torch.testing.assert_close(frame["audio_emb"], result.embedding)
    assert frame["user_codes"] == list(range(8))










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
        "sequence_hash_ids": torch.zeros(2, dtype=torch.long),
    }
    validate_sample_tensors(values, batch_size=2, hidden_size=16)
    with pytest.raises(ValueError, match="moshi_user_codes"):
        validate_sample_tensors(
            {**values, "moshi_user_codes": torch.zeros(2, 9)},
            batch_size=2,
            hidden_size=16,
        )


def test_code_rows_returns_only_current_user_codes():
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(
                input_extra_infos={
                    "moshi_current_user_codes": [1] * CODEBOOKS,
                }
            ),
            SimpleNamespace(
                input_extra_infos={
                    "moshi_current_user_codes": [3] * CODEBOOKS,
                }
            ),
        ]
    )

    current = (
        OmniPersonaPlexForCausalLM._code_rows(batch, torch.device("cpu"))
    )

    assert current.tolist() == [[1] * CODEBOOKS, [3] * CODEBOOKS]


def test_personaplex_batches_sessions_without_speculative_schedule_overlap():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    params = config["moshi"]["backend_params"]

    assert params["max_running_requests"] == 16
    assert "max_total_tokens" not in params
    assert params["page_size"] == 128
    assert "history_info_page_count" not in params
    assert params["disable_overlap_schedule"] is True


def test_personaplex_normalizes_environment_expanded_history_page_count():
    assert _positive_config_int("32768", name="history_info_page_count") == 32768
    for invalid in (None, True, 0, -1, "", "1.5", 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            _positive_config_int(invalid, name="history_info_page_count")




def test_personaplex_tmp_pool_uses_four_gib_transfer_boundaries():
    resource = yaml.safe_load((ROOT / "resource.yaml").read_text(encoding="utf-8"))
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]

    assert memory["cpu_capacity_gb"] == 4
    assert "transfer_engine_chunk_size_limit_gb" not in memory


def test_personaplex_kv_capacity_wait_keeps_physical_transfer_deadline():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    resource = yaml.safe_load((ROOT / "resource.yaml").read_text(encoding="utf-8"))
    assert "kv_allocation_timeout" not in config["moshi"]["backend_params"]
    memory = resource["resources"]["resource_groups"][0][
        "memory_manager"
    ]
    assert "offload_timeout_s" not in memory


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
    assert "--event-timing-v2" in run["command"]
    score = next(e for e in run["assertions"]["evaluators"]
                 if e["id"] == "full_duplex_bench_v1_audio_timing")
    assert score["score_field"] == "fdb_v1_audio_timing_score"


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
        "sequence_input_ids": ("int32", 1),
        "sequence_hash_ids": ("int32", 1),
        "input_embs": ("bfloat16", 4096),
    }
    assert cache["request_cache_input_names"] == [
        "sequence_input_ids",
        "input_embs",
    ]
    assert cache["request_cache_output_names"] == [
        "sequence_input_ids",
        "sequence_hash_ids",
    ]
    assert cache["request_cache_server_output_names"] == []
    from omni_flow.data_flow.client.protocol.sequence_schema import next_decode_input_names
    assert "input_embs" not in next_decode_input_names(cache)



def test_personaplex_exports_only_decoder_codes_and_keeps_replay_fields_in_history():
    from omni_flow.examples.personaplex.role_impl.moshi import PersonaPlexMoshiRole
    from omni_flow.data_flow.client.protocol.sequence_schema import next_decode_input_names
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cache = config["moshi"]["backend_params"]["request_cache_config"]
    from omni_flow.compute_flow.llm.llm_backend import register_history_cache_fields
    register_history_cache_fields(cache, "bfloat16", 4096)
    PersonaPlexMoshiRole._configure_request_cache_config(
        None, cache, model_hidden_size=4096, model_dtype="bfloat16")
    assert cache["request_cache_server_output_names"] == ["audio_codes"]
    assert set(next_decode_input_names(cache)) == {
        "moshi_user_codes", "moshi_model_codes"}


def test_graph_is_finite_and_uses_framework_termination():
    source = (ROOT / "graph.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert 'name="duplex_step"' in source
    assert "history_info = GlobalParameters()" not in source
    assert "kv_cache = GlobalParameters()" in source
    assert "wait_outputs_or=" in source
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    generate = next(node for node in calls if isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "moshi" and node.func.attr == "generate")
    config = next(item.value for item in generate.keywords if item.arg == "config")
    assert ast.literal_eval(config) == {"assemble_input": True}
    for removed in ("run_session", "join_step", "finish_flags_or"):
        assert removed not in source


def test_entry_native_route_preserves_explicit_subclass_and_instance_overrides():
    from omni_flow.examples.personaplex.entry import PersonaPlexEntry
    from omni_flow.compute_flow.entry.native_route import RustHttpRoute

    assert isinstance(PersonaPlexEntry._handle_realtime, RustHttpRoute)
    assert PersonaPlexEntry.SERIALIZE_GRAPH_CALLS is True
    assert PersonaPlexEntry.DEFAULT_CANCEL_PRE_CALL is False
    class CustomEntry(PersonaPlexEntry):
        async def _handle_realtime(self, request):
            return request
    instance = object.__new__(CustomEntry)
    assert instance._handle_realtime.__func__ is CustomEntry._handle_realtime
    instance = object.__new__(PersonaPlexEntry)
    callback = lambda request: request
    instance._handle_realtime = callback
    assert instance._handle_realtime is callback


def test_entry_native_route_rejects_graph_override_instead_of_silently_bypassing_it():
    from omni_flow.examples.personaplex.entry import PersonaPlexEntry
    class CustomEntry(PersonaPlexEntry):
        async def graph_call_with_cancel(self, *args, **kwargs):
            raise AssertionError("must not bypass this business override")
    instance = object.__new__(CustomEntry)
    with pytest.raises(TypeError, match="cannot preserve Python override graph_call_with_cancel"):
        instance._handle_realtime


def test_roles_reuse_native_compute_flow_backends():
    resource = (ROOT / "resource.yaml").read_text(encoding="utf-8")
    from omni_flow.compute_flow.llm.llm_backend import SglangBackend
    assert issubclass(PersonaPlexMoshiRole, SglangBackend)
    from omni_flow.compute_flow.decoder.audio_decoder.omni_role import TtsAudioDecoderRole
    from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole
    from omni_flow.examples.personaplex.role_impl.decoder import PersonaPlexMimiDecoderRole
    assert issubclass(PersonaPlexMimiDecoderRole, TtsAudioDecoderRole)
    assert issubclass(PersonaPlexMimiEncoderRole, BatchedAudioEncoderRole)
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
        "SEQUENCE_INPUT_EMBS_KEY",
    ):
        assert field in source


def test_realtime_entry_mounts_explicit_native_policy(monkeypatch):
    from omni_flow.examples.personaplex.entry import PersonaPlexEntry
    entry = object.__new__(PersonaPlexEntry)
    bindings, routes = [], []
    native = SimpleNamespace(require_native_framework=lambda: None)
    def bind(implementation, config, *, graph_names):
        bindings.append((implementation, config, graph_names))
        return native
    entry.bind_rust_implementation = bind
    monkeypatch.setattr(EntryImpl, "mount_webui_http", lambda *args, **kwargs: None)
    server = SimpleNamespace(register_route=lambda *args: routes.append(args))
    entry.mount_webui_http(server)
    entry.mount_webui_http(server)
    assert bindings == [("personaplex.realtime.v1", None, ("duplex_step",))]
    assert routes == [("GET", "/v1/realtime", native)] * 2
    # Real socket tests in test_realtime_backpressure verify heartbeat during
    # active compute, ordered frames, cancellation and physical completion.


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
        extra={"_entry_managed": True, "_entry_api": "openai_realtime"},
    )
    assert _is_realtime_only_service(service)


def test_original_moshiko_checkpoint_does_not_require_voice_bundle(tmp_path):
    # The original model has a fixed voice and starts from one official initial
    # tick; persona text is not a conditioner for this legacy checkpoint.
    (tmp_path / "tokenizer_spm_32k_3.model").touch()
    assert optional_voice_embeddings(str(tmp_path), "NATF2.pt") is None
    ids = prefill_placeholder_ids(
        str(tmp_path), "NATF2.pt", prompt_token_ids=[10, 11]
    )
    assert len(ids) == 1


@pytest.mark.parametrize("batch_size", [1, 3, 8, 16])
def test_depformer_capture_covers_partial_streaming_batches(monkeypatch, batch_size):
    from omni_flow.compute_flow.decoder import DepthTransformerBucket

    captured = []
    model = SimpleNamespace(
        enable_depformer_cuda_graph=True,
        config=SimpleNamespace(hidden_size=4),
        depformer=torch.nn.Linear(4, 4),
        depformer_graph_runner=SimpleNamespace(
            capture=lambda bucket, inputs, forward: captured.append((bucket, inputs))
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    batch = SimpleNamespace(batch_size=batch_size, request_cache_input={"embs": torch.ones(batch_size, 4)})
    OmniPersonaPlexForCausalLM.capture_one_decode(model, batch, None)
    assert captured[0][0] == DepthTransformerBucket("personaplex", "audio", batch_size)
    assert captured[0][1]["hidden"].shape == (batch_size, 1, 4)
    assert captured[0][1]["text_token"].shape == (batch_size,)
    assert not batch.request_cache_input["embs"].any()


def test_depformer_sample_normalizes_native_sampler_dtype_without_changing_output():
    from omni_flow.compute_flow.decoder import DepthTransformerBucket

    batch_size = 3
    parameter = torch.nn.Parameter(torch.zeros(4, 4))
    seen = []

    def depformer(text, hidden):
        assert text.dtype == torch.int64
        return torch.zeros(batch_size, 8, dtype=torch.long)

    def run(bucket, inputs, forward):
        assert bucket == DepthTransformerBucket("personaplex", "audio", batch_size)
        # These are the tensor signatures captured by capture_one_decode.
        assert inputs["text_token"].dtype == torch.int64
        assert inputs["hidden"].dtype == parameter.dtype
        seen.append(inputs["text_token"].clone())
        return forward(inputs)

    model = SimpleNamespace(
        depformer=depformer,
        depformer_graph_runner=SimpleNamespace(run=run),
        _code_rows=lambda batch, device: torch.zeros(batch_size, 8, dtype=torch.long),
        input_embeddings=lambda codes: pytest.fail("sample must only emit codes"),
    )
    for dtype in (torch.int64, torch.int32, torch.int64):
        tokens = torch.arange(batch_size, dtype=dtype)
        result, outputs = OmniPersonaPlexForCausalLM.sample(
            model, SimpleNamespace(), lambda *args: tokens,
            SimpleNamespace(hidden_states=torch.zeros(batch_size, 4)),
        )
        assert "input_embs" not in outputs
        assert result.dtype == dtype
        assert torch.equal(result, tokens)
    assert len(seen) == 3





def test_completed_multiframe_history_replay_does_not_apply_current_frame_patch(monkeypatch):
    from omni_flow.examples.personaplex.role_impl.modeling.personaplex import LlamaForCausalLM
    model = object.__new__(OmniPersonaPlexForCausalLM)
    torch.nn.Module.__init__(model)
    def fail_patch(*args):
        pytest.fail('completed historical rows must not depend on the current frame codes')
    model._code_rows = fail_patch
    monkeypatch.setattr(LlamaForCausalLM, 'forward', lambda self, ids, positions, batch, *, input_embeds: input_embeds)
    stored = torch.arange(24.).reshape(6, 4)
    codes = torch.arange(48).reshape(6, 8)
    codes[0] = -1  # Continuous prompt, followed by five audio positions.
    seen = []
    def embed(stack):
        seen.append(stack.clone())
        return stack.sum(dim=1, keepdim=True).expand(-1, 1, 4).float()
    model.input_embeddings = embed
    batch = SimpleNamespace(request_cache_input={'input_embs': stored,
        'moshi_model_codes': codes, 'moshi_user_codes': codes + 1},
        reqs=[SimpleNamespace(input_extra_infos={'moshi_current_user_codes': [99]*8})])
    result = model.forward(torch.arange(6), torch.arange(6), batch)
    torch.testing.assert_close(result[0], stored[0])
    expected = torch.arange(6) + codes.sum(1) + (codes + 1).sum(1)
    torch.testing.assert_close(result[1:], expected[1:, None].expand(-1, 4).float())
    assert len(seen) == 1


@pytest.mark.parametrize('sample_embedding', [False, True])
def test_history_bootstrap_preserves_declared_model_outputs(sample_embedding):
    from omni_flow.compute_flow.llm.llm_backend import register_history_cache_fields
    from omni_flow.data_flow.client.protocol.sequence_schema import next_decode_input_names
    config = {'request_cache_output_names': ['input_embs'] if sample_embedding else []}
    for _ in range(2):
        register_history_cache_fields(config, 'bfloat16', 16)
    assert config['request_cache_output_names'].count('sequence_input_ids') == 1
    assert config['request_cache_output_names'].count('sequence_hash_ids') == 1
    assert ('input_embs' in next_decode_input_names(config)) is sample_embedding
    assert len(config['request_cache_name_dtype_dim']) == 3
