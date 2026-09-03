import contextlib
import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from omni_flow.compute_flow.llm.tts.test_support import (
    complete_tts_request_cache_config,
)
from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.compute_flow.encoder.output import declared_output_device
from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderBatch
from omni_flow.control_flow.graph.compiler import compile_graph
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.examples.qwen3_omni.role_impl.bridge import (
    BRIDGE_FIELDS,
    normalize_bridge_frame,
)
from omni_flow.examples.qwen3_omni.role_impl.encoders import (
    DEEPSTACK_EMBEDS_KEY,
    IMAGE_GRID_THW_KEY,
    Qwen3OmniAudioEncoderHook,
    Qwen3OmniVisionEncoderHook,
    _PreparedVisual,
)
from omni_flow.examples.qwen3_omni.role_impl.request import normalize_chat_request
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    TALKER_CODEC_TOKEN_IDS_KEY,
    TALKER_INPUT_MODE_KEY,
    TALKER_MROPE_POSITIONS_KEY,
    TALKER_THINKER_HIDDEN_KEY,
    TALKER_THINKER_TOKEN_IDS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.talker import Qwen3OmniTalkerRole
from omni_flow.examples.qwen3_omni.role_impl.thinker import Qwen3OmniThinkerRole
from sglang.srt.managers.scheduler_output_processor_mixin import (
    _collect_compact_prefill_hidden_state,
    _use_compact_hidden_state_transport,
)


def _frame(**updates):
    value = {
        "talker_prompt_ids": torch.tensor([1, 2, 3]),
        "talker_prompt_hidden_states": torch.zeros(3, 4),
        "talker_prompt_mrope_positions": torch.arange(9).reshape(3, 3),
        "talker_input_ids": torch.tensor([4, 5]),
        "bridge_sequence_no": 0,
        "bridge_is_final": False,
        "bridge_generation_id": "generation-1",
        "talker_max_new_tokens": 64,
        "talker_sampling_params": '{"temperature": 0.9}',
        "talker_input_extra_infos": '{"voice": "Ethan"}',
    }
    value.update(updates)
    if int(value["bridge_sequence_no"]) > 0:
        for name in (
            "talker_prompt_ids",
            "talker_prompt_hidden_states",
            "talker_prompt_mrope_positions",
        ):
            if name not in updates:
                value[name] = None
    return value


def test_expanded_bridge_is_complete_and_row_aligned():
    normalized = normalize_bridge_frame(_frame())
    assert set(BRIDGE_FIELDS).issubset(normalized)
    assert normalized["bridge_row_count"] == 2
    assert normalized["talker_sampling_params"] == {"temperature": 0.9}


def test_bridge_rejects_prompt_hidden_state_mismatch():
    with pytest.raises(ValueError, match="prompt_hidden_states"):
        normalize_bridge_frame(
            _frame(talker_prompt_hidden_states=torch.zeros(2, 4))
        )


def test_bridge_accepts_empty_terminal_delta():
    normalized = normalize_bridge_frame(
        _frame(
            talker_input_ids=None,
            bridge_is_final=True,
            bridge_sequence_no=3,
        )
    )
    assert normalized["bridge_row_count"] == 0


def test_bridge_rejects_repeated_prompt_on_delta():
    with pytest.raises(ValueError, match="must not repeat prompt tensors"):
        normalize_bridge_frame(
            _frame(bridge_sequence_no=1, talker_prompt_ids=torch.tensor([1]))
        )


def test_openai_request_normalization_controls_output_branches():
    request = normalize_chat_request(
        {
            "messages": [{"role": "user", "content": "hello"}],
            "modalities": ["text"],
            "max_tokens": 17,
            "temperature": 0.2,
        }
    )
    assert request["sampling_params"]["max_new_tokens"] == 17
    assert request["input_extra_infos"]["text_enabled"] is True
    assert request["input_extra_infos"]["audio_enabled"] is False


def test_openai_voice_is_forwarded_to_sglang_speaker_resolver():
    request = normalize_chat_request(
        {
            "messages": [{"role": "user", "content": "hello"}],
            "voice": "Ethan",
        }
    )
    assert request["input_extra_infos"]["voice"] == "Ethan"
    assert request["input_extra_infos"]["speaker"] == "Ethan"


def test_audio_thinker_uses_compact_hidden_state_ipc_transport():
    role = object.__new__(Qwen3OmniThinkerRole)
    prepared = role._prepare_generate_input_params(
        input_params={
            "input_extra_infos": json.dumps(
                {"audio_enabled": True, "text_enabled": True}
            )
        }
    )
    extra = json.loads(prepared["input_extra_infos"])
    assert extra["_omni_compact_hidden_state_transport"] is True
    assert _use_compact_hidden_state_transport(
        SimpleNamespace(input_extra_infos=extra)
    )


def test_text_only_thinker_retains_native_hidden_state_transport():
    role = object.__new__(Qwen3OmniThinkerRole)
    prepared = role._prepare_generate_input_params(
        input_params={
            "input_extra_infos": json.dumps({"audio_enabled": False})
        }
    )
    extra = json.loads(prepared["input_extra_infos"])
    assert "_omni_compact_hidden_state_transport" not in extra
    assert not _use_compact_hidden_state_transport(
        SimpleNamespace(input_extra_infos=extra)
    )


def _hidden_req(*, extend_input_len, compact, return_hidden_states=True):
    return SimpleNamespace(
        extend_input_len=extend_input_len,
        hidden_states=[],
        return_hidden_states=return_hidden_states,
        input_extra_infos={
            "_omni_compact_hidden_state_transport": compact,
        },
    )


def test_compact_prefill_hidden_states_accumulate_across_chunk_boundary():
    # Overlap scheduling mutates the shared Req to the next 271-token chunk
    # before the previous 16384-token result is processed.  The immutable
    # per-result snapshot must win over this live value.
    prompt = _hidden_req(extend_input_len=271, compact=True)
    terminal = _hidden_req(extend_input_len=3, compact=True)
    after = _hidden_req(extend_input_len=2, compact=True)
    first_prompt_chunk = torch.arange(16384, dtype=torch.float32).unsqueeze(1)
    first_batch = torch.cat(
        [
            torch.full((3, 1), -1),
            first_prompt_chunk,
            torch.full((2, 1), -2),
        ]
    )

    offset = 0
    for req, extend_input_len, should_collect in zip(
        (terminal, prompt, after),
        (3, 16384, 2),
        (False, True, True),
    ):
        offset = _collect_compact_prefill_hidden_state(
            req,
            first_batch,
            offset,
            extend_input_len,
            should_collect=should_collect,
        )

    assert offset == first_batch.shape[0]
    assert terminal.hidden_states == []
    torch.testing.assert_close(prompt.hidden_states[0], first_prompt_chunk)
    torch.testing.assert_close(after.hidden_states[0], first_batch[-2:])
    with pytest.raises(RuntimeError, match="immutable.*snapshot"):
        _collect_compact_prefill_hidden_state(prompt, first_batch, 0, None)

    prompt.extend_input_len = 271
    second_before = _hidden_req(
        extend_input_len=5,
        compact=False,
        return_hidden_states=False,
    )
    final_prompt_chunk = torch.arange(
        16384, 16655, dtype=torch.float32
    ).unsqueeze(1)
    second_batch = torch.cat([torch.full((5, 1), -3), final_prompt_chunk])

    offset = 0
    for req, extend_input_len in zip((second_before, prompt), (5, 271)):
        offset = _collect_compact_prefill_hidden_state(
            req, second_batch, offset, extend_input_len
        )

    assert offset == second_batch.shape[0]
    complete_prompt = torch.cat(prompt.hidden_states)
    assert complete_prompt.shape == (16655, 1)
    torch.testing.assert_close(
        complete_prompt[:, 0], torch.arange(16655, dtype=torch.float32)
    )

    class PromptMemory:
        @staticmethod
        def create_output(name, req_id, session_id, shape, dtype, device):
            del name, req_id, session_id
            return torch.empty(shape, dtype=dtype, device=device)

    role = object.__new__(Qwen3OmniThinkerRole)
    role.memory_manager = PromptMemory()
    role._has_bridge_history = False
    role._bridge_prompt_hidden = {}
    frame = role._augment_generation_frame(
        {"finish": False},
        engine_output={"meta_info": {"hidden_states": prompt.hidden_states}},
        input_params={
            "joined_input_ids": torch.arange(16655),
            "input_extra_infos": json.dumps({"audio_enabled": True}),
        },
        plan=SimpleNamespace(engine_prefix_len=0),
        rid="chunked-request",
        session_id="session",
    )
    assert frame["talker_accept_hidden_states"].shape == (16655, 1)


def test_entry_stream_audio_declares_the_webui_pcm_contract():
    entry = Path(__file__).parents[1] / "entry.py"
    source = entry.read_text(encoding="utf-8")
    assert '"mime_type": "audio/pcm"' in source
    assert '"format": "pcm_s16le"' in source
    assert '"channels": 1' in source
    assert '"bit_depth": 16' in source


def test_entry_does_not_manage_model_session_cache_lifecycle():
    entry = Path(__file__).parents[1] / "entry.py"
    source = entry.read_text(encoding="utf-8")
    assert "GRAPH_HTTP_SESSION_PAGE_NAMES" not in source
    assert "release_global_cache" not in source


def test_bridge_derives_phase_instead_of_transmitting_it():
    assert normalize_bridge_frame(_frame())["bridge_phase"] == "init"
    assert normalize_bridge_frame(
        _frame(bridge_sequence_no=2)
    )["bridge_phase"] == "delta"
    assert normalize_bridge_frame(
        _frame(bridge_sequence_no=3, bridge_is_final=True)
    )["bridge_phase"] == "final"


def test_talker_generate_accumulates_streamed_thinker_tokens():
    role = object.__new__(Qwen3OmniTalkerRole)
    role._accumulators = {}
    role.root_config = SimpleNamespace(im_end_token_id=99)
    first = role._accumulate(
        normalize_bridge_frame(_frame(talker_input_ids=torch.tensor([4])))
    )
    final = role._accumulate(
        normalize_bridge_frame(
            _frame(
                talker_input_ids=torch.tensor([5]),
                bridge_sequence_no=1,
                bridge_is_final=True,
            )
        )
    )
    assert first is final
    assert torch.cat(final.token_parts).tolist() == [4, 5]


def test_talker_retains_only_the_fixed_prefix_after_segment_generation_starts():
    role = object.__new__(Qwen3OmniTalkerRole)
    role._accumulators = {}
    role.root_config = SimpleNamespace(im_end_token_id=99)
    state = role._accumulate(
        normalize_bridge_frame(_frame(talker_input_ids=torch.tensor([4])))
    )
    state.started = True

    role._accumulate(
        normalize_bridge_frame(
            _frame(
                talker_input_ids=torch.tensor([5, 6]),
                bridge_sequence_no=1,
            )
        )
    )

    assert len(state.token_parts) == 1
    assert state.token_parts[0].tolist() == [4]
    assert state.text_token_count == 3


def test_thinker_emits_init_and_final_delta_before_text_eos(monkeypatch):
    async def base_generate(self, meta, input_params):
        del self, meta, input_params
        yield {
            "output_text": "hello",
            "output_tokens": torch.tensor([10, 11]),
            "step": 2,
            "finish": False,
            "talker_accept_hidden_states": torch.zeros(3, 4),
        }
        yield {
            "output_text": "!",
            "output_tokens": torch.tensor([12]),
            "step": 3,
            "finish": True,
            "talker_accept_hidden_states": torch.zeros(3, 4),
        }

    monkeypatch.setattr(SglangBackend, "generate", base_generate)

    class Memory:
        get_real_tensor = staticmethod(lambda value: value)
        wrap_output_for_return = staticmethod(lambda value: value)

    role = object.__new__(Qwen3OmniThinkerRole)
    role.memory_manager = Memory()
    role._talker_bridge_streaming_enabled = True
    role._talker_bridge_chunk_tokens = 2
    role._bridge_prompt_hidden = {}
    meta = RequestMeta(session_id="session", gc_id="request")
    inputs = {
        "joined_input_ids": torch.tensor([1, 2, 3]),
        "qwen3_omni_mrope_positions": torch.arange(9).reshape(3, 3),
        "input_extra_infos": json.dumps(
            {"audio_enabled": True, "generation_id": "generation-1"}
        ),
    }

    async def collect():
        return [frame async for frame in role.generate(meta, inputs)]

    outputs = asyncio.run(collect())
    assert outputs[0]["bridge_sequence_no"] == 0
    assert outputs[0]["bridge_is_final"] is False
    assert outputs[0]["talker_input_ids"].tolist() == [10, 11]
    assert outputs[0]["talker_prompt_ids"].tolist() == [1, 2, 3]
    assert outputs[1]["bridge_sequence_no"] == 1
    assert outputs[1]["bridge_is_final"] is True
    assert "bridge_completion_generation_id" not in outputs[1]
    assert outputs[1]["talker_input_ids"].tolist() == [12]
    assert outputs[1]["talker_prompt_ids"] is None
    assert outputs[1]["talker_prompt_hidden_states"] is None


def test_thinker_splits_oversized_backend_delta_into_fixed_bridge_chunks(
    monkeypatch,
):
    async def base_generate(self, meta, input_params):
        del self, meta, input_params
        yield {
            "output_text": "hello",
            "output_tokens": torch.tensor([10, 11, 12, 13, 14]),
            "step": 5,
            "finish": True,
            "talker_accept_hidden_states": torch.zeros(6, 4),
        }

    monkeypatch.setattr(SglangBackend, "generate", base_generate)

    class Memory:
        get_real_tensor = staticmethod(lambda value: value)
        wrap_output_for_return = staticmethod(lambda value: value)

    role = object.__new__(Qwen3OmniThinkerRole)
    role.memory_manager = Memory()
    role._talker_bridge_streaming_enabled = True
    role._talker_bridge_chunk_tokens = 2
    role._bridge_prompt_hidden = {}
    meta = RequestMeta(session_id="session", gc_id="request")
    inputs = {
        "joined_input_ids": torch.tensor([1, 2, 3]),
        "qwen3_omni_mrope_positions": torch.arange(9).reshape(3, 3),
        "input_extra_infos": json.dumps(
            {"audio_enabled": True, "generation_id": "generation-1"}
        ),
    }

    async def collect():
        return [frame async for frame in role.generate(meta, inputs)]

    outputs = asyncio.run(collect())
    assert [frame["talker_input_ids"].tolist() for frame in outputs] == [
        [10, 11],
        [12, 13],
        [14],
    ]
    assert [frame["bridge_sequence_no"] for frame in outputs] == [0, 1, 2]
    assert [frame["bridge_is_final"] for frame in outputs] == [False, False, True]
    assert outputs[0]["output_text"] == "hello"
    assert "output_text" not in outputs[1]
    assert outputs[0]["talker_prompt_ids"].tolist() == [1, 2, 3]
    assert outputs[1]["talker_prompt_ids"] is None


def test_talker_bridge_cpu_tensor_owns_compact_storage():
    backing = torch.arange(4096, dtype=torch.float32)
    narrow = backing[:8]

    compact = Qwen3OmniTalkerRole._cpu_tensor(narrow)

    torch.testing.assert_close(compact, narrow)
    assert compact.is_contiguous()
    assert compact.data_ptr() != narrow.data_ptr()
    assert compact.untyped_storage().nbytes() == compact.nbytes
    assert narrow.untyped_storage().nbytes() > narrow.nbytes


def test_talker_interrupt_discards_segment_state_before_engine_abort(monkeypatch):
    role = object.__new__(Qwen3OmniTalkerRole)
    role._generation_by_request = {"request-1": "generation-1"}
    role._accumulators = {"generation-1": object()}
    calls = []
    monkeypatch.setattr(
        SglangBackend,
        "cancel_generate",
        lambda self, session_id, rid: calls.append(
            ("abort", session_id, rid)
        ),
    )

    Qwen3OmniTalkerRole.cancel_generate(role, "session-1", "request-1")

    assert calls == [("abort", "session-1", "request-1")]
    assert role._generation_by_request == {}
    assert role._accumulators == {}


def test_talker_interrupt_cleans_logical_stream_between_activations(monkeypatch):
    async def no_active_forward(
        self, request, interface, *, cancel_id, reason
    ):
        del self, request, interface, cancel_id, reason
        return ()

    monkeypatch.setattr(
        TtsSglangBackend,
        "_invoke_active_interface_hook",
        no_active_forward,
    )
    role = object.__new__(Qwen3OmniTalkerRole)
    role._generation_by_request = {"request-1": "generation-1"}
    calls = []
    role.cancel_generate = lambda session_id, gc_id: calls.append(
        (session_id, gc_id)
    )
    request = RequestMeta(
        session_id="session-1", gc_id="request-1"
    ).request_key

    result = asyncio.run(
        role._invoke_active_interface_hook(
            request,
            "generate",
            cancel_id="cancel-1",
            reason="barge_in",
        )
    )

    assert result == ("request-1",)
    assert calls == [("session-1", "request-1")]


def test_talker_codec_chunk_exposes_text_feedback_checkpoint():
    role = object.__new__(Qwen3OmniTalkerRole)
    metadata = role.codec_frame_metadata(
        {"input_extra_infos": '{"trailing_text_ids":[1,2,3,4]}'},
        SimpleNamespace(),
        sequence_no=1,
        is_final=False,
        frame_count=2,
        generated_frame_count=3,
    )

    assert metadata == {
        "alignment_kind": "qwen_talker_text_feedback_v1",
        "codec_frame_start": 1,
        "codec_frame_end": 3,
        "text_token_end": 3,
        "text_token_count": 4,
    }


def test_graph_declares_model_owned_prefix_namespaces_and_explicit_bridge():
    graph = Path(__file__).parents[1] / "graph.py"
    source = graph.read_text(encoding="utf-8")
    for owner in ("thinker", "talker"):
        assert (
            f'{owner}_history_info = GlobalParameters(equivalent="history_info")'
            in source
        )
        assert (
            f"{owner}_kv_cache = GlobalParameters(\n"
            '    equivalent="kv_cache", recomputable=True,'
        ) in source
    assert (
        'thinker_bridge_history = GlobalParameters(equivalent="bridge_history")'
        in source
    )
    assert "history_info = GlobalParameters()" not in source
    assert "kv_cache = GlobalParameters()" not in source
    assert "session_id_suffix" not in source
    assert "context(" not in source
    assert "TalkerBridge" not in source
    for removed in (
        "thinker_embeddings",
        "thinker_hidden_states",
        "tts_bos_embedding",
        "tts_eos_embedding",
        "tts_pad_embedding",
    ):
        assert removed not in source
    for field in BRIDGE_FIELDS:
        assert field in source
    assert "finish_flags_or=" not in source
    assert "thinker_finish" not in source
    assert "audio_disabled_finish" not in source
    assert "decoder_finish" in source
    assert "decoder_done" not in source
    assert 'output_name_map={"decoder_metadata": "codec_decoder_metadata"}' in source
    assert "wait_outputs_or=" in source
    assert "audio_disabled_done" not in source


def test_thinker_llm_uses_only_pure_text_sglang_classes():
    model = Path(__file__).parents[1] / "role_impl" / "modeling" / "thinker.py"
    source = model.read_text(encoding="utf-8")
    assert "from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM" in source
    assert "from sglang.srt.models.qwen3_vl_moe import Qwen3MoeLLMModel" in source
    assert "MultimodalEmbeddingOverlayMixin, Qwen3MoeForCausalLM" in source
    assert "Qwen3OmniMoeForConditionalGeneration" not in source
    assert "Qwen3OmniMoeThinkerForConditionalGeneration" not in source


def test_thinker_role_directly_reuses_compute_flow_sglang_backend():
    role = Path(__file__).parents[1] / "role_impl" / "thinker.py"
    source = role.read_text(encoding="utf-8")
    assert "from omni_flow.compute_flow.llm.sglang_backend import SglangBackend" in source
    assert "class Qwen3OmniThinkerRole(SglangBackend):" in source
    assert "omni_flow.examples.qwen3_vl" not in source


def test_thinker_and_talker_are_distinct_autoregressive_models():
    role_dir = Path(__file__).parents[1] / "role_impl"
    thinker_role = (role_dir / "thinker.py").read_text(encoding="utf-8")
    thinker_model = (role_dir / "modeling" / "thinker.py").read_text(
        encoding="utf-8"
    )
    talker_role = (role_dir / "talker.py").read_text(encoding="utf-8")
    talker_model = (role_dir / "modeling" / "talker.py").read_text(
        encoding="utf-8"
    )

    assert "class Qwen3OmniThinkerRole(SglangBackend):" in thinker_role
    assert "Qwen3MoeForCausalLM" in thinker_model
    assert "class Qwen3OmniTalkerRole(TtsSglangBackend):" in talker_role
    assert "class OmniQwen3OmniTalkerForCausalLM(Qwen3MoeForCausalLM):" in talker_model
    assert 'checkpoint_name.startswith("talker.")' in talker_model
    assert "DynamicCache" not in talker_role


def test_visual_recompute_fields_are_persisted_in_request_cache():
    role = Path(__file__).parents[1] / "role_impl" / "thinker.py"
    model = Path(__file__).parents[1] / "role_impl" / "modeling" / "thinker.py"
    role_source = role.read_text(encoding="utf-8")
    model_source = model.read_text(encoding="utf-8")
    assert "add_param(DEEPSTACK_EMBEDS_KEY" in role_source
    assert '"history_input_embs"' in role_source
    assert "DEEPSTACK_EMBEDS_KEY, kwargs.get" in model_source
    assert "merge_request_cache_embeddings(native, forward_batch)" in model_source


def test_deepstack_join_fills_visual_ranges_and_leaves_audio_zero():
    class Memory:
        @staticmethod
        def create_output(name, req_id, session_id, shape, dtype, device):
            del name, req_id, session_id, device
            return torch.empty(shape, dtype=dtype)

    role = object.__new__(Qwen3OmniThinkerRole)
    role.memory_manager = Memory()
    role.model_config = {
        "thinker_config": {
            "image_token_id": 10,
            "video_token_id": 11,
            "vision_config": {},
        }
    }
    role.all_cache_info = [("input_deepstack_embeds", torch.float32, 6)]
    role._has_history_info = False
    deep = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    result = role._build_join_aux_inputs(
        input_params={"input_deepstack_embeds": deep},
        final_ids=[10, 10, 12],
        final_ranges=[(0, 2), (2, 3)],
        req_id="rid",
        session_id="session",
    )
    dense = result["input_deepstack_embeds"]
    assert torch.equal(dense[:2], deep)
    assert torch.equal(dense[2], torch.zeros(6))


def test_mixed_image_video_join_keeps_both_deepstacks_in_prompt_order(
    monkeypatch,
):
    from sglang.srt.layers.rotary_embedding import MRotaryEmbedding

    class Memory:
        get_real_tensor = staticmethod(lambda value: value)
        wrap_output_for_return = staticmethod(lambda value: value)

        @staticmethod
        def create_output(name, req_id, session_id, shape, dtype, device):
            del name, req_id, session_id
            return torch.empty(shape, dtype=dtype, device=device)

    def fake_rope_index(**kwargs):
        token_count = int(kwargs["input_ids"].shape[-1])
        positions = torch.arange(token_count, dtype=torch.long).view(1, 1, -1)
        return positions.expand(3, 1, -1).contiguous(), torch.zeros(1)

    monkeypatch.setattr(
        MRotaryEmbedding,
        "get_rope_index",
        staticmethod(fake_rope_index),
    )

    role = object.__new__(Qwen3OmniThinkerRole)
    role.memory_manager = Memory()
    role.model_config = {
        "thinker_config": {
            "image_token_id": 10,
            "video_token_id": 11,
            "vision_start_token_id": 12,
            "audio_token_id": 13,
            "audio_start_token_id": 14,
            "vision_config": {
                "spatial_merge_size": 2,
                "tokens_per_second": 2,
            },
        }
    }
    role.all_cache_info = [("input_deepstack_embeds", torch.float32, 6)]
    role._has_history_info = False

    image_emb = torch.full((3, 4), 1.0)
    video_emb = torch.full((2, 4), 2.0)
    image_deep = torch.full((3, 6), 101.0)
    video_deep = torch.full((2, 6), 202.0)
    # Runtime facet order follows graph wiring (video, image, audio), whereas
    # the template places image, audio, video. This is the real4 failure shape.
    grouped = [
        {
            "visual_emb": video_emb,
            "input_deepstack_embeds": video_deep,
            "video_grid_thw": torch.tensor([[1, 2, 4]]),
            "second_per_grid_ts": torch.tensor([1.0]),
            "modality_offset": 5,
            "modality_source_length": 1,
            "pad_token_id": 11,
            "hash_id": 211,
        },
        {
            "visual_emb": image_emb,
            "input_deepstack_embeds": image_deep,
            "image_grid_thw": torch.tensor([[1, 3, 4]]),
            "modality_offset": 1,
            "modality_source_length": 1,
            "pad_token_id": 10,
            "hash_id": 110,
        },
        {
            "audio_emb": torch.full((2, 4), 3.0),
            "audio_feature_lengths": torch.tensor([4]),
            "modality_offset": 3,
            "modality_source_length": 1,
            "pad_token_id": 13,
            "hash_id": 313,
        },
        {
            "full_text_ids": [50, 10, 51, 13, 52, 11, 53],
            "modality_count": 3,
            "max_new_tokens": 0,
        },
    ]

    output = list(
        role.join_input(
            RequestMeta(session_id="session", gc_id="request"),
            grouped,
        )
    )[0]

    assert output["joined_input_ids"].tolist() == [
        50,
        10,
        10,
        10,
        51,
        13,
        13,
        52,
        11,
        11,
        53,
    ]
    deep = output["input_deepstack_embeds"]
    torch.testing.assert_close(deep[1:4], image_deep)
    torch.testing.assert_close(deep[8:10], video_deep)
    assert torch.count_nonzero(deep[[0, 4, 5, 6, 7, 10]]) == 0


def test_thinker_reads_only_its_mrope_history_subfield():
    role = Path(__file__).parents[1] / "role_impl" / "thinker.py"
    source = role.read_text(encoding="utf-8")
    assert "sub_names_list=[[MROPE_POSITIONS_KEY]]" in source
    assert "tensor_buffer={MROPE_POSITIONS_KEY" not in source


def test_talker_uses_global_paged_kv_and_preserves_recompute_inputs():
    role = Path(__file__).parents[1] / "role_impl" / "talker.py"
    model = Path(__file__).parents[1] / "role_impl" / "modeling" / "talker.py"
    role_source = role.read_text(encoding="utf-8")
    model_source = model.read_text(encoding="utf-8")
    assert "class Qwen3OmniTalkerRole(TtsSglangBackend):" in role_source
    assert "self._wrap_local_join_inputs(" in role_source
    assert "super().join_input(meta, wrapped_join_inputs)" in role_source
    assert '"request_step": 0' in role_source
    assert '"modality_source_length": [row_count]' in role_source
    assert '"modality_count": 1' in role_source
    assert "HISTORY_INPUT_EMBS_KEY: feedback" in model_source
    assert "TALKER_MROPE_POSITIONS_KEY: next_positions" in model_source
    assert "Do not clear history_input_embs" in model_source


def test_graph_forwards_join_owned_kv_prefix_to_thinker_generate():
    source = (Path(__file__).parents[1] / "graph.py").read_text(encoding="utf-8")
    join_outputs = source.split(") = thinker.join_input(", 1)[0]
    assert "kv_prefix_len," in join_outputs
    generate_inputs = source.split(") = thinker.generate(", 1)[1].split(
        "input_name_map=", 1
    )[0]
    assert generate_inputs.count("kv_prefix_len,") == 2


def test_talker_packed_bridge_keeps_one_segment_with_per_row_identity():
    class Memory:
        get_real_tensor = staticmethod(lambda value: value)
        wrap_output_for_return = staticmethod(lambda value: value)

        @staticmethod
        def create_output(name, req_id, session_id, shape, dtype, device):
            del name, req_id, session_id
            return torch.empty(shape, dtype=dtype, device=device)

    role = object.__new__(Qwen3OmniTalkerRole)
    role.memory_manager = Memory()
    role.compute_device = "cpu"
    role._has_history_info = False
    role._thinker_hidden_size = 2
    embeddings = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    positions = torch.arange(9, dtype=torch.int64).reshape(3, 3)

    output = list(
        role.join_input(
            RequestMeta(session_id="session", gc_id="request"),
            {
                "full_text_ids": [7, 7, 7],
                "modality_emb": embeddings,
                "modality_offset": [0],
                "modality_source_length": [3],
                "pad_token_id": torch.tensor([7, 7, 7]),
                "hash_id": torch.tensor([101, 102, 103]),
                "modality_count": 1,
                    "qwen3_omni_talker_mrope_positions": positions,
                    TALKER_THINKER_TOKEN_IDS_KEY: torch.tensor([1, 2, 3]),
                    TALKER_THINKER_HIDDEN_KEY: torch.zeros(3, 2),
                    TALKER_CODEC_TOKEN_IDS_KEY: torch.zeros(3),
                    TALKER_INPUT_MODE_KEY: torch.zeros(3),
                "max_new_tokens": 0,
            },
        )
    )[0]

    assert output["joined_input_ids"].tolist() == [7, 7, 7]
    assert output["joined_hash_ids"].tolist() == [101, 102, 103]
    torch.testing.assert_close(output["joined_emb"], embeddings)
    torch.testing.assert_close(
        output["qwen3_omni_talker_mrope_positions"], positions
    )


def test_talker_runtime_enables_interleaved_mrope_and_drops_thinker_eos():
    root = Path(__file__).parents[1]
    config = (root / "config.yaml").read_text(encoding="utf-8")
    text_config = (root / "role_impl" / "talker_text_config.json").read_text(
        encoding="utf-8"
    )
    role = (root / "role_impl" / "talker.py").read_text(encoding="utf-8")
    assert "mrope_interleaved: true" in config
    assert '"mrope_interleaved": true' in text_config
    model = (root / "role_impl/modeling/talker.py").read_text()
    assert 'rope_scaling["mrope_interleaved"]' in model
    assert 'rope_scaling.get("interleaved", False)' in model
    assert "class _TalkerSparseMoeBlock(Qwen3MoeSparseMoeBlock)" in model
    assert "self.shared_expert_gate" in model
    assert "layer.mlp = _TalkerSparseMoeBlock(" in model
    assert "def _feedback_generation_steps(" in model
    assert "_omni_qwen3_omni_next_generation_step" in model
    assert "generated_ids = generated_ids[:-1]" in role
    assert "self.root_config.im_end_token_id" in role
    assert '"full_text_ids": [logical_pad_id] * row_count' in role
    assert '"pad_token_id": logical_ids' in role


def test_talker_request_cache_yaml_is_self_contained():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    expected = complete_tts_request_cache_config(
        hidden_size=1024, audio_code_width=16
    )
    expected["request_cache_name_dtype_dim"].append(
        "qwen3_omni_talker_mrope_positions,int64,3"
    )
    expected["request_cache_name_dtype_dim"].extend(
        [
            "qwen3_omni_talker_thinker_token_ids,int32,1",
            "qwen3_omni_talker_thinker_hidden,bfloat16,2048",
            "qwen3_omni_talker_codec_token_ids,int32,1",
            "qwen3_omni_talker_input_mode,int32,1",
        ]
    )
    expected["request_cache_input_names"].append(
        "qwen3_omni_talker_mrope_positions"
    )
    expected["request_cache_input_names"].extend(
        [
            "qwen3_omni_talker_thinker_token_ids",
            "qwen3_omni_talker_thinker_hidden",
            "qwen3_omni_talker_codec_token_ids",
            "qwen3_omni_talker_input_mode",
        ]
    )
    expected["request_cache_output_names"].append(
        "qwen3_omni_talker_mrope_positions"
    )
    expected["request_cache_output_names"].extend(
        [
            "qwen3_omni_talker_thinker_token_ids",
            "qwen3_omni_talker_input_mode",
        ]
    )
    expected["request_cache_input_defaults"] = {
        "qwen3_omni_talker_input_mode": 3
    }

    assert config["talker"]["backend_params"]["request_cache_config"] == expected


def test_talker_schema_does_not_hide_missing_authored_mrope():
    role = object.__new__(Qwen3OmniTalkerRole)
    role.history_input_ids_key = "history_input_ids"
    role.history_input_hash_ids_key = "history_input_hash_ids"
    role.history_input_embs_key = "history_input_embs"
    role.audio_code_width = 16
    role._thinker_hidden_size = 2048
    role.server_args = SimpleNamespace(
        json_model_override_args={"hidden_size": 1024}
    )
    runtime_config = complete_tts_request_cache_config(
        hidden_size=1024, audio_code_width=16
    )
    runtime_config["request_cache_name_dtype_dim"].append(
        "qwen3_omni_talker_mrope_positions,int64,3"
    )
    runtime_config["request_cache_input_names"].append(
        "qwen3_omni_talker_mrope_positions"
    )
    runtime_config["request_cache_output_names"].append(
        "qwen3_omni_talker_mrope_positions"
    )
    role._authored_tts_request_cache_config = complete_tts_request_cache_config(
        hidden_size=1024, audio_code_width=16
    )

    with pytest.raises(ValueError, match="qwen3_omni_talker_mrope_positions"):
        role._configure_request_cache_config(
            runtime_config,
            model_hidden_size=1024,
            model_dtype="bfloat16",
        )


def test_audio_compile_dispatches_variable_packed_layouts_to_eager():
    calls = []

    def eager(hidden_states, sequence_lengths):
        calls.append(("eager", tuple(sequence_lengths)))
        return hidden_states + 1

    def compiled(hidden_states, sequence_lengths):
        calls.append(("compiled", tuple(sequence_lengths)))
        return hidden_states + 2

    forward = Qwen3OmniAudioEncoderHook._shape_dispatched_packed_transformer(
        eager,
        compiled,
        expected_shape=(13, 4),
        expected_lengths=(13,),
    )

    exact = forward(torch.zeros(13, 4), (13,))
    variable = forward(torch.zeros(26, 4), (13, 13))

    assert calls == [("compiled", (13,)), ("eager", (13, 13))]
    assert torch.all(exact == 2)
    assert torch.all(variable == 1)


def test_audio_decoder_orphan_state_cleanup_is_bounded():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    backend = config["audio_decoder"]["backend_params"]

    assert backend["state_ttl_seconds"] == 60.0
    assert backend["state_sweep_interval_seconds"] == 1.0


def test_graph_parses_and_compiles():
    graph = Path(__file__).parents[1] / "graph.py"
    with contextlib.redirect_stdout(io.StringIO()):
        parser = GraphParser(str(graph), cur_role=None)
        parsed = parser.structured_graph
    compiled = compile_graph(parsed)
    assert compiled is not None
    assert set(parsed.roles) == {
        "audio_decoder",
        "audio_encoder",
        "entry",
        "talker",
        "thinker",
        "vision_encoder",
    }
    scopes = {
        tuple(sorted(roles)): set(names)
        for names, roles in parser.get_reachable_global_param_groups(
            "entry", "chat"
        )
    }
    assert scopes[("thinker",)] == {
        "thinker_history_info",
        "thinker_kv_cache",
        "thinker_bridge_history",
    }
    assert scopes[("talker",)] == {
        "talker_history_info",
        "talker_kv_cache",
    }

    thinker_bindings = {
        gp.params.equivalent: gp.name
        for node in parsed.interface_nodes.values()
        if node.role == "thinker"
        for gp in node.global_parameters
    }
    talker_bindings = {
        gp.params.equivalent: gp.name
        for node in parsed.interface_nodes.values()
        if node.role == "talker"
        for gp in node.global_parameters
    }
    assert thinker_bindings == {
        "history_info": "thinker_history_info",
        "kv_cache": "thinker_kv_cache",
        "bridge_history": "thinker_bridge_history",
    }
    assert talker_bindings == {
        "history_info": "talker_history_info",
        "kv_cache": "talker_kv_cache",
    }
    assert set(thinker_bindings.values()).isdisjoint(talker_bindings.values())


def test_host_history_registration_uses_the_qualified_mr_size():
    root = Path(__file__).parents[1]
    resource = yaml.safe_load((root / "resource.yaml").read_text(encoding="utf-8"))
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]

    assert memory["hbm_capacity_gb"] == [4, 4]
    assert memory["transfer_engine_chunk_size_limit_gb"] == 4


def test_concurrent_kv_offload_timeouts_cover_transfer_completion():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    resource = yaml.safe_load((root / "resource.yaml").read_text(encoding="utf-8"))
    offload_timeout = resource["resources"]["resource_groups"][0][
        "memory_manager"
    ]["offload_timeout_s"]

    assert offload_timeout == 30
    for role in ("thinker", "talker"):
        allocation_timeout = config[role]["backend_params"][
            "kv_allocation_timeout"
        ]
        assert allocation_timeout == 60
        assert allocation_timeout > offload_timeout


def test_llm_cache_capacity_matches_declared_concurrency_and_context():
    root = Path(__file__).parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))

    for role in ("thinker", "talker"):
        backend = config[role]["backend_params"]
        # max_running_requests is a scheduler concurrency ceiling, not a
        # reservation of one full context per request. Capacity admission is
        # elastic and queues requests when their actual combined pages fill
        # max_total_tokens.
        assert backend["max_total_tokens"] >= backend["context_length"]
    # Thinker retains N=64 benchmark session mappings until the external
    # per-case deployment reset; its pool cannot be sized only to active=16.
    assert config["thinker"]["backend_params"]["max_total_tokens"] == 262144
    assert config["thinker"]["backend_params"]["context_length"] == 65536
    assert config["talker"]["backend_params"]["max_total_tokens"] == 524288
    assert config["thinker"]["backend_params"]["disable_radix_cache"] is True
    assert config["thinker"]["backend_params"]["chunked_prefill_size"] == 16384
    assert "interface_execution" not in config["thinker"]
    assert "disable_radix_cache" not in config["talker"]["backend_params"]
    assert "live_generation_input" not in config["thinker"]["backend_params"]
    assert "live_generation_input" not in config["talker"]["backend_params"]


def test_vision_split_declares_large_outputs_on_the_encoder_device():
    hook = object.__new__(Qwen3OmniVisionEncoderHook)
    hook.device = torch.device("cuda:0")
    hook.deepstack_layers = 3
    prepared = _PreparedVisual(
        modality="image",
        pixels=torch.empty(1),
        grid=torch.tensor([[1, 2, 2]]),
    )
    batch = VisionEncoderBatch(
        tensors={},
        token_lengths=torch.tensor([1]),
        metadata={"prepared": [prepared]},
    )

    result = hook.split(
        {
            "image_embeds": torch.ones(1, 4),
            "deepstack_visual_embeds_image": torch.ones(1, 12),
        },
        batch,
    )[0]

    assert declared_output_device(result.embedding) == "cuda:0"
    assert declared_output_device(result.auxiliary[DEEPSTACK_EMBEDS_KEY]) == "cuda:0"
    assert declared_output_device(result.auxiliary[IMAGE_GRID_THW_KEY]) is None


def test_video_prepare_uses_shared_bounded_preprocessor(tmp_path):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"fixture")
    decoded = torch.zeros(4, 3, 8, 8)
    metadata = object()
    preprocess_calls = []
    calls = []

    class Processor:
        video_token = "<|video_pad|>"

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return {
                "pixel_values_videos": torch.zeros(4, 3),
                "video_grid_thw": torch.tensor([[1, 2, 2]]),
            }

    class VideoPreprocessor:
        def process(self, processor, payload, options):
            preprocess_calls.append((payload, options))
            return processor(
                text=[processor.video_token],
                videos=[decoded],
                video_metadata=[metadata],
                do_sample_frames=False,
                return_tensors="pt",
            )

    hook = object.__new__(Qwen3OmniVisionEncoderHook)
    hook.processor = Processor()
    hook.video_preprocessor = VideoPreprocessor()
    hook.config = {"video_fps": 2.0, "video_max_frames": 20}
    prepared = hook.prepare(str(video), {"modality": "video"})

    assert preprocess_calls == [
        (str(video), {"fps": 2.0, "max_frames": 20})
    ]
    assert len(calls) == 1
    assert calls[0]["videos"] == [decoded]
    assert calls[0]["video_metadata"] == [metadata]
    assert calls[0]["do_sample_frames"] is False
    assert "fps" not in calls[0]
    assert "max_frames" not in calls[0]
    assert prepared.modality == "video"
    assert prepared.grid.tolist() == [[1, 2, 2]]


def test_video_prepare_preserves_explicit_request_sampling_options(
    monkeypatch, tmp_path
):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"fixture")
    calls = []

    class Processor:
        video_token = "<|video_pad|>"

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return {
                "pixel_values_videos": torch.zeros(4, 3),
                "video_grid_thw": torch.tensor([[1, 2, 2]]),
            }

    hook = object.__new__(Qwen3OmniVisionEncoderHook)
    hook.processor = Processor()
    seen_options = []

    class VideoPreprocessor:
        def process(self, processor, payload, options):
            seen_options.append(options)
            return processor(
                text=[processor.video_token],
                videos=[torch.zeros(4, 3, 8, 8)],
                video_metadata=[object()],
                do_sample_frames=False,
                return_tensors="pt",
            )

    hook.video_preprocessor = VideoPreprocessor()
    hook.config = {"video_fps": 2.0, "video_max_frames": 20}
    hook.prepare(
        str(video),
        {"modality": "video", "fps": 1.0, "max_frames": 16},
    )

    assert seen_options == [{"fps": 1.0, "max_frames": 16}]
    assert "fps" not in calls[0]
    assert "max_frames" not in calls[0]
