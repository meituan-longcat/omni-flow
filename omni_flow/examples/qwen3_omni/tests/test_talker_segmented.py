import asyncio
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.examples.qwen3_omni.role_impl.modeling.talker import (
    OmniQwen3OmniTalkerForCausalLM,
    _ThinkerEmbeddingRows,
)
from omni_flow.examples.qwen3_omni.role_impl.talker import (
    Qwen3OmniTalkerRole,
    _BridgeAccumulator,
)
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    TALKER_CODEC_TOKEN_IDS_KEY,
    TALKER_INPUT_FEEDBACK,
    TALKER_INPUT_HIDDEN,
    TALKER_INPUT_MODE_KEY,
    TALKER_INPUT_TEXT,
    TALKER_INPUT_TEXT_CODEC,
    TALKER_THINKER_HIDDEN_KEY,
    TALKER_THINKER_TOKEN_IDS_KEY,
)


class _IdentityMemory:
    @staticmethod
    def get_real_tensor(value):
        return value


def test_thinker_embedding_rows_use_official_scalar_indexing(tmp_path):
    weights = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    shard = "model.safetensors"
    save_file({"thinker.model.embed_tokens.weight": weights}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "thinker.model.embed_tokens.weight": shard,
                }
            }
        ),
        encoding="utf-8",
    )
    source = _ThinkerEmbeddingRows(str(tmp_path))

    # SGLang can temporarily expose -1 as its future-token reference.  The
    # official scalar safetensors lookup resolves it to the final row.
    actual = source.get(torch.tensor([2, -1, 2]))

    assert torch.equal(actual, weights[[2, -1, 2]])
    with pytest.raises(IndexError, match="invalid Thinker embedding row 6"):
        source.get(torch.tensor([6]))


def _state():
    return _BridgeAccumulator(
        prompt_ids=torch.tensor([1]),
        prompt_hidden_states=torch.zeros(1, 2),
        prompt_mrope_positions=torch.zeros(1, 3, dtype=torch.long),
        history_len=10,
        next_mrope_base=[10, 11, 12],
        text_token_count=3,
    )


def test_prompt_layout_does_not_parse_generated_im_start_as_a_new_segment():
    role = object.__new__(Qwen3OmniTalkerRole)
    role.root_config = SimpleNamespace(
        im_start_token_id=100,
        user_token_id=11,
        system_token_id=10,
        assistant_token_id=12,
        tts_pad_token_id=201,
        tts_bos_token_id=202,
        tts_eos_token_id=203,
    )
    role.thinker_config = SimpleNamespace(
        audio_token_id=301,
        image_token_id=302,
        video_token_id=303,
    )
    role.talker_config = SimpleNamespace(
        codec_nothink_id=401,
        codec_think_bos_id=402,
        codec_think_eos_id=403,
        codec_pad_id=404,
        codec_bos_id=405,
        speaker_id={"ethan": 406},
    )
    role._thinker_hidden_size = 2
    prompt_ids = torch.tensor(
        [100, 10, 900, 100, 11, 901, 100, 12, 902], dtype=torch.long
    )
    state = _BridgeAccumulator(
        prompt_ids=prompt_ids,
        prompt_hidden_states=torch.zeros(prompt_ids.numel(), 2),
        prompt_mrope_positions=torch.arange(prompt_ids.numel())
        .view(-1, 1)
        .expand(-1, 3),
    )
    generated_ids = torch.tensor([903, 100, 77, 904], dtype=torch.long)

    layout, trailing_text_ids = role._prompt_layout(
        state,
        torch.cat((prompt_ids, generated_ids)),
        include_tts_eos=False,
    )

    # The first generated row seeds Talker prefill.  All later rows remain
    # text feedback, even when one has the same ID as the chat-template
    # ``im_start`` marker.
    assert trailing_text_ids == [100, 77, 904]
    assert layout[TALKER_THINKER_TOKEN_IDS_KEY][-1].item() == 903


def test_final_segment_drains_codec_eos_instead_of_using_text_chunk_length():
    state = _state()
    state.max_new_tokens = 4096
    state.generated_model_frames = 23

    assert Qwen3OmniTalkerRole._segment_generation_budget(
        state, new_text_tokens=4, initial=False, final=False
    ) == 4
    assert Qwen3OmniTalkerRole._segment_generation_budget(
        state, new_text_tokens=2, initial=False, final=True
    ) == 4096 - 23
    assert Qwen3OmniTalkerRole._segment_generation_budget(
        state, new_text_tokens=8, initial=True, final=False
    ) == 7


def test_bounded_segments_advance_history_and_only_finalize_the_global_stream(
    monkeypatch,
):
    async def fake_generate(self, meta, params):
        del self, meta
        segment = json.loads(params["input_extra_infos"])["segment"]
        if segment == 0:
            yield {"audio_codes": torch.ones(2, 16, dtype=torch.long)}
        else:
            yield {
                "audio_codes": torch.cat(
                    (
                        torch.full((1, 16), 2, dtype=torch.long),
                        torch.full((1, 16), -1, dtype=torch.long),
                    )
                )
            }
        yield {"finish": True}

    monkeypatch.setattr(SglangBackend, "generate", fake_generate)
    role = object.__new__(Qwen3OmniTalkerRole)
    role.memory_manager = _IdentityMemory()
    role.codec_chunk_frames = 2
    role.initial_codec_chunk_frames = 0
    role._accumulators = {"generation": _state()}
    role._codec_frame = lambda codes, meta, **kwargs: {
        "codes": codes.clone(),
        "sequence_no": kwargs["sequence_no"],
        "is_final": kwargs["is_final"],
        "generated_frame_count": kwargs["generated_frame_count"],
    }
    state = role._accumulators["generation"]
    meta = SimpleNamespace(session_id="session", gc_id="request")

    async def collect(segment, final):
        params = {
            "input_extra_infos": json.dumps(
                {"segment": segment, "codec_chunk_frames": 2}
            )
        }
        return [
            frame
            async for frame in role._generate_segment(
                meta, state, params, global_final=final
            )
        ]

    first = asyncio.run(collect(0, False))
    second = asyncio.run(collect(1, True))

    # A complete codec chunk is retained across the short request boundary so
    # only the actual end of the Thinker turn carries is_final=True.
    assert first == []
    assert [frame["is_final"] for frame in second] == [False, True]
    assert [frame["sequence_no"] for frame in second] == [0, 1]
    assert [frame["generated_frame_count"] for frame in second] == [2, 3]
    assert state.history_len == 14  # includes the semantic EOS history row
    assert state.generated_model_frames == 4
    assert state.generated_codec_frames == 3
    assert state.next_mrope_base == [14, 15, 16]


def test_segment_request_metadata_accepts_compact_mrope_continuation_base():
    role = object.__new__(Qwen3OmniTalkerRole)

    metadata = role._build_request_cache_request_metadata(
        input_params={"qwen3_omni_talker_mrope_decode_base": [7, 8, 9]},
        direct_inputs={},
        prefill_len=123,
    )

    assert metadata == {
        "qwen3_omni_talker_mrope_decode_base": [7, 8, 9]
    }


def test_segment_text_feedback_is_request_local_and_final_injects_one_tts_eos():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    object.__setattr__(
        model,
        "root_config",
        SimpleNamespace(
            im_end_token_id=99,
            tts_eos_token_id=100,
            tts_pad_token_id=101,
        ),
    )
    object.__setattr__(model, "_thinker_rows", lambda ids: ids.float().view(-1, 1))
    object.__setattr__(model, "text_projection", lambda rows: rows + 100)
    object.__setattr__(
        model,
        "_tts_special_embeddings",
        lambda: (torch.tensor([10.0]), torch.tensor([20.0]), torch.tensor([30.0])),
    )
    request = SimpleNamespace(
        rid="request",
        input_extra_infos={
            "incremental_text_enabled": True,
            "generation_id": "generation",
            "incremental_text_final": True,
            "trailing_text_ids": [1, 2, 99],
        },
    )

    rows = [
        model._request_text_feedback(request, step)[0].item()
        for step in range(3)
    ]

    assert rows == [101.0, 102.0, 20.0]
    assert model._live_codec_eos_allowed(request) is True


def test_segment_text_feedback_is_idempotent_for_replayed_generation_steps():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    object.__setattr__(
        model,
        "root_config",
        SimpleNamespace(
            im_end_token_id=99,
            tts_eos_token_id=100,
            tts_pad_token_id=101,
        ),
    )
    object.__setattr__(model, "_thinker_rows", lambda ids: ids.float().view(-1, 1))
    object.__setattr__(model, "text_projection", lambda rows: rows + 100)
    object.__setattr__(
        model,
        "_tts_special_embeddings",
        lambda: (torch.tensor([10.0]), torch.tensor([20.0]), torch.tensor([30.0])),
    )
    request = SimpleNamespace(
        rid="request",
        input_extra_infos={
            "incremental_text_enabled": True,
            "generation_id": "generation",
            "incremental_text_final": True,
            "trailing_text_ids": [1, 2],
        },
    )

    # Chunked prefill can replay sample() at one cache position. The replay
    # must select the same conditioning row instead of consuming the next one.
    rows = [
        model._request_text_feedback(request, step)[0].item()
        for step in (0, 0, 1, 1, 2, 2, 3)
    ]

    assert rows == [101.0, 101.0, 102.0, 102.0, 20.0, 20.0, 30.0]
    assert model._live_codec_eos_allowed(request) is True


def test_chunked_prefill_sample_does_not_advance_real_generation_step():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    req = SimpleNamespace(
        input_extra_infos={
            "omni_flow": {
                "qwen3_omni_talker_mrope_decode_base": [10, 20, 30]
            }
        },
        output_ids=[],
        is_chunked=2,
    )
    batch = SimpleNamespace(reqs=[req])
    packed = torch.zeros(1, 3, dtype=torch.long)

    first = model._positions_for_sample(batch, packed)
    req.is_chunked = 1
    second = model._positions_for_sample(batch, packed)
    req.is_chunked = 0
    real_first = model._positions_for_sample(batch, packed)
    real_second = model._positions_for_sample(batch, packed)

    expected_first = torch.tensor([[10, 20, 30]])
    torch.testing.assert_close(first, expected_first)
    torch.testing.assert_close(second, expected_first)
    torch.testing.assert_close(real_first, expected_first)
    torch.testing.assert_close(real_second, torch.tensor([[11, 21, 31]]))


def test_talker_projects_typed_prompt_history_inside_model_forward():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    object.__setattr__(model, "config", SimpleNamespace(hidden_size=2))
    object.__setattr__(
        model,
        "_thinker_rows",
        lambda ids: ids.float().reshape(-1, 1).expand(-1, 2),
    )
    object.__setattr__(model, "text_projection", lambda rows: rows + 100)
    object.__setattr__(model, "hidden_projection", lambda rows: rows + 200)
    object.__setattr__(
        model,
        "model",
        SimpleNamespace(
            embed_tokens=lambda ids: ids.float().reshape(-1, 1).expand(-1, 2) + 10
        ),
    )
    inputs = {
        "history_input_embs": torch.tensor(
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [9.0, 8.0]]
        ),
        TALKER_THINKER_TOKEN_IDS_KEY: torch.tensor([1, 0, 2, 0]),
        TALKER_THINKER_HIDDEN_KEY: torch.tensor(
            [[0.0, 0.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]
        ),
        TALKER_CODEC_TOKEN_IDS_KEY: torch.tensor([0, 0, 1, 0]),
        TALKER_INPUT_MODE_KEY: torch.tensor(
            [
                TALKER_INPUT_TEXT,
                TALKER_INPUT_HIDDEN,
                TALKER_INPUT_TEXT_CODEC,
                TALKER_INPUT_FEEDBACK,
            ]
        ),
    }
    forward_batch = SimpleNamespace(
        request_cache_input=inputs,
        forward_mode=SimpleNamespace(is_decode=lambda: False),
    )

    projected = model._history_input_embeddings(
        torch.zeros(4, dtype=torch.long), forward_batch, None
    )

    torch.testing.assert_close(
        projected,
        torch.tensor(
            [[101.0, 101.0], [203.0, 204.0], [113.0, 113.0], [9.0, 8.0]]
        ),
    )
