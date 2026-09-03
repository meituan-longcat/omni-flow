from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.compute_flow.llm.tts.conditioning import TTS_CONDITION_TOKEN_ID
from omni_flow.compute_flow.utils.gen_page_ids import HISTORY_INPUT_EMBS_KEY
from omni_flow.examples.minicpmo_4_5.role_impl.layout import (
    MINICPM_TALKER_INPUT_BOUNDARY,
    MINICPM_TALKER_INPUT_MODE_KEY,
    MINICPM_TALKER_INPUT_SEMANTIC,
    MINICPM_TALKER_TEXT_TOKEN_IDS_KEY,
    MINICPM_TALKER_THINKER_HIDDEN_KEY,
)
from omni_flow.examples.minicpmo_4_5.role_impl.modeling.talker import (
    MiniCPMO45SglangTalker,
)
from omni_flow.examples.minicpmo_4_5.role_impl.talker import (
    MiniCPMO45TalkerRole,
    _BridgeState,
)
from omni_flow.examples.minicpmo_4_5.role_impl.thinker import (
    MiniCPMO45ThinkerRole,
)


class _IdentityMemory:
    @staticmethod
    def get_real_tensor(value):
        return value

    @staticmethod
    def wrap_output_for_return(value):
        return value

    @staticmethod
    def create_output(name, *, shape, dtype, **kwargs):
        del name, kwargs
        return torch.empty(shape, dtype=dtype)


def test_talker_conditioning_builds_typed_forward_rows_without_engine_lookup():
    role = object.__new__(MiniCPMO45TalkerRole)
    role.memory_manager = _IdentityMemory()
    role.thinker_hidden_size = 2
    role.talker_hidden_size = 2
    role.talker_text_vocab_size = 16
    role.talker_text_eos_id = 7
    role.talker_audio_bos_id = 8
    role.talker_max_position_embeddings = 4096
    role._streaming_segment_max_new_tokens = 500
    meta = SimpleNamespace(gc_id="request", session_id="session")

    output = asyncio.run(
        role.prepare_conditioning(
            {
                "dispatch": (
                    meta,
                    {
                        "bridge_is_final": True,
                        "bridge_sequence_no": 0,
                        "tts_token_ids": torch.tensor([1, 2]),
                        "tts_hidden_states": torch.tensor(
                            [[3.0, 4.0], [5.0, 6.0]]
                        ),
                        "tts_context": json.dumps(
                            {"thinker_step": 0, "generation_id": "generation"}
                        ),
                        "bridge_generation_id": "generation",
                    },
                )
            },
            "batch",
        )
    )["dispatch"]

    assert output["talker_full_text_ids"] == [TTS_CONDITION_TOKEN_ID] * 4
    assert output[MINICPM_TALKER_TEXT_TOKEN_IDS_KEY].tolist() == [1, 2, 7, 8]
    assert output[MINICPM_TALKER_INPUT_MODE_KEY].tolist() == [
        MINICPM_TALKER_INPUT_SEMANTIC,
        MINICPM_TALKER_INPUT_SEMANTIC,
        MINICPM_TALKER_INPUT_BOUNDARY,
        MINICPM_TALKER_INPUT_BOUNDARY,
    ]
    assert tuple(output[MINICPM_TALKER_THINKER_HIDDEN_KEY].shape) == (4, 2)
    assert not hasattr(role, "engine")


def test_thinker_emits_aligned_ordered_bridge_chunks(monkeypatch):
    async def fake_generate(self, meta, params):
        del self, meta, params
        yield {
            "output_text": "ab",
            "output_tokens": torch.tensor([10, 11, 12]),
            "thinker_hidden_states": torch.tensor([[100.0], [110.0], [120.0]]),
            "step": [3],
        }
        yield {
            "output_text": "c",
            "output_tokens": torch.tensor([99]),
            "thinker_hidden_states": torch.tensor([[130.0]]),
            "step": [4],
            "finish": True,
        }

    monkeypatch.setattr(SglangBackend, "generate", fake_generate)
    role = object.__new__(MiniCPMO45ThinkerRole)
    role.memory_manager = _IdentityMemory()
    role._talker_bridge_streaming_enabled = True
    role._talker_bridge_chunk_tokens = 2
    role.model_config = {"hidden_size": 1}
    meta = SimpleNamespace(gc_id="request", session_id="session")
    params = {
        "input_extra_infos": json.dumps(
            {
                "audio_enabled": True,
                "tts_end_token_ids": [99],
                "talker_request_step": 7,
            }
        )
    }

    async def collect():
        return [frame async for frame in role.generate(meta, params)]

    frames = asyncio.run(collect())
    bridge = [frame for frame in frames if "bridge_sequence_no" in frame]

    assert [frame["bridge_sequence_no"] for frame in bridge] == [0, 1]
    assert [frame["bridge_is_final"] for frame in bridge] == [False, True]
    assert bridge[0]["tts_token_ids"].tolist() == [10, 11]
    assert bridge[0]["tts_hidden_states"].tolist() == [[110.0], [120.0]]
    assert bridge[1]["tts_token_ids"].tolist() == [12]
    assert bridge[1]["tts_hidden_states"].tolist() == [[130.0]]


def test_talker_projection_runs_in_forward_and_preserves_feedback_rows():
    model = object.__new__(MiniCPMO45SglangTalker)
    object.__setattr__(
        model,
        "tts_config",
        SimpleNamespace(
            llm_dim=2, hidden_size=2, normalize_projected_hidden=False
        ),
    )
    embedding = torch.nn.Embedding(16, 2)
    projector = torch.nn.Identity()
    object.__setattr__(model, "emb_text", embedding)
    object.__setattr__(model, "projector_semantic", projector)
    base = torch.tensor([[20.0, 21.0], [0.0, 0.0], [0.0, 0.0]])
    forward_batch = SimpleNamespace(
        request_cache_input={
            HISTORY_INPUT_EMBS_KEY: base,
            MINICPM_TALKER_TEXT_TOKEN_IDS_KEY: torch.tensor([[0], [1], [8]]),
            MINICPM_TALKER_THINKER_HIDDEN_KEY: torch.tensor(
                [[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]
            ),
            MINICPM_TALKER_INPUT_MODE_KEY: torch.tensor(
                [
                    [0],
                    [MINICPM_TALKER_INPUT_SEMANTIC],
                    [MINICPM_TALKER_INPUT_BOUNDARY],
                ]
            ),
        }
    )
    output = model._history_input_embeddings(
        torch.tensor([0, 0, 0]), forward_batch, None
    )

    torch.testing.assert_close(output[0], base[0])
    torch.testing.assert_close(
        output[1], embedding(torch.tensor(1)) + torch.tensor([3.0, 4.0])
    )
    torch.testing.assert_close(output[2], embedding(torch.tensor(8)))


def test_talker_conditioning_rejects_invalid_text_ids_before_forward():
    role = object.__new__(MiniCPMO45TalkerRole)
    role.memory_manager = _IdentityMemory()
    role.thinker_hidden_size = 2
    role.talker_hidden_size = 2
    role.talker_text_vocab_size = 16
    role.talker_text_eos_id = 7
    role.talker_audio_bos_id = 8
    role.talker_max_position_embeddings = 4096
    role._streaming_segment_max_new_tokens = 500
    meta = SimpleNamespace(gc_id="request", session_id="session")
    with pytest.raises(ValueError, match="outside emb_text"):
        asyncio.run(
            role.prepare_conditioning(
                {
                    "dispatch": (
                        meta,
                        {
                            "bridge_is_final": True,
                            "bridge_sequence_no": 0,
                            "tts_token_ids": torch.tensor([-1]),
                            "tts_hidden_states": torch.zeros(1, 2),
                            "tts_context": json.dumps(
                                {"thinker_step": 0, "generation_id": "generation"}
                            ),
                            "bridge_generation_id": "generation",
                        },
                    )
                },
                "batch",
            )
        )


def test_talker_segments_keep_one_decoder_stream(monkeypatch):
    async def fake_generate(self, meta, params):
        del self, meta
        segment = json.loads(params["input_extra_infos"])["segment"]
        if segment == 0:
            yield {"audio_codes": torch.tensor([[1], [2]])}
        else:
            yield {"audio_codes": torch.tensor([[3], [-1]])}
        yield {"finish": True}

    monkeypatch.setattr(SglangBackend, "generate", fake_generate)
    role = object.__new__(MiniCPMO45TalkerRole)
    role.memory_manager = _IdentityMemory()
    role.codec_chunk_frames = 2
    role.initial_codec_chunk_frames = 0
    role._codec_frame = lambda codes, meta, **kwargs: {
        "codes": codes.clone(),
        "sequence_no": kwargs["sequence_no"],
        "is_final": kwargs["is_final"],
    }
    state = _BridgeState(history_len=10)
    meta = SimpleNamespace(session_id="session", gc_id="request")

    async def collect(segment, final):
        return [
            frame
            async for frame in role._generate_segment(
                meta,
                state,
                {
                    "prefill_len": state.history_len,
                    "input_extra_infos": json.dumps(
                        {"segment": segment, "codec_chunk_frames": 2}
                    ),
                },
                global_final=final,
            )
        ]

    first = asyncio.run(collect(0, False))
    second = asyncio.run(collect(1, True))

    assert first == []
    assert [frame["sequence_no"] for frame in second] == [0, 1]
    assert [frame["is_final"] for frame in second] == [False, True]
    assert state.history_len == 13
    assert state.generated_model_frames == 3
    assert state.generated_codec_frames == 3
    assert state.repetition_history == [1, 2, 3]
