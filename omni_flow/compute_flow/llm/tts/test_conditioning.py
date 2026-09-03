import asyncio
import json
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.compute_flow.llm.tts.conditioning import (
    TTS_CONDITION_TOKEN_ID,
    split_conditioning_spans,
)


def test_split_conditioning_spans_keeps_only_contiguous_special_rows():
    embeddings = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    spans = split_conditioning_spans(
        [1, TTS_CONDITION_TOKEN_ID, TTS_CONDITION_TOKEN_ID, 2,
         TTS_CONDITION_TOKEN_ID, 3],
        embeddings,
    )

    assert [span.offset for span in spans] == [1, 4]
    assert [span.length for span in spans] == [2, 1]
    torch.testing.assert_close(spans[0].embedding, embeddings[1:3])
    torch.testing.assert_close(spans[1].embedding, embeddings[4:5])


def test_split_conditioning_spans_accepts_text_only_prompt():
    assert split_conditioning_spans([1, 2], torch.zeros(2, 4)) == []


def test_prepare_conditioning_returns_sparse_spans_and_real_prompt_ids():
    class _MM:
        get_real_tensor = staticmethod(lambda value: value)
        wrap_output_for_return = staticmethod(lambda value: value)

        @staticmethod
        def create_output(_name, **kwargs):
            return torch.empty(kwargs["shape"], dtype=kwargs["dtype"])

    class _Engine:
        async def embedding_lookup(self, *_args, **_kwargs):
            return {
                "input_ids": torch.tensor(
                    [10, TTS_CONDITION_TOKEN_ID, 11, 20, 21],
                    dtype=torch.int32,
                ),
                "input_ids_offset": torch.tensor([0, 3, 5]),
                "embs": torch.arange(10, dtype=torch.float32).reshape(5, 2),
            }

    role = object.__new__(TtsSglangBackend)
    role.memory_manager = _MM()
    role.engine = _Engine()
    batch = {
        "a": (
            SimpleNamespace(gc_id="ra", session_id="s"),
            {"tts_request": "{}", "request_hash": 7},
        ),
        "b": (
            SimpleNamespace(gc_id="rb", session_id="s"),
            {"tts_request": "{}", "request_hash": 8},
        ),
    }

    result = asyncio.run(role.prepare_conditioning(batch, "batch"))

    assert result["a"]["full_text_ids"].tolist() == [
        10, TTS_CONDITION_TOKEN_ID, 11,
    ]
    assert result["a"]["modality_offset"] == [1]
    assert result["a"]["modality_source_length"] == [1]
    torch.testing.assert_close(
        result["a"]["modality_emb"], torch.tensor([[2.0, 3.0]])
    )
    assert result["b"]["modality_count"] == 0
    assert set(result["b"]) == {"full_text_ids", "modality_count"}


def test_codec_frame_uses_shared_tensor_and_flat_transport_values():
    class _MM:
        def __init__(self):
            self.allocations = []

        def create_output(self, name, **kwargs):
            self.allocations.append((name, kwargs))
            return torch.empty(kwargs["shape"], dtype=kwargs["dtype"])

        @staticmethod
        def wrap_output_for_return(value):
            assert all(not isinstance(item, dict) for item in value.values())
            return value

    role = object.__new__(TtsSglangBackend)
    role.memory_manager = _MM()
    role.model_family = "qwen3_tts"
    role.stream_audio_codes = False
    meta = SimpleNamespace(
        gc_id="request", session_id="session", meta={"generation_id": "generation"}
    )
    codes = torch.arange(12, dtype=torch.int64).reshape(3, 4)

    frame = role._codec_frame(codes, meta, sequence_no=2, is_final=True)

    torch.testing.assert_close(frame["audio_codes"], codes)
    assert role.memory_manager.allocations[0][0] == "audio_codes"
    assert json.loads(frame["decoder_context"]) == {
        "model_family": "qwen3_tts",
        "stream": False,
    }
    assert frame["generation_id"] == "generation"


def test_zero_initial_chunk_override_uses_backend_default() -> None:
    role = object.__new__(TtsSglangBackend)
    role.initial_codec_chunk_frames = 40
    values = {
        "input_extra_infos": {
            "tts_request": json.dumps({"initial_codec_chunk_frames": 0})
        }
    }
    assert role._request_initial_chunk_frames(values) == 40
    values["input_extra_infos"]["tts_request"] = json.dumps(
        {"initial_codec_chunk_frames": 12}
    )
    assert role._request_initial_chunk_frames(values) == 12
