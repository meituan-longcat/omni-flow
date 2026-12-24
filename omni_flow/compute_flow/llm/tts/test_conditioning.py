import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.compute_flow.llm.tts.backend import TtsSglangBackend
from omni_flow.compute_flow.llm.tts.conditioning import (
    TTS_CONDITION_TOKEN_ID,
    split_conditioning_spans,
)


def test_alignment_option_is_consumed_before_sglang_initialization(monkeypatch):
    class TestTtsBackend(TtsSglangBackend):
        model_family = "test_tts"

    forwarded = {}

    def capture_init(self, **kwargs):
        forwarded.update(kwargs["config"]["backend_params"])

    monkeypatch.setattr(SglangBackend, "__init__", capture_init)
    role = TestTtsBackend(
        name="tts", graph_path="unused",
        config={"backend_params": {
            "request_cache_config": {},
            "align_initial_codec_chunk_to_grid": True,
        }},
    )
    assert role.align_initial_codec_chunk_to_grid is True
    assert "align_initial_codec_chunk_to_grid" not in forwarded


def test_split_conditioning_spans_keeps_only_contiguous_special_rows():
    embeddings = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    spans = split_conditioning_spans(
        [
            1,
            TTS_CONDITION_TOKEN_ID,
            TTS_CONDITION_TOKEN_ID,
            2,
            TTS_CONDITION_TOKEN_ID,
            3,
        ],
        embeddings,
    )

    assert [span.offset for span in spans] == [1, 4]
    assert [span.length for span in spans] == [2, 1]
    torch.testing.assert_close(spans[0].embedding, embeddings[1:3])
    torch.testing.assert_close(spans[1].embedding, embeddings[4:5])


def test_split_conditioning_spans_accepts_text_only_prompt():
    assert split_conditioning_spans([1, 2], torch.zeros(2, 4)) == []


@pytest.mark.parametrize("kind", ["qwen", "fish"])
def test_model_codec_paths_bind_native_service_without_python_generate(monkeypatch, kind):
    from omni_flow.examples.qwen3_tts.role_impl.talker import Qwen3TTSTalkerRole
    from omni_flow.examples.fish_speech_s2_pro.role_impl.talker import FishSpeechS2ProTalkerRole
    import sys
    services = []
    resources, exported = object(), object()
    def codec_service(config, provider):
        services.append((json.loads(config), provider))
        return exported
    monkeypatch.setitem(sys.modules, "omni_flow_data_flow_v2_native", SimpleNamespace(
        NativeGenerateAdmission=SimpleNamespace(codec_service=codec_service)))
    role = object.__new__(Qwen3TTSTalkerRole if kind == "qwen" else FishSpeechS2ProTalkerRole)
    role.config = {}
    role.initial_codec_chunk_frames = 8
    role.codec_chunk_frames = 25
    role.align_initial_codec_chunk_to_grid = True
    role.server_args = SimpleNamespace(stream_interval=24)
    role.memory_manager = SimpleNamespace(_resources=SimpleNamespace(export_output_service=lambda: resources))
    role._validate_native_generate_contract()
    assert role._native_business_hook() is exported
    assert services[0][0] == dict(model_family=role.model_family, width=16 if kind == "qwen" else 11,
        streaming=True, chunk=25, initial=8, align_initial=True, stream_interval=24)
    assert services[0][1] is resources
    assert not hasattr(role, "_generate_with_inputs")
    assert not hasattr(role, "cancel_generate")


@pytest.mark.parametrize("kind", ["qwen", "fish"])
@pytest.mark.parametrize("invalid", ["false", "true", 0, 1, None, [], {}])
def test_public_request_rejects_non_boolean_stream(kind, invalid):
    from omni_flow.examples.qwen3_tts.role_impl.talker import Qwen3TTSTalkerRole
    from omni_flow.examples.fish_speech_s2_pro.role_impl.talker import FishSpeechS2ProTalkerRole
    role = object.__new__(Qwen3TTSTalkerRole if kind == "qwen" else FishSpeechS2ProTalkerRole)
    role.default_voice = "Vivian"
    with pytest.raises(ValueError, match="stream must be a boolean"):
        role.normalize_request({"input": "Hello", "stream": invalid})
