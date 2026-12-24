from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import pytest
import yaml

from omni_flow.deploy.webui.catalog.entry_backend import EntryCatalogBackend
from omni_flow.deploy.webui.catalog.types import ServiceDefinition
from omni_flow.deploy.webui.server import (
    _build_tts_request,
    _is_tts_service,
    _stream_tts_completion,
)


def _payload() -> dict:
    return {
        "model": "qwen3-tts",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "你好，世界。"}],
            }
        ],
        "metadata": {"session_id": "tts-session"},
        "model_family": "qwen3_tts",
        "voice": "Vivian",
        "task_type": "CustomVoice",
        "split_granularity": "sentence",
        "max_segment_chars": 300,
        "initial_codec_chunk_frames": 5,
        "temperature": 0.9,
    }


def test_build_tts_request_maps_chat_text_and_controls() -> None:
    request = _build_tts_request(_payload())

    assert request["input"] == "你好，世界。"
    assert request["stream"] is False
    assert request["response_format"] == "wav"

    stream_request = _build_tts_request(_payload(), stream=True)
    assert stream_request["stream"] is True
    assert stream_request["response_format"] == "pcm"
    assert stream_request["stream_format"] == "audio"
    assert request["session_id"] == "tts-session"
    assert request["voice"] == "Vivian"
    assert request["initial_codec_chunk_frames"] == 5
    assert request["split_granularity"] == "sentence"


def test_build_tts_request_requires_user_text() -> None:
    with pytest.raises(ValueError, match="requires text"):
        _build_tts_request({"messages": [{"role": "assistant", "content": "hi"}]})


def test_stream_tts_completion_emits_pcm_audio_chunks(monkeypatch) -> None:
    class Content:
        async def iter_chunked(self, size):
            assert size == 8192
            yield b"pcm-1"
            yield b"pcm-2"

    class Response:
        status = 200
        content_type = "audio/pcm"
        headers = {
            "X-Sample-Rate": "24000",
            "X-Channels": "1",
            "X-Bit-Depth": "16",
        }
        content = Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    class Session:
        def post(self, target_url, *, json, allow_redirects=True):
            assert target_url.endswith("/v1/audio/speech")
            assert json["stream"] is True
            assert json["response_format"] == "pcm"
            assert allow_redirects is False
            return Response()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    monkeypatch.setattr(
        "omni_flow.deploy.webui.server.native_http.ClientSession", lambda **_: Session()
    )

    async def collect():
        return [
            chunk
            async for chunk in _stream_tts_completion(
                "http://entry/v1/audio/speech", _payload(), "qwen3-tts"
            )
        ]

    chunks = asyncio.run(collect())
    first = json.loads(chunks[0].decode().removeprefix("data: "))
    second = json.loads(chunks[1].decode().removeprefix("data: "))
    audio = first["choices"][0]["delta"]["audio"]
    assert base64.b64decode(audio["data"]) == b"pcm-1"
    assert audio["mime_type"] == "audio/pcm"
    assert audio["sample_rate"] == 24000
    assert base64.b64decode(second["choices"][0]["delta"]["audio"]["data"]) == b"pcm-2"
    assert chunks[-1] == b"data: [DONE]\n\n"


def test_tts_entry_api_and_catalog_models() -> None:
    service = ServiceDefinition(
        service_id="tts-local",
        base_url="http://127.0.0.1:8182",
        source="http://127.0.0.1:8182/webui/config",
        extra={"_entry_managed": True, "_entry_api": "openai_audio_speech"},
    )
    assert _is_tts_service(service)

    repo_root = Path(__file__).resolve().parents[3]
    backend = EntryCatalogBackend(backend_url="http://127.0.0.1:8182")
    model_ids = []
    for family in ("qwen3_tts", "fish_speech_s2_pro"):
        path = repo_root / f"omni_flow/examples/{family}/webui/model.yaml"
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        payload["_entry"] = {"api": "openai_audio_speech"}
        snapshot, _ = backend._snapshot_from_payload(
            payload, "http://127.0.0.1:8182/webui/config"
        )
        model_ids.extend(model.model_id for model in snapshot.models)
        assert all(_is_tts_service(item) for item in snapshot.services.values())
    assert sorted(model_ids) == ["fish-speech-s2-pro", "qwen3-tts"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("8182", "http://127.0.0.1:8182"),
        (":8182", "http://127.0.0.1:8182"),
        ("localhost:8182", "http://localhost:8182"),
        ("https://entry.example.com:9443", "https://entry.example.com:9443"),
    ],
)
def test_entry_url_normalization_for_server_side_connection(
    value: str, expected: str
) -> None:
    assert EntryCatalogBackend.normalize_entry_url(value) == expected
