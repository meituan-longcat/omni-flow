import io
import json
from pathlib import Path

import pytest

from omni_flow.examples.qwen3_vl.request import (
    build_request,
    normalize_image_location,
    normalize_media_location,
    post_completion,
)


def test_local_launcher_allows_the_deferred_judge_port_override():
    example_root = Path(__file__).resolve().parents[1]
    launcher = (example_root / "start.sh").read_text(encoding="utf-8")
    resource = (example_root / "resource.yaml").read_text(encoding="utf-8")
    assert 'OMNI_FLOW_VL_HTTP_PORT="${OMNI_FLOW_VL_HTTP_PORT:-8181}"' in launcher
    assert "OMNI_FLOW_VL_HTTP_PORT: ${OMNI_FLOW_VL_HTTP_PORT}" in resource


def test_normalize_remote_image_url_is_unchanged():
    url = "https://example.com/image.png"
    assert normalize_image_location(url) == url


def test_normalize_local_image_path_to_file_uri(tmp_path: Path):
    image = tmp_path / "image.png"
    image.write_bytes(b"fixture")
    assert normalize_image_location(str(image)) == image.resolve().as_uri()


def test_normalize_local_video_keeps_absolute_path(tmp_path: Path):
    video = tmp_path / "motion.mp4"
    video.write_bytes(b"fixture")
    assert normalize_media_location(str(video), modality="video") == str(
        video.resolve()
    )


def test_build_request_is_openai_chat_completions():
    payload = build_request(
        image="https://example.com/image.png",
        prompt="what is this?",
        session_id="session-1",
        timeout=30,
        max_new_tokens=64,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        stream=True,
    )
    assert payload["model"] == "qwen3-vl"
    assert payload["messages"][0]["content"][0] == {
        "type": "image_url",
        "image_url": {"url": "https://example.com/image.png"},
    }
    assert payload["max_tokens"] == 64
    assert payload["stream"] is True
    assert payload["metadata"] == {"session_id": "session-1"}
    assert payload["extra_body"] == {"top_k": 1, "timeout": 30}
    assert "name" not in payload
    assert "input_params" not in payload


def test_build_request_supports_video_and_rejects_ambiguous_media():
    payload = build_request(
        video="/tmp/synthetic-motion.mp4",
        prompt="which way?",
        session_id="session-video",
        timeout=30,
        max_new_tokens=32,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
    )
    assert payload["messages"][0]["content"][0] == {
        "type": "video_url",
        "video_url": {"url": "/tmp/synthetic-motion.mp4"},
    }
    with pytest.raises(ValueError, match="exactly one"):
        build_request(
            image="image.png",
            video="video.mp4",
            prompt="invalid",
            session_id="bad",
            timeout=30,
            max_new_tokens=32,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
        )


class _Response:
    def __init__(self, body: bytes):
        self._body = io.BytesIO(body)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self._body)

    def read(self, *args):
        return self._body.read(*args)


def test_post_completion_reads_standard_nonstream_response(monkeypatch):
    body = json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": "a beach"}}]}
    ).encode()
    monkeypatch.setattr(
        "omni_flow.examples.qwen3_vl.request.open_response",
        lambda *_args, **_kwargs: _Response(body),
    )
    assert post_completion(
        "http://127.0.0.1:8181/v1/chat/completions",
        {"stream": False},
        timeout=1,
        raw=False,
        require_output=True,
    ) == "a beach"


def test_post_completion_reads_standard_sse_and_requires_done(monkeypatch):
    stream = (
        b'data: {"choices":[{"delta":{"content":"a "},"finish_reason":null}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"beach"},"finish_reason":null}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        b'data: [DONE]\n\n'
    )
    monkeypatch.setattr(
        "omni_flow.examples.qwen3_vl.request.open_response",
        lambda *_args, **_kwargs: _Response(stream),
    )
    assert post_completion(
        "http://127.0.0.1:8181/v1/chat/completions",
        {"stream": True},
        timeout=1,
        raw=False,
        require_output=True,
    ) == "a beach"

    monkeypatch.setattr(
        "omni_flow.examples.qwen3_vl.request.open_response",
        lambda *_args, **_kwargs: _Response(stream.split(b"data: [DONE]")[0]),
    )
    with pytest.raises(RuntimeError, match=r"\[DONE\]"):
        post_completion(
            "http://127.0.0.1:8181/v1/chat/completions",
            {"stream": True},
            timeout=1,
            raw=True,
        )
