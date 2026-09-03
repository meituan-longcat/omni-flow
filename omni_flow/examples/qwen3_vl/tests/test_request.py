from pathlib import Path

import pytest

from omni_flow.examples.qwen3_vl.request import (
    build_request,
    normalize_image_location,
    normalize_media_location,
    post_stream,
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
    image.write_bytes(b"not decoded by the request builder")
    assert normalize_image_location(str(image)) == image.resolve().as_uri()


def test_normalize_local_video_keeps_absolute_path(tmp_path: Path):
    video = tmp_path / "motion.mp4"
    video.write_bytes(b"not decoded by the request builder")
    assert normalize_media_location(str(video), modality="video") == str(
        video.resolve()
    )


def test_build_request_uses_openai_image_content_and_graph_envelope():
    payload = build_request(
        image="https://example.com/image.png",
        prompt="what is this?",
        session_id="session-1",
        timeout=30,
        max_new_tokens=64,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
    )
    assert payload["name"] == "send_request"
    assert payload["meta"]["session_id"] == "session-1"
    request = payload["input_params"]["input_request"]
    assert request["messages"][0]["content"][0] == {
        "type": "image_url",
        "image_url": {"url": "https://example.com/image.png"},
    }
    assert request["sampling_params"]["max_new_tokens"] == 64


def test_build_request_uses_openai_video_content_and_rejects_ambiguous_media():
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
    assert payload["input_params"]["input_request"]["messages"][0]["content"][0] == {
        "type": "video_url",
        "video_url": {"url": "/tmp/synthetic-motion.mp4"},
    }
    with pytest.raises(ValueError, match="exactly one"):
        build_request(
            image="image.png",
            video="video.mp4",
            prompt="invalid",
            session_id="session-invalid",
            timeout=30,
            max_new_tokens=32,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
        )


def test_smoke_request_rejects_empty_finish(monkeypatch):
    class Response:
        def __enter__(self):
            return iter([
                b'{"kind":"finish","data":{"full_output_text":""}}\n'
            ])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(
        "omni_flow.examples.qwen3_vl.request.urllib.request.urlopen",
        lambda *_args, **_kwargs: Response(),
    )

    with pytest.raises(RuntimeError, match="without generated text"):
        post_stream(
            "http://127.0.0.1:8181/request",
            {},
            timeout=1,
            raw=True,
            require_output=True,
        )


def test_smoke_request_rejects_early_eof_after_wait(monkeypatch):
    class Response:
        def __enter__(self):
            return iter([b'{"kind":"wait","data":{"output_text":"partial"}}\n'])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(
        "omni_flow.examples.qwen3_vl.request.urllib.request.urlopen",
        lambda *_args, **_kwargs: Response(),
    )
    with pytest.raises(RuntimeError, match="exactly one finish"):
        post_stream(
            "http://127.0.0.1:8181/request",
            {},
            timeout=1,
            raw=False,
            require_output=True,
        )


def test_smoke_request_rejects_error_and_post_finish_frames(monkeypatch):
    class ErrorResponse:
        def __enter__(self):
            return iter([b'{"kind":"error","data":{"message":"decode failed"}}\n'])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(
        "omni_flow.examples.qwen3_vl.request.urllib.request.urlopen",
        lambda *_args, **_kwargs: ErrorResponse(),
    )
    with pytest.raises(RuntimeError, match="decode failed"):
        post_stream("http://127.0.0.1:8181/request", {}, timeout=1, raw=True)

    class TrailingResponse:
        def __enter__(self):
            return iter([
                b'{"kind":"finish","data":{"full_output_text":"ok"}}\n',
                b'{"kind":"ack","data":{}}\n',
            ])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(
        "omni_flow.examples.qwen3_vl.request.urllib.request.urlopen",
        lambda *_args, **_kwargs: TrailingResponse(),
    )
    with pytest.raises(RuntimeError, match="must terminate"):
        post_stream("http://127.0.0.1:8181/request", {}, timeout=1, raw=True)


def test_smoke_request_rejects_non_object_wait_data(monkeypatch):
    class Response:
        def __enter__(self):
            return iter([
                b'{"kind":"wait","data":[]}\n',
                b'{"kind":"finish","data":{"full_output_text":"fake"}}\n',
            ])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(
        "omni_flow.examples.qwen3_vl.request.urllib.request.urlopen",
        lambda *_args, **_kwargs: Response(),
    )
    with pytest.raises(RuntimeError, match="non-object data"):
        post_stream("http://127.0.0.1:8181/request", {}, timeout=1, raw=True)
