from __future__ import annotations

import argparse
import base64
import json

import pytest

from omni_flow.examples.minicpmo_4_5 import request as client


def _args(**overrides) -> argparse.Namespace:
    values = {
        "url": "http://127.0.0.1:8183/request",
        "text": "describe it",
        "image": None,
        "video": None,
        "audio": None,
        "reference_audio": None,
        "output_audio": None,
        "result_json": None,
        "min_audio_duration_s": 0.0,
        "text_only": True,
        "require_text": True,
        "session_id": "video-session",
        "max_new_tokens": 32,
        "played_step": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_build_request_embeds_video_as_openai_video_url(tmp_path):
    video = tmp_path / "synthetic.mp4"
    video.write_bytes(b"deterministic-video-bytes")
    payload = client.build_request(_args(video=str(video)))
    request = payload["input_params"]["input_request"]
    content = request["messages"][0]["content"]
    assert [item["type"] for item in content] == ["video_url", "text"]
    url = content[0]["video_url"]["url"]
    assert url.startswith("data:video/mp4;base64,")
    assert base64.b64decode(url.partition(",")[2]) == video.read_bytes()
    assert request["modalities"] == ["text"]


def test_reference_audio_uses_official_audio_assistant_system_prompt(tmp_path):
    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"RIFF-reference")
    payload = client.build_request(_args(reference_audio=str(reference)))
    messages = payload["input_params"]["input_request"]["messages"]
    system = messages[0]["content"]

    assert system[0]["text"] == "模仿输入音频中的声音特征。"
    assert system[1]["type"] == "audio_url"
    assert "面壁小钢炮" in system[2]["text"]


def test_client_fails_on_server_error_frame(monkeypatch):
    class Response:
        def __enter__(self):
            return iter([b'{"kind":"error","data":{"message":"bad video"}}\n'])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "urlopen", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(client, "parse_args", lambda _argv=None: _args())
    with pytest.raises(RuntimeError, match="bad video"):
        client.main([])


def test_client_requires_one_terminal_finish(monkeypatch):
    class Response:
        def __enter__(self):
            return iter([b'{"kind":"wait","data":{"output_text":"ok"}}\n'])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "urlopen", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(client, "parse_args", lambda _argv=None: _args())
    with pytest.raises(SystemExit, match="exactly one finish"):
        client.main([])


def test_client_rejects_any_frame_after_finish(monkeypatch):
    class Response:
        def __enter__(self):
            return iter([
                b'{"kind":"finish","data":{"full_output_text":"ok"}}\n',
                b'{"kind":"ack","data":{}}\n',
            ])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "urlopen", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(client, "parse_args", lambda _argv=None: _args())
    with pytest.raises(RuntimeError, match="must terminate"):
        client.main([])


def test_client_rejects_non_object_wait_data(monkeypatch):
    class Response:
        def __enter__(self):
            return iter([
                b'{"kind":"wait","data":[]}\n',
                b'{"kind":"finish","data":{"full_output_text":"ok"}}\n',
            ])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "urlopen", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(client, "parse_args", lambda _argv=None: _args())
    with pytest.raises(RuntimeError, match="non-object data"):
        client.main([])


def test_client_rejects_misaligned_or_zero_frame_pcm(monkeypatch, tmp_path):
    encoded = base64.b64encode(b"\x00").decode("ascii")

    class Response:
        def __enter__(self):
            return iter([
                json.dumps({
                    "kind": "wait",
                    "data": {"audio": {
                        "format": "pcm_s16le", "sample_rate": 24000,
                        "channels": 1, "bit_depth": 16, "data": encoded,
                    }},
                }).encode() + b"\n",
                b'{"kind":"finish","data":{"full_output_text":"ok"}}\n',
            ])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "urlopen", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(
        client,
        "parse_args",
        lambda _argv=None: _args(
            output_audio=str(tmp_path / "reply.wav"),
            result_json=str(tmp_path / "result.json"),
        ),
    )
    with pytest.raises(SystemExit, match="not aligned"):
        client.main([])
    assert not (tmp_path / "reply.wav").exists()
    assert not (tmp_path / "result.json").exists()
