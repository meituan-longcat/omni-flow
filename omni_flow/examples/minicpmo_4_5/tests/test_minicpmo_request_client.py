from __future__ import annotations

import argparse
import base64
import json

import pytest

from omni_flow.examples.minicpmo_4_5 import request as client


def _args(**overrides) -> argparse.Namespace:
    values = {
        "url": "http://127.0.0.1:8183/v1/chat/completions",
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
        "text_catalog": None,
        "reference": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _sse(data):
    content = data.get("output_text")
    if content is None:
        content = [{"type": "omni_event", "name": key, "data": value}
                   for key, value in data.items()]
    return b"data: " + json.dumps({"choices": [{"delta": {"content": content}}]}).encode() + b"\n\n"


_DONE = b"data: [DONE]\n\n"


def _response(lines):
    from omni_flow.utils.client.sync_http import NativeResponse
    events = [dict(observed_ns=100_000_000+index*1_000_000,
                   data_base64=base64.b64encode(line[6:].strip()).decode())
              for index, line in enumerate(lines)]
    return NativeResponse(dict(status=200, error=None, start_ns=0,
        terminal_ns=200_000_000, drained_ns=200_000_000, events=events), "sse")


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
            return _response([b'data: {"error":{"message":"bad video"}}\n\n', _DONE])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "open_response", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(client, "parse_args", lambda _argv=None: _args())
    # Shared native SSE validation rejects the error before result projection.
    with pytest.raises(ValueError, match="bad video"):
        client.main([])


def test_client_requires_one_terminal_finish(monkeypatch):
    class Response:
        def __enter__(self):
            return _response([_sse({"output_text": "ok"})])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "open_response", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(client, "parse_args", lambda _argv=None: _args())
    with pytest.raises(ValueError, match="without \\[DONE\\]"):
        client.main([])


def test_client_rejects_any_frame_after_finish(monkeypatch):
    class Response:
        def __enter__(self):
            return _response([
                _DONE,
                _sse({"output_text": "late"}),
            ])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "open_response", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(client, "parse_args", lambda _argv=None: _args())
    with pytest.raises(ValueError, match="after SSE"):
        client.main([])


def test_client_rejects_non_object_sse_event(monkeypatch):
    class Response:
        def __enter__(self):
            return _response([
                b"data: []\n\n",
                _DONE,
            ])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "open_response", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(client, "parse_args", lambda _argv=None: _args())
    with pytest.raises(ValueError, match="event must be an object"):
        client.main([])


def test_client_rejects_misaligned_or_zero_frame_pcm(monkeypatch, tmp_path):
    encoded = base64.b64encode(b"\x00").decode("ascii")

    class Response:
        def __enter__(self):
            return _response([
                _sse({"audio": {
                        "format": "pcm_s16le", "sample_rate": 24000,
                        "channels": 1, "bit_depth": 16, "data": encoded,
                    }}),
                _DONE,
            ])

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(client, "open_response", lambda *_args, **_kwargs: Response())
    monkeypatch.setattr(
        client,
        "parse_args",
        lambda _argv=None: _args(
            output_audio=str(tmp_path / "reply.wav"),
            result_json=str(tmp_path / "result.json"),
        ),
    )
    with pytest.raises(SystemExit, match="incomplete sample frame"):
        client.main([])
    assert not (tmp_path / "reply.wav").exists()
    assert not (tmp_path / "result.json").exists()


def test_audio_timing_uses_native_pcm_arrivals_and_excludes_encoding(monkeypatch, tmp_path):
    import wave
    from omni_flow.utils.client.sync_http import NativeResponse

    def audio(frames):
        return {"audio": {"format": "pcm_s16le", "sample_rate": 1000,
                          "channels": 1, "bit_depth": 16,
                          "data": base64.b64encode(b"\0\0" * frames).decode()}}
    row = dict(status=200, error=None, start_ns=102_000_000_000,
               terminal_ns=102_600_000_000, drained_ns=102_600_000_000, events=[])
    for elapsed, data in [(0.1, {"output_text": "hello"}), (0.2, audio(0)),
                           (0.3, audio(100)), (0.5, audio(200)), (0.6, None)]:
        if data is None:
            row["events"].append(dict(observed_ns=row["start_ns"]+round(elapsed*1e9),
                data_base64=base64.b64encode(b'{"choices":[{"delta":{},"finish_reason":"stop"}]}').decode()))
        event = _sse(data)[6:].strip() if data is not None else b"[DONE]"
        row["events"].append(dict(observed_ns=row["start_ns"]+round(elapsed*1e9),
                                  data_base64=base64.b64encode(event).decode()))
    output, result = tmp_path / "reply.wav", tmp_path / "client.json"
    monkeypatch.setattr(client, "open_response", lambda *_args, **_kwargs: NativeResponse(row, "sse"))
    monkeypatch.setattr(client, "parse_args", lambda _argv=None: _args(
        output_audio=str(output), result_json=str(result), text_catalog=None, reference=None,
    ))
    assert client.main([]) == 0
    payload = json.loads(result.read_text())
    timing = payload["audio_timing"]
    assert timing["audio_ttft_ms"] == pytest.approx(300)
    assert timing["audio_request_mean_gap_ms"] == pytest.approx(200)
    assert timing["audio_request_gap_p95_ms"] == pytest.approx(200)
    assert timing["playback_stall_total_ms"] == pytest.approx(100)
    assert timing["chunk_count"] == 2
    assert [row["duration_ms"] for row in timing["chunks"]] == [100, 200]
    assert payload["text"] == "hello"
    assert payload["e2e_ms"] == pytest.approx(600)
    with wave.open(str(output), "rb") as wav:
        assert wav.readframes(300) == b"\0\0" * 300
