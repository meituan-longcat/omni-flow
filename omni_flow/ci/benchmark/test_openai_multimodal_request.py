from __future__ import annotations

import base64
import io
import json
import wave

import pytest

from omni_flow.ci.benchmark.openai_multimodal_request import (
    build_content,
    validate_wav,
    read_audio_stream,
)


def test_build_content_keeps_all_modalities_and_text_last(tmp_path):
    files = {}
    for kind, suffix in (("image", ".png"), ("audio", ".wav"), ("video", ".mp4")):
        path = tmp_path / f"input{suffix}"
        path.write_bytes(kind.encode())
        files[kind] = str(path)
    content = build_content("prompt", **files)
    assert [item["type"] for item in content] == [
        "image_url", "audio_url", "video_url", "text"
    ]
    assert content[-1]["text"] == "prompt"


def test_validate_wav_rejects_empty_and_writes_decodable_audio(tmp_path):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(16000)
        destination.writeframes(b"\x01\x00" * 160)
    output = tmp_path / "reply.wav"
    report = validate_wav(base64.b64encode(stream.getvalue()).decode(), output)
    assert report["frames"] == 160
    assert output.is_file()


def _audio(frames):
    return {"audio": {"data": base64.b64encode(b"\0\0" * frames).decode(),
                      "format": "pcm_s16le", "sample_rate": 1000,
                      "channels": 1, "bit_depth": 16}}


def _read(events):
    now = [100.0]

    def stream():
        for elapsed, payload in events:
            now[0] = 100 + elapsed
            data = payload if isinstance(payload, str) else json.dumps(payload)
            yield f"data: {data}\n".encode()
            yield b"\n"

    return read_audio_stream(stream(), started=100.0, clock=lambda: now[0])


def _event(delta, finish=None):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def test_audio_timing_ignores_text_empty_audio_and_terminal_and_tracks_playback():
    result = _read([
        (0.1, _event({"content": "text before audio"})),
        (0.3, _event(_audio(0))),
        (0.5, _event(_audio(200))),
        (0.9, _event(_audio(100))),
        (1.0, _event(_audio(400))),
        (1.5, _event({}, "stop")),
        (1.5, "[DONE]"),
    ])
    timing = result["timing"]
    assert timing["first_text_received_ms"] == pytest.approx(100)
    assert timing["audio_ttft_ms"] == pytest.approx(500)
    assert timing["audio_tpot_ms"] == pytest.approx(250)
    assert timing["audio_gap_p95_ms"] == pytest.approx(385)
    assert timing["audio_gap_p99_ms"] == pytest.approx(397)
    assert timing["audio_gap_max_ms"] == pytest.approx(400)
    assert timing["audio_duration_ms"] == pytest.approx(700)
    assert timing["chunk_count"] == 3
    assert [r["interval_ms"] for r in timing["chunks"][1:]] == pytest.approx([400, 100])
    assert timing["playback_stall_count"] == 1
    assert timing["playback_stall_total_ms"] == pytest.approx(200)
    assert len(result["pcm"]) == 1400


def test_single_audio_chunk_has_no_measurable_tpot():
    result = _read([(0.2, _event(_audio(10))), (0.3, _event({}, "stop")), (0.3, "[DONE]")])
    assert result["timing"]["audio_tpot_ms"] is None
    assert result["timing"]["audio_gap_p95_ms"] is None
    assert result["timing"]["chunks"][0]["interval_ms"] is None


@pytest.mark.parametrize("events", [
    [(0.1, _event(_audio(10)))],
    [(0.1, {"error": {"message": "failed"}})],
    [(0.1, _event({}, "stop")), (0.2, _event(_audio(10))), (0.3, "[DONE]")],
    [(0.1, _event(_audio(10))), (0.2, _event({"audio": {**_audio(10)["audio"], "sample_rate": 2000}}))],
])
def test_incomplete_failed_or_inconsistent_audio_stream_is_rejected(events):
    with pytest.raises(ValueError):
        _read(events)


def test_shared_audio_timing_retains_empty_and_single_chunk_coverage():
    from omni_flow.ci.benchmark.audio_timing import AudioChunkTiming

    timing = AudioChunkTiming()
    assert timing.summary()["audio_ttft_ms"] is None
    assert timing.summary()["audio_request_mean_gap_ms"] is None
    timing.record(200, 100, 1000)
    summary = timing.summary()
    assert summary["audio_ttft_ms"] == 200
    assert summary["audio_interval_count"] == 0
    assert summary["audio_request_gap_p95_ms"] is None
    assert summary["chunks"][0]["sample_rate"] == 1000
    with pytest.raises(ValueError, match="monotonic"):
        timing.record(100, 100, 1000)
    assert timing.summary()["chunk_count"] == 1
