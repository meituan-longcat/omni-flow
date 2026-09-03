from __future__ import annotations

import asyncio
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import wave

import pytest

from omni_flow.examples.tools import asr_request_concurrent as client
from omni_flow.examples.tools.asr_request_concurrent import (
    audio_duration_seconds,
    metric_summary,
    output_token_count,
    validate_chunks,
)


def test_validate_chunks_rejects_error_even_after_partial_text():
    with pytest.raises(RuntimeError, match="backend failed"):
        validate_chunks([
            {"kind": "wait", "data": {"output_text": "partial"}},
            {"kind": "error", "data": "backend failed"},
        ])


def test_validate_chunks_requires_exactly_one_terminal_finish():
    with pytest.raises(RuntimeError, match="exactly one finish"):
        validate_chunks([{"kind": "wait", "data": {}}])
    with pytest.raises(RuntimeError, match="terminate"):
        validate_chunks([
            {"kind": "finish", "data": {}},
            {"kind": "wait", "data": {}},
        ])


def test_validate_chunks_rejects_non_object_and_unknown_kind():
    with pytest.raises(RuntimeError, match="must be an object"):
        validate_chunks([[], {"kind": "finish", "data": {}}])
    with pytest.raises(RuntimeError, match="unknown frame kind"):
        validate_chunks([
            {"kind": "mystery", "data": {}},
            {"kind": "finish", "data": {}},
        ])


def test_validate_chunks_accepts_complete_stream():
    validate_chunks([
        {"kind": "ack", "data": {}},
        {"kind": "wait", "data": {"output_text": "ok"}},
        {"kind": "finish", "data": {"full_output_text": "ok"}},
    ])


def test_token_metrics_prefer_exact_terminal_count():
    chunks = [
        {"kind": "wait", "data": {"output_tokens": [1]}},
        {"kind": "wait", "data": {"output_tokens": [2]}},
        {"kind": "finish", "data": {"full_output_tokens": [1, 2, 3]}},
    ]
    assert output_token_count(chunks) == 3
    summary = metric_summary(
        [{"ttft_ms": 10.0}, {"ttft_ms": 30.0}], "ttft_ms"
    )
    assert summary["p50"] == 20.0
    assert summary["p99"] > summary["p95"]


def test_empty_terminal_tokens_do_not_hide_wait_deltas():
    chunks = [
        {"kind": "wait", "data": {"output_tokens": [1, 2]}},
        {"kind": "finish", "data": {"output_tokens": []}},
    ]
    assert output_token_count(chunks) == 2


def test_tpot_uses_batched_first_frame_and_last_real_output():
    # The first output already contains two tokens. Only the following three
    # tokens belong in the 60 ms decode window denominator.
    assert client._stream_tpot_ms(
        [(100.0, 2), (160.0, 3)], total_tokens=5
    ) == 20.0
    assert client._stream_tpot_ms([(100.0, 2)], total_tokens=5) is None


def test_text_only_output_frame_counts_conservative_first_token():
    assert client._output_frame_token_count({"output_text": "hello"}) == 1
    assert client._output_frame_token_count({"output_text": ""}) == 0


def test_local_audio_duration_is_available_for_rtf(tmp_path):
    audio = tmp_path / "input.wav"
    with wave.open(str(audio), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(8000)
        destination.writeframes(b"\0\0" * 4000)
    assert audio_duration_seconds(str(audio)) == 0.5
    assert audio_duration_seconds(audio.resolve().as_uri()) == 0.5


def test_shared_ieee_float_audio_duration_is_available_for_rtf():
    audio = (
        Path(__file__).resolve().parents[1]
        / "longcat_next/assets/aud_qa.wav"
    )
    assert audio_duration_seconds(str(audio)) == pytest.approx(11.88)
    assert audio_duration_seconds(audio.as_uri()) == pytest.approx(11.88)


def test_manifest_style_direct_entrypoint_needs_no_pythonpath(tmp_path):
    script = Path(__file__).resolve().with_name("asr_request_concurrent.py")
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_main_async_reads_audio_duration_once_before_concurrent_requests(
    monkeypatch,
):
    duration_calls = []
    request_durations = []

    def _duration(audio):
        duration_calls.append(audio)
        return 2.0

    async def _request(
        _session, _url, _audio, _language, _timeout, audio_duration_s
    ):
        request_durations.append(audio_duration_s)
        return {
            "passed": True,
            "transcript": "ok",
            "e2e_ms": 10.0,
            "ttft_ms": 2.0,
            "tpot_ms": 1.0,
            "output_tokens": 2,
            "audio_duration_s": audio_duration_s,
            "rtf": 0.005,
            "error": None,
        }

    monkeypatch.setattr(client, "normalize_audio_url", lambda value: value)
    monkeypatch.setattr(client, "audio_duration_seconds", _duration)
    monkeypatch.setattr(client, "one_request", _request)
    report = asyncio.run(
        client.main_async(
            SimpleNamespace(
                audio="fixture.wav",
                concurrency=2,
                timeout=1.0,
                requests=4,
                url="http://unused",
                language="en",
                output=None,
            )
        )
    )

    assert report["passed"] is True
    assert duration_calls == ["fixture.wav"]
    assert request_durations == [2.0] * 4
