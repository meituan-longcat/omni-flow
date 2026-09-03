from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from omni_flow.examples.llama_moe_asr import request_concurrent as client
from omni_flow.examples.llama_moe_asr.request_concurrent import (
    RoundResult,
    SessionResult,
    _wav_duration,
    run_one_round,
    summarize,
)


def test_structured_asr_summary_contains_tail_token_and_rtf_metrics():
    rounds = [
        RoundResult(
            session_id=f"s{index}",
            round_idx=0,
            audio="input.wav",
            ok=True,
            status=200,
            latency_s=latency,
            ttft_s=0.1,
            last_output_s=latency - 0.1,
            first_output_frame_token_count=1,
            token_count=5 + index,
            output_text="transcript",
            audio_duration_s=1.0,
        )
        for index, latency in enumerate((0.4, 0.6, 1.0))
    ]
    report = summarize(
        [SessionResult(round_.session_id, [round_]) for round_ in rounds],
        wall_s=1.5,
        mode="single",
    )
    assert report["passed"] is True
    assert report["statistics"]["e2e_ms"]["p99"] > 900
    assert report["statistics"]["ttft_ms"]["p50"] == 100
    assert report["statistics"]["tpot_ms"]["p50"] > 0
    assert report["statistics"]["output_tokens"]["p50"] == 6
    assert report["statistics"]["audio_rtf"]["p50"] == 0.6
    assert report["total_output_tokens"] == 18


def test_shared_ieee_float_fixture_has_duration_for_rtf():
    audio = Path(__file__).resolve().parents[1] / "longcat_next/assets/aud_qa.wav"
    assert _wav_duration(str(audio)) == 11.88


def test_direct_entrypoint_needs_no_pythonpath(tmp_path):
    script = Path(__file__).resolve().with_name("request_concurrent.py")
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


def test_session_reads_each_audio_duration_once_before_rounds(monkeypatch):
    duration_calls = []
    received_durations = []

    def _duration(path):
        duration_calls.append(path)
        return 3.0

    def _round(*args, audio_duration_s, **_kwargs):
        received_durations.append(audio_duration_s)
        return RoundResult(
            session_id=args[1],
            round_idx=args[2],
            audio=args[3],
            ok=True,
            status=200,
            latency_s=0.1,
            token_count=2,
            output_text="ok",
            audio_duration_s=audio_duration_s,
        )

    monkeypatch.setattr(client, "_wav_duration", _duration)
    monkeypatch.setattr(client, "run_one_round", _round)
    result = client.run_session(
        "http://unused",
        "session",
        ["same.wav", "same.wav"],
        [2, 2],
        0.0,
        1.0,
        1,
        1.0,
        [2],
        False,
        True,
        1.0,
        False,
        False,
    )

    assert result.ok is True
    assert duration_calls == ["same.wav"]
    assert received_durations == [3.0, 3.0]


class _Response:
    status = 200

    def __init__(self, lines):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def __iter__(self):
        return iter(self._lines)


@pytest.mark.parametrize(
    "lines",
    [
        [b"not-json\n", b'{"kind":"finish","data":{}}\n'],
        [b"[]\n", b'{"kind":"finish","data":{}}\n'],
        [b'{"kind":"unknown","data":{}}\n', b'{"kind":"finish","data":{}}\n'],
        [b'{"kind":"error","data":"decode failed"}\n', b'{"kind":"finish","data":{}}\n'],
        [b'{"kind":"wait","data":{"output_text":"partial"}}\n'],
        [b'{"kind":"finish","data":{"full_output_text":"ok"}}\n', b'{"kind":"finish","data":{}}\n'],
        [b'{"kind":"finish","data":{"full_output_text":"ok"}}\n', b'{"kind":"wait","data":{}}\n'],
    ],
)
def test_llama_concurrent_client_fails_closed(monkeypatch, lines):
    monkeypatch.setattr(
        "omni_flow.examples.llama_moe_asr.request_concurrent.urllib.request.urlopen",
        lambda *_args, **_kwargs: _Response(lines),
    )
    result = run_one_round(
        "http://127.0.0.1:1/request", "session", 0, "missing.wav",
        16, 0.0, 1.0, 1, 1.0, [2], False, True, 1.0,
    )
    assert result.ok is False
    assert result.error


def test_tpot_uses_last_output_and_batched_first_frame(monkeypatch):
    lines = [
        b'{"kind":"wait","data":{}}\n',
        b'{"kind":"wait","data":{"output_text":"ab","output_tokens":[1,2]}}\n',
        b'{"kind":"wait","data":{"output_text":"cde","output_tokens":[3,4,5]}}\n',
        b'{"kind":"finish","data":{"full_output_text":"abcde"}}\n',
    ]
    monkeypatch.setattr(
        client.urllib.request, "urlopen", lambda *_args, **_kwargs: _Response(lines)
    )
    timestamps = iter([10.0, 10.1, 10.16, 10.8])
    monkeypatch.setattr(
        client,
        "time",
        SimpleNamespace(perf_counter=lambda: next(timestamps)),
    )

    result = run_one_round(
        "http://unused/request", "session", 0, "missing.wav",
        16, 0.0, 1.0, 1, 1.0, [2], False, True, 1.0,
        audio_duration_s=None,
    )

    assert result.ok is True
    assert result.ttft_s == pytest.approx(0.1)
    assert result.last_output_s == pytest.approx(0.16)
    assert result.token_count == 5
    assert result.first_output_frame_token_count == 2
    assert result.tpot_s == pytest.approx(0.02)


def test_tpot_is_none_without_a_second_output_frame():
    result = RoundResult(
        session_id="single",
        round_idx=0,
        audio="input.wav",
        ok=True,
        status=200,
        latency_s=1.0,
        ttft_s=0.1,
        last_output_s=0.1,
        first_output_frame_token_count=2,
        token_count=2,
        output_text="ok",
    )
    assert result.tpot_s is None
