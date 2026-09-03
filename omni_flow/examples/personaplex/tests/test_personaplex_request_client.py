from __future__ import annotations

import asyncio
import base64
import json
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import numpy as np
import pytest

from omni_flow.examples.personaplex import request
from omni_flow.examples.personaplex.request import FRAME_SAMPLES, SAMPLE_RATE, print_timing


SHARED_AUDIO = Path(__file__).parents[2] / "longcat_next" / "assets"


def _write_pcm16_wav(
    path: Path, *, sample_rate: int, channels: int, frame_count: int
) -> None:
    values = np.linspace(
        -8192,
        8192,
        max(0, frame_count * channels),
        dtype=np.int16,
    )
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(values.astype("<i2", copy=False).tobytes())


def test_load_input_decodes_real_ieee_float_asset_as_protocol_pcm():
    pcm = request.load_input(
        SHARED_AUDIO / "aud_qa.wav",
        input_format="wav",
        strict_sample_rate=True,
    )

    assert pcm.dtype == np.float32
    assert pcm.ndim == 1
    assert pcm.flags.c_contiguous
    assert pcm.size == 285_120
    assert np.isfinite(pcm).all()
    assert np.any(pcm != 0)


def test_load_input_downmixes_multichannel_wav(tmp_path):
    path = tmp_path / "stereo.wav"
    _write_pcm16_wav(path, sample_rate=SAMPLE_RATE, channels=2, frame_count=32)

    pcm = request.load_input(path, input_format="wav", strict_sample_rate=True)
    assert pcm.shape == (32,)
    assert pcm.dtype == np.float32
    assert pcm.flags.c_contiguous
    assert np.isfinite(pcm).all()


def test_load_input_strict_rate_rejects_and_default_resamples(tmp_path):
    path = tmp_path / "16khz.wav"
    _write_pcm16_wav(path, sample_rate=16_000, channels=1, frame_count=160)

    with pytest.raises(ValueError, match="must be 24000 Hz; got 16000 Hz"):
        request.load_input(path, input_format="wav", strict_sample_rate=True)

    pcm = request.load_input(path, input_format="wav", strict_sample_rate=False)
    assert pcm.dtype == np.float32
    assert pcm.flags.c_contiguous
    assert pcm.size == 240


def test_load_input_rejects_empty_wav_and_raw_audio(tmp_path):
    wav_path = tmp_path / "empty.wav"
    _write_pcm16_wav(wav_path, sample_rate=SAMPLE_RATE, channels=1, frame_count=0)
    raw_path = tmp_path / "empty.f32le"
    raw_path.touch()

    with pytest.raises(ValueError, match="empty|no audio"):
        request.load_input(wav_path, input_format="wav", strict_sample_rate=True)
    with pytest.raises(ValueError, match="input audio is empty"):
        request.load_input(raw_path, input_format="f32le", strict_sample_rate=True)


def test_print_timing_reports_duplex_milestones_and_rtf(capsys):
    print_timing(
        {
            "request_started": 10.0,
            "connected": 10.01,
            "hello": 10.02,
            "first_text": 10.10,
            "first_audio": 10.20,
            "committed": 11.0,
            "flush_done": 12.5,
            "request_finished": 12.5,
            "frames_done": 12,
            "frames_sent": 11,
        },
        input_seconds=1.0,
    )
    output = capsys.readouterr().err
    assert "first_text=100.0ms" in output
    assert "post_commit_drain=1500.0ms" in output
    assert "rtf=2.50x" in output
    assert "graph_frames=12 input_frames=11" in output


class _Message:
    def __init__(self, event):
        self.type = aiohttp.WSMsgType.TEXT
        self.data = json.dumps(event)


class _WebSocket:
    def __init__(self, events, *, remain_open=False):
        self.events = iter(_Message(event) for event in events)
        self.remain_open = remain_open
        self.sent = []
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self.closed = True

    async def receive_json(self, *, timeout):
        assert timeout > 0
        return {
            "type": "session.created",
            "sample_rate": SAMPLE_RATE,
            "frame_samples": FRAME_SAMPLES,
        }

    async def send_json(self, value):
        self.sent.append(value)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.events)
        except StopIteration as error:
            if self.remain_open:
                await asyncio.Event().wait()
            raise StopAsyncIteration from error

    def exception(self):
        return None


class _ClientSession:
    def __init__(self, websocket, *, timeout):
        self.websocket = websocket
        self.timeout = timeout

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    def ws_connect(self, *_args, **_kwargs):
        return self.websocket


def _args():
    return SimpleNamespace(
        session_id="session-1",
        generation_id="generation-1",
        url="ws://127.0.0.1:8181/v1/realtime",
        connect_timeout=2.0,
        request_timeout=5.0,
        post_flush_grace=0.01,
        persona="helpful",
        voice="voice.pt",
        pace=False,
        raw_events=False,
    )


def test_post_flush_grace_is_optional_and_configurable():
    defaults = request.parse_args(["--input", "mock.wav"])
    configured = request.parse_args(
        ["--input", "mock.wav", "--post-flush-grace", "0.75"]
    )

    assert defaults.post_flush_grace == 0.25
    assert configured.post_flush_grace == 0.75


def test_output_text_reference_requires_nonempty_text_contract():
    with pytest.raises(SystemExit):
        request.parse_args(["--input", "mock.wav", "--reference-from-output-text"])

    configured = request.parse_args(
        [
            "--input",
            "mock.wav",
            "--require-text",
            "--reference-from-output-text",
        ]
    )

    assert configured.reference_from_output_text is True
    assert configured.reference is None


def test_mock_websocket_records_only_observed_duplex_metrics(monkeypatch):
    output = np.linspace(-0.1, 0.1, 240, dtype="<f4")
    websocket = _WebSocket([
        {"type": "response.text.delta", "text": "hello"},
        {
            "type": "response.audio.delta",
            "format": "pcm_f32le",
            "sample_rate": SAMPLE_RATE,
            "audio": base64.b64encode(output.tobytes()).decode("ascii"),
        },
        {"type": "response.frame.done", "operation": "frame"},
        {"type": "response.frame.done", "operation": "frame"},
        {"type": "response.frame.done", "operation": "flush"},
    ])
    monkeypatch.setattr(
        request.aiohttp,
        "ClientSession",
        lambda *, timeout: _ClientSession(websocket, timeout=timeout),
    )
    timing = {"request_started": time.perf_counter()}

    audio, text = asyncio.run(
        request.converse(_args(), np.zeros(FRAME_SAMPLES, dtype=np.float32), timing)
    )
    timing["request_finished"] = time.perf_counter()
    payload = request.result_payload(
        timing,
        input_samples=FRAME_SAMPLES,
        output_path=Path("reply.wav"),
        passed=True,
        error=None,
    )

    assert text == "hello"
    assert np.array_equal(audio, output)
    assert timing["frames_sent"] == 1
    assert timing["frames_done"] == 3
    assert timing["generated_frames_done"] == 2
    assert payload["metrics"]["output_audio_frames"] == 1
    assert payload["metrics"]["output_audio_samples"] == output.size
    assert payload["metrics"]["output_audio_duration_s"] == output.size / SAMPLE_RATE
    assert payload["metrics"]["text_length_chars"] == 5
    assert payload["metrics"]["ttfa_ms"] >= 0
    assert payload["metrics"]["e2e_ms"] >= payload["metrics"]["ttfa_ms"]
    assert payload["metrics"]["observed_frame_period_ms"] >= 0
    assert payload["metrics"]["observed_frame_rate_hz"] > 0
    assert "transport and scheduling overhead" in payload["measurement_policy"][
        "observed_frame_cadence"
    ]
    assert all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in payload["metrics"].values()
    )
    assert any(item["type"] == "input_audio_buffer.commit" for item in websocket.sent)


def _install_websocket(monkeypatch, events, *, remain_open=False):
    websocket = _WebSocket(events, remain_open=remain_open)
    monkeypatch.setattr(
        request.aiohttp,
        "ClientSession",
        lambda *, timeout: _ClientSession(websocket, timeout=timeout),
    )
    return websocket


def test_protocol_accepts_session_update_and_open_socket_after_flush(monkeypatch):
    websocket = _install_websocket(
        monkeypatch,
        [
            {"type": "session.updated", "persona": "helpful", "voice": "voice.pt"},
            {"type": "response.frame.done", "operation": "open"},
            {"type": "response.frame.done", "operation": "flush"},
        ],
        remain_open=True,
    )

    audio, text = asyncio.run(
        request.converse(_args(), np.zeros(FRAME_SAMPLES, dtype=np.float32))
    )

    assert audio.size == 0
    assert text == ""
    assert websocket.closed is True


def test_protocol_rejects_unknown_event_before_flush(monkeypatch):
    websocket = _install_websocket(
        monkeypatch,
        [{"type": "response.future.delta", "value": "unsupported"}],
    )

    try:
        asyncio.run(
            request.converse(_args(), np.zeros(FRAME_SAMPLES, dtype=np.float32))
        )
    except RuntimeError as exc:
        assert "unexpected server event type" in str(exc)
    else:
        raise AssertionError("unknown server event must fail closed")

    assert {"type": "response.cancel"} in websocket.sent


def test_protocol_rejects_error_during_post_flush_grace(monkeypatch):
    websocket = _install_websocket(
        monkeypatch,
        [
            {"type": "response.frame.done", "operation": "flush"},
            {"type": "error", "message": "late graph failure"},
        ],
    )

    try:
        asyncio.run(
            request.converse(_args(), np.zeros(FRAME_SAMPLES, dtype=np.float32))
        )
    except RuntimeError as exc:
        assert "late graph failure" in str(exc)
    else:
        raise AssertionError("post-flush error must fail the request")

    assert {"type": "response.cancel"} in websocket.sent


def test_protocol_rejects_unknown_event_during_post_flush_grace(monkeypatch):
    _install_websocket(
        monkeypatch,
        [
            {"type": "response.frame.done", "operation": "flush"},
            {"type": "response.unexpected.done"},
        ],
    )

    try:
        asyncio.run(
            request.converse(_args(), np.zeros(FRAME_SAMPLES, dtype=np.float32))
        )
    except RuntimeError as exc:
        assert "unexpected server event type" in str(exc)
    else:
        raise AssertionError("post-flush unknown event must fail closed")


def test_protocol_accepts_legal_events_during_post_flush_grace(monkeypatch):
    output = np.linspace(-0.1, 0.1, 16, dtype="<f4")
    _install_websocket(
        monkeypatch,
        [
            {"type": "response.frame.done", "operation": "flush"},
            {"type": "session.updated", "persona": "helpful", "voice": "voice.pt"},
            {"type": "response.text.delta", "text": "late"},
            {
                "type": "response.audio.delta",
                "format": "pcm_f32le",
                "sample_rate": SAMPLE_RATE,
                "audio": base64.b64encode(output.tobytes()).decode("ascii"),
            },
            {"type": "response.frame.done", "operation": "reset"},
        ],
    )

    audio, text = asyncio.run(
        request.converse(_args(), np.zeros(FRAME_SAMPLES, dtype=np.float32))
    )

    assert np.array_equal(audio, output)
    assert text == "late"


def test_protocol_rejects_invalid_frame_done_operation(monkeypatch):
    _install_websocket(
        monkeypatch,
        [{"type": "response.frame.done", "operation": "future-operation"}],
    )

    try:
        asyncio.run(
            request.converse(_args(), np.zeros(FRAME_SAMPLES, dtype=np.float32))
        )
    except RuntimeError as exc:
        assert "invalid operation" in str(exc)
    else:
        raise AssertionError("invalid frame operation must fail closed")


def test_main_atomically_writes_success_result_json(tmp_path, monkeypatch):
    async def fake_converse(_args, _pcm, timing):
        timing.update({
            "first_audio": time.perf_counter(),
            "committed": time.perf_counter(),
            "flush_done": time.perf_counter(),
            "frames_sent": 1,
            "frames_done": 1,
            "output_audio_frames": 1,
            "output_audio_samples": 240,
            "text_length_chars": 2,
        })
        return np.ones(240, dtype=np.float32) * 0.1, "ok"

    monkeypatch.setattr(
        request,
        "load_input",
        lambda *_args, **_kwargs: np.zeros(FRAME_SAMPLES, dtype=np.float32),
    )
    monkeypatch.setattr(request, "converse", fake_converse)
    result_json = tmp_path / "metrics.json"
    output = tmp_path / "reply.wav"

    result = request.main([
        "--input", str(tmp_path / "mock.wav"),
        "--output", str(output),
        "--result-json", str(result_json),
        "--tail-seconds", "0",
        "--no-pace",
    ])

    payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert result == 0
    assert payload["passed"] is True
    assert payload["error"] is None
    assert payload["metrics"]["ttfa_ms"] >= 0
    assert payload["metrics"]["output_audio_frames"] == 1
    assert output.is_file()
    assert not list(tmp_path.glob(".metrics.json.*.tmp"))


def test_main_atomically_writes_failure_with_no_fabricated_ttfa(tmp_path, monkeypatch):
    async def failed_converse(_args, _pcm, timing):
        timing.update({"frames_sent": 1, "frames_done": 0})
        raise RuntimeError("mock websocket failure")

    monkeypatch.setattr(
        request,
        "load_input",
        lambda *_args, **_kwargs: np.zeros(FRAME_SAMPLES, dtype=np.float32),
    )
    monkeypatch.setattr(request, "converse", failed_converse)
    result_json = tmp_path / "failed.json"

    result = request.main([
        "--input", str(tmp_path / "mock.wav"),
        "--output", str(tmp_path / "reply.wav"),
        "--result-json", str(result_json),
        "--tail-seconds", "0",
        "--no-pace",
    ])

    payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert result == 1
    assert payload["passed"] is False
    assert "mock websocket failure" in payload["error"]
    assert payload["metrics"]["input_frames_sent"] == 1
    assert "ttfa_ms" not in payload["metrics"]
    assert not list(tmp_path.glob(".failed.json.*.tmp"))


def test_main_require_text_rejects_audio_only_response(tmp_path, monkeypatch):
    async def audio_only(_args, _pcm, timing):
        timing.update({
            "first_audio": time.perf_counter(),
            "output_audio_frames": 1,
            "output_audio_samples": 240,
        })
        return np.ones(240, dtype=np.float32) * 0.1, "   "

    monkeypatch.setattr(
        request,
        "load_input",
        lambda *_args, **_kwargs: np.zeros(FRAME_SAMPLES, dtype=np.float32),
    )
    monkeypatch.setattr(request, "converse", audio_only)
    result_json = tmp_path / "audio-only.json"

    result = request.main([
        "--input", str(tmp_path / "mock.wav"),
        "--output", str(tmp_path / "reply.wav"),
        "--result-json", str(result_json),
        "--require-text",
        "--tail-seconds", "0",
        "--no-pace",
    ])

    payload = json.loads(result_json.read_text(encoding="utf-8"))
    assert result == 1
    assert payload["passed"] is False
    assert payload["metrics"]["text_length_chars"] == 0
    assert "no output text" in payload["error"]
    assert not (tmp_path / "reply.wav").exists()
