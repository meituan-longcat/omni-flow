"""Real Rust HTTP owner contracts for diagnostic PCM/SSE byte projections."""
from contextlib import contextmanager
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time

import pytest

from omni_flow.utils.client.sync_http import NativeResponse, open_response


@contextmanager
def endpoint(body, *, content_type="audio/pcm", first=3, status=200):
    release, waiting, completed = threading.Event(), threading.Event(), threading.Event()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for key, value in (("X-Sample-Rate", "24000"), ("X-Channels", "1"), ("X-Bit-Depth", "16")):
                self.send_header(key, value)
            self.end_headers()
            try:
                self.wfile.write(body[:first])
                self.wfile.flush()
                waiting.set()
                release.wait(5)
                self.wfile.write(body[first:])
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                completed.set()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", release, waiting, completed, requests
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()


def diagnostic(name):
    root = Path(__file__).resolve().parents[3]
    path = root / ".agents/skills/omni-flow-performance-optimization/scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location("omni_diagnostic_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_read1_short_read_precedes_eof_and_mixed_read_keeps_all_bytes():
    body = bytes(range(128)) * 256
    with endpoint(body, first=10003) as (url, release, waiting, completed, _):
        with open_response(url, {}, framing="chunks", timeout=3) as response:
            assert response.read1(0) == b""
            first = response.read1(2)
            assert first == body[:2]
            assert waiting.wait(1) and not completed.is_set()
            release.set()
            assert first + response.read() == body
            assert response.row["terminal_ns"] <= response.row["drained_ns"]
        assert response._process.poll() == 0 and response._process.stdout.closed


def test_read1_early_renderer_close_joins_original_native_owner():
    with endpoint(b"x" * 262144, first=8192) as (url, release, waiting, _, _):
        response = open_response(url, {}, framing="chunks", timeout=3)
        assert response.read1(1) == b"x"
        assert waiting.wait(1)
        response.close()
        assert response._process.poll() is not None and response._process.stdout.closed
        release.set()


def test_tts_capture_uses_real_native_pcm_read1_and_keeps_sample_accounting(tmp_path, monkeypatch):
    capture = diagnostic("tts_capture_client")
    body = b"\x01\x00\x02\x00\x03\x00"
    original = NativeResponse.read1
    with endpoint(body, first=3) as (url, release, waiting, completed, requests):
        def read1(self, size=-1):
            value = original(self, size)
            if value and not release.is_set():
                assert waiting.wait(1) and not completed.is_set()
                release.set()
            return value
        monkeypatch.setattr(NativeResponse, "read1", read1)
        result = capture.run_qwen3_tts(url, tmp_path / "audio.wav", "hello", timeout=3)
    assert result.ok, result.error
    assert result.audio_bytes == len(body) and result.pcm_sha256 == hashlib.sha256(body).hexdigest()
    assert sum(row["bytes"] for row in result.events) == len(body)
    assert sum(row["new_complete_samples"] for row in result.events) == len(body) // 2
    assert result.completed_mono_ns >= result.started_mono_ns
    assert result.ttfa_ms is not None and result.ttfa_ms >= 0
    assert requests[0][0] == "/v1/audio/speech"
    assert requests[0][1]["session_id"] == result.session_id


def test_omni_capture_uses_current_offline_parser_with_observer_clock(monkeypatch):
    capture = diagnostic("validate_capture")
    def frame(value):
        return b"data: " + json.dumps(value).encode() + b"\n\n"
    pcm = b"\x01\x00\x02\x00"
    def audio(data):
        return {"choices": [{"delta": {"audio": dict(data=base64.b64encode(data).decode(),
            format="pcm_s16le", sample_rate=24000, channels=1, bit_depth=16)}}]}
    body = frame({"choices": [{"delta": {"content": "answer"}}]})
    body += frame(audio(pcm[:2])) + frame(audio(pcm[2:]))
    body += frame({"choices": [{"delta": {}, "finish_reason": "stop"}]}) + b"data: [DONE]\n\n"
    # The normal source assets are irrelevant to the transport contract; retain
    # the actual script/parser/HTTP owner while making its business bytes small.
    from omni_flow.ci.benchmark import openai_multimodal_request as request
    monkeypatch.setattr(request, "build_content", lambda *_args, **_kwargs: [{"type": "text", "text": "hello"}])
    with endpoint(body, content_type="text/event-stream", first=len(body)) as (url, release, _, _, requests):
        release.set()
        result = capture.run_qwen3_omni(url)
    assert result.ok, result.error
    assert result.text == "answer" and result.output_events == 2
    assert result.audio_bytes == len(pcm) and result.pcm_sha256 == hashlib.sha256(pcm).hexdigest()
    assert result.ttfa_ms is not None and result.ttfa_ms >= 0
    assert requests[0][0] == "/v1/chat/completions"


def test_chunks_http_error_remains_failure_with_real_native_drain():
    with endpoint(b"bad request", content_type="text/plain", first=11, status=400) as (url, release, _, _, _):
        release.set()
        with pytest.raises(RuntimeError, match="HTTP 400"):
            open_response(url, {}, framing="chunks", timeout=3)


def test_text_capture_uses_actual_native_batch_and_result_converter(tmp_path):
    capture = diagnostic("capture_text_client")
    def frame(value):
        return b"data: " + json.dumps(value).encode() + b"\n\n"
    first_frame = frame({"choices": [{"delta": {"content": "one"}}], "output_tokens": [1]})
    body = first_frame + frame({"choices": [{"delta": {"content": "two"}}], "output_tokens": [2]})
    body += frame({"choices": [{"delta": {}, "finish_reason": "length"}], "usage": {"completion_tokens": 2}})
    body += b"data: [DONE]\n\n"
    with endpoint(body, content_type="text/event-stream", first=len(first_frame)) as (url, release, waiting, _, requests):
        def _release_after_first():
            waiting.wait(5)
            time.sleep(0.01)
            release.set()
        releaser = threading.Thread(target=_release_after_first, daemon=True)
        releaser.start()
        results = capture.run_requests(url, [(7, "hello"), (9, "world")], 2, 3,
            model="declared-model", concurrency=2, directory=tmp_path / "native")
        releaser.join(timeout=5)
    assert [row.idx for row in results] == [7, 9]
    assert len({row.session_id for row in results}) == 2
    assert all(row.ok and row.n_tokens == 2 and row.output_events == 2 for row in results), results
    assert all(row.e2e_ms >= row.ttft_ms >= 0 and row.tpot_ms is not None for row in results)
    assert {request[1]["metadata"]["session_id"] for request in requests} == {row.session_id for row in results}
    assert (tmp_path / "native/events.json").is_file()
