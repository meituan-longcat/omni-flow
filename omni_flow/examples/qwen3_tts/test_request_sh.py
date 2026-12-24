from __future__ import annotations

import io
import json
import os
import subprocess
import threading
import time
import wave
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


SCRIPT = Path(__file__).with_name("request.sh")
INSTALL_SCRIPT = Path(__file__).with_name("install.sh")
START_SCRIPT = Path(__file__).with_name("start.sh")


def test_install_uses_shared_onnxruntime() -> None:
    script = INSTALL_SCRIPT.read_text(encoding="utf-8")

    setup = (Path(__file__).resolve().parents[3] / "setup.py").read_text()
    assert "onnxruntime>=1.29.0" in setup
    assert "onnxruntime==" not in script
    assert "onnxruntime==1.17.3" not in script
    assert "numpy==1.26" not in script


def test_start_enables_faulthandler_before_ray() -> None:
    script = START_SCRIPT.read_text(encoding="utf-8")

    assert 'export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-1}"' in script


def _wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm)
    return output.getvalue()


@contextmanager
def _tts_server(*, body: bytes, headers: dict[str, str]):
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
            length = int(self.headers.get("Content-Length", "0"))
            requests.append(json.loads(self.rfile.read(length)))
            self.send_response(200)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            midpoint = max(1, len(body) // 2 - 1)
            self.wfile.write(body[:midpoint])
            self.wfile.flush()
            time.sleep(0.01)
            self.wfile.write(body[midpoint:])
            self.wfile.flush()

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _environment(port: int) -> dict[str, str]:
    environment = dict(os.environ)
    environment.update(
        {
            "OMNI_FLOW_TTS_HOST": "127.0.0.1",
            "OMNI_FLOW_TTS_PORT": str(port),
            "OMNI_FLOW_TTS_TIMEOUT_S": "5",
            "http_proxy": "http://127.0.0.1:9",
            "https_proxy": "http://127.0.0.1:9",
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "no_proxy": "",
            "NO_PROXY": "",
        }
    )
    return environment


def test_streaming_request_uses_environment_result_path(tmp_path: Path) -> None:
    pcm = b"\x01\x00" * 1200
    headers = {
        "Content-Type": "audio/pcm",
        "X-Sample-Rate": "12000",
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    with _tts_server(body=pcm, headers=headers) as (port, requests):
        output = tmp_path / "qwen.wav"
        result = tmp_path / "qwen.json"
        environment = _environment(port)
        environment.update(
            {
                "OMNI_FLOW_TTS_STREAM": "true",
                "OMNI_FLOW_TTS_RESULT_JSON": str(result),
            }
        )
        completed = subprocess.run(
            ["bash", str(SCRIPT), "test audio", str(output)],
            env=environment,
            text=True,
            capture_output=True,
            timeout=10,
        )

    assert completed.returncode == 0, completed.stderr
    assert requests[0]["model_family"] == "qwen3_tts"
    assert requests[0]["language"] == "Auto"
    assert requests[0]["stream"] is True
    assert requests[0]["max_new_tokens"] == 512
    with wave.open(str(output), "rb") as reader:
        assert reader.getframerate() == 12000
        assert reader.getnframes() == 1200
        assert reader.readframes(1200) == pcm
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["metrics"]["audio_duration_s"] == 0.1
    assert 0 <= report["metrics"]["ttfa_ms"] <= report["metrics"]["e2e_ms"]
    assert report["metrics"]["audio_rtf"] > 0
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_non_streaming_wav_has_no_fabricated_ttfa(tmp_path: Path) -> None:
    pcm = b"\x00\x00" * 1600
    wav = _wav_bytes(pcm, 16000)
    with _tts_server(body=wav, headers={"Content-Type": "audio/wav"}) as (
        port,
        requests,
    ):
        output = tmp_path / "offline.wav"
        result = tmp_path / "offline.json"
        completed = subprocess.run(
            ["bash", str(SCRIPT), "offline test", str(output), str(result)],
            env=_environment(port),
            text=True,
            capture_output=True,
            timeout=10,
        )

    assert completed.returncode == 0, completed.stderr
    assert requests[0]["stream"] is False
    assert requests[0]["response_format"] == "wav"
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["streaming"] is False
    assert report["metrics"]["audio_chunks"] == 1
    assert report["metrics"]["audio_duration_s"] == 0.1
    assert "ttfa_ms" not in report["metrics"]
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_request_forwards_explicit_language(tmp_path: Path) -> None:
    wav = _wav_bytes(b"\x00\x00" * 1600, 16000)
    with _tts_server(body=wav, headers={"Content-Type": "audio/wav"}) as (
        port,
        requests,
    ):
        environment = _environment(port)
        environment["OMNI_FLOW_TTS_LANGUAGE"] = "Chinese"
        completed = subprocess.run(
            ["bash", str(SCRIPT), "中文测试", str(tmp_path / "language.wav")],
            env=environment,
            text=True,
            capture_output=True,
            timeout=10,
        )

    assert completed.returncode == 0, completed.stderr
    assert requests[0]["language"] == "Chinese"


def test_sample_manifest_replaces_lone_surrogates_before_request(tmp_path: Path) -> None:
    manifest = tmp_path / "samples.json"
    manifest.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "sample_id": "invalid-unicode",
                        "text": "bad\udca7text",
                        "reference": "bad\udca7text",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    wav = _wav_bytes(b"\x00\x00" * 1600, 16000)
    with _tts_server(body=wav, headers={"Content-Type": "audio/wav"}) as (
        port,
        requests,
    ):
        environment = _environment(port)
        environment["OMNI_FLOW_TTS_SAMPLE_MANIFEST"] = str(manifest)
        # The shell handoff must remain lossless even with ASCII stdout.
        environment["PYTHONIOENCODING"] = "ascii"
        completed = subprocess.run(
            ["bash", str(SCRIPT), "fallback", str(tmp_path / "clean.wav")],
            env=environment,
            text=True,
            capture_output=True,
            timeout=10,
        )

    assert completed.returncode == 0, completed.stderr
    assert requests[0]["input"] == "bad\ufffdtext"
