from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import wave
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


SCRIPT = Path(__file__).with_name("request.sh")


@contextmanager
def _tts_server(*, status: int, body: bytes, headers: dict[str, str]):
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
            length = int(self.headers.get("Content-Length", "0"))
            requests.append(json.loads(self.rfile.read(length)))
            self.send_response(status)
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
            "OMNI_FLOW_TTS_STREAM": "1",
            "OMNI_FLOW_TTS_STREAM_FORMAT": "audio",
            "OMNI_FLOW_TTS_TIMEOUT_S": "5",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    return environment


def test_streaming_request_writes_valid_wav_and_real_metrics(tmp_path: Path) -> None:
    pcm = b"\x00\x00" * 800
    headers = {
        "Content-Type": "audio/pcm",
        "X-Sample-Rate": "8000",
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    with _tts_server(status=200, body=pcm, headers=headers) as (port, requests):
        output = tmp_path / "fish.wav"
        result = tmp_path / "fish.json"
        completed = subprocess.run(
            ["bash", str(SCRIPT), "test audio", str(output), str(result)],
            env=_environment(port),
            text=True,
            capture_output=True,
            timeout=10,
        )

    assert completed.returncode == 0, completed.stderr
    assert requests[0]["model_family"] == "fish_speech"
    assert requests[0]["stream"] is True
    assert requests[0]["response_format"] == "pcm"
    with wave.open(str(output), "rb") as reader:
        assert reader.getframerate() == 8000
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.getnframes() == 800
        assert reader.readframes(800) == pcm
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["success_count"] == 1
    assert report["failure_count"] == 0
    assert report["streaming"] is True
    assert report["metrics"]["audio_duration_s"] == 0.1
    assert report["metrics"]["audio_bytes"] == len(pcm)
    assert report["metrics"]["audio_file_bytes"] == output.stat().st_size
    assert report["metrics"]["audio_chunks"] >= 1
    assert 0 <= report["metrics"]["ttfa_ms"] <= report["metrics"]["e2e_ms"]
    assert report["metrics"]["audio_rtf"] > 0
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_catalog_selects_a_distinct_request_prompt_and_records_it(
    tmp_path: Path,
) -> None:
    catalog = tmp_path / "prompts.txt"
    catalog.write_text("第一条测试文本。\n第二条不同的测试文本。\n", encoding="utf-8")
    pcm = b"\x00\x00" * 80
    headers = {
        "Content-Type": "audio/pcm",
        "X-Sample-Rate": "8000",
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    with _tts_server(status=200, body=pcm, headers=headers) as (port, requests):
        request_dir = tmp_path / "request-000001"
        output = request_dir / "fish.wav"
        result = request_dir / "metrics.json"
        environment = _environment(port)
        environment.update(
            {
                "OMNI_FLOW_TTS_TEXT_CATALOG": str(catalog),
                "OMNI_STRESS_REQUEST_ID": "1",
            }
        )
        completed = subprocess.run(
            ["bash", str(SCRIPT), "fallback", str(output), str(result)],
            env=environment,
            text=True,
            capture_output=True,
            timeout=10,
        )

    assert completed.returncode == 0, completed.stderr
    assert requests[0]["input"] == "第二条不同的测试文本。"
    recorded = (request_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    assert recorded == requests[0]["input"]


def test_failure_is_nonzero_and_writes_failure_report(tmp_path: Path) -> None:
    with _tts_server(
        status=500,
        body=b"synthetic failure",
        headers={"Content-Type": "text/plain"},
    ) as (port, _):
        output = tmp_path / "fish.wav"
        result = tmp_path / "failure.json"
        environment = _environment(port)
        environment["OMNI_FLOW_TTS_RESULT_JSON"] = str(result)
        completed = subprocess.run(
            ["bash", str(SCRIPT), "test audio", str(output)],
            env=environment,
            text=True,
            capture_output=True,
            timeout=10,
        )

    assert completed.returncode != 0
    assert not output.exists()
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["success_count"] == 0
    assert report["failure_count"] == 1
    assert report["metrics"]["e2e_ms"] >= 0
    assert "ttfa_ms" not in report["metrics"]
    assert "HTTP 500" in report["errors"][0]
    assert not list(tmp_path.glob(".*.tmp.*"))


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
    pcm = b"\x00\x00" * 80
    headers = {
        "Content-Type": "audio/pcm",
        "X-Sample-Rate": "8000",
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    with _tts_server(status=200, body=pcm, headers=headers) as (port, requests):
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


def test_command_stress_separates_warmup_and_extracts_tts_metrics(
    tmp_path: Path,
) -> None:
    pcm = b"\x00\x00" * 800
    headers = {
        "Content-Type": "audio/pcm",
        "X-Sample-Rate": "8000",
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    repository = Path(__file__).parents[3]
    stress = repository / "omni_flow/ci/benchmark/command_stress.py"
    performance = tmp_path / "performance.json"
    with _tts_server(status=200, body=pcm, headers=headers) as (port, requests):
        completed = subprocess.run(
            [
                sys.executable,
                str(stress),
                "--prepare",
                "omni_flow.ci.benchmark.tts.native:prepare_cli",
                "--prepare-options",
                '{"request_config":"omni_flow/examples/fish_speech_s2_pro/ci/cases/speech_client.json"}',
                "--requests",
                "2",
                "--concurrency",
                "2",
                "--warmup",
                "1",
                "--command-timeout-s",
                "5",
                "--output",
                str(performance),
                "--require-stdout",
                "--require-file",
                "{request_dir}/fish.wav",
                "--metrics-file",
                "{request_dir}/metrics.json",
                "--metric",
                "ttfa_ms=metrics.ttfa_ms",
                "--metric",
                "e2e_ms=metrics.e2e_ms",
                "--metric",
                "audio_rtf=metrics.audio_rtf",
                "--metric",
                "audio_duration_s=metrics.audio_duration_s",
                "--env",
                f"OMNI_FLOW_TTS_PORT={port}",
                "--env",
                "OMNI_FLOW_TTS_HOST=127.0.0.1",
                "--env",
                "OMNI_FLOW_TTS_STREAM=1",
                "--env",
                "OMNI_FLOW_TTS_STREAM_FORMAT=audio",
                "--",
                "bash",
                str(SCRIPT),
                "stress test",
                "{request_dir}/fish.wav",
                "{request_dir}/metrics.json",
            ],
            cwd=repository,
            env=_environment(port),
            text=True,
            capture_output=True,
            timeout=20,
        )

    assert completed.returncode == 0, completed.stderr
    assert len(requests) == 3
    report = json.loads(performance.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["warmup"] == 1
    assert report["warmup_success_count"] == 1
    assert report["count"] == 2
    assert report["success_count"] == 2
    assert report["measurement_policy"]["warmup_excluded_from_samples"] is True
    for metric in ("ttfa_ms", "e2e_ms", "audio_rtf", "audio_duration_s"):
        assert report[metric]["count"] == 2
        assert {"p50", "p95", "p99"} <= report[metric].keys()
    assert "output_tokens" not in report
    assert "tpot_ms" not in report
