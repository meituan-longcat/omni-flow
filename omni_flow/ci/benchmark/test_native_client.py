"""Real socket tests of the compiled Rust owner, rather than Python mock IO."""
from __future__ import annotations
import json
import base64
import io
import socket
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time
import wave
from argparse import Namespace

import pytest
from omni_flow.utils.client import batch as native_client


@pytest.fixture
def endpoint():
    calls = []
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *_):
            pass
        def do_GET(self):
            data = b'{"data":[{"id":"fixture"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_POST(self):
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            incoming = self.rfile.read(int(self.headers["Content-Length"]))
            payload = {"mode": "json"} if self.headers.get("Content-Type", "").startswith("multipart/") else json.loads(incoming)
            with lock:
                calls.append((payload, self.client_address, time.monotonic()))
            mode = payload.get("mode", "stream")
            speech_format = payload.get("response_format")
            generation = (payload.get("omni_input") or {}).get("diffusion_params")
            if mode == "stall":
                time.sleep(.15)
            if generation:
                from PIL import Image
                memory = io.BytesIO()
                Image.new("RGB", (generation["width"],generation["height"]), "red").save(memory, format="PNG")
                url = "data:image/png;base64,"+base64.b64encode(memory.getvalue()).decode()
                output = {"choices":[{"delta":{"content":[{"type":"image_url","image_url":{"url":url}}]}}]}
                data = b"data: "+json.dumps(output).encode()+b"\n\ndata: [DONE]\n\n"
            elif speech_format:
                data = b"\x01\0"*320
                if speech_format == "wav":
                    memory = io.BytesIO()
                    with wave.open(memory, "wb") as writer:
                        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        writer.writeframes(data)
                    data = memory.getvalue()
            elif mode == "json":
                data = json.dumps({"text": "hello"}).encode()
            elif mode == "empty":
                data = b'data: [DONE]\n\n'
            else:
                data = b': heartbeat\n\ndata: {"choices":[{"delta":{"content":"hello"}}],"usage":{"completion_tokens":2}}\n\n'
                data += b'data: {"choices":[{"delta":{"content":" world"}}],"usage":{"completion_tokens":3}}\n\n'
                if mode != "truncated":
                    data += b'data: [DONE]\n\n'
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            if speech_format == "pcm":
                self.send_header("Content-Type", "audio/pcm")
                self.send_header("X-Sample-Rate", "16000")
                self.send_header("X-Channels", "1")
                self.send_header("X-Bit-Depth", "16")
            self.end_headers()
            try:
                # Send distinct application events with a real output gap.
                fragments = [data[:320], data[320:]] if speech_format else data.splitlines(keepends=True)
                for part in fragments:
                    self.wfile.write(part)
                    self.wfile.flush()
                    time.sleep(.002)
            except (BrokenPipeError, ConnectionResetError):
                pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/requests", calls
    server.shutdown()
    server.server_close()
    thread.join()


def spec(url, mode="stream"):
    return native_client.http_spec(url, {"mode": mode})


def test_real_native_batch_warmup_reuses_connections_and_clocks(endpoint, tmp_path):
    url, calls = endpoint
    report = native_client.run_batch([spec(url) for _ in range(8)], [spec(url) for _ in range(4)],
        concurrency=2, warmup_concurrency=2, timeout_s=2, directory=tmp_path / "native")
    assert report["passed"], report
    assert len(calls) == 12
    assert len({address for _, address, _ in calls}) == 2  # Same owners across phases.
    assert max(row["drained_ns"] for row in report["warmup"]) <= report["measured_started_ns"]
    assert report["measured_drained_ns"] >= max(row["drained_ns"] for row in report["requests"])
    for row in report["requests"]:
        assert row["start_ns"] <= row["headers_ns"] <= row["terminal_ns"] <= row["drained_ns"]
        result = native_client.openai_result(row)
        assert result["prediction"] == "hello world"
        assert result["output_tokens"] == 3
        assert result["first_batch_tokens"] == 2
        assert result["decode_tokens"] == 1
        assert result["tpot_ms"] > 0
        assert result["e2e_ms"] == result["request_duration_ms"]


@pytest.mark.parametrize("mode", ["truncated", "stall"])
def test_native_failure_retained_and_transport_joined(endpoint, tmp_path, mode):
    url, _ = endpoint
    report = native_client.run_batch([spec(url, mode)], [], concurrency=1, warmup_concurrency=1,
        timeout_s=.04 if mode == "stall" else 2, directory=tmp_path / "native")
    assert not report["passed"]
    row = report["requests"][0]
    assert row["error"]
    assert row["drained_ns"] >= row["start_ns"]
    assert report["native_exit_code"] == 1
    assert Path(report["raw_events_file"]).is_file()


def test_warmup_semantic_failure_prevents_measured_requests(endpoint, tmp_path):
    url, calls = endpoint
    report = native_client.run_batch([spec(url)], [spec(url, "empty")], concurrency=1,
        warmup_concurrency=1, timeout_s=2, directory=tmp_path / "native")
    assert not report["passed"]
    assert report["requests"] == []
    assert len(calls) == 1
    assert report["warmup"][0]["error"] == "no generated text received"


def test_explicit_native_retry_keeps_failed_attempt_and_elapsed_time(endpoint, tmp_path):
    url, calls = endpoint
    value = spec(url, "empty")
    value["retry_bodies"] = [spec(url)["body"]]
    report = native_client.run_batch([value], [], concurrency=1, warmup_concurrency=1,
        timeout_s=2, directory=tmp_path / "native")
    assert report["passed"]
    row = report["requests"][0]
    assert len(row["attempts"]) == 1
    assert row["attempts"][0]["error"] == "no generated text received"
    assert row["start_ns"] == row["attempts"][0]["start_ns"]
    assert len(calls) == 2


def test_native_multipart_asr_has_no_token_latency(endpoint, tmp_path):
    url, _ = endpoint
    payload = {"model": "fixture", "messages": [{"content": [{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,YXVkaW8="}}]}]}
    value = native_client.http_spec(url, payload, audio=True)
    report = native_client.run_batch([value], [], concurrency=1, warmup_concurrency=1,
        timeout_s=2, directory=tmp_path / "native")
    assert report["passed"]
    result = native_client.openai_result(report["requests"][0], audio=True)
    assert result["prediction"] == "hello"
    assert result["ttft_ms"] is result["tpot_ms"] is None
    assert result["e2e_ms"] == result["request_duration_ms"]


@pytest.mark.parametrize("streaming", [False, True])
def test_native_speech_batch_writes_real_audio_and_uses_rust_clock(endpoint, tmp_path, streaming):
    from omni_flow.ci.benchmark.tts import native
    url, _ = endpoint
    config = tmp_path / "speech.json"
    config.write_text('{"payload_defaults": {"model_family": "fixture"}}')
    args = Namespace(request_config=config, url=url, streaming=streaming, requests=2,
        concurrency=2, warmup=1, warmup_concurrency=1, command_timeout_s=2, model_revision="fixture")
    selection = {"samples": [{"sample_id": "a", "text": "hello"}, {"sample_id": "b", "text": "world"}]}
    report = native.run(selection, args, tmp_path / "artifacts")
    assert report["passed"], report
    assert report["timing_identity"] == native_client.TIMING_IDENTITY
    for row in report["results"]:
        with wave.open(str(Path(row["request_dir"]) / "audio.wav")) as audio:
            assert audio.getframerate() == 16000
            assert audio.getnframes() == 320
        assert row["metrics"]["e2e_ms"] == row["duration_ms"]
        assert row["metrics"]["audio_duration_s"] == .02
    assert ("ttfa_ms" in report) is streaming


def test_sigterm_drains_native_transport_and_preserves_partial_report(endpoint, tmp_path):
    url, calls = endpoint
    body = tmp_path / "request.body"
    body.write_bytes(b'{"mode":"stall"}')
    plan = {"version": 1, "concurrency": 1, "warmup_concurrency": 1, "timeout_s": 10,
            "requests": [{"id": "request", "url": url, "body_file": body.name,
                          "framing": "sse", "terminal": "[DONE]"}]}
    source, target = tmp_path / "plan.json", tmp_path / "events.json"
    source.write_text(json.dumps(plan))
    process = subprocess.Popen([native_client.executable(), "--plan", str(source), "--output", str(target)])
    try:
        deadline = time.monotonic()+3
        while not calls and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.005)
        assert calls
        process.terminate()
        assert process.wait(timeout=3) == 1
        report = json.loads(target.read_text())
        assert report["interrupted"] and not report["passed"]
        assert report["requests"][0]["error"] == "client interrupted"
        assert report["requests"][0]["drained_ns"] >= report["requests"][0]["start_ns"]
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=3)


def test_preparation_command_uses_rust_and_retains_indexed_artifacts(endpoint, tmp_path):
    from omni_flow.ci.benchmark import command_stress
    url, calls = endpoint
    output = tmp_path / "performance.json"
    code = command_stress.main(["--prepare", "omni_flow.examples.cosmos3.request:prepare_native",
        "--requests", "4", "--concurrency", "2", "--warmup", "1", "--output", str(output),
        "--require-stdout", "--require-file", "{request_dir}/result.json", "--require-file", "{request_dir}/prompt.txt",
        "--metrics-file", "{request_dir}/result.json", "--metric", "output_characters=output_characters",
        "--expect-json-field-contains", "output_text=hello", "--", "python", "input-description.py",
        "--url", url, "--graph", "reason", "--prompt", "a real fixture prompt", "--result-json", "{request_dir}/result.json"])
    assert code == 0
    report = json.loads(output.read_text())
    from omni_flow.ci.runner import _validate_measured_client_report
    assert _validate_measured_client_report(report) == 4
    corrupted = json.loads(json.dumps(report))
    corrupted["results"][0]["duration_ms"] += 1
    with pytest.raises(ValueError, match="duration differs"):
        _validate_measured_client_report(corrupted)
    assert report["timing_identity"] == native_client.TIMING_IDENTITY
    assert len(calls) == 5
    assert report["output_characters"]["count"] == 4
    assert [row["request_id"] for row in report["results"]] == list(range(4))
    for row in report["results"]:
        path = Path(row["request_dir"])
        assert path.name == f"measured-{row['request_id']:06d}"
        assert (path / "prompt.txt").read_text().strip() == "a real fixture prompt"


def test_exported_input_command_preserves_session_templates_without_python_sends(endpoint, tmp_path):
    from omni_flow.ci.benchmark import command_stress
    from PIL import Image
    url, calls = endpoint
    image, audio = tmp_path / "image.png", tmp_path / "audio.wav"
    Image.new("RGB", (4,4), "red").save(image)
    with wave.open(str(audio), "wb") as output:
        output.setparams((1,2,16000,0,"NONE","not compressed"))
        output.writeframes(b"\0\0"*160)
    options = dict(evaluate="omni_flow.ci.benchmark.openai_native:evaluate_exported", bind_model_url=url)
    target = tmp_path / "performance.json"
    args = ["--prepare", "omni_flow.ci.benchmark.exported_native:prepare", "--prepare-options", json.dumps(options),
            "--requests", "2", "--concurrency", "2", "--warmup", "1", "--output", str(target), "--require-stdout"]
    for key,value in {"IMG_PATH": str(image), "AUDIO_PATH": str(audio), "OMNI_CI_SERVICE_ENDPOINT": url,
                      "SESSION_ID": "fixture-{phase}-{request_id}"}.items():
        args += ["--env", f"{key}={value}"]
    script = Path(__file__).resolve().parents[2] / "examples/longcat_next/request/request_composite.sh"
    assert command_stress.main(args+["--", "bash", str(script)]) == 0
    assert len(calls) == 3  # Export launches performed no generation requests.
    sessions = {payload["metadata"]["session_id"] for payload,_,_ in calls}
    assert sessions == {"fixture-warmup-0", "fixture-measured-0", "fixture-measured-1"}


def test_pcm_first_output_requires_complete_sample_frames(tmp_path):
    from omni_flow.ci.benchmark.tts.native import evaluate_speech
    start=1_000_000_000
    row=dict(id='requests-0',error=None,start_ns=start,drained_ns=start+700_000_000,
             response_headers={'content-type':'audio/pcm','x-sample-rate':'1000','x-channels':'1','x-bit-depth':'16'},
             events=[dict(observed_ns=start+ms*1_000_000,data_base64=base64.b64encode(data).decode())
                     for ms,data in [(100,b'\x01'),(500,b'\x00'),(600,b'\x02\x00')]])
    value=evaluate_speech(row,{'text':'sample'},'measured',0,args=Namespace(streaming=True,model_revision='fixture'),artifacts=tmp_path)
    assert value['ok'] and value['ttfa_ms']==500.
    assert value['audio_chunks']==2 and value['transport_chunks']==3
    assert value['e2e_ms']==700.
