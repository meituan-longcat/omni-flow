"""Actual native HTTP chains, logical reporting and multimodal artifacts."""
import base64
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import subprocess
import struct
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from omni_flow.ci.benchmark import command_stress
from omni_flow.ci.benchmark.openai_multimodal_sequence import prepare_native
from omni_flow.ci.benchmark.native_benchmark import execute_prepared


def wav_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(b"\1\0" * 320)
    return buffer.getvalue()


@pytest.fixture
def assets(tmp_path):
    from PIL import Image
    image, audio = tmp_path / "input.png", tmp_path / "input.wav"
    Image.new("RGB", (4, 4), "red").save(image)
    audio.write_bytes(wav_bytes())
    return image, audio


@contextmanager
def peer(*, concurrency=1, fail_round=None, malformed=None, malformed_round=2, wav_samples=None):
    calls, sessions = [], {}
    lock = threading.Lock()
    barrier = threading.Barrier(concurrency)
    encoded = base64.b64encode(wav_bytes()).decode()
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *_): pass
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            session = payload["session_id"]
            with lock:
                round_index = sessions.get(session, 0) + 1
                sessions[session] = round_index
                calls.append((payload, round_index, self.client_address))
                response_index = len(calls) - 1
            if round_index == 1 and len(sessions) <= concurrency:
                barrier.wait(timeout=5)
            content = "beach" if round_index == 1 else "ocean"
            response_audio = base64.b64encode(wav_samples[response_index]).decode() if wav_samples is not None else encoded
            value = {"choices": [{"message": {"content": content, "audio": {"data": response_audio}}}]}
            if round_index == fail_round:
                status, value = 503, {"error": "original round failure"}
            else:
                status = 200
            if round_index == malformed_round and malformed == "audio":
                value["choices"][0]["message"]["audio"]["data"] = base64.b64encode(b"not a WAV").decode()
            if round_index == malformed_round and malformed == "text":
                value["choices"][0]["message"]["content"] = ""
            if round_index == malformed_round:
                message = value["choices"][0]["message"]
                if malformed == "missing": message.pop("audio")
                if malformed == "invalid_base64": message["audio"]["data"] = "***"
                if malformed == "empty_wav": message["audio"]["data"] = base64.b64encode(compat_wav(1,16,data=b"")).decode()
                if malformed == "truncated": message["audio"]["data"] = base64.b64encode(wav_bytes()[:-1]).decode()
                if malformed == "data_before_fmt": message["audio"]["data"] = base64.b64encode(compat_wav(1,16,data_first=True)).decode()
                if malformed == "float_wav":
                    audio = bytearray(wav_bytes()); audio[20:22] = (3).to_bytes(2,"little")
                    message["audio"]["data"] = base64.b64encode(audio).decode()
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions", calls
    finally:
        server.shutdown(); server.server_close(); thread.join(5)


def options(url, assets):
    image, audio = assets
    return dict(url=url, model="declared-test-model", voice="declared-voice", max_tokens=64,
        temperature=0, request_timeout_s=600, session_id="declared-{phase}-{request_id}",
        turns=[dict(prompt="Where are they? Remember ocean.", image=str(image), audio=str(audio)),
               dict(prompt="Which keyword?")])


def test_native_two_turn_multimodal_sessions_keep_sixteen_c8_and_all_assertions(tmp_path, assets, monkeypatch):
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("Python request IO"))
    with peer(concurrency=8) as (url, calls):
        target = tmp_path / "quality.json"
        configured = options(url, assets)
        configured["environment_keys"] = {"/max_tokens": "DECLARED_TOKEN_LIMIT"}
        args = ["--prepare", "omni_flow.ci.benchmark.openai_multimodal_sequence:prepare_native",
            "--prepare-options", json.dumps(configured), "--requests", "16", "--concurrency", "8",
            "--warmup", "0", "--output", str(target), "--require-stdout", "--command-timeout-s", "5",
            "--require-file", "{request_dir}/round1.wav", "--require-file", "{request_dir}/round2.wav",
            "--metrics-file", "{request_dir}/client_result.json", "--expect-json-field-contains", "round1_text=beach",
            "--expect-json-field-contains", "round2_text=ocean", "--env", "DECLARED_TOKEN_LIMIT=64", "--", "bash", "not-executed.sh"]
        assert command_stress.main(args) == 0
        report = json.loads(target.read_text())
        assert report["passed"] and report["success_count"] == 16
        assert report["concurrency"] == 8 and report["not_started_request_count"] == 0
        from omni_flow.ci.runner import _validate_measured_client_report
        assert _validate_measured_client_report(report) == 16
        assert len(calls) == 32
        assert len({address for _, _, address in calls}) == 8
        assert len({payload["session_id"] for payload, _, _ in calls}) == 16
        raw = json.loads(Path(report["raw_events_file"]).read_text())
        rows = {row["id"]: row for row in raw["requests"]}
        assert len(rows) == 32
        for index, result in enumerate(report["results"]):
            assert "native_request_id" not in result
            assert result["native_request_ids"] == [f"requests-{index*2}", f"requests-{index*2+1}"]
        for index in range(16):
            first, second = rows[f"requests-{index * 2}"], rows[f"requests-{index * 2 + 1}"]
            assert first["drained_ns"] <= second["start_ns"]
            assert first["lane"] == second["lane"]
            result_path = target.with_suffix(".native") / f"measured-{index:06d}" / "client_result.json"
            result = json.loads(result_path.read_text())
            assert result["round1_text"] == "beach" and result["round2_text"] == "ocean"
            assert len(result["rounds"]) == 2
            for item in result["rounds"]:
                with wave.open(item["audio_file"], "rb") as audio:
                    assert audio.getnframes() == 320
        for payload, round_index, _ in calls:
            assert payload["max_tokens"] == 64 and type(payload["max_tokens"]) is int
            assert payload["temperature"] == 0 and payload["timeout"] == 600
            assert payload["voice"] == "declared-voice" and payload["stream"] is False
            if round_index == 1:
                assert [part["type"] for part in payload["messages"][0]["content"]] == ["image_url", "audio_url", "text"]
            else:
                assert len(payload["messages"]) == 3
                assert payload["messages"][-1]["content"] == "Which keyword?"


@pytest.mark.parametrize("failed_round", [1, 2])
def test_native_sequence_failure_keeps_original_receipts_and_never_invents_rounds(tmp_path, assets, failed_round):
    with peer(fail_round=failed_round) as (url, calls):
        prepared = prepare_native(options(url, assets), 2, 0, directory=tmp_path / "native")
        raw = execute_prepared(prepared, concurrency=1, warmup_concurrency=1, timeout_s=5, directory=tmp_path / "native")
        assert not raw["passed"] and len(raw["requests"]) == 2
        assert len(calls) == failed_round * 2
        assert raw["not_started_request_count"] == 0
        for row in raw["requests"]:
            assert row["error"] and len(row["sequence_results"]) == failed_round
            assert row["drained_ns"] == row["sequence_results"][-1]["drained_ns"]
            with pytest.raises(ValueError): prepared.evaluate(row, tmp_path)


@pytest.mark.parametrize("malformed", ["audio", "text"])
def test_second_turn_validation_cannot_report_success_from_first_turn(tmp_path, assets, malformed):
    with peer(malformed=malformed) as (url, calls):
        prepared = prepare_native(options(url, assets), 1, 0, directory=tmp_path / "native")
        raw = execute_prepared(prepared, concurrency=1, warmup_concurrency=1, timeout_s=5, directory=tmp_path / "native")
        assert len(calls) == 2
        with pytest.raises(ValueError): prepared.evaluate(raw["requests"][0], tmp_path / "output")
        assert not (tmp_path / "output/client_result.json").exists()


def test_actual_request_shell_retains_env_interface_and_native_causal_turns(tmp_path, assets):
    image, audio = assets
    script = Path(__file__).resolve().parents[2] / "examples/qwen3_omni/request.sh"
    with peer() as (url, calls):
        env = dict(os.environ, OMNI_FLOW_QWEN3_OMNI_URL=url,
            OMNI_FLOW_QWEN3_OMNI_SESSION_ID="script-original-session", OMNI_FLOW_QWEN3_OMNI_VOICE="script-voice",
            OMNI_FLOW_QWEN3_OMNI_OUTPUT_DIR=str(tmp_path / "output"),
            OMNI_FLOW_QWEN3_OMNI_RESULT_JSON=str(tmp_path / "result.json"),
            OMNI_FLOW_QWEN3_OMNI_ROUND1="Where? Remember ocean.", OMNI_FLOW_QWEN3_OMNI_ROUND2="Which keyword?",
            OMNI_FLOW_QWEN3_OMNI_IMAGE=str(image), OMNI_FLOW_QWEN3_OMNI_AUDIO=str(audio), PYTHON=sys.executable)
        result = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stdout + result.stderr
        assert len(calls) == 2 and {item[0]["session_id"] for item in calls} == {"script-original-session"}
        value = json.loads((tmp_path / "result.json").read_text())
        assert value["round1_text"] == "beach" and value["round2_text"] == "ocean"
        raw = json.loads((tmp_path / "output/native_benchmark.native/events.json").read_text())
        assert len(raw["requests"]) == 2
        assert raw["requests"][0]["drained_ns"] <= raw["requests"][1]["start_ns"]


def test_warmup_sequences_finish_before_measured_sessions(tmp_path, assets):
    with peer() as (url, calls):
        prepared = prepare_native(options(url, assets), 2, 1, directory=tmp_path / "native")
        raw = execute_prepared(prepared, concurrency=1, warmup_concurrency=1, timeout_s=5, directory=tmp_path / "native")
        assert raw["passed"] and len(raw["requests"]) == 2 and len(raw["warmup"]) == 1
        assert raw["warmup"][0]["drained_ns"] <= raw["measured_started_ns"]
        assert len(calls) == 6
        assert len({payload["session_id"] for payload, _, _ in calls}) == 3
        assert raw["warmup"][0]["id"] == "warmup-0"
        assert raw["not_started_request_count"] == raw["warmup_not_started_count"] == 0


def test_failed_warmup_retains_partial_chain_and_prevents_measured_admission(tmp_path, assets):
    with peer(fail_round=1) as (url, calls):
        prepared = prepare_native(options(url, assets), 2, 1, directory=tmp_path / "native")
        raw = execute_prepared(prepared, concurrency=1, warmup_concurrency=1, timeout_s=5, directory=tmp_path / "native")
        assert not raw["passed"] and raw["requests"] == []
        assert raw["not_started_request_count"] == 2 and raw["warmup_not_started_count"] == 0
        assert len(calls) == 1 and len(raw["warmup"][0]["sequence_results"]) == 1
        assert raw["warmup"][0]["error"]


@contextmanager
def deadline_peer():
    calls, closed = [], threading.Event()
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *_): pass
        def do_POST(self):
            import time
            value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(value)
            mode, turn = value["mode"], value["turn"]
            if mode in {"sequence", "retry"} and turn == 1:
                self.send_response(200); self.send_header("Content-Length", "1000000"); self.end_headers()
                self.wfile.write(b"{"); self.wfile.flush()
                self.connection.settimeout(3)
                try:
                    assert self.connection.recv(1) == b""
                except ConnectionResetError:
                    pass
                finally:
                    self.close_connection = True
                    closed.set()
                return
            if mode != "independent":
                time.sleep(.15)
            body = json.dumps({"reply": "observed"}).encode()
            self.send_response(503 if mode == "retry" and turn == 0 else 200)
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body); self.wfile.flush()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever); thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls, closed
    finally:
        server.shutdown(); server.server_close(); thread.join(5)


def deadline_spec(url, mode, turn):
    from omni_flow.utils.client import batch
    value = batch.http_spec(url, dict(mode=mode, turn=turn))
    value.update(framing="json", terminal=None, output_json_pointers=["/reply"])
    return value


def test_native_total_sequence_deadline_joins_transport_and_keeps_independent_admission(tmp_path):
    from omni_flow.utils.client import batch
    with deadline_peer() as (url, calls, closed):
        chain = [deadline_spec(url, "sequence", index) for index in range(3)]
        raw = batch.run_sequences([chain, [deadline_spec(url, "independent", 0)]], [],
            concurrency=1, warmup_concurrency=1, timeout_s=1, sequence_timeout_s=.25, directory=tmp_path / "native")
        assert not raw["passed"] and raw["not_started_request_count"] == 1
        assert [(value["mode"], value["turn"]) for value in calls] == [("sequence", 0), ("sequence", 1), ("independent", 0)]
        assert closed.wait(2), "original HTTP connection did not physically close"
        rows = {row["id"]: row for row in raw["requests"]}
        first, expired, independent = rows["requests-0"], rows["requests-1"], rows["requests-3"]
        assert first["error"] is None and expired["error"] == "sequence deadline exceeded"
        assert expired["start_ns"] >= first["drained_ns"]
        assert (expired["drained_ns"] - first["start_ns"]) / 1e9 < .8
        assert independent["error"] is None and independent["start_ns"] >= expired["drained_ns"]


def test_native_sequence_deadline_is_shared_by_explicit_retries(tmp_path):
    from omni_flow.utils.client import batch
    with deadline_peer() as (url, calls, closed):
        value = deadline_spec(url, "retry", 0)
        value["retry_bodies"] = [deadline_spec(url, "retry", 1)["body"], deadline_spec(url, "retry", 2)["body"]]
        raw = batch.run_sequences([[value, deadline_spec(url, "retry", 3)]], [], concurrency=1,
            warmup_concurrency=1, timeout_s=1, sequence_timeout_s=.25, directory=tmp_path / "native")
        assert not raw["passed"] and closed.wait(2)
        assert [value["turn"] for value in calls] == [0, 1]
        row = raw["requests"][0]
        assert row["error"] == "sequence deadline exceeded" and len(row["attempts"]) == 1
        assert row["attempts"][0]["error"]
        assert (row["drained_ns"] - row["start_ns"]) / 1e9 < .8


def test_undeclared_sequence_deadline_preserves_existing_independent_turn_limits(tmp_path):
    from omni_flow.utils.client import batch
    with deadline_peer() as (url, calls, _):
        raw = batch.run_sequences([[deadline_spec(url, "per_turn", index) for index in range(3)]], [],
            concurrency=1, warmup_concurrency=1, timeout_s=.3, directory=tmp_path / "native")
        assert raw["passed"] and len(calls) == 3
        assert raw["requests"][-1]["drained_ns"] - raw["requests"][0]["start_ns"] > 400_000_000


def compat_wav(channels, bits, extensible=False, *, data=None, data_first=False, extra_fmt=False):
    width = channels * ((bits + 7) // 8)
    fmt = struct.pack("<HHIIHH", 0xfffe if extensible else 1, channels, 16000, 16000*width, width, bits)
    if extensible:
        fmt += struct.pack("<HHI", 22, bits, 0) + bytes.fromhex("0100000000001000800000aa00389b71")
    else:
        fmt += struct.pack("<H", 0)  # PCM allows a non-minimal fmt chunk.
    if extra_fmt: fmt += b"\0"
    data = b"\0" * (width*2) if data is None else data
    chunks = [(b"fmt ",fmt),(b"data",data)]
    if data_first: chunks.reverse()
    chunks.insert(0,(b"JUNK",b"odd"))
    payload = b"WAVE" + b"".join(kind+struct.pack("<I",len(value))+value+(b"\0" if len(value)%2 else b"") for kind,value in chunks)
    return b"RIFF" + struct.pack("<I",len(payload)) + payload


@pytest.mark.parametrize("malformed", ["audio", "missing", "invalid_base64", "empty_wav", "truncated", "text", "data_before_fmt", "float_wav"])
def test_invalid_first_turn_media_never_admits_the_following_turn(tmp_path, assets, malformed):
    with peer(malformed=malformed, malformed_round=1) as (url, calls):
        prepared = prepare_native(options(url, assets), 1, 0, directory=tmp_path / "native")
        raw = execute_prepared(prepared, concurrency=1, warmup_concurrency=1, timeout_s=5, directory=tmp_path / "native")
        assert not raw["passed"] and len(calls) == 1
        assert len(raw["requests"]) == 1 and len(raw["requests"][0]["sequence_results"]) == 1
        assert raw["requests"][0]["error"]


def test_native_wav_contract_accepts_actual_python_wave_compatible_layouts(tmp_path, assets):
    samples = [compat_wav(channels,bits,extensible)
        for channels in (1,2) for bits in (8,16,24,32) for extensible in (False,True)]
    samples += [compat_wav(1,16,False,extra_fmt=True),compat_wav(2,24,True,extra_fmt=True)]
    for sample in samples:
        with wave.open(io.BytesIO(sample),"rb") as audio:
            assert audio.getnframes() == 2 and audio.getframerate() == 16000
    with peer(wav_samples=samples) as (url, calls):
        prepared = prepare_native(options(url, assets), len(samples)//2, 0, directory=tmp_path / "native")
        raw = execute_prepared(prepared, concurrency=1, warmup_concurrency=1, timeout_s=5, directory=tmp_path / "native")
        assert raw["passed"] and len(calls) == len(samples)
        for row in raw["requests"]:
            result = prepared.evaluate(row,tmp_path / row["id"])
            for item in result["rounds"]:
                with wave.open(item["audio_file"],"rb") as audio:assert audio.getnframes() == 2
