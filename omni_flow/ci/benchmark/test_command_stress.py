from __future__ import annotations

import importlib.util
import json
import shlex
import sys
from pathlib import Path

import pytest
import yaml

BENCHMARK_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "benchmark_command_stress", BENCHMARK_DIR / "command_stress.py"
)
stress = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = stress
spec.loader.exec_module(stress)

def test_usage_counts_and_text_only_events_have_distinct_metric_availability():
    validation = {"applicable": True, "passed": True, "frames": [
        {"kind": "wait", "received_at_ms": 10, "data": {"output_text": "a", "usage": {"completion_tokens": 16}}},
        {"kind": "wait", "received_at_ms": 170, "data": {"output_text": "b", "usage": {"completion_tokens": 32}}},
        {"kind": "finish", "received_at_ms": 1000, "data": {"usage": {"completion_tokens": 32}}},
    ]}
    metrics = stress.protocol_performance(validation, 1000)
    assert metrics["output_tokens"] == 32
    assert metrics["ttft_ms"] == 10
    assert metrics["tpot_ms"] == pytest.approx(10)
    for frame in validation["frames"]:
        frame["data"].pop("usage", None)
    metrics = stress.protocol_performance(validation, 1000)
    assert metrics == {"ttft_ms": 10}
    validation["frames"][-1]["data"]["usage"] = {"completion_tokens": 32}
    metrics = stress.protocol_performance(validation, 1000)
    assert metrics == {"ttft_ms": 10, "output_tokens": 32}

def test_empty_output_fields_do_not_shift_ttft_or_tpot():
    validation = {
        "applicable": True,
        "passed": True,
        "frames": [
            {
                "kind": "ack",
                "data": {"output_text": ""},
                "received_at_ms": 1.0,
            },
            {
                "kind": "wait",
                "data": {"output_tokens": []},
                "received_at_ms": 2.0,
            },
            {
                "kind": "wait",
                "data": {"output_text": "ab", "output_tokens": [1, 2]},
                "received_at_ms": 50.0,
            },
            {
                "kind": "wait",
                "data": {"output_text": "cde", "output_tokens": [3, 4, 5]},
                "received_at_ms": 110.0,
            },
            {
                "kind": "finish",
                "data": {"full_output_tokens": [1, 2, 3, 4, 5]},
                "received_at_ms": 1000.0,
            },
        ],
    }

    metrics = stress.protocol_performance(validation, 1000.0)

    assert metrics["ttft_ms"] == 50.0
    assert metrics["output_tokens"] == 5
    assert metrics["tpot_ms"] == pytest.approx(20.0)
    assert metrics["output_throughput_tokens_s"] == pytest.approx(50.0)

def test_every_non_deepseek_performance_manifest_uses_structured_stress():
    examples = BENCHMARK_DIR.parents[1] / "examples"
    expected_modalities = {
        "bagel_pipeline": {("text",), ("text", "image")},
        "cosmos3": {
            ("text",),
            ("text", "image"),
            ("text", "video"),
            ("text", "image", "video"),
            ("text", "image", "video", "action"),
        },
        "fish_speech_s2_pro": {("text",)},
        "hunyuan_image3_e2e": {("text",), ("text", "image")},
        "lance_pipeline": {("text",), ("text", "image"), ("text", "video")},
        "llama_moe_asr": {("audio",)},
        "llama_asr": {("audio",)},
        "llm_only": {("text",)},
            "longcat_lion": {
                ("text",),
                ("text", "audio"),
                ("text", "image"),
            },
        "longcat_next": {
            ("text",),
            ("text", "audio"),
            ("text", "image", "audio"),
        },
        "minicpmo_4_5": {("text", "image", "audio"), ("text", "video")},
        "minimax_h3_pipeline": {("text",)},
        "openvla": {("text", "image", "state")},
        "personaplex": {("text", "audio")},
        "qwen3_asr": {("audio",)},
        "qwen3_omni": {("text", "image", "audio"), ("text", "image", "audio", "video")},
        "qwen3_tts": {("text",)},
        "qwen3_vl": {("text",), ("text", "image"), ("text", "video")},
        "smolvla": {("text", "image", "state")},
        "whisper_asr": {("audio",)},
        "xiaomei_qwen3_omni": {("audio",), ("text",)},
    }
    expected_without_load = {"qwen4"}
    seen: set[str] = set()
    seen_without_load: set[str] = set()
    structured_stream_models = {
        "bagel_pipeline",
        "hunyuan_image3_e2e",
        "lance_pipeline",
        "longcat_next",
        "minicpmo_4_5",
        "qwen3_vl",
    }
    for manifest_path in sorted(examples.rglob("ci.yaml")):
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if manifest["name"] == "deepseek_v2_llm_only":
            continue
        # Throughput/load runs use the shared stress harness.  A model may
        # additionally attach PerformanceSpec to a structured functional run
        # (interrupt/rollback, RTF, frame count, etc.); those are generic
        # numeric feature contracts and need not be wrapped in command_stress.
        performance_runs = [
            run
            for suite in manifest.get("suites", [])
            for run in suite.get("runs", [])
            if run.get("performance")
            and run.get("case_type") in {"accuracy", "performance"}
        ]
        for suite in manifest.get("suites", []):
            for candidate in suite.get("runs", []):
                if (
                    candidate.get("performance")
                    and candidate.get("case_type", "functional") != "performance"
                ):
                    feature = candidate["performance"]
                    assert feature.get("result_path")
                    assert feature.get("metrics")
                assert not (
                    candidate.get("synthetic") is True
                    and candidate.get("case_type") == "accuracy"
                )
        if manifest["name"] not in expected_modalities:
            # Cosmos3/OpenVLA/SmolVLA currently expose contract-only suites.
            # Their missing load benchmarks remain explicit coverage gaps;
            # this structural test must not pretend those planned runs exist.
            assert not performance_runs, manifest_path
            seen_without_load.add(manifest["name"])
            continue
        assert performance_runs, manifest_path
        for run in performance_runs:
            performance = run["performance"]
            tokens = shlex.split(run["command"])
            command_stress = "omni_flow/ci/benchmark/command_stress.py" in tokens
            native_stress = any("native_benchmark" in token for token in tokens)
            periodic_stress = any("benchmark_prefill" in token or "benchmark_decode" in token for token in tokens)
            runner_stress = "omni_flow/ci/benchmark/runner.py" in tokens
            tts_stress = "omni_flow/ci/benchmark/tts/benchmark.py" in tokens
            cosmos_c4_stress = (
                "omni_flow/examples/cosmos3/ci/tools/run_c4_workload.py" in tokens
            )
            dataset_stress = any(
                token.startswith("omni_flow/ci/benchmark/")
                and (
                    token.endswith("/run.sh")
                    or token.endswith("/benchmark.py")
                )
                for token in tokens
            )
            image_generation_stress = any(
                token
                in {
                    "omni_flow/ci/benchmark/t2i_compbench/benchmark.py",
                    "omni_flow/ci/benchmark/gedit_bench/benchmark.py",
                }
                for token in tokens
            )
            assert command_stress or runner_stress or cosmos_c4_stress or dataset_stress or tts_stress or native_stress or periodic_stress
            assert "--concurrency" in tokens
            if command_stress or tts_stress or native_stress:
                assert "--requests" in tokens
                assert "--warmup" in tokens
                assert "--output" in tokens
                if command_stress:
                    assert "--" in tokens
                if command_stress and manifest["name"] in structured_stream_models:
                    assert tokens[tokens.index("--protocol") + 1] in {"ndjson", "openai-sse"}
            elif periodic_stress:
                assert "--duration" in tokens and "--output" in tokens
                assert performance["timing_identity"] == "rust-client-send-to-drain-v1"
                assert performance["warmup"]["expected_successes"] > 0
                assert performance["result_path"].startswith("outputs/")
                continue
            elif cosmos_c4_stress:
                # The Cosmos wrapper supplies N4/C4, warmup=1 and canonical
                # command_stress output internally for each modality.
                assert "--requests" in tokens
                assert tokens[tokens.index("--mode") + 1] in {"performance", "accuracy"}
                assert "--output-dir" in tokens
            elif image_generation_stress:
                # Image-generation dataset entry points use the shared
                # image_generation runner.  It owns the concurrent pool and
                # writes summary.json below --output-dir, but names its serial
                # warmup option --warmup rather than runner.py's --prewarmup.
                assert "--limit" in tokens
                assert "--warmup" in tokens
                assert "--output-dir" in tokens
            else:
                # Dataset wrappers call benchmark/runner.py, which owns the
                # concurrent request pool and emits the same canonical summary.
                assert "--limit" in tokens
                assert "--prewarmup" in tokens
                assert "--summary" in tokens
            assert run.get("repeat", 1) == 1
            assert performance["result_path"].startswith("${OMNI_CI_OUTPUT_DIR}/")
            assert performance["result_path"].endswith(".json")
            assert performance["field_map"]["request_throughput_rps"] == (
                "request_throughput_rps"
            )
            expected_duration = (
                "request_duration_ms"
                if tts_stress or command_stress or cosmos_c4_stress or image_generation_stress or native_stress
                else "e2e_ms"
            )
            assert performance["field_map"]["request_duration_ms"] == (
                expected_duration
            )
        assert {
            tuple(run["input_modalities"]) for run in performance_runs
        } == expected_modalities[manifest["name"]]
        if manifest["name"] in {
            "fish_speech_s2_pro", "personaplex", "qwen3_tts"
        }:
            assertions = performance_runs[0]["assertions"]
            assert assertions["output_modalities"] == ["audio"]
            assert assertions["audio_decodable"] is True
            assert assertions["audio_min_duration_s"] >= 0.1
        seen.add(manifest["name"])
    present_expected = {
        name
        for name in expected_modalities
        if (examples / ("hunyuan_image3_pipeline" if name == "hunyuan_image3_e2e" else name) / "ci/ci.yaml").is_file()
    }
    assert seen == present_expected
    assert seen_without_load == expected_without_load

def test_every_structured_performance_contract_requires_verified_warmup():
    examples = BENCHMARK_DIR.parents[1] / "examples"
    found = 0
    for manifest_path in sorted(examples.rglob("ci.yaml")):
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        for suite in manifest.get("suites", []):
            for run in suite.get("runs", []):
                performance = run.get("performance")
                if performance is None:
                    continue
                found += 1
                warmup = performance.get("warmup")
                assert warmup is not None, (
                    f"{manifest_path}:{suite['id']}/{run['id']} has no "
                    "runtime-verifiable warmup contract"
                )
                assert int(warmup.get("minimum_successes", 1)) >= 1
    assert found >= 20

def test_usage_only_stream_tail_preserves_measured_token_timing():
    validation = {"applicable": True, "passed": True, "frames": [
        {"kind": "wait", "received_at_ms": 10, "data": {"output_text": "a", "usage": {"completion_tokens": 1}}},
        {"kind": "wait", "received_at_ms": 30, "data": {"output_text": "b", "usage": {"completion_tokens": 3}}},
        {"kind": "wait", "received_at_ms": 40, "data": {"usage": {"completion_tokens": 4}}},
        {"kind": "finish", "received_at_ms": 1000, "data": {"usage": {"completion_tokens": 4}}},
    ]}
    metrics = stress.protocol_performance(validation, 1000)
    assert metrics["ttft_ms"] == 10
    assert metrics["output_tokens"] == 4
    assert metrics["tpot_ms"] == pytest.approx(10)
    assert metrics["output_throughput_tokens_s"] == pytest.approx(100)

@pytest.fixture
def sse_endpoint():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    wire=[]
    class Handler(BaseHTTPRequestHandler):
        protocol_version="HTTP/1.1"
        def log_message(self,*args): pass
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            payload=wire[0].encode()
            self.send_response(200)
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            try:
                import time
                for line in payload.splitlines(keepends=True):
                    self.wfile.write(line);self.wfile.flush()
                    time.sleep(.005)
            except (BrokenPipeError,ConnectionResetError): pass
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try: yield f"http://127.0.0.1:{server.server_port}/request",wire
    finally:
        server.shutdown();server.server_close();thread.join(5)

def native_sse(wire,endpoint,tmp_path):
    from omni_flow.utils.client import batch as native_client
    url,response=endpoint
    response.append(wire)
    raw=native_client.run_batch([native_client.http_spec(url,{})],[],concurrency=1,
        warmup_concurrency=1,timeout_s=2,directory=tmp_path/"native")
    row=raw["requests"][0]
    assert row["drained_ns"]>=row["start_ns"]
    return raw,native_client.openai_result(row)

def test_openai_sse_preserves_content_times_and_actual_token_usage(sse_endpoint,tmp_path):
    events = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"content": "hello"}}], "usage": {"completion_tokens": 2}},
        {"choices": [{"delta": {"content": " world"}}], "usage": {"completion_tokens": 5}},
        {"choices": [], "usage": {"completion_tokens": 5}},
    ]
    wire = "\n\n".join("data: " + json.dumps(event) for event in events) + "\n\ndata: [DONE]\n\n"
    raw,result=native_sse(wire,sse_endpoint,tmp_path)
    assert raw["passed"] and result["ok"]
    assert result["prediction"]=="hello world"
    assert result["output_tokens"]==5
    assert result["ttft_ms"]>=0 and result["tpot_ms"]>=0
    assert len(result["output_events_timing"])==2

@pytest.mark.parametrize("wire", [
    '', 'data: {}\n\ndata: [DONE]\n\n',
    'data: {"choices": []}\n\n',
    'data: {"error": "bad"}\n\ndata: [DONE]\n\n',
    'data: [DONE]\n\ndata: {"choices": []}\n\n',
    'data: {"choices": [{}, {}]}\n\ndata: [DONE]\n\n',
    'data: not-json\n\ndata: [DONE]\n\n',
])
def test_openai_sse_rejects_malformed_failed_or_unterminated_streams(wire,sse_endpoint,tmp_path):
    _,result=native_sse(wire,sse_endpoint,tmp_path)
    assert not result["ok"] and result["error"]

def test_openai_sse_without_token_counts_does_not_invent_tpot(sse_endpoint,tmp_path):
    wire = 'data: {"choices": [{"delta": {"content": "text"}}]}\n\ndata: [DONE]\n\n'
    raw,result=native_sse(wire,sse_endpoint,tmp_path)
    assert raw["passed"] and result["ok"]
    assert result["ttft_ms"]>=0
    assert result["tpot_ms"] is None and result["output_tokens"] is None

def test_command_cli_requires_explicit_preparation_adapter(tmp_path,capsys):
    with pytest.raises(SystemExit) as failure:
        stress.parse_args(["--requests","1","--concurrency","1","--output",str(tmp_path/"out.json"),"--","python","old_client.py"])
    assert failure.value.code==2
    assert "--prepare" in capsys.readouterr().err

def test_warmup_overrides_apply_only_to_offline_warmup_inputs():
    from omni_flow.ci.benchmark.native_command import input_cases
    from pathlib import Path
    argv=["python","client.py","--max-new-tokens","128","--result-json","{request_dir}/result.json"]
    warmup=stress.warmup_command(argv,["max-new-tokens=4"])
    cases=list(input_cases({"argv":argv,"warmup_argv":warmup},2,1,Path("/tmp/offline-fixture")))
    assert [case[0] for case in cases]==["warmup-0","requests-0","requests-1"]
    for identifier,_,arguments in cases:
        assert arguments[arguments.index("--max-new-tokens")+1]==("4" if identifier.startswith("warmup") else "128")
    assert argv[3]=="128"
