"""Resident command, timing, cardinality and baseline integration without GPUs."""
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shlex
import subprocess
import socket
import time
import sys
import threading

from PIL import Image
import pytest
import yaml

from omni_flow.ci.baseline import baseline_key, validate_timing_contract
from omni_flow.ci.context import RunContext
from omni_flow.ci.discovery import discover_example_stages, select_discovered_stages
from omni_flow.ci.executor import LocalExecutor, NodeBinding
from omni_flow.ci.manifest import Manifest, load_manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import SuiteRunner, _command_stress_report, _measured_media_request_count, _select_measured_media_sources
from omni_flow.ci.workload_profile import apply_workload_profile
from omni_flow.utils.client import batch as native_client
from omni_flow.ci.benchmark import native_benchmark

ROOT = Path(__file__).resolve().parents[2]
TIMING = native_client.TIMING_IDENTITY


@pytest.fixture
def text_endpoint():
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *_):
            pass
        def do_GET(self):
            body = json.dumps({"data": [{"id": "cpu-text-fixture"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_POST(self):
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.rfile.read(int(self.headers["Content-Length"]))
            chunks = [
                {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}], "usage": {"completion_tokens": 1}},
                {"choices": [{"delta": {"content": " world"}, "finish_reason": None}], "usage": {"completion_tokens": 2}},
                {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"completion_tokens": 2}},
            ]
            body = ("".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            # The native client timestamps physical frame arrivals. Deliver
            # actual separate output batches instead of one completed body.
            for part in body.split(b"\n\n"):
                if part:
                    self.wfile.write(part+b"\n\n")
                    self.wfile.flush()
                    time.sleep(.01)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)
        assert not thread.is_alive()


def manifest(tmp_path, url, *, declared_timing=TIMING):
    options = json.dumps({"url": url, "payload": {"model": "cpu-text-fixture", "messages": [{"role": "user", "content": "hello"}]}})
    command = (f'{shlex.quote(sys.executable)} -m omni_flow.ci.benchmark.native_benchmark '
               f'--prepare omni_flow.ci.benchmark.openai_native:prepare --client-options {shlex.quote(options)} '
               '--requests 3 --concurrency 2 --warmup 1 --warmup-concurrency 1 --request-timeout-s 5 '
               '--metric output_tokens=output_tokens --metric ttft_ms=ttft_ms --metric tpot_ms=tpot_ms '
               '--output "$OMNI_CI_OUTPUT_DIR/nested/resident.json"')
    return Manifest.model_validate({
        "name": "cpu-resident", "runtime": {"model_revision": "cpu-fixture"},
        "deployments": {"local": {"managed_redis": False, "nodes": [{"id": "service", "start": "true"}]}},
        "coverage": {"tasks": [{"id": "text", "support_status": "supported",
            "input_signature": {"modalities": ["text"], "cardinality": {"text": {"minimum": 1, "maximum": 1}}, "transport": "raw"},
            "output_modalities": ["text"], "output_cardinality": {"text": 1},
            "tiers": {"accuracy": {"status": "not_applicable", "reason": "CPU transport fixture has no model accuracy claim."},
                      "functional": {"status": "not_applicable", "reason": "Transport checks are part of the measured CPU fixture."},
                      "performance": {"status": "covered", "runs": ["resident/text_http"], "evidence": "synthetic_workload", "data_sources": ["reference:workloads/cpu-resident"]}},
            "required_metrics": ["request_duration_ms", "request_throughput_rps", "output_tokens", "ttft_ms", "tpot_ms"]}]},
        "suites": [{"id": "resident", "trigger": "nightly", "level": "perf", "deployment": "local", "restart_policy": "per_run",
            "runs": [{"id": "text_http", "command": command, "case_type": "performance", "timeout_s": 30,
                "input_modalities": ["text"], "input_cardinality": {"text": 1}, "input_transport": "raw",
                "output_modalities": ["text"], "output_cardinality": {"text": 1}, "output_evidence_metrics": {"text": "output_tokens"},
                "assertions": {"text_nonempty": True},
                "performance": {"baseline": str(tmp_path / "independent-baseline.json"), "blocking": True,
                    "timing_identity": declared_timing, "missing_baseline": "fail",
                    "result_path": "$OMNI_CI_OUTPUT_DIR/nested/resident.json",
                    "warmup": {"minimum_successes": 1, "expected_successes": 1, "expected_concurrency": 1},
                    "field_map": {"request_duration_ms": "request_duration_ms", "request_throughput_rps": "request_throughput_rps"},
                    "metrics": {"output_tokens": {"path": "output_tokens", "minimum": 2},
                                "ttft_ms": {"path": "ttft_ms", "direction": "lower"},
                                "tpot_ms": {"path": "tpot_ms", "direction": "lower"}}}}]}],
    })


def test_real_http_native_command_is_collected_and_has_an_independent_blocking_baseline(tmp_path, text_endpoint):
    m = manifest(tmp_path, text_endpoint)
    plan = build_execution_plan(m, "perf").suites[0]
    ctx = RunContext("resident-ci", tmp_path, m.name, "local", "perf")
    runner = SuiteRunner(m, ctx, executor=LocalExecutor())
    bindings = {"service": NodeBinding("service", "127.0.0.1")}
    result = runner._run_instance(plan.run_instances[0], bindings)
    assert result["verdict"] == "passed", result
    assert plan.run_instances[0].performance_baseline_eligible
    missing = runner._evaluate_performance_workload(plan, plan.run_instances, bindings, legacy_artifact_names=True)
    assert missing["status"] == "error" and missing["comparison_failed"]
    assert missing["measurement_available"] and missing["blocking_regressed"]
    assert (runner.store.run_root / missing["aggregate"]).is_file()
    assert "independent-baseline.json" in missing["error"]
    dimensions = runner._baseline_dimensions(plan, bindings)
    assert dimensions["timing_identity"] == {"text_http": TIMING}
    path = tmp_path / "independent-baseline.json"
    # Even a file under the new key cannot masquerade as a prior CLI boundary.
    path.write_text(json.dumps({"baseline_key": baseline_key({**dimensions, "kind": "performance"}), "dimensions": {}}))
    incompatible = runner._evaluate_performance_workload(plan, plan.run_instances, bindings, legacy_artifact_names=True)
    assert incompatible["status"] == "error" and incompatible["comparison_failed"]
    assert incompatible["measurement_available"] and incompatible["blocking_regressed"]
    assert "baseline timing_identity differs" in incompatible["error"]
    assert (runner.store.run_root / incompatible["aggregate"]).is_file()
    case_dir = runner.store.case_dir("resident", "text_http", 1)
    found = _command_stress_report(case_dir)
    assert found is not None and found[1]["tool"] == "omni_flow_native_benchmark"
    assert _measured_media_request_count(case_dir) == 3


def test_wrong_report_timing_fails_actual_ci_command_before_metric_collection(tmp_path, text_endpoint):
    m = manifest(tmp_path, text_endpoint, declared_timing="different-boundary-v1")
    plan = build_execution_plan(m, "perf").suites[0]
    runner = SuiteRunner(m, RunContext("wrong-clock", tmp_path, m.name, "local", "perf"), executor=LocalExecutor())
    result = runner._run_instance(plan.run_instances[0], {"service": NodeBinding("service", "127.0.0.1")})
    assert result["verdict"] == "failed"
    assert "timing_identity" in result["failure"]


def test_missing_declared_timing_rejects_explicit_native_report(tmp_path, text_endpoint):
    m = manifest(tmp_path, text_endpoint, declared_timing=None)
    plan = build_execution_plan(m, "perf").suites[0]
    runner = SuiteRunner(m, RunContext("missing-clock", tmp_path, m.name, "local", "perf"), executor=LocalExecutor())
    result = runner._run_instance(plan.run_instances[0], {"service": NodeBinding("service", "127.0.0.1")})
    assert result["verdict"] == "failed"
    assert "timing_identity" in result["failure"]
    case_dir = runner.store.case_dir("resident", "text_http", 1)
    assert not (case_dir / "metrics/performance.json").exists()


def test_checked_in_text_http_ci_command_executes_its_full_load_against_cpu_endpoint(tmp_path, text_endpoint, monkeypatch):
    monkeypatch.setenv("OMNI_CI_SERVICE_ENDPOINT", text_endpoint)
    lion_manifest = ROOT / "omni_flow/examples/longcat_lion/ci/ci.yaml"
    if not lion_manifest.is_file():
        pytest.skip("optional longcat_lion example not present")
    production = load_manifest(lion_manifest)
    example = next(s for s in production.suites if s.id == "text_http_resident").runs[0]
    m = manifest(tmp_path, text_endpoint)
    m.suites[0].runs[0].command = example.command
    m.suites[0].runs[0].performance = example.performance.model_copy(deep=True)
    m.suites[0].runs[0].performance.baseline = str(tmp_path / "missing-resident-baseline.json")
    plan = build_execution_plan(m, "perf").suites[0]
    runner = SuiteRunner(m, RunContext("checked-in-http", tmp_path, m.name, "local", "perf"), executor=LocalExecutor())
    result = runner._run_instance(plan.run_instances[0], {"service": NodeBinding("service", "127.0.0.1")})
    assert result["verdict"] == "passed", result
    case_dir = runner.store.case_dir("resident", "text_http", 1)
    report = _command_stress_report(case_dir)[1]
    assert report["count"] == report["success_count"] == 16
    assert report["concurrency"] == 8 and report["warmup_success_count"] == 2
    assert _measured_media_request_count(case_dir) == 16
    assert report["output_throughput_tokens_s"]["count"] == 16
    metrics = json.loads((case_dir / "metrics/performance.json").read_text())
    from omni_flow.utils.client.batch import TIMING_IDENTITY
    assert metrics["timing_identity"] == TIMING_IDENTITY


def test_native_measured_media_excludes_warmup_and_retains_exact_cardinality(tmp_path,text_endpoint,monkeypatch):
    case = tmp_path / "case"
    output = case / "outputs"
    output.mkdir(parents=True)
    from omni_flow.ci.benchmark.test_native_client import spec
    from omni_flow.ci.benchmark.native_client_contract import Prepared
    import importlib
    module=importlib.import_module(__name__)
    def prepare(options,requests,warmup,*,directory):
        def evaluate(row,path):
            path.mkdir(parents=True,exist_ok=True)
            Image.new("RGB",(2,2),"red").save(path/"image.png")
            return dict(ok=True,output_media=str(path/"image.png"))
        return Prepared([spec(options["url"]) for _ in range(requests)],
                        [spec(options["url"]) for _ in range(warmup)],evaluate)
    monkeypatch.setattr(module,"prepare_media",prepare,raising=False)
    args=type("Args",(),{})()
    vars(args).update(requests=3,concurrency=2,warmup=1,warmup_concurrency=1,request_timeout_s=5,
        metric=[],output=output/"performance.json",prepare=__name__+":prepare_media",client_options={"url":text_endpoint})
    report=native_benchmark.run(args)
    assert report["passed"]
    all_media = list(output.rglob("*.png"))
    selected = _select_measured_media_sources(case, all_media)
    assert len(all_media) == 4 and len(selected) == 3
    assert all("measured-" in str(path) for path in selected)
    assert _measured_media_request_count(case) == 3
    # Exercise the retained-judge boundary too: native clients name their
    # measured directories differently from legacy command-stress clients.
    from omni_flow.ci.artifacts import ArtifactStore
    from omni_flow.ci.media import canonicalize_images
    from omni_flow.ci.comparisons.artifacts import write_retained_case_manifest
    from omni_flow.ci.manual_review import _is_measured
    store = ArtifactStore(RunContext("case", tmp_path, "fixture", "local", "quality"))
    store._ensure_case_layout(case)
    records = canonicalize_images(store, case, selected)
    retained = write_retained_case_manifest(
        case_dir=case, run_root=store.run_root, modality="image", records=records,
        source_run_id="native-media", measured_only=True)
    samples = json.loads(retained.read_text())["samples"]
    assert [sample["sample_id"] for sample in samples] == [f"request-{i:06d}" for i in range(3)]
    assert all(sample["phase"] == "measured" and _is_measured(sample["source_path"]) for sample in samples)
    assert not _is_measured("outputs/native/warmup-000000/image.png")
    for change in ("lifecycle", "termination", "missing_warmup", "duplicate_ids", "wrong_phase", "version"):
        broken = copy.deepcopy(report)
        if change == "lifecycle":
            broken["lifecycle_errors"] = ["unconfirmed cleanup"]
        elif change == "termination":
            broken["termination"]["requested"] = True
        elif change == "missing_warmup":
            broken["warmup_results"] = []
        elif change == "duplicate_ids":
            broken["results"][1]["request_id"] = 0
        elif change == "wrong_phase":
            broken["results"][0]["phase"] = "warmup"
        else:
            broken["contract_version"] = 1
        args.output.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="physical cleanup"):
            _measured_media_request_count(case)


def test_timing_identity_is_opt_in_for_historical_baselines():
    validate_timing_contract({}, {"dimensions": {}})
    validate_timing_contract({"timing_identity": {"a": TIMING}}, {"dimensions": {"timing_identity": {"a": TIMING}}})
    with pytest.raises(ValueError, match="timing_identity"):
        validate_timing_contract({"timing_identity": {"a": TIMING}}, {"dimensions": {}})
    with pytest.raises(ValueError, match="timing_identity"):
        validate_timing_contract({}, {"dimensions": {"timing_identity": {"a": TIMING}}})
    with pytest.raises(ValueError, match="timing_identity"):
        validate_timing_contract({"timing_identity": {}}, {"dimensions": {}})


def test_lion_native_clients_keep_explicit_suites_profiles_load_and_gate_values():
    path = ROOT / "omni_flow/examples/longcat_lion/ci/ci.yaml"
    if not path.is_file():
        pytest.skip("optional longcat_lion example not present")
    after = yaml.safe_load(path.read_text())
    assert after["profiles"]["quick"]["include_suites"] == ["stream_perf", "openai_multimodal_accuracy"]
    assert after["profiles"]["release"]["include_suites"] == ["stream_perf", "openai_multimodal_accuracy"]
    m = apply_workload_profile(load_manifest(path), "release", suite_ids=["stream_perf_resident", "text_http_resident"])
    for suite in m.suites[-2:]:
        assert suite.restart_policy == "per_run"
        run = suite.runs[0]
        assert run.performance.timing_identity == "rust-client-send-to-drain-v1"
        assert "benchmark.native_benchmark --prepare" in run.command
        assert run.performance.blocking and run.performance.missing_baseline == "fail"
        assert '--requests "16"' in run.command or '--requests 16' in run.command
        assert '--concurrency 8' in run.command
        assert '--warmup 2' in run.command
    stages = discover_example_stages(ROOT, {"root": "omni_flow/examples/longcat_lion", "pattern": "**/ci/ci.yaml"})
    ordinary = select_discovered_stages(stages, model_names=["longcat_lion"], workload_profile="release")
    assert all("resident" not in stage["suite"] for stage in ordinary[0])
    explicit = select_discovered_stages(stages, model_names=["longcat_lion"], suite_ids=["stream_perf_resident", "text_http_resident"], workload_profile="release")
    assert {stage["suite"] for stage in explicit[0]} == {"stream_perf_resident", "text_http_resident"}
