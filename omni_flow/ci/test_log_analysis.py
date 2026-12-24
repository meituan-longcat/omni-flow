from __future__ import annotations

import hashlib
import json
import shlex
import sys
from pathlib import Path

import pytest

from omni_flow.ci.context import RunContext
from omni_flow.ci.log_analysis import (
    LogAnalysisConfig,
    LogPathError,
    LogRule,
    analyze_logs,
)
from omni_flow.ci.manifest import Manifest, PerformanceSpec, LogAnalysisSpec
from omni_flow.ci.runner import SuiteRunner, _background_ownership, _owned_log_candidate


def test_defaults_detect_specific_failures_without_generic_error_false_positive(
    tmp_path,
):
    run_root = tmp_path / "run"
    logs = run_root / "logs"
    logs.mkdir(parents=True)
    (logs / "service.log").write_text(
        "error budget is healthy\n"
        "2026-08-18 09:00:00 [ERROR] worker registration failed\n"
        "Traceback (most recent call last):\n"
        "RuntimeError: request failed\n"
        "CUDA out of memory. Tried to allocate 1 GiB\n"
        '{"kind":"error","message":"worker stopped"}\n',
        encoding="utf-8",
    )

    report = analyze_logs(run_root, log_directories=["logs"])

    assert report["passed"] is False
    assert report["summary"]["match_count"] == 4
    assert [(item["line"], item["rule"]) for item in report["matches"]] == [
        (2, "structured_error"),
        (3, "python_traceback"),
        (5, "cuda_oom"),
        (6, "omni_error_frame"),
    ]
    assert all("error budget" not in item["excerpt"] for item in report["matches"])


@pytest.mark.parametrize(
    "line,rule",
    [
        ("2026-08-18 09:00:00 [ERROR] worker exited", "structured_error"),
        ("[FATAL] worker exited", "fatal"),
        ("thread 'main' panicked at source.rs:10", "panic"),
        ("torch.cuda.OutOfMemoryError: CUDA OOM", "cuda_oom"),
        ("HCCL runtime error: link down", "npu_error"),
        ("Segmentation fault (core dumped)", "segmentation_fault"),
        ("Omni response kind:error", "omni_error_frame"),
    ],
)
def test_each_default_runtime_signature(line, rule, tmp_path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "service.log").write_text(line + "\n", encoding="utf-8")

    report = analyze_logs(run_root, files=["service.log"])

    assert rule in {item["rule"] for item in report["matches"]}
    assert report["passed"] is False


def test_custom_rules_ignore_patterns_allowances_and_nonblocking_mode(tmp_path):
    run_root = tmp_path / "run"
    logs = run_root / "logs"
    logs.mkdir(parents=True)
    (logs / "worker.log").write_text(
        "CODE42 expected during shutdown\nCODE42 first\nCODE42 second\nWARN7\n",
        encoding="utf-8",
    )
    config = LogAnalysisConfig(
        rules=(
            LogRule("code42", r"\bCODE42\b", allowed_count=1),
            LogRule("warning", r"\bWARN7\b", fatal=False),
        ),
        ignore_patterns=(r"expected during shutdown",),
    )

    report = analyze_logs(run_root, files=[logs / "worker.log"], config=config)

    by_id = {item["id"]: item for item in report["rules"]}
    assert by_id["code42"]["count"] == 2
    assert by_id["code42"]["excess_count"] == 1
    assert by_id["code42"]["blocking"] is True
    assert by_id["warning"]["count"] == 1
    assert by_id["warning"]["blocking"] is False
    assert report["passed"] is False

    report_only = analyze_logs(
        run_root,
        files=["logs/worker.log"],
        config=LogAnalysisConfig(rules=config.rules, fatal_blocking=False),
    )
    assert report_only["passed"] is True


def test_structured_json_and_excerpt_truncation(tmp_path):
    run_root = tmp_path / "run"
    logs = run_root / "logs"
    metrics = run_root / "metrics"
    logs.mkdir(parents=True)
    metrics.mkdir()
    (logs / "node.log").write_text("FATAL: " + "x" * 100 + "\n", encoding="utf-8")

    report = analyze_logs(
        run_root,
        log_directories=[logs],
        config=LogAnalysisConfig(excerpt_chars=24),
        output_path="metrics/log-analysis.json",
    )

    written = json.loads((metrics / "log-analysis.json").read_text(encoding="utf-8"))
    assert written == report
    assert report["matches"][0]["file"] == "logs/node.log"
    assert report["matches"][0]["line"] == 1
    assert report["matches"][0]["count"] == 1
    assert len(report["matches"][0]["excerpt"]) == 24
    assert report["matches"][0]["excerpt"].endswith("…")


@pytest.mark.parametrize(
    "policy,passed,status",
    [
        ("fail", False, "rejected_truncated"),
        ("skip", True, "skipped_truncated"),
    ],
)
def test_truncated_fail_and_skip_policies(tmp_path, policy, passed, status):
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "large.log").write_text("safe line\n" * 20, encoding="utf-8")

    report = analyze_logs(
        run_root,
        files=["large.log"],
        config=LogAnalysisConfig(max_file_bytes=20, truncation_policy=policy),
    )

    assert report["passed"] is passed
    assert report["files"][0]["status"] == status
    assert report["issues"][0]["kind"] == "truncated"


def test_scan_head_and_tail_preserve_real_line_numbers(tmp_path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    source = run_root / "large.log"
    source.write_text(
        "FATAL: at head\n" + "padding-line\n" * 30 + "panic: at tail\n",
        encoding="utf-8",
    )

    head = analyze_logs(
        run_root,
        files=[source],
        config=LogAnalysisConfig(max_file_bytes=40, truncation_policy="scan_head"),
    )
    tail = analyze_logs(
        run_root,
        files=[source],
        config=LogAnalysisConfig(max_file_bytes=40, truncation_policy="scan_tail"),
    )

    assert [(item["line"], item["rule"]) for item in head["matches"]] == [(1, "fatal")]
    assert [(item["line"], item["rule"]) for item in tail["matches"]] == [(32, "panic")]


@pytest.mark.parametrize(
    "policy,passed,status",
    [
        ("fail", False, "rejected_binary"),
        ("skip", True, "skipped_binary"),
    ],
)
def test_binary_policy(tmp_path, policy, passed, status):
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "binary.log").write_bytes(b"prefix\0FATAL: hidden\n")

    report = analyze_logs(
        run_root,
        files=["binary.log"],
        config=LogAnalysisConfig(binary_policy=policy),
    )

    assert report["passed"] is passed
    assert report["files"][0]["status"] == status
    assert report["matches"] == []


@pytest.mark.parametrize("repeat", [2900, 6000])
def test_utf8_text_crossing_binary_probe_boundaries_is_not_binary(tmp_path, repeat):
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "unicode.log").write_text("故" * repeat, encoding="utf-8")

    report = analyze_logs(
        run_root,
        files=["unicode.log"],
        config=LogAnalysisConfig(binary_probe_bytes=8192),
    )

    assert report["passed"] is True
    assert report["files"][0]["binary"] is False
    assert report["files"][0]["status"] == "scanned"


@pytest.mark.parametrize("policy,passed", [("fail", False), ("skip", True)])
def test_missing_policy(tmp_path, policy, passed):
    run_root = tmp_path / "run"
    run_root.mkdir()

    report = analyze_logs(
        run_root,
        files=["missing.log"],
        config=LogAnalysisConfig(missing_policy=policy),
    )

    assert report["passed"] is passed
    assert report["issues"] == [
        {
            "file": "missing.log",
            "kind": "missing_file",
            "policy": policy,
            "blocking": policy == "fail",
            "message": "requested log file does not exist",
        }
    ]


def test_rejects_escape_and_symlink_inputs_and_output(tmp_path):
    run_root = tmp_path / "run"
    logs = run_root / "logs"
    logs.mkdir(parents=True)
    outside = tmp_path / "outside.log"
    outside.write_text("FATAL: external\n", encoding="utf-8")
    (logs / "linked.log").symlink_to(outside)

    with pytest.raises(LogPathError, match="escapes run root"):
        analyze_logs(run_root, files=[outside])
    with pytest.raises(LogPathError, match="symlinked log input"):
        analyze_logs(run_root, files=["logs/linked.log"])
    with pytest.raises(LogPathError, match="symlinked log input"):
        analyze_logs(run_root, log_directories=["logs"])

    safe = logs / "safe.log"
    safe.write_text("ok\n", encoding="utf-8")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (run_root / "linked-output").symlink_to(outside_dir, target_is_directory=True)
    with pytest.raises(LogPathError, match="escapes run root"):
        analyze_logs(
            run_root,
            files=[safe],
            output_path="linked-output/report.json",
        )


def test_rejects_symlink_run_root_and_requires_explicit_scope(tmp_path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    alias = tmp_path / "run-alias"
    alias.symlink_to(run_root, target_is_directory=True)

    with pytest.raises(LogPathError, match="run root must not be a symlink"):
        analyze_logs(alias, files=["x.log"])
    with pytest.raises(ValueError, match="at least one log"):
        analyze_logs(run_root)


@pytest.mark.parametrize(
    "field,value",
    [
        ("truncation_policy", "unknown"),
        ("binary_policy", "decode"),
        ("missing_policy", "ignore"),
    ],
)
def test_rejects_unknown_file_policies(field, value):
    with pytest.raises(ValueError, match=f"unsupported {field}"):
        LogAnalysisConfig(**{field: value})


def _runner_manifest(*, start: str = "true", suite_log_analysis=None, accuracy=False):
    run = {"id": "case", "command": "printf 'ordinary output'"}
    if accuracy:
        run.update(
            {
                "case_type": "accuracy",
                "assertions": {
                    "evaluators": [
                        {
                            "id": "contains",
                            "kind": "direct_score",
                            "metric": "contains",
                            "reference": "ordinary",
                            "blocking": True,
                            "tolerance": {"absolute_floor": 1.0},
                        }
                    ],
                },
            }
        )
    suite = {
        "id": "smoke",
        "trigger": "pr",
        "level": "quality" if accuracy else "smoke",
        "deployment": "local",
        "restart_policy": "once",
        "runs": [run],
    }
    if suite_log_analysis is not None:
        suite["log_analysis"] = suite_log_analysis
    return Manifest.model_validate(
        {
            "schema_version": "1.0",
            "name": "log-model",
            "runtime": {
                "accelerator_cleanup": False,
                "cleanup_shm": False,
                "model_revision": "log-model-r1",
            },
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": start, "stop": "true"}],
                },
            },
            "suites": [suite],
        }
    )


def test_manifest_log_analysis_schema_validates_rules_and_scope_overrides():
    manifest = _runner_manifest(
        suite_log_analysis={
            "allowed_count": 2,
            "truncation_policy": "scan_tail",
            "rules": [
                {
                    "id": "custom-failure",
                    "pattern": "CODE-[0-9]+",
                    "allowed_count": 1,
                    "fatal": True,
                }
            ],
            "ignore_patterns": ["known benign"],
        },
    )
    policy = manifest.suites[0].log_analysis
    assert policy is not None
    assert policy.rules[0].id == "custom-failure"
    assert policy.truncation_policy == "scan_tail"
    assert manifest.runtime.log_analysis.enabled is True

    with pytest.raises(ValueError, match="invalid log rule"):
        _runner_manifest(
            suite_log_analysis={
                "rules": [{"id": "bad", "pattern": "("}],
            }
        )


def test_runner_blocks_case_owned_fatal_log(tmp_path):
    manifest = _runner_manifest()
    manifest.suites[0].runs[0].command = "printf 'FATAL: request silently failed\\n'"
    context = RunContext("case-log", tmp_path, manifest.name, "local", "smoke")

    summary = SuiteRunner(manifest, context).run("smoke", suite_ids=["smoke"])

    assert summary["verdict"] == "failed"
    run = summary["suites"][0]["runs"][0]
    assert run["failure_category"] == "log"
    assert run["log_analysis"]["passed"] is False
    report_path = tmp_path / "case-log" / run["log_analysis"]["report_path"]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert [(item["rule"], item["file"]) for item in report["matches"]] == [
        ("fatal", report["matches"][0]["file"]),
    ]
    assert report["matches"][0]["file"].endswith("/logs/stdout.txt")


def test_deployment_log_blocks_suite_and_prevents_baseline_capture(tmp_path):
    manifest = _runner_manifest(
        start="printf 'FATAL: lifecycle returned zero but failed\\n'",
        accuracy=True,
    )
    baseline_root = tmp_path / "baselines"
    context = RunContext("deployment-log", tmp_path, manifest.name, "local", "quality")

    summary = SuiteRunner(
        manifest,
        context,
        baseline_root=baseline_root,
        record_baselines=True,
        git_sha="a" * 40,
    ).run("quality", suite_ids=["smoke"])

    suite = summary["suites"][0]
    assert summary["verdict"] == suite["verdict"] == "failed"
    assert suite["runs"][0]["verdict"] == "passed"
    assert "blocking log signatures" in suite["failure"]
    assert suite["log_analysis"][0]["passed"] is False
    assert suite["log_analysis"][0]["matches"][0]["rule"] == "fatal"
    assert list(baseline_root.glob("**/candidates/*.json")) == []


def test_deployment_scans_conventional_run_owned_service_log(tmp_path):
    manifest = _runner_manifest(
        start=(
            "printf 'Traceback (most recent call last):\\n' "
            '> "$OMNI_CI_ARTIFACT_DIR/service.log"'
        ),
    )
    context = RunContext("service-log", tmp_path, manifest.name, "local", "smoke")

    summary = SuiteRunner(manifest, context).run("smoke", suite_ids=["smoke"])

    suite = summary["suites"][0]
    assert suite["verdict"] == "failed"
    report = suite["log_analysis"][0]
    assert report["passed"] is False
    assert any(
        match["rule"] == "python_traceback" and match["file"].endswith("/service.log")
        for match in report["matches"]
    )
    retained = report["retained_logs"][0]
    snapshot = tmp_path / "service-log" / retained["path"]
    original = tmp_path / "service-log" / "service.log"
    assert retained["source"] == "service.log"
    assert snapshot != original
    # A later deployment uses shell redirection to truncate the same path.
    original.write_text("next deployment ready\n", encoding="utf-8")
    assert snapshot.read_text(encoding="utf-8") == "Traceback (most recent call last):\n"
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == retained["sha256"]


def test_deployment_log_gate_snapshots_before_expected_cleanup_noise(tmp_path):
    manifest = _runner_manifest(start="true")
    manifest.deployments["local"].nodes[0].stop = (
        "printf 'Traceback (most recent call last):\\n' "
        '>> "$OMNI_CI_ARTIFACT_DIR/service.log"'
    )
    context = RunContext("cleanup-log", tmp_path, manifest.name, "local", "smoke")

    summary = SuiteRunner(manifest, context).run("smoke", suite_ids=["smoke"])

    suite = summary["suites"][0]
    assert suite["verdict"] == "passed"
    assert suite["log_analysis"][0]["passed"] is True
    service_log = tmp_path / "cleanup-log" / "service.log"
    assert "Traceback (most recent call last):" in service_log.read_text(
        encoding="utf-8"
    )


def test_deployment_scans_manifest_configured_owned_log_directory(tmp_path):
    manifest = _runner_manifest(
        start=(
            'mkdir -p "$OMNI_CI_ARTIFACT_DIR/pd/run/logs"; '
            "printf 'CUDA out of memory\\n' "
            '> "$OMNI_CI_ARTIFACT_DIR/pd/run/logs/worker.log"'
        ),
        suite_log_analysis={"directories": ["pd/run/logs"]},
    )
    context = RunContext("nested-log", tmp_path, manifest.name, "local", "smoke")

    summary = SuiteRunner(manifest, context).run("smoke", suite_ids=["smoke"])

    report = summary["suites"][0]["log_analysis"][0]
    assert report["passed"] is False
    assert any(
        match["rule"] == "cuda_oom" and match["file"] == "pd/run/logs/worker.log"
        for match in report["matches"]
    )


@pytest.fixture
def native_log_endpoint():
    import io
    import threading
    import wave
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    calls=[]
    memory=io.BytesIO()
    pcm=b"\0\0"*160+b"FATAL: media payload"
    if len(pcm)%2: pcm+=b"\0"
    with wave.open(memory,"wb") as output:
        output.setparams((1,2,16000,0,"NONE","none"));output.writeframes(pcm)
    audio=memory.getvalue()
    class Handler(BaseHTTPRequestHandler):
        protocol_version="HTTP/1.1"
        def log_message(self,*args): pass
        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200);self.send_header("Content-Length",str(len(audio)));self.end_headers()
            try: self.wfile.write(audio);self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError): pass
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try: yield server.server_port,calls
    finally: server.shutdown();server.server_close();thread.join(5)


def _native_log_manifest(tmp_path,port,*,fatal=False):
    from omni_flow.utils.client import batch as native_client
    manifest=_runner_manifest()
    run=manifest.suites[0].runs[0]
    config=tmp_path/"speech-input.json"
    config.write_text('{"payload_defaults":{"model":"cpu-wire-fixture"}}')
    options=dict(request_config=str(config),argv=["python","offline-input-description.py","hello",
        "{request_dir}/reply.wav","{request_dir}/metrics.json"])
    run.command=(f"OMNI_FLOW_TTS_PORT={port} OMNI_FLOW_TTS_STREAM=0 {shlex.quote(sys.executable)} "
        "-m omni_flow.ci.benchmark.native_benchmark "
        "--prepare omni_flow.ci.benchmark.tts.native:prepare_cli "
        f"--client-options {shlex.quote(json.dumps(options))} --requests 1 --concurrency 1 --warmup 1 "
        '--output "$OMNI_CI_OUTPUT_DIR/performance.json"')
    if fatal:
        # The measured native request succeeds. A separate Rust owner emits a
        # startup diagnostic only into the run-owned native child log. Keeping
        # its exit out of the case status proves that the log gate blocks it.
        prepare=("import json,pathlib,sys; p=pathlib.Path(sys.argv[1]); "
            "v=json.loads(p.with_name('plan.json').read_text()); "
            "v.pop('_private_headers',None); "
            "[item.update(headers={}) for phase in ('warmup','requests') for item in v.get(phase,[])]; "
            "v[' FATAL: native child-only failure']=True; p.write_text(json.dumps(v))")
        run.command+=(f" && {shlex.quote(sys.executable)} -c {shlex.quote(prepare)} "
            '"$OMNI_CI_OUTPUT_DIR/performance.native/diagnostic-plan.json"'
            f" && ({shlex.quote(native_client.executable())} --plan "
            '"$OMNI_CI_OUTPUT_DIR/performance.native/diagnostic-plan.json" --output '
            '"$OMNI_CI_OUTPUT_DIR/performance.native/diagnostic-events.json" >> '
            '"$OMNI_CI_OUTPUT_DIR/performance.native/native.log" 2>&1 || true)')
    run.case_type="performance"
    run.performance=PerformanceSpec.model_validate(dict(result_path="${OMNI_CI_OUTPUT_DIR}/performance.json",
        field_map={"request_throughput_rps":"request_throughput_rps","request_duration_ms":"request_duration_ms"},
        timing_identity=native_client.TIMING_IDENTITY,warmup={"minimum_successes":1},
        missing_baseline="record",blocking=True))
    return manifest


def test_command_stress_child_logs_are_run_owned_and_blocking(tmp_path,native_log_endpoint):
    port,calls=native_log_endpoint
    manifest=_native_log_manifest(tmp_path,port,fatal=True)
    context=RunContext("stress-log",tmp_path,manifest.name,"local","smoke")
    summary=SuiteRunner(manifest,context).run("smoke",suite_ids=["smoke"])
    run_summary=summary["suites"][0]["runs"][0]
    assert len(calls)==2  # Real native warmup and measured HTTP requests.
    assert run_summary["verdict"]=="failed"
    report_path=tmp_path/"stress-log"/run_summary["log_analysis"]["report_path"]
    report=json.loads(report_path.read_text())
    assert any(match["rule"]=="fatal" and match["file"].endswith("performance.native/native.log")
        for match in report["matches"])
    native_log=next((tmp_path/"stress-log").glob("**/performance.native/native.log"))
    assert "unknown field" in native_log.read_text() and "FATAL" in native_log.read_text()
    assert (native_log.parent/".native-plan-owner").is_file()


def test_command_stress_media_artifacts_are_not_scanned_as_logs(tmp_path,native_log_endpoint):
    port,calls=native_log_endpoint
    manifest=_native_log_manifest(tmp_path,port)
    context=RunContext("stress-media",tmp_path,manifest.name,"local","smoke")
    summary=SuiteRunner(manifest,context).run("smoke",suite_ids=["smoke"])
    run_summary=summary["suites"][0]["runs"][0]
    assert run_summary["verdict"]=="passed",run_summary
    assert run_summary["log_analysis"]["passed"] is True and len(calls)==2
    artifacts=list((tmp_path/"stress-media").glob("**/performance.native/*-*/reply.wav"))
    assert len(artifacts)==2 and all(b"FATAL" in artifact.read_bytes() for artifact in artifacts)


def test_native_child_log_symlink_is_rejected_after_real_owner_run(tmp_path,native_log_endpoint):
    port,_=native_log_endpoint
    manifest=_native_log_manifest(tmp_path,port)
    context=RunContext("native-log-symlink",tmp_path,manifest.name,"local","smoke")
    runner=SuiteRunner(manifest,context)
    summary=runner.run("smoke",suite_ids=["smoke"])
    assert summary["suites"][0]["runs"][0]["verdict"]=="passed"
    run_root=tmp_path/"native-log-symlink"
    native_log=next(run_root.glob("**/performance.native/native.log"))
    outside=tmp_path/"outside.log";outside.write_text("FATAL: outside ownership\n")
    native_log.unlink();native_log.symlink_to(outside)
    case_dir=next(run_root.glob("cases/**/case.json")).parent
    with pytest.raises(LogPathError,match="symlinked log input"):
        runner._analyze_case_logs(case_dir,attempt=2,spec=LogAnalysisSpec())


def test_suite_log_ignore_override_applies_to_case_and_deployment(tmp_path):
    manifest = _runner_manifest(
        start="printf 'FATAL: known benign lifecycle message\\n'",
        suite_log_analysis={"ignore_patterns": ["known benign"]},
    )
    manifest.suites[0].runs[0].command = "printf 'FATAL: known benign case message\\n'"
    context = RunContext("ignored-log", tmp_path, manifest.name, "local", "smoke")

    summary = SuiteRunner(manifest, context).run("smoke", suite_ids=["smoke"])

    assert summary["verdict"] == "passed"
    suite = summary["suites"][0]
    assert suite["runs"][0]["log_analysis"]["passed"] is True
    assert suite["log_analysis"][0]["passed"] is True


def test_runner_accepts_only_exact_run_owned_background_log_namespace(tmp_path):
    run_root = tmp_path / "run"
    owned = run_root / "logs/nodes/service-start.log"
    service_output = run_root / "service_outputs/media/result.log"
    outside = tmp_path / "other-run/logs/nodes/service-start.log"
    assert _owned_log_candidate(run_root, str(owned)) == owned
    assert _owned_log_candidate(run_root, str(service_output)) is None
    assert _owned_log_candidate(run_root, str(outside)) is None

    result = {
        "phase": "start",
        "node_id": "service",
        "stdout": json.dumps(
            {
                "node_id": "service",
                "run_id": "owned-run",
                "log_path": str(owned),
            }
        ),
    }
    assert _background_ownership(result, "owned-run")["log_path"] == str(owned)
    assert _background_ownership(result, "other-run") is None


def test_shared_startup_failure_retains_logs_before_following_deployment(tmp_path, monkeypatch):
    from omni_flow.ci.lifecycle import DeploymentLifecycle
    from omni_flow.ci.planner import build_execution_plan

    manifest = _runner_manifest()
    runner = SuiteRunner(manifest, RunContext('startup-logs', tmp_path, manifest.name, 'local', 'smoke'))
    plan = build_execution_plan(manifest, 'smoke').suites[0]
    content = 'FATAL: original startup failed\n'

    def start(lifecycle):
        lifecycle.store.atomic_write_text(lifecycle.store.run_root/'service.log', content)
        raise TimeoutError('original readiness timeout')

    monkeypatch.setattr(DeploymentLifecycle, 'start', start)
    results = runner._run_shared_deployment([plan, plan], fail_fast=False)
    failed = results[0]
    assert failed['verdict'] == 'failed'
    assert failed['failure'].startswith('original readiness timeout')
    assert 'blocking log signatures' in failed['failure']
    assert results[1]['verdict'] == 'not_run'
    report = failed['log_analysis'][0]
    retained = runner.store.run_root / report['retained_logs'][0]['path']
    (runner.store.run_root/'service.log').write_text('replacement deployment\n')
    assert retained.read_text() == content
    assert report['summary']['match_count'] == 1
    assert (runner.store.run_root/report['report_path']).is_file()


def test_shared_startup_log_analysis_failure_preserves_original_exception(tmp_path, monkeypatch):
    from omni_flow.ci.lifecycle import DeploymentLifecycle
    from omni_flow.ci.planner import build_execution_plan

    manifest = _runner_manifest()
    runner = SuiteRunner(manifest, RunContext('startup-analyzer', tmp_path, manifest.name, 'local', 'smoke'))
    plan = build_execution_plan(manifest, 'smoke').suites[0]

    def start(lifecycle):
        raise TimeoutError('primary readiness failure')

    def analyze(*args, **kwargs):
        raise OSError('secondary analyzer failure')

    monkeypatch.setattr(DeploymentLifecycle, 'start', start)
    monkeypatch.setattr(runner, '_analyze_deployment_logs', analyze)
    result = runner._run_shared_deployment([plan], fail_fast=False)[0]
    assert result['failure'].startswith('primary readiness failure; ')
    assert 'secondary analyzer failure' in result['failure']
    assert result['verdict'] == 'failed'


def test_case_log_analysis_prunes_subdirs_under_native_plan_owner(tmp_path, monkeypatch):
    import os

    manifest = _runner_manifest()
    runner = SuiteRunner(
        manifest, RunContext("native-prune", tmp_path, manifest.name, "local", "smoke")
    )
    case_dir = runner.store.case_dir("smoke", "case", 1)
    native_dir = case_dir / "outputs" / "prefill" / "native"
    measured = native_dir / "measured-000001"
    measured.mkdir(parents=True)
    (native_dir / ".native-plan-owner").write_text("owned\n")
    (native_dir / "native.log").write_text("clean native client log\n")
    (measured / "payload.json").write_text("{}\n")

    visited: list[str] = []
    real_walk = os.walk

    def tracked_walk(top, *args, **kwargs):
        for dirpath, dirnames, filenames in real_walk(top, *args, **kwargs):
            visited.append(dirpath)
            yield dirpath, dirnames, filenames

    monkeypatch.setattr(os, "walk", tracked_walk)
    report = runner._analyze_case_logs(case_dir, attempt=1, spec=LogAnalysisSpec())
    assert report["passed"] is True
    assert str(native_dir) not in visited
    assert str(measured) not in visited
    attempt_report = json.loads(
        (case_dir / "metrics" / "log-analysis-attempt-001.json").read_text()
    )
    assert any(item["path"].endswith("native/native.log") for item in attempt_report["files"])
