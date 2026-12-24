"""End-to-end tests for Rust sustained-duration closed-loop load and CI integration."""
from __future__ import annotations

import http.server
import json
import socketserver
import threading
import time
from pathlib import Path

from omni_flow.ci.benchmark.native_report import command_report
from omni_flow.ci.client_report import _validate_measured_client_report
from omni_flow.ci.comparisons.action import compare as compare_actions
from omni_flow.ci.context import RunContext
from omni_flow.ci.heterogeneous_batch import validate_report as validate_heterogeneous
from omni_flow.ci.manifest import Manifest
from omni_flow.ci.mixed_schedule import build_schedule
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import SuiteRunner
from omni_flow.ci.workload_profile import apply_workload_profile
from omni_flow.utils.client import batch as native_client


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _start_echo_server():
    seen_sessions: list[str] = []
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            sid = payload.get("session_id") or (payload.get("metadata") or {}).get("session_id")
            if sid is not None:
                with lock:
                    seen_sessions.append(str(sid))
            time.sleep(0.015)
            response = json.dumps({"text": f"reply-{payload.get('idx', 0)}"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    server = _ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, seen_sessions


def test_native_batch_sustained_duration_passes_strict_client_report_contract(tmp_path: Path, monkeypatch) -> None:
    binary = Path("/tmp/cargo-ci-phase2/release/omni-benchmark-client")
    if binary.is_file():
        monkeypatch.setenv("OMNI_FLOW_BENCHMARK_CLIENT", str(binary))

    server, seen_sessions = _start_echo_server()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1/audio/transcriptions"
        specs = [
            {
                "url": url,
                "body": json.dumps({"idx": i, "session_id": f"sess-{i}"}).encode("utf-8"),
                "headers": {"content-type": "application/json"},
                "framing": "json",
                "terminal": None,
                "output_json_pointers": ["/text"],
            }
            for i in range(4)
        ]
        native_dir = tmp_path / "native"
        raw = native_client.run_batch(
            specs,
            [specs[0]],
            concurrency=2,
            warmup_concurrency=1,
            timeout_s=5.0,
            directory=native_dir,
            min_duration_s=0.25,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert raw["passed"] is True
    assert raw["arrival_schedule"] == "sustained-closed-loop-v1"
    assert raw["not_started_request_count"] == 0
    assert len(raw["requests"]) > 4
    assert native_client.measured_wall_s(raw) >= 0.25
    assert any(sid.endswith("-p1") for sid in seen_sessions)

    evaluated = [{"ok": True, "error": ""} for _ in raw["requests"]]
    warmups = [{"ok": True, "error": ""} for _ in raw["warmup"]]
    report = command_report(
        raw,
        evaluated,
        warmups,
        requests=raw["requested_count"],
        concurrency=2,
        warmup=1,
        warmup_concurrency=1,
        directory=native_dir,
        metrics=(),
    )
    assert report["passed"] is True
    assert report["measurement_policy"]["min_duration_s"] == 0.25
    assert report["measurement_policy"]["template_request_count"] == 4
    assert report["measurement_policy"]["completed_passes"] >= 2
    validated_count = _validate_measured_client_report(report)
    assert validated_count == len(raw["requests"])


def test_action_ab_and_heterogeneous_batch_validate_sustained_multi_pass_reports(tmp_path: Path) -> None:
    baseline_samples = []
    results = []
    for pass_idx in range(3):
        for tpl_idx in range(4):
            req_id = pass_idx * 4 + tpl_idx
            rdir = tmp_path / f"measured-{req_id:06d}"
            rdir.mkdir()
            prompt = f"task-{tpl_idx}"
            (rdir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
            actions = [[float(tpl_idx + 1), float(tpl_idx + 2) * 0.5 + pass_idx * 1e-5]]
            (rdir / "actions.json").write_text(
                json.dumps({"passed": True, "actions": actions}) + "\n", encoding="utf-8"
            )
            if pass_idx == 0:
                baseline_samples.append(
                    {"sample_id": str(tpl_idx), "prompt": prompt, "actions": actions}
                )
            results.append(
                {
                    "request_id": req_id,
                    "template_request_id": tpl_idx,
                    "pass_index": pass_idx,
                    "request_dir": str(rdir),
                    "ok": True,
                }
            )
    stress_path = tmp_path / "stress.json"
    stress_path.write_text(
        json.dumps(
            {
                "passed": True,
                "requests": len(results),
                "concurrency": 4,
                "measurement_policy": {
                    "min_duration_s": 180.0,
                    "template_request_count": 4,
                    "completed_passes": 3,
                },
                "results": results,
            }
        ),
        encoding="utf-8",
    )
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps({"schema_version": "1.0", "samples": baseline_samples}),
        encoding="utf-8",
    )

    iso = validate_heterogeneous(
        stress_path,
        expected_requests=4,
        expected_concurrency=4,
        identity_file="prompt.txt",
        artifact_files=["actions.json"],
    )
    assert iso["passed"] is True
    assert iso["total_measured_requests"] == 12

    ab = compare_actions(
        stress_path,
        baseline_path,
        minimum_cosine=0.999,
        maximum_mae=0.01,
        candidate_file="actions.json",
    )
    assert ab["passed"] is True
    assert ab["sample_count"] == 12
    assert ab["score"] == 1.0
    assert ab["concurrent_correctness"]["pass_count"] == 3
    assert ab["concurrent_correctness"]["first_pass_score"] == 1.0
    assert ab["concurrent_correctness"]["min_pass_score"] == 1.0


def test_workload_profile_and_mixed_batch_measure_sustained_throughput(tmp_path: Path) -> None:
    manifest = Manifest.model_validate(
        {
            "name": "sustained-fixture",
            "profiles": {
                "quick": {
                    "concurrency": 4,
                    "text_requests": 8,
                    "audio_requests": 8,
                    "image_requests": 6,
                    "video_requests": 4,
                    "diffusion_steps": 8,
                    "image_height": 1024,
                    "image_width": 1024,
                    "video_height": 256,
                    "video_width": 448,
                    "video_frames": 61,
                },
                "release": {
                    "concurrency": 8,
                    "text_requests": 24,
                    "audio_requests": 16,
                    "image_requests": 12,
                    "video_requests": 4,
                    "diffusion_steps": 20,
                    "image_height": 1024,
                    "image_width": 1024,
                    "video_height": 480,
                    "video_width": 832,
                    "video_frames": 121,
                },
            },
            "runtime": {"accelerator_cleanup": False, "model_revision": "fixture-r1"},
            "execution": {
                "schedule": "mixed",
                "batch_performance": {"scope_by_suite_selection": True, "missing_baseline": "record"},
            },
            "deployments": {"local": {"nodes": [{"id": "svc", "start": "true"}]}},
            "suites": [
                {
                    "id": "asr_quality",
                    "trigger": "merge",
                    "level": "quality",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "librispeech",
                            "command": "runner.py --limit 16 --concurrency 8 --min-duration-s 180",
                            "input_modalities": ["audio"],
                            "output_modalities": ["text"],
                        }
                    ],
                }
            ],
        }
    )

    quick = apply_workload_profile(manifest.model_copy(deep=True), "quick")
    release = apply_workload_profile(manifest.model_copy(deep=True), "release")
    assert "--min-duration-s" not in quick.suites[0].runs[0].command
    assert "--min-duration-s 180" in release.suites[0].runs[0].command

    plan = build_execution_plan(release, "quality", suite_ids=["asr_quality"])
    schedule = build_schedule(plan.suites, mode="mixed", modality_weights={"audio": 2})
    assert schedule[0].min_duration_s == 180.0

    runner = SuiteRunner(
        release,
        RunContext("sustained-mixed", tmp_path / "artifacts", release.name, "local", "quality"),
    )
    case_out = runner.store.case_dir("asr_quality", "librispeech", 1) / "outputs"
    case_out.mkdir(parents=True, exist_ok=True)
    (case_out / "summary.json").write_text(
        json.dumps({"measurement_policy": {"measured_request_count": 3600}}),
        encoding="utf-8",
    )
    result = runner._evaluate_mixed_batch_performance(
        plan.suites,
        schedule=schedule,
        schedule_rows=[{**schedule[0].as_dict(), "status": "passed"}],
        inventory={},
        duration_ms=180_000.0,
    )
    aggregate = json.loads((runner.store.run_root / result["aggregate"]).read_text(encoding="utf-8"))
    assert aggregate["metrics"]["mixed_batch_throughput_requests_s"]["p50"] == 20.0
    assert aggregate["metrics"]["mixed_batch_measured_requests"]["value"] == 3600.0
    assert aggregate["dimensions"]["batch_workload"][0]["min_duration_s"] == 180.0


def test_sync_template_identity_files_copies_conditioning_inputs_and_rebases_media_txt(tmp_path: Path) -> None:
    from omni_flow.ci.benchmark.native_benchmark import _sync_template_identity_files

    template_dir = tmp_path / "measured-000000"
    target_dir = tmp_path / "measured-000004"
    (template_dir / "inputs").mkdir(parents=True)
    target_dir.mkdir(parents=True)
    (template_dir / "inputs" / "conditioning.png").write_bytes(b"png-bytes")
    (template_dir / "conditioning.txt").write_text("inputs/conditioning.png\n", encoding="utf-8")
    (template_dir / "prompt.txt").write_text("describe video\n", encoding="utf-8")
    (template_dir / "media.txt").write_text(
        str((template_dir / "inputs" / "conditioning.png").resolve()) + "\n",
        encoding="utf-8",
    )

    row = {"id": "requests-4", "template_id": "requests-0"}
    _sync_template_identity_files(tmp_path, row, target_dir)

    assert (target_dir / "inputs" / "conditioning.png").read_bytes() == b"png-bytes"
    assert (target_dir / "conditioning.txt").read_text(encoding="utf-8") == "inputs/conditioning.png\n"
    assert (target_dir / "prompt.txt").read_text(encoding="utf-8") == "describe video\n"
    assert (target_dir / "media.txt").read_text(encoding="utf-8").strip() == str(
        (target_dir / "inputs" / "conditioning.png").resolve()
    )


def test_runner_summarize_uses_complete_passes_for_balanced_accuracy(tmp_path: Path) -> None:
    import argparse
    from omni_flow.ci.benchmark.runner import summarize

    class _Plugin:
        def summarize(self, rows: list[dict]) -> dict:
            correct = sum(1 for row in rows if row.get("correct"))
            return {
                "metric": "accuracy",
                "score": correct / len(rows) if rows else 0.0,
                "sample_count": len(rows),
            }

    pass0 = [
        {"sample_id": f"s{idx}", "ok": True, "completed": True, "parsed_prediction": "A", "correct": idx >= 2, "e2e_ms": 100.0, "ttft_ms": 20.0, "tpot_ms": 5.0, "output_tokens": 4, "pass_index": 0}
        for idx in range(4)
    ]
    partial_pass1 = [
        {"sample_id": f"s{idx}#p1", "ok": True, "completed": True, "parsed_prediction": "B", "correct": False, "e2e_ms": 110.0, "ttft_ms": 25.0, "tpot_ms": 6.0, "output_tokens": 4, "pass_index": 1}
        for idx in range(2)
    ]
    all_rows = pass0 + partial_pass1
    args = argparse.Namespace(
        service="svc",
        backend="openai",
        dataset="mmlu_pro",
        split="test",
        model="test-model",
        concurrency=2,
        prewarmup=0,
        warmup_concurrency=1,
        warmup_records=[],
        output=tmp_path / "out.jsonl",
    )
    report = summarize(args, _Plugin(), all_rows, 2.0, all_rows, accuracy_records=pass0)
    assert report["score"] == 0.5
    assert report["sample_count"] == 6
    assert report["measured_request_count"] == 6
    assert report["request_throughput_rps"] == 3.0
    assert report["success_rate"] == 1.0
