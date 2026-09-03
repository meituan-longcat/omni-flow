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


def test_concurrent_command_writes_canonical_atomic_summary(tmp_path: Path):
    output = tmp_path / "performance.json"
    code = (
        "import os,pathlib,time; "
        "time.sleep(0.03); "
        "p=pathlib.Path(os.environ['OMNI_STRESS_REQUEST_DIR'])/'done.txt'; "
        "p.write_text(os.environ['OMNI_STRESS_PHASE']); "
        "print(os.environ['OMNI_STRESS_REQUEST_ID'])"
    )
    result = stress.main(
        [
            "--requests",
            "6",
            "--concurrency",
            "3",
            "--warmup",
            "1",
            "--output",
            str(output),
            "--require-stdout",
            "--require-file",
            "{request_dir}/done.txt",
            "--",
            sys.executable,
            "-c",
            code,
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert report["passed"] is True
    assert report["count"] == report["success_count"] == 6
    assert report["success_rate"] == 1.0
    assert report["failure_count"] == 0
    assert report["request_throughput_rps"] > 0
    assert report["request_duration_ms"]["count"] == 6
    assert report["request_duration_ms"]["p50"] > 0
    assert report["request_duration_ms"]["p95"] >= report["request_duration_ms"]["p50"]
    assert report["request_duration_ms"]["p99"] >= report["request_duration_ms"]["p95"]
    assert len(report["warmup_results"]) == 1
    assert report["warmup_success_count"] == 1
    assert report["warmup_duration_ms"]["count"] == 1
    assert report["measurement_policy"] == {
        "warmup_excluded_from_samples": True,
        "warmup_excluded_from_wall_time": True,
        "measured_request_count": 6,
        "measured_concurrency": 3,
    }
    assert not list(tmp_path.glob(".performance.json.tmp.*"))


def test_diffusion_warmup_can_reduce_steps_without_changing_measured_requests(
    tmp_path: Path,
):
    output = tmp_path / "performance.json"
    code = (
        "import json,os,sys; "
        "print(json.dumps({'phase':os.environ['OMNI_STRESS_PHASE'],"
        "'steps':int(sys.argv[2])}))"
    )
    assert stress.main(
        [
            "--requests", "2", "--concurrency", "1", "--warmup", "1",
            "--warmup-override", "steps=8", "--output", str(output), "--",
            sys.executable, "-c", code, "--steps", "50",
        ]
    ) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["warmup_results"][0]["command"][-2:] == ["--steps", "8"]
    assert all(item["command"][-2:] == ["--steps", "50"] for item in report["results"])
    assert report["measurement_policy"]["warmup_excluded_from_samples"] is True


def test_large_attempt_stdout_is_retained_without_being_reprinted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    output = tmp_path / "large-stdout.json"
    payload_size = 1_000_000
    result = stress.main(
        [
            "--requests", "2",
            "--concurrency", "2",
            "--warmup", "0",
            "--output", str(output),
            "--require-stdout", "--",
            sys.executable, "-c", f"print('x' * {payload_size})",
        ]
    )

    captured = capsys.readouterr()
    report = json.loads(output.read_text(encoding="utf-8"))
    console_summary = json.loads(captured.out)
    assert result == 0
    assert len(captured.out) < 2_000
    assert console_summary["passed"] is True
    assert console_summary["report_path"] == str(output.absolute())
    assert all(item["stdout_bytes"] == payload_size + 1 for item in report["results"])
    assert all(
        (Path(item["request_dir"]) / "stdout.txt").stat().st_size
        == payload_size + 1
        for item in report["results"]
    )


def test_any_failed_request_returns_nonzero_but_keeps_report(tmp_path: Path):
    output = tmp_path / "failed.json"
    code = (
        "import os,sys; "
        "request=int(os.environ['OMNI_STRESS_REQUEST_ID']); "
        "print(request); sys.exit(7 if request == 1 else 0)"
    )
    result = stress.main(
        [
            "--requests",
            "3",
            "--concurrency",
            "2",
            "--warmup",
            "0",
            "--output",
            str(output),
            "--require-stdout",
            "--",
            sys.executable,
            "-c",
            code,
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    assert report["passed"] is False
    assert report["success_count"] == 2
    assert report["failure_count"] == 1
    failed = next(item for item in report["results"] if not item["ok"])
    assert failed["return_code"] == 7


def test_per_request_stdout_expectation_contributes_to_success_rate(tmp_path: Path):
    output = tmp_path / "quality.json"
    result = stress.main(
        [
            "--requests", "3",
            "--concurrency", "3",
            "--warmup", "0",
            "--output", str(output),
            "--expect-stdout-contains", "beach",
            "--",
            sys.executable, "-c", "print('on a beach')",
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert report["success_rate"] == 1.0
    assert all(
        item["quality_expectations"] == [
            {"source": "stdout", "expected_contains": "beach", "matched": True}
        ]
        for item in report["results"]
    )


def test_per_request_json_field_expectation_fails_closed(tmp_path: Path):
    output = tmp_path / "quality.json"
    code = (
        "import json,os,pathlib; "
        "p=pathlib.Path(os.environ['OMNI_STRESS_REQUEST_DIR'])/'result.json'; "
        "p.write_text(json.dumps({'answer':'mountain'})); print('done')"
    )
    result = stress.main(
        [
            "--requests", "2",
            "--concurrency", "2",
            "--warmup", "0",
            "--output", str(output),
            "--metrics-file", "{request_dir}/result.json",
            "--expect-json-field-contains", "answer=beach",
            "--",
            sys.executable, "-c", code,
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    assert report["success_rate"] == 0.0
    assert report["failure_count"] == 2
    assert all(
        any("does not contain required text" in error for error in item["errors"])
        for item in report["results"]
    )


def test_http_200_style_error_frame_is_a_failed_attempt(tmp_path: Path):
    output = tmp_path / "protocol-error.json"
    code = (
        "print('{\"kind\":\"wait\",\"data\":{}}'); "
        "print('{\"kind\":\"error\",\"data\":\"backend failed\"}')"
    )
    result = stress.main(
        [
            "--requests", "1",
            "--concurrency", "1",
            "--warmup", "0",
            "--output", str(output),
            "--protocol", "ndjson",
            "--",
            sys.executable, "-c", code,
        ]
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    attempt = report["results"][0]
    assert attempt["return_code"] == 0
    assert attempt["protocol_validation"]["applicable"] is True
    assert attempt["protocol_validation"]["passed"] is False
    assert any("backend failed" in error for error in attempt["errors"])


def test_protocol_rejects_non_object_frame_data(tmp_path: Path):
    output = tmp_path / "bad-data.json"
    code = (
        "print('{\"kind\":\"wait\",\"data\":[]}'); "
        "print('{\"kind\":\"finish\",\"data\":{}}')"
    )
    result = stress.main([
        "--requests", "1", "--concurrency", "1", "--warmup", "0",
        "--output", str(output), "--protocol", "ndjson", "--",
        sys.executable, "-c", code,
    ])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    assert any("wait frame data must be an object" in item for item in report["results"][0]["errors"])


def test_explicit_ndjson_protocol_rejects_ordinary_stdout(tmp_path: Path):
    output = tmp_path / "missing-protocol.json"
    result = stress.main(
        [
            "--requests", "1",
            "--concurrency", "1",
            "--warmup", "0",
            "--output", str(output),
            "--protocol", "ndjson",
            "--",
            sys.executable, "-c", "print('ordinary success')",
        ]
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    assert report["results"][0]["protocol_validation"] == {
        "mode": "ndjson",
        "applicable": False,
        "passed": False,
        "frame_count": 0,
        "frames": [],
    }


def test_explicit_ndjson_protocol_rejects_trailing_diagnostic(tmp_path: Path):
    output = tmp_path / "valid-protocol.json"
    code = (
        "print('{\"kind\":\"wait\",\"data\":{}}'); "
        "print('{\"kind\":\"finish\",\"data\":{}}'); "
        "print('saved media')"
    )
    result = stress.main(
        [
            "--requests", "1",
            "--concurrency", "1",
            "--warmup", "0",
            "--output", str(output),
            "--protocol", "ndjson",
            "--",
            sys.executable, "-c", code,
        ]
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    validation = report["results"][0]["protocol_validation"]
    assert validation["passed"] is False
    assert any("invalid NDJSON" in item for item in report["results"][0]["errors"])
    assert [frame["kind"] for frame in validation["frames"]] == ["wait", "finish"]


def test_explicit_ndjson_protocol_rejects_unknown_json_frame(tmp_path: Path):
    output = tmp_path / "unknown-protocol.json"
    code = (
        "print('{\"kind\":\"bogus\",\"data\":{\"output_text\":\"fake\"}}'); "
        "print('{\"kind\":\"finish\",\"data\":{}}')"
    )
    result = stress.main([
        "--requests", "1", "--concurrency", "1", "--warmup", "0",
        "--output", str(output), "--protocol", "ndjson", "--",
        sys.executable, "-c", code,
    ])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    assert any("unknown frame kind" in item for item in report["results"][0]["errors"])


def test_streaming_ndjson_reports_output_tokens_ttft_and_tpot(tmp_path: Path):
    output = tmp_path / "stream-metrics.json"
    code = (
        "import time; "
        "print('{\"kind\":\"wait\",\"data\":{}}', flush=True); "
        "time.sleep(0.04); "
        "print('{\"kind\":\"wait\",\"data\":{\"output_tokens\":[1,2]}}', flush=True); "
        "time.sleep(0.06); "
        "print('{\"kind\":\"wait\",\"data\":{\"output_tokens\":[3,4,5]}}', flush=True); "
        "time.sleep(0.04); "
        "print('{\"kind\":\"finish\",\"data\":{\"full_output_tokens\":[1,2,3,4,5]}}', flush=True)"
    )
    result = stress.main([
        "--requests", "2", "--concurrency", "1", "--warmup", "0",
        "--output", str(output), "--protocol", "ndjson", "--",
        sys.executable, "-u", "-c", code,
    ])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert report["output_tokens"]["count"] == 2
    assert report["output_tokens"]["p50"] == 5
    assert report["output_tokens"]["total"] == 10
    assert report["ttft_ms"]["p50"] >= 20
    assert report["tpot_ms"]["p50"] > 0
    assert report["output_throughput_tokens_s"]["p50"] > 0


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


def test_terminal_only_tokens_do_not_fabricate_tpot(tmp_path: Path):
    output = tmp_path / "terminal-only.json"
    code = (
        "import time; time.sleep(0.02); "
        "print('{\"kind\":\"finish\",\"data\":{\"output_tokens\":[1,2,3]}}', "
        "flush=True)"
    )
    result = stress.main([
        "--requests", "1", "--concurrency", "1", "--warmup", "0",
        "--output", str(output), "--protocol", "ndjson", "--",
        sys.executable, "-u", "-c", code,
    ])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert report["output_tokens"]["p50"] == 3
    assert report["ttft_ms"]["p50"] > 0
    assert "tpot_ms" not in report
    assert "output_throughput_tokens_s" not in report


def test_partial_protocol_metric_coverage_fails_closed(tmp_path: Path):
    output = tmp_path / "partial-protocol-metrics.json"
    code = (
        "import os,time; "
        "request=int(os.environ['OMNI_STRESS_REQUEST_ID']); "
        "print('{\"kind\":\"wait\",\"data\":{\"output_tokens\":[1]}}', "
        "flush=True) if request == 0 else None; "
        "time.sleep(0.02); "
        "print('{\"kind\":\"wait\",\"data\":{\"output_tokens\":[2,3]}}', "
        "flush=True); "
        "print('{\"kind\":\"finish\",\"data\":{\"full_output_tokens\":[1,2,3]}}', "
        "flush=True)"
    )
    result = stress.main([
        "--requests", "2", "--concurrency", "1", "--warmup", "0",
        "--output", str(output), "--protocol", "ndjson", "--",
        sys.executable, "-u", "-c", code,
    ])

    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    assert report["success_count"] == 2
    assert report["metric_coverage"]["output_tokens"]["complete"] is True
    assert report["metric_coverage"]["tpot_ms"] == {
        "observed_count": 1,
        "expected_count": 2,
        "complete": False,
        "missing_request_ids": [1],
    }
    assert report["metric_coverage_errors"]
    assert report["passed"] is False


def test_heterogeneous_protocol_metrics_can_be_explicitly_partial(tmp_path: Path):
    output = tmp_path / "heterogeneous-protocol-metrics.json"
    code = (
        "import os; request=int(os.environ['OMNI_STRESS_REQUEST_ID']); "
        "print('{\"kind\":\"wait\",\"data\":{\"output_tokens\":[1]}}') "
        "if request == 0 else None; "
        "print('{\"kind\":\"finish\",\"data\":{}}')"
    )
    result = stress.main([
        "--requests", "2", "--concurrency", "2", "--warmup", "0",
        "--output", str(output), "--protocol", "ndjson",
        "--allow-partial-metrics", "--",
        sys.executable, "-u", "-c", code,
    ])

    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert report["passed"] is True
    assert report["metric_coverage_policy"] == "partial_allowed"
    assert report["metric_coverage"]["output_tokens"] == {
        "observed_count": 1,
        "expected_count": 2,
        "complete": False,
        "missing_request_ids": [1],
    }
    assert report["metric_coverage_errors"]


def test_model_specific_metrics_are_extracted_from_request_json(tmp_path: Path):
    output = tmp_path / "custom-metrics.json"
    code = (
        "import json,os,pathlib; "
        "p=pathlib.Path(os.environ['OMNI_STRESS_REQUEST_DIR'])/'metrics.json'; "
        "p.write_text(json.dumps({'metrics':{'audio_rtf':0.5,'frames':24}})); "
        "print('ok')"
    )
    result = stress.main([
        "--requests", "3", "--concurrency", "2", "--warmup", "0",
        "--output", str(output), "--require-stdout",
        "--metrics-file", "{request_dir}/metrics.json",
        "--metric", "audio_rtf=metrics.audio_rtf",
        "--metric", "generated_frames=metrics.frames", "--",
        sys.executable, "-c", code,
    ])
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 0
    assert report["audio_rtf"]["p50"] == 0.5
    assert report["generated_frames"]["total"] == 72


def test_warmup_failure_is_counted_and_published_atomically(tmp_path: Path):
    output = tmp_path / "warmup-failed.json"
    code = (
        "import os,sys; print(os.environ['OMNI_STRESS_PHASE']); "
        "sys.exit(3 if os.environ['OMNI_STRESS_PHASE'] == 'warmup' else 0)"
    )
    result = stress.main(
        [
            "--requests",
            "2",
            "--concurrency",
            "1",
            "--warmup",
            "1",
            "--output",
            str(output),
            "--require-stdout",
            "--",
            sys.executable,
            "-c",
            code,
        ]
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    assert report["passed"] is False
    assert report["count"] == 0
    assert report["failure_count"] == 1
    assert report["measured_failure_count"] == 0
    assert report["warmup_failure_count"] == 1


def test_timeout_terminates_owned_process_group_and_reports_failure(tmp_path: Path):
    output = tmp_path / "timeout.json"
    result = stress.main(
        [
            "--requests",
            "1",
            "--concurrency",
            "1",
            "--warmup",
            "0",
            "--command-timeout-s",
            "0.02",
            "--output",
            str(output),
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(10)",
        ]
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    assert report["failure_count"] == 1
    assert report["results"][0]["timed_out"] is True


def test_command_arguments_are_not_interpreted_by_a_shell(tmp_path: Path):
    output = tmp_path / "safe.json"
    unexpected = tmp_path / "shell-created"
    result = stress.main(
        [
            "--requests",
            "1",
            "--concurrency",
            "1",
            "--warmup",
            "0",
            "--output",
            str(output),
            "--require-stdout",
            "--",
            sys.executable,
            "-c",
            "import sys; print(sys.argv[1])",
            f"$(touch {unexpected})",
        ]
    )
    assert result == 0
    assert not unexpected.exists()


def test_every_non_deepseek_performance_manifest_uses_structured_stress():
    examples = BENCHMARK_DIR.parent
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
        "qwen3_omni": {("text", "image", "audio", "video")},
        "qwen3_tts": {("text",)},
        "qwen3_vl": {("text",), ("text", "image"), ("text", "video")},
        "smolvla": {("text", "image", "state")},
        "whisper_asr": {("audio",)},
    }
    expected_without_load: set[str] = set()
    seen: set[str] = set()
    seen_without_load: set[str] = set()
    raw_ndjson_models = {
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
            command_stress = "omni_flow/examples/benchmark/command_stress.py" in tokens
            runner_stress = "omni_flow/examples/benchmark/runner.py" in tokens
            cosmos_c4_stress = (
                "omni_flow/examples/cosmos3/ci/tools/run_c4_workload.py" in tokens
            )
            dataset_stress = any(
                token.startswith("omni_flow/examples/benchmark/")
                and (
                    token.endswith("/run.sh")
                    or token.endswith("/benchmark.py")
                )
                for token in tokens
            )
            image_generation_stress = any(
                token
                in {
                    "omni_flow/examples/benchmark/t2i_compbench/benchmark.py",
                    "omni_flow/examples/benchmark/gedit_bench/benchmark.py",
                }
                for token in tokens
            )
            assert command_stress or runner_stress or cosmos_c4_stress or dataset_stress
            assert "--concurrency" in tokens
            if command_stress:
                assert "--requests" in tokens
                assert "--warmup" in tokens
                assert "--output" in tokens
                assert "--" in tokens
                if manifest["name"] in raw_ndjson_models:
                    assert tokens[tokens.index("--protocol") + 1] == "ndjson"
            elif cosmos_c4_stress:
                # The Cosmos wrapper supplies N4/C4, warmup=1 and canonical
                # command_stress output internally for each modality.
                assert "--requests" in tokens
                assert tokens[tokens.index("--mode") + 1] == "performance"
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
                if command_stress or cosmos_c4_stress or image_generation_stress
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
    assert seen == set(expected_modalities)
    assert seen_without_load == expected_without_load


def test_every_structured_performance_contract_requires_verified_warmup():
    examples = BENCHMARK_DIR.parent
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
