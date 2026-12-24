from __future__ import annotations

import json
from pathlib import Path

from omni_flow.ci.context import RunContext
from omni_flow.ci.executor import CommandResult, Executor, NodeBinding
from omni_flow.ci.manifest import Manifest, load_manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import SuiteRunner


class StdoutExecutor(Executor):
    def __init__(self, stdout: str) -> None:
        self.stdout = stdout

    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        return CommandResult(command, node.id, 0, 0.0, 1.0, self.stdout, "")


def _run_command(tmp_path, stdout: str):
    manifest = Manifest.model_validate(
        {
            "name": "protocol-model",
            "runtime": {"accelerator_cleanup": False, "cleanup_shm": False},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "protocol-suite",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [{"id": "protocol-case", "command": "emit"}],
                }
            ],
        }
    )
    context = RunContext("protocol-run", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(manifest, context, executor=StdoutExecutor(stdout))
    instance = build_execution_plan(manifest, "smoke").suites[0].run_instances[0]
    result = runner._run_instance(
        instance, {"service": NodeBinding("service", "localhost")}
    )
    case_dir = runner.store.case_dir("protocol-suite", "protocol-case", 1)
    return result, case_dir


def test_runner_rejects_error_frame_from_successful_command(tmp_path):
    result, case_dir = _run_command(
        tmp_path,
        '{"kind":"wait","data":{"output_text":"partial"}}\n'
        '{"kind":"error","data":"HTTP 200 backend failure"}\n',
    )
    assert result["verdict"] == "failed"
    assert "HTTP 200 backend failure" in result["failure"]
    protocol = json.loads((case_dir / "response/protocol.json").read_text())
    assert protocol["applicable"] is True
    assert protocol["passed"] is False


def test_runner_marks_valid_detected_protocol_as_applicable(tmp_path):
    result, case_dir = _run_command(
        tmp_path,
        "diagnostic\n"
        '{"kind":"wait","data":{"output_text":"hello"}}\n'
        '{"kind":"finish","data":{"full_output_text":"hello"}}\n',
    )
    assert result["verdict"] == "passed"
    protocol = json.loads((case_dir / "response/protocol.json").read_text())
    assert protocol["applicable"] is protocol["passed"] is True
    assert protocol["frame_count"] == 2
    assert (case_dir / "outputs/text/output.txt").read_text() == "hello"


def test_required_protocol_never_scores_unknown_frame_text(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "strict-protocol-model",
            "runtime": {"accelerator_cleanup": False, "cleanup_shm": False},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "strict",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "request",
                            "command": "emit",
                            "assertions": {
                                "protocol_required": True,
                                "text_nonempty": True,
                            },
                        }
                    ],
                }
            ],
        }
    )
    stdout = (
        '{"kind":"bogus","data":{"output_text":"Chinese English"}}\n'
        '{"kind":"finish","data":{}}\n'
    )
    context = RunContext("strict-run", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(manifest, context, executor=StdoutExecutor(stdout))
    summary = runner.run("smoke")
    assert summary["verdict"] == "failed"
    assert "unknown frame kind" in summary["suites"][0]["runs"][0]["failure"]


def test_runner_keeps_ordinary_command_output_compatible(tmp_path):
    result, case_dir = _run_command(tmp_path, "ordinary successful command\n")
    assert result["verdict"] == "passed"
    protocol = json.loads((case_dir / "response/protocol.json").read_text())
    assert protocol["applicable"] is False
    assert protocol["passed"] is True


def test_raw_ndjson_accuracy_clients_require_protocol():
    root = Path(__file__).resolve().parents[2]
    expected = {
        "omni_flow/examples/bagel_pipeline/ci/ci.yaml": {
            "image_understanding_quality": {
                "realworldqa_scored_subset",
                "mmmu_scored_subset",
            },
        },
    }
    for relative, suites in expected.items():
        manifest = load_manifest(root / relative)
        for suite_id, run_ids in suites.items():
            suite = next(item for item in manifest.suites if item.id == suite_id)
            observed = {item.id for item in suite.runs}
            assert run_ids <= observed, relative
            for run in suite.runs:
                if run.id in run_ids:
                    assert run.assertions.protocol_required is True, (
                        relative,
                        run.id,
                    )


def test_asr_dataset_runner_uses_structured_blocking_wer_and_cer():
    root = Path(__file__).resolve().parents[2]
    expected = {
        "omni_flow/examples/qwen3_asr/ci/ci.yaml": "asr_quality",
        "omni_flow/examples/whisper_asr/ci/ci.yaml": "asr_quality",
        "omni_flow/examples/llama_moe_asr/ci/ci.yaml": "gpu_asr_quality",
    }
    for relative, suite_id in expected.items():
        manifest_path = root / relative
        if not manifest_path.is_file():
            continue
        manifest = load_manifest(manifest_path)
        suite = next(item for item in manifest.suites if item.id == suite_id)
        run = next(item for item in suite.runs if item.id == "librispeech_test_clean")
        assert run.dataset == "librispeech_asr", relative
        assert run.assertions.protocol_required is False, relative
        assert {
            evaluator.score_field
            for evaluator in run.assertions.evaluators
            if evaluator.blocking
        } == {"wer_score", "cer_score"}, relative


def test_runner_accepts_openai_sse_using_shared_protocol_validation(tmp_path):
    result, case_dir = _run_command(tmp_path,
        'data: {"choices": [{"delta": {"content": "hello"}}]}\n\n'
        'data: [DONE]\n\n')
    assert result["verdict"] == "passed"
    assert (case_dir / "outputs/text/output.txt").read_text() == "hello"
    protocol = json.loads((case_dir / "response/protocol.json").read_text())
    assert protocol["applicable"] and protocol["passed"]


def test_runner_rejects_unterminated_openai_sse(tmp_path):
    result, _ = _run_command(tmp_path,
        'data: {"choices": [{"delta": {"content": "partial"}}]}\n')
    assert result["verdict"] == "failed"
    assert "without [DONE]" in result["failure"]
