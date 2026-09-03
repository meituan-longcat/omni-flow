from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import av
from PIL import Image

from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.executor import CommandResult, Executor, NodeBinding
from omni_flow.ci.lifecycle import DeploymentLifecycle
from omni_flow.ci.manifest import Manifest
from omni_flow.ci.media import MediaValidationError, materialize_response_media
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.runner import (
    SuiteRunner,
    _attach_generated_sample_metadata,
    _measured_media_request_count,
    _select_generated_batch_media_sources,
    _select_measured_media_sources,
)


class MediaCommandExecutor(Executor):
    def __init__(self, *, generate: bool) -> None:
        self.generate = generate

    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        if command == "generate" and self.generate:
            output = Path(env["OMNI_CI_SERVICE_OUTPUT_DIR"]) / "images/result.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name("replacement.png")
            pixels = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
            Image.fromarray(pixels).save(temporary)
            os.replace(temporary, output)
        return CommandResult(command, node.id, 0, 0.0, 1.0, "", "")


class AccuracyStressMediaExecutor(Executor):
    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        output_root = Path(env["OMNI_CI_OUTPUT_DIR"])
        request_root = output_root / "stress.requests/run-1"
        warmup_dir = request_root / "warmup-000000"
        warmup_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(
            warmup_dir / "generated.png"
        )
        results = []
        for index in range(3):
            request_dir = request_root / f"request-{index:06d}"
            request_dir.mkdir(parents=True, exist_ok=True)
            pixels = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16) + index
            Image.fromarray(pixels).save(request_dir / "generated.png")
            results.append(
                {
                    "request_id": index,
                    "phase": "measured",
                    "request_dir": str(request_dir),
                }
            )
        (output_root / "quality_concurrency.json").write_text(
            json.dumps(
                {
                    "tool": "omni_flow_command_stress",
                    "requests": 3,
                    "count": 3,
                    "success_count": 3,
                    "measured_failure_count": 0,
                    "passed": True,
                    "artifacts_dir": str(request_root),
                    "results": results,
                    "warmup_results": [
                        {
                            "request_id": 0,
                            "phase": "warmup",
                            "request_dir": str(warmup_dir),
                        }
                    ],
                    "measurement_policy": {
                        "warmup_excluded_from_samples": True,
                        "warmup_excluded_from_wall_time": True,
                        "measured_request_count": 3,
                    },
                }
            ),
            encoding="utf-8",
        )
        return CommandResult(command, node.id, 0, 0.0, 1.0, "", "")


class LifecycleExecutor(Executor):
    def __init__(self) -> None:
        self.environments: list[dict[str, str]] = []

    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        self.environments.append(dict(env or {}))
        return CommandResult(command, node.id, 0, 0.0, 1.0, "", "")


class MirroredMediaExecutor(Executor):
    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        source = Path(env["OMNI_CI_SERVICE_OUTPUT_DIR"]) / "result.png"
        output = Path(env["OMNI_CI_OUTPUT_DIR"]) / "generated.png"
        source.parent.mkdir(parents=True, exist_ok=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
        Image.fromarray(pixels).save(source)
        shutil.copyfile(source, output)
        (Path(env["OMNI_CI_OUTPUT_DIR"]) / "request.json").write_text(
            json.dumps({"source_media": str(source), "output_media": str(output)}),
            encoding="utf-8",
        )
        return CommandResult(command, node.id, 0, 0.0, 1.0, "", "")


class StructuredOutputExecutor(Executor):
    def __init__(self, modality: str, *, write_unrelated_media: bool = False) -> None:
        self.modality = modality
        self.write_unrelated_media = write_unrelated_media

    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        if self.modality == "video":
            output = Path(env["OMNI_CI_SERVICE_OUTPUT_DIR"]) / "result.mp4"
            output.parent.mkdir(parents=True, exist_ok=True)
            with av.open(str(output), mode="w", format="mp4") as container:
                stream = container.add_stream("mpeg4", rate=2)
                stream.width = 16
                stream.height = 16
                stream.pix_fmt = "yuv420p"
                for value in (32, 96):
                    pixels = np.full((16, 16, 3), value, dtype=np.uint8)
                    for packet in stream.encode(
                        av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    ):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            if self.write_unrelated_media:
                shutil.copyfile(output, output.with_name("peer-result.mp4"))
            response = {"video_response": str(output)}
        else:
            response = {
                "action_response": json.dumps(
                    {
                        "actions": [[0.1, 0.2], [0.3, 0.4]],
                        "model": "test-policy",
                        "action_horizon": 2,
                        "action_dim": 2,
                        "normalized": False,
                    }
                )
            }
        stdout = (
            "\n".join(
                json.dumps({"kind": kind, "data": response})
                for kind in ("wait", "finish")
            )
            + "\n"
        )
        return CommandResult(command, node.id, 0, 0.0, 1.0, stdout, "")


class AggregateActionStressExecutor(Executor):
    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        output_root = Path(env["OMNI_CI_OUTPUT_DIR"])
        request_root = output_root / "stress.requests/run-1"
        results = []
        for index in range(4):
            request_dir = request_root / f"request-{index:06d}"
            request_dir.mkdir(parents=True, exist_ok=True)
            (request_dir / "actions.json").write_text(
                json.dumps(
                    {
                        "actions": [[float(index), 1.0]],
                        "model": "test-policy",
                        "action_horizon": 1,
                        "action_dim": 2,
                        "normalized": False,
                    }
                ),
                encoding="utf-8",
            )
            results.append(
                {
                    "request_id": index,
                    "phase": "measured",
                    "request_dir": str(request_dir),
                }
            )
        (output_root / "stress.json").write_text(
            json.dumps(
                {
                    "tool": "omni_flow_command_stress",
                    "requests": 4,
                    "count": 4,
                    "success_count": 4,
                    "measured_failure_count": 0,
                    "passed": True,
                    "results": results,
                    "measurement_policy": {
                        "warmup_excluded_from_samples": True,
                        "warmup_excluded_from_wall_time": True,
                        "measured_request_count": 4,
                    },
                }
            ),
            encoding="utf-8",
        )
        # Real command_stress emits one valid aggregate JSON object.  It must
        # never be mistaken for the per-request action response.
        stdout = json.dumps(
            {
                "passed": True,
                "success_count": 4,
                "request_throughput_rps": 2.0,
                "report_path": str(output_root / "stress.json"),
            }
        )
        return CommandResult(command, node.id, 0, 0.0, 1.0, stdout, "")


def _manifest(
    *,
    command: str = "generate",
    modality: str = "image",
    expected_output_count: int | None = None,
) -> Manifest:
    assertion = {
        "protocol": False,
        "output_modalities": [modality],
    }
    if modality == "image":
        assertion["image_reject_blank"] = True
    return Manifest.model_validate(
        {
            "name": "media-model",
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "server", "start": "start-model"}],
                }
            },
            "suites": [
                {
                    "id": "media-suite",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "media-case",
                            "command": command,
                            **(
                                {
                                    "output_modalities": [modality],
                                    "output_cardinality": {
                                        modality: expected_output_count
                                    },
                                }
                                if expected_output_count is not None
                                else {}
                            ),
                            "assertions": assertion,
                        }
                    ],
                }
            ],
        }
    )


def _runner(
    tmp_path: Path,
    *,
    generate: bool,
    command: str = "generate",
    modality: str = "image",
    expected_output_count: int | None = None,
) -> tuple[SuiteRunner, object]:
    manifest = _manifest(
        command=command,
        modality=modality,
        expected_output_count=expected_output_count,
    )
    context = RunContext("media-run", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(
        manifest, context, executor=MediaCommandExecutor(generate=generate)
    )
    instance = build_execution_plan(manifest, "smoke").suites[0].run_instances[0]
    return runner, instance


def _write_stale_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.tile(np.arange(16, dtype=np.uint8), (16, 1))
    Image.fromarray(pixels).save(path)


def test_lifecycle_confines_service_media_outputs_to_run_root(tmp_path):
    manifest = _manifest()
    context = RunContext("lifecycle-run", tmp_path, manifest.name, "local", "smoke")
    store = ArtifactStore(context)
    executor = LifecycleExecutor()
    plan = build_execution_plan(manifest, "smoke").suites[0]
    lifecycle = DeploymentLifecycle(
        plan,
        executor,
        {"server": NodeBinding("server", "localhost")},
        store,
    )

    lifecycle.start()

    environment = executor.environments[0]
    service_root = store.run_root / "service_outputs"
    assert environment["OMNI_CI_SERVICE_OUTPUT_DIR"] == str(service_root.resolve())
    assert not any(key.startswith("OMNI_FLOW_") for key in environment)
    assert all(
        (service_root / name).is_dir() for name in ("images", "audio", "video", "media")
    )


def test_command_collects_new_service_media_and_records_source(tmp_path):
    runner, instance = _runner(tmp_path, generate=True)

    result = runner._run_instance(
        instance,
        {"server": NodeBinding("server", "localhost")},
    )

    assert result["verdict"] == "passed"
    case_dir = runner.store.case_dir("media-suite", "media-case", 1)
    assert (case_dir / "outputs/images/image-000.png").is_file()
    source = json.loads((case_dir / "response/media-sources.json").read_text())
    assert source["selection_policy"] == "added_or_modified_since_command_start"
    assert len(source["selected"]) == 1
    assert source["selected"][0]["path"] == "service_outputs/images/result.png"
    assert source["selected"][0]["change"] == "added"
    assert (case_dir / "response/media-sources-attempt-001.json").is_file()


def test_declared_client_copy_counts_as_one_generated_output(tmp_path):
    manifest = _manifest(expected_output_count=1)
    context = RunContext("media-alias-run", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(manifest, context, executor=MirroredMediaExecutor())
    instance = build_execution_plan(manifest, "smoke").suites[0].run_instances[0]

    result = runner._run_instance(
        instance,
        {"server": NodeBinding("server", "localhost")},
    )

    assert result["verdict"] == "passed"
    case_dir = runner.store.case_dir("media-suite", "media-case", 1)
    report = json.loads(
        (case_dir / "outputs/images/images.json").read_text(encoding="utf-8")
    )
    assert len(report["images"]) == 1
    assert report["images"][0]["source_path"].endswith("service_outputs/result.png")


def test_performance_media_uses_measured_request_copies(tmp_path):
    case_dir = tmp_path / "case"
    attempts = case_dir / "outputs/performance.requests/run-1"
    warmup_dir = attempts / "warmup-000000"
    measured_dirs = [attempts / f"request-{index:06d}" for index in range(2)]
    service_dir = tmp_path / "service_outputs"
    service_dir.mkdir(parents=True)
    warmup = service_dir / "warmup.png"
    measured = [service_dir / f"measured-{index}.png" for index in range(2)]
    for path in [warmup, *measured]:
        _write_stale_image(path)
    warmup_dir.mkdir(parents=True)
    (warmup_dir / "request.json").write_text(
        json.dumps({"source_media": str(warmup)}), encoding="utf-8"
    )
    results = []
    for index, request_dir in enumerate(measured_dirs):
        request_dir.mkdir(parents=True)
        output = request_dir / "generated.png"
        shutil.copyfile(measured[index], output)
        (request_dir / "request.json").write_text(
            json.dumps(
                {
                    "source_media": str(measured[index]),
                    "output_media": str(output),
                }
            ),
            encoding="utf-8",
        )
        results.append(
            {"request_id": index, "phase": "measured", "request_dir": str(request_dir)}
        )
    (case_dir / "outputs/performance.json").write_text(
        json.dumps(
            {
                "tool": "omni_flow_command_stress",
                "artifacts_dir": str(attempts),
                "requests": 2,
                "count": 2,
                "success_count": 2,
                "measured_failure_count": 0,
                "passed": True,
                "results": results,
                "warmup_results": [
                    {"request_id": 0, "phase": "warmup", "request_dir": str(warmup_dir)}
                ],
                "measurement_policy": {
                    "warmup_excluded_from_samples": True,
                    "warmup_excluded_from_wall_time": True,
                    "measured_request_count": 2,
                },
            }
        ),
        encoding="utf-8",
    )

    selected = _select_measured_media_sources(
        case_dir, [warmup, measured[0], measured[1]]
    )

    assert selected == [request_dir / "generated.png" for request_dir in measured_dirs]
    for request_dir in measured_dirs:
        (request_dir / "generated.png").unlink()
        (request_dir / "request.json").unlink()
    assert _select_measured_media_sources(case_dir, [warmup]) == []


def test_output_cardinality_rejects_partial_media_generation(tmp_path):
    runner, instance = _runner(tmp_path, generate=True, expected_output_count=2)

    result = runner._run_instance(
        instance,
        {"server": NodeBinding("server", "localhost")},
    )

    assert result["verdict"] == "failed"
    assert (
        "image output cardinality mismatch: expected 2, observed 1" in result["failure"]
    )


def test_generation_benchmark_selects_only_measured_client_media(tmp_path):
    case_dir = tmp_path / "case"
    benchmark_dir = case_dir / "outputs/benchmark"
    image_dir = benchmark_dir / "images"
    service_dir = tmp_path / "service_outputs"
    image_dir.mkdir(parents=True)
    service_dir.mkdir()
    measured = []
    service_copies = []
    rows = []
    for index in range(2):
        client = image_dir / f"sample-{index}.png"
        service = service_dir / f"sample-{index}.png"
        Image.fromarray(np.full((8, 8), index, dtype=np.uint8)).save(client)
        shutil.copy2(client, service)
        measured.append(client)
        service_copies.append(service)
        rows.append(
            {
                "sample_id": f"sample-{index}",
                "path": f"images/sample-{index}.png",
            }
        )
    warmup = benchmark_dir / "warmup/warmup-000.png"
    warmup.parent.mkdir()
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(warmup)
    conditioning = benchmark_dir / "inputs/source.png"
    conditioning.parent.mkdir()
    Image.fromarray(np.ones((8, 8), dtype=np.uint8)).save(conditioning)
    rows[0].update(
        {
            "prompt": "turn the source green",
            "reference": "a green edited source",
            "input_paths": ["inputs/source.png"],
        }
    )
    rows[1].update(
        {
            "prompt": "draw a blue circle",
            "reference": "a blue circle",
            "input_paths": [],
        }
    )
    samples = benchmark_dir / "generated-samples.jsonl"
    samples.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (benchmark_dir / "summary.json").write_text(
        json.dumps(
            {
                "sample_count": 2,
                "success_count": 2,
                "failure_count": 0,
                "measured_request_count": 2,
                "generated_samples": str(samples),
                "measurement_policy": {
                    "warmup_excluded_from_samples": True,
                    "warmup_excluded_from_wall_time": True,
                    "measured_request_count": 2,
                },
            }
        ),
        encoding="utf-8",
    )

    selected = _select_generated_batch_media_sources(
        case_dir, measured + service_copies + [warmup]
    )

    assert selected == measured
    assert _measured_media_request_count(case_dir) == 2
    enriched = _attach_generated_sample_metadata(
        case_dir,
        tmp_path,
        [
            {"source_path": path.relative_to(tmp_path).as_posix()}
            for path in measured
        ],
    )
    assert enriched[0]["prompt"] == "turn the source green"
    assert enriched[0]["reference"] == "a green edited source"
    assert enriched[0]["conditioning_media"][0]["path"] == (
        "outputs/benchmark/inputs/source.png"
    )
    assert enriched[1]["conditioning_media"] == []


@pytest.mark.parametrize("modality", ["video", "action"])
def test_declared_v11_outputs_drive_command_runtime_validation(tmp_path, modality):
    run = {
        "id": "structured",
        "command": "structured",
        "output_modalities": [modality],
        "output_cardinality": {modality: 1},
        "assertions": {"protocol": True, "protocol_required": True},
    }
    if modality == "action":
        run["output_shapes"] = {"action": [2, 2]}
    manifest = Manifest.model_validate(
        {
            "name": "structured-model",
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "server", "start": "start-model"}],
                }
            },
            "suites": [
                {
                    "id": "structured-suite",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [run],
                }
            ],
        }
    )
    context = RunContext("structured-run", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(manifest, context, executor=StructuredOutputExecutor(modality))
    instance = build_execution_plan(manifest, "smoke").suites[0].run_instances[0]

    result = runner._run_instance(
        instance, {"server": NodeBinding("server", "localhost")}
    )

    assert result["verdict"] == "passed"
    case_dir = runner.store.case_dir("structured-suite", "structured", 1)
    output = (
        case_dir / "outputs/video/videos.json"
        if modality == "video"
        else case_dir / "outputs/action/action.json"
    )
    assert output.is_file()


def test_terminal_media_reference_excludes_concurrent_peer_output(tmp_path):
    manifest = _manifest(
        command="structured", modality="video", expected_output_count=1
    )
    context = RunContext("media-concurrent-run", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(
        manifest,
        context,
        executor=StructuredOutputExecutor("video", write_unrelated_media=True),
    )
    instance = build_execution_plan(manifest, "smoke").suites[0].run_instances[0]

    result = runner._run_instance(
        instance, {"server": NodeBinding("server", "localhost")}
    )

    assert result["verdict"] == "passed"
    case_dir = runner.store.case_dir("media-suite", "media-case", 1)
    report = json.loads(
        (case_dir / "outputs/video/videos.json").read_text(encoding="utf-8")
    )
    assert len(report["videos"]) == 1
    assert report["videos"][0]["source_path"].endswith("service_outputs/result.mp4")


def test_command_action_accepts_validated_public_cli_json(tmp_path):
    class PublicActionClientExecutor(Executor):
        def run(
            self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
        ):
            stdout = json.dumps(
                {
                    "actions": [[0.1, 0.2]],
                    "model": "test-policy",
                    "action_horizon": 1,
                    "action_dim": 2,
                    "normalized": False,
                }
            )
            return CommandResult(command, node.id, 0, 0.0, 1.0, stdout, "")

    manifest = Manifest.model_validate(
        {
            "name": "action-client-model",
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "server", "start": "start-model"}],
                }
            },
            "suites": [
                {
                    "id": "action-client-suite",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "action-client",
                            "command": "request-client",
                            "output_modalities": ["action"],
                            "output_cardinality": {"action": 1},
                            "output_shapes": {"action": [1, 2]},
                        }
                    ],
                }
            ],
        }
    )
    context = RunContext("action-client-run", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(manifest, context, executor=PublicActionClientExecutor())
    instance = build_execution_plan(manifest, "smoke").suites[0].run_instances[0]

    result = runner._run_instance(
        instance, {"server": NodeBinding("server", "localhost")}
    )

    assert result["verdict"] == "passed"
    output = (
        runner.store.case_dir("action-client-suite", "action-client", 1)
        / "outputs/action/action.json"
    )
    assert json.loads(output.read_text())["actions"] == [[0.1, 0.2]]


def test_command_action_validates_every_measured_stress_payload(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "action-stress-model",
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "server", "start": "start-model"}],
                }
            },
            "suites": [
                {
                    "id": "action-stress-suite",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "action-stress",
                            "command": "request-client",
                            "output_modalities": ["action"],
                            "output_cardinality": {"action": 1},
                            "output_shapes": {"action": [1, 2]},
                        }
                    ],
                }
            ],
        }
    )
    context = RunContext("action-stress-run", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(manifest, context, executor=AggregateActionStressExecutor())
    instance = build_execution_plan(manifest, "smoke").suites[0].run_instances[0]

    result = runner._run_instance(
        instance, {"server": NodeBinding("server", "localhost")}
    )

    assert result["verdict"] == "passed"
    output_dir = (
        runner.store.case_dir("action-stress-suite", "action-stress", 1)
        / "outputs/action"
    )
    assert len(list(output_dir.glob("action-*.json"))) == 4


def test_stale_service_media_cannot_satisfy_command_assertion(tmp_path):
    runner, instance = _runner(tmp_path, generate=False)
    stale = runner.store.run_root / "service_outputs/images/result.png"
    _write_stale_image(stale)

    result = runner._run_instance(
        instance,
        {"server": NodeBinding("server", "localhost")},
    )

    assert result["verdict"] == "failed"
    assert "no generated image found" in result["failure"]
    case_dir = runner.store.case_dir("media-suite", "media-case", 1)
    source = json.loads((case_dir / "response/media-sources.json").read_text())
    assert source["selected"] == []
    assert [item["path"] for item in source["before"]] == [
        "service_outputs/images/result.png"
    ]
    assert not (case_dir / "outputs/images/image-000.png").exists()


@pytest.mark.parametrize(
    ("modality", "suffix", "message"),
    [
        ("image", ".png", "no generated image found"),
        ("audio", ".wav", "no generated audio found"),
        ("video", ".mp4", "no generated video found"),
    ],
)
def test_stale_case_media_cannot_satisfy_any_media_assertion(
    tmp_path, modality, suffix, message
):
    runner, instance = _runner(
        tmp_path,
        generate=False,
        command="noop",
        modality=modality,
    )
    case_dir = runner.store.case_dir("media-suite", "media-case", 1)
    output_directory = "images" if modality == "image" else modality
    stale = case_dir / f"outputs/{output_directory}/stale{suffix}"
    stale.write_bytes(b"stale media that must never be decoded")

    result = runner._run_instance(
        instance,
        {"server": NodeBinding("server", "localhost")},
    )

    assert result["verdict"] == "failed"
    assert message in result["failure"]
    source = json.loads((case_dir / "response/media-sources.json").read_text())
    assert source["selected"] == []
    assert [item["path"] for item in source["before"]] == [
        f"cases/media-model/local/smoke/media-suite/media-case/iteration-001/"
        f"case/outputs/{output_directory}/stale{suffix}"
    ]


def test_rewritten_service_media_is_accepted_as_modified(tmp_path):
    runner, instance = _runner(tmp_path, generate=True)
    stale = runner.store.run_root / "service_outputs/images/result.png"
    _write_stale_image(stale)

    result = runner._run_instance(
        instance,
        {"server": NodeBinding("server", "localhost")},
    )

    assert result["verdict"] == "passed"
    case_dir = runner.store.case_dir("media-suite", "media-case", 1)
    source = json.loads((case_dir / "response/media-sources.json").read_text())
    assert [(item["path"], item["change"]) for item in source["selected"]] == [
        ("service_outputs/images/result.png", "modified")
    ]


def test_command_rejects_service_output_symlink_outside_run_root(tmp_path):
    runner, instance = _runner(tmp_path, generate=False)
    outside = tmp_path / "outside"
    outside.mkdir()
    (runner.store.run_root / "service_outputs").symlink_to(
        outside, target_is_directory=True
    )

    result = runner._run_instance(
        instance,
        {"server": NodeBinding("server", "localhost")},
    )

    assert result["verdict"] == "failed"
    assert "command media root escapes run artifact root" in result["failure"]


def test_response_media_path_must_stay_in_run_owned_roots(tmp_path):
    case_dir = tmp_path / "run/cases/case"
    service_root = tmp_path / "run/service_outputs"
    case_output = case_dir / "outputs"
    case_output.mkdir(parents=True)
    service_root.mkdir(parents=True)
    outside = tmp_path / "private.png"
    _write_stale_image(outside)

    with pytest.raises(MediaValidationError, match="escapes run-owned roots"):
        materialize_response_media(
            case_dir,
            {"image_path": str(outside)},
            allowed_roots=[case_output, service_root],
        )


def test_response_media_accepts_run_owned_absolute_and_relative_paths(tmp_path):
    case_dir = tmp_path / "run/cases/case"
    service_root = tmp_path / "run/service_outputs"
    case_output = case_dir / "outputs"
    case_output.mkdir(parents=True)
    generated = service_root / "images/result.png"
    _write_stale_image(generated)

    assert materialize_response_media(
        case_dir,
        {"absolute": str(generated), "relative": "images/result.png"},
        allowed_roots=[case_output, service_root],
    ) == [generated.resolve(), generated.resolve()]


def test_command_stress_report_scales_per_request_media_cardinality(tmp_path):
    case_dir = tmp_path / "case"
    report_path = case_dir / "outputs/quality_concurrency.json"
    report_path.parent.mkdir(parents=True)
    report = {
        "tool": "omni_flow_command_stress",
        "requests": 3,
        "count": 3,
        "success_count": 3,
        "measured_failure_count": 0,
        "passed": True,
        "measurement_policy": {
            "warmup_excluded_from_samples": True,
            "warmup_excluded_from_wall_time": True,
            "measured_request_count": 3,
        },
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")

    assert _measured_media_request_count(case_dir) == 3

    report["count"] = 2
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="complete, successful"):
        _measured_media_request_count(case_dir)


def test_accuracy_command_stress_scales_per_request_media_cardinality(tmp_path):
    manifest = _manifest(modality="image", expected_output_count=1)
    context = RunContext("accuracy-stress", tmp_path, manifest.name, "local", "smoke")
    runner = SuiteRunner(manifest, context, executor=AccuracyStressMediaExecutor())
    instance = build_execution_plan(manifest, "smoke").suites[0].run_instances[0]

    result = runner._run_instance(
        instance, {"server": NodeBinding("server", "localhost")}
    )

    assert result["verdict"] == "passed"
    checks = json.loads(
        next((tmp_path / "accuracy-stress").rglob("assertions.json")).read_text(
            encoding="utf-8"
        )
    )
    cardinality = next(
        item for item in checks if item["name"] == "image_output_cardinality"
    )
    assert cardinality["expected_per_request"] == 1
    assert cardinality["measured_request_count"] == 3
    assert cardinality["expected"] == cardinality["actual"] == 3
    images = json.loads(
        next((tmp_path / "accuracy-stress").rglob("images.json")).read_text(
            encoding="utf-8"
        )
    )["images"]
    assert len(images) == 3
    assert all("warmup-" not in item["source_path"] for item in images)
