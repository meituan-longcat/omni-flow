from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.manifest import (
    EnvironmentRequirementSpec,
    ManifestError,
    RunSpec,
    _expand_environment,
    load_manifest,
    validate_run_environment,
)
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.progress import DatasetProgress, shard_for, stable_sample_id
from omni_flow.ci.runner import _plan_dict


MANIFEST = """
schema_version: "1.0"
name: deepseek_v2_llm_only
runtime: {}
deployments:
  pd_2node:
    strategy: distributed
    nodes:
      - id: head
        role: head
        start: start-head
        stop: stop-head
        order: 0
      - id: worker
        role: worker
        depends_on: [head]
        start: start-worker
        stop: stop-worker
        order: 1
      - id: entry
        role: entry
        depends_on: [head, worker]
        start: start-entry
        stop: stop-entry
        order: 2
datasets:
  regression:
    uri: /data/regression.jsonl
    shard: {count: 4, strategy: hash}
suites:
  - id: smoke-a
    trigger: nightly
    level: smoke
    deployment: pd_2node
    restart_policy: once
    runs:
      - id: basic
        command: run-basic
        repeat: 2
      - id: dataset
        command: run-dataset
        dataset: regression
  - id: smoke-b
    trigger: nightly
    level: smoke
    deployment: pd_2node
    restart_policy: per_run
    runs:
      - id: multiround
        command: run-multiround
  - id: weekly-only
    trigger: weekly
    level: stability
    deployment: pd_2node
    runs:
      - id: soak
        command: run-soak
"""


def _manifest(tmp_path):
    path = tmp_path / "ci.yaml"
    path.write_text(MANIFEST, encoding="utf-8")
    return load_manifest(path)


def test_performance_runs_require_metrics_and_explicit_warmup():
    with pytest.raises(ValueError, match="performance contract"):
        RunSpec(id="cold", command="true", case_type="performance")
    with pytest.raises(ValueError, match="explicit warmup"):
        RunSpec(
            id="cold",
            command="true",
            case_type="performance",
            performance={
                "blocking": True,
                "metrics": {"ttft_ms": {"direction": "lower"}},
            },
        )


def test_manifest_expansion_preserves_runner_owned_environment(monkeypatch):
    for name in (
        "OMNI_CI_ARTIFACT_DIR",
        "OMNI_CI_DEPLOYMENT_ARTIFACT_DIR",
        "OMNI_CI_OUTPUT_DIR",
        "OMNI_CI_RUN_ID",
    ):
        monkeypatch.setenv(name, f"/tmp/poison-{name.lower()}")
    monkeypatch.setenv("EXTERNAL_MODEL_REVISION", "revision-1")

    expanded = _expand_environment(
        {
            "command": "$OMNI_CI_OUTPUT_DIR ${OMNI_CI_ARTIFACT_DIR} "
            "${OMNI_CI_DEPLOYMENT_ARTIFACT_DIR} ${OMNI_CI_RUN_ID:-fallback}",
            "revision": "${EXTERNAL_MODEL_REVISION}",
        }
    )

    assert expanded["command"] == (
        "$OMNI_CI_OUTPUT_DIR ${OMNI_CI_ARTIFACT_DIR} "
        "${OMNI_CI_DEPLOYMENT_ARTIFACT_DIR} ${OMNI_CI_RUN_ID:-fallback}"
    )
    assert expanded["revision"] == "revision-1"


def test_manifest_and_plan_support_multiple_suites_and_repeats(tmp_path):
    manifest = _manifest(tmp_path)
    plan = build_execution_plan(manifest, "smoke", trigger="nightly")

    assert [suite.suite.id for suite in plan.suites] == ["smoke-a", "smoke-b"]
    assert [item.id for item in plan.suites[0].run_instances] == [
        "smoke-a.basic.001",
        "smoke-a.basic.002",
        "smoke-a.dataset.001",
    ]
    assert plan.suites[0].run_instances[-1].dataset == "regression"


def test_distributed_startup_and_shutdown_waves(tmp_path):
    plan = build_execution_plan(_manifest(tmp_path), "smoke")
    suite = plan.suites[0]

    assert [[node.id for node in wave.nodes] for wave in suite.startup_waves] == [
        ["head"],
        ["worker"],
        ["entry"],
    ]
    assert [[node.id for node in wave.nodes] for wave in suite.shutdown_waves] == [
        ["entry"],
        ["worker"],
        ["head"],
    ]


def test_manifest_rejects_unknown_dataset(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text(
        MANIFEST.replace("dataset: regression", "dataset: missing"), encoding="utf-8"
    )
    with pytest.raises(ManifestError, match="unknown dataset"):
        load_manifest(path)


def test_planner_detects_dependency_cycle(tmp_path):
    cyclic = MANIFEST.replace(
        "depends_on: [head]\n        start: start-worker",
        "depends_on: [entry]\n        start: start-worker",
    )
    path = tmp_path / "cycle.yaml"
    path.write_text(cyclic, encoding="utf-8")
    manifest = load_manifest(path)
    with pytest.raises(ValueError, match="dependency cycle"):
        build_execution_plan(manifest, "smoke", trigger="nightly")


def test_run_environment_is_scoped(tmp_path, monkeypatch):
    audio = tmp_path / "golden.wav"
    audio.write_bytes(b"RIFF-human-verified")
    run = RunSpec(
        id="golden",
        command="true",
        required_environment=[
            EnvironmentRequirementSpec(
                name="CI_GOLDEN_AUDIO", kind="file"
            ),
            EnvironmentRequirementSpec(name="CI_GOLDEN_TEXT"),
        ],
    )
    with pytest.raises(EnvironmentError, match="run 'golden'"):
        validate_run_environment(run, {})
    monkeypatch.setenv("CI_GOLDEN_AUDIO", str(audio))
    monkeypatch.setenv("CI_GOLDEN_TEXT", "secret reference transcript")
    validate_run_environment(run)


def test_directory_environment_requires_declared_relative_files(tmp_path):
    root = tmp_path / "embeddings"
    root.mkdir()
    requirement = EnvironmentRequirementSpec(
        name="CI_EMBEDDINGS",
        kind="directory",
        required_files=["audio.pt", "video.pt"],
    )
    run = RunSpec(
        id="embeddings",
        command="true",
        required_environment=[requirement],
    )
    (root / "audio.pt").write_bytes(b"audio")
    with pytest.raises(EnvironmentError, match="video.pt"):
        validate_run_environment(run, {"CI_EMBEDDINGS": str(root)})
    (root / "video.pt").write_bytes(b"video")
    validate_run_environment(run, {"CI_EMBEDDINGS": str(root)})


def test_run_environment_defaults_override_process_values(tmp_path):
    configured = tmp_path / "configured"
    configured.mkdir()
    (configured / "config.json").write_text("{}", encoding="utf-8")
    run = RunSpec(
        id="run_default",
        command="true",
        env={"CI_MODEL_ROOT": str(configured)},
        required_environment=[
            EnvironmentRequirementSpec(
                name="CI_MODEL_ROOT",
                kind="directory",
                required_files=["config.json"],
            )
        ],
    )

    validate_run_environment(run, {})
    validate_run_environment(run, {"CI_MODEL_ROOT": str(tmp_path / "missing")})


def test_infiniband_environment_rejects_missing_or_unsafe_device():
    run = RunSpec(
        id="rdma",
        command="true",
        required_environment=[
            EnvironmentRequirementSpec(name="CI_IB_DEVICE", kind="infiniband_device")
        ],
    )
    with pytest.raises(EnvironmentError, match="valid InfiniBand device"):
        validate_run_environment(run, {"CI_IB_DEVICE": "../../escape"})
    with pytest.raises(EnvironmentError, match="not present"):
        validate_run_environment(run, {"CI_IB_DEVICE": "definitely_missing_ci_ib"})


def test_artifact_store_layout_atomic_write_and_path_safety(tmp_path):
    context = RunContext.create(
        artifact_root=tmp_path,
        model="model",
        variant="single",
        level="smoke",
        pipeline_id="42",
        now=datetime(2026, 7, 15, tzinfo=timezone.utc),
    )
    store = ArtifactStore(context)
    case = store.case_dir("suite", "run", 2, "sample")
    result = store.atomic_write_json(case / "case.json", {"verdict": "passed"})

    assert json.loads(result.read_text(encoding="utf-8")) == {"verdict": "passed"}
    assert (case / "outputs/text").is_dir()
    assert (case / "outputs/images").is_dir()
    assert (case / "outputs/audio").is_dir()
    with pytest.raises(ValueError, match="escapes run root"):
        store.atomic_write_json(tmp_path.parent / "escape.json", {})


def test_dataset_progress_checkpoint_resume(tmp_path):
    progress = DatasetProgress(tmp_path / "progress", total=2)
    progress.mark_scheduled(2)
    progress.record("a", "passed", duration_ms=10.0)
    progress.record("b", "failed", duration_ms=20.0, error="bad response")

    snapshot = json.loads((progress.root / "progress.json").read_text(encoding="utf-8"))
    assert snapshot["completed"] == 2
    assert snapshot["passed"] == 1
    assert snapshot["failed"] == 1

    resumed = DatasetProgress(progress.root, total=2)
    assert resumed.is_completed("a")
    assert resumed.is_completed("b")
    assert resumed.completed == 2


def test_stable_sample_id_and_sharding_are_order_independent():
    first = stable_sample_id({"text": "hello", "image": "a.png"})
    second = stable_sample_id({"image": "a.png", "text": "hello"})
    assert first == second
    assert shard_for(first, 8) == shard_for(second, 8)
    assert stable_sample_id({"sample_id": "explicit", "text": "x"}) == "explicit"
