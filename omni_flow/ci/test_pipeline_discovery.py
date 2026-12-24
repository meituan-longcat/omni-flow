from __future__ import annotations

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from omni_flow.ci import pipeline
from omni_flow.ci.context import RunContext
from omni_flow.ci.discovery import (
    DiscoveryError,
    discover_example_stages,
    discovery_report,
    select_discovered_stages,
)
from omni_flow.ci.manifest import WorkloadBudgetSpec, load_manifest
from omni_flow.ci.runner import SuiteRunner


ROOT = Path(__file__).resolve().parents[2]


def _fixture_profiles(suite_ids):
    budget = {name: 8 for name in WorkloadBudgetSpec.model_fields if name != "include_suites"}
    budget["include_suites"] = list(suite_ids)
    return {profile: dict(budget) for profile in ("quick", "release")}


def _write_manifest(
    path: Path, *, name: str, suites: list[tuple[str, str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "schema_version": "1.0",
        "name": name,
        "profiles": _fixture_profiles(suite_id for suite_id, _, _ in suites),
        "runtime": {"accelerator_cleanup": False, "cleanup_shm": False},
        "deployments": {
            "local": {
                "strategy": "local",
                "managed_redis": False,
                "nodes": [{"id": "service", "start": "true", "stop": "true"}],
            }
        },
        "suites": [
            {
                "id": suite_id,
                "trigger": trigger,
                "level": level,
                "deployment": "local",
                "runs": [{"id": "case", "command": "true"}],
            }
            for suite_id, trigger, level in suites
        ],
    }
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def _write_strategy_manifest(path: Path, *, name: str = "mixed") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {
        "schema_version": "1.0",
        "name": name,
        "profiles": _fixture_profiles(["local_nightly", "remote_nightly"]),
        "runtime": {"accelerator_cleanup": False, "cleanup_shm": False},
        "deployments": {
            "single_host": {
                "strategy": "local",
                "managed_redis": False,
                "nodes": [{"id": "service", "start": "true", "stop": "true"}],
            },
            "two_host_pd": {
                "strategy": "distributed",
                "managed_redis": False,
                "nodes": [{"id": "remote", "start": "true", "stop": "true"}],
            },
        },
        "suites": [
            {
                "id": "local_nightly",
                "trigger": "nightly",
                "level": "perf",
                "deployment": "single_host",
                "runs": [{"id": "local_case", "command": "true"}],
            },
            {
                "id": "remote_nightly",
                "trigger": "nightly",
                "level": "perf",
                "deployment": "two_host_pd",
                "runs": [{"id": "remote_case", "command": "true"}],
            },
        ],
    }
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


def test_recursive_discovery_is_sorted_deduplicated_and_excludes_outputs(tmp_path):
    examples = tmp_path / "omni_flow/examples"
    _write_manifest(
        examples / "zeta/ci.yaml",
        name="zeta",
        suites=[("z_perf", "nightly", "perf"), ("a_quality", "merge", "quality")],
    )
    _write_manifest(
        examples / "alpha/nested/ci.yaml",
        name="alpha",
        suites=[("smoke", "weekly", "smoke")],
    )
    _write_manifest(
        examples / "output/generated/ci.yaml",
        name="generated",
        suites=[("ignored", "nightly", "perf")],
    )
    _write_manifest(
        examples / "vendor/package/ci.yaml",
        name="vendored",
        suites=[("ignored", "nightly", "perf")],
    )
    stages = discover_example_stages(tmp_path)
    assert [(item["name"], item["suite"]) for item in stages] == [
        ("alpha", "smoke"),
        ("zeta", "a_quality"),
        ("zeta", "z_perf"),
    ]
    assert len({item["stage_id"] for item in stages}) == 3
    assert next(item for item in stages if item["name"] == "alpha")[
        "artifact_key"
    ].startswith("alpha-")

    _write_manifest(
        examples / "beta/ci.yaml",
        name="beta",
        suites=[("new_case", "nightly", "quality")],
    )
    assert any(item["name"] == "beta" for item in discover_example_stages(tmp_path))


def test_new_discovered_manifest_changes_pipeline_fingerprint(tmp_path):
    examples = tmp_path / "examples"
    _write_manifest(
        examples / "alpha/ci.yaml",
        name="alpha",
        suites=[("quality", "merge", "quality")],
    )
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text("schema_version: '1.0'\n", encoding="utf-8")
    config = {"discovery": {"root": str(examples)}}
    first_stages = discover_example_stages(ROOT, config["discovery"])
    first = pipeline._pipeline_fingerprint(
        ROOT, config_path, config, "a" * 40, first_stages
    )
    _write_manifest(
        examples / "beta/ci.yaml",
        name="beta",
        suites=[("perf", "nightly", "perf")],
    )
    second_stages = discover_example_stages(ROOT, config["discovery"])
    second = pipeline._pipeline_fingerprint(
        ROOT, config_path, config, "a" * 40, second_stages
    )
    assert first != second


def test_environment_expanded_manifest_does_not_change_invocation_fingerprint(
    tmp_path, monkeypatch
):
    examples = tmp_path / "examples"
    manifest_path = examples / "alpha/ci.yaml"
    _write_manifest(
        manifest_path,
        name="alpha",
        suites=[("quality", "merge", "quality")],
    )
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["runtime"]["model_revision"] = "${OMNI_CI_TEST_REVISION:-revision-a}"
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text("schema_version: '1.0'\n", encoding="utf-8")
    config = {"discovery": {"root": str(examples)}}

    monkeypatch.delenv("OMNI_CI_TEST_REVISION", raising=False)
    stages = discover_example_stages(ROOT, config["discovery"])
    first = pipeline._pipeline_fingerprint(ROOT, config_path, config, "a" * 40, stages)
    monkeypatch.setenv("OMNI_CI_TEST_REVISION", "revision-b")
    second = pipeline._pipeline_fingerprint(ROOT, config_path, config, "a" * 40, stages)
    # Resume identity intentionally excludes source and expanded-manifest
    # content hashes. Runtime validation still consumes the current manifest.
    assert first == second


def test_deferred_finalize_uses_saved_invocation_without_source_hash(
    tmp_path, monkeypatch
):
    run_root = tmp_path / "artifacts/candidate"
    run_root.mkdir(parents=True)
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text("schema_version: '1.0'\n", encoding="utf-8")
    fingerprint = "f" * 64
    (run_root / "checkpoint.json").write_text(
        json.dumps({"fingerprint": fingerprint}), encoding="utf-8"
    )
    (run_root / "summary.json").write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "config": str(config_path),
                "baseline": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("EXPANSION_ONLY_SERVICE_SETTING", "not-from-candidate-run")

    assert (
        pipeline._deferred_finalize_resume_fingerprint(
            tmp_path, run_root, config_path, "a" * 40
        )
        == fingerprint
    )

def test_stage_run_ids_are_unique_and_derived_from_pipeline_run():
    first = pipeline._stage_run_id("pipeline-42", {"artifact_key": "first-a1"})
    second = pipeline._stage_run_id("pipeline-42", {"artifact_key": "second-b2"})
    assert first == "pipeline-42.first-a1"
    assert second == "pipeline-42.second-b2"
    assert first != second
    with pytest.raises(ValueError, match="stage run_id"):
        pipeline._stage_run_id("../escape", {"artifact_key": "first-a1"})


def test_dirty_capture_is_rejected_before_preflight(tmp_path, monkeypatch):
    examples = tmp_path / "examples"
    _write_manifest(
        examples / "model/ci.yaml",
        name="model",
        suites=[("quality", "merge", "quality")],
    )
    asset_manifest = tmp_path / "assets/manifest.yaml"
    asset_manifest.parent.mkdir()
    asset_manifest.write_text("assets: []\n", encoding="utf-8")
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(asset_manifest),
                "static": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
                "baseline": {"mode": "capture", "root": str(tmp_path / "baselines")},
            }
        ),
        encoding="utf-8",
    )
    preflight_calls = []
    monkeypatch.setattr(
        pipeline,
        "_source_state",
        lambda root, **kwargs: {"dirty": True, "entry_count": 3, "digest": "d" * 64},
    )
    monkeypatch.setattr(
        pipeline,
        "run_preflight",
        lambda *args, **kwargs: preflight_calls.append((args, kwargs)),
    )
    rc = pipeline.main(
        [
            "--config",
            str(config_path),
            "--run-id",
            "dirty-capture-unit",
            "--model",
            "model",
        ]
    )
    assert rc == 1
    assert preflight_calls == []
    summary = json.loads(
        (tmp_path / "artifacts/dirty-capture-unit/summary.json").read_text()
    )
    assert summary["stages"][-1] == {"name": "baseline-source", "verdict": "failed"}
    assert summary["baseline"]["protected_master_eligible"] is False
    assert "clean worktree" in summary["failure"]


def test_dirty_update_reports_original_failure_without_masking_it(tmp_path, monkeypatch):
    examples = tmp_path / "examples"
    _write_manifest(
        examples / "model/ci.yaml",
        name="model",
        suites=[("quality", "merge", "quality")],
    )
    asset_manifest = tmp_path / "assets/manifest.yaml"
    asset_manifest.parent.mkdir()
    asset_manifest.write_text("assets: []\n", encoding="utf-8")
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(asset_manifest),
                "static": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
                "baseline": {"mode": "update", "root": str(tmp_path / "baselines")},
            }
        ),
        encoding="utf-8",
    )
    preflight_calls = []
    monkeypatch.setattr(
        pipeline,
        "_source_state",
        lambda root, **kwargs: {"dirty": True, "entry_count": 3, "digest": "d" * 64},
    )
    monkeypatch.setattr(
        pipeline,
        "run_preflight",
        lambda *args, **kwargs: preflight_calls.append((args, kwargs)),
    )

    rc = pipeline.main(
        [
            "--config",
            str(config_path),
            "--run-id",
            "dirty-update-unit",
            "--model",
            "model",
        ]
    )

    assert rc == 1
    assert preflight_calls == []
    summary = json.loads(
        (tmp_path / "artifacts/dirty-update-unit/summary.json").read_text()
    )
    assert summary["failure"] == (
        "baseline update requires a clean worktree before any example starts"
    )
    assert summary["baseline"]["candidate_only"] is False
    assert summary["baseline"]["deferred_update"] is True
    report = (tmp_path / "artifacts/dirty-update-unit/summary.md").read_text()
    assert "Candidate only: `False`" in report


def test_invalid_discovered_manifest_blocks_before_preflight(tmp_path, monkeypatch):
    examples = tmp_path / "examples"
    invalid = examples / "broken/ci.yaml"
    invalid.parent.mkdir(parents=True)
    invalid.write_text("name: broken\nsuites: not-a-list\n", encoding="utf-8")
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(tmp_path / "assets.yaml"),
                "static": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
            }
        ),
        encoding="utf-8",
    )
    preflight_calls = []
    monkeypatch.setattr(
        pipeline,
        "run_preflight",
        lambda *args, **kwargs: preflight_calls.append((args, kwargs)),
    )
    rc = pipeline.main(
        ["--config", str(config_path), "--run-id", "broken-discovery-unit"]
    )
    assert rc == 1
    assert preflight_calls == []
    summary = json.loads(
        (tmp_path / "artifacts/broken-discovery-unit/summary.json").read_text()
    )
    assert summary["stages"] == [{"name": "discovery", "verdict": "failed"}]
    assert "failed to load discovered manifest" in summary["failure"]


def test_empty_discovery_is_blocking(tmp_path):
    examples = tmp_path / "omni_flow/examples"
    examples.mkdir(parents=True)
    with pytest.raises(DiscoveryError, match="found no manifests"):
        discover_example_stages(tmp_path)


def test_repository_pipeline_has_no_hardcoded_models_and_discovers_every_suite():
    config = yaml.safe_load((ROOT / "omni_flow/ci/pipeline.yaml").read_text())
    assert "models" not in config
    assert config["discovery"]["run_by_default"] is False
    assert config["discovery"]["pattern"] == "**/ci/ci.yaml"
    stages = discover_example_stages(ROOT, config["discovery"])
    manifest_paths = {item["manifest"] for item in stages}
    expected = {
        path.relative_to(ROOT).as_posix()
        # Repository examples own this layout; archived source trees under
        # runs/ are not additional examples to discover.
        for path in (ROOT / "omni_flow/examples").glob("*/ci/ci.yaml")
    }
    assert manifest_paths == expected
    assert all(Path(label).parts[-2:] == ("ci", "ci.yaml") for label in manifest_paths)
    assert len(stages) >= len(manifest_paths)
    assert all(
        any(item["suite"] == suite for item in stages)
        for suite in ("remote_pd_p1d1", "remote_pd_p1d2", "remote_pd_p2d1")
    )


def test_examples_command_runs_all_discovered_suites_without_static(
    tmp_path, monkeypatch
):
    examples = tmp_path / "examples"
    _write_manifest(
        examples / "first/ci/ci.yaml",
        name="first",
        suites=[("smoke", "pr", "smoke")],
    )
    _write_manifest(
        examples / "second/ci/ci.yaml",
        name="second",
        suites=[("quality", "merge", "quality")],
    )
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(tmp_path / "assets.yaml"),
                "static": {"enabled": True},
                "coverage": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
                "baseline": {"mode": "compare"},
            }
        ),
        encoding="utf-8",
    )
    selected_for_preflight = []
    monkeypatch.setattr(
        pipeline,
        "run_preflight",
        lambda _config, **kwargs: (
            selected_for_preflight.extend(kwargs["selected_models"])
            or {"passed": True, "machine_fingerprint": "machine", "checks": []}
        ),
    )
    monkeypatch.setattr(
        pipeline, "_pipeline_fingerprint", lambda *args, **kwargs: "commands-fixture"
    )
    monkeypatch.setattr(
        pipeline,
        "_execute_static",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("examples must not start the static stage")
        ),
    )

    assert (
        pipeline.main(
            [
                "examples",
                "--config",
                str(config_path),
                "--run-id",
                "examples-command-unit",
            ]
        )
        == 0
    )
    run_root = tmp_path / "artifacts/examples-command-unit"
    summary = json.loads((run_root / "summary.json").read_text())
    checkpoint = json.loads((run_root / "checkpoint.json").read_text())
    progress = json.loads((run_root / "progress.json").read_text())
    assert summary["command"] == "examples"
    assert {item["name"] for item in summary["models"]} == {"first", "second"}
    assert {item["name"] for item in selected_for_preflight} == {"first", "second"}
    assert all(item["name"] != "static" for item in summary["stages"])
    assert checkpoint["invocation"]["command"] == "examples"
    assert summary["discovery"]["selection_mode"] == "run_by_default"
    assert progress["status"] == "completed"
    assert progress["resume_command"].endswith(
        "run_ci.sh examples --resume examples-command-unit"
    )


def test_tests_command_runs_only_static_and_ignores_broken_example_manifest(
    tmp_path, monkeypatch
):
    examples = tmp_path / "examples"
    broken = examples / "broken/ci/ci.yaml"
    broken.parent.mkdir(parents=True)
    broken.write_text("name: broken\nsuites: not-a-list\n", encoding="utf-8")
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                # A disabled setting must not turn the explicit tests command into a
                # no-op: tests always means the full isolated static stage.
                "static": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        pipeline, "_pipeline_fingerprint", lambda *args, **kwargs: "commands-fixture"
    )
    monkeypatch.setattr(
        pipeline,
        "discover_example_stages",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("tests must not parse example manifests")
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "run_preflight",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("tests must not run model/dataset preflight")
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "_source_state",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("tests must not inspect model baseline state")
        ),
    )
    static_calls = []

    def fake_static(command, _root):
        static_calls.append(list(command))
        artifact_root = Path(command[command.index("--artifact-root") + 1])
        run_id = command[command.index("--run-id") + 1]
        stage_root = artifact_root / run_id
        stage_root.mkdir(parents=True)
        (stage_root / "summary.json").write_text(
            json.dumps({"verdict": "passed", "files": []}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(pipeline, "_execute_static", fake_static)
    assert (
        pipeline.main(
            ["tests", "--config", str(config_path), "--run-id", "tests-command-unit"]
        )
        == 0
    )
    run_root = tmp_path / "artifacts/tests-command-unit"
    summary = json.loads((run_root / "summary.json").read_text())
    checkpoint = json.loads((run_root / "checkpoint.json").read_text())
    assert len(static_calls) == 1
    assert summary["command"] == "tests"
    assert summary["models"] == []
    assert summary["stages"] == [{"name": "static", "verdict": "passed"}]
    assert "baseline" not in summary
    assert checkpoint["invocation"]["command"] == "tests"


def test_resume_rejects_switching_between_tests_and_examples(tmp_path, monkeypatch):
    examples = tmp_path / "examples"
    _write_manifest(
        examples / "model/ci/ci.yaml",
        name="model",
        suites=[("smoke", "pr", "smoke")],
    )
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "static": {"enabled": True},
                "coverage": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
                "baseline": {"mode": "compare"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        pipeline, "_pipeline_fingerprint", lambda *args, **kwargs: "commands-fixture"
    )

    def fake_static(command, _root):
        artifact_root = Path(command[command.index("--artifact-root") + 1])
        run_id = command[command.index("--run-id") + 1]
        stage_root = artifact_root / run_id
        stage_root.mkdir(parents=True)
        (stage_root / "summary.json").write_text(
            json.dumps({"verdict": "passed", "files": []}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(pipeline, "_execute_static", fake_static)
    run_id = "command-resume-unit"
    assert (
        pipeline.main(["tests", "--config", str(config_path), "--run-id", run_id]) == 0
    )
    assert (
        pipeline.main(["examples", "--config", str(config_path), "--resume", run_id])
        == 1
    )
    run_root = tmp_path / f"artifacts/{run_id}"
    summary = json.loads((run_root / "summary.json").read_text())
    assert summary["command"] == "tests"
    assert summary["verdict"] == "passed"
    refusal = json.loads((run_root / "resume-failure.json").read_text())
    assert {"name": "resume-selection", "verdict": "failed"} in refusal["stages"]
    assert "manual_review" not in refusal
    assert "examples_report" not in refusal
    assert "selection differs" in refusal["failure"]


def test_duplicate_model_names_and_quality_perf_suites_have_unique_stages(tmp_path):
    examples = tmp_path / "omni_flow/examples"
    _write_manifest(
        examples / "first/ci.yaml",
        name="duplicate",
        suites=[("quality", "merge", "quality"), ("perf", "nightly", "perf")],
    )
    _write_manifest(
        examples / "second/ci.yaml",
        name="duplicate",
        suites=[("quality", "weekly", "quality")],
    )
    stages = discover_example_stages(tmp_path)
    selected, skipped, mode = select_discovered_stages(
        stages, model_names=["duplicate"]
    )
    assert mode == "explicit_filter"
    assert skipped == []
    assert len(selected) == 3
    assert len({item["stage_id"] for item in selected}) == 3
    assert len({item["artifact_key"] for item in selected}) == 3
    assert {item["level"] for item in selected} == {"quality", "perf"}


def test_repeated_model_selectors_define_execution_order(tmp_path):
    examples = tmp_path / "omni_flow/examples"
    _write_manifest(
        examples / "alpha/ci.yaml",
        name="alpha",
        suites=[("only", "nightly", "perf")],
    )
    _write_manifest(
        examples / "beta/ci.yaml",
        name="beta",
        suites=[
            ("first", "merge", "quality"),
            ("second", "nightly", "perf"),
        ],
    )
    _write_manifest(
        examples / "gamma/ci.yaml",
        name="gamma",
        suites=[("only", "weekly", "smoke")],
    )

    stages = discover_example_stages(tmp_path)
    selected, skipped, mode = select_discovered_stages(
        stages,
        model_names=["gamma", "beta", "alpha"],
    )

    assert mode == "explicit_filter"
    assert skipped == []
    assert [(item["name"], item["suite"]) for item in selected] == [
        ("gamma", "only"),
        ("beta", "first"),
        ("beta", "second"),
        ("alpha", "only"),
    ]


def test_explicit_skip_filters_report_skipped_and_never_passed(tmp_path):
    examples = tmp_path / "omni_flow/examples"
    _write_manifest(
        examples / "alpha/ci.yaml",
        name="alpha",
        suites=[("a_first", "merge", "quality"), ("a_second", "nightly", "perf")],
    )
    _write_manifest(
        examples / "beta/ci.yaml",
        name="beta",
        suites=[("b_keep", "merge", "quality"), ("b_skip", "nightly", "perf")],
    )

    stages = discover_example_stages(tmp_path)
    selected, skipped, mode = select_discovered_stages(
        stages,
        skip_model_names=["alpha"],
        skip_suite_ids=["b_skip"],
        run_by_default=True,
    )

    assert mode == "explicit_filter"
    assert [(item["name"], item["suite"]) for item in selected] == [("beta", "b_keep")]
    skipped_by_suite = {item["suite"]: item for item in skipped}
    assert skipped_by_suite["a_first"]["skip_source"] == "cli_model"
    assert skipped_by_suite["a_second"]["skip_source"] == "cli_model"
    assert skipped_by_suite["b_skip"]["skip_source"] == "cli_suite"
    assert all(item["verdict"] == "skipped" for item in skipped)
    assert all("explicitly skipped" in item["reason"] for item in skipped)


def test_skip_filter_typos_and_skipping_every_stage_are_blocking(tmp_path):
    _write_manifest(
        tmp_path / "omni_flow/examples/alpha/ci.yaml",
        name="alpha",
        suites=[("only", "nightly", "perf")],
    )
    stages = discover_example_stages(tmp_path)

    with pytest.raises(DiscoveryError, match="--skip-model"):
        select_discovered_stages(stages, skip_model_names=["missing"])
    with pytest.raises(DiscoveryError, match="--skip-suite"):
        select_discovered_stages(stages, skip_suite_ids=["missing"])
    with pytest.raises(DiscoveryError, match="matched no enabled"):
        select_discovered_stages(stages, skip_model_names=["alpha"])


def test_skip_and_model_order_are_part_of_resumable_invocation():
    arguments = SimpleNamespace(
        command="examples",
        model=["second", "first"],
        suite=["quality"],
        skip_model=["third"],
        skip_suite=["remote"],
        tier="manual",
        deployment_strategy=["local"],
        baseline_mode="compare",
        allow_dirty_capture=False,
        static_only=False,
        dry_run_models=False,
        preflight_only=False,
        continue_on_failure=True,
    )
    invocation = pipeline._invocation(
        arguments,
        [{"stage_id": "second.quality"}, {"stage_id": "first.quality"}],
    )

    assert invocation["models"] == ["second", "first"]
    assert invocation["skip_models"] == ["third"]
    assert invocation["skip_suites"] == ["remote"]
    assert invocation["continue_on_failure"] is True
    assert invocation["selected_stage_ids"] == [
        "second.quality",
        "first.quality",
    ]

    restored = SimpleNamespace()
    pipeline._restore_invocation(restored, invocation)
    assert restored.model == ["second", "first"]
    assert restored.skip_model == ["third"]
    assert restored.skip_suite == ["remote"]
    assert restored.continue_on_failure is True

    arguments.model = ["first", "second"]
    reordered = pipeline._invocation(
        arguments,
        [{"stage_id": "first.quality"}, {"stage_id": "second.quality"}],
    )
    assert reordered["fingerprint"] != invocation["fingerprint"]


@pytest.mark.parametrize(
    ("continue_option", "expected_fail_fast"),
    [
        ("--continue-on-failure", False),
        ("--continue-after-group-failure", True),
    ],
)
def test_continue_on_failure_runs_remaining_models_but_keeps_failed_verdict(
    tmp_path, monkeypatch, continue_option, expected_fail_fast
):
    examples = tmp_path / "examples"
    _write_manifest(
        examples / "first/ci.yaml",
        name="first",
        suites=[("benchmark", "nightly", "perf")],
    )
    _write_manifest(
        examples / "second/ci.yaml",
        name="second",
        suites=[("benchmark", "nightly", "perf")],
    )
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "static": {"enabled": False},
                "coverage": {"enabled": False},
                "discovery": {"root": str(examples)},
                "baseline": {"mode": "compare"},
                "continue_on_failure": False,
            }
        ),
        encoding="utf-8",
    )
    calls = []
    finished = []

    class _ResultRunner:
        def __init__(self, manifest, _context, **_kwargs):
            self.model = manifest.name

        def run(self, _level, **kwargs):
            calls.append((self.model, kwargs["fail_fast"]))
            return {
                "schema_version": "1.0",
                "model": self.model,
                "verdict": "failed" if self.model == "first" else "passed",
            }

    monkeypatch.setattr(pipeline, "SuiteRunner", _ResultRunner)
    monkeypatch.setattr(
        pipeline,
        "run_preflight",
        lambda *_args, **_kwargs: {
            "passed": True,
            "machine_fingerprint": "machine",
            "checks": [],
        },
    )
    monkeypatch.setattr(
        pipeline, "_pipeline_fingerprint", lambda *_args, **_kwargs: "stable"
    )
    monkeypatch.setattr(
        pipeline, "_ensure_pipeline_manual_review", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(
        pipeline,
        "_finish",
        lambda _root, summary, _started: finished.append(summary) or 1,
    )

    assert (
        pipeline.main(
            [
                "examples",
                "--config",
                str(config_path),
                "--run-id",
                "continue-after-failure-unit",
                "--model",
                "first",
                "--model",
                "second",
                continue_option,
            ]
        )
        == 1
    )

    assert calls == [
        ("first", expected_fail_fast),
        ("second", expected_fail_fast),
    ]
    assert finished[0]["continue_on_failure"] is (
        continue_option == "--continue-on-failure"
    )
    assert finished[0]["continue_after_group_failure"] is (
        continue_option == "--continue-after-group-failure"
    )
    assert finished[0]["verdict"] == "failed"
    model_stages = [
        stage for stage in finished[0]["stages"] if stage["name"].startswith("model.")
    ]
    assert [stage["verdict"] for stage in model_stages] == ["failed", "passed"]


def test_tier_uses_suite_trigger_as_truth_and_manual_selects_all(tmp_path):
    examples = tmp_path / "omni_flow/examples"
    _write_manifest(
        examples / "model/ci.yaml",
        name="model",
        suites=[
            ("merge_case", "merge", "quality"),
            ("nightly_case", "nightly", "perf"),
            ("weekly_case", "weekly", "perf"),
        ],
    )
    stages = discover_example_stages(tmp_path)
    nightly, _, _ = select_discovered_stages(stages, tier="nightly")
    manual, _, _ = select_discovered_stages(stages, tier="manual")
    assert [item["suite"] for item in nightly] == ["nightly_case"]
    assert {item["suite"] for item in manual} == {
        "merge_case",
        "nightly_case",
        "weekly_case",
    }
    with pytest.raises(DiscoveryError, match="matched no enabled"):
        select_discovered_stages(stages, tier="release")


def test_suite_filter_composes_with_model_and_avoids_remote_pd():
    stages = discover_example_stages(ROOT)
    selected, skipped, _ = select_discovered_stages(
        stages,
        model_names=["deepseek_v2_llm_only"],
        suite_ids=["deterministic_accuracy", "local_pd_concurrency"],
    )
    assert {item["suite"] for item in selected} == {
        "deterministic_accuracy",
        "local_pd_concurrency",
    }
    assert all(not item["suite"].startswith("remote_pd_") for item in selected)
    assert all(
        any(item["suite"] == suite for item in skipped)
        for suite in ("remote_pd_p1d1", "remote_pd_p1d2", "remote_pd_p2d1")
    )
    with pytest.raises(DiscoveryError, match="unknown discovered suites"):
        select_discovered_stages(stages, suite_ids=["does_not_exist"])


def test_deployment_strategy_is_loaded_from_suite_deployment_and_intersects_filters(
    tmp_path,
):
    _write_strategy_manifest(tmp_path / "omni_flow/examples/mixed/ci.yaml")
    stages = discover_example_stages(tmp_path)
    assert {item["suite"]: item["deployment_strategy"] for item in stages} == {
        "local_nightly": "local",
        "remote_nightly": "distributed",
    }

    selected, skipped, mode = select_discovered_stages(
        stages,
        model_names=["mixed"],
        tier="nightly",
        deployment_strategies=["local"],
    )
    assert mode == "explicit_filter"
    assert [item["suite"] for item in selected] == ["local_nightly"]
    remote = next(item for item in skipped if item["suite"] == "remote_nightly")
    assert remote["deployment_strategy"] == "distributed"
    assert remote["reason"] == "not selected by --deployment-strategy"

    with pytest.raises(DiscoveryError, match="matched no enabled"):
        select_discovered_stages(
            stages,
            suite_ids=["remote_nightly"],
            deployment_strategies=["local"],
        )
    with pytest.raises(DiscoveryError, match="unknown discovered deployment"):
        select_discovered_stages(stages, deployment_strategies=["ssh"])


def test_local_strategy_cli_persists_discovery_and_resume_invocation(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("OMNI_CI_REPO_ROOT", raising=False)
    examples = tmp_path / "examples"
    _write_strategy_manifest(examples / "mixed/ci.yaml")
    asset_manifest = tmp_path / "assets.yaml"
    asset_manifest.write_text("assets: []\n", encoding="utf-8")
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(asset_manifest),
                "static": {"enabled": False},
                "coverage": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
                "baseline": {"mode": "compare"},
                "managed_judges": {"enabled": True},
            }
        ),
        encoding="utf-8",
    )
    selected_for_preflight = []

    def fake_preflight(config, **kwargs):
        selected_for_preflight.append(list(kwargs["selected_models"]))
        return {"passed": True, "machine_fingerprint": "machine", "checks": []}

    monkeypatch.setattr(pipeline, "run_preflight", fake_preflight)
    monkeypatch.setattr(
        pipeline, "_pipeline_fingerprint", lambda *args, **kwargs: "stable"
    )
    reclaimed = []
    monkeypatch.setattr(
        pipeline,
        "_resume_reclaim_local_stages",
        lambda *args, **kwargs: reclaimed.append(args[-1])
        or {"schema_version": "1.0", "stages": []},
    )

    run_id = "local-strategy-resume-unit"
    assert (
        pipeline.main(
            [
                "--config",
                str(config_path),
                "--run-id",
                run_id,
                "--deployment-strategy",
                "local",
                "--preflight-only",
            ]
        )
        == 0
    )
    run_root = tmp_path / "artifacts" / run_id
    discovery = json.loads((run_root / "discovery.json").read_text())
    checkpoint = json.loads((run_root / "checkpoint.json").read_text())
    assert discovery["filters"] == {
        "models": [],
        "suites": [],
        "skip_models": [],
        "skip_suites": [],
        "tier": None,
        "deployment_strategies": ["local"],
        "workload_profile": "release",
    }
    assert [item["suite"] for item in discovery["selected"]] == ["local_nightly"]
    assert discovery["selected"][0]["deployment_strategy"] == "local"
    assert discovery["selection_fingerprint"] == checkpoint["invocation"]["fingerprint"]
    assert checkpoint["invocation"]["deployment_strategies"] == ["local"]
    assert len(checkpoint["invocation"]["fingerprint"]) == 64
    assert [item["suite"] for item in selected_for_preflight[0]] == ["local_nightly"]
    assert pipeline.os.environ["OMNI_CI_REPO_ROOT"] == str(ROOT)

    # With no repeated flags, resume restores the exact local selector and its
    # preflight-only mode.  The cleanup hook is stubbed so this remains a pure
    # selection/checkpoint test and cannot touch processes or accelerators.
    assert pipeline.main(["--config", str(config_path), "--resume", run_id]) == 0
    assert [item["suite"] for item in selected_for_preflight[1]] == ["local_nightly"]
    assert [item["suite"] for item in reclaimed[0]] == ["local_nightly"]
    authenticated_summary = (run_root / "summary.json").read_bytes()

    assert (
        pipeline.main(
            [
                "--config",
                str(config_path),
                "--resume",
                run_id,
                "--deployment-strategy",
                "distributed",
                "--preflight-only",
            ]
        )
        == 1
    )
    assert (run_root / "summary.json").read_bytes() == authenticated_summary
    failed_resume = json.loads((run_root / "resume-failure.json").read_text())
    assert failed_resume["stages"][-1] == {
        "name": "resume-selection",
        "verdict": "failed",
    }
    assert len(selected_for_preflight) == 2
    assert len(reclaimed) == 1

    monkeypatch.setattr(
        pipeline, "_pipeline_fingerprint", lambda *args, **kwargs: "changed"
    )
    assert pipeline.main(["--config", str(config_path), "--resume", run_id]) == 1
    assert (run_root / "summary.json").read_bytes() == authenticated_summary
    fingerprint_failure = json.loads((run_root / "resume-failure.json").read_text())
    assert fingerprint_failure["stages"][-1] == {
        "name": "resume-fingerprint",
        "verdict": "failed",
    }


def test_exact_suite_override_and_unmatched_override_are_blocking(tmp_path):
    manifest = tmp_path / "omni_flow/examples/model/ci.yaml"
    _write_manifest(
        manifest,
        name="model",
        suites=[("quality", "merge", "quality"), ("perf", "nightly", "perf")],
    )
    stages = discover_example_stages(
        tmp_path,
        {
            "overrides": [
                {
                    "manifest": "omni_flow/examples/model/ci.yaml",
                    "suite": "perf",
                    "enabled": False,
                    "reason": "not qualified on this runner",
                }
            ]
        },
    )
    assert (
        next(item for item in stages if item["suite"] == "quality")["enabled"] is True
    )
    assert next(item for item in stages if item["suite"] == "perf")["enabled"] is False
    selected, skipped, _mode = select_discovered_stages(stages, run_by_default=True)
    assert [item["suite"] for item in selected] == ["quality"]
    assert skipped == [
        {
            **next(
                item for item in discovery_report(stages) if item["suite"] == "perf"
            ),
            "verdict": "skipped",
            "skip_source": "config_override",
            "reason": "not qualified on this runner",
        }
    ]
    with pytest.raises(DiscoveryError, match="matched no manifest suite"):
        discover_example_stages(
            tmp_path,
            {
                "overrides": [
                    {
                        "manifest": "omni_flow/examples/model/ci.yaml",
                        "suite": "missing",
                        "enabled": False,
                        "reason": "missing",
                    }
                ]
            },
        )


def test_default_pipeline_reports_discovery_but_never_constructs_runner(
    tmp_path, monkeypatch
):
    examples = tmp_path / "examples"
    _write_manifest(
        examples / "new_model/ci.yaml",
        name="new_model",
        suites=[("nightly", "nightly", "perf")],
    )
    asset_manifest = tmp_path / "assets.yaml"
    asset_manifest.write_text("assets: []\n", encoding="utf-8")
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(asset_manifest),
                "static": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
            }
        ),
        encoding="utf-8",
    )
    constructed = []
    selected_for_preflight = []

    class _ForbiddenRunner:
        def __init__(self, *args, **kwargs):
            constructed.append((args, kwargs))
            raise AssertionError("safe default must not construct a model runner")

    def fake_preflight(config, **kwargs):
        selected_for_preflight.extend(kwargs["selected_models"])
        return {"passed": True, "machine_fingerprint": "machine", "checks": []}

    monkeypatch.setattr(pipeline, "SuiteRunner", _ForbiddenRunner)
    monkeypatch.setattr(pipeline, "run_preflight", fake_preflight)
    rc = pipeline.main(
        ["--config", str(config_path), "--run-id", "discovery-default-unit"]
    )
    assert rc == 0
    assert constructed == []
    assert selected_for_preflight == []
    summary = json.loads(
        (tmp_path / "artifacts/discovery-default-unit/summary.json").read_text()
    )
    assert summary["discovery"]["stage_count"] == 1
    assert summary["discovery"]["selected"] == []
    assert len(summary["discovery"]["skipped"]) == 1


def test_preflight_only_suite_can_be_selected_but_never_constructs_runner(
    tmp_path, monkeypatch
):
    examples = tmp_path / "examples"
    manifest_path = examples / "remote/ci.yaml"
    _write_manifest(
        manifest_path,
        name="remote",
        suites=[("remote_contract", "weekly", "perf")],
    )
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["suites"][0].update(
        {
            "execution_mode": "preflight_only",
            "reason": "remote execution is not certified",
        }
    )
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    asset_manifest = tmp_path / "assets.yaml"
    asset_manifest.write_text("assets: []\n", encoding="utf-8")
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(asset_manifest),
                "static": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
            }
        ),
        encoding="utf-8",
    )
    constructed = []
    selected_for_preflight = []

    class _ForbiddenRunner:
        def __init__(self, *args, **kwargs):
            constructed.append((args, kwargs))
            raise AssertionError("preflight-only suite must not construct a runner")

    def fake_preflight(config, **kwargs):
        selected_for_preflight.extend(kwargs["selected_models"])
        return {"passed": True, "machine_fingerprint": "machine", "checks": []}

    monkeypatch.setattr(pipeline, "SuiteRunner", _ForbiddenRunner)
    monkeypatch.setattr(pipeline, "run_preflight", fake_preflight)
    rc = pipeline.main(
        [
            "--config",
            str(config_path),
            "--run-id",
            "preflight-only-suite-unit",
            "--model",
            "remote",
            "--suite",
            "remote_contract",
        ]
    )

    assert rc == 0
    assert constructed == []
    assert selected_for_preflight[0]["execution_mode"] == "preflight_only"
    summary = json.loads(
        (tmp_path / "artifacts/preflight-only-suite-unit/summary.json").read_text()
    )
    assert summary["models"][0]["summary"]["verdict"] == "planned"
    assert summary["models"][0]["artifact_root"] is None


@pytest.mark.parametrize("pending_judge", [False, True])
def test_explicit_tier_runs_each_matching_suite_as_its_own_stage(
    tmp_path, monkeypatch, pending_judge
):
    examples = tmp_path / "examples"
    _write_manifest(
        examples / "model/ci.yaml",
        name="model",
        suites=[
            ("short_quality", "merge", "quality"),
            ("nightly_perf", "nightly", "perf"),
        ],
    )
    asset_manifest = tmp_path / "assets.yaml"
    asset_manifest.write_text("assets: []\n", encoding="utf-8")
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(asset_manifest),
                "static": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
                "baseline": {"mode": "compare", "root": str(tmp_path / "baselines")},
            }
        ),
        encoding="utf-8",
    )
    calls = []
    runner_options = []
    selected_for_preflight = []

    class _DryRunner:
        def __init__(self, manifest, context, **kwargs):
            self.manifest = manifest
            self.context = context
            runner_options.append(kwargs)

        def run(
            self,
            level,
            *,
            trigger=None,
            dry_run=False,
            suite_ids=None,
            reuse_deployments=False,
            fail_fast=False,
        ):
            calls.append(
                {
                    "model": self.manifest.name,
                    "context_run_id": self.context.run_id,
                    "level": level,
                    "trigger": trigger,
                    "dry_run": dry_run,
                    "suite_ids": suite_ids,
                }
            )
            result = {"verdict": "planned", "level": level}
            if pending_judge:
                result.update(
                    judge_phase={"pending": True},
                    suites=[{"suite_id": suite_ids[0], "verdict": "passed"}],
                )
            return result

    def fake_preflight(config, **kwargs):
        selected_for_preflight.extend(kwargs["selected_models"])
        return {"passed": True, "machine_fingerprint": "machine", "checks": []}

    monkeypatch.setattr(pipeline, "SuiteRunner", _DryRunner)
    monkeypatch.setattr(pipeline, "run_preflight", fake_preflight)
    rc = pipeline.main(
        [
            "--config",
            str(config_path),
            "--run-id",
            "discovery-tier-unit",
            "--tier",
            "nightly",
            "--suite",
            "nightly_perf",
            "--baseline-mode",
            "capture",
            "--allow-dirty-capture",
            "--dry-run-models",
        ]
    )
    assert rc == 0
    assert [item["suite"] for item in selected_for_preflight] == ["nightly_perf"]
    assert calls == [
        {
            "model": "model",
            "context_run_id": (
                "discovery-tier-unit." + selected_for_preflight[0]["artifact_key"]
            ),
            "level": "perf",
            "trigger": "nightly",
            "dry_run": True,
            "suite_ids": ["nightly_perf"],
        }
    ]
    assert runner_options[0]["record_baselines"] is True
    summary = json.loads(
        (tmp_path / "artifacts/discovery-tier-unit/summary.json").read_text()
    )
    baseline = summary["baseline"]
    assert summary["verdict"] == "planned"
    assert baseline["automatic_promotion"] is False
    assert baseline["candidate_only"] is True
    assert baseline["mode"] == "capture"
    assert baseline["root"] == str((tmp_path / "baselines").resolve())
    assert baseline["protected_master_eligible"] is False
    assert "source" not in baseline
    assert "capture_revision" not in baseline
    assert runner_options[0]["git_sha"] == baseline["git_sha"]


def test_resume_requires_complete_model_artifact_tree(tmp_path):
    manifest_path = tmp_path / "examples/model/ci.yaml"
    _write_manifest(
        manifest_path,
        name="model",
        suites=[("smoke", "nightly", "smoke")],
    )
    manifest = load_manifest(manifest_path)
    context = RunContext(
        "stage", tmp_path / "artifacts", manifest.name, "local", "smoke"
    )
    summary = SuiteRunner(manifest, context).run("smoke", suite_ids=["smoke"])
    assert summary["verdict"] == "passed"
    summary_path = tmp_path / "artifacts/stage/summary.json"
    assert pipeline._model_artifacts_complete(summary_path) is True

    # A completed dataset run need not retain the runner's intermediate
    # checkpoint files in order for the model stage to be resumable.
    plan_path = summary_path.parent / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan["suites"][0]["runs"][0]["dataset"] = "fixture"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    assert pipeline._model_artifacts_complete(summary_path) is True

    plan_path.unlink()
    assert pipeline._model_artifacts_complete(summary_path) is False


def test_pipeline_real_runner_artifact_path_junit_and_resume(tmp_path, monkeypatch):
    examples = tmp_path / "examples"
    _write_manifest(
        examples / "model/ci.yaml",
        name="model",
        suites=[("smoke", "nightly", "smoke")],
    )
    asset_manifest = tmp_path / "assets/manifest.yaml"
    asset_manifest.parent.mkdir()
    asset_manifest.write_text("assets: []\n", encoding="utf-8")
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "dataset_root": str(tmp_path),
                "asset_manifest": str(asset_manifest),
                "static": {"enabled": False},
                "discovery": {"root": str(examples), "run_by_default": False},
                "baseline": {"mode": "compare"},
            }
        ),
        encoding="utf-8",
    )

    def fake_preflight(config, **kwargs):
        return {"passed": True, "machine_fingerprint": "machine", "checks": []}

    monkeypatch.setattr(pipeline, "run_preflight", fake_preflight)
    # This test owns a temporary manifest and verifies stage artifact/resume
    # wiring, not repository hashing.  Keep its source fingerprint stable when
    # another process legitimately edits the shared outer worktree between the
    # first invocation and resume; fingerprint behavior has dedicated tests.
    monkeypatch.setattr(
        pipeline,
        "_pipeline_fingerprint",
        lambda *args, **kwargs: "artifact-resume-fixture",
    )
    run_id = "real-stage-resume-unit"
    rc = pipeline.main(
        [
            "--config",
            str(config_path),
            "--run-id",
            run_id,
            "--model",
            "model",
            "--suite",
            "smoke",
        ]
    )
    assert rc == 0

    run_root = tmp_path / "artifacts" / run_id
    checkpoint = json.loads((run_root / "checkpoint.json").read_text())
    stage_id = checkpoint["invocation"]["selected_stage_ids"][0]
    stage = checkpoint["stages"][stage_id]
    stage_summary = Path(stage["summary"])
    assert stage_summary.is_file()
    assert stage_summary.parent.name.startswith(f"{run_id}.")
    assert pipeline._model_artifacts_complete(stage_summary) is True
    assert len(ET.parse(run_root / "junit.xml").findall(".//testcase")) == 1

    class _ForbiddenRunner:
        def __init__(self, *args, **kwargs):
            raise AssertionError(
                "complete resumed stage must not construct SuiteRunner"
            )

    monkeypatch.setattr(pipeline, "SuiteRunner", _ForbiddenRunner)
    assert pipeline.main(["--config", str(config_path), "--resume", run_id]) == 0
    resumed = json.loads((run_root / "summary.json").read_text())
    assert resumed["models"][0]["artifact_root"] == str(stage_summary.parent)
    assert len(ET.parse(run_root / "junit.xml").findall(".//testcase")) == 1


def test_pipeline_fingerprint_excludes_untracked_execution_helpers(tmp_path):
    repository = tmp_path / "repo"
    repository.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    config_path = repository / "pipeline.yaml"
    config_path.write_text("schema_version: '1.0'\n", encoding="utf-8")
    tracked = repository / "tracked.txt"
    tracked.write_text("tracked\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "pipeline.yaml", "tracked.txt"], cwd=repository, check=True
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=repository,
        check=True,
    )
    helper = repository / "omni_flow/ci/benchmark/command_stress.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("VERSION = 1\n", encoding="utf-8")
    first = pipeline._pipeline_fingerprint(
        repository, config_path, {"schema_version": "1.0"}, "a" * 40, []
    )
    helper.write_text("VERSION = 2\n", encoding="utf-8")
    second = pipeline._pipeline_fingerprint(
        repository, config_path, {"schema_version": "1.0"}, "a" * 40, []
    )
    assert first == second


def test_lightweight_pipeline_fingerprint_does_not_hash_repository_content(
    tmp_path, monkeypatch
):
    repository = tmp_path / "repo"
    repository.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    config_path = repository / "pipeline.yaml"
    config_path.write_text("schema_version: '1.0'\n", encoding="utf-8")
    monkeypatch.setattr(
        pipeline,
        "_tree_hash",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("tree content hash must be skipped")
        ),
    )

    fingerprint = pipeline._pipeline_fingerprint(
        repository,
        config_path,
        {"schema_version": "1.0"},
        "a" * 40,
        [],
        lightweight=True,
    )

    assert len(fingerprint) == 64


def test_preflight_failure_quarantines_whole_shared_deployment_group():
    selected = [
        {
            "name": "shared",
            "manifest": "examples/shared/ci/ci.yaml",
            "variant": "local",
            "execution_mode": "run",
            "stage_id": "model.shared.first.1",
            "artifact_key": "shared-first",
            "suite": "first",
        },
        {
            "name": "shared",
            "manifest": "examples/shared/ci/ci.yaml",
            "variant": "local",
            "execution_mode": "run",
            "stage_id": "model.shared.second.2",
            "artifact_key": "shared-second",
            "suite": "second",
        },
        {
            "name": "healthy",
            "manifest": "examples/healthy/ci/ci.yaml",
            "variant": "local",
            "execution_mode": "run",
            "stage_id": "model.healthy.only.3",
            "artifact_key": "healthy-only",
            "suite": "only",
        },
    ]
    preflight = {
        "models": [
            {
                "selected": True,
                "passed": False,
                "stage_id": "model.shared.second.2",
                "error": "missing runtime dependency",
            }
        ]
    }

    remaining, skipped, groups = pipeline._quarantine_failed_preflight_groups(
        selected, preflight
    )

    assert [item["suite"] for item in remaining] == ["only"]
    assert [item["suite"] for item in skipped] == ["first", "second"]
    assert {item["skip_source"] for item in skipped} == {
        "preflight_group_failure"
    }
    assert groups[0]["failed_suites"] == ["second"]


@pytest.mark.parametrize(
    ("suite_verdict", "pending", "expected"),
    [("passed", True, "planned"), ("failed", True, "failed"), ("passed", False, "passed")],
)
def test_suite_stage_preserves_retained_media_judge_gate(suite_verdict, pending, expected):
    # The runner closes candidate generation at suite scope, while retained
    # media remains pending at model scope until authenticated judge finalize.
    model = {
        "suite": "realtime_perf",
        "summary": {
            "verdict": "planned" if pending else "passed",
            "judge_phase": {"mode": "deferred_candidate", "pending": pending},
            "suites": [{"suite_id": "realtime_perf", "verdict": suite_verdict}],
        },
    }
    assert pipeline._model_stage_verdict(model) == expected


@pytest.mark.parametrize("pending", [False, True])
def test_suite_stage_preserves_model_wide_failure(pending):
    model = {
        "suite": "deterministic_accuracy",
        "summary": {
            "verdict": "failed",
            "failure": "baseline capture failed: incompatible metric policies",
            "judge_phase": {"pending": pending},
            "suites": [{"suite_id": "deterministic_accuracy", "verdict": "passed"}],
        },
    }
    assert pipeline._model_stage_verdict(model) == "failed"


def test_suite_stage_does_not_inherit_another_suite_failure():
    model = {
        "suite": "quality",
        "summary": {
            "verdict": "failed",
            "failure": None,
            "suites": [
                {"suite_id": "quality", "verdict": "passed"},
                {"suite_id": "performance", "verdict": "failed"},
            ],
        },
    }
    assert pipeline._model_stage_verdict(model) == "passed"
