from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from omni_flow.ci import pipeline


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=repository,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _baseline_commit_fixture(tmp_path: Path, *, improved: bool = True):
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "-q")
    _git(repository, "config", "user.name", "Omni CI")
    _git(repository, "config", "user.email", "omni-ci@example.invalid")
    (repository / ".gitignore").write_text("artifacts/\n", encoding="utf-8")
    (repository / "README.md").write_text("fixture\n", encoding="utf-8")
    config = {
        "schema_version": "1.0",
        "artifact_root": "artifacts/ci",
        "static": {"enabled": True, "profile": "all"},
    }
    config_path = repository / "pipeline.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    _git(repository, "add", ".gitignore", "README.md", "pipeline.yaml")
    _git(repository, "commit", "-qm", "fixture")
    source_sha = _git(repository, "rev-parse", "HEAD")

    run_root = repository / "artifacts/ci/update-run"
    run_root.mkdir(parents=True)
    baseline = (
        repository
        / "omni_flow/examples/example/ci/baselines/promoted/performance/key.json"
    )
    updates = []
    if improved:
        baseline.parent.mkdir(parents=True)
        baseline.write_text('{"metric": 2}\n', encoding="utf-8")
        index = baseline.parents[2] / "index.json"
        index.write_text('{"active": ["key"]}\n', encoding="utf-8")
        updates.append(
            {
                "kind": "performance",
                "key": "key",
                "status": "initialized",
                "updated": True,
                "baseline": str(baseline),
                "baseline_root": str(baseline.parents[2]),
                "baseline_after_sha256": hashlib.sha256(
                    baseline.read_bytes()
                ).hexdigest(),
                "index": str(index),
                "index_after_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
            }
        )
    (run_root / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "run_id": "update-run",
                "command": "examples",
                "verdict": "passed",
                "baseline": {
                    "mode": "update",
                    "update_status": "finalized",
                    "git_sha": source_sha,
                },
            }
        ),
        encoding="utf-8",
    )
    (run_root / "baseline-updates.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "status": "finalized",
                "updates": updates,
            }
        ),
        encoding="utf-8",
    )
    tests_run_root = repository / "artifacts/ci/tests-run"
    _write_passing_tests_artifact(
        repository,
        tests_run_root,
        config_path=config_path,
        config=config,
        git_sha=source_sha,
    )
    return repository, run_root, tests_run_root, baseline


def _write_passing_tests_artifact(
    repository: Path,
    tests_run_root: Path,
    *,
    config_path: Path,
    config: dict,
    git_sha: str,
) -> None:
    static_root = tests_run_root / "static/stage"
    execution = static_root / "execution"
    junit_root = static_root / "junit"
    collection_root = static_root / "collection"
    execution.mkdir(parents=True)
    junit_root.mkdir()
    collection_root.mkdir()
    stdout = execution / "test.stdout.txt"
    stderr = execution / "test.stderr.txt"
    junit = junit_root / "test.xml"
    collection_stdout = collection_root / "test.stdout.txt"
    collection_stderr = collection_root / "test.stderr.txt"
    stdout.write_text("passed\n", encoding="utf-8")
    stderr.write_text("", encoding="utf-8")
    collection_stdout.write_text("1 test collected\n", encoding="utf-8")
    collection_stderr.write_text("", encoding="utf-8")
    xml = b"<?xml version='1.0'?><testsuite tests='1' failures='0' errors='0'/>"
    junit.write_bytes(xml)
    (static_root / "junit.xml").write_bytes(xml)
    file_result = {
        "path": "test_example.py",
        "passed": True,
        "junit": "junit/test.xml",
        "stdout": "execution/test.stdout.txt",
        "stderr": "execution/test.stderr.txt",
        "artifact_sha256": {
            "junit": hashlib.sha256(junit.read_bytes()).hexdigest(),
            "stdout": hashlib.sha256(stdout.read_bytes()).hexdigest(),
            "stderr": hashlib.sha256(stderr.read_bytes()).hexdigest(),
        },
    }
    static_summary = {
        "schema_version": "1.0",
        "stage": "static",
        "run_id": "stage",
        "fingerprint": "static-fixture",
        "tracked_file_count": 1,
        "discovered_file_count": 1,
        "selected_file_count": 1,
        "excluded_files": [],
        "collection": [
            {
                "path": "test_example.py",
                "passed": True,
                "stdout": "collection/test.stdout.txt",
                "stderr": "collection/test.stderr.txt",
                "artifact_sha256": {
                    "stdout": hashlib.sha256(
                        collection_stdout.read_bytes()
                    ).hexdigest(),
                    "stderr": hashlib.sha256(
                        collection_stderr.read_bytes()
                    ).hexdigest(),
                },
            }
        ],
        "files": [file_result],
        "verdict": "passed",
    }
    (static_root / "summary.json").write_text(
        json.dumps(static_summary), encoding="utf-8"
    )
    fingerprint = pipeline._pipeline_fingerprint(
        repository, config_path, config, git_sha, []
    )
    tests_summary = {
        "schema_version": "1.0",
        "run_id": tests_run_root.name,
        "config": str(config_path),
        "fingerprint": fingerprint,
        "command": "tests",
        "verdict": "passed",
        "stages": [{"name": "static", "verdict": "passed"}],
        "models": [],
        "static": static_summary,
    }
    (tests_run_root / "summary.json").write_text(
        json.dumps(tests_summary), encoding="utf-8"
    )


def test_baseline_commit_dry_run_never_stages_or_commits(tmp_path):
    repository, run_root, tests_run_root, baseline = _baseline_commit_fixture(tmp_path)
    before = _git(repository, "rev-parse", "HEAD")

    report = pipeline._commit_completed_baseline_updates(
        repository, run_root, tests_run_root=tests_run_root, dry_run=True
    )

    assert report["status"] == "would_commit"
    assert report["committed"] is False
    assert report["pushed"] is False
    assert report["paths"] == sorted(
        [
            baseline.relative_to(repository).as_posix(),
            (baseline.parents[2] / "index.json").relative_to(repository).as_posix(),
        ]
    )
    assert _git(repository, "rev-parse", "HEAD") == before
    assert pipeline._git_cached_paths(repository) == set()


def test_baseline_commit_rejects_missing_static_collection_artifact(tmp_path):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(tmp_path)
    collection_stdout = tests_run_root / "static/stage/collection/test.stdout.txt"
    collection_stdout.unlink()

    with pytest.raises(ValueError, match="static summary or per-file artifacts"):
        pipeline._commit_completed_baseline_updates(
            repository, run_root, tests_run_root=tests_run_root, dry_run=True
        )


def test_baseline_commit_requires_bot_and_protected_signal(tmp_path, monkeypatch):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(tmp_path)
    monkeypatch.delenv("OMNI_CI_BASELINE_BOT", raising=False)
    monkeypatch.delenv("OMNI_CI_PROTECTED_BRANCH", raising=False)
    monkeypatch.delenv("CI_COMMIT_REF_PROTECTED", raising=False)
    monkeypatch.delenv("GITHUB_REF_PROTECTED", raising=False)

    with pytest.raises(ValueError, match="OMNI_CI_BASELINE_BOT"):
        pipeline._commit_completed_baseline_updates(
            repository, run_root, tests_run_root=tests_run_root, dry_run=False
        )

    monkeypatch.setenv("OMNI_CI_BASELINE_BOT", "true")
    with pytest.raises(ValueError, match="protected-branch"):
        pipeline._commit_completed_baseline_updates(
            repository, run_root, tests_run_root=tests_run_root, dry_run=False
        )


def test_baseline_commit_stages_exact_allowlist_and_never_pushes(tmp_path, monkeypatch):
    repository, run_root, tests_run_root, baseline = _baseline_commit_fixture(tmp_path)
    monkeypatch.setenv("OMNI_CI_BASELINE_BOT", "true")
    monkeypatch.setenv("OMNI_CI_PROTECTED_BRANCH", "true")

    report = pipeline._commit_completed_baseline_updates(
        repository, run_root, tests_run_root=tests_run_root, dry_run=False
    )

    assert report["status"] == "committed"
    assert report["committed"] is True
    assert report["pushed"] is False
    assert set(
        _git(repository, "show", "--pretty=", "--name-only", "HEAD").splitlines()
    ) == {
        baseline.relative_to(repository).as_posix(),
        (baseline.parents[2] / "index.json").relative_to(repository).as_posix(),
    }
    assert _git(repository, "status", "--porcelain") == ""


def test_baseline_commit_refuses_unrelated_or_preexisting_dirty_files(tmp_path):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(tmp_path)
    (repository / "README.md").write_text("unrelated\n", encoding="utf-8")
    summary_path = tests_run_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config_path = Path(summary["config"])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    summary["fingerprint"] = pipeline._pipeline_fingerprint(
        repository, config_path, config, None, []
    )
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected=.*README.md"):
        pipeline._commit_completed_baseline_updates(
            repository, run_root, tests_run_root=tests_run_root, dry_run=True
        )


def test_no_improvement_is_a_successful_no_commit(tmp_path):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(
        tmp_path, improved=False
    )

    report = pipeline._commit_completed_baseline_updates(
        repository, run_root, tests_run_root=tests_run_root, dry_run=False
    )

    assert report["status"] == "no_improvement"
    assert report["committed"] is False
    assert _git(repository, "status", "--porcelain") == ""


def test_commit_cli_requires_explicit_tests_run_id(capsys):
    with pytest.raises(SystemExit) as caught:
        pipeline._main_impl(
            ["--resume", "update-run", "--commit-baselines"],
            command="examples",
            command_explicit=True,
        )

    assert caught.value.code == 2
    assert "requires --tests-run-id RUN_ID" in capsys.readouterr().err


def test_commit_refuses_missing_tests_artifact(tmp_path):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(tmp_path)

    with pytest.raises(FileNotFoundError, match="tests run summary"):
        pipeline._commit_completed_baseline_updates(
            repository,
            run_root,
            tests_run_root=tests_run_root.with_name("missing-tests"),
            dry_run=True,
        )


def test_commit_refuses_failed_tests_artifact(tmp_path):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(tmp_path)
    summary_path = tests_run_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["verdict"] = "failed"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="passed tests artifact"):
        pipeline._commit_completed_baseline_updates(
            repository,
            run_root,
            tests_run_root=tests_run_root,
            dry_run=True,
        )


def test_commit_refuses_incomplete_static_artifacts(tmp_path):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(tmp_path)
    (tests_run_root / "static/stage/execution/test.stdout.txt").unlink()

    with pytest.raises(ValueError, match="static summary.*incomplete"):
        pipeline._commit_completed_baseline_updates(
            repository,
            run_root,
            tests_run_root=tests_run_root,
            dry_run=True,
        )


def test_commit_refuses_partial_static_selection(tmp_path):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(tmp_path)
    static_path = tests_run_root / "static/stage/summary.json"
    static_summary = json.loads(static_path.read_text(encoding="utf-8"))
    static_summary["selected_file_count"] = 0
    static_path.write_text(json.dumps(static_summary), encoding="utf-8")
    summary_path = tests_run_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["static"] = static_summary
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="select every discovered"):
        pipeline._commit_completed_baseline_updates(
            repository,
            run_root,
            tests_run_root=tests_run_root,
            dry_run=True,
        )


def test_commit_refuses_baseline_from_different_head(tmp_path):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(tmp_path)
    summary_path = run_root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["baseline"]["git_sha"] = "f" * 40
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="HEAD differs"):
        pipeline._commit_completed_baseline_updates(
            repository,
            run_root,
            tests_run_root=tests_run_root,
            dry_run=True,
        )


def test_commit_refuses_unexpected_source_change_after_tests(tmp_path):
    repository, run_root, tests_run_root, _baseline = _baseline_commit_fixture(tmp_path)
    (repository / "README.md").write_text("changed after tests\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected=.*README.md"):
        pipeline._commit_completed_baseline_updates(
            repository,
            run_root,
            tests_run_root=tests_run_root,
            dry_run=True,
        )


@pytest.mark.parametrize(
    ("field", "relative", "message"),
    [
        (
            "baseline",
            "captures/performance/key.json",
            "payload path does not match",
        ),
        (
            "baseline",
            "audit/performance/key.json",
            "payload path does not match",
        ),
        (
            "index",
            "promoted/performance/index.json",
            "index path is not canonical",
        ),
    ],
)
def test_commit_path_roles_reject_capture_audit_and_fake_index(
    tmp_path, field, relative, message
):
    repository, run_root, _tests_run_root, baseline = _baseline_commit_fixture(tmp_path)
    report = json.loads((run_root / "baseline-updates.json").read_text())
    item = report["updates"][0]
    item[field] = str(baseline.parents[2] / relative)

    with pytest.raises(ValueError, match=message):
        pipeline._baseline_update_commit_paths(repository, item)


def test_commit_path_roles_bind_kind_key_and_baseline_root(tmp_path):
    repository, run_root, _tests_run_root, _baseline = _baseline_commit_fixture(
        tmp_path
    )
    report = json.loads((run_root / "baseline-updates.json").read_text())
    original = report["updates"][0]

    wrong_kind = {**original, "kind": "accuracy"}
    with pytest.raises(ValueError, match="baseline_root/kind/key"):
        pipeline._baseline_update_commit_paths(repository, wrong_kind)

    wrong_key = {**original, "key": "another-key"}
    with pytest.raises(ValueError, match="baseline_root/kind/key"):
        pipeline._baseline_update_commit_paths(repository, wrong_key)

    wrong_root = {
        **original,
        "baseline_root": str(
            repository / "omni_flow/examples/example/ci/baselines/promoted"
        ),
    }
    with pytest.raises(ValueError, match="not exactly"):
        pipeline._baseline_update_commit_paths(repository, wrong_root)


def _pipeline_finalize_fixture(tmp_path):
    run_root = tmp_path / "artifacts/examples-run"
    model_root = run_root / "models/example/stage"
    model_root.mkdir(parents=True)
    prepared = {
        "kind": "performance",
        "key": "key",
        "status": "prepared",
        "updated": False,
        "would_update": True,
        "decision": str(run_root / "decision.json"),
    }
    model_summary = {
        "model": "example",
        "verdict": "passed",
        "baseline_updates": [prepared],
    }
    model_path = model_root / "summary.json"
    model_path.write_text(
        json.dumps(model_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = {
        "models": [
            {
                "name": "example",
                "artifact_root": str(model_root),
                "summary": model_summary,
            }
        ]
    }
    finalized = {
        **prepared,
        "status": "updated",
        "updated": True,
        "transaction_id": "a" * 64,
        "finalization": str(run_root / "finalization.json"),
        "finalization_marker_sha256": "b" * 64,
    }
    return run_root, model_path, summary, prepared, finalized


def test_pipeline_finalize_writes_model_and_report_inside_callback(
    tmp_path, monkeypatch
):
    run_root, model_path, summary, _prepared, finalized = _pipeline_finalize_fixture(
        tmp_path
    )

    def fake_finalize(paths, *, artifact_writer):
        assert paths == [finalized["decision"]]
        artifact_writer([finalized])
        return [finalized]

    monkeypatch.setattr(pipeline, "finalize_prepared_updates", fake_finalize)
    result = pipeline._finalize_pipeline_baseline_updates(summary, run_root)

    assert result["transaction_ids"] == ["a" * 64]
    assert result["updated_count"] == 1
    assert summary["models"][0]["summary"]["baseline_updates"] == [finalized]
    assert json.loads(model_path.read_text())["baseline_updates"] == [finalized]
    report = json.loads((run_root / "baseline-updates.json").read_text())
    assert report["updates"] == [finalized]


def test_pipeline_finalize_callback_failure_restores_files_and_memory(
    tmp_path, monkeypatch
):
    run_root, model_path, summary, prepared, finalized = _pipeline_finalize_fixture(
        tmp_path
    )
    report_path = run_root / "baseline-updates.json"
    report_path.write_bytes(b"previous report bytes\n")
    previous_model = model_path.read_bytes()
    previous_report = report_path.read_bytes()

    def fake_finalize(_paths, *, artifact_writer):
        artifact_writer([finalized])
        raise AssertionError("artifact writer should have raised")

    atomic_json = pipeline._atomic_json

    def fail_report(path, value):
        if Path(path) == report_path:
            raise OSError("injected pipeline report failure")
        return atomic_json(path, value)

    monkeypatch.setattr(pipeline, "finalize_prepared_updates", fake_finalize)
    monkeypatch.setattr(pipeline, "_atomic_json", fail_report)

    with pytest.raises(OSError, match="pipeline report"):
        pipeline._finalize_pipeline_baseline_updates(summary, run_root)

    assert model_path.read_bytes() == previous_model
    assert report_path.read_bytes() == previous_report
    assert summary["models"][0]["summary"]["baseline_updates"] == [prepared]


@pytest.mark.parametrize(
    ("path", "allowed"),
    [
        (
            "omni_flow/examples/foo/ci/baselines/promoted/performance/key.json",
            True,
        ),
        ("omni_flow/examples/foo/ci/baselines/index.json", True),
        (
            "omni_flow/examples/foo/ci/baselines/captures/performance/key.json",
            False,
        ),
        (
            "omni_flow/examples/foo/ci/baselines/audit/performance/key.json",
            False,
        ),
        ("omni_flow/examples/foo/ci/baselines/promoted/index.json", False),
        (
            "omni_flow/examples/nested/foo/ci/baselines/promoted/performance/key.json",
            False,
        ),
        ("omni_flow/examples/foo/ci/baselines/key.yaml", False),
        ("omni_flow/ci/baselines/promoted/performance/key.json", False),
        ("artifacts/ci/baselines/promoted/performance/key.json", False),
    ],
)
def test_versioned_example_baseline_allowlist(path, allowed):
    assert pipeline._is_versioned_example_baseline(path) is allowed
