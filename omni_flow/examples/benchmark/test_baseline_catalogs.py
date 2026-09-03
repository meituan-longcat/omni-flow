from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from omni_flow.examples.benchmark.validate_baseline_catalogs import validate_catalogs


REPO_ROOT = Path(__file__).resolve().parents[3]


def test_example_baseline_catalogs_are_complete_and_consistent() -> None:
    report = validate_catalogs(REPO_ROOT)
    assert report["ok"], report["errors"]
    manifest_count = len(list((REPO_ROOT / "omni_flow/examples").rglob("ci/ci.yaml")))
    assert report["catalog_count"] == report["manifest_count"] == manifest_count
    assert (
        report["active_count"] + report["provisional_count"] + report["planned_count"]
        >= manifest_count
    )


def test_local_bootstrap_artifact_hashes_when_artifacts_are_available() -> None:
    if not (REPO_ROOT / "artifacts" / "ci" / "bagel-real-3").is_dir():
        pytest.skip(
            "ignored local bootstrap artifacts are not present in this checkout"
        )
    report = validate_catalogs(REPO_ROOT, require_artifacts=True)
    assert report["ok"], report["errors"]
    assert report["checked_artifact_files"] == report["provisional_count"] * 3
    assert report["missing_artifact_files"] == 0


def test_only_catalog_and_promoted_baseline_json_are_versionable() -> None:
    example = "deepseek_v2_llm_only"
    prefix = f"omni_flow/examples/{example}/ci/baselines"

    def ignored(relative: str) -> bool:
        result = subprocess.run(
            ["git", "check-ignore", "--quiet", "--no-index", relative],
            cwd=REPO_ROOT,
            check=False,
        )
        assert result.returncode in {0, 1}
        return result.returncode == 0

    assert not ignored(f"{prefix}/index.json")
    assert not ignored(f"{prefix}/promoted/performance/key.json")
    assert ignored(f"{prefix}/captures/performance/key.json")
    assert ignored(f"{prefix}/decisions/performance/key.json")


def test_new_example_catalog_may_be_active_without_bootstrap_provenance(
    tmp_path: Path,
) -> None:
    ci_root = tmp_path / "omni_flow/examples/new_example/ci"
    promoted = ci_root / "baselines/promoted/performance/key.json"
    promoted.parent.mkdir(parents=True)
    (ci_root / "ci.yaml").write_text("name: new_example\n", encoding="utf-8")
    promoted.write_text("{}\n", encoding="utf-8")
    digest = hashlib.sha256(promoted.read_bytes()).hexdigest()
    (ci_root / "baselines/index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "example": "new_example",
                "active": [
                    {
                        "path": "promoted/performance/key.json",
                        "kind": "performance",
                        "key": "key",
                        "git_sha": "a" * 40,
                        "sha256": digest,
                    }
                ],
                "provisional": [],
                "planned": [],
            }
        ),
        encoding="utf-8",
    )

    report = validate_catalogs(tmp_path)

    assert report["ok"], report["errors"]
    assert report["manifest_count"] == report["catalog_count"] == 1
    assert report["active_count"] == 1
    assert report["provisional_count"] == report["planned_count"] == 0


def test_active_baseline_catalog_rejects_symlink_payload(tmp_path: Path) -> None:
    ci_root = tmp_path / "omni_flow/examples/new_example/ci"
    promoted = ci_root / "baselines/promoted/performance/key.json"
    promoted.parent.mkdir(parents=True)
    (ci_root / "ci.yaml").write_text("name: new_example\n", encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text("{}\n", encoding="utf-8")
    promoted.symlink_to(outside)
    digest = hashlib.sha256(outside.read_bytes()).hexdigest()
    (ci_root / "baselines/index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "example": "new_example",
                "active": [
                    {
                        "path": "promoted/performance/key.json",
                        "kind": "performance",
                        "key": "key",
                        "git_sha": "a" * 40,
                        "sha256": digest,
                    }
                ],
                "provisional": [],
                "planned": [],
            }
        ),
        encoding="utf-8",
    )

    report = validate_catalogs(tmp_path)

    assert report["ok"] is False
    assert any("symlink or alias" in error for error in report["errors"])


def test_provisional_catalog_accepts_top_level_examples_pipeline_summary(
    tmp_path: Path,
) -> None:
    ci_root = tmp_path / "omni_flow/examples/new_example/ci"
    baseline_root = ci_root / "baselines"
    baseline_root.mkdir(parents=True)
    (ci_root / "ci.yaml").write_text("name: new_example\n", encoding="utf-8")
    run_id = "examples-run"
    artifact_root = tmp_path / "artifacts/ci" / run_id
    artifact_root.mkdir(parents=True)
    files = {
        "summary": "summary.json",
        "aggregate": "models/new_example/aggregate/performance.json",
        "evaluation": "models/new_example/aggregate/regression.json",
    }
    (artifact_root / "models/new_example/aggregate").mkdir(parents=True)
    (artifact_root / files["summary"]).write_text(
        json.dumps(
            {
                "run_id": run_id,
                "git_sha": "a" * 40,
                "command": "examples",
                "models": [{"name": "new_example", "suite": "perf"}],
            }
        ),
        encoding="utf-8",
    )
    for role in ("aggregate", "evaluation"):
        (artifact_root / files[role]).write_text("{}\n", encoding="utf-8")
    file_entries = {
        role: {
            "path": path,
            "sha256": hashlib.sha256((artifact_root / path).read_bytes()).hexdigest(),
        }
        for role, path in files.items()
    }
    (baseline_root / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "example": "new_example",
                "active": [],
                "provisional": [
                    {
                        "kind": "performance",
                        "suite": "perf",
                        "run_id": run_id,
                        "artifact_root": f"artifacts/ci/{run_id}",
                        "source_git_sha": "a" * 40,
                        "dirty_or_unverified_source": {
                            "code": "dirty_worktree",
                            "detail": "candidate only",
                        },
                        "files": file_entries,
                    }
                ],
                "planned": [],
            }
        ),
        encoding="utf-8",
    )

    report = validate_catalogs(tmp_path, require_artifacts=True)

    assert report["ok"], report["errors"]
    assert report["checked_artifact_files"] == 3
