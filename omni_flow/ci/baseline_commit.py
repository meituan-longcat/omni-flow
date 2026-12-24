"""Baseline update finalization, rollback snapshots, and git commit validation for CI pipelines."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .baseline import validate_baseline_catalog


def finalize_prepared_updates(*args: Any, **kwargs: Any):
    from . import pipeline as _pipeline
    return _pipeline.finalize_prepared_updates(*args, **kwargs)


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_json(path: Path, value: Any) -> None:
    from . import pipeline as _pipeline
    _pipeline._atomic_json(path, value)


def _unique_model_artifacts(summary: dict[str, Any]) -> list[dict[str, Any]]:
    from .pipeline import _unique_model_artifacts as _impl
    return _impl(summary)


def _pipeline_fingerprint(*args: Any, **kwargs: Any) -> str:
    from .pipeline import _pipeline_fingerprint as _impl
    return _impl(*args, **kwargs)


def _static_artifacts_complete(summary_path: Path) -> bool:
    from .pipeline import _static_artifacts_complete as _impl
    return _impl(summary_path)

def _example_baseline_root(root: Path, manifest: str | Path) -> Path:
    """Return the versioned baseline directory owned by one example manifest."""

    manifest_path = _resolve(root, manifest)
    return (manifest_path.parent / "baselines").resolve()


def _finalize_pipeline_baseline_updates(
    summary: dict[str, Any], run_root: Path
) -> dict[str, Any]:
    """Publish baselines and their pipeline artifacts in one rollback domain."""

    decisions: list[str] = []
    for model in _unique_model_artifacts(summary):
        model_summary = model.get("summary", {})
        for update in model_summary.get("baseline_updates", []):
            if update.get("status") in {"prepared", "not_better"}:
                decision = update.get("decision")
                if not decision:
                    raise ValueError(
                        "prepared baseline update is missing its immutable decision"
                    )
                decisions.append(str(decision))
    # A single suite cannot legitimately prepare the same decision twice.
    if len(decisions) != len(set(decisions)):
        raise ValueError("duplicate prepared baseline decision in pipeline summary")
    missing = object()
    model_records: list[tuple[dict[str, Any], Any, Path | None]] = []
    artifact_paths: list[Path] = [run_root / "baseline-updates.json"]
    for model in _unique_model_artifacts(summary):
        model_summary = model.get("summary", {})
        artifact_root = model.get("artifact_root")
        summary_path = Path(artifact_root) / "summary.json" if artifact_root else None
        model_records.append(
            (
                model_summary,
                model_summary.get("baseline_updates", missing),
                summary_path,
            )
        )
        if summary_path is not None:
            artifact_paths.append(summary_path)
    snapshots = _snapshot_artifact_files(artifact_paths)
    written: dict[str, Any] = {}

    def write_artifacts(finalized: list[dict[str, Any]]) -> None:
        finalized_by_decision = {str(item.get("decision")): item for item in finalized}
        all_updates: list[dict[str, Any]] = []
        try:
            for model_summary, _original, summary_path in model_records:
                updates = []
                for update in model_summary.get("baseline_updates", []):
                    decision = update.get("decision")
                    updates.append(finalized_by_decision.get(str(decision), update))
                model_summary["baseline_updates"] = updates
                all_updates.extend(updates)
                if summary_path is not None:
                    _atomic_json(summary_path, model_summary)

            transaction_ids = sorted(
                {
                    str(item["transaction_id"])
                    for item in finalized
                    if item.get("transaction_id")
                }
            )
            result = {
                "schema_version": "1.0",
                "status": "finalized",
                "transaction_ids": transaction_ids,
                "decision_count": len(all_updates),
                "updated_count": sum(
                    item.get("updated") is True for item in all_updates
                ),
                "not_better_count": sum(
                    item.get("status") in {"not_better", "not_applicable"}
                    for item in all_updates
                ),
                "updates": all_updates,
            }
            _atomic_json(run_root / "baseline-updates.json", result)
            written.update(result)
        except Exception as error:
            for model_summary, original, _summary_path in model_records:
                if original is missing:
                    model_summary.pop("baseline_updates", None)
                else:
                    model_summary["baseline_updates"] = original
            try:
                _restore_artifact_files(snapshots)
            except Exception as restore_error:
                raise RuntimeError(
                    "baseline artifact write failed and exact artifact rollback "
                    f"also failed: {restore_error}"
                ) from error
            raise

    finalize_prepared_updates(decisions, artifact_writer=write_artifacts)
    if not written:
        raise RuntimeError("baseline finalizer did not invoke its artifact writer")
    return {
        "update_status": written["status"],
        "transaction_ids": written["transaction_ids"],
        "decision_count": written["decision_count"],
        "updated_count": written["updated_count"],
        "not_better_count": written["not_better_count"],
        "updates": written["updates"],
        "update_report": str(run_root / "baseline-updates.json"),
    }


def _snapshot_artifact_files(paths: list[Path]) -> dict[Path, bytes | None]:
    snapshots: dict[Path, bytes | None] = {}
    for path in paths:
        resolved = path.resolve()
        if resolved in snapshots:
            continue
        if path.is_symlink():
            raise ValueError(f"refusing baseline artifact symlink: {path}")
        snapshots[resolved] = resolved.read_bytes() if resolved.is_file() else None
    return snapshots


def _restore_artifact_files(snapshots: dict[Path, bytes | None]) -> None:
    failures: list[str] = []
    for path, value in reversed(list(snapshots.items())):
        try:
            if value is None:
                path.unlink(missing_ok=True)
            else:
                _atomic_bytes(path, value)
        except Exception as error:
            failures.append(f"{path}: {error}")
    if failures:
        raise RuntimeError("; ".join(failures))


def _commit_completed_baseline_updates(
    root: Path,
    run_root: Path,
    *,
    tests_run_root: Path,
    dry_run: bool,
) -> dict[str, Any]:
    """Commit only source-clean, finalized per-example baseline improvements.

    This is intentionally a commit-only resume action.  It never runs examples,
    never stages an unrelated path, and never pushes.
    """

    summary_path = run_root / "summary.json"
    update_path = run_root / "baseline-updates.json"
    if not summary_path.is_file() or not update_path.is_file():
        raise FileNotFoundError(
            "completed update artifacts are missing; run examples "
            "--update-baselines first"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    update_report = json.loads(update_path.read_text(encoding="utf-8"))
    if summary.get("command") != "examples" or summary.get("verdict") != "passed":
        raise ValueError("baseline commit requires a passed examples run")
    baseline = summary.get("baseline", {})
    if baseline.get("mode") != "update" or baseline.get("update_status") != "finalized":
        raise ValueError("examples run did not finalize update-mode baselines")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if head != baseline.get("git_sha"):
        raise ValueError("repository HEAD differs from the validated examples run")
    tests_gate = _validate_baseline_commit_tests(root, tests_run_root)

    improved = [
        item for item in update_report.get("updates", []) if item.get("updated") is True
    ]
    expected: dict[str, str] = {}
    for item in improved:
        for relative, expected_hash in _baseline_update_commit_paths(
            root, item
        ).items():
            if relative in expected and expected[relative] != expected_hash:
                raise ValueError(f"conflicting updates target one baseline: {relative}")
            expected[relative] = expected_hash

    changed = _git_changed_paths(root)
    if not expected:
        if changed:
            raise ValueError(
                "no baseline improved, but the worktree changed: "
                + ", ".join(sorted(changed))
            )
        return {
            "schema_version": "1.0",
            "run_id": summary["run_id"],
            "tests_run_id": tests_gate["run_id"],
            "tests_fingerprint": tests_gate["fingerprint"],
            "status": "no_improvement",
            "committed": False,
            "dry_run": dry_run,
            "paths": [],
            "pushed": False,
        }
    unexpected = sorted(set(changed) - set(expected))
    missing = sorted(set(expected) - set(changed))
    if unexpected or missing:
        raise ValueError(
            "worktree differs from finalized baseline allowlist: "
            f"unexpected={unexpected} missing={missing}"
        )
    cached = _git_cached_paths(root)
    if cached:
        raise ValueError(
            "refusing to include an existing staged change: "
            + ", ".join(sorted(cached))
        )
    for relative, expected_hash in sorted(expected.items()):
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"baseline is not a regular file: {relative}")
        if _file_hash(path) != expected_hash:
            raise ValueError(
                f"baseline content differs from finalized update: {relative}"
            )
        ignored = subprocess.run(
            ["git", "check-ignore", "--quiet", "--", relative],
            cwd=root,
            check=False,
        )
        if ignored.returncode == 0:
            raise ValueError(f"baseline is ignored instead of versioned: {relative}")
        if ignored.returncode not in {0, 1}:
            raise RuntimeError(f"could not inspect Git ignore state: {relative}")

    paths = sorted(expected)
    if dry_run:
        return {
            "schema_version": "1.0",
            "run_id": summary["run_id"],
            "tests_run_id": tests_gate["run_id"],
            "tests_fingerprint": tests_gate["fingerprint"],
            "status": "would_commit",
            "committed": False,
            "dry_run": True,
            "paths": paths,
            "pushed": False,
        }
    if not _truthy_environment("OMNI_CI_BASELINE_BOT"):
        raise ValueError("baseline commit requires OMNI_CI_BASELINE_BOT=true")
    if not any(
        _truthy_environment(name)
        for name in (
            "OMNI_CI_PROTECTED_BRANCH",
            "CI_COMMIT_REF_PROTECTED",
            "GITHUB_REF_PROTECTED",
        )
    ):
        raise ValueError("baseline commit requires an explicit protected-branch signal")

    subprocess.run(["git", "add", "--", *paths], cwd=root, check=True)
    staged = _git_cached_paths(root)
    if staged != set(paths):
        subprocess.run(
            ["git", "restore", "--staged", "--", *paths], cwd=root, check=False
        )
        raise ValueError(
            "staged baseline set differs from the exact allowlist: "
            f"staged={sorted(staged)} expected={paths}"
        )
    try:
        subprocess.run(
            ["git", "commit", "-m", "ci: update improved example baselines"],
            cwd=root,
            check=True,
        )
    except Exception:
        subprocess.run(
            ["git", "restore", "--staged", "--", *paths], cwd=root, check=False
        )
        raise
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    committed_paths = {
        item
        for item in subprocess.run(
            [
                "git",
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                "--root",
                commit,
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        if item
    }
    if committed_paths != set(paths):
        raise RuntimeError(
            "created baseline commit contains paths outside the exact allowlist; "
            "manual repository recovery is required: "
            f"committed={sorted(committed_paths)} expected={paths}"
        )
    return {
        "schema_version": "1.0",
        "run_id": summary["run_id"],
        "tests_run_id": tests_gate["run_id"],
        "tests_fingerprint": tests_gate["fingerprint"],
        "status": "committed",
        "committed": True,
        "commit": commit,
        "dry_run": False,
        "paths": paths,
        "pushed": False,
    }


def _validate_baseline_commit_tests(
    root: Path,
    tests_run_root: Path,
) -> dict[str, Any]:
    """Require a complete full-static run of the exact candidate worktree."""

    tests_run_root = tests_run_root.resolve()
    summary_path = tests_run_root / "summary.json"
    if not summary_path.is_file() or summary_path.is_symlink():
        raise FileNotFoundError(
            f"tests run summary is missing or unsafe: {summary_path}"
        )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"tests run summary is invalid: {error}") from error
    run_id = tests_run_root.name
    if (
        summary.get("command") != "tests"
        or summary.get("verdict") != "passed"
        or summary.get("run_id") != run_id
    ):
        raise ValueError(
            "baseline commit requires a passed tests artifact with matching run id"
        )
    if summary.get("stages") != [{"name": "static", "verdict": "passed"}]:
        raise ValueError("tests run did not contain exactly one passed static stage")

    static_path = tests_run_root / "static" / "stage" / "summary.json"
    if not _static_artifacts_complete(static_path):
        raise ValueError("tests static summary or per-file artifacts are incomplete")
    static_summary = json.loads(static_path.read_text(encoding="utf-8"))
    selected = static_summary.get("selected_file_count")
    discovered = static_summary.get("discovered_file_count")
    files = static_summary.get("files")
    collection = static_summary.get("collection")
    file_paths = [item.get("path") for item in files] if isinstance(files, list) else []
    if (
        not isinstance(selected, int)
        or isinstance(selected, bool)
        or not isinstance(discovered, int)
        or isinstance(discovered, bool)
        or selected <= 0
        or selected != discovered
    ):
        raise ValueError(
            "tests must select every discovered static file and discover at least one"
        )
    if (
        not isinstance(files, list)
        or len(files) != selected
        or any(item.get("passed") is not True for item in files)
        or any(not isinstance(path, str) or not path for path in file_paths)
        or len(set(file_paths)) != selected
    ):
        raise ValueError("tests static execution file set is incomplete")
    if (
        not isinstance(collection, list)
        or len(collection) != selected
        or any(item.get("passed") is not True for item in collection)
        or {item.get("path") for item in collection} != set(file_paths)
    ):
        raise ValueError("tests static collection file set is incomplete")
    if static_summary.get("excluded_files") != []:
        raise ValueError("tests run used an explicit partial static file selection")
    if summary.get("static") != static_summary:
        raise ValueError("tests pipeline summary does not match its static summary")

    config_value = summary.get("config")
    if not isinstance(config_value, str) or not config_value:
        raise ValueError("tests run does not identify its pipeline config")
    config_path = _resolve(root, config_value)
    if not config_path.is_file() or config_path.is_symlink():
        raise ValueError(f"tests pipeline config is missing or unsafe: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    recorded_fingerprint = summary.get("fingerprint")
    current_fingerprint = _pipeline_fingerprint(
        root, config_path, config, None, []
    )
    if (
        not isinstance(recorded_fingerprint, str)
        or recorded_fingerprint != current_fingerprint
    ):
        raise ValueError(
            "tests fingerprint is stale for the current config/baseline"
        )
    return {
        "run_id": run_id,
        "fingerprint": recorded_fingerprint,
        "static_file_count": selected,
        "config": str(config_path),
    }


def _is_versioned_example_baseline(relative: str) -> bool:
    parts = Path(relative).parts
    if (
        len(parts) < 6
        or parts[:2] != ("omni_flow", "examples")
        or parts[3:5] != ("ci", "baselines")
        or not parts[2]
    ):
        return False
    return bool(
        (len(parts) == 6 and parts[5] == "index.json")
        or (
            len(parts) == 8
            and parts[5] == "promoted"
            and parts[6] in {"performance", "accuracy"}
            and parts[7].endswith(".json")
            and parts[7] != ".json"
        )
    )


def _baseline_update_commit_paths(
    root: Path,
    item: dict[str, Any],
) -> dict[str, str]:
    """Validate an update item's two exact versioned path roles."""

    kind = item.get("kind")
    key = item.get("key")
    if kind not in {"performance", "accuracy"}:
        raise ValueError(f"baseline update has unsupported kind: {kind!r}")
    if (
        not isinstance(key, str)
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", key)
        or key in {".", ".."}
    ):
        raise ValueError(f"baseline update has unsafe key: {key!r}")

    baseline_root = _canonical_baseline_update_path(
        item.get("baseline_root"), field="baseline_root"
    )
    try:
        relative_root = baseline_root.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(
            f"baseline_root is outside the repository: {baseline_root}"
        ) from error
    root_parts = relative_root.parts
    if (
        len(root_parts) != 5
        or root_parts[:2] != ("omni_flow", "examples")
        or root_parts[3:] != ("ci", "baselines")
        or not root_parts[2]
    ):
        raise ValueError(
            "baseline_root is not exactly <repo>/omni_flow/examples/"
            f"<example>/ci/baselines: {baseline_root}"
        )

    payload = _canonical_baseline_update_path(item.get("baseline"), field="baseline")
    index = _canonical_baseline_update_path(item.get("index"), field="index")
    expected_payload = baseline_root / "promoted" / str(kind) / f"{key}.json"
    expected_index = baseline_root / "index.json"
    if payload != expected_payload:
        raise ValueError(
            "baseline payload path does not match baseline_root/kind/key: "
            f"{payload} != {expected_payload}"
        )
    if index != expected_index:
        raise ValueError(
            f"baseline index path is not canonical: {index} != {expected_index}"
        )

    result: dict[str, str] = {}
    for path, hash_field in (
        (payload, "baseline_after_sha256"),
        (index, "index_after_sha256"),
    ):
        expected_hash = item.get(hash_field)
        if (
            not isinstance(expected_hash, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash) is None
        ):
            raise ValueError(f"baseline update lacks a valid {hash_field}: {path}")
        relative = path.relative_to(root.resolve()).as_posix()
        if not _is_versioned_example_baseline(relative):
            raise ValueError(f"baseline update path is not allowlisted: {relative}")
        result[relative] = expected_hash.lower()
    return result


def _canonical_baseline_update_path(value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"baseline update requires {field}")
    path = Path(value)
    if not path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"baseline update {field} is not an absolute canonical path")
    absolute = path.absolute()
    resolved = path.resolve()
    if absolute != resolved:
        raise ValueError(f"baseline update {field} contains a symlink or alias: {path}")
    return resolved


def _git_changed_paths(root: Path) -> set[str]:
    result = subprocess.run(
        [
            "git",
            "status",
            "--porcelain=v1",
            "-z",
            "--no-renames",
            "--untracked-files=all",
        ],
        cwd=root,
        capture_output=True,
        check=True,
    )
    paths: set[str] = set()
    for entry in result.stdout.split(b"\0"):
        if not entry:
            continue
        if len(entry) < 4 or entry[2:3] != b" ":
            raise ValueError("could not parse Git worktree status")
        paths.add(entry[3:].decode("utf-8", errors="surrogateescape"))
    return paths


def _git_cached_paths(root: Path) -> set[str]:
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "-z", "--no-renames"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    return {
        item.decode("utf-8", errors="surrogateescape")
        for item in result.stdout.split(b"\0")
        if item
    }


def _truthy_environment(name: str) -> bool:
    return os.getenv(name, "").strip().casefold() in {"1", "true", "yes", "on"}


