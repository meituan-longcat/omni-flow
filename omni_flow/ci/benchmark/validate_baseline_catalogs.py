#!/usr/bin/env python3
"""Validate the small, versioned baseline catalogs beside example manifests.

The catalogs contain provenance references, not copied benchmark results. In a
normal source checkout the referenced ``artifacts/`` tree may be absent, so the
default mode validates every artifact that is available and reports missing
ones. Use ``--require-artifacts`` on the machine holding the bootstrap runs to
make absence an error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

import yaml


PROVENANCE_ROLES = {"summary", "aggregate", "evaluation"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative(value: object, *, label: str, errors: list[str]) -> Path | None:
    if not isinstance(value, str) or not value:
        errors.append(f"{label}: expected a non-empty relative POSIX path")
        return None
    pure = PurePosixPath(value)
    if pure.is_absolute() or ".." in pure.parts or pure.as_posix() != value:
        errors.append(f"{label}: unsafe or non-canonical relative path: {value!r}")
        return None
    return Path(*pure.parts)


def validate_catalogs(
    repo_root: str | Path,
    *,
    require_artifacts: bool = False,
) -> dict[str, Any]:
    """Return a validation report for every ``examples/*/ci/baselines`` index."""

    root = Path(repo_root).resolve()
    examples_root = root / "omni_flow" / "examples"
    errors: list[str] = []
    checked_artifacts = 0
    missing_artifacts = 0
    active_count = 0
    provisional_count = 0
    planned_count = 0

    # The examples tree is the registry.  Keeping a second model allow-list in
    # this validator would make a newly added example invisible until central
    # CI code was edited, which is exactly what recursive discovery avoids.
    discovered_manifests = {
        path.resolve() for path in examples_root.rglob("ci.yaml") if path.is_file()
    }
    noncanonical = sorted(
        path for path in discovered_manifests if path.parent.name != "ci"
    )
    for path in noncanonical:
        errors.append(
            "example CI manifest is outside the canonical <example>/ci/ci.yaml "
            f"layout: {path.relative_to(root).as_posix()}"
        )
    manifests = discovered_manifests - set(noncanonical)
    if not manifests:
        errors.append("no example ci/ci.yaml manifests were discovered")

    expected_indexes = {
        (manifest.parent / "baselines" / "index.json").resolve(): manifest
        for manifest in manifests
    }
    # A functional-only manifest has no comparable accuracy/performance
    # result. Do not require it to invent a baseline or future provenance.
    functional_only = set()
    for manifest_path in manifests:
        try:
            document = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
            runs = [run for suite in document.get("suites", []) for run in suite.get("runs", [])]
            if runs and all(run.get("case_type") == "functional" and not run.get("performance") for run in runs):
                functional_only.add((manifest_path.parent / "baselines" / "index.json").resolve())
        except (OSError, AttributeError, TypeError, yaml.YAMLError):
            pass  # Invalid manifests do not qualify for this exemption.
    indexes = {
        path.resolve()
        for path in examples_root.rglob("ci/baselines/index.json")
        if path.is_file()
    }
    exempt_indexes = functional_only - indexes
    if indexes != set(expected_indexes) - exempt_indexes:
        errors.append(
            "baseline indexes differ from recursively discovered manifests: "
            "missing={} unexpected={}".format(
                sorted(
                    path.relative_to(root).as_posix()
                    for path in set(expected_indexes) - indexes - exempt_indexes
                ),
                sorted(
                    path.relative_to(root).as_posix()
                    for path in indexes - set(expected_indexes)
                ),
            )
        )

    for index_path in sorted(indexes & set(expected_indexes)):
        manifest_path = expected_indexes[index_path]
        example = manifest_path.parent.parent.name
        label = index_path.relative_to(root).as_posix()
        try:
            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
            model_name = manifest.get("name") if isinstance(manifest, dict) else None
            if not isinstance(model_name, str) or not model_name:
                raise ValueError("manifest name must be non-empty")
        except (OSError, ValueError, yaml.YAMLError) as error:
            errors.append(f"{label}: cannot resolve manifest model name: {error}")
            continue
        try:
            catalog = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"{label}: cannot read valid JSON: {error}")
            continue
        if catalog.get("schema_version") != "1.0":
            errors.append(f"{label}: schema_version must be '1.0'")
        if catalog.get("example") != example:
            errors.append(f"{label}: example must be {example!r}")

        active = catalog.get("active")
        provisional = catalog.get("provisional")
        planned = catalog.get("planned")
        if not isinstance(active, list):
            errors.append(f"{label}: active must be a list")
            active = []
        if not isinstance(provisional, list):
            errors.append(f"{label}: provisional must be a list")
            provisional = []
        if not isinstance(planned, list):
            errors.append(f"{label}: planned must be a list")
            planned = []

        # A tracked promoted payload must always have an active catalog entry.
        promoted_dir = index_path.parent / "promoted"
        promoted_files = (
            sorted(path for path in promoted_dir.rglob("*") if path.is_file())
            if promoted_dir.is_dir()
            else []
        )
        active_paths: set[Path] = set()
        for position, entry in enumerate(active):
            entry_label = f"{label}:active[{position}]"
            if not isinstance(entry, dict):
                errors.append(f"{entry_label}: entry must be an object")
                continue
            kind = entry.get("kind")
            key = entry.get("key")
            git_sha = entry.get("git_sha")
            expected_sha = entry.get("sha256")
            if kind not in {"accuracy", "performance"}:
                errors.append(f"{entry_label}: invalid kind")
            if not isinstance(key, str) or not key:
                errors.append(f"{entry_label}: key must be non-empty")
            if not isinstance(git_sha, str) or not git_sha:
                errors.append(f"{entry_label}: git_sha must be non-empty")
            if (
                not isinstance(expected_sha, str)
                or len(expected_sha) != 64
                or any(char not in "0123456789abcdef" for char in expected_sha)
            ):
                errors.append(f"{entry_label}: invalid sha256")
            relative = _safe_relative(
                entry.get("path"), label=f"{entry_label}.path", errors=errors
            )
            if relative is not None:
                unresolved_active_path = (index_path.parent / relative).absolute()
                active_path = unresolved_active_path.resolve()
                try:
                    active_path.relative_to(index_path.parent.resolve())
                except ValueError:
                    errors.append(f"{entry_label}: path resolves outside baseline root")
                if unresolved_active_path != active_path:
                    errors.append(f"{entry_label}: path contains a symlink or alias")
                if active_path in active_paths:
                    errors.append(f"{entry_label}: duplicate active path")
                active_paths.add(active_path)
                if (
                    kind in {"accuracy", "performance"}
                    and isinstance(key, str)
                    and relative != Path("promoted") / str(kind) / f"{key}.json"
                ):
                    errors.append(
                        f"{entry_label}: path does not match kind/key: {relative}"
                    )
                if active_path.is_file() and isinstance(expected_sha, str):
                    actual_sha = _sha256(active_path)
                    if actual_sha != expected_sha:
                        errors.append(
                            f"{entry_label}: sha256 mismatch: "
                            f"expected={expected_sha}, actual={actual_sha}"
                        )
        if {path.resolve() for path in promoted_files} != active_paths:
            errors.append(
                f"{label}: promoted files and active entries differ; "
                f"files={[p.relative_to(index_path.parent).as_posix() for p in promoted_files]}, "
                f"active={[str(p) for p in sorted(active_paths)]}"
            )

        provisional_count += len(provisional)
        planned_count += len(planned)
        active_count += len(active)
        if not (active or provisional or planned):
            errors.append(
                f"{label}: catalog must contain at least one active, provisional, "
                "or planned entry"
            )

        for position, entry in enumerate(provisional):
            entry_label = f"{label}:provisional[{position}]"
            if not isinstance(entry, dict):
                errors.append(f"{entry_label}: entry must be an object")
                continue
            if entry.get("kind") not in {"accuracy", "performance"}:
                errors.append(f"{entry_label}: invalid kind")
            for field in ("run_id", "suite", "source_git_sha"):
                if not isinstance(entry.get(field), str) or not entry[field]:
                    errors.append(f"{entry_label}: {field} must be non-empty")
            reason = entry.get("dirty_or_unverified_source")
            if (
                not isinstance(reason, dict)
                or not reason.get("code")
                or not reason.get("detail")
            ):
                errors.append(
                    f"{entry_label}: dirty_or_unverified_source needs code and detail"
                )

            artifact_root_rel = _safe_relative(
                entry.get("artifact_root"),
                label=f"{entry_label}.artifact_root",
                errors=errors,
            )
            files = entry.get("files")
            if not isinstance(files, dict) or set(files) != PROVENANCE_ROLES:
                errors.append(
                    f"{entry_label}: files must contain exactly "
                    f"{sorted(PROVENANCE_ROLES)}"
                )
                continue
            if artifact_root_rel is None:
                continue
            expected_root = Path("artifacts") / "ci" / str(entry.get("run_id", ""))
            if artifact_root_rel != expected_root:
                errors.append(
                    f"{entry_label}: artifact_root must be {expected_root.as_posix()!r}"
                )
            artifact_root = root / artifact_root_rel

            for role in sorted(PROVENANCE_ROLES):
                file_entry = files[role]
                role_label = f"{entry_label}.files.{role}"
                if not isinstance(file_entry, dict):
                    errors.append(f"{role_label}: entry must be an object")
                    continue
                relative = _safe_relative(
                    file_entry.get("path"), label=f"{role_label}.path", errors=errors
                )
                expected_sha = file_entry.get("sha256")
                if (
                    not isinstance(expected_sha, str)
                    or len(expected_sha) != 64
                    or any(char not in "0123456789abcdef" for char in expected_sha)
                ):
                    errors.append(f"{role_label}: invalid sha256")
                    continue
                if relative is None:
                    continue
                artifact_path = artifact_root / relative
                if not artifact_path.is_file():
                    missing_artifacts += 1
                    if require_artifacts:
                        errors.append(
                            f"{role_label}: artifact is missing: {artifact_path}"
                        )
                    continue
                checked_artifacts += 1
                actual_sha = _sha256(artifact_path)
                if actual_sha != expected_sha:
                    errors.append(
                        f"{role_label}: sha256 mismatch: "
                        f"expected={expected_sha}, actual={actual_sha}"
                    )

            summary_path = artifact_root / "summary.json"
            if summary_path.is_file():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    errors.append(f"{entry_label}: invalid summary.json: {error}")
                else:
                    if summary.get("run_id") != entry.get("run_id"):
                        errors.append(f"{entry_label}: summary run_id differs")
                    source_sha = summary.get("git_sha")
                    baseline = summary.get("baseline")
                    capture_sha = (
                        baseline.get("git_sha")
                        if isinstance(baseline, dict) else None
                    )
                    if source_sha and capture_sha and source_sha != capture_sha:
                        errors.append(f"{entry_label}: summary source SHAs conflict")
                    if (source_sha or capture_sha) != entry.get("source_git_sha"):
                        errors.append(f"{entry_label}: summary git_sha differs")
                    selected_suites = summary.get("selected_suites")
                    if selected_suites is None and summary.get("command") == "examples":
                        # Top-level examples runs wrap one or more model-runner
                        # summaries.  Their selected suites are recorded in
                        # the model stage list instead of the legacy
                        # selected_suites field.
                        selected_suites = [
                            model.get("suite")
                            for model in summary.get("models", [])
                            if isinstance(model, dict)
                            and model.get("name") == model_name
                            and model.get("suite")
                        ]
                    if entry.get("suite") not in (selected_suites or []):
                        errors.append(
                            f"{entry_label}: suite not selected by source run"
                        )

        for position, entry in enumerate(planned):
            entry_label = f"{label}:planned[{position}]"
            if not isinstance(entry, dict):
                errors.append(f"{entry_label}: entry must be an object")
                continue
            if entry.get("kind") not in {"accuracy", "performance"}:
                errors.append(f"{entry_label}: invalid kind")
            if not entry.get("suite") or not entry.get("reason"):
                errors.append(f"{entry_label}: suite and reason are required")
            forbidden = {"artifact_root", "run_id", "files", "source_git_sha"} & set(
                entry
            )
            if forbidden:
                errors.append(
                    f"{entry_label}: planned entry must not claim provenance: "
                    f"{sorted(forbidden)}"
                )

    return {
        "schema_version": "1.0",
        "functional_only_without_catalog_count": len(exempt_indexes),
        "ok": not errors,
        "catalog_count": len(indexes),
        "manifest_count": len(manifests),
        "active_count": active_count,
        "provisional_count": provisional_count,
        "planned_count": planned_count,
        "checked_artifact_files": checked_artifacts,
        "missing_artifact_files": missing_artifacts,
        "require_artifacts": require_artifacts,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    parser.add_argument("--require-artifacts", action="store_true")
    args = parser.parse_args(argv)
    report = validate_catalogs(
        args.repo_root,
        require_artifacts=args.require_artifacts,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
