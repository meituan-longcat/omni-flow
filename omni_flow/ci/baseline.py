"""Immutable baseline capture and fail-closed promotion helpers.

Authoritative baselines live below ``<example>/ci/baselines/promoted``.  Run
candidates and their decisions can use a separate artifact-owned ``audit_root``
so comparing a benchmark never dirties the source tree.  Updating is split into
prepare/finalize phases: every candidate is validated and compared first, then
the pipeline may atomically publish the prepared improvements after all stages
have passed.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .metrics import assess_baseline_improvement, validate_promotion_metrics


def accuracy_failure_reason(result: Mapping[str, Any]) -> str:
    """Describe a blocking comparison without mistaking absent evidence for a drop."""
    if result.get("missing_baseline"):
        return "accuracy comparison blocked: required baseline is missing"
    return "accuracy regression exceeded blocking threshold"


def baseline_key(dimensions: Mapping[str, Any]) -> str:
    """Return a stable, readable key without binding it to content hashes.

    Content fingerprints remain in ``dimensions`` as provenance, but changing a
    config, command, fixture, or shared CI helper must not make an otherwise
    compatible baseline disappear.  Suite and run identities keep independent
    workloads separated without requiring a fresh baseline after every edit.
    """
    prefix_parts = [
        str(dimensions.get("model", "model")),
        str(dimensions.get("platform", "platform")),
        str(dimensions.get("topology", "topology")),
    ]
    # Quick uses a deliberately smaller concurrency/media contract and must
    # never compare with or update the release baseline.  Keep the profile in
    # the filename rather than creating profile-named directories, so every
    # example retains one canonical baseline layout.  Release preserves the
    # established key for backward compatibility with checked-in baselines.
    if dimensions.get("workload_profile") == "quick":
        prefix_parts.append("quick")
    for name in ("kind", "suite"):
        value = dimensions.get(name)
        if value:
            prefix_parts.append(str(value))
    if dimensions.get("suite") == "mixed_batch" and dimensions.get("batch_scope"):
        prefix_parts.extend(dimensions["batch_scope"])
    elif dimensions.get("kind") != "accuracy":
        run_ids = dimensions.get("run_ids", ())
        if isinstance(run_ids, (list, tuple)):
            prefix_parts.extend(str(value) for value in run_ids if value)
    prefix = "--".join(_slug(part) for part in prefix_parts)
    if len((prefix + ".json").encode()) > 255:
        raise ValueError("baseline key exceeds the filesystem component limit")
    return prefix


def mixed_batch_scope(selected: Iterable[str], available: Iterable[str],
                      profile: Iterable[str] | None = None) -> list[str]:
    """Name a suite selection without content hashes or truncated identities."""
    selected_set = set(selected)
    available_set = set(available)
    if not selected_set or not selected_set <= available_set:
        raise ValueError("mixed batch must select known suites")
    if selected_set == available_set:
        return ["all_suites"]
    if profile is not None and selected_set == (set(profile) & available_set):
        return ["profile_suites"]
    return ["selected_suites", *sorted(selected_set)]


def validate_mixed_batch_contract(dimensions: Mapping[str, Any],
                                  baseline: Mapping[str, Any]) -> None:
    """Reject comparison/promotion across different named-batch contents."""
    if dimensions.get("suite") != "mixed_batch" or not dimensions.get("batch_scope"):
        return
    existing = baseline.get("dimensions", {})
    for name in ("batch_suites", "batch_workload", "batch_parallel_runs", "service_request_queue"):
        expected = dimensions.get(name)
        if not expected or existing.get(name) != expected:
            raise ValueError(f"mixed batch baseline {name} differs from current workload")


def validate_timing_contract(dimensions: Mapping[str, Any], baseline: Mapping[str, Any]) -> None:
    """Never compare an explicitly declared measurement with another boundary.

    Historical contracts with no timing identity keep their existing behavior.
    New clients use independent suite/run keys and retain their identity in the
    baseline as well, so a later boundary change cannot reuse that key silently.
    """
    expected = dimensions.get("timing_identity")
    existing = baseline.get("dimensions")
    observed = existing.get("timing_identity") if isinstance(existing, Mapping) else None
    if (expected is not None or observed is not None) and observed != expected:
        raise ValueError("baseline timing_identity differs from current measurement boundary")


def current_git_sha(root: str | Path = ".") -> str:
    for name in ("CI_COMMIT_SHA", "GITHUB_SHA", "OMNI_CI_GIT_SHA"):
        value = os.getenv(name)
        if value:
            return value
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha else "unknown"


class BaselineStore:
    """Capture candidates immutably; update authoritative data explicitly."""

    def __init__(
        self,
        root: str | Path,
        *,
        audit_root: str | Path | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.audit_root = (
            Path(audit_root).resolve() if audit_root is not None else self.root
        )

    def capture(
        self,
        *,
        kind: str,
        key: str,
        git_sha: str,
        metrics: Mapping[str, Any],
        dimensions: Mapping[str, Any],
        metadata: Mapping[str, Any],
        metric_policies: Mapping[str, Mapping[str, Any]] | None = None,
        candidate_id: str | None = None,
    ) -> Path:
        _validate_identity(kind, key)
        if not git_sha or git_sha == "unknown":
            raise ValueError("baseline capture requires an exact git SHA")
        payload = {
            "schema_version": "2.0",
            "kind": kind,
            "baseline_key": key,
            "git_sha": git_sha,
            "dimensions": dict(dimensions),
            "metadata": dict(metadata),
            "metrics": dict(metrics),
        }
        if metric_policies is not None:
            payload["metric_policies"] = {
                name: dict(policy) for name, policy in sorted(metric_policies.items())
            }
        suffix = f"--{_slug(candidate_id)}" if candidate_id else ""
        destination = (
            self.audit_root
            / "captures"
            / _slug(kind)
            / key
            / f"{_slug(git_sha)}{suffix}.json"
        )
        if destination.exists():
            existing = json.loads(destination.read_text(encoding="utf-8"))
            if existing != payload:
                raise FileExistsError(
                    f"immutable baseline capture already exists: {destination}"
                )
            return destination
        _atomic_json(destination, payload)
        return destination

    def promote(
        self,
        *,
        kind: str,
        key: str,
        git_sha: str,
        candidate_id: str | None = None,
    ) -> Path:
        suffix = f"--{_slug(candidate_id)}" if candidate_id else ""
        source = (
            self.audit_root
            / "captures"
            / _slug(kind)
            / key
            / f"{_slug(git_sha)}{suffix}.json"
        )
        if not source.is_file():
            raise FileNotFoundError(f"baseline capture not found: {source}")
        return self.promote_candidate(source, kind=kind, key=key, git_sha=git_sha)

    def promote_candidate(
        self,
        source: str | Path,
        *,
        kind: str,
        key: str,
        git_sha: str,
    ) -> Path:
        source = Path(source).resolve()
        _require_descendant(source, self.audit_root, "baseline candidate")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if (
            payload.get("kind") != kind
            or payload.get("baseline_key") != key
            or payload.get("git_sha") != git_sha
        ):
            raise ValueError("capture identity does not match promotion request")
        destination = self.promoted_path(kind=kind, key=key)
        index_path = self.root / "index.json"
        with _baseline_update_lock():
            if index_path.is_file():
                catalog = json.loads(index_path.read_text(encoding="utf-8"))
                _validate_catalog_consistency(self.root, catalog)
            else:
                promoted = self.root / "promoted"
                existing = list(promoted.rglob("*.json")) if promoted.is_dir() else []
                uncataloged = {path.resolve() for path in existing} - {destination}
                if uncataloged:
                    raise ValueError(
                        "cannot initialize baseline index while uncataloged promoted "
                        "files already exist"
                    )
                catalog = _empty_catalog([(destination, payload, _file_sha256(source))])
            updated_catalog = _catalog_with_updates(
                self.root,
                catalog,
                [(destination, payload, _file_sha256(source))],
            )
            previous_destination = (
                destination.read_bytes() if destination.is_file() else None
            )
            previous_index = index_path.read_bytes() if index_path.is_file() else None
            try:
                _atomic_copy(source, destination)
                _atomic_json(index_path, updated_catalog)
            except BaseException:
                if previous_destination is None:
                    destination.unlink(missing_ok=True)
                else:
                    _atomic_bytes(destination, previous_destination)
                if previous_index is None:
                    index_path.unlink(missing_ok=True)
                else:
                    _atomic_bytes(index_path, previous_index)
                raise
        audit = (
            self.audit_root
            / "promotions"
            / _slug(kind)
            / key
            / f"{_slug(git_sha)}--{_file_sha256(source)[:16]}.json"
        )
        _atomic_json(
            audit, {"source": str(source), "destination": str(destination), **payload}
        )
        return destination

    def prepare_update(
        self,
        *,
        kind: str,
        key: str,
        git_sha: str,
        metrics: Mapping[str, Any],
        dimensions: Mapping[str, Any],
        metadata: Mapping[str, Any],
        metric_policies: Mapping[str, Mapping[str, Any]],
        candidate_id: str,
    ) -> dict[str, Any]:
        """Capture and assess a candidate without mutating authoritative data."""

        destination = self.promoted_path(kind=kind, key=key)
        baseline_metrics = (
            json.loads(destination.read_text(encoding="utf-8")).get("metrics", {})
            if destination.is_file() else {}
        )
        # Optional metrics without observations cannot become promotion gates.
        # Keep an existing baseline's metrics so missing coverage still fails.
        policies = {
            name: dict(policy) for name, policy in sorted(metric_policies.items())
            if policy.get("required") is not False
            or name in metrics or name in baseline_metrics
        }
        validation = validate_promotion_metrics(dict(metrics), policies)
        if not validation["comparable"]:
            raise ValueError(
                "baseline update requires at least one blocking metric with "
                "direction lower or higher"
            )
        validate_mixed_batch_contract(dimensions, {"dimensions": dimensions})
        capture_id = f"{candidate_id}--{_json_sha256({'metrics': metrics})[:12]}"
        candidate = self.capture(
            kind=kind,
            key=key,
            git_sha=git_sha,
            metrics=metrics,
            dimensions=dimensions,
            metadata=metadata,
            metric_policies=policies,
            candidate_id=capture_id,
        )
        index_path = self.root / "index.json"
        baseline_before_sha256 = (
            _file_sha256(destination) if destination.is_file() else None
        )
        index_before_sha256 = _file_sha256(index_path) if index_path.is_file() else None
        if destination.is_file():
            validate_mixed_batch_contract(
                dimensions, json.loads(destination.read_text(encoding="utf-8"))
            )
            assessment = assess_baseline_improvement(
                dict(metrics),
                destination,
                expected_key=key,
                metric_policies=policies,
            )
            would_update = bool(assessment["better"])
            status = "prepared" if would_update else "not_better"
        else:
            assessment = {
                "baseline": str(destination),
                "baseline_key": key,
                "eligible": True,
                "better": True,
                "initial": True,
                "comparisons": {},
                "improved": [],
                "equal": [],
                "regressed": [],
            }
            would_update = True
            status = "prepared"
        decision: dict[str, Any] = {
            "schema_version": "1.0",
            "kind": kind,
            "key": key,
            "git_sha": git_sha,
            "status": status,
            "updated": False,
            "would_update": would_update,
            "candidate": str(candidate),
            "candidate_sha256": _file_sha256(candidate),
            "baseline": str(destination),
            "baseline_root": str(self.root),
            "audit_root": str(self.audit_root),
            "baseline_before_sha256": baseline_before_sha256,
            "index": str(index_path),
            "index_before_sha256": index_before_sha256,
            "assessment": assessment,
        }
        decision_digest = _json_sha256(decision)[:16]
        decision_path = (
            self.audit_root
            / "decisions"
            / _slug(kind)
            / key
            / f"{_slug(git_sha)}--{decision_digest}.json"
        )
        _write_immutable_json(decision_path, decision)
        decision["decision"] = str(decision_path)
        return decision

    def promoted_path(self, *, kind: str, key: str) -> Path:
        _validate_identity(kind, key)
        return self.root / "promoted" / _slug(kind) / f"{key}.json"


def finalize_prepared_updates(
    decision_paths: Iterable[str | Path],
    *,
    artifact_writer: Callable[[list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    """Publish prepared improvements after validating every decision first.

    Validation is intentionally completed for the whole batch before the first
    write.  The baseline hash recorded during prepare prevents a stale decision
    from overwriting a baseline changed by another run.
    """

    requested = tuple(decision_paths)
    with _baseline_update_lock():
        return _finalize_prepared_updates_locked(
            requested, artifact_writer=artifact_writer
        )


def _finalize_prepared_updates_locked(
    decision_paths: Iterable[str | Path],
    *,
    artifact_writer: Callable[[list[dict[str, Any]]], None] | None = None,
) -> list[dict[str, Any]]:
    prepared: list[tuple[Path, dict[str, Any], Path, dict[str, Any]]] = []
    results: list[dict[str, Any]] = []
    destinations: set[Path] = set()
    index_groups: dict[Path, dict[str, Any]] = {}
    transaction_inputs: list[dict[str, Any]] = []
    for requested in decision_paths:
        decision_path = Path(requested).resolve()
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        transaction_inputs.append(
            {
                "path": str(decision_path),
                "candidate_sha256": decision.get("candidate_sha256"),
                "baseline_before_sha256": decision.get("baseline_before_sha256"),
                "index_before_sha256": decision.get("index_before_sha256"),
                "would_update": decision.get("would_update"),
            }
        )
        result = {**decision, "decision": str(decision_path)}
        if not decision.get("would_update", False):
            result.update({"status": "not_better", "updated": False})
            results.append(result)
            continue
        if decision.get("status") != "prepared" or decision.get("updated") is not False:
            raise ValueError(f"baseline decision is not prepared: {decision_path}")
        candidate = Path(str(decision.get("candidate", ""))).resolve()
        destination = Path(str(decision.get("baseline", ""))).resolve()
        baseline_root = Path(str(decision.get("baseline_root", ""))).resolve()
        audit_root = Path(str(decision.get("audit_root", ""))).resolve()
        index_path = Path(str(decision.get("index", ""))).resolve()
        _validate_identity(str(decision.get("kind", "")), str(decision.get("key", "")))
        _require_descendant(decision_path, audit_root, "baseline decision")
        _require_descendant(candidate, audit_root, "baseline candidate")
        expected_destination = (
            baseline_root
            / "promoted"
            / _slug(str(decision["kind"]))
            / f"{decision['key']}.json"
        ).resolve()
        if destination != expected_destination:
            raise ValueError(
                f"baseline decision destination is not canonical: {destination}"
            )
        if index_path != (baseline_root / "index.json").resolve():
            raise ValueError(f"baseline index path is not canonical: {index_path}")
        if destination in destinations:
            raise ValueError(
                f"multiple prepared decisions target the same baseline: {destination}"
            )
        destinations.add(destination)
        if not candidate.is_file():
            raise FileNotFoundError(f"baseline candidate not found: {candidate}")
        if _file_sha256(candidate) != decision.get("candidate_sha256"):
            raise ValueError(f"baseline candidate changed after prepare: {candidate}")
        before = decision.get("baseline_before_sha256")
        if before is None:
            if destination.exists():
                raise ValueError(
                    f"baseline appeared after prepare; refusing overwrite: {destination}"
                )
        elif not destination.is_file() or _file_sha256(destination) != before:
            raise ValueError(
                f"baseline changed after prepare; refusing stale update: {destination}"
            )
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        if (
            payload.get("kind") != decision.get("kind")
            or payload.get("baseline_key") != decision.get("key")
            or payload.get("git_sha") != decision.get("git_sha")
        ):
            raise ValueError(f"candidate identity does not match decision: {candidate}")
        validate_promotion_metrics(
            payload.get("metrics", {}), payload.get("metric_policies", {})
        )
        prepared.append((decision_path, decision, destination, payload))

        index_before = decision.get("index_before_sha256")
        group = index_groups.setdefault(
            index_path,
            {
                "root": baseline_root,
                "before": index_before,
                "updates": [],
            },
        )
        if group["root"] != baseline_root or group["before"] != index_before:
            raise ValueError(
                f"prepared decisions disagree on baseline index state: {index_path}"
            )
        group["updates"].append((destination, payload, decision["candidate_sha256"]))

    index_payloads: dict[Path, dict[str, Any]] = {}
    for index_path, group in index_groups.items():
        before = group["before"]
        if before is None:
            if index_path.exists():
                raise ValueError(f"baseline index appeared after prepare: {index_path}")
            promoted_root = group["root"] / "promoted"
            batch_destinations = {
                destination.resolve() for destination, _, _ in group["updates"]
            }
            unexpected_promoted = (
                {
                    path.resolve()
                    for path in promoted_root.rglob("*.json")
                    if path.is_file()
                }
                - batch_destinations
                if promoted_root.is_dir()
                else set()
            )
            if unexpected_promoted:
                raise ValueError(
                    "cannot initialize baseline index while non-batch promoted "
                    "files exist: "
                    + ", ".join(str(path) for path in sorted(unexpected_promoted))
                )
            catalog = _empty_catalog(group["updates"])
        else:
            if not index_path.is_file() or _file_sha256(index_path) != before:
                raise ValueError(f"baseline index changed after prepare: {index_path}")
            catalog = json.loads(index_path.read_text(encoding="utf-8"))
            _validate_catalog_consistency(group["root"], catalog)
        index_payloads[index_path] = _catalog_with_updates(
            group["root"], catalog, group["updates"]
        )

    transaction_id = _json_sha256(
        {
            "decisions": transaction_inputs,
        }
    )
    finalized_results: list[dict[str, Any]] = [
        {**result, "transaction_id": transaction_id} for result in results
    ]
    finalization_payloads: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
    for decision_path, decision, destination, _ in prepared:
        status = (
            "initialized"
            if decision.get("baseline_before_sha256") is None
            else "updated"
        )
        index_path = Path(str(decision["index"]))
        finalized = {
            **decision,
            "transaction_id": transaction_id,
            "status": status,
            "updated": True,
            "would_update": True,
            "baseline_after_sha256": str(decision["candidate_sha256"]),
            "index_after_sha256": _json_file_sha256(index_payloads[index_path]),
            "decision": str(decision_path),
        }
        finalization = (
            decision_path.parents[3]
            / "finalizations"
            / _slug(str(decision["kind"]))
            / str(decision["key"])
            / decision_path.name
        )
        finalization_payloads.append((finalization, finalized, decision))

    # Save exact previous bytes for every authoritative, catalog, and audit
    # target.  The optional artifact writer executes inside this same rollback
    # domain, so an artifact failure cannot leave authoritative changes behind.
    previous: list[tuple[Path, bytes | None]] = []
    try:
        for _, _, destination, payload in prepared:
            previous.append(
                (
                    destination,
                    destination.read_bytes() if destination.is_file() else None,
                )
            )
            _atomic_json(destination, payload)
        for index_path, catalog in sorted(
            index_payloads.items(), key=lambda item: str(item[0])
        ):
            previous.append(
                (
                    index_path,
                    index_path.read_bytes() if index_path.is_file() else None,
                )
            )
            _atomic_json(index_path, catalog)
        for finalization, finalized, _ in finalization_payloads:
            previous.append(
                (
                    finalization,
                    finalization.read_bytes() if finalization.is_file() else None,
                )
            )
            _write_immutable_json(finalization, finalized)
            result = {
                **finalized,
                "finalization": str(finalization),
                "finalization_marker_sha256": _file_sha256(finalization),
            }
            finalized_results.append(result)
        if artifact_writer is not None:
            artifact_writer(json.loads(json.dumps(finalized_results)))
    except BaseException:
        for destination, value in reversed(previous):
            if value is None:
                destination.unlink(missing_ok=True)
            else:
                _atomic_bytes(destination, value)
        raise
    return finalized_results


def _empty_catalog(updates: list[tuple[Path, dict[str, Any], str]]) -> dict[str, Any]:
    if not updates:
        raise ValueError("cannot initialize an empty baseline catalog")
    destination, payload, _ = updates[0]
    baseline_root = destination.parents[2]
    model = payload.get("dimensions", {}).get("model")
    example = (
        baseline_root.parent.parent.name
        if baseline_root.name == "baselines" and baseline_root.parent.name == "ci"
        else str(model or baseline_root.name)
    )
    return {
        "schema_version": "1.0",
        "example": example,
        "active": [],
        "provisional": [],
        "planned": [],
    }


@contextmanager
def _baseline_update_lock():
    lock_root = (
        Path(tempfile.gettempdir()) / f"omni-flow-ci-baseline-locks-{os.getuid()}"
    )
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / "global.lock"
    with lock_path.open("a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def _validate_catalog_consistency(
    baseline_root: Path,
    catalog: dict[str, Any],
) -> None:
    if not isinstance(catalog, dict) or catalog.get("schema_version") != "1.0":
        raise ValueError(f"invalid baseline catalog: {baseline_root / 'index.json'}")
    active = catalog.get("active")
    if not isinstance(active, list):
        raise ValueError("baseline catalog active must be a list")
    for name in ("provisional", "planned"):
        if not isinstance(catalog.get(name), list):
            raise ValueError(f"baseline catalog {name} must be a list")
    active_paths: set[Path] = set()
    for entry in active:
        if not isinstance(entry, dict):
            raise ValueError("baseline catalog active entries must be objects")
        relative_value = entry.get("path")
        if not isinstance(relative_value, str) or not relative_value:
            raise ValueError("baseline catalog active path must be non-empty")
        relative = Path(relative_value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe baseline catalog active path: {relative_value!r}")
        path = (baseline_root / relative).resolve()
        _require_descendant(path, baseline_root, "active baseline")
        if path in active_paths:
            raise ValueError(
                f"duplicate baseline catalog active path: {relative_value}"
            )
        active_paths.add(path)
        if entry.get("kind") not in {"performance", "accuracy"}:
            raise ValueError("baseline catalog active kind is invalid")
        if not isinstance(entry.get("key"), str) or not entry["key"]:
            raise ValueError("baseline catalog active key must be non-empty")
        if not isinstance(entry.get("git_sha"), str) or not entry["git_sha"]:
            raise ValueError("baseline catalog active git_sha must be non-empty")
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or not re.fullmatch(
            r"[0-9a-f]{64}", expected_sha
        ):
            raise ValueError("baseline catalog active sha256 is invalid")
        if not path.is_file() or _file_sha256(path) != expected_sha:
            raise ValueError(f"baseline catalog active payload mismatch: {path}")
    promoted_root = baseline_root / "promoted"
    promoted_paths = (
        {path.resolve() for path in promoted_root.rglob("*.json") if path.is_file()}
        if promoted_root.is_dir()
        else set()
    )
    if promoted_paths != active_paths:
        raise ValueError(
            "baseline catalog active entries do not exactly match promoted files"
        )


def validate_baseline_catalog(
    baseline_root: str | Path,
    catalog: dict[str, Any],
) -> None:
    """Validate one authoritative per-example baseline catalog and payload set.

    Coverage reporting needs the same fail-closed catalog rules as promotion;
    keeping this thin public entry point avoids a second, weaker validator.
    """

    _validate_catalog_consistency(Path(baseline_root).resolve(), catalog)


def _catalog_with_updates(
    baseline_root: Path,
    catalog: dict[str, Any],
    updates: list[tuple[Path, dict[str, Any], str]],
) -> dict[str, Any]:
    result = json.loads(json.dumps(catalog))
    active = result.setdefault("active", [])
    for destination, payload, sha256 in updates:
        relative = destination.relative_to(baseline_root).as_posix()
        kind = str(payload["kind"])
        key = str(payload["baseline_key"])
        active[:] = [
            entry
            for entry in active
            if not (
                isinstance(entry, dict)
                and (
                    (entry.get("kind"), entry.get("key")) == (kind, key)
                    or entry.get("path") == relative
                )
            )
        ]
        active.append(
            {
                "path": relative,
                "kind": kind,
                "key": key,
                "git_sha": str(payload["git_sha"]),
                "sha256": sha256,
            }
        )
    active.sort(key=lambda entry: (entry["kind"], entry["key"], entry["path"]))
    return result


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _write_immutable_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != value:
            raise FileExistsError(f"immutable baseline audit already exists: {path}")
        return
    _atomic_json(path, value)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(value: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _json_file_sha256(value: Mapping[str, Any]) -> str:
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_descendant(path: Path, root: Path, label: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{label} resolves outside its audit root: {path}") from error


def _validate_identity(kind: str, key: str) -> None:
    if _slug(kind) != kind:
        raise ValueError(f"invalid baseline kind: {kind!r}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
        raise ValueError(f"invalid baseline key: {key!r}")


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", value)[:160] or "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m omni_flow.ci.baseline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    promote = subparsers.add_parser("promote")
    promote.add_argument("--root", required=True)
    promote.add_argument("--kind", required=True)
    promote.add_argument("--key", required=True)
    promote.add_argument("--git-sha", required=True)
    args = parser.parse_args(argv)
    if args.command == "promote":
        path = BaselineStore(args.root).promote(
            kind=args.kind, key=args.key, git_sha=args.git_sha
        )
        print(path)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
