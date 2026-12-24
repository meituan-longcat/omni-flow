"""Validation and media-batch helpers for structured external benchmark client reports."""
from __future__ import annotations

import json
import math
import hashlib
import os
from pathlib import Path
from typing import Any, Mapping


def _streaming_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _command_stress_report(case_dir: Path) -> tuple[Path, dict] | None:
    """Return the unique structured external-client report owned by a case."""

    resolved_case = case_dir.resolve()
    fixed_candidates = (
        case_dir / "outputs/performance.json",
        case_dir / "metrics/performance-source.json",
        case_dir / "metrics/benchmark.json",
    )
    candidates = list(fixed_candidates)
    outputs = case_dir / "outputs"
    if outputs.is_dir():
        candidates.extend(sorted(outputs.glob("*.json")))
    sources: list[tuple[Path, dict]] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate.is_symlink():
            raise ValueError(
                f"structured command report must not be a symlink: {candidate}"
            )
        source = candidate.resolve()
        try:
            source.relative_to(resolved_case)
        except ValueError as error:
            raise ValueError(
                f"structured command report escapes its case: {source}"
            ) from error
        if source in seen or not source.is_file():
            continue
        seen.add(source)
        try:
            report = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"structured command report is unreadable: {source}"
            ) from error
        if (
            isinstance(report, dict)
            and report.get("tool")
            in {"omni_flow_command_stress", "omni_flow_tts_benchmark", "omni_flow_native_benchmark"}
        ):
            sources.append((source, report))
    if not sources:
        return None
    if any(report != sources[0][1] for _, report in sources[1:]):
        raise ValueError(
            "conflicting command-stress reports found for one case: "
            + ", ".join(str(path) for path, _ in sources)
        )
    return sources[0]


def _command_stress_media_request_count(case_dir: Path) -> int | None:
    """Return the closed command-stress measurement cardinality for a case.

    Output cardinality in the manifest is a per-request API contract.  The
    command-stress driver stores every measured request below one case, so its
    structured report is the only authority allowed to scale that contract.
    The stress driver is used by both accuracy and performance cases. Other
    clients retain the historical single-response behavior.
    """

    located = _command_stress_report(case_dir)
    if located is None:
        return None
    return _validate_measured_client_report(located[1])


def _validate_measured_client_report(report: Mapping[str, Any]) -> int:
    """Validate closed batch/lifecycle evidence independently of its file path."""

    requests = report.get("requests")
    policy = report.get("measurement_policy")
    valid = (
        type(requests) is int
        and requests > 0
        and report.get("passed") is True
        and report.get("count") == requests
        and report.get("success_count") == requests
        and report.get("measured_failure_count") == 0
        and isinstance(policy, dict)
        and policy.get("warmup_excluded_from_samples") is True
        and policy.get("warmup_excluded_from_wall_time") is True
        and policy.get("measured_request_count") == requests
    )
    if not valid:
        raise ValueError(
            "command-stress media cardinality requires a complete, successful "
            "measured-request report"
        )
    if report.get("client_contract") == "native-external-batch-v1":
        results = report.get("results")
        warmups = report.get("warmup_results")
        warmup_count = report.get("warmup")
        if not (
            type(report.get("contract_version")) is int and report["contract_version"] == 2
            and isinstance(report.get("timing_identity"), str)
            and bool(report["timing_identity"])
            and report.get("lifecycle_errors") == []
            and isinstance(report.get("termination"), dict)
            and report["termination"].get("requested") is False
            and isinstance(results, list)
            and len(results) == requests
            and all(isinstance(item, dict) and item.get("phase") == "measured"
                    and item.get("ok") is True and type(item.get("request_id")) is int for item in results)
            and sorted(item["request_id"] for item in results) == list(range(requests))
            and type(warmup_count) is int and warmup_count >= 0
            and report.get("warmup_success_count") == warmup_count
            and report.get("warmup_failure_count") == 0
            and isinstance(warmups, list) and len(warmups) == warmup_count
            and all(isinstance(item, dict) and item.get("phase") == "warmup"
                    and item.get("ok") is True and type(item.get("request_id")) is int for item in warmups)
            and sorted(item["request_id"] for item in warmups) == list(range(warmup_count))
        ):
            raise ValueError("native client report requires complete measured results and successful physical cleanup")
    if report.get("client_contract") == "native-external-batch-v1":
        if report.get("timing_identity") != "rust-client-send-to-drain-v1":
            raise ValueError("native client timing identity differs from the shared measurement contract")
        window = report.get("measured_window_ns") or {}
        start, end = window.get("started"), window.get("drained")
        if type(start) is not int or type(end) is not int or end < start:
            raise ValueError("native client has no valid measured clock window")
        expected_wall = (end-start)/1e9
        if report.get("wall_time_s") != expected_wall or report.get("not_started_request_count") != 0:
            raise ValueError("native client measured wall time/count differs from native arrival clocks")
        if report.get("clock") != "CLOCK_MONOTONIC/client-host/ns":
            raise ValueError("native client clock domain is invalid")
        for item in report["results"] + report["warmup_results"]:
            arrival = item.get("arrival") or {}
            stamps = [arrival.get(key) for key in ("start_ns", "terminal_ns", "drained_ns")]
            if arrival.get("headers_ns") is not None:
                stamps.insert(1, arrival["headers_ns"])
            elif report.get("transport_protocol") not in {"json-websocket-v1", "triton-bidirectional-script-v1"}:
                raise ValueError("native HTTP request has no response-header clock")
            if not all(type(value) is int for value in stamps) or stamps != sorted(stamps):
                raise ValueError("native client request clock/fence order is invalid")
            if item.get("duration_ms") != (stamps[-1]-stamps[0])/1e6:
                raise ValueError("native client request duration differs from its Rust send-to-drain clocks")
            e2e=(item.get("metrics") or {}).get("e2e_ms")
            if e2e is not None and e2e != item["duration_ms"]:
                raise ValueError("native E2E differs from the shared send-to-drain window")
            if item["phase"] == "warmup" and stamps[-1] > start:
                raise ValueError("warmup overlaps the measured batch")
            if item["phase"] == "measured" and (stamps[0] < start or stamps[-1] > end):
                raise ValueError("request clocks escape the measured batch")
    return requests


def _measured_media_request_count(case_dir: Path) -> int:
    """Compatibility wrapper for aggregate media-cardinality calculation."""

    stress_count = _command_stress_media_request_count(case_dir)
    if stress_count is not None:
        return stress_count
    generated_batch = _generated_media_batch(case_dir)
    return generated_batch[0] if generated_batch is not None else 1


def _generated_media_batch(
    case_dir: Path,
) -> tuple[int, list[Path], dict[Path, dict[str, Any]]] | None:
    """Return measured outputs from a structured generation benchmark.

    Dataset benchmarks retain one client copy and one service-owned source for
    every response, plus warmup media. Their generated-samples manifest is the
    authority for the measured set; filesystem discovery alone would count all
    of those files as independent API outputs.
    """

    resolved_case = case_dir.resolve()
    outputs = case_dir / "outputs"
    if not outputs.is_dir():
        return None
    candidates: list[tuple[Path, dict]] = []
    summary_paths: list[Path] = []
    if (outputs / ".native-plan-owner").is_file():
        direct_summary = outputs / "summary.json"
        if direct_summary.is_file():
            summary_paths.append(direct_summary)
    else:
        for dirpath, dirnames, filenames in os.walk(outputs):
            current = Path(dirpath)
            if "summary.json" in filenames:
                summary_paths.append(current / "summary.json")
            kept: list[str] = []
            for name in sorted(dirnames):
                child = current / name
                if child.is_symlink():
                    continue
                if (child / ".native-plan-owner").is_file():
                    child_summary = child / "summary.json"
                    if child_summary.is_file():
                        summary_paths.append(child_summary)
                    continue
                kept.append(name)
            dirnames[:] = kept
    for path in sorted(summary_paths, key=lambda item: item.as_posix()):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"structured generation summary is unreadable: {path}"
            ) from error
        if not isinstance(payload, dict):
            continue
        if isinstance(payload.get("measurement_policy"), dict) and isinstance(
            payload.get("generated_samples"), str
        ):
            candidates.append((path, payload))
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ValueError(
            "multiple structured generation summaries found for one case: "
            + ", ".join(str(path) for path, _ in candidates)
        )

    summary_path, summary = candidates[0]
    policy = summary["measurement_policy"]
    count = policy.get("measured_request_count")
    valid = (
        type(count) is int
        and count > 0
        and policy.get("warmup_excluded_from_samples") is True
        and policy.get("warmup_excluded_from_wall_time") is True
        and summary.get("measured_request_count") == count
        and summary.get("sample_count") == count
        and summary.get("success_count") == count
        and summary.get("failure_count") == 0
    )
    if not valid:
        raise ValueError(
            "generated-media cardinality requires a complete, successful "
            f"measured benchmark summary: {summary_path}"
        )

    manifest_path = Path(summary["generated_samples"])
    if not manifest_path.is_absolute():
        manifest_path = summary_path.parent / manifest_path
    manifest_path = manifest_path.resolve(strict=True)
    try:
        manifest_path.relative_to(resolved_case)
    except ValueError as error:
        raise ValueError(
            f"generated-samples manifest escapes its case: {manifest_path}"
        ) from error
    if manifest_path.is_symlink():
        raise ValueError(
            f"generated-samples manifest must not be a symlink: {manifest_path}"
        )

    rows: list[dict] = []
    for line_number, line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid generated-samples JSONL at {manifest_path}:{line_number}"
            ) from error
        if not isinstance(row, dict):
            raise ValueError(
                f"generated-samples row is not an object at {manifest_path}:{line_number}"
            )
        rows.append(row)
    if len(rows) != count:
        raise ValueError(
            "generated-samples row count differs from measured_request_count: "
            f"expected {count}, observed {len(rows)}"
        )

    selected: list[Path] = []
    metadata_by_path: dict[Path, dict[str, Any]] = {}
    identities: set[str] = set()
    for row in rows:
        identity = str(row.get("sample_id") or "").strip()
        raw_path = row.get("path")
        if not identity or identity in identities or not isinstance(raw_path, str):
            raise ValueError(
                "generated-samples rows require unique sample_id and string path"
            )
        media_path = Path(raw_path)
        if not media_path.is_absolute():
            media_path = manifest_path.parent / media_path
        media_path = media_path.resolve(strict=True)
        try:
            media_path.relative_to(resolved_case)
        except ValueError as error:
            raise ValueError(
                f"generated sample escapes its case: {media_path}"
            ) from error
        if media_path.is_symlink() or not media_path.is_file():
            raise ValueError(f"generated sample is not a regular file: {media_path}")
        identities.add(identity)
        selected.append(media_path)
        metadata = dict(row)
        conditioning_media = []
        raw_inputs = row.get("input_paths", [])
        if not isinstance(raw_inputs, list) or any(
            not isinstance(item, str) for item in raw_inputs
        ):
            raise ValueError("generated-samples input_paths must be a string list")
        for raw_input in raw_inputs:
            input_path = Path(raw_input)
            if input_path.is_absolute():
                raise ValueError(
                    f"generated sample conditioning media must be relative: {raw_input}"
                )
            resolved_input = (manifest_path.parent / input_path).resolve(strict=True)
            try:
                resolved_input.relative_to(resolved_case)
            except ValueError as error:
                raise ValueError(
                    "generated sample conditioning media escapes its case: "
                    f"{resolved_input}"
                ) from error
            if resolved_input.is_symlink() or not resolved_input.is_file():
                raise ValueError(
                    "generated sample conditioning media is not a regular file: "
                    f"{resolved_input}"
                )
            conditioning_media.append(
                {
                    "path": resolved_input.relative_to(resolved_case).as_posix(),
                    "sha256": _streaming_file_sha256(resolved_input),
                    "size_bytes": resolved_input.stat().st_size,
                }
            )
        metadata["conditioning_media"] = conditioning_media
        metadata_by_path[media_path] = metadata
    if len(set(selected)) != count:
        raise ValueError("generated-samples paths must be unique")
    return count, selected, metadata_by_path


def _select_generated_batch_media_sources(
    case_dir: Path, media_sources: list[Path]
) -> list[Path] | None:
    """Select only measured benchmark outputs from the command media delta."""

    batch = _generated_media_batch(case_dir)
    if batch is None:
        return None
    _, expected, _ = batch
    changed = {Path(path).resolve(): Path(path) for path in media_sources}
    missing = [path for path in expected if path.resolve() not in changed]
    if missing:
        raise ValueError(
            "generated benchmark manifest references media outside the command "
            "delta: " + ", ".join(str(path) for path in missing)
        )
    return [changed[path.resolve()] for path in expected]


def _attach_generated_sample_metadata(
    case_dir: Path,
    run_root: Path,
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach dataset prompt/reference/edit inputs to canonical media records."""

    batch = _generated_media_batch(case_dir)
    if batch is None:
        enriched = []
        for record in records:
            source = (run_root / str(record.get("source_path", ""))).resolve()
            if not source.is_relative_to(case_dir.resolve()):
                enriched.append(record)
                continue
            declaration = source.parent / "conditioning.txt"
            if declaration.is_symlink():
                raise ValueError("conditioning declaration must not be a symlink")
            if not declaration.exists():
                enriched.append(record)
                continue
            relative = Path(declaration.read_text(encoding="utf-8").strip())
            if relative.is_absolute() or ".." in relative.parts or relative == Path("."):
                raise ValueError("conditioning input must be request-relative")
            candidate = source.parent / relative
            if candidate.is_symlink():
                raise ValueError("conditioning input must not be a symlink")
            conditioning = candidate.resolve(strict=True)
            conditioning.relative_to(source.parent)
            if not conditioning.is_file():
                raise ValueError("conditioning input must be a regular file")
            enriched.append(
                {
                    **record,
                    "conditioning_media": [{
                        "path": conditioning.relative_to(case_dir.resolve()).as_posix(),
                        "sha256": _streaming_file_sha256(conditioning),
                        "size_bytes": conditioning.stat().st_size,
                    }],
                }
            )
        return enriched
    _, _, metadata_by_path = batch
    enriched = []
    for record in records:
        source = (run_root / str(record.get("source_path", ""))).resolve()
        metadata = metadata_by_path.get(source)
        if metadata is None:
            raise ValueError(
                "canonical generated media has no structured sample metadata: "
                f"{source}"
            )
        prompt = metadata.get("prompt")
        reference = metadata.get("reference")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("generated sample prompt must be a nonempty string")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("generated sample reference must be a nonempty string")
        enriched.append(
            {
                **record,
                "prompt": prompt,
                "reference": reference,
                **{key: metadata[key] for key in ("sample_id", "language") if key in metadata},
                "conditioning_media": metadata["conditioning_media"],
            }
        )
    return enriched


def _command_stress_action_values(case_dir: Path) -> list[Mapping[str, Any]]:
    """Load one validated action payload for every measured stress request."""

    located = _command_stress_report(case_dir)
    if located is None:
        return []
    request_count = _command_stress_media_request_count(case_dir)
    assert request_count is not None
    report = located[1]
    results = sorted(
        report.get("results") or [], key=lambda item: int(item.get("request_id", -1))
    )
    if len(results) != request_count or [
        int(item.get("request_id", -1)) for item in results
    ] != list(range(request_count)):
        raise ValueError(
            "command-stress action extraction requires dense measured request IDs"
        )
    resolved_case = case_dir.resolve()
    values = []
    for result in results:
        request_dir = Path(str(result.get("request_dir", ""))).resolve(strict=True)
        request_dir.relative_to(resolved_case)
        source = request_dir / "actions.json"
        if source.is_symlink():
            raise ValueError(f"command action payload must not be a symlink: {source}")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"command action payload is not an object: {source}")
        values.append(payload)
    return values




def _nested_value(value, path: str):
    current = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"performance field not found: {path}")
        current = current[part]
    return current


def _validate_warmup_result(value: dict, spec) -> dict[str, Any]:
    """Fail closed unless warmup ran, succeeded, and was excluded from data."""

    success = _nested_value(value, spec.success_path)
    failures = _nested_value(value, spec.failure_path)
    excluded = _nested_value(value, spec.excluded_path)
    for label, selected in (("success", success), ("failure", failures)):
        if isinstance(selected, bool) or not isinstance(selected, (int, float)):
            raise ValueError(f"warmup {label} count must be numeric")
        if float(selected) < 0 or not float(selected).is_integer():
            raise ValueError(f"warmup {label} count must be a non-negative integer")
    passed = (
        int(success) >= spec.minimum_successes
        and int(failures) == 0
        and excluded is True
    )
    concurrency = None
    if spec.expected_successes is not None:
        passed = passed and int(success) == spec.expected_successes
    if spec.expected_concurrency is not None:
        concurrency = _nested_value(value, spec.concurrency_path)
        if isinstance(concurrency, bool) or not isinstance(concurrency, (int, float)):
            raise ValueError("warmup concurrency must be numeric")
        if float(concurrency) < 1 or not float(concurrency).is_integer():
            raise ValueError("warmup concurrency must be a positive integer")
        passed = passed and int(concurrency) == spec.expected_concurrency
    report = {
        "schema_version": "1.0",
        "passed": passed,
        "minimum_successes": spec.minimum_successes,
        "expected_successes": spec.expected_successes,
        "expected_concurrency": spec.expected_concurrency,
        "concurrency": concurrency,
        "success_count": int(success),
        "failure_count": int(failures),
        "excluded_from_measurements": excluded is True,
        "paths": {
            "success": spec.success_path,
            "failure": spec.failure_path,
            "excluded": spec.excluded_path,
        },
    }
    return report


