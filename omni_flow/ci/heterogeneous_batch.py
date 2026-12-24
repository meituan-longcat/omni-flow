#!/usr/bin/env python3
"""Validate that one concurrent workload used and retained heterogeneous rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


class HeterogeneousBatchError(ValueError):
    """The measured batch is incomplete, homogeneous, or cross-contaminated."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_report(
    report_path: Path,
    *,
    expected_requests: int,
    expected_concurrency: int,
    identity_file: str,
    artifact_files: list[str],
) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("passed"):
        raise HeterogeneousBatchError("source stress report did not pass")
    if report.get("concurrency") != expected_concurrency:
        raise HeterogeneousBatchError("measured concurrency does not match contract")
    results = report.get("results")
    policy = report.get("measurement_policy") or {}
    sustained = policy.get("min_duration_s") is not None
    if not sustained and report.get("requests") != expected_requests:
        raise HeterogeneousBatchError("measured request count does not match contract")
    if sustained and policy.get("template_request_count") != expected_requests:
        raise HeterogeneousBatchError("sustained template request count does not match contract")
    if not isinstance(results, list) or (
        len(results) < expected_requests if sustained else len(results) != expected_requests
    ):
        raise HeterogeneousBatchError("stress report has incomplete measured results")
    ordered = sorted(results, key=lambda item: int(item["request_id"]))
    if [int(item["request_id"]) for item in ordered] != list(range(len(ordered))):
        raise HeterogeneousBatchError("request IDs are not the canonical dense range")
    primary = [item for item in ordered if int(item.get("pass_index", 0)) == 0] if sustained else ordered
    if len(primary) != expected_requests:
        raise HeterogeneousBatchError("first pass request count does not match contract")

    all_request_dirs = [
        Path(str(item["request_dir"])).resolve(strict=True) for item in ordered
    ]
    if len(all_request_dirs) != len(set(all_request_dirs)):
        raise HeterogeneousBatchError("measured requests reused an artifact directory")
    request_dirs = [
        Path(str(item["request_dir"])).resolve(strict=True) for item in primary
    ]
    identities = []
    for request_dir in request_dirs:
        path = request_dir / identity_file
        value = path.read_text(encoding="utf-8").strip()
        if not value:
            raise HeterogeneousBatchError(f"empty request identity: {path}")
        identities.append(value)
    if len(set(identities)) != expected_requests:
        raise HeterogeneousBatchError(
            "measured requests did not use distinct identities"
        )
    if sustained:
        for item in ordered:
            tpl_idx = int(item.get("template_request_id", int(item["request_id"]) % expected_requests))
            rdir = Path(str(item["request_dir"])).resolve(strict=True)
            value = (rdir / identity_file).read_text(encoding="utf-8").strip()
            if value != identities[tpl_idx]:
                raise HeterogeneousBatchError(
                    f"sustained pass identity mismatch at request {item['request_id']}"
                )

    artifact_sets = []
    for relative in artifact_files:
        paths = [request_dir / relative for request_dir in request_dirs]
        if any(not path.is_file() or path.is_symlink() for path in paths):
            raise HeterogeneousBatchError(f"missing or unsafe artifact set: {relative}")
        if sustained:
            all_paths = [rdir / relative for rdir in all_request_dirs]
            if any(not path.is_file() or path.is_symlink() for path in all_paths):
                raise HeterogeneousBatchError(f"missing or unsafe sustained artifact set: {relative}")
        hashes = [_sha256(path) for path in paths]
        if len(set(hashes)) != expected_requests:
            raise HeterogeneousBatchError(
                f"artifact set is not request-distinct: {relative}"
            )
        artifact_sets.append(
            {
                "path": relative,
                "distinct_sha256": len(set(hashes)),
                "sha256": hashes,
            }
        )
    return {
        "schema_version": "1.0",
        "passed": True,
        "source_report": str(report_path.resolve()),
        "requests": expected_requests,
        "total_measured_requests": len(ordered),
        "concurrency": expected_concurrency,
        "identity_file": identity_file,
        "distinct_identity_count": len(set(identities)),
        "artifact_sets": artifact_sets,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--identity-file", default="prompt.txt")
    parser.add_argument("--artifact-file", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = validate_report(
        args.report,
        expected_requests=args.requests,
        expected_concurrency=args.concurrency,
        identity_file=args.identity_file,
        artifact_files=args.artifact_file,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
