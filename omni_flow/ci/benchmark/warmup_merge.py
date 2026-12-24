#!/usr/bin/env python3
"""Attach independently executed warmup evidence to a measured JSON result."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any


def nested(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"warmup field not found: {path}")
        current = current[part]
    return current


def count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be an integer count")
    numeric = float(value)
    if numeric < 0 or not numeric.is_integer():
        raise ValueError(f"{label} must be a non-negative integer count")
    return int(numeric)


def _coverage_rule(value: str) -> tuple[str, str, str]:
    """Parse ``[alias:]distribution_path:expected_count_path``."""

    parts = value.split(":")
    if len(parts) == 2:
        distribution_path, expected_path = parts
        alias = re.sub(r"[^A-Za-z0-9_]+", "_", distribution_path).strip("_")
    elif len(parts) == 3:
        alias, distribution_path, expected_path = parts
    else:
        raise ValueError(
            "distribution coverage must be "
            "[alias:]distribution_path:expected_count_path"
        )
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", alias):
        raise ValueError(f"invalid distribution coverage alias: {alias!r}")
    if not distribution_path or not expected_path:
        raise ValueError("distribution coverage paths cannot be empty")
    return alias, distribution_path, expected_path


def validate_distribution_coverage(
    measured: dict[str, Any],
    rules: list[str] | tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Require a positive distribution sample for every successful request."""

    audit: dict[str, dict[str, Any]] = {}
    for raw_rule in rules:
        alias, distribution_path, expected_path = _coverage_rule(raw_rule)
        if alias in audit:
            raise ValueError(f"duplicate distribution coverage alias: {alias}")
        distribution = nested(measured, distribution_path)
        if not isinstance(distribution, dict):
            raise ValueError(
                f"measured distribution {distribution_path} must be an object"
            )
        observed = count(
            distribution.get("count"),
            f"measured distribution {distribution_path}.count",
        )
        expected = count(
            nested(measured, expected_path),
            f"measured expected count {expected_path}",
        )
        minimum = distribution.get("min")
        minimum_is_positive = (
            not isinstance(minimum, bool)
            and isinstance(minimum, (int, float))
            and math.isfinite(float(minimum))
            and float(minimum) > 0
        )
        complete = (
            expected > 0
            and observed == expected
            and minimum_is_positive
        )
        audit[alias] = {
            "distribution_path": distribution_path,
            "expected_count_path": expected_path,
            "observed_count": observed,
            "expected_count": expected,
            "missing_count": max(0, expected - observed),
            "minimum": minimum,
            "minimum_is_positive": minimum_is_positive,
            "complete": complete,
        }
        if not complete:
            raise ValueError(
                f"measured distribution coverage failed for {alias}: "
                f"observed={observed}, expected={expected}, min={minimum!r}; "
                "requires count == expected > 0 and a positive minimum"
            )
    return audit


def merge(
    warmup: dict[str, Any],
    measured: dict[str, Any],
    *,
    success_path: str,
    failure_path: str,
    minimum_successes: int,
    distribution_coverage: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    successes = count(nested(warmup, success_path), "warmup successes")
    failures = count(nested(warmup, failure_path), "warmup failures")
    if successes < minimum_successes or failures:
        raise ValueError(
            "warmup did not satisfy the measurement contract: "
            f"successes={successes}, minimum={minimum_successes}, failures={failures}"
        )
    coverage_audit = validate_distribution_coverage(
        measured, distribution_coverage,
    )
    result = dict(measured)
    measured_native = measured.get("native_client")
    warmup_native = warmup.get("native_client")
    if (
        isinstance(measured_native, dict)
        and measured_native.get("client_contract") == "native-external-batch-v1"
        and isinstance(warmup_native, dict)
        and warmup_native.get("client_contract") == "native-external-batch-v1"
    ):
        merged_native = dict(measured_native)
        warmup_rows = [
            {**item, "phase": "warmup"}
            for item in warmup_native.get("results", [])
            if isinstance(item, dict)
        ]
        merged_native["warmup"] = len(warmup_rows)
        merged_native["warmup_results"] = warmup_rows
        merged_native["warmup_success_count"] = sum(
            1 for item in warmup_rows if item.get("ok") is True
        )
        merged_native["warmup_failure_count"] = (
            len(warmup_rows) - merged_native["warmup_success_count"]
        )
        if isinstance(warmup_native.get("wall_time_s"), (int, float)):
            merged_native["warmup_wall_time_s"] = warmup_native["wall_time_s"]
        result["native_client"] = merged_native
    result.update({
        "warmup_success_count": successes,
        "warmup_failure_count": failures,
        "measurement_policy": {
            "warmup_excluded_from_samples": True,
            "warmup_excluded_from_wall_time": True,
            "warmup_executed_as_independent_workload": True,
        },
        "warmup": {
            "minimum_successes": minimum_successes,
            "success_path": success_path,
            "failure_path": failure_path,
            "summary": warmup.get("summary"),
        },
    })
    if coverage_audit:
        result["distribution_coverage"] = coverage_audit
    return result


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=Path, required=True)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--success-path", default="summary.success_count")
    parser.add_argument("--failure-path", default="summary.failure_count")
    parser.add_argument("--minimum-successes", type=int, default=1)
    parser.add_argument(
        "--require-distribution-coverage",
        action="append",
        default=[],
        metavar="[ALIAS:]DISTRIBUTION_PATH:EXPECTED_COUNT_PATH",
        help=("require distribution.count to equal a positive expected count "
              "and distribution.min to be positive; repeatable"),
    )
    args = parser.parse_args(argv)
    if args.minimum_successes < 1:
        parser.error("--minimum-successes must be at least 1")
    try:
        warmup = json.loads(args.warmup.read_text(encoding="utf-8"))
        measured = json.loads(args.measured.read_text(encoding="utf-8"))
        if not isinstance(warmup, dict) or not isinstance(measured, dict):
            raise ValueError("warmup and measured JSON roots must be objects")
        result = merge(
            warmup,
            measured,
            success_path=args.success_path,
            failure_path=args.failure_path,
            minimum_successes=args.minimum_successes,
            distribution_coverage=args.require_distribution_coverage,
        )
        atomic_json(args.output, result)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"warmup merge failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
