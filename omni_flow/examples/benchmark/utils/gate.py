#!/usr/bin/env python3
"""Produce a machine-readable accuracy/performance verdict for a benchmark run."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_tolerances(
    config: dict[str, Any],
    *,
    dataset: str | None = None,
    model_profile: str | None = None,
) -> dict[str, Any]:
    """Resolve a direct config, datasets.yaml entry, or cases.yaml profile."""
    if "accuracy" in config and "performance" in config:
        return copy.deepcopy(config)
    if "datasets" in config:
        if not dataset:
            raise ValueError("dataset is required when using datasets.yaml")
        try:
            block = config["datasets"][dataset]["tolerances"]
        except (KeyError, TypeError) as error:
            raise ValueError(f"dataset {dataset!r} has no tolerances") from error
        resolved = copy.deepcopy(block["default"])
        if model_profile:
            overrides = block.get("model_overrides") or {}
            if model_profile not in overrides:
                raise ValueError(
                    f"dataset {dataset!r} has no model profile {model_profile!r}"
                )
            resolved = deep_merge(resolved, overrides[model_profile] or {})
        return resolved
    if "cases" in config:
        resolved = copy.deepcopy(config.get("default_tolerances") or {})
        if model_profile:
            try:
                override = config["model_profiles"][model_profile].get("tolerances") or {}
            except (KeyError, TypeError) as error:
                raise ValueError(f"unknown model profile {model_profile!r}") from error
            resolved = deep_merge(resolved, override)
        return resolved
    raise ValueError("config is neither a direct tolerance block nor a known manifest")


def _number(payload: dict[str, Any], *path: str) -> float | None:
    value: Any = payload
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def evaluate_gate(
    candidate: dict[str, Any],
    baseline: dict[str, Any] | None,
    tolerances: dict[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(
        check_id: str,
        *,
        group: str,
        actual: Any,
        threshold: Any,
        passed: bool | None,
        reason: str | None = None,
    ) -> None:
        checks.append(
            {
                "id": check_id,
                "group": group,
                "actual": actual,
                "threshold": threshold,
                "status": "skipped" if passed is None else ("passed" if passed else "failed"),
                "reason": reason,
            }
        )

    if baseline is None:
        check(
            "baseline_compatibility",
            group="contract",
            actual=None,
            threshold={"matching_fields": ["dataset", "split", "concurrency", "sample_count"]},
            passed=None,
            reason="baseline not provided",
        )
    else:
        compared_fields = ["dataset", "split", "concurrency", "sample_count"]
        mismatches = {
            field: {"candidate": candidate.get(field), "baseline": baseline.get(field)}
            for field in compared_fields
            if (candidate.get(field) is not None or baseline.get(field) is not None)
            and candidate.get(field) != baseline.get(field)
        }
        check(
            "baseline_compatibility",
            group="contract",
            actual={"mismatches": mismatches},
            threshold={"matching_fields": compared_fields},
            passed=not mismatches,
            reason="baseline key fields differ" if mismatches else None,
        )

    success_floor = float(tolerances.get("success_rate_floor", 1.0))
    success_rate = _number(candidate, "success_rate")
    check(
        "success_rate_floor",
        group="functional",
        actual=success_rate,
        threshold={"min": success_floor},
        passed=success_rate is not None and success_rate >= success_floor,
        reason="candidate metric is missing" if success_rate is None else None,
    )

    accuracy = tolerances.get("accuracy") or {}
    candidate_score = _number(candidate, "score")
    floor = accuracy.get("absolute_floor")
    check(
        "accuracy_absolute_floor",
        group="accuracy",
        actual=candidate_score,
        threshold={"min": floor},
        passed=(
            None
            if floor is None
            else candidate_score is not None and candidate_score >= float(floor)
        ),
        reason=(
            "absolute floor is not calibrated"
            if floor is None
            else ("candidate score is missing" if candidate_score is None else None)
        ),
    )

    baseline_score = _number(baseline or {}, "score")
    max_drop_pp = accuracy.get("max_absolute_drop_pp")
    max_relative = accuracy.get("max_relative_regression")
    if baseline is None:
        for check_id, threshold in (
            ("accuracy_absolute_drop_pp", {"max": max_drop_pp}),
            ("accuracy_relative_regression", {"max": max_relative}),
        ):
            check(
                check_id,
                group="accuracy",
                actual=None,
                threshold=threshold,
                passed=None,
                reason="baseline not provided",
            )
    elif candidate_score is None or baseline_score is None:
        for check_id, threshold in (
            ("accuracy_absolute_drop_pp", {"max": max_drop_pp}),
            ("accuracy_relative_regression", {"max": max_relative}),
        ):
            check(
                check_id,
                group="accuracy",
                actual=None,
                threshold=threshold,
                passed=False,
                reason="candidate or baseline score is missing",
            )
    else:
        drop_pp = (baseline_score - candidate_score) * 100.0
        relative_drop = (
            max(0.0, (baseline_score - candidate_score) / baseline_score)
            if baseline_score > 0
            else (0.0 if candidate_score >= baseline_score else math.inf)
        )
        check(
            "accuracy_absolute_drop_pp",
            group="accuracy",
            actual=drop_pp,
            threshold={"max": float(max_drop_pp)},
            passed=drop_pp <= float(max_drop_pp),
        )
        check(
            "accuracy_relative_regression",
            group="accuracy",
            actual=relative_drop,
            threshold={"max": float(max_relative)},
            passed=relative_drop <= float(max_relative),
        )

    performance = tolerances.get("performance") or {}
    throughput_drop_limit = float(performance["throughput_max_drop"])
    candidate_throughput = _number(candidate, "request_throughput_rps")
    baseline_throughput = _number(baseline or {}, "request_throughput_rps")
    if baseline is None:
        check(
            "performance_throughput_drop",
            group="performance",
            actual=None,
            threshold={"max": throughput_drop_limit},
            passed=None,
            reason="baseline not provided",
        )
    elif candidate_throughput is None or baseline_throughput is None or baseline_throughput <= 0:
        check(
            "performance_throughput_drop",
            group="performance",
            actual=None,
            threshold={"max": throughput_drop_limit},
            passed=False,
            reason="candidate/baseline throughput is missing or baseline is non-positive",
        )
    else:
        throughput_drop = max(
            0.0, (baseline_throughput - candidate_throughput) / baseline_throughput
        )
        check(
            "performance_throughput_drop",
            group="performance",
            actual=throughput_drop,
            threshold={"max": throughput_drop_limit},
            passed=throughput_drop <= throughput_drop_limit,
        )

    absolute_slack = float(performance.get("absolute_slack_ms", 0.0))
    latency_limits = performance.get("latency_max_increase") or {}
    for percentile in ("p50", "p95", "p99"):
        relative_limit = float(latency_limits[percentile])
        candidate_latency = _number(candidate, "e2e_ms", percentile)
        baseline_latency = _number(baseline or {}, "e2e_ms", percentile)
        threshold = {
            "max_relative_increase": relative_limit,
            "absolute_slack_ms": absolute_slack,
            "max_candidate_ms": (
                baseline_latency * (1.0 + relative_limit) + absolute_slack
                if baseline_latency is not None
                else None
            ),
        }
        if baseline is None:
            check(
                f"performance_e2e_{percentile}",
                group="performance",
                actual=None,
                threshold=threshold,
                passed=None,
                reason="baseline not provided",
            )
        elif candidate_latency is None or baseline_latency is None:
            check(
                f"performance_e2e_{percentile}",
                group="performance",
                actual=candidate_latency,
                threshold=threshold,
                passed=False,
                reason="candidate or baseline latency is missing",
            )
        else:
            check(
                f"performance_e2e_{percentile}",
                group="performance",
                actual=candidate_latency,
                threshold=threshold,
                passed=candidate_latency <= threshold["max_candidate_ms"],
            )

    failures = [item for item in checks if item["status"] == "failed"]
    return {
        "contract_version": 1,
        "status": "passed" if not failures else "failed",
        "passed": not failures,
        "candidate": {
            "dataset": candidate.get("dataset"),
            "service": candidate.get("service"),
            "score": candidate_score,
        },
        "baseline": (
            None
            if baseline is None
            else {
                "dataset": baseline.get("dataset"),
                "service": baseline.get("service"),
                "score": baseline_score,
            }
        ),
        "tolerances": tolerances,
        "checks": checks,
        "failure_count": len(failures),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--model-profile")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    baseline = (
        json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    )
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tolerances = resolve_tolerances(
        config, dataset=args.dataset or candidate.get("dataset"), model_profile=args.model_profile
    )
    verdict = evaluate_gate(candidate, baseline, tolerances)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
