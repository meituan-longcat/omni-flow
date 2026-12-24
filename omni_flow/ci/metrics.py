"""Performance aggregation and baseline regression checks."""

from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any
import numpy as np

LOWER_IS_BETTER = {
    "request_duration_ms",
    "e2e_ms",
    "ttft_ms",
    "tpot_ms",
    "itl_mean_ms",
}


def statistics(samples: list[float]) -> dict[str, float | int]:
    if not samples:
        raise ValueError("performance samples cannot be empty")
    values = np.asarray(samples, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("performance samples must all be finite")
    result: dict[str, float | int] = {
        "count": len(samples),
        "mean": float(values.mean()),
        "min": float(values.min()),
        "max": float(values.max()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }
    # Preserve the exact scalar contract for one-shot functional metrics.  A
    # repeated metric intentionally has no singular ``value``; its manifest
    # must choose mean or a percentile instead of silently picking one.
    if len(samples) == 1:
        result["value"] = float(values[0])
    return result


def evaluate_regression(
    current: float, baseline: float, max_ratio: float, *, lower_is_better=True
):
    if not all(math.isfinite(float(value)) for value in (current, baseline, max_ratio)):
        raise ValueError("regression values must be finite")
    if baseline <= 0:
        raise ValueError("baseline must be positive")
    ratio = (
        (current - baseline) / baseline
        if lower_is_better
        else (baseline - current) / baseline
    )
    return {
        "current": current,
        "baseline": baseline,
        "change_ratio": ratio,
        "max_regression_ratio": max_ratio,
        "regressed": ratio > max_ratio,
    }


def load_baseline(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"performance baseline not found: {source}")
    data = json.loads(source.read_text(encoding="utf-8"))
    return data.get("metrics", data)


def compare_baseline(
    current: dict[str, Any],
    baseline_path: str | Path,
    max_ratio: float,
    *,
    expected_key: str | None = None,
):
    source = Path(baseline_path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    actual_key = raw.get("baseline_key") if isinstance(raw, dict) else None
    if expected_key and actual_key and actual_key != expected_key:
        raise ValueError(
            f"baseline key mismatch: expected {expected_key!r}, found {actual_key!r}"
        )
    baseline = raw.get("metrics", raw)
    comparisons = {}
    for name, expected in baseline.items():
        if name not in current:
            continue
        expected_value = _metric_value(expected)
        current_value = _metric_value(current[name])
        if expected_value is None or current_value is None:
            continue
        comparisons[name] = evaluate_regression(
            current_value,
            expected_value,
            max_ratio,
            lower_is_better=name in LOWER_IS_BETTER,
        )
    if not comparisons:
        raise ValueError(f"baseline has no comparable metrics: {baseline_path}")
    return {
        "baseline": str(baseline_path),
        "comparisons": comparisons,
        "baseline_key": actual_key,
        "regressed": any(item["regressed"] for item in comparisons.values()),
    }


def compare_performance_baseline(
    current: dict[str, Any],
    baseline_path: str | Path,
    *,
    expected_key: str | None = None,
    default_ratio: float = 0.15,
    max_throughput_drop_ratio: float | None = None,
    max_p50_increase_ratio: float | None = None,
    max_p95_increase_ratio: float | None = None,
    max_p99_increase_ratio: float | None = None,
    absolute_slack: dict[str, float] | None = None,
    metric_policies: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare latency percentiles and throughput with independent limits."""
    source = Path(baseline_path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    key = raw.get("baseline_key") if isinstance(raw, dict) else None
    if expected_key and expected_key != key:
        raise ValueError(
            f"baseline key mismatch: expected {expected_key!r}, found {key!r}"
        )
    baseline = raw.get("metrics", raw)
    slack = absolute_slack or {}
    policies = metric_policies or {}
    comparisons: dict[str, dict[str, Any]] = {}
    missing_metrics = sorted(
        name
        for name, metric in baseline.items()
        if _metric_value(metric) is not None and name not in current
    )
    if missing_metrics:
        raise ValueError(
            "current run is missing metrics required by the baseline: "
            + ", ".join(missing_metrics)
        )
    missing_policy_baselines = sorted(
        name
        for name, policy in policies.items()
        if policy.get("required", True)
        and policy.get("direction", "neutral") != "neutral"
        and name not in baseline
    )
    if missing_policy_baselines:
        raise ValueError(
            "baseline is missing required configured metrics: "
            + ", ".join(missing_policy_baselines)
        )
    for name, actual_metric in current.items():
        if name not in baseline:
            continue
        policy = policies.get(name, {})
        direction = policy.get(
            "direction", "lower" if name in LOWER_IS_BETTER else "higher"
        )
        if direction == "neutral":
            continue
        lower_is_better = direction == "lower"
        configured_percentiles = policy.get("percentiles")
        configured_statistic = policy.get("statistic")
        if configured_percentiles:
            percentiles = tuple(configured_percentiles)
        elif configured_statistic:
            percentiles = (str(configured_statistic),)
        else:
            percentiles = ("p50", "p95", "p99") if lower_is_better else ("p50",)
        for percentile in percentiles:
            actual = _stat_value(actual_metric, percentile)
            expected = _stat_value(baseline[name], percentile)
            if actual is None or expected is None:
                raise ValueError(
                    f"metric {name!r} is missing required {percentile} data "
                    "in the current run or baseline"
                )
            configured_ratio = policy.get("max_regression_ratio")
            if configured_ratio is not None:
                ratio_limit = float(configured_ratio)
            elif lower_is_better:
                ratio_limit = {
                    "p50": max_p50_increase_ratio,
                    "p95": max_p95_increase_ratio,
                    "p99": max_p99_increase_ratio,
                }.get(percentile)
            else:
                ratio_limit = max_throughput_drop_ratio
            ratio_limit = default_ratio if ratio_limit is None else ratio_limit
            configured_absolute = policy.get("absolute_slack")
            absolute = (
                float(configured_absolute)
                if configured_absolute is not None
                else float(slack.get(f"{name}.{percentile}", slack.get(name, 0.0)))
            )
            if expected < 0:
                raise ValueError(
                    f"baseline metric {name!r}.{percentile} must be non-negative: {expected}"
                )
            if expected == 0:
                if not lower_is_better:
                    raise ValueError(
                        f"higher-is-better baseline metric {name!r}.{percentile} must be positive: {expected}"
                    )
                if absolute == 0.0:
                    continue
            allowed = (
                expected * (1 + ratio_limit) + absolute
                if lower_is_better
                else expected * (1 - ratio_limit) - absolute
            )
            regressed = actual > allowed if lower_is_better else actual < allowed
            comparisons[f"{name}.{percentile}"] = {
                "current": actual,
                "baseline": expected,
                "ratio_limit": ratio_limit,
                "absolute_slack": absolute,
                "allowed": allowed,
                "lower_is_better": lower_is_better,
                "regressed": regressed,
            }
    if not comparisons:
        raise ValueError(f"baseline has no comparable metrics: {baseline_path}")
    return {
        "baseline": str(source),
        "baseline_key": key,
        "comparisons": comparisons,
        "regressed": any(item["regressed"] for item in comparisons.values()),
    }


def validate_promotion_metrics(
    metrics: dict[str, Any],
    metric_policies: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Validate the complete metric set used for authoritative promotion.

    A promotion is intentionally stricter than a regression tolerance gate.
    Every metric declared by a blocking performance/evaluator contract must be
    present and finite, including neutral audit metrics.  At least one metric
    must have an improvement direction before a baseline can be updated.
    """

    if not isinstance(metrics, dict):
        raise ValueError("baseline candidate metrics must be a mapping")
    if not isinstance(metric_policies, dict) or not metric_policies:
        raise ValueError("baseline update requires declared metric policies")
    checks: dict[str, dict[str, Any]] = {}
    comparable = False
    for name, policy in sorted(metric_policies.items()):
        if not isinstance(policy, dict):
            raise ValueError(f"baseline metric policy {name!r} must be a mapping")
        direction = policy.get("direction")
        if direction not in {"lower", "higher", "neutral"}:
            raise ValueError(
                f"baseline metric {name!r} must declare direction lower, higher, "
                "or neutral"
            )
        if name not in metrics:
            raise ValueError(
                f"baseline candidate is missing declared blocking metric: {name}"
            )
        statistics_to_check = _promotion_statistics(policy)
        values: dict[str, float] = {}
        for statistic in statistics_to_check:
            value = _named_stat_value(metrics[name], statistic)
            if value is None:
                raise ValueError(
                    f"baseline metric {name!r} is missing required {statistic} data"
                )
            values[statistic] = value
        raw_metric = metrics[name]
        if isinstance(raw_metric, dict) and "count" in raw_metric:
            count = _finite_number(
                raw_metric["count"], f"baseline metric {name} count", required=True
            )
            if count is None or count < 1 or not count.is_integer():
                raise ValueError(
                    f"baseline metric {name!r} count must be a positive integer"
                )
        comparable = comparable or direction != "neutral"
        checks[name] = {
            "direction": direction,
            "statistics": values,
        }
    return {"passed": True, "comparable": comparable, "checks": checks}


def assess_baseline_improvement(
    current: dict[str, Any],
    baseline_path: str | Path,
    *,
    expected_key: str,
    metric_policies: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Return whether ``current`` is a strict Pareto improvement.

    Promotion allows no tolerated regression: every declared lower/higher
    statistic must be equal or better and at least one must be strictly better.
    Missing, non-finite, partial, or policy-mismatched candidates fail closed.
    """

    source = Path(baseline_path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"baseline payload must be a mapping: {source}")
    key = raw.get("baseline_key")
    if key != expected_key:
        raise ValueError(
            f"baseline key mismatch: expected {expected_key!r}, found {key!r}"
        )
    stored_policies = raw.get("metric_policies")
    def promotion_contract(policies):
        if not isinstance(policies, dict):
            return policies
        # Execution may tolerate regression; promotion always requires none.
        # Preserve all other fields and the original persisted declarations.
        return {
            name: {key: value for key, value in policy.items()
                   if key != "max_regression_ratio"}
            if isinstance(policy, dict) else policy
            for name, policy in policies.items()
        }

    if promotion_contract(stored_policies) != promotion_contract(metric_policies):
        raise ValueError(
            "baseline metric policies do not exactly match the current blocking "
            "metric declaration"
        )
    baseline = raw.get("metrics")
    if not isinstance(baseline, dict):
        raise ValueError(f"baseline metrics must be a mapping: {source}")
    validate_promotion_metrics(current, metric_policies)
    validate_promotion_metrics(baseline, metric_policies)

    comparisons: dict[str, dict[str, Any]] = {}
    improved: list[str] = []
    equal: list[str] = []
    regressed: list[str] = []
    for name, policy in sorted(metric_policies.items()):
        direction = str(policy["direction"])
        current_metric = current[name]
        baseline_metric = baseline[name]
        baseline_count = (
            _finite_number(
                baseline_metric.get("count"),
                f"baseline metric {name} count",
                required=True,
            )
            if isinstance(baseline_metric, dict) and "count" in baseline_metric
            else None
        )
        if baseline_count is not None:
            current_count = (
                _finite_number(
                    current_metric.get("count"),
                    f"current metric {name} count",
                    required=True,
                )
                if isinstance(current_metric, dict) and "count" in current_metric
                else None
            )
            if current_count is None:
                raise ValueError(
                    f"baseline candidate metric {name!r} is missing sample count"
                )
            count_label = f"{name}.count"
            count_regressed = current_count < baseline_count
            comparisons[count_label] = {
                "current": current_count,
                "baseline": baseline_count,
                "direction": "not_lower",
                "outcome": (
                    "regressed"
                    if count_regressed
                    else ("increased" if current_count > baseline_count else "equal")
                ),
                "promotion_guard": True,
            }
            if count_regressed:
                regressed.append(count_label)
        if direction == "neutral":
            continue
        for statistic in _promotion_statistics(policy):
            actual = _named_stat_value(current[name], statistic)
            expected = _named_stat_value(baseline[name], statistic)
            # Validation above guarantees both values.  Keep the explicit
            # guard so future refactors cannot turn a missing value into an
            # accidental equality.
            if actual is None or expected is None:
                raise ValueError(
                    f"baseline metric {name!r} is missing required {statistic} data"
                )
            label = f"{name}.{statistic}"
            is_improved = (
                actual < expected if direction == "lower" else actual > expected
            )
            is_regressed = (
                actual > expected if direction == "lower" else actual < expected
            )
            outcome = (
                "improved" if is_improved else "regressed" if is_regressed else "equal"
            )
            comparisons[label] = {
                "current": actual,
                "baseline": expected,
                "direction": direction,
                "outcome": outcome,
            }
            (improved if is_improved else regressed if is_regressed else equal).append(
                label
            )
    if not comparisons:
        raise ValueError(
            "baseline update requires at least one blocking metric with direction "
            "lower or higher"
        )
    better = bool(improved) and not regressed
    return {
        "baseline": str(source),
        "baseline_key": key,
        "eligible": True,
        "better": better,
        "initial": False,
        "comparisons": comparisons,
        "improved": improved,
        "equal": equal,
        "regressed": regressed,
    }


def evaluate_metric_contracts(
    current: dict[str, Any],
    metric_policies: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Apply absolute, model-declared guards to generic structured metrics."""

    checks: list[dict[str, Any]] = []
    for name, policy in metric_policies.items():
        required = bool(policy.get("required", True))
        if name not in current:
            checks.append(
                {
                    "metric": name,
                    "required": required,
                    "passed": not required,
                    "reason": "missing",
                }
            )
            continue
        statistic = str(policy.get("statistic", "p50"))
        value = _named_stat_value(current[name], statistic)
        if value is None:
            checks.append(
                {
                    "metric": name,
                    "required": required,
                    "statistic": statistic,
                    "passed": not required,
                    "reason": "not_numeric",
                }
            )
            continue
        minimum = policy.get("minimum")
        maximum = policy.get("maximum")
        passed = (minimum is None or value >= float(minimum)) and (
            maximum is None or value <= float(maximum)
        )
        checks.append(
            {
                "metric": name,
                "required": required,
                "statistic": statistic,
                "value": value,
                "minimum": minimum,
                "maximum": maximum,
                "passed": passed,
            }
        )
    return {
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
    }


def _promotion_statistics(policy: dict[str, Any]) -> tuple[str, ...]:
    configured = policy.get("percentiles")
    if configured is not None:
        if not isinstance(configured, list) or not configured:
            raise ValueError("baseline promotion percentiles must be a non-empty list")
        values = tuple(str(value) for value in configured)
    else:
        statistic = policy.get("statistic")
        if not isinstance(statistic, str) or not statistic:
            raise ValueError("baseline promotion metric must declare a statistic")
        values = (statistic,)
    allowed = {"value", "mean", "p50", "p95", "p99", "score"}
    invalid = sorted(set(values) - allowed)
    if invalid:
        raise ValueError(f"unsupported baseline promotion statistics: {invalid}")
    if len(values) != len(set(values)):
        raise ValueError("baseline promotion statistics must be unique")
    return values


def aggregate_performance(
    performance_files: list[Path],
    destination: Path,
    concurrency_files: list[Path] | None = None,
    *,
    allow_heterogeneous: bool = False,
) -> dict[str, Any]:
    samples: dict[str, list[float]] = {}
    summaries: dict[str, list[dict[str, float | int]]] = {}
    for path in performance_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for name, metric in data.get("statistics", {}).items():
            if _is_preaggregated(metric):
                summaries.setdefault(name, []).append(metric)
                continue
            value = _metric_value(metric)
            if value is not None:
                samples.setdefault(name, []).append(value)
    for path in concurrency_files or []:
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("results", []):
            for source, target in (
                ("duration_ms", "request_duration_ms"),
                ("ttft_ms", "ttft_ms"),
                ("tpot_ms", "tpot_ms"),
                ("throughput_tokens_s", "output_throughput_tokens_s"),
            ):
                value = item.get(source)
                selected = _finite_number(value, f"concurrency metric {source}")
                if selected is not None:
                    samples.setdefault(target, []).append(selected)
    overlap = sorted(set(samples) & set(summaries))
    if overlap and not allow_heterogeneous:
        raise ValueError(
            "cannot mix raw and pre-aggregated performance metrics: "
            + ", ".join(overlap)
        )
    # A deployment-wide inventory can legitimately contain a scalar wall time
    # from a functional/A-B case and a per-request latency distribution from a
    # load benchmark.  They share a metric name but not a population, so never
    # fabricate one percentile distribution from both.  Suite-level baseline
    # aggregation remains strict; the global inventory retains the two groups
    # explicitly for diagnostics.
    heterogeneous = {
        name: {
            "scalar_samples": statistics(samples.pop(name)),
            "preaggregated_summaries": [dict(value) for value in summaries.pop(name)],
        }
        for name in overlap
    }
    metrics = {name: statistics(values) for name, values in samples.items() if values}
    metrics.update(
        {
            name: _merge_preaggregated(values)
            for name, values in summaries.items()
            if values
        }
    )
    result = {"schema_version": "1.0", "metrics": metrics}
    if heterogeneous:
        result.update(
            {
                "scope": "heterogeneous_workloads",
                "heterogeneous_metrics": heterogeneous,
            }
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _metric_value(metric: Any) -> float | None:
    scalar = _finite_number(metric, "performance metric")
    if scalar is not None:
        return scalar
    if not isinstance(metric, dict):
        return None
    for key in ("p50", "mean", "value"):
        value = metric.get(key)
        scalar = _finite_number(value, f"performance metric {key}")
        if scalar is not None:
            return scalar
    return None


def _stat_value(metric: Any, percentile: str) -> float | None:
    scalar = _finite_number(metric, "performance metric")
    if scalar is not None:
        return scalar
    if not isinstance(metric, dict):
        return None
    value = metric.get(percentile)
    scalar = _finite_number(value, f"performance metric {percentile}")
    if scalar is not None:
        return scalar
    # A requested percentile is part of the metric contract.  Falling back to
    # p50/mean here made a configured p99 gate silently compare p50 whenever a
    # client omitted its tail latency.  Missing distribution data must be
    # reported to the caller and fail closed instead.
    return None


def _named_stat_value(metric: Any, statistic: str) -> float | None:
    scalar = _finite_number(metric, "performance metric")
    if scalar is not None:
        return scalar
    if not isinstance(metric, dict):
        return None
    value = metric.get(statistic)
    scalar = _finite_number(value, f"performance metric {statistic}")
    if scalar is not None:
        return scalar
    return None


def _is_preaggregated(metric: Any) -> bool:
    return isinstance(metric, dict) and any(
        isinstance(metric.get(key), (int, float))
        and not isinstance(metric.get(key), bool)
        for key in ("p50", "p95", "p99")
    )


def _merge_preaggregated(
    values: list[dict[str, float | int]],
) -> dict[str, float | int]:
    """Merge repeated benchmark summaries without collapsing their tail latency.

    External stress clients already calculate percentiles from per-request data.
    Treating such a summary as one scalar made p95/p99 silently equal p50.  A
    single summary is therefore preserved exactly; repeated summaries average
    like-for-like percentiles while retaining total sample count and extrema.
    """
    for value in values:
        for key in ("count", "mean", "avg", "p50", "p95", "p99", "min", "max", "value"):
            if key in value:
                _finite_number(
                    value[key], f"pre-aggregated metric {key}", required=True
                )
    if len(values) == 1:
        return dict(values[0])
    result: dict[str, float | int] = {}
    counts = [
        int(value["count"])
        for value in values
        if isinstance(value.get("count"), (int, float))
    ]
    if counts:
        result["count"] = sum(counts)
    for key in ("mean", "avg", "p50", "p95", "p99"):
        present = [
            (
                float(value[key]),
                float(value["count"])
                if isinstance(value.get("count"), (int, float)) and float(value["count"]) > 0
                else None,
            )
            for value in values
            if isinstance(value.get(key), (int, float))
        ]
        if present:
            if key in ("mean", "avg") and all(weight is not None for _, weight in present):
                total_weight = sum(weight for _, weight in present if weight is not None)
                result[key] = sum(item * weight for item, weight in present if weight is not None) / total_weight
            else:
                result[key] = sum(item for item, _ in present) / len(present)
    minima = [
        float(value["min"])
        for value in values
        if isinstance(value.get("min"), (int, float))
    ]
    maxima = [
        float(value["max"])
        for value in values
        if isinstance(value.get("max"), (int, float))
    ]
    if minima:
        result["min"] = min(minima)
    if maxima:
        result["max"] = max(maxima)
    return result


def _finite_number(
    value: Any,
    label: str,
    *,
    required: bool = False,
) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        if required:
            raise ValueError(f"{label} must be numeric")
        return None
    selected = float(value)
    if not math.isfinite(selected):
        raise ValueError(f"{label} must be finite")
    return selected
