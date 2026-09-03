#!/usr/bin/env python3
"""Validate benchmark dataset, mixed-modal case, and tolerance manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

try:
    from omni_flow.examples.benchmark.dataset_manager import load_registry as load_source_registry
    from omni_flow.examples.benchmark.utils.gate import resolve_tolerances
except ModuleNotFoundError:  # Direct execution by an absolute script path.
    from dataset_manager import load_registry as load_source_registry
    from utils.gate import resolve_tolerances


ROOT = Path(__file__).resolve().parent
DATASETS_PATH = ROOT / "datasets.yaml"
CASES_PATH = ROOT / "cases.yaml"
ASSETS_PATH = ROOT.parents[1] / "ci" / "assets" / "manifest.yaml"
SOURCES_PATH = ROOT / "sources.yaml"


def _load(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"manifest must be a mapping: {path}")
    return value


def _validate_tolerances(value: dict[str, Any], label: str, errors: list[str]) -> None:
    accuracy = value.get("accuracy") or {}
    performance = value.get("performance") or {}
    required_accuracy = {
        "absolute_floor",
        "max_absolute_drop_pp",
        "max_relative_regression",
    }
    missing_accuracy = required_accuracy - set(accuracy)
    if missing_accuracy:
        errors.append(f"{label}: missing accuracy tolerances {sorted(missing_accuracy)}")
    floor = accuracy.get("absolute_floor")
    if floor is not None and not 0 <= float(floor) <= 1:
        errors.append(f"{label}: accuracy.absolute_floor must be null or in [0, 1]")
    for key in ("max_absolute_drop_pp", "max_relative_regression"):
        if key in accuracy and float(accuracy[key]) < 0:
            errors.append(f"{label}: accuracy.{key} must be non-negative")
    required_performance = {
        "throughput_max_drop",
        "latency_max_increase",
        "absolute_slack_ms",
    }
    missing_performance = required_performance - set(performance)
    if missing_performance:
        errors.append(
            f"{label}: missing performance tolerances {sorted(missing_performance)}"
        )
    latency = performance.get("latency_max_increase") or {}
    missing_percentiles = {"p50", "p95", "p99"} - set(latency)
    if missing_percentiles:
        errors.append(f"{label}: missing latency tolerances {sorted(missing_percentiles)}")
    for key in ("throughput_max_drop", "absolute_slack_ms"):
        if key in performance and float(performance[key]) < 0:
            errors.append(f"{label}: performance.{key} must be non-negative")
    for percentile, limit in latency.items():
        if percentile in {"p50", "p95", "p99"} and float(limit) < 0:
            errors.append(f"{label}: performance latency limits must be non-negative")


def validate_catalogs(
    datasets_path: Path = DATASETS_PATH,
    cases_path: Path = CASES_PATH,
    assets_path: Path = ASSETS_PATH,
    sources_path: Path = SOURCES_PATH,
) -> dict[str, Any]:
    errors: list[str] = []
    datasets = _load(datasets_path)
    cases = _load(cases_path)
    assets = _load(assets_path)
    try:
        sources = load_source_registry(sources_path)
    except (OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        errors.append(f"source registry: {error}")
        sources = {"sources": {}}
    if datasets.get("schema_version") != 1 or cases.get("schema_version") != 1:
        errors.append("dataset and case schema_version must be 1")

    dataset_entries = datasets.get("datasets") or {}
    if not isinstance(dataset_entries, dict) or not dataset_entries:
        errors.append("datasets.yaml must contain datasets")
        dataset_entries = {}
    for name, entry in dataset_entries.items():
        label = f"datasets.{name}"
        if entry.get("status") != "ready" or not entry.get("plugin"):
            errors.append(f"{label}: status=ready and plugin are required")
        metric = entry.get("metric") or {}
        if not metric.get("name") or metric.get("direction") not in {
            "higher_is_better",
            "lower_is_better",
        }:
            errors.append(f"{label}: metric name/direction are invalid")
        if not isinstance(entry.get("input_modalities"), list):
            errors.append(f"{label}: input_modalities must be a list")
        if not isinstance(entry.get("required_globs"), list):
            errors.append(f"{label}: required_globs must be a list")
        tolerance_block = entry.get("tolerances") or {}
        default = tolerance_block.get("default") or {}
        _validate_tolerances(default, f"{label}.tolerances.default", errors)
        for model_profile in (tolerance_block.get("model_overrides") or {}):
            try:
                resolved = resolve_tolerances(
                    datasets, dataset=name, model_profile=model_profile
                )
                _validate_tolerances(
                    resolved, f"{label}.tolerances.model_overrides.{model_profile}", errors
                )
            except (KeyError, TypeError, ValueError) as error:
                errors.append(f"{label}: {error}")
        if entry.get("data_subdir") is not None:
            source = (sources.get("sources") or {}).get(name)
            if source is None:
                errors.append(f"{label}: missing pinned entry in sources.yaml")
            else:
                if source.get("data_subdir") != entry.get("data_subdir"):
                    errors.append(f"{label}: data_subdir differs from sources.yaml")
                if source.get("required_globs") != entry.get("required_globs"):
                    errors.append(f"{label}: required_globs differ from sources.yaml")
                if (source.get("evaluation") or {}).get("status") != "ready":
                    errors.append(f"{label}: scored dataset source must be evaluation-ready")

    asset_entries = assets.get("assets") or []
    asset_ids = {str(item.get("id")) for item in asset_entries}
    case_entries = cases.get("cases") or []
    case_ids: set[str] = set()
    for index, case in enumerate(case_entries):
        case_id = str(case.get("id") or "")
        label = f"cases[{index}]/{case_id or '?'}"
        if not case_id or case_id in case_ids:
            errors.append(f"{label}: id is missing or duplicated")
        case_ids.add(case_id)
        references = {str(value) for value in case.get("assets") or []}
        unknown = references - asset_ids
        if unknown:
            errors.append(f"{label}: unknown asset IDs {sorted(unknown)}")
        if not str(case.get("question") or "").strip():
            errors.append(f"{label}: question is required")
        if not isinstance(case.get("acceptable_answers"), list) or not isinstance(
            case.get("scoring"), dict
        ):
            errors.append(f"{label}: acceptable_answers and scoring are required")
        if not isinstance(case.get("accuracy_eligible"), bool) or not isinstance(
            case.get("synthetic"), bool
        ):
            errors.append(f"{label}: boolean accuracy_eligible/synthetic are required")
        if case.get("synthetic"):
            if case.get("accuracy_eligible") is not False:
                errors.append(f"{label}: synthetic cases must set accuracy_eligible=false")
            if set(case.get("suites") or []) - {"functional", "performance"}:
                errors.append(f"{label}: synthetic cases are functional/performance only")

    default_case_tolerances = cases.get("default_tolerances") or {}
    _validate_tolerances(default_case_tolerances, "cases.default_tolerances", errors)
    for profile_name, profile in (cases.get("model_profiles") or {}).items():
        unknown_cases = set(profile.get("include_cases") or []) - case_ids
        if unknown_cases:
            errors.append(
                f"model_profiles.{profile_name}: unknown cases {sorted(unknown_cases)}"
            )
        try:
            resolved = resolve_tolerances(cases, model_profile=profile_name)
            _validate_tolerances(resolved, f"model_profiles.{profile_name}", errors)
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"model_profiles.{profile_name}: {error}")

    return {
        "contract_version": 1,
        "valid": not errors,
        "dataset_count": len(dataset_entries),
        "case_count": len(case_entries),
        "model_profile_count": len(cases.get("model_profiles") or {}),
        "source_count": len(sources.get("sources") or {}),
        "planned_source_count": sum(
            (entry.get("evaluation") or {}).get("status") == "planned"
            for entry in (sources.get("sources") or {}).values()
        ),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=DATASETS_PATH)
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--assets", type=Path, default=ASSETS_PATH)
    parser.add_argument("--sources", type=Path, default=SOURCES_PATH)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    report = validate_catalogs(args.datasets, args.cases, args.assets, args.sources)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
