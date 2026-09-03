#!/usr/bin/env python3
"""Compare two model-service runs on one dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

try:
    from omni_flow.examples.benchmark.utils.gate import evaluate_gate, resolve_tolerances
except ModuleNotFoundError:  # Direct execution from benchmark/ or utils/.
    try:
        from utils.gate import evaluate_gate, resolve_tolerances
    except ModuleNotFoundError:
        from gate import evaluate_gate, resolve_tolerances

DEFAULT_RESULT_ROOT = Path(__file__).parent.parent

def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(record["sample_id"]): record
        for line in path.read_text().splitlines()
        if line.strip()
        for record in [json.loads(line)]
    }


def score(summary: dict[str, Any]) -> float | None:
    value = summary.get("score")
    return float(value) if value is not None else None


def comparison_data(
    results: Path, dataset: str, left: str, right: str, concurrency: int = 1
) -> dict[str, Any]:
    def artifact(service: str, suffix: str) -> Path:
        return results / f"{service}_{dataset}_c{concurrency}{suffix}"

    summaries = {
        name: json.loads(artifact(name, "_summary.json").read_text())
        for name in (left, right)
    }
    if summaries[left].get("split") != summaries[right].get("split"):
        raise ValueError("dataset splits differ")
    records = {name: load_jsonl(artifact(name, ".jsonl")) for name in (left, right)}
    if set(records[left]) != set(records[right]):
        raise ValueError("sample IDs differ")
    ids = sorted(records[left])
    agreement = sum(
        records[left][key].get("parsed_prediction")
        == records[right][key].get("parsed_prediction")
        for key in ids
    ) / len(ids) if ids else 0.0
    left_score, right_score = score(summaries[left]), score(summaries[right])
    return {
        "contract_version": 1,
        "dataset": summaries[left]["dataset"],
        "sample_count": len(ids),
        "candidate_service": left,
        "baseline_service": right,
        "candidate_score": left_score,
        "baseline_score": right_score,
        "score_delta_pp": (
            None
            if left_score is None or right_score is None
            else 100.0 * (left_score - right_score)
        ),
        "output_agreement": agreement,
        "candidate_summary": summaries[left],
        "baseline_summary": summaries[right],
    }


def compare(
    results: Path, dataset: str, left: str, right: str, concurrency: int = 1
) -> str:
    comparison = comparison_data(results, dataset, left, right, concurrency)
    left_score = comparison["candidate_score"]
    right_score = comparison["baseline_score"]
    fmt = lambda value: "—" if value is None else f"{100 * value:.2f}"
    delta = "—" if left_score is None or right_score is None else f"{100 * (left_score - right_score):+.2f}"
    return (
        f"| Dataset | N | {left} score | {right} score | Delta (pp) | Output agreement |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        f"| {comparison['dataset']} | {comparison['sample_count']} | {fmt(left_score)} | "
        f"{fmt(right_score)} | {delta} | {fmt(comparison['output_agreement'])} |\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="dataset plugin directory name")
    parser.add_argument("left", help="first service label")
    parser.add_argument("right", help="second service label")
    parser.add_argument("-c", "--concurrency", type=int, default=1)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--gate-config", type=Path)
    parser.add_argument("--model-profile")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    dataset_root = args.result_root / args.dataset
    legacy_result_dir = dataset_root / "result"
    results = legacy_result_dir if legacy_result_dir.is_dir() else dataset_root
    data = comparison_data(
        results,
        args.dataset,
        args.left,
        args.right,
        args.concurrency,
    )
    report = compare(results, args.dataset, args.left, args.right, args.concurrency)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
    print(report, end="")
    exit_code = 0
    if args.gate_config:
        config = yaml.safe_load(args.gate_config.read_text(encoding="utf-8"))
        tolerances = resolve_tolerances(
            config, dataset=args.dataset, model_profile=args.model_profile
        )
        data["gate"] = evaluate_gate(
            data["candidate_summary"], data["baseline_summary"], tolerances
        )
        exit_code = 0 if data["gate"]["passed"] else 1
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
