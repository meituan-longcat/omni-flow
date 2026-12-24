"""Generate a compact DeepSeek topology comparison from CI case artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


TOPOLOGIES = {
    "deterministic_accuracy": ("non-PD", "non_pd_load"),
    "local_pd_concurrency": ("local 1P1D reference", "pd_load"),
    "remote_pd_p1d1": ("two-node 1P1D", "pd_stress"),
    "remote_pd_p1d2": ("two-node 1P2D", "pd_stress"),
    "remote_pd_p2d1": ("two-node 2P1D", "pd_stress"),
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _accuracy(case_root: Path, dataset: str) -> float | None:
    path = case_root / "outputs" / f"{dataset}_summary.json"
    if not path.is_file():
        return None
    value = _read_json(path).get("accuracy")
    return float(value) if isinstance(value, (int, float)) else None


def _statistic(statistics: dict[str, Any], name: str, field: str) -> float | None:
    value = statistics.get(name)
    if not isinstance(value, dict) or not isinstance(value.get(field), (int, float)):
        return None
    return float(value[field])


def build_topology_summary(run_root: Path) -> dict[str, Any]:
    run_root = run_root.resolve()
    source = _read_json(run_root / "examples-summary.json")
    cases: dict[tuple[str, str], Path] = {}
    for item in source.get("executed_benchmarks", []):
        if not isinstance(item, dict) or item.get("verdict") != "passed":
            continue
        artifact = item.get("artifact")
        if isinstance(artifact, str):
            cases[(str(item.get("suite")), str(item.get("run_id")))] = (
                run_root / artifact
            ).parent

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for suite, (topology, performance_run) in TOPOLOGIES.items():
        gsm = cases.get((suite, "gsm8k_rule_accuracy"))
        mmlu = cases.get((suite, "mmlu_pro_accuracy"))
        perf = cases.get((suite, performance_run))
        if not any((gsm, mmlu, perf)):
            continue
        missing = [
            name
            for name, path in (("GSM8K", gsm), ("MMLU-Pro", mmlu), ("performance", perf))
            if path is None
        ]
        if missing:
            warnings.append(f"{topology}: missing {', '.join(missing)} case")
            continue
        performance_path = perf / "metrics" / "performance.json"
        if not performance_path.is_file():
            warnings.append(f"{topology}: missing {performance_path.relative_to(run_root)}")
            continue
        statistics = _read_json(performance_path).get("statistics", {})
        rows.append(
            {
                "topology": topology,
                "suite": suite,
                "gsm8k": _accuracy(gsm, "gsm8k"),
                "mmlu_pro": _accuracy(mmlu, "mmlu_pro"),
                "request_throughput_rps": _statistic(
                    statistics, "request_throughput_rps", "value"
                ),
                "ttft_avg_ms": _statistic(statistics, "ttft_ms", "avg"),
                "ttft_p95_ms": _statistic(statistics, "ttft_ms", "p95"),
                "tpot_avg_ms": _statistic(statistics, "tpot_ms", "avg"),
                "tpot_p95_ms": _statistic(statistics, "tpot_ms", "p95"),
            }
        )
    return {
        "schema_version": "1.1",
        "run_id": source.get("run_id") or run_root.name,
        "source": "examples-summary.json",
        "rows": rows,
        "warnings": warnings,
    }


def _number(value: Any, digits: int) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "| Topology | GSM8K | MMLU-Pro | Perf req/s | TTFT avg ms | TTFT p95 ms | TPOT avg ms | TPOT p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['topology']} | {_number(row['gsm8k'], 7)} | "
            f"{_number(row['mmlu_pro'], 7)} | "
            f"{_number(row['request_throughput_rps'], 6)} | "
            f"{_number(row['ttft_avg_ms'], 2)} | "
            f"{_number(row['ttft_p95_ms'], 2)} | "
            f"{_number(row['tpot_avg_ms'], 2)} | "
            f"{_number(row['tpot_p95_ms'], 2)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args(argv)
    report = build_topology_summary(args.run_root)
    if not report["rows"]:
        parser.error("no complete topology results were found")
    json_path = args.run_root / "topology-summary.json"
    markdown_path = args.run_root / "topology-summary.md"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(markdown_path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
