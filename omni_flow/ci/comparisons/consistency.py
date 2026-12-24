"""Per-sample agreement checks for equivalent deployment topologies."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from ..manifest import AccuracyConsistencySpec


def evaluate_accuracy_consistency(
    spec: AccuracyConsistencySpec,
    result_files: Mapping[str, Path],
) -> dict[str, Any]:
    """Compare immutable sample IDs and scored outputs across deployments.

    A topology is not allowed to omit, duplicate, or silently substitute a
    sample.  References must match exactly.  The configured value fields are
    then compared against the first run, producing both aggregate and
    per-sample evidence.  JSONL is streamed so a larger benchmark does not
    require loading raw response payloads into memory.
    """

    missing_runs = sorted(set(spec.runs) - set(result_files))
    unexpected_runs = sorted(set(result_files) - set(spec.runs))
    if missing_runs or unexpected_runs:
        raise ValueError(
            "accuracy consistency result files do not match declared runs: "
            f"missing={missing_runs}, unexpected={unexpected_runs}"
        )
    records = {
        reference: _load_jsonl(path, sample_id_field=spec.sample_id_field)
        for reference, path in result_files.items()
    }
    for reference, items in records.items():
        if len(items) < spec.minimum_samples:
            raise ValueError(
                f"accuracy consistency run {reference!r} has {len(items)} "
                f"samples; requires at least {spec.minimum_samples}"
            )

    anchor_reference = spec.runs[0]
    anchor = records[anchor_reference]
    anchor_ids = set(anchor)
    comparisons: list[dict[str, Any]] = []
    total_disagreements = 0
    total_compared = 0
    run_scores = {
        reference: _mean_score(
            items,
            field=spec.aggregate_score_field,
            run=reference,
        )
        for reference, items in records.items()
    }
    score_spread = max(run_scores.values()) - min(run_scores.values())
    for reference in spec.runs[1:]:
        candidate = records[reference]
        missing_ids = sorted(anchor_ids - set(candidate))
        extra_ids = sorted(set(candidate) - anchor_ids)
        if missing_ids or extra_ids:
            raise ValueError(
                f"accuracy consistency sample IDs differ for {reference!r}: "
                f"missing={missing_ids[:20]}, extra={extra_ids[:20]}"
            )
        disagreements: list[dict[str, Any]] = []
        for sample_id in sorted(anchor_ids):
            expected = anchor[sample_id]
            observed = candidate[sample_id]
            expected_reference = _field(expected, spec.reference_field)
            observed_reference = _field(observed, spec.reference_field)
            if expected_reference != observed_reference:
                raise ValueError(
                    "accuracy consistency reference changed for sample "
                    f"{sample_id!r}: {anchor_reference!r} != {reference!r}"
                )
            mismatched_fields = [
                field
                for field in spec.value_fields
                if _canonical(_field(expected, field))
                != _canonical(_field(observed, field))
            ]
            if mismatched_fields:
                disagreements.append(
                    {
                        "sample_id": sample_id,
                        "fields": mismatched_fields,
                        "anchor": {
                            field: _field(expected, field)
                            for field in mismatched_fields
                        },
                        "candidate": {
                            field: _field(observed, field)
                            for field in mismatched_fields
                        },
                    }
                )
        count = len(disagreements)
        rate = count / len(anchor_ids) if anchor_ids else 1.0
        per_sample_passed = rate <= spec.max_disagreement_rate
        score_delta = abs(run_scores[reference] - run_scores[anchor_reference])
        comparison_passed = (
            score_delta <= spec.max_score_spread
            if spec.comparison_mode == "aggregate_score"
            else per_sample_passed
        )
        comparisons.append(
            {
                "anchor_run": anchor_reference,
                "candidate_run": reference,
                "sample_count": len(anchor_ids),
                "disagreement_count": count,
                "disagreement_rate": rate,
                "per_sample_passed": per_sample_passed,
                "anchor_score": run_scores[anchor_reference],
                "candidate_score": run_scores[reference],
                "score_delta": score_delta,
                "passed": comparison_passed,
                "disagreements": disagreements,
            }
        )
        total_disagreements += count
        total_compared += len(anchor_ids)

    return {
        "schema_version": "1.0",
        "id": spec.id,
        "bootstrap_only": spec.bootstrap_only,
        "runs": list(spec.runs),
        "sample_count": len(anchor_ids),
        "minimum_samples": spec.minimum_samples,
        "comparison_mode": spec.comparison_mode,
        "value_fields": list(spec.value_fields),
        "max_disagreement_rate": spec.max_disagreement_rate,
        "aggregate_score_field": spec.aggregate_score_field,
        "max_score_spread": spec.max_score_spread,
        "run_scores": run_scores,
        "score_spread": score_spread,
        "disagreement_count": total_disagreements,
        "compared_values": total_compared,
        "passed": bool(comparisons)
        and all(item["passed"] for item in comparisons)
        and (
            score_spread <= spec.max_score_spread
            if spec.comparison_mode == "aggregate_score"
            else True
        ),
        "comparisons": comparisons,
    }


def _load_jsonl(path: Path, *, sample_id_field: str) -> dict[str, dict[str, Any]]:
    source = Path(path)
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(f"accuracy consistency result is missing: {source}")
    records: dict[str, dict[str, Any]] = {}
    with source.open("r", encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSONL at {source}:{line_number}: {error}"
                ) from error
            if not isinstance(value, dict):
                raise ValueError(
                    f"accuracy result {source}:{line_number} is not an object"
                )
            if value.get("pass_index", 0) not in (0, None):
                continue
            sample_id = _field(value, sample_id_field)
            if not isinstance(sample_id, (str, int)) or isinstance(sample_id, bool):
                raise ValueError(
                    f"accuracy result {source}:{line_number} has invalid sample ID"
                )
            key = str(sample_id)
            if key in records:
                raise ValueError(
                    f"accuracy result {source} has duplicate sample ID {key!r}"
                )
            records[key] = value
    if not records:
        raise ValueError(f"accuracy consistency result is empty: {source}")
    return records


def _mean_score(
    records: Mapping[str, Mapping[str, Any]], *, field: str, run: str
) -> float:
    values: list[float] = []
    for sample_id, record in records.items():
        value = _field(record, field)
        if isinstance(value, bool):
            values.append(float(value))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(
                    f"accuracy consistency score is non-finite for {run!r} "
                    f"sample {sample_id!r}"
                )
            values.append(numeric)
        else:
            raise ValueError(
                f"accuracy consistency score field {field!r} for {run!r} "
                f"sample {sample_id!r} is not numeric or boolean"
            )
    return sum(values) / len(values)


def _field(value: Mapping[str, Any], dotted: str) -> Any:
    selected: Any = value
    for part in dotted.split("."):
        if not isinstance(selected, Mapping) or part not in selected:
            raise ValueError(f"accuracy result is missing required field {dotted!r}")
        selected = selected[part]
    return selected


def _canonical(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("accuracy result contains a non-finite value")
        return 0.0 if value == 0 else value
    if isinstance(value, list):
        return tuple(_canonical(item) for item in value)
    if isinstance(value, Mapping):
        return tuple(
            (str(key), _canonical(item))
            for key, item in sorted(value.items(), key=lambda entry: str(entry[0]))
        )
    return value
