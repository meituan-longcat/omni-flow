#!/usr/bin/env python3
"""Compare C4 VLA action tensors with a sample-aligned baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


class ActionABError(ValueError):
    """Action A/B inputs are incomplete, misaligned, or numerically invalid."""


def _canonical_hash(actions: list[list[float]]) -> str:
    encoded = json.dumps(actions, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _actions(value: Any, *, label: str) -> list[list[float]]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(row, list) and row for row in value)
    ):
        raise ActionABError(f"{label} actions must have non-empty shape [T,D]")
    width = len(value[0])
    result = []
    for row in value:
        if len(row) != width:
            raise ActionABError(f"{label} actions are ragged")
        converted = []
        for item in row:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ActionABError(f"{label} actions contain a non-number")
            number = float(item)
            if not math.isfinite(number):
                raise ActionABError(f"{label} actions contain NaN or infinity")
            converted.append(number)
        result.append(converted)
    return result


def _similarity(
    expected: list[list[float]], actual: list[list[float]]
) -> tuple[float, float, float]:
    if len(expected) != len(actual) or len(expected[0]) != len(actual[0]):
        raise ActionABError("candidate action shape differs from baseline")
    first = [item for row in expected for item in row]
    second = [item for row in actual for item in row]
    differences = [abs(left - right) for left, right in zip(first, second)]
    dot = sum(left * right for left, right in zip(first, second))
    first_norm = math.sqrt(sum(value * value for value in first))
    second_norm = math.sqrt(sum(value * value for value in second))
    cosine = (
        dot / (first_norm * second_norm)
        if first_norm and second_norm
        else float(first == second)
    )
    return cosine, sum(differences) / len(differences), max(differences)


def _comparison_actions(
    actions: list[list[float]], normalization: Any, *, label: str
) -> list[list[float]]:
    if normalization is None:
        return actions
    if not isinstance(normalization, dict):
        raise ActionABError(
            f"{label} comparison_normalization must be an object"
        )
    mode = str(normalization.get("mode") or "").lower()
    if mode != "mean_std":
        raise ActionABError(
            f"unsupported baseline comparison normalization mode: {mode!r}"
        )
    width = len(actions[0])
    mean = normalization.get("mean")
    std = normalization.get("std")
    if (
        not isinstance(mean, list)
        or not isinstance(std, list)
        or len(mean) != width
        or len(std) != width
    ):
        raise ActionABError(
            f"{label} comparison mean/std must match the action width"
        )
    try:
        mean = [float(value) for value in mean]
        std = [float(value) for value in std]
    except (TypeError, ValueError) as exc:
        raise ActionABError(f"{label} comparison mean/std must be numeric") from exc
    if not all(math.isfinite(value) for value in (*mean, *std)):
        raise ActionABError(f"{label} comparison mean/std must be finite")
    if any(abs(value) < 1e-8 for value in std):
        raise ActionABError(f"{label} comparison std must be non-zero")
    return [
        [(value - mean[index]) / std[index] for index, value in enumerate(row)]
        for row in actions
    ]


def _candidate_path(request_dir: Path, candidate_file: str) -> Path:
    relative = Path(candidate_file)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ActionABError(f"invalid candidate action file: {candidate_file!r}")
    return (request_dir / relative).resolve(strict=True)


def capture(
    stress_report: Path, baseline_path: Path, *, candidate_file: str = "result.json"
) -> dict[str, Any]:
    stress = json.loads(stress_report.read_text(encoding="utf-8"))
    if not stress.get("passed") or stress.get("concurrency") != 4:
        raise ActionABError("baseline candidate must be a passed C4 stress report")
    results = sorted(
        stress.get("results") or [], key=lambda item: int(item["request_id"])
    )
    if len(results) != 4 or [int(item["request_id"]) for item in results] != list(
        range(4)
    ):
        raise ActionABError("baseline candidate must contain dense sample IDs 0..3")
    if baseline_path.exists() or baseline_path.is_symlink():
        raise ActionABError(f"refusing to overwrite action baseline: {baseline_path}")
    samples = []
    for result in results:
        sample_id = str(result["request_id"])
        request_dir = Path(result["request_dir"]).resolve(strict=True)
        prompt = (request_dir / "prompt.txt").read_text(encoding="utf-8").strip()
        if not prompt:
            raise ActionABError(f"empty prompt for sample {sample_id}")
        payload = json.loads(
            _candidate_path(request_dir, candidate_file).read_text(encoding="utf-8")
        )
        actions = _actions(payload.get("actions"), label=f"candidate {sample_id}")
        samples.append(
            {
                "sample_id": sample_id,
                "prompt": prompt,
                "shape": [len(actions), len(actions[0])],
                "action_sha256": _canonical_hash(actions),
                "actions": actions,
            }
        )
    if len({item["prompt"] for item in samples}) != 4:
        raise ActionABError("baseline candidate prompts must be distinct")
    baseline = {
        "schema_version": "1.0",
        "kind": "action_tensor_ab_baseline",
        "sample_count": 4,
        "concurrency": 4,
        "samples": samples,
    }
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = baseline_path.with_name(f".{baseline_path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, baseline_path)
    return {
        "schema_version": "1.0",
        "kind": "action_tensor_ab_baseline_capture",
        "passed": True,
        "score": 1.0,
        "sample_count": 4,
        "concurrency": 4,
        "baseline": str(baseline_path.resolve()),
        "baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
    }


def compare(
    stress_report: Path,
    baseline_path: Path,
    *,
    minimum_cosine: float,
    maximum_mae: float,
    minimum_pass_ratio: float = 1.0,
    candidate_file: str = "result.json",
) -> dict[str, Any]:
    if not 0.0 < minimum_pass_ratio <= 1.0:
        raise ActionABError("minimum pass ratio must be in (0, 1]")
    stress = json.loads(stress_report.read_text(encoding="utf-8"))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not stress.get("passed") or stress.get("concurrency") != 4:
        raise ActionABError("candidate must be a passed C4 stress report")
    candidate_results = sorted(
        stress["results"], key=lambda item: int(item["request_id"])
    )
    baseline_samples = baseline.get("samples")
    comparison_normalization = baseline.get("comparison_normalization")
    comparison_space = (
        "normalized" if comparison_normalization is not None else "raw"
    )
    if not isinstance(baseline_samples, list) or not baseline_samples:
        raise ActionABError("baseline and candidate sample counts differ")
    has_sustained = any(
        item.get("template_request_id") is not None or item.get("pass_index") is not None
        for item in candidate_results
    )
    if not has_sustained and len(baseline_samples) != len(candidate_results):
        raise ActionABError("baseline and candidate sample counts differ")
    if has_sustained and len(candidate_results) < len(baseline_samples):
        raise ActionABError("sustained candidate has fewer results than baseline samples")
    baseline_by_id = {str(ref.get("sample_id")): ref for ref in baseline_samples}
    comparisons = []
    by_pass: dict[int, list[bool]] = {}
    by_template: dict[str, list[bool]] = {}
    for result in candidate_results:
        sample_id = str(result["request_id"])
        pass_index = int(result.get("pass_index") or 0)
        template_id = str(
            result["template_request_id"]
            if result.get("template_request_id") is not None
            else result["request_id"]
        )
        reference = baseline_by_id.get(template_id)
        if reference is None or (not has_sustained and str(reference.get("sample_id")) != sample_id):
            raise ActionABError("baseline sample IDs are not aligned")
        request_dir = Path(result["request_dir"])
        prompt = (request_dir / "prompt.txt").read_text(encoding="utf-8").strip()
        if reference.get("prompt") != prompt:
            raise ActionABError(f"prompt changed for sample {sample_id} (template {template_id})")
        candidate_payload = json.loads(
            _candidate_path(request_dir, candidate_file).read_text(encoding="utf-8")
        )
        expected = _actions(reference.get("actions"), label=f"baseline {sample_id}")
        actual = _actions(
            candidate_payload.get("actions"), label=f"candidate {sample_id}"
        )
        expected_for_comparison = _comparison_actions(
            expected,
            comparison_normalization,
            label=f"baseline {sample_id}",
        )
        actual_for_comparison = _comparison_actions(
            actual,
            comparison_normalization,
            label=f"candidate {sample_id}",
        )
        cosine, mae, max_error = _similarity(
            expected_for_comparison, actual_for_comparison
        )
        passed = cosine >= minimum_cosine and mae <= maximum_mae
        by_pass.setdefault(pass_index, []).append(passed)
        by_template.setdefault(template_id, []).append(passed)
        comparisons.append(
            {
                "sample_id": sample_id,
                **(
                    {"template_sample_id": template_id, "pass_index": pass_index}
                    if has_sustained
                    else {}
                ),
                "prompt": prompt,
                "shape": [len(actual), len(actual[0])],
                "comparison_space": comparison_space,
                "baseline_sha256": _canonical_hash(expected),
                "candidate_sha256": _canonical_hash(actual),
                "cosine_similarity": cosine,
                "mae": mae,
                "max_absolute_error": max_error,
                "passed": passed,
            }
        )
    raw_sample_score = sum(item["passed"] for item in comparisons) / len(comparisons)
    if has_sustained:
        missing_templates = [
            tpl_id for tpl_id in sorted(baseline_by_id) if tpl_id not in by_template
        ]
        if missing_templates:
            raise ActionABError(
                f"sustained candidate missing baseline templates: {missing_templates}"
            )
        template_pass_rates = {
            tpl_id: sum(by_template[tpl_id]) / len(by_template[tpl_id])
            for tpl_id in sorted(baseline_by_id)
        }
        score = sum(template_pass_rates.values()) / len(template_pass_rates)
    else:
        score = raw_sample_score
    output = {
        "schema_version": "1.0",
        "kind": "action_tensor_ab",
        "passed": score >= minimum_pass_ratio,
        "score": score,
        "sample_count": len(comparisons),
        "concurrency": 4,
        "minimum_cosine": minimum_cosine,
        "maximum_mae": maximum_mae,
        "minimum_pass_ratio": minimum_pass_ratio,
        "comparison_space": comparison_space,
        "comparisons": comparisons,
    }
    if has_sustained:
        expected_per_pass = len(baseline_samples)
        pass_scores = {
            p: sum(vals) / len(vals) for p, vals in sorted(by_pass.items()) if vals
        }
        complete_pass_scores = {
            pass_idx: sum(vals) / len(vals)
            for pass_idx, vals in sorted(by_pass.items())
            if len(vals) == expected_per_pass
        }
        scoring_passes = complete_pass_scores or pass_scores
        output["concurrent_correctness"] = {
            "template_sample_count": len(baseline_samples),
            "pass_count": len(pass_scores),
            "complete_pass_count": len(complete_pass_scores),
            "first_pass_score": pass_scores.get(0),
            "min_pass_score": min(scoring_passes.values()) if scoring_passes else None,
            "final_pass_score": scoring_passes[max(scoring_passes)] if scoring_passes else None,
            "overall_score": score,
            "raw_sample_score": raw_sample_score,
            "template_pass_rates": template_pass_rates,
            "min_cosine": min(item["cosine_similarity"] for item in comparisons),
            "max_mae": max(item["mae"] for item in comparisons),
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress-report", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--minimum-cosine", type=float, default=0.999)
    parser.add_argument("--maximum-mae", type=float, default=0.01)
    parser.add_argument("--minimum-pass-ratio", type=float, default=1.0)
    parser.add_argument("--candidate-file", default="result.json")
    parser.add_argument("--mode", choices=("compare", "capture"), default="compare")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (
        capture(
            args.stress_report,
            args.baseline,
            candidate_file=args.candidate_file,
        )
        if args.mode == "capture"
        else compare(
            args.stress_report,
            args.baseline,
            minimum_cosine=args.minimum_cosine,
            maximum_mae=args.maximum_mae,
            minimum_pass_ratio=args.minimum_pass_ratio,
            candidate_file=args.candidate_file,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
