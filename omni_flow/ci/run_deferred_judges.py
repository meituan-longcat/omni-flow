#!/usr/bin/env python3
"""Evaluate retained CI media after the candidate model has been stopped.

This keeps judge latency and judge GPU memory outside candidate performance
measurements while preserving the evaluator contract captured by the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

try:
    from omni_flow.ci.artifacts import find_case_artifacts
    from omni_flow.ci.evaluators import EvaluationContext, evaluate
    from omni_flow.ci.manifest import EvaluatorSpec
    from omni_flow.ci.comparisons.pairwise import run_pairwise_judge
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from omni_flow.ci.artifacts import find_case_artifacts
    from omni_flow.ci.evaluators import EvaluationContext, evaluate
    from omni_flow.ci.manifest import EvaluatorSpec
    from omni_flow.ci.comparisons.pairwise import run_pairwise_judge


KINDS = {
    "vision": "vision_judge",
    "asr": "asr_judge",
    "vision-pairwise": "vision_pairwise_judge",
    "asr-pairwise": "asr_pairwise_judge",
}
PAIRWISE_KINDS = {"vision_pairwise_judge", "asr_pairwise_judge"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    canonical = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _check_result_destination(path: Path, deferred: Path, specs: list[dict[str, Any]]) -> None:
    """Allow retries, but never overwrite another evaluator's retained result."""
    if not path.exists():
        return
    previous = json.loads(path.read_text(encoding="utf-8"))
    contract = previous.get("deferred_contract", {})
    previous_ids = {item.get("id") for item in previous.get("evaluations", [])}
    if (
        previous_ids != {item.get("id") for item in specs}
        or contract.get("request", {}).get("sha256") != _sha256(deferred)
    ):
        raise ValueError(
            f"judge tag already contains results for different evaluators or request: {path}; "
            "use a separate --tag for each --kind and pass all tags to finalization"
        )


def _resolve_manifest(deferred: Path, relative: str) -> Path:
    candidate_relative = Path(relative)
    if candidate_relative.is_absolute() or ".." in candidate_relative.parts:
        raise ValueError(f"retained artifact manifest must be relative: {relative}")
    matches = []
    for parent in deferred.parents:
        candidate = parent / candidate_relative
        if candidate.is_file():
            matches.append(candidate.resolve())
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise ValueError(
            f"retained artifact manifest {relative!r} resolved to {len(matches)} files"
        )
    return matches[0]


def _load_media(
    deferred: Path, payload: dict[str, Any]
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    media: dict[str, list[dict[str, Any]]] = {
        "image": [],
        "audio": [],
        "video": [],
    }
    for relative in payload.get("retained_artifact_manifests", []):
        manifest_path = _resolve_manifest(deferred, relative)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        modality = manifest.get("modality")
        if modality not in media:
            raise ValueError(f"unsupported retained modality: {modality!r}")
        case_dir = deferred.parent.parent.resolve()
        for sample in manifest.get("samples", []):
            sample_path = (case_dir / str(sample.get("path", ""))).resolve()
            if not sample_path.is_relative_to(case_dir):
                raise ValueError(
                    f"retained media escapes case directory: {sample_path}"
                )
            if not sample_path.is_file() or sample_path.is_symlink():
                raise ValueError(
                    f"retained media is missing or not a regular file: {sample_path}"
                )
            if sample_path.stat().st_size != int(sample.get("size_bytes", -1)):
                raise ValueError(f"retained media size changed: {sample_path}")
            if _sha256(sample_path) != sample.get("sha256"):
                raise ValueError(f"retained media hash changed: {sample_path}")
            conditioning_media = sample.get("conditioning_media", [])
            if not isinstance(conditioning_media, list):
                raise ValueError("retained conditioning_media must be a list")
            for item in conditioning_media:
                if not isinstance(item, dict):
                    raise ValueError(
                        "retained conditioning media record must be an object"
                    )
                relative_input = Path(str(item.get("path", "")))
                if (
                    relative_input.is_absolute()
                    or ".." in relative_input.parts
                    or relative_input in {Path(""), Path(".")}
                ):
                    raise ValueError(
                        f"unsafe retained conditioning media path: {relative_input}"
                    )
                input_path = (case_dir / relative_input).resolve()
                if not input_path.is_relative_to(case_dir):
                    raise ValueError(
                        f"retained conditioning media escapes case: {input_path}"
                    )
                if not input_path.is_file() or input_path.is_symlink():
                    raise ValueError(
                        "retained conditioning media is missing or not a regular "
                        f"file: {input_path}"
                    )
                if input_path.stat().st_size != int(item.get("size_bytes", -1)):
                    raise ValueError(
                        f"retained conditioning media size changed: {input_path}"
                    )
                if _sha256(input_path) != item.get("sha256"):
                    raise ValueError(
                        f"retained conditioning media hash changed: {input_path}"
                    )
            media[modality].append(dict(sample))
    return media, sum(len(items) for items in media.values())


def _case_type(case_dir: Path) -> str:
    # A quality/accuracy run may intentionally execute in a perf-level suite
    # so the same requests provide both score and latency evidence. The runner
    # records that authoritative classification beside the case; directory
    # names only describe the selected suite level.
    provenance = case_dir / "provenance.json"
    if provenance.is_file():
        payload = json.loads(provenance.read_text(encoding="utf-8"))
        recorded = payload.get("case_type")
        if recorded in {"accuracy", "functional", "performance"}:
            return str(recorded)
    parts = set(case_dir.parts)
    if "perf" in parts:
        return "performance"
    if "quality" in parts:
        return "accuracy"
    return "functional"


def _candidate_manifest(
    deferred: Path,
    payload: dict[str, Any],
    evaluator_kind: str,
    expected_modality: str,
) -> Path:
    allowed = (
        {"audio"} if evaluator_kind == "asr_pairwise_judge" else {"image", "video"}
    )
    if expected_modality not in allowed:
        raise ValueError(
            f"{evaluator_kind} cannot judge baseline modality {expected_modality!r}"
        )
    matches = []
    for relative in payload.get("retained_artifact_manifests", []):
        path = _resolve_manifest(deferred, relative)
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("modality") == expected_modality:
            matches.append(path)
    if len(matches) != 1:
        raise ValueError(
            f"{evaluator_kind} requires exactly one retained {expected_modality} manifest, "
            f"found {len(matches)}"
        )
    return matches[0]


def _run_pairwise(
    *,
    spec: EvaluatorSpec,
    deferred: Path,
    payload: dict[str, Any],
    case_dir: Path,
    tag: str,
) -> dict[str, Any]:
    baseline = Path(str(spec.baseline_manifest)).expanduser()
    if not baseline.is_absolute():
        baseline = Path.cwd() / baseline
    baseline_payload = json.loads(baseline.read_text(encoding="utf-8"))
    baseline_modality = baseline_payload.get("modality")
    if not isinstance(baseline_modality, str):
        raise ValueError(f"pairwise baseline has no modality: {baseline}")
    candidate = _candidate_manifest(
        deferred,
        payload,
        spec.kind,
        baseline_modality,
    )
    report_path = case_dir / "metrics" / f"{spec.id}-{tag}-pairwise.json"
    report = run_pairwise_judge(
        spec=spec,
        baseline_manifest=baseline,
        candidate_manifest=candidate,
        output_path=report_path,
    )
    score = float(report["candidate_win_rate"])
    media_evaluations = [
        {
            **sample,
            "judge_model": spec.model,
            "judge_model_revision": spec.model_revision,
        }
        for sample in report["samples"]
    ]
    case_type = _case_type(case_dir)
    return {
        "id": spec.id,
        "kind": spec.kind,
        "blocking": spec.blocking,
        "passed": bool(report["passed"]),
        "score": score,
        "expected": {
            "candidate_win_rate": report["thresholds"]["candidate_win_rate"],
        },
        "actual": {
            "candidate_win_rate": report["candidate_win_rate"],
            "candidate_loss_rate": report["candidate_loss_rate"],
            "order_consistency_rate": report["order_consistency_rate"],
            "position_bias": report["position_bias"],
            "decision_counts": report["decision_counts"],
            "vote_counts": report["vote_counts"],
            "diagnostics": report["diagnostics"],
        },
        "case_type": case_type,
        "synthetic": False,
        "accuracy_eligible": case_type == "accuracy",
        "media_evaluations": media_evaluations,
        "pairwise_report": {
            "path": report_path.relative_to(case_dir).as_posix(),
            "sha256": _sha256(report_path),
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    evaluator_kind = KINDS[args.kind]
    cases = []
    artifact_count = 0
    for run_root in args.run_root:
        root = Path(run_root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"run root does not exist: {root}")
        for deferred in find_case_artifacts(root, "metrics/deferred-evaluations.json"):
            payload = json.loads(deferred.read_text(encoding="utf-8"))
            raw_specs = [
                item
                for item in payload.get("evaluators", [])
                if item.get("kind") == evaluator_kind
            ]
            if not raw_specs:
                continue
            result_path = deferred.parent / f"deferred-evaluations-{args.tag}.json"
            _check_result_destination(result_path, deferred, raw_specs)
            media, count = _load_media(deferred, payload)
            artifact_count += count
            specs = []
            for raw in raw_specs:
                selected = dict(raw)
                if selected.get("model_revision") != args.model_revision:
                    raise ValueError(
                        f"judge revision mismatch for {selected.get('id')}: "
                        f"retained={selected.get('model_revision')!r}, "
                        f"requested={args.model_revision!r}"
                    )
                if args.endpoint is not None:
                    selected["endpoint"] = args.endpoint
                if args.protocol is not None:
                    selected["protocol"] = args.protocol
                requested_model = getattr(args, "model", None)
                if requested_model is not None:
                    selected["model"] = requested_model
                specs.append(EvaluatorSpec.model_validate(selected))
            case_dir = deferred.parent.parent
            if evaluator_kind in PAIRWISE_KINDS:
                evaluations = [
                    _run_pairwise(
                        spec=spec,
                        deferred=deferred,
                        payload=payload,
                        case_dir=case_dir,
                        tag=args.tag,
                    )
                    for spec in specs
                ]
                result = {
                    "schema_version": "1.0",
                    "passed": all(
                        item["passed"] or not item["blocking"]
                        for item in evaluations
                    ),
                    "report_only_failures": sum(
                        not item["blocking"] and not item["passed"]
                        for item in evaluations
                    ),
                    "evaluations": evaluations,
                }
            else:
                case_type = _case_type(case_dir)
                result = evaluate(
                    specs,
                    EvaluationContext(
                        case_dir=case_dir,
                        images=media["image"],
                        audio=media["audio"],
                        videos=media["video"],
                        case_type=case_type,
                        accuracy_eligible=case_type == "accuracy",
                        repository_root=Path.cwd(),
                    ),
                )
            effective_evaluators = [spec.model_dump(mode="json") for spec in specs]
            result["deferred_contract"] = {
                "schema_version": "1.0",
                "request": {
                    "path": deferred.relative_to(case_dir).as_posix(),
                    "sha256": _sha256(deferred),
                },
                "evaluators": effective_evaluators,
                "evaluator_sha256": _json_sha256(effective_evaluators),
                "retained_artifact_manifests": [
                    {
                        "path": path.relative_to(case_dir).as_posix(),
                        "sha256": _sha256(path),
                    }
                    for path in (
                        _resolve_manifest(deferred, relative)
                        for relative in payload.get("retained_artifact_manifests", [])
                    )
                ],
                "judge_tag": args.tag,
            }
            _write_json(
                result_path,
                result,
            )
            cases.append(
                {
                    "case": str(case_dir),
                    "passed": result["passed"],
                    "result_sha256": _json_sha256(result),
                    "evaluations": result["evaluations"],
                }
            )
            scores = [(item["id"], item.get("score")) for item in result["evaluations"]]
            print(f"{case_dir}: passed={result['passed']} scores={scores}", flush=True)
    if not cases:
        raise ValueError(f"no deferred {evaluator_kind} cases were found")
    report = {
        "schema_version": "1.0",
        "judge": args.kind,
        "model_revision": args.model_revision,
        "endpoint": args.endpoint,
        "protocol": args.protocol,
        "case_count": len(cases),
        "artifact_count": artifact_count,
        "passed_count": sum(item["passed"] for item in cases),
        "failed_count": sum(not item["passed"] for item in cases),
        "cases": cases,
    }
    _write_json(Path(args.output), report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", required=True)
    parser.add_argument("--kind", choices=sorted(KINDS), required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--protocol")
    parser.add_argument("--model")
    parser.add_argument("--model-revision")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not all((args.endpoint, args.protocol, args.model, args.model_revision)):
        parser.error(
            "online judges require --endpoint, --protocol, --model and --model-revision"
        )
    try:
        report = run(args)
    except Exception as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "case_count",
                    "artifact_count",
                    "passed_count",
                    "failed_count",
                )
            }
        )
    )
    return 0 if report["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
