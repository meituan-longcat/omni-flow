"""Pluggable, model-agnostic evaluators for CI benchmark cases."""

from __future__ import annotations

import base64
import errno
import hashlib
import importlib
import io
import json
import math
import mimetypes
import os
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .manifest import AccuracyToleranceSpec, EvaluatorSpec
from .media import MediaValidationError, sample_video_frames
from .quality import character_error_rate, word_error_rate


from omni_flow.utils.client import batch as native_client
from omni_flow.utils.client import sync_http as http_native


@dataclass
class EvaluationContext:
    case_dir: Path
    text: str = ""
    images: list[dict[str, Any]] = field(default_factory=list)
    audio: list[dict[str, Any]] = field(default_factory=list)
    videos: list[dict[str, Any]] = field(default_factory=list)
    expected: dict[str, Any] = field(default_factory=dict)
    asset_ids: list[str] = field(default_factory=list)
    case_type: str = "functional"
    synthetic: bool = False
    # None preserves the evaluator API's historical standalone inference.
    # Production runner paths always pass the coverage-derived decision.
    accuracy_eligible: bool | None = None
    baseline_scores: dict[str, float] = field(default_factory=dict)
    # Explicit root for repository-owned conditioning media.  Direct evaluator
    # tests can override it; production defaults to OMNI_CI_REPO_ROOT/the
    # checkout containing this module.  Paths from a model response are never
    # accepted here.
    repository_root: Path | None = None


class Evaluator(Protocol):
    def __call__(
        self, spec: EvaluatorSpec, context: EvaluationContext
    ) -> dict[str, Any]: ...


_EVALUATORS: dict[str, Evaluator] = {}
_EVALUATOR_MODULES: dict[str, str] = {}


def register_evaluator(kind: str, evaluator: Evaluator | None = None):
    """Register an evaluator directly or use as a decorator."""

    def decorate(function: Evaluator) -> Evaluator:
        if kind in _EVALUATORS:
            raise ValueError(f"evaluator {kind!r} is already registered")
        _EVALUATORS[kind] = function
        _EVALUATOR_MODULES[kind] = function.__module__
        return function

    return decorate(evaluator) if evaluator is not None else decorate


def load_evaluator_plugins(modules: list[str]) -> None:
    for module in modules:
        importlib.import_module(module)


def evaluator_module(kind: str) -> str | None:
    """Return the implementation module recorded at evaluator registration."""
    return _EVALUATOR_MODULES.get(kind)


def evaluate(
    specs: list[EvaluatorSpec],
    context: EvaluationContext,
) -> dict[str, Any]:
    results = []
    accuracy_eligible = (
        context.case_type == "accuracy" and not context.synthetic
        if context.accuracy_eligible is None
        else bool(context.accuracy_eligible)
    )
    for spec in specs:
        try:
            evaluator = _EVALUATORS.get(spec.kind)
            if evaluator is None:
                raise ValueError(
                    f"unknown evaluator kind {spec.kind!r}; load a module through runtime.evaluator_plugins"
                )
            result = evaluator(spec, context)
            score = result.get("score")
            tolerance = evaluate_accuracy_tolerance(
                score,
                spec.tolerance,
                baseline=context.baseline_scores.get(spec.id),
            )
            passed = bool(result.get("passed", True)) and tolerance["passed"]
            results.append(
                {
                    "id": spec.id,
                    "kind": spec.kind,
                    "blocking": spec.blocking,
                    "passed": passed,
                    "score": score,
                    "tolerance": tolerance,
                    "expected": result.get("expected", context.expected),
                    "actual": result.get("actual"),
                    "asset_ids": list(context.asset_ids),
                    "case_type": context.case_type,
                    "synthetic": context.synthetic,
                    "accuracy_eligible": accuracy_eligible,
                    **{
                        key: value
                        for key, value in result.items()
                        if key not in {"passed", "score", "expected", "actual"}
                    },
                }
            )
        except Exception as error:
            results.append(
                {
                    "id": spec.id,
                    "kind": spec.kind,
                    "blocking": spec.blocking,
                    "passed": False,
                    "score": None,
                    "error": str(error),
                    "expected": context.expected,
                    "actual": None,
                    "asset_ids": list(context.asset_ids),
                    "case_type": context.case_type,
                    "synthetic": context.synthetic,
                    "accuracy_eligible": accuracy_eligible,
                }
            )
    blocking_failed = [
        item for item in results if item["blocking"] and not item["passed"]
    ]
    return {
        "schema_version": "1.0",
        "passed": not blocking_failed,
        "report_only_failures": sum(
            not item["blocking"] and not item["passed"] for item in results
        ),
        "evaluations": results,
    }


def evaluate_accuracy_tolerance(
    score: float | int | None,
    tolerance: AccuracyToleranceSpec,
    *,
    baseline: float | None = None,
    require_checks: bool = False,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    if score is None:
        return {"passed": False, "checks": [], "reason": "evaluator returned no score"}
    if isinstance(score, bool):
        return {"passed": False, "checks": [], "reason": "evaluator score is boolean"}
    current = float(score)
    if not math.isfinite(current):
        return {
            "passed": False,
            "checks": [],
            "reason": "evaluator score is not finite",
        }
    if baseline is not None and not math.isfinite(float(baseline)):
        return {
            "passed": False,
            "checks": [],
            "reason": "accuracy baseline is not finite",
        }
    direction = getattr(tolerance, "direction", "higher")
    lower_is_better = direction == "lower"
    if tolerance.absolute_floor is not None:
        checks.append(
            {
                "name": "absolute_floor",
                "limit": tolerance.absolute_floor,
                "actual": current,
                "passed": current >= tolerance.absolute_floor,
            }
        )
    absolute_ceiling = getattr(tolerance, "absolute_ceiling", None)
    if absolute_ceiling is not None:
        checks.append(
            {
                "name": "absolute_ceiling",
                "limit": absolute_ceiling,
                "actual": current,
                "passed": current <= absolute_ceiling,
            }
        )
    if baseline is not None and tolerance.max_absolute_drop_pp is not None:
        drop_pp = (
            (current - baseline) * 100.0
            if lower_is_better
            else (baseline - current) * 100.0
        )
        checks.append(
            {
                "name": "max_absolute_drop_pp",
                "limit": tolerance.max_absolute_drop_pp,
                "actual": drop_pp,
                "passed": drop_pp <= tolerance.max_absolute_drop_pp,
            }
        )
    if baseline is not None and tolerance.max_relative_regression is not None:
        if lower_is_better:
            regression = (
                (current - baseline) / abs(baseline)
                if baseline
                else (0.0 if current <= 0 else 1.0)
            )
        else:
            regression = (
                (baseline - current) / abs(baseline)
                if baseline
                else (0.0 if current >= 0 else 1.0)
            )
        checks.append(
            {
                "name": "max_relative_regression",
                "limit": tolerance.max_relative_regression,
                "actual": regression,
                "passed": regression <= tolerance.max_relative_regression,
            }
        )
    if require_checks and not checks:
        return {
            "passed": False,
            "checks": [],
            "baseline": baseline,
            "direction": direction,
            "reason": "blocking accuracy evaluator has no active tolerance checks",
        }
    return {
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
        "baseline": baseline,
        "direction": direction,
    }


@register_evaluator("direct_score")
def direct_score(spec: EvaluatorSpec, context: EvaluationContext) -> dict[str, Any]:
    metric = spec.metric or "exact_match"
    expected = _reference(spec, context)
    actual: Any = context.text
    score: float
    error_rate: float | None = None
    if spec.result_path:
        path = _resolve_case_path(context.case_dir, spec.result_path)
        value = json.loads(path.read_text(encoding="utf-8"))
        actual = _nested(value, spec.score_field)
    if metric == "strict_exact":
        score = float(str(actual) == str(expected))
    elif metric == "exact_match":
        score = float(_normalize(str(actual)) == _normalize(str(expected)))
    elif metric == "contains":
        score = float(_normalize(str(expected)) in _normalize(str(actual)))
    elif metric == "affirmative_contains":
        score = float(_affirmative_contains(str(expected), str(actual)))
    elif metric == "classification":
        answers = list(spec.acceptable_answers)
        if expected is not None and str(expected).strip():
            answers.append(str(expected))
        score = float(_classification_match(answers, str(actual)))
    elif metric in {"wer", "cer"}:
        measure = word_error_rate if metric == "wer" else character_error_rate
        error_rate = measure(str(expected), str(actual))
        score = max(0.0, 1.0 - error_rate)
    elif metric == "numeric":
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            raise ValueError(f"score field {spec.score_field!r} is not numeric")
        score = float(actual)
        if not math.isfinite(score):
            raise ValueError(f"score field {spec.score_field!r} is not finite")
    else:
        raise ValueError(f"unsupported direct_score metric: {metric}")
    result = {"score": score, "metric": metric, "expected": expected, "actual": actual}
    if error_rate is not None:
        result["error_rate"] = error_rate
    return result


@register_evaluator("vision_judge")
def vision_judge(spec: EvaluatorSpec, context: EvaluationContext) -> dict[str, Any]:
    jobs: list[dict[str, Any]] = []
    for record in context.images:
        jobs.append(
            {
                "modality": "image",
                "record": record,
                "request_paths": [_record_path(context.case_dir, record)],
            }
        )
    for record in context.videos:
        frames = [
            _record_path(context.case_dir, item)
            for item in record.get("sampled_frames", [])[: spec.sample_size]
        ]
        jobs.append(
            {
                "modality": "video",
                "record": record,
                "request_paths": frames,
            }
        )
    if not jobs:
        raise ValueError("vision judge has no image or sampled video frame")
    selected = jobs if spec.all_media else jobs[: spec.sample_size]
    base_prompt = spec.prompt or (
        "Judge whether the generated media satisfies the expected result and input prompt. "
        "Return only JSON with score from 0 to 1 and a concise reason."
    )
    reference = _reference(spec, context)
    dimensions = list(spec.quality_dimensions)
    dimension_prompt = ""
    if dimensions:
        dimension_prompt = (
            "\nScore every required dimension independently from 0 to 1: "
            + ", ".join(dimensions)
            + ". Return only JSON shaped as "
            '{"dimensions":{"<name>":0.0},"score":0.0,"reason":"..."}. '
            "The aggregate score must be the weakest required dimension."
        )
    prompt = (
        base_prompt
        + f"\nExpected: {json.dumps(reference, ensure_ascii=False)}"
        + dimension_prompt
    )
    for job in jobs:
        record = job["record"]
        sample_reference = record.get("reference")
        if not isinstance(sample_reference, str) or not sample_reference.strip():
            sample_reference = reference
        sample_prompt = record.get("prompt")
        input_prompt = (
            f"\nInput prompt: {json.dumps(sample_prompt, ensure_ascii=False)}"
            if isinstance(sample_prompt, str) and sample_prompt.strip()
            else ""
        )
        job["judge_prompt"] = (
            base_prompt
            + input_prompt
            + f"\nExpected: {json.dumps(sample_reference, ensure_ascii=False)}"
            + dimension_prompt
        )
    conditioning_content, conditioning_records = _conditioning_media(spec, context)

    def prepare(job: dict[str, Any]):
        job_prompt = str(job.get("judge_prompt", prompt))
        request_paths = job["request_paths"]
        sample_conditioning_content, sample_conditioning_records = (
            _record_conditioning_media(
                job["record"], context, sample_size=spec.sample_size
            )
        )
        job_conditioning_content = (
            conditioning_content + sample_conditioning_content
        )
        job_conditioning_records = (
            conditioning_records + sample_conditioning_records
        )
        candidate_content: list[dict[str, Any]] = []
        if not request_paths and job["modality"] == "video":
            # Deferred judging authenticates the retained MP4 itself.  Its
            # canonical storyboard PNGs are deliberately not part of that
            # retained manifest, so rebuild the bounded storyboard from the
            # authenticated video instead of trusting unauthenticated sidecars.
            candidate_content = _judge_media_content(
                _record_path(context.case_dir, job["record"]),
                sample_size=spec.sample_size,
            )
        if not request_paths and not candidate_content:
            raise ValueError("video judge has no sampled frame")
        content = [{"type": "text", "text": job_prompt}]
        if job_conditioning_content:
            content.append(
                {
                    "type": "text",
                    "text": "Conditioning/source media (preserve all content not explicitly edited):",
                }
            )
            content.extend(job_conditioning_content)
        content.append(
            {
                "type": "text",
                "text": "Candidate generated media to evaluate:",
            }
        )
        for path in request_paths:
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            candidate_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{encoded}"},
                }
            )
        sample_count = _image_content_count(candidate_content)
        if job["modality"] == "video":
            candidate_content = _chronological_video_content(candidate_content)
        content.extend(candidate_content)
        request = _judge_request_spec(spec, [{"role": "user", "content": content}])
        def evaluate_response(value):
            output = _judge_response_text(value)
            parsed = _judge_json(output, required_dimensions=dimensions)
            return {
                "score": float(parsed["score"]),
                "actual": parsed,
                "response_summary": _response_summary(output),
                "sample_count": sample_count,
                "quality_dimensions": dimensions,
                "conditioning_media": job_conditioning_records,
            }
        return request, evaluate_response

    media_evaluations = _run_media_judges(spec, selected, prompt=prompt, prepare=prepare,
        directory=context.case_dir/"metrics"/"native_judges"/uuid.uuid4().hex)
    return _aggregate_media_judgements(
        spec,
        media_evaluations,
        discovered_count=len(jobs),
        expected=reference,
    )


def _conditioning_media(
    spec: EvaluatorSpec,
    context: EvaluationContext,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Materialize explicitly declared, repository/run-owned judge inputs.

    Generated output discovery intentionally excludes input fixtures.  Edit
    quality, however, cannot be evaluated from the candidate alone.  This
    helper admits only manifest-declared relative paths below the current case
    or repository root, rejects symlinks, and converts a bounded set of video
    frames to image payloads for OpenAI-compatible vision judges.
    """

    if not spec.conditioning_media:
        return [], []
    repository_root = (
        context.repository_root
        or Path(
            os.environ.get("OMNI_CI_REPO_ROOT", Path(__file__).resolve().parents[2])
        )
    ).resolve()
    case_root = context.case_dir.resolve()
    content: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for label in spec.conditioning_media:
        relative = Path(label)
        candidates = (case_root / relative, repository_root / relative)
        selected: Path | None = None
        for candidate in candidates:
            if candidate.is_symlink():
                raise ValueError(f"conditioning media must not be a symlink: {label}")
            try:
                resolved = candidate.resolve(strict=True)
            except (FileNotFoundError, OSError):
                continue
            if not resolved.is_file() or not any(
                _is_relative_to(resolved, root) for root in (case_root, repository_root)
            ):
                continue
            selected = resolved
            break
        if selected is None:
            raise FileNotFoundError(f"conditioning media not found: {label}")
        media_content = _judge_media_content(selected, sample_size=spec.sample_size)
        if not media_content:
            raise ValueError(f"conditioning media produced no judge input: {label}")
        content.extend(media_content)
        records.append(
            {
                "path": label,
                "sha256": _sha256_file(selected),
                "mime_type": mimetypes.guess_type(selected.name)[0]
                or "application/octet-stream",
                "sample_count": _image_content_count(media_content),
            }
        )
    return content, records


def _record_conditioning_media(
    record: dict[str, Any],
    context: EvaluationContext,
    *,
    sample_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load authenticated, sample-specific inputs retained by edit benchmarks."""

    declared = record.get("conditioning_media", [])
    if not declared:
        return [], []
    if not isinstance(declared, list):
        raise ValueError("sample conditioning_media must be a list")
    case_root = context.case_dir.resolve()
    content: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for item in declared:
        if not isinstance(item, dict):
            raise ValueError("sample conditioning media record must be an object")
        relative = Path(str(item.get("path", "")))
        if relative.is_absolute() or ".." in relative.parts or relative in {
            Path(""),
            Path("."),
        }:
            raise ValueError(f"unsafe sample conditioning media path: {relative}")
        candidate = case_root / relative
        if candidate.is_symlink():
            raise ValueError(
                f"sample conditioning media must not be a symlink: {relative}"
            )
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(case_root)
        if not resolved.is_file():
            raise ValueError(
                f"sample conditioning media is not a regular file: {relative}"
            )
        actual_hash = _sha256_file(resolved)
        if item.get("sha256") != actual_hash:
            raise ValueError(f"sample conditioning media hash mismatch: {relative}")
        if item.get("size_bytes") != resolved.stat().st_size:
            raise ValueError(f"sample conditioning media size mismatch: {relative}")
        media_content = _judge_media_content(resolved, sample_size=sample_size)
        if not media_content:
            raise ValueError(
                f"sample conditioning media produced no judge input: {relative}"
            )
        content.extend(media_content)
        records.append(
            {
                "path": relative.as_posix(),
                "sha256": actual_hash,
                "mime_type": mimetypes.guess_type(resolved.name)[0]
                or "application/octet-stream",
                "sample_count": _image_content_count(media_content),
            }
        )
    return content, records


def _judge_media_content(path: Path, *, sample_size: int) -> list[dict[str, Any]]:
    suffix = path.suffix.casefold()
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return [
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{encoded}"},
            }
        ]
    if suffix not in {".mp4", ".mov", ".mkv", ".webm"}:
        raise ValueError(f"unsupported conditioning media type: {path.suffix}")
    try:
        from PIL import Image
    except ImportError as error:
        raise ValueError("video conditioning requires imageio and Pillow") from error
    try:
        sampled = sample_video_frames(path, sample_size=sample_size)
    except MediaValidationError as error:
        raise ValueError(
            f"conditioning video is not decodable: {path}: {error}"
        ) from error
    content = []
    for _, frame in sampled.frames:
        buffer = io.BytesIO()
        Image.fromarray(frame).convert("RGB").save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            }
        )
    return content


def _image_content_count(content: list[dict[str, Any]]) -> int:
    """Count visual samples without treating temporal labels as samples."""

    return sum(item.get("type") == "image_url" for item in content)


def _chronological_video_content(
    images: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Label ordered storyboard images so a multimodal judge sees time."""

    count = _image_content_count(images)
    if not count:
        return images
    content: list[dict[str, Any]] = []
    position = 0
    last_position = max(0, count - 1)
    for item in images:
        if item.get("type") == "image_url":
            progress = 0.0 if last_position == 0 else position / last_position
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"Chronological video frame {position + 1}/{count} "
                        f"({progress:.1%} elapsed):"
                    ),
                }
            )
            position += 1
        content.append(item)
    return content


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@register_evaluator("asr_judge")
def asr_judge(spec: EvaluatorSpec, context: EvaluationContext) -> dict[str, Any]:
    if not context.audio:
        raise ValueError("ASR judge has no canonical audio")
    static_reference = str(_reference(spec, context))
    metric = spec.metric or "wer"
    if metric not in {"wer", "cer", "bilingual_wer_cer", "transcript_nonempty"}:
        raise ValueError(f"unsupported ASR metric: {metric}")
    if (
        metric in {"wer", "cer", "bilingual_wer_cer"}
        and spec.reference_mode == "static"
        and spec.asr_reference_mode != "artifact"
        and not static_reference.strip()
    ):
        raise ValueError(f"ASR metric {metric} requires a non-empty reference")
    def artifact_reference(record: dict[str, Any]) -> str:
        retained = record.get("reference")
        if isinstance(retained, str) and retained.strip():
            return retained.strip()
        source_path = record.get("source_path")
        if not isinstance(source_path, str) or not source_path:
            raise ValueError("artifact ASR reference has no source_path")
        source_media = _resolve_case_path(context.case_dir, source_path)
        reference_path = source_media.parent / "reference.txt"
        if reference_path.is_symlink() or not reference_path.is_file():
            raise ValueError(
                f"artifact ASR reference is missing: {reference_path}"
            )
        value = reference_path.read_text(encoding="utf-8").strip()
        if not value:
            raise ValueError(f"artifact ASR reference is empty: {reference_path}")
        return value

    jobs = []
    for record in context.audio:
        reference = (
            artifact_reference(record)
            if spec.asr_reference_mode == "artifact"
            else record.get("reference")
            if spec.reference_mode == "per_media"
            else static_reference
        )
        if metric != "transcript_nonempty" and (
            not isinstance(reference, str) or not reference.strip()
        ):
            raise ValueError(
                f"retained audio {record.get('path')!r} has no per-media reference"
            )
        language = str(record.get("language") or "").casefold()
        if metric == "bilingual_wer_cer" and language not in {"en", "zh"}:
            raise ValueError(
                f"retained audio {record.get('path')!r} has no en/zh language"
            )
        jobs.append({
            "modality": "audio",
            "record": record,
            "request_paths": [_record_path(context.case_dir, record)],
            "reference": str(reference or ""),
            "language": language,
        })
    selected = jobs if spec.all_media else jobs[: spec.sample_size]
    # OpenAI-compatible ASR endpoints receive an optional transcription prompt,
    # not a chat instruction.  Record exactly what was sent.
    prompt = spec.prompt or ""

    def prepare(job: dict[str, Any]):
        audio_path = job["request_paths"][0]
        reference = job["reference"]
        if spec.protocol != "openai_audio":
            raise ValueError("asr_judge requires protocol openai_audio")
        language = job["language"] or (
            "zh" if any("\u4e00" <= char <= "\u9fff" for char in reference) else "en"
        )
        request = _audio_request_spec(spec.model_copy(update={"asr_language": language}), audio_path)
        def evaluate_response(value):
            transcript = _audio_response_text(value)
            effective_metric = (
                "cer" if metric == "bilingual_wer_cer" and job["language"] == "zh"
                else "wer" if metric == "bilingual_wer_cer"
                else metric
            )
            if effective_metric == "wer":
                error_rate = word_error_rate(reference, transcript)
            elif effective_metric == "cer":
                if spec.asr_reference_mode == "artifact":
                    def normalize(value: str) -> str:
                        return "".join(c for c in value if not unicodedata.category(c).startswith("P"))
                    error_rate = character_error_rate(normalize(reference), normalize(transcript))
                else:
                    error_rate = character_error_rate(reference, transcript)
            else:
                error_rate = None
            # Insertions can make CER/WER exceed one; retain the raw rate while
            # keeping normalized accuracy compatible with deferred finalization.
            score = (
                max(0.0, 1.0 - error_rate)
                if error_rate is not None else float(bool(transcript.strip()))
            )
            return {
                "score": score,
                "error_rate": error_rate,
                "metric": effective_metric,
                "reference": reference,
                "language": job["language"],
                "actual": transcript,
                "transcript": transcript,
                "response_summary": _response_summary(transcript),
            }
        return request, evaluate_response

    media_evaluations = _run_media_judges(
        spec, selected, prompt=prompt, prepare=prepare,
        directory=context.case_dir/"metrics"/"native_judges"/uuid.uuid4().hex,
        apply_tolerance=metric != "bilingual_wer_cer",
    )
    if metric == "bilingual_wer_cer":
        return _aggregate_bilingual_asr(
            spec,
            media_evaluations,
            discovered_count=len(jobs),
        )
    return _aggregate_media_judgements(
        spec,
        media_evaluations,
        discovered_count=len(jobs),
        expected=(
            "per-artifact generated response text"
            if spec.asr_reference_mode == "artifact"
            else [item.get("reference") for item in media_evaluations]
            if spec.reference_mode == "per_media"
            else static_reference
        ),
        metric=metric,
    )


def _run_media_judges(
    spec: EvaluatorSpec,
    jobs: list[dict[str, Any]],
    *,
    prompt: str,
    prepare: Callable[[dict[str, Any]], tuple[dict, Callable[[dict], dict]]],
    directory: Path,
    apply_tolerance: bool = True,
) -> list[dict[str, Any]]:
    """Prepare inputs once; Rust schedules all IO; Python scores drained replies."""
    if not jobs:
        return []
    workers=min(spec.concurrency,len(jobs))
    worker_cap=os.environ.get("OMNI_CI_MEDIA_JUDGE_MAX_WORKERS")
    if worker_cap is not None:
        try: parsed_cap=int(worker_cap)
        except ValueError as error:
            raise ValueError("OMNI_CI_MEDIA_JUDGE_MAX_WORKERS must be a positive integer") from error
        if parsed_cap<1: raise ValueError("OMNI_CI_MEDIA_JUDGE_MAX_WORKERS must be a positive integer")
        workers=min(workers,parsed_cap)
    results=[None]*len(jobs)
    prepared=[]
    for sequence,job in enumerate(jobs):
        record=job["record"]
        identity=dict(sequence=sequence,modality=job["modality"],sample_id=record.get("sample_id"),
            language=record.get("language"),path=record.get("path"),sha256=record.get("sha256"),
            mime_type=record.get("mime_type"),size_bytes=record.get("size_bytes"),judge_model=spec.model,
            judge_model_revision=spec.model_revision,prompt=str(job.get("judge_prompt",prompt)),transcript=None)
        try:
            request,evaluate_response=prepare(job)
            prepared.append((sequence,identity,request,evaluate_response))
        except Exception as error:
            results[sequence]=dict(identity,passed=False,score=None,response_summary=None,judge_duration_ms=None,
                error=str(error),error_type=type(error).__name__)
    if prepared:
        directory=directory.resolve()
        startup_error=None
        try:
            raw=native_client.run_batch([item[2] for item in prepared],[],concurrency=min(workers,len(prepared)),
                warmup_concurrency=1,timeout_s=spec.timeout_s,directory=directory)
            rows={int(row["id"].rsplit("-",1)[1]):row for row in raw["requests"]}
            if raw["errors"]: startup_error=RuntimeError(str(raw["errors"]))
        except Exception as error:
            rows={}
            startup_error=error
        for index,(sequence,identity,_,evaluate_response) in enumerate(prepared):
            row=rows.get(index)
            duration=(row["drained_ns"]-row["start_ns"])/1e6 if row else None
            timing=dict(judge_duration_ms=duration,judge_timing_identity=native_client.TIMING_IDENTITY,
                judge_client_runtime="rust",judge_native_log=str(directory/"native.log"))
            if row:
                timing["judge_events_file"]=str(directory/"events.json")
                timing["judge_native_request_id"]=row["id"]
                timing["judge_arrival"]={key:row[key] for key in ("lane","start_ns","drained_ns","status")}
            try:
                if row is None:
                    raise RuntimeError(str(startup_error) if startup_error else "native judge request was not admitted")
                if row["error"]:
                    data=b"".join(base64.b64decode(event["data_base64"],validate=True) for event in row["events"])
                    if not data:
                        data=base64.b64decode(row.get("protocol_metadata",{}).get("http_error_body_base64",""))
                    try: detail=json.loads(data).get("error")
                    except (ValueError,TypeError,AttributeError): detail=None
                    raise RuntimeError(str(detail)[:8192] if detail else row["error"])
                value=json.loads(b"".join(base64.b64decode(event["data_base64"],validate=True) for event in row["events"]))
                result=evaluate_response(value)
                score=result.get("score")
                tolerance=(evaluate_accuracy_tolerance(score,spec.tolerance,baseline=None)
                    if apply_tolerance else {"passed":score is not None,"checks":[]})
                results[sequence]={**identity,**result,"tolerance":tolerance,**timing,
                    "passed":bool(result.get("passed",True)) and tolerance["passed"]}
            except Exception as error:
                results[sequence]=dict(identity,passed=False,score=None,response_summary=None,**timing,
                    error=str(error),error_type=type(error).__name__)
    return [item for item in results if item is not None]


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _asr_tokens(value: str, *, characters: bool) -> list[str]:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)?", normalized, flags=re.UNICODE)
    return list("".join(words)) if characters else words


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    row = list(range(len(hypothesis) + 1))
    for index, expected in enumerate(reference, 1):
        previous, row = row, [index] + [0] * len(hypothesis)
        for column, actual in enumerate(hypothesis, 1):
            row[column] = min(
                previous[column] + 1,
                row[column - 1] + 1,
                previous[column - 1] + (expected != actual),
            )
    return row[-1]


def _asr_language_summary(
    results: list[dict[str, Any]], *, language: str, metric: str
) -> dict[str, Any]:
    characters = metric == "cer"
    errors = 0
    units = 0
    sample_rates: list[float] = []
    for item in results:
        reference = _asr_tokens(str(item.get("reference", "")), characters=characters)
        hypothesis = _asr_tokens(str(item.get("transcript", "")), characters=characters)
        errors += _edit_distance(reference, hypothesis)
        units += len(reference)
        if isinstance(item.get("error_rate"), (int, float)):
            sample_rates.append(float(item["error_rate"]))
    corpus_rate = errors / units if units else 1.0
    return {
        "language": language,
        "metric": metric,
        "sample_count": len(results),
        "error_count": errors,
        "reference_unit_count": units,
        "corpus_error_rate": corpus_rate,
        "score": max(0.0, 1.0 - corpus_rate),
        "sample_error_rate": {
            "p50": _percentile(sample_rates, 0.50),
            "p95": _percentile(sample_rates, 0.95),
        },
    }


def _aggregate_bilingual_asr(
    spec: EvaluatorSpec,
    results: list[dict[str, Any]],
    *,
    discovered_count: int,
) -> dict[str, Any]:
    english = [item for item in results if item.get("language") == "en"]
    chinese = [item for item in results if item.get("language") == "zh"]
    en_summary = _asr_language_summary(english, language="en", metric="wer")
    zh_summary = _asr_language_summary(chinese, language="zh", metric="cer")
    complete = (
        len(results) == discovered_count
        and bool(english)
        and bool(chinese)
        and all(item.get("score") is not None for item in results)
    )
    return {
        "score": min(en_summary["score"], zh_summary["score"]),
        "passed": complete,
        "expected": [item.get("reference") for item in results],
        "actual": [item.get("transcript") for item in results],
        "metric": "bilingual_wer_cer",
        "all_media": spec.all_media,
        "discovered_count": discovered_count,
        "required_count": len(results),
        "judged_count": sum(item.get("score") is not None for item in results),
        "passed_count": sum(item.get("passed") is True for item in results),
        "language_metrics": {"en": en_summary, "zh": zh_summary},
        "media_evaluations": results,
    }


def _aggregate_media_judgements(
    spec: EvaluatorSpec,
    results: list[dict[str, Any]],
    *,
    discovered_count: int,
    expected: Any,
    metric: str | None = None,
) -> dict[str, Any]:
    selected_count = len(results)
    judged_count = sum(item.get("score") is not None for item in results)
    passed_count = sum(item.get("passed") is True for item in results)
    complete = selected_count > 0 and judged_count == selected_count
    pass_rate = passed_count / selected_count if selected_count else 0.0
    passed = complete and pass_rate >= spec.media_min_pass_rate
    numeric_scores = [
        float(item["score"])
        for item in results
        if isinstance(item.get("score"), (int, float))
        and not isinstance(item.get("score"), bool)
    ]
    score = _linear_quantile(numeric_scores, spec.media_score_quantile)
    return {
        "score": score,
        "passed": passed,
        "expected": expected,
        "actual": [item.get("actual") for item in results],
        "metric": metric,
        "all_media": spec.all_media,
        "discovered_count": discovered_count,
        "required_count": selected_count,
        "judged_count": judged_count,
        "passed_count": passed_count,
        "pass_rate": pass_rate,
        "media_min_pass_rate": spec.media_min_pass_rate,
        "media_score_quantile": spec.media_score_quantile,
        "media_evaluations": results,
    }


def _linear_quantile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * quantile
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _response_summary(value: str, *, limit: int = 1000) -> str:
    collapsed = " ".join(str(value).split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _judge_request_spec(spec: EvaluatorSpec, messages: list[dict[str, Any]]) -> dict:
    if spec.protocol != "openai_chat":
        raise ValueError("vision_judge requires protocol openai_chat")
    payload={"messages":messages,"temperature":0,"stream":False}
    if spec.model: payload["model"]=spec.model
    return dict(url=spec.endpoint or "",body=json.dumps(payload,ensure_ascii=False).encode(),
        headers=_headers("application/json"),framing="json",terminal=None)


def _judge_response_text(value: dict) -> str:
    try: content=value["choices"][0]["message"]["content"]
    except (KeyError,IndexError,TypeError) as error:
        raise ValueError("judge response is not OpenAI chat-completions JSON") from error
    if isinstance(content,list):
        content="".join(str(item.get("text","")) for item in content if isinstance(item,dict))
    return str(content)


def _audio_request_spec(spec: EvaluatorSpec, path: Path) -> dict:
    boundary = f"omni-ci-{uuid.uuid4().hex}"
    fields = []
    if spec.model:
        fields.append(("model", spec.model))
    if spec.prompt:
        fields.append(("prompt", spec.prompt))
    if spec.asr_language:
        fields.append(("language", spec.asr_language))
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode(),
            ]
        )
    chunks.extend(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'.encode(),
            b"Content-Type: audio/wav\r\n\r\n",
            path.read_bytes(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return dict(url=spec.endpoint or "",body=b"".join(chunks),
        headers=_headers(f"multipart/form-data; boundary={boundary}"),framing="json",terminal=None)


def _audio_response_text(value: dict) -> str:
    transcript=value.get("text") if isinstance(value,dict) else None
    if not isinstance(transcript,str):
        if isinstance(value,dict) and value.get("error"):
            raise ValueError(f"ASR service error: {value['error']}")
        raise ValueError("ASR response has no string text field")
    return transcript


def _judge_request(spec: EvaluatorSpec, messages: list[dict[str, Any]]) -> str:
    with http_native.NativeResponse.launch(_judge_request_spec(spec,messages),spec.timeout_s) as response:
        return _judge_response_text(json.load(response))


def _openai_audio(spec: EvaluatorSpec, path: Path) -> str:
    with http_native.NativeResponse.launch(_audio_request_spec(spec,path),spec.timeout_s) as response:
        return _audio_response_text(json.load(response))


def _headers(content_type: str) -> dict[str, str]:
    headers = {"Content-Type": content_type, "Accept": "application/json"}
    token = os.getenv("OMNI_CI_JUDGE_API_KEY")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _judge_json(
    text: str,
    *,
    required_dimensions: list[str] | tuple[str, ...] = (),
) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("judge did not return a JSON object")
    value = json.loads(match.group(0))
    if (
        not isinstance(value, dict)
        or isinstance(value.get("score"), bool)
        or not isinstance(value.get("score"), (int, float))
    ):
        raise ValueError("judge JSON must contain a numeric score")
    score = float(value["score"])
    if not math.isfinite(score):
        raise ValueError("judge score must be finite")
    if not 0 <= score <= 1:
        raise ValueError("judge score must be between 0 and 1")
    if required_dimensions:
        dimensions = value.get("dimensions")
        if not isinstance(dimensions, dict):
            raise ValueError("judge JSON must contain a dimensions object")
        missing = [name for name in required_dimensions if name not in dimensions]
        if missing:
            raise ValueError(
                "judge JSON is missing required dimensions: " + ", ".join(missing)
            )
        normalized: dict[str, float] = {}
        for name in required_dimensions:
            selected = dimensions[name]
            if isinstance(selected, bool) or not isinstance(selected, (int, float)):
                raise ValueError(f"judge dimension {name!r} must be numeric")
            selected = float(selected)
            if not math.isfinite(selected) or not 0 <= selected <= 1:
                raise ValueError(
                    f"judge dimension {name!r} must be finite and between 0 and 1"
                )
            normalized[name] = selected
        # Fail closed on the weakest required dimension.  A strong visual-
        # quality score must not average away a failed edit/content-preserve
        # score.  Preserve the judge's aggregate for auditability.
        value["reported_score"] = score
        value["dimensions"] = normalized
        value["score"] = min(normalized.values())
    return value


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _reference(spec: EvaluatorSpec, context: EvaluationContext) -> Any:
    if spec.reference:
        path = Path(spec.reference)
        try:
            is_file = path.is_file()
        except OSError as error:
            # Inline references may exceed a filesystem component limit.
            # Keep genuine filesystem failures visible to the evaluator.
            if error.errno != errno.ENAMETOOLONG:
                raise
            is_file = False
        if is_file:
            return path.read_text(encoding="utf-8").strip()
        return spec.reference
    for key in ("text", "transcript", "answer", "score"):
        if key in context.expected:
            return context.expected[key]
    return context.expected


def _record_path(case_dir: Path, record: dict[str, Any]) -> Path:
    relative = record.get("path")
    if not isinstance(relative, str):
        raise ValueError("canonical media record has no path")
    for parent in (case_dir, *case_dir.parents):
        candidate = parent / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(relative)


def _resolve_case_path(case_dir: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = [case_dir / path, *[parent / path for parent in case_dir.parents]]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(value)


def _nested(value: Any, key: str) -> Any:
    current = value
    for part in key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(key)
        current = current[part]
    return current


def _normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def _affirmative_contains(expected: str, actual: str) -> bool:
    """Match an answer token/phrase while rejecting common explicit negation.

    This remains a deterministic fixture oracle, not a semantic judge.  It is
    intentionally stricter than substring matching so responses such as
    ``not beach`` or ``Chinese is not visible`` cannot receive a perfect score.
    """

    reference = _normalize(expected)
    text = _normalize(actual)
    if not reference or reference not in text:
        return False
    escaped = re.escape(reference)
    english_before = re.compile(
        rf"\b(?:not|no|without|never)\b(?:\W+\w+){{0,3}}\W+{escaped}\b"
    )
    english_after = re.compile(
        rf"\b{escaped}\b(?:\W+\w+){{0,3}}\W+"
        r"(?:not|absent|missing|invisible|unavailable)\b"
    )
    chinese_before = re.compile(rf"(?:不是|没有|无|非|未见).{{0,6}}{escaped}")
    chinese_after = re.compile(
        rf"{escaped}.{{0,6}}(?:不是|没有|不可见|不存在|未出现|错误)"
    )
    return not any(
        pattern.search(text)
        for pattern in (
            english_before,
            english_after,
            chinese_before,
            chinese_after,
        )
    )


def _classification_match(answers: list[str], actual: str) -> bool:
    """Exact normalized label matching for one canonical answer value."""

    normalized_answers = {
        _normalize(re.sub(r"[^\w\s-]", " ", answer, flags=re.UNICODE))
        for answer in answers
        if answer.strip()
    }
    candidate = _normalize(re.sub(r"[^\w\s-]", " ", actual, flags=re.UNICODE))
    for prefix in ("the answer is ", "answer is ", "it is ", "they are "):
        if candidate.startswith(prefix):
            candidate = candidate[len(prefix) :].strip()
            break
    return candidate in normalized_answers
