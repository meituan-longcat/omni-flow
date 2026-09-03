"""Pluggable, model-agnostic evaluators for CI benchmark cases."""

from __future__ import annotations

import base64
import hashlib
import importlib
import io
import json
import math
import mimetypes
import os
import re
import time
import urllib.request
import uuid
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .manifest import AccuracyToleranceSpec, EvaluatorSpec
from .media import MediaValidationError, sample_video_frames
from .protocol import NDJSONClient, canonical_text
from .quality import character_error_rate, word_error_rate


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
    if tolerance.absolute_floor is not None:
        checks.append(
            {
                "name": "absolute_floor",
                "limit": tolerance.absolute_floor,
                "actual": current,
                "passed": current >= tolerance.absolute_floor,
            }
        )
    if baseline is not None and tolerance.max_absolute_drop_pp is not None:
        drop_pp = (baseline - current) * 100.0
        checks.append(
            {
                "name": "max_absolute_drop_pp",
                "limit": tolerance.max_absolute_drop_pp,
                "actual": drop_pp,
                "passed": drop_pp <= tolerance.max_absolute_drop_pp,
            }
        )
    if baseline is not None and tolerance.max_relative_regression is not None:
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
    return {
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
        "baseline": baseline,
    }


@register_evaluator("direct_score")
def direct_score(spec: EvaluatorSpec, context: EvaluationContext) -> dict[str, Any]:
    metric = spec.metric or "exact_match"
    expected = _reference(spec, context)
    actual: Any = context.text
    score: float
    if spec.result_path:
        path = _resolve_case_path(context.case_dir, spec.result_path)
        value = json.loads(path.read_text(encoding="utf-8"))
        actual = _nested(value, spec.score_field)
    if metric == "exact_match":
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
    elif metric == "wer":
        score = 1.0 - word_error_rate(str(expected), str(actual))
    elif metric == "cer":
        score = 1.0 - character_error_rate(str(expected), str(actual))
    elif metric == "numeric":
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            raise ValueError(f"score field {spec.score_field!r} is not numeric")
        score = float(actual)
        if not math.isfinite(score):
            raise ValueError(f"score field {spec.score_field!r} is not finite")
    else:
        raise ValueError(f"unsupported direct_score metric: {metric}")
    return {"score": score, "metric": metric, "expected": expected, "actual": actual}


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

    def judge(job: dict[str, Any]) -> dict[str, Any]:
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
        output = _judge_request(spec, [{"role": "user", "content": content}])
        parsed = _judge_json(output, required_dimensions=dimensions)
        return {
            "score": float(parsed["score"]),
            "actual": parsed,
            "response_summary": _response_summary(output),
            "sample_count": sample_count,
            "quality_dimensions": dimensions,
            "conditioning_media": job_conditioning_records,
        }

    media_evaluations = _run_media_judges(spec, selected, prompt=prompt, judge=judge)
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
    reference = str(_reference(spec, context))
    metric = spec.metric or "wer"
    if metric not in {"wer", "cer", "transcript_nonempty"}:
        raise ValueError(f"unsupported ASR metric: {metric}")
    if (
        metric in {"wer", "cer"}
        and spec.asr_reference_mode == "evaluator"
        and not reference.strip()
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

    jobs = [
        {
            "modality": "audio",
            "record": record,
            "request_paths": [_record_path(context.case_dir, record)],
            "reference": (
                artifact_reference(record)
                if spec.asr_reference_mode == "artifact"
                else reference
            ),
        }
        for record in context.audio
    ]
    selected = jobs if spec.all_media else jobs[: spec.sample_size]
    # OpenAI-compatible ASR endpoints receive an optional transcription prompt,
    # not a chat instruction.  Record exactly what was sent.
    prompt = spec.prompt or ""

    def judge(job: dict[str, Any]) -> dict[str, Any]:
        audio_path = job["request_paths"][0]
        job_reference = str(job["reference"])
        if spec.protocol == "openai_audio":
            transcript = _openai_audio(spec, audio_path)
        elif spec.protocol == "omniflow":
            transcript = _omniflow_asr(spec, audio_path)
        elif spec.protocol == "ndjson":
            encoded = base64.b64encode(audio_path.read_bytes()).decode("ascii")
            payload = {
                "model": spec.model,
                "audio": {"data": encoded, "mime_type": "audio/wav"},
                "prompt": spec.prompt,
            }
            response = NDJSONClient().post(
                spec.endpoint or "", payload, timeout_s=spec.timeout_s
            )
            transcript = canonical_text(response)[0]
        else:
            raise ValueError(
                "asr_judge requires protocol openai_audio, omniflow, or ndjson"
            )
        if metric == "wer":
            error_rate = word_error_rate(job_reference, transcript)
            score = 1.0 - error_rate
        elif metric == "cer":
            if spec.asr_reference_mode == "artifact":
                # Punctuation is not acoustic content, and open-ended response
                # text commonly differs from ASR only in punctuation choices.
                def normalize(value: str) -> str:
                    return "".join(
                        char
                        for char in value
                        if not unicodedata.category(char).startswith("P")
                    )

                error_rate = character_error_rate(
                    normalize(job_reference), normalize(transcript)
                )
            else:
                error_rate = character_error_rate(job_reference, transcript)
            score = 1.0 - error_rate
        else:
            error_rate = None
            score = float(bool(transcript.strip()))
        return {
            "score": score,
            "error_rate": error_rate,
            "metric": metric,
            "reference": job_reference,
            "actual": transcript,
            "transcript": transcript,
            "response_summary": _response_summary(transcript),
        }

    media_evaluations = _run_media_judges(spec, selected, prompt=prompt, judge=judge)
    return _aggregate_media_judgements(
        spec,
        media_evaluations,
        discovered_count=len(jobs),
        expected=(
            "per-artifact generated response text"
            if spec.asr_reference_mode == "artifact"
            else reference
        ),
        metric=metric,
    )


def _run_media_judges(
    spec: EvaluatorSpec,
    jobs: list[dict[str, Any]],
    *,
    prompt: str,
    judge: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run one request per generated artifact and retain deterministic order."""

    def invoke(sequence: int, job: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        record = job["record"]
        effective_prompt = str(job.get("judge_prompt", prompt))
        identity = {
            "sequence": sequence,
            "modality": job["modality"],
            "path": record.get("path"),
            "sha256": record.get("sha256"),
            "mime_type": record.get("mime_type"),
            "size_bytes": record.get("size_bytes"),
            "judge_model": spec.model,
            "judge_model_revision": spec.model_revision,
            "prompt": effective_prompt,
            "transcript": None,
        }
        try:
            result = judge(job)
            score = result.get("score")
            tolerance = evaluate_accuracy_tolerance(
                score, spec.tolerance, baseline=None
            )
            return {
                **identity,
                **result,
                "tolerance": tolerance,
                "judge_duration_ms": (time.monotonic() - started) * 1000.0,
                "passed": bool(result.get("passed", True)) and tolerance["passed"],
            }
        except Exception as error:
            return {
                **identity,
                "passed": False,
                "score": None,
                "response_summary": None,
                "judge_duration_ms": (time.monotonic() - started) * 1000.0,
                "error": str(error),
                "error_type": type(error).__name__,
            }

    if not jobs:
        return []
    results: list[dict[str, Any] | None] = [None] * len(jobs)
    workers = min(spec.concurrency, len(jobs))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(invoke, sequence, job): sequence
            for sequence, job in enumerate(jobs)
        }
        for future in as_completed(futures):
            sequence = futures[future]
            results[sequence] = future.result()
    return [item for item in results if item is not None]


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


def _judge_request(spec: EvaluatorSpec, messages: list[dict[str, Any]]) -> str:
    if spec.protocol == "omniflow":
        payload = {
            "name": "send_request",
            "meta": {"session_id": f"omni-ci-judge-{uuid.uuid4().hex}"},
            "timeout": spec.timeout_s,
            "input_params": {
                "input_request": {
                    "messages": messages,
                    "sampling_params": {
                        "temperature": 0.0,
                        "max_new_tokens": 512,
                        "top_p": 1.0,
                        "top_k": 1,
                    },
                    "input_extra_infos": {},
                }
            },
        }
        response = NDJSONClient().post(
            spec.endpoint or "", payload, timeout_s=spec.timeout_s
        )
        return canonical_text(response)[0]
    if spec.protocol == "ndjson":
        payload = {"model": spec.model, "messages": messages, "temperature": 0}
        response = NDJSONClient().post(
            spec.endpoint or "", payload, timeout_s=spec.timeout_s
        )
        return canonical_text(response)[0]
    if spec.protocol != "openai_chat":
        raise ValueError(
            "vision_judge requires protocol openai_chat, omniflow, or ndjson"
        )
    # Judge calls require one complete parseable response.  Some compatible
    # gateways inherit a catalog default of stream=true, so make the standard
    # OpenAI non-streaming behavior explicit instead of relying on that default.
    payload = {"messages": messages, "temperature": 0, "stream": False}
    if spec.model:
        payload["model"] = spec.model
    request = urllib.request.Request(
        spec.endpoint or "",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers("application/json"),
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=spec.timeout_s) as response:
        value = json.load(response)
    try:
        content = value["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(
            "judge response is not OpenAI chat-completions JSON"
        ) from error
    if isinstance(content, list):
        content = "".join(
            str(item.get("text", "")) for item in content if isinstance(item, dict)
        )
    return str(content)


def _openai_audio(spec: EvaluatorSpec, path: Path) -> str:
    boundary = f"omni-ci-{uuid.uuid4().hex}"
    fields = []
    if spec.model:
        fields.append(("model", spec.model))
    if spec.prompt:
        fields.append(("prompt", spec.prompt))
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
    request = urllib.request.Request(
        spec.endpoint or "",
        data=b"".join(chunks),
        headers=_headers(f"multipart/form-data; boundary={boundary}"),
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=spec.timeout_s) as response:
        value = json.load(response)
    transcript = value.get("text") if isinstance(value, dict) else None
    if not isinstance(transcript, str):
        raise ValueError("ASR response has no string text field")
    return transcript


def _omniflow_asr(spec: EvaluatorSpec, path: Path) -> str:
    payload = {
        "name": "send_request",
        "meta": {"session_id": f"omni-ci-asr-judge-{uuid.uuid4().hex}"},
        "timeout": spec.timeout_s,
        "input_params": {
            "input_request": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "audio_url",
                                "audio_url": {"url": path.resolve().as_uri()},
                            }
                        ],
                    }
                ],
                "language": os.getenv("OMNI_CI_ASR_JUDGE_LANGUAGE", "auto"),
                # Qwen3-ASR derives its token prefix from ``language`` and may
                # ignore free-form text.  Keep the versioned instruction in
                # the request/audit contract so a later ASR backend can consume
                # it without changing pairwise selection logic.
                "prompt": spec.prompt,
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": 512,
                    "top_p": 1.0,
                    "top_k": 1,
                },
                "input_extra_infos": {"judge_prompt": spec.prompt},
            }
        },
    }
    response = NDJSONClient().post(
        spec.endpoint or "", payload, timeout_s=spec.timeout_s
    )
    return canonical_text(response)[0]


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
        if path.is_file():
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
