"""Run-level inventory for human review of generated media outputs."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

from .artifacts import ArtifactStore, find_case_artifacts
from .media import MEDIA_SUFFIXES


_INDEXES = (
    ("outputs/images/images.json", "images", "image"),
    ("outputs/audio/audio.json", "audio", "audio"),
    ("outputs/video/videos.json", "videos", "video"),
)


def _judge_status(judges: list[dict[str, Any]]) -> str:
    """Report judge coverage while preserving blocking failure semantics."""

    required = [item for item in judges if item.get("blocking") is True]
    if required:
        return (
            "failed"
            if any(item.get("passed") is not True for item in required)
            else "passed"
        )
    # Advisory judges still close machine-review coverage. Their individual
    # result remains visible in ``judges`` but cannot fail a blocking gate.
    return "passed" if judges else "missing"


def merge_manual_reviews(
    paths: list[str | Path],
    output_json: str | Path,
    output_md: str | Path,
) -> dict[str, Any]:
    """Merge stage inventories into one deterministic all-model checklist."""

    sources = sorted(
        {Path(path).resolve() for path in paths}, key=lambda path: path.as_posix()
    )
    artifacts: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    warmup_excluded_count = 0
    for source in sources:
        try:
            report = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"cannot read manual review {source}: {error}") from error
        if not isinstance(report, dict) or not isinstance(
            report.get("artifacts"), list
        ):
            raise ValueError(f"manual review has invalid schema: {source}")
        model = str(report.get("model") or "unknown")
        stage_run_id = str(report.get("run_id") or "unknown")
        warmup_excluded_count += int(report.get("warmup_excluded_count", 0))
        for raw in report["artifacts"]:
            if not isinstance(raw, dict):
                raise ValueError(f"manual review artifact is not an object: {source}")
            case = raw.get("case")
            digest = raw.get("sha256")
            if not isinstance(case, dict) or not isinstance(digest, str):
                raise ValueError(f"manual review artifact lacks case/SHA256: {source}")
            case_path = str(case.get("case_path") or "unknown")
            key = (model, stage_run_id, case_path, digest)
            artifacts.setdefault(
                key,
                {
                    **raw,
                    "model": model,
                    "stage_run_id": stage_run_id,
                    "manual_status": raw.get("manual_status") or "pending",
                },
            )
    values = sorted(
        artifacts.values(),
        key=lambda item: (
            item["model"],
            item["stage_run_id"],
            item["case"].get("suite_id", ""),
            item["case"].get("run_id", ""),
            item["case"].get("case_path", ""),
            item.get("path", ""),
        ),
    )
    counts = {
        status: sum(item.get("judge_status") == status for item in values)
        for status in ("passed", "failed", "missing")
    }
    merged = {
        "schema_version": "1.0",
        "scope": "all_models",
        "source_review_count": len(sources),
        "source_reviews": [path.as_posix() for path in sources],
        "artifact_count": len(values),
        "warmup_excluded_count": warmup_excluded_count,
        "judge_counts": counts,
        "manual_pending_count": sum(
            item.get("manual_status") == "pending" for item in values
        ),
        "artifacts": values,
    }
    _atomic_write(
        Path(output_json),
        json.dumps(merged, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write(Path(output_md), _merged_markdown(merged))
    return merged


def write_manual_review(store: ArtifactStore) -> dict[str, Any]:
    """Write stable JSON/Markdown checklists, including on failed model runs."""

    run_root = store.run_root.resolve()
    candidates: list[dict[str, Any]] = []
    warmup_paths: set[str] = set()
    case_roots = sorted(
        {
            path.parents[1]
            for path in find_case_artifacts(
                run_root / "cases", "response/media-sources.json"
            )
        }
        | {
            path.parents[2]
            for relative, _, _ in _INDEXES
            for path in find_case_artifacts(run_root / "cases", relative)
        },
        key=lambda path: path.as_posix(),
    )
    indexed_by_case = {
        case_dir: _indexed_media(
            run_root, case_dir, _case_identity(run_root, case_dir)
        )
        for case_dir in case_roots
    }
    # Mixed execution snapshots one deployment-wide service output directory
    # from several cases concurrently.  A service may expose a warmup artifact
    # through an unclassified top-level alias while the canonical warmup path
    # belongs to a sibling case.  Collect warmup identities across the whole
    # deployment before classifying any case so those aliases cannot become
    # false, unjudged measured artifacts.
    deployment_warmup_digests: set[str] = set()
    for case_dir in case_roots:
        path = case_dir / "response/media-sources.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        selected = value.get("selected", []) if isinstance(value, dict) else []
        for item in selected if isinstance(selected, list) else []:
            relative = item.get("path") if isinstance(item, dict) else None
            if not isinstance(relative, str) or not _is_warmup(relative):
                continue
            source = (run_root / relative).resolve()
            try:
                source.relative_to(run_root)
            except ValueError:
                continue
            if source.is_file():
                deployment_warmup_digests.add(_sha256(source))
    # Concurrent stages share one deployment output directory.  A case's
    # before/after snapshot can therefore observe a sibling case's service
    # output even though each canonical media index correctly owns only its
    # own results.  Build deployment-wide canonical-source identities first
    # so those cross-case aliases do not re-enter review as unjudged media.
    represented_sources = {
        item.get("metadata", {}).get("source_path")
        for indexed in indexed_by_case.values()
        for item in indexed
        if isinstance(item.get("metadata"), dict)
        and isinstance(item.get("metadata", {}).get("source_path"), str)
    }
    represented_source_digests: set[str] = set()
    for relative in represented_sources:
        source = (run_root / relative).resolve()
        try:
            source.relative_to(run_root)
        except ValueError:
            continue
        if source.is_file():
            represented_source_digests.add(_sha256(source))
    for case_dir in case_roots:
        case = _case_identity(run_root, case_dir)
        # Performance media remains available in the case artifacts and is
        # validated by media/metric assertions, but it is not an implicit
        # manual quality-review candidate. Explicit deferred evaluators still
        # judge performance media when the manifest requires them.
        if case.get("case_type") == "performance":
            continue
        indexed = indexed_by_case[case_dir]
        candidates.extend(indexed)
        # Canonical media records retain the measured file they were copied or
        # transcoded from.  The two files can have different digests (for
        # example when PNG metadata is normalized), so digest-only deduplication
        # cannot prevent the source from re-entering as an unjudged artifact.
        discovered, excluded = _selected_media(
            run_root,
            case_dir,
            case,
            deployment_warmup_digests=deployment_warmup_digests,
        )
        candidates.extend(
            item
            for item in discovered
            if item.get("path") not in represented_sources
            and item.get("sha256") not in represented_source_digests
        )
        warmup_paths.update(excluded)

    judge_index = _judge_index(run_root)
    # A stress command may write byte-identical results to many request
    # directories.  One human item per case+digest is sufficient; separate
    # cases remain independently reviewable.
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for candidate in sorted(
        candidates,
        key=lambda item: (
            item["case"]["case_path"],
            0 if "/outputs/" in f"/{item['path']}" else 1,
            item["path"],
        ),
    ):
        digest = candidate.get("sha256")
        if not isinstance(digest, str) or not digest:
            continue
        key = (candidate["case"]["case_path"], digest)
        unique.setdefault(key, candidate)

    artifacts = []
    for candidate in unique.values():
        case_path = candidate["case"]["case_path"]
        judges = judge_index.get((case_path, candidate["sha256"]), [])
        judge_status = _judge_status(judges)
        artifacts.append(
            {
                **candidate,
                "judge_status": judge_status,
                "judges": judges,
                "manual_status": "pending",
            }
        )
    artifacts.sort(
        key=lambda item: (
            item["case"]["suite_id"],
            item["case"]["run_id"],
            item["case"]["case_path"],
            item["modality"],
            item["path"],
        )
    )
    counts = {
        status: sum(item["judge_status"] == status for item in artifacts)
        for status in ("passed", "failed", "missing")
    }
    report = {
        "schema_version": "1.0",
        "run_id": store.context.run_id,
        "model": store.context.model,
        "artifact_count": len(artifacts),
        "warmup_excluded_count": len(warmup_paths),
        "judge_counts": counts,
        "manual_pending_count": len(artifacts),
        "artifacts": artifacts,
    }
    store.atomic_write_json(run_root / "manual-review.json", report)
    store.atomic_write_text(run_root / "manual-review.md", _markdown(report))
    return report


def _indexed_media(
    run_root: Path, case_dir: Path, case: dict[str, str]
) -> list[dict[str, Any]]:
    output = []
    for relative, key, modality in _INDEXES:
        path = case_dir / relative
        if not path.is_file():
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        records = value.get(key, []) if isinstance(value, dict) else []
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, dict) or _excluded_path(record.get("path")):
                continue
            output.append(_candidate(case, modality, record))
    return output


def _selected_media(
    run_root: Path,
    case_dir: Path,
    case: dict[str, str],
    *,
    deployment_warmup_digests: set[str] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    path = case_dir / "response/media-sources.json"
    if not path.is_file():
        return [], set()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], set()
    selected = value.get("selected", []) if isinstance(value, dict) else []
    output: list[dict[str, Any]] = []
    excluded: set[str] = set()
    warmup_digests = set(deployment_warmup_digests or ())
    # Services may publish the same warmup file both below the stress runner's
    # ``warmup-*`` directory and through an unclassified service output path.
    # Discover those digests first so the alias cannot re-enter the review as
    # an apparently measured artifact merely because its path lost the phase.
    for item in selected if isinstance(selected, list) else []:
        relative = item.get("path") if isinstance(item, dict) else None
        if not isinstance(relative, str) or not _is_warmup(relative):
            continue
        excluded.add(relative)
        source = (run_root / relative).resolve()
        try:
            source.relative_to(run_root)
        except ValueError:
            continue
        if source.is_file():
            warmup_digests.add(_sha256(source))
    for item in selected if isinstance(selected, list) else []:
        relative = item.get("path") if isinstance(item, dict) else None
        if (
            not isinstance(relative, str)
            or Path(relative).suffix.lower() not in MEDIA_SUFFIXES
        ):
            continue
        if _is_warmup(relative):
            continue
        if _excluded_path(relative):
            continue
        source = (run_root / relative).resolve()
        try:
            source.relative_to(run_root)
        except ValueError:
            continue
        if not source.is_file():
            continue
        digest = _sha256(source)
        if not _is_measured(relative) and digest in warmup_digests:
            continue
        record = {
            "path": relative,
            "sha256": digest,
            "size_bytes": source.stat().st_size,
            "mime_type": mimetypes.guess_type(source.name)[0]
            or "application/octet-stream",
            "phase": "measured" if _is_measured(relative) else "direct",
        }
        output.append(_candidate(case, _modality(source), record))
    return output, excluded


def _judge_index(run_root: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    result: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for path in find_case_artifacts(run_root / "cases", "metrics/evaluations.json"):
        case_dir = path.parents[1]
        case_path = case_dir.relative_to(run_root).as_posix()
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for evaluation in value.get("evaluations", []):
            if not isinstance(evaluation, dict):
                continue
            for item in evaluation.get("media_evaluations", []):
                if not isinstance(item, dict):
                    continue
                # Absolute judges identify the generated artifact directly.
                # Pairwise judges retain both sides and identify the generated
                # output under ``candidate``.  Indexing only the top-level hash
                # left every valid pairwise result disconnected from the media
                # review and made deferred finalization fail after the judge
                # itself had passed.
                candidate = item.get("candidate")
                digest = item.get("sha256")
                if not isinstance(digest, str) and isinstance(candidate, dict):
                    digest = candidate.get("sha256")
                if not isinstance(digest, str):
                    continue
                aggregate_passed = evaluation.get("passed")
                sample_passed = item.get("passed")
                result.setdefault((case_path, digest), []).append(
                    {
                        "evaluator_id": evaluation.get("id"),
                        "kind": evaluation.get("kind"),
                        "blocking": evaluation.get("blocking"),
                        # Blocking pairwise tolerances are evaluated over the
                        # complete sample set.  A permitted individual loss or
                        # order inconsistency remains useful diagnostic data,
                        # but must not override an aggregate passing verdict.
                        "passed": (
                            aggregate_passed
                            if isinstance(aggregate_passed, bool)
                            else sample_passed
                        ),
                        "sample_passed": sample_passed,
                        "score": item.get("score"),
                        "judge_duration_ms": item.get("judge_duration_ms"),
                        "transcript": item.get("transcript"),
                        "response_summary": item.get("response_summary")
                        or item.get("physical_decision"),
                        "model": item.get("judge_model"),
                        "model_revision": item.get("judge_model_revision"),
                        "prompt": item.get("prompt"),
                        "quality_dimensions": item.get("quality_dimensions", []),
                        "conditioning_media": item.get("conditioning_media", []),
                        "error": item.get("error"),
                    }
                )
    for values in result.values():
        values.sort(
            key=lambda item: (str(item.get("evaluator_id")), str(item.get("kind")))
        )
    return result


def _case_identity(run_root: Path, case_dir: Path) -> dict[str, str]:
    relative = case_dir.relative_to(run_root)
    parts = relative.parts
    # ArtifactStore owns this exact prefix.  Retain a safe fallback so a
    # partially written failed run can still produce a review file.
    identity = {
        "suite_id": parts[4] if len(parts) > 4 and parts[0] == "cases" else "unknown",
        "run_id": parts[5] if len(parts) > 5 and parts[0] == "cases" else "unknown",
        "iteration": parts[6] if len(parts) > 6 and parts[0] == "cases" else "unknown",
        "case_id": "/".join(parts[7:]) if len(parts) > 7 else "case",
        "case_path": relative.as_posix(),
    }
    provenance_path = case_dir / "provenance.json"
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        provenance = {}
    if provenance.get("case_type") in {"accuracy", "functional", "performance"}:
        identity["case_type"] = provenance["case_type"]
    return identity


def _candidate(
    case: dict[str, str], modality: str, record: dict[str, Any]
) -> dict[str, Any]:
    reserved = {"path", "sha256", "size_bytes", "mime_type", "sampled_frames"}
    return {
        "case": case,
        "modality": modality,
        "path": record.get("path"),
        "sha256": record.get("sha256"),
        "size_bytes": record.get("size_bytes"),
        "mime_type": record.get("mime_type"),
        "phase": record.get("phase", "direct"),
        "metadata": {
            key: value for key, value in sorted(record.items()) if key not in reserved
        },
    }


def _excluded_path(value: Any) -> bool:
    if not isinstance(value, str):
        return True
    parts = [part.casefold() for part in PurePosixPath(value).parts]
    excluded = {"input", "inputs", "fixture", "fixtures", "asset", "assets"}
    return any(part in excluded or part.startswith("warmup-") for part in parts)


def _is_warmup(value: str) -> bool:
    return any(
        part.casefold().startswith("warmup-") for part in PurePosixPath(value).parts
    )


def _is_measured(value: str) -> bool:
    return any(
        part.casefold().startswith(("request-", "measured-")) for part in PurePosixPath(value).parts
    )


def _modality(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".wav":
        return "audio"
    if suffix in {".mp4", ".mov", ".mkv", ".webm"}:
        return "video"
    return "image"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Generated media manual review",
        "",
        f"- Model: `{report['model']}`",
        f"- Run: `{report['run_id']}`",
        f"- Completed artifacts: `{report['artifact_count']}`",
        f"- Warmup artifacts excluded: `{report['warmup_excluded_count']}`",
        "- All human review states start as `pending`.",
        "",
    ]
    for item in report["artifacts"]:
        case = item["case"]
        lines.extend(
            [
                "- [ ] `{}/{}` · `{}` · judge **{}** · `{}` · SHA `{}`".format(
                    case["suite_id"],
                    case["run_id"],
                    item["modality"],
                    item["judge_status"],
                    item["path"],
                    item["sha256"],
                ),
                f"  - Case: `{case['case_path']}`",
            ]
        )
        for judge in item["judges"]:
            detail = (
                judge.get("response_summary") or judge.get("error") or "no response"
            )
            lines.append(
                "  - Judge `{}` (`{}@{}`): passed=`{}`, score=`{}` — {}".format(
                    judge.get("evaluator_id"),
                    judge.get("model"),
                    judge.get("model_revision"),
                    judge.get("passed"),
                    judge.get("score"),
                    str(detail).replace("\n", " "),
                )
            )
    if not report["artifacts"]:
        lines.append("No completed generated media artifacts were found.")
    return "\n".join(lines) + "\n"


def _merged_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Generated media manual review — all models",
        "",
        f"- Stage reviews: `{report['source_review_count']}`",
        f"- Completed artifacts: `{report['artifact_count']}`",
        f"- Warmup artifacts excluded: `{report['warmup_excluded_count']}`",
        f"- Machine judge counts: `{report['judge_counts']}`",
        "- Check each item below; all human states initially remain `pending`.",
        "",
    ]
    for item in report["artifacts"]:
        case = item["case"]
        lines.extend(
            [
                "- [ ] `{}` · stage `{}` · `{}/{}` · `{}` · judge **{}** · `{}` · SHA `{}`".format(
                    item["model"],
                    item["stage_run_id"],
                    case.get("suite_id"),
                    case.get("run_id"),
                    item.get("modality"),
                    item.get("judge_status"),
                    item.get("path"),
                    item.get("sha256"),
                ),
                f"  - Case: `{case.get('case_path')}`",
            ]
        )
        for judge in item.get("judges", []):
            detail = (
                judge.get("response_summary") or judge.get("error") or "no response"
            )
            lines.append(
                "  - Judge `{}` (`{}@{}`): passed=`{}`, score=`{}` — {}".format(
                    judge.get("evaluator_id"),
                    judge.get("model"),
                    judge.get("model_revision"),
                    judge.get("passed"),
                    judge.get("score"),
                    str(detail).replace("\n", " "),
                )
            )
    if not report["artifacts"]:
        lines.append("No completed generated media artifacts were found.")
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, content: str) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
