"""Capture immutable, content-addressed artifact sets for deferred judges."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any


def write_retained_case_manifest(
    *,
    case_dir: Path,
    run_root: Path,
    modality: str,
    records: list[dict[str, Any]],
    source_run_id: str,
    reference: str = "",
    prompt: str = "",
    measured_only: bool = False,
) -> Path:
    """Write a closed manifest for canonical media already owned by a case.

    Unlike :func:`capture_artifact_manifest`, this does not duplicate files:
    canonical outputs already live below the immutable run artifact.  Measured
    command-stress outputs retain their request IDs so a later candidate run
    can be matched exactly against its promoted baseline.
    """

    if modality not in {"image", "video", "audio"}:
        raise ValueError(f"unsupported modality: {modality!r}")
    resolved_case = case_dir.resolve(strict=True)
    resolved_run = run_root.resolve(strict=True)
    resolved_case.relative_to(resolved_run)
    if not records:
        raise ValueError("retained artifact records are empty")

    occurrences: dict[str, int] = {}
    seen_sample_ids: set[str] = set()
    samples: list[dict[str, Any]] = []
    for sequence, record in enumerate(records):
        if measured_only and record.get("phase") != "measured":
            raise ValueError(
                "performance retained artifacts must originate from measured "
                f"request directories: {record.get('source_path')!r}"
            )
        source_path = str(record.get("source_path", ""))
        request_match = re.search(r"(?:^|/)(?:request|measured)-(\d+)(?:/|$)", source_path)
        base_id = (
            f"request-{int(request_match.group(1)):06d}"
            if request_match
            else f"sample-{sequence:06d}"
        )
        occurrence = occurrences.get(base_id, 0)
        occurrences[base_id] = occurrence + 1
        sample_id = base_id if occurrence == 0 else f"{base_id}-{occurrence:02d}"

        raw_path = Path(str(record.get("path", "")))
        resolved = (resolved_run / raw_path).resolve(strict=True)
        resolved.relative_to(resolved_case)
        if resolved.is_symlink() or not resolved.is_file():
            raise ValueError(
                f"retained artifact is not a regular case file: {raw_path}"
            )
        actual_hash = _sha256_file(resolved)
        if record.get("sha256") != actual_hash:
            raise ValueError(f"retained artifact hash mismatch: {raw_path}")
        source_media = (resolved_run / source_path).resolve()
        try:
            source_media.relative_to(resolved_case)
        except ValueError:
            source_media = resolved
        prompt_record = source_media.parent / "prompt.txt"
        reference_record = source_media.parent / "reference.txt"
        metadata_record = source_media.parent / "metadata.json"
        sample_metadata: dict[str, Any] = {}
        if metadata_record.is_file() and not metadata_record.is_symlink():
            loaded = json.loads(metadata_record.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError(f"retained metadata is not an object: {metadata_record}")
            sample_metadata = loaded
            declared_id = loaded.get("sample_id")
            if isinstance(declared_id, str) and declared_id.strip():
                sample_id = declared_id.strip()
        if sample_id in seen_sample_ids:
            raise ValueError(f"retained sample_id is duplicated: {sample_id!r}")
        seen_sample_ids.add(sample_id)
        record_reference = record.get("reference")
        reference_source = "record"
        if not isinstance(record_reference, str):
            selected_record = (
                reference_record if reference_record.is_file() else prompt_record
            )
            if selected_record.is_file() and not selected_record.is_symlink():
                record_reference = selected_record.read_text(encoding="utf-8").strip()
                if not record_reference:
                    raise ValueError(f"retained reference record is empty: {selected_record}")
                reference_source = selected_record.relative_to(resolved_case).as_posix()
            else:
                record_reference = reference
                reference_source = "evaluator"
        record_prompt = record.get("prompt")
        if not isinstance(record_prompt, str):
            if prompt_record.is_file() and not prompt_record.is_symlink():
                record_prompt = prompt_record.read_text(encoding="utf-8").strip()
                if not record_prompt:
                    raise ValueError(f"retained prompt record is empty: {prompt_record}")
            else:
                record_prompt = prompt or record_reference
        sample = {
                "sample_id": sample_id,
                "path": resolved.relative_to(resolved_case).as_posix(),
                "sha256": actual_hash,
                "size_bytes": resolved.stat().st_size,
                "reference": record_reference,
                "prompt": record_prompt,
                "reference_source": reference_source,
                "source_path": source_path,
                "phase": record.get("phase", "unknown"),
                "language": sample_metadata.get("language", record.get("language")),
                "speaker_id": sample_metadata.get("speaker_id", record.get("speaker_id")),
                "metadata": {
                    key: sample_metadata[key]
                    for key in (
                        "dataset",
                        "locale",
                        "gender",
                        "source_path",
                        "source_sha256",
                        "model_family",
                        "model_revision",
                        "streaming",
                    )
                    if key in sample_metadata
                },
            }
        conditioning_media = record.get("conditioning_media", [])
        if not isinstance(conditioning_media, list):
            raise ValueError("retained conditioning_media must be a list")
        retained_conditioning = []
        for item in conditioning_media:
            if not isinstance(item, dict):
                raise ValueError("retained conditioning media record must be an object")
            relative = Path(str(item.get("path", "")))
            if relative.is_absolute() or ".." in relative.parts or relative in {
                Path(""),
                Path("."),
            }:
                raise ValueError(f"unsafe retained conditioning media path: {relative}")
            conditioning_path = (resolved_case / relative).resolve(strict=True)
            conditioning_path.relative_to(resolved_case)
            if conditioning_path.is_symlink() or not conditioning_path.is_file():
                raise ValueError(
                    "retained conditioning media is not a regular case file: "
                    f"{relative}"
                )
            actual_conditioning_hash = _sha256_file(conditioning_path)
            if item.get("sha256") != actual_conditioning_hash:
                raise ValueError(
                    f"retained conditioning media hash mismatch: {relative}"
                )
            if item.get("size_bytes") != conditioning_path.stat().st_size:
                raise ValueError(
                    f"retained conditioning media size mismatch: {relative}"
                )
            retained_conditioning.append(
                {
                    "path": relative.as_posix(),
                    "sha256": actual_conditioning_hash,
                    "size_bytes": conditioning_path.stat().st_size,
                }
            )
        if retained_conditioning:
            sample["conditioning_media"] = retained_conditioning
        samples.append(sample)

    manifest = {
        "schema_version": "1.0",
        "modality": modality,
        "source_run_id": source_run_id,
        "sample_count": len(samples),
        "samples": samples,
    }
    destination = case_dir / f"deferred-{modality}-artifacts.json"
    _atomic_json(destination, manifest)
    return destination


def capture_artifact_manifest(
    *,
    samples_path: Path,
    output_dir: Path,
    modality: str,
    source_run_id: str,
    replace_existing: bool = False,
) -> Path:
    """Copy explicitly listed artifacts and write a closed manifest.

    ``samples_path`` is JSONL.  Every row requires ``sample_id``, ``path`` and
    ``reference``; ``prompt`` is optional.  The source path is resolved before
    copying and symlinks are rejected. Existing sets are protected by default;
    reviewed baseline workflows may opt into a transactional replacement so
    the canonical directory name remains stable across updates.
    """

    if modality not in {"image", "video", "audio"}:
        raise ValueError(f"unsupported modality: {modality!r}")
    source = samples_path.resolve(strict=True)
    rows = _read_jsonl(source)
    if not rows:
        raise ValueError("artifact sample list is empty")
    if output_dir.exists() and not replace_existing:
        raise FileExistsError(f"artifact set already exists: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
    )
    try:
        files_dir = temporary / "files"
        files_dir.mkdir()
        records = []
        seen: set[str] = set()
        for sequence, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"sample row {sequence + 1} is not an object")
            sample_id = str(row.get("sample_id", "")).strip()
            if not sample_id or sample_id in seen:
                raise ValueError(f"sample_id is empty or duplicated: {sample_id!r}")
            seen.add(sample_id)
            raw_path = Path(str(row.get("path", ""))).expanduser()
            candidate = raw_path if raw_path.is_absolute() else source.parent / raw_path
            if candidate.is_symlink():
                raise ValueError(f"sample source must not be a symlink: {raw_path}")
            resolved = candidate.resolve(strict=True)
            if not resolved.is_file():
                raise ValueError(f"sample source is not a regular file: {raw_path}")
            reference = row.get("reference")
            if not isinstance(reference, str):
                raise ValueError(f"sample {sample_id!r} requires a string reference")
            suffix = resolved.suffix.casefold()
            target = files_dir / f"{sequence:06d}-{_safe_id(sample_id)}{suffix}"
            shutil.copyfile(resolved, target)
            records.append(
                {
                    "sample_id": sample_id,
                    "path": target.relative_to(temporary).as_posix(),
                    "sha256": _sha256_file(target),
                    "size_bytes": target.stat().st_size,
                    "reference": reference,
                    "prompt": str(row.get("prompt", "")),
                    "source_sha256": _sha256_file(resolved),
                }
            )
        manifest = {
            "schema_version": "1.0",
            "modality": modality,
            "source_run_id": source_run_id,
            "sample_count": len(records),
            "samples": records,
        }
        (temporary / "artifacts.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _fsync_tree(temporary)
        previous: Path | None = None
        if output_dir.exists():
            previous = output_dir.with_name(
                f".{output_dir.name}.previous.{os.getpid()}"
            )
            if previous.exists():
                raise FileExistsError(
                    f"baseline replacement is already active: {previous}"
                )
            os.replace(output_dir, previous)
        try:
            os.replace(temporary, output_dir)
        except BaseException:
            if previous is not None:
                os.replace(previous, output_dir)
            raise
        if previous is not None:
            shutil.rmtree(previous)
        return output_dir / "artifacts.json"
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def capture_artifact_subset(
    *,
    source_manifest: Path,
    output_dir: Path,
    modality: str,
    source_run_id: str,
    sample_count: int,
) -> Path:
    """Create a closed prefix subset from an already verified artifact set."""

    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    manifest_path = source_manifest.resolve(strict=True)
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source.get("modality") != modality:
        raise ValueError(
            f"source modality {source.get('modality')!r} does not match {modality!r}"
        )
    samples = source.get("samples")
    if not isinstance(samples, list) or len(samples) < sample_count:
        raise ValueError(
            f"source manifest has fewer than {sample_count} samples"
        )

    rows = []
    for sequence, sample in enumerate(samples[:sample_count]):
        if not isinstance(sample, dict):
            raise ValueError(f"source sample {sequence + 1} is not an object")
        relative = Path(str(sample.get("path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe source artifact path: {relative}")
        candidate = manifest_path.parent / relative
        if candidate.is_symlink():
            raise ValueError(f"source artifact must not be a symlink: {relative}")
        artifact = candidate.resolve(strict=True)
        artifact.relative_to(manifest_path.parent)
        if not artifact.is_file():
            raise ValueError(f"source artifact is not a regular file: {relative}")
        actual_hash = _sha256_file(artifact)
        if sample.get("sha256") != actual_hash:
            raise ValueError(f"source artifact hash mismatch: {relative}")
        if sample.get("size_bytes") != artifact.stat().st_size:
            raise ValueError(f"source artifact size mismatch: {relative}")
        rows.append({
            "sample_id": sample.get("sample_id"),
            "path": str(artifact),
            "reference": sample.get("reference"),
            "prompt": sample.get("prompt", ""),
        })

    descriptor, temporary_name = tempfile.mkstemp(
        prefix="pairwise-subset-", suffix=".jsonl"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return capture_artifact_manifest(
            samples_path=temporary,
            output_dir=output_dir,
            modality=modality,
            source_run_id=source_run_id,
        )
    finally:
        temporary.unlink(missing_ok=True)


def _read_jsonl(path: Path) -> list[Any]:
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSONL at line {line_number}: {error}") from error
    return rows


def _safe_id(value: str) -> str:
    normalized = "".join(
        character if character.isalnum() or character in "-_" else "-"
        for character in value
    )
    normalized = normalized.strip("-")
    if not normalized:
        raise ValueError(f"sample_id has no safe filename characters: {value!r}")
    return normalized[:80]


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    descriptor = os.open(root, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--samples",
        type=Path,
        help="JSONL rows with sample_id/path/reference",
    )
    source.add_argument(
        "--source-manifest",
        type=Path,
        help="verified artifacts.json to subset without an intermediate JSONL",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        help="required prefix size when --source-manifest is used",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--modality", choices=("image", "video", "audio"), required=True
    )
    parser.add_argument("--source-run-id", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.source_manifest is not None:
        if arguments.sample_count is None:
            raise ValueError("--sample-count is required with --source-manifest")
        manifest = capture_artifact_subset(
            source_manifest=arguments.source_manifest,
            output_dir=arguments.output_dir,
            modality=arguments.modality,
            source_run_id=arguments.source_run_id,
            sample_count=arguments.sample_count,
        )
    else:
        if arguments.sample_count is not None:
            raise ValueError("--sample-count is only valid with --source-manifest")
        manifest = capture_artifact_manifest(
            samples_path=arguments.samples,
            output_dir=arguments.output_dir,
            modality=arguments.modality,
            source_run_id=arguments.source_run_id,
        )
    print(json.dumps({"manifest": str(manifest.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
