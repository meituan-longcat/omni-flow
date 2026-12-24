"""Deterministic per-request prompt selection for concurrent CI workloads."""

from __future__ import annotations

import os
from pathlib import Path


def _select_catalog_entry(
    catalog: str | Path,
    *,
    request_id: str | None,
    require_unique: bool,
) -> str:
    path = Path(catalog).expanduser().resolve(strict=True)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"catalog must be a regular file: {path}")
    entries = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if not entries or any(not entry for entry in entries):
        raise ValueError(f"catalog contains an empty entry: {path}")
    if require_unique and len(set(entries)) != len(entries):
        raise ValueError(f"prompt catalog contains duplicate prompts: {path}")
    raw_id = request_id if request_id is not None else os.environ.get(
        "OMNI_STRESS_REQUEST_ID"
    )
    if raw_id is None or not raw_id.isdigit():
        raise ValueError(
            "OMNI_STRESS_REQUEST_ID must be a non-negative integer when a "
            "prompt catalog is used"
        )
    index = int(raw_id)
    if index >= len(entries):
        raise ValueError(
            f"catalog has {len(entries)} entries but request {index} was requested"
        )
    return entries[index]


def select_prompt(catalog: str | Path, *, request_id: str | None = None) -> str:
    """Return one unique prompt indexed by ``OMNI_STRESS_REQUEST_ID``."""

    return _select_catalog_entry(
        catalog, request_id=request_id, require_unique=True
    )


def select_reference(catalog: str | Path, *, request_id: str | None = None) -> str:
    """Return one non-empty reference; equal transcripts across rows are valid."""

    return _select_catalog_entry(
        catalog, request_id=request_id, require_unique=False
    )


def _write_adjacent_record(media_path: str | Path, name: str, value: str) -> Path:
    """Atomically retain one immutable text record beside generated media."""

    media = Path(media_path).expanduser()
    destination = media.parent / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    try:
        temporary.write_text(value.strip() + "\n", encoding="utf-8")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def write_prompt_record(media_path: str | Path, prompt: str) -> Path:
    """Retain the exact generation condition separately from its reference."""

    return _write_adjacent_record(media_path, "prompt.txt", prompt)


def write_reference_record(media_path: str | Path, reference: str) -> Path:
    """Retain the immutable transcript reference used by audio A/B judges."""

    return _write_adjacent_record(media_path, "reference.txt", reference)
