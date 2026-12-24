#!/usr/bin/env python3
"""Run one command with request-indexed prompt/reference catalog values.

This adapter keeps concurrent generated-media workloads deterministic without
using a shell.  ``command_stress.py`` supplies ``OMNI_STRESS_REQUEST_ID`` and
``OMNI_STRESS_REQUEST_DIR``; this program selects the matching checked-in row,
writes the exact A/B identity files, substitutes ``{prompt}``, ``{reference}``
and optional ``{media}`` values in argv, and then replaces itself with the
target client. With ``--retain-conditioning-media``, the client consumes a
request-owned input snapshot and ``conditioning.txt`` associates it with the
generated output for CI judging.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


class CatalogCommandError(ValueError):
    """The catalog or stress-run identity is invalid."""


def _rows(path: Path, *, label: str) -> list[str]:
    values = path.read_text(encoding="utf-8").splitlines()
    if not values or any(not value.strip() for value in values):
        raise CatalogCommandError(f"{label} catalog must contain non-empty rows")
    if len(values) != len(set(values)):
        raise CatalogCommandError(f"{label} catalog rows must be distinct")
    return values


def retain_conditioning_input(media: str | Path, request_dir: Path) -> Path:
    """Snapshot the actual client input and declare it for media judging."""
    source = Path(media)
    relative_input = Path("inputs") / ("conditioning" + source.suffix)
    retained_input = request_dir / relative_input
    retained_input.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, retained_input)
    (request_dir / "conditioning.txt").write_text(
        relative_input.as_posix() + "\n", encoding="utf-8"
    )
    return retained_input.resolve()


def render_command(
    *,
    command: list[str],
    prompt_catalog: Path,
    reference_catalog: Path | None,
    media_catalog: Path | None,
    request_id: int,
    request_dir: Path,
    prompt_record_catalog: Path | None = None,
    reference_record_catalog: Path | None = None,
    retain_conditioning_media: bool = False,
) -> list[str]:
    prompts = _rows(prompt_catalog, label="prompt")
    if request_id < 0 or request_id >= len(prompts):
        raise CatalogCommandError(
            f"request id {request_id} is outside prompt catalog size {len(prompts)}"
        )
    references = (
        _rows(reference_catalog, label="reference")
        if reference_catalog is not None
        else None
    )
    if references is not None and len(references) != len(prompts):
        raise CatalogCommandError("prompt and reference catalogs must have equal size")
    prompt_records = (
        _rows(prompt_record_catalog, label="prompt record")
        if prompt_record_catalog is not None
        else prompts
    )
    reference_records = (
        _rows(reference_record_catalog, label="reference record")
        if reference_record_catalog is not None
        else references
    )
    if len(prompt_records) != len(prompts):
        raise CatalogCommandError(
            "prompt and prompt-record catalogs must have equal size"
        )
    if reference_records is not None and len(reference_records) != len(prompts):
        raise CatalogCommandError(
            "prompt and reference-record catalogs must have equal size"
        )
    media_rows = (
        _rows(media_catalog, label="media") if media_catalog is not None else None
    )
    if media_rows is not None and len(media_rows) != len(prompts):
        raise CatalogCommandError("prompt and media catalogs must have equal size")
    prompt = prompts[request_id]
    reference = references[request_id] if references is not None else ""
    media = os.path.expandvars(media_rows[request_id]) if media_rows else ""
    if media_rows is not None and not Path(media).is_file():
        raise CatalogCommandError(f"selected media does not exist: {media}")
    if retain_conditioning_media and not media_rows:
        raise CatalogCommandError("retaining conditioning media requires a media catalog")
    request_dir.mkdir(parents=True, exist_ok=True)
    if retain_conditioning_media:
        media = str(retain_conditioning_input(media, request_dir))
    (request_dir / "prompt.txt").write_text(
        prompt_records[request_id] + "\n", encoding="utf-8"
    )
    if reference_records is not None:
        (request_dir / "reference.txt").write_text(
            reference_records[request_id] + "\n", encoding="utf-8"
        )
    if media_rows is not None:
        (request_dir / "media.txt").write_text(media + "\n", encoding="utf-8")
    return [
        value.replace("{prompt}", prompt)
        .replace("{reference}", reference)
        .replace("{media}", media)
        for value in command
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-catalog", type=Path, required=True)
    parser.add_argument("--reference-catalog", type=Path)
    parser.add_argument("--prompt-record-catalog", type=Path)
    parser.add_argument("--reference-record-catalog", type=Path)
    parser.add_argument("--media-catalog", type=Path)
    parser.add_argument("--retain-conditioning-media", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command and args.command[0] == "--":
        args.command.pop(0)
    if not args.command:
        parser.error("a command is required after --")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        request_id = int(os.environ["OMNI_STRESS_REQUEST_ID"])
        request_dir = Path(os.environ["OMNI_STRESS_REQUEST_DIR"])
        command = render_command(
            command=args.command,
            prompt_catalog=args.prompt_catalog,
            reference_catalog=args.reference_catalog,
            prompt_record_catalog=args.prompt_record_catalog,
            reference_record_catalog=args.reference_record_catalog,
            media_catalog=args.media_catalog,
            retain_conditioning_media=args.retain_conditioning_media,
            request_id=request_id,
            request_dir=request_dir,
        )
    except (KeyError, ValueError) as error:
        raise SystemExit(f"catalog command: {error}") from error
    os.execvp(command[0], command)
    return 127  # pragma: no cover - os.execvp does not return on success.


if __name__ == "__main__":
    raise SystemExit(main())
