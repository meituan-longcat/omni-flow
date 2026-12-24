"""Canonical artifact layout and atomic metadata writes."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .context import RunContext, validate_id


_PRUNED_CASE_SUBDIRS = frozenset(
    {
        "outputs",
        "logs",
        "request",
        "response",
        "metrics",
        "assertions",
        "progress",
        "managed_redis",
        "managed_judges",
        "baseline-audit",
    }
)


def find_case_artifacts(root: Path, relative_path: str) -> list[Path]:
    """Find canonical case-relative artifacts without descending into bulk subdirs."""

    if not root.is_dir():
        return []
    matches: list[Path] = []
    for dirpath, dirnames, _filenames in os.walk(root):
        current = Path(dirpath)
        candidate = current / relative_path
        if candidate.is_file():
            matches.append(candidate)
        dirnames[:] = sorted(
            name for name in dirnames if name not in _PRUNED_CASE_SUBDIRS
        )
    return sorted(matches, key=lambda item: item.as_posix())


@dataclass(frozen=True)
class ArtifactRecord:
    path: str
    size_bytes: int
    sha256: str
    mime_type: str


class ArtifactStore:
    def __init__(self, context: RunContext) -> None:
        self.context = context
        self.run_root = context.artifact_root / context.run_id
        self.run_root.mkdir(parents=True, exist_ok=True)

    def case_dir(
        self, suite_id: str, run_id: str, iteration: int, case_id: str = "case"
    ) -> Path:
        for field, value in (
            ("suite_id", suite_id),
            ("run_id", run_id),
            ("case_id", case_id),
        ):
            validate_id(value, field)
        if iteration < 1:
            raise ValueError("iteration must be >= 1")
        path = (
            self.run_root
            / "cases"
            / self.context.model
            / self.context.variant
            / self.context.level
            / suite_id
            / run_id
            / f"iteration-{iteration:03d}"
            / case_id
        )
        self._ensure_case_layout(path)
        return path

    @staticmethod
    def _ensure_case_layout(path: Path) -> None:
        for relative in (
            "request",
            "response",
            "outputs/text",
            "outputs/images",
            "outputs/audio",
            "outputs/video",
            "metrics",
            "assertions",
            "logs/nodes",
            "progress",
        ):
            (path / relative).mkdir(parents=True, exist_ok=True)

    def atomic_write_json(self, path: str | Path, value: Any) -> Path:
        return self.atomic_write_text(
            path,
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )

    def atomic_write_text(self, path: str | Path, value: str) -> Path:
        destination = self._resolve_under_root(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        return destination

    def import_file(
        self, source: str | Path, destination: str | Path
    ) -> ArtifactRecord:
        source_path = Path(source)
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        target = self._resolve_under_root(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(
            f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        shutil.copyfile(source_path, temporary)
        os.replace(temporary, target)
        return self.describe(target)

    def describe(self, path: str | Path) -> ArtifactRecord:
        target = self._resolve_under_root(path)
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        return ArtifactRecord(
            path=target.relative_to(self.run_root).as_posix(),
            size_bytes=target.stat().st_size,
            sha256=digest.hexdigest(),
            mime_type=mime,
        )

    def _resolve_under_root(self, path: str | Path) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.run_root / candidate
        candidate = candidate.resolve()
        try:
            candidate.relative_to(self.run_root.resolve())
        except ValueError as error:
            raise ValueError(f"artifact path escapes run root: {path}") from error
        return candidate
