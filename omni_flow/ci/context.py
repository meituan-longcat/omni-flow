"""Immutable run context and safe identifiers used by the CI harness."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def validate_id(value: str, field: str) -> str:
    if not value or not _SAFE_ID.fullmatch(value):
        raise ValueError(f"{field} must match {_SAFE_ID.pattern}: {value!r}")
    return value


@dataclass(frozen=True)
class RunContext:
    run_id: str
    artifact_root: Path
    model: str
    variant: str
    level: str
    attempt: int = 1

    def __post_init__(self) -> None:
        for field in ("run_id", "model", "variant", "level"):
            validate_id(getattr(self, field), field)
        if self.attempt < 1:
            raise ValueError("attempt must be >= 1")
        object.__setattr__(self, "artifact_root", Path(self.artifact_root).resolve())

    @classmethod
    def create(
        cls,
        *,
        artifact_root: str | Path,
        model: str,
        variant: str,
        level: str,
        pipeline_id: str = "local",
        attempt: int = 1,
        now: datetime | None = None,
    ) -> "RunContext":
        current = now or datetime.now(timezone.utc)
        timestamp = current.strftime("%Y%m%dT%H%M%SZ")
        pipeline = re.sub(r"[^A-Za-z0-9_.-]", "-", pipeline_id)
        run_id = f"{timestamp}-{pipeline}-{attempt}"
        return cls(run_id, Path(artifact_root), model, variant, level, attempt)

    @classmethod
    def from_environment(cls, *, model: str, variant: str, level: str) -> "RunContext":
        attempt = int(os.getenv("OMNI_CI_ATTEMPT", "1"))
        root = Path(os.getenv("OMNI_CI_ARTIFACT_ROOT", "artifacts"))
        run_id = os.getenv("OMNI_CI_RUN_ID")
        if run_id:
            return cls(run_id, root, model, variant, level, attempt)
        return cls.create(
            artifact_root=root,
            model=model,
            variant=variant,
            level=level,
            pipeline_id=os.getenv(
                "CI_PIPELINE_ID", os.getenv("GITHUB_RUN_ID", "local")
            ),
            attempt=attempt,
        )
