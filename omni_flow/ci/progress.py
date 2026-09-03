"""Crash-tolerant dataset progress and stable sharding primitives."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ItemStatus = Literal["passed", "failed", "skipped"]


def stable_sample_id(sample: dict[str, Any], id_field: str = "sample_id") -> str:
    explicit = sample.get(id_field)
    if explicit is not None and str(explicit):
        return str(explicit)
    canonical = json.dumps(
        sample, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def shard_for(sample_id: str, shard_count: int) -> int:
    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % shard_count


@dataclass
class DatasetProgress:
    root: Path
    total: int | None = None
    started_at: float = field(default_factory=time.time)
    scheduled: int = 0
    running: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    _completed: set[str] = field(default_factory=set, init=False, repr=False)
    _statuses: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.root = Path(self.root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._load_checkpoint()

    @property
    def completed(self) -> int:
        return self.passed + self.failed + self.skipped

    def is_completed(self, sample_id: str) -> bool:
        return sample_id in self._completed

    def is_passed(self, sample_id: str) -> bool:
        return self._statuses.get(sample_id) == "passed"

    def mark_scheduled(self, count: int = 1) -> None:
        with self._lock:
            self.scheduled += count
            self.running += count
            self._write_snapshot()

    def record(
        self,
        sample_id: str,
        status: ItemStatus,
        *,
        duration_ms: float,
        error: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        if status not in ("passed", "failed", "skipped"):
            raise ValueError(f"unsupported item status: {status}")
        record = {
            "sample_id": sample_id,
            "status": status,
            "duration_ms": duration_ms,
            "error": error,
            "metrics": metrics or {},
            "finished_at": time.time(),
        }
        with self._lock:
            if sample_id in self._completed:
                previous = self._statuses.get(sample_id)
                if previous == "passed":
                    raise ValueError(f"sample already passed: {sample_id}")
                if previous in ("failed", "skipped"):
                    setattr(self, previous, max(0, getattr(self, previous) - 1))
            self.running = max(0, self.running - 1)
            setattr(self, status, getattr(self, status) + 1)
            self._completed.add(sample_id)
            self._statuses[sample_id] = status
            with (self.root / "items.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                )
                stream.flush()
                os.fsync(stream.fileno())
            self._write_checkpoint()
            self._write_snapshot()

    def snapshot(self) -> dict[str, Any]:
        elapsed = max(time.time() - self.started_at, 1e-9)
        rate = self.completed / elapsed
        remaining = None if self.total is None else max(self.total - self.completed, 0)
        eta = None if remaining is None or rate <= 0 else remaining / rate
        return {
            "schema_version": "1.0",
            "total": self.total,
            "scheduled": self.scheduled,
            "running": self.running,
            "completed": self.completed,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "rate_items_s": rate,
            "eta_s": eta,
            "updated_at": time.time(),
        }

    def _load_checkpoint(self) -> None:
        path = self.root / "checkpoint.json"
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self._completed = set(data.get("completed_sample_ids", []))
        self._statuses = dict(data.get("sample_statuses", {}))
        if not self._statuses:
            self._statuses = {sample_id: "passed" for sample_id in self._completed}
        counts = data.get("counts", {})
        self.passed = int(counts.get("passed", 0))
        self.failed = int(counts.get("failed", 0))
        self.skipped = int(counts.get("skipped", 0))
        self.scheduled = self.completed

    def _write_checkpoint(self) -> None:
        self._atomic_json(
            self.root / "checkpoint.json",
            {
                "schema_version": "1.0",
                "completed_sample_ids": sorted(self._completed),
                "sample_statuses": dict(sorted(self._statuses.items())),
                "counts": {
                    "passed": self.passed,
                    "failed": self.failed,
                    "skipped": self.skipped,
                },
            },
        )

    def _write_snapshot(self) -> None:
        self._atomic_json(self.root / "progress.json", self.snapshot())

    @staticmethod
    def _atomic_json(path: Path, value: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
