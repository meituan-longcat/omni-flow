"""Exact, marker-verified shared-memory directory ownership for model CI."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from .artifacts import ArtifactStore


class OwnedSharedMemoryError(RuntimeError):
    pass


class OwnedSharedMemory:
    def __init__(
        self, store: ArtifactStore, *, parent: str | Path | None = None
    ) -> None:
        self.store = store
        self.run_id = store.context.run_id
        candidate = Path(parent) if parent else Path("/dev/shm")
        if not candidate.is_dir() or not os.access(candidate, os.W_OK):
            candidate = Path("/tmp")
        self.path = candidate / f"omni-ci-{self.run_id}"
        self.marker_path = self.path / ".omni-ci-owner.json"
        self.artifact_path = store.run_root / "owned_shm.json"
        self._record: dict[str, Any] | None = None

    @property
    def environment(self) -> dict[str, str]:
        if self._record is None:
            raise OwnedSharedMemoryError("owned shared-memory directory is not ready")
        return {
            "OMNI_FLOW_SHM_PREFIX": str(self.path),
            # MediaBlobStore otherwise falls back to the shared global
            # /dev/shm/omni_flow_media directory, which may be owned by a
            # different user. Keep media blobs inside the same exact,
            # marker-verified CI allocation as tmp buffers.
            "OMNI_FLOW_MEDIA_ROOT": str(self.path / "media"),
        }

    def start(self) -> dict[str, Any]:
        if self.path.exists() or self.path.is_symlink():
            self._remove_exact(require_current_record=False)
        self.path.mkdir(mode=0o700, parents=False, exist_ok=False)
        self.path.chmod(0o700)
        stat = self.path.stat()
        record = {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "path": str(self.path),
            "uid": os.getuid(),
            "inode": stat.st_ino,
            "device": stat.st_dev,
            "status": "ready",
            "created_at": time.time(),
        }
        temporary = self.path / f".owner.{os.getpid()}.tmp"
        temporary.write_text(
            json.dumps(record, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, self.marker_path)
        self._record = record
        self.store.atomic_write_json(self.artifact_path, record)
        return self.report()

    def stop(self) -> dict[str, Any]:
        if self.path.exists() or self.path.is_symlink():
            self._remove_exact(require_current_record=True)
        if self._record is None:
            self._record = {
                "schema_version": "1.0",
                "run_id": self.run_id,
                "path": str(self.path),
                "uid": os.getuid(),
            }
        self._record.update({"status": "stopped", "stopped_at": time.time()})
        self.store.atomic_write_json(self.artifact_path, self._record)
        return self.report()

    def report(self) -> dict[str, Any]:
        record = self._record or {}
        return {
            "enabled": True,
            "status": record.get("status", "unknown"),
            "path": str(self.path),
            "marker": str(self.marker_path),
            "artifact": str(self.artifact_path),
            "inode": record.get("inode"),
        }

    def _remove_exact(self, *, require_current_record: bool) -> None:
        if self.path.is_symlink() or not self.path.is_dir():
            raise OwnedSharedMemoryError(
                f"refusing to remove non-directory shared-memory path: {self.path}"
            )
        try:
            marker = json.loads(self.marker_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise OwnedSharedMemoryError(
                f"refusing to remove shared memory without a valid marker: {self.path}"
            ) from error
        stat = self.path.stat()
        mismatch = (
            marker.get("run_id") != self.run_id
            or marker.get("uid") != os.getuid()
            or marker.get("inode") != stat.st_ino
            or marker.get("device") != stat.st_dev
        )
        if require_current_record and self._record is not None:
            mismatch = mismatch or marker.get("inode") != self._record.get("inode")
        if mismatch:
            raise OwnedSharedMemoryError(
                f"refusing to remove shared memory without exact run ownership: {self.path}"
            )
        shutil.rmtree(self.path)
