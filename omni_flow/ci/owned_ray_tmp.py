"""Short, marker-verified Ray temporary directories owned by one CI run."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
from pathlib import Path
from typing import Any

from .artifacts import ArtifactStore


RAY_TMP_ROOT = Path("/tmp")
RAY_TMP_BASENAME_PREFIX = "ocir-"
RAY_TMP_DIGEST_LENGTH = 20
# Ray appends session and socket components below RAY_TMPDIR.  Keep the CI-owned
# prefix deliberately small so those children remain below Linux's 107-byte
# AF_UNIX pathname payload limit even when the human-readable pipeline id is
# very long.
RAY_TMP_PATH_MAX_BYTES = 32


class OwnedRayTempError(RuntimeError):
    """A Ray temporary directory could not be proven to belong to this run."""


class OwnedRayTempDirectory:
    """Manage one short Ray root without ever globbing or deleting by prefix.

    The basename is a stable digest of the exact artifact run root, run id, and
    uid.  Cleanup additionally authenticates the marker and the directory's
    inode/device.  A digest collision or a replaced path therefore fails closed
    instead of deleting another run's data.
    """

    def __init__(self, store: ArtifactStore) -> None:
        self.store = store
        self.run_id = store.context.run_id
        self.run_root = store.run_root.resolve()
        self.uid = os.getuid()
        self.owner_key = self._owner_key()
        basename = (
            RAY_TMP_BASENAME_PREFIX
            + hashlib.sha256(self.owner_key.encode("utf-8")).hexdigest()[
                :RAY_TMP_DIGEST_LENGTH
            ]
        )
        self.path = RAY_TMP_ROOT / basename
        if len(os.fsencode(str(self.path))) > RAY_TMP_PATH_MAX_BYTES:
            raise OwnedRayTempError(
                f"CI Ray temporary path is unexpectedly long: {self.path}"
            )
        self.marker_path = self.path / ".omni-ci-owner.json"
        self.artifact_path = store.run_root / "owned_ray_tmp.json"
        self._record: dict[str, Any] | None = None

    @property
    def environment(self) -> dict[str, str]:
        if self._record is None:
            raise OwnedRayTempError("owned Ray temporary directory is not ready")
        return {"RAY_TMPDIR": str(self.path)}

    def start(self) -> dict[str, Any]:
        if not RAY_TMP_ROOT.is_dir() or not os.access(RAY_TMP_ROOT, os.W_OK):
            raise OwnedRayTempError(
                f"Ray temporary root is not writable: {RAY_TMP_ROOT}"
            )
        if self.path.exists() or self.path.is_symlink():
            self._remove_exact(expected_record=None)
        self.path.mkdir(mode=0o700, parents=False, exist_ok=False)
        self.path.chmod(0o700)
        path_stat = self.path.lstat()
        if not stat.S_ISDIR(path_stat.st_mode):
            raise OwnedRayTempError(
                f"created Ray temporary path is not a directory: {self.path}"
            )
        record = {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "run_root": str(self.run_root),
            "owner_key": self.owner_key,
            "path": str(self.path),
            "uid": self.uid,
            "inode": path_stat.st_ino,
            "device": path_stat.st_dev,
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
            record = self._remove_exact(expected_record=self._record)
        else:
            record = self._record or self._read_artifact_record()
        if record is None:
            record = self._identity_record()
        record.update({"status": "stopped", "stopped_at": time.time()})
        self._record = record
        self.store.atomic_write_json(self.artifact_path, record)
        return self.report()

    def report(self) -> dict[str, Any]:
        record = self._record or {}
        return {
            "enabled": True,
            "status": record.get("status", "unknown"),
            "path": str(self.path),
            "path_bytes": len(os.fsencode(str(self.path))),
            "path_max_bytes": RAY_TMP_PATH_MAX_BYTES,
            "marker": str(self.marker_path),
            "artifact": str(self.artifact_path),
            "inode": record.get("inode"),
        }

    def _owner_key(self) -> str:
        value = {
            "run_id": self.run_id,
            "run_root": str(self.run_root),
            "uid": self.uid,
        }
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _identity_record(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "run_root": str(self.run_root),
            "owner_key": self.owner_key,
            "path": str(self.path),
            "uid": self.uid,
        }

    def _read_artifact_record(self) -> dict[str, Any] | None:
        try:
            value = json.loads(self.artifact_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as error:
            raise OwnedRayTempError(
                f"invalid owned Ray artifact: {self.artifact_path}"
            ) from error
        self._require_identity(value, source=str(self.artifact_path))
        return value

    def _remove_exact(
        self, *, expected_record: dict[str, Any] | None
    ) -> dict[str, Any]:
        try:
            path_stat = self.path.lstat()
        except OSError as error:
            raise OwnedRayTempError(
                f"cannot inspect owned Ray temporary path: {self.path}"
            ) from error
        if not stat.S_ISDIR(path_stat.st_mode) or self.path.is_symlink():
            raise OwnedRayTempError(
                f"refusing to remove non-directory Ray temporary path: {self.path}"
            )
        try:
            marker = json.loads(self.marker_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise OwnedRayTempError(
                f"refusing to remove Ray temporary directory without a valid marker: "
                f"{self.path}"
            ) from error
        self._require_identity(marker, source=str(self.marker_path))
        if (
            marker.get("inode") != path_stat.st_ino
            or marker.get("device") != path_stat.st_dev
        ):
            raise OwnedRayTempError(
                f"refusing to remove Ray temporary directory without exact inode "
                f"ownership: {self.path}"
            )
        if expected_record is not None and (
            marker.get("inode") != expected_record.get("inode")
            or marker.get("device") != expected_record.get("device")
        ):
            raise OwnedRayTempError(
                f"refusing to remove replaced Ray temporary directory: {self.path}"
            )
        shutil.rmtree(self.path)
        return marker

    def _require_identity(self, record: dict[str, Any], *, source: str) -> None:
        expected = self._identity_record()
        mismatched = [
            key
            for key, value in expected.items()
            if key != "schema_version" and record.get(key) != value
        ]
        if mismatched:
            raise OwnedRayTempError(
                "refusing Ray temporary cleanup without exact run ownership; "
                f"mismatched {mismatched} in {source}"
            )
