"""Isolated static/unit stage covering every repository test-like file.

Python tests execute with pytest.  Shell files whose basename starts with
``test`` or ends in ``_test.sh`` receive a blocking ``bash -n`` static check;
GPU/model E2E shell bodies belong to the later resource-qualified model stage.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fcntl
import fnmatch
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from omni_flow.utils.redis_management.owned import discover_redis_server



_RUNTIME_DIRECTORY_NAMES = frozenset(
    {
        "artifacts",
        "output",
        "outputs",
        "result",
        "results",
        "runs",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)
_GIT_REPOSITORY_ENVIRONMENT_NAMES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
)
_STATIC_OWNERSHIP_FILE = "runtime_ownership.json"
_STATIC_RESOURCE_MARKER = ".omni-ci-static-ownership.json"
_STATIC_TOKEN_ENV = "OMNI_CI_STATIC_OWNERSHIP_TOKEN"
_STATIC_ARTIFACT_ENV = "OMNI_CI_STATIC_ARTIFACT_ROOT"


class _StaticTermination(KeyboardInterrupt):
    """Turn TERM/INT into normal Python unwinding so owned resources are closed."""

    def __init__(self, signum: int):
        super().__init__(f"received signal {signum}")
        self.signum = signum


def _acquire_static_run_lock(artifact_root: Path, run_id: str):
    """Take a non-blocking artifact lock held for the complete static process."""

    lock_key = hashlib.sha256(
        f"{artifact_root.resolve()}\0{run_id}".encode("utf-8")
    ).hexdigest()
    # Dolphin/FUSE workspaces do not necessarily provide reliable flock.
    # Coordination is machine-local, so place the authoritative fd lock on the
    # runner's local tmp filesystem while recording the absolute artifact root
    # in its payload for auditability.
    path = (
        Path(tempfile.gettempdir()).resolve()
        / "omni-ci-static-locks"
        / f"{lock_key}.lock"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.seek(0)
        owner = handle.read().strip() or "unknown owner"
        handle.close()
        raise RuntimeError(
            f"static run {run_id!r} is already active for {artifact_root}: {owner}"
        ) from error
    except OSError as error:
        handle.close()
        raise RuntimeError(
            f"static run lock is unavailable at {path}: {error}"
        ) from error
    handle.seek(0)
    handle.truncate()
    json.dump(
        {
            "schema_version": "1.0",
            "artifact_root": str(artifact_root.resolve()),
            "run_id": run_id,
            "owner": _process_identity(os.getpid()),
        },
        handle,
        ensure_ascii=False,
        sort_keys=True,
    )
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())
    return handle


def _release_static_run_lock(handle: Any) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


class _StaticRuntimeOwnership:
    """Artifact-backed ownership for disposable static-stage resources.

    Directory names alone are not an ownership boundary: every pipeline static
    child is named ``stage``.  The artifact-local record and a random token in
    each resource directory must agree before a resume may remove anything.
    Child processes receive the same token in their environment, which permits
    exact recovery even if the static parent was killed without unwinding.
    """

    def __init__(
        self,
        artifact_root: Path,
        run_id: str,
        token: str,
        *,
        state: dict[str, Any] | None = None,
        temp_parent: Path | None = None,
        shm_parent: Path | None = None,
    ) -> None:
        if not re.fullmatch(r"[0-9a-f]{32}", token):
            raise ValueError("invalid static runtime ownership token")
        self.artifact_root = artifact_root.resolve()
        self.run_id = run_id
        self.safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "-", run_id)
        self.token = token
        self.path = self.artifact_root / _STATIC_OWNERSHIP_FILE
        expected_parents = {
            "snapshot": str((temp_parent or Path(tempfile.gettempdir())).resolve()),
            "redis": str((temp_parent or Path(tempfile.gettempdir())).resolve()),
            "shm": str((shm_parent or Path(tempfile.gettempdir())).resolve()),
        }
        if state is not None and state.get("allowed_parents") != expected_parents:
            raise RuntimeError("static runtime allowed-parent contract changed")
        self.allowed_parents = expected_parents
        self.state = state or {
            "schema_version": "1.0",
            "artifact_root": str(self.artifact_root),
            "run_id": run_id,
            "token": token,
            "allowed_parents": expected_parents,
            "resources": {},
        }

    def begin(self) -> None:
        self.state["owner"] = _process_identity(os.getpid())
        self.state["status"] = "running"
        self._write()

    @property
    def child_environment(self) -> dict[str, str]:
        return {
            _STATIC_TOKEN_ENV: self.token,
            _STATIC_ARTIFACT_ENV: str(self.artifact_root),
        }

    def create_directory(self, kind: str, parent: Path) -> Path:
        prefix = _static_resource_prefix(kind, self.safe_run_id)
        name = f"{prefix}{self.token[:12]}"
        resolved_parent = parent.expanduser().resolve()
        if str(resolved_parent) != self.allowed_parents.get(kind):
            raise RuntimeError(
                f"{kind} parent differs from static ownership contract: {resolved_parent}"
            )
        path = resolved_parent / name
        resources = self.state.setdefault("resources", {})
        resources[kind] = {
            "kind": kind,
            "path": str(path),
            "parent": str(resolved_parent),
            "name": name,
        }
        # Persist the deterministic target before mkdir, closing the usual
        # mkdtemp -> record interruption window.  An empty marker-less target
        # can subsequently be reclaimed, but a populated one cannot.
        self._write()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir(mode=0o700, exist_ok=False)
        path_stat = path.stat()
        resources[kind].update(
            {
                "device": path_stat.st_dev,
                "inode": path_stat.st_ino,
            }
        )
        self._write()
        marker = self._marker(kind)
        _atomic_json(self._sidecar_path(kind), marker)
        _atomic_json(path / _STATIC_RESOURCE_MARKER, marker)
        return path

    def register_process(
        self, kind: str, process: subprocess.Popen[Any], **extra: Any
    ) -> None:
        resource = self.state.setdefault("resources", {}).get(kind)
        if not isinstance(resource, dict):
            raise RuntimeError(f"cannot register process for missing {kind} resource")
        resource["process"] = {**_process_identity(process.pid), **extra}
        self._write()

    def remove_directory(self, kind: str) -> bool:
        resource = self.state.get("resources", {}).get(kind)
        if not isinstance(resource, dict):
            return False
        path = _validate_static_resource(self, kind, resource)
        if path is None:
            self._sidecar_path(kind).unlink(missing_ok=True)
            return False
        shutil.rmtree(path)
        self._sidecar_path(kind).unlink(missing_ok=True)
        return True

    def finish(self) -> dict[str, Any]:
        processes = _drain_static_token_processes(
            self.token, self.artifact_root, exclude={os.getpid()}
        )
        removed: list[str] = []
        for kind in ("shm", "redis", "snapshot"):
            if self.remove_directory(kind):
                removed.append(kind)
        self.state["status"] = "cleaned"
        self.state["cleanup"] = {"processes": processes, "removed": removed}
        self._write()
        self.path.unlink(missing_ok=True)
        marker_root = self.artifact_root / "runtime_markers"
        if marker_root.is_dir() and not any(marker_root.iterdir()):
            marker_root.rmdir()
        return {"processes": processes, "removed": removed}

    def _marker(self, kind: str) -> dict[str, Any]:
        resource = self.state.get("resources", {}).get(kind, {})
        return {
            "schema_version": "1.0",
            "artifact_root": str(self.artifact_root),
            "run_id": self.run_id,
            "token": self.token,
            "kind": kind,
            "path": resource.get("path"),
            "parent": resource.get("parent"),
            "device": resource.get("device"),
            "inode": resource.get("inode"),
        }

    def _sidecar_path(self, kind: str) -> Path:
        return self.artifact_root / "runtime_markers" / f"{kind}.json"

    def _write(self) -> None:
        _atomic_json(self.path, self.state)


def _static_resource_prefix(kind: str, safe_run_id: str) -> str:
    prefixes = {
        "snapshot": f"omni-ci-worktree-{safe_run_id}-",
        "redis": f"omni-ci-redis-{safe_run_id}-",
        "shm": f"omni-ci-{safe_run_id}-",
    }
    try:
        return prefixes[kind]
    except KeyError as error:
        raise ValueError(f"unsupported static owned resource: {kind}") from error


def _load_static_runtime_ownership(
    artifact_root: Path,
    run_id: str,
    *,
    temp_parent: Path | None = None,
    shm_parent: Path | None = None,
) -> _StaticRuntimeOwnership | None:
    artifact_root = artifact_root.resolve()
    path = artifact_root / _STATIC_OWNERSHIP_FILE
    if not path.is_file():
        return None
    state = json.loads(path.read_text(encoding="utf-8"))
    token = state.get("token")
    if (
        state.get("schema_version") != "1.0"
        or state.get("artifact_root") != str(artifact_root)
        or state.get("run_id") != run_id
        or not isinstance(token, str)
    ):
        raise RuntimeError(f"invalid static runtime ownership record: {path}")
    return _StaticRuntimeOwnership(
        artifact_root,
        run_id,
        token,
        state=state,
        temp_parent=temp_parent,
        shm_parent=shm_parent,
    )


def _reclaim_static_runtime(
    artifact_root: Path,
    run_id: str,
    *,
    temp_parent: Path | None = None,
    shm_parent: Path | None = None,
) -> dict[str, Any]:
    """Reclaim only resources authenticated by this artifact's exact token."""

    ownership = _load_static_runtime_ownership(
        artifact_root,
        run_id,
        temp_parent=temp_parent,
        shm_parent=shm_parent,
    )
    if ownership is None:
        return {"status": "not_found", "processes": [], "removed": []}
    owner_report: dict[str, Any] | None = None
    owner = ownership.state.get("owner")
    if isinstance(owner, dict) and owner.get("pid") != os.getpid():
        if _same_static_owner_process(owner, artifact_root, run_id):
            owner_report = _terminate_pid(int(owner["pid"]), expected=owner)
        else:
            owner_report = {
                "pid": owner.get("pid"),
                "status": "not_running_or_identity_changed",
            }
    cleanup = ownership.finish()
    return {"status": "reclaimed", "owner": owner_report, **cleanup}


def _validate_static_resource(
    ownership: _StaticRuntimeOwnership,
    kind: str,
    resource: dict[str, Any],
) -> Path | None:
    expected_name = (
        _static_resource_prefix(kind, ownership.safe_run_id) + ownership.token[:12]
    )
    if resource.get("kind") != kind or resource.get("name") != expected_name:
        raise RuntimeError(f"invalid {kind} ownership metadata")
    raw_path = resource.get("path")
    if not isinstance(raw_path, str):
        raise RuntimeError(f"missing {kind} ownership path")
    path = Path(raw_path)
    expected_parent = ownership.allowed_parents.get(kind)
    if (
        not path.is_absolute()
        or path.name != expected_name
        or resource.get("parent") != expected_parent
        or str(path.parent) != expected_parent
    ):
        raise RuntimeError(f"unsafe {kind} ownership path: {path}")
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"refusing non-directory {kind} ownership path: {path}")
    path_stat = path.stat()
    if resource.get("device") is None or resource.get("inode") is None:
        if not any(path.iterdir()):
            return path
        raise RuntimeError(f"refusing unregistered {kind} ownership path: {path}")
    if (
        resource.get("device") != path_stat.st_dev
        or resource.get("inode") != path_stat.st_ino
    ):
        raise RuntimeError(f"refusing replaced {kind} ownership path: {path}")
    expected_marker = ownership._marker(kind)
    sidecar_path = ownership._sidecar_path(kind)
    sidecar_valid = False
    if sidecar_path.is_file() and not sidecar_path.is_symlink():
        try:
            sidecar_valid = (
                json.loads(sidecar_path.read_text(encoding="utf-8")) == expected_marker
            )
        except (OSError, json.JSONDecodeError):
            sidecar_valid = False
    marker_path = path / _STATIC_RESOURCE_MARKER
    marker_valid = False
    if marker_path.is_file() and not marker_path.is_symlink():
        try:
            marker_valid = (
                json.loads(marker_path.read_text(encoding="utf-8")) == expected_marker
            )
        except (OSError, json.JSONDecodeError):
            marker_valid = False
    if not sidecar_valid and not marker_valid:
        # This is only safe in the tiny create-before-marker interruption
        # window.  Never remove populated marker-less directories.
        if not any(path.iterdir()):
            return path
        raise RuntimeError(f"refusing unauthenticated {kind} ownership path: {path}")
    return path


def _process_identity(pid: int) -> dict[str, Any]:
    return {
        "pid": pid,
        "start_ticks": _process_start_ticks(pid),
        "cmdline_sha256": hashlib.sha256(_process_cmdline(pid)).hexdigest(),
    }


def _process_start_ticks(pid: int) -> int:
    value = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
    fields = value.rsplit(")", 1)[1].split()
    return int(fields[19])


def _process_cmdline(pid: int) -> bytes:
    return (Path("/proc") / str(pid) / "cmdline").read_bytes()


def _same_process(identity: dict[str, Any]) -> bool:
    try:
        pid = int(identity["pid"])
        return (
            _process_start_ticks(pid) == int(identity["start_ticks"])
            and hashlib.sha256(_process_cmdline(pid)).hexdigest()
            == identity["cmdline_sha256"]
        )
    except (KeyError, OSError, ProcessLookupError, ValueError):
        return False


def _same_static_owner_process(
    identity: dict[str, Any], artifact_root: Path, run_id: str
) -> bool:
    """Require both PID identity and the exact static CLI artifact contract."""

    if not _same_process(identity):
        return False
    try:
        arguments = [
            value.decode("utf-8", errors="surrogateescape")
            for value in _process_cmdline(int(identity["pid"])).split(b"\0")
            if value
        ]
        module_index = arguments.index("-m")
        if arguments[module_index + 1] != "omni_flow.ci.static":
            return False
        artifact_index = arguments.index("--artifact-root")
        run_index = arguments.index("--run-id")
        configured_root = Path(arguments[artifact_index + 1]).resolve()
        return (
            configured_root == artifact_root.resolve().parent
            and arguments[run_index + 1] == run_id
        )
    except (IndexError, OSError, ValueError):
        return False


def _matching_static_token_processes(
    token: str, artifact_root: Path
) -> list[tuple[int, dict[str, Any], int | None]]:
    expected = {
        f"{_STATIC_TOKEN_ENV}={token}".encode(),
        f"{_STATIC_ARTIFACT_ENV}={artifact_root.resolve()}".encode(),
    }
    matches: list[tuple[int, dict[str, Any], int | None]] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        pidfd = _open_pidfd(pid)
        try:
            identity = _process_identity(pid)
            environment = set((entry / "environ").read_bytes().split(b"\0"))
            if pidfd is None and not _same_process(identity):
                continue
        except (OSError, PermissionError, ProcessLookupError):
            if pidfd is not None:
                os.close(pidfd)
            continue
        if expected <= environment:
            matches.append((pid, identity, pidfd))
        elif pidfd is not None:
            os.close(pidfd)
    return sorted(matches, key=lambda item: item[0])


def _terminate_static_token_processes(
    token: str, artifact_root: Path, *, exclude: set[int] | None = None
) -> list[dict[str, Any]]:
    blocked = exclude or set()
    reports: list[dict[str, Any]] = []
    for pid, identity, pidfd in _matching_static_token_processes(token, artifact_root):
        if pid in blocked:
            if pidfd is not None:
                os.close(pidfd)
            continue
        reports.append(_terminate_pid(pid, expected=identity, pidfd=pidfd))
    return reports


def _drain_static_token_processes(
    token: str, artifact_root: Path, *, exclude: set[int] | None = None
) -> list[dict[str, Any]]:
    """Terminate until the exact token is absent in two consecutive scans."""

    reports: list[dict[str, Any]] = []
    quiet_scans = 0
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        current = _terminate_static_token_processes(
            token, artifact_root, exclude=exclude
        )
        if current:
            reports.extend(current)
            quiet_scans = 0
        else:
            quiet_scans += 1
            if quiet_scans >= 2:
                return reports
        time.sleep(0.05)
    remaining = _matching_static_token_processes(token, artifact_root)
    remaining_pids = [pid for pid, _identity, _pidfd in remaining]
    for _pid, _identity, pidfd in remaining:
        if pidfd is not None:
            os.close(pidfd)
    if remaining_pids:
        raise RuntimeError(f"static owned processes did not exit: {remaining_pids}")
    return reports


def _terminate_pid(
    pid: int,
    *,
    expected: dict[str, Any] | None = None,
    pidfd: int | None = None,
) -> dict[str, Any]:
    if pidfd is None:
        pidfd = _open_pidfd(pid)
    try:
        if pidfd is None:
            # A check-then-os.kill fallback has an unavoidable PID-reuse race.
            # Fail closed; resume must never trade leaked owned resources for
            # a chance of signalling an unrelated/shared process.
            return {"pid": pid, "status": "pidfd_unavailable"}
        if expected is not None and not _same_process(expected):
            return {"pid": pid, "status": "identity_changed"}
        try:
            _send_pidfd_signal(pidfd, signal.SIGTERM)
        except ProcessLookupError:
            return {"pid": pid, "status": "already_exited"}
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if expected is not None:
                running = _same_process(expected) and _pid_running(pid)
            else:
                running = _pid_running(pid)
            if not running:
                return {"pid": pid, "status": "terminated"}
            time.sleep(0.02)
        try:
            _send_pidfd_signal(pidfd, signal.SIGKILL)
        except ProcessLookupError:
            return {"pid": pid, "status": "terminated"}
        confirm_deadline = time.monotonic() + 1.0
        while time.monotonic() < confirm_deadline:
            if expected is not None and not _same_process(expected):
                return {"pid": pid, "status": "killed"}
            if not _pid_running(pid):
                return {"pid": pid, "status": "killed"}
            time.sleep(0.02)
        return {"pid": pid, "status": "kill_sent"}
    finally:
        if pidfd is not None:
            os.close(pidfd)


def _open_pidfd(pid: int) -> int | None:
    try:
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            return os.pidfd_open(pid)
        from omni_flow.control_flow import native
        return native().native_process_open_pidfd(pid)
    except (OSError, ImportError, AttributeError):
        return None


def _send_pidfd_signal(pidfd: int, signum: int) -> None:
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(pidfd, signum)
    else:
        from omni_flow.control_flow import native
        native().native_process_send_signal(pidfd, signum)


def _pid_running(pid: int) -> bool:
    try:
        value = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
        state = value.rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except (OSError, ProcessLookupError):
        return False


@contextlib.contextmanager
def _static_termination_signals():
    previous: dict[int, Any] = {}

    def terminate(signum: int, _frame: Any) -> None:
        raise _StaticTermination(signum)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.getsignal(signum)
            signal.signal(signum, terminate)
    except ValueError:
        # Unit callers may invoke main from a non-main thread.  Resume recovery
        # remains available even when Python cannot install signal handlers.
        previous.clear()
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def repository_regular_files(root: Path) -> list[str]:
    """Return outer-repository source files visible to a static CI run.

    ``git ls-files`` deliberately collapses an untracked nested Git repository to
    one directory entry.  Accepting regular files only therefore keeps local
    sibling checkouts (for example ``ci_branch/``) out of the execution image
    while retaining non-ignored, uncommitted CI implementation and test files.
    """

    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        env=_clean_git_environment(),
        capture_output=True,
        check=True,
    )
    paths = result.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    regular_files: list[str] = []
    nested_repository_cache: dict[Path, bool] = {}
    for relative in filter(None, paths):
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"git returned unsafe repository path: {relative!r}")
        if any(part in _RUNTIME_DIRECTORY_NAMES for part in path.parts[:-1]):
            continue
        source = root / path
        try:
            mode = source.lstat().st_mode
        except FileNotFoundError:
            # A tracked deletion is part of the current worktree and must remain
            # absent from the snapshot.
            continue
        if not stat.S_ISREG(mode) or _inside_nested_git_repository(
            root, source, nested_repository_cache
        ):
            continue
        regular_files.append(relative)
    return sorted(regular_files)


def repository_submodule_files(root: Path) -> list[str]:
    """Return files from initialized, registered Git submodules.

    Arbitrary nested repositories remain excluded, but a root-index gitlink is
    part of the pinned source contract and must be present in the disposable
    snapshot.  Use the submodule's explicit git-dir/work-tree pair so shared
    runners can read a checkout owned by the workspace owner without mutating
    global ``safe.directory`` configuration.
    """

    files: list[str] = []
    for _, relative_root in _registered_submodule_entries(root):
        worktree = root / relative_root
        nested_repository_cache: dict[Path, bool] = {}
        git_dir = _submodule_git_dir(worktree)
        listed = subprocess.run(
            [
                "git",
                f"--git-dir={git_dir}",
                f"--work-tree={worktree}",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            env=_clean_git_environment(),
            capture_output=True,
            check=True,
        )
        paths = listed.stdout.decode("utf-8", errors="surrogateescape").split("\0")
        for sub_relative in filter(None, paths):
            sub_path = Path(sub_relative)
            if sub_path.is_absolute() or ".." in sub_path.parts:
                raise ValueError(
                    f"git returned unsafe path for submodule {relative_root}: "
                    f"{sub_relative!r}"
                )
            combined = relative_root / sub_path
            if any(part in _RUNTIME_DIRECTORY_NAMES for part in combined.parts[:-1]):
                continue
            source = root / combined
            try:
                mode = source.lstat().st_mode
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(mode) or _inside_nested_git_repository(
                worktree, source, nested_repository_cache
            ):
                continue
            files.append(combined.as_posix())
    return sorted(files)


def repository_submodule_status(root: Path) -> list[dict[str, Any]]:
    """Report initialization and gitlink identity for every root submodule.

    Static diagnostics intentionally snapshot the exact checked-out submodule
    content, including local patches.  Preflight has a stricter responsibility:
    a model/performance run must not silently use a different commit from the
    gitlink recorded by the outer repository.  Keep that identity check
    explicit and machine-readable instead of relying on human-readable
    ``git submodule status`` prefixes.
    """

    index_entries = {
        relative: sha for sha, relative in _registered_submodule_entries(root)
    }
    head_entries = {relative: sha for sha, relative in _head_submodule_entries(root)}
    records: list[dict[str, Any]] = []
    for relative in sorted(
        set(index_entries) | set(head_entries), key=lambda path: path.as_posix()
    ):
        head_sha = head_entries.get(relative)
        index_sha = index_entries.get(relative)
        worktree = root / relative
        record: dict[str, Any] = {
            "path": relative.as_posix(),
            # Preserve expected_sha for report consumers, but make HEAD (the
            # reproducible outer commit) authoritative.  A staged gitlink is
            # auditable state, not a trusted replacement for that commit.
            "expected_sha": head_sha,
            "head_sha": head_sha,
            "index_sha": index_sha,
            "actual_sha": None,
            "initialized": False,
            "index_matches_head": bool(head_sha and index_sha == head_sha),
            "actual_matches_head": False,
            "matches_gitlink": False,
        }
        try:
            git_dir = _submodule_git_dir(worktree)
            completed = subprocess.run(
                [
                    "git",
                    f"--git-dir={git_dir}",
                    f"--work-tree={worktree}",
                    "rev-parse",
                    "--verify",
                    "HEAD",
                ],
                env=_clean_git_environment(),
                capture_output=True,
                text=True,
                check=True,
            )
            actual_sha = completed.stdout.strip()
            record.update(
                {
                    "actual_sha": actual_sha,
                    "initialized": True,
                    "actual_matches_head": bool(head_sha and actual_sha == head_sha),
                    "matches_gitlink": bool(
                        head_sha and index_sha == head_sha and actual_sha == head_sha
                    ),
                }
            )
        except Exception as error:
            record["error"] = str(error)
        records.append(record)
    return records


def _registered_submodule_entries(root: Path) -> list[tuple[str, Path]]:
    index = subprocess.run(
        ["git", "ls-files", "--stage", "-z"],
        cwd=root,
        env=_clean_git_environment(),
        capture_output=True,
        check=True,
    )
    entries: list[tuple[str, Path]] = []
    for raw in index.stdout.split(b"\0"):
        if not raw:
            continue
        metadata, separator, encoded_path = raw.partition(b"\t")
        fields = metadata.split()
        if not separator or len(fields) < 3 or fields[0] != b"160000":
            continue
        relative = encoded_path.decode("utf-8", errors="surrogateescape")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"git returned unsafe submodule path: {relative!r}")
        expected_sha = fields[1].decode("ascii")
        entries.append((expected_sha, path))
    return sorted(entries, key=lambda item: item[1].as_posix())


def _head_submodule_entries(root: Path) -> list[tuple[str, Path]]:
    """Return gitlinks committed by HEAD, independently of staged changes."""

    tree = subprocess.run(
        ["git", "ls-tree", "-rz", "HEAD", "--"],
        cwd=root,
        env=_clean_git_environment(),
        capture_output=True,
        check=True,
    )
    entries: list[tuple[str, Path]] = []
    for raw in tree.stdout.split(b"\0"):
        if not raw:
            continue
        metadata, separator, encoded_path = raw.partition(b"\t")
        fields = metadata.split()
        if not separator or len(fields) != 3 or fields[0] != b"160000":
            continue
        relative = encoded_path.decode("utf-8", errors="surrogateescape")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"git returned unsafe submodule path: {relative!r}")
        entries.append((fields[2].decode("ascii"), path))
    return sorted(entries, key=lambda item: item[1].as_posix())


def repository_source_files(root: Path) -> list[str]:
    """Return the exact outer + registered-submodule snapshot source closure."""

    return sorted(repository_regular_files(root) + repository_submodule_files(root))


def tracked_test_files(root: Path) -> list[str]:
    return _test_files(repository_regular_files(root), root=root)


def _test_files(source_files: list[str], *, root: Path | None = None) -> list[str]:
    # Explicit pytest file arguments bypass directory collect_ignore rules.
    # Preserve literal repository declarations without importing conftest (and
    # therefore without starting native runtimes in the discovery process).
    root = (root or Path.cwd()).resolve()
    ignored_paths: list[tuple[Path, Path]] = []
    ignored_globs: list[tuple[Path, str]] = []
    for relative in source_files:
        if Path(relative).name != "conftest.py":
            continue
        conftest = root / relative
        declarations_by_name: dict[str, list[str] | tuple[str, ...]] = {}
        for statement in ast.parse(conftest.read_text()).body:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)}
            declarations = names & {"collect_ignore", "collect_ignore_glob"}
            if not declarations:
                continue
            try:
                values = ast.literal_eval(statement.value)
            except (ValueError, TypeError) as error:
                raise ValueError(f"static CI requires literal collection exclusions: {relative}") from error
            if not isinstance(values, (list, tuple)) or any(not isinstance(value, str) for value in values):
                raise ValueError(f"invalid collection exclusions in {relative}")
            for name in declarations:
                declarations_by_name[name] = values
        scope = conftest.parent.resolve()
        ignored_paths.extend((scope, (scope / value).resolve())
                             for value in declarations_by_name.get("collect_ignore", ()))
        ignored_globs.extend((scope, str(scope / value))
                             for value in declarations_by_name.get("collect_ignore_glob", ()))

    def excluded(path: str) -> bool:
        # pytest exclusions govern Python collection, not shell syntax checks.
        if Path(path).suffix != ".py":
            return False
        absolute = (root / path).resolve()
        return any(absolute.is_relative_to(scope) and absolute.is_relative_to(ignored)
                   for scope, ignored in ignored_paths) or any(
            absolute.is_relative_to(scope) and fnmatch.fnmatchcase(str(absolute), pattern)
            for scope, pattern in ignored_globs
        )

    return sorted(
        path
        for path in source_files
        if Path(path).suffix in {".py", ".sh"}
        and (
            Path(path).name.startswith("test")
            or re.search(r"_test\.(?:py|sh)$", Path(path).name)
        )
        and not excluded(path)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m omni_flow.ci.static")
    parser.add_argument("--root", default=".")
    parser.add_argument("--artifact-root", default="artifacts/static")
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--redis-server")
    parser.add_argument(
        "--shm-root",
        help="parent for CI-owned shared-memory files (default: OMNI_CI_SHM_ROOT or /tmp)",
    )
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--collection-timeout", type=int, default=300)
    parser.add_argument("--profile", default="all")
    parser.add_argument("--file", action="append", dest="files")
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.collection_timeout <= 0:
        parser.error("--timeout and --collection-timeout must be positive")

    root = Path(args.root).resolve()
    run_id = args.run_id or time.strftime("static-%Y%m%dT%H%M%SZ", time.gmtime())
    artifact_root = Path(args.artifact_root).resolve() / run_id
    artifact_root.mkdir(parents=True, exist_ok=True)
    static_temp_parent = Path(tempfile.gettempdir()).resolve()
    static_shm_parent = _shm_parent(args.shm_root)
    try:
        run_lock = _acquire_static_run_lock(artifact_root, run_id)
    except RuntimeError as error:
        # Never overwrite the active process's summary/checkpoint.  Exit 75
        # (temporary failure) tells the one-click parent this invocation was
        # refused rather than executed.
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "verdict": "refused",
                    "failure": str(error),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 75
    started = time.time()
    all_files: list[str] = []
    selected = list(args.files or [])
    reclaim: dict[str, Any] = {
        "status": "not_requested",
        "processes": [],
        "removed": [],
    }
    try:
        # Runtime reclamation depends only on the artifact-authenticated
        # ownership record.  Do it before source/fingerprint validation so a
        # changed or temporarily unavailable checkout cannot strand resources.
        if args.resume:
            reclaim = _reclaim_static_runtime(
                artifact_root,
                run_id,
                temp_parent=static_temp_parent,
                shm_parent=static_shm_parent,
            )
        elif (artifact_root / _STATIC_OWNERSHIP_FILE).exists():
            raise RuntimeError(
                "unfinished static runtime exists; use --resume with this run id"
            )
        source_files = repository_regular_files(root)
        submodule_files = repository_submodule_files(root)
        all_files = _test_files(source_files, root=root)
        selected = list(args.files or all_files)
        unknown = sorted(set(selected) - set(all_files))
        if unknown:
            raise ValueError(
                f"requested tests are not repository test files: {unknown}"
            )
        redis_server = _find_redis(args.redis_server)
        fingerprint = _fingerprint(
            root,
            None,
            selected,
            args.profile,
            args.python,
            args.timeout,
            args.collection_timeout,
            submodule_files,
            source_files,
            redis_server,
            static_shm_parent,
        )
        checkpoint_path = artifact_root / "checkpoint.json"
        checkpoint = _load_checkpoint(checkpoint_path, fingerprint, args.resume)
        ownership_token = checkpoint.get("ownership_token")
        if ownership_token is None:
            ownership_token = secrets.token_hex(16)
            checkpoint["ownership_token"] = ownership_token
            _atomic_json(checkpoint_path, checkpoint)
        elif not isinstance(ownership_token, str) or not re.fullmatch(
            r"[0-9a-f]{32}", ownership_token
        ):
            raise ValueError("invalid static ownership token in checkpoint")
    except Exception as error:
        failure_summary: dict[str, Any] = {
            "schema_version": "1.0",
            "stage": "static",
            "run_id": run_id,
            "fingerprint": None,
            "profile": args.profile,
            "python": str(Path(args.python).resolve()),
            "execution_timeout_s": args.timeout,
            "collection_timeout_s": args.collection_timeout,
            "tracked_file_count": len(all_files),
            "discovered_file_count": len(all_files),
            "selected_file_count": len(selected),
            "excluded_files": [],
            "collection": [],
            "files": [],
            "verdict": "failed",
            "resume_reclaim": reclaim,
            "failure": f"static source preflight failed: {error}",
            "duration_ms": (time.time() - started) * 1000,
        }
        try:
            _write_reports(artifact_root, failure_summary)
            print(
                json.dumps(
                    {
                        "run_id": run_id,
                        "verdict": "failed",
                        "discovered_file_count": len(all_files),
                        "selected_file_count": len(selected),
                        "report": str(artifact_root / "summary.md"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        finally:
            _release_static_run_lock(run_lock)
        return 1
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "stage": "static",
        "run_id": run_id,
        "fingerprint": fingerprint,
        "profile": args.profile,
        "python": str(Path(args.python).resolve()),
        "execution_timeout_s": args.timeout,
        "collection_timeout_s": args.collection_timeout,
        "tracked_file_count": len(all_files),
        "discovered_file_count": len(all_files),
        "selected_file_count": len(selected),
        "excluded_files": [
            {"path": path, "reason": "explicit --file selection"}
            for path in all_files
            if path not in selected
        ],
        "collection": [],
        "files": [],
        "verdict": "failed",
        "resume_reclaim": reclaim,
    }
    try:
        ownership = _StaticRuntimeOwnership(
            artifact_root,
            run_id,
            ownership_token,
            temp_parent=static_temp_parent,
            shm_parent=static_shm_parent,
        )
        ownership.begin()
    except Exception:
        _release_static_run_lock(run_lock)
        raise
    interrupted_returncode: int | None = None
    try:
        with _static_termination_signals():
            with _snapshot_worktree(
                root, run_id, source_files, submodule_files, ownership=ownership
            ) as execution_root:
                environment, redis, owned_shm = _environment(
                    execution_root,
                    root,
                    run_id,
                    redis_server,
                    args.shm_root,
                    ownership=ownership,
                )
                summary["snapshot_file_count"] = len(source_files) + len(
                    submodule_files
                )
                summary["snapshot_submodule_file_count"] = len(submodule_files)
                summary["shm_root"] = str(owned_shm.parent)
                try:
                    collection_failed = False
                    for index, path in enumerate(selected, 1):
                        print(
                            f"[static][collect][{index}/{len(selected)}] {path}",
                            flush=True,
                        )
                        cached = checkpoint.get("collection", {}).get(path)
                        if (
                            cached
                            and cached.get("passed")
                            and cached.get("path") == path
                            and _collection_artifacts_complete(artifact_root, cached)
                        ):
                            result = cached
                        else:
                            result = _collect_file(
                                execution_root,
                                path,
                                args.python,
                                environment,
                                artifact_root,
                                args.collection_timeout,
                            )
                            checkpoint.setdefault("collection", {})[path] = result
                            _atomic_json(checkpoint_path, checkpoint)
                        summary["collection"].append(result)
                        collection_failed |= not result["passed"]
                    if collection_failed:
                        summary["failure"] = "one or more test files failed collection"
                    collection_by_path = {
                        item["path"]: item for item in summary["collection"]
                    }
                    for index, path in enumerate(selected, 1):
                        print(
                            f"[static][execute][{index}/{len(selected)}] {path}",
                            flush=True,
                        )
                        collection = collection_by_path[path]
                        if not collection["passed"]:
                            result = _collection_failure_result(
                                artifact_root, collection
                            )
                        else:
                            cached = checkpoint.get("execution", {}).get(path)
                            if (
                                cached
                                and cached.get("passed")
                                and cached.get("path") == path
                                and _artifacts_complete(artifact_root, cached)
                            ):
                                result = cached
                            else:
                                result = _run_file(
                                    execution_root,
                                    path,
                                    args.python,
                                    environment,
                                    artifact_root,
                                    args.timeout,
                                )
                                checkpoint.setdefault("execution", {})[path] = result
                                _atomic_json(checkpoint_path, checkpoint)
                        summary["files"].append(result)
                    summary["empty_test_file_count"] = sum(
                        bool(item.get("empty_test_file")) for item in summary["files"]
                    )
                    summary["verdict"] = (
                        "passed"
                        if all(item["passed"] for item in summary["files"])
                        else "failed"
                    )
                finally:
                    _stop_redis(redis, ownership=ownership)
                    ownership.remove_directory("shm")
    except _StaticTermination as error:
        interrupted_returncode = 128 + error.signum
        summary["failure"] = f"static stage interrupted by signal {error.signum}"
        summary["interrupted"] = True
    except KeyboardInterrupt:
        interrupted_returncode = 130
        summary["failure"] = "static stage interrupted"
        summary["interrupted"] = True
    except Exception as error:
        summary["failure"] = f"static stage runtime failed: {error}"
    finally:
        try:
            summary["runtime_cleanup"] = ownership.finish()
        except Exception as error:
            summary["runtime_cleanup"] = {"status": "failed", "error": str(error)}
            summary["failure"] = (
                f"{summary.get('failure', '')}; static runtime cleanup failed: {error}"
            ).lstrip("; ")
            summary["verdict"] = "failed"
    summary["duration_ms"] = (time.time() - started) * 1000
    try:
        _write_reports(artifact_root, summary)
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "verdict": summary["verdict"],
                    "discovered_file_count": len(all_files),
                    "selected_file_count": len(selected),
                    "report": str(artifact_root / "summary.md"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    finally:
        _release_static_run_lock(run_lock)
    if interrupted_returncode is not None:
        return interrupted_returncode
    return 0 if summary["verdict"] == "passed" else 1


def _environment(
    root: Path,
    source_root: Path,
    run_id: str,
    redis_binary: str | None,
    shm_root: str | None = None,
    *,
    ownership: _StaticRuntimeOwnership | None = None,
):
    redis_server = _find_redis(redis_binary)
    redis_port = _free_port()
    redis_root = (
        ownership.create_directory("redis", Path(tempfile.gettempdir()))
        if ownership is not None
        else Path(tempfile.mkdtemp(prefix=f"omni-ci-redis-{run_id}-"))
    )
    redis_environment = os.environ.copy()
    if ownership is not None:
        redis_environment.update(ownership.child_environment)
    redis = subprocess.Popen(
        [
            redis_server,
            "--bind",
            "127.0.0.1",
            "--port",
            str(redis_port),
            "--daemonize",
            "no",
            "--dir",
            str(redis_root),
            "--save",
            "",
            "--appendonly",
            "no",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=redis_environment,
    )
    try:
        if ownership is not None:
            ownership.register_process("redis", redis, port=redis_port)
        _wait_port(redis_port, redis)
        shm_parent = _shm_parent(shm_root)
        shm_parent.mkdir(parents=True, exist_ok=True)
        owned_shm = (
            ownership.create_directory("shm", shm_parent)
            if ownership is not None
            else Path(tempfile.mkdtemp(prefix=f"omni-ci-{run_id}-", dir=shm_parent))
        )
    except BaseException:
        _stop_redis((redis, redis_root), ownership=ownership)
        raise
    environment = os.environ.copy()
    _ensure_loopback_no_proxy(environment)
    for name in _GIT_REPOSITORY_ENVIRONMENT_NAMES:
        environment.pop(name, None)
    pythonpath = [str(root / "sglang/python"), str(root)]
    if environment.get("PYTHONPATH"):
        for entry in environment["PYTHONPATH"].split(os.pathsep):
            if not entry:
                continue
            if _is_within_source_root(entry, source_root):
                # Preserve source-package search roots, but only inside the
                # isolated snapshot; never import the mutable original tree.
                relative = Path(entry).resolve().relative_to(source_root.resolve())
                entry = str(root / relative)
            if entry not in pythonpath:
                pythonpath.append(entry)
    environment.update(
        {
            "PYTHONPATH": os.pathsep.join(pythonpath),
            # cwd and the advertised repository root both point at the disposable
            # clone.  Do not force GIT_DIR/GIT_WORK_TREE: tests that intentionally
            # create a nested temporary repository must be able to discover it.
            "GIT_CEILING_DIRECTORIES": str(root.parent),
            "OMNI_CI_REPO_ROOT": str(root),
            "OMNI_FLOW_SOURCE_DIR": str(root),
            "SGLANG_SOURCE_DIR": str(root / "sglang"),
            "OMNI_FLOW_SGLANG_PYTHON_PATH": str(root / "sglang" / "python"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "ASCEND_RT_VISIBLE_DEVICES": "",
            "ASCEND_VISIBLE_DEVICES": "",
            "TEST_REDIS_HOST": "127.0.0.1",
            "TEST_REDIS_PORT": str(redis_port),
            "OMNI_FLOW_TEST_REDIS_URL": f"redis://127.0.0.1:{redis_port}/0",
            "OMNI_FLOW_SHM_PREFIX": str(owned_shm),
            "OMNI_CI_RUN_ID": run_id,
            "OMNI_FLOW_SKIP_STALE_CLEANUP": "1",
            "OMNI_CI_DISALLOW_RAY_AUTO": "1",
            # The general static suite exercises lifecycle semantics with the
            # deterministic pyzmq implementation.  The dedicated Rust protocol
            # tests opt back in explicitly, so native coverage is preserved
            # without allowing extension shutdown to abort unrelated test files.
        }
    )
    if ownership is not None:
        environment.update(ownership.child_environment)
    preload = Path(
        "/usr/local/cuda-12.8/nsight-compute-2025.1.0/host/"
        "linux-desktop-glibc_2_11_3-x64/libstdc++.so.6"
    )
    if preload.is_file():
        existing = environment.get("LD_PRELOAD")
        environment["LD_PRELOAD"] = os.pathsep.join(
            item for item in (str(preload), existing) if item
        )
    return environment, (redis, redis_root), owned_shm


def _ensure_loopback_no_proxy(environment: dict[str, str]) -> None:
    """Keep loopback-only tests out of inherited HTTP proxies.

    urllib prefers the lowercase spelling when both variants exist.  Some CI
    hosts export a populated ``NO_PROXY`` together with an empty
    ``no_proxy``; copying that environment sends localhost fixtures through
    the corporate proxy.  Publish one audited value under both spellings
    while preserving every inherited exclusion.
    """

    entries: list[str] = []
    seen: set[str] = set()
    for name in ("NO_PROXY", "no_proxy"):
        for raw in environment.get(name, "").split(","):
            value = raw.strip()
            if value and value not in seen:
                entries.append(value)
                seen.add(value)
    for value in ("127.0.0.1", "localhost", "::1"):
        if value not in seen:
            entries.append(value)
            seen.add(value)
    merged = ",".join(entries)
    environment["NO_PROXY"] = merged
    environment["no_proxy"] = merged


@contextlib.contextmanager
def _snapshot_worktree(
    root: Path,
    run_id: str,
    source_files: list[str] | None = None,
    submodule_files: list[str] | None = None,
    *,
    ownership: _StaticRuntimeOwnership | None = None,
):
    """Copy the current outer worktree into a disposable execution snapshot."""

    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "-", run_id)
    container: Path | None = None
    if ownership is not None:
        container = ownership.create_directory("snapshot", Path(tempfile.gettempdir()))
        snapshot = container / "repo"
    else:
        snapshot = Path(tempfile.mkdtemp(prefix=f"omni-ci-worktree-{safe_run_id}-"))
    try:
        git_environment = _clean_git_environment()
        if ownership is not None:
            git_environment.update(ownership.child_environment)
        subprocess.run(
            [
                "git",
                "clone",
                "--shared",
                "--no-checkout",
                "--quiet",
                str(root),
                str(snapshot),
            ],
            env=git_environment,
            capture_output=True,
            check=True,
        )
        outer_files = (
            source_files if source_files is not None else repository_regular_files(root)
        )
        registered_files = (
            submodule_files
            if submodule_files is not None
            else repository_submodule_files(root)
        )
        for relative in [*outer_files, *registered_files]:
            source = root / relative
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        # --no-checkout leaves an empty index. Preserve the source's staged
        # entries for copied files so git-based audits see the same tracked
        # inputs, without staging untracked files or changing source metadata.
        staged = subprocess.run(
            ["git", "ls-files", "--stage", "-z"], cwd=root,
            env=git_environment, capture_output=True, check=True,
        ).stdout
        copied = set(outer_files) | set(registered_files)
        entries = []
        for entry in staged.split(b"\0"):
            if not entry:
                continue
            metadata, raw_path = entry.split(b"\t", 1)
            relative = os.fsdecode(raw_path)
            if relative in copied or (
                metadata.startswith(b"160000 ")
                and any(path.startswith(relative + "/") for path in registered_files)
            ):
                entries.append(entry)
        subprocess.run(
            ["git", "update-index", "-z", "--index-info"], cwd=snapshot,
            env=git_environment, input=b"\0".join(entries) + (b"\0" if entries else b""),
            capture_output=True, check=True,
        )
        yield snapshot
    finally:
        if ownership is not None:
            ownership.remove_directory("snapshot")
        else:
            shutil.rmtree(snapshot, ignore_errors=True)


def _inside_nested_git_repository(
    root: Path, source: Path, cache: dict[Path, bool] | None = None
) -> bool:
    if cache is None:
        cache = {}
    parent = source.parent
    visited: list[Path] = []
    while parent != root:
        if parent == parent.parent:
            result = False
            break
        if parent in cache:
            result = cache[parent]
            break
        visited.append(parent)
        if (parent / ".git").exists():
            result = True
            break
        parent = parent.parent
    else:
        result = False
    for directory in visited:
        cache[directory] = result
    return result


def _submodule_git_dir(worktree: Path) -> Path:
    marker = worktree / ".git"
    if marker.is_dir():
        return marker.resolve()
    if not marker.is_file():
        raise RuntimeError(
            f"registered submodule is not initialized: {worktree}; "
            "run 'git submodule update --init --recursive'"
        )
    value = marker.read_text(encoding="utf-8").strip()
    prefix = "gitdir:"
    if not value.lower().startswith(prefix):
        raise RuntimeError(f"invalid submodule git marker: {marker}")
    git_dir = Path(value[len(prefix) :].strip())
    if not git_dir.is_absolute():
        git_dir = (worktree / git_dir).resolve()
    if not git_dir.is_dir():
        raise RuntimeError(f"submodule git directory is unavailable: {git_dir}")
    return git_dir


def _clean_git_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in _GIT_REPOSITORY_ENVIRONMENT_NAMES:
        environment.pop(name, None)
    return environment


def _is_within_source_root(entry: str, source_root: Path) -> bool:
    try:
        Path(entry).resolve().relative_to(source_root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _shm_parent(explicit: str | None) -> Path:
    configured = explicit or os.getenv("OMNI_CI_SHM_ROOT") or tempfile.gettempdir()
    return Path(configured).expanduser().resolve()


def _collect_file(root, path, python, environment, artifact_root, timeout):
    key = _path_key(path)
    is_shell = Path(path).suffix == ".sh"
    argv = (
        ["bash", "-n", path]
        if is_shell
        else [
            python,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            path,
        ]
    )
    result = _subprocess(argv, root, environment, timeout)
    stdout_path = artifact_root / "collection" / f"{key}.stdout.txt"
    stderr_path = artifact_root / "collection" / f"{key}.stderr.txt"
    _write_text(stdout_path, result["stdout"])
    _write_text(stderr_path, result["stderr"])
    matches = re.findall(r"(\d+) tests? collected", result["stdout"] + result["stderr"])
    count = (
        1
        if is_shell
        else (
            int(matches[-1])
            if matches
            else sum("::" in line for line in result["stdout"].splitlines())
        )
    )
    passed = result["returncode"] == 0 or (not is_shell and result["returncode"] == 5)
    return {
        "path": path,
        "passed": passed,
        "returncode": result["returncode"],
        "test_count": count,
        "duration_ms": result["duration_ms"],
        "empty_test_file": not is_shell and result["returncode"] == 5,
        "execution_mode": "bash_syntax" if is_shell else "pytest_collection",
        "stdout": str(stdout_path.relative_to(artifact_root)),
        "stderr": str(stderr_path.relative_to(artifact_root)),
        "artifact_sha256": {
            "stdout": _file_sha256(stdout_path),
            "stderr": _file_sha256(stderr_path),
        },
    }


def _run_file(root, path, python, environment, artifact_root, timeout):
    key = _path_key(path)
    junit = artifact_root / "junit" / f"{key}.xml"
    junit.parent.mkdir(parents=True, exist_ok=True)
    previous_junit = junit.with_suffix(".previous.xml")
    if junit.is_file():
        previous_junit.unlink(missing_ok=True)
        os.replace(junit, previous_junit)
    is_shell = Path(path).suffix == ".sh"
    argv = (
        ["bash", "-n", path]
        if is_shell
        else [
            python,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            path,
            f"--junitxml={junit}",
        ]
    )
    result = _subprocess(argv, root, environment, timeout)
    if is_shell:
        _write_shell_junit(junit, path, result)
    stdout_path = artifact_root / "execution" / f"{key}.stdout.txt"
    stderr_path = artifact_root / "execution" / f"{key}.stderr.txt"
    _write_text(stdout_path, result["stdout"])
    _write_text(stderr_path, result["stderr"])
    junit_issue: str | None = None
    if result.get("timed_out"):
        if junit.is_file():
            try:
                shutil.copy2(junit, junit.with_suffix(".partial.xml"))
            except OSError:
                pass
        junit_issue = f"pytest timed out after {result.get('timeout_s')}s"
    try:
        counts, skips = _junit_counts(junit)
        if junit_issue is None and not junit.is_file():
            junit_issue = "pytest did not produce a JUnit report"
    except (ET.ParseError, OSError, ValueError) as error:
        partial = junit.with_suffix(".partial.xml")
        try:
            shutil.copy2(junit, partial)
        except OSError:
            pass
        if junit_issue is None:
            junit_issue = f"pytest produced an invalid JUnit report: {error}"
    if junit_issue is not None:
        _write_execution_failure_junit(junit, path, result, junit_issue)
        counts, skips = _junit_counts(junit)
    passed = junit_issue is None and (
        result["returncode"] == 0 or (not is_shell and result["returncode"] == 5)
    )
    return {
        "path": path,
        "passed": passed,
        "returncode": result["returncode"],
        "duration_ms": result["duration_ms"],
        **counts,
        "skip_reasons": skips,
        "timed_out": bool(result.get("timed_out")),
        "junit_synthesized": junit_issue is not None,
        "junit_issue": junit_issue,
        "empty_test_file": not is_shell and result["returncode"] == 5,
        "execution_mode": "bash_syntax" if is_shell else "pytest",
        "junit": str(junit.relative_to(artifact_root)),
        "stdout": str(stdout_path.relative_to(artifact_root)),
        "stderr": str(stderr_path.relative_to(artifact_root)),
        "artifact_sha256": {
            "junit": _file_sha256(junit),
            "stdout": _file_sha256(stdout_path),
            "stderr": _file_sha256(stderr_path),
        },
    }


def _write_execution_failure_junit(
    path: Path,
    test_file: str,
    result: dict[str, Any],
    issue: str,
) -> None:
    if result.get("timed_out"):
        message = f"pytest timed out after {result.get('timeout_s')}s"
    else:
        message = issue
    suite = ET.Element(
        "testsuite",
        name="static-execution",
        tests="1",
        failures="0",
        errors="1",
        skipped="0",
        time=f"{result['duration_ms'] / 1000:.6f}",
    )
    case = ET.SubElement(
        suite, "testcase", classname="static-execution", name=test_file
    )
    error = ET.SubElement(case, "error", message=message)
    error.text = "\n".join(
        value
        for value in (issue, result.get("stdout", ""), result.get("stderr", ""))
        if value
    )
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def _write_shell_junit(path: Path, test_file: str, result: dict[str, Any]) -> None:
    suite = ET.Element(
        "testsuite",
        name="shell-static",
        tests="1",
        failures="0" if result["returncode"] == 0 else "1",
        errors="0",
        skipped="0",
        time=f"{result['duration_ms'] / 1000:.6f}",
    )
    case = ET.SubElement(suite, "testcase", classname="shell-static", name=test_file)
    if result["returncode"] != 0:
        failure = ET.SubElement(case, "failure", message="bash syntax check failed")
        failure.text = result["stderr"] or result["stdout"]
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def _collection_failure_result(
    artifact_root: Path, collection: dict[str, Any]
) -> dict[str, Any]:
    path = collection["path"]
    junit = artifact_root / "junit" / f"{_path_key(path)}.xml"
    junit.parent.mkdir(parents=True, exist_ok=True)
    suite = ET.Element(
        "testsuite",
        name="collection",
        tests="1",
        failures="1",
        errors="0",
        skipped="0",
        time="0",
    )
    case = ET.SubElement(suite, "testcase", classname="collection", name=path)
    failure = ET.SubElement(case, "failure", message="test collection failed")
    failure.text = f"see {collection['stdout']} and {collection['stderr']}"
    ET.ElementTree(suite).write(junit, encoding="utf-8", xml_declaration=True)
    result = {
        "path": path,
        "passed": False,
        "returncode": collection["returncode"],
        "duration_ms": collection["duration_ms"],
        "tests": 1,
        "failures": 1,
        "errors": 0,
        "skipped": 0,
        "skip_reasons": {},
        "execution_mode": "collection_failed",
        "junit": str(junit.relative_to(artifact_root)),
        "stdout": collection["stdout"],
        "stderr": collection["stderr"],
    }
    result["artifact_sha256"] = {
        "junit": _file_sha256(junit),
        "stdout": _file_sha256(artifact_root / result["stdout"]),
        "stderr": _file_sha256(artifact_root / result["stderr"]),
    }
    return result


def _subprocess(argv, root, environment, timeout):
    started = time.time()
    try:
        completed = subprocess.run(
            argv,
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "duration_ms": (time.time() - started) * 1000,
            "timed_out": False,
            "timeout_s": timeout,
        }
    except subprocess.TimeoutExpired as error:
        return {
            "returncode": 124,
            "stdout": _text(error.stdout),
            "stderr": _text(error.stderr) + f"\ntimed out after {timeout}s\n",
            "duration_ms": (time.time() - started) * 1000,
            "timed_out": True,
            "timeout_s": timeout,
        }


def _write_reports(root: Path, summary: dict[str, Any]) -> None:
    _atomic_json(root / "summary.json", summary)
    aggregate = ET.Element("testsuites", name="omni-flow-static")
    for item in summary.get("files", []):
        path = root / item["junit"]
        if not path.is_file():
            continue
        parsed = ET.parse(path).getroot()
        if parsed.tag == "testsuites":
            aggregate.extend(list(parsed))
        else:
            aggregate.append(parsed)
    ET.ElementTree(aggregate).write(
        root / "junit.xml", encoding="utf-8", xml_declaration=True
    )
    passed = sum(
        item.get("tests", 0)
        - item.get("failures", 0)
        - item.get("errors", 0)
        - item.get("skipped", 0)
        for item in summary.get("files", [])
    )
    skipped = sum(item.get("skipped", 0) for item in summary.get("files", []))
    failed = sum(
        item.get("failures", 0) + item.get("errors", 0)
        for item in summary.get("files", [])
    )
    lines = [
        "# Omni-Flow static CI",
        "",
        f"- Verdict: **{summary['verdict']}**",
        f"- Tracked / selected files: {summary['tracked_file_count']} / {summary['selected_file_count']}",
        f"- Passed / skipped / failed tests: {passed} / {skipped} / {failed}",
        "",
        "| Test file | Verdict | Tests | Skips | Failures |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in summary.get("files", []):
        lines.append(
            f"| {item['path']} | {'passed' if item['passed'] else 'failed'} | "
            f"{item.get('tests', 0)} | {item.get('skipped', 0)} | "
            f"{item.get('failures', 0) + item.get('errors', 0)} |"
        )
    _write_text(root / "summary.md", "\n".join(lines) + "\n")
    html = (
        "<html><body><pre>" + _html_escape("\n".join(lines)) + "</pre></body></html>\n"
    )
    _write_text(root / "summary.html", html)


def _junit_counts(path: Path):
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    reasons: dict[str, int] = {}
    if not path.is_file():
        return counts, reasons
    root = ET.parse(path).getroot()
    suites = list(root) if root.tag == "testsuites" else [root]
    for suite in suites:
        for key in counts:
            counts[key] += int(suite.get(key, "0"))
        for skipped in suite.findall(".//skipped"):
            reason = skipped.get("message") or (skipped.text or "unspecified").strip()
            reasons[reason] = reasons.get(reason, 0) + 1
    return counts, reasons


def _fingerprint(
    root,
    _git_sha,
    files,
    profile,
    python,
    execution_timeout,
    collection_timeout,
    submodule_files=None,
    source_files=None,
    redis_binary=None,
    shm_parent=None,
):
    stat = Path(python).stat()
    redis_path = Path(redis_binary).resolve() if redis_binary else None
    redis_stat = redis_path.stat() if redis_path else None
    value = {
        "root": str(root),
        "files": files,
        "profile": profile,
        "python": str(Path(python).resolve()),
        "python_mtime_ns": stat.st_mtime_ns,
        "execution_timeout_s": execution_timeout,
        "collection_timeout_s": collection_timeout,
        "redis": str(redis_path) if redis_path else None,
        "redis_mtime_ns": redis_stat.st_mtime_ns if redis_stat else None,
        "redis_size": redis_stat.st_size if redis_stat else None,
        "shm_parent": str(Path(shm_parent).resolve()) if shm_parent else None,
        "pythonpath": os.getenv("PYTHONPATH"),
        "ld_preload": os.getenv("LD_PRELOAD"),
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _load_checkpoint(path, fingerprint, resume):
    if not resume or not path.is_file():
        return {"fingerprint": fingerprint, "collection": {}, "execution": {}}
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("fingerprint") != fingerprint:
        raise ValueError(
            "static resume fingerprint does not match files/profile/interpreter"
        )
    return value


def _artifacts_complete(root, item):
    if not all(
        _owned_artifact_file(root, item.get(key))
        for key in ("junit", "stdout", "stderr")
    ) or not _artifact_hashes_complete(root, item, ("junit", "stdout", "stderr")):
        return False
    try:
        parsed = ET.parse(root.resolve() / item["junit"]).getroot()
    except (OSError, ET.ParseError):
        return False
    return parsed.tag in {"testsuite", "testsuites"}


def _collection_artifacts_complete(root: Path, item: dict[str, Any]) -> bool:
    return all(
        _owned_artifact_file(root, item.get(key)) for key in ("stdout", "stderr")
    ) and _artifact_hashes_complete(root, item, ("stdout", "stderr"))


def _owned_artifact_file(root: Path, value: Any) -> bool:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        return False
    resolved_root = root.resolve()
    try:
        path = (resolved_root / value).resolve()
        path.relative_to(resolved_root)
    except (OSError, ValueError):
        return False
    return path.is_file() and not path.is_symlink()


def _artifact_hashes_complete(
    root: Path, item: dict[str, Any], keys: tuple[str, ...]
) -> bool:
    hashes = item.get("artifact_sha256")
    if not isinstance(hashes, dict):
        return False
    for key in keys:
        expected = hashes.get(key)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            return False
        if _file_sha256(root.resolve() / item[key]) != expected:
            return False
    return True


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_redis(explicit):
    candidate = discover_redis_server(explicit)
    if candidate:
        return candidate
    raise RuntimeError("redis-server not found; set REDIS_SERVER_BIN or --redis-server")


def _free_port():
    with socket.socket() as stream:
        stream.bind(("127.0.0.1", 0))
        return stream.getsockname()[1]


def _wait_port(port, process):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if process.poll() is not None:
            detail = _text(process.stderr.read() if process.stderr else b"")
            raise RuntimeError(f"redis-server exited early: {detail}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise TimeoutError(f"redis-server did not listen on dynamic port {port}")


def _stop_redis(
    value,
    *,
    ownership: _StaticRuntimeOwnership | None = None,
):
    process, directory = value
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    if ownership is not None:
        ownership.remove_directory("redis")
    else:
        shutil.rmtree(directory, ignore_errors=True)


def _path_key(path):
    return (
        re.sub(r"[^A-Za-z0-9_.-]", "_", path)
        + "-"
        + hashlib.sha1(path.encode()).hexdigest()[:8]
    )


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _text(value):
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def _html_escape(value):
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


if __name__ == "__main__":
    raise SystemExit(main())
