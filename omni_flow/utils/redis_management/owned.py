"""Run-owned Redis lifecycle for local model CI.

This module intentionally never discovers or stops Redis by port.  Ownership
requires the artifact marker, the exact PID start time, executable identity,
and the ``OMNI_CI_RUN_ID`` entry in ``/proc/<pid>/environ`` to agree.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from omni_flow.ci.artifacts import ArtifactStore


FORBIDDEN_REDIS_PORTS = frozenset({6379, 16379})
_ACTIVE_STATES = frozenset({"starting", "ready", "stopping"})
# The foreground launcher can exit before its Ray actors have completed their
# final heartbeat writes.  Entry deliberately does not own session cleanup, so
# the run-owned Redis boundary must absorb that normal asynchronous shutdown
# tail.  This is only a failure deadline: a clean boundary still returns after
# the three 50 ms stable-zero probes below.
_RESET_QUIESCENCE_TIMEOUT_S = 30.0
_RESET_QUIESCENCE_INTERVAL_S = 0.05
_RESET_STABLE_ZERO_CHECKS = 3


def discover_redis_server(explicit: str | None = None) -> str | None:
    """Resolve Redis consistently for launchers, preflight, and CI runtime."""

    redis_home = Path(
        os.environ.get("OMNI_FLOW_REDIS_HOME", "/opt/omni-flow/redis")
    )
    candidates = (
        explicit,
        os.environ.get("REDIS_SERVER_BIN"),
        shutil.which("redis-server"),
        str(redis_home / "usr/bin/redis-server"),
    )
    for value in candidates:
        if not value:
            continue
        path = Path(value).expanduser().resolve()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


class ManagedRedisError(RuntimeError):
    """A run-owned Redis could not be started or safely reclaimed."""


class ManagedRedis:
    def __init__(
        self,
        store: ArtifactStore,
        *,
        executable: str | None = None,
        host: str = "127.0.0.1",
        startup_timeout_s: float = 10.0,
        attempts: int = 5,
    ) -> None:
        self.store = store
        self.run_id = store.context.run_id
        self.host = host
        self.startup_timeout_s = startup_timeout_s
        self.attempts = attempts
        self.root = store.run_root / "managed_redis"
        self.marker_path = self.root / "ownership.json"
        self.log_path = self.root / "redis.log"
        self.pid_path = self.root / "pid.txt"
        self.server_pidfile = self.root / "redis-server.pid"
        self.preflight_path = self.root / "preflight.json"
        self.reset_audit_path = self.root / "resets.json"
        self._configured_executable = executable
        self._process: subprocess.Popen[bytes] | None = None
        self._log_stream = None
        self._ownership: dict[str, Any] | None = None

    @property
    def environment(self) -> dict[str, str]:
        if not self._ownership or self._ownership.get("status") != "ready":
            raise ManagedRedisError("managed Redis is not ready")
        return {
            "REDIS_HOST": str(self._ownership["host"]),
            "REDIS_PORT": str(self._ownership["port"]),
        }

    def start(self) -> dict[str, Any]:
        executable = self._resolve_executable()
        self.root.mkdir(parents=True, exist_ok=True)
        self._reclaim_same_run_marker()
        self.store.atomic_write_json(
            self.preflight_path,
            {
                "schema_version": "1.0",
                "run_id": self.run_id,
                "executable": executable,
                "host": self.host,
                "port_policy": "dynamic",
                "forbidden_ports": sorted(FORBIDDEN_REDIS_PORTS),
                "passed": True,
            },
        )
        self._log_stream = self.log_path.open("ab")
        failures: list[str] = []
        try:
            for attempt in range(1, self.attempts + 1):
                port = _dynamic_port(self.host)
                if port in FORBIDDEN_REDIS_PORTS:
                    continue
                data_dir = self.root / f"data-attempt-{attempt}-{port}"
                data_dir.mkdir(parents=True, exist_ok=False)
                run_marker = data_dir / "OMNI_CI_RUN_ID"
                run_marker.write_text(f"{self.run_id}\n", encoding="utf-8")
                command = [
                    executable,
                    "--bind",
                    self.host,
                    "--protected-mode",
                    "yes",
                    "--port",
                    str(port),
                    "--daemonize",
                    "no",
                    "--dir",
                    str(data_dir),
                    "--dbfilename",
                    "ci.rdb",
                    "--save",
                    "",
                    "--appendonly",
                    "no",
                    "--pidfile",
                    str(self.server_pidfile),
                    "--logfile",
                    "",
                    "--databases",
                    "1",
                ]
                environment = os.environ.copy()
                environment["OMNI_CI_RUN_ID"] = self.run_id
                process = subprocess.Popen(
                    command,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self._process = process
                start_ticks = _wait_for_start_ticks(process.pid)
                ownership: dict[str, Any] = {
                    "schema_version": "1.0",
                    "run_id": self.run_id,
                    "pid": process.pid,
                    "process_start_ticks": start_ticks,
                    "executable": str(Path(executable).resolve()),
                    "host": self.host,
                    "port": port,
                    "status": "starting",
                    "started_at": time.time(),
                    "log_path": str(self.log_path),
                    "data_dir": str(data_dir),
                    "run_marker": str(run_marker),
                }
                self._ownership = ownership
                self._write_ownership()
                self.store.atomic_write_text(self.pid_path, f"{process.pid}\n")
                try:
                    self._wait_ready(process, port)
                except Exception as error:
                    failures.append(f"attempt {attempt}, port {port}: {error}")
                    if _process_alive(process.pid):
                        self._terminate_owned(ownership)
                    process.wait(timeout=2)
                    ownership["status"] = "failed"
                    ownership["failure"] = str(error)
                    ownership["stopped_at"] = time.time()
                    self._write_ownership()
                    self._process = None
                    continue
                ownership["status"] = "ready"
                ownership["ready_at"] = time.time()
                self._write_ownership()
                preflight = json.loads(self.preflight_path.read_text(encoding="utf-8"))
                preflight.update({"port": port, "pid": process.pid})
                self.store.atomic_write_json(self.preflight_path, preflight)
                return self.report()
        finally:
            if self._process is None and self._log_stream is not None:
                self._log_stream.close()
                self._log_stream = None
        raise ManagedRedisError(
            "managed Redis did not become ready: " + "; ".join(failures)
        )

    def stop(self) -> dict[str, Any]:
        ownership = self._ownership or self._load_marker()
        if not ownership:
            return {"enabled": True, "status": "not_started", "host": self.host}
        if ownership.get("run_id") != self.run_id:
            raise ManagedRedisError(
                "refusing to stop managed Redis with a different run marker"
            )
        pid = ownership.get("pid")
        if isinstance(pid, int) and _process_alive(pid):
            ownership["status"] = "stopping"
            self._ownership = ownership
            self._write_ownership()
            self._terminate_owned(ownership)
        if self._process is not None:
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired as error:
                raise ManagedRedisError("owned Redis did not exit") from error
            self._process = None
        ownership["status"] = "stopped"
        ownership["stopped_at"] = time.time()
        self._ownership = ownership
        self._write_ownership()
        if self._log_stream is not None:
            self._log_stream.close()
            self._log_stream = None
        return self.report()

    def reset_database(self, *, boundary: str) -> dict[str, Any]:
        """Clear the run-owned database at a stopped-deployment boundary.

        A CI Redis is private to one run and is configured with exactly one
        database.  Resetting it only after the preceding deployment has been
        stopped gives the next suite a fresh control/session namespace while
        keeping session lifetime out of model Entry implementations.
        """

        ownership = self._ownership or self._load_marker()
        if not ownership or ownership.get("status") != "ready":
            raise ManagedRedisError("managed Redis is not ready for reset")
        pid = ownership.get("pid")
        if not isinstance(pid, int) or not _process_alive(pid):
            raise ManagedRedisError("managed Redis is not alive for reset")
        reason = _ownership_mismatch(ownership, self.run_id)
        if reason:
            raise ManagedRedisError(
                "refusing to reset Redis without exact run ownership: " + reason
            )
        host = str(ownership["host"])
        port = int(ownership["port"])
        keys_before = _redis_integer_command(host, port, ("DBSIZE",))
        keys_removed = 0
        flush_attempts = 0
        stable_zero_checks = 0
        keys_after = keys_before
        deadline = time.monotonic() + _RESET_QUIESCENCE_TIMEOUT_S

        # FLUSHDB itself is synchronous, but a just-stopped Ray/model process
        # can finish an already-issued Redis write after the first FLUSHDB.
        # Require a short stable-zero window and flush any such late writes.
        # A persistent writer still fails closed at the deadline.
        while stable_zero_checks < _RESET_STABLE_ZERO_CHECKS:
            if flush_attempts == 0 or keys_after:
                keys_removed += keys_after
                # Plain FLUSHDB also works on older Redis versions present on
                # some GPU CI hosts.
                _redis_ok_command(host, port, ("FLUSHDB",))
                flush_attempts += 1
                keys_after = _redis_integer_command(host, port, ("DBSIZE",))
            else:
                time.sleep(_RESET_QUIESCENCE_INTERVAL_S)
                keys_after = _redis_integer_command(host, port, ("DBSIZE",))

            stable_zero_checks = (
                stable_zero_checks + 1 if keys_after == 0 else 0
            )
            if (
                stable_zero_checks < _RESET_STABLE_ZERO_CHECKS
                and time.monotonic() >= deadline
            ):
                raise ManagedRedisError(
                    "managed Redis did not become quiescent within "
                    f"{_RESET_QUIESCENCE_TIMEOUT_S:.1f}s; "
                    f"last keys={keys_after}"
                )
        report = {
            "boundary": str(boundary),
            "reset_at": time.time(),
            "keys_before": keys_before,
            "keys_removed": keys_removed,
            "keys_after": keys_after,
            "flush_attempts": flush_attempts,
            "stable_zero_checks": stable_zero_checks,
            "quiescence_seconds": _RESET_QUIESCENCE_TIMEOUT_S,
            "host": host,
            "port": port,
            "pid": pid,
        }
        audits: list[dict[str, Any]] = []
        if self.reset_audit_path.is_file():
            try:
                value = json.loads(self.reset_audit_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ManagedRedisError(
                    f"invalid managed Redis reset audit: {self.reset_audit_path}"
                ) from error
            if not isinstance(value, list):
                raise ManagedRedisError("managed Redis reset audit is not a list")
            audits = value
        audits.append(report)
        self.store.atomic_write_json(self.reset_audit_path, audits)
        return report

    def report(self) -> dict[str, Any]:
        ownership = self._ownership or self._load_marker() or {}
        return {
            "enabled": True,
            "status": ownership.get("status", "unknown"),
            "host": ownership.get("host", self.host),
            "port": ownership.get("port"),
            "pid": ownership.get("pid"),
            "ownership_marker": str(self.marker_path),
            "pid_artifact": str(self.pid_path),
            "log": str(self.log_path),
            "preflight": str(self.preflight_path),
            "reset_audit": str(self.reset_audit_path),
        }

    def _resolve_executable(self) -> str:
        value = discover_redis_server(self._configured_executable)
        if not value:
            raise FileNotFoundError("local managed Redis could not find redis-server")
        path = Path(value).resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"redis-server is not executable: {path}")
        return str(path)

    def _reclaim_same_run_marker(self) -> None:
        previous = self._load_marker()
        if not previous:
            return
        if previous.get("run_id") != self.run_id:
            raise ManagedRedisError(
                "managed Redis artifact belongs to another run; refusing overwrite"
            )
        pid = previous.get("pid")
        if (
            previous.get("status") in _ACTIVE_STATES
            and isinstance(pid, int)
            and _process_alive(pid)
        ):
            self._terminate_owned(previous)
            previous["status"] = "reclaimed"
            previous["stopped_at"] = time.time()
            self._ownership = previous
            self._write_ownership()

    def _terminate_owned(self, ownership: dict[str, Any]) -> None:
        pid = ownership.get("pid")
        if not isinstance(pid, int) or pid < 2:
            raise ManagedRedisError(f"invalid Redis ownership PID: {pid!r}")
        if not _process_alive(pid):
            return
        reason = _ownership_mismatch(ownership, self.run_id)
        if reason:
            raise ManagedRedisError(
                f"refusing to terminate PID {pid} without exact run ownership: {reason}"
            )
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while _process_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if _process_alive(pid):
            reason = _ownership_mismatch(ownership, self.run_id)
            if reason:
                raise ManagedRedisError(
                    f"refusing SIGKILL after PID identity changed: {reason}"
                )
            os.kill(pid, signal.SIGKILL)
            deadline = time.monotonic() + 2
            while _process_alive(pid) and time.monotonic() < deadline:
                time.sleep(0.05)
        if _process_alive(pid):
            raise ManagedRedisError(f"owned Redis PID {pid} did not terminate")

    def _wait_ready(self, process: subprocess.Popen[bytes], port: int) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        last_error = "not accepting connections"
        while time.monotonic() < deadline:
            returncode = process.poll()
            if returncode is not None:
                raise ManagedRedisError(f"redis-server exited with code {returncode}")
            try:
                if redis_ping(self.host, port):
                    return
            except OSError as error:
                last_error = str(error)
            time.sleep(0.05)
        raise TimeoutError(f"Redis readiness timed out: {last_error}")

    def _load_marker(self) -> dict[str, Any] | None:
        if not self.marker_path.is_file():
            return None
        try:
            value = json.loads(self.marker_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ManagedRedisError(
                f"invalid managed Redis ownership marker: {self.marker_path}"
            ) from error
        if not isinstance(value, dict):
            raise ManagedRedisError("managed Redis ownership marker is not an object")
        return value

    def _write_ownership(self) -> None:
        if self._ownership is None:
            return
        self.store.atomic_write_json(self.marker_path, self._ownership)


def redis_ping(host: str, port: int, timeout_s: float = 0.5) -> bool:
    """Issue a minimal RESP PING without depending on redis-py/redis-cli."""
    with socket.create_connection((host, port), timeout=timeout_s) as connection:
        connection.sendall(b"*1\r\n$4\r\nPING\r\n")
        response = connection.recv(64)
    return response.startswith(b"+PONG")


def _redis_command(host: str, port: int, arguments: tuple[str, ...]) -> bytes:
    payload = [f"*{len(arguments)}\r\n".encode()]
    for argument in arguments:
        encoded = argument.encode("utf-8")
        payload.extend((f"${len(encoded)}\r\n".encode(), encoded, b"\r\n"))
    with socket.create_connection((host, port), timeout=2.0) as connection:
        connection.sendall(b"".join(payload))
        response = connection.recv(4096)
    if response.startswith(b"-"):
        raise ManagedRedisError(
            "managed Redis command failed: "
            + response[1:].split(b"\r\n", 1)[0].decode(errors="replace")
        )
    return response


def _redis_integer_command(
    host: str, port: int, arguments: tuple[str, ...]
) -> int:
    response = _redis_command(host, port, arguments)
    if not response.startswith(b":"):
        raise ManagedRedisError(f"expected Redis integer response, got {response!r}")
    try:
        return int(response[1:].split(b"\r\n", 1)[0])
    except ValueError as error:
        raise ManagedRedisError(f"invalid Redis integer response: {response!r}") from error


def _redis_ok_command(host: str, port: int, arguments: tuple[str, ...]) -> None:
    response = _redis_command(host, port, arguments)
    if response != b"+OK\r\n":
        raise ManagedRedisError(f"expected Redis OK response, got {response!r}")


def _dynamic_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
        candidate.bind((host, 0))
        port = int(candidate.getsockname()[1])
    if port in FORBIDDEN_REDIS_PORTS:
        return _dynamic_port(host)
    return port


def _wait_for_start_ticks(pid: int) -> str:
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        value = _process_start_ticks(pid)
        if value is not None:
            return value
        time.sleep(0.01)
    raise ManagedRedisError(f"could not read process identity for Redis PID {pid}")


def _process_start_ticks(pid: int) -> str | None:
    try:
        remainder = (
            Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1]
        )
        fields = remainder.split()
        return fields[19]
    except (OSError, IndexError):
        return None


def _process_alive(pid: int) -> bool:
    try:
        remainder = (
            Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1]
        )
        return remainder.split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _ownership_mismatch(ownership: dict[str, Any], run_id: str) -> str | None:
    pid = ownership.get("pid")
    if ownership.get("run_id") != run_id:
        return "run marker differs"
    if not isinstance(pid, int):
        return "PID is invalid"
    expected_ticks = str(ownership.get("process_start_ticks", ""))
    if not expected_ticks or _process_start_ticks(pid) != expected_ticks:
        return "PID start time differs"
    # Redis rewrites its process title and, on some builds, clears the visible
    # /proc environment.  Prefer the environment marker when retained, then
    # require the equivalent run-id file inside the exact Redis working dir.
    try:
        environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        environment = []
    environment_matches = f"OMNI_CI_RUN_ID={run_id}".encode() in environment
    if not environment_matches:
        data_dir = ownership.get("data_dir")
        marker_path = ownership.get("run_marker")
        if not isinstance(data_dir, str) or not isinstance(marker_path, str):
            return "OMNI_CI_RUN_ID marker is absent"
        try:
            actual_cwd = Path(f"/proc/{pid}/cwd").resolve(strict=True)
            expected_cwd = Path(data_dir).resolve(strict=True)
            marker = Path(marker_path)
            marker_matches = (
                not marker.is_symlink()
                and marker.resolve(strict=True).parent == expected_cwd
                and marker.read_text(encoding="utf-8").strip() == run_id
                and os.path.samefile(actual_cwd, expected_cwd)
            )
        except OSError:
            marker_matches = False
        if not marker_matches:
            return "OMNI_CI_RUN_ID marker is absent or differs"
    expected_executable = ownership.get("executable")
    if not isinstance(expected_executable, str):
        return "executable marker is absent"
    try:
        actual_executable = Path(f"/proc/{pid}/exe").resolve(strict=True)
        if not os.path.samefile(actual_executable, expected_executable):
            return "executable identity differs"
    except OSError:
        return "executable identity is unreadable"
    return None
