"""Best-effort accelerator, Ray, and owned shared-memory cleanup."""

from __future__ import annotations
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Iterable


def wait_for_local_ports_released(
    ports: Iterable[int],
    *,
    timeout_s: float,
    poll_interval_s: float = 0.2,
) -> dict:
    """Wait until declared localhost service ports can be bound again.

    Process termination is asynchronous for deployments which launch child
    supervisors (Ray is one example).  A successful signal/``waitpid`` for the
    owned launcher therefore does not prove that the service endpoint has
    stopped.  Use the same bind-based availability criterion as preflight so a
    completed cleanup cannot immediately race the next model stage.
    """

    declared = sorted(set(ports))
    if not declared:
        return {
            "passed": True,
            "status": "not_required",
            "ports": [],
            "occupied_ports": [],
            "timeout_s": float(timeout_s),
            "duration_ms": 0.0,
        }
    if timeout_s <= 0:
        raise ValueError("service-port release timeout must be positive")
    if poll_interval_s <= 0:
        raise ValueError("service-port release poll interval must be positive")
    if any(port < 1 or port > 65535 for port in declared):
        raise ValueError("service ports must be between 1 and 65535")

    started = time.monotonic()
    deadline = started + timeout_s
    while True:
        occupied = [port for port in declared if not _local_port_available(port)]
        if not occupied:
            return {
                "passed": True,
                "status": "released",
                "ports": declared,
                "occupied_ports": [],
                "timeout_s": float(timeout_s),
                "duration_ms": (time.monotonic() - started) * 1000,
            }
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {
                "passed": False,
                "status": "timeout",
                "ports": declared,
                "occupied_ports": occupied,
                "timeout_s": float(timeout_s),
                "duration_ms": (time.monotonic() - started) * 1000,
                "error": (
                    "declared local service ports were not released within "
                    f"{timeout_s:g}s: {occupied}"
                ),
            }
        time.sleep(min(poll_interval_s, remaining))


def _local_port_available(port: int) -> bool:
    with socket.socket() as stream:
        try:
            stream.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def cleanup_runtime(
    patterns: Iterable[str],
    *,
    run_id: str,
    cleanup_shm: bool = True,
    match_all_owned: bool = False,
) -> dict:
    own_pid = os.getpid()
    processes = _processes()
    matched = []
    normalized = tuple(pattern for pattern in patterns if pattern)
    for pid, command in processes:
        if (
            pid == own_pid
            or (
                not match_all_owned
                and not any(pattern in command for pattern in normalized)
            )
            or not _belongs_to_run(pid, run_id)
        ):
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            matched.append({"pid": pid, "command": command, "signal": "TERM"})
        except (ProcessLookupError, PermissionError):
            continue
    # Never call ``ray stop`` here.  It is user/global scoped and can terminate
    # an unrelated cluster.  Ray processes are treated like every other
    # process and are eligible only when their own /proc environment carries
    # this exact run marker.
    if matched:
        time.sleep(0.2)
        for item in matched:
            pid = item["pid"]
            if not _belongs_to_run(pid, run_id):
                continue
            try:
                os.kill(pid, 0)
                os.kill(pid, signal.SIGKILL)
                item["escalated"] = "KILL"
            except (ProcessLookupError, PermissionError):
                pass
    # Shared-memory and temp paths must be reclaimed only by their dedicated
    # marker/inode-verified owners (OwnedSharedMemory/OwnedRayTempDirectory).
    # A historical fallback globbed ``*run_id*`` under /dev/shm and /tmp;
    # short or reused run IDs could therefore delete unrelated users' data.
    # Keep the argument for manifest/API compatibility, but deliberately never
    # infer ownership from a filename.
    removed = []
    return {
        "matched_processes": matched,
        "match_all_owned": match_all_owned,
        "global_ray_stop": False,
        "removed_shared_memory": removed,
        "legacy_shared_memory_cleanup_skipped": bool(cleanup_shm),
    }


def _belongs_to_run(pid: int, run_id: str) -> bool:
    try:
        environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except (OSError, PermissionError):
        return False
    expected = f"OMNI_CI_RUN_ID={run_id}".encode()
    return expected in environ


def _processes():
    result = subprocess.run(
        ["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=False
    )
    processes = []
    for line in result.stdout.splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) == 2 and fields[0].isdigit():
            processes.append((int(fields[0]), fields[1]))
    return processes
