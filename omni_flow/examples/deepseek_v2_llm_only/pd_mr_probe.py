#!/usr/bin/env python3
"""Production-shaped Mooncake memory-registration probe for one Ray node.

The production path runs the Rust transfer probe over V2's registered Host
pools. Python only coordinates the subprocess and validates its report.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable


RESULT_PREFIX = "OMNI_FLOW_PD_MR_PROBE_RESULT="
MM_MODULE_MARKER = b"omni-data-flow-v2"
DEFAULT_SHM_ROOT = Path("/dev/shm")
PROBE_DIR_PREFIX = "omni_flow_pd_mr_probe_"


def _available_bytes(path: Path) -> int:
    stat = os.statvfs(path)
    return int(stat.f_bavail) * int(stat.f_frsize)


def find_running_memory_managers(
    proc_root: Path = Path("/proc"), *, self_pid: int | None = None,
) -> list[dict[str, Any]]:
    """Return MM subprocesses visible on this host without invoking ``pgrep``."""

    own_pid = os.getpid() if self_pid is None else int(self_pid)
    matches: list[dict[str, Any]] = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        # Failing closed is safer than allocating a second fully-pinned pool
        # when process state cannot be inspected.
        return [{"pid": None, "command": "<unable to inspect /proc>"}]
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == own_pid:
            continue
        try:
            command = (entry / "cmdline").read_bytes()
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
        executable = Path(command.split(b"\0", 1)[0].decode("utf-8", "replace")).name
        if executable != MM_MODULE_MARKER.decode():
            continue
        rendered = command.replace(b"\0", b" ").decode("utf-8", "replace").strip()
        matches.append({"pid": int(entry.name), "command": rendered[:512]})
    return sorted(matches, key=lambda item: int(item["pid"] or -1))


def _validate_probe_dir(probe_dir: Path, shm_root: Path) -> None:
    root = shm_root.resolve()
    target = probe_dir.resolve()
    if target.parent != root or not target.name.startswith(PROBE_DIR_PREFIX):
        raise ValueError(
            f"unsafe MR probe directory {target}; expected a direct child of "
            f"{root} named {PROBE_DIR_PREFIX}*"
        )


def _run_native_probe(hostname, ib_device, capacity_bytes, chunk_bytes):
    daemon = os.environ.get("OMNI_FLOW_V2_DAEMON") or shutil.which("omni-data-flow-v2")
    binary = (os.environ.get("OMNI_FLOW_V2_TRANSFER_PROBE") or
              (str(Path(daemon).with_name("omni-data-flow-v2-transfer-probe")) if daemon else None) or
              shutil.which("omni-data-flow-v2-transfer-probe"))
    library = os.environ.get("OMNI_FLOW_V2_TRANSFER_LIBRARY")
    if not binary or not Path(binary).is_file() or not library:
        raise RuntimeError("Rust MR probe requires omni-data-flow-v2-transfer-probe and OMNI_FLOW_V2_TRANSFER_LIBRARY")
    env = dict(os.environ, MC_NETWORK_DEVICE=ib_device)
    env.pop("MC_FORCE_TCP", None)
    result = subprocess.run([binary, "register", library, hostname, "rdma",
                             str(capacity_bytes), str(chunk_bytes)],
                            env=env, text=True, capture_output=True, timeout=600)
    for line in reversed(result.stdout.splitlines()):
        try:
            report = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(report, dict) and "registered_bytes" in report:
            if result.returncode != 0:
                report["success"] = False
            return report
    raise RuntimeError(f"Rust MR probe returned no report: {result.stderr[-2048:]}")


def run_full_footprint_probe(
    *,
    role: str,
    hostname: str,
    ib_device: str,
    capacity_bytes: int,
    chunk_bytes: int,
    margin_bytes: int,
    probe_dir: Path,
    shm_root: Path = DEFAULT_SHM_ROOT,
    proc_root: Path = Path("/proc"),
    available_bytes_fn: Callable[[Path], int] = _available_bytes,
    find_mm_fn: Callable[..., list[dict[str, Any]]] = find_running_memory_managers,
    factories: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    """Register the complete temporary-pool footprint and always clean it up."""

    capacity_bytes = int(capacity_bytes)
    chunk_bytes = int(chunk_bytes)
    margin_bytes = int(margin_bytes)
    if capacity_bytes <= 0:
        raise ValueError("capacity_bytes must be positive")
    if chunk_bytes <= 0 or chunk_bytes > capacity_bytes:
        raise ValueError("chunk_bytes must be in (0, capacity_bytes]")
    if margin_bytes < 0:
        raise ValueError("margin_bytes must be non-negative")
    _validate_probe_dir(probe_dir, shm_root)

    expected_chunks = math.ceil(capacity_bytes / chunk_bytes)
    report: dict[str, Any] = {
        "success": False,
        "role": role,
        "hostname": hostname,
        "ib_device": ib_device,
        "gid_index": os.environ.get("MC_GID_INDEX", ""),
        "capacity_bytes": capacity_bytes,
        "chunk_bytes": chunk_bytes,
        "expected_chunks": expected_chunks,
        "registered_chunks": 0,
        "registered_bytes": 0,
        "margin_bytes": margin_bytes,
        "probe_dir": str(probe_dir),
        "running_memory_managers": [],
        "registration_ms": [],
        "cleanup": {
            "engine_closed": False,
            "pool_cleaned": False,
            "probe_dir_removed": False,
        },
    }

    running = find_mm_fn(proc_root, self_pid=os.getpid())
    report["running_memory_managers"] = running
    if running:
        report["error"] = "Memory Manager is already running on the probe node"
        return report

    free_before = int(available_bytes_fn(shm_root))
    required = capacity_bytes + margin_bytes
    report["shm_free_before_bytes"] = free_before
    report["shm_required_bytes"] = required
    if free_before < required:
        report["error"] = (
            "insufficient /dev/shm headroom for full-footprint MR probe: "
            f"free={free_before}, required={required}"
        )
        return report

    engine = None
    pool = None
    current_buffer = None
    previous_shm_prefix = os.environ.get("OMNI_FLOW_SHM_PREFIX")
    start = time.monotonic()
    try:
        probe_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
        os.environ["OMNI_FLOW_SHM_PREFIX"] = str(probe_dir)
        if factories is None:
            native_report = _run_native_probe(hostname, ib_device, capacity_bytes, chunk_bytes)
            native_cleanup = native_report.pop("cleanup", {})
            report.update(native_report)
            report["cleanup"].update(native_cleanup)
            if (report["registered_bytes"] != capacity_bytes or
                    report["registered_chunks"] != expected_chunks):
                report["success"] = False
                report["error"] = "Rust registration footprint differs"
            return report
        transfer_engine_factory, pool_factory = factories

        # Match MemoryManager.__init__: construct TE first, allocate one
        # contiguous tmp pool, then register bounded address ranges in order.
        engine = transfer_engine_factory(hostname=hostname, ib_device=ib_device)
        pool = pool_factory(
            "cpu",
            capacity_bytes,
            "cpu",
            shm_name=f"mr_probe_{role}_{os.getpid()}",
        )
        buffers = list(pool.get_2d_buffer())
        report["allocated_chunks"] = len(buffers)
        if len(buffers) != 1:
            raise RuntimeError(
                f"pool allocated {len(buffers)} physical chunks, expected 1"
            )
        current_buffer = buffers[0]
        for index, offset in enumerate(
            range(0, int(current_buffer.nbytes), chunk_bytes)
        ):
            size = min(chunk_bytes, int(current_buffer.nbytes) - offset)
            register_start = time.monotonic()
            registered = engine.register(current_buffer.data_ptr() + offset, size)
            elapsed_ms = (time.monotonic() - register_start) * 1000.0
            report["registration_ms"].append(round(elapsed_ms, 3))
            if not registered:
                raise RuntimeError(
                    f"registration chunk {index} was unexpectedly already registered"
                )
            report["registered_chunks"] += 1
            report["registered_bytes"] += size

        report["success"] = (
            report["registered_chunks"] == expected_chunks
            and report["registered_bytes"] == capacity_bytes
        )
        if not report["success"]:
            report["error"] = "registered footprint does not match requested capacity"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        # Remove loop/list references before unlinking the backing mappings.
        current_buffer = None
        try:
            del buffers
        except UnboundLocalError:
            pass
        if engine is not None:
            try:
                engine.close()
                report["cleanup"]["engine_closed"] = True
            except BaseException as exc:
                report["cleanup"]["engine_error"] = f"{type(exc).__name__}: {exc}"
                report["success"] = False
        if pool is not None:
            try:
                pool.cleanup()
                report["cleanup"]["pool_cleaned"] = True
            except BaseException as exc:
                report["cleanup"]["pool_error"] = f"{type(exc).__name__}: {exc}"
                report["success"] = False
        pool = None
        engine = None
        gc.collect()
        try:
            if probe_dir.exists():
                shutil.rmtree(probe_dir)
            report["cleanup"]["probe_dir_removed"] = not probe_dir.exists()
        except BaseException as exc:
            report["cleanup"]["directory_error"] = f"{type(exc).__name__}: {exc}"
            report["success"] = False
        if previous_shm_prefix is None:
            os.environ.pop("OMNI_FLOW_SHM_PREFIX", None)
        else:
            os.environ["OMNI_FLOW_SHM_PREFIX"] = previous_shm_prefix
        report["elapsed_ms"] = round((time.monotonic() - start) * 1000.0, 3)
        try:
            report["shm_free_after_bytes"] = int(available_bytes_fn(shm_root))
        except OSError as exc:
            report["shm_free_after_error"] = repr(exc)

    cleanup = report["cleanup"]
    if not (
        cleanup.get("engine_closed")
        and cleanup.get("pool_cleaned")
        and cleanup.get("probe_dir_removed")
    ):
        report["success"] = False
        report.setdefault("error", "MR probe cleanup did not complete")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", required=True, choices=("prefill", "decode"))
    parser.add_argument("--hostname", required=True)
    parser.add_argument("--ib-device", required=True)
    parser.add_argument("--capacity-bytes", type=int, required=True)
    parser.add_argument("--chunk-bytes", type=int, required=True)
    parser.add_argument("--margin-bytes", type=int, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--shm-root", type=Path, default=DEFAULT_SHM_ROOT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run_full_footprint_probe(
            role=args.role,
            hostname=args.hostname,
            ib_device=args.ib_device,
            capacity_bytes=args.capacity_bytes,
            chunk_bytes=args.chunk_bytes,
            margin_bytes=args.margin_bytes,
            probe_dir=args.probe_dir,
            shm_root=args.shm_root,
        )
    except BaseException as exc:
        report = {
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "probe_dir": str(args.probe_dir),
        }
    print(RESULT_PREFIX + json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
