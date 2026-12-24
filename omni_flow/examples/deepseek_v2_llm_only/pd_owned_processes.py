#!/usr/bin/env python3
"""Inspect or stop only processes carrying one benchmark-owned marker."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import time
from typing import Any, Iterable


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return ""
    return raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()


def _environment_marker(pid: int) -> str:
    """Return the inherited Ray ownership marker without logging the env."""

    try:
        raw = Path(f"/proc/{int(pid)}/environ").read_bytes()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return ""
    prefix = b"OMNI_FLOW_PD_RAY_MARKER="
    for item in raw.split(b"\0"):
        if item.startswith(prefix):
            return item[len(prefix) :].decode("utf-8", errors="replace")
    return ""


def _owns_marker(pid: int, marker: str) -> bool:
    # Ray agents use setproctitle(), so descendants can lose the --temp-dir
    # marker from argv.  The exact inherited environment marker remains stable.
    return marker in _cmdline(pid) or _environment_marker(pid) == marker


def _process_alive(pid: int) -> bool:
    try:
        # A terminated child can remain as a zombie until its parent reaps it;
        # it no longer owns a port or resource and must not be SIGKILL-tested.
        state = Path(f"/proc/{int(pid)}/stat").read_text().split(") ", 1)[1][0]
    except (FileNotFoundError, PermissionError, ProcessLookupError, IndexError):
        return False
    return state != "Z"


def _validate_marker(marker: str) -> None:
    if not marker or len(marker) < 8:
        raise ValueError("marker must contain at least 8 characters")


def matching_processes(marker: str) -> list[dict[str, Any]]:
    """Return processes carrying the exact run-unique ownership marker."""

    _validate_marker(marker)
    own_pid = os.getpid()
    parent_pid = os.getppid()
    matches = []
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        pid = int(path.name)
        if pid in (own_pid, parent_pid):
            continue
        if _owns_marker(pid, marker):
            matches.append({"pid": pid, "cmdline": _cmdline(pid)})
    return sorted(matches, key=lambda item: item["pid"])


def parse_expected_pids(values: Iterable[str]) -> set[int]:
    result: set[int] = set()
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                result.add(int(part))
    return result


def terminate_owned(
    marker: str,
    expected_pids: set[int],
    *,
    grace_s: float = 15.0,
) -> dict[str, Any]:
    """Terminate only recorded PIDs that still prove exact run ownership."""

    if not expected_pids:
        return {
            "marker": marker,
            "requested": [],
            "terminated": [],
            "killed": [],
            "skipped": [],
        }
    current = {item["pid"]: item for item in matching_processes(marker)}
    targets = sorted(expected_pids.intersection(current))
    skipped = sorted(expected_pids.difference(current))
    terminated = []
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
            terminated.append(pid)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + max(0.0, grace_s)
    remaining = set(terminated)
    while remaining and time.monotonic() < deadline:
        remaining = {pid for pid in remaining if _process_alive(pid)}
        if remaining:
            time.sleep(0.1)

    killed = []
    # Revalidate the marker immediately before SIGKILL. A PID can be reused
    # after SIGTERM, and PID reuse must never let this helper hit another job.
    for pid in sorted(remaining):
        if not _owns_marker(pid, marker):
            skipped.append(pid)
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except ProcessLookupError:
            pass
    return {
        "marker": marker,
        "requested": sorted(expected_pids),
        "terminated": terminated,
        "killed": killed,
        "skipped": sorted(set(skipped)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "check", "terminate"))
    parser.add_argument("--marker", required=True)
    parser.add_argument("--expected-pids", action="append", default=[])
    parser.add_argument("--pids-only", action="store_true")
    parser.add_argument("--grace-s", type=float, default=15.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.action == "check":
        _validate_marker(args.marker)
        # Stability checks have an ownership snapshot from Ray startup. Probe
        # its live PIDs directly so unrelated hosts' process counts do not
        # affect the service gate.
        expected = parse_expected_pids(args.expected_pids) - {os.getpid(), os.getppid()}
        return 0 if any(_process_alive(pid) and _owns_marker(pid, args.marker)
                        for pid in expected) else 1
    if args.action == "list":
        processes = matching_processes(args.marker)
        if args.pids_only:
            print(",".join(str(item["pid"]) for item in processes))
            return 0
        report: Any = {
            "marker": args.marker,
            "processes": processes,
        }
    else:
        report = terminate_owned(
            args.marker,
            parse_expected_pids(args.expected_pids),
            grace_s=args.grace_s,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
