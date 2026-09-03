#!/usr/bin/env python3
"""Fail-fast guard for PD Memory Manager AF_UNIX socket paths.

The launcher derives each Memory Manager role name as
``memory_manager_<group>_<replica>_node<index>`` and ``ZmqServer`` then derives
``/tmp/omni_flow_<role>_<8 hex>_<uid>.ipc``.  Linux pathname AF_UNIX sockets
allow at most 107 path bytes (the 108th ``sun_path`` byte is the terminating
NUL).  Validate the exact naming shape before the harness creates artifacts or
starts any process; never shorten or hash a resource-group namespace.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable, Sequence


AF_UNIX_PATH_MAX_BYTES = 107
UUID_COMPONENT = "00000000"
# Linux uid_t is 32-bit.  Using its widest decimal representation makes the
# preflight portable across the two accounts without an SSH query and matches
# the current 10-digit local/remote UIDs.
WIDEST_LINUX_UID_COMPONENT = "4294967295"


class IpcPathLimitError(ValueError):
    """One or more derived Memory Manager socket paths exceed ``sun_path``."""

    def __init__(self, violations: Sequence[tuple[str, int]]) -> None:
        self.violations = tuple(violations)
        details = "\n".join(
            f"  {length} bytes: {path}"
            for path, length in self.violations
        )
        super().__init__(
            "derived Memory Manager AF_UNIX path exceeds the Linux "
            f"{AF_UNIX_PATH_MAX_BYTES}-byte limit:\n{details}\n"
            "choose a shorter run-id; the harness will not truncate or hash "
            "the resource-group namespace"
        )


def derive_memory_manager_ipc_path(
    group_name: str, *, replica_index: int = 0, node_index: int = 0,
    uuid_component: str = UUID_COMPONENT,
    uid_component: str = WIDEST_LINUX_UID_COMPONENT,
) -> str:
    """Mirror ``get_mm_name`` + ``ZmqServer``'s default IPC derivation."""

    group_name = str(group_name)
    uuid_component = str(uuid_component)
    uid_component = str(uid_component)
    if not group_name:
        raise ValueError("resource group name must not be empty")
    if len(uuid_component) != 8:
        raise ValueError("ZMQ UUID component must contain exactly 8 characters")
    if not uid_component.isdecimal():
        raise ValueError("UID component must be decimal")
    role_name = (
        f"memory_manager_{group_name}_{int(replica_index)}_node{int(node_index)}"
    )
    return f"/tmp/omni_flow_{role_name}_{uuid_component}_{uid_component}.ipc"


def validate_memory_manager_ipc_paths(
    group_names: Iterable[str], *,
    max_bytes: int = AF_UNIX_PATH_MAX_BYTES,
    uid_component: str = WIDEST_LINUX_UID_COMPONENT,
) -> tuple[str, ...]:
    """Return derived paths or raise with every over-limit path."""

    paths = tuple(
        derive_memory_manager_ipc_path(
            group_name, uid_component=uid_component,
        )
        for group_name in group_names
    )
    violations = [
        (path, len(os.fsencode(path)))
        for path in paths
        if len(os.fsencode(path)) > int(max_bytes)
    ]
    if violations:
        raise IpcPathLimitError(violations)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate derived PD Memory Manager AF_UNIX paths",
    )
    parser.add_argument("--group", action="append", required=True)
    args = parser.parse_args(argv)
    try:
        paths = validate_memory_manager_ipc_paths(args.group)
    except (IpcPathLimitError, ValueError) as exc:
        print(f"IPC path preflight failed: {exc}", file=sys.stderr)
        return 2
    for path in paths:
        print(f"IPC path preflight passed: {len(os.fsencode(path))} bytes: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
