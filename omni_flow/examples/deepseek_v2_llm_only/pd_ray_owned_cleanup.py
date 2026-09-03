#!/usr/bin/env python3
"""List or remove only Ray objects whose names belong to one benchmark run."""

from __future__ import annotations

import argparse
import json
from typing import Any


def _owned_actor(name: str, groups: tuple[str, str]) -> bool:
    return any(
        name.startswith(f"group_{group}_")
        or name.startswith(f"mm_actor_{group}_")
        for group in groups
    )


def inspect(address: str, groups: tuple[str, str], *, cleanup: bool) -> dict[str, Any]:
    import ray

    ray.init(address=address, ignore_reinit_error=True, logging_level="ERROR")
    killed = []
    actors = []
    for item in ray.util.list_named_actors(all_namespaces=True):
        name = str(item.get("name") or "")
        namespace = str(item.get("namespace") or "")
        if not _owned_actor(name, groups):
            continue
        actors.append({"name": name, "namespace": namespace})
        if cleanup:
            try:
                handle = ray.get_actor(name, namespace=namespace)
                ray.kill(handle, no_restart=True)
                killed.append(name)
            except Exception as exc:
                actors[-1]["cleanup_error"] = repr(exc)

    placement_groups = []
    for _pg_id, info in ray.util.placement_group_table().items():
        name = str(info.get("name") or "")
        if not any(name.startswith(f"pg_{group}_") for group in groups):
            continue
        if info.get("state") == "REMOVED":
            continue
        placement_groups.append(name)
        if cleanup:
            try:
                pg = ray.util.get_placement_group(name)
                if pg is not None:
                    ray.util.remove_placement_group(pg)
            except Exception as exc:
                placement_groups.append(f"{name}:cleanup_error={exc!r}")
    ray.shutdown()
    return {
        "groups": list(groups),
        "actors": actors,
        "placement_groups": placement_groups,
        "killed_actors": killed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "cleanup"))
    parser.add_argument("--address", required=True)
    parser.add_argument("--prefill-group", required=True)
    parser.add_argument("--decode-group", required=True)
    args = parser.parse_args()
    report = inspect(
        args.address,
        (args.prefill_group, args.decode_group),
        cleanup=args.action == "cleanup",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
