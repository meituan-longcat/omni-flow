#!/usr/bin/env python3
"""Fail-closed readiness probe for the two-node PD benchmark.

The public Entry HTTP server is created by the Entry actor constructor and can
therefore listen before ``launch()`` has finished waiting for every compute
actor.  A listening Entry port is not a deployment readiness signal.  This
probe combines three independent contracts:

* the current service log contains the per-role actor-ready markers and the
  final launcher completion markers, and contains no actor-creation failure;
* Entry's HTTP ``/health`` endpoint returns a healthy JSON response;
* every expected compute role is discoverable in Redis and its advertised ZMQ
  endpoint answers ``/_role_status_`` with ``status=ready``.

Exit codes are intentionally suitable for a polling shell loop: 0 is ready,
1 is still starting, and 2 is a definitive startup failure/probe error.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Iterable, Mapping


EXIT_READY = 0
EXIT_PENDING = 1
EXIT_FATAL = 2

_FATAL_STARTUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ray_actor_creation_task",
        re.compile(r"Exception raised in creation task:", re.IGNORECASE),
    ),
    ("ray_actor_died", re.compile(r"\bActorDiedError\b")),
    ("ray_actor_error", re.compile(r"\bRayActorError\b")),
)


def _role_counts(
    expected_roles: Mapping[str, int] | Iterable[str],
) -> dict[str, int]:
    if isinstance(expected_roles, Mapping):
        counts = {str(role): int(count) for role, count in expected_roles.items()}
    else:
        counts = {str(role): 1 for role in expected_roles}
    if not counts or any(not role or count < 1 for role, count in counts.items()):
        raise ValueError("expected roles require non-empty names and positive counts")
    return counts


def parse_expected_roles(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for raw in values:
        role, separator, raw_count = str(raw).partition("=")
        role = role.strip()
        count = int(raw_count) if separator else 1
        if role in counts:
            raise ValueError(f"duplicate expected role {role!r}")
        counts[role] = count
    return _role_counts(counts)


def inspect_service_log(
    text: str,
    expected_roles: Mapping[str, int] | Iterable[str],
) -> dict[str, Any]:
    """Return launcher evidence and definitive actor-startup failures."""

    roles = _role_counts(expected_roles)
    fatal: list[dict[str, str]] = []
    for line in text.splitlines():
        for kind, pattern in _FATAL_STARTUP_PATTERNS:
            if pattern.search(line):
                fatal.append({"kind": kind, "line": line[-1000:]})
                break

    actor_ready: dict[str, bool] = {}
    for role, count in roles.items():
        marker = re.compile(
            rf"Role\s+['\"]{re.escape(role)}['\"]:\s+{count}\s+actor\(s\)\s+ready"
        )
        actor_ready[role] = marker.search(text) is not None

    launch_complete = re.search(r"\bLaunch complete:\s+\d+\s+roles?\b", text) is not None
    serving = "Omni-flow is running!" in text
    return {
        "fatal": fatal,
        "actor_ready": actor_ready,
        "launch_complete": launch_complete,
        "serving": serving,
        "ready": (
            not fatal
            and all(actor_ready.values())
            and launch_complete
            and serving
        ),
    }


def validate_role_status(
    expected_role: str,
    expected_instance_id: str,
    expected_boot_id: str,
    response: object,
) -> tuple[bool, str]:
    """Validate the same status fields used by canonical route resolution."""

    if not isinstance(response, Mapping):
        return False, "status response is not an object"
    if str(response.get("status") or "").lower() != "ready":
        return False, f"status={response.get('status')!r}"
    if str(response.get("role") or "") != expected_role:
        return False, f"role={response.get('role')!r}"
    actual_instance = str(response.get("instance_id") or "")
    if actual_instance != expected_instance_id:
        return False, f"instance_id={actual_instance!r}"
    actual_boot = str(response.get("boot_id") or "")
    if not actual_boot:
        return False, "boot_id is empty"
    if expected_boot_id and actual_boot != expected_boot_id:
        return False, f"boot_id={actual_boot!r}"
    protocol = str(response.get("protocol_version") or "")
    raw_capabilities = response.get("capabilities", ())
    if not isinstance(raw_capabilities, (list, tuple, set, frozenset)):
        return False, "protocol capabilities are malformed"
    capabilities = {str(value) for value in raw_capabilities}
    if not protocol or protocol not in capabilities:
        return False, "protocol capability is missing"
    return True, "ready"


def _query_zmq_status(ip: str, port: int, timeout_s: float) -> object:
    import zmq

    from omni_flow.control_flow.runtime.transport import ROUTE_STATUS

    context = zmq.Context()
    dealer = context.socket(zmq.DEALER)
    try:
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.connect(f"tcp://{ip}:{port}")
        frame = {"__path__": ROUTE_STATUS, "data": {}, "__ts__": time.time()}
        dealer.send_multipart([b"", json.dumps(frame).encode("utf-8")])
        poller = zmq.Poller()
        poller.register(dealer, zmq.POLLIN)
        if dealer not in dict(poller.poll(timeout=max(1, int(timeout_s * 1000)))):
            return None
        parts = dealer.recv_multipart()
        return json.loads(parts[-1].decode("utf-8"))
    finally:
        dealer.close(linger=0)
        context.term()


def probe_entry(host: str, port: int, timeout_s: float) -> dict[str, Any]:
    url = f"http://{host}:{port}/health"
    connection = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        status_code = int(response.status)
        payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        return {"ready": False, "url": url, "error": repr(exc)}
    finally:
        connection.close()
    ready = (
        200 <= status_code < 300
        and isinstance(payload, Mapping)
        and str(payload.get("status") or "").lower() == "healthy"
    )
    return {
        "ready": ready,
        "url": url,
        "status_code": status_code,
        "response": payload,
    }


def probe_roles(
    redis_host: str,
    redis_port: int,
    expected_roles: Mapping[str, int] | Iterable[str],
    timeout_s: float,
) -> dict[str, Any]:
    """Resolve each role through the production registry, then probe status."""

    from omni_flow.control_flow.discovery.register import ServiceRegistry

    registry = ServiceRegistry(
        role_name="pd-readiness-probe",
        ip="0.0.0.0",
        port=0,
        dp_size=0,
        redis_host=redis_host,
        redis_port=redis_port,
        heartbeat_interval=0.02,
        query_interval=-1,
    )
    report: dict[str, Any] = {}
    try:
        for role, expected_count in _role_counts(expected_roles).items():
            try:
                instances = registry.get_roles_by_name(role)
            except Exception as exc:
                report[role] = {
                    "ready": False,
                    "registered": 0,
                    "error": f"registry query failed: {exc!r}",
                }
                continue

            item: dict[str, Any] = {
                "ready": False,
                "registered": len(instances),
                "endpoints": [],
            }
            report[role] = item
            # Requiring exact equality prevents a stale/unrelated deployment
            # or a partially started replica set from satisfying readiness.
            if len(instances) != expected_count:
                item["error"] = (
                    f"expected exactly {expected_count} live instance(s), "
                    f"got {len(instances)}"
                )
                continue

            for meta in instances.values():
                endpoint: dict[str, Any] = {
                    "instance_id": str(meta.instance_id),
                    "ip": str(meta.ip),
                    "port": int(meta.port),
                    "dp_size": int(meta.dp_size),
                    "boot_id": str(meta.boot_id or ""),
                }
                item["endpoints"].append(endpoint)
                if int(meta.dp_size) <= 0:
                    endpoint["error"] = "instance is not routable (dp_size <= 0)"
                    continue
                try:
                    response = _query_zmq_status(
                        str(meta.ip), int(meta.port), timeout_s
                    )
                except Exception as exc:
                    endpoint["error"] = f"status probe failed: {exc!r}"
                    continue
                endpoint["response"] = response
                valid, reason = validate_role_status(
                    role,
                    str(meta.instance_id),
                    str(meta.boot_id or ""),
                    response,
                )
                endpoint["ready"] = valid
                if not valid:
                    endpoint["error"] = reason
            item["ready"] = len(item["endpoints"]) == expected_count and all(
                endpoint.get("ready") is True for endpoint in item["endpoints"]
            )
    finally:
        registry.stop()
    return report


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def inspect_readiness(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    try:
        log_text = Path(args.service_log).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        log_text = ""
    except OSError as exc:
        return EXIT_FATAL, {
            "state": "fatal",
            "error": f"cannot read service log: {exc!r}",
        }

    expected_roles = parse_expected_roles(args.expected_role)
    log_report = inspect_service_log(log_text, expected_roles)
    report: dict[str, Any] = {
        "state": "pending",
        "checked_at": time.time(),
        "service_log": str(args.service_log),
        "launcher": log_report,
    }
    if log_report["fatal"]:
        report["state"] = "fatal"
        report["error"] = "actor startup failure detected in service log"
        return EXIT_FATAL, report

    report["entry"] = probe_entry(args.entry_host, args.entry_port, args.timeout)
    try:
        report["roles"] = probe_roles(
            args.redis_host,
            args.redis_port,
            expected_roles,
            args.timeout,
        )
    except Exception as exc:
        # Redis may not be reachable during the first few startup iterations;
        # keep this pending and retain the exception in the artifact.
        report["roles"] = {"error": repr(exc)}

    role_reports = report["roles"]
    roles_ready = (
        isinstance(role_reports, Mapping)
        and all(
            isinstance(role_reports.get(role), Mapping)
            and role_reports[role].get("ready") is True
            for role in expected_roles
        )
    )
    if log_report["ready"] and report["entry"].get("ready") and roles_ready:
        report["state"] = "ready"
        return EXIT_READY, report
    return EXIT_PENDING, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-log", type=Path, required=True)
    parser.add_argument("--redis-host", required=True)
    parser.add_argument("--redis-port", type=int, required=True)
    parser.add_argument("--entry-host", required=True)
    parser.add_argument("--entry-port", type=int, required=True)
    parser.add_argument(
        "--expected-role",
        action="append",
        required=True,
        help="Expected compute role as NAME or NAME=COUNT; repeat per role.",
    )
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        exit_code, report = inspect_readiness(args)
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        exit_code = EXIT_FATAL
        report = {"state": "fatal", "error": f"readiness probe crashed: {exc!r}"}
    _write_report(args.output, report)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
