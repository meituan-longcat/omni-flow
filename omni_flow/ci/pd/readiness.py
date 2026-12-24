#!/usr/bin/env python3
"""Fail-closed readiness probe for the two-node PD benchmark.

The public Entry HTTP server is created by the Entry actor constructor and can
therefore listen before ``launch()`` has finished waiting for every compute
actor.  A listening Entry port is not a deployment readiness signal.  This
probe combines three independent contracts:

* the current service log contains the per-role actor-ready markers and the
  final launcher completion markers, and contains no actor or scheduler failure;
* Entry's HTTP ``/health`` endpoint returns a healthy JSON response;
* every expected compute role is discoverable in Redis and its advertised ZMQ
  endpoint answers ``/_role_status_`` with ``status=ready``.

Exit codes are intentionally suitable for a polling shell loop: 0 is ready,
1 is still starting, and 2 is a definitive startup failure/probe error.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping

from omni_flow.utils.client.sync_http import NativeHTTPError, open_response


EXIT_READY = 0
EXIT_PENDING = 1
EXIT_FATAL = 2


def inspect_owned_actor_states(rows, groups):
    """Read Ray's terminal state for this deployment only; owns no lifecycle."""
    prefixes = tuple(prefix for group in groups for prefix in
                     (f'group_{group}_', f'mm_actor_{group}_'))
    owned = [row for row in rows if prefixes and str(row.get('name', '')).startswith(prefixes)]
    return {'actors': owned, 'fatal': [row for row in owned if row.get('state') == 'DEAD'],
            'ready': bool(owned) and all(row.get('state') == 'ALIVE' for row in owned)}


def probe_owned_ray_actors(address, groups, timeout):
    # Isolate the SDK query so an unavailable GCS cannot stall the readiness
    # loop. Unavailable observations stay pending; they never qualify readiness.
    from omni_flow.ci.runtime_probe import isolated_json_probe, ProbeBootstrapError
    try:
        rows = isolated_json_probe('omni_flow.ci.ray_probe:actor_states',
                                  dict(address=address, groups=list(groups)), timeout_s=timeout)
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError('invalid Ray actor observation')
        return inspect_owned_actor_states(rows, groups) | {'complete': True}
    except ProbeBootstrapError:
        raise
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as error:
        return {'complete': False, 'fatal': [], 'error': str(error)}


def entry_actor_host(rows, role):
    """Resolve a single public server from fresh, deployment-owned placement.

    The caller declares the HTTP role and port. This is observation only: no
    actor is moved and no alternate server is substituted after a failed probe.
    Multiple replicas need an explicit public/LB address instead.
    """
    marker = re.compile(rf'_role_{re.escape(role)}_ip_')
    matches = [row for row in rows if marker.search(str(row.get('name', '')))]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f'HTTP role {role!r} has {len(matches)} actors; supply --entry-host')
    row = matches[0]
    if row.get('state') != 'ALIVE':
        return None
    host = str(ipaddress.ip_address(row.get('address', '')))
    if ipaddress.ip_address(host).is_unspecified:
        raise ValueError('HTTP actor has no routable placement address')
    return host

def probe_owned_cluster_allocations(
    redis_host: str,
    redis_port: int,
    redis_password: str | None,
    namespace: str,
    groups: Sequence[str],
) -> dict[str, Any]:
    """Observe native ClusterScheduler live nodes and owned group allocations."""
    from omni_flow.control_flow import native as cf_native
    try:
        auth = f":{redis_password}@" if redis_password else ""
        redis_url = f"redis://{auth}{redis_host}:{int(redis_port)}/0"
        scheduler = cf_native().ClusterScheduler(redis_url, str(namespace))
        live_nodes = scheduler.live_nodes()
        live_ids = {str(node.get("node_id")) for node in live_nodes if node.get("node_id")}
        allocations = scheduler.list_allocations()
        owned: dict[str, list[dict[str, Any]]] = {group: [] for group in groups}
        fatal: list[dict[str, Any]] = []
        for alloc_id, alloc in allocations.items():
            group_name = str(alloc.get("group_name") or "")
            matched_group = None
            for group in groups:
                if group_name == group or str(alloc_id).startswith(f"pg_{group}_"):
                    matched_group = group
                    break
            if matched_group is None:
                continue
            bundles = list(alloc.get("bundles") or [])
            owned[matched_group].append(alloc)
            for bundle in bundles:
                nid = str(bundle.get("node_id") or "")
                if nid not in live_ids:
                    fatal.append({
                        "group": matched_group,
                        "allocation_id": str(alloc_id),
                        "node_id": nid,
                        "host_ip": str(bundle.get("host_ip") or ""),
                        "state": "NODE_DEAD",
                    })
        all_allocated = bool(groups) and all(bool(owned[group]) for group in groups)
        return {
            "complete": True,
            "live_nodes": live_nodes,
            "allocations": owned,
            "fatal": fatal,
            "ready": all_allocated and not fatal,
        }
    except Exception as error:
        return {"complete": False, "fatal": [], "ready": False, "error": str(error)}


def _resolve_probe_service_version(
    redis_host: str,
    redis_port: int,
    redis_password: str | None,
    cluster_id: str | None = None,
) -> int | None:
    """Resolve active service_version for external CI readiness probes."""
    env_ver = os.environ.get("OMNI_FLOW_SERVICE_VERSION", "").strip()
    if env_ver.isdigit() and int(env_ver) >= 1:
        return int(env_ver)
    try:
        from omni_flow.control_flow._native import VersionRegistry
        from omni_flow.utils.redis_management.deployment import (
            connect_primary_client,
            resolve_connection_config,
        )

        resolved_cluster_id = (
            cluster_id
            or os.environ.get("OMNI_FLOW_CLUSTER_ID")
            or os.environ.get("OMNI_DEPLOYMENT_ID")
            or "default"
        ).strip() or "default"
        url = resolve_connection_config(
            host=redis_host,
            port=int(redis_port),
            db=0,
            password=redis_password,
        )
        vreg = VersionRegistry(url, resolved_cluster_id)
        active = vreg.latest_ready() or vreg.latest_registered()
        if isinstance(active, dict) and active.get("version") is not None:
            return int(active["version"])
        # Dedicated CI Redis instances may register under a run-scoped cluster
        # namespace (e.g. omni:cluster:<run_tag>:versions:*) when the probe
        # caller does not receive --cluster-namespace.
        client = connect_primary_client(
            None,
            host=redis_host,
            port=int(redis_port),
            db=0,
            password=redis_password,
            socket_timeout=5.0,
            socket_connect_timeout=5.0,
        )
        try:
            discovered_clusters: set[str] = set()
            for pattern in (
                "omni:cluster:*:versions:latest_ready",
                "omni:cluster:*:versions:latest_registered",
            ):
                for raw_key in client.scan_iter(match=pattern, count=100):
                    key_str = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
                    prefix = "omni:cluster:"
                    marker = ":versions:"
                    if key_str.startswith(prefix) and marker in key_str:
                        ns = key_str[len(prefix) : key_str.index(marker)].strip()
                        if ns and ns != resolved_cluster_id:
                            discovered_clusters.add(ns)
            if len(discovered_clusters) == 1:
                ns = next(iter(discovered_clusters))
                active = VersionRegistry(url, ns).latest_ready() or VersionRegistry(url, ns).latest_registered()
                if isinstance(active, dict) and active.get("version") is not None:
                    return int(active["version"])
        finally:
            client.close()
    except Exception:
        pass
    return None


def entry_registry_host(
    redis_host: str,
    redis_port: int,
    redis_password: str | None,
    role: str,
    cluster_id: str | None = None,
) -> str | None:
    """Resolve a single routable HTTP role host from the native ServiceRegistry."""
    from omni_flow.control_flow._native import NativeServiceRegistry as ServiceRegistry

    service_version = _resolve_probe_service_version(
        redis_host,
        redis_port,
        redis_password,
        cluster_id=cluster_id,
    )
    registry = ServiceRegistry.connect(
        role_name="pd-readiness-entry-probe",
        ip="0.0.0.0",
        port=0,
        dp_size=0,
        redis_host=redis_host,
        redis_port=redis_port,
        redis_password=redis_password,
        heartbeat_interval=0.02,
        query_interval=-1,
        service_version=service_version,
    )
    try:
        instances = registry.get_roles_by_name(role)
    finally:
        registry.stop()
    if not instances:
        return None
    if len(instances) != 1:
        raise ValueError(f"HTTP role {role!r} has {len(instances)} registered instances; supply --entry-host")
    meta = next(iter(instances.values()))
    host = str(ipaddress.ip_address(str(meta.ip)))
    if ipaddress.ip_address(host).is_unspecified:
        raise ValueError("HTTP role has no routable placement address")
    return host


_FATAL_STARTUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ray_actor_creation_task",
        re.compile(r"Exception raised in creation task:", re.IGNORECASE),
    ),
    ("ray_actor_died", re.compile(r"\bActorDiedError\b")),
    ("ray_actor_error", re.compile(r"\bRayActorError\b")),
    # A scheduler can die before Ray reports its enclosing actor failure.
    # Treat its explicit terminal exception marker as fatal immediately.
    ("engine_scheduler_failure", re.compile(r"Scheduler hit an exception:")),
    ("engine_argument_error", re.compile(r"\bsglang serve: error:")),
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

    from omni_flow.control_flow.sdk.transport import ROUTE_STATUS

    context = zmq.Context()
    dealer = context.socket(zmq.DEALER)
    try:
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.connect(f"tcp://{ip}:{port}")
        frame = {
            "__path__": ROUTE_STATUS,
            "data": {},
            "__ts__": time.time(),
            "__timeout_ms__": float(timeout_s) * 1000,
        }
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
    """Probe native HTTP health without relaxing the non-2xx readiness gate.

    Non-2xx bodies beyond the native diagnostic limit return ``error`` and
    ``ready=False`` with the observed ``status_code``, rather than partial JSON.
    """
    authority = f"[{host}]" if ":" in host and not host.startswith("[") else host
    url = f"http://{authority}:{port}/health"
    try:
        try:
            with open_response(url, method="GET", timeout=timeout_s, framing="chunks") as response:
                status_code = int(response.status)
                payload = json.loads(response.read().decode("utf-8"))
        except NativeHTTPError as exc:
            # Preserve an unhealthy backend's JSON status in the report. Native
            # non-success diagnostics are bounded; truncated JSON stays failed.
            status_code = int(exc.status)
            if exc.diagnostic["body_truncated"]:
                return {"ready": False, "url": url, "status_code": status_code,
                        "error": f"{exc!r}: native HTTP error body was truncated"}
            try:
                payload = json.loads(exc.body.decode("utf-8"))
            except (ValueError, UnicodeError) as error:
                return {"ready": False, "url": url, "status_code": status_code,
                        "error": repr(error)}
    except Exception as exc:
        return {"ready": False, "url": url, "error": repr(exc)}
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
    redis_password: str | None,
    expected_roles: Mapping[str, int] | Iterable[str],
    timeout_s: float,
    cluster_id: str | None = None,
) -> dict[str, Any]:
    """Resolve each role through the production registry, then probe status."""

    from omni_flow.control_flow._native import NativeServiceRegistry as ServiceRegistry

    service_version = _resolve_probe_service_version(
        redis_host,
        redis_port,
        redis_password,
        cluster_id=cluster_id,
    )
    registry = ServiceRegistry.connect(
        role_name="pd-readiness-probe",
        ip="0.0.0.0",
        port=0,
        dp_size=0,
        redis_host=redis_host,
        redis_port=redis_port,
        redis_password=redis_password,
        heartbeat_interval=0.02,
        query_interval=-1,
        service_version=service_version,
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

    address = getattr(args, 'ray_address', None)
    cluster_namespace = getattr(args, 'cluster_namespace', None)
    groups = getattr(args, 'owned_group', None)
    if cluster_namespace and groups:
        report['cluster_allocations'] = probe_owned_cluster_allocations(
            args.redis_host,
            args.redis_port,
            args.redis_password,
            cluster_namespace,
            groups,
        )
        if report['cluster_allocations']['fatal']:
            report['state'] = 'fatal'
            report['error'] = 'owned ClusterScheduler node reached dead state'
            return EXIT_FATAL, report
        if not report['cluster_allocations']['complete'] or not report['cluster_allocations'].get('ready', False):
            report['error'] = 'owned ClusterScheduler allocations are not observably ready yet'
            return EXIT_PENDING, report
    elif address and groups:
        report['ray_actors'] = probe_owned_ray_actors(address, groups, args.timeout)
        if report['ray_actors']['fatal']:
            report['state'] = 'fatal'
            report['error'] = 'owned Ray actor reached terminal DEAD state'
            return EXIT_FATAL, report
        if not report['ray_actors']['complete'] or not report['ray_actors'].get('ready', False):
            report['error'] = 'owned Ray actors are not observably ready yet'
            return EXIT_PENDING, report

    entry_host = getattr(args, 'entry_host', None)
    if getattr(args, 'entry_role', None):
        if cluster_namespace:
            try:
                entry_host = entry_registry_host(
                    args.redis_host,
                    args.redis_port,
                    args.redis_password,
                    args.entry_role,
                    cluster_id=cluster_namespace,
                )
            except ValueError:
                raise
            except Exception:
                entry_host = None
        else:
            entry_host = entry_actor_host(report['ray_actors']['actors'], args.entry_role)
        if entry_host is None:
            report['error'] = 'HTTP role placement is not observably ready yet'
            return EXIT_PENDING, report
    report["entry"] = probe_entry(entry_host, args.entry_port, args.timeout)
    report["entry"]["host"] = entry_host
    try:
        if cluster_namespace:
            report["roles"] = probe_roles(
                args.redis_host,
                args.redis_port,
                args.redis_password,
                expected_roles,
                args.timeout,
                cluster_id=cluster_namespace,
            )
        else:
            report["roles"] = probe_roles(
                args.redis_host,
                args.redis_port,
                args.redis_password,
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
    parser.add_argument("--redis-password")
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument("--entry-host", help="Explicit public or load-balancer address")
    entry.add_argument("--entry-role", help="Resolve one HTTP actor in the owned Ray groups")
    parser.add_argument("--entry-port", type=int, required=True)
    parser.add_argument(
        "--expected-role",
        action="append",
        required=True,
        help="Expected compute role as NAME or NAME=COUNT; repeat per role.",
    )
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--ray-address')
    parser.add_argument('--cluster-namespace')
    parser.add_argument('--owned-group', action='append')
    args = parser.parse_args()
    has_placement = bool(args.ray_address) or bool(args.cluster_namespace)
    if has_placement != bool(args.owned_group):
        parser.error('--ray-address/--cluster-namespace and --owned-group must be supplied together')
    if args.entry_role and not has_placement:
        parser.error('--entry-role requires --ray-address or --cluster-namespace with --owned-group')

    try:
        exit_code, report = inspect_readiness(args)
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        exit_code = EXIT_FATAL
        report = {"state": "fatal", "error": f"readiness probe crashed: {exc!r}"}
    _write_report(args.output, report)
    return exit_code


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    raise SystemExit(main())
