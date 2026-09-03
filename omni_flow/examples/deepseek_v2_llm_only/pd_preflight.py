#!/usr/bin/env python3
"""Two-host gates performed before a PD run starts Memory Manager."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
OMNI_FLOW_ROOT = next(parent for parent in HERE.parents if parent.name == "omni_flow")
REPO_ROOT = OMNI_FLOW_ROOT.parent
MR_PROBE_RESULT_PREFIX = "OMNI_FLOW_PD_MR_PROBE_RESULT="
PROBE_DIR_PREFIX = "omni_flow_pd_mr_probe_"
PACKAGE_NAMES = (
    "ray",
    "torch",
    "redis",
    "pyzmq",
    "pydantic",
    "mooncake-transfer-engine",
)
STRICT_VERSION_PACKAGES = tuple(name for name in PACKAGE_NAMES if name != "redis")
SUPPORTED_REDIS_CLIENT_MAJORS = frozenset({5, 6, 7, 8})
GIB = 1024 ** 3
MIB = 1024 ** 2
DEFAULT_MR_PROBE_CAPACITY_GIB = 4.0
DEFAULT_MR_PROBE_CHUNK_MIB = 64.0
DEFAULT_MR_PROBE_SHM_MARGIN_MIB = 512.0
DEFAULT_MR_PROBE_TIMEOUT_S = 60.0


@dataclass(frozen=True)
class TopologyLayout:
    prefill_replicas: int
    prefill_tp: int
    decode_replicas: int
    decode_tp: int

    @property
    def prefill_gpus(self) -> int:
        return self.prefill_replicas * self.prefill_tp

    @property
    def decode_gpus(self) -> int:
        return self.decode_replicas * self.decode_tp


def topology(name: str) -> TopologyLayout:
    normalized = str(name).strip().lower()
    if normalized == "p1d1":
        layout = TopologyLayout(1, 2, 1, 2)
    elif normalized == "p1d2":
        layout = TopologyLayout(1, 2, 2, 1)
    elif normalized == "p2d1":
        layout = TopologyLayout(2, 1, 1, 2)
    else:
        raise ValueError("topology must be p1d1, p1d2, or p2d1")
    return layout


def _run(command: list[str], *, timeout: float = 20.0) -> str:
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    return completed.stdout.strip()


def _ssh(remote: str, script: str, *, timeout: float = 20.0) -> str:
    command = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
    ]
    identity = os.environ.get("OMNI_FLOW_PD_SSH_IDENTITY", "").strip()
    known_hosts = os.environ.get("OMNI_FLOW_PD_SSH_KNOWN_HOSTS", "").strip()
    if identity:
        command.extend(["-i", identity])
    if known_hosts:
        command.extend([
            "-o", "StrictHostKeyChecking=yes",
            "-o", f"UserKnownHostsFile={known_hosts}",
        ])
    else:
        command.extend([
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
        ])
    command.extend([remote, script])
    return _run(
        command,
        timeout=timeout,
    )


def _versions_local() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name != "mooncake-transfer-engine":
                raise
            # Some internal Mooncake builds are installed as a shared
            # ``mooncake`` package without dist-info metadata.  Importability
            # and the native engine probe below are the authoritative checks.
            import mooncake.engine  # noqa: F401

            versions[name] = "import-ok-no-dist-info"
    return versions


def _versions_remote(
    remote: str, python_overlay: str = "", remote_python: str = "python3"
) -> dict[str, str]:
    names = json.dumps(PACKAGE_NAMES)
    code = (
        "import importlib.metadata as m,json;"
        f"names={names};versions={{}};"
        "exec(\"for n in names:\\n try: versions[n]=m.version(n)\\n except m.PackageNotFoundError:\\n  if n != 'mooncake-transfer-engine': raise\\n  import mooncake.engine\\n  versions[n]='import-ok-no-dist-info'\");"
        "print(json.dumps(versions,sort_keys=True))"
    )
    command = f"{shlex.quote(remote_python)} -c {shlex.quote(code)}"
    if python_overlay:
        command = (
            f"PYTHONPATH={shlex.quote(python_overlay)}:${{PYTHONPATH:-}} "
            + command
        )
    return json.loads(_ssh(remote, command))


def _package_versions_compatible(
    local: dict[str, str], remote: dict[str, str]
) -> tuple[bool, dict[str, Any]]:
    """Keep distributed ABI packages exact while allowing redis-py drift.

    Ray, Torch, Mooncake, PyZMQ and Pydantic participate in the distributed
    runtime or its serialized control contracts, so their versions must match
    byte-for-byte.  redis-py is only a client of the CI-owned Redis protocol;
    supported adjacent client releases can safely differ across hosts.
    """

    mismatches = {
        name: {"local": local.get(name), "remote": remote.get(name)}
        for name in STRICT_VERSION_PACKAGES
        if local.get(name) != remote.get(name)
    }

    def redis_major(value: str | None) -> int | None:
        if not value:
            return None
        head = value.split(".", 1)[0]
        return int(head) if head.isdigit() else None

    local_redis_major = redis_major(local.get("redis"))
    remote_redis_major = redis_major(remote.get("redis"))
    redis_supported = (
        local_redis_major in SUPPORTED_REDIS_CLIENT_MAJORS
        and remote_redis_major in SUPPORTED_REDIS_CLIENT_MAJORS
    )
    detail = {
        "local": local,
        "remote": remote,
        "policy": {
            "strict_exact": list(STRICT_VERSION_PACKAGES),
            "redis_client_supported_majors": sorted(SUPPORTED_REDIS_CLIENT_MAJORS),
        },
        "strict_mismatches": mismatches,
        "redis_client": {
            "local_major": local_redis_major,
            "remote_major": remote_redis_major,
            "supported": redis_supported,
        },
    }
    return not mismatches and redis_supported, detail


def _gpu_rows(output: str) -> list[dict[str, int]]:
    rows = []
    for raw in output.splitlines():
        if not raw.strip():
            continue
        index, free_mib, utilization = (
            int(part.strip()) for part in raw.split(",")
        )
        rows.append({
            "index": index,
            "free_mib": free_mib,
            "utilization_percent": utilization,
        })
    return rows


def _gpu_query(remote: str | None = None) -> list[dict[str, int]]:
    command = (
        "nvidia-smi --query-gpu=index,memory.free,utilization.gpu "
        "--format=csv,noheader,nounits"
    )
    output = _ssh(remote, command) if remote else _run(command.split())
    return _gpu_rows(output)


def _ib_devices(output: str) -> set[str]:
    devices = set()
    for raw in output.splitlines():
        value = raw.strip().split()
        if value and value[0].startswith("mlx5_"):
            devices.add(value[0])
    return devices


def _tcp_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _resource_numeric_values(text: str, key: str) -> list[float]:
    values = []
    prefix = f"{key}:"
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped.startswith(prefix):
            continue
        scalar = stripped[len(prefix):].split("#", 1)[0].strip()
        values.append(float(scalar))
    return values


def _probe_existing_ray_runtime(
    address: str,
    *,
    native_libstdcxx_preload: str,
    prefill_gid_index: int,
    decode_gid_index: int,
) -> list[dict[str, Any]]:
    """Import the native transfer stack inside one worker on every Ray node."""

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    @ray.remote(num_cpus=0)
    def _probe(expected_gid_index: int, native_preload: str) -> dict[str, Any]:
        import importlib.metadata as metadata
        import os as worker_os
        import socket as worker_socket
        import subprocess as worker_subprocess
        import sys as worker_sys

        child_env = worker_os.environ.copy()
        child_env["LD_PRELOAD"] = native_preload
        child_env["MC_GID_INDEX"] = str(expected_gid_index)
        child_env["__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__"] = "0"
        child_env["__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__"] = "0"
        completed = worker_subprocess.run(
            [
                worker_sys.executable,
                "-c",
                "import json,os,mooncake.engine;print(json.dumps({"
                "'gid':os.environ.get('MC_GID_INDEX'),"
                "'ld_preload':os.environ.get('LD_PRELOAD'),"
                "'rust_client':os.environ.get("
                "'__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__'),"
                "'rust_server':os.environ.get("
                "'__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__')}))",
            ],
            env=child_env,
            text=True,
            stdout=worker_subprocess.PIPE,
            stderr=worker_subprocess.PIPE,
            timeout=20,
        )
        try:
            child_values = json.loads(completed.stdout.strip())
        except Exception:
            child_values = {}
        native_import = {
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "error": completed.stderr.strip(),
            "expected_gid_index": str(expected_gid_index),
            "native_preload": native_preload,
            "child_environment": child_values,
        }
        return {
            "hostname": worker_socket.gethostname(),
            "node_id": ray.get_runtime_context().get_node_id(),
            "python": worker_sys.executable,
            "sys_path": list(worker_sys.path),
            "ray_version": metadata.version("ray"),
            "mooncake_version": (
                metadata.version("mooncake-transfer-engine")
                if any(
                    dist.metadata.get("Name") == "mooncake-transfer-engine"
                    for dist in metadata.distributions()
                )
                else "import-ok-no-dist-info"
            ),
            "native_import": native_import,
            "environment": {
                "LD_PRELOAD": worker_os.environ.get("LD_PRELOAD", ""),
                "rust_zmq_client": worker_os.environ.get(
                    "__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__", ""),
                "rust_zmq_server": worker_os.environ.get(
                    "__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__", ""),
            },
        }

    ray.init(address=address, ignore_reinit_error=True, logging_level="ERROR")
    try:
        refs = []
        nodes = []
        for node in ray.nodes():
            if not node.get("Alive"):
                continue
            node_id = str(node.get("NodeID") or "")
            labels = dict(node.get("Labels") or {})
            nodes.append({
                "node_id": node_id,
                "address": node.get("NodeManagerAddress"),
                "labels": labels,
            })
            role = str(labels.get("omni_flow.role") or "")
            expected_gid = (
                prefill_gid_index if role == "prefill" else decode_gid_index
            )
            refs.append(_probe.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=node_id, soft=False,
                ),
            ).remote(expected_gid, native_libstdcxx_preload))
        results = ray.get(refs, timeout=30)
        for node, result in zip(nodes, results):
            result["labels"] = node["labels"]
            result["address"] = node["address"]
        return results
    finally:
        ray.shutdown()


def _parse_mr_probe_output(stdout: str) -> dict[str, Any]:
    for raw in reversed(stdout.splitlines()):
        if raw.startswith(MR_PROBE_RESULT_PREFIX):
            payload = raw[len(MR_PROBE_RESULT_PREFIX):]
            value = json.loads(payload)
            if not isinstance(value, dict):
                raise TypeError("MR probe result must be a JSON object")
            return value
    raise ValueError("MR probe subprocess did not emit its result marker")


def _active_mm_actor_names(ray_module: Any) -> list[dict[str, str]]:
    active = []
    for item in ray_module.util.list_named_actors(all_namespaces=True):
        name = str(item.get("name") or "")
        if not name.startswith("mm_actor_"):
            continue
        active.append({
            "name": name,
            "namespace": str(item.get("namespace") or ""),
        })
    return sorted(active, key=lambda item: (item["namespace"], item["name"]))


def _probe_existing_ray_full_mr(
    address: str,
    *,
    native_libstdcxx_preload: str,
    python_overlay: str,
    prefill_hostname: str,
    decode_hostname: str,
    prefill_ib: str,
    decode_ib: str,
    prefill_gid_index: int,
    decode_gid_index: int,
    capacity_bytes: int,
    chunk_bytes: int,
    margin_bytes: int,
    timeout_s: float,
) -> list[dict[str, Any]]:
    """Run one full-footprint, production-shaped MR child on each role node."""

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    @ray.remote(num_cpus=0)
    def _probe(
        role: str,
        hostname: str,
        ib_device: str,
        expected_gid_index: int,
        native_preload: str,
        overlay: str,
        repo_root: str,
        probe_script: str,
        requested_capacity: int,
        requested_chunk: int,
        requested_margin: int,
        subprocess_timeout_s: float,
    ) -> dict[str, Any]:
        import os as worker_os
        from pathlib import Path as WorkerPath
        import shutil as worker_shutil
        import signal as worker_signal
        import socket as worker_socket
        import subprocess as worker_subprocess
        import sys as worker_sys
        import uuid as worker_uuid

        probe_dir = WorkerPath("/dev/shm") / (
            f"{PROBE_DIR_PREFIX}{role}_{worker_uuid.uuid4().hex}"
        )
        child_env = worker_os.environ.copy()
        child_env["LD_PRELOAD"] = native_preload
        child_env["MC_GID_INDEX"] = str(expected_gid_index)
        child_env["__OMNI_FLOW_USE_RUST_ZMQ_IPC_CLIENT__"] = "0"
        child_env["__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__"] = "0"
        python_paths = [value for value in (
            overlay, repo_root, child_env.get("PYTHONPATH", ""),
        ) if value]
        child_env["PYTHONPATH"] = ":".join(python_paths)
        command = [
            worker_sys.executable,
            probe_script,
            "--role", role,
            "--hostname", hostname,
            "--ib-device", ib_device,
            "--capacity-bytes", str(requested_capacity),
            "--chunk-bytes", str(requested_chunk),
            "--margin-bytes", str(requested_margin),
            "--probe-dir", str(probe_dir),
        ]
        process = worker_subprocess.Popen(
            command,
            env=child_env,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=worker_subprocess.PIPE,
            stderr=worker_subprocess.PIPE,
            start_new_session=True,
            cwd=repo_root,
        )
        timed_out = False
        stdout = ""
        stderr = ""
        try:
            stdout, stderr = process.communicate(timeout=subprocess_timeout_s)
        except worker_subprocess.TimeoutExpired:
            timed_out = True
            try:
                worker_os.killpg(process.pid, worker_signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                stdout, stderr = process.communicate(timeout=5)
            except worker_subprocess.TimeoutExpired:
                try:
                    worker_os.killpg(process.pid, worker_signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = process.communicate()

        parse_error = ""
        try:
            report = _parse_mr_probe_output(stdout)
        except Exception as exc:
            report = {}
            parse_error = repr(exc)

        # The child normally removes its own directory. This second cleanup is
        # required for SIGKILL/native-crash paths; the process has exited, so
        # the kernel has already released any still-registered MRs.
        outer_cleanup_error = ""
        try:
            if probe_dir.exists():
                worker_shutil.rmtree(probe_dir)
        except Exception as exc:
            outer_cleanup_error = repr(exc)
        probe_dir_removed = not probe_dir.exists()
        return {
            "role": role,
            "hostname": worker_socket.gethostname(),
            "node_id": ray.get_runtime_context().get_node_id(),
            "expected": {
                "hostname": hostname,
                "ib_device": ib_device,
                "gid_index": str(expected_gid_index),
                "capacity_bytes": requested_capacity,
                "chunk_bytes": requested_chunk,
                "margin_bytes": requested_margin,
            },
            "command": command,
            "returncode": process.returncode,
            "timed_out": timed_out,
            "parse_error": parse_error,
            "stdout_tail": stdout[-4096:],
            "stderr_tail": stderr[-4096:],
            "report": report,
            "outer_cleanup": {
                "probe_dir": str(probe_dir),
                "probe_dir_removed": probe_dir_removed,
                "error": outer_cleanup_error,
            },
        }

    ray.init(address=address, ignore_reinit_error=True, logging_level="ERROR")
    try:
        active_mm_actors = _active_mm_actor_names(ray)
        if active_mm_actors:
            raise RuntimeError(
                "full-footprint MR probe refused while Memory Manager actors "
                f"are alive: {active_mm_actors}"
            )

        role_nodes: dict[str, dict[str, Any]] = {}
        for node in ray.nodes():
            if not node.get("Alive"):
                continue
            labels = dict(node.get("Labels") or {})
            role = str(labels.get("omni_flow.role") or "")
            if role not in {"prefill", "decode"}:
                continue
            if role in role_nodes:
                raise RuntimeError(f"multiple live Ray nodes carry role label {role!r}")
            role_nodes[role] = {
                "node_id": str(node.get("NodeID") or ""),
                "address": str(node.get("NodeManagerAddress") or ""),
                "labels": labels,
            }
        if set(role_nodes) != {"prefill", "decode"}:
            raise RuntimeError(
                "full-footprint MR probe requires exactly one live prefill and "
                f"one live decode label, found {sorted(role_nodes)}"
            )

        role_config = {
            "prefill": {
                "hostname": prefill_hostname,
                "ib_device": prefill_ib,
                "gid_index": prefill_gid_index,
            },
            "decode": {
                "hostname": decode_hostname,
                "ib_device": decode_ib,
                "gid_index": decode_gid_index,
            },
        }
        refs = []
        ordered_roles = ["prefill", "decode"]
        for role in ordered_roles:
            node = role_nodes[role]
            config = role_config[role]
            refs.append(_probe.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=node["node_id"], soft=False,
                ),
            ).remote(
                role,
                config["hostname"],
                config["ib_device"],
                config["gid_index"],
                native_libstdcxx_preload,
                python_overlay,
                str(REPO_ROOT),
                str(HERE / "pd_mr_probe.py"),
                int(capacity_bytes),
                int(chunk_bytes),
                int(margin_bytes),
                float(timeout_s),
            ))
        results = ray.get(refs, timeout=float(timeout_s) + 30.0)
        for role, result in zip(ordered_roles, results):
            result["labels"] = role_nodes[role]["labels"]
            result["address"] = role_nodes[role]["address"]
        return results
    finally:
        ray.shutdown()


def _mr_probe_results_ok(
    results: list[dict[str, Any]],
    *,
    capacity_bytes: int,
    chunk_bytes: int,
    margin_bytes: int,
    prefill_gid_index: int,
    decode_gid_index: int,
    prefill_ib: str,
    decode_ib: str,
) -> bool:
    by_role = {str(item.get("role") or ""): item for item in results}
    if set(by_role) != {"prefill", "decode"}:
        return False
    expected_chunks = (int(capacity_bytes) + int(chunk_bytes) - 1) // int(chunk_bytes)
    expected_role = {
        "prefill": (str(prefill_gid_index), prefill_ib),
        "decode": (str(decode_gid_index), decode_ib),
    }
    for role, (gid_index, ib_device) in expected_role.items():
        item = by_role[role]
        report = item.get("report") or {}
        cleanup = report.get("cleanup") or {}
        outer_cleanup = item.get("outer_cleanup") or {}
        if item.get("returncode") != 0 or item.get("timed_out"):
            return False
        if item.get("parse_error") or outer_cleanup.get("error"):
            return False
        if not outer_cleanup.get("probe_dir_removed"):
            return False
        if not report.get("success") or report.get("running_memory_managers"):
            return False
        if report.get("gid_index") != gid_index or report.get("ib_device") != ib_device:
            return False
        if report.get("capacity_bytes") != int(capacity_bytes):
            return False
        if report.get("chunk_bytes") != int(chunk_bytes):
            return False
        if report.get("margin_bytes") != int(margin_bytes):
            return False
        if report.get("expected_chunks") != expected_chunks:
            return False
        if report.get("registered_chunks") != expected_chunks:
            return False
        if report.get("registered_bytes") != int(capacity_bytes):
            return False
        if report.get("shm_free_before_bytes", -1) < (
            int(capacity_bytes) + int(margin_bytes)
        ):
            return False
        if not all(cleanup.get(key) for key in (
            "engine_closed", "pool_cleaned", "probe_dir_removed",
        )):
            return False
    return True


def _add(
    checks: list[dict[str, Any]], errors: list[str], name: str,
    ok: bool, detail: Any,
) -> None:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})
    if not ok:
        errors.append(f"{name}: {detail}")


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    layout = topology(args.topology)
    prefill_tp = layout.prefill_tp
    decode_tp = layout.decode_tp
    _add(
        checks,
        errors,
        "four_gpu_topology",
        (
            layout.prefill_gpus == 2
            and layout.decode_gpus == 2
            and layout.prefill_gpus + layout.decode_gpus == 4
            and (layout.prefill_replicas != 1 or layout.prefill_tp == 2)
            and (layout.decode_replicas != 1 or layout.decode_tp == 2)
        ),
        {
            "prefill": {
                "replicas": layout.prefill_replicas,
                "tp": layout.prefill_tp,
                "gpus": layout.prefill_gpus,
            },
            "decode": {
                "replicas": layout.decode_replicas,
                "tp": layout.decode_tp,
                "gpus": layout.decode_gpus,
            },
            "total_gpus": layout.prefill_gpus + layout.decode_gpus,
        },
    )
    if args.mr_probe_capacity_gib <= 0:
        raise ValueError("mr_probe_capacity_gib must be positive")
    if args.mr_probe_chunk_mib <= 0:
        raise ValueError("mr_probe_chunk_mib must be positive")
    if args.mr_probe_shm_margin_mib < 0:
        raise ValueError("mr_probe_shm_margin_mib must be non-negative")
    if args.mr_probe_timeout_s <= 0:
        raise ValueError("mr_probe_timeout_s must be positive")
    mr_probe_capacity_bytes = int(float(args.mr_probe_capacity_gib) * GIB)
    mr_probe_chunk_bytes = int(float(args.mr_probe_chunk_mib) * MIB)
    mr_probe_margin_bytes = int(float(args.mr_probe_shm_margin_mib) * MIB)
    if mr_probe_chunk_bytes > mr_probe_capacity_bytes:
        raise ValueError("MR probe chunk size cannot exceed its total capacity")

    expected_user = args.remote.split("@", 1)[0] if "@" in args.remote else ""
    _add(
        checks, errors, "remote_account",
        bool(expected_user),
        {"configured": args.remote, "required_user": expected_user},
    )

    try:
        identity = _ssh(args.remote, "printf '%s' \"$(id -un)\"")
        _add(checks, errors, "ssh_identity", identity == expected_user, identity)
    except Exception as exc:
        _add(checks, errors, "ssh_identity", False, repr(exc))
        return {"success": False, "checks": checks, "errors": errors}

    try:
        local_versions = _versions_local()
        remote_versions = _versions_remote(
            args.remote, args.python_overlay, args.remote_python
        )
        versions_ok, versions_detail = _package_versions_compatible(
            local_versions, remote_versions
        )
        _add(
            checks, errors, "package_versions",
            versions_ok,
            versions_detail,
        )
    except Exception as exc:
        _add(checks, errors, "package_versions", False, repr(exc))

    try:
        local_gpus = _gpu_query()
        remote_gpus = _gpu_query(args.remote)
        local_ok = (
            len(local_gpus) >= layout.prefill_gpus
            and all(row["free_mib"] >= args.min_free_gpu_mib
                    and row["utilization_percent"] <= args.max_gpu_utilization
                    for row in local_gpus[:layout.prefill_gpus])
        )
        remote_ok = (
            len(remote_gpus) >= layout.decode_gpus
            and all(row["free_mib"] >= args.min_free_gpu_mib
                    and row["utilization_percent"] <= args.max_gpu_utilization
                    for row in remote_gpus[:layout.decode_gpus])
        )
        _add(
            checks, errors, "gpu_capacity", local_ok and remote_ok,
            {
                "prefill_replicas": layout.prefill_replicas,
                "prefill_tp": prefill_tp,
                "prefill_gpus": layout.prefill_gpus,
                "decode_replicas": layout.decode_replicas,
                "decode_tp": decode_tp,
                "decode_gpus": layout.decode_gpus,
                "local": local_gpus,
                "remote": remote_gpus,
                "min_free_gpu_mib": args.min_free_gpu_mib,
            },
        )
    except Exception as exc:
        _add(checks, errors, "gpu_capacity", False, repr(exc))

    try:
        local_ib = _ib_devices(_run(["ibv_devices"]))
        remote_ib = _ib_devices(_ssh(args.remote, "ibv_devices"))
        _add(
            checks, errors, "host_local_ib_devices",
            args.prefill_ib in local_ib and args.decode_ib in remote_ib,
            {
                "prefill_required": args.prefill_ib,
                "prefill_visible": sorted(local_ib),
                "decode_required": args.decode_ib,
                "decode_visible": sorted(remote_ib),
            },
        )
    except Exception as exc:
        _add(checks, errors, "host_local_ib_devices", False, repr(exc))

    model_config = Path(args.model_root) / "config.json"
    local_model_ok = model_config.is_file() and os.access(model_config, os.R_OK)
    remote_model = _ssh(
        args.remote,
        f"test -r {shlex.quote(str(model_config))} && echo yes || echo no",
    )
    _add(
        checks, errors, "model_checkpoint",
        local_model_ok and remote_model == "yes",
        {"path": str(model_config), "local": local_model_ok, "remote": remote_model},
    )

    allow_existing = args.allow_existing_ray
    allow_existing_redis = args.allow_existing_redis
    redis_ok = _tcp_open(args.ray_head_ip, args.redis_port)
    try:
        remote_redis = _ssh(
            args.remote,
            shlex.quote(args.remote_python) + " -c " + shlex.quote(
                "import socket;"
                f"s=socket.create_connection(({args.ray_head_ip!r},{args.redis_port}),3);"
                "s.close();print('yes')"
            ),
        )
    except Exception as exc:
        remote_redis = repr(exc)
    redis_passed = (
        redis_ok and remote_redis == "yes"
        if allow_existing_redis
        else not redis_ok and remote_redis != "yes"
    )
    _add(
        checks, errors,
        "shared_redis_reachable"
        if allow_existing_redis else "shared_redis_port_available",
        redis_passed,
        {"local": redis_ok, "remote": remote_redis,
         "address": f"{args.ray_head_ip}:{args.redis_port}"},
    )

    local_ray_port_busy = _tcp_open(args.ray_head_ip, args.ray_port)
    entry_port_busy = _tcp_open(args.ray_head_ip, args.entry_port)
    _add(
        checks, errors, "owned_ports",
        (allow_existing or not local_ray_port_busy) and not entry_port_busy,
        {
            "ray_port_busy": local_ray_port_busy,
            "entry_port_busy": entry_port_busy,
            "allow_existing_ray": allow_existing,
        },
    )

    if allow_existing and not args.skip_ray_runtime_probe:
        try:
            runtime = _probe_existing_ray_runtime(
                f"{args.ray_head_ip}:{args.ray_port}",
                native_libstdcxx_preload=args.native_libstdcxx_preload,
                prefill_gid_index=args.prefill_mc_gid_index,
                decode_gid_index=args.decode_mc_gid_index,
            )
            roles = {
                str(item.get("labels", {}).get("omni_flow.role") or ""): item
                for item in runtime
            }
            expected_gid = {
                "prefill": str(args.prefill_mc_gid_index),
                "decode": str(args.decode_mc_gid_index),
            }
            runtime_ok = set(roles) == {"prefill", "decode"}
            for role, gid_index in expected_gid.items():
                item = roles.get(role, {})
                native_import = item.get("native_import", {})
                child_environment = native_import.get("child_environment", {})
                runtime_ok = runtime_ok and bool(
                    native_import.get("ok")
                )
                runtime_ok = runtime_ok and (
                    child_environment.get("gid") == gid_index
                )
                runtime_ok = runtime_ok and (
                    child_environment.get("rust_client") == "0"
                    and child_environment.get("rust_server") == "0"
                )
                runtime_ok = runtime_ok and any(
                    str(path).startswith(args.python_overlay)
                    for path in item.get("sys_path", [])
                )
            _add(
                checks, errors, "existing_ray_native_runtime",
                runtime_ok, runtime,
            )
        except Exception as exc:
            _add(
                checks, errors, "existing_ray_native_runtime", False,
                repr(exc),
            )

    if allow_existing:
        try:
            mr_probe_results = _probe_existing_ray_full_mr(
                f"{args.ray_head_ip}:{args.ray_port}",
                native_libstdcxx_preload=args.native_libstdcxx_preload,
                python_overlay=args.python_overlay,
                prefill_hostname=args.ray_head_ip,
                decode_hostname=args.decode_node_ip,
                prefill_ib=args.prefill_ib,
                decode_ib=args.decode_ib,
                prefill_gid_index=args.prefill_mc_gid_index,
                decode_gid_index=args.decode_mc_gid_index,
                capacity_bytes=mr_probe_capacity_bytes,
                chunk_bytes=mr_probe_chunk_bytes,
                margin_bytes=mr_probe_margin_bytes,
                timeout_s=args.mr_probe_timeout_s,
            )
            mr_probe_ok = _mr_probe_results_ok(
                mr_probe_results,
                capacity_bytes=mr_probe_capacity_bytes,
                chunk_bytes=mr_probe_chunk_bytes,
                margin_bytes=mr_probe_margin_bytes,
                prefill_gid_index=args.prefill_mc_gid_index,
                decode_gid_index=args.decode_mc_gid_index,
                prefill_ib=args.prefill_ib,
                decode_ib=args.decode_ib,
            )
            _add(
                checks, errors, "full_footprint_mr_probe",
                mr_probe_ok, mr_probe_results,
            )
        except Exception as exc:
            _add(
                checks, errors, "full_footprint_mr_probe", False,
                repr(exc),
            )

    resource_path = Path(args.resource)
    resource_text = resource_path.read_text()
    strict_count = resource_text.count("offload_metadata_strict: true")
    cpu_capacities = _resource_numeric_values(resource_text, "cpu_capacity_gb")
    chunk_limits = _resource_numeric_values(
        resource_text, "transfer_engine_chunk_size_limit_gb",
    )
    expected_mm_groups = 2
    template_ok = (
        strict_count == expected_mm_groups
        and "disaggregation_ib_device: ${PREFILL_IB}" in resource_text
        and "disaggregation_ib_device: ${DECODE_IB}" in resource_text
        and "disaggregation_gid_index: ${PREFILL_MC_GID_INDEX}" in resource_text
        and "disaggregation_gid_index: ${DECODE_MC_GID_INDEX}" in resource_text
        and cpu_capacities == [args.mr_probe_capacity_gib] * expected_mm_groups
        and chunk_limits == [args.mr_probe_chunk_mib / 1024.0] * expected_mm_groups
    )
    _add(
        checks, errors, "strict_template_contract", template_ok,
        {
            "strict_group_count": strict_count,
            "expected_memory_manager_group_count": expected_mm_groups,
            "resource": str(resource_path),
            "cpu_capacity_gb": cpu_capacities,
            "transfer_engine_chunk_size_limit_gb": chunk_limits,
            "mr_probe_capacity_bytes": mr_probe_capacity_bytes,
            "mr_probe_chunk_bytes": mr_probe_chunk_bytes,
            "mr_probe_margin_bytes": mr_probe_margin_bytes,
        },
    )

    return {
        "success": not errors,
        "topology": args.topology,
        "prefill_replicas": layout.prefill_replicas,
        "prefill_tp": prefill_tp,
        "prefill_gpus": layout.prefill_gpus,
        "decode_replicas": layout.decode_replicas,
        "decode_tp": decode_tp,
        "decode_gpus": layout.decode_gpus,
        "checks": checks,
        "errors": errors,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remote", default=os.environ.get(
            "REMOTE_SSH", "hadoop-friday-llm@33.29.17.149"),
    )
    parser.add_argument(
        "--topology", default=os.environ.get("OMNI_FLOW_PD_TOPOLOGY", "p1d2"),
        choices=("p1d1", "p1d2", "p2d1"),
    )
    parser.add_argument(
        "--ray-head-ip", default=os.environ.get("RAY_HEAD_IP", "10.245.0.216"),
    )
    parser.add_argument(
        "--decode-node-ip",
        default=os.environ.get("DECODE_NODE_IP", "33.29.16.119"),
    )
    parser.add_argument("--ray-port", type=int, default=int(os.environ.get("RAY_PORT", "6380")))
    parser.add_argument("--redis-port", type=int, default=int(os.environ.get("REDIS_PORT", "6379")))
    parser.add_argument("--entry-port", type=int, default=int(os.environ.get("ENTRY_PORT", "8181")))
    parser.add_argument("--prefill-ib", default=os.environ.get("PREFILL_IB", "mlx5_5"))
    parser.add_argument("--decode-ib", default=os.environ.get("DECODE_IB", "mlx5_1"))
    parser.add_argument(
        "--prefill-mc-gid-index", type=int,
        default=int(os.environ.get("PREFILL_MC_GID_INDEX", "7")),
    )
    parser.add_argument(
        "--decode-mc-gid-index", type=int,
        default=int(os.environ.get("DECODE_MC_GID_INDEX", "11")),
    )
    parser.add_argument(
        "--model-root", default=os.environ.get("OMNI_FLOW_MODEL_ROOT"),
    )
    parser.add_argument(
        "--resource", default=str(HERE / "resource_pd.yaml"),
    )
    parser.add_argument(
        "--python-overlay",
        default=os.environ.get(
            "OMNI_FLOW_PD_PYTHON_OVERLAY",
            "/tmp/omni_pd_py_overlay_20260816_v2",
        ),
    )
    parser.add_argument(
        "--remote-python",
        default=os.environ.get("OMNI_FLOW_PD_REMOTE_PYTHON_BIN", "python3"),
        help="absolute Python interpreter used by non-interactive worker SSH commands",
    )
    parser.add_argument(
        "--native-libstdcxx-preload",
        default=os.environ.get(
            "OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD",
            "",
        ),
    )
    parser.add_argument(
        "--min-free-gpu-mib", type=int,
        default=int(os.environ.get("OMNI_FLOW_PD_MIN_FREE_GPU_MIB", "80000")),
    )
    parser.add_argument(
        "--max-gpu-utilization", type=int,
        default=int(os.environ.get("OMNI_FLOW_PD_MAX_GPU_UTILIZATION", "5")),
    )
    parser.add_argument(
        "--mr-probe-capacity-gib", type=float,
        default=float(os.environ.get(
            "OMNI_FLOW_PD_MR_PROBE_CAPACITY_GIB",
            str(DEFAULT_MR_PROBE_CAPACITY_GIB),
        )),
        help="full temporary-pool footprint registered on each labelled node",
    )
    parser.add_argument(
        "--mr-probe-chunk-mib", type=float,
        default=float(os.environ.get(
            "OMNI_FLOW_PD_MR_PROBE_CHUNK_MIB",
            str(DEFAULT_MR_PROBE_CHUNK_MIB),
        )),
        help="physical mmap/MR chunk size; 64 MiB is the verified host-pair limit",
    )
    parser.add_argument(
        "--mr-probe-shm-margin-mib", type=float,
        default=float(os.environ.get(
            "OMNI_FLOW_PD_MR_PROBE_SHM_MARGIN_MIB",
            str(DEFAULT_MR_PROBE_SHM_MARGIN_MIB),
        )),
        help="free /dev/shm retained in addition to the complete probe pool",
    )
    parser.add_argument(
        "--mr-probe-timeout-s", type=float,
        default=float(os.environ.get(
            "OMNI_FLOW_PD_MR_PROBE_TIMEOUT_S",
            str(DEFAULT_MR_PROBE_TIMEOUT_S),
        )),
        help="per-node subprocess deadline; timeout is a hard preflight failure",
    )
    parser.add_argument(
        "--allow-existing-ray", action="store_true",
        default=os.environ.get("OMNI_FLOW_PD_ALLOW_EXISTING_RAY", "0") == "1",
    )
    parser.add_argument(
        "--allow-existing-redis", action="store_true",
        help="accept the harness-owned Redis during the post-start runtime probe",
    )
    parser.add_argument("--skip-ray-runtime-probe", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if not args.model_root:
        parser.error("--model-root or OMNI_FLOW_MODEL_ROOT is required")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run_preflight(args)
    except Exception as exc:
        report = {"success": False, "checks": [], "errors": [repr(exc)]}
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n")
    return 0 if report.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
