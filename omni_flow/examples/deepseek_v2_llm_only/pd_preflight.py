#!/usr/bin/env python3
"""Two-host gates performed before a PD run starts Memory Manager."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.metadata
import json
import os
from pathlib import Path
import re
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
    "native-transfer-sha256",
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
    prefill_pp: int = 1
    decode_pp: int = 1
    prefill_attention_dp: int = 1
    decode_attention_dp: int = 1
    prefill_cp: int = 1
    decode_cp: int = 1
    prefill_nodes: int = 1
    decode_nodes: int = 1
    shared_hosts: bool = False

    @property
    def prefill_gpus(self) -> int:
        return self.prefill_replicas * self.prefill_tp * self.prefill_pp

    @property
    def decode_gpus(self) -> int:
        return self.decode_replicas * self.decode_tp * self.decode_pp


# TP is the full launch width; attention DP partitions that width rather than
# multiplying GPU allocation. Legacy p1d2/p2d1 remain separate role replicas.
PARALLEL_AXES = {
    "single": (1, 1, 1, 1),
    "tp2": (1, 2, 1, 1),
    "dpa2": (1, 2, 2, 1),
    "pp2": (2, 1, 1, 1),
    "cp2": (1, 2, 1, 2),
}
# Preserve the original PP/DPA port blocks; append CP combinations afterwards.
# CP means prefill attention CP on the producer, decode CP (DCP) on the consumer.
# Both partition the launch TP width; neither multiplies the physical GPU count.
PARALLEL_TOPOLOGIES = {}
for include_cp in (False, True):
    for source, prefill in PARALLEL_AXES.items():
        for target, decode in PARALLEL_AXES.items():
            has_cp = source == "cp2" or target == "cp2"
            if has_cp != include_cp:
                continue
            if not has_cp and source not in {"dpa2", "pp2"} and target not in {"dpa2", "pp2"}:
                continue
            PARALLEL_TOPOLOGIES[f"{source}_to_{target}"] = TopologyLayout(
                1, prefill[1], 1, decode[1], prefill[0], decode[0],
                prefill[2], decode[2], prefill[3], decode[3],
            )
LEGACY_TOPOLOGIES = ("p1d1", "p1d2", "p2d1", "ptp1dtp2", "ptp2dtp1", "ptp2dtp2")
SUPPORTED_TOPOLOGIES = (*LEGACY_TOPOLOGIES, *PARALLEL_TOPOLOGIES, 'p2dpa2_x2')


def topology(name: str) -> TopologyLayout:
    normalized = str(name).strip().lower()
    if normalized == "p1d1":
        layout = TopologyLayout(1, 1, 1, 1)
    elif normalized == "p1d2":
        layout = TopologyLayout(1, 1, 2, 1)
    elif normalized == "p2d1":
        layout = TopologyLayout(2, 1, 1, 1)
    elif normalized == "ptp1dtp2":
        layout = TopologyLayout(1, 1, 1, 2)
    elif normalized == "ptp2dtp1":
        layout = TopologyLayout(1, 2, 1, 1)
    elif normalized == "ptp2dtp2":
        layout = TopologyLayout(1, 2, 1, 2)
    elif normalized == 'p2dpa2_x2':
        layout = TopologyLayout(2, 1, 1, 2, decode_attention_dp=2,
                                decode_nodes=2, shared_hosts=True)
    elif normalized in PARALLEL_TOPOLOGIES:
        layout = PARALLEL_TOPOLOGIES[normalized]
    else:
        raise ValueError(f"unsupported PD topology: {name!r}; expected one of {SUPPORTED_TOPOLOGIES}")
    return layout


def _valid_two_node_topology(layout: TopologyLayout) -> bool:
    """Validate actual PP/TP/attention-DP allocation on two two-GPU hosts."""
    return (
        layout.prefill_tp >= 1
        and layout.decode_tp >= 1
        and layout.prefill_replicas >= 1
        and layout.decode_replicas >= 1
        and layout.prefill_pp >= 1
        and layout.decode_pp >= 1
        and layout.prefill_attention_dp >= 1
        and layout.decode_attention_dp >= 1
        and layout.prefill_cp >= 1
        and layout.decode_cp >= 1
        and layout.prefill_nodes >= 1
        and layout.decode_nodes >= 1
        and layout.prefill_tp * layout.prefill_pp % layout.prefill_nodes == 0
        and layout.decode_tp * layout.decode_pp % layout.decode_nodes == 0
        and (not layout.shared_hosts or (
            layout.prefill_replicas * layout.prefill_nodes == 2
            and layout.decode_replicas * layout.decode_nodes == 2
            and layout.prefill_gpus % 2 == layout.decode_gpus % 2 == 0))
        and layout.prefill_tp % (layout.prefill_attention_dp * layout.prefill_cp) == 0
        and layout.decode_tp % (layout.decode_attention_dp * layout.decode_cp) == 0
        and 1 <= layout.prefill_gpus <= 2
        and 1 <= layout.decode_gpus <= 2
        and layout.prefill_gpus + layout.decode_gpus <= 4
    )


def configured_topology(layout: TopologyLayout, app: dict, resources: dict) -> dict:
    """Compare the selected matrix cell with the inherited launch configuration.

    This harness owns the two role names. Only numeric topology fields are
    expanded/reported; credentials and unrelated model configuration stay private.
    """
    from string import Template
    from omni_flow.utils.config_utils import resolve_role_config_with_extends

    def integer(value):
        if isinstance(value, str):
            value = Template(value).substitute(os.environ)
            if not value.isdecimal():
                raise ValueError("topology dimensions must be positive integers")
            value = int(value)
        if type(value) is not int or value < 1:
            raise ValueError("topology dimensions must be positive integers")
        return value

    result = {}
    for phase, name in (("prefill", "llm_prefill"), ("decode", "llm")):
        config = resolve_role_config_with_extends(name, app)
        if not isinstance(config, dict):
            raise ValueError(f"missing PD application role: {name}")
        backend = config.get("backend_params", {})
        matches = [(group, role) for group in resources["resources"]["resource_groups"]
                   for role in group.get("roles", []) if role.get("name") == name]
        if len(matches) != 1:
            raise ValueError(f"expected one PD resource role: {name}")
        group, role = matches[0]
        resource = role['resource']
        actual = {
            "tp": integer(backend.get("tensor_parallel_size", 1)),
            "pp": integer(backend.get("pp_size", 1)),
            "attention_dp": integer(backend.get("attn_dp_size", 1)),
            "cp": integer(backend.get("attn_cp_size" if phase == "prefill" else "dcp_size", 1)),
            "replicas": integer(resource.get("replicas", 1)),
            "nodes_per_replica": integer(resource.get("nodes", 1)),
            "engine_nodes": integer(backend.get('nnodes', resource.get('nodes', 1))),
            "accelerators_per_replica": integer(resource.get("accelerator", 1)),
        }
        expected = {key: getattr(layout, f"{phase}_{key}")
                    for key in ("tp", "pp", "attention_dp", "cp", "replicas")}
        expected["accelerators_per_replica"] = expected["tp"] * expected["pp"]
        expected['nodes_per_replica'] = getattr(layout, f'{phase}_nodes')
        expected['engine_nodes'] = expected['nodes_per_replica']
        if layout.shared_hosts:
            actual['placement'] = Template(group.get('placement_strategy', '')).substitute(os.environ)
            actual['host_selector'] = Template((group.get('label_selector') or {}).get('omni_flow.role', '')).substitute(os.environ)
            expected.update(placement='STRICT_SPREAD', host_selector='in(prefill,decode)')
        result[phase] = {"actual": actual, "expected": expected}
    return result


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
        os.environ.get("OMNI_FLOW_PD_SSH_BINARY", "ssh"),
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
    # Without a CI-owned file, inherit the user's working SSH configuration.
    # Do not silently replace its host identity policy with /dev/null.
    command.extend([remote, script])
    return _run(
        command,
        timeout=timeout,
    )


def _native_transfer_identity() -> str:
    """Identify the actual Rust transfer dependency, not an unused Python package."""
    import hashlib
    path = Path(os.environ["OMNI_FLOW_V2_TRANSFER_LIBRARY"])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions_local() -> dict[str, str]:
    return {name: (_native_transfer_identity() if name == "native-transfer-sha256"
                   else importlib.metadata.version(name)) for name in PACKAGE_NAMES}


def _versions_remote(
    remote: str, python_overlay: str = "", remote_python: str = "python3"
) -> dict[str, str]:
    code = (
        "import sys,json;"
        f"sys.path.insert(0,{str(REPO_ROOT)!r});"
        "from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import _versions_local;"
        "print(json.dumps(_versions_local(),sort_keys=True))"
    )
    library = os.environ["OMNI_FLOW_V2_TRANSFER_LIBRARY"]
    command = (f"PYTHONNOUSERSITE=1 OMNI_FLOW_V2_TRANSFER_LIBRARY={shlex.quote(library)} "
               f"{shlex.quote(remote_python)} -c {shlex.quote(code)}")
    if python_overlay:
        command = f"PYTHONPATH={shlex.quote(python_overlay)}:${{PYTHONPATH:-}} " + command
    return json.loads(_ssh(remote, command))


def _package_versions_compatible(
    local: dict[str, str], remote: dict[str, str]
) -> tuple[bool, dict[str, Any]]:
    """Keep distributed ABI packages exact while allowing redis-py drift.

    Ray, Torch, the native transfer library, PyZMQ and Pydantic participate in the distributed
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


def _contains_python_overlay(paths: list[str], overlay: str) -> bool:
    """Compare canonical path components, not lexical directory prefixes."""
    root = Path(overlay).resolve()
    return any(
        bool(path) and Path(path).resolve().is_relative_to(root)
        for path in paths
    )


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
        completed = worker_subprocess.run(
            [
                worker_sys.executable,
                "-c",
                "import json,os,ctypes,omni_flow.control_flow._native;"
                "transfer=ctypes.CDLL(os.environ['OMNI_FLOW_V2_TRANSFER_LIBRARY']);print(json.dumps({"
                "'gid':os.environ.get('MC_GID_INDEX'),"
                "'ld_preload':os.environ.get('LD_PRELOAD'),"
                "'rust_runtime':omni_flow.control_flow._native.__file__}))",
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
            "native_import": native_import,
            "environment": {
                "LD_PRELOAD": worker_os.environ.get("LD_PRELOAD", ""),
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
    if args.prefill_mc_gid_index is None or args.decode_mc_gid_index is None:
        raise ValueError(
            "GID indices must be discovered by run_pd.sh or supplied explicitly"
        )
    _add(
        checks,
        errors,
        "two_node_topology",
        _valid_two_node_topology(layout),
        {
            "prefill": {
                "replicas": layout.prefill_replicas,
                "tp": layout.prefill_tp,
                "pp": layout.prefill_pp,
                "attention_dp": layout.prefill_attention_dp,
                "cp": layout.prefill_cp,
                "gpus": layout.prefill_gpus,
            },
            "decode": {
                "replicas": layout.decode_replicas,
                "tp": layout.decode_tp,
                "pp": layout.decode_pp,
                "attention_dp": layout.decode_attention_dp,
                "cp": layout.decode_cp,
                "gpus": layout.decode_gpus,
            },
            "total_gpus": layout.prefill_gpus + layout.decode_gpus,
        },
    )
    if getattr(args, "app_config", None):
        try:
            import yaml
            configured = configured_topology(
                layout, yaml.safe_load(Path(args.app_config).read_text()),
                yaml.safe_load(Path(args.resource).read_text()))
            matches = all(row["actual"] == row["expected"] for row in configured.values())
            _add(checks, errors, "configured_topology", matches, configured)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            _add(checks, errors, "configured_topology", False, str(exc))
        if errors:
            return {"success": False, "checks": checks, "errors": errors}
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
        selector = REPO_ROOT / "omni_flow/examples/deepseek_v2_llm_only/ib_device.py"
        if args.prefill_ib == "auto":
            args.prefill_ib = _run([sys.executable, str(selector)]).strip()
        if args.decode_ib == "auto":
            override = os.environ.get("OMNI_FLOW_IB_DEVICE")
            args.decode_ib = _ssh(
                args.remote,
                f"{shlex.quote(args.remote_python)} -c "
                + shlex.quote(selector.read_text())
                + (f" --device {shlex.quote(override)}" if override else ""),
            ).strip()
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
                    bool(child_environment.get("rust_runtime"))
                )
                runtime_ok = runtime_ok and _contains_python_overlay(
                    item.get("sys_path", []), args.python_overlay,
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
    from string import Template
    resource_template = resource_path.read_text()
    resource_text = Template(resource_template).safe_substitute(os.environ)
    mm_group_count = len(re.findall(r"^\s*memory_manager\s*:", resource_text, re.MULTILINE))
    cpu_capacities = _resource_numeric_values(resource_text, "cpu_capacity_gb")
    expected_mm_groups = 2
    template_ok = (
        mm_group_count == expected_mm_groups
        and "offload_metadata_strict:" not in resource_template
        and "disaggregation_gid_index: ${PREFILL_MC_GID_INDEX}" in resource_template
        and "disaggregation_gid_index: ${DECODE_MC_GID_INDEX}" in resource_template
        and cpu_capacities == [args.mr_probe_capacity_gib / (2 if layout.shared_hosts else 1)] * expected_mm_groups
    )
    _add(
        checks, errors, "strict_template_contract", template_ok,
        {
            "memory_manager_group_count": mm_group_count,
            "expected_memory_manager_group_count": expected_mm_groups,
            "resource": str(resource_path),
            "cpu_capacity_gb": cpu_capacities,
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
        "prefill_pp": layout.prefill_pp,
        "prefill_attention_dp": layout.prefill_attention_dp,
        "prefill_cp": layout.prefill_cp,
        "prefill_nodes": layout.prefill_nodes,
        "prefill_gpus": layout.prefill_gpus,
        "decode_replicas": layout.decode_replicas,
        "decode_tp": decode_tp,
        "decode_pp": layout.decode_pp,
        "decode_attention_dp": layout.decode_attention_dp,
        "decode_cp": layout.decode_cp,
        "decode_nodes": layout.decode_nodes,
        "shared_hosts": layout.shared_hosts,
        "decode_gpus": layout.decode_gpus,
        "checks": checks,
        "errors": errors,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remote", default=os.environ.get("REMOTE_SSH", ""),
    )
    parser.add_argument(
        "--topology", default=os.environ.get("OMNI_FLOW_PD_TOPOLOGY", "p1d2"),
        choices=SUPPORTED_TOPOLOGIES,
    )
    parser.add_argument(
        "--ray-head-ip", default=os.environ.get("RAY_HEAD_IP", ""),
    )
    parser.add_argument(
        "--decode-node-ip",
        default=os.environ.get("DECODE_NODE_IP", ""),
    )
    parser.add_argument("--ray-port", type=int, default=int(os.environ.get("RAY_PORT", "6380")))
    parser.add_argument("--redis-port", type=int, default=int(os.environ.get("REDIS_PORT", "6379")))
    parser.add_argument("--entry-port", type=int, default=int(os.environ.get("ENTRY_PORT", "8181")))
    parser.add_argument("--prefill-ib", default=os.environ.get("PREFILL_IB", "auto"))
    parser.add_argument("--decode-ib", default=os.environ.get("DECODE_IB", "auto"))
    parser.add_argument(
        "--prefill-mc-gid-index", type=int,
        default=(
            int(os.environ["PREFILL_MC_GID_INDEX"])
            if os.environ.get("PREFILL_MC_GID_INDEX") else None
        ),
    )
    parser.add_argument(
        "--decode-mc-gid-index", type=int,
        default=(
            int(os.environ["DECODE_MC_GID_INDEX"])
            if os.environ.get("DECODE_MC_GID_INDEX") else None
        ),
    )
    parser.add_argument(
        "--model-root", default=os.environ.get(
            "OMNI_FLOW_MODEL_ROOT",
            "/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/DeepSeek-V2-Lite",
        ),
    )
    parser.add_argument(
        "--resource", default=str(HERE / "resource_pd.yaml"),
    )
    parser.add_argument("--app-config", help="Validate the effective application topology before SSH/MR probes")
    parser.add_argument(
        "--python-overlay",
        default=os.environ.get(
            "OMNI_FLOW_PD_PYTHON_OVERLAY",
            str(REPO_ROOT),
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
    return parser.parse_args(argv)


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
