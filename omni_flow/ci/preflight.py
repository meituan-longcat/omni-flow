"""Read-only local/remote CI preflight checks."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from .manifest import (
    apply_pipeline_overrides,
    load_manifest,
    validate_deployment_environment,
    validate_run_environment,
)
from .planner import build_execution_plan
from .resources import ResourceAllocator, load_resource_inventory
from .executor import BindingExecutor, NodeBinding
from omni_flow.utils.redis_management.owned import FORBIDDEN_REDIS_PORTS, discover_redis_server
from .runner import load_inventory
from .static import repository_submodule_files, repository_submodule_status


def run_preflight(
    config: dict[str, Any],
    *,
    root: Path,
    discovered_models: list[dict[str, Any]] | None = None,
    selected_models: list[dict[str, Any]] | None = None,
    check_model_resources: bool = True,
    defer_judges: bool = False,
    require_model_revision: bool = True,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    required_config = (
        config.get("schema_version") == "1.0"
        and isinstance(config.get("dataset_root"), str)
        and bool(config.get("dataset_root"))
        and isinstance(config.get("asset_manifest"), str)
        and isinstance(config.get("discovery"), dict)
    )
    _record(
        checks, "pipeline_config", "required CI configuration fields", required_config
    )
    dataset_value = config.get("dataset_root")
    dataset_root = (
        Path(dataset_value).expanduser()
        if dataset_value
        else root / ".missing-dataset-root"
    )
    _record(checks, "python", sys.executable, Path(sys.executable).is_file())
    _record(checks, "repository", str(root), (root / ".git").exists())
    for command in config.get("preflight", {}).get("required_commands", []):
        executable = shutil.which(str(command))
        _record(
            checks,
            f"command:{command}",
            executable or "not found on PATH",
            executable is not None,
        )
    submodule_detail, submodules_available = _registered_submodule_check(root)
    _record(
        checks,
        "registered_submodules",
        submodule_detail,
        submodules_available,
    )
    _record(
        checks,
        "dataset_root",
        str(dataset_root),
        dataset_root.is_dir() and os.access(dataset_root, os.R_OK),
    )
    if dataset_root.is_dir():
        usage = shutil.disk_usage(dataset_root)
        minimum = float(config.get("preflight", {}).get("min_dataset_free_gb", 1))
        _record(
            checks,
            "dataset_free_space",
            f"{usage.free / 2**30:.2f} GiB",
            usage.free >= minimum * 2**30,
        )
        inventory = sorted(path.name for path in dataset_root.iterdir())
    else:
        inventory = []
    artifact_root = _root_path(root, config.get("artifact_root", "artifacts/ci"))
    artifact_root.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(artifact_root)
    min_artifact = float(config.get("preflight", {}).get("min_artifact_free_gb", 1))
    _record(
        checks,
        "artifact_free_space",
        f"{usage.free / 2**30:.2f} GiB",
        usage.free >= min_artifact * 2**30,
    )
    shm = Path("/dev/shm")
    shm_usage = shutil.disk_usage(shm)
    min_shm = float(config.get("preflight", {}).get("min_shm_free_gb", 0.1))
    _record(
        checks,
        "shared_memory",
        f"{shm_usage.free / 2**30:.2f} GiB",
        shm_usage.free >= min_shm * 2**30,
    )
    for port in config.get("preflight", {}).get("ports", []):
        available = _port_available("127.0.0.1", int(port))
        _record(
            checks, f"port:{port}", "available" if available else "occupied", available
        )
    asset_manifest = config.get("asset_manifest")
    asset_result = _asset_preflight(
        root / asset_manifest
        if asset_manifest and not Path(asset_manifest).is_absolute()
        else Path(asset_manifest) if asset_manifest else None
    )
    checks.extend(asset_result["checks"])
    # A model-scoped invocation must not be blocked by unrelated registry
    # entries that are still being acquired.  Selected run datasets are
    # verified below from each manifest (including their pinned hashes).
    # Keep the full registry scan as inventory, and retain the historical
    # all-dataset gate only for callers that did not provide a selection.
    benchmark_result = _benchmark_preflight(
        root,
        dataset_root,
        config,
        gate_all=selected_models is None,
    )
    checks.extend(benchmark_result["checks"])

    configured_models = list(discovered_models or [])
    selected_signatures = {
        _model_signature(model)
        for model in (
            selected_models
            if selected_models is not None
            else [model for model in configured_models if model.get("enabled", True)]
        )
    }

    accelerator = _local_accelerator_inventory()
    remote: list[dict[str, Any]] = []
    explicit_bindings = {}
    inventory_path = config.get("inventory")
    if inventory_path:
        inventory_file = _root_path(root, inventory_path)
        try:
            explicit_bindings = load_inventory(inventory_file)
            _record(checks, "inventory", str(inventory_file), True)
        except Exception as error:
            _record(checks, "inventory", str(error), False)

    resource_inventory = None
    resource_path = config.get("resource_inventory")
    if resource_path:
        resource_file = _root_path(root, resource_path)
        try:
            resource_inventory = load_resource_inventory(resource_file)
            _record(checks, "resource_inventory", str(resource_file), True)
        except Exception as error:
            _record(checks, "resource_inventory", str(error), False)

    remote_bindings = dict(explicit_bindings)
    if resource_inventory is not None:
        for machine in resource_inventory.machines:
            if not machine.enabled:
                continue
            binding = _machine_binding(machine)
            remote_bindings.setdefault(f"machine:{machine.id}", binding)
    seen_targets: set[str] = set()
    ssh_status: dict[str, bool] = {}
    for node_id, binding in remote_bindings.items():
        if binding.resolved_transport == "local":
            continue
        unresolved = _binding_configuration_error(binding)
        if unresolved:
            _record(checks, f"ssh:{node_id}", unresolved, False)
            remote.append(
                {
                    "node": node_id,
                    "target": binding.ssh_target,
                    "passed": False,
                    "stdout": "",
                    "stderr": unresolved,
                }
            )
            ssh_status[binding.ssh_target] = False
            continue
        if binding.ssh_target in seen_targets:
            continue
        seen_targets.add(binding.ssh_target)
        result = _ssh_probe(binding)
        passed = result.returncode == 0
        ssh_status[binding.ssh_target] = passed
        _record(
            checks,
            f"ssh:{node_id}",
            result.stdout.strip() or result.stderr.strip(),
            passed,
        )
        remote.append(
            {
                "node": node_id,
                "target": binding.ssh_target,
                "passed": passed,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        )

    model_result = _model_preflight(
        root,
        configured_models,
        selected_signatures,
        explicit_bindings,
        resource_inventory,
        ssh_status,
        accelerator,
        checks,
        config.get("preflight", {}),
        check_model_resources=check_model_resources,
        defer_judges=defer_judges,
        require_model_revision=require_model_revision,
    )
    return {
        "schema_version": "1.0",
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
        "dataset_inventory": inventory,
        "benchmark_datasets": benchmark_result["report"],
        "assets": asset_result,
        "remote": remote,
        "accelerator": accelerator,
        "models": model_result,
        "machine_fingerprint": _hash(
            {
                "hostname": socket.gethostname(),
                "python": sys.version,
                "accelerator": _accelerator_identity(accelerator),
                "remote": [
                    {"node": item["node"], "target": item["target"]} for item in remote
                ],
            }
        ),
    }


def _asset_preflight(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"manifest": None, "checks": []}
    checks = []
    if not path.is_file():
        _record(checks, "asset_manifest", str(path), False)
        return {"manifest": str(path), "checks": checks}
    value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    records = value.get("assets", value)
    if isinstance(records, dict):
        records = [{"id": key, **item} for key, item in records.items()]
    for item in records if isinstance(records, list) else []:
        source = item.get("path") or item.get("uri")
        if not source:
            generated = item.get("generated")
            if isinstance(generated, dict) and generated.get("script"):
                script = path.parent / generated["script"]
                passed = script.is_file()
                expected = generated.get("script_sha256")
                if passed and expected:
                    passed = _file_hash(script) == expected
                _record(
                    checks,
                    f"asset:{item.get('id', 'unknown')}",
                    f"generated by {script}",
                    passed,
                )
                continue
            _record(checks, f"asset:{item.get('id', 'unknown')}", "missing path", False)
            continue
        asset = Path(source)
        if not asset.is_absolute():
            asset = path.parent / asset
        passed = asset.is_file()
        expected = item.get("sha256")
        if passed and expected:
            passed = _file_hash(asset) == expected
        _record(checks, f"asset:{item.get('id', asset.name)}", str(asset), passed)
    return {"manifest": str(path), "checks": checks, "count": len(checks)}


def _local_accelerator_inventory() -> dict[str, Any]:
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0:
            devices = []
            for line in result.stdout.splitlines():
                fields = [item.strip() for item in line.split(",")]
                if len(fields) == 6:
                    devices.append(
                        {
                            "index": fields[0],
                            "name": fields[1],
                            "memory_total_mb": fields[2],
                            "memory_free_mb": fields[3],
                            "utilization_percent": fields[4],
                            "driver_version": fields[5],
                        }
                    )
            return {"platform": "gpu", "devices": devices}
    if shutil.which("npu-smi"):
        result = subprocess.run(
            ["npu-smi", "info"], capture_output=True, text=True, timeout=15, check=False
        )
        return {
            "platform": "npu",
            "returncode": result.returncode,
            "output": result.stdout[-20000:],
        }
    return {"platform": "cpu", "devices": []}


def _accelerator_identity(accelerator: dict[str, Any]) -> dict[str, Any]:
    if accelerator.get("platform") != "gpu":
        return accelerator
    return {
        "platform": "gpu",
        "devices": [
            {
                key: value
                for key, value in device.items()
                if key not in {"memory_free_mb", "utilization_percent"}
            }
            for device in accelerator.get("devices", [])
        ],
    }


def _benchmark_preflight(
    root: Path,
    data_root: Path,
    config: dict[str, Any],
    *,
    gate_all: bool = True,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    try:
        from omni_flow.ci.benchmark.dataset_manager import load_registry
        from omni_flow.ci.benchmark.inventory import (
            load_manifest as load_dataset_manifest,
            scan_datasets,
        )

        benchmark_root = root / "omni_flow/ci/benchmark"
        if not (benchmark_root / "sources.yaml").exists():
            benchmark_root = root / "omni_flow/ci/benchmark"
        manifest = load_dataset_manifest(benchmark_root / "datasets.yaml")
        sources = load_registry(benchmark_root / "sources.yaml")
        require_receipt = bool(
            config.get("preflight", {}).get("require_dataset_receipts", False)
        )
        report = scan_datasets(
            data_root,
            manifest,
            sources,
            require_source_receipt=require_receipt,
        )
        _record(
            checks,
            "benchmark_datasets",
            (
                f"gate_all={gate_all} missing={report['missing']} "
                f"unreceipted={report['unreceipted_sources']}"
            ),
            report["all_available"] if gate_all else True,
        )
        return {"checks": checks, "report": report}
    except Exception as error:
        _record(checks, "benchmark_datasets", str(error), False)
        return {
            "checks": checks,
            "report": {"all_available": False, "error": str(error)},
        }


def _model_signature(model: dict[str, Any]) -> str:
    value = {
        key: model.get(key)
        for key in (
            "name",
            "manifest",
            "level",
            "variant",
            "trigger",
            "suites",
            "model_revision",
            "model_ready_checks",
        )
    }
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _model_preflight(
    root: Path,
    models: list[dict[str, Any]],
    selected_signatures: set[str],
    explicit_bindings: dict[str, NodeBinding],
    resource_inventory,
    ssh_status: dict[str, bool],
    accelerator: dict[str, Any],
    checks: list[dict[str, Any]],
    policy: dict[str, Any],
    *,
    check_model_resources: bool,
    defer_judges: bool = False,
    require_model_revision: bool = True,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    # Discovery emits one selected stage per suite, so many stages from the
    # same manifest reference the same immutable dataset.  Hash each distinct
    # dataset identity once per preflight and replay the result into every
    # stage-specific check.  Both success and failure are cached: the latter
    # preserves the strict gate without repeatedly hashing a broken payload.
    dataset_identity_cache: dict[str, tuple[bool, str]] = {}
    native_cache: dict[str, tuple[bool, str]] = {}
    verify_content_hashes = bool(policy.get("verify_content_hashes", True))
    for index, model in enumerate(models):
        name = str(model.get("name") or f"model-{index}")
        signature = _model_signature(model)
        selected = signature in selected_signatures
        stage_id = str(
            model.get("stage_id") or f"{name}.{model.get('level', 'unknown')}"
        )
        report: dict[str, Any] = {
            "name": name,
            "stage_id": stage_id,
            "suite": model.get("suite") or (model.get("suites") or [None])[0],
            "selected": selected,
        }
        try:
            manifest_path = _root_path(root, model["manifest"])
            manifest = apply_pipeline_overrides(load_manifest(manifest_path), model)
            plan = build_execution_plan(
                manifest,
                model["level"],
                trigger=model.get("trigger"),
                variant=model.get("variant"),
                suite_ids=model.get("suites"),
            )
            missing_capability_files = []
            for capability in manifest.platforms.values():
                for value in (capability.config, capability.resource):
                    if value and not _root_path(root, value).is_file():
                        missing_capability_files.append(value)
            if missing_capability_files:
                raise FileNotFoundError(
                    f"platform config/resource files are missing: {missing_capability_files}"
                )
            if selected:
                for suite in plan.suites:
                    validate_deployment_environment(suite.deployment)
                    if check_model_resources:
                        _native_deployment_preflight(
                            root, manifest, suite, explicit_bindings,
                            resource_inventory, checks, stage_id, native_cache,
                            ssh_status=ssh_status,
                        )
                    for run in suite.suite.runs:
                        validate_run_environment(run)
                    missing_identity = [
                        value
                        for value in suite.deployment.identity_files
                        if not _root_path(root, value).is_file()
                    ]
                    if missing_identity:
                        raise FileNotFoundError(
                            "deployment baseline identity files are missing: "
                            f"{missing_identity}"
                        )
                if require_model_revision and (
                    not manifest.runtime.model_revision
                    or manifest.runtime.model_revision in {"unknown", "unconfigured"}
                    or "${" in manifest.runtime.model_revision
                ):
                    raise ValueError(
                        "selected model requires an exact model_revision for baseline identity"
                    )
                missing_models = [
                    value
                    for value in manifest.runtime.model_ready_checks
                    if not Path(value).is_file()
                ]
                if missing_models:
                    raise FileNotFoundError(
                        f"model readiness files are missing: {missing_models}"
                    )
                selected_datasets = {
                    run.dataset
                    for suite in plan.suites
                    for run in suite.run_instances
                    if run.dataset
                }
                for dataset_name in sorted(selected_datasets):
                    dataset = manifest.datasets[dataset_name]
                    dataset_identity_key = json.dumps(
                        {
                            "dataset": dataset.model_dump(mode="json"),
                            "verify_content_hashes": verify_content_hashes,
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    if dataset_identity_key not in dataset_identity_cache:
                        dataset_identity_cache[dataset_identity_key] = (
                            _dataset_identity_available(
                                dataset,
                                verify_content_hashes=verify_content_hashes,
                            )
                        )
                    passed, detail = dataset_identity_cache[dataset_identity_key]
                    _record(
                        checks,
                        f"dataset_identity:{stage_id}:{dataset_name}",
                        detail,
                        passed,
                    )
                    if not passed:
                        raise RuntimeError(detail)
                report["judge_checks"] = _blocking_judge_preflight(
                    plan, stage_id, checks, defer_judges=defer_judges
                )
            report["suite_count"] = len(plan.suites)
            report["manifest"] = str(manifest_path)
            managed_suites = [
                suite.suite.id
                for suite in plan.suites
                if suite.deployment.uses_managed_redis()
            ]
            redis_server = discover_redis_server() if managed_suites else None
            report["managed_redis"] = {
                "enabled": bool(managed_suites),
                "suites": managed_suites,
                "host": "127.0.0.1" if managed_suites else None,
                "port": None,
                "port_policy": "dynamic_at_runtime" if managed_suites else None,
                "forbidden_ports": sorted(FORBIDDEN_REDIS_PORTS),
                "executable": redis_server,
            }
            local_suites = [
                suite.suite.id
                for suite in plan.suites
                if suite.deployment.strategy == "local"
            ]
            report["owned_shm"] = {
                "enabled": bool(local_suites),
                "suites": local_suites,
                "path": None,
                "path_policy": "run_id_scoped_at_runtime" if local_suites else None,
                "parent": "/dev/shm" if os.access("/dev/shm", os.W_OK) else "/tmp",
            }
            if selected and managed_suites:
                _record(
                    checks,
                    f"managed_redis:{stage_id}",
                    redis_server or "redis-server was not found",
                    bool(redis_server),
                )
                if not redis_server:
                    raise FileNotFoundError(
                        "local managed Redis could not find redis-server"
                    )
            report["resource_checks"] = []
            if selected and check_model_resources:
                for suite in plan.suites:
                    nodes = list(suite.deployment.nodes)
                    if suite.deployment.strategy == "local":
                        required_shm_gb = sum(
                            float(node.resources.shared_memory_gb)
                            for node in nodes
                            if node.resources is not None
                        )
                        if required_shm_gb > 0:
                            passed, detail = _local_shared_memory_available(
                                required_shm_gb, policy
                            )
                            report["resource_checks"].append(
                                {
                                    "suite": suite.suite.id,
                                    "node": "shared_memory",
                                    "passed": passed,
                                    "detail": detail,
                                }
                            )
                            if not passed:
                                raise RuntimeError(detail)
                    if resource_inventory is not None:
                        allocations = ResourceAllocator(resource_inventory).allocate(
                            nodes,
                            transport=(
                                "local"
                                if suite.deployment.strategy == "local"
                                else None
                            ),
                        )
                        for allocation in allocations:
                            allocated_node = next(
                                node for node in nodes if node.id == allocation.node_id
                            )
                            requirement = allocated_node.resources
                            allocation_binding = allocation.to_binding()
                            if (
                                allocation_binding.resolved_transport != "local"
                                and not ssh_status.get(
                                    allocation_binding.ssh_target, False
                                )
                            ):
                                raise RuntimeError(
                                    "remote allocation is unavailable because SSH/auth "
                                    f"preflight failed: {allocation_binding.ssh_target}"
                                )
                            passed, detail = _allocation_available(
                                allocation, requirement, accelerator, policy
                            )
                            report["resource_checks"].append(
                                {
                                    "suite": suite.suite.id,
                                    "node": allocation.node_id,
                                    "machine": allocation.machine_id,
                                    "passed": passed,
                                    "detail": detail,
                                }
                            )
                            if not passed:
                                raise RuntimeError(detail)
                            if allocated_node.service_ports:
                                ports_passed, ports_detail = (
                                    _allocation_ports_available(
                                        allocation, allocated_node.service_ports
                                    )
                                )
                                report["resource_checks"].append(
                                    {
                                        "suite": suite.suite.id,
                                        "node": allocation.node_id,
                                        "machine": allocation.machine_id,
                                        "passed": ports_passed,
                                        "detail": ports_detail,
                                    }
                                )
                                if not ports_passed:
                                    raise RuntimeError(ports_detail)
                    else:
                        missing = [
                            node.id
                            for node in nodes
                            if node.id not in explicit_bindings
                        ]
                        if missing:
                            raise ValueError(
                                "selected model stages require resource_inventory or explicit "
                                f"bindings for every node; missing={missing}"
                            )
                        for node in nodes:
                            passed, detail = _binding_satisfies(
                                explicit_bindings[node.id], node.resources
                            )
                            report["resource_checks"].append(
                                {
                                    "suite": suite.suite.id,
                                    "node": node.id,
                                    "passed": passed,
                                    "detail": detail,
                                }
                            )
                            if not passed:
                                raise RuntimeError(detail)
                    if suite.deployment.strategy == "local":
                        service_ports = {
                            port for node in nodes for port in node.service_ports
                        }
                        if manifest.endpoint:
                            parsed = urlsplit(manifest.endpoint.url)
                            if (
                                parsed.hostname in {"127.0.0.1", "localhost", "::1"}
                                and parsed.port
                            ):
                                service_ports.add(parsed.port)
                        occupied = [
                            port
                            for port in sorted(service_ports)
                            if not _port_available("127.0.0.1", port)
                        ]
                        if occupied:
                            raise RuntimeError(
                                f"declared service ports are already occupied: {occupied}"
                            )
            _record(checks, f"model_stage:{stage_id}", str(manifest_path), True)
            report["passed"] = True
        except Exception as error:
            _record(checks, f"model_stage:{stage_id}", str(error), False)
            report.update({"passed": False, "error": str(error)})
        reports.append(report)
    return reports


def _native_deployment_preflight(
    root, manifest, suite, explicit_bindings, resource_inventory,
    checks, stage_id, cache, *, ssh_status=None,
):
    """Probe selected resource profiles on their deployment hosts, before models.

    Source the same generic environment as launchers, using a fresh interpreter
    rather than CI's sys.path (which Ray workers do not inherit).
    """
    resources = sorted({
        capability.resource for capability in manifest.platforms.values()
        if capability.status == "supported" and capability.resource
        and suite.suite.deployment in capability.deployments
    })
    if not resources:
        return
    nodes = list(suite.deployment.nodes)
    bindings = dict(explicit_bindings)
    if resource_inventory is not None:
        bindings.update({
            allocation.node_id: allocation.to_binding()
            for allocation in ResourceAllocator(resource_inventory).allocate(
                nodes, transport="local" if suite.deployment.strategy == "local" else None,
            )
        })
    for node in nodes:
        requirement = getattr(node, "resources", None)
        if requirement is not None:
            capability = manifest.platforms.get(requirement.accelerator_type)
            node_resources = (
                [capability.resource] if capability is not None
                and capability.status == "supported"
                and capability.resource
                and suite.suite.deployment in capability.deployments else []
            )
        elif len(resources) > 1:
            raise ValueError(f"native preflight requires a platform resource association for node {node.id}")
        else:
            node_resources = resources
        if not node_resources:
            continue
        # Resource-only nodes still host workers launched by an orchestrator;
        # their native dependencies must pass before that lifecycle starts.
        native_env = {
            name: os.environ[name] for name in (
                "OMNI_FLOW_DATA_FLOW_VERSION", "OMNI_FLOW_V2_DAEMON",
                "OMNI_FLOW_V2_NATIVE_PYTHONPATH", "OMNI_FLOW_V2_TRANSFER_LIBRARY",
                "LD_LIBRARY_PATH", "OMNI_FLOW_PYTHON_BIN", "PYTHONNOUSERSITE",
            ) if name in os.environ
        }
        native_env.update(node.env)
        binding = bindings.get(node.id)
        if binding is None:
            if suite.deployment.strategy != "local":
                raise ValueError(f"native preflight requires a binding for remote node {node.id}")
            binding = NodeBinding(id=node.id, workdir=str(root))
        if (binding.resolved_transport != "local" and ssh_status is not None
                and ssh_status.get(binding.ssh_target) is False):
            raise RuntimeError(f"native preflight cannot probe failed SSH target {binding.ssh_target}")
        for resource in node_resources:
            key = repr((binding, native_env, node.working_directory, resource))
            if key not in cache:
                command = (
                    "source omni_flow/deploy/create_env.sh && "
                    '"$PYTHON" -m omni_flow.deploy.native_preflight '
                    + shlex.quote(resource)
                )
                result = BindingExecutor().run(
                    command, node=binding, env=native_env,
                    cwd=node.working_directory or binding.workdir or str(root),
                    timeout_s=60,
                )
                cache[key] = (
                    result.succeeded,
                    (result.stdout + "\n" + result.stderr).strip(),
                )
            passed, detail = cache[key]
            _record(checks, f"native_data_flow:{stage_id}:{node.id}:{resource}", detail, passed)
            if not passed:
                raise RuntimeError(f"Data Flow native preflight failed on {node.id}: {detail}")


def _blocking_judge_preflight(
    plan,
    stage_id: str,
    checks: list[dict[str, Any]],
    *,
    defer_judges: bool = False,
):
    """Validate external accuracy judges before the target model is started.

    Judges are deliberately not auto-started by a model manifest: they may be
    shared services on another accelerator.  A blocking judge therefore needs
    an immutable declared revision and a reachable TCP endpoint.  Report-only
    judges remain visible in the model report but do not block the stage.
    """
    reports: list[dict[str, Any]] = []
    failures: list[str] = []
    seen: set[tuple[str, str, str | None]] = set()
    suites = plan.suites if hasattr(plan, "suites") else (plan,)
    for suite in suites:
        for run in suite.run_instances:
            for spec in run.assertions.evaluators:
                if spec.kind not in {
                    "vision_judge",
                    "asr_judge",
                    "vision_pairwise_judge",
                    "asr_pairwise_judge",
                }:
                    continue
                signature = (spec.id, spec.kind, spec.endpoint)
                if signature in seen:
                    continue
                seen.add(signature)
                report = {
                    "id": spec.id,
                    "kind": spec.kind,
                    "blocking": spec.blocking,
                    "model": spec.model,
                    "model_revision": spec.model_revision,
                    "endpoint": spec.endpoint,
                    "passed": True,
                }
                if not spec.blocking:
                    report["status"] = "report_only"
                    reports.append(report)
                    continue

                revision_ok = defer_judges or bool(
                    spec.model_revision
                    and spec.model_revision not in {"unknown", "unconfigured"}
                    and "${" not in spec.model_revision
                )
                _record(
                    checks,
                    f"judge_revision:{stage_id}:{spec.id}",
                    (
                        "deferred candidate phase; identity checked when judge runs"
                        if defer_judges
                        else str(spec.model_revision or "missing")
                    ),
                    revision_ok,
                )
                endpoint_ok, endpoint_detail = (
                    (True, "deferred candidate phase; endpoint checked in judge phase")
                    if defer_judges
                    else _judge_endpoint_available(spec.endpoint)
                )
                _record(
                    checks,
                    f"judge_endpoint:{stage_id}:{spec.id}",
                    endpoint_detail,
                    endpoint_ok,
                )
                report.update(
                    {
                        "passed": revision_ok and endpoint_ok,
                        "status": "deferred" if defer_judges else "ready",
                        "endpoint_detail": endpoint_detail,
                    }
                )
                if not revision_ok:
                    failures.append(
                        f"blocking judge {spec.id!r} requires an exact model_revision"
                    )
                if not endpoint_ok:
                    failures.append(
                        f"blocking judge {spec.id!r} is unavailable: {endpoint_detail}"
                    )
                reports.append(report)
    if failures:
        raise RuntimeError("; ".join(failures))
    return reports


def _judge_endpoint_available(endpoint: str | None) -> tuple[bool, str]:
    if not endpoint or "${" in endpoint:
        return False, f"judge endpoint is missing or unresolved: {endpoint!r}"
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False, f"judge endpoint is not an HTTP(S) URL: {endpoint!r}"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((parsed.hostname, port), timeout=2):
            pass
    except OSError as error:
        return False, f"{parsed.hostname}:{port} is unreachable ({error})"
    return True, f"{parsed.hostname}:{port} is reachable"


def _binding_satisfies(binding: NodeBinding, requirement) -> tuple[bool, str]:
    if requirement is None or requirement.accelerator_type == "cpu":
        return True, "CPU binding declared"
    attributes = binding.attributes
    kind = str(attributes.get("accelerator_type", "")).lower()
    try:
        count = int(attributes.get("accelerator_count", 0))
    except (TypeError, ValueError):
        count = 0
    device_ids = [
        item for item in str(attributes.get("device_ids", "")).split(",") if item
    ]
    passed = (
        kind == requirement.accelerator_type
        and count >= requirement.accelerator_count
        and len(device_ids) >= requirement.accelerator_count
    )
    return passed, (
        f"binding {binding.id}: required {requirement.accelerator_count} "
        f"{requirement.accelerator_type}, declared kind={kind or 'missing'} "
        f"count={count} device_ids={device_ids}"
    )


def _local_shared_memory_available(
    required_gb: float, policy: dict[str, Any]
) -> tuple[bool, str]:
    """Check volatile /dev/shm headroom for one selected local deployment."""
    reserve_gb = max(
        float(policy.get("shared_memory_reserve_gb", 1.0)),
        float(policy.get("min_shm_free_gb", 0.0)),
    )
    usage = shutil.disk_usage("/dev/shm")
    free_gb = usage.free / 2**30
    needed_gb = float(required_gb) + reserve_gb
    passed = free_gb >= needed_gb
    detail = (
        f"/dev/shm free={free_gb:.2f}GiB, deployment={required_gb:.2f}GiB, "
        f"reserve={reserve_gb:.2f}GiB, required_total={needed_gb:.2f}GiB"
    )
    return passed, detail


def _dataset_identity_available(
    spec, *, verify_content_hashes: bool = True
) -> tuple[bool, str]:
    """Validate a selected command-backed dataset against its declared digest."""
    if "${" in spec.uri:
        return False, f"dataset URI is unresolved: {spec.uri}"
    path = Path(spec.uri)
    if spec.receipt:
        if not path.is_dir():
            return False, f"dataset directory does not exist: {path}"
        receipt_path = path / spec.receipt
        if not receipt_path.is_file():
            return False, f"dataset receipt does not exist: {receipt_path}"
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            return False, f"dataset receipt is unreadable: {receipt_path}: {error}"
        if receipt.get("contract_version") != 2:
            return False, f"dataset receipt must use contract_version 2: {receipt_path}"
        observed_revision = receipt.get("source_revision")
        if spec.revision and observed_revision != spec.revision:
            return False, (
                "dataset receipt revision mismatch: "
                f"expected={spec.revision} actual={observed_revision}"
            )
        content = receipt.get("content")
        files = content.get("files") if isinstance(content, dict) else None
        if not isinstance(files, list) or not files:
            return False, f"dataset receipt has no content files: {receipt_path}"
        failures: list[str] = []
        verified = 0
        seen: set[str] = set()
        for record in files:
            if not isinstance(record, dict):
                failures.append("receipt content entry is not an object")
                continue
            relative = record.get("path")
            expected = record.get("sha256")
            if not isinstance(relative, str) or not relative:
                failures.append("receipt content entry has no path")
                continue
            relative_path = Path(relative)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                failures.append(f"unsafe receipt content path: {relative!r}")
                continue
            if relative in seen:
                failures.append(f"duplicate receipt content path: {relative}")
                continue
            seen.add(relative)
            source = path / relative_path
            if not source.is_file():
                failures.append(f"missing receipt content file: {relative}")
                continue
            if not isinstance(expected, str) or not re.fullmatch(
                r"[0-9a-fA-F]{64}", expected
            ):
                failures.append(f"invalid receipt SHA-256 for {relative}: {expected}")
                continue
            if verify_content_hashes:
                actual = _file_hash(source)
                if actual.lower() != expected.lower():
                    failures.append(
                        f"digest mismatch for {relative}: expected={expected.lower()} "
                        f"actual={actual.lower()}"
                    )
                    continue
            expected_bytes = record.get("bytes")
            if (
                not isinstance(expected_bytes, int)
                or isinstance(expected_bytes, bool)
                or expected_bytes < 0
                or source.stat().st_size != expected_bytes
            ):
                failures.append(f"byte-size mismatch for {relative}")
                continue
            verified += 1
        declared_count = content.get("file_count") if isinstance(content, dict) else None
        if declared_count != len(files):
            failures.append(
                f"receipt file_count mismatch: declared={declared_count} actual={len(files)}"
            )
        return not failures, (
            "; ".join(failures)
            if failures
            else (
                f"dataset receipt verified {verified} content files: {receipt_path}"
                if verify_content_hashes
                else (
                    f"dataset receipt metadata verified {verified} content files "
                    f"(content hash skipped): {receipt_path}"
                )
            )
        )
    if spec.content_files:
        if not path.is_dir():
            return False, f"dataset directory does not exist: {path}"
        failures = []
        for relative, configured_digest in sorted(spec.content_files.items()):
            relative_path = Path(relative)
            if relative_path.is_absolute() or ".." in relative_path.parts:
                failures.append(f"unsafe content file path: {relative!r}")
                continue
            source = path / relative_path
            if not source.is_file():
                failures.append(f"missing content file: {relative}")
                continue
            expected = str(configured_digest)
            if expected.startswith("sha256:"):
                expected = expected.split(":", 1)[1]
            if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                failures.append(f"invalid SHA-256 for {relative}: {configured_digest}")
                continue
            if verify_content_hashes:
                actual = _file_hash(source)
                if actual.lower() != expected.lower():
                    failures.append(
                        f"digest mismatch for {relative}: expected={expected.lower()} "
                        f"actual={actual.lower()}"
                    )
        return not failures, (
            "; ".join(failures)
            if failures
            else (
                f"dataset directory has {len(spec.content_files)} verified content files: {path}"
                if verify_content_hashes
                else (
                    f"dataset directory has {len(spec.content_files)} declared content files "
                    f"(content hash skipped): {path}"
                )
            )
        )
    if not path.is_file():
        return False, f"dataset file does not exist: {path}"
    if not spec.checksum:
        return True, f"dataset file is readable (no checksum declared): {path}"
    expected = str(spec.checksum)
    if expected.startswith("sha256:"):
        expected = expected.split(":", 1)[1]
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        return False, f"dataset checksum is not a SHA-256 digest: {spec.checksum}"
    if not verify_content_hashes:
        return True, f"dataset file exists (content hash skipped): {path}"
    actual = _file_hash(path)
    passed = actual.lower() == expected.lower()
    return passed, (
        f"dataset sha256 expected={expected.lower()} actual={actual.lower()} path={path}"
    )


def _allocation_available(allocation, requirement, accelerator, policy):
    binding = allocation.to_binding()
    unresolved_labels = sorted(
        key for key, value in (allocation.labels or {}).items() if "${" in str(value)
    )
    if unresolved_labels:
        return (
            False,
            "machine labels contain unresolved environment values: "
            + ", ".join(unresolved_labels),
        )
    if not allocation.workdir or "${" in allocation.workdir:
        return False, f"machine workdir is unresolved: {allocation.workdir!r}"
    if binding.resolved_transport == "local" and not Path(allocation.workdir).is_dir():
        return False, f"local machine workdir does not exist: {allocation.workdir}"
    if binding.resolved_transport != "local":
        return True, "remote static allocation declared; see separate SSH/port checks"
    if allocation.accelerator_type == "npu":
        passed = accelerator.get("platform") == "npu"
        return passed, (
            "local NPU detected" if passed else "local NPU inventory is unavailable"
        )
    if allocation.accelerator_type != "gpu":
        return True, "CPU allocation"
    if accelerator.get("platform") != "gpu":
        return False, "local GPU inventory is unavailable"
    devices = {str(item["index"]): item for item in accelerator.get("devices", [])}
    minimum_gb = max(
        float(policy.get("min_free_gpu_memory_gb", 0)),
        float(requirement.memory_gb_per_accelerator or 0) if requirement else 0.0,
    )
    maximum_util = float(policy.get("max_gpu_utilization_percent", 100))
    failures = []
    for device_id in allocation.device_ids:
        device = devices.get(str(device_id))
        if not device:
            failures.append(f"GPU {device_id} not found")
            continue
        free_gb = float(device["memory_free_mb"]) / 1024
        utilization = float(device.get("utilization_percent", 0))
        if free_gb < minimum_gb:
            failures.append(
                f"GPU {device_id} free={free_gb:.1f}GiB < required={minimum_gb:.1f}GiB"
            )
        if utilization > maximum_util:
            failures.append(
                f"GPU {device_id} utilization={utilization:.1f}% > allowed={maximum_util:.1f}%"
            )
    return not failures, (
        "; ".join(failures)
        if failures
        else (
            f"local GPUs {list(allocation.device_ids)} satisfy free-memory/utilization policy"
        )
    )


def _machine_binding(machine) -> NodeBinding:
    attributes = {
        "machine_id": machine.id,
        "ssh_user": machine.ssh_user or "",
        "ssh_port": str(machine.ssh_port or ""),
        "ssh_options": machine.ssh_options or "",
    }
    for key, value in machine.labels.items():
        attributes.setdefault(key, value)
    if machine.accelerator:
        attributes.update(
            {
                "accelerator_type": machine.accelerator.type,
                "accelerator_model": machine.accelerator.model,
                "accelerator_count": str(machine.accelerator.count),
                "device_ids": ",".join(
                    machine.accelerator.device_ids
                    or [str(index) for index in range(machine.accelerator.count)]
                ),
            }
        )
    return NodeBinding(
        machine.id, machine.host, machine.workdir, attributes, machine.transport
    )


def _binding_configuration_error(binding: NodeBinding) -> str | None:
    values = {
        "host": binding.host,
        "workdir": binding.workdir or "",
        **{str(key): str(value) for key, value in binding.attributes.items()},
    }
    unresolved = sorted(key for key, value in values.items() if "${" in value)
    if unresolved:
        return "remote binding contains unresolved environment values: " + ", ".join(
            unresolved
        )
    if not binding.host.strip():
        return "remote binding host is empty"
    return None


def _ssh_probe(binding: NodeBinding):
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ConnectionAttempts=1",
    ]
    if binding.attributes.get("ssh_port"):
        command.extend(["-p", str(binding.attributes["ssh_port"])])
    if binding.attributes.get("ssh_options"):
        command.extend(shlex.split(str(binding.attributes["ssh_options"])))
    command.extend(
        [
            binding.ssh_target,
            "set -e; hostname; "
            + (
                f"test -d {shlex.quote(binding.workdir)}; "
                f"test -r {shlex.quote(binding.workdir)}; "
                if binding.workdir
                else ""
            )
            + "df -Pk /tmp | tail -1; "
            "if command -v nvidia-smi >/dev/null 2>&1; then "
            "nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu "
            "--format=csv,noheader,nounits; "
            "elif command -v npu-smi >/dev/null 2>&1; then npu-smi info; fi",
        ]
    )
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=20, check=False
        )
    except subprocess.TimeoutExpired as error:
        stdout = (
            error.stdout.decode(errors="replace")
            if isinstance(error.stdout, bytes)
            else (error.stdout or "")
        )
        stderr = (
            error.stderr.decode(errors="replace")
            if isinstance(error.stderr, bytes)
            else (error.stderr or "")
        )
        detail = f"SSH preflight timed out after {error.timeout} seconds"
        return subprocess.CompletedProcess(
            command,
            124,
            stdout=stdout,
            stderr=f"{stderr}\n{detail}".strip(),
        )
    except OSError as error:
        return subprocess.CompletedProcess(
            command,
            127,
            stdout="",
            stderr=f"could not execute SSH preflight: {error}",
        )


def _allocation_ports_available(allocation, ports: list[int]) -> tuple[bool, str]:
    binding = allocation.to_binding()
    if binding.resolved_transport == "local":
        occupied = [port for port in ports if not _port_available("127.0.0.1", port)]
        return (
            not occupied,
            (
                f"local ports are available: {ports}"
                if not occupied
                else f"local service ports are occupied: {occupied}"
            ),
        )
    code = (
        "import socket,sys; bad=[]; "
        "ports=[int(v) for v in sys.argv[1:]]; "
        "\nfor port in ports:\n"
        " s=socket.socket();\n"
        " s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        " try: s.bind(('0.0.0.0', port))\n"
        " except OSError: bad.append(port)\n"
        " finally: s.close()\n"
        "print(','.join(map(str,bad))); sys.exit(bool(bad))"
    )
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ConnectionAttempts=1",
    ]
    if binding.attributes.get("ssh_port"):
        command.extend(["-p", str(binding.attributes["ssh_port"])])
    if binding.attributes.get("ssh_options"):
        command.extend(shlex.split(str(binding.attributes["ssh_options"])))
    command.extend(
        [
            binding.ssh_target,
            "python3 -c " + shlex.quote(code) + " " + " ".join(map(str, ports)),
        ]
    )
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=20, check=False
    )
    occupied = result.stdout.strip()
    return (
        result.returncode == 0,
        (
            f"remote ports are available: {ports}"
            if result.returncode == 0
            else f"remote service-port probe failed/occupied={occupied or 'unknown'}: "
            f"{result.stderr.strip()}"
        ),
    )


def _port_available(host: str, port: int) -> bool:
    with socket.socket() as stream:
        stream.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            stream.bind((host, port))
            return True
        except OSError:
            return False


def _registered_submodule_check(root: Path) -> tuple[str, bool]:
    """Require submodule sources, but do not gate on their recorded commit.

    CI runs the checked-out worktree.  A locally advanced submodule is a valid
    implementation under test, so its Git identity is diagnostic information
    rather than a preflight failure.  An uninitialized submodule remains
    blocking because its production sources are unavailable.
    """

    try:
        submodules = repository_submodule_status(root)
        uninitialized = [item for item in submodules if not item["initialized"]]
        if uninitialized:
            detail = "; ".join(
                f"{item['path']}: uninitialized"
                for item in uninitialized
            )
            return (
                "registered submodule source unavailable: "
                + detail
                + "; run 'git submodule update --init --recursive'",
                False,
            )

        submodule_files = repository_submodule_files(root)
        identity_drift = [
            item for item in submodules if not item["matches_gitlink"]
        ]
        drift_detail = "; ".join(
            (
                f"{item['path']}: recorded={item['index_sha'] or item['head_sha']} "
                f"actual={item['actual_sha']}"
            )
            for item in identity_drift
        )
        detail = (
            f"count={len(submodules)} initialized source files={len(submodule_files)}"
        )
        if drift_detail:
            detail += f"; identity drift allowed ({drift_detail})"
        return detail, True
    except Exception as error:
        return str(error), False


def _record(checks, name, detail, passed):
    checks.append({"name": name, "detail": str(detail), "passed": bool(passed)})


def _root_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
