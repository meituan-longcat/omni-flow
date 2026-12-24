from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from omni_flow.ci.context import RunContext
from omni_flow.ci.manifest import (
    DatasetSpec,
    Manifest,
    NodeSpec,
    ResourceRequirement,
    load_manifest,
)
from omni_flow.ci import preflight as preflight_module
from omni_flow.ci.baseline import baseline_key
from omni_flow.ci.executor import NodeBinding
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.resources import (
    ResourceAllocationError,
    ResourceAllocator,
    ResourceInventory,
)
from omni_flow.ci.runner import SuiteRunner


def _inventory():
    return ResourceInventory.model_validate(
        {
            "machines": [
                {
                    "id": "gpu-small",
                    "host": "10.0.0.1",
                    "workdir": "/work/small",
                    "cpu_count": 64,
                    "accelerator": {
                        "type": "gpu",
                        "model": "A100",
                        "count": 4,
                        "memory_gb": 40,
                    },
                },
                {
                    "id": "h800-large",
                    "host": "10.0.0.2",
                    "workdir": "/work/h800",
                    "cpu_count": 128,
                    "labels": {"pool": "multimodal"},
                    "accelerator": {
                        "type": "gpu",
                        "model": "H800",
                        "count": 8,
                        "memory_gb": 80,
                    },
                },
                {
                    "id": "npu",
                    "host": "10.0.0.3",
                    "workdir": "/work/npu",
                    "cpu_count": 96,
                    "accelerator": {
                        "type": "npu",
                        "model": "910B",
                        "count": 8,
                        "memory_gb": 64,
                    },
                },
            ]
        }
    )


def test_allocator_matches_type_count_memory_labels_and_workdir():
    node = NodeSpec(
        id="server",
        start="start",
        working_directory="/suite/workdir",
        resources=ResourceRequirement(
            accelerator_type="gpu",
            accelerator_model="H800",
            accelerator_count=4,
            memory_gb_per_accelerator=80,
            cpu_count=16,
            labels={"pool": "multimodal"},
        ),
    )
    allocation = ResourceAllocator(_inventory()).allocate([node])[0]
    assert allocation.machine_id == "h800-large"
    assert allocation.workdir == "/suite/workdir"
    assert allocation.device_ids == ("0", "1", "2", "3")
    assert allocation.to_binding().attributes["accelerator_count"] == "4"


def test_allocator_rejects_wrong_accelerator_type_with_diagnostics():
    node = NodeSpec(
        id="server",
        start="start",
        resources=ResourceRequirement(
            accelerator_type="npu",
            accelerator_model="A3",
            accelerator_count=16,
            memory_gb_per_accelerator=96,
        ),
    )
    with pytest.raises(
        ResourceAllocationError, match="no resource matches"
    ) as captured:
        ResourceAllocator(_inventory()).allocate([node])
    assert "requires npu" in str(captured.value) or "requires A3" in str(captured.value)


def test_allocator_local_transport_never_selects_ssh_machine():
    inventory = ResourceInventory.model_validate(
        {
            "machines": [
                {
                    "id": "a-remote",
                    "host": "remote.invalid",
                    "workdir": "/remote",
                    "transport": "ssh",
                    "ssh_user": "ci",
                    "cpu_count": 16,
                    "accelerator": {
                        "type": "gpu",
                        "model": "H20",
                        "count": 2,
                        "memory_gb": 140,
                    },
                },
                {
                    "id": "z-local",
                    "host": "127.0.0.1",
                    "workdir": "/local",
                    "transport": "local",
                    "cpu_count": 16,
                    "accelerator": {
                        "type": "gpu",
                        "model": "H20",
                        "count": 2,
                        "memory_gb": 140,
                    },
                },
            ]
        }
    )
    node = NodeSpec(
        id="service",
        start="start",
        resources=ResourceRequirement(accelerator_type="gpu", accelerator_count=1),
    )

    allocation = ResourceAllocator(inventory).allocate([node], transport="local")[0]

    assert allocation.machine_id == "z-local"
    assert allocation.transport == "local"


def test_real_manifests_have_resource_descriptions_and_plan(tmp_path):
    paths = [
        "omni_flow/examples/deepseek_v2_llm_only/ci/ci.yaml",
        "omni_flow/examples/longcat_next/ci/ci.yaml",
        "omni_flow/examples/hunyuan_image3_pipeline/ci/ci.yaml",
    ]
    for index, path in enumerate(paths):
        manifest = load_manifest(path)
        for deployment in manifest.deployments.values():
            assert all(node.resources is not None for node in deployment.nodes)
        level = manifest.suites[0].level
        context = RunContext(
            f"resource-plan-{index}", tmp_path, manifest.name, "default", level
        )
        # Use a manifest-specific matching machine so dry-run also validates allocation.
        requirement = (
            manifest.deployments[manifest.suites[0].deployment].nodes[0].resources
        )
        inventory = ResourceInventory.model_validate(
            {
                "machines": [
                    {
                        "id": "match",
                        "host": "127.0.0.1",
                        "workdir": f"/work/{manifest.name}",
                        "cpu_count": max(requirement.cpu_count, 32),
                        "labels": requirement.labels,
                        "accelerator": {
                            "type": requirement.accelerator_type,
                            "model": requirement.accelerator_model or "generic",
                            "count": requirement.accelerator_count,
                            "memory_gb": requirement.memory_gb_per_accelerator or 80,
                        },
                    }
                ]
            }
        )
        summary = SuiteRunner(manifest, context, resource_inventory=inventory).run(
            level, dry_run=True
        )
        assert summary["verdict"] == "planned"
        plan = json.loads(
            (tmp_path / f"resource-plan-{index}" / "plan.json").read_text()
        )
        assert plan["resource_allocations"]


def test_local_shared_memory_gate_includes_a_reserve(monkeypatch):
    gib = 2**30
    monkeypatch.setattr(
        preflight_module.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=int(12.5 * gib)),
    )
    passed, detail = preflight_module._local_shared_memory_available(12, {})
    assert passed is False
    assert "deployment=12.00GiB" in detail
    assert "reserve=1.00GiB" in detail

    monkeypatch.setattr(
        preflight_module.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=13 * gib),
    )
    assert preflight_module._local_shared_memory_available(12, {})[0] is True


def test_dataset_identity_gate_verifies_sha256(tmp_path):
    dataset = tmp_path / "dataset.parquet"
    dataset.write_bytes(b"pinned-dataset")
    checksum = hashlib.sha256(dataset.read_bytes()).hexdigest()
    spec = DatasetSpec(
        uri=str(dataset), format="parquet", checksum=f"sha256:{checksum}"
    )
    assert preflight_module._dataset_identity_available(spec)[0] is True
    wrong = spec.model_copy(update={"checksum": "0" * 64})
    passed, detail = preflight_module._dataset_identity_available(wrong)
    assert passed is False
    assert f"actual={checksum}" in detail


def test_dataset_identity_gate_verifies_external_shards(tmp_path):
    shard_a = tmp_path / "data/a.parquet"
    shard_b = tmp_path / "data/b.parquet"
    shard_a.parent.mkdir()
    shard_a.write_bytes(b"first shard")
    shard_b.write_bytes(b"second shard")
    spec = DatasetSpec(
        uri=str(tmp_path),
        format="parquet",
        content_files={
            "data/a.parquet": "sha256:"
            + hashlib.sha256(shard_a.read_bytes()).hexdigest(),
            "data/b.parquet": "sha256:"
            + hashlib.sha256(shard_b.read_bytes()).hexdigest(),
        },
    )
    passed, detail = preflight_module._dataset_identity_available(spec)
    assert passed is True
    assert "2 verified content files" in detail
    shard_b.write_bytes(b"changed")
    passed, detail = preflight_module._dataset_identity_available(spec)
    assert passed is False
    assert "digest mismatch for data/b.parquet" in detail


def test_dataset_identity_gate_verifies_v2_receipt(tmp_path):
    shard = tmp_path / "data/example.parquet"
    shard.parent.mkdir()
    shard.write_bytes(b"received shard")
    digest = hashlib.sha256(shard.read_bytes()).hexdigest()
    receipt = {
        "contract_version": 2,
        "dataset": "example",
        "source_revision": "immutable-revision",
        "content": {
            "algorithm": "sha256",
            "file_count": 1,
            "files": [
                {"path": "data/example.parquet", "bytes": 14, "sha256": digest}
            ],
        },
    }
    (tmp_path / ".omni-flow-source-receipt.json").write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    spec = DatasetSpec(
        uri=str(tmp_path),
        format="directory",
        revision="immutable-revision",
        receipt=".omni-flow-source-receipt.json",
    )
    passed, detail = preflight_module._dataset_identity_available(spec)
    assert passed is True
    assert "verified 1 content files" in detail

    shard.write_bytes(b"changed")
    passed, detail = preflight_module._dataset_identity_available(spec)
    assert passed is False
    assert "digest mismatch for data/example.parquet" in detail


def test_lightweight_dataset_identity_skips_hash_but_keeps_receipt_metadata(
    tmp_path, monkeypatch
):
    shard = tmp_path / "data/example.parquet"
    shard.parent.mkdir()
    shard.write_bytes(b"original-bytes")
    receipt = {
        "contract_version": 2,
        "source_revision": "immutable-revision",
        "content": {
            "file_count": 1,
            "files": [
                {
                    "path": "data/example.parquet",
                    "bytes": 14,
                    "sha256": hashlib.sha256(shard.read_bytes()).hexdigest(),
                }
            ],
        },
    }
    (tmp_path / ".omni-flow-source-receipt.json").write_text(
        json.dumps(receipt), encoding="utf-8"
    )
    spec = DatasetSpec(
        uri=str(tmp_path),
        format="directory",
        revision="immutable-revision",
        receipt=".omni-flow-source-receipt.json",
    )
    # Preserve the declared byte size while changing the payload. Lightweight
    # quick/release identity must not read the file contents.
    shard.write_bytes(b"modified-bytes")
    monkeypatch.setattr(
        preflight_module,
        "_file_hash",
        lambda _path: (_ for _ in ()).throw(AssertionError("hash must be skipped")),
    )

    passed, detail = preflight_module._dataset_identity_available(
        spec, verify_content_hashes=False
    )

    assert passed is True
    assert "content hash skipped" in detail


def test_selected_model_preflight_treats_unrelated_dataset_inventory_as_informational(
    tmp_path,
):
    repository_root = Path(__file__).resolve().parents[2]
    config = {"preflight": {"require_dataset_receipts": True}}

    scoped = preflight_module._benchmark_preflight(
        repository_root, tmp_path, config, gate_all=False
    )
    assert scoped["report"]["missing"]
    assert scoped["checks"][0]["passed"] is True
    assert "gate_all=False" in scoped["checks"][0]["detail"]

    unscoped = preflight_module._benchmark_preflight(
        repository_root, tmp_path, config, gate_all=True
    )
    assert unscoped["checks"][0]["passed"] is False


def test_deployment_content_hash_is_not_exposed_as_baseline_identity(tmp_path):
    identity = tmp_path / "resource.yaml"
    identity.write_text("parallelism: 1\n", encoding="utf-8")
    manifest = Manifest.model_validate(
        {
            "name": "identity-model",
            "runtime": {"accelerator_cleanup": False, "model_revision": "fixture-r1"},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "identity_files": [str(identity)],
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "perf",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "load",
                            "command": "true",
                            "performance": {"warmup": {"minimum_successes": 1}},
                        }
                    ],
                }
            ],
        }
    )
    context = RunContext(
        "identity", tmp_path / "artifacts", manifest.name, "local", "perf"
    )
    runner = SuiteRunner(manifest, context, baseline_root=tmp_path / "baselines")
    plan = build_execution_plan(manifest, "perf").suites[0]
    inventory = {
        "service": NodeBinding("service", "localhost", str(tmp_path), transport="local")
    }
    first = runner._baseline_dimensions(plan, inventory)
    identity.write_text("parallelism: 2\n", encoding="utf-8")
    second = runner._baseline_dimensions(plan, inventory)
    assert "deployment_identity" not in first
    assert "configuration" not in first
    assert "shared_contracts" not in first
    assert "workload" not in first
    assert first == second
    assert baseline_key(first) == baseline_key(second)

    quick_runner = SuiteRunner(
        manifest,
        context,
        baseline_root=tmp_path / "baselines",
        workload_profile="quick",
    )
    release_runner = SuiteRunner(
        manifest,
        context,
        baseline_root=tmp_path / "baselines",
        workload_profile="release",
    )
    quick_key = baseline_key(quick_runner._baseline_dimensions(plan, inventory))
    release_key = baseline_key(release_runner._baseline_dimensions(plan, inventory))
    assert "--quick--" in quick_key
    assert "--quick--" not in release_key
    assert release_key == baseline_key(first)


def test_existing_baseline_comparison_does_not_require_model_revision(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "comparison-model",
            "runtime": {
                "accelerator_cleanup": False,
                "model_revision": "unconfigured",
            },
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "perf",
                    "trigger": "nightly",
                    "level": "perf",
                    "deployment": "local",
                    "runs": [{"id": "load", "command": "true"}],
                }
            ],
        }
    )
    context = RunContext(
        "comparison", tmp_path / "artifacts", manifest.name, "local", "perf"
    )
    plan = build_execution_plan(manifest, "perf").suites[0]
    inventory = {
        "service": NodeBinding("service", "localhost", str(tmp_path), transport="local")
    }

    comparison = SuiteRunner(
        manifest,
        context,
        baseline_root=tmp_path / "baselines",
        baseline_mode="compare",
    )
    assert comparison._baseline_dimensions(plan, inventory)["model_revision"] == (
        "unconfigured"
    )

    capture = SuiteRunner(
        manifest,
        context,
        baseline_root=tmp_path / "baselines",
        baseline_mode="capture",
    )
    with pytest.raises(ValueError, match="capture/update requires"):
        capture._baseline_dimensions(plan, inventory)


def test_deepseek_manifest_pins_shm_deployment_identity_and_gsm8k(
    tmp_path, monkeypatch
):
    manifest = load_manifest("omni_flow/examples/deepseek_v2_llm_only/ci/ci.yaml")
    single = manifest.deployments["local_single"]
    local_pd = manifest.deployments["local_1p1d"]
    remote_pd = manifest.deployments["remote_pd_2node_4gpu"]
    assert single.nodes[0].resources.shared_memory_gb == 7
    assert local_pd.nodes[0].resources.shared_memory_gb == 7
    assert single.identity_files[-1].endswith("resource.yaml")
    assert local_pd.identity_files[-1].endswith("resource_1node.yaml")
    assert local_pd.required_environment == []
    assert "IB_DEVICE=" not in local_pd.nodes[0].start
    assert any(
        path.endswith("resource_pd.yaml") for path in remote_pd.identity_files
    )
    assert not any(
        "p2d1" in Path(path).name for path in remote_pd.identity_files
    )
    assert all(
        Path(path).is_file()
        for deployment in (single, local_pd, remote_pd)
        for path in deployment.identity_files
    )

    dataset = manifest.datasets["gsm8k"]
    assert dataset.revision == "740312add88f781978c0658806c59bc2815b9866"
    assert dataset.checksum == (
        "sha256:ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
    )
    accuracy_suite = next(
        suite for suite in manifest.suites if suite.id == "deterministic_accuracy"
    )
    assert accuracy_suite.runs[0].dataset == "gsm8k"

    plan = build_execution_plan(
        manifest, "perf", suite_ids=["local_pd_concurrency"]
    ).suites[0]
    runner = SuiteRunner(
        manifest,
        RunContext("deepseek-identity", tmp_path, manifest.name, "local_1p1d", "perf"),
    )
    monkeypatch.setenv("OMNI_CI_IB_DEVICE", "mlx5_test_identity")
    dimensions = runner._baseline_dimensions(
        plan,
        {
            "service": NodeBinding(
                "service",
                "localhost",
                str(tmp_path),
                {"accelerator_type": "gpu", "accelerator_count": "2"},
                "local",
            )
        },
    )
    assert "configuration" not in dimensions
    assert "deployment_identity" not in dimensions


@pytest.mark.parametrize('platforms,expected', [
    (['cpu'], 'cpu'), (['gpu'], 'gpu'), (['gpu', 'cpu'], 'gpu'),
    (['npu', 'cpu'], 'npu'), (['gpu', 'npu', 'cpu'], 'gpu+npu'),
])
def test_cpu_gateway_preserves_accelerator_baseline_and_full_placement(tmp_path, platforms, expected):
    nodes = [{'id': f'node{i}', 'start': 'true', 'resources': {
        'accelerator_type': platform, 'accelerator_count': int(platform != 'cpu'),
    }} for i, platform in enumerate(platforms)]
    manifest = Manifest.model_validate({
        'name': 'gateway-platform',
        'runtime': {'accelerator_cleanup': False, 'model_revision': 'fixed'},
        'deployments': {'local': {'managed_redis': False, 'nodes': nodes}},
        'suites': [{'id': 'quality', 'trigger': 'pr', 'level': 'quality',
                    'deployment': 'local', 'runs': [{'id': 'case', 'command': 'true'}]}],
    })
    runner = SuiteRunner(manifest, RunContext('platform', tmp_path, manifest.name, 'local', 'quality'))
    plan = build_execution_plan(manifest, 'quality').suites[0]
    inventory = {node['id']: NodeBinding(node['id'], 'localhost', str(tmp_path), transport='local')
                 for node in nodes}
    dimensions = runner._baseline_dimensions(plan, inventory)
    assert dimensions['platform'] == expected
    assert [device['platform'] for device in dimensions['devices']] == platforms
    assert len(dimensions['devices']) == len(nodes)
