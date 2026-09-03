from pathlib import Path

import yaml


EXAMPLE_ROOT = Path(__file__).resolve().parents[1]


def test_local_1p1d_bounds_shared_memory_without_cpu_l2() -> None:
    resource = yaml.safe_load((EXAMPLE_ROOT / "resource_1node.yaml").read_text())
    manifest = yaml.safe_load((EXAMPLE_ROOT / "ci" / "ci.yaml").read_text())

    assert "object_store_memory_bytes" not in resource["resources"].get("ray", {})
    memory = resource["resources"]["resource_groups"][0]["memory_manager"]
    assert memory["cpu_capacity_gb"] == 4
    assert memory["global_params_cpu_radio"] == 0.0

    deployment = manifest["deployments"]["local_1p1d"]
    assert deployment["nodes"][0]["resources"]["shared_memory_gb"] >= 7


def test_remote_pd_topologies_use_independent_lifecycles() -> None:
    manifest = yaml.safe_load((EXAMPLE_ROOT / "ci" / "ci.yaml").read_text())
    suites = {
        suite["id"]: suite["deployment"]
        for suite in manifest["suites"]
        if suite["id"].startswith("remote_pd_")
    }

    assert len(set(suites.values())) == 3
    for deployment_id in suites.values():
        deployment = manifest["deployments"][deployment_id]
        assert (
            deployment.get("baseline_topology", "remote_pd_2node_4gpu")
            == "remote_pd_2node_4gpu"
        )
