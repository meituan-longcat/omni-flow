from pathlib import Path

import yaml


EXAMPLE_ROOT = Path(__file__).resolve().parents[1]


def test_remote_pd_has_distinct_tmp_and_global_host_budgets() -> None:
    from string import Template
    resource = yaml.safe_load(Template((EXAMPLE_ROOT / 'resource_pd.yaml').read_text()).safe_substitute(OMNI_FLOW_PD_TMP_CPU_GB=4))
    for group in resource['resources']['resource_groups']:
        memory = group['memory_manager']
        assert memory['cpu_capacity_gb'] == 4
        assert memory['native_max_host_gb'] == 128
        assert memory['global_params_cpu_radio'] == 2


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
        if suite["id"] in {"remote_pd_p1d1", "remote_pd_p1d2", "remote_pd_p2d1"}
    }

    assert len(set(suites.values())) == 3
    for deployment_id in suites.values():
        deployment = manifest["deployments"][deployment_id]
        assert (
            deployment.get("baseline_topology", "remote_pd_2node_4gpu")
            == "remote_pd_2node_4gpu"
        )


def test_high_risk_parallel_pd_ci_has_separate_four_gpu_lifecycles():
    from omni_flow.ci.manifest import load_manifest
    from omni_flow.examples.deepseek_v2_llm_only.pd_preflight import SUPPORTED_TOPOLOGIES

    manifest = load_manifest(EXAMPLE_ROOT / "ci/ci.yaml")
    names = ["pp2_to_dpa2", "dpa2_to_pp2", "pp2_to_pp2",
             "dpa2_to_cp2", "cp2_to_dpa2", "p2dpa2_x2"]
    suites = {suite.id: suite for suite in manifest.suites}
    assert len({suites[f"remote_pd_{name}"].deployment for name in names}) == len(names)
    assert {name for name in suites if name.startswith("remote_pd_")} == {
        f"remote_pd_{name}" for name in ["p1d1", "p1d2", "p2d1", *names]
    }
    legacy = suites["remote_pd_p1d1"]
    for name in names:
        suite = suites[f"remote_pd_{name}"]
        assert [run.id for run in suite.runs] == [run.id for run in legacy.runs]
        assert [run.assertions for run in suite.runs] == [run.assertions for run in legacy.runs]
        assert [run.performance for run in suite.runs] == [run.performance for run in legacy.runs]
        if "pp2" in name:
            assert suite.execution_mode == "preflight_only"
            assert "physical completion" in suite.reason
        else:
            assert suite.execution_mode == "run"
        deployment = manifest.deployments[suite.deployment]
        nodes = {node.id: node for node in deployment.nodes}
        assert set(nodes) == {"orchestrator", "remote_decode"}
        assert all(node.resources.accelerator_count == 2 for node in nodes.values())
        assert all(node.resources.distinct_machines and node.resources.exclusive for node in nodes.values())
        offset = SUPPORTED_TOPOLOGIES.index(name) * 300
        assert 28181 + offset in nodes["orchestrator"].service_ports
        assert 27379 + offset in nodes["orchestrator"].service_ports
        for node in nodes.values():
            assert 29005 + offset in node.service_ports


def test_pipeline_declarations_do_not_claim_runtime_coverage():
    from omni_flow.ci.manifest import load_manifest
    manifest = load_manifest(EXAMPLE_ROOT / "ci/ci.yaml")
    task = next(task for task in manifest.coverage.tasks
                if task.id == "remote_pd_pipeline_generation")
    for name in ("accuracy", "functional", "performance"):
        tier = getattr(task.tiers, name)
        assert tier.status == "planned"
        assert tier.blocked_by == "uncertified_path"
        assert not tier.runs
        assert tier.candidate_runs
