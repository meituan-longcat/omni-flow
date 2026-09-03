from pathlib import Path

import yaml


ROOT = Path(__file__).parents[1]


def _load_yaml(relative_path: str) -> dict:
    return yaml.safe_load((ROOT / relative_path).read_text(encoding="utf-8"))


def test_gpu_local_profile_has_bounded_shared_memory_allocations():
    resource = _load_yaml("resource.yaml")
    memory_manager = resource["resources"]["resource_groups"][0][
        "memory_manager"
    ]

    assert "object_store_memory_bytes" not in resource["resources"].get("ray", {})
    assert memory_manager["cpu_capacity_gb"] == 4
    assert memory_manager["global_params_cpu_radio"] == 0.0


def test_gpu_ci_preflight_reserves_tmp_plasma_and_runtime_headroom():
    manifest = _load_yaml("ci/ci.yaml")
    gpu_node = manifest["deployments"]["local_gpu"]["nodes"][0]

    assert gpu_node["resources"]["shared_memory_gb"] == 9


def test_npu_memory_policy_remains_independent_from_gpu_local_profile():
    resource = _load_yaml("resource_npu.yaml")
    memory_manager = resource["resources"]["resource_groups"][0][
        "memory_manager"
    ]

    assert memory_manager["global_params_cpu_radio"] == 2
    assert "object_store_memory_bytes" not in resource["resources"].get("ray", {})
