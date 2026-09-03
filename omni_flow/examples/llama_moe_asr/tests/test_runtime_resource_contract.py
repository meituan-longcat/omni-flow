from pathlib import Path

import yaml

from omni_flow.deploy.launch.config import parse_resource_config


ROOT = Path(__file__).parents[1]


def _load_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def test_gpu_profile_owns_its_worker_ready_timeout() -> None:
    resource = _load_yaml("resource.yaml")["resources"]
    launcher = (ROOT / "start.sh").read_text(encoding="utf-8")

    assert resource["ray"]["worker_ready_timeout_seconds"] == 1800
    assert "OMNI_FLOW_WORKER_READY_TIMEOUT" not in launcher


def test_npu_profile_owns_slow_nfs_ray_policy_and_reuses_the_reserved_bundle(
    monkeypatch,
) -> None:
    monkeypatch.setenv("OMNI_FLOW_MODEL_ROOT", "/models/llama-moe-asr")
    raw = _load_yaml("resource_npu.yaml")["resources"]
    ray = raw["ray"]
    launcher = (ROOT / "start_npu.sh").read_text(encoding="utf-8")

    assert ray == {
        "local_num_cpus": 8,
        "mm_actor_start_timeout_seconds": 360,
        "mm_info_timeout_seconds": 310,
        "worker_ready_timeout_seconds": 1800,
    }
    for obsolete in (
        "OMNI_FLOW_WORKER_READY_TIMEOUT",
        "OMNI_FLOW_RAY_NUM_CPUS",
        "OMNI_FLOW_MM_ACTOR_START_TIMEOUT",
        "OMNI_FLOW_MM_INFO_TIMEOUT",
        "RAY_num_workers_soft_limit",
        "RAY_maximum_startup_concurrency",
    ):
        assert f"export {obsolete}=" not in launcher

    group = raw["resource_groups"][0]
    assert group["memory_manager"]["hbm_capacity_gb"] == [0]
    for role in group["roles"]:
        assert "ASCEND_RT_VISIBLE_DEVICES" not in (
            role.get("ray_actor_options", {}).get("env_vars", {})
        )

    parsed_group = parse_resource_config(str(ROOT / "resource_npu.yaml"))["resources"][
        "resource_groups"
    ][0]
    layout = parsed_group["_layout"]
    assert layout["role_local_ids"]["llm"] == [[[0]]]
    assert layout["role_local_ids"]["audio_encoder"] == [[[0]]]
