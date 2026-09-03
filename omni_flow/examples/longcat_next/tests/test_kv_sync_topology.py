from pathlib import Path

from omni_flow.control_flow.graph.graph_parser import extract_role_flags_multi
from omni_flow.deploy.launch.kv_barrier_planner import (
    plan_kv_sync_expected_by_role,
)
from omni_flow.deploy.launch.config import parse_resource_config


EXAMPLE_ROOT = Path(__file__).resolve().parents[1]


def test_tp_ranks_negotiate_one_shared_kv_capacity() -> None:
    flags = extract_role_flags_multi(str(EXAMPLE_ROOT / "graph.py"))
    assert flags["llm"]["needs_kv_pool_barrier"] is True
    assert flags["llm"]["kv_pool_resources"] == ("kv_cache",)

    resources = parse_resource_config(str(EXAMPLE_ROOT / "resource.yaml"))
    group = resources["resources"]["resource_groups"][0]
    expected = plan_kv_sync_expected_by_role(
        group,
        {name: bool(item["needs_kv_pool_barrier"]) for name, item in flags.items()},
        [[0]],
        {name: tuple(item["kv_pool_resources"]) for name, item in flags.items()},
    )

    assert expected[(0, "llm")] == 2
