from __future__ import annotations

from dataclasses import replace

import pytest

from ..backbone.groups import (
    GroupHandleBinding,
    GroupPlanError,
    GroupTopology,
    ProcessGroupPlan,
    bind_group_refs,
)
from ..backends.sglang.groups import SglangGroupBridge, SglangStartupMode


def _plan() -> ProcessGroupPlan:
    return ProcessGroupPlan(
        "test.groups",
        "1",
        4,
        (
            GroupTopology("world", "world", (0, 1, 2, 3), "sglang", "nccl"),
            GroupTopology("tp.0", "tp", (0, 1), "sglang", "nccl"),
            GroupTopology("tp.1", "tp", (2, 3), "sglang", "nccl"),
            GroupTopology("cfg.0", "cfg", (0, 2), "omniflow", "nccl"),
            GroupTopology("cfg.1", "cfg", (1, 3), "omniflow", "nccl"),
        ),
        ("cuda:0", "cuda:1", "cuda:2", "cuda:3"),
    )


def _bindings(plan: ProcessGroupPlan, rank: int = 0):
    return tuple(
        GroupHandleBinding(
            plan.digest,
            group.group_id,
            rank,
            group.ranks.index(rank),
            f"handle/{group.group_id}/{rank}",
            plan.device_by_rank[rank],
        )
        for group in plan.memberships(rank)
    )


def test_process_group_plan_binds_exact_rank_order_and_device() -> None:
    plan = _plan()
    refs = bind_group_refs(plan, 0, _bindings(plan))
    assert tuple(item.role for item in refs) == ("cfg", "tp", "world")
    assert {item.role: item.local_rank for item in refs} == {
        "cfg": 0,
        "tp": 0,
        "world": 0,
    }
    assert {item.role: item.ranks for item in refs}["cfg"] == (0, 2)

    wrong = list(_bindings(plan))
    wrong[0] = replace(wrong[0], local_rank=1)
    with pytest.raises(GroupPlanError, match="local_rank mismatch"):
        bind_group_refs(plan, 0, tuple(wrong))
    with pytest.raises(GroupPlanError, match="exactly cover"):
        bind_group_refs(plan, 0, _bindings(plan)[:-1])


@pytest.mark.parametrize(
    "mode", (SglangStartupMode.COLOCATED, SglangStartupMode.STANDALONE)
)
def test_sglang_group_bridge_is_read_only_and_idempotent(mode) -> None:
    plan = _plan()
    bridge = SglangGroupBridge(mode)
    first = bridge.bind(plan, 0, _bindings(plan))
    assert bridge.bind(plan, 0, _bindings(plan)) is first
    assert bridge.plan_digest == plan.digest

    changed = replace(plan, version="2")
    with pytest.raises(GroupPlanError, match="cannot rebind"):
        bridge.bind(changed, 0, _bindings(changed))


def test_sglang_bridge_rejects_wrong_initializer_ownership() -> None:
    plan = _plan()
    groups = tuple(
        replace(group, initializer="omniflow") if group.role == "tp" else group
        for group in plan.groups
    )
    invalid = replace(plan, groups=groups)
    with pytest.raises(GroupPlanError, match="must be initialized by 'sglang'"):
        SglangGroupBridge(SglangStartupMode.STANDALONE).bind(
            invalid, 0, _bindings(invalid)
        )


def test_group_plan_rejects_incomplete_world_and_duplicate_role_membership() -> None:
    with pytest.raises(GroupPlanError, match="full-world"):
        replace(
            _plan(),
            groups=(GroupTopology("world", "world", (0, 1), "sglang", "nccl"),),
        )
    plan = _plan()
    duplicated = replace(
        plan,
        groups=plan.groups
        + (GroupTopology("tp.extra", "tp", (0, 3), "sglang", "nccl"),),
    )
    with pytest.raises(GroupPlanError, match="same role"):
        bind_group_refs(duplicated, 0, _bindings(duplicated))
