"""kv_barrier_planner 启动期规划逻辑单测。

plan_kv_barriers（按 device 聚合的 barrier）6 例 + plan_kv_sync_expected
（按共享 MM 聚合的 page_count 同步预期成员数）及 mm_bundle_groups 辅助 5 例。

跑法（项目根目录执行）::

    /home/fluentllmenv/bin/python3.11 \\
        omni_flow/deploy/launch/tests/test_kv_barrier_planner.py
"""

from __future__ import annotations

import os
import sys

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(_TEST_DIR, "..", "..", "..", ".."))
sys.path.insert(0, _PROJ_ROOT)
sys.path.insert(0, _TEST_DIR)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _build_group(
    name: str, acc_per_node: int, num_nodes: int, role_specs: list
) -> dict:
    """构造一个最小化的 group dict，模拟 parse_resource_config 后的形态。

    role_specs: [(role_name, slices_per_replica)]，slices_per_replica 是
    形如 [[bundle_idx, ...], ...] 的二维列表（每副本占的 bundle）。
    """
    role_slices = {r: s for r, s in role_specs}
    return {
        "name": name,
        "roles": [{"name": r} for r, _ in role_specs],
        "_layout": {
            "acc_per_node": acc_per_node,
            "num_nodes": num_nodes,
            "acc_total": acc_per_node * num_nodes,
            "role_slices": role_slices,
            "role_layers": {r: 0 for r, _ in role_specs},
            "cpu_per_bundle": [1.0] * num_nodes,
        },
    }


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------


def test_planner_three_role_co_locate_one_card():
    from _loader import load_kv_barrier_planner_module
    plan_kv_barriers = load_kv_barrier_planner_module().plan_kv_barriers

    g = _build_group("g", acc_per_node=1, num_nodes=1, role_specs=[
        ("text_encoder", [[0]]),
        ("diffusion",    [[0]]),
        ("decoder",      [[0]]),
    ])
    flags = {"text_encoder": True, "diffusion": True, "decoder": True}
    asn = plan_kv_barriers([g], flags, epoch="abc")
    # 三个 role 都参与同一个 (g, bundle 0, dev 0) barrier，expected=3
    assert set(asn.keys()) == {("g", "text_encoder", 0), ("g", "diffusion", 0), ("g", "decoder", 0)}
    for k, a in asn.items():
        assert len(a.barriers) == 1
        name, exp = a.barriers[0]
        assert exp == 3
        assert name == "omni_flow:kv_barrier:g:0:0:abc"
    print("  ✓ test_planner_three_role_co_locate_one_card")


def test_planner_one_unmarked_excluded():
    from _loader import load_kv_barrier_planner_module
    plan_kv_barriers = load_kv_barrier_planner_module().plan_kv_barriers

    g = _build_group("g", acc_per_node=1, num_nodes=1, role_specs=[
        ("a", [[0]]),
        ("b", [[0]]),
        ("c", [[0]]),
    ])
    flags = {"a": True, "b": True, "c": False}  # c 不参与
    asn = plan_kv_barriers([g], flags, epoch="x")
    # c 不出现；a/b 共参与一个 barrier，expected=2
    assert set(asn.keys()) == {("g", "a", 0), ("g", "b", 0)}
    for a in asn.values():
        assert a.barriers[0][1] == 2
    print("  ✓ test_planner_one_unmarked_excluded")


def test_planner_single_member_no_barrier():
    """同 device 只有 1 个标记成员时不生成 barrier。"""
    from _loader import load_kv_barrier_planner_module
    plan_kv_barriers = load_kv_barrier_planner_module().plan_kv_barriers

    g = _build_group("g", acc_per_node=2, num_nodes=1, role_specs=[
        ("llm", [[0]]),       # 占满 bundle 0 (dev 0,1)
    ])
    flags = {"llm": True}
    asn = plan_kv_barriers([g], flags, epoch="x")
    assert asn == {}
    print("  ✓ test_planner_single_member_no_barrier")


def test_planner_tp_2_co_locate():
    """TP=2 + 共卡：diffusion 和 decoder 都跨同一对 GPU（dev 0+1）。

    每个 rank 只等待所在 device 的 barrier；每 device 有两个参与者。
    """
    from _loader import load_kv_barrier_planner_module
    plan_kv_barriers = load_kv_barrier_planner_module().plan_kv_barriers

    g = _build_group("g", acc_per_node=2, num_nodes=1, role_specs=[
        ("diffusion", [[0]]),
        ("decoder",   [[0]]),
    ])
    flags = {"diffusion": True, "decoder": True}
    asn = plan_kv_barriers([g], flags, epoch="abc")
    # bundle 0 上 dev 0 和 dev 1 都被两个 role 共享 → 两个 barrier，
    # 每个 role 都参与这两个 barrier
    assert set(asn.keys()) == {("g", "diffusion", 0), ("g", "decoder", 0)}
    for a in asn.values():
        assert len(a.barriers) == 2  # dev 0 + dev 1
        for _, exp in a.barriers:
            assert exp == 2
    print("  ✓ test_planner_tp_2_co_locate")


def test_capacity_quorum_only_on_shared_physical_device():
    from _loader import load_kv_barrier_planner_module
    planner = load_kv_barrier_planner_module()
    group = _build_group_with_local_ids("g", 2, [
        ("thinker", [[0]], [[[0, 1]]]),
        ("talker", [[0]], [[[1]]]),
    ])
    flags = {"thinker": True, "talker": True}
    barriers = planner.plan_kv_barriers([group], flags, epoch="e")
    capacities = planner.plan_kv_capacity_groups([group], flags, epoch="e")
    assert len(barriers[("g", "thinker", 0)].barriers) == 1
    assert len(barriers[("g", "talker", 0)].barriers) == 1
    assert barriers[("g", "thinker", 0)].barriers[0][1] == 2
    assert capacities[("g", "thinker", 0)].capacity_groups == (
        capacities[("g", "talker", 0)].capacity_groups
    )
    assert ":0:1:" in capacities[("g", "thinker", 0)].capacity_groups[0][0]


def test_capacity_quorums_count_three_roles_per_device():
    from _loader import load_kv_barrier_planner_module
    planner = load_kv_barrier_planner_module()
    group = _build_group_with_local_ids("g", 2, [
        ("thinker", [[0]], [[[0, 1]]]),
        ("talker", [[0]], [[[1]]]),
        ("reasoner", [[0]], [[[1]]]),
        ("auxiliary", [[0]], [[[0]]]),
    ])
    flags = {name: True for name in ("thinker", "talker", "reasoner", "auxiliary")}
    capacities = planner.plan_kv_capacity_groups([group], flags, epoch="e")
    by_role = {role: assignment.capacity_groups
               for (_group, role, _replica), assignment in capacities.items()}
    assert by_role["thinker"] == [
        ("omni_flow:kv_capacity:g:0:0:e", 2),
        ("omni_flow:kv_capacity:g:0:1:e", 3),
    ]
    assert by_role["auxiliary"] == [("omni_flow:kv_capacity:g:0:0:e", 2)]
    assert by_role["talker"] == by_role["reasoner"] == [
        ("omni_flow:kv_capacity:g:0:1:e", 3)
    ]


def test_diffusion_backbone_is_included_as_kv_owner():
    from _loader import load_kv_barrier_planner_module
    from pathlib import Path
    import yaml

    planner = load_kv_barrier_planner_module()
    config = yaml.safe_load((Path(_PROJ_ROOT) / "omni_flow/examples/lance_pipeline/config.yaml").read_text())
    assert planner.has_sglang_kv_config(config["llm"])
    assert planner.has_sglang_kv_config(config["diffusion"])
    assert not planner.has_sglang_kv_config(config["vision_encoder"])
    assert planner.has_sglang_kv_config({"backend_params": {
        "model_path": "model", "tensor_parallel_size": 1,
    }}, "omni_flow.compute_flow.llm.llm_backend.SglangBackend")
    assert planner.has_sglang_kv_config(
        {}, "omni_flow.compute_flow.llm.llm_backend.SglangBackend"
    )
    assert not planner.has_sglang_kv_config({"backend_params": {
        "tensor_parallel_size": 2,
    }}, "omni_flow.examples.minimax_h3_pipeline.role_impl.roles.H3DiffusionRole")
    asr = yaml.safe_load((Path(_PROJ_ROOT) / "omni_flow/examples/qwen3_asr/config.yaml").read_text())
    assert not planner.has_sglang_kv_config(asr["audio_encoder"])
    asr["audio_encoder"]["backend_params"]["forced_aligner"]["enabled"] = True
    assert planner.has_sglang_kv_config(asr["audio_encoder"])


def test_planner_separate_groups_independent():
    """不同 group 不互相干扰，即使 device id 相同。"""
    from _loader import load_kv_barrier_planner_module
    plan_kv_barriers = load_kv_barrier_planner_module().plan_kv_barriers

    g1 = _build_group("g1", acc_per_node=1, num_nodes=1, role_specs=[
        ("a", [[0]]), ("b", [[0]]),
    ])
    g2 = _build_group("g2", acc_per_node=1, num_nodes=1, role_specs=[
        ("c", [[0]]),  # 单成员，不应触发 barrier
    ])
    asn = plan_kv_barriers([g1, g2], {"a": True, "b": True, "c": True}, epoch="x")
    assert set(asn.keys()) == {("g1", "a", 0), ("g1", "b", 0)}
    print("  ✓ test_planner_separate_groups_independent")


def test_planner_group_instances_isolated_by_epoch():
    """同名 group 的两个实例必须使用不同 epoch，不能共享 Redis barrier key。"""
    from _loader import load_kv_barrier_planner_module
    plan_kv_barriers = load_kv_barrier_planner_module().plan_kv_barriers

    g = _build_group("g", acc_per_node=1, num_nodes=1, role_specs=[
        ("a", [[0]]), ("b", [[0]]),
    ])
    flags = {"a": True, "b": True}
    instance0 = plan_kv_barriers([g], flags, epoch="launch-grp0")
    instance1 = plan_kv_barriers([g], flags, epoch="launch-grp1")
    names0 = {name for asn in instance0.values() for name, _ in asn.barriers}
    names1 = {name for asn in instance1.values() for name, _ in asn.barriers}
    assert names0
    assert names1
    assert names0.isdisjoint(names1)
    print("  ✓ test_planner_group_instances_isolated_by_epoch")


def test_planner_4_card_no_co_locate():
    """4 副本 TP=2 横向铺开，每个副本独占一个 bundle，无 co-locate → 无 barrier。"""
    from _loader import load_kv_barrier_planner_module
    plan_kv_barriers = load_kv_barrier_planner_module().plan_kv_barriers

    g = _build_group("g", acc_per_node=2, num_nodes=4, role_specs=[
        ("llm", [[0], [1], [2], [3]]),
    ])
    flags = {"llm": True}
    asn = plan_kv_barriers([g], flags, epoch="x")
    assert asn == {}
    print("  ✓ test_planner_4_card_no_co_locate")


def test_env_value_format():
    from _loader import load_kv_barrier_planner_module
    RoleBarrierAssignment = load_kv_barrier_planner_module().RoleBarrierAssignment

    a = RoleBarrierAssignment(role="x", replica_idx=0)
    a.barriers = [("name1", 2), ("name2", 3)]
    assert a.env_value() == "name1:2;name2:3"
    print("  ✓ test_env_value_format")


def test_barrier_participants_share_highest_launch_order():
    from _loader import load_kv_barrier_planner_module

    module = load_kv_barrier_planner_module()
    assignment = module.RoleBarrierAssignment(
        role="reasoner", replica_idx=0, barriers=[("barrier", 3)]
    )
    assignments = {
        ("g", "reasoner", 0): assignment,
        ("g", "llm", 0): module.RoleBarrierAssignment(
            role="llm", replica_idx=0, barriers=[("barrier", 3)]
        ),
        ("g", "diffusion", 0): module.RoleBarrierAssignment(
            role="diffusion", replica_idx=0, barriers=[("barrier", 3)]
        ),
    }
    orders = module.align_barrier_launch_orders(
        {"reasoner": 0, "llm": 1, "diffusion": 1, "entry": 2},
        assignments,
        group_name="g",
    )
    assert orders == {"reasoner": 1, "llm": 1, "diffusion": 1, "entry": 2}


# ---------------------------------------------------------------------------
# plan_kv_sync_expected：按共享 MM 聚合的 page_count 同步预期成员数
# ---------------------------------------------------------------------------


def _build_group_with_local_ids(name: str, acc_per_node: int, role_specs: list) -> dict:
    """构造含 role_local_ids 的 group。

    role_specs: [(role_name, slices_per_replica, local_ids_per_replica)]，
    local_ids_per_replica 形如 [[[local_id, ...], ...], ...]（outer=replica,
    mid=bundle, inner=该 bundle 内本地卡 id）。
    """
    return {
        "name": name,
        "roles": [{"name": r} for r, _, _ in role_specs],
        "_layout": {
            "acc_per_node": acc_per_node,
            "role_slices": {r: s for r, s, _ in role_specs},
            "role_local_ids": {r: lid for r, _, lid in role_specs},
        },
    }


def test_sync_pd_shared_mm_expected_two():
    """PD 单机：llm/llm_prefill 各占一卡但共用一个 MM（bundle [0,1]）→ expected 2。"""
    from _loader import load_kv_barrier_planner_module
    plan = load_kv_barrier_planner_module().plan_kv_sync_expected

    g = _build_group_with_local_ids("decode", acc_per_node=1, role_specs=[
        ("llm", [[0]], [[[0]]]),
        ("llm_prefill", [[1]], [[[0]]]),
    ])
    flags = {"llm": True, "llm_prefill": True}
    assert plan(g, flags, [[0, 1]]) == {0: 2, 1: 2}
    print("  ✓ test_sync_pd_shared_mm_expected_two")


def test_sync_separate_mm_no_sync():
    """多机 STRICT_SPREAD：两 bundle 各自独占 MM → 每 MM 仅 1 成员 → 不生成同步。"""
    from _loader import load_kv_barrier_planner_module
    plan = load_kv_barrier_planner_module().plan_kv_sync_expected

    g = _build_group_with_local_ids("decode", acc_per_node=1, role_specs=[
        ("llm", [[0]], [[[0]]]),
        ("llm_prefill", [[1]], [[[0]]]),
    ])
    flags = {"llm": True, "llm_prefill": True}
    assert plan(g, flags, [[0], [1]]) == {}
    print("  ✓ test_sync_separate_mm_no_sync")


def test_sync_tp2_subprocess_count():
    """TP=2 两 role 共用一个 MM：每 role 2 子进程 → expected 4。"""
    from _loader import load_kv_barrier_planner_module
    plan = load_kv_barrier_planner_module().plan_kv_sync_expected

    g = _build_group_with_local_ids("g", acc_per_node=2, role_specs=[
        ("a", [[0]], [[[0, 1]]]),
        ("b", [[1]], [[[0, 1]]]),
    ])
    assert plan(g, {"a": True, "b": True}, [[0, 1]]) == {0: 4, 1: 4}
    print("  ✓ test_sync_tp2_subprocess_count")


def test_sync_expected_separates_physical_gp_resources():
    """All roles share the load barrier, but page counts follow GP identity."""
    from _loader import load_kv_barrier_planner_module
    plan = load_kv_barrier_planner_module().plan_kv_sync_expected_by_role

    g = _build_group_with_local_ids("cosmos", acc_per_node=1, role_specs=[
        ("llm", [[0]], [[[0]]]),
        ("diffusion", [[0]], [[[0]]]),
        ("reasoner_llm", [[0]], [[[0]]]),
    ])
    flags = {"llm": True, "diffusion": True, "reasoner_llm": True}
    resources = {
        "llm": ("kv_cache",),
        "diffusion": ("kv_cache",),
        "reasoner_llm": ("reasoner_kv_cache",),
    }
    assert plan(g, flags, [[0]], resources) == {
        (0, "llm"): 2,
        (0, "diffusion"): 2,
        (0, "reasoner_llm"): 1,
    }
    print("  ✓ test_sync_expected_separates_physical_gp_resources")


def test_sync_unmarked_role_excluded():
    """只有一个 role 带标记 → 共享 MM 上实际同步成员仅 1 → 不生成同步。"""
    from _loader import load_kv_barrier_planner_module
    plan = load_kv_barrier_planner_module().plan_kv_sync_expected

    g = _build_group_with_local_ids("decode", acc_per_node=1, role_specs=[
        ("llm", [[0]], [[[0]]]),
        ("llm_prefill", [[1]], [[[0]]]),
    ])
    flags = {"llm": True, "llm_prefill": False}
    assert plan(g, flags, [[0, 1]]) == {}
    print("  ✓ test_sync_unmarked_role_excluded")


def test_mm_bundle_groups_from_mm_by_node():
    """同一 MMEndpoint 实例的多个 bundle 归为一组；不同实例各自成组。"""
    from _loader import load_kv_barrier_planner_module
    helper = load_kv_barrier_planner_module().mm_bundle_groups_from_mm_by_node

    class EP:
        pass

    shared = EP()
    assert helper({0: shared, 1: shared}) == [[0, 1]]
    assert helper({0: EP(), 1: EP()}) == [[0], [1]]
    assert helper({}) == []
    assert helper(None) == []
    print("  ✓ test_mm_bundle_groups_from_mm_by_node")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    tests = [
        test_planner_three_role_co_locate_one_card,
        test_planner_one_unmarked_excluded,
        test_planner_single_member_no_barrier,
        test_planner_tp_2_co_locate,
        test_planner_separate_groups_independent,
        test_planner_group_instances_isolated_by_epoch,
        test_planner_4_card_no_co_locate,
        test_env_value_format,
        test_sync_pd_shared_mm_expected_two,
        test_sync_separate_mm_no_sync,
        test_sync_tp2_subprocess_count,
        test_sync_unmarked_role_excluded,
        test_mm_bundle_groups_from_mm_by_node,
    ]
    fail = 0
    print("=" * 72)
    print("kv_barrier_planner 测试")
    print("=" * 72)
    for t in tests:
        try:
            t()
        except Exception as e:
            print(f"  ✗ {t.__name__}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            fail += 1
    print(f"\nsummary: {len(tests) - fail} passed, {fail} failed")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


def test_private_kv_participant_waits_for_weights_but_not_shared_pages():
    from _loader import load_kv_barrier_planner_module
    planner = load_kv_barrier_planner_module()
    group = _build_group_with_local_ids("asr", acc_per_node=1, role_specs=[
        ("llm", [[0]], [[[0]]]),
        ("audio_encoder", [[0]], [[[0]]]),
    ])
    flags = {"llm": True, "audio_encoder": True}
    barriers = planner.plan_kv_barriers([group], flags, epoch="test")
    assert len(barriers) == 2
    assert all(a.barriers[0][1] == 2 for a in barriers.values())
    expected = planner.plan_kv_sync_expected_by_role(
        group, flags, [[0]], {"llm": ("kv_cache",), "audio_encoder": ()},
    )
    assert expected == {(0, "llm"): 1}
