"""_precheck_cluster_capacity 单测：容量/装箱/当前可用资源三类校验。

重点覆盖 min_group_count>1 多实例路径的核心修复——预检基于
``ray.available_resources()``（当前空闲）而非集群总量：前一个实例的 PG 预留
会扣减可用池，后续实例必须看到缩小后的资源，不足即硬报错，避免 pg.ready()
干等 300s。

因 launch.py 顶层 ``import ray``，本测试需在装好 ray 的环境下运行（项目根目录）::

    source omni_flow/deploy/create_env.sh
    $PYTHON omni_flow/deploy/launch/tests/test_precheck_capacity.py
"""

from __future__ import annotations

import os
import sys
from unittest import mock

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(_TEST_DIR, "..", "..", "..", ".."))
sys.path.insert(0, _PROJ_ROOT)
sys.path.insert(0, _TEST_DIR)


def _group(name, num_nodes, acc_per_node, cpu_per_bundle, kind="GPU"):
    return {
        "name": name,
        "accelerator_kind": kind,
        "_layout": {
            "num_nodes": num_nodes,
            "acc_per_node": acc_per_node,
            "cpu_per_bundle": list(cpu_per_bundle),
        },
    }


def _nodes(*gpu_cpu_pairs):
    """构造 ray.nodes() 形态：每项 (gpu, cpu) → 一个 alive 节点。"""
    return [
        {"Alive": True, "Resources": {"GPU": gpu, "CPU": cpu}}
        for gpu, cpu in gpu_cpu_pairs
    ]


def _expect_ok(precheck, group, strategy, nodes, avail, label):
    try:
        precheck(group, strategy, ray_nodes=nodes, available_resources=avail)
        print(f"  ✓ {label}")
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ {label}: 期望通过但抛错 {type(e).__name__}: {e}")
        return 1


def _expect_raise(precheck, group, strategy, nodes, avail, label, want_substr=None):
    try:
        precheck(group, strategy, ray_nodes=nodes, available_resources=avail)
        print(f"  ✗ {label}: 期望报错但通过了")
        return 1
    except RuntimeError as e:
        if want_substr and want_substr not in str(e):
            print(f"  ✗ {label}: 报错信息不含 {want_substr!r} -> {e}")
            return 1
        print(f"  ✓ {label}")
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"  ✗ {label}: 期望 RuntimeError 但得到 {type(e).__name__}: {e}")
        return 1


def main() -> int:
    try:
        from _loader import load_launch_module
        lc = load_launch_module()
    except Exception as e:  # noqa: BLE001
        # 无 ray 环境：跳过（返回 0，不阻断纯 config 测试的 CI）
        print(f"[skip] test_precheck_capacity: 无法加载 launch.py（{type(e).__name__}: {e}）")
        print("       请在 source create_env.sh 后用 python3 运行以覆盖本测试。")
        return 0

    precheck = lc._precheck_cluster_capacity
    fail = 0
    print("=" * 72)
    print("_precheck_cluster_capacity 测试")
    print("=" * 72)

    # 单实例形状：1 bundle × 2 GPU + 2 CPU；集群 2 节点 × (4 GPU, 16 CPU)
    g = _group("g", num_nodes=1, acc_per_node=2, cpu_per_bundle=[2.0])
    nodes = _nodes((4, 16), (4, 16))

    # 1) 可用充足 → 通过
    fail += _expect_ok(
        precheck, g, "PACK", nodes, {"GPU": 8, "CPU": 32},
        "可用资源充足 → 通过",
    )

    # 2) 多实例核心：前实例已占，仅剩 1 GPU / 1 CPU → 报错（可用不足）
    fail += _expect_raise(
        precheck, g, "PACK", nodes, {"GPU": 1, "CPU": 1},
        "前实例占用后可用 GPU 不足 → 报错", want_substr="当前可用资源不足",
    )

    # 3) GPU 够但 CPU 被占尽 → 报错（新增 CPU 维度）
    fail += _expect_raise(
        precheck, g, "PACK", nodes, {"GPU": 8, "CPU": 0.5},
        "可用 CPU 不足 → 报错", want_substr="当前可用资源不足",
    )

    # 4) 恰好够（边界：可用 == 需求）→ 通过
    fail += _expect_ok(
        precheck, g, "PACK", nodes, {"GPU": 2, "CPU": 2},
        "可用恰好等于需求 → 通过",
    )

    # 5) 集群总量不足（可用充足但总卡不够）→ 报错（总容量校验）
    g_big = _group("g_big", num_nodes=3, acc_per_node=4, cpu_per_bundle=[1, 1, 1])
    fail += _expect_raise(
        precheck, g_big, "PACK", nodes, {"GPU": 100, "CPU": 100},
        "集群总卡不足 → 报错", want_substr="容量不足",
    )

    # 6) 总量与可用都够，但 bundle 装箱放不下：需 3 个 4-GPU bundle，
    #    集群有 6 个 2-GPU 节点（总 12 卡够，可用也够），但没有任一节点 ≥4 卡，
    #    每节点最多容纳 0 个 4-GPU bundle → bundle_slots=0 < 3 → 报错（bundle 形状）。
    nodes_shape = _nodes((2, 16), (2, 16), (2, 16), (2, 16), (2, 16), (2, 16))
    g_shape = _group("g_shape", num_nodes=3, acc_per_node=4, cpu_per_bundle=[1, 1, 1])
    fail += _expect_raise(
        precheck, g_shape, "PACK", nodes_shape, {"GPU": 12, "CPU": 96},
        "bundle 形状放不下 → 报错", want_substr="bundle 形状无法放置",
    )

    # 7) STRICT_SPREAD：合格节点数不足 → 报错
    #    需 2 个 bundle 各 2 卡且必须独立节点；只给 1 个 4 卡节点（合格节点=1<2）
    nodes_one = _nodes((4, 16))
    g_ss = _group("g_ss", num_nodes=2, acc_per_node=2, cpu_per_bundle=[1, 1])
    fail += _expect_raise(
        precheck, g_ss, "STRICT_SPREAD", nodes_one, {"GPU": 4, "CPU": 16},
        "STRICT_SPREAD 合格节点不足 → 报错",
    )

    # 8) 纯 CPU group（acc_per_node=0）：仅校验可用 CPU
    g_cpu = _group("g_cpu", num_nodes=1, acc_per_node=0, cpu_per_bundle=[4.0])
    fail += _expect_ok(
        precheck, g_cpu, "PACK", nodes, {"CPU": 8},
        "纯 CPU：可用 CPU 充足 → 通过",
    )
    fail += _expect_raise(
        precheck, g_cpu, "PACK", nodes, {"CPU": 1},
        "纯 CPU：可用 CPU 不足 → 报错", want_substr="当前可用资源不足",
    )

    # MemoryManager actor 只应继承 create_env 提供的新 libstdc++，不能把
    # DolphinFS/NFS preload 一起带回 Ray actor（后者会让 idle worker 卡死）。
    with mock.patch.dict(
        lc.os.environ,
        {"LD_PRELOAD": "/toolchain/libstdc++.so.6:/fs/libdolphin_preload.so"},
        clear=False,
    ), mock.patch.object(lc.os.path, "isfile", return_value=True):
        native_env = lc._memory_manager_native_preload_env()
    if native_env == {"LD_PRELOAD": "/toolchain/libstdc++.so.6"}:
        print("  ✓ MM 仅继承 native libstdc++ preload")
    else:
        print(f"  ✗ MM native preload 过滤错误: {native_env}")
        fail += 1

    with mock.patch.dict(
        lc.os.environ,
        {"OMNI_FLOW_MM_NATIVE_LIBSTDCXX_PRELOAD": "/explicit/libstdc++.so.6"},
        clear=False,
    ), mock.patch.object(lc.os.path, "isfile", return_value=True):
        explicit_env = lc._memory_manager_native_preload_env()
    if explicit_env == {"LD_PRELOAD": "/explicit/libstdc++.so.6"}:
        print("  ✓ MM 显式 native preload 优先于通用 LD_PRELOAD")
    else:
        print(f"  ✗ MM 显式 native preload 错误: {explicit_env}")
        fail += 1

    with mock.patch.dict(
        lc.os.environ,
        {"OMNI_FLOW_SHM_PREFIX": "/dev/shm/omni-ci-test"},
        clear=False,
    ):
        isolated_env = lc._memory_manager_observability_env()
    if isolated_env.get("OMNI_FLOW_SHM_PREFIX") == "/dev/shm/omni-ci-test":
        print("  ✓ MM 显式继承 run-owned SHM prefix")
    else:
        print(f"  ✗ MM SHM prefix 透传错误: {isolated_env}")
        fail += 1

    with mock.patch.dict(
        lc.os.environ,
        {
            "OMNI_FLOW_COW_BATCHED_COPY": "1",
            "OMNI_FLOW_WATERMARK_OFFLOAD_ENABLED": "0",
            "OMNI_FLOW_DATA_FLOW_OFFLOAD_TIMEOUT_MS": "3000",
        },
        clear=False,
    ):
        cow_env = lc._memory_manager_observability_env()
    expected_cow_env = {
        "OMNI_FLOW_COW_BATCHED_COPY": "1",
        "OMNI_FLOW_WATERMARK_OFFLOAD_ENABLED": "0",
        "OMNI_FLOW_DATA_FLOW_OFFLOAD_TIMEOUT_MS": "3000",
    }
    if all(cow_env.get(key) == value
           for key, value in expected_cow_env.items()):
        print("  ✓ MM 显式继承 batched COW / watermark 配置")
    else:
        print(f"  ✗ MM batched COW 透传错误: {cow_env}")
        fail += 1

    total = 14
    print(f"\nsummary: {total - fail} passed, {fail} failed")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
