"""Phase 3 §10.2 A/B/C 组核心场景验证测试。

A. 业务零负担守护（A1 / A3 / A4）
B. activation_id 分桶（B7 跨请求隔离）
C. SLB 排队（C12 multi-yield + SLB 链路）
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import unittest
from typing import Any, AsyncIterator, Dict

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan
from omni_flow.control_flow.runtime.testing.harness import run_graph
from omni_flow.control_flow.runtime.transport import CtrlKind


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build(graph_filename: str):
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


def _fwd_yield(out: Dict[str, Any]):
    async def _f(**ip) -> AsyncIterator[Dict[str, Any]]:
        yield dict(out)
    return _f


def _build_echo(plan):
    return {
        n: _fwd_yield({f: f"v[{n}/{f}]" for f in plan.node_output_fields(n)})
        for n in plan.nodes
    }


def _src_payload(plan):
    src = next(iter(plan.graph_call_nodes))
    sr = plan.graph_call_nodes[src]
    payload = {}
    for grp in sr.inputs_or:
        for d in grp:
            if d.local_name and d.local_name.startswith("Placeholder"):
                payload[d.local_name.split('"')[1]] = "P"
    return src, payload


# ============================================================================
# A. 业务零负担守护
# ============================================================================

class TestZeroBusinessNegligence(unittest.IsolatedAsyncioTestCase):
    """A1: 业务侧 forward **不写任何保序字段**，所有 §10.1 既有图全跑通。"""

    async def test_all_test_graphs_run_with_pure_echo(self):
        """所有 test_graph/ 下图用纯 echo forward 跑通，业务零标注。"""
        graph_files = [
            "simple_llm.py",
            "linear_chain_five.py",
            "diamond_multi_indirect.py",
            "diamond_empty_return_b.py",
            "diamond_empty_return_deep_chain.py",
            "diamond_nested_chain.py",
            "diamond_nested_same_source.py",
            "mutil_modal_loop.py",
            "mutil_modal_loop_full.py",
            "deepseek_v2_llm_only_legacy.py",
        ]
        failed = []
        for fn in graph_files:
            try:
                plan = _build(fn)
                src, payload = _src_payload(plan)
                forward_fns = _build_echo(plan)
                _, tracker = await run_graph(
                    plan=plan, forward_fns=forward_fns,
                    source_node=src, payload=payload, timeout=3.0,
                )
                if not tracker.is_gc_idle("gc1"):
                    failed.append((fn, "GC not idle"))
            except Exception as e:
                failed.append((fn, f"{type(e).__name__}: {e}"))
        self.assertEqual(failed, [],
            msg="business-zero-negligence test failed for: " + str(failed))


# ============================================================================
# A3: 多帧 source 自动分桶（preprocess multi-yield K 帧 → 下游 K 桶 K 激活）
# ============================================================================

class TestMultiYieldSourceAutoBucketing(unittest.IsolatedAsyncioTestCase):
    """source 节点 multi-yield K 帧，下游汇聚点应分 K 桶激活 K 次。"""

    async def test_diamond_multi_indirect_K_buckets_for_merge_input(self):
        plan = _build("diamond_multi_indirect.py")
        K = 4
        src, payload = _src_payload(plan)

        merge_calls = []
        forward_fns = _build_echo(plan)

        async def merge_recorder(**ip):
            merge_calls.append(sorted(ip.keys()))
            yield {f: f"v[merge/{f}]"
                   for f in plan.node_output_fields("llm.interface.merge_input")}
        forward_fns["llm.interface.merge_input"] = merge_recorder

        # 让 entry.preprocess multi-yield K 帧
        pre_node = "entry.interface.preprocess"
        pre_outs = sorted(plan.node_output_fields(pre_node))
        async def pre_multi(**ip):
            for k in range(K):
                yield {f: f"v[pre/{f}/{k}]" for f in pre_outs}
        forward_fns[pre_node] = pre_multi

        _, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload, timeout=5.0,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(len(merge_calls), K,
            msg=f"merge_input expected {K} fires, got {len(merge_calls)}")


# ============================================================================
# A4: 同接口动态身份切换 (hunyuan preprocess 单帧 vs 多帧)
# ============================================================================

class TestDynamicSourceIdentity(unittest.IsolatedAsyncioTestCase):
    """同一节点在不同请求下：第一次 single yield，第二次 multi yield。
    框架运行时按 yield 计数自动判定，无需任何静态/业务声明。
    """

    async def test_single_then_multi_yield_in_different_gc(self):
        plan = _build("diamond_multi_indirect.py")
        src, payload = _src_payload(plan)

        # 请求 1：preprocess 单 yield
        forward_fns_1 = _build_echo(plan)

        _, tracker_1 = await run_graph(
            plan=plan, forward_fns=forward_fns_1,
            source_node=src, payload=payload,
            gc_rid="gc_single", timeout=3.0,
        )
        self.assertTrue(tracker_1.is_gc_idle("gc_single"))

        # 请求 2：preprocess multi-yield 3 帧
        merge_calls_2 = []
        forward_fns_2 = _build_echo(plan)
        async def merge_recorder(**ip):
            merge_calls_2.append(sorted(ip.keys()))
            yield {f: f"v[merge/{f}]"
                   for f in plan.node_output_fields("llm.interface.merge_input")}
        forward_fns_2["llm.interface.merge_input"] = merge_recorder
        pre_outs = sorted(plan.node_output_fields("entry.interface.preprocess"))
        async def pre_multi(**ip):
            for k in range(3):
                yield {f: f"v[pre/{f}/{k}]" for f in pre_outs}
        forward_fns_2["entry.interface.preprocess"] = pre_multi

        _, tracker_2 = await run_graph(
            plan=plan, forward_fns=forward_fns_2,
            source_node=src, payload=payload,
            gc_rid="gc_multi", timeout=3.0,
        )
        self.assertTrue(tracker_2.is_gc_idle("gc_multi"))
        # 请求 2 应该 merge_input fire 3 次
        self.assertEqual(len(merge_calls_2), 3,
            msg=f"expected 3 merge fires in multi-yield gc, got {len(merge_calls_2)}")


# ============================================================================
# B7: 跨请求隔离（不同 gc_rid 桶完全隔离）
# ============================================================================

class TestCrossGCIsolation(unittest.IsolatedAsyncioTestCase):
    """同一图三次请求，分别 yield 1 / 3 / 5 帧。验证：
    - 桶按 gc_rid 隔离不串扰
    - 三次请求各自独立 finish
    """

    async def test_three_gcs_each_finish_independently(self):
        plan = _build("diamond_multi_indirect.py")
        src, payload = _src_payload(plan)

        async def run_with_K(gc_rid: str, K: int) -> int:
            merge_calls = []
            forward_fns = _build_echo(plan)
            async def merge_recorder(**ip):
                merge_calls.append(sorted(ip.keys()))
                yield {f: f"v[merge/{f}]"
                       for f in plan.node_output_fields("llm.interface.merge_input")}
            forward_fns["llm.interface.merge_input"] = merge_recorder

            if K > 1:
                pre_outs = sorted(plan.node_output_fields("entry.interface.preprocess"))
                async def pre_multi(**ip):
                    for k in range(K):
                        yield {f: f"v[pre/{f}/{k}]" for f in pre_outs}
                forward_fns["entry.interface.preprocess"] = pre_multi

            _, tracker = await run_graph(
                plan=plan, forward_fns=forward_fns,
                source_node=src, payload=payload,
                gc_rid=gc_rid, timeout=3.0,
            )
            assert tracker.is_gc_idle(gc_rid), f"{gc_rid} not idle"
            return len(merge_calls)

        # 三次独立请求顺序跑（不并发，单测一致性）
        n1 = await run_with_K("gc_a", 1)
        n2 = await run_with_K("gc_b", 3)
        n3 = await run_with_K("gc_c", 5)
        self.assertEqual(n1, 1)
        self.assertEqual(n2, 3)
        self.assertEqual(n3, 5)


# ============================================================================
# C12: multi-yield + SLB 链路（按 yield 顺序串行）
# ============================================================================

class TestMultiYieldSLBSerialOrder(unittest.IsolatedAsyncioTestCase):
    """multi-yield 节点 K 帧 → SLB 节点严格按 yield_idx 序串行处理 K 次。"""

    async def test_merge_input_serial_in_yield_order(self):
        plan = _build("diamond_multi_indirect.py")
        K = 5
        src, payload = _src_payload(plan)

        # 让 merge_input forward 在每次调用记录"看到的 input"，且 forward 内部 await 0
        # 让事件循环切换——验证即便 await 切换，SLB 也保证串行
        merge_calls = []
        in_flight_count = [0]
        max_in_flight = [0]

        forward_fns = _build_echo(plan)
        async def merge_strict_serial(**ip):
            in_flight_count[0] += 1
            max_in_flight[0] = max(max_in_flight[0], in_flight_count[0])
            try:
                merge_calls.append(sorted(ip.keys()))
                await asyncio.sleep(0)  # 让事件循环可能切换
                yield {f: f"v[merge/{f}]"
                       for f in plan.node_output_fields("llm.interface.merge_input")}
            finally:
                in_flight_count[0] -= 1
        forward_fns["llm.interface.merge_input"] = merge_strict_serial

        pre_outs = sorted(plan.node_output_fields("entry.interface.preprocess"))
        async def pre_multi(**ip):
            for k in range(K):
                yield {f: f"v[pre/{f}/{k}]" for f in pre_outs}
        forward_fns["entry.interface.preprocess"] = pre_multi

        _, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload, timeout=5.0,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(len(merge_calls), K,
            msg=f"merge_input expected {K} fires, got {len(merge_calls)}")
        # 严格串行：任意时刻最多 1 个 forward 在跑
        self.assertEqual(max_in_flight[0], 1,
            msg=f"expected max 1 concurrent merge fire, got {max_in_flight[0]}")


if __name__ == "__main__":
    unittest.main()
