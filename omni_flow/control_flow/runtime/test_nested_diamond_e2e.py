"""嵌套菱形 + multi-yield 端到端测试（Phase 3）。

覆盖图：
- diamond_nested_chain.py        串联嵌套菱形（外层 root → M → 内层 root → N）
- diamond_nested_same_source.py  共源嵌套菱形（外层 / 内层都是同一个 root）
- mutil_modal_loop.py            多 modality + SLB 链路
- mutil_modal_loop_full.py       全循环互依（multi-yield 主循环）

设计要点：
- 业务侧 forward 用 fwd_yield_dict 全 echo 即可（业务零负担）
- 验证 GC idle + send_request 的 wait_*/finish_* 至少 ARRIVED 一次
- 嵌套图额外验证：所有 join 点的桶都 fire 过（非 DEAD）
"""

from __future__ import annotations

import contextlib
import io
import os
import unittest
from typing import Any, AsyncIterator, Dict

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan, StaticPlan
from omni_flow.control_flow.runtime.testing.harness import run_graph
from omni_flow.control_flow.runtime.transport import CtrlKind


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build(graph_filename: str) -> StaticPlan:
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


def _fwd_yield(out: Dict[str, Any]):
    async def _f(**ip) -> AsyncIterator[Dict[str, Any]]:
        yield dict(out)
    return _f


def _build_echo_forward_fns(plan: StaticPlan) -> Dict[str, Any]:
    fns = {}
    for n in plan.nodes:
        outs = plan.node_output_fields(n)
        if outs:
            fns[n] = _fwd_yield({f: f"v[{n}/{f}]" for f in outs})
        else:
            fns[n] = _fwd_yield({})
    return fns


def _source_node_and_payload(plan: StaticPlan):
    src = next(iter(plan.graph_call_nodes))
    sr = plan.graph_call_nodes[src]
    payload = {}
    for grp in sr.inputs_or:
        for d in grp:
            if d.local_name and d.local_name.startswith("Placeholder"):
                payload[d.local_name.split('"')[1]] = "P"
    return src, payload


# ============================================================================
# 嵌套菱形：串联（外层 → 内层）
# ============================================================================

class TestDiamondNestedChain(unittest.IsolatedAsyncioTestCase):
    """diamond_nested_chain.py：

        entry.preprocess (A)
          → b1, c1, direct1
            → llm.merge1 (M, 外层汇聚 = 内层源)
              → d2, e2, direct2
                → llm.merge2 (N, 内层汇聚)
                  → llm.generate
    """

    async def test_runs_to_completion(self):
        plan = _build("diamond_nested_chain.py")
        src, payload = _source_node_and_payload(plan)
        forward_fns = _build_echo_forward_fns(plan)

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")
        # send_request 收到 wait_0 ARRIVED
        wait_arr = [m for m in transport.history
                    if m.to_node == src and m.or_group == "wait_0"
                       and m.ctrl_kind == CtrlKind.ARRIVED]
        self.assertGreaterEqual(len(wait_arr), 1)

    async def test_inner_outer_diamond_both_fire_once(self):
        """两层 join 点（merge1 / merge2）各只 fire 一次（happy path）。"""
        plan = _build("diamond_nested_chain.py")
        src, payload = _source_node_and_payload(plan)

        call_log = []
        def make_f(nn, ous):
            async def _f(**ip):
                call_log.append((nn, sorted(ip.keys())))
                yield {f: f"v[{nn}/{f}]" for f in ous}
            return _f
        forward_fns = {n: make_f(n, sorted(plan.node_output_fields(n))) for n in plan.nodes}

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))
        # merge1 / merge2 / generate 各 fire 一次
        for n in ("llm.interface.merge1", "llm.interface.merge2", "llm.interface.generate"):
            calls = [c for c in call_log if c[0] == n]
            self.assertEqual(len(calls), 1, msg=f"{n}: {calls}")


# ============================================================================
# 嵌套菱形：共源（外层 / 内层共享同一 root）
# ============================================================================

class TestDiamondNestedSameSource(unittest.IsolatedAsyncioTestCase):

    async def test_runs_to_completion(self):
        plan = _build("diamond_nested_same_source.py")
        src, payload = _source_node_and_payload(plan)
        forward_fns = _build_echo_forward_fns(plan)

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))
        wait_arr = [m for m in transport.history
                    if m.to_node == src and m.or_group == "wait_0"
                       and m.ctrl_kind == CtrlKind.ARRIVED]
        self.assertGreaterEqual(len(wait_arr), 1)


# ============================================================================
# multi-modal loop（mutil_modal_loop.py，无桶图——所有节点直连）
# ============================================================================

class TestMutilModalLoop(unittest.IsolatedAsyncioTestCase):

    async def test_runs_to_completion(self):
        plan = _build("mutil_modal_loop.py")
        src, payload = _source_node_and_payload(plan)
        forward_fns = _build_echo_forward_fns(plan)

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))


# ============================================================================
# multi-modal loop full（循环互依 + 多 SLB）
# ============================================================================

class TestMutilModalLoopFull(unittest.IsolatedAsyncioTestCase):

    async def test_runs_to_completion(self):
        plan = _build("mutil_modal_loop_full.py")
        src, payload = _source_node_and_payload(plan)
        forward_fns = _build_echo_forward_fns(plan)

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
            timeout=5.0,
        )
        # mutil_modal_loop_full 有循环互依——echo forward 单 yield 不会真死循环
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")


if __name__ == "__main__":
    unittest.main()
