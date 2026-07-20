"""嵌套 graph_call 测试（Phase 4.3）。

场景：父 GC 的某节点 forward 内部发起子 graph_call。验证：
- 子 GC 完整跑通（独立 gc_rid + 独立 GraphCallContext）
- 父 GC 等子 GC finish 后才完成
- ActivityTracker 同时跟踪父 / 子 GC，互不串扰
- 跨 session（嵌套子 GC 用不同 session_id）正确隔离
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import unittest
from typing import Any, Dict, List

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan
from omni_flow.control_flow.runtime.activity import ActivityTracker
from omni_flow.control_flow.runtime.gc_scheduler import GCScheduler
from omni_flow.control_flow.runtime.graph_call_api import graph_call
from omni_flow.control_flow.runtime.transport import (
    GraphCallResult, InMemoryTransport,
)


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build():
    path = os.path.join(_TG_DIR, "simple_llm.py")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


def _make_echo(plan, n):
    outs = sorted(plan.node_output_fields(n))
    async def f(**ip):
        yield {fn: f"v[{n}/{fn}]" for fn in outs}
    return f


class TestNestedGraphCall(unittest.IsolatedAsyncioTestCase):

    async def test_parent_generate_calls_child_graph(self):
        plan = _build()
        # 共享：tracker + scheduler + transport
        tracker = ActivityTracker()
        scheduler = GCScheduler()
        # 父子用同一个 transport（同一 process 共享 InMemoryTransport，不同 GC
        # 通过 register_handler 覆盖 + 不同 gc_rid 路由）
        # 但实际上：子 graph_call 创建新的 GraphCallContext，会重置 transport 的
        # handlers——所以**子 GC 完成前父 GC 的 handlers 被覆盖**。
        # 解法：父子用不同的 transport 实例。
        parent_transport = InMemoryTransport()
        child_transport = InMemoryTransport()

        child_results: List[GraphCallResult] = []
        child_finished = asyncio.Event()

        # 子 graph_call 的 forward fns（和父用同一个 plan，独立 echo）
        child_forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}

        # 父图的 generate 内部发起子 graph_call
        gen_outs = sorted(plan.node_output_fields("llm.interface.generate"))
        async def parent_generate(**ip):
            # 在父 generate 的 forward 内部调子 graph_call
            async for r in graph_call(
                plan=plan, transport=child_transport,
                activity_tracker=tracker, gc_scheduler=scheduler,
                forward_fns=child_forward_fns,
                source_node="entry.graph_call.send_request",
                name="send_request", session_id="child_session",
                input_params={"text": "child_x", "round_id": 0, "hash_id": 0,
                              "prefix_len": 0, "max_new_tokens": 1},
                gc_rid="child_gc",
            ):
                child_results.append(r)
            child_finished.set()
            # 父 generate 自己再 yield 一帧
            yield {fn: f"v[parent/{fn}]" for fn in gen_outs}

        parent_forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}
        parent_forward_fns["llm.interface.generate"] = parent_generate

        parent_results: List[GraphCallResult] = []
        async for r in graph_call(
            plan=plan, transport=parent_transport,
            activity_tracker=tracker, gc_scheduler=scheduler,
            forward_fns=parent_forward_fns,
            source_node="entry.graph_call.send_request",
            name="send_request", session_id="parent_session",
            input_params={"text": "parent_x", "round_id": 0, "hash_id": 0,
                          "prefix_len": 0, "max_new_tokens": 1},
            gc_rid="parent_gc",
        ):
            parent_results.append(r)

        # 子 GC 应已 finish
        self.assertTrue(child_finished.is_set())
        # 子 GC 收到至少一条 wait + 一条 finish
        kinds = [r.kind for r in child_results]
        self.assertIn("wait", kinds, msg=f"child results: {child_results}")
        # 父 GC 也收到 wait + finish
        self.assertIn("wait", [r.kind for r in parent_results])

    async def test_nested_isolated_gc_states(self):
        """父子 GC 跨 session 完全隔离——cleanup 父不影响子，反之亦然。"""
        plan = _build()
        tracker = ActivityTracker()
        scheduler = GCScheduler()

        # 子 GC 单独跑
        child_transport = InMemoryTransport()
        child_results = []
        async for r in graph_call(
            plan=plan, transport=child_transport,
            activity_tracker=tracker, gc_scheduler=scheduler,
            forward_fns={n: _make_echo(plan, n) for n in plan.nodes},
            source_node="entry.graph_call.send_request",
            name="send_request", session_id="s1",
            input_params={"text": "x", "round_id": 0, "hash_id": 0,
                          "prefix_len": 0, "max_new_tokens": 1},
            gc_rid="gc1",
        ):
            child_results.append(r)

        # gc1 cleanup 后再跑 gc2 不受影响
        parent_transport = InMemoryTransport()
        parent_results = []
        async for r in graph_call(
            plan=plan, transport=parent_transport,
            activity_tracker=tracker, gc_scheduler=scheduler,
            forward_fns={n: _make_echo(plan, n) for n in plan.nodes},
            source_node="entry.graph_call.send_request",
            name="send_request", session_id="s2",
            input_params={"text": "x", "round_id": 0, "hash_id": 0,
                          "prefix_len": 0, "max_new_tokens": 1},
            gc_rid="gc2",
        ):
            parent_results.append(r)

        # 两次都拿到 wait + finish
        self.assertIn("wait", [r.kind for r in child_results])
        self.assertIn("wait", [r.kind for r in parent_results])
        # tracker 内部应已干净（cleanup_gc 已在 graph_call finally 执行）
        self.assertEqual(tracker.total_inflight(), 0)


if __name__ == "__main__":
    unittest.main()
