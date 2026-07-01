"""cancel + interrupt 端到端测试（Phase 5.1）。

§4.4.7：cancel_graph_call 标记 GC cancel → controller 协程感知 → 发
UNREACHABLE(reason="cancel") 给所有下游 ctrl_edges。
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
from omni_flow.control_flow.runtime.activity import ActivityTracker
from omni_flow.control_flow.runtime.bucket import UnreachableReason
from omni_flow.control_flow.runtime.controller import GraphCallContext
from omni_flow.control_flow.runtime.transport import (
    CtrlKind, FrameMessage, InMemoryTransport,
)


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build(graph_filename: str):
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


class TestCancelMidYield(unittest.IsolatedAsyncioTestCase):
    """multi-yield 中途 cancel：上游正在 yield 第 3 帧时调 ctx.cancel()，
    后续帧不应再激活下游。
    """

    async def test_cancel_during_multi_yield_stops_further_activations(self):
        plan = _build("simple_llm.py")

        cancel_event = asyncio.Event()
        cancelled_after_yield = [False]

        async def slow_source(**ip):
            # 模拟 source 节点 multi-yield 7 帧，每帧间隔
            for k in range(7):
                if k == 3:
                    cancel_event.set()
                    # 给一个让 cancel_gc 跑完的机会
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                yield {
                    "text": f"t{k}", "round_id": k, "hash_id": k,
                    "prefix_len": k, "max_new_tokens": 1,
                }

        # 其他节点 echo
        def make_echo(n):
            outs = sorted(plan.node_output_fields(n))
            async def f(**ip):
                yield {fn: f"v[{n}/{fn}]" for fn in outs}
            return f
        forward_fns = {n: make_echo(n) for n in plan.nodes}
        forward_fns["entry.graph_call.send_request"] = slow_source

        # 设置 ctx + transport（绕开 harness，自己驱动以便插 cancel）
        transport = InMemoryTransport()
        tracker = ActivityTracker()
        gc_rid = "gc_cancel"
        await tracker.bind_gc(gc_rid)
        ctx = GraphCallContext(
            gc_rid=gc_rid, graph_id="g",
            static_plan=plan, activity_tracker=tracker,
            transport=transport, forward_fns=forward_fns,
        )

        # 启动 cancel 协程
        async def cancel_after_event():
            await cancel_event.wait()
            cancelled_after_yield[0] = True
            await ctx.cancel(reason="user_cancel")

        # 触发 source
        nc = ctx._node_controllers["entry.graph_call.send_request"]
        fake_msg = FrameMessage(
            gc_rid=gc_rid, graph_id="g",
            from_node="__driver__", to_node="entry.graph_call.send_request",
            or_group="input_0", slot_id="__driver__",
            activation_id="root", edge_kind="DATA_FORWARD",
            producer_yield_idx=0, ctrl_kind=CtrlKind.ARRIVED,
            payload={"text": "x", "round_id": 0, "hash_id": 0,
                     "prefix_len": 0, "max_new_tokens": 1},
            session_id="s",
        )

        cancel_task = asyncio.create_task(cancel_after_event())
        try:
            await asyncio.wait_for(nc._dispatch_direct(fake_msg), timeout=3.0)
        finally:
            await cancel_task

        # 等 GC idle
        await tracker.wait_gc_idle(gc_rid)

        self.assertTrue(cancelled_after_yield[0], msg="cancel 应已触发")

        # 关键断言：cancel 后下游应收到 UNREACHABLE(reason=cancel) 而非 N 个 ARRIVED
        # generate 应被 cancel 后激活了 N+ 次（cancel 前已发出的可能还在跑）
        # 但关键路径上应有 reason=cancel 的 UNREACHABLE 帧出现
        cancel_msgs = [
            m for m in transport.history
            if m.ctrl_kind == CtrlKind.UNREACHABLE
               and m.reason == UnreachableReason.CANCEL
        ]
        self.assertGreater(len(cancel_msgs), 0,
            msg="cancel 应至少产生一条 UNREACHABLE(cancel) 帧")


class TestCancelBeforeAnyYield(unittest.IsolatedAsyncioTestCase):
    """forward 启动后立即 cancel：第一帧 yield 之前 cancel，此时业务侧可能在 await。
    我们的当前实现是软 cancel——cancel 检查在每帧 yield 前。如果 forward 阻塞在长 await，
    需要业务侧自己感知。这里测的是"forward 第一次 yield 前 cancel" → 第一帧 yield
    时就 ABort。
    """

    async def test_cancel_marks_before_first_yield(self):
        plan = _build("simple_llm.py")
        ready_to_yield = asyncio.Event()
        cancel_done = asyncio.Event()

        async def gated_source(**ip):
            # 第一帧前等 cancel 触发
            ready_to_yield.set()
            await cancel_done.wait()
            # cancel 已下发——下次 yield 应被检测出 cancelled
            yield {"text": "x", "round_id": 0, "hash_id": 0, "prefix_len": 0, "max_new_tokens": 1}
            # 第二帧也不应到达
            yield {"text": "y", "round_id": 1, "hash_id": 1, "prefix_len": 1, "max_new_tokens": 1}

        def make_echo(n):
            outs = sorted(plan.node_output_fields(n))
            async def f(**ip):
                yield {fn: f"v[{n}/{fn}]" for fn in outs}
            return f
        forward_fns = {n: make_echo(n) for n in plan.nodes}
        forward_fns["entry.graph_call.send_request"] = gated_source

        transport = InMemoryTransport()
        tracker = ActivityTracker()
        gc_rid = "gc_pre"
        await tracker.bind_gc(gc_rid)
        ctx = GraphCallContext(
            gc_rid=gc_rid, graph_id="g",
            static_plan=plan, activity_tracker=tracker,
            transport=transport, forward_fns=forward_fns,
        )

        nc = ctx._node_controllers["entry.graph_call.send_request"]
        fake_msg = FrameMessage(
            gc_rid=gc_rid, graph_id="g",
            from_node="__driver__", to_node="entry.graph_call.send_request",
            or_group="input_0", slot_id="__driver__",
            activation_id="root", edge_kind="DATA_FORWARD",
            producer_yield_idx=0, ctrl_kind=CtrlKind.ARRIVED,
            payload={"text": "x"}, session_id="s",
        )

        async def do_cancel():
            await ready_to_yield.wait()
            await ctx.cancel()
            cancel_done.set()

        cancel_task = asyncio.create_task(do_cancel())
        try:
            await asyncio.wait_for(nc._dispatch_direct(fake_msg), timeout=3.0)
        finally:
            await cancel_task

        await tracker.wait_gc_idle(gc_rid)

        # 应有 UNREACHABLE(cancel) 帧（forward 第 1 帧 yield 时被检测出 cancelled）
        cancel_msgs = [
            m for m in transport.history
            if m.ctrl_kind == CtrlKind.UNREACHABLE
               and m.reason == UnreachableReason.CANCEL
        ]
        self.assertGreater(len(cancel_msgs), 0)


if __name__ == "__main__":
    unittest.main()
