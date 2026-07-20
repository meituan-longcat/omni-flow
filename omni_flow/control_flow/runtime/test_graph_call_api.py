"""graph_call API 端到端测试（Phase 4.2）。"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import unittest
from typing import Any, AsyncIterator, Dict, List

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan
from omni_flow.control_flow.runtime.activity import ActivityTracker
from omni_flow.control_flow.runtime.gc_scheduler import GCScheduler
from omni_flow.control_flow.runtime.graph_call_api import (
    graph_call,
    graph_call_with_cancel,
)
from omni_flow.control_flow.runtime.transport import (
    GraphCallResult, InMemoryTransport,
)


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build(graph_filename: str):
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


def _make_echo(plan, n):
    outs = sorted(plan.node_output_fields(n))
    async def f(**ip) -> AsyncIterator[Dict[str, Any]]:
        yield {fn: f"v[{n}/{fn}]" for fn in outs}
    return f


class TestGraphCallHappy(unittest.IsolatedAsyncioTestCase):
    """业务侧 async for graph_call(...): 拿到 wait/finish 结果。"""

    async def test_simple_llm_yields_wait_and_finish(self):
        plan = _build("simple_llm.py")
        forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}

        results: List[GraphCallResult] = []
        async for r in graph_call(
            plan=plan, transport=InMemoryTransport(),
            activity_tracker=ActivityTracker(), gc_scheduler=GCScheduler(),
            forward_fns=forward_fns,
            source_node="entry.graph_call.send_request",
            name="send_request", session_id="s",
            input_params={"text": "x", "round_id": 0, "hash_id": 0,
                          "prefix_len": 0, "max_new_tokens": 1},
        ):
            results.append(r)

        # 应至少有 wait + finish 各一条
        kinds = [r.kind for r in results]
        self.assertIn("wait", kinds)
        self.assertIn("finish", kinds)


class TestGraphCallError(unittest.IsolatedAsyncioTestCase):
    """forward 抛异常 → graph_call yield kind=error 的 result。"""

    async def test_generate_raises_propagates_to_business(self):
        plan = _build("simple_llm.py")
        forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}

        async def gen_raise(**ip):
            raise RuntimeError("biz_error")
            yield  # noqa
        forward_fns["llm.interface.generate"] = gen_raise

        results: List[GraphCallResult] = []
        async for r in graph_call(
            plan=plan, transport=InMemoryTransport(),
            activity_tracker=ActivityTracker(), gc_scheduler=GCScheduler(),
            forward_fns=forward_fns,
            source_node="entry.graph_call.send_request",
            name="send_request", session_id="s",
            input_params={"text": "x", "round_id": 0, "hash_id": 0,
                          "prefix_len": 0, "max_new_tokens": 1},
        ):
            results.append(r)

        kinds = [r.kind for r in results]
        self.assertIn("error", kinds)
        err_result = next(r for r in results if r.kind == "error")
        self.assertIn("biz_error", err_result.data.get("error_msg", ""))


class TestGraphCallWithCancel(unittest.IsolatedAsyncioTestCase):
    """graph_call_with_cancel: on_result 返回 False 触发 cancel。"""

    async def test_on_result_false_triggers_cancel(self):
        plan = _build("simple_llm.py")
        forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}

        async def slow_gen(**ip):
            for k in range(20):
                await asyncio.sleep(0.01)
                yield {"output_text": f"t{k}", "output_tokens": [k],
                       "audio_tokens": None, "decode_finish": False, "step": k}
        forward_fns["llm.interface.generate"] = slow_gen

        seen_count = [0]
        async def on_result(r: GraphCallResult) -> bool:
            seen_count[0] += 1
            # 收到 2 个 result 后 cancel
            return seen_count[0] < 2

        on_cancel_called = [False]
        async def on_cancel():
            on_cancel_called[0] = True

        status = await graph_call_with_cancel(
            plan=plan, transport=InMemoryTransport(),
            activity_tracker=ActivityTracker(), gc_scheduler=GCScheduler(),
            forward_fns=forward_fns,
            source_node="entry.graph_call.send_request",
            name="send_request", session_id="s",
            input_params={"text": "x", "round_id": 0, "hash_id": 0,
                          "prefix_len": 0, "max_new_tokens": 1},
            on_result=on_result, on_cancel=on_cancel,
        )
        self.assertEqual(status, "cancelled")
        self.assertTrue(on_cancel_called[0])
        self.assertGreaterEqual(seen_count[0], 2)


class TestGraphCallTimeout(unittest.IsolatedAsyncioTestCase):
    """graph_call_with_cancel: timeout 自动 cancel。"""

    async def test_timeout_cancels_long_forward(self):
        plan = _build("simple_llm.py")
        forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}

        async def long_gen(**ip):
            await asyncio.sleep(2.0)  # 超过 timeout
            yield {"output_text": "t", "output_tokens": [], "audio_tokens": None,
                   "decode_finish": True, "step": 0}
        forward_fns["llm.interface.generate"] = long_gen

        async def on_result(r: GraphCallResult) -> bool:
            return True  # 业务侧不主动 cancel

        status = await graph_call_with_cancel(
            plan=plan, transport=InMemoryTransport(),
            activity_tracker=ActivityTracker(), gc_scheduler=GCScheduler(),
            forward_fns=forward_fns,
            source_node="entry.graph_call.send_request",
            name="send_request", session_id="s",
            input_params={"text": "x", "round_id": 0, "hash_id": 0,
                          "prefix_len": 0, "max_new_tokens": 1},
            on_result=on_result, timeout=0.1,
        )
        self.assertEqual(status, "cancelled")


class TestGCSchedulerSerializesGraphCalls(unittest.IsolatedAsyncioTestCase):
    """同 session 多次 graph_call 串行：第一个 call 完成才放第二个。

    本用例验证 GCScheduler 的纯 FIFO 串行，因此 cancel_pre_call=False
    关掉抢占（抢占行为见 TestCancelPreCall）。
    """

    async def test_two_concurrent_calls_serialized(self):
        plan = _build("simple_llm.py")
        # 共享 scheduler / tracker / transport
        sched = GCScheduler()
        tracker = ActivityTracker()
        transport = InMemoryTransport()

        order = []

        async def run_one(tag: str):
            forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}
            async def slow_gen(**ip):
                order.append(f"start:{tag}")
                await asyncio.sleep(0.05)
                order.append(f"done:{tag}")
                yield {"output_text": "x", "output_tokens": [], "audio_tokens": None,
                       "decode_finish": True, "step": 0}
            forward_fns["llm.interface.generate"] = slow_gen

            async for _ in graph_call(
                plan=plan, transport=transport,
                activity_tracker=tracker, gc_scheduler=sched,
                forward_fns=forward_fns,
                source_node="entry.graph_call.send_request",
                name="send_request", session_id="shared_s",
                input_params={"text": tag, "round_id": 0, "hash_id": 0,
                              "prefix_len": 0, "max_new_tokens": 1},
                gc_rid=f"gc_{tag}", cancel_pre_call=False,
            ):
                pass

        await asyncio.gather(run_one("A"), run_one("B"))
        # 串行：A 完整跑完才 B（或反过来），但不交错
        # 找 start/done 顺序
        first_start = order[0]
        # done 必紧跟（或之后），不会出现 start:A start:B 交错
        if first_start == "start:A":
            self.assertEqual(order, ["start:A", "done:A", "start:B", "done:B"])
        else:
            self.assertEqual(order, ["start:B", "done:B", "start:A", "done:A"])


class TestCancelPreCall(unittest.IsolatedAsyncioTestCase):
    """cancel_pre_call：新 GC 入场前 cancel 同 session 卡住的前序 GC，加速其退出。"""

    async def test_cancel_pre_call_preempts_stuck_head(self):
        plan = _build("simple_llm.py")
        # 共享 scheduler / tracker / transport —— 同 session 跨 GC 才会撞队列
        sched = GCScheduler()
        tracker = ActivityTracker()
        transport = InMemoryTransport()

        head_kinds: List[str] = []
        second_done = [False]

        async def run_head():
            forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}
            async def stuck(**ip):
                await asyncio.sleep(5.0)  # 卡住的 head —— 没被抢占就会等满 5s
                yield {"output_text": "x", "output_tokens": [], "audio_tokens": None,
                       "decode_finish": True, "step": 0}
            forward_fns["llm.interface.generate"] = stuck

            async for r in graph_call(
                plan=plan, transport=transport,
                activity_tracker=tracker, gc_scheduler=sched,
                forward_fns=forward_fns,
                source_node="entry.graph_call.send_request",
                name="send_request", session_id="shared",
                input_params={"text": "h", "round_id": 0, "hash_id": 0,
                              "prefix_len": 0, "max_new_tokens": 1},
                gc_rid="gc_head",
            ):
                head_kinds.append(r.kind)

        head_task = asyncio.create_task(run_head())
        await asyncio.sleep(0.05)  # 让 head 进 admit 并卡在 stuck forward 里
        self.assertEqual(sched.head_of("shared"), "gc_head")

        # 第二个 GC：cancel_pre_call=True → 入场前 cancel head，head 快速退出后放行
        forward_fns2 = {n: _make_echo(plan, n) for n in plan.nodes}
        async for _ in graph_call(
            plan=plan, transport=transport,
            activity_tracker=tracker, gc_scheduler=sched,
            forward_fns=forward_fns2,
            source_node="entry.graph_call.send_request",
            name="send_request", session_id="shared",
            input_params={"text": "2", "round_id": 0, "hash_id": 0,
                          "prefix_len": 0, "max_new_tokens": 1},
            gc_rid="gc_second", cancel_pre_call=True,
        ):
            second_done[0] = True

        # 载荷断言：head 被抢占后应远早于 5s 收尾（不抢占会卡满 5s → 超时）
        await asyncio.wait_for(head_task, timeout=2.0)
        self.assertTrue(second_done[0])
        # head 被 cancel → finalize 走 error("cancelled")
        self.assertIn("error", head_kinds)

    async def test_cancel_pre_call_false_keeps_head(self):
        """cancel_pre_call=False：不抢占，第二个 GC 老老实实排队等队头。"""
        plan = _build("simple_llm.py")
        sched = GCScheduler()
        tracker = ActivityTracker()
        transport = InMemoryTransport()

        async def run_head():
            forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}
            async def slow(**ip):
                await asyncio.sleep(0.2)
                yield {"output_text": "x", "output_tokens": [], "audio_tokens": None,
                       "decode_finish": True, "step": 0}
            forward_fns["llm.interface.generate"] = slow
            async for _ in graph_call(
                plan=plan, transport=transport,
                activity_tracker=tracker, gc_scheduler=sched,
                forward_fns=forward_fns,
                source_node="entry.graph_call.send_request",
                name="send_request", session_id="shared2",
                input_params={"text": "h", "round_id": 0, "hash_id": 0,
                              "prefix_len": 0, "max_new_tokens": 1},
                gc_rid="gc_head",
            ):
                pass

        head_task = asyncio.create_task(run_head())
        await asyncio.sleep(0.02)
        self.assertEqual(sched.head_of("shared2"), "gc_head")

        forward_fns2 = {n: _make_echo(plan, n) for n in plan.nodes}
        async for _ in graph_call(
            plan=plan, transport=transport,
            activity_tracker=tracker, gc_scheduler=sched,
            forward_fns=forward_fns2,
            source_node="entry.graph_call.send_request",
            name="send_request", session_id="shared2",
            input_params={"text": "2", "round_id": 0, "hash_id": 0,
                          "prefix_len": 0, "max_new_tokens": 1},
            gc_rid="gc_second", cancel_pre_call=False,
        ):
            pass

        # head 没被 cancel，正常跑完
        await asyncio.wait_for(head_task, timeout=2.0)
        self.assertNotIn("gc_head", tracker.cancelled_gcs)


if __name__ == "__main__":
    unittest.main()
