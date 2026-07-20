"""graph_call 终点（wait/finish sink）组的结果投递回归测试。

核心 bug（本测试守护）：当 graph_call 的 wait_outputs_or / finish_flags_or 某个 OR
组有 **多个上游生产者**（is_join → has_bucket）时，结果走"桶累积 + 桶 fire"路径。
桶 fire 派发入口 _dispatch_from_bucket 默认会调 _run_forward，但 GraphCallNode 没有
forward_fn → 被当 0-yield 发 UNREACHABLE → 结果**永远 push 不进 result queue**，
client 的 async iterator 永久挂起 / 拿不到结果。

修复：_dispatch_from_bucket 识别 graph_call 终点组（StaticPlan.gc_sink_kind，源头是
build 期 edge_kind GC_WAIT/GC_FINISH，不靠 or_group 名前缀），桶 fire 后整体 push 一条
GraphCallResult，与单生产者直连 sink（on_inbound 即时 push）共用同一判据 + 同一出口。

策略：现有 e2e 只断言 transport.history 里到达 sink 的 ARRIVED 帧——那只证明信号到了
节点，**不证明 GraphCallResult 真进了 result queue**。bug 正好漏在这一段。故本测试直接
捕获 ctx.push_result 投递的 GraphCallResult。
"""
from __future__ import annotations

import contextlib
import io
import os
import unittest
from typing import Any, AsyncIterator, Dict, List

import omni_flow.control_flow.runtime.controller as ctrl_mod
from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import (
    EDGE_KIND_GC_FINISH, EDGE_KIND_GC_WAIT, build_static_plan,
)
from omni_flow.control_flow.runtime.testing.harness import run_graph
from omni_flow.control_flow.runtime.transport import GraphCallResult

_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build(graph_filename: str):
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


def _yield_once(out: Dict[str, Any]):
    async def _f(**ip) -> AsyncIterator[Dict[str, Any]]:
        yield dict(out)
    return _f


@contextlib.contextmanager
def _capture_results() -> "contextlib.AbstractContextManager[List[GraphCallResult]]":
    """捕获所有经 GraphCallContext.push_result 投给业务侧的 GraphCallResult。"""
    captured: List[GraphCallResult] = []
    orig = ctrl_mod.GraphCallContext.push_result

    async def _cap(self, result):
        captured.append(result)
        return await orig(self, result)

    ctrl_mod.GraphCallContext.push_result = _cap
    try:
        yield captured
    finally:
        ctrl_mod.GraphCallContext.push_result = orig


class TestStaticPlanGcSinkKind(unittest.TestCase):
    """gc_sink_kind 是结构化判据（源头 edge_kind），不依赖 or_group 名前缀。"""

    def test_sink_kind_derived_from_edge_kind(self):
        plan = _build("gc_sink_multi_producer.py")
        gc = "entry.graph_call.send_request"
        self.assertEqual(plan.gc_sink_kind(gc, "wait_0"), "wait")
        self.assertEqual(plan.gc_sink_kind(gc, "finish_0"), "finish")
        # 非 sink 组（graph_call 自身的 input_*、普通 interface 的 input_*）→ None
        self.assertIsNone(plan.gc_sink_kind(gc, "input_0"))
        self.assertIsNone(plan.gc_sink_kind("entry.interface.preprocess", "input_0"))
        # 真源头校验：wait_0/finish_0 的入边 edge_kind 正是 GC_WAIT/GC_FINISH
        self.assertTrue(
            all(e.kind == EDGE_KIND_GC_WAIT for e in plan.edges_into[(gc, "wait_0")]))
        self.assertTrue(
            all(e.kind == EDGE_KIND_GC_FINISH for e in plan.edges_into[(gc, "finish_0")]))

    def test_sink_groups_are_multi_producer_joins(self):
        # 前置确认：复现 bug 的必要条件——wait_0/finish_0 是多生产者 join → 有桶
        plan = _build("gc_sink_multi_producer.py")
        gc = "entry.graph_call.send_request"
        for g in ("wait_0", "finish_0"):
            self.assertEqual(len(plan.direct_predecessors(gc, g)), 2,
                             msg=f"{g} 应有 2 个生产者")
            self.assertTrue(plan.has_bucket(gc, g), msg=f"{g} 应是汇聚桶")


class TestGraphCallSinkNameMaps(unittest.IsolatedAsyncioTestCase):
    """wait/finish 出口字段映射必须按结果 kind 隔离并应用到业务结果。"""

    async def test_name_maps_are_kept_separately_and_applied(self):
        import tempfile

        src = '''
from omni_flow.control_flow.graph.graph_define import Graph, Placeholder, Role
entry = Role(); worker = Role(); req = Placeholder()
out, done = worker.run(inputs=[req])
entry._graph_call(
    name="send_request", inputs=[req], wait_outputs=[out], finish_flags=[done],
    wait_output_name_map={"out": "result"},
    finish_flag_name_map={"done": "finished"},
)
graph = Graph(roles=[entry, worker], global_parameters=[])
'''
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(src)
            path = f.name
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                plan = build_static_plan(GraphParser(path, cur_role=None).structured_graph)
        finally:
            os.unlink(path)

        gc = "entry.graph_call.send_request"
        self.assertEqual(plan.gc_sink_name_map(gc, "wait"), {"out": "result"})
        self.assertEqual(plan.gc_sink_name_map(gc, "finish"), {"done": "finished"})
        self.assertEqual(plan.gc_sink_name_map(gc, "error"), {})

        forward_fns = {
            gc: _yield_once({"req": "hello"}),
            "worker.interface.run": _yield_once({"out": "ok", "done": True}),
        }
        with _capture_results() as results:
            await run_graph(
                plan=plan, forward_fns=forward_fns,
                source_node=gc, payload={"req": "hello"}, timeout=5.0,
            )

        waits = [r for r in results if r.kind == "wait"]
        finishes = [r for r in results if r.kind == "finish"]
        self.assertEqual(waits[0].data, {"result": "ok"})
        self.assertEqual(finishes[0].data, {"finished": True})


class TestMultiProducerSinkPushesResult(unittest.IsolatedAsyncioTestCase):
    """Site C：多生产者 wait/finish join 桶 fire 后，结果必须 push 给 client。"""

    async def test_multi_producer_wait_and_finish_reach_client(self):
        plan = _build("gc_sink_multi_producer.py")
        forward_fns = {
            "entry.graph_call.send_request": _yield_once({"text": "hi"}),
            "entry.interface.preprocess": _yield_once({"a": "A", "b": "B"}),
            "llm.interface.branch_x": _yield_once({"x": "X", "x_done": True}),
            "llm.interface.branch_y": _yield_once({"y": "Y", "y_done": False}),
        }

        with _capture_results() as results:
            _, tracker = await run_graph(
                plan=plan, forward_fns=forward_fns,
                source_node="entry.graph_call.send_request",
                payload={"text": "hi"}, timeout=5.0,
            )

        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")

        waits = [r for r in results if r.kind == "wait"]
        finishes = [r for r in results if r.kind == "finish"]

        # 命门：修复前两个桶 fire 都走 _run_forward → 0-yield UNREACHABLE，
        # push_result 一次都不会被调 → 这里 len==0 → 断言失败。
        self.assertEqual(len(waits), 1,
                         msg=f"多生产者 wait_0 桶 fire 应 push 1 条 wait 结果，got {len(waits)}")
        self.assertEqual(len(finishes), 1,
                         msg=f"多生产者 finish_0 桶 fire 应 push 1 条 finish 结果，got {len(finishes)}")

        # 两个生产者的字段都应合并进同一条结果（join 语义）
        self.assertEqual(waits[0].data.get("x"), "X")
        self.assertEqual(waits[0].data.get("y"), "Y")
        self.assertEqual(finishes[0].data.get("x_done"), True)
        self.assertEqual(finishes[0].data.get("y_done"), False)
        # rid 应回填（client 据此对应请求）
        self.assertEqual(waits[0].rid, "gc1")


class TestSingleProducerSinkPushesResult(unittest.IsolatedAsyncioTestCase):
    """Site B 回归：单生产者直连 sink 仍在 on_inbound 即时 push（不退化）。"""

    async def test_single_producer_wait_and_finish_reach_client(self):
        plan = _build("simple_llm.py")
        # 前置确认：simple_llm 的 wait_0/finish_0 是单生产者（generate），无桶
        gc = "entry.graph_call.send_request"
        self.assertFalse(plan.has_bucket(gc, "wait_0"))
        self.assertFalse(plan.has_bucket(gc, "finish_0"))

        forward_fns = {
            "entry.graph_call.send_request": _yield_once({
                "text": "hello", "round_id": 7, "hash_id": 1,
                "prefix_len": 1, "max_new_tokens": 16,
            }),
            "llm.interface.get_embedding": _yield_once({
                "input_ids": [1, 2, 3], "text_emb": "EMB",
            }),
            "llm.interface.merge_input": _yield_once({
                "extend_len": 4, "new_paged_hash_ids": [1],
            }),
            "llm.interface.generate": _yield_once({
                "output_text": "world", "output_tokens": [9],
                "audio_tokens": None, "decode_finish": True, "step": 0,
            }),
        }

        with _capture_results() as results:
            _, tracker = await run_graph(
                plan=plan, forward_fns=forward_fns,
                source_node="entry.graph_call.send_request",
                payload={
                    "text": "hello", "round_id": 7, "hash_id": 1,
                    "prefix_len": 1, "max_new_tokens": 16,
                }, timeout=5.0,
            )

        self.assertTrue(tracker.is_gc_idle("gc1"))
        waits = [r for r in results if r.kind == "wait"]
        finishes = [r for r in results if r.kind == "finish"]
        self.assertEqual(len(waits), 1,
                         msg=f"单生产者 wait 应 push 1 条，got {len(waits)}")
        self.assertEqual(len(finishes), 1,
                         msg=f"单生产者 finish 应 push 1 条，got {len(finishes)}")
        self.assertEqual(waits[0].data.get("output_text"), "world")


if __name__ == "__main__":
    unittest.main()
