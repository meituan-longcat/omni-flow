"""ActivityTracker.finalize_status 单测 + reason 透传集成测试。

§4.4.6 reason 优先级：cancel > error > empty / dead_propagate > finish_normal
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import unittest

from omni_flow.control_flow.runtime.activity import ActivityTracker


class TestReasonPriority(unittest.IsolatedAsyncioTestCase):

    async def test_finalize_normal_when_no_reasons(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        self.assertEqual(t.finalize_status("g"), "finish_normal")

    async def test_finalize_empty_when_only_empty(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        t.record_reason("g", "empty")
        self.assertEqual(t.finalize_status("g"), "finish_empty")

    async def test_finalize_empty_when_dead_propagate(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        t.record_reason("g", "dead_propagate")
        self.assertEqual(t.finalize_status("g"), "finish_empty")

    async def test_finalize_error_overrides_empty(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        t.record_reason("g", "empty")
        t.record_reason("g", "error", error_payload={"traceback": "x"})
        self.assertEqual(t.finalize_status("g"), "error")
        self.assertEqual(t.get_error_payload("g"), {"traceback": "x"})

    async def test_finalize_cancel_overrides_all(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        t.record_reason("g", "empty")
        t.record_reason("g", "error", error_payload={"x": 1})
        t.record_reason("g", "cancel")
        self.assertEqual(t.finalize_status("g"), "cancelled")

    async def test_finalize_cancel_via_cancel_gc(self):
        """即使没显式 record_reason("cancel")，cancel_gc 也应让 finalize=cancelled。"""
        t = ActivityTracker()
        await t.bind_gc("g")
        t.record_reason("g", "error", error_payload={"x": 1})
        await t.cancel_gc("g")
        self.assertEqual(t.finalize_status("g"), "cancelled")

    async def test_first_error_payload_kept(self):
        """第一条 error_payload 不被后续覆盖。"""
        t = ActivityTracker()
        await t.bind_gc("g")
        t.record_reason("g", "error", error_payload={"first": True})
        t.record_reason("g", "error", error_payload={"second": True})
        self.assertEqual(t.get_error_payload("g"), {"first": True})

    async def test_cleanup_clears_reasons(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        t.record_reason("g", "error", error_payload={"e": 1})
        await t.cleanup_gc("g")
        self.assertEqual(t.finalize_status("g"), "finish_normal")
        self.assertIsNone(t.get_error_payload("g"))


# ============================================================================
# 集成：跑 simple_llm 让 generate 抛异常 → finalize=error
# ============================================================================

class TestErrorReasonInE2E(unittest.IsolatedAsyncioTestCase):

    async def test_generate_raises_collects_error_reason(self):
        from omni_flow.control_flow.graph.graph_parser import GraphParser
        from omni_flow.control_flow.graph.static_plan import build_static_plan
        from omni_flow.control_flow.runtime.testing.harness import run_graph

        td = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")
        path = os.path.join(td, "simple_llm.py")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gp = GraphParser(path, cur_role=None)
        plan = build_static_plan(gp.structured_graph)

        def make_echo(n):
            outs = sorted(plan.node_output_fields(n))
            async def f(**ip):
                yield {fn: f"v[{n}/{fn}]" for fn in outs}
            return f
        forward_fns = {n: make_echo(n) for n in plan.nodes}

        async def gen_raise(**ip):
            raise RuntimeError("simulated_error")
            yield  # noqa
        forward_fns["llm.interface.generate"] = gen_raise

        _, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node="entry.graph_call.send_request",
            payload={"text": "x", "round_id": 0, "hash_id": 0,
                     "prefix_len": 0, "max_new_tokens": 1},
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))
        # finalize 应是 error
        self.assertEqual(tracker.finalize_status("gc1"), "error")
        # error_payload 含 simulated_error
        ep = tracker.get_error_payload("gc1")
        self.assertIsNotNone(ep)
        self.assertIn("simulated_error", ep["error_msg"])


if __name__ == "__main__":
    unittest.main()
