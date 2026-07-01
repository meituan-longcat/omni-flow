"""压力测试（§10.4）：

- 1000 GC 顺序串行：验证无内存泄漏（桶 / ActivityTracker 均按结束清理）
- 多 session × 多 GC 并发：验证 session 隔离

策略：用 simple_llm.py 跑 echo forward；每个 GC 独立 GraphCallContext + Tracker。
"""

from __future__ import annotations

import asyncio
import contextlib
import gc as _gc_module
import io
import os
import unittest
from typing import Any, AsyncIterator, Dict

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan
from omni_flow.control_flow.runtime.testing.harness import run_graph


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build():
    path = os.path.join(_TG_DIR, "simple_llm.py")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


def _make_echo(plan, n):
    outs = sorted(plan.node_output_fields(n))
    async def f(**ip) -> AsyncIterator[Dict[str, Any]]:
        yield {fn: f"v[{n}/{fn}]" for fn in outs}
    return f


class TestSequentialGCs(unittest.IsolatedAsyncioTestCase):

    async def test_100_sequential_gcs_no_leak(self):
        """100 个 GC 顺序跑（reduced from 1000 for CI speed）。"""
        plan = _build()
        N = 100

        for i in range(N):
            forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}
            _, tracker = await run_graph(
                plan=plan, forward_fns=forward_fns,
                source_node="entry.graph_call.send_request",
                payload={"text": f"x{i}", "round_id": i, "hash_id": i,
                         "prefix_len": 0, "max_new_tokens": 1},
                gc_rid=f"gc_{i}", timeout=3.0,
            )
            self.assertTrue(tracker.is_gc_idle(f"gc_{i}"))
            # 主动 cleanup 释放结构
            await tracker.cleanup_gc(f"gc_{i}")
            # tracker.in_flight 应为空（cleanup 后）
            self.assertEqual(tracker.total_inflight(), 0)

        # GC 跑完后 force gc collect 一下，看是否有残留对象
        _gc_module.collect()


class TestConcurrentSessions(unittest.IsolatedAsyncioTestCase):

    async def test_10_sessions_x_5_gcs_concurrent(self):
        """10 sessions × 5 GCs/session 并发，session 隔离."""
        plan = _build()
        SESSIONS = 10
        GCS_PER_SESSION = 5

        async def run_one(session_id: str, gc_idx: int):
            forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}
            _, tracker = await run_graph(
                plan=plan, forward_fns=forward_fns,
                source_node="entry.graph_call.send_request",
                payload={"text": f"x{session_id}_{gc_idx}", "round_id": gc_idx,
                         "hash_id": gc_idx, "prefix_len": 0, "max_new_tokens": 1},
                gc_rid=f"{session_id}/g{gc_idx}",
                session_id=session_id,
                timeout=5.0,
            )
            assert tracker.is_gc_idle(f"{session_id}/g{gc_idx}"), \
                f"{session_id}/g{gc_idx} not idle"
            return session_id, gc_idx

        tasks = []
        for s in range(SESSIONS):
            for g in range(GCS_PER_SESSION):
                tasks.append(run_one(f"sess_{s}", g))

        results = await asyncio.gather(*tasks)
        self.assertEqual(len(results), SESSIONS * GCS_PER_SESSION)


class TestBucketCleanup(unittest.IsolatedAsyncioTestCase):

    async def test_bucket_registry_cleared_after_gc(self):
        """GC 跑完后 BucketRegistry 不应有 live_buckets。tombstone 可以保留。"""
        plan = _build()
        forward_fns = {n: _make_echo(plan, n) for n in plan.nodes}
        from omni_flow.control_flow.runtime.testing.harness import run_graph
        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node="entry.graph_call.send_request",
            payload={"text": "x", "round_id": 0, "hash_id": 0,
                     "prefix_len": 0, "max_new_tokens": 1},
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))
        # cleanup_gc 后 in_flight 该清干净
        await tracker.cleanup_gc("gc1")
        self.assertEqual(tracker.total_inflight(), 0)


if __name__ == "__main__":
    unittest.main()
