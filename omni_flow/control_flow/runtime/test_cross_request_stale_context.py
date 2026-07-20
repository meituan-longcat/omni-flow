"""跨请求 stale-context 拦截回归测试。

复刻真机 bug：同一 server 进程先后跑两个**不同 gc_rid、不同 graph、但共用 interface
node key** 的 GC（模拟 HunyuanImage3 e2e 的 understand→generate，三图共用
``llm.interface.parse_request`` 等 node key），且**共用同一个 transport**。

旧实现 ``_local_handlers`` 只按 node key 索引、后注册覆盖、且 worker 端 ctx 从不清理，
导致先完成的 GC1 残留 handler 拦截后到的 GC2 帧——GC2 的出站帧被打成 GC1 的 gc_rid、
GC2 的活动登记在 GC1 名下，于是 GC2 提前判 idle、下游汇聚收不齐。

修复后 ``_local_handlers`` 按 ``(gc_rid, node)`` 索引，GC2 的帧只投给 GC2 自己的 ctx，
出站帧 gc_rid 恒为 GC2，GC2 正常完成。

另含 worker-ctx idle 清理（``_cleanup_idle_gc_contexts``）的单元测试。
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
from omni_flow.control_flow.runtime.controller import GraphCallContext
from omni_flow.control_flow.runtime.transport import (
    CtrlKind,
    FrameMessage,
    InMemoryTransport,
)


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")
_SOURCE = "entry.graph_call.send_request"


def _build_plan():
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


def _fake_inbound(gc_rid: str, graph_id: str, session_id: str) -> FrameMessage:
    return FrameMessage(
        gc_rid=gc_rid,
        graph_id=graph_id,
        from_node="__driver__",
        to_node=_SOURCE,
        or_group="input_0",
        slot_id="__driver__",
        activation_id="root_act",
        edge_kind="DATA_FORWARD",
        producer_yield_idx=0,
        ctrl_kind=CtrlKind.ARRIVED,
        seq_id=None,
        first_seq=None,
        diamond_roots=[],
        payload={"text": "x", "round_id": 0, "hash_id": 0,
                 "prefix_len": 0, "max_new_tokens": 1},
        session_id=session_id,
    )


class TestCrossRequestStaleContext(unittest.IsolatedAsyncioTestCase):

    async def test_second_gc_not_intercepted_by_first_residual_handlers(self):
        """共用 transport + 共用 node key：GC1 完成后残留 handler 不得拦截 GC2。"""
        plan = _build_plan()
        # 一个共享 transport（模拟同一 worker 进程内 _shared_transport）
        transport = InMemoryTransport()
        tracker = ActivityTracker()

        fwds1 = {n: _make_echo(plan, n) for n in plan.nodes}
        fwds2 = {n: _make_echo(plan, n) for n in plan.nodes}

        # ── GC1（understand 角色），跑到 idle，但**不**清理它的 handler ──
        # （忠实复刻 worker 端 _gc_contexts 懒建从不 unregister 的现实）
        await tracker.bind_gc("understand_gc")
        ctx1 = GraphCallContext(
            gc_rid="understand_gc", graph_id="gA", static_plan=plan,
            activity_tracker=tracker, transport=transport, forward_fns=fwds1,
        )
        await ctx1._node_controllers[_SOURCE]._dispatch_direct(
            _fake_inbound("understand_gc", "gA", "sessA")
        )
        await asyncio.wait_for(tracker.wait_gc_idle("understand_gc"), timeout=5.0)
        # GC1 完成；ctx1 的 handler 仍挂在 transport 上（故意不 unregister）
        self.assertTrue(transport.has_local_ctx("understand_gc", _SOURCE))

        # ── GC2（generate 角色），共用同一 transport + 同一组 node key ──
        await tracker.bind_gc("generate_gc")
        ctx2 = GraphCallContext(
            gc_rid="generate_gc", graph_id="gB", static_plan=plan,
            activity_tracker=tracker, transport=transport, forward_fns=fwds2,
        )
        before = len(transport.history)
        await ctx2._node_controllers[_SOURCE]._dispatch_direct(
            _fake_inbound("generate_gc", "gB", "sessB")
        )
        await asyncio.wait_for(tracker.wait_gc_idle("generate_gc"), timeout=5.0)

        gc2_frames = transport.history[before:]
        self.assertTrue(gc2_frames, "GC2 应产生出站帧")

        # 核心断言 1：GC2 触发后产生的**每一帧** gc_rid 都是 generate_gc，
        # 绝不能出现 understand_gc（出现即说明帧被 GC1 残留 ctx 截走、盖了旧 rid）。
        stale = [m for m in gc2_frames if m.gc_rid != "generate_gc"]
        self.assertEqual(
            stale, [],
            msg=f"GC2 出站帧混入了非 generate_gc 的 rid（stale-ctx 拦截）："
                f"{[(m.from_node, m.to_node, m.gc_rid) for m in stale]}",
        )

        # 核心断言 2：GC2 的活动登记在 generate_gc 名下、能正常跑到终点
        # （到达 graph_call sink：wait_/finish_ 组的 ARRIVED 帧）。
        sink_frames = [
            m for m in gc2_frames
            if m.ctrl_kind == CtrlKind.ARRIVED
            and (m.or_group.startswith("wait_") or m.or_group.startswith("finish_"))
        ]
        self.assertTrue(
            sink_frames,
            msg="GC2 未跑到 graph_call 出口（被提前判 idle / 下游汇聚未凑齐）",
        )

        # 核心断言 3：GC1 的 handler 仍在（证明 GC2 走的是自己的 (gc_rid,node) handler，
        # 而非把 GC1 的覆盖掉——按 node 索引的旧实现会覆盖）。
        self.assertTrue(transport.has_local_ctx("understand_gc", _SOURCE))
        self.assertTrue(transport.has_local_ctx("generate_gc", _SOURCE))

    async def test_same_gc_rejects_frame_from_different_graph(self):
        """GC 在入口绑定唯一 graph_id，跨图帧必须在节点入口 fail-fast。"""
        plan = _build_plan()
        transport = InMemoryTransport()
        tracker = ActivityTracker()
        await tracker.bind_gc("gc")
        ctx = GraphCallContext(
            gc_rid="gc", graph_id="graph_a", static_plan=plan,
            activity_tracker=tracker, transport=transport,
            forward_fns={n: _make_echo(plan, n) for n in plan.nodes},
        )

        wrong_graph_msg = _fake_inbound("gc", "graph_b", "sess")
        with self.assertRaisesRegex(RuntimeError, "graph scope violation"):
            await ctx._node_controllers[_SOURCE].on_inbound(wrong_graph_msg)

    async def test_handler_table_keyed_by_gc_rid_node(self):
        """两 GC 注册同名 node：handler 表按 (gc_rid, node) 隔离、互不覆盖。"""
        plan = _build_plan()
        transport = InMemoryTransport()
        tracker = ActivityTracker()

        await tracker.bind_gc("gc1")
        GraphCallContext(
            gc_rid="gc1", graph_id="g", static_plan=plan,
            activity_tracker=tracker, transport=transport,
            forward_fns={n: _make_echo(plan, n) for n in plan.nodes},
        )
        await tracker.bind_gc("gc2")
        GraphCallContext(
            gc_rid="gc2", graph_id="g", static_plan=plan,
            activity_tracker=tracker, transport=transport,
            forward_fns={n: _make_echo(plan, n) for n in plan.nodes},
        )

        # 同一 node key 在两个 gc_rid 下都注册了，互不覆盖
        for n in plan.nodes:
            self.assertTrue(transport.has_local_ctx("gc1", n), f"gc1 缺 {n}")
            self.assertTrue(transport.has_local_ctx("gc2", n), f"gc2 缺 {n}")

        # local_gc_rids 同时含两者
        self.assertEqual(transport.local_gc_rids(), {"gc1", "gc2"})


class _FakeRole:
    """最小 RoleImpl 替身，仅承载 _cleanup_idle_gc_contexts 所需的属性。"""

    def __init__(self, tracker, transport):
        import threading
        self.name = "fake"
        self._activity_tracker = tracker
        self._gc_contexts: Dict[str, Any] = {}
        self._gc_contexts_lock = threading.Lock()
        self._gc_context_idle_since: Dict[str, float] = {}
        self._gc_context_idle_ttl_sec = 30.0
        self._gc_runtime_loop = None  # None → 跳过 cleanup_gc 跨 loop 调度（单测无 loop）


class TestInMemoryTransportFlush(unittest.IsolatedAsyncioTestCase):
    """flush 必须等待由独立 task 发起的 in-flight handler。"""

    async def test_flush_waits_for_concurrent_send(self):
        transport = InMemoryTransport()
        handler_started = asyncio.Event()
        release_handler = asyncio.Event()
        handler_finished = False

        async def handler(_msg):
            nonlocal handler_finished
            handler_started.set()
            await release_handler.wait()
            handler_finished = True

        msg = _fake_inbound("gc_flush", "g", "s")
        transport.register_handler("gc_flush", _SOURCE, handler)
        send_task = asyncio.create_task(transport.send(msg))
        await handler_started.wait()

        flush_task = asyncio.create_task(transport.flush())
        await asyncio.sleep(0)
        self.assertFalse(flush_task.done())
        self.assertEqual(transport.inflight_count(), 1)

        release_handler.set()
        await flush_task
        await send_task
        self.assertTrue(handler_finished)
        self.assertEqual(transport.inflight_count(), 0)

    async def test_flush_waits_while_send_is_delayed(self):
        transport = InMemoryTransport(delay_fn=lambda _msg: 0.05)
        handler_finished = False

        async def handler(_msg):
            nonlocal handler_finished
            handler_finished = True

        msg = _fake_inbound("gc_delayed_flush", "g", "s")
        transport.register_handler("gc_delayed_flush", _SOURCE, handler)
        send_task = asyncio.create_task(transport.send(msg))
        # 让 send 进入 delay 阶段；此时 handler 尚未执行，但消息已是 pending send。
        await asyncio.sleep(0)

        await transport.flush()
        await send_task
        self.assertTrue(handler_finished)
        self.assertEqual(transport.inflight_count(), 0)


class TestWorkerCtxIdleCleanup(unittest.IsolatedAsyncioTestCase):
    """worker 端 _gc_contexts idle 回收（修泄漏）的单元测试。"""

    def _make(self):
        from omni_flow.control_flow.roles.role import RoleImpl
        plan = _build_plan()
        transport = InMemoryTransport()
        tracker = ActivityTracker()
        fake = _FakeRole(tracker, transport)
        # 绑定真实方法到替身
        fake._cleanup_idle_gc_contexts = RoleImpl._cleanup_idle_gc_contexts.__get__(fake)
        return fake, plan, transport, tracker

    async def test_idle_ctx_reclaimed_after_ttl(self):
        fake, plan, transport, tracker = self._make()
        await tracker.bind_gc("gc_idle")
        ctx = GraphCallContext(
            gc_rid="gc_idle", graph_id="g", static_plan=plan,
            activity_tracker=tracker, transport=transport,
            forward_fns={n: _make_echo(plan, n) for n in plan.nodes},
        )
        fake._gc_contexts["gc_idle"] = ctx
        # ctx 注册了 handler
        self.assertTrue(transport.has_local_ctx("gc_idle", _SOURCE))

        # 第一次扫描：gc 已 idle（无活动），但首次见 idle、未超 TTL → 不清，仅记 since
        fake._cleanup_idle_gc_contexts()
        self.assertIn("gc_idle", fake._gc_contexts)
        self.assertIn("gc_idle", fake._gc_context_idle_since)

        # 把首次 idle 时刻前移，模拟连续 idle 超过 TTL
        fake._gc_context_idle_since["gc_idle"] -= (fake._gc_context_idle_ttl_sec + 1)

        # 第二次扫描：超 TTL → 回收（pop ctx + 摘 handler）
        fake._cleanup_idle_gc_contexts()
        self.assertNotIn("gc_idle", fake._gc_contexts)
        self.assertFalse(transport.has_local_ctx("gc_idle", _SOURCE))
        self.assertNotIn("gc_idle", fake._gc_context_idle_since)

    async def test_busy_ctx_not_reclaimed(self):
        fake, plan, transport, tracker = self._make()
        await tracker.bind_gc("gc_busy")
        ctx = GraphCallContext(
            gc_rid="gc_busy", graph_id="g", static_plan=plan,
            activity_tracker=tracker, transport=transport,
            forward_fns={n: _make_echo(plan, n) for n in plan.nodes},
        )
        fake._gc_contexts["gc_busy"] = ctx

        # 注册一个活动让 gc 非 idle
        from omni_flow.control_flow.runtime.activity import ActivityKey
        await tracker.register(ActivityKey(
            gc_rid="gc_busy", owner_node=_SOURCE, activation_id="a",
        ))
        self.assertFalse(tracker.is_gc_idle("gc_busy"))

        # 即使把 idle-since 前移，非 idle 也不该被回收（且不该留 idle-since 记录）
        fake._gc_context_idle_since["gc_busy"] = 0.0
        fake._cleanup_idle_gc_contexts()
        self.assertIn("gc_busy", fake._gc_contexts)
        self.assertTrue(transport.has_local_ctx("gc_busy", _SOURCE))
        self.assertNotIn("gc_busy", fake._gc_context_idle_since)


if __name__ == "__main__":
    unittest.main()
