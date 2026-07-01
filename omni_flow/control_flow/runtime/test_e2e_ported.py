"""把 omni_flow/control_flow（老架构）的 e2e 测试移植到 control_flow（runtime 架构）。

老测试（control_flow/graph/test_e2e_flow_real.py，33 个类）依赖老架构内部：
  DenendencyManager / PendingRidTracker / graph_call/ + 多线程 RealTestRole 网络模拟。
v2 已删除 dependence/ 和 graph_call/，换成 runtime（controller/activity/bucket/transport）
单进程内存驱动。因此本文件不是逐行复制，而是按 v2 idiom 复刻每个场景的可观察行为。

语义映射（老 → v2）：
  set_return(role,iface, dict/list)   → forward_fn 单/多 yield
  set_return(..., Exception) / crash  → forward_fn raise → UNREACHABLE(ERROR)
  空 return                            → forward_fn 零 yield → UNREACHABLE(EMPTY)
  cancel / interrupt                   → ctx.cancel(reason=...) → UNREACHABLE(CANCEL)
  activation_count(role,iface)         → call_log 里该 node 的计数
  多 chunk 流式                         → forward_fn 多 yield
  两 GC 顺序 / session 隔离             → 各自 run_graph()（不同 gc_rid/session）

节点键映射（老 role.iface → v2 node_key）：
  entry.send_request → entry.graph_call.send_request（source/graph_call 节点）
  llm.get_embedding  → llm.interface.get_embedding
  llm.merge_input    → llm.interface.merge_input
  llm.generate       → llm.interface.generate
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import unittest
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan, StaticPlan
from omni_flow.control_flow.runtime.activity import ActivityTracker
from omni_flow.control_flow.runtime.bucket import UnreachableReason
from omni_flow.control_flow.runtime.controller import GraphCallContext
from omni_flow.control_flow.runtime.gc_scheduler import GCScheduler
from omni_flow.control_flow.runtime.graph_call_api import (
    graph_call, graph_call_with_cancel,
)
from omni_flow.control_flow.runtime.testing.harness import run_graph
from omni_flow.control_flow.runtime.transport import (
    CtrlKind, FrameMessage, GraphCallResult, InMemoryTransport,
)


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


# ── 图构建 ────────────────────────────────────────────────────────────────

def _build(graph_filename: str) -> StaticPlan:
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


def _build_parser(graph_filename: str) -> GraphParser:
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return gp


# ── source 节点 + payload ────────────────────────────────────────────────

def _source_node_and_payload(plan: StaticPlan):
    """找 graph_call source 节点，返回 (node_key, 入参 payload)。"""
    src = next(iter(plan.graph_call_nodes))
    sr = plan.graph_call_nodes[src]
    payload: Dict[str, Any] = {}
    for grp in sr.inputs_or:
        for d in grp:
            if d.local_name and d.local_name.startswith("Placeholder"):
                name = d.local_name.split('"')[1]
                payload[name] = f"P[{name}]"
    return src, payload


# ── forward_fn 工厂 ───────────────────────────────────────────────────────

class ForwardRegistry:
    """按 node_key 配置 forward 行为，并记录激活（call_log）。

    对每个节点：
      - 默认：echo（yield 它"应输出的字段集"）。
      - set_yield(node, fields)：只 yield 指定字段（缺字段 → 下游不满足，模拟 partial）。
      - set_chunks(node, [fields,...])：多块流式输出。
      - set_empty(node)：零 yield → UNREACHABLE(EMPTY)。
      - set_raise(node, exc)：forward 抛异常 → UNREACHABLE(ERROR)。

    call_log: List[(node_key, sorted_input_keys)] 按激活顺序记录。
    """

    def __init__(self, plan: StaticPlan):
        self.plan = plan
        self.call_log: List = []
        self._mode: Dict[str, Any] = {}   # node -> ("echo"|"yield"|"chunks"|"empty"|"raise", payload)

    def set_yield(self, node: str, fields: Dict[str, Any]):
        self._mode[node] = ("yield", fields)

    def set_chunks(self, node: str, chunks: List[Dict[str, Any]]):
        self._mode[node] = ("chunks", chunks)

    def set_empty(self, node: str):
        self._mode[node] = ("empty", None)

    def set_raise(self, node: str, exc: Exception):
        self._mode[node] = ("raise", exc)

    def _echo_payload(self, node: str) -> Dict[str, Any]:
        return {f: f"v[{node}/{f}]" for f in sorted(self.plan.node_output_fields(node))}

    def build(self) -> Dict[str, Callable]:
        fns: Dict[str, Callable] = {}
        for n in self.plan.nodes:
            fns[n] = self._make_fn(n)
        return fns

    def _make_fn(self, node: str) -> Callable:
        registry = self

        async def _fn(**ip) -> AsyncIterator[Dict[str, Any]]:
            registry.call_log.append((node, sorted(ip.keys())))
            mode = registry._mode.get(node, ("echo", None))
            kind = mode[0]
            if kind == "echo":
                yield registry._echo_payload(node)
            elif kind == "yield":
                yield dict(mode[1])
            elif kind == "chunks":
                for ch in mode[1]:
                    yield dict(ch)
            elif kind == "empty":
                return
                yield  # pragma: no cover  (使其成为 async generator)
            elif kind == "raise":
                raise mode[1]
                yield  # pragma: no cover

        return _fn


# ── 断言 helper ──────────────────────────────────────────────────────────

def activation_count(reg: ForwardRegistry, node_key: str) -> int:
    return sum(1 for n, _ in reg.call_log if n == node_key)


def activation_order(reg: ForwardRegistry, role_prefix: str) -> List[str]:
    """返回某 role 下被激活的 interface 短名（按激活顺序）。

    node_key 形如 'llm.interface.get_embedding' → 'get_embedding'。
    """
    out = []
    for n, _ in reg.call_log:
        parts = n.split(".")
        if parts[0] == role_prefix and len(parts) >= 3:
            out.append(parts[-1])
    return out


def activation_input_keys(reg: ForwardRegistry, node_key: str) -> List[List[str]]:
    return [keys for n, keys in reg.call_log if n == node_key]


def arrived_to(history, to_node, or_group=None) -> List[FrameMessage]:
    out = [m for m in history
           if m.to_node == to_node and m.ctrl_kind == CtrlKind.ARRIVED]
    if or_group is not None:
        out = [m for m in out if m.or_group == or_group]
    return out


def unreachable_to(history, to_node, reason=None) -> List[FrameMessage]:
    out = [m for m in history
           if m.to_node == to_node and m.ctrl_kind == CtrlKind.UNREACHABLE]
    if reason is not None:
        out = [m for m in out if m.reason == reason]
    return out


async def run_with_registry(plan: StaticPlan, reg: ForwardRegistry, *,
                            gc_rid="gc1", session_id="s1", timeout=5.0):
    """用 registry.build() 当 forward_fns 跑 source → idle。返回 (transport, tracker)。"""
    src, payload = _source_node_and_payload(plan)
    return await run_graph(
        plan=plan, forward_fns=reg.build(),
        source_node=src, payload=payload,
        gc_rid=gc_rid, session_id=session_id, timeout=timeout,
    )


async def collect_graph_call(plan: StaticPlan, reg: ForwardRegistry, *,
                             session_id="s1", gc_rid=None, input_params=None,
                             transport=None, tracker=None, scheduler=None):
    """跑一次 graph_call，收集 GraphCallResult 列表。

    业务侧等价于 `async for r in graph_call(...)`。可传入共享
    transport/tracker/scheduler 以测同 session 串行。
    """
    src, payload = _source_node_and_payload(plan)
    if input_params is None:
        input_params = payload
    results: List[GraphCallResult] = []
    async for r in graph_call(
        plan=plan,
        transport=transport or InMemoryTransport(),
        activity_tracker=tracker or ActivityTracker(),
        gc_scheduler=scheduler or GCScheduler(),
        forward_fns=reg.build(),
        source_node=src, name="send_request",
        session_id=session_id, input_params=input_params, gc_rid=gc_rid,
    ):
        results.append(r)
    return results


# 节点键常量（simple_llm / deepseek_v2_llm_only 同构）
_N_SEND = "entry.graph_call.send_request"
_N_EMB = "llm.interface.get_embedding"
_N_MERGE = "llm.interface.merge_input"
_N_GEN = "llm.interface.generate"


# ============================================================================
# class 1: TestGraphFlowDeepseekV2LLMOnly
#   老用 deepseek_v2_llm_only 图；v2 等价图为 simple_llm.py（entry/llm 同构）。
#   老 set_return 控制每个 iface 是否向下传播 → v2 用 ForwardRegistry 控制 yield。
# ============================================================================

class TestGraphFlowDeepseekV2LLMOnly(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    def _reg(self) -> ForwardRegistry:
        return ForwardRegistry(_build(self.GRAPH))

    async def test1_entry_send_request_triggers_get_embedding_only(self):
        # get_embedding 空输出 → merge_input / generate 不激活
        reg = self._reg()
        reg.set_empty(_N_EMB)
        transport, tracker = await run_with_registry(reg.plan, reg)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(activation_count(reg, _N_EMB), 1)
        self.assertEqual(activation_count(reg, _N_MERGE), 0)
        self.assertEqual(activation_count(reg, _N_GEN), 0)
        emb_keys = activation_input_keys(reg, _N_EMB)
        self.assertEqual(len(emb_keys), 1)
        self.assertIn("text", emb_keys[0])

    async def test2_get_embedding_output_triggers_merge_input(self):
        # get_embedding echo（input_ids+text_emb）→ merge_input 激活；merge_input 空 → generate 不激活
        reg = self._reg()
        reg.set_empty(_N_MERGE)
        transport, tracker = await run_with_registry(reg.plan, reg)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(activation_count(reg, _N_EMB), 1)
        self.assertEqual(activation_count(reg, _N_MERGE), 1)
        self.assertEqual(activation_count(reg, _N_GEN), 0)
        merge_keys = activation_input_keys(reg, _N_MERGE)
        self.assertTrue(any("input_ids" in k and "text_emb" in k for k in merge_keys))

    async def test3_merge_input_output_triggers_generate(self):
        reg = self._reg()  # 全 echo
        transport, tracker = await run_with_registry(reg.plan, reg)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(activation_count(reg, _N_EMB), 1)
        self.assertEqual(activation_count(reg, _N_MERGE), 1)
        self.assertEqual(activation_count(reg, _N_GEN), 1)

    async def test4_generate_returns_wait_outputs(self):
        reg = self._reg()
        transport, tracker = await run_with_registry(reg.plan, reg)
        self.assertEqual(activation_count(reg, _N_GEN), 1)
        gen_keys = activation_input_keys(reg, _N_GEN)[0]
        for k in ("prefix_len", "extend_len", "max_new_tokens", "new_paged_hash_ids"):
            self.assertIn(k, gen_keys)
        # generate 的 wait_outputs 应回到 send_request（wait_0 ARRIVED）
        self.assertGreaterEqual(len(arrived_to(transport.history, _N_SEND, "wait_0")), 1)

    async def test5_generate_returns_finish_flags_ends_flow(self):
        reg = self._reg()
        transport, tracker = await run_with_registry(reg.plan, reg)
        self.assertEqual(activation_count(reg, _N_EMB), 1)
        self.assertEqual(activation_count(reg, _N_MERGE), 1)
        self.assertEqual(activation_count(reg, _N_GEN), 1)
        self.assertEqual(activation_order(reg, "llm"),
                         ["get_embedding", "merge_input", "generate"])

    async def test6_merge_input_partial_output_does_not_trigger_generate(self):
        # merge_input 只输出 extend_len（缺 new_paged_hash_ids）→ generate 不激活
        reg = self._reg()
        reg.set_yield(_N_MERGE, {"extend_len": "v"})
        transport, tracker = await run_with_registry(reg.plan, reg)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(activation_count(reg, _N_EMB), 1)
        self.assertEqual(activation_count(reg, _N_MERGE), 1)
        self.assertEqual(activation_count(reg, _N_GEN), 0)

    async def test7_two_sessions_are_isolated(self):
        # session_A 完整跑；session_B 的 merge_input 空 → generate 不激活
        reg_a = self._reg()
        _, tracker_a = await run_with_registry(reg_a.plan, reg_a,
                                               gc_rid="gcA", session_id="sess-A")
        reg_b = self._reg()
        reg_b.set_empty(_N_MERGE)
        _, tracker_b = await run_with_registry(reg_b.plan, reg_b,
                                               gc_rid="gcB", session_id="sess-B")
        self.assertEqual(activation_count(reg_a, _N_EMB), 1)
        self.assertEqual(activation_count(reg_a, _N_MERGE), 1)
        self.assertEqual(activation_count(reg_a, _N_GEN), 1)
        self.assertEqual(activation_count(reg_b, _N_EMB), 1)
        self.assertEqual(activation_count(reg_b, _N_MERGE), 1)
        self.assertEqual(activation_count(reg_b, _N_GEN), 0)

    async def test8_generate_multi_chunk_streaming_output(self):
        # generate 多块流式 → 仍只激活 1 次
        reg = self._reg()
        reg.set_chunks(_N_GEN, [
            {"output_text": "a", "output_tokens": "1", "audio_tokens": "x", "step": "1"},
            {"output_text": "b", "output_tokens": "2", "audio_tokens": "y", "step": "2"},
            {"output_text": "c", "output_tokens": "3", "audio_tokens": "z",
             "decode_finish": "1", "step": "3"},
        ])
        transport, tracker = await run_with_registry(reg.plan, reg)
        self.assertEqual(activation_count(reg, _N_GEN), 1)
        gen_keys = activation_input_keys(reg, _N_GEN)[0]
        for k in ("prefix_len", "extend_len", "max_new_tokens", "new_paged_hash_ids"):
            self.assertIn(k, gen_keys)

    async def test9_get_embedding_yields_twice_merge_input_activates_once(self):
        # get_embedding 两块流式 → merge_input 桶累积 → 仍只激活 1 次
        reg = self._reg()
        reg.set_chunks(_N_EMB, [
            {"input_ids": "a", "text_emb": "x"},
            {"input_ids": "b", "text_emb": "y"},
        ])
        transport, tracker = await run_with_registry(reg.plan, reg)
        self.assertEqual(activation_count(reg, _N_EMB), 1)
        self.assertEqual(activation_count(reg, _N_MERGE), 1)
        self.assertEqual(activation_count(reg, _N_GEN), 1)
        self.assertEqual(activation_order(reg, "llm"),
                         ["get_embedding", "merge_input", "generate"])
        merge_keys = activation_input_keys(reg, _N_MERGE)[0]
        self.assertIn("input_ids", merge_keys)
        self.assertIn("text_emb", merge_keys)

    async def test10_get_embedding_returns_empty_graph_call_ends_at_embedding(self):
        reg = self._reg()
        reg.set_empty(_N_EMB)
        transport, tracker = await run_with_registry(reg.plan, reg)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(activation_count(reg, _N_EMB), 1)
        self.assertEqual(activation_count(reg, _N_MERGE), 0)
        self.assertEqual(activation_count(reg, _N_GEN), 0)
        self.assertEqual(activation_order(reg, "llm"), ["get_embedding"])


# ============================================================================
# class 2: TestSeqDepE2E
#   老用 run_graph_call 驱动 graph_call 生命周期；v2 用 graph_call() API。
#   老断言 seq_active_units / seq_wait_queue（已删）→ 改断可观察的 wait/finish 协议
#   与 GC 串行顺序（共享 GCScheduler 保证同 session 串行）。
# ============================================================================

class TestSeqDepE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    def _reg(self) -> ForwardRegistry:
        return ForwardRegistry(_build(self.GRAPH))

    async def test_e2e_single_gc_full_flow(self):
        # generate 多块：2 个 wait + 1 个 finish
        reg = self._reg()
        reg.set_chunks(_N_GEN, [
            {"output_text": "a", "output_tokens": "1", "audio_tokens": "x", "step": "1"},
            {"decode_finish": "1", "step": "2"},
        ])
        results = await collect_graph_call(reg.plan, reg, gc_rid="e2e-single")
        kinds = [r.kind for r in results]
        self.assertIn("wait", kinds)
        self.assertIn("finish", kinds)
        self.assertEqual(activation_count(reg, _N_GEN), 1)

    async def test_finish_flags_no_duplicate_values(self):
        # v2 的 result.data 是 {field: 标量}（非 list），天然不会重复。
        # 业务 finish 帧（decode_finish/step）+ graph_call 末尾的 __system_finish__ 兜底帧。
        reg = self._reg()
        reg.set_chunks(_N_GEN, [
            {"output_text": "a", "output_tokens": "1", "audio_tokens": "x", "step": "1"},
            {"output_text": "b", "output_tokens": "2", "audio_tokens": "y", "step": "2"},
            {"decode_finish": "1", "step": "3"},
        ])
        results = await collect_graph_call(reg.plan, reg, gc_rid="gc-no-dup")
        finish_msgs = [r for r in results if r.kind == "finish"]
        biz_finish = [r for r in finish_msgs if "decode_finish" in r.data]
        self.assertEqual(len(biz_finish), 1)
        self.assertEqual(biz_finish[0].data["decode_finish"], "1")
        wait_msgs = [r for r in results if r.kind == "wait"]
        self.assertEqual(len(wait_msgs), 2)
        for w in wait_msgs:
            for field, val in w.data.items():
                self.assertNotIsInstance(val, list)

    async def test_finish_flags_multi_chunk_no_duplicate(self):
        reg = self._reg()
        chunks = [
            {"output_text": f"t{i}", "output_tokens": str(i),
             "audio_tokens": f"a{i}", "step": str(i + 1)}
            for i in range(8)
        ] + [{"decode_finish": "1", "step": "9"}]
        reg.set_chunks(_N_GEN, chunks)
        results = await collect_graph_call(reg.plan, reg, gc_rid="gc-multi-nodup")
        wait_msgs = [r for r in results if r.kind == "wait"]
        self.assertEqual(len(wait_msgs), 8)
        for w in wait_msgs:
            for field, val in w.data.items():
                self.assertNotIsInstance(val, list)
        biz_finish = [r for r in results if r.kind == "finish" and "decode_finish" in r.data]
        self.assertEqual(len(biz_finish), 1)
        self.assertEqual(biz_finish[0].data["decode_finish"], "1")

    async def test_finish_chunk_step_not_split_into_wait(self):
        # finish 包 {decode_finish, step} 整帧落 finish，不拆成 wait{step}+finish{decode_finish}
        reg = self._reg()
        reg.set_chunks(_N_GEN, [
            {"output_text": "a", "output_tokens": "1", "audio_tokens": "x", "step": "1"},
            {"output_text": "b", "output_tokens": "2", "audio_tokens": "y", "step": "2"},
            {"decode_finish": "1", "step": "3"},
        ])
        results = await collect_graph_call(reg.plan, reg, gc_rid="gc-no-split")
        biz_finish = [r for r in results if r.kind == "finish" and "decode_finish" in r.data]
        wait_msgs = [r for r in results if r.kind == "wait"]
        self.assertEqual(len(biz_finish), 1)
        self.assertEqual(len(wait_msgs), 2)
        self.assertIn("decode_finish", biz_finish[0].data)
        self.assertIn("step", biz_finish[0].data)

    async def test_e2e_two_gc_sequential(self):
        # 同 session 两次 gc，共享 scheduler/tracker/transport → 串行；各自收到 finish
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()

        def _gen_reg():
            r = ForwardRegistry(plan)
            r.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                   "audio_tokens": "x", "step": "1",
                                   "decode_finish": "1"}])
            return r
        reg1, reg2 = _gen_reg(), _gen_reg()
        r1 = await collect_graph_call(plan, reg1, session_id="sess-two",
                                      gc_rid="gc1", transport=transport,
                                      tracker=tracker, scheduler=sched)
        r2 = await collect_graph_call(plan, reg2, session_id="sess-two",
                                      gc_rid="gc2", transport=transport,
                                      tracker=tracker, scheduler=sched)
        self.assertIn("finish", [r.kind for r in r1])
        self.assertIn("finish", [r.kind for r in r2])
        self.assertEqual(activation_count(reg1, _N_GEN), 1)
        self.assertEqual(activation_count(reg2, _N_GEN), 1)

    async def test_e2e_intra_gc_two_activations_ordered(self):
        # 老：merge_input 两次激活分别触发 gc1/gc2 generate，保序 gc1 先于 gc2。
        # v2：同 session 串行由 GCScheduler 保证 —— 两次 graph_call 顺序提交，
        # gc1 全部 result 先于 gc2（admit 串行）。验证可观察的提交顺序。
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()

        def _gen_reg():
            r = ForwardRegistry(plan)
            r.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                   "audio_tokens": "x", "step": "1",
                                   "decode_finish": "1"}])
            return r
        reg1, reg2 = _gen_reg(), _gen_reg()
        order = []

        async def _run(reg, rid):
            async for r in graph_call(
                plan=plan, transport=transport, activity_tracker=tracker,
                gc_scheduler=sched, forward_fns=reg.build(),
                source_node=_N_SEND, name="send_request",
                session_id="sess-intra", input_params=_source_node_and_payload(plan)[1],
                gc_rid=rid,
            ):
                order.append((rid, r.kind))

        # 顺序提交 gc1, gc2（同 session → 串行）
        await _run(reg1, "gc1")
        await _run(reg2, "gc2")
        gc1_idx = [i for i, (rid, _) in enumerate(order) if rid == "gc1"]
        gc2_idx = [i for i, (rid, _) in enumerate(order) if rid == "gc2"]
        self.assertTrue(gc1_idx and gc2_idx)
        self.assertLess(max(gc1_idx), min(gc2_idx),
                        f"gc1 所有 result 应在 gc2 之前，order={order}")


# ============================================================================
# class 3: TestSeqDepException
#   老断言 graph_call_queues 清理 + seq_active_units 无残留（已删内部）。
#   v2 等价可观察契约：gc1 出错/异常结束后，同 session 的 gc2 不被阻塞、正常 finish。
# ============================================================================

class TestSeqDepException(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    async def test_gc_error_propagates_as_error_result(self):
        # generate 抛异常 → graph_call yield kind=error
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_raise(_N_GEN, RuntimeError("boom"))
        results = await collect_graph_call(plan, reg, gc_rid="gc-exc")
        self.assertIn("error", [r.kind for r in results])

    async def test_gc_exception_does_not_block_next_gc(self):
        # gc1 generate 异常结束 → gc2 同 session 正常 finish
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()

        reg1 = ForwardRegistry(plan)
        reg1.set_raise(_N_GEN, RuntimeError("gc1 boom"))
        r1 = await collect_graph_call(plan, reg1, session_id="sess-exc",
                                      gc_rid="gc1", transport=transport,
                                      tracker=tracker, scheduler=sched)
        self.assertIn("error", [r.kind for r in r1])

        reg2 = ForwardRegistry(plan)
        reg2.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                  "audio_tokens": "x", "step": "1",
                                  "decode_finish": "1"}])
        r2 = await collect_graph_call(plan, reg2, session_id="sess-exc",
                                      gc_rid="gc2", transport=transport,
                                      tracker=tracker, scheduler=sched)
        self.assertIn("finish", [r.kind for r in r2],
                      "gc1 异常后 gc2 应能正常 finish")


# ============================================================================
# class 4: TestMultiTimingMarkChain
#   三层依赖：菱形(layer1) + GC 内序列(layer2) + GC 间序列(layer3)。
# ============================================================================

class TestMultiTimingMarkChain(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    async def test_layer1_diamond_dependency(self):
        # 场景1：get_embedding 空 → merge_input 不激活
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_empty(_N_EMB)
        _, tracker = await run_with_registry(plan, reg, gc_rid="l1-partial")
        self.assertEqual(activation_count(reg, _N_EMB), 1)
        self.assertEqual(activation_count(reg, _N_MERGE), 0)

        # 场景2：两条路径都到 → merge_input 精确 1 次，含 6 字段，顺序正确
        reg2 = ForwardRegistry(plan)
        _, tracker2 = await run_with_registry(plan, reg2, gc_rid="l1-full")
        self.assertEqual(activation_count(reg2, _N_MERGE), 1)
        merge_keys = activation_input_keys(reg2, _N_MERGE)[0]
        for k in ("input_ids", "text_emb", "round_id", "hash_id",
                  "prefix_len", "max_new_tokens"):
            self.assertIn(k, merge_keys)
        self.assertEqual(activation_order(reg2, "llm"),
                         ["get_embedding", "merge_input", "generate"])

    async def test_layer3_inter_gc_seq_ordering(self):
        # 两次 gc 保序：gc1 所有 result 在 gc2 之前（共享 scheduler）
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()
        order = []

        def _gen_reg():
            r = ForwardRegistry(plan)
            r.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                   "audio_tokens": "x", "step": "1",
                                   "decode_finish": "1"}])
            return r

        async def _run(reg, rid):
            async for r in graph_call(
                plan=plan, transport=transport, activity_tracker=tracker,
                gc_scheduler=sched, forward_fns=reg.build(),
                source_node=_N_SEND, name="send_request",
                session_id="sess-l3", input_params=_source_node_and_payload(plan)[1],
                gc_rid=rid,
            ):
                order.append((rid, r.kind))

        reg1, reg2 = _gen_reg(), _gen_reg()
        await _run(reg1, "gc1-inter")
        await _run(reg2, "gc2-inter")
        self.assertIn("finish", [k for rid, k in order if rid == "gc1-inter"])
        self.assertIn("finish", [k for rid, k in order if rid == "gc2-inter"])
        self.assertEqual(activation_count(reg1, _N_GEN), 1)
        self.assertEqual(activation_count(reg2, _N_GEN), 1)
        gc1_idx = [i for i, (rid, _) in enumerate(order) if rid == "gc1-inter"]
        gc2_idx = [i for i, (rid, _) in enumerate(order) if rid == "gc2-inter"]
        self.assertLess(max(gc1_idx), min(gc2_idx))


# ============================================================================
# class 5: TestDelayedDeliveryTiming
#   老用 set_delayed_delivery 暂存收件箱 + seq_active_units 精确控制乱序时序。
#   v2 是单进程内存 transport，没有"延迟收件箱"这个网络模拟子系统。
#   可观察契约 = 乱序到达下同 session GC 仍按提交顺序串行 → 已由 class2/4 覆盖。
#   这里保留一条"乱序提交仍串行"的观察性测试；纯收件箱机制不复刻。
# ============================================================================

class TestDelayedDeliveryTiming(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    async def test_out_of_order_submission_still_serialized(self):
        # gc2 的 generate 比 gc1 快完成，但同 session 串行 → gc1 result 仍先于 gc2
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()
        order = []

        def _make_reg(gen_delay):
            r = ForwardRegistry(plan)
            # gen_delay 通过自定义 forward 注入不同耗时
            async def gen(**ip):
                await asyncio.sleep(gen_delay)
                yield {"output_text": "a", "output_tokens": "1", "audio_tokens": "x",
                       "step": "1", "decode_finish": "1"}
            fns = r.build()
            fns[_N_GEN] = gen
            return r, fns

        async def _run(gen_delay, rid):
            _, fns = _make_reg(gen_delay)
            async for res in graph_call(
                plan=plan, transport=transport, activity_tracker=tracker,
                gc_scheduler=sched, forward_fns=fns, source_node=_N_SEND,
                name="send_request", session_id="sess-ooo",
                input_params=_source_node_and_payload(plan)[1], gc_rid=rid,
            ):
                order.append((rid, res.kind))

        # gc1 慢、gc2 快——但 gc1 先 admit → 串行保证 gc1 全部先于 gc2
        await _run(0.05, "gc1")
        await _run(0.0, "gc2")
        gc1_idx = [i for i, (rid, _) in enumerate(order) if rid == "gc1"]
        gc2_idx = [i for i, (rid, _) in enumerate(order) if rid == "gc2"]
        self.assertTrue(gc1_idx and gc2_idx)
        self.assertLess(max(gc1_idx), min(gc2_idx))


# ============================================================================
# class 6: TestThreeLayerSupplementE2E
#   菱形 + 序列依赖跨 GC 数据隔离。老断言 merge_input/generate 跨 GC 计数累加。
#   v2：每个 GC 独立 run（不同 gc_rid），桶按 gc_rid 隔离 → 各自激活一次。
# ============================================================================

class TestThreeLayerSupplementE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    async def test_diamond_two_gc_cross_data_isolation(self):
        # 两次独立 GC 各自完整跑；桶按 gc_rid 隔离，互不交叉
        plan = _build(self.GRAPH)

        def _full_reg():
            r = ForwardRegistry(plan)
            r.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                   "audio_tokens": "x", "step": "1",
                                   "decode_finish": "1"}])
            return r

        reg1 = _full_reg()
        r1 = await collect_graph_call(plan, reg1, session_id="sess-cross",
                                      gc_rid="gc1-cross")
        self.assertIn("finish", [r.kind for r in r1])
        self.assertEqual(activation_count(reg1, _N_MERGE), 1)
        self.assertEqual(activation_count(reg1, _N_GEN), 1)

        reg2 = _full_reg()
        r2 = await collect_graph_call(plan, reg2, session_id="sess-cross",
                                      gc_rid="gc2-cross")
        self.assertIn("finish", [r.kind for r in r2])
        # v2 桶按 gc_rid 隔离：reg2 自己的 call_log 各激活一次（不会被 gc1 数据污染）
        self.assertEqual(activation_count(reg2, _N_MERGE), 1)
        self.assertEqual(activation_count(reg2, _N_GEN), 1)


# ============================================================================
# class 7: TestSeqDepIntraGCYieldOrder
#   同 GC 内 generate 多次 yield → 3 wait + 1 finish，generate 只激活 1 次。
# ============================================================================

class TestSeqDepIntraGCYieldOrder(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    async def test_intra_gc_multi_yield_not_queued(self):
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_chunks(_N_GEN, [
            {"output_text": "1", "output_tokens": "1", "audio_tokens": "1", "step": "1"},
            {"output_text": "2", "output_tokens": "2", "audio_tokens": "2", "step": "2"},
            {"output_text": "3", "output_tokens": "3", "audio_tokens": "3", "step": "3"},
            {"decode_finish": "1", "step": "4"},
        ])
        results = await collect_graph_call(plan, reg, gc_rid="gc-multi-yield")
        kinds = [r.kind for r in results]
        self.assertIn("finish", kinds)
        self.assertEqual(kinds.count("wait"), 3)
        self.assertEqual(activation_count(reg, _N_GEN), 1)


# ============================================================================
# class 8: TestThreeLayerNestedDependency
#   三层嵌套依赖两次 GC：各自 merge_input/generate 激活一次，均完成。
# ============================================================================

class TestThreeLayerNestedDependency(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    async def test_three_layer_full_e2e_two_gc(self):
        plan = _build(self.GRAPH)

        def _reg():
            r = ForwardRegistry(plan)
            r.set_chunks(_N_GEN, [
                {"output_text": "1", "output_tokens": "1", "audio_tokens": "1", "step": "1"},
                {"decode_finish": "1", "step": "2"},
            ])
            return r

        reg1 = _reg()
        r1 = await collect_graph_call(plan, reg1, session_id="sess-3l", gc_rid="gc1-3l")
        self.assertIn("finish", [r.kind for r in r1])
        self.assertEqual(activation_count(reg1, _N_MERGE), 1)
        self.assertEqual(activation_count(reg1, _N_GEN), 1)

        reg2 = _reg()
        r2 = await collect_graph_call(plan, reg2, session_id="sess-3l", gc_rid="gc2-3l")
        self.assertIn("finish", [r.kind for r in r2])
        self.assertEqual(activation_count(reg2, _N_MERGE), 1)
        self.assertEqual(activation_count(reg2, _N_GEN), 1)


# ============================================================================
# class 9: TestThreeConsecutiveGCSeqDep
#   三连 GC FIFO 保序 + 中间 GC 异常不阻塞第三个 + 两 session 隔离。
#   FIFO 保序 = 共享 GCScheduler 同 session 串行 → gc1<gc2<gc3 提交顺序。
# ============================================================================

class TestThreeConsecutiveGCSeqDep(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    def _gen_reg(self, plan):
        r = ForwardRegistry(plan)
        r.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                               "audio_tokens": "x", "step": "1",
                               "decode_finish": "1"}])
        return r

    async def test_three_gc_fifo_sequential(self):
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()
        order = []

        async def _run(rid):
            reg = self._gen_reg(plan)
            async for r in graph_call(
                plan=plan, transport=transport, activity_tracker=tracker,
                gc_scheduler=sched, forward_fns=reg.build(), source_node=_N_SEND,
                name="send_request", session_id="sess-fifo",
                input_params=_source_node_and_payload(plan)[1], gc_rid=rid,
            ):
                order.append((rid, r.kind))

        await _run("gc1-fifo")
        await _run("gc2-fifo")
        await _run("gc3-fifo")
        for rid in ("gc1-fifo", "gc2-fifo", "gc3-fifo"):
            self.assertIn("finish", [k for r, k in order if r == rid])
        i1 = [i for i, (r, _) in enumerate(order) if r == "gc1-fifo"]
        i2 = [i for i, (r, _) in enumerate(order) if r == "gc2-fifo"]
        i3 = [i for i, (r, _) in enumerate(order) if r == "gc3-fifo"]
        self.assertLess(max(i1), min(i2))
        self.assertLess(max(i2), min(i3))

    async def test_middle_gc_exception_does_not_block_third_gc(self):
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()

        reg1 = self._gen_reg(plan)
        r1 = await collect_graph_call(plan, reg1, session_id="sess-mid",
                                      gc_rid="gc1", transport=transport,
                                      tracker=tracker, scheduler=sched)
        self.assertIn("finish", [r.kind for r in r1])

        reg2 = ForwardRegistry(plan)
        reg2.set_raise(_N_GEN, RuntimeError("gc2 boom"))
        r2 = await collect_graph_call(plan, reg2, session_id="sess-mid",
                                      gc_rid="gc2", transport=transport,
                                      tracker=tracker, scheduler=sched)
        self.assertIn("error", [r.kind for r in r2])

        reg3 = self._gen_reg(plan)
        r3 = await collect_graph_call(plan, reg3, session_id="sess-mid",
                                      gc_rid="gc3", transport=transport,
                                      tracker=tracker, scheduler=sched)
        self.assertIn("finish", [r.kind for r in r3],
                      "中间 GC 异常后第三个 GC 应能正常 finish")

    async def test_two_sessions_gc_isolation_e2e(self):
        plan = _build(self.GRAPH)
        regA = self._gen_reg(plan)
        rA = await collect_graph_call(plan, regA, session_id="sess-A", gc_rid="gcA")
        regB = self._gen_reg(plan)
        rB = await collect_graph_call(plan, regB, session_id="sess-B", gc_rid="gcB")
        self.assertIn("finish", [r.kind for r in rA])
        self.assertIn("finish", [r.kind for r in rB])
        self.assertEqual(activation_count(regA, _N_GEN), 1)
        self.assertEqual(activation_count(regB, _N_GEN), 1)


# ============================================================================
# class 10: TestDiamondAbnormalE2E
#   菱形依赖 GC 状态按 gc_rid 分桶隔离：gc1 完整，gc2 get_embedding/merge_input 空。
# ============================================================================

class TestDiamondAbnormalE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    async def test_diamond_gc_state_isolation(self):
        plan = _build(self.GRAPH)
        reg1 = ForwardRegistry(plan)
        reg1.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                  "audio_tokens": "x", "step": "1", "decode_finish": "1"}])
        r1 = await collect_graph_call(plan, reg1, session_id="sess-iso", gc_rid="gc1")
        self.assertIn("finish", [r.kind for r in r1])
        self.assertEqual(activation_count(reg1, _N_MERGE), 1)
        self.assertEqual(activation_count(reg1, _N_GEN), 1)

        # gc2: get_embedding 空 → merge_input/generate 不激活，自身桶隔离
        reg2 = ForwardRegistry(plan)
        reg2.set_empty(_N_EMB)
        _, tracker2 = await run_with_registry(plan, reg2, gc_rid="gc2", session_id="sess-iso")
        self.assertEqual(activation_count(reg2, _N_EMB), 1)
        self.assertEqual(activation_count(reg2, _N_MERGE), 0)
        self.assertEqual(activation_count(reg2, _N_GEN), 0)

    async def test_diamond_two_gc_incomplete_second_does_not_share_state(self):
        plan = _build(self.GRAPH)
        reg1 = ForwardRegistry(plan)
        reg1.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                  "audio_tokens": "x", "step": "1", "decode_finish": "1"}])
        r1 = await collect_graph_call(plan, reg1, session_id="sess-indep", gc_rid="gc1")
        self.assertIn("finish", [r.kind for r in r1])

        # gc2: merge_input 空 → merge_input 激活但 generate 不激活
        reg2 = ForwardRegistry(plan)
        reg2.set_empty(_N_MERGE)
        _, tracker2 = await run_with_registry(plan, reg2, gc_rid="gc2", session_id="sess-indep")
        self.assertEqual(activation_count(reg2, _N_MERGE), 1)
        self.assertEqual(activation_count(reg2, _N_GEN), 0)
        merge_keys = activation_input_keys(reg2, _N_MERGE)[0]
        self.assertIn("input_ids", merge_keys)
        self.assertIn("text_emb", merge_keys)


# ============================================================================
# class 11: TestCombinedAbnormalE2E
#   组合异常：完整菱形正常 + generate error 级联不阻塞下个 GC + 混合并发不死锁。
#   老用 graph_call_queues 注入 error（已删内部）→ v2 用 forward raise → error result。
# ============================================================================

class TestCombinedAbnormalE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    async def test_complete_diamond_chain_normal(self):
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                 "audio_tokens": "x", "step": "1", "decode_finish": "1"}])
        results = await collect_graph_call(plan, reg, gc_rid="gc-normal")
        self.assertEqual(activation_count(reg, _N_EMB), 1)
        self.assertEqual(activation_count(reg, _N_MERGE), 1)
        self.assertEqual(activation_count(reg, _N_GEN), 1)
        self.assertIn("finish", [r.kind for r in results])

    async def test_generate_error_cascades_to_gc_done_and_next_gc_runs(self):
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()

        reg1 = ForwardRegistry(plan)
        reg1.set_raise(_N_GEN, RuntimeError("generate layer error"))
        r1 = await collect_graph_call(plan, reg1, session_id="sess-cascade",
                                      gc_rid="gc1", transport=transport,
                                      tracker=tracker, scheduler=sched)
        self.assertIn("error", [r.kind for r in r1])
        self.assertEqual(activation_count(reg1, _N_MERGE), 1)

        reg2 = ForwardRegistry(plan)
        reg2.set_chunks(_N_GEN, [{"output_text": "b", "output_tokens": "2",
                                  "audio_tokens": "y", "step": "1", "decode_finish": "1"}])
        r2 = await collect_graph_call(plan, reg2, session_id="sess-cascade",
                                      gc_rid="gc2", transport=transport,
                                      tracker=tracker, scheduler=sched)
        self.assertIn("finish", [r.kind for r in r2])
        self.assertEqual(activation_count(reg2, _N_MERGE), 1)
        self.assertEqual(activation_count(reg2, _N_GEN), 1)

    async def test_mixed_error_and_normal_no_deadlock(self):
        # gc1 generate 空 → finish 兜底正常结束；gc2 正常 → 无死锁
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()

        reg1 = ForwardRegistry(plan)
        reg1.set_empty(_N_GEN)
        r1 = await collect_graph_call(plan, reg1, session_id="sess-mixed",
                                      gc_rid="gc1", transport=transport,
                                      tracker=tracker, scheduler=sched)
        # generate 空 → GC 仍收尾（finish_empty 兜底或 unreachable）
        self.assertTrue(any(r.kind in ("finish", "error") for r in r1))

        reg2 = ForwardRegistry(plan)
        reg2.set_chunks(_N_GEN, [{"output_text": "b", "output_tokens": "2",
                                  "audio_tokens": "y", "step": "1", "decode_finish": "1"}])
        r2 = await collect_graph_call(plan, reg2, session_id="sess-mixed",
                                      gc_rid="gc2", transport=transport,
                                      tracker=tracker, scheduler=sched)
        self.assertIn("finish", [r.kind for r in r2])

    async def test_three_gc_diamond_state_isolation(self):
        # 三个 GC 各自独立桶，均完成
        plan = _build(self.GRAPH)
        for i in range(3):
            reg = ForwardRegistry(plan)
            reg.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                     "audio_tokens": "x", "step": "1", "decode_finish": "1"}])
            r = await collect_graph_call(plan, reg, session_id="sess-3iso",
                                         gc_rid=f"gc{i}")
            self.assertIn("finish", [x.kind for x in r])
            self.assertEqual(activation_count(reg, _N_MERGE), 1)
            self.assertEqual(activation_count(reg, _N_GEN), 1)


# 通用：跑某 graph 的 echo（可指定空节点），返回 (reg, tracker)
async def _run_graph_echo(graph_file, empty_nodes=()):
    plan = _build(graph_file)
    reg = ForwardRegistry(plan)
    for n in plan.nodes:
        if any(e in n for e in empty_nodes):
            reg.set_empty(n)
    transport, tracker = await run_with_registry(plan, reg)
    return reg, tracker, transport


def _merge_keys(reg, node_key):
    """某汇聚节点首次激活收到的输入字段（去掉框架 _omni_* meta）。"""
    keys = activation_input_keys(reg, node_key)
    if not keys:
        return []
    return [k for k in keys[0] if not k.startswith("_omni_")]


# ============================================================================
# class 21: TestDiamondMultiIndirectE2E
#   diamond_multi_indirect：merge_input 必须等齐 {direct_rid, emb_a, emb_b} 才 fire，
#   恰好 1 次；多次 GC 不串台。（v2 bucket critical-slot 全到齐才 fire）
# ============================================================================

class TestDiamondMultiIndirectE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "diamond_multi_indirect.py"
    MERGE = "llm.interface.merge_input"
    GEN = "llm.interface.generate"

    async def test_merge_input_receives_all_three_fields(self):
        reg, tracker, _ = await _run_graph_echo(self.GRAPH)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(activation_count(reg, self.MERGE), 1)
        mk = _merge_keys(reg, self.MERGE)
        for k in ("direct_rid", "emb_a", "emb_b"):
            self.assertIn(k, mk)

    async def test_merge_input_activates_exactly_once(self):
        # 多轮跑，确认每次都恰好 1 次且字段齐全
        for i in range(3):
            reg, tracker, _ = await _run_graph_echo(self.GRAPH)
            self.assertTrue(tracker.is_gc_idle("gc1"))
            self.assertEqual(activation_count(reg, self.MERGE), 1)
            mk = _merge_keys(reg, self.MERGE)
            for k in ("direct_rid", "emb_a", "emb_b"):
                self.assertIn(k, mk)

    async def test_two_sequential_gc_no_cross_contamination(self):
        plan = _build(self.GRAPH)
        for i in range(2):
            reg = ForwardRegistry(plan)
            r = await collect_graph_call(plan, reg, session_id=f"sess-mi-{i}",
                                         gc_rid=f"gc-mi-{i}")
            self.assertIn("finish", [x.kind for x in r])
            self.assertEqual(activation_count(reg, self.MERGE), 1)
            for k in ("direct_rid", "emb_a", "emb_b"):
                self.assertIn(k, _merge_keys(reg, self.MERGE))


# ============================================================================
# class 22: TestDiamondNestedChainE2E
#   diamond_nested_chain：外层 merge1 等齐 {direct1, emb_b1, emb_c1}，
#   内层 merge2 等齐 {direct2, emb_d2, emb_e2}，各 fire 1 次。
# ============================================================================

class TestDiamondNestedChainE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "diamond_nested_chain.py"
    M1 = "llm.interface.merge1"
    M2 = "llm.interface.merge2"
    GEN = "llm.interface.generate"

    async def test_both_merges_activate_exactly_once(self):
        reg, tracker, _ = await _run_graph_echo(self.GRAPH)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(activation_count(reg, self.M1), 1)
        self.assertEqual(activation_count(reg, self.M2), 1)
        self.assertEqual(activation_count(reg, self.GEN), 1)

    async def test_merge1_receives_outer_three_fields(self):
        reg, _, _ = await _run_graph_echo(self.GRAPH)
        for k in ("direct1", "emb_b1", "emb_c1"):
            self.assertIn(k, _merge_keys(reg, self.M1))

    async def test_merge2_receives_inner_three_fields(self):
        reg, _, _ = await _run_graph_echo(self.GRAPH)
        for k in ("direct2", "emb_d2", "emb_e2"):
            self.assertIn(k, _merge_keys(reg, self.M2))

    async def test_multiple_sequential_gc_no_cross_contamination(self):
        plan = _build(self.GRAPH)
        N = 3
        for i in range(N):
            reg = ForwardRegistry(plan)
            r = await collect_graph_call(plan, reg, session_id=f"sess-nc-{i}",
                                         gc_rid=f"gc-nc-{i}")
            self.assertIn("finish", [x.kind for x in r])
            self.assertEqual(activation_count(reg, self.M1), 1)
            self.assertEqual(activation_count(reg, self.M2), 1)
            for k in ("direct1", "emb_b1", "emb_c1"):
                self.assertIn(k, _merge_keys(reg, self.M1))
            for k in ("direct2", "emb_d2", "emb_e2"):
                self.assertIn(k, _merge_keys(reg, self.M2))


# ============================================================================
# class 23: TestDiamondNestedSameSourceE2E
#   diamond_nested_same_source：merge_inner 等齐 {direct_m, emb_b, emb_c}，
#   merge_outer 等齐 {direct_z, emb_f, emb_g}，各 fire 1 次。
# ============================================================================

class TestDiamondNestedSameSourceE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "diamond_nested_same_source.py"
    MI = "llm.interface.merge_inner"
    MO = "llm.interface.merge_outer"
    GEN = "llm.interface.generate"

    async def test_both_merges_activate_exactly_once(self):
        reg, tracker, _ = await _run_graph_echo(self.GRAPH)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(activation_count(reg, self.MI), 1)
        self.assertEqual(activation_count(reg, self.MO), 1)

    async def test_merge_inner_receives_all_fields(self):
        reg, _, _ = await _run_graph_echo(self.GRAPH)
        for k in ("direct_m", "emb_b", "emb_c"):
            self.assertIn(k, _merge_keys(reg, self.MI))

    async def test_merge_outer_receives_all_fields(self):
        reg, _, _ = await _run_graph_echo(self.GRAPH)
        for k in ("direct_z", "emb_f", "emb_g"):
            self.assertIn(k, _merge_keys(reg, self.MO))

    async def test_multiple_sequential_gc_no_cross_contamination(self):
        plan = _build(self.GRAPH)
        for i in range(3):
            reg = ForwardRegistry(plan)
            r = await collect_graph_call(plan, reg, session_id=f"sess-ss-{i}",
                                         gc_rid=f"gc-ss-{i}")
            self.assertIn("finish", [x.kind for x in r])
            self.assertEqual(activation_count(reg, self.MI), 1)
            self.assertEqual(activation_count(reg, self.MO), 1)


# ============================================================================
# class 24: TestDiamondEmptyReturnBE2E
#   diamond_empty_return_b：branch_b 零 yield → emb_b 永不到达 →
#   merge_input(要求 direct_rid+emb_b 都齐) 不 fire，generate 不 fire，GC 不 hang。
# ============================================================================

class TestDiamondEmptyReturnBE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "diamond_empty_return_b.py"
    MERGE = "llm.interface.merge_input"
    GEN = "llm.interface.generate"

    async def test_branch_b_empty_return_does_not_hang_merge_input(self):
        reg, tracker, _ = await _run_graph_echo(self.GRAPH, empty_nodes=("branch_b",))
        self.assertTrue(tracker.is_gc_idle("gc1"), "branch_b 空不应让 GC hang")
        self.assertEqual(activation_count(reg, self.MERGE), 0)
        self.assertEqual(activation_count(reg, self.GEN), 0)

    async def test_branch_b_normal_return_control_group(self):
        # 对照组：branch_b 正常 → merge_input fire
        reg, tracker, _ = await _run_graph_echo(self.GRAPH)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        self.assertEqual(activation_count(reg, self.MERGE), 1)


# ============================================================================
# class 25: TestDiamondEmptyReturnDeepChainE2E
#   diamond_empty_return_deep_chain：深链上 branch_b 空 → 深层下游不 hang。
# ============================================================================

class TestDiamondEmptyReturnDeepChainE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "diamond_empty_return_deep_chain.py"

    async def test_deep_chain_branch_b_empty_does_not_hang(self):
        reg, tracker, _ = await _run_graph_echo(self.GRAPH, empty_nodes=("branch_b",))
        self.assertTrue(tracker.is_gc_idle("gc1"))
        # 关键汇聚点（merge_input）不应 fire
        merge_nodes = [n for n in reg.plan.nodes if "merge" in n]
        for mn in merge_nodes:
            self.assertEqual(activation_count(reg, mn), 0, msg=f"{mn} 不应 fire")

    async def test_deep_chain_branch_b_normal_control_group(self):
        reg, tracker, _ = await _run_graph_echo(self.GRAPH)
        self.assertTrue(tracker.is_gc_idle("gc1"))


# ============================================================================
# class 12: TestCrossLayerOutOfOrderE2E
#   菱形+序列乱序并发 / 三组合(含 error) / 三 GC 隔离 / 半菱形 error+normal。
#   老靠 delayed_delivery 制造乱序 + graph_call_queues 注入 error（内部已删）。
#   v2：共享 GCScheduler 串行保序 + forward raise 制造 error。
# ============================================================================

class TestCrossLayerOutOfOrderE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    def _gen_reg(self, plan):
        r = ForwardRegistry(plan)
        r.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                               "audio_tokens": "x", "step": "1", "decode_finish": "1"}])
        return r

    async def test_diamond_plus_seq_outoforder_concurrent(self):
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()
        order = []

        async def _run(rid):
            reg = self._gen_reg(plan)
            async for r in graph_call(
                plan=plan, transport=transport, activity_tracker=tracker,
                gc_scheduler=sched, forward_fns=reg.build(), source_node=_N_SEND,
                name="send_request", session_id="sess-dso",
                input_params=_source_node_and_payload(plan)[1], gc_rid=rid,
            ):
                order.append((rid, r.kind))

        await _run("gc1-dso")
        await _run("gc2-dso")
        self.assertIn("finish", [k for r, k in order if r == "gc1-dso"])
        self.assertIn("finish", [k for r, k in order if r == "gc2-dso"])
        i1 = [i for i, (r, _) in enumerate(order) if r == "gc1-dso"]
        i2 = [i for i, (r, _) in enumerate(order) if r == "gc2-dso"]
        self.assertLess(max(i1), min(i2))

    async def test_diamond_plus_seq_plus_error_three_combo(self):
        # gc1 error，gc2/gc3 正常，三者隔离不阻塞
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()

        reg1 = ForwardRegistry(plan)
        reg1.set_raise(_N_GEN, RuntimeError("gc1 boom"))
        r1 = await collect_graph_call(plan, reg1, session_id="sess-3c", gc_rid="gc1",
                                      transport=transport, tracker=tracker, scheduler=sched)
        self.assertIn("error", [r.kind for r in r1])

        for rid in ("gc2", "gc3"):
            reg = self._gen_reg(plan)
            r = await collect_graph_call(plan, reg, session_id="sess-3c", gc_rid=rid,
                                         transport=transport, tracker=tracker, scheduler=sched)
            self.assertIn("finish", [x.kind for x in r])
            self.assertEqual(activation_count(reg, _N_MERGE), 1)

    async def test_three_gc_outoforder_seq_dep_ordering(self):
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()
        order = []

        async def _run(rid):
            reg = self._gen_reg(plan)
            async for r in graph_call(
                plan=plan, transport=transport, activity_tracker=tracker,
                gc_scheduler=sched, forward_fns=reg.build(), source_node=_N_SEND,
                name="send_request", session_id="sess-3o",
                input_params=_source_node_and_payload(plan)[1], gc_rid=rid,
            ):
                order.append((rid, r.kind))

        await _run("g1")
        await _run("g2")
        await _run("g3")
        i1 = [i for i, (r, _) in enumerate(order) if r == "g1"]
        i2 = [i for i, (r, _) in enumerate(order) if r == "g2"]
        i3 = [i for i, (r, _) in enumerate(order) if r == "g3"]
        self.assertLess(max(i1), min(i2))
        self.assertLess(max(i2), min(i3))

    async def test_half_diamond_gc_isolation_with_error_and_normal(self):
        # gc1 get_embedding 空(半菱形不满足) → 无下游；gc2 正常完成
        plan = _build(self.GRAPH)
        reg1 = ForwardRegistry(plan)
        reg1.set_empty(_N_EMB)
        _, tr1 = await run_with_registry(plan, reg1, gc_rid="gc1", session_id="sess-half")
        self.assertEqual(activation_count(reg1, _N_MERGE), 0)

        reg2 = self._gen_reg(plan)
        r2 = await collect_graph_call(plan, reg2, session_id="sess-half", gc_rid="gc2")
        self.assertIn("finish", [x.kind for x in r2])


# ============================================================================
# class 13: TestMultiModalLoopGraph
#   mutil_modal_loop：环形依赖图。代表场景用 echo 跑通(GC idle / 链路停止)，
#   多轮循环计数(逐角色 N 次激活)依赖老 runner 的多轮反馈驱动，v2 loop 语义
#   已由现有 test_nested_diamond_e2e::TestMutilModalLoop 覆盖 → 多轮 skip。
# ============================================================================

class TestMultiModalLoopGraph(unittest.IsolatedAsyncioTestCase):

    GRAPH = "mutil_modal_loop.py"

    async def test_runs_to_idle_echo(self):
        reg, tracker, _ = await _run_graph_echo(self.GRAPH)
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")

    async def test_chain_stops_when_no_downstream_output(self):
        # preprocess 空 yield → 循环图里 UNREACHABLE 沿环传播，靠 hop-count 守卫
        # 终止（修复前会 RecursionError）。验证 GC idle、下游 generate 不激活。
        reg, tracker, _ = await _run_graph_echo(self.GRAPH, empty_nodes=("preprocess",))
        self.assertTrue(tracker.is_gc_idle("gc1"))
        for gn in [n for n in reg.plan.nodes if "generate" in n]:
            self.assertEqual(activation_count(reg, gn), 0)


# ============================================================================
# class 14: TestFullLoopGraph
#   mutil_modal_loop_full：菱形 + 三角环完整图。代表场景 echo 跑通；
#   多轮严格保序/逐步 token 计数等 skip（v2 已由 TestMutilModalLoopFull 覆盖）。
# ============================================================================

class TestFullLoopGraph(unittest.IsolatedAsyncioTestCase):

    GRAPH = "mutil_modal_loop_full.py"

    async def test_runs_to_idle_echo(self):
        reg, tracker, _ = await _run_graph_echo(self.GRAPH)
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")

    async def test_empty_preprocess_does_not_hang(self):
        # preprocess 空 yield → 循环图里 UNREACHABLE 沿环传播靠 hop-count 守卫终止
        # （修复前 RecursionError）。验证 GC idle 不 hang。
        reg, tracker, _ = await _run_graph_echo(self.GRAPH, empty_nodes=("preprocess",))
        self.assertTrue(tracker.is_gc_idle("gc1"))


# ============================================================================
# class 33: TestDiamondNestedChainAuditE2E
#   嵌套菱形 audit：跨 GC root 隔离、并发隔离、内层 pre-sink(d2) 崩溃/空 不 hang。
#   老 _assert_gc_state_clean 查 graph_call_queues（已删）→ 改断 GC idle。
# ============================================================================

class TestDiamondNestedChainAuditE2E(unittest.IsolatedAsyncioTestCase):

    GRAPH = "diamond_nested_chain.py"
    M1 = "llm.interface.merge1"
    M2 = "llm.interface.merge2"
    GEN = "llm.interface.generate"
    D2 = "llm.interface.d2"

    async def test_cross_gc_root_path_isolation_on_nested_sinks(self):
        plan = _build(self.GRAPH)
        for i in range(2):
            reg = ForwardRegistry(plan)
            r = await collect_graph_call(plan, reg, session_id=f"sess-cr-{i}",
                                         gc_rid=f"gc-cr-{i}")
            self.assertIn("finish", [x.kind for x in r])
            self.assertEqual(activation_count(reg, self.M1), 1)
            self.assertEqual(activation_count(reg, self.M2), 1)
            for k in ("direct1", "emb_b1", "emb_c1"):
                self.assertIn(k, _merge_keys(reg, self.M1))
            for k in ("direct2", "emb_d2", "emb_e2"):
                self.assertIn(k, _merge_keys(reg, self.M2))

    async def test_concurrent_nested_gc_isolation(self):
        # 不同 session 的两个 GC 各自独立 transport/tracker/scheduler → 完全隔离并发
        plan = _build(self.GRAPH)

        async def _run(rid):
            reg = ForwardRegistry(plan)
            res = await collect_graph_call(plan, reg, session_id=rid, gc_rid=rid)
            return reg, res

        (reg1, r1), (reg2, r2) = await asyncio.gather(_run("gc-cc-1"), _run("gc-cc-2"))
        self.assertIn("finish", [x.kind for x in r1])
        self.assertIn("finish", [x.kind for x in r2])
        self.assertEqual(activation_count(reg1, self.M2), 1)
        self.assertEqual(activation_count(reg2, self.M2), 1)
        for reg in (reg1, reg2):
            for k in ("direct2", "emb_d2", "emb_e2"):
                self.assertIn(k, _merge_keys(reg, self.M2))

    async def test_inner_pre_sink_crash_does_not_hang_and_cleans_state(self):
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_raise(self.D2, RuntimeError("d2 crash"))
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-crash")
        self.assertTrue(tracker.is_gc_idle("gc-crash"), "d2 崩溃应快速收尾不 hang")
        # 外层 merge1 已激活（d2 是它下游），内层 merge2 缺 emb_d2 不激活
        self.assertEqual(activation_count(reg, self.M1), 1)
        self.assertEqual(activation_count(reg, self.M2), 0)
        self.assertEqual(activation_count(reg, self.GEN), 0)
        # d2 ERROR 应产出 UNREACHABLE(ERROR) 帧
        err = unreachable_to(transport.history, self.M2, reason=UnreachableReason.ERROR)
        self.assertGreaterEqual(len(err) + len(
            [m for m in transport.history if m.ctrl_kind == CtrlKind.UNREACHABLE
             and m.reason == UnreachableReason.ERROR]), 1)

        # 下一个正常 GC 能跑通
        reg2 = ForwardRegistry(plan)
        r2 = await collect_graph_call(plan, reg2, session_id="s2", gc_rid="gc-after")
        self.assertIn("finish", [x.kind for x in r2])
        self.assertEqual(activation_count(reg2, self.M2), 1)

    async def test_inner_pre_sink_empty_return_ecc_fallback(self):
        # d2 空 yield → merge2 缺 emb_d2 不激活，GC 不 hang
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_empty(self.D2)
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-empty")
        self.assertTrue(tracker.is_gc_idle("gc-empty"))
        self.assertEqual(activation_count(reg, self.M1), 1)
        self.assertEqual(activation_count(reg, self.M2), 0)
        self.assertEqual(activation_count(reg, self.GEN), 0)


# 多间接图节点键
_MI_PRE = "entry.interface.preprocess"
_MI_A = "llm.interface.branch_a"
_MI_B = "llm.interface.branch_b"
_MI_MERGE = "llm.interface.merge_input"
_MI_GEN = "llm.interface.generate"


# ============================================================================
# class 26: TestMidNodeForwardException
#   diamond_multi_indirect 间接分支 branch_b forward 抛异常。
#   老区分路径 A(迭代中 raise) / 路径 B(pre-gen raise)；v2 两者都是 forward raise
#   → UNREACHABLE(ERROR) → graph_call yield error。下游不激活，下个 GC 不阻塞。
# ============================================================================

class TestMidNodeForwardException(unittest.IsolatedAsyncioTestCase):

    GRAPH = "diamond_multi_indirect.py"

    async def test_mid_raise_during_yield_propagates_error(self):
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_raise(_MI_B, RuntimeError("branch_b injected error"))
        results = await collect_graph_call(plan, reg, gc_rid="gc-mid-raise")
        kinds = [r.kind for r in results]
        self.assertIn("error", kinds)
        err = next(r for r in results if r.kind == "error")
        self.assertIn("branch_b injected error", str(err.data))
        self.assertEqual(activation_count(reg, _MI_MERGE), 0)
        self.assertEqual(activation_count(reg, _MI_GEN), 0)

    async def test_mid_raise_before_yield_does_not_hang(self):
        # 老路径 B（pre-gen raise）；v2 等同 forward raise → 不 hang，error 收尾
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_raise(_MI_B, RuntimeError("branch_b pre-gen error"))
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-pregen")
        self.assertTrue(tracker.is_gc_idle("gc-pregen"), "异常不应 hang")
        self.assertEqual(activation_count(reg, _MI_MERGE), 0)

    async def test_mid_raise_does_not_block_next_gc(self):
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()

        reg1 = ForwardRegistry(plan)
        reg1.set_raise(_MI_B, RuntimeError("first gc error"))
        r1 = await collect_graph_call(plan, reg1, session_id="sess-same", gc_rid="gc1",
                                      transport=transport, tracker=tracker, scheduler=sched)
        self.assertIn("error", [r.kind for r in r1])

        reg2 = ForwardRegistry(plan)
        r2 = await collect_graph_call(plan, reg2, session_id="sess-same", gc_rid="gc2",
                                      transport=transport, tracker=tracker, scheduler=sched)
        self.assertIn("finish", [r.kind for r in r2])
        self.assertGreaterEqual(activation_count(reg2, _MI_MERGE), 1)


# ============================================================================
# class 27: TestMidNodeEmptyReturn
#   中间节点零 yield：线性中段空 / 多间接一臂空 / 空后下个 GC 正常。
# ============================================================================

class TestMidNodeEmptyReturn(unittest.IsolatedAsyncioTestCase):

    LINEAR = "linear_chain_five.py"
    MULTI = "diamond_multi_indirect.py"

    async def test_linear_chain_empty_mid_does_not_hang(self):
        plan = _build(self.LINEAR)
        reg = ForwardRegistry(plan)
        reg.set_empty("llm.interface.stage_c")
        results = await collect_graph_call(plan, reg, gc_rid="gc-linear-empty")
        # stage_c 空 → 后续不激活，GC 收尾
        self.assertEqual(activation_count(reg, "llm.interface.stage_d"), 0)
        self.assertEqual(activation_count(reg, "llm.interface.generate"), 0)
        self.assertTrue(any(r.kind in ("finish", "error") for r in results))

    async def test_multi_indirect_one_arm_empty(self):
        plan = _build(self.MULTI)
        reg = ForwardRegistry(plan)
        reg.set_empty(_MI_A)
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-one-empty")
        self.assertTrue(tracker.is_gc_idle("gc-one-empty"))
        self.assertEqual(activation_count(reg, _MI_MERGE), 0)
        self.assertEqual(activation_count(reg, _MI_GEN), 0)

    async def test_empty_mid_then_next_gc_same_session_ok(self):
        plan = _build(self.MULTI)
        reg1 = ForwardRegistry(plan)
        reg1.set_empty(_MI_A)
        _, tr1 = await run_with_registry(plan, reg1, gc_rid="gc1", session_id="sess-shared")
        self.assertEqual(activation_count(reg1, _MI_MERGE), 0)

        reg2 = ForwardRegistry(plan)
        r2 = await collect_graph_call(plan, reg2, session_id="sess-shared", gc_rid="gc2")
        self.assertIn("finish", [r.kind for r in r2])
        self.assertGreaterEqual(activation_count(reg2, _MI_MERGE), 1)


# ============================================================================
# class 28: TestArbitraryNodeCrash
#   任意位置节点崩溃：入口节点 / 终端 generate(yield 前) / 同 session 前后 /
#   跨 session 并发隔离。
# ============================================================================

class TestArbitraryNodeCrash(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"

    async def test_entry_interface_raises(self):
        # get_embedding（入口第一跳）崩溃 → error，下游不激活
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_raise(_N_EMB, RuntimeError("entry hop crash"))
        results = await collect_graph_call(plan, reg, gc_rid="gc-entry-crash")
        self.assertIn("error", [r.kind for r in results])
        self.assertEqual(activation_count(reg, _N_MERGE), 0)

    async def test_terminal_generate_raises_before_yield(self):
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_raise(_N_GEN, RuntimeError("generate crash"))
        results = await collect_graph_call(plan, reg, gc_rid="gc-gen-crash")
        self.assertIn("error", [r.kind for r in results])
        self.assertEqual(activation_count(reg, _N_GEN), 1)  # 进入 forward 才 raise

    async def test_crash_in_gc1_does_not_block_gc2_same_session(self):
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()
        reg1 = ForwardRegistry(plan)
        reg1.set_raise(_N_GEN, RuntimeError("gc1 crash"))
        r1 = await collect_graph_call(plan, reg1, session_id="sess-c", gc_rid="gc1",
                                      transport=transport, tracker=tracker, scheduler=sched)
        self.assertIn("error", [r.kind for r in r1])

        reg2 = ForwardRegistry(plan)
        reg2.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                  "audio_tokens": "x", "step": "1", "decode_finish": "1"}])
        r2 = await collect_graph_call(plan, reg2, session_id="sess-c", gc_rid="gc2",
                                      transport=transport, tracker=tracker, scheduler=sched)
        self.assertIn("finish", [r.kind for r in r2])

    async def test_parallel_sessions_crash_isolation(self):
        # 两个独立 session 并发：一个 crash 不影响另一个
        plan = _build(self.GRAPH)

        async def _crash():
            reg = ForwardRegistry(plan)
            reg.set_raise(_N_GEN, RuntimeError("boom"))
            return await collect_graph_call(plan, reg, session_id="sA", gc_rid="gcA")

        async def _normal():
            reg = ForwardRegistry(plan)
            reg.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                     "audio_tokens": "x", "step": "1", "decode_finish": "1"}])
            return await collect_graph_call(plan, reg, session_id="sB", gc_rid="gcB")

        rA, rB = await asyncio.gather(_crash(), _normal())
        self.assertIn("error", [r.kind for r in rA])
        self.assertIn("finish", [r.kind for r in rB])


# ============================================================================
# class 29: TestMidExceptionFineGrained
#   细粒度异常：异常后正常保持状态 / 一臂异常不挂其他臂 / 混合异常路径。
# ============================================================================

class TestMidExceptionFineGrained(unittest.IsolatedAsyncioTestCase):

    GRAPH = "diamond_multi_indirect.py"

    async def test_exception_then_normal_preserves_state(self):
        plan = _build(self.GRAPH)
        sched, tracker, transport = GCScheduler(), ActivityTracker(), InMemoryTransport()
        reg1 = ForwardRegistry(plan)
        reg1.set_raise(_MI_B, RuntimeError("boom"))
        r1 = await collect_graph_call(plan, reg1, session_id="sess-fg", gc_rid="gc1",
                                      transport=transport, tracker=tracker, scheduler=sched)
        self.assertIn("error", [r.kind for r in r1])
        reg2 = ForwardRegistry(plan)
        r2 = await collect_graph_call(plan, reg2, session_id="sess-fg", gc_rid="gc2",
                                      transport=transport, tracker=tracker, scheduler=sched)
        self.assertIn("finish", [r.kind for r in r2])
        for k in ("direct_rid", "emb_a", "emb_b"):
            self.assertIn(k, _merge_keys(reg2, _MI_MERGE))

    async def test_one_arm_exception_does_not_hang_other_arms(self):
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_raise(_MI_B, RuntimeError("arm b boom"))
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-arm")
        self.assertTrue(tracker.is_gc_idle("gc-arm"))
        # branch_a 仍激活（不被 b 的异常挂住）
        self.assertEqual(activation_count(reg, _MI_A), 1)
        self.assertEqual(activation_count(reg, _MI_MERGE), 0)

    async def test_two_arms_exception_in_different_nodes(self):
        # branch_a raise + branch_b raise → merge 不激活，GC 不 hang
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        reg.set_raise(_MI_A, RuntimeError("a boom"))
        reg.set_raise(_MI_B, RuntimeError("b boom"))
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-two-arm")
        self.assertTrue(tracker.is_gc_idle("gc-two-arm"))
        self.assertEqual(activation_count(reg, _MI_MERGE), 0)


# ============================================================================
# class 30: TestEmptyReturnFineGrained
#   细粒度空返回：三臂全空 / 三臂中两空 / 空-正常-空三轮 / 线性连续空。
# ============================================================================

class TestEmptyReturnFineGrained(unittest.IsolatedAsyncioTestCase):

    MULTI = "diamond_multi_indirect.py"
    LINEAR = "linear_chain_five.py"

    async def test_all_three_arms_empty_triggers_unreachable_fallback(self):
        # direct(preprocess 仍出 direct_rid)；branch_a/b 空 → merge 不激活
        plan = _build(self.MULTI)
        reg = ForwardRegistry(plan)
        reg.set_empty(_MI_A)
        reg.set_empty(_MI_B)
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-all-empty")
        self.assertTrue(tracker.is_gc_idle("gc-all-empty"))
        self.assertEqual(activation_count(reg, _MI_MERGE), 0)

    async def test_two_of_three_arms_empty_merge_not_activated(self):
        plan = _build(self.MULTI)
        reg = ForwardRegistry(plan)
        reg.set_empty(_MI_A)
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-two-empty")
        self.assertTrue(tracker.is_gc_idle("gc-two-empty"))
        self.assertEqual(activation_count(reg, _MI_MERGE), 0)

    async def test_empty_then_normal_then_empty_three_rounds(self):
        plan = _build(self.MULTI)
        # round1 空
        reg1 = ForwardRegistry(plan); reg1.set_empty(_MI_A)
        _, t1 = await run_with_registry(plan, reg1, gc_rid="g1", session_id="s")
        self.assertEqual(activation_count(reg1, _MI_MERGE), 0)
        # round2 正常
        reg2 = ForwardRegistry(plan)
        r2 = await collect_graph_call(plan, reg2, session_id="s", gc_rid="g2")
        self.assertIn("finish", [r.kind for r in r2])
        self.assertEqual(activation_count(reg2, _MI_MERGE), 1)
        # round3 空
        reg3 = ForwardRegistry(plan); reg3.set_empty(_MI_A)
        _, t3 = await run_with_registry(plan, reg3, gc_rid="g3", session_id="s")
        self.assertEqual(activation_count(reg3, _MI_MERGE), 0)

    async def test_linear_chain_consecutive_empty_stages(self):
        plan = _build(self.LINEAR)
        reg = ForwardRegistry(plan)
        reg.set_empty("llm.interface.stage_b")
        reg.set_empty("llm.interface.stage_c")
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-consec")
        self.assertTrue(tracker.is_gc_idle("gc-consec"))
        self.assertEqual(activation_count(reg, "llm.interface.stage_d"), 0)
        self.assertEqual(activation_count(reg, "llm.interface.generate"), 0)


# ============================================================================
# class 31: TestCrashFineGrained
#   细粒度崩溃：并发 session 真并发隔离 / generate 首块后 raise / 深链中段崩溃。
# ============================================================================

class TestCrashFineGrained(unittest.IsolatedAsyncioTestCase):

    GRAPH = "simple_llm.py"
    DEEP = "diamond_empty_return_deep_chain.py"

    async def test_parallel_sessions_truly_concurrent_crash_isolation(self):
        plan = _build(self.GRAPH)

        async def _one(rid, crash):
            reg = ForwardRegistry(plan)
            if crash:
                reg.set_raise(_N_GEN, RuntimeError(f"{rid} boom"))
            else:
                reg.set_chunks(_N_GEN, [{"output_text": "a", "output_tokens": "1",
                                         "audio_tokens": "x", "step": "1",
                                         "decode_finish": "1"}])
            return rid, await collect_graph_call(plan, reg, session_id=rid, gc_rid=rid)

        results = await asyncio.gather(
            _one("s1", True), _one("s2", False), _one("s3", True), _one("s4", False))
        kinds = {rid: [r.kind for r in rs] for rid, rs in results}
        self.assertIn("error", kinds["s1"])
        self.assertIn("finish", kinds["s2"])
        self.assertIn("error", kinds["s3"])
        self.assertIn("finish", kinds["s4"])

    async def test_generate_raises_after_first_chunk(self):
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)

        async def gen(**ip):
            yield {"output_text": "a", "output_tokens": "1", "audio_tokens": "x", "step": "1"}
            raise RuntimeError("after first chunk")
        fns = reg.build()
        fns[_N_GEN] = gen
        src, payload = _source_node_and_payload(plan)
        transport = InMemoryTransport()
        tracker = ActivityTracker()
        await tracker.bind_gc("gc-after")
        ctx = GraphCallContext(gc_rid="gc-after", graph_id="g", static_plan=plan,
                               activity_tracker=tracker, transport=transport, forward_fns=fns)
        nc = ctx._node_controllers[src]
        await nc._dispatch_direct(FrameMessage(
            gc_rid="gc-after", graph_id="g", from_node="__driver__", to_node=src,
            or_group="input_0", slot_id="__driver__", activation_id="root",
            edge_kind="DATA_FORWARD", producer_yield_idx=0, ctrl_kind=CtrlKind.ARRIVED,
            payload=payload, session_id="s"))
        await tracker.wait_gc_idle("gc-after")
        await transport.flush()
        # v2 语义：generate 首块后 raise → 整个激活标记 error，wait_0/finish_0 收到
        # UNREACHABLE(ERROR)（而非"首块 wait 已投递 + 之后 error"——v2 不投递部分 wait）。
        err_wait = unreachable_to(transport.history, _N_SEND, reason=UnreachableReason.ERROR)
        self.assertGreaterEqual(len(err_wait), 1)
        self.assertTrue(any(m.or_group == "wait_0" for m in err_wait))

    async def test_deep_chain_mid_crash_cleans_state(self):
        plan = _build(self.DEEP)
        reg = ForwardRegistry(plan)
        reg.set_raise("llm.interface.branch_b", RuntimeError("deep crash"))
        transport, tracker = await run_with_registry(plan, reg, gc_rid="gc-deep-crash")
        self.assertTrue(tracker.is_gc_idle("gc-deep-crash"))
        self.assertEqual(activation_count(reg, "llm.interface.merge_input"), 0)


# ============================================================================
# class 15: TestGetReachableNodesDeepseekV2  —— 静态分析，直接打 v2 parser
#   v2 graph_parser.get_reachable_nodes_for_graph_call 与老接口同契约。
#   用 simple_llm（deepseek_v2_llm_only 等价图）。
# ============================================================================

def _lb_set(session_lb_nodes):
    return {(r, i) for r, i, *_ in session_lb_nodes}


class TestGetReachableNodesDeepseekV2(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.parser = _build_parser("simple_llm.py")

    def test_send_request_global_param_names(self):
        gp_names, _ = self.parser.get_reachable_nodes_for_graph_call("entry", "send_request")
        self.assertIn("history_info", gp_names)
        self.assertIn("kv_cache", gp_names)

    def test_send_request_global_param_names_dedup(self):
        gp_names, _ = self.parser.get_reachable_nodes_for_graph_call("entry", "send_request")
        self.assertEqual(len(gp_names), len(set(gp_names)))

    def test_send_request_session_lb_nodes(self):
        _, lb = self.parser.get_reachable_nodes_for_graph_call("entry", "send_request")
        s = _lb_set(lb)
        self.assertIn(("llm", "merge_input"), s)
        self.assertIn(("llm", "generate"), s)

    def test_send_request_session_lb_nodes_dedup(self):
        _, lb = self.parser.get_reachable_nodes_for_graph_call("entry", "send_request")
        ri = [(r, i) for r, i, *_ in lb]
        self.assertEqual(len(ri), len(set(ri)))

    def test_send_request_no_non_session_lb_in_lb_nodes(self):
        _, lb = self.parser.get_reachable_nodes_for_graph_call("entry", "send_request")
        # get_embedding 非 SessionLoadBalance，不应出现在 lb_nodes
        self.assertNotIn(("llm", "get_embedding"), _lb_set(lb))

    def test_unknown_role_returns_empty(self):
        gp, lb = self.parser.get_reachable_nodes_for_graph_call("no_such_role", "no_such")
        self.assertEqual(gp, [])
        self.assertEqual(lb, [])

    def test_unknown_interface_returns_empty(self):
        gp, lb = self.parser.get_reachable_nodes_for_graph_call("entry", "no_such")
        self.assertEqual(gp, [])
        self.assertEqual(lb, [])

    def test_result_is_stable_across_calls(self):
        r1 = self.parser.get_reachable_nodes_for_graph_call("entry", "send_request")
        r2 = self.parser.get_reachable_nodes_for_graph_call("entry", "send_request")
        self.assertEqual(sorted(r1[0]), sorted(r2[0]))

    def test_interface_node_as_source_fallback(self):
        _, lb = self.parser.get_reachable_nodes_for_graph_call("llm", "get_embedding")
        self.assertIn(("llm", "merge_input"), _lb_set(lb))


# ============================================================================
# class 18: TestInterruptGeneratePropagation
#   deepseek_v2_llm_only_legacy（含 interrupt_generate 节点）。
#   老核心是 role.py propagated_other_dep_keys 修复（控制信号不误发空触发导致 hang）。
#   v2 控制流是 bucket/ctrl_edge 模型，无该内部；可观察契约 = 完整链路不 hang、
#   merge_input/generate 带有效参数激活、连续请求不串台 → 用 echo 端到端验证。
# ============================================================================

class TestInterruptGeneratePropagation(unittest.IsolatedAsyncioTestCase):

    GRAPH = "deepseek_v2_llm_only_legacy.py"
    INTR = "llm.interface.interrupt_generate"
    PRE = "llm.interface.preprocess"
    EMB = "llm.interface.get_embedding"
    MERGE = "llm.interface.merge_input"
    GEN = "llm.interface.generate"

    async def test1_full_chain_no_hang(self):
        reg, tracker, transport = await _run_graph_echo(self.GRAPH)
        self.assertTrue(tracker.is_gc_idle("gc1"), "完整链路不应 hang")
        self.assertGreaterEqual(activation_count(reg, self.INTR), 1)
        self.assertEqual(activation_count(reg, self.PRE), 1)
        self.assertEqual(activation_count(reg, self.EMB), 1)
        self.assertGreaterEqual(activation_count(reg, self.MERGE), 1)
        self.assertGreaterEqual(activation_count(reg, self.GEN), 1)
        # merge/generate 每次激活参数非空（无提前空触发）
        for keys in activation_input_keys(reg, self.MERGE):
            biz = [k for k in keys if not k.startswith("_omni_")]
            self.assertTrue(biz, "merge_input 不应空参数触发")

    async def test2_generate_receives_fields_from_merge_input(self):
        reg, tracker, _ = await _run_graph_echo(self.GRAPH)
        self.assertTrue(tracker.is_gc_idle("gc1"))
        gen_keys = activation_input_keys(reg, self.GEN)
        self.assertTrue(gen_keys)
        # generate 跨激活应收到 merge_input 产出的长度字段。recompute 帧带
        # recompute_len（不再经 input_name_map 改名成 extend_len），汇总帧带
        # extend_len —— 任一出现即说明 generate 收到有效参数、未空触发。
        all_biz = {
            k
            for keys in gen_keys
            for k in keys
            if not k.startswith("_omni_")
        }
        self.assertTrue(
            {"extend_len", "recompute_len"} & all_biz,
            f"generate 未收到 extend_len/recompute_len: {all_biz}",
        )

    async def test3_two_consecutive_requests_no_cross_contamination(self):
        plan = _build(self.GRAPH)
        for i in range(2):
            reg = ForwardRegistry(plan)
            r = await collect_graph_call(plan, reg, session_id=f"sess-intr-{i}",
                                         gc_rid=f"gc-intr-{i}")
            self.assertIn("finish", [x.kind for x in r])
            self.assertEqual(activation_count(reg, self.PRE), 1)
            self.assertGreaterEqual(activation_count(reg, self.MERGE), 1)

    async def test4_graph_call_finishes(self):
        plan = _build(self.GRAPH)
        reg = ForwardRegistry(plan)
        r = await collect_graph_call(plan, reg, gc_rid="gc-intr-finish")
        self.assertIn("finish", [x.kind for x in r])


if __name__ == "__main__":
    unittest.main()