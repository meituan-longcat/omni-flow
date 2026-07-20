"""Controller 端到端单测：在内存里把 simple_llm / linear / diamond 几张图跑通。

策略：注入"业务侧 forward 函数"模拟节点行为；driver 注入图入口消息；
观察 transport.history 里目标节点收到的 ARRIVED / SLOT_EOS / UNREACHABLE 帧序列。
直连边已优化为只发 ARRIVED；只有汇聚桶结束 slot 时才需要 SLOT_EOS。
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
from omni_flow.control_flow.runtime.testing.harness import (
    collect_arrived_to,
    collect_to_node,
    collect_unreachable_to,
    run_graph,
)
from omni_flow.control_flow.runtime.bucket import UnreachableReason
from omni_flow.control_flow.runtime.controller import _default_count_decode
from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo
from omni_flow.control_flow.runtime.transport import (
    CtrlKind,
    DiamondRootEntry,
    FrameMessage,
    frame_to_wire,
    wire_to_frame,
)


_TG_DIR = os.path.join(
    os.path.dirname(__file__), "..", "graph", "test_graph",
)


def _build(graph_filename: str):
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


# ============================================================================
# activate_by_count 动态阈值解码
# ============================================================================

class TestDefaultCountDecode(unittest.TestCase):

    def test_decodes_inline_allocation_info(self):
        value = AllocationInfo(
            tensor_name="",
            offset=0,
            size=None,
            dtype="torch.int64",
            shape=(1,),
            value=[2],
        )

        self.assertEqual(_default_count_decode("vae_count", [value]), 2)


# ============================================================================
# Forward 工具：构造各种行为的 forward 函数
# ============================================================================

def fwd_yield_dict(*outputs: Dict[str, Any]):
    """forward 按顺序 yield 给定 dicts。"""
    async def _f(**input_params) -> AsyncIterator[Dict[str, Any]]:
        for o in outputs:
            yield dict(o)
    return _f


def fwd_zero_yield():
    async def _f(**input_params) -> AsyncIterator[Dict[str, Any]]:
        return
        yield  # noqa
    return _f


def fwd_raise(exc: Exception):
    async def _f(**input_params) -> AsyncIterator[Dict[str, Any]]:
        raise exc
        yield  # noqa
    return _f


def fwd_echo(*field_names: str):
    """yield 单帧，从 input_params 里拷贝指定字段输出（field rename 同名）。"""
    async def _f(**input_params) -> AsyncIterator[Dict[str, Any]]:
        out = {fn: input_params.get(fn) for fn in field_names if fn in input_params}
        yield out
    return _f


# ============================================================================
# ARRIVED 原子 EOS wire 协议
# ============================================================================

class TestArrivedImpliesEosWire(unittest.TestCase):

    @staticmethod
    def _message() -> FrameMessage:
        return FrameMessage(
            gc_rid="gc1", graph_id="g", from_node="src", to_node="sink",
            or_group="input_0", slot_id="slot", activation_id="act",
            edge_kind="DATA_FORWARD", producer_yield_idx=0,
            ctrl_kind=CtrlKind.ARRIVED, arrived_implies_eos=True,
            payload={"value": 1},
        )

    def test_round_trip_preserves_arrived_implies_eos(self):
        restored = wire_to_frame(frame_to_wire(self._message()))
        self.assertIsNotNone(restored)
        self.assertTrue(restored.arrived_implies_eos)
        self.assertEqual(restored.ctrl_kind, CtrlKind.ARRIVED)

    def test_old_wire_without_flag_defaults_false(self):
        wire = frame_to_wire(self._message())
        wire.pop("arrived_implies_eos")
        restored = wire_to_frame(wire)
        self.assertIsNotNone(restored)
        self.assertFalse(restored.arrived_implies_eos)

    def test_slot_eos_omits_default_v2_fields_but_keeps_legacy_skeleton(self):
        msg = self._message()
        msg.ctrl_kind = CtrlKind.SLOT_EOS
        msg.arrived_implies_eos = False
        msg.payload = {}

        wire = frame_to_wire(msg)
        self.assertEqual(wire["ctrl_kind"], "SLOT_EOS")
        self.assertNotIn("payload", wire)
        self.assertNotIn("seq_id", wire)
        self.assertNotIn("first_seq", wire)
        self.assertNotIn("diamond_roots", wire)
        self.assertNotIn("arrived_implies_eos", wire)

        restored = wire_to_frame(wire)
        self.assertIsNotNone(restored)
        self.assertEqual(restored.ctrl_kind, CtrlKind.SLOT_EOS)
        self.assertEqual(restored.payload, {})
        self.assertFalse(restored.arrived_implies_eos)
        self.assertIsNone(restored.seq_id)
        self.assertEqual(restored.diamond_roots, [])

    def test_unreachable_round_trip_preserves_only_present_optional_fields(self):
        msg = self._message()
        msg.ctrl_kind = CtrlKind.UNREACHABLE
        msg.arrived_implies_eos = False
        msg.payload = {}
        msg.reason = UnreachableReason.ERROR
        msg.error_payload = {"message": "boom"}
        msg.seq_id = ("src", 7)
        msg.first_seq = ("src", 1)
        msg.diamond_roots = [DiamondRootEntry(
            root_node="root",
            root_activation_id="root-act",
            root_producer_yield_idx=2,
            or_group_at_join="input_0",
        )]

        wire = frame_to_wire(msg)
        self.assertEqual(wire["ctrl_kind"], "UNREACHABLE")
        self.assertEqual(wire["reason"], "error")
        self.assertEqual(wire["error_payload"], {"message": "boom"})
        self.assertEqual(wire["seq_id"], ["src", 7])
        self.assertEqual(wire["first_seq"], ["src", 1])
        self.assertEqual(len(wire["diamond_roots"]), 1)

        restored = wire_to_frame(wire)
        self.assertIsNotNone(restored)
        self.assertEqual(restored.reason, UnreachableReason.ERROR)
        self.assertEqual(restored.error_payload, {"message": "boom"})
        self.assertEqual(restored.seq_id, ("src", 7))
        self.assertEqual(restored.first_seq, ("src", 1))
        self.assertEqual(restored.diamond_roots, msg.diamond_roots)


# ============================================================================
# simple_llm 端到端：happy path
# ============================================================================

class TestSimpleLLMHappy(unittest.IsolatedAsyncioTestCase):

    async def test_happy_path_runs_and_reaches_send_request_wait_finish(self):
        plan = _build("simple_llm.py")

        # 业务侧 forward 表
        forward_fns = {
            # source：yield 5 个 Placeholder 字段一次性
            "entry.graph_call.send_request": fwd_yield_dict({
                "text": "hello",
                "round_id": 7,
                "hash_id": 0xABCD,
                "prefix_len": 1,
                "max_new_tokens": 16,
            }),
            "llm.interface.get_embedding": fwd_yield_dict({
                "input_ids": [1, 2, 3], "text_emb": "EMB",
            }),
            "llm.interface.merge_input": fwd_yield_dict({
                "extend_len": 4, "new_paged_hash_ids": [1],
            }),
            "llm.interface.generate": fwd_yield_dict({
                "output_text": "world",
                "output_tokens": [9, 9, 9],
                "audio_tokens": None,
                "decode_finish": True,
                "step": 0,
            }),
        }

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node="entry.graph_call.send_request",
            payload={
                "text": "hello", "round_id": 7, "hash_id": 0xABCD,
                "prefix_len": 1, "max_new_tokens": 16,
            },
        )

        # GC 应该 idle
        self.assertTrue(tracker.is_gc_idle("gc1"))

        # send_request 在三件套里应该收到 wait_0 的 ARRIVED 包含 output_text/tokens/...
        wait_arrived = [
            m for m in transport.history
            if m.to_node == "entry.graph_call.send_request"
               and m.or_group == "wait_0"
               and m.ctrl_kind == CtrlKind.ARRIVED
        ]
        self.assertEqual(len(wait_arrived), 1, msg=f"history: {[(m.from_node, m.to_node, m.ctrl_kind, m.or_group) for m in transport.history]}")
        self.assertEqual(wait_arrived[0].payload["output_text"], "world")

        # finish_0 也应该有 ARRIVED（generate 出 decode_finish + step）
        finish_arrived = [
            m for m in transport.history
            if m.to_node == "entry.graph_call.send_request"
               and m.or_group == "finish_0"
               and m.ctrl_kind == CtrlKind.ARRIVED
        ]
        self.assertEqual(len(finish_arrived), 1)

        # wait_0 / finish_0 都是无桶的 GraphCall 直连出口：ARRIVED 已即时 push result，
        # 不应再发送接收端必然忽略的 SLOT_EOS。
        direct_sink_eos = [
            m for m in transport.history
            if m.from_node == "llm.interface.generate"
               and m.to_node == "entry.graph_call.send_request"
               and m.or_group in ("wait_0", "finish_0")
               and m.ctrl_kind == CtrlKind.SLOT_EOS
        ]
        self.assertEqual(direct_sink_eos, [])

        # 非累积汇聚桶也使用单帧 ARRIVED 原子提交，不再发送独立 EOS；每条抵达桶的
        # ARRIVED 必须携带 arrived_implies_eos=True，接收端据此同时落数据和 slot_eos。
        bucket_arrived = [
            m for m in transport.history
            if m.ctrl_kind == CtrlKind.ARRIVED
               and plan.has_bucket(m.to_node, m.or_group)
        ]
        self.assertGreater(len(bucket_arrived), 0)
        self.assertTrue(all(m.arrived_implies_eos for m in bucket_arrived))
        bucket_eos = [
            m for m in transport.history
            if m.ctrl_kind == CtrlKind.SLOT_EOS
               and plan.has_bucket(m.to_node, m.or_group)
        ]
        self.assertEqual(bucket_eos, [])


# ============================================================================
# simple_llm 端到端：generate 抛异常 → UNREACHABLE(error) 透传
# ============================================================================

class TestSimpleLLMError(unittest.IsolatedAsyncioTestCase):

    async def test_generate_raises_propagates_unreachable_error(self):
        plan = _build("simple_llm.py")
        forward_fns = {
            "entry.graph_call.send_request": fwd_yield_dict({
                "text": "x", "round_id": 0, "hash_id": 0,
                "prefix_len": 0, "max_new_tokens": 0,
            }),
            "llm.interface.get_embedding": fwd_yield_dict({
                "input_ids": [], "text_emb": None,
            }),
            "llm.interface.merge_input": fwd_yield_dict({
                "extend_len": 0, "new_paged_hash_ids": [],
            }),
            "llm.interface.generate": fwd_raise(RuntimeError("boom")),
        }

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node="entry.graph_call.send_request",
            payload={"text": "x", "round_id": 0, "hash_id": 0, "prefix_len": 0,
                     "max_new_tokens": 0},
        )

        self.assertTrue(tracker.is_gc_idle("gc1"))
        wait_unreach = collect_unreachable_to(transport.history, "entry.graph_call.send_request")
        # 应该收到来自 generate 的 UNREACHABLE(error) 路由到 wait_0 / finish_0
        wait_errs = [m for m in wait_unreach if m.from_node == "llm.interface.generate"]
        self.assertGreaterEqual(len(wait_errs), 1)
        for m in wait_errs:
            self.assertIn(m.reason.value, ("error",))
            self.assertIsNotNone(m.error_payload)
            self.assertIn("boom", m.error_payload["error_msg"])


# ============================================================================
# simple_llm 端到端：generate 0 yield → UNREACHABLE(empty)
# ============================================================================

class TestSimpleLLMEmpty(unittest.IsolatedAsyncioTestCase):

    async def test_generate_zero_yield_produces_unreachable_empty(self):
        plan = _build("simple_llm.py")
        forward_fns = {
            "entry.graph_call.send_request": fwd_yield_dict({
                "text": "x", "round_id": 0, "hash_id": 0,
                "prefix_len": 0, "max_new_tokens": 0,
            }),
            "llm.interface.get_embedding": fwd_yield_dict({
                "input_ids": [], "text_emb": None,
            }),
            "llm.interface.merge_input": fwd_yield_dict({
                "extend_len": 0, "new_paged_hash_ids": [],
            }),
            "llm.interface.generate": fwd_zero_yield(),
        }

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node="entry.graph_call.send_request",
            payload={"text": "x", "round_id": 0, "hash_id": 0, "prefix_len": 0,
                     "max_new_tokens": 0},
        )

        self.assertTrue(tracker.is_gc_idle("gc1"))
        # generate 给 wait_0 / finish_0 都发 UNREACHABLE(empty)
        wait_unreach = collect_unreachable_to(transport.history, "entry.graph_call.send_request")
        self.assertGreaterEqual(
            sum(1 for m in wait_unreach if m.from_node == "llm.interface.generate"),
            1,
        )


if __name__ == "__main__":
    unittest.main()


# ============================================================================
# Multi-indirect 菱形：A → {branch_a, branch_b, direct} → merge → generate
# 验证 §4.1 规则 C 菱形累积 + critical_slot 全部到齐
# ============================================================================

class TestDiamondMultiIndirect(unittest.IsolatedAsyncioTestCase):

    async def test_three_branch_diamond_merges_and_generates(self):
        plan = _build("diamond_multi_indirect.py")

        # 看图字段：preprocess yield {to_a, to_b, ...}；branch_a/b 各 yield 字段；
        # merge_input 收齐三路输入后 yield merged；generate yield output_text
        from omni_flow.control_flow.graph.graph_parser import GraphParser
        gp = GraphParser(
            os.path.join(_TG_DIR, "diamond_multi_indirect.py"),
            cur_role=None,
        )
        # 收集 source_node 真实是哪一个 + 其字段集
        sg = gp.structured_graph
        # 找 send_request 的输入字段（Placeholder 列表）
        send_node_key = None
        for nk in sg.graph_call_nodes:
            send_node_key = nk
            break
        sr = sg.graph_call_nodes[send_node_key]
        sr_fields = set()
        for grp in sr.inputs_or:
            for d in grp:
                if d.local_name and d.local_name.startswith("Placeholder"):
                    name = d.local_name.split('"')[1]
                    sr_fields.add(name)

        # forward_fns：让每个节点把它接收到的 input 字段全部 echo 给输出
        # （足够让下游汇聚桶 happy）
        plan_nodes = sorted(plan.nodes)
        forward_fns = {}
        for n in plan_nodes:
            outs = plan.node_output_fields(n)
            if not outs:
                # 终端无输出节点（如 send_request 的 sink 端）—— 给一个空 yield
                forward_fns[n] = fwd_yield_dict({})
                continue
            data = {f: f"{n}/{f}" for f in outs}
            forward_fns[n] = fwd_yield_dict(data)

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=send_node_key,
            payload={f: f"P/{f}" for f in sr_fields},
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"history len={len(transport.history)}")

        # generate 应该被激活并发出 wait_0/finish_0 的 ARRIVED
        wait_arr = [
            m for m in transport.history
            if m.to_node == send_node_key
               and m.or_group == "wait_0"
               and m.ctrl_kind == CtrlKind.ARRIVED
        ]
        # 至少一条 ARRIVED 抵达 send_request 的 wait_0
        self.assertGreaterEqual(len(wait_arr), 1,
            msg="diamond_multi_indirect should reach send_request.wait_0")


# ============================================================================
# Linear chain：5 段直连 + entry 也直连 generate
# ============================================================================

class TestLinearChainHappy(unittest.IsolatedAsyncioTestCase):

    async def test_linear_chain_runs_through(self):
        plan = _build("linear_chain_five.py")
        # 让所有节点 echo
        forward_fns = {}
        for n in plan.nodes:
            outs = plan.node_output_fields(n)
            forward_fns[n] = fwd_yield_dict({f: f"v/{n}/{f}" for f in outs})
        # 找 source_node
        source_node = next(iter(plan.graph_call_nodes))
        sr = plan.graph_call_nodes[source_node]
        payload = {}
        for grp in sr.inputs_or:
            for d in grp:
                if d.local_name and d.local_name.startswith("Placeholder"):
                    name = d.local_name.split('"')[1]
                    payload[name] = f"P/{name}"

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=source_node, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))

        # 应该有 wait_0 ARRIVED 抵达 source_node
        wait_arr = [m for m in transport.history
                    if m.to_node == source_node
                       and m.or_group == "wait_0"
                       and m.ctrl_kind == CtrlKind.ARRIVED]
        self.assertGreaterEqual(len(wait_arr), 1)


# ============================================================================
# name_map（§9.2）：_apply_name_map 静态判据 + StaticPlan 暴露
# ============================================================================

class TestNameMap(unittest.TestCase):
    """input_name_map / output_name_map 的 rename 语义。"""

    def test_apply_name_map_renames_hit_keys(self):
        from omni_flow.control_flow.runtime.controller import NodeController
        out = NodeController._apply_name_map(
            {"recompute_len": 7, "prefix_len": 3},
            {"recompute_len": "extend_len"},
        )
        # 命中的 key 改名，未命中的原样保留
        self.assertEqual(out, {"extend_len": 7, "prefix_len": 3})

    def test_apply_name_map_empty_is_noop_copy(self):
        from omni_flow.control_flow.runtime.controller import NodeController
        src = {"a": 1}
        out = NodeController._apply_name_map(src, {})
        self.assertEqual(out, {"a": 1})
        self.assertIsNot(out, src)  # 浅拷贝，不改原 dict

    def test_static_plan_exposes_input_name_map(self):
        plan = _build("example_deepseek.py")
        # generate 不再声明 input_name_map（recompute_len→extend_len 改名已下沉到
        # 后端 generate 的 extend_len 兜底初始化）；未声明 name_map 的节点返回空 dict。
        self.assertEqual(
            plan.input_name_map("llm.interface.generate"),
            {},
        )
        self.assertEqual(plan.output_name_map("llm.interface.generate"), {})
        self.assertEqual(plan.input_name_map("llm.interface.parse_request"), {})


class TestPassthroughKeys(unittest.TestCase):
    """passthrough_keys 的存在、缺失和冲突语义。"""

    def test_injects_present_key_and_missing_none(self):
        from omni_flow.control_flow.runtime.controller import NodeController

        output = {"generated": "ok"}
        result = NodeController._inject_passthrough(
            output,
            {"trace_id": "req-1"},
            {
                "trace_id": {},
                "optional": {"return_none_if_missing": True},
                "absent": {},
            },
        )

        self.assertEqual(result, {
            "generated": "ok", "trace_id": "req-1", "optional": None,
        })
        self.assertEqual(output, {"generated": "ok"})

    def test_rejects_conflict_with_forward_output(self):
        from omni_flow.control_flow.runtime.controller import NodeController

        with self.assertRaisesRegex(ValueError, "passthrough key 'trace_id' conflict"):
            NodeController._inject_passthrough(
                {"trace_id": "from-forward"},
                {"trace_id": "from-input"},
                {"trace_id": {}},
            )


class TestPassthroughKeysE2E(unittest.IsolatedAsyncioTestCase):
    """透传字段在 input rename 后取值、output rename 前注入并参与下游分发。"""

    async def test_passthrough_runs_between_input_and_output_name_maps(self):
        import tempfile

        src = '''
from omni_flow.control_flow.graph.graph_define import Graph, Placeholder, Role
entry = Role(); worker = Role()
request_id = Placeholder()
generated, echoed_id, optional = worker.generate(
    inputs=[request_id],
    input_name_map={"request_id": "trace_id"},
    passthrough_keys={
        "trace_id": {},
        "missing": {"return_none_if_missing": True},
    },
    output_name_map={"trace_id": "echoed_id", "missing": "optional"},
)
done = worker.collect(inputs=[generated, echoed_id, optional])
entry._graph_call(
    name="send_request", inputs=[request_id], finish_flags=[done],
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

        collected = []

        async def source(**_kwargs):
            yield {"request_id": "req-1"}

        async def generate(**kwargs):
            self.assertEqual(kwargs["trace_id"], "req-1")
            yield {"generated": "ok"}

        async def collect(**kwargs):
            collected.append(dict(kwargs))
            yield {"done": True}

        await run_graph(
            plan=plan,
            forward_fns={
                "entry.graph_call.send_request": source,
                "worker.interface.generate": generate,
                "worker.interface.collect": collect,
            },
            source_node="entry.graph_call.send_request",
            payload={"request_id": "req-1"},
        )

        self.assertEqual(len(collected), 1)
        self.assertEqual(collected[0]["generated"], "ok")
        self.assertEqual(collected[0]["echoed_id"], "req-1")
        self.assertIsNone(collected[0]["optional"])


class TestNameMapPairs(unittest.TestCase):
    """name_map_pairs 条件式配对 rename（§9.2）。"""

    def test_parse_name_map_pairs(self):
        from omni_flow.control_flow.graph.static_plan import _parse_name_map_pairs
        r = _parse_name_map_pairs([
            "full_text_ids->input_ids:text_emb->full_text_emb",  # 完整对
            "a->b",          # 仅 input，无 output
            "bad-rule",      # 非法，跳过
            "x->y:z->w",     # 完整对
        ])
        self.assertEqual(r, [
            ("full_text_ids", "input_ids", {"text_emb": "full_text_emb"}),
            ("a", "b", {}),
            ("x", "y", {"z": "w"}),
        ])

    def test_apply_name_map_pairs_conditional(self):
        """模拟 _run_forward 的触发判定：带过 input_src 才触发 input+output rename。"""
        from omni_flow.control_flow.runtime.controller import NodeController
        rules = [("full_text_ids", "input_ids", {"text_emb": "full_text_emb"})]

        # case A：input 带了 full_text_ids → 触发
        params = {"full_text_ids": 1, "other": 2}
        triggered_out = {}
        pair_in = {}
        for in_src, in_dst, out_sub in rules:
            if in_src in params:
                pair_in[in_src] = in_dst
                triggered_out.update(out_sub)
        renamed = NodeController._apply_name_map(params, pair_in)
        self.assertEqual(renamed, {"input_ids": 1, "other": 2})
        self.assertEqual(triggered_out, {"text_emb": "full_text_emb"})
        # output 侧：带 text_emb → 改名
        out = NodeController._apply_name_map({"text_emb": 9}, triggered_out)
        self.assertEqual(out, {"full_text_emb": 9})

        # case B：input 没带 full_text_ids → 不触发
        params2 = {"other": 2}
        triggered2 = {}
        pair_in2 = {}
        for in_src, in_dst, out_sub in rules:
            if in_src in params2:
                pair_in2[in_src] = in_dst
                triggered2.update(out_sub)
        self.assertEqual(pair_in2, {})
        self.assertEqual(triggered2, {})
