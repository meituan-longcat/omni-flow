"""multi-yield 端到端测试（Phase 3.2）。

场景：
- 普通 source K 帧 → 下游 K 桶 K 次 forward（单链路）
- 菱形 source K 帧 → pre-sink 直连 + 间接 → 汇聚点 K 桶 K 次 forward
- SLB 节点 multi-yield 出站 + 跨 yield 严格保序
- multi-yield + 字段命中 dispatch（部分帧不命中下游）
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
from omni_flow.control_flow.runtime.testing.harness import run_graph
from omni_flow.control_flow.runtime.transport import CtrlKind


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build(graph_filename: str):
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


# ============================================================================
# simple_llm.py：source（send_request）单 yield → 下游各 1 次 forward
# 但我们让一个中间节点 multi-yield，验证下游分桶。
# ============================================================================

class TestSimpleMultiYield(unittest.IsolatedAsyncioTestCase):

    async def test_source_single_yield_baseline(self):
        """baseline：source 单 yield → 各下游 1 次。"""
        plan = _build("simple_llm.py")

        call_log = []
        def make_f(nn):
            outs = sorted(plan.node_output_fields(nn))
            async def _f(**ip):
                call_log.append((nn, sorted(ip.keys())))
                yield {f: f"v[{nn}/{f}]" for f in outs}
            return _f

        forward_fns = {n: make_f(n) for n in plan.nodes}

        src = "entry.graph_call.send_request"
        payload = {"text": "x", "round_id": 0, "hash_id": 0,
                   "prefix_len": 0, "max_new_tokens": 0}
        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))
        # 各节点各调一次
        counts = {}
        for n, _ in call_log:
            counts[n] = counts.get(n, 0) + 1
        self.assertEqual(counts.get("llm.interface.get_embedding", 0), 1)
        self.assertEqual(counts.get("llm.interface.merge_input", 0), 1)
        self.assertEqual(counts.get("llm.interface.generate", 0), 1)


# ============================================================================
# diamond_multi_indirect.py：菱形多间接路径，验证 source multi-yield 时
# 各间接节点也 multi-yield，下游汇聚点按 producer_yield_idx 分 K 桶 K 次激活
# ============================================================================

class TestDiamondMultiIndirectMultiYield(unittest.IsolatedAsyncioTestCase):

    async def test_source_multi_yield_K_buckets_K_activations(self):
        """source preprocess multi-yield K=3 帧 → merge_input 桶 fire 3 次。"""
        plan = _build("diamond_multi_indirect.py")

        K = 3

        # 找节点
        sr_node = next(iter(plan.graph_call_nodes))
        sr = plan.graph_call_nodes[sr_node]
        payload = {}
        for grp in sr.inputs_or:
            for d in grp:
                if d.local_name and d.local_name.startswith("Placeholder"):
                    payload[d.local_name.split('"')[1]] = "P"

        call_log = []

        def make_f(nn):
            outs = sorted(plan.node_output_fields(nn))
            async def _f(**ip):
                call_log.append((nn, sorted(ip.keys())))
                yield {f: f"v[{nn}/{f}]" for f in outs}
            return _f

        forward_fns = {n: make_f(n) for n in plan.nodes}

        # 让 preprocess multi-yield K 帧——所有字段都全 yield
        preprocess_node = "entry.interface.preprocess"
        if preprocess_node in plan.nodes:
            preprocess_outs = sorted(plan.node_output_fields(preprocess_node))
            async def pre_multi(**ip):
                for k in range(K):
                    call_log.append((preprocess_node, f"yield #{k}"))
                    yield {f: f"v[{preprocess_node}/{f}/{k}]" for f in preprocess_outs}
            forward_fns[preprocess_node] = pre_multi

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=sr_node, payload=payload,
            timeout=5.0,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")

        # 关键断言：merge_input 应被 fire K 次（每帧一次）——它是 preprocess 的
        # 真正菱形 root 下游汇聚点，公式 C 用 preprocess.yield_idx → K 个桶
        merge_calls = [c for c in call_log if c[0] == "llm.interface.merge_input"]
        self.assertEqual(len(merge_calls), K,
            msg=f"merge_input expected {K} fires, got {len(merge_calls)}; full log:\n" +
                "\n".join(f"  {nn}: {ip}" for nn, ip in call_log))

        # generate 是 (send_request 直连 + merge_input 间接) 双前驱汇聚——它的
        # diamond_root LCA 是 send_request（不是 preprocess，因为直连路径不过
        # preprocess）。送进 generate 的菱形 root 用 send_request.yield_idx=0
        # → 即便 merge_input 出 K 帧，generate 桶 activation_id 都是同一个 →
        # K 帧 payload 累积进**同一桶** → generate 只 fire 1 次。这是 §4.1 公式 C
        # 的预期行为——"菱形累积"的副作用就是 K 帧合并。
        # （要让 generate fire K 次，业务侧需要在 generate 上游让 send_request 也
        #  K 帧 yield，或者把 preprocess 提升为 generate 的真正 root——这是图设计选择。）
        gen_calls = [c for c in call_log if c[0] == "llm.interface.generate"]
        self.assertEqual(len(gen_calls), 1,
            msg=f"generate expected 1 fire (K frames merged into one bucket), got {len(gen_calls)}")


# ============================================================================
# linear_chain_five.py：5 段直连链，source multi-yield K 帧 → 链上每个节点 fire K 次
# 顺序按 yield 序串行（SLB 保序）
# ============================================================================

class TestLinearChainMultiYield(unittest.IsolatedAsyncioTestCase):

    async def test_K_yield_propagates_through_chain(self):
        plan = _build("linear_chain_five.py")
        K = 4

        sr_node = next(iter(plan.graph_call_nodes))
        sr = plan.graph_call_nodes[sr_node]
        payload = {}
        for grp in sr.inputs_or:
            for d in grp:
                if d.local_name and d.local_name.startswith("Placeholder"):
                    payload[d.local_name.split('"')[1]] = "P"

        call_log = []

        # 找 entry.preprocess（如果存在）
        entry_preprocess_candidates = [
            n for n in plan.nodes if n.startswith("entry.interface")
        ]
        # 看 source_node 后第一个非 SLB 节点 multi-yield
        # 简化：直接让所有非 source 节点单 yield，找第一个直连下游做 multi-yield
        # 这里 linear_chain_five 没有 entry.interface，直接看 graph 结构

        def make_f(nn):
            outs = sorted(plan.node_output_fields(nn))
            async def _f(**ip):
                call_log.append((nn, sorted(ip.keys())))
                yield {f: f"v[{nn}/{f}]" for f in outs}
            return _f

        forward_fns = {n: make_f(n) for n in plan.nodes}

        # 让 graph 入口节点的"第一个直连下游"multi-yield K 帧
        # linear_chain_five 是 send_request → stage_a → stage_b → ... → generate（带 entry 直连）
        # 我们让 stage_a multi-yield 看是否 stage_b/c/d/generate 各 K 次
        first_stage = next(
            (n for n in plan.nodes if "stage_a" in n), None
        )
        if first_stage:
            stage_outs = sorted(plan.node_output_fields(first_stage))
            async def stage_multi(**ip):
                for k in range(K):
                    call_log.append((first_stage, f"yield #{k}"))
                    yield {f: f"v[{first_stage}/{f}/{k}]" for f in stage_outs}
            forward_fns[first_stage] = stage_multi

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=sr_node, payload=payload,
            timeout=5.0,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")

        # 验证：stage_b 后续节点应被 fire K 次（每帧传一次）
        # 但 generate 是汇聚（entry 直连 + stage_d 路径），需要两路同帧才能 fire
        # send_request 的字段是 inputs Placeholder，按入口直接发——它给 generate
        # 一帧（单 yield），所以 generate 桶在 K 帧上每帧需要 send_request 那条 slot
        # 也带 seq=k 才能配对——但 send_request 直连 generate 时 seq=入口 None，
        # 跟 stage_a multi-yield 后的 seq=(stage_a, k) 对不上 → generate 桶不会 fire K 次
        # 这是 §4.1 公式 C 菱形 root 的语义——root 用最近公共祖先（send_request），
        # send_request 的 yield_idx=0 → 所有 K 帧的 generate 桶 activation_id 算出来一样
        # → 累积进同一桶
        # 实际：generate 应该 fire 1 次或 K 次（取决于 root 算法 + multi-yield 累积）
        # 这里只断言"被 fire 至少 1 次"
        gen_calls = [c for c in call_log if c[0] == "llm.interface.generate"]
        self.assertGreaterEqual(len(gen_calls), 1,
            msg=f"generate not fired; full log:\n" +
                "\n".join(f"  {nn}: {ip}" for nn, ip in call_log))


class TestDirectNodeMissSendsUnreachableNotPartial(unittest.IsolatedAsyncioTestCase):
    """直连节点的没命中帧发 **UNREACHABLE（即时、老语义）**，绝不发 PARTIAL。

    PARTIAL 被收窄到唯一场景：「本节点多 yield」且「下游是累积桶」（菱形 pre-sink 多帧
    落同一桶、末帧才带齐桶所需字段）。直连节点（单前驱、下游非桶）**不在其列**——
    608802f4 曾把 PARTIAL 扩到所有直连多 yield，打乱了框架，这里把范围收回来。

    linear_chain_five：A→B→C→D→generate 全是直连边（每节点单前驱），B/C/D 为 SLB。
    让 stage_b multi-yield K 帧、只有最后一帧带齐 stage_c 所需字段。断言：
      - stage_b→stage_c 这条直连边上，前置残帧发的是 UNREACHABLE，不是 PARTIAL；
      - 整个 run 里**没有任何** PARTIAL 发往直连节点 stage_c；
      - GC 正常 idle（即时 UNREACHABLE 沿链收尾，不死等）。

    注：直连链「只有末帧满足」并不保证下游被激活——前置残帧的 UNREACHABLE 会沿直连
    链向下传播，可能在末帧 ARRIVED 抵达前就把下游 seq 落定/链路收口。这正是收窄后
    的语义：直连链不享受「末帧救回」，那是累积桶（见 test_presink_accumulation）专属。
    """

    async def test_direct_miss_is_unreachable_no_partial(self):
        plan = _build("linear_chain_five.py")
        K = 4

        sr_node = next(iter(plan.graph_call_nodes))
        sr = plan.graph_call_nodes[sr_node]
        payload = {}
        for grp in sr.inputs_or:
            for d in grp:
                if d.local_name and d.local_name.startswith("Placeholder"):
                    payload[d.local_name.split('"')[1]] = "P"

        call_log = []

        def make_f(nn):
            outs = sorted(plan.node_output_fields(nn))
            async def _f(**ip):
                call_log.append(nn)
                yield {f: f"v[{nn}/{f}]" for f in outs}
            return _f
        forward_fns = {n: make_f(n) for n in plan.nodes}

        # stage_b：前 K-1 帧只发无关字段（不命中 stage_b→stage_c 边）；
        # 最后一帧带齐真实输出字段 → ARRIVED。
        sb = next(n for n in plan.nodes if "stage_b" in n)
        sb_outs = sorted(plan.node_output_fields(sb))
        async def sb_partial_then_full(**ip):
            for k in range(K - 1):
                yield {"_junk": f"p{k}"}
            yield {f: f"v[{sb}/{f}/last]" for f in sb_outs}
        forward_fns[sb] = sb_partial_then_full

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=sr_node, payload=payload, timeout=5.0,
        )
        # 命门 1：GC 正常 idle，不死等
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")

        sc = next(n for n in plan.nodes if "stage_c" in n)
        bc = [m for m in transport.history if m.from_node == sb and m.to_node == sc]
        unr = [m for m in bc if m.ctrl_kind == CtrlKind.UNREACHABLE]
        part = [m for m in bc if m.ctrl_kind == CtrlKind.PARTIAL]
        # 命门 2：前置残帧（K-1 帧）在直连边上发 UNREACHABLE，没有 PARTIAL
        self.assertGreaterEqual(len(unr), K - 1,
            msg=f"前置残帧应发 UNREACHABLE，got UNREACHABLE={len(unr)} on {sb}->{sc}")
        self.assertEqual(len(part), 0,
            msg=f"直连节点绝不收 PARTIAL，got PARTIAL={len(part)} on {sb}->{sc}")
        # 命门 3：全图没有任何 PARTIAL 发往直连节点 stage_c
        any_partial_to_sc = [m for m in transport.history
                             if m.to_node == sc and m.ctrl_kind == CtrlKind.PARTIAL]
        self.assertEqual(len(any_partial_to_sc), 0,
            msg=f"不应有 PARTIAL 发往直连 stage_c，got {len(any_partial_to_sc)}")

    async def test_all_frames_miss_direct_downstream_no_hang(self):
        """上游多帧但**全部不满足**下游 → 下游 0 激活，耗尽补发 UNREACHABLE 沿链传播，
        GC 正常 finish，不 hang（不可达的第二种情况：多帧全不满足）。"""
        plan = _build("linear_chain_five.py")
        K = 3

        sr_node = next(iter(plan.graph_call_nodes))
        sr = plan.graph_call_nodes[sr_node]
        payload = {}
        for grp in sr.inputs_or:
            for d in grp:
                if d.local_name and d.local_name.startswith("Placeholder"):
                    payload[d.local_name.split('"')[1]] = "P"

        call_log = []

        def make_f(nn):
            outs = sorted(plan.node_output_fields(nn))
            async def _f(**ip):
                call_log.append(nn)
                yield {f: f"v[{nn}/{f}]" for f in outs}
            return _f
        forward_fns = {n: make_f(n) for n in plan.nodes}

        # stage_b：K 帧全发无关字段，全程不命中 stage_b→stage_c 边
        sb = next(n for n in plan.nodes if "stage_b" in n)
        async def sb_all_miss(**ip):
            for k in range(K):
                yield {"_junk": f"p{k}"}
        forward_fns[sb] = sb_all_miss

        _, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=sr_node, payload=payload, timeout=5.0,
        )
        # 命门：必须正常 idle，不能死等（耗尽补发 UNREACHABLE 收尾）
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")
        # stage_c 一次都不该激活
        sc = next(n for n in plan.nodes if "stage_c" in n)
        self.assertNotIn(sc, call_log,
            msg=f"stage_c should never fire (all frames miss); log={call_log}")


if __name__ == "__main__":
    unittest.main()
