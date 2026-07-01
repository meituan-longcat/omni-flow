"""端到端跑 omni_flow/examples/ 下三张真实业务 graph：

- example_deepseek.py   （deepseek_v2_llm_only/graph.py）
- example_flux.py       （flux_diffusion_split/graph.py）
- example_hunyuan_und.py（hunyuan_image3_understanding/graph.py）

策略：用 fwd_yield_dict echo 模拟业务侧 forward；source 注入 Placeholder 字段，
观察是否能让 send_request 收到 wait_outputs / finish_flags 的 ARRIVED。
"""

from __future__ import annotations

import contextlib
import io
import os
import unittest
from typing import Any, AsyncIterator, Dict, Tuple

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan, StaticPlan
from omni_flow.control_flow.runtime.testing.harness import (
    collect_arrived_to,
    collect_unreachable_to,
    run_graph,
)
from omni_flow.control_flow.runtime.transport import CtrlKind


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build(graph_filename: str) -> StaticPlan:
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


def _fwd_yield(out: Dict[str, Any]):
    async def _f(**ip) -> AsyncIterator[Dict[str, Any]]:
        yield dict(out)
    return _f


def _build_echo_forward_fns(plan: StaticPlan) -> Dict[str, Any]:
    """每个节点 yield 它"应该输出的字段集"，值用 'node/field' 占位。"""
    fns = {}
    for n in plan.nodes:
        outs = plan.node_output_fields(n)
        if outs:
            fns[n] = _fwd_yield({f: f"v[{n}/{f}]" for f in outs})
        else:
            fns[n] = _fwd_yield({})
    return fns


def _source_node_and_payload(plan: StaticPlan) -> Tuple[str, Dict[str, Any]]:
    """找 source（唯一的 graph_call_node），返回 (node_key, payload dict)。"""
    src = next(iter(plan.graph_call_nodes))
    sr = plan.graph_call_nodes[src]
    payload = {}
    for grp in sr.inputs_or:
        for d in grp:
            if d.local_name and d.local_name.startswith("Placeholder"):
                name = d.local_name.split('"')[1]
                payload[name] = f"P[{name}]"
    return src, payload


class TestExampleDeepseek(unittest.IsolatedAsyncioTestCase):

    async def test_runs_to_send_request_wait(self):
        plan = _build("example_deepseek.py")
        forward_fns = _build_echo_forward_fns(plan)
        src, payload = _source_node_and_payload(plan)
        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")
        # 应该有 wait_0 ARRIVED
        wait_arr = [m for m in transport.history
                    if m.to_node == src and m.or_group == "wait_0"
                       and m.ctrl_kind == CtrlKind.ARRIVED]
        self.assertGreaterEqual(len(wait_arr), 1, msg=self._dbg_history(transport, src))

    @staticmethod
    def _dbg_history(transport, src):
        lines = []
        for m in transport.history:
            tag = ""
            if m.to_node == src:
                tag = "  <-- "
            lines.append(f"{tag}{m.from_node} -> {m.to_node} | {m.or_group} | {m.ctrl_kind.value}"
                         f" reason={m.reason} payload_keys={list(m.payload.keys())}")
        return "\n" + "\n".join(lines)


class TestExampleFlux(unittest.IsolatedAsyncioTestCase):

    async def test_runs_to_send_request_wait(self):
        plan = _build("example_flux.py")
        forward_fns = _build_echo_forward_fns(plan)
        src, payload = _source_node_and_payload(plan)
        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")
        wait_arr = [m for m in transport.history
                    if m.to_node == src and m.or_group == "wait_0"
                       and m.ctrl_kind == CtrlKind.ARRIVED]
        self.assertGreaterEqual(len(wait_arr), 1)


class TestExampleHunyuanUnd(unittest.IsolatedAsyncioTestCase):

    async def test_runs_to_send_request_wait(self):
        plan = _build("example_hunyuan_und.py")
        forward_fns = _build_echo_forward_fns(plan)
        src, payload = _source_node_and_payload(plan)
        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")
        wait_arr = [m for m in transport.history
                    if m.to_node == src and m.or_group == "wait_0"
                       and m.ctrl_kind == CtrlKind.ARRIVED]
        self.assertGreaterEqual(len(wait_arr), 1)


if __name__ == "__main__":
    unittest.main()


# ============================================================================
# Hunyuan understanding：preprocess 多次 yield + modality fanout
# 这个场景是 §9.1 字段命中 dispatch 的核心：图文请求时 preprocess 按 modality
# 切 run，每帧只 yield text 字段 / 只 yield image 字段；下游 get_embedding /
# vision.encode 各自接 text / image 帧；prefix_matching / generate 汇聚两路。
# ============================================================================

class TestHunyuanUndMultiYield(unittest.IsolatedAsyncioTestCase):

    async def test_modality_fanout_text_only(self):
        """单纯 text：preprocess 单 yield 出 text 字段。"""
        plan = _build("example_hunyuan_und.py")
        src, payload = _source_node_and_payload(plan)

        # preprocess 按 example_hunyuan_und graph 的输出字段集
        preprocess_fields = sorted(plan.node_output_fields("llm.interface.preprocess"))
        # 只 yield 与 text 路径相关的字段（让 vision.encode 路径走 UNREACHABLE）
        # 看图：text_ids 走 get_embedding；image 走 vision.encode
        # 我们只 yield request_step / text_ids / max_new_tokens / sampling_params /
        # input_extra_infos —— 不带 image 字段
        forward_fns = _build_echo_forward_fns(plan)
        # 覆盖 preprocess：文字单帧
        text_fields = {f for f in preprocess_fields if f != "image" and f != "hash_id" and f != "pad_token_id"}
        forward_fns["llm.interface.preprocess"] = _fwd_yield(
            {f: f"P/{f}" for f in text_fields}
        )

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")
        # 应该有 wait_0 ARRIVED
        wait_arr = [m for m in transport.history
                    if m.to_node == src and m.or_group == "wait_0"
                       and m.ctrl_kind == CtrlKind.ARRIVED]
        self.assertGreaterEqual(len(wait_arr), 1)

    async def test_modality_fanout_multi_yield(self):
        """图文请求：preprocess yield 两次——一次 text 字段，一次 image 字段。
        验证字段命中 dispatch + activation_id 分桶（每次 yield 各自一组下游桶）。
        """
        plan = _build("example_hunyuan_und.py")
        src, payload = _source_node_and_payload(plan)

        # 业务侧 forward：preprocess multi-yield
        async def preprocess_fwd(**ip):
            # 第一帧：text 字段 + 共用元数据
            yield {
                "request_step": 0,
                "text_ids": "TEXT_TOKENS",
                "max_new_tokens": 32,
                "sampling_params": {},
                "input_extra_infos": {},
            }
            # 第二帧：image 字段 + 共用元数据
            yield {
                "request_step": 0,
                "image": "IMAGE_PIXELS",
                "hash_id": 0xAB,
                "pad_token_id": 1,
                "max_new_tokens": 32,
                "sampling_params": {},
                "input_extra_infos": {},
            }

        forward_fns = _build_echo_forward_fns(plan)
        forward_fns["llm.interface.preprocess"] = preprocess_fwd

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload,
            timeout=5.0,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")

        # 验证 1：preprocess 出去的两帧应该产生不同 activation_id 的下游激活
        # 看 get_embedding 收到的 ARRIVED 帧（应该 1 帧——只 text 帧命中 text_ids）
        embed_arr = [m for m in transport.history
                     if m.to_node == "llm.interface.get_embedding"
                        and m.ctrl_kind == CtrlKind.ARRIVED]
        # get_embedding 是**直连节点**（单前驱 preprocess）。image 帧不命中 text_ids
        # → 发即时 UNREACHABLE（不是 PARTIAL）。PARTIAL 已收窄到「多 yield + 累积桶」，
        # 直连节点不在其列：本帧没命中即本帧结论，照老语义 UNREACHABLE。
        embed_partial = [m for m in transport.history
                         if m.to_node == "llm.interface.get_embedding"
                            and m.ctrl_kind == CtrlKind.PARTIAL]
        embed_unr = [m for m in transport.history
                     if m.to_node == "llm.interface.get_embedding"
                        and m.ctrl_kind == CtrlKind.UNREACHABLE]
        self.assertEqual(len(embed_arr), 1, msg=f"embed_arr={len(embed_arr)}")
        self.assertEqual(len(embed_partial), 0,
            msg=f"直连节点不发 PARTIAL，got {len(embed_partial)}")
        self.assertEqual(len(embed_unr), 1,
            msg=f"image 帧不命中直连 get_embedding → 即时 UNREACHABLE，got {len(embed_unr)}")

        # 看 vision.encode 收到的 —— 反过来：image 帧命中、text 帧不命中（UNREACHABLE）
        vis_arr = [m for m in transport.history
                   if m.to_node == "vision.interface.encode"
                      and m.ctrl_kind == CtrlKind.ARRIVED]
        vis_partial = [m for m in transport.history
                       if m.to_node == "vision.interface.encode"
                          and m.ctrl_kind == CtrlKind.PARTIAL]
        vis_unr = [m for m in transport.history
                   if m.to_node == "vision.interface.encode"
                      and m.ctrl_kind == CtrlKind.UNREACHABLE]
        self.assertEqual(len(vis_arr), 1)
        self.assertEqual(len(vis_partial), 0)
        self.assertEqual(len(vis_unr), 1)

        # 验证 2：命中帧与非命中帧的 activation_id 不同（multi-yield 分桶/分激活）
        self.assertNotEqual(embed_arr[0].activation_id, embed_unr[0].activation_id)
        self.assertNotEqual(vis_arr[0].activation_id, vis_unr[0].activation_id)

        # 验证 3：能抵达 send_request.wait_0
        wait_arr = [m for m in transport.history
                    if m.to_node == src and m.or_group == "wait_0"
                       and m.ctrl_kind == CtrlKind.ARRIVED]
        # 至少一帧 wait_0 ARRIVED（generate 跑了至少一次）
        self.assertGreaterEqual(len(wait_arr), 1)


# ============================================================================
# 回归：多模态 fan-out → 多个【汇聚桶】OR-group 喂同一个 SLB 节点。
# 复现真实 hunyuan TI2T（graph_understand：text/vit/vae 三路汇聚桶 + SLB
# prefix_matching）的卡死：多 yield 源的不同帧只命中其中一个汇聚桶组，其余
# 组在该帧必须落定 SLB 才能逐帧推进。修复前框架对"per-seq 分裂桶的没命中边"
# 只发软 PARTIAL（汇聚桶 no-op）→ 那些组永不落定 → SLB 卡在第 0 帧 → decode
# 帧的 generate 永不激活。
#
# 注意：example_hunyuan_und.py 的 prefix_matching 只有 image 一个汇聚桶组
# （text/request_step 是直连组），凑不出"多个汇聚桶组互相竞争 SLB 落定"的
# 场景，故漏过此 bug。本用例用 multi_modal_join_slb.py（text/a/b 三个都是
# 2-前驱汇聚桶）才能复现。
# ============================================================================

class TestMultiModalJoinBucketSLB(unittest.IsolatedAsyncioTestCase):

    async def test_multi_yield_advances_through_join_bucket_slb(self):
        plan = _build("multi_modal_join_slb.py")
        # 前置确认：merge 的 text/a/b 三组确是汇聚桶（≥2 前驱），否则复现不出
        mg = "llm.interface.merge"
        buckets = [g for g in plan.or_groups(mg) if plan.has_bucket(mg, g)]
        self.assertGreaterEqual(
            len(buckets), 3,
            msg=f"merge 应有 ≥3 个汇聚桶组才能复现，实际 {buckets}")

        src, payload = _source_node_and_payload(plan)

        async def preprocess_fwd(**ip):
            # 帧0 text / 帧1 a(vit) / 帧2 b(vae) / 帧3 text-decode(max_new_tokens>0)
            yield {"request_step": 0, "text_ids": "T0", "max_new_tokens": 0}
            yield {"request_step": 0, "a_img": "A", "hash_id": 1, "pad": 1, "max_new_tokens": 0}
            yield {"request_step": 0, "b_img": "B", "hash_id": 1, "pad": 1, "max_new_tokens": 0}
            yield {"request_step": 0, "text_ids": "T3", "max_new_tokens": 32}

        forward_fns = _build_echo_forward_fns(plan)
        forward_fns["llm.interface.preprocess"] = preprocess_fwd

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload, timeout=6.0,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")

        # merge(SLB) 必须对全部 4 个 seq 都激活（逐帧推进，没卡在某个汇聚桶组）
        merge_arr = [m for m in transport.history
                     if m.to_node == mg and m.ctrl_kind == CtrlKind.ARRIVED]
        merge_seqs = {m.seq_id for m in merge_arr if m.seq_id is not None}
        self.assertGreaterEqual(
            len(merge_seqs), 4,
            msg=f"merge SLB 应跨 4 个 seq 推进，实际 {sorted(str(s) for s in merge_seqs)}")

        # decode 帧（末帧）必须真正跑到 generate → wait_0 ARRIVED。
        # 修复前 SLB 卡在第 0 帧，decode 帧到不了 generate，wait_0 会缺这一帧。
        wait_arr = [m for m in transport.history
                    if m.to_node == src and m.or_group == "wait_0"
                       and m.ctrl_kind == CtrlKind.ARRIVED]
        self.assertGreaterEqual(
            len(wait_arr), 4,
            msg=f"decode 帧没跑到 generate/wait_0（SLB 卡死复现），wait_0={len(wait_arr)}")
