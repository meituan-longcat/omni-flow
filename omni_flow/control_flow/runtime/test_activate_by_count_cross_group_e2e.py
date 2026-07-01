"""e2e 回归测试：activate_by_count 节点级跨-OR-group AND 汇聚闸门。

复刻 ``diffusion.generate_image`` 的结构缺陷场景（见
``graph/test_graph/activate_by_count_cross_group.py``）：sink 节点把「必须同时
到齐」的字段拆进两个 OR-group，声明 activate_by_count 阈值各 1。

修复前（v2「每组独立 fire」）：旁路组 ``[side]`` 先满足先 fire，merge 被调用一次
只带 ``side``、缺 ``primary_a/b`` —— 对应真机里 generate_image 拿到 input_ids=None
抛错；随后主数据组再 fire 一次。即 merge 被调用 2 次，其中 1 次字段不全。

修复后（节点级 activate_by_count 闸门）：merge 必须等三字段全到齐才 fire **一次**，
且 input_params 同时含 primary_a / primary_b / side。
"""

from __future__ import annotations

import contextlib
import io
import os
import unittest
from typing import Any, Dict, List

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan, StaticPlan
from omni_flow.control_flow.runtime.testing.harness import (
    collect_arrived_to,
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
    async def _f(**ip):
        yield dict(out)
    return _f


def _build_echo_forward_fns(plan: StaticPlan) -> Dict[str, Any]:
    fns: Dict[str, Any] = {}
    for n in plan.nodes:
        outs = plan.node_output_fields(n)
        fns[n] = _fwd_yield({f: f"v[{n}/{f}]" for f in outs}) if outs else _fwd_yield({})
    return fns


def _src_payload(plan: StaticPlan):
    src = next(iter(plan.graph_call_nodes))
    sr = plan.graph_call_nodes[src]
    payload: Dict[str, Any] = {}
    for grp in sr.inputs_or:
        for d in grp:
            if d.local_name and d.local_name.startswith("Placeholder"):
                name = d.local_name.split('"')[1]
                payload[name] = f"P[{name}]"
    return src, payload


class TestActivateByCountCrossGroupGate(unittest.IsolatedAsyncioTestCase):
    """sink 多 OR-group + activate_by_count：必须等所有 trigger 字段到齐才 fire 一次。"""

    MERGE = "worker.interface.merge"

    async def test_merge_fires_once_with_all_fields(self):
        plan = _build("activate_by_count_cross_group.py")
        src, payload = _src_payload(plan)

        merge_calls: List[List[str]] = []
        forward_fns = _build_echo_forward_fns(plan)

        # optsrc 空产出（一帧不 yield → UNREACHABLE），模拟 t2i 无 cond image 时
        # vae/vision.encode 空产出；opt 阈值 0 = 可选，不应阻塞 merge。
        async def optsrc_empty(**ip):
            return
            yield  # noqa: 让函数成为 async generator
        forward_fns["worker.interface.optsrc"] = optsrc_empty

        async def merge_recorder(**ip):
            # 记录每次 forward 看到的字段集
            merge_calls.append(sorted(k for k in ip.keys() if not k.startswith("_omni")))
            yield {f: f"v[merge/{f}]" for f in plan.node_output_fields(self.MERGE)}
        forward_fns[self.MERGE] = merge_recorder

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload, timeout=5.0,
        )

        # 1) GC 跑到 idle（没有卡死 / 残余 in-flight）
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg="GC 未 idle，闸门可能把节点永久挡住了")

        # 2) merge 只 fire 一次（修复前会 2+ 次：旁路组先 fire 一次缺字段）
        self.assertEqual(
            len(merge_calls), 1,
            msg=f"merge 应只 fire 一次，实际 {len(merge_calls)} 次: {merge_calls}",
        )

        # 3) 唯一一次 fire 带齐三个必需字段；opt 可选且 UNREACHABLE → 不在 input_params。
        self.assertEqual(
            merge_calls[0], ["primary_a", "primary_b", "side"],
            msg=f"merge fire 时字段不对（opt 应缺席、三必需字段应齐）: {merge_calls[0]}",
        )

        # 4) 下游 send_request 应收到 merge 的 result（端到端打通）
        gc_node = next(iter(plan.graph_call_nodes))
        arrived = collect_arrived_to(transport.history, gc_node)
        got_fields = set()
        for m in arrived:
            got_fields |= set(m.payload.keys())
        self.assertIn("result", got_fields,
                      msg="send_request 未收到 merge.result，端到端未打通")

        # 5) abc-merge 出站去重：merge fire 一次，下游 send_request 应只收到 **1 个**
        #    来自 merge 的 ARRIVED（修复前 = merge 的 OR-group 数 3 个，因为下游对
        #    abc 上游按 input_N 拆了 3 条 slot/ctrl_edge → 同一次 fire 被发 3 次，
        #    真机表现为 decoder.decode 重复 N 次过火）。
        arrived_from_merge = [m for m in arrived if m.from_node == self.MERGE]
        self.assertEqual(
            len(arrived_from_merge), 1,
            msg=f"abc-merge 出站应只发 1 个 ARRIVED 给下游，实际 {len(arrived_from_merge)} "
                f"个（abc 上游下游 slot 未去重 → N 倍过火）",
        )


if __name__ == "__main__":
    unittest.main()
