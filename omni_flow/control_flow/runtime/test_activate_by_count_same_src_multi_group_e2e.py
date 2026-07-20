"""e2e 集成检查：abc-merge 节点在"同一 src 喂多个 OR-group"图形下端到端打通。

复刻 ``graph_generate.py`` 的 ``diffusion.generate_image`` 形态：上游 ``multisrc``
一个节点产出 ``primary``(group0) 与 ``gate``(group1)，且分两帧 yield。验证修复后
merge 等 primary ∧ primary_emb ∧ gate 全到齐才 fire 一次、字段齐全、GC idle。

注意：单进程 harness 串行执行各节点（不 create_task），无法复现多 actor 并发下
"primary_emb 早于 gate 到达 → 老 src 粒度提前 fire"的时序竞态。该 bug 的**确定性
回归屏障**在 ``test_bucket.py::TestAbcMergeFieldGate``（直接构造 Bucket 断言
can_fire 字段粒度 AND）；本 e2e 仅作 abc-merge 同-src-多-group 的端到端连通性检查。
"""

from __future__ import annotations

import asyncio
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


class TestActivateByCountSameSrcMultiGroup(unittest.IsolatedAsyncioTestCase):
    """同一 src 喂多个 required OR-group：必须等所有 trigger 字段到齐才 fire 一次。"""

    MERGE = "worker.interface.merge"
    MULTISRC = "worker.interface.multisrc"

    async def test_merge_waits_for_late_same_src_field(self):
        plan = _build("activate_by_count_same_src_multi_group.py")
        src, payload = _src_payload(plan)

        merge_calls: List[List[str]] = []
        forward_fns = _build_echo_forward_fns(plan)

        # multisrc 分两帧 yield：primary 先（喂 group0），gate 后（喂 group1）。
        # 两帧之间 await sleep(0) 让出调度，使 embsrc 的 primary_emb 在 gate 之前到达
        # merge——这样修复前 (src 粒度) 会在 primary+primary_emb 满足时误判 multisrc
        # satisfied 而提前 fire（缺 gate）；修复后 (字段粒度) 必须等 gate。
        async def multisrc_two_frames(**ip):
            yield {"primary": "v[primary]"}
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            yield {"gate": "v[gate]"}
        forward_fns[self.MULTISRC] = multisrc_two_frames

        # optsrc 空产出（UNREACHABLE）：opt 阈值 0 = 可选，不应阻塞 merge。
        async def optsrc_empty(**ip):
            return
            yield  # noqa: 让函数成为 async generator
        forward_fns["worker.interface.optsrc"] = optsrc_empty

        async def merge_recorder(**ip):
            merge_calls.append(sorted(k for k in ip.keys() if not k.startswith("_omni")))
            yield {f: f"v[merge/{f}]" for f in plan.node_output_fields(self.MERGE)}
        forward_fns[self.MERGE] = merge_recorder

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload, timeout=5.0,
        )

        # 1) GC 跑到 idle（闸门没把节点永久挡死）
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg="GC 未 idle，字段粒度闸门可能把节点永久挡住了")

        # 2) merge 只 fire 一次（修复前：group0 先满足 → 提前 fire 一次缺 gate）
        self.assertEqual(
            len(merge_calls), 1,
            msg=f"merge 应只 fire 一次，实际 {len(merge_calls)} 次: {merge_calls}",
        )

        # 3) 唯一一次 fire 三必需字段全齐（含同 src 后到的 gate）；opt 可选缺席。
        self.assertEqual(
            merge_calls[0], ["gate", "primary", "primary_emb"],
            msg=f"merge fire 时字段不对（gate 这条同 src 后到字段必须等到）: {merge_calls[0]}",
        )

        # 4) 端到端打通：send_request 收到 merge.result
        gc_node = next(iter(plan.graph_call_nodes))
        arrived = collect_arrived_to(transport.history, gc_node)
        got_fields = set()
        for m in arrived:
            got_fields |= set(m.payload.keys())
        self.assertIn("result", got_fields,
                      msg="send_request 未收到 merge.result，端到端未打通")


if __name__ == "__main__":
    unittest.main()
