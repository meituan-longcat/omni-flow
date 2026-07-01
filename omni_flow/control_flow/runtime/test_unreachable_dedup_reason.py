"""验证子代理报告 #4：UNREACHABLE 去重 (origin, node, group) 不含 reason，
是否会在"同 origin 先 EMPTY 后 ERROR"时把 ERROR 的 record_reason 吞掉，
导致 finalize_status 误报 finish_empty。

直接对 _send_unreachable_to_all_ctrl_edges 这一单元施压：用同一个 origin、
同一 (node, group)，先发 EMPTY 再发 ERROR，断言 tracker 最终 finalize=error。
若去重把第二次整体早退（含 record_reason），本测试会失败。
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import os
import unittest

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan
from omni_flow.control_flow.runtime.activity import ActivityTracker
from omni_flow.control_flow.runtime.controller import (
    GraphCallContext,
    _ActivationCtx,
)
from omni_flow.control_flow.runtime.transport import InMemoryTransport
from omni_flow.control_flow.runtime.bucket import UnreachableReason


def _build(graph_filename):
    td = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")
    path = os.path.join(td, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


class TestUnreachableDedupDoesNotDropErrorReason(unittest.IsolatedAsyncioTestCase):

    async def test_same_origin_empty_then_error_still_records_error(self):
        plan = _build("simple_llm.py")
        transport = InMemoryTransport()
        tracker = ActivityTracker()
        await tracker.bind_gc("gc1")

        ctx = GraphCallContext(
            gc_rid="gc1", graph_id="g", static_plan=plan,
            activity_tracker=tracker, transport=transport, forward_fns={},
        )

        # 取一个有下游 ctrl_edges 的节点（非终端），让两次 send 走完整路径。
        node = "llm.interface.merge_input"
        nc = ctx._node_controllers[node]
        group = "input_0"

        # 同一个 origin（模拟同一来源透传到本 (node, group)）。
        origin = ("some.upstream.node", "actA")

        def _actx(reason_meta=True):
            return _ActivationCtx(
                node_key=node, activation_id="actA", or_group=group,
                inbound_seq_id=None, inbound_first_seq=None,
                inbound_diamond_roots=[], input_params={}, session_id="s1",
                framework_meta={"_unreachable_origin": list(origin)},
            )

        # 第一次：EMPTY
        await nc._send_unreachable_to_all_ctrl_edges(
            _actx(), reason=UnreachableReason.EMPTY, producer_yield_idx=0,
        )
        # 第二次：同 origin / 同 (node, group)，但 ERROR
        await nc._send_unreachable_to_all_ctrl_edges(
            _actx(), reason=UnreachableReason.ERROR, producer_yield_idx=0,
            error_payload={"error_msg": "RuntimeError: boom"},
        )

        # 期望：error 被记录，finalize 优先级 error > empty。
        self.assertEqual(
            tracker.finalize_status("gc1"), "error",
            msg="ERROR reason was dropped by (origin,node,group) dedup that "
                "returns before record_reason",
        )


if __name__ == "__main__":
    unittest.main()
