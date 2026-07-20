"""timeline 框架切面集成测试（§5）——用 run_graph harness 驱动真实 forward，
断言框架自动打点（_activate / _yield.i / _send_* / _forward_done / _dep_ready）与
用户 record 在 forward 内生效。

timeline 默认关闭；本测试显式打开 config 并在 tearDown 关回，避免污染其他测试。
"""

from __future__ import annotations

import contextlib
import io
import os
import unittest
from typing import Any, Dict

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan
from omni_flow.control_flow.runtime.testing.harness import run_graph
from omni_flow.control_flow import timeline as tl
from omni_flow.control_flow.timeline.recorder import TimelineRecorder

_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build(graph_filename: str):
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


class TestTimelineHooks(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        # 独立 recorder（flush_interval 大，手动 flush）+ 打开开关
        self._rec = TimelineRecorder("testrole")
        tl.set_recorder(self._rec)
        tl.config.set_enabled(True)

    def tearDown(self):
        tl.config.set_enabled(False)
        self._rec.stop()

    async def test_framework_hooks_fire_and_user_record(self):
        plan = _build("simple_llm.py")

        # 让一个中间节点 multi-yield 3 帧，并在 forward 内用户 record。
        multi_node = "llm.interface.get_embedding"

        def make_f(nn):
            outs = sorted(plan.node_output_fields(nn))

            async def _f(**ip):
                if nn == multi_node:
                    for i in range(3):
                        tl.record("user.step", attrs={"i": i})
                        yield {f: f"v[{nn}/{f}/{i}]" for f in outs}
                else:
                    yield {f: f"v[{nn}/{f}]" for f in outs}
            return _f

        forward_fns = {n: make_f(n) for n in plan.nodes}
        src = "entry.graph_call.send_request"
        payload = {"text": "x", "round_id": 0, "hash_id": 0,
                   "prefix_len": 0, "max_new_tokens": 0}

        await run_graph(plan=plan, forward_fns=forward_fns,
                        source_node=src, payload=payload)

        # flush 常驻聚合，检查累计轨里有框架派生区间 + 用户区间（稳定命名）。
        # 指标名带 interface 前缀（"<iface>/<metric>"），故用后缀匹配。
        self._rec.aggregator.flush()
        snap = self._rec.aggregator.snapshot()
        metrics = set(snap.data.keys())

        def _has(suffix):
            return any(m.endswith(suffix) for m in metrics)

        # 框架派生区间（通用相邻取差，单次点去 "_" 前缀）：
        assert _has("/dep_ready→activate"), f"metrics={sorted(metrics)}"
        # 用户 interface begin/end 夹在 activate→end 之间，切出接口本身耗时。
        assert _has("/activate→iface_begin"), f"metrics={sorted(metrics)}"
        assert _has("/iface_begin→iface_end"), f"metrics={sorted(metrics)}"
        assert _has("/iface_end→end"), f"metrics={sorted(metrics)}"
        assert _has("/total"), f"metrics={sorted(metrics)}"
        # 出站与多帧：_send / _yield→_yield 保留 "_"（多实例特殊配对）。
        assert _has("/_send"), f"metrics={sorted(metrics)}"
        # multi_node 3 帧 → 有 _yield→_yield（TPOT）区间。
        assert _has("/_yield→_yield"), f"metrics={sorted(metrics)}"
        # multi_node 是 get_embedding：3 帧 → 2 个间隔。指标名带 iface + or_group 前缀。
        yy = "get_embedding/input_0/_yield→_yield"
        assert yy in snap.data and snap.data[yy]["cum"].count >= 2, f"metrics={sorted(metrics)}"

        # 用户插入点：multi_node 内 mark("user.step") 与相邻点通用相邻取差，
        # 产出 "<iface>/activate→user.step" / "user.step→..." 等（无 link:/user: 前缀）。
        assert any("user.step" in m for m in metrics), \
            f"no user.step metric; {sorted(metrics)}"

    async def test_disabled_is_noop(self):
        """关闭态：跑同一张图不应产生任何 span/统计。"""
        tl.config.set_enabled(False)
        plan = _build("simple_llm.py")

        def make_f(nn):
            outs = sorted(plan.node_output_fields(nn))

            async def _f(**ip):
                tl.record("should_not_record")
                yield {f: f"v[{nn}/{f}]" for f in outs}
            return _f

        forward_fns = {n: make_f(n) for n in plan.nodes}
        src = "entry.graph_call.send_request"
        payload = {"text": "x", "round_id": 0, "hash_id": 0,
                   "prefix_len": 0, "max_new_tokens": 0}
        await run_graph(plan=plan, forward_fns=forward_fns,
                        source_node=src, payload=payload)

        self._rec.aggregator.flush()
        snap = self._rec.aggregator.snapshot()
        assert len(snap.data) == 0, f"expected no data when disabled, got {snap.data.keys()}"
        assert len(self._rec._active) == 0


if __name__ == "__main__":
    unittest.main()
