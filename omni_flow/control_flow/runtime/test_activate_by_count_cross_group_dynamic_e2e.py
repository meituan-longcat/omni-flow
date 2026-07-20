"""e2e 回归：activate_by_count 跨-OR-group + 动态 count（保护 auto 路径）。

复刻 ``graph_auto.py`` 的动态 count 用法（见
``graph/test_graph/activate_by_count_cross_group_dynamic.py``）：merge 节点多
OR-group，``opt`` 字段阈值由动态 count ``opt_count`` 解析。

验证三种动态 count 取值：
  - count=0（t2i 无 image）：opt 当可选、不阻塞 → merge 等 primary 到齐即 fire 一次；
  - count=1（ti2i 有 1 张图）：merge 必须等一帧 opt 到齐才 fire 一次；
  - count=2（多图）：merge 必须等两帧 opt 到齐，并按 yield 顺序聚合后 fire 一次。
"""

from __future__ import annotations

import contextlib
import io
import os
import unittest
from typing import Any, Dict, List

from omni_flow.control_flow.graph.graph_parser import GraphParser
from omni_flow.control_flow.graph.static_plan import build_static_plan, StaticPlan
from omni_flow.control_flow.runtime.testing.harness import run_graph


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")
_MERGE = "worker.interface.merge"
_OPTSRC = "worker.interface.optsrc"
_PRIMARY = "worker.interface.primarysrc"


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


class TestActivateByCountCrossGroupDynamic(unittest.IsolatedAsyncioTestCase):

    async def _run(self, opt_count_value: Any) -> List[Dict[str, Any]]:
        plan = _build("activate_by_count_cross_group_dynamic.py")
        src, payload = _src_payload(plan)

        merge_calls: List[Dict[str, Any]] = []
        forward_fns: Dict[str, Any] = {}
        for n in plan.nodes:
            outs = plan.node_output_fields(n)
            forward_fns[n] = _fwd_yield({f: f"v[{n}/{f}]" for f in outs}) if outs else _fwd_yield({})

        # optsrc 出 opt + 它的 count 标量 opt_count（变量名 == 到达字段名）。
        # count=N 时产出 N 帧 opt，复刻多图 per-frame fan-out。
        async def optsrc_fwd(**ip):
            frame_count = max(1, opt_count_value) if isinstance(opt_count_value, int) else 1
            for idx in range(frame_count):
                yield {"opt": f"OPT-{idx}", "opt_count": opt_count_value}
        forward_fns[_OPTSRC] = optsrc_fwd

        async def merge_recorder(**ip):
            merge_calls.append({k: v for k, v in ip.items() if not k.startswith("_omni")})
            yield {f: f"v[merge/{f}]" for f in plan.node_output_fields(_MERGE)}
        forward_fns[_MERGE] = merge_recorder

        # count 标量是 plain int，harness 默认 count_decode_fn(_default_count_decode)
        # 直接处理 int / 单元素 list，无需注入自定义解码器。
        _, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload, timeout=5.0,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"GC 未 idle（opt_count={opt_count_value}），闸门可能 hang")
        self._last_tracker = tracker
        return merge_calls

    async def test_dynamic_count_zero_opt_optional(self):
        """count=0：opt 可选，merge 等 primary 到齐即 fire 一次（不 hang）。"""
        merge_calls = await self._run(opt_count_value=0)
        self.assertEqual(len(merge_calls), 1,
                         msg=f"count=0 时 merge 应 fire 一次，实际 {merge_calls}")
        # primary 必到；opt 阈值 0：若 opt 数据已到则随轮转发，未到也不阻塞。
        self.assertIn("primary", merge_calls[0])

    async def test_dynamic_count_one_requires_opt(self):
        """count=1：merge 必须等 primary + opt 都到齐才 fire 一次。"""
        merge_calls = await self._run(opt_count_value=1)
        self.assertEqual(len(merge_calls), 1,
                         msg=f"count=1 时 merge 应 fire 一次，实际 {merge_calls}")
        self.assertIn("primary", merge_calls[0])
        self.assertEqual(merge_calls[0]["opt"], "OPT-0")

    async def test_dynamic_count_two_aggregates_opt_in_yield_order(self):
        """count=2：等齐两帧后只 fire 一次，并把两帧都交给 forward。"""
        merge_calls = await self._run(opt_count_value=2)
        self.assertEqual(len(merge_calls), 1)
        self.assertEqual(merge_calls[0]["opt"], ["OPT-0", "OPT-1"])

    async def test_invalid_dynamic_count_finishes_gc_as_error(self):
        """非法动态 count 不得降级为 0，也不能留下 WAITING 桶挂住 GC。"""
        merge_calls = await self._run(opt_count_value="bad")
        self.assertEqual(merge_calls, [])
        self.assertEqual(self._last_tracker.finalize_status("gc1"), "error")
        error_payload = self._last_tracker.get_error_payload("gc1")
        self.assertIsNotNone(error_payload)
        self.assertIn("failed to decode dynamic count", error_payload["error_msg"])

    async def test_merge_failure_finishes_gc_as_error(self):
        """桶进入 FIRING 后 merge 失败也必须 DEAD/tombstone 并传播 ERROR。"""
        from unittest import mock

        with mock.patch(
            "omni_flow.control_flow.runtime.bucket.Bucket.merge_payloads",
            side_effect=RuntimeError("merge exploded"),
        ):
            merge_calls = await self._run(opt_count_value=1)

        self.assertEqual(merge_calls, [])
        self.assertEqual(self._last_tracker.finalize_status("gc1"), "error")
        error_payload = self._last_tracker.get_error_payload("gc1")
        self.assertIsNotNone(error_payload)
        self.assertIn("merge exploded", error_payload["error_msg"])


if __name__ == "__main__":
    unittest.main()
