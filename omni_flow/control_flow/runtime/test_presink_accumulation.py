"""验证两条核心语义：
1. 菱形 source 多次 yield → 下游分 K 桶 K 激活
2. 菱形 pre-sink 多次 yield → 下游同桶累积 1 激活，pre-sink 多帧按 producer_yield_idx 排序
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
from omni_flow.control_flow.runtime.transport import CtrlKind


_TG_DIR = os.path.join(os.path.dirname(__file__), "..", "graph", "test_graph")


def _build(filename: str = "diamond_multi_indirect.py"):
    path = os.path.join(_TG_DIR, filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


class TestSourceMultiYieldSplitsBuckets(unittest.IsolatedAsyncioTestCase):
    """场景 1：菱形 source preprocess 多次 yield → merge_input 分 K 桶 K 激活。"""

    async def test_K_buckets_K_activations(self):
        plan = _build()
        K = 4

        merge_calls = []
        # 默认所有节点 echo（包括 send_request 这种 source）
        def make_echo(n):
            outs = sorted(plan.node_output_fields(n))
            async def f(**ip):
                yield {fn: f"v[{n}/{fn}]" for fn in outs}
            return f
        forward_fns = {n: make_echo(n) for n in plan.nodes}

        # preprocess 是菱形 source，K 帧（覆盖 echo）
        pre_outs = sorted(plan.node_output_fields("entry.interface.preprocess"))
        async def pre_multi(**ip):
            for k in range(K):
                yield {f: f"pre[{f}/{k}]" for f in pre_outs}
        forward_fns["entry.interface.preprocess"] = pre_multi

        # merge_input 录每次激活的 input（覆盖 echo）
        merge_outs = sorted(plan.node_output_fields("llm.interface.merge_input"))
        async def merge_recorder(**ip):
            merge_calls.append(dict(ip))
            yield {f: f"merge[{f}]" for f in merge_outs}
        forward_fns["llm.interface.merge_input"] = merge_recorder

        src = "entry.graph_call.send_request"
        sr = plan.graph_call_nodes[src]
        payload = {p: "P" for grp in sr.inputs_or for d in grp
                   if d.local_name and d.local_name.startswith("Placeholder")
                   for p in [d.local_name.split('"')[1]]}

        _, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload, timeout=5.0,
        )
        self.assertTrue(tracker.is_gc_idle("gc1"))
        # 关键：merge_input 应被激活 K 次（每帧独立桶）
        self.assertEqual(len(merge_calls), K,
            msg=f"expected {K} merge fires (source multi-yield K buckets), got {len(merge_calls)}")


class TestPresinkMultiYieldAccumulates(unittest.IsolatedAsyncioTestCase):
    """场景 2：菱形 pre-sink branch_a 多次 yield → merge_input 同桶累积 1 激活。

    branch_a 的 M 帧应按 producer_yield_idx 顺序累积进 merge_input 的同一 slot。
    验证：merge_input.forward 看到 emb_a 的某种"M 帧聚合"形式（不是 race 选末帧）。

    实际怎么"聚合"取决于 _merge_bucket_payloads 的实现（当前是末帧覆盖）。
    所以测试的精确断言：
      - merge_input 只 fire 1 次（不是 M 次）
      - bucket 内 received_inputs[branch_a slot] 累积了 M 个 payload
      - 这 M 个 payload 按 producer_yield_idx 严格升序排列
    """

    async def test_M_frames_accumulate_in_one_bucket_sorted_by_yield_idx(self):
        plan = _build()
        M = 5

        merge_calls = []
        bucket_snapshot = {}  # 在 merge_input fire 时捕获桶内 payload 序列

        # 加 hook 抓桶 fire 时的 payload 序列
        import omni_flow.control_flow.runtime.controller as ctrl_mod
        orig_dispatch = ctrl_mod.NodeController._dispatch_from_bucket

        async def traced_dispatch(self, bucket, merged_input):
            if "merge_input" in self.node_key:
                # 捕获各 slot 的 payload 序列（producer_yield_idx 列表）
                snap = {}
                for slot, payloads in bucket.received_inputs.items():
                    snap[slot] = [p.producer_yield_idx for p in payloads]
                bucket_snapshot.setdefault("merge_input", []).append(snap)
            return await orig_dispatch(self, bucket, merged_input)
        ctrl_mod.NodeController._dispatch_from_bucket = traced_dispatch

        try:
            # 默认所有节点 echo
            def make_echo(n):
                outs = sorted(plan.node_output_fields(n))
                async def f(**ip):
                    yield {fn: f"v[{n}/{fn}]" for fn in outs}
                return f
            forward_fns = {n: make_echo(n) for n in plan.nodes}

            # branch_a 是 pre-sink, multi-yield M 帧（覆盖 echo）
            ba_outs = sorted(plan.node_output_fields("llm.interface.branch_a"))
            async def ba_multi(**ip):
                for k in range(M):
                    yield {f: f"ba[{f}#{k}]" for f in ba_outs}
            forward_fns["llm.interface.branch_a"] = ba_multi

            # merge_input 记录调用次数（覆盖 echo）
            merge_outs = sorted(plan.node_output_fields("llm.interface.merge_input"))
            async def merge_recorder(**ip):
                merge_calls.append(dict(ip))
                yield {f: f"merge[{f}]" for f in merge_outs}
            forward_fns["llm.interface.merge_input"] = merge_recorder

            src = "entry.graph_call.send_request"
            sr = plan.graph_call_nodes[src]
            payload = {p: "P" for grp in sr.inputs_or for d in grp
                       if d.local_name and d.local_name.startswith("Placeholder")
                       for p in [d.local_name.split('"')[1]]}

            transport, tracker = await run_graph(
                plan=plan, forward_fns=forward_fns,
                source_node=src, payload=payload, timeout=5.0,
            )
            self.assertTrue(tracker.is_gc_idle("gc1"))
        finally:
            ctrl_mod.NodeController._dispatch_from_bucket = orig_dispatch

        # 累积边不能设置 arrived_implies_eos，否则第一帧就可能让桶提前 fire；
        # 它必须在 generator 耗尽时保留唯一一条独立 SLOT_EOS。
        branch_a_frames = [
            m for m in transport.history
            if m.from_node == "llm.interface.branch_a"
               and m.to_node == "llm.interface.merge_input"
        ]
        branch_a_arrived = [m for m in branch_a_frames if m.ctrl_kind == CtrlKind.ARRIVED]
        branch_a_eos = [m for m in branch_a_frames if m.ctrl_kind == CtrlKind.SLOT_EOS]
        self.assertTrue(branch_a_arrived)
        self.assertTrue(all(not m.arrived_implies_eos for m in branch_a_arrived))
        self.assertEqual(len(branch_a_eos), 1)

        # 断言 1: merge_input 只 fire 1 次
        self.assertEqual(len(merge_calls), 1,
            msg=f"expected 1 merge fire (pre-sink multi-yield accumulates), got {len(merge_calls)}; "
                f"snapshots={bucket_snapshot}")

        # 断言 2: 桶里 branch_a slot 累积 M 个 payload
        self.assertEqual(len(bucket_snapshot.get("merge_input", [])), 1,
            msg="should have exactly 1 bucket fire snapshot")
        snap = bucket_snapshot["merge_input"][0]
        # 找 branch_a 那条 slot
        branch_a_slot = None
        for slot in snap:
            if "branch_a" in slot:
                branch_a_slot = slot
                break
        self.assertIsNotNone(branch_a_slot,
            msg=f"branch_a slot not found in snapshot keys: {list(snap.keys())}")
        # 断言：branch_a slot 累积 M 个 payload
        ba_yield_idxs = snap[branch_a_slot]
        self.assertEqual(len(ba_yield_idxs), M,
            msg=f"expected {M} payloads accumulated on branch_a slot, got {ba_yield_idxs}")
        # 断言：按 producer_yield_idx 升序排列（_merge_bucket_payloads 已 sort）
        self.assertEqual(ba_yield_idxs, sorted(ba_yield_idxs),
            msg=f"branch_a payloads not sorted by producer_yield_idx: {ba_yield_idxs}")
        # 严格断言：是 [0, 1, 2, ..., M-1]
        self.assertEqual(ba_yield_idxs, list(range(M)),
            msg=f"branch_a producer_yield_idx should be 0..{M-1}, got {ba_yield_idxs}")


class TestPresinkPartialFieldsThenLastFrameComplete(unittest.IsolatedAsyncioTestCase):
    """场景 3（bug 修复）：菱形 pre-sink branch_a 多次 yield，但只有最后一帧带齐
    merge_input 这条边所需的字段（emb_a），前面的帧都不带 emb_a。

    branch_a→merge_input 边声明字段 {emb_a}，emb_a 只能由 branch_a 提供 → 该 slot
    在 merge_input 处是**关键 slot**。修复前：前置残帧不命中 → 发 UNREACHABLE(empty)
    → 关键 slot 在桶还空时被打死 → merge_input bucket DEAD → generate 永不 fire →
    graph_call 收不到结果。修复后：前置残帧只在发送端 pending → 最后一帧
    带齐 emb_a 的 ARRIVED → 桶正常 fire → generate 跑起来。

    断言：merge_input fire 恰好 1 次（不是 0 次/DEAD），且 GC 正常 idle。
    """

    async def test_partial_then_complete_last_frame_fires_not_dead(self):
        plan = _build()
        M = 4

        merge_calls = []

        def make_echo(n):
            outs = sorted(plan.node_output_fields(n))
            async def f(**ip):
                yield {fn: f"v[{n}/{fn}]" for fn in outs}
            return f
        forward_fns = {n: make_echo(n) for n in plan.nodes}

        # branch_a：前 M-1 帧只 yield 无关字段（不带 emb_a）→ 发送端 pending；
        # 最后一帧带齐 emb_a → ARRIVED。
        ba_outs = sorted(plan.node_output_fields("llm.interface.branch_a"))
        async def ba_partial_then_full(**ip):
            for k in range(M - 1):
                yield {"_junk": f"partial[{k}]"}  # 不含 emb_a → 该边不命中
            yield {f: f"ba[{f}#last]" for f in ba_outs}  # 末帧带齐 emb_a
        forward_fns["llm.interface.branch_a"] = ba_partial_then_full

        merge_outs = sorted(plan.node_output_fields("llm.interface.merge_input"))
        async def merge_recorder(**ip):
            merge_calls.append(dict(ip))
            yield {f: f"merge[{f}]" for f in merge_outs}
        forward_fns["llm.interface.merge_input"] = merge_recorder

        src = "entry.graph_call.send_request"
        sr = plan.graph_call_nodes[src]
        payload = {p: "P" for grp in sr.inputs_or for d in grp
                   if d.local_name and d.local_name.startswith("Placeholder")
                   for p in [d.local_name.split('"')[1]]}

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload, timeout=5.0,
        )
        # 前置残帧只在发送端记 pending，不占用传输。
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")
        # 关键：merge_input 必须 fire（修复前会因关键 slot 被前置残帧打死 → 0 次）
        self.assertEqual(len(merge_calls), 1,
            msg=f"expected merge_input to fire once after last full frame, got {len(merge_calls)}")
        # 末帧带齐的 emb_a 应进入 merge_input 的 input
        self.assertTrue(
            any("ba[" in str(v) for v in merge_calls[0].values()),
            msg=f"merge_input input should contain branch_a last-frame emb_a: {merge_calls[0]}")


class TestPresinkTwoFieldLastFrameSLB(unittest.IsolatedAsyncioTestCase):
    """场景 4（SLB 排队回归）：菱形 pre-sink branch_a multi-yield 进**累积桶**，桶
    的 owner（merge_input）是 **SLB** 节点。一条边声明两个字段 {emb_a, aux_a}，前
    K-1 帧只带 emb_a（残帧 → 本地 pending），末帧带齐 {emb_a, aux_a} → ARRIVED。

    这是修复前会卡死的场景：SLB 的排队 seq 曾错误地用桶里 payload 的"帧序号"
    （pre-sink 的 first_seq=(branch_a,0)），把 SLB expected 起点钉到 0；但累积桶只
    在末帧那个 seq 处 fire 一次 → SLB 永远等不到 seq0 落定 → 桶满足了也不 fire。
    修复后：SLB 排队 seq 取**菱形 root 的请求级序号**（root 每 yield 一次=一个桶），
    与 pre-sink 的帧序号彻底隔离 → 桶 fire → merge_input 激活。

    断言：merge_input 恰好 fire 1 次，GC 正常 idle，末帧的 aux_a 进入 input。
    """

    async def test_slb_accumulation_fires_on_last_frame(self):
        plan = _build("presink_two_field_last_frame.py")
        mi = "llm.interface.merge_input"
        # 前置确认：merge_input 是 SLB 且 input_0 是累积桶（菱形 root 继承）
        self.assertTrue(plan.is_slb(mi), msg="merge_input 应是 SLB 节点")
        self.assertTrue(plan.has_bucket(mi, "input_0"), msg="input_0 应是汇聚桶")
        self.assertIsNotNone(
            plan.diamond_root_for(mi, "input_0"),
            msg="input_0 应有菱形 root（preprocess），否则复现不出 SLB seq 场景")

        M = 4
        merge_calls = []

        def make_echo(n):
            outs = sorted(plan.node_output_fields(n))
            async def f(**ip):
                yield {fn: f"v[{n}/{fn}]" for fn in outs}
            return f
        forward_fns = {n: make_echo(n) for n in plan.nodes}

        # branch_a：前 M-1 帧缺 aux_a，边未全量命中 → 本地 pending；末帧 ARRIVED。
        async def ba_partial_then_full(**ip):
            for k in range(M - 1):
                yield {"emb_a": f"e{k}"}
            yield {"emb_a": "eLAST", "aux_a": "aLAST"}
        forward_fns["llm.interface.branch_a"] = ba_partial_then_full

        merge_outs = sorted(plan.node_output_fields(mi))
        async def merge_recorder(**ip):
            merge_calls.append(dict(ip))
            yield {f: f"merge[{f}]" for f in merge_outs}
        forward_fns[mi] = merge_recorder

        src = "entry.graph_call.send_request"
        sr = plan.graph_call_nodes[src]
        payload = {p: "P" for grp in sr.inputs_or for d in grp
                   if d.local_name and d.local_name.startswith("Placeholder")
                   for p in [d.local_name.split('"')[1]]}

        transport, tracker = await run_graph(
            plan=plan, forward_fns=forward_fns,
            source_node=src, payload=payload, timeout=6.0,
        )
        # SLB 累积桶只接收最终 ARRIVED/EOS；发送端在耗尽时给出最终结论。
        # 命门：SLB 不再卡——桶满足即 fire，GC 正常 idle
        self.assertTrue(tracker.is_gc_idle("gc1"),
                        msg=f"in_flight={list(tracker.in_flight.keys())}")
        self.assertEqual(len(merge_calls), 1,
            msg=f"SLB 累积桶应在末帧 fire 一次，got {len(merge_calls)}")
        self.assertTrue(
            any("aLAST" in str(v) for v in merge_calls[0].values()),
            msg=f"merge_input 应拿到末帧 aux_a: {merge_calls[0]}")

    async def test_slb_accumulation_preserves_yield_order(self):
        """同图，branch_a 多帧**全部**带齐字段（全 ARRIVED 累积进同一 SLB 桶）。
        断言桶里 branch_a slot 的 payload 严格按 producer_yield_idx 升序 [0..M-1]，
        即"pre-sink 多次 yield 桶内积累保序"。"""
        plan = _build("presink_two_field_last_frame.py")
        mi = "llm.interface.merge_input"
        M = 5

        import omni_flow.control_flow.runtime.controller as ctrl_mod
        orig = ctrl_mod.NodeController._dispatch_from_bucket
        captured = {}

        async def traced(self, bucket, merged_input):
            if mi in self.node_key:
                for slot, ps in bucket.received_inputs.items():
                    if "branch_a" in slot:
                        captured["ba"] = [p.producer_yield_idx for p in ps]
            return await orig(self, bucket, merged_input)
        ctrl_mod.NodeController._dispatch_from_bucket = traced

        try:
            def make_echo(n):
                outs = sorted(plan.node_output_fields(n))
                async def f(**ip):
                    yield {fn: f"v[{n}/{fn}]" for fn in outs}
                return f
            forward_fns = {n: make_echo(n) for n in plan.nodes}

            async def ba_all_full(**ip):
                for k in range(M):
                    yield {"emb_a": f"e{k}", "aux_a": f"a{k}"}
            forward_fns["llm.interface.branch_a"] = ba_all_full

            merge_outs = sorted(plan.node_output_fields(mi))
            mc = []
            async def mr(**ip):
                mc.append(1)
                yield {f: f"merge[{f}]" for f in merge_outs}
            forward_fns[mi] = mr

            src = "entry.graph_call.send_request"
            sr = plan.graph_call_nodes[src]
            payload = {p: "P" for grp in sr.inputs_or for d in grp
                       if d.local_name and d.local_name.startswith("Placeholder")
                       for p in [d.local_name.split('"')[1]]}

            _, tracker = await run_graph(
                plan=plan, forward_fns=forward_fns,
                source_node=src, payload=payload, timeout=6.0,
            )
            self.assertTrue(tracker.is_gc_idle("gc1"),
                            msg=f"in_flight={list(tracker.in_flight.keys())}")
            self.assertEqual(len(mc), 1, msg=f"SLB 累积桶应 fire 1 次，got {len(mc)}")
        finally:
            ctrl_mod.NodeController._dispatch_from_bucket = orig

        # 桶内 branch_a 多帧严格按 producer_yield_idx 升序累积
        self.assertEqual(captured.get("ba"), list(range(M)),
            msg=f"pre-sink 多 yield 桶内应保序 [0..{M-1}]，got {captured.get('ba')}")


class TestPresinkInterspersedHitMissAccumulatesAll(unittest.IsolatedAsyncioTestCase):
    """场景 5（延后 SLOT_EOS 修 race）：菱形 pre-sink branch_a multi-yield 进累积桶，
    边声明两字段 {emb_a, aux_a}，部分帧满足（带齐两字段）、部分帧不满足（只带 emb_a），
    满足/不满足**交错**出现。

    正确语义（用户口径）：等 presink 不再 yield（generator 耗尽）后，再判桶能否 fire
    （至少一帧带齐所有字段）。这期间所有满足帧都要按 producer_yield_idx 顺序累积进桶，
    **不能**被"早 fire"截断丢掉。

    修复前：满足帧的 ARRIVED + SLOT_EOS 同帧发，SLOT_EOS 让桶立刻判 fire —— 桶会在
    **第一个**满足帧（另一关键 slot direct 已就位时）就 fire 并 tombstone，后续满足帧
    被丢；且丢几帧取决于 source 直连与 presink 帧的 dispatch 顺序（race）。
    修复后：累积桶命中帧只发 ARRIVED，SLOT_EOS 推迟到耗尽统一补发 → 桶等齐所有满足帧
    才 fire 一次，结果与 dispatch 顺序无关。

    断言：merge_input 恰好 fire 1 次；桶内 branch_a slot 累积**全部**满足帧的
    producer_yield_idx，且严格升序。
    """

    async def _run_pattern(self, hit_pattern, reorder_direct_first):
        plan = _build("presink_two_field_last_frame.py")
        mi = "llm.interface.merge_input"

        if reorder_direct_first:
            # 强制 source 先 dispatch 直连边（merge_input）再 dispatch branch_a，
            # 复现"另一关键 slot 已就位"的 race 触发条件。
            orig_ce = plan.ctrl_edges
            def reordered(producer, producer_group=None):
                ces = orig_ce(producer, producer_group)
                if "preprocess" in str(producer):
                    ces = sorted(ces, key=lambda c: 0 if "merge_input" in c.sink else 1)
                return ces
            plan.ctrl_edges = reordered

        import omni_flow.control_flow.runtime.controller as ctrl_mod
        orig = ctrl_mod.NodeController._dispatch_from_bucket
        captured = []

        async def traced(self, bucket, merged_input):
            if mi in self.node_key:
                for slot, ps in bucket.received_inputs.items():
                    if "branch_a" in slot:
                        captured.append(
                            [p.producer_yield_idx for p in
                             sorted(ps, key=lambda x: x.producer_yield_idx)])
            return await orig(self, bucket, merged_input)
        ctrl_mod.NodeController._dispatch_from_bucket = traced

        try:
            def make_echo(n):
                outs = sorted(plan.node_output_fields(n))
                async def f(**ip):
                    yield {fn: f"v[{n}/{fn}]" for fn in outs}
                return f
            forward_fns = {n: make_echo(n) for n in plan.nodes}

            async def ba(**ip):
                for k, hit in enumerate(hit_pattern):
                    if hit:
                        yield {"emb_a": f"e{k}", "aux_a": f"a{k}"}
                    else:
                        yield {"emb_a": f"e{k}"}
            forward_fns["llm.interface.branch_a"] = ba

            merge_outs = sorted(plan.node_output_fields(mi))
            mc = []
            async def mr(**ip):
                mc.append(1)
                yield {f: f"merge[{f}]" for f in merge_outs}
            forward_fns[mi] = mr

            src = "entry.graph_call.send_request"
            sr = plan.graph_call_nodes[src]
            payload = {p: "P" for grp in sr.inputs_or for d in grp
                       if d.local_name and d.local_name.startswith("Placeholder")
                       for p in [d.local_name.split('"')[1]]}

            _, tracker = await run_graph(
                plan=plan, forward_fns=forward_fns,
                source_node=src, payload=payload, timeout=6.0,
            )
            self.assertTrue(tracker.is_gc_idle("gc1"),
                            msg=f"in_flight={list(tracker.in_flight.keys())}")
            self.assertEqual(len(mc), 1, msg=f"应 fire 1 次，got {len(mc)}")
        finally:
            ctrl_mod.NodeController._dispatch_from_bucket = orig

        expected = [k for k, hit in enumerate(hit_pattern) if hit]
        self.assertEqual(len(captured), 1, msg="桶应只 fire 1 次快照")
        # 全部满足帧都累积、且按 producer_yield_idx 升序（保序、未被早 fire 丢）
        self.assertEqual(captured[0], expected,
            msg=f"应累积全部满足帧 {expected}（保序、不丢），got {captured[0]}")

    async def test_interspersed_branch_a_first_order(self):
        # hit at idx 0,2（首帧即满足，仍须等末帧到齐再 fire）
        await self._run_pattern([True, False, True, False], reorder_direct_first=False)

    async def test_interspersed_direct_first_order_no_early_fire(self):
        # 强制直连先到：修复前会在 idx 0 就 fire 丢掉 idx 2；修复后仍累积 [0,2]
        await self._run_pattern([True, False, True, False], reorder_direct_first=True)

    async def test_complex_pattern_preserves_all_hits(self):
        # 命中在 1,3,4,6——验证多段交错也全累积、保序
        await self._run_pattern(
            [False, True, False, True, True, False, True],
            reorder_direct_first=True)


if __name__ == "__main__":
    unittest.main()
