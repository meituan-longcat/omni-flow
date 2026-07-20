"""StaticPlan 单测：覆盖 10 个回归图的全部静态产物（§10.1）。

策略：
1. 简单图（simple_llm / linear_chain_five）每个 has_bucket / critical / root
   都有人工预期，写死断言。
2. 复杂图（diamond_* / mutil_modal_loop_full）目前先把"当前实现的输出"作为
   regression baseline 钉死——若实现修改导致输出变化，测试会立刻报警，由
   review 决定是 bug 还是预期演进。
3. mutil_modal_loop_full 的 wait_outputs 桶 root 在循环子图下由通用 BFS 公共
   祖先算法给出（§4.1.4）——activation_id 只要求同一次运行内稳定映射，root
   具体落哪不影响分桶正确性；该图 root 断言只判桶存在，不判具体落点。
"""

from __future__ import annotations

import io
import contextlib
import os
import unittest
from typing import Optional

from omni_flow.control_flow.graph.graph_parser import (
    GraphParser,
    assemble_graph_parsers,
    build_name_to_gid,
    load_graph_module,
)
from omni_flow.control_flow.graph.static_plan import (
    MultiGraphPlan,
    StaticPlan,
    build_static_plan,
    validate_static_plan,
)


_TG_DIR = os.path.join(os.path.dirname(__file__), "test_graph")


def _build_plan(graph_filename: str) -> StaticPlan:
    """Helper：parse + build_static_plan，吞掉 GraphParser 大量打印输出。"""
    path = os.path.join(_TG_DIR, graph_filename)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gp = GraphParser(path, cur_role=None)
    return build_static_plan(gp.structured_graph)


# ============================================================================
# graph 模块加载隔离
# ============================================================================

class TestGraphModuleIsolation(unittest.TestCase):
    def test_multi_graph_static_plans_isolate_shared_interface_topology(self):
        """共享 backend handler 不等于共享拓扑；每个 gid 必须保留独立 StaticPlan。"""
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            define_path = os.path.join(root, "graph_a.py")
            ref_path = os.path.join(root, "graph_b.py")
            with open(define_path, "w", encoding="utf-8") as f:
                f.write('''
from omni_flow.control_flow.graph.graph_define import Role, Placeholder
worker = Role(launch_order=0); entry = Role(launch_order=1)
a = Placeholder()
out_a = worker.embedding_lookup(inputs=[a])
entry._graph_call(name="graph_a", inputs=[a], wait_outputs=[out_a])
''')
            with open(ref_path, "w", encoding="utf-8") as f:
                f.write('''
from omni_flow.control_flow.graph.graph_define import RoleRef, Placeholder
worker = RoleRef(); entry = RoleRef()
b = Placeholder()
out_b = worker.embedding_lookup(inputs=[b])
entry._graph_call(name="graph_b", inputs=[b], wait_outputs=[out_b])
''')

            with contextlib.redirect_stdout(io.StringIO()):
                parsers = assemble_graph_parsers([define_path, ref_path])
            plans = {
                gid: build_static_plan(parser.structured_graph)
                for gid, parser in parsers.items()
            }
            mgp = MultiGraphPlan(plans=plans, name_to_gid=build_name_to_gid(parsers))

        node = "worker.interface.embedding_lookup"
        plan_a = mgp.plan_for_name("graph_a")
        plan_b = mgp.plan_for_name("graph_b")
        self.assertIsNot(plan_a, plan_b)
        self.assertEqual(plan_a.dst_input_keys(node, "input_0"), frozenset({"a"}))
        self.assertEqual(plan_b.dst_input_keys(node, "input_0"), frozenset({"b"}))
        self.assertNotEqual(
            plan_a.dst_input_keys(node, "input_0"),
            plan_b.dst_input_keys(node, "input_0"),
        )

    def test_same_named_local_dependency_does_not_leak_between_graphs(self):
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            values = []
            for dirname, value in (("g1", 1), ("g2", 2)):
                graph_dir = os.path.join(root, dirname)
                os.makedirs(graph_dir)
                with open(os.path.join(graph_dir, "helper.py"), "w", encoding="utf-8") as f:
                    f.write(f"VALUE = {value}\n")
                graph_path = os.path.join(graph_dir, "graph.py")
                with open(graph_path, "w", encoding="utf-8") as f:
                    f.write("import helper\nVALUE = helper.VALUE\n")
                values.append(load_graph_module(graph_path).VALUE)

        self.assertEqual(values, [1, 2])

    def test_preexisting_module_is_restored_after_graph_load(self):
        import sys
        import tempfile
        import types

        sentinel = types.ModuleType("helper")
        sentinel.VALUE = "original"
        previous = sys.modules.get("helper")
        sys.modules["helper"] = sentinel
        try:
            with tempfile.TemporaryDirectory() as graph_dir:
                with open(os.path.join(graph_dir, "helper.py"), "w", encoding="utf-8") as f:
                    f.write("VALUE = 'graph-local'\n")
                graph_path = os.path.join(graph_dir, "graph.py")
                with open(graph_path, "w", encoding="utf-8") as f:
                    f.write("import helper\nVALUE = helper.VALUE\n")

                loaded = load_graph_module(graph_path)
                self.assertEqual(loaded.VALUE, "graph-local")
                self.assertIs(sys.modules.get("helper"), sentinel)
        finally:
            if previous is None:
                sys.modules.pop("helper", None)
            else:
                sys.modules["helper"] = previous


# ============================================================================
# simple_llm.py：人工预期完全对照
# ============================================================================

class TestSimpleLLM(unittest.TestCase):
    r"""图拓扑：

        send_request (graph_call source) ---> get_embedding ---> merge_input ---> generate
                              \                                       ^               ^
                               \--------------------------------------/               |
                                \------------------------------------------------------/
                                                 (直连 generate)

    merge_input 是 join：preds = {send_request, get_embedding}，diamond_root = send_request
    generate    是 join：preds = {send_request, merge_input},   diamond_root = send_request
    """

    @classmethod
    def setUpClass(cls):
        cls.plan = _build_plan("simple_llm.py")

    def test_node_set(self):
        self.assertEqual(self.plan.nodes, {
            "entry.graph_call.send_request",
            "llm.interface.get_embedding",
            "llm.interface.merge_input",
            "llm.interface.generate",
        })

    def test_validate_no_errors(self):
        self.assertEqual(validate_static_plan(self.plan), [])

    def test_has_bucket(self):
        self.assertFalse(self.plan.has_bucket("llm.interface.get_embedding", "input_0"))
        self.assertTrue(self.plan.has_bucket("llm.interface.merge_input", "input_0"))
        self.assertTrue(self.plan.has_bucket("llm.interface.generate", "input_0"))

    def test_direct_predecessors_merge(self):
        preds = self.plan.direct_predecessors("llm.interface.merge_input", "input_0")
        self.assertEqual(preds, {
            "entry.graph_call.send_request",
            "llm.interface.get_embedding",
        })

    def test_direct_predecessors_generate(self):
        preds = self.plan.direct_predecessors("llm.interface.generate", "input_0")
        self.assertEqual(preds, {
            "entry.graph_call.send_request",
            "llm.interface.merge_input",
        })

    def test_diamond_root_merge(self):
        # merge_input 的 OR group 直接前驱里 send_request 是 LCA（自己也是）
        self.assertEqual(
            self.plan.diamond_root_for("llm.interface.merge_input", "input_0"),
            "entry.graph_call.send_request",
        )

    def test_diamond_root_generate(self):
        self.assertEqual(
            self.plan.diamond_root_for("llm.interface.generate", "input_0"),
            "entry.graph_call.send_request",
        )

    def test_critical_slots_all(self):
        # merge_input 两条 slot 都关键（field 集合不相交）
        # generate 同理
        self.assertEqual(len(self.plan.critical_slots("llm.interface.merge_input", "input_0")), 2)
        self.assertEqual(len(self.plan.critical_slots("llm.interface.generate", "input_0")), 2)

    def test_slb_classification(self):
        slb = {n for n in self.plan.nodes if self.plan.is_slb(n)}
        self.assertEqual(slb, {"llm.interface.merge_input", "llm.interface.generate"})

    def test_get_embedding_not_slb_not_join(self):
        n = "llm.interface.get_embedding"
        self.assertFalse(self.plan.is_slb(n))
        self.assertFalse(self.plan.has_bucket(n, "input_0"))
        # 单前驱：直连节点
        self.assertEqual(
            self.plan.direct_predecessors(n, "input_0"),
            {"entry.graph_call.send_request"},
        )

    def test_ctrl_edges_send_request_fans_out_to_three(self):
        ces = self.plan.ctrl_edges("entry.graph_call.send_request")
        sinks = sorted({c.sink for c in ces})
        self.assertEqual(sinks, [
            "llm.interface.generate",
            "llm.interface.get_embedding",
            "llm.interface.merge_input",
        ])

    def test_ctrl_edges_generate_to_send_request_wait_and_finish(self):
        ces = self.plan.ctrl_edges("llm.interface.generate")
        groups = sorted({c.or_group for c in ces})
        self.assertEqual(groups, ["finish_0", "wait_0"])

    def test_graph_call_sink_groups_have_empty_ctrl_edges(self):
        """根本性保护：GraphCallNode 的 sink 身份（wait_*/finish_*）
        在 ctrl_edges 表里必须是空集——这从拓扑层面切断"sink 收到信号
        反向触发 source 端 outbound"的死循环路径。
        """
        gc = "entry.graph_call.send_request"
        # source 身份（input_*）有出向（指向下游 InterfaceNode）
        src_ces = self.plan.ctrl_edges(gc, "input_0")
        self.assertGreater(len(src_ces), 0,
                           msg="GraphCallNode source 身份必须有出向")
        # sink 身份（wait_*/finish_*）一律空
        for sink_group in ("wait_0", "finish_0"):
            sink_ces = self.plan.ctrl_edges(gc, sink_group)
            self.assertEqual(sink_ces, [],
                             msg=f"GraphCallNode sink 身份 {sink_group} 必须空集")

    def test_node_output_fields_get_embedding(self):
        self.assertEqual(
            self.plan.node_output_fields("llm.interface.get_embedding"),
            {"input_ids", "text_emb"},
        )

    def test_dst_input_keys_merge(self):
        keys = self.plan.dst_input_keys("llm.interface.merge_input", "input_0")
        self.assertEqual(keys, {
            "input_ids", "text_emb",
            "round_id", "hash_id", "prefix_len", "max_new_tokens",
        })

    def test_slot_required_fields_generate(self):
        """每条 slot 声明的字段集（§9.1-bis）：generate@input_0 两个直接前驱
        各自的 slot 携带自己提供的字段集（桶侧字段覆盖判据用）。"""
        srf = self.plan.slot_required_fields("llm.interface.generate", "input_0")
        # 按 src 反查字段集（slot id 含 @src_og，按 src 聚合验证）
        by_src = {}
        slots = self.plan.slots("llm.interface.generate", "input_0")
        for slot_id, src in slots.items():
            by_src.setdefault(src.split(".")[-1], set()).update(srf[slot_id])
        self.assertEqual(by_src["send_request"], {"max_new_tokens", "prefix_len"})
        self.assertEqual(by_src["merge_input"], {"extend_len", "new_paged_hash_ids"})


# ============================================================================
# linear_chain_five.py：纯线性链，仅 send_request → generate 是 join
# ============================================================================

class TestLinearChainFive(unittest.TestCase):
    """linear chain: entry → A → B → C → D → generate; entry 也直连 generate。

    所有中间节点都是单前驱（直连）；只有 generate 是 join（entry + D）。
    """

    @classmethod
    def setUpClass(cls):
        cls.plan = _build_plan("linear_chain_five.py")

    def test_only_generate_is_join(self):
        joins = [
            (n, g)
            for n in self.plan.nodes
            for g in self.plan.or_groups(n)
            if self.plan.has_bucket(n, g)
        ]
        self.assertEqual(len(joins), 1)
        self.assertEqual(joins[0][0], "llm.interface.generate")

    def test_validate_no_errors(self):
        self.assertEqual(validate_static_plan(self.plan), [])


# ============================================================================
# 复杂图：钉死当前实现的 baseline（regression baseline，需人工 review）
# ============================================================================

# (graph_filename, expected_buckets) 形式：
#   expected_buckets: List[(owner, group, sorted_preds, n_critical, root_or_None_for_loose)]
#   root_or_None_for_loose: None 表示 loose 模式，只断言桶存在不断言 root
_BASELINE = {
    "diamond_multi_indirect.py": [
        ("llm.interface.merge_input", "input_0",
         ["entry.interface.preprocess", "llm.interface.branch_a", "llm.interface.branch_b"],
         3, "entry.interface.preprocess"),
        ("llm.interface.generate", "input_0",
         ["entry.graph_call.send_request", "llm.interface.merge_input"],
         2, "entry.graph_call.send_request"),
    ],
    "diamond_empty_return_b.py": [
        ("llm.interface.merge_input", "input_0",
         ["entry.interface.preprocess", "llm.interface.branch_b"],
         2, "entry.interface.preprocess"),
        ("llm.interface.generate", "input_0",
         ["entry.graph_call.send_request", "llm.interface.merge_input"],
         2, "entry.graph_call.send_request"),
    ],
    "diamond_empty_return_deep_chain.py": [
        ("llm.interface.merge_input", "input_0",
         ["entry.interface.preprocess", "llm.interface.branch_b"],
         2, "entry.interface.preprocess"),
        ("llm.interface.generate", "input_0",
         ["entry.graph_call.send_request", "llm.interface.stage_f"],
         2, "entry.graph_call.send_request"),
    ],
    "diamond_nested_chain.py": [
        ("llm.interface.merge1", "input_0",
         ["entry.interface.preprocess", "llm.interface.b1", "llm.interface.c1"],
         3, "entry.interface.preprocess"),
        ("llm.interface.merge2", "input_0",
         ["llm.interface.d2", "llm.interface.e2", "llm.interface.merge1"],
         3, "llm.interface.merge1"),
        ("llm.interface.generate", "input_0",
         ["entry.graph_call.send_request", "llm.interface.merge2"],
         2, "entry.graph_call.send_request"),
    ],
    "diamond_nested_same_source.py": [
        ("llm.interface.merge_inner", "input_0",
         ["entry.interface.preprocess", "llm.interface.b1", "llm.interface.c1"],
         3, "entry.interface.preprocess"),
        ("llm.interface.merge_outer", "input_0",
         ["entry.interface.preprocess", "llm.interface.f1", "llm.interface.g1"],
         3, "entry.interface.preprocess"),
        ("llm.interface.generate", "input_0",
         ["entry.graph_call.send_request", "llm.interface.merge_outer"],
         2, "entry.graph_call.send_request"),
    ],
    "deepseek_v2_llm_only_legacy.py": [
        ("llm.interface.preprocess", "input_0",
         ["entry.graph_call.send_request", "llm.interface.interrupt_generate"],
         2, "entry.graph_call.send_request"),
        ("llm.interface.merge_input", "input_0",
         ["llm.interface.get_embedding", "llm.interface.preprocess"],
         2, "llm.interface.preprocess"),
        # 注：generate.input_1 是 OR group 1（DSL 写了多组），preds = merge + preprocess
        ("llm.interface.generate", "input_1",
         ["llm.interface.merge_input", "llm.interface.preprocess"],
         2, "llm.interface.preprocess"),
    ],
}


class TestStaticPlanBaseline(unittest.TestCase):
    """对复杂图按 baseline 字典逐一验证。"""

    def test_baseline_assertions(self):
        for fn, expected in _BASELINE.items():
            with self.subTest(graph=fn):
                plan = _build_plan(fn)
                self.assertEqual(validate_static_plan(plan), [],
                                 msg=f"{fn} validate failed")
                # 实际找出的桶集合
                actual_buckets = {
                    (n, g): sorted(plan.direct_predecessors(n, g))
                    for n in plan.nodes
                    for g in plan.or_groups(n)
                    if plan.has_bucket(n, g)
                }
                expected_buckets = {(o, g): sorted(p) for (o, g, p, _c, _r) in expected}
                self.assertEqual(
                    set(actual_buckets.keys()),
                    set(expected_buckets.keys()),
                    msg=f"{fn}: bucket set mismatch. actual={sorted(actual_buckets)} expected={sorted(expected_buckets)}",
                )
                for (owner, group, sorted_preds, n_crit, root) in expected:
                    self.assertEqual(actual_buckets[(owner, group)], sorted_preds,
                                     msg=f"{fn}/{owner}.{group}: preds mismatch")
                    actual_crit = len(plan.critical_slots(owner, group))
                    self.assertEqual(actual_crit, n_crit,
                                     msg=f"{fn}/{owner}.{group}: critical count mismatch")
                    actual_root = plan.diamond_root_for(owner, group)
                    self.assertEqual(actual_root, root,
                                     msg=f"{fn}/{owner}.{group}: diamond_root mismatch")


# ============================================================================
# mutil_modal_loop_full.py：循环图，root 由通用 BFS 公共祖先算法给出（§4.1.4）
# ============================================================================

class TestMutilModalLoopFull(unittest.TestCase):
    """循环图：llm_decode / llm_prefill / diffusion 互为上游（multi-yield 循环）。

    diamond_root 在循环子图下由通用 BFS 公共祖先算法给出（§4.1.4），本 case 只断言：
    - 桶集合（哪些 (owner, group) 是 join）
    - 直接前驱集合
    - critical_slots 数
    不断言 diamond_root 落到具体哪个节点（activation_id 只要求同一次运行内稳定映射，
    root 落点不影响分桶正确性）。
    """

    @classmethod
    def setUpClass(cls):
        cls.plan = _build_plan("mutil_modal_loop_full.py")

    def test_validate_no_errors(self):
        self.assertEqual(validate_static_plan(self.plan), [])

    def test_forward_scc_detected_and_has_external_entry(self):
        """三个 generate 节点在 DATA_FORWARD 子图上构成 SCC，但各自 input_0
        都来自 encoder / preprocess 环外链 → 有环外入口 → 合法放行。"""
        from omni_flow.control_flow.graph.static_plan import (
            _find_forward_sccs, EDGE_KIND_DATA_FORWARD,
        )
        sccs = _find_forward_sccs(self.plan)
        expected_ring = {
            "llm_decode.interface.generate",
            "llm_prefill.interface.generate",
            "diffusion.interface.generate",
        }
        matched = [s for s in sccs if expected_ring & s]
        self.assertTrue(matched, msg=f"expected forward SCC covering {expected_ring}, got {sccs}")
        scc = matched[0]
        self.assertTrue(expected_ring.issubset(scc),
                        msg=f"SCC {scc} should contain all three generate nodes")
        # 至少一个环外 OR group：input_0 的 src 集合与 SCC 不相交
        for node in expected_ring:
            edges = self.plan.edges_into.get((node, "input_0"), [])
            srcs = {e.src for e in edges if e.kind == EDGE_KIND_DATA_FORWARD}
            self.assertTrue(srcs and srcs.isdisjoint(scc),
                            msg=f"{node}.input_0 srcs {srcs} should be outside SCC {scc}")

    def test_dead_cycle_raises_when_no_external_entry(self):
        """构造死环：把三个 generate 的 input_0（唯一环外入口）从 edges_into
        里剥掉，剩下 input_1/input_2 全是环内依赖 → 死环，validate 必须报错。"""
        import copy
        plan_dead = copy.copy(self.plan)
        plan_dead.edges_into = {k: list(v) for k, v in self.plan.edges_into.items()}
        for node in [
            "llm_decode.interface.generate",
            "llm_prefill.interface.generate",
            "diffusion.interface.generate",
        ]:
            plan_dead.edges_into.pop((node, "input_0"), None)
        errors = validate_static_plan(plan_dead)
        self.assertTrue(any("data-flow dead cycle" in e for e in errors),
                        msg=f"expected dead-cycle error, got: {errors}")

    def test_mixed_group_counts_as_external_entry(self):
        """混合 OR group（同一 group 内既有环内 src 也有环外 src）——OR 语义下
        任一 slot 满足即激活，环外 src 那条 slot 能让 group 从环外被激活。
        构造：删掉三个 generate 的 input_0（纯环外入口），再往 input_1（原本纯环内）
        各加一条环外边使其变成混合 group。判据必须放行。"""
        import copy
        from omni_flow.control_flow.graph.static_plan import Edge, EDGE_KIND_DATA_FORWARD
        plan_mixed = copy.copy(self.plan)
        plan_mixed.edges_into = {k: list(v) for k, v in self.plan.edges_into.items()}
        # 抽掉纯环外入口
        for node in [
            "llm_decode.interface.generate",
            "llm_prefill.interface.generate",
            "diffusion.interface.generate",
        ]:
            plan_mixed.edges_into.pop((node, "input_0"), None)
        # 给 input_1 混入一条来自 preprocess 的边（环外 src），让 group 变混合
        for node in [
            "llm_decode.interface.generate",
            "llm_prefill.interface.generate",
            "diffusion.interface.generate",
        ]:
            key = (node, "input_1")
            existing = plan_mixed.edges_into.get(key, [])
            extra = Edge(
                edge_id=f"{node}@input_1@external_probe",
                src="entry.interface.preprocess",
                dst=node,
                or_group="input_1",
                src_field="prefix_len",
                dst_field="prefix_len",
                kind=EDGE_KIND_DATA_FORWARD,
            )
            plan_mixed.edges_into[key] = existing + [extra]
        errors = validate_static_plan(plan_mixed)
        self.assertFalse(any("data-flow dead cycle" in e for e in errors),
                         msg=f"mixed OR group should be treated as having external entry, "
                             f"but validate reported: {errors}")

    def test_bucket_set(self):
        actual = {
            (n, g)
            for n in self.plan.nodes
            for g in self.plan.or_groups(n)
            if self.plan.has_bucket(n, g)
        }
        expected = {
            ("llm_prefill.interface.generate", "input_0"),
            ("llm_decode.interface.generate", "input_0"),
            ("diffusion.interface.generate", "input_0"),
            ("entry.graph_call.send_request", "wait_0"),
            ("entry.graph_call.send_request", "wait_1"),
            ("entry.graph_call.send_request", "wait_2"),
        }
        self.assertEqual(actual, expected)

    def test_three_generate_buckets_have_preprocess_and_encoder(self):
        """三个 generate 的 input_0 桶都有 entry.preprocess + 对应 encoder 作前驱。"""
        for owner, expected_encoder in [
            ("llm_prefill.interface.generate", "encoder1.interface.encode"),
            ("llm_decode.interface.generate", "encoder1.interface.encode"),
            ("diffusion.interface.generate", "encoder2.interface.encode"),
        ]:
            preds = self.plan.direct_predecessors(owner, "input_0")
            self.assertIn("entry.interface.preprocess", preds)
            self.assertIn(expected_encoder, preds)


# ============================================================================
# mutil_modal_loop.py：无桶图（所有节点都是直连）
# ============================================================================

class TestMutilModalLoop(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.plan = _build_plan("mutil_modal_loop.py")

    def test_validate_no_errors(self):
        self.assertEqual(validate_static_plan(self.plan), [])

    def test_no_buckets(self):
        joins = [
            (n, g)
            for n in self.plan.nodes
            for g in self.plan.or_groups(n)
            if self.plan.has_bucket(n, g)
        ]
        self.assertEqual(joins, [])


if __name__ == "__main__":
    unittest.main()


# ============================================================================
# activate_by_count（§4.7-count）：静态阈值字段→slot 映射
# ============================================================================

class TestActivateByCountStatic(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.plan = _build_plan("activate_by_count_static.py")

    def test_merge_is_bucket(self):
        self.assertTrue(self.plan.has_bucket("worker.interface.merge", "input_0"))

    def test_activate_by_count_exposed(self):
        self.assertEqual(
            self.plan.activate_by_count("worker.interface.merge"),
            {"emb": 2, "meta": 1, "opt": 0},
        )

    def test_slot_count_thresholds_map_field_to_slot(self):
        sct = self.plan.slot_count_thresholds("worker.interface.merge", "input_0")
        # 按 src 末段聚合验证（slot id 含 @src_og）
        by_src = {}
        slots = self.plan.slots("worker.interface.merge", "input_0")
        for slot_id, src in slots.items():
            if slot_id in sct:
                by_src[src.split(".")[-1]] = sct[slot_id]
        self.assertEqual(by_src, {"encode": 2, "prep": 1, "optsrc": 0})


class TestActivateByCountDynamic(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.plan = _build_plan("activate_by_count_dynamic.py")

    def test_dynamic_value_resolved_to_dependency(self):
        n = self.plan.interface_nodes["worker.interface.merge"]
        abc = n.activate_by_count
        self.assertIn("emb", abc)
        # 动态形态被解析为 Dependency(local_name="vit_count")
        self.assertEqual(getattr(abc["emb"], "local_name", None), "vit_count")

    def test_slot_dynamic_count_maps_data_slot_to_count_field(self):
        dyn = self.plan.slot_dynamic_count("worker.interface.merge", "input_0")
        by_src = {}
        for slot_id, count_field in dyn.items():
            src = self.plan.slots("worker.interface.merge", "input_0")[slot_id]
            by_src[src.split(".")[-1]] = count_field
        self.assertEqual(by_src, {"encode": "vit_count"})

    def test_no_static_threshold_for_dynamic(self):
        # 动态项不进静态阈值表
        self.assertEqual(
            self.plan.slot_count_thresholds("worker.interface.merge", "input_0"),
            {},
        )


class TestActivateByCountValidation(unittest.TestCase):
    """activate_by_count 静态负阈值 fail-fast 校验（§4.7-count，与老版本一致）。"""

    def test_negative_static_count_flagged(self):
        import tempfile, os
        src = '''
from omni_flow.control_flow.graph.graph_define import Role, Graph, Placeholder
worker = Role(launch_order=0); entry = Role(launch_order=1)
req = Placeholder()
emb = worker.encode(inputs=[req]); meta = worker.prep(inputs=[req])
result = worker.merge(inputs_or=[[emb, meta]], activate_by_count={"emb": 2, "meta": -1})
entry._graph_call(name="send_request", inputs=[req], wait_outputs=[result])
graph = Graph(roles=[entry, worker], global_parameters=[])
'''
        p = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, dir=_TG_DIR)
        p.write(src); p.close()
        try:
            plan = _build_plan(os.path.basename(p.name))
            errs = validate_static_plan(plan)
            self.assertTrue(any("activate_by_count" in e and "meta" in e for e in errs),
                            msg=f"errors={errs}")
        finally:
            os.unlink(p.name)


def _build_plan_from_src(src: str) -> StaticPlan:
    """Helper：把内联图源码写临时文件再 build_static_plan。"""
    import tempfile
    p = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, dir=_TG_DIR)
    p.write(src); p.close()
    try:
        return _build_plan(os.path.basename(p.name))
    finally:
        os.unlink(p.name)


# ============================================================================
# activate_by_count 在 GraphCallNode 上（§4.7-count，与老版本 _graph_call 对齐）
# ============================================================================
class TestActivateByCountOnGraphCall(unittest.TestCase):
    """graph_call 的 inputs_or 汇聚也能声明 activate_by_count；数量判据按 node
    泛化，slot_count_thresholds 把字段阈值挂到 graph_call 节点的 slot 上。"""

    @classmethod
    def setUpClass(cls):
        cls.plan = _build_plan_from_src('''
from omni_flow.control_flow.graph.graph_define import Role, Graph, Placeholder
worker = Role(launch_order=0); entry = Role(launch_order=1)
req = Placeholder()
emb = worker.encode(inputs=[req]); meta = worker.prep(inputs=[req])
entry._graph_call(
    name="send_request",
    inputs_or=[[emb, meta]],
    activate_by_count={"emb": 2, "meta": 1},
    wait_outputs=[],
)
graph = Graph(roles=[entry, worker], global_parameters=[])
''')
        cls.gc = "entry.graph_call.send_request"

    def test_activate_by_count_exposed_on_graph_call(self):
        self.assertEqual(
            self.plan.activate_by_count(self.gc), {"emb": 2, "meta": 1},
        )

    def test_slot_count_thresholds_map_to_graph_call_slots(self):
        sct = self.plan.slot_count_thresholds(self.gc, "input_0")
        # 两条 slot（emb 来自 encode、meta 来自 prep），阈值分别 2 / 1
        self.assertEqual(sorted(sct.values()), [1, 2])

    def test_validate_ok(self):
        self.assertEqual(validate_static_plan(self.plan), [])


# ============================================================================
# activate_by_count keys == inputs_or 字段集合 校验（§4.7-count check #4）
# ============================================================================
class TestActivateByCountKeysValidation(unittest.TestCase):
    """trigger keys 必须等于 inputs_or 字段集合（去除动态 count 字段）。"""

    def test_missing_trigger_for_inputs_field_flagged(self):
        # inputs_or 有 emb / meta，但 activate_by_count 只声明 emb → 报错
        plan = _build_plan_from_src('''
from omni_flow.control_flow.graph.graph_define import Role, Graph, Placeholder
worker = Role(launch_order=0); entry = Role(launch_order=1)
req = Placeholder()
emb = worker.encode(inputs=[req]); meta = worker.prep(inputs=[req])
result = worker.merge(inputs_or=[[emb, meta]], activate_by_count={"emb": 2})
entry._graph_call(name="send_request", inputs=[req], wait_outputs=[result])
graph = Graph(roles=[entry, worker], global_parameters=[])
''')
        errs = validate_static_plan(plan)
        self.assertTrue(
            any("activate_by_count keys" in e for e in errs),
            msg=f"errors={errs}",
        )

    def test_dynamic_count_field_excluded_from_comparison(self):
        # vit_count 既是动态阈值来源、又在 inputs_or 里；校验时应被剔除，不报错
        plan = _build_plan_from_src('''
from omni_flow.control_flow.graph.graph_define import Role, Graph, Placeholder
worker = Role(launch_order=0); entry = Role(launch_order=1)
req = Placeholder()
emb = worker.encode(inputs=[req]); vit_count = worker.prep(inputs=[req])
result = worker.merge(
    inputs_or=[[emb, vit_count]],
    activate_by_count={"emb": vit_count},
)
entry._graph_call(name="send_request", inputs=[req], wait_outputs=[result])
graph = Graph(roles=[entry, worker], global_parameters=[])
''')
        errs = [e for e in validate_static_plan(plan) if "activate_by_count keys" in e]
        self.assertEqual(errs, [], msg=f"unexpected key errors={errs}")


# ============================================================================
# 动态 count 字段必须出现在 inputs_or（§4.7-count check #5，回归 bcd5bc1）
# ============================================================================
class TestDynamicCountFieldMustBeSlot(unittest.TestCase):
    """bcd5bc1 修复：动态 activate_by_count 的 count 字段（如 vit_count）若没作为
    某条 inputs_or 的 slot 出现，运行期阈值永不解析 → 节点静默卡死。该校验把这种
    错误从"运行期静默卡死"提前到图解析期 fail-fast 报错。
    """

    def test_dynamic_count_field_absent_from_inputs_or_flagged(self):
        # vit_count 是 emb 的动态阈值来源，但**没有**进 inputs_or → 必须报错。
        # 注意 check #4（trigger keys == inputs 字段）会把 count 字段剔除后比较，
        # 故此图能通过 #4——必须由 #5 独立兜住。
        plan = _build_plan_from_src('''
from omni_flow.control_flow.graph.graph_define import Role, Graph, Placeholder
worker = Role(launch_order=0); entry = Role(launch_order=1)
req = Placeholder()
emb = worker.encode(inputs=[req]); vit_count = worker.prep(inputs=[req])
result = worker.merge(
    inputs_or=[[emb]],
    activate_by_count={"emb": vit_count},
)
entry._graph_call(name="send_request", inputs=[req], wait_outputs=[result])
graph = Graph(roles=[entry, worker], global_parameters=[])
''')
        errs = validate_static_plan(plan)
        self.assertTrue(
            any("必须出现在 inputs_or" in e for e in errs),
            msg=f"动态 count 字段缺席 inputs_or 应被 fail-fast 报错，实际 errors={errs}",
        )

    def test_dynamic_count_field_present_in_inputs_or_ok(self):
        # vit_count 既作动态阈值来源、又随 emb 进 inputs_or（成为桶 slot）→ 不报错。
        # 这是 hunyuan auto_dit 的正确写法：把 count 字段挂到必定产出的 data 同组。
        plan = _build_plan_from_src('''
from omni_flow.control_flow.graph.graph_define import Role, Graph, Placeholder
worker = Role(launch_order=0); entry = Role(launch_order=1)
req = Placeholder()
emb = worker.encode(inputs=[req]); vit_count = worker.prep(inputs=[req])
result = worker.merge(
    inputs_or=[[emb, vit_count]],
    activate_by_count={"emb": vit_count},
)
entry._graph_call(name="send_request", inputs=[req], wait_outputs=[result])
graph = Graph(roles=[entry, worker], global_parameters=[])
''')
        errs = [e for e in validate_static_plan(plan) if "必须出现在 inputs_or" in e]
        self.assertEqual(
            errs, [], msg=f"count 字段已在 inputs_or 不应报错，实际 errors={errs}",
        )


# ============================================================================
# 多 call site 同 (role, interface) name_map 并集合并（与老版本 graph_parser 对齐）
# ============================================================================
class TestMultiCallSiteNameMapMerge(unittest.TestCase):
    """同一 interface 被多次调用、各自带不同 name_map 时取并集，不是 last-wins。"""

    @classmethod
    def setUpClass(cls):
        cls.plan = _build_plan_from_src('''
from omni_flow.control_flow.graph.graph_define import Role, Graph, Placeholder
llm = Role(launch_order=0); entry = Role(launch_order=1)
a = Placeholder(); b = Placeholder()
x = llm.get_embedding(inputs=[a], input_name_map={"a": "ka"})
y = llm.get_embedding(
    inputs=[b],
    input_name_map={"b": "kb"},
    name_map_pairs=["b->kb:emb->yemb"],
)
entry._graph_call(name="send_request", inputs=[a, b], wait_outputs=[x, y])
graph = Graph(roles=[entry, llm], global_parameters=[])
''')
        cls.nk = "llm.interface.get_embedding"

    def test_input_name_map_is_union(self):
        self.assertEqual(
            self.plan.input_name_map(self.nk), {"a": "ka", "b": "kb"},
        )

    def test_name_map_pairs_merged_in(self):
        self.assertEqual(
            self.plan.name_map_pairs(self.nk),
            [("b", "kb", {"emb": "yemb"})],
        )


# ============================================================================
# abc-merge 节点出站去重：abc 节点 fire 一次，对外只有 ABC_MERGE_GROUP 一个输出
# 身份；下游对它只应有 1 条 slot / 1 条 ctrl_edge，绝不能按 abc 的 input_N 数
# 翻 N 倍（否则一次 fire 被发 N 个 ARRIVED → 下游 direct 节点 N 倍过火，
# 真机表现为 decoder.decode 重复 N 次）。
# ============================================================================

class TestAbcMergeDownstreamDedup(unittest.TestCase):
    """复刻 t2i：abc 节点（多 OR-group + activate_by_count）→ 单 direct 下游。"""

    @classmethod
    def setUpClass(cls):
        from omni_flow.control_flow.graph.static_plan import ABC_MERGE_GROUP
        cls.ABC = ABC_MERGE_GROUP
        # gen 有 3 个 OR-group + activate_by_count → abc-merge 节点；
        # 单 yield 出 {h, latents}；下游 dec 直连依赖 [h, latents]（类比 decode）。
        cls.plan = _build_plan_from_src('''
from omni_flow.control_flow.graph.graph_define import (
    Role, Graph, Placeholder, SessionLoadBalance,
)
work = Role(launch_order=0); deco = Role(launch_order=0); entry = Role(launch_order=1)
req = Placeholder()
a = work.srcA(inputs=[req])
b = work.srcB(inputs=[req])
side = work.sidesrc(inputs=[req])
h, latents, summary = work.gen(
    inputs_or=[[a, b], [side], [req]],
    activate_by_count={"a": 1, "b": 1, "side": 1, "req": 1},
    load_balance=SessionLoadBalance(),
)
img = deco.decode(inputs=[h, latents])
entry._graph_call(name="send_request", inputs=[req],
                  wait_outputs=[img, summary])
graph = Graph(roles=[entry, work, deco], global_parameters=[])
''')
        cls.GEN = "work.interface.gen"
        cls.DEC = "deco.interface.decode"
        cls.GC = "entry.graph_call.send_request"

    def test_gen_is_abc_merge(self):
        self.assertTrue(self.plan.is_abc_merge_node(self.GEN))

    def test_downstream_decode_has_single_slot_from_abc(self):
        # decode 依赖 gen 的 [h, latents]；gen 有 3 OR-group，修复前 decode 会有
        # 3 条 via::gen@input_{0,1,2} slot，修复后只 1 条 via::gen@__abc__。
        slots = self.plan.slots(self.DEC, "input_0")
        from_gen = [s for s, src in slots.items() if src == self.GEN]
        self.assertEqual(
            len(from_gen), 1,
            msg=f"decode 对 abc 上游 gen 应只 1 条 slot，实际 {len(from_gen)}: {from_gen}",
        )
        # decode 仍是直连节点（单前驱 → 非 join）
        self.assertFalse(self.plan.has_bucket(self.DEC, "input_0"))

    def test_gen_ctrl_edges_dedup_per_sink(self):
        # gen fire 在 ABC_MERGE_GROUP；出向边按 distinct sink 去重：
        # decode 1 条 + entry wait 1 条 = 2 条（修复前 = 3 OR-group × 2 sink = 6 条）。
        ces = self.plan.ctrl_edges(self.GEN, self.ABC)
        from collections import Counter
        by_sink = Counter(c.sink for c in ces)
        self.assertEqual(
            by_sink.get(self.DEC, 0), 1,
            msg=f"gen→decode 应 1 条 ctrl_edge，实际 {by_sink.get(self.DEC, 0)}",
        )
        self.assertEqual(
            by_sink.get(self.GC, 0), 1,
            msg=f"gen→entry(wait) 应 1 条 ctrl_edge，实际 {by_sink.get(self.GC, 0)}",
        )
        self.assertEqual(len(ces), 2, msg=f"gen 出向应共 2 条，实际 {len(ces)}: {by_sink}")

