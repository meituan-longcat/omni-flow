"""
test_paged_memory.py
====================
单元测试：paged_memory.py 中 PagedMemory.get_candidate_groups 的核心逻辑

测试策略
--------
为了避免依赖 GPU / 共享内存等重型资源，全部测试只调用
``PagedMemory.get_candidate_groups`` 静态方法，不实例化 PagedMemory 本身。

覆盖范围
--------
TestGetCartesianProduct（5个用例）
  - 空输入、单维度、两维度、三维度、单元素维度

TestAllSetCoverAlgorithm（10个用例）
  纯算法验证（直接操作覆盖模式列表）：
  - 空模式、单模式单group、互斥双模式、题目完整示例（含排序验证）
  - 所有group覆盖所有key、三互斥模式、重复模式去重、结果无重复、排序正确性

TestGetCandidateGroups（11个用例）
  端到端验证（通过真实 LayoutMeta）：
  - 空输入、单group、两相同group（全量返回两个大小=1的解）
  - 题目完整示例（4个组合、排序验证）、两互斥group
  - 多meta/group（g1单选优先）、笛卡尔积展开、结果无重复
  - 三互斥group必须全选、重复meta不重计、相同大小按频次排序

排序规则
--------
1. 组合大小（元素个数）升序
2. 相同大小时，组合中各 group 在 all_layout_group_layout_ids_list 中的
   出现次数之和升序（出现越少=覆盖越窄=越精准）
3. 以上均相同时，按字典序升序

运行
----
  cd omni-flow2
  /home/fluentllmenv/bin/python -m unittest omni_flow.data_flow.global_params_memory_pool.test_paged_memory -v
"""
from __future__ import annotations

import unittest
from collections import Counter
from typing import Any, Dict, List, Tuple

from omni_flow.data_flow.global_params_memory_pool.paged_memory import get_cartesian_product, PagedMemory
from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta


# ---------------------------------------------------------------------------
# 辅助函数：构造最简 LayoutMeta（仅用于 get_candidate_groups）
# ---------------------------------------------------------------------------

def make_layout_meta(
    sub_names_list: List[List[str]],
    slice_names_list: List[List[str]],
    page_size: int = 16,
    mid_shape: Tuple = (),
    post_shape: Tuple = (64,),
    dtype: str = "float16",
    first_n_token_for_dummy_output: int = 0,
    sliding_window_size: int = 0,
) -> LayoutMeta:
    return LayoutMeta(
        sub_names_list=sub_names_list,
        page_size=page_size,
        mid_shape=mid_shape,
        slice_names_list=slice_names_list,
        post_shape=post_shape,
        dtype=dtype,
        first_n_token_for_dummy_output=first_n_token_for_dummy_output,
        sliding_window_size=sliding_window_size,
    )


# ---------------------------------------------------------------------------
# 辅助：纯算法版全量集合覆盖 + 排序，供独立验证
# ---------------------------------------------------------------------------

def _all_set_cover_sorted(patterns: List[Tuple]) -> List[Tuple]:
    """
    给定覆盖模式列表，枚举所有有效覆盖组合（幂集枚举），过滤冗余超集，并按如下规则排序：
      1. 组合大小升序
      2. 相同大小时，各元素在 patterns 中的出现频次之和升序
      3. 以上均相同时，字典序升序
    与 PagedMemory.get_candidate_groups 内部算法一致，供独立验证。
    """
    import itertools
    if not patterns:
        return []

    group_freq: Dict[Any, int] = Counter(g for p in patterns for g in p)
    all_groups = sorted(set(g for p in patterns for g in p))

    all_groups_set = set(all_groups)
    valid_results = []
    for r in range(1, len(all_groups) + 1):
        for combo in itertools.combinations(all_groups, r):
            combo_set = set(combo)
            if all(any(g in combo_set for g in pattern) for pattern in patterns):
                valid_results.append(combo)

    # 若存在非全集的有效组合，则过滤掉全集（全集冗余）
    has_non_full = any(set(c) != all_groups_set for c in valid_results)
    if has_non_full:
        valid_results = [c for c in valid_results if set(c) != all_groups_set]

    def sort_key(combo):
        return (len(combo), sum(group_freq.get(g, 0) for g in combo), combo)

    return sorted(valid_results, key=sort_key)


# ===========================================================================
# 测试 1：get_cartesian_product 辅助函数
# ===========================================================================

class TestGetCartesianProduct(unittest.TestCase):

    def test_empty_input(self):
        self.assertEqual(get_cartesian_product([]), [()])

    def test_single_dim(self):
        result = get_cartesian_product([["a", "b"]])
        self.assertEqual(sorted(result), [("a",), ("b",)])

    def test_two_dims(self):
        result = get_cartesian_product([["a", "b"], ["x", "y"]])
        expected = sorted([("a", "x"), ("a", "y"), ("b", "x"), ("b", "y")])
        self.assertEqual(sorted(result), expected)

    def test_three_dims(self):
        result = get_cartesian_product([["0", "1"], ["k", "v"], ["h"]])
        self.assertEqual(len(result), 4)

    def test_single_element_dims(self):
        result = get_cartesian_product([["only"]])
        self.assertEqual(result, [("only",)])


# ===========================================================================
# 测试 2：全量集合覆盖算法正确性（纯逻辑，不依赖 LayoutMeta）
# ===========================================================================

class TestAllSetCoverAlgorithm(unittest.TestCase):

    def test_empty_patterns(self):
        self.assertEqual(_all_set_cover_sorted([]), [])

    def test_single_pattern_single_group(self):
        # 只有一个模式、只能被 g1 覆盖 → 唯一解
        result = _all_set_cover_sorted([("g1",)])
        self.assertEqual(result, [("g1",)])

    def test_disjoint_two_groups(self):
        # 两模式互不重叠，唯一有效组合是同时选 g1 和 g2
        result = _all_set_cover_sorted([("g1",), ("g2",)])
        self.assertEqual(result, [("g1", "g2")])

    def test_docstring_example_full(self):
        """
        题目完整示例：patterns = [(1, 2), (2, 3)]
          group 出现次数：1→1次, 2→2次, 3→1次

          所有有效覆盖组合：
            大小=1：(2,)           频次和=2
            大小=2：(1,3)          频次和=1+1=2
                    (1,2)          频次和=1+2=3
                    (2,3)          频次和=2+1=3

          排序后：[(2,), (1,3), (1,2), (2,3)]
          注意 (1,2) 与 (2,3) 频次和相同，按字典序 (1,2) < (2,3)
        """
        patterns = [("1", "2"), ("2", "3")]
        result = _all_set_cover_sorted(patterns)
        # 验证完整列表及顺序
        self.assertEqual(result, [("2",), ("1", "3"), ("1", "2"), ("2", "3")])

    def test_first_element_is_smallest_cover(self):
        """
        第一个元素必须是元素个数最少的有效组合之一
        """
        patterns = [("g1", "g2"), ("g2", "g3")]
        result = _all_set_cover_sorted(patterns)
        min_size = len(result[0])
        self.assertEqual(min_size, 1)
        self.assertEqual(result[0], ("g2",))

    def test_all_groups_cover_all_keys(self):
        """
        所有模式都可被 g1/g2/g3 中任意一个覆盖 → 大小=1 的解有3个，排在前面
        """
        patterns = [("g1", "g2", "g3"), ("g1", "g2", "g3")]
        result = _all_set_cover_sorted(patterns)
        # 前三个都是大小=1的解
        self.assertEqual(len(result[0]), 1)
        size1_combos = [r for r in result if len(r) == 1]
        self.assertEqual(len(size1_combos), 3)

    def test_three_disjoint_patterns(self):
        """
        三个互不重叠的模式，唯一有效组合是全选三个
        """
        result = _all_set_cover_sorted([("g1",), ("g2",), ("g3",)])
        self.assertEqual(result, [("g1", "g2", "g3")])

    def test_no_duplicate_results(self):
        patterns = [("g1", "g2"), ("g2", "g3")]
        result = _all_set_cover_sorted(patterns)
        self.assertEqual(len(result), len(set(result)))

    def test_sort_by_freq_sum_within_same_size(self):
        """
        验证相同大小时，频次和低的排在前面
        patterns = [(1,2), (2,3)]：
          (1,3) 频次和 = 1+1 = 2
          (1,2) 频次和 = 1+2 = 3
          (2,3) 频次和 = 2+1 = 3
        所以大小=2 的排序：(1,3) < (1,2) < (2,3)
        """
        patterns = [("1", "2"), ("2", "3")]
        result = _all_set_cover_sorted(patterns)
        size2 = [r for r in result if len(r) == 2]
        self.assertEqual(size2[0], ("1", "3"))  # 频次和最小
        self.assertIn(("1", "2"), size2)
        self.assertIn(("2", "3"), size2)

    def test_redundant_patterns_same_as_deduped(self):
        """
        重复的覆盖模式不影响结果
        """
        patterns_dup = [("g1", "g2"), ("g1", "g2"), ("g2", "g3"), ("g2", "g3")]
        patterns_clean = [("g1", "g2"), ("g2", "g3")]
        self.assertEqual(
            _all_set_cover_sorted(patterns_dup),
            _all_set_cover_sorted(patterns_clean),
        )


# ===========================================================================
# 测试 3：PagedMemory.get_candidate_groups 端到端（通过构造 LayoutMeta）
# ===========================================================================

class TestGetCandidateGroups(unittest.TestCase):
    """
    通过真实 LayoutMeta 对象调用 PagedMemory.get_candidate_groups，
    端到端验证从 LayoutMeta 展开 key → 全量集合覆盖 → 排序的完整流程。
    """

    # ------------------------------------------------------------------
    # 3.1 空输入
    # ------------------------------------------------------------------
    def test_empty_dict(self):
        result = PagedMemory.get_candidate_groups({})
        self.assertEqual(result, [])

    # ------------------------------------------------------------------
    # 3.2 单个 group，单个 LayoutMeta
    # ------------------------------------------------------------------
    def test_single_group_single_meta(self):
        """只有一个 group → 唯一有效组合就是该 group 自身"""
        lm = make_layout_meta(
            sub_names_list=[["layer_0"]],
            slice_names_list=[["key", "value"]],
        )
        result = PagedMemory.get_candidate_groups({"group_A": [lm]})
        self.assertEqual(result, [("group_A",)])

    # ------------------------------------------------------------------
    # 3.3 两个 group，完全相同的 LayoutMeta（key 完全重叠）
    # ------------------------------------------------------------------
    def test_two_groups_identical_meta_both_returned(self):
        """
        两个 group 包含完全相同 LayoutMeta：
        - 大小=1 的有效组合有 2 个：(g1,) 和 (g2,)
        - (g1, g2) 是两者的超集，被过滤为冗余
        - 共 2 个非冗余组合
        """
        lm = make_layout_meta(
            sub_names_list=[["layer_0"]],
            slice_names_list=[["key"]],
        )
        layout_metas_dict = {"g1": [lm], "g2": [lm]}
        result = PagedMemory.get_candidate_groups(layout_metas_dict)
        # 只有两个大小=1 的解
        self.assertEqual(len(result), 2)
        self.assertIn(("g1",), result)
        self.assertIn(("g2",), result)
        # 超集 (g1, g2) 被过滤，不应出现
        self.assertNotIn(("g1", "g2"), result)

    # ------------------------------------------------------------------
    # 3.4 题目完整示例：验证所有有效组合及排序
    # ------------------------------------------------------------------
    def test_full_example_all_combos_and_order(self):
        """
        构造使 patterns = [(g1,g2), (g2,g3)] 的场景：
          g1 覆盖 key=key，g2 覆盖 key=key 和 key=value，g3 覆盖 key=value

        group 出现频次：g1→1, g2→2, g3→1
        所有有效组合（按排序）：
          1. (g2,)       大小=1, 频次和=2
          2. (g1, g3)    大小=2, 频次和=2
          3. (g1, g2)    大小=2, 频次和=3
          4. (g2, g3)    大小=2, 频次和=3  （字典序 (g1,g2) < (g2,g3)）
        """
        lm_g1 = make_layout_meta([["layer_0"]], [["k"]])
        lm_g2 = make_layout_meta([["layer_0"]], [["k", "v"]])
        lm_g3 = make_layout_meta([["layer_0"]], [["v"]])
        layout_metas_dict = {"g1": [lm_g1], "g2": [lm_g2], "g3": [lm_g3]}
        result = PagedMemory.get_candidate_groups(layout_metas_dict)

        # 验证总共 4 个组合
        self.assertEqual(len(result), 4)
        # 第一个是 (g2,)
        self.assertEqual(result[0], ("g2",))
        # (g1, g3) 频次和最小，排在大小=2 的首位
        self.assertEqual(result[1], ("g1", "g3"))
        # 剩余两个大小=2 按字典序
        self.assertIn(("g1", "g2"), result[2:])
        self.assertIn(("g2", "g3"), result[2:])
        self.assertLess(result[2], result[3])  # 字典序

    # ------------------------------------------------------------------
    # 3.5 两个完全不重叠的 group
    # ------------------------------------------------------------------
    def test_two_disjoint_groups_only_one_combo(self):
        """
        g1 只覆盖 layer_0，g2 只覆盖 layer_1 → 唯一有效组合是 (g1, g2)
        """
        lm_g1 = make_layout_meta([["layer_0"]], [["key"]])
        lm_g2 = make_layout_meta([["layer_1"]], [["key"]])
        result = PagedMemory.get_candidate_groups({"g1": [lm_g1], "g2": [lm_g2]})
        self.assertEqual(result, [("g1", "g2")])

    # ------------------------------------------------------------------
    # 3.6 多 LayoutMeta per group
    # ------------------------------------------------------------------
    def test_multi_meta_per_group_g1_single_wins(self):
        """
        g1 包含 layer_0 和 layer_1，g2 只包含 layer_0：
        - (g1,) 单独有效，大小=1
        - (g1, g2) 大小=2
        - (g2,) 无效（layer_1 未覆盖）
        第一个解为 (g1,)
        """
        lm_layer0 = make_layout_meta([["layer_0"]], [["key"]])
        lm_layer1 = make_layout_meta([["layer_1"]], [["key"]])
        result = PagedMemory.get_candidate_groups({
            "g1": [lm_layer0, lm_layer1],
            "g2": [lm_layer0],
        })
        self.assertEqual(result[0], ("g1",))
        # (g2,) 不应出现（无法覆盖 layer_1）
        self.assertNotIn(("g2",), result)

    # ------------------------------------------------------------------
    # 3.7 笛卡尔积展开 sub_names_list 多维度
    # ------------------------------------------------------------------
    def test_cartesian_sub_names_single_group(self):
        """
        sub_names_list=[["layer_0","layer_1"], ["head_0","head_1"]] 产生4个key；
        g1 覆盖全部 → 唯一有效组合 (g1,)
        """
        lm = make_layout_meta(
            sub_names_list=[["layer_0", "layer_1"], ["head_0", "head_1"]],
            slice_names_list=[["key"]],
        )
        result = PagedMemory.get_candidate_groups({"g1": [lm]})
        self.assertEqual(result, [("g1",)])

    # ------------------------------------------------------------------
    # 3.8 结果无重复
    # ------------------------------------------------------------------
    def test_results_no_duplicates(self):
        lm1 = make_layout_meta([["layer_0"]], [["key", "value"]])
        lm2 = make_layout_meta([["layer_0"]], [["key"]])
        lm3 = make_layout_meta([["layer_0"]], [["value"]])
        result = PagedMemory.get_candidate_groups({
            "gA": [lm1], "gB": [lm2], "gC": [lm3],
        })
        self.assertEqual(len(result), len(set(result)), "结果中有重复")

    # ------------------------------------------------------------------
    # 3.9 三个互斥 group 必须全选
    # ------------------------------------------------------------------
    def test_three_disjoint_groups_must_select_all(self):
        """
        g1→layer_0, g2→layer_1, g3→layer_2，三者互不重叠 → 唯一组合是全选
        """
        result = PagedMemory.get_candidate_groups({
            "g1": [make_layout_meta([["layer_0"]], [["key"]])],
            "g2": [make_layout_meta([["layer_1"]], [["key"]])],
            "g3": [make_layout_meta([["layer_2"]], [["key"]])],
        })
        self.assertEqual(result, [("g1", "g2", "g3")])

    # ------------------------------------------------------------------
    # 3.10 同一 group 对同一 key 不重复登记
    # ------------------------------------------------------------------
    def test_duplicate_meta_in_same_group(self):
        """
        同一 group 有两份完全相同的 LayoutMeta，不应重复计入覆盖列表
        """
        lm = make_layout_meta([["layer_0"]], [["key"]])
        result = PagedMemory.get_candidate_groups({"g1": [lm, lm]})
        self.assertEqual(result[0], ("g1",))

    # ------------------------------------------------------------------
    # 3.11 相同大小时按频次总和排序
    # ------------------------------------------------------------------
    def test_same_size_sorted_by_freq_sum(self):
        """
        patterns = [(g1,g2), (g2,g3)] 时：
        - (g1,g3) 频次和 = 1+1 = 2，排在大小=2 解的第一位
        - (g1,g2) 和 (g2,g3) 频次和均为 3，排在后面
        """
        lm_g1 = make_layout_meta([["layer_0"]], [["k"]])
        lm_g2 = make_layout_meta([["layer_0"]], [["k", "v"]])
        lm_g3 = make_layout_meta([["layer_0"]], [["v"]])
        result = PagedMemory.get_candidate_groups({
            "g1": [lm_g1], "g2": [lm_g2], "g3": [lm_g3],
        })
        size2_results = [r for r in result if len(r) == 2]
        # 频次和最小的 (g1, g3) 必须排在大小=2 的第一位
        self.assertEqual(size2_results[0], ("g1", "g3"))


# ===========================================================================
# 入口
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
