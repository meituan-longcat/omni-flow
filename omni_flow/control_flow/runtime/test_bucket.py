"""Bucket / BucketRegistry / activation_id 单测。

覆盖场景见 REFACTOR_PROMPT.md §10.3.2 / §10.3.10：
- BucketId 4 元组唯一性
- activation_id 公式确定性 / 抗碰撞
- can_fire 判据（含 SLOT_EOS / unreachable / critical）
- tombstone 迟到信号丢弃
- 同 slot 多 payload 排序（菱形 pre-sink 多 yield）
- OR group 兄弟 cancel
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import FrozenSet

from omni_flow.control_flow.runtime.bucket import (
    Bucket,
    BucketId,
    BucketRegistry,
    BucketState,
    FramePayload,
    UnreachableReason,
    _RegistryStaticView,
    compute_activation_id,
    compute_activation_id_diamond,
)

# ============================================================================
# Test fixture：手写 _RegistryStaticView（不依赖 GraphParser，方便单测）
# ============================================================================

class FakeView(_RegistryStaticView):
    """单测用静态 view。"""

    def __init__(self, buckets_spec):
        # buckets_spec: dict[(owner, group)] = (required: set, critical: set)
        self._spec = buckets_spec

    def required_inputs(self, owner, group) -> FrozenSet[str]:
        return frozenset(self._spec.get((owner, group), (set(), set()))[0])

    def critical_slots(self, owner, group) -> FrozenSet[str]:
        return frozenset(self._spec.get((owner, group), (set(), set()))[1])

    def has_bucket(self, owner, group) -> bool:
        return (owner, group) in self._spec


class FakeAbcView(_RegistryStaticView):
    """单测用 abc-merge 静态 view：驱动 BucketRegistry 创建字段粒度判死的合并桶。

    复刻 hunyuan auto_dit 的 ``diffusion.generate_image``——activate_by_count 节点级
    合并桶（is_abc_merge=True）。fire / 判死按 trigger 字段粒度走 _field_status。
    """

    def __init__(self, owner, group, slot_src, slot_fields, field_thresholds,
                 critical=()):
        self._owner = owner
        self._group = group
        self._slot_src = dict(slot_src)
        self._slot_fields = {s: frozenset(f) for s, f in slot_fields.items()}
        self._field_thresholds = dict(field_thresholds)
        self._critical = frozenset(critical)

    def _match(self, owner, group):
        return owner == self._owner and group == self._group

    def has_bucket(self, owner, group) -> bool:
        return self._match(owner, group)

    def required_inputs(self, owner, group) -> FrozenSet[str]:
        return frozenset(self._slot_src.keys()) if self._match(owner, group) else frozenset()

    def critical_slots(self, owner, group) -> FrozenSet[str]:
        return self._critical if self._match(owner, group) else frozenset()

    def slot_to_src(self, owner, group):
        return dict(self._slot_src) if self._match(owner, group) else {}

    def slot_required_fields(self, owner, group):
        return dict(self._slot_fields) if self._match(owner, group) else {}

    def slot_count_thresholds(self, owner, group):
        # 字段静态阈值映射回 slot（每 slot 单字段）
        if not self._match(owner, group):
            return {}
        out = {}
        for s, fs in self._slot_fields.items():
            f = next(iter(fs))
            if f in self._field_thresholds:
                out[s] = self._field_thresholds[f]
        return out

    def is_abc_merge(self, owner, group) -> bool:
        return self._match(owner, group)

    def field_count_thresholds(self, owner):
        return dict(self._field_thresholds) if owner == self._owner else {}


def _bid(gc="gc1", owner="merge", group="input_0", aid="aid1") -> BucketId:
    return BucketId(gc_rid=gc, owner_node=owner, or_group=group, activation_id=aid)


# ============================================================================
# BucketId 4 元组 + activation_id 公式
# ============================================================================

class TestBucketIdAndActivationId(unittest.TestCase):

    def test_bucket_id_4_tuple_uniqueness(self):
        """不同字段值产生不同 BucketId（hash + ==）。"""
        a = BucketId("gc1", "merge", "input_0", "aid1")
        b = BucketId("gc1", "merge", "input_0", "aid1")
        c = BucketId("gc1", "merge", "input_0", "aid2")
        d = BucketId("gc1", "merge", "input_1", "aid1")
        e = BucketId("gc1", "other", "input_0", "aid1")
        f = BucketId("gc2", "merge", "input_0", "aid1")
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        for x in (c, d, e, f):
            self.assertNotEqual(a, x)
        self.assertEqual(len({a, b, c, d, e, f}), 5)  # b 与 a 重合

    def test_activation_id_deterministic(self):
        kw = dict(
            gc_rid="gc",
            upstream_activation_id="aid_up",
            upstream_node="A",
            upstream_producer_yield_idx=0,
            downstream_or_group="input_0",
            downstream_node="Z",
        )
        self.assertEqual(compute_activation_id(**kw), compute_activation_id(**kw))

    def test_activation_id_different_yield_idx_diff_id(self):
        """multi-yield K 帧 → K 个不同 activation_id（公式 A）。"""
        ids = set()
        for k in range(5):
            ids.add(compute_activation_id(
                gc_rid="gc",
                upstream_activation_id="aid",
                upstream_node="A",
                upstream_producer_yield_idx=k,
                downstream_or_group="input_0",
                downstream_node="Z",
            ))
        self.assertEqual(len(ids), 5)

    def test_activation_id_diamond_same_root_yields_same_aid(self):
        """同一 diamond_root 同一帧 → 不同 sink 路径共享 aid（公式 C 累积语义）。"""
        # 路径 1：root A 的 yield 0 经 B 到 Z
        aid_via_B = compute_activation_id_diamond(
            gc_rid="gc",
            diamond_root_activation_id="aid_root",
            diamond_root_node="A",
            diamond_root_producer_yield_idx=0,
            downstream_or_group="input_0",
            downstream_node="Z",
        )
        # 路径 2：root A 的 yield 0 直连到 Z
        aid_direct = compute_activation_id_diamond(
            gc_rid="gc",
            diamond_root_activation_id="aid_root",
            diamond_root_node="A",
            diamond_root_producer_yield_idx=0,
            downstream_or_group="input_0",
            downstream_node="Z",
        )
        self.assertEqual(aid_via_B, aid_direct)

    def test_activation_id_diamond_diff_yield_idx_diff_aid(self):
        """菱形源 K 次 yield → 下游汇聚点分 K 桶（公式 C）。"""
        ids = set()
        for k in range(3):
            ids.add(compute_activation_id_diamond(
                gc_rid="gc",
                diamond_root_activation_id="aid_root",
                diamond_root_node="A",
                diamond_root_producer_yield_idx=k,
                downstream_or_group="input_0",
                downstream_node="Z",
            ))
        self.assertEqual(len(ids), 3)

    def test_activation_id_gc_isolation(self):
        """跨 gc_rid 隔离：同输入不同 gc → 不同 aid。"""
        kw = dict(
            upstream_activation_id="aid",
            upstream_node="A",
            upstream_producer_yield_idx=0,
            downstream_or_group="input_0",
            downstream_node="Z",
        )
        self.assertNotEqual(
            compute_activation_id(gc_rid="g1", **kw),
            compute_activation_id(gc_rid="g2", **kw),
        )


# ============================================================================
# Bucket payload 合并语义
# ============================================================================

class TestBucketPayloadMerge(unittest.TestCase):

    def test_default_field_keeps_last_frame_scalar(self):
        bucket = Bucket(bucket_id=_bid())
        bucket.received_inputs["slot"] = [
            FramePayload(data={"value": "first"}, producer_yield_idx=0),
            FramePayload(data={"value": "second"}, producer_yield_idx=1),
        ]

        merged = bucket.merge_payloads()

        self.assertEqual(merged, {"value": "second"})

    def test_count_two_aggregates_values_in_yield_order(self):
        bucket = Bucket(
            bucket_id=_bid(),
            is_abc_merge=True,
            field_count_thresholds={
                "image_embeds": 2,
                "vae_latents": 2,
                "diffusion_params": 1,
            },
        )
        # 故意逆序放入，验证按 producer_yield_idx 恢复逐图顺序。
        bucket.received_inputs["vit_slot"] = [
            FramePayload(data={"image_embeds": "vit-1"}, producer_yield_idx=1),
            FramePayload(data={"image_embeds": "vit-0"}, producer_yield_idx=0),
        ]
        bucket.received_inputs["vae_slot"] = [
            FramePayload(data={"vae_latents": "vae-1"}, producer_yield_idx=1),
            FramePayload(data={"vae_latents": "vae-0"}, producer_yield_idx=0),
        ]
        bucket.received_inputs["params_slot"] = [
            FramePayload(data={"diffusion_params": {"steps": 50}}, producer_yield_idx=0),
        ]

        merged = bucket.merge_payloads()

        self.assertEqual(merged["image_embeds"], ["vit-0", "vit-1"])
        self.assertEqual(merged["vae_latents"], ["vae-0", "vae-1"])
        self.assertEqual(merged["diffusion_params"], {"steps": 50})

    def test_count_two_flattens_per_frame_allocation_wrappers(self):
        @dataclass
        class _TensorWrapper:
            tensor_name: str
            dtype: str
            shape: tuple

        bucket = Bucket(
            bucket_id=_bid(),
            is_abc_merge=True,
            field_count_thresholds={"image_embeds": 2},
        )
        image_0 = _TensorWrapper(
            tensor_name="image_0", dtype="torch.bfloat16", shape=(4, 2),
        )
        image_1 = _TensorWrapper(
            tensor_name="image_1", dtype="torch.bfloat16", shape=(6, 2),
        )
        bucket.received_inputs["slot"] = [
            FramePayload(data={"image_embeds": [image_0]}, producer_yield_idx=0),
            FramePayload(data={"image_embeds": [image_1]}, producer_yield_idx=1),
        ]

        merged = bucket.merge_payloads()

        self.assertEqual(merged["image_embeds"], [image_0, image_1])
        self.assertTrue(all(isinstance(v, _TensorWrapper) for v in merged["image_embeds"]))

    def test_counted_field_only_aggregates_declared_provider_slots(self):
        bucket = Bucket(
            bucket_id=_bid(),
            is_abc_merge=True,
            field_count_thresholds={"image_embeds": 2},
            slot_required_fields={
                "image_slot": frozenset({"image_embeds"}),
                "metadata_slot": frozenset({"metadata"}),
            },
        )
        bucket.received_inputs["image_slot"] = [
            FramePayload(data={"image_embeds": "image-0"}, producer_yield_idx=0),
            FramePayload(data={"image_embeds": "image-1"}, producer_yield_idx=1),
        ]
        bucket.received_inputs["metadata_slot"] = [
            FramePayload(
                data={"metadata": "meta", "image_embeds": "incidental"},
                producer_yield_idx=0,
            ),
        ]

        merged = bucket.merge_payloads()

        self.assertEqual(merged["image_embeds"], ["image-0", "image-1"])

    def test_counted_field_fails_when_static_metadata_has_no_provider(self):
        bucket = Bucket(
            bucket_id=_bid(),
            is_abc_merge=True,
            field_count_thresholds={"image_embeds": 2},
            slot_required_fields={"other_slot": frozenset({"metadata"})},
        )
        bucket.received_inputs["other_slot"] = [
            FramePayload(data={"image_embeds": "incidental-0"}, producer_yield_idx=0),
            FramePayload(data={"image_embeds": "incidental-1"}, producer_yield_idx=1),
        ]

        with self.assertRaisesRegex(RuntimeError, "no declared provider slot"):
            bucket.merge_payloads()

    def test_counted_field_fails_fast_when_values_are_incomplete(self):
        bucket = Bucket(
            bucket_id=_bid(),
            is_abc_merge=True,
            field_count_thresholds={"image_embeds": 2},
        )
        bucket.received_inputs["slot"] = [
            FramePayload(data={"image_embeds": "vit-0"}, producer_yield_idx=0),
        ]

        with self.assertRaisesRegex(RuntimeError, "expected 2 values, got 1"):
            bucket.merge_payloads()


# ============================================================================
# Bucket.can_fire 判据（§4.7）
# ============================================================================

class TestBucketCanFire(unittest.TestCase):

    def _make_bucket(self, required, critical=()) -> Bucket:
        return Bucket(
            bucket_id=_bid(),
            required_inputs=frozenset(required),
            critical_slots=frozenset(critical),
        )

    def test_arrived_only_no_eos_not_satisfied(self):
        """ARRIVED 但没 SLOT_EOS → slot 不算满足。"""
        b = self._make_bucket({"s1", "s2"})
        b.received_inputs["s1"] = [FramePayload()]
        b.received_inputs["s2"] = [FramePayload()]
        self.assertFalse(b.can_fire())

    def test_eos_with_data_satisfies(self):
        b = self._make_bucket({"s1", "s2"})
        b.received_inputs["s1"] = [FramePayload()]
        b.received_inputs["s2"] = [FramePayload()]
        b.slot_eos = {"s1", "s2"}
        self.assertTrue(b.can_fire())

    def test_eos_without_data_not_satisfied(self):
        """slot_eos 有但 received 空 → 不算满足（也不在 unreachable）。"""
        b = self._make_bucket({"s1"})
        b.slot_eos = {"s1"}
        # received_inputs 空
        self.assertFalse(b.can_fire())

    def test_field_coverage_partial_not_satisfied(self):
        """字段覆盖防线（§9.1-bis）：slot 声明 {prefix_len, recompute_len}，
        只到 prefix_len（残缺帧）→ slot 不满足 → 不能 fire。

        这是 deepseek group 0 误激活在桶侧的防线：即使上游漏发了全量命中，
        桶也会因字段未覆盖而拒绝触发。
        """
        b = Bucket(
            bucket_id=_bid(),
            required_inputs=frozenset({"s1"}),
            slot_required_fields={"s1": frozenset({"prefix_len", "recompute_len"})},
        )
        b.received_inputs["s1"] = [FramePayload(data={"prefix_len": 1})]  # 缺 recompute_len
        b.slot_eos = {"s1"}
        self.assertFalse(b.slot_satisfied("s1"))
        self.assertFalse(b.can_fire())

    def test_field_coverage_full_satisfies(self):
        """字段全到齐 → slot 满足 → 可 fire。"""
        b = Bucket(
            bucket_id=_bid(),
            required_inputs=frozenset({"s1"}),
            slot_required_fields={"s1": frozenset({"prefix_len", "recompute_len"})},
        )
        b.received_inputs["s1"] = [FramePayload(data={"prefix_len": 1, "recompute_len": 2})]
        b.slot_eos = {"s1"}
        self.assertTrue(b.slot_satisfied("s1"))
        self.assertTrue(b.can_fire())

    def test_field_coverage_accumulates_across_payloads(self):
        """同 slot 多 payload（pre-sink 多 yield）字段并集覆盖即满足。"""
        b = Bucket(
            bucket_id=_bid(),
            required_inputs=frozenset({"s1"}),
            slot_required_fields={"s1": frozenset({"a", "b"})},
        )
        b.received_inputs["s1"] = [
            FramePayload(data={"a": 1}, producer_yield_idx=0),
            FramePayload(data={"b": 2}, producer_yield_idx=1),
        ]
        b.slot_eos = {"s1"}
        self.assertTrue(b.slot_satisfied("s1"))

    def test_field_coverage_unknown_fields_fallback(self):
        """slot_required_fields 未知（空）→ 退化为 received 非空即满足（向后兼容）。"""
        b = self._make_bucket({"s1"})  # 不带 slot_required_fields
        b.received_inputs["s1"] = [FramePayload(data={"whatever": 1})]
        b.slot_eos = {"s1"}
        self.assertTrue(b.slot_satisfied("s1"))

    def test_unreachable_non_critical_still_fires(self):
        """非关键 slot UNREACHABLE，其他到齐仍能 fire。"""
        b = self._make_bucket({"s1", "s2"}, critical={"s1"})
        b.received_inputs["s1"] = [FramePayload()]
        b.slot_eos = {"s1"}
        b.unreachable_inputs = {"s2"}  # 非关键
        self.assertTrue(b.can_fire())

    def test_critical_unreachable_blocks_fire(self):
        """关键 slot 不可达 + 没 received → 不能 fire（实际应已 DEAD）。"""
        b = self._make_bucket({"s1", "s2"}, critical={"s1"})
        b.unreachable_inputs = {"s1"}
        b.received_inputs["s2"] = [FramePayload()]
        b.slot_eos = {"s2"}
        self.assertFalse(b.can_fire())

    def test_state_not_waiting_blocks_fire(self):
        b = self._make_bucket({"s1"})
        b.received_inputs["s1"] = [FramePayload()]
        b.slot_eos = {"s1"}
        b.state = BucketState.FIRING
        self.assertFalse(b.can_fire())

    def test_collect_payloads_sorted_by_yield_idx(self):
        """菱形 pre-sink 多 yield：同 slot 多 payload 按 producer_yield_idx 排序。"""
        b = self._make_bucket({"s1"})
        # 故意乱序插入
        b.received_inputs["s1"] = [
            FramePayload(data={"v": 2}, producer_yield_idx=2),
            FramePayload(data={"v": 0}, producer_yield_idx=0),
            FramePayload(data={"v": 1}, producer_yield_idx=1),
        ]
        out = b.collect_payloads_sorted()
        self.assertEqual([p.data["v"] for p in out["s1"]], [0, 1, 2])


# ============================================================================
# 数量阈值触发（activate_by_count，§4.7-count）
# 迁移自 control_flow/dependence/test_activate_by_count_gate.py 的静态语义，
# 在 v2 桶判据上验证（架构不同：v2 是桶内数量判据，非 role 级 gate）。
# ============================================================================

class TestBucketCountThreshold(unittest.TestCase):

    def _count_bucket(self, thresholds, required=None) -> Bucket:
        req = required if required is not None else set(thresholds.keys())
        return Bucket(
            bucket_id=_bid(),
            required_inputs=frozenset(req),
            slot_count_thresholds=dict(thresholds),
        )

    def test_count_triggers_after_n_arrivals(self):
        """阈值 2：来 1 帧不满足，来 2 帧满足。对应老 test_static_count_triggers_after_n_arrivals。"""
        b = self._count_bucket({"emb": 2})
        b.received_inputs["emb"] = [FramePayload(data={"emb": "e1"})]
        self.assertFalse(b.slot_satisfied("emb"))
        self.assertFalse(b.can_fire())
        b.received_inputs["emb"].append(FramePayload(data={"emb": "e2"}))
        self.assertTrue(b.slot_satisfied("emb"))
        self.assertTrue(b.can_fire())

    def test_count_no_eos_required(self):
        """数量判据不要求 slot_eos——攒够即触发，不等上游声明发完。"""
        b = self._count_bucket({"emb": 1})
        b.received_inputs["emb"] = [FramePayload(data={"emb": "e1"})]
        # 没有 slot_eos
        self.assertNotIn("emb", b.slot_eos)
        self.assertTrue(b.slot_satisfied("emb"))

    def test_count_zero_skips_field(self):
        """阈值 0：可选 slot，无数据也立即满足。对应老 test_static_count_zero_skips_field。"""
        b = self._count_bucket({"emb": 1, "image_embeds": 0})
        b.received_inputs["emb"] = [FramePayload(data={"emb": "e1"})]
        # image_embeds 无数据，但阈值 0 → 满足
        self.assertTrue(b.slot_satisfied("image_embeds"))
        self.assertTrue(b.slot_satisfied("emb"))
        self.assertTrue(b.can_fire())

    def test_count_zero_with_data_still_satisfied(self):
        """阈值 0 但有数据（cfg=2 的 uncond）→ 满足，数据照常带进 fire。"""
        b = self._count_bucket({"emb": 1, "uncond_emb": 0})
        b.received_inputs["emb"] = [FramePayload(data={"emb": "e1"})]
        b.received_inputs["uncond_emb"] = [
            FramePayload(data={"uncond_emb": "u1"}),
            FramePayload(data={"uncond_emb": "u2"}),
        ]
        self.assertTrue(b.slot_satisfied("uncond_emb"))
        self.assertTrue(b.can_fire())
        # fire 时数据全在（collect 不丢）
        collected = b.collect_payloads_sorted()
        self.assertEqual(len(collected["uncond_emb"]), 2)

    def test_count_mixed_blocks_until_all_met(self):
        """多 count slot：任一未达阈值 → 不 fire。"""
        b = self._count_bucket({"a": 2, "b": 1})
        b.received_inputs["a"] = [FramePayload(data={"a": 1})]
        b.received_inputs["b"] = [FramePayload(data={"b": 1})]
        # a 只有 1 < 2 → 不满足
        self.assertFalse(b.can_fire())
        b.received_inputs["a"].append(FramePayload(data={"a": 2}))
        self.assertTrue(b.can_fire())

    def test_registry_count_bucket_fires_on_arrived_without_eos(self):
        """注册表级：count 桶在每帧 ARRIVED 后尝试 fire，攒够即触发（无需 EOS）。"""
        class _CountView(_RegistryStaticView):
            def required_inputs(self, owner, group):
                return frozenset({"emb"})
            def critical_slots(self, owner, group):
                return frozenset()
            def has_bucket(self, owner, group):
                return True
            def slot_count_thresholds(self, owner, group):
                return {"emb": 2}

        reg = BucketRegistry(gc_rid="gc1", view=_CountView())
        fired = []
        reg.on_fire = lambda b: fired.append(b)
        bid = _bid()
        # 第 1 帧：未达阈值 2 → 不 fire
        reg.on_arrived(bid, "emb", FramePayload(data={"emb": "e1"}))
        self.assertEqual(len(fired), 0)
        # 第 2 帧：达到阈值 → fire（注意没有发任何 SLOT_EOS）
        reg.on_arrived(bid, "emb", FramePayload(data={"emb": "e2"}))
        self.assertEqual(len(fired), 1)
        self.assertEqual(len(fired[0].received_inputs["emb"]), 2)

    def test_dynamic_count_not_satisfied_until_resolved(self):
        """动态阈值 slot：count 未解析前不满足，即使已攒了帧。"""
        b = Bucket(
            bucket_id=_bid(),
            required_inputs=frozenset({"emb"}),
            slot_dynamic_count={"emb": "vit_count"},
        )
        b.received_inputs["emb"] = [
            FramePayload(data={"emb": "e1"}),
            FramePayload(data={"emb": "e2"}),
        ]
        # 阈值未解析 → 不满足
        self.assertFalse(b.slot_satisfied("emb"))
        self.assertFalse(b.can_fire())
        # 解析阈值 = 2 → 现在 2 帧满足
        b.resolve_count_threshold("emb", 2)
        self.assertTrue(b.slot_satisfied("emb"))
        self.assertTrue(b.can_fire())

    def test_dynamic_count_zero_is_optional(self):
        """动态阈值解析为 0 → 可选 slot，无数据也满足（t2i 的 image_embeds=0）。"""
        b = Bucket(
            bucket_id=_bid(),
            required_inputs=frozenset({"image_embeds"}),
            slot_dynamic_count={"image_embeds": "vit_count"},
        )
        # 无数据，解析为 0
        b.resolve_count_threshold("image_embeds", 0)
        self.assertTrue(b.slot_satisfied("image_embeds"))
        self.assertTrue(b.can_fire())

    def test_default_count_decode(self):
        """默认解码支持标量包装；非法值必须报错而非误判为可选。"""
        from omni_flow.control_flow.runtime.controller import _default_count_decode

        class _T:
            def item(self):
                return 3

        class _Wrapper:
            dtype = "torch.int64"
            shape = (1,)

            def __init__(self, value):
                self.value = value

        self.assertEqual(_default_count_decode("c", 2), 2)
        self.assertEqual(_default_count_decode("c", [5]), 5)
        self.assertEqual(_default_count_decode("c", _T()), 3)
        self.assertEqual(_default_count_decode("c", [_Wrapper([7])]), 7)
        for invalid in (None, "bad", [], [1, 2], -1, 1.5, True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    _default_count_decode("c", invalid)

    def test_resolve_threshold_rejects_negative_custom_decoder_result(self):
        b = Bucket(bucket_id=_bid())
        with self.assertRaises(ValueError):
            b.resolve_count_threshold("slot", -1)
        with self.assertRaises(ValueError):
            b.resolve_field_threshold("field", -1)

    def test_dynamic_resolution_flow_via_registry(self):
        """端到端语义（桶层）：count 字段到达 → 解码 → resolve → 攒够触发。

        模拟 controller._resolve_dynamic_count 的核心流程，但只用桶 API，
        不拉起完整 harness。验证：vit_count=2 解析后，攒够 2 帧 emb 才满足。
        """
        from omni_flow.control_flow.runtime.controller import _default_count_decode

        class _DynView(_RegistryStaticView):
            def required_inputs(self, owner, group):
                return frozenset({"s_emb", "s_count"})
            def critical_slots(self, owner, group):
                return frozenset()
            def has_bucket(self, owner, group):
                return True
            def slot_dynamic_count(self, owner, group):
                return {"s_emb": "vit_count"}

        reg = BucketRegistry(gc_rid="gc1", view=_DynView())
        fired = []
        reg.on_fire = lambda b: fired.append(b)
        bid = _bid()

        # count 字段先到（vit_count=2）
        reg.on_arrived(bid, "s_count", FramePayload(data={"vit_count": 2}))
        b = reg.get_bucket(bid)
        # 模拟 controller：解码 count 写阈值
        b.resolve_count_threshold("s_emb", _default_count_decode("vit_count", 2))
        # s_count 这条 slot 也得满足——给它一个 0 阈值（count 字段本身不卡门）
        b.slot_count_thresholds["s_count"] = 0
        reg._maybe_fire(b)
        self.assertEqual(len(fired), 0)  # emb 一帧没到

        # 第 1 帧 emb：1 < 2 → 不 fire
        reg.on_arrived(bid, "s_emb", FramePayload(data={"emb": "e1"}))
        self.assertEqual(len(fired), 0)
        # 第 2 帧 emb：达到 2 → fire
        reg.on_arrived(bid, "s_emb", FramePayload(data={"emb": "e2"}))
        self.assertEqual(len(fired), 1)


# ============================================================================
# BucketRegistry：lazy 创建 / tombstone / 关键 slot DEAD / OR group 独立
# ============================================================================

class TestBucketRegistry(unittest.TestCase):

    def _make_registry(self, spec=None):
        spec = spec or {
            ("merge", "input_0"): ({"sA", "sB"}, {"sA", "sB"}),
        }
        return BucketRegistry(gc_rid="gc1", view=FakeView(spec))

    def test_lazy_create_on_first_signal(self):
        reg = self._make_registry()
        bid = _bid()
        self.assertEqual(reg.in_flight_count(), 0)
        reg.on_arrived(bid, "sA", FramePayload(data={"x": 1}))
        self.assertEqual(reg.in_flight_count(), 1)
        b = reg.get_bucket(bid)
        self.assertIsNotNone(b)
        self.assertEqual(b.required_inputs, frozenset({"sA", "sB"}))

    def test_unknown_slot_logged_not_recorded(self):
        reg = self._make_registry()
        bid = _bid()
        reg.on_arrived(bid, "sZ_unknown", FramePayload())
        b = reg.get_bucket(bid)
        # 桶被 lazy 创建（因为它是 has_bucket=True 节点），但 sZ 不在 required，
        # 所以不进 received_inputs
        self.assertNotIn("sZ_unknown", b.received_inputs)

    def test_arrived_then_eos_fires(self):
        """累积语义：未设置 implies_eos 的 ARRIVED 等待独立 SLOT_EOS。"""
        reg = self._make_registry()
        fired = []
        reg.on_fire = lambda b: fired.append(b)
        bid = _bid()
        reg.on_arrived(bid, "sA", FramePayload(data={"x": 1}))
        reg.on_arrived(bid, "sB", FramePayload(data={"y": 2}))
        # 还没 SLOT_EOS → 不 fire
        self.assertEqual(len(fired), 0)
        reg.on_slot_eos(bid, "sA")
        reg.on_slot_eos(bid, "sB")
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0].state, BucketState.FIRING)

    def test_arrived_implies_eos_atomically_fires(self):
        """新协议：每个非累积 slot 一帧 ARRIVED 即原子提交数据与 EOS。"""
        reg = self._make_registry()
        fired = []
        reg.on_fire = lambda b: fired.append(b)
        bid = _bid()
        reg.on_arrived(
            bid, "sA", FramePayload(data={"x": 1}), implies_eos=True,
        )
        self.assertEqual(len(fired), 0)
        reg.on_arrived(
            bid, "sB", FramePayload(data={"y": 2}), implies_eos=True,
        )
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0].slot_eos, {"sA", "sB"})
        self.assertEqual(fired[0].received_inputs["sA"][0].data, {"x": 1})
        self.assertEqual(fired[0].received_inputs["sB"][0].data, {"y": 2})

    def test_critical_unreachable_marks_dead_and_callback(self):
        spec = {("merge", "input_0"): ({"sA", "sB"}, {"sA"})}  # sA 关键
        reg = BucketRegistry("gc1", FakeView(spec))
        dead_log = []
        reg.on_dead = lambda b, r: dead_log.append((b.bucket_id, r))
        bid = _bid()
        reg.on_unreachable(bid, "sA", UnreachableReason.ERROR, error_payload={"e": "boom"})
        self.assertEqual(len(dead_log), 1)
        self.assertEqual(dead_log[0][1], UnreachableReason.ERROR)
        # tombstone 应该已经写入
        self.assertTrue(reg.is_tombstoned(bid))
        self.assertIsNone(reg.get_bucket(bid))

    def test_non_critical_unreachable_keeps_alive(self):
        spec = {("merge", "input_0"): ({"sA", "sB"}, {"sA"})}
        reg = BucketRegistry("gc1", FakeView(spec))
        fired = []
        reg.on_fire = lambda b: fired.append(b)
        bid = _bid()
        reg.on_unreachable(bid, "sB", UnreachableReason.EMPTY)
        # sA 来齐
        reg.on_arrived(bid, "sA", FramePayload())
        reg.on_slot_eos(bid, "sA")
        self.assertEqual(len(fired), 1)

    def test_empty_propagation_becomes_dead_propagate(self):
        """关键 slot reason=EMPTY → 向下游传 DEAD_PROPAGATE。"""
        spec = {("merge", "input_0"): ({"sA"}, {"sA"})}
        reg = BucketRegistry("gc1", FakeView(spec))
        dead_log = []
        reg.on_dead = lambda b, r: dead_log.append(r)
        reg.on_unreachable(_bid(), "sA", UnreachableReason.EMPTY)
        self.assertEqual(dead_log, [UnreachableReason.DEAD_PROPAGATE])

    def test_error_propagation_keeps_error_reason(self):
        spec = {("merge", "input_0"): ({"sA"}, {"sA"})}
        reg = BucketRegistry("gc1", FakeView(spec))
        dead_log = []
        reg.on_dead = lambda b, r: dead_log.append(r)
        reg.on_unreachable(_bid(), "sA", UnreachableReason.ERROR, error_payload={"e": "x"})
        self.assertEqual(dead_log, [UnreachableReason.ERROR])

    def test_tombstone_late_arrived_silently_dropped(self):
        reg = self._make_registry()
        bid = _bid()
        # 先让桶完成
        reg.on_arrived(bid, "sA", FramePayload())
        reg.on_arrived(bid, "sB", FramePayload())
        reg.on_slot_eos(bid, "sA")
        reg.on_slot_eos(bid, "sB")
        reg.mark_done(bid)
        self.assertTrue(reg.is_tombstoned(bid))
        # 迟到 ARRIVED 不应重建桶
        reg.on_arrived(bid, "sA", FramePayload())
        self.assertIsNone(reg.get_bucket(bid))
        self.assertEqual(reg.in_flight_count(), 0)

    def test_late_unreachable_on_filled_slot_silently_dropped(self):
        reg = self._make_registry()
        bid = _bid()
        reg.on_arrived(bid, "sA", FramePayload(data={"x": 1}))
        # 同 slot 后到 UNREACHABLE 应静默丢弃
        reg.on_unreachable(bid, "sA", UnreachableReason.EMPTY)
        b = reg.get_bucket(bid)
        self.assertNotIn("sA", b.unreachable_inputs)
        self.assertEqual(len(b.received_inputs["sA"]), 1)

    def test_multi_yield_with_one_unreachable_frame(self):
        """pre-sink 多帧 yield 落同 slot，其中一帧 UNREACHABLE：

        slot 已有数据 → 后到的 UNREACHABLE 被静默丢弃，slot 不被标 unreachable，
        桶照常 fire，已到的多帧全部保留（不会因一帧不可达扔掉整个桶/slot）。
        """
        reg = self._make_registry()
        fired = []
        reg.on_fire = lambda b: fired.append(b)
        bid = _bid()
        # sA 多帧 yield：前 2 帧到了数据
        reg.on_arrived(bid, "sA", FramePayload(data={"x": 1}, producer_yield_idx=0))
        reg.on_arrived(bid, "sA", FramePayload(data={"x": 2}, producer_yield_idx=1))
        # 第 3 帧不可达（empty）—— slot 已有数据 → 应静默丢弃
        reg.on_unreachable(bid, "sA", UnreachableReason.EMPTY)
        b = reg.get_bucket(bid)
        self.assertNotIn("sA", b.unreachable_inputs)
        self.assertEqual(len(b.received_inputs["sA"]), 2)
        # sB 正常到齐
        reg.on_arrived(bid, "sB", FramePayload(data={"y": 9}))
        # 一帧不可达不阻塞 fire
        reg.on_slot_eos(bid, "sA")
        reg.on_slot_eos(bid, "sB")
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0].state, BucketState.FIRING)
        # 已到的两帧按 producer_yield_idx 保序，未受不可达帧影响
        collected = fired[0].collect_payloads_sorted()
        self.assertEqual([p.data["x"] for p in collected["sA"]], [1, 2])

    def test_unreachable_then_arrived_revokes_unreachable(self):
        """先到 UNREACHABLE 再到该 slot 的数据：撤销 unreachable，按数据处理。

        用非关键 slot——关键 slot 的 UNREACHABLE 会立即让桶 DEAD/tombstone，
        没有"后到数据撤销"的机会；撤销路径只对仍存活的非关键 slot 成立。
        """
        spec = {("merge", "input_0"): ({"sA", "sB"}, {"sA"})}  # sB 非关键
        reg = BucketRegistry("gc1", FakeView(spec))
        bid = _bid()
        reg.on_unreachable(bid, "sB", UnreachableReason.EMPTY)
        b = reg.get_bucket(bid)
        self.assertIn("sB", b.unreachable_inputs)
        # 同 slot 后到数据 → 撤销 unreachable 标记
        reg.on_arrived(bid, "sB", FramePayload(data={"y": 1}))
        self.assertNotIn("sB", b.unreachable_inputs)
        self.assertEqual(len(b.received_inputs["sB"]), 1)

    def test_presink_pending_then_full_last_frame_fires(self):
        """前置残帧由 controller 本地 pending，不触达桶；末帧 ARRIVED 后正常 fire。"""
        # presink slot=sP（关键，独占 f1+f2）；direct slot=sD
        spec = {("sink", "in_0"): ({"sP", "sD"}, {"sP"})}
        reg = BucketRegistry("gc1", FakeView(spec))
        dead_log = []
        fired = []
        reg.on_dead = lambda b, r: dead_log.append(r)
        reg.on_fire = lambda b: fired.append(b)
        bid = _bid(owner="sink", group="in_0")

        # direct 边先到一帧建桶（菱形：direct 与 pre-sink 同 activation_id 同桶）
        reg.on_arrived(bid, "sD", FramePayload(data={"d": 9}))
        reg.on_slot_eos(bid, "sD")
        # 前置残帧只在发送端 pending，桶没有入站信号，仍保持等待。
        b = reg.get_bucket(bid)
        self.assertIsNotNone(b)
        self.assertEqual(dead_log, [])
        self.assertEqual(len(fired), 0)
        self.assertNotIn("sP", b.unreachable_inputs)
        self.assertNotIn("sP", b.received_inputs)

        # pre-sink 最后一帧带齐 {f1,f2} 的 ARRIVED + SLOT_EOS → slot 满足
        reg.on_arrived(bid, "sP", FramePayload(data={"f1": 1, "f2": 2}, producer_yield_idx=2))
        reg.on_slot_eos(bid, "sP")

        # 桶正常 fire，只保留带齐字段的最后一帧
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0].state, BucketState.FIRING)
        collected = fired[0].collect_payloads_sorted()
        self.assertEqual([p.data for p in collected["sP"]], [{"f1": 1, "f2": 2}])

    def test_presink_pending_critical_never_completes_dead(self):
        """关键 slot 全程 pending 时桶无入站；耗尽补 UNREACHABLE 后正确 DEAD。"""
        spec = {("sink", "in_0"): ({"sP", "sD"}, {"sP"})}
        reg = BucketRegistry("gc1", FakeView(spec))
        dead_log = []
        reg.on_dead = lambda b, r: dead_log.append(r)
        bid = _bid(owner="sink", group="in_0")

        # pending 仅存在于发送端，因此尚未收到最终结论的桶不会被创建。
        self.assertIsNone(reg.get_bucket(bid))
        self.assertEqual(dead_log, [])

        # generator 耗尽 → 上游对未命中边补发真正的 UNREACHABLE(empty)
        reg.on_unreachable(bid, "sP", UnreachableReason.EMPTY)
        # 关键 slot 空 + 真结束 → 桶 DEAD（不死等）
        self.assertEqual(dead_log, [UnreachableReason.DEAD_PROPAGATE])
        self.assertTrue(reg.is_tombstoned(bid))

    def test_presink_pending_non_critical_last_frame_fires(self):
        """非关键 pre-sink slot 前置 pending 不触达桶，末帧 ARRIVED 后正常 fire。"""
        spec = {("sink", "in_0"): ({"sP", "sD"}, {"sD"})}  # sP 非关键
        reg = BucketRegistry("gc1", FakeView(spec))
        fired = []
        reg.on_fire = lambda b: fired.append(b)
        bid = _bid(owner="sink", group="in_0")

        # 前置残缺帧只在发送端 pending；direct 帧先创建桶。
        reg.on_arrived(bid, "sD", FramePayload(data={"d": 9}))
        reg.on_slot_eos(bid, "sD")
        b = reg.get_bucket(bid)
        self.assertIsNotNone(b)
        self.assertNotIn("sP", b.unreachable_inputs)

        # 最后一帧带齐字段 → 落数据 → fire
        reg.on_arrived(bid, "sP", FramePayload(data={"f1": 1, "f2": 2}, producer_yield_idx=2))
        reg.on_slot_eos(bid, "sP")
        self.assertEqual(len(fired), 1)
        collected = fired[0].collect_payloads_sorted()
        self.assertEqual(collected["sP"][0].data, {"f1": 1, "f2": 2})

    def test_same_slot_multi_yield_accumulation(self):
        """中间 multi-yield pre-sink 多次填同一 slot：累积进 received_inputs[slot]。"""
        spec = {("merge", "input_0"): ({"sA", "sB"}, {"sA", "sB"})}
        reg = BucketRegistry("gc1", FakeView(spec))
        bid = _bid()
        for k in range(3):
            reg.on_arrived(bid, "sA", FramePayload(data={"k": k}, producer_yield_idx=k))
        b = reg.get_bucket(bid)
        self.assertEqual(len(b.received_inputs["sA"]), 3)
        self.assertEqual([p.data["k"] for p in b.received_inputs["sA"]], [0, 1, 2])


# ============================================================================
# abc-merge：字段粒度 fire/判死闸门（activate_by_count 跨-OR-group AND）
# ============================================================================

class TestAbcMergeFieldGate(unittest.TestCase):
    """同一 src 喂多个 OR-group 时，fire 必须按**字段粒度** AND，不被 src 粒度吞掉。

    复刻 ``graph_generate.py`` 的 ``diffusion.generate_image``：上游 parse_request
    同时喂 group0(``full_text_ids``) 与 group4(``diffusion_params``)——两条 slot 同
    src 不同 group。老 src 粒度判据：parse_request 因 group0 满足即判 satisfied，
    会在 diffusion_params 到达前提前 fire。字段粒度则必须等两字段都到。
    """

    def _make(self, thresholds, slot_fields, slot_src):
        return Bucket(
            bucket_id=_bid(group="__abc__", aid="__abc__"),
            required_inputs=frozenset(slot_fields.keys()),
            slot_to_src=dict(slot_src),
            slot_required_fields={s: frozenset(fs) for s, fs in slot_fields.items()},
            slot_count_thresholds={
                s: thresholds[next(iter(fs))]
                for s, fs in slot_fields.items()
                if next(iter(fs)) in thresholds
            },
            is_abc_merge=True,
            field_count_thresholds=dict(thresholds),
        )

    def _gen_image_like(self):
        # s_ids/s_dp 同 src "parse"；s_emb 另一 src "emb"。
        return self._make(
            thresholds={"ids": 1, "emb": 1, "dp": 1},
            slot_fields={"s_ids": {"ids"}, "s_emb": {"emb"}, "s_dp": {"dp"}},
            slot_src={"s_ids": "parse", "s_emb": "emb", "s_dp": "parse"},
        )

    def test_same_src_second_group_still_required(self):
        """parse 经 s_ids 满足后，同 src 的 s_dp(diffusion_params) 仍必须等到才 fire。"""
        b = self._gen_image_like()
        b.received_inputs["s_ids"] = [FramePayload(data={"ids": 1})]
        b.received_inputs["s_emb"] = [FramePayload(data={"emb": 1})]
        # ids + emb 到齐，但 dp（同 parse src）未到 → 不许 fire
        self.assertFalse(b.can_fire())
        # dp 到达后才 fire
        b.received_inputs["s_dp"] = [FramePayload(data={"dp": 1})]
        self.assertTrue(b.can_fire())

    def test_optional_field_absent_does_not_block(self):
        """阈值 0 的字段缺席不卡门。"""
        b = self._make(
            thresholds={"ids": 1, "img": 0},
            slot_fields={"s_ids": {"ids"}, "s_img": {"img"}},
            slot_src={"s_ids": "parse", "s_img": "vae"},
        )
        b.received_inputs["s_ids"] = [FramePayload(data={"ids": 1})]
        self.assertTrue(b.can_fire())  # img 阈值 0、缺席不阻塞

    def test_optional_field_unreachable_does_not_kill(self):
        """阈值 0 字段 UNREACHABLE 不应判死（t2i 无 cond image 时 image_embeds）。"""
        spec_b = self._make(
            thresholds={"ids": 1, "img": 0},
            slot_fields={"s_ids": {"ids"}, "s_img": {"img"}},
            slot_src={"s_ids": "parse", "s_img": "vae"},
        )
        # 直接驱动 _field_status：img 阈值 0 → satisfied（不 pending/unreachable）
        spec_b.unreachable_inputs.add("s_img")
        fs = spec_b._field_status()
        self.assertEqual(fs["img"], "satisfied")
        self.assertNotEqual(fs.get("ids"), "satisfied")  # ids 还没到

    def test_required_field_unreachable_is_unreachable(self):
        """required 字段唯一 provider 不可达 → 该字段 unreachable（on_unreachable 据此判死）。"""
        b = self._gen_image_like()
        b.unreachable_inputs.add("s_dp")
        fs = b._field_status()
        self.assertEqual(fs["dp"], "unreachable")

    def test_dynamic_threshold_unresolved_blocks(self):
        """动态阈值未解析（field_dynamic_count 里、还没 resolve）→ 字段 pending，不 fire。"""
        b = Bucket(
            bucket_id=_bid(group="__abc__", aid="__abc__"),
            required_inputs=frozenset({"s_ids", "s_img"}),
            slot_to_src={"s_ids": "parse", "s_img": "vae"},
            slot_required_fields={"s_ids": frozenset({"ids"}), "s_img": frozenset({"img"})},
            slot_count_thresholds={"s_ids": 1},
            is_abc_merge=True,
            field_count_thresholds={"ids": 1},
            field_dynamic_count={"img": "img_count"},
        )
        b.received_inputs["s_ids"] = [FramePayload(data={"ids": 1})]
        b.received_inputs["s_img"] = [FramePayload(data={"img": 1})]
        # img 阈值未解析 → pending → 不 fire
        self.assertFalse(b.can_fire())
        # 解析为 1 → 需要 1 个 img（已到）→ fire
        b.resolve_field_threshold("img", 1)
        self.assertTrue(b.can_fire())

    def test_dynamic_threshold_resolved_zero_optional(self):
        """动态阈值解析为 0（t2i 无图）→ 该字段可选、不卡门。"""
        b = Bucket(
            bucket_id=_bid(group="__abc__", aid="__abc__"),
            required_inputs=frozenset({"s_ids", "s_img"}),
            slot_to_src={"s_ids": "parse", "s_img": "vae"},
            slot_required_fields={"s_ids": frozenset({"ids"}), "s_img": frozenset({"img"})},
            slot_count_thresholds={"s_ids": 1},
            is_abc_merge=True,
            field_count_thresholds={"ids": 1},
            field_dynamic_count={"img": "img_count"},
        )
        b.received_inputs["s_ids"] = [FramePayload(data={"ids": 1})]
        b.resolve_field_threshold("img", 0)
        self.assertTrue(b.can_fire())  # img 解析为 0 → 缺席不阻塞


# ============================================================================
# abc-merge 软不可达不杀桶（回归 bcd5bc1：auto_dit 生图卡死）
# ============================================================================

class TestAbcMergeSoftUnreachableSurvives(unittest.TestCase):
    """bcd5bc1 修复的 auto_dit 卡死：abc-merge 桶里一个 required 字段有多个候选
    slot（同字段多上游激活）。某个激活补发**软** UNREACHABLE（EMPTY / DEAD_PROPAGATE）
    时该字段尚未全不可达 → 不能判死整桶；晚到的另一激活数据帧仍能填上 → 桶正常激活。

    复刻 ``diffusion.generate_image``：``prefill_prefix_len`` 来自 llm.generate，
    被 prefix_matching fan-out 调多次。only_prefill 激活 suppress、不产该字段 → 向
    diffusion 发软 UNREACHABLE；若据此杀桶，晚 ~42s 才到的 decode 帧（带真数据）会
    因 tombstone 被静默丢弃 → generate_image 永不激活（CoT 出文但不生图）。
    """

    def _make_registry(self):
        # ppl 字段两条候选 slot（同字段、不同上游激活）：s_ppl_a / s_ppl_b；
        # ids 字段一条 slot。三条都 required（阈值 1）。
        view = FakeAbcView(
            owner="generate_image",
            group="__abc__",
            slot_src={"s_ppl_a": "gen", "s_ppl_b": "gen", "s_ids": "parse"},
            slot_fields={"s_ppl_a": {"ppl"}, "s_ppl_b": {"ppl"}, "s_ids": {"ids"}},
            field_thresholds={"ppl": 1, "ids": 1},
        )
        return BucketRegistry("gc1", view)

    def _bid_abc(self):
        return _bid(owner="generate_image", group="__abc__", aid="__abc__")

    def test_soft_unreachable_on_one_slot_does_not_kill_bucket(self):
        """ppl 的一条候选 slot 软不可达（EMPTY），另一条仍可填 → 桶不死。"""
        reg = self._make_registry()
        dead_log = []
        reg.on_dead = lambda b, r: dead_log.append(r)
        bid = self._bid_abc()
        # only_prefill 激活补发软 UNREACHABLE（EMPTY）到 s_ppl_a
        reg.on_unreachable(bid, "s_ppl_a", UnreachableReason.EMPTY)
        # ppl 字段还有 s_ppl_b 候选未表态 → 不该判死
        self.assertEqual(dead_log, [], msg="软不可达不应杀 abc-merge 桶")
        self.assertFalse(reg.is_tombstoned(bid))
        self.assertIsNotNone(reg.get_bucket(bid))

    def test_late_decode_frame_still_fires_after_soft_unreachable(self):
        """软不可达后，晚到的 decode 帧填上 ppl + ids → 桶正常 fire（不被 tombstone 吞）。"""
        reg = self._make_registry()
        fired = []
        dead_log = []
        reg.on_fire = lambda b: fired.append(b)
        reg.on_dead = lambda b, r: dead_log.append(r)
        bid = self._bid_abc()
        # 1) only_prefill 激活先到，软 UNREACHABLE s_ppl_a
        reg.on_unreachable(bid, "s_ppl_a", UnreachableReason.EMPTY)
        self.assertEqual(fired, [])
        # 2) ids 先到
        reg.on_arrived(bid, "s_ids", FramePayload(data={"ids": 1}))
        self.assertEqual(fired, [], msg="ppl 未到，不该 fire")
        # 3) 晚到的 decode 帧带着真 prefill_prefix_len → 填 s_ppl_b
        reg.on_arrived(bid, "s_ppl_b", FramePayload(data={"ppl": 7}))
        # ppl + ids 两字段齐 → fire；且全程未判死
        self.assertEqual(dead_log, [])
        self.assertEqual(len(fired), 1, msg="晚到 decode 帧应让 generate_image 激活")
        self.assertEqual(fired[0].state, BucketState.FIRING)

    def test_all_candidate_slots_soft_unreachable_does_not_kill(self):
        """required 字段的所有候选 slot 都收到**软**不可达（EMPTY）→ 仍不判死。

        软不可达语义="该激活没带这些字段"，不代表字段彻底没了——晚到的另一激活数据
        帧仍可走 on_arrived 自愈。故软不可达一律不杀桶（修复单候选字段卡死）。
        """
        reg = self._make_registry()
        dead_log = []
        reg.on_dead = lambda b, r: dead_log.append(r)
        bid = self._bid_abc()
        reg.on_unreachable(bid, "s_ppl_a", UnreachableReason.EMPTY)
        reg.on_unreachable(bid, "s_ppl_b", UnreachableReason.EMPTY)
        self.assertEqual(dead_log, [], msg="软不可达不杀 abc-merge 桶")
        self.assertFalse(reg.is_tombstoned(bid))

    def test_hard_unreachable_all_candidates_kills_bucket(self):
        """对照：required 字段的所有候选 slot 都**硬**不可达（CANCEL）→ 真出错 → 判死。

        硬不可达（ERROR/CANCEL）语义是真失败/被取消，字段粒度兜底：再也凑不齐 → DEAD。
        """
        reg = self._make_registry()
        dead_log = []
        reg.on_dead = lambda b, r: dead_log.append(r)
        bid = self._bid_abc()
        reg.on_unreachable(bid, "s_ppl_a", UnreachableReason.CANCEL)
        self.assertEqual(dead_log, [])  # 还有 s_ppl_b
        reg.on_unreachable(bid, "s_ppl_b", UnreachableReason.CANCEL)
        self.assertEqual(len(dead_log), 1, msg="ppl 全候选硬不可达应判死")
        self.assertEqual(dead_log[0], UnreachableReason.CANCEL)
        self.assertTrue(reg.is_tombstoned(bid))


class TestAbcMergeRealAutoDitTopology(unittest.TestCase):
    """按真实 auto_dit 拓扑复刻旧 bcd5bc1 注释描述的卡死序列，验证新代码防得住。

    实测真实图（graph_auto_dit.py）``diffusion.generate_image`` 的 ``prefill_prefix_len``
    字段来自 ``llm.generate`` 的 **3 个 OR-group**（recompute/prefill/decode），即同字段
    天然有 3 条候选 slot（同 src ``llm.generate``）。旧注释当年的 ``input_0/via/generate``
    是单 slot 写法，现已演进为多 OR-group。

    旧 bug 序列：recompute / only_prefill 两个激活耗尽时各补发软 UNREACHABLE，decode
    激活晚 ~42s 才带真数据到。新代码按**字段粒度**判死：ppl 还有第三条候选未表态 → 不
    杀桶 → 晚到的 decode 帧仍能填上 → generate_image 正常激活。
    """

    OWNER, GRP = "gen_image", "__abc__"

    def _make_registry(self):
        view = FakeAbcView(
            owner=self.OWNER, group=self.GRP,
            # ppl 三条候选 slot 同 src llm.generate（对应 generate 三 OR-group）；
            # ids 一条来自 parse。全部 required（阈值 1）。
            slot_src={
                "ppl@g0": "llm.generate", "ppl@g1": "llm.generate",
                "ppl@g2": "llm.generate", "ids@parse": "parse",
            },
            slot_fields={
                "ppl@g0": {"ppl"}, "ppl@g1": {"ppl"},
                "ppl@g2": {"ppl"}, "ids@parse": {"ids"},
            },
            field_thresholds={"ppl": 1, "ids": 1},
            critical=("ppl@g0", "ppl@g1", "ppl@g2", "ids@parse"),
        )
        return BucketRegistry("gc1", view)

    def _bid(self):
        return _bid(owner=self.OWNER, group=self.GRP, aid="__abc__")

    def test_two_soft_unreachable_then_late_decode_fires(self):
        reg = self._make_registry()
        fired, dead = [], []
        reg.on_fire = lambda b: fired.append(b)
        reg.on_dead = lambda b, r: dead.append(r)
        bid = self._bid()
        # 1) recompute 激活耗尽 → 软 UNREACHABLE
        reg.on_unreachable(bid, "ppl@g0", UnreachableReason.EMPTY)
        # 2) only_prefill 激活 suppress、不产 ppl → 软 UNREACHABLE
        reg.on_unreachable(bid, "ppl@g1", UnreachableReason.EMPTY)
        self.assertEqual(dead, [], msg="ppl 还有第三条候选，两条软不可达不该杀桶")
        self.assertFalse(reg.is_tombstoned(bid))
        # 3) ids 先到
        reg.on_arrived(bid, "ids@parse", FramePayload(data={"ids": 1}))
        self.assertEqual(fired, [], msg="ppl 真数据未到，不该 fire")
        # 4) 晚 ~42s 的 decode 帧带真 prefill_prefix_len → ppl@g2
        reg.on_arrived(bid, "ppl@g2", FramePayload(data={"ppl": 7}))
        self.assertEqual(dead, [], msg="全程不应判死")
        self.assertEqual(len(fired), 1, msg="generate_image 应正常激活（旧 bug 被防住）")
        self.assertEqual(fired[0].state, BucketState.FIRING)


class TestAbcMergeSingleSlotSoftUnreachableFix(unittest.TestCase):
    """修复验证：某 required 字段**只有一条** critical slot（旧注释字面拓扑）时，

    该唯一 slot 收到**软** UNREACHABLE（EMPTY/DEAD_PROPAGATE）不再判死——软不可达只
    记录、不杀桶，晚到的真数据走 on_arrived 自愈撤销 unreachable → 桶正常 fire。

    这修掉了旧注释字面描述的 auto_dit 卡死：prefill_prefix_len 单 critical slot 时，
    only_prefill 激活补发软 UNREACHABLE 会立刻 tombstone 桶、丢弃晚到 decode 帧。修复
    后不依赖"字段恰好多候选 slot",任意单/多候选拓扑都防得住。
    """

    OWNER, GRP = "gen_image", "__abc__"

    def _make_reg(self):
        view = FakeAbcView(
            owner=self.OWNER, group=self.GRP,
            slot_src={"s_ppl": "llm.generate"},
            slot_fields={"s_ppl": {"ppl"}},
            field_thresholds={"ppl": 1},
            critical=("s_ppl",),
        )
        return BucketRegistry("gc1", view)

    def _bid(self):
        return _bid(owner=self.OWNER, group=self.GRP, aid="__abc__")

    def test_single_slot_soft_unreachable_then_late_data_fires(self):
        reg = self._make_reg()
        fired, dead = [], []
        reg.on_fire = lambda b: fired.append(b)
        reg.on_dead = lambda b, r: dead.append(r)
        bid = self._bid()
        # 唯一 slot 收到软 UNREACHABLE → 不判死、不 tombstone（修复前会立刻 _mark_dead）
        reg.on_unreachable(bid, "s_ppl", UnreachableReason.EMPTY)
        self.assertEqual(dead, [], msg="单 slot 软不可达不应判死")
        self.assertFalse(reg.is_tombstoned(bid))
        self.assertEqual(fired, [])
        # 晚到的 decode 帧带真数据 → on_arrived 撤销 unreachable → fire
        reg.on_arrived(bid, "s_ppl", FramePayload(data={"ppl": 7}))
        self.assertEqual(dead, [])
        self.assertEqual(len(fired), 1, msg="晚到数据应救活桶（旧 bug 已修）")
        self.assertEqual(fired[0].state, BucketState.FIRING)

    def test_single_slot_hard_unreachable_still_kills(self):
        """对照：单 slot 收到**硬** UNREACHABLE（CANCEL）仍判死——真出错要杀桶。"""
        reg = self._make_reg()
        dead = []
        reg.on_dead = lambda b, r: dead.append(r)
        bid = self._bid()
        reg.on_unreachable(bid, "s_ppl", UnreachableReason.CANCEL)
        self.assertEqual(dead, [UnreachableReason.CANCEL], msg="硬不可达应判死")
        self.assertTrue(reg.is_tombstoned(bid))

    def test_single_slot_soft_unreachable_does_not_drop_late_data(self):
        view = FakeAbcView(
            owner=self.OWNER, group=self.GRP,
            slot_src={"s_ppl": "llm.generate"},
            slot_fields={"s_ppl": {"ppl"}},
            field_thresholds={"ppl": 1},
            critical=("s_ppl",),
        )
        reg = BucketRegistry("gc1", view)
        fired, dead = [], []
        reg.on_fire = lambda b: fired.append(b)
        reg.on_dead = lambda b, r: dead.append(r)
        bid = _bid(owner=self.OWNER, group=self.GRP, aid="__abc__")
        # 软 UNREACHABLE 后桶仍存活，晚到数据不被 tombstone 丢弃
        reg.on_unreachable(bid, "s_ppl", UnreachableReason.EMPTY)
        self.assertEqual(dead, [], msg="软不可达不判死，桶存活")
        self.assertFalse(reg.is_tombstoned(bid))
        # 晚到的真数据被正常接收 → 桶 fire（旧 bug 已修）
        reg.on_arrived(bid, "s_ppl", FramePayload(data={"ppl": 7}))
        self.assertEqual(len(fired), 1, msg="软不可达后晚到数据应救活桶")


if __name__ == "__main__":
    unittest.main()
