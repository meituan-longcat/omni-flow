"""
test_layerwise_publish.py —— RequestCache 分层（按层）KV 发布桥接的单元测试
==========================================================================

覆盖 RequestCache 里把「某层 KV 写完」桥接到 data_flow 分片发布的逻辑，全部用
``object.__new__(RequestCache)`` 绕过会真起 sglang 依赖的 ``__init__``，注入最小
桩，做确定性断言。不需要 GPU / 真 Engine / Redis。

覆盖点：
  * register_kv_sub_names / register_kv_layer_ids 去重累积；
  * 后台 _kv_publish_worker 按本 shard 各层逐层调用 publish_kv_layer；
  * _maybe_enqueue_prefill_kv_publish 的 rid 幂等去重；
  * CP 轮询过滤（page_id % cp_size == cp_rank）只发本 rank 的 page；
  * publish_kv_layer 缺 sub_names 时报错、缓存命中时正确拼 sub_names_list。
"""

import threading
import time
import unittest

from omni_flow.compute_flow.llm.request_cache import RequestCache


class _FakeParamsManager:
    """记录 publish_global_params(_partial) 调用，供断言。"""

    def __init__(self):
        self.calls = []       # partial: [(name, sid, rid, page_ids, slots, sub_names_list, prefix, end, slice_names_list)]
        self.full_calls = []  # full:    [(name, sid, rid, page_ids, slots, prefix, end)]

    def publish_global_params_partial(self, name, session_id, req_id,
                                      page_ids, slots, sub_names_list,
                                      prefix_len, end_len, slice_names_list=None):
        self.calls.append((name, session_id, req_id, tuple(page_ids),
                           tuple(slots), sub_names_list, prefix_len, end_len,
                           slice_names_list))

    def publish_global_params(self, name, session_id, req_id,
                              page_ids, slots, prefix_len, end_len):
        self.full_calls.append((name, session_id, req_id, tuple(page_ids),
                                tuple(slots), prefix_len, end_len))


def _make_rc(cp_size=1, cp_rank=0, page_size=4):
    """造一个绕过 __init__ 的 RequestCache，注入最小桩。"""
    rc = object.__new__(RequestCache)
    rc.enable_request_cache = 2
    rc.page_size = page_size
    rc.attn_cp_size = cp_size
    rc.attn_cp_rank = cp_rank
    rc.params_manager = _FakeParamsManager()
    return rc


class TestRegisterCaches(unittest.TestCase):

    def test_sub_names_dedup_accumulate(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])  # 重复
        rc.register_kv_sub_names("k_scale_buffer")           # 追加单个
        self.assertEqual(rc.get_kv_sub_names(),
                         ["k_buffer", "v_buffer", "k_scale_buffer"])

    def test_layer_ids_dedup_accumulate(self):
        rc = _make_rc()
        rc.register_kv_layer_ids([0, 1])
        rc.register_kv_layer_ids([1, 2])  # 1 重复
        rc.register_kv_layer_ids(3)       # 追加单个
        self.assertEqual(rc.get_kv_layer_ids(), [0, 1, 2, 3])

    def test_empty_caches_return_none(self):
        rc = _make_rc()
        self.assertIsNone(rc.get_kv_sub_names())
        self.assertIsNone(rc.get_kv_layer_ids())


class TestPublishKvLayer(unittest.TestCase):

    def test_uses_cached_sub_names(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.publish_kv_layer("s", "r", [10], [100], layer_id=3,
                            prefix_len=0, end_len=4)
        self.assertEqual(len(rc.params_manager.calls), 1)
        snl = rc.params_manager.calls[0][5]
        self.assertEqual(snl, [["k_buffer", "v_buffer"], ["3"]])

    def test_explicit_sub_names_override(self):
        rc = _make_rc()
        rc.publish_kv_layer("s", "r", [10], [100], layer_id=0,
                            prefix_len=0, end_len=4, sub_names=["kv_buffer"])
        snl = rc.params_manager.calls[0][5]
        self.assertEqual(snl, [["kv_buffer"], ["0"]])

    def test_missing_sub_names_raises(self):
        rc = _make_rc()
        with self.assertRaises(ValueError):
            rc.publish_kv_layer("s", "r", [10], [100], layer_id=0,
                                prefix_len=0, end_len=4)

    def test_disabled_is_noop(self):
        rc = _make_rc()
        rc.enable_request_cache = 0
        rc.publish_kv_layer("s", "r", [10], [100], layer_id=0,
                            prefix_len=0, end_len=4, sub_names=["kv_buffer"])
        self.assertEqual(rc.params_manager.calls, [])


class TestPrefillEnqueueWorker(unittest.TestCase):
    """_maybe_enqueue_prefill_kv_publish → 后台 worker 发布，端到端。

    默认 chunk 模式（layer_gen=None）：worker 对每个 chunk 做**一次整量**
    publish_global_params（记入 full_calls），**不**逐层 partial。
    """

    def setUp(self):
        # 分层发布默认关闭（feature gate）；测试显式开启。chunk 模式为默认。
        import os
        self._prev = os.environ.get("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH")
        self._prev_mode = os.environ.get("OMNI_FLOW_KV_PUBLISH_MODE")
        os.environ["OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH"] = "1"
        os.environ.pop("OMNI_FLOW_KV_PUBLISH_MODE", None)  # 默认 chunk

    def tearDown(self):
        import os
        for k, v in (("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH", self._prev),
                     ("OMNI_FLOW_KV_PUBLISH_MODE", self._prev_mode)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _drain(self, rc, expect, timeout=3.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if len(rc.params_manager.calls) >= expect:
                break
            time.sleep(0.02)
        rc.stop_kv_publish_worker()

    def test_fan_out_all_layers(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_layer_ids([0, 1, 2])
        # prefill_len=10, page_size=4 → 3 pages
        rc._maybe_enqueue_prefill_kv_publish(
            {"session_id": "s", "slots": [100, 101, 102, 103],
             "page_ids": [10, 11, 12, 13], "prefill_len": 10}, "rid1")
        self._drain(rc, expect=1)
        # chunk 模式：一次 partial 带上**完整 layout 的全部组合**（所有 sub_name×所有层），
        # 立即凑齐晋升 cprov；不逐层、不写 session（session_id=None）。
        self.assertEqual(len(rc.params_manager.calls), 1)
        self.assertEqual(rc.params_manager.full_calls, [])  # 不走完整 publish（避免 session 断言）
        c = rc.params_manager.calls[0]
        self.assertEqual(c[0], "kv_cache")
        # session_id 透传到 partial 层（供日志/context）；partial 内部对 publish_pages
        # _partial 传 session_id=None 不写 session page List，这里断言透传值即可。
        self.assertEqual(c[1], "s")
        self.assertEqual(c[3], (10, 11, 12))    # page_ids（ceil(10/4)=3 满页）
        self.assertEqual(c[4], (100, 101, 102))  # slots
        # 完整 sub_names_list：第一轴全部 sub_name，第二轴全部层。
        self.assertEqual(c[5], [["k_buffer", "v_buffer"], ["0", "1", "2"]])
        self.assertEqual((c[6], c[7]), (0, 10))  # prefix/end

    def test_idempotent_per_rid(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_layer_ids([0])
        info = {"session_id": "s", "slots": [100, 101, 102, 103],
                "page_ids": [10, 11, 12, 13], "prefill_len": 10}
        rc._maybe_enqueue_prefill_kv_publish(info, "rid1")
        rc._maybe_enqueue_prefill_kv_publish(info, "rid1")  # 重复，不再入队
        self._drain(rc, expect=1)
        self.assertEqual(len(rc.params_manager.calls), 1)

    def test_cp_round_robin_filter(self):
        # cp_size=2, cp_rank=1 → 只发 page_id % 2 == 1 的 page（11, 13）
        rc = _make_rc(cp_size=2, cp_rank=1)
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_layer_ids([0])
        rc._maybe_enqueue_prefill_kv_publish(
            {"session_id": "s", "slots": [100, 101, 102, 103],
             "page_ids": [10, 11, 12, 13], "prefill_len": 16}, "rid1")
        self._drain(rc, expect=1)
        self.assertEqual(len(rc.params_manager.calls), 1)
        c = rc.params_manager.calls[0]
        self.assertEqual(c[3], (11, 13))     # 奇数 page
        self.assertEqual(c[4], (101, 103))   # 对应 slot

    def test_cp_no_local_pages_skips(self):
        # cp_size=4, cp_rank=3，page_ids 里没有 %4==3 的 → 不发
        rc = _make_rc(cp_size=4, cp_rank=3)
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_layer_ids([0])
        rc._maybe_enqueue_prefill_kv_publish(
            {"session_id": "s", "slots": [100, 101], "page_ids": [10, 12],
             "prefill_len": 8}, "rid1")
        # worker 可能都没启动；直接断言无调用
        time.sleep(0.2)
        if getattr(rc, "_kv_publish_thread", None) is not None:
            rc.stop_kv_publish_worker()
        self.assertEqual(rc.params_manager.calls, [])

    def test_no_layers_registered_skips(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        # 未 register_kv_layer_ids → 跳过
        rc._maybe_enqueue_prefill_kv_publish(
            {"session_id": "s", "slots": [100], "page_ids": [10],
             "prefill_len": 4}, "rid1")
        time.sleep(0.2)
        self.assertEqual(rc.params_manager.calls, [])


class TestPerLayerSignal(unittest.TestCase):
    """逐层完成信号：worker 随 notify_kv_layer_done 逐层发布；generation 翻篇即放弃。"""

    def setUp(self):
        import os
        self._prev = os.environ.get("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH")
        os.environ["OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH"] = "1"

    def tearDown(self):
        import os
        if self._prev is None:
            os.environ.pop("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH", None)
        else:
            os.environ["OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH"] = self._prev

    def test_worker_waits_for_layer_signal(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["kv_buffer"])
        rc.register_kv_layer_ids([0, 1, 2])
        gen = rc.reset_kv_layer_progress()
        rc.enqueue_kv_chunk_publish("s", "rid1", [10], [100], 0, 10, layer_gen=gen)
        # 尚未 notify 任何层 → 一层都不该发。
        time.sleep(0.2)
        self.assertEqual(len(rc.params_manager.calls), 0)
        # 逐层 notify，worker 应逐层跟进发布。
        rc.notify_kv_layer_done(0)
        time.sleep(0.15)
        self.assertEqual(len(rc.params_manager.calls), 1)
        rc.notify_kv_layer_done(1)
        rc.notify_kv_layer_done(2)
        time.sleep(0.2)
        rc.stop_kv_publish_worker()
        self.assertEqual(len(rc.params_manager.calls), 3)
        self.assertEqual(sorted(c[5][1][0] for c in rc.params_manager.calls),
                         ["0", "1", "2"])

    def test_generation_change_abandons_task(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["kv_buffer"])
        rc.register_kv_layer_ids([0, 1, 2])
        gen = rc.reset_kv_layer_progress()
        rc.enqueue_kv_chunk_publish("s", "rid1", [10], [100], 0, 10, layer_gen=gen)
        rc.notify_kv_layer_done(0)
        time.sleep(0.15)
        self.assertEqual(len(rc.params_manager.calls), 1)  # 层0已发
        # 下一轮 forward：generation 翻篇 → worker 等层1时应放弃，不再发。
        rc.reset_kv_layer_progress()
        time.sleep(0.2)
        rc.stop_kv_publish_worker()
        self.assertEqual(len(rc.params_manager.calls), 1)


class TestFeatureGate(unittest.TestCase):
    """默认开启；设 OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH=0 时关闭（不入队）。"""
    def test_disabled_when_env_zero(self):
        import os
        prev = os.environ.get("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH")
        os.environ["OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH"] = "0"
        try:
            rc = _make_rc()
            rc.register_kv_sub_names(["k_buffer", "v_buffer"])
            rc.register_kv_layer_ids([0, 1, 2])
            rc._maybe_enqueue_prefill_kv_publish(
                {"session_id": "s", "slots": [100, 101, 102, 103],
                 "page_ids": [10, 11, 12, 13], "prefill_len": 10}, "rid1")
            time.sleep(0.2)
            self.assertEqual(rc.params_manager.calls, [])
        finally:
            if prev is None:
                os.environ.pop("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH", None)
            else:
                os.environ["OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH"] = prev


class TestFinalizeSyncPublish(unittest.TestCase):
    """forward 完成的同步完整发布 + 逐层任务取消。"""

    def setUp(self):
        import os
        self._prev = os.environ.get("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH")
        os.environ["OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH"] = "1"

    def tearDown(self):
        import os
        if self._prev is None:
            os.environ.pop("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH", None)
        else:
            os.environ["OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH"] = self._prev

    def test_finalize_publishes_all_layers_once(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_layer_ids([0, 1, 2])
        rc.finalize_kv_publish_sync(
            "s", "rid1", [10, 11, 12, 13], [100, 101, 102, 103], 10)
        # 一次调用，携带全部层的 sub_names_list。
        self.assertEqual(len(rc.params_manager.calls), 1)
        snl = rc.params_manager.calls[0][5]
        self.assertEqual(snl, [["k_buffer", "v_buffer"], ["0", "1", "2"]])
        # 幂等：重复 finalize 同一 rid 不再发布。
        rc.finalize_kv_publish_sync(
            "s", "rid1", [10, 11, 12, 13], [100, 101, 102, 103], 10)
        self.assertEqual(len(rc.params_manager.calls), 1)

    def test_finalize_marks_cancelled(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_layer_ids([0, 1, 2])
        self.assertFalse(rc._is_kv_publish_cancelled("rid1"))
        rc.finalize_kv_publish_sync(
            "s", "rid1", [10, 11, 12, 13], [100, 101, 102, 103], 10)
        self.assertTrue(rc._is_kv_publish_cancelled("rid1"))

    def test_worker_stops_when_cancelled(self):
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_layer_ids(list(range(20)))
        # 先取消，再入队；worker 一层都不该发。
        rc._mark_kv_publish_cancelled("rid1")
        rc.enqueue_kv_chunk_publish("s", "rid1", [10], [100], 0, 10)
        time.sleep(0.3)
        rc.stop_kv_publish_worker()
        self.assertEqual(rc.params_manager.calls, [])


class TestPublishModeSwitch(unittest.TestCase):
    """OMNI_FLOW_KV_PUBLISH_MODE：默认 chunk；显式 layer 切逐层信号路径。"""

    def setUp(self):
        import os
        self._prev_en = os.environ.get("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH")
        self._prev_mode = os.environ.get("OMNI_FLOW_KV_PUBLISH_MODE")
        os.environ["OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH"] = "1"

    def tearDown(self):
        import os
        for k, v in (("OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH", self._prev_en),
                     ("OMNI_FLOW_KV_PUBLISH_MODE", self._prev_mode)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_default_mode_is_chunk(self):
        import os
        os.environ.pop("OMNI_FLOW_KV_PUBLISH_MODE", None)
        self.assertEqual(RequestCache._kv_publish_mode(), "chunk")

    def test_explicit_layer_mode(self):
        import os
        os.environ["OMNI_FLOW_KV_PUBLISH_MODE"] = "layer"
        self.assertEqual(RequestCache._kv_publish_mode(), "layer")

    def test_unknown_mode_falls_back_to_chunk(self):
        import os
        os.environ["OMNI_FLOW_KV_PUBLISH_MODE"] = "bogus"
        self.assertEqual(RequestCache._kv_publish_mode(), "chunk")

    def test_enabled_toggle(self):
        import os
        self.assertTrue(RequestCache._kv_publish_enabled())
        os.environ["OMNI_FLOW_ENABLE_LAYERWISE_KV_PUBLISH"] = "0"
        self.assertFalse(RequestCache._kv_publish_enabled())

    def test_chunk_mode_enqueue_does_one_full_publish(self):
        """chunk 模式：worker 一次 partial 带上完整 layout 全部组合（立即晋升），非逐层。"""
        import os
        os.environ["OMNI_FLOW_KV_PUBLISH_MODE"] = "chunk"
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_layer_ids([0, 1, 2])
        info = {"session_id": "s", "slots": [100, 101, 102],
                "page_ids": [10, 11, 12], "prefill_len": 12}
        rc._maybe_enqueue_prefill_kv_publish(info, "rid1")  # 无 layer_gen → chunk
        deadline = time.time() + 3.0
        while time.time() < deadline and len(rc.params_manager.calls) < 1:
            time.sleep(0.02)
        rc.stop_kv_publish_worker()
        # 一次 partial（完整组合、立即晋升），不走完整 publish（避免 session 断言）。
        self.assertEqual(len(rc.params_manager.calls), 1)
        self.assertEqual(rc.params_manager.full_calls, [])
        c = rc.params_manager.calls[0]
        self.assertEqual(c[0], "kv_cache")
        self.assertEqual(c[1], "s")  # session_id 透传（partial 内部不写 session）
        self.assertEqual(c[3], (10, 11, 12))     # 全部 page 一次带上
        # 完整 sub_names_list：全部 sub_name × 全部层 → 一次凑齐晋升。
        self.assertEqual(c[5], [["k_buffer", "v_buffer"], ["0", "1", "2"]])
        self.assertEqual((c[6], c[7]), (0, 12))  # prefix/end

    def test_layerwise_forward_start_skips_when_chunk_mode(self):
        """chunk 模式下 forward 开始处的 layerwise 入队应为 no-op。"""
        import os
        os.environ["OMNI_FLOW_KV_PUBLISH_MODE"] = "chunk"
        rc = _make_rc()
        rc.register_kv_sub_names(["k_buffer", "v_buffer"])
        rc.register_kv_layer_ids([0, 1, 2])

        class _FB:
            reqs = []
        # 直接调 layerwise 入队：chunk 模式下 mode!=layer → 直接 return，不 reset。
        rc._maybe_enqueue_layerwise_at_forward_start(_FB())
        self.assertEqual(rc.params_manager.calls, [])
        self.assertEqual(rc.params_manager.full_calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
