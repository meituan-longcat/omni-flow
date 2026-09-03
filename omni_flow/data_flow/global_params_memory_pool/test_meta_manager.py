"""
GlobalParamsMetaManager 完整功能测试
=====================================

测试覆盖：
  1. Layout 管理
  2. Session 管理（写入 / 清空 / running 锁 / subscribers）
  3. match_session_prefix（前缀匹配、截断、psids 清理、running 锁联动）
  4. Page 副本管理（publish_complete、get_page_providers、plock、evict_pages）
  5. 服务发现清理（cleanup_dead_node / cleanup_dead_nodes_batch）

运行（需要 Redis 在 16379 端口）::

    ~/bin/redis-server --port 16379 --daemonize yes
    python -m pytest omni_flow/data_flow/global_params_memory_pool/test_global_params_meta_manager.py -v
    # 或直接运行
    python omni_flow/data_flow/global_params_memory_pool/test_global_params_meta_manager.py
"""
import json
import os
import sys
import threading
import time
import uuid
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../"))

import redis as _redis_mod

from omni_flow.data_flow.global_params_memory_pool.meta_manager import (
    GlobalParamsMetaManager,
    _PX,
    _lids_key,
    _lcands_key,
)
from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta

# ---------------------------------------------------------------------------
# 配置（可通过环境变量覆盖）
# ---------------------------------------------------------------------------
_HOST  = os.environ.get("TEST_REDIS_HOST", "127.0.0.1")
_PORT  = int(os.environ.get("TEST_REDIS_PORT", "16379"))
_PARAM = "test_param"

# 公共 layout 参数
def _make_layout(
    page_size: int = 16,
    sliding_window_size: int = 8,
    first_n: int = 0,
) -> LayoutMeta:
    """构造一个用于测试的 LayoutMeta 对象。"""
    return LayoutMeta(
        sub_names_list=[["layer0", "layer1"]],
        page_size=page_size,
        mid_shape=(4, 8),
        slice_names_list=[["q", "k", "v"]],
        post_shape=(2,),
        dtype="float16",
        first_n_token_for_dummy_output=first_n,
        sliding_window_size=sliding_window_size,
)


_DEFAULT_LAYOUT = _make_layout()
_DEFAULT_LAYOUTS = [_DEFAULT_LAYOUT]


def _mgr(**kw) -> GlobalParamsMetaManager:
    return GlobalParamsMetaManager(
        redis_host=_HOST,
        redis_port=_PORT,
        session_expire_second=60.0,
        **kw,
    )


def _flush(r: _redis_mod.Redis) -> None:
    """清除 gpmm:* 测试 Key，防止用例间污染。"""
    cur = 0
    while True:
        cur, keys = r.scan(cur, match=f"{_PX}:*", count=500)
        if keys:
            r.delete(*keys)
        if cur == 0:
            break


_RUNNING_OWNER_DEFAULT = "running-owner-default"
_SUBSCRIBER_OWNER_ID = "subscriber-lifecycle-owner"


def _session_lifecycle(
    m: GlobalParamsMetaManager,
    action: str,
    session_id: str,
    owner_id: str,
    param_names=None,
    subscribers=None,
    ttl_ms=None,
):
    kwargs = {
        "action": action,
        "session_id": session_id,
        "owner_id": owner_id,
        "param_names": list(param_names or []),
        "subscribers": list(subscribers or []),
    }
    if ttl_ms is not None:
        kwargs["ttl_ms"] = ttl_ms
    return m.session_global_params_lifecycle(**kwargs)


def _running_lifecycle(
    m: GlobalParamsMetaManager,
    action: str,
    session_id: str,
    owner_id: str = _RUNNING_OWNER_DEFAULT,
    ttl_ms=None,
):
    return _session_lifecycle(
        m,
        action=action,
        session_id=session_id,
        owner_id=owner_id,
        param_names=[],
        subscribers=[],
        ttl_ms=ttl_ms,
    )


def _subscriber(ip, port, ipc_path=None, role=None):
    return {"ip": ip, "port": int(port), "ipc_path": ipc_path, "role": role}


def _subscriber_lifecycle_acquire(
    m: GlobalParamsMetaManager,
    session_id: str,
    param_names,
    subscribers,
    ttl_ms=None,
):
    return _session_lifecycle(
        m,
        action="acquire",
        session_id=session_id,
        owner_id=_SUBSCRIBER_OWNER_ID,
        param_names=param_names,
        subscribers=subscribers,
        ttl_ms=ttl_ms,
    )


def _subscriber_lifecycle_release(
    m: GlobalParamsMetaManager,
    session_id: str,
    param_names,
    subscribers,
):
    return _session_lifecycle(
        m,
        action="release",
        session_id=session_id,
        owner_id=_SUBSCRIBER_OWNER_ID,
        param_names=param_names,
        subscribers=subscribers,
    )


def _lifecycle_subscriber_acquire(
    m: GlobalParamsMetaManager,
    param_name: str,
    session_id: str,
    ip: str,
    port: int,
    ipc_path=None,
    role=None,
):
    return _subscriber_lifecycle_acquire(
        m,
        session_id=session_id,
        param_names=[param_name],
        subscribers=[_subscriber(ip, port, ipc_path=ipc_path, role=role)],
    )


def _lifecycle_subscriber_release(
    m: GlobalParamsMetaManager,
    param_name: str,
    session_id: str,
    ip: str,
    port: int,
    ipc_path=None,
    role=None,
):
    return _subscriber_lifecycle_release(
        m,
        session_id=session_id,
        param_names=[param_name],
        subscribers=[_subscriber(ip, port, ipc_path=ipc_path, role=role)],
    )


# ===========================================================================
# 1. Layout 管理
# ===========================================================================

class TestModelNamespace(unittest.TestCase):

    def setUp(self):
        self.seed = _mgr()
        _flush(self.seed._r)

    def test_different_models_are_isolated_in_shared_redis(self):
        model_a = _mgr(model_path="/models/mha")
        model_b = _mgr(model_path="/models/mla")
        lid_a = model_a.register_layout(_PARAM, [_make_layout(page_size=16)])
        lid_b = model_b.register_layout(_PARAM, [_make_layout(page_size=32)])

        self.assertNotEqual(model_a._prefix, model_b._prefix)
        self.assertEqual(set(model_a.get_all_layouts(_PARAM)), {lid_a})
        self.assertEqual(set(model_b.get_all_layouts(_PARAM)), {lid_b})
        self.assertNotIn(lid_b, model_a.get_all_layouts(_PARAM))

    def test_same_model_path_shares_namespace(self):
        writer = _mgr(model_path="/models/hunyuan-image3/")
        reader = _mgr(model_path="/models/hunyuan-image3")
        lid = writer.register_layout(_PARAM, [_make_layout()])

        self.assertEqual(writer._prefix, reader._prefix)
        self.assertIsNotNone(reader.get_layout(_PARAM, lid))

    def test_explicit_namespace_overrides_model_path(self):
        first = _mgr(namespace="hunyuan-image3-v1", model_path="/node-a/model")
        second = _mgr(namespace="hunyuan-image3-v1", model_path="/node-b/model")
        self.assertEqual(first._prefix, second._prefix)

    def test_legacy_default_keyspace_is_preserved(self):
        legacy = _mgr()
        self.assertEqual(legacy._prefix, _PX)
        self.assertEqual(legacy._keys.lids(_PARAM), _lids_key(_PARAM))

    def test_recomputability_is_consistent_across_memory_managers(self):
        first = _mgr(namespace="shared-recompute-policy")
        second = _mgr(namespace="shared-recompute-policy")

        first.ensure_recomputability(_PARAM, False)
        second.ensure_recomputability(_PARAM, False)
        with self.assertRaisesRegex(ValueError, "recomputability mismatch"):
            second.ensure_recomputability(_PARAM, True)

    def test_recomputability_is_isolated_by_namespace(self):
        non_recomputable = _mgr(namespace="non-recomputable-model")
        recomputable = _mgr(namespace="recomputable-model")

        non_recomputable.ensure_recomputability(_PARAM, False)
        recomputable.ensure_recomputability(_PARAM, True)


class TestLayoutManagement(unittest.TestCase):

    def setUp(self):
        self.m = _mgr()
        _flush(self.m._r)

    # ---- 完整 Layout ----

    def test_register_deterministic_id(self):
        """相同内容两次注册应返回相同 16 位 id。"""
        layouts = [_make_layout()]
        lid1 = self.m.register_layout(_PARAM, layouts)
        lid2 = self.m.register_layout(_PARAM, layouts)
        self.assertEqual(lid1, lid2)
        self.assertEqual(len(lid1), 16)

    def test_register_different_content_gives_different_id(self):
        """不同内容（不同 page_size）应返回不同 id。"""
        lid1 = self.m.register_layout(_PARAM, [_make_layout(page_size=16)])
        lid2 = self.m.register_layout(_PARAM, [_make_layout(page_size=32)])
        self.assertNotEqual(lid1, lid2)

    def test_register_different_list_length_gives_different_id(self):
        """List[LayoutMeta] 长度不同应返回不同 id。"""
        lid1 = self.m.register_layout(_PARAM, [_make_layout()])
        lid2 = self.m.register_layout(_PARAM, [_make_layout(), _make_layout(page_size=32)])
        self.assertNotEqual(lid1, lid2)

    def test_register_idempotent_hash(self):
        """HSETNX 幂等：重注册不覆盖已有字段。"""
        layouts = [_make_layout()]
        lid  = self.m.register_layout(_PARAM, layouts)
        info = self.m.get_layout(_PARAM, lid)
        self.m.register_layout(_PARAM, layouts)
        self.assertEqual(info, self.m.get_layout(_PARAM, lid))

    def test_get_layout_content(self):
        """get_layout 返回 List[LayoutMeta]，可访问各元素属性。"""
        layouts = [_make_layout(page_size=16)]
        lid  = self.m.register_layout(_PARAM, layouts)
        result = self.m.get_layout(_PARAM, lid)
        self.assertIsNotNone(result)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].page_size, 16)
        self.assertEqual(result[0].dtype, "float16")

    def test_get_layout_multi_element(self):
        """多元素 List[LayoutMeta] 注册后，get_layout 返回相同数量元素。"""
        layouts = [_make_layout(page_size=16), _make_layout(page_size=32)]
        lid = self.m.register_layout(_PARAM, layouts)
        result = self.m.get_layout(_PARAM, lid)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].page_size, 16)
        self.assertEqual(result[1].page_size, 32)

    def test_get_layout_not_exist(self):
        self.assertIsNone(self.m.get_layout(_PARAM, "0" * 16))

    def test_get_all_layouts(self):
        """get_all_layouts 返回 Dict[str, List[LayoutMeta]]。"""
        lid1 = self.m.register_layout(_PARAM, [_make_layout(page_size=16)])
        lid2 = self.m.register_layout(_PARAM, [_make_layout(page_size=32)])
        all_ = self.m.get_all_layouts(_PARAM)
        self.assertIn(lid1, all_)
        self.assertIn(lid2, all_)
        self.assertIsInstance(all_[lid1], list)
        self.assertIsInstance(all_[lid2], list)
        self.assertEqual(all_[lid1][0].page_size, 16)
        self.assertEqual(all_[lid2][0].page_size, 32)

    def test_get_all_layouts_empty(self):
        self.assertEqual(self.m.get_all_layouts(_PARAM), {})

    # ---- Candidate Groups ----

    def test_set_get_candidate_groups(self):
        lid    = self.m.register_layout(_PARAM, [_make_layout()])
        groups = [[lid], ["lid_a", "lid_b"]]
        self.m.set_layout_candidate_groups(_PARAM, groups)
        self.assertEqual(self.m.get_layout_candidate_groups(_PARAM), groups)

    def test_candidate_groups_empty_default(self):
        self.assertEqual(self.m.get_layout_candidate_groups(_PARAM), [])

    def test_overwrite_candidate_groups(self):
        lid = self.m.register_layout(_PARAM, [_make_layout()])
        self.m.set_layout_candidate_groups(_PARAM, [[lid]])
        self.m.set_layout_candidate_groups(_PARAM, [[lid], ["x", "y"]])
        got = self.m.get_layout_candidate_groups(_PARAM)
        self.assertEqual(len(got), 2)

    # ---- set_layout_candidate_groups 全集校验（group_layout_ids） ----

    def test_set_candidates_no_check_returns_true(self):
        """不传 group_layout_ids 时直接写入，返回 True。"""
        lid = self.m.register_layout(_PARAM, [_make_layout()])
        ok = self.m.set_layout_candidate_groups(_PARAM, [[lid]])
        self.assertTrue(ok)
        self.assertEqual(self.m.get_layout_candidate_groups(_PARAM), [[lid]])

    def test_set_candidates_first_write_matching_lids_returns_true(self):
        """首次写入时，group_layout_ids 与 lids Set 精确匹配，应返回 True 并写入。"""
        lid = self.m.register_layout(_PARAM, [_make_layout()])
        ok = self.m.set_layout_candidate_groups(_PARAM, [[lid]], group_layout_ids=[lid])
        self.assertTrue(ok)
        self.assertEqual(self.m.get_layout_candidate_groups(_PARAM), [[lid]])

    def test_set_candidates_first_write_extra_lid_returns_false(self):
        """首次写入时，group_layout_ids 比 lids Set 多一个 lid（模拟调用方多写），应返回 False。"""
        lid = self.m.register_layout(_PARAM, [_make_layout()])
        ok = self.m.set_layout_candidate_groups(
            _PARAM, [[lid]], group_layout_ids=[lid, "phantom_lid"]
        )
        self.assertFalse(ok)
        # candidates 不应被写入
        self.assertEqual(self.m.get_layout_candidate_groups(_PARAM), [])

    def test_set_candidates_first_write_missing_lid_returns_false(self):
        """首次写入时，lids Set 中有 Redis 里已注册的 lid 不在 group_layout_ids 中，应返回 False。"""
        lid1 = self.m.register_layout(_PARAM, [_make_layout(page_size=16)])
        lid2 = self.m.register_layout(_PARAM, [_make_layout(page_size=32)])
        # 调用方只知道 lid1，不知道 lid2（模拟并发注册后 lid2 已在 Redis 但调用方未感知）
        ok = self.m.set_layout_candidate_groups(
            _PARAM, [[lid1]], group_layout_ids=[lid1]
        )
        self.assertFalse(ok)
        self.assertEqual(self.m.get_layout_candidate_groups(_PARAM), [])

    def test_set_candidates_overwrite_matching_lids_returns_true(self):
        """已有 candidates 时，group_layout_ids 与 lids Set 匹配，应覆盖写入并返回 True。"""
        lid1 = self.m.register_layout(_PARAM, [_make_layout(page_size=16)])
        # 初始写入（不校验）
        self.m.set_layout_candidate_groups(_PARAM, [[lid1]])
        # 再注册一个 lid
        lid2 = self.m.register_layout(_PARAM, [_make_layout(page_size=32)])
        # 携带完整 lids 覆盖写入
        ok = self.m.set_layout_candidate_groups(
            _PARAM, [[lid1], [lid2]], group_layout_ids=[lid1, lid2]
        )
        self.assertTrue(ok)
        self.assertEqual(self.m.get_layout_candidate_groups(_PARAM), [[lid1], [lid2]])

    def test_set_candidates_overwrite_stale_lids_returns_false(self):
        """已有 candidates 时，group_layout_ids 只包含旧 lid，Redis lids Set 多了新 lid，应返回 False。"""
        lid1 = self.m.register_layout(_PARAM, [_make_layout(page_size=16)])
        self.m.set_layout_candidate_groups(_PARAM, [[lid1]])
        # 并发注册了 lid2（模拟另一个节点注册）
        lid2 = self.m.register_layout(_PARAM, [_make_layout(page_size=32)])
        # 调用方仍用旧的 lid1-only 集合
        ok = self.m.set_layout_candidate_groups(
            _PARAM, [[lid1]], group_layout_ids=[lid1]
        )
        self.assertFalse(ok)
        # candidates 仍为旧值
        self.assertEqual(self.m.get_layout_candidate_groups(_PARAM), [[lid1]])

    def test_set_candidates_atomic_retry_loop_converges(self):
        """模拟 memory_manager.py 中的 while-True 重试模式：
        并发注册多个 lid 后，循环最终能拿到完整全集并成功写入。"""
        m = self.m
        # 一次性注册 3 个 lid
        lid1 = m.register_layout(_PARAM, [_make_layout(page_size=16)])
        lid2 = m.register_layout(_PARAM, [_make_layout(page_size=32)])
        lid3 = m.register_layout(_PARAM, [_make_layout(page_size=64)])

        # 模拟调用方：每次 get_all_layouts → set_layout_candidate_groups，直到成功
        max_iters = 10
        success = False
        for _ in range(max_iters):
            lids_dict = m.get_all_layouts(_PARAM)
            groups = [[lid] for lid in sorted(lids_dict.keys())]
            ok = m.set_layout_candidate_groups(
                _PARAM, groups, group_layout_ids=lids_dict.keys()
            )
            if ok:
                success = True
                break
        self.assertTrue(success, "重试循环应在有限次内成功")
        # 最终写入的 candidates 必须覆盖全部 3 个 lid
        final = m.get_layout_candidate_groups(_PARAM)
        final_lids = {lid for group in final for lid in group}
        self.assertEqual(final_lids, {lid1, lid2, lid3})

    def test_set_candidates_concurrent_registration_race(self):
        """并发竞态：多线程同时注册 layout 并 set_layout_candidate_groups，
        最终 candidates 中的 layout_id 全集必须等于 lids Set 中的全集。"""
        m = self.m
        NUM_LIDS = 5
        barrier = threading.Barrier(NUM_LIDS)
        results = []
        results_lock = threading.Lock()

        def _worker(ps):
            # 注册自己的 layout
            lid = m.register_layout(_PARAM, [_make_layout(page_size=ps)])
            # 同步：等待所有线程都完成注册后再 set
            barrier.wait()
            # 每个线程尝试 set_layout_candidate_groups，携带当时观察到的全集
            for _ in range(20):
                lids_dict = m.get_all_layouts(_PARAM)
                groups = [[l] for l in sorted(lids_dict.keys())]
                ok = m.set_layout_candidate_groups(
                    _PARAM, groups, group_layout_ids=lids_dict.keys()
                )
                if ok:
                    with results_lock:
                        results.append("ok")
                    break

        page_sizes = [16 * (i + 1) for i in range(NUM_LIDS)]
        threads = [threading.Thread(target=_worker, args=(ps,)) for ps in page_sizes]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # 至少有一个线程成功写入
        self.assertGreater(len(results), 0, "至少一个线程应成功写入 candidates")

        # 最终 candidates 的 layout_id 全集必须与 lids Set 完全一致
        final = m.get_layout_candidate_groups(_PARAM)
        final_lids = {lid for group in final for lid in group}
        current_lids = m._r.smembers(_lids_key(_PARAM))
        self.assertEqual(final_lids, current_lids,
            f"candidates lids={final_lids} 应与 lids Set={current_lids} 完全一致")

    def test_set_candidates_lids_key_is_authoritative_not_existing_candidates(self):
        """核心语义验证：校验来源是 lids Set，而非已存在的 candidates。
        即使 candidates 中包含了不在 lids Set 里的 lid（历史脏数据），
        set_layout_candidate_groups 也应以 lids Set 为准进行校验。"""
        m = self.m
        lid1 = m.register_layout(_PARAM, [_make_layout(page_size=16)])
        # 直接向 Redis 写入一个含有 "ghost_lid" 的 candidates（模拟脏数据）
        m._r.set(_lcands_key(_PARAM), json.dumps([[lid1, "ghost_lid"]]))

        # 此时 lids Set 只有 lid1，期望集合也只写 lid1 → 应成功（以 lids Set 为准）
        ok = m.set_layout_candidate_groups(
            _PARAM, [[lid1]], group_layout_ids=[lid1]
        )
        self.assertTrue(ok)
        self.assertEqual(m.get_layout_candidate_groups(_PARAM), [[lid1]])

    def test_set_candidates_json_import_in_test(self):
        """辅助：验证 _lcands_key / _lids_key 可正常导入和使用。"""
        lid = self.m.register_layout(_PARAM, [_make_layout()])
        key = _lids_key(_PARAM)
        self.assertIn(lid, self.m._r.smembers(key))


# ===========================================================================
# 2. Session 管理
# ===========================================================================

class TestSessionManagement(unittest.TestCase):

    def setUp(self):
        self.m   = _mgr()
        _flush(self.m._r)
        self.sid = f"sess-{uuid.uuid4().hex[:8]}"
        self.ps  = 16

    def _w(self, pids, **kw):
        self.m.update_session_pages(_PARAM, self.sid, self.ps, pids, **kw)

    def _pages_raw(self):
        return self.m._r.lrange(
            f"{_PX}:sess:{_PARAM}:{self.sid}:pages", 0, -1
        )

    # ---- get_session_info ----

    def test_not_exist(self):
        info = self.m.get_session_info(_PARAM, "no-exist")
        self.assertFalse(info["exists"])
        self.assertEqual(info["page_ids"], [])

    def test_basic_read(self):
        self._w([10, 20, 30])
        info = self.m.get_session_info(_PARAM, self.sid)
        self.assertTrue(info["exists"])
        self.assertEqual(info["page_ids"],  [10, 20, 30])
        self.assertEqual(info["total_len"], 3 * self.ps)
        self.assertEqual(info["page_size"], self.ps)

    def test_session_page_plan_returns_physical_chain_and_offsets(self):
        self._w([10, 20, 30])
        plan = self.m.get_session_page_plan(
            _PARAM, self.sid, start_len=3, end_len=2 * self.ps + 5,
        )
        self.assertTrue(plan["exists"])
        self.assertEqual(plan["storage_page_ids"], [10, 20, 30])
        self.assertEqual(plan["start_in_page"], 3)
        self.assertEqual(plan["end_in_page"], 5)
        self.assertEqual(plan["resolved_end_len"], 2 * self.ps + 5)

    def test_session_page_plan_roundtrips_generic_extra_metadata(self):
        value = {"version": 1, "ranges": [{"start": 3, "end": 11}]}
        self.m.publish_pages_complete(
            _PARAM, "127.0.0.1", 1, "layout", [10, 20],
            session_id=self.sid, page_size=self.ps, start_len=0,
            end_len=self.ps + 11, session_metadata=("test_model", value),
        )
        plan = self.m.get_session_page_plan(_PARAM, self.sid)
        self.assertEqual(plan["extra_metadata"], {"test_model": value})
        self.assertEqual(plan["storage_page_ids"], [10, 20])
        self.assertEqual(plan["total_len"], self.ps + 11)

    def test_session_metadata_namespaces_merge_during_publish(self):
        self.m.publish_pages_complete(
            _PARAM, "127.0.0.1", 1, "layout", [10],
            session_id=self.sid, page_size=self.ps, start_len=0,
            end_len=self.ps, session_metadata=("a", {"x": 1}),
        )
        self.m.publish_pages_complete(
            _PARAM, "127.0.0.1", 1, "layout", [10],
            session_id=self.sid, page_size=self.ps, start_len=0,
            end_len=self.ps, session_metadata=("b", {"y": 2}),
        )
        self.assertEqual(
            self.m.get_session_page_plan(_PARAM, self.sid)["extra_metadata"],
            {"a": {"x": 1}, "b": {"y": 2}},
        )

    def test_range_read(self):
        self._w([1, 2, 3, 4, 5])
        # token [16, 64) → 页索引 [1, 4)
        info = self.m.get_session_info(_PARAM, self.sid, start_len=16, end_len=64)
        self.assertEqual(info["page_ids"], [2, 3, 4])
        self.assertEqual(info["start_page_idx"], 1)
        self.assertEqual(info["end_page_idx"],   4)

    def test_range_read_end_len_zero_returns_empty(self):
        """end_len=0 应返回空 page_ids 列表（不可退化为 LRANGE 0 -1 读取全部）。"""
        self._w([10, 20, 30])
        info = self.m.get_session_info(_PARAM, self.sid, start_len=0, end_len=0)
        self.assertEqual(info["page_ids"], [])
        self.assertEqual(info["start_page_idx"], 0)
        self.assertEqual(info["end_page_idx"],   0)
        # meta 字段仍应正确返回
        self.assertEqual(info["total_len"], 3 * self.ps)
        self.assertEqual(info["page_size"], self.ps)

    def test_range_read_start_equals_end_returns_empty(self):
        """start_len == end_len（空范围）应返回空 page_ids。"""
        self._w([10, 20, 30])
        # token [16, 16) → 页索引 [1, 1)
        info = self.m.get_session_info(_PARAM, self.sid, start_len=16, end_len=16)
        self.assertEqual(info["page_ids"], [])

    # ---- 写入路径 ----

    def test_sequential_append(self):
        self._w([1, 2])
        self._w([3, 4])
        info = self.m.get_session_info(_PARAM, self.sid)
        self.assertEqual(info["page_ids"],  [1, 2, 3, 4])
        self.assertEqual(info["total_len"], 4 * self.ps)

    def test_overwrite_range(self):
        self._w([10, 20, 30])
        self._w([99], start_len=16, end_len=32)
        self.assertEqual(self.m.get_session_info(_PARAM, self.sid)["page_ids"][1], 99)

    def test_page_size_mismatch_raises(self):
        self._w([1, 2])
        with self.assertRaises(ValueError):
            self.m.update_session_pages(_PARAM, self.sid, self.ps + 1, [3])

    def test_total_len_not_decrease(self):
        self._w([1, 2, 3], start_len=0, end_len=3 * self.ps)
        # 覆盖前两页，total_len 不应减小
        self._w([9, 8], start_len=0, end_len=2 * self.ps)
        info = self.m.get_session_info(_PARAM, self.sid)
        self.assertEqual(info["total_len"], 3 * self.ps)

    # ---- psids 反向索引（写入路径自动维护）----
    #
    # 回归点：``evict_pages`` 通过 page→sids 反向索引判断 page 是否被 running
    # session 持有；如果 update_session_pages 在写入时不维护 psids，evict_pages
    # 就找不到 session_id → ``is_session_running`` 这层保护被绕过 → 误驱逐。
    # 详见 git log "fix: maintain psids in update_session_pages".

    def test_append_path_writes_psids(self):
        """追加路径（start_len=-1）每个 page_id 都应被 SADD 到 psids，并写 TTL。"""
        pids = [110, 111, 112]
        self._w(pids)  # default: start_len=-1, end_len=-1
        r = self.m._r
        for p in pids:
            members = r.smembers(f"{_PX}:page:{_PARAM}:{p}:sids")
            self.assertIn(
                self.sid, members,
                f"page {p} 的 psids 未包含 session {self.sid}: members={members}"
            )
            ttl = r.ttl(f"{_PX}:page:{_PARAM}:{p}:sids")
            self.assertGreater(ttl, 0, f"page {p} 的 psids 未写 TTL")

    def test_append_partial_last_page_writes_psids(self):
        """追加路径末页不满（end_len > 0 < n*page_size）也应正确维护 psids。"""
        pids = [120, 121]
        # n=2, page_size=16, end_len=24 → 末页只 8 token
        self._w(pids, start_len=-1, end_len=24)
        r = self.m._r
        for p in pids:
            self.assertIn(
                self.sid, r.smembers(f"{_PX}:page:{_PARAM}:{p}:sids")
            )

    def test_overwrite_path_writes_psids(self):
        """覆盖路径（start_len>=0）每个 page_id 都应被 SADD 到 psids。"""
        # 先建立基线（追加路径）
        self._w([130, 131, 132])
        # 覆盖第二页
        self.m.update_session_pages(
            _PARAM, self.sid, self.ps, [999],
            start_len=16, end_len=32,
        )
        r = self.m._r
        # 新写入的 999 必须出现在 psids 中
        self.assertIn(
            self.sid, r.smembers(f"{_PX}:page:{_PARAM}:999:sids")
        )
        ttl = r.ttl(f"{_PX}:page:{_PARAM}:999:sids")
        self.assertGreater(ttl, 0)

    def test_overwrite_first_create_writes_psids(self):
        """覆盖路径首次创建（start_len>=0 且 session 不存在）也应 SADD psids。"""
        sid2 = f"sess-{uuid.uuid4().hex[:8]}"
        # session 不存在时直接走覆盖路径首次创建（start_len=0）
        self.m.update_session_pages(
            _PARAM, sid2, self.ps, [200, 201],
            start_len=0, end_len=2 * self.ps,
        )
        r = self.m._r
        self.assertIn(
            sid2, r.smembers(f"{_PX}:page:{_PARAM}:200:sids")
        )
        self.assertIn(
            sid2, r.smembers(f"{_PX}:page:{_PARAM}:201:sids")
        )

    def test_psids_persists_across_multiple_sessions(self):
        """同一 page_id 被多个 session 写入时，psids 应包含所有 session（Set 语义）。"""
        sid_a = f"sess-{uuid.uuid4().hex[:8]}"
        sid_b = f"sess-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid_a, self.ps, [300])
        self.m.update_session_pages(_PARAM, sid_b, self.ps, [300])
        r = self.m._r
        members = r.smembers(f"{_PX}:page:{_PARAM}:300:sids")
        self.assertIn(sid_a, members)
        self.assertIn(sid_b, members)

    def test_psids_round_trip_with_clear(self):
        """end-to-end：write → psids 含 session_id；clear → psids 移除该 session_id。"""
        pids = [400, 401]
        self._w(pids)
        r = self.m._r
        # 写入后应有
        for p in pids:
            self.assertIn(self.sid, r.smembers(f"{_PX}:page:{_PARAM}:{p}:sids"))
        # 全清后应被移除
        self.m.update_session_pages(_PARAM, self.sid, self.ps, [])
        for p in pids:
            self.assertNotIn(self.sid, r.smembers(f"{_PX}:page:{_PARAM}:{p}:sids"))

    # ---- 清空路径 ----

    def test_clear_all(self):
        self._w([1, 2, 3])
        ok = self.m.update_session_pages(_PARAM, self.sid, self.ps, [])
        self.assertTrue(ok)
        self.assertFalse(self.m.get_session_info(_PARAM, self.sid)["exists"])

    def test_clear_tail(self):
        self._w([1, 2, 3, 4])
        self.m.update_session_pages(_PARAM, self.sid, self.ps, [], start_len=32, end_len=-1)
        self.assertEqual(
            self.m.get_session_info(_PARAM, self.sid)["page_ids"], [1, 2]
        )

    def test_clear_middle_placeholder(self):
        self._w([1, 2, 3, 4])
        self.m.update_session_pages(_PARAM, self.sid, self.ps, [], start_len=16, end_len=32)
        raw = self._pages_raw()
        self.assertEqual(raw[0], "1")
        self.assertEqual(raw[1], "")   # 空占位
        self.assertEqual(raw[2], "3")

    def test_clear_nonexistent_session_returns_false(self):
        ok = self.m.update_session_pages(_PARAM, "no-exist-sid", self.ps, [], start_len=0, end_len=16)
        self.assertFalse(ok)

    def test_clear_all_cleans_psids(self):
        pids = [50, 51, 52]
        self._w(pids)
        r = self.m._r
        for p in pids:
            r.sadd(f"{_PX}:page:{_PARAM}:{p}:sids", self.sid)
        self.m.update_session_pages(_PARAM, self.sid, self.ps, [])
        for p in pids:
            self.assertNotIn(
                self.sid, r.smembers(f"{_PX}:page:{_PARAM}:{p}:sids")
            )

    def test_clear_range_cleans_psids(self):
        pids = [60, 61, 62, 63]
        self._w(pids)
        r = self.m._r
        for p in pids:
            r.sadd(f"{_PX}:page:{_PARAM}:{p}:sids", self.sid)
        # 清除 page[2..end]
        self.m.update_session_pages(_PARAM, self.sid, self.ps, [], start_len=32, end_len=-1)
        self.assertIn(self.sid,    r.smembers(f"{_PX}:page:{_PARAM}:60:sids"))
        self.assertIn(self.sid,    r.smembers(f"{_PX}:page:{_PARAM}:61:sids"))
        self.assertNotIn(self.sid, r.smembers(f"{_PX}:page:{_PARAM}:62:sids"))
        self.assertNotIn(self.sid, r.smembers(f"{_PX}:page:{_PARAM}:63:sids"))

    # ---- Running 锁（多 owner 共享模式）----

    def test_lifecycle_rejects_empty_session_and_owner(self):
        redis_client = self.m._r
        with self.assertRaisesRegex(ValueError, "session_id"):
            _session_lifecycle(self.m, "acquire", "", "owner", [_PARAM], [])
        with self.assertRaisesRegex(ValueError, "owner_id"):
            _session_lifecycle(self.m, "acquire", self.sid, "", [_PARAM], [])

        # 参数校验失败时不应写出空 session 相关 key。
        self.assertEqual(redis_client.exists(f"{_PX}:running:"), 0)
        self.assertEqual(redis_client.exists(f"{_PX}:sess:{_PARAM}::subs"), 0)
        self.assertEqual(redis_client.keys(f"{_PX}:running:*"), [])

    def test_lifecycle_rejects_unknown_action(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            _session_lifecycle(self.m, "invalid", self.sid, "owner", [_PARAM], [])
        self.assertFalse(self.m.is_session_running(self.sid))
        self.assertEqual(self.m._r.exists(f"{_PX}:sess:{_PARAM}:{self.sid}:subs"), 0)

    def test_running_acquire_multiple_owners(self):
        """多个 owner 可同时持锁，is_running 只要有一个存在就为 True。"""
        self.assertTrue(_running_lifecycle(self.m, "acquire", self.sid, "owner-a"))
        self.assertTrue(_running_lifecycle(self.m, "acquire", self.sid, "owner-b"))
        self.assertTrue(_running_lifecycle(self.m, "acquire", self.sid, "owner-c"))
        self.assertTrue(self.m.is_session_running(self.sid))

    def test_running_release_partial_still_locked(self):
        """释放其中一个 owner 后，若还有其他 owner，is_running 仍为 True。"""
        _running_lifecycle(self.m, "acquire", self.sid, "owner-a")
        _running_lifecycle(self.m, "acquire", self.sid, "owner-b")
        self.assertTrue(_running_lifecycle(self.m, "release", self.sid, "owner-a"))
        self.assertTrue(self.m.is_session_running(self.sid))   # owner-b 仍持锁

    def test_running_release_all_then_unlocked(self):
        """所有 owner 均释放后，is_running 变为 False。"""
        _running_lifecycle(self.m, "acquire", self.sid, "owner-a")
        _running_lifecycle(self.m, "acquire", self.sid, "owner-b")
        _running_lifecycle(self.m, "release", self.sid, "owner-a")
        _running_lifecycle(self.m, "release", self.sid, "owner-b")
        self.assertFalse(self.m.is_session_running(self.sid))

    def test_running_wrong_owner_release_returns_false(self):
        """释放一个从未 acquire 的 owner 返回 False，已持锁的 owner 不受影响。"""
        _running_lifecycle(self.m, "acquire", self.sid, "owner-a")
        self.assertFalse(_running_lifecycle(self.m, "release", self.sid, "not-exists"))
        self.assertTrue(self.m.is_session_running(self.sid))

    def test_running_release_clears_lock(self):
        """单个 owner acquire 后 release，is_running 变 False。"""
        ow = "owner-solo"
        _running_lifecycle(self.m, "acquire", self.sid, ow)
        self.assertTrue(_running_lifecycle(self.m, "release", self.sid, ow))
        self.assertFalse(self.m.is_session_running(self.sid))

    def test_running_idempotent_acquire(self):
        """同一 owner 多次 acquire 等价于续期，不产生重复计数。"""
        ow = "owner-idem"
        _running_lifecycle(self.m, "acquire", self.sid, ow)
        _running_lifecycle(self.m, "acquire", self.sid, ow)
        _running_lifecycle(self.m, "acquire", self.sid, ow)
        # 只需一次 release 即可完全解锁
        _running_lifecycle(self.m, "release", self.sid, ow)
        self.assertFalse(self.m.is_session_running(self.sid))

    def test_running_default_ttl_converts_seconds_to_milliseconds(self):
        """默认 session TTL 传入 Lua 前必须从秒转换为毫秒。"""
        ow = "owner-default-ttl"
        _running_lifecycle(self.m, "acquire", self.sid, ow)
        raw_expire = self.m._r.hget(
            f"{_PX}:running:{self.sid}", ow)
        self.assertIsNotNone(raw_expire)
        remaining_ms = int(raw_expire) - int(time.time() * 1000)
        self.assertGreater(remaining_ms, 60_000)
        _running_lifecycle(self.m, "release", self.sid, ow)

    def test_subscriber_ttl_matches_running_owner_ttl(self):
        subscriber = _subscriber("1.2.3.4", 7000, role="decode")
        ttl_ms = 2_000
        _session_lifecycle(
            self.m, "acquire", self.sid, "owner-same-ttl",
            param_names=[_PARAM], subscribers=[subscriber], ttl_ms=ttl_ms,
        )
        running_expire = int(self.m._r.hget(
            f"{_PX}:running:{self.sid}", "owner-same-ttl",
        ))
        running_remaining = running_expire - int(time.time() * 1000)
        subscriber_remaining = self.m._r.pttl(
            f"{_PX}:sess:{_PARAM}:{self.sid}:subs",
        )
        self.assertLess(abs(running_remaining - subscriber_remaining), 250)

    def test_running_renew(self):
        ow = "owner-renew"
        _running_lifecycle(self.m, "acquire", self.sid, ow, ttl_ms=150)
        _running_lifecycle(self.m, "renew", self.sid, ow, ttl_ms=5_000)
        time.sleep(0.25)
        # 原 TTL 已过，续期后仍存在
        self.assertTrue(self.m.is_session_running(self.sid))

    def test_renew_restores_missing_subscriber_member(self):
        subscriber = _subscriber("1.2.3.4", 7000, role="decode")
        owner = "owner-restore-sub"
        _session_lifecycle(
            self.m, "acquire", self.sid, owner,
            param_names=[_PARAM], subscribers=[subscriber], ttl_ms=5_000,
        )
        subscriber_key = f"{_PX}:sess:{_PARAM}:{self.sid}:subs"
        self.m._r.delete(subscriber_key)
        self.assertTrue(_session_lifecycle(
            self.m, "renew", self.sid, owner,
            param_names=[_PARAM], subscribers=[subscriber], ttl_ms=5_000,
        ))
        self.assertEqual(len(self.m._r.smembers(subscriber_key)), 1)

    def test_running_renew_expired_owner_returns_false(self):
        """owner 的 TTL 已过后 renew 返回 False。"""
        ow = "owner-renew-exp"
        _running_lifecycle(self.m, "acquire", self.sid, ow, ttl_ms=100)
        time.sleep(0.25)
        self.assertFalse(_running_lifecycle(self.m, "renew", self.sid, ow, ttl_ms=5_000))

    def test_running_independent_ttl(self):
        """不同 owner 的 TTL 互相独立：短 TTL owner 过期后长 TTL owner 仍持锁。"""
        _running_lifecycle(self.m, "acquire", self.sid, "short", ttl_ms=100)
        _running_lifecycle(self.m, "acquire", self.sid, "long", ttl_ms=5_000)
        time.sleep(0.25)
        # short 已过期，long 仍在，is_running 为 True
        self.assertTrue(self.m.is_session_running(self.sid))
        _running_lifecycle(self.m, "release", self.sid, "long")
        self.assertFalse(self.m.is_session_running(self.sid))

    def test_running_expires_all_then_unlocked(self):
        """所有 owner TTL 过期后，is_running 返回 False（惰性过期）。"""
        _running_lifecycle(self.m, "acquire", self.sid, "owner-expire", ttl_ms=100)
        time.sleep(0.25)
        self.assertFalse(self.m.is_session_running(self.sid))

    def test_get_session_info_with_external_running_lock(self):
        """调用方先外部持有 running 锁，再调用 get_session_info；
        get_session_info 不修改 running 锁状态，锁释放后 is_session_running=False。"""
        self._w([1])
        ow = "info-owner"
        acquired = _running_lifecycle(self.m, "acquire", self.sid, ow)
        self.assertTrue(acquired)
        self.assertTrue(self.m.is_session_running(self.sid))
        # get_session_info 不再接受 acquire_running 参数，正常读取即可
        info = self.m.get_session_info(_PARAM, self.sid)
        self.assertTrue(info["exists"])
        # running 锁仍由外部持有
        self.assertTrue(self.m.is_session_running(self.sid))
        _running_lifecycle(self.m, "release", self.sid, ow)
        self.assertFalse(self.m.is_session_running(self.sid))

    # ---- Subscribers ----

    def test_same_subscriber_isolated_by_owner(self):
        subscriber = _subscriber("1.2.3.4", 7000, role="decode")
        for owner in ("owner-a", "owner-b"):
            _session_lifecycle(
                self.m, "acquire", self.sid, owner,
                param_names=[_PARAM], subscribers=[subscriber],
            )
        # publisher 视图按 endpoint 去重，但 Redis 内按 owner 保存两份引用。
        self.assertEqual(
            self.m.get_session_subscribers(_PARAM, self.sid),
            [("1.2.3.4", 7000, None, "decode")],
        )
        _session_lifecycle(
            self.m, "release", self.sid, "owner-a",
            param_names=[_PARAM], subscribers=[subscriber],
        )
        self.assertEqual(
            self.m.get_session_subscribers(_PARAM, self.sid),
            [("1.2.3.4", 7000, None, "decode")],
        )
        _session_lifecycle(
            self.m, "release", self.sid, "owner-b",
            param_names=[_PARAM], subscribers=[subscriber],
        )
        self.assertEqual(self.m.get_session_subscribers(_PARAM, self.sid), [])

    def test_acquire_expire_failure_rolls_back_subscriber_and_lock(self):
        subscriber = _subscriber("1.2.3.4", 7000, role="decode")
        original_expire = self.m._r.pexpire

        def fail_subscriber_expire(key, ttl):
            if key.endswith(":subs"):
                raise _redis_mod.RedisError("injected expire failure")
            return original_expire(key, ttl)

        self.m._r.pexpire = fail_subscriber_expire
        try:
            with self.assertRaisesRegex(_redis_mod.RedisError, "injected"):
                _session_lifecycle(
                    self.m, "acquire", self.sid, "rollback-owner",
                    param_names=[_PARAM], subscribers=[subscriber],
                )
        finally:
            self.m._r.pexpire = original_expire
        self.assertFalse(self.m.is_session_running(self.sid))
        self.assertEqual(self.m._r.exists(f"{_PX}:running:{self.sid}"), 0)
        self.assertEqual(self.m.get_session_subscribers(_PARAM, self.sid), [])

    def test_subscribers_add_remove(self):
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "1.2.3.4", 7000)
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "5.6.7.8", 8000)
        ips = {entry[0] for entry in self.m.get_session_subscribers(_PARAM, self.sid)}
        self.assertIn("1.2.3.4", ips)
        self.assertIn("5.6.7.8", ips)
        _lifecycle_subscriber_release(self.m, _PARAM, self.sid, "1.2.3.4", 7000)
        ips2 = {entry[0] for entry in self.m.get_session_subscribers(_PARAM, self.sid)}
        self.assertNotIn("1.2.3.4", ips2)
        self.assertIn("5.6.7.8", ips2)

    def test_subscribers_dedup(self):
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "1.1.1.1", 9000)
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "1.1.1.1", 9000)
        self.assertEqual(
            len(self.m.get_session_subscribers(_PARAM, self.sid)), 1
        )

    def test_subscribers_role_field(self):
        # 带 role 注册后，get 返回四元组 (ip, port, ipc_path, role)。
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "1.2.3.4", 7000,
                                      ipc_path="/tmp/mm.ipc", role="llm")
        subs = self.m.get_session_subscribers(_PARAM, self.sid)
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0], ("1.2.3.4", 7000, "/tmp/mm.ipc", "llm"))

    def test_subscribers_same_addr_different_role_coexist(self):
        # 同机多角色共用一个 MM (ip,port)，不同 role 是不同订阅者，不去重。
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "1.1.1.1", 9000,
                                      ipc_path="/tmp/mm.ipc", role="llm_prefill")
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "1.1.1.1", 9000,
                                      ipc_path="/tmp/mm.ipc", role="llm")
        subs = self.m.get_session_subscribers(_PARAM, self.sid)
        roles = {s[3] for s in subs}
        self.assertEqual(len(subs), 2)
        self.assertEqual(roles, {"llm_prefill", "llm"})

    def test_subscribers_remove_matches_role(self):
        # srem 必须四元组完全一致才命中；role 不同不误删。
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "1.1.1.1", 9000,
                                      ipc_path="/tmp/mm.ipc", role="llm_prefill")
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "1.1.1.1", 9000,
                                      ipc_path="/tmp/mm.ipc", role="llm")
        _lifecycle_subscriber_release(self.m, _PARAM, self.sid, "1.1.1.1", 9000,
                                         ipc_path="/tmp/mm.ipc", role="llm_prefill")
        subs = self.m.get_session_subscribers(_PARAM, self.sid)
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0][3], "llm")

    def test_subscribers_legacy_no_role_returns_none(self):
        # 旧格式（无 role 字段）注册的成员，role 读出为 None（向后兼容）。
        _lifecycle_subscriber_acquire(self.m, _PARAM, self.sid, "2.2.2.2", 7000)
        subs = self.m.get_session_subscribers(_PARAM, self.sid)
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0], ("2.2.2.2", 7000, None, None))


# ===========================================================================
# 3. match_session_prefix
# ===========================================================================

class TestMatchSessionPrefix(unittest.TestCase):

    def setUp(self):
        self.m   = _mgr()
        _flush(self.m._r)
        self.sid = f"sess-pfx-{uuid.uuid4().hex[:8]}"
        self.ps  = 4   # 小 page_size，方便计算

    def _w(self, pids):
        self.m.update_session_pages(_PARAM, self.sid, self.ps, pids)

    def _raw(self):
        return self.m._r.lrange(
            f"{_PX}:sess:{_PARAM}:{self.sid}:pages", 0, -1
        )

    # ---- 基础匹配 ----

    def test_full_match(self):
        self._w([1, 2, 3, 4])
        r = self.m.match_session_prefix(_PARAM, self.sid, [1, 2, 3, 4])
        self.assertTrue(r["exists"])
        self.assertEqual(r["matched_count"],    4)
        self.assertEqual(r["matched_page_ids"], [1, 2, 3, 4])
        self.assertFalse(r["truncated"])

    def test_partial_match(self):
        self._w([1, 2, 3, 4])
        r = self.m.match_session_prefix(_PARAM, self.sid, [1, 2, 9, 9])
        self.assertEqual(r["matched_count"],    2)
        self.assertEqual(r["matched_page_ids"], [1, 2])

    def test_zero_match(self):
        self._w([1, 2, 3])
        r = self.m.match_session_prefix(_PARAM, self.sid, [9, 9])
        self.assertEqual(r["matched_count"], 0)

    def test_empty_query(self):
        self._w([1, 2, 3])
        r = self.m.match_session_prefix(_PARAM, self.sid, [])
        self.assertEqual(r["matched_count"], 0)
        self.assertFalse(r["truncated"])

    def test_session_shorter_than_query(self):
        self._w([1, 2])
        r = self.m.match_session_prefix(_PARAM, self.sid, [1, 2, 3, 4])
        self.assertEqual(r["matched_count"], 2)  # session 只有 2 页

    def test_not_exist_session(self):
        r = self.m.match_session_prefix(_PARAM, "no-exist", [1])
        self.assertFalse(r["exists"])

    def test_placeholder_stops_match(self):
        """空占位（""）应立即停止匹配。"""
        self._w([1, 2, 3])
        self.m._r.lset(f"{_PX}:sess:{_PARAM}:{self.sid}:pages", 1, "")
        r = self.m.match_session_prefix(_PARAM, self.sid, [1, 2, 3])
        self.assertEqual(r["matched_count"], 1)

    def test_session_page_count_field(self):
        self._w([1, 2, 3])
        r = self.m.match_session_prefix(_PARAM, self.sid, [1, 2])
        self.assertEqual(r["session_page_count"], 3)

    # ---- 截断 ----

    def test_truncate_partial_match(self):
        self._w([10, 20, 30, 40])
        r = self.m.match_session_prefix(
            _PARAM, self.sid, [10, 20, 99], truncate_mismatch=True
        )
        self.assertTrue(r["truncated"])
        self.assertEqual(r["matched_count"], 2)
        self.assertEqual(self._raw(), ["10", "20"])

    def test_truncate_to_zero(self):
        self._w([1, 2, 3])
        r = self.m.match_session_prefix(
            _PARAM, self.sid, [99], truncate_mismatch=True
        )
        self.assertEqual(r["matched_count"], 0)
        self.assertTrue(r["truncated"])
        self.assertEqual(self._raw(), [])

    def test_no_truncate_when_fully_matched(self):
        self._w([1, 2, 3])
        r = self.m.match_session_prefix(
            _PARAM, self.sid, [1, 2, 3], truncate_mismatch=True
        )
        self.assertFalse(r["truncated"])

    def test_truncate_updates_total_len(self):
        self._w([5, 6, 7, 8])
        r = self.m.match_session_prefix(
            _PARAM, self.sid, [5, 6, 99], truncate_mismatch=True
        )
        expected_total = 2 * self.ps   # matched_count=2
        self.assertEqual(r["total_len"], expected_total)
        meta = self.m._r.hget(f"{_PX}:sess:{_PARAM}:{self.sid}:meta", "total_len")
        self.assertEqual(int(meta), expected_total)

    def test_truncate_cleans_psids(self):
        pids = [100, 101, 102, 103]
        self._w(pids)
        r = self.m._r
        for p in pids:
            r.sadd(f"{_PX}:page:{_PARAM}:{p}:sids", self.sid)
        # 前 2 页匹配，后 2 页截断
        self.m.match_session_prefix(
            _PARAM, self.sid, [100, 101, 999], truncate_mismatch=True
        )
        self.assertIn(self.sid,    r.smembers(f"{_PX}:page:{_PARAM}:100:sids"))
        self.assertIn(self.sid,    r.smembers(f"{_PX}:page:{_PARAM}:101:sids"))
        self.assertNotIn(self.sid, r.smembers(f"{_PX}:page:{_PARAM}:102:sids"))
        self.assertNotIn(self.sid, r.smembers(f"{_PX}:page:{_PARAM}:103:sids"))

    def test_truncate_zero_cleans_all_psids(self):
        pids = [200, 201]
        self._w(pids)
        r = self.m._r
        for p in pids:
            r.sadd(f"{_PX}:page:{_PARAM}:{p}:sids", self.sid)
        self.m.match_session_prefix(
            _PARAM, self.sid, [999], truncate_mismatch=True
        )
        for p in pids:
            self.assertNotIn(self.sid, r.smembers(f"{_PX}:page:{_PARAM}:{p}:sids"))

    # ---- running 锁联动 ----

    def test_external_running_lock_with_truncate(self):
        """外部持锁后调用 match_session_prefix(truncate_mismatch=True)；
        running 锁应由外部持有，截断正常执行。"""
        self._w([1, 2, 3])
        ow = "trunc-owner"
        acquired = _running_lifecycle(self.m, "acquire", self.sid, ow)
        self.assertTrue(acquired)
        r = self.m.match_session_prefix(
            _PARAM, self.sid, [1, 2, 9],
            truncate_mismatch=True,
        )
        self.assertEqual(r["matched_count"], 2)
        self.assertTrue(r["truncated"])
        # running 锁仍由外部持有
        self.assertTrue(self.m.is_session_running(self.sid))
        _running_lifecycle(self.m, "release", self.sid, ow)

    def test_external_running_lock_no_truncate(self):
        """外部持锁不截断情况下， match_session_prefix 正常执行，锁状态由外部控制。"""
        self._w([1, 2])
        ow = "peek-owner"
        acquired = _running_lifecycle(self.m, "acquire", self.sid, ow)
        self.assertTrue(acquired)
        r = self.m.match_session_prefix(
            _PARAM, self.sid, [1, 2],
        )
        self.assertEqual(r["matched_count"], 2)
        # running 锁仍由外部持有
        self.assertTrue(self.m.is_session_running(self.sid))
        _running_lifecycle(self.m, "release", self.sid, ow)

    def test_no_running_lock_still_works(self):
        """未持锁情况下， match_session_prefix 仍可正常执行（只读不写时无需锁）。"""
        self._w([1])
        r = self.m.match_session_prefix(_PARAM, self.sid, [1])
        self.assertTrue(r["exists"])
        self.assertEqual(r["matched_count"], 1)
        self.assertNotIn("running_acquired", r, "running_acquired 字段应已从返回字典中移除")

    def test_candidate_invalid_at_default_minus1(self):
        """不启用 check_candidate_groups 时，candidate_invalid_at 始终为 -1。"""
        self._w([1, 2, 3])
        r = self.m.match_session_prefix(_PARAM, self.sid, [1, 2, 3])
        self.assertEqual(r["candidate_invalid_at"], -1)


# ===========================================================================
# 3b. match_session_prefix — Candidate Groups 二次校验
# ===========================================================================

class TestMatchSessionPrefixCandidateGroups(unittest.TestCase):
    """验证 match_session_prefix 的 check_candidate_groups=True 行为。

    场景矩阵：
      1. 所有 page 均满足 candidate_groups → candidate_invalid_at=-1，matched_count 不变。
      2. 中间某 page 无 provider → 截断到该 page 位置，candidate_invalid_at=该索引。
      3. 第 0 页无 provider → matched_count=0，candidate_invalid_at=0。
      4. 无 candidate_groups → 不做二次校验，candidate_invalid_at=-1。
      5. check_candidate_groups=True：调用方在外部先持有 running 锁，验证锁持有期间
         返回结果满足 candidate_groups（TOCTOU 防护验证）。
      6. multi-lid group：只有当组内所有 lid 都有 provider 时才算满足。
      7. 多 group 备选：第一组不满足但第二组满足时，page 仍视为有效。
      8. 与 evict_pages 并发竞争：外部 running 锁持有期间 evict 应被阻止。
    """

    def setUp(self):
        self.m   = _mgr()
        _flush(self.m._r)
        self.sid = f"sess-cg-{uuid.uuid4().hex[:8]}"
        self.ps  = 8
        self.ip  = "10.10.0.1"
        self.port = 9001

    def _ip_port(self):
        return f"{self.ip}:{self.port}"

    def _w(self, pids):
        """向 session 写入 page_ids。"""
        self.m.update_session_pages(_PARAM, self.sid, self.ps, pids)

    def _publish(self, pids, lid=None, ip=None, port=None):
        """发布副本（不写 session）。"""
        ip   = ip   or self.ip
        port = port or self.port
        lid  = lid  or self._lid
        self.m.publish_pages_complete(_PARAM, ip, port, lid, pids)

    def _setup_single_lid(self, page_ids):
        """
        准备单 layout 环境，向 session 写入 page_ids 并发布所有 page 副本。
        返回 lid。
        """
        lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[lid]])
        self._lid = lid
        self._w(page_ids)
        self._publish(page_ids)
        return lid

    # ------------------------------------------------------------------
    # 场景 1：所有 page 均满足
    # ------------------------------------------------------------------

    def test_all_pages_satisfy_candidate_groups(self):
        """所有匹配 page 都有 provider → candidate_invalid_at=-1，matched_count 不变。"""
        pids = [10, 11, 12, 13]
        self._setup_single_lid(pids)
        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids, check_candidate_groups=True
        )
        self.assertTrue(r["exists"])
        self.assertEqual(r["matched_count"],        len(pids))
        self.assertEqual(r["matched_page_ids"],     pids)
        self.assertEqual(r["candidate_invalid_at"], -1)

    def test_global_page_prefix_ignores_session_chain(self):
        """全局内容匹配只依赖 provider，session 中的陈旧映射不得参与。"""
        lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[lid]])
        self._lid = lid
        self._w([999, 998])
        self._publish([10, 11, 12])

        r = self.m.match_global_page_prefix(_PARAM, [10, 11, 12])
        self.assertEqual(r["matched_count"], 3)
        self.assertEqual(r["matched_page_ids"], [10, 11, 12])
        self.assertEqual(r["candidate_invalid_at"], -1)

    def test_global_page_prefix_stops_at_first_missing_provider(self):
        """内容页前缀必须连续，第一个无完整 candidate provider 的页立即截断。"""
        lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[lid]])
        self._lid = lid
        self._publish([20, 21, 23])

        r = self.m.match_global_page_prefix(_PARAM, [20, 21, 22, 23])
        self.assertEqual(r["matched_count"], 2)
        self.assertEqual(r["matched_page_ids"], [20, 21])
        self.assertEqual(r["candidate_invalid_at"], 2)

    # ------------------------------------------------------------------
    # 场景 2：中间某 page 无 provider
    # ------------------------------------------------------------------

    def test_middle_page_missing_provider_truncates(self):
        """page[2] 无 provider → matched_count=2，candidate_invalid_at=2。"""
        pids = [20, 21, 22, 23]
        lid  = self._setup_single_lid(pids)
        # 手动删除 page 22 的 cprov，模拟已被驱逐
        self.m._r.srem(f"{_PX}:page:{_PARAM}:22:{lid}:cprov", self._ip_port())

        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids, check_candidate_groups=True
        )
        self.assertEqual(r["matched_count"],        2)
        self.assertEqual(r["matched_page_ids"],     [20, 21])
        self.assertEqual(r["candidate_invalid_at"], 2)

    # ------------------------------------------------------------------
    # 场景 3：第 0 页无 provider
    # ------------------------------------------------------------------

    def test_first_page_missing_provider_gives_zero(self):
        """page[0] 无 provider → matched_count=0，candidate_invalid_at=0。"""
        pids = [30, 31, 32]
        lid  = self._setup_single_lid(pids)
        # 删除 page 30 的副本
        self.m._r.srem(f"{_PX}:page:{_PARAM}:30:{lid}:cprov", self._ip_port())

        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids, check_candidate_groups=True
        )
        self.assertEqual(r["matched_count"],        0)
        self.assertEqual(r["matched_page_ids"],     [])
        self.assertEqual(r["candidate_invalid_at"], 0)

    # ------------------------------------------------------------------
    # 场景 4：无 candidate_groups → 跳过二次校验
    # ------------------------------------------------------------------

    def test_no_candidate_groups_skips_check(self):
        """未设置 candidate_groups → check_candidate_groups 不影响结果。"""
        lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        # 不调用 set_layout_candidate_groups
        self._lid = lid
        pids = [40, 41]
        self._w(pids)
        self._publish(pids)

        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids, check_candidate_groups=True
        )
        # candidate_groups 为空，不做校验，所有 page 视为有效
        self.assertEqual(r["matched_count"],        len(pids))
        self.assertEqual(r["candidate_invalid_at"], -1)

    # ------------------------------------------------------------------
    # 场景 5：check_candidate_groups=True，外部先持锁再调用
    # ------------------------------------------------------------------

    def test_external_lock_with_candidate_check(self):
        """调用方外部先持有 running 锁，再调用 check_candidate_groups=True；
        锁内 provider 状态不变，返回结果应全部满足 candidate_groups。"""
        pids = [50, 51, 52]
        self._setup_single_lid(pids)
        owner = "cg-check-owner"

        acquired = _running_lifecycle(self.m, "acquire", self.sid, owner)
        self.assertTrue(acquired, "应成功获取 running 锁")
        try:
            r = self.m.match_session_prefix(
                _PARAM, self.sid, pids,
                check_candidate_groups=True,
            )
            self.assertEqual(r["matched_count"], len(pids),
                             "持锁期间 provider 未变，matched_count 应不变")
            self.assertEqual(r["candidate_invalid_at"], -1)
            # 锁应仍由外部持有
            self.assertTrue(self.m.is_session_running(self.sid))
        finally:
            _running_lifecycle(self.m, "release", self.sid, owner)

    # ------------------------------------------------------------------
    # 场景 6：multi-lid group（所有 lid 都需有 provider）
    # ------------------------------------------------------------------

    def test_multi_lid_group_all_lids_required(self):
        """candidate_groups=[["lid_a","lid_b"]]，只有 lid_a 有 provider，
        组不满足 → matched_count 截断到 0（第 0 页就不满足）。"""
        lid_a = self.m.register_layout(_PARAM, [_make_layout(page_size=8)])
        lid_b = self.m.register_layout(_PARAM, [_make_layout(page_size=16)])
        # group 要求 lid_a 和 lid_b 同时有 provider
        self.m.set_layout_candidate_groups(_PARAM, [[lid_a, lid_b]])
        self._lid = lid_a

        pids = [60, 61]
        self._w(pids)
        # 只发布 lid_a 的 provider，不发布 lid_b
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, lid_a, pids)

        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids, check_candidate_groups=True
        )
        # lid_b 缺 provider → 第 0 页就不满足 → matched_count=0；字面链仍完整。
        self.assertEqual(r["matched_count"],        0)
        self.assertEqual(r["candidate_invalid_at"], 0)

    def test_multi_lid_group_both_lids_present(self):
        """candidate_groups=[["lid_a","lid_b"]]，两个 lid 都有 provider → 全部满足。"""
        lid_a = self.m.register_layout(_PARAM, [_make_layout(page_size=8)])
        lid_b = self.m.register_layout(_PARAM, [_make_layout(page_size=16)])
        self.m.set_layout_candidate_groups(_PARAM, [[lid_a, lid_b]])
        self._lid = lid_a

        pids = [70, 71]
        self._w(pids)
        # 两个 lid 都发布
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, lid_a, pids)
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, lid_b, pids)

        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids, check_candidate_groups=True
        )
        self.assertEqual(r["matched_count"],        len(pids))
        self.assertEqual(r["candidate_invalid_at"], -1)

    # ------------------------------------------------------------------
    # 场景 7：多 group 备选 — 第一组不满足但第二组满足
    # ------------------------------------------------------------------

    def test_fallback_group_satisfies(self):
        """candidate_groups=[["lid_a","lid_b"], ["lid_c"]]，
        只有 lid_c 有 provider → 第二组满足 → page 视为有效。"""
        lid_a = self.m.register_layout(_PARAM, [_make_layout(page_size=8)])
        lid_b = self.m.register_layout(_PARAM, [_make_layout(page_size=16)])
        lid_c = self.m.register_layout(_PARAM, [_make_layout(page_size=32)])
        # 三个 lid 都注册后设置候选组
        self.m.set_layout_candidate_groups(_PARAM, [[lid_a, lid_b], [lid_c]])
        self._lid = lid_c

        pids = [80, 81]
        self._w(pids)
        # 只发布 lid_c 的 provider（lid_a/lid_b 没有），备选组满足
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, lid_c, pids)

        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids, check_candidate_groups=True
        )
        self.assertEqual(r["matched_count"],        len(pids))
        self.assertEqual(r["candidate_invalid_at"], -1)

    def test_neither_group_satisfies(self):
        """candidate_groups=[["lid_a"], ["lid_b"]]，两组都没有 provider → 截断到 0。"""
        lid_a = self.m.register_layout(_PARAM, [_make_layout(page_size=8)])
        lid_b = self.m.register_layout(_PARAM, [_make_layout(page_size=16)])
        self.m.set_layout_candidate_groups(_PARAM, [[lid_a], [lid_b]])
        # 不发布任何副本
        self._lid = lid_a

        pids = [90, 91]
        self._w(pids)

        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids, check_candidate_groups=True
        )
        self.assertEqual(r["matched_count"],        0)
        self.assertEqual(r["candidate_invalid_at"], 0)

    # ------------------------------------------------------------------
    # 场景 8：与 evict_pages 并发竞争 — running 锁期间 evict 被阻止
    # ------------------------------------------------------------------

    def test_evict_blocked_by_running_during_candidate_check(self):
        """外部先持锁再调 match_session_prefix(check_candidate_groups=True)；
        持锁期间 evict_pages 应被阻止，送回后驱逐应成功。

        步骤：
          1. 发布 page 副本，另备一个 provider 保证保护层 3 可驱逐。
          2. 外部获取 running 锁，调用 match_session_prefix（做 candidate 检查）。
          3. 持锁期间尝试 evict，因 running key 存在应被阻止。
          4. 结果：evicted 列表不含关联 page，cprov 完整。
        """
        lid  = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[lid]])
        self._lid = lid

        pids = [100, 101, 102]
        self._w(pids)
        # page → sids 反向索引（evict_pages 需要它来检测 running key）
        for p in pids:
            self.m._r.sadd(f"{_PX}:page:{_PARAM}:{p}:sids", self.sid)
        # 单副本：仅 self.ip 持有。running 语义为"保留最后一套完整 candidate
        # group"——单副本时驱逐它会破坏最后一套，因此 running 期间应被跳过。
        # （若发布双副本，running 时驱逐冗余副本是被允许的，无法验证保护。）
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, lid, pids)

        owner = "cg-evict-race-owner"
        # 外部获取 running 锁，再调用 match_session_prefix
        acquired = _running_lifecycle(self.m, "acquire", self.sid, owner)
        self.assertTrue(acquired)
        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids,
            check_candidate_groups=True,
        )
        self.assertEqual(r["matched_count"],        len(pids))
        self.assertEqual(r["candidate_invalid_at"], -1)

        # 持锁期间：尝试从 self.ip 驱逐 pids（running 锁存在，应被跳过）
        evicted = self.m.evict_pages(
            _PARAM, self.ip, self.port, pids,
            need_evict_count=len(pids),
            layout_ids=[lid],
        )
        # running key 存在 → evict_pages 应跳过所有 page
        for p in pids:
            self.assertNotIn(
                p, evicted,
                msg=f"page {p} 在 running 锁期间被驱逐（应被保护）",
            )
            # cprov 中仍应包含 self.ip:self.port
            cprov = self.m._r.smembers(
                f"{_PX}:page:{_PARAM}:{p}:{lid}:cprov"
            )
            self.assertIn(
                self._ip_port(), cprov,
                msg=f"page {p} 的 {self._ip_port()} cprov 在 running 锁期间被移除",
            )

        # 释放 running 锁后驱逐应成功
        _running_lifecycle(self.m, "release", self.sid, owner)
        evicted2 = self.m.evict_pages(
            _PARAM, self.ip, self.port, pids,
            need_evict_count=len(pids),
            layout_ids=[lid],
        )
        self.assertGreater(len(evicted2), 0, "释放 running 锁后应能成功驱逐")

    # ------------------------------------------------------------------
    # 场景 9：check_candidate_groups 与 truncate_mismatch 联合使用
    # ------------------------------------------------------------------

    def test_check_and_truncate_combined(self):
        """check_candidate_groups=True + truncate_mismatch=True：
        先按字面前缀匹配，再 candidate 校验截断，再写回 session。

        page[0..1] 字面匹配但 page[1] 无 provider → candidate 截断至 1，
        再 truncate_mismatch 把 session 截断至 1 页。
        """
        pids = [110, 111, 112]
        lid  = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[lid]])
        self._lid = lid
        self._w(pids)
        # page 110、112 有副本，page 111 无副本
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, lid, [110, 112])

        owner = "cg-trunc-owner"
        acquired = _running_lifecycle(self.m, "acquire", self.sid, owner)
        self.assertTrue(acquired)
        r = self.m.match_session_prefix(
            _PARAM, self.sid, pids,
            check_candidate_groups=True,
            truncate_mismatch=True,
        )
        # candidate 校验：page[1]=111 无 provider → matched_count=1
        self.assertEqual(r["matched_count"],        1)
        self.assertEqual(r["matched_page_ids"],     [110])
        self.assertEqual(r["candidate_invalid_at"], 1)
        # truncate_mismatch 截断：session list 应只剩 1 项
        raw = self.m._r.lrange(
            f"{_PX}:sess:{_PARAM}:{self.sid}:pages", 0, -1
        )
        self.assertEqual(raw, ["110"])
        self.assertTrue(r["truncated"])
        _running_lifecycle(self.m, "release", self.sid, owner)

    # ------------------------------------------------------------------
    # 场景 10：并发 match（candidate check）与 evict 多轮压力测试
    # ------------------------------------------------------------------

    def test_concurrent_candidate_check_vs_evict(self):
        """多线程：一批线程持续 match（含 candidate 检查 + running 锁），
        另一批线程持续 evict。
        验证 running 锁存在时 evict 不得破坏最后一套完整 candidate group
        （cprov 在持锁期间不应变空）。

        原理（session 级 running 锁 + 保留一套语义）：
          - evict_pages 的 Lua 在 running 时只允许删除冗余副本：删除后必须仍有
            一组完整 candidate group（本例单 lid 组 → cprov 不能变空）。
          - 因此持锁期间 cprov 可能从 {ip, ip2} 缩小到 {ip2}（冗余副本被回收），
            但绝不会变成空集——最后一套完整副本始终受保护。
          - 测试在持锁区间内读取 cprov 快照，验证任一关联 page 的 cprov 非空。
        """
        lid    = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        ip2    = "10.10.0.3"
        port2  = 9003
        self.m.set_layout_candidate_groups(_PARAM, [[lid]])
        self._lid = lid

        pids = list(range(120, 128))
        self._w(pids)
        for p in pids:
            self.m._r.sadd(f"{_PX}:page:{_PARAM}:{p}:sids", self.sid)
        # ip2 是常驻 provider（evictor 只从 self.ip 驱逐，从不动 ip2），
        # 保证"最后一套完整副本"始终由 ip2 兜底，可稳定断言 cprov 非空。
        self.m.publish_pages_complete(_PARAM, self.ip, self.port,  lid, pids)
        self.m.publish_pages_complete(_PARAM, ip2, port2, lid, pids)

        errors   = []
        ROUNDS   = 15
        MATCHERS = 3
        EVICTORS = 2
        barrier  = threading.Barrier(MATCHERS + EVICTORS)

        def _cprov_snapshot() -> dict:
            """批量读取 pids 的 cprov 集合快照。"""
            pipe = self.m._r.pipeline(transaction=False)
            for p in pids:
                pipe.smembers(f"{_PX}:page:{_PARAM}:{p}:{lid}:cprov")
            return dict(zip(pids, pipe.execute()))

        def _matcher(idx):
            owner = f"match-owner-{idx}"
            barrier.wait()
            for _ in range(ROUNDS):
                # 多 owner 模式：acquire 始终成功，各 matcher 同时持有各自的锁
                _running_lifecycle(self.m, "acquire", self.sid, owner)
                try:
                    self.m.match_session_prefix(
                        _PARAM, self.sid, pids,
                        check_candidate_groups=True,
                    )
                    # 持锁区间内：读取快照，验证最后一套完整副本未被破坏
                    # （单 lid 组 → cprov 不应变空）。
                    snap = _cprov_snapshot()
                    for p in pids:
                        if not snap[p]:
                            errors.append(
                                f"matcher={idx} page={p} "
                                f"cprov 在 running 锁期间变空（最后一套完整副本被破坏）"
                            )
                finally:
                    _running_lifecycle(self.m, "release", self.sid, owner)
                time.sleep(0.001)

        def _evictor():
            barrier.wait()
            for _ in range(ROUNDS * 2):
                evicted = self.m.evict_pages(
                    _PARAM, self.ip, self.port, pids,
                    need_evict_count=4,
                    layout_ids=[lid],
                )
                # 被驱逐的 page 重新 publish，保持测试持续
                # 先恢复 sids，再 publish，减少 sids 为空的竞争窗口
                if evicted:
                    for p in evicted:
                        self.m._r.sadd(
                            f"{_PX}:page:{_PARAM}:{p}:sids", self.sid
                        )
                    self.m.publish_pages_complete(
                        _PARAM, self.ip, self.port, lid, evicted
                    )
                time.sleep(0.001)

        threads = (
            [threading.Thread(target=_matcher, args=(i,)) for i in range(MATCHERS)] +
            [threading.Thread(target=_evictor) for _ in range(EVICTORS)]
        )
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [], "\n".join(errors[:5]))  # 只打印前 5 条


# ===========================================================================
# 4. Page 副本管理
# ===========================================================================

class TestPublishComplete(unittest.TestCase):
    """publish_pages_complete 基础行为测试。"""

    def setUp(self):
        self.m    = _mgr()
        _flush(self.m._r)
        self.ip   = "10.0.0.1"
        self.port = 7001
        self.lid  = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])

    def _ip_port(self):
        return f"{self.ip}:{self.port}"

    def test_adds_cprov(self):
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, self.lid, [0, 1])
        r = self.m._r
        for pid in [0, 1]:
            self.assertIn(
                self._ip_port(),
                r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov"),
            )

    def test_adds_plids(self):
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, self.lid, [0])
        self.assertIn(
            self.lid,
            self.m._r.smembers(f"{_PX}:page:{_PARAM}:0:lids"),
        )

    def test_with_session_creates_session_info(self):
        sid = f"s-cpub-{uuid.uuid4().hex[:8]}"
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [5, 6, 7],
            session_id=sid, page_size=16, start_len=-1,
        )
        info = self.m.get_session_info(_PARAM, sid)
        self.assertTrue(info["exists"])
        self.assertEqual(info["page_ids"], [5, 6, 7])

    def test_with_session_adds_psids(self):
        sid = f"s-psid-{uuid.uuid4().hex[:8]}"
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [10, 11],
            session_id=sid, page_size=16, start_len=-1,
        )
        r = self.m._r
        for pid in [10, 11]:
            self.assertIn(sid, r.smembers(f"{_PX}:page:{_PARAM}:{pid}:sids"))

    def test_with_session_start_len_overwrite(self):
        """start_len 指定时应覆盖对应位置而非追加。"""
        sid = f"s-sl-{uuid.uuid4().hex[:8]}"
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2, 3],
            session_id=sid, page_size=16, start_len=-1,
        )
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [9, 8],
            session_id=sid, page_size=16, start_len=0,
        )
        info = self.m.get_session_info(_PARAM, sid)
        self.assertEqual(info["page_ids"][:2], [9, 8])
        self.assertEqual(info["page_ids"][2],  3)

    def test_clear_page_ids_without_session_raises(self):
        """clear_page_ids 仅由 session 写回路径消费；无 session 时必须报错，

        否则纯 SADD 分支会静默忽略它，Redis 里的反向引用永远残留。"""
        with self.assertRaises(ValueError):
            self.m.publish_pages_complete(
                _PARAM, self.ip, self.port, self.lid, [20, 21],
                clear_page_ids=[999],
            )

    def test_clear_page_ids_longer_than_page_ids_raises(self):
        with self.assertRaises(ValueError):
            self.m.publish_pages_complete(
                _PARAM, self.ip, self.port, self.lid, [20],
                session_id="s-x", page_size=16, start_len=-1,
                clear_page_ids=[1, 2],
            )

    def test_clear_page_ids_drops_stale_reverse_reference(self):
        """带 session publish 时，clear_page_ids 应移除旧 COW page 的反向引用。"""
        r = self.m._r
        sid = f"s-clr-{uuid.uuid4().hex[:8]}"
        old_pid, new_pid = 30, 31
        # 先把 old_pid 作为该 session 的一页发布（建立反向引用 sids/cprov/plids）。
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [old_pid],
            session_id=sid, page_size=16, start_len=-1,
        )
        old_sids = f"{_PX}:page:{_PARAM}:{old_pid}:sids"
        old_cprov = f"{_PX}:page:{_PARAM}:{old_pid}:{self.lid}:cprov"
        self.assertIn(sid, r.smembers(old_sids))
        self.assertIn(self._ip_port(), r.smembers(old_cprov))

        # COW：new_pid 覆盖 old_pid 在 session 中的位置，并请求清理 old_pid。
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [new_pid],
            session_id=sid, page_size=16, start_len=0,
            clear_page_ids=[old_pid],
        )
        # 本 session 对 old_pid 的反向引用已移除；唯一引用者消失后 cprov 也被清空。
        self.assertNotIn(sid, r.smembers(old_sids))
        self.assertNotIn(self._ip_port(), r.smembers(old_cprov))

class TestPublishCompleteEndLen(unittest.TestCase):
    """publish_pages_complete 中 end_len 正确性测试。

    修复背景：原实现 end_len 参数完全未被使用，Lua 覆盖路径用
    ``(page_idx+1)*page_size`` 推算 total_len，最后一页不满时会高估。
    修复后：Python 侧计算 actual_end_len 并通过 ARGV[8]=page_end_token 传入 Lua。
    """

    def setUp(self):
        self.m    = _mgr()
        _flush(self.m._r)
        self.ip   = "10.0.0.20"
        self.port = 7020
        self.lid  = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])
        self.ps   = 16  # 与 _DEFAULT_LAYOUT 的 page_size 一致

    # ------------------------------------------------------------------
    # 场景 1：end_len == -1（默认推算，行为不变）
    # ------------------------------------------------------------------

    def test_end_len_minus1_append_total_len(self):
        """start_len=-1, end_len=-1（追加路径）：total_len 应等于追加页数 × page_size。"""
        sid = f"s-el0-{uuid.uuid4().hex[:8]}"
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2, 3],
            session_id=sid, page_size=self.ps, start_len=-1, end_len=-1,
        )
        info = self.m.get_session_info(_PARAM, sid)
        self.assertEqual(info["total_len"], 3 * self.ps)

    def test_end_len_minus1_overwrite_inferred(self):
        """start_len=0, end_len=-1（覆盖路径，end_len 由 page_ids 推算）：
        total_len 应等于 start_len + len(page_ids) * page_size。"""
        sid = f"s-el1-{uuid.uuid4().hex[:8]}"
        # 先写 3 页
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2, 3],
            session_id=sid, page_size=self.ps, start_len=-1,
        )
        # 从头覆盖 2 页，end_len=-1 推算为 0 + 2*ps = 32
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [9, 8],
            session_id=sid, page_size=self.ps, start_len=0, end_len=-1,
        )
        info = self.m.get_session_info(_PARAM, sid)
        # total_len = max(3*ps, 2*ps) = 3*ps（原有值更大，不应减小）
        self.assertEqual(info["total_len"], 3 * self.ps)
        self.assertEqual(info["page_ids"][:2], [9, 8])
        self.assertEqual(info["page_ids"][2],  3)

    # ------------------------------------------------------------------
    # 场景 2：end_len 精确传入（核心修复场景）
    # ------------------------------------------------------------------

    def test_end_len_exact_all_full_pages(self):
        """end_len = start_len + N*page_size（所有页满页）：
        与 end_len=-1 推算结果一致，total_len 应相同。"""
        sid = f"s-el2-{uuid.uuid4().hex[:8]}"
        # 先写 5 页建立 baseline
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2, 3, 4, 5],
            session_id=sid, page_size=self.ps, start_len=-1,
        )
        n = 3
        start = 0
        end_explicit = start + n * self.ps   # 0 + 3*16 = 48（满页）
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [9, 8, 7],
            session_id=sid, page_size=self.ps,
            start_len=start, end_len=end_explicit,
        )
        info = self.m.get_session_info(_PARAM, sid)
        # total_len = max(5*ps, end_explicit) = 5*ps
        self.assertEqual(info["total_len"], 5 * self.ps)
        self.assertEqual(info["page_ids"][:3], [9, 8, 7])

    def test_end_len_partial_last_page(self):
        """end_len < start_len + N*page_size（最后一页不满）：
        total_len 应等于 end_len，而非 start_len + N*page_size（修复前的高估值）。"""
        sid = f"s-el3-{uuid.uuid4().hex[:8]}"
        # 先建立 3 页 session
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2, 3],
            session_id=sid, page_size=self.ps, start_len=-1,
        )
        # 覆盖：3 页，最后一页只有 6 个 token（不满 16）
        # start=0, end_len = 0 + 2*16 + 6 = 38（< 3*16 = 48）
        partial_end = 2 * self.ps + 6  # = 38
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [7, 8, 9],
            session_id=sid, page_size=self.ps,
            start_len=0, end_len=partial_end,
        )
        info = self.m.get_session_info(_PARAM, sid)
        # 修复前：total_len = max(3*16, 3*16) = 48（高估 10）
        # 修复后：total_len = max(3*16, 38) = 48，但覆盖后旧 total 是 3*ps=48，max 仍为 48
        # 需要用 start_len > 0 的情形来凸显差异，下一个用例专门测这个
        self.assertEqual(info["page_ids"][:3], [7, 8, 9])

    def test_end_len_partial_last_page_smaller_than_old_total(self):
        """end_len 比旧 total_len 小时，total_len 不应减小（仅增不减语义）。"""
        sid = f"s-el4-{uuid.uuid4().hex[:8]}"
        # 先写 4 页，total_len = 64
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2, 3, 4],
            session_id=sid, page_size=self.ps, start_len=-1,
        )
        # 从索引 0 覆盖 2 页，end_len=28（< 64），total_len 不应减小
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [9, 8],
            session_id=sid, page_size=self.ps,
            start_len=0, end_len=28,
        )
        info = self.m.get_session_info(_PARAM, sid)
        self.assertEqual(info["total_len"], 4 * self.ps)  # 应保持 64

    def test_end_len_extends_total_len(self):
        """end_len > 旧 total_len 时，total_len 应更新为 end_len。"""
        sid = f"s-el5-{uuid.uuid4().hex[:8]}"
        # 先写 2 页，total_len = 32
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2],
            session_id=sid, page_size=self.ps, start_len=-1,
        )
        # 追加 2 页，显式指定 end_len=64
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [3, 4],
            session_id=sid, page_size=self.ps,
            start_len=2 * self.ps, end_len=4 * self.ps,
        )
        info = self.m.get_session_info(_PARAM, sid)
        self.assertEqual(info["total_len"], 4 * self.ps)
        self.assertEqual(info["page_ids"], [1, 2, 3, 4])

    def test_end_len_partial_extending_total(self):
        """关键场景：end_len = start_len + (N-1)*page_size + partial_tokens
        最后一页不满，但 end_len > 旧 total_len，total_len 应等于 end_len（精确值）。

        修复前：Lua 用 (page_idx+1)*page_size = start_len + N*page_size 高估。
        修复后：total_len = end_len，精确反映实际写入长度。
        """
        sid = f"s-el6-{uuid.uuid4().hex[:8]}"
        # 先写 2 页，total_len = 32
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2],
            session_id=sid, page_size=self.ps, start_len=-1,
        )
        # 从 start=32 追加 2 页，但最后一页只写了 7 个 token
        # end_len = 32 + 16 + 7 = 55（不满页）
        # 修复前 Lua 会算成 32 + 2*16 = 64，高估 9
        partial_end = 2 * self.ps + self.ps + 7   # = 55
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [3, 4],
            session_id=sid, page_size=self.ps,
            start_len=2 * self.ps, end_len=partial_end,
        )
        info = self.m.get_session_info(_PARAM, sid)
        self.assertEqual(
            info["total_len"], partial_end,
            msg=f"total_len 期望 {partial_end}（精确 end_len），实际 {info['total_len']}，"
                f"可能使用了旧的高估逻辑 {2*self.ps + 2*self.ps}",
        )
        self.assertEqual(info["page_ids"], [1, 2, 3, 4])

    def test_end_len_single_page_partial(self):
        """单页不满的情形：page_ids=[p]，end_len = start_len + partial_tokens。"""
        sid = f"s-el7-{uuid.uuid4().hex[:8]}"
        # 先写 3 页
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2, 3],
            session_id=sid, page_size=self.ps, start_len=-1,
        )
        # 从 start=48 追加单页，仅 5 个 token
        # end_len = 48 + 5 = 53（< 48 + 16 = 64）
        partial_end = 3 * self.ps + 5  # = 53
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [4],
            session_id=sid, page_size=self.ps,
            start_len=3 * self.ps, end_len=partial_end,
        )
        info = self.m.get_session_info(_PARAM, sid)
        self.assertEqual(info["total_len"], partial_end)
        self.assertEqual(info["page_ids"], [1, 2, 3, 4])

    def test_end_len_no_session_ignored(self):
        """无 session 写回路径下，end_len 对 cprov/plids 无影响（应正常发布）。"""
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [100, 101],
            end_len=100,   # 无 session，此参数应被忽略，不报错
        )
        r = self.m._r
        ip_port = f"{self.ip}:{self.port}"
        for pid in [100, 101]:
            self.assertIn(ip_port, r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov"))

    def test_end_len_multi_page_middle_pages_use_full_page(self):
        """多页写入时，非末页的 page_end_token 应按满页计算，不影响中间页的 total_len 推算。"""
        sid = f"s-el8-{uuid.uuid4().hex[:8]}"
        # start=0, 写 4 页，最后一页不满：end_len = 3*ps + 10 = 58
        partial_end = 3 * self.ps + 10  # = 58
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [1, 2, 3, 4],
            session_id=sid, page_size=self.ps,
            start_len=0, end_len=partial_end,
        )
        info = self.m.get_session_info(_PARAM, sid)
        # 修复后 total_len = partial_end = 58，而非 4*ps = 64
        self.assertEqual(info["total_len"], partial_end)
        self.assertEqual(info["page_ids"], [1, 2, 3, 4])

    def test_end_len_psids_correct_with_explicit_end(self):
        """end_len 显式传入时，psids 反向索引仍应正确写入。"""
        sid = f"s-el9-{uuid.uuid4().hex[:8]}"
        pids = [200, 201, 202]
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, pids,
            session_id=sid, page_size=self.ps,
            start_len=0, end_len=2 * self.ps + 8,  # 最后一页不满
        )
        r = self.m._r
        for pid in pids:
            self.assertIn(sid, r.smembers(f"{_PX}:page:{_PARAM}:{pid}:sids"))


class TestGetPageProviders(unittest.TestCase):
    """get_page_providers 测试：基础查询、锁获取、multi-lid group。"""

    def setUp(self):
        self.m    = _mgr()
        _flush(self.m._r)
        self.ip   = "10.0.0.3"
        self.port = 7003
        self.lid  = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, self.lid, [0, 1, 2])

    def _ip_port(self):
        return f"{self.ip}:{self.port}"

    def test_basic_query(self):
        result = self.m.get_page_providers(_PARAM, [0, 1, 2])
        for pid in [0, 1, 2]:
            self.assertIsNotNone(result[pid])
            self.assertEqual(result[pid]["ip_port"], self._ip_port())
            self.assertEqual(result[pid]["lid"],     self.lid)

    def test_no_provider_returns_none(self):
        result = self.m.get_page_providers(_PARAM, [99])
        self.assertIsNone(result[99])

    def test_fresh_page_id_cannot_select_an_old_cached_provider(self):
        """Residual versions are isolated by immutable page identity."""
        old_page_id = 700
        new_page_id = 701
        stale_cache = ("10.0.0.9", 7009)
        current_writer = ("10.0.0.8", 7008)
        self.m.publish_pages_complete(
            _PARAM, *stale_cache, self.lid, [old_page_id]
        )
        self.m.publish_pages_complete(
            _PARAM, *current_writer, self.lid, [new_page_id]
        )

        providers = self.m.get_page_providers(
            _PARAM, [old_page_id, new_page_id]
        )
        self.assertEqual(
            providers[old_page_id]["ip_port"],
            f"{stale_cache[0]}:{stale_cache[1]}",
        )
        self.assertEqual(
            providers[new_page_id]["ip_port"],
            f"{current_writer[0]}:{current_writer[1]}",
        )

    def test_empty_input(self):
        self.assertEqual(self.m.get_page_providers(_PARAM, []), {})

    def test_acquire_lock_sets_plock(self):
        result = self.m.get_page_providers(_PARAM, [0], acquire_lock=True)
        self.assertIsNotNone(result[0])
        # plock key 应存在（引用计数 >= 1）
        # 实际 key 格式：gpmm:page:{param}:{pid}:{lid}:{ip_port}:lock
        plock_key = f"{_PX}:page:{_PARAM}:0:{self.lid}:{self._ip_port()}:lock"
        val = self.m._r.get(plock_key)
        self.assertIsNotNone(val)
        self.assertGreaterEqual(int(val), 1)
        # 释放 —— 直接传入 get_page_providers 返回的 result dict
        self.m.release_page_provider_lock(_PARAM, result)

    def test_lock_released(self):
        result = self.m.get_page_providers(_PARAM, [0], acquire_lock=True)
        # 直接传入 result dict，自动释放所有锁
        self.m.release_page_provider_lock(_PARAM, result)
        plock_key = f"{_PX}:page:{_PARAM}:0:{self.lid}:{self._ip_port()}:lock"
        val = self.m._r.get(plock_key)
        self.assertTrue(val is None or int(val) <= 0)

    def test_cross_node_group_resolves(self):
        """跨节点 candidate group：组内两个 lid 分别由不同节点持有时，应能选出
        provider（回归：旧实现因 common(∩provs)=∅ 误判整组不可用返回 None）。"""
        p = f"xnode-{uuid.uuid4().hex[:8]}"
        # 两个不同 head 切片 -> 两个不同 layout_id，落在不同节点
        lidA = self.m.register_layout(
            p, [LayoutMeta([["k"]], 16, (1,), [["h0"]], (1,), "float16", 0, -1)]
        )
        lidB = self.m.register_layout(
            p, [LayoutMeta([["k"]], 16, (1,), [["h1"]], (1,), "float16", 0, -1)]
        )
        self.m.set_layout_candidate_groups(p, [[lidA, lidB]])
        # 只有 lidA -> 不完整
        self.m.publish_pages_complete(p, "10.9.9.1", 8000, lidA, [3])
        self.assertIsNone(self.m.get_page_providers(p, [3]).get(3))
        # lidB 由另一台机器发布 -> 组覆盖齐全，应能选出 provider
        self.m.publish_pages_complete(p, "10.9.9.2", 8001, lidB, [3])
        prov = self.m.get_page_providers(p, [3]).get(3)
        self.assertIsNotNone(prov)
        self.assertEqual(set(prov["group"]), {lidA, lidB})

    def test_receiver_layout_ids_do_not_filter_complete_source_group(self):
        """receiver layout 与 source group 不同时，仍应按完整 source group 查找。

        ``layout_ids`` 描述接收端布局，不是 source candidate group 白名单；用它
        过滤 source lid 会错误丢弃本可跨节点共同覆盖完整 page 的 provider。
        """
        p = f"receiver-layout-{uuid.uuid4().hex[:8]}"
        source_lid_a = self.m.register_layout(
            p, [LayoutMeta([["k"]], 16, (1,), [["h0"]], (1,), "float16", 0, -1)]
        )
        source_lid_b = self.m.register_layout(
            p, [LayoutMeta([["k"]], 16, (1,), [["h1"]], (1,), "float16", 0, -1)]
        )
        receiver_lid = self.m.register_layout(
            p, [LayoutMeta([["k"]], 16, (1,), [["h0", "h1"]], (1,), "float16", 0, -1)]
        )
        self.m.set_layout_candidate_groups(p, [[source_lid_a, source_lid_b]])
        self.m.publish_pages_complete(p, "10.9.8.1", 8100, source_lid_a, [5])
        self.m.publish_pages_complete(p, "10.9.8.2", 8101, source_lid_b, [5])

        prov = self.m.get_page_providers(
            p, [5], layout_ids=[receiver_lid], acquire_lock=True
        )[5]
        self.assertIsNotNone(prov)
        self.assertEqual(set(prov["group"]), {source_lid_a, source_lid_b})
        self.assertEqual(
            set(prov["locked_lids"]), {source_lid_a, source_lid_b}
        )
        self.m.release_page_provider_lock(p, {5: prov})

    def test_common_provider_preferred(self):
        """单节点同时持有组内所有 lid 时，优选该公共 provider。"""
        p = f"common-{uuid.uuid4().hex[:8]}"
        lidA = self.m.register_layout(
            p, [LayoutMeta([["k"]], 16, (1,), [["h0"]], (1,), "float16", 0, -1)]
        )
        lidB = self.m.register_layout(
            p, [LayoutMeta([["k"]], 16, (1,), [["h1"]], (1,), "float16", 0, -1)]
        )
        self.m.set_layout_candidate_groups(p, [[lidA, lidB]])
        self.m.publish_pages_complete(p, "10.9.9.9", 9000, lidA, [4])
        self.m.publish_pages_complete(p, "10.9.9.9", 9000, lidB, [4])
        prov = self.m.get_page_providers(p, [4]).get(4)
        self.assertIsNotNone(prov)
        self.assertEqual(prov["ip_port"], "10.9.9.9:9000")

class TestEvictPages(unittest.TestCase):
    """evict_pages 测试。

    evict_pages 保护层 3 要求：驱逐后至少还有一组 candidate group 完整可用。
    因此 setUp 中注册两个节点，确保驱逐 self.ip 后 ip2 仍持有完整副本。
    """

    def setUp(self):
        self.m    = _mgr()
        _flush(self.m._r)
        self.ip   = "10.0.0.4"
        self.port = 7004
        # 第二个节点，保证驱逐 self.ip 后保护层 3 仍有 provider 可用
        self.ip2   = "10.0.0.40"
        self.port2 = 7040
        self.m._query_func = lambda: [
            (self.ip, self.port), (self.ip2, self.port2),
        ]
        self.m._all_nodes_query_func = self.m._query_func
        self.lid  = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])
        self.m.publish_pages_complete(_PARAM, self.ip,  self.port,  self.lid, [0, 1, 2, 3])
        self.m.publish_pages_complete(_PARAM, self.ip2, self.port2, self.lid, [0, 1, 2, 3])

    def _ip_port(self):
        return f"{self.ip}:{self.port}"

    def test_evict_basic(self):
        evicted = self.m.evict_pages(_PARAM, self.ip, self.port, [0, 1], need_evict_count=2, layout_ids=[self.lid])
        self.assertIn(0, evicted)
        self.assertIn(1, evicted)
        r = self.m._r
        self.assertNotIn(self._ip_port(), r.smembers(f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"))
        self.assertNotIn(self._ip_port(), r.smembers(f"{_PX}:page:{_PARAM}:1:{self.lid}:cprov"))

    def test_watermark_validate_only_never_selects_unique_provider(self):
        """Background demotion needs redundancy even without a running lock."""

        key = f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"
        peer = f"{self.ip2}:{self.port2}"
        self.m._r.srem(key, peer)

        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [0], 1,
                layout_ids=[self.lid],
                require_alternate_provider=True,
                validate_only=True,
            ),
            [],
        )
        self.assertIn(self._ip_port(), self.m._r.smembers(key))

        self.m.publish_pages_complete(
            _PARAM, self.ip2, self.port2, self.lid, [0])
        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [0], 1,
                layout_ids=[self.lid],
                require_alternate_provider=True,
                validate_only=True,
            ),
            [0],
        )
        # validate_only is a pure provider-topology probe.
        self.assertIn(self._ip_port(), self.m._r.smembers(key))
        self.assertIn(peer, self.m._r.smembers(key))

    def test_alternate_provider_ignores_live_missing_and_removes_orphan(self):
        key = f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"
        plids_key = f"{_PX}:page:{_PARAM}:0:lids"
        peer = f"{self.ip2}:{self.port2}"
        orphan = "10.0.0.99:7099"
        self.m._r.sadd(key, orphan)
        self.m._query_func = lambda: [(self.ip, self.port)]
        self.m._all_nodes_query_func = lambda: [
            (self.ip, self.port), (self.ip2, self.port2),
        ]

        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [0], 1,
                layout_ids=[self.lid],
                require_alternate_provider=True,
                validate_only=True,
            ),
            [],
        )
        providers = self.m._r.smembers(key)
        self.assertIn(self._ip_port(), providers)
        self.assertIn(peer, providers)
        self.assertNotIn(orphan, providers)
        self.assertIn(self.lid, self.m._r.smembers(plids_key))

    def test_alternate_cleanup_never_removes_current_provider(self):
        key = f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"
        self.m._query_func = lambda: [(self.ip, self.port)]
        self.m._all_nodes_query_func = lambda: []

        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [0], 1,
                layout_ids=[self.lid],
                require_alternate_provider=True,
                validate_only=True,
            ),
            [],
        )
        self.assertIn(self._ip_port(), self.m._r.smembers(key))

    def test_alternate_provider_orphan_cleanup_removes_empty_layout_index(self):
        orphan_lid = "orphan-layout"
        key = f"{_PX}:page:{_PARAM}:0:{orphan_lid}:cprov"
        plids_key = f"{_PX}:page:{_PARAM}:0:lids"
        self.m._r.sadd(key, "10.0.0.99:7099")
        self.m._r.sadd(plids_key, orphan_lid)
        self.m._r.set(
            self.m._keys.lcands(_PARAM),
            json.dumps([[self.lid], [orphan_lid]]),
        )

        self.m.evict_pages(
            _PARAM, self.ip, self.port, [0], 1,
            layout_ids=[self.lid],
            require_alternate_provider=True,
            validate_only=True,
        )

        self.assertEqual(self.m._r.scard(key), 0)
        self.assertNotIn(orphan_lid, self.m._r.smembers(plids_key))

    def test_alternate_provider_fails_closed_without_liveness_discovery(self):
        self.m._query_func = None
        with self.assertRaisesRegex(RuntimeError, "liveness discovery"):
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [0], 1,
                layout_ids=[self.lid],
                require_alternate_provider=True,
                validate_only=True,
            )

    def test_watermark_commit_rechecks_alternate_provider_after_validation(self):
        """The post-copy ACK closes the validate/copy/provider-loss race."""

        key = f"{_PX}:page:{_PARAM}:1:{self.lid}:cprov"
        peer = f"{self.ip2}:{self.port2}"
        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [1], 1,
                layout_ids=[self.lid],
                require_alternate_provider=True,
                validate_only=True,
            ),
            [1],
        )
        self.m._r.srem(key, peer)

        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [1], 1,
                layout_ids=[self.lid],
                all_or_none=True,
                require_alternate_provider=True,
            ),
            [],
        )
        self.assertIn(self._ip_port(), self.m._r.smembers(key))

    def test_evict_batch_warm_path_is_one_evalsha_command(self):
        """Explicit-layout steady state performs one Redis command wave."""

        # Warm the registered script without withdrawing the real provider.
        self.m.evict_pages(
            _PARAM, "192.0.2.10", 7999, [0], 1,
            layout_ids=[self.lid],
        )
        calls = []
        original_execute_command = self.m._r.execute_command

        def _tracked_execute_command(*args, **kwargs):
            calls.append(str(args[0]).upper())
            return original_execute_command(*args, **kwargs)

        self.m._r.execute_command = _tracked_execute_command
        try:
            evicted = self.m.evict_pages(
                _PARAM, self.ip, self.port, [0, 1, 2, 3], 2,
                layout_ids=[self.lid],
            )
        finally:
            self.m._r.execute_command = original_execute_command

        self.assertEqual(evicted, [0, 1])
        self.assertEqual(calls, ["EVALSHA"])

    def test_evict_batch_reads_candidates_inside_atomic_lua(self):
        """A stale Python candidate snapshot cannot steer the commit gate."""

        lid_b = self.m.register_layout(
            _PARAM, [_make_layout(page_size=32)])
        self.m.publish_pages_complete(
            _PARAM, self.ip2, self.port2, lid_b, [0])
        # A is only on the target provider; B remains complete elsewhere.
        self.m._r.srem(
            f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov",
            f"{self.ip2}:{self.port2}",
        )
        self.m.set_layout_candidate_groups(_PARAM, [[lid_b]])
        sid = f"s-atomic-candidates-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid, 16, [0])
        _running_lifecycle(self.m, "acquire", sid, "owner", ttl_ms=10_000)

        original_get_candidates = self.m.get_layout_candidate_groups
        self.m.get_layout_candidate_groups = lambda _param: [[self.lid]]
        try:
            evicted = self.m.evict_pages(
                _PARAM, self.ip, self.port, [0], 1,
                layout_ids=[self.lid], all_or_none=True,
            )
        finally:
            self.m.get_layout_candidate_groups = original_get_candidates
            _running_lifecycle(self.m, "release", sid, "owner")

        self.assertEqual(evicted, [0])
        self.assertNotIn(
            self._ip_port(),
            self.m._r.smembers(
                f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"),
        )

    def test_evict_batch_all_or_none_reject_does_zero_srem(self):
        """One rejected page leaves every provider in the strict batch intact."""

        lock_key = (
            f"{_PX}:page:{_PARAM}:1:{self.lid}:"
            f"{self._ip_port()}:lock"
        )
        self.m._r.set(lock_key, 1, px=10_000)
        evicted = self.m.evict_pages(
            _PARAM, self.ip, self.port, [0, 1], 2,
            layout_ids=[self.lid], all_or_none=True,
        )

        self.assertEqual(evicted, [])
        for page_id in (0, 1):
            self.assertIn(
                self._ip_port(),
                self.m._r.smembers(
                    f"{_PX}:page:{_PARAM}:{page_id}:{self.lid}:cprov"),
                f"all-or-none partially withdrew page_id={page_id}",
            )

    def test_evict_batch_all_or_none_idempotent_absent(self):
        """An already absent endpoint is an acknowledged strict terminal."""

        absent_ip = "192.0.2.20"
        absent_port = 7998
        self.assertEqual(
            self.m.evict_pages(
                _PARAM, absent_ip, absent_port, [0, 1], 2,
                layout_ids=[self.lid], all_or_none=True,
            ),
            [0, 1],
        )

    def test_evict_batch_absent_provider_still_honors_plock(self):
        """An acquired descriptor protects its address after cprov vanishes."""

        absent_ip = "192.0.2.21"
        absent_port = 7997
        lock_key = (
            f"{_PX}:page:{_PARAM}:0:{self.lid}:"
            f"{absent_ip}:{absent_port}:lock"
        )
        self.m._r.set(lock_key, 1, px=10_000)

        self.assertEqual(
            self.m.evict_pages(
                _PARAM, absent_ip, absent_port, [0], 1,
                layout_ids=[self.lid], all_or_none=True,
            ),
            [],
        )
        self.assertTrue(self.m._r.exists(lock_key))

    def test_evict_batch_all_or_none_requires_full_quota(self):
        with self.assertRaisesRegex(ValueError, "quota must cover"):
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [0, 1], 1,
                layout_ids=[self.lid], all_or_none=True,
            )
        for page_id in (0, 1):
            self.assertIn(
                self._ip_port(),
                self.m._r.smembers(
                    f"{_PX}:page:{_PARAM}:{page_id}:{self.lid}:cprov"),
            )

    def test_evict_batch_noscript_loads_once_then_retries_evalsha(self):
        """Cold Redis falls back to SCRIPT LOAD without a candidate GET."""

        self.m._r.script_flush()
        calls = []
        original_execute_command = self.m._r.execute_command

        def _tracked_execute_command(*args, **kwargs):
            calls.append(str(args[0]).upper())
            return original_execute_command(*args, **kwargs)

        self.m._r.execute_command = _tracked_execute_command
        try:
            self.assertEqual(
                self.m.evict_pages(
                    _PARAM, "192.0.2.30", 7997, [0], 1,
                    layout_ids=[self.lid], all_or_none=True,
                ),
                [0],
            )
        finally:
            self.m._r.execute_command = original_execute_command

        self.assertEqual(calls, ["EVALSHA", "SCRIPT LOAD", "EVALSHA"])
        self.assertNotIn("GET", calls)
        self.assertNotIn("SCRIPT EXISTS", calls)

    def test_evict_batch_preserves_64_bit_page_id(self):
        page_id = 2**63 + 123
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [page_id])
        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [page_id], 1,
                layout_ids=[self.lid], all_or_none=True,
            ),
            [page_id],
        )
        self.assertNotIn(
            self._ip_port(),
            self.m._r.smembers(
                f"{_PX}:page:{_PARAM}:{page_id}:{self.lid}:cprov"),
        )

    def test_evict_batch_all_or_none_rejects_oversize_wave(self):
        page_ids = list(range(10_000, 10_000 + 129))
        with self.assertRaisesRegex(ValueError, "Lua safety cap"):
            self.m.evict_pages(
                _PARAM, self.ip, self.port, page_ids, len(page_ids),
                layout_ids=[self.lid], all_or_none=True,
            )

    def test_evict_does_not_mutate_candidates_beyond_requested_count(self):
        """A batch Lua must never withdraw more pages than the return quota."""

        r = self.m._r
        evicted = self.m.evict_pages(
            _PARAM,
            self.ip,
            self.port,
            sorted_page_ids=[0, 1, 2, 3],
            need_evict_count=1,
            layout_ids=[self.lid],
        )
        self.assertEqual(evicted, [0])
        self.assertNotIn(
            self._ip_port(),
            r.smembers(f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"),
        )
        for page_id in (1, 2, 3):
            self.assertIn(
                self._ip_port(),
                r.smembers(
                    f"{_PX}:page:{_PARAM}:{page_id}:{self.lid}:cprov"
                ),
                f"unreported page_id={page_id} was destructively withdrawn",
            )

    def test_session_level_running_protects_multiple_params(self):
        """一把 session 锁应保护该 session 在多个 param 下的 page。"""
        other_param = f"{_PARAM}_other"
        other_lid = self.m.register_layout(other_param, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(other_param, [[other_lid]])
        self.m.publish_pages_complete(
            other_param, self.ip, self.port, other_lid, [10])
        sid = f"s-cross-param-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid, 16, [0])
        self.m.update_session_pages(other_param, sid, 16, [10])
        _running_lifecycle(self.m, "acquire", sid, "owner", ttl_ms=10_000)
        try:
            # 两个 param 都只有当前 provider 时，均不能删除最后完整副本。
            self.m._r.srem(
                f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov",
                f"{self.ip2}:{self.port2}",
            )
            self.assertEqual(
                self.m.evict_pages(
                    _PARAM, self.ip, self.port, [0], 1,
                    layout_ids=[self.lid]),
                [],
            )
            self.assertEqual(
                self.m.evict_pages(
                    other_param, self.ip, self.port, [10], 1,
                    layout_ids=[other_lid]),
                [],
            )
        finally:
            _running_lifecycle(self.m, "release", sid, "owner")

    def test_evict_skips_if_not_provider(self):
        """provider 已缺失仍是 ensure-absent 的幂等 ACK。"""
        evicted = self.m.evict_pages(_PARAM, "9.9.9.9", 9999, [0], need_evict_count=1, layout_ids=[self.lid])
        self.assertIn(0, evicted)

    def test_evict_skips_plocked(self):
        """page 被 plock 锁定时应跳过。"""
        # plock key 格式: gpmm:page:{param}:{pid}:{lid}:{ip:port}:lock
        plock_key = f"{_PX}:page:{_PARAM}:3:{self.lid}:{self._ip_port()}:lock"
        self.m._r.set(plock_key, "1", px=5_000)
        evicted = self.m.evict_pages(_PARAM, self.ip, self.port, [3], need_evict_count=1, layout_ids=[self.lid])
        self.assertNotIn(3, evicted)
        self.m._r.delete(plock_key)

    def test_evict_skips_session_locked(self):
        """page 被 session running 锁定且驱逐会破坏最后一套完整副本时应跳过。"""
        sid = f"s-evict-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid, 16, [0])
        self.m._r.sadd(f"{_PX}:page:{_PARAM}:0:sids", sid)
        # 移除 ip2 的副本 → page 0 仅剩 self.ip 一个 provider；running 时
        # 驱逐它会破坏最后一套完整 candidate group，应跳过。
        self.m._r.srem(
            f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov", f"{self.ip2}:{self.port2}")
        ow = "evict-owner"
        _running_lifecycle(self.m, "acquire", sid, ow, ttl_ms=10_000)
        evicted = self.m.evict_pages(_PARAM, self.ip, self.port, [0], need_evict_count=1, layout_ids=[self.lid])
        self.assertNotIn(0, evicted)
        _running_lifecycle(self.m, "release", sid, ow)

    def test_evict_skips_session_locked_no_manual_psids(self):
        """回归：update_session_pages 应自动写入 psids，无需测试代码手动 SADD。

        这条用例与 ``test_evict_skips_session_locked`` 的差别：**完全不调用
        ``r.sadd(psids_key, sid)``**。如果 update_session_pages 不维护 psids，
        evict_pages 找不到关联 session 列表 → running 锁保护层失效 → 误驱逐。
        修复 ``_LUA_SESSION_APPEND`` / overwrite pipeline 后此用例应通过。
        """
        sid = f"s-evict-auto-{uuid.uuid4().hex[:8]}"
        # 只调用 update_session_pages，不手动 SADD psids
        self.m.update_session_pages(_PARAM, sid, 16, [0])
        # 移除 ip2 副本 → page 0 仅剩 self.ip；running 时驱逐破坏最后完整副本，应跳过
        self.m._r.srem(
            f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov", f"{self.ip2}:{self.port2}")
        ow = "evict-owner"
        _running_lifecycle(self.m, "acquire", sid, ow, ttl_ms=10_000)
        try:
            # psids 应已被 update_session_pages 自动维护，evict 走 running 检查应跳过
            evicted = self.m.evict_pages(
                _PARAM, self.ip, self.port,
                [0], need_evict_count=1, layout_ids=[self.lid],
            )
            self.assertNotIn(
                0, evicted,
                "page 0 应被 running session 保护；如被驱逐说明 psids 未被自动维护",
            )
        finally:
            _running_lifecycle(self.m, "release", sid, ow)

    def test_evict_proceeds_after_session_released(self):
        """回归：update_session_pages 维护 psids 后，session release → page 可被驱逐。

        同样不手动 SADD psids，验证 release_session_running 之后 evict 路径正常。
        """
        sid = f"s-evict-rel-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid, 16, [1])
        ow = "evict-owner-rel"
        _running_lifecycle(self.m, "acquire", sid, ow, ttl_ms=10_000)
        # release 之后 is_session_running 返回 False
        _running_lifecycle(self.m, "release", sid, ow)
        evicted = self.m.evict_pages(
            _PARAM, self.ip, self.port,
            [1], need_evict_count=1, layout_ids=[self.lid],
        )
        self.assertIn(1, evicted)

    def test_evict_overwrite_path_psids(self):
        """覆盖路径（start_len>=0）也应自动维护 psids，evict 同样能识别保护。"""
        sid = f"s-evict-ow-{uuid.uuid4().hex[:8]}"
        # 走覆盖路径首次创建：start_len=0, end_len 显式 → Python pipeline 分支
        self.m.update_session_pages(
            _PARAM, sid, 16, [2],
            start_len=0, end_len=16,
        )
        # 移除 ip2 副本 → page 2 仅剩 self.ip；running 时驱逐破坏最后完整副本，应跳过
        self.m._r.srem(
            f"{_PX}:page:{_PARAM}:2:{self.lid}:cprov", f"{self.ip2}:{self.port2}")
        ow = "evict-owner-ow"
        _running_lifecycle(self.m, "acquire", sid, ow, ttl_ms=10_000)
        try:
            evicted = self.m.evict_pages(
                _PARAM, self.ip, self.port,
                [2], need_evict_count=1, layout_ids=[self.lid],
            )
            self.assertNotIn(
                2, evicted,
                "page 2 应被 running session 保护（覆盖路径 psids 未维护）",
            )
        finally:
            _running_lifecycle(self.m, "release", sid, ow)

    def test_evict_multi_lid_per_page_no_quota_inflation(self):
        """多 layout_id 下 quota 按唯一 page 计数，并原子删除目标 lids。"""
        # 再注册一个 layout，并配置两组 candidate，保证驱逐任一 lid 都有备份
        lid_b = self.m.register_layout(_PARAM, [_make_layout(page_size=32)])
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid], [lid_b]])
        self.m.publish_pages_complete(_PARAM, self.ip,  self.port,  lid_b, [0, 1, 2, 3])
        self.m.publish_pages_complete(_PARAM, self.ip2, self.port2, lid_b, [0, 1, 2, 3])

        evicted = self.m.evict_pages(
            _PARAM, self.ip, self.port,
            sorted_page_ids=[0, 1, 2, 3],
            need_evict_count=2,
            layout_ids=[self.lid, lid_b],
        )
        self.assertEqual(len(evicted), 2)
        self.assertEqual(len(set(evicted)), 2)
        # 两个 lid 下的 cprov 都应被移除
        for pid in evicted:
            for lid in (self.lid, lid_b):
                self.assertNotIn(
                    self._ip_port(),
                    self.m._r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{lid}:cprov"),
                )

    def test_evict_unsafe_pids_do_not_consume_quota(self):
        """被 plock 阻止的 pid 不应消耗 2× processed_pids 配额。

        回归场景：修复前被保护层 3 阻止的 pid 仍占用 processed_pids 配额
        （``pid_has_candidate`` 为 False 时不计入），但已无保护层 3 后配额逻辑
        简化——只有 plock/running 阻止的 pid 才跳过。本测试验证 plock 阻止的
        pid 不挤占后续可驱逐 pid 的配额。

        构造：need_evict_count=2 → 配额 = 4；前 4 个 pid 有 plock（被跳过），
        后 2 个 pid 可驱逐。应成功驱逐后 2 个。
        """
        r = self.m._r
        ip_port = f"{self.ip}:{self.port}"
        # 前 4 个 pid：使用生产代码的真实 key 格式设置 plock。
        for pid in (0, 1, 2, 3):
            r.set(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:{ip_port}:lock", 1)
        # pid 4/5：发布双副本 → 无 plock、非 running，可驱逐
        # （setUp 只发布了 page 0-3，需为 4/5 单独建立 provider）
        self.m.publish_pages_complete(_PARAM, self.ip,  self.port,  self.lid, [4, 5])
        self.m.publish_pages_complete(_PARAM, self.ip2, self.port2, self.lid, [4, 5])

        # _initial_window = need_evict_count * 3 = 6，恰好覆盖全部 6 个候选
        sorted_pids = [0, 1, 2, 3, 4, 5]
        evicted = self.m.evict_pages(
            _PARAM, self.ip, self.port,
            sorted_page_ids=sorted_pids,
            need_evict_count=2,
            layout_ids=[self.lid],
        )
        # 前 4 个被 plock 阻止，不应出现；后 2 个应被驱逐
        self.assertNotIn(0, evicted)
        self.assertNotIn(1, evicted)
        self.assertNotIn(2, evicted)
        self.assertNotIn(3, evicted)
        self.assertEqual(sorted(evicted), [4, 5])

    def test_evict_scans_next_window_when_first_window_blocked(self):
        """首窗全部被 plock 阻止时，必须继续扫描下一窗口。"""
        r = self.m._r
        ip_port = self._ip_port()
        # need=1 → window_size=3；前 3 页全部锁定，page 4 位于第二窗口。
        for pid in (0, 1, 2):
            r.set(
                f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:{ip_port}:lock",
                1, px=10_000,
            )
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [4])
        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [0, 1, 2, 4], 1,
                layout_ids=[self.lid]),
            [4],
        )

    def test_running_expired_owner_does_not_block_evict(self):
        """Lua 应惰性清理过期 running owner，然后允许真实驱逐。"""
        sid = f"s-expired-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid, 16, [0])
        _running_lifecycle(self.m, "acquire", sid, "expired", ttl_ms=50)
        time.sleep(0.1)
        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [0], 1,
                layout_ids=[self.lid]),
            [0],
        )

    def test_one_running_owner_alive_still_blocks(self):
        """同 session 一个 owner 过期、另一个存活时仍保护最后副本。"""
        r = self.m._r
        r.srem(
            f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov",
            f"{self.ip2}:{self.port2}",
        )
        sid = f"s-multi-owner-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid, 16, [0])
        _running_lifecycle(self.m, "acquire", sid, "expired", ttl_ms=50)
        _running_lifecycle(self.m, "acquire", sid, "alive", ttl_ms=10_000)
        time.sleep(0.1)
        try:
            self.assertEqual(
                self.m.evict_pages(
                    _PARAM, self.ip, self.port, [0], 1,
                    layout_ids=[self.lid]),
                [],
            )
        finally:
            _running_lifecycle(self.m, "release", sid, "alive")

    def test_plock_ttl_expiry_allows_evict(self):
        """真实 Redis plock TTL 到期后不应继续阻塞驱逐。"""
        key = (
            f"{_PX}:page:{_PARAM}:3:{self.lid}:"
            f"{self._ip_port()}:lock"
        )
        self.m._r.set(key, 1, px=50)
        time.sleep(0.1)
        self.assertEqual(
            self.m.evict_pages(
                _PARAM, self.ip, self.port, [3], 1,
                layout_ids=[self.lid]),
            [3],
        )

    def test_evict_checks_all_running_sessions(self):
        """任一关联 session running 时都必须保护最后一套完整副本。"""
        r = self.m._r
        r.srem(
            f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov",
            f"{self.ip2}:{self.port2}",
        )
        sid_a = f"s-evict-a-{uuid.uuid4().hex[:8]}"
        sid_b = f"s-evict-b-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid_a, 16, [0])
        self.m.update_session_pages(_PARAM, sid_b, 16, [0])
        _running_lifecycle(self.m, "acquire", sid_b, "owner-b", ttl_ms=10_000)
        try:
            evicted = self.m.evict_pages(
                _PARAM, self.ip, self.port, [0], 1, layout_ids=[self.lid],
            )
            self.assertEqual(evicted, [])
            self.assertIn(
                self._ip_port(),
                r.smembers(f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"),
            )
        finally:
            _running_lifecycle(self.m, "release", sid_b, "owner-b")

    def test_evict_running_allows_redundant_provider(self):
        """running page 可删除冗余 provider，但必须保留完整 candidate group。"""
        sid = f"s-evict-redundant-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid, 16, [0])
        _running_lifecycle(self.m, "acquire", sid, "owner", ttl_ms=10_000)
        try:
            evicted = self.m.evict_pages(
                _PARAM, self.ip, self.port, [0], 1, layout_ids=[self.lid],
            )
            self.assertEqual(evicted, [0])
            providers = self.m._r.smembers(
                f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"
            )
            self.assertEqual(providers, {f"{self.ip2}:{self.port2}"})
        finally:
            _running_lifecycle(self.m, "release", sid, "owner")

    def test_evict_empty_candidate_groups_uses_target_layouts(self):
        """未初始化 candidate groups 时，running page 仍按目标 layouts 保底。"""
        r = self.m._r
        r.delete(f"{_PX}:layout:{_PARAM}:candidates")
        sid = f"s-evict-empty-groups-{uuid.uuid4().hex[:8]}"
        self.m.update_session_pages(_PARAM, sid, 16, [0])
        _running_lifecycle(self.m, "acquire", sid, "owner", ttl_ms=10_000)
        try:
            # 两个 provider：允许删除冗余副本。
            self.assertEqual(
                self.m.evict_pages(
                    _PARAM, self.ip, self.port, [0], 1,
                    layout_ids=[self.lid],
                ),
                [0],
            )
            # 仅剩 ip2：running 期间不能再删除最后副本。
            self.assertEqual(
                self.m.evict_pages(
                    _PARAM, self.ip2, self.port2, [0], 1,
                    layout_ids=[self.lid],
                ),
                [],
            )
        finally:
            _running_lifecycle(self.m, "release", sid, "owner")

    def test_evict_single_provider_allowed(self):
        """非 running 的单 provider page 应允许删除最后副本。

        回归场景：原保护层 3 在单 provider（单角色部署）下永久返回 False，
        导致 page_id_to_slot 只增不减、pool 耗尽后 hang。
        修复后完整性保护仅在 page 属于 running session 时生效；空闲 page
        允许释放最后副本，后续通过 recompute 重建。
        """
        # 移除 ip2 的所有副本 → 每个 page 只有 self.ip 一个 provider
        r = self.m._r
        for pid in (0, 1, 2, 3):
            r.srem(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov", f"{self.ip2}:{self.port2}")
        # 无 running session，允许驱逐最后副本。
        evicted = self.m.evict_pages(
            _PARAM, self.ip, self.port,
            sorted_page_ids=[0, 1],
            need_evict_count=2,
            layout_ids=[self.lid],
        )
        self.assertEqual(sorted(evicted), [0, 1])
        # cprov 中应已移除 self.ip:self.port
        for pid in (0, 1):
            cprov = r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov")
            self.assertNotIn(
                self._ip_port(), cprov,
                msg=f"page {pid} 驱逐后仍残留在 cprov 中",
            )


# ===========================================================================
# 5. 服务发现清理
# ===========================================================================

class TestCleanupDeadNode(unittest.TestCase):
    """cleanup_dead_node / cleanup_dead_nodes_batch 测试。"""

    def setUp(self):
        self.m    = _mgr()
        _flush(self.m._r)
        self.ip   = "10.0.0.10"
        self.port = 8010
        self.lid  = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])
        # 发布两个 page 的完整副本
        self.m.publish_pages_complete(_PARAM, self.ip, self.port, self.lid, [0, 1, 2])

    def _ip_port(self):
        return f"{self.ip}:{self.port}"

    def test_cleanup_removes_cprov(self):
        self.m.cleanup_dead_node(_PARAM, self.ip, self.port)
        r = self.m._r
        for pid in [0, 1, 2]:
            self.assertNotIn(
                self._ip_port(),
                r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov"),
            )

    def test_cleanup_cleans_plids_when_empty(self):
        """cprov 被清空后，若没有其他 provider，plids 应被清除。"""
        self.m.cleanup_dead_node(_PARAM, self.ip, self.port)
        for pid in [0, 1, 2]:
            lids = self.m._r.smembers(f"{_PX}:page:{_PARAM}:{pid}:lids")
            self.assertNotIn(self.lid, lids)

    def test_cleanup_preserves_other_provider(self):
        """清理一个节点后，另一个节点的 cprov 应保留。"""
        ip2, p2 = "10.0.0.11", 8011
        self.m.publish_pages_complete(_PARAM, ip2, p2, self.lid, [0])
        self.m.cleanup_dead_node(_PARAM, self.ip, self.port)
        r = self.m._r
        self.assertIn(
            f"{ip2}:{p2}",
            r.smembers(f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"),
        )
        # plids 应保留（另一个节点还在）
        self.assertIn(self.lid, r.smembers(f"{_PX}:page:{_PARAM}:0:lids"))

    def test_cleanup_dead_nodes_batch(self):
        ip2, p2 = "10.0.0.12", 8012
        self.m.publish_pages_complete(_PARAM, ip2, p2, self.lid, [0])
        # cleanup_dead_nodes_batch(dead_nodes, param_names)
        self.m.cleanup_dead_nodes_batch(
            [(self.ip, self.port), (ip2, p2)], [_PARAM]
        )
        r = self.m._r
        self.assertNotIn(
            self._ip_port(),
            r.smembers(f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"),
        )
        self.assertNotIn(
            f"{ip2}:{p2}",
            r.smembers(f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"),
        )

    def test_cleanup_rebuilds_candidates_without_dead_layout(self):
        """历史 layout 定义可保留，但最后一个 provider 下线后不能继续阻断匹配。"""
        live_lid = self.m.register_layout(
            _PARAM, [_make_layout(page_size=32)]
        )
        live_ip, live_port = "10.0.0.11", 8011
        self.m.publish_pages_complete(
            _PARAM, live_ip, live_port, live_lid, [10]
        )
        self.m.set_layout_candidate_groups(
            _PARAM, [[self.lid], [live_lid]]
        )

        self.m.cleanup_dead_node(_PARAM, self.ip, self.port)

        self.assertIn(self.lid, self.m.get_all_layouts(_PARAM))
        self.assertEqual(
            self.m.get_layout_candidate_groups(_PARAM),
            [[live_lid]],
        )


# ===========================================================================
# 5b. 启动自愈：按 IP 清除 cprov 残留（cleanup_provider_by_ip）
# ===========================================================================

class TestCleanupProviderByIp(unittest.TestCase):
    """cleanup_provider_by_ip 测试。

    场景动机：一机一 MM 一 IP，传输端口每次 port=0 动态绑定。新进程启动时，
    本机 IP 在 cprov 里的任何 ip:port 都属于上一个已退出进程的旧端口，必须
    无条件清掉（不做网络探测），否则请求命中残留死端口会等满 30s ZMQ 超时。
    """

    def setUp(self):
        self.m   = _mgr()
        _flush(self.m._r)
        self.ip  = "10.245.84.148"      # 本机 IP
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])

    def _cprov(self, pid, lid=None):
        lid = lid or self.lid
        return self.m._r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{lid}:cprov")

    def _plids(self, pid):
        return self.m._r.smembers(f"{_PX}:page:{_PARAM}:{pid}:lids")

    def test_removes_all_ports_of_self_ip(self):
        """同一 IP 的多个旧端口（不同进程残留）应全部被清除。"""
        # 模拟两次旧进程残留：33587、40093 都是本机 IP 的旧传输端口
        self.m.publish_pages_complete(_PARAM, self.ip, 33587, self.lid, [0])
        self.m.publish_pages_complete(_PARAM, self.ip, 40093, self.lid, [1])
        removed = self.m.cleanup_provider_by_ip(self.ip, param_names=[_PARAM])
        self.assertEqual(removed, 2)
        self.assertEqual(self._cprov(0), set())
        self.assertEqual(self._cprov(1), set())

    def test_except_ports_removes_only_stale_local_provider(self):
        """命名 MM 重启时清除旧端口，同时保留同机其它活 MM。"""
        current_port, sibling_port, stale_port = 45529, 45530, 40447
        other_ip, other_port = "10.0.0.9", 5000
        self.m.publish_pages_complete(
            _PARAM, self.ip, stale_port, self.lid, [0]
        )
        self.m.publish_pages_complete(
            _PARAM, self.ip, sibling_port, self.lid, [0]
        )
        self.m.publish_pages_complete(
            _PARAM, other_ip, other_port, self.lid, [0]
        )

        removed = self.m.cleanup_provider_by_ip_except_ports(
            self.ip, {current_port, sibling_port}, param_names=[_PARAM],
        )

        self.assertEqual(removed, 1)
        self.assertEqual(
            self._cprov(0),
            {f"{self.ip}:{sibling_port}", f"{other_ip}:{other_port}"},
        )
        self.assertIn(self.lid, self._plids(0))

    def test_except_ports_removes_all_stale_ports_across_pages(self):
        """同一重启 MM 的多个历史动态端口应全部清除，活端口始终保留。"""
        current_port, sibling_port = 45529, 45530
        stale_ports = (40447, 40448)
        self.m.publish_pages_complete(_PARAM, self.ip, stale_ports[0], self.lid, [0, 1])
        self.m.publish_pages_complete(_PARAM, self.ip, stale_ports[1], self.lid, [1, 2])
        self.m.publish_pages_complete(_PARAM, self.ip, current_port, self.lid, [0, 1, 2])
        self.m.publish_pages_complete(_PARAM, self.ip, sibling_port, self.lid, [2])

        removed = self.m.cleanup_provider_by_ip_except_ports(
            self.ip, {current_port, sibling_port}, param_names=[_PARAM],
        )

        self.assertEqual(removed, 4)
        self.assertEqual(self._cprov(0), {f"{self.ip}:{current_port}"})
        self.assertEqual(self._cprov(1), {f"{self.ip}:{current_port}"})
        self.assertEqual(
            self._cprov(2),
            {f"{self.ip}:{current_port}", f"{self.ip}:{sibling_port}"},
        )
        for page_id in (0, 1, 2):
            self.assertIn(self.lid, self._plids(page_id))

    def test_except_ports_does_not_remove_malformed_or_foreign_records(self):
        """白名单清理只删除目标 IP 的合法旧端口，异常和其它节点记录不得误删。"""
        current_port, stale_port = 45529, 40447
        foreign_ip, foreign_port = "10.0.0.9", 5000
        self.m.publish_pages_complete(_PARAM, self.ip, stale_port, self.lid, [0])
        self.m.publish_pages_complete(_PARAM, self.ip, current_port, self.lid, [0])
        self.m.publish_pages_complete(_PARAM, foreign_ip, foreign_port, self.lid, [0])
        cprov_key = f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov"
        self.m._r.sadd(cprov_key, "malformed-provider")

        removed = self.m.cleanup_provider_by_ip_except_ports(
            self.ip, {current_port}, param_names=[_PARAM],
        )

        self.assertEqual(removed, 1)
        self.assertEqual(
            self._cprov(0),
            {
                f"{self.ip}:{current_port}",
                f"{foreign_ip}:{foreign_port}",
                "malformed-provider",
            },
        )
        self.assertIn(self.lid, self._plids(0))

    def test_except_ports_is_idempotent_after_stale_cleanup(self):
        """启动逻辑在重试/重复执行时不能伤及已保留的本机活 MM。"""
        current_port, stale_port = 45529, 40447
        self.m.publish_pages_complete(_PARAM, self.ip, stale_port, self.lid, [0])
        self.m.publish_pages_complete(_PARAM, self.ip, current_port, self.lid, [0])

        self.assertEqual(
            self.m.cleanup_provider_by_ip_except_ports(
                self.ip, {current_port}, param_names=[_PARAM],
            ),
            1,
        )
        self.assertEqual(
            self.m.cleanup_provider_by_ip_except_ports(
                self.ip, {current_port}, param_names=[_PARAM],
            ),
            0,
        )
        self.assertEqual(self._cprov(0), {f"{self.ip}:{current_port}"})

    def test_except_ports_cleans_plids_when_only_stale_provider_exists(self):
        """最后一个陈旧 provider 被删除时，布局索引也必须同步清理。"""
        self.m.publish_pages_complete(_PARAM, self.ip, 40447, self.lid, [0])

        removed = self.m.cleanup_provider_by_ip_except_ports(
            self.ip, {45529}, param_names=[_PARAM],
        )

        self.assertEqual(removed, 1)
        self.assertEqual(self._cprov(0), set())
        self.assertNotIn(self.lid, self._plids(0))

    def test_cleans_plids_when_cprov_emptied(self):
        """cprov 被清空后，plids 索引应联动移除该 lid。"""
        self.m.publish_pages_complete(_PARAM, self.ip, 33587, self.lid, [0])
        self.assertIn(self.lid, self._plids(0))
        self.m.cleanup_provider_by_ip(self.ip, param_names=[_PARAM])
        self.assertNotIn(self.lid, self._plids(0))

    def test_preserves_other_machine_provider(self):
        """同一 page 上别的机器的 provider 不受影响，plids 也保留。"""
        other_ip, other_port = "10.0.0.9", 5000
        self.m.publish_pages_complete(_PARAM, self.ip, 33587, self.lid, [0])
        self.m.publish_pages_complete(_PARAM, other_ip, other_port, self.lid, [0])
        removed = self.m.cleanup_provider_by_ip(self.ip, param_names=[_PARAM])
        self.assertEqual(removed, 1)
        # 本机残留被清，别机保留
        self.assertEqual(self._cprov(0), {f"{other_ip}:{other_port}"})
        # cprov 非空 → plids 不动
        self.assertIn(self.lid, self._plids(0))

    def test_does_not_touch_pages_without_self_ip(self):
        """完全不含本机 IP 的 page 一条都不应被改动。"""
        other_ip, other_port = "10.0.0.9", 5000
        self.m.publish_pages_complete(_PARAM, other_ip, other_port, self.lid, [7])
        removed = self.m.cleanup_provider_by_ip(self.ip, param_names=[_PARAM])
        self.assertEqual(removed, 0)
        self.assertEqual(self._cprov(7), {f"{other_ip}:{other_port}"})
        self.assertIn(self.lid, self._plids(7))

    def test_auto_scan_param_names_when_none(self):
        """param_names=None 时应自动 SCAN 全部 param_name 并清理。"""
        self.m.publish_pages_complete(_PARAM, self.ip, 33587, self.lid, [0, 1])
        removed = self.m.cleanup_provider_by_ip(self.ip)   # 不传 param_names
        self.assertEqual(removed, 2)
        self.assertEqual(self._cprov(0), set())
        self.assertEqual(self._cprov(1), set())

    def test_idempotent_second_call_removes_nothing(self):
        """重复调用应幂等：第二次没有残留可清，返回 0。"""
        self.m.publish_pages_complete(_PARAM, self.ip, 33587, self.lid, [0])
        self.assertEqual(self.m.cleanup_provider_by_ip(self.ip, param_names=[_PARAM]), 1)
        self.assertEqual(self.m.cleanup_provider_by_ip(self.ip, param_names=[_PARAM]), 0)

    def test_multi_lid_same_page_both_cleaned(self):
        """同一 page 上本机 IP 持有多个 lid 的副本时，应全部清除。"""
        lid_b = self.m.register_layout(_PARAM, [_make_layout(sliding_window_size=4)])
        self.m.publish_pages_complete(_PARAM, self.ip, 33587, self.lid, [0])
        self.m.publish_pages_complete(_PARAM, self.ip, 33587, lid_b, [0])
        removed = self.m.cleanup_provider_by_ip(self.ip, param_names=[_PARAM])
        self.assertEqual(removed, 2)
        self.assertEqual(self._cprov(0, self.lid), set())
        self.assertEqual(self._cprov(0, lid_b), set())
        self.assertNotIn(self.lid, self._plids(0))
        self.assertNotIn(lid_b, self._plids(0))


# ===========================================================================
# 6. 节点监测（dead = all - alive）
# ===========================================================================

class TestNodeWatchAllMinusAlive(unittest.TestCase):
    """_node_watch_tick 基于 Redis 侧 all/alive 集合差集的死节点清理测试。

    与旧的本地 snapshot 差异行为不同，新实现：
      - dead = all_nodes_query_func() - query_func()
      - 清理成功后调用 remove_all_node_func(ip, port) 从 all-index 中移除。
      - 无需本地快照，因此新启动进程也能清理历史死节点。
    """

    def setUp(self):
        # 不传 query_func：我们直接调用 _node_watch_tick 手工驱动
        self.m   = _mgr()
        # _node_watch_tick 现在有连续 miss debounce：默认 _miss_threshold 由
        # grace/interval 推导，通常 >1，导致单次手工 tick 不会触发判死。本套用例
        # 设计为"一次 tick 即判死"，故覆盖为 1 与历史语义对齐。
        self.m._miss_threshold = 1
        _flush(self.m._r)
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])

        self.alive_ip, self.alive_port = "10.0.1.1", 9001
        self.dead_ip,  self.dead_port  = "10.0.1.2", 9002

        # alive 与 dead 各发布一批 page 副本
        self.m.publish_pages_complete(
            _PARAM, self.alive_ip, self.alive_port, self.lid, [0, 1]
        )
        self.m.publish_pages_complete(
            _PARAM, self.dead_ip, self.dead_port, self.lid, [0, 1]
        )

        # 内存态的 all-index / alive 模拟 ServiceRegistry 接口
        self._alive_nodes: list = [(self.alive_ip, self.alive_port)]
        self._all_nodes:   list = [
            (self.alive_ip, self.alive_port),
            (self.dead_ip,  self.dead_port),
        ]
        self._removed_calls: list = []

        def _alive_fn():
            return list(self._alive_nodes)

        def _all_fn():
            return list(self._all_nodes)

        def _remove_fn(ip: str, port: int) -> bool:
            self._removed_calls.append((ip, port))
            before = len(self._all_nodes)
            self._all_nodes = [e for e in self._all_nodes if e != (ip, port)]
            return len(self._all_nodes) < before

        self.m._query_func = _alive_fn
        self.m._all_nodes_query_func = _all_fn
        self.m._remove_all_node_func = _remove_fn

    def _ip_port(self, ip, port):
        return f"{ip}:{port}"

    def test_dead_node_cprov_cleaned(self):
        """dead = all - alive：死节点的 cprov 在一次 tick 后被移除。"""
        self.m._node_watch_tick()
        r = self.m._r
        for pid in [0, 1]:
            members = r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov")
            self.assertNotIn(self._ip_port(self.dead_ip, self.dead_port), members)

    def test_alive_node_cprov_preserved(self):
        """存活节点的 cprov 不应被误清理。"""
        self.m._node_watch_tick()
        r = self.m._r
        for pid in [0, 1]:
            members = r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov")
            self.assertIn(self._ip_port(self.alive_ip, self.alive_port), members)

    def test_dead_node_removed_from_all_index(self):
        """清理成功后死节点应通过 remove_all_node_func 从 all-index 中删除。"""
        self.m._node_watch_tick()
        self.assertIn((self.dead_ip, self.dead_port), self._removed_calls)
        self.assertNotIn(
            (self.dead_ip, self.dead_port), self._all_nodes
        )

    def test_alive_node_not_removed_from_all_index(self):
        """存活节点不在 dead_set 中，不应触发 remove_all_node_func。"""
        self.m._node_watch_tick()
        self.assertNotIn((self.alive_ip, self.alive_port), self._removed_calls)
        self.assertIn((self.alive_ip, self.alive_port), self._all_nodes)

    def test_second_tick_is_noop_after_removal(self):
        """第二次 tick 已无 dead_set，remove 不再被调用。"""
        self.m._node_watch_tick()
        self._removed_calls.clear()
        self.m._node_watch_tick()
        self.assertEqual(self._removed_calls, [])

    def test_no_local_snapshot_needed(self):
        """新进程（无本地历史）也能识别并清理已存在于 Redis 的死节点。

        这是相对旧实现的关键改进：不再依赖本地 _known_nodes 快照。
        """
        m2 = _mgr()
        m2._miss_threshold = 1  # 单次 tick 即判死（debounce 关闭）
        m2._query_func = self.m._query_func
        m2._all_nodes_query_func = self.m._all_nodes_query_func
        m2._remove_all_node_func = self.m._remove_all_node_func
        try:
            m2._node_watch_tick()
            r = m2._r
            for pid in [0, 1]:
                members = r.smembers(
                    f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov"
                )
                self.assertNotIn(
                    self._ip_port(self.dead_ip, self.dead_port), members
                )
            self.assertIn((self.dead_ip, self.dead_port), self._removed_calls)
        finally:
            m2.stop()

    def test_tick_skipped_when_callbacks_missing(self):
        """缺少 query_func 或 all_nodes_query_func 时 tick 退化为 no-op。"""
        self.m._all_nodes_query_func = None
        # 不应抛异常，也不应触发 remove
        self.m._node_watch_tick()
        self.assertEqual(self._removed_calls, [])

    def test_remove_not_called_when_no_param_owned(self):
        """param_names 为空时无锁可抢，但清理也没什么可做，
        此时应调用 remove 清理 all-index（避免 dead 节点永远残留）。
        """
        _flush(self.m._r)   # 清掉 layout/cprov，使 _get_all_param_names 返回空
        # all 仍有 dead 节点
        self._all_nodes = [
            (self.alive_ip, self.alive_port),
            (self.dead_ip,  self.dead_port),
        ]
        self._removed_calls.clear()
        self.m._node_watch_tick()
        # 无 param_name 时 fully_owned_and_cleaned 仍为 True（for-loop 不执行），
        # 因此 remove 会被调用，避免 all-index 中的死节点永远得不到清理。
        self.assertIn((self.dead_ip, self.dead_port), self._removed_calls)


class TestNodeWatchStartImmediate(unittest.TestCase):
    """start() 时立即执行一次 tick，覆盖历史死节点的场景。"""

    def setUp(self):
        self.m = _mgr()
        # 见 TestNodeWatchAllMinusAlive.setUp 注释：覆盖 debounce 阈值为 1，
        # 让单次 tick / start() 即可判死。
        self.m._miss_threshold = 1
        _flush(self.m._r)
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])

        self.dead_ip, self.dead_port = "10.0.2.9", 9999
        self.m.publish_pages_complete(
            _PARAM, self.dead_ip, self.dead_port, self.lid, [0]
        )
        # alive 为空；all 包含一个 dead 节点 → dead_set 非空
        self._alive_nodes = []
        self._all_nodes   = [(self.dead_ip, self.dead_port)]
        self._removed_calls: list = []

        self.m._query_func           = lambda: list(self._alive_nodes)
        self.m._all_nodes_query_func = lambda: list(self._all_nodes)

        def _remove_fn(ip, port):
            self._removed_calls.append((ip, port))
            before = len(self._all_nodes)
            self._all_nodes = [e for e in self._all_nodes if e != (ip, port)]
            return len(self._all_nodes) < before

        self.m._remove_all_node_func = _remove_fn

    def tearDown(self):
        self.m.stop()

    def test_start_triggers_immediate_cleanup(self):
        """start() 应立即执行一次 tick，而不是等到第一次轮询。"""
        # 用一个非常大的 watch interval，确保后台线程的第一次 tick 不会抢先
        # 执行；这样断言仍只验证 start() 内的即时 tick 行为。
        self.m._node_watch_interval = 3600.0
        self.m.start()
        try:
            r = self.m._r
            members = r.smembers(f"{_PX}:page:{_PARAM}:0:{self.lid}:cprov")
            self.assertNotIn(f"{self.dead_ip}:{self.dead_port}", members)
            self.assertIn((self.dead_ip, self.dead_port), self._removed_calls)
        finally:
            self.m.stop()


# ===========================================================================
# 并发正确性测试
# ===========================================================================
import threading
import random


class TestConcurrentPublish(unittest.TestCase):
    """并发 publish_pages_complete 正确性：cprov 不丢失条目。

    N 个线程各自向同一批 page_id 发布，结束后验证每个线程的 ip:port 都在 cprov 中。
    """

    THREADS    = 16
    PAGES      = 64

    def setUp(self):
        self.m   = _mgr()
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])

    def test_all_providers_registered(self):
        page_ids = list(range(self.PAGES))
        workers  = [(f"10.1.{i}.1", 7100 + i) for i in range(self.THREADS)]

        def _publish(ip, port):
            self.m.publish_pages_complete(
                _PARAM, ip, port, self.lid, page_ids,
            )

        threads = [threading.Thread(target=_publish, args=(ip, p)) for ip, p in workers]
        for t in threads: t.start()
        for t in threads: t.join()

        r = self.m._r
        for page_id in page_ids:
            cprov = r.smembers(f"{_PX}:page:{_PARAM}:{page_id}:{self.lid}:cprov")
            for ip, port in workers:
                self.assertIn(
                    f"{ip}:{port}", cprov,
                    msg=f"page {page_id} cprov 缺失 {ip}:{port}",
                )


class TestConcurrentPublishAndEvict(unittest.TestCase):
    """并发 publish + evict 正确性：

    - 永远不能驱逐一个还被 plock 锁定的副本（引用计数 > 0）。
    - 驱逐后 cprov 不再包含被驱逐的 ip:port。
    """

    THREADS = 8
    PAGES   = 32

    def setUp(self):
        self.m   = _mgr()
        _flush(self.m._r)
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])
        self.page_ids = list(range(self.PAGES))

        # 所有线程都先发布，保证驱逐时有备份 provider
        for i in range(self.THREADS):
            ip, port = f"10.2.{i}.1", 7200 + i
            self.m.publish_pages_complete(
                _PARAM, ip, port, self.lid, self.page_ids,
            )

    def test_evict_blocked_by_plock(self):
        """plock 存在时，evict 必须被 Lua 原子保护层阻止。

        语义说明：
          - get_page_providers(acquire_lock=True) 对**被选中 provider** 的 ip:port 加 plock。
          - evict_pages(ip, port, ...) 检查"ip:port 这个 provider 的 plock"是否存在。
          只要 plock key 存在（引用计数 > 0），Lua 原子驱逐 return -2，page 不会被移出 cprov。

        测试方法：
          使用单一 provider（worker 0），先通过 get_page_providers 加锁（保证 plock=1），
          再尝试 evict worker 0 的副本——应全部被阻止。
        """
        # 只用 worker 0 作为唯一副本（其他 worker 也有副本，保护层 3 依然满足）
        lock_ip, lock_port = "10.2.0.1", 7200

        # 1. 先让 16 个并发线程同时 acquire 该 provider 的 plock
        barrier = threading.Barrier(self.THREADS)
        all_providers = [None] * self.THREADS

        def _acquire(idx):
            barrier.wait()
            all_providers[idx] = self.m.get_page_providers(
                _PARAM, self.page_ids, acquire_lock=True,
            )

        threads = [threading.Thread(target=_acquire, args=(i,)) for i in range(self.THREADS)]
        for t in threads: t.start()
        for t in threads: t.join()

        # 2. plock 存在时，evict worker 0 的副本应全部失败
        r = self.m._r
        for pid in self.page_ids:
            plock_key = f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:{lock_ip}:{lock_port}:lock"
            val = r.get(plock_key)
            if val is None or int(val) <= 0:
                continue  # worker 0 未被选中，跳过（其他 provider 可能被选）
            # plock 存在，evict 应被阻止
            evicted = self.m.evict_pages(
                _PARAM, lock_ip, lock_port,
                [pid], need_evict_count=1, layout_ids=[self.lid],
            )
            self.assertNotIn(
                pid, evicted,
                msg=f"page {pid} 的 plock={val}，仍被驱逐（Lua 保护失效）",
            )

        # 3. 释放所有 plock
        for providers in all_providers:
            if providers:
                self.m.release_page_provider_lock(_PARAM, providers)

    def test_evict_blocked_by_plock_cross_worker(self):
        """并发场景：一个线程持有 plock，另一个线程尝试 evict——应被 Lua 原子层阻止。

        注意：由于 plock 检查（步骤 2 预检 + Lua 原子二次确认）存在微小竞争窗口，
        本测试通过 sleep 增加窗口以提高复现概率，验证 Lua 内部原子保护。
        """
        evict_ip, evict_port = "10.2.0.1", 7200
        errors = []

        def _holder():
            """持续持有 plock 一段时间。"""
            for _ in range(20):
                providers = self.m.get_page_providers(
                    _PARAM, self.page_ids[:4], acquire_lock=True,
                )
                time.sleep(0.002)
                self.m.release_page_provider_lock(_PARAM, providers)

        def _evictor():
            """持续尝试 evict；若成功驱逐，验证 cprov 中不再包含该 provider。"""
            for _ in range(20):
                evicted = self.m.evict_pages(
                    _PARAM, evict_ip, evict_port,
                    self.page_ids[:4], need_evict_count=4, layout_ids=[self.lid],
                )
                r = self.m._r
                for pid in evicted:
                    cprov = r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov")
                    if f"{evict_ip}:{evict_port}" in cprov:
                        errors.append(f"page {pid} evict 成功但 cprov 中仍有该 provider")
                    # 重新发布（为下一轮做准备）
                    self.m.publish_pages_complete(
                        _PARAM, evict_ip, evict_port, self.lid, [pid],
                    )
                time.sleep(0.001)

        ths = [threading.Thread(target=_holder)] + [threading.Thread(target=_evictor)]
        for t in ths: t.start()
        for t in ths: t.join()

        self.assertEqual(errors, [], "\n".join(errors))

    def test_evicted_page_not_in_cprov(self):
        """成功驱逐的 page 不应再出现在 cprov 中。"""
        evict_ip, evict_port = "10.2.0.1", 7200
        evicted = self.m.evict_pages(
            _PARAM, evict_ip, evict_port,
            self.page_ids,
            need_evict_count=len(self.page_ids),
            layout_ids=[self.lid],
        )
        r = self.m._r
        for pid in evicted:
            cprov = r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov")
            self.assertNotIn(
                f"{evict_ip}:{evict_port}", cprov,
                msg=f"page {pid} 驱逐后仍残留在 cprov 中",
            )


class TestConcurrentPlockRefcount(unittest.TestCase):
    """并发 get_page_providers + release：plock 引用计数最终归零。

    N 个线程各自 acquire → 使用 → release，结束后 plock key 应不存在或值为 0。
    """

    THREADS = 16
    PAGES   = 8

    def setUp(self):
        self.m   = _mgr()
        _flush(self.m._r)
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])
        ip, port = "10.3.0.1", 7300
        self.ip_port = f"{ip}:{port}"
        self.m.publish_pages_complete(
            _PARAM, ip, port, self.lid, list(range(self.PAGES)),
        )

    def test_plock_reaches_zero_after_all_release(self):
        query_pages = list(range(self.PAGES))
        barrier = threading.Barrier(self.THREADS)

        def _acquire_release():
            barrier.wait()   # 所有线程同时发起
            providers = self.m.get_page_providers(
                _PARAM, query_pages, acquire_lock=True,
            )
            # 模拟使用（sleep 一点点增加竞争窗口）
            time.sleep(random.uniform(0, 0.01))
            self.m.release_page_provider_lock(_PARAM, providers)

        threads = [threading.Thread(target=_acquire_release) for _ in range(self.THREADS)]
        for t in threads: t.start()
        for t in threads: t.join()

        r = self.m._r
        for pid in query_pages:
            plock_key = f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:{self.ip_port}:lock"
            val = r.get(plock_key)
            count = int(val) if val is not None else 0
            self.assertLessEqual(
                count, 0,
                msg=f"page {pid} plock 释放后仍为 {count}，存在泄漏",
            )


class TestConcurrentSessionAppend(unittest.TestCase):
    """并发 update_session_pages 追加：total_len 与实际追加量一致，无数据丢失。

    N 个线程各自追加 BATCH 个 page，结束后 total_len 应 = N × BATCH × page_size。
    """

    THREADS    = 16
    BATCH      = 32    # 每线程追加页数
    PAGE_SIZE  = 16

    def setUp(self):
        self.m          = _mgr()
        self.session_id = f"conc-sess-{uuid.uuid4().hex[:8]}"

    def test_total_len_equals_sum_of_appends(self):
        expected_total = self.THREADS * self.BATCH * self.PAGE_SIZE
        barrier = threading.Barrier(self.THREADS)

        def _append(thread_idx):
            # 每个线程使用独立的 page_ids，避免内容冲突
            base = thread_idx * self.BATCH
            page_ids = list(range(base, base + self.BATCH))
            barrier.wait()
            self.m.update_session_pages(
                _PARAM, self.session_id, self.PAGE_SIZE, page_ids,
            )

        threads = [threading.Thread(target=_append, args=(i,)) for i in range(self.THREADS)]
        for t in threads: t.start()
        for t in threads: t.join()

        info = self.m.get_session_info(_PARAM, self.session_id)
        self.assertIsNotNone(info, "session 不存在")
        actual_total = info["total_len"]
        self.assertEqual(
            actual_total, expected_total,
            msg=f"total_len={actual_total}，期望={expected_total}，有 {expected_total - actual_total} tokens 丢失",
        )
        # 同时验证 pages list 长度
        r = self.m._r
        pages_key = f"{_PX}:sess:{_PARAM}:{self.session_id}:pages"
        actual_len = r.llen(pages_key)
        self.assertEqual(
            actual_len, self.THREADS * self.BATCH,
            msg=f"pages list 长度={actual_len}，期望={self.THREADS * self.BATCH}",
        )


class TestConcurrentEvictVsPublish(unittest.TestCase):
    """并发 evict 与 publish 竞争：publish 后 cprov 条目不被错误清除。

    场景：一组线程持续 publish，另一组线程持续 evict，
    结束后不得出现"publish 成功但 cprov 中却没有该条目"的情况——
    只能保证 evict 线程的条目被合法移除。
    """

    PUB_THREADS  = 4
    EVICT_THREADS = 4
    PAGES        = 16
    ROUNDS       = 5

    def setUp(self):
        self.m   = _mgr()
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])
        self.page_ids = list(range(self.PAGES))
        # 预先保证足够多的 provider，使驱逐满足保护层 3
        for i in range(self.EVICT_THREADS + 2):
            ip, port = f"10.5.{i}.1", 7500 + i
            self.m.publish_pages_complete(
                _PARAM, ip, port, self.lid, self.page_ids,
            )

    def test_publish_entries_survive(self):
        """publish 线程 R 轮后，自己的条目在 cprov 中至少出现在最后一轮。"""
        pub_workers   = [(f"10.5.{i}.1", 7500 + i) for i in range(self.PUB_THREADS)]
        evict_workers = [(f"10.5.{self.PUB_THREADS + i}.1", 7500 + self.PUB_THREADS + i)
                         for i in range(self.EVICT_THREADS)]
        barrier = threading.Barrier(self.PUB_THREADS + self.EVICT_THREADS)
        errors  = []

        def _publisher(ip, port):
            barrier.wait()
            for _ in range(self.ROUNDS):
                self.m.publish_pages_complete(
                    _PARAM, ip, port, self.lid, self.page_ids,
                )
                time.sleep(random.uniform(0, 0.003))
            # 最后一次发布后验证
            r = self.m._r
            ip_port = f"{ip}:{port}"
            for pid in self.page_ids:
                cprov = r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov")
                # 由于 evict 线程不驱逐 pub_workers 的条目，pub 结果应存在
                if ip_port not in cprov:
                    # evict 线程有可能驱逐了 pub_workers 的条目（合法），
                    # 再 publish 一次确认幂等性
                    self.m.publish_pages_complete(
                        _PARAM, ip, port, self.lid, [pid],
                    )
                    cprov2 = r.smembers(f"{_PX}:page:{_PARAM}:{pid}:{self.lid}:cprov")
                    if ip_port not in cprov2:
                        errors.append(f"{ip_port} page {pid} publish 后仍不在 cprov")

        def _evictor(ip, port):
            barrier.wait()
            for _ in range(self.ROUNDS):
                self.m.evict_pages(
                    _PARAM, ip, port,
                    list(reversed(self.page_ids)),
                    need_evict_count=4,
                    layout_ids=[self.lid],
                )
                time.sleep(random.uniform(0, 0.003))

        threads = (
            [threading.Thread(target=_publisher, args=(ip, p)) for ip, p in pub_workers] +
            [threading.Thread(target=_evictor,   args=(ip, p)) for ip, p in evict_workers]
        )
        for t in threads: t.start()
        for t in threads: t.join()

        self.assertEqual(errors, [], "\n".join(errors))


class TestEndLenConcurrent(unittest.TestCase):
    """并发场景下 end_len 精确值正确性测试。

    多线程同时向同一 session 通过覆盖路径（start_len >= 0）写入不满页数据，
    验证 total_len 最终等于所有写入中最大的 end_len，而不是被任何线程高估。
    """

    THREADS   = 8
    PAGE_SIZE = 16

    def setUp(self):
        self.m   = _mgr()
        _flush(self.m._r)
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])
        self.ip, self.port = "10.6.0.1", 7600

    def test_concurrent_overwrite_with_partial_end_len(self):
        """N 个线程各自覆盖写不同位置（不重叠分段），各自使用不满页的 end_len。
        结束后 total_len 应等于所有段中最大 end_len。

        每个线程负责 pages[i*2 : i*2+2]，最后一页不满 5 token：
          end_len_i = i*2*page_size + page_size + 5
        预期 total_len = max(end_len_i) = (THREADS-1)*2*ps + ps + 5
        """
        ps       = self.PAGE_SIZE
        sid      = f"s-conc-el-{uuid.uuid4().hex[:8]}"
        barrier  = threading.Barrier(self.THREADS)
        errors   = []

        def _write(thread_idx):
            start_page = thread_idx * 2
            start_len  = start_page * ps
            end_len    = start_len + ps + 5          # 最后一页仅 5 token
            pids       = [start_page, start_page + 1]
            barrier.wait()
            self.m.publish_pages_complete(
                _PARAM, self.ip, self.port, self.lid, pids,
                session_id=sid, page_size=ps,
                start_len=start_len, end_len=end_len,
            )

        threads = [threading.Thread(target=_write, args=(i,)) for i in range(self.THREADS)]
        for t in threads: t.start()
        for t in threads: t.join()

        info = self.m.get_session_info(_PARAM, sid)
        # 最大 end_len 来自最后一个线程（thread THREADS-1）
        expected_total = (self.THREADS - 1) * 2 * ps + ps + 5
        actual_total   = info["total_len"]
        self.assertEqual(
            actual_total, expected_total,
            msg=f"total_len={actual_total}，期望={expected_total}；"
                f"并发 end_len 计算可能存在高估（旧 Bug 残留）",
        )

    def test_concurrent_mixed_append_and_overwrite_end_len(self):
        """追加路径（start_len=-1）与覆盖路径（end_len 精确）混合并发。

        - 追加线程（4 个）各自追加 2 页，total_len 贡献 = 2*ps per thread
        - 覆盖线程（4 个）覆盖追加后的页，使用不满页 end_len
        验证最终 total_len >= 追加贡献，且不超过理论最大值。
        """
        ps      = self.PAGE_SIZE
        sid     = f"s-conc-mix-{uuid.uuid4().hex[:8]}"
        # 先填充 16 页
        pids_base = list(range(16))
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, pids_base,
            session_id=sid, page_size=ps, start_len=-1,
        )
        base_total = 16 * ps   # = 256
        barrier = threading.Barrier(self.THREADS)

        def _overwrite(thread_idx):
            start_len = thread_idx * 2 * ps
            end_len   = start_len + ps + 7   # 最后一页 7 token
            barrier.wait()
            self.m.publish_pages_complete(
                _PARAM, self.ip, self.port, self.lid,
                [thread_idx * 2, thread_idx * 2 + 1],
                session_id=sid, page_size=ps,
                start_len=start_len, end_len=end_len,
            )

        threads = [threading.Thread(target=_overwrite, args=(i,)) for i in range(self.THREADS)]
        for t in threads: t.start()
        for t in threads: t.join()

        info = self.m.get_session_info(_PARAM, sid)
        # 所有覆盖路径的 end_len 均 < base_total=256，total_len 不应减小
        self.assertEqual(
            info["total_len"], base_total,
            msg=f"total_len={info['total_len']} 不应比初始 {base_total} 小",
        )


# ===========================================================================
# Bug-fix 回归测试
# ===========================================================================

class TestBugFix_LuaTotalLenHINRBY(unittest.TestCase):
    """Bug 4 回归：_LUA_PAGE_PUBLISH_COMPLETE_WITH_SESSION 满页追加路径
    改用 HINCRBY 原子递增，防止并发 Read-Modify-Write 竞争导致 total_len 丢失。

    修复前：`old_total + page_size` 在 Lua eval 间不原子，并发写时互相覆盖。
    修复后：`HINCRBY total_len page_size` 原子递增，N 个并发各贡献恰好 1*page_size。
    """

    PAGE_SIZE  = 16
    THREADS    = 32   # 高并发放大竞争窗口

    def setUp(self):
        self.m    = _mgr()
        _flush(self.m._r)
        self.ip   = "10.7.0.1"
        self.port = 7700
        self.lid  = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])

    def test_concurrent_append_total_len_correct(self):
        """N 个线程各自追加 1 个满页（start_len=-1, end_len=-1），
        最终 total_len 应等于 N * page_size，无丢失。"""
        sid = f"s-hincrby-{uuid.uuid4().hex[:8]}"
        barrier = threading.Barrier(self.THREADS)

        def _append(pid):
            barrier.wait()
            self.m.publish_pages_complete(
                _PARAM, self.ip, self.port, self.lid, [pid],
                session_id=sid, page_size=self.PAGE_SIZE,
                start_len=-1, end_len=-1,   # 满页追加路径
            )

        threads = [threading.Thread(target=_append, args=(i,)) for i in range(self.THREADS)]
        for t in threads: t.start()
        for t in threads: t.join()

        info = self.m.get_session_info(_PARAM, sid)
        expected = self.THREADS * self.PAGE_SIZE
        self.assertEqual(
            info["total_len"], expected,
            msg=f"total_len={info['total_len']}，期望={expected}；"
                f"差值 {expected - info['total_len']} 说明有追加丢失（Lua 并发竞争）"
        )

    def test_single_append_total_len_increments(self):
        """单线程多次追加，每次 total_len 精确递增 page_size。"""
        sid = f"s-single-incr-{uuid.uuid4().hex[:8]}"
        N = 5
        for i in range(N):
            self.m.publish_pages_complete(
                _PARAM, self.ip, self.port, self.lid, [i],
                session_id=sid, page_size=self.PAGE_SIZE,
                start_len=-1, end_len=-1,
            )
            info = self.m.get_session_info(_PARAM, sid)
            self.assertEqual(
                info["total_len"], (i + 1) * self.PAGE_SIZE,
                f"第 {i+1} 次追加后 total_len 应为 {(i+1)*self.PAGE_SIZE}"
            )

    def test_partial_last_page_uses_max_not_hincrby(self):
        """末页不满（end_len > 0）应走 max(old, end_len) 路径，而非 HINCRBY。
        验证不满页场景 total_len 精确等于 end_len。"""
        sid = f"s-partial-{uuid.uuid4().hex[:8]}"
        ps = self.PAGE_SIZE
        partial_end = ps + 7   # 第 2 页只有 7 token

        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, [0, 1],
            session_id=sid, page_size=ps,
            start_len=-1, end_len=partial_end,  # 末页不满
        )
        info = self.m.get_session_info(_PARAM, sid)
        self.assertEqual(
            info["total_len"], partial_end,
            f"不满页 total_len 应精确等于 end_len={partial_end}"
        )

    def test_mixed_full_and_partial_pages_concurrent(self):
        """满页追加线程（HINCRBY）与不满页覆盖线程（max）并发，
        最终 total_len 应 >= max(各线程 end_len)，无竞争覆盖。"""
        sid = f"s-mixed-{uuid.uuid4().hex[:8]}"
        ps = self.PAGE_SIZE
        N_FULL = 8
        N_PARTIAL = 4
        barrier = threading.Barrier(N_FULL + N_PARTIAL)

        # 先写 N_FULL + N_PARTIAL 页作为基础（为覆盖线程占位）
        base_pids = list(range(N_FULL + N_PARTIAL))
        self.m.publish_pages_complete(
            _PARAM, self.ip, self.port, self.lid, base_pids,
            session_id=sid, page_size=ps, start_len=-1, end_len=-1,
        )
        base_total = (N_FULL + N_PARTIAL) * ps

        max_end = [0]
        max_lock = threading.Lock()

        def _full_append(pid):
            barrier.wait()
            self.m.publish_pages_complete(
                _PARAM, self.ip, self.port, self.lid, [pid + 100],
                session_id=sid, page_size=ps, start_len=-1, end_len=-1,
            )

        def _partial_overwrite(idx):
            barrier.wait()
            start = idx * ps
            end   = start + ps - 3   # 不满 3 token
            self.m.publish_pages_complete(
                _PARAM, self.ip, self.port, self.lid, [idx],
                session_id=sid, page_size=ps,
                start_len=start, end_len=end,
            )
            with max_lock:
                max_end[0] = max(max_end[0], end)

        threads = (
            [threading.Thread(target=_full_append, args=(i,)) for i in range(N_FULL)] +
            [threading.Thread(target=_partial_overwrite, args=(i,)) for i in range(N_PARTIAL)]
        )
        for t in threads: t.start()
        for t in threads: t.join()

        info = self.m.get_session_info(_PARAM, sid)
        # 满页追加使 total_len 增长到 base_total + N_FULL*ps，
        # 不满页覆盖的 end < base_total，不应减小
        final_total = info["total_len"]
        self.assertGreaterEqual(
            final_total, base_total,
            f"total_len={final_total} 不应比初始 {base_total} 小（不满页覆盖不得减小）"
        )


# ===========================================================================
# 7. 死节点订阅者清理 (cleanup_dead_subscribers + _node_watch_tick 集成)
# ===========================================================================

class TestCleanupDeadSubscribers(unittest.TestCase):
    """覆盖 add_session_subscriber 写入的 stale 条目在节点下线后被自动清理。

    动机:订阅者集合 ``gpmm:sess:{param}:{sid}:subs`` 中残留死节点条目时,
    每次 publish 触发的 preload notify 都会走一次 ZMQ TCP 连接尝试,
    阻塞 ~5s 才超时。本组用例固化"dead = all - alive 检测后顺便扫订阅
    集合 SREM 掉死节点"的契约。
    """

    def setUp(self):
        self.m   = _mgr()
        _flush(self.m._r)
        self.sid = "sess1"
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])

        self.alive_ip, self.alive_port = "10.0.5.1", 5001
        self.dead_ip,  self.dead_port  = "10.0.5.2", 5002

    # ---- 直接调用 cleanup_dead_subscribers ----

    def test_cleanup_removes_dead_json_subscriber(self):
        """JSON 编码格式的订阅者(新版)按 ip+port 匹配并 SREM。"""
        _lifecycle_subscriber_acquire(self.m,
            _PARAM, self.sid, self.dead_ip, self.dead_port,
            ipc_path="/tmp/dead.ipc",
        )
        _lifecycle_subscriber_acquire(self.m,
            _PARAM, self.sid, self.alive_ip, self.alive_port,
            ipc_path="/tmp/alive.ipc",
        )
        n = self.m.cleanup_dead_subscribers(self.dead_ip, self.dead_port)
        self.assertEqual(n, 1)
        subs = self.m.get_session_subscribers(_PARAM, self.sid)
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0][0], self.alive_ip)
        self.assertEqual(subs[0][1], self.alive_port)

    def test_cleanup_removes_dead_legacy_string_subscriber(self):
        """兼容旧版 ``ip:port`` 字符串成员(rolling restart 残留)。"""
        sub_key = f"{_PX}:sess:{_PARAM}:{self.sid}:subs"
        # 直接写入旧格式成员模拟 rolling restart 场景
        self.m._r.sadd(sub_key, f"{self.dead_ip}:{self.dead_port}")
        self.m._r.sadd(sub_key, f"{self.alive_ip}:{self.alive_port}")
        n = self.m.cleanup_dead_subscribers(self.dead_ip, self.dead_port)
        self.assertEqual(n, 1)
        members = self.m._r.smembers(sub_key)
        self.assertNotIn(f"{self.dead_ip}:{self.dead_port}", members)
        self.assertIn(f"{self.alive_ip}:{self.alive_port}", members)

    def test_cleanup_does_not_match_different_port_same_ip(self):
        """同 IP 不同 port 的订阅者不应被误清理。"""
        _lifecycle_subscriber_acquire(self.m,
            _PARAM, self.sid, self.dead_ip, self.dead_port, ipc_path="/tmp/a.ipc",
        )
        # 同 IP 但端口不一样,模拟另一个进程
        _lifecycle_subscriber_acquire(self.m,
            _PARAM, self.sid, self.dead_ip, self.dead_port + 1, ipc_path="/tmp/b.ipc",
        )
        n = self.m.cleanup_dead_subscribers(self.dead_ip, self.dead_port)
        self.assertEqual(n, 1)
        subs = self.m.get_session_subscribers(_PARAM, self.sid)
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0][1], self.dead_port + 1)

    def test_cleanup_ignores_different_ipc_path(self):
        """匹配只看 (ip, port),与 ipc_path 无关 — 同节点不同 ipc 实例都算 dead。"""
        _lifecycle_subscriber_acquire(self.m,
            _PARAM, self.sid, self.dead_ip, self.dead_port, ipc_path="/tmp/a.ipc",
        )
        _lifecycle_subscriber_acquire(self.m,
            _PARAM, self.sid, self.dead_ip, self.dead_port, ipc_path="/tmp/b.ipc",
        )
        # 编码格式 sort_keys 后两条 JSON 不同(ipc_path 不同),都应被清掉
        n = self.m.cleanup_dead_subscribers(self.dead_ip, self.dead_port)
        self.assertEqual(n, 2)
        self.assertEqual(self.m.get_session_subscribers(_PARAM, self.sid), [])

    def test_cleanup_across_multiple_sessions_and_params(self):
        """跨多个 session、多个 param 的订阅条目都要扫到并清理。"""
        param2 = _PARAM + "_2"
        self.m.register_layout(param2, _DEFAULT_LAYOUTS)
        for sid in ["sess_A", "sess_B", "sess_C"]:
            _lifecycle_subscriber_acquire(self.m,
                _PARAM, sid, self.dead_ip, self.dead_port, ipc_path=f"/tmp/{sid}.ipc",
            )
            _lifecycle_subscriber_acquire(self.m,
                param2, sid, self.dead_ip, self.dead_port, ipc_path=f"/tmp/{sid}.ipc",
            )
        n = self.m.cleanup_dead_subscribers(self.dead_ip, self.dead_port)
        self.assertEqual(n, 6)  # 3 sessions × 2 params
        for p in [_PARAM, param2]:
            for sid in ["sess_A", "sess_B", "sess_C"]:
                self.assertEqual(self.m.get_session_subscribers(p, sid), [])

    def test_cleanup_noop_when_nothing_to_clean(self):
        """没有任何订阅条目时 cleanup 安全返回 0,不报错。"""
        n = self.m.cleanup_dead_subscribers(self.dead_ip, self.dead_port)
        self.assertEqual(n, 0)

    def test_cleanup_skips_malformed_member(self):
        """格式异常的成员 (既不是 JSON 也不是 ip:port) 被跳过,不影响其他成员清理。"""
        sub_key = f"{_PX}:sess:{_PARAM}:{self.sid}:subs"
        self.m._r.sadd(sub_key, "garbage_not_json_not_ip_port")
        self.m._r.sadd(sub_key, f"{self.dead_ip}:{self.dead_port}")
        n = self.m.cleanup_dead_subscribers(self.dead_ip, self.dead_port)
        self.assertEqual(n, 1)
        # garbage 仍在,死节点已清
        members = self.m._r.smembers(sub_key)
        self.assertIn("garbage_not_json_not_ip_port", members)
        self.assertNotIn(f"{self.dead_ip}:{self.dead_port}", members)


class TestNodeWatchTickClearsDeadSubscribers(unittest.TestCase):
    """_node_watch_tick 在发现死节点后,顺便清理 subs 集合(集成测试)。

    这是修订单提到的端到端验证:残留订阅条目随 dead-node 检测自动消亡,
    避免 publish 触发 ZMQ 5s 超时。
    """

    def setUp(self):
        self.m   = _mgr()
        # 同 TestNodeWatchAllMinusAlive.setUp：覆盖 debounce 阈值为 1。
        self.m._miss_threshold = 1
        _flush(self.m._r)
        self.lid = self.m.register_layout(_PARAM, _DEFAULT_LAYOUTS)
        self.m.set_layout_candidate_groups(_PARAM, [[self.lid]])

        self.alive_ip, self.alive_port = "10.0.6.1", 6001
        self.dead_ip,  self.dead_port  = "10.0.6.2", 6002

        # 注册订阅者(死节点 + 活节点各一条)
        self.sid = "sess_watch"
        _lifecycle_subscriber_acquire(self.m,
            _PARAM, self.sid, self.dead_ip, self.dead_port, ipc_path="/tmp/d.ipc",
        )
        _lifecycle_subscriber_acquire(self.m,
            _PARAM, self.sid, self.alive_ip, self.alive_port, ipc_path="/tmp/a.ipc",
        )

        # 模拟 ServiceRegistry 的 alive / all-index 接口
        self._alive_nodes = [(self.alive_ip, self.alive_port)]
        self._all_nodes   = [
            (self.alive_ip, self.alive_port),
            (self.dead_ip,  self.dead_port),
        ]
        self._removed_calls: list = []

        self.m._query_func           = lambda: list(self._alive_nodes)
        self.m._all_nodes_query_func = lambda: list(self._all_nodes)

        def _remove_fn(ip, port):
            self._removed_calls.append((ip, port))
            self._all_nodes = [e for e in self._all_nodes if e != (ip, port)]
            return True
        self.m._remove_all_node_func = _remove_fn

    def test_tick_clears_dead_subscriber_entry(self):
        """tick 一次后死节点应从订阅集合中消失,活节点保留。"""
        self.m._node_watch_tick()
        subs = self.m.get_session_subscribers(_PARAM, self.sid)
        ip_ports = {(s[0], s[1]) for s in subs}
        self.assertNotIn((self.dead_ip, self.dead_port), ip_ports)
        self.assertIn((self.alive_ip, self.alive_port), ip_ports)

    def test_tick_clears_subs_even_without_cprov(self):
        """死节点从未发布过 page (没有 cprov) 时,subs 清理仍要发生。

        这是修订单覆盖的核心场景:订阅者节点崩溃但本身不是 publisher,
        旧实现只清 cprov、不会动 subs,导致条目永久残留。
        """
        # 死节点没 publish,但订阅了
        # 重置:确保只有 alive 节点有 cprov
        for pid in [0, 1]:
            self.m.publish_pages_complete(
                _PARAM, self.alive_ip, self.alive_port, self.lid, [pid],
            )
        self.m._node_watch_tick()
        subs = self.m.get_session_subscribers(_PARAM, self.sid)
        ip_ports = {(s[0], s[1]) for s in subs}
        self.assertNotIn((self.dead_ip, self.dead_port), ip_ports)
        # all-index 也已清理
        self.assertIn((self.dead_ip, self.dead_port), self._removed_calls)

    def test_tick_idempotent_second_call_noop(self):
        """第二次 tick 时 dead_set 已空,subs 清理也不会再被触发。"""
        self.m._node_watch_tick()
        self._removed_calls.clear()
        # 死节点已从 all_nodes 中被 _remove_fn 删除,第二次 tick 应 no-op
        self.m._node_watch_tick()
        self.assertEqual(self._removed_calls, [])
        # subs 状态保持
        subs = self.m.get_session_subscribers(_PARAM, self.sid)
        ip_ports = {(s[0], s[1]) for s in subs}
        self.assertEqual(ip_ports, {(self.alive_ip, self.alive_port)})
# ===========================================================================
# 入口
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
