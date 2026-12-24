"""omni_flow.compute_flow.utils.kv_pool_barrier.wait 单测。

5 个用例：
  - 无环境变量时立即返回（向后兼容）
  - 3 个线程并发 wait + mock redis，所有成员到齐后一起放行
  - 成员不足时 timeout 抛 TimeoutError
  - barrier name 中含冒号（namespace）能正确解析
  - env_value 解析格式

跑法（项目根目录执行）::

    /home/fluentllmenv/bin/python3.11 \\
        omni_flow/compute_flow/utils/tests/test_kv_pool_barrier.py

或 source 项目环境后::

    source omni_flow/deploy/create_env_fluentllm.sh
    python -m omni_flow.compute_flow.utils.tests.test_kv_pool_barrier
"""

from __future__ import annotations

import os
import sys
import threading
import time

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.abspath(os.path.join(_TEST_DIR, "..", "..", "..", ".."))
# Support direct script execution without overriding an already bootstrapped
# SGLang import order when this module is collected with other contract tests.
if _PROJ_ROOT not in {os.path.abspath(entry or os.curdir) for entry in sys.path}:
    sys.path.append(_PROJ_ROOT)


# ---------------------------------------------------------------------------
# 工具：mock Redis（只实现 incrby / incr / get / expire）
# ---------------------------------------------------------------------------


class _FakeRedis:
    def __init__(self):
        self.kv = {}
        self.lock = threading.Lock()

    def incrby(self, name, amount):
        with self.lock:
            v = int(self.kv.get(name, 0)) + int(amount)
            self.kv[name] = v
            return v

    def incr(self, name):
        return self.incrby(name, 1)

    def get(self, name):
        with self.lock:
            return self.kv.get(name)

    def expire(self, name, ttl):
        return True

    def hsetnx(self, name, field, value):
        with self.lock:
            entries = self.kv.setdefault(name, {})
            if field in entries:
                return 0
            entries[field] = value
            return 1

    def hget(self, name, field):
        with self.lock:
            return self.kv.get(name, {}).get(field)

    def hgetall(self, name):
        with self.lock:
            return dict(self.kv.get(name, {}))


def test_device_capacity_uses_one_snapshot_and_equal_tokens(monkeypatch):
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb

    name = "omni_flow:kv_capacity:g:0:1:epoch"
    monkeypatch.setenv(kvb.ENV_KV_CAPACITY_GROUPS, f"{name}:2")
    monkeypatch.setenv("OMNI_FLOW_KV_LOCAL_DEVICE_IDS", "1")
    redis = _FakeRedis()
    outcomes = {}

    def submit(member, cell, free):
        outcomes[member] = kvb.negotiate_device_capacity(
            member_id=member, pool_id=member, free_bytes=free,
            bytes_per_token=cell, mem_fraction_static=0.8,
            reserve_bytes=180,
            device_id=0, redis_client=redis, timeout=2, poll_interval=0.01,
        )

    threads = [
        threading.Thread(target=submit, args=("thinker", 4, 1000)),
        threading.Thread(target=submit, args=("talker", 1, 900)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=3)
        assert not thread.is_alive()
    # (900 free - 2*180 reserved) / (4+1) bytes per token.
    assert outcomes == {"thinker": 108, "talker": 108}


def test_device_capacity_rejects_insufficient_reserve():
    from omni_flow.compute_flow.utils.kv_pool_barrier import _calculate_capacity

    proposals = [
        dict(member_id="a", pool_id="a", free_bytes=1000,
             bytes_per_token=1, mem_fraction_static=0.5, reserve_bytes=999),
        dict(member_id="b", pool_id="b", free_bytes=1000,
             bytes_per_token=1, mem_fraction_static=0.5, reserve_bytes=999),
    ]
    try:
        _calculate_capacity(proposals, "a")
    except ValueError as exc:
        assert "cannot fit one token" in str(exc)
    else:
        raise AssertionError("KV pools were accepted without a token of headroom")


def test_three_independent_roles_share_one_device_budget():
    from omni_flow.compute_flow.utils.kv_pool_barrier import _calculate_capacity

    proposals = [
        dict(member_id=name, pool_id=name, free_bytes=free,
             bytes_per_token=cell, mem_fraction_static=static,
             reserve_bytes=reserve)
        for name, free, cell, static, reserve in (
            ("thinker", 1000, 4, 0.90, 100),
            ("talker", 900, 2, 0.85, 150),
            ("reasoner", 950, 3, 0.80, 200),
        )
    ]
    # The smallest free reading minus all three reserves leaves 450 bytes.
    # Three physical pools receive 450 // (4+2+3) = 50 tokens.
    assert {_calculate_capacity(proposals, name)
            for name in ("thinker", "talker", "reasoner")} == {50}
    assert 50 * (4 + 2 + 3) <= 900 - (100 + 150 + 200)


def test_four_roles_count_a_shared_physical_pool_once():
    from omni_flow.compute_flow.utils.kv_pool_barrier import _calculate_capacity

    proposals = [
        dict(member_id=name, pool_id=pool, free_bytes=1000,
             bytes_per_token=cell, mem_fraction_static=0.8,
             reserve_bytes=200)
        for name, pool, cell in (
            ("thinker_rank0", "thinker", 4),
            ("thinker_rank1", "thinker", 5),
            ("talker", "talker", 2),
            ("reasoner", "reasoner", 1),
        )
    ]
    expected = 200 // (5 + 2 + 1)
    assert all(_calculate_capacity(proposals, item["member_id"]) == expected
               for item in proposals)


def test_three_role_explicit_token_shares_and_default_one():
    from omni_flow.compute_flow.utils.kv_pool_barrier import _calculate_capacity

    proposals = [
        dict(member_id=name, pool_id=name, free_bytes=1000,
             bytes_per_token=cell, mem_fraction_static=0.9,
             reserve_bytes=100, token_share=share)
        for name, cell, share in (
            ("thinker", 4, 2), ("talker", 2, None), ("reasoner", 3, 0.5),
        )
    ]
    capacities = {item["member_id"]: _calculate_capacity(proposals, item["member_id"])
                  for item in proposals}
    assert capacities == {"thinker": 120, "talker": 60, "reasoner": 30}
    assert sum(capacities[item["member_id"]] * item["bytes_per_token"]
               for item in proposals) <= 1000 - 3 * 100


def test_three_member_quorum_waits_for_every_role(monkeypatch):
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb

    name = "omni_flow:kv_capacity:g:0:1:epoch"
    monkeypatch.setenv(kvb.ENV_KV_CAPACITY_GROUPS, f"{name}:3")
    monkeypatch.setenv("OMNI_FLOW_KV_LOCAL_DEVICE_IDS", "1")
    redis = _FakeRedis()
    entered = threading.Event()
    outcomes = {}

    def submit(member, cell):
        entered.set()
        outcomes[member] = kvb.negotiate_device_capacity(
            member_id=member, pool_id=member, free_bytes=1000,
            bytes_per_token=cell, mem_fraction_static=0.8,
            reserve_bytes=200, device_id=0, redis_client=redis,
            timeout=2, poll_interval=0.01,
        )

    first = [threading.Thread(target=submit, args=(name, cell))
             for name, cell in (("a", 4), ("b", 2))]
    for thread in first:
        thread.start()
    assert entered.wait(1)
    time.sleep(0.03)
    assert outcomes == {}
    third = threading.Thread(target=submit, args=("c", 2))
    third.start()
    for thread in (*first, third):
        thread.join(timeout=3)
        assert not thread.is_alive()
    assert outcomes == {"a": 50, "b": 50, "c": 50}


def test_shared_pool_identity_uses_graph_resource(monkeypatch):
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb
    from omni_flow.compute_flow.llm.shared_kv_and_weight import (
        SharedKVAndWeightManager,
    )

    from types import SimpleNamespace
    import torch
    monkeypatch.setenv(kvb.ENV_KV_CAPACITY_GROUPS, "omni_flow:kv_capacity:g:0:0:e:2")
    monkeypatch.delenv("OMNI_FLOW_KV_LOCAL_DEVICE_IDS", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=2048))
    monkeypatch.setenv("__OMNI_FLOW_ROLE__", "talker")
    monkeypatch.setenv("OMNI_FLOW_V2_CLIENT_CONFIG_JSON", (
        '{"equivalents":{"kv_cache":"talker_kv_cache"}}'
    ))
    captured = {}

    def capture(**kwargs):
        captured.update(kwargs)
        return 12

    monkeypatch.setattr(kvb, "negotiate_device_capacity", capture)
    assert SharedKVAndWeightManager.negotiate_device_kv_capacity(
        free_bytes=1024, bytes_per_token=8,
        mem_fraction_static=0.8, reserve_bytes=100,
        token_share=None,
        shared_pool=True, rank=0, device_id=0, device_type="cuda",
    ) == 12
    assert captured["pool_id"] == "shared:talker_kv_cache"
    assert captured["device_total_bytes"] == 2048
    assert captured["reserve_bytes"] == 410
    assert SharedKVAndWeightManager.negotiate_device_kv_capacity(
        free_bytes=1024, bytes_per_token=8,
        mem_fraction_static=0.8, reserve_bytes=100, fixed_reserve_bytes=64,
        token_share=None, shared_pool=True, rank=0, device_id=0, device_type="cuda",
    ) == 12
    assert captured["reserve_bytes"] == 474


def test_runtime_reserve_is_independent_of_weight_loading_order(monkeypatch):
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager

    monkeypatch.setenv(kvb.ENV_KV_CAPACITY_GROUPS, "omni_flow:kv_capacity:g:0:0:e:2")
    monkeypatch.delenv("OMNI_FLOW_KV_LOCAL_DEVICE_IDS", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=10000))
    proposals = []
    monkeypatch.setattr(kvb, "negotiate_device_capacity", lambda **kw: proposals.append(kw) or 1)
    for pre_load_reserve in (100, 1200, 2000):
        SharedKVAndWeightManager.negotiate_device_kv_capacity(
            free_bytes=4000, bytes_per_token=16, mem_fraction_static=0.8,
            reserve_bytes=pre_load_reserve, token_share=1, shared_pool=True,
            rank=0, device_id=0, device_type="cuda",
        )
    assert {item["reserve_bytes"] for item in proposals} == {2000}
    assert {item["device_total_bytes"] for item in proposals} == {10000}


def test_runtime_reserve_uses_actual_local_device_capacity(monkeypatch):
    from types import SimpleNamespace
    import torch
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager

    monkeypatch.setenv(kvb.ENV_KV_CAPACITY_GROUPS,
        "omni_flow:kv_capacity:g:0:0:e:2;omni_flow:kv_capacity:g:0:1:e:2")
    monkeypatch.delenv("OMNI_FLOW_KV_LOCAL_DEVICE_IDS", raising=False)
    monkeypatch.setattr(torch.xpu, "get_device_properties",
        lambda device: SimpleNamespace(total_memory=(10000, 20000)[device]))
    proposals = []
    monkeypatch.setattr(kvb, "negotiate_device_capacity", lambda **kw: proposals.append(kw) or 1)
    for device_id in (0, 1):
        SharedKVAndWeightManager.negotiate_device_kv_capacity(
            free_bytes=4000, bytes_per_token=16, mem_fraction_static=0.8,
            reserve_bytes=100, token_share=1, shared_pool=False,
            rank=device_id, device_id=device_id, device_type="xpu",
        )
    assert [item["reserve_bytes"] for item in proposals] == [2000, 4000]


def test_uncoordinated_backend_does_not_probe_device(monkeypatch):
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
    monkeypatch.delenv(kvb.ENV_KV_CAPACITY_GROUPS, raising=False)
    assert SharedKVAndWeightManager.negotiate_device_kv_capacity(
        free_bytes=4000, bytes_per_token=16, mem_fraction_static=0.8,
        reserve_bytes=100, token_share=1, shared_pool=False,
        rank=0, device_id=0, device_type="cpu",
    ) is None


def test_capacity_rejects_inconsistent_physical_device_identity():
    import pytest
    from omni_flow.compute_flow.utils.kv_pool_barrier import _calculate_capacity
    a = dict(member_id="a", pool_id="shared", free_bytes=1000,
        bytes_per_token=8, mem_fraction_static=0.9, reserve_bytes=200,
        device_total_bytes=2000)
    for conflicting in (3000, None, True, -1):
        with pytest.raises(ValueError, match="physical device memory"):
            _calculate_capacity([a, dict(a, member_id="b", device_total_bytes=conflicting)], "a")


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------


def test_wait_no_env_returns_immediately():
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb

    os.environ.pop(kvb.ENV_KV_BARRIERS, None)
    kvb.wait(timeout=0.1)  # 应立即返回
    print("  ✓ test_wait_no_env_returns_immediately")


def test_wait_three_member_concurrent():
    """3 个线程并发 wait，所有 barrier 抵达后一起放行。"""
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb

    name = "test:bar:abc"
    os.environ[kvb.ENV_KV_BARRIERS] = f"{name}:3"

    fake = _FakeRedis()
    results = []
    barrier_start = threading.Barrier(3)

    def worker(i):
        barrier_start.wait()  # 让 3 个线程几乎同时 INCR
        t0 = time.time()
        kvb.wait(timeout=10.0, poll_interval=0.05, redis_client=fake)
        results.append(time.time() - t0)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    assert len(results) == 3
    # 三个 wait 都应该几秒内完成
    assert all(r < 5 for r in results), f"耗时异常: {results}"
    # Redis 计数最终应等于 3
    assert int(fake.kv[name]) == 3
    os.environ.pop(kvb.ENV_KV_BARRIERS, None)
    print("  ✓ test_wait_three_member_concurrent")


def test_wait_timeout_when_short():
    """成员不到齐，超时应抛 TimeoutError。"""
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb

    name = "test:bar:short"
    os.environ[kvb.ENV_KV_BARRIERS] = f"{name}:5"  # 期望 5 个，但只我一个 INCR
    fake = _FakeRedis()
    try:
        kvb.wait(timeout=0.6, poll_interval=0.1, redis_client=fake)
    except TimeoutError as e:
        assert "1/5" in str(e)
        os.environ.pop(kvb.ENV_KV_BARRIERS, None)
        print("  ✓ test_wait_timeout_when_short")
        return
    os.environ.pop(kvb.ENV_KV_BARRIERS, None)
    raise AssertionError("expected TimeoutError")


def test_parse_barriers_handles_colons_in_name():
    """barrier name 自身含冒号（namespace）也能正确拆分。"""
    from omni_flow.compute_flow.utils.kv_pool_barrier import _parse_barriers

    out = _parse_barriers("omni_flow:kv_barrier:g:0:0:abc:3;simple:5")
    assert out == [("omni_flow:kv_barrier:g:0:0:abc", 3), ("simple", 5)]
    print("  ✓ test_parse_barriers_handles_colons_in_name")


def test_parse_barriers_rejects_malformed_launch_metadata():
    from omni_flow.compute_flow.utils.kv_pool_barrier import _parse_barriers

    for value in ("missing-count", "name:0", ":2", "name:not-an-int"):
        try:
            _parse_barriers(value)
        except ValueError:
            continue
        raise AssertionError(f"expected malformed barrier to fail: {value!r}")
    print("  ✓ test_parse_barriers_rejects_malformed_launch_metadata")


def test_wait_fails_closed_when_arrival_cannot_be_recorded():
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb

    class _BrokenRedis(_FakeRedis):
        def incrby(self, name, amount):
            raise ConnectionError("redis unavailable")

    os.environ[kvb.ENV_KV_BARRIERS] = "test:bar:broken:2"
    try:
        try:
            kvb.wait(timeout=0.1, redis_client=_BrokenRedis())
        except RuntimeError as exc:
            assert "INCRBY" in str(exc)
        else:
            raise AssertionError("expected failed arrival to abort the barrier")
    finally:
        os.environ.pop(kvb.ENV_KV_BARRIERS, None)
    print("  ✓ test_wait_fails_closed_when_arrival_cannot_be_recorded")


def test_shared_kv_and_weight_kv_pool_barrier_method_no_op():
    """SharedKVAndWeightManager.kv_pool_barrier 实例方法在无环境变量时立即返回。

    覆盖 ``RequestCache``（基类派生）也能用 ``self.kv_pool_barrier()`` 的链路。
    """
    from omni_flow.compute_flow.llm.shared_kv_and_weight import (
        SharedKVAndWeightManager,
    )
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb

    # 用一个绕过 MemoryManagerClient 构造的子类，纯测方法行为
    class _Fake(SharedKVAndWeightManager):
        def __init__(self):
            pass  # 不调 super().__init__()，避免 redis 依赖

    os.environ.pop(kvb.ENV_KV_BARRIERS, None)
    _Fake().kv_pool_barrier(timeout=0.05)
    print("  ✓ test_shared_kv_and_weight_kv_pool_barrier_method_no_op")


def test_shared_kv_negotiation_owns_launch_identity_policy():
    from omni_flow.compute_flow.utils import kv_pool_barrier as kvb
    from omni_flow.compute_flow.llm.shared_kv_and_weight import (
        SharedKVAndWeightManager,
    )

    class _Fake(SharedKVAndWeightManager):
        def __init__(self):
            self.call = None

        def sync_global_params_page_count(self, **kwargs):
            self.call = kwargs
            return 7

    previous = {
        name: os.environ.get(name)
        for name in (
            kvb.ENV_KV_SYNC_EXPECTED_AUTO,
            "__OMNI_FLOW_ROLE__",
            "__OMNI_FLOW_INSTANCE_ID__",
        )
    }
    try:
        os.environ[kvb.ENV_KV_SYNC_EXPECTED_AUTO] = "3"
        os.environ["__OMNI_FLOW_ROLE__"] = "diffusion"
        os.environ["__OMNI_FLOW_INSTANCE_ID__"] = "2"
        manager = _Fake()
        assert manager.negotiate_global_params_page_count(
            name="kv_cache",
            page_size=64,
            device="cuda:1",
            proposed_page_count=9,
            participant_id="tp1",
        ) == 7
        assert manager.call["expected_member_count"] == 3
        assert manager.call["member_id"] == "diffusion:2:cuda:1:tp1"
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    print("  ✓ test_shared_kv_negotiation_owns_launch_identity_policy")


def test_shared_kv_negotiation_rejects_unfinalized_or_incompatible_result():
    from omni_flow.compute_flow.llm.shared_kv_and_weight import (
        SharedKVAndWeightManager,
    )

    class _Params:
        def __init__(self, response):
            self.response = response

        def sync_global_params_page_count(self, **_kwargs):
            return self.response

    manager = object.__new__(SharedKVAndWeightManager)
    manager.params_manager = _Params(
        {
            "page_count": 7,
            "page_size": 64,
            "member_count": 1,
            "expected_member_count": 2,
            "finalized": False,
        }
    )
    try:
        manager.sync_global_params_page_count(
            "kv_cache", 64, "cuda:0", 9, expected_member_count=2
        )
    except RuntimeError as exc:
        assert "did not reach quorum" in str(exc)
    else:
        raise AssertionError("unfinalized negotiation must fail closed")

    manager.params_manager.response = {
        "page_count": 7,
        "page_size": 32,
        "member_count": 2,
        "expected_member_count": 2,
        "finalized": True,
    }
    try:
        manager.sync_global_params_page_count(
            "kv_cache", 64, "cuda:0", 9, expected_member_count=2
        )
    except RuntimeError as exc:
        assert "page-size mismatch" in str(exc)
    else:
        raise AssertionError("incompatible page size must fail closed")

    manager.params_manager.response = {
        "page_size": 64,
        "member_count": 2,
        "expected_member_count": 2,
        "finalized": True,
    }
    try:
        manager.sync_global_params_page_count(
            "kv_cache", 64, "cuda:0", 9, expected_member_count=2
        )
    except RuntimeError as exc:
        assert "incomplete metadata" in str(exc)
    else:
        raise AssertionError("finalized negotiation must include page_count")


def test_shared_kv_negotiation_accepts_complete_quorum():
    from omni_flow.compute_flow.llm.shared_kv_and_weight import (
        SharedKVAndWeightManager,
    )

    class _Params:
        def sync_global_params_page_count(self, **_kwargs):
            return {
                "page_count": 7,
                "page_size": 64,
                "member_count": 2,
                "expected_member_count": 2,
                "finalized": True,
            }

    manager = object.__new__(SharedKVAndWeightManager)
    manager.params_manager = _Params()
    assert manager.sync_global_params_page_count(
        "kv_cache", 64, "cuda:0", 9, expected_member_count=2
    ) == 7


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    tests = [
        test_wait_no_env_returns_immediately,
        test_wait_three_member_concurrent,
        test_wait_timeout_when_short,
        test_parse_barriers_handles_colons_in_name,
        test_parse_barriers_rejects_malformed_launch_metadata,
        test_wait_fails_closed_when_arrival_cannot_be_recorded,
        test_shared_kv_and_weight_kv_pool_barrier_method_no_op,
        test_shared_kv_negotiation_owns_launch_identity_policy,
        test_shared_kv_negotiation_rejects_unfinalized_or_incompatible_result,
        test_shared_kv_negotiation_accepts_complete_quorum,
    ]
    fail = 0
    print("=" * 72)
    print("kv_pool_barrier wait helper 测试")
    print("=" * 72)
    for t in tests:
        try:
            t()
        except Exception as e:
            print(f"  ✗ {t.__name__}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            fail += 1
    print(f"\nsummary: {len(tests) - fail} passed, {fail} failed")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


def test_request_cache_reuses_authoritative_worker_count_without_tp_pp_multiplication(monkeypatch):
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager

    monkeypatch.setenv("OMNI_FLOW_KV_SYNC_EXPECTED_AUTO", "4")
    for cls in (RequestCache, SharedKVAndWeightManager):
        manager = object.__new__(cls)
        manager.server_args = SimpleNamespace(tp_size=2, pp_size=2)
        assert manager.resolve_kv_sync_expected() == 4


def test_external_forward_declares_the_same_canonical_kv_axes(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from omni_flow.compute_flow.llm.backends.sglang.external_forward_cache import RequestCache

    for use_mla, axes in ((False, [["0", "1", "2", "3"]]), (True, [["0"]])):
        manager = object.__new__(RequestCache)
        manager.enable_omni_kv_cache = True
        manager.params_manager = Mock()
        config = SimpleNamespace(get_total_num_kv_heads=lambda: 4)
        slot_domain = [dict(rank=rank, mm_endpoint="mm", mm_epoch=1, device=rank) for rank in range(2)]
        group = Mock(world_size=2, rank_in_group=1)
        group.all_gather_object.return_value = slot_domain
        parallel = SimpleNamespace(tp_group=group, attn_tp_group=group,
            attn_dp_enabled=False, num_dp_ranks=1, pp_size=1, dp_rank=0)
        monkeypatch.setattr("sglang.srt.runtime_context.get_parallel", lambda: parallel)
        runner = SimpleNamespace(use_mla_backend=use_mla, device="cpu")
        assert manager.init_buffer(config, object(), runner) is manager
        manager.params_manager.configure_model_layout.assert_called_once()
        call_args, call_kwargs = manager.params_manager.configure_model_layout.call_args
        assert call_args == (2, axes)
        assert call_kwargs["replica_participants"] is None
        assert call_kwargs["slot_domain"] == slot_domain
        assert call_kwargs["cold_slot_domain"] == slot_domain
        assert call_kwargs["data_parallel_rank"] == 0
        assert isinstance(call_kwargs["parallel_strategy"], dict)
        group.all_gather_object.assert_called_once_with(manager.params_manager.model_pool_slot_member.return_value)
        group.all_gather_object.reset_mock()
        declarations = manager.params_manager.global_params_declarations.return_value
        group.all_gather_object.return_value = [declarations, declarations]
        manager.seal_model_pools()
        group.all_gather_object.assert_called_once_with(declarations)
        manager.params_manager.register_local_global_params_management.assert_called_once_with(
            rank=1, coverage=[declarations, declarations])
        manager.params_manager.global_params_final_handle.assert_called_once_with(
            rank=1, coverage=[declarations, declarations], defer_activation=True)
    manager.enable_omni_kv_cache = False
    manager.params_manager.reset_mock()
    manager.init_buffer(config, object(), runner)
    manager.params_manager.configure_model_layout.assert_not_called()
