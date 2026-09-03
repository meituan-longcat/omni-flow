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
sys.path.insert(0, _PROJ_ROOT)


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
    from omni_flow.compute_flow.utils.shared_kv_and_weight import (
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
    from omni_flow.compute_flow.utils.shared_kv_and_weight import (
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
    from omni_flow.compute_flow.utils.shared_kv_and_weight import (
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
    from omni_flow.compute_flow.utils.shared_kv_and_weight import (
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
