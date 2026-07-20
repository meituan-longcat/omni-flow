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
# 工具：mock Redis（只实现 incr / get / expire）
# ---------------------------------------------------------------------------


class _FakeRedis:
    def __init__(self):
        self.kv = {}
        self.lock = threading.Lock()

    def incr(self, name):
        with self.lock:
            v = int(self.kv.get(name, 0)) + 1
            self.kv[name] = v
            return v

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


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    tests = [
        test_wait_no_env_returns_immediately,
        test_wait_three_member_concurrent,
        test_wait_timeout_when_short,
        test_parse_barriers_handles_colons_in_name,
        test_shared_kv_and_weight_kv_pool_barrier_method_no_op,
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
