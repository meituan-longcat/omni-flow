"""
load_balance_strategy 单元测试
================================

覆盖范围
--------
1. Redis key 工具函数
   - _sess_key / _sess_cnt_key / _sess_scan_pattern / _cnt_scan_pattern

2. RoundRobinLoadBalanceStrategy
   - 空副本列表 → balance 返回 None
   - 单副本单 dp slot 轮询
   - 单副本多 dp slot：先遍历同副本所有 dp_idx，再切换副本
   - 多副本多 dp slot 轮询顺序
   - count > 1 一次返回多个 slot
   - update_role：副本新增/下线、游标重置逻辑
   - update_role：副本仍存活时游标不重置
   - dp_size=0 的副本不参与轮询

3. BroadcastLoadBalanceStrategy
   - 返回所有存活副本，dp_idx 固定为 -1
   - dp_size=0 的副本不参与广播
   - update_role 后列表同步更新
   - 空副本列表返回空列表

4. SessionLoadBalanceStrategy
   - 新 session：选最小负载 slot，写 Redis，返回正确路由
   - 已存在 session：快速路径，刷新 TTL，返回已绑定 slot
   - 目标节点下线：驱逐 session，重新分配
   - release_session：调用 Lua 脚本释放
   - update_role：清理指向下线节点的 session，rebuild counts
   - update_role：无可用 slot 时清空 count key
   - _rebuild_counts：正确统计 tally，按 (ip, port, dp_idx) 三元组匹配
   - balance count != 1 时抛出 AssertionError
   - 无可用 slot 时 balance 返回 None
   - stop() 无副作用（no-op）

5. 初始化顺序正确性（SessionLoadBalanceStrategy 属性先于 super().__init__）

使用方式
--------
  cd <repo_root>
  PYTHONPATH=. python3 -m pytest omni_flow/control_flow/discovery/test_load_balance_strategy.py -v
"""
import sys
import types
import time
import threading
from typing import Dict, Optional
from unittest.mock import MagicMock, patch, call

import pytest

# ---------------------------------------------------------------------------
# Mock torch（仅在真实 torch 不可用时启用）
#
# 注意：优先尝试 `import torch`。如果成功就用真实 torch，不再 stub。
# 只有在真实 torch 不可用（ImportError）时，才注入 mock。
#
# 这很重要：pytest 目录级收集会按字母序 import 各个 test_*.py，本文件
# 可能先于其他触发真实 torch 的测试文件被 import。旧实现仅看
# `"torch" not in sys.modules` —— 这时真实 torch 还没被任何模块 import，
# 于是直接 stub，导致后续 `test_e2e_flow_real.py` / `test_role.py` 通过
# `torch.multiprocessing.reductions` 导入时失败（stub 不是 package）。
# ---------------------------------------------------------------------------
try:
    import torch as _real_torch  # noqa: F401
except ImportError:
    _torch_mock = types.ModuleType("torch")
    _torch_mock.dtype = type("dtype", (), {})()
    _torch_mock.device = type("device", (), {})()
    _torch_mock.Size = tuple
    _torch_mock.float32 = "torch.float32"
    sys.modules["torch"] = _torch_mock

from omni_flow.control_flow.discovery.utils import RoleMeta
from omni_flow.control_flow.discovery.load_balance_strategy import (
    BalanceStrategy,
    RoundRobinLoadBalanceStrategy,
    SessionLoadBalanceStrategy,
    BroadcastLoadBalanceStrategy,
    _sess_key,
    _sess_cnt_key,
    _sess_scan_pattern,
    _cnt_scan_pattern,
    _SESS_PREFIX,
    _SESS_CNT_PREFIX,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _meta(
    ip: str = "10.0.0.1",
    port: int = 8000,
    dp_size: int = 2,
    ipc_path: Optional[str] = None,
    status: str = "healthy",
) -> RoleMeta:
    return RoleMeta(
        name="worker",
        ip=ip,
        port=port,
        instance_id=f"{ip}:{port}",
        dp_size=dp_size,
        ipc_path=ipc_path,
        status=status,
        heartbeat_ts=time.time(),
    )


def _mock_redis(scan_return=None) -> MagicMock:
    """返回一个预配置好的 mock Redis 客户端。"""
    r = MagicMock()
    r.register_script.return_value = MagicMock()
    r.scan.return_value = (0, []) if scan_return is None else scan_return
    r.pipeline.return_value = MagicMock()
    r.pipeline.return_value.__enter__ = MagicMock(return_value=r.pipeline.return_value)
    r.pipeline.return_value.__exit__ = MagicMock(return_value=False)
    return r


def _make_rr(role: Dict[str, RoleMeta]) -> RoundRobinLoadBalanceStrategy:
    return RoundRobinLoadBalanceStrategy(role, _mock_redis())


def _make_broadcast(role: Dict[str, RoleMeta]) -> BroadcastLoadBalanceStrategy:
    return BroadcastLoadBalanceStrategy(role, _mock_redis())


def _make_session(
    role: Dict[str, RoleMeta],
    role_name: str = "worker",
    interface: str = "iface",
    session_ttl: float = 300.0,
) -> SessionLoadBalanceStrategy:
    r = _mock_redis()
    return SessionLoadBalanceStrategy(
        role,
        role_name=role_name,
        interface=interface,
        redis_client=r,
        session_ttl=session_ttl,
    )


# ---------------------------------------------------------------------------
# 1. Redis key 工具函数
# ---------------------------------------------------------------------------

class TestRedisKeyHelpers:
    def test_sess_key(self):
        k = _sess_key("myrole", "myiface", "sid123")
        assert k == f"{_SESS_PREFIX}:myrole:myiface:sid123"

    def test_sess_cnt_key(self):
        k = _sess_cnt_key("myrole", "myiface", "10.0.0.1", 8000, 2)
        assert k == f"{_SESS_CNT_PREFIX}:myrole:myiface:10.0.0.1:8000:2"

    def test_sess_scan_pattern(self):
        p = _sess_scan_pattern("r", "i")
        assert p == f"{_SESS_PREFIX}:r:i:*"

    def test_cnt_scan_pattern(self):
        p = _cnt_scan_pattern("r", "i")
        assert p == f"{_SESS_CNT_PREFIX}:r:i:*"

    def test_keys_do_not_collide(self):
        """session key 与 count key 是不同的 key，确保不相等且能通过前缀区分。"""
        sk = _sess_key("r", "i", "s")
        ck = _sess_cnt_key("r", "i", "1.2.3.4", 8000, 0)
        # 两个 key 本身不同
        assert sk != ck
        # session key 不含 sess_cnt 子串，count key 含 sess_cnt
        assert _SESS_CNT_PREFIX not in sk
        assert _SESS_CNT_PREFIX in ck


# ---------------------------------------------------------------------------
# 2. RoundRobinLoadBalanceStrategy
# ---------------------------------------------------------------------------

class TestRoundRobin:
    def test_empty_role_returns_none(self):
        rr = _make_rr({})
        assert rr.balance("sid", 1) is None

    def test_single_replica_single_dp(self):
        rr = _make_rr({"10.0.0.1:8000": _meta(dp_size=1)})
        result = rr.balance("sid", 1)
        assert result == [("10.0.0.1", 8000, 0, None)]

    def test_single_replica_multiple_dp(self):
        """同副本按 dp_idx 顺序分配：0 → 1 → 0 → 1 ..."""
        rr = _make_rr({"10.0.0.1:8000": _meta(dp_size=2)})
        r0 = rr.balance("s1", 1)
        r1 = rr.balance("s2", 1)
        r2 = rr.balance("s3", 1)
        assert r0 == [("10.0.0.1", 8000, 0, None)]
        assert r1 == [("10.0.0.1", 8000, 1, None)]
        assert r2 == [("10.0.0.1", 8000, 0, None)]  # wrap around

    def test_multiple_replicas_round_robin(self):
        """两副本各有1个 dp slot，交替分配。"""
        role = {
            "10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=1),
            "10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=1),
        }
        rr = _make_rr(role)
        results = [rr.balance("s", 1)[0][:2] for _ in range(4)]
        # 排序后第0个是 10.0.0.1:8000，第1个是 10.0.0.2:8001
        assert results[0] == ("10.0.0.1", 8000)
        assert results[1] == ("10.0.0.2", 8001)
        assert results[2] == ("10.0.0.1", 8000)
        assert results[3] == ("10.0.0.2", 8001)

    def test_count_greater_than_1(self):
        """count=3 时一次返回3个 slot。"""
        rr = _make_rr({"10.0.0.1:8000": _meta(dp_size=4)})
        result = rr.balance("sid", 3)
        assert len(result) == 3
        assert result[0][2] == 0  # dp_idx
        assert result[1][2] == 1
        assert result[2][2] == 2

    def test_dp_size_zero_excluded(self):
        """dp_size=0 的副本不参与轮询，仅保留 dp_size>0 的副本。"""
        role = {
            "10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=0),
            "10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=1),
        }
        rr = _make_rr(role)
        result = rr.balance("sid", 1)
        assert result is not None
        assert result[0][0] == "10.0.0.2"

    def test_update_role_adds_new_replica(self):
        """update_role 新增副本后，新副本参与轮询。"""
        rr = _make_rr({"10.0.0.1:8000": _meta(ip="10.0.0.1", dp_size=1)})
        rr.update_role({
            "10.0.0.1:8000": _meta(ip="10.0.0.1", dp_size=1),
            "10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=1),
        })
        ips = {rr.balance("s", 1)[0][0] for _ in range(4)}
        assert "10.0.0.2" in ips

    def test_update_role_removes_current_replica_resets_cursor(self):
        """当前游标指向的副本下线后，游标重置到列表首位。"""
        rr = _make_rr({"10.0.0.1:8000": _meta(ip="10.0.0.1", dp_size=1)})
        # 先消费一次，使游标在 10.0.0.1
        rr.balance("s", 1)
        # 移除 10.0.0.1，新增 10.0.0.2
        rr.update_role({"10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=1)})
        result = rr.balance("s", 1)
        assert result[0][0] == "10.0.0.2"

    def test_update_role_to_empty_returns_none(self):
        """update_role 为空副本列表后，balance 返回 None。"""
        rr = _make_rr({"10.0.0.1:8000": _meta(dp_size=1)})
        rr.update_role({})
        assert rr.balance("sid", 1) is None

    def test_update_role_keeps_cursor_when_replica_alive(self):
        """副本仍存活时，update_role 不重置 dp_idx 游标。"""
        rr = _make_rr({"10.0.0.1:8000": _meta(ip="10.0.0.1", dp_size=3)})
        # 先消费到 dp_idx=1
        rr.balance("s", 2)
        # update_role，副本不变
        rr.update_role({"10.0.0.1:8000": _meta(ip="10.0.0.1", dp_size=3)})
        # 游标应从 dp_idx=2 继续（不重置为0）
        result = rr.balance("s", 1)
        assert result[0][2] == 2

    def test_surviving_replica_dp_size_shrink_no_overflow(self):
        """副本存活但 dp_size 缩容（4→2）后，不应路由到已不存在的 dp slot。

        回归：update_role 在副本存活时不刷新 last_access_info，balance 仍读旧
        dp_size，导致发出 dp_idx>=新dp_size 的越界 slot。
        """
        rr = _make_rr({"10.0.0.1:8000": _meta(ip="10.0.0.1", dp_size=4)})
        rr.balance("s", 2)  # dp_idx 推进到 2
        # 副本存活但 dp_size 缩到 2
        rr.update_role({"10.0.0.1:8000": _meta(ip="10.0.0.1", dp_size=2)})
        result = rr.balance("s", 4)
        bad = [t for t in result if t[2] >= 2]
        assert not bad, f"routed to nonexistent dp slots on shrunk replica: {bad}"

    def test_surviving_replica_cursor_index_refreshed_on_reorder(self):
        """新增副本导致排序列表重排后，存活副本的游标 idx 应指向其新位置。

        回归：update_role 不刷新 last_access_info 的 idx，重排后存的 idx 指向
        别的副本，轮询分布错乱（某副本被重复服务）。
        """
        rr = _make_rr({
            "10.0.0.2:1000": _meta(ip="10.0.0.2", port=1000, dp_size=1),
            "10.0.0.3:1000": _meta(ip="10.0.0.3", port=1000, dp_size=1),
        })
        # 服务一次 -> 游标在 B(10.0.0.2, idx0)，B 的 dp 用完
        first = rr.balance("s", 1)
        assert first[0][0] == "10.0.0.2"
        # 新增 A(10.0.0.1)，排序后 [A, B, C]，B 移到 idx1
        rr.update_role({
            "10.0.0.1:1000": _meta(ip="10.0.0.1", port=1000, dp_size=1),
            "10.0.0.2:1000": _meta(ip="10.0.0.2", port=1000, dp_size=1),
            "10.0.0.3:1000": _meta(ip="10.0.0.3", port=1000, dp_size=1),
        })
        # B 的 dp 刚用完，严格 RR 下一个应是另一副本（A 或 C），不应又回到 B。
        nxt = rr.balance("s", 1)
        assert nxt[0][0] != "10.0.0.2", (
            f"round-robin skew after reorder: just-served B re-served immediately "
            f"(stale cursor idx); got {nxt[0][0]}"
        )

    def test_ipc_path_passed_through(self):
        """ipc_path 正确传递到返回值的第4个元素。"""
        rr = _make_rr({"10.0.0.1:8000": _meta(dp_size=1, ipc_path="/tmp/test.sock")})
        result = rr.balance("sid", 1)
        assert result[0][3] == "/tmp/test.sock"

    def test_sorting_is_deterministic(self):
        """ip_port_list 排序按 (ip, port, dp_size)，保证分配顺序确定。"""
        role = {
            "10.0.0.2:9000": _meta(ip="10.0.0.2", port=9000, dp_size=1),
            "10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=1),
        }
        rr = _make_rr(role)
        result = rr.balance("sid", 1)
        # 排序后 10.0.0.1 排在前面
        assert result[0][0] == "10.0.0.1"


# ---------------------------------------------------------------------------
# 3. BroadcastLoadBalanceStrategy
# ---------------------------------------------------------------------------

class TestBroadcastLoadBalance:
    def test_returns_all_replicas(self):
        role = {
            "10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=2),
            "10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=1),
        }
        bc = _make_broadcast(role)
        result = bc.balance("sid", 1)
        assert len(result) == 2

    def test_dp_idx_is_minus_one(self):
        bc = _make_broadcast({"10.0.0.1:8000": _meta(dp_size=2)})
        result = bc.balance("sid", 1)
        assert all(r[2] == -1 for r in result)

    def test_dp_size_zero_excluded(self):
        role = {
            "10.0.0.1:8000": _meta(ip="10.0.0.1", dp_size=0),
            "10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=1),
        }
        bc = _make_broadcast(role)
        result = bc.balance("sid", 1)
        assert len(result) == 1
        assert result[0][0] == "10.0.0.2"

    def test_empty_role_returns_empty_list(self):
        bc = _make_broadcast({})
        result = bc.balance("sid", 1)
        assert result == []

    def test_update_role_reflects_changes(self):
        bc = _make_broadcast({"10.0.0.1:8000": _meta(dp_size=1)})
        bc.update_role({
            "10.0.0.1:8000": _meta(ip="10.0.0.1", dp_size=1),
            "10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=1),
        })
        result = bc.balance("sid", 1)
        assert len(result) == 2

    def test_sorted_by_ip_port(self):
        role = {
            "10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=1),
            "10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=1),
        }
        bc = _make_broadcast(role)
        result = bc.balance("sid", 1)
        assert result[0][0] == "10.0.0.1"
        assert result[1][0] == "10.0.0.2"

    def test_ipc_path_passed_through(self):
        bc = _make_broadcast({"10.0.0.1:8000": _meta(dp_size=1, ipc_path="/tmp/bc.sock")})
        result = bc.balance("sid", 1)
        assert result[0][3] == "/tmp/bc.sock"

    def test_session_id_ignored(self):
        """Broadcast 忽略 session_id，不同 session 返回相同结果。"""
        bc = _make_broadcast({"10.0.0.1:8000": _meta(dp_size=1)})
        r1 = bc.balance("sid_a", 1)
        r2 = bc.balance("sid_b", 1)
        assert r1 == r2


# ---------------------------------------------------------------------------
# 4. SessionLoadBalanceStrategy
# ---------------------------------------------------------------------------

class TestSessionLoadBalance:

    def _setup(self, role=None, role_name="worker", interface="iface"):
        """创建 SessionLoadBalanceStrategy 并暴露其 mock redis 客户端。"""
        if role is None:
            role = {"10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=2)}
        sess = _make_session(role, role_name=role_name, interface=interface)
        return sess, sess._redis

    def test_count_not_1_raises(self):
        sess, _ = self._setup()
        with pytest.raises(AssertionError):
            sess.balance("sid", 2)

    def test_new_session_chooses_min_slot(self):
        """新 session：Lua 返回1（最小负载槽），选择第一个 slot。"""
        sess, r = self._setup()
        # hmget 返回 None 表示 session 不存在
        r.hmget.return_value = [None, None, None]
        # Lua 脚本返回 1（1-based）→ 选 slots[0]
        sess._script_get_min.return_value = 1
        pipe = MagicMock()
        r.pipeline.return_value = pipe

        result = sess.balance("new_sid", 1)
        assert result is not None
        assert len(result) == 1
        # pipeline 应该被执行（写 session + TTL + INCR）
        pipe.execute.assert_called_once()

    def test_existing_session_fast_path(self):
        """已存在且目标节点存活：刷新 TTL，返回已绑定 slot。"""
        sess, r = self._setup()
        # _valid_slots 中有 (10.0.0.1, 8000, 0)
        r.hmget.return_value = ["10.0.0.1", "8000", "0"]

        result = sess.balance("existing_sid", 1)
        assert result is not None
        assert result[0][:3] == ("10.0.0.1", 8000, 0)
        # 应刷新 TTL
        r.expire.assert_called_once()

    def test_existing_session_dead_node_evict_and_reassign(self):
        """目标节点下线：驱逐 session（调用 _script_release）并重新分配到存活 slot。"""
        sess, r = self._setup()
        # session 存在，但目标节点 10.0.0.9:9999 不在 valid_slot_set 中
        r.hmget.return_value = ["10.0.0.9", "9999", "0"]
        sess._script_get_min.return_value = 1

        pipe = MagicMock()
        r.pipeline.return_value = pipe

        result = sess.balance("stale_sid", 1)

        # _script_release 应至少被调用一次（驱逐 dead session）
        assert sess._script_release.call_count >= 1
        # 检查第一次调用的 keys 包含 session key
        first_call_keys = sess._script_release.call_args_list[0][1].get("keys", [])
        assert _sess_key("worker", "iface", "stale_sid") in first_call_keys
        # 重新分配到存活 slot
        assert result is not None

    def test_no_valid_slots_returns_none(self):
        """无可用 slot 时返回 None。"""
        sess, r = self._setup()
        sess._valid_slots = []
        sess._valid_slot_set = set()
        r.hmget.return_value = [None, None, None]

        result = sess.balance("sid", 1)
        assert result is None

    def test_release_session_calls_lua(self):
        """release_session 触发 _LUA_RELEASE_BY_SESSION_KEY。"""
        sess, r = self._setup()
        sess.release_session("my_session")
        sess._script_release_by_key.assert_called_once()
        call_kwargs = sess._script_release_by_key.call_args
        keys = call_kwargs[1].get("keys") or call_kwargs[0][0]
        assert _sess_key("worker", "iface", "my_session") in keys

    def test_stop_is_noop(self):
        sess, _ = self._setup()
        sess.stop()  # 不抛出异常，无任何 mock 调用

    def test_session_ttl_applied(self):
        """session_ttl 正确转换为整数秒，最小为1。"""
        r = _mock_redis()
        sess = SessionLoadBalanceStrategy(
            {}, role_name="r", interface="i",
            redis_client=r, session_ttl=0.1,
        )
        assert sess._session_ttl_s == 1  # max(int(0.1), 1) == 1

        r2 = _mock_redis()
        sess2 = SessionLoadBalanceStrategy(
            {}, role_name="r", interface="i",
            redis_client=r2, session_ttl=120.9,
        )
        assert sess2._session_ttl_s == 120

    # ------------------------------------------------------------------
    # update_role 相关
    # ------------------------------------------------------------------

    def test_update_role_rebuilds_valid_slots(self):
        """update_role 后 _valid_slots 包含所有 dp slot。"""
        sess, r = self._setup(
            role={"10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=3)}
        )
        slot_keys = {(s[0], s[1], s[2]) for s in sess._valid_slots}
        assert slot_keys == {("10.0.0.1", 8000, 0), ("10.0.0.1", 8000, 1), ("10.0.0.1", 8000, 2)}

    def test_update_role_cleans_dead_sessions(self):
        """update_role 删除指向已下线节点的 session key。"""
        role = {"10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=1)}
        sess, r = self._setup(role=role)

        dead_skey = _sess_key("worker", "iface", "dead_sid")
        # scan 返回一个 session 指向已下线节点 10.0.0.9:9999
        r.scan.side_effect = [
            (0, [dead_skey]),   # 第一次 scan（清理 session）
            (0, []),            # 第二次 scan（_rebuild_counts）
        ]
        r.hmget.return_value = ["10.0.0.9", "9999", "0"]  # 不在 valid_slot_set

        # 再次调用 update_role
        sess.update_role(role)
        r.delete.assert_any_call(dead_skey)

    def test_update_role_keeps_valid_sessions(self):
        """update_role 不应删除指向存活节点的 session。"""
        role = {"10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=1)}
        sess, r = self._setup(role=role)

        valid_skey = _sess_key("worker", "iface", "valid_sid")
        r.scan.side_effect = [
            (0, [valid_skey]),
            (0, []),
        ]
        r.hmget.return_value = ["10.0.0.1", "8000", "0"]  # 在 valid_slot_set

        sess.update_role(role)
        # delete 不应被调用来删除 valid_skey
        for c in r.delete.call_args_list:
            assert valid_skey not in (c[0] if c[0] else [])

    def test_update_role_no_slots_clears_count_keys(self):
        """无可用 slot 时，清空所有 count key。"""
        sess, r = self._setup()
        cnt_key = _sess_cnt_key("worker", "iface", "10.0.0.1", 8000, 0)
        r.scan.side_effect = [
            (0, []),          # 清理 session scan
            (0, [cnt_key]),   # 清空 count scan
        ]
        sess.update_role({})  # 空副本列表
        r.delete.assert_any_call(cnt_key)

    # ------------------------------------------------------------------
    # _rebuild_counts Bug 修复验证
    # ------------------------------------------------------------------

    def test_rebuild_counts_uses_triplet_key(self):
        """_rebuild_counts 用 (ip, port, dp_idx) 三元组匹配 tally，正确写入计数。"""
        role = {"10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=2)}
        sess, r = self._setup(role=role)

        skey = _sess_key("worker", "iface", "s1")
        # scan 返回一个 session，指向 (10.0.0.1, 8000, 0)
        r.scan.return_value = (0, [skey])
        r.hmget.return_value = ["10.0.0.1", "8000", "0"]

        pipe = MagicMock()
        r.pipeline.return_value = pipe

        sess._rebuild_counts()

        pipe.execute.assert_called_once()
        # pipeline.set 应被调用两次：dp_idx=0 计数=1，dp_idx=1 计数=0
        set_calls = [c for c in pipe.set.call_args_list]
        call_map = {c[0][0]: c[0][1] for c in set_calls}

        cnt_key_0 = _sess_cnt_key("worker", "iface", "10.0.0.1", 8000, 0)
        cnt_key_1 = _sess_cnt_key("worker", "iface", "10.0.0.1", 8000, 1)
        assert call_map.get(cnt_key_0) == 1   # 有1个 session
        assert call_map.get(cnt_key_1) == 0   # 无 session

    def test_rebuild_counts_empty_sessions(self):
        """无 session 时，_rebuild_counts 将所有计数写为 0。"""
        role = {"10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=1)}
        sess, r = self._setup(role=role)
        r.scan.return_value = (0, [])  # 无 session

        pipe = MagicMock()
        r.pipeline.return_value = pipe

        sess._rebuild_counts()

        pipe.execute.assert_called_once()
        set_calls = [c for c in pipe.set.call_args_list]
        call_map = {c[0][0]: c[0][1] for c in set_calls}
        cnt_key_0 = _sess_cnt_key("worker", "iface", "10.0.0.1", 8000, 0)
        assert call_map.get(cnt_key_0) == 0

    # ------------------------------------------------------------------
    # 初始化顺序：属性先于 super().__init__()
    # ------------------------------------------------------------------

    def test_init_order_no_attribute_error(self):
        """构造时 role_name/interface 已就绪，update_role 不会 AttributeError。"""
        r = _mock_redis()
        # 有副本：update_role 会用到 role_name 和 interface
        role = {"10.0.0.1:8000": _meta(dp_size=1)}
        # 不应抛出任何异常
        sess = SessionLoadBalanceStrategy(
            role, role_name="myrole", interface="myiface", redis_client=r
        )
        assert sess.role_name == "myrole"
        assert sess.interface == "myiface"

    def test_lua_scripts_registered_after_redis_set(self):
        """Lua 脚本在 super().__init__() 之后注册（需要 self._redis）。"""
        r = _mock_redis()
        sess = SessionLoadBalanceStrategy(
            {}, role_name="r", interface="i", redis_client=r
        )
        # register_script 至少被调用3次（get_min + release + release_by_key）
        assert r.register_script.call_count >= 3


# ---------------------------------------------------------------------------
# 并发安全性（简单验证 RLock 不死锁）
# ---------------------------------------------------------------------------

class TestConcurrency:
    def test_roundrobin_concurrent_balance(self):
        """多线程并发调用 balance，结果不出错，无死锁。"""
        rr = _make_rr({
            "10.0.0.1:8000": _meta(ip="10.0.0.1", port=8000, dp_size=2),
            "10.0.0.2:8001": _meta(ip="10.0.0.2", port=8001, dp_size=2),
        })
        errors = []

        def worker():
            try:
                for _ in range(50):
                    result = rr.balance("sid", 1)
                    assert result is not None
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert not errors, f"Concurrent errors: {errors}"

    def test_broadcast_concurrent_update_and_balance(self):
        """并发 update_role 和 balance，不出错，无死锁。"""
        bc = _make_broadcast({"10.0.0.1:8000": _meta(dp_size=1)})
        errors = []

        def updater():
            for i in range(20):
                bc.update_role({
                    f"10.0.0.{i % 5 + 1}:{8000 + i}": _meta(
                        ip=f"10.0.0.{i % 5 + 1}", port=8000 + i, dp_size=1
                    )
                })

        def balancer():
            for _ in range(50):
                try:
                    bc.balance("sid", 1)
                except Exception as e:
                    errors.append(e)

        threads = [threading.Thread(target=updater)] + \
                  [threading.Thread(target=balancer) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert not errors
