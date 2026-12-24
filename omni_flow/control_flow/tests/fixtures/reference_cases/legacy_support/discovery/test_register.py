"""
ServiceRegistry 单元测试
=========================

覆盖范围
--------
1. 工具函数
   - _role_key / _role_index_key / _role_meta_from_redis / _role_replicas_hash
   - _mm_map_key

2. ServiceRegistry 初始化
   - 默认参数
   - 自定义参数（ipc_path、node_rank/node_world_size 等）
   - instance_id 格式验证
   - TTL / healthy_timeout 计算

3. 心跳（_heartbeat）
   - 调用 Lua 脚本写入 Redis（包括 KEYS[3]=mm_map_key）
   - heartbeat_ts 同步更新到 cur_role_meta
   - mm_port / mm_ipc_path 心跳时同步写入

4. Redis 角色读取
   - _load_role_from_redis：正常、空、过滤不健康、清理 stale key
   - _load_all_roles_from_redis：多 role 扫描

5. 服务发现 API
   - get_role_meta：有/无 instance_id、不存在角色
   - get_role_address
   - get_roles_by_name：带缓存路径 / 直接 Redis 路径
   - get_all_roles：带缓存路径 / 直接 Redis 路径
   - get_roles_addresses
   - get_memory_manager_addresses

6. 缓存刷新
   - _refresh_role_cache 更新 role_meta_cache

7. Load Balance
   - get_route_path：空输入、role 不存在、所有副本 dp_size=0
   - RoundRobin 策略正常路由
   - Broadcast 策略返回全量副本
   - 拓扑变更检测（hash 变化触发 update_role）
   - _make_strategy：所有策略类型、redis_client=None 异常、未知策略异常

8. KV 操作
   - set_kv / get_kv / batch_get_kv / delete_kv
   - 空列表 batch_get_kv
   - Redis 异常时降级返回
   - scan_kv_by_prefix：前缀扫描 key 列表（SCAN 迭代）
   - get_kv_by_prefix：前缀扫描并批量获取 value（SCAN + pipeline GET）
   - batch_delete_kv：批量删除多个 key（单次 DEL）

9. 生命周期
   - start / stop 幂等性
   - start 后 stop，stop 后可再次 start（心跳 event 重置）
   - stop 时唤醒心跳和查询线程

10. MM 地址映射（batch_get_mm_info）
    - 正常批量查询：mm_port / mm_ipc_path 正确解析
    - 空列表输入返回空字典
    - 某节点 mm_map key 不存在时对应值为 (None, None)
    - 所有节点 mm_map 均缺失（返回空数据）
    - Redis 异常降级返回 (None, None)
    - mm_port 存在但 mm_ipc_path 缺失时的处理
    - pipeline 使用 transaction=False 模式

11. 编解码工具（_encode_elem / _decode_elem）
    - int32 / int64 边界值正确编解码（含 0、正、负、边界）
    - float32 精度范围 / float64 全范围正确编解码
    - str 原样存储，向后兼容无前缀旧数据
    - bool 不被误判为 int，走 str 路径
    - 旧格式（纯数字字符串）兼容解码

12. 序列 KV 操作（list_append / list_set / list_get / list_len / batch_list_get）
    - list_append：int32 / int64 / float / str 追加后读取还原正确
    - list_set：覆盖写整个列表，支持 int32 / int64 / float32 / float64 混合
    - list_get：全量获取、range 获取、key 不存在返回空列表
    - list_len：正确返回长度，key 不存在返回 0
    - batch_list_get：批量 pipeline 获取多个 key，int / float 解码正确
    - Redis 异常降级处理（各方法返回 False 或 None）
    - pipeline 使用 transaction=False 模式

使用方式
--------
  cd <repo_root>
  PYTHONPATH=. python3 -m pytest omni_flow/control_flow/discovery/test_register.py -v
"""
import sys
import types
import time
import threading
from typing import Dict, Optional
from unittest.mock import MagicMock, patch, PropertyMock, call

import pytest


from omni_flow.control_flow.graph.graph_define import (
    RoundRobinLoadBalance, BroadcastLoadBalance, SessionLoadBalance, KeyedLoadBalance,
)
from omni_flow.control_flow.discovery.utils import RoleMeta
from omni_flow.control_flow.discovery.register import (
    ServiceRegistry,
    _resolve_route_key,
    _role_key,
    _role_index_key,
    _role_meta_from_redis,
    _role_replicas_hash,
    _mm_map_key,
    _encode_elem,
    _decode_elem,
    _cancel_gc_key,
    _cancel_session_key,
    _cancel_mark_key,
    _CANCEL_GRAPH_FIELD,
    _ROLE_KEY_PREFIX,
    _ROLE_INDEX_PREFIX,
    _MM_MAP_PREFIX,
    _cancel_gc_key,
    _cancel_session_key,
    _cancel_mark_key,
    _CANCEL_GRAPH_FIELD,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _make_role_meta(
    name: str = "worker",
    ip: str = "127.0.0.1",
    port: int = 8000,
    dp_size: int = 2,
    node_world_size: int = 1,
    node_rank: int = 0,
    status: str = "healthy",
    ipc_path: Optional[str] = None,
    heartbeat_ts: Optional[float] = None,
    boot_id: str = "",
) -> RoleMeta:
    return RoleMeta(
        name=name,
        ip=ip,
        port=port,
        instance_id=f"{ip}:{port}",
        dp_size=dp_size,
        node_world_size=node_world_size,
        node_rank=node_rank,
        status=status,
        ipc_path=ipc_path,
        heartbeat_ts=heartbeat_ts if heartbeat_ts is not None else time.time(),
        boot_id=boot_id,
    )


def _make_registry(
    role_name: str = "worker",
    ip: str = "127.0.0.1",
    port: int = 8000,
    dp_size: int = 2,
    heartbeat_interval: float = 1.0,
    query_interval: float = -1,
    ipc_path: Optional[str] = None,
    redis_host: str = "127.0.0.1",
    redis_port: int = 6379,
    memory_manager_port: Optional[int] = None,
    memory_manager_ipc_path: Optional[str] = None,
    boot_id: str = "",
) -> ServiceRegistry:
    """创建一个带 Mock Redis 的 ServiceRegistry 实例，不真正连接 Redis。"""
    with patch("redis.ConnectionPool"), patch("redis.Redis"):
        registry = ServiceRegistry(
            role_name=role_name,
            ip=ip,
            port=port,
            dp_size=dp_size,
            heartbeat_interval=heartbeat_interval,
            query_interval=query_interval,
            ipc_path=ipc_path,
            redis_host=redis_host,
            redis_port=redis_port,
            memory_manager_port=memory_manager_port,
            memory_manager_ipc_path=memory_manager_ipc_path,
            boot_id=boot_id,
        )
    # 替换 redis 客户端为 Mock
    registry._redis = MagicMock()
    registry._hb_redis = MagicMock()
    registry._script_heartbeat = MagicMock()
    registry._script_heartbeat_hb = MagicMock()
    return registry


# ---------------------------------------------------------------------------
# 1. 工具函数测试
# ---------------------------------------------------------------------------

class TestMmMapKey:
    """_mm_map_key 工具函数测试"""

    def test_mm_map_key_format(self):
        key = _mm_map_key("10.0.0.1", 8000)
        assert key == f"{_MM_MAP_PREFIX}:10.0.0.1:8000"

    def test_mm_map_key_different_ips(self):
        k1 = _mm_map_key("192.168.1.1", 9000)
        k2 = _mm_map_key("192.168.1.2", 9000)
        assert k1 != k2

    def test_mm_map_key_different_ports(self):
        k1 = _mm_map_key("10.0.0.1", 8000)
        k2 = _mm_map_key("10.0.0.1", 8001)
        assert k1 != k2

    def test_mm_map_key_zero_port(self):
        key = _mm_map_key("127.0.0.1", 0)
        assert key == f"{_MM_MAP_PREFIX}:127.0.0.1:0"

    def test_mm_map_key_prefix(self):
        key = _mm_map_key("1.2.3.4", 5678)
        assert key.startswith(_MM_MAP_PREFIX + ":")

    def test_mm_map_key_unique_per_node(self):
        """不同节点对应的 key 应各不相同。"""
        keys = {_mm_map_key(f"10.0.0.{i}", 8000 + i) for i in range(5)}
        assert len(keys) == 5


class TestHelperFunctions:
    def test_role_meta_schema_round_trips_boot_id(self):
        meta = _make_role_meta(boot_id="boot-round-trip")
        assert RoleMeta.from_dict(meta.to_dict()).boot_id == "boot-round-trip"

    def test_role_meta_schema_accepts_legacy_dict_without_boot_id(self):
        data = _make_role_meta().to_dict()
        data.pop("boot_id")
        assert RoleMeta.from_dict(data).boot_id == ""

    def test_role_key_format(self):
        key = _role_key("worker", "192.168.1.1", 8080)
        assert key == f"{_ROLE_KEY_PREFIX}:worker:192.168.1.1:8080"

    def test_role_key_special_chars(self):
        """role_name 含特殊字符也能正确拼接。"""
        key = _role_key("my-role_v2", "10.0.0.1", 9999)
        assert key == f"{_ROLE_KEY_PREFIX}:my-role_v2:10.0.0.1:9999"

    def test_role_index_key_format(self):
        ikey = _role_index_key("prefill")
        assert ikey == f"{_ROLE_INDEX_PREFIX}:prefill"

    def test_role_meta_from_redis_basic(self):
        data = {
            "ip": "10.0.0.1",
            "port": "9000",
            "name": "decode",
            "dp_size": "4",
            "node_world_size": "2",
            "node_rank": "1",
            "status": "healthy",
            "ipc_path": "/tmp/ipc.sock",
            "heartbeat_ts": "1700000000.5",
            "boot_id": "boot-decode-1",
        }
        meta = _role_meta_from_redis(data, "decode")
        assert meta.ip == "10.0.0.1"
        assert meta.port == 9000
        assert meta.instance_id == "10.0.0.1:9000"
        assert meta.dp_size == 4
        assert meta.node_world_size == 2
        assert meta.node_rank == 1
        assert meta.status == "healthy"
        assert meta.ipc_path == "/tmp/ipc.sock"
        assert pytest.approx(meta.heartbeat_ts) == 1700000000.5
        assert meta.boot_id == "boot-decode-1"

    def test_role_meta_from_redis_missing_optional(self):
        """旧记录缺少可选字段和 boot_id 时应使用兼容默认值。"""
        data = {
            "ip": "127.0.0.1",
            "port": "8000",
            "dp_size": "1",
        }
        meta = _role_meta_from_redis(data, "worker")
        assert meta.ipc_path is None
        assert meta.heartbeat_ts is None
        assert meta.status == "healthy"  # default
        assert meta.boot_id == ""

    def test_role_meta_from_redis_empty_ipc_path(self):
        """ipc_path 为空字符串时应映射为 None。"""
        data = {"ip": "127.0.0.1", "port": "8000", "dp_size": "1", "ipc_path": ""}
        meta = _role_meta_from_redis(data, "worker")
        assert meta.ipc_path is None

    def test_role_replicas_hash_deterministic(self):
        replicas = {
            "10.0.0.2:8001": _make_role_meta(ip="10.0.0.2", port=8001, dp_size=2),
            "10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", port=8000, dp_size=1),
        }
        h1 = _role_replicas_hash("worker", replicas)
        h2 = _role_replicas_hash("worker", replicas)
        assert h1 == h2

    def test_role_replicas_hash_order_independent(self):
        """hash 结果与 dict 插入顺序无关（基于 sorted keys）。"""
        r1 = {
            "10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", port=8000, dp_size=1),
            "10.0.0.2:8001": _make_role_meta(ip="10.0.0.2", port=8001, dp_size=2),
        }
        r2 = {
            "10.0.0.2:8001": _make_role_meta(ip="10.0.0.2", port=8001, dp_size=2),
            "10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", port=8000, dp_size=1),
        }
        assert _role_replicas_hash("worker", r1) == _role_replicas_hash("worker", r2)

    def test_role_replicas_hash_changes_on_dp_size(self):
        r1 = {"10.0.0.1:8000": _make_role_meta(dp_size=1)}
        r2 = {"10.0.0.1:8000": _make_role_meta(dp_size=2)}
        assert _role_replicas_hash("w", r1) != _role_replicas_hash("w", r2)

    def test_role_replicas_hash_empty(self):
        assert _role_replicas_hash("worker", {}) == ""


# ---------------------------------------------------------------------------
# 2. ServiceRegistry 初始化测试
# ---------------------------------------------------------------------------

class TestServiceRegistryInit:
    def test_redis_pool_has_headroom_above_c32(self, monkeypatch):
        monkeypatch.delenv("OMNI_ROLE_REDIS_MAX_CONNECTIONS", raising=False)
        with patch("redis.ConnectionPool") as pool, patch("redis.Redis"):
            ServiceRegistry(
                role_name="worker",
                ip="127.0.0.1",
                port=8000,
                dp_size=1,
                query_interval=-1,
            )
        assert pool.call_args.kwargs["max_connections"] == 64

    def test_redis_pool_connection_override_has_safe_floor(self, monkeypatch):
        monkeypatch.setenv("OMNI_ROLE_REDIS_MAX_CONNECTIONS", "1")
        with patch("redis.ConnectionPool") as pool, patch("redis.Redis"):
            ServiceRegistry(
                role_name="worker",
                ip="127.0.0.1",
                port=8000,
                dp_size=1,
                query_interval=-1,
            )
        assert pool.call_args.kwargs["max_connections"] == 4

    def test_instance_id(self):
        reg = _make_registry(ip="192.168.1.5", port=5000)
        assert reg.instance_id == "192.168.1.5:5000"

    def test_role_key_ttl_min_2(self):
        """heartbeat_interval 极小时 TTL 至少为 2 秒。"""
        reg = _make_registry(heartbeat_interval=0.001)
        assert reg._role_key_ttl >= 2

    def test_role_key_ttl_formula(self):
        reg = _make_registry(heartbeat_interval=10.0)
        assert reg._role_key_ttl == 80

    def test_healthy_timeout_default_floor_covers_blocking_operations(self):
        """极短心跳也须容忍运行时已知的多秒同步阻塞。"""
        reg = _make_registry(heartbeat_interval=0.001)
        assert reg._healthy_timeout == 4.0

    def test_healthy_timeout_floor_can_be_overridden(self, monkeypatch):
        monkeypatch.setenv("OMNI_ROLE_HEALTHY_TIMEOUT_FLOOR", "6.5")
        reg = _make_registry(heartbeat_interval=0.001)
        assert reg._healthy_timeout == 6.5

    def test_healthy_timeout_formula(self):
        reg = _make_registry(heartbeat_interval=10.0)
        assert reg._healthy_timeout == 40.0

    def test_healthy_timeout_respects_half_explicit_ttl_floor(self, monkeypatch):
        monkeypatch.setenv("OMNI_ROLE_KEY_TTL_FLOOR", "60")
        reg = _make_registry(heartbeat_interval=0.02)
        assert reg._role_key_ttl == 60
        assert reg._healthy_timeout == 30.0

    def test_ipc_path_none_by_default(self):
        reg = _make_registry()
        assert reg._ipc_path is None

    def test_ipc_path_set(self):
        reg = _make_registry(ipc_path="/tmp/role.sock")
        assert reg._ipc_path == "/tmp/role.sock"

    def test_cur_role_meta_fields(self):
        reg = _make_registry(
            role_name="prefill", ip="10.0.0.1", port=7000,
            dp_size=4, ipc_path="/tmp/ipc.sock"
        )
        m = reg.cur_role_meta
        assert m.name == "prefill"
        assert m.ip == "10.0.0.1"
        assert m.port == 7000
        assert m.dp_size == 4
        assert m.ipc_path == "/tmp/ipc.sock"
        assert m.instance_id == "10.0.0.1:7000"

    def test_cur_role_meta_carries_boot_id(self):
        reg = _make_registry(boot_id="boot-worker-2")
        assert reg.boot_id == "boot-worker-2"
        assert reg.cur_role_meta.boot_id == "boot-worker-2"

    def test_running_false_initially(self):
        reg = _make_registry()
        assert reg._running is False


# ---------------------------------------------------------------------------
# 3. 心跳测试
# ---------------------------------------------------------------------------

class TestHeartbeat:
    def test_heartbeat_calls_lua_script(self):
        reg = _make_registry(role_name="worker", ip="127.0.0.1", port=8000, dp_size=2)
        reg._heartbeat()
        reg._script_heartbeat_hb.assert_called_once()
        call_kwargs = reg._script_heartbeat_hb.call_args
        keys = call_kwargs[1]["keys"] if call_kwargs[1] else call_kwargs[0][0]
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert keys[0] == _role_key("worker", "127.0.0.1", 8000)
        assert keys[1] == _role_index_key("worker")
        # KEYS[3] 应为 mm_map_key，心跳时同步写入 mm_port/mm_ipc_path
        assert keys[2] == _mm_map_key("127.0.0.1", 8000)
        assert args[0] == "127.0.0.1"   # ARGV[1] = ip
        assert args[1] == "8000"         # ARGV[2] = port
        assert args[3] == "worker"       # ARGV[4] = name

    def test_heartbeat_updates_cur_role_meta_ts(self):
        reg = _make_registry()
        before = time.time()
        reg._heartbeat()
        after = time.time()
        ts = reg.cur_role_meta.heartbeat_ts
        assert ts is not None
        assert before <= ts <= after

    def test_heartbeat_writes_boot_id(self):
        reg = _make_registry(boot_id="boot-worker-3")
        reg._heartbeat()
        call_kwargs = reg._script_heartbeat_hb.call_args
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert args[16] == "boot-worker-3"  # ARGV[17] = boot_id

    def test_heartbeat_without_boot_id_preserves_legacy_compatibility(self):
        reg = _make_registry()
        reg._heartbeat()
        call_kwargs = reg._script_heartbeat_hb.call_args
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert args[16] == ""

    def test_heartbeat_with_ipc_path(self):
        reg = _make_registry(ipc_path="/tmp/test.sock")
        reg._heartbeat()
        call_kwargs = reg._script_heartbeat_hb.call_args
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert args[9] == "/tmp/test.sock"  # ARGV[10] = ipc_path

    def test_heartbeat_without_ipc_path_sends_empty_string(self):
        reg = _make_registry(ipc_path=None)
        reg._heartbeat()
        call_kwargs = reg._script_heartbeat_hb.call_args
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert args[9] == ""  # ARGV[10] = ""

    def test_heartbeat_with_mm_port(self):
        """mm_port 心跳时应作为 ARGV[13] 写入。"""
        reg = _make_registry(memory_manager_port=19922)
        reg._heartbeat()
        call_kwargs = reg._script_heartbeat_hb.call_args
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert args[12] == "19922"  # ARGV[13] = mm_port

    def test_heartbeat_without_mm_port_sends_empty_string(self):
        """mm_port 为 None 时，ARGV[13] 应为空字符串。"""
        reg = _make_registry(memory_manager_port=None)
        reg._heartbeat()
        call_kwargs = reg._script_heartbeat_hb.call_args
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert args[12] == ""  # ARGV[13] = ""

    def test_heartbeat_with_mm_ipc_path(self):
        """mm_ipc_path 心跳时应作为 ARGV[14] 写入。"""
        reg = _make_registry(memory_manager_ipc_path="/tmp/mm.ipc")
        reg._heartbeat()
        call_kwargs = reg._script_heartbeat_hb.call_args
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert args[13] == "/tmp/mm.ipc"  # ARGV[14] = mm_ipc_path

    def test_heartbeat_without_mm_ipc_path_sends_empty_string(self):
        """mm_ipc_path 为 None 时，ARGV[14] 应为空字符串。"""
        reg = _make_registry(memory_manager_ipc_path=None)
        reg._heartbeat()
        call_kwargs = reg._script_heartbeat_hb.call_args
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert args[13] == ""  # ARGV[14] = ""

    def test_heartbeat_with_both_mm_port_and_ipc_path(self):
        """mm_port 和 mm_ipc_path 同时存在时，应同时写入心跳参数。"""
        reg = _make_registry(memory_manager_port=5555, memory_manager_ipc_path="/tmp/mm5.ipc")
        reg._heartbeat()
        call_kwargs = reg._script_heartbeat_hb.call_args
        args = call_kwargs[1]["args"] if call_kwargs[1] else call_kwargs[0][1]
        assert args[12] == "5555"           # ARGV[13] = mm_port
        assert args[13] == "/tmp/mm5.ipc"   # ARGV[14] = mm_ipc_path

    def test_heartbeat_exception_is_caught(self):
        """心跳中 Redis 异常不应向上传播。"""
        reg = _make_registry()
        reg._script_heartbeat_hb.side_effect = Exception("Redis down")
        # 不抛出异常
        reg._heartbeat()


# ---------------------------------------------------------------------------
# 4. Redis 角色读取测试
# ---------------------------------------------------------------------------

class TestLoadRoleFromRedis:
    def _setup_redis_with_role(self, reg: ServiceRegistry, role_name: str,
                                ip: str, port: int, dp_size: int = 2,
                                heartbeat_ts: Optional[float] = None,
                                status: str = "healthy",
                                ipc_path: Optional[str] = None):
        """配置 mock redis 返回一个角色的数据。"""
        key = _role_key(role_name, ip, port)
        index_key = _role_index_key(role_name)
        reg._redis.smembers.return_value = {key}
        ts = heartbeat_ts if heartbeat_ts is not None else time.time()
        reg._redis.hgetall.return_value = {
            "ip": ip,
            "port": str(port),
            "name": role_name,
            "dp_size": str(dp_size),
            "node_world_size": "1",
            "node_rank": "0",
            "status": status,
            "ipc_path": ipc_path or "",
            "heartbeat_ts": str(ts),
        }
        return key, index_key

    def test_load_role_returns_healthy_instance(self):
        reg = _make_registry()
        self._setup_redis_with_role(reg, "worker", "10.0.0.1", 8000, dp_size=2)
        result = reg._load_role_from_redis("worker")
        assert "10.0.0.1:8000" in result
        meta = result["10.0.0.1:8000"]
        assert meta.dp_size == 2
        reg._redis.pipeline.assert_not_called()

    def test_load_role_empty_when_no_keys(self):
        reg = _make_registry()
        reg._redis.smembers.return_value = set()
        result = reg._load_role_from_redis("unknown_role")
        assert result == {}
        reg._redis.pipeline.assert_not_called()
        reg._redis.hgetall.assert_not_called()

    @pytest.mark.parametrize("filter_unhealthy", [True, False])
    def test_multi_replica_snapshot_filters_and_removes_stale_keys(self, filter_unhealthy):
        reg = _make_registry()
        now = time.time()
        records = {}
        for index, age in ((1, 0), (2, reg._healthy_timeout + 10)):
            records[_role_key("worker", f"10.0.0.{index}", 8000)] = {
                "ip": f"10.0.0.{index}", "port": "8000", "dp_size": "1",
                "status": "healthy", "heartbeat_ts": str(now - age),
                "boot_id": f"boot-{index}",
            }
        missing = _role_key("worker", "10.0.0.3", 8000)
        records[missing] = {}
        reg._redis.smembers.return_value = set(records)
        pipe = reg._redis.pipeline.return_value
        pipe.execute.side_effect = lambda: [records[c.args[0]] for c in pipe.hgetall.call_args_list]

        result = reg._load_role_from_redis("worker", filter_unhealthy=filter_unhealthy)

        assert set(result) == ({"10.0.0.1:8000"} if filter_unhealthy else
                               {"10.0.0.1:8000", "10.0.0.2:8000"})
        assert result["10.0.0.1:8000"].boot_id == "boot-1"
        reg._redis.pipeline.assert_called_once_with(transaction=False)
        pipe.execute.assert_called_once_with()
        assert {c.args[0] for c in pipe.hgetall.call_args_list} == set(records)
        reg._redis.hgetall.assert_not_called()
        expected_stale = {missing}
        if filter_unhealthy:
            expected_stale.add(_role_key("worker", "10.0.0.2", 8000))
        assert reg._redis.srem.call_args.args[0] == _role_index_key("worker")
        assert set(reg._redis.srem.call_args.args[1:]) == expected_stale

    def test_fresh_multi_replica_routes_observe_restarted_boot(self):
        reg = _make_registry(query_interval=1)
        reg.role_meta_cache = {"worker": {
            "10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", boot_id="cached-boot"),
        }}
        keys = [_role_key("worker", f"10.0.0.{i}", 8000) for i in (1, 2)]
        records = {key: {"ip": f"10.0.0.{i}", "port": "8000", "dp_size": "1",
                         "status": "healthy", "heartbeat_ts": str(time.time()),
                         "boot_id": f"boot-{i}"} for i, key in enumerate(keys, 1)}
        reg._redis.smembers.return_value = set(keys)
        pipe = reg._redis.pipeline.return_value
        pipe.execute.side_effect = lambda: [records[c.args[0]] for c in pipe.hgetall.call_args_list[-2:]]
        strategy = {"worker": {"forward": (BroadcastLoadBalance(), 1)}}
        first = reg.get_route_candidates("sid", strategy)["worker"]["forward"]
        assert {route.boot_id for route in first} == {"boot-1", "boot-2"}
        records[keys[0]]["boot_id"] = "restarted-boot"
        second = reg.get_route_candidates("sid", strategy)["worker"]["forward"]
        assert {route.boot_id for route in second} == {"restarted-boot", "boot-2"}
        assert pipe.execute.call_count == 2

    def test_multi_replica_pipeline_error_propagates(self):
        reg = _make_registry()
        reg._redis.smembers.return_value = {"worker-a", "worker-b"}
        reg._redis.pipeline.return_value.execute.side_effect = RuntimeError("Redis unavailable")
        with pytest.raises(RuntimeError, match="Redis unavailable"):
            reg._load_role_from_redis("worker")
        reg._redis.srem.assert_not_called()

    def test_load_role_filters_stale_heartbeat(self):
        """过时心跳（超过 healthy_timeout）的实例应被过滤。"""
        reg = _make_registry(heartbeat_interval=1.0)
        stale_ts = time.time() - reg._healthy_timeout - 10  # 明显过期
        key, index_key = self._setup_redis_with_role(
            reg, "worker", "10.0.0.1", 8000, heartbeat_ts=stale_ts
        )
        result = reg._load_role_from_redis("worker")
        assert result == {}
        # 应该从索引中移除 stale key
        reg._redis.srem.assert_called_once_with(index_key, key)

    def test_load_role_skip_filter_when_flag_false(self):
        """filter_unhealthy=False 时不过滤过期实例。"""
        reg = _make_registry(heartbeat_interval=1.0)
        stale_ts = time.time() - reg._healthy_timeout - 10
        self._setup_redis_with_role(
            reg, "worker", "10.0.0.1", 8000, heartbeat_ts=stale_ts
        )
        result = reg._load_role_from_redis("worker", filter_unhealthy=False)
        assert "10.0.0.1:8000" in result

    def test_load_role_removes_empty_data_key(self):
        """Redis key 存在于索引但 hgetall 返回空时，应从索引中删除。"""
        reg = _make_registry()
        key = _role_key("worker", "10.0.0.1", 8000)
        index_key = _role_index_key("worker")
        reg._redis.smembers.return_value = {key}
        reg._redis.hgetall.return_value = {}  # key 已过期
        result = reg._load_role_from_redis("worker")
        assert result == {}
        reg._redis.srem.assert_called_once_with(index_key, key)

    def test_load_all_roles_from_redis(self):
        reg = _make_registry()
        index_key_worker = _role_index_key("worker")
        index_key_prefill = _role_index_key("prefill")
        worker_key = _role_key("worker", "10.0.0.1", 8000)
        prefill_key = _role_key("prefill", "10.0.0.2", 9000)

        # 模拟 scan 返回两个 index key
        reg._redis.scan.return_value = (0, [index_key_worker, index_key_prefill])

        ts = time.time()
        def smembers_side_effect(k):
            if k == index_key_worker:
                return {worker_key}
            elif k == index_key_prefill:
                return {prefill_key}
            return set()

        def hgetall_side_effect(k):
            if k == worker_key:
                return {"ip": "10.0.0.1", "port": "8000", "dp_size": "2",
                        "status": "healthy", "heartbeat_ts": str(ts)}
            elif k == prefill_key:
                return {"ip": "10.0.0.2", "port": "9000", "dp_size": "1",
                        "status": "healthy", "heartbeat_ts": str(ts)}
            return {}

        reg._redis.smembers.side_effect = smembers_side_effect
        reg._redis.hgetall.side_effect = hgetall_side_effect

        result = reg._load_all_roles_from_redis()
        assert "worker" in result
        assert "prefill" in result
        assert "10.0.0.1:8000" in result["worker"]
        assert "10.0.0.2:9000" in result["prefill"]


# ---------------------------------------------------------------------------
# 5. 服务发现 API 测试
# ---------------------------------------------------------------------------

class TestServiceDiscoveryAPI:
    def _mock_roles(self, reg: ServiceRegistry, role_name: str,
                    instances: Dict[str, RoleMeta]):
        """直接 patch get_roles_by_name 返回值，测试上层 API。"""
        reg.get_roles_by_name = MagicMock(return_value=instances)

    def test_get_role_meta_no_instance_id(self):
        reg = _make_registry()
        meta = _make_role_meta(name="worker", ip="10.0.0.1", port=8000)
        self._mock_roles(reg, "worker", {"10.0.0.1:8000": meta})
        result = reg.get_role_meta("worker")
        assert result is meta

    def test_get_role_meta_with_instance_id(self):
        reg = _make_registry()
        m1 = _make_role_meta(ip="10.0.0.1", port=8000)
        m2 = _make_role_meta(ip="10.0.0.2", port=8001)
        self._mock_roles(reg, "worker", {"10.0.0.1:8000": m1, "10.0.0.2:8001": m2})
        assert reg.get_role_meta("worker", "10.0.0.2:8001") is m2
        assert reg.get_role_meta("worker", "10.0.0.1:8000") is m1

    def test_get_role_meta_not_found(self):
        reg = _make_registry()
        self._mock_roles(reg, "worker", {})
        assert reg.get_role_meta("worker") is None

    def test_get_role_meta_instance_id_not_found(self):
        reg = _make_registry()
        meta = _make_role_meta(ip="10.0.0.1", port=8000)
        self._mock_roles(reg, "worker", {"10.0.0.1:8000": meta})
        result = reg.get_role_meta("worker", "nonexistent:9999")
        assert result is None

    def test_get_role_address(self):
        reg = _make_registry()
        meta = _make_role_meta(ip="10.0.0.5", port=7777)
        self._mock_roles(reg, "worker", {"10.0.0.5:7777": meta})
        addr = reg.get_role_address("worker")
        assert addr == "10.0.0.5:7777"

    def test_get_role_address_not_found(self):
        reg = _make_registry()
        self._mock_roles(reg, "unknown", {})
        assert reg.get_role_address("unknown") is None

    def test_get_roles_addresses(self):
        reg = _make_registry()
        m1 = _make_role_meta(ip="10.0.0.1", port=8000)
        m2 = _make_role_meta(ip="10.0.0.2", port=8001)
        self._mock_roles(reg, "worker", {"10.0.0.1:8000": m1, "10.0.0.2:8001": m2})
        addrs = reg.get_roles_addresses("worker")
        assert addrs == {"10.0.0.1:8000": "10.0.0.1:8000", "10.0.0.2:8001": "10.0.0.2:8001"}

    def test_get_memory_manager_addresses(self):
        reg = _make_registry()
        m1 = _make_role_meta(ip="10.0.0.1", port=5000)
        m2 = _make_role_meta(ip="10.0.0.2", port=5001)
        self._mock_roles(reg, "memory_manager", {"10.0.0.1:5000": m1, "10.0.0.2:5001": m2})
        addrs = reg.get_memory_manager_addresses("memory_manager")
        assert ("10.0.0.1", 5000) in addrs
        assert ("10.0.0.2", 5001) in addrs

    def test_get_memory_manager_addresses_empty(self):
        reg = _make_registry()
        self._mock_roles(reg, "memory_manager", {})
        assert reg.get_memory_manager_addresses() == []

    def test_get_all_active_memory_manager_addresses_scans_named_roles(self):
        """启动清理的端口白名单必须汇总默认及全部命名 MM，并去重排序。"""
        reg = _make_registry()
        reg._load_all_roles_from_redis = MagicMock(return_value={
            "memory_manager": {
                "10.0.0.1:5000": _make_role_meta(
                    name="memory_manager", ip="10.0.0.1", port=5000,
                ),
            },
            "memory_manager_decode_group_0_node0": {
                "10.0.0.1:5001": _make_role_meta(
                    name="memory_manager_decode_group_0_node0", ip="10.0.0.1", port=5001,
                ),
                # 同一实例出现在多个 role 时，白名单不能重复。
                "10.0.0.1:5000": _make_role_meta(
                    name="memory_manager_decode_group_0_node0", ip="10.0.0.1", port=5000,
                ),
            },
            "memory_managerx": {
                "10.0.0.1:5999": _make_role_meta(
                    name="memory_managerx", ip="10.0.0.1", port=5999,
                ),
            },
            "llm": {
                "10.0.0.2:8000": _make_role_meta(name="llm", ip="10.0.0.2", port=8000),
            },
        })

        assert reg.get_all_active_memory_manager_addresses() == [
            ("10.0.0.1", 5000),
            ("10.0.0.1", 5001),
        ]

    def test_get_all_roles_uses_cache_when_query_interval_positive(self):
        """query_interval > 0 时应从缓存读取，不调用 Redis。"""
        reg = _make_registry(query_interval=5.0)
        meta = _make_role_meta()
        reg.role_meta_cache = {"worker": {"10.0.0.1:8000": meta}}
        result = reg.get_all_roles()
        assert "worker" in result
        reg._redis.scan.assert_not_called()

    def test_get_all_roles_reads_redis_when_no_cache(self):
        """query_interval <= 0 时直接读 Redis。"""
        reg = _make_registry(query_interval=-1)
        reg._load_all_roles_from_redis = MagicMock(return_value={"worker": {}})
        reg.get_all_roles()
        reg._load_all_roles_from_redis.assert_called_once()

    def test_get_roles_by_name_uses_cache(self):
        reg = _make_registry(query_interval=5.0)
        meta = _make_role_meta()
        reg.role_meta_cache = {"worker": {"10.0.0.1:8000": meta}}
        result = reg.get_roles_by_name("worker")
        assert "10.0.0.1:8000" in result

    def test_get_roles_by_name_cache_miss_checks_for_late_role_and_caches_it(self):
        """已初始化的快照也可能早于刚注册的 role，miss 必须窄回源。"""
        reg = _make_registry(query_interval=5.0)
        reg.role_meta_cache = {"other": {}}
        replicas = {"10.0.0.1:8000": _make_role_meta(name="late-role")}
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        assert reg.get_roles_by_name("late-role") == replicas
        reg._load_role_from_redis.assert_called_once_with("late-role")
        assert reg.role_meta_cache["late-role"] == replicas

        reg._load_role_from_redis.reset_mock()
        assert reg.get_roles_by_name("late-role") == replicas
        reg._load_role_from_redis.assert_not_called()

    def test_get_roles_by_name_absent_role_returns_empty_after_narrow_lookup(self):
        reg = _make_registry(query_interval=5.0)
        reg.role_meta_cache = {"other": {}}
        reg._load_role_from_redis = MagicMock(return_value={})
        assert reg.get_roles_by_name("nonexistent") == {}
        reg._load_role_from_redis.assert_called_once_with("nonexistent")

    def test_get_roles_by_name_falls_back_before_first_cache_refresh(self):
        """后台缓存尚未首次填充时同步回源，避免启动窗口无路由。"""
        reg = _make_registry(query_interval=5.0)
        replicas = {"10.0.0.1:8000": _make_role_meta()}
        reg.role_meta_cache = {}
        reg._load_role_from_redis = MagicMock(return_value=replicas)
        assert reg.get_roles_by_name("worker") == replicas
        reg._load_role_from_redis.assert_called_once_with("worker")

    def test_get_roles_by_name_direct_redis(self):
        reg = _make_registry(query_interval=-1)
        reg._load_role_from_redis = MagicMock(return_value={"10.0.0.1:8000": _make_role_meta()})
        result = reg.get_roles_by_name("worker")
        reg._load_role_from_redis.assert_called_once_with("worker")
        assert "10.0.0.1:8000" in result


# ---------------------------------------------------------------------------
# 6. 缓存刷新测试
# ---------------------------------------------------------------------------

class TestCacheRefresh:
    def test_refresh_updates_cache(self):
        reg = _make_registry(query_interval=5.0)
        meta = _make_role_meta()
        reg._load_all_roles_from_redis = MagicMock(
            return_value={"worker": {"10.0.0.1:8000": meta}}
        )
        reg._refresh_role_cache()
        assert "worker" in reg.role_meta_cache
        assert "10.0.0.1:8000" in reg.role_meta_cache["worker"]

    def test_refresh_replaces_stale_cache(self):
        reg = _make_registry(query_interval=5.0)
        reg.role_meta_cache = {"old_role": {"1.2.3.4:8000": _make_role_meta()}}
        reg._load_all_roles_from_redis = MagicMock(return_value={"new_role": {}})
        reg._refresh_role_cache()
        assert "old_role" not in reg.role_meta_cache
        assert "new_role" in reg.role_meta_cache


# ---------------------------------------------------------------------------
# 7. Load Balance 测试
# ---------------------------------------------------------------------------

class TestGetRoutePath:
    def _make_replicas(self, n: int = 2) -> Dict[str, RoleMeta]:
        replicas = {}
        for i in range(n):
            ip, port = f"10.0.0.{i+1}", 8000 + i
            replicas[f"{ip}:{port}"] = _make_role_meta(ip=ip, port=port, dp_size=2)
        return replicas

    def test_empty_input_returns_empty(self):
        reg = _make_registry()
        result = reg.get_route_path("sid", {})
        assert result == {}

    def test_role_not_registered_skipped(self):
        reg = _make_registry()
        reg._load_role_from_redis = MagicMock(return_value={})
        result = reg.get_route_path("sid", {"worker": {"iface": (RoundRobinLoadBalance(), 1)}})
        assert "worker" not in result

    def test_all_replicas_dp_size_zero_skipped(self):
        reg = _make_registry()
        meta = _make_role_meta(dp_size=0)
        reg._load_role_from_redis = MagicMock(return_value={"10.0.0.1:8000": meta})
        result = reg.get_route_path("sid", {"worker": {"iface": (RoundRobinLoadBalance(), 1)}})
        assert "worker" not in result

    def test_roundrobin_returns_routes(self):
        reg = _make_registry()
        replicas = self._make_replicas(2)
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        result = reg.get_route_path(
            "sid",
            {"worker": {"iface1": (RoundRobinLoadBalance(), 1)}}
        )
        assert "worker" in result
        assert "iface1" in result["worker"]
        routes = result["worker"]["iface1"]
        assert len(routes) == 1
        ip, port, dp_idx, ipc_path = routes[0]
        assert isinstance(ip, str)
        assert isinstance(port, int)
        assert isinstance(dp_idx, int)

    def test_broadcast_returns_all_replicas(self):
        reg = _make_registry()
        replicas = self._make_replicas(3)
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        result = reg.get_route_path(
            "sid",
            {"worker": {"iface1": (BroadcastLoadBalance(), 1)}}
        )
        assert "worker" in result
        routes = result["worker"]["iface1"]
        # Broadcast 返回所有副本
        assert len(routes) == 3

    def test_topology_change_triggers_update_role(self):
        """副本列表拓扑发生变化时，应调用策略对象的 update_role。"""
        reg = _make_registry()

        # 第一次调用：1个副本
        replicas_v1 = {"10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", port=8000, dp_size=2)}
        # 第二次调用：2个副本（拓扑变更）
        replicas_v2 = {
            "10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", port=8000, dp_size=2),
            "10.0.0.2:8001": _make_role_meta(ip="10.0.0.2", port=8001, dp_size=2),
        }

        reg._load_role_from_redis = MagicMock(side_effect=[replicas_v1, replicas_v2])

        strategy_map = {"worker": {"iface1": (RoundRobinLoadBalance(), 1)}}
        reg.get_route_path("sid1", strategy_map)  # 首次，创建策略对象

        # 拿到策略对象，注入 mock 的 update_role
        strategy_obj = reg._lb_strategies["worker"]["iface1"][RoundRobinLoadBalance()]
        strategy_obj.update_role = MagicMock()

        reg.get_route_path("sid2", strategy_map)  # 第二次，触发 update_role
        strategy_obj.update_role.assert_called_once_with(replicas_v2)

    def test_no_topology_change_no_update(self):
        """拓扑未发生变化时，不应调用 update_role。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", port=8000, dp_size=2)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        strategy_map = {"worker": {"iface1": (RoundRobinLoadBalance(), 1)}}
        reg.get_route_path("sid1", strategy_map)

        strategy_obj = reg._lb_strategies["worker"]["iface1"][RoundRobinLoadBalance()]
        strategy_obj.update_role = MagicMock()

        reg.get_route_path("sid2", strategy_map)
        strategy_obj.update_role.assert_not_called()

    def test_bug_r2_topology_change_updates_all_interfaces(self):
        """Bug R-2 回归：同一 role 下多个 interface 拓扑变更时，每个
        interface 的 strategy 对象都必须收到 update_role。

        旧实现 `_lb_replicas_hash` 按 role_name 单键记录拓扑 hash，导致：
          1. 首次调用：interface A / B 各自初始化 strategy，hash=H1。
          2. 拓扑变更 H1 → H2，第二次调用：
             - 迭代到 interface A：prev_hash=H1 != H2 → update_role(A)，
               hash 推进到 H2。
             - 迭代到 interface B：prev_hash=H2 == H2 → **误判未变，跳过
               update_role(B)**，B 的 strategy 持有旧拓扑。

        修复：hash 键改为 (role_name, lb_interface_key)，每个 interface
        独立记录自己看到的拓扑 hash。
        """
        reg = _make_registry()
        replicas_v1 = {
            "10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", port=8000, dp_size=2),
        }
        replicas_v2 = {
            "10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", port=8000, dp_size=2),
            "10.0.0.2:8001": _make_role_meta(ip="10.0.0.2", port=8001, dp_size=2),
        }
        reg._load_role_from_redis = MagicMock(side_effect=[replicas_v1, replicas_v2])

        # 同一 role 下两个 interface，均使用 RoundRobin（非 Session 共享模式，
        # 确保两个 interface 各自拥有独立的 strategy 对象）。
        strategy_map = {
            "worker": {
                "iface_a": (RoundRobinLoadBalance(), 1),
                "iface_b": (RoundRobinLoadBalance(), 1),
            }
        }

        # 首次调用：两个 interface 的 strategy 均被创建，hash 记录到 H1
        reg.get_route_path("sid1", strategy_map)

        strategy_a = reg._lb_strategies["worker"]["iface_a"][
            RoundRobinLoadBalance()
        ]
        strategy_b = reg._lb_strategies["worker"]["iface_b"][
            RoundRobinLoadBalance()
        ]
        strategy_a.update_role = MagicMock()
        strategy_b.update_role = MagicMock()

        # 第二次调用：拓扑变为 replicas_v2 —— 两个 interface 都应被更新
        reg.get_route_path("sid2", strategy_map)

        strategy_a.update_role.assert_called_once_with(replicas_v2)
        strategy_b.update_role.assert_called_once_with(replicas_v2)

    def test_multiple_interfaces_per_role(self):
        """同一 role 多个接口，每个接口应独立路由。"""
        reg = _make_registry()
        replicas = self._make_replicas(2)
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        result = reg.get_route_path(
            "sid",
            {"worker": {
                "iface_rr": (RoundRobinLoadBalance(), 1),
                "iface_bc": (BroadcastLoadBalance(), 1),
            }}
        )
        assert "iface_rr" in result["worker"]
        assert "iface_bc" in result["worker"]

    def test_balance_returns_none_yields_empty_list(self):
        """balance() 返回 None 时，路由结果应为空列表（不崩溃）。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(dp_size=2)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        with patch.object(
            ServiceRegistry,
            "_make_strategy",
        ) as mock_make:
            mock_strategy = MagicMock()
            mock_strategy.balance.return_value = None
            mock_make.return_value = mock_strategy

            result = reg.get_route_path(
                "sid",
                {"worker": {"iface1": (RoundRobinLoadBalance(), 1)}}
            )
            assert result["worker"]["iface1"] == []

    def test_session_role_level_only_true_shares_strategy_across_interfaces(self):
        """session_role_level_only=True 时，不同 interface 共享同一个 Session 策略对象。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(dp_size=2)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        mock_redis = reg._redis
        mock_redis.register_script.return_value = MagicMock()
        mock_redis.scan.return_value = (0, [])

        strategy_map = {
            "worker": {
                "iface_a": (SessionLoadBalance(), 1),
                "iface_b": (SessionLoadBalance(), 1),
            }
        }
        reg.get_route_path("sid", strategy_map, session_role_level_only=True)

        # 两个 interface 应共享同一个策略对象（存放在 lb_interface_key="" 下）
        assert "" in reg._lb_strategies["worker"]
        assert SessionLoadBalance() in reg._lb_strategies["worker"][""]
        # 不应在各自 interface 名下单独存放策略
        assert "iface_a" not in reg._lb_strategies["worker"]
        assert "iface_b" not in reg._lb_strategies["worker"]

    def test_shared_keyed_interfaces_balance_only_once(self):
        """同 role、同 key 的多个接口应复用一次 balance 结果。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(dp_size=2)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)
        strategy = SessionLoadBalance()
        strategy_obj = MagicMock()
        route = [("10.0.0.1", 8000, 0, None)]
        strategy_obj.balance.return_value = route

        with patch.object(ServiceRegistry, "_make_strategy", return_value=strategy_obj):
            result = reg.get_route_path(
                "sid",
                {"worker": {
                    "prefix": (strategy, 1),
                    "generate": (strategy, 1),
                }},
                session_role_level_only=True,
            )

        strategy_obj.balance.assert_called_once_with("sid", 1)
        assert result["worker"]["prefix"] == route
        assert result["worker"]["generate"] == route

    def test_session_role_level_only_false_isolates_strategy_per_interface(self):
        """session_role_level_only=False 时，每个 interface 拥有独立的 Session 策略对象。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(dp_size=2)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        mock_redis = reg._redis
        mock_redis.register_script.return_value = MagicMock()
        mock_redis.scan.return_value = (0, [])

        strategy_map = {
            "worker": {
                "iface_a": (SessionLoadBalance(), 1),
                "iface_b": (SessionLoadBalance(), 1),
            }
        }
        reg.get_route_path("sid", strategy_map, session_role_level_only=False)

        # 每个 interface 应独立存放策略对象
        assert "iface_a" in reg._lb_strategies["worker"]
        assert "iface_b" in reg._lb_strategies["worker"]
        assert SessionLoadBalance() in reg._lb_strategies["worker"]["iface_a"]
        assert SessionLoadBalance() in reg._lb_strategies["worker"]["iface_b"]
        # 两个策略对象应是不同实例
        obj_a = reg._lb_strategies["worker"]["iface_a"][SessionLoadBalance()]
        obj_b = reg._lb_strategies["worker"]["iface_b"][SessionLoadBalance()]
        assert obj_a is not obj_b

    def test_session_role_level_only_true_routes_both_interfaces_to_same_slot(self):
        """session_role_level_only=True 时，同一 session_id 通过不同 interface 路由到相同的 slot。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(ip="10.0.0.1", port=8000, dp_size=1)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        mock_redis = reg._redis
        mock_redis.register_script.return_value = MagicMock()
        mock_redis.scan.return_value = (0, [])

        # 模拟 balance() 对同一 session_id 始终返回同一 slot
        fixed_slot = [("10.0.0.1", 8000, 0, None)]
        with patch.object(
            ServiceRegistry,
            "_make_strategy",
        ) as mock_make:
            mock_strategy = MagicMock()
            mock_strategy.balance.return_value = fixed_slot
            mock_make.return_value = mock_strategy

            result = reg.get_route_path(
                "sid_shared",
                {
                    "worker": {
                        "iface_a": (SessionLoadBalance(), 1),
                        "iface_b": (SessionLoadBalance(), 1),
                    }
                },
                session_role_level_only=True,
            )
            # 两个 interface 的路由结果应相同（来自同一个策略对象）
            assert result["worker"]["iface_a"] == fixed_slot
            assert result["worker"]["iface_b"] == fixed_slot
            # _make_strategy 仅应被调用一次（共享同一策略实例）
            assert mock_make.call_count == 1

    def test_session_role_level_only_default_is_true(self):
        """session_role_level_only 默认值为 True，不传参时与显式传 True 行为一致。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(dp_size=2)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        mock_redis = reg._redis
        mock_redis.register_script.return_value = MagicMock()
        mock_redis.scan.return_value = (0, [])

        strategy_map = {
            "worker": {
                "iface_x": (SessionLoadBalance(), 1),
                "iface_y": (SessionLoadBalance(), 1),
            }
        }
        # 不传 session_role_level_only，应与 True 行为相同
        reg.get_route_path("sid", strategy_map)
        assert "" in reg._lb_strategies["worker"]
        assert "iface_x" not in reg._lb_strategies["worker"]
        assert "iface_y" not in reg._lb_strategies["worker"]

    def test_session_role_level_only_does_not_affect_roundrobin(self):
        """session_role_level_only=True 时，不影响 RoundRobin 策略的 interface 隔离。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(dp_size=2)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        strategy_map = {
            "worker": {
                "iface_a": (RoundRobinLoadBalance(), 1),
                "iface_b": (RoundRobinLoadBalance(), 1),
            }
        }
        reg.get_route_path("sid", strategy_map, session_role_level_only=True)

        # RoundRobin 不受影响，各 interface 应独立存放
        assert "iface_a" in reg._lb_strategies["worker"]
        assert "iface_b" in reg._lb_strategies["worker"]


class TestRouteKeyResolution:
    """route_key 解析 + 经 get_route_path 传给 balance() 的亲和 key。

    request_meta 采用 ``RequestMeta.to_dict()`` 全量结构：顶层 session_id/gc_id，
    嵌套 meta/user_meta。
    """

    def test_resolver_default_session_fallback(self):
        # 无 request_meta → 回退 session_id（等价历史 SessionLoadBalance）
        assert _resolve_route_key("req.session_id", None, "sess-1") == "sess-1"

    def test_resolver_top_level_session_id(self):
        rm = {"session_id": "s-9", "gc_id": "r-1", "meta": {}, "user_meta": {}}
        assert _resolve_route_key("req.session_id", rm, "fb") == "s-9"

    def test_resolver_top_level_rid(self):
        rm = {"session_id": "s-9", "gc_id": "r-1", "meta": {}, "user_meta": {}}
        assert _resolve_route_key("req.gc_id", rm, "fb") == "r-1"

    def test_resolver_nested_meta_field(self):
        rm = {"session_id": "s", "meta": {"user_id": "u-42"}, "user_meta": {}}
        assert _resolve_route_key("req.meta.user_id", rm, "fb") == "u-42"

    def test_resolver_nested_user_meta_field(self):
        rm = {"session_id": "s", "meta": {}, "user_meta": {"tenant": "t-7"}}
        assert _resolve_route_key("req.user_meta.tenant", rm, "fb") == "t-7"

    def test_resolver_missing_path_falls_back(self):
        rm = {"session_id": "s", "meta": {}, "user_meta": {}}
        assert _resolve_route_key("req.meta.user_id", rm, "sess-fb") == "sess-fb"

    def test_resolver_deep_nested_path(self):
        rm = {"meta": {"user": {"id": "nested-7"}}}
        assert _resolve_route_key("req.meta.user.id", rm, "fb") == "nested-7"

    def test_resolver_none_value_falls_back(self):
        rm = {"meta": {"user_id": None}}
        assert _resolve_route_key("req.meta.user_id", rm, "fb6") == "fb6"

    def test_keyed_strategy_receives_resolved_key(self):
        """KeyedLoadBalance(route_key=req.meta.user_id) 时 balance() 收到 user_id 而非 session_id。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(dp_size=1)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)
        reg._redis.register_script.return_value = MagicMock()
        reg._redis.scan.return_value = (0, [])

        with patch.object(ServiceRegistry, "_make_strategy") as mock_make:
            mock_strategy = MagicMock()
            mock_strategy.balance.return_value = [("10.0.0.1", 8000, 0, None)]
            mock_make.return_value = mock_strategy

            reg.get_route_path(
                "sess-ignored",
                {"worker": {"iface": (KeyedLoadBalance(route_key="req.meta.user_id"), 1)}},
                request_meta={
                    "session_id": "sess-ignored",
                    "meta": {"user_id": "u-77"},
                    "user_meta": {},
                },
            )
            # balance 第一个参数应为解析出的 user_id，而非 session_id
            mock_strategy.balance.assert_called_once()
            assert mock_strategy.balance.call_args.args[0] == "u-77"

    def test_session_strategy_uses_top_level_session_id(self):
        """SessionLoadBalance（默认 route_key=req.session_id）解析顶层 session_id。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(dp_size=1)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)
        reg._redis.register_script.return_value = MagicMock()
        reg._redis.scan.return_value = (0, [])

        with patch.object(ServiceRegistry, "_make_strategy") as mock_make:
            mock_strategy = MagicMock()
            mock_strategy.balance.return_value = [("10.0.0.1", 8000, 0, None)]
            mock_make.return_value = mock_strategy

            reg.get_route_path(
                "fallback-sid",
                {"worker": {"iface": (SessionLoadBalance(), 1)}},
                request_meta={"session_id": "real-sid", "meta": {}, "user_meta": {}},
            )
            assert mock_strategy.balance.call_args.args[0] == "real-sid"

    def test_roundrobin_ignores_route_key(self):
        """非 keyed 策略沿用 session_id 占位，不解析 route_key。"""
        reg = _make_registry()
        replicas = {"10.0.0.1:8000": _make_role_meta(dp_size=1)}
        reg._load_role_from_redis = MagicMock(return_value=replicas)

        with patch.object(ServiceRegistry, "_make_strategy") as mock_make:
            mock_strategy = MagicMock()
            mock_strategy.balance.return_value = [("10.0.0.1", 8000, 0, None)]
            mock_make.return_value = mock_strategy

            reg.get_route_path(
                "sess-rr",
                {"worker": {"iface": (RoundRobinLoadBalance(), 1)}},
                request_meta={"meta": {"user_id": "u-77"}},
            )
            assert mock_strategy.balance.call_args.args[0] == "sess-rr"


class TestMakeStrategy:
    def test_roundrobin_strategy(self):
        mock_redis = MagicMock()
        replicas = {"10.0.0.1:8000": _make_role_meta()}
        strategy = ServiceRegistry._make_strategy(
            RoundRobinLoadBalance(),
            replicas,
            redis_client=mock_redis,
        )
        from omni_flow.control_flow.discovery.load_balance_strategy import RoundRobinLoadBalanceStrategy
        assert isinstance(strategy, RoundRobinLoadBalanceStrategy)

    def test_broadcast_strategy(self):
        mock_redis = MagicMock()
        replicas = {"10.0.0.1:8000": _make_role_meta()}
        strategy = ServiceRegistry._make_strategy(
            BroadcastLoadBalance(),
            replicas,
            redis_client=mock_redis,
        )
        from omni_flow.control_flow.discovery.load_balance_strategy import (
            BroadcastLoadBalanceStrategy,
        )
        assert isinstance(strategy, BroadcastLoadBalanceStrategy)

    def test_session_strategy(self):
        mock_redis = MagicMock()
        # KeyedLoadBalanceStrategy.__init__ 调用 redis.register_script 和 redis.scan
        mock_redis.register_script.return_value = MagicMock()
        # scan 被 update_role 内的 session 清理逻辑调用，返回空结果避免迭代 Mock 对象
        mock_redis.scan.return_value = (0, [])
        replicas = {"10.0.0.1:8000": _make_role_meta()}
        strategy = ServiceRegistry._make_strategy(
            SessionLoadBalance(),
            replicas,
            role_name="worker",
            interface="iface",
            redis_client=mock_redis,
        )
        from omni_flow.control_flow.discovery.load_balance_strategy import KeyedLoadBalanceStrategy
        assert isinstance(strategy, KeyedLoadBalanceStrategy)

    def test_redis_client_none_raises(self):
        replicas = {"10.0.0.1:8000": _make_role_meta()}
        with pytest.raises(ValueError, match="Redis client"):
            ServiceRegistry._make_strategy(
                RoundRobinLoadBalance(),
                replicas,
                redis_client=None,
            )

    def test_unknown_strategy_raises(self):
        mock_redis = MagicMock()
        replicas = {"10.0.0.1:8000": _make_role_meta()}
        # 非 LoadBalance 实例（不在派生体系内）应被 _make_strategy 拒绝
        unknown = object()
        with pytest.raises((ValueError, AttributeError)):
            ServiceRegistry._make_strategy(unknown, replicas, redis_client=mock_redis)


# ---------------------------------------------------------------------------
# 8. KV 操作测试
# ---------------------------------------------------------------------------

class TestKVOperations:
    def test_set_kv_success(self):
        reg = _make_registry()
        ok = reg.set_kv("mykey", "myvalue", ttl=60)
        assert ok is True
        reg._redis.set.assert_called_once_with("mykey", "myvalue", ex=60)

    def test_set_kv_redis_error(self):
        reg = _make_registry()
        reg._redis.set.side_effect = Exception("connection error")
        ok = reg.set_kv("mykey", "myvalue", ttl=60)
        assert ok is False

    def test_get_kv_returns_value(self):
        reg = _make_registry()
        reg._redis.get.return_value = "hello"
        assert reg.get_kv("mykey") == "hello"

    def test_get_kv_returns_none_when_missing(self):
        reg = _make_registry()
        reg._redis.get.return_value = None
        assert reg.get_kv("nonexistent") is None

    def test_get_kv_redis_error(self):
        reg = _make_registry()
        reg._redis.get.side_effect = Exception("timeout")
        assert reg.get_kv("mykey") is None

    def test_batch_get_kv_empty_list(self):
        reg = _make_registry()
        result = reg.batch_get_kv([])
        assert result == {}
        reg._redis.pipeline.assert_not_called()

    def test_batch_get_kv_success(self):
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = ["v1", None, "v3"]
        result = reg.batch_get_kv(["k1", "k2", "k3"])
        assert result == {"k1": "v1", "k2": None, "k3": "v3"}

    def test_batch_get_kv_redis_error(self):
        reg = _make_registry()
        reg._redis.pipeline.side_effect = Exception("Redis error")
        result = reg.batch_get_kv(["k1", "k2"])
        assert result == {"k1": None, "k2": None}

    def test_delete_kv_success(self):
        reg = _make_registry()
        ok = reg.delete_kv("mykey")
        assert ok is True
        reg._redis.delete.assert_called_once_with("mykey")

    def test_delete_kv_redis_error(self):
        reg = _make_registry()
        reg._redis.delete.side_effect = Exception("error")
        ok = reg.delete_kv("mykey")
        assert ok is False

    # ------------------------------------------------------------------
    # batch_delete_kv
    # ------------------------------------------------------------------

    def test_batch_delete_kv_success(self):
        """批量删除多个 key 时，单次调用 delete(*keys) 并返回全 True 字典。"""
        reg = _make_registry()
        keys = ["k1", "k2", "k3"]
        result = reg.batch_delete_kv(keys)
        assert result == {"k1": True, "k2": True, "k3": True}
        reg._redis.delete.assert_called_once_with("k1", "k2", "k3")

    def test_batch_delete_kv_single_key(self):
        """单个 key 时也应平滑工作。"""
        reg = _make_registry()
        result = reg.batch_delete_kv(["only"])
        assert result == {"only": True}
        reg._redis.delete.assert_called_once_with("only")

    def test_batch_delete_kv_empty_list(self):
        """空列表时直接返回空字典，不调用 delete。"""
        reg = _make_registry()
        result = reg.batch_delete_kv([])
        assert result == {}
        reg._redis.delete.assert_not_called()

    def test_batch_delete_kv_keys_not_exist(self):
        """key 不存在时 Redis DEL 也正常执行，返回 True（操作已发出）。"""
        reg = _make_registry()
        reg._redis.delete.return_value = 0  # 删除 0 个（均不存在）
        result = reg.batch_delete_kv(["ghost1", "ghost2"])
        assert result == {"ghost1": True, "ghost2": True}

    def test_batch_delete_kv_uses_single_delete_call(self):
        """必须一次调用 delete，不得多次循环。"""
        reg = _make_registry()
        reg.batch_delete_kv(["a", "b", "c", "d"])
        assert reg._redis.delete.call_count == 1

    def test_batch_delete_kv_does_not_use_pipeline(self):
        """batch_delete_kv 不应使用 pipeline（Redis DEL 原生支持多 key）。"""
        reg = _make_registry()
        reg.batch_delete_kv(["k1", "k2"])
        reg._redis.pipeline.assert_not_called()

    def test_batch_delete_kv_redis_error_returns_all_false(self):
        """当 Redis 抛出异常时，所有 key 均映射为 False。"""
        reg = _make_registry()
        reg._redis.delete.side_effect = Exception("conn error")
        result = reg.batch_delete_kv(["x", "y", "z"])
        assert result == {"x": False, "y": False, "z": False}

    def test_batch_delete_kv_order_preserved(self):
        """返回字典的 key 顺序与输入列表一致。"""
        reg = _make_registry()
        keys = ["kc", "ka", "kb"]
        result = reg.batch_delete_kv(keys)
        assert list(result.keys()) == keys

    def test_batch_delete_kv_large_batch(self):
        """大批量 key（100个）一次删除，不分批。"""
        reg = _make_registry()
        keys = [f"ns:{i}" for i in range(100)]
        result = reg.batch_delete_kv(keys)
        assert len(result) == 100
        assert all(v is True for v in result.values())
        assert reg._redis.delete.call_count == 1
        reg._redis.delete.assert_called_once_with(*keys)

    # ------------------------------------------------------------------
    # scan_kv_by_prefix
    # ------------------------------------------------------------------

    def test_scan_kv_by_prefix_single_batch(self):
        """SCAN 一次返回（cursor=0）时，直接得到所有匹配 key。"""
        reg = _make_registry()
        reg._redis.scan.return_value = (0, ["ns:a", "ns:b", "ns:c"])
        result = reg.scan_kv_by_prefix("ns:")
        assert sorted(result) == ["ns:a", "ns:b", "ns:c"]
        reg._redis.scan.assert_called_once_with(0, match="ns:*", count=200)

    def test_scan_kv_by_prefix_multi_batch(self):
        """SCAN 多次迭代（cursor 非零）时，合并所有批次结果。"""
        reg = _make_registry()
        reg._redis.scan.side_effect = [
            (5,  ["ns:a", "ns:b"]),   # 第1批，cursor=5 继续
            (0,  ["ns:c"]),            # 第2批，cursor=0 结束
        ]
        result = reg.scan_kv_by_prefix("ns:")
        assert sorted(result) == ["ns:a", "ns:b", "ns:c"]
        assert reg._redis.scan.call_count == 2

    def test_scan_kv_by_prefix_no_match(self):
        """无匹配 key 时返回空列表。"""
        reg = _make_registry()
        reg._redis.scan.return_value = (0, [])
        assert reg.scan_kv_by_prefix("nonexistent:") == []

    def test_scan_kv_by_prefix_pattern_appends_wildcard(self):
        """传入的 prefix 会自动追加 '*' 组成 glob 模式。"""
        reg = _make_registry()
        reg._redis.scan.return_value = (0, [])
        reg.scan_kv_by_prefix("omni:kv:")
        call_kwargs = reg._redis.scan.call_args
        match_arg = call_kwargs[1].get("match") or call_kwargs[0][1]
        assert match_arg == "omni:kv:*"

    def test_scan_kv_by_prefix_custom_count(self):
        """count 参数应透传给 SCAN。"""
        reg = _make_registry()
        reg._redis.scan.return_value = (0, [])
        reg.scan_kv_by_prefix("ns:", count=500)
        call_kwargs = reg._redis.scan.call_args
        count_arg = call_kwargs[1].get("count") or call_kwargs[0][2]
        assert count_arg == 500

    def test_scan_kv_by_prefix_redis_error_returns_empty(self):
        """SCAN 抛出异常时返回空列表，不向上传播。"""
        reg = _make_registry()
        reg._redis.scan.side_effect = Exception("conn error")
        assert reg.scan_kv_by_prefix("ns:") == []

    def test_scan_kv_by_prefix_many_batches(self):
        """多于两批时，所有批次的 key 均被收集。"""
        reg = _make_registry()
        reg._redis.scan.side_effect = [
            (1, [f"ns:{i}" for i in range(5)]),
            (2, [f"ns:{i}" for i in range(5, 10)]),
            (0, [f"ns:{i}" for i in range(10, 15)]),
        ]
        result = reg.scan_kv_by_prefix("ns:")
        assert len(result) == 15
        assert sorted(result) == sorted(f"ns:{i}" for i in range(15))

    # ------------------------------------------------------------------
    # get_kv_by_prefix
    # ------------------------------------------------------------------

    def _setup_prefix_scan(self, reg, keys: list):
        """配置 scan mock 一次返回给定的 keys。"""
        reg._redis.scan.return_value = (0, keys)

    def test_get_kv_by_prefix_success(self):
        """前缀匹配到多个 key 时，pipeline GET 批量读取所有 value。"""
        reg = _make_registry()
        self._setup_prefix_scan(reg, ["ns:a", "ns:b", "ns:c"])
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = ["v_a", "v_b", "v_c"]
        result = reg.get_kv_by_prefix("ns:")
        assert result == {"ns:a": "v_a", "ns:b": "v_b", "ns:c": "v_c"}

    def test_get_kv_by_prefix_no_match_returns_empty(self):
        """SCAN 无匹配时直接返回空字典，不调用 pipeline。"""
        reg = _make_registry()
        reg._redis.scan.return_value = (0, [])
        result = reg.get_kv_by_prefix("nonexistent:")
        assert result == {}
        reg._redis.pipeline.assert_not_called()

    def test_get_kv_by_prefix_some_values_expired(self):
        """SCAN 与 GET 之间部分 key 过期，对应 value 应为 None。"""
        reg = _make_registry()
        self._setup_prefix_scan(reg, ["ns:alive", "ns:expired"])
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = ["alive_val", None]  # ns:expired 已过期
        result = reg.get_kv_by_prefix("ns:")
        assert result["ns:alive"] == "alive_val"
        assert result["ns:expired"] is None

    def test_get_kv_by_prefix_single_key(self):
        """只有一个 key 匹配时，正常返回。"""
        reg = _make_registry()
        self._setup_prefix_scan(reg, ["ns:only"])
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = ["only_val"]
        result = reg.get_kv_by_prefix("ns:")
        assert result == {"ns:only": "only_val"}

    def test_get_kv_by_prefix_pipeline_uses_non_transaction_mode(self):
        """pipeline 应以 transaction=False 模式创建。"""
        reg = _make_registry()
        self._setup_prefix_scan(reg, ["ns:k"])
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = ["v"]
        reg.get_kv_by_prefix("ns:")
        reg._redis.pipeline.assert_called_once_with(transaction=False)

    def test_get_kv_by_prefix_pipeline_get_called_per_key(self):
        """pipeline.get 应对每个 key 精确调用一次。"""
        reg = _make_registry()
        keys = ["ns:x", "ns:y", "ns:z"]
        self._setup_prefix_scan(reg, keys)
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = ["vx", "vy", "vz"]
        reg.get_kv_by_prefix("ns:")
        assert pipe.get.call_count == 3
        pipe.get.assert_any_call("ns:x")
        pipe.get.assert_any_call("ns:y")
        pipe.get.assert_any_call("ns:z")

    def test_get_kv_by_prefix_scan_error_returns_empty(self):
        """SCAN 阶段异常时返回空字典。"""
        reg = _make_registry()
        reg._redis.scan.side_effect = Exception("scan error")
        result = reg.get_kv_by_prefix("ns:")
        assert result == {}

    def test_get_kv_by_prefix_pipeline_error_returns_empty(self):
        """pipeline.execute() 异常时返回空字典。"""
        reg = _make_registry()
        self._setup_prefix_scan(reg, ["ns:a", "ns:b"])
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.side_effect = Exception("timeout")
        result = reg.get_kv_by_prefix("ns:")
        assert result == {}

    def test_get_kv_by_prefix_multi_batch_scan(self):
        """SCAN 多批迭代时，所有 key 均被 GET。"""
        reg = _make_registry()
        reg._redis.scan.side_effect = [
            (3, ["ns:a", "ns:b"]),
            (0, ["ns:c", "ns:d"]),
        ]
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = ["va", "vb", "vc", "vd"]
        result = reg.get_kv_by_prefix("ns:")
        assert result == {"ns:a": "va", "ns:b": "vb", "ns:c": "vc", "ns:d": "vd"}
        assert pipe.get.call_count == 4

    def test_get_kv_by_prefix_order_matches_scan_order(self):
        """返回字典的 key 顺序与 SCAN 扫描顺序一致（zip 对应正确）。"""
        reg = _make_registry()
        # 使用非字母序，确认 zip 顺序正确而非排序顺序
        keys = ["ns:z", "ns:a", "ns:m"]
        self._setup_prefix_scan(reg, keys)
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = ["vz", "va", "vm"]
        result = reg.get_kv_by_prefix("ns:")
        items = list(result.items())
        assert items[0] == ("ns:z", "vz")
        assert items[1] == ("ns:a", "va")
        assert items[2] == ("ns:m", "vm")


# ---------------------------------------------------------------------------
# 9. 生命周期测试
# ---------------------------------------------------------------------------

class TestLifecycle:
    def test_start_sets_running(self):
        reg = _make_registry(heartbeat_interval=100.0, query_interval=-1)
        reg.start()
        assert reg._running is True
        reg.stop()

    def test_start_idempotent(self):
        """第二次 start 不应启动新线程。"""
        reg = _make_registry(heartbeat_interval=100.0, query_interval=-1)
        reg.start()
        hb_thread = reg._heartbeat_thread
        reg.start()  # 幂等
        assert reg._heartbeat_thread is hb_thread
        reg.stop()

    def test_stop_clears_running(self):
        reg = _make_registry(heartbeat_interval=100.0, query_interval=-1)
        reg.start()
        reg.stop()
        assert reg._running is False

    def test_stop_idempotent(self):
        """未 start 时调用 stop 不报错。"""
        reg = _make_registry()
        reg.stop()  # 无异常

    def test_stop_wakes_heartbeat_thread(self):
        """stop 应立即唤醒心跳线程而不用等待整个 interval。"""
        reg = _make_registry(heartbeat_interval=60.0, query_interval=-1)
        reg.start()
        t0 = time.time()
        reg.stop()
        elapsed = time.time() - t0
        # 如果 stop 正确唤醒了心跳线程，耗时应远小于 60 秒
        assert elapsed < 5.0

    def test_restart_works_after_stop(self):
        """stop 后可以再次 start（_hb_stop_event 需被重置）。"""
        reg = _make_registry(heartbeat_interval=100.0, query_interval=-1)
        reg.start()
        reg.stop()
        # 再次 start 不应卡住
        reg.start()
        assert reg._running is True
        # 心跳线程应该是新的
        assert reg._heartbeat_thread is not None
        assert reg._heartbeat_thread.is_alive()
        reg.stop()

    def test_query_thread_started_when_interval_positive(self):
        reg = _make_registry(heartbeat_interval=100.0, query_interval=100.0)
        # mock _refresh_role_cache 避免真正连接 Redis
        reg._refresh_role_cache = MagicMock()
        reg.start()
        # 等待查询线程启动
        time.sleep(0.05)
        assert reg._query_thread is not None
        reg.stop()

    def test_query_thread_not_started_when_interval_negative(self):
        reg = _make_registry(heartbeat_interval=100.0, query_interval=-1)
        reg.start()
        assert reg._query_thread is None
        reg.stop()

    def test_stop_wakes_query_thread(self):
        """stop 应同样立即唤醒查询刷新线程。"""
        reg = _make_registry(heartbeat_interval=100.0, query_interval=60.0)
        reg._refresh_role_cache = MagicMock()
        reg.start()
        time.sleep(0.05)
        t0 = time.time()
        reg.stop()
        elapsed = time.time() - t0
        assert elapsed < 5.0

    def test_stop_calls_session_lb_stop(self):
        """stop 时应调用 KeyedLoadBalanceStrategy.stop()。"""
        reg = _make_registry(heartbeat_interval=100.0, query_interval=-1)
        mock_session_strategy = MagicMock(spec=["stop"])
        # 注入一个 mock KeyedLoadBalanceStrategy
        from omni_flow.control_flow.discovery.load_balance_strategy import KeyedLoadBalanceStrategy
        mock_session = MagicMock(spec=KeyedLoadBalanceStrategy)
        reg._lb_strategies = {
            "worker": {
                "iface": {
                    SessionLoadBalance(): mock_session
                }
            }
        }
        reg.start()
        reg.stop()
        mock_session.stop.assert_called_once()


# ---------------------------------------------------------------------------
# 10. MM 地址映射测试（batch_get_mm_info）
# ---------------------------------------------------------------------------

class TestBatchGetMmInfo:
    """batch_get_mm_info 批量查询 MM 地址信息接口测试"""

    def test_empty_list_returns_empty_dict(self):
        """ip_port_list 为空时，直接返回空字典，不调用 Redis。"""
        reg = _make_registry()
        result = reg.batch_get_mm_info([])
        assert result == {}
        reg._redis.pipeline.assert_not_called()

    def test_single_entry_full_data(self):
        """pipeline 返回完整数据时，mm_port 和 mm_ipc_path 正确解析。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [
            {"mm_port": "19922", "mm_ipc_path": "/tmp/mm.ipc"}
        ]
        result = reg.batch_get_mm_info([("10.0.0.1", 8000)])
        assert result == {("10.0.0.1", 8000): (19922, "/tmp/mm.ipc")}

    def test_multiple_entries_all_present(self):
        """pipeline 批量返回多条完整记录时，所有条目正确解析。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [
            {"mm_port": "5000", "mm_ipc_path": "/tmp/a.ipc"},
            {"mm_port": "5001", "mm_ipc_path": "/tmp/b.ipc"},
        ]
        result = reg.batch_get_mm_info([("10.0.0.1", 8000), ("10.0.0.2", 8001)])
        assert result[("10.0.0.1", 8000)] == (5000, "/tmp/a.ipc")
        assert result[("10.0.0.2", 8001)] == (5001, "/tmp/b.ipc")

    def test_missing_entry_returns_none_none(self):
        """hgetall 返回空字典（key 不存在）时，对应值应为 (None, None)。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [{}]  # key 不存在
        result = reg.batch_get_mm_info([("10.0.0.1", 8000)])
        assert result == {("10.0.0.1", 8000): (None, None)}

    def test_partial_missing(self):
        """部分节点有数据、部分无数据时，分别返回对应类型。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [
            {"mm_port": "7000", "mm_ipc_path": "/tmp/x.ipc"},
            {},   # 缺失
            {"mm_ipc_path": "/tmp/z.ipc"},  # 仅有 mm_ipc_path，无 mm_port
        ]
        addrs = [("10.0.0.1", 8000), ("10.0.0.2", 8001), ("10.0.0.3", 8002)]
        result = reg.batch_get_mm_info(addrs)
        assert result[("10.0.0.1", 8000)] == (7000, "/tmp/x.ipc")
        assert result[("10.0.0.2", 8001)] == (None, None)
        assert result[("10.0.0.3", 8002)] == (None, "/tmp/z.ipc")

    def test_mm_ipc_path_empty_string_becomes_none(self):
        """mm_ipc_path 为空字符串时，应映射为 None。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [{"mm_port": "8888", "mm_ipc_path": ""}]
        result = reg.batch_get_mm_info([("10.0.0.1", 8000)])
        assert result[("10.0.0.1", 8000)] == (8888, None)

    def test_mm_port_empty_string_becomes_none(self):
        """mm_port 为空字符串时，应映射为 None。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [{"mm_port": "", "mm_ipc_path": "/tmp/m.ipc"}]
        result = reg.batch_get_mm_info([("10.0.0.1", 8000)])
        assert result[("10.0.0.1", 8000)] == (None, "/tmp/m.ipc")

    def test_redis_pipeline_exception_returns_none_none_for_all(self):
        """pipeline() 调用抛出异常时，所有地址均降级返回 (None, None)。"""
        reg = _make_registry()
        reg._redis.pipeline.side_effect = Exception("Redis down")
        addrs = [("10.0.0.1", 8000), ("10.0.0.2", 8001)]
        result = reg.batch_get_mm_info(addrs)
        assert result == {
            ("10.0.0.1", 8000): (None, None),
            ("10.0.0.2", 8001): (None, None),
        }

    def test_pipeline_execute_exception_returns_none_none(self):
        """pipeline.execute() 抛出异常时，同样全部降级返回 (None, None)。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.side_effect = Exception("timeout")
        addrs = [("127.0.0.1", 9000)]
        result = reg.batch_get_mm_info(addrs)
        assert result == {("127.0.0.1", 9000): (None, None)}

    def test_pipeline_uses_non_transaction_mode(self):
        """pipeline 应以 transaction=False 模式创建（高性能批量读取）。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [{}]
        reg.batch_get_mm_info([("10.0.0.1", 8000)])
        reg._redis.pipeline.assert_called_once_with(transaction=False)

    def test_hgetall_called_with_correct_mm_map_key(self):
        """pipeline.hgetall 应以正确的 mm_map key 调用。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [{"mm_port": "9000"}]
        reg.batch_get_mm_info([("192.168.0.1", 7777)])
        pipe.hgetall.assert_called_once_with(_mm_map_key("192.168.0.1", 7777))

    def test_mm_port_is_integer_in_result(self):
        """mm_port 应被转换为 int 类型，而非字符串。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [{"mm_port": "12345", "mm_ipc_path": "/tmp/p.ipc"}]
        result = reg.batch_get_mm_info([("10.0.0.1", 8000)])
        mm_port, _ = result[("10.0.0.1", 8000)]
        assert isinstance(mm_port, int)
        assert mm_port == 12345

    def test_order_preserved_in_result(self):
        """结果字典的键顺序应与输入 ip_port_list 顺序一致（zip 对应关系正确）。"""
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        # 刻意让端口不连续，验证 zip 顺序不乱
        pipe.execute.return_value = [
            {"mm_port": "1001", "mm_ipc_path": "/tmp/1.ipc"},
            {"mm_port": "2002", "mm_ipc_path": "/tmp/2.ipc"},
            {"mm_port": "3003", "mm_ipc_path": "/tmp/3.ipc"},
        ]
        addrs = [("10.0.0.9", 9009), ("10.0.0.7", 7007), ("10.0.0.5", 5005)]
        result = reg.batch_get_mm_info(addrs)
        assert result[("10.0.0.9", 9009)] == (1001, "/tmp/1.ipc")
        assert result[("10.0.0.7", 7007)] == (2002, "/tmp/2.ipc")
        assert result[("10.0.0.5", 5005)] == (3003, "/tmp/3.ipc")


# ---------------------------------------------------------------------------
# 11. 编解码工具测试（_encode_elem / _decode_elem）
# ---------------------------------------------------------------------------

import struct as _struct

# int32 边界值（-2^31 ~ 2^31-1）
_INT32_CASES = [
    0, 1, -1,
    127, -128,                          # 1字节 zigzag varint 边界
    128, -129,                          # 2字节 zigzag varint 起始
    2**15 - 1, -(2**15),               # int16 边界
    2**31 - 1, -(2**31),               # int32 边界
]

# int64 专有边界值（超出 int32 范围）
_INT64_ONLY_CASES = [
    2**31, -(2**31) - 1,               # 刚超出 int32
    2**32 - 1, -(2**32),               # uint32 边界
    2**63 - 1, -(2**63),               # int64 边界（Python int 无溢出）
]

# float64（Python float 即 IEEE-754 double）测试值
_FLOAT64_CASES = [
    0.0, -0.0,
    1.0, -1.0,
    3.14159265358979323846,            # π (float64 精度)
    -2.718281828459045,                # -e
    1.1754943508e-38,                  # 接近 float32 最小正规数
    3.4028235e+38,                     # float32 最大值
    1.7976931348623157e+308,           # float64 最大值
    5e-324,                            # float64 最小正值（次正规数）
    float('inf'), float('-inf'),
]

# float32 精度范围内的值（用 struct 验证精度）
_FLOAT32_PRECISION_CASES = [
    _struct.unpack('>f', _struct.pack('>f', v))[0]  # 先舍入到 float32 再转 float64
    for v in [0.0, 1.0, -1.0, 3.14159265, 1.1754944e-38, 3.4028235e+38]
]


class TestEncodeDecodeElem:
    """_encode_elem / _decode_elem 编解码单元测试。"""

    # ------------------------------------------------------------------
    # int32 范围
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("v", _INT32_CASES)
    def test_int32_roundtrip(self, v: int):
        """int32 范围内的值经编解码后应精确还原。"""
        enc = _encode_elem(v)
        assert enc.startswith('i'), f"int 编码应以 'i' 开头，实际: {enc!r}"
        dec = _decode_elem(enc, int)
        assert dec == v, f"int32 {v} 编解码不匹配: encoded={enc!r}, decoded={dec}"
        assert isinstance(dec, int)

    @pytest.mark.parametrize("v", _INT32_CASES)
    def test_int32_encoded_is_ascii_safe(self, v: int):
        """int32 编码结果必须全部是 ASCII 可打印字符（Redis string 安全）。"""
        enc = _encode_elem(v)
        assert enc.isascii() and enc.isprintable(), f"编码结果含非 ASCII: {enc!r}"

    def test_int32_zero_encoding(self):
        """0 的编码应最短（zigzag=0，varint=1字节）。"""
        enc = _encode_elem(0)
        assert enc == 'i00'  # 1字节 varint(0) → base85 2字符 → 前缀 'i'

    def test_int32_positive_one(self):
        enc = _encode_elem(1)
        dec = _decode_elem(enc, int)
        assert dec == 1

    def test_int32_negative_one(self):
        enc = _encode_elem(-1)
        dec = _decode_elem(enc, int)
        assert dec == -1

    def test_int32_max(self):
        v = 2**31 - 1
        assert _decode_elem(_encode_elem(v), int) == v

    def test_int32_min(self):
        v = -(2**31)
        assert _decode_elem(_encode_elem(v), int) == v

    def test_int32_encoded_shorter_than_str_for_large_values(self):
        """int32 最大值的编码长度应短于 str() 表示。"""
        v = 2**31 - 1
        enc = _encode_elem(v)
        assert len(enc) < len(str(v)), (
            f"期望编码比字符串短，enc={enc!r}({len(enc)}), str={str(v)!r}({len(str(v))})"
        )

    # ------------------------------------------------------------------
    # int64 范围
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("v", _INT64_ONLY_CASES)
    def test_int64_roundtrip(self, v: int):
        """int64 专有范围（超出 int32）的值经编解码后应精确还原。"""
        enc = _encode_elem(v)
        assert enc.startswith('i')
        dec = _decode_elem(enc, int)
        assert dec == v, f"int64 {v} 编解码不匹配: encoded={enc!r}, decoded={dec}"
        assert isinstance(dec, int)

    def test_int64_max(self):
        v = 2**63 - 1
        assert _decode_elem(_encode_elem(v), int) == v

    def test_int64_min(self):
        v = -(2**63)
        assert _decode_elem(_encode_elem(v), int) == v

    def test_int64_encoded_shorter_than_str_for_large_values(self):
        """int64 最大值的编码长度应短于 str() 表示（19 chars → 14 chars）。"""
        v = 2**63 - 1
        enc = _encode_elem(v)
        assert len(enc) < len(str(v))

    def test_int64_cross_int32_boundary(self):
        """int32 最大值 +1 和 -1 仍能正确编解码。"""
        for v in (2**31, -(2**31) - 1):
            assert _decode_elem(_encode_elem(v), int) == v

    # ------------------------------------------------------------------
    # float32 精度范围
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("v", _FLOAT32_PRECISION_CASES)
    def test_float32_precision_roundtrip(self, v: float):
        """float32 精度范围内的值，经 float64 编解码后精确还原。"""
        enc = _encode_elem(v)
        assert enc.startswith('f'), f"float 编码应以 'f' 开头，实际: {enc!r}"
        dec = _decode_elem(enc, float)
        # 用 struct 将期望值舍入到 float64 精度再比较
        assert dec == v, f"float32 精度值 {v} 编解码不匹配: decoded={dec}"
        assert isinstance(dec, float)

    def test_float32_max_value(self):
        """float32 最大值 3.4028235e+38 编解码正确。"""
        v = 3.4028235e+38
        assert _decode_elem(_encode_elem(v), float) == pytest.approx(v, rel=1e-6)

    def test_float32_min_normal(self):
        """float32 最小正规数 1.1754944e-38 编解码正确。"""
        v = 1.1754944e-38
        assert _decode_elem(_encode_elem(v), float) == pytest.approx(v, rel=1e-6)

    def test_float32_negative(self):
        v = -3.14159265
        dec = _decode_elem(_encode_elem(v), float)
        assert dec == pytest.approx(v, rel=1e-6)

    def test_float_encoded_fixed_length(self):
        """float 编码长度固定为 11（前缀 'f' + base85(8字节) = 10 + 1）。"""
        for v in [0.0, 1.0, 3.14, -2.718, 1e300]:
            enc = _encode_elem(v)
            assert len(enc) == 11, f"float 编码长度应为 11，实际 {len(enc)} for {v}"

    # ------------------------------------------------------------------
    # float64 全范围
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("v", _FLOAT64_CASES)
    def test_float64_roundtrip(self, v: float):
        """float64 全范围值（含 inf、次正规数）经编解码后精确还原。"""
        enc = _encode_elem(v)
        assert enc.startswith('f')
        dec = _decode_elem(enc, float)
        assert dec == v or (dec != dec and v != v), (  # NaN safe 比较
            f"float64 {v} 编解码不匹配: encoded={enc!r}, decoded={dec}"
        )

    def test_float64_positive_infinity(self):
        enc = _encode_elem(float('inf'))
        assert _decode_elem(enc, float) == float('inf')

    def test_float64_negative_infinity(self):
        enc = _encode_elem(float('-inf'))
        assert _decode_elem(enc, float) == float('-inf')

    def test_float64_pi_precision(self):
        """π 的 float64 精度值编解码后应完全一致（非近似）。"""
        import math
        v = math.pi
        assert _decode_elem(_encode_elem(v), float) == v

    def test_float64_zero_and_negative_zero(self):
        """正零和负零编解码后保持区分。"""
        enc_pos = _encode_elem(0.0)
        enc_neg = _encode_elem(-0.0)
        assert _decode_elem(enc_pos, float) == 0.0
        assert _decode_elem(enc_neg, float) == -0.0
        # IEEE-754 中 +0.0 和 -0.0 的位模式不同，编码结果应不同
        assert enc_pos != enc_neg

    # ------------------------------------------------------------------
    # str 原样存储 & 向后兼容
    # ------------------------------------------------------------------

    def test_str_stored_as_is(self):
        """普通 str 无前缀原样存储。"""
        for s in ["hello", "world", "", "123", "3.14"]:
            enc = _encode_elem(s)
            assert enc == s, f"str 应原样存储，actual: {enc!r}"

    def test_str_decode_no_prefix(self):
        """无前缀的字符串（旧格式）解码 str 时应直接返回。"""
        assert _decode_elem("hello", str) == "hello"
        assert _decode_elem("123", str) == "123"

    def test_str_decode_with_s_prefix(self):
        """带 's' 前缀（bool 等走 str 路径）解码时应去掉前缀。"""
        assert _decode_elem("sTrue", str) == "True"
        assert _decode_elem("sFalse", str) == "False"

    def test_str_starting_with_i_not_misinterpreted_as_int(self):
        """以 'i' 开头的字符串（如 'iABC'）以 str 类型解码时不应被误当 int 处理。"""
        s = "iABC"
        enc = _encode_elem(s)
        # 原样存储
        assert enc == "iABC"
        # str 解码直接返回原始字符串（无前缀剥离）
        assert _decode_elem(enc, str) == "iABC"

    def test_str_starting_with_f_not_misinterpreted_as_float(self):
        """以 'f' 开头的字符串（如 'fXYZ'）以 str 类型解码时不应被误当 float 处理。"""
        s = "fXYZ"
        assert _decode_elem(_encode_elem(s), str) == "fXYZ"

    # ------------------------------------------------------------------
    # bool 不走 int 路径
    # ------------------------------------------------------------------

    def test_bool_true_uses_str_path(self):
        enc = _encode_elem(True)
        assert enc == "sTrue"

    def test_bool_false_uses_str_path(self):
        enc = _encode_elem(False)
        assert enc == "sFalse"

    # ------------------------------------------------------------------
    # 旧格式向后兼容（纯数字字符串兼容解码）
    # ------------------------------------------------------------------

    def test_legacy_int_str_decode(self):
        """旧格式纯数字字符串（无 'i' 前缀）用 int 解码时应兼容。"""
        assert _decode_elem("12345", int) == 12345
        assert _decode_elem("-99", int) == -99
        assert _decode_elem("0", int) == 0

    def test_legacy_float_str_decode(self):
        """旧格式 float 字符串（无 'f' 前缀）用 float 解码时应兼容。"""
        assert _decode_elem("3.14", float) == pytest.approx(3.14)
        assert _decode_elem("-1.0", float) == -1.0
        assert _decode_elem("1e10", float) == 1e10

    # ------------------------------------------------------------------
    # 编码结果 ASCII-safe 断言
    # ------------------------------------------------------------------

    def test_all_int32_cases_ascii_safe(self):
        for v in _INT32_CASES + _INT64_ONLY_CASES:
            enc = _encode_elem(v)
            assert all(32 <= ord(c) <= 126 for c in enc), (
                f"int {v} 编码含非 ASCII 可打印字符: {enc!r}"
            )

    def test_all_float64_cases_ascii_safe(self):
        for v in _FLOAT64_CASES:
            enc = _encode_elem(v)
            assert all(32 <= ord(c) <= 126 for c in enc), (
                f"float {v} 编码含非 ASCII 可打印字符: {enc!r}"
            )


# ---------------------------------------------------------------------------
# 12. 序列 KV 操作测试（list_append / list_set / list_get / list_len / batch_list_get）
# ---------------------------------------------------------------------------

def _make_pipe_mock(reg: ServiceRegistry):
    """创建并注入 pipeline mock，返回 pipe 对象。"""
    pipe = MagicMock()
    reg._redis.pipeline.return_value = pipe
    pipe.execute.return_value = []
    return pipe


class TestListKVOperations:
    """序列 KV 操作端到端测试（含 int32 / int64 / float32 / float64 数据类型）。"""

    # ------------------------------------------------------------------
    # list_append
    # ------------------------------------------------------------------

    def test_list_append_int32_success(self):
        """list_append 写入 int32 值时调用 RPUSH 并存储编码后字符串。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        ok = reg.list_append("k", 2**31 - 1, ttl=60)
        assert ok is True
        pipe.rpush.assert_called_once_with("k", _encode_elem(2**31 - 1))
        pipe.expire.assert_called_once_with("k", 60)

    def test_list_append_int64_success(self):
        """list_append 写入 int64 值时正确编码。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        ok = reg.list_append("k64", 2**63 - 1, ttl=30)
        assert ok is True
        pipe.rpush.assert_called_once_with("k64", _encode_elem(2**63 - 1))

    def test_list_append_negative_int64(self):
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        ok = reg.list_append("kneg", -(2**63), ttl=10)
        assert ok is True
        pipe.rpush.assert_called_once_with("kneg", _encode_elem(-(2**63)))

    def test_list_append_float_success(self):
        """list_append 写入 float 值时正确编码（固定 11 字符）。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        ok = reg.list_append("kf", 3.14159265358979, ttl=60)
        assert ok is True
        expected_enc = _encode_elem(3.14159265358979)
        assert expected_enc.startswith('f') and len(expected_enc) == 11
        pipe.rpush.assert_called_once_with("kf", expected_enc)

    def test_list_append_str_success(self):
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        ok = reg.list_append("ks", "hello", ttl=60)
        assert ok is True
        pipe.rpush.assert_called_once_with("ks", "hello")

    def test_list_append_refreshes_ttl(self):
        """每次 append 都应刷新 TTL。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        reg.list_append("k", 42, ttl=120)
        pipe.expire.assert_called_once_with("k", 120)

    def test_list_append_redis_error_returns_false(self):
        reg = _make_registry()
        reg._redis.pipeline.side_effect = Exception("conn error")
        assert reg.list_append("k", 1, ttl=60) is False

    def test_list_append_pipeline_uses_non_transaction_mode(self):
        reg = _make_registry()
        _make_pipe_mock(reg)
        reg.list_append("k", 0, ttl=10)
        reg._redis.pipeline.assert_called_once_with(transaction=False)

    # ------------------------------------------------------------------
    # list_set
    # ------------------------------------------------------------------

    def test_list_set_int32_list(self):
        """list_set 写入 int32 列表时，每个元素均以编码格式传给 RPUSH。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        values = [0, 1, -1, 2**31 - 1, -(2**31)]
        ok = reg.list_set("k", values, ttl=60)
        assert ok is True
        pipe.delete.assert_called_once_with("k")
        expected = [_encode_elem(v) for v in values]
        pipe.rpush.assert_called_once_with("k", *expected)
        pipe.expire.assert_called_once_with("k", 60)

    def test_list_set_int64_list(self):
        """list_set 写入 int64 列表（超出 int32 范围）正确编码。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        values = [2**32, 2**63 - 1, -(2**63)]
        ok = reg.list_set("k64", values, ttl=10)
        assert ok is True
        expected = [_encode_elem(v) for v in values]
        pipe.rpush.assert_called_once_with("k64", *expected)

    def test_list_set_float32_precision_list(self):
        """list_set 写入 float32 精度范围内的值，编码长度均为 11。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        values = [0.0, 1.0, -1.0, 3.14159265, 1.1754944e-38, 3.4028235e+38]
        ok = reg.list_set("kf32", values, ttl=60)
        assert ok is True
        encoded = [_encode_elem(v) for v in values]
        for enc in encoded:
            assert enc.startswith('f') and len(enc) == 11
        pipe.rpush.assert_called_once_with("kf32", *encoded)

    def test_list_set_float64_list(self):
        """list_set 写入 float64 全精度值（π、e、inf）正确编码。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        import math
        values = [math.pi, math.e, 1.7976931348623157e+308, float('inf'), float('-inf')]
        ok = reg.list_set("kf64", values, ttl=60)
        assert ok is True
        expected = [_encode_elem(v) for v in values]
        pipe.rpush.assert_called_once_with("kf64", *expected)

    def test_list_set_mixed_types(self):
        """list_set 支持 int / float / str 混合列表。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        values = [42, 3.14, "hello", -(2**40)]
        ok = reg.list_set("kmix", values, ttl=60)
        assert ok is True
        expected = [_encode_elem(v) for v in values]
        pipe.rpush.assert_called_once_with("kmix", *expected)

    def test_list_set_empty_list_only_deletes(self):
        """values 为空列表时，只执行 DEL，不执行 RPUSH / EXPIRE。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        ok = reg.list_set("k", [], ttl=60)
        assert ok is True
        pipe.delete.assert_called_once_with("k")
        pipe.rpush.assert_not_called()
        pipe.expire.assert_not_called()

    def test_list_set_redis_error_returns_false(self):
        reg = _make_registry()
        reg._redis.pipeline.side_effect = Exception("Redis down")
        assert reg.list_set("k", [1, 2], ttl=60) is False

    def test_list_set_pipeline_uses_non_transaction_mode(self):
        reg = _make_registry()
        _make_pipe_mock(reg)
        reg.list_set("k", [1], ttl=10)
        reg._redis.pipeline.assert_called_once_with(transaction=False)

    # ------------------------------------------------------------------
    # list_get
    # ------------------------------------------------------------------

    def _setup_lrange(self, reg, values):
        """配置 mock lrange 返回编码后的字符串列表。"""
        reg._redis.lrange.return_value = [_encode_elem(v) for v in values]

    def test_list_get_int32_full(self):
        """list_get 全量获取 int32 列表并正确解码。"""
        reg = _make_registry()
        values = [0, 1, -1, 127, -128, 2**31 - 1, -(2**31)]
        self._setup_lrange(reg, values)
        result = reg.list_get("k", value_type=int)
        assert result == values
        reg._redis.lrange.assert_called_once_with("k", 0, -1)

    def test_list_get_int64_full(self):
        """list_get 全量获取 int64 列表并正确解码。"""
        reg = _make_registry()
        values = [2**32, 2**63 - 1, -(2**63)]
        self._setup_lrange(reg, values)
        result = reg.list_get("k64", value_type=int)
        assert result == values

    def test_list_get_float32_precision(self):
        """list_get 获取 float32 精度范围内的 float 值，精确还原。"""
        reg = _make_registry()
        values = [0.0, 1.0, -1.0, 3.14159265, 3.4028235e+38]
        self._setup_lrange(reg, values)
        result = reg.list_get("kf32", value_type=float)
        assert result is not None
        for got, expected in zip(result, values):
            assert got == expected, f"float32 精度值 {expected} 解码为 {got}"

    def test_list_get_float64_full(self):
        """list_get 获取 float64 全精度值，完全精确还原。"""
        reg = _make_registry()
        import math
        values = [math.pi, math.e, 1.7976931348623157e+308, float('inf'), float('-inf')]
        self._setup_lrange(reg, values)
        result = reg.list_get("kf64", value_type=float)
        assert result is not None
        for got, expected in zip(result, values):
            assert got == expected, f"float64 值 {expected} 解码为 {got}"

    def test_list_get_range(self):
        """list_get 按 [start, end] 范围获取时，LRANGE 参数正确传递。"""
        reg = _make_registry()
        reg._redis.lrange.return_value = [_encode_elem(v) for v in [10, 20, 30]]
        result = reg.list_get("k", start=2, end=4, value_type=int)
        reg._redis.lrange.assert_called_once_with("k", 2, 4)
        assert result == [10, 20, 30]

    def test_list_get_key_not_exist_returns_empty(self):
        """key 不存在时，lrange 返回空列表，list_get 应返回 []。"""
        reg = _make_registry()
        reg._redis.lrange.return_value = []
        result = reg.list_get("nonexistent", value_type=int)
        assert result == []

    def test_list_get_default_value_type_is_str(self):
        """不传 value_type 时，默认以 str 解码。"""
        reg = _make_registry()
        reg._redis.lrange.return_value = ["hello", "world"]
        result = reg.list_get("k")
        assert result == ["hello", "world"]

    def test_list_get_str_with_encoded_ints_passthrough(self):
        """value_type=str 时，对编码后的 int 字符串不做解析，原样返回。"""
        reg = _make_registry()
        encoded = [_encode_elem(42), _encode_elem(-1)]
        reg._redis.lrange.return_value = encoded
        result = reg.list_get("k", value_type=str)
        assert result == encoded

    def test_list_get_redis_error_returns_none(self):
        reg = _make_registry()
        reg._redis.lrange.side_effect = Exception("timeout")
        assert reg.list_get("k", value_type=int) is None

    def test_list_get_negative_one_end_means_full(self):
        """end=-1 时 LRANGE 调用传递 -1（Redis 约定的全量语义）。"""
        reg = _make_registry()
        reg._redis.lrange.return_value = []
        reg.list_get("k", start=0, end=-1)
        reg._redis.lrange.assert_called_once_with("k", 0, -1)

    # ------------------------------------------------------------------
    # list_len
    # ------------------------------------------------------------------

    def test_list_len_returns_correct_length(self):
        reg = _make_registry()
        reg._redis.llen.return_value = 7
        assert reg.list_len("k") == 7
        reg._redis.llen.assert_called_once_with("k")

    def test_list_len_key_not_exist_returns_zero(self):
        reg = _make_registry()
        reg._redis.llen.return_value = 0
        assert reg.list_len("nonexistent") == 0

    def test_list_len_redis_error_returns_none(self):
        reg = _make_registry()
        reg._redis.llen.side_effect = Exception("error")
        assert reg.list_len("k") is None

    def test_list_len_after_appends(self):
        """模拟多次 append 后 list_len 返回对应长度。"""
        reg = _make_registry()
        reg._redis.llen.return_value = 5
        pipe = _make_pipe_mock(reg)
        for i in range(5):
            reg.list_append("k", i, ttl=60)
        assert reg.list_len("k") == 5

    # ------------------------------------------------------------------
    # batch_list_get
    # ------------------------------------------------------------------

    def test_batch_list_get_int32(self):
        """batch_list_get 批量获取多个 int32 列表并正确解码。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        ints_a = [0, 1, -1, 2**31 - 1]
        ints_b = [-(2**31), 100, -100]
        pipe.execute.return_value = [
            [_encode_elem(v) for v in ints_a],
            [_encode_elem(v) for v in ints_b],
        ]
        result = reg.batch_list_get(["ka", "kb"], value_type=int)
        assert result["ka"] == ints_a
        assert result["kb"] == ints_b

    def test_batch_list_get_int64(self):
        """batch_list_get 批量获取 int64 列表并正确解码。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        values = [2**63 - 1, -(2**63), 2**32]
        pipe.execute.return_value = [[_encode_elem(v) for v in values]]
        result = reg.batch_list_get(["k64"], value_type=int)
        assert result["k64"] == values

    def test_batch_list_get_float32(self):
        """batch_list_get 批量获取 float32 精度值并正确解码。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        values = [0.0, 1.0, -1.0, 3.14159265, 3.4028235e+38]
        pipe.execute.return_value = [[_encode_elem(v) for v in values]]
        result = reg.batch_list_get(["kf32"], value_type=float)
        assert result is not None
        for got, expected in zip(result["kf32"], values):
            assert got == expected

    def test_batch_list_get_float64(self):
        """batch_list_get 批量获取 float64 全精度值并正确解码。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        import math
        values = [math.pi, math.e, float('inf'), float('-inf')]
        pipe.execute.return_value = [[_encode_elem(v) for v in values]]
        result = reg.batch_list_get(["kf64"], value_type=float)
        assert result["kf64"] == values

    def test_batch_list_get_empty_keys(self):
        """keys 为空列表时直接返回空字典，不调用 pipeline。"""
        reg = _make_registry()
        result = reg.batch_list_get([], value_type=int)
        assert result == {}
        reg._redis.pipeline.assert_not_called()

    def test_batch_list_get_key_not_exist_returns_empty_list(self):
        """某 key 不存在时，对应值为空列表（不是 None）。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        pipe.execute.return_value = [[], [_encode_elem(1), _encode_elem(2)]]
        result = reg.batch_list_get(["nonexistent", "exists"], value_type=int)
        assert result["nonexistent"] == []
        assert result["exists"] == [1, 2]

    def test_batch_list_get_with_range(self):
        """batch_list_get 传入 start/end 时，LRANGE 参数正确传递。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        pipe.execute.return_value = [[_encode_elem(10), _encode_elem(20)]]
        reg.batch_list_get(["k"], start=1, end=3, value_type=int)
        pipe.lrange.assert_called_once_with("k", 1, 3)

    def test_batch_list_get_redis_error_returns_none_for_all(self):
        """pipeline 出现异常时，所有 key 对应值均为 None。"""
        reg = _make_registry()
        reg._redis.pipeline.side_effect = Exception("Redis down")
        result = reg.batch_list_get(["ka", "kb"], value_type=int)
        assert result == {"ka": None, "kb": None}

    def test_batch_list_get_pipeline_uses_non_transaction_mode(self):
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        pipe.execute.return_value = [[]]
        reg.batch_list_get(["k"], value_type=int)
        reg._redis.pipeline.assert_called_once_with(transaction=False)

    def test_batch_list_get_default_value_type_str(self):
        """不传 value_type 时默认为 str，不做解码转换。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        encoded = [_encode_elem(42), _encode_elem(-1)]
        pipe.execute.return_value = [encoded]
        result = reg.batch_list_get(["k"])
        # str 模式下返回原始编码字符串
        assert result["k"] == encoded

    def test_batch_list_get_order_preserved(self):
        """结果字典的键顺序应与输入 keys 列表顺序一致。"""
        reg = _make_registry()
        pipe = _make_pipe_mock(reg)
        pipe.execute.return_value = [
            [_encode_elem(1)],
            [_encode_elem(2)],
            [_encode_elem(3)],
        ]
        keys = ["kc", "ka", "kb"]
        result = reg.batch_list_get(keys, value_type=int)
        items = list(result.items())
        assert items[0] == ("kc", [1])
        assert items[1] == ("ka", [2])
        assert items[2] == ("kb", [3])


class TestCancelInterfaceRegistry:
    """RequestKey-scoped Redis discovery and cancellation tombstones."""

    def test_register_graph_call_before_interfaces(self):
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe

        reg.register_cancel_graph_call("session", "gc_id", ttl=60)

        reg._redis.pipeline.assert_called_once_with(transaction=True)
        pipe.delete.assert_called_once_with(_cancel_mark_key("session", "gc_id"))
        key, field, raw = pipe.hset.call_args.args
        assert key == _cancel_gc_key("session", "gc_id")
        assert field == _CANCEL_GRAPH_FIELD
        assert '"gc_id":"gc_id"' in raw
        pipe.sadd.assert_called_once_with(_cancel_session_key("session"), "gc_id")
        assert pipe.expire.call_args_list == [
            call(_cancel_gc_key("session", "gc_id"), 60),
            call(_cancel_session_key("session"), 60),
        ]
        pipe.execute.assert_called_once_with()

    def test_register_request_endpoint(self):
        reg = _make_registry(role_name="encoder", ip="10.0.0.1", port=9000)
        pipe = MagicMock()
        pipe.execute.return_value = [1, True, None]
        reg._redis.pipeline.return_value = pipe

        assert reg.register_cancel_interface(
            "session", "gc_id", "encode", "/_cancel_graph_call_", ttl=60,
        ) is False

        reg._redis.pipeline.assert_called_once_with(transaction=True)
        key, field, raw = pipe.hset.call_args.args
        assert key == _cancel_gc_key("session", "gc_id")
        assert field == "10.0.0.1:9000|encode"
        assert '"session_id":"session"' in raw
        assert '"route_path":"/_cancel_graph_call_"' in raw
        pipe.get.assert_called_once_with(_cancel_mark_key("session", "gc_id"))

    def test_cancel_marker_is_returned_to_late_interface(self):
        reg = _make_registry()
        pipe = MagicMock()
        pipe.execute.return_value = [1, True, "1"]
        reg._redis.pipeline.return_value = pipe

        assert reg.register_cancel_interface(
            "session", "gc_id", "generate", "/_cancel_graph_call_",
        ) is True

        reg.mark_cancelled_graph_call("session", "gc_id", ttl=30)
        pipe.set.assert_called_once_with(
            _cancel_mark_key("session", "gc_id"), "1", ex=30,
        )

    def test_get_active_graph_calls_prunes_expired_index(self):
        reg = _make_registry()
        reg._redis.smembers.return_value = {"gc_id-2", "gc_id-1"}
        pipe = MagicMock()
        pipe.execute.return_value = [True, False]
        reg._redis.pipeline.return_value = pipe

        assert reg.get_cancel_graph_calls("session") == ["gc_id-1"]
        assert pipe.hexists.call_args_list == [
            call(_cancel_gc_key("session", "gc_id-1"), _CANCEL_GRAPH_FIELD),
            call(_cancel_gc_key("session", "gc_id-2"), _CANCEL_GRAPH_FIELD),
        ]
        reg._redis.srem.assert_called_once_with(
            _cancel_session_key("session"), "gc_id-2",
        )

    def test_query_endpoints_skips_graph_metadata(self):
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe
        pipe.execute.return_value = [{
            _CANCEL_GRAPH_FIELD: (
                '{"session_id":"session","gc_id":"gc_id"}'
            ),
            "node|generate": (
                '{"session_id":"session","gc_id":"gc_id",'
                '"ip":"10.0.0.1","port":9000,'
                '"interface":"generate","route_path":"/cancel"}'
            ),
            "node|broken": "not-json",
        }]

        endpoints = reg.get_cancel_interfaces("session", "gc_id")

        assert [item["gc_id"] for item in endpoints] == ["gc_id"]
        pipe.hgetall.assert_called_once_with(_cancel_gc_key("session", "gc_id"))

    def test_remove_graph_call_endpoints_but_not_tombstone(self):
        reg = _make_registry()
        pipe = MagicMock()
        reg._redis.pipeline.return_value = pipe

        reg.remove_cancel_graph_call("session", "gc_id")

        pipe.delete.assert_called_once_with(_cancel_gc_key("session", "gc_id"))
        pipe.srem.assert_called_once_with(_cancel_session_key("session"), "gc_id")
        assert call(_cancel_mark_key("session", "gc_id")) not in pipe.delete.call_args_list
        reg._redis.delete.assert_not_called()
