"""
服务发现与注册模块 — 直连 Redis 版本

每个 Role / MemoryManager 节点持有一个 ServiceRegistry 实例，直接读写 Redis，
无需经过任何 HTTP 代理层。

职责
----
1. 心跳续约：后台线程定期通过 Lua 脚本原子地向 Redis 刷新本节点的 RoleMeta
   及 TTL，确保存活状态始终有效。心跳线程使用专属 Redis 连接（带 socket
   超时），Redis 抖动不会阻塞其他调用方。

2. 服务发现：
   - 直接模式（query_interval <= 0）：每次查询实时从 Redis 读取，数据最新但
     有一定 Redis 访问开销。
   - 缓存模式（query_interval > 0）：后台线程定期全量刷新本地快照，读取走
     内存，适合高频查询场景。不健康实例（心跳过期）在刷新时自动过滤。

3. 负载均衡（本地计算）：get_route_path 从 Redis 拉取最新副本列表后在本地
   执行 LB 算法，支持三种策略：
   - RoundRobinLoadBalance：纯本地轮询，按 (ip, port, dp_idx) 顺序分发。
   - SessionLoadBalance：会话亲和，亲和状态存储于 Redis，支持多进程共享。
   - BroadcastLoadBalance：广播，将请求路由到所有存活副本。
   副本拓扑发生变化时（ip/port/dp_size 变化），自动触发策略对象的 update_role。

4. 通用 KV 操作：提供两类接口，key 由调用方自行构造，ServiceRegistry 透明
   转发到 Redis，统一管理连接与错误处理。
   - 标量 KV：set_kv / get_kv / batch_get_kv / delete_kv / batch_delete_kv，底层
      为 Redis String（GET/SET/DEL）。scan_kv_by_prefix / get_kv_by_prefix
      支持按 key 前缀扫描并批量获取所有匹配的 key-value 对（SCAN + pipeline GET）。
   - 序列 KV：list_append / list_set / list_get / list_len /
     batch_list_get，底层为 Redis List（RPUSH/LRANGE），支持追加单个
     元素、覆盖写整个列表、按 [start, end] 范围读取（end=-1 表示全量）
     以及批量读取多个 key 的指定范围。同一个 key 不可混用两类操作。
     元素类型支持 str / int / float；写入时统一转为字符串存入 Redis，
     读取时通过 value_type 参数（默认 str）自动转回原始类型。
"""

import base64
import json
import os
import struct
import threading
import time
from typing import Dict, Optional, List, Any, Tuple, Type, Union

# 序列 KV 操作支持的元素类型
_ListElemType = Union[str, int, float]


# ---------------------------------------------------------------------------
# 紧凑编解码：序列 KV 写入 Redis 时对 int/float 进行二进制压缩编码
# ---------------------------------------------------------------------------
# 背景：Redis 存储字符串，decode_responses=True 要求 ASCII-safe 内容。
# 直接 str(int) 对大数字或 float 浪费空间；使用如下方案：
#   - int  → zigzag varint（小整数 1-2 字节）→ base85（4/5 字节比率）
#     典型：0→'0', 127→'4c', 2^31→'1<~+', 2^63→'8q*&i0TQ'
#     实测比 str(int) 平均节省 40-60%
#   - float → 8字节 IEEE-754 大端 → base85，固定 10 个 ASCII 字符
#     比 repr(float) 平均节省 20-30%
#   - str   → 原样存储，不处理
# 编码字符串前缀区分类型：
#   'i' = int(zigzag varint + base85)，'f' = float(struct + base85)，
#   's' = str（原样，无前缀——向后兼容旧数据）
# ---------------------------------------------------------------------------

def _encode_elem(v: _ListElemType) -> str:
    """将 int/float/str 编码为紧凑 ASCII 字符串，存入 Redis List。"""
    if isinstance(v, bool):          # bool 是 int 子类，需先判断
        return 's' + str(v)
    if isinstance(v, int):
        # zigzag 编码：将有符号整数映射为无符号，再做 varint
        n = (v << 1) ^ (v >> 63)     # zigzag
        buf = bytearray()
        while n >= 0x80:
            buf.append((n & 0x7F) | 0x80)
            n >>= 7
        buf.append(n)
        return 'i' + base64.b85encode(bytes(buf)).decode('ascii')
    if isinstance(v, float):
        return 'f' + base64.b85encode(struct.pack('>d', v)).decode('ascii')
    # str
    return str(v)   # 无前缀，向后兼容


def _decode_elem(s: str, vtype: Type[_ListElemType]) -> _ListElemType:
    """将 Redis List 中的 ASCII 字符串还原为目标类型。"""
    if vtype is str:
        # 去掉 's' 前缀（如果有）
        return s[1:] if s.startswith('s') else s
    if vtype is int:
        if s.startswith('i'):
            raw = base64.b85decode(s[1:])
            # varint decode
            n, shift = 0, 0
            for byte in raw:
                n |= (byte & 0x7F) << shift
                shift += 7
                if not (byte & 0x80):
                    break
            # zigzag decode
            return (n >> 1) ^ -(n & 1)
        # 兼容旧的纯数字字符串
        return int(s)
    if vtype is float:
        if s.startswith('f'):
            return struct.unpack('>d', base64.b85decode(s[1:]))[0]
        return float(s)
    return vtype(s)  # fallback

import redis

from omni_flow.control_flow.graph.graph_define import (
    LoadBalance,
    KeyedLoadBalance,
    BroadcastLoadBalance,
)
from omni_flow.control_flow.discovery.utils import RoleMeta, RoleRouteCandidate
from omni_flow.control_flow.discovery.load_balance_strategy import (
    BalanceStrategy,
    RoundRobinLoadBalanceStrategy,
    KeyedLoadBalanceStrategy,
    BroadcastLoadBalanceStrategy,
)
from omni_flow.control_flow.protocol.ids import RequestKey

from omni_flow.utils import logging

logger = logging.getLogger(__name__)


def _resolve_route_key(route_key: str, request_meta: Optional[Dict[str, Any]], session_id: str) -> str:
    """按 ``route_key`` 点分路径从 ``request_meta`` 取亲和 key 值。

    ``request_meta`` 是 ``RequestMeta.to_dict()`` 全量结构，形如::

        {
          "session_id": "...",   # 顶层
          "gc_id": "...",        # 顶层
          "dp_room": 0,          # 顶层
          "meta": {...},         # 嵌套子树
          "user_meta": {...},    # 嵌套子树
        }

    ``route_key`` 首段 ``req`` 指代 RequestMeta 本身，故仅跳过这一段，对剩余
    路径在 ``request_meta`` 上逐级取值。支持：
      - ``req.session_id`` / ``req.gc_id``    → 顶层字段
      - ``req.meta.<field>``                  → ``meta[<field>]``
      - ``req.user_meta.<field>``             → ``user_meta[<field>]``

    取不到（request_meta 为空、路径缺失、值为 None）时回退到 ``session_id``，
    保证至少有亲和 key 可用（等价于历史 SessionLoadBalance 行为）。
    """
    if request_meta is None:
        return str(session_id)
    parts = route_key.split(".")
    # 仅跳过首段 "req"（= RequestMeta 根）；其余路径直接落到 to_dict 结构上
    if parts and parts[0] == "req":
        parts = parts[1:]
    if not parts:
        return str(session_id)
    cur: Any = request_meta
    for seg in parts:
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        else:
            return str(session_id)
    return str(cur) if cur is not None else str(session_id)

# ---------------------------------------------------------------------------
# Redis key
# ---------------------------------------------------------------------------
_ROLE_KEY_PREFIX       = "omni:role"
_ROLE_INDEX_PREFIX     = "omni:role_index"
_CANCEL_GC_PREFIX      = "omni:cancel_gc"
_CANCEL_SESSION_PREFIX = "omni:cancel_session"
_CANCEL_MARK_PREFIX    = "omni:cancel_mark"
_CANCEL_GRAPH_FIELD    = "__graph__"
# all-node 索引：曾经注册过的所有节点（即便已下线）。由 ``_ROLE_ALL_INDEX_TTL``
# 给出一个很长的 TTL（默认 1 年），主要用于配合 GlobalParamsMetaManager 的
# 死节点清理 —— dead = all − alive。节点清理完毕后会从该 Set 中移除。
_ROLE_ALL_INDEX_PREFIX = "omni:role_all_index"
# all-index Set 的 TTL（秒）。使用远长于心跳的 TTL，仅用于兜底防止 Redis 被
# 遗留 key 污染；正常路径下 dead 节点会在 cleanup 完成后被显式 SREM。
_ROLE_ALL_INDEX_TTL: int = 365 * 24 * 3600


def _cancel_gc_key(session_id: str, gc_id: str) -> str:
    return f"{_CANCEL_GC_PREFIX}:{session_id}:{gc_id}"


def _cancel_session_key(session_id: str) -> str:
    return f"{_CANCEL_SESSION_PREFIX}:{session_id}"


def _cancel_mark_key(session_id: str, gc_id: str) -> str:
    return f"{_CANCEL_MARK_PREFIX}:{session_id}:{gc_id}"


def _role_key(role_name: str, ip: str, port: int) -> str:
    """Redis Hash key，以 ip:port 作为全局唯一标识，多机独立启动不冲突。"""
    return f"{_ROLE_KEY_PREFIX}:{role_name}:{ip}:{port}"


def _role_index_key(role_name: str) -> str:
    return f"{_ROLE_INDEX_PREFIX}:{role_name}"


def _role_all_index_key(role_name: str) -> str:
    """Redis Set key，存储曾经注册过的所有 role 实例（即便已下线）。

    与 ``_role_index_key`` 的区别：
      - ``_role_index_key``：alive 索引，TTL 随心跳刷新，节点心跳停止后由
        ``_load_role_from_redis`` 或 TTL 过期自动从集合剔除。
      - ``_role_all_index_key``：全量索引，TTL 很长（``_ROLE_ALL_INDEX_TTL``）。
        节点启动时 SADD 自身，节点下线后仍保留在集合中，直到 GlobalParamsMetaManager
        清理完其残留副本后显式 SREM。
    """
    return f"{_ROLE_ALL_INDEX_PREFIX}:{role_name}"


def _role_meta_from_redis(data: dict, role_name: str) -> RoleMeta:
    ip   = data.get("ip", "")
    port = int(data.get("port", 0))
    return RoleMeta(
        name=data.get("name", role_name),
        ip=ip,
        port=port,
        instance_id=data.get("instance_id") or f"{ip}:{port}",
        dp_size=int(data.get("dp_size", 1)),
        node_world_size=int(data.get("node_world_size", 1)),
        node_rank=int(data.get("node_rank", 0)),
        status=data.get("status", "healthy"),
        ipc_path=data.get("ipc_path") or None,
        heartbeat_ts=float(data["heartbeat_ts"]) if data.get("heartbeat_ts") else None,
        # 兼容升级前的注册记录：旧 hash 没有 boot_id 字段。
        boot_id=data.get("boot_id", ""),
    )


def _role_replicas_hash(role_name: str, role_replicas: Dict[str, RoleMeta]) -> str:
    """Version the routable identity of every replica.

    A process may restart on the same TCP address with a new boot id and IPC
    socket.  Both are routing state, even when the replica count and dp size
    remain unchanged.
    """
    parts: List[str] = []
    for instance_id in sorted(role_replicas.keys()):
        meta = role_replicas[instance_id]
        parts.append(
            f"{instance_id}:dp{meta.dp_size}:boot={meta.boot_id}:ipc={meta.ipc_path}"
        )
    return ";".join(parts)


# ---------------------------------------------------------------------------
# Redis key for the ip:port → mm_port/mm_ipc_path mapping
# key: omni:mm_map:{ip}:{port}  (Hash)
# fields: mm_port, mm_ipc_path
# TTL: same as role key (renewed every heartbeat)
# ---------------------------------------------------------------------------
_MM_MAP_PREFIX = "omni:mm_map"


def _mm_map_key(ip: str, port: int) -> str:
    """Redis Hash key that maps a role's (ip, port) → mm_port / mm_ipc_path."""
    return f"{_MM_MAP_PREFIX}:{ip}:{port}"


# ---------------------------------------------------------------------------
# Lua: atomically write role fields, maintain index, update mm_map
# KEYS[1] = role hash key,  KEYS[2] = alive index key,  KEYS[3] = mm_map key,
# KEYS[4] = all-index key (long-TTL set of every instance that ever registered).
#          Pass empty string "" to opt out (non-memory_manager roles).
# ARGV[1]  = ip
# ARGV[2]  = port
# ARGV[3]  = timestamp (float string)
# ARGV[4]  = name
# ARGV[5]  = instance_id (ip:port)
# ARGV[6]  = dp_size
# ARGV[7]  = node_world_size
# ARGV[8]  = node_rank
# ARGV[9]  = status
# ARGV[10] = ipc_path      (empty string "" means absent)
# ARGV[11] = TTL (seconds)
# ARGV[12] = index TTL (seconds)
# ARGV[13] = mm_port       (empty string "" means absent)
# ARGV[14] = mm_ipc_path   (empty string "" means absent)
# ARGV[15] = all-index TTL (seconds, typically very large)
# ARGV[16] = register_all_index toggle ("1" to SADD/EXPIRE KEYS[4], else skip)
# ARGV[17] = boot_id       (empty string means a legacy/unknown process incarnation)
# ---------------------------------------------------------------------------
_LUA_HEARTBEAT = """
local key           = KEYS[1]
local index_key     = KEYS[2]
local mm_key        = KEYS[3]
local all_index_key = KEYS[4]
local ts            = tonumber(ARGV[3])
local ttl           = tonumber(ARGV[11])
local idx_ttl       = tonumber(ARGV[12])
local all_idx_ttl   = tonumber(ARGV[15])

-- Write all fields
redis.call('HSET', key,
    'ip',             ARGV[1],
    'port',           ARGV[2],
    'heartbeat_ts',   ARGV[3],
    'name',           ARGV[4],
    'instance_id',    ARGV[5],
    'dp_size',        ARGV[6],
    'node_world_size', ARGV[7],
    'node_rank',      ARGV[8],
    'status',         ARGV[9]
)
-- boot_id belongs to the process incarnation, not the reusable ip:port instance.
-- Keep an empty value absent so upgraded readers can distinguish legacy records.
if ARGV[17] ~= '' then
    redis.call('HSET', key, 'boot_id', ARGV[17])
else
    redis.call('HDEL', key, 'boot_id')
end
-- ipc_path: only write when non-empty, delete when empty
if ARGV[10] ~= '' then
    redis.call('HSET', key, 'ipc_path', ARGV[10])
else
    redis.call('HDEL', key, 'ipc_path')
end
redis.call('EXPIRE', key, ttl)
redis.call('SADD', index_key, key)
redis.call('EXPIRE', index_key, idx_ttl)

-- all-index：存储曾经注册过的所有实例（ip:port）。
-- 不受心跳 TTL 约束，节点下线后仍保留，直到 GlobalParamsMetaManager 清理
-- 完残留副本后显式 SREM。EXPIRE 仅作兜底，防止遗留 key 永久占用 Redis。
-- 仅当调用方显式启用（ARGV[16] == '1'）时才写（如 memory_manager），
-- 其他 role 不参与，避免无用 key 污染 Redis。
if ARGV[16] == '1' then
    redis.call('SADD', all_index_key, ARGV[5])
    redis.call('EXPIRE', all_index_key, all_idx_ttl)
end

-- mm_map: write mm_port / mm_ipc_path; only set non-empty values
if ARGV[13] ~= '' then
    redis.call('HSET', mm_key, 'mm_port', ARGV[13])
else
    redis.call('HDEL', mm_key, 'mm_port')
end
if ARGV[14] ~= '' then
    redis.call('HSET', mm_key, 'mm_ipc_path', ARGV[14])
else
    redis.call('HDEL', mm_key, 'mm_ipc_path')
end
if ARGV[13] ~= '' or ARGV[14] ~= '' then
    redis.call('EXPIRE', mm_key, ttl)
end
return 1
"""


class ServiceRegistry:
    """
    服务发现与注册中心客户端 — 直连 Redis，无需 DiscoveryManager HTTP 代理。

    构造参数
    --------
    redis_host / redis_port / redis_db / redis_password:
        Redis 连接参数，替代原来的 discovery_url。
    role_name, ip, port, dp_size:
        本节点身份信息；instance_id = ip:port，多机独立启动全局唯一。
        dp_size=0 表示本节点仅参与分布式计算，不向服务发现注册。
    ipc_path:
        本节点 IPC socket 路径（同机高性能通道），写入 RoleMeta。
    heartbeat_interval:
        心跳间隔（秒）。Role key 的 TTL = heartbeat_interval * 8，
        确保即使偶发延迟也不会误过期。
    query_interval:
        本地 all_roles 缓存刷新间隔（秒）。-1 表示不启用缓存刷新线程，
        每次 get_role_meta 直接从 Redis 读。
    """

    def __init__(
        self,
        role_name: str,
        ip: str,
        port: int,
        dp_size: int,
        node_world_size: int = 1,
        node_rank: int = 0,
        redis_host: str = "127.0.0.1",
        redis_port: int = 6379,
        redis_db: int = 0,
        redis_password: Optional[str] = None,
        heartbeat_interval: float = 0.02,
        query_interval: float = -1,
        ipc_path: Optional[str] = None,
        memory_manager_port: Optional[int] = None,
        memory_manager_ipc_path: Optional[str] = None,
        register_all_index: bool = False,
        boot_id: str = "",
    ):
        self.role_name = role_name
        self.ip = ip
        self.port = port
        self.instance_id = f"{ip}:{port}"
        self.boot_id = boot_id
        self.dp_size = dp_size
        self.node_world_size = node_world_size
        self.node_rank = node_rank
        self.heartbeat_interval = heartbeat_interval
        self.query_interval = query_interval
        self._ipc_path: Optional[str] = ipc_path
        self._mm_port: Optional[int] = memory_manager_port
        self._mm_ipc_path: Optional[str] = memory_manager_ipc_path
        # 仅 memory_manager 需要 all-index（用于 GlobalParamsMetaManager 做
        # dead=all-alive 清理）。其他 role 不参与，避免多余 key 污染 Redis。
        self._register_all_index: bool = register_all_index

        # TTL for the Redis role key: allow up to 8 missed heartbeats, but never
        # below a hard floor.  心跳线程会被 GIL 阻塞型同步操作（如
        # alloc_global_params_by_page_ids，实测可达 ~2.7s）饿死，TTL 太短会让 key
        # 在阻塞期间过期 → GM 误判节点下线 → 破坏性清理在飞副本。floor 默认 8s，
        # 可经 OMNI_ROLE_KEY_TTL_FLOOR 调整。
        _role_key_ttl_floor = max(int(os.environ.get("OMNI_ROLE_KEY_TTL_FLOOR", "8")), 2)
        self._role_key_ttl = max(int(heartbeat_interval * 8), _role_key_ttl_floor)

        # Timeout for is_healthy(): keep it consistent with the Redis TTL
        # grace period.  GPU/Python critical sections can starve even the
        # dedicated heartbeat thread; filtering and SREM-ing a still-TTL-alive
        # role much earlier made routes disappear transiently under C=32.
        # Half the TTL preserves the historical 4× formula for normal
        # intervals while respecting an explicitly raised TTL floor.
        self._healthy_timeout: float = max(
            heartbeat_interval * 4,
            self._role_key_ttl / 2,
            float(os.environ.get("OMNI_ROLE_HEALTHY_TIMEOUT_FLOOR", "0.5")),
            0.5,
        )

        # ------------------------------------------------------------------
        # Redis client（和 MetaManager 共享连接池）
        # ------------------------------------------------------------------
        # C=32 request routing shares this pool with registry/cache refresh
        # work. A pool of exactly 32 races the just-finished warmup/background
        # operations and can reject otherwise valid measured requests.
        _redis_max_connections = max(
            int(os.environ.get("OMNI_ROLE_REDIS_MAX_CONNECTIONS", "64")), 4
        )
        self._pool = redis.ConnectionPool(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
            decode_responses=True,
            max_connections=_redis_max_connections,
        )
        self._redis: redis.Redis = redis.Redis(connection_pool=self._pool)
        logger.info(
            "[ServiceRegistry] Redis pool max_connections=%d",
            _redis_max_connections,
        )

        # Dedicated Redis client for the heartbeat thread with a tight socket
        # timeout so that a slow/broken Redis connection never blocks the
        # heartbeat loop indefinitely.  We use a separate client (not the
        # shared pool) so a timed-out socket doesn't affect other callers.
        _hb_socket_timeout = max(heartbeat_interval * 3, 1.0)
        self._hb_redis: redis.Redis = redis.Redis(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
            decode_responses=True,
            socket_timeout=_hb_socket_timeout,
            socket_connect_timeout=_hb_socket_timeout,
        )

        # Register Lua scripts — both on main client and heartbeat-dedicated client
        self._script_heartbeat = self._redis.register_script(_LUA_HEARTBEAT)
        self._script_heartbeat_hb = self._hb_redis.register_script(_LUA_HEARTBEAT)

        logger.info(
            f"[ServiceRegistry] Initialized for {role_name} "
            f"at {ip}:{port}, dp_size={dp_size}, "
            f"node_rank={node_rank}/{node_world_size}, ipc_path={self._ipc_path}, "
            f"mm_port={self._mm_port}, mm_ipc_path={self._mm_ipc_path}, "
            f"redis={redis_host}:{redis_port}/{redis_db}"
        )

        # ------------------------------------------------------------------
        # 本节点的 RoleMeta（用于心跳写入）
        # ------------------------------------------------------------------
        self.cur_role_meta: RoleMeta = RoleMeta(
            name=self.role_name,
            ip=self.ip,
            port=self.port,
            instance_id=self.instance_id,
            dp_size=self.dp_size,
            node_world_size=self.node_world_size,
            node_rank=self.node_rank,
            ipc_path=self._ipc_path,
            boot_id=self.boot_id,
        )

        # ------------------------------------------------------------------
        # 本地 all_roles 缓存（可选，query_interval > 0 时启用）
        # ------------------------------------------------------------------
        self.role_meta_cache: Dict[str, Dict[str, RoleMeta]] = {}
        self.cache_lock = threading.RLock()

        # ------------------------------------------------------------------
        # 本地 Load Balance 策略状态（每个 role+interface+strategy 一个实例）
        # ------------------------------------------------------------------
        self._lb_lock = threading.RLock()
        self._lb_strategies: Dict[
            str, Dict[str, Dict[LoadBalance, BalanceStrategy]]
        ] = {}
        # (role_name, lb_interface_key) → topology hash string,
        # 按 (role, interface) 细化粒度：同一 role 下不同 interface
        # 的 strategy 对象相互独立，必须各自持有 hash 才能正确触发
        # 每个 strategy 的 update_role。否则 role_name 级的 hash 一旦被
        # 任何 interface 写新值，其他 interface 的比较就会错误地跳过更新。
        self._lb_replicas_hash: Dict[Tuple[str, str, LoadBalance], str] = {}

        # 上一次 _refresh_role_cache 打印的拓扑签名，仅在变化时输出 DEBUG 日志，
        # 避免高频 query_interval (如 0.1s) 下刷屏。
        self._last_cache_log_sig: Optional[Tuple[int, int]] = None

        # 线程控制
        self._running = False
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._query_thread: Optional[threading.Thread] = None
        # Event used to wake the heartbeat / query loop early on stop()
        self._hb_stop_event = threading.Event()
        self._query_stop_event = threading.Event()


    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        """启动心跳和（可选）缓存刷新线程。"""
        if self._running:
            logger.warning("[ServiceRegistry] Already running")
            return
        self._running = True
        # Reset stop events so re-start works correctly after stop()
        self._hb_stop_event.clear()
        self._query_stop_event.clear()

        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
            name=f"ServiceRegistry-HB-{self.role_name}",
        )
        self._heartbeat_thread.start()

        if self.query_interval > 0:
            self._query_thread = threading.Thread(
                target=self._query_loop,
                daemon=True,
                name=f"ServiceRegistry-Query-{self.role_name}",
            )
            self._query_thread.start()

        logger.info(f"[ServiceRegistry] Started for {self.role_name} [{self.instance_id}]")

    def stop(self):
        """停止所有后台线程，释放 MetaManager（如果由自己创建）。"""
        if not self._running:
            return
        self._running = False
        # Wake the heartbeat / query sleep immediately so threads exit fast
        self._hb_stop_event.set()
        self._query_stop_event.set()
        if self._heartbeat_thread:
            self._heartbeat_thread.join(timeout=2)
        if self._query_thread:
            self._query_thread.join(timeout=2)
        # Stop all KeyedLoadBalanceStrategy cleanup threads
        with self._lb_lock:
            for role_name, interfaces in self._lb_strategies.items():
                for interface, strategies in interfaces.items():
                    for lb_type, strategy_obj in strategies.items():
                        if isinstance(strategy_obj, KeyedLoadBalanceStrategy):
                            strategy_obj.stop()
        logger.info(f"[ServiceRegistry] Stopped for {self.role_name} [{self.instance_id}]")

    # ------------------------------------------------------------------
    # 心跳：直接写 Redis，更新所有字段 + TTL
    # ------------------------------------------------------------------

    def _heartbeat_loop(self):
        while self._running:
            try:
                self._heartbeat()
            except Exception as e:
                logger.error(f"[ServiceRegistry] Error in heartbeat loop: {e}")
            # Use Event.wait() instead of time.sleep() so stop() can wake us
            # immediately without waiting for the full interval.
            self._hb_stop_event.wait(timeout=self.heartbeat_interval)
            self._hb_stop_event.clear()

    def _heartbeat(self):
        """刷新本节点的 Redis role key（含 TTL）。

        Uses a Lua script to atomically write all role fields (ip, port,
        heartbeat_ts, ipc_path, ...) + EXPIRE on the role key + SADD/EXPIRE
        on the index key.

        The call goes through ``self._hb_redis`` which carries a tight
        socket_timeout, so a slow Redis never blocks this thread longer than
        ~3× the heartbeat interval.
        """
        try:
            time_now = time.time()
            dp_size = self.cur_role_meta.dp_size
            status  = self.cur_role_meta.status

            key = _role_key(self.role_name, self.ip, self.port)
            index_key = _role_index_key(self.role_name)
            all_index_key = _role_all_index_key(self.role_name)

            mm_map_key = _mm_map_key(self.ip, self.port)

            self._script_heartbeat_hb(
                keys=[key, index_key, mm_map_key, all_index_key],
                args=[
                    self.ip,                         # ARGV[1]
                    str(self.port),                  # ARGV[2]
                    str(time_now),                   # ARGV[3]
                    self.role_name,                  # ARGV[4]
                    self.instance_id,                # ARGV[5]
                    str(dp_size),                    # ARGV[6]
                    str(self.node_world_size),       # ARGV[7]
                    str(self.node_rank),             # ARGV[8]
                    status,                          # ARGV[9]
                    self._ipc_path or "",            # ARGV[10]
                    str(self._role_key_ttl),         # ARGV[11]
                    str(self._role_key_ttl * 2),     # ARGV[12]
                    str(self._mm_port) if self._mm_port else "",   # ARGV[13]
                    self._mm_ipc_path or "",         # ARGV[14]
                    str(_ROLE_ALL_INDEX_TTL),        # ARGV[15]
                    "1" if self._register_all_index else "0",      # ARGV[16]
                    self.boot_id,                    # ARGV[17]
                ],
            )
            # Keep the local snapshot's heartbeat_ts in sync
            self.cur_role_meta.heartbeat_ts = time_now
        except Exception as e:
            logger.error(f"[ServiceRegistry] Failed to send heartbeat: {e}")

    # ------------------------------------------------------------------
    # 可选缓存刷新：定期把所有 role 快照到本地，供 get_role_meta 快速读取
    # ------------------------------------------------------------------

    def _query_loop(self):
        while self._running:
            try:
                self._refresh_role_cache()
            except Exception as e:
                logger.error(f"[ServiceRegistry] Error in query loop: {e}")
            # Use Event.wait() instead of time.sleep() so stop() can wake us
            # immediately without waiting for the full interval.
            self._query_stop_event.wait(timeout=self.query_interval)
            self._query_stop_event.clear()

    def _refresh_role_cache(self):
        """从 Redis 全量扫描所有存活 role，更新本地缓存。

        Unhealthy replicas are filtered out by ``_load_all_roles_from_redis``
        (which calls ``_load_role_from_redis`` with ``filter_unhealthy=True``),
        so the cache always reflects the current live topology.
        """
        roles = self._load_all_roles_from_redis()
        with self.cache_lock:
            self.role_meta_cache = roles
        # 仅在拓扑发生变化时打印，避免 query_interval=0.1s 时每秒 10 条 DEBUG
        sig = (sum(len(v) for v in roles.values()), len(roles))
        if sig != self._last_cache_log_sig:
            logger.debug(
                f"[ServiceRegistry] Cache refreshed: "
                f"{sig[0]} replicas across {sig[1]} roles"
            )
            self._last_cache_log_sig = sig

    # ------------------------------------------------------------------
    # Redis role 读取工具
    # ------------------------------------------------------------------

    def _load_role_from_redis(
        self,
        role_name: str,
        filter_unhealthy: bool = True,
    ) -> Dict[str, RoleMeta]:
        """从 Redis 读取指定 role 的所有存活实例（以 ip:port 为 key）。

        Parameters
        ----------
        filter_unhealthy:
            When *True* (default), replicas whose heartbeat timestamp is stale
            (older than ``self._healthy_timeout`` seconds) are excluded from
            the result and their stale key is removed from the index set.
            This ensures callers always see an up-to-date view even when Redis
            TTL expiry lags behind the actual failure.
        """
        roles: Dict[str, RoleMeta] = {}
        index_key = _role_index_key(role_name)
        role_keys = self._redis.smembers(index_key)
        stale_keys: List[str] = []
        time_now = time.time()
        for rkey in role_keys:
            data = self._redis.hgetall(rkey)
            if not data:
                stale_keys.append(rkey)
                continue
            meta = _role_meta_from_redis(data, role_name)
            instance_id = meta.instance_id
            if filter_unhealthy and not meta.is_healthy(time_now, self._healthy_timeout):
                stale_keys.append(rkey)
                logger.debug(
                    f"[ServiceRegistry] Filtered stale instance "
                    f"{role_name}[{instance_id}] (heartbeat too old)"
                )
                continue
            roles[instance_id] = meta
        if stale_keys:
            self._redis.srem(index_key, *stale_keys)
        return roles

    def _load_all_roles_from_redis(
        self, *, filter_unhealthy: bool = True,
    ) -> Dict[str, Dict[str, RoleMeta]]:
        """从 Redis 扫描所有存活 role。"""
        roles: Dict[str, Dict[str, RoleMeta]] = {}
        cursor = 0
        index_pattern = f"{_ROLE_INDEX_PREFIX}:*"
        while True:
            cursor, index_keys = self._redis.scan(cursor, match=index_pattern, count=200)
            for index_key in index_keys:
                role_name = index_key[len(_ROLE_INDEX_PREFIX) + 1:]
                replicas = self._load_role_from_redis(
                    role_name, filter_unhealthy=filter_unhealthy,
                )
                if replicas:
                    roles[role_name] = replicas
            if cursor == 0:
                break
        return roles

    # ------------------------------------------------------------------
    # 服务发现 API（对外接口，和原来保持一致）
    # ------------------------------------------------------------------

    def get_role_meta(self, role_name: str, instance_id: Optional[str] = None) -> Optional[RoleMeta]:
        """获取指定 role 实例的 RoleMeta。

        instance_id: "ip:port" 字符串；为 None 时返回第一个存活实例（单实例场景）。
        """
        instances = self.get_roles_by_name(role_name)
        if not instances:
            return None
        if instance_id is not None:
            return instances.get(instance_id)
        # 未指定 instance_id：返回第一个（保持对单实例场景的向后兼容）
        return next(iter(instances.values()))

    def get_role_address(self, role_name: str, instance_id: Optional[str] = None) -> Optional[str]:
        meta = self.get_role_meta(role_name, instance_id)
        if meta:
            return f"{meta.ip}:{meta.port}"
        return None

    def get_all_roles(self) -> Dict[str, Dict[str, RoleMeta]]:
        """返回所有 role 的实例元信息（直接从 Redis 读取，或返回本地缓存）。

        当 query_interval > 0 时返回本地缓存副本（由后台线程定期刷新），
        否则直接从 Redis 全量扫描。
        """
        if self.query_interval > 0:
            with self.cache_lock:
                return dict(self.role_meta_cache)
        return self._load_all_roles_from_redis()

    def get_all_ttl_alive_roles(self) -> Dict[str, Dict[str, RoleMeta]]:
        """Return roles whose Redis registration key has not expired.

        Control-plane fan-out uses the registration TTL instead of the much
        tighter heartbeat freshness window, so a short GIL/CUDA stall does not
        make a live compute role disappear from an administrative operation.
        """
        return self._load_all_roles_from_redis(filter_unhealthy=False)

    def get_roles_by_name(self, role_name: str) -> Dict[str, RoleMeta]:
        """返回指定 role 的所有存活实例，key 为 'ip:port'。"""
        if self.query_interval > 0:
            with self.cache_lock:
                cached = self.role_meta_cache.get(role_name)
            if cached is not None:
                return dict(cached)
            # A populated cache can still be older than a role which joined
            # immediately afterwards.  Treat a per-role miss as a cache miss,
            # not proof that the role does not exist.  The one narrow Redis
            # lookup is outside the normal cache-hit path; a discovered role
            # is installed immediately so subsequent routing remains local.
            replicas = self._load_role_from_redis(role_name)
            if replicas:
                with self.cache_lock:
                    self.role_meta_cache[role_name] = dict(replicas)
            return replicas
        return self._load_role_from_redis(role_name)

    def get_roles_addresses(self, role_name: str) -> Dict[str, str]:
        """返回 {instance_id: 'ip:port'} 字典。"""
        instances = self.get_roles_by_name(role_name)
        return {
            instance_id: f"{meta.ip}:{meta.port}"
            for instance_id, meta in instances.items()
        }

    # ------------------------------------------------------------------
    # Request-scoped cancellation discovery
    # ------------------------------------------------------------------

    def register_cancel_graph_call(
        self, session_id: str, gc_id: str, ttl: int = 86400,
    ) -> None:
        """Publish one active graph-call ID and clear its stale tombstone.

        The graph marker is written before any cancellable interface starts.
        Interface endpoints share the same hash and may be added by other
        role processes as the request reaches them.
        """

        graph_key = _cancel_gc_key(session_id, gc_id)
        value = json.dumps(
            {"session_id": session_id, "gc_id": gc_id},
            separators=(",", ":"),
        )
        pipe = self._redis.pipeline(transaction=True)
        pipe.delete(_cancel_mark_key(session_id, gc_id))
        pipe.hset(graph_key, _CANCEL_GRAPH_FIELD, value)
        pipe.expire(graph_key, max(1, int(ttl)))
        pipe.sadd(_cancel_session_key(session_id), gc_id)
        pipe.expire(_cancel_session_key(session_id), max(1, int(ttl)))
        pipe.execute()

    def get_cancel_graph_calls(
        self, session_id: str, gc_id: Optional[str] = None,
    ) -> List[str]:
        """Return active GC IDs and prune stale members from the session index."""

        session_key = _cancel_session_key(session_id)
        gc_ids = (
            [str(gc_id)]
            if gc_id is not None
            else sorted(str(item) for item in self._redis.smembers(session_key))
        )
        if not gc_ids:
            return []
        pipe = self._redis.pipeline(transaction=False)
        for gc_id in gc_ids:
            pipe.hexists(_cancel_gc_key(session_id, gc_id), _CANCEL_GRAPH_FIELD)
        active: List[str] = []
        stale: List[str] = []
        for gc_id, exists in zip(gc_ids, pipe.execute()):
            (active if exists else stale).append(gc_id)
        if stale:
            self._redis.srem(session_key, *stale)
        return active

    def register_cancel_interface(
        self,
        session_id: str,
        gc_id: str,
        interface: str,
        route_path: str,
        ttl: int = 86400,
    ) -> bool:
        """Publish an active interface endpoint and return the cancel fence."""

        field = f"{self.instance_id}|{interface}"
        value = json.dumps(
            {
                "session_id": session_id,
                "gc_id": gc_id,
                "role": self.role_name,
                "ip": self.ip,
                "port": self.port,
                "ipc_path": self._ipc_path,
                "interface": interface,
                "route_path": route_path,
            },
            separators=(",", ":"),
        )
        graph_key = _cancel_gc_key(session_id, gc_id)
        pipe = self._redis.pipeline(transaction=True)
        pipe.hset(graph_key, field, value)
        pipe.expire(graph_key, max(1, int(ttl)))
        pipe.get(_cancel_mark_key(session_id, gc_id))
        results = pipe.execute()
        return bool(results[-1])

    def mark_cancelled_graph_calls(
        self, session_id: str, gc_ids: List[str], ttl: int = 300,
    ) -> None:
        """Install short-lived fences before taking the endpoint snapshot."""

        if not gc_ids:
            return
        pipe = self._redis.pipeline(transaction=True)
        for gc_id in gc_ids:
            pipe.set(
                _cancel_mark_key(session_id, gc_id),
                "1",
                ex=max(1, int(ttl)),
            )
        pipe.execute()

    def mark_cancelled_graph_call(
        self, session_id: str, gc_id: str, ttl: int = 300,
    ) -> None:
        self.mark_cancelled_graph_calls(session_id, [gc_id], ttl=ttl)

    def is_cancelled_graph_call(self, session_id: str, gc_id: str) -> bool:
        return bool(self._redis.get(_cancel_mark_key(session_id, gc_id)))

    def get_cancel_interfaces(
        self, session_id: str, gc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Read the endpoint snapshot for active graph calls in one session."""

        gc_ids = (
            [str(gc_id)]
            if gc_id is not None
            else self.get_cancel_graph_calls(session_id)
        )
        if not gc_ids:
            return []
        pipe = self._redis.pipeline(transaction=False)
        for gc_id in gc_ids:
            pipe.hgetall(_cancel_gc_key(session_id, gc_id))
        endpoints: List[Dict[str, Any]] = []
        for entries in pipe.execute():
            for field, raw in entries.items():
                if field == _CANCEL_GRAPH_FIELD:
                    continue
                try:
                    endpoint = json.loads(raw)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if (
                    isinstance(endpoint, dict)
                    and endpoint.get("session_id") == session_id
                ):
                    endpoints.append(endpoint)
        return endpoints

    def remove_cancel_graph_call(self, session_id: str, gc_id: str) -> None:
        """Remove active metadata; the short-lived tombstone expires by TTL."""

        session_key = _cancel_session_key(session_id)
        pipe = self._redis.pipeline(transaction=True)
        pipe.delete(_cancel_gc_key(session_id, gc_id))
        pipe.srem(session_key, gc_id)
        pipe.execute()

    def get_memory_manager_addresses(self, role_name: str = "memory_manager") -> List[Tuple[str, int]]:
        """查询所有存活的 memory manager 实例，返回 [(ip, port), ...] 列表。

        Args:
            role_name: memory manager 在服务发现中注册的 role 名称，默认 "memory_manager"。

        Returns:
            存活实例的 ``(ip, port)`` 元组列表；若无存活实例则返回空列表。
        """
        instances = self.get_roles_by_name(role_name)
        return [(meta.ip, meta.port) for meta in instances.values()]

    def get_all_active_memory_manager_addresses(self) -> List[Tuple[str, int]]:
        """返回所有命名空间中存活的 MemoryManager 地址。

        token-path control flow 的每个 resource group 都有独立的命名 MM role（例如
        ``memory_manager_decode_group_0_node0``），因此不能只查询当前 role
        名称。启动期 provider 清理用此实时 Redis 视图保留同机其它活 MM。
        """
        roles = self._load_all_roles_from_redis()
        addresses = set()
        for role_name, instances in roles.items():
            if role_name == "memory_manager" or role_name.startswith("memory_manager_"):
                addresses.update((meta.ip, meta.port) for meta in instances.values())
        return sorted(addresses)

    def get_all_memory_manager_addresses(self, role_name: str = "memory_manager") -> List[Tuple[str, int]]:
        """查询 all-index 中所有曾经注册过的 memory manager 实例地址。

        与 :meth:`get_memory_manager_addresses` 的区别：
          - 前者返回心跳仍在线的实例（alive 索引）。
          - 本方法返回 ``_ROLE_ALL_INDEX_PREFIX`` 集合中记录的全部实例，
            包含已下线但尚未被清理的历史实例。

        通常与 alive 集合作差（``all - alive``）得到死节点列表，供
        GlobalParamsMetaManager 做残留副本清理。

        Args:
            role_name: memory manager 在服务发现中注册的 role 名称。

        Returns:
            ``(ip, port)`` 元组列表；解析失败的成员会被跳过。
        """
        all_index_key = _role_all_index_key(role_name)
        try:
            members = self._redis.smembers(all_index_key)
        except Exception as e:
            logger.error(
                f"[ServiceRegistry] get_all_memory_manager_addresses failed: {e}"
            )
            return []
        result: List[Tuple[str, int]] = []
        for m in members:
            try:
                ip, port_str = m.rsplit(":", 1)
                result.append((ip, int(port_str)))
            except ValueError:
                logger.warning(
                    f"[ServiceRegistry] 无法解析 all-index 成员: '{m}'"
                )
        return result

    def remove_all_memory_manager_address(
        self,
        ip: str,
        port: int,
        role_name: str = "memory_manager",
    ) -> bool:
        """将指定 (ip, port) 从 all-index 中移除（清理完残留副本后调用）。

        Returns:
            True 表示成功从集合中移除该成员；False 表示成员不存在或移除失败。
        """
        all_index_key = _role_all_index_key(role_name)
        instance_id = f"{ip}:{port}"
        try:
            removed = self._redis.srem(all_index_key, instance_id)
            return int(removed) > 0
        except Exception as e:
            logger.error(
                f"[ServiceRegistry] remove_all_memory_manager_address "
                f"{instance_id} failed: {e}"
            )
            return False

    def batch_get_mm_info(
        self,
        ip_port_list: List[Tuple[str, int]],
    ) -> Dict[Tuple[str, int], Tuple[Optional[int], Optional[str]]]:
        """批量查询多个 Role 节点对应的 MemoryManager 地址信息。

        每个 Role 节点在心跳时会将自己绑定的 MemoryManager 的 mm_port 和
        mm_ipc_path 写入 Redis（key: omni:mm_map:{ip}:{port}），本接口
        通过 pipeline 一次性批量读取，返回映射表。

        Args:
            ip_port_list: Role 节点地址列表，格式 [(ip, port), ...]。

        Returns:
            Dict[(ip, port) → (mm_port, mm_ipc_path)]。
            若某节点的映射不存在，对应值为 (None, None)。
        """
        if not ip_port_list:
            return {}
        try:
            pipe = self._redis.pipeline(transaction=False)
            for ip, port in ip_port_list:
                pipe.hgetall(_mm_map_key(ip, port))
            results = pipe.execute()
        except Exception as e:
            logger.error(f"[ServiceRegistry] batch_get_mm_info failed: {e}")
            return {addr: (None, None) for addr in ip_port_list}

        mapping: Dict[Tuple[str, int], Tuple[Optional[int], Optional[str]]] = {}
        for (ip, port), data in zip(ip_port_list, results):
            if data:
                mm_port_str = data.get("mm_port")
                mm_ipc = data.get("mm_ipc_path") or None
                mm_port_val = int(mm_port_str) if mm_port_str else None
            else:
                mm_port_val, mm_ipc = None, None
            mapping[(ip, port)] = (mm_port_val, mm_ipc)
        return mapping

    # ------------------------------------------------------------------
    # Load Balance（本地计算，策略状态保存在本进程内存中）
    # ------------------------------------------------------------------

    def get_route_path(
        self,
        session_id: str,
        role_interface_strategy_and_count_map: Dict[str, Dict[str, Tuple[LoadBalance, int]]],
        session_role_level_only: bool = True,
        request_meta: Optional[Dict[str, Any]] = None,
        *,
        request_key: Optional[RequestKey] = None,
    ) -> Dict[str, Dict[str, List[Tuple[str, int, int, Optional[str]]]]]:
        """Return the legacy four-tuple route representation."""
        return self._get_route_path(
            session_id,
            role_interface_strategy_and_count_map,
            session_role_level_only,
            request_meta,
            request_key=request_key,
            structured=False,
            fresh=False,
        )

    def get_route_candidates(
        self,
        session_id: str,
        role_interface_strategy_and_count_map: Dict[str, Dict[str, Tuple[LoadBalance, int]]],
        session_role_level_only: bool = True,
        request_meta: Optional[Dict[str, Any]] = None,
        *,
        request_key: Optional[RequestKey] = None,
        fresh: bool = True,
    ) -> Dict[str, Dict[str, List[RoleRouteCandidate]]]:
        """Return selected routes with their exact registered incarnation.

        Token-path routing uses a fresh snapshot by default so a process
        restart at the same address cannot pin a new request to a cached boot.
        Load balancing still sees every healthy replica in that snapshot.
        """
        return self._get_route_path(
            session_id,
            role_interface_strategy_and_count_map,
            session_role_level_only,
            request_meta,
            request_key=request_key,
            structured=True,
            fresh=fresh,
        )

    def _get_route_path(
        self,
        session_id: str,
        role_interface_strategy_and_count_map: Dict[str, Dict[str, Tuple[LoadBalance, int]]],
        session_role_level_only: bool,
        request_meta: Optional[Dict[str, Any]],
        *,
        request_key: Optional[RequestKey],
        structured: bool,
        fresh: bool,
    ) -> Dict[str, Dict[str, List[Any]]]:
        """
        本地 Load Balance：优先读取后台维护的 role 缓存，在本地运行 LB 算法。

        默认返回值格式::

            {
              role_name: {
                interface: [(ip, port, dp_room, ipc_path), ...]
              }
            }

        其中 ``ipc_path`` 直接来自目标副本注册的 ``RoleMeta.ipc_path``，调用方
        无需再单独调用 ``get_role_extra_info`` 查询。

        LB 策略对象（RoundRobin 游标、Session 亲和表）保存在本实例内存中。
        KeyedLoadBalance / SessionLoadBalance 的亲和状态存储在 Redis，支持多进程共享。

        Parameters
        ----------
        session_id:
            会话标识符。当策略的 ``route_key`` 解析不到值时作为亲和 key 回退。
        role_interface_strategy_and_count_map:
            路由请求映射，格式为 {role_name: {interface: (strategy, count)}}。
        session_role_level_only:
            仅对按 key 亲和的策略（KeyedLoadBalance 及子类）生效。
            当为 True（默认）时，亲和状态仅按 role_name 层级维护，
            不区分 interface——即同一 role 下的不同 interface 共享同一套
            路由表，请求可以跨 interface 打到同一个 role 实例上。
            当为 False 时，每个 (role_name, interface) 独立维护各自的
            亲和状态，不同 interface 之间相互隔离。
        request_meta:
            请求 meta，即 ``RequestMeta.to_dict()`` 全量结构（含顶层
            ``session_id`` / ``gc_id`` 与嵌套 ``meta`` / ``user_meta``）。
            KeyedLoadBalance 据其 ``route_key`` 点分路径从此提取亲和 key
            （如 ``"req.session_id"`` → 顶层；``"req.meta.user_id"`` →
            ``request_meta["meta"]["user_id"]``）。为 None 或取不到时回退 session_id。
        """
        if request_key is not None:
            if not isinstance(request_key, RequestKey):
                raise TypeError("request_key must be RequestKey")
            if session_id and str(session_id) != request_key.session_id:
                raise ValueError("session_id does not match request_key")
            session_id = request_key.session_id
            request_meta = dict(request_meta or {})
            request_meta.setdefault("session_id", request_key.session_id)
            request_meta.setdefault("gc_id", request_key.gc_id)

        if not role_interface_strategy_and_count_map:
            return {}

        ret_dict: Dict[str, Dict[str, List[tuple]]] = {}

        for role_name, interface_v in role_interface_strategy_and_count_map.items():
            # 优先使用后台刷新的本地拓扑快照，避免每个请求同步访问 Redis。
            # query_interval <= 0 时 get_roles_by_name 仍会直接读取 Redis，保持原语义。
            role_replicas: Dict[str, RoleMeta] = (
                self._load_role_from_redis(role_name)
                if fresh else self.get_roles_by_name(role_name)
            )
            if not role_replicas:
                logger.warning(
                    f"[ServiceRegistry.get_route_path] role '{role_name}' "
                    f"not registered yet, skipping"
                )
                continue

            role_replicas = {
                k: v for k, v in role_replicas.items() if v.dp_size > 0
            }
            if not role_replicas:
                logger.warning(
                    f"[ServiceRegistry.get_route_path] role '{role_name}' "
                    f"has no serving replicas (all dp_size=0), skipping"
                )
                continue

            cur_hash = _role_replicas_hash(role_name, role_replicas)
            ret_dict[role_name] = {}
            balance_jobs = []

            # 全局锁只保护策略注册表和拓扑更新。balance() 对 Keyed 策略会访问
            # Redis，绝不能在这里执行，否则并发请求会在首 token 前被完全串行化。
            with self._lb_lock:
                if role_name not in self._lb_strategies:
                    self._lb_strategies[role_name] = {}

                for interface, v in interface_v.items():
                    strategy = v[0]
                    count = v[1]
                    if isinstance(strategy, KeyedLoadBalance) and session_role_level_only:
                        lb_interface_key = ""
                    else:
                        lb_interface_key = interface

                    if lb_interface_key not in self._lb_strategies[role_name]:
                        self._lb_strategies[role_name][lb_interface_key] = {}
                    # 不同 Keyed 配置（例如 route_key 不同）拥有独立策略对象，
                    # 必须分别记录拓扑版本，避免先更新的策略掩盖其他策略的更新。
                    hash_key = (role_name, lb_interface_key, strategy)

                    if strategy not in self._lb_strategies[role_name][lb_interface_key]:
                        strategy_obj = self._make_strategy(
                            strategy, role_replicas,
                            role_name=role_name,
                            interface=lb_interface_key,
                            redis_client=self._redis,
                        )
                        self._lb_strategies[role_name][lb_interface_key][strategy] = strategy_obj
                        self._lb_replicas_hash[hash_key] = cur_hash
                    else:
                        strategy_obj = self._lb_strategies[role_name][lb_interface_key][strategy]
                        prev_hash = self._lb_replicas_hash.get(hash_key, "")
                        if cur_hash != prev_hash:
                            logger.debug(
                                f"[ServiceRegistry] role '{role_name}' interface "
                                f"'{lb_interface_key}' topology changed, updating LB "
                                f"strategy (prev={prev_hash!r}, cur={cur_hash!r})"
                            )
                            strategy_obj.update_role(role_replicas)
                            self._lb_replicas_hash[hash_key] = cur_hash

                    if isinstance(strategy, KeyedLoadBalance):
                        route_value = _resolve_route_key(
                            strategy.route_key, request_meta, session_id
                        )
                    else:
                        route_value = session_id
                    balance_jobs.append(
                        (interface, strategy, lb_interface_key, strategy_obj, route_value, count)
                    )

            # 同一 role 下的 Keyed 接口默认共享 role 级亲和策略。一次路由请求中
            # 只 balance 一次并将结果分发给各 node，避免同一 session 重复 Redis 往返。
            keyed_results = {}
            for interface, strategy, lb_interface_key, strategy_obj, route_value, count in balance_jobs:
                cache_key = (lb_interface_key, strategy, str(route_value), count)
                if isinstance(strategy, KeyedLoadBalance) and cache_key in keyed_results:
                    result = keyed_results[cache_key]
                else:
                    result = strategy_obj.balance(route_value, count)
                    if isinstance(strategy, KeyedLoadBalance):
                        keyed_results[cache_key] = result
                selected = list(result) if result is not None else []
                if structured:
                    replicas_by_address = {
                        (meta.ip, meta.port): meta
                        for meta in role_replicas.values()
                    }
                    candidates = []
                    for ip, port, dp_idx, ipc_path in selected:
                        meta = replicas_by_address.get((ip, port))
                        if meta is None:
                            raise RuntimeError(
                                f"load balancer selected unknown replica "
                                f"{role_name}@{ip}:{port}"
                            )
                        candidates.append(RoleRouteCandidate(
                            role=role_name,
                            instance_id=meta.instance_id,
                            boot_id=meta.boot_id,
                            ip=ip,
                            port=int(port),
                            dp_idx=int(dp_idx),
                            ipc_path=ipc_path,
                        ))
                    selected = candidates
                ret_dict[role_name][interface] = selected

        return ret_dict

    @staticmethod
    def _make_strategy(
        strategy: LoadBalance,
        role_replicas: Dict[str, RoleMeta],
        role_name: str = "",
        interface: str = "",
        redis_client: Optional[Any] = None,
    ) -> BalanceStrategy:
        """按 ``LoadBalance`` 实例类型分派对应的 BalanceStrategy 实例。

        分派规则（按 isinstance）：
          - ``BroadcastLoadBalance``   → BroadcastLoadBalanceStrategy（策略）
          - ``KeyedLoadBalance``（含 Session 特例）→ KeyedLoadBalanceStrategy
          - 其余（RoundRobin 等）      → RoundRobinLoadBalanceStrategy

        Parameters
        ----------
        strategy:
            ``graph_define.LoadBalance`` 派生实例。
        role_replicas:
            副本列表，key 为 instance_id（ip:port），value 为 RoleMeta。
        role_name:
            角色名称，用于 KeyedLoadBalanceStrategy 的 Redis key 前缀。
        interface:
            接口名称，用于 KeyedLoadBalanceStrategy 的 Redis key 前缀。
        redis_client:
            Redis 客户端实例，所有策略均需要（RoundRobin/Broadcast 不使用，
            但统一传入保持接口一致性）。

        Raises
        ------
        ValueError:
            redis_client 为 None。
        """
        if redis_client is None:
            raise ValueError(
                "All LB strategies require a Redis client; "
                "pass redis_client to _make_strategy"
            )
        if not isinstance(strategy, LoadBalance):
            raise ValueError(f"Unknown load balance strategy: {strategy!r}")
        if isinstance(strategy, BroadcastLoadBalance):
            return BroadcastLoadBalanceStrategy(role_replicas, redis_client)
        if isinstance(strategy, KeyedLoadBalance):
            return KeyedLoadBalanceStrategy(
                role_replicas,
                role_name=role_name,
                interface=interface,
                redis_client=redis_client,
            )
        return RoundRobinLoadBalanceStrategy(role_replicas, redis_client)

    # ------------------------------------------------------------------
    # 通用 key-value 操作（直接读写 Redis）
    # ------------------------------------------------------------------
    # key 完全由调用方传入，ServiceRegistry 不关心业务语义。
    # ------------------------------------------------------------------

    def set_kv(self, key: str, value: str, ttl: int) -> bool:
        """向 Redis 写入一条 key-value，带 TTL（秒）。

        Args:
            key:   完整的 Redis key，由调用方自行构造（含命名空间前缀）。
            value: 要写入的字符串值。
            ttl:   过期时间（秒），必须 > 0。

        Returns:
            True 表示写入成功，False 表示发生异常。
        """
        try:
            self._redis.set(key, value, ex=ttl)
            logger.debug(f"[ServiceRegistry] set_kv key={key} value={value} ttl={ttl}")
            return True
        except Exception as e:
            logger.error(f"[ServiceRegistry] set_kv failed key={key}: {e}")
            return False

    def get_kv(self, key: str) -> Optional[str]:
        """从 Redis 读取单个 key 的值。

        Returns:
            字符串值，或 None（key 不存在 / 已过期）。
        """
        try:
            return self._redis.get(key)
        except Exception as e:
            logger.error(f"[ServiceRegistry] get_kv failed key={key}: {e}")
            return None

    def batch_get_kv(self, keys: List[str]) -> Dict[str, Optional[str]]:
        """批量读取多个 key 的值（使用 pipeline 减少往返次数）。

        Args:
            keys: 完整 Redis key 列表。

        Returns:
            {key: value_or_None} 字典，key 顺序与输入一致。
        """
        if not keys:
            return {}
        try:
            pipe = self._redis.pipeline(transaction=False)
            for k in keys:
                pipe.get(k)
            values = pipe.execute()
            return {k: v for k, v in zip(keys, values)}
        except Exception as e:
            logger.error(f"[ServiceRegistry] batch_get_kv failed: {e}")
            return {k: None for k in keys}

    def delete_kv(self, key: str) -> bool:
        """删除 Redis 中的某个 key。

        Returns:
            True 表示操作执行，False 表示发生异常。
        """
        try:
            self._redis.delete(key)
            logger.debug(f"[ServiceRegistry] delete_kv key={key}")
            return True
        except Exception as e:
            logger.error(f"[ServiceRegistry] delete_kv failed key={key}: {e}")
            return False

    def batch_delete_kv(self, keys: List[str]) -> Dict[str, bool]:
        """批量删除多个 key（使用单次 DEL 命令，减少网络往返）。

        Redis DEL 原生支持一次传入多个 key，因此直接调用 ``self._redis.delete(*keys)``
        而无需 pipeline，效率最优。

        Args:
            keys: 要删除的完整 Redis key 列表。空列表时立即返回 ``{}``。

        Returns:
            ``{key: True}`` 字典，所有 key 均映射为 ``True`` 表示 DEL
            命令已发出；发生异常时所有 key 映射为 ``False``。

            .. note::
                Redis DEL 不区分 key 是否存在，统一返回已删除的数量，
                因此无法逐 key 区分「存在并删除」与「不存在」——两种情况
                均记录为 ``True``（操作已执行）。
        """
        if not keys:
            return {}
        try:
            self._redis.delete(*keys)
            logger.debug(f"[ServiceRegistry] batch_delete_kv keys={keys}")
            return {k: True for k in keys}
        except Exception as e:
            logger.error(f"[ServiceRegistry] batch_delete_kv failed: {e}")
            return {k: False for k in keys}

    def scan_kv_by_prefix(self, prefix: str, count: int = 200) -> List[str]:
        """扫描所有匹配指定前缀的 Redis key（SCAN 迭代，不阻塞服务器）。

        使用 Redis SCAN 命令逐批迭代，避免 KEYS 命令的全表阻塞问题。
        仅返回 key 列表，不读取 value；若需要同时获取 value 请使用
        :meth:`get_kv_by_prefix`。

        Args:
            prefix: key 前缀，会自动追加 ``*`` 构成 glob 模式（如 ``omni:kv:``
                    → 匹配 ``omni:kv:*``）。
            count:  SCAN 每批提示数量（hint，实际返回数量由 Redis 决定），
                    默认 200；对大量 key 可适当调大以减少往返次数。

        Returns:
            匹配的 key 字符串列表；无匹配时返回 []；发生异常时返回 []。
        """
        pattern = f"{prefix}*"
        matched: List[str] = []
        try:
            cursor = 0
            while True:
                cursor, keys = self._redis.scan(cursor, match=pattern, count=count)
                matched.extend(keys)
                if cursor == 0:
                    break
            logger.debug(
                f"[ServiceRegistry] scan_kv_by_prefix prefix={prefix!r} "
                f"found={len(matched)} keys"
            )
            return matched
        except Exception as e:
            logger.error(f"[ServiceRegistry] scan_kv_by_prefix failed prefix={prefix!r}: {e}")
            return []

    def get_kv_by_prefix(
        self,
        prefix: str,
        count: int = 200,
    ) -> Dict[str, Optional[str]]:
        """获取所有满足指定前缀的 key 及其对应 value（SCAN + pipeline GET）。

        先通过 :meth:`scan_kv_by_prefix` 迭代出所有匹配 key，再用
        pipeline 批量 GET，减少网络往返。

        **注意**：SCAN 与 GET 之间存在极小的时间窗口，少数 key 可能在此期间
        过期，此时对应 value 为 ``None``。

        Args:
            prefix: key 前缀（同 :meth:`scan_kv_by_prefix`）。
            count:  SCAN 每批提示数量，默认 200。

        Returns:
            ``{key: value_or_None}`` 字典；无匹配 key 时返回 ``{}``；
            SCAN 或 GET 发生异常时返回 ``{}``。
        """
        keys = self.scan_kv_by_prefix(prefix, count=count)
        if not keys:
            return {}
        try:
            pipe = self._redis.pipeline(transaction=False)
            for k in keys:
                pipe.get(k)
            values = pipe.execute()
            result = {k: v for k, v in zip(keys, values)}
            logger.debug(
                f"[ServiceRegistry] get_kv_by_prefix prefix={prefix!r} "
                f"fetched={len(result)} keys"
            )
            return result
        except Exception as e:
            logger.error(f"[ServiceRegistry] get_kv_by_prefix failed prefix={prefix!r}: {e}")
            return {}

    # ------------------------------------------------------------------
    # 序列维度 key-value 操作（底层使用 Redis List）
    # ------------------------------------------------------------------
    # 与标量 KV 操作共用相同的 key 命名规范；调用方负责区分 key 类型，
    # 不可对同一个 key 混用标量操作（GET/SET）和序列操作（RPUSH/LRANGE）。
    # 元素编码：int/float 通过 _encode_elem/_decode_elem 压缩后存储，
    # str 原样写入（向后兼容）。
    # ------------------------------------------------------------------

    def list_append(self, key: str, value: _ListElemType, ttl: int) -> bool:
        """向 Redis List 的尾部追加一个元素，并（重新）设置 TTL。

        底层使用 RPUSH + EXPIRE，通过 pipeline 保持原子性（非严格事务，
        但对并发追加场景已足够）。

        int/float 元素通过 zigzag-varint/struct + base85 压缩编码后存储，
        str 原样存储。

        Args:
            key:   完整的 Redis key，由调用方自行构造。
            value: 要追加的元素，支持 str / int / float。
            ttl:   过期时间（秒），必须 > 0。每次追加都会刷新整个 List 的 TTL。

        Returns:
            True 表示写入成功，False 表示发生异常。
        """
        try:
            pipe = self._redis.pipeline(transaction=False)
            pipe.rpush(key, _encode_elem(value))
            pipe.expire(key, ttl)
            pipe.execute()
            logger.debug(f"[ServiceRegistry] list_append key={key} value={value} ttl={ttl}")
            return True
        except Exception as e:
            logger.error(f"[ServiceRegistry] list_append failed key={key}: {e}")
            return False

    def list_set(self, key: str, values: List[_ListElemType], ttl: int) -> bool:
        """覆盖写入整个 Redis List（先删除旧值，再批量 RPUSH），并设置 TTL。

        使用 pipeline 将 DEL + RPUSH + EXPIRE 一起发送，减少网络往返。
        注意：pipeline 非严格事务（transaction=False），极端并发下存在
        短暂的空 List 窗口，业务侧如有强一致性需求请自行加锁。

        int/float 元素通过 zigzag-varint/struct + base85 压缩编码后存储，
        str 原样存储。

        Args:
            key:    完整的 Redis key，由调用方自行构造。
            values: 要写入的元素列表，支持 str / int / float 混合；
                    允许为空列表（会删除已有的 key）。
            ttl:    过期时间（秒），必须 > 0。

        Returns:
            True 表示写入成功，False 表示发生异常。
        """
        try:
            pipe = self._redis.pipeline(transaction=False)
            pipe.delete(key)
            if values:
                pipe.rpush(key, *[_encode_elem(v) for v in values])
                pipe.expire(key, ttl)
            pipe.execute()
            logger.debug(f"[ServiceRegistry] list_set key={key} len={len(values)} ttl={ttl}")
            return True
        except Exception as e:
            logger.error(f"[ServiceRegistry] list_set failed key={key}: {e}")
            return False

    def list_get(
        self,
        key: str,
        start: int = 0,
        end: int = -1,
        value_type: Type[_ListElemType] = str,  # type: ignore[assignment]
    ) -> Optional[List[_ListElemType]]:
        """从 Redis List 中读取 [start, end] 范围内的元素（LRANGE）。

        索引语义与 Redis LRANGE 完全一致：
        - 下标从 0 开始，负数表示从尾部倒数（-1 为最后一个元素）。
        - start=0, end=-1 表示获取全部元素。
        - 若 start > end（经 Redis 计算后），返回空列表。
        - 若 key 不存在，返回空列表。

        Args:
            key:        完整的 Redis key，由调用方自行构造。
            start:      起始下标（含），默认 0。
            end:        结束下标（含），默认 -1（即最后一个元素），传入 -1 即全量获取。
            value_type: 目标元素类型，默认 str（原样返回编码字符串）；
                        传入 int 或 float 时，自动解码还原为原始类型。

        Returns:
            元素列表（类型由 value_type 决定）；key 不存在时为 []；发生异常时为 None。
        """
        try:
            raw: List[str] = self._redis.lrange(key, start, end)  # type: ignore[assignment]
            result = [_decode_elem(s, value_type) for s in raw]
            logger.debug(
                f"[ServiceRegistry] list_get key={key} "
                f"start={start} end={end} got={len(result)} items type={value_type.__name__}"
            )
            return result
        except Exception as e:
            logger.error(f"[ServiceRegistry] list_get failed key={key}: {e}")
            return None

    def list_len(self, key: str) -> Optional[int]:
        """返回 Redis List 的元素个数（LLEN）。

        Args:
            key: 完整的 Redis key，由调用方自行构造。

        Returns:
            元素个数（int）；key 不存在时为 0；发生异常时为 None。
        """
        try:
            length = self._redis.llen(key)
            logger.debug(f"[ServiceRegistry] list_len key={key} len={length}")
            return length  # type: ignore[return-value]
        except Exception as e:
            logger.error(f"[ServiceRegistry] list_len failed key={key}: {e}")
            return None

    def batch_list_get(
        self,
        keys: List[str],
        start: int = 0,
        end: int = -1,
        value_type: Type[_ListElemType] = str,  # type: ignore[assignment]
    ) -> Dict[str, Optional[List[_ListElemType]]]:
        """批量获取多个 Redis List 的 [start, end] 范围元素（pipeline LRANGE）。

        Args:
            keys:       完整的 Redis key 列表。
            start:      起始下标（含），默认 0。
            end:        结束下标（含），默认 -1（全量）。
            value_type: 目标元素类型，默认 str；传入 int / float 时自动解码还原。

        Returns:
            {key: list_or_None} 字典，key 顺序与输入一致。
            - list 为空列表表示 key 不存在；
            - None 表示本次 pipeline 整体出现异常。
        """
        if not keys:
            return {}
        try:
            pipe = self._redis.pipeline(transaction=False)
            for k in keys:
                pipe.lrange(k, start, end)
            raw_values: List[List[str]] = pipe.execute()
            return {
                k: [_decode_elem(s, value_type) for s in v]
                for k, v in zip(keys, raw_values)
            }
        except Exception as e:
            logger.error(f"[ServiceRegistry] batch_list_get failed: {e}")
            return {k: None for k in keys}
