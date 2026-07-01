"""
负载均衡策略模块
================

策略概览
--------
RoundRobinLoadBalanceStrategy
    纯本地轮询。按 (ip, port, dp_size) 排序后依次分发到每个 dp slot，
    无需 Redis 共享，适合对一致性要求不高的均匀分发场景。

BroadcastLoadBalanceStrategy
    广播策略，无状态。每次 balance 调用返回所有存活副本，适合需要
    同时发送到全部节点的场景（如参数广播、预热）。

SessionLoadBalanceStrategy（继承自 RoundRobinLoadBalanceStrategy）
    Session 亲和策略，Redis 分布式后端。同一 session_id 的请求始终
    路由到同一个 (ip, port, dp_idx) slot，支持多进程/多节点共享同一
    套 session 路由表，保证全局一致的 session affinity。

Redis 数据结构
--------------
session record（Hash，带 TTL）
    key : omni:lb:sess:{role_name}:{interface}:{session_id}
    fields: dest_ip, dest_port, dest_dp_idx
    TTL : session_ttl 秒，每次访问刷新（滑动过期）

session count（String，整数）
    key : omni:lb:sess_cnt:{role_name}:{interface}:{ip}:{port}:{dp_idx}
    TTL : 无。通过拓扑变更时的 _rebuild_counts 保证最终一致性

原子性保证
----------
- balance（新分配）：Lua 脚本原子选出最小计数槽（_LUA_GET_MIN_COUNT），
  再用 MULTI/EXEC pipeline 写 session Hash + INCR count，两步之间的
  极短窗口不会导致路由错误，仅在极端并发下产生 ±1 的短暂误差，
  会在下次 _rebuild_counts 后自动修正。
- release_session：_LUA_RELEASE_BY_SESSION_KEY 单次 Lua 调用原子地
  DEL session + DECR count，无需调用方提前读取 dest 字段。
- update_role（拓扑变更）：先清理指向已失效节点的 session key，
  再通过 _rebuild_counts 全量重建所有 count key，保证计数准确。

返回值格式
----------
balance() 统一返回 List[Tuple[str, int, int, Optional[str]]]：
    [(ip, port, dp_idx, ipc_path), ...]
dp_idx 对于 BroadcastLoadBalanceStrategy 固定为 -1（表示不区分 dp slot）。
"""
from typing import Dict, List, Optional, Any, Tuple
import threading
import time

import redis as _redis

from omni_flow.control_flow.discovery.utils import RoleMeta
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Redis key helpers
# ---------------------------------------------------------------------------
_SESS_PREFIX     = "omni:lb:sess"
_SESS_CNT_PREFIX = "omni:lb:sess_cnt"


def _sess_key(role_name: str, interface: str, session_id: str) -> str:
    return f"{_SESS_PREFIX}:{role_name}:{interface}:{session_id}"


def _sess_cnt_key(role_name: str, interface: str, ip: str, port: int, dp_idx: int) -> str:
    return f"{_SESS_CNT_PREFIX}:{role_name}:{interface}:{ip}:{port}:{dp_idx}"


def _sess_scan_pattern(role_name: str, interface: str) -> str:
    return f"{_SESS_PREFIX}:{role_name}:{interface}:*"


def _cnt_scan_pattern(role_name: str, interface: str) -> str:
    return f"{_SESS_CNT_PREFIX}:{role_name}:{interface}:*"


# ---------------------------------------------------------------------------
# Lua scripts for SessionLoadBalanceStrategy
# ---------------------------------------------------------------------------

# Atomically find the slot with the minimum session count.
# KEYS[1..N] = count keys for all valid (ip, port, dp_idx) slots
# ARGV[1..N] = canonical label string for each slot ("ip:port:dp_idx"),
#              used for deterministic tie-breaking when counts are equal.
# Returns the 1-based index of the chosen slot.
#
# Two-step approach:
#   Step 1 (Lua): return index of min-count slot — atomic, no race on selection.
#   Step 2 (Python pipeline, MULTI/EXEC): HSET session + EXPIRE + INCR count.
# The tiny window between step 1 and step 2 is benign: worst case a slot gets
# one extra session temporarily, corrected by the next _rebuild_counts call.
_LUA_GET_MIN_COUNT = """
local min_idx = 1
local min_val = tonumber(redis.call('GET', KEYS[1]) or '0')
for i = 2, #KEYS do
    local v = tonumber(redis.call('GET', KEYS[i]) or '0')
    if v < min_val or (v == min_val and ARGV[i] < ARGV[min_idx]) then
        min_val = v
        min_idx = i
    end
end
return min_idx
"""

# Atomically release a session given both session key and count key.
# KEYS[1] = session key,  KEYS[2] = count key
# Returns 1 if the session was released, 0 if the session key was already gone.
_LUA_RELEASE_SESSION = """
local data = redis.call('HMGET', KEYS[1], 'dest_ip', 'dest_port', 'dest_dp_idx')
if data[1] == false then
    return 0
end
redis.call('DEL', KEYS[1])
local cur = tonumber(redis.call('GET', KEYS[2]) or '0')
if cur > 0 then
    redis.call('DECR', KEYS[2])
end
return 1
"""

# Atomically release a session using the session key only.
# The count key is derived on the fly from the session's dest fields.
# KEYS[1] = session key
# ARGV[1] = count key prefix  ("omni:lb:sess_cnt:{role}:{iface}:")
# Returns 1 if released, 0 if the session key was already gone.
_LUA_RELEASE_BY_SESSION_KEY = """
local data = redis.call('HMGET', KEYS[1], 'dest_ip', 'dest_port', 'dest_dp_idx')
if data[1] == false then
    return 0
end
redis.call('DEL', KEYS[1])
local cnt_key = ARGV[1] .. data[1] .. ':' .. data[2] .. ':' .. data[3]
local cur = tonumber(redis.call('GET', cnt_key) or '0')
if cur > 0 then
    redis.call('DECR', cnt_key)
end
return 1
"""


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BalanceStrategy:
    """所有负载均衡策略的抽象基类。"""

    def __init__(self, role: Dict[str, RoleMeta], redis_client: "_redis.Redis"):
        self._redis = redis_client
        self.lock = threading.RLock()

    def update_role(self, role: Dict[str, RoleMeta]):
        """拓扑变更时更新副本列表，子类必须实现。"""
        raise NotImplementedError()

    def balance(self, session_id: Any, count: int) -> Optional[List[Tuple[str, int, int, Optional[str]]]]:
        """执行负载均衡，返回路由结果列表，或 None 表示无可用副本。"""
        raise NotImplementedError()


# ---------------------------------------------------------------------------
# RoundRobin — pure local state, no Redis needed
# ---------------------------------------------------------------------------

class RoundRobinLoadBalanceStrategy(BalanceStrategy):
    """
    本地轮询负载均衡策略。

    按 (ip, port) 副本顺序依次分配 dp slot：先遍历同一副本的所有 dp_idx
    （0 到 dp_size-1），再切换到下一个副本。无需 Redis，状态仅在本进程内存中。

    last_access_info: (replica_idx, (ip, port, dp_size, ipc_path), dp_idx)
        记录上次分配的位置，balance() 从此处继续向后轮询。
    """

    def __init__(self, role: Dict[str, RoleMeta], redis_client: "_redis.Redis"):
        super().__init__(role, redis_client)
        self.ip_port_map: Dict[Tuple[str, int], Tuple[int, int, Optional[str]]] = {}
        self.ip_port_list: List[Tuple[str, int, int, Optional[str]]] = []
        self.last_access_info: Optional[Tuple[int, Tuple[str, int, int, Optional[str]], int]] = None
        self.update_role(role)

    def update_role(self, role: Dict[str, RoleMeta]):
        """更新副本列表，保留游标位置（若当前副本仍存活）。

        - dp_size <= 0 的副本（非服务节点）跳过，不参与轮询。
        - 若当前游标指向的副本已下线，游标重置到列表首位。
        - 若新列表为空，游标置 None（balance 返回 None）。
        """
        new_ip_port_list: List[Tuple[str, int, int, Optional[str]]] = []
        for role_meta in role.values():
            if role_meta.dp_size <= 0:
                continue
            new_ip_port_list.append(
                (role_meta.ip, role_meta.port, role_meta.dp_size, role_meta.ipc_path)
            )
        # 按 (ip, port, dp_size) 排序，保证轮询顺序确定性
        new_ip_port_list.sort(key=lambda x: (x[0], x[1], x[2]))

        # 构建 (ip, port) → (dp_size, list_idx, ipc_path) 的查找表
        new_ip_port_map: Dict[Tuple[str, int], Tuple[int, int, Optional[str]]] = {}
        for idx, (ip, port, dp_size, ipc_path) in enumerate(new_ip_port_list):
            new_ip_port_map[(ip, port)] = (dp_size, idx, ipc_path)

        with self.lock:
            if self.last_access_info is None:
                # 首次初始化：游标指向列表首位（dp_idx=0）
                if new_ip_port_list:
                    self.last_access_info = (0, new_ip_port_list[0], 0)
            else:
                cur_ip, cur_port, _, _ = self.last_access_info[1]
                if (cur_ip, cur_port) not in new_ip_port_map:
                    # 当前副本已下线，重置游标
                    if new_ip_port_list:
                        self.last_access_info = (0, new_ip_port_list[0], 0)
                    else:
                        self.last_access_info = None
                else:
                    # 当前副本仍存活：保留 dp_idx 进度，但必须用新列表刷新 idx 与
                    # 副本元组（dp_size/ipc_path 可能变化、排序位置可能因增删副本而
                    # 改变）。否则 balance() 会读到旧 dp_size（越界路由到已不存在的
                    # dp slot）或旧 idx（重排后指向别的副本，轮询分布错乱）。
                    new_dp_size, new_idx, new_ipc = new_ip_port_map[(cur_ip, cur_port)]
                    cur_dp_idx = self.last_access_info[2]
                    # dp_idx 不能超过新 dp_size（缩容时夹到末尾，等价于本副本已用完，
                    # 下次 balance 自然切换到下一副本）。
                    if cur_dp_idx > new_dp_size:
                        cur_dp_idx = new_dp_size
                    self.last_access_info = (
                        new_idx,
                        (cur_ip, cur_port, new_dp_size, new_ipc),
                        cur_dp_idx,
                    )
            self.ip_port_map = new_ip_port_map
            self.ip_port_list = new_ip_port_list

    def balance(
        self, session_id: Any, count: int
    ) -> Optional[List[Tuple[str, int, int, Optional[str]]]]:
        """轮询分配 count 个 slot，返回 [(ip, port, dp_idx, ipc_path), ...]。

        Returns None 表示当前无可用副本（ip_port_list 为空）。
        """
        ret_list: List[Tuple[str, int, int, Optional[str]]] = []
        with self.lock:
            if self.last_access_info is None:
                return None
            while count > 0:
                idx, (ip, port, dp_size, ipc_path), dp_idx = self.last_access_info
                if dp_idx >= dp_size:
                    # 当前副本的所有 dp slot 已用完，切换到下一个副本
                    idx = (idx + 1) % len(self.ip_port_list)
                    self.last_access_info = (idx, self.ip_port_list[idx], 0)
                    continue
                self.last_access_info = (idx, (ip, port, dp_size, ipc_path), dp_idx + 1)
                ret_list.append((ip, port, dp_idx, ipc_path))
                count -= 1
        return ret_list


# ---------------------------------------------------------------------------
# KeyedLoadBalanceStrategy — Redis-backed
# ---------------------------------------------------------------------------

class KeyedLoadBalanceStrategy(RoundRobinLoadBalanceStrategy):
    """
    Session 亲和负载均衡策略 — Redis 分布式后端。

    同一 session_id 的请求始终路由到同一个 (ip, port, dp_idx) slot（快速路径）。
    session 首次出现或其绑定节点下线时，选择当前负载最轻的 slot（慢速路径）。
    session 超过 session_ttl 秒未访问后由 Redis TTL 自动清理。

    初始化顺序说明
    --------------
    role_name / interface 等属性必须在 super().__init__() 之前设置，因为
    super().__init__() → RoundRobinLoadBalanceStrategy.__init__() → update_role()，
    而 SessionLoadBalanceStrategy.update_role() 需要这些属性。
    """

    def __init__(
        self,
        role: Dict[str, RoleMeta],
        role_name: str,
        interface: str,
        redis_client: "_redis.Redis",
        session_ttl: float = 300.0,
    ):
        # 必须先设置子类属性，再调用 super().__init__()
        self.role_name = role_name
        self.interface = interface
        self.session_ttl = session_ttl
        self._session_ttl_s: int = max(int(session_ttl), 1)

        # valid_slots: 当前所有可用的 (ip, port, dp_idx, ipc_path) 四元组列表
        self._valid_slots: List[Tuple[str, int, int, Optional[str]]] = []
        # valid_slot_set: (ip, port, dp_idx) 三元组集合，用于 O(1) 成员检查
        self._valid_slot_set: set = set()

        # super().__init__() 内部会调用 self.update_role(role)（SessionLoadBalanceStrategy 的覆盖版本）
        super().__init__(role, redis_client)

        # 注册 Lua 脚本（需要 self._redis 已由 super().__init__() 设置）
        self._script_get_min = self._redis.register_script(_LUA_GET_MIN_COUNT)
        self._script_release = self._redis.register_script(_LUA_RELEASE_SESSION)
        self._script_release_by_key = self._redis.register_script(_LUA_RELEASE_BY_SESSION_KEY)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _slot_label(self, ip: str, port: int, dp_idx: int) -> str:
        """Lua 内 tie-breaking 用的 canonical 字符串，格式 'ip:port:dp_idx'。"""
        return f"{ip}:{port}:{dp_idx}"

    def _rebuild_counts(self):
        """从存活 session key 重新统计并写入所有 count key。

        在 update_role 之后调用，确保计数与实际 session 数量一致。
        采用 pipeline 批量写入，减少 Redis 往返次数。
        注意：此方法在 self.lock 外部执行，避免持锁时阻塞在 Redis 调用上。
        """
        pattern = _sess_scan_pattern(self.role_name, self.interface)
        # 扫描所有存活 session，统计每个 slot 的实际 session 数
        tally: Dict[Tuple[str, int, int], int] = {}
        cursor = 0
        while True:
            cursor, keys = self._redis.scan(cursor, match=pattern, count=200)
            for skey in keys:
                data = self._redis.hmget(skey, "dest_ip", "dest_port", "dest_dp_idx")
                if data[0] is None:
                    continue
                slot = (data[0], int(data[1]), int(data[2]))
                tally[slot] = tally.get(slot, 0) + 1
            if cursor == 0:
                break

        # 用 pipeline 批量写入 count key（一个 RTT）
        pipe = self._redis.pipeline(transaction=False)
        for ip, port, dp_idx, _ipc in self._valid_slots:
            slot_key = (ip, port, dp_idx)
            cnt_key = _sess_cnt_key(self.role_name, self.interface, ip, port, dp_idx)
            pipe.set(cnt_key, tally.get(slot_key, 0))
        pipe.execute()

    # ------------------------------------------------------------------
    # update_role: 拓扑变更
    # ------------------------------------------------------------------

    def update_role(self, role: Dict[str, RoleMeta]):
        """拓扑变更时同步更新本地 slot 列表，清理失效 session，重建计数。

        步骤：
        1. 调用父类 update_role，重建 ip_port_map / ip_port_list。
        2. 根据 ip_port_map 重新计算 _valid_slots / _valid_slot_set。
        3. 扫描 Redis 中的 session key，删除指向已下线节点的 session。
        4. 重建 count key（_rebuild_counts），或在无 slot 时清空所有 count key。
        """
        # 1. 父类更新本地副本列表
        super().update_role(role)

        # 2. 重建 valid slots
        valid_slots: List[Tuple[str, int, int, Optional[str]]] = []
        with self.lock:
            for (ip, port), (dp_size, _, ipc_path) in self.ip_port_map.items():
                for dp_idx in range(dp_size):
                    valid_slots.append((ip, port, dp_idx, ipc_path))
        self._valid_slots = valid_slots
        self._valid_slot_set = {(ip, port, dp_idx) for ip, port, dp_idx, _ in valid_slots}

        # 3. 清理指向已下线节点的 session key
        pattern = _sess_scan_pattern(self.role_name, self.interface)
        cursor = 0
        while True:
            cursor, keys = self._redis.scan(cursor, match=pattern, count=200)
            for skey in keys:
                data = self._redis.hmget(skey, "dest_ip", "dest_port", "dest_dp_idx")
                if data[0] is None:
                    continue
                slot = (data[0], int(data[1]), int(data[2]))
                if slot not in self._valid_slot_set:
                    self._redis.delete(skey)
            if cursor == 0:
                break

        # 4. 重建计数
        if valid_slots:
            self._rebuild_counts()
        else:
            # 无可用 slot：清空所有 count key
            cnt_pattern = _cnt_scan_pattern(self.role_name, self.interface)
            cursor = 0
            while True:
                cursor, keys = self._redis.scan(cursor, match=cnt_pattern, count=200)
                if keys:
                    self._redis.delete(*keys)
                if cursor == 0:
                    break

    # ------------------------------------------------------------------
    # balance: 路由一个 session
    # ------------------------------------------------------------------

    def balance(
        self, session_id: Any, count: int
    ) -> Optional[List[Tuple[str, int, int, Optional[str]]]]:
        """为 session_id 路由到一个 slot，仅支持 count=1。

        快速路径（session 已存在且目标节点仍存活）：
            刷新 TTL，返回已绑定的 slot。
        慢速路径（新 session 或目标节点已下线）：
            Lua 选出最小负载 slot，pipeline 写 session Hash + INCR count。

        Returns:
            [(ip, port, dp_idx, ipc_path)] 或 None（无可用 slot）。
        """
        assert count == 1, "SessionLoadBalanceStrategy only supports count==1"

        skey = _sess_key(self.role_name, self.interface, str(session_id))

        # --- 快速路径：session 已存在 ---
        data = self._redis.hmget(skey, "dest_ip", "dest_port", "dest_dp_idx")
        if data[0] is not None:
            slot_key = (data[0], int(data[1]), int(data[2]))
            if slot_key in self._valid_slot_set:
                # 刷新 TTL（滑动过期）
                self._redis.expire(skey, self._session_ttl_s)
                # 从 _valid_slots 查找完整四元组（含 ipc_path）
                full_slot = next(
                    (s for s in self._valid_slots if s[:3] == slot_key),
                    slot_key + (None,),
                )
                return [full_slot]
            else:
                # 目标节点已下线，驱逐并重新分配
                cnt_key = _sess_cnt_key(
                    self.role_name, self.interface,
                    slot_key[0], slot_key[1], slot_key[2],
                )
                self._script_release(keys=[skey, cnt_key])
                logger.warning(
                    f"[SessionLB] session {session_id} dest {slot_key} "
                    f"no longer valid, re-assigning"
                )

        # --- 慢速路径：新 session 或被驱逐 ---
        slots = list(self._valid_slots)  # 快照，避免并发修改
        if not slots:
            return None

        cnt_keys = [
            _sess_cnt_key(self.role_name, self.interface, ip, port, dp_idx)
            for ip, port, dp_idx, _ in slots
        ]
        labels = [self._slot_label(ip, port, dp_idx) for ip, port, dp_idx, _ in slots]

        # Lua 原子选出最小负载 slot（1-based 索引）
        min_idx = int(self._script_get_min(keys=cnt_keys, args=labels)) - 1
        chosen = slots[min_idx]       # (ip, port, dp_idx, ipc_path)
        chosen_cnt_key = cnt_keys[min_idx]

        # MULTI/EXEC pipeline：写 session + 刷新 TTL + 累加计数
        pipe = self._redis.pipeline(transaction=True)
        pipe.hset(skey, mapping={
            "dest_ip":     chosen[0],
            "dest_port":   str(chosen[1]),
            "dest_dp_idx": str(chosen[2]),
        })
        pipe.expire(skey, self._session_ttl_s)
        pipe.incr(chosen_cnt_key)
        pipe.execute()

        return [chosen]

    # ------------------------------------------------------------------
    # release_session: session 结束时主动释放
    # ------------------------------------------------------------------

    def release_session(self, session_id: Any):
        """主动释放 session，立即减少对应节点的计数。

        使用 _LUA_RELEASE_BY_SESSION_KEY，单次 Lua 调用完成：
        DEL session key + 推导 count key + DECR count，零额外 RTT。
        """
        skey = _sess_key(self.role_name, self.interface, str(session_id))
        cnt_prefix = f"{_SESS_CNT_PREFIX}:{self.role_name}:{self.interface}:"
        self._script_release_by_key(keys=[skey], args=[cnt_prefix])

    # ------------------------------------------------------------------
    # stop
    # ------------------------------------------------------------------

    def stop(self):
        """无需清理：session 过期由 Redis TTL 自动处理，无本地后台线程。"""
        pass


# SessionLoadBalance 即 KeyedLoadBalanceStrategy 在 key=session_id 上的特例。
SessionLoadBalanceStrategy = KeyedLoadBalanceStrategy


# ---------------------------------------------------------------------------
# BroadcastLoadBalanceStrategy — pure local state, no Redis needed
# ---------------------------------------------------------------------------

class BroadcastLoadBalanceStrategy(BalanceStrategy):
    """
    广播负载均衡策略，无状态。

    balance() 始终返回所有存活副本（dp_size > 0），dp_idx 固定为 -1，
    表示不区分具体 dp slot。适合需要同时发送到全部节点的场景。
    """

    def __init__(self, role: Dict[str, RoleMeta], redis_client: "_redis.Redis"):
        super().__init__(role, redis_client)
        self.all_ip_port: List[Tuple[str, int, int, Optional[str]]] = []
        self.update_role(role)

    def update_role(self, role: Dict[str, RoleMeta]):
        """更新副本列表，dp_size <= 0 的副本（非服务节点）不参与广播。"""
        all_ip_port: List[Tuple[str, int, int, Optional[str]]] = []
        for role_meta in role.values():
            if role_meta.dp_size <= 0:
                continue
            all_ip_port.append((role_meta.ip, role_meta.port, -1, role_meta.ipc_path))
        all_ip_port.sort(key=lambda x: (x[0], x[1]))
        with self.lock:
            self.all_ip_port = all_ip_port

    def balance(
        self, session_id: Any, count: int
    ) -> List[Tuple[str, int, int, Optional[str]]]:
        """返回所有存活副本，忽略 session_id 和 count 参数。"""
        with self.lock:
            return list(self.all_ip_port)
