import hashlib
import json
import math
import os
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import redis

from omni_flow.data_flow.global_params_memory_pool.layout_meta import LayoutMeta

from omni_flow.utils import logging

logger = logging.getLogger(__name__)


# ===========================================================================
# Redis Key 构造函数
# ===========================================================================

_PX = "gpmm"  # 全局前缀，短且唯一

# --- Layout ---
def _lids_key(param: str) -> str:
    return f"{_PX}:layout:{param}:ids"

def _ldef_key(param: str, lid: str) -> str:
    return f"{_PX}:layout:{param}:{lid}"

def _lcands_key(param: str) -> str:
    return f"{_PX}:layout:{param}:candidates"

# --- Session ---
def _smeta_key(param: str, sid: str) -> str:
    return f"{_PX}:sess:{param}:{sid}:meta"

def _spages_key(param: str, sid: str) -> str:
    return f"{_PX}:sess:{param}:{sid}:pages"

def _srunning_key(sid: str) -> str:
    # Session 级一把锁（不带 param）：一个 session 引用的所有 global param 的
    # page 共享同一把 running 锁。evict 侧仍通过 per-param psids 反查到 session，
    # 再查这把锁，故 key 只需 session 维度即可覆盖该 session 的全部 param。
    return f"{_PX}:running:{sid}"

def _ssubs_key(param: str, sid: str) -> str:
    return f"{_PX}:sess:{param}:{sid}:subs"

# --- Page 副本 ---
def _cprov_key(param: str, page_id: int, lid: str) -> str:
    """Complete providers set."""
    return f"{_PX}:page:{param}:{page_id}:{lid}:cprov"

def _plids_key(param: str, page_id: int) -> str:
    """已发布 layout_id 的 Set 索引."""
    return f"{_PX}:page:{param}:{page_id}:lids"

def _psids_key(param: str, page_id: int) -> str:
    """持有该 page_id 的 session_id 反向索引 Set."""
    return f"{_PX}:page:{param}:{page_id}:sids"

def _plock_key(param: str, page_id: int, lid: str, ip_port: str) -> str:
    """副本使用锁（get_page_providers 选中后持有，驱逐时不得移除）."""
    return f"{_PX}:page:{param}:{page_id}:{lid}:{ip_port}:lock"

# ===========================================================================
# Lua 脚本（原子操作）
# ===========================================================================

# --- Layout 注册 ---

# 注册 layout / partial layout：HSETNX 写定义字段（幂等），SADD 到 ids Set
# KEYS[1]=ldef(Hash), KEYS[2]=lids(Set)
# ARGV[1]=lid, ARGV[2]=field_count, ARGV[3..]=field_key, field_val, ...
_LUA_LAYOUT_REGISTER = """
local n = tonumber(ARGV[2])
for i = 0, n-1 do
    redis.call('HSETNX', KEYS[1], ARGV[3 + i*2], ARGV[4 + i*2])
end
redis.call('SADD', KEYS[2], ARGV[1])
return 1
"""

# --- Session Running 锁（多 owner Hash 版）---
#
# 数据结构：Hash  gpmm:running:{sid}   （session 级一把锁，不带 param）
#   field = owner_id
#   value = expire_at_ms（Unix 毫秒时间戳，到期后视为已释放）
#
# Redis Hash 本身不支持 per-field TTL，由 Lua 脚本在每次操作时
# 顺带清理已过期的 field（惰性过期）。
# is_running / evict 二次确认：清理过期 field 后 HLEN > 0 即视为「被保护」。
#
# 兜底 TTL：每次写入后对整个 Hash key 设置一个宽松的键级 TTL（= max_owner_ttl + buffer），
# 防止所有 owner 均崩溃后 Hash key 永久残留。

def _now_ms_lua_expr() -> str:
    """Lua 片段：计算当前 Unix 毫秒时间戳，赋值给局部变量 now_ms。"""
    return """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
"""

_LUA_RUNNING_PURGE_EXPIRED = """
-- 清理 KEYS[1](Hash) 中已过期的 owner field，返回清理后 HLEN
""" + _now_ms_lua_expr() + """
local fields = redis.call('HKEYS', KEYS[1])
for _, f in ipairs(fields) do
    local exp = tonumber(redis.call('HGET', KEYS[1], f))
    if exp and now_ms >= exp then
        redis.call('HDEL', KEYS[1], f)
    end
end
return redis.call('HLEN', KEYS[1])
"""

# 获取 / 续期 running 锁
# KEYS[1]=running hash key
# ARGV[1]=owner_id, ARGV[2]=ttl_ms, ARGV[3]=key_ttl_ms（Hash key 兜底 TTL）
# 行为：无论是否已持有，都直接写入（幂等），返回 1
_LUA_RUNNING_ACQUIRE = """
""" + _now_ms_lua_expr() + """
-- 先清理过期 field（保持 Hash 干净，避免误判）
local fields = redis.call('HKEYS', KEYS[1])
for _, f in ipairs(fields) do
    local exp = tonumber(redis.call('HGET', KEYS[1], f))
    if exp and now_ms >= exp then
        redis.call('HDEL', KEYS[1], f)
    end
end
local expire_at = now_ms + tonumber(ARGV[2])
redis.call('HSET', KEYS[1], ARGV[1], tostring(expire_at))
-- 兜底 key TTL（防僵尸）
redis.call('PEXPIRE', KEYS[1], tonumber(ARGV[3]))
return 1
"""

# 续期（renew）：与 acquire 语义相同，保持独立入口便于调用方区分语义
# KEYS[1]=running hash key
# ARGV[1]=owner_id, ARGV[2]=ttl_ms, ARGV[3]=key_ttl_ms
# 返回：1=续期成功（field 存在且未过期），0=owner 不存在或已过期
_LUA_RUNNING_RENEW = """
""" + _now_ms_lua_expr() + """
local cur = redis.call('HGET', KEYS[1], ARGV[1])
if not cur then return 0 end
if tonumber(cur) < now_ms then
    -- 已过期，视为不存在
    redis.call('HDEL', KEYS[1], ARGV[1])
    return 0
end
local expire_at = now_ms + tonumber(ARGV[2])
redis.call('HSET', KEYS[1], ARGV[1], tostring(expire_at))
redis.call('PEXPIRE', KEYS[1], tonumber(ARGV[3]))
return 1
"""

# 释放（仅 owner 可操作）
# KEYS[1]=running hash key, ARGV[1]=owner_id
# 返回：1=成功释放，0=owner 不存在（已过期或未曾持有）
_LUA_RUNNING_RELEASE = """
local n = redis.call('HDEL', KEYS[1], ARGV[1])
if redis.call('HLEN', KEYS[1]) == 0 then
    redis.call('DEL', KEYS[1])
end
return n
"""

# --- Page 完整发布（不带 session 写回）---
# 将 ip:port 加入 cprov，layout_id 加入 plids 索引。
# KEYS[1]=cprov, KEYS[2]=plids
# ARGV[1]=ip_port, ARGV[2]=lid
_LUA_PAGE_PUBLISH_COMPLETE = """
redis.call('SADD', KEYS[1], ARGV[1])
redis.call('SADD', KEYS[2], ARGV[2])
return 1
"""

# --- Page 完整发布 + session page_ids 原子写回 ---
# 在完整发布基础上同时向 session List 追加/覆盖 page_id，并更新 meta total_len，
# 同时维护 page→sids 反向索引。
# KEYS[1]=cprov, KEYS[2]=plids
# KEYS[3]=sess:pages list, KEYS[4]=sess:meta hash, KEYS[5]=new page:sids set
# ARGV[1]=ip_port, ARGV[2]=lid
# ARGV[3]=page_id(string), ARGV[4]=page_idx(0-based, "-1"=追加)
# ARGV[5]=page_size, ARGV[6]=sess_ttl(seconds), ARGV[7]=session_id
# ARGV[8]=page_end_token, ARGV[9]=param 级 page 前缀 ({prefix}:page:{param}), ARGV[10]=clear_page_id (""=none), ARGV[11]=metadata namespace, ARGV[12]=metadata JSON
#   覆盖路径：由调用方精确计算的 end token 位置，用于 total_len = max(old, page_end_token)
#   追加路径：若为 "0" 则退化为 HINCRBY +page_size（满页）；
#             若 > 0 则表示该 page 的精确 end token，用于支持不满末页的 total_len 精确更新。
# 统一路径：total_len = max(old, page_end_token)，仅增不减
_LUA_PAGE_PUBLISH_COMPLETE_WITH_SESSION = """
-- 1. 发布副本
redis.call('SADD', KEYS[1], ARGV[1])
redis.call('SADD', KEYS[2], ARGV[2])
-- 2. 写 session page List
local page_idx       = tonumber(ARGV[4])
local page_size      = tonumber(ARGV[5])
local page_end_token = tonumber(ARGV[8])
local cur_len        = redis.call('LLEN', KEYS[3])
if page_idx == -1 or page_idx >= cur_len then
    redis.call('RPUSH', KEYS[3], ARGV[3])
else
    redis.call('LSET', KEYS[3], page_idx, ARGV[3])
end
-- The publisher explicitly supplies a locally removed COW page. Drop this
-- session's reverse reference and unregister only the current provider/layout
-- when no other session still references the page.
local clear_page_id = ARGV[10]
if clear_page_id ~= '' and clear_page_id ~= ARGV[3] then
    local old_sids = ARGV[9] .. ':' .. clear_page_id .. ':sids'
    redis.call('SREM', old_sids, ARGV[7])
    if redis.call('SCARD', old_sids) == 0 then
        local old_cprov = ARGV[9] .. ':' .. clear_page_id .. ':' .. ARGV[2] .. ':cprov'
        redis.call('SREM', old_cprov, ARGV[1])
        if redis.call('SCARD', old_cprov) == 0 then
            redis.call('DEL', old_cprov)
            local old_plids = ARGV[9] .. ':' .. clear_page_id .. ':lids'
            redis.call('SREM', old_plids, ARGV[2])
            if redis.call('SCARD', old_plids) == 0 then redis.call('DEL', old_plids) end
        end
    end
end
-- 3. 更新 meta：写入 page_size（HSETNX，首次才写）、更新 total_len
redis.call('HSETNX', KEYS[4], 'page_size', ARGV[5])
redis.call('HSETNX', KEYS[4], 'total_len', '0')
local new_total
if page_idx == -1 and page_end_token == 0 then
    -- 追加满页路径：直接使用 HINCRBY 原子递增，彻底消除并发 Read-Modify-Write 竞争
    new_total = redis.call('HINCRBY', KEYS[4], 'total_len', page_size)
else
    -- 追加不满页 或 覆盖路径：total_len = max(old, page_end_token)，仅增不减
    -- page_end_token 由调用方精确计算：覆盖时按 end_len，追加不满页时按 actual_end_len
    local old_total = tonumber(redis.call('HGET', KEYS[4], 'total_len') or '0')
    new_total = page_end_token
    if new_total > old_total then
        redis.call('HSET', KEYS[4], 'total_len', new_total)
    else
        new_total = old_total
    end
end
-- Optional model-owned namespace update is committed in this same atomic script.
local metadata_namespace = ARGV[11]
if metadata_namespace ~= '' then
    local raw_metadata = redis.call('HGET', KEYS[4], 'extra_metadata')
    local metadata = {}
    if raw_metadata and raw_metadata ~= '' then
        local ok, decoded = pcall(cjson.decode, raw_metadata)
        if ok and type(decoded) == 'table' then metadata = decoded end
    end
    metadata[metadata_namespace] = cjson.decode(ARGV[12])
    redis.call('HSET', KEYS[4], 'extra_metadata', cjson.encode(metadata))
end
redis.call('HSET', KEYS[4], 'last_access_time', redis.call('TIME')[1])
-- 4. 维护 page→sids 反向索引
redis.call('SADD', KEYS[5], ARGV[7])
-- 5. 刷新 TTL
local ttl = tonumber(ARGV[6])
redis.call('EXPIRE', KEYS[3], ttl)
redis.call('EXPIRE', KEYS[4], ttl)
redis.call('EXPIRE', KEYS[5], ttl)
return 1
"""

# --- Session 追加写入（无 page-publish 场景，纯 session 更新） ---
# 原子化：LLEN → 确定 start_idx → RPUSH → 更新 total_len + psids 反向索引
# 避免并发 Read-Modify-Write 竞争。
# KEYS[1]=sess:pages list, KEYS[2]=sess:meta hash
# KEYS[3..N+2]=psids:{page_id} for each page_id（与 ARGV[2] 中 page_id 顺序对应）
# ARGV[1]=page_size(string), ARGV[2]=pages_json(逗号分隔 page_id 列表)
# ARGV[3]=ttl_sec, ARGV[4]=now_ts
# ARGV[5]=actual_end_len（精确 end token 位置，"0" 表示全部满页，走 HINCRBY 分支）
# ARGV[6]=session_id（写入 psids 反向索引，evict_pages 通过它检测 session 持锁状态）
# 返回：new_total_len；-1 表示 page_size 不匹配
_LUA_SESSION_APPEND = """
local pages_str     = ARGV[2]
local page_size     = tonumber(ARGV[1])
local actual_end    = tonumber(ARGV[5])
local session_id    = ARGV[6]
local items = {}
for s in string.gmatch(pages_str, "[^,]+") do
    table.insert(items, s)
end
local n = #items
if n == 0 then return tonumber(redis.call('HGET', KEYS[2], 'total_len') or '0') end
-- page_size 一致性检查（session 已存在时）
local existing_ps = redis.call('HGET', KEYS[2], 'page_size')
if existing_ps and tonumber(existing_ps) ~= page_size then
    return -1  -- page_size 不匹配，调用方抛出 ValueError
end
-- 追加到 list
redis.call('RPUSH', KEYS[1], unpack(items))
-- 更新 total_len：
--   actual_end == 0：全部满页，走原子 HINCRBY（消除并发 Read-Modify-Write 竞争）
--   actual_end  > 0：末页不满，走 max(old, actual_end)，精确反映实际 token 数
redis.call('HSETNX', KEYS[2], 'page_size', ARGV[1])
redis.call('HSETNX', KEYS[2], 'total_len', '0')
local new_total
if actual_end == 0 then
    new_total = redis.call('HINCRBY', KEYS[2], 'total_len', n * page_size)
else
    local old_total = tonumber(redis.call('HGET', KEYS[2], 'total_len') or '0')
    new_total = actual_end
    if new_total > old_total then
        redis.call('HSET', KEYS[2], 'total_len', new_total)
    else
        new_total = old_total
    end
end
redis.call('HSET', KEYS[2], 'last_access_time', ARGV[4])
local ttl = tonumber(ARGV[3])
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('EXPIRE', KEYS[2], ttl)
-- 维护 page→sids 反向索引：每个新写入的 page_id 都把 session_id 加进 psids，
-- evict_pages 借此找到 session 列表后再查 running 锁，防止误驱逐持锁中的 page。
for i = 1, n do
    local sids_key = KEYS[2 + i]
    redis.call('SADD', sids_key, session_id)
    redis.call('EXPIRE', sids_key, ttl)
end
return new_total
"""

# --- Page batch eviction (single-Lua validate-then-commit) ---
# KEYS[1]=candidate-groups key
# ARGV[1]=ip_port, ARGV[2]=param_name, ARGV[3]=page_ids JSON (string list),
# ARGV[4]=target layouts JSON, ARGV[5]=quota, ARGV[6]=all_or_none(0/1),
# ARGV[7]=running key prefix, ARGV[8]=page key prefix,
# ARGV[9]=require alternate complete candidate group (0/1),
# ARGV[10]=validate only; do not SREM (0/1)
# ARGV[11]=currently live MM providers JSON,
# ARGV[12]=currently registered MM providers JSON
#
# Returns [aborted, status(page_1), ...]:
#   status=1  selected; SREM committed unless validate_only is set
#   status=0  safe but beyond quota, unchanged
#   status=-1 removal would break a required complete candidate group
#   status=-2 target provider remains protected by a plock
# aborted=1 means one all_or_none page was rejected and no target-provider
# membership was removed; independent definite-orphan cleanup may still occur.
#
# Candidate groups are read inside the script, so candidate/plock/running
# validation and SREM share one Redis atomic interval.  Page ids are encoded
# as JSON strings to avoid losing 64-bit precision in Redis Lua doubles.
_LUA_PAGE_EVICT_BATCH = """
local ip_port = ARGV[1]
local param_name = ARGV[2]
local page_ids = cjson.decode(ARGV[3])
local target_lids = cjson.decode(ARGV[4])
local quota = tonumber(ARGV[5])
local all_or_none = tonumber(ARGV[6]) == 1
local running_prefix = ARGV[7]
local page_prefix = ARGV[8]
local require_alternate_provider = tonumber(ARGV[9]) == 1
local validate_only = tonumber(ARGV[10]) == 1
local live_providers = {}
for _, provider in ipairs(cjson.decode(ARGV[11])) do
    live_providers[provider] = true
end
local registered_providers = {}
for _, provider in ipairs(cjson.decode(ARGV[12])) do
    registered_providers[provider] = true
end

local candidate_groups = {}
local candidate_groups_raw = redis.call('GET', KEYS[1])
if candidate_groups_raw then
    candidate_groups = cjson.decode(candidate_groups_raw)
end
if #candidate_groups == 0 then candidate_groups = {target_lids} end

local target_set = {}
for _, lid in ipairs(target_lids) do target_set[lid] = true end

""" + _now_ms_lua_expr() + """

local statuses = {}
local selected = {}
local rejected = false

-- Phase 1 validates the full batch.  Its only mutations are expired
-- running-owner and definite-orphan cleanup; neither withdraws a currently
-- registered provider.
for page_index, raw_page_id in ipairs(page_ids) do
    local page_id = tostring(raw_page_id)
    local page_base = page_prefix .. param_name .. ':' .. page_id
    local cprov_prefix = page_base .. ':'
    if require_alternate_provider then
        -- Clean only definite orphans (absent from the registry), in the same
        -- atomic interval as validation.  Heartbeat-missing registered rows
        -- remain for the normal grace-period cleanup but do not count below.
        local page_lids = {}
        for _, lid in ipairs(target_lids) do page_lids[lid] = true end
        for _, group in ipairs(candidate_groups) do
            for _, lid in ipairs(group) do page_lids[lid] = true end
        end
        for lid, _ in pairs(page_lids) do
            local cprov_key = cprov_prefix .. lid .. ':cprov'
            for _, provider in ipairs(redis.call('SMEMBERS', cprov_key)) do
                if not registered_providers[provider] then
                    redis.call('SREM', cprov_key, provider)
                end
            end
            if redis.call('SCARD', cprov_key) == 0 then
                redis.call('SREM', page_base .. ':lids', lid)
            end
        end
    end
    local provider_present = false
    for _, lid in ipairs(target_lids) do
        if redis.call('SISMEMBER', cprov_prefix .. lid .. ':cprov', ip_port) == 1 then
            provider_present = true
            break
        end
    end

    local status = 1
    -- A plock protects an already-issued physical descriptor, not merely the
    -- current cprov membership.  Cleanup or compensation can remove cprov
    -- before that reader drains, so even an idempotent absent request must
    -- wait for every target-layout plock to disappear.
    for _, lid in ipairs(target_lids) do
        local plock_key = cprov_prefix .. lid .. ':' .. ip_port .. ':lock'
        if redis.call('EXISTS', plock_key) == 1 then
            status = -2
            break
        end
    end

    if status == 1 then
        local require_complete_group = require_alternate_provider
        if provider_present and not require_complete_group then
            local sids = redis.call('SMEMBERS', page_base .. ':sids')
            for _, sid in ipairs(sids) do
                local running_key = running_prefix .. sid
                local running_rows = redis.call('HGETALL', running_key)
                for row = 1, #running_rows, 2 do
                    local field = running_rows[row]
                    local expires_at = tonumber(running_rows[row + 1])
                    if expires_at and now_ms >= expires_at then
                        redis.call('HDEL', running_key, field)
                    end
                end
                if redis.call('HLEN', running_key) > 0 then
                    require_complete_group = true
                end
            end
        end

        if require_complete_group then
            local complete_group_remains = false
            for _, group in ipairs(candidate_groups) do
                local group_complete = true
                for _, lid in ipairs(group) do
                    local cprov_key = cprov_prefix .. lid .. ':cprov'
                    local remaining
                    if require_alternate_provider then
                        remaining = 0
                        for _, provider in ipairs(redis.call('SMEMBERS', cprov_key)) do
                            if live_providers[provider]
                                    and not (target_set[lid] and provider == ip_port) then
                                remaining = remaining + 1
                            end
                        end
                    else
                        remaining = redis.call('SCARD', cprov_key)
                        if target_set[lid]
                                and redis.call('SISMEMBER', cprov_key, ip_port) == 1 then
                            remaining = remaining - 1
                        end
                    end
                    if remaining <= 0 then
                        group_complete = false
                        break
                    end
                end
                if group_complete then
                    complete_group_remains = true
                    break
                end
            end
            if not complete_group_remains then status = -1 end
        end
    end

    if status == 1 then
        if #selected < quota then
            table.insert(selected, page_index)
        else
            status = 0
        end
    else
        rejected = true
    end
    statuses[page_index] = status
end

if all_or_none and rejected then
    local response = {1}
    for _, status in ipairs(statuses) do table.insert(response, status) end
    return response
end

-- Phase 2 commits only after every page that may change has been validated.
-- Alternate-provider planning uses validate_only as a cheap candidate filter;
-- the strict post-copy commit repeats the same predicate atomically before SREM.
if not validate_only then
    for _, page_index in ipairs(selected) do
        local page_id = tostring(page_ids[page_index])
        local page_base = page_prefix .. param_name .. ':' .. page_id
        local plids_key = page_base .. ':lids'
        for _, lid in ipairs(target_lids) do
            local cprov_key = page_base .. ':' .. lid .. ':cprov'
            redis.call('SREM', cprov_key, ip_port)
            if redis.call('SCARD', cprov_key) == 0 then
                redis.call('DEL', cprov_key)
                redis.call('SREM', plids_key, lid)
            end
        end
        if redis.call('SCARD', plids_key) == 0 then redis.call('DEL', plids_key) end
    end
end

local response = {0}
for _, status in ipairs(statuses) do table.insert(response, status) end
return response
"""

# --- 副本使用锁：acquire（INCR + EXPIRE）---
# KEYS[1]=lock key, ARGV[1]=ttl_ms
# 每次 acquire 都刷新 PEXPIRE：refcount>1 时若仅首个持有者设过 TTL，旧 TTL 会
# 在引用仍 >0 时到期使 key 消失，后续 release DECR 到负再 DEL，导致锁记账漂移 /
# 锁被并发持有者误删。每次都续期可保证只要还有活跃 acquire，锁就不会中途过期。
_LUA_PROV_LOCK_ACQUIRE = """
local n = redis.call('INCR', KEYS[1])
redis.call('PEXPIRE', KEYS[1], tonumber(ARGV[1]))
return n
"""

# --- 副本使用锁：release（DECR，降至 0 时删除）---
# KEYS[1]=lock key
_LUA_PROV_LOCK_RELEASE = """
local n = redis.call('DECR', KEYS[1])
if n <= 0 then
    redis.call('DEL', KEYS[1])
    return 0
end
return n
"""

# --- 删除指定 ip:port 在某 page_id 下的所有 layout 副本（服务发现清理）---
# KEYS[1]=plids key
# ARGV[1]=ip_port, ARGV[2]=param（用于构建 key 前缀，由 Lua 拼接）
# 注：因 Lua 内 key 数量不定，此处改由 Python 批量 pipeline 实现

# --- 分布式清理抢占锁：acquire（SET NX PX）---
# 锁粒度：gpmm:cleanup:{ip}:{port}:{param_name}
# 语义：针对同一 (dead_node, param_name) 组合，同一时刻只有一台机器执行清理；
#       不同组合的锁相互独立，允许多机并行清理不同 param_name。
# KEYS[1]=lock key, ARGV[1]=owner_id, ARGV[2]=ttl_ms
_LUA_CLEANUP_LOCK_ACQUIRE = """
if redis.call('SET', KEYS[1], ARGV[1], 'NX', 'PX', tonumber(ARGV[2])) then
    return 1
end
return 0
"""

# --- 分布式清理抢占锁：release（仅 owner 可释放）---
# KEYS[1]=lock key, ARGV[1]=owner_id
_LUA_CLEANUP_LOCK_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    redis.call('DEL', KEYS[1])
    return 1
end
return 0
"""

# --- candidate_groups 原子校验写入 ---
# 语义：与 lids Set（KEYS[2]）做原子比对，确保调用方持有的 layout_id 全集与 Redis 当前全集一致，
#       才执行写入，否则返回 0 让调用方重试。
# 核心原则：校验对象是 lids Set，而非已有 candidates，这样无论 candidates 是否已存在
#           （首次写入或覆盖写），都能检测到并发新注册的 lid，避免 TOCTOU 竞态。
#
# KEYS[1] = candidate-groups key   -- candidates 写入目标
# KEYS[2] = layout-ids key         -- layout lids Set（权威全集来源）
# ARGV[1] = 新 candidate_groups 的 JSON 字符串
# ARGV[2] = 调用方已知的全量 layout_id 列表（已排序的 JSON 数组字符串）；
#           空字符串 "" 表示不做全集校验，直接写入。
# 返回：1 = 写入成功；0 = 全集与 lids Set 不一致，未写入。
_LUA_CANDIDATES_SET = """
local expected_lids_json = ARGV[2]
if expected_lids_json ~= '' then
    -- 从 lids Set 读取当前全量 layout_id
    local current_lids = redis.call('SMEMBERS', KEYS[2])
    local current_count = #current_lids
    -- 解析调用方期望的 layout_id 列表（已排序）
    local expected_lids = cjson.decode(expected_lids_json)
    -- 数量不符：Redis 中有新增（或删除）的 lid，直接返回 0
    if current_count ~= #expected_lids then
        return 0
    end
    -- 构建当前 lids Set 的快速查找表
    local current_set = {}
    for _, lid in ipairs(current_lids) do
        current_set[lid] = true
    end
    -- 逐一验证期望集合中每个 lid 是否存在于当前 lids Set
    for _, lid in ipairs(expected_lids) do
        if not current_set[lid] then
            return 0
        end
    end
end
redis.call('SET', KEYS[1], ARGV[1])
return 1
"""

def _cleanup_lock_key(ip_port: str, param: str) -> str:
    """清理任务锁 key，粒度为 (dead_node ip:port, param_name)。"""
    return f"{_PX}:cleanup:{ip_port}:{param}"


def _canonical_model_namespace(model_path: str) -> str:
    """Return a stable, Redis-key-safe namespace derived from a model path."""
    raw = os.path.expandvars(os.path.expanduser(str(model_path).strip()))
    if not raw:
        raise ValueError("global params model_path must not be empty")
    raw = raw.rstrip("/") if "://" in raw else os.path.realpath(os.path.abspath(raw))
    digest = hashlib.sha256(f"model-namespace-v1\0{raw}".encode("utf-8")).hexdigest()[:32]
    return f"m1-{digest}"


class _RedisKeyspace:
    """Instance-local Redis key builder; avoids cross-model metadata mixing."""

    def __init__(self, namespace: Optional[str] = None, model_path: Optional[str] = None):
        if namespace is not None:
            canonical_namespace = str(namespace).strip()
            if not canonical_namespace:
                raise ValueError("global params namespace must not be empty")
            digest = hashlib.sha256(
                f"explicit-model-namespace-v1\0{canonical_namespace}".encode("utf-8")
            ).hexdigest()[:32]
            self.namespace = f"n1-{digest}"
        elif model_path:
            self.namespace = _canonical_model_namespace(model_path)
        else:
            self.namespace = None
        self.prefix = _PX if self.namespace is None else f"{_PX}:ns:{self.namespace}"

    def lids(self, param): return f"{self.prefix}:layout:{param}:ids"
    def ldef(self, param, lid): return f"{self.prefix}:layout:{param}:{lid}"
    def lcands(self, param): return f"{self.prefix}:layout:{param}:candidates"
    def recomputability(self, param): return f"{self.prefix}:policy:{param}:recomputable"
    def smeta(self, param, sid): return f"{self.prefix}:sess:{param}:{sid}:meta"
    def spages(self, param, sid): return f"{self.prefix}:sess:{param}:{sid}:pages"
    def srunning(self, sid): return f"{self.prefix}:running:{sid}"
    def ssubs(self, param, sid): return f"{self.prefix}:sess:{param}:{sid}:subs"
    def cprov(self, param, page_id, lid): return f"{self.prefix}:page:{param}:{page_id}:{lid}:cprov"
    def plids(self, param, page_id): return f"{self.prefix}:page:{param}:{page_id}:lids"
    def psids(self, param, page_id): return f"{self.prefix}:page:{param}:{page_id}:sids"
    def plock(self, param, page_id, lid, ip_port): return f"{self.prefix}:page:{param}:{page_id}:{lid}:{ip_port}:lock"
    def cleanup_lock(self, ip_port, param): return f"{self.prefix}:cleanup:{ip_port}:{param}"


# ===========================================================================
# GlobalParamsMetaManager
# ===========================================================================

class GlobalParamsMetaManager:
    """全局参数分布式元数据管理器（高性能精简版）。

    所有写操作通过 Lua 脚本或 Redis NX 锁保证原子性。
    批量操作通过 Pipeline 减少网络 RTT。
    """

    # session page_ids 列表的 Redis TTL 倍率（相对 session_expire_second）
    _SESS_TTL_FACTOR = 2
    # Bound one Redis event-loop pause. Strict callers must partition larger
    # reconciliation sets into ordered waves and compensate earlier waves if a
    # later one fails.
    _PAGE_EVICT_BATCH_MAX_PAGES = 128
    # layout 定义默认不设 TTL（由 provider 注销驱动清理）

    def __init__(
        self,
        redis_host: str = "127.0.0.1",
        redis_port: int = 6379,
        redis_db: int = 0,
        redis_password: Optional[str] = None,
        session_expire_second: float = 600.0,
        query_func: Optional[Callable[[], List[Tuple[str, int]]]] = None,
        all_nodes_query_func: Optional[Callable[[], List[Tuple[str, int]]]] = None,
        remove_all_node_func: Optional[Callable[[str, int], bool]] = None,
        node_watch_interval: float = 0.1,
        namespace: Optional[str] = None,
        model_path: Optional[str] = None,
    ) -> None:
        """初始化 GlobalParamsMetaManager。

        Args:
            redis_host / redis_port / redis_db / redis_password:
                Redis 连接参数。
            session_expire_second:
                Session TTL（秒），Page IDs List 使用 2× 倍率。
            query_func:
                可选的「存活节点」查询回调，签名为 ``() -> [(ip, port), ...]``。
                通常为 ``ServiceRegistry.get_memory_manager_addresses``。
            all_nodes_query_func:
                可选的「全量节点」查询回调，签名同上。通常为
                ``ServiceRegistry.get_all_memory_manager_addresses``。
                若提供，节点监测线程通过 ``dead = all - alive`` 在 Redis 侧直接
                计算死节点，不再依赖本地快照，避免新启动进程错过历史下线事件。
            remove_all_node_func:
                可选回调，签名 ``(ip: str, port: int) -> bool``。清理完某个死
                节点的残留副本后调用，从 Redis 全量索引中移除该实例。通常为
                ``ServiceRegistry.remove_all_memory_manager_address``。
            node_watch_interval:
                节点监测线程的轮询间隔（秒），默认 0.1（100 ms）。
            namespace / model_path:
                可选模型级 Redis 命名空间。显式 namespace 优先；否则从规范化
                model_path 派生稳定摘要。二者均未提供时保持 legacy ``gpmm:*``。
        """
        self.session_expire_second = session_expire_second
        self._sess_ttl = int(session_expire_second * self._SESS_TTL_FACTOR)
        self._keys = _RedisKeyspace(namespace=namespace, model_path=model_path)
        self._prefix = self._keys.prefix
        logger.info(
            "[GlobalParamsMetaManager] Redis key prefix=%s namespace=%s",
            self._prefix, self._keys.namespace or "legacy",
        )

        # MemoryManager dispatches synchronous metadata operations through an
        # executor.  A caller-side RPC timeout does not cancel a thread that is
        # already blocked in redis-py, so an unbounded Redis socket wait can pin
        # one connection per timed-out request until this pool is exhausted.
        # Keep both the socket operation and pool admission bounded.  The
        # environment overrides are intentionally process-wide because every
        # GlobalParamsMetaManager in a deployment talks to the same Redis
        # control plane.
        socket_timeout = float(os.environ.get(
            "OMNI_FLOW_GP_REDIS_SOCKET_TIMEOUT_S", "5.0",
        ))
        connect_timeout = float(os.environ.get(
            "OMNI_FLOW_GP_REDIS_CONNECT_TIMEOUT_S", "5.0",
        ))
        pool_timeout = float(os.environ.get(
            "OMNI_FLOW_GP_REDIS_POOL_TIMEOUT_S", "1.0",
        ))
        max_connections = int(os.environ.get(
            "OMNI_FLOW_GP_REDIS_MAX_CONNECTIONS", "64",
        ))
        pool = redis.BlockingConnectionPool(
            host=redis_host,
            port=redis_port,
            db=redis_db,
            password=redis_password,
            decode_responses=True,
            max_connections=max_connections,
            timeout=pool_timeout,
            socket_timeout=socket_timeout,
            socket_connect_timeout=connect_timeout,
            socket_keepalive=True,
            health_check_interval=30,
        )
        self._r: redis.Redis = redis.Redis(connection_pool=pool)
        logger.info(
            "[GlobalParamsMetaManager] Redis pool max_connections=%d "
            "pool_timeout=%.1fs socket_timeout=%.1fs connect_timeout=%.1fs",
            max_connections, pool_timeout, socket_timeout, connect_timeout,
        )

        # 注册 Lua 脚本（EVALSHA 复用，避免重复上传脚本体）
        self._s_layout_register              = self._r.register_script(_LUA_LAYOUT_REGISTER)
        self._s_running_acquire              = self._r.register_script(_LUA_RUNNING_ACQUIRE)
        self._s_running_renew                = self._r.register_script(_LUA_RUNNING_RENEW)
        self._s_running_release              = self._r.register_script(_LUA_RUNNING_RELEASE)
        self._s_running_purge                = self._r.register_script(_LUA_RUNNING_PURGE_EXPIRED)
        self._s_page_pub_complete            = self._r.register_script(_LUA_PAGE_PUBLISH_COMPLETE)
        self._s_page_pub_complete_with_sess  = self._r.register_script(_LUA_PAGE_PUBLISH_COMPLETE_WITH_SESSION)
        self._s_page_evict_batch             = self._r.register_script(_LUA_PAGE_EVICT_BATCH)
        self._s_prov_lock_acquire            = self._r.register_script(_LUA_PROV_LOCK_ACQUIRE)
        self._s_prov_lock_release            = self._r.register_script(_LUA_PROV_LOCK_RELEASE)
        self._s_session_append               = self._r.register_script(_LUA_SESSION_APPEND)

        # 副本使用锁默认 TTL（ms），防止调用方崩溃后锁不释放
        self.prov_lock_default_ttl_ms: int = 60_000

        # Layout definitions are content-addressed and registered via HSETNX;
        # they are immutable for the lifetime of a layout_id.  Cache parsed
        # values across transfer requests to remove Redis RTTs from the
        # layer-wise hot path.  Access is protected because RPC workers and the
        # preload thread may query/register layouts concurrently.
        self._layout_cache: Dict[Tuple[str, str], List[LayoutMeta]] = {}
        self._layout_cache_lock = threading.Lock()

        # ------------------------------------------------------------------
        # 节点监测（服务发现 + 死节点自动清理）
        # ------------------------------------------------------------------
        # dead = all - alive，两个集合都从 Redis 查询，不再维护本地 snapshot，
        # 避免跨进程/重启场景错过历史下线事件。
        self._query_func: Optional[Callable[[], List[Tuple[str, int]]]] = query_func
        self._all_nodes_query_func: Optional[Callable[[], List[Tuple[str, int]]]] = (
            all_nodes_query_func
        )
        self._remove_all_node_func: Optional[Callable[[str, int], bool]] = (
            remove_all_node_func
        )
        self._node_watch_interval: float = node_watch_interval

        # ------------------------------------------------------------------
        # 误判防抖：单拍 dead=all-alive 太激进，节点做秒级同步 alloc 时心跳线程
        # 被 GIL 饿死、alive key TTL（默认 2s）到期就会被瞬间判死并破坏性清理在飞
        # 副本。要求连续 miss 累计达到 grace 窗口才真正判死，节点一旦回到 alive
        # 立即清零。grace 默认 3s，覆盖 alloc_global_params_by_page_ids 的最长同步
        # 占用；按轮询间隔换算成连续 miss 拍数，至少 1 拍。
        self._node_watch_grace: float = max(
            float(os.environ.get("OMNI_NODE_WATCH_GRACE_SEC", "3.0")), 0.0
        )
        self._miss_threshold: int = max(
            1, int(round(self._node_watch_grace / max(self._node_watch_interval, 1e-6)))
        )
        # node "ip:port" -> 连续缺席拍数
        self._miss_count: Dict[str, int] = {}

        # 分布式抢占锁：细粒度 (dead_node, param_name) 级别，多机可并行清理不同组合
        # owner_id 使用本机唯一标识（进程 pid + 对象地址），防止跨机器误释放
        self._cleanup_lock_owner: str = f"{os.getpid()}-{id(self):x}"
        # 清理锁 TTL：只需覆盖单次 cleanup_dead_node 的最长耗时（默认 30 秒）
        self._cleanup_lock_ttl_ms: int = 30_000
        self._s_cleanup_lock_acquire = self._r.register_script(_LUA_CLEANUP_LOCK_ACQUIRE)
        self._s_cleanup_lock_release = self._r.register_script(_LUA_CLEANUP_LOCK_RELEASE)
        self._s_candidates_set       = self._r.register_script(_LUA_CANDIDATES_SET)

        # 后台监测线程控制
        self._running = False
        self._watch_stop_event = threading.Event()
        self._watch_thread: Optional[threading.Thread] = None

    # =========================================================================
    # 1. Layout 管理
    # =========================================================================

    def ensure_recomputability(self, param_name: str, recomputable: bool) -> None:
        """Atomically bind one parameter name to its recompute capability.

        The key is intentionally persistent like layout definitions. Reusing a
        Redis namespace with different data semantics must fail closed instead
        of allowing independent MemoryManagers to make incompatible eviction
        decisions.
        """
        if not isinstance(recomputable, bool):
            raise ValueError("recomputable must be a boolean")
        key = self._keys.recomputability(str(param_name))
        expected = "1" if recomputable else "0"
        if self._r.set(key, expected, nx=True):
            return
        existing = self._r.get(key)
        if existing != expected:
            raise ValueError(
                "global parameter recomputability mismatch across "
                "MemoryManagers: "
                f"name={param_name!r} existing={existing == '1'} "
                f"requested={recomputable}"
            )

    # ---- 内部：layout 字段写入通用逻辑 ----

    def _write_layout_def(
        self,
        def_key: str,
        ids_key: str,
        lid: str,
        fields: Dict[str, str],
    ) -> None:
        """通用 layout 定义写入：HSETNX 幂等写字段 + SADD 到 ids Set（Lua 原子）。"""
        flat: List[str] = []
        for k, v in fields.items():
            flat.extend([k, v])
        self._s_layout_register(
            keys=[def_key, ids_key],
            args=[lid, str(len(fields))] + flat,
        )

    # ---- 完整 Layout ----

    def register_layout(
        self,
        param_name: str,
        layout_metas: List[LayoutMeta],
        group_layout_id: Optional[str] = None,
    ) -> str:
        """注册完整 layout 定义（List[LayoutMeta] 整组），返回 layout_id（幂等，多节点并发安全）。

        将 ``layout_metas`` 列表作为一个整体序列化后写入 Redis Hash，
        只写入 layout 内容定义，不关联 ip:port。
        同一 layout 内容的 layout_id 全局唯一（SHA-256），HSETNX 保证只写一次。

        Args:
            param_name:    全局参数名。
            layout_metas:  LayoutMeta 列表，作为一组完整 layout 定义整体注册。

        Returns:
            layout_id: 16 位十六进制字符串。
        """
        if group_layout_id:
            lid = group_layout_id
        else:
            lid = LayoutMeta.compute_group_layout_id(layout_metas)
        fields: Dict[str, str] = LayoutMeta.group_to_fields(layout_metas)
        self._write_layout_def(self._keys.ldef(param_name, lid), self._keys.lids(param_name), lid, fields)
        with self._layout_cache_lock:
            self._layout_cache[(param_name, lid)] = list(layout_metas)
        logger.info(f"[GM.register_layout] param={param_name} lid={lid} count={len(layout_metas)}")
        return lid

    def get_layout(
        self,
        param_name: str,
        layout_id: str,
    ) -> Optional[List[LayoutMeta]]:
        """查询单个完整 layout 定义，不存在时返回 None。

        Returns:
            List[LayoutMeta] 或 None（layout_id 不存在时）。
        """
        cache_key = (param_name, layout_id)
        with self._layout_cache_lock:
            cached = self._layout_cache.get(cache_key)
        if cached is not None:
            return cached

        content = self._r.hgetall(self._keys.ldef(param_name, layout_id))
        if not content:
            return None
        parsed = LayoutMeta.parse_group_layout_content(content)
        with self._layout_cache_lock:
            # Another thread may have registered the same immutable layout
            # while Redis was queried; either value is equivalent.
            return self._layout_cache.setdefault(cache_key, parsed)

    def get_all_layouts(
        self,
        param_name: str,
    ) -> Dict[str, List[LayoutMeta]]:
        """获取 param_name 下全部已注册的完整 layout 定义。

        返回 ``{layout_id: List[LayoutMeta]}``。
        """
        lids = self._r.smembers(self._keys.lids(param_name))
        if not lids:
            return {}
        pipe = self._r.pipeline(transaction=False)
        for lid in lids:
            pipe.hgetall(self._keys.ldef(param_name, lid))
        responses = pipe.execute()
        result: Dict[str, List[LayoutMeta]] = {}
        for lid, content in zip(lids, responses):
            if content:
                cache_key = (param_name, lid)
                with self._layout_cache_lock:
                    cached = self._layout_cache.get(cache_key)
                if cached is None:
                    cached = LayoutMeta.parse_group_layout_content(content)
                    with self._layout_cache_lock:
                        cached = self._layout_cache.setdefault(cache_key, cached)
                result[lid] = cached
        return result

    def get_active_layouts(
        self,
        param_name: str,
    ) -> Dict[str, List[LayoutMeta]]:
        """Return layouts with at least one provider on a live MM node.

        A non-empty cprov set is insufficient after restarts: provider members
        outlive their process until the asynchronous dead-node sweep completes.
        Including those stale layouts can turn two alternative PD replicas into
        one impossible candidate group.
        """
        layouts = self.get_all_layouts(param_name)
        if not layouts:
            return {}

        live_providers = None
        if self._query_func is not None:
            try:
                live_providers = {
                    f"{ip}:{port}" for ip, port in self._query_func()
                }
            except Exception as exc:
                logger.warning(
                    f"[GM.get_active_layouts] live-node query failed: {exc}; "
                    "falling back to non-empty provider sets"
                )

        active_lids = set()
        pattern = f"{self._prefix}:page:{param_name}:*:cprov"
        cursor = 0
        while True:
            cursor, keys = self._r.scan(cursor, match=pattern, count=500)
            if keys:
                pipe = self._r.pipeline(transaction=False)
                for key in keys:
                    pipe.smembers(key)
                for key, providers in zip(keys, pipe.execute()):
                    providers = set(providers or [])
                    if providers and (
                        live_providers is None or providers & live_providers
                    ):
                        suffix = key.rsplit(":", 2)
                        if len(suffix) == 3:
                            active_lids.add(suffix[1])
            if cursor == 0:
                break
        return {lid: layouts[lid] for lid in active_lids if lid in layouts}

    def rebuild_active_layout_candidate_groups(self, param_name: str) -> None:
        """Rebuild availability candidates after provider cleanup."""
        active_layouts = self.get_active_layouts(param_name)
        # Local import avoids a module cycle: paged_memory imports LayoutMeta and is
        # also imported by memory_pool, which owns this manager.
        from omni_flow.data_flow.global_params_memory_pool.paged_memory import PagedMemory
        active_candidates = PagedMemory.get_candidate_groups(active_layouts)
        self.set_layout_candidate_groups(param_name, active_candidates)

    def set_layout_candidate_groups(
        self,
        param_name: str,
        candidate_groups: List[List[str]],
        group_layout_ids: Optional[Any] = None,
    ) -> bool:
        """设置候选 layout ID 分组（驱逐约束）。

        ``candidate_groups`` 是优先级有序的二维列表，每个内层列表是一组
        layout_id 的集合，该组中所有 layout_id 共同覆盖一个完整 page。
        驱逐时需保证至少有一组中的所有 layout_id 仍有 provider。

        示例（两种等价的完整 page 方案）::

            [
                ["lid_a", "lid_b"],   # 方案1（优先）
                ["lid_c"],            # 方案2（备选）
            ]

        Args:
            param_name:       全局参数名。
            candidate_groups: 候选 layout ID 分组。
            group_layout_ids: 可选，当前已知的全量 layout_id 集合（如 dict.keys()）。
                              若提供，则在写入前原子校验 Redis 中已存在的 candidate_groups
                              所含 layout_id 全集是否与 ``group_layout_ids`` 一致；
                              不一致说明有新 layout 被并发注册，直接返回 False。
                              校验与写入通过 Lua 脚本保证原子性，避免 TOCTOU 竞争。

        Returns:
            True  — 写入成功；
            False — layout_id 全集校验不通过，未写入。
        """
        new_json = json.dumps(candidate_groups)

        if group_layout_ids is not None:
            # 将期望的 layout_id 全集排序后序列化为 JSON，传入 Lua 脚本作为比对依据。
            # Lua 脚本内部会与 lids Set（_lids_key）做原子比对，而非与已有 candidates 比对，
            # 这样即使是首次写入 candidates，也能检测到并发新注册的 lid，彻底避免 TOCTOU 竞态。
            expected_lids_json = json.dumps(sorted(group_layout_ids))
        else:
            # 空字符串表示不做全集校验，Lua 侧直接写入
            expected_lids_json = ""

        ret = self._s_candidates_set(
            keys=[self._keys.lcands(param_name), self._keys.lids(param_name)],
            args=[new_json, expected_lids_json],
        )
        if ret == 0:
            logger.warning(
                f"[GM.set_layout_candidate_groups] param={param_name} "
                f"layout_id set mismatch with lids Set, "
                f"expected={expected_lids_json}, skip write and return False."
            )
            return False
        return True

    def get_layout_candidate_groups(
        self,
        param_name: str,
    ) -> List[List[str]]:
        """获取候选 layout ID 分组，未设置时返回空列表。

        Candidate groups only change through :meth:`set_layout_candidate_groups`.
        Cache an immutable representation and return fresh lists so callers
        cannot mutate the shared cache accidentally.
        """
        # Candidate groups are mutable distributed metadata: another MemoryManager
        # may register a layout and replace this Redis value at any time.  Unlike
        # content-addressed layout definitions, they must not be cached forever.
        raw = self._r.get(self._keys.lcands(param_name))
        parsed = json.loads(raw) if raw else []
        return [list(group) for group in parsed]

    # =========================================================================
    # 2. Session 管理
    # =========================================================================

    # ---- 2a. 获取 session 信息 ----

    def get_session_page_plan(
        self,
        param_name: str,
        session_id: str,
        start_len: int = 0,
        end_len: int = -1,
    ) -> Dict[str, Any]:
        """一次 Redis pipeline 获取 session 元信息和所需 storage page chain。

        Redis 只保存 session 元数据与物理页 ID，不保存页内 tensor；因此本接口
        返回可直接用于数据面读取的完整 storage-page plan。页内
        ``history_input_hash_ids``、KV content page IDs 和 remainder 由 MemoryManager/
        backend 在按这些物理页读取 tensor 后派生，不能伪装成 Redis 数据。
        """
        meta_key = self._keys.smeta(param_name, session_id)
        pages_key = self._keys.spages(param_name, session_id)
        pipe = self._r.pipeline(transaction=False)
        pipe.hmget(meta_key, "page_size", "total_len", "extra_metadata")
        # 与先 LLEN 再 LRANGE 相比，直接取完整链可在一次 RTT 返回一致快照；随后
        # 在 Python 按 token 区间裁剪。session running lock 负责防并发驱逐。
        pipe.lrange(pages_key, 0, -1)
        meta_vals, raw_pages = pipe.execute()
        page_size_raw, total_len_raw, extra_metadata_raw = meta_vals
        if page_size_raw is None:
            return {
                "exists": False, "page_size": 0, "total_len": 0,
                "storage_page_ids": [], "start_page_idx": 0,
                "end_page_idx": 0, "start_in_page": 0, "end_in_page": 0,
                "extra_metadata": {},
            }
        page_size = int(page_size_raw)
        total_len = int(total_len_raw or 0)
        try:
            extra_metadata = json.loads(extra_metadata_raw) if extra_metadata_raw else {}
        except (TypeError, ValueError):
            logger.warning(
                "[GM.get_session_page_plan] invalid extra_metadata "
                "param=%s session=%s; ignoring", param_name, session_id,
            )
            extra_metadata = {}
        resolved_end = total_len if end_len in (-1, None) else min(int(end_len), total_len)
        resolved_start = max(0, min(int(start_len or 0), resolved_end))
        start_page_idx = resolved_start // page_size if page_size else 0
        end_page_idx = math.ceil(resolved_end / page_size) if page_size else 0
        selected = raw_pages[start_page_idx:end_page_idx]
        storage_page_ids = [int(pid) for pid in selected if pid not in (None, "")]
        return {
            "exists": True,
            "page_size": page_size,
            "total_len": total_len,
            "storage_page_ids": storage_page_ids,
            "start_page_idx": start_page_idx,
            "end_page_idx": end_page_idx,
            "start_in_page": resolved_start % page_size if page_size else 0,
            "end_in_page": resolved_end % page_size if page_size else 0,
            "resolved_start_len": resolved_start,
            "resolved_end_len": resolved_end,
            "extra_metadata": extra_metadata,
        }

    def get_session_info(
        self,
        param_name: str,
        session_id: str,
        start_len: int = 0,
        end_len: int = -1,
    ) -> Dict[str, Any]:
        """获取 session 元信息及指定范围的 page_ids。

        利用 Redis List 的 LRANGE 直接按索引切片，避免反序列化整个列表。

        **并发安全提示**：若调用方需要防止关联 page 在读取期间被驱逐，请在调用本函数
        之前先通过 ``acquire_session_running`` 获取 running 锁，完成后再释放。

        Args:
            param_name:  全局参数名。
            session_id:  session 标识符。
            start_len:   起始 token 位置（含），默认 0。
            end_len:     结束 token 位置（含），-1 表示到末尾。

        Returns:
            {
              "exists":         bool,
              "page_size":      int,
              "total_len":      int,
              "page_ids":       List[int],   # [start_page_idx, end_page_idx) 范围
              "start_page_idx": int,
              "end_page_idx":   int,
            }
        """
        meta_key  = self._keys.smeta(param_name, session_id)
        pages_key = self._keys.spages(param_name, session_id)

        pipe = self._r.pipeline(transaction=False)
        pipe.hmget(meta_key, "page_size", "total_len")
        pipe.llen(pages_key)
        resp = pipe.execute()

        meta_vals, pages_len = resp
        page_size_str, total_len_str = meta_vals

        if page_size_str is None:
            return {
                "exists": False, "page_size": 0, "total_len": 0,
                "page_ids": [], "start_page_idx": 0, "end_page_idx": 0,
            }

        page_size = int(page_size_str)
        total_len = int(total_len_str)

        # 刷新 last_access_time（非原子但可接受，仅用于 TTL 刷新）
        self._r.hset(meta_key, "last_access_time", time.time())

        # 计算 page 索引范围
        # end_len == -1 或 end_len is None 都表示到末尾
        resolved_end = total_len if end_len in (-1, None) else end_len
        start_page_idx = math.floor(start_len / page_size) if page_size > 0 else 0
        end_page_idx   = math.ceil(resolved_end / page_size) if page_size > 0 else 0
        # LRANGE end 是 inclusive；end_page_idx == 0（空范围）时直接返回空列表，
        # 不可退化为 -1（Redis 中 -1 表示末尾，会返回全部数据，造成错位读取）。
        if end_page_idx <= start_page_idx:
            page_ids: List[int] = []
        else:
            lrange_end = end_page_idx - 1
            raw_page_ids = self._r.lrange(pages_key, start_page_idx, lrange_end)
            page_ids = [int(x) for x in raw_page_ids]

        return {
            "exists":         True,
            "page_size":      page_size,
            "total_len":      total_len,
            "page_ids":       page_ids,
            "start_page_idx": start_page_idx,
            "end_page_idx":   end_page_idx,
        }

    # ---- 2a'. prefix match ----

    def match_session_prefix(
        self,
        param_name: str,
        session_id: str,
        query_page_ids: List[int] = None,
        truncate_mismatch: bool = False,
        check_candidate_groups: bool = True,
        truncate_len: Optional[int] = None,
    ) -> Dict[str, Any]:
        """对 session 中已存储的 page_ids 做前缀匹配，找到与 ``query_page_ids``
        的最长公共前缀，并可选截断 session 中不匹配的尾部。

        场景说明：
          新请求的 token 序列对应 ``query_page_ids``（按页索引有序），与现有
          session 中缓存的 page_ids 做逐页比较，找到最长公共前缀（matched_count
          页），后续页无法复用，可通过 ``truncate_mismatch=True`` 原地截断。

          **特殊情况 — ``query_page_ids=None``**：
          跳过逐页前缀比较，直接将 session 中所有有效页视为已匹配
          （等价于 query_page_ids == session 当前全部页），随后仍执行
          Candidate Groups 二次校验（若启用）。
          适用于「只需做副本可用性校验、不需要字面比较」的场景。

        匹配规则（``query_page_ids`` 非 None 时）：
          - 从 session 第 0 页开始，逐页与 ``query_page_ids[i]`` 比较。
          - 遇到第一个不匹配（包括 session 中为空占位 ``""``）立即停止。
          - 若 session 比 query 短，则以 session 长度为上限。
          - 若 ``query_page_ids`` 为空列表，matched_count = 0。

        固定长度截断（``truncate_len``）：
          在前缀匹配前先将 session 可见范围限制为不超过 ``truncate_len`` 个 token。
          向上取整到 page 边界，保留完整的 page_ids；Redis 中 ``total_len``
          更新为 ``min(total_len, truncate_len)``，被截掉的页从 psids 反向索引中移除。
          与 ``truncate_mismatch`` 正交：两者可同时使用，``truncate_len`` 先执行。

        截断说明（``truncate_mismatch=True``）：
          - 若 ``matched_count < session 当前页数``，则将 session pages List
            截断到 ``matched_count`` 页，同时更新 ``total_len = matched_count * page_size``。
          - 截断的页从 psids 反向索引中移除当前 session_id。
          - 不影响 page 副本本身（cprov），仅解除 session 对这些 page 的引用。

        Candidate Groups 二次校验（``check_candidate_groups=True``）：
          字面前缀匹配后，逐 page 检查其副本是否满足 candidate_groups 约束
          （即至少有一组所有 layout_id 均有 complete provider 的组）。
          遇到第一个不满足的 page 时，立即停止并将 matched_count 截断到该位置。

          ``candidate_invalid_at`` 字段返回首个不满足约束的 page 在
          matched_page_ids 中的索引（-1 表示全部满足或未启用检查）。

        **并发安全提示**：本函数不内部获取 running 锁。调用方必须在调用本函数之前
        通过 ``acquire_session_running`` 获取 running 锁，调用结束后再释放，以防止：

          - ``truncate_mismatch=True`` 时：在「读 LRANGE → LTRIM」之间有并发追加
            导致截断过多的 TOCTOU 竞争。
          - ``check_candidate_groups=True`` 时：在「检查 cprov → 返回结果」之间
            evict_pages 驱逐 page 副本，导致"检查时 provider 存在、使用时已消失"
            的 TOCTOU 竞争。

        Args:
            param_name:             全局参数名。
            session_id:             session 标识符。
            query_page_ids:         待匹配的 page_id 列表（查询方期望的前缀）。
                                    ``None`` 表示跳过字面前缀比较，直接将 session
                                    全部有效页作为匹配结果，继续 Candidate Groups
                                    二次校验（若启用）。
            truncate_mismatch:      为 True 时，把 session 中不匹配的尾部页截断，
                                    并从对应 page 的 psids 反向索引中移除该 session。
                                    调用前应已在外部持有 running 锁。
            check_candidate_groups: 为 True 时，对字面前缀匹配结果进行 candidate_groups
                                    副本可用性二次校验，遇到第一个不满足约束的 page 时截断。
                                    调用前应已在外部持有 running 锁以防竞争。
            truncate_len:           可选，token 长度上限。非 None 时，在前缀匹配前先将
                                    session 可见页数限制为 ``ceil(truncate_len / page_size)``
                                    页，并将 Redis 中 ``total_len`` 更新为
                                    ``min(total_len, truncate_len)``，被截掉的页从
                                    psids 反向索引中移除。调用前应已持有 running 锁。

        Returns:
            {
              "exists":               bool,       # session 是否存在
              "page_size":            int,
              "total_len":            int,         # 匹配/截断后 session 的 total_len
              "matched_count":        int,         # 最长公共前缀页数（经 candidate 校验后）
              "matched_page_ids":     List[int],   # 匹配到的 page_ids（长度=matched_count）
              "session_page_count":   int,         # 原始 session 页数（截断前）
              "truncated":            bool,        # 是否执行了截断
              "candidate_invalid_at": int,         # 首个不满足 candidate_groups 的页索引
                                                   # -1 表示全部满足或未启用检查
            }
        """
        meta_key  = self._keys.smeta(param_name, session_id)
        pages_key = self._keys.spages(param_name, session_id)

        # 读取 meta + 当前 pages 长度
        pipe = self._r.pipeline(transaction=False)
        pipe.hmget(meta_key, "page_size", "total_len")
        pipe.llen(pages_key)
        resp = pipe.execute()
        meta_vals, cur_len = resp
        page_size_str, total_len_str = meta_vals

        not_found = {
            "exists": False, "page_size": 0, "total_len": 0,
            "matched_count": 0, "matched_page_ids": [],
            "session_page_count": 0, "truncated": False,
            "candidate_invalid_at": -1,
        }
        if page_size_str is None:
            return not_found

        page_size  = int(page_size_str)
        total_len  = int(total_len_str)
        cur_len    = int(cur_len)

        # 刷新 last_access_time
        self._r.hset(meta_key, "last_access_time", time.time())

        if cur_len == 0:
            return {
                "exists": True, "page_size": page_size, "total_len": total_len,
                "matched_count": 0, "matched_page_ids": [],
                "session_page_count": cur_len, "truncated": False,
                "candidate_invalid_at": -1,
            }

        if query_page_ids is not None and not query_page_ids:
            # query_page_ids 为空列表：无需比较，直接返回 matched=0
            return {
                "exists": True, "page_size": page_size, "total_len": total_len,
                "matched_count": 0, "matched_page_ids": [],
                "session_page_count": cur_len, "truncated": False,
                "candidate_invalid_at": -1,
            }

        # ----------------------------------------------------------------
        # truncate_len：在前缀匹配前先将 session 限制到指定 token 长度上限
        # ----------------------------------------------------------------
        if truncate_len is not None and truncate_len < total_len:
            # 向上取整：保留能覆盖 truncate_len 个 token 的最少完整页数
            keep_page_count = math.ceil(truncate_len / page_size) if page_size > 0 else 0
            keep_page_count = max(0, min(keep_page_count, cur_len))
            new_tl = min(total_len, truncate_len)

            # 读取被截掉的 tail（如有），用于清理 psids 反向索引
            tl_tail_raw: List[str] = []
            if keep_page_count < cur_len:
                tl_tail_raw = self._r.lrange(pages_key, keep_page_count, cur_len - 1)

            pipe_tl = self._r.pipeline(transaction=False)
            if keep_page_count == 0:
                pipe_tl.delete(pages_key)
            else:
                pipe_tl.ltrim(pages_key, 0, keep_page_count - 1)
            pipe_tl.hset(meta_key, mapping={
                "total_len":        new_tl,
                "last_access_time": time.time(),
            })
            pipe_tl.expire(meta_key,  self._sess_ttl)
            pipe_tl.expire(pages_key, self._sess_ttl)
            for raw_pid in tl_tail_raw:
                if raw_pid:
                    try:
                        pipe_tl.srem(self._keys.psids(param_name, int(raw_pid)), session_id)
                    except (ValueError, TypeError):
                        pass
            pipe_tl.execute()

            # 更新本地变量，后续匹配基于截断后的状态
            cur_len   = keep_page_count
            total_len = new_tl

            if cur_len == 0:
                return {
                    "exists": True, "page_size": page_size, "total_len": total_len,
                    "matched_count": 0, "matched_page_ids": [],
                    "session_page_count": cur_len, "truncated": True,
                    "candidate_invalid_at": -1,
                }

        # 一次 LRANGE 读取全部 page_ids，避免截断时再读一次
        # 对于大 session（2000+ page），只读 cur_len 页，不做全量反序列化
        raw_all_pages = self._r.lrange(pages_key, 0, cur_len - 1)

        matched_count = 0
        matched_page_ids: List[int] = []
        if query_page_ids is None:
            # ---- None 路径：跳过字面前缀比较，直接以 session 全部有效页作为匹配结果 ----
            # 遇到空占位（""）即停止，保证连续有效前缀语义。
            # 仍需 Candidate Groups 二次校验（若启用）。
            for raw in raw_all_pages:
                if not raw:
                    break  # 空占位后的页不视为有效
                try:
                    matched_page_ids.append(int(raw))
                except (ValueError, TypeError):
                    break
            matched_count = len(matched_page_ids)
        else:
            # ---- 逐页比较，找最长公共前缀 ----
            for i, raw in enumerate(raw_all_pages):
                if i >= len(query_page_ids):
                    break  # query 已用完
                if not raw:            # 空占位（""）视为不匹配
                    break
                try:
                    sess_pid = int(raw)
                except (ValueError, TypeError):
                    break
                if sess_pid != query_page_ids[i]:
                    break
                matched_count += 1
                matched_page_ids.append(sess_pid)

        # ----------------------------------------------------------------
        # Candidate Groups 二次校验
        # ----------------------------------------------------------------
        # 在字面前缀匹配完成后，逐 page 检查 matched_page_ids 中每个 page 是否
        # 满足 candidate_groups 约束（至少一组所有 layout_id 均有 complete provider）。
        # 遇到第一个不满足的 page 时，将 matched_count 截断到该位置。
        #
        # 安全性前提：调用方应在调用本函数前已通过 acquire_session_running 持有
        # running 锁。evict_pages 在 Lua 二次确认中会检测 running key 存在性，
        # 若发现 running key 则跳过驱逐，从而保证"检查 → 返回结果"之间的一致性。
        # ----------------------------------------------------------------
        candidate_invalid_at: int = -1
        if check_candidate_groups and matched_count > 0:
            candidate_groups = self.get_layout_candidate_groups(param_name)
            if candidate_groups:
                # Pipeline 批量查询 (pid, lid) 对 cprov 是否非空。
                # 这里只关心存在性而非具体成员，用 SCARD 比 SMEMBERS 传输更少数据
                # （大集群下 cprov 成员可能非常多）。
                # 去重用 dict 以保持确定性的插入顺序，避免不同 Python 版本/迭代顺序差异。
                pipe_cg = self._r.pipeline(transaction=False)
                cg_query_order: List[Tuple[int, str]] = []
                seen_pid_lid: Dict[Tuple[int, str], None] = {}
                for pid in matched_page_ids:
                    for group in candidate_groups:
                        for lid in group:
                            key = (pid, lid)
                            if key not in seen_pid_lid:
                                seen_pid_lid[key] = None
                                pipe_cg.scard(self._keys.cprov(param_name, pid, lid))
                                cg_query_order.append(key)
                cg_responses = pipe_cg.execute()

                has_prov: Dict[Tuple[int, str], bool] = {}
                for j, (pid, lid) in enumerate(cg_query_order):
                    has_prov[(pid, lid)] = int(cg_responses[j]) > 0

                # 逐 page 判断是否有任意一组 candidate group 完整可用
                for idx, pid in enumerate(matched_page_ids):
                    page_ok = False
                    for group in candidate_groups:
                        if all(has_prov.get((pid, lid), False) for lid in group):
                            page_ok = True
                            break
                    if not page_ok:
                        candidate_invalid_at = idx
                        logger.debug(
                            f"[GM.match_session_prefix] session={session_id} "
                            f"page_id={pid} (idx={idx}) 不满足 candidate_groups，"
                            f"截断 matched_count: {matched_count} → {idx}"
                        )
                        matched_count = idx
                        matched_page_ids = matched_page_ids[:idx]
                        break

        # 是否需要截断
        truncated = False
        new_total_len = total_len
        if truncate_mismatch and matched_count < cur_len:
            # 已有 raw_all_pages，直接从中提取 tail 部分，无需额外 LRANGE
            tail_raw = raw_all_pages[matched_count:]

            pipe2 = self._r.pipeline(transaction=False)
            if matched_count == 0:
                pipe2.delete(pages_key)
                new_total_len = 0
            else:
                pipe2.ltrim(pages_key, 0, matched_count - 1)
                new_total_len = matched_count * page_size
            pipe2.hset(meta_key, mapping={
                "total_len":        new_total_len,
                "last_access_time": time.time(),
            })
            pipe2.expire(meta_key,  self._sess_ttl)
            pipe2.expire(pages_key, self._sess_ttl)
            # 从被截断的 page 的 psids 反向索引中移除该 session_id
            for raw_pid in tail_raw:
                if raw_pid:
                    try:
                        pipe2.srem(self._keys.psids(param_name, int(raw_pid)), session_id)
                    except (ValueError, TypeError):
                        pass
            pipe2.execute()
            truncated = True

        return {
            "exists":               True,
            "page_size":            page_size,
            "total_len":            new_total_len,
            "matched_count":        matched_count,
            "matched_page_ids":     matched_page_ids,
            "session_page_count":   cur_len,
            "truncated":            truncated,
            "candidate_invalid_at": candidate_invalid_at,
        }

    # ---- 2b. 更新/清除 session page_ids ----

    def update_session_pages(
        self,
        param_name: str,
        session_id: str,
        page_size: int,
        page_ids: List[int],
        start_len: int = -1,
        end_len: int = -1,
    ) -> bool:
        """更新 session 的 page_ids。

        ``page_ids`` 非空时：写入对应 page 槽，并以 ``end_len`` 精确更新 total_len。

        - ``start_len == -1``（追加路径）：
            * ``end_len == -1``：全部满页，Lua 内异 HINCRBY +n*page_size，消除并发竞争。
            * ``end_len > 0``：末页不满，total_len = max(old, end_len)。
              ``end_len`` 表示本批追加后的精确 token 上界，必须 ≤ ``len(page_ids) * page_size``。
        - ``start_len >= 0``（覆盖/指定位置路径）：
            * ``end_len == -1``：按满页计算，total_len = max(old, start_len + n*page_size)。
            * ``end_len > 0``：精确值，total_len = max(old, end_len)，支持末页不满。
              ``end_len`` 必须 ≤ ``start_len + len(page_ids) * page_size``。

        ``page_ids`` 为空时：清空 ``[start_len, end_len)`` 范围内的 page 槽。
        - 若 ``start_len == -1`` 且 ``end_len == -1``，则清除整个 session（meta + pages List）。
        - 若 ``end_len`` 覆盖到当前 session 末尾，则 LTRIM 截断列表并更新 total_len。
        - 否则将该范围内的 page 槽置 ""（空占位），total_len 保持不变。

        利用 Redis List 的 LSET / RPUSH / LTRIM 按需更新，避免重写整个列表。

        Args:
            param_name:  全局参数名。
            session_id:  session 标识符。
            page_size:   每页 token 数（首次创建时写入，后续必须一致）。
            page_ids:    要写入的 page_id 列表；空列表表示清空指定范围。
            start_len:   写入/清空范围起始 token 位置，-1 表示追加到末尾（清除时则表示全清）。
            end_len:     写入范围第一个超出的 token 位置（右开区间）。
                         -1 表示按满页推算（清除时表示到末尾）。
                         必须满足: ``end_len <= start_len + len(page_ids) * page_size``。

        Returns:
            True 表示操作成功，False 表示 session 不存在。
        """
        meta_key  = self._keys.smeta(param_name, session_id)
        pages_key = self._keys.spages(param_name, session_id)
        now       = time.time()

        if not page_ids:
            # ---- 清空路径 ----
            if start_len == -1 and end_len == -1:
                # 全清：删除整个 session 的 meta / pages 反向索引。
                # 注意：**不要**删除 _ssubs_key —— subscribers 是请求方 graph_call
                # 当前持有的运行时状态（与 add/remove_session_subscriber 配对管理），
                # 与本次 purge 的页内容无关。误删会导致 publish 后无人收到 preload，
                # 形成 P/D MM 间数据丢失（参考事故：purge_session_pages 触发后
                # _notify_subscribers_preload 看不到 subscribers）。
                raw_all = self._r.lrange(pages_key, 0, -1)
                pipe = self._r.pipeline(transaction=False)
                pipe.delete(meta_key)
                pipe.delete(pages_key)
                # 从各 page_id 的 psids 反向索引中移除该 session
                for raw_pid in raw_all:
                    if raw_pid:
                        try:
                            pipe.srem(self._keys.psids(param_name, int(raw_pid)), session_id)
                        except (ValueError, TypeError):
                            pass
                pipe.execute()
                return True

            # 读取 meta 获取 page_size 和 total_len
            existing = self._r.hmget(meta_key, "page_size", "total_len")
            ex_page_size_str, ex_total_len_str = existing
            if ex_page_size_str is None:
                return False  # session 不存在

            ex_page_size  = int(ex_page_size_str)
            ex_total_len  = int(ex_total_len_str)

            # 确定实际范围
            actual_start = 0      if start_len == -1 else start_len
            actual_end   = ex_total_len if end_len   == -1 else end_len
            page_start_idx = actual_start // ex_page_size
            page_end_idx   = math.ceil(actual_end / ex_page_size)  # exclusive

            cur_len = self._r.llen(pages_key)

            # 先读取待清除范围的当前 page_id 列表，用于清理 psids 反向索引
            rm_start = page_start_idx
            rm_end   = min(page_end_idx, cur_len) - 1  # LRANGE inclusive end
            affected_pids: List[str] = []
            if rm_end >= rm_start:
                affected_pids = self._r.lrange(pages_key, rm_start, rm_end)

            pipe = self._r.pipeline(transaction=False)

            if page_end_idx >= cur_len:
                # 清空覆盖到末尾：截断列表 + 更新 total_len
                if page_start_idx <= 0:
                    # 全部截断
                    pipe.delete(pages_key)
                    pipe.hset(meta_key, mapping={"total_len": 0, "last_access_time": now})
                else:
                    pipe.ltrim(pages_key, 0, page_start_idx - 1)
                    pipe.hset(meta_key, mapping={
                        "total_len": page_start_idx * ex_page_size,
                        "last_access_time": now,
                    })
            else:
                # 仅清空中间槽：置空占位
                for idx in range(page_start_idx, min(page_end_idx, cur_len)):
                    pipe.lset(pages_key, idx, "")
                pipe.hset(meta_key, "last_access_time", now)

            # 从 psids 反向索引中移除该 session_id
            for raw_pid in affected_pids:
                if raw_pid:
                    try:
                        pipe.srem(self._keys.psids(param_name, int(raw_pid)), session_id)
                    except (ValueError, TypeError):
                        pass

            pipe.expire(meta_key,  self._sess_ttl)
            pipe.expire(pages_key, self._sess_ttl)
            pipe.execute()
            return True

        # ---- 写入路径 ----
        if start_len == -1:
            # ---- 追加路径 ----
            # end_len == -1：全部满页，使用 Lua 原子 RPUSH + HINCRBY （消除并发竞争）
            # end_len  > 0：末页不满，传入精确 actual_end_len，Lua 内走 max(old, actual_end_len)
            if end_len != -1 and end_len > len(page_ids) * page_size:
                raise ValueError(
                    f"[GM.update_session_pages] end_len={end_len} 超出 page_ids 能覆盖的最大 token 范围 "
                    f"({len(page_ids)} pages * page_size={page_size} = {len(page_ids) * page_size})"
                )
            # actual_end_len=0 表示满页（Lua 走 HINCRBY 分支）
            actual_end_len_arg = 0 if end_len == -1 else end_len
            pages_csv = ",".join(str(pid) for pid in page_ids)
            psids_keys = [self._keys.psids(param_name, int(pid)) for pid in page_ids]
            result = self._s_session_append(
                keys=[pages_key, meta_key, *psids_keys],
                args=[
                    str(page_size),
                    pages_csv,
                    str(self._sess_ttl),
                    str(int(now)),
                    str(actual_end_len_arg),
                    session_id,
                ],
            )
            if int(result) == -1:
                existing_ps = self._r.hget(meta_key, "page_size")
                raise ValueError(
                    f"page_size 不匹配: 已有 {existing_ps}, 传入 {page_size}"
                )
            return True

        # ---- 指定位置覆盖/部分写入路径：需要先读 meta 确定坐标 ----
        existing = self._r.hmget(meta_key, "page_size", "total_len")
        existing_page_size_str, existing_total_len_str = existing

        if existing_page_size_str is None:
            # 首次创建（start_len >= 0 的首次写）
            if start_len not in (0,):
                logger.warning(
                    f"[GM.update_session_pages] session {session_id} 不存在，"
                    f"start_len={start_len} 非 0，强制从 0 开始"
                )
            actual_start_len = 0
            # end_len 未指定时按满页计算；否则使用调用方传入的精确值
            actual_end_len = len(page_ids) * page_size if end_len == -1 else end_len
        else:
            if int(existing_page_size_str) != page_size:
                raise ValueError(
                    f"page_size 不匹配: 已有 {existing_page_size_str}, 传入 {page_size}"
                )
            actual_start_len = start_len
            actual_end_len   = actual_start_len + len(page_ids) * page_size if end_len == -1 else end_len

        # 校验 end_len 不超出 page_ids 能覆盖的最大范围
        max_end = actual_start_len + len(page_ids) * page_size
        if actual_end_len > max_end:
            raise ValueError(
                f"[GM.update_session_pages] end_len={actual_end_len} 超出 page_ids 能覆盖的最大 token 范围 "
                f"({len(page_ids)} pages * page_size={page_size}, start={actual_start_len}, max_end={max_end})"
            )

        page_start_idx = actual_start_len // page_size
        new_total_len  = max(
            int(existing_total_len_str) if existing_total_len_str else 0,
            actual_end_len,
        )

        cur_len = self._r.llen(pages_key)
        pipe = self._r.pipeline(transaction=False)

        if page_start_idx >= cur_len:
            # 顺序追加（start_len 指定的起始恰好在 list 末尾）
            pipe.rpush(pages_key, *[str(pid) for pid in page_ids])
        else:
            # 覆盖已有索引（重写 or 部分重写）
            for i, pid in enumerate(page_ids):
                idx = page_start_idx + i
                if idx < cur_len:
                    pipe.lset(pages_key, idx, str(pid))
                else:
                    pipe.rpush(pages_key, str(pid))

        pipe.hset(meta_key, mapping={
            "page_size":        page_size,
            "total_len":        new_total_len,
            "last_access_time": now,
        })
        pipe.expire(meta_key,  self._sess_ttl)
        pipe.expire(pages_key, self._sess_ttl)
        # 维护 page→sids 反向索引：每个写入的 page_id 都把 session_id 加进 psids，
        # evict_pages 通过该索引判断 page 是否被某个 running session 持有，进而保护。
        for pid in page_ids:
            sids_key = self._keys.psids(param_name, int(pid))
            pipe.sadd(sids_key, session_id)
            pipe.expire(sids_key, self._sess_ttl)
        pipe.execute()
        return True

    # ---- 2c. Session Running 锁 + 全参数订阅统一生命周期 ----

    def session_global_params_lifecycle(
        self,
        action: str,
        session_id: str,
        owner_id: str,
        param_names: List[str],
        subscribers: List[Dict[str, Any]],
        ttl_ms: Optional[int] = None,
    ) -> bool:
        """一次本地调用处理 running 锁与全部 global-param subscriber。

        ``acquire`` 先获取 session 锁，再为参数与订阅者做笛卡尔积注册；任一订阅
        写入失败会回滚已写订阅并释放锁。``renew`` 只续租锁；``release`` 先批量
        反注册订阅，再释放锁。Role 侧因此每个阶段只需一次 MM RPC。
        """
        if action not in {"acquire", "renew", "release"}:
            raise ValueError(f"unsupported session lifecycle action: {action!r}")
        if not session_id:
            raise ValueError("session_id must not be empty")
        if not owner_id:
            raise ValueError("owner_id must not be empty")

        unique_params = list(dict.fromkeys(p for p in (param_names or []) if p))
        unique_subscribers = []
        seen_subscribers = set()
        for subscriber in subscribers or []:
            normalized = (
                str(subscriber["ip"]),
                int(subscriber["port"]),
                subscriber.get("ipc_path"),
                subscriber.get("role"),
            )
            if normalized not in seen_subscribers:
                seen_subscribers.add(normalized)
                unique_subscribers.append(normalized)

        ttl = ttl_ms if ttl_ms is not None else self._sess_ttl * 1000
        key_ttl = ttl + 60_000
        # running owner field 与 subscriber 使用同一个业务 TTL。running hash 的
        # key_ttl 仅是清理空 Hash 的兜底寿命，不属于锁的有效期，不能传给订阅。
        subscriber_ttl_ms = max(1, int(ttl))
        running_key = self._keys.srunning(session_id)

        def _renew_subscriber_ttl(subscriber_key: str) -> None:
            # 一个 session 可有多个独立 owner，而订阅成员共用一个 Set key。短 TTL
            # owner 不能缩短长 TTL owner 的 key 寿命；新 key 则与当前 owner TTL 精确一致。
            current_ttl_ms = self._r.pttl(subscriber_key)
            self._r.pexpire(
                subscriber_key, max(subscriber_ttl_ms, current_ttl_ms),
            )

        if action == "renew":
            renewed = bool(self._s_running_renew(
                keys=[running_key],
                args=[owner_id, str(ttl), str(key_ttl)],
            ))
            if renewed:
                # renew 同时幂等补回 subscriber member：Role 每轮会重新发现下游 MM，
                # 因而 MM 晚启动或 registry 短暂失败后无需等 running lock 失效即可恢复。
                for param_name in unique_params:
                    subscriber_key = self._keys.ssubs(param_name, session_id)
                    for ip, port, ipc_path, role in unique_subscribers:
                        self._r.sadd(
                            subscriber_key,
                            self._encode_subscriber(
                                ip, port, ipc_path, role, owner_id=owner_id,
                            ),
                        )
                    _renew_subscriber_ttl(subscriber_key)
            return renewed

        if action == "release":
            cleanup_errors = []
            for param_name in unique_params:
                for ip, port, ipc_path, role in unique_subscribers:
                    try:
                        self._r.srem(
                            self._keys.ssubs(param_name, session_id),
                            self._encode_subscriber(
                                ip, port, ipc_path, role, owner_id=owner_id,
                            ),
                        )
                    except Exception as exc:
                        cleanup_errors.append((param_name, ip, port, exc))
                        logger.exception(
                            "remove subscriber failed param=%s session=%s endpoint=%s:%s",
                            param_name, session_id, ip, port,
                        )
            # 无论订阅清理是否部分失败，都必须释放 running owner，避免只能等 TTL。
            released = bool(self._s_running_release(
                keys=[running_key], args=[owner_id],
            ))
            if cleanup_errors:
                raise RuntimeError(
                    f"failed to remove {len(cleanup_errors)} session subscribers"
                ) from cleanup_errors[0][3]
            return released

        self._s_running_acquire(
            keys=[running_key],
            args=[owner_id, str(ttl), str(key_ttl)],
        )
        added = []
        try:
            for param_name in unique_params:
                for ip, port, ipc_path, role in unique_subscribers:
                    subscriber_key = self._keys.ssubs(param_name, session_id)
                    self._r.sadd(
                        subscriber_key,
                        self._encode_subscriber(
                                ip, port, ipc_path, role, owner_id=owner_id,
                            ),
                    )
                    # SADD 成功后立即登记，确保后续 EXPIRE 异常也能被回滚。
                    added.append((param_name, ip, port, ipc_path, role))
                    _renew_subscriber_ttl(subscriber_key)
            return True
        except Exception:
            for param_name, ip, port, ipc_path, role in reversed(added):
                try:
                    self._r.srem(
                        self._keys.ssubs(param_name, session_id),
                        self._encode_subscriber(
                                ip, port, ipc_path, role, owner_id=owner_id,
                            ),
                    )
                except Exception:
                    logger.exception(
                        "rollback subscriber failed param=%s session=%s",
                        param_name, session_id,
                    )
            self._s_running_release(keys=[running_key], args=[owner_id])
            raise

    def is_session_running(self, session_id: str) -> bool:
        """检查 session running 锁是否被任意 owner 持有（清理过期 field 后判断）。"""
        hlen = self._s_running_purge(
            keys=[self._keys.srunning(session_id)],
            args=[],
        )
        return int(hlen) > 0

    # ---- 2d. Session 订阅列表 ----

    @staticmethod
    def _encode_subscriber(
        ip: str,
        port: int,
        ipc_path: Optional[str],
        role: Optional[str] = None,
        owner_id: Optional[str] = None,
    ) -> str:
        # JSON encode so we can carry ipc_path/role alongside (ip, port). The Set
        # member must be byte-identical for srem to match add — sort_keys keeps it
        # stable. role 用于区分同机多角色共用一个 MM (ip,port) 的场景：publisher 按
        # (ip,port,role) 三者判断「自己」，同 (ip,port) 不同 role 仍会收到 preload。
        return json.dumps(
            {
                "ip": ip,
                "port": int(port),
                "ipc_path": ipc_path,
                "role": role,
                **({"owner_id": owner_id} if owner_id is not None else {}),
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    def get_session_subscribers(
        self,
        param_name: str,
        session_id: str,
    ) -> List[Tuple[str, int, Optional[str], Optional[str]]]:
        """返回订阅该 session 的 (ip, port, ipc_path, role) 四元组列表。

        兼容旧版：无 ``role`` 字段的 JSON → role=None；旧版 ``"ip:port"`` 字符串成员
        （rolling restart 期间可能残留）→ ipc_path/role 均视为 None。
        """
        raw = self._r.smembers(self._keys.ssubs(param_name, session_id))
        result: List[Tuple[str, int, Optional[str], Optional[str]]] = []
        seen = set()
        for entry in raw:
            try:
                if entry and entry[0] == "{":
                    obj = json.loads(entry)
                    subscriber = (
                        obj["ip"], int(obj["port"]),
                        obj.get("ipc_path"), obj.get("role"),
                    )
                else:
                    ip, port_str = entry.rsplit(":", 1)
                    subscriber = (ip, int(port_str), None, None)
                # Redis member 带 owner_id 以隔离并发 graph_call；对 publisher 返回时
                # 按 endpoint 去重，避免同一 MM 收到重复 preload 通知。
                if subscriber not in seen:
                    seen.add(subscriber)
                    result.append(subscriber)
            except (ValueError, KeyError, json.JSONDecodeError):
                logger.warning(f"[GM.get_session_subscribers] 格式错误: '{entry}'")
        return result

    # =========================================================================
    # 3. Page 副本管理
    # =========================================================================

    # ---- 3a. 发布 page ----

    @staticmethod
    def _compute_session_page_args(
        page_ids: List[int],
        page_size: int,
        start_len: int,
        end_len: int,
        err_prefix: str,
    ) -> Tuple[int, List[str]]:
        """把 (start_len, end_len) 换算成每个 page 的 (page_idx, page_end_token)。

        供 :meth:`publish_pages_complete` 与批量 complete 发布复用，逻辑与原
        ``publish_pages_complete`` 带 session 路径完全一致：
          * ``start_len == -1``：追加路径，page_idx 全为 "-1"；末页可不满。
          * ``start_len >= 0``：覆盖路径，page_idx 从 ``start_len // page_size`` 起递增。

        Returns:
            ``(base_page_idx, per_page_end_tokens)``，其中 ``per_page_end_tokens[i]``
            即对应 page 的 ``page_end_token`` 字符串（"0" 表示满页追加走 HINCRBY）。
        """
        n = len(page_ids)
        if start_len == -1:
            base_page_idx = -1
            if end_len == -1:
                actual_end_len = 0
            else:
                if end_len > n * page_size:
                    raise ValueError(
                        f"{err_prefix}: end_len={end_len} 超出 page_ids 能覆盖的最大 token 范围 "
                        f"({n} pages * page_size={page_size} = {n * page_size})"
                    )
                actual_end_len = end_len
        else:
            base_page_idx = start_len // page_size
            actual_end_len = (
                start_len + n * page_size if end_len == -1 else end_len
            )
            if actual_end_len > start_len + n * page_size:
                raise ValueError(
                    f"{err_prefix}: end_len={actual_end_len} 超出 page_ids 能覆盖的最大 token 范围 "
                    f"(start={start_len}, {n} pages * page_size={page_size}, "
                    f"max_end={start_len + n * page_size})"
                )

        last_idx = n - 1
        per_page_end_tokens: List[str] = []
        for i in range(n):
            if start_len == -1:
                if actual_end_len == 0 or i < last_idx:
                    per_page_end_tokens.append("0")
                else:
                    per_page_end_tokens.append(str(actual_end_len))
            else:
                if i < last_idx:
                    per_page_end_tokens.append(str((base_page_idx + i + 1) * page_size))
                else:
                    per_page_end_tokens.append(str(actual_end_len))
        return base_page_idx, per_page_end_tokens

    def publish_pages_complete(
        self,
        param_name: str,
        ip: str,
        port: int,
        layout_id: str,
        page_ids: List[int],
        session_id: Optional[str] = None,
        page_size: Optional[int] = None,
        start_len: int = -1,
        end_len: int = -1,
        clear_page_ids: Optional[List[int]] = None,
        session_metadata: Optional[Tuple[str, Any]] = None,
    ) -> None:
        """完整发布：将 ip:port 注册为 page_ids 的完整副本。

        每个 page_id 通过 Pipeline SADD 批量写入：
          1. ip:port 加入 cprov（complete providers）。
          2. layout_id 加入 plids（page 的 layout 索引）。

        可选 session 联动写回（事务性）：
          当传入 ``session_id`` + ``page_size`` 时，每个 page_id 的写副本与
          写 session page List 在同一个 Lua 脚本内完成，保证原子一致性。

        Args:
            param_name:  全局参数名。
            ip, port:    发布副本的 MemoryManager 地址。
            layout_id:   完整 layout 标识。
            page_ids:    要发布的 page_id 列表。
            session_id:  （可选）同步写回的 session 标识符。
            page_size:   （session_id 不为 None 时必填）每页 token 数。
            start_len:   写入范围起始 token 位置；-1 表示追加到当前末尾。
            end_len:     写入范围第一个超出的 token 位置（右开区间）。
                         -1 表示按满页推算（total_len = start_len + n*page_size）。
                         传入非负整数时支持末页不满的精确 total_len。
                         必须满足: ``end_len <= start_len + len(page_ids) * page_size``
                         （start_len==-1 时上界为 ``len(page_ids) * page_size``）。
        """
        if not page_ids:
            return
        clear_ids = list(clear_page_ids or [])
        if len(clear_ids) > len(page_ids):
            raise ValueError("clear_page_ids cannot be longer than page_ids")
        # clear_page_ids is only consumed by the session-write Lua path (it drops
        # a session's reverse reference to a locally removed COW page). Without a
        # session_id the pure-SADD branch would silently ignore it, leaving the
        # stale reference in Redis — reject the meaningless combination loudly.
        if clear_ids and session_id is None:
            raise ValueError(
                "clear_page_ids requires session_id (no-session publish path "
                "cannot clear reverse references)"
            )
        clear_ids.extend([None] * (len(page_ids) - len(clear_ids)))
        ip_port = f"{ip}:{port}"

        if session_id is not None:
            # --- 带 session 写回路径：一个 MULTI/EXEC pipeline 原子提交全部页与 metadata ---
            # total_len 更新完全在 Lua 内部原子完成：
            #   追加满页路径(page_idx==-1, page_end_token==0)：HINCRBY +page_size（消除并发竞争）
            #   追加不满末页路径(page_idx==-1, page_end_token>0)：max(old, page_end_token)
            #   覆盖路径(page_idx>=0)：max(old, page_end_token)（Lua 内原子）
            # Python 端不再需要读取 total_len，消除竞争窗口。
            if page_size is None:
                raise ValueError("publish_pages_complete: session_id 不为 None 时必须提供 page_size")
            meta_key  = self._keys.smeta(param_name, session_id)
            pages_key = self._keys.spages(param_name, session_id)

            base_page_idx, per_page_end_tokens = self._compute_session_page_args(
                page_ids, page_size, start_len, end_len, "publish_pages_complete"
            )

            pub_pipe = self._r.pipeline(transaction=True)
            metadata_namespace = ""
            metadata_json = ""
            if session_metadata is not None:
                metadata_namespace = str(session_metadata[0])
                metadata_json = json.dumps(
                    session_metadata[1], separators=(",", ":"),
                )
            for i, page_id in enumerate(page_ids):
                page_idx_arg = "-1" if start_len == -1 else str(base_page_idx + i)
                page_end_token = per_page_end_tokens[i]
                self._s_page_pub_complete_with_sess(
                    keys=[
                        self._keys.cprov(param_name, page_id, layout_id),  # KEYS[1]
                        self._keys.plids(param_name, page_id),              # KEYS[2]
                        pages_key,                                    # KEYS[3]
                        meta_key,                                     # KEYS[4]
                        self._keys.psids(param_name, page_id),              # KEYS[5]
                    ],
                    args=[
                        ip_port,             # ARGV[1]
                        layout_id,           # ARGV[2]
                        str(page_id),        # ARGV[3]
                        page_idx_arg,        # ARGV[4]
                        str(page_size),      # ARGV[5]
                        str(self._sess_ttl), # ARGV[6]
                        session_id,          # ARGV[7]
                        page_end_token,      # ARGV[8]：0=满页追加走HINCRBY; >0=精确 end token 走 max
                        f"{self._keys.prefix}:page:{param_name}",  # ARGV[9]: 清理旧 COW page 用的 param 级前缀
                        "" if clear_ids[i] is None else str(int(clear_ids[i])),  # ARGV[10]
                        metadata_namespace if i == len(page_ids) - 1 else "", # ARGV[11]
                        metadata_json if i == len(page_ids) - 1 else "",      # ARGV[12]
                    ],
                    client=pub_pipe,
                )
            pub_pipe.execute()
        else:
            # --- 不带 session 写回路径：纯 Pipeline SADD（比 Lua eval 快 3-5×）---
            # cprov 和 plids 的 SADD 均是幂等操作，无需 Lua 原子性保证。
            pub_pipe = self._r.pipeline(transaction=False)
            for page_id in page_ids:
                pub_pipe.sadd(self._keys.cprov(param_name, page_id, layout_id), ip_port)
                pub_pipe.sadd(self._keys.plids(param_name, page_id), layout_id)
            pub_pipe.execute()

        logger.debug(
            f"[GM.publish_pages_complete] param={param_name} lid={layout_id} "
            f"provider={ip_port} count={len(page_ids)}"
            + (f" session={session_id}" if session_id else "")
        )

    def match_global_page_prefix(
        self,
        param_name: str,
        query_page_ids: List[int],
    ) -> Dict[str, Any]:
        """按内容 page_id 匹配全局最长连续可用前缀，不依赖 session 映射。

        ``session -> page_ids`` 只描述某个会话引用了哪些内容页；真正的跨
        session 复用由 ``page_id -> complete providers`` 决定。这里复用
        :meth:`get_page_providers` 的 candidate-group 完整性规则，从第一个无完整
        provider 的页立即停止。此方法只探测可用性，不建立 session 引用，也不
        持有 provider lock；实际 slot 获取仍由紧随其后的 ``match_or_alloc`` 完成。
        """
        page_ids = [int(pid) for pid in (query_page_ids or [])]
        if not page_ids:
            return {
                "matched_count": 0,
                "matched_page_ids": [],
                "candidate_invalid_at": -1,
            }

        providers = self.get_page_providers(
            param_name=param_name,
            page_ids=page_ids,
            acquire_lock=False,
        )
        matched_page_ids: List[int] = []
        invalid_at = -1
        for idx, page_id in enumerate(page_ids):
            if providers.get(page_id) is None:
                invalid_at = idx
                break
            matched_page_ids.append(page_id)
        return {
            "matched_count": len(matched_page_ids),
            "matched_page_ids": matched_page_ids,
            "candidate_invalid_at": invalid_at,
        }

    def get_page_providers(
        self,
        param_name: str,
        page_ids: List[int],
        acquire_lock: bool = False,
        lock_ttl_ms: Optional[int] = None,
        layout_ids: Optional[List[str]] = None,
    ) -> Dict[int, Optional[Dict[str, Any]]]:
        """按 candidate_groups 优先级为每个 page_id 选择最优 provider，并可选锁定副本。

        选择逻辑：
          1. 读取 ``param_name`` 对应的完整 ``candidate_groups``（优先级有序列表）。
             ``layout_ids`` 描述 receiver 自身 layout，仅在无 candidate_groups 的兼容
             路径中限定直接查询；不能用它裁剪 source candidate group 的完整覆盖。
          2. 对每个 page_id，按 candidate_groups 顺序查找第一个「该组所有 layout_id
             在该 page 上均有 complete provider」的组（最优方案）。
          3. 在最优组中，随机选取任意一个公共可用的 ``ip:port`` 作为 provider
             （同一组内多个 layout 均由同一 ip:port 提供时直接选；否则随机选一个
             包含所有必需 layout 的最小公共 provider 集合中的 ip:port）。
          4. 若 ``acquire_lock=True``，对选中组内所有 ``(page_id, lid, ip:port)`` 持有
             引用计数锁，防止该副本在锁持有期间被驱逐。调用方完成使用后须调用
             ``release_page_provider_lock`` 释放。

        Args:
            param_name:   全局参数名。
            page_ids:     要查询的 page_id 列表。
            acquire_lock: 是否对选中的副本加使用锁。
            lock_ttl_ms:  锁 TTL（ms），默认使用 ``prov_lock_default_ttl_ms``。
            layout_ids:   receiver 的可接收 layout_id。存在 candidate_groups 时不参与
                          source 完整覆盖过滤；无 candidate_groups 时用于限定直接查询。

        Returns:
            ``{page_id: {"lid": str, "ip_port": str} | None}``
            None 表示该 page_id 当前无满足候选约束的可用 provider。
        """
        if not page_ids:
            return {}

        # layout_ids 过滤集合（None 表示不限定）
        _filter_lid_set: Optional[Set[str]] = (
            set(layout_ids) if layout_ids is not None else None
        )

        # 步骤 1：读取完整 source 候选分组。layout_ids 是 receiver 侧能力，不能
        # 裁剪能够共同覆盖完整 page 的 source group；否则 receiver 只携带自身 lid
        # 时会把跨 lid / 跨节点的完整 source group 整组误删。
        candidate_groups = self.get_layout_candidate_groups(param_name)

        if not candidate_groups:
            # 无候选约束：每个 page 随机选第一个有 complete provider 的 lid
            pipe = self._r.pipeline(transaction=False)
            for pid in page_ids:
                pipe.smembers(self._keys.plids(param_name, pid))
            lids_list = pipe.execute()

            # 若指定了 layout_ids，则只在该集合内的 lid 中选取
            if _filter_lid_set is not None:
                lids_list = [s & _filter_lid_set for s in lids_list]

            # 批量读取 cprov
            pipe2 = self._r.pipeline(transaction=False)
            order2: List[Tuple[int, str]] = []
            for i, pid in enumerate(page_ids):
                for lid in lids_list[i]:
                    pipe2.smembers(self._keys.cprov(param_name, pid, lid))
                    order2.append((pid, lid))
            resp2 = pipe2.execute()

            cprov_map: Dict[Tuple[int, str], Set[str]] = {}
            for j, (pid, lid) in enumerate(order2):
                cprov_map[(pid, lid)] = set(resp2[j])

            result: Dict[int, Optional[Dict[str, Any]]] = {}
            for i, pid in enumerate(page_ids):
                chosen = None
                for lid in lids_list[i]:
                    provs = list(cprov_map.get((pid, lid), set()))
                    if provs:
                        ip_port = random.choice(provs)
                        chosen = {"lid": lid, "ip_port": ip_port}
                        break
                result[pid] = chosen
        else:
            # 步骤 2：按 candidate_groups 优先级选组
            # Pipeline 批量读取所有候选组 × page_ids 的 cprov
            pipe = self._r.pipeline(transaction=False)
            query_order: List[Tuple[int, str]] = []
            # 收集所有出现的 (pid, lid) 组合（去重）
            pid_lid_set: Set[Tuple[int, str]] = set()
            for pid in page_ids:
                for group in candidate_groups:
                    for lid in group:
                        pid_lid_set.add((pid, lid))
            for pid, lid in pid_lid_set:
                pipe.smembers(self._keys.cprov(param_name, pid, lid))
                query_order.append((pid, lid))
            responses = pipe.execute()

            cprov_map2: Dict[Tuple[int, str], Set[str]] = {}
            for j, (pid, lid) in enumerate(query_order):
                cprov_map2[(pid, lid)] = set(responses[j])

            result = {}
            for pid in page_ids:
                chosen = None
                for group in candidate_groups:
                    # 组是否可满足只取决于「覆盖」：组内每个 lid 至少有一个 provider。
                    # 「是否存在单一公共 provider 同时持有组内所有 lid」只是一个优化偏好
                    # （命中则一次拉取全搞定），不能作为组可满足的必要条件——否则跨节点
                    # TP（各 head 切片 lid 落在不同 rank/机器）会被误判为不可用。
                    #
                    # BUG FIX（跨机 TP）：旧实现把 common(∩provs) 为空直接置
                    # group_ok=False 并 break，导致「各 lid 由不同节点持有」这一正常
                    # 跨节点场景永远选不出 provider（get_page_providers 返回 None）。
                    # 这里把「覆盖」与「公共 provider」拆开：coverage 判定组是否可用；
                    # common 仅在非空时用作单节点优选。
                    common: Optional[Set[str]] = None
                    coverage_ok = True
                    for lid in group:
                        provs = cprov_map2.get((pid, lid), set())
                        if not provs:
                            coverage_ok = False
                            break
                        common = provs if common is None else common & provs
                    if not coverage_ok:
                        continue
                    if common:
                        # 优选：单节点持有组内所有 layout，一次拉取全覆盖。
                        ip_port = random.choice(list(common))
                        chosen = {"lid": group[0], "group": group, "ip_port": ip_port}
                    else:
                        # 跨节点：各 lid 由不同节点持有。选第一个 lid 的 provider 作为
                        # 代表返回；后续 acquire_lock 分支会对组内每个 lid 各自的
                        # provider 分别加锁，_global_params_search_and_copy 也会按
                        # provider 逐 lid 拉取。
                        lid0 = group[0]
                        provs0 = list(cprov_map2.get((pid, lid0), set()))
                        ip_port = random.choice(provs0)
                        chosen = {"lid": lid0, "group": group, "ip_port": ip_port}
                    break
                result[pid] = chosen

        # 步骤 3：可选锁定选中副本
        # 对 group 内所有 lid 都加锁。由于不同 lid 的 provider 可能是不同节点，
        # 每个 lid 需要锁定其各自的 ip:port。
        # 使用 Pipeline 批量发送所有 INCR 命令，压缩竞争窗口（虽然不是全局原子，
        # 但能将窗口从 N×RTT 压缩到约 1×RTT）。
        if acquire_lock:
            ttl = lock_ttl_ms if lock_ttl_ms is not None else self.prov_lock_default_ttl_ms
            lock_pipe = self._r.pipeline(transaction=False)
            lock_tasks: List[Tuple[int, List[Tuple[str, str]]]] = []  # (pid, [(lid, ip_port), ...])
            for pid, info in result.items():
                if info is None:
                    continue
                group = info.get("group")
                if group and len(group) > 1:
                    # 多 lid group：每个 lid 锁定 result 中已选的 ip_port（公共 provider）
                    # 或各 lid 分别随机选一个 provider
                    chosen_ip_port = info["ip_port"]  # 已选公共 provider
                    per_lid_provs: List[Tuple[str, str]] = []
                    for lid in group:
                        lid_provs = cprov_map2.get((pid, lid), set())
                        # 优先用已选公共 ip_port（如果该 lid 也有该 provider）
                        if chosen_ip_port in lid_provs:
                            lock_ip = chosen_ip_port
                        elif lid_provs:
                            lock_ip = random.choice(list(lid_provs))
                        else:
                            continue
                        per_lid_provs.append((lid, lock_ip))
                        self._s_prov_lock_acquire(
                            keys=[self._keys.plock(param_name, pid, lid, lock_ip)],
                            args=[str(ttl)],
                            client=lock_pipe,
                        )
                    lock_tasks.append((pid, per_lid_provs))
                else:
                    # 单 lid 或无 group：使用已选的 ip_port
                    ip_port = info["ip_port"]
                    lid = info["lid"]
                    self._s_prov_lock_acquire(
                        keys=[self._keys.plock(param_name, pid, lid, ip_port)],
                        args=[str(ttl)],
                        client=lock_pipe,
                    )
                    lock_tasks.append((pid, [(lid, ip_port)]))
            lock_pipe.execute()
            # 将 per-lid provider 信息保存到 result，供 release 使用
            for pid, per_lid_provs in lock_tasks:
                if result.get(pid) is not None:
                    result[pid]["locked_lids"] = [lid for lid, _ in per_lid_provs]
                    result[pid]["locked_provs"] = per_lid_provs  # [(lid, ip_port), ...]

        return result

    def release_page_provider_lock(
        self,
        param_name: str,
        page_providers: Dict[int, Optional[Dict[str, Any]]],
        page_ids: Optional[List[int]] = None,
    ) -> None:
        """释放 ``get_page_providers(acquire_lock=True)`` 加的副本使用锁（引用计数 -1）。

        **典型用法（直接传入 get_page_providers 的返回值）**::

            providers = mgr.get_page_providers(param, page_ids, acquire_lock=True)
            # ... 使用副本 ...
            mgr.release_page_provider_lock(param, providers)

        ``page_providers`` 即 ``get_page_providers`` 的返回 dict，类型为
        ``{page_id: {"lid": str, "ip_port": str, "locked_provs": [(lid, ip_port), ...]} | None}``。

        Args:
            param_name:     全局参数名。
            page_providers: ``get_page_providers`` 的完整返回值（值为 None 的 page 自动跳过）。
            page_ids:       可选过滤列表。若指定，只释放其中的 page_id 锁；
                            省略则释放 page_providers 中所有非 None 的条目。
        """
        targets = page_ids if page_ids is not None else list(page_providers.keys())
        pipe = self._r.pipeline(transaction=False)
        for page_id in targets:
            info = page_providers.get(page_id)
            if info is None:
                continue
            # locked_provs 字段存在时（acquire_lock=True 路径写入）以它为准：
            #   - 非空列表：逐条释放每个 (lid, ip_port) 锁
            #   - 空列表：说明本 page 选中的组内无实际加锁的 lid，直接跳过
            # locked_provs 字段不存在（None）时：兼容旧调用路径，退回从 info 读取 lid/ip_port
            sentinel = object()
            locked_provs = info.get("locked_provs", sentinel)
            if locked_provs is sentinel:
                # 兼容旧格式：直接用 info["lid"] / info["ip_port"] 释放
                lock_lid     = info.get("lid")
                lock_ip_port = info.get("ip_port")
                if lock_lid and lock_ip_port:
                    self._s_prov_lock_release(
                        keys=[self._keys.plock(param_name, page_id, lock_lid, lock_ip_port)],
                        args=[],
                        client=pipe,
                    )
            elif locked_provs:
                # 新格式：multi-lid group，每个 (lid, ip_port) 单独 DECR
                for lock_lid, lock_ip_port in locked_provs:
                    self._s_prov_lock_release(
                        keys=[self._keys.plock(param_name, page_id, lock_lid, lock_ip_port)],
                        args=[],
                        client=pipe,
                    )
            # else: locked_provs == []，该 page 未实际加锁，跳过
        pipe.execute()

    # ---- 3b. 驱逐 page ----

    def evict_pages(
        self,
        param_name: str,
        ip: str,
        port: int,
        sorted_page_ids: List[int],
        need_evict_count: int,
        layout_ids: Optional[List[str]] = None,
        *,
        all_or_none: bool = False,
        require_alternate_provider: bool = False,
        validate_only: bool = False,
    ) -> List[int]:
        """按优先级顺序驱逐 page_id（LRU 顺序传入），批量原子执行三层保护。

        保护层 1 — 副本使用锁（plock）：
          ``get_page_providers(acquire_lock=True)`` 会对选中副本加引用计数锁。
          batch Lua 在 validate/commit 同一原子区间检查全部 lock key。
          ``layout_ids=None`` 时从 Redis 读取所有已知 layout_id 进行锁检查；
          否则只检查 layout_ids 指定的 layout 的锁。

        保护层 2 — Session Running 锁：
          Lua 从 page→sids 反向索引原子读取全部关联 session，并检查全部 owner，
          不依赖 Python 预检快照。

        保护层 3 — 活跃 Session 的候选 Layout 完整性：
          page 无活跃 session 时允许删除最后副本，避免单 provider 池永久耗尽；
          page 有活跃 session 时允许删除冗余副本，但删除后必须至少保留一套完整
          candidate group。plock 始终保护正在传输的具体副本。

        Args:
            param_name:       全局参数名。
            ip, port:         要驱逐副本的 MemoryManager 地址。
            sorted_page_ids:  按驱逐优先级排序的候选 page_ids（LRU 在前）。
            need_evict_count: 目标驱逐数量。
            layout_ids:       要驱逐的 layout_id 列表。
                              None 表示检查并驱逐 ip:port 在所有已知 layout 上的副本。
            all_or_none:      True 时全部候选 page 必须同时通过保护校验，
                              否则整批不执行 SREM。严格 offload ACK 应使用此模式。
            require_alternate_provider:
                              即使 page 当前没有 running session，也要求撤销本
                              provider 后仍有一套完整 candidate group。用于无法
                              重算跨 Role KV 的 workload；默认关闭。
            validate_only:    只返回满足同一原子校验的候选，不执行 SREM。用于
                              alternate-provider copy 前筛选；copy 后仍须再次校验
                              并提交。

        Returns:
            成功完成 page 粒度原子驱逐的 page_id 列表。
        """
        if not sorted_page_ids or need_evict_count <= 0:
            return []

        ip_port = f"{ip}:{port}"
        target_lids = list(dict.fromkeys(
            layout_ids if layout_ids is not None
            else self._r.smembers(self._keys.lids(param_name))))
        if not target_lids:
            return []

        live_providers: List[str] = []
        registered_providers: List[str] = []
        if require_alternate_provider:
            if self._query_func is None or self._all_nodes_query_func is None:
                raise RuntimeError(
                    "alternate-provider eviction requires MM liveness discovery"
                )
            try:
                live_providers = sorted({
                    f"{node_ip}:{int(node_port)}"
                    for node_ip, node_port in self._query_func()
                })
                registered_provider_set = {
                    f"{node_ip}:{int(node_port)}"
                    for node_ip, node_port in self._all_nodes_query_func()
                }
            except Exception as exc:
                raise RuntimeError(
                    "failed to query MM liveness for alternate-provider eviction"
                ) from exc

            # The caller is authoritative for its own active provider even if
            # a concurrent registry read briefly misses it.  Lua removes only
            # other rows absent from this snapshot, atomically with validation.
            registered_provider_set.add(ip_port)
            registered_providers = sorted(registered_provider_set)

        target_lids_json = json.dumps(target_lids)
        candidate_page_ids = list(dict.fromkeys(sorted_page_ids))
        if all_or_none and need_evict_count < len(candidate_page_ids):
            raise ValueError(
                "all_or_none eviction quota must cover every candidate page: "
                f"quota={need_evict_count}, candidates={len(candidate_page_ids)}"
            )
        if (all_or_none and len(candidate_page_ids)
                > self._PAGE_EVICT_BATCH_MAX_PAGES):
            raise ValueError(
                "all_or_none eviction batch exceeds the Redis Lua safety cap: "
                f"pages={len(candidate_page_ids)}, "
                f"cap={self._PAGE_EVICT_BATCH_MAX_PAGES}"
            )

        # The allocator path uses a bounded 3x-quota Lua window.  One script
        # skips protected pages and selects at most the remaining quota.  The
        # strict path keeps the callers already-bounded transfer wave in one
        # atomic batch; splitting it would reintroduce partial SREM.
        window_size = (
            len(candidate_page_ids)
            if all_or_none else min(
                max(need_evict_count * 3, 1),
                self._PAGE_EVICT_BATCH_MAX_PAGES,
            )
        )
        evicted: List[int] = []
        for start in range(0, len(candidate_page_ids), window_size):
            if len(evicted) >= need_evict_count:
                break
            window = candidate_page_ids[start:start + window_size]
            remaining_quota = need_evict_count - len(evicted)
            raw_response = self._s_page_evict_batch(
                keys=[self._keys.lcands(param_name)],
                args=[
                    ip_port,
                    param_name,
                    json.dumps([str(pid) for pid in window]),
                    target_lids_json,
                    remaining_quota,
                    int(all_or_none),
                    f"{self._prefix}:running:",
                    f"{self._prefix}:page:",
                    int(require_alternate_provider),
                    int(validate_only),
                    json.dumps(live_providers),
                    json.dumps(registered_providers),
                ],
            )
            response = [int(value) for value in raw_response]
            if len(response) != len(window) + 1:
                raise RuntimeError(
                    "invalid page-evict batch acknowledgement: "
                    f"expected={len(window) + 1}, got={len(response)}"
                )
            aborted = bool(response[0])
            statuses = response[1:]
            if aborted:
                logger.debug(
                    f"[GM.evict_pages] all-or-none batch rejected "
                    f"param={param_name} pages={window} statuses={statuses}"
                )
                return []
            for pid, status in zip(window, statuses):
                if status == 1:
                    evicted.append(pid)
                elif status == -2:
                    logger.debug(
                        f"[GM.evict_pages] page_id={pid} 跳过(plock) "
                        f"param={param_name} lids={target_lids}"
                    )
                elif status == -1:
                    logger.debug(
                        f"[GM.evict_pages] page_id={pid} "
                        f"跳过(需保留完整候选副本) "
                        f"param={param_name} lids={target_lids}"
                    )

        if evicted:
            if validate_only:
                logger.debug(
                    f"[GM.evict_pages] param={param_name} lids={target_lids} "
                    f"provider={ip_port} watermark eligible="
                    f"{len(evicted)}/{need_evict_count}"
                )
            else:
                logger.info(
                    f"[GM.evict_pages] param={param_name} lids={target_lids} "
                    f"provider={ip_port} 驱逐 "
                    f"{len(evicted)}/{need_evict_count} 个 page"
                )
        return evicted

    # ---- 3c. 服务发现清理 ----

    def cleanup_provider_by_ip(
        self,
        ip: str,
        param_names: Optional[List[str]] = None,
        scan_batch: int = 500,
    ) -> int:
        """清除某个 IP 下**所有端口**残留在 cprov 中的副本登记（启动自愈）。

        ── 动机 ───────────────────────────────────────────────────────────────
        部署约定：一机一 MM 一 IP，且 MM 对外 ZMQ 端口每次以 ``port=0`` 动态
        绑定。当前进程尚未 publish 时，本机 IP 在 cprov 中已有的其它端口都属于
        **上一个已退出的进程**。任何请求命中这些残留都会向死端口发送 batch_copy，
        直到 ZMQ 超时才降级。

        本方法在 MM 启动时按 IP（忽略端口）无条件清掉这些残留：不做网络探测，
        仅依据「本机新进程必然换端口」这一确定性事实，故不会误删本进程的合法副本。
        其它机器的存活性仍由原有 TTL / 心跳 + ``_node_watch_tick`` 负责，本方法
        不触碰。

        Args:
            ip:          目标 IP（通常为本机 ``self.ip``）。
            param_names: 限定清理的 param_name 列表；None 时自动 SCAN 全部。
            scan_batch:  每次 SCAN 的 count。

        Returns:
            实际从 cprov 中 SREM 掉的条目数。
        """
        if param_names is None:
            param_names = self._get_all_param_names()
        if not param_names:
            return 0

        removed_count = 0
        for param_name in param_names:
            prefix_len = len(f"{self._prefix}:page:{param_name}:")
            pattern = f"{self._prefix}:page:{param_name}:*:cprov"
            cursor = 0
            while True:
                cursor, keys = self._r.scan(cursor, match=pattern, count=scan_batch)
                if keys:
                    # 每个 cprov 是 Set，成员形如 "ip:port"；先批量读出再筛出
                    # 同 IP（任意端口）的成员，逐 key SREM 掉。
                    smem_pipe = self._r.pipeline(transaction=False)
                    for key in keys:
                        smem_pipe.smembers(key)
                    members_list = smem_pipe.execute()

                    srem_pipe = self._r.pipeline(transaction=False)
                    srem_targets: List[Tuple[Any, int]] = []  # (key, member_count)
                    for key, members in zip(keys, members_list):
                        stale = [
                            m for m in members
                            if m.rsplit(":", 1)[0] == ip
                        ]
                        if stale:
                            srem_pipe.srem(key, *stale)
                            srem_targets.append((key, len(stale)))
                    if srem_targets:
                        srem_results = srem_pipe.execute()
                        removed_count += sum(srem_results)

                        # cprov 被清空的 (page_id, lid) 同步从 plids 索引移除，
                        # 避免 get_page_providers 仍把该 lid 当候选却查到空集合。
                        scard_pipe = self._r.pipeline(transaction=False)
                        for key, _ in srem_targets:
                            scard_pipe.scard(key)
                        scard_results = scard_pipe.execute()

                        plids_pipe = self._r.pipeline(transaction=False)
                        has_cleanup = False
                        for (key, _), c_count in zip(srem_targets, scard_results):
                            if c_count == 0:
                                suffix = key[prefix_len:]      # "{page_id}:{lid}:cprov"
                                parts = suffix.rsplit(":", 2)   # [page_id, lid, cprov]
                                if len(parts) == 3:
                                    try:
                                        pid = int(parts[0])
                                        plids_pipe.srem(
                                            self._keys.plids(param_name, pid), parts[1]
                                        )
                                        has_cleanup = True
                                    except (ValueError, TypeError):
                                        pass
                        if has_cleanup:
                            plids_pipe.execute()

                if cursor == 0:
                    break

        for param_name in param_names:
            self.rebuild_active_layout_candidate_groups(param_name)

        logger.warning(
            f"[GM.cleanup_provider_by_ip] ip={ip} "
            f"清除残留副本 {removed_count} 条 over {len(param_names)} param(s)"
        )
        return removed_count

    def cleanup_provider_by_ip_except_ports(
        self,
        ip: str,
        keep_ports: Set[int],
        param_names: Optional[List[str]] = None,
        scan_batch: int = 500,
    ) -> int:
        """删除 ``ip`` 上不属于活 MM 端口白名单的陈旧 provider。

        launch v2 允许同一台机器部署多个命名 MM，不能像
        :meth:`cleanup_provider_by_ip` 一样清空该 IP 的全部 provider。本方法
        仅移除 ``ip:port`` 中 ``port`` 不在 ``keep_ports`` 的成员，用于进程
        重启后清理动态端口遗留的 cprov，同时保留同机其它活 MM 的页面。
        """
        keep_ports = {int(port) for port in keep_ports}
        if param_names is None:
            param_names = self._get_all_param_names()
        if not param_names:
            return 0

        removed_count = 0
        for param_name in param_names:
            prefix_len = len(f"{self._prefix}:page:{param_name}:")
            pattern = f"{self._prefix}:page:{param_name}:*:cprov"
            cursor = 0
            while True:
                cursor, keys = self._r.scan(cursor, match=pattern, count=scan_batch)
                if keys:
                    smem_pipe = self._r.pipeline(transaction=False)
                    for key in keys:
                        smem_pipe.smembers(key)
                    members_list = smem_pipe.execute()

                    srem_pipe = self._r.pipeline(transaction=False)
                    srem_targets: List[Tuple[Any, int]] = []
                    for key, members in zip(keys, members_list):
                        stale = []
                        for member in members:
                            try:
                                member_ip, member_port = member.rsplit(":", 1)
                                if member_ip == ip and int(member_port) not in keep_ports:
                                    stale.append(member)
                            except (ValueError, TypeError):
                                # Do not modify malformed records here: this helper is scoped
                                # to one local IP and must never delete another node's data.
                                logger.warning(
                                    f"[GM.cleanup_provider_by_ip_except_ports] "
                                    f"skip malformed provider record: {member!r}"
                                )
                        if stale:
                            srem_pipe.srem(key, *stale)
                            srem_targets.append((key, len(stale)))
                    if srem_targets:
                        removed_count += sum(srem_pipe.execute())

                        scard_pipe = self._r.pipeline(transaction=False)
                        for key, _ in srem_targets:
                            scard_pipe.scard(key)
                        scard_results = scard_pipe.execute()

                        plids_pipe = self._r.pipeline(transaction=False)
                        has_cleanup = False
                        for (key, _), c_count in zip(srem_targets, scard_results):
                            if c_count != 0:
                                continue
                            suffix = key[prefix_len:]
                            parts = suffix.rsplit(":", 2)
                            if len(parts) != 3:
                                continue
                            try:
                                plids_pipe.srem(
                                    self._keys.plids(param_name, int(parts[0])), parts[1]
                                )
                                has_cleanup = True
                            except (ValueError, TypeError):
                                continue
                        if has_cleanup:
                            plids_pipe.execute()
                if cursor == 0:
                    break

        for param_name in param_names:
            self.rebuild_active_layout_candidate_groups(param_name)
        logger.warning(
            f"[GM.cleanup_provider_by_ip_except_ports] ip={ip} "
            f"keep_ports={sorted(keep_ports)} removed={removed_count} "
            f"over {len(param_names)} param(s)"
        )
        return removed_count

    def cleanup_dead_node(
        self,
        param_name: str,
        ip: str,
        port: int,
        layout_ids: Optional[List[str]] = None,
        scan_batch: int = 500,
    ) -> int:
        """清理已下线节点 ip:port 的所有副本信息。

        设计为批量 Pipeline 操作，减少网络开销。

        Args:
            param_name:    全局参数名。
            ip, port:      已下线节点地址。
            layout_ids:    若指定，仅清理这些 layout_id 下的副本；
                           否则通过 Redis SCAN 自动发现所有相关 key。
            scan_batch:    每次 SCAN 的 count 参数。

        Returns:
            清理的副本 key 数量。
        """
        ip_port = f"{ip}:{port}"
        removed_count = 0

        if layout_ids is not None:
            # 已知 layout_ids，直接通过 SCAN 找对应 cprov key
            patterns = []
            for lid in layout_ids:
                patterns.append(f"{self._prefix}:page:{param_name}:*:{lid}:cprov")
        else:
            patterns = [
                f"{self._prefix}:page:{param_name}:*:cprov",
            ]

        # key 格式：gpmm:page:{param}:{page_id}:{lid}:cprov
        # 从 key 中解析 (page_id, lid) 以便后续清理 plids
        prefix_len = len(f"{self._prefix}:page:{param_name}:")

        for pattern in patterns:
            cursor = 0
            while True:
                cursor, keys = self._r.scan(cursor, match=pattern, count=scan_batch)
                if not keys:
                    if cursor == 0:
                        break
                    continue

                # 批量 SREM
                pipe = self._r.pipeline(transaction=False)
                for key in keys:
                    pipe.srem(key, ip_port)
                srem_results = pipe.execute()
                removed_count += sum(1 for r in srem_results if r)

                # 对 SREM 成功的 key，检查是否需要清理 plids
                cprov_keys_to_check = []
                for key, removed in zip(keys, srem_results):
                    if removed:
                        cprov_keys_to_check.append(key)

                if cprov_keys_to_check:
                    # 批量查 SCARD(cprov)
                    pipe2 = self._r.pipeline(transaction=False)
                    for key in cprov_keys_to_check:
                        pipe2.scard(key)
                    scard_results = pipe2.execute()

                    pipe3 = self._r.pipeline(transaction=False)
                    has_cleanup = False
                    for i, key in enumerate(cprov_keys_to_check):
                        c_count = scard_results[i]
                        if c_count == 0:
                            # cprov 已空：从 key 名解析 (page_id, lid)
                            # key = gpmm:page:{param}:{page_id}:{lid}:cprov
                            suffix = key[prefix_len:]          # "{page_id}:{lid}:cprov"
                            parts = suffix.rsplit(":", 2)       # ["{page_id}", "{lid}", "cprov"]
                            if len(parts) == 3:
                                try:
                                    pid_str, lid = parts[0], parts[1]
                                    pid = int(pid_str)
                                    # 从 plids 移除该 lid
                                    pipe3.srem(self._keys.plids(param_name, pid), lid)
                                    has_cleanup = True
                                except (ValueError, TypeError):
                                    pass
                    if has_cleanup:
                        pipe3.execute()

                if cursor == 0:
                    break

        # Layout definitions are immutable and intentionally retained.  Candidate
        # groups, however, must stop requiring layouts whose last provider has gone.
        # Recompute from active cprov entries after cleanup so a historical layout
        # cannot keep every subsequent prefix match at candidate_invalid_at=0.
        self.rebuild_active_layout_candidate_groups(param_name)

        logger.info(
            f"[GM.cleanup_dead_node] param={param_name} node={ip_port} "
            f"清理副本 {removed_count} 条"
        )
        return removed_count

    def cleanup_dead_nodes_batch(
        self,
        dead_nodes: List[Tuple[str, int]],
        param_names: List[str],
        scan_batch: int = 500,
    ) -> Dict[str, int]:
        """批量清理多个下线节点在多个 param_name 下的副本（服务发现回调）。

        Returns:
            ``{ip:port: removed_count}``
        """
        result: Dict[str, int] = {}
        for ip, port in dead_nodes:
            ip_port = f"{ip}:{port}"
            total = 0
            for param_name in param_names:
                total += self.cleanup_dead_node(param_name, ip, port, scan_batch=scan_batch)
            result[ip_port] = total
        return result

    # =========================================================================
    # 4. 生命周期管理（节点监测 + 死节点自动清理）
    # =========================================================================

    def start(self) -> None:
        """启动后台节点监测线程。

        同时需要 ``query_func``（存活节点）与 ``all_nodes_query_func``（全量
        注册节点）才会真正启动监测；任一缺失时为空操作，便于测试场景或旧代码
        不启用服务发现也能正常工作。重复调用无副作用。
        """
        if self._query_func is None or self._all_nodes_query_func is None:
            logger.debug(
                "[GM.start] query_func 或 all_nodes_query_func 未设置，"
                "跳过节点监测线程启动"
            )
            return
        if self._running:
            logger.warning("[GM.start] 节点监测线程已在运行，忽略重复启动")
            return

        self._running = True
        self._watch_stop_event.clear()

        # 启动时立即执行一次 tick：覆盖「本进程启动前就已下线、但遗留副本仍在
        # Redis」的场景。没有这一步时新启动的 MM 要等到第一次轮询才会清理，
        # 而此时可能已有请求走到残留 cprov 上导致读取到脏 total_len。
        try:
            self._node_watch_tick()
        except Exception as e:
            logger.warning(
                f"[GM.start] 启动时立即执行节点清理失败，将由后台线程重试: {e}"
            )

        self._watch_thread = threading.Thread(
            target=self._node_watch_loop,
            daemon=True,
            name="GlobalParamsMetaManager-NodeWatch",
        )
        self._watch_thread.start()
        logger.info(
            f"[GM.start] 节点监测线程已启动，轮询间隔 {self._node_watch_interval * 1000:.0f} ms"
        )

    def stop(self) -> None:
        """停止后台节点监测线程。

        会等待线程退出（最多 2 秒），安全地关闭资源。
        """
        if not self._running:
            return
        self._running = False
        self._watch_stop_event.set()
        if self._watch_thread is not None:
            self._watch_thread.join(timeout=2.0)
            self._watch_thread = None
        logger.info("[GM.stop] 节点监测线程已停止")

    def _node_watch_loop(self) -> None:
        """后台节点监测主循环。

        逻辑（``dead = all - alive`` Redis 侧直接计算）：
          1. 调用 ``_all_nodes_query_func()`` 获取全量注册过的实例集合。
          2. 调用 ``_query_func()`` 获取当前存活实例集合。
          3. 差集得到死节点，对每个 (dead_node, param_name) 组合独立竞争细
             粒度分布式锁，抢到即执行 ``cleanup_dead_node``。
          4. 对某个死节点的所有 param_name 都完成清理后，调用
             ``_remove_all_node_func`` 将其从 all-index 中移除，避免下一轮重
             复清理。
        """
        while self._running:
            try:
                self._node_watch_tick()
            except Exception as e:
                logger.error(f"[GM._node_watch_loop] 轮询异常: {e}", exc_info=True)
            # 使用 Event.wait 替代 sleep，以便 stop() 可立即唤醒线程
            self._watch_stop_event.wait(timeout=self._node_watch_interval)
            self._watch_stop_event.clear()

    def _node_watch_tick(self) -> None:
        """单次节点状态对比与清理：``dead = all - alive`` 从 Redis 两侧直接计算。

        没有本地快照，允许新启动的 MM 也能识别历史死节点。
        all_nodes_query_func / query_func 任一缺失即视为监测未启用。
        """
        if self._query_func is None or self._all_nodes_query_func is None:
            return

        # --- 步骤 1：查询存活节点与全量节点 ---
        try:
            alive_list: List[Tuple[str, int]] = self._query_func()
            all_list: List[Tuple[str, int]]   = self._all_nodes_query_func()
        except Exception as e:
            logger.warning(f"[GM._node_watch_tick] 查询节点列表失败，本轮跳过: {e}")
            return

        alive_set: Set[str] = {f"{ip}:{port}" for ip, port in alive_list}
        all_set:   Set[str] = {f"{ip}:{port}" for ip, port in all_list}
        missing_set: Set[str] = all_set - alive_set

        # --- 防抖：连续 miss 累计达到阈值才判死 ---
        # 节点本拍重新出现在 alive 中（或已不在 all 中）则清零计数，避免一次
        # GIL 阻塞 / 心跳抖动就触发破坏性 cleanup_dead_node 抹掉在飞副本。
        for node in list(self._miss_count.keys()):
            if node not in missing_set:
                del self._miss_count[node]
        for node in missing_set:
            self._miss_count[node] = self._miss_count.get(node, 0) + 1

        dead_set: Set[str] = {
            node for node in missing_set
            if self._miss_count[node] >= self._miss_threshold
        }

        if missing_set and not dead_set:
            logger.debug(
                f"[GM._node_watch_tick] 节点缺席但未达判死阈值"
                f"（grace={self._node_watch_grace:.1f}s, threshold={self._miss_threshold} 拍）: "
                f"{ {n: self._miss_count[n] for n in sorted(missing_set)} }"
            )

        if not dead_set:
            return

        # 进入判死后清零，避免下一轮立即重复判死同一节点
        for node in dead_set:
            self._miss_count.pop(node, None)

        logger.warning(
            f"[GM._node_watch_tick] 检测到下线节点（连续缺席 ≥ {self._miss_threshold} 拍 / "
            f"{self._node_watch_grace:.1f}s）: {sorted(dead_set)}"
        )

        # --- 步骤 2：解析死节点 ip:port ---
        dead_nodes: List[Tuple[str, int]] = []
        for entry in dead_set:
            try:
                ip, port_str = entry.rsplit(":", 1)
                dead_nodes.append((ip, int(port_str)))
            except ValueError:
                logger.warning(f"[GM._node_watch_tick] 无法解析节点地址: '{entry}'")

        # --- 步骤 3：分布式细粒度抢占式清理 ---
        # 从 Redis 扫描当前所有已注册的 param_name。即便为空也要尝试移除
        # all-index 中的死节点（可能此前 cleanup 都已完成）。
        param_names = self._get_all_param_names()

        for ip, port in dead_nodes:
            ip_port = f"{ip}:{port}"
            # 记录该节点下每个 param_name 的清理是否被本进程成功处理。
            # 只有「本进程抢到所有锁 & 所有清理成功」时才从 all-index 中移除，
            # 否则交给下一轮或其他竞争者处理，避免过早删除导致清理缺失。
            fully_owned_and_cleaned = True
            for param_name in param_names:
                # 仅当 stop() 显式触发时才中断循环；tick 也可以由 start() 在
                # _running 变 True 之前、或由测试直接调用时执行，因此不能用
                # _running 作退出信号。
                if self._watch_stop_event.is_set():
                    return
                lock_key = self._keys.cleanup_lock(ip_port, param_name)
                acquired = bool(self._s_cleanup_lock_acquire(
                    keys=[lock_key],
                    args=[self._cleanup_lock_owner, str(self._cleanup_lock_ttl_ms)],
                ))
                if not acquired:
                    logger.debug(
                        f"[GM._node_watch_tick] 清理锁已被占用，跳过 "
                        f"node={ip_port} param={param_name}"
                    )
                    # 其他进程在处理这一对组合，由它负责最终 SREM。
                    fully_owned_and_cleaned = False
                    continue
                try:
                    removed = self.cleanup_dead_node(param_name, ip, port)
                    logger.info(
                        f"[GM._node_watch_tick] cleanup_dead_node "
                        f"param={param_name} node={ip_port} removed={removed}"
                    )
                except Exception as e:
                    logger.error(
                        f"[GM._node_watch_tick] cleanup_dead_node 失败 "
                        f"param={param_name} node={ip_port}: {e}",
                        exc_info=True,
                    )
                    fully_owned_and_cleaned = False
                finally:
                    # 仅 owner 可释放，防止 TTL 到期后被其他机器误删
                    self._s_cleanup_lock_release(
                        keys=[lock_key],
                        args=[self._cleanup_lock_owner],
                    )

            # --- 步骤 3.5：清理订阅者集合中的死节点条目 ---
            # 与 cprov 清理用同一把分布式锁机制,但使用 sentinel param_name
            # "__subs__" 避免与 layout 同名冲突。即便没有 cprov 副本要清理,
            # 这一步也要走(死节点可能只是订阅者,从未发布过 page)。
            subs_lock_key = self._keys.cleanup_lock(ip_port, "__subs__")
            subs_acquired = bool(self._s_cleanup_lock_acquire(
                keys=[subs_lock_key],
                args=[self._cleanup_lock_owner, str(self._cleanup_lock_ttl_ms)],
            ))
            if subs_acquired:
                try:
                    removed_subs = self.cleanup_dead_subscribers(ip, port)
                    logger.info(
                        f"[GM._node_watch_tick] cleanup_dead_subscribers "
                        f"node={ip_port} removed_members={removed_subs}"
                    )
                except Exception as e:
                    logger.error(
                        f"[GM._node_watch_tick] cleanup_dead_subscribers 失败 "
                        f"node={ip_port}: {e}",
                        exc_info=True,
                    )
                    # 订阅者清理失败不阻塞 all-index SREM:订阅者残留只是性能
                    # 隐患(notify 会 5s 超时),不影响功能正确性。下一轮检测到
                    # 同一死节点(若仍在 all-index 中)会重试。但本轮 fully_owned
                    # 必须置 False,以便保留死节点在 all-index 中触发重试。
                    fully_owned_and_cleaned = False
                finally:
                    self._s_cleanup_lock_release(
                        keys=[subs_lock_key],
                        args=[self._cleanup_lock_owner],
                    )
            else:
                # 其他进程抢到了订阅清理锁,本进程不再重复扫一遍。本轮
                # all-index SREM 让给那个进程做(避免本轮 SREM 后,该进程
                # 在下一轮拿不到死节点了)。
                logger.debug(
                    f"[GM._node_watch_tick] subs 清理锁已被占用,跳过 node={ip_port}"
                )
                fully_owned_and_cleaned = False

            # --- 步骤 4：清理完成后从 all-index 中移除 ---
            # 条件：本进程包揽了该节点的所有 (param_name) 清理（或 param_names
            # 为空，即无残留副本可清）。否则留给下一轮。
            if fully_owned_and_cleaned and self._remove_all_node_func is not None:
                try:
                    ok = self._remove_all_node_func(ip, port)
                    logger.info(
                        f"[GM._node_watch_tick] all-index SREM node={ip_port} "
                        f"→ {'removed' if ok else 'absent'}"
                    )
                except Exception as e:
                    logger.error(
                        f"[GM._node_watch_tick] all-index SREM 失败 "
                        f"node={ip_port}: {e}",
                        exc_info=True,
                    )

    def cleanup_dead_subscribers(
        self,
        ip: str,
        port: int,
        scan_batch: int = 200,
    ) -> int:
        """清理所有 session 订阅集合中已下线节点 ``ip:port`` 的成员。

        ── 动机 ─────────────────────────────────────────────────────────────
        ``add_session_subscriber`` 把订阅者写到 ``gpmm:sess:{param}:{sid}:subs``
        的 Redis Set 里;若订阅者进程异常退出 (没机会调 ``remove_session_subscriber``),
        条目会一直挂在 Set 里直到 session 整体过期。每次发布方 publish 触发
        ``_notify_subscribers_preload`` 时都会向死节点发一次 ZMQ TCP 通知,
        每条阻塞 ~5s 才超时,严重时阻塞主流程。

        本方法配合 ``_node_watch_tick`` 的 ``dead = all - alive`` 检测使用:
        发现死节点后,按 ip:port 把所有 subs Set 里的对应成员 SREM 掉,杜绝
        后续的 stale notify。

        ── 实现 ─────────────────────────────────────────────────────────────
        - 编码格式两种都要兼容: 新版 JSON (``{"ip":...,"port":...,"ipc_path":...}``)
          + 旧版字符串 (``"ip:port"``)。匹配时只看 (ip, port),与 ipc_path 无关。
        - 通过 SCAN ``gpmm:sess:*:*:subs`` 模式遍历所有订阅集合;每命中一个
          Set 就 SMEMBERS → 逐条比对 → 批量 SREM。
        - 调用方应在外层通过当前 keyspace 的 cleanup lock 加锁，
          避免多进程重复清理同一节点。

        Args:
            ip, port:    已下线节点地址。
            scan_batch:  Redis SCAN 每批返回的 key 数量。

        Returns:
            被 SREM 移除的订阅者成员总数 (跨所有 session/param)。
        """
        ip_port_old = f"{ip}:{port}"
        target_port = int(port)
        removed_total = 0
        scanned_keys = 0
        affected_sets = 0

        pattern = f"{self._prefix}:sess:*:*:subs"
        cursor = 0
        while True:
            cursor, keys = self._r.scan(cursor, match=pattern, count=scan_batch)
            scanned_keys += len(keys)
            for sub_key in keys:
                try:
                    members = self._r.smembers(sub_key)
                except Exception as e:
                    logger.warning(
                        f"[GM.cleanup_dead_subscribers] SMEMBERS 失败 key={sub_key}: {e}"
                    )
                    continue

                to_remove: List[str] = []
                for m in members:
                    try:
                        if m and m[0] == "{":
                            obj = json.loads(m)
                            if obj.get("ip") == ip and int(obj.get("port", -1)) == target_port:
                                to_remove.append(m)
                        else:
                            # 旧版 "ip:port" 字符串成员
                            if m == ip_port_old:
                                to_remove.append(m)
                    except (ValueError, KeyError, json.JSONDecodeError) as e:
                        logger.debug(
                            f"[GM.cleanup_dead_subscribers] 跳过格式异常成员 "
                            f"key={sub_key} member={m!r}: {e}"
                        )
                        continue

                if to_remove:
                    try:
                        n = self._r.srem(sub_key, *to_remove)
                        removed_total += int(n)
                        if n:
                            affected_sets += 1
                            logger.info(
                                f"[GM.cleanup_dead_subscribers] SREM key={sub_key} "
                                f"removed={n} (dead_node={ip_port_old})"
                            )
                    except Exception as e:
                        logger.warning(
                            f"[GM.cleanup_dead_subscribers] SREM 失败 "
                            f"key={sub_key}: {e}"
                        )

            if cursor == 0:
                break

        if removed_total or scanned_keys:
            logger.info(
                f"[GM.cleanup_dead_subscribers] done node={ip_port_old} "
                f"scanned_subs_keys={scanned_keys} affected_sets={affected_sets} "
                f"removed_members={removed_total}"
            )
        return removed_total

    def _get_all_param_names(self, scan_batch: int = 200) -> List[str]:
        """通过扫描 ``gpmm:layout:*:ids`` 发现 Redis 中所有已注册的 param_name。

        利用 ``_lids_key`` 的 key 格式 ``gpmm:layout:{param}:ids``
        解析出 param_name 段，去重后返回。

        Returns:
            当前 Redis 中存在的 param_name 列表（顺序不保证，已去重）。
        """
        prefix = f"{self._prefix}:layout:"
        suffix = ":ids"
        pattern = f"{prefix}*{suffix}"
        seen: Set[str] = set()
        cursor = 0
        while True:
            cursor, keys = self._r.scan(cursor, match=pattern, count=scan_batch)
            for key in keys:
                # key = gpmm:layout:{param}:ids
                inner = key[len(prefix):]   # "{param}:ids"
                if inner.endswith(suffix):
                    param = inner[: -len(suffix)]
                    if param:
                        seen.add(param)
            if cursor == 0:
                break
        return list(seen)
