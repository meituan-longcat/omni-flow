"""KV-pool 同步屏障（actor 端工具）。

用于解决"layer co-locate / 共卡部署"下的剩余显存评估不一致问题：
多 role 部署在同一张物理 GPU 上时，加载权重的速率不同；先到 ``mem_get_info()``
的 role 看到的 free HBM 偏大，会超分配 KV pool。

调用方式::

    from omni_flow.compute_flow.utils.kv_pool_barrier import wait

    # 在 role 进程内：模型权重加载完成后、调用 mem_get_info / 算 kv_pool_size 之前
    wait()

    # 之后再做 KV pool 评估
    free, total = torch.cuda.mem_get_info(...)

参与该 barrier 的 role 集合由 launch driver 在启动时根据 graph 上
``Role(needs_kv_pool_barrier=True)`` 标记 + ``resource.yaml`` 推算出的
layout 反推得到，并通过环境变量 ``OMNI_FLOW_KV_BARRIERS`` 注入到 actor。

无标记或独占 device 时，环境变量缺失，``wait()`` 立即返回（向后兼容）。
"""

from __future__ import annotations

import os
import json
import math
import threading
import time
from collections.abc import Mapping
from typing import List, Optional, Tuple

from omni_flow.utils import logging
from omni_flow.compute_flow.defaults import (
    ENV_KV_BARRIERS,
    ENV_KV_CAPACITY_GROUPS,
    ENV_KV_SYNC_EXPECTED_AUTO,
    ENV_REDIS_DB,
    ENV_REDIS_HOST,
    ENV_REDIS_PASSWORD,
    ENV_REDIS_PORT,
    KV_BARRIER_ABORT_KEY_TTL_S,
    KV_BARRIER_DEFAULT_POLL_INTERVAL_S as _DEFAULT_POLL_INTERVAL,
    KV_BARRIER_DEFAULT_TIMEOUT_S as _DEFAULT_TIMEOUT,
    KV_BARRIER_MAX_CONSECUTIVE_REDIS_ERRORS,
)

logger = logging.getLogger("omni_flow.kv_pool_barrier")


def resolve_kv_sync_expected(environ: Optional[Mapping[str, str]] = None) -> int:
    """Return the launch-planned member count for KV page negotiation.

    ``OMNI_FLOW_KV_SYNC_EXPECTED_AUTO`` is authoritative.  Older launchers only
    inject the device barrier descriptions, so their largest expected count is
    retained as a compatibility fallback.  Malformed authoritative metadata is
    rejected: silently treating a co-located deployment as a single member can
    finalize an oversized shared pool.
    """

    values = os.environ if environ is None else environ
    raw_auto = str(values.get(ENV_KV_SYNC_EXPECTED_AUTO, "")).strip()
    if raw_auto:
        try:
            expected = int(raw_auto)
        except ValueError as exc:
            raise ValueError(
                f"{ENV_KV_SYNC_EXPECTED_AUTO} must be an integer"
            ) from exc
        if expected < 1:
            raise ValueError(
                f"{ENV_KV_SYNC_EXPECTED_AUTO} must be positive"
            )
        return expected

    expected = 1
    for _name, member_count in _parse_barriers(
        str(values.get(ENV_KV_BARRIERS, ""))
    ):
        if member_count < 1:
            raise ValueError("KV barrier expected count must be positive")
        expected = max(expected, member_count)
    return expected


def _parse_barriers(env_value: str) -> List[Tuple[str, int]]:
    """解析 OMNI_FLOW_KV_BARRIERS 环境变量值为 [(name, expected), ...]。

    格式：``name1:expected1;name2:expected2`` 分号分隔。
    """
    if not env_value:
        return []
    out: List[Tuple[str, int]] = []
    for piece in env_value.split(";"):
        piece = piece.strip()
        if not piece:
            continue
        # name 中含 ':'（barrier 名字本身就是冒号分隔的 namespace），
        # 用 rsplit 拆出末尾 expected 即可。
        try:
            name, exp_str = piece.rsplit(":", 1)
            expected = int(exp_str)
        except ValueError as exc:
            raise ValueError(f"无法解析 barrier 描述 '{piece}'") from exc
        if not name or expected < 1:
            raise ValueError(
                f"barrier 描述必须包含非空 name 和正数 expected: '{piece}'"
            )
        out.append((name, expected))
    return out


def _for_device(groups: List[Tuple[str, int]], device_id: int | None):
    if device_id is None:
        return groups
    offsets = os.environ.get("OMNI_FLOW_KV_LOCAL_DEVICE_IDS", "")
    if offsets:
        local_to_bundle = [int(part) for part in offsets.split(",")]
        if device_id < 0 or device_id >= len(local_to_bundle):
            raise ValueError(f"KV local device {device_id} has no bundle mapping")
        device_id = local_to_bundle[device_id]
    selected = []
    for name, expected in groups:
        try:
            planned_device = int(name.rsplit(":", 2)[-2])
        except (ValueError, IndexError) as exc:
            raise ValueError(f"KV group has no device identity: {name}") from exc
        if planned_device == device_id:
            selected.append((name, expected))
    return selected


def _build_redis_client(redis_client=None):
    """创建/复用 Redis 客户端。

    优先级：函数参数 redis_client > 环境变量 (__OMNI_FLOW_REDIS_*)。
    """
    if redis_client is not None:
        return redis_client
    from omni_flow.control_flow import native
    from omni_flow.utils.redis_management.deployment import resolve_connection_config
    host = os.environ.get(ENV_REDIS_HOST, "127.0.0.1")
    port = int(os.environ.get(ENV_REDIS_PORT, "6379"))
    db = int(os.environ.get(ENV_REDIS_DB, "0"))
    password = os.environ.get(ENV_REDIS_PASSWORD) or None
    connection = resolve_connection_config(
        os.environ, host=host, port=port, db=db, password=password
    )
    return native().NativeRedisStartupClient(connection)


def abort(
    reason: str = "startup aborted",
    *,
    barriers: Optional[List[str]] = None,
    redis_client=None,
    device_id: int | None = None,
) -> None:
    """Broadcast a fail-fast abort sentinel so peer ranks exit barrier/capacity waits immediately."""
    names: List[str] = list(barriers or [])
    if not names:
        names.extend(
            name
            for name, _ in _for_device(
                _parse_barriers(os.environ.get(ENV_KV_BARRIERS, "")), device_id
            )
        )
        names.extend(
            name
            for name, _ in _for_device(
                _parse_barriers(os.environ.get(ENV_KV_CAPACITY_GROUPS, "")), device_id
            )
        )
    if not names:
        return
    try:
        rc = _build_redis_client(redis_client)
    except Exception:
        return
    payload = str(reason or "startup aborted")
    for name in dict.fromkeys(names):
        abort_key = f"{name}:abort"
        try:
            rc.set(abort_key, payload)
            try:
                rc.expire(abort_key, KV_BARRIER_ABORT_KEY_TTL_S)
            except Exception:
                pass
        except Exception:
            pass


def _read_abort_reason(rc, name: str) -> Optional[str]:
    try:
        raw = rc.get(f"{name}:abort")
    except Exception:
        return None
    if not raw:
        return None
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)


def _sleep(interval_s: float, stop_event: Optional[threading.Event]) -> None:
    if stop_event is not None:
        stop_event.wait(interval_s)
    else:
        time.sleep(interval_s)


def wait(
    timeout: float = _DEFAULT_TIMEOUT,
    poll_interval: float = _DEFAULT_POLL_INTERVAL,
    redis_client=None,
    count: int = 1,
    device_id: int | None = None,
    stop_event: Optional[threading.Event] = None,
) -> None:
    """阻塞直到所有同 device 同步组成员到达本调用点。

    实现：对每个 barrier name 执行 ``INCR count``（``INCRBY``），然后轮询 ``GET``
    直到达到 expected。barrier name 由 launch driver 拼入 epoch 串，避免历史
    残留计数干扰。

    ``count`` 让调用方决定本次 wait 提交几次抵达事件：
      * **sglang.srt 子进程**（每 TP rank 一个 ``mp.Process(spawn)``）每次只
        代表自己一个 rank 抵达 → 传 ``count=1``（默认）。
      * **主 actor 进程**若直接调 wait（不再 spawn 子进程，由它一次代表整组
        rank 抵达）→ 传 ``count=tp_size``。
    planner 端的 ``expected`` 与本字段对齐：每成员在该 device 上贡献的 incr 数
    之和。

    向后兼容：环境变量缺失或为空时立即返回，不做任何 Redis 调用。

    Args:
        timeout:        单次 wait 的最大等待时间（秒），默认 600。
        poll_interval:  GET 轮询间隔（秒），默认 1.0。
        redis_client:   测试用 mock；不传时由环境变量构建。
        count:          本次 wait 在每个 barrier 上 INCR 的步长，默认 1。
                        必须 ≥ 1。

    Raises:
        TimeoutError: 超过 ``timeout`` 仍未达成。
    """
    if count < 1:
        raise ValueError(f"kv_pool_barrier.wait: count must be >= 1, got {count}")
    barriers = _for_device(
        _parse_barriers(os.environ.get(ENV_KV_BARRIERS, "")), device_id
    )
    if not barriers:
        return

    rc = _build_redis_client(redis_client)
    role_tag = os.environ.get("OMNI_FLOW_ACTOR_NAME", "?")

    # 1. 各 barrier 计数 +count，记录我抵达的时刻
    for name, expected in barriers:
        try:
            arrived = rc.incrby(name, count)
            # 给 key 设 TTL（24h），避免 Redis 长期堆积
            try:
                rc.expire(name, 24 * 3600)
            except Exception:
                pass
            logger.info(
                f"[kv_barrier] arrive name={name} expected={expected} "
                f"arrived={arrived} count={count} role={role_tag}"
            )
        except Exception as e:
            # This barrier protects the subsequent free-HBM measurement.  A
            # best-effort skip can make one role size its pool before peers
            # finish loading weights and overcommit the device, so fail closed.
            raise RuntimeError(
                f"[kv_barrier] INCRBY {count} failed for {name}"
            ) from e

    # 2. 轮询直到所有 barrier 都到齐
    deadline = time.monotonic() + timeout
    pending = list(barriers)
    consecutive_errors = 0
    while pending:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("[kv_barrier] wait cancelled by stop_event")
        if time.monotonic() >= deadline:
            still_short: List[str] = []
            for name, expected in pending:
                try:
                    cur = int(rc.get(name) or 0)
                except Exception:
                    cur = -1
                still_short.append(f"{name}({cur}/{expected})")
            raise TimeoutError(
                f"[kv_barrier] timeout after {timeout}s; not yet ready: "
                + ", ".join(still_short)
            )

        next_pending: List[Tuple[str, int]] = []
        for name, expected in pending:
            abort_reason = _read_abort_reason(rc, name)
            if abort_reason is not None:
                raise RuntimeError(f"[kv_barrier] aborted for {name}: {abort_reason}")
            try:
                cur = int(rc.get(name) or 0)
                consecutive_errors = 0
            except Exception as e:
                consecutive_errors += 1
                logger.warning(f"[kv_barrier] GET {name} failed: {e}; retry")
                if consecutive_errors >= KV_BARRIER_MAX_CONSECUTIVE_REDIS_ERRORS:
                    raise RuntimeError(
                        f"[kv_barrier] exceeded {KV_BARRIER_MAX_CONSECUTIVE_REDIS_ERRORS} consecutive Redis errors for {name}: {e}"
                    ) from e
                next_pending.append((name, expected))
                continue
            if cur < expected:
                next_pending.append((name, expected))
        pending = next_pending
        if pending:
            _sleep(poll_interval, stop_event)

    logger.info(
        f"[kv_barrier] all {len(barriers)} barrier(s) reached for role={role_tag}"
    )


def _relative_spread(values: list[float]) -> float:
    return (max(values) - min(values)) / max(values) if values else 0.0


def _calculate_capacity(submissions: list[dict], member_id: str) -> int:
    """Calculate one device's KV capacities from a complete set of proposals."""
    if not submissions or len({item["member_id"] for item in submissions}) != len(submissions):
        raise ValueError("KV capacity submissions must contain distinct members")
    free_values = []
    pools: dict[str, list[dict]] = {}
    for item in submissions:
        free = item["free_bytes"]
        cell = item["bytes_per_token"]
        fraction = item["mem_fraction_static"]
        reserve = item["reserve_bytes"]
        share = item.get("token_share")
        if (isinstance(free, bool) or not isinstance(free, int) or free <= 0
                or isinstance(cell, bool) or not isinstance(cell, int) or cell <= 0
                or not isinstance(fraction, (float, int)) or not math.isfinite(fraction)
                or not 0 < fraction < 1
                or isinstance(reserve, bool) or not isinstance(reserve, int)
                or reserve < 0
                or (share is not None and (
                    isinstance(share, bool) or not isinstance(share, (float, int))
                    or not math.isfinite(share) or share <= 0))):
            raise ValueError("invalid KV capacity submission")
        free_values.append(free)
        pools.setdefault(item["pool_id"], []).append(item)
    if _relative_spread(free_values) > 0.10:
        logger.warning(
            "[kv_capacity] post-load free HBM differs by over 10%%: "
            "min=%d max=%d; using minimum", min(free_values), max(free_values)
        )
    total_values = [item.get("device_total_bytes") for item in submissions]
    if any(value is not None for value in total_values):
        if (any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in total_values) or len(set(total_values)) != 1
                or max(free_values) > total_values[0]):
            raise ValueError("KV capacity members disagree on physical device memory")
    safe_free = min(free_values)
    fractions = [item["mem_fraction_static"] for item in submissions]
    if _relative_spread(fractions) > 0.10:
        logger.warning(
            "[kv_capacity] mem_fraction_static differs by over 10%%: "
            "min=%s max=%s; summing each role's activation reserve",
            min(fractions), max(fractions),
        )
    # The adapter derives each runtime reserve from physical device memory,
    # independently of weight-loading order. Every colocated role can run
    # simultaneously, so those reserves add. Physical KV pools, in contrast,
    # appear only once in the per-token denominator.
    budget = safe_free - sum(item["reserve_bytes"] for item in submissions)
    pool_shares = {}
    for pool_id, members in pools.items():
        shares = {float(item.get("token_share") or 1.0) for item in members}
        if len(shares) != 1:
            raise ValueError(f"KV pool {pool_id} has inconsistent token shares")
        pool_shares[pool_id] = shares.pop()
    denominator = sum(
        pool_shares[pool_id] * max(item["bytes_per_token"] for item in members)
        for pool_id, members in pools.items()
    )
    common_tokens = int(budget // denominator)
    while True:
        capacity_by_pool = {
            pool_id: int(common_tokens * pool_shares[pool_id])
            for pool_id in pools
        }
        allocated = sum(
            capacity_by_pool[pool_id]
            * max(item["bytes_per_token"] for item in members)
            for pool_id, members in pools.items()
        )
        if allocated <= budget or common_tokens <= 0:
            break
        common_tokens -= 1
    if any(capacity <= 0 for capacity in capacity_by_pool.values()):
        raise ValueError(
            "co-located KV budget cannot fit one token for every pool: "
            f"free_bytes={safe_free}, reserve_bytes={safe_free - budget}, "
            f"budget_bytes={budget}, members={len(submissions)}, pools={len(pools)}, "
            f"weighted_bytes_per_token={denominator}"
        )
    for item in submissions:
        if item["member_id"] == member_id:
            return capacity_by_pool[item["pool_id"]]
    raise ValueError(f"KV capacity member {member_id} was not submitted")


def device_capacity_group(device_id: int | None):
    """Resolve this startup participant's deployment/device capacity quorum."""
    groups = _for_device(
        _parse_barriers(os.environ.get(ENV_KV_CAPACITY_GROUPS, "")), device_id
    )
    if not groups:
        return None
    if len(groups) != 1:
        raise RuntimeError("one KV rank must belong to exactly one device capacity group")
    return groups[0]


def negotiate_device_capacity(
    *, member_id: str, pool_id: str, free_bytes: int,
    bytes_per_token: int, mem_fraction_static: float, reserve_bytes: int,
    token_share: float | None = None,
    device_total_bytes: int | None = None,
    timeout: float = _DEFAULT_TIMEOUT, poll_interval: float = _DEFAULT_POLL_INTERVAL,
    redis_client=None, device_id: int | None = None,
    stop_event: Optional[threading.Event] = None,
) -> int | None:
    """Submit capacity inputs and wait for every KV owner on this device.

    Returns None if the launcher did not plan a co-located capacity group.
    Every caller computes from the same complete Redis hash before allocating.
    """
    group = device_capacity_group(device_id)
    if group is None:
        return None
    name, expected = group
    if not member_id or not pool_id:
        raise ValueError("KV capacity member and pool identities must be non-empty")
    rc = _build_redis_client(redis_client)
    key = f"{name}:proposals"
    proposal = json.dumps(dict(
        member_id=member_id, pool_id=pool_id, free_bytes=free_bytes,
        bytes_per_token=bytes_per_token,
        mem_fraction_static=mem_fraction_static, reserve_bytes=reserve_bytes,
        token_share=token_share, device_total_bytes=device_total_bytes,
    ), sort_keys=True)
    if not rc.hsetnx(key, member_id, proposal):
        old = rc.hget(key, member_id)
        if isinstance(old, bytes):
            old = old.decode()
        if old != proposal:
            raise RuntimeError(f"KV capacity member {member_id} submitted conflicting data")
    rc.expire(key, 24 * 3600)
    deadline = time.monotonic() + timeout
    consecutive_errors = 0
    while True:
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError(f"KV capacity negotiation aborted by stop_event for {name}")
        abort_reason = _read_abort_reason(rc, name)
        if abort_reason is not None:
            raise RuntimeError(f"KV capacity group {name} aborted: {abort_reason}")
        try:
            values = rc.hgetall(key)
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            if consecutive_errors >= KV_BARRIER_MAX_CONSECUTIVE_REDIS_ERRORS:
                raise RuntimeError(
                    f"KV capacity group {name} exceeded {KV_BARRIER_MAX_CONSECUTIVE_REDIS_ERRORS} consecutive Redis errors: {exc}"
                ) from exc
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"KV capacity group {name} timed out after Redis errors: {exc}"
                ) from exc
            _sleep(poll_interval, stop_event)
            continue
        if len(values) > expected:
            raise RuntimeError(f"KV capacity group {name} received more than {expected} members")
        if len(values) == expected:
            submissions = [json.loads(v) for v in values.values()]
            capacity = _calculate_capacity(submissions, member_id)
            logger.info(
                "[kv_capacity] group=%s member=%s pool=%s members=%d "
                "min_free_bytes=%d bytes_per_token=%d final_tokens=%d",
                name, member_id, pool_id, expected,
                min(item["free_bytes"] for item in submissions),
                bytes_per_token, capacity,
            )
            return capacity
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"KV capacity group {name} timed out: {len(values)}/{expected} submitted"
            )
        _sleep(poll_interval, stop_event)
