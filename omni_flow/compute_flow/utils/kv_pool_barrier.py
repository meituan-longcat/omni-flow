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
import time
from collections.abc import Mapping
from typing import List, Optional, Tuple

from omni_flow.utils import logging

logger = logging.getLogger("omni_flow.kv_pool_barrier")


ENV_KV_BARRIERS = "OMNI_FLOW_KV_BARRIERS"
ENV_KV_SYNC_EXPECTED_AUTO = "OMNI_FLOW_KV_SYNC_EXPECTED_AUTO"
ENV_REDIS_HOST = "__OMNI_FLOW_REDIS_HOST__"
ENV_REDIS_PORT = "__OMNI_FLOW_REDIS_PORT__"
ENV_REDIS_DB = "__OMNI_FLOW_REDIS_DB__"
ENV_REDIS_PASSWORD = "__OMNI_FLOW_REDIS_PASSWORD__"  # 可选

_DEFAULT_TIMEOUT = 600.0
_DEFAULT_POLL_INTERVAL = 1.0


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


def _build_redis_client(redis_client=None):
    """创建/复用 Redis 客户端。

    优先级：函数参数 redis_client > 环境变量 (__OMNI_FLOW_REDIS_*)。
    """
    if redis_client is not None:
        return redis_client
    import redis as _redis

    host = os.environ.get(ENV_REDIS_HOST, "127.0.0.1")
    port = int(os.environ.get(ENV_REDIS_PORT, "6379"))
    db = int(os.environ.get(ENV_REDIS_DB, "0"))
    password = os.environ.get(ENV_REDIS_PASSWORD) or None
    return _redis.Redis(
        host=host, port=port, db=db, password=password,
        socket_timeout=5.0, socket_connect_timeout=5.0,
    )


def wait(
    timeout: float = _DEFAULT_TIMEOUT,
    poll_interval: float = _DEFAULT_POLL_INTERVAL,
    redis_client=None,
    count: int = 1,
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
    barriers = _parse_barriers(os.environ.get(ENV_KV_BARRIERS, ""))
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
    deadline = time.time() + timeout
    pending = list(barriers)
    while pending:
        if time.time() >= deadline:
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
            try:
                cur = int(rc.get(name) or 0)
            except Exception as e:
                logger.warning(f"[kv_barrier] GET {name} failed: {e}; retry")
                next_pending.append((name, expected))
                continue
            if cur < expected:
                next_pending.append((name, expected))
        pending = next_pending
        if pending:
            time.sleep(poll_interval)

    logger.info(
        f"[kv_barrier] all {len(barriers)} barrier(s) reached for role={role_tag}"
    )
