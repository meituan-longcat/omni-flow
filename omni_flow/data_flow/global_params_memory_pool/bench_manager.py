"""
GlobalParamsMetaManager 并发压力测试（全流程）
================================================

场景设定
--------
- 64 个并发 Worker（线程），模拟 64 个客户端节点
- 每个 Worker 拥有 32 768 个 page_id（``PAGE_POOL``）
- 其中 20% = 6 554 个是全局共享 page（所有 Worker 都有，可复用）
- 每个 Worker 的 session 最多追加到 2 048 个 page
- 全流程：register_layout → set_layout_candidate_groups → publish_pages_complete
         → match_session_prefix → get_page_providers(+acquire_lock)
         → release_page_provider_lock → evict_pages → cleanup_dead_node

运行方法::

    # 确保 Redis 在 TEST_REDIS_PORT 端口（默认 16379）
    ~/bin/redis-server --port 16379 --daemonize yes
    python bench_global_params_meta_manager.py

可通过环境变量调节参数::

    BENCH_CONCURRENCY=64  BENCH_PAGE_POOL=32768  BENCH_SESSION_MAX_PAGES=2048
    BENCH_SHARED_RATIO=0.2  BENCH_PUBLISH_BATCH=256  BENCH_EVICT_BATCH=128
    TEST_REDIS_HOST=127.0.0.1  TEST_REDIS_PORT=16379
"""

from __future__ import annotations

import os
import sys
import time
import uuid
import random
import threading
import statistics
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../"))

from omni_flow.data_flow.global_params_memory_pool.global_params_meta_manager import (
    GlobalParamsMetaManager,
)

# ===========================================================================
# 基准参数（可通过环境变量覆盖）
# ===========================================================================
REDIS_HOST          = os.environ.get("TEST_REDIS_HOST",          "127.0.0.1")
REDIS_PORT          = int(os.environ.get("TEST_REDIS_PORT",       "16379"))
CONCURRENCY         = int(os.environ.get("BENCH_CONCURRENCY",     "64"))
PAGE_POOL           = int(os.environ.get("BENCH_PAGE_POOL",       "32768"))
SESSION_MAX_PAGES   = int(os.environ.get("BENCH_SESSION_MAX_PAGES","2048"))
SHARED_RATIO        = float(os.environ.get("BENCH_SHARED_RATIO",  "0.2"))
PUBLISH_BATCH       = int(os.environ.get("BENCH_PUBLISH_BATCH",   "256"))
EVICT_BATCH         = int(os.environ.get("BENCH_EVICT_BATCH",     "128"))
PARAM_NAME          = "bench_param"
PAGE_SIZE           = 16   # tokens/page（布局单元，仅元数据）

# ===========================================================================
# 公共 layout 参数
# ===========================================================================
_LAYOUT_KW = dict(
    sub_names_list=[["layer0", "layer1"]],
    page_count=8,
    page_size=PAGE_SIZE,
    mid_shape=(4, 8),
    slice_names_list=[["q", "k", "v"]],
    post_shape=(2,),
    dtype="float16",
)


# ===========================================================================
# 每个 Worker 的统计
# ===========================================================================
@dataclass
class WorkerStats:
    worker_id:         int
    # 耗时（ms）
    publish_ms:        float = 0.0
    prefix_match_ms:   float = 0.0
    get_providers_ms:  float = 0.0
    release_lock_ms:   float = 0.0
    evict_ms:          float = 0.0
    # 操作量
    pages_published:   int   = 0
    pages_evicted:     int   = 0
    session_pages:     int   = 0
    providers_locked:  int   = 0
    error:             Optional[str] = None


# ===========================================================================
# 辅助：把 ip 构造为 "10.W.x.x" 格式（Worker 专属 ip:port）
# ===========================================================================
def _worker_ip_port(worker_id: int) -> Tuple[str, int]:
    a = (worker_id >> 8) & 0xFF
    b = worker_id & 0xFF
    return f"10.{a}.{b}.1", 7000 + worker_id


# ===========================================================================
# 全局共享 page_ids（20%，所有 Worker 都有）
# ===========================================================================
SHARED_PAGE_COUNT  = int(PAGE_POOL * SHARED_RATIO)
SHARED_PAGE_IDS    = list(range(0, SHARED_PAGE_COUNT))          # 0 .. SHARED-1
PRIVATE_PAGE_START = SHARED_PAGE_COUNT                           # SHARED .. PAGE_POOL-1

def _worker_private_pages(worker_id: int) -> List[int]:
    """每个 Worker 的私有 page_ids（不与其他 Worker 重叠）。"""
    base = PRIVATE_PAGE_START + worker_id * (PAGE_POOL - SHARED_PAGE_COUNT) // CONCURRENCY
    count = (PAGE_POOL - SHARED_PAGE_COUNT) // CONCURRENCY
    return list(range(base, base + count))


# ===========================================================================
# Worker 全流程
# ===========================================================================
def _run_worker(
    worker_id:    int,
    mgr:          GlobalParamsMetaManager,
    layout_id:    str,
    stats:        WorkerStats,
    barrier:      threading.Barrier,
) -> None:
    ip, port     = _worker_ip_port(worker_id)
    session_id   = f"bench-sess-{worker_id}-{uuid.uuid4().hex[:8]}"
    private_pages = _worker_private_pages(worker_id)

    # Worker 拥有的完整 page 池 = 共享 + 私有
    all_pages = SHARED_PAGE_IDS + private_pages   # 顺序：shared 在前

    try:
        # ----------------------------------------------------------------
        # 1. 等所有 Worker 就绪后同时开始
        # ----------------------------------------------------------------
        barrier.wait()

        # ----------------------------------------------------------------
        # 2. Publish pages_complete（分批，每批 PUBLISH_BATCH 个 page）
        # ----------------------------------------------------------------
        t0 = time.perf_counter()
        for batch_start in range(0, len(all_pages), PUBLISH_BATCH):
            batch = all_pages[batch_start: batch_start + PUBLISH_BATCH]
            mgr.publish_pages_complete(
                PARAM_NAME, ip, port, layout_id, batch,
            )
        stats.publish_ms     = (time.perf_counter() - t0) * 1000
        stats.pages_published = len(all_pages)

        # ----------------------------------------------------------------
        # 3. 向 session 追加 page_ids，直到 SESSION_MAX_PAGES
        #    模拟推理：先写共享 page，再写私有 page
        # ----------------------------------------------------------------
        session_page_ids: List[int] = []

        # 写共享 page（每个 Worker 都写前 min(shared, SESSION_MAX_PAGES//2) 个）
        shared_in_session = min(SHARED_PAGE_COUNT, SESSION_MAX_PAGES // 2)
        session_page_ids.extend(SHARED_PAGE_IDS[:shared_in_session])

        # 写私有 page，补满 SESSION_MAX_PAGES
        private_in_session = SESSION_MAX_PAGES - shared_in_session
        session_page_ids.extend(private_pages[:private_in_session])

        # 分批追加（每批不超过 PUBLISH_BATCH 个 page）
        for batch_start in range(0, len(session_page_ids), PUBLISH_BATCH):
            batch = session_page_ids[batch_start: batch_start + PUBLISH_BATCH]
            mgr.update_session_pages(PARAM_NAME, session_id, PAGE_SIZE, batch)
        stats.session_pages = len(session_page_ids)

        # ----------------------------------------------------------------
        # 4. match_session_prefix：用 session 的前半段做前缀匹配
        # ----------------------------------------------------------------
        half = session_page_ids[: len(session_page_ids) // 2]
        # 末尾一个故意改成不存在的 page，触发截断路径
        query_ids = half[:-1] + [999_999_999]
        t0 = time.perf_counter()
        mgr.match_session_prefix(
            PARAM_NAME, session_id, query_ids,
            truncate_mismatch=True,
        )
        stats.prefix_match_ms = (time.perf_counter() - t0) * 1000

        # ----------------------------------------------------------------
        # 5. get_page_providers + acquire_lock（取前 64 个 page）
        # ----------------------------------------------------------------
        query_page_ids = session_page_ids[:64]
        t0 = time.perf_counter()
        providers = mgr.get_page_providers(PARAM_NAME, query_page_ids, acquire_lock=True)
        stats.get_providers_ms = (time.perf_counter() - t0) * 1000
        stats.providers_locked = sum(1 for v in providers.values() if v is not None)

        # ----------------------------------------------------------------
        # 6. release_page_provider_lock（新简化 API）
        # ----------------------------------------------------------------
        t0 = time.perf_counter()
        mgr.release_page_provider_lock(PARAM_NAME, providers)
        stats.release_lock_ms = (time.perf_counter() - t0) * 1000

        # ----------------------------------------------------------------
        # 7. evict_pages：LRU 顺序（私有 page 优先驱逐）
        #    需要另一个 Worker 的副本在才不会被保护层 3 挡住；
        #    这里只对私有 page 驱逐（不与共享 page 冲突）
        # ----------------------------------------------------------------
        # 为了让驱逐通过保护层3，需要先让一个"备用 provider"也拥有私有 page
        # 用 worker 0 的 ip 额外 publish 当前 worker 私有 page（模拟副本）
        backup_ip, backup_port = _worker_ip_port(0)
        if worker_id != 0 and private_pages:
            mgr.publish_pages_complete(
                PARAM_NAME, backup_ip, backup_port, layout_id,
                private_pages[:EVICT_BATCH],
            )

        evict_candidates = list(reversed(private_pages[:EVICT_BATCH * 4]))
        t0 = time.perf_counter()
        evicted = mgr.evict_pages(
            PARAM_NAME, ip, port,
            evict_candidates,
            need_evict_count=EVICT_BATCH,
            layout_ids=[layout_id],
        )
        stats.evict_ms     = (time.perf_counter() - t0) * 1000
        stats.pages_evicted = len(evicted)

    except Exception as exc:
        import traceback
        stats.error = traceback.format_exc()


# ===========================================================================
# 主函数
# ===========================================================================
def main() -> None:
    print("=" * 70)
    print("GlobalParamsMetaManager 并发压力测试")
    print("=" * 70)
    print(f"  Redis:             {REDIS_HOST}:{REDIS_PORT}")
    print(f"  并发 Worker:       {CONCURRENCY}")
    print(f"  每 Worker page池:  {PAGE_POOL:,}  (共享 {SHARED_PAGE_COUNT:,} + 私有 {PAGE_POOL - SHARED_PAGE_COUNT:,})")
    print(f"  Session 最大 page: {SESSION_MAX_PAGES:,}")
    print(f"  发布批次大小:      {PUBLISH_BATCH}")
    print(f"  驱逐批次大小:      {EVICT_BATCH}")
    print()

    # ---- 1. 初始化 mgr（共享同一连接池）----
    mgr = GlobalParamsMetaManager(
        redis_host=REDIS_HOST,
        redis_port=REDIS_PORT,
        session_expire_second=300.0,
    )

    # ---- 2. 清理上一次残留数据 ----
    r = mgr._r
    cursor = 0
    while True:
        cursor, keys = r.scan(cursor, match=f"gpmm:*{PARAM_NAME}*", count=500)
        if keys:
            r.delete(*keys)
        if cursor == 0:
            break
    print("  Redis 数据已清理\n")

    # ---- 3. 注册 layout & candidate groups（全局一次） ----
    layout_id = mgr.register_layout(PARAM_NAME, **_LAYOUT_KW)
    mgr.set_layout_candidate_groups(PARAM_NAME, [[layout_id]])
    print(f"  layout_id = {layout_id}\n")

    # ---- 4. 创建 Worker 统计容器 & 同步屏障 ----
    all_stats: List[WorkerStats] = [WorkerStats(i) for i in range(CONCURRENCY)]
    barrier = threading.Barrier(CONCURRENCY)

    # ---- 5. 启动所有线程 ----
    threads = [
        threading.Thread(
            target=_run_worker,
            args=(i, mgr, layout_id, all_stats[i], barrier),
            daemon=True,
        )
        for i in range(CONCURRENCY)
    ]

    wall_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_ms = (time.perf_counter() - wall_start) * 1000

    # ---- 6. 汇总结果 ----
    errors = [(s.worker_id, s.error) for s in all_stats if s.error]
    ok_stats = [s for s in all_stats if not s.error]

    print("=" * 70)
    print(f"总耗时（Wall）: {wall_ms:.1f} ms  ({wall_ms/1000:.2f} s)")
    print(f"成功 Worker:    {len(ok_stats)} / {CONCURRENCY}")
    if errors:
        print(f"失败 Worker:    {len(errors)}")
        for wid, err in errors[:3]:
            print(f"  Worker {wid} 错误:\n{err[:300]}")
    print()

    def _col(name: str, key: str, unit: str = "ms"):
        vals = [getattr(s, key) for s in ok_stats]
        if not vals:
            return
        p50  = statistics.median(vals)
        p95  = sorted(vals)[int(len(vals) * 0.95)]
        p99  = sorted(vals)[int(len(vals) * 0.99)]
        avg  = sum(vals) / len(vals)
        mn   = min(vals)
        mx   = max(vals)
        print(
            f"  {name:<26}  avg={avg:8.1f}{unit}  "
            f"p50={p50:8.1f}  p95={p95:8.1f}  p99={p99:8.1f}  "
            f"min={mn:8.1f}  max={mx:8.1f}"
        )

    print("各阶段延迟分布（单 Worker 耗时）:")
    _col("publish_pages_complete",   "publish_ms")
    _col("match_session_prefix",     "prefix_match_ms")
    _col("get_page_providers+lock",  "get_providers_ms")
    _col("release_page_provider_lock","release_lock_ms")
    _col("evict_pages",              "evict_ms")
    print()

    total_published = sum(s.pages_published for s in ok_stats)
    total_evicted   = sum(s.pages_evicted   for s in ok_stats)
    total_locked    = sum(s.providers_locked for s in ok_stats)
    total_session   = sum(s.session_pages    for s in ok_stats)

    print("操作量汇总:")
    print(f"  总 publish  page 次数: {total_published:,}")
    print(f"  总 session  page 数:   {total_session:,}")
    print(f"  总锁定      provider:  {total_locked:,}")
    print(f"  总 evict    page 数:   {total_evicted:,}")
    pub_throughput = total_published / (wall_ms / 1000) if wall_ms > 0 else 0
    print(f"  publish 吞吐:          {pub_throughput:,.0f} pages/sec")
    print()

    # ---- 7. 性能瓶颈分析 ----
    if ok_stats:
        avg_publish = sum(s.publish_ms for s in ok_stats) / len(ok_stats)
        avg_evict   = sum(s.evict_ms   for s in ok_stats) / len(ok_stats)
        avg_prefix  = sum(s.prefix_match_ms for s in ok_stats) / len(ok_stats)
        slowest     = max(
            [("publish", avg_publish), ("evict", avg_evict), ("prefix_match", avg_prefix)],
            key=lambda x: x[1],
        )
        print(f"瓶颈阶段（平均耗时最高）: {slowest[0]}  ({slowest[1]:.1f} ms/worker)")

        pages_per_ms_publish = (total_published / len(ok_stats)) / avg_publish if avg_publish > 0 else 0
        print(f"  publish 单 Worker 速率: {pages_per_ms_publish*1000:.0f} pages/sec")

    print()
    print("性能调优建议:")
    print("  1. evict_pages: 已升级为 Pipeline 批量 Lua（一次 RTT 完成所有候选驱逐）")
    print("  2. 增大 BENCH_PUBLISH_BATCH 可减少 publish 批次数，但 Redis Pipeline")
    print("     单批过大（>4096）反而可能增加单批 RTT。建议批次维持 256-1024。")
    print()
    print("=" * 70)

    # ---- 8. 清理 Redis 测试数据 ----
    cursor = 0
    del_count = 0
    while True:
        cursor, keys = r.scan(cursor, match=f"gpmm:*{PARAM_NAME}*", count=500)
        if keys:
            r.delete(*keys)
            del_count += len(keys)
        if cursor == 0:
            break
    print(f"清理 Redis key 数: {del_count}")


if __name__ == "__main__":
    main()
