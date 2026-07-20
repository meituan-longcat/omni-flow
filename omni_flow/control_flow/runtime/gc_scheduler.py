"""GCScheduler（§6.6）：session-scoped GC 串行。

同一 session 内并发的多个 graph_call 排队执行，前一个 GC 结束后才放行下一个。
入口在 graph_call 调用最前——发生在桶 / 激活创建之前——彻底切断
``test_concurrent_gc_deadlock`` 的死锁链（旧实现死锁来自 sink role 内排队 +
迟到回调写回 active；新实现不在 sink role 排队）。

设计约定：
- ``admit(session_id, gc_rid)``：阻塞直到允许该 GC 开始。
- ``on_gc_finished(session_id, gc_rid)``：GC 退出（forward 全跑完 + cleanup
  完）后调用，触发队列推进。
- 跨 session 完全独立。
- 同 session 严格 FIFO（按 admit 调用顺序）。
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict

logger = logging.getLogger(__name__)


@dataclass
class _GCEntry:
    gc_rid: str
    enter_event: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class _SessionQueue:
    session_id: str
    queue: Deque[_GCEntry] = field(default_factory=deque)


class GCScheduler:
    """同 session 多 GC 排队入场器。"""

    def __init__(self):
        self._sessions: Dict[str, _SessionQueue] = {}
        self._lock = asyncio.Lock()

    async def admit(self, session_id: str, gc_rid: str) -> None:
        """graph_call 入口调用。前面 GC 没结束则在这里 await 阻塞。"""
        if session_id is None:
            session_id = ""  # 规范化
        async with self._lock:
            sq = self._sessions.setdefault(session_id, _SessionQueue(session_id))
            entry = _GCEntry(gc_rid=gc_rid)
            sq.queue.append(entry)
            if len(sq.queue) == 1:
                # 队头 → 立即放行
                entry.enter_event.set()
                logger.debug("[GCScheduler] admit head session=%s gc=%s", session_id, gc_rid)
            else:
                logger.debug("[GCScheduler] queued session=%s gc=%s queue_depth=%d",
                             session_id, gc_rid, len(sq.queue))
        await entry.enter_event.wait()

    async def on_gc_finished(self, session_id: str, gc_rid: str) -> None:
        """GC 结束时调用，推进队列到下一个 GC。"""
        if session_id is None:
            session_id = ""
        async with self._lock:
            sq = self._sessions.get(session_id)
            if sq is None or not sq.queue:
                logger.warning("[GCScheduler] on_gc_finished: no queue for session=%s gc=%s",
                               session_id, gc_rid)
                return
            head = sq.queue[0]
            if head.gc_rid != gc_rid:
                # FIFO 不匹配——可能是 cancel / 异常退出导致跳过头。强制按 gc_rid 删
                logger.warning("[GCScheduler] FIFO mismatch session=%s expect=%s got=%s; "
                               "removing %s by id",
                               session_id, head.gc_rid, gc_rid, gc_rid)
                sq.queue = deque(e for e in sq.queue if e.gc_rid != gc_rid)
            else:
                sq.queue.popleft()
            # 推进队列
            if sq.queue:
                next_entry = sq.queue[0]
                next_entry.enter_event.set()
                logger.debug("[GCScheduler] advance session=%s next=%s", session_id, next_entry.gc_rid)
            else:
                # session 队列为空 —— 清理 session 条目
                del self._sessions[session_id]
                logger.debug("[GCScheduler] session %s drained, removed", session_id)

    # ── 调试查询 ──────────────────────────────────────────────────────

    def queue_depth(self, session_id: str) -> int:
        if session_id is None:
            session_id = ""
        sq = self._sessions.get(session_id)
        return len(sq.queue) if sq else 0

    def head_of(self, session_id: str) -> str | None:
        if session_id is None:
            session_id = ""
        sq = self._sessions.get(session_id)
        if sq is None or not sq.queue:
            return None
        return sq.queue[0].gc_rid

    async def prior_rids(self, session_id: str, gc_rid: str) -> list[str]:
        """同 session 中排在 gc_rid 之前（且 != gc_rid）的已入队 rid 快照（锁内读）。

        用于 cancel_pre_call：新 GC 入场前 cancel 前序 GC，仅加速其退出，
        不替换 admit 的 FIFO 串行不变量。注入时机点 self 尚未入队，返回的就是
        全量前序集合；``!= gc_rid`` 是防御性保护。
        """
        if session_id is None:
            session_id = ""
        async with self._lock:
            sq = self._sessions.get(session_id)
            if sq is None:
                return []
            return [e.gc_rid for e in sq.queue if e.gc_rid != gc_rid]
