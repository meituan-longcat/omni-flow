"""GCScheduler 单测：session-scoped 串行 + FIFO + 跨 session 独立 + cancel skip。"""

from __future__ import annotations

import asyncio
import unittest
from typing import List

from omni_flow.control_flow.runtime.gc_scheduler import GCScheduler


class TestGCSchedulerBasic(unittest.IsolatedAsyncioTestCase):

    async def test_single_gc_admitted_immediately(self):
        sched = GCScheduler()
        await asyncio.wait_for(sched.admit("s", "g1"), timeout=0.1)
        self.assertEqual(sched.head_of("s"), "g1")

    async def test_two_gcs_serial(self):
        sched = GCScheduler()
        order: List[str] = []

        async def runner(gc_rid: str):
            await sched.admit("s", gc_rid)
            order.append(f"start:{gc_rid}")
            await asyncio.sleep(0.01)
            order.append(f"done:{gc_rid}")
            await sched.on_gc_finished("s", gc_rid)

        await asyncio.gather(runner("g1"), runner("g2"))
        # 严格串行：g1 完整跑完才轮 g2
        self.assertEqual(order, ["start:g1", "done:g1", "start:g2", "done:g2"])

    async def test_N_gcs_serial(self):
        for N in (2, 4, 10):
            sched = GCScheduler()
            order: List[int] = []
            in_flight = [0]
            max_concurrent = [0]

            async def runner(idx: int):
                await sched.admit("s", f"g{idx}")
                in_flight[0] += 1
                max_concurrent[0] = max(max_concurrent[0], in_flight[0])
                order.append(idx)
                await asyncio.sleep(0)
                in_flight[0] -= 1
                await sched.on_gc_finished("s", f"g{idx}")

            await asyncio.gather(*[runner(i) for i in range(N)])
            self.assertEqual(order, list(range(N)),
                msg=f"N={N}: order should be FIFO, got {order}")
            self.assertEqual(max_concurrent[0], 1,
                msg=f"N={N}: should be strictly serial")

    async def test_cross_session_independent(self):
        sched = GCScheduler()
        log: List[str] = []

        # session A 阻塞
        await sched.admit("A", "gA1")
        # session A 第二个 GC 来排队
        async def queue_a2():
            await sched.admit("A", "gA2")
            log.append("A2-start")
            await sched.on_gc_finished("A", "gA2")
        t = asyncio.create_task(queue_a2())

        # session B 单独跑——不被 A 阻塞
        await asyncio.wait_for(sched.admit("B", "gB1"), timeout=0.1)
        log.append("B1-start")
        await sched.on_gc_finished("B", "gB1")

        # A2 仍然在等
        await asyncio.sleep(0.01)
        self.assertNotIn("A2-start", log)

        # 释放 A1
        await sched.on_gc_finished("A", "gA1")
        await t
        self.assertIn("A2-start", log)


class TestGCSchedulerCancelSkip(unittest.IsolatedAsyncioTestCase):

    async def test_finish_with_non_head_id_removes_by_id(self):
        """如果某 GC 异常退出但不是队头，按 id 移除（FIFO 不匹配场景）。"""
        sched = GCScheduler()

        # 两个 GC 排队
        await sched.admit("s", "g1")  # 立即放行
        async def queue_g2():
            await sched.admit("s", "g2")
        t = asyncio.create_task(queue_g2())
        await asyncio.sleep(0.01)
        # g2 在等

        # 直接 finish g2（队头是 g1）—— 应该按 id 移除 g2
        await sched.on_gc_finished("s", "g2")
        # g1 仍是队头
        self.assertEqual(sched.head_of("s"), "g1")
        # finish g1 → 队空
        await sched.on_gc_finished("s", "g1")
        self.assertEqual(sched.queue_depth("s"), 0)
        # g2 的 admit 永远不会被放行（已被移除）—— 取消 task
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass


class TestGCSchedulerNoneSession(unittest.IsolatedAsyncioTestCase):

    async def test_none_session_normalized(self):
        sched = GCScheduler()
        await sched.admit(None, "g1")
        self.assertEqual(sched.head_of(""), "g1")
        self.assertEqual(sched.head_of(None), "g1")
        await sched.on_gc_finished(None, "g1")
        self.assertEqual(sched.queue_depth(""), 0)


class TestGCSchedulerPriorRids(unittest.IsolatedAsyncioTestCase):
    """prior_rids：cancel_pre_call 用来快照同 session 前序 GC。"""

    async def test_prior_rids_snapshot(self):
        sched = GCScheduler()
        await sched.admit("s", "g1")  # 队头，立即放行
        t2 = asyncio.create_task(sched.admit("s", "g2"))
        t3 = asyncio.create_task(sched.admit("s", "g3"))
        await asyncio.sleep(0.01)  # 让 g2/g3 入队排上

        # g3 视角：队列里除自己外的都是前序（FIFO 顺序 g1、g2）
        self.assertEqual(await sched.prior_rids("s", "g3"), ["g1", "g2"])
        # 给定 id 总是被排除（这里 g1 已是队头，剩 g2/g3）
        self.assertEqual(await sched.prior_rids("s", "g1"), ["g2", "g3"])
        # 真实调用时机：self 尚未入队 → 拿到全量前序
        self.assertEqual(await sched.prior_rids("s", "g_new"), ["g1", "g2", "g3"])

        # 逐个放行，确认 g2/g3 的 admit 能完成
        await sched.on_gc_finished("s", "g1")
        await asyncio.wait_for(t2, timeout=1.0)
        await sched.on_gc_finished("s", "g2")
        await asyncio.wait_for(t3, timeout=1.0)
        await sched.on_gc_finished("s", "g3")
        self.assertEqual(sched.queue_depth("s"), 0)

    async def test_prior_rids_unknown_session_empty(self):
        sched = GCScheduler()
        self.assertEqual(await sched.prior_rids("nope", "g1"), [])


if __name__ == "__main__":
    unittest.main()
