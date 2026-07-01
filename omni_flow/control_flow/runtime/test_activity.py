"""ActivityTracker 单测（§7）。"""

from __future__ import annotations

import asyncio
import unittest

from omni_flow.control_flow.runtime.activity import (
    ActivityKey,
    ActivityTracker,
)


def _ak(gc="gc1", node="N", aid="aid1") -> ActivityKey:
    return ActivityKey(gc_rid=gc, owner_node=node, activation_id=aid)


class TestActivityTracker(unittest.IsolatedAsyncioTestCase):

    async def test_register_unregister_basic(self):
        t = ActivityTracker()
        await t.bind_gc("gc1")
        self.assertTrue(t.is_gc_idle("gc1"))

        k = _ak()
        await t.register(k)
        self.assertEqual(t.total_inflight(), 1)
        self.assertFalse(t.is_gc_idle("gc1"))

        await t.unregister(k)
        self.assertEqual(t.total_inflight(), 0)
        self.assertTrue(t.is_gc_idle("gc1"))

    async def test_wait_gc_idle_completes_when_all_unregistered(self):
        t = ActivityTracker()
        await t.bind_gc("gc1")
        k1, k2 = _ak(aid="a1"), _ak(aid="a2")
        await t.register(k1)
        await t.register(k2)

        async def releaser():
            await asyncio.sleep(0)
            await t.unregister(k1)
            await asyncio.sleep(0)
            await t.unregister(k2)

        await asyncio.gather(releaser(), t.wait_gc_idle("gc1"))
        self.assertTrue(t.is_gc_idle("gc1"))

    async def test_wait_gc_idle_returns_immediately_when_already_idle(self):
        t = ActivityTracker()
        await t.bind_gc("gc1")
        # 不 register 任何 activity → 已 idle
        await asyncio.wait_for(t.wait_gc_idle("gc1"), timeout=0.1)

    async def test_multiple_gcs_isolated(self):
        t = ActivityTracker()
        await t.bind_gc("gc1")
        await t.bind_gc("gc2")
        await t.register(_ak(gc="gc1", aid="a"))
        # gc1 inflight, gc2 idle
        self.assertFalse(t.is_gc_idle("gc1"))
        self.assertTrue(t.is_gc_idle("gc2"))
        # wait_gc_idle("gc2") 立即返回
        await asyncio.wait_for(t.wait_gc_idle("gc2"), timeout=0.1)

    async def test_cancel_gc_marks_activities(self):
        t = ActivityTracker()
        await t.bind_gc("gc1")
        k = _ak()
        await t.register(k)
        self.assertFalse(t.is_cancelled("gc1"))
        await t.cancel_gc("gc1")
        self.assertTrue(t.is_cancelled("gc1"))
        self.assertTrue(t.is_activity_cancelled(k))

    async def test_cancel_gc_does_not_force_idle(self):
        """cancel 只标记，不直接 unregister——controller 协程感知后才退出."""
        t = ActivityTracker()
        await t.bind_gc("gc1")
        await t.register(_ak())
        await t.cancel_gc("gc1")
        # cancel 不会让 in_flight 自动空
        self.assertFalse(t.is_gc_idle("gc1"))

    async def test_cleanup_gc_purges_stale(self):
        t = ActivityTracker()
        await t.bind_gc("gc1")
        k = _ak()
        await t.register(k)
        await t.cleanup_gc("gc1")
        self.assertEqual(t.total_inflight(), 0)
        self.assertEqual(t.gc_inflight_count("gc1"), 0)

    async def test_heartbeat_updates_progress_ts(self):
        t = ActivityTracker()
        await t.bind_gc("gc1")
        k = _ak()
        await t.register(k)
        info = t.in_flight[k]
        old_ts = info.last_progress_ts
        await asyncio.sleep(0.01)
        t.heartbeat(k)
        self.assertGreater(info.last_progress_ts, old_ts)

    async def test_heartbeat_on_unregistered_silent(self):
        t = ActivityTracker()
        # heartbeat 在 unregister 后调（race）应静默
        t.heartbeat(_ak())  # 不 raise


class TestStuckActivityDetection(unittest.IsolatedAsyncioTestCase):

    async def test_no_stuck_initially(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        await t.register(_ak(gc="g"))
        # 刚注册不应被认为 stuck
        self.assertEqual(t.find_stuck_activities(timeout_sec=10.0), [])

    async def test_finds_stuck_after_timeout(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        k = _ak(gc="g")
        await t.register(k)
        # 模拟时间流逝：手动改 last_progress_ts
        info = t.in_flight[k]
        info.last_progress_ts -= 100.0  # 100s 前
        stuck = t.find_stuck_activities(timeout_sec=30.0)
        self.assertEqual(len(stuck), 1)
        self.assertEqual(stuck[0].activity_key, k)
        self.assertGreater(stuck[0].elapsed_sec, 30.0)

    async def test_heartbeat_resets_stuck_detection(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        k = _ak(gc="g")
        await t.register(k)
        info = t.in_flight[k]
        info.last_progress_ts -= 100.0
        # heartbeat 之后又"活"了
        t.heartbeat(k)
        self.assertEqual(t.find_stuck_activities(timeout_sec=30.0), [])

    async def test_multiple_stuck_only_those_above_threshold(self):
        t = ActivityTracker()
        await t.bind_gc("g")
        k1 = _ak(gc="g", aid="a1")
        k2 = _ak(gc="g", aid="a2")
        await t.register(k1)
        await t.register(k2)
        t.in_flight[k1].last_progress_ts -= 100.0
        t.in_flight[k2].last_progress_ts -= 5.0
        stuck = t.find_stuck_activities(timeout_sec=30.0)
        self.assertEqual(len(stuck), 1)
        self.assertEqual(stuck[0].activity_key, k1)


if __name__ == "__main__":
    unittest.main()
