"""M3 回收 + 会话化 profile 测试（§7）。

覆盖：
- RoleImpl zmq handler _handle_timeline_dump / _handle_timeline_ctrl（start/stop）。
- collect_timeline / profile_cluster 的 broadcast + 汇总逻辑（stub registry）。
- 导出到指定路径（output_path，.json 与文本）。

用 _test_mode RoleImpl（跳过真实网络/存储），注入 stub server_register + stub
http_server 模拟 broadcast，验证汇总不依赖真实 zmq/memory_manager。
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import unittest

from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.control_flow import timeline as tl
from omni_flow.control_flow.timeline.event import SpanKey


class _FakeReq:
    def __init__(self, d):
        self._d = d

    async def json(self):
        return self._d


def _make_role(name="llm"):
    return RoleImpl(name=name, graph_path="x", _test_mode=True)


class _LifecycleMemoryManager:
    def __init__(self, acquire_result=True, renew_results=None, renew_event=None,
                 reacquire_result=None):
        self.acquire_result = acquire_result
        self.renew_results = list(renew_results or [True])
        self.renew_event = renew_event
        self.renew_event_loop = (
            asyncio.get_running_loop() if renew_event is not None else None
        )
        self.reacquire_result = reacquire_result
        self.calls = []

    async def session_global_params_lifecycle_async(self, **kwargs):
        self.calls.append(kwargs)
        action = kwargs["action"]
        if action == "acquire":
            if self.reacquire_result is not None and any(
                    call["action"] == "acquire" for call in self.calls[:-1]):
                return self.reacquire_result
            return self.acquire_result
        if action == "renew":
            if self.renew_event is not None:
                self.renew_event_loop.call_soon_threadsafe(self.renew_event.set)
            if self.renew_results:
                return self.renew_results.pop(0)
            return True
        return True


class _LifecycleRegistry:
    def __init__(self):
        self.calls = []

    async def batch_get_mm_info_async(self, addresses):
        self.calls.append(list(addresses))
        return {("10.0.0.2", 9000): (9100, "/tmp/mm.sock")}


class _LateLifecycleRegistry(_LifecycleRegistry):
    async def batch_get_mm_info_async(self, addresses):
        self.calls.append(list(addresses))
        if len(self.calls) == 1:
            return {}
        return {("10.0.0.2", 9000): (9100, "/tmp/mm.sock")}


class TestTimelineHandlers(unittest.IsolatedAsyncioTestCase):

    def tearDown(self):
        tl.config.set_enabled(False)

    def test_role_has_framework_methods(self):
        """回归：RoleImpl 保留**提供侧** timeline 方法（_handle_timeline_dump/ctrl —
        每个 worker 都需能提供自己的 timeline）+ _add_http_route_path。
        采集侧 / 对外公开（mount_timeline_http/collect_timeline/profile_cluster）已搬
        EntryImpl（见 compute_flow/entry/test_entry.py），此处不再断言在 RoleImpl 上。"""
        for m in ("_add_http_route_path",
                  "_handle_timeline_dump", "_handle_timeline_ctrl"):
            self.assertTrue(hasattr(RoleImpl, m), f"RoleImpl missing {m}")

    async def test_ctrl_start_stop_and_dump(self):
        r = _make_role()
        try:
            resp = await r._handle_timeline_ctrl(_FakeReq({"action": "start", "session": "s1"}))
            self.assertEqual(resp["status"], "started")
            self.assertTrue(tl.timeline_enabled())

            k = SpanKey("g", "llm", "llm.gen", "a")
            rec = r._timeline
            rec.record(k, "_activate", ts=1.0)
            rec.record(k, "_end", ts=1.4)
            rec.close_span(k)

            dump = await r._handle_timeline_dump(_FakeReq({}))
            self.assertTrue(dump["success"])
            self.assertEqual(dump["role"], "llm")
            self.assertIn("gen/activate→end", dump["stats"])  # node "llm.gen"

            stop = await r._handle_timeline_ctrl(_FakeReq({"action": "stop", "session": "s1"}))
            self.assertEqual(stop["status"], "stopped")
            self.assertIn("gen/activate→end", stop["stats"])
            self.assertAlmostEqual(
                stop["stats"]["gen/activate→end"]["cum"]["total"], 0.4, places=6)
        finally:
            rec.stop()

    async def test_ctrl_unknown_action(self):
        r = _make_role()
        resp = await r._handle_timeline_ctrl(_FakeReq({"action": "bogus"}))
        self.assertFalse(resp["success"])

    async def test_ctrl_start_autogen_session(self):
        r = _make_role()
        try:
            resp = await r._handle_timeline_ctrl(_FakeReq({"action": "start"}))
            self.assertTrue(resp["session"].startswith("tl-"))
        finally:
            r._timeline.stop()


class TestSessionGlobalParamsLifecycleInRole(unittest.IsolatedAsyncioTestCase):
    def _make_role(self, memory_manager):
        role = RoleImpl(name="entry", graph_path="unused", _test_mode=True)
        role.memory_manager = memory_manager
        role.server_register = _LifecycleRegistry()
        return role

    async def test_each_phase_is_one_mm_call_with_all_params(self):
        renew_seen = asyncio.Event()
        mm = _LifecycleMemoryManager(renew_results=[False], renew_event=renew_seen)
        role = self._make_role(mm)
        all_params = ["kv_cache", "history_info", "new_global_param"]

        async with role._session_global_params_lifecycle(
            session_id="session-1",
            owner_id="gc-1",
            param_names=all_params,
            downstream_role_addrs=[("decode", "10.0.0.2", 9000)],
            ttl_ms=30,
        ):
            self.assertEqual(len(mm.calls), 1)
            acquire = mm.calls[0]
            self.assertEqual(acquire["action"], "acquire")
            self.assertEqual(acquire["param_names"], all_params)
            self.assertEqual(acquire["subscribers"], [{
                "ip": "10.0.0.2",
                "port": 9100,
                "ipc_path": "/tmp/mm.sock",
                "role": "decode",
            }])
            await asyncio.wait_for(renew_seen.wait(), timeout=1.0)

        self.assertGreaterEqual(len(role.server_register.calls), 2)
        self.assertTrue(all(
            call == [("10.0.0.2", 9000)]
            for call in role.server_register.calls
        ))

        actions = [call["action"] for call in mm.calls]
        self.assertGreaterEqual(actions.count("renew"), 1)
        self.assertGreaterEqual(actions.count("acquire"), 2)
        self.assertEqual(actions.count("release"), 1)
        for call in mm.calls:
            self.assertEqual(call["param_names"], all_params)
            self.assertEqual(len(call["subscribers"]), 1)

    async def test_lease_loss_propagates_and_invokes_callback(self):
        renew_seen = asyncio.Event()
        callback_seen = asyncio.Event()
        mm = _LifecycleMemoryManager(
            renew_results=[False], renew_event=renew_seen, reacquire_result=False,
        )
        role = self._make_role(mm)

        with self.assertRaisesRegex(RuntimeError, "lease lost"):
            async with role._session_global_params_lifecycle(
                session_id="session-lost",
                owner_id="gc-lost",
                param_names=["kv_cache"],
                downstream_role_addrs=[],
                ttl_ms=30,
                on_lease_lost=lambda: callback_seen.set(),
            ):
                await asyncio.wait_for(renew_seen.wait(), timeout=1.0)
                await asyncio.sleep(0.05)
        self.assertTrue(callback_seen.is_set())

    async def test_renew_discovers_late_downstream_mm(self):
        renew_seen = asyncio.Event()
        mm = _LifecycleMemoryManager(renew_event=renew_seen)
        role = self._make_role(mm)
        role.server_register = _LateLifecycleRegistry()

        async with role._session_global_params_lifecycle(
            session_id="session-late",
            owner_id="gc-late",
            param_names=["kv_cache"],
            downstream_role_addrs=[("decode", "10.0.0.2", 9000)],
            ttl_ms=30,
        ):
            await asyncio.wait_for(renew_seen.wait(), timeout=1.0)

        renew_calls = [c for c in mm.calls if c["action"] == "renew"]
        self.assertTrue(renew_calls)
        self.assertEqual(renew_calls[0]["subscribers"][0]["port"], 9100)

    async def test_multiple_endpoints_for_same_role_all_subscribe(self):
        mm = _LifecycleMemoryManager()
        role = self._make_role(mm)
        async def batch_get_mm_info_async(addresses):
            return {
                ("10.0.0.2", 9000): (9100, "/tmp/mm-1.sock"),
                ("10.0.0.3", 9001): (9101, "/tmp/mm-2.sock"),
            }
        role.server_register.batch_get_mm_info_async = batch_get_mm_info_async

        async with role._session_global_params_lifecycle(
            session_id="session-multi",
            owner_id="gc-multi",
            param_names=["kv_cache"],
            downstream_role_addrs=[
                ("decode", "10.0.0.2", 9000),
                ("decode", "10.0.0.3", 9001),
            ],
        ):
            subscribers = mm.calls[0]["subscribers"]
            self.assertEqual(
                {(s["ip"], s["port"]) for s in subscribers},
                {("10.0.0.2", 9100), ("10.0.0.3", 9101)},
            )

    async def test_runtime_exception_still_releases_in_one_call(self):
        mm = _LifecycleMemoryManager()
        role = self._make_role(mm)

        with self.assertRaisesRegex(ValueError, "runtime failed"):
            async with role._session_global_params_lifecycle(
                session_id="session-2",
                owner_id="gc-2",
                param_names=["param_a", "param_b"],
                downstream_role_addrs=[("decode", "10.0.0.2", 9000)],
            ):
                raise ValueError("runtime failed")

        self.assertEqual([call["action"] for call in mm.calls], ["acquire", "release"])

    async def test_acquire_failure_is_fail_fast(self):
        mm = _LifecycleMemoryManager(acquire_result=None)
        role = self._make_role(mm)

        with self.assertRaisesRegex(
            RuntimeError, "failed to acquire session global params lifecycle"
        ):
            async with role._session_global_params_lifecycle(
                session_id="session-3",
                owner_id="gc-3",
                param_names=["param_a"],
                downstream_role_addrs=[("decode", "10.0.0.2", 9000)],
            ):
                self.fail("lifecycle must not enter after acquisition failure")

        self.assertEqual([call["action"] for call in mm.calls], ["acquire"])

    async def test_cancel_during_threaded_acquire_releases_late_owner(self):
        acquire_entered = asyncio.Event()
        allow_acquire = asyncio.Event()

        class BlockingAcquireMemoryManager:
            def __init__(self):
                self.calls = []

            async def session_global_params_lifecycle_async(self, **kwargs):
                self.calls.append(dict(kwargs))
                if kwargs["action"] == "acquire":
                    acquire_entered.set()
                    if not await asyncio.wait_for(allow_acquire.wait(), 2.0):
                        raise TimeoutError("test did not release acquire")
                return True

        mm = BlockingAcquireMemoryManager()
        role = self._make_role(mm)

        async def use_lifecycle():
            async with role._session_global_params_lifecycle(
                session_id="cancelled-session",
                owner_id="cancelled-gc",
                param_names=["kv_cache"],
                downstream_role_addrs=[],
            ):
                self.fail("cancelled acquisition must not enter the body")

        task = asyncio.create_task(use_lifecycle())
        self.assertTrue(await asyncio.wait_for(acquire_entered.wait(), 1.0))
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())

        allow_acquire.set()
        with self.assertRaises(asyncio.CancelledError):
            await task

        self.assertEqual(
            [call["action"] for call in mm.calls], ["acquire", "release"]
        )

    async def test_no_global_params_skips_mm(self):
        mm = _LifecycleMemoryManager()
        role = self._make_role(mm)
        async with role._session_global_params_lifecycle(
            session_id="session-4",
            owner_id="gc-4",
            param_names=[],
            downstream_role_addrs=[("decode", "10.0.0.2", 9000)],
        ):
            pass
        self.assertEqual(mm.calls, [])


if __name__ == "__main__":
    unittest.main()
