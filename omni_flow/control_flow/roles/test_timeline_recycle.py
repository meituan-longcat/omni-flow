"""M3 回收 + 会话化 profile 测试（§7）。

覆盖：
- RoleImpl zmq handler _handle_timeline_dump / _handle_timeline_ctrl（start/stop）。
- collect_timeline / profile_cluster 的 broadcast + 汇总逻辑（stub registry）。
- 导出到指定路径（output_path，.json 与文本）。

用 _test_mode RoleImpl（跳过真实网络/存储），注入 stub server_register + stub
http_server 模拟 broadcast，验证汇总不依赖真实 zmq/memory_manager。
"""

from __future__ import annotations

import json
import os
import tempfile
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


class TestTimelineHandlers(unittest.IsolatedAsyncioTestCase):

    def tearDown(self):
        tl.config.set_enabled(False)

    def test_role_has_framework_methods(self):
        """回归：RoleImpl 保留**提供侧** timeline 方法（_handle_timeline_dump/ctrl —
        每个 worker 都需能提供自己的 timeline）+ _add_http_route_path。
        采集侧 / 对外公开（mount_timeline_http/collect_timeline/profile_cluster）已搬
        EntryImpl（见 test_entry_impl_timeline.py），此处不再断言在 RoleImpl 上。"""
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



if __name__ == "__main__":
    unittest.main()
