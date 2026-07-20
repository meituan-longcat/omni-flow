"""M2 跨角色单跳（§6）集成校验。

链路：发送端 _send_one 注入 framework_meta["_tl_send_wall"] → frame_to_wire
（收进 meta.meta）→ 跨进程 → wire_to_frame 还原 framework_meta → 接收端
_handle_omni_flow_request open_span(remote_send_wall) + arrive_wall →
aggregator.cross_role_dt() 出 "_upstream_send→_arrive" 指标。

harness 用 InMemoryTransport（同进程、不走 _handle_omni_flow_request），故这里直接
在 wire + recorder + aggregator 层面校验跨角色链路，不依赖真实 zmq/memory_manager。
"""

from __future__ import annotations

import unittest

from omni_flow.control_flow import timeline as tl
from omni_flow.control_flow.timeline.aggregator import CROSS_ROLE_METRIC
from omni_flow.control_flow.timeline.event import SpanKey
from omni_flow.control_flow.timeline.recorder import TimelineRecorder
from omni_flow.control_flow.runtime.transport import (
    CtrlKind,
    FrameMessage,
    frame_to_wire,
    wire_to_frame,
)


class TestCrossRoleHop(unittest.TestCase):

    def setUp(self):
        self.rec = TimelineRecorder("entry")
        tl.set_recorder(self.rec)
        tl.config.set_enabled(True)

    def tearDown(self):
        tl.config.set_enabled(False)
        self.rec.stop()

    def test_send_wall_survives_wire(self):
        m = FrameMessage(
            gc_rid="g", graph_id="gg", from_node="llm.x", to_node="entry.y",
            or_group="og", slot_id="s", activation_id="a", edge_kind="DATA_FORWARD",
            producer_yield_idx=0, ctrl_kind=CtrlKind.ARRIVED,
            framework_meta={"_tl_send_wall": 1234.5},
        )
        m2 = wire_to_frame(frame_to_wire(m))
        self.assertEqual(m2.framework_meta.get("_tl_send_wall"), 1234.5)

    def test_receiver_produces_cross_role_metric(self):
        # 模拟接收端 _handle_omni_flow_request 的 timeline 打点逻辑。
        send_wall = 1000.0
        arrive_wall = 1000.037   # 37ms 后抵达（含网络 + 序列化）

        key = SpanKey("g", "entry", "entry.y", "a")
        self.rec.open_span(key, remote_send_wall=send_wall, arrive_wall=arrive_wall)
        self.rec.record(key, "_start")
        # 后续 forward 切面（简化：直接补一个激活点 + 收尾）
        self.rec.record(key, "_activate")
        self.rec.record(key, "_end")
        self.rec.close_span(key)

        self.rec.aggregator.flush()
        snap = self.rec.aggregator.snapshot()
        name = f"y/{CROSS_ROLE_METRIC}"          # node "entry.y" → iface "y"
        self.assertIn(name, snap.data)
        st = snap.data[name]["cum"]
        self.assertEqual(st.count, 1)
        self.assertAlmostEqual(st.avg, 0.037, places=6)

    def test_no_cross_role_metric_without_send_wall(self):
        # 图入口（无上游 send_wall）不应产生跨角色指标。
        key = SpanKey("g", "entry", "entry.src", "a")
        self.rec.open_span(key)  # 无 remote_send_wall / arrive_wall
        self.rec.record(key, "_activate")
        self.rec.record(key, "_end")
        self.rec.close_span(key)
        self.rec.aggregator.flush()
        snap = self.rec.aggregator.snapshot()
        self.assertNotIn(f"src/{CROSS_ROLE_METRIC}", snap.data)


if __name__ == "__main__":
    unittest.main()
