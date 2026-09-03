"""ZmqServer IPC 客户端 DEALER 连接池化（C 优化）单测。

覆盖：
  1. 基本正确性：IPC send_request 往返，响应正确。
  2. DEALER 复用：连续多次请求（走同一 _ipc_client_executor worker 线程）复用同一
     DEALER，`_client_dealers` 登记数不随请求数线性增长。
  3. 超时废弃：请求超时后该 socket 从池中剔除（下次重建），不污染后续请求。
  4. stop() 清理：停止后 _client_dealers 清空。

真实起 ZmqServer（IPC 通道），不依赖 mooncake / 共享内存。
"""

import asyncio
import os
import unittest
import uuid

from omni_flow.utils.zmq_server import ZmqServer


def _mk_server(role_name: str) -> ZmqServer:
    ipc_path = f"/tmp/omni_flow_test_{role_name}_{uuid.uuid4().hex[:8]}_{os.getuid()}.ipc"
    # 单 worker：强制多请求落到同一线程，便于验证 DEALER 复用。
    srv = ZmqServer(host="127.0.0.1", port=0, role_name=role_name,
                    ipc_path=ipc_path, ipc_max_workers=1)
    return srv


class TestClientDealerPool(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.srv = _mk_server("dealer_pool")
        # echo route：原样回显 data
        async def _echo(req):
            data = await req.json()
            return {"echo": data}
        self.srv.register_route("/echo", _echo)
        # 慢 route：sleep 触发客户端超时
        async def _slow(req):
            await asyncio.sleep(2.0)
            return {"ok": True}
        self.srv.register_route("/slow", _slow)
        self.srv.start()

    async def asyncTearDown(self):
        self.srv.stop()

    async def test_ipc_roundtrip_correct(self):
        """基本 IPC 往返：响应正确。"""
        res = await self.srv.send_request(
            host="127.0.0.1", port=self.srv.actual_port, path="/echo",
            json_data={"v": 42}, ipc_path=self.srv.ipc_path, http_timeout=5.0,
        )
        self.assertEqual(res.get("echo", {}).get("v"), 42)

    async def test_dealer_reused_across_requests(self):
        """连续多次请求复用 DEALER：_client_dealers 数不随请求数线性增长。"""
        N = 20
        for i in range(N):
            res = await self.srv.send_request(
                host="127.0.0.1", port=self.srv.actual_port, path="/echo",
                json_data={"i": i}, ipc_path=self.srv.ipc_path, http_timeout=5.0,
            )
            self.assertEqual(res.get("echo", {}).get("i"), i)
        # 单 worker 线程 → 至多 1 个 DEALER（复用）。绝不应等于请求数。
        with self.srv._client_dealers_lock:
            n_dealers = len(self.srv._client_dealers)
        self.assertLessEqual(n_dealers, 1,
                             f"DEALER 应复用，实际登记 {n_dealers} 个（请求 {N} 次）")

    async def test_timeout_discards_dealer_and_recovers(self):
        """超时废弃坏 socket，后续请求重建并成功（不被迟到响应污染）。"""
        # 先触发一次超时（/slow sleep 2s > timeout 0.3s）
        with self.assertRaises(Exception):
            await self.srv.send_request(
                host="127.0.0.1", port=self.srv.actual_port, path="/slow",
                json_data={}, ipc_path=self.srv.ipc_path, http_timeout=0.3,
                return_error=False,
            )
        # 超时后该 DEALER 应已废弃（池空或不含旧 socket）
        with self.srv._client_dealers_lock:
            n_after_timeout = len(self.srv._client_dealers)
        self.assertLessEqual(n_after_timeout, 0,
                             "超时后坏 DEALER 应被废弃剔除")
        # 关键：等到 /slow 的迟到响应可能已到达网络层后，下一个 /echo 请求
        # 必须拿到自己的正确响应（新 socket，不读到旧的迟到响应）。
        await asyncio.sleep(2.2)  # 让 /slow 的响应确实发出
        res = await self.srv.send_request(
            host="127.0.0.1", port=self.srv.actual_port, path="/echo",
            json_data={"v": 777}, ipc_path=self.srv.ipc_path, http_timeout=5.0,
        )
        self.assertEqual(res.get("echo", {}).get("v"), 777,
                         "超时重建后必须拿到自己的响应，不被迟到响应污染")

    async def test_stop_clears_dealer_pool(self):
        """stop() 后 _client_dealers 清空。"""
        await self.srv.send_request(
            host="127.0.0.1", port=self.srv.actual_port, path="/echo",
            json_data={"v": 1}, ipc_path=self.srv.ipc_path, http_timeout=5.0,
        )
        self.srv.stop()
        with self.srv._client_dealers_lock:
            self.assertEqual(len(self.srv._client_dealers), 0)
        # 重复 stop 安全（asyncTearDown 会再调一次）
        self.srv.start()  # 重启以便 tearDown 的 stop 正常


if __name__ == "__main__":
    unittest.main()
