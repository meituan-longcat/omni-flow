"""ZmqServer Rust 迁移前的 RPC wire-protocol 回归测试。

这些测试直接以 DEALER 向 TCP/IPC ROUTER 写入现网请求帧，固定以下兼容契约：

* TCP 使用 JSON，IPC 使用 MessagePack；
* 请求 envelope 为 ``{"__path__", "data", "__ts__"}``；
* 新客户端携带 ``__timeout_ms__``，服务端按请求局部预算入队；
* ROUTER/DEALER 使用空 delimiter frame；
* 正常响应附带 ``__queue_ms__``；
* 未注册路由和 handler 异常返回结构化错误。

Rust client/server 替换必须保持这些行为不变。
"""

import asyncio
import json
import os
import time
import unittest
import uuid

import msgpack
import zmq
import zmq.asyncio

from omni_flow.utils.zmq_server import ZmqServer


class TestZmqServerProtocol(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._old_rust_server = os.environ.get("__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__")
        self._old_direct_dispatch = os.environ.get("__OMNI_FLOW_RUST_IPC_DIRECT_LOOP_DISPATCH__")
        self.ipc_path = (
            f"/tmp/omni_flow_protocol_{uuid.uuid4().hex[:8]}_{os.getuid()}.ipc"
        )
        self.server = ZmqServer(
            host="127.0.0.1",
            port=0,
            role_name="protocol",
            ipc_path=self.ipc_path,
            ipc_max_workers=2,
        )

        async def echo(request):
            return {"echo": await request.json()}

        async def fail(_request):
            raise ValueError("expected handler failure")

        async def inner_timeout(_request):
            raise TimeoutError("expected inner handler timeout")

        self.server.register_route("/echo", echo)
        self.server.register_route("/fail", fail)
        self.server.register_route("/inner-timeout", inner_timeout)
        self.server.start()

    async def asyncTearDown(self):
        self.server.stop()
        if self._old_rust_server is None:
            os.environ.pop("__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__", None)
        else:
            os.environ["__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__"] = self._old_rust_server
        if self._old_direct_dispatch is None:
            os.environ.pop("__OMNI_FLOW_RUST_IPC_DIRECT_LOOP_DISPATCH__", None)
        else:
            os.environ["__OMNI_FLOW_RUST_IPC_DIRECT_LOOP_DISPATCH__"] = self._old_direct_dispatch

    async def _tcp_rpc(self, frame: dict) -> dict:
        """以 TCP DEALER 发送原始 JSON envelope。"""
        context = zmq.asyncio.Context.instance()
        dealer = context.socket(zmq.DEALER)
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.setsockopt_string(zmq.IDENTITY, uuid.uuid4().hex)
        dealer.connect(f"tcp://127.0.0.1:{self.server.actual_port}")
        try:
            await dealer.send_multipart([b"", json.dumps(frame).encode("utf-8")])
            poller = zmq.asyncio.Poller()
            poller.register(dealer, zmq.POLLIN)
            self.assertTrue(await poller.poll(timeout=3_000), "TCP RPC timed out")
            response_frames = await dealer.recv_multipart()
            self.assertEqual(response_frames[:-1], [b""])
            return json.loads(response_frames[-1].decode("utf-8"))
        finally:
            dealer.close(linger=0)

    async def _ipc_rpc(self, frame: dict) -> dict:
        """以 IPC DEALER 发送原始 MessagePack envelope。"""
        context = zmq.asyncio.Context.instance()
        dealer = context.socket(zmq.DEALER)
        dealer.setsockopt(zmq.LINGER, 0)
        dealer.setsockopt_string(zmq.IDENTITY, uuid.uuid4().hex)
        dealer.connect(f"ipc://{self.ipc_path}")
        try:
            payload = msgpack.packb(frame, use_bin_type=True)
            await dealer.send_multipart([b"", payload])
            poller = zmq.asyncio.Poller()
            poller.register(dealer, zmq.POLLIN)
            self.assertTrue(await poller.poll(timeout=3_000), "IPC RPC timed out")
            response_frames = await dealer.recv_multipart()
            self.assertEqual(response_frames[:-1], [b""])
            return msgpack.unpackb(response_frames[-1], raw=False)
        finally:
            dealer.close(linger=0)

    async def test_rust_ipc_router_msgpack_envelope_and_response(self):
        """Phase 2 uses the same wire protocol when the optional extension is available."""
        try:
            import omni_flow_zmq_rust
        except ImportError:
            self.skipTest("omni_flow_zmq_rust extension is not installed")
        if not hasattr(omni_flow_zmq_rust, "RustIpcRouter"):
            self.skipTest("omni_flow_zmq_rust does not include Phase 2 ROUTER support")

        self.server.stop()
        os.environ["__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__"] = "1"
        os.environ["__OMNI_FLOW_RUST_IPC_DIRECT_LOOP_DISPATCH__"] = "1"
        self.server = ZmqServer(
            host="127.0.0.1", port=0, role_name="protocol-rust",
            ipc_path=self.ipc_path, ipc_max_workers=2,
        )

        async def echo(request):
            return {"echo": await request.json()}

        async def fail(_request):
            raise ValueError("expected direct-loop handler failure")

        async def inner_timeout(_request):
            raise TimeoutError("expected inner handler timeout")

        self.server.register_route("/echo", echo)
        self.server.register_route("/fail", fail)
        self.server.register_route("/inner-timeout", inner_timeout)
        self.server.start()
        self.assertTrue(self.server._rust_ipc_direct_loop_dispatch)
        self.assertIsNone(self.server._ipc_executor)
        frame = {"__path__": "/echo", "data": {"router": "rust"}, "__ts__": time.time()}
        response = await self._ipc_rpc(frame)
        self.assertEqual(response["echo"], frame["data"])
        self.assertIn("__queue_ms__", response)
        error_response = await self._ipc_rpc(
            {"__path__": "/fail", "data": {}, "__ts__": time.time()},
        )
        self.assertFalse(error_response["success"])
        self.assertIn("expected direct-loop handler failure", error_response["error"])
        timeout_response = await self._ipc_rpc(
            {"__path__": "/inner-timeout", "data": {}, "__ts__": time.time()},
        )
        self.assertFalse(timeout_response["success"])
        self.assertIn("expected inner handler timeout", timeout_response["error"])

    async def test_tcp_json_envelope_and_response(self):
        frame = {
            "__path__": "/echo",
            "data": {"transport": "tcp", "value": 42},
            "__ts__": time.time(),
        }

        response = await self._tcp_rpc(frame)

        self.assertEqual(response["echo"], frame["data"])
        self.assertIn("__queue_ms__", response)
        self.assertGreaterEqual(response["__queue_ms__"], 0)

    async def test_ipc_msgpack_envelope_and_response(self):
        frame = {
            "__path__": "/echo",
            "data": {"transport": "ipc", "payload": [1, 2, 3]},
            "__ts__": time.time(),
        }

        response = await self._ipc_rpc(frame)

        self.assertEqual(response["echo"], frame["data"])
        self.assertIn("__queue_ms__", response)
        self.assertGreaterEqual(response["__queue_ms__"], 0)

    async def test_client_timeout_controls_ipc_queue_admission(self):
        frame = self.server._build_frame("/echo", {"value": 1}, 30.0)
        self.assertEqual(frame["__timeout_ms__"], 30_000.0)
        self.assertEqual(
            self.server._request_queue_timeout_ms(frame),
            29_500.0,
        )
        self.assertEqual(
            self.server._request_queue_timeout_ms(
                {"__path__": "/echo", "data": {}, "__ts__": time.time()}
            ),
            4_500.0,
        )

        # This request would have been discarded by the legacy global 4.5s
        # cutoff even though its client is still willing to wait 30 seconds.
        frame["__ts__"] = time.time() - 5.2
        response = await self._ipc_rpc(frame)
        self.assertEqual(response["echo"], frame["data"])
        self.assertGreaterEqual(response["__queue_ms__"], 5_000.0)

    async def test_unknown_route_returns_structured_error_on_both_transports(self):
        frame = {"__path__": "/missing", "data": {}, "__ts__": time.time()}

        tcp_response, ipc_response = await asyncio.gather(
            self._tcp_rpc(frame),
            self._ipc_rpc(frame),
        )

        for response in (tcp_response, ipc_response):
            self.assertFalse(response["success"])
            self.assertIn("route", response["error"].lower())
            self.assertIn("missing", response["error"])

    async def test_handler_exception_returns_structured_error_on_both_transports(self):
        frame = {"__path__": "/fail", "data": {}, "__ts__": time.time()}

        tcp_response, ipc_response = await asyncio.gather(
            self._tcp_rpc(frame),
            self._ipc_rpc(frame),
        )

        for response in (tcp_response, ipc_response):
            self.assertFalse(response["success"])
            self.assertIn("expected handler failure", response["error"])


if __name__ == "__main__":
    unittest.main()
