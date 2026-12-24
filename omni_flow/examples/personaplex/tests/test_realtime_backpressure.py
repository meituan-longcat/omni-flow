"""Exercise socket heartbeats while a cold graph frame holds the input queue."""

import asyncio
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time

import numpy as np
import pytest
import redis
from omni_flow.compute_flow.entry.http_adapter import HttpServer

from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
from omni_flow.control_flow.sdk.graph import compile_graph, Dependency, StructuredGraph, GraphCallNode, InterfaceNode
from omni_flow.examples.personaplex import entry as entry_module
from omni_flow.examples.personaplex import request


class _CrossEvent:
    def __init__(self):
        self._flag = False
        self._lock = threading.Lock()
        self._waiters = []

    def is_set(self):
        return self._flag

    def set(self):
        with self._lock:
            self._flag = True
            waiters, self._waiters = self._waiters, []
        for loop, fut in waiters:
            if not fut.done():
                loop.call_soon_threadsafe(lambda f=fut: f.done() or f.set_result(True))

    async def wait(self):
        if self._flag:
            return True
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        with self._lock:
            if self._flag:
                return True
            self._waiters.append((loop, fut))
        return await fut


def _start_ephemeral_redis():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    directory = tempfile.mkdtemp(prefix="personaplex-backpressure-redis-")
    binary = os.environ.get("REDIS_SERVER_BIN", "/opt/omni-flow/redis/usr/bin/redis-server")
    if not os.path.isfile(binary):
        binary = "redis-server"
    proc = subprocess.Popen(
        [binary, "--bind", "127.0.0.1", "--port", str(port), "--save", "", "--appendonly", "no", "--dir", directory],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = redis.Redis(host="127.0.0.1", port=port)
    deadline = time.monotonic() + 5.0
    while True:
        try:
            if client.ping():
                client.close()
                return proc, port, directory
        except redis.ConnectionError:
            if time.monotonic() > deadline:
                proc.terminate()
                proc.wait(timeout=5)
                shutil.rmtree(directory, ignore_errors=True)
                raise
            time.sleep(0.01)


class NativeTestEntry(entry_module.PersonaPlexEntry):
    def __init__(self):
        marker = 'Placeholder(name="input_request")'
        root = GraphCallNode(role="entry", call_name="duplex_step", inputs_or=[[
            Dependency(source=marker, local_name=marker)]])
        frame = InterfaceNode(role="worker", interface_name="frame", inputs_or=[[
            Dependency(source=root.full_name, source_output="input_request", local_name="input_request")]])
        root.wait_outputs_or = [[Dependency(source=frame.full_name, source_output="value", local_name="value")]]
        plan = compile_graph(StructuredGraph(roles=["entry", "worker"], interface_nodes={frame.full_name:frame},
            graph_call_nodes={root.full_name:root}, all_nodes=[root,frame]))
        self._redis_proc, self._redis_port, self._redis_dir = _start_ephemeral_redis()
        owner = self
        class _Worker(RoleImpl):
            async def frame(self, meta, inputs):
                return await owner._run_frame(meta, inputs)
        worker_cfg = {"max_running_requests": 32}
        self._worker = _Worker(
            "worker", "", server_port=0, redis_host="127.0.0.1", redis_port=self._redis_port,
            config=worker_cfg, _compiled_plans={"duplex": plan}, memory_manager=NullMemoryManager(),
        )
        RoleImpl.__init__(
            self, "entry", "", server_port=0, redis_host="127.0.0.1", redis_port=self._redis_port,
            config=worker_cfg, _compiled_plans={"duplex": plan}, memory_manager=NullMemoryManager(),
        )
        self.outer_http_server = None
        self.calls = 0
        self.inputs = []

    def start(self):
        self._worker.start()
        self._worker._ensure_engine("duplex")
        super().start()
        self._worker.server_register.heartbeat()
        self.server_register.heartbeat()

    async def stop_async(self):
        try:
            await super().stop_async()
        finally:
            try:
                await self._worker.stop_async()
            finally:
                if self._redis_proc is not None:
                    self._redis_proc.terminate()
                    try:
                        self._redis_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._redis_proc.kill()
                shutil.rmtree(self._redis_dir, ignore_errors=True)

    async def _run_frame(self, meta, inputs):
        self.calls += 1
        self.inputs.append(inputs["input_request"])
        if hasattr(self, 'frame_body'):
            await self.frame_body(meta, inputs)
        else:
            await asyncio.sleep(0.5 if self.calls == 1 else 0.001)
        return {"value": True}


@pytest.mark.parametrize("partial_samples", [0, 17])
def test_slow_first_frame_keeps_native_receive_loop_progressing(tmp_path, partial_samples):
    import base64
    import json
    from omni_flow.utils.client import batch as native_client

    async def scenario():
        entry = NativeTestEntry()
        entry.start()
        entry._install_cancel_coordinator(asyncio.get_running_loop())
        server = HttpServer("127.0.0.1",0,loop=asyncio.get_running_loop())
        route = entry._handle_realtime
        assert route.kind == "http"
        async def forbidden(*args, **kwargs):
            raise AssertionError("native realtime must not enter Python graph-call orchestration")
        entry.graph_call_with_cancel = entry.start_graph_call = entry.cancel_graph_call = forbidden
        server.register_route("GET","/v1/realtime",route)
        server.start()
        pcm = np.zeros(40 * request.FRAME_SAMPLES + partial_samples, dtype="<f4")
        frame_count = 40 + bool(partial_samples)
        directory=tmp_path/"native"
        directory.mkdir()
        frames=directory/"frames.jsonl"
        frames.write_text("".join(json.dumps(dict(type="input_audio_buffer.append",format="pcm_f32le",sample_rate=24000,
            audio=base64.b64encode(pcm[offset:offset+request.FRAME_SAMPLES].tobytes()).decode()))+"\n"
            for offset in range(0,pcm.size,request.FRAME_SAMPLES)))
        plan=dict(version=1,concurrency=1,warmup_concurrency=1,timeout_s=5,sessions=[dict(measured=True,
            url=f"ws://127.0.0.1:{server.get_actual_port()}/v1/realtime?session_id=native-backpressure",
            hello=dict(type="session.created",sample_rate=24000,frame_samples=1920),flow=dict(kind="credit_stream",
                update=dict(type="session.update",persona="helpful",voice="NATF2.pt"),frames_file="frames.jsonl",
                commit=dict(type="input_audio_buffer.commit"),period_s=0,post_terminal_grace_s=.01,
                require_text=False,require_audio=False))])
        source,output=directory/"plan.json",directory/"events.json"
        source.write_text(json.dumps(plan))
        process=None
        try:
            process=await asyncio.create_subprocess_exec(native_client.executable(),"--ws-plan",str(source),"--output",str(output))
            assert await asyncio.wait_for(process.wait(),10)==0
            raw=json.loads(output.read_text())
            assert raw["passed"],raw
            row=raw["requests"][0]
            assert row["drained_ns"]>=row["terminal_ns"]>=row["start_ns"]
            assert int(row["protocol_metadata"]["native-input-frames"])==frame_count
            assert entry.calls == frame_count + 1
            assert len([event for event in row["events"] if b'response.frame.done' in base64.b64decode(event["data_base64"])])==frame_count+1
            assert [item["sequence_no"] for item in entry.inputs] == list(range(frame_count + 1))
            assert entry.inputs[0]["operation"] == "open"
            assert entry.inputs[-1]["operation"] == "flush"
        finally:
            if process is not None and process.returncode is None:
                process.terminate()
                await process.wait()
            await server.aclose()
            await entry.stop_async()
    asyncio.run(scenario())


def test_native_cancel_joins_forward_cleanup_before_reply_and_restarts_at_reset():
    import aiohttp
    import base64

    async def scenario():
        entry = NativeTestEntry()
        entered, closing, release = _CrossEvent(), _CrossEvent(), _CrossEvent()
        async def blocked(meta, inputs):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                closing.set()
                cleanup = asyncio.create_task(release.wait())
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        pass
        entry.frame_body = blocked
        entry.start()
        entry._install_cancel_coordinator(asyncio.get_running_loop())
        server = HttpServer("127.0.0.1",0,loop=asyncio.get_running_loop())
        server.register_route("GET","/v1/realtime",entry._handle_realtime)
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(f"http://127.0.0.1:{server.get_actual_port()}/v1/realtime?session_id=cancel-test") as ws:
                    assert (await ws.receive_json())["type"] == "session.created"
                    frame = {"type":"input_audio_buffer.append", "audio":base64.b64encode(bytes(1920*4)).decode()}
                    await ws.send_json(frame)
                    await asyncio.wait_for(entered.wait(),5)
                    await ws.send_json({"type":"response.cancel"})
                    await asyncio.wait_for(closing.wait(),5)
                    with pytest.raises(asyncio.TimeoutError):
                        await ws.receive(timeout=.05)
                    async def complete(meta, inputs):
                        pass
                    entry.frame_body = complete
                    sdk_call = asyncio.create_task(entry.start_graph_call(
                        "duplex_step", "cancel-test", {"input_request":{"source":"sdk"}},
                        gc_id="sdk-successor", cancel_pre_call=False))
                    await asyncio.sleep(.03)
                    assert not sdk_call.done(), "SDK must share the WebSocket physical-drain guard"
                    assert entry.calls == 1
                    release.set()
                    sdk_handle = await asyncio.wait_for(sdk_call,5)
                    await asyncio.wait_for(sdk_handle.wait(),5)
                    await sdk_handle.drain()
                    cancelled = await asyncio.wait_for(ws.receive_json(),5)
                    assert cancelled["type"] == "response.cancelled", cancelled
                    assert cancelled["reset_required"] is True
                    await ws.send_json(frame)
                    done = await asyncio.wait_for(ws.receive_json(),5)
                    assert done["type"] == "response.frame.done", done
                    assert done["sequence_no"] == 0
                    assert done["operation"] == "reset"
        finally:
            release.set()
            await server.aclose()
            await entry.stop_async()
    asyncio.run(scenario())


def test_failed_graph_keeps_socket_available_for_reset():
    import aiohttp
    import base64

    async def scenario():
        entry = NativeTestEntry()
        async def failing(meta, inputs):
            raise ValueError("injected frame failure")
        entry.frame_body = failing
        entry.start()
        entry._install_cancel_coordinator(asyncio.get_running_loop())
        server = HttpServer("127.0.0.1", 0, loop=asyncio.get_running_loop())
        server.register_route("GET", "/v1/realtime", entry._handle_realtime)
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.ws_connect(
                    f"http://127.0.0.1:{server.get_actual_port()}/v1/realtime?session_id=recover"
                ) as ws:
                    assert (await ws.receive_json())["type"] == "session.created"
                    frame = {"type": "input_audio_buffer.append",
                             "audio": base64.b64encode(bytes(1920 * 4)).decode()}
                    await ws.send_json(frame)
                    failed = await asyncio.wait_for(ws.receive_json(), 5)
                    assert failed["type"] == "error"
                    assert failed["reset_required"] is True
                    # Submitting into the failed queue must report an input
                    # error while retaining the same socket for session.reset.
                    await ws.send_json(frame)
                    rejected = await asyncio.wait_for(ws.receive_json(), 5)
                    assert rejected["type"] == "error"
                    assert rejected["reset_required"] is True
                    assert entry.calls == 1
                    async def complete(meta, inputs):
                        pass
                    entry.frame_body = complete
                    await ws.send_json({"type": "session.reset"})
                    assert (await asyncio.wait_for(ws.receive_json(), 5))["type"] == "session.reset"
                    await ws.send_json(frame)
                    done = await asyncio.wait_for(ws.receive_json(), 5)
                    assert done["type"] == "response.frame.done"
                    assert done["sequence_no"] == 0
                    assert done["operation"] == "reset"
        finally:
            await server.aclose()
            await entry.stop_async()
    asyncio.run(scenario())
