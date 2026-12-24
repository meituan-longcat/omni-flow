"""Process-safe fixtures for real token-path cluster smoke tests."""

from __future__ import annotations

import asyncio
import contextlib
import multiprocessing
import os
import signal
import socket
import subprocess
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry


HARD_TIMEOUT_S = 10.0
REMOTE_CONTEXT_IDLE_TTL_SEC = 0.1


def unused_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_tcp(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.1)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.02)
    raise TimeoutError(f"port 127.0.0.1:{port} did not open in {timeout}s")


def terminate(process: subprocess.Popen, timeout: float = 3.0) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout)


@dataclass
class RedisProcess:
    process: subprocess.Popen
    port: int
    directory: Path

    def client(self, *, decode_responses: bool = True):
        return redis.Redis(
            host="127.0.0.1",
            port=self.port,
            decode_responses=decode_responses,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
            retry=Retry(NoBackoff(), 0),
        )

    def stop(self) -> None:
        terminate(self.process)


@contextlib.contextmanager
def running_redis(binary: str) -> Iterator[RedisProcess]:
    port = unused_tcp_port()
    with tempfile.TemporaryDirectory(prefix="omni-flow-control-flow-redis-") as directory:
        path = Path(directory)
        process = subprocess.Popen(
            [
                binary,
                "--bind", "127.0.0.1",
                "--port", str(port),
                "--dir", str(path),
                "--save", "",
                "--appendonly", "yes",
                "--appendfsync", "always",
                "--daemonize", "no",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        server = RedisProcess(process, port, path)
        try:
            wait_tcp(port)
            client = server.client()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                try:
                    if client.ping():
                        break
                except redis.RedisError:
                    time.sleep(0.02)
            else:
                raise TimeoutError("redis-server accepted TCP but did not answer PING")
            yield server
        finally:
            server.stop()


def kill_process_group(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=3.0)


class _ClusterMemoryManager:
    # This scalar-only cluster fixture supplies no Data Flow media pool.
    supports_media = False
    """Process-local MM boundary stub; it never owns shared-memory resources."""

    def __init__(self) -> None:
        self.releases: list[tuple[str, str]] = []

    async def release_tmp_cache_async(self, gc_id: str, session_id: str) -> None:
        self.releases.append((gc_id, session_id))

    def global_params_final_handle(self) -> None:
        return None

    def get_real_tensor(self, value: Any) -> Any:
        return value


def _cluster_plan():
    from omni_flow.control_flow.graph import compile_graph
    from omni_flow.control_flow.graph.graph_parser import (
        Dependency,
        Graph,
        GraphCallNode,
        InterfaceNode,
    )

    marker = 'Placeholder(name="value")'
    root = GraphCallNode(
        role="entry",
        call_name="run",
        inputs_or=[[Dependency(source=marker, local_name=marker)]],
    )
    worker = InterfaceNode(
        role="worker",
        interface_name="work",
        inputs_or=[[
            Dependency(
                source=root.full_name,
                source_output="value",
                local_name="value",
            )
        ]],
    )
    root.wait_outputs_or = [[
        Dependency(
            source=worker.full_name,
            source_output="answer",
            local_name="answer",
        ),
        Dependency(
            source=worker.full_name,
            source_output="replica",
            local_name="replica",
        ),
    ]]
    graph = Graph(
        roles=["entry", "worker"],
        interface_nodes={worker.full_name: worker},
        graph_call_nodes={root.full_name: root},
        all_nodes=[root, worker],
    )
    return compile_graph(graph)


def _role_process_main(
    connection,
    *,
    role_name: str,
    replica: str,
    port: int,
    redis_port: int,
) -> None:
    """Own one real Role/ZmqServer/ServiceRegistry stack in a fresh process."""

    role = None
    try:
        os.environ["__OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__"] = str(
            REMOTE_CONTEXT_IDLE_TTL_SEC
        )
        from omni_flow.control_flow.discovery import ServiceRegistry
        from omni_flow.control_flow.roles import RoleImpl
        from omni_flow.control_flow_rust.sdk.transport_zmq import ZmqServer

        class ClusterRole(RoleImpl):
            async def work(self, meta, inputs):
                if inputs["value"] < 0:
                    await asyncio.Event().wait()
                return {
                    "answer": inputs["value"] * 2,
                    "replica": replica,
                }

            def cancel_work(self, session_id, gc_id):
                self.cancel_hooks.append((session_id, gc_id))

        server = ZmqServer(
            host="127.0.0.1",
            port=port,
            role_name=f"{role_name}-{replica}",
        )
        registry = ServiceRegistry(
            role_name=role_name,
            ip="127.0.0.1",
            port=port,
            dp_size=1,
            redis_host="127.0.0.1",
            redis_port=redis_port,
            heartbeat_interval=0.05,
            query_interval=0.05,
        )
        memory_manager = _ClusterMemoryManager()
        role = ClusterRole(
            role_name,
            "",
            _compiled_plans={"graph-v1": _cluster_plan()},
            http_server=server,
            service_registry=registry,
            memory_manager=memory_manager,
            server_port=port,
            redis_host="127.0.0.1",
            redis_port=redis_port,
        )
        # Injected infrastructure retains the old public startup shape; publish
        # the exact endpoint before Role builds its token-path transport adapter.
        role.ip = "127.0.0.1"
        role.port = port
        role.instance_id = f"127.0.0.1:{port}"
        role.cancel_hooks = []
        role.start()
        connection.send({
            "ok": True,
            "kind": "ready",
            "pid": os.getpid(),
            "role": role_name,
            "replica": replica,
            "port": port,
            "boot_id": role.boot_id,
        })

        pending_graph_calls = {}

        async def call_graph(command):
            handle = await role.start_graph_call(
                "run",
                command["session_id"],
                {"value": command["value"]},
                gc_id=command["gc_id"],
                cancel_pre_call=False,
            )
            results = await handle.wait()
            return [item.to_dict() for item in results]

        def submit(coroutine, timeout=HARD_TIMEOUT_S):
            future = asyncio.run_coroutine_threadsafe(
                coroutine, role.http_server.worker_loop
            )
            return future.result(timeout=timeout)

        while True:
            command = connection.recv()
            operation = command.get("operation")
            if operation == "stop":
                connection.send({"ok": True, "kind": "stopping"})
                break
            if operation == "status":
                connection.send({
                    "ok": True,
                    "kind": "status",
                    "alive": role.is_alive(),
                    "boot_id": role.boot_id,
                    "pid": os.getpid(),
                })
                continue
            if operation == "graph_call":
                try:
                    results = submit(call_graph(command))
                except BaseException as exc:
                    connection.send({
                        "ok": False,
                        "kind": "graph_call",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    })
                else:
                    connection.send({
                        "ok": True,
                        "kind": "graph_call",
                        "results": results,
                    })
                continue
            if operation == "graph_start":
                gc_id = command["gc_id"]
                if gc_id in pending_graph_calls:
                    connection.send({
                        "ok": False,
                        "kind": "graph_start",
                        "error": f"duplicate pending gc_id {gc_id!r}",
                    })
                    continue
                pending_graph_calls[gc_id] = asyncio.run_coroutine_threadsafe(
                    call_graph(command), role.http_server.worker_loop
                )
                connection.send({"ok": True, "kind": "graph_start", "gc_id": gc_id})
                continue
            if operation == "graph_wait":
                gc_id = command["gc_id"]
                future = pending_graph_calls.get(gc_id)
                if future is None:
                    connection.send({
                        "ok": False,
                        "kind": "graph_wait",
                        "error": f"unknown pending gc_id {gc_id!r}",
                    })
                    continue
                try:
                    results = future.result(timeout=HARD_TIMEOUT_S)
                except BaseException as exc:
                    connection.send({
                        "ok": False,
                        "kind": "graph_wait",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    })
                else:
                    pending_graph_calls.pop(gc_id, None)
                    connection.send({
                        "ok": True,
                        "kind": "graph_wait",
                        "results": results,
                    })
                continue
            if operation == "cancel_gc":
                try:
                    cancelled_gc_ids = submit(role.cancel_graph_call(
                        command["session_id"],
                        command["gc_id"],
                        wait=bool(command.get("wait", True)),
                        cancel_id=command.get("cancel_id"),
                        reason=command.get("reason", "cluster cancel"),
                        timeout=float(command.get("timeout_s", 3.0)),
                    ), timeout=float(command.get("timeout_s", 3.0)) + 1.0)
                except BaseException as exc:
                    connection.send({
                        "ok": False,
                        "kind": "cancel_gc",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    })
                else:
                    connection.send({
                        "ok": True,
                        "kind": "cancel_gc",
                        "state": "drained",
                        "target_gc_ids": cancelled_gc_ids,
                    })
                continue
            if operation == "snapshot":
                async def snapshot():
                    tasks = [
                        task.get_name() for task in asyncio.all_tasks()
                        if task is not asyncio.current_task() and not task.done()
                    ]
                    contexts = sum(
                        len(getattr(engine, "_contexts", {}))
                        for engine in role._engines.values()
                    )
                    with role._active_cancel_lock:
                        cancel_interfaces = sorted(
                            (
                                request.session_id,
                                request.gc_id,
                                interface,
                            )
                            for request, interface
                            in role._active_cancel_interfaces
                        )
                    return {
                        "tasks": sorted(tasks),
                        "contexts": contexts,
                        "cancel_interfaces": cancel_interfaces,
                        "releases": list(memory_manager.releases),
                        "cancel_hooks": list(role.cancel_hooks),
                    }

                connection.send({
                    "ok": True,
                    "kind": "snapshot",
                    **submit(snapshot(), timeout=3.0),
                })
                continue
            connection.send({
                "ok": False,
                "kind": "command",
                "error": f"unknown operation {operation!r}",
            })
    except BaseException as exc:
        with contextlib.suppress(BrokenPipeError, EOFError, OSError):
            connection.send({
                "ok": False,
                "kind": "startup",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
    finally:
        if role is not None:
            with contextlib.suppress(BaseException):
                role.stop()
        connection.close()


@dataclass
class RoleProcess:
    process: multiprocessing.Process
    connection: Any
    ready: dict[str, Any]

    @classmethod
    def start(
        cls,
        *,
        role_name: str,
        replica: str,
        port: int,
        redis_port: int,
    ) -> "RoleProcess":
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=_role_process_main,
            kwargs={
                "connection": child,
                "role_name": role_name,
                "replica": replica,
                "port": port,
                "redis_port": redis_port,
            },
            name=f"control-flow-{role_name}-{replica}",
        )
        process.start()
        child.close()
        if not parent.poll(HARD_TIMEOUT_S):
            process.terminate()
            process.join(timeout=3.0)
            raise TimeoutError(f"{process.name} did not report ready")
        ready = parent.recv()
        if not ready.get("ok"):
            process.join(timeout=3.0)
            raise RuntimeError(
                f"{process.name} startup failed: {ready.get('error')}\n"
                f"{ready.get('traceback', '')}"
            )
        return cls(process, parent, ready)

    def request(self, operation: str, **payload: Any) -> dict[str, Any]:
        if not self.process.is_alive():
            raise RuntimeError(
                f"{self.process.name} exited with {self.process.exitcode}"
            )
        self.connection.send({"operation": operation, **payload})
        if not self.connection.poll(HARD_TIMEOUT_S + 2.0):
            raise TimeoutError(f"{self.process.name} {operation} timed out")
        return self.connection.recv()

    def stop(self) -> None:
        if self.process.is_alive():
            with contextlib.suppress(BrokenPipeError, EOFError, OSError, TimeoutError):
                self.request("stop")
            self.process.join(timeout=5.0)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=3.0)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=3.0)
        self.connection.close()


@dataclass
class RoleCluster:
    entry: RoleProcess
    workers: tuple[RoleProcess, RoleProcess]

    @property
    def processes(self) -> tuple[RoleProcess, ...]:
        return (self.entry, *self.workers)

    def stop(self) -> None:
        for role in reversed(self.processes):
            role.stop()


def wait_role_replicas(server: RedisProcess, role_name: str, count: int) -> None:
    client = server.client()
    deadline = time.monotonic() + HARD_TIMEOUT_S
    key = f"omni:role_index:{role_name}"
    while time.monotonic() < deadline:
        members = client.smembers(key)
        if len(members) >= count and all(client.exists(member) for member in members):
            return
        time.sleep(0.02)
    raise TimeoutError(
        f"service discovery did not publish {count} {role_name!r} replicas"
    )


@contextlib.contextmanager
def running_role_cluster(server: RedisProcess) -> Iterator[RoleCluster]:
    roles: list[RoleProcess] = []
    try:
        for replica in ("worker-a", "worker-b"):
            roles.append(RoleProcess.start(
                role_name="worker",
                replica=replica,
                port=unused_tcp_port(),
                redis_port=server.port,
            ))
        wait_role_replicas(server, "worker", 2)
        entry = RoleProcess.start(
            role_name="entry",
            replica="entry",
            port=unused_tcp_port(),
            redis_port=server.port,
        )
        roles.append(entry)
        wait_role_replicas(server, "entry", 1)
        cluster = RoleCluster(entry, (roles[0], roles[1]))
        if len({item.ready["boot_id"] for item in cluster.processes}) != 3:
            raise AssertionError("each role process must advertise a unique boot_id")
        yield cluster
    finally:
        for role in reversed(roles):
            role.stop()
