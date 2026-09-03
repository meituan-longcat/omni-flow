#!/usr/bin/env python3
"""Compare production IPC RPC transports across Python/Rust clients and servers.

The benchmark uses the real ``ZmqServer`` MessagePack envelope and exercises all
four combinations by default:

* Python DEALER client -> Python ROUTER server
* Rust DEALER client -> Python ROUTER server
* Python DEALER client -> Rust ROUTER server
* Rust DEALER client -> Rust ROUTER server

Each logical concurrent client owns one persistent DEALER. This is intentional:
the production Python client keeps a thread-local DEALER and the Rust client
keeps a thread-local Rust DEALER, so creating a socket per RPC would benchmark
connection setup rather than the request/reply hot path.
"""

import argparse
import asyncio
import concurrent.futures
import itertools
import json
import os
import statistics
import threading
import tempfile
import time
import uuid
from typing import Any, Dict, List, Sequence, Tuple

import msgpack
import zmq
import zmq.asyncio

from omni_flow.utils.zmq_server import ZmqServer


MODES = ("python", "rust")


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class IpcClientPool:
    """Run both client implementations on the same fixed executor topology.

    Both modes use exactly ``concurrency`` threads. Each executor thread owns a
    persistent DEALER in thread-local storage: a pyzmq DEALER for Python mode,
    and the extension's built-in thread-local DEALER for Rust mode. This avoids
    comparing asyncio scheduling in one mode against executor scheduling in the
    other, while still benchmarking each implementation's production cache.
    """

    def __init__(self, mode: str, ipc_path: str, concurrency: int):
        self._mode = mode
        self._ipc_path = ipc_path
        self._endpoint = f"ipc://{ipc_path}"
        self._state = threading.local()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix=f"ipc-bench-{mode}-client",
        )
        self._rust = None
        if mode == "rust":
            try:
                import omni_flow_zmq_rust
            except ImportError as exc:
                self._executor.shutdown(wait=True)
                raise RuntimeError(
                    "Rust client requested but omni_flow_zmq_rust is not installed"
                ) from exc
            if not hasattr(omni_flow_zmq_rust, "ipc_rpc"):
                self._executor.shutdown(wait=True)
                raise RuntimeError("Rust client requested but ipc_rpc is unavailable")
            self._rust = omni_flow_zmq_rust

    def _python_dealer(self):
        dealer = getattr(self._state, "dealer", None)
        if dealer is None:
            dealer = zmq.Context.instance().socket(zmq.DEALER)
            dealer.setsockopt(zmq.LINGER, 0)
            dealer.setsockopt_string(zmq.IDENTITY, uuid.uuid4().hex)
            dealer.connect(self._endpoint)
            self._state.dealer = dealer
        return dealer

    def _rpc_sync(self, payload: bytes, timeout_ms: int) -> Tuple[float, bytes]:
        started = time.perf_counter_ns()
        if self._mode == "rust":
            response = self._rust.ipc_rpc(self._ipc_path, payload, timeout_ms)
            return (time.perf_counter_ns() - started) / 1_000_000.0, bytes(response)
        dealer = self._python_dealer()
        dealer.send_multipart([b"", payload])
        poller = zmq.Poller()
        poller.register(dealer, zmq.POLLIN)
        if not dict(poller.poll(timeout_ms)).get(dealer, 0) & zmq.POLLIN:
            raise TimeoutError("Python IPC client request timed out")
        response = dealer.recv_multipart()
        return (time.perf_counter_ns() - started) / 1_000_000.0, response[-1]

    async def rpc(self, payload: bytes, timeout_ms: int) -> Tuple[float, bytes]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._rpc_sync, payload, timeout_ms,
        )

    def close(self) -> None:
        self._executor.shutdown(wait=True)


def selected_modes(value: str) -> Tuple[str, ...]:
    return MODES if value == "all" else (value,)


def decode_echo(response: bytes) -> Dict[str, Any]:
    decoded = msgpack.unpackb(response, raw=False)
    if not decoded.get("ok"):
        raise RuntimeError(f"unexpected echo response: {decoded!r}")
    return decoded


async def run_client_batch(
    client_mode: str,
    ipc_path: str,
    payload: bytes,
    concurrency: int,
    timeout_ms: int,
    request_count: int,
) -> Tuple[List[float], float]:
    pool = IpcClientPool(client_mode, ipc_path, concurrency)

    async def worker(_worker_id: int, count: int) -> List[float]:
        result: List[float] = []
        for _ in range(count):
            latency, response = await pool.rpc(payload, timeout_ms)
            decode_echo(response)
            result.append(latency)
        return result

    try:
        counts = [request_count // concurrency] * concurrency
        for index in range(request_count % concurrency):
            counts[index] += 1
        started = time.perf_counter()
        results = await asyncio.gather(*[
            worker(index, count) for index, count in enumerate(counts) if count
        ])
        elapsed = time.perf_counter() - started
        return list(itertools.chain.from_iterable(results)), elapsed
    finally:
        pool.close()


async def run_combination(
    server_mode: str,
    client_mode: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    os.environ["__OMNI_FLOW_USE_RUST_ZMQ_IPC_SERVER__"] = (
        "1" if server_mode == "rust" else "0"
    )
    # The direct dispatcher is part of the Rust server's current hot path and
    # avoids benchmarking the obsolete executor future.result() path.
    os.environ["__OMNI_FLOW_RUST_IPC_DIRECT_LOOP_DISPATCH__"] = "1"
    ipc_path = os.path.join(
        tempfile.gettempdir(), f"omni_flow_router_bench_{uuid.uuid4().hex}.ipc",
    )
    server = ZmqServer(
        "127.0.0.1", 0, f"router-bench-{server_mode}",
        ipc_path=ipc_path, ipc_max_workers=args.workers,
    )

    async def echo(request):
        return {"ok": True, "echo": await request.json()}

    server.register_route("/echo", echo)
    server.start()
    try:
        payload = msgpack.packb(
            {
                "__path__": "/echo",
                "data": {"payload": "x" * args.payload_bytes},
                "__ts__": time.time(),
            },
            use_bin_type=True,
        )
        # Use the same persistent-client topology for warmup and measurement.
        await run_client_batch(
            client_mode, ipc_path, payload, args.concurrency,
            args.timeout_ms, args.warmup,
        )
        rounds = []
        for _ in range(args.rounds):
            latencies, elapsed = await run_client_batch(
                client_mode, ipc_path, payload, args.concurrency,
                args.timeout_ms, args.requests,
            )
            rounds.append((latencies, elapsed))

        latencies = [value for batch, _ in rounds for value in batch]
        summary: Dict[str, Any] = {
            "client_mode": client_mode,
            "server_mode": server_mode,
            "rounds": args.rounds,
            "requests_per_round": args.requests,
            "concurrency": args.concurrency,
            "warmup_requests": args.warmup,
            "payload_bytes": args.payload_bytes,
            "server_workers": args.workers,
            "client_executor_workers": args.concurrency,
            "client_executor_model": "fixed_thread_pool_per_mode",
            "latency_ms": {
                "avg": round(statistics.mean(latencies), 3),
                "p50": round(percentile(latencies, 0.50), 3),
                "p95": round(percentile(latencies, 0.95), 3),
                "p99": round(percentile(latencies, 0.99), 3),
            },
            "throughput_req_per_s": round(
                len(latencies) / sum(elapsed for _, elapsed in rounds), 3,
            ),
        }
        if server_mode == "rust" and server._rust_ipc_router is not None:
            count, average_us, max_us = server._rust_ipc_router.egress_stats()
            summary["rust_server_egress"] = {
                "reply_count": count,
                "avg_queue_to_send_us": round(average_us, 3),
                "max_queue_to_send_us": round(max_us, 3),
            }
        return summary
    finally:
        server.stop()
        try:
            os.unlink(ipc_path)
        except FileNotFoundError:
            pass


async def main_async(args: argparse.Namespace) -> None:
    summaries = []
    for server_mode in selected_modes(args.server_mode):
        for client_mode in selected_modes(args.client_mode):
            summaries.append(await run_combination(server_mode, client_mode, args))
    print(json.dumps({"results": summaries}, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server-mode", choices=("all", *MODES), default="all",
        help="server implementation to benchmark (default: all)",
    )
    parser.add_argument(
        "--client-mode", choices=("all", *MODES), default="all",
        help="client implementation to benchmark (default: all)",
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--requests", type=int, default=128,
                        help="total measured requests per round")
    parser.add_argument("--concurrency", type=int, default=32,
                        help="persistent logical clients per round")
    parser.add_argument("--warmup", type=int, default=64,
                        help="total warmup requests")
    parser.add_argument("--payload-bytes", type=int, default=256)
    parser.add_argument("--workers", type=int, default=32,
                        help="Python/Rust server handler worker count")
    parser.add_argument("--timeout-ms", type=int, default=5000)
    args = parser.parse_args()
    for name in ("rounds", "requests", "concurrency", "workers", "timeout_ms"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0 or args.payload_bytes < 0:
        parser.error("--warmup and --payload-bytes must be non-negative")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
