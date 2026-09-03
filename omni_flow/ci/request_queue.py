"""Deployment-wide FIFO request queue for local CI model services."""

from __future__ import annotations

import http.client
import json
import queue
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


_STOP = object()


@dataclass
class _QueuedRequest:
    sequence: int
    body: bytes
    headers: dict[str, str]
    enqueued_at: float = field(default_factory=time.monotonic)
    events: queue.Queue[tuple[str, Any]] = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    active: bool = False


class CIRequestQueue:
    """Queue prepared HTTP requests and forward at bounded concurrency.

    Benchmark processes remain independent producers.  They submit fully
    materialized request bodies to this local endpoint; a fixed worker pool is
    the only component allowed to contact the model service.  This makes the
    configured concurrency deployment-wide instead of multiplying it by the
    number of concurrently running benchmarks.
    """

    def __init__(
        self,
        upstream_url: str,
        *,
        concurrency: int,
        heartbeat_s: float = 5.0,
    ) -> None:
        if concurrency < 1:
            raise ValueError("request queue concurrency must be positive")
        if heartbeat_s <= 0:
            raise ValueError("request queue heartbeat must be positive")
        parsed = urllib.parse.urlsplit(upstream_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"invalid request queue upstream URL: {upstream_url!r}")
        self.upstream_url = upstream_url
        self.concurrency = concurrency
        self.heartbeat_s = heartbeat_s
        self._parsed_upstream = parsed
        self._pending: queue.Queue[_QueuedRequest | object] = queue.Queue()
        self._lock = threading.Lock()
        self._sequence = 0
        self._stats = {
            "accepted": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
            "active": 0,
            "max_active": 0,
            "queue_depth": 0,
            "max_queue_depth": 0,
        }
        self._server: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._workers: list[threading.Thread] = []

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("request queue is not started")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def endpoint_url(self) -> str:
        path = self._parsed_upstream.path or "/request"
        query = f"?{self._parsed_upstream.query}" if self._parsed_upstream.query else ""
        return f"{self.base_url}{path}{query}"

    @property
    def environment(self) -> dict[str, str]:
        return {
            "OMNI_CI_SERVICE_BASE_URL": self.base_url,
            "OMNI_CI_SERVICE_ENDPOINT": self.endpoint_url,
        }

    def start(self) -> None:
        if self._server is not None:
            raise RuntimeError("request queue is already started")
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def do_GET(self) -> None:  # noqa: N802
                if self.path not in {"/health", "/__omni_ci_queue/health"}:
                    self.send_error(404)
                    return
                payload = json.dumps(owner.snapshot(), sort_keys=True).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:  # noqa: N802
                length_text = self.headers.get("Content-Length")
                if length_text is None:
                    self.send_error(411, "Content-Length is required")
                    return
                try:
                    length = int(length_text)
                except ValueError:
                    self.send_error(400, "invalid Content-Length")
                    return
                body = self.rfile.read(length)
                job = owner._enqueue(
                    body,
                    {
                        name: value
                        for name, value in self.headers.items()
                        if name.lower() in {"accept", "content-type"}
                    },
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while True:
                        try:
                            kind, value = job.events.get(timeout=owner.heartbeat_s)
                        except queue.Empty:
                            value = json.dumps(
                                {
                                    "kind": "wait",
                                    "data": {
                                        "ci_queue": {
                                            "sequence": job.sequence,
                                            "state": owner._job_state(job),
                                        }
                                    },
                                },
                                separators=(",", ":"),
                            ).encode("utf-8") + b"\n"
                            self.wfile.write(value)
                            self.wfile.flush()
                            continue
                        if kind == "line":
                            self.wfile.write(value)
                            self.wfile.flush()
                        elif kind == "error":
                            payload = json.dumps(
                                {"kind": "error", "data": str(value)},
                                separators=(",", ":"),
                            ).encode("utf-8") + b"\n"
                            self.wfile.write(payload)
                            self.wfile.flush()
                        elif kind == "done":
                            break
                except (BrokenPipeError, ConnectionResetError):
                    owner._cancel(job)

            def log_message(self, _format: str, *_args: object) -> None:
                return

        class Server(ThreadingHTTPServer):
            daemon_threads = True

        self._server = Server(("127.0.0.1", 0), Handler)
        self._workers = [
            threading.Thread(
                target=self._worker,
                name=f"omni-ci-request-sender-{index}",
                daemon=True,
            )
            for index in range(self.concurrency)
        ]
        for worker in self._workers:
            worker.start()
        self._server_thread = threading.Thread(
            target=self._server.serve_forever,
            name="omni-ci-request-queue",
            daemon=True,
        )
        self._server_thread.start()

    def stop(self) -> dict[str, Any]:
        server = self._server
        if server is None:
            return self.snapshot()
        server.shutdown()
        server.server_close()
        for _ in self._workers:
            self._pending.put(_STOP)
        for worker in self._workers:
            worker.join(timeout=10)
        if self._server_thread is not None:
            self._server_thread.join(timeout=10)
        result = self.snapshot()
        self._server = None
        self._server_thread = None
        self._workers = []
        return result

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": "1.0",
                "upstream_url": self.upstream_url,
                "concurrency": self.concurrency,
                **self._stats,
            }

    def _enqueue(self, body: bytes, headers: dict[str, str]) -> _QueuedRequest:
        with self._lock:
            sequence = self._sequence
            self._sequence += 1
            job = _QueuedRequest(sequence, body, headers)
            self._stats["accepted"] += 1
            self._stats["queue_depth"] += 1
            self._stats["max_queue_depth"] = max(
                self._stats["max_queue_depth"], self._stats["queue_depth"]
            )
        self._pending.put(job)
        return job

    def _cancel(self, job: _QueuedRequest) -> None:
        if not job.cancelled.is_set():
            job.cancelled.set()

    def _job_state(self, job: _QueuedRequest) -> str:
        with self._lock:
            return "active" if job.active else "queued"

    def _worker(self) -> None:
        while True:
            item = self._pending.get()
            if item is _STOP:
                self._pending.task_done()
                return
            assert isinstance(item, _QueuedRequest)
            job = item
            with self._lock:
                self._stats["queue_depth"] -= 1
                if job.cancelled.is_set():
                    self._stats["cancelled"] += 1
                    job.events.put(("done", None))
                    self._pending.task_done()
                    continue
                job.active = True
                self._stats["active"] += 1
                self._stats["max_active"] = max(
                    self._stats["max_active"], self._stats["active"]
                )
            failed = False
            try:
                self._forward(job)
            except Exception as error:  # noqa: BLE001
                failed = True
                job.events.put(("error", f"CI request queue upstream failed: {error}"))
            finally:
                with self._lock:
                    job.active = False
                    self._stats["active"] -= 1
                    if job.cancelled.is_set():
                        self._stats["cancelled"] += 1
                    elif failed:
                        self._stats["failed"] += 1
                    else:
                        self._stats["completed"] += 1
                job.events.put(("done", None))
                self._pending.task_done()

    def _forward(self, job: _QueuedRequest) -> None:
        parsed = self._parsed_upstream
        connection_type = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        connection = connection_type(parsed.hostname, parsed.port, timeout=None)
        path = parsed.path or "/request"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        headers = {**job.headers, "Content-Length": str(len(job.body))}
        try:
            connection.request("POST", path, body=job.body, headers=headers)
            response = connection.getresponse()
            if not 200 <= response.status < 300:
                detail = response.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {response.status}: {detail}")
            while not job.cancelled.is_set():
                line = response.readline()
                if not line:
                    break
                job.events.put(("line", line))
                if self._is_terminal_ndjson_line(line):
                    break
        finally:
            connection.close()

    @staticmethod
    def _is_terminal_ndjson_line(line: bytes) -> bool:
        """Recognize the graph stream's terminal frame without waiting for EOF.

        Entry can finish the graph before its HTTP transport teardown has
        completed.  Treating socket EOF as the only completion signal leaves a
        request-queue worker and its downstream benchmark blocked even though
        the protocol already delivered a definitive result.
        """

        try:
            frame = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return False
        return isinstance(frame, dict) and frame.get("kind") in {"finish", "error"}


__all__ = ["CIRequestQueue"]
