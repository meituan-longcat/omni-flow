from __future__ import annotations

import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from omni_flow.ci.request_queue import CIRequestQueue


def test_fifo_queue_is_the_only_bounded_sender_to_the_service():
    lock = threading.Lock()
    observed = {"active": 0, "max_active": 0, "order": []}
    release_upstream = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                observed["active"] += 1
                observed["max_active"] = max(
                    observed["max_active"], observed["active"]
                )
                observed["order"].append(body["index"])
            assert release_upstream.wait(timeout=5)
            time.sleep(0.02)
            payload = (
                json.dumps({"kind": "finish", "data": {"index": body["index"]}})
                + "\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            with lock:
                observed["active"] -= 1

        def log_message(self, _format, *_args):
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    host, port = upstream.server_address
    request_queue = CIRequestQueue(
        f"http://{host}:{port}/request", concurrency=4, heartbeat_s=0.01
    )
    request_queue.start()

    def submit(index: int) -> int:
        request = urllib.request.Request(
            request_queue.endpoint_url,
            data=json.dumps({"index": index}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            frames = [json.loads(line) for line in response if line.strip()]
        return frames[-1]["data"]["index"]

    try:
        with ThreadPoolExecutor(max_workers=12) as pool:
            futures = []
            for index in range(12):
                futures.append(pool.submit(submit, index))
                deadline = time.monotonic() + 5
                while request_queue.snapshot()["accepted"] < index + 1:
                    assert time.monotonic() < deadline
                    time.sleep(0.005)
            release_upstream.set()
            results = [future.result() for future in futures]
        snapshot = request_queue.snapshot()
    finally:
        request_queue.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=5)

    assert results == list(range(12))
    assert observed["max_active"] == 4
    # FIFO assigns work in sequence order. Four senders can reach the HTTP
    # server in a different order inside one active window, but no request may
    # overtake a full window of earlier requests.
    assert sorted(observed["order"][:4]) == list(range(4))
    assert all(
        index <= position + 3 for position, index in enumerate(observed["order"])
    )
    assert snapshot["accepted"] == snapshot["completed"] == 12
    assert snapshot["max_active"] == 4
    assert snapshot["max_queue_depth"] >= 4


def test_queue_finishes_on_terminal_frame_without_upstream_eof():
    release_upstream = threading.Event()
    terminal_written = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            payload = b'{"kind":"finish","data":{"ok":true}}\n'
            self.wfile.write(f"{len(payload):x}\r\n".encode() + payload + b"\r\n")
            self.wfile.flush()
            terminal_written.set()
            # Reproduce an Entry transport teardown which has not reached EOF.
            release_upstream.wait(timeout=5)

        def log_message(self, _format, *_args):
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    host, port = upstream.server_address
    request_queue = CIRequestQueue(
        f"http://{host}:{port}/request", concurrency=1, heartbeat_s=0.01
    )
    request_queue.start()

    try:
        request = urllib.request.Request(
            request_queue.endpoint_url,
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            frames = [json.loads(line) for line in response if line.strip()]
        assert terminal_written.is_set()
        assert frames == [{"kind": "finish", "data": {"ok": True}}]
        assert request_queue.snapshot()["completed"] == 1
    finally:
        release_upstream.set()
        request_queue.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=5)
