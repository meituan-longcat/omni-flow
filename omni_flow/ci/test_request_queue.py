from __future__ import annotations

import json
import http.client
import socket
import threading
import time
import urllib.request
import urllib.error
import pytest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from omni_flow.ci.request_queue import CIRequestQueue


def _begin_request(owner, body):
    """Real downstream connection: dropping it must cancel the native job."""
    from urllib.parse import urlsplit
    url = urlsplit(owner.endpoint_url)
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=3)
    connection.request("POST", url.path or "/", body=body)
    response = connection.getresponse()
    assert response.status == 200
    return connection, response


def _wait_stats(owner, key, value):
    deadline = time.monotonic() + 3
    while owner.snapshot()[key] != value:
        assert time.monotonic() < deadline, owner.snapshot()
        time.sleep(0.005)


def test_model_discovery_preserves_upstream_catalog_without_inference_admission():
    observed = []

    class Upstream(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            observed.append((self.path, self.headers.get("Authorization")))
            status = 503 if self.path.endswith("?unavailable=1") else 200
            payload = json.dumps({"data": [{"id": "served-model"}]}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, _format, *_args):
            return

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    host, port = upstream.server_address
    request_queue = CIRequestQueue(
        f"http://{host}:{port}/prefix/v1/chat/completions", concurrency=1
    )
    request_queue.start()
    try:
        for path, expected_status in [
            ("/v1/models", 200),
            ("/prefix/v1/models", 200),
            ("/prefix/v1/models?unavailable=1", 503),
        ]:
            request = urllib.request.Request(
                request_queue.base_url + path,
                headers={"Authorization": "Bearer fixture"},
            )
            try:
                response = urllib.request.urlopen(request, timeout=3)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                assert response.status == expected_status
                assert json.load(response) == {"data": [{"id": "served-model"}]}
        assert observed == [
            ("/prefix/v1/models", "Bearer fixture"),
            ("/prefix/v1/models", "Bearer fixture"),
            ("/prefix/v1/models?unavailable=1", "Bearer fixture"),
        ]
        assert request_queue.snapshot()["accepted"] == 0
        assert request_queue.snapshot()["completed"] == 0
    finally:
        request_queue.stop()
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=3)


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
            payload = json.dumps(
                {
                    "id": f"chatcmpl-{body['index']}",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": str(body["index"]),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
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
        f"http://{host}:{port}/v1/chat/completions", concurrency=4, heartbeat_s=0.01
    )
    request_queue.start()

    def submit(index: int) -> int:
        request = urllib.request.Request(
            request_queue.endpoint_url,
            data=json.dumps({"index": index}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            completion = json.load(response)
        return int(completion["choices"][0]["message"]["content"])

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
        _wait_stats(request_queue, "completed", 12)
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
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            payload = b"data: [DONE]\n\n"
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
        f"http://{host}:{port}/v1/chat/completions", concurrency=1, heartbeat_s=0.01
    )
    request_queue.start()

    try:
        request = urllib.request.Request(
            request_queue.endpoint_url,
            data=b'{"model":"test","messages":[],"stream":true}',
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            frames = [line for line in response if line.strip()]
        assert terminal_written.is_set()
        assert frames == [b"data: [DONE]\n"]
        _wait_stats(request_queue, "completed", 1)
        assert request_queue.snapshot()["completed"] == 1
    finally:
        release_upstream.set()
        request_queue.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=5)


def test_stop_interrupts_active_http_reads_and_cancels_pending_requests():
    # Exercise both getresponse() (no headers) and HTTPResponse.readline()
    # (HTTP/1.0 transfers socket ownership out of HTTPConnection.sock).
    for send_headers in (False, True):
        entered = threading.Event()
        release = threading.Event()
        observed = []

        class Upstream(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                observed.append(self.rfile.read(int(self.headers['Content-Length'])))
                if send_headers:
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    self.wfile.flush()
                entered.set()
                release.wait(timeout=10)

            def log_message(self, *_args):
                pass

        upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        upstream_thread.start()
        host, port = upstream.server_address
        request_queue = CIRequestQueue(f'http://{host}:{port}/v1/chat/completions', concurrency=1)
        request_queue.start()
        process = request_queue._process
        try:
            first_connection, first_response = _begin_request(request_queue, b'first')
            assert entered.wait(timeout=3)
            second_connection, second_response = _begin_request(request_queue, b'pending')
            _wait_stats(request_queue, 'accepted', 2)
            started = time.monotonic()
            stats = request_queue.stop()
            assert time.monotonic() - started < 2
            assert process.poll() == 0
            assert not release.is_set(), 'queue stop must not depend on upstream exit'
            assert observed == [b'first']
            assert stats['cancelled'] == stats['accepted'] == 2
            assert stats['active'] == stats['queue_depth'] == 0
            assert stats['completed'] == stats['failed'] == 0
            for connection, response in ((first_connection, first_response), (second_connection, second_response)):
                assert b'CI request queue stopped' in response.read()
                response.close()
                connection.close()
            assert request_queue.stop() == stats
            request_queue.start()
            request_queue.stop()
        finally:
            release.set()
            request_queue.stop()
            upstream.shutdown()
            upstream.server_close()
            upstream_thread.join(timeout=3)


def test_cancel_active_request_releases_worker_without_stopping_queue():
    entered = threading.Event()
    release = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers['Content-Length']))
            if body == b'blocked':
                entered.set()
                release.wait(timeout=10)
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'ok\n')

        def log_message(self, *_args):
            pass

    upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    host, port = upstream.server_address
    request_queue = CIRequestQueue(f'http://{host}:{port}', concurrency=1)
    request_queue.start()
    try:
        first_connection, first_response = _begin_request(request_queue, b'blocked')
        assert entered.wait(timeout=3)
        second_connection, second_response = _begin_request(request_queue, b'healthy')
        _wait_stats(request_queue, 'accepted', 2)
        # Actual peer disconnect, while native upstream is waiting for headers.
        first_connection.sock.shutdown(socket.SHUT_RDWR)
        first_response.close()
        first_connection.close()
        assert second_response.read() == b'ok\n'
        second_response.close()
        second_connection.close()
        _wait_stats(request_queue, 'cancelled', 1)
        _wait_stats(request_queue, 'completed', 1)
        assert request_queue.snapshot()['completed'] == 1
    finally:
        release.set()
        request_queue.stop()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=3)


def test_mixed_executor_interrupt_wakes_http_before_join_and_preserves_interrupt():
    from omni_flow.ci.runner import _stop_senders_on_abort

    entered, release = threading.Event(), threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.flush()
            entered.set()
            release.wait(timeout=10)

        def log_message(self, *_args):
            pass

    upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    host, port = upstream.server_address
    sender = CIRequestQueue(f'http://{host}:{port}/v1/chat/completions', concurrency=1)
    sender.start()
    process = sender._process
    interrupted = KeyboardInterrupt('stop mixed run')

    def consume():
        request = urllib.request.Request(sender.endpoint_url, data=b'{}', headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=3) as response:
            return response.read()

    try:
        started = time.monotonic()
        with pytest.raises(KeyboardInterrupt) as caught:
            # Same order as the production mixed runner: queue abort runs
            # before ThreadPoolExecutor.__exit__ waits for HTTP consumers.
            with ThreadPoolExecutor(max_workers=1) as pool, _stop_senders_on_abort(sender):
                result = pool.submit(consume)
                assert entered.wait(timeout=3)
                raise interrupted
        assert caught.value is interrupted
        assert time.monotonic() - started < 2
        assert b'CI request queue stopped' in result.result()
        assert not release.is_set()
        assert process.poll() == 0
        assert sender.snapshot()['active'] == 0
    finally:
        release.set()
        sender.stop()
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=3)


def test_queue_cleanup_error_does_not_replace_original_interrupt():
    from omni_flow.ci.runner import _stop_senders_on_abort

    class FailedQueue:
        def stop(self):
            raise RuntimeError('physical sender drain failed')

    interrupted = KeyboardInterrupt('original interruption')
    with pytest.raises(KeyboardInterrupt) as caught:
        with _stop_senders_on_abort(FailedQueue()):
            raise interrupted
    assert caught.value is interrupted
    assert any('physical sender drain failed' in note for note in interrupted.__notes__)
