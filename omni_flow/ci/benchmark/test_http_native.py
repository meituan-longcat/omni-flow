"""Real socket contracts for interactive renderers using Rust HTTP ownership."""
import base64
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import pytest
from PIL import Image

from omni_flow.utils.client.sync_http import open_response
from omni_flow.compute_flow.llm.vla.client import post_action_request
from omni_flow.examples.qwen3_vl.request import post_completion
from omni_flow.examples.lance_pipeline.request import send_request


@contextmanager
def endpoint(body, *, status=200, stream=True, hold=None):
    seen = []
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *_): pass
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if hold:
                first, rest = body.split(b"\n\n", 1)
                self.wfile.write(first+b"\n\n")
                self.wfile.flush()
                hold.wait(5)
                self.wfile.write(rest)
            else:
                self.wfile.write(body)
            self.wfile.flush()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        if hold: hold.set()
        server.shutdown()
        server.server_close()
        thread.join()


def sse(value):
    return b"data: "+json.dumps(value).encode()+b"\n\n"


DONE = b"data: [DONE]\n\n"


def test_live_frame_reaches_renderer_before_response_drains():
    class Gate(threading.Event):
        server_wait_finished = False
        def wait(self, timeout=None):
            value = super().wait(timeout)
            self.server_wait_finished = True
            return value
    release = Gate()
    body = sse({"choices": [{"delta": {"content": "first"}}]})+DONE
    with endpoint(body, hold=release) as (url, seen):
        with open_response(url, {"stream": True}) as response:
            frames = iter(response)
            assert b"first" in next(frames)
            assert not release.server_wait_finished  # Server is still waiting for the renderer.
            release.set()
            assert b"[DONE]" in next(frames)
            with pytest.raises(StopIteration): next(frames)
            assert response.elapsed_ms >= 0
            assert response.row["terminal_ns"] <= response.row["drained_ns"]
        assert seen == [{"stream": True}]


def test_vla_and_text_frontends_preserve_wire_semantics():
    action = {"actions": [[.1, .2]], "model": "fixture"}
    body = sse({"choices": [{"delta": {"content": [{"type": "action", "action": action}]}}]})+DONE
    with endpoint(body) as (url, seen):
        values = post_action_request(url, {"input_params": {"input_request": {
            "model": "fixture", "observation": {"task": "move", "images": {}}}}}, timeout=3)
        assert values == [action]
        assert seen[0]["messages"][0]["content"][0]["text"] == "move"
    with endpoint(sse({"choices": [{"delta": {"content": "answer"}}]})+DONE) as (url, _):
        assert post_completion(url, {"stream": True}, timeout=3, raw=False, require_output=True) == "answer"
    with endpoint(json.dumps({"choices": [{"message": {"content": "plain"}}]}).encode(), stream=False) as (url, _):
        assert post_completion(url, {"stream": False}, timeout=3, raw=False) == "plain"


def test_media_frontend_retains_output_and_native_timing(tmp_path):
    source = io.BytesIO()
    Image.new("RGB", (4, 3)).save(source, format="PNG")
    image = "data:image/png;base64,"+base64.b64encode(source.getvalue()).decode()
    body = sse({"choices": [{"delta": {"content": [{"type": "image_url", "image_url": {"url": image}}]}}]})+DONE
    with endpoint(body) as (url, _):
        value = send_request(server=url, payload={"name": "generate", "input_params": {"input_request": {"model": "fixture"}}},
                             expected_media="image", output_media=tmp_path/"output.png", output_stream=io.StringIO())
    assert (value["width"], value["height"]) == (4, 3)
    assert value["e2e_ms"] >= value["ttft_ms"] >= 0


@pytest.mark.parametrize("body,status,match", [
    (b'{"error":"bad input"}', 400, "HTTP"),
    (sse({"choices": [{"delta": {"content": "partial"}}]}), 200, "terminal|DONE"),
])
def test_native_http_failures_remain_failures(body, status, match):
    with endpoint(body, status=status) as (url, _):
        with pytest.raises(RuntimeError, match=match):
            with open_response(url, {"stream": True}) as response:
                list(response)


@pytest.mark.parametrize("close_directly", [False, True])
def test_renderer_exception_closes_observer_then_joins_native_cancellation(close_directly):
    # Fill the observer beyond pipe capacity so a stopped consumer exercises
    # the EPIPE/TERM/join ordering, rather than a trivially empty pipe.
    body = sse({"choices": [{"delta": {"content": "first"}}]})
    body += sse({"choices": [{"delta": {"content": "x"*65536}}]})*32+DONE
    class RendererStopped(Exception): pass
    with endpoint(body) as (url, _):
        response = open_response(url, {"stream": True})
        if close_directly:
            assert b"first" in next(iter(response))
            response.close()
        else:
            with pytest.raises(RendererStopped):
                with response:
                    assert b"first" in next(iter(response))
                    raise RendererStopped()
        assert response._process.poll() is not None
        assert response._process.stdout.closed


def test_local_input_errors_do_not_launch_transport():
    with pytest.raises(ValueError):
        open_response("http://unused", {"bad": float("nan")})


def test_role_usage_and_ack_do_not_fabricate_first_output():
    from omni_flow.utils.client.sync_http import NativeResponse
    def row(values):
        return dict(status=200, start_ns=1_000_000, drained_ns=9_000_000,
                    events=[dict(observed_ns=2_000_000+i*1_000_000,
                                 data_base64=base64.b64encode(json.dumps(value).encode()).decode())
                            for i, value in enumerate(values)])
    passive = [{"choices": [{"delta": {"role": "assistant"}}]}, {"usage": {"completion_tokens": 0}},
               {"choices": [{"delta": {"content": [{"type": "omni_event", "name": "camera_ack", "data": {"ok": True}}]}}]}]
    response = NativeResponse(row(passive), "sse")
    assert response.first_output_ms is None
    response = NativeResponse(row(passive+[{"choices": [{"delta": {"reasoning_content": "thought"}}]}]), "sse")
    assert response.first_output_ms == 4


def test_control_json_requires_no_generated_output_schema():
    value = {"ok": True, "cancelled": []}
    with endpoint(json.dumps(value).encode(), stream=False) as (url, _):
        with open_response(url, {"stream": True}, framing="json") as response:
            assert json.load(response) == value
            assert response.first_output_ms is None


def test_http_failure_diagnostics_use_native_bounded_bytes_without_request_auth():
    from omni_flow.utils.client.sync_http import NativeHTTPError
    row = dict(status=502, error='HTTP 502', protocol_metadata=dict(
        http_error_body_base64=base64.b64encode(b'\xffupstream failed').decode(),
        http_error_body_truncated='false', response_body_bytes='16'))
    error = NativeHTTPError(row, 'http://user:password@localhost:8000/generate?api_key=private')
    assert error.status == 502 and error.body == b'\xffupstream failed' and error.row is row
    assert error.diagnostic['url'] == 'http://localhost:8000/generate'
    assert error.diagnostic['body'].startswith('\ufffd')
    assert all(secret not in str(error.__notes__) for secret in ('password', 'api_key', 'private'))
