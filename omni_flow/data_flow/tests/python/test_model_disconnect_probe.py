import json

import pytest

from omni_flow.data_flow.scripts import probe_model_disconnect as probe


@pytest.mark.parametrize("line,expected", [
    (": heartbeat", False), ("data: [DONE]", False),
    ('data: {"choices":[{"delta":{"role":"assistant"}}]}', False),
    ('data: {"choices":[{"delta":{"content":"one"}}]}', True),
])
def test_disconnect_waits_actual_output_not_role_or_terminal(line, expected):
    assert bool(probe.output_event(line)) is expected


def test_model_error_is_not_successful_disconnect():
    with pytest.raises(RuntimeError, match="model error"):
        probe.output_event('data: {"error":"unavailable"}')


def test_health_requires_complete_lifecycle_counters():
    class Client:
        def call_json(self, request):
            return json.dumps(dict(ready=True, epoch="original", tmp_used_bytes=0))
    with pytest.raises(RuntimeError, match="missing native lifecycle counter"):
        probe.health(Client())


def test_restart_cannot_pass_drain_with_empty_replacement_mm(monkeypatch):
    monkeypatch.setattr(probe, "process_identity", lambda pid: "replacement")
    class Client:
        def call_json(self, request):
            raise AssertionError("must reject participant change before querying empty resources")
    with pytest.raises(RuntimeError, match="model participant changed"):
        probe.drain(Client(), 1, {123: "original"})


@pytest.mark.parametrize("epoch", [None, "replacement"])
def test_mm_restart_or_missing_identity_cannot_pass_drain(epoch):
    class Client:
        def call_json(self, request):
            return json.dumps(dict(ready=True, epoch=epoch,
                                   **{key: 0 for key in probe.COUNTERS}))
    with pytest.raises(RuntimeError, match="native MM"):
        probe.drain(Client(), 1, mm_epoch="original")


def test_same_mm_with_all_resources_drained_passes():
    class Client:
        def call_json(self, request):
            return json.dumps(dict(ready=True, epoch="original",
                                   **{key: 0 for key in probe.COUNTERS}))
    assert probe.drain(Client(), 1, mm_epoch="original")["epoch"] == "original"


def test_native_phase_disconnects_after_content_then_recovers_over_real_sockets(tmp_path):
    import contextlib
    import threading
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    closed=[];payloads=[]
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])));payloads.append(payload)
            prefix=b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\ndata: {"choices":[{"delta":{"content":"one"}}]}\n\n'
            disconnect=payload['max_tokens']==4096
            body=prefix if disconnect else prefix+b'data: [DONE]\n\n'
            self.send_response(200);self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(body)+(4096 if disconnect else 0)));self.end_headers()
            with contextlib.suppress(BrokenPipeError,ConnectionResetError):self.wfile.write(body);self.wfile.flush()
            if disconnect:
                self.connection.settimeout(2)
                closed.append(self.connection.recv(1)==b'')
                self.close_connection=True
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    url=f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
    try:
        rows=probe.run_requests(url,'fixture',True,2,5,tmp_path/'disconnect')
        assert len(rows)==2 and all(row['outputs']==1 and row['disconnected'] and not row['terminal'] for row in rows)
        # Native process has returned only after every transport driver joined.
        recovery=probe.run_requests(url,'fixture',False,1,5,tmp_path/'recovery')[0]
        assert recovery['outputs']==1 and recovery['terminal'] and not recovery['disconnected']
        assert closed==[True,True]
        assert len({payload['session_id'] for payload in payloads})==3
        assert all(row['arrival']['drained_ns']>=row['arrival']['start_ns'] for row in rows+[recovery])
    finally:server.shutdown();server.server_close();thread.join(5)
