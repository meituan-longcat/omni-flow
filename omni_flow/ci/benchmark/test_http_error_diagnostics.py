import importlib.util
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest



@pytest.fixture
def gateway(monkeypatch):
    # These fixtures must never send loopback requests through an inherited proxy.
    monkeypatch.setenv('no_proxy', '127.0.0.1,localhost')
    monkeypatch.setenv('NO_PROXY', '127.0.0.1,localhost')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get('Content-Length', 0)))
            self.server.posts += 1
            if self.path == '/error':
                body = json.dumps({'error': {'message': 'upstream fixture failed'}}).encode()
                status = 502
            elif self.path == '/large':
                body, status = b'x' * 20000, 502
            else:
                body = json.dumps({'choices': [{'message': {'content': 'fixture answer'}}]}).encode() + b'\n'
                if self.path == '/sse':
                    body = b'data: ' + body + b'\ndata: [DONE]\n\n'
                status = 200
            self.send_response(status)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    server.posts = 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def cli(url, result):
    source = Path(__file__).resolve().parents[3]
    return subprocess.run(
        [sys.executable, '-m', 'omni_flow.examples.longcat_lion.chunk.request_nonstream',
         '--url', url, '--prompt', 'fixture', '--require-text', '--result-json', str(result)],
        cwd=source, text=True, capture_output=True, timeout=10,
    )


@pytest.mark.parametrize('path', ['/error', '/large'])
def test_cli_http_error_preserves_failure_and_bounded_gateway_body(gateway, tmp_path, path):
    if importlib.util.find_spec('omni_flow.examples.longcat_lion') is None:
        pytest.skip('optional longcat_lion example not present')
    base, server = gateway
    result = tmp_path / 'result.json'
    completed = cli(base + path, result)
    assert completed.returncode == 1
    assert 'NativeHTTPError: HTTP 502' in completed.stderr
    line = next(line for line in completed.stderr.splitlines() if line.startswith('HTTP error response: '))
    detail = json.loads(line.removeprefix('HTTP error response: '))
    assert detail['status'] == 502 and detail['url'] == base + path
    assert detail['body_truncated'] is (path == '/large')
    if path == '/error':
        assert json.loads(detail['body'])['error']['message'] == 'upstream fixture failed'
    else:
        assert detail['body'] == 'x' * 8192
    assert not result.exists() and completed.stdout == ''
    assert server.posts == 1


@pytest.mark.parametrize('path', ['/normal', '/sse'])
def test_cli_normal_json_and_stream_behavior_unchanged(gateway, tmp_path, path):
    if importlib.util.find_spec('omni_flow.examples.longcat_lion') is None:
        pytest.skip('optional longcat_lion example not present')
    base, server = gateway
    result = tmp_path / 'result.json'
    completed = cli(base + path, result)
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ''
    assert 'fixture answer' in completed.stdout
    assert json.loads(result.read_text()) == {'text': 'fixture answer', 'passed': True}
    assert server.posts == 1








def test_cli_native_error_retains_bounded_body_and_real_drain(gateway, tmp_path):
    if importlib.util.find_spec('omni_flow.examples.longcat_lion') is None:
        pytest.skip('optional longcat_lion example not present')
    from omni_flow.examples.longcat_lion.chunk import request_nonstream
    from omni_flow.utils.client.sync_http import NativeHTTPError

    base, server = gateway
    result = tmp_path / 'result.json'
    with pytest.raises(NativeHTTPError) as caught:
        request_nonstream.main(['--url', base+'/error', '--prompt', 'fixture', '--result-json', str(result)])
    error = caught.value
    assert error.status == 502
    assert json.loads(error.body)['error']['message'] == 'upstream fixture failed'
    assert error.row['drained_ns'] >= error.row['start_ns']
    assert error.row['protocol_metadata']['response_body_bytes'] == str(len(error.body))
    assert error.diagnostic['timing_identity'] == 'rust-client-send-to-drain-v1'
    assert not result.exists() and server.posts == 1
