"""Timeline command IO uses the shared Rust client; report analysis stays offline."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import urllib.request

import pytest

from omni_flow.control_flow.sdk import timeline_analyze as client
from omni_flow.utils.client.sync_http import NativeHTTPError


@pytest.fixture
def endpoint(monkeypatch):
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            requests.append((self.command, self.path, dict(self.headers), body))
            status = 503 if self.path == '/failure' else 200
            if self.path == '/failure':
                data = b'gateway unavailable'
            elif self.path == '/invalid':
                data = b'{broken-json'
            elif self.path == '/timeline/profile':
                value = json.loads(body)
                data = json.dumps({'success': True, 'session': value['session'], 'report': {}}).encode()
            elif self.path.startswith('/timeline/request?'):
                data = json.dumps({'report_text': 'native trace report'}).encode()
            elif self.path == '/timeline/request':
                data = json.dumps({'traces': [{'trace_id': 'trace-a', 'span_count': 2, 'roles': []}]}).encode()
            else:
                data = json.dumps({'message': '诊断', 'report': {}}).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        do_GET = do_POST = handle_request
        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def forbidden(*_, **__):
        raise AssertionError('Python HTTP must not send timeline requests')
    monkeypatch.setattr(urllib.request, 'urlopen', forbidden)
    try:
        yield f'http://127.0.0.1:{server.server_port}', requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_json_get_and_post_keep_wire_contract(endpoint):
    url, requests = endpoint
    assert client._request_json(url+'/timeline')['message'] == '诊断'
    assert client._request_json(url+'/timeline/profile', {'action':'start','session':'审计'})['session'] == '审计'
    assert [row[0] for row in requests] == ['GET', 'POST']
    assert requests[0][3] == b''
    assert json.loads(requests[1][3]) == {'action':'start','session':'审计'}
    assert {key.lower(): value for key, value in requests[1][2].items()}['accept'] == 'application/json'


@pytest.mark.parametrize('path', ['/failure', '/invalid'])
def test_native_failure_retains_http_body_or_json_error(endpoint, path):
    url, _ = endpoint
    with pytest.raises(RuntimeError, match='timeline request failed') as failure:
        client._request_json(url+path)
    if path == '/failure':
        assert 'HTTP 503' in str(failure.value)
        assert 'gateway unavailable' in str(failure.value)
        assert isinstance(failure.value.__cause__, NativeHTTPError)
        assert failure.value.__cause__.row['drained_ns'] >= failure.value.__cause__.row['start_ns']
    else:
        assert isinstance(failure.value.__cause__, json.JSONDecodeError)


def test_profile_trace_and_offline_report_cli_contract(endpoint, monkeypatch, tmp_path, capsys):
    url, requests = endpoint
    monkeypatch.setattr(client, 'summarize_report', lambda report, **_: 'timeline summary')
    assert client.main(['profile-start','--url',url+'/timeline','--session','session-1','--no-request-timeline']) == 0
    assert capsys.readouterr().out.strip() == 'session-1'
    assert json.loads(requests[-1][3]) == {'action':'start','session':'session-1','request_timeline':False}
    output = tmp_path/'profile.json'
    assert client.main(['profile-stop','--url',url+'/timeline','--session','session-1','--output',str(output)]) == 0
    assert json.loads(output.read_text())['success'] is True
    assert capsys.readouterr().out.strip() == 'timeline summary'
    assert client.main(['trace-list','--url',url+'/timeline']) == 0
    assert capsys.readouterr().out.strip() == 'trace-a  spans=2 roles=-'
    assert client.main(['trace','--url',url+'/timeline','--trace-id','a b/&']) == 0
    assert capsys.readouterr().out.strip() == 'native trace report'
    assert requests[-1][1].endswith('?trace_id=a+b%2F%26')
    before = len(requests)
    monkeypatch.setattr(client, 'open_response', lambda *_, **__: pytest.fail('offline report performed HTTP'))
    assert client.main(['report',str(output)]) == 0
    assert capsys.readouterr().out.strip() == 'timeline summary'
    assert len(requests) == before
