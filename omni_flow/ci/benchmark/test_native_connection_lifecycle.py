"""HTTP close semantics through the actual CI admission queue and Rust client."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import pytest
from omni_flow.utils.client import batch as native_client
from omni_flow.ci.request_queue import CIRequestQueue


@pytest.fixture
def close_endpoint(request):
    version,close=request.param
    lock=threading.Lock()
    stats={'active':0,'max_active':0,'requests':0}
    class Handler(BaseHTTPRequestHandler):
        protocol_version=version
        def log_message(self,*_):pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            with lock:
                stats['active']+=1
                stats['max_active']=max(stats['max_active'],stats['active'])
                stats['requests']+=1
            time.sleep(.01)
            body=b'{"text":"real upstream response"}'
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)))
            if close:
                self.send_header('Connection','close')
                self.close_connection=True
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            with lock:stats['active']-=1
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.01})
    thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}/v1/chat/completions',stats
    finally:
        server.shutdown();server.server_close();thread.join(3)


def spec(url):
    return dict(url=url,body=b'{"stream":false}',headers={'content-type':'application/json'},framing='json',terminal=None,output_json_pointers=['/text'])


@pytest.mark.parametrize('close_endpoint',[('HTTP/1.0',False),('HTTP/1.1',True)],indirect=True)
def test_connection_close_reconnects_before_next_send_without_replaying_posts(tmp_path,close_endpoint):
    url,observed=close_endpoint
    raw=native_client.run_batch([spec(url) for _ in range(8)],[spec(url)],concurrency=2,warmup_concurrency=1,timeout_s=3,directory=tmp_path/'native')
    assert raw['passed'],raw
    assert observed['requests']==9
    assert len(raw['requests'])==8 and all(not r['attempts'] for r in raw['requests'])


@pytest.mark.parametrize('close_endpoint',[('HTTP/1.1',False)],indirect=True)
@pytest.mark.parametrize("explicit_upstream", [False, True])
def test_native_load_respects_the_actual_deployment_wide_ci_queue(tmp_path,close_endpoint,monkeypatch,explicit_upstream):
    url,observed=close_endpoint
    owner=CIRequestQueue(url,concurrency=2)
    owner.start()
    try:
        for key,value in owner.environment.items(): monkeypatch.setenv(key,value)
        target = url if explicit_upstream else owner.endpoint_url
        raw=native_client.run_batch([spec(target) for _ in range(8)],[spec(target)],concurrency=4,warmup_concurrency=1,timeout_s=5,directory=tmp_path/'native')
        assert raw['passed'],raw
        deadline=time.monotonic()+2
        while owner.snapshot()['completed']<9 and time.monotonic()<deadline:time.sleep(.01)
        assert owner.snapshot()['completed']==9
        assert observed['requests']==9 and observed['max_active']==2
    finally:owner.stop()


def test_deployment_route_binding_preserves_routes_and_other_origins(monkeypatch):
    monkeypatch.setenv('OMNI_CI_SERVICE_UPSTREAM_URL','http://127.0.0.1:8181/prefix/v1/audio/transcriptions')
    monkeypatch.setenv('OMNI_CI_SERVICE_BASE_URL','http://127.0.0.1:19999')
    assert native_client.route_request_url('http://127.0.0.1:8181/prefix/v1/chat/completions?a=1') == 'http://127.0.0.1:19999/prefix/v1/chat/completions?a=1'
    assert native_client.route_request_url('http://127.0.0.1:8182/v1/audio/speech') == 'http://127.0.0.1:8182/v1/audio/speech'
    assert native_client.route_request_url('http://127.0.0.1:19999/v1/models') == 'http://127.0.0.1:19999/v1/models'


@pytest.mark.parametrize('method',['GET','HEAD','DELETE'])
def test_deployment_queue_routing_respects_post_only_admission_contract(monkeypatch,method):
    monkeypatch.setenv('OMNI_CI_SERVICE_UPSTREAM_URL','http://127.0.0.1:8181/v1/chat/completions')
    monkeypatch.setenv('OMNI_CI_SERVICE_BASE_URL','http://127.0.0.1:19999')
    for path in ('/health','/webui/config','/v1/models'):
        url='http://127.0.0.1:8181'+path
        assert native_client.route_request_url(url,method=method)==url
