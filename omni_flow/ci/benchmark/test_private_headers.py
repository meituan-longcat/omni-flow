"""Credential values reach real HTTP peers but never persistent audit plans."""
import asyncio
import json
import os
from pathlib import Path
import stat
import subprocess
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

import pytest
from omni_flow.utils.client import batch as native_client
from omni_flow.utils.client import sync_http as http_native

TOKENS={"authorization":"Bearer fixture-private-auth-8127", "cookie":"fixture-private-cookie-9402",
        "x-custom-credential":"fixture-private-custom-1765"}


@pytest.fixture
def authenticated_endpoint():
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        protocol_version="HTTP/1.1"
        def log_message(self,*args): pass
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            calls.append({key.lower():value for key,value in self.headers.items()})
            body=b'{"text":"accepted"}' if self.path!="/failure" else b'{"error":"denied"}'
            self.send_response(200 if self.path!="/failure" else 503)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Content-Type","application/json")
            self.send_header("Set-Cookie",TOKENS["cookie"])
            self.send_header("Authorization",TOKENS["authorization"])
            self.send_header("X-Custom-Credential",TOKENS["x-custom-credential"])
            self.end_headers()
            try: self.wfile.write(body);self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError): pass
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try: yield f"http://127.0.0.1:{server.server_port}",calls
    finally: server.shutdown();server.server_close();thread.join(5)


def spec(url):
    return dict(url=url,body=b'{}',headers={"content-type":"application/json",**TOKENS},framing="json",terminal=None)


def assert_no_credentials(directory):
    for path in directory.rglob('*'):
        if path.is_file():
            data=path.read_bytes()
            assert all(value.encode() not in data for value in TOKENS.values()),str(path)


def test_private_plan_is_redacted_and_descriptor_is_anonymous_and_owned(tmp_path):
    value=spec('http://127.0.0.1:1')
    plan=native_client.prepare_batch_plan([value],[],concurrency=1,warmup_concurrency=1,
        timeout_s=1,directory=tmp_path/'native')
    with native_client.private_plan_launch(plan,tmp_path/'native') as launch:
        fd,=launch.pass_fds
        metadata=os.fstat(fd)
        assert stat.S_IMODE(metadata.st_mode)==0o600 and metadata.st_nlink==0
        assert launch.env['OMNI_BENCHMARK_PRIVATE_HEADERS_FD']==str(fd)
        public=json.loads(launch.plan_path.read_text())
        assert set(public['requests'][0]['headers'].values())=={'[REDACTED]'}
        assert plan['requests'][0]['headers']['authorization']==TOKENS['authorization']
        assert_no_credentials(tmp_path)
    with pytest.raises(OSError): os.fstat(fd)


@pytest.mark.parametrize('failure',[False,True])
def test_native_wire_auth_and_all_artifacts_remain_private(tmp_path,authenticated_endpoint,failure):
    url,calls=authenticated_endpoint
    directory=tmp_path/'native'
    raw=native_client.run_batch([spec(url+('/failure' if failure else '/success'))],[],
        concurrency=1,warmup_concurrency=1,timeout_s=2,directory=directory)
    assert raw['passed'] is not failure
    observed=raw['requests'][0]['response_headers']
    assert observed['content-type']=='application/json'
    assert observed['authorization']==observed['set-cookie']==observed['x-custom-credential']=='[REDACTED]'
    assert len(calls)==1 and all(calls[0][name]==value for name,value in TOKENS.items())
    assert (directory/'client.json').is_file() and (directory/'report.json').is_file()
    assert json.loads((directory/'report.json').read_text())['client_sha256']==raw['client_sha256']
    assert_no_credentials(tmp_path)


def test_async_batch_uses_private_launch_channel(tmp_path,authenticated_endpoint):
    url,calls=authenticated_endpoint
    raw=asyncio.run(native_client.async_run_batch([spec(url)],[],concurrency=1,warmup_concurrency=1,
        timeout_s=2,directory=tmp_path/'native'))
    assert raw['passed'] and calls[0]['authorization']==TOKENS['authorization']
    assert_no_credentials(tmp_path)


def test_live_http_observer_uses_private_launch_channel(authenticated_endpoint):
    url,calls=authenticated_endpoint
    with http_native.NativeResponse.launch(spec(url),2) as response:
        public=response._directory/'plan.json'
        assert all(value not in public.read_text() for value in TOKENS.values())
        assert json.load(response)=={'text':'accepted'}
    assert calls[0]['authorization']==TOKENS['authorization']


def test_startup_schema_failure_does_not_print_private_values(tmp_path,authenticated_endpoint):
    url,calls=authenticated_endpoint
    value=spec(url);value['unsupported_field']=True
    directory=tmp_path/'native'
    with pytest.raises(RuntimeError,match='without a report'):
        native_client.run_batch([value],[],concurrency=1,warmup_concurrency=1,timeout_s=2,directory=directory)
    assert calls==[]
    assert 'schema after private header resolution' in (directory/'native.log').read_text()
    assert_no_credentials(tmp_path)


def test_spawn_failure_closes_private_descriptor_without_persisting_values(tmp_path,monkeypatch):
    descriptors=[]
    def fail(*args,**kwargs):
        descriptors.extend(kwargs['pass_fds'])
        raise FileNotFoundError('fixture launch failure')
    monkeypatch.setattr(native_client.subprocess,'Popen',fail)
    with pytest.raises(FileNotFoundError,match='fixture launch failure'):
        native_client.run_batch([spec('http://127.0.0.1:1')],[],concurrency=1,warmup_concurrency=1,
            timeout_s=1,directory=tmp_path/'native')
    assert len(descriptors)==1
    with pytest.raises(OSError): os.fstat(descriptors[0])
    assert_no_credentials(tmp_path)


def test_redacted_plan_cannot_replay_without_private_descriptor(tmp_path,authenticated_endpoint):
    url,calls=authenticated_endpoint
    directory=tmp_path/'native'
    raw=native_client.run_batch([spec(url)],[],concurrency=1,warmup_concurrency=1,timeout_s=2,directory=directory)
    environment=dict(os.environ);environment.pop('OMNI_BENCHMARK_PRIVATE_HEADERS_FD',None)
    process=subprocess.run([native_client.executable(),'--plan',str(directory/'plan.json'),'--output',str(directory/'retry.json')],
        env=environment,capture_output=True)
    assert process.returncode!=0 and len(calls)==1 and raw['passed']
    assert b'require an inherited credential channel' in process.stderr
    assert all(value.encode() not in process.stderr for value in TOKENS.values())


def test_private_binding_corruption_is_rejected_before_network(tmp_path,authenticated_endpoint):
    url,calls=authenticated_endpoint
    directory=tmp_path/'native'
    plan=native_client.prepare_batch_plan([spec(url)],[],concurrency=1,warmup_concurrency=1,timeout_s=2,directory=directory)
    with native_client.private_plan_launch(plan,directory) as launch:
        public=json.loads(launch.plan_path.read_text())
        public['_private_headers']['bindings'][0]['pointer']='/requests/0/url'
        launch.plan_path.write_text(json.dumps(public))
        process=subprocess.run([native_client.executable(),'--plan',str(launch.plan_path),'--output',str(directory/'events.json')],
            env=launch.env,pass_fds=launch.pass_fds,capture_output=True)
    assert process.returncode!=0 and calls==[]
    assert b'private header binding target' in process.stderr
    assert_no_credentials(tmp_path)


def test_business_message_headers_are_not_confused_with_transport_headers(tmp_path):
    plan={'version':1,'sessions':[{'flow':{'steps':[{'body':{'headers':{'codec':['pcm']}}}]}}]}
    with native_client.private_plan_launch(plan,tmp_path) as launch:
        assert launch.pass_fds==()
        assert json.loads(launch.plan_path.read_text())==plan


def test_invalid_private_header_does_not_leak_in_native_error_report(tmp_path,authenticated_endpoint):
    url,calls=authenticated_endpoint
    value=spec(url)
    value['headers']['authorization']=TOKENS['authorization']+'\r\ninvalid'
    raw=native_client.run_batch([value],[],concurrency=1,warmup_concurrency=1,timeout_s=2,
        directory=tmp_path/'native')
    assert not raw['passed'] and calls==[]
    assert raw['requests'][0]['error']
    assert_no_credentials(tmp_path)
