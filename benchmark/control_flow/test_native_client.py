"""Real socket regressions for the minimal example's shared native client."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from benchmark.control_flow import benchmark


@pytest.fixture
def endpoint():
    state={'active':0,'max_active':0,'payloads':[],'mode':'good'}
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*_):pass
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            with lock:
                state['payloads'].append(payload)
                state['active']+=1
                state['max_active']=max(state['active'],state['max_active'])
            try:
                items=payload['input_params']['request']
                start=payload['input_params'].get('start',0)
                values=range(start,start+items) if items else [1]
                frames=[{'kind':'wait','data':{'value':v}} for v in values]
                if state['mode'] in ('good','wrong-value','wrong-marker'):
                    frames.append({'kind':'finish','data':{'__system_finish__':state.get('marker',[])}})
                if state['mode']=='wrong-value':frames[0]['data']['value']=-1
                body=b''.join(json.dumps(frame).encode()+b'\n' for frame in frames)
                self.send_response(200)
                self.send_header('Content-Type','application/x-ndjson')
                self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                time.sleep(.005)
                self.wfile.write(body)
                self.wfile.flush()
            finally:
                with lock:state['active']-=1
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.01})
    thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}',state
    finally:
        server.shutdown();server.server_close();thread.join(3)


def args_for(tmp_path,url,**values):
    args=dict(output=tmp_path,url=url,concurrency=[2,4],requests=8,warmup=4,repeats=2,
        stop_file=str(tmp_path/'stop'),stream_items=3,stream_start=7,timeout=5,
        client_shards=1,rust_client='')
    args.update(values)
    return SimpleNamespace(**args)


@pytest.mark.parametrize('shards,items',[(1,0),(1,3),(2,3)])
def test_minimal_default_uses_native_load_and_exact_clock_boundaries(tmp_path,endpoint,shards,items):
    url,state=endpoint
    benchmark.client(args_for(tmp_path,url,client_shards=shards,stream_items=items))
    rows=[json.loads(line) for line in (tmp_path/'requests.jsonl').read_text().splitlines()]
    batches=json.loads((tmp_path/'batches.json').read_text())
    assert len(rows)==48 and len(state['payloads'])==48
    assert len(batches)==4 and sum(b['requests'] for b in batches)==32
    assert [b['concurrency'] for b in batches]==[2,4,4,2]
    assert state['max_active']<=4
    assert len({p['meta']['session_id'] for p in state['payloads']})==48
    sources={}
    for row in rows:
        assert 'error' not in row
        assert row['timing_identity']=='rust-client-send-to-drain-v1'
        path=row['native_events_file']
        sources.setdefault(path,json.loads(Path(path).read_text()))
        phase='warmup' if row['warmup'] else 'requests'
        index=int(row['session_id'].rsplit('-',1)[1])
        raw=next(r for r in sources[path][phase] if r['id']==f'{phase}-{index}')
        assert row['eof_ms']==(raw['drained_ns']-raw['start_ns'])/1e6
        assert row['value_ms']==(raw['events'][0]['observed_ns']-raw['start_ns'])/1e6
        assert row['finish_ms']==(raw['terminal_ns']-raw['start_ns'])/1e6
        assert row['tpot_ms'] is None if items==0 else row['tpot_ms']>=0
    for batch in batches:
        reports=[r for path,r in sources.items() if f"native-r{batch['repeat']}-c{batch['concurrency']}/" in path]
        expected=(max(r['measured_drained_ns'] for r in reports)-min(r['measured_started_ns'] for r in reports))/1e9
        assert batch['elapsed_s']==expected
    if shards>1:
        assert len({r['client_shard'] for r in rows})==shards
        assert len(json.loads((tmp_path/'client-processes.json').read_text()))==8


@pytest.mark.parametrize('failure',['truncated','wrong-value'])
def test_minimal_rejects_warmup_failure_before_measured_admission(tmp_path,endpoint,failure):
    url,state=endpoint
    state['mode']=failure
    with pytest.raises(RuntimeError,match='validation failed'):
        benchmark.client(args_for(tmp_path,url,concurrency=[2],repeats=1))
    assert len(state['payloads'])==2
    assert not (tmp_path/'summary.json').exists()
    batch=json.loads((tmp_path/'batches.json').read_text())[0]
    assert batch['requests']==0 and batch['lifecycle_errors']


def test_native_owners_cancel_and_drain_when_python_launcher_dies(tmp_path):
    from omni_flow.utils.client import batch as native_client
    binary=native_client.executable()
    entered=threading.Event()
    release=threading.Event()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            entered.set()
            release.wait(10)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':.01})
    thread.start()
    script='''
from omni_flow.utils.client import batch as native_client
from pathlib import Path
import sys
native_client.run_batch([dict(url=sys.argv[1],body=b"{}",headers={},framing="json",terminal=None)],[],
 concurrency=1,warmup_concurrency=1,timeout_s=60,directory=Path(sys.argv[2]))
'''
    owner=subprocess.Popen([sys.executable,'-c',script,f'http://127.0.0.1:{server.server_port}',str(tmp_path/'native')],
        env=dict(os.environ,OMNI_FLOW_BENCHMARK_CLIENT=binary))
    try:
        assert entered.wait(5)
        owner.kill()
        owner.wait(3)
        deadline=time.monotonic()+5
        events=tmp_path/'native/events.json'
        while not events.exists():
            assert time.monotonic()<deadline,'orphaned native owner did not drain/write its report'
            time.sleep(.01)
        report=json.loads(events.read_text())
        assert report['interrupted'] and not report['passed']
        assert report['requests'][0]['drained_ns']>=report['requests'][0]['start_ns']
        assert not release.is_set()
    finally:
        if owner.poll() is None:owner.kill();owner.wait()
        release.set()
        server.shutdown();server.server_close();thread.join(3)


def test_framework_cli_alias_and_rust_client_override_share_native_owner(tmp_path,endpoint):
    from omni_flow.utils.client import batch as native_client
    url,state=endpoint
    target=Path(os.environ.get('CARGO_TARGET_DIR',benchmark.ROOT/'target'))
    binary=Path(os.environ.get('OMNI_FLOW_FRAMEWORK_BENCHMARK_CLIENT',target/'release/omni-framework-benchmark'))
    if not binary.is_file():
        pytest.skip('optional omni-framework-benchmark binary not built (cargo build --release -p omni-framework-benchmark)')
    legacy=tmp_path/'legacy-cli'
    legacy.mkdir()
    subprocess.run([str(binary),'--url',url,'--output',str(legacy),'--concurrency','2',
        '--requests','8','--warmup','4','--stream-items','3','--stream-start','7','--timeout','5'],check=True)
    report=json.loads((legacy/'native-framework/events.json').read_text())
    assert report['passed'] and report['timing_identity']==native_client.TIMING_IDENTITY
    assert len(report['requests'])==8 and len(report['warmup'])==4
    batch=json.loads((legacy/'batches.json').read_text())[0]
    assert batch['elapsed_s']==(report['measured_drained_ns']-report['measured_started_ns'])/1e9
    override=tmp_path/'override'
    override.mkdir()
    benchmark.client(args_for(override,url,concurrency=[2],repeats=1,rust_client=str(binary)))
    assert len(state['payloads'])==24


@pytest.mark.parametrize('marker',[True,None,['physical failure'],{}])
def test_minimal_rejects_nonempty_or_malformed_system_finish_value(tmp_path,endpoint,marker):
    url,state=endpoint
    state.update(mode='wrong-marker',marker=marker)
    with pytest.raises(RuntimeError,match='validation failed'):
        benchmark.client(args_for(tmp_path,url,concurrency=[1],requests=1,warmup=1,repeats=1))
    assert len(state['payloads'])==1, 'failed warmup must not admit measured requests'
    assert not (tmp_path/'summary.json').exists()
    batch=json.loads((tmp_path/'batches.json').read_text())[0]
    assert batch['requests']==0 and batch['lifecycle_errors']


def test_explicit_frozen_source_controls_graph_copy_and_fingerprints(tmp_path):
    declared=tmp_path/'declared-frozen-source'
    declared.mkdir()
    script="""
import os
from pathlib import Path
from benchmark.control_flow import benchmark
root=Path(os.environ['OMNI_FLOW_SOURCE_DIR']).resolve()
assert benchmark.ROOT==root, (benchmark.ROOT, root)
assert benchmark.EXAMPLE==root/'benchmark/control_flow'
"""
    subprocess.run([sys.executable,'-c',script],check=True,
        env=dict(os.environ,OMNI_FLOW_SOURCE_DIR=str(declared)))
