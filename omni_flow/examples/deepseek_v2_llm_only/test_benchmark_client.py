from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).with_name("benchmark_client.py")
SPEC = importlib.util.spec_from_file_location("deepseek_ci_bench_client", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = bench
SPEC.loader.exec_module(bench)


def test_summary_reports_real_tail_latency_and_output_token_count():
    results = [
        bench.ReqResult(
            idx=index,
            ok=True,
            status=200,
            ttft_ms=float(value),
            tpot_ms=float(value) / 10,
            e2e_ms=float(value) * 2,
            n_tokens=10 + index,
            output_events=10 + index,
            output="ok",
        )
        for index, value in enumerate((10, 20, 30, 40, 100))
    ]
    summary = bench.summarize(
        results,
        warmup=0,
        wall_ms=1000,
        backend="omniflow",
        concurrency=2,
        num_requests=len(results),
        max_new_tokens=128,
    )
    assert summary["ttft_ms"]["p99"] > summary["ttft_ms"]["p95"]
    assert summary["tpot_ms"]["p99"] > summary["tpot_ms"]["p95"]
    assert summary["output_tokens"]["p50"] == 12
    assert summary["total_output_tokens"] == 60


def test_explicit_warmup_is_excluded_and_failure_blocks_measurement():
    measured = [
        bench.ReqResult(
            idx=1, ok=True, status=200, ttft_ms=10, tpot_ms=2,
            e2e_ms=30, n_tokens=8, output_events=8,
        )
    ]
    failed_warmup = [
        bench.ReqResult(idx=-1, ok=False, status=500, error="warming failed")
    ]
    summary = bench.summarize(
        measured,
        warmup=0,
        wall_ms=100,
        backend="omniflow",
        concurrency=1,
        num_requests=1,
        max_new_tokens=32,
        warmup_results=failed_warmup,
        prewarmup_results=[],
    )
    assert summary["passed"] is False
    assert summary["warmup"]["failure_count"] == 1
    assert summary["ttft_ms"]["p50"] == 10
    assert summary["throughput_req_per_s"] == 10


def test_one_token_measurement_cannot_publish_zero_tpot():
    summary = bench.summarize(
        [bench.ReqResult(
            idx=0, ok=True, status=200, ttft_ms=10, tpot_ms=None,
            e2e_ms=20, n_tokens=1, output_events=1, output="x",
        )],
        warmup=0,
        wall_ms=100,
        backend="omniflow",
        concurrency=1,
        num_requests=1,
        max_new_tokens=32,
        warmup_results=[],
        prewarmup_results=[],
    )
    assert summary["passed"] is False
    assert summary["tpot_ms"]["count"] == 0
    assert summary["tpot_ms"]["p50"] is None
    assert summary["tpot_observed_count"] == 0
    assert summary["tpot_missing_count"] == 1


def test_zero_tpot_is_excluded_and_fails_sample_coverage():
    summary = bench.summarize(
        [bench.ReqResult(
            idx=0, ok=True, status=200, ttft_ms=10, tpot_ms=0.0,
            e2e_ms=20, n_tokens=2, output_events=2, output="ok",
        )],
        warmup=0,
        wall_ms=100,
        backend="omniflow",
        concurrency=1,
        num_requests=1,
        max_new_tokens=32,
        warmup_results=[],
        prewarmup_results=[],
    )

    assert summary["passed"] is False
    assert summary["tpot_ms"]["count"] == 0
    assert summary["tpot_ms"]["p50"] is None
    assert summary["tpot_missing_count"] == 1


# Clock arithmetic is evaluated offline against the exact native event schema.
# Network ownership/terminal failures below exercise the real Rust subprocess.
import base64
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from omni_flow.utils.client import batch


def delta(text, count=None):
    value = {'choices': [{'delta': {'content': text}}]}
    if count is not None:
        value['output_tokens'] = list(range(count))
    return value


def record(frames, times, *, end=100, error=None):
    assert len(frames) == len(times)
    return dict(id='requests-7', status=200, start_ns=0, drained_ns=int(end*1e6),
        terminal_ns=int(end*1e6), error=error,
        events=[dict(observed_ns=int(t*1e6), data_base64=base64.b64encode(
            frame if isinstance(frame, bytes) else json.dumps(frame).encode()).decode())
            for frame, t in zip(frames, times)])


def result(frames, times, *, backend='openai', end=100):
    return bench.result_from_native(7, record(frames, times, end=end), backend, session_id='bench-fixture')


def test_native_records_preserve_chunk_gaps_and_request_identity():
    value=result([delta('ab',2),delta('cd',2),delta('e',1),b'[DONE]'],[10,30,80,90],end=90)
    assert value.ok and value.session_id.startswith('bench-')
    assert value.output_timestamps_ms==[10,30,80]
    assert value.output_token_counts==[2,2,1]
    assert value.tpot_ms==pytest.approx(70/3)
    summary=bench.summarize([value],0,90,'openai',1,1,5)
    assert summary['output_gap_ms']['count']==2
    assert summary['output_gap_ms']['avg']==35
    assert summary['request_max_gap_ms']['max']==50


def test_openai_normalized_usage_preserves_32_tokens_in_two_events():
    frames=[{'choices':[{'delta':{'content':text}}], 'usage':{'completion_tokens':count}}
            for text,count in [('a',16),('b',32)]]
    frames += [{'choices':[], 'usage':{'completion_tokens':32}},b'[DONE]']
    value=result(frames,[10,170,190,200],end=200)
    assert value.ok and value.n_tokens==32 and value.output_events==2
    assert value.output_token_counts==[16,16] and value.tpot_ms==pytest.approx(10)


def test_empty_text_token_event_survives_shim_and_performance_accounting(monkeypatch):
    from omni_flow.control_flow import native
    state = native().OpenAIChatState(dict(
        request_id='test',
        model='model',
        stream=True,
        created=0,
        output_text_keys=['output_text'],
        text_frame_kinds=['wait'],
        media_fields=[],
        media_frame_kinds=[],
        action_fields=[],
        extension_fields=[],
        reasoning_tags=False,
        emit_ack=False,
    ))
    written = []
    for kind, payload in [('wait', {'output_text': 'a', 'output_tokens': [1]}),
                          ('wait', {'output_text': '', 'output_tokens': [2, 3]}),
                          ('finish', {'full_output_tokens': [1, 2, 3]})]:
        written.append(state.frame(kind, payload, []))
    written.append(state.finish() or b'')
    frames = [line[6:] for line in b''.join(written).splitlines() if line.startswith(b'data: ')]
    value = result(frames, [10, 30] + [40] * (len(frames) - 2), end=40)
    assert value.ok and value.output == 'a' and value.n_tokens == 3
    assert value.output_events == 2 and value.output_token_counts == [1, 2]
    assert value.tpot_ms == pytest.approx(10)


@pytest.mark.parametrize('usage',[None,512])
def test_missing_aligned_counts_cannot_pass_performance_gate(usage):
    terminal={'choices':[]}
    if usage is not None: terminal['usage']={'completion_tokens':usage}
    value=result([delta('a'),delta('b'),terminal,b'[DONE]'],[10,30,40,40],end=40)
    assert not value.ok and value.n_tokens==usage and value.output_events==2
    assert value.ttft_ms==10 and value.tpot_ms is None and 'TPOT unavailable' in value.error


@pytest.mark.parametrize('terminal',[
    {'choices':[], 'usage':{'completion_tokens':3}},
    {'choices':[{'delta':{},'finish_reason':'stop'}], 'usage':{'completion_tokens':3}},
    {'choices':[{'delta':{'content':''},'finish_reason':'stop'}], 'usage':{'completion_tokens':3}},
])
def test_usage_only_terminal_never_invents_output_arrival(terminal):
    value=result([delta('a',1),terminal,b'[DONE]'],[10,30,40],end=40)
    assert not value.ok and value.n_tokens==3
    assert value.output_timestamps_ms==[10] and value.output_token_counts==[1]
    assert value.tpot_ms is None


def test_empty_delta_without_explicit_tokens_is_not_an_output_event():
    value=result([delta(''),delta('real',1),b'[DONE]'],[5,10,20],end=20)
    assert not value.ok and value.output_events==1 and value.n_tokens==1
    assert value.tpot_ms is None


def test_two_nonempty_events_publish_positive_tpot():
    value=result([delta('a',1),{'choices':[{'delta':{}}]},delta('b',1),b'[DONE]'],[10,20,30,40],end=40)
    assert value.ok and value.output=='ab' and value.output_events==2 and value.n_tokens==2
    assert value.tpot_ms==pytest.approx(20)


def test_batched_first_event_uses_decode_window():
    value=result([delta('ab',2),delta('cde',3),b'[DONE]'],[10,70,100],end=100)
    assert value.ok and value.n_tokens==5 and value.output_events==2
    assert value.tpot_ms==pytest.approx(20) and value.output_throughput_tokens_s==pytest.approx(50)


def test_zero_output_interval_cannot_publish_tpot():
    value=result([delta('a',1),delta('b',1),b'[DONE]'],[10,10,20],end=20)
    assert not value.ok and value.tpot_ms is None and 'TPOT unavailable' in value.error


def test_sglang_completion_count_cannot_replace_output_events():
    value=result([{'text':'whole answer','meta_info':{'completion_tokens':10}},
        {'text':'whole answer','meta_info':{'completion_tokens':10,'finish_reason':'stop'}},b'[DONE]'],
        [10,20,20],backend='sglang',end=20)
    assert not value.ok and value.output_events==1 and value.n_tokens==10
    assert value.tpot_ms is None


def test_sglang_cumulative_counts_preserve_batched_first_event():
    value=result([{'text':'ab','meta_info':{'completion_tokens':2}},
        {'text':'abcde','meta_info':{'completion_tokens':5}},
        {'text':'abcde','meta_info':{'completion_tokens':5,'finish_reason':'stop'}},b'[DONE]'],
        [10,70,100,100],backend='sglang',end=100)
    assert value.ok and value.n_tokens==5 and value.output_events==2
    assert value.tpot_ms==pytest.approx(20) and value.output_throughput_tokens_s==pytest.approx(50)


@pytest.fixture
def stream_endpoint():
    calls=[]; peer_closed=threading.Event()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args): pass
        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            if self.path=='/malformed':
                self.send_response(200);self.send_header('Content-Length','999999');self.end_headers()
                self.wfile.write(b'data: not-json\n\n');self.wfile.flush()
                self.connection.settimeout(3)
                try:
                    if self.connection.recv(1)==b'': peer_closed.set()
                except (ConnectionResetError,BrokenPipeError): peer_closed.set()
                except socket.timeout: pass
                self.close_connection=True
                return
            frames=[delta('a',1),delta('b',1)]
            if self.path=='/sglang': frames=[{'text':'a','meta_info':{'completion_tokens':1}}, {'text':'ab','meta_info':{'completion_tokens':2}}]
            wire=b''.join(b'data: '+json.dumps(frame).encode()+b'\n\n' for frame in frames)
            if self.path!='/missing': wire+=b'data: [DONE]\n\n'
            if self.path=='/late': wire+=b'data: '+json.dumps(delta('late',1)).encode()+b'\n\n'
            self.send_response(200);self.send_header('Content-Length',str(len(wire)));self.end_headers()
            import time
            for frame in wire.split(b'\n\n'):
                if frame:
                    self.wfile.write(frame+b'\n\n');self.wfile.flush()
                    time.sleep(.005)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try: yield f'http://127.0.0.1:{server.server_port}',calls,peer_closed
    finally: server.shutdown();server.server_close();thread.join(5)


@pytest.mark.parametrize('backend',['openai','sglang'])
def test_stream_interval_and_identity_reach_actual_native_wire(monkeypatch,tmp_path,stream_endpoint,backend):
    url,calls,_=stream_endpoint;output=tmp_path/'result.json'
    monkeypatch.setattr(sys,'argv',['benchmark_client.py','--backend',backend,'--url',url+'/'+backend,
        '--model','served','--num-requests','1','--concurrency','1','--prewarmup','0','--warmup','0',
        '--stream-interval','2','--max-new-tokens','8','--output',str(output)])
    assert bench.main()==0
    payload=calls[0]
    params=payload.get('sampling_params') or payload['extra_body']['sampling_params']
    assert params['stream_interval']==2 and params['max_new_tokens']==8
    report=json.loads(output.read_text())
    assert report['passed'] and Path(report['raw_events_file']).is_file()
    if backend=='openai':
        assert payload['metadata']['session_id'].startswith('bench-')
        assert report['per_request'][0]['session_id']==payload['metadata']['session_id']


@pytest.mark.parametrize('path',['missing','late'])
def test_declared_terminal_is_unique_and_last(tmp_path,stream_endpoint,path):
    url,_,_=stream_endpoint
    raw=batch.run_batch([batch.http_spec(url+'/'+path,{})],[],concurrency=1,warmup_concurrency=1,
        timeout_s=2,directory=tmp_path/path)
    assert not raw['passed'] and raw['requests'][0]['error']
    assert raw['requests'][0]['drained_ns']>=raw['requests'][0]['start_ns']


def test_malformed_json_fails_before_deadline_and_joins_peer(tmp_path,stream_endpoint):
    url,_,closed=stream_endpoint
    raw=batch.run_batch([batch.http_spec(url+'/malformed',{})],[],concurrency=1,warmup_concurrency=1,
        timeout_s=10,directory=tmp_path/'malformed')
    row=raw['requests'][0]
    assert not raw['passed'] and 'expected' in row['error']
    assert closed.wait(1)
    assert (row['drained_ns']-row['start_ns'])/1e9<2
    assert base64.b64decode(row['events'][0]['data_base64'])==b'not-json'

@pytest.mark.parametrize('payload,pointer', [(['array-output'],'/0'),('root-output','')])
def test_declared_json_pointers_accept_array_and_root_values(tmp_path,payload,pointer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            wire=b'data: '+json.dumps(payload).encode()+b'\n\ndata: [DONE]\n\n'
            self.send_response(200);self.send_header('Content-Length',str(len(wire)));self.end_headers();self.wfile.write(wire)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try:
        spec=batch.http_spec(f'http://127.0.0.1:{server.server_port}/',{})
        spec['output_json_pointers']=[pointer]
        raw=batch.run_batch([spec],[],concurrency=1,warmup_concurrency=1,timeout_s=2,directory=tmp_path/'native')
        assert raw['passed'],raw
    finally:server.shutdown();server.server_close();thread.join(5)


def test_direct_script_help_preserves_repository_bootstrap(tmp_path):
    import subprocess
    completed=subprocess.run([sys.executable,str(MODULE_PATH),'--help'],cwd=tmp_path,
        capture_output=True,text=True,check=False)
    assert completed.returncode==0,completed.stderr
    assert '--stream-interval' in completed.stdout and '--prewarmup-concurrency' in completed.stdout


def test_sglang_terminal_usage_cannot_invent_empty_token_arrival():
    value=result([{'text':'a','meta_info':{'completion_tokens':1}},
        {'text':'a','meta_info':{'completion_tokens':3,'finish_reason':'stop'}},b'[DONE]'],
        [10,30,40],backend='sglang',end=40)
    assert not value.ok and value.n_tokens==3 and value.output_events==1
    assert value.output_token_counts==[1] and value.tpot_ms is None


@pytest.mark.parametrize('frame',[b'not-json',[],{'text':'a','meta_info':[]}])
def test_sglang_malformed_native_evidence_returns_failed_result(frame):
    row=record([frame],[10],end=20,error='native protocol failure')
    value=bench.result_from_native(0,row,'sglang')
    assert not value.ok and value.error=='native protocol failure'
    assert value.e2e_ms==20
