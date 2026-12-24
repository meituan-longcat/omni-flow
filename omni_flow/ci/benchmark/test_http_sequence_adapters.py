"""Exercise migrated CLI/input adapters against an actual HTTP peer."""
import contextlib
import base64
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from types import SimpleNamespace

import pytest


@pytest.fixture
def endpoint():
    class Calls(list):
        reply_override=None
    calls=Calls()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args): pass
        def reply(self,value,content='application/json'):
            payload=json.dumps(value).encode() if isinstance(value,dict) else value
            self.send_response(200);self.send_header('Content-Type',content)
            self.send_header('Content-Length',str(len(payload)));self.end_headers()
            with contextlib.suppress(BrokenPipeError,ConnectionResetError):self.wfile.write(payload)
        def do_GET(self):
            if self.path=='/health': value={'status':'healthy'}
            elif self.path=='/webui/config':value={'models':[{'id':'qwen4-35b-a3b'}]}
            else:value={'data':[{'id':'qwen4-35b-a3b'}]}
            self.reply(value)
        def do_POST(self):
            body=self.rfile.read(int(self.headers['Content-Length']))
            if 'multipart/form-data' in self.headers['Content-Type']:
                calls.append(('audio',body));self.reply({'text':'a real transcript','usage':{'completion_tokens':3},'timestamps':[]});return
            payload=json.loads(body)
            if self.path=='/timeline/profile':
                calls.append(('timeline',payload));self.reply({'success':False,'error':'owned control refused'});return
            calls.append(('chat',payload))
            if payload.get("delay_s"):
                import time
                time.sleep(payload["delay_s"])
            prompt=payload['messages'][-1]['content']
            text=('5' if isinstance(prompt,str) and prompt.startswith('Add one') else
                '北京' if payload.get('user_meta') else '4')
            if calls.reply_override is not None:text=calls.reply_override
            if not payload.get('stream'):self.reply({'choices':[{'message':{'content':text}}]});return
            output=('data: '+json.dumps({'choices':[{'delta':{'content':text}}]})+'\n\n'+
                'data: '+json.dumps({'choices':[],'usage':{'completion_tokens':1}})+'\n\ndata: [DONE]\n\n').encode()
            self.reply(output,'text/event-stream')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}',calls
    finally:server.shutdown();server.server_close();thread.join(5)


def cli(module,*args):
    result=subprocess.run([sys.executable,'-m',module,*map(str,args)],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    return result


@pytest.mark.parametrize('module,warmup',[
    ('omni_flow.examples.deepseek_v2_llm_only.request_concurrent',1),
    ('omni_flow.examples.longcat_lion.chunk.request_concurrent',0),
])
def test_causal_text_clis_preserve_session_rounds_and_warmup(module,warmup,endpoint,tmp_path):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f'optional example module not present: {module}')
    url,calls=endpoint
    extra=['--warmup',str(warmup)] if warmup else []
    result=cli(module,'--url',url+'/v1/chat/completions','--model','fixture','--mode','multi',
        '--rounds',2,'--sessions',2,'--concurrency',2,'--max-new-tokens',2,'--quiet','--native-output-dir',tmp_path/'native',*extra)
    assert 'rounds:   total=4 ok=4 failed=0' in result.stdout
    chats=[value for kind,value in calls if kind=='chat']
    assert len(chats)==(2+warmup)*2
    groups={}
    for request in chats:groups.setdefault(request['metadata']['session_id'],[]).append(request)
    assert len(groups)==2+warmup and all(len(group)==2 for group in groups.values())
    assert (tmp_path/'native/events.json').is_file() and (tmp_path/'native/client.json').is_file()
    assert (tmp_path/'native/report.json').is_file()


def test_http_contract_cli_binds_real_history_and_stages_disconnect_recovery(tmp_path,endpoint):
    url,calls=endpoint
    cli('omni_flow.examples.qwen4.ci.tools.check_http','--url',url,'--output',tmp_path)
    result=json.loads((tmp_path/'http.json').read_text())
    assert result['passed'] and len(result['records'])==9
    history=[value for _,value in calls if len(value['messages'])==3]
    assert len(history)==1 and history[0]['messages'][1]['content']=='4'
    raw=json.loads(Path(result['native_events']).read_text())
    assert raw['requests'][0]['drained_ns']<=raw['requests'][1]['start_ns']


def test_pd_stress_native_sendtime_and_correctness(tmp_path,endpoint):
    url,calls=endpoint
    output=tmp_path/'pd.json'
    cli('omni_flow.examples.deepseek_v2_llm_only.benchmark_pd','--url',url+'/v1/chat/completions',
        '--model','fixture','--requests',3,'--concurrency',2,'--synthetic-repetitions',1,
        '--max-new-tokens',2,'--output',output)
    result=json.loads(output.read_text())
    assert result['ok'] and result['summary']['success_count']==3 and result['summary']['real_correct']
    assert all(request['user_meta']['_omni_perf_entry_start_unix_ns']>1_000_000_000 for _,request in calls)
    assert result['native']['timing_identity']=='rust-client-send-to-drain-v1'


def test_seedtts_and_llama_audio_use_native_batch_without_stream_token_estimates(tmp_path,endpoint):
    import importlib.util
    from omni_flow.examples.qwen3_asr.benchmark_asr_seedtts import SampleInput,run_asr_transcription
    url,calls=endpoint
    path=tmp_path/'input.wav'
    with wave.open(str(path),'wb') as audio:
        audio.setnchannels(1);audio.setsampwidth(2);audio.setframerate(16000);audio.writeframes(b'\0\0'*160)
    has_llama_moe = importlib.util.find_spec('omni_flow.examples.llama_moe_asr') is not None
    if has_llama_moe:
        result=cli('omni_flow.examples.llama_moe_asr.request_concurrent','--url',url+'/v1/audio/transcriptions',
            '--model','fixture','--audio',path,'--mode','multi','--rounds',2,'--sessions',2,'--concurrency',2,
            '--metrics-output',tmp_path/'metrics.json','--quiet')
        metrics=json.loads((tmp_path/'metrics.json').read_text())
        assert metrics['passed'] and metrics['total_output_tokens']==12
        assert Path(metrics['native']['raw_events_file']).is_file()
        assert (Path(metrics['native']['raw_events_file']).parent/'client.json').is_file()
        assert 'ttft_ms' not in metrics['statistics'] and 'tpot_ms' not in metrics['statistics']
    from urllib.parse import urlsplit
    parsed=urlsplit(url)
    args=SimpleNamespace(host=parsed.hostname,port=parsed.port,lang='en',return_timestamps=True,
        max_new_tokens=2,temperature=0,timeout=5,native_output_dir=tmp_path/'seed-native')
    sample=SampleInput('sample','a real transcript',str(path),'a real transcript')
    rows,wall=run_asr_transcription([sample,sample],args=args,concurrency=2,warmup_samples=[sample])
    assert len(rows)==2 and all(row.is_success for row in rows) and wall>0
    assert all(row.output_tokens==3 and row.text_ttft_s is None and row.tpot_s is None for row in rows)
    assert len(calls)==(7 if has_llama_moe else 3)


def test_pd_correctness_failure_stops_native_admission_and_preserves_failure_fields(tmp_path,endpoint):
    url,calls=endpoint;calls.reply_override='上海'
    output=tmp_path/'pd-failed.json'
    result=subprocess.run([sys.executable,'-m','omni_flow.examples.deepseek_v2_llm_only.benchmark_pd',
        '--url',url+'/v1/chat/completions','--model','fixture','--requests','4','--concurrency','1',
        '--max-new-tokens','2','--synthetic-repetitions','1','--output',str(output)],capture_output=True,text=True,timeout=30)
    assert result.returncode==1,result.stderr
    report=json.loads(output.read_text())
    assert not report['ok'] and report['summary']['claimed_count']==3
    assert report['summary']['failure_count']==1 and not report['summary']['real_correct']
    assert report['results'][-1]['real_correct'] is False and report['results'][-1]['output']=='上海'
    # The established workload places its semantic probe at index N//2.
    assert len(calls)==3


@pytest.mark.parametrize('line,failed',[('info [ERROR]suffix is not a level\n',False),
    ('info [ERROR] actual runtime failure\n',True),('[memorymanager] HANDLE ERROR\n',True)])
def test_native_log_policy_preserves_level_boundaries_and_case_folding(tmp_path,endpoint,line,failed):
    from omni_flow.utils.client.batch import http_spec,run_batch
    url,_=endpoint
    path=tmp_path/'service.log';path.write_text(line)
    request=http_spec(url+'/v1/chat/completions',dict(messages=[dict(role='user',content='hello')],stream=True,delay_s=.1))
    report=run_batch([request],[],concurrency=1,warmup_concurrency=1,timeout_s=5,directory=tmp_path/'native',
        failure_log=dict(path=str(path),offset=0,poll_s=.005,case_insensitive=True,whitespace_tokens=['[ERROR]'],
            clauses=[['[MemoryManager]','handle error']]),failure_drain_grace_s=.01)
    assert report['passed'] is (not failed),report
    if failed:assert any(reason.startswith('native failure log: ') for reason in report['errors'])


def test_http_contract_probes_original_service_with_actual_native_admission_queue(tmp_path,endpoint,monkeypatch):
    """The real queue owns /health itself and deliberately has no /webui/config."""
    from omni_flow.ci.request_queue import CIRequestQueue
    from omni_flow.utils.client.batch import run_batch
    url,_=endpoint
    owner=CIRequestQueue(url+'/v1/chat/completions',concurrency=2)
    owner.start()
    try:
        for key,value in owner.environment.items():monkeypatch.setenv(key,value)
        management=run_batch([dict(url=owner.base_url+'/health',method='GET',headers={},body=b'',
            framing='json',terminal=None)],[],concurrency=1,warmup_concurrency=1,timeout_s=5,
            directory=tmp_path/'queue-health')
        health=json.loads(base64.b64decode(management['requests'][0]['events'][0]['data_base64']))
        assert health['runtime']=='rust' and 'status' not in health
        cli('omni_flow.examples.qwen4.ci.tools.check_http','--url',url,'--output',tmp_path/'http')
        result=json.loads((tmp_path/'http/http.json').read_text())
        assert result['passed']
        plan=json.loads(Path(result['native_events']).with_name('plan.json').read_text())
        assert [row['url'] for row in plan['warmup']]==[url+'/health',url+'/webui/config',url+'/v1/models']
        assert all(row['url']==owner.endpoint_url for row in plan['requests'])
    finally:stats=owner.stop()
    assert stats['accepted']==9 and stats['active']==0
    assert stats['completed']+stats['cancelled']==9


def rejected_completed_native(tmp_path, *, interrupted=False, audio=False):
    """A late owner failure remains a failed batch despite valid completed rows."""
    value={'text':'a real transcript','timestamps':[],'usage':{'completion_tokens':3}} if audio else {'choices':[{'delta':{'content':'北京'}}],'usage':{'completion_tokens':1}}
    event=dict(observed_ns=2_000_000,data_base64=base64.b64encode(json.dumps(value).encode()).decode())
    events=[event] if audio else [event,dict(observed_ns=2_000_000,data_base64=base64.b64encode(b'[DONE]').decode())]
    row=dict(id='requests-0',lane=0,start_ns=1_000_000,headers_ns=1_500_000,terminal_ns=2_000_000,
        drained_ns=2_000_000,status=200,error=None,events=events)
    report=dict(passed=False,interrupted=interrupted,errors=[] if interrupted else ['late native lifecycle failure'],
        requests=[row],warmup=[],measured_started_ns=1_000_000,measured_drained_ns=2_000_000,
        warmup_started_ns=0,warmup_drained_ns=0,warmup_schedule='bounded-closed-loop-v1',
        not_started_request_count=0,warmup_not_started_count=0,
        raw_events_file=str(tmp_path/'rejected-events.json'),client_sha256='a'*64,timing_identity='rust-client-send-to-drain-v1',
        timing_boundaries={},arrival_schedule='bounded-closed-loop-v1',clock='CLOCK_MONOTONIC/client-host/ns',
        initialization_ns=0,cleanup_ns=0)
    Path(report['raw_events_file']).write_text(json.dumps(report))
    return report


@pytest.mark.parametrize('interrupted',[False,True])
def test_pd_final_verdict_rejects_native_failure_after_valid_responses(tmp_path,monkeypatch,interrupted):
    from omni_flow.examples.deepseek_v2_llm_only import benchmark_pd as pd
    native=rejected_completed_native(tmp_path,interrupted=interrupted)
    outcome=pd.ClaimOutcome([pd.RequestResult(0,'session','real_text_correctness',True,real_correct=True,output='北京')],
        claimed_count=1,first_failure_index=None,first_failure_reason='',interrupted=interrupted,
        stop_source='keyboard_interrupt' if interrupted else 'native_batch_failure')
    monkeypatch.setattr(pd,'run_native_requests',lambda *args:(outcome,native))
    output=tmp_path/'pd.json'
    assert pd.main(['--model','fixture','--requests','1','--output',str(output)])==1
    report=json.loads(output.read_text())
    assert report['summary']['failure_count']==0 and report['summary']['real_correct']
    assert not report['ok'] and report['native']['passed'] is False


@pytest.mark.parametrize('interrupted',[False,True])
def test_llama_directory_verdict_rejects_native_failure_after_valid_responses(tmp_path,monkeypatch,interrupted):
    import importlib.util
    if importlib.util.find_spec('omni_flow.examples.llama_moe_asr') is None:
        pytest.skip('optional llama_moe_asr example not present')
    from omni_flow.examples.llama_moe_asr import request_concurrent as llama
    directory=tmp_path/'wav';directory.mkdir();audio=directory/'sample.wav'
    with wave.open(str(audio),'wb') as stream:
        stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(16000);stream.writeframes(b'\0\0'*160)
    monkeypatch.setattr(sys,'argv',['llama','--audio-dir',str(directory),'--model','fixture','--output',str(tmp_path/'transcripts.txt')])
    args=llama.parse_args()
    monkeypatch.setattr(llama,'run_sequences',lambda *args,**kwargs:rejected_completed_native(tmp_path,interrupted=interrupted,audio=True))
    assert llama.run_directory_mode(args)==1
    assert 'a real transcript' in Path(args.output).read_text()


@pytest.mark.parametrize('interrupted',[False,True])
def test_seedtts_rejects_native_failure_after_valid_transcript(tmp_path,monkeypatch,interrupted):
    from omni_flow.examples.qwen3_asr import benchmark_asr_seedtts as seed
    from omni_flow.utils.client import batch as native_client
    audio=tmp_path/'sample.wav'
    with wave.open(str(audio),'wb') as stream:
        stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(16000);stream.writeframes(b'\0\0'*160)
    args=seed.parse_args(['--port','8181','--native-output-dir',str(tmp_path/'native'),'--lang','en'])
    native=rejected_completed_native(tmp_path,interrupted=interrupted,audio=True)
    monkeypatch.setattr(native_client,'run_batch',lambda *args,**kwargs:native)
    sample=seed.SampleInput('sample','a real transcript',str(audio),'')
    rows,wall=seed.run_asr_transcription([sample],args=args,concurrency=1)
    result,=rows
    assert wall>0 and result.text=='a real transcript' and not result.is_success
    assert 'native batch rejected' in result.error
    assert result.native_evidence['passed'] is False and result.native_evidence['interrupted'] is interrupted


def test_seedtts_cli_returns_failure_and_persists_failed_payload(tmp_path,monkeypatch):
    from omni_flow.examples.qwen3_asr import benchmark_asr_seedtts as seed
    audio=tmp_path/'sample.wav';audio.write_bytes(b'fixed-audit-input')
    meta=tmp_path/'input.lst';meta.write_text('fixture')
    output=tmp_path/'summary.json'
    monkeypatch.setattr(sys,'argv',['seed','--port','8181','--meta',str(meta),'--output',str(output),'--concurrencies','1'])
    monkeypatch.setattr(seed,'load_seedtts_samples',lambda *args,**kwargs:[seed.SampleInput('sample','hello',str(audio),'')])
    monkeypatch.setattr(seed,'_sweep',lambda *args:[dict(passed=False)])
    monkeypatch.setattr(seed,'_print_table',lambda *args:None)
    monkeypatch.setattr(seed,'_collect_provenance',lambda *args:{})
    assert seed.main()==1
    assert json.loads(output.read_text())['passed'] is False


def test_timeline_business_rejection_keeps_native_events_and_identity(tmp_path,endpoint,monkeypatch):
    from omni_flow.examples.deepseek_v2_llm_only import benchmark_pd as pd
    url,calls=endpoint
    monkeypatch.setenv('OMNI_CI_OUTPUT_DIR',str(tmp_path))
    with pytest.raises(RuntimeError,match='timeline control rejected'):
        pd.timeline_control(url+'/timeline/profile',{'action':'start','session':'owned'},5)
    assert len(calls)==1 and calls[0][0]=='timeline'
    directory=tmp_path/'timeline-control'
    assert (directory/'events.json').is_file() and (directory/'report.json').is_file()
    assert (directory/'plan.json').is_file() and (directory/'native.log').is_file()
    identity=json.loads((directory/'client.json').read_text())
    assert len(identity['client_sha256'])==64
    report=json.loads((directory/'report.json').read_text())
    # Wire completion is retained independently from rejected business ACK.
    assert report['passed'] and json.loads(base64.b64decode(report['requests'][0]['events'][0]['data_base64']))['success'] is False
