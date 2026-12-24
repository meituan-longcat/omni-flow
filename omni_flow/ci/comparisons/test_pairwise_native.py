"""A single native pairwise owner preserves media ordering and scoring gates."""
import base64
import contextlib
import io
import json
import re
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

from PIL import Image
import pytest

from omni_flow.ci.comparisons import pairwise
from omni_flow.ci.comparisons.test_pairwise import _manifest,_spec
from omni_flow.utils.client import batch as native_client


@pytest.fixture
def judge():
    class State:
        calls=[];active=0;maximum=0;fail_image=False
        transcripts={};lock=threading.Lock()
    state=State()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args):pass
        def do_POST(self):
            body=self.rfile.read(int(self.headers['Content-Length']))
            with state.lock:
                state.active+=1;state.maximum=max(state.maximum,state.active)
            try:
                time.sleep(.025)
                code=200
                if self.headers['Content-Type'].startswith('multipart/'):
                    filename=re.search(rb'filename="([^"]+)"',body).group(1).decode()
                    state.calls.append(('audio',filename,body))
                    value={'text':state.transcripts[filename]}
                else:
                    request=json.loads(body);state.calls.append(('vision',request,body))
                    assert request['stream'] is False
                    images=[part for part in request['messages'][0]['content'] if part.get('type')=='image_url']
                    assert len(images)==2
                    first=Image.open(io.BytesIO(base64.b64decode(images[0]['image_url']['url'].split(',',1)[1]))).getpixel((0,0))
                    value={'choices':[{'message':{'content':json.dumps({'decision':'A' if first==(0,128,0) else 'B'})}}]}
                    if state.fail_image and 'sample-000' in request['messages'][0]['content'][0]['text']:
                        code=503;value=b'owned gateway unavailable'
                payload=json.dumps(value).encode() if isinstance(value,dict) else value
                self.send_response(code);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(payload)));self.end_headers()
                with contextlib.suppress(BrokenPipeError,ConnectionResetError):self.wfile.write(payload);self.wfile.flush()
            finally:
                with state.lock:state.active-=1
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}/judge',state
    finally:server.shutdown();server.server_close();thread.join(5)


def image_manifests(tmp_path, *, count,identical_first=False):
    base=[];test=[]
    for index in range(count):
        first=tmp_path/f'baseline-{index}.png';second=tmp_path/f'candidate-{index}.png'
        Image.new('RGB',(4,4),'red').save(first)
        Image.new('RGB',(4,4),'red' if identical_first and index==0 else 'green').save(second)
        base.append((f'sample-{index:03d}',first,'make it green'))
        test.append((f'sample-{index:03d}',second,'make it green'))
    return (_manifest(tmp_path/'base',modality='image',samples=base),
        _manifest(tmp_path/'candidate',modality='image',samples=test))


def test_pairwise_vision_one_native_owner_caps_active_pairs_and_scores_after_io(tmp_path,monkeypatch,judge):
    url,state=judge;base,test=image_manifests(tmp_path,count=3,identical_first=True)
    monkeypatch.setenv('OMNI_CI_MEDIA_JUDGE_MAX_WORKERS','2')
    launches=[];popen=native_client.subprocess.Popen
    def launch(*args,**kwargs):launches.append(args[0]);return popen(*args,**kwargs)
    monkeypatch.setattr(native_client.subprocess,'Popen',launch)
    completed=False;run=pairwise.run_sequences;parse=pairwise._judge_response_text
    def batch(*args,**kwargs):
        nonlocal completed
        value=run(*args,**kwargs);completed=True;return value
    def text(value):
        assert completed,'quality parsing must happen after the whole native batch drains'
        return parse(value)
    monkeypatch.setattr(pairwise,'run_sequences',batch);monkeypatch.setattr(pairwise,'_judge_response_text',text)
    spec=_spec('vision_pairwise_judge',count=3).model_copy(update={'endpoint':url,'concurrency':4})
    report=pairwise.run_pairwise_judge(spec=spec,baseline_manifest=base,candidate_manifest=test,output_path=tmp_path/'report.json')
    assert report['passed'] and report['decision_counts']=={'baseline':0,'candidate':2,'equal':1,'inconsistent':0}
    assert len(launches)==1 and len(state.calls)==4 and state.maximum==2
    assert report['samples'][0]['identity_short_circuit'] and report['samples'][0]['duration_ms']==0
    for sample in report['samples'][1:]:
        first,last=sample['native_arrivals']
        assert first['lane']==last['lane'] and first['drained_ns']<=last['start_ns']
        assert sample['duration_ms']==pytest.approx((last['drained_ns']-first['start_ns'])/1e6)
        assert sample['forward']['decision']=='B' and sample['reverse']['decision']=='A'
    plan=json.loads((tmp_path/'report.native/plan.json').read_text())
    assert plan['concurrency']==2 and plan['sequences']==[[0,1],[2,3]]
    assert json.loads((tmp_path/'report.json').read_text())==report


@pytest.mark.parametrize('metric,reference,transcripts,passed',[
    ('cer','你好，世界。',('你好，世界。','你好。世界，'),True),
    ('wer','hello world',('hello world','wrong transcript'),False),
])
def test_pairwise_asr_transcribes_each_wav_once_then_reuses_punctuation_policy(tmp_path,judge,metric,reference,transcripts,passed):
    url,state=judge;base=[];test=[]
    for side,byte,reply,target in [('baseline',1,transcripts[0],base),('candidate',2,transcripts[1],test)]:
        path=tmp_path/f'{side}.wav'
        with wave.open(str(path),'wb') as stream:
            stream.setnchannels(1);stream.setsampwidth(2);stream.setframerate(16000);stream.writeframes(bytes([byte,0])*160)
        target.append(('sample-000',path,reference));state.transcripts[path.name]=reply
    baseline=_manifest(tmp_path/'base',modality='audio',samples=base)
    candidate=_manifest(tmp_path/'test',modality='audio',samples=test)
    spec=_spec('asr_pairwise_judge',protocol='openai_audio').model_copy(update={'endpoint':url,'metric':metric})
    report=pairwise.run_pairwise_judge(spec=spec,baseline_manifest=baseline,candidate_manifest=candidate,output_path=tmp_path/'asr.json')
    assert report['passed'] is passed and len(state.calls)==2
    assert [row[1] for row in state.calls]==['baseline.wav','candidate.wav']
    sample=report['samples'][0]
    assert sample['forward']['response']['first_transcript']==sample['reverse']['response']['second_transcript']
    assert sample['forward']['response']['second_transcript']==sample['reverse']['response']['first_transcript']
    if metric=='cer':
        assert sample['forward']['response']['first_error_rate']==0
        assert sample['forward']['response']['second_error_rate']==0
    else:assert report['checks']['candidate_vote_majority'] is False


def test_pairwise_http_failure_blocks_only_its_causal_reverse_and_fails_complete_gate(tmp_path,judge):
    url,state=judge;state.fail_image=True
    baseline,candidate=image_manifests(tmp_path,count=2)
    spec=_spec('vision_pairwise_judge',count=2).model_copy(update={'endpoint':url,'concurrency':2})
    report=pairwise.run_pairwise_judge(spec=spec,baseline_manifest=baseline,candidate_manifest=candidate,output_path=tmp_path/'failed.json')
    assert not report['passed'] and report['checks']['complete'] is False
    assert report['sample_count']==2 and report['successful_sample_count']==1
    assert len(state.calls)==3 and report['native']['not_started_request_count']==1
    raw=json.loads(Path(report['native']['raw_events_file']).read_text())
    assert len(raw['requests'])==3
    lineage=json.loads((Path(report['native_evidence_directory'])/'client.json').read_text())
    assert lineage['client_sha256']==report['native']['client_sha256']
    assert report['samples'][0]['passed'] is False and '503' in report['samples'][0]['error']
    assert report['samples'][1]['physical_decision']=='candidate'


def test_pairwise_native_plan_failure_keeps_binary_lineage_log_and_failed_report(tmp_path,judge,monkeypatch):
    url,state=judge;baseline,candidate=image_manifests(tmp_path,count=1)
    prepare=pairwise._judge_request_spec
    def invalid(spec,messages):
        value=prepare(spec,messages);value['framing']='invalid-protocol-contract';return value
    monkeypatch.setattr(pairwise,'_judge_request_spec',invalid)
    report=pairwise.run_pairwise_judge(spec=_spec('vision_pairwise_judge').model_copy(update={'endpoint':url}),
        baseline_manifest=baseline,candidate_manifest=candidate,output_path=tmp_path/'plan-failed.json')
    assert not report['passed'] and report['checks']['complete'] is False
    assert report['native_launch_failure'] and state.calls==[]
    directory=Path(report['native_evidence_directory'])
    lineage=json.loads((directory/'client.json').read_text())
    assert len(lineage['client_sha256'])==64 and Path(lineage['client_executable']).is_file()
    assert 'invalid native plan schema' in (directory/'native.log').read_text()
    assert (directory/'plan.json').is_file() and json.loads((tmp_path/'plan-failed.json').read_text())==report
    prepared=json.loads((directory/'preparation.json').read_text())
    assert prepared['requested_count']==2 and prepared['sha256']==lineage['client_sha256']
