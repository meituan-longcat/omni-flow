"""Real socket fixture for judge codecs, scheduling, auth and error handling."""
import json
import sys
import threading
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

import pytest
from omni_flow.ci import evaluators


@pytest.fixture
def judge_socket(monkeypatch):
    callbacks={}
    prepared={}
    calls=[]
    batches=[]
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,*args): pass
        def do_POST(self):
            raw=self.rfile.read(int(self.headers['Content-Length']))
            key=self.headers['x-judge-fixture']
            kind,spec,argument=prepared[key]
            try:
                if kind=='chat':
                    wire=json.loads(raw)
                    assert wire['stream'] is False and wire['temperature']==0
                    assert wire['messages']==argument
                    output=callbacks[kind](spec,wire['messages'])
                    reply={'choices':[{'message':{'content':output}}]}
                else:
                    message=BytesParser(policy=default).parsebytes(
                        f"Content-Type: {self.headers['Content-Type']}\r\nMIME-Version: 1.0\r\n\r\n".encode()+raw)
                    parts={part.get_param('name',header='content-disposition'):part for part in message.iter_parts()}
                    assert parts['file'].get_payload(decode=True)==argument.read_bytes()
                    assert parts['file'].get_filename()==argument.name
                    fields={name:part.get_payload(decode=True).decode() for name,part in parts.items() if name!='file'}
                    for name,value in (('model',spec.model),('prompt',spec.prompt),('language',spec.asr_language)):
                        assert fields.get(name)==value if value else name not in fields
                    output=callbacks[kind](spec,argument)
                    reply={'text':output}
                status=200
            except BaseException as error:
                reply={'error':str(error)};status=500
            with lock: calls.append(dict(kind=kind,body=raw,headers=dict(self.headers),status=status))
            payload=json.dumps(reply,ensure_ascii=False).encode()
            self.send_response(status);self.send_header('Content-Length',str(len(payload)));self.end_headers()
            try: self.wfile.write(payload);self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError): pass
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever);thread.start()
    originals={'chat':evaluators._judge_request_spec,'audio':evaluators._audio_request_spec}
    installed=set()
    class Fixture:
        def install(self,kind,callback):
            callbacks[kind]=callback
            if kind in installed: return
            installed.add(kind)
            def prepare(spec,argument):
                request=originals[kind](spec,argument)
                with lock:
                    key=str(len(prepared));prepared[key]=(kind,spec,argument)
                request=dict(request,url=f'http://127.0.0.1:{server.server_port}/{kind}',
                    headers={**request['headers'],'x-judge-fixture':key})
                return request
            name='_judge_request_spec' if kind=='chat' else '_audio_request_spec'
            monkeypatch.setattr(evaluators,name,prepare)
            pairwise=sys.modules.get('omni_flow.ci.comparisons.pairwise')
            if pairwise is not None and hasattr(pairwise,name): monkeypatch.setattr(pairwise,name,prepare)
    fixture=Fixture();fixture.calls=calls;fixture.batches=batches
    original_batch=evaluators.native_client.run_batch
    def observe_batch(*args,**kwargs):
        raw=original_batch(*args,**kwargs)
        batches.append((kwargs,raw))
        return raw
    monkeypatch.setattr(evaluators.native_client,'run_batch',observe_batch)
    try: yield fixture
    finally: server.shutdown();server.server_close();thread.join(5)


def judge_spec(kind,**updates):
    from omni_flow.ci.manifest import EvaluatorSpec
    defaults=dict(id='wire-judge',kind='vision_judge' if kind=='chat' else 'asr_judge',
        protocol='openai_chat' if kind=='chat' else 'openai_audio',endpoint='http://fixture.invalid',
        model='judge-model',model_revision='frozen-judge',timeout_s=2)
    defaults.update(updates)
    return EvaluatorSpec.model_validate(defaults)


def test_native_json_judge_preserves_messages_and_authorization(judge_socket,monkeypatch):
    monkeypatch.setenv('OMNI_CI_JUDGE_API_KEY','fixture-token')
    messages=[{'role':'user','content':[{'type':'text','text':'choose accurately'}]}]
    judge_socket.install('chat',lambda spec,actual:[{'type':'text','text':'A'},{'type':'text','text':'B'}])
    assert evaluators._judge_request(judge_spec('chat'),messages)=='AB'
    headers={key.lower():value for key,value in judge_socket.calls[0]['headers'].items()}
    assert headers['authorization']=='Bearer fixture-token'
    payload=json.loads(judge_socket.calls[0]['body'])
    assert payload['model']=='judge-model' and payload['messages']==messages and payload['stream'] is False


def test_native_audio_judge_sends_exact_multipart_bytes_and_fields(tmp_path,judge_socket,monkeypatch):
    monkeypatch.setenv('OMNI_CI_JUDGE_API_KEY','fixture-token')
    audio=tmp_path/'speech.wav';audio.write_bytes(b'RIFF\0\0trailing\0\0')
    judge_socket.install('audio',lambda spec,path:'原文 transcript')
    spec=judge_spec('audio',prompt='exact prompt',asr_language='zh')
    assert evaluators._openai_audio(spec,audio)=='原文 transcript'
    headers={key.lower():value for key,value in judge_socket.calls[0]['headers'].items()}
    assert headers['authorization']=='Bearer fixture-token' and headers['content-type'].startswith('multipart/form-data; boundary=')


def test_native_audio_judge_rejects_nonstring_transcript(tmp_path,judge_socket):
    audio=tmp_path/'speech.wav';audio.write_bytes(b'pcm')
    judge_socket.install('audio',lambda spec,path:None)
    with pytest.raises(ValueError,match='string text field'):
        evaluators._openai_audio(judge_spec('audio'),audio)


def test_native_judge_http_error_retains_status_and_drained_diagnostics(judge_socket):
    from omni_flow.utils.client.sync_http import NativeHTTPError
    def failure(*args): raise RuntimeError('upstream judge failed')
    judge_socket.install('chat',failure)
    with pytest.raises(NativeHTTPError) as caught:
        evaluators._judge_request(judge_spec('chat'),[{'role':'user','content':'judge'}])
    assert caught.value.status==500
    assert b'upstream judge failed' in caught.value.body
    row=caught.value.row
    assert row['drained_ns']>=row['start_ns']
