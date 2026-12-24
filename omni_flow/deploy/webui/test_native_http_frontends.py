"""WebUI routes and adapters use real Rust-owned HTTP, without Python clients."""
import asyncio
import base64
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import aiohttp
from fastapi.testclient import TestClient
import pytest

from omni_flow.deploy.webui import server
from omni_flow.deploy.webui.catalog.entry_backend import EntryCatalogBackend
from omni_flow.deploy.webui.catalog.probe import ServiceStatusProbe
from omni_flow.deploy.webui.catalog.types import ModelDefinition, ServiceDefinition


@pytest.fixture
def backend(monkeypatch):
    state = SimpleNamespace(requests=[], error_body=b'backend-error-'*2000, release=threading.Event(),
        disconnected=threading.Event(), wait_for_release=False, hold_stream=False,
        released_by_event=False, health_delay=0., active=0, max_active=0, lock=threading.Lock(), video_bad_sequence=False)
    def forbidden_python_client(*args, **kwargs):
        raise AssertionError('WebUI attempted Python HTTP transport')
    monkeypatch.setattr(aiohttp, 'ClientSession', forbidden_python_client)
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *_): pass
        def reply(self, body, *, status=200, mime='application/json', headers=None):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            for key, value in (headers or {}).items(): self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body);self.wfile.flush()
        def do_GET(self):
            path = urlsplit(self.path).path
            state.requests.append(dict(method='GET', path=self.path))
            if path == '/redirect-audio':
                self.reply(b'', status=302, headers={'Location':'/audio.wav'});return
            if path == '/audio.wav':
                self.reply(b'RIFF-native-audio', mime='audio/wav');return
            if path == '/webui/config':
                value = {'_entry':{'api':'openai_chat'},'service':{'id':'entry'},'models':[{
                    'id':'fixture','family':'fixture','capabilities':{'input_modalities':['text'],'output_modalities':['text']},
                    'realtime':{'enabled':False,'vad':{'enabled':False},'video':{'enabled':False}}}]}
            elif path == '/health': value = {'status':'healthy'}
            elif path == '/v1/models': value = {'data':[{'id':'fixture'}]}
            elif path.startswith('/timeline'): value = {'success':True,'trace_id':'native-trace'}
            else: value = {'unknown':path}
            with state.lock:
                state.active += 1;state.max_active=max(state.max_active,state.active)
            try:
                if path in ('/health','/v1/models'): time.sleep(state.health_delay)
                self.reply(json.dumps(value).encode())
            except (BrokenPipeError, ConnectionResetError): pass
            finally:
                with state.lock: state.active -= 1
        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            path = urlsplit(self.path).path
            if self.headers.get('Content-Type','').startswith('multipart/form-data'):
                message = BytesParser(policy=default).parsebytes(
                    ('Content-Type: '+self.headers['Content-Type']+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+body)
                fields = {part.get_param('name', header='content-disposition'):part.get_payload(decode=True)
                          for part in message.iter_parts()}
                state.requests.append(dict(method='POST', path=path, fields=fields))
                self.reply(b'{"text":"native transcript"}');return
            value = json.loads(body)
            state.requests.append(dict(method='POST', path=path, json=value))
            if (value.get('messages') or [{}])[0].get('content') == 'reject':
                self.reply(state.error_body,status=429,mime='application/octet-stream');return
            if path == '/profiler':
                self.reply(b'{"success":true}');return
            video_input=value.get('omni_input') or {}
            if video_input.get('generation_id') or video_input.get('camera_command'):
                from omni_flow.examples.solar_h3_pipeline.contracts import SCHEMA
                generation=video_input.get('generation_id','g')
                if video_input.get('camera_command'):
                    values=[('camera_ack',{'accepted':True,'sequence_no':2})]
                else:
                    values=[('video_event',dict(schema=SCHEMA,generation_id=generation,type='started')),
                            ('video_event',dict(schema=SCHEMA,generation_id=generation,type='segment',
                                sequence_no=1 if state.video_bad_sequence else 0,frame_start=0,frame_count=17,
                                data=base64.b64encode(b'x'*70000).decode())),
                            ('video_event',dict(schema=SCHEMA,generation_id=generation,type='completed',frame_count=17,segment_count=1))]
                wire=b''.join(b'data: '+json.dumps({'choices':[{'delta':{'content':[
                    {'type':'omni_event','name':name,'data':event}]}}]}).encode()+b'\n\n' for name,event in values)+b'data: [DONE]\n\n'
                self.send_response(200);self.send_header('Content-Type','text/event-stream')
                self.send_header('Content-Length',str(len(wire)));self.end_headers()
                try:
                    for part in (wire[:31],wire[31:65535],wire[65535:]):
                        self.wfile.write(part);self.wfile.flush()
                except (BrokenPipeError,ConnectionResetError): pass
                return
            if value.get('stream'):
                pcm = path == '/v1/audio/speech'
                first = b'\x01\x00\x02\x00' if pcm else b': keepalive\r\nid: native\r\ndata: {"choices":[{"delta":{"content":"first"}}]}\r\n\r\n'
                later = b'\x03\x00' if pcm else b'data: [DONE]\n\n'
                self.send_response(200)
                self.send_header('Content-Type','audio/pcm' if pcm else 'text/event-stream')
                self.send_header('Content-Length',str(len(first)+len(later)))
                if pcm:
                    self.send_header('x-sample-rate','16000');self.send_header('x-channels','1');self.send_header('x-bit-depth','16')
                self.end_headers()
                try:
                    if state.wait_for_release:
                        state.released_by_event=state.release.wait(3)
                    self.wfile.write(first);self.wfile.flush()
                    if state.hold_stream:
                        self.connection.settimeout(3)
                        if self.rfile.read(1) == b'': state.disconnected.set()
                        return
                    self.wfile.write(later);self.wfile.flush()
                except (BrokenPipeError,ConnectionResetError,TimeoutError): pass
                return
            if path == '/v1/audio/speech': self.reply(b'RIFF-native-output',mime='audio/wav');return
            self.reply(b'{"choices":[{"message":{"content":"native answer"}}]}')
    httpd=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    httpd.daemon_threads=True
    thread=threading.Thread(target=httpd.serve_forever,kwargs={'poll_interval':.01});thread.start()
    try: yield f'http://127.0.0.1:{httpd.server_port}',state
    finally:
        state.release.set();httpd.shutdown();httpd.server_close();thread.join(5)


def bind_catalog(monkeypatch, url, *, api='openai_chat'):
    model=ModelDefinition('fixture','fixture','test',service_id='entry')
    service=ServiceDefinition('entry',url,'test',extra={'_entry_api':api,'_entry_managed':True})
    class Backend:
        entry_url=url
        async def resolve_model_route(self, model_id): return model,service,{},None
        async def get_catalog(self, **kwargs): return {'models':[],'services':[],'issues':[]}
    monkeypatch.setattr(server,'catalog_backend',Backend())
    monkeypatch.setattr(server,'_is_proxy_target_allowed',lambda url:True)


def test_chat_proxy_preserves_nonstream_status_bytes_and_backend_model(monkeypatch,backend):
    url,state=backend;bind_catalog(monkeypatch,url)
    client=TestClient(server.app)
    response=client.post('/v1/chat/completions',json={'model':'fixture','messages':[{'role':'user','content':'hello'}]})
    assert response.status_code==200 and response.json()['choices'][0]['message']['content']=='native answer'
    rejected=client.post('/v1/chat/completions',json={'model':'fixture','messages':[{'role':'user','content':'reject'}]})
    assert rejected.status_code==429 and rejected.content==state.error_body
    assert state.requests[0]['json']['graph_name']=='send_request'


@pytest.mark.parametrize('tts',[False,True])
def test_streaming_adapters_keep_owner_loop_available_and_preserve_bytes(backend,tts):
    url,state=backend;state.wait_for_release=True
    async def scenario():
        async def release_on_owner_loop():
            await asyncio.sleep(.01);state.release.set()
        ticker=asyncio.create_task(release_on_owner_loop())
        if tts:
            stream=server._stream_tts_completion(url+'/v1/audio/speech',
                {'model':'fixture','messages':[{'role':'user','content':'speak'}]},'fixture')
        else:
            stream=server._stream_openai_completion(url+'/v1/chat/completions',{'stream':True})
        chunks=[chunk async for chunk in stream]
        await ticker
        assert state.released_by_event
        if tts:
            frames=[json.loads(chunk[6:].strip()) for chunk in chunks if chunk.startswith(b'data: {')]
            pcm=b''.join(base64.b64decode((frame['choices'][0]['delta'].get('audio') or {}).get('data','')) for frame in frames)
            assert pcm==b'\x01\x00\x02\x00\x03\x00'
            assert frames[0]['choices'][0]['delta']['audio']['sample_rate']==16000
            assert chunks[-1]==b'data: [DONE]\n\n'
        else:
            wire=b''.join(chunks)
            assert wire.startswith(b': keepalive\r\nid: native\r\n') and wire.endswith(b'data: [DONE]\n\n')
    asyncio.run(scenario())


def test_unconsumed_webui_stream_close_joins_backend_disconnect(backend):
    url,state=backend;state.hold_stream=True
    async def scenario():
        stream=server._stream_openai_completion(url+'/v1/chat/completions',{'stream':True})
        first=await asyncio.wait_for(anext(stream),2)
        assert b'first' in first
        await asyncio.wait_for(stream.aclose(),2)
        assert state.disconnected.wait(1)
    asyncio.run(scenario())


def test_multipart_asr_route_keeps_input_file_and_fields(monkeypatch,backend):
    url,state=backend;bind_catalog(monkeypatch,url,api='openai_audio_transcriptions')
    response=TestClient(server.app).post('/v1/audio/transcriptions',
        data={'model':'fixture','language':'en','temperature':'0.25'},
        files={'file':('speech.wav',b'RIFF-original-input','audio/wav')})
    assert response.status_code==200 and response.json()=={'text':'native transcript'}
    fields=state.requests[-1]['fields']
    assert fields=={'file':b'RIFF-original-input','model':b'fixture','language':b'en','temperature':b'0.25','response_format':b'json'}


@pytest.mark.parametrize('remote_audio',[False,True])
def test_chat_asr_supports_data_url_and_allowed_redirecting_audio(monkeypatch,backend,remote_audio):
    url,state=backend;bind_catalog(monkeypatch,url,api='openai_audio_transcriptions')
    source=url+'/redirect-audio' if remote_audio else 'data:audio/wav;base64,'+base64.b64encode(b'RIFF-native-audio').decode()
    response=TestClient(server.app).post('/v1/chat/completions',json={'model':'fixture','messages':[
        {'role':'user','content':[{'type':'audio_url','audio_url':{'url':source}}]}]})
    assert response.status_code==200 and response.json()['choices'][0]['message']['content']=='native transcript'
    assert state.requests[-1]['fields']['file']==b'RIFF-native-audio'
    assert 'language' not in state.requests[-1]['fields']
    if remote_audio: assert [row['path'] for row in state.requests[:2]]==['/redirect-audio','/audio.wav']


def test_catalog_native_capacity_and_latency_ignore_python_wall_clock(monkeypatch,backend):
    from omni_flow.deploy.webui.catalog import probe as module
    url,state=backend;state.health_delay=.02
    monkeypatch.setattr(module,'time',SimpleNamespace(time=lambda:42.))
    async def scenario():
        service=ServiceDefinition('entry',url,'test')
        rows=await ServiceStatusProbe(max_parallel=1).probe_services({'entry':service},{'entry':{'fixture'}})
        row=rows['entry']
        assert row['status']=='running' and row['checked_at']==42.
        assert row['elapsed_ms']>0 and row['health']['elapsed_ms']>0
        assert row['health']['started_ns']<=row['health']['drained_ns']
        assert row['models']['remote_model_ids']==['fixture'] and state.max_active==1
    asyncio.run(scenario())


def test_entry_catalog_status_uses_native_latency_and_invalidates_failed_entry(monkeypatch,backend):
    from omni_flow.deploy.webui.catalog import entry_backend as module
    url,state=backend;state.health_delay=.02
    monkeypatch.setattr(module,'time',SimpleNamespace(time=lambda:42.))
    async def scenario():
        client=EntryCatalogBackend(backend_url=url)
        result=await client.refresh()
        assert result['ok']
        row=next(iter(client._service_status.values()))
        assert row['status']=='running' and row['elapsed_ms']>0
    asyncio.run(scenario())


def test_timeline_and_profiler_http_controls_keep_paths_and_json(monkeypatch,backend):
    url,state=backend;bind_catalog(monkeypatch,url)
    client=TestClient(server.app)
    timeline=client.get('/api/timeline',params={'url':url+'/timeline'})
    assert timeline.status_code==200 and timeline.json()['ok']
    trace=client.get('/api/timeline/request',params={'url':url+'/timeline','trace_id':'a b'})
    assert trace.json()['ok'] and 'trace_id=a+b' in trace.json()['url']
    profile=client.post('/api/profiler/control',json={'action':'stop','url':url,'session':'native-test'})
    assert profile.status_code==200 and profile.json()['ok']
    assert state.requests[-1]['json']=={'action':'stop','session':'native-test'}


@pytest.mark.parametrize('bad_sequence',[False,True])
def test_video_routes_parse_large_fragmented_sse_and_keep_camera_session_separate(monkeypatch,backend,tmp_path,bad_sequence):
    from omni_flow.examples.solar_h3_pipeline.contracts import GRAPH_NAME
    url,state=backend;state.video_bad_sequence=bad_sequence
    model=ModelDefinition('fixture','fixture','test',service_id='entry',request_defaults={'graph_name':GRAPH_NAME})
    service=ServiceDefinition('entry',url,'test',extra={'_entry_api':'openai_chat'})
    class Backend:
        async def resolve_model_route(self, _model_id): return model,service,{},None
    monkeypatch.setattr(server,'catalog_backend',Backend())
    monkeypatch.setattr(server,'UPLOAD_DIR',tmp_path)
    image=tmp_path/'frame.png';image.write_bytes(b'uploaded fixture')
    client=TestClient(server.app)
    response=client.post('/api/video/stream',json={'model':'fixture','session_id':'native-video-session',
        'input_request':{'generation_id':'g','prompt':'scene','image':str(image),'interactive':True}})
    assert response.status_code==200
    events=[json.loads(line) for line in response.text.splitlines()]
    if bad_sequence:
        assert events[-1]['type']=='error' and 'order' in events[-1]['message']
    else:
        assert [event['type'] for event in events]==['started','segment','completed','finish']
        assert base64.b64decode(events[1]['data'])==b'x'*70000
        control=client.post('/api/video/control',json={'model':'fixture','session_id':'native-video-session',
            'camera_command':{'generation_id':'g','sequence_no':2}})
        assert control.status_code==200 and control.json()['accepted']
        outgoing=state.requests[-1]['json']
        assert outgoing['metadata']['session_id']!='native-video-session'
        assert outgoing['graph_name']!=GRAPH_NAME
