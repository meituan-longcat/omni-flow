"""Whole native multi-graph HTTP entry, exercising real graph owners and IO."""
import os
import pytest
from test_python_roles import BLOCK_OLD,run_python

SETUP = r'''
import asyncio,json,os,shutil,socket,subprocess,tempfile,threading,time,base64,aiohttp,redis
from pathlib import Path
from tokenizers import Tokenizer,models,decoders
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl,NullMemoryManager
from omni_flow.compute_flow.entry.http_adapter import HttpServer
from omni_flow.examples.hunyuan_image3_pipeline.e2e.entry import _OPENAI_MODELS,Entry
NAMES=['understand','generate','auto_llm','auto_dit']
class _CrossEvent:
    def __init__(self):
        self._flag=False; self._lock=threading.Lock(); self._waiters=[]
    def is_set(self): return self._flag
    def set(self):
        with self._lock:
            self._flag=True; waiters,self._waiters=self._waiters,[]
        for loop,fut in waiters:
            if not fut.done():
                loop.call_soon_threadsafe(lambda f=fut: f.done() or f.set_result(True))
    async def wait(self):
        if self._flag: return True
        loop=asyncio.get_running_loop(); fut=loop.create_future()
        with self._lock:
            if self._flag: return True
            self._waiters.append((loop,fut))
        return await fut
def _start_redis():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0)); port=listener.getsockname()[1]
    directory=tempfile.mkdtemp(prefix='hunyuan-native-http-redis-')
    binary=os.environ.get('REDIS_SERVER_BIN','/opt/omni-flow/redis/usr/bin/redis-server')
    if not os.path.isfile(binary): binary='redis-server'
    proc=subprocess.Popen([binary,'--bind','127.0.0.1','--port',str(port),'--save','','--appendonly','no','--dir',directory],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    client=redis.Redis(host='127.0.0.1',port=port); deadline=time.monotonic()+5.0
    while True:
        try:
            if client.ping(): client.close(); return proc,port,directory
        except redis.ConnectionError:
            if time.monotonic()>deadline:
                proc.terminate(); proc.wait(timeout=5); shutil.rmtree(directory,ignore_errors=True); raise
            time.sleep(.01)
async def setup(tmp,forward,decode=False):
    plans={}
    for name in NAMES:
        path=Path(tmp)/f'{name}.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nworker=Role()\nentry=Role()\ninput_request=Placeholder()\noutput_tokens,output_text,image_b64,latents_summary=worker.constant(inputs=[input_request])\nentry._graph_call(name="+repr(name)+",inputs=[input_request],wait_outputs=[output_tokens,output_text],finish_flags_or=[[image_b64],[latents_summary]])\n")
        plans[name]=GraphParser(str(path)).compile()
    redis_proc,redis_port,redis_dir=_start_redis()
    class Role(RoleImpl): constant=forward
    worker_role=Role('worker','',server_port=0,redis_host='127.0.0.1',redis_port=redis_port,_compiled_plans=plans,memory_manager=NullMemoryManager())
    role=RoleImpl('entry','',server_port=0,redis_host='127.0.0.1',redis_port=redis_port,_compiled_plans=plans,memory_manager=NullMemoryManager())
    _orig_stop_async=role.stop_async
    async def _stop_both():
        try: await _orig_stop_async()
        finally:
            try: await worker_role.stop_async()
            finally:
                redis_proc.terminate()
                try: redis_proc.wait(timeout=5)
                except subprocess.TimeoutExpired: redis_proc.kill()
                shutil.rmtree(redis_dir,ignore_errors=True)
    role.stop_async=_stop_both
    worker_role.start()
    role.start()
    worker_role.server_register.heartbeat()
    role.server_register.heartbeat()
    for name in NAMES:
        worker_role._ensure_engine(name)
        role._ensure_engine(name)
    role._install_cancel_coordinator(asyncio.get_running_loop())
    bound={name:role._native_origin_plan(name) for name in NAMES}
    tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True));tokenizer.decoder=decoders.ByteFallback();tokenizer.add_special_tokens(["<think>","</think>"])
    for name in ['understand','auto_llm']:
        bound[name].configure_result(dict(decode_text=decode,codecs=[dict(tokenizer_json=tokenizer.to_str(),token_ids_field='output_tokens',text_field='output_text',skip_special_tokens=Entry.OUTPUT_PROTOCOLS[name].get('skip_special_tokens',True))]))
    handler=native().RustImplementation('hunyuan.http',dict(models=_OPENAI_MODELS,media_types={'png':'image/png'},tokenizer_json=tokenizer.to_str()),graphs=bound)
    # Runtime Python entry callbacks must not participate in native HTTP/graph work.
    def forbidden(*args,**kwargs):raise AssertionError('Python Entry orchestration used')
    role.graph_call_with_cancel=forbidden;role.start_graph_call=forbidden
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    for path in ['/v1/chat/completions','/graph']:server.register_route('POST',path,handler)
    server.start()
    return role,server,f'http://127.0.0.1:{server.get_actual_port()}'
def payload(mode,stream=True,session='s'):
    model='understand' if mode=='understand' else 'generate' if mode=='generate' else 'auto'
    return dict(model=f'hunyuan-image3-{model}',messages=[dict(role='user',content='draw')],stream=stream,session_id=session,timeout=10)
'''

@pytest.mark.parametrize('mode',['understand','auto_text','auto_image','generate'])
@pytest.mark.parametrize('stream',[False,True])
@pytest.mark.parametrize('decode',[False,True])
def test_native_multistage_success_and_history(mode,stream,decode):
    run_python(BLOCK_OLD+SETUP+f'mode={mode!r};stream={stream!r};decode={decode!r}\n'+r'''
async def main():
    calls=[];physical=[]
    with tempfile.TemporaryDirectory() as tmp:
        image=Path(tmp)/'image.png'
        async def forward(self,meta,inputs):
            request=inputs['input_request'];stage=request['_hunyuan_flow']['task']
            calls.append((stage,meta.session_id if hasattr(meta,'session_id') else None,request))
            if stage=='auto_dit':
                assert 'auto_llm' in physical
                assert request['_hunyuan_flow']['cot_tokens']==list(b'caption')+[128044,9]
            try:
                if stage in ['understand','auto_llm']:
                    text='answer' if stage=='understand' else 'caption'
                    tokens=list(text.encode())
                    if stage=='understand':tokens=[128024]+tokens+[128026]
                    if stage=='auto_llm' and mode=='auto_image':tokens += [128044,9]
                    yield {'output_tokens':tokens,'output_text':text}
                else:
                    yield {'latents_summary':'{"size":32}'}
                    yield {'image_b64':str(image)}
                    # Media isn't published until the producer actually completes.
                    await asyncio.sleep(.01);image.write_bytes(b'image')
            finally:physical.append(stage)
        role,server,url=await setup(tmp,forward,decode)
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(url+'/v1/chat/completions',json=payload(mode,stream)) as response:
                    body=await response.text()
                    assert response.status==200,body
                expected=['understand'] if mode=='understand' else ['generate'] if mode=='generate' else ['auto_llm','auto_dit'] if mode=='auto_image' else ['auto_llm']
                assert [c[0] for c in calls]==expected,calls
                assert physical==expected
                if mode in ['auto_image','generate']:
                    assert body.count('data:image/png;base64,aW1hZ2U=')==1,body
                else:assert ('answer' if mode=='understand' else 'caption') in body,body
                if stream:
                    frames=[json.loads(line[6:]) for line in body.splitlines() if line.startswith('data: {')]
                    assert sum(bool(f.get('choices') and f['choices'][0].get('finish_reason')) for f in frames)==1,body
                    assert body.count('[DONE]')==1
                else:assert json.loads(body)['choices'][0]['finish_reason']=='stop',body
                # A graph protocol request shares history with the Chat endpoint.
                async with client.post(url+'/graph',json={'name':'send_request','meta':{'session_id':'s'},'input_params':{'task':'understand','messages':[{'role':'user','content':'next'}]}}) as response:
                    frames=[json.loads(line) for line in (await response.text()).splitlines()]
                    assert frames[-1]['kind']=='finish',frames
                history=calls[-1][2]['messages']
                assert len(history)==3 and history[-1]['content']=='next',history
                if mode in ['auto_image','generate']:assert history[1]['content'][0]['type']=='image_url',history
                else:assert history[1]['content'][0]['text']==('answer' if mode=='understand' else 'caption'),history
                assert role._admission.active_request_count==0
        finally:await server.aclose();await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('stage',['auto_llm','auto_dit','generate','understand'])
@pytest.mark.parametrize('stream',[False,True])
@pytest.mark.parametrize('outcome',['error','timeout','interrupt','disconnect'])
def test_native_multistage_failure_drains_and_does_not_commit(stage,stream,outcome):
    run_python(BLOCK_OLD+SETUP+f'stage={stage!r};stream={stream!r};outcome={outcome!r}\n'+r'''
async def main():
    entered=_CrossEvent();closing=_CrossEvent();physical=_CrossEvent();done=_CrossEvent()
    calls=[];check_history=False
    with tempfile.TemporaryDirectory() as tmp:
        async def forward(self,meta,inputs):
            request=inputs['input_request'];current=request['_hunyuan_flow']['task'];calls.append((current,request))
            if check_history:
                yield {'output_text':'ok','output_tokens':list(b'ok')};return
            if current!=stage:
                assert current=='auto_llm'
                yield {'output_text':'caption','output_tokens':list(b'caption')+[128044]};return
            try:
                if current in ['auto_llm','understand']:
                    yield {'output_text':'partial','output_tokens':list(b'partial')}
                entered.set()
                if outcome=='error':raise RuntimeError('stage failed')
                await asyncio.Future()
            finally:
                closing.set()
                waiter=asyncio.create_task(physical.wait())
                while not waiter.done():
                    try:await asyncio.shield(waiter)
                    except asyncio.CancelledError:pass
                done.set()
        role,server,url=await setup(tmp,forward)
        try:
            async with aiohttp.ClientSession() as client:
                mode='understand' if stage=='understand' else 'generate' if stage=='generate' else 'auto_image'
                body=payload(mode,stream);body['timeout']=.15 if outcome=='timeout' else 10
                if outcome=='disconnect':
                    # Close the actual TCP connection, including for deferred JSON headers.
                    reader,writer=await asyncio.open_connection('127.0.0.1',server.get_actual_port())
                    raw=json.dumps(body).encode();writer.write(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: '+str(len(raw)).encode()+b'\r\n\r\n'+raw);await writer.drain()
                    pending=None
                else:
                    async def call():
                        async with client.post(url+'/v1/chat/completions',json=body) as response:
                            return response.status,await response.text()
                    pending=asyncio.create_task(call())
                await asyncio.wait_for(entered.wait(),5)
                if outcome=='disconnect':writer.close();await writer.wait_closed()
                if outcome=='interrupt':
                    async with client.post(url+'/graph',json={'name':'interrupt_or_abort','meta':{'session_id':'s'}}) as response:
                        assert response.status==200,await response.text()
                await asyncio.wait_for(closing.wait(),5)
                assert not done.is_set()
                if pending:assert not pending.done(),'HTTP completed before physical cleanup'
                assert role._admission.active_request_count>0
                physical.set()
                if pending:
                    status,text=await asyncio.wait_for(pending,5)
                    assert 'error' in text and 'data:image/' not in text,text
                    assert status==(200 if stream else 500),text
                    if stream:
                        frames=[json.loads(line[6:]) for line in text.splitlines() if line.startswith('data: {')]
                        assert not any(f.get('choices') and f['choices'][0].get('finish_reason')=='stop' for f in frames),text
                await asyncio.wait_for(done.wait(),5)
                for _ in range(100):
                    if role._admission.active_request_count==0:break
                    await asyncio.sleep(.01)
                assert role._admission.active_request_count==0
                if stage=='auto_llm':assert 'auto_dit' not in [c[0] for c in calls]
                check_history=True
                async with client.post(url+'/v1/chat/completions',json=payload('understand',False)) as response:
                    assert response.status==200,await response.text()
                    await response.read()
                assert len(calls[-1][1]['messages'])==1,'failed turn was committed to history'
        finally:
            physical.set();await server.aclose();await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('stage',['auto_dit','generate'])
@pytest.mark.parametrize('outcome',['missing','media_error'])
def test_native_image_failure_does_not_emit_success_or_commit(stage,outcome):
    if outcome=='media_error' and os.geteuid()==0:pytest.skip('requires non-root file permission enforcement')
    run_python(BLOCK_OLD+SETUP+f'stage={stage!r};outcome={outcome!r}\n'+r'''
async def main():
    calls=[]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'image.png';path.write_bytes(b'image')
        if outcome=='media_error':path.chmod(0)
        async def forward(self,meta,inputs):
            request=inputs['input_request'];current=request['_hunyuan_flow']['task'];calls.append(request)
            if current=='auto_llm':yield {'output_tokens':[128044],'output_text':''}
            elif current=='understand':yield {'output_tokens':[1],'output_text':'ok'}
            elif outcome=='media_error':yield {'image_b64':str(path)}
            else:yield {'latents_summary':'{"partial":true}'}
        role,server,url=await setup(tmp,forward)
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(url+'/v1/chat/completions',json=payload('generate' if stage=='generate' else 'auto_image',False)) as response:
                    text=await response.text();assert response.status==500 and 'error' in text,text
                    assert 'data:image' not in text
                async with client.post(url+'/v1/chat/completions',json=payload('understand',False)) as response:
                    assert response.status==200,await response.text();await response.read()
                assert len(calls[-1]['messages'])==1
        finally:path.chmod(0o600);await server.aclose();await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('stream',[False,True])
def test_native_reasoning_markers_survive_output_tokenizer(stream):
    run_python(BLOCK_OLD+SETUP+f'stream={stream!r}\n'+r'''
async def main():
    async def forward(self,meta,inputs):
        for token in [256]+list(b'reason')+[257]+list(b'answer'):
            yield {'output_tokens':[token],'output_text':'incorrect backend text'}
    with tempfile.TemporaryDirectory() as tmp:
        role,server,url=await setup(tmp,forward,True)
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(url+'/v1/chat/completions',json=payload('auto_text',stream)) as response:
                    text=await response.text();assert response.status==200,text
                if stream:
                    deltas=[json.loads(line[6:])['choices'][0]['delta'] for line in text.splitlines() if line.startswith('data: {')]
                    assert ''.join(d.get('reasoning_content','') for d in deltas)=='reason',text
                    assert ''.join(d.get('content','') for d in deltas)=='answer',text
                else:
                    message=json.loads(text)['choices'][0]['message']
                    assert message['reasoning_content']=='reason' and message['content']=='answer',text
                assert 'incorrect backend text' not in text
        finally:await server.aclose();await role.stop_async()
asyncio.run(main())
''')


def test_native_validation_rejects_before_graph_activation():
    run_python(BLOCK_OLD+SETUP+r'''
async def main():
    calls=[]
    async def forward(self,meta,inputs):calls.append(inputs);return {}
    with tempfile.TemporaryDirectory() as tmp:
        role,server,url=await setup(tmp,forward)
        try:
            async with aiohttp.ClientSession() as client:
                cases=[('/v1/chat/completions',dict(payload('understand'),model='unknown')),
                    ('/v1/chat/completions',dict(payload('understand'),messages=[])),
                    ('/v1/chat/completions',dict(payload('understand'),tools=[{'type':'function','function':{'name':'weather','parameters':{}}}])),
                    ('/graph',{'input_params':{'task':'invalid'}}),
                    ('/graph',{'input_params':{'messages':[1]}}),
                    ('/graph',{'timeout':'invalid'}),
                    ('/graph',{'input_params':{'task':1}}),
                    ('/graph',{'meta':{'session_id':17}}),
                    ('/graph',{'input_params':{'tools':[{'type':'function'}]}}),
                    ('/graph',{'name':'interrupt_or_abort'})]
                for path,body in cases:
                    async with client.post(url+path,json=body) as response:
                        assert response.status==400,(path,await response.text())
                async with client.post(url+'/v1/chat/completions',data='{bad',headers={'Content-Type':'application/json'}) as response:
                    assert response.status==400,await response.text()
                assert calls==[] and role._admission.active_request_count==0
        finally:await server.aclose();await role.stop_async()
asyncio.run(main())
''')
