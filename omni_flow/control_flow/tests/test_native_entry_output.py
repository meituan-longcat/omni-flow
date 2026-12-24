"""Real graph token-only output -> native decoder -> OpenAI tool-call framing."""
import os
import pytest
from test_native_graph_origin import SETUP
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("bound", [False, True])
def test_native_token_only_tools_and_concurrent_response_isolation(stream, bound):
    run_python(BLOCK_OLD + SETUP + f"\nstream={stream!r};bound={bound!r}\n" + r'''
import aiohttp, json, tempfile
from pathlib import Path
from tokenizers import Tokenizer, models, decoders
from omni_flow.compute_flow.entry.http_adapter import HttpServer

async def main():
    text='[{"name":"weather","parameters":{"city":"北京","nested":[1,{}]}}]'
    raw=text.encode()
    tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True))
    tokenizer.decoder=decoders.ByteFallback()
    with tempfile.TemporaryDirectory() as tmp:
        graph=Path(tmp)/'graph.py'
        graph.write_text("from omni_flow.control_flow.sdk.graph import Placeholder, Role\nworker=Role()\nentry=Role()\ninput_request=Placeholder()\noutput_tokens=worker.constant(inputs=[input_request])\nentry._graph_call(name='run',inputs=[input_request],wait_outputs=[output_tokens])\n")
        async def forward(self,meta,inputs):
            assert inputs['input_request']['sampling_params']['json_schema']
            for token in raw:
                yield {'output_tokens':[token]}
                await asyncio.sleep(0)
        role=await make_role(forward,str(graph))
        plan=role._native_origin_plan('run')
        if bound: plan.configure_result(dict(decode_text=True,codecs=[dict(tokenizer_json=tokenizer.to_str())]))
        server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
        def forbidden(*args): raise AssertionError('Python output fallback')
        server.register_route('POST','/chat',native().NativeGraphHttpRoute(
            {'run':role._native_origin_plan('run')},
            dict(role='worker',protocol='openai_chat',models=[],input_fields=[],text_output='output_text',policies={},
                 cancel_reasons=[],interrupt_name='interrupt',native_materialize=True,
                 graph_chat_options={'run':{'preformatted':bound}},
                 output_codecs={} if bound else {'run':dict(tokenizer_json=tokenizer.to_str())}),forbidden,forbidden,forbidden))
        server.start()
        body=dict(model='declared',graph_name='run',messages=[dict(role='user',content='weather')],tool_choice='required',
            tools=[dict(type='function',function=dict(name='weather',parameters={'type':'object'}))],stream=stream)
        async def request(session):
            async with session.post(f'http://127.0.0.1:{server.get_actual_port()}/chat',json=body) as response:
                assert response.status==200,await response.text()
                if stream:
                    lines=(await response.text()).splitlines()
                    assert lines[-2]=='data: [DONE]',lines[-3:]
                    frames=[json.loads(line[6:]) for line in lines if line.startswith('data: {')]
                    assert not any('error' in frame for frame in frames),frames
                    calls=[call for frame in frames for call in frame['choices'][0]['delta'].get('tool_calls',[])]
                    assert [call['function']['name'] for call in calls if 'name' in call['function']]==['weather']
                    arguments=''.join(call['function'].get('arguments','') for call in calls)
                    assert len([call for call in calls if call['function'].get('arguments')])>1
                    assert frames[-1]['choices'][0]['finish_reason']=='tool_calls'
                    assert frames[-1]['usage']['completion_tokens']==len(raw)
                else:
                    result=await response.json()
                    assert result['choices'][0]['finish_reason']=='tool_calls',result
                    assert result['choices'][0]['message']['content'] is None
                    calls=result['choices'][0]['message']['tool_calls']
                    arguments=calls[0]['function']['arguments']
                    assert result['usage']['completion_tokens']==len(raw)
                assert json.loads(arguments)=={'city':'北京','nested':[1,{}]}
                return next(call['id'] for call in calls if 'id' in call)
        try:
            async with aiohttp.ClientSession() as session:
                ids=await asyncio.gather(*(request(session) for _ in range(2)))
                assert len(set(ids))==2
                bad={**body,'tool_choice':'auto'}
                async with session.post(f'http://127.0.0.1:{server.get_actual_port()}/chat',json=bad) as response:
                    assert response.status==400
                    assert 'tool_protocol' in await response.text()
            assert role._admission.active_request_count==0
        finally:
            await server.aclose();await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('stream', [False, True])
def test_truncated_output_reports_error_and_cancellation_drains(stream):
    run_python(BLOCK_OLD + SETUP + f'\nstream={stream!r}\n' + r'''
import aiohttp, json
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    drained=asyncio.Event()
    async def forward(self,meta,inputs):
        try:
            yield {'value':'<tool_call>\n{"name":"weather","arguments":{'}
            if inputs['request']=='cancel':
                await asyncio.sleep(30)
        finally: drained.set()
    role=await make_role(forward)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    def forbidden(*args): raise AssertionError('Python fallback')
    async def prepare(body):
        return dict(name='run',meta={'session_id':body.get('mode','truncated')},input_params={'request':body.get('mode','truncated')},
                    _openai=dict(model='declared',stream=body['stream']))
    server.register_route('POST','/chat',native().NativeGraphHttpRoute({'run':role._native_origin_plan('run')},
        dict(role='worker',protocol='prepared_chat',models=[],input_fields=[],text_output='value',policies={},cancel_reasons=[],interrupt_name='interrupt',
             native_materialize=True,chat_options=dict(output_text_keys=['value'],tool_protocol=dict(kind='tagged_json',start='<tool_call>\n',end='\n</tool_call>'))),
        forbidden,forbidden,forbidden,prepare))
    server.start()
    body=dict(model='declared',messages=[],stream=stream,tools=[dict(type='function',function=dict(name='weather',parameters={'type':'object'}))])
    try:
        async with aiohttp.ClientSession() as session:
            url=f'http://127.0.0.1:{server.get_actual_port()}/chat'
            async with session.post(url,json=body) as response:
                if stream:
                    frames=[json.loads(line[6:]) for line in (await response.text()).splitlines() if line.startswith('data: {')]
                    assert any('error' in frame for frame in frames),frames
                    assert frames[-1]['choices'][0]['finish_reason']=='error'
                else:
                    assert response.status==500,await response.text()
                    assert 'error' in await response.json()
            drained.clear()
            response=await session.post(url,json={**body,'mode':'cancel','stream':True})
            await response.content.readuntil(b'\n\n')
            response.close()
            await asyncio.wait_for(drained.wait(),5)
            async def wait_drained():
                while role._admission.active_request_count: await asyncio.sleep(.005)
            await asyncio.wait_for(wait_drained(),5)
    finally:
        await server.aclose();await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('selected', [False, True])
@pytest.mark.parametrize('failure', [False, True])
def test_business_finish_does_not_hide_delayed_system_result(selected, failure):
    run_python(BLOCK_OLD + SETUP + f'\nselected={selected!r};failure={failure!r}\n' + r'''
import aiohttp, json, tempfile
from pathlib import Path
from omni_flow.compute_flow.entry.http_adapter import HttpServer
from omni_flow.compute_flow.entry.stream_protocol import validate_frames, StreamProtocolError
async def main():
    release, waiting = asyncio.Event(), asyncio.Event()
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Placeholder,Role\nworker=Role()\nentry=Role()\nrequest=Placeholder()\nvalue,__system_finish__=worker.constant(inputs=[request])\nentry._graph_call(name='run',inputs=[request],wait_outputs=[value],finish_flags=[__system_finish__])\n")
        async def forward(self,meta,inputs):
            yield {'value':'prefix'}
            # This is a business dependency with a reserved-looking name, not
            # the engine's typed physical terminal envelope.
            yield {'__system_finish__':[]}
            waiting.set()
            await release.wait()
            if failure: raise RuntimeError('late physical forward failure')
        role=await make_role(forward,str(path))
        server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
        def forbidden(*args):raise AssertionError('Python HTTP fallback')
        policies={'run':dict(retain_keys=['value'],required_keys=['value'])} if selected else {}
        server.register_route('POST','/run',native().NativeGraphHttpRoute({'run':role._native_origin_plan('run')},
            dict(role='worker',protocol='graph',models=[],input_fields=[],text_output='value',policies=policies,
                 cancel_reasons=[],interrupt_name='interrupt',native_materialize=True),forbidden,forbidden,forbidden))
        server.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json=dict(
                    name='run',meta={'session_id':'two-stage'},input_params={'request':1})) as response:
                    frames=[]
                    async def business():
                        while True:
                            line=await response.content.readline()
                            assert line,frames
                            frame=json.loads(line);frames.append(frame)
                            if frame['kind']=='finish':return frame
                    frame=await asyncio.wait_for(business(),5)
                    assert '__system_finish__' not in frame['data'],frames
                    await asyncio.wait_for(waiting.wait(),5)
                    assert role._admission.active_request_count==1
                    release.set()
                    frames.extend(json.loads(line) for line in (await response.text()).splitlines())
            if failure:
                assert frames[-1]['kind']=='error',frames
                assert 'late physical forward failure' in frames[-1]['data'],frames
                try:validate_frames(frames)
                except StreamProtocolError:pass
                else:raise AssertionError('late graph failure was accepted')
            else:
                validate_frames(frames)
                assert frames[-1]['data']['__system_finish__']==[],frames
                assert sum(frame['kind']=='finish' for frame in frames)==2,frames
                if selected:assert frames[-1]['data']=={'value':'prefix','__system_finish__':[]},frames
            assert role._admission.active_request_count==0
            assert role._gp_leases.active_count==0
        finally:
            release.set();await server.aclose();await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.skipif(not os.environ.get('OMNI_FLOW_V2_NATIVE_PYTHONPATH'), reason='requires real native MM resource binding')
@pytest.mark.parametrize('outcome', ['success', 'failure', 'cancel'])
@pytest.mark.parametrize('hook', ['_finalize_request_resources', '_before_terminal_resources'])
def test_native_http_system_marker_waits_for_original_owner_drain(outcome, hook):
    run_python(BLOCK_OLD + SETUP + f'\noutcome={outcome!r}; hook={hook!r}\n' + r'''
import aiohttp, json, os, sys
from pathlib import Path
from omni_flow.compute_flow.entry.http_adapter import HttpServer
from omni_flow.compute_flow.entry.stream_protocol import validate_frames
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
async def main(memory):
    draining, release = asyncio.Event(), asyncio.Event()
    class Role(RoleImpl):
        async def constant(self,meta,inputs):return {'value':'actual output'}
    async def cleanup(self,request,origin):
        draining.set()
        await release.wait()
        await getattr(super(Role,self),hook)(request,origin)
        if outcome=='failure':raise RuntimeError('original owner physical drain failed')
    setattr(Role,hook,cleanup)
    plan=GraphParser('benchmark/control_flow/graph.py').compile()
    role=Role('worker','',_test_mode=True,_compiled_plans={'g':plan},memory_manager=memory)
    role.start();role._ensure_engine('g');role._install_cancel_coordinator(asyncio.get_running_loop())
    loop=asyncio.get_running_loop()
    def forbidden(*args):raise AssertionError('unexpected HTTP fallback')
    server=HttpServer('127.0.0.1',0,loop=loop)
    server.register_route('POST','/run',native().NativeGraphHttpRoute({'run':role._native_origin_plan('run')},
        dict(role='worker',protocol='graph',models=[],input_fields=[],text_output='value',policies={},
             cancel_reasons=[],interrupt_name='interrupt',native_materialize=True),forbidden,forbidden,forbidden))
    server.start()
    try:
        async with aiohttp.ClientSession() as session:
            response=await session.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json=dict(
                name='run',meta={'session_id':'owner-drain'},input_params={'request':1}))
            assert response.status==200,await response.text()
            reading=asyncio.create_task(response.text())
            await asyncio.wait_for(draining.wait(),5)
            await asyncio.sleep(.02)
            assert not reading.done(),'success EOF preceded original owner drain'
            if outcome=='cancel':response.close()
            release.set()
            if outcome=='cancel':
                await asyncio.gather(reading,return_exceptions=True)
            else:
                frames=[json.loads(line) for line in (await asyncio.wait_for(reading,5)).splitlines()]
                if outcome=='success':validate_frames(frames)
                else:
                    assert frames[-1]['kind']=='error',frames
                    assert 'original owner physical drain failed' in frames[-1]['data'],frames
                    assert not any('__system_finish__' in frame.get('data',{}) for frame in frames
                                   if isinstance(frame.get('data'),dict)),frames
        async def drained():
            while role._admission.active_request_count:await asyncio.sleep(.005)
        if outcome!='failure':await asyncio.wait_for(drained(),5)
    finally:
        release.set();await server.aclose()
        try:await role.stop_async()
        except RuntimeError as error:
            if outcome!='failure':raise
            assert 'role shutdown still owns requests' in str(error),error
            assert role._admission.active_request_count>0, 'Unknown owner was retired'
        else:
            assert outcome!='failure', 'Unknown owner was acknowledged by shutdown'
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')
