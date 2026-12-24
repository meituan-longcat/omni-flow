"""Native origin and callback-consumer ownership, independent of model identity."""
import pytest
from test_python_roles import BLOCK_OLD, run_python

SETUP = '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
from omni_flow.control_flow.sdk.protocol import RequestKey

async def make_role(forward, graph_path='benchmark/control_flow/graph.py', registry=None):
    class Role(RoleImpl):
        constant = forward
    plan = GraphParser(graph_path).compile()
    role = Role('worker', '', _test_mode=True, _compiled_plans={'g': plan},
                memory_manager=NullMemoryManager(), service_registry=registry)
    role.start()
    engine = role._ensure_engine('g')
    role._install_cancel_coordinator(asyncio.get_running_loop())
    return role
'''

REDIS_MAIN = '''
import os, socket, subprocess, tempfile, time
import redis
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
with tempfile.TemporaryDirectory(prefix='native-capability-index-') as directory:
    binary=os.environ.get('REDIS_SERVER_BIN','/opt/omni-flow/redis/usr/bin/redis-server')
    if not os.path.isfile(binary): binary='redis-server'
    process=subprocess.Popen([binary,'--bind','127.0.0.1','--port',str(port),
        '--save','','--appendonly','no','--dir',directory],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    client=redis.Redis(host='127.0.0.1',port=port)
    try:
        deadline=time.monotonic()+5
        while True:
            try:
                if client.ping(): break
            except redis.ConnectionError:
                if time.monotonic()>deadline: raise
                time.sleep(.01)
        asyncio.run(main(port,client))
    finally:
        client.close(); process.terminate(); process.wait(timeout=5)
'''

@pytest.mark.parametrize('consumer', ['handle', 'callback'])
def test_native_origin_runs_and_releases_opaque_payload(consumer):
    run_python(BLOCK_OLD + SETUP + f'consumer={consumer!r}\n' + '''
async def main():
    opaque = object()
    def forward(self, meta, inputs):
        assert inputs['request'] is opaque
        return {'value': opaque}
    role = await make_role(forward)
    frames = []
    try:
        if consumer == 'handle':
            handle = await role.start_graph_call('run', 's', {'request': opaque}, gc_id='g', cancel_pre_call=False)
            frames.extend([frame async for frame in handle])
            await handle.drain()
        else:
            async def received(frame):
                frames.append(frame)
                return True
            await role.graph_call_with_cancel('run', 's', {'request': opaque}, received,
                                               gc_id='g', cancel_pre_call=False)
        assert frames and frames[-1].is_system_finish, frames
        assert any(f.wait_outputs_or.get('value') is opaque for f in frames)
        assert role._admission.active_request_count == 0
        assert role._shutdown.admissions == 0
        assert role._gp_leases.active_count == 0
    finally:
        await role.stop_async()
asyncio.run(main())
''')

@pytest.mark.parametrize('mode', ['false', 'timeout', 'observer', 'exception'])
def test_native_consumer_joins_business_finally_before_resource_drain(mode):
    run_python(BLOCK_OLD + SETUP + f'mode={mode!r}\n' + '''
async def main():
    entered, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    notifications = []
    async def forward(self, meta, inputs):
        yield {'value': 1}
        await asyncio.Future()
    role = await make_role(forward)
    async def result(frame):
        if frame.is_system_finish or not frame.success:
            return True
        entered.set()
        if mode == 'false': return False
        if mode == 'exception': raise ValueError('business-result-failed')
        try:
            await asyncio.Future()
        finally:
            closing.set()
            task=asyncio.create_task(release.wait())
            while not task.done():
                try: await asyncio.shield(task)
                except asyncio.CancelledError: pass
    async def cancelled(): notifications.append('cancelled')
    operation=asyncio.create_task(role.graph_call_with_cancel(
        'run','s',{'request':1},result,gc_id='g',cancel_pre_call=False,
        on_cancel=cancelled,timeout=.05 if mode=='timeout' else None))
    try:
        await asyncio.wait_for(entered.wait(),3)
        if mode == 'observer': operation.cancel()
        if mode in ('observer','timeout'):
            await asyncio.wait_for(closing.wait(),3)
            assert not operation.done(), 'released before callback finally completed'
            assert role._admission.active_request_count == 1
            if mode == 'observer': operation.cancel()
            await asyncio.sleep(.01)
            assert not operation.done()
            release.set()
        try:
            await asyncio.wait_for(asyncio.shield(operation),3)
        except asyncio.CancelledError:
            assert mode == 'observer'
        except ValueError as error:
            assert mode == 'exception' and str(error)=='business-result-failed'
        else:
            assert mode not in ('observer','exception')
        assert notifications == ([] if mode=='exception' else ['cancelled'])
        assert role._admission.active_request_count == 0
    finally:
        release.set()
        if not operation.done(): operation.cancel()
        await role.stop_async()
asyncio.run(main())
''')

@pytest.mark.parametrize('asynchronous', [False, True])
def test_native_consumer_preserves_per_request_callback_context_and_exception_identity(asynchronous):
    run_python(BLOCK_OLD + SETUP + f'asynchronous={asynchronous!r}\n' + '''
import contextvars
async def main():
    marker = contextvars.ContextVar('graph-caller')
    marker.set('outside')
    class BusinessFailure(Exception): pass
    failure = BusinessFailure('custom result failure')
    def forward(self, meta, inputs): return {'value': 1}
    role = await make_role(forward)
    async def one(value):
        marker.set(value)
        count = 0
        def inspect_frame(frame):
            nonlocal count
            assert marker.get() == (value if count == 0 else value + ':inside')
            marker.set(value + ':inside')
            count += 1
            if value == 'failure': raise failure
            return True
        async def inspect_async(frame):
            await asyncio.sleep(0)
            return inspect_frame(frame)
        try:
            await role.graph_call_with_cancel('run',value,{'request':value},
                inspect_async if asynchronous else inspect_frame, cancel_pre_call=False)
        except BusinessFailure as caught:
            assert value == 'failure' and caught is failure
        else:
            assert value != 'failure' and count >= 2
        assert marker.get() == value
    try:
        await asyncio.gather(*(one(value) for value in ('first','second','failure')))
        assert marker.get() == 'outside'
    finally:
        await role.stop_async()
asyncio.run(main())
''')


def test_native_http_route_uses_shared_owner_without_python_orchestration():
    run_python(BLOCK_OLD + SETUP + '''
import aiohttp, json
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    def forward(self, meta, inputs):
        from omni_flow.control_flow.sdk.execution import current_forward_invocation
        assert current_forward_invocation().user_meta['session_hold'] is True
        return {'value': inputs['request']}
    role=await make_role(forward)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    def forbidden(*args, **kwargs): raise AssertionError('unexpected Python HTTP/origin callback')
    route=native().NativeGraphHttpRoute(
        {'run':role._native_origin_plan('run')},
        dict(role='worker',protocol='graph',models=[],input_fields=[],text_output='value',policies={},
             cancel_reasons=['user_interrupt','user_cancel'],interrupt_name='interrupt_or_abort',native_materialize=True),
        forbidden, forbidden, forbidden)
    server.register_route('POST','/run',route)
    server.start()
    try:
        async with aiohttp.ClientSession() as client:
            async def one(index):
                async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json={
                    'name':'run','session_hold':True,'meta':{'session_id':f's-{index}'},'input_params':{'request':str(index)}}) as response:
                    assert response.status==200
                    frames=[json.loads(line) for line in (await response.text()).splitlines()]
                    assert any(frame['kind']=='wait' and frame['data']['value']==str(index) for frame in frames),frames
                    assert frames[-1]['kind']=='finish',frames
            await asyncio.gather(*(one(i) for i in range(16)))
            async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json={
                'name':'interrupt_or_abort','meta':{'session_id':'absent'},'input_params':{}}) as response:
                assert response.status==200
                receipt=await response.json()
                assert receipt['state']=='not_found' and receipt['drain_complete'] is True,receipt
            for field in ('meta','user_meta','input_params','session_hold','release_session'):
                body={'name':'run','meta':{'session_id':'bad'},field:['invalid']}
                async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json=body) as response:
                    assert response.status==400,await response.text()
        assert role._admission.active_request_count==0
        assert role._gp_leases.active_count==0
    finally:
        await server.aclose()
        await role.stop_async()
asyncio.run(main())
''')


def test_openai_http_preserves_graph_session_controls_and_business_metadata():
    run_python(BLOCK_OLD + SETUP + '''
import aiohttp, tempfile
from pathlib import Path
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    seen=[]
    def forward(self, meta, inputs):
        from omni_flow.control_flow.sdk.execution import current_forward_invocation
        seen.append(dict(current_forward_invocation().user_meta))
        return {'value': inputs['input_request']['messages'][0]['content']}
    with tempfile.TemporaryDirectory() as directory:
        graph=Path(directory)/'graph.py'
        graph.write_text("from omni_flow.control_flow.sdk.graph import Placeholder, Role\\n"
            "worker=Role(); entry=Role(); input_request=Placeholder()\\n"
            "value=worker.constant(inputs=[input_request])\\n"
            "entry._graph_call(name='send_request',inputs=[input_request],wait_outputs=[value])\\n")
        role=await make_role(forward, graph)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    def forbidden(*args, **kwargs): raise AssertionError('unexpected Python HTTP/origin callback')
    server.register_route('POST','/chat',native().NativeGraphHttpRoute(
        {'send_request':role._native_origin_plan('send_request')},
        dict(role='worker',protocol='openai_chat',models=[],input_fields=[],text_output='value',policies={},
             cancel_reasons=[],interrupt_name='interrupt',native_materialize=True,
             chat_options=dict(output_text_keys=['value'])),forbidden,forbidden,forbidden))
    server.start()
    try:
        async with aiohttp.ClientSession() as client:
            url=f'http://127.0.0.1:{server.get_actual_port()}/chat'
            for stream in (False,True):
                for controls,expected in [({},None),({'user_meta':{'session_hold':True}},True),
                    ({'user_meta':{'session_hold':False},'session_hold':True},True),
                    ({'user_meta':{'session_hold':True},'session_hold':False,'release_session':True},False)]:
                    body=dict(model='declared',messages=[dict(role='user',content='hello')],stream=stream,
                              session_id=f's-{len(seen)}',**controls)
                    body.setdefault('user_meta',{})['business']='kept'
                    async with client.post(url,json=body) as response:
                        assert response.status==200,await response.text()
                        text=await response.text()
                        assert 'hello' in text,text
                        if stream: assert '[DONE]' in text,text
                    assert seen[-1]['business']=='kept',seen
                    assert seen[-1].get('session_hold') is expected,seen
            assert len(seen)==8
            for key,value in [('user_meta',[]),('session_hold','true'),('release_session',None)]:
                body=dict(model='declared',messages=[],session_id='bad');body[key]=value
                async with client.post(url,json=body) as response:
                    assert response.status==400,await response.text()
            assert len(seen)==8
        assert role._admission.active_request_count==0
        assert role._gp_leases.active_count==0
    finally:
        await server.aclose();await role.stop_async()
asyncio.run(main())
''')


def test_native_http_timeout_releases_graph_under_output_backpressure():
    run_python(BLOCK_OLD + SETUP + '''
import json
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    exited=asyncio.Event()
    produced=[]
    async def forward(self, meta, inputs):
        try:
            for i in range(1000):
                produced.append(i)
                yield {'value':'x'*(128*1024)}
        finally: exited.set()
    role=await make_role(forward)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    def forbidden(*args): raise AssertionError('Python fallback')
    server.register_route('POST','/run',native().NativeGraphHttpRoute(
        {'run':role._native_origin_plan('run')},
        dict(role='worker',protocol='graph',models=[],input_fields=[],text_output='none',policies={},
             cancel_reasons=[],interrupt_name='interrupt',native_materialize=True),forbidden,forbidden,forbidden))
    server.start()
    reader,writer=await asyncio.open_connection('127.0.0.1',server.get_actual_port(),limit=1024)
    body=json.dumps({'name':'run','meta':{'session_id':'slow-reader'},'input_params':{'request':1},'timeout':0.05}).encode()
    writer.write(b'POST /run HTTP/1.1\\r\\nHost: localhost\\r\\nContent-Type: application/json\\r\\nContent-Length: '+str(len(body)).encode()+b'\\r\\n\\r\\n'+body)
    await writer.drain()
    try:
        await asyncio.wait_for(exited.wait(),5)
        assert 0 < len(produced) < 1000, len(produced)
        async def drained():
            while role._admission.active_request_count: await asyncio.sleep(.005)
        await asyncio.wait_for(drained(),5)
    finally:
        writer.close()
        await writer.wait_closed()
        await server.aclose()
        await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize("prepare_mode", ["sync", "async", "async_callable"])
def test_prepared_chat_converters_keep_native_http_owner_and_pcm_wire(prepare_mode):
    run_python(BLOCK_OLD + SETUP + f"\nprepare_mode={prepare_mode!r}\n" + """
import aiohttp, json, base64, threading, struct, tempfile
from pathlib import Path
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    def forward(self, meta, inputs):
        if inputs['request']=='fail': raise RuntimeError('business failed')
        return {'value': inputs['request'], 'samples': [0.0, 0.25, -0.25]}
    with tempfile.TemporaryDirectory() as directory:
        graph = Path(directory) / 'graph.py'
        graph.write_text("from omni_flow.control_flow.sdk.graph import Placeholder, Role\\n"
            "worker=Role(); entry=Role(); request=Placeholder()\\n"
            "value,samples=worker.constant(inputs=[request])\\n"
            "entry._graph_call(name='run',inputs=[request],wait_outputs=[value,samples])\\n")
        role=await make_role(forward, graph)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    owner=threading.get_ident(); calls=[]
    def forbidden(*args,**kwargs): raise AssertionError('Python HTTP fallback')
    def prepare(body):
        assert (threading.get_ident()==owner)==(prepare_mode!='sync')
        if body.get('invalid'): raise ValueError('invalid business input')
        calls.append(body['stream'])
        return dict(name='run',meta={'session_id':str(body['stream'])},input_params={'request':'fail' if body.get('fail') else 'hello'},
                    _openai=dict(model='declared',request_id='same-id',stream=body['stream']))
    if prepare_mode!='sync':
        convert=prepare
        async def asynchronous(body):
            await asyncio.sleep(.001)
            return convert(body)
        class AsyncConverter:
            async def __call__(self,body): return await asynchronous(body)
        prepare=asynchronous if prepare_mode=='async' else AsyncConverter()
    server._dispatch=forbidden
    server.register_route('POST','/chat',native().NativeGraphHttpRoute(
        {'run':role._native_origin_plan('run')},
        dict(role='worker',protocol='prepared_chat',models=[],input_fields=[],text_output='value',policies={},
             cancel_reasons=[],interrupt_name='interrupt',native_materialize=True,
             chat_options=dict(output_text_keys=['value'],audio_field='audio',media_fields=[],extension_fields=[],
                 pcm_output=dict(input='samples',output='audio',sample_rate_field='rate',default_sample_rate=24000))),
        forbidden,forbidden,forbidden,prepare))
    server.start()
    try:
        async with aiohttp.ClientSession() as client:
            for stream in (False,True):
                async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/chat',json={'stream':stream,'messages':[{'role':'user','content':'hello'}]}) as response:
                    assert response.status==200
                    if stream:
                        text=await response.text();assert text.endswith('data: [DONE]\\n\\n')
                        frames=[json.loads(line[6:]) for line in text.splitlines() if line.startswith('data: {')]
                        parts=[f['choices'][0]['delta']['audio'] for f in frames if 'audio' in f['choices'][0]['delta']]
                        assert len(parts)==1 and base64.b64decode(parts[0]['data'])==struct.pack('<hhh',0,8191,-8191),frames
                        assert frames[-1]['choices'][0]['finish_reason']=='stop'
                    else:
                        body=await response.json();message=body['choices'][0]['message']
                        assert body['id']=='same-id' and message['content']=='hello',body
                        assert base64.b64decode(message['audio']['data'])[44:]==struct.pack('<hhh',0,8191,-8191),body
            async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/chat',json={'invalid':True}) as response:
                assert response.status==400
            async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/chat',json={'stream':False,'fail':True}) as response:
                assert response.status==500
                assert 'business failed' in (await response.json())['error']['message']
        assert calls==[False,True,False],calls
    finally:
        await server.aclose();await role.stop_async()
asyncio.run(main())
""")



def test_async_http_prepare_disconnect_waits_for_physical_finally():
    run_python(BLOCK_OLD + SETUP + r"""
import json
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    def forbidden(*args,**kwargs): raise AssertionError('graph or HTTP fallback ran')
    role=await make_role(forbidden)
    entered,cancelled,release,drained=[asyncio.Event() for _ in range(4)]
    async def prepare(body):
        entered.set()
        try: await asyncio.Future()
        finally:
            cancelled.set()
            await release.wait()
            drained.set()
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    server.register_route('POST','/chat',native().NativeGraphHttpRoute(
        {'run':role._native_origin_plan('run')},
        dict(role='worker',protocol='prepared_chat',models=[],input_fields=[],text_output='value',policies={},
             cancel_reasons=[],interrupt_name='interrupt',native_materialize=True), forbidden,forbidden,forbidden,prepare))
    server.start()
    try:
        reader,writer=await asyncio.open_connection('127.0.0.1',server.get_actual_port())
        writer.write(b'POST /chat HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}')
        await writer.drain()
        await asyncio.wait_for(entered.wait(),2)
        writer.close();await writer.wait_closed()
        await asyncio.wait_for(cancelled.wait(),2)
        stopping=asyncio.create_task(server.aclose())
        await asyncio.sleep(.02)
        assert not stopping.done() and not drained.is_set()
        release.set()
        await asyncio.wait_for(stopping,3)
        assert drained.is_set()
    finally:
        release.set()
        await server.aclose();await role.stop_async()
asyncio.run(main())
""")


@pytest.mark.parametrize('binding', ['missing', 'sync', 'async'])
def test_http_rejects_invalid_materializer_before_request_side_effects(binding):
    run_python(BLOCK_OLD + SETUP + f'binding={binding!r}\n' + '''
async def main():
    calls = []
    def forward(self, meta, inputs):
        calls.append('forward')
        return {'value': 'hello'}
    def materialize(fields):
        calls.append('materialize')
        return fields
    async def async_materialize(fields):
        return materialize(fields)
    role = await make_role(forward)
    try:
        try:
            native().NativeGraphHttpRoute(
                {'run': role._native_origin_plan('run')},
                dict(role='worker', protocol='graph', models=[], input_fields=[], text_output='value',
                     policies={}, cancel_reasons=[], interrupt_name='interrupt', materialize_plain=True),
                {'missing': None, 'sync': materialize, 'async': async_materialize}[binding])
        except TypeError as error:
            expected = ('HTTP output materializer is not bound' if binding == 'missing'
                        else 'HTTP materialization requires a native Rust Transform')
            assert expected in str(error), error
        else:
            raise AssertionError('unsupported output binding was published')
        assert not calls
        assert role._admission.active_request_count == 0
        assert role._shutdown.admissions == 0
    finally:
        await role.stop_async()
asyncio.run(main())
''')


@pytest.mark.parametrize('method', ['begin_request', 'begin_request_async'])
def test_origin_rejects_python_request_preparation_at_binding(method):
    # Physical initialization cancellation/failure is exercised at its native
    # Future owner by origin_joins_native_context_initialization_on_cancel_and_failure.
    run_python(BLOCK_OLD + SETUP + f'method={method!r}\n' + '''
calls = []
def sync_prepare(self, *args): calls.append(True)
async def async_prepare(self, *args): calls.append(True)
Memory = type('Memory', (NullMemoryManager,), {
    method: async_prepare if method.endswith('_async') else sync_prepare})
try:
    Memory()
except TypeError as error:
    assert method in str(error) and 'requires a native resource service' in str(error), error
else:
    raise AssertionError('Python MM preparation accepted as a native request service')
assert not calls
''')


def test_native_http_pcm_conversion_never_calls_python_materializer():
    run_python(BLOCK_OLD + SETUP + '''
import aiohttp, json
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    def forward(self, meta, inputs):
        return {'value': [0.0, 0.25, -0.25]}
    role=await make_role(forward)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    def forbidden(*args, **kwargs): raise AssertionError('unexpected Python HTTP/origin callback')
    route=native().NativeGraphHttpRoute(
        {'run':role._native_origin_plan('run')},
        dict(role='worker',protocol='graph',models=[],input_fields=[],text_output='value',policies={},
             cancel_reasons=['user_interrupt','user_cancel'],interrupt_name='interrupt_or_abort',native_materialize=True,chat_options={'pcm_output': {'input':'value','output':'audio','sample_rate_field':'rate','default_sample_rate':24000}}),
        forbidden, forbidden, forbidden)
    server.register_route('POST','/run',route)
    server.start()
    try:
        async with aiohttp.ClientSession() as client:
            async def one(index):
                async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json={
                    'name':'run','meta':{'session_id':f's-{index}'},'input_params':{'request':str(index)}}) as response:
                    assert response.status==200
                    frames=[json.loads(line) for line in (await response.text()).splitlines()]
                    assert any(frame['kind']=='wait' and 'audio' in frame['data'] for frame in frames),frames
                    assert frames[-1]['kind']=='finish',frames
                    import base64, struct
                    audio=next(f['data']['audio'] for f in frames if f['kind']=='wait')
                    assert base64.b64decode(audio['data']) == struct.pack('<hhh',0,8191,-8191)
            await asyncio.gather(*(one(i) for i in range(16)))
            for field in ('meta','user_meta','input_params'):
                body={'name':'run','meta':{'session_id':'bad'},field:['invalid']}
                async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json=body) as response:
                    assert response.status==400,await response.text()
        assert role._admission.active_request_count==0
        assert role._gp_leases.active_count==0
    finally:
        await server.aclose()
        await role.stop_async()
asyncio.run(main())
''')


def test_native_http_playback_maps_shared_positions_without_python_callbacks():
    run_python(BLOCK_OLD + SETUP + """
import aiohttp, json
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    def forward(self, meta, inputs):
        request=inputs['request']
        if 'resume' in request:
            assert request['resume']==17 and request['audio_resume']==29
        return {'value':{'text_position':17,'audio_position':29}}
    role=await make_role(forward)
    schema=dict(graph='run',input='request',position='playback_step',acknowledgement='played_step',
                metadata='value',sequence='sequence',audio_fields=['value'],
                tracks={'text_position':'resume','audio_position':'audio_resume'})
    playback=native().EntryPlayback(schema)
    def forbidden(*args,**kwargs): raise AssertionError('unexpected Python HTTP callback')
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    server._dispatch=forbidden
    server.register_route('POST','/run',native().NativeGraphHttpRoute(
        {'run':role._native_origin_plan('run')},
        dict(role='worker',protocol='graph',models=[],input_fields=[],text_output='text',policies={},
             cancel_reasons=[],interrupt_name='interrupt',native_materialize=True),
        forbidden,forbidden,forbidden,playback=playback))
    server.start()
    try:
        async with aiohttp.ClientSession() as client:
            for request in ({},{'played_step':0}):
                async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json={
                    'name':'run','meta':{'session_id':'s'},'input_params':{'request':request}}) as response:
                    assert response.status==200
                    frames=[json.loads(line) for line in (await response.text()).splitlines()]
                    wait=next(row['data'] for row in frames if row['kind']=='wait')
                    assert wait['text_position']==17 and wait['audio_position']==29
            async with client.post(f'http://127.0.0.1:{server.get_actual_port()}/run',json={
                'name':'run','meta':{'session_id':'s'},'input_params':{'request':{'played_step':99}}}) as response:
                assert response.status==400
    finally:
        await server.aclose(); await role.stop_async()
asyncio.run(main())
""")


@pytest.mark.parametrize('first_failure', ['missing', 'protocol'])
def test_native_origin_capability_inventory_failure_is_retryable(first_failure):
    run_python(BLOCK_OLD + SETUP + f'first_failure={first_failure!r}\n' + '''
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import PROTOCOL_VERSION

async def main(redis_port, client):
    calls = {'probe': 0, 'forward': 0}
    healthy = False
    def dispatch(path, request):
        assert path == '/_role_status_'
        calls['probe'] += 1
        return {'capabilities': [PROTOCOL_VERSION] if healthy else []}
    server = native().NativeRpcServer(['tcp://127.0.0.1:*'], 2, 16, dispatch)
    port = int(server.endpoints[0].rsplit(':', 1)[1])
    def forward(self, meta, inputs):
        calls['forward'] += 1
        return {'value': inputs['request']}
    # Use the graph's declared participant set, not a test-specific role list.
    compiled = GraphParser('benchmark/control_flow/graph.py').compile()
    participants = {node.split('.')[0] for node in compiled.nodes}
    registries = [native().NativeServiceRegistry.connect(name, '127.0.0.1', port, 1,
        redis_port=redis_port, query_interval=-1, boot_id='retry-test-boot')
        for name in sorted(participants)]
    role = await make_role(forward, registry=registries[0])
    role.http_server = SimpleNamespace(worker_loop=asyncio.get_running_loop())
    if first_failure == 'protocol':
        for registry in registries: registry.heartbeat()
    try:
        try:
            await role.start_graph_call('run','failed',{'request':1},gc_id='bad',cancel_pre_call=False)
        except Exception as error:
            assert ('missing role' if first_failure == 'missing' else 'cannot mix') in str(error), str(error)
        else:
            raise AssertionError('unverified inventory admitted a graph')
        assert calls['forward'] == 0
        assert role._admission.active_request_count == 0
        assert role._gp_leases.active_count == 0
        healthy = True
        for registry in registries: registry.heartbeat()
        async def run(index):
            handle = await role.start_graph_call('run',f'valid-{index}',{'request':index},
                gc_id=f'g-{index}',cancel_pre_call=False)
            frames = [frame async for frame in handle]
            await handle.drain()
            assert frames[-1].is_system_finish
            assert not registries[0].get_cancel_graph_calls(f'valid-{index}', f'g-{index}')
        await asyncio.gather(*(run(index) for index in range(4)))
        assert calls['forward'] == 4
        assert calls['probe'] == len(participants) + (1 if first_failure == 'protocol' else 0), calls
        await run(4)
        assert calls['probe'] == len(participants) + (1 if first_failure == 'protocol' else 0), calls
        assert role._admission.active_request_count == 0
        assert role._shutdown.admissions == 0
        assert role._gp_leases.active_count == 0
    finally:
        role.http_server = None
        await role.stop_async()
        for registry in registries: registry.stop()
        server.close()
''' + REDIS_MAIN)


@pytest.mark.parametrize('query_interval', [-1.0, 0.1])
def test_native_origin_cold_capability_discovery_never_scans_redis(query_interval):
    run_python(BLOCK_OLD + SETUP + f'query_interval={query_interval!r}\n' + '''
import os, socket, subprocess, tempfile, time
import redis
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import PROTOCOL_VERSION

async def main(port, client):
    probes = []
    def dispatch(path, request):
        assert path == '/_role_status_'
        probes.append(path)
        return {'capabilities': [PROTOCOL_VERSION]}
    server = native().NativeRpcServer(['tcp://127.0.0.1:*'], 2, 16, dispatch)
    rpc_port = int(server.endpoints[0].rsplit(':', 1)[1])
    role = await make_role(lambda self, meta, inputs: {'value': inputs['request']})
    original_registry = role.server_register
    participants = {node.split('.')[0] for plan in role.plans.values() for node in plan.nodes}
    registries = []
    try:
        for participant in sorted(participants):
            registry = native().NativeServiceRegistry.connect(participant,'127.0.0.1',rpc_port,1,
                redis_port=port,query_interval=query_interval,boot_id='owned-test-boot')
            # Publish registration without starting a background global scan.
            registry.heartbeat()
            registries.append(registry)
        role.server_register = registries[0]
        role.http_server = SimpleNamespace(worker_loop=asyncio.get_running_loop())
        role._origin_plans.clear()
        # Fail the old all-inventory implementation directly, independent of
        # Redis key count or latency. Other ordinary registry commands remain.
        client.execute_command('ACL','SETUSER','default','-scan')
        async def run(index):
            handle = await role.start_graph_call('run',f'cold-{index}',{'request':index},
                gc_id=f'g-{index}',cancel_pre_call=False)
            frames = [frame async for frame in handle]
            await handle.drain()
            assert frames[-1].is_system_finish
        await asyncio.gather(*(run(index) for index in range(4)))
        assert len(probes) == len(participants), probes
        await run(4)
        assert len(probes) == len(participants), probes
        assert role._admission.active_request_count == 0
        assert role._gp_leases.active_count == 0
    finally:
        role.http_server = None
        role.server_register = original_registry
        await role.stop_async()
        for registry in registries: registry.stop()
        server.close()
''' + REDIS_MAIN)


@pytest.mark.parametrize('allowed', [False, True])
def test_native_origin_rejects_python_capability_checker_before_admission(allowed):
    run_python(BLOCK_OLD + SETUP + f'allowed={allowed!r}\n' + '''
async def main():
    checks, forwards = [], []
    async def checker(capabilities):
        checks.append(capabilities)
        return allowed
    def forward(self, meta, inputs):
        forwards.append(True)
        return {'value': inputs['request']}
    role = await make_role(forward)
    role._capability_checker = checker
    role._origin_plans.clear()
    try:
        for index in range(2):
            try:
                await role.start_graph_call('run','denied',{'request':0},gc_id=f'bad-{index}',cancel_pre_call=False)
            except TypeError as error:
                assert 'Python capability checker is unsupported' in str(error), error
            else:
                raise AssertionError('retired Python checker admitted a graph')
        assert not checks and not forwards
        assert role._admission.active_request_count == 0
        assert role._shutdown.admissions == 0
        assert role._gp_leases.active_count == 0
        # Removing an invalid startup binding allows normal native execution.
        role._capability_checker = None
        handle = await role.start_graph_call('run','valid',{'request':1},gc_id='good',cancel_pre_call=False)
        frames = [frame async for frame in handle]
        await handle.drain()
        assert frames[-1].is_system_finish and forwards == [True]
    finally:
        await role.stop_async()
asyncio.run(main())
''')


def test_local_object_cancel_retains_borrow_until_forward_physical_completion():
    run_python(BLOCK_OLD + SETUP + '''
import gc, weakref
async def main():
    class Payload:
        pass
    payload = Payload()
    reference = weakref.ref(payload)
    entered, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def forward(self, meta, inputs):
        borrowed = inputs['request']
        entered.set()
        try:
            yield {'value': 1}
            await asyncio.Future()
        finally:
            closing.set()
            await release.wait()
            assert reference() is borrowed
    role = await make_role(forward)
    async def consume(frame):
        return True
    operation = asyncio.create_task(role.graph_call_with_cancel(
        'run', 'owned', {'request': payload}, consume, gc_id='cancel', cancel_pre_call=False))
    del payload
    try:
        await asyncio.wait_for(entered.wait(), 3)
        operation.cancel()
        await asyncio.wait_for(closing.wait(), 3)
        gc.collect()
        assert reference() is not None and not operation.done()
        assert role._admission.active_request_count == 1
        release.set()
        try:
            await asyncio.wait_for(operation, 3)
        except asyncio.CancelledError:
            pass
        del operation
        assert role._admission.active_request_count == 0
    finally:
        release.set()
        await role.stop_async()
    gc.collect()
    assert reference() is None
asyncio.run(main())
''')
