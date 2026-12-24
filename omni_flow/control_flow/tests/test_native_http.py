"""Real sockets: native framing and cancellation with Python business adapters."""
from test_python_roles import run_python

BOOT = '''
import asyncio, json
import aiohttp
from omni_flow.compute_flow.entry.http_adapter import HttpServer, web
'''


def test_http_keepalive_streaming_multipart_and_limits():
    run_python(BOOT + '''
async def main():
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop(),client_max_size=4096)
    async def echo(request):
        return web.json_response(await request.json())
    async def stream(request):
        response=web.StreamResponse(headers={'Content-Type':'text/event-stream'})
        await response.prepare(request)
        for i in range(3):
            await response.write(('data: '+str(i)+'\\n\\n').encode())
        return response
    async def multipart(request):
        reader=await request.multipart()
        fields={}
        async for part in reader:
            fields[part.name]=await part.text()
        return web.json_response(fields)
    server.register_route('POST','/echo',echo)
    server.register_route('POST','/multipart',multipart)
    server.register_route('GET','/stream',stream)
    server.start()
    base=f'http://127.0.0.1:{server.get_actual_port()}'
    connections=[]
    trace=aiohttp.TraceConfig()
    async def connected(*args): connections.append(1)
    trace.on_connection_create_end.append(connected)
    try:
        async with aiohttp.ClientSession(trace_configs=[trace]) as client:
            for i in range(3):
                async with client.post(base+'/echo',json={'i':i,'text':'测试'}) as response:
                    assert await response.json()=={'i':i,'text':'测试'}
            assert len(connections)==1,connections
            async def one(i):
                async with client.post(base+'/echo',json={'i':i}) as response:
                    assert await response.json()=={'i':i}
            await asyncio.gather(*(one(i) for i in range(32)))
            async with client.get(base+'/stream') as response:
                assert await response.text()=='data: 0\\n\\ndata: 1\\n\\ndata: 2\\n\\n'
            form=aiohttp.FormData()
            form.add_field('model','test')
            form.add_field('file',b'audio',filename='test.wav',content_type='audio/wav')
            async with client.post(base+'/multipart',data=form) as response:
                assert await response.json()=={'model':'test','file':'audio'}
            async with client.post(base+'/echo',data=b'x'*4097) as response: assert response.status==413
            async def oversized():
                yield b'x'*2048
                yield b'x'*2049
            async with client.post(base+'/echo',data=oversized()) as response: assert response.status==413
            async with client.get(base+'/absent') as response: assert response.status==404
            async with client.get(base+'/echo') as response: assert response.status==405
            async with client.head(base+'/health') as response:
                assert response.status==200 and await response.read()==b''
    finally: await server.aclose()
asyncio.run(main())
''')


def test_disconnect_before_headers_and_during_stream_drains_owned_handlers():
    run_python(BOOT + '''
async def main():
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    entered=asyncio.Queue();cancelled=asyncio.Queue();released=asyncio.Queue()
    release=asyncio.Event()
    async def blocked(request):
        if request.path=='/stream':
            response=web.StreamResponse()
            await response.prepare(request)
            await response.write(b'first')
        await entered.put(request.path)
        try: await asyncio.Future()
        finally:
            await cancelled.put(request.path)
            await release.wait()
            await released.put(request.path)
    server.register_route('GET','/blocked',blocked)
    server.register_route('GET','/stream',blocked)
    server.start()
    for path in ('/blocked','/stream'):
        reader,writer=await asyncio.open_connection('127.0.0.1',server.get_actual_port())
        writer.write(f'GET {path} HTTP/1.1\\r\\nHost: localhost\\r\\n\\r\\n'.encode());await writer.drain()
        assert await asyncio.wait_for(entered.get(),2)==path
        writer.close();await writer.wait_closed()
        assert await asyncio.wait_for(cancelled.get(),2)==path
    stopping=asyncio.create_task(server.aclose())
    await asyncio.sleep(.05)
    assert not stopping.done(), 'stop abandoned physical handler cleanup'
    release.set()
    await asyncio.wait_for(stopping,3)
    assert {released.get_nowait(),released.get_nowait()}=={'/blocked','/stream'}
asyncio.run(main())
''')


def test_websocket_text_binary_and_receive_timeout_does_not_steal_message():
    run_python(BOOT + '''
async def main():
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    timed_out=asyncio.Event()
    async def websocket(request):
        ws=web.WebSocketResponse(heartbeat=.2,max_msg_size=1024)
        await ws.prepare(request)
        for timeout in (0, -1, .02):
            try: await ws.receive(timeout=timeout)
            except asyncio.TimeoutError: pass
            else: raise AssertionError('receive deadline was ignored')
        timed_out.set()
        async for message in ws:
            if message.type==aiohttp.WSMsgType.TEXT: await ws.send_str(message.data)
            elif message.type==aiohttp.WSMsgType.BINARY: await ws.send_bytes(message.data)
        return ws
    server.register_route('GET','/ws',websocket);server.start()
    try:
        async with aiohttp.ClientSession() as client:
            async with client.ws_connect(f'http://127.0.0.1:{server.get_actual_port()}/ws') as ws:
                await asyncio.wait_for(timed_out.wait(),2)
                await ws.send_str('测试')
                assert (await ws.receive(timeout=2)).data=='测试'
                await ws.send_bytes(b'123')
                assert (await ws.receive(timeout=2)).data==b'123'
                await ws.close()
    finally: await server.aclose()
asyncio.run(main())
''')


def test_native_ingress_milestones_join_request_trace_and_remain_off_by_default():
    run_python(BOOT + '''
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.timeline import set_enabled, set_request_trace_enabled
async def main():
    recorder=native().NativeTimelineRecorder('entry')
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    seen=[]
    async def handler(request):
        exchange=request._native_exchange
        seen.append(exchange.tracing)
        data=await request.json()
        assert data['number']==2**100+17
        if exchange.tracing:
            recorder.enable_request_trace('http-trace','g',session_id='s')
            exchange.bind_trace(RequestKey('s','g'),recorder,'entry')
        return web.json_response(data)
    server.register_route('POST','/trace',handler);server.start()
    url=f'http://127.0.0.1:{server.get_actual_port()}/trace'
    try:
        set_enabled(False)
        async with aiohttp.ClientSession() as client:
            async with client.post(url,json={'number':2**100+17}) as response:
                assert (await response.json())['number']==2**100+17
            set_enabled(True);set_request_trace_enabled(True)
            async with client.post(url,json={'number':2**100+17}) as response:
                await response.read()
        await server.aclose()
        trace=recorder.call('request_trace',{'trace_id':'http-trace'})
        assert len(trace['spans'])==1,trace
        span=trace['spans'][0]
        assert span['closed'] and span['span_key']['session_id']=='s'
        events={event['tag']:event['ts'] for event in span['events']}
        order=['http_headers_received','http_body_received','http_json_parsed','http_route_dispatch',
               'http_python_adapter_created','http_python_handler_entered','http_graph_call_entered',
               'http_response_headers','http_first_body_submitted']
        assert all(events[a]<=events[b] for a,b in zip(order,order[1:])),events
        assert events['http_first_body_polled']>=events['http_first_body_submitted']
        assert events['http_handler_drained']>=events['http_response_headers']
        assert seen==[False,True]
    finally:
        await server.aclose();recorder.stop();set_enabled(False);set_request_trace_enabled(False)
asyncio.run(main())
''')


def test_small_response_write_does_not_yield_and_large_write_preserves_payload():
    run_python(BOOT + '''
async def main():
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    payload=b'large-frame-'*100000
    async def handler(request):
        response=web.StreamResponse()
        await response.prepare(request)
        scheduled=[]
        asyncio.get_running_loop().call_soon(scheduled.append,True)
        await response.write(b'prefix:')
        assert not scheduled, 'ready output channel unnecessarily yielded to Python loop'
        await response.write(payload)
        await response.write_eof(b':tail')
        return response
    server.register_route('GET','/stream',handler);server.start()
    try:
        async with aiohttp.ClientSession() as client:
            async with client.get(f'http://127.0.0.1:{server.get_actual_port()}/stream') as response:
                assert await response.read()==b'prefix:'+payload+b':tail'
    finally: await server.aclose()
asyncio.run(main())
''')


def test_realtime_writer_native_path_and_actual_python_override_preserve_order():
    run_python(BOOT + '''
from omni_flow.compute_flow.entry.realtime import RealtimeJsonWriter
async def main():
    overrides=[]
    class CustomSocket(web.WebSocketResponse):
        async def send_json(self, data, **kwargs):
            overrides.append(data['index'])
            return await super().send_json({**data,'business':True},**kwargs)
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    async def handler(request):
        custom=request.path=='/custom'
        socket=(CustomSocket if custom else web.WebSocketResponse)()
        await socket.prepare(request)
        writer=RealtimeJsonWriter(socket,'session',max_pending=2)
        assert (writer._native is None)==custom
        try:
            for index in range(64):
                await writer.send('frame',index=index,text='音频',value=[index,None])
            await writer.drain()
        finally:
            await writer.close()
            await socket.close()
        return socket
    server.register_route('GET','/native',handler)
    server.register_route('GET','/custom',handler)
    server.start()
    try:
        async with aiohttp.ClientSession() as client:
            for path in ('native','custom'):
                async with client.ws_connect(f'http://127.0.0.1:{server.get_actual_port()}/{path}') as socket:
                    for index in range(64):
                        frame=await socket.receive_json(timeout=3)
                        assert frame==dict(type='frame',session_id='session',index=index,text='音频',value=[index,None],
                                           **({'business':True} if path=='custom' else {})),frame
        assert overrides==list(range(64))
    finally:
        await asyncio.wait_for(server.aclose(),3)
asyncio.run(main())
''')


def test_idle_http_connection_remains_reusable_after_thirty_seconds():
    run_python(BOOT + '''
import http.client
async def main():
    server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
    async def models(request):
        return web.json_response({'data':[{'id':'example'}]})
    server.register_route('GET','/v1/models',models)
    server.start()
    connection=http.client.HTTPConnection('127.0.0.1',server.get_actual_port(),timeout=3)
    def request():
        connection.request('GET','/v1/models')
        response=connection.getresponse()
        assert response.status==200
        assert json.loads(response.read())=={'data':[{'id':'example'}]}
        return connection.sock
    try:
        original=await asyncio.to_thread(request)
        assert original is not None
        # Real idle time on the same socket: reconnect/retry cannot hide a
        # native header timer that accidentally expires an idle connection.
        await asyncio.sleep(31.5)
        assert await asyncio.to_thread(request) is original
    finally:
        connection.close()
        await server.aclose()
asyncio.run(main())
''')
