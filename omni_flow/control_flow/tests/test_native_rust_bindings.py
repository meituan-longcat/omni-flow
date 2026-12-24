"""Actual Python declaration -> native HTTP handler; no Python request adapter."""
from test_python_roles import run_python


def test_entry_observability_routes_use_typed_rust_registration_on_real_socket():
    run_python('''
import asyncio, socket, subprocess, tempfile, time
import aiohttp, redis
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.role import NullMemoryManager
from omni_flow.compute_flow.entry.entry import EntryImpl
from omni_flow.compute_flow.entry.http_adapter import HttpServer

with socket.socket() as sock:
    sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
with tempfile.TemporaryDirectory(prefix='native-observability-') as directory:
    process=subprocess.Popen(['redis-server','--bind','127.0.0.1','--port',str(port),
        '--save','','--appendonly','no','--dir',directory],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    registry=None
    try:
        client=redis.Redis(host='127.0.0.1',port=port)
        deadline=time.monotonic()+5
        while True:
            try:
                if client.ping(): break
            except redis.ConnectionError:
                if time.monotonic()>deadline: raise
                time.sleep(.01)
        registry=native().NativeServiceRegistry.connect('collector','127.0.0.1',1,0,redis_port=port)
        async def main():
            entry=EntryImpl.__new__(EntryImpl)
            entry.memory_manager=NullMemoryManager(); entry.server_register=registry
            server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
            async def forbidden(*args,**kwargs):
                raise AssertionError('native observability returned through Python HTTP dispatch')
            server._dispatch=forbidden
            separate=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
            try:
                entry.mount_timeline_http(separate)
                assert ('GET','/timeline') in separate._routes
                assert ('POST','/profiler') not in separate._routes
                entry.mount_profiler_http(separate)
                assert ('POST','/profiler') in separate._routes
            finally: await separate.aclose()
            entry.mount_observability_http(server)
            expected_routes={
                ('GET','/health'), ('GET','/ready'), ('GET','/livez'),
                ('GET','/timeline'), ('GET','/timeline/request'), ('POST','/timeline/profile'),
                ('POST','/profiler'),
                ('GET','/resources/snapshot'), ('POST','/resources/convert'),
                ('GET','/resources/operations'), ('POST','/resources/operations'),
                ('GET','/resources/scheduling'),
                ('POST','/resources/scheduling'), ('GET','/resources/cluster_policy'),
                ('POST','/resources/cluster_policy'),
                ('GET','/resources/versions'), ('POST','/resources/versions/transition'),
            }
            assert set(server._routes.keys())==expected_routes, server._routes
            assert all(isinstance(handler,native().RustImplementation) and handler.kind=='http'
                       for key,handler in server._routes.items() if key not in {('GET','/health'), ('GET','/ready'), ('GET','/livez')})
            entry.mount_observability_http(server)
            assert set(server._routes.keys())==expected_routes, server._routes
            server.start()
            try:
                async with aiohttp.ClientSession() as client:
                    base=f'http://127.0.0.1:{server.get_actual_port()}'
                    async with client.get(base+'/timeline') as response:
                        assert response.status==200
                        assert await response.json()=={'success':True,'report':{}}
                    async with client.post(base+'/profiler',data='not-json') as response:
                        assert response.status==400 and not (await response.json())['success']
                    async with client.post(base+'/profiler',json={'action':'start'}) as response:
                        body=await response.json()
                        assert response.status==502 and not body['complete']
                        assert body['session'].startswith('profiler-') and 'rollback' in body
            finally: await server.aclose()
        asyncio.run(main())
    finally:
        if registry is not None: registry.stop()
        process.terminate();process.wait(timeout=5)
''')
