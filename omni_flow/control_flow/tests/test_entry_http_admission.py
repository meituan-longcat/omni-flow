"""Entry capacity reuses native leases across routes and retains control access."""
import pytest
from test_native_graph_origin import SETUP
from test_python_roles import BLOCK_OLD, run_python


@pytest.mark.parametrize("outcome", ["normal", "disconnect", "error", "timeout"])
def test_shared_http_capacity_releases_after_completion_and_leaves_control_open(outcome):
    run_python(BLOCK_OLD + SETUP + f"outcome={outcome!r}\n" + r'''
import tempfile,aiohttp,json
from pathlib import Path
from omni_flow.compute_flow.entry.http_adapter import HttpServer
async def main():
    entered=asyncio.Event();release=asyncio.Event();seen=[]
    closing=asyncio.Event();physical=asyncio.Event()
    async def forward(self,meta,inputs):
        if inputs['request']=='hold':
            entered.set()
            try:
                if outcome=='error':raise RuntimeError('failed request')
                await release.wait()
            finally:
                closing.set()
                task=asyncio.create_task(physical.wait())
                while not task.done():
                    try:await asyncio.shield(task)
                    except asyncio.CancelledError:pass
        seen.append(inputs['request'])
        return {'value':inputs['request']}
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'graph.py'
        path.write_text("from omni_flow.control_flow.sdk.graph import Role,Placeholder\nworker=Role()\nentry=Role()\nrequest=Placeholder()\nvalue=worker.constant(inputs=[request])\nentry._graph_call(name='run',inputs=[request],wait_outputs=[value])\n")
        control_path=Path(tmp)/'control.py'
        control_path.write_text(path.read_text().replace("name='run'", "name='control'"))
        class Role(RoleImpl):constant=forward
        role=Role('worker','',_test_mode=True,_compiled_plans={
            'data':GraphParser(str(path)).compile(), 'control':GraphParser(str(control_path)).compile()},memory_manager=NullMemoryManager())
        role.start()
        for graph in ('data','control'):role._ensure_engine(graph)
        role._install_cancel_coordinator(asyncio.get_running_loop())
        plans={name:role._native_origin_plan(name) for name in ('run','control')}
        limiter=native().RequestCountLimiter(1,count_sessions=False)
        server=HttpServer('127.0.0.1',0,loop=asyncio.get_running_loop())
        def forbidden(*args):raise AssertionError('Python HTTP fallback')
        for endpoint in ('/first','/second'):
            server.register_route('POST',endpoint,native().NativeGraphHttpRoute(plans,
                dict(role='worker',protocol='graph',models=[],input_fields=[],text_output='output_text',policies={},cancel_reasons=[],interrupt_name='interrupt',native_materialize=True,cancel_pre_call=False),
                forbidden,forbidden,forbidden,request_limits={'run':limiter}))
        server.start();base=f'http://127.0.0.1:{server.get_actual_port()}'
        async def call(client,path,name,value,session):
            response=await client.post(base+path,json=dict(name=name,meta={'session_id':session},input_params={'request':value},timeout=.05 if outcome=='timeout' and value=='hold' else 30))
            return response
        try:
            async with aiohttp.ClientSession() as client:
                first=await call(client,'/first','run','hold','s')
                await asyncio.wait_for(entered.wait(),3)
                rejected=await call(client,'/second','run','another','s')
                assert rejected.status==429,await rejected.text()
                await rejected.read()
                control=await call(client,'/second','control','camera','c')
                assert control.status==200,await control.text()
                assert json.loads((await control.text()).splitlines()[-1])['kind']=='finish'
                assert 'camera' in seen
                if outcome!='normal':
                    if outcome=='disconnect':first.close()
                    await asyncio.wait_for(closing.wait(),3)
                    blocked=await call(client,'/second','run','still blocked','z')
                    assert blocked.status==429,await blocked.text()
                    await blocked.read()
                    physical.set()
                    if outcome!='disconnect':
                        frames=[json.loads(line) for line in (await first.text()).splitlines()]
                        assert frames[-1]['kind']=='error',frames
                else:
                    physical.set();release.set();await first.read();assert 'hold' in seen
                # Completion includes dropping the HTTP owner and its lease.
                for _ in range(100):
                    probe=limiter.try_acquire(RequestKey('probe','probe'))
                    if probe is not None:probe.release();break
                    await asyncio.sleep(.01)
                else:raise AssertionError('admission lease leaked')
                later=await call(client,'/second','run','later','s')
                assert later.status==200;await later.read();assert 'later' in seen
        finally:
            physical.set();release.set();await server.aclose();await role.stop_async()
asyncio.run(main())
''')
