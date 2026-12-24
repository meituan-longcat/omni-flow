"""The existing minimal Role/Entry serve real HTTP over native TCP/IPC+Redis."""
import pytest

from test_python_roles import BLOCK_OLD, run_python


def test_failed_admission_keeps_duplicate_request_owned_through_physical_rollback():
    run_python(BLOCK_OLD + '''
import asyncio
import contextlib
import pytest
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk import role as role_module
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory

async def main(memory):
    failed, resume = asyncio.Event(), asyncio.Event()
    business = []
    calls = 0
    released = []
    class Role(RoleImpl):
        async def _perform_request_resource_release(self, request):
            failed.set()
            await asyncio.wait_for(resume.wait(), 3)
            await super()._perform_request_resource_release(request)
            released.append((request.session_id, request.gc_id))
        async def _admit_running_request(self, request, *args):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ValueError('injected admission failure')
            return await super()._admit_running_request(request, *args)
    async def forward(inputs):
        business.append(inputs)
        return {'value': 1}
    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    role = Role('entry', '', _test_mode=True, _compiled_plans={'run': plan},
                memory_manager=memory,
                _stub_forward_fns={'worker.interface.constant': forward})
    role.start()
    first = asyncio.create_task(role.start_graph_call(
        'run', 'same', {'request': 1}, gc_id='stable', cancel_pre_call=False))
    try:
        await asyncio.wait_for(failed.wait(), 2)
        assert role._active_cancel_interfaces.control_count == 1
        assert role._admission.retained_count == 0
        with pytest.raises(ValueError, match='duplicate active RequestKey'):
            await role.start_graph_call('run', 'same', {'request': 2},
                                        gc_id='stable', cancel_pre_call=False)
        assert calls == 1 and not business
        assert role._active_cancel_interfaces.control_count == 1
        resume.set()
        with pytest.raises(ValueError, match='injected admission failure'):
            await first
        assert released == [('same', 'stable')]
        assert role._active_cancel_interfaces.control_count == 0
        assert role._resources.generation_count == 0
        assert role._shutdown.admissions == 0
    finally:
        resume.set()
        with contextlib.suppress(BaseException):
            await first
        await role.stop_async()
with tensor_memory() as memory:
    asyncio.run(asyncio.wait_for(main(memory), 5))
''')


@pytest.mark.parametrize('override_kind', ['subclass', 'base'])
@pytest.mark.parametrize('return_kind', ['lease', 'none', 'bypass'])
def test_actual_role_custom_admission_retries_and_cancellation_release_native_capacity(override_kind, return_kind):
    run_python(BLOCK_OLD + '''
import asyncio
import logging
import threading
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
from omni_flow.control_flow.sdk.backpressure import ResourceBusy

async def main(memory):
    loop, owner_thread = asyncio.get_running_loop(), threading.get_ident()
    started = asyncio.Event()
    records = []
    class Capture(logging.Handler):
        def emit(self, record): records.append(record)
    logger = logging.getLogger('omni_flow.control_flow.sdk.role')
    capture = Capture()
    logger.addHandler(capture)
    default_hook = RoleImpl._admit_running_request
    released = []
    class RestrictedRole(RoleImpl):
        async def _perform_request_resource_release(self, request):
            await super()._perform_request_resource_release(request)
            released.append((request.session_id, request.gc_id))
        attempts = 0
        always_busy = False
        async def _admit_running_request(self, request, *args):
            assert asyncio.get_running_loop() is loop
            assert threading.get_ident() == owner_thread
            self.attempts += 1
            if self.attempts == 3:
                started.set()
            if self.always_busy or self.attempts < 3:
                raise ResourceBusy('custom_policy_busy', attempts=self.attempts)
            if RETURN_KIND == 'bypass':
                return None
            lease = await default_hook(self, request, *args)
            return None if RETURN_KIND == 'none' else lease

    if OVERRIDE_KIND == 'base':
        RoleImpl._admit_running_request = RestrictedRole._admit_running_request
        del RestrictedRole._admit_running_request

    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    business = []
    async def forward(inputs):
        if RETURN_KIND == 'bypass':
            assert role.running_limiter.active_request_count == 1
            assert not holder._released
        business.append(inputs['request'])
        return {'value': inputs['request']}
    role = RestrictedRole('entry', '', _test_mode=True, _compiled_plans={'run': plan},
        memory_manager=memory,
        _stub_forward_fns={'worker.interface.constant': forward},
        config={'max_running_requests': 1, 'backpressure': {'poll_interval_ms': 1,
                'warn_after_ms': 0.1, 'warn_interval_ms': 0.1}})
    role.start()
    holder = (role.running_limiter.try_acquire(RequestKey('foreign', 'held'))
              if RETURN_KIND == 'bypass' else None)
    try:
        handle = await role.start_graph_call('run', 'retry', {'request': 7}, cancel_pre_call=False)
        await handle.drain()
        assert role.attempts == 3 and business == [7]
        assert any('role=entry request=RequestKey' in record.getMessage()
                   and 'reason=custom_policy_busy' in record.getMessage()
                   and 'capacity=' in record.getMessage() and 'attempts' in record.getMessage()
                   for record in records), [record.getMessage() for record in records]
        assert role.running_limiter.active_request_count == (1 if holder else 0)
        if holder:
            assert not holder._released
            holder.release()
        assert role.running_limiter.active_request_count == 0
        assert role.request_limiter.active_request_count == 0
        assert role._admission.retained_count == 0

        role.attempts, role.always_busy = 0, True
        started.clear()
        pending = asyncio.create_task(role.start_graph_call('run', 'cancel', {'request': 9}, cancel_pre_call=False))
        await started.wait()
        assert not pending.done() and business == [7]
        pending.cancel()
        try:
            await pending
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError('custom admission ignored caller cancellation')
        assert role.running_limiter.active_request_count == 0
        assert role.request_limiter.active_request_count == 0
        assert role._admission.pending_count == role._admission.retained_count == 0
        assert [session for session, _ in released] == ['retry', 'cancel']
        assert role._resources.generation_count == role._resources.physical_count == 0
        assert role._active_cancel_interfaces.control_count == 0
    finally:
        await role.stop_async()
        logger.removeHandler(capture)
with tensor_memory() as memory:
    asyncio.run(asyncio.wait_for(main(memory), 5))
'''.replace('OVERRIDE_KIND', repr(override_kind)).replace('RETURN_KIND', repr(return_kind)))


@pytest.mark.parametrize('admission_policy', ['default', 'override'])
def test_existing_minimal_roles_use_native_processes_and_control_only_http(admission_policy):
    from omni_flow.control_flow import native as cf_native
    if getattr(cf_native(), 'benchmark_empty_service', None) is None:
        pytest.skip('control-only benchmark requires control_flow built with --features python,benchmark')
    run_python(BLOCK_OLD + '''
import asyncio
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import aiohttp
import redis

def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        return sock.getsockname()[1]

redis_binary = shutil.which('redis-server') or '/opt/omni-flow/redis/usr/bin/redis-server'
assert Path(redis_binary).is_file(), 'real Redis server required for native Role integration'
redis_port, http_port = free_port(), free_port()
os.environ['MINIMAL_GRAPH_CONTROL_ONLY'] = '1'
os.environ['MINIMAL_GRAPH_HTTP_PORT'] = str(http_port)
os.environ['OMNI_FLOW_ENTRY_HOST'] = '127.0.0.1'
os.environ['OMNI_FLOW_ENTRY_PORT'] = str(http_port)
server = subprocess.Popen([redis_binary,'--bind','127.0.0.1','--port',str(redis_port),'--save','','--appendonly','no'], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
worker = entry = None
try:
    connection = redis.Redis(host='127.0.0.1',port=redis_port)
    deadline = time.monotonic() + 5
    while True:
        try:
            if connection.ping():
                break
        except redis.RedisError:
            assert time.monotonic() < deadline, 'isolated Redis failed to start'
            time.sleep(0.01)
    worker_source = """
import asyncio,importlib.abc,json,os,sys
class BlockOld(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        legacy=('omni_flow.control_flow_api','omni_flow.control_flow_rust',
                'omni_flow.control_flow.roles','omni_flow.control_flow.graph',
                'omni_flow.control_flow.runtime','omni_flow.control_flow.execution')
        if any(fullname==p or fullname.startswith(p+'.') for p in legacy):
            raise AssertionError(fullname)
sys.meta_path.insert(0,BlockOld())
if os.environ.get('OMNI_FLOW_TEST_NATIVE_LIBRARY'):
    import importlib.util
    import omni_flow.control_flow as package
    spec=importlib.util.spec_from_file_location('omni_flow.control_flow._native',os.environ['OMNI_FLOW_TEST_NATIVE_LIBRARY'])
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    package._native=module
from benchmark.control_flow.roles import ConstantRole
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.backpressure import ResourceBusy
# Normal remote participants retire through their configured idle TTL. Public
# owner completion does not authorize an additional peer cleanup RPC.
os.environ['__OMNI_FLOW_REMOTE_CONTEXT_IDLE_TTL_SEC__']='0.05'
factory_calls=[]
def engine_factory(plan,forwards,**kwargs):
    factory_calls.append((plan,forwards,kwargs.copy()))
    return ControlFlowEngine(plan,forwards,**kwargs)
class PolicyRole(ConstantRole):
    attempts = 0
    async def _admit_running_request(self, request, *args):
        assert asyncio.get_running_loop() is self.http_server.worker_loop
        self.attempts += 1
        if self.attempts == 1:
            raise ResourceBusy('custom_policy_busy')
        # The old SDK ignored this return value. A custom policy may choose
        # admission without taking a default running-capacity lease.
        return None
    async def constant(self, meta, inputs):
        assert self.running_limiter.active_request_count == 1
        assert not holder._released
        return await super().constant(meta, inputs)
role_cls=PolicyRole if ADMISSION_POLICY == 'override' else ConstantRole
role=role_cls(name='worker',graph_path='benchmark/control_flow/graph.py',config={'max_running_requests':1 if ADMISSION_POLICY == 'override' else 64},redis_port=int(os.environ['TEST_REDIS_PORT']),engine_factory=engine_factory)
holder=role.running_limiter.try_acquire(RequestKey('foreign','held')) if ADMISSION_POLICY == 'override' else None
print('READY '+json.dumps({'pid':os.getpid(),'ip':role.ip,'port':role.port,'boot_id':role.boot_id}),flush=True)
sys.stdin.readline()
async def drained():
    contexts=role._engines['run']._native.contexts()
    await asyncio.gather(*(asyncio.wrap_future(context.handle().drain()) for context in contexts))
asyncio.run(asyncio.wait_for(drained(),10))
snapshot=role.benchmark_snapshot()
assert len(factory_calls)==1 and factory_calls[0][2]['graph_id']=='run',factory_calls
if holder:
    # New DATA is checked before and after bootstrap. Busy retries must invoke
    # the explicit policy too; every real request reached it successfully.
    assert role.attempts >= 65,role.attempts
    assert role._admission.active_request_count == 1,snapshot
    assert not holder._released
    holder.release()
assert role._admission.active_request_count == 0,snapshot
assert role._engines['run'].context_count == 0,snapshot
assert role._admission.retained_count == 0,snapshot
assert role._resources.generation_count == 0 and role._resources.physical_count == 0,snapshot
assert not any(snapshot['cleanup_indexes'].values()),snapshot
role.stop()
print('STOPPED',flush=True)
"""
    env = os.environ.copy()
    env['TEST_REDIS_PORT'] = str(redis_port)
    worker = subprocess.Popen([sys.executable,'-u','-c',worker_source], env=env,
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    ready = worker.stdout.readline()
    assert ready.startswith('READY '), ready + worker.stderr.read()
    assert json.loads(ready[6:])['pid'] != os.getpid()
    from benchmark.control_flow.roles import Entry
    entry=Entry(name='entry',graph_path='benchmark/control_flow/graph.py',config={'max_running_requests':64},redis_port=redis_port)
    async def requests():
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as client:
            async def request(index):
                async with client.post('http://127.0.0.1:'+str(http_port)+'/benchmark/request',json={'name':'run','meta':{'session_id':'native'+str(index)},'input_params':{'request':0}}) as response:
                    if response.status >= 400:
                        raise AssertionError(await response.text())
                    frames = [json.loads(line) async for line in response.content if line.strip()]
                    assert [frame['kind'] for frame in frames] == ['wait','finish'],frames
                    assert frames[0]['data'] == {'value':1},frames
                    assert '__system_finish__' in frames[1]['data'],frames
            await asyncio.gather(*(request(index) for index in range(64)))
        assert entry._admission.active_request_count == 0
        assert entry._engines['run'].context_count == 0
        assert entry._active_cancel_interfaces.control_count == 0
        assert entry._admission.retained_count == 0
        assert entry._resources.generation_count == 0 and entry._resources.physical_count == 0
        snapshot=entry.benchmark_snapshot()
        assert not any(snapshot['cleanup_indexes'].values()),snapshot
    asyncio.run(requests())
    entry.outer_http_server.stop()
    entry.stop()
    entry = None
    worker.stdin.write('stop\\n')
    worker.stdin.flush()
    output,errors=worker.communicate(timeout=15)
    assert worker.returncode == 0, output + errors
    assert 'STOPPED' in output,output
    worker = None
finally:
    if entry is not None:
        entry.outer_http_server.stop()
        entry.stop()
    if worker is not None and worker.poll() is None:
        worker.kill()
        worker.wait()
    server.terminate()
    server.wait(timeout=5)
'''.replace('ADMISSION_POLICY', repr(admission_policy)))
