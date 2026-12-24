"""Ray actor instrumentation must preserve the actual SDK policy choice."""
from test_python_roles import BLOCK_OLD, run_python


BOOT = '''
import asyncio, contextlib, functools, json, types
from ray import cloudpickle
from ray.util.tracing.tracing_helper import _inject_tracing_into_class
from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
from omni_flow.control_flow.sdk.resources import global_param_groups_lifecycle
HOOKS = ('_admit_running_request', '_global_param_groups_lifecycle', '_session_global_params_lifecycle')
def assert_backpressure(role, interval):
    assert interval == role.backpressure.poll_interval_ms
'''


def test_default_hook_identity_does_not_require_ray_to_be_installed():
    run_python(BLOCK_OLD + '''
import importlib.abc, functools, sys
class BlockRay(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'ray' or fullname.startswith('ray.'):
            raise AssertionError('default hook detection imported optional Ray')
sys.meta_path.insert(0, BlockRay())
from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
def default(): return 'default'
@functools.wraps(default)
def override(): return 'override'
assert is_default_hook(default, default)
assert not is_default_hook(override, default)
assert not any(name == 'ray' or name.startswith('ray.') for name in sys.modules)
''')


def test_real_ray_wrapping_and_cloudpickle_preserve_inherited_default_hooks():
    run_python(BLOCK_OLD + BOOT + '''
class Role(RoleImpl): pass
wrapped = _inject_tracing_into_class(Role)
for cls in (wrapped, cloudpickle.loads(cloudpickle.dumps(wrapped))):
    role = object.__new__(cls)
    for name in HOOKS:
        callback = getattr(role, name)
        default = getattr(RoleImpl, name)
        assert callback.__func__ is not default
        assert callback.__func__.__dict__['__ray_tracing_wrapped__'] is True
        assert is_default_hook(callback, default), name
        assert is_default_hook(callback.__func__, default), name
''')


def test_real_ray_wrapping_preserves_class_instance_and_user_wraps_overrides():
    run_python(BLOCK_OLD + BOOT + '''
def custom_hook(name, decorated):
    default = getattr(RoleImpl, name)
    if name == '_admit_running_request':
        async def custom(self, *args, **kwargs): return name
    else:
        @contextlib.asynccontextmanager
        async def custom(self, *args, **kwargs): yield name
    return functools.wraps(default)(custom) if decorated else custom

async def verify(role):
    for name in HOOKS:
        callback = getattr(role, name)
        assert not is_default_hook(callback, getattr(RoleImpl, name)), name
        if name == '_admit_running_request': assert await callback() == name
        else:
            async with callback() as result: assert result == name

async def main():
    for decorated in (False, True):
        class Role(RoleImpl): pass
        for name in HOOKS: setattr(Role, name, custom_hook(name, decorated))
        wrapped = _inject_tracing_into_class(Role)
        for cls in (wrapped, cloudpickle.loads(cloudpickle.dumps(wrapped))):
            await verify(object.__new__(cls))

        class Defaults(RoleImpl): pass
        default_actor = _inject_tracing_into_class(Defaults)
        instance = object.__new__(default_actor)
        for name in HOOKS:
            setattr(instance, name, types.MethodType(custom_hook(name, decorated), instance))
        await verify(instance)
        await verify(cloudpickle.loads(cloudpickle.dumps(instance)))

        # wraps() copies Ray's marker too. An outer user decorator still
        # represents an explicit policy and must never be peeled away.
        class Outer(RoleImpl): pass
        for name in HOOKS:
            custom = custom_hook(name, False)
            setattr(Outer, name, functools.wraps(getattr(default_actor, name))(custom))
        actor = _inject_tracing_into_class(Outer)
        for cls in (actor, cloudpickle.loads(cloudpickle.dumps(actor))):
            await verify(object.__new__(cls))
asyncio.run(main())
''')


def test_ray_default_role_uses_native_admission_and_empty_native_parameter_scope():
    run_python(BLOCK_OLD + BOOT + '''
from types import SimpleNamespace
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main():
    class Role(RoleImpl): pass
    actor = cloudpickle.loads(cloudpickle.dumps(_inject_tracing_into_class(Role)))
    entered, release = asyncio.Event(), asyncio.Event()
    async def business(inputs):
        entered.set(); await release.wait(); return {'value': inputs['request']}
    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    engine = ControlFlowEngine(plan, {'worker.interface.constant': business}, graph_id='g')
    role = actor('entry', 'unused', engine=engine, _test_mode=True, _compiled_plans={'g': plan})
    role._ensure_engine('g')
    owner = role._admission
    installed = []
    def native_admission(admission):
        assert admission is role._admission; installed.append('native-data')
    def sdk_admission(callback, dispatcher):
        raise AssertionError('Ray instrumentation selected an SDK DATA admission policy')
    role._install_production_admission(SimpleNamespace(
        configure_backpressure=lambda interval: assert_backpressure(role, interval),
        install_resource_admission=lambda admission, service, plans: installed.append('native-resource'),
        install_admission=native_admission, install_admission_callback=sdk_admission))
    assert installed == ['native-resource', 'native-data']
    request = RequestKey('ray', 'default')
    assert role._bind_lease_factory([]) is None
    try:
        role._bind_lease_factory([(['cache'], [])])
    except TypeError as error:
        assert 'named parameters require a physical native Data Flow service' in str(error)
    else:
        raise AssertionError('inline-only scope admitted a physical parameter lease')
    role.start()
    handle = await role.start_graph_call('run', request.session_id, {'request': 37},
                                        gc_id=request.gc_id, cancel_pre_call=False)
    await entered.wait()
    assert owner.active_request_count == 1
    assert role._native_origin_plan('run').uses_custom_admission is False
    release.set(); frames = await handle.drain()
    assert frames[0].wait_outputs_or == {'value': 37}
    assert owner.retained_count == role._resources.generation_count == 0
    assert role._gp_leases.active_count == role._gp_leases.physical_count == 0
    await role.stop_async()

    # Admission historically recognizes a bound method only. Assigning its
    # unbound default function to an instance remains an explicit SDK hook.
    raw = object.__new__(actor)
    raw._admit_running_request = RoleImpl._admit_running_request
    selected = []
    raw._admission = object()
    raw.backpressure = SimpleNamespace(poll_interval_ms=7)
    raw._ensure_role_dispatcher = lambda loop: SimpleNamespace(port=object())
    raw.http_server = SimpleNamespace(worker_loop=asyncio.get_running_loop())
    raw._install_production_admission(SimpleNamespace(
        configure_backpressure=lambda interval: assert_backpressure(raw, interval),
        install_admission=lambda admission: selected.append('native'),
        install_admission_callback=lambda callback, dispatcher: selected.append('sdk')))
    assert selected == ['sdk']
asyncio.run(main())
''')


def test_ray_decorated_role_policy_executes_and_keeps_physical_native_ownership():
    run_python(BLOCK_OLD + BOOT + '''
from types import SimpleNamespace
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.execution import ControlFlowEngine
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.tests.native_request_harness import tensor_memory
async def main(memory):
    calls = []
    class Role(RoleImpl):
        @functools.wraps(RoleImpl._admit_running_request)
        async def _admit_running_request(self, *args, **kwargs):
            self.calls.append('admission'); return await super()._admit_running_request(*args, **kwargs)
        @functools.wraps(RoleImpl._perform_request_resource_release)
        async def _perform_request_resource_release(self, request):
            assert request == RequestKey('ray', 'custom')
            self.calls.append('cleanup-enter')
            try:
                await super()._perform_request_resource_release(request)
            finally:
                self.calls.append('cleanup-exit')
    actor = cloudpickle.loads(cloudpickle.dumps(_inject_tracing_into_class(Role)))
    async def business(inputs):
        assert calls == ['admission']; calls.append('business'); return {'value': 19}
    plan = GraphParser('benchmark/control_flow/graph.py').compile()
    engine = ControlFlowEngine(plan, {'worker.interface.constant': business}, graph_id='g')
    role = actor('entry', 'unused', engine=engine, memory_manager=memory, _test_mode=True, _compiled_plans={'g': plan})
    role.calls = calls
    role._ensure_engine('g')
    selected = []
    role.http_server = SimpleNamespace(worker_loop=asyncio.get_running_loop())
    role._install_production_admission(SimpleNamespace(
        configure_backpressure=lambda interval: assert_backpressure(role, interval),
        install_resource_admission=lambda admission, service, plans: selected.append('native-resource'),
        install_admission=lambda admission: selected.append('native'),
        install_admission_callback=lambda callback, dispatcher: selected.append('sdk')))
    assert selected == ['native-resource', 'sdk']
    role.http_server = None
    role.start()
    handle = await role.start_graph_call('run', 'ray', {'request': 0}, gc_id='custom', cancel_pre_call=False)
    frames = await handle.drain()
    assert frames[0].success
    assert calls == ['admission', 'business', 'cleanup-enter', 'cleanup-exit']
    assert role._admission.retained_count == role._resources.generation_count == 0
    assert role._gp_leases.active_count == role._gp_leases.physical_count == 0
    await role.stop_async()

    # Retired Python parameter-scope policy must be rejected explicitly, even
    # after Ray wrapping. Its business body cannot silently disappear.
    class Retired(RoleImpl):
        @functools.wraps(RoleImpl._global_param_groups_lifecycle)
        @contextlib.asynccontextmanager
        async def _global_param_groups_lifecycle(self, **kwargs):
            calls.append('retired-scope'); yield
    retired = object.__new__(cloudpickle.loads(cloudpickle.dumps(_inject_tracing_into_class(Retired))))
    try:
        RoleImpl._bind_lease_factory(retired, [])
    except TypeError as error:
        assert '_global_param_groups_lifecycle Python override is unsupported' in str(error)
    else:
        raise AssertionError('retired Python resource policy was silently bypassed')
    assert 'retired-scope' not in calls
with tensor_memory() as memory:
    asyncio.run(main(memory))
''')


def test_ray_session_wrapper_keeps_public_groups_on_the_default_native_path():
    run_python(BLOCK_OLD + BOOT + '''
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main():
    calls = []
    class Role:
        _session_global_params_lifecycle = RoleImpl._session_global_params_lifecycle
        _timeline = SimpleNamespace(enabled=lambda: False)
    actor = cloudpickle.loads(cloudpickle.dumps(_inject_tracing_into_class(Role)))
    role = actor()
    async def lifecycle(**kw):
        calls.append((kw['action'], kw['param_names']))
        return True
    role.memory_manager = SimpleNamespace(session_global_params_lifecycle_async=lifecycle)
    # A request needs no caller-task SDK mailbox when its only wrapper is Ray.
    from omni_flow.control_flow.sdk import resources as lease_module
    original_wait = lease_module._physical_wait
    async def physical_wait(handle, future, **kwargs):
        assert kwargs.get('sdk') is None
        return await original_wait(handle, future, **kwargs)
    lease_module._physical_wait = physical_wait
    try:
        async with global_param_groups_lifecycle(role, request=RequestKey('ray', 'session'),
                                                resources=[(['cache'], [])]):
            assert calls == [('acquire', ['cache'])]
        assert calls == [('acquire', ['cache']), ('release', ['cache'])]
    finally:
        lease_module._physical_wait = original_wait
asyncio.run(main())
''')
