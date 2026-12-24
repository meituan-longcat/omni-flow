"""Independent role values and hook adapters reuse existing behavior assertions."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[3]


def run_python(source):
    from omni_flow.control_flow.tests.runtime_diagnostic_imports import adapt
    source = adapt(textwrap.dedent(source))
    from omni_flow.control_flow.tests.transport_observation_imports import rewrite_transport_observation
    source = rewrite_transport_observation(textwrap.dedent(source))
    from omni_flow.control_flow.tests.native_value_construction import rewrite_native_value_construction
    source = rewrite_native_value_construction(source)
    env = os.environ.copy()
    library = env.get('OMNI_FLOW_TEST_NATIVE_LIBRARY')
    if library:
        # Local debug verification never replaces the installed benchmark wheel.
        preload = f'''\nimport importlib.util, sys
import omni_flow.control_flow as _rust_package
_native_spec = importlib.util.spec_from_file_location(
    'omni_flow.control_flow._native', {str(Path(library).resolve())!r})
_native_module = importlib.util.module_from_spec(_native_spec)
sys.modules[_native_spec.name] = _native_module
_native_spec.loader.exec_module(_native_module)
_rust_package._native = _native_module
'''
        source = preload + textwrap.dedent(source)
    result = subprocess.run(
        [sys.executable, '-c', textwrap.dedent(source)], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr


BLOCK_OLD = '''
import importlib.abc
import sys
class BlockOldBackend(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        legacy = ('omni_flow.control_flow_api', 'omni_flow.control_flow_rust',
                  'omni_flow.control_flow.roles', 'omni_flow.control_flow.graph',
                  'omni_flow.control_flow.runtime', 'omni_flow.control_flow.execution',
                  'omni_flow.control_flow.discovery', 'omni_flow.control_flow.transport',
                  'omni_flow.control_flow.protocol', 'omni_flow.control_flow.timeline')
        if any(fullname == p or fullname.startswith(p + '.') for p in legacy):
            raise AssertionError('Rust role object imported original backend: ' + fullname)
sys.meta_path.insert(0, BlockOldBackend())
'''


def test_backpressure_validates_merged_config_after_higher_priority_override():
    source = '''
import json, os
from omni_flow.control_flow.sdk.backpressure import BackpressureConfig
from omni_flow.control_flow import native
def resolve(local, global_config, environment=None):
    environment = {'poll_interval_ms': '-1'} if environment is None else environment
    return BackpressureConfig(**(native().role_backpressure_values(
        (local), (global_config), (environment))))
os.environ['OMNI_FLOW_BACKPRESSURE_POLL_INTERVAL_MS'] = '-1'
for overridden in (0, False, 'invalid'):
    actual = resolve({'backpressure': {'poll_interval_ms': 5}},
                     {'backpressure': {'poll_interval_ms': overridden}})
    assert actual.poll_interval_ms == 5
    assert actual.warn_after_ms == actual.warn_interval_ms == 5000
for invalid in (0, False, '5'):
    try: resolve({'backpressure': {'poll_interval_ms': invalid}}, {})
    except ValueError: pass
    else: raise AssertionError('effective invalid backpressure was accepted')
for empty in (None, False, '', [], 0):
    actual = resolve({'backpressure': empty}, {'backpressure': empty}, {})
    assert actual.poll_interval_ms == 5
'''
    run_python(BLOCK_OLD + source)


@pytest.mark.parametrize('test_name', [
    'test_activation_cancel_probe_collapses_active_checks_and_pins_cancelled',
    'test_cancel_hook_invoker_propagates_owner_cancellation_and_wakes_waiters',
    'test_cancel_hook_invoker_keeps_async_hook_on_event_loop_thread',
    'test_request_meta_uses_canonical_gc_id_and_serializes_it',
    'test_graph_call_result_releases_exactly_once',
])
def test_existing_role_value_and_hook_assertions_use_native_objects(test_name):
    # Load only the original test function's AST. Its imports and assertion
    # bodies remain unchanged; substituting the explicit imported symbols
    # exercises these existing assertions without loading a Python RoleImpl.
    run_python(BLOCK_OLD + f'''
import ast
import asyncio
from pathlib import Path
import threading
import pytest
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role_results import RequestMeta, GraphCallResult
from omni_flow.control_flow.sdk.role_lifecycle import ActivationCancelProbe, CancelHookInvoker, InterfaceCancelContext, bind_cancel_hook
path = Path('omni_flow/control_flow/tests/fixtures/reference_cases/test_roles_facade.py')
tree = ast.parse(path.read_text().replace("invoker._running", "invoker._flights"), filename=str(path))
function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == {test_name!r})
module = ast.Module(body=[function], type_ignores=[])
exec(compile(module, str(path), 'exec'), globals())
globals()[{test_name!r}]()
''')


def test_result_conversion_keeps_python_payload_identity_and_one_release_owner():
    run_python(BLOCK_OLD + '''
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import RequestKey, SYSTEM_FINISH
from omni_flow.control_flow.sdk.role_results import result_from_envelope, GraphCallResult
payload = object()
request = RequestKey('s','g')
frame = result_from_envelope(SimpleNamespace(kind='wait', request=request, data={'tensor':payload}, success=None,error=None))
assert frame.wait_outputs_or['tensor'] is payload
terminal = result_from_envelope(SimpleNamespace(kind='system_finish', request=request, data={SYSTEM_FINISH:[]},success=True,error=None))
assert terminal.is_system_finish
released = []
frame.resource_free_fn = released.append
with ThreadPoolExecutor(max_workers=16) as executor:
    list(executor.map(lambda _:frame.release(), range(64)))
assert released == [frame]
assert frame._released and frame.resource_free_fn is None
''')


def test_result_error_fallback_preserves_short_circuit_and_original_exception():
    run_python(BLOCK_OLD + '''
import ast
from pathlib import Path
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import RequestKey, ResultKind, SYSTEM_FINISH
from omni_flow.control_flow.sdk.role_results import result_from_envelope, GraphCallResult
request = RequestKey('s', 'g')
for convert in (result_from_envelope,):
    calls = []
    failure = ValueError('business error formatting failed')
    class Message:
        def __str__(self):
            calls.append(self)
            raise failure
    message = Message()
    for kind in (ResultKind.WAIT, ResultKind.BUSINESS_FINISH, ResultKind.SYSTEM_FINISH):
        result = convert(SimpleNamespace(kind=kind, request=request,
                         data={'error_msg': message}, success=True, error=None))
        assert calls == []
        if kind is ResultKind.WAIT: assert result.wait_outputs_or['error_msg'] is message
        if kind is ResultKind.BUSINESS_FINISH: assert result.finish_flags_or['error_msg'] is message
    result = convert(SimpleNamespace(kind=ResultKind.ERROR, request=request,
                     data={'error_msg': message}, success=False, error='explicit error'))
    assert result.error == 'explicit error' and calls == []
    for error in (None, ''):
        try: convert(SimpleNamespace(kind=ResultKind.ERROR, request=request,
                     data={'error_msg': message}, success=False, error=error))
        except ValueError as actual: assert actual is failure
        else: raise AssertionError('ERROR fallback did not format the actual message')
    assert calls == [message, message]
    class Formattable:
        def __str__(self):
            calls.append('formatted')
            return 'fallback message'
    result = convert(SimpleNamespace(kind=ResultKind.ERROR, request=request,
                     data={'error_msg': Formattable()}, success=False, error=None))
    assert result.error == 'fallback message' and calls[-1] == 'formatted'
''')


def test_hook_singleflight_timeout_failure_and_signature_validation():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role_lifecycle import CancelHookInvoker, InterfaceCancelContext, HookOutcome, HookSignatureError, bind_cancel_hook
async def run():
    calls = []
    class Target:
        async def cancel_run(self, context):
            calls.append(context)
            await asyncio.sleep(0.02)
    context = InterfaceCancelContext(RequestKey('s','g'),'cancel','stop','worker','run')
    invoker = CancelHookInvoker()
    hook = bind_cancel_hook(Target(),'run')
    results = await asyncio.gather(*(invoker.invoke(hook,context) for _ in range(64)))
    assert all(result.ok for result in results) and calls == [context]
    assert not invoker._flights
    assert invoker._flights.counts() == (0,1)
    assert (await invoker.invoke(hook,context)).ok
    assert calls == [context]
    class Slow:
        async def cancel_run(self, context):
            await asyncio.sleep(10)
    timeout = await CancelHookInvoker().invoke(bind_cancel_hook(Slow(),'run'),context,timeout_s=0.001)
    assert timeout.outcome is HookOutcome.TIMED_OUT
    class Broken:
        async def cancel_run(self, context):
            raise ValueError('business failure')
    failed = await CancelHookInvoker().invoke(bind_cancel_hook(Broken(),'run'),context)
    assert failed.outcome is HookOutcome.FAILED
    assert failed.detail == 'ValueError: business failure'
    class Invalid:
        def cancel_run(self,*args):
            pass
    try:
        bind_cancel_hook(Invalid(),'run')
    except HookSignatureError:
        pass
    else:
        raise AssertionError('invalid hook signature accepted')
asyncio.run(run())
''')


def test_tombstone_mark_wins_checker_race_and_errors_propagate():
    run_python(BLOCK_OLD + '''
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role_lifecycle import ActivationCancelProbe
request = RequestKey('s','g')
for cache_ms in (0,1000):
    entered,release = Event(),Event()
    def checker(key):
        entered.set()
        assert release.wait(2)
        return False
    probe = ActivationCancelProbe(checker,active_cache_ms=cache_ms)
    with ThreadPoolExecutor(max_workers=1) as pool:
        checking = pool.submit(probe,request)
        assert entered.wait(2)
        probe.mark_cancelled(request)
        release.set()
        assert checking.result(2) is True
        assert probe(request) is True
    assert len(probe) == 1

def unavailable(key):
    raise RuntimeError('control plane unavailable')
try:
    ActivationCancelProbe(unavailable)(request)
except RuntimeError as exc:
    assert str(exc) == 'control plane unavailable'
else:
    raise AssertionError('failed control-plane read treated as active')
''')


@pytest.mark.parametrize('outcome', ['error_after_acquire', 'cancel_during_callback'])
def test_native_custom_admission_preserves_sdk_context_and_physical_lease(outcome):
    run_python(BLOCK_OLD + f'''
import asyncio
import contextvars
import threading
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher

async def main():
    admission = native().RoleAdmission(running_limit=1)
    admission.open()
    limiter = admission.running_limiter
    request = RequestKey('probe-owner', {outcome!r})
    marker = contextvars.ContextVar('admission-owner')
    marker.set(object())
    expected = marker.get()
    failure = ValueError('actual SDK admission failure')
    entered, release, cancelling = asyncio.Event(), asyncio.Event(), asyncio.Event()
    physical = []
    observations = []
    loop = asyncio.get_running_loop()
    owner_thread = threading.get_ident()
    async def callback(actual):
        assert actual == request
        assert asyncio.get_running_loop() is loop
        assert threading.get_ident() == owner_thread
        assert marker.get() is expected
        lease = limiter.try_acquire(actual)
        assert lease is not None
        physical.append(lease)
        if {outcome!r} == 'error_after_acquire':
            raise failure
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelling.set()
            await release.wait()
        return lease
    dispatcher = CallbackDispatcher(loop, native().NativeDispatchPort, native().NativeCompletionPort)
    future = admission.admit_with_probe_owned(request, 'run', callback, dispatcher.port, 0.001)
    async def cancel_running():
        try:
            await asyncio.wait_for(entered.wait(), 2)
            assert future.cancel()
            await asyncio.wait_for(cancelling.wait(), 2)
            # Cancellation of the caller cannot retire an executing SDK hook.
            observations.append((admission.retained_count, admission.active_session_count,
                                 limiter.active_request_count))
        finally:
            release.set()
    observer = None
    if {outcome!r} == 'cancel_during_callback':
        observer = asyncio.create_task(cancel_running())
    try:
        await asyncio.wrap_future(future)
    except ValueError as error:
        assert {outcome!r} == 'error_after_acquire' and error is failure
    except asyncio.CancelledError:
        assert {outcome!r} == 'cancel_during_callback'
    else:
        raise AssertionError('SDK error/cancellation was lost')
    if observer is not None:
        await asyncio.wait_for(observer, 2)
        assert observations == [(1, 1, 1)], observations
    deadline = loop.time() + 2
    while admission.retained_count:
        assert loop.time() < deadline, 'native physical admission did not retire'
        await asyncio.sleep(0.001)
    assert len(physical) == 1 and physical[0]._released
    assert admission.active_session_count == limiter.active_request_count == 0
    assert admission.pending_count == 0
    admission.close_admission()
    admission.mark_stopped()
    await dispatcher.close()
asyncio.run(asyncio.wait_for(main(), 5))
''')


@pytest.mark.parametrize('acquire', [False, True])
@pytest.mark.parametrize('foreign_return', [False, True])
def test_custom_admission_ignores_return_value_and_adopts_actual_limiter_lease(acquire, foreign_return):
    run_python(BLOCK_OLD + f'''
import asyncio
import json
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher

async def main():
    admission = native().RoleAdmission(running_limit=1)
    admission.open()
    limiter = admission.running_limiter
    request = RequestKey('custom-return', 'ignored')
    leases = []
    other = native().RequestCountLimiter(1, count_sessions=False)
    foreign = other.try_acquire(RequestKey('foreign', 'lease'))
    async def callback(actual):
        assert actual == request
        if {acquire!r}:
            leases.append(limiter.try_acquire(actual))
        return foreign if {foreign_return!r} else object()  # Original discards either value.
    dispatcher = CallbackDispatcher(asyncio.get_running_loop(), native().NativeDispatchPort, native().NativeCompletionPort)
    future = admission.admit_with_probe_owned(request, 'run', callback, dispatcher.port)
    grant = (await asyncio.wrap_future(future))
    assert admission.retained_count == admission.active_session_count == 1
    assert limiter.active_request_count == int({acquire!r})
    assert admission.release(request, grant['generation'])
    assert admission.retained_count == admission.active_session_count == 0
    assert limiter.active_request_count == 0
    if leases:
        assert leases[0]._released
    assert not foreign._released and other.active_request_count == 1
    foreign.release()
    admission.close_admission()
    admission.mark_stopped()
    await dispatcher.close()
asyncio.run(asyncio.wait_for(main(), 3))
''')


def test_native_request_arguments_and_views_use_one_typed_class():
    run_python(BLOCK_OLD + '''
import asyncio, json
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
async def main():
    request = RequestKey('session-雪', 'call-"\\\\')
    fields = request.as_dict()
    assert fields == json.loads(request.to_json())
    fields['gc_id'] = 'edited snapshot'
    assert request.gc_id != fields['gc_id']
    admission = native().RoleAdmission(2, -1, True)
    try:
        admission.admit_owned(request.to_json(), 'graph')
    except TypeError:
        pass
    else:
        raise AssertionError('same-process JSON request compatibility was retained')
    assert admission.retained_count == admission.active_session_count == 0
    reservation = admission.admit_owned(request, 'graph')
    grant = await asyncio.wrap_future(reservation)
    assert isinstance(grant, dict)
    admission.commit_context(request, grant['generation'])
    requests = admission.request_keys(request.session_id)
    assert requests == [request] and type(requests[0]) is RequestKey
    later = RequestKey(request.session_id, 'later')
    assert admission.prior_requests(later) == [request]
    assert admission.context_committed(request)
    assert admission.release(request, grant['generation'])
    assert admission.request_keys(request.session_id) == []
    assert admission.retained_count == admission.active_session_count == 0
asyncio.run(main())
''')


def test_native_cancel_cache_callback_preserves_identity_thread_and_original_error():
    run_python(BLOCK_OLD + '''
import asyncio, threading
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.control_flow.sdk.role_lifecycle import ActivationCancelProbe
async def main():
    request = RequestKey('session', 'reentrant-checker')
    failure = ValueError('actual checker error')
    calls = []
    owner = threading.get_ident()
    loop = asyncio.get_running_loop()
    def checker(actual):
        assert actual is request
        assert threading.get_ident() == owner and asyncio.get_running_loop() is loop
        calls.append(actual)
        if len(calls) == 1:
            raise failure
        # A real callback can reenter the native tombstone table; no native
        # mutex may be held during its invocation.
        probe.mark_cancelled(actual)
        return False
    probe = ActivationCancelProbe(checker)
    try:
        probe(request)
    except ValueError as error:
        assert error is failure
    else:
        raise AssertionError('checker failure was cached or replaced')
    assert probe(request) is True
    assert probe(request) is True
    assert calls == [request, request]
asyncio.run(main())
''')


@pytest.mark.parametrize('kind', ['sync', 'async_generator', 'mutated_callable'])
def test_custom_admission_requires_actual_async_callback_at_binding_and_dispatch(kind):
    run_python(BLOCK_OLD + f'''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher

async def main():
    admission = native().RoleAdmission(running_limit=1)
    admission.open()
    dispatcher = CallbackDispatcher(asyncio.get_running_loop(), native().NativeDispatchPort,
                                    native().NativeCompletionPort)
    calls = []
    def sync_callback(request):
        calls.append(request)
    async def stream_callback(request):
        calls.append(request)
        yield None
    class Callback:
        async def __call__(self, request):
            calls.append(request)
    callback = (sync_callback if {kind!r} == 'sync' else stream_callback
                if {kind!r} == 'async_generator' else Callback())
    try:
        if {kind!r} == 'mutated_callable':
            future = admission.admit_with_probe_owned(RequestKey('async-contract', {kind!r}),
                                                     'run', callback, dispatcher.port)
            Callback.__call__ = lambda self, request: sync_callback(request)
            try:
                await asyncio.wrap_future(future)
            except TypeError as error:
                assert 'requires an async business hook' in str(error)
            else:
                raise AssertionError('dispatch accepted a mutated sync admission callback')
        else:
            try:
                admission.admit_with_probe_owned(RequestKey('async-contract', {kind!r}),
                                                'run', callback, dispatcher.port)
            except TypeError as error:
                assert 'requires an async business hook' in str(error)
            else:
                raise AssertionError('binding accepted a non-coroutine admission callback')
        assert not calls
        assert admission.retained_count == admission.active_session_count == 0
        assert admission.active_request_count == admission.pending_count == 0
    finally:
        admission.close_admission()
        admission.mark_stopped()
        await dispatcher.close()
asyncio.run(asyncio.wait_for(main(), 3))
''')


def test_custom_admission_cancelled_before_dispatch_never_calls_business():
    run_python(BLOCK_OLD + '''
import asyncio
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher

async def main():
    admission = native().RoleAdmission(running_limit=1)
    admission.open()
    loop = asyncio.get_running_loop()
    dispatcher = CallbackDispatcher(loop, native().NativeDispatchPort, native().NativeCompletionPort)
    calls = []
    async def callback(request):
        calls.append(request)
        return admission.running_limiter.try_acquire(request)
    future = admission.admit_with_probe_owned(RequestKey('queued', 'cancel'), 'run', callback,
                                             dispatcher.port)
    assert future.cancel()
    try:
        await asyncio.wrap_future(future)
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError('queued admission ignored cancellation')
    deadline = loop.time() + 2
    while admission.retained_count:
        assert loop.time() < deadline
        await asyncio.sleep(0.001)
    assert not calls
    assert admission.active_request_count == admission.active_session_count == admission.pending_count == 0
    admission.close_admission()
    admission.mark_stopped()
    await dispatcher.close()
asyncio.run(asyncio.wait_for(main(), 3))
''')
