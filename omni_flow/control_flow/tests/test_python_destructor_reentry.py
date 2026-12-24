"""SDK owners release replaced Python objects outside native state locks."""
from test_python_roles import BLOCK_OLD, run_python


def test_shutdown_retry_releases_previous_future_after_publishing_new_owner():
    run_python(BLOCK_OLD + '''
import weakref
from omni_flow.control_flow import native
owner = native().RoleShutdown()
generation, won, flight = owner.claim()
owner.complete(generation, ValueError('retry'))
observed = []
previous = weakref.ref(flight, lambda _: observed.append(owner.claim()))
del flight
generation, won, retry = owner.claim()
assert previous() is None
assert won and generation == 2
assert observed == [(generation, False, retry)]
owner.complete(generation)
assert retry.result(1) is None
''')


def test_recursive_session_factory_releases_replaced_value_outside_data_lock():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow import native
manager = native().SessionLockManager()
observed = []
replacement = object()
class Inner:
    def __del__(self):
        # Supplying a factory selects the persistent data cell. cls=None is
        # an empty lock handle and would not reenter the replaced cell's mutex.
        observed.append(manager.get_session_lock('session', 'job', Inner).instance)
def outer_factory():
    inner = manager.get_session_lock('session', 'job', Inner)
    assert isinstance(inner.instance, Inner)
    del inner
    return replacement
handle = manager.get_session_lock('session', 'job', outer_factory)
assert handle.instance is replacement
assert observed == [replacement]
assert manager.get_session_lock('session', 'job', Inner).instance is replacement
''')


def test_verification_failure_replacement_releases_exception_outside_failure_lock():
    run_python(BLOCK_OLD + '''
from omni_flow.control_flow import native
owner = native().EndpointVerification()
won, flight, attempt = owner.begin({
    'role': 'worker', 'instance_id': 'instance', 'boot_id': 'boot',
    'ip': '127.0.0.1', 'port': 1, 'ipc_path': '', 'dp_idx': None,
})
assert won
observed = []
replacement = RuntimeError('replacement')
class InitialError(Exception):
    def __del__(self):
        try:
            attempt.raise_error('missing failure')
        except BaseException as actual:
            observed.append(actual)
initial = InitialError('initial')
owner.fail(attempt, initial)
assert not flight.result(1)['ok']
del initial
owner.fail(attempt, replacement)
assert observed == [replacement]
''')


def test_resource_claim_releases_previous_future_after_publishing_replacement():
    run_python(BLOCK_OLD + '''
import asyncio
async def main():
    import concurrent.futures, weakref
    import asyncio
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
    from omni_flow.control_flow import native
    from omni_flow.control_flow.sdk.protocol import RequestKey
    binding = CallbackDispatcher(asyncio.get_running_loop(), native().NativeDispatchPort, native().NativeCompletionPort)
    async def released_resource(*args): pass
    coordinator = native().RequestResourceCoordinator()
    coordinator.set_async_callbacks(binding.port, released_resource, released_resource, released_resource)
    owner = native().ResourceCompatibility(coordinator)
    gate = native().RequestResourceReleaseGate(RequestKey('resource-reentry', 'call'))
    first, won = owner.claim(gate, False)
    assert won
    first.set_result(None)
    observed = []
    def released(_):
        # The current flight getter and claim both reenter the same native gate.
        observed.append((gate.current_flight, owner.claim(gate, False)))
    previous = weakref.ref(first, released)
    del first
    original = concurrent.futures.Future
    class CompletedFuture(original):
        def __init__(self):
            super().__init__()
            self.set_result(None)
    # Completing the replacement synchronously prunes the cache's old owner.
    # The gate then owns the previous Future's final reference at replacement.
    concurrent.futures.Future = CompletedFuture
    try:
        replacement, won = owner.claim(gate, True)
    finally:
        concurrent.futures.Future = original
    assert won and replacement.done()
    assert previous() is None
    assert observed == [(replacement, (replacement, False))]
    assert gate.current_flight is replacement
    await asyncio.wait_for(asyncio.wrap_future(coordinator.finish_all_generations()), 3)
    coordinator.close()
    await binding.close()
asyncio.run(main())
''')
