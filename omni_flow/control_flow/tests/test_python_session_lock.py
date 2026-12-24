"""Native locking keeps Python object identity and executes no old backend."""
from test_python_roles import BLOCK_OLD, run_python

BOOT = '''
import threading
from omni_flow.control_flow.sdk.resources import SessionLockManager
from omni_flow.control_flow.sdk.protocol import RequestKey
'''


def test_native_nonblocking_acquire_recurses_and_reports_contention():
    run_python(BLOCK_OLD + BOOT + '''
handle = SessionLockManager().get_session_lock('s', 'job', dict)
assert handle.lock.acquire(blocking=False) is True
assert handle.lock.acquire(False) is True
for _ in range(2):
    results = []
    worker = threading.Thread(target=lambda: results.append(handle.lock.acquire(False)))
    worker.start(); worker.join(2)
    assert not worker.is_alive() and results == [False]
    handle.release()
results = []
def acquire_and_release():
    results.append(handle.acquire(blocking=False))
    handle.release()
worker = threading.Thread(target=acquire_and_release)
worker.start(); worker.join(2)
assert not worker.is_alive() and results == [True]
assert handle.acquire() is True
handle.release()
''')


def test_native_acquire_matches_rlock_truth_values_and_conversion_errors():
    run_python(BLOCK_OLD + BOOT + '''
import inspect
import pytest

handle = SessionLockManager().get_session_lock('s', 'flags')
original = threading.RLock()
assert inspect.signature(handle.lock.acquire).parameters['blocking'].default is True
class IndexOnly:
    def __index__(self): raise AssertionError('blocking must not use __index__')
for flag in (False, 0, True, 1, -1, 2, None, 0.0, '', '0', [], [0], {}, object(), IndexOnly()):
    for lock in (original, handle.lock):
        assert lock.acquire(blocking=flag) is True
        assert lock.acquire(flag) is True
        lock.release()
        lock.release()
class InvalidBool:
    def __bool__(self): return 1
class ConversionError:
    def __bool__(self): raise ValueError('blocking conversion')
for invalid, error in ((InvalidBool(), TypeError), (ConversionError(), ValueError)):
    for lock in (original, handle.lock):
        with pytest.raises(error):
            lock.acquire(blocking=invalid)
assert handle.acquire() is True
assert original.acquire() is True
results = []
def probe():
    for flag in (False, 0, None, 0.0, '', [], {}):
        for lock in (original, handle.lock):
            results.append(lock.acquire(blocking=flag))
worker = threading.Thread(target=probe)
worker.start(); worker.join(2)
assert not worker.is_alive() and results == [False] * 14
original.release()
entered, acquired = threading.Event(), threading.Event()
def wait_for_lock():
    entered.set()
    assert handle.lock.acquire(blocking='0') is True
    acquired.set()
    handle.release()
worker = threading.Thread(target=wait_for_lock)
worker.start()
assert entered.wait(2) and not acquired.wait(0.02)
handle.release()
worker.join(2)
assert not worker.is_alive() and acquired.is_set()
''')


def test_native_session_data_persists_recurses_and_request_keys_are_isolated():
    run_python(BLOCK_OLD + BOOT + '''
manager = SessionLockManager()
class Data:
    def __init__(self): self.value = 0
first = manager.get_session_lock('a','b_c',Data)
with first as data:
    data.value = 7
    with manager.get_session_lock('a','b_c',Data) as nested:
        assert nested is data and nested.value == 7
with manager.get_session_lock('a_b','c',Data) as other:
    assert other is not data and other.value == 0
with manager.get_session_lock('a','b_c',Data) as again:
    assert again is data and again.value == 7
with manager.get_request_lock(RequestKey('s','one'),'job',Data) as one:
    one.value = 3
with manager.get_request_lock(RequestKey('s','two'),'job',Data) as two:
    assert two is not one and two.value == 0
with manager.get_session_lock('s','job',Data,gc_id='one') as repeated:
    assert repeated is one
assert first.session_job_key == ('session','a','b_c') and first.instance is data
assert manager.get_session_lock('s').instance is not manager.get_session_lock('s').instance
''')


def test_native_factory_failure_retries_and_factories_do_not_hold_metadata_lock():
    run_python(BLOCK_OLD + BOOT + '''
manager = SessionLockManager()
attempts = []
def factory():
    attempts.append(True)
    if len(attempts) == 1: raise ValueError('retry factory')
    return {'value':2}
try:
    manager.get_session_lock('failed',cls=factory)
except ValueError as error:
    assert str(error) == 'retry factory'
else:
    raise AssertionError('factory failure swallowed')
with manager.get_session_lock('failed',cls=factory) as data:
    assert data == {'value':2}
assert len(attempts) == 2
entered, release = threading.Event(), threading.Event()
def blocked_factory():
    entered.set()
    assert release.wait(3)
    return object()
values=[]
def create(): values.append(manager.get_session_lock('busy',cls=blocked_factory).instance)
worker = threading.Thread(target=create)
worker.start()
assert entered.wait(2)
# A different key can be initialized while the first user factory is blocked.
with manager.get_session_lock('independent',cls=dict) as data:
    assert data == {}
second = threading.Thread(target=create)
second.start()
release.set()
worker.join(3); second.join(3)
assert not worker.is_alive() and not second.is_alive()
assert len(values) == 2 and values[0] is values[1]
''')


def test_native_lock_cross_thread_release_is_checked_and_cleanup_drops_outside_locks():
    run_python(BLOCK_OLD + BOOT + '''
manager = SessionLockManager()
handle = manager.get_session_lock('s','job',dict)
handle.__enter__()
failures=[]
def release_wrong_thread():
    try: handle.release()
    except RuntimeError: failures.append(True)
worker=threading.Thread(target=release_wrong_thread)
worker.start();worker.join(2)
assert failures == [True]
handle.__exit__(None,None,None)
assert manager._session_lock_manager.cleanup_idle(0) == 0
del handle
assert manager._session_lock_manager.cleanup_idle(0) == 1
seen=[]
class ReentrantDestructor:
    def __del__(self):
        with manager.get_session_lock('from-destructor'):
            seen.append(True)
handle = manager.get_session_lock('destructor',cls=ReentrantDestructor)
del handle
manager._session_lock_manager.cleanup_idle(0)
assert seen == [True]
class Hooks(SessionLockManager):
    def _cleanup_idle_gc_contexts(self): notified.set()
notified=threading.Event(); hooks=Hooks(); hooks.session_job_clear_period_sec=0
hooks._start_session_job_cleaner()
assert notified.wait(3)
hooks._stop_session_job_cleaner()
''')
