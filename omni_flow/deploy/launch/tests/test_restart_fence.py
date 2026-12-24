import importlib
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ._loader import load_launch_module

launch = load_launch_module()
fence = importlib.import_module('omni_flow.deploy.launch.process_fence')


def actor(name, node, events=None):
    handle = SimpleNamespace(_actor_id=SimpleNamespace(hex=lambda: name),
                             _omni_deploy_owner=(node, name * 32))
    if events is not None:
        handle.stop = lambda: events.append(('stop', name))
    return handle


def fake_capture(events, fail_drain=None):
    class _Fence:
        def __init__(self, tokens):
            self.tokens = tuple(tokens)
            events.append(('capture', self.tokens))

        def drain(self, timeout):
            events.append(('drain', self.tokens))
            if fail_drain is not None and fail_drain():
                raise TimeoutError('physical exit pending')

    return _Fence


def test_capture_precedes_all_signals_and_original_receipts_precede_guard_release(monkeypatch):
    events = []
    actors = [actor('a', 'local-node', events), actor('b', 'local-node', events)]
    monkeypatch.setattr(fence, '_capture_local_fence', fake_capture(events))
    fence.terminate_actors(actors)
    assert events == [
        ('capture', ('a' * 32, 'b' * 32)),
        ('stop', 'a'),
        ('stop', 'b'),
        ('drain', ('a' * 32, 'b' * 32)),
    ]
    assert all(not a._omni_deploy_fences for a in actors)


def test_unterminated_actor_retains_captured_fence_handles(monkeypatch):
    events = []
    monkeypatch.setattr(fence, '_capture_local_fence', fake_capture(events, fail_drain=lambda: True))
    original = actor('a', 'local-node', events)
    with pytest.raises(TimeoutError, match='physical exit pending'):
        fence.terminate_actors([original], timeout=0.001)
    assert original._omni_deploy_fences
    assert events[0][0] == 'capture'
    assert events[1] == ('stop', 'a')


def test_failed_physical_wait_reuses_original_guard_on_retry(monkeypatch):
    events = []
    fail = [True]
    monkeypatch.setattr(fence, '_capture_local_fence', fake_capture(events, fail_drain=lambda: fail[0]))
    original = actor('a', 'local-node', events)
    with pytest.raises(TimeoutError, match='physical exit pending'):
        fence.terminate_actors([original])
    retained = original._omni_deploy_fences
    assert retained
    fail[0] = False
    fence.terminate_actors([original])
    assert sum(e[0] == 'capture' for e in events) == 1
    assert not original._omni_deploy_fences


@pytest.mark.parametrize('mm_failure', [False, True])
@pytest.mark.parametrize('drain_failure', [False, True])
def test_restart_requires_complete_old_group_drain(monkeypatch, mm_failure, drain_failure):
    events = []
    def terminate(actors, timeout):
        events.append(('stop', list(actors)))
        if drain_failure:
            raise TimeoutError('node-b unreachable')
    def restart_group(mm_inventory, role_inventory):
        events.append('launch')
        return ['new-mm'], ['new-a', 'new-b'], {'a': ['new-a'], 'b': ['new-b']}
    def restart_roles(inventory):
        events.append('launch')
        return {'a': ['new-a'], 'b': ['new-b']}
    monkeypatch.setattr(launch, 'terminate_actors', terminate)
    monitor = launch.GroupRestartMonitor('group', ['mm'], ['a', 'b'], restart_group, restart_roles)
    monitor.register_role_actors('a', ['a'])
    monitor.register_role_actors('b', ['b'])
    (monitor._restart_group if mm_failure else monitor._restart_roles)()
    assert events[0] == ('stop', ['a', 'b'])
    if mm_failure and not drain_failure:
        assert events[1] == ('stop', ['mm'])
    if drain_failure:
        assert events == [('stop', ['a', 'b'])]
    assert ('launch' in events) is not drain_failure
    if not drain_failure:
        assert monitor._role_actors == ['new-a', 'new-b']
        assert monitor._mm_actors == (['new-mm'] if mm_failure else ['mm'])


def test_local_process_fence_kills_only_owned_subprocesses():
    env = dict(os.environ)
    token = fence.prepare_owner(env)
    owned = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], env=env)
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    try:
        assert fence._drain_local([token], 5)
        owned.wait(timeout=5)
        assert unrelated.poll() is None
    finally:
        for process in (owned, unrelated):
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


def test_partial_restart_is_drained_before_next_launch(monkeypatch):
    events = []
    attempts = 0
    def terminate(actors, timeout):
        events.append(('stop', list(actors)))
    def restart(inventory):
        nonlocal attempts
        attempts += 1
        events.append(('launch', attempts))
        if attempts == 1:
            inventory.append('partial')
            raise RuntimeError('second node failed during startup')
        return {'all': ['new-a', 'new-b']}
    monkeypatch.setattr(launch, 'terminate_actors', terminate)
    monitor = launch.GroupRestartMonitor('group', ['mm'], ['old-a', 'old-b'], None, restart)
    monitor._restart_roles()
    assert monitor._attempt_actors == ['partial']
    monitor._restart_roles()
    assert events == [('stop', ['old-a', 'old-b']), ('launch', 1),
                      ('stop', ['old-a', 'old-b', 'partial']), ('launch', 2)]
    assert monitor._attempt_actors == []


def test_member_failure_threshold_requires_window_and_resets_on_recovery(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(launch.time, 'monotonic', lambda: now[0])
    monitor = launch.GroupRestartMonitor('g', [], [], None, None,
                                         failure_threshold=2, failure_window=10)
    assert not monitor._failure_confirmed('a', False)
    now[0] = 5
    assert not monitor._failure_confirmed('a', False)
    now[0] = 10
    assert not monitor._failure_confirmed('b', False)
    assert monitor._failure_confirmed('a', False)
    assert not monitor._failure_confirmed('a', True)
    assert not monitor._failure_confirmed('a', False)
    now[0] = 20
    assert monitor._failure_confirmed('a', False)


def test_role_restart_quarantine_error_escalates_to_full_group_restart(monkeypatch):
    events = []

    def terminate(actors, timeout):
        events.append(('stop', list(actors)))

    def restart_roles(inventory):
        events.append('restart_roles')
        inventory.append('partial-role')
        raise RuntimeError('physical allocation quarantined: slot arena Quarantined')

    def restart_group(mm_inventory, role_inventory):
        events.append(('restart_group', list(mm_inventory), list(role_inventory)))
        return ['new-mm'], ['new-a'], {'a': ['new-a']}

    monkeypatch.setattr(launch, 'terminate_actors', terminate)
    monitor = launch.GroupRestartMonitor('group', ['mm'], ['old-a'], restart_group, restart_roles)
    monitor.register_role_actors('a', ['old-a'])
    monitor._restart_roles()
    assert events[0] == ('stop', ['old-a'])
    assert events[1] == 'restart_roles'
    assert ('stop', ['partial-role']) in events
    assert ('stop', ['mm']) in events
    assert monitor._mm_actors == ['new-mm']
    assert monitor._role_actors == ['new-a']


@pytest.mark.parametrize('reply,expected', [(False, False), (True, True)])
def test_live_actor_honors_is_alive_reply(reply, expected):
    calls = []
    a = actor('a', 'n')
    a.is_alive = lambda: calls.append('probe') or reply
    monitor = launch.GroupRestartMonitor('g', [], [], None, None)
    assert monitor._is_actor_alive(a) is expected
    assert calls == ['probe']


@pytest.mark.parametrize('kwargs', [{'check_interval': 0}, {'probe_timeout': float('nan')},
    {'failure_window': float('inf')}, {'failure_threshold': 0}, {'failure_threshold': 1.5}])
def test_failure_configuration_rejects_unbounded_or_invalid_values(kwargs):
    with pytest.raises(ValueError):
        launch.GroupRestartMonitor('g', [], [], None, None, **kwargs)


def test_mm_probe_false_and_transient_exception_use_same_confirmation(monkeypatch):
    now = [0.0]
    replies = iter([False, True, RuntimeError('temporary disconnect'), False])
    def ping():
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply
    mm = SimpleNamespace(ping=ping)
    monkeypatch.setattr(launch.time, 'monotonic', lambda: now[0])
    monitor = launch.GroupRestartMonitor('g', [mm], [], None, None)
    assert monitor._is_mm_alive()
    now[0] = 10
    assert monitor._is_mm_alive()
    assert not monitor._failures
    now[0] = 20
    assert monitor._is_mm_alive()
    now[0] = 30
    assert not monitor._is_mm_alive()


def test_native_capture_survives_loss_of_process_environment_identity():
    from omni_flow.control_flow._native import NativeProcessFence
    env = dict(os.environ)
    token = fence.prepare_owner(env)
    child = subprocess.Popen([sys.executable, '-u', '-c', r'''
import ctypes,time
libc=ctypes.CDLL(None)
pointers=ctypes.POINTER(ctypes.c_void_p).in_dll(libc,'environ')
print('ready',flush=True)
input()
index=0
while pointers[index]:
    value=ctypes.string_at(pointers[index])
    if value.startswith(b'OMNI_FLOW_DEPLOY_PROCESS_OWNER='):
        ctypes.memset(pointers[index],ord('x'),len(value))
    index+=1
print('identity gone',flush=True)
time.sleep(60)
'''], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == 'ready'
        original = NativeProcessFence([token])
        child.stdin.write('\n'); child.stdin.flush()
        assert child.stdout.readline().strip() == 'identity gone'
        with open(f'/proc/{child.pid}/environ', 'rb') as stream:
            assert token.encode() not in stream.read()
        original.drain(5)
        assert child.wait(timeout=5) < 0
        original.drain(5)  # repeated observation of the same owner is harmless
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=5)
        child.stdin.close(); child.stdout.close()
