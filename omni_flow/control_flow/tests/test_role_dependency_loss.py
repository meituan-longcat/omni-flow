"""A lost backing service closes admission before draining compute callbacks."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
from omni_flow.control_flow.sdk.role import RoleImpl


# Failure ordering is now exercised by native roles::shutdown::close_tests;
# the SDK no longer implements a Python engine/discovery shutdown sequencer.

def test_native_dependency_binding_preserves_actual_override_checks():
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    calls = []
    manager = object.__new__(NativeDataFlowManager)
    manager._native_client = SimpleNamespace(export_native_service=lambda: calls.append(True) or 'native')
    assert manager.native_dependency_service() == 'native'
    async def custom():
        return False
    manager.wait_disconnect_async = custom
    with pytest.raises(TypeError, match='requires native dependency observation'):
        manager.native_dependency_service()
    assert calls == [True]


@pytest.mark.asyncio
async def test_dependency_observer_rejects_python_wait_callback():
    from omni_flow.control_flow import native
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
    module = native()
    dispatcher = CallbackDispatcher(asyncio.get_running_loop(), module.NativeDispatchPort,
                                    module.NativeCompletionPort)
    async def callback():
        raise AssertionError('Python dependency observation must never run')
    try:
        with pytest.raises(TypeError):
            module.watch_role_dependency(dispatcher.port, callback, callback, 1.0)
    finally:
        await dispatcher.close()


@pytest.mark.parametrize('lost,cleanup_error,hang,closed_dispatcher', [(False, False, False, False), (True, False, False, False), (True, True, False, False), (True, False, True, False), (True, False, False, True)])
def test_native_dependency_owner_exits_only_on_confirmed_loss(lost, cleanup_error, hang, closed_dispatcher):
    import os
    import subprocess
    import sys
    script = f'''
import asyncio, socket, tempfile, threading
import omni_flow_data_flow_v2_native as mm
from omni_flow.control_flow import native
from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, wrap_future
async def main():
    module = native()
    dispatcher = CallbackDispatcher(asyncio.get_running_loop(), module.NativeDispatchPort,
                                    module.NativeCompletionPort)
    directory = tempfile.TemporaryDirectory()
    path = directory.name + '/mm'
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path + '.owner')
    listener.listen()
    release = threading.Event()
    def peer():
        connection, _ = listener.accept()
        with connection:
            connection.sendall(b'{{"status":"ok","data":{{"owner":{{"epoch":1,"id":1}},"endpoint":"test-mm","wire_revision":1}}}}\\n')
            release.wait(10)
    thread = threading.Thread(target=peer)
    thread.start()
    client = mm.Client(path)
    async def cleanup():
        print('withdraw-and-drain', flush=True)
        await asyncio.sleep(0)
        if {hang!r}:
            await asyncio.Event().wait()
        if {cleanup_error!r}:
            raise RuntimeError('cleanup RPC failed')
    business = CallbackDispatcher(asyncio.get_running_loop(), module.NativeDispatchPort, module.NativeCompletionPort)
    shutdown, admission = module.RoleShutdown(), module.RoleAdmission()
    admission.open()
    plan = module.RoleClosePlan(shutdown, admission, module.RequestResourceCoordinator(), cleanup, business, lambda: None)
    watch = module.watch_role_dependency(dispatcher.port, client.export_native_service(), lambda: plan, 1.0)
    if {closed_dispatcher!r}:
        await dispatcher.close()
    if {lost!r}:
        release.set()
    else:
        client.close()
        release.set()
    await wrap_future(watch)
    await dispatcher.close()
    await business.close()
    thread.join(timeout=5)
    listener.close()
    directory.cleanup()
    print('normal-close', flush=True)
asyncio.run(main())
'''
    result = subprocess.run([sys.executable, '-c', script], env=os.environ.copy(),
                            text=True, capture_output=True, timeout=20)
    assert result.returncode == (70 if lost else 0), result.stderr
    assert ('withdraw-and-drain' in result.stdout) is (lost and not closed_dispatcher)
    assert ('normal-close' in result.stdout) is not lost
    assert ('Role dependency loss confirmed' in result.stderr) is lost
    assert ('exit_code=70' in result.stderr) is lost


@pytest.mark.asyncio
@pytest.mark.parametrize('local_close', [False, True])
async def test_native_mm_disconnect_uses_original_owner_socket(tmp_path, local_close):
    import socket
    import omni_flow_data_flow_v2_native as mm
    from omni_flow.utils.native_runtime.asyncio import call_native
    path = str(tmp_path / 'mm')
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path + '.owner')
    listener.listen()
    release = threading.Event()
    def serve_owner():
        connection, _ = listener.accept()
        with connection:
            connection.sendall(b'{"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":1}}\n')
            release.wait(5)
    thread = threading.Thread(target=serve_owner)
    thread.start()
    client = mm.Client(path)
    try:
        observation = asyncio.create_task(call_native(client.wait_disconnect_async,
                                                      mm.NativeCompletionPort))
        await asyncio.sleep(0.02)
        assert not observation.done()
        if local_close:
            client.close()
        else:
            release.set()
        assert await asyncio.wait_for(observation, 2) is (not local_close)
    finally:
        client.close()
        release.set()
        thread.join(timeout=5)
        listener.close()


def test_service_dependency_requires_explicit_async_contract():
    role = SimpleNamespace(memory_manager=SimpleNamespace(), _native_physical_resources=True)
    with pytest.raises(AttributeError, match='native_dependency_service'):
        RoleImpl._watch_memory_manager(role)


@pytest.mark.parametrize('local_close', [False, True])
def test_role_watch_real_mm_death_and_normal_close(local_close):
    import os
    import signal
    import socket
    import struct
    import subprocess
    import sys
    from omni_flow.data_flow.tests.native_python import test_native_client as base
    with base.fixture() as (_, config):
        # SO_PEERCRED identifies only this fixture's private daemon, never a
        # global process scan or a pre-existing shared service.
        with socket.socket(socket.AF_UNIX) as probe:
            probe.connect(config['socket'] + '.owner')
            daemon_pid, _, _ = struct.unpack('3i', probe.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        script = f'''
import asyncio, threading
from types import SimpleNamespace
import omni_flow_data_flow_v2_native as mm
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.utils.native_runtime.asyncio import call_native, wrap_future
class Service(RoleImpl):
    def __init__(self, loop):
        self.client = mm.Client({config['socket']!r})
        self._native_physical_resources = True
        self.memory_manager = SimpleNamespace(native_dependency_service=self.client.export_native_service)
        self.resource_config = {{'resources': {{'ray': {{'restart_termination_timeout_seconds': 2}}}}}}
        self.http_server = SimpleNamespace(worker_loop=loop)
        from omni_flow.control_flow import native
        self._admission = native().RoleAdmission()
        self._admission.open()
        from omni_flow.control_flow import native
        self._shutdown = native().RoleShutdown()
        self._engine_lock = threading.Lock()
        self._engines = {{}}
    def _capture_native_close_plan(self):
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher
        module = native()
        self.business = CallbackDispatcher(asyncio.get_running_loop(), module.NativeDispatchPort, module.NativeCompletionPort)
        return module.RoleClosePlan(self._shutdown, self._admission, module.RequestResourceCoordinator(),
            self._stop_backend_before_infrastructure, self.business, lambda: None)
    async def _stop_backend_before_infrastructure(self):
        assert self._admission.status == 'stopping'
        print('backend-closed', flush=True)
async def main():
    role = Service(asyncio.get_running_loop())
    role._watch_memory_manager()
    print('watch-started', flush=True)
    if {local_close!r}:
        role.client.close()
        await wrap_future(role._memory_manager_watch)
        await role._memory_manager_dispatcher.close()
        import weakref, gc
        reference = weakref.ref(role)
        del role
        gc.collect()
        assert reference() is None, 'normal MM close retained the Role'
        print('normal-close', flush=True)
    else:
        await asyncio.Event().wait()
asyncio.run(main())
'''
        child = subprocess.Popen([sys.executable, '-c', script], env=os.environ.copy(),
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            import select
            assert select.select([child.stdout], [], [], 15)[0], 'Role watch startup timed out'
            assert child.stdout.readline().strip() == 'watch-started'
            if not local_close:
                os.kill(daemon_pid, signal.SIGKILL)
            stdout, stderr = child.communicate(timeout=15)
            assert child.returncode == (0 if local_close else 70), stderr
            if local_close:
                assert 'normal-close' in stdout
                assert 'closed-admission' not in stdout
            else:
                assert stdout.splitlines() == ['backend-closed']
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)


@pytest.mark.asyncio
async def test_cancelled_observation_releases_duplicate_fd_after_original_owner_close(tmp_path):
    import gc
    import os
    import socket
    import omni_flow_data_flow_v2_native as mm
    from omni_flow.utils.native_runtime.asyncio import call_native
    async def cycle(index):
        path = str(tmp_path / f'mm-{index}')
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(path + '.owner')
        listener.listen()
        release = threading.Event()
        def peer():
            connection, _ = listener.accept()
            with connection:
                connection.sendall(b'{"status":"ok","data":{"owner":{"epoch":1,"id":1},"endpoint":"test-mm","wire_revision":1}}\n')
                release.wait(5)
        thread = threading.Thread(target=peer)
        thread.start()
        client = mm.Client(path)
        observation = asyncio.create_task(call_native(client.wait_disconnect_async, mm.NativeCompletionPort))
        try:
            await asyncio.sleep(0.01)
            observation.cancel()
            with pytest.raises(asyncio.CancelledError):
                await observation
        finally:
            client.close()
            release.set()
            thread.join(timeout=5)
            listener.close()
        del observation, client
        gc.collect()
        await asyncio.sleep(0.02)
    # Warm the process-owned native runtimes before measuring descriptors.
    await cycle(0)
    await cycle(1)
    baseline = len(os.listdir('/proc/self/fd'))
    for index in range(2, 10):
        await cycle(index)
    for _ in range(100):
        if len(os.listdir('/proc/self/fd')) <= baseline:
            break
        await asyncio.sleep(0.01)
    assert len(os.listdir('/proc/self/fd')) <= baseline
