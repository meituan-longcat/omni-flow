"""Real MM cleanup and compute admission meet through the original native ABI.

Each case uses a separate process/private MM. The poison case intentionally
retains its original Unknown lease and MM request until process/fixture teardown;
that isolation is not a successful resource drain or an admission ACK.
"""
import argparse
import asyncio
import gc
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest


@pytest.mark.parametrize('mode', ['normal', 'retry', 'poison'])
def test_control_release_uses_original_admission_across_extensions(mode, tmp_path):
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
        '--case', mode, '--work', str(tmp_path)], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=90)
    except BaseException:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
        raise
    assert process.returncode == 0, (stdout, stderr)
    report = json.loads(next(line for line in stdout.splitlines() if line.startswith('{"case":')))
    assert report['case'] == mode
    assert report['physical_cleanup'] == (mode != 'poison')
    assert report['lease_released'] == (mode != 'poison')
    assert report['unknown_retained_until_fixture_exit'] == (mode == 'poison')


async def exercise(mode, work, client, harness):
    import torch
    import omni_flow_data_flow_v2_native as data
    from native_cleanup_fixture import native_cleanup_manager
    from omni_flow.control_flow import native
    from omni_flow.control_flow.sdk.protocol import RequestKey
    from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native

    manager, resources = native_cleanup_manager(client, data)
    control = native()
    coordinator = control.RequestResourceCoordinator()
    active = control.ActiveCancelInterfaces('worker')
    binding = CallbackDispatcher(asyncio.get_running_loop(), control.NativeDispatchPort,
                                 control.NativeCompletionPort)
    admission = data.NativeGenerateAdmission()
    admission.bind_transport(f'ipc://{work}/input', f'ipc://{work}/output', 4, True, 1)
    lease = admission.try_acquire('s', 'g')
    assert lease is not None
    lease.adopt()
    owner = control.RoleLifecycle(manager, coordinator, active, binding.port,
                                  compute_service=admission.release_service())
    request = await call_native(client.begin_request_async, data.NativeCompletionPort,
                                name='g', session='s')
    outputs = await call_native(resources.create_outputs_async, data.NativeCompletionPort,
        request=request, names=['actual'], specs_json='[{"dtype":"u8","shape":[8]}]', device_name='cpu')
    tensor = torch.utils.dlpack.from_dlpack(outputs[0].dlpack()) if mode == 'retry' else None
    if tensor is not None:
        tensor.fill_(37)
    initial_bytes = harness.call(client, 'health')['tmp_used_bytes']
    assert initial_bytes > 0

    async def release():
        await call_native(owner.release_request_async, control.NativeCompletionPort,
                          request=RequestKey('s', 'g'))

    try:
        if mode == 'poison':
            admission.poison(lease)
            admission.backend_done(lease, True)
            with pytest.raises(RuntimeError, match='unconfirmed'):
                await release()
            assert lease.poisoned and not lease.released and not lease.framework_resources_released
            assert client.cleanup_request_id('g', 's') == request
            assert harness.call(client, 'health')['tmp_used_bytes'] == initial_bytes
            assert admission.try_acquire('s', 'next') is None
            # No Finish, release ticket completion, or force-free follows this
            # assertion. The private process/MM fixture is the isolation unit.
            return dict(case=mode, physical_cleanup=False, lease_released=False,
                        unknown_retained_until_fixture_exit=True)

        operation = asyncio.create_task(release())
        await asyncio.sleep(0.02)
        assert not operation.done() and not lease.released
        assert harness.call(client, 'health')['tmp_used_bytes'] == initial_bytes
        admission.backend_done(lease, True)
        if mode == 'retry':
            # The actual native grant's exported view prevents physical cleanup.
            with pytest.raises(RuntimeError, match='live views'):
                await operation
            assert not lease.released and not lease.framework_resources_released
            assert admission.try_acquire('s', 'next') is None
            assert client.cleanup_request_id('g', 's') == request
            assert harness.call(client, 'health')['tmp_used_bytes'] == initial_bytes
            tensor = None
            gc.collect()
            await release()
        else:
            await operation
        assert lease.released and lease.framework_resources_released
        assert harness.call(client, 'health')['tmp_used_bytes'] == 0
        # Idle resource cleanup does not stand in for terminal named-request
        # retirement; finalize joins the original native request separately.
        assert client.cleanup_request_id('g', 's') == request
        await call_native(owner.finalize_async, control.NativeCompletionPort,
                          request=RequestKey('s', 'g'), origin=False)
        assert client.cleanup_request_id('g', 's') is None
        await call_native(resources.close_async, data.NativeCompletionPort, streams_json='{}')
        successor = admission.try_acquire('s', 'next')
        assert successor is not None
        del successor
        return dict(case=mode, physical_cleanup=True, lease_released=True,
                    unknown_retained_until_fixture_exit=False)
    finally:
        # This closes transport/observer infrastructure, not the poisoned MM
        # lease. A poison result remains unreleased before fixture/process exit.
        await call_native(admission.close_async, data.NativeCompletionPort)
        await binding.close()
        coordinator.close()
        if mode == 'poison':
            assert lease.poisoned and not lease.released and not lease.framework_resources_released
            assert client.cleanup_request_id('g', 's') == request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=['normal', 'retry', 'poison'], required=True)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    helpers = Path(__file__).resolve().parents[5] / 'omni_flow/data_flow/tests/native_python'
    sys.path.insert(0, str(helpers))
    import test_native_client as harness
    from test_native_grants import configure
    if harness.native is None or harness.daemon_binary is None:
        raise RuntimeError('set OMNI_FLOW_V2_DAEMON and bind the actual native extension before this integration test')
    with harness.fixture(configure=configure) as (client, _):
        report = asyncio.run(exercise(args.case, args.work, client, harness))
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
