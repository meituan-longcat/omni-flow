"""Startup reader identity/coverage on the original native Client, not MM proof."""
from pathlib import Path
import subprocess

import pytest
import torch

import test_native_client as base
from test_native_parent_workspace import manager_for
from test_native_prepared_outputs import configure
from omni_flow.data_flow.client.resources import DataFlowV2Resources


def test_two_host_resources_do_not_install_an_empty_cuda_provider():
    with base.kv_fixture(configure=configure) as (client, _):
        first, second = manager_for(client), manager_for(client)
        assert first._native_cuda_streams is second._native_cuda_streams is None
        assert client.cuda_streams([]) is None
        assert first._streams() == second._streams() == '{}'
        first.close_resources()
        second.close_resources()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires actual CUDA current-stream ABI')
def test_gpu_resources_reuse_original_provider_and_reject_device_expansion(tmp_path):
    native = base.native
    with base.kv_fixture(configure=configure) as (client, _):
        original = native.NativeCudaStreams(str(Path(torch.__file__).parent / 'lib/libtorch_cuda.so'), [0])
        client.bind_cuda_streams(original)
        pools = {'cuda:0': dict(weight='cpu', tmp='prepared_outputs')}
        first = DataFlowV2Resources(client, pools, model='reader-contract', revision='v1')
        second = DataFlowV2Resources(client, pools, model='reader-contract', revision='v1')
        with torch.cuda.stream(torch.cuda.Stream(device=0)):
            expected = torch.cuda.current_stream(0).cuda_stream
            assert first._native_cuda_streams.current(0) == expected
            assert second._native_cuda_streams.current(0) == expected
            assert client.cuda_streams([0]).current(0) == expected
        # Projection cannot declare any ordinal beyond original startup cover,
        # irrespective of whether another physical device happens to exist.
        with pytest.raises(ValueError, match='outside original Client'):
            client.cuda_streams([1])
        first.close_resources()
        second.close_resources()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires actual loaded Torch CUDA provider')
def test_different_actual_c_provider_cannot_replace_original_client_binding(tmp_path):
    """Compile only a C ABI identity probe when this explicit gate is run.

    The second provider never returns a stream and is never used for IO. This
    validates immutable provider identity, not CUDA/physical-fence behavior.
    """
    native = base.native
    source, library = tmp_path / 'other_stream_provider.c', tmp_path / 'other_stream_provider.so'
    source.write_text('#include <stdint.h>\nint aoti_torch_get_current_cuda_stream(int32_t device, void **stream) { return -1; }\n')
    subprocess.run(['cc', '-shared', '-fPIC', '-o', str(library), str(source)], check=True)
    with base.kv_fixture(configure=configure) as (client, _):
        client.bind_cuda_streams(native.NativeCudaStreams(
            str(Path(torch.__file__).parent / 'lib/libtorch_cuda.so'), [0]))
        other = native.NativeCudaStreams(str(library), [0])
        with pytest.raises(ValueError, match='provider binding is immutable'):
            client.bind_cuda_streams(other)
        assert client.cuda_streams([0]).current(0) == torch.cuda.current_stream(0).cuda_stream


@pytest.mark.skipif(torch.version.cuda is None, reason='requires a CUDA Torch library, no GPU IO performed')
def test_inherited_first_candidate_is_rejected_without_poisoning_fresh_client(tmp_path):
    import sys
    with base.kv_fixture(configure=configure) as (_client, config):
        code = r"""
import os,sys
import omni_flow_data_flow_v2_native as native
library,socket=sys.argv[1:]
inherited=native.NativeCudaStreams(library,[0])
pid=os.fork()
if pid==0:
    try:
        client=native.Client(socket)
        try:
            client.bind_cuda_streams(inherited)
        except ValueError as error:
            assert 'inherited across fork' in str(error),str(error)
        else:
            raise AssertionError('inherited reader accepted')
        assert client.cuda_streams([0]) is None,'failed first binding polluted original OnceLock'
        valid=native.NativeCudaStreams(library,[0])
        client.bind_cuda_streams(valid)
        assert client.cuda_streams([0]) is not None
        client.close()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
_,status=os.waitpid(pid,0)
assert os.waitstatus_to_exitcode(status)==0,status
"""
        result = subprocess.run([sys.executable, '-c', code,
            str(Path(torch.__file__).parent / 'lib/libtorch_cuda.so'), config['socket']],
            capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
