"""Shared compile policy must not depend on diffusion runtime or torch."""
import subprocess
import sys
import pytest
from omni_flow.compute_flow.utils.compile_config import CompileConfig, CompileConfigError


def test_shared_compile_import_has_no_diffusion_or_framework_side_effect():
    subprocess.run([sys.executable, '-c', '''
import sys
from omni_flow.compute_flow.utils.compile_config import CompileConfig
from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner
assert not any(name.startswith('omni_flow.compute_flow.diffusion') for name in sys.modules)
assert 'torch' not in sys.modules
assert not CUDAGraphBucketRunner(CompileConfig()).enabled
'''], check=True)


@pytest.mark.parametrize('values', [{'mode':'unknown'}, {'max_capture_bytes':True},
                                  {'max_capture_buckets':-1}, {'single_flight':1},
                                  {'mode':'cuda_graph'}, {'unknown':1}])
def test_shared_compile_policy_rejects_unsafe_configuration(values):
    with pytest.raises(CompileConfigError):
        CompileConfig.from_mapping(values)


def test_diffusion_envelope_preserves_shared_policy_and_digest():
    from omni_flow.compute_flow.diffusion.config import CompileConfig as DiffusionCompileConfig, ConfigError
    from omni_flow.compute_flow.diffusion.identity import stable_digest
    value = DiffusionCompileConfig.from_mapping({'mode':'cuda_graph', 'max_capture_buckets':3})
    assert isinstance(value, CompileConfig)
    assert value.digest == stable_digest('diffusion-v2/config', value.to_dict())
    with pytest.raises(ConfigError):
        DiffusionCompileConfig.from_mapping({'mode':'cuda_graph'})
