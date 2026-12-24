"""Real graph replay with eager request-local Cache-DiT decisions."""
import pytest
import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling.regions import (
    TensorGraphRegions, tensor_graph_region,
)
from omni_flow.compute_flow.diffusion.backends.torch.cache_dit_state import TorchCacheDitState
from ..config import CompileConfig
from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner


@tensor_graph_region
class Region(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)

    def forward(self, x, *, factor=2.0):
        return torch.nn.functional.silu(self.linear(x)) * factor


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph')
def test_batch_buckets_preserve_cache_steps_state_and_shared_weight_identity():
    eager = Region().cuda().eval()
    model = Region().cuda().eval()
    model.linear.weight = eager.linear.weight
    model.linear.bias = eager.linear.bias
    before = tuple(model.state_dict())
    runner = CUDAGraphBucketRunner(CompileConfig(mode='cuda_graph', max_capture_buckets=8))
    binding = TensorGraphRegions(model, runner)
    cached = {}
    reference = {}
    retained = []
    def step(module, states, name, batch, index, value):
        x = torch.full((batch, 8), value, device='cuda')
        state = states.setdefault(name, TorchCacheDitState(1, 1, .05, 2))
        decision = state.observe(x, step_index=index, force_refresh=False)
        if decision.skip:
            return state.reuse(x)
        y = module(x)
        state.publish(x, y)
        return y
    with torch.inference_mode():
        for index, value in enumerate((1., 1., 4.)):
            for batch in (1, 3, 2, 4):
                actual = step(model, cached, batch, batch, index, value)
                expected = step(eager, reference, batch, batch, index, value)
                torch.testing.assert_close(actual, expected)
                retained.append((actual, expected.clone()))
    assert runner.capture_count == 4
    assert runner.replay_count == 8  # Refresh only; skips do not enter the region.
    assert model.linear.weight is eager.linear.weight
    assert tuple(model.state_dict()) == before
    for name in cached:
        assert cached[name].last_step == 2
        assert cached[name].skip_steps == reference[name].skip_steps == 1
        assert cached[name].refresh_steps == reference[name].refresh_steps == 2
    binding.close()
    for actual, expected in retained:
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph')
def test_weight_storage_rebind_invalidates_graph_before_replay():
    model = Region().cuda().eval()
    runner = CUDAGraphBucketRunner(CompileConfig(mode='cuda_graph', max_capture_buckets=2))
    binding = TensorGraphRegions(model, runner)
    with torch.inference_mode():
        x = torch.ones(2, 8, device='cuda')
        old = model(x)
        model.linear.weight = nn.Parameter(torch.zeros_like(model.linear.weight))
        model.linear.bias = nn.Parameter(torch.zeros_like(model.linear.bias))
        new = model(x)
    assert runner.capture_count == 2
    torch.testing.assert_close(new, torch.zeros_like(new))
    assert not torch.equal(old, new)
    binding.close()


def test_undeclared_models_and_non_tensor_runtime_arguments_are_rejected():
    runner = CUDAGraphBucketRunner(CompileConfig())
    with pytest.raises(ValueError, match='no pure tensor'):
        TensorGraphRegions(nn.Linear(2, 2), runner)
    model = Region()
    binding = TensorGraphRegions(model, runner)
    with pytest.raises(TypeError, match='tensor trees'):
        model(object())
    binding.close()
