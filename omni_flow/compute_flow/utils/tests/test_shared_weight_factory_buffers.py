"""Constructor buffers remain physical while follower parameters are meta."""
import pytest
import torch
from omni_flow.compute_flow.utils.shared_weight import follower_param_meta_context


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA required'))])
def test_shape_factories_keep_initializer_and_device(device):
    with follower_param_meta_context():
        weight = torch.nn.Parameter(torch.zeros(8, device=device))
        assert weight.is_meta
        for factory, expected in ((torch.ones_like, 1), (torch.zeros_like, 0)):
            value = factory(weight)
            assert value.device.type == device
            assert torch.equal(value, torch.full((8,), expected, device=device))
        assert torch.equal(torch.full_like(weight, 7), torch.full((8,), 7, device=device))
        assert torch.empty_like(weight).device.type == device
        assert torch.ones_like(weight, device='meta').is_meta
    assert not torch.nn.Parameter(torch.zeros(1)).is_meta


def test_constructor_exception_restores_factory_and_parameter_contexts():
    with pytest.raises(RuntimeError, match='constructor'):
        with follower_param_meta_context():
            raise RuntimeError('constructor')
    weight = torch.nn.Parameter(torch.zeros(2))
    assert not weight.is_meta
    assert torch.equal(torch.ones_like(weight), torch.ones(2))
