"""Storage moves must rebuild retained constructor views, including meta views."""
from unittest.mock import patch

import pytest
import torch

from omni_flow.compute_flow.utils.shared_weight import _swap_or_replace_parameter, SkipWriteParameter


@pytest.mark.parametrize('device', ['cpu', 'meta'])
@pytest.mark.parametrize('fallback', [False, True])
def test_shared_parameter_move_rebinds_offset_stride_and_container_aliases(device, fallback):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty((3, 1, 4), device=device), requires_grad=False)
    model.consumer = torch.nn.Module()
    view = model.weight.view(3, 4)
    sliced = view[1:, ::2]
    model.consumer.view = view
    model.consumer.nested = {'rows': [sliced], 'tuple': (sliced,)}
    model.same_tuple = model.consumer.nested['tuple']
    untouched = torch.ones(2)
    model.unrelated = untouched
    expected = torch.arange(12, dtype=torch.float32).reshape(3, 1, 4)
    replacement = SkipWriteParameter(expected.clone())
    context = patch('torch.utils.swap_tensors', side_effect=RuntimeError('use_count guard')) if fallback else patch('torch.utils.swap_tensors', wraps=torch.utils.swap_tensors)
    with context:
        _swap_or_replace_parameter(model, model.weight, replacement, 'weight')
    assert model.consumer.view.device.type == 'cpu'
    assert torch.equal(model.consumer.view, expected.view(3, 4))
    alias = model.consumer.nested['rows'][0]
    assert alias.shape == (2, 2) and alias.stride() == (4, 2) and alias.storage_offset() == 4
    assert torch.equal(alias, expected.view(3, 4)[1:, ::2])
    assert alias.untyped_storage()._cdata == model.weight.untyped_storage()._cdata
    assert model.consumer.nested['tuple'][0] is alias
    assert model.same_tuple is model.consumer.nested['tuple']
    assert model.unrelated is untouched


def test_storage_less_meta_views_do_not_alias_unrelated_zero_pointers():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty(4, device='meta'), requires_grad=False)
    model.unrelated = torch.empty(4, device='meta').view(2, 2)
    _swap_or_replace_parameter(model, model.weight, SkipWriteParameter(torch.ones(4)), 'weight')
    assert model.unrelated.device.type == 'meta'
