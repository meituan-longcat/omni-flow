"""Prepared output boundaries are independent of model/frame identity."""
import pytest
import torch
from omni_flow.compute_flow.diffusion.runtime.tensor_outputs import publish_graph_tensor, publish_graph_tensors
from omni_flow.data_flow.client import resources


def test_invalid_second_output_does_not_modify_first():
    first = torch.full((1, 3), -1.0)
    second = torch.empty(1, 4)
    with pytest.raises(ValueError, match='layout'):
        publish_graph_tensors(tensors={'first': torch.ones(3), 'second': torch.ones(3)},
                              prepared_outputs={'first': first, 'second': second})
    torch.testing.assert_close(first, torch.full_like(first, -1))


def test_outputs_use_one_fence_after_all_copies(monkeypatch):
    outputs = {name: torch.zeros(1, 3) for name in ('one', 'two')}
    snapshots = []
    monkeypatch.setattr(resources, 'synchronize_output_tensors_for_publication',
                        lambda values: snapshots.append([value.clone() for value in values]))
    shared, shapes = publish_graph_tensors(tensors={'one': torch.ones(3), 'two': torch.full((3,), 2.)},
                                          prepared_outputs=outputs)
    assert len(snapshots) == 1
    assert shared['one'] is outputs['one'] and shapes == {'one': [3], 'two': [3]}
    torch.testing.assert_close(snapshots[0][0], torch.ones(1, 3))
    torch.testing.assert_close(snapshots[0][1], torch.full((1, 3), 2.))


def test_copy_failure_still_fences_preceding_work(monkeypatch):
    first = torch.zeros(1, 3)
    # A broadcast view rejects an in-place copy after the first copy succeeds.
    invalid = torch.zeros(1, 1).expand(1, 3)
    fences = []
    monkeypatch.setattr(resources, 'synchronize_output_tensors_for_publication',
                        lambda outputs: fences.append(tuple(outputs)))
    with pytest.raises(RuntimeError):
        publish_graph_tensors(tensors={'first': torch.ones(3), 'second': torch.ones(3)},
                              prepared_outputs={'first': first, 'second': invalid})
    assert len(fences) == 1 and fences[0][0] is first
    torch.testing.assert_close(first, torch.ones_like(first))


@pytest.mark.parametrize('shape', [(), (0,), (2, 0), (0, 3)])
def test_scalar_and_empty_output_layouts(shape):
    from math import prod
    value = torch.empty(shape)
    target = torch.empty((prod(shape[:-1]) if shape else 1, shape[-1] if shape else 1))
    result, original = publish_graph_tensor(output_name='x', tensor=value,
                                           flatten_last_dim=True, prepared_output=target)
    assert result is target and original == list(shape)
