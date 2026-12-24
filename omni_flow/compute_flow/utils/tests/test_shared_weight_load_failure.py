"""Preserve model startup failures when native ownership prevents retirement."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from omni_flow.compute_flow.utils import shared_weight as shared


@pytest.mark.parametrize("release_fails", [False, True])
def test_constructor_failure_preserves_native_release_failure(monkeypatch, release_fails):
    load_error = ValueError("model configuration missing")
    release_error = RuntimeError("unfinished native tensor producer")
    release = Mock(side_effect=release_error if release_fails else None)
    monkeypatch.setattr(shared, "acquire_role", lambda *args: ("cpu", "owner"))
    monkeypatch.setattr(shared, "release_role", release)
    manager = SimpleNamespace(params_manager=SimpleNamespace(
        alloc_shared_weight=lambda **kwargs: (object(), True)))
    def build():
        raise load_error
    load = Mock()
    if release_fails:
        with pytest.raises(ExceptionGroup) as caught:
            shared._load_model_shared_bound(manager, "checkpoint", "cpu", build, load)
        assert caught.value.exceptions == (load_error, release_error)
    else:
        with pytest.raises(ValueError) as caught:
            shared._load_model_shared_bound(manager, "checkpoint", "cpu", build, load)
        assert caught.value is load_error
    release.assert_called_once_with(manager, ("cpu", "owner"))
    load.assert_not_called()


def test_nograd_parameter_with_view_keeps_registered_ties():
    import torch
    model = torch.nn.Module()
    old = torch.nn.Parameter(torch.arange(4.0), requires_grad=False)
    model.register_parameter('left', old)
    model.child = torch.nn.Module()
    model.child.register_parameter('right', old)
    retained_view = old.view(2, 2)
    new = torch.nn.Parameter(old.detach().clone(), requires_grad=False)
    assert old._use_count() == 2  # Real TensorImpl alias, not a mocked exception.
    shared._swap_or_replace_parameter(model, old, new, 'left')
    assert model.left is new and model.child.right is new
    torch.testing.assert_close(model.left, retained_view.reshape(-1))
    assert not model.left.requires_grad


def test_parameter_swap_does_not_mask_unrelated_failure(monkeypatch):
    import torch
    model = torch.nn.Linear(2, 2, bias=False)
    old = model.weight
    new = torch.nn.Parameter(old.detach().clone(), requires_grad=False)
    def fail(*args):
        raise RuntimeError('unrelated swap failure')
    monkeypatch.setattr(torch.utils, 'swap_tensors', fail)
    with pytest.raises(RuntimeError, match='unrelated swap failure'):
        shared._swap_or_replace_parameter(model, old, new, 'weight')
    assert model.weight is old
