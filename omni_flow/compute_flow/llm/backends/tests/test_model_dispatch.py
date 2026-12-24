import pytest
import torch
from torch import nn

from omni_flow.compute_flow.utils.modeling.backend import get_model_backend, model_forward
from omni_flow.compute_flow.utils.modeling.loader import ModelLoadMixin


class BoundBackend:
    name = 'explicit-numerical-adapter'

    def __init__(self):
        self.calls = []

    def __bool__(self):
        return False  # Dispatch must distinguish absence from truthiness.

    def layer(self, operation):
        return {'linear': nn.Linear}[operation]

    def initialize_parallel(self, binding):
        binding.tensor.validate_binding()
        self.calls.append(('parallel', binding))

    def build_model(self, definition, binding):
        self.initialize_parallel(binding)
        return definition()

    def forward(self, callback, *args, **kwargs):
        self.calls.append(('forward', callback))
        return callback(*args, **kwargs)

    def bind_graph_regions(self, model, runner):
        raise NotImplementedError('test adapter does not provide graph regions')


def test_explicit_backend_survives_loader_and_bound_method_dispatch():
    backend = BoundBackend()

    class Owner(ModelLoadMixin):
        def compute(self, x):
            return x + 2

    owner = Owner()
    owner.initialize_model_loader(backend=backend)
    assert owner._model_backend is backend
    assert get_model_backend(backend) is backend
    assert model_forward(owner.compute, 4) == 6
    assert [kind for kind, _ in backend.calls] == ['parallel', 'forward']


def test_unbound_module_preserves_torch_hooks():
    module = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        module.weight.fill_(1)
    seen = []
    handle = module.register_forward_hook(lambda *args: seen.append(args[2].clone()))
    try:
        output = model_forward(module, torch.tensor([[2., 3.]]))
    finally:
        handle.remove()
    assert output.item() == 5 and len(seen) == 1 and seen[0].item() == 5


def test_module_uses_its_explicit_backend_without_bypassing_hooks():
    module = nn.Identity()
    module._model_backend = BoundBackend()
    value = torch.tensor([7])
    assert model_forward(module, value) is value
    assert module._model_backend.calls == [('forward', module)]


def test_incomplete_backend_rejected_before_model_loading():
    class Incomplete:
        name = 'incomplete'

    with pytest.raises(TypeError, match='callable contracts'):
        ModelLoadMixin().initialize_model_loader(backend=Incomplete())


def test_explicit_backend_survives_managed_weight_loading():
    backend = BoundBackend()
    owner = ModelLoadMixin()
    owner.initialize_model_loader(backend=backend)
    model = owner.load_managed_model(
        build_model=lambda: backend.layer('linear')(2, 1, bias=False),
        load_weights=lambda module: module.weight.data.fill_(3),
        weight_root='unused', target_device='cpu', shared_weights=False,
    )
    assert model(torch.tensor([[1., 2.]])).item() == 9
    assert len(backend.calls) == 3  # loader init, load binding, actual factory binding
