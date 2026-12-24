import pytest
from torch import nn
from omni_flow.compute_flow.utils.modeling.storage_policy import mark_shared_storage
from omni_flow.compute_flow.utils.modeling.regions import tensor_graph_region, TensorGraphRegions
from omni_flow.compute_flow.utils.compile import CUDAGraphBucketRunner
from omni_flow.compute_flow.utils.compile_config import CompileConfig
from omni_flow.compute_flow.diffusion.config import OffloadConfig, QuantizationConfig
from omni_flow.compute_flow.diffusion.runtime.offload import ModuleOffloadController
from omni_flow.compute_flow.diffusion.runtime.quantization import quantize_linear_modules


def test_shared_storage_cannot_be_offloaded_or_quantized_after_publication():
    model = mark_shared_storage(nn.Sequential(nn.Linear(8, 8)))
    with pytest.raises(ValueError, match='shared model storage'):
        ModuleOffloadController(model, 'cpu', OffloadConfig(mode='module'))
    with pytest.raises(ValueError, match='shared model storage'):
        quantize_linear_modules(model, QuantizationConfig(weight='int8'))


def test_graph_binding_and_storage_mutation_require_explicit_ordering():
    model = tensor_graph_region(nn.Linear(8, 8))
    runner = CUDAGraphBucketRunner(CompileConfig())
    binding = TensorGraphRegions(model, runner)
    with pytest.raises(ValueError, match='close graph bindings'):
        ModuleOffloadController(model, 'cpu', OffloadConfig(mode='module'))
    binding.close()
    ModuleOffloadController(model, 'cpu', OffloadConfig(mode='module'))
    with pytest.raises(ValueError, match='offloaded model storage'):
        TensorGraphRegions(model, runner)


def test_resident_regional_mode_is_explicitly_rejected():
    from omni_flow.compute_flow.llm.backends.sglang.layer_provider import SrtLayerProvider
    with pytest.raises(NotImplementedError, match='regional compile'):
        SrtLayerProvider.compile_policy({'mode':'regional'})



def test_retirement_drops_only_declared_views_preserving_resource_owner():
    import weakref
    from omni_flow.compute_flow.utils.modeling.storage_policy import clear_external_weight_views
    class Leaf(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(__import__('torch').ones(2))
            self.cached = self.weight
            self.calls = 0
        def release_external_weight_views(self):
            self.calls += 1
            self.cached = None
    leaf = Leaf()
    # Keep cached view outside torch's registered Parameter dictionary.
    leaf._parameters.pop('cached')
    object.__setattr__(leaf, 'cached', leaf.weight)
    model = nn.Sequential(leaf)
    owner = object()
    model._native_shared_weight_resources = owner
    reference = weakref.ref(leaf.weight)
    clear_external_weight_views(model)
    assert reference() is None
    assert leaf.calls == 1
    assert model._native_shared_weight_resources is owner
    clear_external_weight_views(model)
    assert leaf.calls == 2


def test_retirement_hook_failure_does_not_claim_storage_release():
    import torch
    from omni_flow.compute_flow.utils.modeling.storage_policy import clear_external_weight_views
    class Leaf(nn.Module):
        def release_external_weight_views(self):
            raise RuntimeError('view still used by numerical state')
    model = Leaf()
    model.weight = nn.Parameter(torch.ones(2))
    with pytest.raises(RuntimeError, match='view still used'):
        clear_external_weight_views(model)
    assert 'weight' in model._parameters
