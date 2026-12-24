"""Both v0.5.22 loaders preserve native construction and explicit delegation."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.model_loader import loader as module


@pytest.fixture(autouse=True)
def resolve_test_model_class(monkeypatch):
    from sglang.srt.model_loader import utils
    monkeypatch.setattr(utils, 'get_model_architecture', lambda config: (torch.nn.Linear, 'unused'))


@pytest.mark.parametrize('loader_type', [module.DefaultModelLoader, module.RunaiModelStreamerLoader])
@pytest.mark.parametrize('shared', [False, True, None])
def test_loader_uses_selected_adapter_without_skipping_postprocess(monkeypatch, loader_type, shared):
    events = []
    model = torch.nn.Linear(2, 2)
    loader = object.__new__(loader_type)
    loader.load_config = object()
    loader._get_all_weights = lambda config, loaded_model: iter([('weight', torch.ones(2, 2))])
    config = SimpleNamespace(dtype=torch.float32, model_path='checkpoint')
    device = SimpleNamespace(device='cpu', device_type='cpu')
    monkeypatch.setattr(module, '_get_quantization_config', lambda *args: None)
    monkeypatch.setattr(module, '_initialize_model', lambda *args: (events.append('build') or model))
    monkeypatch.setattr(module.DefaultModelLoader, 'load_weights_only', staticmethod(
        lambda model, weights, device: events.append(('load', list(weights)[0][0]))))
    monkeypatch.setattr(module.DefaultModelLoader, 'postprocess_weights', staticmethod(
        lambda model, device: events.append('postprocess')))
    def shared_load(**kwargs):
        events.append('adapter')
        if not shared:
            return None
        assert kwargs['weight_root'] == 'checkpoint'
        loaded = kwargs['build_model']()
        kwargs['load_weights'](loaded)
        kwargs['postprocess'](loaded)
        return loaded
    adapter = SimpleNamespace(load_shared_weights_model=shared_load) if shared is not None else None
    monkeypatch.setitem(sys.modules, 'sglang.srt.mem_cache.request_cache', SimpleNamespace(RequestCache=adapter))
    if shared is None:
        import builtins
        original_import = builtins.__import__
        def without_external_runtime(name, *args, **kwargs):
            if name == 'omni_flow' or name.startswith('omni_flow.'):
                raise AssertionError('unselected external runtime imported: ' + name)
            return original_import(name, *args, **kwargs)
        monkeypatch.setattr(builtins, '__import__', without_external_runtime)
    actual = loader.load_model(model_config=config, device_config=device)
    assert actual is model and not actual.training
    assert events == ([] if shared is None else ['adapter']) + ['build', ('load', 'weight'), 'postprocess']


@pytest.mark.parametrize('loader_type', [module.DefaultModelLoader, module.RunaiModelStreamerLoader])
def test_shared_loader_failure_is_not_hidden_as_local_fallback(monkeypatch, loader_type):
    def fail(**kwargs):
        raise RuntimeError('publication failed')
    adapter = SimpleNamespace(load_shared_weights_model=fail)
    monkeypatch.setitem(sys.modules, 'sglang.srt.mem_cache.request_cache', SimpleNamespace(RequestCache=adapter))
    build = Mock()
    monkeypatch.setattr(module, '_initialize_model', build)
    monkeypatch.setattr(module, '_get_quantization_config', lambda *args: None)
    loader = object.__new__(loader_type)
    loader.load_config = object()
    with pytest.raises(RuntimeError, match='publication failed'):
        loader.load_model(model_config=SimpleNamespace(dtype=torch.float32, model_path='x'),
                          device_config=SimpleNamespace(device='cpu', device_type='cpu'))
    build.assert_not_called()


@pytest.mark.parametrize("module_name,class_name", [
    ("omni_flow.compute_flow.llm.backends.sglang.request_cache", "RequestCache"),
    ("omni_flow.compute_flow.llm.backends.sglang.external_forward_cache", "RequestCache"),
    ("omni_flow.compute_flow.llm.backends.sglang.layer_provider", "ResidentModelResources"),
])
def test_all_sglang_entrypoints_keep_shared_startup_hook(monkeypatch, module_name, class_name):
    import importlib
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
    from omni_flow.compute_flow.utils import shared_weight
    adapter = getattr(importlib.import_module(module_name), class_name)
    manager, binding, model = object(), object(), object()
    owner = Mock(return_value=manager)
    load = Mock(return_value=model)
    monkeypatch.setattr(SharedKVAndWeightManager, "get_instance", owner)
    monkeypatch.setattr(shared_weight, "load_model_shared", load)
    args = dict(weight_root="unused", target_device="cpu", build_model=object,
                load_weights=object, postprocess=object,
                parallel_binding_factory=lambda: binding)
    monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "0")
    assert adapter.load_shared_weights_model(**args) is None
    owner.assert_not_called()
    load.assert_not_called()
    monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "1")
    assert adapter.load_shared_weights_model(**args) is model
    load.assert_called_once_with(manager, "unused", "cpu", build_model=object,
                                 load_weights=object, postprocess=object, parallel_binding=binding)


def test_checkpoint_projection_namespace_does_not_alias_target(monkeypatch):
    from sglang.srt.model_loader import utils
    from sglang.srt.integration.model_loading import load_model
    roots = []
    model = object()
    def shared(**kwargs):
        roots.append(kwargs['weight_root'])
        return model
    monkeypatch.setitem(sys.modules, 'sglang.srt.mem_cache.request_cache',
        SimpleNamespace(RequestCache=SimpleNamespace(load_shared_weights_model=shared)))
    loader = SimpleNamespace(load_config=object())
    config = SimpleNamespace(model_path='checkpoint')
    for namespace in ('', 'source-subtree'):
        cls = type('Projection', (), dict(checkpoint_weight_namespace=namespace))
        monkeypatch.setattr(utils, 'get_model_architecture', lambda config, cls=cls: (cls, 'unused'))
        assert load_model(loader, config, torch.device('cpu'), None, local_load=Mock()) is model
    assert roots[0] == 'checkpoint'
    assert roots[0] != roots[1]
    import json
    assert json.loads(roots[1]) == ['checkpoint', 'source-subtree']
