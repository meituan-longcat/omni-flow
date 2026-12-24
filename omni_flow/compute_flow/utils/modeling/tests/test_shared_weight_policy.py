"""Shared weight defaults follow explicit engine binding, never engine probing."""

from omni_flow.compute_flow.utils.modeling.tests.weight_policy_fixture import MODEL_BACKEND as EXPLICIT_MODEL_BACKEND
import builtins
import torch
from omni_flow.compute_flow.utils.modeling.backend import (
    ModelParallelBinding, active_parallel_binding, construction_binding,
)
from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext
from omni_flow.compute_flow.utils import shared_weight as shared

import os
import subprocess
import sys

import pytest


def test_explicit_backend_unset_policy_loads_without_importing_sglang():
    code = '''
import importlib.abc, sys
class RejectSglang(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'sglang':
            raise AssertionError('unexpected SGLang import: ' + fullname)
sys.meta_path.insert(0, RejectSglang())
import torch
from omni_flow.compute_flow.utils.modeling.tests.weight_policy_fixture import MODEL_BACKEND as EXPLICIT_MODEL_BACKEND
from omni_flow.compute_flow.utils.modeling.backend import construction_binding, ModelParallelBinding, TensorParallelContext
from omni_flow.compute_flow.utils.modeling.loader import load_model, shared_weights_enabled
from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
assert SharedKVAndWeightManager.is_shared_weight_enabled() is False
assert SharedKVAndWeightManager.is_shared_weight_enabled(default=True) is True
events = []
with construction_binding(ModelParallelBinding(TensorParallelContext()), backend=EXPLICIT_MODEL_BACKEND):
    assert shared_weights_enabled() is False
    model = load_model(build_model=lambda: torch.nn.Linear(2, 2),
        load_weights=lambda model: events.append('load'), weight_root='unused',
        target_device='cpu', postprocess=lambda model: events.append('postprocess'))
assert events == ['load', 'postprocess']
assert model(torch.ones(1, 2)).shape == (1, 2)
assert not any(name == 'sglang' or name.startswith('sglang.') for name in sys.modules)
'''
    env = dict(os.environ)
    env.pop("OMNI_FLOW_SHARED_WEIGHT", None)
    result = subprocess.run([sys.executable, "-c", code], env=env,
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("enabled", [False, True])
def test_sglang_default_uses_resolved_request_cache_policy(monkeypatch, enabled):
    from sglang.srt.runtime_context import publish, reset_context, get_context
    from sglang.srt.server_args import ServerArgs
    from omni_flow.compute_flow.utils.modeling.loader import shared_weights_enabled
    from omni_flow.compute_flow.llm.shared_kv_and_weight import SharedKVAndWeightManager
    monkeypatch.delenv("OMNI_FLOW_SHARED_WEIGHT", raising=False)
    reset_context()
    try:
        publish(ServerArgs(model_path="dummy", enable_request_cache=enabled), role="test")
        assert shared_weights_enabled(backend="sglang") is enabled
        assert shared_weights_enabled(backend=EXPLICIT_MODEL_BACKEND) is False
        assert SharedKVAndWeightManager.is_shared_weight_enabled() is False
        get_context().override(source="policy-test", enable_request_cache=not enabled)
        assert shared_weights_enabled(backend="sglang") is not enabled
        monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "1")
        assert shared_weights_enabled(backend=EXPLICIT_MODEL_BACKEND) is True
        assert shared_weights_enabled(False, backend="sglang") is False
        monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", "0")
        assert shared_weights_enabled(backend="sglang") is False
    finally:
        reset_context()


def test_component_loader_defaults_to_sglang_independently_of_llm_selection():
    code = '''
import importlib.abc, os, sys
class RejectSglang(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'sglang':
            raise AssertionError('unexpected SGLang import: ' + fullname)
sys.meta_path.insert(0, RejectSglang())
import torch
from omni_flow.compute_flow.utils.modeling.tests.weight_policy_fixture import MODEL_BACKEND as EXPLICIT_MODEL_BACKEND
from omni_flow.compute_flow.utils.modeling.loader import ModelLoadMixin
class Component(ModelLoadMixin):
    config = {}
component = Component()
component.initialize_model_loader()
assert component._model_backend.name == 'sglang'
os.environ['OMNI_FLOW_LLM_ENGINE'] = 'sglang'
explicit = Component()
explicit.initialize_model_loader(backend=EXPLICIT_MODEL_BACKEND)
assert explicit._model_backend.name == 'explicit-numerical'
model = component.load_managed_model(build_model=lambda: torch.nn.Linear(2, 2),
    load_weights=lambda model: None, weight_root='unused', target_device='cpu', shared_weights=False)
assert model(torch.ones(1, 2)).shape == (1, 2)
assert component._model_backend.name == 'sglang'
assert not any(name == 'sglang' or name.startswith('sglang.') for name in sys.modules)
'''
    env = dict(os.environ, OMNI_FLOW_LLM_ENGINE='tokenspeed')
    env.pop('OMNI_FLOW_SHARED_WEIGHT', None)
    result = subprocess.run([sys.executable, '-c', code], env=env,
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr


def test_shared_names_use_bound_tp_ep_without_engine_import(monkeypatch):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.startswith(('sglang', 'tokenspeed')):
            raise AssertionError(f'engine discovery is forbidden: {name}')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    param = torch.nn.Parameter(torch.empty(4, 2))
    param.output_dim = 0
    with construction_binding(ModelParallelBinding(
        TensorParallelContext(world_size=2, rank=1),
        expert=TensorParallelContext(world_size=4, rank=3),
    )):
        assert shared.make_shared_weight_name('experts.weight', param) == (
            'experts.weight.dim0_off4_len4.ep_off3_len1')
    with pytest.raises(RuntimeError, match='explicit model parallel binding'):
        shared.make_shared_weight_name('weight', param)


def test_parameter_topology_is_explicit_and_complete():
    param = torch.nn.Parameter(torch.empty(4, 2))
    param.output_dim = 0
    param._omni_flow_tp_world_size = 2
    with pytest.raises(ValueError, match='complete and valid'):
        shared.make_shared_weight_name('weight', param)
    param._omni_flow_tp_rank = 1
    assert shared.make_shared_weight_name('weight', param) == 'weight.dim0_off4_len4'
    param._omni_flow_tp_rank = True
    with pytest.raises(ValueError, match='complete and valid'):
        shared.make_shared_weight_name('weight', param)


def test_shared_load_holds_binding_for_entire_owner_follower_path(monkeypatch):
    binding = ModelParallelBinding(TensorParallelContext())
    def bound_load(*args, **kwargs):
        assert active_parallel_binding(required=True) is binding
        raise RuntimeError('load failed')
    monkeypatch.setattr(shared, '_load_model_shared_bound', bound_load)
    with pytest.raises(RuntimeError, match='load failed'):
        shared.load_model_shared(None, 'unused', 'cpu', lambda: None, lambda _: None,
                                 parallel_binding=binding)
    assert active_parallel_binding() is None


def test_parameter_topology_cannot_disagree_with_deployment_binding():
    param = torch.nn.Parameter(torch.empty(4, 2))
    param.output_dim = 0
    param._omni_flow_tp_world_size = 2
    param._omni_flow_tp_rank = 1
    with construction_binding(ModelParallelBinding(TensorParallelContext())):
        with pytest.raises(ValueError, match='differs from deployment binding'):
            shared.make_shared_weight_name('weight', param)


@pytest.mark.parametrize("value,expected", [
    ("1", True), ("true", True), (" YES ", True), ("on", True),
    ("0", False), ("false", False), (" NO ", False), ("off", False),
])
def test_explicit_shared_weight_switch_does_not_read_engine_policy(monkeypatch, value, expected):
    from omni_flow.compute_flow.utils.modeling.loader import shared_weights_enabled
    def forbidden():
        raise AssertionError("explicit policy must not probe engine defaults")
    monkeypatch.setattr(EXPLICIT_MODEL_BACKEND, "shared_weights_default", forbidden)
    monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", value)
    assert shared_weights_enabled(backend=EXPLICIT_MODEL_BACKEND) is expected
    assert shared_weights_enabled(not expected, backend=EXPLICIT_MODEL_BACKEND) is not expected


@pytest.mark.parametrize("value", [None, "", "unrecognized"])
def test_unset_shared_weight_switch_reads_default_once(monkeypatch, value):
    from omni_flow.compute_flow.utils.modeling.loader import shared_weights_enabled
    calls = []
    monkeypatch.setattr(EXPLICIT_MODEL_BACKEND, "shared_weights_default", lambda: calls.append(True) or True)
    if value is None:
        monkeypatch.delenv("OMNI_FLOW_SHARED_WEIGHT", raising=False)
    else:
        monkeypatch.setenv("OMNI_FLOW_SHARED_WEIGHT", value)
    assert shared_weights_enabled(backend=EXPLICIT_MODEL_BACKEND) is True
    assert calls == [True]


def test_shared_modeling_executes_without_llm_package():
    code = '''
import importlib.abc, os, pickle, sys
class RejectLlm(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'omni_flow.compute_flow.llm' or fullname.startswith('omni_flow.compute_flow.llm.'):
            raise AssertionError('shared modeling imported LLM integration: ' + fullname)
sys.meta_path.insert(0, RejectLlm())
os.environ['OMNI_FLOW_LLM_ENGINE'] = 'tokenspeed'
import torch
from omni_flow.compute_flow.utils.modeling import RMSNorm, ColumnParallelLinear, get_model_backend
from omni_flow.compute_flow.utils.modeling.mot import DualRouteMLP
assert get_model_backend().name == 'sglang'
x = torch.randn(2, 4)
norm = RMSNorm(4)
restored = pickle.loads(pickle.dumps(norm))
torch.testing.assert_close(restored(x), norm(x))
linear = ColumnParallelLinear(4, 3)
torch.testing.assert_close(linear(x), torch.nn.functional.linear(x, linear.weight, linear.bias))
'''
    result = subprocess.run([sys.executable, '-c', code], env=dict(os.environ),
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
