"""Execute the upgraded public stage/import entrypoints without loading weights."""
import builtins
import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.multimodal_gen.runtime.pipelines_core import composed_pipeline_base as pipeline
from sglang.multimodal_gen.runtime.cache import cache_dit_integration as integration


@pytest.mark.parametrize('method, stage, expected', [
    ('add_standard_text_encoding_stage', 'TextEncodingStage', 'prompt_encoding_stage'),
    ('add_standard_timestep_preparation_stage', 'TimestepPreparationStage', 'timestep_preparation_stage'),
    ('add_standard_latent_preparation_stage', 'LatentPreparationStage', 'latent_preparation_stage'),
])
def test_named_stage_helpers_reach_actual_stage_registration(monkeypatch, method, stage, expected):
    made = object()
    constructor = Mock(return_value=made)
    monkeypatch.setattr(pipeline, stage, constructor)
    owner = SimpleNamespace(get_module=lambda key: key, add_stage=Mock())
    entry = getattr(pipeline.ComposedPipelineBase, method)
    entry(owner)
    owner.add_stage.assert_called_once_with(made, expected)
    owner.add_stage.reset_mock()
    entry(owner, stage_name='explicit')
    owner.add_stage.assert_called_once_with(made, 'explicit')


@pytest.mark.parametrize('missing, should_fail', [('cache_dit.parallelism', False), ('private_dependency', True)])
def test_cache_dit_distributed_fallback_does_not_hide_missing_dependencies(monkeypatch, missing, should_fail):
    original = builtins.__import__
    def importing(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'cache_dit' and 'DMDCalibratorConfig' in (fromlist or ()):
            raise ImportError('simulate cache-dit before root reexports')
        if name == 'cache_dit.parallelism':
            raise ModuleNotFoundError('test missing module', name=missing)
        return original(name, globals, locals, fromlist, level)
    spec = importlib.util.spec_from_file_location('_cache_compatibility_case', integration.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    monkeypatch.setattr(builtins, '__import__', importing)
    if should_fail:
        with pytest.raises(ModuleNotFoundError) as error:
            spec.loader.exec_module(module)
        assert error.value.name == missing
    else:
        spec.loader.exec_module(module)
        assert module.ParallelismConfig is not None
        assert module.DMDCalibratorConfig is None
