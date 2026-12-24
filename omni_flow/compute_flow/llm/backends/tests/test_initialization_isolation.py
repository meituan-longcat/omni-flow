"""Import and selection boundaries must work with both engines unavailable."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from omni_flow.compute_flow.llm.backends.sglang import runtime

_HAS_TOKENSPEED = importlib.util.find_spec("omni_flow.compute_flow.llm.backends.tokenspeed") is not None
_ENGINES = ['sglang', 'tokenspeed'] if _HAS_TOKENSPEED else ['sglang']


@pytest.mark.parametrize('selected_engine', _ENGINES)
def test_imports_do_not_load_or_select_an_engine(selected_engine):
    root = Path(__file__).resolve().parents[5]
    code = '''
import importlib.abc
import importlib.util
import os
import sys

class RejectEngine(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('sglang', 'tokenspeed', 'omni_flow_python_rust_bridge', 'omni_flow_data_flow_v2_native'):
            raise AssertionError('unexpected runtime import: ' + fullname)

sys.meta_path.insert(0, RejectEngine())
from omni_flow.compute_flow.llm.resident_forward_spec import ForwardSpec
assert not any(name == 'omni_flow.data_flow' or name.startswith('omni_flow.data_flow.') for name in sys.modules)
before_path = list(sys.path)
before_env = dict(os.environ)
from omni_flow.compute_flow.llm.backends.sglang import initialization, runtime, layer_provider
_has_ts = importlib.util.find_spec('omni_flow.compute_flow.llm.backends.tokenspeed') is not None
if _has_ts:
    from omni_flow.compute_flow.llm.backends.tokenspeed import (
        initialization as ts_initialization,
        runtime as ts_runtime,
        engine as ts_engine,
    )
from omni_flow.compute_flow.llm import engine
from omni_flow.compute_flow import diffusion as diffusion_v2
from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
from omni_flow.compute_flow.llm import request_tensors
from omni_flow.compute_flow.utils.modeling import backend, ModelParallelBinding, TensorParallelContext
assert ModelParallelBinding(TensorParallelContext()).tensor.world_size == 1
assert backend.model_forward(lambda value: value + 1, 2) == 3
from omni_flow.compute_flow.utils.modeling.mot import (
    ContinuousMRotaryEmbedding, MoTTimestepEmbedder, route_module_select,
)
if _has_ts:
    assert ts_initialization.TokenSpeedStartup.name == 'tokenspeed'
    assert ts_engine.TokenSpeedEngineAdapter.name == 'tokenspeed'
    assert ts_runtime.TOKENSPEED_SOURCE_DIR_ENV == 'TOKENSPEED_SOURCE_DIR'
assert sys.path == before_path
for name in ('PYTHONPATH', 'REQUEST_CACHE_MODULE_PATH', 'REQUEST_CACHE_CLASS_NAME'):
    assert os.environ.get(name) == before_env.get(name)
try:
    initialization.prepare_server_args([])
except AssertionError as exc:
    assert 'unexpected runtime import: sglang' in str(exc)
else:
    raise AssertionError('explicit SGLang initialization must import SGLang')
'''
    env = dict(os.environ, PYTHONPATH=str(root), OMNI_FLOW_LLM_ENGINE=selected_engine)
    result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)],
                            cwd=root, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_moved_runtime_still_resolves_checkout_root():
    assert Path(runtime.project_root_from_runtime_module()) == Path(__file__).resolve().parents[5]


def test_explicit_bootstrap_selects_only_requested_tree(tmp_path):
    package = tmp_path / 'sglang' / 'python' / 'sglang'
    package.mkdir(parents=True)
    # Bootstrap checks process-global import provenance. Run in a fresh process
    # so this regression is independent of other tests importing the real engine.
    code = """
import os
import sys
from omni_flow.compute_flow.llm.backends.sglang import runtime
root, package_parent = sys.argv[1:]
os.environ.pop(runtime.SGLANG_PYTHON_PATH_ENV, None)
os.environ['PYTHONPATH'] = '/existing'
os.environ[runtime.REQUEST_CACHE_MODULE_ENV] = 'previous.adapter'
os.environ[runtime.REQUEST_CACHE_CLASS_ENV] = 'Previous'
state = runtime.bootstrap_bundled_sglang('chosen.adapter', project_root=root)
assert state.selector_conflict is None
assert state.project_root == root
assert os.environ[runtime.REQUEST_CACHE_MODULE_ENV] == 'chosen.adapter'
assert os.environ['PYTHONPATH'].split(os.pathsep)[:2] == [package_parent, root]
assert sys.path[:2] == [package_parent, root]
"""
    result = subprocess.run([sys.executable, '-c', code, str(tmp_path), str(package.parent)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_resident_provider_keeps_compile_contract_after_move():
    import pytest
    from omni_flow.compute_flow.llm.backends.sglang.layer_provider import SrtLayerProvider

    with pytest.raises(NotImplementedError, match='regional compile'):
        SrtLayerProvider.compile_policy({'mode': 'regional'})


def test_sglang_create_engine_disables_symm_mem_multicast_below_tp4(monkeypatch):
    from types import SimpleNamespace
    from omni_flow.compute_flow.llm.backends.sglang import engine as sglang_engine
    from omni_flow.compute_flow.llm.backends.sglang import initialization

    seen = []
    monkeypatch.setattr(initialization, 'refresh_single_node_dist_init_addr', lambda _args: None)
    monkeypatch.setattr(
        sglang_engine.SglangEngineAdapter,
        'create',
        classmethod(lambda cls, **kwargs: seen.append((kwargs['server_args'].tp_size, os.environ.get('TORCH_SYMM_MEM_DISABLE_MULTICAST')))),
    )

    monkeypatch.delenv('TORCH_SYMM_MEM_DISABLE_MULTICAST', raising=False)
    initialization.SglangStartup.create_engine(SimpleNamespace(tp_size=2))
    assert seen[-1] == (2, '1')

    monkeypatch.delenv('TORCH_SYMM_MEM_DISABLE_MULTICAST', raising=False)
    initialization.SglangStartup.create_engine(SimpleNamespace(tp_size=4))
    assert seen[-1] == (4, None)

    monkeypatch.setenv('TORCH_SYMM_MEM_DISABLE_MULTICAST', '0')
    initialization.SglangStartup.create_engine(SimpleNamespace(tp_size=2))
    assert seen[-1] == (2, '0')
