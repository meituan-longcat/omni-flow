"""Exercise the production constructor's post-engine initialization boundary."""
import ast
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def constructor_tail():
    path = Path(__file__).resolve().parents[2] / 'llm_backend.py'
    tree = ast.parse(path.read_text())
    backend = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'LlmBackend')
    init = next(n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    boundary = next(n for n in init.body if isinstance(n, ast.Try)
                    and isinstance(n.body[0], ast.Expr)
                    and isinstance(n.body[0].value, ast.Call)
                    and isinstance(n.body[0].value.func, ast.Attribute)
                    and n.body[0].value.func.attr == '__init_storage')
    fn = ast.FunctionDef(name='initialize', args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg='self'), ast.arg(arg='freeze_on_start')], kwonlyargs=[],
        kw_defaults=[], defaults=[]), body=[boundary], decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    namespace = {'logger': logging.getLogger(__name__),
                 '__package__': 'omni_flow.compute_flow.llm', '__name__': __name__}
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace['initialize']


STAGES = ['storage', 'checkpoint', 'post', 'serving', 'native', 'gc', 'start']


@pytest.mark.parametrize('stage', [*STAGES, None])
@pytest.mark.parametrize('cleanup_fails', [False, True])
def test_startup_drain_preserves_errors_and_order(stage, cleanup_fails, monkeypatch):
    events = []
    startup_error = ValueError('invalid schema')
    cleanup_error = ConnectionError('daemon unavailable')

    def step(name, result=None):
        def run(*args):
            events.append(name)
            if stage == name:
                raise startup_error
            return result
        return run

    def shutdown():
        events.append('shutdown')
        if cleanup_fails:
            raise cleanup_error

    adapter = SimpleNamespace(data_parallel_size=1, shutdown_startup=shutdown,
                              checkpoint_output_plan=step('checkpoint', {'fields': []}))
    monkeypatch.setitem(sys.modules, 'omni_flow.compute_flow.llm.serving',
                        SimpleNamespace(initialize_serving_binding=step('serving')))
    owner = SimpleNamespace(__init_storage=step('storage'), _engine_adapter=adapter,
                            _local_dp_routes=[0], memory_manager=object(),
                            _install_native_generate=step('native'),
                            _post_engine_init=step('post'), _configure_startup_gc=step('gc'),
                            start=step('start'))
    if stage is None:
        constructor_tail()(owner, False)
        assert events == STAGES
    elif cleanup_fails:
        with pytest.raises(BaseExceptionGroup) as caught:
            constructor_tail()(owner, False)
        assert caught.value.exceptions == (startup_error, cleanup_error)
        assert events[-1] == 'shutdown'
    else:
        with pytest.raises(ValueError) as caught:
            constructor_tail()(owner, False)
        assert caught.value is startup_error
        assert events[-1] == 'shutdown'
    if stage is not None:
        assert events[:-1] == STAGES[:STAGES.index(stage) + 1]
