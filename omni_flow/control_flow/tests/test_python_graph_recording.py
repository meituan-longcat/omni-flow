"""The Rust graph boundary records Python syntax without loading the old core."""
from __future__ import annotations

from test_python_roles import run_python as _run_python
import os
from pathlib import Path
import subprocess
import sys
import pytest


def run_python(source: str):
    # Preserve the embedded graph string's intentional zero-indented lines.
    _run_python('\n'.join(line[8:] if line.startswith('        ') else line for line in source.splitlines()))


def test_compile_observes_mutated_typed_parser_graph():
    source = f'''
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.graph import compile_graph
parser=GraphParser('benchmark/control_flow/graph.py')
node=parser.structured_graph.interface_nodes['worker.interface.constant']
node.config['review_mutation']={{'size':17}}
plan=compile_graph(parser)
assert plan.config_for('worker.interface.constant')['review_mutation']=={{'size':17}}
node.config['review_mutation']['size']=23
next_plan=compile_graph(parser.structured_graph)
assert next_plan.config_for('worker.interface.constant')['review_mutation']=={{'size':23}}
'''
    from test_python_roles import BLOCK_OLD
    _run_python(BLOCK_OLD + source)


def test_compatibility_runners_use_real_parser_for_reference_test_imports():
    from test_python_roles import BLOCK_OLD

    source = f'''
import ast
import sys
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from compat_imports import rewrite_imports as compat_rewrite_imports
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.graph import compile_graph

imports = []
for path in Path('omni_flow/control_flow/tests/fixtures/reference_cases').glob('test_*.py'):
    text = path.read_text(encoding='utf-8')
    for node in ast.parse(text).body:
        if isinstance(node, ast.ImportFrom) and node.module == 'omni_flow.control_flow.tests.legacy_graph_parser':
            imports.append(ast.get_source_segment(text, node))
assert imports, 'reference parser imports were not exercised'
for rewrite in (compat_rewrite_imports,):
    for statement in imports:
        namespace = {{}}
        exec(rewrite(statement), namespace)
        assert namespace['GraphParser'] is GraphParser
    parser = namespace['GraphParser']('benchmark/control_flow/graph.py')
    plan = compile_graph(parser)
    assert plan.nodes == {{'worker.interface.constant', 'entry.graph_call.run'}}
assert not any(name.endswith('.tests.legacy_graph_parser') for name in sys.modules)
'''
    _run_python(BLOCK_OLD + source)


def test_real_graphs_record_without_old_backend_imports():
    run_python('''
        import sys
        from omni_flow.control_flow.sdk.graph import record_graph
        expected = [
            ('benchmark/control_flow/graph.py', 2, 2),
            ('omni_flow/examples/qwen3_omni/graph.py', 6, 7),
            ('omni_flow/examples/cosmos3/graph_forward.py', 6, 7),
        ]
        for path, roles, calls in expected:
            records = record_graph(path)
            assert len(records['roles']) == roles
            assert sum(len(role['calls']) for role in records['roles']) == calls
            if 'benchmark/control_flow' in path or 'qwen3_omni' in path:
                assert not any(role['is_ref'] for role in records['roles'])
        assert not any(name.startswith('omni_flow.control_flow.graph') or name.startswith('omni_flow.control_flow_api') for name in sys.modules)
    ''')


def test_historical_dsl_import_is_rejected_without_loading_original_runtime():
    run_python('''
        import sys, tempfile
        from pathlib import Path
        from omni_flow.control_flow.sdk.graph import GraphParser
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'graph.py'
            path.write_text("""
import omni_flow.control_flow.graph.graph_define
entry = omni_flow.control_flow.graph.graph_define.Role()
worker = omni_flow.control_flow.graph.graph_define.Role()
request = omni_flow.control_flow.graph.graph_define.Placeholder()
answer = worker.double(inputs=[request])
entry._graph_call(name='run', inputs=[request], wait_outputs=[answer])
""")
            try:
                GraphParser(path)
            except ImportError as error:
                assert 'use omni_flow.control_flow.sdk.graph' in str(error)
            else:
                raise AssertionError('historical control-flow imports were accepted')
        assert not any(name.startswith('omni_flow.control_flow.graph') or name.startswith('omni_flow.control_flow_api') for name in sys.modules)
    ''')


def test_records_preserve_call_sites_names_devices_and_dynamic_thresholds():
    run_python('''
        import tempfile
        from pathlib import Path
        from omni_flow.control_flow.sdk.graph import record_graph
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'graph.py'
            path.write_text("""
from omni_flow.control_flow.sdk.graph import Placeholder, Role, GlobalParameters, SessionLoadBalance
entry = Role()
worker = Role()
cache = GlobalParameters(equivalent='kv_cache')
request = Placeholder()
a, count = worker.parse(inputs=[request])
b = worker.run(inputs_or=[[a.attr(device='accelerator')]],
               activate_by_count={'a': [count, 2]},
               global_parameters=[cache], load_balance=SessionLoadBalance())
c = worker.run(inputs=[b], config={'phase': 'second'})
entry._graph_call(name='run', inputs=[request], wait_outputs=[c])
""")
            records = record_graph(path)
            assert records['record_version'] == 2
            calls = next(role['calls'] for role in records['roles'] if role['name'] == 'worker')
            assert [call['method'] for call in calls] == ['parse', 'run', 'run']
            assert calls[0]['output_num'] == 2
            assert calls[0]['output_names'] == ['a', 'count']
            assert calls[1]['kwargs']['inputs_or'][0][0]['kind'] == 'attribute'
            assert calls[1]['kwargs']['inputs_or'][0][0]['device'] == 'accelerator'
            assert calls[1]['arg_names']['inputs_or'] == [['a']]
            threshold = calls[1]['kwargs']['activate_by_count']['a']
            assert threshold[0]['kind'] == 'output' and threshold[0]['output_index'] == 1
            assert threshold[1] == 2
            assert calls[1]['kwargs']['load_balance']['details']['keep_sequential_order'] is True
            assert calls[2]['kwargs']['config'] == {'phase': 'second'}
            assert records['global_parameters'][0]['params']['equivalent'] == 'kv_cache'
    ''')


def test_explicit_graph_inventory_preserves_omissions_for_native_validation():
    run_python('''
        import tempfile
        from pathlib import Path
        from omni_flow.control_flow.sdk.graph import record_graph
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'graph.py'
            path.write_text("""
from omni_flow.control_flow.sdk.graph import Graph, Placeholder, Role, GlobalParameters
entry = Role()
worker = Role()
cache = GlobalParameters()
request = Placeholder()
value = worker.run(inputs=[request], global_parameters=[cache])
entry._graph_call(name='run', inputs=[request], wait_outputs=[value])
graph = Graph(roles=[entry], global_parameters=[])
""")
            records = record_graph(path)
            assert records['declared_roles'] == ['entry']
            assert records['declared_global_parameters'] == []
            assert {role['name'] for role in records['roles']} == {'entry', 'worker'}
            assert [parameter['name'] for parameter in records['global_parameters']] == ['cache']
    ''')


def test_loading_restores_helpers_and_path_on_success_and_failure():
    run_python('''
        import tempfile
        from pathlib import Path
        import sys
        from types import ModuleType
        from omni_flow.control_flow.sdk.graph import load_graph_module
        saved_path = sys.path[:]
        original = ModuleType('shared_helper')
        original.VALUE = 'original'
        sys.modules['shared_helper'] = original
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('one', 'two'):
                directory = root / name
                directory.mkdir()
                (directory / 'shared_helper.py').write_text('VALUE = ' + repr(name))
                (directory / 'graph.py').write_text('import shared_helper\\nVALUE = shared_helper.VALUE\\n')
            assert load_graph_module(root / 'one' / 'graph.py').VALUE == 'one'
            assert load_graph_module(root / 'two' / 'graph.py').VALUE == 'two'
            (root / 'one' / 'graph.py').write_text('import shared_helper\\nraise RuntimeError("fail")\\n')
            try:
                load_graph_module(root / 'one' / 'graph.py')
            except RuntimeError:
                pass
            else:
                raise AssertionError('graph failure swallowed')
        assert sys.modules['shared_helper'] is original
        assert sys.path == saved_path
    ''')


def test_production_transport_imports_field_routing_from_compiled_plans():
    _run_python('''
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.graph import GraphParser
from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport
registry=native().NativeServiceRegistry.connect('entry','127.0.0.1',23456,1)
plan=GraphParser('omni_flow/examples/qwen3_omni/graph.py').compile()
endpoint=dict(role='entry',instance_id='entry',boot_id='test',ip='127.0.0.1',port=23456,ipc_path='',dp_idx=None)
transport=ZmqTransport(endpoint,registry,plans={'qwen':plan})
snapshot=transport._native.snapshot()
expected={name for name in plan.nodes if name.endswith('.encode')}
assert expected and set(snapshot['input_routed_nodes'])==expected
try:
    ZmqTransport(endpoint,registry,plans={'qwen':plan},specs={next(iter(expected)):{'type':'RoundRobin'}})
except ValueError as error:
    assert 'conflicting routing' in str(error)
else:
    raise AssertionError('production routing silently ignored the compiled plan')
''')


def test_qwen_graph_inputs_default_to_source_residency():
    _run_python('''
from omni_flow.control_flow.sdk.graph import GraphParser
parser = GraphParser('omni_flow/examples/qwen3_omni/graph.py')
seen = set()
for node in parser.structured_graph.interface_nodes.values():
    for group in node.inputs_or:
        for dependency in group:
            if dependency.source_output in {'visual_emb', 'input_deepstack_embeds', 'audio_emb'}:
                assert dependency.device == 'auto'
                seen.add(dependency.source_output)
assert seen == {'visual_emb', 'input_deepstack_embeds', 'audio_emb'}, seen
''')
