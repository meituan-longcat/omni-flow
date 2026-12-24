"""Keep original real-process cluster cases with native reducer diagnostics.

The temporary harness has a standalone module name so multiprocessing.spawn can
import it without inheriting pytest's synthetic package. Children load the same
explicit extension and forbid the original control-flow backend. The native ZMQ
server replaces the Python server. Contexts, warm reducers and active membership
come from their real native owners; this fixed graph's sole interface is work.
"""
import ast


def harness(source, native_library):
    tree = ast.parse(source)
    future = next(node for node in tree.body
                  if isinstance(node, ast.ImportFrom) and node.module == '__future__')
    lines = source.splitlines(keepends=True)
    bootstrap = f'''
import importlib.abc as _abc
import importlib.util as _util
import sys as _sys
import omni_flow.control_flow as _package
if 'omni_flow.control_flow._native' not in _sys.modules:
    _spec = _util.spec_from_file_location('omni_flow.control_flow._native', {str(native_library.resolve())!r})
    _extension = _util.module_from_spec(_spec)
    _sys.modules[_spec.name] = _extension
    _spec.loader.exec_module(_extension)
    _package._native = _extension
from omni_flow.control_flow.sdk.protocol import RequestKey as _RequestKey
class _BlockOriginal(_abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        legacy = ('omni_flow.control_flow_api', 'omni_flow.control_flow_rust',
                  'omni_flow.control_flow.roles', 'omni_flow.control_flow.graph',
                  'omni_flow.control_flow.runtime', 'omni_flow.control_flow.execution')
        if any(fullname == p or fullname.startswith(p + '.') for p in legacy):
            raise ImportError('old backend dependency forbidden: ' + fullname)
_sys.meta_path.insert(0, _BlockOriginal())
'''
    lines.insert(future.end_lineno, bootstrap)
    source = ''.join(lines)
    # This harness exercises real Redis discovery and native RPC. The Python
    # registry diagnostics used by mock Redis tests are not a transport owner.
    source = source.replace(
        'from omni_flow.control_flow.tests.discovery_diagnostics import ServiceRegistry',
        'from omni_flow.control_flow._native import NativeServiceRegistry as ServiceRegistry')
    source = source.replace('registry = ServiceRegistry(', 'registry = ServiceRegistry.connect(')
    source = source.replace('len(getattr(engine, "_contexts", {}))',
                            'len(engine._native.contexts())')
    source = source.replace('"tasks": sorted(tasks),', '''"tasks": sorted(tasks),
                        "warm_native_reducers": sum(
                            engine._native.runtime_count
                            for engine in role._engines.values()
                        ),''')
    source = source.replace('''with role._active_cancel_lock:
                        cancel_interfaces = sorted(
                            (
                                request.session_id,
                                request.gc_id,
                                interface,
                            )
                            for request, interface
                            in role._active_cancel_interfaces
                        )''', '''cancel_interfaces = sorted(
                        (request["session_id"], request["gc_id"], "work")
                        for engine in role._engines.values()
                        for detail in engine._native.snapshot()["context_details"]
                        for request in [detail["request"]]
                        if role._active_cancel_interfaces.contains(_RequestKey(**request), "work")
                    )''')
    return source


def cases(source):
    source = source.replace(
        'from omni_flow.control_flow.tests.cluster.harness import',
        'from rust_compat_cluster_harness import')
    source = source.replace('''assert [
                name for name in selected["tasks"]
                if name.startswith("token-path-reducer:")
            ], selected''', '''assert selected["warm_native_reducers"] > 0, selected''')
    return source
