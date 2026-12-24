"""Python graph DSL capture and loading around native graph values and compilation."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import sys
from enum import Enum, auto
from functools import lru_cache
from pathlib import Path
from threading import RLock
from types import ModuleType
from typing import Any

from omni_flow.control_flow import native
from omni_flow.control_flow._native import Dependency, GlobalParameterInfo, BatchingStrategyInfo, LoadBalanceInfo, DependencyTargetInfo, DownstreamTarget, DownstreamPlan, InterfaceNode, GraphCallNode, Graph as StructuredGraph, StructuredGraphView, CompiledGraph, ActivationPort, FieldMapping, DataEdge, RouteMatcher, SlotPlan, ABCFacetPlan, JoinScope, GroupPlan, GraphCompileError, AmbiguousJoinScopeError, DeadStronglyConnectedComponentError, FoldedPathAnchorError


@lru_cache(maxsize=128)
def _source_tree(filename: str, mtime_ns: int, size: int) -> ast.Module:
    return ast.parse(Path(filename).read_text(encoding="utf-8"), filename=filename)


def _name_shape(node: ast.AST) -> Any:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_name_shape(item) for item in node.elts]
    if isinstance(node, ast.Dict):
        return {
            key.value: _name_shape(value)
            for key, value in zip(node.keys, node.values)
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "attr":
        return _name_shape(node.func.value)
    return None


def _call_source(frame, method: str) -> tuple[list[str | None], dict[str, Any], dict[str, Any]]:
    """Capture syntax that Python objects cannot retain after assignment."""
    filename = frame.f_code.co_filename
    location = {"filename": filename, "line": frame.f_lineno}
    try:
        stat = Path(filename).stat()
        tree = _source_tree(filename, stat.st_mtime_ns, stat.st_size)
    except (OSError, SyntaxError, UnicodeError):
        return [None], {}, location
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == method
        and node.lineno <= frame.f_lineno <= getattr(node, "end_lineno", node.lineno)
    ]
    if not calls:
        return [None], {}, location
    call = min(calls, key=lambda node: (getattr(node, "end_lineno", node.lineno) - node.lineno, node.col_offset))
    names = {keyword.arg: _name_shape(keyword.value) for keyword in call.keywords if keyword.arg}
    output_names: list[str | None] = [None]
    for node in ast.walk(tree):
        value = getattr(node, "value", None)
        if value is not call:
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        else:
            continue
        raw = _name_shape(target)
        output_names = raw if isinstance(raw, list) else [raw]
        break
    return output_names, names, location


# Declaration storage and identity live in Rust. This function is the sole
# Python bridge because caller frames and source syntax belong to Python.

Placeholder = native().Placeholder
InputAttribute = native().InputAttribute
GlobalParameters = native().GlobalParameters
GlobalParametersRef = native().GlobalParametersRef
LoadBalance = native().LoadBalance
RoundRobinLoadBalance = native().RoundRobinLoadBalance
BroadcastLoadBalance = native().BroadcastLoadBalance
KeyedLoadBalance = native().KeyedLoadBalance
SessionLoadBalance = native().SessionLoadBalance
OutputProxy = native().OutputProxy
Role = native().Role
RoleRef = native().RoleRef
Graph = native().DeclarativeGraph


class BatchingStrategy(Enum):
    NoBatching = auto()
    DynamicBatching = auto()
    ContinueBatching = auto()


def _record_method(role, method):
    def record(*args, **kwargs):
        frame = inspect.currentframe()
        try:
            output_names, arg_names, location = _call_source(frame.f_back, method)
        finally:
            del frame
        return role._record(method, args, kwargs, output_names, arg_names, location)
    return record


_DeclarativeGraph = Graph


DATA_FORWARD = 'DATA_FORWARD'
GC_WAIT = 'GC_WAIT'
GC_FINISH = 'GC_FINISH'

ABC_MERGE_GROUP = '__abc__'


class GroupKind(str, Enum):
    DIRECT = 'DIRECT'
    PREFIX_JOIN = 'PREFIX_JOIN'
    ABC = 'ABC'


def compile_graph(graph) -> CompiledGraph:
    structured = graph if isinstance(graph, (StructuredGraph, dict)) else graph.structured_graph
    return CompiledGraph(structured)


def validate_static_plan(plan: CompiledGraph) -> list[str]:
    return plan.query('validate_static_plan')


_IMPORT_LOCK = RLock()


class _RustGraphImports(ast.NodeVisitor):
    """Reject original control-flow imports before executing a graph."""
    @staticmethod
    def check(name):
        legacy_prefixes = (
            'omni_flow.control_flow.graph',
            'omni_flow.control_flow.roles',
            'omni_flow.control_flow.runtime',
            'omni_flow.control_flow.execution',
            'omni_flow.control_flow.discovery',
            'omni_flow.control_flow.transport',
            'omni_flow.control_flow.protocol',
            'omni_flow.control_flow.timeline',
            'omni_flow.control_flow_api',
            'omni_flow.control_flow_rust',
        )
        if any(name == prefix or name.startswith(prefix + '.') for prefix in legacy_prefixes):
            raise ImportError(
                'Original control-flow graph imports are unsupported; '
                'use omni_flow.control_flow.sdk.graph'
            )

    def visit_ImportFrom(self, node):
        if node.module:
            self.check(node.module)
            if node.module == 'omni_flow':
                for alias in node.names:
                    self.check('omni_flow.' + alias.name)

    def visit_Import(self, node):
        for alias in node.names:
            self.check(alias.name)


def _local_names(directory: Path) -> set[str]:
    return {
        path.stem if path.is_file() else path.name
        for path in directory.iterdir()
        if (path.is_file() and path.suffix == ".py")
        or (path.is_dir() and (path / "__init__.py").is_file())
    }


def load_graph_module(file_path: str | Path) -> ModuleType:
    """Execute a graph and restore its local import namespace afterward."""
    path = Path(file_path).resolve(strict=True)
    directory = path.parent
    names = _local_names(directory) | {path.stem}

    def is_local(name: str) -> bool:
        return any(name == local or name.startswith(local + ".") for local in names)

    with _IMPORT_LOCK:
        saved = {name: module for name, module in tuple(sys.modules.items()) if is_local(name)}
        for name in saved:
            del sys.modules[name]
        saved_path = sys.path[:]
        # The graph's own helpers must win over identically named modules from
        # other graph directories. The exact prior path is restored on exit.
        sys.path.insert(0, str(directory))
        try:
            spec = importlib.util.spec_from_file_location(path.stem, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load graph module: {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[path.stem] = module
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            _RustGraphImports().visit(tree)
            exec(compile(tree, str(path), 'exec'), module.__dict__)
            return module
        finally:
            for name in tuple(sys.modules):
                if is_local(name):
                    del sys.modules[name]
            sys.modules.update(saved)
            sys.path[:] = saved_path


def _unique(values):
    seen: set[int] = set()
    for value in values:
        if id(value) not in seen:
            seen.add(id(value))
            yield value


def _unwrap_parameter(value):
    return value[0] if isinstance(value, tuple) and len(value) == 1 and isinstance(value[0], GlobalParameters) else value


def record_graph(file_path: str | Path) -> dict[str, Any]:
    """Extract raw Python records; all graph semantic work remains native."""
    module = load_graph_module(file_path)
    public = {name: value for name, value in vars(module).items() if not name.startswith("_")}
    graph = getattr(module, "graph", None)
    if graph is None:
        graph = _DeclarativeGraph(
            list(_unique(value for value in public.values() if isinstance(value, Role))),
            list(_unique(_unwrap_parameter(value) for value in public.values() if isinstance(_unwrap_parameter(value), GlobalParameters))),
        )
    if not isinstance(graph, _DeclarativeGraph):
        raise TypeError("graph must be an instance of the Rust Graph DSL")

    aliases: dict[int, list[str]] = {}
    for name, value in public.items():
        aliases.setdefault(id(_unwrap_parameter(value)), []).append(name)
    declared_roles = list(_unique(graph.roles))
    declared_parameters = list(_unique(_unwrap_parameter(value) for value in graph.global_parameters))
    roles = list(_unique([
        *(value for value in public.values() if isinstance(value, Role)),
        *declared_roles,
    ]))
    parameters = list(_unique([
        *(_unwrap_parameter(value) for value in public.values() if isinstance(_unwrap_parameter(value), GlobalParameters)),
        *declared_parameters,
    ]))
    role_ids = {id(role): f"r{index}" for index, role in enumerate(roles)}
    parameter_ids = {id(parameter): f"g{index}" for index, parameter in enumerate(parameters)}
    placeholders: dict[int, dict[str, Any]] = {}
    output_ids: dict[int, str] = {}
    role_names = {
        id(role): (aliases[id(role)][-1] if aliases.get(id(role)) else role.name)
        for role in roles
    }

    def parameter_name(parameter):
        return aliases[id(parameter)][-1] if aliases.get(id(parameter)) else (parameter.name or "")

    def encode(value, location: str):
        if isinstance(value, InputAttribute):
            return {"kind": "attribute", "value": encode(value.value, location), "device": value.device}
        if isinstance(value, OutputProxy):
            role_id = role_ids.get(id(value.producer_role))
            if role_id is None:
                # Retain a reference to an omitted producer for the native
                # completeness validator instead of silently adding a role.
                role_id = "omitted:" + (value.producer_role.name or "/".join(aliases.get(id(value.producer_role), [])))
            identity = id(value)
            output_ids.setdefault(identity, f"o{len(output_ids)}")
            return {
                "kind": "output", "call_id": f"{role_id}:c{value.call_index}",
                "role": role_names.get(id(value.producer_role), value.producer_role.name),
                "method": value.producer_method, "identity": output_ids[identity],
                "output_index": value.output_index, "operations": list(value.operations),
                "aliases": aliases.get(identity, []),
            }
        if isinstance(value, Placeholder):
            identity = id(value)
            if identity not in placeholders:
                placeholders[identity] = {"id": f"p{len(placeholders)}", "aliases": aliases.get(identity, [])}
            return {
                "kind": "placeholder", "identity": placeholders[identity]["id"],
                "name": aliases[identity][-1] if aliases.get(identity) else "Placeholder",
            }
        value = _unwrap_parameter(value)
        if isinstance(value, GlobalParameters):
            identity = id(value)
            if identity not in parameter_ids:
                parameter_ids[identity] = f"g{len(parameters)}"
                parameters.append(value)
            return {"kind": "global_parameter", "identity": parameter_ids[identity], "name": parameter_name(value)}
        if isinstance(value, BatchingStrategy):
            return {"name": value.name, "details": {}}
        if isinstance(value, LoadBalance):
            return {"name": type(value).__name__, "details": value.to_dict()}
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError(f"{location}: graph dictionaries must have string keys")
            return {key: encode(item, location + "." + key) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item, f"{location}[{index}]") for index, item in enumerate(value)]
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        raise TypeError(f"{location}: unsupported graph Python object {type(value).__name__}")

    role_records = []
    for role in roles:
        role_id = role_ids[id(role)]
        calls = []
        for index, call in enumerate(role._calls):
            call_id = f"{role_id}:c{index}"
            calls.append({
                "call_id": call_id, "method": call["method"],
                "args": encode(call["args"], call_id + ".args"),
                "kwargs": encode(call["kwargs"], call_id + ".kwargs"),
                "output_num": call["output_count"], "output_names": call["output_names"],
                "arg_names": call["arg_names"], "location": call["location"],
            })
        role_records.append({
            "name": role_names[id(role)], "identity": role_id,
            "aliases": aliases.get(id(role), []), "is_ref": role.is_ref,
            "launch_order": int(role.launch_order) if role.launch_order is not None else 0,
            "needs_kv_pool_barrier": role.needs_kv_pool_barrier,
            "calls": calls,
        })
    bindings = {}
    output_names: dict[str, dict[str, str]] = {}
    for name, value in public.items():
        value = _unwrap_parameter(value)
        if isinstance(value, (OutputProxy, Placeholder, GlobalParameters, InputAttribute)):
            bindings[name] = encode(value, "bindings." + name)
        if isinstance(value, OutputProxy):
            role_id = role_ids.get(id(value.producer_role), "omitted")
            output_names.setdefault(f"{role_id}:c{value.call_index}", {})[str(value.output_index)] = name
    result = {
        "record_version": 2,
        "source_path": str(Path(file_path).resolve()),
        "roles": role_records,
        "global_parameters": [{
            "identity": parameter_ids[id(parameter)], "name": parameter_name(parameter),
            "params": {
                "name": parameter.name or parameter_name(parameter),
                "equivalent": parameter.equivalent,
                "is_ref": bool(getattr(parameter, "is_ref", False)),
                **(
                    {"subscribers": parameter.subscribers}
                    if getattr(parameter, "subscribers", None) is not None
                    else {}
                ),
                **(
                    {"topology": parameter.topology}
                    if getattr(parameter, "topology", None) is not None
                    else {}
                ),
            },
            "aliases": aliases.get(id(parameter), []),
        } for parameter in parameters],
        "declared_roles": [role_names[id(role)] for role in declared_roles],
        "declared_global_parameters": [parameter_name(parameter) for parameter in declared_parameters],
        "bindings": bindings,
        "output_names": output_names,
    }
    # Guard the language-neutral boundary without changing native graph rules.
    return result


def record_graph_json(file_path: str | Path) -> str:
    return json.dumps(record_graph(file_path), allow_nan=False, separators=(",", ":"))


class GraphParser:
    """Execute the Python DSL, then delegate graph semantics to native Rust."""
    def __init__(self, graph_path: str | Path, cur_role=None):
        self.graph_path = str(Path(graph_path).resolve())
        self.cur_role = cur_role
        self.role = cur_role
        self.records = record_graph(graph_path)
        self.structured_graph = native().build_graph(self.records)

    def compile(self):
        return compile_graph(self)

    def _query(self, operation, role, interface, **args):
        return self.structured_graph.query(operation, role, interface, **args)

    def get_loadbalance_strategy(self, role, interface):
        value = self._query('get_loadbalance_strategy', role, interface)
        return globals()[value['name']](**value['details'])

    def get_batching_strategy(self, role, interface):
        return BatchingStrategy[self._query('get_batching_strategy', role, interface)]

    def get_interface_name_maps(self, role, interface):
        return tuple(self._query('get_interface_name_maps', role, interface))

    def get_interface_passthrough_keys(self, role, interface):
        return self._query('get_interface_passthrough_keys', role, interface)

    def get_graph_call_name_maps(self, role, interface):
        return tuple(self._query('get_graph_call_name_maps', role, interface))

    def check_sequence_depency(self, source_role, source_interface, root_path):
        return self._query('check_sequence_depency', source_role, source_interface, root_path=root_path)

    def needs_seq_ordering(self, role, interface):
        return self._query('needs_seq_ordering', role, interface)

    def classify_graph_call_keys(self, role, call_name, keys):
        return self._query('classify_graph_call_keys', role, call_name, keys=list(keys))

    def analyze_downstream(self, source_role, source_interface, output_keys,
                           parent_dependence_targets=None, root_path='',
                           active_graph_call_name=None):
        parents = parent_dependence_targets or []
        return self._query('analyze_downstream', source_role, source_interface,
                           output_keys=list(output_keys), parent_dependence_targets=parents,
                           root_path=root_path, active_graph_call_name=active_graph_call_name)

    def analyze_target_reachable(self, next, target):
        return self._query('analyze_target_reachable', '', '', next=next, target=target)


    def get_reachable_global_param_groups(self, source_role, source_interface):
        return self.structured_graph.reachable_global_param_groups(source_role, source_interface)

    def get_reachable_nodes_for_graph_call(self, source_role, source_interface):
        names, nodes = self.structured_graph.reachable_nodes_for_graph_call(source_role, source_interface)
        return names, [tuple(node) for node in nodes]


def _collection(operation, value):
    return native().graph_collection(operation, value)


def derive_graph_id(parser, path):
    return _collection('derive_graph_id', {'graph': parser.structured_graph, 'path': str(path)})


def _lb_info_to_instance(info):
    value = _collection('normalize_load_balance', info)
    return globals()[value['name']](**value['details'])


def build_name_to_gid(graph_parsers):
    return _collection('build_name_to_gid', {
        gid: parser.structured_graph for gid, parser in graph_parsers.items()
    })


def validate_graph_parsers(graph_parsers):
    _collection('validate_graphs', {
        gid: parser.structured_graph for gid, parser in graph_parsers.items()
    })


def assemble_graph_parsers(graph_paths, cur_role=None, role_label='graph'):
    paths = list(graph_paths) if isinstance(graph_paths, (list, tuple)) else [graph_paths]
    structured = _collection('assemble_graphs', {
        'graphs': [[str(path), record_graph(path)] for path in paths if path],
        'role_label': role_label,
    })
    parsers = {}
    for gid, graph in structured.items():
        parser = GraphParser.__new__(GraphParser)
        parser.graph_path = graph_paths
        parser.cur_role = cur_role
        parser.role = cur_role
        parser.structured_graph = graph
        parsers[gid] = parser
    return parsers


def extract_role_flags(graph_path):
    flags = _collection('extract_role_flags', record_graph(graph_path))
    for flag in flags.values():
        flag['kv_pool_resources'] = tuple(flag['kv_pool_resources'])
    return flags


def extract_role_flags_multi(graph_paths):
    paths = list(graph_paths) if isinstance(graph_paths, (list, tuple)) else [graph_paths]
    flags = _collection('merge_role_flags', {
        str(index): record_graph(path) for index, path in enumerate(paths) if path
    })
    for flag in flags.values():
        flag['kv_pool_resources'] = tuple(flag['kv_pool_resources'])
    return flags

__all__ = [
    'Placeholder', 'InputAttribute', 'GlobalParameters', 'GlobalParametersRef',
    'BatchingStrategy', 'LoadBalance', 'RoundRobinLoadBalance',
    'BroadcastLoadBalance', 'KeyedLoadBalance', 'SessionLoadBalance', 'Role',
    'RoleRef', 'Graph', 'OutputProxy', 'StructuredGraph', 'StructuredGraphView',
    'Dependency', 'GlobalParameterInfo', 'BatchingStrategyInfo', 'LoadBalanceInfo',
    'DependencyTargetInfo', 'DownstreamTarget', 'DownstreamPlan',
    'InterfaceNode', 'GraphCallNode', 'GraphParser', 'load_graph_module',
    'record_graph', 'record_graph_json', 'compile_graph', 'validate_static_plan',
    'ABC_MERGE_GROUP', 'CompiledGraph', 'GroupKind', 'ABCFacetPlan',
    'ActivationPort', 'DataEdge', 'FieldMapping', 'GroupPlan', 'JoinScope',
    'RouteMatcher', 'SlotPlan', 'GraphCompileError', 'AmbiguousJoinScopeError',
    'DeadStronglyConnectedComponentError', 'FoldedPathAnchorError',
]
