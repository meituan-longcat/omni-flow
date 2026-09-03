"""Field-sensitive static compiler for token-path control flow.

This module contains no runtime state.  It converts the parser's structured
graph into immutable activation ports, group plans, route matchers and causal
target slices.  Runtime code must query this plan instead of re-analysing the
DSL or guessing occurrence roots from message arrival order.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


NodeKey = str
GroupId = str
SlotId = str
ABC_MERGE_GROUP = "__abc__"

DATA_FORWARD = "DATA_FORWARD"
GC_WAIT = "GC_WAIT"
GC_FINISH = "GC_FINISH"


class GraphCompileError(ValueError):
    """Base class for deterministic, user-actionable graph errors."""


class AmbiguousJoinScopeError(GraphCompileError):
    """A prefix join has no unique real occurrence anchor."""


class DeadStronglyConnectedComponentError(GraphCompileError):
    """A cyclic component has no external causal root."""


class FoldedPathAnchorError(GraphCompileError):
    """An ABC fold can erase an anchor needed by a downstream prefix join."""


class GroupKind(str, Enum):
    DIRECT = "DIRECT"
    PREFIX_JOIN = "PREFIX_JOIN"
    ABC = "ABC"


@dataclass(frozen=True, order=True)
class ActivationPort:
    node_key: NodeKey
    group_id: GroupId
    signal_kind: str = DATA_FORWARD

    @property
    def key(self) -> str:
        return f"{self.node_key}#{self.group_id}"


@dataclass(frozen=True)
class FieldMapping:
    source_field: str
    target_field: str


@dataclass(frozen=True)
class DataEdge:
    edge_id: str
    source_node: NodeKey
    target_port: ActivationPort
    field_mapping: FieldMapping
    signal_kind: str = DATA_FORWARD

@dataclass(frozen=True)
class RouteMatcher:
    """Locate the latest statically legal occurrence anchor in a token path.

    A folded upstream join may omit intermediate graph nodes, therefore route
    matching intentionally does not demand adjacent token pairs to be adjacent
    static edges.  Delivery routing has already established the provider; this
    matcher verifies the provider and chooses the right-most legal anchor.
    """

    anchor_node: NodeKey
    provider_node: NodeKey
    target_slice: FrozenSet[NodeKey]

    def locate_anchor(self, path: Sequence[Any], provider_node: Optional[str] = None) -> int:
        provider = provider_node or self.provider_node
        if provider != self.provider_node:
            raise ValueError(
                f"route provider mismatch: expected {self.provider_node!r}, got {provider!r}"
            )
        for index in range(len(path) - 1, -1, -1):
            if getattr(path[index], "node_key", None) == self.anchor_node:
                return index
        raise ValueError(
            f"token path has no legal anchor {self.anchor_node!r} for provider "
            f"{self.provider_node!r}; nodes="
            f"{[getattr(token, 'node_key', None) for token in path]!r}"
        )

    def occurrence_prefix(
        self, path: Sequence[Any], provider_node: Optional[str] = None
    ) -> Tuple[Any, ...]:
        index = self.locate_anchor(path, provider_node)
        return tuple(path[: index + 1])

    def matches(self, path: Sequence[Any], provider_node: Optional[str] = None) -> bool:
        try:
            self.locate_anchor(path, provider_node)
            return True
        except ValueError:
            return False


@dataclass(frozen=True)
class SlotPlan:
    slot_id: SlotId
    source_node: NodeKey
    source_group: GroupId
    fields: Tuple[FieldMapping, ...]
    route_matcher: Optional[RouteMatcher] = None
    target_slice: FrozenSet[NodeKey] = frozenset()

    @property
    def required_fields(self) -> FrozenSet[str]:
        return frozenset(mapping.target_field for mapping in self.fields)


@dataclass(frozen=True)
class ABCFacetPlan:
    """One original ``inputs_or`` facet retained by an ABC merge plan."""

    group_id: GroupId
    required_fields: FrozenSet[str]
    trigger_fields: FrozenSet[str]
    slot_ids: Tuple[SlotId, ...]


@dataclass(frozen=True)
class JoinScope:
    sink_port: ActivationPort
    anchor_port: ActivationPort
    anchor_component: FrozenSet[NodeKey]
    slot_matchers: Mapping[SlotId, RouteMatcher]

    def matcher_for(self, slot_id: SlotId) -> RouteMatcher:
        try:
            return self.slot_matchers[slot_id]
        except KeyError as exc:
            raise KeyError(
                f"join {self.sink_port.key} has no slot {slot_id!r}; "
                f"known={sorted(self.slot_matchers)}"
            ) from exc


@dataclass(frozen=True)
class GroupPlan:
    port: ActivationPort
    kind: GroupKind
    required_fields: FrozenSet[str]
    slots: Tuple[SlotPlan, ...]
    join_scope: Optional[JoinScope] = None
    # ABC only: target field -> int, dynamic count-field name, or tuple of
    # terms whose values are summed at runtime.
    count_thresholds: Mapping[str, Any] = field(default_factory=dict)
    source_groups: Tuple[GroupId, ...] = ()
    # PREFIX_JOIN + SLB only.  This is a logical occurrence lane, shared by
    # every sink group anchored at the same static root.  It is deliberately
    # independent of provider routes and slots.
    order_lane_id: Optional[str] = None
    order_expected_groups: Tuple[GroupId, ...] = ()
    abc_facets: Tuple[ABCFacetPlan, ...] = ()

    def slot(self, slot_id: SlotId) -> SlotPlan:
        for slot in self.slots:
            if slot.slot_id == slot_id:
                return slot
        raise KeyError(f"group {self.port.key} has no slot {slot_id!r}")


@dataclass
class CompiledGraph:
    """Immutable-by-convention result of :func:`compile_graph`."""

    interface_nodes: Dict[NodeKey, Any]
    graph_call_nodes: Dict[NodeKey, Any]
    ports: Dict[Tuple[NodeKey, GroupId], ActivationPort]
    groups: Dict[Tuple[NodeKey, GroupId], GroupPlan]
    edges: Dict[str, DataEdge]
    edges_into: Dict[Tuple[NodeKey, GroupId], Tuple[DataEdge, ...]]
    edges_out_of: Dict[NodeKey, Tuple[DataEdge, ...]]
    sccs: Tuple[FrozenSet[NodeKey], ...]
    component_of: Dict[NodeKey, int]
    condensation_successors: Dict[int, FrozenSet[int]]
    condensation_predecessors: Dict[int, FrozenSet[int]]
    _input_name_map: Dict[NodeKey, Dict[str, str]] = field(default_factory=dict)
    _input_devices: Dict[Tuple[NodeKey, GroupId], Dict[str, str]] = field(
        default_factory=dict
    )
    _output_name_map: Dict[NodeKey, Dict[str, str]] = field(default_factory=dict)
    _name_map_pairs: Dict[NodeKey, Tuple[str, ...]] = field(default_factory=dict)
    _passthrough: Dict[NodeKey, Dict[str, Dict[str, Any]]] = field(default_factory=dict)
    _config: Dict[NodeKey, Dict[str, Any]] = field(default_factory=dict)
    _batching: Dict[NodeKey, str] = field(default_factory=dict)
    _slb_nodes: FrozenSet[NodeKey] = frozenset()
    _gc_sink_kind: Dict[Tuple[NodeKey, GroupId], str] = field(default_factory=dict)

    @property
    def nodes(self) -> Set[NodeKey]:
        return set(self.interface_nodes) | set(self.graph_call_nodes)

    def or_groups(self, node: NodeKey) -> List[GroupId]:
        return [gid for n, gid in self.groups if n == node]

    def group_plan(self, node: NodeKey, group: GroupId) -> GroupPlan:
        try:
            return self.groups[(node, group)]
        except KeyError as exc:
            raise KeyError(
                f"unknown activation port {node}#{group}; "
                f"known={self.or_groups(node)}"
            ) from exc

    def group_kind(self, node: NodeKey, group: GroupId) -> GroupKind:
        return self.group_plan(node, group).kind

    def join_scope_for(self, node: NodeKey, group: GroupId) -> Optional[JoinScope]:
        return self.group_plan(node, group).join_scope

    def route_matcher(self, node: NodeKey, group: GroupId, slot: SlotId) -> RouteMatcher:
        scope = self.join_scope_for(node, group)
        if scope is None:
            raise KeyError(f"{node}#{group} is not a prefix join")
        return scope.matcher_for(slot)

    def has_bucket(self, node: NodeKey, group: GroupId) -> bool:
        return self.group_kind(node, group) is not GroupKind.DIRECT

    def is_join(self, node: NodeKey, group: GroupId) -> bool:
        return self.group_kind(node, group) is GroupKind.PREFIX_JOIN

    def is_abc_merge_node(self, node: NodeKey) -> bool:
        return (node, ABC_MERGE_GROUP) in self.groups

    def slots(self, node: NodeKey, group: GroupId) -> Dict[SlotId, NodeKey]:
        return {
            slot.slot_id: slot.source_node
            for slot in self.group_plan(node, group).slots
        }

    def direct_predecessors(self, node: NodeKey, group: GroupId) -> Set[NodeKey]:
        return set(self.slots(node, group).values())

    def slot_required_fields(
        self, node: NodeKey, group: GroupId
    ) -> Dict[SlotId, FrozenSet[str]]:
        return {
            slot.slot_id: slot.required_fields
            for slot in self.group_plan(node, group).slots
        }

    def dst_input_keys(self, node: NodeKey, group: GroupId) -> FrozenSet[str]:
        return self.group_plan(node, group).required_fields

    def is_slb(self, node: NodeKey) -> bool:
        return node in self._slb_nodes

    def gc_sink_kind(self, node: NodeKey, group: GroupId) -> Optional[str]:
        return self._gc_sink_kind.get((node, group))

    def input_name_map(self, node: NodeKey) -> Dict[str, str]:
        return dict(self._input_name_map.get(node, {}))

    def input_devices(self, node: NodeKey, group: GroupId) -> Dict[str, str]:
        """Return raw input field -> consumer residency for one delivery."""

        return dict(self._input_devices.get((node, group), {}))

    def output_name_map(self, node: NodeKey) -> Dict[str, str]:
        return dict(self._output_name_map.get(node, {}))

    def name_map_pairs(self, node: NodeKey) -> Tuple[str, ...]:
        return self._name_map_pairs.get(node, ())

    def passthrough_keys(self, node: NodeKey) -> Dict[str, Dict[str, Any]]:
        return {key: dict(value) for key, value in self._passthrough.get(node, {}).items()}

    def config_for(self, node: NodeKey) -> Dict[str, Any]:
        return dict(self._config.get(node, {}))

    def batching_strategy(self, node: NodeKey) -> str:
        return self._batching.get(node, "NoBatching")

    def field_count_thresholds(self, node: NodeKey) -> Dict[str, int]:
        group = self.groups.get((node, ABC_MERGE_GROUP))
        if group is None:
            return {}
        return {
            field: value
            for field, value in group.count_thresholds.items()
            if isinstance(value, int) and not isinstance(value, bool)
        }

    def field_dynamic_count(self, node: NodeKey) -> Dict[str, Any]:
        group = self.groups.get((node, ABC_MERGE_GROUP))
        if group is None:
            return {}
        result: Dict[str, Any] = {}
        for field, value in group.count_thresholds.items():
            if isinstance(value, str):
                result[field] = value
            elif isinstance(value, tuple):
                dynamic_terms = tuple(
                    term for term in value if isinstance(term, str)
                )
                if dynamic_terms:
                    result[field] = dynamic_terms
        return result


def _field(local_name: Optional[str]) -> str:
    if not local_name:
        return "_unnamed"
    if local_name.startswith("Placeholder"):
        marker = 'name="'
        start = local_name.find(marker)
        if start >= 0:
            start += len(marker)
            end = local_name.find('"', start)
            if end >= 0:
                return local_name[start:end]
    return local_name.rsplit(".", 1)[-1]


def _dependency_source(dependency: Any) -> Optional[Tuple[NodeKey, str]]:
    source = str(getattr(dependency, "source", "unknown"))
    if source == "unknown" or source.startswith("Placeholder"):
        return None
    parts = source.split(".")
    output = getattr(dependency, "source_output", None)
    if len(parts) >= 3 and parts[1] in {"interface", "graph_call"}:
        node = ".".join(parts[:3])
        return node, str(output if output is not None else (parts[3] if len(parts) > 3 else _field(getattr(dependency, "local_name", None))))
    return source, str(output or _field(getattr(dependency, "local_name", None)))


def _groups_for_node(node: Any, *, abc: bool) -> List[Tuple[GroupId, Sequence[Any], str]]:
    groups: List[Tuple[GroupId, Sequence[Any], str]] = []
    inputs = list(getattr(node, "inputs_or", ()) or ())
    if abc:
        merged = [dependency for group in inputs for dependency in group]
        groups.append((ABC_MERGE_GROUP, merged, DATA_FORWARD))
    else:
        groups.extend((f"input_{index}", group, DATA_FORWARD) for index, group in enumerate(inputs))
    # ABC applies only to graph-call inputs, never to its result sinks.
    groups.extend(
        (f"wait_{index}", group, GC_WAIT)
        for index, group in enumerate(getattr(node, "wait_outputs_or", ()) or ())
    )
    groups.extend(
        (f"finish_{index}", group, GC_FINISH)
        for index, group in enumerate(getattr(node, "finish_flags_or", ()) or ())
    )
    return groups


def _input_devices_for_dependencies(
    port_key: str, dependencies: Sequence[Any]
) -> Dict[str, str]:
    """Validate and collect consumer residency for one logical input group."""

    devices: Dict[str, str] = {}
    for dependency in dependencies:
        field = _field(getattr(dependency, "local_name", None))
        device = getattr(dependency, "device", "cpu")
        if device not in ("cpu", "accelerator"):
            raise GraphCompileError(
                f"{port_key} field {field!r} has invalid device {device!r}; "
                "expected 'cpu' or 'accelerator'"
            )
        previous = devices.get(field)
        if previous is not None and previous != device:
            raise GraphCompileError(
                f"{port_key} field {field!r} has conflicting input devices: "
                f"{previous!r} and {device!r}"
            )
        devices[field] = device
    return devices


def _node_name(node: Any) -> NodeKey:
    return str(node.full_name)


def _tarjan(nodes: Iterable[NodeKey], successors: Mapping[NodeKey, Set[NodeKey]]) -> List[FrozenSet[NodeKey]]:
    index = 0
    stack: List[NodeKey] = []
    on_stack: Set[NodeKey] = set()
    indices: Dict[NodeKey, int] = {}
    low: Dict[NodeKey, int] = {}
    result: List[FrozenSet[NodeKey]] = []

    def visit(node: NodeKey) -> None:
        nonlocal index
        indices[node] = low[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for child in sorted(successors.get(node, ())):
            if child not in indices:
                visit(child)
                low[node] = min(low[node], low[child])
            elif child in on_stack:
                low[node] = min(low[node], indices[child])
        if low[node] == indices[node]:
            component: Set[NodeKey] = set()
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.add(member)
                if member == node:
                    break
            result.append(frozenset(component))

    for node in sorted(nodes):
        if node not in indices:
            visit(node)
    return result


def _reachable(start: int, successors: Mapping[int, FrozenSet[int]]) -> Set[int]:
    seen = {start}
    todo = [start]
    while todo:
        current = todo.pop()
        for child in successors.get(current, frozenset()):
            if child not in seen:
                seen.add(child)
                todo.append(child)
    return seen


def _reverse_reachable(start: int, predecessors: Mapping[int, FrozenSet[int]]) -> Set[int]:
    return _reachable(start, predecessors)


def _dominators(
    component_count: int,
    predecessors: Mapping[int, FrozenSet[int]],
    roots: Set[int],
) -> Dict[int, Set[int]]:
    """Classic iterative dominators with an implicit virtual root (-1)."""
    virtual = -1
    universe = set(range(component_count)) | {virtual}
    dom: Dict[int, Set[int]] = {virtual: {virtual}}
    for component in range(component_count):
        dom[component] = {virtual, component} if component in roots else set(universe)
    changed = True
    while changed:
        changed = False
        for component in range(component_count):
            preds = set(predecessors.get(component, frozenset()))
            if component in roots:
                preds.add(virtual)
            if not preds:
                preds.add(virtual)
            intersection = set.intersection(*(dom[pred] for pred in preds))
            updated = {component} | intersection
            if updated != dom[component]:
                dom[component] = updated
                changed = True
    return dom


def _nearest_common_dominator(
    provider_components: Sequence[int],
    dominators: Mapping[int, Set[int]],
) -> int:
    common = set.intersection(*(set(dominators[component]) for component in provider_components))
    common.discard(-1)
    if not common:
        raise AmbiguousJoinScopeError("providers only share the virtual graph root")
    # Dominators of a vertex form a chain.  The member dominated by every other
    # common member is the unique closest one.
    closest = [
        candidate
        for candidate in common
        if all(other in dominators[candidate] for other in common)
    ]
    if len(closest) != 1:
        raise AmbiguousJoinScopeError(
            f"common dominators have no unique closest member: {sorted(common)}"
        )
    return closest[0]


def _threshold_identity(value: Any) -> Tuple[str, Any]:
    if isinstance(value, (list, tuple)):
        terms_list = []
        for item in value:
            kind, term = _threshold_identity(item)
            terms_list.extend(term if kind == "sum" else (term,))
        terms = tuple(terms_list)
        if not terms:
            return "static", 0
        if all(
            isinstance(term, int) and not isinstance(term, bool)
            for term in terms
        ):
            return "static", sum(terms)
        return "sum", terms
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise GraphCompileError(
                f"activate_by_count threshold must be >= 0, got {value}"
            )
        return "static", value
    name = getattr(value, "local_name", None) or getattr(value, "name", None)
    if not name:
        raise GraphCompileError(
            f"dynamic activate_by_count value has no field identity: {value!r}"
        )
    return "dynamic", _field(str(name))


def _abc_thresholds(node: Any) -> Dict[str, Any]:
    declared = dict(getattr(node, "activate_by_count", {}) or {})
    normalized_declared = {
        _field(str(key)): _threshold_identity(value)
        for key, value in declared.items()
    }
    input_fields = {
        _field(getattr(dependency, "local_name", None))
        for dependencies in (getattr(node, "inputs_or", ()) or ())
        for dependency in dependencies
    }
    unknown = sorted(set(normalized_declared) - input_fields)
    if unknown:
        raise GraphCompileError(
            f"{_node_name(node)} activate_by_count trigger fields are not present "
            f"in inputs_or: {unknown}"
        )
    # Counts are opt-in at field level. Facets without a declared trigger do
    # not add an implicit readiness check; fields beside a trigger remain its
    # path-correlated companions.
    return {field: identity[1] for field, identity in normalized_declared.items()}


def compile_graph(graph: Any) -> CompiledGraph:
    """Compile a parser ``structured_graph`` into a token-path static plan."""
    interface_nodes = dict(getattr(graph, "interface_nodes", {}) or {})
    graph_call_nodes = dict(getattr(graph, "graph_call_nodes", {}) or {})
    all_nodes: Dict[NodeKey, Any] = {**interface_nodes, **graph_call_nodes}
    ports: Dict[Tuple[NodeKey, GroupId], ActivationPort] = {}
    raw_groups: Dict[Tuple[NodeKey, GroupId], Tuple[Any, Sequence[Any], str, Tuple[GroupId, ...]]] = {}
    edge_table: Dict[str, DataEdge] = {}
    into: Dict[Tuple[NodeKey, GroupId], List[DataEdge]] = defaultdict(list)
    out: Dict[NodeKey, List[DataEdge]] = defaultdict(list)
    external_roots: Set[NodeKey] = set(graph_call_nodes)
    gc_sink_kind: Dict[Tuple[NodeKey, GroupId], str] = {}
    input_devices: Dict[Tuple[NodeKey, GroupId], Dict[str, str]] = {}

    for node_key, node in all_nodes.items():
        abc = bool(getattr(node, "activate_by_count", {}) or {})
        original_inputs = tuple(getattr(node, "inputs_or", ()) or ())
        input_group_ids = tuple(
            f"input_{index}" for index, _ in enumerate(original_inputs)
        )
        # ABC uses one synthetic activation port internally, but deliveries
        # retain their original input_N facet identity.  Residency belongs to
        # that concrete consumption edge, so preserve one map per facet.  In
        # particular, the same local field may legitimately request CPU in
        # one facet and accelerator in another.
        if abc:
            for original_group, original_dependencies in zip(
                input_group_ids, original_inputs
            ):
                input_devices[(node_key, original_group)] = (
                    _input_devices_for_dependencies(
                        f"{node_key}#{original_group}", original_dependencies
                    )
                )
        for group_id, dependencies, signal_kind in _groups_for_node(node, abc=abc):
            port = ActivationPort(node_key, group_id, signal_kind)
            ports[(node_key, group_id)] = port
            source_groups = input_group_ids if group_id == ABC_MERGE_GROUP else (group_id,)
            raw_groups[(node_key, group_id)] = (node, dependencies, signal_kind, source_groups)
            if signal_kind == GC_WAIT:
                gc_sink_kind[(node_key, group_id)] = "wait"
            elif signal_kind == GC_FINISH:
                gc_sink_kind[(node_key, group_id)] = "finish"
            group_devices = (
                {}
                if group_id == ABC_MERGE_GROUP
                else _input_devices_for_dependencies(port.key, dependencies)
            )
            for ordinal, dependency in enumerate(dependencies):
                target_field = _field(getattr(dependency, "local_name", None))
                source = _dependency_source(dependency)
                if source is None:
                    external_roots.add(node_key)
                    continue
                source_node, source_field = source
                if source_node not in all_nodes:
                    raise GraphCompileError(
                        f"{port.key} field {_field(getattr(dependency, 'local_name', None))!r} "
                        f"references unknown producer {source_node!r}"
                    )
                edge_id = f"{source_node}->{port.key}:{source_field}->{target_field}:{ordinal}"
                edge = DataEdge(
                    edge_id=edge_id,
                    source_node=source_node,
                    target_port=port,
                    field_mapping=FieldMapping(source_field, target_field),
                    signal_kind=signal_kind,
                )
                edge_table[edge_id] = edge
                into[(node_key, group_id)].append(edge)
                out[source_node].append(edge)
            if group_id != ABC_MERGE_GROUP:
                input_devices[(node_key, group_id)] = group_devices

    # Only forward data participates in occurrence/dominator topology.  GC sink
    # wait/finish feedback must never manufacture a causal root or SCC.
    successors: Dict[NodeKey, Set[NodeKey]] = defaultdict(set)
    predecessors: Dict[NodeKey, Set[NodeKey]] = defaultdict(set)
    for edge in edge_table.values():
        if edge.signal_kind != DATA_FORWARD:
            continue
        target_node = edge.target_port.node_key
        successors[edge.source_node].add(target_node)
        predecessors[target_node].add(edge.source_node)

    sccs = _tarjan(all_nodes, successors)
    component_of = {
        node: component_id
        for component_id, component in enumerate(sccs)
        for node in component
    }
    component_successors_mut: Dict[int, Set[int]] = defaultdict(set)
    component_predecessors_mut: Dict[int, Set[int]] = defaultdict(set)
    self_loops: Set[NodeKey] = set()
    for source, children in successors.items():
        for target in children:
            source_component = component_of[source]
            target_component = component_of[target]
            if source == target:
                self_loops.add(source)
            if source_component != target_component:
                component_successors_mut[source_component].add(target_component)
                component_predecessors_mut[target_component].add(source_component)
    component_successors = {
        index: frozenset(component_successors_mut.get(index, set()))
        for index in range(len(sccs))
    }
    component_predecessors = {
        index: frozenset(component_predecessors_mut.get(index, set()))
        for index in range(len(sccs))
    }

    root_components = {component_of[node] for node in external_roots}
    for component_id, component in enumerate(sccs):
        cyclic = len(component) > 1 or any(node in self_loops for node in component)
        if (
            cyclic
            and not component_predecessors[component_id]
            and component_id not in root_components
        ):
            raise DeadStronglyConnectedComponentError(
                "cyclic component has no graph-call/external root and can never be "
                f"activated: nodes={sorted(component)}"
            )

    # Zero-indegree components are included in dominator analysis so diagnostic
    # behaviour remains deterministic; separate roots still meet only virtually.
    dominator_roots = set(root_components) | {
        component for component in range(len(sccs))
        if not component_predecessors[component]
    }
    dominators = _dominators(len(sccs), component_predecessors, dominator_roots)

    preliminary: Dict[Tuple[NodeKey, GroupId], GroupPlan] = {}
    for key, (node, dependencies, signal_kind, source_groups) in raw_groups.items():
        node_key, group_id = key
        port = ports[key]
        required = frozenset(_field(getattr(dep, "local_name", None)) for dep in dependencies)
        group_edges = into.get(key, [])
        mappings_by_source: Dict[NodeKey, List[FieldMapping]] = defaultdict(list)
        for edge in group_edges:
            if edge.field_mapping not in mappings_by_source[edge.source_node]:
                mappings_by_source[edge.source_node].append(edge.field_mapping)

        if group_id == ABC_MERGE_GROUP:
            kind = GroupKind.ABC
        else:
            provider_coverage = {
                source: {mapping.target_field for mapping in mappings}
                for source, mappings in mappings_by_source.items()
            }
            # External-only graph-call input is direct.  Any single producer
            # capable of supplying the full group also has direct-frame semantics.
            kind = (
                GroupKind.DIRECT
                if not group_edges or any(required <= fields for fields in provider_coverage.values())
                else GroupKind.PREFIX_JOIN
            )

        slots: List[SlotPlan] = []
        if group_id == ABC_MERGE_GROUP:
            # Preserve original group facets.  They are needed to deduplicate
            # (event_id, trigger_field) without conflating identical providers.
            for original_group in source_groups:
                original_index = int(original_group.split("_", 1)[1])
                original_dependencies = (getattr(node, "inputs_or", ()) or ())[original_index]
                by_source: Dict[NodeKey, List[FieldMapping]] = defaultdict(list)
                for dependency in original_dependencies:
                    source = _dependency_source(dependency)
                    if source is None:
                        continue
                    source_node, source_field = source
                    mapping = FieldMapping(source_field, _field(getattr(dependency, "local_name", None)))
                    if mapping not in by_source[source_node]:
                        by_source[source_node].append(mapping)
                for source, mappings in sorted(by_source.items()):
                    slots.append(
                        SlotPlan(
                            slot_id=f"SLOT::{port.key}::{original_group}::via::{source}",
                            source_node=source,
                            source_group=original_group,
                            fields=tuple(mappings),
                        )
                    )
        else:
            for source, mappings in sorted(mappings_by_source.items()):
                slots.append(
                    SlotPlan(
                        slot_id=f"SLOT::{port.key}::via::{source}",
                        source_node=source,
                        source_group=group_id,
                        fields=tuple(mappings),
                    )
                )

        count_thresholds = _abc_thresholds(node) if kind is GroupKind.ABC else {}
        abc_facets: Tuple[ABCFacetPlan, ...] = ()
        if kind is GroupKind.ABC:
            facet_values: List[ABCFacetPlan] = []
            original_inputs = getattr(node, "inputs_or", ()) or ()
            for original_group in source_groups:
                original_index = int(original_group.split("_", 1)[1])
                facet_required = frozenset(
                    _field(getattr(dependency, "local_name", None))
                    for dependency in original_inputs[original_index]
                )
                facet_triggers = frozenset(facet_required & count_thresholds.keys())
                facet_values.append(ABCFacetPlan(
                    group_id=original_group,
                    required_fields=facet_required,
                    trigger_fields=facet_triggers,
                    slot_ids=tuple(
                        slot.slot_id
                        for slot in slots
                        if slot.source_group == original_group
                    ),
                ))
            abc_facets = tuple(facet_values)

        preliminary[key] = GroupPlan(
            port=port,
            kind=kind,
            required_fields=required,
            slots=tuple(slots),
            count_thresholds=count_thresholds,
            source_groups=source_groups,
            abc_facets=abc_facets,
        )

    # Compute join anchors and route slices after all group classifications are
    # known, because fold validation needs the complete ABC node set.
    abc_nodes = {
        node for (node, group), plan in preliminary.items()
        if group == ABC_MERGE_GROUP and plan.kind is GroupKind.ABC
    }
    groups: Dict[Tuple[NodeKey, GroupId], GroupPlan] = {}
    for key, plan in preliminary.items():
        if plan.kind is not GroupKind.PREFIX_JOIN:
            groups[key] = plan
            continue
        providers = sorted({slot.source_node for slot in plan.slots})
        try:
            anchor_component_id = _nearest_common_dominator(
                [component_of[provider] for provider in providers], dominators
            )
        except AmbiguousJoinScopeError as exc:
            raise AmbiguousJoinScopeError(
                f"cannot infer occurrence root for {plan.port.key}; providers={providers}: {exc}"
            ) from exc
        anchor_component = sccs[anchor_component_id]
        anchor_is_cyclic = len(anchor_component) > 1 or any(
            node in self_loops for node in anchor_component
        )
        if anchor_is_cyclic and plan.port.signal_kind == DATA_FORWARD:
            # A component-level dominator does not identify one repeatable
            # token occurrence inside a live loop.  Falling back to a token at
            # the loop entrance (often the GC root) would merge contributions
            # from different iterations into one occurrence bucket.
            raise AmbiguousJoinScopeError(
                f"cannot infer a unique token anchor for {plan.port.key}; "
                f"providers={providers}; nearest common dominator is cyclic "
                f"component {sorted(anchor_component)}"
            )
        if anchor_is_cyclic:
            # Result-plane waits in existing loop graphs deliberately collect
            # at the loop entrance.  They are not business DATA_FORWARD joins,
            # so retain their established graph-call result scope.
            common = set.intersection(
                *(set(dominators[component_of[provider]]) for provider in providers)
            )
            singleton_common = {
                component for component in common
                if component != -1 and len(sccs[component]) == 1
            }
            closest_singletons = [
                candidate for candidate in singleton_common
                if all(other in dominators[candidate] for other in singleton_common)
            ]
            if len(closest_singletons) != 1:
                raise AmbiguousJoinScopeError(
                    f"cannot infer a unique token anchor for {plan.port.key}; nearest common "
                    f"dominator is cyclic component {sorted(anchor_component)} and no unique "
                    "singleton loop-entry dominator exists"
                )
            anchor_component_id = closest_singletons[0]
            anchor_component = sccs[anchor_component_id]
        anchor_node = next(iter(anchor_component))
        # An anchor token is emitted by the activation that produced data.  For
        # graph-call sources use input_0; ABC has one merged output identity; for
        # ordinary multi-group nodes the concrete producing group is carried by
        # the runtime event, while the node identity is sufficient for matching.
        if (anchor_node, ABC_MERGE_GROUP) in ports:
            anchor_group = ABC_MERGE_GROUP
        else:
            candidate_groups = [gid for n, gid in ports if n == anchor_node and gid.startswith("input_")]
            anchor_group = candidate_groups[0] if len(candidate_groups) == 1 else "*"
        anchor_port = ActivationPort(anchor_node, anchor_group)
        matchers: Dict[SlotId, RouteMatcher] = {}
        updated_slots: List[SlotPlan] = []
        from_anchor_components = _reachable(anchor_component_id, component_successors)
        for slot in plan.slots:
            provider_component = component_of[slot.source_node]
            to_provider_components = _reverse_reachable(provider_component, component_predecessors)
            slice_components = from_anchor_components & to_provider_components
            target_slice = frozenset(
                node
                for component in slice_components
                for node in sccs[component]
            )
            risky = sorted(
                node for node in abc_nodes
                if node != anchor_node and node in target_slice
            )
            if risky:
                raise FoldedPathAnchorError(
                    f"ABC path folding can erase anchor {anchor_node!r} required by "
                    f"{plan.port.key} slot {slot.slot_id}; ABC nodes on target slice={risky}"
                )
            matcher = RouteMatcher(anchor_node, slot.source_node, target_slice)
            matchers[slot.slot_id] = matcher
            updated_slots.append(
                SlotPlan(
                    slot_id=slot.slot_id,
                    source_node=slot.source_node,
                    source_group=slot.source_group,
                    fields=slot.fields,
                    route_matcher=matcher,
                    target_slice=target_slice,
                )
            )
        scope = JoinScope(
            sink_port=plan.port,
            anchor_port=anchor_port,
            anchor_component=anchor_component,
            slot_matchers=dict(matchers),
        )
        groups[key] = GroupPlan(
            port=plan.port,
            kind=plan.kind,
            required_fields=plan.required_fields,
            slots=tuple(updated_slots),
            join_scope=scope,
            count_thresholds=plan.count_thresholds,
            source_groups=plan.source_groups,
            abc_facets=plan.abc_facets,
        )

    input_name_map: Dict[NodeKey, Dict[str, str]] = {}
    output_name_map: Dict[NodeKey, Dict[str, str]] = {}
    name_map_pairs: Dict[NodeKey, Tuple[str, ...]] = {}
    passthrough: Dict[NodeKey, Dict[str, Dict[str, Any]]] = {}
    config: Dict[NodeKey, Dict[str, Any]] = {}
    batching: Dict[NodeKey, str] = {}
    slb: Set[NodeKey] = set()
    for node_key, node in all_nodes.items():
        if getattr(node, "input_name_map", None):
            input_name_map[node_key] = dict(node.input_name_map)
        if getattr(node, "output_name_map", None):
            output_name_map[node_key] = dict(node.output_name_map)
        if getattr(node, "name_map_pairs", None):
            name_map_pairs[node_key] = tuple(node.name_map_pairs)
        if getattr(node, "passthrough_keys", None):
            passthrough[node_key] = {
                key: dict(value) for key, value in node.passthrough_keys.items()
            }
        if getattr(node, "config", None):
            config[node_key] = dict(node.config)
        batching_info = getattr(node, "batching_strategy", None)
        batching_name = getattr(batching_info, "name", None)
        if batching_name:
            batching[node_key] = str(batching_name).rsplit(".", 1)[-1]
        lb = getattr(node, "load_balance", None)
        details = getattr(lb, "details", {}) or {}
        if bool(details.get("keep_sequential_order", False)):
            slb.add(node_key)

    logical_groups: Dict[Tuple[NodeKey, NodeKey], List[GroupId]] = defaultdict(list)
    for plan in groups.values():
        if (
            plan.kind is GroupKind.PREFIX_JOIN
            and plan.port.node_key in slb
            and plan.join_scope is not None
        ):
            logical_groups[
                (plan.port.node_key, plan.join_scope.anchor_port.node_key)
            ].append(plan.port.group_id)
    for key, plan in tuple(groups.items()):
        if (
            plan.kind is not GroupKind.PREFIX_JOIN
            or plan.port.node_key not in slb
            or plan.join_scope is None
        ):
            continue
        sink = plan.port.node_key
        anchor = plan.join_scope.anchor_port.node_key
        groups[key] = GroupPlan(
            port=plan.port,
            kind=plan.kind,
            required_fields=plan.required_fields,
            slots=plan.slots,
            join_scope=plan.join_scope,
            count_thresholds=plan.count_thresholds,
            source_groups=plan.source_groups,
            order_lane_id=f"PREFIX::{anchor}->{sink}",
            order_expected_groups=tuple(sorted(logical_groups[(sink, anchor)])),
        )

    return CompiledGraph(
        interface_nodes=interface_nodes,
        graph_call_nodes=graph_call_nodes,
        ports=ports,
        groups=groups,
        edges=edge_table,
        edges_into={key: tuple(value) for key, value in into.items()},
        edges_out_of={key: tuple(value) for key, value in out.items()},
        sccs=tuple(sccs),
        component_of=component_of,
        condensation_successors=component_successors,
        condensation_predecessors=component_predecessors,
        _input_name_map=input_name_map,
        _input_devices=input_devices,
        _output_name_map=output_name_map,
        _name_map_pairs=name_map_pairs,
        _passthrough=passthrough,
        _config=config,
        _batching=batching,
        _slb_nodes=frozenset(slb),
        _gc_sink_kind=gc_sink_kind,
    )


def validate_static_plan(plan: CompiledGraph) -> list[str]:
    """Return structural violations for an already compiled graph."""

    if not isinstance(plan, CompiledGraph):
        raise TypeError("validate_static_plan requires a CompiledGraph")

    errors: list[str] = []
    nodes = plan.nodes
    for key, group in plan.groups.items():
        node_key, group_id = key
        if group.port.node_key != node_key or group.port.group_id != group_id:
            errors.append(f"group {key!r} has mismatched activation port")
        if plan.ports.get(key) != group.port:
            errors.append(f"group {group.port.key!r} has no matching compiled port")
        seen_slots: set[str] = set()
        for slot in group.slots:
            if slot.slot_id in seen_slots:
                errors.append(
                    f"group {group.port.key!r} has duplicate slot {slot.slot_id!r}"
                )
            seen_slots.add(slot.slot_id)
            if slot.source_node not in nodes:
                errors.append(
                    f"group {group.port.key!r} slot {slot.slot_id!r} references "
                    f"unknown source {slot.source_node!r}"
                )

        if group.kind is GroupKind.ABC:
            facet_ids = {facet.group_id for facet in group.abc_facets}
            if facet_ids != set(group.source_groups):
                errors.append(
                    f"ABC group {group.port.key!r} facet inventory does not match "
                    "its original source groups"
                )
            trigger_fields: set[str] = set()
            for facet in group.abc_facets:
                if not facet.trigger_fields <= facet.required_fields:
                    errors.append(
                        f"ABC facet {facet.group_id!r} has triggers outside its "
                        "required fields"
                    )
                if not set(facet.slot_ids) <= seen_slots:
                    errors.append(
                        f"ABC facet {facet.group_id!r} references an unknown slot"
                    )
                trigger_fields.update(facet.trigger_fields)
            if trigger_fields != set(group.count_thresholds):
                errors.append(
                    f"ABC group {group.port.key!r} trigger ownership does not match "
                    "its count thresholds"
                )

    for edge_id, edge in plan.edges.items():
        if edge.source_node not in nodes:
            errors.append(
                f"edge {edge_id!r} references unknown source {edge.source_node!r}"
            )
        target_key = (edge.target_port.node_key, edge.target_port.group_id)
        if target_key not in plan.groups:
            errors.append(
                f"edge {edge_id!r} references unknown target {edge.target_port.key!r}"
            )
    return errors
