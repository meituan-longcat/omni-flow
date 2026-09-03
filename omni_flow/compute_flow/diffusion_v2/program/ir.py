# SPDX-License-Identifier: Apache-2.0
"""Structured, immutable diffusion program intermediate representation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TypeAlias

from ..artifacts import ArtifactSpec
from ..identity import FrozenParams, stable_digest
from .ops import OperationSpec

PROGRAM_SCHEMA_VERSION = "omni-flow/diffusion-v2/program/v1"
_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:/-]{0,159}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+~-]{0,63}$")


class ProgramContractError(ValueError):
    """Raised when a structured program cannot form an immutable IR."""


def _identifier(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ProgramContractError(f"{field_name} is not a valid identifier: {value!r}")
    return value


def _version(value: object, field_name: str = "version") -> str:
    if not isinstance(value, str) or not _VERSION_RE.fullmatch(value):
        raise ProgramContractError(f"{field_name} is not a pinned version: {value!r}")
    if value.lower() in {"latest", "main", "master", "head"}:
        raise ProgramContractError(f"{field_name} must be pinned")
    return value


def _boolean(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ProgramContractError(f"{field_name} must be a boolean")
    return value


def _positive(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ProgramContractError(f"{field_name} must be a positive integer")
    return value


def _mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ProgramContractError(f"{field_name} must be a string-keyed mapping")
    return value  # type: ignore[return-value]


def _sequence(value: object, field_name: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ProgramContractError(f"{field_name} must be a sequence")
    return value


def _strict(
    value: object,
    field_name: str,
    required: set[str] | frozenset[str],
    optional: set[str] | frozenset[str] = frozenset(),
) -> dict[str, object]:
    data = dict(_mapping(value, field_name))
    missing = sorted(set(required) - set(data))
    unknown = sorted(set(data) - set(required) - set(optional))
    if missing:
        raise ProgramContractError(f"missing {field_name} fields: {', '.join(missing)}")
    if unknown:
        raise ProgramContractError(f"unknown {field_name} fields: {', '.join(unknown)}")
    return data


def _enum(enum_type: type[Enum], value: object, field_name: str) -> Enum:
    if isinstance(value, enum_type):
        return value
    if not isinstance(value, str):
        raise ProgramContractError(f"{field_name} must be a string enum value")
    try:
        return enum_type(value)
    except ValueError as exc:
        raise ProgramContractError(f"unsupported {field_name}: {value!r}") from exc


def _frozen(value: object, field_name: str) -> FrozenParams:
    if isinstance(value, FrozenParams):
        return value
    try:
        return FrozenParams(_mapping(value, field_name))
    except ValueError as exc:
        raise ProgramContractError(str(exc)) from exc


def _artifact(value: object, field_name: str) -> ArtifactSpec:
    if isinstance(value, ArtifactSpec):
        return value
    try:
        return ArtifactSpec.from_dict(_mapping(value, field_name))
    except ValueError as exc:
        raise ProgramContractError(str(exc)) from exc


class RegionKind(str, Enum):
    OPERATION = "operation"
    SEQUENCE = "sequence"
    PARALLEL = "parallel"
    JOIN = "join"
    CONDITIONAL = "conditional"
    MAP = "map"
    LOOP = "loop"
    TRANSACTION = "transaction"


class PredicateOperator(str, Enum):
    EQUALS = "equals"
    NOT_EQUALS = "not_equals"
    IN = "in"
    PRESENT = "present"
    CAPABILITY_SUPPORTED = "capability_supported"


class MissingPolicy(str, Enum):
    ERROR = "error"
    OPTIONAL = "optional"


class LoopKind(str, Enum):
    DENOISE_STEP = "denoise_step"
    SEMANTIC_CHUNK = "semantic_chunk"
    REFINEMENT_LEVEL = "refinement_level"
    PYRAMID_LEVEL = "pyramid_level"


@dataclass(frozen=True, slots=True)
class PredicateSpec:
    field_path: str
    operator: PredicateOperator
    parameters: FrozenParams = field(default_factory=FrozenParams)
    rank_convergent: bool = True

    def __post_init__(self) -> None:
        field_path = _identifier(self.field_path, "predicate field_path")
        if not field_path.startswith(("request.", "control.", "model.", "capability.")):
            raise ProgramContractError(
                "predicate field_path uses an unsupported namespace"
            )
        object.__setattr__(self, "field_path", field_path)
        object.__setattr__(
            self,
            "operator",
            _enum(PredicateOperator, self.operator, "predicate operator"),
        )
        object.__setattr__(
            self, "parameters", _frozen(self.parameters, "predicate parameters")
        )
        _boolean(self.rank_convergent, "rank_convergent")
        if self.operator is PredicateOperator.PRESENT and self.parameters:
            raise ProgramContractError("present predicate cannot carry parameters")
        if self.operator is not PredicateOperator.PRESENT and not self.parameters:
            raise ProgramContractError("predicate operator requires parameters")

    def to_dict(self) -> dict[str, object]:
        return {
            "field_path": self.field_path,
            "operator": self.operator.value,
            "parameters": self.parameters.to_dict(),
            "rank_convergent": self.rank_convergent,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> PredicateSpec:
        data = _strict(
            value,
            "predicate",
            {"field_path", "operator"},
            {"parameters", "rank_convergent"},
        )
        return cls(
            field_path=data["field_path"],  # type: ignore[arg-type]
            operator=data["operator"],  # type: ignore[arg-type]
            parameters=_frozen(data.get("parameters", {}), "predicate parameters"),
            rank_convergent=data.get("rank_convergent", True),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class OperationNode:
    node_id: str
    operation: OperationSpec
    kind: RegionKind = field(default=RegionKind.OPERATION, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _identifier(self.node_id, "node_id"))
        if not isinstance(self.operation, OperationSpec):
            object.__setattr__(
                self,
                "operation",
                OperationSpec.from_dict(_mapping(self.operation, "operation")),
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "node_id": self.node_id,
            "operation": self.operation.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SequenceRegion:
    region_id: str
    children: tuple[Region, ...]
    kind: RegionKind = field(default=RegionKind.SEQUENCE, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "region_id", _identifier(self.region_id, "region_id"))
        children = tuple(_sequence(self.children, "sequence children"))
        if not children:
            raise ProgramContractError("sequence region must not be empty")
        object.__setattr__(
            self,
            "children",
            tuple(_region(item, "sequence child") for item in children),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "region_id": self.region_id,
            "children": [region_to_dict(item) for item in self.children],
        }


@dataclass(frozen=True, slots=True)
class ParallelRegion:
    region_id: str
    branches: tuple[Region, ...]
    lockstep_collectives: bool = False
    kind: RegionKind = field(default=RegionKind.PARALLEL, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "region_id", _identifier(self.region_id, "region_id"))
        branches = tuple(_sequence(self.branches, "parallel branches"))
        if len(branches) < 2:
            raise ProgramContractError("parallel region requires at least two branches")
        object.__setattr__(
            self,
            "branches",
            tuple(_region(item, "parallel branch") for item in branches),
        )
        _boolean(self.lockstep_collectives, "lockstep_collectives")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "region_id": self.region_id,
            "branches": [region_to_dict(item) for item in self.branches],
            "lockstep_collectives": self.lockstep_collectives,
        }


@dataclass(frozen=True, slots=True)
class JoinRegion:
    region_id: str
    branches: tuple[Region, ...]
    join: OperationNode
    missing_policy: MissingPolicy = MissingPolicy.ERROR
    lockstep_collectives: bool = False
    kind: RegionKind = field(default=RegionKind.JOIN, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "region_id", _identifier(self.region_id, "region_id"))
        branches = tuple(_sequence(self.branches, "join branches"))
        if len(branches) < 2:
            raise ProgramContractError("join region requires at least two branches")
        object.__setattr__(
            self, "branches", tuple(_region(item, "join branch") for item in branches)
        )
        if not isinstance(self.join, OperationNode):
            parsed = region_from_dict(_mapping(self.join, "join operation"))
            if not isinstance(parsed, OperationNode):
                raise ProgramContractError("join must be an OperationNode")
            object.__setattr__(self, "join", parsed)
        object.__setattr__(
            self,
            "missing_policy",
            _enum(MissingPolicy, self.missing_policy, "missing_policy"),
        )
        _boolean(self.lockstep_collectives, "lockstep_collectives")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "region_id": self.region_id,
            "branches": [region_to_dict(item) for item in self.branches],
            "join": self.join.to_dict(),
            "missing_policy": self.missing_policy.value,
            "lockstep_collectives": self.lockstep_collectives,
        }


@dataclass(frozen=True, slots=True)
class ConditionalCase:
    case_id: str
    predicate: PredicateSpec
    body: Region

    def __post_init__(self) -> None:
        object.__setattr__(self, "case_id", _identifier(self.case_id, "case_id"))
        if not isinstance(self.predicate, PredicateSpec):
            object.__setattr__(
                self,
                "predicate",
                PredicateSpec.from_dict(_mapping(self.predicate, "predicate")),
            )
        object.__setattr__(self, "body", _region(self.body, "conditional body"))

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "predicate": self.predicate.to_dict(),
            "body": region_to_dict(self.body),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ConditionalCase:
        data = _strict(value, "conditional case", {"case_id", "predicate", "body"})
        return cls(
            case_id=data["case_id"],  # type: ignore[arg-type]
            predicate=PredicateSpec.from_dict(_mapping(data["predicate"], "predicate")),
            body=region_from_dict(_mapping(data["body"], "body")),
        )


@dataclass(frozen=True, slots=True)
class ConditionalRegion:
    region_id: str
    cases: tuple[ConditionalCase, ...]
    default: Region
    kind: RegionKind = field(default=RegionKind.CONDITIONAL, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "region_id", _identifier(self.region_id, "region_id"))
        cases = tuple(_sequence(self.cases, "conditional cases"))
        if not cases:
            raise ProgramContractError("conditional region requires cases")
        cases = tuple(
            item
            if isinstance(item, ConditionalCase)
            else ConditionalCase.from_dict(_mapping(item, "case"))
            for item in cases
        )
        if len({item.case_id for item in cases}) != len(cases):
            raise ProgramContractError("conditional case IDs must be unique")
        object.__setattr__(self, "cases", cases)
        object.__setattr__(
            self, "default", _region(self.default, "conditional default")
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "region_id": self.region_id,
            "cases": [item.to_dict() for item in self.cases],
            "default": region_to_dict(self.default),
        }


@dataclass(frozen=True, slots=True)
class MapOutputSpec:
    body_artifact: str
    result: ArtifactSpec

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "body_artifact", _identifier(self.body_artifact, "body_artifact")
        )
        object.__setattr__(self, "result", _artifact(self.result, "map result"))

    def to_dict(self) -> dict[str, object]:
        return {"body_artifact": self.body_artifact, "result": self.result.to_dict()}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> MapOutputSpec:
        data = _strict(value, "map output", {"body_artifact", "result"})
        return cls(
            body_artifact=data["body_artifact"],  # type: ignore[arg-type]
            result=_artifact(data["result"], "map result"),
        )


@dataclass(frozen=True, slots=True)
class MapRegion:
    region_id: str
    axis: str
    source_artifact: str
    item_artifact: ArtifactSpec
    body: Region
    outputs: tuple[MapOutputSpec, ...]
    max_items: int
    rank_convergent: bool = True
    kind: RegionKind = field(default=RegionKind.MAP, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "region_id", _identifier(self.region_id, "region_id"))
        object.__setattr__(self, "axis", _identifier(self.axis, "map axis"))
        object.__setattr__(
            self,
            "source_artifact",
            _identifier(self.source_artifact, "source_artifact"),
        )
        object.__setattr__(
            self, "item_artifact", _artifact(self.item_artifact, "item_artifact")
        )
        object.__setattr__(self, "body", _region(self.body, "map body"))
        outputs = tuple(_sequence(self.outputs, "map outputs"))
        outputs = tuple(
            item
            if isinstance(item, MapOutputSpec)
            else MapOutputSpec.from_dict(_mapping(item, "map output"))
            for item in outputs
        )
        if not outputs:
            raise ProgramContractError("map region requires outputs")
        if len({item.result.name for item in outputs}) != len(outputs):
            raise ProgramContractError("map result artifact names must be unique")
        object.__setattr__(self, "outputs", outputs)
        _positive(self.max_items, "max_items")
        _boolean(self.rank_convergent, "rank_convergent")

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "region_id": self.region_id,
            "axis": self.axis,
            "source_artifact": self.source_artifact,
            "item_artifact": self.item_artifact.to_dict(),
            "body": region_to_dict(self.body),
            "outputs": [item.to_dict() for item in self.outputs],
            "max_items": self.max_items,
            "rank_convergent": self.rank_convergent,
        }


@dataclass(frozen=True, slots=True)
class LoopCarrySpec:
    initial_artifact: str
    body_input: ArtifactSpec
    body_output: str
    result: ArtifactSpec

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "initial_artifact",
            _identifier(self.initial_artifact, "initial_artifact"),
        )
        object.__setattr__(self, "body_input", _artifact(self.body_input, "body_input"))
        object.__setattr__(
            self, "body_output", _identifier(self.body_output, "body_output")
        )
        object.__setattr__(self, "result", _artifact(self.result, "loop result"))

    def to_dict(self) -> dict[str, object]:
        return {
            "initial_artifact": self.initial_artifact,
            "body_input": self.body_input.to_dict(),
            "body_output": self.body_output,
            "result": self.result.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> LoopCarrySpec:
        data = _strict(
            value,
            "loop carry",
            {"initial_artifact", "body_input", "body_output", "result"},
        )
        return cls(
            initial_artifact=data["initial_artifact"],  # type: ignore[arg-type]
            body_input=_artifact(data["body_input"], "body_input"),
            body_output=data["body_output"],  # type: ignore[arg-type]
            result=_artifact(data["result"], "loop result"),
        )


@dataclass(frozen=True, slots=True)
class LoopRegion:
    region_id: str
    loop_kind: LoopKind
    iteration_source: str
    max_iterations: int
    body: Region
    carried: tuple[LoopCarrySpec, ...]
    safe_yield: bool = True
    rank_convergent: bool = True
    kind: RegionKind = field(default=RegionKind.LOOP, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "region_id", _identifier(self.region_id, "region_id"))
        object.__setattr__(
            self, "loop_kind", _enum(LoopKind, self.loop_kind, "loop_kind")
        )
        object.__setattr__(
            self,
            "iteration_source",
            _identifier(self.iteration_source, "iteration_source"),
        )
        _positive(self.max_iterations, "max_iterations")
        object.__setattr__(self, "body", _region(self.body, "loop body"))
        carried = tuple(_sequence(self.carried, "loop carried"))
        carried = tuple(
            item
            if isinstance(item, LoopCarrySpec)
            else LoopCarrySpec.from_dict(_mapping(item, "loop carry"))
            for item in carried
        )
        if not carried:
            raise ProgramContractError(
                "loop region requires explicit carried artifacts"
            )
        if len({item.initial_artifact for item in carried}) != len(carried):
            raise ProgramContractError("loop initial artifacts must be unique")
        if len({item.body_input.name for item in carried}) != len(carried):
            raise ProgramContractError("loop body input artifacts must be unique")
        if len({item.result.name for item in carried}) != len(carried):
            raise ProgramContractError("loop result artifacts must be unique")
        object.__setattr__(self, "carried", carried)
        _boolean(self.safe_yield, "safe_yield")
        _boolean(self.rank_convergent, "rank_convergent")
        if not self.safe_yield:
            raise ProgramContractError(
                "schedulable loops require a safe yield boundary"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "region_id": self.region_id,
            "loop_kind": self.loop_kind.value,
            "iteration_source": self.iteration_source,
            "max_iterations": self.max_iterations,
            "body": region_to_dict(self.body),
            "carried": [item.to_dict() for item in self.carried],
            "safe_yield": self.safe_yield,
            "rank_convergent": self.rank_convergent,
        }


@dataclass(frozen=True, slots=True)
class TransactionRegion:
    region_id: str
    transaction_name: str
    body: Region
    kind: RegionKind = field(default=RegionKind.TRANSACTION, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "region_id", _identifier(self.region_id, "region_id"))
        object.__setattr__(
            self,
            "transaction_name",
            _identifier(self.transaction_name, "transaction_name"),
        )
        object.__setattr__(self, "body", _region(self.body, "transaction body"))

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "region_id": self.region_id,
            "transaction_name": self.transaction_name,
            "body": region_to_dict(self.body),
        }


Region: TypeAlias = (
    OperationNode
    | SequenceRegion
    | ParallelRegion
    | JoinRegion
    | ConditionalRegion
    | MapRegion
    | LoopRegion
    | TransactionRegion
)


def _region(value: object, field_name: str) -> Region:
    if isinstance(
        value,
        (
            OperationNode,
            SequenceRegion,
            ParallelRegion,
            JoinRegion,
            ConditionalRegion,
            MapRegion,
            LoopRegion,
            TransactionRegion,
        ),
    ):
        return value
    try:
        return region_from_dict(_mapping(value, field_name))
    except ValueError as exc:
        raise ProgramContractError(str(exc)) from exc


def region_to_dict(region: Region) -> dict[str, object]:
    return region.to_dict()


def region_from_dict(value: Mapping[str, object]) -> Region:
    data = _mapping(value, "region")
    raw_kind = data.get("kind")
    try:
        kind = raw_kind if isinstance(raw_kind, RegionKind) else RegionKind(raw_kind)
    except (TypeError, ValueError) as exc:
        raise ProgramContractError(f"unsupported region kind: {raw_kind!r}") from exc
    if kind is RegionKind.OPERATION:
        parsed = _strict(data, "operation node", {"kind", "node_id", "operation"})
        return OperationNode(
            node_id=parsed["node_id"],  # type: ignore[arg-type]
            operation=OperationSpec.from_dict(
                _mapping(parsed["operation"], "operation")
            ),
        )
    if kind is RegionKind.SEQUENCE:
        parsed = _strict(data, "sequence region", {"kind", "region_id", "children"})
        return SequenceRegion(
            region_id=parsed["region_id"],  # type: ignore[arg-type]
            children=tuple(
                region_from_dict(_mapping(item, "sequence child"))
                for item in _sequence(parsed["children"], "children")
            ),
        )
    if kind is RegionKind.PARALLEL:
        parsed = _strict(
            data,
            "parallel region",
            {"kind", "region_id", "branches"},
            {"lockstep_collectives"},
        )
        return ParallelRegion(
            region_id=parsed["region_id"],  # type: ignore[arg-type]
            branches=tuple(
                region_from_dict(_mapping(item, "parallel branch"))
                for item in _sequence(parsed["branches"], "branches")
            ),
            lockstep_collectives=parsed.get("lockstep_collectives", False),  # type: ignore[arg-type]
        )
    if kind is RegionKind.JOIN:
        parsed = _strict(
            data,
            "join region",
            {"kind", "region_id", "branches", "join"},
            {"missing_policy", "lockstep_collectives"},
        )
        join = region_from_dict(_mapping(parsed["join"], "join"))
        if not isinstance(join, OperationNode):
            raise ProgramContractError("join must be an operation node")
        return JoinRegion(
            region_id=parsed["region_id"],  # type: ignore[arg-type]
            branches=tuple(
                region_from_dict(_mapping(item, "join branch"))
                for item in _sequence(parsed["branches"], "branches")
            ),
            join=join,
            missing_policy=parsed.get("missing_policy", MissingPolicy.ERROR.value),  # type: ignore[arg-type]
            lockstep_collectives=parsed.get("lockstep_collectives", False),  # type: ignore[arg-type]
        )
    if kind is RegionKind.CONDITIONAL:
        parsed = _strict(
            data, "conditional region", {"kind", "region_id", "cases", "default"}
        )
        return ConditionalRegion(
            region_id=parsed["region_id"],  # type: ignore[arg-type]
            cases=tuple(
                ConditionalCase.from_dict(_mapping(item, "conditional case"))
                for item in _sequence(parsed["cases"], "cases")
            ),
            default=region_from_dict(_mapping(parsed["default"], "default")),
        )
    if kind is RegionKind.MAP:
        parsed = _strict(
            data,
            "map region",
            {
                "kind",
                "region_id",
                "axis",
                "source_artifact",
                "item_artifact",
                "body",
                "outputs",
                "max_items",
            },
            {"rank_convergent"},
        )
        return MapRegion(
            region_id=parsed["region_id"],  # type: ignore[arg-type]
            axis=parsed["axis"],  # type: ignore[arg-type]
            source_artifact=parsed["source_artifact"],  # type: ignore[arg-type]
            item_artifact=_artifact(parsed["item_artifact"], "item_artifact"),
            body=region_from_dict(_mapping(parsed["body"], "body")),
            outputs=tuple(
                MapOutputSpec.from_dict(_mapping(item, "map output"))
                for item in _sequence(parsed["outputs"], "outputs")
            ),
            max_items=parsed["max_items"],  # type: ignore[arg-type]
            rank_convergent=parsed.get("rank_convergent", True),  # type: ignore[arg-type]
        )
    if kind is RegionKind.LOOP:
        parsed = _strict(
            data,
            "loop region",
            {
                "kind",
                "region_id",
                "loop_kind",
                "iteration_source",
                "max_iterations",
                "body",
                "carried",
            },
            {"safe_yield", "rank_convergent"},
        )
        return LoopRegion(
            region_id=parsed["region_id"],  # type: ignore[arg-type]
            loop_kind=parsed["loop_kind"],  # type: ignore[arg-type]
            iteration_source=parsed["iteration_source"],  # type: ignore[arg-type]
            max_iterations=parsed["max_iterations"],  # type: ignore[arg-type]
            body=region_from_dict(_mapping(parsed["body"], "body")),
            carried=tuple(
                LoopCarrySpec.from_dict(_mapping(item, "loop carry"))
                for item in _sequence(parsed["carried"], "carried")
            ),
            safe_yield=parsed.get("safe_yield", True),  # type: ignore[arg-type]
            rank_convergent=parsed.get("rank_convergent", True),  # type: ignore[arg-type]
        )
    parsed = _strict(
        data, "transaction region", {"kind", "region_id", "transaction_name", "body"}
    )
    return TransactionRegion(
        region_id=parsed["region_id"],  # type: ignore[arg-type]
        transaction_name=parsed["transaction_name"],  # type: ignore[arg-type]
        body=region_from_dict(_mapping(parsed["body"], "body")),
    )


@dataclass(frozen=True, slots=True)
class DiffusionProgram:
    program_id: str
    version: str
    root: Region
    inputs: tuple[ArtifactSpec, ...]
    outputs: tuple[str, ...]
    required_capabilities: tuple[str, ...] = ()
    metadata: FrozenParams = field(default_factory=FrozenParams)
    schema_version: str = PROGRAM_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "program_id", _identifier(self.program_id, "program_id")
        )
        object.__setattr__(self, "version", _version(self.version))
        if self.schema_version != PROGRAM_SCHEMA_VERSION:
            raise ProgramContractError(
                f"unsupported program schema_version: {self.schema_version!r}"
            )
        object.__setattr__(self, "root", _region(self.root, "program root"))
        inputs = tuple(
            _artifact(item, "program input")
            for item in _sequence(self.inputs, "inputs")
        )
        if len({item.name for item in inputs}) != len(inputs):
            raise ProgramContractError("program input names must be unique")
        object.__setattr__(
            self, "inputs", tuple(sorted(inputs, key=lambda item: item.name))
        )
        outputs = tuple(
            _identifier(item, "program output")
            for item in _sequence(self.outputs, "outputs")
        )
        if not outputs or len(set(outputs)) != len(outputs):
            raise ProgramContractError("program outputs must be non-empty and unique")
        object.__setattr__(self, "outputs", outputs)
        capabilities = tuple(
            _identifier(item, "required_capabilities[]").lower()
            for item in _sequence(self.required_capabilities, "required_capabilities")
        )
        if len(set(capabilities)) != len(capabilities):
            raise ProgramContractError("required_capabilities contains duplicates")
        object.__setattr__(self, "required_capabilities", tuple(sorted(capabilities)))
        object.__setattr__(self, "metadata", _frozen(self.metadata, "program metadata"))

    @property
    def digest(self) -> str:
        return stable_digest("diffusion-v2/program", self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "program_id": self.program_id,
            "version": self.version,
            "schema_version": self.schema_version,
            "root": region_to_dict(self.root),
            "inputs": [item.to_dict() for item in self.inputs],
            "outputs": list(self.outputs),
            "required_capabilities": list(self.required_capabilities),
            "metadata": self.metadata.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> DiffusionProgram:
        data = _strict(
            value,
            "diffusion program",
            {"program_id", "version", "schema_version", "root", "inputs", "outputs"},
            {"required_capabilities", "metadata"},
        )
        return cls(
            program_id=data["program_id"],  # type: ignore[arg-type]
            version=data["version"],  # type: ignore[arg-type]
            schema_version=data["schema_version"],  # type: ignore[arg-type]
            root=region_from_dict(_mapping(data["root"], "root")),
            inputs=tuple(
                _artifact(item, "program input")
                for item in _sequence(data["inputs"], "inputs")
            ),
            outputs=tuple(_sequence(data["outputs"], "outputs")),
            required_capabilities=tuple(
                _sequence(
                    data.get("required_capabilities", ()), "required_capabilities"
                )
            ),
            metadata=_frozen(data.get("metadata", {}), "program metadata"),
        )


__all__ = (
    "PROGRAM_SCHEMA_VERSION",
    "ConditionalCase",
    "ConditionalRegion",
    "DiffusionProgram",
    "JoinRegion",
    "LoopCarrySpec",
    "LoopKind",
    "LoopRegion",
    "MapOutputSpec",
    "MapRegion",
    "MissingPolicy",
    "OperationNode",
    "ParallelRegion",
    "PredicateOperator",
    "PredicateSpec",
    "ProgramContractError",
    "Region",
    "RegionKind",
    "SequenceRegion",
    "TransactionRegion",
    "region_from_dict",
    "region_to_dict",
)
