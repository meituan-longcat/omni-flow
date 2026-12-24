# SPDX-License-Identifier: Apache-2.0
"""Compute adapter for compiled programs with native cursor/traversal owners."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from omni_flow_data_flow_v2_native import (NativeProgramTraversal, NativeProgramBinding, NativeCursorError,
    NativeExecutionStateError, NativeOwnedValuesError)

from ..identity import FrozenParams, RequestGeneration
from ..identity import _identity_codec
from ..runtime.cursor import (
    CursorStatus,
    PendingInvocation,
    ProgramCursor,
)
from ..runtime.state import (
    ArtifactValue,
    DiffusionRequestState,
    RNGReservation,
    RuntimeStateError,
)
from .compiler import BoundProgram
from .ir import (
    ConditionalRegion,
    DiffusionProgram,
    JoinRegion,
    LoopRegion,
    MapRegion,
    OperationNode,
    ParallelRegion,
    Region,
    SequenceRegion,
    TransactionRegion,
)
from .ops import EffectKind, OperationSpec


class InterpreterError(RuntimeError):
    """Raised when execution diverges from the compiled program contract."""


@dataclass(frozen=True, slots=True)
class OperationContext:
    """The complete, request-safe view given to one leaf handler."""

    invocation_id: str
    request_generation: RequestGeneration
    operation: OperationSpec
    inputs: tuple[ArtifactValue, ...]
    iteration_path: tuple[tuple[str, int], ...]
    rng_reservations: tuple[RNGReservation, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.request_generation, RequestGeneration):
            raise InterpreterError("operation context requires RequestGeneration")
        if not isinstance(self.operation, OperationSpec):
            raise InterpreterError("operation context requires OperationSpec")
        if any(
            not isinstance(region_id, str)
            or not region_id
            or not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            for region_id, index in self.iteration_path
        ):
            raise InterpreterError("operation iteration path is invalid")

    def input(self, name: str) -> ArtifactValue:
        for value in self.inputs:
            if value.spec.name == name:
                return value
        raise KeyError(name)

    def rng_values(self, stream: str) -> tuple[int, ...]:
        for reservation in self.rng_reservations:
            if reservation.stream == stream:
                return reservation.values
        raise KeyError(stream)

    @property
    def iteration_index(self) -> int:
        """Return the innermost loop index for step-scoped model code."""

        if not self.iteration_path:
            raise InterpreterError("operation is not inside a loop iteration")
        _, index = self.iteration_path[-1]
        return index


@dataclass(frozen=True, slots=True)
class OperationInvocation:
    node_id: str
    context: OperationContext

    @property
    def invocation_id(self) -> str:
        return self.context.invocation_id


@dataclass(frozen=True, slots=True)
class OperationResult:
    """A handler result containing only declared values and effects."""

    outputs: tuple[ArtifactValue, ...] = ()
    effects: tuple[EffectKind, ...] = (EffectKind.PURE,)

    def __post_init__(self) -> None:
        outputs = tuple(self.outputs)
        if not all(isinstance(item, ArtifactValue) for item in outputs):
            raise InterpreterError("operation outputs must contain ArtifactValue")
        if len({item.spec.name for item in outputs}) != len(outputs):
            raise InterpreterError("operation result contains duplicate outputs")
        object.__setattr__(self, "outputs", outputs)
        try:
            effects = tuple(
                item if isinstance(item, EffectKind) else EffectKind(item)
                for item in self.effects
            )
        except (TypeError, ValueError) as exc:
            raise InterpreterError("operation result has an invalid effect") from exc
        if not effects or len(set(effects)) != len(effects):
            raise InterpreterError(
                "operation result effects must be non-empty and unique"
            )
        object.__setattr__(
            self, "effects", tuple(sorted(effects, key=lambda item: item.value))
        )


OperationHandler = Callable[[OperationContext], OperationResult]


class OperationHandlerRegistry:
    """Versioned runtime handlers kept separate from immutable Program data."""

    def __init__(
        self,
        handlers: Mapping[tuple[str, str], OperationHandler],
    ) -> None:
        if not isinstance(handlers, Mapping):
            raise TypeError("handlers must be a mapping")
        normalized: dict[tuple[str, str], OperationHandler] = {}
        for key, handler in handlers.items():
            if (
                not isinstance(key, tuple)
                or len(key) != 2
                or not all(isinstance(item, str) and item for item in key)
            ):
                raise InterpreterError("handler key must be a (kind, version) pair")
            kind, version = (key[0].lower(), key[1])
            if kind.startswith("system."):
                raise InterpreterError("system.* handlers are interpreter-owned")
            if not callable(handler):
                raise InterpreterError("registered operation handler must be callable")
            if (kind, version) in normalized:
                raise InterpreterError("duplicate operation handler")
            normalized[(kind, version)] = handler
        self._handlers = normalized

    def handler_for(self, operation: OperationSpec) -> OperationHandler:
        try:
            return self._handlers[(operation.kind, operation.version)]
        except KeyError as exc:
            raise InterpreterError(
                f"no handler for {operation.kind}@{operation.version}"
            ) from exc


class ReferenceInterpreter:
    """Deterministic structured interpreter used as the correctness oracle."""

    def __init__(
        self,
        bound_program: BoundProgram,
        handlers: OperationHandlerRegistry,
    ) -> None:
        if not isinstance(bound_program, BoundProgram):
            raise TypeError("bound_program must be BoundProgram")
        if not isinstance(handlers, OperationHandlerRegistry):
            raise TypeError("handlers must be OperationHandlerRegistry")
        self._bound = bound_program
        self._program = bound_program.program
        self._handlers = handlers
        self._targets: dict[str, Region] = {}
        self._native_declarations = []
        self._native_outputs = {}
        self._index_region(self._program.root)
        self._traversal = NativeProgramTraversal(self._native_declarations, self._native_outputs)
        self._binding = NativeProgramBinding(
            self._traversal, _identity_codec, self._bound.digest, self._targets,
            self._program.inputs,
            (ArtifactValue, FrozenParams, PendingInvocation, RNGReservation,
             OperationContext, OperationInvocation),
            DiffusionRequestState, ProgramCursor, OperationResult,
        )
        del self._native_declarations, self._native_outputs

    @property
    def program(self) -> DiffusionProgram:
        return self._program

    def create_cursor(self, state: DiffusionRequestState) -> ProgramCursor:
        self._validate_state(state)
        root_id = self._target_id(self._program.root)
        return ProgramCursor.create(
            bound_program_digest=self._bound.digest,
            request_generation=state.request_generation,
            root_target_id=root_id,
        )

    def execute(
        self,
        state: DiffusionRequestState,
        *,
        cursor: ProgramCursor | None = None,
        max_operations: int | None = None,
    ) -> ProgramCursor:
        """Run until terminal or a deterministic operation-count suspension."""

        self._validate_state(state)
        cursor = cursor or self.create_cursor(state)
        self._validate_cursor(cursor, state)
        if max_operations is not None and (
            isinstance(max_operations, bool)
            or not isinstance(max_operations, int)
            or max_operations <= 0
        ):
            raise InterpreterError("max_operations must be positive")
        if cursor.terminal:
            return cursor
        if cursor.status in {CursorStatus.READY, CursorStatus.SUSPENDED}:
            cursor.resume()
        elif cursor.status is not CursorStatus.RUNNING:
            raise InterpreterError(f"cursor cannot execute from {cursor.status.value}")
        try:
            try:
                self._traversal.execute_reference(
                    cursor._native, state._native, state.artifacts._native, state.rng._native,
                    _identity_codec, state.parameters, self._targets, state.request_generation,
                    state.rng.base_seed, state.physical_rows, self._bound.digest,
                    (ArtifactValue, FrozenParams, PendingInvocation, RNGReservation,
                     OperationContext, OperationInvocation),
                    self._handlers._handlers, OperationResult, self._program.inputs,
                    (cursor, state), max_operations,
                )
            except NativeCursorError as error:
                raise InterpreterError(str(error)) from error
            except (NativeExecutionStateError, NativeOwnedValuesError) as error:
                raise RuntimeStateError(str(error)) from error
        except Exception as exc:
            if cursor.terminal:
                raise
            message = f"{type(exc).__name__}: {exc}"
            self._traversal.fail_execution(cursor._native, state._native, message, FrozenParams)
            if isinstance(exc, InterpreterError):
                raise
            raise InterpreterError(message) from exc
        return cursor

    def next_invocation(
        self,
        state: DiffusionRequestState,
        cursor: ProgramCursor,
    ) -> OperationInvocation | None:
        """Yield one retry-stable invocation without executing its handler."""

        try:
            return self._binding.next(state, cursor)
        except NativeCursorError as error:
            raise InterpreterError(str(error)) from error
        except (NativeExecutionStateError, NativeOwnedValuesError) as error:
            raise RuntimeStateError(str(error)) from error

    def complete_invocation(
        self,
        state: DiffusionRequestState,
        cursor: ProgramCursor,
        invocation: OperationInvocation,
        result: OperationResult,
    ) -> None:
        try:
            self._binding.complete(state, cursor, invocation, result)
        except NativeCursorError as exc:
            raise InterpreterError(str(exc)) from exc
        except (NativeExecutionStateError, NativeOwnedValuesError) as exc:
            raise RuntimeStateError(str(exc)) from exc

    def _index_region(self, region: Region) -> None:
        target_id = self._target_id(region)
        if target_id in self._targets:
            raise InterpreterError(f"duplicate program target: {target_id}")
        self._targets[target_id] = region
        if isinstance(region, SequenceRegion):
            children = region.children
        elif isinstance(region, ParallelRegion):
            children = region.branches
        elif isinstance(region, JoinRegion):
            children = (*region.branches, region.join)
        elif isinstance(region, ConditionalRegion):
            children = (*(case.body for case in region.cases), region.default)
        elif isinstance(region, (MapRegion, LoopRegion, TransactionRegion)):
            children = (region.body,)
        else:
            children = ()
        maximum = (region.max_items if isinstance(region, MapRegion) else
                   region.max_iterations if isinstance(region, LoopRegion) else None)
        self._native_declarations.append((target_id, region.kind.value,
                                          [self._target_id(child) for child in children], maximum))
        if isinstance(region, OperationNode):
            own = tuple(item.name for item in region.operation.outputs)
        elif isinstance(region, MapRegion):
            own = tuple(item.result.name for item in region.outputs)
        elif isinstance(region, LoopRegion):
            own = tuple(item.result.name for item in region.carried)
        else:
            own = ()
        self._native_outputs[target_id] = own
        for child in children:
            self._index_region(child)

    @staticmethod
    def _target_id(region: Region) -> str:
        return region.node_id if isinstance(region, OperationNode) else region.region_id

    def _validate_state(self, state: DiffusionRequestState) -> None:
        if not isinstance(state, DiffusionRequestState):
            raise TypeError("state must be DiffusionRequestState")
        try:
            self._traversal.validate_inputs(state.artifacts._native, self._program.inputs)
        except NativeCursorError as exc:
            raise InterpreterError(str(exc)) from exc
        except NativeExecutionStateError as exc:
            raise RuntimeStateError(str(exc)) from exc

    def _validate_cursor(
        self,
        cursor: ProgramCursor,
        state: DiffusionRequestState,
    ) -> None:
        if not isinstance(cursor, ProgramCursor):
            raise TypeError("cursor must be ProgramCursor")
        if cursor.bound_program_digest != self._bound.digest:
            raise InterpreterError("cursor belongs to a different bound program")
        if cursor.request_generation != state.request_generation:
            raise InterpreterError("cursor belongs to a different request generation")


__all__ = (
    "InterpreterError",
    "OperationContext",
    "OperationHandler",
    "OperationHandlerRegistry",
    "OperationInvocation",
    "OperationResult",
    "ReferenceInterpreter",
)
