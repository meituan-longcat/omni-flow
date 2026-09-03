# SPDX-License-Identifier: Apache-2.0
"""Pure-Python reference interpreter for compiled diffusion programs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from ..identity import RequestGeneration, stable_digest
from ..runtime.cursor import (
    CursorFrame,
    CursorStatus,
    PendingInvocation,
    ProgramCursor,
)
from ..runtime.state import (
    ArtifactValue,
    DiffusionRequestState,
    RNGReservation,
    RuntimeStateError,
    TerminalDisposition,
    artifact_specs_compatible,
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
    PredicateOperator,
    PredicateSpec,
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
        self._index_region(self._program.root)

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
        completed = 0
        try:
            while not cursor.terminal:
                invocation = self.next_invocation(state, cursor)
                if invocation is None:
                    if not cursor.terminal:
                        raise InterpreterError(
                            "compiled program ended without terminal"
                        )
                    break
                operation = invocation.context.operation
                if operation.kind.startswith("system."):
                    result = OperationResult((), operation.effects)
                else:
                    result = self._handlers.handler_for(operation)(invocation.context)
                    if not isinstance(result, OperationResult):
                        raise InterpreterError(
                            f"handler {operation.kind} returned a non-OperationResult"
                        )
                self.complete_invocation(state, cursor, invocation, result)
                completed += 1
                if (
                    max_operations is not None
                    and completed >= max_operations
                    and not cursor.terminal
                ):
                    cursor.suspend()
                    state.append_trace("cursor.suspended")
                    break
        except Exception as exc:
            if cursor.terminal:
                raise
            state.rollback_transactions()
            message = f"{type(exc).__name__}: {exc}"
            if state.terminal is None:
                state.mark_terminal(TerminalDisposition.FAILED, error=message)
            cursor.fail(message)
            state.append_trace("request.failed", details={"error": message})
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

        self._validate_state(state)
        self._validate_cursor(cursor, state)
        if cursor.terminal:
            return None
        if cursor.status in {CursorStatus.READY, CursorStatus.SUSPENDED}:
            cursor.resume()
        if cursor.pending is not None:
            node = self._targets.get(cursor.pending.node_id)
            if not isinstance(node, OperationNode):
                raise InterpreterError("pending cursor node is not an operation")
            return self._build_invocation(
                state,
                cursor,
                node,
                cursor.pending.rng_reservations,
                invocation_id=cursor.pending.invocation_id,
            )
        node = self._advance_to_operation(state, cursor)
        if node is None:
            return None
        reservations = tuple(
            state.rng.reserve(
                stream,
                node.operation.rng.values_per_row * state.physical_rows,
            )
            for stream in node.operation.rng.streams
        )
        invocation_id = stable_digest(
            "diffusion-v2/operation-invocation",
            self._bound.digest,
            state.request_generation,
            cursor.invocation_count,
            node.node_id,
            tuple(
                (frame.target_id, frame.iteration, frame.index)
                for frame in cursor.frames
            ),
        )
        cursor.pending = PendingInvocation(
            invocation_id,
            node.node_id,
            node.operation.op_id,
            reservations,
        )
        return self._build_invocation(
            state,
            cursor,
            node,
            reservations,
            invocation_id=invocation_id,
        )

    def complete_invocation(
        self,
        state: DiffusionRequestState,
        cursor: ProgramCursor,
        invocation: OperationInvocation,
        result: OperationResult,
    ) -> None:
        self._validate_state(state)
        self._validate_cursor(cursor, state)
        pending = cursor.pending
        if pending is None or pending.invocation_id != invocation.invocation_id:
            raise InterpreterError("invocation does not match cursor pending state")
        if not isinstance(result, OperationResult):
            raise InterpreterError("result must be an OperationResult")
        operation = invocation.context.operation
        if pending.op_id != operation.op_id:
            raise InterpreterError("pending operation identity changed")
        self._validate_result(operation, result)

        if operation.kind.startswith("system."):
            if result.outputs:
                raise InterpreterError("system operation cannot return artifacts")
            if self._execute_system_operation(state, cursor, operation):
                cursor.pending = None
                cursor.invocation_count += 1
                return
        else:
            for value in result.outputs:
                expected = next(
                    item for item in operation.outputs if item.name == value.spec.name
                )
                state.bind(expected, value, replace_existing=True)
            if set(operation.effects).intersection(
                {EffectKind.CACHE_PUBLISH, EffectKind.HISTORY_APPEND}
            ):
                state.note_transaction_write()

        state.rng.commit(pending.rng_reservations)
        state.append_trace(
            "operation.completed",
            op_id=operation.op_id,
            details={"kind": operation.kind, "invocation_id": invocation.invocation_id},
        )
        cursor.pending = None
        cursor.invocation_count += 1

    def _execute_system_operation(
        self,
        state: DiffusionRequestState,
        cursor: ProgramCursor,
        operation: OperationSpec,
    ) -> bool:
        kind = operation.kind
        if kind.startswith("system.abort.") and state.abort_requested:
            state.rollback_transactions()
            state.mark_terminal(TerminalDisposition.ABORTED)
            state.append_trace("request.aborted", op_id=operation.op_id)
            cursor.frames.clear()
            cursor.status = CursorStatus.ABORTED
            return True
        if kind == "system.transaction.begin":
            state.begin_transaction(operation.op_id)
        elif kind == "system.transaction.commit":
            state.commit_transaction()
        elif kind in {"system.transaction.cleanup", "system.cleanup"}:
            state.rollback_transactions()
        elif kind == "system.terminal":
            state.mark_terminal(TerminalDisposition.COMPLETED)
            cursor.frames.clear()
            cursor.status = CursorStatus.COMPLETED
        return False

    def _build_invocation(
        self,
        state: DiffusionRequestState,
        cursor: ProgramCursor,
        node: OperationNode,
        reservations: tuple[RNGReservation, ...],
        *,
        invocation_id: str,
    ) -> OperationInvocation:
        inputs: list[ArtifactValue] = []
        for spec in node.operation.inputs:
            try:
                value = state.artifact(spec.name)
            except RuntimeStateError:
                if spec.optional:
                    continue
                raise
            if not artifact_specs_compatible(spec, value.spec):
                raise InterpreterError(
                    f"runtime input schema mismatch for {node.operation.op_id}:{spec.name}"
                )
            inputs.append(ArtifactValue(spec, value.value))
        # Cursor frames also contain sequence/conditional/operation traversal state.
        # Only LoopRegion activations are model iteration coordinates; exposing the
        # other frames made the innermost value the operation frame's constant zero.
        path = tuple(
            (frame.target_id, frame.iteration)
            for frame in cursor.frames
            if isinstance(self._targets.get(frame.target_id), LoopRegion)
        )
        return OperationInvocation(
            node.node_id,
            OperationContext(
                invocation_id,
                state.request_generation,
                node.operation,
                tuple(inputs),
                path,
                reservations,
            ),
        )

    @staticmethod
    def _validate_result(operation: OperationSpec, result: OperationResult) -> None:
        if result.effects != operation.effects:
            raise InterpreterError(
                f"operation {operation.op_id} result effects do not match declaration"
            )
        expected = {item.name: item for item in operation.outputs}
        actual = {item.spec.name: item.spec for item in result.outputs}
        missing = {
            name
            for name, spec in expected.items()
            if not spec.optional and name not in actual
        }
        extra = set(actual) - set(expected)
        if missing or extra:
            raise InterpreterError(
                f"operation {operation.op_id} result ports mismatch; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        for name, spec in actual.items():
            if not artifact_specs_compatible(expected[name], spec):
                raise InterpreterError(
                    f"operation {operation.op_id} output schema mismatch: {name}"
                )

    def _advance_to_operation(
        self,
        state: DiffusionRequestState,
        cursor: ProgramCursor,
    ) -> OperationNode | None:
        while cursor.frames:
            frame = cursor.frames[-1]
            region = self._targets.get(frame.target_id)
            if region is None:
                raise InterpreterError(
                    f"cursor references unknown target {frame.target_id}"
                )
            if isinstance(region, OperationNode):
                cursor.pop()
                return region
            if isinstance(region, SequenceRegion):
                if frame.index >= len(region.children):
                    cursor.pop()
                else:
                    cursor.replace_top(replace(frame, index=frame.index + 1))
                    cursor.push(self._target_id(region.children[frame.index]))
                continue
            if isinstance(region, ParallelRegion):
                if frame.index >= len(region.branches):
                    cursor.pop()
                else:
                    cursor.replace_top(replace(frame, index=frame.index + 1))
                    cursor.push(self._target_id(region.branches[frame.index]))
                continue
            if isinstance(region, JoinRegion):
                self._advance_join(cursor, frame, region)
                continue
            if isinstance(region, ConditionalRegion):
                self._advance_conditional(state, cursor, frame, region)
                continue
            if isinstance(region, MapRegion):
                self._advance_map(state, cursor, frame, region)
                continue
            if isinstance(region, LoopRegion):
                self._advance_loop(state, cursor, frame, region)
                continue
            if isinstance(region, TransactionRegion):
                if frame.phase == "enter":
                    cursor.replace_top(replace(frame, phase="body"))
                    cursor.push(self._target_id(region.body))
                else:
                    cursor.pop()
                continue
            raise InterpreterError(f"unsupported region type: {type(region).__name__}")
        return None

    def _advance_join(
        self,
        cursor: ProgramCursor,
        frame: CursorFrame,
        region: JoinRegion,
    ) -> None:
        if frame.phase == "enter":
            cursor.replace_top(replace(frame, phase="branches", index=0))
            return
        if frame.phase == "branches":
            if frame.index < len(region.branches):
                cursor.replace_top(replace(frame, index=frame.index + 1))
                cursor.push(self._target_id(region.branches[frame.index]))
            else:
                cursor.replace_top(replace(frame, phase="join"))
                cursor.push(region.join.node_id)
            return
        cursor.pop()

    def _advance_conditional(
        self,
        state: DiffusionRequestState,
        cursor: ProgramCursor,
        frame: CursorFrame,
        region: ConditionalRegion,
    ) -> None:
        if frame.phase == "enter":
            selected: Region = region.default
            selected_id = "default"
            for case in region.cases:
                if self._evaluate_predicate(state, case.predicate):
                    selected = case.body
                    selected_id = case.case_id
                    break
            cursor.replace_top(replace(frame, phase="body", selected=selected_id))
            state.append_trace(
                "conditional.selected",
                region_id=region.region_id,
                details={"case": selected_id},
            )
            cursor.push(self._target_id(selected))
        else:
            cursor.pop()

    def _advance_map(
        self,
        state: DiffusionRequestState,
        cursor: ProgramCursor,
        frame: CursorFrame,
        region: MapRegion,
    ) -> None:
        local_key = f"map:{region.region_id}"
        produced = self._produced_names(region.body)
        if frame.phase == "enter":
            source = state.artifact(region.source_artifact).value
            if isinstance(source, (str, bytes, bytearray)) or not isinstance(
                source, Sequence
            ):
                raise InterpreterError("map source runtime value must be a sequence")
            if len(source) > region.max_items:
                raise InterpreterError(
                    f"map {region.region_id} exceeds max_items={region.max_items}"
                )
            state.region_state[local_key] = {
                "source": tuple(source),
                "outputs": {item.result.name: [] for item in region.outputs},
            }
            cursor.replace_top(
                replace(frame, phase="prepare", index=0, limit=len(source))
            )
            return
        local = state.region_state[local_key]
        if not isinstance(local, dict):
            raise InterpreterError("map local state is corrupt")
        if frame.phase == "prepare":
            if frame.index >= frame.limit:
                output_values = local["outputs"]
                for output in region.outputs:
                    state.bind(
                        output.result,
                        tuple(output_values[output.result.name]),
                        replace_existing=False,
                    )
                state.remove_artifacts((region.item_artifact.name, *produced))
                del state.region_state[local_key]
                cursor.pop()
                return
            state.remove_artifacts((region.item_artifact.name, *produced))
            state.bind(
                region.item_artifact,
                local["source"][frame.index],
                replace_existing=True,
            )
            cursor.replace_top(replace(frame, phase="collect"))
            cursor.push(self._target_id(region.body))
            return
        output_values = local["outputs"]
        for output in region.outputs:
            output_values[output.result.name].append(
                state.artifact(output.body_artifact).value
            )
        cursor.replace_top(replace(frame, phase="prepare", index=frame.index + 1))

    def _advance_loop(
        self,
        state: DiffusionRequestState,
        cursor: ProgramCursor,
        frame: CursorFrame,
        region: LoopRegion,
    ) -> None:
        produced = self._produced_names(region.body)
        body_inputs = tuple(item.body_input.name for item in region.carried)
        if frame.phase == "enter":
            limit = state.lookup(region.iteration_source)
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise InterpreterError(
                    f"loop iteration source {region.iteration_source} must be non-negative"
                )
            if limit > region.max_iterations:
                raise InterpreterError(
                    f"loop {region.region_id} exceeds max_iterations={region.max_iterations}"
                )
            if limit == 0:
                for carry in region.carried:
                    state.bind(
                        carry.result,
                        state.artifact(carry.initial_artifact),
                        replace_existing=False,
                    )
                cursor.pop()
                return
            cursor.replace_top(
                replace(frame, phase="prepare", iteration=0, limit=limit)
            )
            return
        if frame.phase == "prepare":
            values = tuple(
                state.artifact(
                    carry.initial_artifact
                    if frame.iteration == 0
                    else carry.body_output
                )
                for carry in region.carried
            )
            state.remove_artifacts((*body_inputs, *produced))
            for carry, value in zip(region.carried, values, strict=True):
                state.bind(
                    carry.body_input,
                    value,
                    replace_existing=True,
                )
            cursor.replace_top(replace(frame, phase="collect"))
            cursor.push(self._target_id(region.body))
            return
        values = tuple(state.artifact(carry.body_output) for carry in region.carried)
        if frame.iteration + 1 < frame.limit:
            cursor.replace_top(
                replace(
                    frame,
                    phase="prepare",
                    iteration=frame.iteration + 1,
                )
            )
            return
        for carry, value in zip(region.carried, values, strict=True):
            state.bind(carry.result, value, replace_existing=False)
        state.remove_artifacts((*body_inputs, *produced))
        cursor.pop()

    @staticmethod
    def _evaluate_predicate(
        state: DiffusionRequestState,
        predicate: PredicateSpec,
    ) -> bool:
        try:
            value = state.lookup(predicate.field_path)
        except RuntimeStateError:
            if predicate.operator is PredicateOperator.PRESENT:
                return False
            raise
        parameters = predicate.parameters.to_dict()
        if predicate.operator is PredicateOperator.PRESENT:
            return True
        if predicate.operator is PredicateOperator.EQUALS:
            return value == parameters.get("value")
        if predicate.operator is PredicateOperator.NOT_EQUALS:
            return value != parameters.get("value")
        if predicate.operator is PredicateOperator.IN:
            candidates = parameters.get("values")
            if isinstance(candidates, (str, bytes)) or not isinstance(
                candidates, Sequence
            ):
                raise InterpreterError("in predicate requires a values sequence")
            return value in candidates
        return value in {True, "SUPPORTED", "supported"}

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
        for child in children:
            self._index_region(child)

    def _produced_names(self, region: Region) -> tuple[str, ...]:
        if isinstance(region, OperationNode):
            return tuple(item.name for item in region.operation.outputs)
        if isinstance(region, SequenceRegion):
            children = region.children
            own: tuple[str, ...] = ()
        elif isinstance(region, ParallelRegion):
            children = region.branches
            own = ()
        elif isinstance(region, JoinRegion):
            children = (*region.branches, region.join)
            own = ()
        elif isinstance(region, ConditionalRegion):
            children = (*(case.body for case in region.cases), region.default)
            own = ()
        elif isinstance(region, MapRegion):
            children = (region.body,)
            own = tuple(item.result.name for item in region.outputs)
        elif isinstance(region, LoopRegion):
            children = (region.body,)
            own = tuple(item.result.name for item in region.carried)
        else:
            children = (region.body,)
            own = ()
        return tuple(
            sorted(
                set(own).union(
                    name for child in children for name in self._produced_names(child)
                )
            )
        )

    @staticmethod
    def _target_id(region: Region) -> str:
        return region.node_id if isinstance(region, OperationNode) else region.region_id

    def _validate_state(self, state: DiffusionRequestState) -> None:
        if not isinstance(state, DiffusionRequestState):
            raise TypeError("state must be DiffusionRequestState")
        expected = {item.name: item for item in self._program.inputs}
        for name, spec in expected.items():
            value = state.artifact(name)
            if not artifact_specs_compatible(spec, value.spec):
                raise InterpreterError(f"program input schema mismatch: {name}")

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
