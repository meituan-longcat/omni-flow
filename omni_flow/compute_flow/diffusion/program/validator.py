# SPDX-License-Identifier: Apache-2.0
"""Static safety validator for structured diffusion programs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain

from ..artifacts import ArtifactSpec
from .ir import (
    ConditionalRegion,
    DiffusionProgram,
    JoinRegion,
    LoopRegion,
    MapRegion,
    MissingPolicy,
    OperationNode,
    ParallelRegion,
    Region,
    SequenceRegion,
    TransactionRegion,
)
from .ops import EffectKind, OperationSpec

_COMPILER_OWNED_EFFECTS = frozenset(
    {
        EffectKind.CLEANUP,
        EffectKind.COMMIT_ACK,
        EffectKind.TERMINAL_EMIT,
    }
)


class ProgramValidationError(ValueError):
    """Raised when a program cannot satisfy scheduler/runtime invariants."""


def _schema_key(spec: ArtifactSpec) -> tuple[object, ...]:
    return (
        spec.kind,
        spec.shape,
        spec.dtype,
        spec.layout,
        spec.metadata,
    )


def _compatible(left: ArtifactSpec, right: ArtifactSpec) -> bool:
    return _schema_key(left) == _schema_key(right)


@dataclass
class _State:
    artifacts: dict[str, ArtifactSpec]
    terminal_count: int = 0
    collective_trace: tuple[str, ...] = ()
    transaction_depth: int = 0
    transaction_writes: bool = False
    canonical_ready: bool = False
    commit_acked: bool = False

    def clone(self) -> _State:
        return _State(
            artifacts=dict(self.artifacts),
            terminal_count=self.terminal_count,
            collective_trace=self.collective_trace,
            transaction_depth=self.transaction_depth,
            transaction_writes=self.transaction_writes,
            canonical_ready=self.canonical_ready,
            commit_acked=self.commit_acked,
        )


class ProgramValidator:
    """Validate SSA artifacts, structured control, effects, and collectives."""

    def validate(
        self,
        program: DiffusionProgram,
        *,
        require_terminal: bool,
        allow_system_ops: bool,
    ) -> DiffusionProgram:
        if not isinstance(program, DiffusionProgram):
            raise TypeError("program must be a DiffusionProgram")
        self._validate_unique_ids(program.root)
        state = _State({item.name: item for item in program.inputs})
        result = self._validate_region(
            program.root,
            state,
            allow_system_ops=allow_system_ops,
        )
        missing_outputs = [
            name for name in program.outputs if name not in result.artifacts
        ]
        if missing_outputs:
            raise ProgramValidationError(
                "program outputs have no producer: " + ", ".join(missing_outputs)
            )
        if require_terminal:
            if result.terminal_count != 1:
                raise ProgramValidationError(
                    f"compiled program must emit exactly one terminal; got {result.terminal_count}"
                )
        elif result.terminal_count:
            raise ProgramValidationError(
                "model program may not emit terminal events; compiler owns terminal"
            )
        if result.transaction_depth:
            raise ProgramValidationError("program exits with an open transaction")
        return program

    def _validate_unique_ids(self, root: Region) -> None:
        region_ids: set[str] = set()
        node_ids: set[str] = set()
        operation_ids: set[str] = set()

        def visit(region: Region) -> None:
            if isinstance(region, OperationNode):
                if region.node_id in node_ids:
                    raise ProgramValidationError(f"duplicate node_id: {region.node_id}")
                if region.operation.op_id in operation_ids:
                    raise ProgramValidationError(
                        f"duplicate operation op_id: {region.operation.op_id}"
                    )
                node_ids.add(region.node_id)
                operation_ids.add(region.operation.op_id)
                return
            region_id = region.region_id
            if region_id in region_ids:
                raise ProgramValidationError(f"duplicate region_id: {region_id}")
            region_ids.add(region_id)
            if isinstance(region, SequenceRegion):
                for child in region.children:
                    visit(child)
            elif isinstance(region, (ParallelRegion, JoinRegion)):
                for branch in region.branches:
                    visit(branch)
                if isinstance(region, JoinRegion):
                    visit(region.join)
            elif isinstance(region, ConditionalRegion):
                for case in region.cases:
                    visit(case.body)
                visit(region.default)
            elif isinstance(region, (MapRegion, LoopRegion, TransactionRegion)):
                visit(region.body)

        visit(root)

    def _validate_region(
        self,
        region: Region,
        state: _State,
        *,
        allow_system_ops: bool,
    ) -> _State:
        if isinstance(region, OperationNode):
            return self._validate_operation(
                region.operation,
                state,
                allow_system_ops=allow_system_ops,
            )
        if isinstance(region, SequenceRegion):
            current = state
            for child in region.children:
                current = self._validate_region(
                    child,
                    current,
                    allow_system_ops=allow_system_ops,
                )
            return current
        if isinstance(region, ParallelRegion):
            return self._validate_parallel(
                region.branches,
                state,
                lockstep=region.lockstep_collectives,
                missing_policy=MissingPolicy.ERROR,
                join=None,
                allow_system_ops=allow_system_ops,
            )
        if isinstance(region, JoinRegion):
            return self._validate_parallel(
                region.branches,
                state,
                lockstep=region.lockstep_collectives,
                missing_policy=region.missing_policy,
                join=region.join,
                allow_system_ops=allow_system_ops,
            )
        if isinstance(region, ConditionalRegion):
            return self._validate_conditional(
                region,
                state,
                allow_system_ops=allow_system_ops,
            )
        if isinstance(region, MapRegion):
            return self._validate_map(region, state, allow_system_ops=allow_system_ops)
        if isinstance(region, LoopRegion):
            return self._validate_loop(region, state, allow_system_ops=allow_system_ops)
        return self._validate_transaction(
            region,
            state,
            allow_system_ops=allow_system_ops,
        )

    def _validate_operation(
        self,
        operation: OperationSpec,
        state: _State,
        *,
        allow_system_ops: bool,
    ) -> _State:
        if operation.kind.startswith("system.") and not allow_system_ops:
            raise ProgramValidationError(
                "system.* operation kinds are compiler-reserved"
            )
        if not allow_system_ops:
            forged_effects = set(operation.effects).intersection(
                _COMPILER_OWNED_EFFECTS
            )
            if forged_effects:
                raise ProgramValidationError(
                    "model operation declares compiler-owned effects: "
                    + ", ".join(sorted(item.value for item in forged_effects))
                )
        result = state.clone()
        for input_spec in operation.inputs:
            producer = result.artifacts.get(input_spec.name)
            if producer is None:
                if input_spec.optional:
                    continue
                raise ProgramValidationError(
                    f"operation {operation.op_id} input has no producer: {input_spec.name}"
                )
            if not _compatible(producer, input_spec):
                raise ProgramValidationError(
                    f"operation {operation.op_id} input schema mismatch: {input_spec.name}"
                )
        for output_spec in operation.outputs:
            if output_spec.name in result.artifacts:
                raise ProgramValidationError(
                    f"artifact has multiple producers: {output_spec.name}"
                )
            result.artifacts[output_spec.name] = output_spec

        effects = set(operation.effects)
        write_effects = {EffectKind.CACHE_PUBLISH, EffectKind.HISTORY_APPEND}
        if effects.intersection(write_effects):
            if result.transaction_depth == 0:
                raise ProgramValidationError(
                    f"operation {operation.op_id} publishes outside TransactionRegion"
                )
            if not result.canonical_ready:
                raise ProgramValidationError(
                    f"operation {operation.op_id} publishes before canonical forward"
                )
            result.transaction_writes = True
        if EffectKind.CANONICAL_FORWARD in effects:
            result.canonical_ready = True
        if EffectKind.COMMIT_ACK in effects:
            if result.transaction_depth == 0 or not result.transaction_writes:
                raise ProgramValidationError(
                    "commit ACK requires writes in an open transaction"
                )
            result.commit_acked = True
        if (
            EffectKind.DURABLE_EMIT in effects
            and operation.output.requires_commit_ack
            and not result.commit_acked
        ):
            raise ProgramValidationError(
                f"durable output {operation.op_id} occurs before commit ACK"
            )
        if EffectKind.TERMINAL_EMIT in effects:
            result.terminal_count += 1
        if operation.parallel.collective_signature:
            result.collective_trace += tuple(
                f"{','.join(operation.parallel.group_roles)}:{item}"
                for item in operation.parallel.collective_signature
            )
        return result

    def _validate_parallel(
        self,
        branches: tuple[Region, ...],
        state: _State,
        *,
        lockstep: bool,
        missing_policy: MissingPolicy,
        join: OperationNode | None,
        allow_system_ops: bool,
    ) -> _State:
        branch_states = [
            self._validate_region(
                branch, state.clone(), allow_system_ops=allow_system_ops
            )
            for branch in branches
        ]
        if any(item.terminal_count != state.terminal_count for item in branch_states):
            raise ProgramValidationError(
                "parallel/join branches may not emit terminal events"
            )
        base_names = set(state.artifacts)
        produced_by_branch = [
            set(item.artifacts) - base_names for item in branch_states
        ]
        duplicates = set()
        for index, names in enumerate(produced_by_branch):
            for other in produced_by_branch[index + 1 :]:
                duplicates.update(names.intersection(other))
        if duplicates:
            raise ProgramValidationError(
                "parallel branches have ambiguous artifact producers: "
                + ", ".join(sorted(duplicates))
            )
        if lockstep:
            traces = [
                item.collective_trace[len(state.collective_trace) :]
                for item in branch_states
            ]
            if any(trace != traces[0] for trace in traces[1:]):
                raise ProgramValidationError(
                    "parallel collective signatures are asymmetric"
                )
        merged = state.clone()
        for branch_state, names in zip(branch_states, produced_by_branch, strict=True):
            for name in names:
                merged.artifacts[name] = branch_state.artifacts[name]
        merged.collective_trace += tuple(
            chain.from_iterable(
                item.collective_trace[len(state.collective_trace) :]
                for item in branch_states
            )
        )
        merged.transaction_writes = state.transaction_writes or any(
            item.transaction_writes for item in branch_states
        )
        merged.canonical_ready = state.canonical_ready or any(
            item.canonical_ready for item in branch_states
        )
        merged.commit_acked = state.commit_acked or any(
            item.commit_acked for item in branch_states
        )
        if join is None:
            return merged
        if missing_policy is MissingPolicy.ERROR:
            for input_spec in join.operation.inputs:
                if input_spec.name not in merged.artifacts and not input_spec.optional:
                    raise ProgramValidationError(
                        f"join input missing from branches: {input_spec.name}"
                    )
        return self._validate_operation(
            join.operation,
            merged,
            allow_system_ops=allow_system_ops,
        )

    def _validate_conditional(
        self,
        region: ConditionalRegion,
        state: _State,
        *,
        allow_system_ops: bool,
    ) -> _State:
        predicates = [case.predicate for case in region.cases]
        if any(not predicate.rank_convergent for predicate in predicates):
            raise ProgramValidationError(
                "conditional predicates must be rank-convergent"
            )
        branch_states = [
            self._validate_region(
                case.body, state.clone(), allow_system_ops=allow_system_ops
            )
            for case in region.cases
        ]
        branch_states.append(
            self._validate_region(
                region.default, state.clone(), allow_system_ops=allow_system_ops
            )
        )
        if any(item.terminal_count != state.terminal_count for item in branch_states):
            raise ProgramValidationError(
                "conditional branches may not emit terminal events"
            )
        traces = [
            item.collective_trace[len(state.collective_trace) :]
            for item in branch_states
        ]
        if any(trace != traces[0] for trace in traces[1:]):
            raise ProgramValidationError(
                "conditional collective signatures are asymmetric"
            )
        merged = state.clone()
        base_names = set(state.artifacts)
        produced_names = set().union(
            *(set(item.artifacts) - base_names for item in branch_states)
        )
        for name in sorted(produced_names):
            specs = [item.artifacts.get(name) for item in branch_states]
            present = [item for item in specs if item is not None]
            if not all(_compatible(present[0], item) for item in present[1:]):
                raise ProgramValidationError(
                    f"conditional artifact schemas disagree: {name}"
                )
            if len(present) != len(branch_states) and not all(
                item.optional for item in present
            ):
                raise ProgramValidationError(
                    f"conditional artifact is missing on a path but not optional: {name}"
                )
            merged.artifacts[name] = present[0]
        merged.collective_trace += traces[0]
        merged.transaction_writes = state.transaction_writes or any(
            item.transaction_writes for item in branch_states
        )
        merged.canonical_ready = state.canonical_ready or all(
            item.canonical_ready for item in branch_states
        )
        merged.commit_acked = state.commit_acked or all(
            item.commit_acked for item in branch_states
        )
        return merged

    def _validate_map(
        self,
        region: MapRegion,
        state: _State,
        *,
        allow_system_ops: bool,
    ) -> _State:
        if region.source_artifact not in state.artifacts:
            raise ProgramValidationError(
                f"map source has no producer: {region.source_artifact}"
            )
        if region.item_artifact.name in state.artifacts:
            raise ProgramValidationError(
                f"map item shadows an existing artifact: {region.item_artifact.name}"
            )
        body_state = state.clone()
        body_state.artifacts[region.item_artifact.name] = region.item_artifact
        body_result = self._validate_region(
            region.body,
            body_state,
            allow_system_ops=allow_system_ops,
        )
        if body_result.terminal_count != state.terminal_count:
            raise ProgramValidationError("map body may not emit terminal events")
        if (
            body_result.collective_trace != state.collective_trace
            and not region.rank_convergent
        ):
            raise ProgramValidationError("map with collectives must be rank-convergent")
        result = state.clone()
        for output in region.outputs:
            body_spec = body_result.artifacts.get(output.body_artifact)
            if body_spec is None:
                raise ProgramValidationError(
                    f"map output has no body producer: {output.body_artifact}"
                )
            if not _compatible(body_spec, output.result):
                raise ProgramValidationError(
                    f"map output schema mismatch: {output.result.name}"
                )
            if output.result.name in result.artifacts:
                raise ProgramValidationError(
                    f"artifact has multiple producers: {output.result.name}"
                )
            result.artifacts[output.result.name] = output.result
        result.collective_trace += body_result.collective_trace[
            len(state.collective_trace) :
        ]
        return result

    def _validate_loop(
        self,
        region: LoopRegion,
        state: _State,
        *,
        allow_system_ops: bool,
    ) -> _State:
        body_state = state.clone()
        for carry in region.carried:
            initial = state.artifacts.get(carry.initial_artifact)
            if initial is None:
                raise ProgramValidationError(
                    f"loop carry initial artifact has no producer: {carry.initial_artifact}"
                )
            if not _compatible(initial, carry.body_input):
                raise ProgramValidationError(
                    f"loop carry input schema mismatch: {carry.body_input.name}"
                )
            if carry.body_input.name in body_state.artifacts:
                raise ProgramValidationError(
                    f"loop body input shadows artifact: {carry.body_input.name}"
                )
            body_state.artifacts[carry.body_input.name] = carry.body_input
        body_result = self._validate_region(
            region.body,
            body_state,
            allow_system_ops=allow_system_ops,
        )
        if body_result.terminal_count != state.terminal_count:
            raise ProgramValidationError("loop body may not emit terminal events")
        if (
            body_result.collective_trace != state.collective_trace
            and not region.rank_convergent
        ):
            raise ProgramValidationError(
                "loop with collectives must be rank-convergent"
            )
        result = state.clone()
        for carry in region.carried:
            produced = body_result.artifacts.get(carry.body_output)
            if produced is None:
                raise ProgramValidationError(
                    f"loop body output has no producer: {carry.body_output}"
                )
            if not _compatible(produced, carry.result):
                raise ProgramValidationError(
                    f"loop carry result schema mismatch: {carry.result.name}"
                )
            if carry.result.name in result.artifacts:
                raise ProgramValidationError(
                    f"artifact has multiple producers: {carry.result.name}"
                )
            result.artifacts[carry.result.name] = carry.result
        body_trace = body_result.collective_trace[len(state.collective_trace) :]
        result.collective_trace += tuple(
            f"loop[{region.loop_kind.value}]::{item}" for item in body_trace
        )
        return result

    def _validate_transaction(
        self,
        region: TransactionRegion,
        state: _State,
        *,
        allow_system_ops: bool,
    ) -> _State:
        if state.transaction_depth:
            raise ProgramValidationError("nested TransactionRegion is not supported")
        transaction_state = state.clone()
        transaction_state.transaction_depth += 1
        transaction_state.transaction_writes = False
        transaction_state.canonical_ready = False
        transaction_state.commit_acked = False
        result = self._validate_region(
            region.body,
            transaction_state,
            allow_system_ops=allow_system_ops,
        )
        if result.terminal_count != state.terminal_count:
            raise ProgramValidationError(
                "transaction body may not emit terminal events"
            )
        if not result.transaction_writes:
            raise ProgramValidationError(
                "TransactionRegion has no publish/history write"
            )
        result.transaction_depth -= 1
        # A structured transaction denotes an ACK boundary even before the
        # compiler materializes the explicit system commit guard.
        result.commit_acked = True
        result.canonical_ready = state.canonical_ready
        result.transaction_writes = state.transaction_writes
        return result


__all__ = ("ProgramValidationError", "ProgramValidator")
