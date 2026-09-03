# SPDX-License-Identifier: Apache-2.0
"""Reusable stage-free adapter shell for migrated model numerics."""

from __future__ import annotations

from collections.abc import Awaitable, Mapping
from threading import RLock
from typing import Any, Protocol

from ..artifacts import ArtifactKind
from ..backbone.protocol import BackboneForwardResult
from ..contracts import DiffusionRequest, OutputModality, RequestStreamMode
from ..identity import FrozenParams, RequestGeneration
from ..program.compiler import BoundProgram
from ..program.interpreter import (
    OperationContext,
    OperationInvocation,
    OperationResult,
)
from .orchestrator import LeafInvocationPlan
from .output import OutputFrame, StreamFrameKind
from .state import ArtifactValue, DiffusionRequestState
from .tensor_store import RuntimeTensorStore


class MigrationAdapterError(RuntimeError):
    pass


class StageFreeModelNumerics(Protocol):
    """Model-owned numerical seam; it contains no scheduler or Role state."""

    model_id: str

    def validate_request(
        self, request: DiffusionRequest, graph_values: Mapping[str, Any]
    ) -> None: ...

    def request_parameters(
        self, request: DiffusionRequest, graph_values: Mapping[str, Any]
    ) -> FrozenParams: ...

    def execute_local(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult: ...

    def plan_leaf(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        invocation: OperationInvocation,
    ) -> LeafInvocationPlan: ...

    def consume_leaf_result(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        invocation: OperationInvocation,
        result: BackboneForwardResult,
    ) -> OperationResult: ...

    def preview_value(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        invocation: OperationInvocation,
        result: OperationResult,
    ) -> Any | None: ...

    def final_value(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
    ) -> Any: ...


_MODALITY_KIND = {
    OutputModality.IMAGE: ArtifactKind.IMAGE,
    OutputModality.VIDEO: ArtifactKind.VIDEO,
    OutputModality.AUDIO: ArtifactKind.AUDIO,
    OutputModality.ACTION: ArtifactKind.ACTION,
    OutputModality.MESH: ArtifactKind.MESH,
    OutputModality.LATENT: ArtifactKind.LATENT,
    OutputModality.MULTIMODAL: ArtifactKind.TENSOR,
}


class StageFreeMigrationAdapter:
    """Glue one numerical implementation into the common V2 orchestrator.

    Graph tensors are registered out-of-band because canonical requests are
    immutable data contracts and must not contain live framework objects.
    """

    def __init__(
        self,
        *,
        bound_program: BoundProgram,
        numerics: StageFreeModelNumerics,
        tensor_store: RuntimeTensorStore,
    ) -> None:
        if not isinstance(bound_program, BoundProgram):
            raise MigrationAdapterError("bound_program is invalid")
        if not isinstance(tensor_store, RuntimeTensorStore):
            raise MigrationAdapterError("tensor_store is invalid")
        self.bound_program = bound_program
        self.numerics = numerics
        self.tensor_store = tensor_store
        self._graph_values: dict[str, dict[str, Any]] = {}
        self._lock = RLock()

    @staticmethod
    def _key(generation: RequestGeneration) -> str:
        if not isinstance(generation, RequestGeneration):
            raise MigrationAdapterError("request generation is invalid")
        return generation.digest

    def register_graph_values(
        self,
        generation: RequestGeneration,
        values: Mapping[str, Any],
    ) -> None:
        if not isinstance(values, Mapping):
            raise MigrationAdapterError("graph values must be a mapping")
        key = self._key(generation)
        with self._lock:
            if key in self._graph_values:
                raise MigrationAdapterError("graph values are already registered")
            self._graph_values[key] = dict(values)

    def release_request(self, generation: RequestGeneration) -> None:
        errors: list[BaseException] = []
        release = getattr(self.numerics, "release_request", None)
        if callable(release):
            try:
                release(generation)
            except BaseException as error:
                errors.append(error)
        try:
            with self._lock:
                self._graph_values.pop(self._key(generation), None)
        except BaseException as error:
            errors.append(error)
        try:
            self.tensor_store.release_generation(generation)
        except BaseException as error:
            errors.append(error)
        if errors:
            primary = errors[0]
            for secondary in errors[1:]:
                primary.add_note(f"additional request cleanup failure: {secondary!r}")
            raise primary

    def graph_values(self, generation: RequestGeneration) -> Mapping[str, Any]:
        with self._lock:
            try:
                return self._graph_values[self._key(generation)]
            except KeyError as exc:
                raise MigrationAdapterError(
                    "graph values are not registered for request"
                ) from exc

    def validate_request(self, request: DiffusionRequest) -> None:
        if request.model_id != self.numerics.model_id:
            raise MigrationAdapterError("request targets another model")
        self.numerics.validate_request(
            request, self.graph_values(request.request_generation)
        )

    def resolve_program(self, request: DiffusionRequest) -> BoundProgram:
        del request
        return self.bound_program

    def create_state(
        self, request: DiffusionRequest, program: BoundProgram
    ) -> DiffusionRequestState:
        if program.digest != self.bound_program.digest:
            raise MigrationAdapterError("request resolved a different program")
        input_spec = next(
            item
            for item in program.program.inputs
            if item.name == "condition.input"
        )
        values = self.graph_values(request.request_generation)
        parameters = self.numerics.request_parameters(request, values)
        if not isinstance(parameters, FrozenParams):
            parameters = FrozenParams(parameters)
        return DiffusionRequestState(
            request.request_generation,
            (ArtifactValue(input_spec, values),),
            parameters=parameters,
            base_seed=request.sampling.seed,
            physical_rows=len(request.branches),
        )

    def execute_local(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult:
        result = self.numerics.execute_local(
            request,
            self.graph_values(request.request_generation),
            state,
            context,
        )
        if not isinstance(result, OperationResult):
            raise MigrationAdapterError("model local operation returned invalid result")
        return result

    def execute_local_deferred(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> Awaitable[OperationResult] | None:
        """Forward an optional model-owned nonblocking local-operation hook."""

        defer = getattr(self.numerics, "execute_local_deferred", None)
        if not callable(defer):
            return None
        pending = defer(
            request,
            self.graph_values(request.request_generation),
            state,
            context,
        )
        if pending is None:
            return None

        async def validate_result() -> OperationResult:
            result = await pending
            if not isinstance(result, OperationResult):
                raise MigrationAdapterError(
                    "model deferred local operation returned invalid result"
                )
            return result

        return validate_result()

    def plan_leaf(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        invocation: OperationInvocation,
    ) -> LeafInvocationPlan:
        plan = self.numerics.plan_leaf(
            request,
            self.graph_values(request.request_generation),
            state,
            invocation,
        )
        if not isinstance(plan, LeafInvocationPlan):
            raise MigrationAdapterError("model leaf plan is invalid")
        return plan

    def consume_leaf_result(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        invocation: OperationInvocation,
        result: BackboneForwardResult,
    ) -> OperationResult:
        operation_result = self.numerics.consume_leaf_result(
            request,
            self.graph_values(request.request_generation),
            state,
            invocation,
            result,
        )
        if not isinstance(operation_result, OperationResult):
            raise MigrationAdapterError("model leaf result is invalid")
        return operation_result

    def output_frames(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        invocation: OperationInvocation,
        result: OperationResult,
        *,
        next_sequence: int,
        observed_ns: int,
    ) -> tuple[OutputFrame, ...]:
        if request.stream.mode not in {
            RequestStreamMode.PREVIEW,
            RequestStreamMode.PREVIEW_AND_CHUNK,
        }:
            return ()
        step_index = invocation.context.iteration_index
        if (step_index + 1) % request.stream.preview_interval_steps:
            return ()
        value = self.numerics.preview_value(
            request,
            self.graph_values(request.request_generation),
            state,
            invocation,
            result,
        )
        if value is None:
            return ()
        handle = self.tensor_store.put(
            request.request_generation,
            name="latent.preview",
            kind=ArtifactKind.LATENT,
            value=value,
            sequence=next_sequence,
        )
        return (
            OutputFrame(
                request.request_generation,
                next_sequence,
                StreamFrameKind.PREVIEW,
                request.output.primary_product_id,
                (handle,),
                step_index=step_index,
                created_ns=observed_ns,
            ),
        )

    def final_frame(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        *,
        sequence: int,
        observed_ns: int,
    ) -> OutputFrame:
        product = next(
            item
            for item in request.output.products
            if item.product_id == request.output.primary_product_id
        )
        value = self.numerics.final_value(
            request,
            self.graph_values(request.request_generation),
            state,
        )
        handle = self.tensor_store.put(
            request.request_generation,
            name=product.product_id,
            kind=_MODALITY_KIND[product.modality],
            value=value,
            sequence=sequence,
        )
        return OutputFrame(
            request.request_generation,
            sequence,
            StreamFrameKind.FINAL,
            product.product_id,
            (handle,),
            created_ns=observed_ns,
            metadata=FrozenParams(
                {
                    "model_id": request.model_id,
                    "model_variant": request.model_variant,
                    "stage_free": True,
                }
            ),
        )


__all__ = (
    "MigrationAdapterError",
    "StageFreeMigrationAdapter",
    "StageFreeModelNumerics",
)
