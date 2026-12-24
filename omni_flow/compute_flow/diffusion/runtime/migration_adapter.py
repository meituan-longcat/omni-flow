# SPDX-License-Identifier: Apache-2.0
"""Reusable stage-free adapter shell for migrated model numerics."""

from __future__ import annotations

from omni_flow.utils.native_runtime.hook_adapters import require_async_override
from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import adapter_call

from collections.abc import Mapping
from typing import Any, Protocol
from omni_flow_data_flow_v2_native import NativeOwnedValues, NativeOwnedValuesError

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


class PagedSglangModelNumericsBase:
    """Shared lifecycle & default hooks for resident paged-KV model numerics.

    Subclasses own model-specific layout, leaf planning, local step updates and
    ``batch_forward_async``. Per-generation slot plans (and optional auxiliary
    state maps) are retired only *after* ``kv_planner.release_request_async``
    succeeds so failed or unconfirmed cleanups retain their backing state.
    """

    model_id: str

    def __init__(self, runtime: Any, kv_planner: Any) -> None:
        self.runtime = runtime
        self.kv_planner = kv_planner
        self._slot_plans: dict[str, Any] = {}

    def _release_generation_state(self, generation: RequestGeneration) -> None:
        self._slot_plans.pop(generation.digest, None)

    def request_parameters(
        self, request: DiffusionRequest, graph_values: Mapping[str, Any]
    ) -> FrozenParams:
        del graph_values
        return FrozenParams({"num_steps": request.sampling.num_steps})

    def consume_leaf_result(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        invocation: OperationInvocation,
        result: BackboneForwardResult,
    ) -> OperationResult:
        del request, graph_values, state
        return OperationResult(
            (
                ArtifactValue(
                    invocation.context.operation.outputs[0],
                    tuple(row.outputs[0].value for row in result.rows),
                ),
            ),
            invocation.context.operation.effects,
        )

    def preview_value(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        invocation: OperationInvocation,
        result: OperationResult,
    ) -> Any | None:
        del request, graph_values, state, invocation, result
        return None

    def final_value(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
    ) -> Any:
        del request, graph_values
        return state.artifact("latent.final").value

    @resource_program
    def release_request(self, generation: RequestGeneration) -> None:
        yield adapter_call(self.kv_planner, "release_request", generation)
        self._release_generation_state(generation)

    release_request_async = release_request.asynchronous

    @staticmethod
    def build_workspace_bounds(
        *,
        branch_lengths: Mapping[str, tuple[int, int]],
        hidden_size: int,
        extra_rows: int = 0,
    ) -> dict[str, int]:
        """Compute common resident forward workspace bounds across CFG branches.

        ``branch_lengths`` maps branch name -> ``(prefix_len, query_len)``.
        """
        if not branch_lengths:
            raise MigrationAdapterError("workspace bounds require at least one branch")
        total_query = sum(max(0, int(q)) for _p, q in branch_lengths.values())
        max_total = max(
            max(0, int(p)) + max(0, int(q)) for p, q in branch_lengths.values()
        )
        return {
            "batch_rows": len(branch_lengths) + max(0, int(extra_rows)),
            "total_query_tokens": total_query,
            "max_sequence_len": max_total,
            "hidden_size": max(1, int(hidden_size)),
        }


class StageFreeModelNumerics(Protocol):
    """Model-owned numerical seam; it contains no scheduler or Role state."""

    model_id: str

    def validate_request(
        self, request: DiffusionRequest, graph_values: Mapping[str, Any]
    ) -> None: ...

    def request_parameters(
        self, request: DiffusionRequest, graph_values: Mapping[str, Any]
    ) -> FrozenParams: ...

    async def execute_local_async(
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
        self._graph_values = NativeOwnedValues()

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
        try:
            self._graph_values.insert(key, key, dict(values))
        except NativeOwnedValuesError as exc:
            raise MigrationAdapterError("graph values are already registered") from exc

    async def release_request_async(self, generation: RequestGeneration) -> None:
        release = require_async_override(self.numerics, "release_request", optional=True)
        if release is not None:
            await release(generation)
        # Payloads can still back outstanding numerical IO when cleanup fails.
        # Only the original successful cleanup permits dropping their owners.
        self.tensor_store.release_generation(generation)
        self._graph_values.remove(self._key(generation))

    def graph_values(self, generation: RequestGeneration) -> Mapping[str, Any]:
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

    def execute_local_sync(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult | None:
        sync_fn = getattr(self.numerics, "execute_local_sync", None)
        if not callable(sync_fn):
            return None
        if type(self).execute_local_async is not StageFreeMigrationAdapter.execute_local_async:
            return None
        if "execute_local_async" in getattr(self, "__dict__", {}):
            return None
        result = sync_fn(request, self.graph_values(request.request_generation), state, context)
        if result is None:
            return None
        if not isinstance(result, OperationResult):
            raise MigrationAdapterError("model local operation returned invalid result")
        return result

    async def execute_local_async(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult:
        """Adapt the explicit async numerical hook to the original work owner."""

        try:
            asynchronous = require_async_override(self.numerics, "execute_local")
        except TypeError as error:
            raise MigrationAdapterError(str(error)) from error
        args = (request, self.graph_values(request.request_generation), state, context)

        result = await asynchronous(*args)
        if not isinstance(result, OperationResult):
            raise MigrationAdapterError("model local operation returned invalid result")
        return result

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
    "PagedSglangModelNumericsBase",
    "StageFreeMigrationAdapter",
    "StageFreeModelNumerics",
)
