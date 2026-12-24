# SPDX-License-Identifier: Apache-2.0
"""Framework-free model adapter used by the V00 vertical slice."""

from __future__ import annotations

import math
from omni_flow.compute_flow.utils.resource_program import resource_program

from omni_flow.control_flow.sdk.protocol import RequestKey

from ..artifacts import ArtifactKind, ArtifactSpec, FenceRef, Ownership, TensorHandle
from ..backbone.executor import ReferenceBackboneExecutor
from ..backbone.protocol import (
    BackboneForwardPlan,
    BackboneForwardResult,
    ForwardRowPlan,
)
from ..capabilities import CapabilityManifest, CapabilityResult
from ..components import ComponentHandle
from ..contracts import (
    BranchInput,
    DiffusionRequest,
    DiffusionSamplingParams,
    OutputModality,
    OutputProductSpec,
    OutputSpec,
    RequestStreamMode,
    StreamPolicy,
)
from ..domains import BackendRef, BatchProfile, ComponentRef, ExecutionDomainSpec
from ..identity import BatchRowKey, FrozenParams, RequestGeneration, stable_digest
from ..program.compiler import BoundProgram, ProgramCompiler
from ..program.interpreter import OperationContext, OperationInvocation, OperationResult
from ..program.ir import (
    DiffusionProgram,
    LoopCarrySpec,
    LoopKind,
    LoopRegion,
    OperationNode,
    SequenceRegion,
)
from ..program.ops import (
    BatchContract,
    EffectKind,
    OperationCatalog,
    OperationDefinition,
    OperationScope,
    OperationSpec,
)
from ..runtime.admission import AdmissionBudget, AdmissionController, ResourceDemand
from ..runtime.batch import BatchRowSpec
from ..runtime.orchestrator import (
    DiffusionOrchestrator,
    ExecutionBinding,
    LeafInvocationPlan,
)
from ..runtime.output import OutputFrame, StreamFrameKind
from ..runtime.scheduler import DiffusionScheduler, SchedulerConfig
from ..runtime.state import ArtifactValue, DiffusionRequestState
from ..solvers.base import (
    PredictionType,
    ReferenceTensorAlgebra,
    SolverRowState,
    SolverSchedule,
    SolverScheduleStep,
    initialize_row_state,
)
from ..solvers.euler import EulerSolver

SYNTHETIC_MODEL_ID = "omniflow.synthetic.dit"
_DENOISER_DOMAIN_ID = "synthetic.denoiser"
_DECODER_DOMAIN_ID = "synthetic.decoder"
_VECTOR_SIZE = 4
_DTYPE = "float32"
_MODEL_MANIFEST_DIGEST = stable_digest(
    "diffusion-v2/synthetic-model-manifest", SYNTHETIC_MODEL_ID, "1"
)


class SyntheticRuntimeError(RuntimeError):
    """Raised when the synthetic adapter receives unsupported input."""


class _SyntheticTensorStore:
    def __init__(self) -> None:
        self._values: dict[str, tuple[float, ...]] = {}
        self.releases: list[tuple[str, str]] = []

    def allocate(
        self,
        generation: RequestGeneration,
        *,
        sequence: int,
        name: str,
        kind: ArtifactKind,
        value: object,
    ) -> TensorHandle:
        vector = _vector(value, name)
        handle_id = "synthetic-output:" + stable_digest(
            "diffusion-v2/synthetic-output", generation, sequence, name, vector
        )
        if handle_id in self._values:
            raise SyntheticRuntimeError("synthetic output identity already exists")
        self._values[handle_id] = vector
        return TensorHandle(
            handle_id,
            ArtifactSpec(name, kind, (_VECTOR_SIZE,), _DTYPE),
            "cpu",
            ownership=Ownership.OWNED,
            ready_fence=FenceRef(f"ready:{handle_id}", producer="synthetic"),
            nbytes=_VECTOR_SIZE * 4,
        )

    def resolve(self, handle: TensorHandle) -> tuple[float, ...]:
        try:
            return self._values[handle.handle_id]
        except KeyError as exc:
            raise SyntheticRuntimeError("synthetic output handle is not live") from exc

    def release(self, handle: TensorHandle, *, reason: str) -> None:
        if self._values.pop(handle.handle_id, None) is not None:
            self.releases.append((handle.handle_id, reason))


def _vector(value: object, name: str) -> tuple[float, ...]:
    if not isinstance(value, (tuple, list)) or len(value) != _VECTOR_SIZE:
        raise SyntheticRuntimeError(f"{name} must contain {_VECTOR_SIZE} values")
    result: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SyntheticRuntimeError(f"{name} must contain finite numbers")
        number = float(item)
        if not math.isfinite(number):
            raise SyntheticRuntimeError(f"{name} must contain finite numbers")
        result.append(number)
    return tuple(result)


def _artifact(name: str, kind: ArtifactKind) -> ArtifactSpec:
    return ArtifactSpec(name, kind, (_VECTOR_SIZE,), _DTYPE)


def _operation(
    op_id: str,
    kind: str,
    *,
    inputs: tuple[ArtifactSpec, ...],
    outputs: tuple[ArtifactSpec, ...],
    scope: OperationScope = OperationScope.REQUEST,
    component_ids: tuple[str, ...] = (),
    max_rows: int = 8,
) -> OperationNode:
    backend_leaf = bool(component_ids)
    execution_domain_id = None
    if component_ids:
        execution_domain_id = {
            "dit": _DENOISER_DOMAIN_ID,
            "vae": _DECODER_DOMAIN_ID,
        }[component_ids[0]]
    return OperationNode(
        f"node.{op_id}",
        OperationSpec(
            op_id,
            kind,
            "1",
            inputs=inputs,
            outputs=outputs,
            scope=scope,
            execution_domain_id=execution_domain_id,
            component_ids=component_ids,
            required_capabilities=("forward",) if backend_leaf else (),
            batch=BatchContract(fusible=backend_leaf, max_rows=max_rows),
        ),
    )


def _build_program(max_rows: int) -> DiffusionProgram:
    condition = _artifact("condition", ArtifactKind.CONDITION)
    latent_initial = _artifact("latent.initial", ArtifactKind.LATENT)
    latent_loop = _artifact("latent.loop", ArtifactKind.LATENT)
    noise = _artifact("noise.prediction", ArtifactKind.NOISE_PREDICTION)
    latent_next = _artifact("latent.next", ArtifactKind.LATENT)
    latent_final = _artifact("latent.final", ArtifactKind.LATENT)
    image = _artifact("image", ArtifactKind.IMAGE)
    prepare = _operation(
        "prepare", "synthetic.prepare", inputs=(condition,), outputs=(latent_initial,)
    )
    denoise = _operation(
        "denoise",
        "synthetic.denoiser_forward",
        inputs=(latent_loop,),
        outputs=(noise,),
        scope=OperationScope.STEP,
        component_ids=("dit",),
        max_rows=max_rows,
    )
    solve = _operation(
        "solve",
        "synthetic.euler_step",
        inputs=(latent_loop, noise),
        outputs=(latent_next,),
        scope=OperationScope.STEP,
    )
    loop = LoopRegion(
        "steps",
        LoopKind.DENOISE_STEP,
        "request.num_steps",
        128,
        SequenceRegion("step.body", (denoise, solve)),
        (LoopCarrySpec("latent.initial", latent_loop, "latent.next", latent_final),),
    )
    decode = _operation(
        "decode",
        "synthetic.vae_decode",
        inputs=(latent_final,),
        outputs=(image,),
        component_ids=("vae",),
        max_rows=max_rows,
    )
    return DiffusionProgram(
        "synthetic.linear",
        "1",
        SequenceRegion("synthetic.root", (prepare, loop, decode)),
        (condition,),
        ("image",),
    )


def _build_domains(max_batch_size: int) -> tuple[ExecutionDomainSpec, ...]:
    capabilities = CapabilityManifest(
        "synthetic.backend",
        (
            ("dtype.float32", CapabilityResult.supported()),
            ("forward", CapabilityResult.supported()),
        ),
    )
    batch = BatchProfile(
        max_request_batch_size=max_batch_size,
        max_model_batch_rows=max_batch_size,
        max_total_tokens=max_batch_size * _VECTOR_SIZE,
        max_inflight_requests=max_batch_size * 4,
    )
    backend = BackendRef("synthetic", "1", capabilities.digest)
    return (
        ExecutionDomainSpec(
            _DENOISER_DOMAIN_ID,
            backend,
            (ComponentRef("dit", "dit", "synthetic:dit@1"),),
            batch=batch,
            capabilities=capabilities,
            required_capabilities=("forward",),
        ),
        ExecutionDomainSpec(
            _DECODER_DOMAIN_ID,
            backend,
            (ComponentRef("vae", "vae", "synthetic:vae@1"),),
            batch=batch,
            capabilities=capabilities,
            required_capabilities=("forward",),
        ),
    )


def _build_bound_program(domains: tuple[ExecutionDomainSpec, ...]) -> BoundProgram:
    kinds = (
        ("synthetic.prepare", False),
        ("synthetic.denoiser_forward", True),
        ("synthetic.euler_step", False),
        ("synthetic.vae_decode", True),
    )
    catalog = OperationCatalog(
        "synthetic.catalog",
        tuple(
            OperationDefinition(
                kind,
                "1",
                tuple(OperationScope),
                (EffectKind.PURE,),
                requires_execution_domain=backend_leaf,
                required_capabilities=("forward",) if backend_leaf else (),
            )
            for kind, backend_leaf in kinds
        ),
    )
    return ProgramCompiler(
        catalog=catalog,
        runtime_capabilities=domains[0].capabilities,
        execution_domains=domains,
    ).compile(_build_program(domains[0].batch.max_model_batch_rows))


def _component_handles(domain: ExecutionDomainSpec) -> tuple[ComponentHandle, ...]:
    return tuple(
        ComponentHandle(
            f"synthetic-component:{component.component_id}",
            component,
            domain.backend_ref.backend_id,
            "cpu",
            stable_digest("diffusion-v2/synthetic-load", component.weight_identity),
            ready_fence=FenceRef(
                f"ready:synthetic-component:{component.component_id}",
                producer="synthetic",
            ),
        )
        for component in domain.component_refs
    )


def _schedule(num_steps: int) -> SolverSchedule:
    return SolverSchedule(
        tuple(
            SolverScheduleStep(
                index,
                1.0 - index / num_steps,
                1.0 - (index + 1) / num_steps,
                1.0 - index / num_steps,
            )
            for index in range(num_steps)
        ),
        PredictionType.FLOW,
    )


class _SyntheticAdapter:
    def __init__(
        self,
        bound_program: BoundProgram,
        store: _SyntheticTensorStore,
    ) -> None:
        self.bound_program = bound_program
        self.store = store

    def validate_request(self, request: DiffusionRequest) -> None:
        if request.model_id != SYNTHETIC_MODEL_ID:
            raise SyntheticRuntimeError("request targets another model")
        if request.model_manifest_digest != _MODEL_MANIFEST_DIGEST:
            raise SyntheticRuntimeError("synthetic model manifest digest mismatch")
        if request.sampling.solver.lower() != "euler":
            raise SyntheticRuntimeError("synthetic adapter supports only Euler")
        if request.sampling.num_outputs != 1 or len(request.branches) != 1:
            raise SyntheticRuntimeError("synthetic adapter supports one physical row")
        products = request.output.products
        if (
            len(products) != 1
            or products[0].modality is not OutputModality.IMAGE
            or products[0].shape != (_VECTOR_SIZE,)
        ):
            raise SyntheticRuntimeError("synthetic output must be image[4]")
        if request.stream.mode not in {
            RequestStreamMode.FINAL,
            RequestStreamMode.PREVIEW,
        }:
            raise SyntheticRuntimeError("synthetic adapter supports final or preview")
        try:
            _vector(request.controls["initial_latent"], "initial_latent")
        except KeyError as exc:
            raise SyntheticRuntimeError(
                "synthetic request requires controls.initial_latent"
            ) from exc

    def resolve_program(self, request: DiffusionRequest) -> BoundProgram:
        del request
        return self.bound_program

    def create_state(
        self,
        request: DiffusionRequest,
        program: BoundProgram,
    ) -> DiffusionRequestState:
        initial = _vector(request.controls["initial_latent"], "initial_latent")
        condition = next(
            item for item in program.program.inputs if item.name == "condition"
        )
        state = DiffusionRequestState(
            request.request_generation,
            (ArtifactValue(condition, initial),),
            parameters=FrozenParams(
                {"request": {"num_steps": request.sampling.num_steps}}
            ),
            base_seed=request.sampling.seed,
        )
        schedule = _schedule(request.sampling.num_steps)
        row_key = BatchRowKey(
            request.request_generation, request.output.primary_product_id, "main"
        )
        state.solver_state["solver"] = EulerSolver(schedule, ReferenceTensorAlgebra())
        state.solver_state["row"] = initialize_row_state(row_key, schedule, initial)
        return state

    @resource_program
    def execute_local(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult:
        if context.operation.kind == "synthetic.prepare":
            value = _vector(context.input("condition").value, "condition")
        elif context.operation.kind == "synthetic.euler_step":
            solver = state.solver_state["solver"]
            row_state = state.solver_state["row"]
            if not isinstance(solver, EulerSolver) or not isinstance(
                row_state, SolverRowState
            ):
                raise SyntheticRuntimeError("synthetic solver state is invalid")
            latent = _vector(context.input("latent.loop").value, "latent.loop")
            if latent != row_state.sample:
                raise SyntheticRuntimeError("solver sample diverged from loop carry")
            output = solver.step(
                row_state,
                _vector(context.input("noise.prediction").value, "noise.prediction"),
            )
            state.solver_state["row"] = output.state
            value = output.previous_sample
        else:
            raise SyntheticRuntimeError(
                f"unsupported local operation: {context.operation.kind}"
            )
        return OperationResult(
            (ArtifactValue(context.operation.outputs[0], value),),
            context.operation.effects,
        )

        yield from ()

    execute_local_async = execute_local.asynchronous

    def plan_leaf(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        invocation: OperationInvocation,
    ) -> LeafInvocationPlan:
        operation = invocation.context.operation
        row_state = state.solver_state["row"]
        if not isinstance(row_state, SolverRowState):
            raise SyntheticRuntimeError("synthetic solver row is invalid")
        scheduler_row = BatchRowSpec(row_state.row_key, _VECTOR_SIZE, _VECTOR_SIZE)
        compatibility: dict[str, object] = {"operation_digest": operation.digest}
        if (
            operation.scope is OperationScope.STEP
            and not operation.batch.allows_variable_timestep
        ):
            compatibility["step_index"] = row_state.step_index
        demand = ResourceDemand(
            current_tokens=_VECTOR_SIZE,
            physical_rows=1,
            attention_work=_VECTOR_SIZE * _VECTOR_SIZE,
            latent_bytes=_VECTOR_SIZE * 4,
            workspace_bytes=_VECTOR_SIZE * 4,
            output_bytes=_VECTOR_SIZE * 4 if operation.kind.endswith("decode") else 0,
            materializations=int(operation.kind.endswith("decode")),
            estimator="synthetic.exact",
        )
        forward_row = ForwardRowPlan(
            row_state.row_key,
            invocation.context.inputs,
            metadata=FrozenParams(
                {"iteration_path": invocation.context.iteration_path}
            ),
        )
        return LeafInvocationPlan(
            (scheduler_row,),
            (forward_row,),
            demand,
            FrozenParams(compatibility),
        )

    def consume_leaf_result(
        self,
        request: DiffusionRequest,
        state: DiffusionRequestState,
        invocation: OperationInvocation,
        result: BackboneForwardResult,
    ) -> OperationResult:
        del request, state
        if len(result.rows) != 1:
            raise SyntheticRuntimeError("synthetic leaf requires exactly one row")
        return OperationResult(
            result.rows[0].outputs,
            invocation.context.operation.effects,
        )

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
        if (
            invocation.context.operation.kind != "synthetic.euler_step"
            or request.stream.mode is not RequestStreamMode.PREVIEW
        ):
            return ()
        row_state = state.solver_state["row"]
        if not isinstance(row_state, SolverRowState):
            raise SyntheticRuntimeError("synthetic solver row is invalid")
        step_index = row_state.step_index - 1
        if (step_index + 1) % request.stream.preview_interval_steps:
            return ()
        handle = self.store.allocate(
            request.request_generation,
            sequence=next_sequence,
            name="latent.preview",
            kind=ArtifactKind.LATENT,
            value=result.outputs[0].value,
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
        handle = self.store.allocate(
            request.request_generation,
            sequence=sequence,
            name="image",
            kind=ArtifactKind.IMAGE,
            value=state.artifact("image").value,
        )
        return OutputFrame(
            request.request_generation,
            sequence,
            StreamFrameKind.FINAL,
            request.output.primary_product_id,
            (handle,),
            created_ns=observed_ns,
        )

    @staticmethod
    def denoise(row: ForwardRowPlan, plan: BackboneForwardPlan):
        _vector(row.inputs[0].value, "denoiser input")
        return (ArtifactValue(plan.operation.outputs[0], (1.0,) * _VECTOR_SIZE),)

    @staticmethod
    def decode(row: ForwardRowPlan, plan: BackboneForwardPlan):
        latent = _vector(row.inputs[0].value, "decoder input")
        return (
            ArtifactValue(
                plan.operation.outputs[0], tuple(item * 2.0 for item in latent)
            ),
        )


def make_synthetic_request(
    request_generation: RequestGeneration | None = None,
    *,
    initial_latent: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0),
    num_steps: int = 4,
    preview_interval_steps: int = 0,
    priority: int = 0,
) -> DiffusionRequest:
    generation = request_generation or RequestGeneration(
        RequestKey("synthetic-session", "synthetic-request"), 0
    )
    latent = _vector(initial_latent, "initial_latent")
    stream = (
        StreamPolicy()
        if preview_interval_steps == 0
        else StreamPolicy(RequestStreamMode.PREVIEW, preview_interval_steps)
    )
    return DiffusionRequest(
        generation,
        SYNTHETIC_MODEL_ID,
        "1",
        "reference",
        _MODEL_MANIFEST_DIGEST,
        "text_to_image",
        (BranchInput("main", prompt="synthetic"),),
        DiffusionSamplingParams("euler", num_steps, seed=0),
        OutputSpec(
            (OutputProductSpec("image", OutputModality.IMAGE, (_VECTOR_SIZE,)),)
        ),
        stream=stream,
        priority=priority,
        controls=FrozenParams({"initial_latent": latent}),
    )


class SyntheticDiffusionRole(DiffusionOrchestrator):
    """Concrete V00 adapter over the generic diffusion orchestrator."""

    def __init__(
        self,
        *,
        max_batch_size: int = 4,
        max_output_frames: int = 4,
        max_output_bytes: int = 256,
        max_active_requests: int | None = None,
    ) -> None:
        if (
            isinstance(max_batch_size, bool)
            or not isinstance(max_batch_size, int)
            or max_batch_size <= 0
        ):
            raise SyntheticRuntimeError("max_batch_size must be positive")
        self.domains = _build_domains(max_batch_size)
        self.domain = self.domains[0]
        self.bound_program = _build_bound_program(self.domains)
        self._store = _SyntheticTensorStore()
        adapter = _SyntheticAdapter(self.bound_program, self._store)
        bindings: dict[str, ExecutionBinding] = {}
        handlers = {
            _DENOISER_DOMAIN_ID: {("synthetic.denoiser_forward", "1"): adapter.denoise},
            _DECODER_DOMAIN_ID: {("synthetic.vae_decode", "1"): adapter.decode},
        }
        for domain in self.domains:
            handles = _component_handles(domain)
            executor = ReferenceBackboneExecutor(
                domain,
                handles,
                handlers[domain.domain_id],
            )
            bindings[domain.domain_id] = ExecutionBinding(domain, handles, executor)
        budget = AdmissionBudget(
            max_running_requests=max_batch_size * 4,
            max_total_tokens=max_batch_size * _VECTOR_SIZE,
            max_request_batch_size=max_batch_size,
            max_model_batch_rows=max_batch_size,
            max_attention_work=max_batch_size * _VECTOR_SIZE * _VECTOR_SIZE,
            max_latent_bytes=max_batch_size * _VECTOR_SIZE * 4,
            max_workspace_bytes=max_batch_size * _VECTOR_SIZE * 4,
            max_output_bytes=max_output_bytes * max_batch_size,
            max_inflight_materializations=max_batch_size,
        )
        scheduler = DiffusionScheduler(
            AdmissionController(budget),
            config=SchedulerConfig(
                max_queue_size=max_batch_size * 8,
                hol_scan_limit=max_batch_size * 8,
            ),
        )
        super().__init__(
            adapter=adapter,
            scheduler=scheduler,
            bindings=bindings,
            output_release_sink=self._store,
            max_inflight_requests=self.domain.batch.max_inflight_requests,
            max_output_frames=max_output_frames,
            max_output_bytes=max_output_bytes,
            max_active_requests=max_active_requests,
        )

    def resolve(self, handle: TensorHandle) -> tuple[float, ...]:
        return self._store.resolve(handle)

    def release_output(self, handle: TensorHandle) -> None:
        self._store.release(handle, reason="framework_release")


__all__ = (
    "SYNTHETIC_MODEL_ID",
    "SyntheticDiffusionRole",
    "SyntheticRuntimeError",
    "make_synthetic_request",
)
