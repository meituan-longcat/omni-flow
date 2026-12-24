"""SmolVLA Action Expert on the stage-free Diffusion V2 runtime."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import adapter_call
from omni_flow.utils.native_runtime.hook_adapters import async_implementation

import asyncio

import json
import math
from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.diffusion.backends.sglang import (
    PagedKVBranch,
)
from omni_flow.compute_flow.diffusion.backbone.protocol import (
    BackboneForwardResult,
    BatchedBackboneForwardPlan,
    ForwardRowPlan,
)
from omni_flow.compute_flow.diffusion.contracts import (
    BranchInput,
    DiffusionRequest,
    DiffusionSamplingParams,
    OutputModality,
    OutputProductSpec,
    OutputSpec,
    PrefixMode,
    RequestStreamMode,
    StreamPolicy,
)
from omni_flow.compute_flow.diffusion.identity import (
    BatchRowKey,
    FrozenParams,
    RequestGeneration,
    stable_digest,
)
from omni_flow.compute_flow.diffusion.program.interpreter import (
    OperationContext,
    OperationInvocation,
    OperationResult,
)
from omni_flow.compute_flow.diffusion.runtime.admission import ResourceDemand
from omni_flow.compute_flow.diffusion.runtime.batch import BatchRowSpec
from omni_flow.compute_flow.diffusion.runtime.migration_adapter import (
    PagedSglangModelNumericsBase,
)
from omni_flow.compute_flow.diffusion.runtime.migration_runtime import (
    build_external_prefix_ref,
    build_paged_sglang_runtime,
)
from omni_flow.compute_flow.diffusion.runtime.tensor_outputs import (
    publish_graph_tensor,
)
from omni_flow.compute_flow.diffusion.runtime.graph_output import (
    resolve_single_final_tensor,
)
from omni_flow.compute_flow.diffusion.runtime.orchestrator import LeafInvocationPlan
from omni_flow.compute_flow.diffusion.runtime.output import OutputFrame
from omni_flow.compute_flow.diffusion.runtime.role import DiffusionV2RoleBase
from omni_flow.compute_flow.diffusion.runtime.state import (
    ArtifactValue,
    DiffusionRequestState,
)
from omni_flow.compute_flow.llm.resident_forward_spec import (
    build_flow_euler_extras,
)
from ..checkpoint import load_smolvla_checkpoint
from .diffusion_v2_adapter import (
    MIGRATION_SPEC,
    build_smolvla_schedule,
    project_smolvla_request,
)


_MANIFEST_DIGEST = stable_digest("smolvla/diffusion-v2", "1")


class _SmolVLANumerics(PagedSglangModelNumericsBase):
    model_id = MIGRATION_SPEC.model_id

    def __init__(
        self, checkpoint, runtime, kv_planner, *, fuse_resident_denoise_loop=False
    ) -> None:
        super().__init__(runtime, kv_planner)
        self.checkpoint = checkpoint
        self.fuse_resident_denoise_loop = bool(fuse_resident_denoise_loop)
        self._schedule_cache: dict[int, Any] = {}
        self._input_ids_cache: dict[int, torch.Tensor] = {}
        self._step_sig_cache: dict[tuple[int, int, int, int], tuple[list[list[float]], list[list[float]]]] = {}

    def validate_request(self, request, graph_values) -> None:
        if request.model_manifest_digest != _MANIFEST_DIGEST:
            raise ValueError("SmolVLA manifest identity mismatch")
        if len(request.branches) != 1 or request.branches[0].branch_id != "cond":
            raise ValueError("SmolVLA requires one conditional action row")
        if request.output.products[0].modality is not OutputModality.ACTION:
            raise ValueError("SmolVLA output must be an action chunk")
        if len(graph_values["prefix_page_ids"]) != math.ceil(int(graph_values["prefix_len"]) / self.kv_planner.page_size):
            raise ValueError("SmolVLA prefix identity is incomplete")

    def request_parameters(self, request, graph_values) -> FrozenParams:
        fused = (
            self.fuse_resident_denoise_loop
            and request.stream.mode is RequestStreamMode.FINAL
        )
        return FrozenParams(
            {
                "request": {
                    # The numerical leaf executes the complete schedule when
                    # final-only streaming permits a resident loop.  Keep the
                    # canonical request/schedule at its original length while
                    # presenting one atomic leaf to the V2 interpreter.
                    "num_steps": 1 if fused else request.sampling.num_steps,
                },
                "resident_loop_fused": fused,
                "resident_loop_steps": (
                    int(graph_values["num_steps"]) if fused else 1
                ),
            }
        )

    def _forward_workspace_bounds(self, values, latent, plan):
        from omni_flow.data_flow.client.forward.workspace import dense_layout_capacity
        chunk = int(values["chunk_size"])
        prefix = int(values["prefix_len"])
        inputs = [((chunk,), torch.int32), ((chunk,), plan.slot_ids.dtype),
            ((prefix,), plan.slot_ids.dtype),
            ((len(values["prefix_valid_mask"]),), torch.bool),
            (tuple(latent.shape), latent.dtype), ((1,), torch.float32)]
        # A fused flow-Euler loop transports the same action state and a plain
        # numeric schedule; the unfused step also transports one timestep.
        return dense_layout_capacity(inputs), dense_layout_capacity([
            ((latent.numel(), 1), torch.float32)])

    @resource_program
    def _allocate_and_prepare(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        latent_sample: torch.Tensor | None = None,
    ) -> None:
        digest = request.request_generation.digest
        if digest in self._slot_plans:
            return
        slot_plan = yield adapter_call(
            self.kv_planner,
            "allocate",
            request.request_generation,
            session_id=request.request_key.session_id,
            branches=(
                PagedKVBranch(
                    "cond",
                    int(graph_values["chunk_size"]),
                    resident_page_ids=tuple(graph_values["prefix_page_ids"]),
                    resident_tokens=int(graph_values["prefix_len"]),
                ),
            ),
        )
        if latent_sample is None:
            latent_sample = torch.empty(
                (1, int(graph_values["chunk_size"]), int(graph_values["action_width"])),
                dtype=torch.float32,
                device="cpu",
            )
        input_bytes, output_bytes = self._forward_workspace_bounds(
            graph_values, latent_sample, slot_plan
        )
        yield adapter_call(
            self.kv_planner,
            "prepare_workspace",
            request.request_generation,
            self.runtime,
            input_bytes,
            output_bytes,
            slot_plan,
        )
        self._slot_plans[digest] = slot_plan

    pre_allocate_async = _allocate_and_prepare.asynchronous

    def _execute_local_pure(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult:
        kind = context.operation.kind
        if kind.endswith("normalize_condition"):
            value = dict(graph_values)
        elif kind.endswith("prepare_schedule"):
            n_steps = int(request.sampling.num_steps)
            value = self._schedule_cache.get(n_steps)
            if value is None:
                value = build_smolvla_schedule(n_steps)
                self._schedule_cache[n_steps] = value
            state.solver_state["schedule"] = value
        elif kind.endswith("prepare_latent"):
            generator = torch.Generator(device=self.runtime.device)
            generator.manual_seed(request.sampling.seed)
            value = torch.randn(
                (
                    1,
                    int(graph_values["chunk_size"]),
                    int(graph_values["action_width"]),
                ),
                generator=generator,
                device=self.runtime.device,
                dtype=torch.float32,
            )
        elif kind.endswith("guidance_combine"):
            value = context.inputs[0].value
        elif kind.endswith("solver_step"):
            if bool(state.parameters.get("resident_loop_fused", False)):
                value = context.input("noise.guided").value
            else:
                schedule = state.solver_state["schedule"]
                step = schedule.steps[context.iteration_index]
                value = context.input("latent.loop").value + (
                    step.sigma_next - step.sigma
                ) * context.input("noise.guided").value
        else:
            raise ValueError(f"unsupported SmolVLA V2 operation: {kind}")
        return OperationResult(
            (ArtifactValue(context.operation.outputs[0], value),),
            context.operation.effects,
        )

    def execute_local_sync(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult | None:
        if (
            context.operation.kind.endswith("prepare_latent")
            and request.request_generation.digest not in self._slot_plans
        ):
            return None
        return self._execute_local_pure(request, graph_values, state, context)

    def execute_local(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult:
        result = self._execute_local_pure(request, graph_values, state, context)
        if (
            context.operation.kind.endswith("prepare_latent")
            and request.request_generation.digest not in self._slot_plans
        ):
            self._allocate_and_prepare(
                request, graph_values, result.outputs[0].value
            )
        return result

    @async_implementation(execute_local)
    async def execute_local_async(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        context: OperationContext,
    ) -> OperationResult:
        result = self._execute_local_pure(request, graph_values, state, context)
        if (
            context.operation.kind.endswith("prepare_latent")
            and request.request_generation.digest not in self._slot_plans
        ):
            await self.pre_allocate_async(
                request, graph_values, result.outputs[0].value
            )
        return result

    def plan_leaf(
        self,
        request: DiffusionRequest,
        graph_values: Mapping[str, Any],
        state: DiffusionRequestState,
        invocation: OperationInvocation,
    ) -> LeafInvocationPlan:
        slot_plan = self._slot_plans[request.request_generation.digest]
        chunk = int(graph_values["chunk_size"])
        prefix = int(graph_values["prefix_len"])
        row_key = BatchRowKey(
            request.request_generation,
            request.output.primary_product_id,
            "cond",
        )
        row = BatchRowSpec(row_key, chunk, prefix + chunk)
        forward_row = ForwardRowPlan(
            row_key,
            invocation.context.inputs,
            slot_plan.row_views[0],
            FrozenParams(
                {
                    "step_index": invocation.context.iteration_index,
                    "resident_loop_steps": int(
                        state.parameters.get("resident_loop_steps", 1)
                    ),
                }
            ),
        )
        tensor_bytes = chunk * int(graph_values["action_width"]) * 4
        demand = ResourceDemand(
            current_tokens=chunk,
            physical_rows=1,
            shared_page_ids=tuple(
                view.view_id
                for view in slot_plan.row_views[0]
                if view.ranges[0].access.value == "read_only"
            ),
            private_kv_pages=math.ceil(chunk / self.kv_planner.page_size),
            attention_work=chunk * (prefix + chunk),
            latent_bytes=tensor_bytes,
            workspace_bytes=tensor_bytes,
            estimator="smolvla.action_chunk.exact",
        )
        return LeafInvocationPlan(
            (row,),
            (forward_row,),
            demand,
            FrozenParams(
                {
                    "prefix_len": prefix,
                    "chunk_size": chunk,
                    "action_width": int(graph_values["action_width"]),
                    "resident_loop_steps": int(
                        state.parameters.get("resident_loop_steps", 1)
                    ),
                }
            ),
        )

    def consume_leaf_result(
        self, request, graph_values, state, invocation, result: BackboneForwardResult
    ) -> OperationResult:
        del request, graph_values, state
        if len(result.rows) != 1:
            raise ValueError("SmolVLA leaf returned the wrong row count")
        return OperationResult(
            result.rows[0].outputs, invocation.context.operation.effects
        )

    def preview_value(self, request, graph_values, state, invocation, result):
        del request, graph_values, state, invocation
        return result.outputs[0].value

    @resource_program
    def batch_forward(
        self, runtime: Any, batch: BatchedBackboneForwardPlan
    ) -> Mapping[str, tuple[tuple[ArtifactValue, ...], ...]]:
        actions = []
        masks = []
        slot_ids = []
        prefix_slot_ids = []
        seq_lens = []
        prefix_lens = []
        extend_lens = []
        widths = []
        chunks = []
        schedules = []
        step_indices = []
        resident_loop_steps = []
        for plan in batch.plans:
            row = plan.rows[0]
            inputs = {item.spec.name: item.value for item in row.inputs}
            condition = inputs["condition.ready"]
            slot_plan = self._slot_plans[plan.request_generation.digest]
            step_index = int(row.metadata["step_index"])
            schedule = inputs["timestep.schedule"]
            schedules.append(schedule)
            step_indices.append(step_index)
            resident_loop_steps.append(
                int(row.metadata.get("resident_loop_steps", 1))
            )
            actions.append(inputs["latent.loop"])
            masks.append(condition["prefix_valid_mask"])
            slot_ids.append(slot_plan.slot_ids)
            if slot_plan.prefix_slot_ids is None:
                raise ValueError("SmolVLA action row lost its prefix slots")
            prefix_slot_ids.append(slot_plan.prefix_slot_ids)
            seq_lens.extend(slot_plan.seq_lens)
            prefix_lens.extend(slot_plan.extend_prefix_lens)
            extend_lens.extend(slot_plan.extend_seq_lens)
            widths.append(int(condition["action_width"]))
            chunks.append(int(condition["chunk_size"]))
        if len(set(widths)) != 1 or len(set(chunks)) != 1:
            raise ValueError("incompatible SmolVLA rows reached one physical batch")
        if len(set(resident_loop_steps)) != 1:
            raise ValueError("incompatible resident loop lengths reached one batch")
        total_tokens = sum(extend_lens)
        action_batch = torch.cat(actions, dim=0)
        input_ids = self._input_ids_cache.get(total_tokens)
        if input_ids is None or input_ids.device != runtime.device:
            input_ids = torch.zeros(
                total_tokens, dtype=torch.int32, device=runtime.device
            )
            self._input_ids_cache[total_tokens] = input_ids
        packed_slot_ids = torch.cat(slot_ids)
        packed_prefix_slot_ids = torch.cat(prefix_slot_ids)
        if all(isinstance(m, torch.Tensor) for m in masks):
            packed_masks = torch.cat(
                [m.to(dtype=torch.bool, device=runtime.device).reshape(1, -1) for m in masks],
                dim=0,
            )
        else:
            packed_masks = torch.tensor(
                [m.tolist() if isinstance(m, torch.Tensor) else list(m) for m in masks],
                dtype=torch.bool,
                device=runtime.device,
            )
        loop_steps = resident_loop_steps[0]
        bs_n = len(schedules)
        uniform_sched = bs_n > 0 and all(
            sc is schedules[0] and si == step_indices[0]
            for sc, si in zip(schedules, step_indices)
        )
        if uniform_sched:
            cache_k = (id(schedules[0]), step_indices[0], loop_steps, bs_n)
            cached_sd = self._step_sig_cache.get(cache_k)
            if cached_sd is None:
                sc0 = schedules[0]
                si0 = step_indices[0]
                s_list = [[float(sc0.steps[si0 + o].sigma)] * bs_n for o in range(loop_steps)]
                d_list = [
                    [float(sc0.steps[si0 + o].sigma_next - sc0.steps[si0 + o].sigma)] * bs_n
                    for o in range(loop_steps)
                ]
                cached_sd = (s_list, d_list)
                self._step_sig_cache[cache_k] = cached_sd
            step_sigmas, step_deltas = cached_sd
        else:
            step_sigmas = [
                [
                    float(schedule.steps[step_index + loop_offset].sigma)
                    for schedule, step_index in zip(
                        schedules, step_indices, strict=True
                    )
                ]
                for loop_offset in range(loop_steps)
            ]
            step_deltas = [
                [
                    schedule.steps[step_index + loop_offset].sigma_next
                    - schedule.steps[step_index + loop_offset].sigma
                    for schedule, step_index in zip(
                        schedules, step_indices, strict=True
                    )
                ]
                for loop_offset in range(loop_steps)
            ]
        extras = {
            "smolvla_action": True,
            "prefix_valid_mask": packed_masks,
        }
        if loop_steps > 1:
            extras = build_flow_euler_extras(
                extras,
                state=action_batch,
                model_input_key="actions",
                sigmas=step_sigmas,
                deltas=step_deltas,
            )
        else:
            extras["timesteps"] = torch.as_tensor(
                step_sigmas[0], dtype=torch.float32, device=runtime.device
            )
            extras["actions"] = action_batch
        physical_output = (yield adapter_call(self.kv_planner, "forward",
            [self._slot_plans[plan.request_generation.digest] for plan in batch.plans], runtime.forward_async,
            input_ids=input_ids,
            seq_lens=list(seq_lens),
            extend_prefix_lens=list(prefix_lens),
            extend_seq_lens=list(extend_lens),
            slot_ids=packed_slot_ids,
            req_pool_indices=list(range(len(batch.plans))),
            output_shape=[total_tokens * widths[0], 1],
            output_dtype=torch.float32,
            extras=extras,
            rid=batch.batch_id,
            prefix_slot_ids=packed_prefix_slot_ids,
        )).reshape(len(batch.plans), chunks[0], widths[0])
        return {
            plan.plan_id: (
                (
                    ArtifactValue(
                        plan.operation.outputs[0], physical_output[index : index + 1]
                    ),
                ),
            )
            for index, plan in enumerate(batch.plans)
        }

    batch_forward_async = batch_forward.asynchronous


class SmolVLADiffusionBackend(DiffusionV2RoleBase):
    """V2-scheduled causal action-chunk flow matching."""

    graph_output_layout = ("smolvla.diffusion.", False, "cpu")

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        self._bundle = None
        params = dict((config or {}).get("backend_params", {}) or {})
        model_path = str(params.get("model_path") or "")
        if not model_path:
            raise ValueError("SmolVLA diffusion backend requires model_path")
        self.model_path = model_path
        self.checkpoint = load_smolvla_checkpoint(model_path)
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        import gc
        gc.collect()
        gc.freeze()

    async def _prepare_graph_outputs(self, meta, request):
        numerics = self._bundle.adapter.numerics
        graph_values = self._bundle.adapter.graph_values(request.request_generation)
        results = await asyncio.gather(
            super()._prepare_graph_outputs(meta, request),
            numerics.pre_allocate_async(request, graph_values),
            return_exceptions=True,
        )
        for outcome in results:
            if isinstance(outcome, BaseException):
                raise outcome

    def _build_diffusion_orchestrator(self, config):
        params = dict(config.get("llm_backbone_params") or {})
        diffusion_params = dict(config.get("backend_params") or {})
        fuse_resident_loop = bool(
            diffusion_params.get("fuse_resident_denoise_loop", True)
        )
        max_running = int(params.get("max_running_requests", 32) or 32)
        self._bundle = build_paged_sglang_runtime(
            spec=MIGRATION_SPEC,
            backend_params=params,
            memory_manager=self.memory_manager,
            numerics_factory=lambda runtime, planner: _SmolVLANumerics(
                self.checkpoint,
                runtime,
                planner,
                fuse_resident_denoise_loop=fuse_resident_loop,
            ),
            weight_identity=f"smolvla:{_MANIFEST_DIGEST}",
            model_path=self.model_path,
            max_running_requests=max_running,
            max_total_tokens=int(params.get("max_total_tokens", 16_384) or 16_384),
            max_model_batch_rows=max_running,
            max_request_batch_size=0,
            enable_cross_request_batch_wait=bool(
                diffusion_params.get("enable_cross_request_batch_wait", False)
            ),
            cooperative_window_seconds=float(
                diffusion_params.get("cooperative_window_seconds", 0.001)
            ),
            max_singleton_step_burst=int(
                diffusion_params.get("max_singleton_step_burst", 10)
            ),
        )
        orch = self._bundle.orchestrator
        batch_wait_ms = diffusion_params.get("batch_wait_ms")
        initial_batch_wait_ms = diffusion_params.get("initial_batch_wait_ms")
        if batch_wait_ms is not None or initial_batch_wait_ms is not None:
            from dataclasses import replace
            from omni_flow.compute_flow.diffusion.runtime.scheduler import DiffusionScheduler

            prev_sched = orch.scheduler
            updated_config = replace(
                prev_sched.config,
                batch_wait_ns=(
                    int(float(batch_wait_ms) * 1_000_000)
                    if batch_wait_ms is not None
                    else prev_sched.config.batch_wait_ns
                ),
                initial_batch_wait_ns=(
                    int(float(initial_batch_wait_ms) * 1_000_000)
                    if initial_batch_wait_ms is not None
                    else prev_sched.config.initial_batch_wait_ns
                ),
            )
            orch.scheduler = DiffusionScheduler(
                prev_sched.admission,
                config=updated_config,
                fairness=prev_sched.fairness,
            )
        adaptive_wait_ms = float(diffusion_params.get("adaptive_batch_wait_ms", 2.5) or 0.0)
        target_batch_size = int(diffusion_params.get("target_batch_size", 16) or 16)
        if adaptive_wait_ms > 0.0:
            sched = orch.scheduler
            orig_schedule = sched.schedule
            wait_ns = int(adaptive_wait_ms * 1_000_000)
            from omni_flow.compute_flow.diffusion.runtime.scheduler import SchedulerTick

            def _aligned_schedule(*, now_ns: int):
                if isinstance(now_ns, bool) or not isinstance(now_ns, int) or now_ns < 0:
                    return orig_schedule(now_ns=now_ns)
                waiting = sched.waiting
                if waiting and len(waiting) < target_batch_size:
                    oldest_enq = min(candidate.enqueued_ns for candidate in waiting)
                    hold_until = oldest_enq + wait_ns
                    has_urgent_deadline = any(
                        candidate.deadline_ns is not None and candidate.deadline_ns <= hold_until
                        for candidate in waiting
                    )
                    if not has_urgent_deadline and now_ns < hold_until:
                        live_reqs = [
                            req for req in orch._requests.values()
                            if not req.managed.lifecycle.terminal
                        ]
                        has_preparing_peer = any(
                            req.queued_invocation_id is None for req in live_reqs
                        )
                        dispatch_index = getattr(self, "_request_dispatch", None)
                        has_arriving_peer = (
                            bool(dispatch_index.snapshot(False))
                            if dispatch_index is not None
                            else False
                        )
                        if (
                            has_preparing_peer
                            or has_arriving_peer
                            or (len(live_reqs) >= 2 and len(waiting) < len(live_reqs))
                        ):
                            return SchedulerTick(None, ())
                return orig_schedule(now_ns=now_ns)

            sched.schedule = _aligned_schedule

        return orch

    @resource_program
    def _project_diffusion_request(self, meta, values):
        projected = project_smolvla_request(
            values,
            default_num_steps=int(self.checkpoint.config["num_steps"]),
            chunk_size=int(self.checkpoint.chunk_size),
            action_width=int(self.checkpoint.max_action_dim),
        )
        generation = self._new_diffusion_generation(self._meta_key(meta))
        prefix_pages = tuple(projected["prefix_page_ids"])
        prefix_ref = build_external_prefix_ref(
            model_namespace="smolvla",
            generation=generation,
            prefix_length=int(projected["prefix_len"]),
            prefix_hashes=prefix_pages,
            model_revision=_MANIFEST_DIGEST,
            page_size=self._bundle.adapter.numerics.kv_planner.page_size,
            layout_key="action-prefix-layout",
            content_key="prefix-content",
            chain_key="prefix-page-chain",
            topology_key="source-topology",
            component_key="action-expert",
        )
        request = DiffusionRequest(
            generation,
            MIGRATION_SPEC.model_id,
            "1",
            "action_chunk",
            _MANIFEST_DIGEST,
            "observation_to_action",
            (
                BranchInput(
                    "cond", prefix_mode=PrefixMode.EXTERNAL_KV, prefix_ref=prefix_ref
                ),
            ),
            DiffusionSamplingParams(
                "flow_euler",
                int(projected["num_steps"]),
                seed=int(projected["action_seed"]),
            ),
            OutputSpec(
                (
                    OutputProductSpec(
                        "normalized_actions",
                        OutputModality.ACTION,
                        (
                            1,
                            int(projected["chunk_size"]),
                            int(projected["action_width"]),
                        ),
                    ),
                )
            ),
            stream=StreamPolicy(),
        )
        self._bundle.adapter.register_graph_values(generation, projected)
        return request

        yield from ()

    _project_diffusion_request_async = _project_diffusion_request.asynchronous

    @resource_program
    def _project_diffusion_frame(self, meta, frame: OutputFrame):
        _handle, tensor = resolve_single_final_tensor(
            self._bundle.tensor_store, frame
        )
        shared, _shape = yield from publish_graph_tensor.steps(
            output_name='smolvla.diffusion.normalized_actions',
            tensor=tensor,
            prepared_output=self.prepared_graph_outputs(frame.request_generation)[frame.output_id],
            flatten_last_dim=False,
        )
        graph_values = self._bundle.adapter.graph_values(frame.request_generation)
        return {
            "normalized_actions": shared,
            "decode_context_after_diffusion": str(graph_values["decode_context"]),
            "inference_metadata": json.dumps(
                {
                    "generator": "smolvla_diffusion_v2",
                    "num_steps": int(graph_values["num_steps"]),
                    "seed": int(graph_values["action_seed"]),
                },
                separators=(",", ":"),
            ),
        }


    _project_diffusion_frame_async = _project_diffusion_frame.asynchronous


__all__ = ["SmolVLADiffusionBackend"]
