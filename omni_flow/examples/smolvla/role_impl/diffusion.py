"""SmolVLA Action Expert on the stage-free Diffusion V2 runtime."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.diffusion_v2.artifacts import LeaseRef
from omni_flow.compute_flow.diffusion_v2.backends.sglang import (
    PagedKVBranch,
)
from omni_flow.compute_flow.diffusion_v2.backbone.protocol import (
    BackboneForwardResult,
    BatchedBackboneForwardPlan,
    ForwardRowPlan,
)
from omni_flow.compute_flow.diffusion_v2.contracts import (
    BranchInput,
    DiffusionRequest,
    DiffusionSamplingParams,
    OutputModality,
    OutputProductSpec,
    OutputSpec,
    PrefixCacheRef,
    PrefixMode,
    RequestStreamMode,
    StreamPolicy,
)
from omni_flow.compute_flow.diffusion_v2.identity import (
    BatchRowKey,
    FrozenParams,
    RequestGeneration,
    stable_digest,
)
from omni_flow.compute_flow.diffusion_v2.program.interpreter import (
    OperationContext,
    OperationInvocation,
    OperationResult,
)
from omni_flow.compute_flow.diffusion_v2.runtime.admission import ResourceDemand
from omni_flow.compute_flow.diffusion_v2.runtime.batch import BatchRowSpec
from omni_flow.compute_flow.diffusion_v2.runtime.migration_runtime import (
    build_paged_sglang_runtime,
)
from omni_flow.compute_flow.diffusion_v2.runtime.graph_output import (
    publish_graph_tensor,
    resolve_single_final_tensor,
)
from omni_flow.compute_flow.diffusion_v2.runtime.orchestrator import LeafInvocationPlan
from omni_flow.compute_flow.diffusion_v2.runtime.output import OutputFrame
from omni_flow.compute_flow.diffusion_v2.runtime.role import DiffusionV2RoleBase
from omni_flow.compute_flow.diffusion_v2.runtime.state import (
    ArtifactValue,
    DiffusionRequestState,
)
from omni_flow.compute_flow.utils.sglang_external_forward import (
    build_flow_euler_extras,
)
from ..checkpoint import load_smolvla_checkpoint
from .diffusion_v2_adapter import (
    MIGRATION_SPEC,
    build_smolvla_schedule,
    project_smolvla_request,
)


_MANIFEST_DIGEST = stable_digest("smolvla/diffusion-v2", "1")


class _SmolVLANumerics:
    model_id = MIGRATION_SPEC.model_id

    def __init__(
        self, checkpoint, runtime, kv_planner, *, fuse_resident_denoise_loop=False
    ) -> None:
        self.checkpoint = checkpoint
        self.runtime = runtime
        self.kv_planner = kv_planner
        self.fuse_resident_denoise_loop = bool(fuse_resident_denoise_loop)
        self._slot_plans = {}

    def validate_request(self, request, graph_values) -> None:
        if request.model_manifest_digest != _MANIFEST_DIGEST:
            raise ValueError("SmolVLA manifest identity mismatch")
        if len(request.branches) != 1 or request.branches[0].branch_id != "cond":
            raise ValueError("SmolVLA requires one conditional action row")
        if request.output.products[0].modality is not OutputModality.ACTION:
            raise ValueError("SmolVLA output must be an action chunk")
        if int(graph_values["prefix_len"]) != len(graph_values["prefix_hash_ids"]):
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

    def execute_local(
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
            value = build_smolvla_schedule(request.sampling.num_steps)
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
            self._slot_plans[request.request_generation.digest] = (
                self.kv_planner.allocate(
                    request.request_generation,
                    session_id=request.request_key.session_id,
                    branches=(
                        PagedKVBranch(
                            "cond",
                            int(graph_values["chunk_size"]),
                            tuple(graph_values["prefix_hash_ids"]),
                        ),
                    ),
                )
            )
        elif kind.endswith("guidance_combine"):
            value = context.inputs[0].value
        elif kind.endswith("solver_step"):
            if bool(state.parameters.get("resident_loop_fused", False)):
                # The resident numerical leaf already applied every Euler
                # update; its output occupies the conventional noise port so
                # the common program ABI does not need a model-specific node.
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

    def final_value(self, request, graph_values, state):
        del request, graph_values
        return state.artifact("latent.final").value

    def release_request(self, generation: RequestGeneration) -> None:
        self._slot_plans.pop(generation.digest, None)
        self.kv_planner.release_request(generation)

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
            masks.append(
                torch.as_tensor(
                    condition["prefix_valid_mask"],
                    dtype=torch.bool,
                    device=runtime.device,
                ).reshape(1, -1)
            )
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
        input_ids = torch.zeros(
            total_tokens, dtype=torch.int32, device=runtime.device
        )
        packed_slot_ids = torch.cat(slot_ids)
        packed_prefix_slot_ids = torch.cat(prefix_slot_ids)
        packed_masks = torch.cat(masks, dim=0)
        loop_steps = resident_loop_steps[0]
        step_sigmas = [
            [
                float(schedule.steps[step_index + loop_offset].sigma)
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
        physical_output = runtime.forward(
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
        ).reshape(len(batch.plans), chunks[0], widths[0])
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


class SmolVLADiffusionBackend(DiffusionV2RoleBase):
    """V2-scheduled causal action-chunk flow matching."""

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        self._bundle = None
        params = dict((config or {}).get("backend_params", {}) or {})
        model_path = str(params.get("model_path") or "")
        if not model_path:
            raise ValueError("SmolVLA diffusion backend requires model_path")
        self.model_path = model_path
        self.checkpoint = load_smolvla_checkpoint(model_path)
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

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
        return self._bundle.orchestrator

    def _project_diffusion_request(self, meta, values):
        projected = project_smolvla_request(
            values,
            default_num_steps=int(self.checkpoint.config["num_steps"]),
            chunk_size=int(self.checkpoint.chunk_size),
            action_width=int(self.checkpoint.max_action_dim),
        )
        generation = self._new_diffusion_generation(self._meta_key(meta))
        prefix_hashes = tuple(projected["prefix_hash_ids"])
        prefix_layout = stable_digest("smolvla/action-prefix-layout", "1")
        prefix_ref = PrefixCacheRef(
            cache_id=f"smolvla-prefix:{generation.digest}",
            owner=generation,
            branch_id="cond",
            prefix_length=int(projected["prefix_len"]),
            content_digest=stable_digest("smolvla/prefix-content", prefix_hashes),
            prefix_token_ids_digest=stable_digest(
                "smolvla/prefix-hash-chain", prefix_hashes
            ),
            semantic_layout_digest=prefix_layout,
            source_layout_digest=prefix_layout,
            source_topology_digest=stable_digest("smolvla/source-topology", "1"),
            component_identity_digest=stable_digest("smolvla/action-expert", "1"),
            model_revision=_MANIFEST_DIGEST,
            tokenizer_digest=stable_digest("smolvla/tokenizer", "1"),
            base_weight_epoch=0,
            adapter_version="1",
            quantization_identity="none",
            kv_generation=0,
            page_size=self._bundle.adapter.numerics.kv_planner.page_size,
            commit_rule_version="omniflow-page-hash-v1",
            lease=LeaseRef(
                f"smolvla-prefix/{generation.digest}",
                generation.generation,
                "global-parameter",
            ),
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

    def _project_diffusion_frame(self, meta, frame: OutputFrame):
        _handle, tensor = resolve_single_final_tensor(
            self._bundle.tensor_store, frame
        )
        shared, _shape = publish_graph_tensor(
            self.memory_manager,
            session_id=meta.session_id,
            request_id=meta.gc_id,
            output_name="smolvla.diffusion.normalized_actions",
            tensor=tensor,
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


__all__ = ["SmolVLADiffusionBackend"]
