"""Cosmos3 video/action generation on the stage-free Diffusion V2 runtime."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import adapter_call, required_async_call

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from omni_flow.compute_flow.diffusion.backends.sglang import (
    PagedKVBranch,
)
from omni_flow.compute_flow.diffusion.backbone.protocol import (
    BackboneForwardResult,
    BatchedBackboneForwardPlan,
    ForwardRowPlan,
)
from omni_flow.compute_flow.diffusion.backends.torch.world_mrope import (
    action_positions,
    vision_positions,
)
from omni_flow.compute_flow.diffusion.backends.torch.cache_dit import (
    build_batched_cache_dit_metadata,
)
from omni_flow.compute_flow.diffusion.contracts import (
    BranchInput,
    DiffusionRequest,
    DiffusionSamplingParams,
    GuidanceMode,
    OutputModality,
    OutputProductSpec,
    OutputSpec,
    PrefixMode,
    StreamPolicy,
)
from omni_flow.compute_flow.diffusion.identity import (
    BatchRowKey,
    FrozenParams,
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
from omni_flow.compute_flow.diffusion.runtime.request_utils import (
    as_int_tuple,
    unwrap_single,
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
from omni_flow.data_flow.client.types import ACCELERATOR_REPLICAS_DEVICE
from .diffusion_v2_adapter import (
    MIGRATION_SPEC,
    build_cosmos3_decode_context,
    combine_cosmos3_guidance,
    project_cosmos3_request_extras,
)
from .modeling.cosmos3 import (
    COSMOS_DOMAIN_IDS_KEY,
    COSMOS_FORWARD_POSITIONS_KEY,
    COSMOS_MEDIA_KIND_KEY,
    COSMOS_MEDIA_VALUES_KEY,
    COSMOS_NOISY_MASK_KEY,
    COSMOS_OUTPUT_ROW_IDS_KEY,
    COSMOS_ROUTE_MASK_KEY,
    COSMOS_TIMESTEPS_KEY,
)
from .unipc_v2 import CosmosUniPCSchedulerV2


_MANIFEST_DIGEST = stable_digest("cosmos3/diffusion-v2", "1")


_one = unwrap_single


def _integer_tuple(value: Any) -> tuple[int, ...]:
    return as_int_tuple(unwrap_single(value), field_name="Cosmos3 prefix_hash_ids")


def _patchify(latents: torch.Tensor, patch: int = 2):
    batch, channels, frames, height, width = latents.shape
    padded_h = math.ceil(height / patch) * patch
    padded_w = math.ceil(width / patch) * patch
    if padded_h != height or padded_w != width:
        latents = F.pad(latents, (0, padded_w - width, 0, padded_h - height))
    hp, wp = padded_h // patch, padded_w // patch
    value = latents.reshape(batch, channels, frames, hp, patch, wp, patch)
    value = value.permute(0, 2, 3, 5, 4, 6, 1)
    return value.reshape(batch, frames * hp * wp, patch * patch * channels), hp, wp


def _unpatchify(tokens, frames, height, width, channels=48, patch=2):
    batch = tokens.shape[0]
    hp, wp = math.ceil(height / patch), math.ceil(width / patch)
    value = tokens.reshape(batch, frames, hp, wp, patch, patch, channels)
    value = value.permute(0, 6, 1, 2, 4, 3, 5)
    value = value.reshape(batch, channels, frames, hp * patch, wp * patch)
    return value[..., :height, :width]


class _Cosmos3Numerics(PagedSglangModelNumericsBase):
    model_id = MIGRATION_SPEC.model_id

    def __init__(self, runtime, kv_planner, model_root: Path) -> None:
        super().__init__(runtime, kv_planner)
        self.model_root = model_root

    def validate_request(self, request, graph_values) -> None:
        if request.model_manifest_digest != _MANIFEST_DIGEST:
            raise ValueError("Cosmos3 manifest identity mismatch")
        prefix_len = int(graph_values["prefix_len"])
        if prefix_len != len(graph_values["prefix_hash_ids"]):
            raise ValueError("Cosmos3 prefix hash chain does not cover prefix_len")
        expected = 2 if float(graph_values["diffusion_params"].get("guidance_scale", 1)) > 1 else 1
        if len(request.branches) != expected:
            raise ValueError("Cosmos3 CFG row contract is inconsistent")

    def request_parameters(self, request, graph_values):
        del graph_values
        return FrozenParams({"request": {"num_steps": request.sampling.num_steps}})

    def _prepare_latent(self, request, graph_values):
        params = graph_values["diffusion_params"]
        device = self.runtime.device
        dtype = torch.bfloat16
        frames = (int(params.get("num_frames", 121)) - 1) // 4 + 1
        height = int(params.get("height", 480)) // 16
        width = int(params.get("width", 832)) // 16
        generator = torch.Generator(device=device).manual_seed(request.sampling.seed)
        video = torch.randn(
            (1, 48, frames, height, width),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        mode = str(params.get("mode", "text_to_video"))
        video_mask = torch.ones((1, 1, frames, 1, 1), device=device, dtype=dtype)
        condition = _one(graph_values.get("condition_latents"))
        clean_video = None
        if isinstance(condition, torch.Tensor) and condition.numel():
            shape = torch.as_tensor(_one(graph_values["condition_shape"])).reshape(-1).tolist()
            ct, ch, cw = (int(item) for item in shape[-3:])
            clean_video = condition.reshape(ct, ch, cw, 48).permute(3, 0, 1, 2)[None]
            clean_video = clean_video.to(device=device, dtype=dtype)
            if (ch, cw) != (height, width):
                raise ValueError("Cosmos3 condition latent size differs from target")
            keep = min(frames, ct)
            if mode in {"policy", "inverse_dynamics"}:
                video[:, :, :keep] = clean_video[:, :, :keep]
                video_mask[:, :, :keep] = 0
            else:
                video[:, :, :1] = clean_video[:, :, :1]
                video_mask[:, :, :1] = 0
        chunk = int(
            params.get("action_chunk_size")
            or max(1, int(params.get("num_frames", 2)) - 1)
        )
        raw_dim = int(params.get("raw_action_dim") or 64)
        action = action_mask = None
        if mode in {"policy", "inverse_dynamics"}:
            action = torch.randn(
                (1, chunk, 64), generator=generator, device=device, dtype=dtype
            )
            action[..., raw_dim:] = 0
            action_mask = torch.ones((1, chunk, 1), device=device, dtype=dtype)
        elif mode == "forward_dynamics":
            action = _one(graph_values.get("action_latents"))
            if not isinstance(action, torch.Tensor):
                raise ValueError("Cosmos3 forward_dynamics requires action_latents")
            action = action.to(device=device, dtype=dtype)
            if action.ndim == 2:
                action = action[None]
            action_mask = torch.zeros((1, action.shape[1], 1), device=device, dtype=dtype)
            raw_dim = int(
                torch.as_tensor(graph_values.get("raw_action_dim", raw_dim)).reshape(-1)[0]
            )
        return {
            "video": video,
            "video_mask": video_mask,
            "clean_video": clean_video,
            "action": action,
            "action_mask": action_mask,
            "raw_dim": raw_dim,
        }

    def _forward_workspace_bounds(self, request, values, latent, plan):
        from omni_flow.data_flow.client.forward.workspace import dense_layout_capacity
        video_tokens, _, _ = _patchify(latent["video"])
        video_count = int(video_tokens.shape[1])
        action_count = 0 if latent["action"] is None else int(latent["action"].shape[1])
        branches = len(request.branches)
        tokens = branches * (video_count + action_count)
        negative = len(_integer_tuple(values.get("negative_input_ids", ()))) if branches > 1 else 0
        prefix = int(values["prefix_len"]) + negative
        denoise = [((tokens,), torch.int32), ((tokens,), plan.slot_ids.dtype),
            ((prefix,), plan.slot_ids.dtype), ((tokens,), torch.bool),
            ((tokens,), torch.int32), ((tokens, 192), latent["video"].dtype),
            ((tokens,), torch.float32), ((tokens,), torch.int64),
            ((tokens, 3), torch.int64), ((tokens, 1), latent["video"].dtype),
            ((tokens,), torch.int64)]
        prefix_input = [((negative,), torch.int32), ((negative,), plan.slot_ids.dtype),
                        ((negative,), plan.slot_ids.dtype)]
        prediction = branches * (video_count * 192 + action_count * 64)
        return max(dense_layout_capacity(denoise), dense_layout_capacity(prefix_input)), max(
            dense_layout_capacity([((prediction, 1), torch.bfloat16)]),
            dense_layout_capacity([((int(self.runtime.model_config["hidden_size"]), 1), torch.bfloat16)]))

    @resource_program
    def execute_local(self, request, graph_values, state, context):
        kind = context.operation.kind
        if kind.endswith("normalize_condition"):
            value = dict(graph_values)
        elif kind.endswith("prepare_schedule"):
            params = graph_values["diffusion_params"]
            shift = float(
                params.get(
                    "flow_shift",
                    3.0 if str(params.get("model_variant", "edge")) == "edge" else 10.0,
                )
            )
            value = CosmosUniPCSchedulerV2.from_model_root(
                self.model_root,
                num_inference_steps=request.sampling.num_steps,
                shift=shift,
                device=self.runtime.device,
                use_karras_sigmas=params.get("use_karras_sigmas"),
            )
            state.solver_state["scheduler"] = value
        elif kind.endswith("prepare_latent"):
            value = self._prepare_latent(request, graph_values)
            video_tokens, _, _ = _patchify(value["video"])
            gen_count = int(video_tokens.shape[1]) + (
                0 if value["action"] is None else int(value["action"].shape[1])
            )
            branches = [
                PagedKVBranch(
                    "cond", gen_count, tuple(graph_values["prefix_hash_ids"])
                )
            ]
            if len(request.branches) == 2:
                negative = _integer_tuple(graph_values["negative_input_ids"])
                branches.append(
                    PagedKVBranch(
                        "uncond",
                        gen_count,
                        # Edge publishes GEN-facing normalized K. Such pages
                        # cannot be extended by a later UND prefill because the
                        # raw UND K needed by the reasoner path is unavailable.
                        # Keep this request's negative prefix private and
                        # materialize it once before the denoise loop instead.
                        private_prefix_tokens=len(negative),
                    )
                )
            self._slot_plans[request.request_generation.digest] = (yield adapter_call(self.kv_planner, "allocate",
                request.request_generation,
                session_id=request.request_key.session_id,
                branches=tuple(branches),
            ))
            slot_plan = self._slot_plans[request.request_generation.digest]
            input_bytes, output_bytes = self._forward_workspace_bounds(request, graph_values, value, slot_plan)
            yield adapter_call(self.kv_planner, "prepare_workspace",
                request.request_generation, self.runtime, input_bytes, output_bytes, slot_plan)
            yield required_async_call(self, "_prepare_negative_prefix",
                                      request, graph_values, slot_plan)
        elif kind.endswith("guidance_combine"):
            predictions = context.inputs[0].value
            cond = predictions[0]
            if len(predictions) == 1:
                value = cond
            else:
                scale = float(graph_values["diffusion_params"].get("guidance_scale", 1))
                value = combine_cosmos3_guidance(cond, predictions[1], scale)
        elif kind.endswith("solver_step"):
            latent = dict(context.input("latent.loop").value)
            prediction = context.input("noise.guided").value
            video = latent["video"]
            action = latent["action"]
            video_tokens, _, _ = _patchify(video)
            video_rows = int(video_tokens.shape[1])
            flat = prediction.reshape(-1)
            video_numel = video_rows * 192
            video_pred = _unpatchify(
                flat[:video_numel].reshape(1, video_rows, 192),
                video.shape[2],
                video.shape[3],
                video.shape[4],
            ) * latent["video_mask"]
            action_pred = None
            if action is not None:
                action_pred = flat[video_numel:].reshape(1, action.shape[1], 64)
                action_pred = action_pred * latent["action_mask"]
                action_pred[..., latent["raw_dim"] :] = 0
                sample = torch.cat((video.reshape(1, -1), action.reshape(1, -1)), dim=1)
                model_output = torch.cat(
                    (video_pred.reshape(1, -1), action_pred.reshape(1, -1)), dim=1
                )
            else:
                sample, model_output = video, video_pred
            scheduler = state.solver_state["scheduler"]
            timestep = scheduler.timesteps[context.iteration_index]
            updated = scheduler.step(model_output, timestep, sample, return_dict=False)[0]
            if action is not None:
                split = video.numel()
                latent["video"] = updated[:, :split].reshape_as(video)
                latent["action"] = updated[:, split:].reshape_as(action)
                latent["action"][..., latent["raw_dim"] :] = 0
            else:
                latent["video"] = updated
            clean_video = latent["clean_video"]
            if clean_video is not None:
                keep = min(latent["video"].shape[2], clean_video.shape[2])
                mask = latent["video_mask"][:, :, :keep]
                latent["video"][:, :, :keep] = (
                    latent["video"][:, :, :keep] * mask
                    + clean_video[:, :, :keep] * (1 - mask)
                )
            value = latent
        else:
            raise ValueError(f"unsupported Cosmos3 V2 operation: {kind}")
        return OperationResult(
            (ArtifactValue(context.operation.outputs[0], value),),
            context.operation.effects,
        )


    execute_local_async = execute_local.asynchronous

    @staticmethod
    def _layout(latent, params, prefix_len, device):
        video = latent["video"]
        action = latent["action"]
        video_tokens, hp, wp = _patchify(video)
        video_count = int(video_tokens.shape[1])
        action_count = 0 if action is None else int(action.shape[1])
        media_offset = prefix_len + 15000
        vpos, _ = vision_positions(
            video.shape[2],
            hp,
            wp,
            media_offset,
            fps=float(params.get("fps", 24.0)) if video.shape[2] > 1 else None,
        )
        positions = [vpos]
        if action_count:
            apos, _ = action_positions(
                action_count, media_offset, action_fps=float(params.get("fps", 24.0))
            )
            positions.append(apos)
        return video_count, action_count, torch.cat(positions, dim=1).to(device)

    def plan_leaf(self, request, graph_values, state, invocation):
        latent = invocation.context.input("latent.loop").value
        params = graph_values["diffusion_params"]
        prefix_len = int(graph_values["prefix_len"])
        video_count, action_count, _ = self._layout(
            latent, params, prefix_len, self.runtime.device
        )
        gen_count = video_count + action_count
        negative_len = (
            len(_integer_tuple(graph_values.get("negative_input_ids", ())))
            if len(request.branches) == 2
            else 0
        )
        slot_plan = self._slot_plans[request.request_generation.digest]
        # Prefix preparation has physically completed before this leaf is
        # admitted; iterative rows contain only the generated suffix.
        current = [gen_count] + ([gen_count] if negative_len else [])
        visible = [prefix_len + gen_count] + ([negative_len + gen_count] if negative_len else [])
        rows = []
        forward_rows = []
        for index, branch in enumerate(request.branches):
            key = BatchRowKey(
                request.request_generation,
                request.output.primary_product_id,
                branch.branch_id,
            )
            rows.append(BatchRowSpec(key, current[index], visible[index]))
            forward_rows.append(
                ForwardRowPlan(
                    key,
                    invocation.context.inputs,
                    slot_plan.row_views[index],
                    FrozenParams({"step_index": invocation.context.iteration_index}),
                )
            )
        dtype_bytes = 2
        latent_bytes = latent["video"].numel() * dtype_bytes
        if latent["action"] is not None:
            latent_bytes += latent["action"].numel() * dtype_bytes
        private_pages = sum(
            math.ceil(gen_count / self.kv_planner.page_size) for _ in rows
        ) + sum(
            len(prefix.page_slots)
            for prefix in slot_plan.prefix_misses
            if prefix is not None
        )
        # Prepared private prefix pages stay resident throughout denoising,
        # but their tokens are not executed again in an iterative leaf.
        # Each suffix query attends its complete prefix + generation row.
        attention_work = sum(
            current_tokens * visible_tokens
            for current_tokens, visible_tokens in zip(current, visible, strict=True)
        )
        demand = ResourceDemand(
            current_tokens=sum(current),
            # Prefix preparation completes before iterative leaf admission.
            physical_rows=len(rows),
            private_kv_pages=private_pages,
            attention_work=attention_work,
            latent_bytes=latent_bytes,
            workspace_bytes=latent_bytes * 2,
            estimator="cosmos3.gen.exact",
        )
        return LeafInvocationPlan(
            tuple(rows),
            tuple(forward_rows),
            demand,
            FrozenParams(
                {
                    "mode": str(params.get("mode", "text_to_video")),
                    "video_count": video_count,
                    "action_count": action_count,
                    "prefix_len": prefix_len,
                    "negative_len": negative_len,
                }
            ),
        )

    def final_value(self, request, graph_values, state):
        del request
        latent = state.artifact("latent.final").value
        mode = str(graph_values["diffusion_params"].get("mode", "text_to_video"))
        if mode in {"policy", "inverse_dynamics"}:
            return latent["action"][0].contiguous()
        video = latent["video"]
        return video[0].permute(1, 2, 3, 0).reshape(-1, 48).contiguous()

    @staticmethod
    def _model_extras(latent, timestep, positions, domain):
        video = latent["video"]
        action = latent["action"]
        video_tokens, _, _ = _patchify(video)
        rows = [video_tokens[0]]
        kinds = [torch.ones(video_tokens.shape[1], device=video.device, dtype=torch.int32)]
        noisy_video, _, _ = _patchify(
            latent["video_mask"].expand(-1, 48, -1, video.shape[-2], video.shape[-1])
        )
        noisy = [noisy_video[0, :, :1]]
        if action is not None:
            padded = torch.zeros(action.shape[1], 192, device=video.device, dtype=video.dtype)
            padded[:, :64] = action[0]
            rows.append(padded)
            kinds.append(torch.full((action.shape[1],), 2, device=video.device, dtype=torch.int32))
            noisy.append(latent["action_mask"][0].to(video.dtype))
        values = torch.cat(rows)
        return {
            COSMOS_ROUTE_MASK_KEY: torch.ones(values.shape[0], device=video.device, dtype=torch.bool),
            COSMOS_MEDIA_KIND_KEY: torch.cat(kinds),
            COSMOS_MEDIA_VALUES_KEY: values,
            COSMOS_TIMESTEPS_KEY: torch.full(
                (values.shape[0],), float(timestep), device=video.device, dtype=torch.float32
            ),
            COSMOS_DOMAIN_IDS_KEY: torch.full(
                (values.shape[0],), int(domain), device=video.device, dtype=torch.long
            ),
            COSMOS_FORWARD_POSITIONS_KEY: positions.transpose(0, 1).contiguous(),
            COSMOS_NOISY_MASK_KEY: torch.cat(noisy),
            "custom_mask_required": True,
        }

    @resource_program
    def _prepare_negative_prefix(self, request, graph_values, slot_plan):
        if len(request.branches) != 2:
            return
        runtime = self.runtime
        hidden_size = int(runtime.model_config["hidden_size"])
        negative = torch.as_tensor(_integer_tuple(graph_values["negative_input_ids"]),
                                   device=runtime.device, dtype=torch.int32)
        negative_len = int(negative.numel())
        uncond_prefix_slots = slot_plan.row_prefix_slot_ids[1]
        @resource_program
        def prefill_negative(miss, *, native_kv_capabilities=None, native_tensor_context=None,
                             native_kv_slot_bindings=None, prepared_workspace=None, native_kv_retained=False):
            (yield required_async_call(runtime, "forward",
                input_ids=negative[miss.token_start : miss.token_stop],
                seq_lens=[negative_len],
                extend_prefix_lens=[miss.token_start],
                extend_seq_lens=[miss.token_count],
                slot_ids=miss.slot_ids,
                req_pool_indices=[0],
                # Prefix materialization only needs K/V.  The Cosmos
                # backbone exposes the final hidden row flattened
                # through the external-forward output channel.
                output_shape=[hidden_size, 1],
                output_dtype=torch.bfloat16,
                prefix_slot_ids=(
                    None
                    if miss.token_start == 0
                    else uncond_prefix_slots[: miss.token_start]
                ),
                rid=f"{request.request_generation.digest}:prefix-preparation",
                native_kv_capabilities=native_kv_capabilities,
                native_kv_slot_bindings=native_kv_slot_bindings,
                native_tensor_context=native_tensor_context,
                prepared_workspace=prepared_workspace,
                native_kv_retained=native_kv_retained,
            ))

        yield adapter_call(self.kv_planner, "ensure_prefix_materialized",
                                  slot_plan, "uncond", prefill_negative)

    _prepare_negative_prefix_async = _prepare_negative_prefix.asynchronous

    @resource_program
    def batch_forward(self, runtime, batch: BatchedBackboneForwardPlan):
        prepared = []
        for plan in batch.plans:
            inputs = {item.spec.name: item.value for item in plan.rows[0].inputs}
            graph_values = inputs["condition.ready"]
            latent = inputs["latent.loop"]
            params = graph_values["diffusion_params"]
            prefix_len = int(graph_values["prefix_len"])
            video_count, action_count, positions = self._layout(
                latent, params, prefix_len, runtime.device
            )
            gen_count = video_count + action_count
            output_size = video_count * 192 + action_count * 64
            step_index = int(plan.rows[0].metadata["step_index"])
            scheduler = inputs["timestep.schedule"]
            timestep = scheduler.timesteps[step_index]
            domain_value = graph_values.get("action_domain_id", 0)
            domain = int(torch.as_tensor(domain_value).reshape(-1)[0])
            slot_plan = self._slot_plans[plan.request_generation.digest]
            cond_slots = slot_plan.slot_ids[:gen_count]
            rows = [
                {
                    "prefix_len": prefix_len,
                    "slots": cond_slots,
                    "prefix_slots": slot_plan.row_prefix_slot_ids[0],
                    "extras": self._model_extras(
                        latent, timestep, positions, domain
                    ),
                    "output_size": output_size,
                }
            ]
            if len(plan.rows) == 2:
                negative = torch.as_tensor(
                    _integer_tuple(graph_values["negative_input_ids"]),
                    device=runtime.device,
                    dtype=torch.int32,
                )
                negative_len = int(negative.numel())
                uncond_slots = slot_plan.slot_ids[gen_count:]
                uncond_prefix_slots = slot_plan.row_prefix_slot_ids[1]

                _, _, negative_positions = self._layout(
                    latent, params, negative_len, runtime.device
                )
                rows.append(
                    {
                        "prefix_len": negative_len,
                        "slots": uncond_slots,
                        "prefix_slots": uncond_prefix_slots,
                        "extras": self._model_extras(
                            latent, timestep, negative_positions, domain
                        ),
                        "output_size": output_size,
                    }
                )
            prepared.append(
                {
                    "plan": plan,
                    "slot_plan": slot_plan,
                    "latent": latent,
                    "step_index": step_index,
                    "schedule": scheduler,
                    "gen_count": gen_count,
                    "rows": rows,
                }
            )

        physical_rows = [
            (item, row)
            for item in prepared
            for row in item["rows"]
        ]
        token_extra_keys = (
            COSMOS_ROUTE_MASK_KEY,
            COSMOS_MEDIA_KIND_KEY,
            COSMOS_MEDIA_VALUES_KEY,
            COSMOS_TIMESTEPS_KEY,
            COSMOS_DOMAIN_IDS_KEY,
            COSMOS_FORWARD_POSITIONS_KEY,
            COSMOS_NOISY_MASK_KEY,
        )
        packed_extras = {
            key: torch.cat(
                tuple(row["extras"][key] for _item, row in physical_rows),
                dim=0,
            )
            for key in token_extra_keys
        }
        packed_extras[COSMOS_OUTPUT_ROW_IDS_KEY] = torch.cat(
            tuple(
                torch.full(
                    (int(item["gen_count"]),),
                    row_index,
                    device=runtime.device,
                    dtype=torch.long,
                )
                for row_index, (item, _row) in enumerate(physical_rows)
            )
        )
        packed_extras["custom_mask_required"] = True
        packed_extras.update(build_batched_cache_dit_metadata(runtime, (
            dict(state_key=f"{item['plan'].request_generation.digest}:cfg",
                 step_index=int(item["step_index"]),
                 token_count=int(item["gen_count"]) * len(item["rows"]),
                 release_after_forward=int(item["step_index"]) + 1 >= len(item["schedule"].timesteps))
            for item in prepared
        )))
        prefix_parts = tuple(
            row["prefix_slots"]
            for _item, row in physical_rows
            if row["prefix_slots"] is not None
        )
        extend_lens = [int(item["gen_count"]) for item, _row in physical_rows]
        prefix_lens = [int(row["prefix_len"]) for _item, row in physical_rows]
        flat = (yield adapter_call(self.kv_planner, "forward",
            [item["slot_plan"] for item in prepared], runtime.forward_async,
            input_ids=torch.zeros(
                sum(extend_lens), device=runtime.device, dtype=torch.int32
            ),
            seq_lens=[
                prefix + extend
                for prefix, extend in zip(prefix_lens, extend_lens, strict=True)
            ],
            extend_prefix_lens=prefix_lens,
            extend_seq_lens=extend_lens,
            slot_ids=torch.cat(
                tuple(row["slots"] for _item, row in physical_rows)
            ),
            req_pool_indices=list(range(len(physical_rows))),
            output_shape=[
                sum(int(row["output_size"]) for _item, row in physical_rows),
                1,
            ],
            output_dtype=torch.bfloat16,
            extras=packed_extras,
            prefix_slot_ids=(torch.cat(prefix_parts) if prefix_parts else None),
            rid=batch.batch_id,
        )).reshape(-1)
        results = {}
        offset = 0
        for item in prepared:
            outputs = []
            for row in item["rows"]:
                count = int(row["output_size"])
                outputs.append(
                    ArtifactValue(
                        item["plan"].operation.outputs[0],
                        flat[offset : offset + count],
                    )
                )
                offset += count
            results[item["plan"].plan_id] = tuple((value,) for value in outputs)
        if offset != int(flat.numel()):
            raise ValueError("Cosmos3 packed output split did not consume every value")
        return results

    batch_forward_async = batch_forward.asynchronous


class Cosmos3DiffusionBackend(DiffusionV2RoleBase):
    """V2-owned Cosmos3 UniPC request, batching, cache and abort lifecycle."""

    graph_output_layout = ("cosmos3.diffusion.", False, ACCELERATOR_REPLICAS_DEVICE)

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        self._bundle = None
        backend = dict((config or {}).get("backend_params", {}) or {})
        self.model_path = str(backend.get("model_path") or "")
        if not self.model_path:
            raise ValueError("Cosmos3 diffusion backend requires model_path")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _build_diffusion_orchestrator(self, config):
        params = dict(config.get("llm_backbone_params") or {})
        max_running = int(params.get("max_running_requests", 2) or 2)
        max_inflight = int(config.get("max_inflight_requests", max_running) or max_running)
        self._bundle = build_paged_sglang_runtime(
            spec=MIGRATION_SPEC,
            backend_params=params,
            memory_manager=self.memory_manager,
            numerics_factory=lambda runtime, planner: _Cosmos3Numerics(
                runtime, planner, Path(self.model_path).parent
            ),
            weight_identity=f"cosmos3:{_MANIFEST_DIGEST}",
            model_path=self.model_path,
            max_running_requests=max_running,
            max_inflight_requests=max_inflight,
            max_total_tokens=int(params.get("max_total_tokens", 32_768) or 32_768),
            # A cold CFG request has cond query + negative prefill + uncond
            # query. Warm requests consume only the two denoise rows.
            max_model_batch_rows=max_running * 3,
            # Cache-DiT owns request-local mutable feature state. Keep logical
            # requests concurrent in the scheduler, but issue one request per
            # physical model forward so every request receives cache metadata.
            max_request_batch_size=1,
        )
        return self._bundle.orchestrator

    @resource_program
    def _project_diffusion_request(self, meta, values):
        graph_values = project_cosmos3_request_extras(values)
        graph_values["prefix_len"] = int(_one(values.get("prefix_len", 0)))
        graph_values["prefix_hash_ids"] = _integer_tuple(values["prefix_hash_ids"])
        generation = self._new_diffusion_generation(self._meta_key(meta))
        params = graph_values["diffusion_params"]
        do_cfg = float(params.get("guidance_scale", 1.0)) > 1.0
        prefix_ref = build_external_prefix_ref(
            model_namespace="cosmos3",
            generation=generation,
            prefix_length=graph_values["prefix_len"],
            prefix_hashes=graph_values["prefix_hash_ids"],
            model_revision=_MANIFEST_DIGEST,
            page_size=self._bundle.adapter.numerics.kv_planner.page_size,
            layout_key="und-kv-layout",
            content_key="prefix-content",
            topology_key="source-topology",
        )
        branches = [
            BranchInput("cond", prefix_mode=PrefixMode.EXTERNAL_KV, prefix_ref=prefix_ref)
        ]
        if do_cfg:
            branches.append(BranchInput("uncond"))
        mode = str(params.get("mode", "text_to_video"))
        is_action = mode in {"policy", "inverse_dynamics"}
        if is_action:
            chunk = int(
                params.get("action_chunk_size")
                or max(1, int(params.get("num_frames", 2)) - 1)
            )
            shape = (chunk, 64)
            output_id = "normalized_actions"
            modality = OutputModality.ACTION
        else:
            frames = (int(params.get("num_frames", 121)) - 1) // 4 + 1
            height = int(params.get("height", 480)) // 16
            width = int(params.get("width", 832)) // 16
            shape = (frames * height * width, 48)
            output_id = "generated_latents"
            modality = OutputModality.VIDEO
        request = DiffusionRequest(
            generation,
            MIGRATION_SPEC.model_id,
            "1",
            mode,
            _MANIFEST_DIGEST,
            mode,
            tuple(branches),
            DiffusionSamplingParams(
                "flow_unipc",
                int(params.get("num_inference_steps", 35)),
                int(params.get("seed", 0)),
                guidance_mode=(
                    GuidanceMode.CLASSICAL if do_cfg else GuidanceMode.NONE
                ),
                guidance_scale=float(params.get("guidance_scale", 1.0)),
            ),
            OutputSpec((OutputProductSpec(output_id, modality, shape, dtype="bfloat16"),)),
            stream=StreamPolicy(),
        )
        self._bundle.adapter.register_graph_values(generation, graph_values)
        return request

        yield from ()

    _project_diffusion_request_async = _project_diffusion_request.asynchronous

    @resource_program
    def _project_diffusion_frame(self, meta, frame: OutputFrame):
        _handle, tensor = resolve_single_final_tensor(
            self._bundle.tensor_store, frame
        )
        shared, _shape = yield from publish_graph_tensor.steps(
            output_name=f'cosmos3.diffusion.{frame.output_id}',
            tensor=tensor,
            prepared_output=self.prepared_graph_outputs(frame.request_generation)[frame.output_id],
            flatten_last_dim=False,
        )
        graph_values = self._bundle.adapter.graph_values(frame.request_generation)
        params = graph_values["diffusion_params"]
        context = json.dumps(
            build_cosmos3_decode_context(params, graph_values.get("decode_context")),
            separators=(",", ":"),
        )
        common = {
            "generation_metadata": json.dumps(
                {"runtime": "diffusion_v2", "solver": "flow_unipc"},
                separators=(",", ":"),
            )
        }
        if frame.output_id == "normalized_actions":
            values = {
                "normalized_actions": shared,
                "action_context": context,
                **common,
            }
        else:
            values = {
                "generated_latents": shared,
                "video_decode_context": context,
                **common,
            }
        return values


    _project_diffusion_frame_async = _project_diffusion_frame.asynchronous


__all__ = ["Cosmos3DiffusionBackend"]
