# SPDX-License-Identifier: Apache-2.0
"""Lance multimodal flow matching on Diffusion V2."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import adapter_call, required_async_call

from omni_flow.data_flow.client.protocol.sequence import sequence_io

import json
import logging
import math
import os
from collections.abc import Mapping
from typing import Any


import torch

os.environ.setdefault("SGLANG_EXTERNAL_MODEL_PACKAGE", "omni_flow.examples.lance_pipeline.role_impl.modeling")

from omni_flow.compute_flow.diffusion.backends.sglang import PagedKVBranch
from omni_flow.compute_flow.diffusion.backends.torch.cache_dit import (
    build_batched_cache_dit_metadata,
)
from omni_flow.compute_flow.diffusion.backbone.protocol import BackboneForwardResult, BatchedBackboneForwardPlan, ForwardRowPlan
from omni_flow.compute_flow.diffusion.contracts import (
    BranchInput, DiffusionRequest, DiffusionSamplingParams, GuidanceMode,
    OutputModality, OutputProductSpec, OutputSpec, PrefixMode,
    StreamPolicy,
)
from omni_flow.compute_flow.diffusion.identity import BatchRowKey, FrozenParams, stable_digest
from omni_flow.compute_flow.diffusion.program.interpreter import OperationResult
from omni_flow.compute_flow.diffusion.runtime.admission import ResourceDemand
from omni_flow.compute_flow.diffusion.runtime.batch import BatchRowSpec
from omni_flow.compute_flow.diffusion.runtime.graph_output import (
    publish_single_latent_frame_steps,
)
from omni_flow.compute_flow.diffusion.runtime.migration_adapter import PagedSglangModelNumericsBase
from omni_flow.compute_flow.diffusion.runtime.migration_runtime import (
    build_external_prefix_ref,
    build_paged_sglang_runtime,
)
from omni_flow.compute_flow.diffusion.runtime.request_utils import (
    as_int_tuple,
    as_json_mapping,
    coalesce_tensor,
    unwrap_single,
)
from omni_flow.compute_flow.diffusion.runtime.orchestrator import LeafInvocationPlan
from omni_flow.compute_flow.diffusion.runtime.output import OutputFrame
from omni_flow.compute_flow.diffusion.runtime.role import DiffusionV2RoleBase
from omni_flow.compute_flow.diffusion.runtime.state import ArtifactValue
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY, SEQUENCE_INPUT_IDS_KEY
from omni_flow.data_flow.client.types import ACCELERATOR_REPLICAS_DEVICE

from .backend_common import LANCE_JOINED_POSITIONS_KEY, LANCE_MODALITY_CODES_KEY, _build_lance_mrope_positions, _source_vae_mrope_positions
from .diffusion_v2_adapter import MIGRATION_SPEC, build_lance_schedule, lance_cfg_reduce, project_lance_history, project_lance_request_extras
from .modeling.lance import lance_cfg_keep_mask


_MANIFEST_DIGEST = stable_digest("lance/diffusion-v2", "1")
logger = logging.getLogger(__name__)


_one = unwrap_single


def _mapping(value: Any) -> dict[str, Any]:
    return as_json_mapping(value, field_name="Lance diffusion_params")


def _token_row(value: Any) -> tuple[int, ...]:
    rows = as_int_tuple(unwrap_single(value), field_name="Lance dynamic_input_ids")
    if not rows:
        raise ValueError("Lance dynamic_input_ids is missing")
    return rows


def _coalesce(value: Any, name: str) -> torch.Tensor:
    if isinstance(value, (list, tuple)) and not value:
        return torch.empty(0)
    try:
        return coalesce_tensor(list(value) if isinstance(value, tuple) else value, name=name)
    except ValueError as error:
        raise TypeError(f"Lance history field {name!r} is not tensor-backed") from error


def _first_tensor(value: Any):
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        return next((item for item in value if isinstance(item, torch.Tensor)), None)
    return None


def _align_edit_target_to_source(params, query, source_shapes):
    """Match Lance edit output geometry to the preprocessed reference.

    Upstream ``tiv2v_sample`` replaces the requested target T/H/W with the
    source VAE tensor's T/H/W.  The split-role pipeline cannot do that until
    the VAE role has run, so apply the equivalent latent-grid rewrite at the
    diffusion boundary and rebuild the placeholder-only target query.
    """

    normalized = dict(params)
    task = str(normalized.get("task") or "")
    if task not in {"image_edit", "video_edit"}:
        return normalized, query
    shapes = _first_tensor(source_shapes)
    if shapes is None or not shapes.numel():
        raise ValueError(f"Lance {task} is missing its source latent shape")
    rows = shapes.reshape(-1, 3)
    if int(rows.shape[0]) != 1:
        raise ValueError(
            f"Lance {task} requires exactly one source latent shape, "
            f"got {int(rows.shape[0])}"
        )
    token_frames, token_height, token_width = (
        int(value) for value in rows[0].detach().cpu().tolist()
    )
    if min(token_frames, token_height, token_width) <= 0:
        raise ValueError("Lance edit source latent shape must be positive")
    normalized.update({
        "token_frames": token_frames,
        "token_height": token_height,
        "token_width": token_width,
        "num_frames": (token_frames - 1) * 4 + 1,
        "height": token_height * 16,
        "width": token_width * 16,
    })

    query_values = tuple(
        int(value) for value in torch.as_tensor(query).reshape(-1).tolist()
    )
    target_tokens = token_frames * token_height * token_width
    expected = target_tokens + 2
    if len(query_values) != expected:
        if len(query_values) < 3:
            raise ValueError("Lance edit target query is missing boundary tokens")
        query_values = (
            query_values[:1]
            + query_values[1:2] * target_tokens
            + query_values[-1:]
        )
    return normalized, query_values


class _LanceNumerics(PagedSglangModelNumericsBase):
    model_id = MIGRATION_SPEC.model_id

    def __init__(self, runtime, kv_planner) -> None:
        super().__init__(runtime, kv_planner)
        self._layouts: dict[str, dict[str, Any]] = {}

    def _release_generation_state(self, generation) -> None:
        super()._release_generation_state(generation)
        self._layouts.pop(generation.digest, None)
        self._logged_batch_shapes: set[tuple[int, int, tuple[int, ...]]] = set()

    @staticmethod
    def _latent_positions(frames, height, width, max_size, device):
        return (torch.arange(frames, device=device)[:, None, None] * max_size**2 + torch.arange(height, device=device)[None, :, None] * max_size + torch.arange(width, device=device)[None, None, :]).reshape(-1)

    @staticmethod
    def _dynamic_mrope_positions(prefix_len, frames, height, width, device):
        start, temporal_scale = int(prefix_len), 2
        tt, hh, ww = torch.meshgrid(torch.arange(frames, device=device), torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
        body = torch.stack((start + 1 + tt.reshape(-1) * temporal_scale, start + 1 + hh.reshape(-1), start + 1 + ww.reshape(-1)), dim=-1).long()
        end = start + max((frames - 1) * temporal_scale, height - 1, width - 1) + 2
        return torch.cat((torch.full((1, 3), start, dtype=torch.long, device=device), body, torch.full((1, 3), end, dtype=torch.long, device=device)))

    @staticmethod
    def _filtered_visual_blocks(metadata, keep):
        namespace = (metadata or {}).get("lance") or {}
        prefix = torch.cat((torch.zeros(1, dtype=torch.long, device=keep.device), keep.long().cumsum(0)))
        result = []
        for block in namespace.get("blocks") or []:
            start, end = int(block["start"]), int(block["end"])
            if start < 0 or end > keep.numel() or start >= end:
                continue
            selected = int(keep[start:end].sum().item())
            if selected not in (0, end - start):
                raise ValueError("Lance CFG filtering split a full block")
            if selected:
                item = dict(block)
                for name in ("start", "end", "inner_start", "inner_end"):
                    item[name] = int(prefix[int(block[name])])
                result.append(item)
        return result

    @staticmethod
    def _full_block_ids(count, blocks, device):
        result = torch.full((count,), -1, dtype=torch.long, device=device)
        for block in blocks:
            start, end = int(block["start"]), int(block["end"])
            result[start:end] = (start << 32) | end
        return result

    def validate_request(self, request, values):
        if request.model_manifest_digest != _MANIFEST_DIGEST:
            raise ValueError("Lance manifest identity mismatch")
        expected = tuple(values["branch_names"])
        if tuple(branch.branch_id for branch in request.branches) != expected:
            raise ValueError("Lance CFG branch identity/order mismatch")
        if int(values["prefix_len"]) != len(values["prefix_hash_ids"]):
            raise ValueError("Lance cond prefix hash chain is incomplete")

    def request_parameters(self, request, values):
        del values
        return FrozenParams({"request": {"num_steps": request.sampling.num_steps}})

    def _prepare_latent(self, request, values):
        device = self.runtime.device
        frames, height, width = values["token_frames"], values["token_height"], values["token_width"]
        channels = 48
        # Zero is a valid public sampling seed.  Reserve negative values for
        # callers that intentionally request nondeterministic latent noise.
        generator = (
            torch.Generator(device=device).manual_seed(request.sampling.seed)
            if request.sampling.seed >= 0
            else None
        )
        source = _first_tensor(values.get("init_latents"))
        # Match upstream ``tiv2v_sample``: the source VAE tokens are already
        # present in ``curr_padded_latent`` and do not consume random draws.
        # Only the target block is initialized from the public sampling seed.
        noise = torch.randn(
            (1, frames, height, width, channels),
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        )
        update_mask = torch.ones((frames, height, width), device=device, dtype=torch.bool)
        if source is not None:
            source = source.to(device=device, dtype=noise.dtype)
            if source.ndim == 4:
                source = source.unsqueeze(0)
            if values["task"] == "i2v":
                if tuple(source.shape) != tuple(noise.shape) or frames < 2:
                    raise ValueError("Lance i2v source latent shape is invalid")
                noise[:, :1], update_mask[:1] = source[:, :1], False
            elif tuple(source.shape) == tuple(noise.shape):
                strength = min(1.0, max(0.0, float(values["denoising_strength"])))
                noise = (1 - strength) * source + strength * noise
        return noise, update_mask

    def _prepare_layout(self, request, values, latent):
        device = self.runtime.device
        ids = values["joined_input_ids"].to(device=device, dtype=torch.int32).reshape(-1)
        embeddings = values["joined_emb"].to(device=device, dtype=torch.bfloat16).reshape(ids.numel(), -1)
        modalities = values["joined_modality_codes"].to(device=device, dtype=torch.int32).reshape(-1)
        positions = values["joined_positions"].to(device=device, dtype=torch.long).reshape(-1, 3)
        fill_mask = values["joined_modality_mask"].to(device=device, dtype=torch.bool).reshape(-1)
        metadata = values["history_extra_metadata"]
        prefix_rows = []
        for name in values["branch_names"][1:]:
            keep = lance_cfg_keep_mask(modalities, name)
            if not bool(keep.any()):
                raise ValueError(f"Lance CFG branch {name!r} has empty prefix")
            branch_codes = modalities[keep].contiguous()
            blocks = self._filtered_visual_blocks(metadata, keep)
            branch_positions = _build_lance_mrope_positions(int(branch_codes.numel()), branch_codes, blocks, device=device) if name == "text_uncond" else positions[keep].contiguous()
            prefix_rows.append({
                "ids": ids[keep].contiguous(), "embeds": embeddings[keep].contiguous(),
                "fill": fill_mask[keep].contiguous(), "modalities": branch_codes,
                "positions": branch_positions,
                "blocks": self._full_block_ids(int(branch_codes.numel()), blocks, device),
                "source_positions": branch_positions[branch_codes.eq(2)].contiguous(),
            })
        layout = {
            "prefix_rows": tuple(prefix_rows), "update_mask": values["update_mask"],
            "cond_source_positions": _source_vae_mrope_positions(modalities, positions, len(values["query_row"]), device=device),
        }
        self._layouts[request.request_generation.digest] = layout
        return layout

    def _forward_workspace_bounds(self, values, layout, latent, plan):
        # Input/output layout declarations only. Allocation, grants, fences and
        # cleanup belong to the shared runtime and native resource owner.
        from omni_flow.data_flow.client.forward.workspace import dense_layout_capacity
        branches=len(values["branch_names"])
        query=len(values["query_row"])*branches
        channels=int(latent.shape[-1])
        slot_dtype=plan.slot_ids.dtype
        prefix_count=int(values["prefix_len"])+sum(int(row["ids"].numel()) for row in layout["prefix_rows"])
        denoise=[((query,),torch.int32),((query,),slot_dtype),
            ((query,),torch.int32),((query,channels),latent.dtype),
            ((query,),torch.float32),((query,),torch.int64),
            ((query,3),torch.int64),((query,),torch.int64),
            ((query,),torch.int64),((prefix_count,),slot_dtype)]
        inputs=[dense_layout_capacity(denoise)]
        outputs=[dense_layout_capacity([((branches*latent[0].numel(),1),torch.bfloat16)])]
        rows=layout["prefix_rows"]
        if rows:
            count=sum(int(row["ids"].numel()) for row in rows)
            prefix=[((count,),rows[0]["ids"].dtype),((count,),slot_dtype),
                ((count,),torch.int32),((count,3),rows[0]["positions"].dtype),
                ((count,),rows[0]["blocks"].dtype),((count,),torch.int64),
                ((count,),rows[0]["fill"].dtype),
                ((count,int(self.runtime.model_config["hidden_size"])),rows[0]["embeds"].dtype)]
            inputs.append(dense_layout_capacity(prefix))
            outputs.append(dense_layout_capacity([((count,int(self.runtime.model_config["hidden_size"])),torch.bfloat16)]))
        return max(inputs),max(outputs)

    @staticmethod
    def _forward_workspace_layouts(values, layout):
        query_len = len(values["query_row"])
        private_prefix_lens = [int(row["ids"].numel()) for row in layout["prefix_rows"]]
        prefix_lens = [int(values["prefix_len"]), *private_prefix_lens]

        def declare(prefix, extend):
            return dict(forward_mode="extend", batch_size=len(extend),
                seq_lens=[p + e for p, e in zip(prefix, extend, strict=True)],
                extend_seq_lens=extend, extend_prefix_lens=prefix,
                req_pool_indices=list(range(len(extend))), capture_hidden_mode="all")

        result = [declare(prefix_lens, [query_len] * len(prefix_lens))]
        if private_prefix_lens:
            result.append(declare([0] * len(private_prefix_lens), private_prefix_lens))
        return result

    @resource_program
    def execute_local(self, request, values, state, context):
        kind = context.operation.kind
        if kind.endswith("normalize_condition"):
            value = dict(values)
        elif kind.endswith("prepare_schedule"):
            value = build_lance_schedule(request.sampling.num_steps, shift=float(values["timestep_shift"]))
            state.solver_state["schedule"] = value
        elif kind.endswith("prepare_latent"):
            value, update_mask = self._prepare_latent(request, values)
            values["update_mask"] = update_mask
            layout = self._prepare_layout(request, values, value)
            query_len = len(values["query_row"])
            prefix_rows = layout["prefix_rows"]
            self._slot_plans[request.request_generation.digest] = (yield adapter_call(self.kv_planner, "allocate",
                request.request_generation, session_id=request.request_key.session_id,
                branches=(PagedKVBranch("cond", query_len, tuple(values["prefix_hash_ids"])),) + tuple(
                    PagedKVBranch(name, int(row["ids"].numel()) + query_len)
                    for name, row in zip(values["branch_names"][1:], prefix_rows)
                ),
            ))
            slot_plan=self._slot_plans[request.request_generation.digest]
            input_bytes,output_bytes=self._forward_workspace_bounds(values,layout,value,slot_plan)
            yield adapter_call(self.kv_planner,"prepare_workspace",request.request_generation,
                self.runtime,input_bytes,output_bytes,slot_plan,
                forward_layouts=self._forward_workspace_layouts(values,layout))
        elif kind.endswith("guidance_combine"):
            predictions = {name: tensor for name, tensor in zip(values["branch_names"], context.inputs[0].value)}
            timestep = state.solver_state["schedule"].steps[context.iteration_index].sigma
            value = lance_cfg_reduce(
                predictions, timestep=float(timestep), cfg_text_scale=float(values["cfg_text_scale"]),
                cfg_vit_scale=float(values["cfg_vit_scale"]), cfg_interval=values["cfg_interval"],
                cfg_renorm_type=str(values["cfg_renorm_type"]), cfg_renorm_min=float(values["cfg_renorm_min"]),
            )
        elif kind.endswith("solver_step"):
            latent = context.input("latent.loop").value.clone()
            guided = context.input("noise.guided").value
            delta = float(state.solver_state["schedule"].steps[context.iteration_index].delta_sigma)
            mask = self._layouts[request.request_generation.digest]["update_mask"].reshape(-1)
            flat, prediction = latent.reshape(1, -1, 48), guided.reshape(-1, 48)
            updated = (
                flat[:, mask].float()
                + prediction[mask].float().unsqueeze(0) * delta
            )
            flat[:, mask] = updated.to(dtype=flat.dtype)
            value = flat.reshape_as(latent).to(latent.dtype)
        else:
            raise ValueError(f"unsupported Lance V2 operation: {kind}")
        return OperationResult((ArtifactValue(context.operation.outputs[0], value),), context.operation.effects)


    execute_local_async = execute_local.asynchronous

    def plan_leaf(self, request, values, state, invocation):
        del state
        step = invocation.context.iteration_index
        query_len = len(values["query_row"])
        layout = self._layouts[request.request_generation.digest]
        derived_lens = tuple(int(row["ids"].numel()) for row in layout["prefix_rows"])
        prefix_lens = (int(values["prefix_len"]),) + derived_lens
        current = (query_len,) + tuple(query_len + length if step == 0 else query_len for length in derived_lens)
        visible = tuple(length + query_len for length in prefix_lens)
        slot_plan = self._slot_plans[request.request_generation.digest]
        rows, forward_rows = [], []
        for index, branch in enumerate(request.branches):
            key = BatchRowKey(request.request_generation, request.output.primary_product_id, branch.branch_id)
            rows.append(BatchRowSpec(key, current[index], visible[index]))
            forward_rows.append(ForwardRowPlan(key, invocation.context.inputs, slot_plan.row_views[index], FrozenParams({"step_index": step})))
        latent = invocation.context.input("latent.loop").value
        latent_bytes = int(latent.numel() * latent.element_size())
        return LeafInvocationPlan(
            tuple(rows), tuple(forward_rows),
            ResourceDemand(
                current_tokens=sum(current), physical_rows=len(rows),
                shared_page_ids=tuple(view.view_id for view in slot_plan.row_views[0] if view.ranges[0].access.value == "read_only"),
                private_kv_pages=sum(math.ceil(item / self.kv_planner.page_size) for item in current),
                attention_work=sum(a * b for a, b in zip(current, visible)), latent_bytes=latent_bytes,
                workspace_bytes=latent_bytes * (3 + len(rows)), output_bytes=latent_bytes * len(rows), estimator="lance.mot.exact",
            ),
            # Variable prefix/query lengths are represented by SGLang's packed
            # seq_lens/position arrays and must not serialize distinct prompts.
            # Timesteps are token-aligned model extras, so late arrivals may
            # join an in-flight cohort without changing another row's solver
            # state. Request/branch slots and noise block ids stay disjoint.
            FrozenParams({
                "packing": "lance-variable-sequence-v1",
                "channels": int(latent.shape[-1]),
            }),
        )

    @resource_program
    def _prefill_uncond_batch(self, runtime, batch, prepared):
        """Materialize every first-step CFG prefix in one physical forward."""

        lengths, slots, ids, modalities = [], [], [], []
        positions, blocks, fills, embeds = [], [], [], []
        for plan, values, layout, slot_plan, step in prepared:
            del plan
            if step != 0:
                continue
            rows = layout["prefix_rows"]
            row_lengths = [int(row["ids"].numel()) for row in rows]
            query_len = len(values["query_row"])
            private = [query_len] + [length + query_len for length in row_lengths]
            offsets = [0]
            for length in private:
                offsets.append(offsets[-1] + length)
            lengths.extend(row_lengths)
            slots.extend(
                slot_plan.slot_ids[
                    offsets[index + 1] : offsets[index + 1] + length
                ]
                for index, length in enumerate(row_lengths)
            )
            ids.extend(row["ids"] for row in rows)
            modalities.extend(row["modalities"] for row in rows)
            positions.extend(row["positions"] for row in rows)
            blocks.extend(row["blocks"] for row in rows)
            fills.extend(row["fill"] for row in rows)
            embeds.extend(row["embeds"] for row in rows)
        if not lengths:
            return

        packed_ids = torch.cat(tuple(ids))
        packed_modalities = torch.cat(tuple(modalities))
        (yield adapter_call(self.kv_planner, "forward",
            [self._slot_plans[plan.request_generation.digest] for plan in batch.plans], runtime.forward_async,
            input_ids=packed_ids,
            seq_lens=lengths,
            extend_prefix_lens=[0] * len(lengths),
            extend_seq_lens=lengths,
            slot_ids=torch.cat(tuple(slots)),
            req_pool_indices=list(range(len(lengths))),
            output_shape=[sum(lengths), int(runtime.model_config["hidden_size"])],
            output_dtype=torch.bfloat16,
            capture_hidden_mode="all",
            extras={
                "lance_route_mask": (
                    packed_modalities.eq(2) & packed_ids.eq(151656)
                ).int(),
                "lance_forward_position_ids": torch.cat(tuple(positions)),
                "lance_attention_block_ids": torch.cat(tuple(blocks)),
                "lance_noise_block_ids": torch.full(
                    (sum(lengths),), -1, dtype=torch.long, device=runtime.device
                ),
                "lance_external_embed_mask": torch.cat(tuple(fills)),
                "custom_mask_required": True,
            },
            input_embeds=torch.cat(tuple(embeds)),
            rid=f"{batch.batch_id}:prefix",
        ))

    _prefill_uncond_batch_async = _prefill_uncond_batch.asynchronous

    @resource_program
    def batch_forward(self, runtime, batch: BatchedBackboneForwardPlan):
        prepared = []
        for plan in batch.plans:
            inputs = {item.spec.name: item.value for item in plan.rows[0].inputs}
            values, latent = inputs["condition.ready"], inputs["latent.loop"]
            step = int(plan.rows[0].metadata["step_index"])
            layout = self._layouts[plan.request_generation.digest]
            slot_plan = self._slot_plans[plan.request_generation.digest]
            prepared.append((plan, values, layout, slot_plan, step))

        (yield required_async_call(self, "_prefill_uncond_batch", runtime, batch, prepared))

        input_ids, seq_lens, extend_prefix_lens, extend_seq_lens = [], [], [], []
        query_slots, prefix_slots = [], []
        packed_latents, packed_timesteps = [], []
        route_masks, latent_positions = [], []
        forward_positions, attention_blocks, noise_blocks = [], [], []
        output_layouts = []
        physical_row = 0
        for plan, values, layout, slot_plan, step in prepared:
            inputs = {item.spec.name: item.value for item in plan.rows[0].inputs}
            latent = inputs["latent.loop"]
            branch_count = len(values["branch_names"])
            query = torch.as_tensor(values["query_row"], dtype=torch.int32, device=runtime.device)
            query_len = int(query.numel())
            prefix_lens = [int(values["prefix_len"])] + [int(row["ids"].numel()) for row in layout["prefix_rows"]]
            private = [query_len] + [length + query_len for length in prefix_lens[1:]]
            offsets = [0]
            for length in private:
                offsets.append(offsets[-1] + length)
            query_slots.append(torch.cat(tuple(slot_plan.slot_ids[offsets[i + 1] - query_len:offsets[i + 1]] for i in range(branch_count))))
            prefix_parts = [slot_plan.prefix_slot_ids]
            prefix_parts.extend(slot_plan.slot_ids[offsets[i]:offsets[i] + prefix_lens[i]] for i in range(1, branch_count))
            prefix_slots.append(torch.cat(tuple(item for item in prefix_parts if item is not None)))
            frames, height, width, channels = map(int, latent.shape[1:])
            latent_tokens = frames * height * width
            flat = latent.reshape(-1, channels)
            packed_latents.append(torch.cat(tuple(torch.cat((torch.zeros((1, channels), dtype=flat.dtype, device=runtime.device), flat, torch.zeros((1, channels), dtype=flat.dtype, device=runtime.device))) for _ in range(branch_count))))
            update = layout["update_mask"].reshape(-1)
            timestep = float(inputs["timestep.schedule"].steps[step].sigma)
            plan_timesteps = torch.zeros(branch_count * query_len, dtype=torch.float32, device=runtime.device)
            active_indices = torch.nonzero(update, as_tuple=False).flatten()
            for index in range(branch_count):
                plan_timesteps[index * query_len + 1 + active_indices] = timestep
            packed_timesteps.append(plan_timesteps)
            route_row = torch.cat((torch.zeros(1, dtype=torch.int32, device=runtime.device), torch.ones(latent_tokens, dtype=torch.int32, device=runtime.device), torch.zeros(1, dtype=torch.int32, device=runtime.device)))
            max_size = int(runtime.model_config.get("lance_max_latent_size", 64) or 64)
            latent_pos = self._latent_positions(frames, height, width, max_size, runtime.device)
            latent_position_row = torch.cat((torch.zeros(1, dtype=torch.long, device=runtime.device), latent_pos, torch.zeros(1, dtype=torch.long, device=runtime.device)))
            source_positions = [layout["cond_source_positions"]] + [row["source_positions"] for row in layout["prefix_rows"]]
            positions = []
            for index in range(branch_count):
                source = source_positions[index]
                positions.append(source.clone() if isinstance(source, torch.Tensor) and int(source.shape[0]) == query_len else self._dynamic_mrope_positions(prefix_lens[index], frames, height, width, runtime.device))
            block_row = torch.full((query_len,), query_len, dtype=torch.long, device=runtime.device)
            input_ids.append(query.repeat(branch_count))
            seq_lens.extend(prefix_lens[i] + query_len for i in range(branch_count))
            extend_prefix_lens.extend(prefix_lens)
            extend_seq_lens.extend([query_len] * branch_count)
            route_masks.append(route_row.repeat(branch_count))
            latent_positions.append(latent_position_row.repeat(branch_count))
            forward_positions.append(torch.cat(positions))
            attention_blocks.append(block_row.repeat(branch_count))
            noise_blocks.append(torch.cat(tuple(torch.full((query_len,), physical_row + index, dtype=torch.long, device=runtime.device) for index in range(branch_count))))
            output_layouts.append(
                (plan, branch_count, frames, height, width, channels, latent_tokens)
            )
            physical_row += branch_count

        batch_shape = (
            len(prepared),
            physical_row,
            tuple(int(length) for length in extend_seq_lens),
        )
        logged_shapes = getattr(self, "_logged_batch_shapes", set())
        if len(prepared) > 1 and batch_shape not in logged_shapes:
            logged_shapes.add(batch_shape)
            self._logged_batch_shapes = logged_shapes
            logger.info(
                "[LanceDiffusionV2.packed_batch] logical_requests=%d "
                "physical_cfg_rows=%d step_indices=%s query_lengths=%s",
                len(prepared),
                physical_row,
                [int(item[4]) for item in prepared],
                list(batch_shape[2]),
            )

        output_elements = sum(
            branches * tokens * channels
            for _plan, branches, _frames, _height, _width, channels, tokens
            in output_layouts
        )
        cache_requests = []
        for cache_plan, values, _layout, _slot_plan, cache_step in prepared:
            cache_inputs = {item.spec.name: item.value for item in cache_plan.rows[0].inputs}
            cache_requests.append(dict(
                state_key=f"{cache_plan.request_generation.digest}:cfg",
                step_index=int(cache_step),
                token_count=len(values["branch_names"]) * len(values["query_row"]),
                release_after_forward=cache_step + 1 >= len(cache_inputs["timestep.schedule"].steps),
            ))
        cache_metadata = build_batched_cache_dit_metadata(runtime, cache_requests)
        model_extras = {
            "lance_route_mask": torch.cat(tuple(route_masks)),
            "lance_latents": torch.cat(tuple(packed_latents)),
            "lance_timesteps": torch.cat(tuple(packed_timesteps)),
            "lance_latent_position_ids": torch.cat(tuple(latent_positions)),
            "lance_forward_position_ids": torch.cat(tuple(forward_positions)),
            "lance_attention_block_ids": torch.cat(tuple(attention_blocks)),
            "lance_noise_block_ids": torch.cat(tuple(noise_blocks)),
            "custom_mask_required": True,
        }
        model_extras.update(cache_metadata)
        packed_outputs = (yield adapter_call(self.kv_planner, "forward",
            [self._slot_plans[plan.request_generation.digest] for plan in batch.plans], runtime.forward_async,
            input_ids=torch.cat(tuple(input_ids)),
            seq_lens=seq_lens,
            extend_prefix_lens=extend_prefix_lens,
            extend_seq_lens=extend_seq_lens,
            slot_ids=torch.cat(tuple(query_slots)),
            req_pool_indices=list(range(physical_row)),
            output_shape=[output_elements, 1],
            output_dtype=torch.bfloat16,
            extras=model_extras,
            prefix_slot_ids=torch.cat(tuple(prefix_slots)),
            rid=batch.batch_id,
        )).reshape(-1)

        results, offset = {}, 0
        for plan, branch_count, frames, height, width, channels, latent_tokens in output_layouts:
            count = branch_count * latent_tokens * channels
            outputs = packed_outputs[offset : offset + count].reshape(
                branch_count, frames, height, width, channels
            )
            offset += count
            results[plan.plan_id] = tuple(
                (ArtifactValue(plan.operation.outputs[0], outputs[index]),)
                for index in range(branch_count)
            )
        if offset != int(packed_outputs.numel()):
            raise ValueError("Lance packed output split did not consume every value")
        return results

    batch_forward_async = batch_forward.asynchronous


class LanceDiffusionBackend(DiffusionV2RoleBase):
    """V2-owned Lance MoT scheduling, CFG prefixing and paged KV."""

    graph_output_layout = ("", True, ACCELERATOR_REPLICAS_DEVICE)

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        self._bundle = None
        backend = dict((config or {}).get("backend_params", {}) or {})
        self.model_path = str(backend.get("model_path") or "")
        self._model_class = str((config or {}).get("model_class") or "")
        if not self.model_path:
            raise ValueError("Lance diffusion backend requires model_path")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _build_diffusion_orchestrator(self, config):
        params = dict(config.get("llm_backbone_params") or {})
        max_running = int(params.get("max_running_requests", 4) or 4)
        self._bundle = build_paged_sglang_runtime(
            spec=MIGRATION_SPEC, backend_params=params, memory_manager=self.memory_manager,
            numerics_factory=_LanceNumerics,
            weight_identity=f"lance:{_MANIFEST_DIGEST}", model_path=self.model_path,
            model_class=self._model_class,
            max_running_requests=max_running, max_total_tokens=int(params.get("max_total_tokens", 131_072) or 131_072),
            max_model_batch_rows=max_running * 3,
            # Cache-DiT state is request-local. Preserve C4 admission while
            # dispatching singleton physical forwards so cache acceleration is
            # active for every generated-media request.
            max_request_batch_size=1,
        )
        return self._bundle.orchestrator

    @resource_program
    def _condition_inputs(self, generation, values, prefix_len):
        fields = {
            SEQUENCE_INPUT_IDS_KEY: "joined_input_ids",
            SEQUENCE_INPUT_EMBS_KEY: "joined_emb",
            SEQUENCE_INPUT_HASH_IDS_KEY: "joined_hash_ids",
            LANCE_MODALITY_CODES_KEY: "lance_modality_codes",
            LANCE_JOINED_POSITIONS_KEY: "lance_forward_position_ids",
        }
        return (yield required_async_call(self, "_materialize_diffusion_condition",
            generation, values, prefix_len, fields=fields,
            device=self._bundle.runtime.device))

    _condition_inputs_async = _condition_inputs.asynchronous

    @resource_program
    def _project_diffusion_request(self, meta, values):
        params = _mapping(values.get("diffusion_params"))
        query = _token_row(values["cond_input_ids"])
        params, query = _align_edit_target_to_source(
            params, query, values.get("edit_source_shapes")
        )
        prefix_len = int(_one(values.get("prefix_len", 0)) or 0)
        if prefix_len <= 0:
            raise ValueError("Lance requires the LLM-published condition prefix")
        generation = self._new_diffusion_generation(self._meta_key(meta))
        graph_values = dict(values)
        graph_values.update((yield required_async_call(self, "_condition_inputs", generation, values, prefix_len)))
        graph_values.update({"diffusion_params": params, "query_row": query, "prefix_len": prefix_len})
        project_lance_history(graph_values)
        extras = project_lance_request_extras(graph_values)
        graph_values.update(extras)
        graph_values.update({
            "joined_modality_codes": extras["lance_joined_modality_codes"],
            "joined_positions": extras["lance_joined_positions"],
            "joined_modality_mask": extras["lance_joined_modality_mask"],
            "branch_names": tuple(extras["lance_cfg_branch_names"]),
        })
        prefix_hashes = graph_values["prefix_hash_ids"]
        prefix_ref = build_external_prefix_ref(
            model_namespace="lance",
            generation=generation,
            prefix_length=prefix_len,
            prefix_hashes=prefix_hashes,
            model_revision=_MANIFEST_DIGEST,
            page_size=self._bundle.adapter.numerics.kv_planner.page_size,
            layout_key="mot-kv-layout",
        )
        branches = [BranchInput("cond", prefix_mode=PrefixMode.EXTERNAL_KV, dynamic_input_ids=query, prefix_ref=prefix_ref)]
        codes = graph_values["joined_modality_codes"].reshape(-1)
        ids = graph_values["joined_input_ids"].reshape(-1)
        for name in graph_values["branch_names"][1:]:
            prefix_ids = tuple(int(item) for item in ids[lance_cfg_keep_mask(codes, name)].detach().cpu().tolist())
            branches.append(BranchInput(name, prefix_mode=PrefixMode.RECOMPUTE_IDS, full_input_ids=prefix_ids + query, dynamic_input_ids=query))
        frames, height, width = int(graph_values["token_frames"]), int(graph_values["token_height"]), int(graph_values["token_width"])
        modality = OutputModality.VIDEO if frames > 1 else OutputModality.IMAGE
        request = DiffusionRequest(
            generation, MIGRATION_SPEC.model_id, "1", str(graph_values["task"] or ("video" if frames > 1 else "image")),
            _MANIFEST_DIGEST, "multimodal_generation", tuple(branches),
            DiffusionSamplingParams("flow_euler", int(params.get("num_inference_steps", 50)), int(params.get("seed", 0)), guidance_mode=GuidanceMode.CUSTOM, guidance_scale=float(graph_values["cfg_text_scale"])),
            OutputSpec((OutputProductSpec("latents", modality, (1, frames, height, width, 48), dtype="bfloat16"),)),
            stream=StreamPolicy(),
        )
        self._bundle.adapter.register_graph_values(generation, graph_values)
        return request


    _project_diffusion_request_async = _project_diffusion_request.asynchronous

    @resource_program
    def _project_diffusion_frame(self, meta, frame: OutputFrame):
        graph_values = self._bundle.adapter.graph_values(frame.request_generation)
        return (
            yield from publish_single_latent_frame_steps(
                tensor_store=self._bundle.tensor_store,
                meta=meta,
                frame=frame,
                prepared_outputs=self.prepared_graph_outputs(frame.request_generation),
                decode_metadata=graph_values["diffusion_params"],
            )
        )


    _project_diffusion_frame_async = _project_diffusion_frame.asynchronous


__all__ = ["LanceDiffusionBackend"]
