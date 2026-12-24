# SPDX-License-Identifier: Apache-2.0
"""BAGEL three-branch flow matching on Diffusion V2."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import adapter_call, required_async_call

from omni_flow.data_flow.client.protocol.sequence import sequence_io

import json
import math
import os
from collections.abc import Mapping
from typing import Any


import torch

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
from omni_flow.compute_flow.diffusion.guidance import GuidanceInterval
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
    as_int_rows,
    as_json_mapping,
    coalesce_tensor,
    unwrap_single,
)
from omni_flow.compute_flow.diffusion.runtime.orchestrator import LeafInvocationPlan
from omni_flow.compute_flow.diffusion.runtime.output import OutputFrame
from omni_flow.compute_flow.diffusion.runtime.role import DiffusionV2RoleBase
from omni_flow.compute_flow.diffusion.runtime.state import ArtifactValue
from omni_flow.compute_flow.llm.resident_forward_spec import (
    build_flow_euler_extras,
)
from omni_flow.compute_flow.utils.attention_masks import (
    FULL_EXTEND_ATTENTION_KEY,
)
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY, SEQUENCE_INPUT_HASH_IDS_KEY, SEQUENCE_INPUT_IDS_KEY

from .diffusion_v2_adapter import MIGRATION_SPEC, bagel_cfg_reduce, build_bagel_schedule, project_bagel_request_extras


_BRANCH_NAMES = ("cond", "text_uncond", "image_uncond")
_MANIFEST_DIGEST = stable_digest("bagel/diffusion-v2", "1")
_BAGEL_FUSED_CFG_KEY = "bagel_fused_cfg"


def _bagel_fused_loop_enabled() -> bool:
    raw = os.environ.get("OMNI_FLOW_BAGEL_FUSED_LOOP", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


_one = unwrap_single


def _mapping(value: Any) -> dict[str, Any]:
    return as_json_mapping(value, field_name="BAGEL diffusion_params")


def _token_rows(value: Any) -> tuple[tuple[int, ...], ...]:
    value = unwrap_single(value)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    rows = as_int_rows(value, field_name="BAGEL dynamic_input_ids")
    if len(rows) != 3 or any(not row for row in rows):
        raise ValueError("BAGEL requires three non-empty query rows")
    return rows


def _coalesce(value: Any, *, name: str) -> torch.Tensor:
    if isinstance(value, (list, tuple)) and not value:
        return torch.empty(0)
    try:
        return coalesce_tensor(list(value) if isinstance(value, tuple) else value, name=name)
    except ValueError as error:
        raise TypeError(f"BAGEL history field {name!r} is not tensor-backed") from error


def _history_layout(raw, total_len: int):
    if isinstance(raw, str):
        raw = json.loads(raw)
    namespace = ((raw or {}).get("bagel") or {}) if isinstance(raw, Mapping) else {}
    if int(namespace.get("version", 0)) != 1:
        raise ValueError("BAGEL diffusion requires version-1 history metadata")
    blocks = [dict(block) for block in namespace.get("blocks") or []]
    rounds = [dict(item) for item in namespace.get("rounds") or []]
    if not rounds or int(rounds[-1].get("end", -1)) != int(total_len):
        raise ValueError("BAGEL history metadata does not cover joined condition")
    return namespace, blocks, rounds[-1]


def _logical_positions(length: int, blocks, device):
    absolute = torch.arange(length, device=device, dtype=torch.long)
    positions = absolute.clone()
    for block in blocks:
        start, end = int(block["start"]), int(block["end"])
        inside = (absolute >= start) & (absolute < end)
        positions[inside] = int(block.get("rope_position", start))
        positions[absolute >= end] -= end - start - 1
    return positions


def _position_ids(h_tokens: int, w_tokens: int, max_side: int, device):
    rows = torch.arange(h_tokens, device=device, dtype=torch.long)
    cols = torch.arange(w_tokens, device=device, dtype=torch.long)
    ids = (rows[:, None] * int(max_side) + cols).flatten()
    if int(ids.max().item()) >= int(max_side) ** 2:
        raise ValueError("BAGEL latent grid exceeds latent_pos_embed")
    return ids


def _seeded_initial_noise(n_tokens: int, seed: int, device) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed)) if int(seed) >= 0 else generator.seed()
    return torch.randn((n_tokens, 64), generator=generator, dtype=torch.float32).to(device)


class _BagelNumerics(PagedSglangModelNumericsBase):
    model_id = MIGRATION_SPEC.model_id

    def __init__(self, runtime, kv_planner) -> None:
        super().__init__(runtime, kv_planner)
        self._layouts: dict[str, dict[str, Any]] = {}

    def _release_generation_state(self, generation) -> None:
        super()._release_generation_state(generation)
        self._layouts.pop(generation.digest, None)

    def validate_request(self, request, values) -> None:
        if request.model_manifest_digest != _MANIFEST_DIGEST:
            raise ValueError("BAGEL manifest identity mismatch")
        if tuple(branch.branch_id for branch in request.branches) != _BRANCH_NAMES:
            raise ValueError("BAGEL branch identity/order mismatch")
        if int(values["prefix_len"]) != len(values["prefix_hash_ids"]):
            raise ValueError("BAGEL condition prefix hash chain is incomplete")

    @staticmethod
    def _analyze_condition_policy(values) -> dict[str, Any]:
        raw_cond_ids = values["joined_input_ids"].flatten()
        cond_total = int(raw_cond_ids.numel())
        namespace, blocks, current_round = _history_layout(
            values["history_extra_metadata"], cond_total
        )
        source_end = int(current_round["source_end"])
        if not 0 <= source_end <= cond_total:
            raise ValueError("BAGEL source_end is outside condition history")
        removed_cpu = torch.zeros(cond_total, dtype=torch.bool)
        for block in blocks:
            removed_cpu[int(block["start"]) : int(block["end"])] = True
        image_indices_cpu = (~removed_cpu).nonzero(as_tuple=False).flatten()
        image_prefix_len = int(image_indices_cpu.numel())
        cond_rope = int(namespace.get("rope_length", cond_total))
        image_uncond_aliases_cond = (
            (not blocks)
            and source_end == 0
            and image_prefix_len == cond_total
            and image_prefix_len == cond_rope
        )
        share_text_uncond_kv = (
            bool(blocks)
            and source_end > 0
            and source_end <= int(values["prefix_len"])
            and all(
                int(block["end"]) <= source_end or int(block["start"]) >= source_end
                for block in blocks
            )
        )
        effective_prefix_lens = (
            0,
            0 if share_text_uncond_kv else source_end,
            0 if image_uncond_aliases_cond else image_prefix_len,
        )
        guided_branches = ("cond",)
        if float(values["cfg_text_scale"]) > 1.0:
            if float(values["cfg_img_scale"]) > 1.0 and not image_uncond_aliases_cond:
                guided_branches = _BRANCH_NAMES
            else:
                guided_branches = _BRANCH_NAMES[:2]
        low, high = (float(bound) for bound in values["cfg_interval"])
        low, high = max(low, -1.0), min(high, 1.0)
        interval = GuidanceInterval(low, high) if low <= high else GuidanceInterval(0.0, 0.0)
        return {
            "raw_cond_ids": raw_cond_ids,
            "cond_total": cond_total,
            "blocks": blocks,
            "source_end": source_end,
            "image_indices_cpu": image_indices_cpu,
            "image_prefix_len": image_prefix_len,
            "cond_rope": cond_rope,
            "image_uncond_aliases_cond": image_uncond_aliases_cond,
            "share_text_uncond_kv": share_text_uncond_kv,
            "effective_prefix_lens": effective_prefix_lens,
            "guided_branches": guided_branches,
            "interval": interval,
        }

    def _fused_segments_for_request(self, request, values):
        if not _bagel_fused_loop_enabled():
            return None
        from omni_flow.compute_flow.diffusion.contracts import RequestStreamMode
        from omni_flow.examples.bagel_pipeline.role_impl.numerical_trace import enabled as trace_enabled
        if trace_enabled():
            return None
        if getattr(request.stream, "mode", RequestStreamMode.FINAL) is not RequestStreamMode.FINAL:
            return None
        cache = getattr(self.runtime, "cache_acceleration_config", None)
        if cache is not None and getattr(cache, "backend", "none") != "none":
            return None
        if int(request.sampling.num_steps) < 3:
            return None
        policy = self._analyze_condition_policy(values)
        interval = policy["interval"]
        guided_branches = policy["guided_branches"]
        effective_prefix_lens = policy["effective_prefix_lens"]
        image_uncond_aliases_cond = policy["image_uncond_aliases_cond"]
        schedule = build_bagel_schedule(
            int(request.sampling.num_steps) + 1,
            shift=float(values["timestep_shift"]),
        )
        n_steps = len(schedule.steps)
        segments = []
        step0_state = _BRANCH_NAMES[:2] if image_uncond_aliases_cond else _BRANCH_NAMES
        step0_branches = interval.forward_branches(
            float(schedule.steps[0].sigma),
            output_branch="cond",
            guided_branches=guided_branches,
            state_branches=step0_state,
        )
        step0_has_private_prefix = any(
            effective_prefix_lens[_BRANCH_NAMES.index(name)] > 0
            for name in step0_branches
        )
        start_step = 0
        if step0_has_private_prefix:
            segments.append({
                "kind": "single",
                "step_indices": (0,),
                "branches": tuple(step0_branches),
                "active": bool(interval.active(float(schedule.steps[0].sigma))),
            })
            start_step = 1
        cur_start = start_step
        while cur_start < n_steps:
            sigma = float(schedule.steps[cur_start].sigma)
            active = bool(interval.active(sigma))
            branches = tuple(
                interval.forward_branches(
                    sigma,
                    output_branch="cond",
                    guided_branches=guided_branches,
                    state_branches=(),
                )
            )
            cur_end = cur_start + 1
            while cur_end < n_steps:
                s_next = float(schedule.steps[cur_end].sigma)
                a_next = bool(interval.active(s_next))
                b_next = tuple(
                    interval.forward_branches(
                        s_next,
                        output_branch="cond",
                        guided_branches=guided_branches,
                        state_branches=(),
                    )
                )
                if a_next != active or b_next != branches:
                    break
                cur_end += 1
            step_tuple = tuple(range(cur_start, cur_end))
            segments.append({
                "kind": "fused" if len(step_tuple) > 1 else "single",
                "step_indices": step_tuple,
                "branches": branches,
                "active": active,
            })
            cur_start = cur_end
        if not any(seg["kind"] == "fused" for seg in segments):
            return None
        return tuple(segments)

    def request_parameters(self, request, values):
        max_batch = getattr(self, "_max_request_batch_size", 1)
        segments = self._fused_segments_for_request(request, values) if max_batch <= 1 else None
        if segments is not None:
            return FrozenParams({
                "request": {"num_steps": len(segments)},
                "bagel_fused_segments": segments,
            })
        return FrozenParams({"request": {"num_steps": request.sampling.num_steps}})

    def _prepare_layout(self, request, values, latent):
        device = self.runtime.device
        rows = values["query_rows"]
        query_len = len(rows[0])
        if len({len(row) for row in rows}) != 1 or query_len != int(latent.shape[0]) + 2:
            raise ValueError("BAGEL query layout must be start + latent patches + end")
        policy = self._analyze_condition_policy(values)
        raw_cond_ids = policy["raw_cond_ids"]
        cond_total = policy["cond_total"]
        blocks = policy["blocks"]
        source_end = policy["source_end"]
        image_indices_cpu = policy["image_indices_cpu"]
        image_prefix_len = policy["image_prefix_len"]
        cond_rope = policy["cond_rope"]
        image_uncond_aliases_cond = policy["image_uncond_aliases_cond"]
        share_text_uncond_kv = policy["share_text_uncond_kv"]
        effective_prefix_lens = policy["effective_prefix_lens"]
        hidden_size = int(self.runtime.model_config["hidden_size"])
        raw_cond_emb = values["joined_emb"].reshape(cond_total, hidden_size)
        text_blocks = [block for block in blocks if int(block["end"]) <= source_end]
        text_rope = source_end - sum(int(block["end"]) - int(block["start"]) - 1 for block in text_blocks)
        h_tokens, w_tokens = values["token_grid"]
        latent_positions = _position_ids(
            h_tokens,
            w_tokens,
            int(self.runtime.model_config.get("max_latent_size", 32)),
            device,
        )
        empty_ids = torch.empty((0,), device=device, dtype=torch.int32)
        empty_emb = torch.empty((0, hidden_size), device=device, dtype=torch.bfloat16)
        empty_mask = torch.empty((0,), device=device, dtype=torch.bool)
        if share_text_uncond_kv or source_end == 0:
            text_ids_dev = empty_ids
            text_emb_dev = empty_emb
            text_mask_dev = empty_mask
            text_positions = None
        else:
            text_ids_dev = raw_cond_ids[:source_end].to(device=device, dtype=torch.int32)
            text_emb_dev = raw_cond_emb[:source_end].to(device=device, dtype=torch.bfloat16)
            text_mask_dev = text_ids_dev.eq(151654) | text_ids_dev.eq(151655)
            text_positions = _logical_positions(source_end, text_blocks, device)
        if image_uncond_aliases_cond or image_prefix_len == 0:
            img_ids_dev = empty_ids
            img_emb_dev = empty_emb
            img_mask_dev = empty_mask
        else:
            img_idx_src = image_indices_cpu.to(device=raw_cond_ids.device)
            img_ids_dev = raw_cond_ids.index_select(0, img_idx_src).to(device=device, dtype=torch.int32)
            img_idx_emb = (
                img_idx_src
                if raw_cond_emb.device == img_idx_src.device
                else image_indices_cpu.to(device=raw_cond_emb.device)
            )
            img_emb_dev = raw_cond_emb.index_select(0, img_idx_emb).to(device=device, dtype=torch.bfloat16)
            img_mask_dev = img_ids_dev.eq(151654) | img_ids_dev.eq(151655)
        layout = {
            "guidance_interval": policy["interval"],
            "guided_branches": policy["guided_branches"],
            "image_uncond_aliases_cond": image_uncond_aliases_cond,
            "share_text_uncond_kv": share_text_uncond_kv,
            "shared_text_uncond_len": source_end if share_text_uncond_kv else 0,
            "query_rows": tuple(torch.as_tensor(row, device=device, dtype=torch.int32) for row in rows),
            "prefix_ids": (empty_ids, text_ids_dev, img_ids_dev),
            "prefix_embs": (empty_emb, text_emb_dev, img_emb_dev),
            "prefix_masks": (empty_mask, text_mask_dev, img_mask_dev),
            "prefix_lens": effective_prefix_lens,
            "text_blocks": [] if share_text_uncond_kv else text_blocks,
            "prefix_positions": (
                None,
                None if share_text_uncond_kv else text_positions,
                None if image_uncond_aliases_cond else torch.arange(effective_prefix_lens[2], device=device),
            ),
            "rope_positions": (cond_rope, int(text_rope), image_prefix_len),
            "grid": values["token_grid"], "latent_positions": latent_positions,
        }
        self._layouts[request.request_generation.digest] = layout
        return layout

    def _forward_workspace_bounds(self, values, layout, latent, plan):
        from omni_flow.data_flow.client.forward.workspace import dense_layout_capacity
        branches = len(layout["query_rows"])
        query = len(values["query_rows"][0])
        private_prefix = sum(layout["prefix_lens"])
        tokens = branches * query + private_prefix
        prefix_tokens = (
            int(values["prefix_len"])
            + int(layout.get("shared_text_uncond_len", 0))
            + private_prefix
        )
        inputs = [((tokens,), torch.int32), ((tokens,), plan.slot_ids.dtype),
            ((prefix_tokens,), plan.slot_ids.dtype), ((tokens, 64), torch.bfloat16),
            ((tokens, 1), torch.float32), ((tokens, 1), torch.int64),
            ((tokens, 1), torch.int64), ((tokens,), torch.bool),
            ((tokens,), torch.int64),
            ((tokens, int(self.runtime.model_config["hidden_size"])), torch.bfloat16),
            ((tokens,), torch.bool)]
        out_cap = max(
            dense_layout_capacity([((branches * latent.numel(), 1), torch.bfloat16)]),
            dense_layout_capacity([((latent.numel(), 1), torch.float32)]),
        )
        return dense_layout_capacity(inputs), out_cap

    @resource_program
    def execute_local(self, request, values, state, context):
        kind = context.operation.kind
        if kind.endswith("normalize_condition"):
            value = dict(values)
        elif kind.endswith("prepare_schedule"):
            segments = (getattr(state, "parameters", None) or {}).get("bagel_fused_segments")
            orig_steps = (
                sum(len(seg["step_indices"]) for seg in segments)
                if segments
                else int(request.sampling.num_steps)
            )
            value = build_bagel_schedule(orig_steps + 1, shift=float(values["timestep_shift"]))
            state.solver_state["schedule"] = value
        elif kind.endswith("prepare_latent"):
            h_tokens, w_tokens = values["token_grid"]
            value = _seeded_initial_noise(h_tokens * w_tokens, request.sampling.seed, self.runtime.device)
            layout = self._prepare_layout(request, values, value)
            query_len = len(values["query_rows"][0])
            prefix_lens = layout["prefix_lens"]
            self._slot_plans[request.request_generation.digest] = (yield adapter_call(self.kv_planner, "allocate",
                request.request_generation,
                session_id=request.request_key.session_id,
                branches=(
                    PagedKVBranch("cond", query_len, tuple(values["prefix_hash_ids"])),
                    PagedKVBranch("text_uncond", prefix_lens[1] + query_len),
                    PagedKVBranch("image_uncond", prefix_lens[2] + query_len),
                ),
            ))
            slot_plan = self._slot_plans[request.request_generation.digest]
            input_bytes, output_bytes = self._forward_workspace_bounds(values, layout, value, slot_plan)
            yield adapter_call(self.kv_planner, "prepare_workspace",
                request.request_generation, self.runtime, input_bytes, output_bytes, slot_plan)
        elif kind.endswith("guidance_combine"):
            predictions = context.inputs[0].value
            segments = (getattr(state, "parameters", None) or {}).get("bagel_fused_segments")
            seg = segments[context.iteration_index] if segments else None
            if seg is not None and seg["kind"] == "fused":
                value = predictions[0]
            else:
                real_step = seg["step_indices"][0] if seg is not None else context.iteration_index
                schedule = state.solver_state["schedule"]
                sigma = float(schedule.steps[real_step].sigma)
                layout = self._layouts[request.request_generation.digest]
                active = layout["guidance_interval"].active(sigma)
                if (
                    active
                    and layout.get("image_uncond_aliases_cond")
                    and len(predictions) == 2
                    and float(values["cfg_img_scale"]) > 1.0
                ):
                    predictions = (predictions[0], predictions[1], predictions[0])
                value = bagel_cfg_reduce(
                    *predictions,
                    cfg_text_scale=float(values["cfg_text_scale"]) if active else 1.0,
                    cfg_img_scale=float(values["cfg_img_scale"]) if active else 1.0,
                    cfg_renorm_min=float(values["cfg_renorm_min"]),
                    cfg_renorm_type=str(values["cfg_renorm_type"]),
                )
        elif kind.endswith("solver_step"):
            segments = (getattr(state, "parameters", None) or {}).get("bagel_fused_segments")
            seg = segments[context.iteration_index] if segments else None
            if seg is not None and seg["kind"] == "fused":
                value = context.input("noise.guided").value.float()
            else:
                real_step = seg["step_indices"][0] if seg is not None else context.iteration_index
                step = state.solver_state["schedule"].steps[real_step]
                value = context.input("latent.loop").value.float() + context.input("noise.guided").value.float() * float(step.delta_sigma)
        else:
            raise ValueError(f"unsupported BAGEL V2 operation: {kind}")
        from omni_flow.examples.bagel_pipeline.role_impl.numerical_trace import enabled, snapshot
        if enabled():
            snapshot("diffusion-operation", {"value": value}, scope="diffusion", operation=kind,
                     step=(context.iteration_path[-1][1] if context.iteration_path else None),
                     seed=int(request.sampling.seed),
                     generation=request.request_generation.digest)
        return OperationResult((ArtifactValue(context.operation.outputs[0], value),), context.operation.effects)


    execute_local_async = execute_local.asynchronous

    def plan_leaf(self, request, values, state, invocation):
        iter_idx = invocation.context.iteration_index
        segments = (getattr(state, "parameters", None) or {}).get("bagel_fused_segments")
        seg = segments[iter_idx] if segments else None
        step = seg["step_indices"][0] if seg is not None else iter_idx
        layout = self._layouts[request.request_generation.digest]
        query_len = len(values["query_rows"][0])
        shared_text_len = int(layout.get("shared_text_uncond_len", 0))
        prefix_lens = (
            int(values["prefix_len"]),
            shared_text_len if layout.get("share_text_uncond_kv") else layout["prefix_lens"][1],
            layout["prefix_lens"][2],
        )
        if seg is not None:
            branches = seg["branches"]
        else:
            cache = getattr(self.runtime, "cache_acceleration_config", None)
            cache_active = cache is not None and cache.backend != "none"
            if cache_active:
                state_branches = layout["guided_branches"]
            elif step == 0:
                state_branches = (
                    _BRANCH_NAMES[:2]
                    if layout.get("image_uncond_aliases_cond")
                    else _BRANCH_NAMES
                )
            else:
                state_branches = ()
            branches = layout["guidance_interval"].forward_branches(
                float(state.solver_state["schedule"].steps[step].sigma),
                output_branch="cond", guided_branches=layout["guided_branches"],
                state_branches=state_branches,
            )
        indices = tuple(i for i, branch in enumerate(request.branches) if branch.branch_id in branches)
        all_current = tuple(query_len + (length if step == 0 else 0) for length in layout["prefix_lens"])
        current = tuple(all_current[i] for i in indices)
        visible = tuple(prefix_lens[i] + query_len for i in indices)
        slot_plan = self._slot_plans[request.request_generation.digest]
        row_meta = {"step_index": step}
        if seg is not None and seg["kind"] == "fused":
            row_meta["fused_step_indices"] = seg["step_indices"]
            row_meta["fused_cfg_active"] = bool(seg["active"])
        rows, forward_rows = [], []
        for index, tokens, visible_tokens in zip(indices, current, visible, strict=True):
            key = BatchRowKey(request.request_generation, request.output.primary_product_id, request.branches[index].branch_id)
            rows.append(BatchRowSpec(key, tokens, visible_tokens))
            forward_rows.append(ForwardRowPlan(key, invocation.context.inputs, slot_plan.row_views[index], FrozenParams(row_meta)))
        latent = invocation.context.input("latent.loop").value
        latent_bytes = int(latent.numel() * latent.element_size())
        demand = ResourceDemand(
            current_tokens=sum(current), physical_rows=len(rows),
            shared_page_ids=tuple(view.view_id for view in slot_plan.row_views[0] if view.ranges[0].access.value == "read_only"),
            private_kv_pages=sum(math.ceil(item / self.kv_planner.page_size) for item in all_current),
            attention_work=sum(a * b for a, b in zip(current, visible)),
            latent_bytes=latent_bytes, workspace_bytes=latent_bytes * 5,
            output_bytes=latent_bytes * len(rows), estimator="bagel.mot.exact",
        )
        return LeafInvocationPlan(tuple(rows), tuple(forward_rows), demand, FrozenParams({"first_step": step == 0, "query_len": query_len, "token_grid": values["token_grid"]}))

    def _static_later_step_cache(self, layout, indices, n_latent):
        cache = layout.setdefault("_step_cache", {})
        cached = cache.get(indices)
        if cached is not None:
            return cached
        device = self.runtime.device
        active_rows = [layout["query_rows"][index] for index in indices]
        row_lens = [int(row.numel()) for row in active_rows]
        total = sum(row_lens)
        latent_pos = layout["latent_positions"]
        position_inputs = torch.zeros((total, 1), device=device, dtype=torch.long)
        forward_positions = torch.empty((total, 1), device=device, dtype=torch.long)
        target_mask = torch.zeros(total, device=device, dtype=torch.bool)
        target_slices = []
        offset = 0
        for row_index, row_len in zip(indices, row_lens, strict=True):
            target_start = offset + 1
            target_end = target_start + n_latent
            position_inputs[target_start:target_end, 0] = latent_pos
            target_mask[target_start:target_end] = True
            forward_positions[offset:offset + row_len, 0] = layout["rope_positions"][row_index]
            target_slices.append((target_start, target_end))
            offset += row_len
        input_rows = torch.cat(active_rows)
        route_matches_target = bool(
            torch.equal(input_rows.eq(151655), target_mask)
        )
        cached = {
            "active_rows": active_rows,
            "input_rows": input_rows,
            "row_lens": row_lens,
            "total": total,
            "position_inputs": position_inputs,
            "forward_positions": forward_positions,
            "target_mask": target_mask,
            "target_slices": tuple(target_slices),
            "target_slices_list": [[int(s), int(e)] for s, e in target_slices],
            "route_matches_target": route_matches_target,
            "latent_inputs": torch.zeros((total, 64), device=device, dtype=torch.bfloat16),
            "timestep_inputs": torch.zeros((total, 1), device=device, dtype=torch.float32),
        }
        cache[indices] = cached
        return cached

    def _static_slot_cache(self, layout, slot_plan, indices, query_len, cond_prefix):
        cache = layout.setdefault("_slot_cache", {})
        cached = cache.get(indices)
        if cached is not None:
            return cached
        private_lengths = (
            query_len,
            layout["prefix_lens"][1] + query_len,
            layout["prefix_lens"][2] + query_len,
        )
        offsets = (0, private_lengths[0], private_lengths[0] + private_lengths[1])
        slot_ids = torch.cat(
            tuple(
                slot_plan.slot_ids[
                    offsets[i] + private_lengths[i] - query_len : offsets[i] + private_lengths[i]
                ]
                for i in indices
            )
        )
        share_text = bool(layout.get("share_text_uncond_kv", False))
        shared_text_len = int(layout.get("shared_text_uncond_len", 0))
        all_prefix_lens = (
            cond_prefix,
            shared_text_len if share_text else layout["prefix_lens"][1],
            layout["prefix_lens"][2],
        )
        prefix_lens = [all_prefix_lens[i] for i in indices]
        prefix_parts = []
        for index in indices:
            if index == 0:
                if cond_prefix:
                    prefix_parts.append(slot_plan.prefix_slot_ids)
            elif index == 1 and share_text:
                if shared_text_len:
                    prefix_parts.append(slot_plan.prefix_slot_ids[:shared_text_len])
            else:
                length = layout["prefix_lens"][index]
                if length:
                    prefix_parts.append(slot_plan.slot_ids[offsets[index] : offsets[index] + length])
        prefix_slots = torch.cat(prefix_parts) if prefix_parts else None
        cached = (prefix_lens, slot_ids, prefix_slots)
        cache[indices] = cached
        return cached

    def _forward_layout(self, generation, values, latent, step_index, indices=(0, 1, 2)):
        layout = self._layouts[generation.digest]
        first = step_index == 0
        n_latent = int(latent.shape[0])
        schedule = values["schedule"]
        timestep = float(schedule.steps[step_index].sigma)
        latent_bf16 = latent.to(torch.bfloat16)

        has_private_prefix = first and any(layout["prefix_lens"][i] > 0 for i in indices)
        if not has_private_prefix:
            cached = self._static_later_step_cache(layout, indices, n_latent)
            latent_inputs = cached["latent_inputs"]
            timestep_inputs = cached["timestep_inputs"]
            for target_start, target_end in cached["target_slices"]:
                latent_inputs[target_start:target_end].copy_(latent_bf16)
                timestep_inputs[target_start:target_end].fill_(timestep)
            extras = {
                "bagel_latents": latent_inputs,
                "bagel_timesteps": timestep_inputs,
                "bagel_scalar_timestep": timestep,
                "bagel_latent_position_ids": cached["position_inputs"],
                "bagel_forward_positions": cached["forward_positions"],
                "bagel_target_mask": cached["target_mask"],
                "bagel_target_slices": cached["target_slices_list"],
                "bagel_route_matches_target": cached["route_matches_target"],
                "custom_mask_required": True,
                "skip_kv_cache_write": True,
                FULL_EXTEND_ATTENTION_KEY: True,
            }
            return cached["active_rows"], cached["row_lens"], extras

        latent_pos = layout["latent_positions"]
        active_rows, row_lens = [], []
        for index in indices:
            row = layout["query_rows"][index]
            if index:
                row = torch.cat((layout["prefix_ids"][index], row))
            active_rows.append(row)
            row_lens.append(int(row.numel()))
        total = sum(row_lens)
        latent_inputs = torch.zeros((total, 64), device=self.runtime.device, dtype=torch.bfloat16)
        timestep_inputs = torch.zeros((total, 1), device=self.runtime.device, dtype=torch.float32)
        position_inputs = torch.zeros((total, 1), device=self.runtime.device, dtype=torch.long)
        forward_positions = torch.empty((total, 1), device=self.runtime.device, dtype=torch.long)
        attention_blocks = torch.full(
            (total,), -1, device=self.runtime.device, dtype=torch.int64,
        )
        hidden_size = int(self.runtime.model_config["hidden_size"])
        condition_embeddings = torch.zeros(
            (total, hidden_size),
            device=self.runtime.device,
            dtype=torch.bfloat16,
        )
        condition_mask = torch.zeros(
            total, device=self.runtime.device, dtype=torch.bool
        )
        target_mask = torch.zeros(total, device=self.runtime.device, dtype=torch.bool)
        offset = 0
        for row_index, row_len in zip(indices, row_lens, strict=True):
            prefix = layout["prefix_lens"][row_index]
            query_start, target_start = offset + prefix, offset + prefix + 1
            target_end = target_start + n_latent
            latent_inputs[target_start:target_end] = latent_bf16
            timestep_inputs[target_start:target_end] = timestep
            position_inputs[target_start:target_end, 0] = latent_pos
            target_mask[target_start:target_end] = True
            if prefix:
                condition_embeddings[offset:query_start] = layout["prefix_embs"][row_index]
                condition_mask[offset:query_start] = layout["prefix_masks"][row_index]
                forward_positions[offset:query_start, 0] = layout["prefix_positions"][row_index]
            forward_positions[query_start:offset + row_len, 0] = layout["rope_positions"][row_index]
            if row_index == 1:
                for block in layout["text_blocks"]:
                    start, end = int(block["start"]), int(block["end"])
                    attention_blocks[offset + start:offset + end] = (start << 32) | end
            attention_blocks[query_start:offset + row_len] = (
                prefix << 32
            ) | row_len
            offset += row_len
        extras = {
            "bagel_latents": latent_inputs,
            "bagel_timesteps": timestep_inputs,
            "bagel_scalar_timestep": timestep,
            "bagel_latent_position_ids": position_inputs,
            "bagel_forward_positions": forward_positions,
            "bagel_target_mask": target_mask,
            "custom_mask_required": True,
            FULL_EXTEND_ATTENTION_KEY: False,
            "attention_block_ids": attention_blocks,
            "bagel_condition_embeddings": condition_embeddings,
            "bagel_condition_mask": condition_mask,
        }
        return active_rows, row_lens, extras

    @resource_program
    def batch_forward(self, runtime, batch: BatchedBackboneForwardPlan):
        prepared = []
        for plan in batch.plans:
            inputs = {item.spec.name: item.value for item in plan.rows[0].inputs}
            values, latent = inputs["condition.ready"], inputs["latent.loop"]
            step_index = int(plan.rows[0].metadata["step_index"])
            values = dict(values)
            values["schedule"] = inputs["timestep.schedule"]
            if all(hasattr(row, "row_key") for row in plan.rows):
                indices = tuple(_BRANCH_NAMES.index(row.row_key.branch_id) for row in plan.rows)
                active_rows, row_lens, extras = self._forward_layout(plan.request_generation, values, latent, step_index, indices)
            else:
                indices = tuple(range(len(plan.rows)))
                active_rows, row_lens, extras = self._forward_layout(plan.request_generation, values, latent, step_index)
            layout = self._layouts[plan.request_generation.digest]
            slot_plan = self._slot_plans[plan.request_generation.digest]
            query_len = len(values["query_rows"][0])
            cond_prefix = int(values["prefix_len"])
            if step_index == 0:
                private_lengths = (
                    query_len,
                    layout["prefix_lens"][1] + query_len,
                    layout["prefix_lens"][2] + query_len,
                )
                offsets = (0, private_lengths[0], private_lengths[0] + private_lengths[1])
                if indices == (0, 1, 2):
                    slot_ids = slot_plan.slot_ids
                else:
                    slot_ids = torch.cat(
                        tuple(slot_plan.slot_ids[offsets[i] : offsets[i] + private_lengths[i]] for i in indices)
                    )
                share_text = bool(layout.get("share_text_uncond_kv", False))
                shared_text_len = int(layout.get("shared_text_uncond_len", 0))
                prefix_lens = []
                prefix_parts = []
                for idx in indices:
                    if idx == 0:
                        prefix_lens.append(cond_prefix)
                        if cond_prefix:
                            prefix_parts.append(slot_plan.prefix_slot_ids)
                    elif idx == 1 and share_text:
                        prefix_lens.append(shared_text_len)
                        if shared_text_len:
                            prefix_parts.append(slot_plan.prefix_slot_ids[:shared_text_len])
                    else:
                        prefix_lens.append(0)
                prefix_slots = torch.cat(prefix_parts) if prefix_parts else None
            else:
                prefix_lens, slot_ids, prefix_slots = self._static_slot_cache(
                    layout, slot_plan, indices, query_len, cond_prefix
                )
            prepared.append(
                (
                    plan,
                    latent,
                    step_index,
                    values["schedule"],
                    active_rows,
                    row_lens,
                    prefix_lens,
                    slot_ids,
                    prefix_slots,
                    extras,
                )
            )

        extra_keys = [
            "bagel_latents",
            "bagel_timesteps",
            "bagel_latent_position_ids",
            "bagel_forward_positions",
            "bagel_target_mask",
        ]
        has_condition = "bagel_condition_embeddings" in prepared[0][9]
        if any(
            ("bagel_condition_embeddings" in item[9]) != has_condition
            for item in prepared[1:]
        ):
            raise ValueError("BAGEL physical batch mixed first and later steps")
        if has_condition:
            extra_keys.extend(
                (
                    "attention_block_ids",
                    "bagel_condition_embeddings",
                    "bagel_condition_mask",
                )
            )
        if len(prepared) == 1:
            packed_extras = {
                key: prepared[0][9][key] for key in extra_keys
            }
        else:
            packed_extras = {
                key: torch.cat(
                    tuple(item[9][key] for item in prepared), dim=0
                )
                for key in extra_keys
            }
        packed_extras["custom_mask_required"] = True
        packed_extras[FULL_EXTEND_ATTENTION_KEY] = not has_condition
        if not has_condition and all(
            bool(item[9].get("skip_kv_cache_write", False)) for item in prepared
        ):
            packed_extras["skip_kv_cache_write"] = True
            packed_extras["fa3_prefix_cache_id"] = "|".join(
                f"{item[0].request_generation.digest}:{tuple(item[6])}:{tuple(item[5])}"
                for item in prepared
            )
        scalar_timesteps = [item[9].get("bagel_scalar_timestep") for item in prepared]
        if (
            scalar_timesteps
            and scalar_timesteps[0] is not None
            and all(ts == scalar_timesteps[0] for ts in scalar_timesteps)
        ):
            packed_extras["bagel_scalar_timestep"] = scalar_timesteps[0]
        if all("bagel_target_slices" in item[9] for item in prepared):
            if len(prepared) == 1:
                packed_extras["bagel_target_slices"] = prepared[0][9]["bagel_target_slices"]
                packed_extras["bagel_route_matches_target"] = bool(
                    prepared[0][9].get("bagel_route_matches_target", False)
                )
            else:
                combined_slices = []
                slice_offset = 0
                for item in prepared:
                    for start, end in item[9]["bagel_target_slices"]:
                        combined_slices.append([int(start) + slice_offset, int(end) + slice_offset])
                    slice_offset += sum(item[5])
                packed_extras["bagel_target_slices"] = combined_slices
                packed_extras["bagel_route_matches_target"] = all(
                    bool(item[9].get("bagel_route_matches_target", False)) for item in prepared
                )
        packed_extras.update(build_batched_cache_dit_metadata(runtime, (
            dict(state_key=f"{item[0].request_generation.digest}:cfg",
                 step_index=int(item[2]), token_count=sum(item[5]),
                 release_after_forward=int(item[2]) + 1 >= len(item[3].steps))
            for item in prepared
        )))
        row_lens = tuple(length for item in prepared for length in item[5])
        prefix_lens = tuple(length for item in prepared for length in item[6])
        prefix_parts = tuple(
            item[8] for item in prepared if item[8] is not None
        )
        fused_steps = None
        if len(prepared) == 1 and not has_condition:
            fused_steps = prepared[0][0].rows[0].metadata.get("fused_step_indices")
        if len(prepared) == 1:
            single_plan = prepared[0][0]
            if all(hasattr(row, "row_key") for row in single_plan.rows):
                single_indices = tuple(_BRANCH_NAMES.index(row.row_key.branch_id) for row in single_plan.rows)
            else:
                single_indices = tuple(range(len(single_plan.rows)))
            single_cache = self._layouts[single_plan.request_generation.digest].get("_step_cache", {}).get(single_indices)
            packed_input_ids = (
                single_cache["input_rows"]
                if (not has_condition) and single_cache is not None
                else torch.cat(tuple(prepared[0][4]))
            )
            packed_slot_ids = prepared[0][7]
            packed_prefix_slots = prepared[0][8]
        else:
            input_rows = tuple(row for item in prepared for row in item[4])
            packed_input_ids = torch.cat(input_rows)
            packed_slot_ids = torch.cat(tuple(item[7] for item in prepared))
            packed_prefix_slots = torch.cat(prefix_parts) if prefix_parts else None
        if fused_steps is not None:
            plan0 = prepared[0][0]
            latent0 = prepared[0][1]
            schedule0 = prepared[0][3]
            inputs0 = {item.spec.name: item.value for item in plan0.rows[0].inputs}
            values0 = inputs0["condition.ready"]
            layout0 = self._layouts[plan0.request_generation.digest]
            sigmas = [[float(schedule0.steps[idx].sigma)] for idx in fused_steps]
            deltas = [[float(schedule0.steps[idx].delta_sigma)] for idx in fused_steps]
            packed_extras[_BAGEL_FUSED_CFG_KEY] = {
                "num_branches": len(plan0.rows),
                "active": bool(plan0.rows[0].metadata.get("fused_cfg_active", False)),
                "image_uncond_aliases_cond": bool(layout0.get("image_uncond_aliases_cond", False)),
                "cfg_text_scale": float(values0["cfg_text_scale"]),
                "cfg_img_scale": float(values0["cfg_img_scale"]),
                "cfg_renorm_min": float(values0["cfg_renorm_min"]),
                "cfg_renorm_type": str(values0["cfg_renorm_type"]),
            }
            packed_extras.pop("bagel_latents", None)
            packed_extras.pop("bagel_timesteps", None)
            packed_extras.pop("bagel_scalar_timestep", None)
            packed_extras = build_flow_euler_extras(
                packed_extras,
                state=latent0.float().unsqueeze(0).contiguous(),
                model_input_key="bagel_latents",
                model_timestep_key="bagel_timesteps",
                sigmas=sigmas,
                deltas=deltas,
            )
            out_shape = [int(latent0.numel()), 1]
            out_dtype = torch.float32
        else:
            out_shape = [
                sum(len(item[0].rows) * int(item[1].numel()) for item in prepared),
                1,
            ]
            out_dtype = torch.bfloat16
        flat = (yield adapter_call(self.kv_planner, "forward",
            [self._slot_plans[plan.request_generation.digest] for plan in batch.plans], runtime.forward_async,
            input_ids=packed_input_ids,
            seq_lens=[p + q for p, q in zip(prefix_lens, row_lens, strict=True)],
            extend_prefix_lens=list(prefix_lens),
            extend_seq_lens=list(row_lens),
            slot_ids=packed_slot_ids,
            req_pool_indices=list(range(len(row_lens))),
            output_shape=out_shape,
            output_dtype=out_dtype,
            extras=packed_extras,
            prefix_slot_ids=packed_prefix_slots,
            rid=batch.batch_id,
        )).reshape(-1)
        if fused_steps is not None:
            plan0, latent0 = prepared[0][0], prepared[0][1]
            final_state = flat.reshape(*latent0.shape)
            return {
                plan0.plan_id: tuple(
                    (ArtifactValue(plan0.operation.outputs[0], final_state),)
                    for _ in range(len(plan0.rows))
                )
            }
        results = {}
        offset = 0
        for plan, latent, *_rest in prepared:
            row_count = len(plan.rows)
            count = row_count * int(latent.numel())
            prediction = flat[offset : offset + count].reshape(row_count, *latent.shape)
            from omni_flow.examples.bagel_pipeline.role_impl.numerical_trace import snapshot
            snapshot("diffusion-prediction", {"prediction": prediction}, scope="diffusion",
                     generation=plan.request_generation.digest, step=int(_rest[0]))
            offset += count
            results[plan.plan_id] = tuple(
                (ArtifactValue(plan.operation.outputs[0], prediction[index]),)
                for index in range(row_count)
            )
        if offset != int(flat.numel()):
            raise ValueError("BAGEL packed output split did not consume every value")
        return results

    batch_forward_async = batch_forward.asynchronous


class BagelDiffusionBackend(DiffusionV2RoleBase):
    """V2-owned BAGEL MoT flow, derived CFG prefixes and paged KV."""

    graph_output_layout = ("", True, "cpu")

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        self._bundle = None
        backend = dict((config or {}).get("backend_params", {}) or {})
        self.model_path = str(backend.get("model_path") or "")
        self._model_class = str((config or {}).get("model_class") or "")
        if not self.model_path:
            raise ValueError("BAGEL diffusion backend requires model_path")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _build_diffusion_orchestrator(self, config):
        params = dict(config.get("llm_backbone_params") or {})
        runtime_config = dict(config.get("runtime") or {})
        max_running = int(params.get("max_running_requests", 4) or 4)
        max_request_batch_size = int(
            runtime_config.get("max_batch_size", 0) or 0
        )
        enable_wait = runtime_config.get("enable_cross_request_batch_wait")
        batch_wait_ms = runtime_config.get("batch_wait_ms")
        initial_batch_wait_ms = runtime_config.get("initial_batch_wait_ms")
        self._bundle = build_paged_sglang_runtime(
            spec=MIGRATION_SPEC, backend_params=params, memory_manager=self.memory_manager,
            numerics_factory=_BagelNumerics,
            weight_identity=f"bagel:{_MANIFEST_DIGEST}", model_path=self.model_path,
            model_class=self._model_class,
            max_running_requests=max_running, max_total_tokens=int(params.get("max_total_tokens", 65_536) or 65_536),
            max_model_batch_rows=max_running * 3,
            max_request_batch_size=max_request_batch_size,
            enable_cross_request_batch_wait=None if enable_wait is None else bool(enable_wait),
            batch_wait_ms=None if batch_wait_ms is None else float(batch_wait_ms),
            initial_batch_wait_ms=None if initial_batch_wait_ms is None else float(initial_batch_wait_ms),
        )
        numerics = getattr(getattr(self._bundle, "adapter", None), "numerics", None)
        if numerics is not None:
            numerics._max_request_batch_size = max(1, max_request_batch_size)
        return self._bundle.orchestrator

    @resource_program
    def _condition_inputs(self, generation, values, prefix_len):
        fields = {
            SEQUENCE_INPUT_IDS_KEY: "joined_input_ids",
            SEQUENCE_INPUT_EMBS_KEY: "joined_emb",
            SEQUENCE_INPUT_HASH_IDS_KEY: "joined_hash_ids",
        }
        return (yield required_async_call(self, "_materialize_diffusion_condition",
            generation, values, prefix_len, fields=fields,
            device=self._bundle.runtime.device))

    _condition_inputs_async = _condition_inputs.asynchronous

    @resource_program
    def _project_diffusion_request(self, meta, values):
        params = _mapping(values.get("diffusion_params"))
        query_rows = _token_rows(values["cond_input_ids"])
        prefix_len = int(_one(values.get("prefix_len", 0)) or 0)
        if prefix_len <= 0:
            raise ValueError("BAGEL requires the LLM-published condition prefix")
        generation = self._new_diffusion_generation(self._meta_key(meta))
        condition = (yield required_async_call(self, "_condition_inputs", generation, values, prefix_len))
        metadata = condition["history_extra_metadata"]
        joined_ids = condition["joined_input_ids"]
        prefix_hashes = condition["prefix_hash_ids"]
        height, width = int(params.get("height", 1024)), int(params.get("width", 1024))
        if height % 16 or width % 16:
            raise ValueError("BAGEL height and width must be divisible by 16")
        token_grid = (height // 16, width // 16)
        graph_values = dict(values)
        graph_values.update({
            "diffusion_params": params, "query_rows": query_rows, "prefix_len": prefix_len,
            **condition, "token_grid": token_grid,
        })
        graph_values.update(project_bagel_request_extras(graph_values))
        # Derive the two local CFG prefix ID sequences now so the canonical
        # request describes the real first-step physical rows.
        namespace, blocks, current_round = _history_layout(metadata, prefix_len)
        del namespace
        source_end = int(current_round["source_end"])
        removed = torch.zeros(prefix_len, dtype=torch.bool)
        for block in blocks:
            removed[int(block["start"]):int(block["end"])] = True
        # History storage retains its leading row dimension.  Canonical branch
        # IDs are one-dimensional token sequences, matching _prepare_layout's
        # flattened condition view and the prefix_len contract.
        flat_joined_ids = joined_ids.detach().cpu().reshape(-1)
        if int(flat_joined_ids.numel()) != prefix_len:
            raise ValueError("BAGEL joined history length does not match prefix_len")
        text_ids = tuple(int(item) for item in flat_joined_ids[:source_end].tolist())
        image_ids = tuple(int(item) for item in flat_joined_ids[~removed].tolist())
        prefix_ref = build_external_prefix_ref(
            model_namespace="bagel",
            generation=generation,
            prefix_length=prefix_len,
            prefix_hashes=prefix_hashes,
            model_revision=_MANIFEST_DIGEST,
            page_size=self._bundle.adapter.numerics.kv_planner.page_size,
            layout_key="mot-kv-layout",
        )
        branches = (
            BranchInput("cond", prefix_mode=PrefixMode.EXTERNAL_KV, dynamic_input_ids=query_rows[0], prefix_ref=prefix_ref),
            BranchInput("text_uncond", prefix_mode=PrefixMode.RECOMPUTE_IDS, full_input_ids=text_ids + query_rows[1], dynamic_input_ids=query_rows[1]),
            BranchInput("image_uncond", prefix_mode=PrefixMode.RECOMPUTE_IDS, full_input_ids=image_ids + query_rows[2], dynamic_input_ids=query_rows[2]),
        )
        requested_steps = int(params.get("num_inference_steps", 50))
        if requested_steps < 2:
            raise ValueError("BAGEL num_inference_steps must be >= 2")
        request = DiffusionRequest(
            generation, MIGRATION_SPEC.model_id, "1", "image_edit" if bool(blocks) else "t2i",
            _MANIFEST_DIGEST, "image_generation", branches,
            DiffusionSamplingParams("flow_euler", requested_steps - 1, int(params.get("seed", 42)), guidance_mode=GuidanceMode.CUSTOM, guidance_scale=float(params.get("cfg_text_scale", 4.0))),
            OutputSpec((OutputProductSpec("latents", OutputModality.IMAGE, (token_grid[0] * token_grid[1], 64), dtype="float32"),)),
            stream=StreamPolicy(),
        )
        self._bundle.adapter.register_graph_values(generation, graph_values)
        return request


    _project_diffusion_request_async = _project_diffusion_request.asynchronous

    @resource_program
    def _project_diffusion_frame(self, meta, frame: OutputFrame):
        values = self._bundle.adapter.graph_values(frame.request_generation)
        height, width = (int(item) * 16 for item in values["token_grid"])
        return (
            yield from publish_single_latent_frame_steps(
                tensor_store=self._bundle.tensor_store,
                meta=meta,
                frame=frame,
                prepared_outputs=self.prepared_graph_outputs(frame.request_generation),
                decode_metadata={"decode_shape": [height, width]},
            )
        )


    _project_diffusion_frame_async = _project_diffusion_frame.asynchronous


__all__ = ["BagelDiffusionBackend", "bagel_cfg_reduce"]
