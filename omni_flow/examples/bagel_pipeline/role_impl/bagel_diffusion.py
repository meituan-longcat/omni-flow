# SPDX-License-Identifier: Apache-2.0
"""BAGEL three-branch flow matching on Diffusion V2."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.diffusion_v2.artifacts import LeaseRef
from omni_flow.compute_flow.diffusion_v2.backends.sglang import PagedKVBranch
from omni_flow.compute_flow.diffusion_v2.backends.torch.cache_dit import (
    build_cache_dit_metadata,
)
from omni_flow.compute_flow.diffusion_v2.backbone.protocol import BackboneForwardResult, BatchedBackboneForwardPlan, ForwardRowPlan
from omni_flow.compute_flow.diffusion_v2.contracts import (
    BranchInput, DiffusionRequest, DiffusionSamplingParams, GuidanceMode,
    OutputModality, OutputProductSpec, OutputSpec, PrefixCacheRef, PrefixMode,
    StreamPolicy,
)
from omni_flow.compute_flow.diffusion_v2.identity import BatchRowKey, FrozenParams, stable_digest
from omni_flow.compute_flow.diffusion_v2.program.interpreter import OperationResult
from omni_flow.compute_flow.diffusion_v2.runtime.admission import ResourceDemand
from omni_flow.compute_flow.diffusion_v2.runtime.batch import BatchRowSpec
from omni_flow.compute_flow.diffusion_v2.runtime.graph_output import (
    build_graph_tensor_reference,
    publish_graph_tensors,
    resolve_single_final_tensor,
    summarize_graph_tensor,
)
from omni_flow.compute_flow.diffusion_v2.runtime.migration_runtime import build_paged_sglang_runtime
from omni_flow.compute_flow.diffusion_v2.runtime.orchestrator import LeafInvocationPlan
from omni_flow.compute_flow.diffusion_v2.runtime.output import OutputFrame
from omni_flow.compute_flow.diffusion_v2.runtime.role import DiffusionV2RoleBase
from omni_flow.compute_flow.diffusion_v2.runtime.state import ArtifactValue
from omni_flow.compute_flow.utils.sglang_custom_mask import (
    FULL_EXTEND_ATTENTION_KEY,
)
from omni_flow.compute_flow.utils.gen_page_ids import HISTORY_INPUT_EMBS_KEY, HISTORY_INPUT_HASH_IDS_KEY, HISTORY_INPUT_IDS_KEY

from .diffusion_v2_adapter import MIGRATION_SPEC, bagel_cfg_reduce, build_bagel_schedule, project_bagel_request_extras


_BRANCH_NAMES = ("cond", "text_uncond", "image_uncond")
_MANIFEST_DIGEST = stable_digest("bagel/diffusion-v2", "1")


def _one(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _mapping(value: Any) -> dict[str, Any]:
    value = _one(value)
    if isinstance(value, str):
        value = json.loads(value)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("BAGEL diffusion_params must be a mapping")
    return dict(value)


def _token_rows(value: Any) -> tuple[tuple[int, ...], ...]:
    value = _one(value)
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("BAGEL dynamic_input_ids is missing")
    if not isinstance(value[0], (list, tuple)):
        value = (value,)
    rows = tuple(tuple(int(token) for token in row) for row in value)
    if len(rows) != 3 or any(not row for row in rows):
        raise ValueError("BAGEL requires three non-empty query rows")
    return rows


def _coalesce(value: Any, *, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(item, torch.Tensor) for item in value):
        return torch.cat(tuple(value), dim=0) if value else torch.empty(0)
    raise TypeError(f"BAGEL history field {name!r} is not tensor-backed")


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
    generator.manual_seed(int(seed)) if int(seed) > 0 else generator.seed()
    return torch.randn((n_tokens, 64), generator=generator, dtype=torch.float32).to(device)


class _BagelNumerics:
    model_id = MIGRATION_SPEC.model_id

    def __init__(self, runtime, kv_planner) -> None:
        self.runtime = runtime
        self.kv_planner = kv_planner
        self._slot_plans: dict[str, Any] = {}
        self._layouts: dict[str, dict[str, Any]] = {}

    def validate_request(self, request, values) -> None:
        if request.model_manifest_digest != _MANIFEST_DIGEST:
            raise ValueError("BAGEL manifest identity mismatch")
        if tuple(branch.branch_id for branch in request.branches) != _BRANCH_NAMES:
            raise ValueError("BAGEL branch identity/order mismatch")
        if int(values["prefix_len"]) != len(values["prefix_hash_ids"]):
            raise ValueError("BAGEL condition prefix hash chain is incomplete")

    def request_parameters(self, request, values):
        del values
        return FrozenParams({"request": {"num_steps": request.sampling.num_steps}})

    def _prepare_layout(self, request, values, latent):
        device = self.runtime.device
        rows = values["query_rows"]
        query_len = len(rows[0])
        if len({len(row) for row in rows}) != 1 or query_len != int(latent.shape[0]) + 2:
            raise ValueError("BAGEL query layout must be start + latent patches + end")
        cond_ids = values["joined_input_ids"].to(device=device, dtype=torch.int32).flatten()
        cond_emb = values["joined_emb"].to(device=device, dtype=torch.bfloat16)
        hidden_size = int(self.runtime.model_config["hidden_size"])
        cond_emb = cond_emb.reshape(int(cond_ids.numel()), hidden_size)
        cond_mask = cond_ids.eq(151654) | cond_ids.eq(151655)
        namespace, blocks, current_round = _history_layout(values["history_extra_metadata"], int(cond_ids.numel()))
        source_end = int(current_round["source_end"])
        if not 0 <= source_end <= int(cond_ids.numel()):
            raise ValueError("BAGEL source_end is outside condition history")
        text_indices = torch.arange(source_end, device=device)
        removed = torch.zeros(int(cond_ids.numel()), device=device, dtype=torch.bool)
        for block in blocks:
            removed[int(block["start"]):int(block["end"])] = True
        image_indices = (~removed).nonzero(as_tuple=False).flatten()
        empty = cond_ids.new_empty((0,))
        prefix_ids = (empty, cond_ids.index_select(0, text_indices), cond_ids.index_select(0, image_indices))
        prefix_embs = (cond_emb.new_empty((0, hidden_size)), cond_emb.index_select(0, text_indices), cond_emb.index_select(0, image_indices))
        prefix_masks = (cond_mask.new_empty((0,)), cond_mask.index_select(0, text_indices), cond_mask.index_select(0, image_indices))
        prefix_lens = tuple(int(item.numel()) for item in prefix_ids)
        text_blocks = [block for block in blocks if int(block["end"]) <= source_end]
        text_positions = _logical_positions(source_end, text_blocks, device)
        text_rope = source_end - sum(int(block["end"]) - int(block["start"]) - 1 for block in text_blocks)
        h_tokens, w_tokens = values["token_grid"]
        latent_positions = _position_ids(
            h_tokens,
            w_tokens,
            int(self.runtime.model_config.get("max_latent_size", 32)),
            device,
        )
        layout = {
            "query_rows": tuple(torch.as_tensor(row, device=device, dtype=torch.int32) for row in rows),
            "prefix_ids": prefix_ids, "prefix_embs": prefix_embs, "prefix_masks": prefix_masks,
            "prefix_lens": prefix_lens, "text_blocks": text_blocks,
            "prefix_positions": (None, text_positions, torch.arange(prefix_lens[2], device=device)),
            "rope_positions": (int(namespace.get("rope_length", cond_ids.numel())), int(text_rope), prefix_lens[2]),
            "grid": values["token_grid"], "latent_positions": latent_positions,
        }
        self._layouts[request.request_generation.digest] = layout
        return layout

    def execute_local(self, request, values, state, context):
        kind = context.operation.kind
        if kind.endswith("normalize_condition"):
            value = dict(values)
        elif kind.endswith("prepare_schedule"):
            value = build_bagel_schedule(request.sampling.num_steps + 1, shift=float(values["timestep_shift"]))
            state.solver_state["schedule"] = value
        elif kind.endswith("prepare_latent"):
            h_tokens, w_tokens = values["token_grid"]
            value = _seeded_initial_noise(h_tokens * w_tokens, request.sampling.seed, self.runtime.device)
            layout = self._prepare_layout(request, values, value)
            query_len = len(values["query_rows"][0])
            prefix_lens = layout["prefix_lens"]
            self._slot_plans[request.request_generation.digest] = self.kv_planner.allocate(
                request.request_generation,
                session_id=request.request_key.session_id,
                branches=(
                    PagedKVBranch("cond", query_len, tuple(values["prefix_hash_ids"])),
                    PagedKVBranch("text_uncond", prefix_lens[1] + query_len),
                    PagedKVBranch("image_uncond", prefix_lens[2] + query_len),
                ),
            )
        elif kind.endswith("guidance_combine"):
            cond, text_uncond, image_uncond = context.inputs[0].value
            schedule = state.solver_state["schedule"]
            sigma = float(schedule.steps[context.iteration_index].sigma)
            low, high = values["cfg_interval"]
            active = sigma > float(low) and sigma <= float(high)
            value = bagel_cfg_reduce(
                cond, text_uncond, image_uncond,
                cfg_text_scale=float(values["cfg_text_scale"]) if active else 1.0,
                cfg_img_scale=float(values["cfg_img_scale"]) if active else 1.0,
                cfg_renorm_min=float(values["cfg_renorm_min"]),
                cfg_renorm_type=str(values["cfg_renorm_type"]),
            )
        elif kind.endswith("solver_step"):
            step = state.solver_state["schedule"].steps[context.iteration_index]
            value = context.input("latent.loop").value.float() + context.input("noise.guided").value.float() * float(step.delta_sigma)
        else:
            raise ValueError(f"unsupported BAGEL V2 operation: {kind}")
        return OperationResult((ArtifactValue(context.operation.outputs[0], value),), context.operation.effects)

    def plan_leaf(self, request, values, state, invocation):
        del state
        step = invocation.context.iteration_index
        layout = self._layouts[request.request_generation.digest]
        query_len = len(values["query_rows"][0])
        prefix_lens = (int(values["prefix_len"]), layout["prefix_lens"][1], layout["prefix_lens"][2])
        current = tuple(query_len + (layout["prefix_lens"][i] if step == 0 and i else 0) for i in range(3))
        visible = tuple(prefix_lens[i] + query_len for i in range(3))
        slot_plan = self._slot_plans[request.request_generation.digest]
        rows, forward_rows = [], []
        for index, branch in enumerate(request.branches):
            key = BatchRowKey(request.request_generation, request.output.primary_product_id, branch.branch_id)
            rows.append(BatchRowSpec(key, current[index], visible[index]))
            forward_rows.append(ForwardRowPlan(key, invocation.context.inputs, slot_plan.row_views[index], FrozenParams({"step_index": step})))
        latent = invocation.context.input("latent.loop").value
        latent_bytes = int(latent.numel() * latent.element_size())
        demand = ResourceDemand(
            current_tokens=sum(current), physical_rows=3,
            shared_page_ids=tuple(view.view_id for view in slot_plan.row_views[0] if view.ranges[0].access.value == "read_only"),
            private_kv_pages=sum(math.ceil(item / self.kv_planner.page_size) for item in current),
            attention_work=sum(a * b for a, b in zip(current, visible)),
            latent_bytes=latent_bytes, workspace_bytes=latent_bytes * 5,
            output_bytes=latent_bytes * 3, estimator="bagel.mot.exact",
        )
        return LeafInvocationPlan(tuple(rows), tuple(forward_rows), demand, FrozenParams({"first_step": step == 0, "query_len": query_len, "prefix_lens": prefix_lens, "token_grid": values["token_grid"]}))

    def consume_leaf_result(self, request, values, state, invocation, result: BackboneForwardResult):
        del request, values, state
        return OperationResult((ArtifactValue(invocation.context.operation.outputs[0], tuple(row.outputs[0].value for row in result.rows)),), invocation.context.operation.effects)

    def preview_value(self, request, values, state, invocation, result):
        del request, values, state, invocation, result
        return None

    def final_value(self, request, values, state):
        del request, values
        return state.artifact("latent.final").value

    def release_request(self, generation):
        self._slot_plans.pop(generation.digest, None)
        self._layouts.pop(generation.digest, None)
        self.kv_planner.release_request(generation)

    def _forward_layout(self, generation, values, latent, step_index):
        layout = self._layouts[generation.digest]
        first = step_index == 0
        query_len = len(values["query_rows"][0])
        n_latent = int(latent.shape[0])
        latent_pos = layout["latent_positions"]
        active_rows, row_lens = [], []
        for index in range(3):
            row = layout["query_rows"][index]
            if first and index:
                row = torch.cat((layout["prefix_ids"][index], row))
            active_rows.append(row)
            row_lens.append(int(row.numel()))
        total = sum(row_lens)
        latent_inputs = torch.zeros((total, 64), device=self.runtime.device, dtype=torch.bfloat16)
        timestep_inputs = torch.zeros((total, 1), device=self.runtime.device, dtype=torch.float32)
        position_inputs = torch.zeros((total, 1), device=self.runtime.device, dtype=torch.long)
        forward_positions = torch.empty((total, 1), device=self.runtime.device, dtype=torch.long)
        attention_blocks = (
            torch.full(
                (total,), -1, device=self.runtime.device, dtype=torch.int64,
            )
            if first
            else None
        )
        condition_embeddings = None
        condition_mask = None
        if first:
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
        schedule = values["schedule"]
        timestep = float(schedule.steps[step_index].sigma)
        latent_bf16 = latent.to(torch.bfloat16)
        offset = 0
        for row_index, row_len in enumerate(row_lens):
            prefix = layout["prefix_lens"][row_index] if first else 0
            query_start, target_start = offset + prefix, offset + prefix + 1
            target_end = target_start + n_latent
            latent_inputs[target_start:target_end] = latent_bf16
            timestep_inputs[target_start:target_end] = timestep
            position_inputs[target_start:target_end, 0] = latent_pos
            target_mask[target_start:target_end] = True
            if first and prefix:
                assert condition_embeddings is not None
                assert condition_mask is not None
                condition_embeddings[offset:query_start] = layout["prefix_embs"][row_index]
                condition_mask[offset:query_start] = layout["prefix_masks"][row_index]
                forward_positions[offset:query_start, 0] = layout["prefix_positions"][row_index]
            forward_positions[query_start:offset + row_len, 0] = layout["rope_positions"][row_index]
            if first and row_index == 1:
                assert attention_blocks is not None
                for block in layout["text_blocks"]:
                    start, end = int(block["start"]), int(block["end"])
                    attention_blocks[offset + start:offset + end] = (start << 32) | end
            if first:
                assert attention_blocks is not None
                attention_blocks[query_start:offset + row_len] = (
                    prefix << 32
                ) | row_len
            offset += row_len
        extras = {
            "bagel_latents": latent_inputs, "bagel_timesteps": timestep_inputs,
            "bagel_latent_position_ids": position_inputs, "bagel_forward_positions": forward_positions,
            "bagel_target_mask": target_mask,
            "custom_mask_required": True,
            FULL_EXTEND_ATTENTION_KEY: not first,
        }
        # Prefix embeddings are consumed only while the two unconditional CFG
        # branches populate their resident KV on the first denoising step.  On
        # later steps the model reads that KV directly, so materializing these
        # hidden-size tensors would be pure allocation and packing overhead.
        if first:
            extras["attention_block_ids"] = attention_blocks
            extras["bagel_condition_embeddings"] = condition_embeddings
            extras["bagel_condition_mask"] = condition_mask
        return active_rows, row_lens, extras

    def batch_forward(self, runtime, batch: BatchedBackboneForwardPlan):
        prepared = []
        for plan in batch.plans:
            inputs = {item.spec.name: item.value for item in plan.rows[0].inputs}
            values, latent = inputs["condition.ready"], inputs["latent.loop"]
            step_index = int(plan.rows[0].metadata["step_index"])
            values = dict(values)
            values["schedule"] = inputs["timestep.schedule"]
            active_rows, row_lens, extras = self._forward_layout(plan.request_generation, values, latent, step_index)
            layout = self._layouts[plan.request_generation.digest]
            slot_plan = self._slot_plans[plan.request_generation.digest]
            query_len = len(values["query_rows"][0])
            cond_prefix = int(values["prefix_len"])
            private_lengths = (query_len, layout["prefix_lens"][1] + query_len, layout["prefix_lens"][2] + query_len)
            offsets = (0, private_lengths[0], private_lengths[0] + private_lengths[1])
            if step_index == 0:
                slot_ids = slot_plan.slot_ids
                prefix_lens = [cond_prefix, 0, 0]
                prefix_slots = slot_plan.prefix_slot_ids
            else:
                slot_ids = torch.cat(tuple(slot_plan.slot_ids[offsets[i] + private_lengths[i] - query_len:offsets[i] + private_lengths[i]] for i in range(3)))
                prefix_lens = [cond_prefix, layout["prefix_lens"][1], layout["prefix_lens"][2]]
                prefix_parts = []
                if cond_prefix:
                    prefix_parts.append(slot_plan.prefix_slot_ids)
                for index in (1, 2):
                    length = layout["prefix_lens"][index]
                    prefix_parts.append(slot_plan.slot_ids[offsets[index]:offsets[index] + length])
                prefix_slots = torch.cat(prefix_parts) if prefix_parts else None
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
            # torch.cat always copies, even for one tensor.  The singleton path
            # is latency-sensitive and can pass its already-contiguous extras
            # straight through to the backend.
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
        if len(prepared) == 1:
            plan, _latent, step, schedule = prepared[0][:4]
            packed_extras.update(
                build_cache_dit_metadata(
                    runtime,
                    state_key=f"{plan.request_generation.digest}:cfg",
                    step_index=step,
                    release_after_forward=step + 1 >= len(schedule.steps),
                )
            )
        input_rows = tuple(row for item in prepared for row in item[4])
        row_lens = tuple(length for item in prepared for length in item[5])
        prefix_lens = tuple(length for item in prepared for length in item[6])
        prefix_parts = tuple(
            item[8] for item in prepared if item[8] is not None
        )
        flat = runtime.forward(
            input_ids=torch.cat(input_rows),
            seq_lens=[p + q for p, q in zip(prefix_lens, row_lens, strict=True)],
            extend_prefix_lens=list(prefix_lens),
            extend_seq_lens=list(row_lens),
            slot_ids=torch.cat(tuple(item[7] for item in prepared)),
            req_pool_indices=list(range(3 * len(prepared))),
            output_shape=[
                sum(3 * int(item[1].numel()) for item in prepared),
                1,
            ],
            output_dtype=torch.bfloat16,
            extras=packed_extras,
            prefix_slot_ids=(torch.cat(prefix_parts) if prefix_parts else None),
            rid=batch.batch_id,
        ).reshape(-1)
        results = {}
        offset = 0
        for plan, latent, *_rest in prepared:
            count = 3 * int(latent.numel())
            prediction = flat[offset : offset + count].reshape(3, *latent.shape)
            offset += count
            results[plan.plan_id] = tuple(
                (ArtifactValue(plan.operation.outputs[0], prediction[index]),)
                for index in range(3)
            )
        if offset != int(flat.numel()):
            raise ValueError("BAGEL packed output split did not consume every value")
        return results


class BagelDiffusionBackend(DiffusionV2RoleBase):
    """V2-owned BAGEL MoT flow, derived CFG prefixes and paged KV."""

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
        self._bundle = build_paged_sglang_runtime(
            spec=MIGRATION_SPEC, backend_params=params, memory_manager=self.memory_manager,
            numerics_factory=_BagelNumerics,
            weight_identity=f"bagel:{_MANIFEST_DIGEST}", model_path=self.model_path,
            model_class=self._model_class,
            max_running_requests=max_running, max_total_tokens=int(params.get("max_total_tokens", 65_536) or 65_536),
            max_model_batch_rows=max_running * 3,
            max_request_batch_size=max_request_batch_size,
        )
        return self._bundle.orchestrator

    def _read_history(self, generation, prefix_len):
        owner = f"diffusion-v2-history/{generation.digest}"
        plan = self.memory_manager.get_history_plan_strict(generation.request_key.session_id, start_len=0, end_len=prefix_len)
        plan.require_end(prefix_len)
        try:
            snapshot = self.memory_manager.read_history_snapshot(
                plan, (HISTORY_INPUT_IDS_KEY, HISTORY_INPUT_EMBS_KEY, HISTORY_INPUT_HASH_IDS_KEY),
                req_id=owner,
            )
            ids = _coalesce(snapshot.field(HISTORY_INPUT_IDS_KEY), name=HISTORY_INPUT_IDS_KEY).to(device=self._bundle.runtime.device, dtype=torch.int32).clone()
            embeds = _coalesce(snapshot.field(HISTORY_INPUT_EMBS_KEY), name=HISTORY_INPUT_EMBS_KEY).to(device=self._bundle.runtime.device, dtype=torch.bfloat16).clone()
            hashes = tuple(int(item) for item in _coalesce(snapshot.field(HISTORY_INPUT_HASH_IDS_KEY), name=HISTORY_INPUT_HASH_IDS_KEY).detach().cpu().reshape(-1).tolist())
            return ids, embeds, hashes, dict(snapshot.extra_metadata)
        finally:
            if plan.row_count:
                self.memory_manager.release_tmp_cache(owner, generation.request_key.session_id)

    def _project_diffusion_request(self, meta, values):
        params = _mapping(values.get("diffusion_params"))
        query_rows = _token_rows(values["cond_input_ids"])
        prefix_len = int(_one(values.get("prefix_len", 0)) or 0)
        if prefix_len <= 0:
            raise ValueError("BAGEL requires the LLM-published condition prefix")
        generation = self._new_diffusion_generation(self._meta_key(meta))
        joined_ids, joined_emb, prefix_hashes, metadata = self._read_history(generation, prefix_len)
        height, width = int(params.get("height", 1024)), int(params.get("width", 1024))
        if height % 16 or width % 16:
            raise ValueError("BAGEL height and width must be divisible by 16")
        token_grid = (height // 16, width // 16)
        graph_values = dict(values)
        graph_values.update({
            "diffusion_params": params, "query_rows": query_rows, "prefix_len": prefix_len,
            "prefix_hash_ids": prefix_hashes, "joined_input_ids": joined_ids, "joined_emb": joined_emb,
            "history_extra_metadata": metadata, "token_grid": token_grid,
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
        layout = stable_digest("bagel/mot-kv-layout", "1")
        prefix_ref = PrefixCacheRef(
            cache_id=f"bagel-prefix:{generation.digest}", owner=generation, branch_id="cond", prefix_length=prefix_len,
            content_digest=stable_digest("bagel/prefix", prefix_hashes), prefix_token_ids_digest=stable_digest("bagel/prefix-hash-chain", prefix_hashes),
            semantic_layout_digest=layout, source_layout_digest=layout, source_topology_digest=stable_digest("bagel/topology", "1"),
            component_identity_digest=stable_digest("bagel/backbone", "1"), model_revision=_MANIFEST_DIGEST,
            tokenizer_digest=stable_digest("bagel/tokenizer", "1"), base_weight_epoch=0, adapter_version="1", quantization_identity="none", kv_generation=0,
            page_size=self._bundle.adapter.numerics.kv_planner.page_size, commit_rule_version="omniflow-page-hash-v1",
            lease=LeaseRef(f"bagel-prefix/{generation.digest}", generation.generation, "global-parameter"),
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

    def _project_diffusion_frame(self, meta, frame: OutputFrame):
        _handle, latent = resolve_single_final_tensor(
            self._bundle.tensor_store, frame
        )
        summary = summarize_graph_tensor(latent)
        shared, shapes = publish_graph_tensors(self.memory_manager, session_id=meta.session_id, request_id=meta.gc_id, tensors={"latents": latent})
        values = self._bundle.adapter.graph_values(frame.request_generation)
        height, width = (int(item) * 16 for item in values["token_grid"])
        latent_handle = build_graph_tensor_reference(
            session_id=meta.session_id,
            request_id=meta.gc_id,
            shared=shared,
            shapes=shapes,
        )
        return {
            "latent_handle": json.dumps(latent_handle, ensure_ascii=False),
            "latents_summary": json.dumps(summary, ensure_ascii=False),
            "decode_metadata_json": json.dumps({"decode_shape": [height, width]}), **shared,
        }


__all__ = ["BagelDiffusionBackend", "bagel_cfg_reduce"]
