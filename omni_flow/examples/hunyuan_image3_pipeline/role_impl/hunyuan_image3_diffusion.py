# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 generation on the stage-free Diffusion V2 runtime."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program
from omni_flow.utils.native_runtime.calls import adapter_call

from omni_flow.data_flow.client.protocol.sequence import sequence_io, history_views_async

import json
import math
from collections.abc import Mapping
from typing import Any

import torch

from omni_flow.compute_flow.diffusion.backends.sglang import PagedKVBranch
from omni_flow.compute_flow.diffusion.backends.torch.cache_dit import (
    CACHE_DIT_METADATA_KEY,
    build_batched_cache_dit_metadata,
    build_cache_dit_metadata,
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
    RequestGeneration,
    stable_digest,
)
from omni_flow.compute_flow.diffusion.program.interpreter import (
    OperationContext,
    OperationResult,
)
from omni_flow.compute_flow.diffusion.runtime.admission import ResourceDemand
from omni_flow.compute_flow.diffusion.runtime.batch import BatchRowSpec
from omni_flow.compute_flow.diffusion.runtime.graph_output import (
    publish_single_latent_frame_steps,
)
from omni_flow.compute_flow.diffusion.runtime.migration_adapter import (
    PagedSglangModelNumericsBase,
)
from omni_flow.compute_flow.diffusion.runtime.migration_runtime import (
    build_external_prefix_ref,
    build_paged_sglang_runtime,
)
from omni_flow.compute_flow.diffusion.runtime.request_utils import (
    as_int_tuple,
    as_json_mapping,
    unwrap_single,
)
from omni_flow.compute_flow.diffusion.runtime.orchestrator import LeafInvocationPlan
from omni_flow.compute_flow.diffusion.runtime.output import OutputFrame
from omni_flow.compute_flow.diffusion.runtime.role import DiffusionV2RoleBase
from omni_flow.compute_flow.diffusion.runtime.state import ArtifactValue
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_HASH_IDS_KEY
from omni_flow.data_flow.client.types import ACCELERATOR_REPLICAS_DEVICE

from .diffusion_v2_adapter import (
    MIGRATION_SPEC,
    build_hunyuan_scheduler,
    combine_hunyuan_guidance,
    project_hunyuan_request_extras,
)


_MANIFEST_DIGEST = stable_digest("hunyuan-image3/diffusion-v2", "1")


_one = unwrap_single


def _mapping(value: Any) -> dict[str, Any]:
    return as_json_mapping(value, field_name="Hunyuan diffusion_params")


def _integer_row(value: Any, *, select_first: bool = False) -> tuple[int, ...]:
    raw = unwrap_single(value)
    if raw is None:
        raise ValueError("Hunyuan input IDs must be a sequence")
    if isinstance(raw, str):
        raw = json.loads(raw)
    if (
        not select_first
        and isinstance(raw, (list, tuple))
        and len(raw) > 1
        and isinstance(raw[0], (list, tuple))
    ):
        raise ValueError("Hunyuan input IDs contain multiple token rows")
    return as_int_tuple(raw, select_first=select_first, field_name="Hunyuan input IDs")


def _tensor_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


class _HunyuanImage3Numerics(PagedSglangModelNumericsBase):
    model_id = MIGRATION_SPEC.model_id

    def __init__(
        self,
        runtime,
        kv_planner,
        *,
        image_token_id: int = 128006,
        ragged_physical_batching: bool = False,
        cfg_physical_batching: bool = True,
    ) -> None:
        super().__init__(runtime, kv_planner)
        self.image_token_id = int(image_token_id)
        self.ragged_physical_batching = bool(ragged_physical_batching)
        self.cfg_physical_batching = bool(cfg_physical_batching)

    def validate_request(self, request, graph_values) -> None:
        if request.model_manifest_digest != _MANIFEST_DIGEST:
            raise ValueError("HunyuanImage-3 manifest identity mismatch")
        params = graph_values["diffusion_params"]
        cfg_distilled = bool(params.get("cfg_distilled", False))
        do_cfg = float(params.get("guidance_scale", 1.0)) > 1 and not cfg_distilled
        if len(request.branches) != (2 if do_cfg else 1):
            raise ValueError("HunyuanImage-3 CFG row contract is inconsistent")
        if int(graph_values["prefix_len"]) != len(graph_values["prefix_hash_ids"]):
            raise ValueError("HunyuanImage-3 prefix hash chain is incomplete")

    def request_parameters(self, request, graph_values):
        del graph_values
        return FrozenParams({"request": {"num_steps": request.sampling.num_steps}})

    def _split_full_row(self, row, dynamic: int, patches: int):
        if len(row) < dynamic:
            raise ValueError("Hunyuan denoise row is shorter than meta + image patches")
        positions = [
            index for index, token in enumerate(row) if token == self.image_token_id
        ]
        if len(positions) < patches:
            raise ValueError("Hunyuan generated image patch block is incomplete")
        start = positions[-patches] - (dynamic - patches)
        if start < 0:
            raise ValueError("Hunyuan dynamic image block has an invalid start")
        full = tuple(row[: start + dynamic])
        return tuple(full[:start]), tuple(full[start:])

    def _layout(self, graph_values, latent):
        params = graph_values["diffusion_params"]
        n_meta = 1 + int(bool(params.get("cfg_distilled", False)))
        patches = int(latent.shape[-2] * latent.shape[-1])
        dynamic = n_meta + patches
        prefix_len = int(graph_values["prefix_len"])
        cond = graph_values["cond_input_ids"]
        if prefix_len:
            if len(cond) != dynamic:
                raise ValueError("prefixed Hunyuan cond row must be the dynamic suffix")
            result = [
                {
                    "branch_id": "cond",
                    "suffix_ids": tuple(cond),
                    "prefix_len": prefix_len,
                    "private_prefix_ids": (),
                }
            ]
        else:
            private, suffix = self._split_full_row(cond, dynamic, patches)
            result = [
                {
                    "branch_id": "cond",
                    "suffix_ids": suffix,
                    "prefix_len": len(private),
                    "private_prefix_ids": private,
                }
            ]
        if len(graph_values["branches"]) == 2:
            private, suffix = self._split_full_row(
                graph_values["uncond_input_ids"], dynamic, patches
            )
            result.append(
                {
                    "branch_id": "uncond",
                    "suffix_ids": suffix,
                    "prefix_len": len(private),
                    "private_prefix_ids": private,
                }
            )
        return tuple(result), n_meta, patches

    def _forward_workspace_bounds(self, values, layouts, latent, plan):
        from omni_flow.data_flow.client.forward.workspace import dense_layout_capacity
        inputs = []
        for row in layouts:
            # Cover cold private-prefix + suffix and warm prefix references.
            tokens = len(row["private_prefix_ids"]) + len(row["suffix_ids"])
            inputs.extend([((tokens,), torch.int32), ((tokens,), plan.slot_ids.dtype),
                ((row["prefix_len"],), plan.slot_ids.dtype),
                (tuple(latent.shape), torch.bfloat16), ((1,), torch.float32),
                ((tokens,), torch.int64)])
            if bool(values["diffusion_params"].get("cfg_distilled", False)):
                inputs.append(((1,), torch.bfloat16))
            # Source-image cold rows also carry each original VAE/ViT tensor.
            def include(value):
                if isinstance(value, torch.Tensor):
                    span = 0 if value.numel() == 0 else 1 + sum(
                        (size - 1) * stride for size, stride in zip(value.shape, value.stride(), strict=True))
                    inputs.append(((span,), value.dtype))
                elif isinstance(value, (tuple, list)):
                    for item in value:
                        include(item)
            for name in ("image_embeds", "vae_latents", "vae_spatial_shapes", "vit_spatial_shapes"):
                include(values.get(name))
        return dense_layout_capacity(inputs), dense_layout_capacity([
            ((len(layouts) * latent.numel(), 1), torch.bfloat16)])

    @resource_program
    def execute_local(self, request, graph_values, state, context):
        kind = context.operation.kind
        if kind.endswith("normalize_condition"):
            value = dict(graph_values)
        elif kind.endswith("prepare_schedule"):
            value = build_hunyuan_scheduler(request.sampling.num_steps)
            value.set_timesteps(request.sampling.num_steps, device=self.runtime.device)
            state.solver_state["scheduler"] = value
        elif kind.endswith("prepare_latent"):
            params = graph_values["diffusion_params"]
            height, width = int(params.get("height", 1024)), int(
                params.get("width", 1024)
            )
            latent_h = int(params.get("token_height") or max(1, height // 16))
            latent_w = int(params.get("token_width") or max(1, width // 16))
            channels = int(params.get("latent_channels", 32))
            generator = torch.Generator(device=self.runtime.device).manual_seed(
                request.sampling.seed
            )
            value = torch.randn(
                (1, channels, latent_h, latent_w),
                generator=generator,
                device=self.runtime.device,
                dtype=torch.bfloat16,
            )
            layouts, _n_meta, _patches = self._layout(graph_values, value)
            self._slot_plans[request.request_generation.digest] = (
                (yield adapter_call(self.kv_planner, "allocate",
                    request.request_generation,
                    session_id=request.request_key.session_id,
                    branches=tuple(
                        PagedKVBranch(
                            row["branch_id"],
                            len(row["suffix_ids"]),
                            (
                                tuple(graph_values["prefix_hash_ids"])
                                if row["prefix_len"] and not row["private_prefix_ids"]
                                else ()
                            ),
                            private_prefix_tokens=len(row["private_prefix_ids"]),
                        )
                        for row in layouts
                    ),
                ))
            )
            slot_plan = self._slot_plans[request.request_generation.digest]
            input_bytes, output_bytes = self._forward_workspace_bounds(graph_values, layouts, value, slot_plan)
            yield adapter_call(self.kv_planner, "prepare_workspace",
                request.request_generation, self.runtime, input_bytes, output_bytes, slot_plan)
        elif kind.endswith("guidance_combine"):
            predictions = torch.cat(tuple(context.inputs[0].value), dim=0)
            params = graph_values["diffusion_params"]
            value = combine_hunyuan_guidance(
                predictions,
                guidance_scale=float(params.get("guidance_scale", 1.0)),
                cfg_distilled=bool(params.get("cfg_distilled", False)),
            )
        elif kind.endswith("solver_step"):
            scheduler = state.solver_state["scheduler"]
            timestep = scheduler.timesteps[context.iteration_index]
            value = scheduler.step(
                context.input("noise.guided").value,
                timestep,
                context.input("latent.loop").value.float(),
                return_dict=False,
            )[0].to(torch.bfloat16)
        else:
            raise ValueError(f"unsupported HunyuanImage-3 V2 operation: {kind}")
        return OperationResult(
            (ArtifactValue(context.operation.outputs[0], value),),
            context.operation.effects,
        )


    execute_local_async = execute_local.asynchronous


    def plan_leaf(self, request, graph_values, state, invocation):
        del state
        latent = invocation.context.input("latent.loop").value
        layouts, _n_meta, _patches = self._layout(graph_values, latent)
        slot_plan = self._slot_plans[request.request_generation.digest]
        rows, forward_rows = [], []
        for index, row in enumerate(layouts):
            branch_id = row["branch_id"]
            current = len(row["suffix_ids"])
            if invocation.context.iteration_index == 0 and row["private_prefix_ids"]:
                current += len(row["private_prefix_ids"])
            key = BatchRowKey(
                request.request_generation,
                request.output.primary_product_id,
                branch_id,
            )
            rows.append(
                BatchRowSpec(
                    key,
                    current,
                    row["prefix_len"] + len(row["suffix_ids"]),
                )
            )
            forward_rows.append(
                ForwardRowPlan(
                    key,
                    invocation.context.inputs,
                    slot_plan.row_views[index],
                    FrozenParams({"step_index": invocation.context.iteration_index}),
                )
            )
        current = tuple(item.current_tokens for item in rows)
        visible = tuple(item.visible_tokens for item in rows)
        latent_bytes = int(latent.numel() * latent.element_size())
        demand = ResourceDemand(
            current_tokens=sum(current),
            physical_rows=len(rows),
            shared_page_ids=tuple(
                view.view_id
                for views in slot_plan.row_views
                for view in views
                if view.ranges[0].access.value == "read_only"
            ),
            private_kv_pages=sum(
                math.ceil(tokens / self.kv_planner.page_size) for tokens in current
            ),
            attention_work=sum(a * b for a, b in zip(current, visible)),
            latent_bytes=latent_bytes,
            workspace_bytes=latent_bytes * (3 + len(rows)),
            output_bytes=latent_bytes,
            estimator="hunyuan_image3.dit.exact",
        )
        compatibility = {"latent_shape": tuple(latent.shape)}
        if not self.ragged_physical_batching:
            compatibility.update(
                {
                    "row_lengths": current,
                    "prefix_lengths": tuple(item["prefix_len"] for item in layouts),
                }
            )
        return LeafInvocationPlan(
            tuple(rows),
            tuple(forward_rows),
            demand,
            FrozenParams(compatibility),
        )

    @staticmethod
    def _attention_blocks(
        ids,
        patches,
        device,
        *,
        image_token_id=128006,
        vae_lengths=(),
        vit_lengths=(),
    ):
        """Build the official causal + per-image full-attention layout.

        The generated image occupies the final ``patches`` rows of the
        diffusion input.  A recomputed TI2I CFG row additionally contains one
        source-image span per conditioning image, laid out as
        ``VAE <joint_img_sep> ViT``.  HunyuanImage-3's official
        ``prepare_full_attn_slices`` marks every complete joint span (including
        its separator) as bidirectional.  Marking only the generated image
        makes the unconditional CFG branch numerically different from the
        prefix-backed conditional branch and becomes catastrophic as more
        source images are added.
        """
        count, start = len(ids), len(ids) - patches
        if start < 0:
            raise ValueError(
                f"Hunyuan attention layout has patches={patches} > tokens={count}"
            )
        values = torch.full((count,), -1, dtype=torch.int64, device=device)
        values[start:] = (start << 32) | count

        vae_lengths = tuple(int(value) for value in vae_lengths)
        vit_lengths = tuple(int(value) for value in vit_lengths)
        if vae_lengths or vit_lengths:
            if len(vae_lengths) != len(vit_lengths):
                raise ValueError(
                    "Hunyuan joint attention requires paired VAE/ViT lengths: "
                    f"vae={vae_lengths} vit={vit_lengths}"
                )
            image_positions = [
                index
                for index, token in enumerate(ids[:start])
                if int(token) == int(image_token_id)
            ]
            expected = sum(vae_lengths) + sum(vit_lengths)
            if len(image_positions) != expected:
                raise ValueError(
                    "Hunyuan source-image token count does not match encoder "
                    f"lengths: tokens={len(image_positions)} expected={expected} "
                    f"vae={vae_lengths} vit={vit_lengths}"
                )
            cursor = 0
            for vae_len, vit_len in zip(vae_lengths, vit_lengths):
                if vae_len <= 0 or vit_len <= 0:
                    raise ValueError(
                        "Hunyuan joint source image requires non-empty VAE and "
                        f"ViT blocks, got vae={vae_len} vit={vit_len}"
                    )
                block_positions = image_positions[cursor : cursor + vae_len + vit_len]
                cursor += vae_len + vit_len
                block_start = block_positions[0]
                block_end = block_positions[-1] + 1
                # The only non-image row inside a joint block is the fixed
                # separator.  Fail fast if tokenization/layout drifted instead
                # of silently applying a wrong dense attention region.
                if block_end - block_start != vae_len + 1 + vit_len:
                    raise ValueError(
                        "Hunyuan joint source-image span is not "
                        "VAE+separator+ViT: "
                        f"span=[{block_start},{block_end}) vae={vae_len} "
                        f"vit={vit_len}"
                    )
                block_id = (block_start << 32) | block_end
                values[block_start:block_end] = block_id
        return values

    def _extras(
        self,
        graph_values,
        latent,
        timestep,
        step_index,
        ids,
        prefix_len,
        *,
        cache_metadata,
    ):
        params = graph_values["diffusion_params"]
        vae_values = _tensor_list(graph_values.get("vae_latents"))
        vit_values = _tensor_list(graph_values.get("image_embeds"))
        # Suffix-only replays read source-image blocks from resident or private
        # prefix KV. Source block ids are needed only by the first full-row
        # materialization; later steps describe the generated block alone.
        attention_vae_lengths = (
            () if prefix_len else tuple(int(item.shape[0]) for item in vae_values)
        )
        attention_vit_lengths = (
            () if prefix_len else tuple(int(item.shape[0]) for item in vit_values)
        )
        source_payload_required = not prefix_len and sum(
            int(token) == self.image_token_id for token in ids
        ) > int(latent.shape[-2] * latent.shape[-1])
        extras = {
            "images": latent.to(torch.bfloat16),
            "timesteps": torch.as_tensor(
                [float(timestep)], dtype=torch.float32, device=latent.device
            ),
            "first_step": step_index == 0,
            "attention_block_ids": self._attention_blocks(
                ids,
                int(latent.shape[-2] * latent.shape[-1]),
                latent.device,
                image_token_id=self.image_token_id,
                vae_lengths=attention_vae_lengths,
                vit_lengths=attention_vit_lengths,
            ),
        }
        extras.update(cache_metadata)
        if prefix_len:
            extras["pos_offset"] = [prefix_len]
        if bool(params.get("cfg_distilled", False)):
            extras["guidance"] = torch.as_tensor(
                [1000.0 * float(params.get("guidance_scale", 1.0))],
                dtype=torch.bfloat16,
                device=latent.device,
            )
        if source_payload_required:
            for name, values in (
                ("image_embeds", vit_values),
                ("vae_latents", vae_values),
            ):
                if values:
                    extras[name] = [
                        (
                            item.to(device=latent.device, non_blocking=True)
                            if isinstance(item, torch.Tensor)
                            else item
                        )
                        for item in values
                    ]
            for name in ("vae_spatial_shapes", "vit_spatial_shapes"):
                value = graph_values.get(name)
                if isinstance(value, torch.Tensor):
                    value = value.to(device=latent.device, non_blocking=True)
                if value is not None:
                    extras[name] = value
            extras["private_source_payload"] = True
        return extras

    @resource_program
    def batch_forward(self, runtime, batch: BatchedBackboneForwardPlan):
        prepared = []
        for plan in batch.plans:
            inputs = {item.spec.name: item.value for item in plan.rows[0].inputs}
            graph_values, latent = inputs["condition.ready"], inputs["latent.loop"]
            scheduler = inputs["timestep.schedule"]
            step_index = int(plan.rows[0].metadata["step_index"])
            timestep = scheduler.timesteps[step_index]
            layouts, _n_meta, _patches = self._layout(graph_values, latent)
            # vLLM-Omni evaluates the positive and negative CFG branches as
            # physical rows in one model forward. Keep source-image TI2I on
            # its exact branch-local path: its private payload is injected by
            # a request-specific cold prefill and is not yet batchable.
            cfg_physical_batching = (
                getattr(self, "cfg_physical_batching", False)
                and len(layouts) > 1
                and not _tensor_list(graph_values.get("vae_latents"))
            )
            slot_plan = self._slot_plans[plan.request_generation.digest]
            slot_offset = 0
            rows = []
            for index, row in enumerate(layouts):
                suffix_ids = row["suffix_ids"]
                token_count = len(suffix_ids)
                query_slots = slot_plan.slot_ids[
                    slot_offset : slot_offset + token_count
                ]
                private_prefix = row["private_prefix_ids"]
                prefix_len = row["prefix_len"]
                prefix_slots = slot_plan.row_prefix_slot_ids[index]
                if prefix_len and prefix_slots is None:
                    raise ValueError("Hunyuan prefix slots are missing")
                if step_index == 0 and private_prefix:
                    ids = private_prefix + suffix_ids
                    slots = torch.cat((prefix_slots, query_slots))
                    active_prefix_len = 0
                    active_prefix_slots = None
                else:
                    ids = suffix_ids
                    slots = query_slots
                    active_prefix_len = prefix_len
                    active_prefix_slots = prefix_slots
                rows.append(
                    {
                        "branch_id": row["branch_id"],
                        "ids": ids,
                        "slots": slots,
                        "prefix_len": active_prefix_len,
                        "prefix_slots": active_prefix_slots,
                        "private_first": bool(step_index == 0 and private_prefix),
                        "extras": self._extras(
                            graph_values,
                            latent,
                            timestep,
                            step_index,
                            ids,
                            active_prefix_len,
                            cache_metadata=build_cache_dit_metadata(
                                runtime,
                                state_key=(
                                    f"{plan.request_generation.digest}:cfg"
                                    if cfg_physical_batching
                                    else (
                                        f"{plan.request_generation.digest}:"
                                        f"{row['branch_id']}"
                                    )
                                ),
                                step_index=step_index,
                                release_after_forward=(
                                    step_index + 1 >= len(scheduler.timesteps)
                                ),
                            ),
                        ),
                    }
                )
                slot_offset += token_count
            prepared.append(
                {
                    "plan": plan,
                    "latent": latent,
                    "slot_plan": slot_plan,
                    "rows": rows,
                    "cfg_physical_batching": cfg_physical_batching,
                }
            )

        results_by_plan = {
            item["plan"].plan_id: [None] * len(item["rows"]) for item in prepared
        }
        dispatch_groups = []
        legacy_items = []
        for item in prepared:
            if item["cfg_physical_batching"]:
                dispatch_groups.append(
                    [
                        (item, row, row_index)
                        for row_index, row in enumerate(item["rows"])
                    ]
                )
            else:
                legacy_items.append(item)

        # Preserve the existing mixed-request grouping for single-branch and
        # source-image requests. CFG packing is deliberately request-local so
        # its Cache-DiT feature state remains stable across denoise steps.
        max_rows = max((len(item["rows"]) for item in legacy_items), default=0)
        for row_index in range(max_rows):
            records = [
                (item, item["rows"][row_index], row_index)
                for item in legacy_items
                if row_index < len(item["rows"])
            ]
            groups = []
            for item, row, result_index in records:
                key = (
                    (
                        0
                        if getattr(self, "ragged_physical_batching", False)
                        else len(row["ids"])
                    ),
                    tuple(item["latent"].shape),
                    id(item) if row["extras"].get("private_source_payload") else 0,
                )
                group = next(
                    (value for group_key, value in groups if group_key == key),
                    None,
                )
                if group is None:
                    group = []
                    groups.append((key, group))
                group.append((item, row, result_index))
            dispatch_groups.extend(group for _key, group in groups)

        for group_index, group in enumerate(dispatch_groups):
            extras = {
                "images": torch.cat(
                    tuple(row["extras"]["images"] for item, row, _ in group),
                    dim=0,
                ),
                "timesteps": torch.cat(
                    tuple(row["extras"]["timesteps"] for item, row, _ in group),
                    dim=0,
                ),
                "attention_block_ids": torch.cat(
                    tuple(
                        row["extras"]["attention_block_ids"] for item, row, _ in group
                    )
                ),
                "first_step": any(
                    bool(row["extras"].get("first_step", False))
                    for item, row, _ in group
                ),
            }
            offsets = [
                int(row["extras"].get("pos_offset", [0])[0]) for item, row, _ in group
            ]
            if any(offsets):
                extras["pos_offset"] = offsets
            if all("guidance" in row["extras"] for item, row, _ in group):
                extras["guidance"] = torch.cat(
                    tuple(row["extras"]["guidance"] for item, row, _ in group)
                )
            cache_metadata = [
                row["extras"].get(CACHE_DIT_METADATA_KEY) for item, row, _ in group
            ]
            if any(value is not None for value in cache_metadata):
                if any(value is None for value in cache_metadata):
                    raise ValueError(
                        "packed Hunyuan rows have incompatible Cache-DiT state"
                    )
                if all(value == cache_metadata[0] for value in cache_metadata):
                    extras[CACHE_DIT_METADATA_KEY] = cache_metadata[0]
                else:
                    # Merge per-request Cache-DiT descriptors into the shared
                    # batched ABI so heterogeneous/multi-request physical groups
                    # keep independent request-local DBCache states.
                    batched_entries = []
                    for (item, row, _), meta_entry in zip(
                        group, cache_metadata, strict=True
                    ):
                        batched_entries.append(
                            {
                                "state_key": meta_entry["state_key"],
                                "token_count": len(row["ids"]),
                                "step_index": int(meta_entry["step_index"]),
                                "release_after_forward": bool(
                                    meta_entry.get("release_after_forward", False)
                                ),
                                "force_refresh": bool(
                                    meta_entry.get("force_refresh", False)
                                ),
                            }
                        )
                    extras.update(
                        build_batched_cache_dit_metadata(runtime, batched_entries)
                    )
            if len(group) == 1:
                extras.update(
                    {
                        key: value
                        for key, value in group[0][1]["extras"].items()
                        if key not in extras
                    }
                )
            prefix_parts = tuple(
                row["prefix_slots"]
                for item, row, _ in group
                if row["prefix_slots"] is not None
            )
            sample_latent = group[0][0]["latent"]
            prediction = (yield adapter_call(self.kv_planner, "forward",
                [item["slot_plan"] for item, _row, _index in group], runtime.forward_async,
                input_ids=torch.cat(
                    tuple(
                        torch.as_tensor(
                            row["ids"],
                            dtype=torch.int32,
                            device=runtime.device,
                        )
                        for item, row, _ in group
                    )
                ),
                seq_lens=[
                    int(row["prefix_len"]) + len(row["ids"]) for item, row, _ in group
                ],
                extend_prefix_lens=[int(row["prefix_len"]) for item, row, _ in group],
                extend_seq_lens=[len(row["ids"]) for item, row, _ in group],
                slot_ids=torch.cat(tuple(row["slots"] for item, row, _ in group)),
                req_pool_indices=list(range(len(group))),
                output_shape=[len(group) * sample_latent.numel(), 1],
                output_dtype=torch.bfloat16,
                extras=extras,
                input_embeds=None,
                prefix_slot_ids=(torch.cat(prefix_parts) if prefix_parts else None),
                rid=f"{batch.batch_id}:physical-{group_index}",
            )).reshape(len(group), *sample_latent.shape)
            for prediction_index, (item, row, result_index) in enumerate(group):
                if row["private_first"]:
                    self.kv_planner.acknowledge_private_prefix_materialized(
                        item["slot_plan"], row["branch_id"]
                    )
                results_by_plan[item["plan"].plan_id][result_index] = ArtifactValue(
                    item["plan"].operation.outputs[0], prediction[prediction_index]
                )
        results = {}
        for item in prepared:
            outputs = results_by_plan[item["plan"].plan_id]
            if any(value is None for value in outputs):
                raise ValueError("Hunyuan packed batch left an output unresolved")
            results[item["plan"].plan_id] = tuple((value,) for value in outputs)
        return results

    batch_forward_async = batch_forward.asynchronous


class HunyuanImage3DiffusionBackend(DiffusionV2RoleBase):
    """V2-owned Hunyuan DiT scheduling, paged KV and graph publication."""

    graph_output_layout = ("", True, ACCELERATOR_REPLICAS_DEVICE)

    def __init__(self, name: str, graph_path: str, config: dict, **kwargs) -> None:
        self._bundle = None
        backend = dict((config or {}).get("backend_params", {}) or {})
        self.model_path = str(backend.get("model_path") or "")
        if not self.model_path:
            raise ValueError("HunyuanImage-3 diffusion backend requires model_path")
        self._model_class = str((config or {}).get("model_class") or "")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)

    def _build_diffusion_orchestrator(self, config):
        params = dict(config.get("llm_backbone_params") or {})
        ragged_physical_batching = bool(params.pop("ragged_physical_batching", False))
        cfg_physical_batching = bool(params.pop("cfg_physical_batching", True))
        max_running = int(params.get("max_running_requests", 4) or 4)
        self._bundle = build_paged_sglang_runtime(
            spec=MIGRATION_SPEC,
            backend_params=params,
            memory_manager=self.memory_manager,
            numerics_factory=lambda runtime, planner: _HunyuanImage3Numerics(
                runtime,
                planner,
                image_token_id=int(runtime.model_config.get("image_token_id", 128006)),
                ragged_physical_batching=ragged_physical_batching,
                cfg_physical_batching=cfg_physical_batching,
            ),
            weight_identity=f"hunyuan-image3:{_MANIFEST_DIGEST}",
            model_path=self.model_path,
            model_class=self._model_class,
            max_running_requests=max_running,
            max_total_tokens=int(params.get("max_total_tokens", 49_152) or 49_152),
            max_model_batch_rows=max_running * 2,
            max_request_batch_size=(0 if ragged_physical_batching else 1),
        )
        return self._bundle.orchestrator

    async def _read_prefix_hashes(self, generation, prefix_len, values=None):
        if prefix_len == 0:
            return ()
        if values is not None and values.get("prefix_hash_ids") is not None:
            raw = values["prefix_hash_ids"]
            if isinstance(raw, torch.Tensor):
                items = raw.reshape(-1).tolist()
            else:
                items = list(raw)
            if len(items) < prefix_len:
                raise RuntimeError("incomplete diffusion prefix hashes")
            return tuple(int(item) for item in items[:prefix_len])
        owner = f"diffusion-v2-history/{generation.digest}"
        try:
            views = await history_views_async(self.memory_manager, generation.request_key.session_id,
                                  owner, end_len=prefix_len)
            values = views[SEQUENCE_INPUT_HASH_IDS_KEY][:prefix_len].reshape(-1).tolist()
            if len(values) != prefix_len:
                raise RuntimeError("incomplete diffusion prefix hashes")
            return tuple(int(item) for item in values)
        finally:
            await sequence_io(self.memory_manager).release_async(owner, generation.request_key.session_id)

    async def _project_diffusion_request_async(self, meta, values):
        params = _mapping(values.get("diffusion_params"))
        # The LLM tokenizer transports the CFG dynamic rows as one JSON
        # matrix.  The conditional branch is row zero; the unconditional row
        # travels independently as ``prompt_uncond_input_ids`` below.
        cond_ids = _integer_row(values["cond_input_ids"], select_first=True)
        uncond_raw = values.get("prompt_uncond_input_ids")
        uncond_ids = _integer_row(uncond_raw) if uncond_raw is not None else ()
        prefix_len = int(_one(values.get("prefix_len", 0)) or 0)
        generation = self._new_diffusion_generation(self._meta_key(meta))
        prefix_hashes = await self._read_prefix_hashes(generation, prefix_len, values=values)
        cfg_distilled = bool(params.get("cfg_distilled", False))
        guidance_scale = float(params.get("guidance_scale", 1.0))
        do_cfg = guidance_scale > 1 and not cfg_distilled
        if do_cfg and not uncond_ids:
            raise ValueError("Hunyuan classical CFG requires an uncond token row")
        graph_values = dict(values)
        graph_values.update(
            {
                "diffusion_params": params,
                "cond_input_ids": cond_ids,
                "uncond_input_ids": uncond_ids,
                "prefix_len": prefix_len,
                "prefix_hash_ids": prefix_hashes,
                "branches": ("cond", "uncond") if do_cfg else ("cond",),
            }
        )
        graph_values.update(project_hunyuan_request_extras(graph_values))
        branches = []
        if prefix_len:
            prefix_ref = build_external_prefix_ref(
                model_namespace="hunyuan-image3",
                generation=generation,
                prefix_length=prefix_len,
                prefix_hashes=prefix_hashes,
                model_revision=_MANIFEST_DIGEST,
                page_size=self._bundle.adapter.numerics.kv_planner.page_size,
                layout_key="dit-kv-layout",
            )
            branches.append(
                BranchInput(
                    "cond",
                    prefix_mode=PrefixMode.EXTERNAL_KV,
                    dynamic_input_ids=cond_ids,
                    prefix_ref=prefix_ref,
                )
            )
        else:
            branches.append(
                BranchInput(
                    "cond",
                    prefix_mode=PrefixMode.RECOMPUTE_IDS,
                    full_input_ids=cond_ids,
                )
            )
        if do_cfg:
            branches.append(
                BranchInput(
                    "uncond",
                    prefix_mode=PrefixMode.RECOMPUTE_IDS,
                    full_input_ids=uncond_ids,
                )
            )
        height, width = int(params.get("height", 1024)), int(params.get("width", 1024))
        latent_h = int(params.get("token_height") or max(1, height // 16))
        latent_w = int(params.get("token_width") or max(1, width // 16))
        channels = int(params.get("latent_channels", 32))
        guidance_mode = (
            GuidanceMode.DISTILLED
            if cfg_distilled
            else GuidanceMode.CLASSICAL if do_cfg else GuidanceMode.NONE
        )
        has_conditioning_images = bool(_tensor_list(graph_values.get("image_embeds")))
        request = DiffusionRequest(
            generation,
            MIGRATION_SPEC.model_id,
            "1",
            "ti2i" if has_conditioning_images else "t2i",
            _MANIFEST_DIGEST,
            "image_generation",
            tuple(branches),
            DiffusionSamplingParams(
                "flow_euler",
                int(params.get("num_inference_steps", 50)),
                int(params.get("seed", 42)),
                guidance_mode=guidance_mode,
                guidance_scale=guidance_scale,
            ),
            OutputSpec(
                (
                    OutputProductSpec(
                        "latents",
                        OutputModality.IMAGE,
                        (1, channels, latent_h, latent_w),
                        dtype="bfloat16",
                    ),
                )
            ),
            stream=StreamPolicy(),
        )
        self._bundle.adapter.register_graph_values(generation, graph_values)
        return request

    @resource_program
    def _project_diffusion_frame(self, meta, frame: OutputFrame):
        return (
            yield from publish_single_latent_frame_steps(
                tensor_store=self._bundle.tensor_store,
                meta=meta,
                frame=frame,
                prepared_outputs=self.prepared_graph_outputs(frame.request_generation),
            )
        )


    _project_diffusion_frame_async = _project_diffusion_frame.asynchronous


__all__ = ["HunyuanImage3DiffusionBackend"]
