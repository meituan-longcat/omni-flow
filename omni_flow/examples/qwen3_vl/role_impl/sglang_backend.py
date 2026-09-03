"""Qwen3-VL SGLang backend hooks for deepstack and 3D mRoPE history axes."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.compute_flow.utils.device import resolve_actor_device
from omni_flow.utils import logging
from omni_flow.examples.qwen3_vl.role_impl.vision_encoder import (
    DEEPSTACK_EMBEDS_KEY,
    IMAGE_GRID_THW_KEY,
    VIDEO_GRID_THW_KEY,
)
from omni_flow.examples.qwen3_vl.role_impl.modeling.qwen3_vl import (
    MROPE_DECODE_BASE_KEY,
    MROPE_POSITIONS_KEY,
)
from sglang.srt.models.registry import ModelRegistry

_MODEL_PACKAGE = "omni_flow.examples.qwen3_vl.role_impl.modeling"
_MODEL_ARCH = "OmniQwen3VLSplitForConditionalGeneration"
if _MODEL_ARCH not in ModelRegistry.get_supported_archs():
    ModelRegistry.register(_MODEL_PACKAGE, overwrite=True)

logger = logging.getLogger(__name__)


class Qwen3VLSglangBackend(SglangBackend):
    """Add grouped external-ViT tensors to RequestCache and join assembly."""

    # ``generate.inputs_or`` has one schema for text and multimodal requests.
    # Text-only joins therefore keep the embedding edge present as a dense
    # all-zero tensor; the RequestCache modality mask selects native token
    # embeddings for every row.
    _always_dense_join_emb = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Qwen join outputs are produced on this LLM replica's compute device.
        self.compute_device = resolve_actor_device()

    def _place_mrope_in_shared_pool(
        self,
        packed: torch.Tensor,
        *,
        req_id: str,
        session_id: str,
    ) -> torch.Tensor:
        """Return a shared-pool copy when the MemoryManager supports it.

        ``join_input`` crosses two graph/role boundaries before the packed
        positions reach SGLang. A regular CPU tensor is consequently wrapped
        as an inline nested list at each boundary. Besides copying the bytes,
        that path creates thousands of boxed Python integers per request.

        Allocate the final tensor in the request-owned CPU output pool so both
        wrappers can pass only ``AllocationInfo``. Lightweight/legacy memory
        manager implementations may not expose ``create_output``; allocation
        errors also retain the previous inline behavior instead of making
        Qwen3-VL requests fail solely because this optimization is unavailable.
        """

        create_output = getattr(self.memory_manager, "create_output", None)
        if not callable(create_output):
            return packed
        try:
            shared = create_output(
                MROPE_POSITIONS_KEY,
                req_id=req_id,
                session_id=session_id,
                shape=tuple(packed.shape),
                dtype=torch.int64,
                device="cpu",
            )
            if not isinstance(shared, torch.Tensor):
                raise TypeError("create_output did not return a torch.Tensor")
            if (tuple(shared.shape) != tuple(packed.shape)
                    or shared.dtype != torch.int64
                    or shared.device.type != "cpu"):
                raise ValueError(
                    "unexpected shared mRoPE tensor: "
                    f"shape={tuple(shared.shape)} dtype={shared.dtype} "
                    f"device={shared.device}"
                )
            shared.copy_(packed)
            return shared
        except Exception as exc:
            logger.warning(
                "[Qwen3VL.join_mrope] shared-pool allocation failed for "
                "rid=%s session=%s; falling back to inline tensor: %s",
                req_id,
                session_id,
                exc,
            )
            return packed

    def _build_request_cache_request_metadata(
        self, *, input_params, direct_inputs, prefill_len: int,
    ) -> Dict[str, Any]:
        del input_params
        packed = direct_inputs.get(MROPE_POSITIONS_KEY)
        if not isinstance(packed, torch.Tensor):
            raise RuntimeError("Qwen3-VL request is missing packed prefill mRoPE")
        if tuple(packed.shape) != (int(prefill_len), 3):
            raise RuntimeError(
                "Qwen3-VL packed prefill mRoPE shape mismatch: "
                f"got={tuple(packed.shape)} expected={(int(prefill_len), 3)}"
            )
        # Generated text starts one position after the final prompt row. Keep
        # only this 24-byte invariant after SGLang releases the large direct
        # prefill tensor mapping.
        decode_base = (packed[-1].to(dtype=torch.int64, device="cpu") + 1).tolist()
        return {MROPE_DECODE_BASE_KEY: [int(value) for value in decode_base]}

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        """Resolve cache widths from the loaded checkpoint, not shell defaults."""

        vision = dict(self.model_config.get("vision_config") or {})
        deepstack_count = len(vision.get("deepstack_visual_indexes") or [])
        expected = {
            "history_input_embs": (model_dtype, model_hidden_size),
            MROPE_POSITIONS_KEY: ("int64", 3),
        }
        if deepstack_count:
            expected[DEEPSTACK_EMBEDS_KEY] = (
                model_dtype,
                model_hidden_size * deepstack_count,
            )

        entries = request_cache_config.get("request_cache_name_dtype_dim", [])
        resolved_entries = []
        seen = set()
        for entry in entries:
            if not isinstance(entry, str):
                resolved_entries.append(entry)
                continue
            parts = [part.strip() for part in entry.split(",")]
            if len(parts) == 3 and parts[0] in expected:
                name = parts[0]
                dtype, dim = expected[name]
                resolved_entries.append(f"{name},{dtype},{dim}")
                seen.add(name)
            else:
                resolved_entries.append(entry)
        for name, (dtype, dim) in expected.items():
            if name not in seen:
                resolved_entries.append(f"{name},{dtype},{dim}")
        request_cache_config["request_cache_name_dtype_dim"] = resolved_entries
        logger.info(
            "[Qwen3VL.request_cache_schema] hidden_size=%d model_dtype=%s "
            "deepstack_count=%d expected=%s resolved_entries=%s",
            model_hidden_size, model_dtype, deepstack_count, expected,
            resolved_entries,
        )

    def _register_extra_request_cache_params(
        self, request_cache_config, add_param, *, dtype, hidden_size: int,
        emit_recompute_frame: bool,
    ) -> None:
        del request_cache_config, emit_recompute_frame
        vision = dict(self.model_config.get("vision_config") or {})
        deepstack_count = len(vision.get("deepstack_visual_indexes") or [])
        if deepstack_count:
            add_param(DEEPSTACK_EMBEDS_KEY, dtype, hidden_size * deepstack_count)
        add_param(MROPE_POSITIONS_KEY, "int64", 3)

    def _build_join_aux_inputs(
        self, *, input_params: Dict[str, Any], final_ids: List[int],
        final_ranges: List[Tuple[int, int]], join_segments=(),
        req_id: str, session_id: str,
    ) -> Dict[str, torch.Tensor]:
        token_count = len(final_ids)
        out: Dict[str, torch.Tensor] = {}

        deep_values = (
            self._join_segment_companions(
                join_segments, field=DEEPSTACK_EMBEDS_KEY
            )
            if join_segments
            else self._join_as_list(input_params.get(DEEPSTACK_EMBEDS_KEY))
        )
        deep_spec = next(
            (
                (dtype, int(dim))
                for name, dtype, dim in getattr(self, "all_cache_info", ())
                if name == DEEPSTACK_EMBEDS_KEY
            ),
            None,
        )
        if deep_spec is not None:
            deep_dtype, deep_dim = deep_spec
            if final_ranges and not deep_values:
                raise ValueError(
                    "Qwen3-VL image/video ranges exist but ViT did not provide "
                    "input_deepstack_embeds"
                )
            if deep_values and len(deep_values) != len(final_ranges):
                raise ValueError(
                    "Qwen3-VL deepstack/image count mismatch: "
                    f"{len(deep_values)} != {len(final_ranges)}"
                )
            dense = self.memory_manager.create_output(
                DEEPSTACK_EMBEDS_KEY, req_id=req_id, session_id=session_id,
                shape=(token_count, deep_dim), dtype=deep_dtype,
                device=self.compute_device,
            )
            dense.zero_()
            for (start, end), value in zip(final_ranges, deep_values):
                if tuple(value.shape) != (end - start, deep_dim):
                    raise ValueError(
                        "Qwen3-VL deepstack token shape does not match schema: "
                        f"got {tuple(value.shape)}, expected "
                        f"{(end - start, deep_dim)}"
                    )
                dense[start:end].copy_(
                    value.to(device=dense.device, dtype=deep_dtype)
                )
            out[DEEPSTACK_EMBEDS_KEY] = dense
            logger.info(
                "[Qwen3VL.join_deepstack] rid=%s session=%s token_count=%d "
                "modality_ranges=%s source_count=%d dense_shape=%s dtype=%s "
                "bytes=%d",
                req_id, session_id, token_count, final_ranges, len(deep_values),
                tuple(dense.shape), dense.dtype,
                dense.numel() * dense.element_size(),
            )
        elif deep_values:
            raise ValueError(
                "ViT provided input_deepstack_embeds but the LLM RequestCache "
                "schema has no matching field"
            )

        image_grid_values = self._join_as_list(input_params.get(IMAGE_GRID_THW_KEY))
        video_grid_values = self._join_as_list(input_params.get(VIDEO_GRID_THW_KEY))
        if image_grid_values or video_grid_values:
            image_grids = (
                torch.cat([
                    torch.as_tensor(value, dtype=torch.long).reshape(-1, 3)
                    for value in image_grid_values
                ], dim=0)
                if image_grid_values else None
            )
            video_grids = (
                torch.cat([
                    torch.as_tensor(value, dtype=torch.long).reshape(-1, 3)
                    for value in video_grid_values
                ], dim=0)
                if video_grid_values else None
            )
            from sglang.srt.layers.rotary_embedding import MRotaryEmbedding

            vision = dict(self.model_config.get("vision_config") or {})
            positions, _delta = MRotaryEmbedding.get_rope_index(
                spatial_merge_size=int(vision.get("spatial_merge_size", 2)),
                image_token_id=int(self.model_config["image_token_id"]),
                video_token_id=int(self.model_config["video_token_id"]),
                vision_start_token_id=int(self.model_config["vision_start_token_id"]),
                model_type="qwen3_vl",
                input_ids=torch.tensor(final_ids, dtype=torch.long).unsqueeze(0),
                image_grid_thw=image_grids,
                video_grid_thw=video_grids,
            )
            packed = positions.squeeze(1).transpose(0, 1).contiguous().to(torch.int64)
            if tuple(packed.shape) != (token_count, 3):
                raise RuntimeError(f"unexpected Qwen3-VL mRoPE shape {tuple(packed.shape)}")
        else:
            # Text-only requests use ordinary 1-D positions repeated over the
            # three mRoPE axes, keeping the model input shape graph-stable.
            linear = torch.arange(token_count, dtype=torch.int64).view(-1, 1)
            packed = linear.expand(-1, 3).contiguous()

        # Keep the final packed positions in request-owned shared memory before
        # history shifting. The in-place shift then updates the exact tensor
        # advertised by AllocationInfo; no later copy or inline ``tolist`` is
        # needed at either graph boundary.
        out[MROPE_POSITIONS_KEY] = self._place_mrope_in_shared_pool(
            packed,
            req_id=req_id,
            session_id=session_id,
        )

        # join_input appends a new turn after existing logical history. Shift
        # the new turn as one block so its first position follows the prior
        # turn's maximum mRoPE coordinate instead of restarting at zero.
        if bool(getattr(self, "_has_history_info", False)):
            raw_step = input_params.get("request_step")
            if isinstance(raw_step, (list, tuple)):
                raw_step = raw_step[0] if raw_step else None
            if isinstance(raw_step, torch.Tensor):
                raw_step = raw_step.item()
            truncate_len = (
                int(raw_step)
                if raw_step is not None and int(raw_step) >= 0
                else None
            )
            state = self.memory_manager.match_session_prefix(
                "history_info", session_id, None, truncate_len=truncate_len,
            )
            previous_len = int(state.get("total_len", 0) or 0)
            if previous_len > 0:
                previous = torch.empty(1, 3, dtype=torch.int64, device="cpu")
                self.memory_manager.get_global_params(
                    "history_info", session_id=session_id, req_id=req_id,
                    tensor_buffer={MROPE_POSITIONS_KEY: previous},
                    start_len=previous_len - 1, end_len=previous_len,
                )
                out[MROPE_POSITIONS_KEY].add_(int(previous.max().item()) + 1)

        packed_mrope = out[MROPE_POSITIONS_KEY]
        logger.info(
            "[Qwen3VL.join_mrope] rid=%s session=%s shape=%s dtype=%s "
            "axis_min=%s axis_max=%s bytes=%d",
            req_id, session_id, tuple(packed_mrope.shape), packed_mrope.dtype,
            packed_mrope.amin(dim=0).tolist() if token_count else [],
            packed_mrope.amax(dim=0).tolist() if token_count else [],
            packed_mrope.numel() * packed_mrope.element_size(),
        )
        return out


__all__ = ["Qwen3VLSglangBackend"]
