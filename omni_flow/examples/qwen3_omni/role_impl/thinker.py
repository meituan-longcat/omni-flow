"""Omni Flow SGLang backend for the split Qwen3-Omni Thinker."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Tuple

import torch

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.control_flow.support.async_iterator import close_async_iterator
from omni_flow.examples.qwen3_omni.role_impl.encoders import (
    AUDIO_FEATURE_LENGTHS_KEY,
    DEEPSTACK_EMBEDS_KEY,
    IMAGE_GRID_THW_KEY,
    SECOND_PER_GRID_TS_KEY,
    VIDEO_GRID_THW_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    MROPE_DECODE_BASE_KEY,
    MROPE_POSITIONS_KEY,
    THINKER_ACCEPT_HIDDEN_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.request import normalize_chat_request
from sglang.srt.models.registry import ModelRegistry


_MODEL_PACKAGE = "omni_flow.examples.qwen3_omni.role_impl.modeling"
_MODEL_ARCH = "OmniQwen3OmniThinkerForCausalLM"
if _MODEL_ARCH not in ModelRegistry.get_supported_archs():
    ModelRegistry.register(_MODEL_PACKAGE, overwrite=True)


class Qwen3OmniThinkerRole(SglangBackend):
    """External-encoder Thinker with prefix/KV cache and Talker handoff."""

    _MODALITY_TOKEN_KEYS = {
        "image": ("image_token_id", "image_token_index"),
        "video": ("video_token_id", "video_token_index"),
        "audio": ("audio_token_id", "audio_token_index"),
    }

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        backend_params = config["backend_params"]
        self._talker_bridge_streaming_enabled = bool(
            backend_params.pop("talker_bridge_streaming_enabled", True)
        )
        raw_bridge_chunk_tokens = backend_params.pop(
            "talker_bridge_chunk_tokens", 4
        )
        if isinstance(raw_bridge_chunk_tokens, bool):
            raise ValueError("talker_bridge_chunk_tokens must be a positive integer")
        try:
            self._talker_bridge_chunk_tokens = int(raw_bridge_chunk_tokens)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "talker_bridge_chunk_tokens must be a positive integer"
            ) from exc
        if self._talker_bridge_chunk_tokens < 1:
            raise ValueError("talker_bridge_chunk_tokens must be a positive integer")
        self._bridge_prompt_hidden: dict[str, torch.Tensor] = {}
        raw_bridge_multiplier = backend_params.pop(
            "bridge_history_capacity_multiplier", 1
        )
        if isinstance(raw_bridge_multiplier, bool):
            raise ValueError(
                "bridge_history_capacity_multiplier must be a positive integer"
            )
        try:
            self._bridge_history_capacity_multiplier = int(raw_bridge_multiplier)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "bridge_history_capacity_multiplier must be a positive integer"
            ) from exc
        if (
            self._bridge_history_capacity_multiplier < 1
            or self._bridge_history_capacity_multiplier != raw_bridge_multiplier
        ):
            raise ValueError(
                "bridge_history_capacity_multiplier must be a positive integer"
            )
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self._has_bridge_history = (
            self._bound_global_param_name("bridge_history") is not None
        )
        if not self._has_bridge_history:
            return
        hidden_dtype, hidden_size = next(
            (dtype, int(dim))
            for field, dtype, dim in self.all_cache_info
            if field == self.history_input_embs_key
        )
        self.memory_manager.alloc_global_params(
            name="bridge_history",
            sub_names_list=[[THINKER_ACCEPT_HIDDEN_KEY]],
            page_count=(
                self.history_info_page_count
                * self._bridge_history_capacity_multiplier
            ),
            page_size=self.server_args.page_size,
            mid_shape=1,
            slice_names_list=[],
            post_shape=hidden_size,
            dtype=hidden_dtype,
            device="cpu",
        )

    def _get_tokenizer(self):
        tokenizer = super()._get_tokenizer()
        if tokenizer is None or getattr(tokenizer, "chat_template", None):
            return tokenizer
        template = getattr(self, "_qwen3_omni_chat_template", None)
        if template is None:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(
                self.server_args.model_path,
                trust_remote_code=bool(self.server_args.trust_remote_code),
            )
            template = getattr(processor, "chat_template", None)
            if not template:
                raise RuntimeError("Qwen3-Omni processor has no chat template")
            self._qwen3_omni_chat_template = template
        tokenizer.chat_template = template
        return tokenizer

    def _thinker_config(self) -> Dict[str, Any]:
        root = dict(self.model_config or {})
        return dict(root.get("thinker_config") or root)

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        thinker = self._thinker_config()
        vision = dict(thinker.get("vision_config") or {})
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
        entries = request_cache_config.setdefault(
            "request_cache_name_dtype_dim", []
        )
        by_name = {
            str(item).split(",", 1)[0]: index
            for index, item in enumerate(entries)
            if isinstance(item, str)
        }
        for name, (dtype, dim) in expected.items():
            value = f"{name},{dtype},{dim}"
            if name in by_name:
                entries[by_name[name]] = value
            else:
                entries.append(value)

    def _register_extra_request_cache_params(
        self,
        request_cache_config,
        add_param,
        *,
        dtype,
        hidden_size: int,
        emit_recompute_frame: bool,
    ) -> None:
        del request_cache_config, emit_recompute_frame
        thinker = self._thinker_config()
        vision = dict(thinker.get("vision_config") or {})
        deepstack_count = len(vision.get("deepstack_visual_indexes") or [])
        if deepstack_count:
            add_param(DEEPSTACK_EMBEDS_KEY, dtype, hidden_size * deepstack_count)
        add_param(MROPE_POSITIONS_KEY, "int64", 3)

    def _resolve_token_id_by_name(self, tokenizer, attr: str):
        tokens = {
            "image_token_id": "<|image_pad|>",
            "image_token_index": "<|image_pad|>",
            "video_token_id": "<|video_pad|>",
            "video_token_index": "<|video_pad|>",
            "audio_token_id": "<|audio_pad|>",
            "audio_token_index": "<|audio_pad|>",
        }
        token = tokens.get(attr)
        return tokenizer.convert_tokens_to_ids(token) if token else None

    @staticmethod
    def _cat_rows(values: List[Any], *, dtype) -> torch.Tensor | None:
        if not values:
            return None
        return torch.cat(
            [torch.as_tensor(value, dtype=dtype).reshape(-1, 3) for value in values],
            dim=0,
        )

    def _build_join_aux_inputs(
        self,
        *,
        input_params: Dict[str, Any],
        final_ids: List[int],
        final_ranges: List[Tuple[int, int]],
        join_segments=(),
        req_id: str,
        session_id: str,
    ) -> Dict[str, torch.Tensor]:
        original_has_history = bool(getattr(self, "_has_history_info", False))
        thinker = self._thinker_config()
        vision = dict(thinker.get("vision_config") or {})
        token_count = len(final_ids)
        out: Dict[str, torch.Tensor] = {}

        # Deepstack is a per-token RequestCache field. Only image/video ranges
        # consume ViT deepstack rows; audio ranges remain zero-filled.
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
        visual_ids = {
            int(thinker["image_token_id"]),
            int(thinker["video_token_id"]),
        }
        visual_ranges = [
            (start, end)
            for start, end in final_ranges
            if start < end and int(final_ids[start]) in visual_ids
        ]
        if deep_spec is not None:
            deep_dtype, deep_dim = deep_spec
            if visual_ranges and not deep_values:
                raise ValueError(
                    "Qwen3-Omni image/video ranges exist but the vision encoder "
                    "did not provide input_deepstack_embeds"
                )
            if len(deep_values) != len(visual_ranges):
                raise ValueError(
                    "Qwen3-Omni deepstack/visual range count mismatch: "
                    f"{len(deep_values)} != {len(visual_ranges)}"
                )
            dense = self.memory_manager.create_output(
                DEEPSTACK_EMBEDS_KEY,
                req_id=req_id,
                session_id=session_id,
                shape=(token_count, deep_dim),
                dtype=deep_dtype,
                device="cpu",
            )
            dense.zero_()
            for (start, end), value in zip(visual_ranges, deep_values):
                value = torch.as_tensor(value)
                expected = (end - start, deep_dim)
                if tuple(value.shape) != expected:
                    raise ValueError(
                        "Qwen3-Omni deepstack token shape mismatch: "
                        f"{tuple(value.shape)} != {expected}"
                    )
                dense[start:end].copy_(value.to("cpu", dtype=deep_dtype))
            out[DEEPSTACK_EMBEDS_KEY] = dense
        elif deep_values:
            raise ValueError(
                "vision encoder returned deepstack rows but RequestCache has "
                "no input_deepstack_embeds field"
            )

        linear = torch.arange(token_count, dtype=torch.int64).view(-1, 1)
        packed = linear.expand(-1, 3).contiguous()
        image_grids = self._cat_rows(
            self._join_as_list(input_params.get(IMAGE_GRID_THW_KEY)), dtype=torch.long
        )
        video_grids = self._cat_rows(
            self._join_as_list(input_params.get(VIDEO_GRID_THW_KEY)), dtype=torch.long
        )
        audio_lengths = self._join_as_list(
            input_params.get(AUDIO_FEATURE_LENGTHS_KEY)
        )
        audio_lengths_tensor = (
            torch.cat(
                [torch.as_tensor(value, dtype=torch.long).reshape(-1) for value in audio_lengths]
            )
            if audio_lengths
            else None
        )
        seconds = self._join_as_list(input_params.get(SECOND_PER_GRID_TS_KEY))
        seconds_tensor = (
            torch.cat(
                [torch.as_tensor(value, dtype=torch.float32).reshape(-1) for value in seconds]
            )
            if seconds
            else None
        )
        if image_grids is not None or video_grids is not None or audio_lengths_tensor is not None:
            from sglang.srt.layers.rotary_embedding import MRotaryEmbedding

            # Upstream's Qwen3-Omni helper enters its multimodal branch when a
            # vision-grid tensor is present, even for audio-only input. An
            # empty image grid preserves that contract without inventing rows.
            if (
                audio_lengths_tensor is not None
                and image_grids is None
                and video_grids is None
            ):
                image_grids = torch.empty((0, 3), dtype=torch.long)

            positions, _ = MRotaryEmbedding.get_rope_index(
                spatial_merge_size=int(vision.get("spatial_merge_size", 2)),
                image_token_id=int(thinker["image_token_id"]),
                video_token_id=int(thinker["video_token_id"]),
                vision_start_token_id=int(thinker["vision_start_token_id"]),
                model_type="qwen3_omni_moe",
                input_ids=torch.tensor(final_ids, dtype=torch.long).unsqueeze(0),
                image_grid_thw=image_grids,
                video_grid_thw=video_grids,
                second_per_grid_ts=seconds_tensor,
                use_audio_in_video=False,
                audio_seqlens=audio_lengths_tensor,
                audio_token_id=int(thinker["audio_token_id"]),
                audio_start_token_id=int(thinker["audio_start_token_id"]),
                position_id_per_seconds=int(thinker.get("position_id_per_seconds", 25)),
                tokens_per_second=int(vision.get("tokens_per_second", 2)),
            )
            packed = positions.squeeze(1).transpose(0, 1).contiguous().to(torch.int64)
            if tuple(packed.shape) != (len(final_ids), 3):
                raise RuntimeError(f"unexpected Qwen3-Omni mRoPE shape {tuple(packed.shape)}")
        # Both text-only fallback and Omni multimodal mRoPE use the same
        # context-scoped history field and turn-boundary shift.
        if original_has_history:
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
            history_state = self.memory_manager.match_session_prefix(
                "history_info",
                session_id,
                None,
                truncate_len=truncate_len,
            )
            previous_len = int(history_state.get("total_len", 0) or 0)
            if previous_len > 0:
                previous_parts = self.memory_manager.get_global_params(
                    "history_info",
                    session_id=session_id,
                    req_id=req_id,
                    sub_names_list=[[MROPE_POSITIONS_KEY]],
                    start_len=previous_len - 1,
                    end_len=previous_len,
                )
                if not previous_parts:
                    raise RuntimeError(
                        "history_info reports existing tokens but its final "
                        f"{MROPE_POSITIONS_KEY!r} row is unavailable"
                    )
                previous = torch.cat(
                    [part.reshape(-1, 3) for part in previous_parts], dim=0
                )
                packed.add_(int(previous.max().item()) + 1)
        # Publish final positions under the graph field so history append and
        # RequestCache recovery remain zero-copy.
        shared_packed = self.memory_manager.create_output(
            MROPE_POSITIONS_KEY,
            req_id=req_id,
            session_id=session_id,
            shape=tuple(packed.shape),
            dtype=torch.int64,
            device="cpu",
        )
        shared_packed.copy_(packed)
        out[MROPE_POSITIONS_KEY] = shared_packed
        return out

    def _build_request_cache_request_metadata(
        self, *, input_params, direct_inputs, prefill_len: int
    ) -> Dict[str, Any]:
        del input_params
        packed = direct_inputs.get(MROPE_POSITIONS_KEY)
        if not isinstance(packed, torch.Tensor):
            raise RuntimeError("Qwen3-Omni request is missing packed prefill mRoPE")
        if tuple(packed.shape) != (int(prefill_len), 3):
            raise RuntimeError(
                "Qwen3-Omni packed prefill mRoPE must have shape "
                f"{(int(prefill_len), 3)}, got {tuple(packed.shape)}"
            )
        return {
            MROPE_DECODE_BASE_KEY: [
                int(value) for value in (packed[-1].cpu().long() + 1).tolist()
            ]
        }

    def _parse_request(self, input_params):
        raw = input_params.get("input_request")
        if isinstance(raw, str):
            raw = json.loads(raw)
        normalized = normalize_chat_request(raw)
        wrapped = dict(input_params)
        wrapped["input_request"] = normalized
        return super()._parse_request(wrapped)

    @staticmethod
    def _extra_mapping(value: Any) -> dict[str, Any]:
        if isinstance(value, (list, tuple)):
            value = value[0] if value else {}
        if isinstance(value, str):
            value = json.loads(value)
        return dict(value or {})

    def _engine_generate_extra_kwargs(self, *, input_params, plan):
        del plan
        extra = self._extra_mapping(input_params.get("input_extra_infos"))
        return {"return_hidden_states": True} if extra.get("audio_enabled") else {}

    def _prepare_generate_input_params(self, *, input_params):
        """Use compact tensor transport for the Talker accept-layer states.

        Native SGLang converts returned prompt hidden states to nested Python
        lists before crossing scheduler -> detokenizer.  A multimodal prompt is
        thousands of rows, so C=32 expands a few hundred MiB of bf16 tensors
        into many GiB of Python objects.  The embedded backend consumes tensors
        directly; mark only these audio-enabled requests for compact transport.
        """

        prepared = dict(super()._prepare_generate_input_params(
            input_params=input_params
        ))
        extra = self._extra_mapping(prepared.get("input_extra_infos"))
        if extra.get("audio_enabled"):
            extra["_omni_compact_hidden_state_transport"] = True
            prepared["input_extra_infos"] = json.dumps(extra)
        return prepared

    def _adjust_matched_prefix_len(
        self, *, meta, input_params, history_hash_ids, prefix_len, prefill_len
    ) -> int:
        del history_hash_ids, prefill_len
        extra = self._extra_mapping(input_params.get("input_extra_infos"))
        if not extra.get("audio_enabled") or not self._has_bridge_history:
            return prefix_len
        bridge = self.memory_manager.match_session_prefix(
            "bridge_history", meta.session_id, None
        )
        available = int(bridge.get("total_len", 0) or 0)
        # KV reuse is page-addressed.  If prior text-only turns published KV
        # without bridge rows, roll back to the last page for which both
        # resources exist and recompute the remainder once.
        available = (available // int(self.server_args.page_size)) * int(
            self.server_args.page_size
        )
        return min(int(prefix_len), available)

    def _augment_generation_frame(
        self,
        frame,
        *,
        engine_output,
        input_params,
        plan,
        rid,
        session_id,
    ):
        extra = self._extra_mapping(input_params.get("input_extra_infos"))
        if not extra.get("audio_enabled"):
            return frame
        finished = bool(frame.get("finish"))
        cached_prompt = self._bridge_prompt_hidden.get(str(rid))
        if cached_prompt is not None and not finished:
            frame["talker_accept_hidden_states"] = cached_prompt
            return frame
        prompt_len = len(self._coerce_token_ids(input_params.get("joined_input_ids")))
        raw_states = (engine_output.get("meta_info") or {}).get("hidden_states")
        if not raw_states:
            raise RuntimeError(
                "audio-enabled Thinker request did not return accept-layer hidden states"
            )
        parts = []
        for value in raw_states:
            part = torch.as_tensor(value)
            if part.ndim == 1:
                part = part.unsqueeze(0)
            if part.ndim != 2:
                raise RuntimeError(
                    "unexpected Thinker hidden-state shape "
                    f"{tuple(part.shape)}"
                )
            parts.append(part)
        hidden = torch.cat(parts, dim=0).to(torch.bfloat16).cpu().contiguous()
        cached_len = int(plan.engine_prefix_len)
        cached = None
        if cached_len:
            if not self._has_bridge_history:
                raise RuntimeError(
                    "Thinker reused KV without a bound bridge-history resource"
                )
            cached_parts = self.memory_manager.get_global_params(
                "bridge_history",
                req_id=rid,
                session_id=session_id,
                sub_names_list=[[THINKER_ACCEPT_HIDDEN_KEY]],
                start_len=0,
                end_len=cached_len,
            )
            if not cached_parts:
                raise RuntimeError(
                    "Thinker KV prefix has no matching bridge hidden history"
                )
            cached = torch.cat(
                [part.reshape(-1, hidden.shape[-1]) for part in cached_parts],
                dim=0,
            )[:cached_len].to(torch.bfloat16).cpu().contiguous()
            if cached.shape[0] != cached_len:
                raise RuntimeError(
                    "Thinker bridge hidden history is shorter than its KV prefix: "
                    f"{cached.shape[0]} < {cached_len}"
                )
        uncached_prompt_len = prompt_len - cached_len
        if hidden.shape[0] < uncached_prompt_len:
            raise RuntimeError(
                "Thinker hidden states do not cover the uncached prompt: "
                f"{hidden.shape[0]} < {uncached_prompt_len}"
            )
        materialized = torch.cat(
            ([cached] if cached is not None else []) + [hidden], dim=0
        )
        if not finished:
            prompt_hidden = materialized[:prompt_len]
            shared_prompt = self.memory_manager.create_output(
                THINKER_ACCEPT_HIDDEN_KEY,
                req_id=rid,
                session_id=session_id,
                shape=tuple(prompt_hidden.shape),
                dtype=prompt_hidden.dtype,
                device="cpu",
            )
            shared_prompt.copy_(prompt_hidden)
            self._bridge_prompt_hidden[str(rid)] = shared_prompt
            frame["talker_accept_hidden_states"] = shared_prompt
            return frame

        shared_history = self.memory_manager.create_output(
            THINKER_ACCEPT_HIDDEN_KEY,
            req_id=rid,
            session_id=session_id,
            shape=tuple(materialized.shape),
            dtype=materialized.dtype,
            device="cpu",
        )
        shared_history.copy_(materialized)
        self.memory_manager.append_to_global_parameters(
            "bridge_history",
            session_id=session_id,
            req_id=rid,
            update_tensor_dict={THINKER_ACCEPT_HIDDEN_KEY: shared_history},
            start_idx=0,
        )
        final_prompt = shared_history[:prompt_len]
        self._bridge_prompt_hidden[str(rid)] = final_prompt
        frame["talker_accept_hidden_states"] = final_prompt
        return frame

    async def generate(self, meta, input_params):
        values = self.memory_manager.get_real_tensor(input_params)
        extra = self._extra_mapping(values.get("input_extra_infos"))
        audio_enabled = bool(extra.get("audio_enabled", True))
        text_enabled = bool(extra.get("text_enabled", True))
        bridge_streaming = bool(
            extra.get(
                "talker_bridge_streaming_enabled",
                self._talker_bridge_streaming_enabled,
            )
        )
        raw_chunk_tokens = extra.get(
            "talker_bridge_chunk_tokens", self._talker_bridge_chunk_tokens
        )
        if isinstance(raw_chunk_tokens, bool) or int(raw_chunk_tokens) < 1:
            raise ValueError("talker_bridge_chunk_tokens must be a positive integer")
        bridge_chunk_tokens = int(raw_chunk_tokens)
        prompt_ids = self._coerce_token_ids(values.get("joined_input_ids"))
        pending_bridge_ids: List[int] = []
        bridge_sequence_no = 0
        prompt_hidden = None
        generation_id = str(extra.get("generation_id") or meta.gc_id)
        base_iterator = super().generate(meta, input_params)

        def bridge_output(token_ids: List[int], *, is_final: bool) -> dict[str, Any]:
            nonlocal bridge_sequence_no
            if bridge_sequence_no == 0 and prompt_hidden is None:
                raise RuntimeError(
                    "Thinker bridge init has no accept-layer hidden states"
                )
            initial = bridge_sequence_no == 0
            output = {
                "talker_prompt_ids": (
                    torch.tensor(prompt_ids, dtype=torch.long) if initial else None
                ),
                "talker_prompt_hidden_states": prompt_hidden if initial else None,
                "talker_prompt_mrope_positions": (
                    torch.as_tensor(values[MROPE_POSITIONS_KEY]).cpu().contiguous()
                    if initial
                    else None
                ),
                "talker_input_ids": (
                    torch.tensor(token_ids, dtype=torch.long) if token_ids else None
                ),
                "bridge_sequence_no": bridge_sequence_no,
                "bridge_is_final": is_final,
                "bridge_generation_id": generation_id,
                "talker_max_new_tokens": int(
                    extra.get("talker_max_new_tokens", 4096)
                ),
                "talker_sampling_params": json.dumps(
                    extra.get(
                        "talker_sampling_params",
                        {
                            "temperature": 0.9,
                            "top_k": 50,
                            "repetition_penalty": 1.05,
                        },
                    )
                ),
                "talker_input_extra_infos": json.dumps(extra),
            }
            bridge_sequence_no += 1
            return output

        try:
            async for wrapped in base_iterator:
                frame = self.memory_manager.get_real_tensor(wrapped)
                finished = bool(frame.get("finish"))
                tokens = self._coerce_token_ids(frame.get("output_tokens"))
                pending_bridge_ids.extend(tokens)
                if prompt_hidden is None:
                    prompt_hidden = frame.get("talker_accept_hidden_states")
                output: dict[str, Any] = {}
                for key in ("output_text", "output_tokens", "step"):
                    if key in frame and (text_enabled or key != "output_text"):
                        output[key] = frame[key]
                if not text_enabled:
                    output.pop("output_text", None)

                bridge_frames: List[dict[str, Any]] = []
                if audio_enabled and bridge_streaming:
                    while len(pending_bridge_ids) >= bridge_chunk_tokens:
                        token_ids = pending_bridge_ids[:bridge_chunk_tokens]
                        del pending_bridge_ids[:bridge_chunk_tokens]
                        bridge_frames.append(
                            bridge_output(
                                token_ids,
                                is_final=finished and not pending_bridge_ids,
                            )
                        )
                if audio_enabled and finished:
                    if pending_bridge_ids:
                        bridge_frames.append(
                            bridge_output(pending_bridge_ids[:], is_final=True)
                        )
                        pending_bridge_ids.clear()
                    elif not bridge_frames or not bridge_frames[-1]["bridge_is_final"]:
                        # A terminal empty frame closes a stream whose preceding
                        # callback ended exactly on a chunk boundary.
                        bridge_frames.append(bridge_output([], is_final=True))

                if bridge_frames:
                    for index, bridge_frame in enumerate(bridge_frames):
                        merged = dict(output) if index == 0 else {}
                        merged.update(bridge_frame)
                        yield self.memory_manager.wrap_output_for_return(merged)
                else:
                    yield self.memory_manager.wrap_output_for_return(output)
        finally:
            self._bridge_prompt_hidden.pop(str(meta.gc_id), None)
            await close_async_iterator(base_iterator)


__all__ = ["Qwen3OmniThinkerRole"]
