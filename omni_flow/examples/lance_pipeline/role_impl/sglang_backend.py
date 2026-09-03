"""Lance's LLM role on top of the bundled SGLang runtime.

Keep this module isolated from the diffusion backend: SGLang selects its
RequestCache adapter once, when the runtime shim is first imported.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch

os.environ.setdefault(
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
    "omni_flow.examples.lance_pipeline.role_impl.modeling",
)

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.control_flow.support.async_iterator import close_async_iterator

from .backend_common import (
    LANCE_JOINED_POSITIONS_KEY,
    LANCE_MODALITY_CODES_KEY,
    _LANCE_SYSTEM_PROMPTS,
    _as_mapping,
    _build_lance_mrope_positions,
    _compact_encoder_request,
    _decode_lance_modality_layout,
    _encoder_source_task,
    _media_from_request,
    _task,
    _text_from_messages,
)

class LanceLlmBackend(SglangBackend):
    """Lance request layout on top of the generic Compute-Flow SGLang role."""

    @staticmethod
    def _join_as_list(value: Any) -> List[Any]:
        """Normalize one joined metadata field without flattening its rows."""
        if value is None:
            return []
        return value if isinstance(value, list) else [value]

    def _register_extra_request_cache_params(
        self, request_cache_config, request_cache_add_default_params,
        *, dtype, hidden_size: int, emit_recompute_frame: bool,
    ) -> None:
        del dtype, hidden_size, emit_recompute_frame
        # Modalities and mRoPE positions are genuine token axes and are needed
        # both by LLM prefill and by the two locally-prefilled CFG rows.
        # Full/noise attention blocks stay compact session metadata.
        request_cache_add_default_params(
            LANCE_MODALITY_CODES_KEY, "int32", 1
        )
        request_cache_add_default_params(
            LANCE_JOINED_POSITIONS_KEY, "int64", 3
        )
        # These token axes are authored by join_input and consumed by every
        # model forward. They are not sampled model outputs. Leaving them in
        # output_names makes RequestCache require the sampler to synthesize a
        # modality/position row for each AR token and crashes understanding
        # decode before its first token.
        request_cache_config["request_cache_output_names"] = [
            name
            for name in request_cache_config["request_cache_output_names"]
            if name not in {
                LANCE_MODALITY_CODES_KEY,
                LANCE_JOINED_POSITIONS_KEY,
            }
        ]

    async def generate(self, meta, input_params):
        """Expose KV readiness after the public prefill-only generation ends."""
        values = self.memory_manager.get_real_tensor(input_params, flatten=True)
        base_iterator = super().generate(meta, input_params)
        try:
            if not bool(values.get("only_prefill", False)):
                async for frame in base_iterator:
                    yield frame
                return

            frames = []
            async for frame in base_iterator:
                frames.append(frame)
        finally:
            await close_async_iterator(base_iterator)
        if len(frames) > 1:
            raise RuntimeError(
                "Lance only-prefill expected at most one completion frame"
            )
        prefix_len = int(values.get("prefill_len", 0) or 0)
        if frames:
            frame = frames[0]
            resolved = self.memory_manager.get_real_tensor(frame, flatten=True)
            if resolved.get("prefill_defer_reason") == "history_missing":
                raise RuntimeError(
                    "Lance condition history is unavailable; diffusion KV is not ready"
                )
            frame.update(self.memory_manager.wrap_output_for_return({
                "kv_prefix_len": prefix_len,
            }))
            yield frame
            return
        yield self.memory_manager.wrap_output_for_return({
            "kv_prefix_len": prefix_len,
        })

    def _build_join_aux_inputs(
        self, *, input_params: Dict[str, Any], final_ids: List[int],
        final_ranges: List[Tuple[int, int]], join_segments=(),
        req_id: str, session_id: str,
    ) -> Dict[str, torch.Tensor]:
        # Lance consumes request metadata, not encoder companion tensors.
        del join_segments, req_id, session_id
        system_end, kinds, text_ranges = _decode_lance_modality_layout(
            input_params.get("lance_modality_kinds_json") or "{}"
        )
        if len(kinds) != len(final_ranges):
            raise ValueError("Lance join layout/final range count mismatch")
        if not 0 <= system_end <= len(final_ids):
            raise ValueError("Lance layout system_end exceeds joined input")
        # Upstream CFG removes only user instruction tokens (modality 0), not
        # Qwen chat headers/separators. New requests carry those exact ranges;
        # the system_end fallback keeps old serialized requests readable.
        if text_ranges:
            codes = [-1] * len(final_ids)
            offsets = [int(value) for value in self._join_as_list(
                input_params.get("modality_offset")
            )]
            source_lengths = [int(value) for value in self._join_as_list(
                input_params.get("modality_source_length")
            )]

            def remap_boundary(point: int) -> int:
                mapped = int(point)
                for index, (offset, source_len) in enumerate(
                    zip(offsets, source_lengths)
                ):
                    source_end = offset + source_len
                    if offset < point < source_end:
                        raise ValueError(
                            "Lance text condition overlaps a modality span"
                        )
                    if point >= source_end and index < len(final_ranges):
                        final_start, final_end = final_ranges[index]
                        mapped += int(final_end) - int(final_start) - source_len
                return mapped

            for start, end in text_ranges:
                start, end = remap_boundary(start), remap_boundary(end)
                if not 0 <= start <= end <= len(codes):
                    raise ValueError("Lance text condition range exceeds joined input")
                codes[start:end] = [0] * (end - start)
        else:
            codes = [0] * len(final_ids)
            codes[:system_end] = [-1] * system_end
        for kind, final_range in zip(kinds, final_ranges):
            code = 2 if kind == "cond_vae_image" else 4
            new_start, new_end = map(int, final_range)
            # Upstream edit labels the complete source-VAE block as
            # modality 2. Modality 3 is reserved for IDIP reference images.
            left, right = max(0, new_start - 1), min(len(codes), new_end + 1)
            codes[left:right] = [code] * (right - left)

        vae_shapes = self._join_as_list(input_params.get("vae_spatial_shapes"))
        vit_shapes = self._join_as_list(input_params.get("vit_grid_thw"))
        vae_index = vit_index = 0
        position_blocks: List[Dict[str, Any]] = []
        for kind, (start, end) in zip(kinds, final_ranges):
            shapes = vae_shapes if kind == "cond_vae_image" else vit_shapes
            index = vae_index if kind == "cond_vae_image" else vit_index
            if index >= len(shapes):
                raise ValueError(f"Lance {kind} is missing its visual grid")
            shape = torch.as_tensor(shapes[index]).reshape(-1, 3)[0].tolist()
            if kind == "cond_vae_image":
                vae_index += 1
                modality = 2
            else:
                vit_index += 1
                modality = 4
            position_blocks.append({
                "inner_start": int(start),
                "inner_end": int(end),
                "modality": modality,
                "shape": [int(value) for value in shape],
            })
        code_tensor = torch.tensor(codes, dtype=torch.int32)
        positions = _build_lance_mrope_positions(
            len(final_ids), code_tensor, position_blocks
        )
        return {
            LANCE_MODALITY_CODES_KEY: code_tensor[:, None],
            LANCE_JOINED_POSITIONS_KEY: positions,
        }

    def _assemble_run_frame(self, **kwargs) -> Dict[str, Any]:
        frame = super()._assemble_run_frame(**kwargs)
        if kwargs.get("modality") in {"cond_vae_image", "cond_vit_image"}:
            frame["lance_encoder_request_json"] = json.dumps(
                _compact_encoder_request(kwargs.get("request") or {})
            )
        return frame

    def _build_history_session_metadata(
        self, *, session_id: str, req_id: str, prefix_len: int,
        extend_len: int, is_text: bool, input_params: Dict[str, Any],
        frame_index: int, assembled_input_ids=None, modality_ranges=None,
    ):
        del req_id, extend_len, is_text, frame_index
        if assembled_input_ids is None or modality_ranges is None:
            return None
        plan = self.memory_manager.get_history_page_plan(session_id)
        previous = dict(plan.get("extra_metadata") or {})
        namespace = dict(previous.get("lance") or {})
        blocks = [
            item for item in namespace.get("blocks") or []
            if int(item.get("end", -1)) <= int(prefix_len)
        ]
        _system_end, kinds, _text_ranges = _decode_lance_modality_layout(
            input_params.get("lance_modality_kinds_json") or "{}"
        )
        ranges = modality_ranges
        if len(kinds) != len(ranges):
            raise ValueError(
                "Lance compact layout/final-range mismatch: "
                f"{len(kinds)} != {len(ranges)}"
            )
        vae_shapes = self._join_as_list(input_params.get("vae_spatial_shapes"))
        vit_shapes = self._join_as_list(input_params.get("vit_grid_thw"))
        vae_index = vit_index = 0
        for kind, final_range in zip(kinds, ranges):
            inner_start, inner_end = (int(value) for value in final_range)
            # Include <vision_start>/<vision_end> in the same non-causal block.
            start = int(prefix_len) + max(0, inner_start - 1)
            end = int(prefix_len) + min(
                len(assembled_input_ids),
                inner_end + 1,
            )
            shape = None
            if kind == "cond_vae_image":
                if vae_index < len(vae_shapes):
                    shape = torch.as_tensor(vae_shapes[vae_index]).reshape(-1, 3)[0].tolist()
                vae_index += 1
                modality = 2
            elif kind == "cond_vit_image":
                if vit_index < len(vit_shapes):
                    shape = torch.as_tensor(vit_shapes[vit_index]).reshape(-1, 3)[0].tolist()
                vit_index += 1
                modality = 4
            else:
                continue
            blocks.append({
                "start": start,
                "end": end,
                "inner_start": int(prefix_len) + inner_start,
                "inner_end": int(prefix_len) + inner_end,
                "attention": "full",
                "modality": modality,
                "shape": [int(value) for value in shape] if shape else None,
            })
        return "lance", {"version": 1, "blocks": blocks}

    def _build_prefill_atomic_ranges(
        self, history_metadata: Dict[str, Any]
    ) -> List[List[int]]:
        namespace = dict(history_metadata.get("lance") or {})
        return [
            [int(block["start"]), int(block["end"])]
            for block in namespace.get("blocks") or []
            if block.get("attention") == "full"
        ]

    def _adjust_matched_prefix_len(
        self, *, meta, input_params: Dict[str, Any],
        history_hash_ids: List[int], prefix_len: int, prefill_len: int,
    ) -> int:
        """Never reuse a KV seam from inside a bidirectional visual block."""
        del meta, history_hash_ids
        if prefix_len <= 0 or prefill_len <= 0:
            return prefix_len
        ranges = self._validated_prefill_atomic_ranges(
            input_params.get("history_extra_metadata") or {},
            total_len=prefill_len,
        )
        chunk_size = int(
            getattr(self.server_args, "chunked_prefill_size", -1) or -1
        )
        for block_start, block_end in ranges:
            if chunk_size > 0 and block_end - block_start > chunk_size:
                raise ValueError(
                    "Lance full-attention block exceeds chunked prefill "
                    f"capacity: block=[{block_start},{block_end}) "
                    f"size={block_end - block_start} "
                    f"chunked_prefill_size={chunk_size}"
                )
            if block_start < prefix_len < block_end:
                return block_start
        return prefix_len

    @staticmethod
    def _special_id(tokenizer, literal: str, fallback: Optional[int] = None) -> int:
        value = tokenizer.convert_tokens_to_ids(literal)
        if value is None or int(value) < 0:
            if fallback is None:
                raise ValueError(f"Lance tokenizer is missing {literal!r}")
            return int(fallback)
        return int(value)

    def _messages_to_prompt_ids(
        self, messages: List[Dict[str, Any]], tokenizer, raw_text: bool = False,
        request: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        if raw_text:
            return super()._messages_to_prompt_ids(
                messages, tokenizer, raw_text=True, request=request
            )
        request = request if request is not None else {}
        task = _task(request)
        source_task = _encoder_source_task(request)
        media = _media_from_request(request)
        text = _text_from_messages(messages)

        encode = lambda value: list(
            tokenizer.encode(value, add_special_tokens=False)
        )
        im_start = self._special_id(tokenizer, "<|im_start|>")
        im_end = self._special_id(tokenizer, "<|im_end|>")
        vision_start = self._special_id(tokenizer, "<|vision_start|>")
        vision_end = self._special_id(tokenizer, "<|vision_end|>")
        # Lance deliberately represents both VAE and ViT spans by video_pad;
        # the segment kind, not the token id, selects the encoder.
        placeholder = self._special_id(tokenizer, "<|video_pad|>", 151656)

        system = str(
            request.get("system_prompt")
            or _LANCE_SYSTEM_PROMPTS.get(
                source_task, "You are a helpful assistant."
            )
        )
        ids = (
            [im_start]
            + encode("system\n" + system)
            + [im_end]
            + encode("\n")
            + [im_start]
            + encode("user\n")
        )
        system_end = len(ids)
        segments: List[Dict[str, Any]] = []
        text_ranges: List[Tuple[int, int]] = []

        def append_visual(kind: str, payload: Any) -> None:
            ids.append(vision_start)
            start = len(ids)
            ids.append(placeholder)
            segments.append(
                {"kind": kind, "start": start, "end": start + 1,
                 "payload": payload}
            )
            ids.append(vision_end)

        if task == "understand":
            for payload in media:
                append_visual("cond_vit_image", payload)
            text_start = len(ids)
            ids += encode(text)
            text_ranges.append((text_start, len(ids)))
            ids += (
                [im_end]
                + encode("\n")
                + [im_start]
                + encode("assistant\n")
            )
        else:
            if task == "i2v":
                # Official first-frame I2V does not put a ViT/VAE reference
                # block in the immutable condition prefix. The source image
                # is VAE-encoded into the target video latent; its first
                # temporal latent slice stays fixed while later slices denoise.
                if len(media) != 1:
                    raise ValueError(
                        "Lance image2video requires exactly one source image"
                    )
                request["_lance_i2v_source_image"] = media[0]
            else:
                # Image/video editing prefixes reuse two independently encoded
                # views of each reference. Upstream order is ViT then VAE.
                for payload in media:
                    append_visual("cond_vit_image", payload)
                    append_visual("cond_vae_image", payload)
            text_start = len(ids)
            ids += encode(text)
            text_ranges.append((text_start, len(ids)))
            ids += (
                [im_end]
                + encode("\n")
                + [im_start]
                + encode("assistant\n")
            )
            dynamic_ids = self._dynamic_ids(
                request, vision_start=vision_start, vision_end=vision_end,
                placeholder=placeholder,
            )
            # The joined/generate call pre-fills only the immutable condition
            # prefix.  Noise markers/tokens are the diffusion query window and
            # are deliberately carried out-of-band; putting them in ``ids``
            # would cache a bogus zero-timestep target then duplicate it on
            # every denoise forward.
            request["_lance_dynamic_input_ids"] = dynamic_ids

        request["_lance_segments"] = segments
        request["_lance_system_end"] = system_end
        request["_lance_text_condition_ranges"] = text_ranges
        return ids

    @staticmethod
    def _dynamic_ids(
        request: Mapping[str, Any], *, vision_start: int, vision_end: int,
        placeholder: int,
    ) -> List[int]:
        params = _as_mapping(request.get("diffusion_params"))
        height = int(params.get("height", request.get("height", 1024)) or 1024)
        width = int(params.get("width", request.get("width", 1024)) or 1024)
        frames = int(params.get("num_frames", request.get("num_frames", 1)) or 1)
        latent_t = (max(frames, 1) - 1) // 4 + 1
        latent_h = max(1, height // 16)
        latent_w = max(1, width // 16)
        count = latent_t * latent_h * latent_w
        # Noise start/end are ordinary language-route markers; the interior is
        # switched to generation route by the future dual-route model.
        return [vision_start] + [placeholder] * count + [vision_end]

    def _resolve_runs_segments(
        self, req_obj: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        value = req_obj.get("_lance_segments")
        return list(value) if isinstance(value, list) else None

    def _emit_modality_payload_fields(
        self, *, ret: Dict[str, Any], modality: str, payload: Any,
    ) -> None:
        if modality == "cond_vae_image":
            ret["vae_image"] = payload
            return
        if modality == "cond_vit_image":
            ret["vit_image"] = payload
            return
        super()._emit_modality_payload_fields(
            ret=ret, modality=modality, payload=payload
        )

    def _frame0_extra_fields(
        self, *, req_obj: Dict[str, Any],
        runs: List[Tuple[str, int, int, Any]],
        session_id: str, req_id: str,
    ) -> Dict[str, Any]:
        del session_id, req_id
        vit_count = sum(1 for kind, *_ in runs if kind == "cond_vit_image")
        vae_count = sum(1 for kind, *_ in runs if kind == "cond_vae_image")
        dynamic = req_obj.get("_lance_dynamic_input_ids")
        modality_kinds = [
            str(item["kind"]) for item in (req_obj.get("_lance_segments") or [])
        ]
        result: Dict[str, Any] = {
            "vit_count": vit_count,
            "vae_count": vae_count,
            "lance_modality_kinds_json": json.dumps(
                {
                    "version": 1,
                    "system_end": int(req_obj.get("_lance_system_end", 0)),
                    "kinds": modality_kinds,
                    "text_ranges": [
                        [int(start), int(end)]
                        for start, end in (
                            req_obj.get("_lance_text_condition_ranges") or []
                        )
                    ],
                }
            ),
        }
        i2v_source_image = req_obj.get("_lance_i2v_source_image")
        result["init_vae_count"] = int(i2v_source_image is not None)
        if i2v_source_image is not None:
            # Reuse the ordinary VAE encoder call. vae_count remains zero, so
            # join_input ignores the projected embedding while diffusion uses
            # the raw latent selected by init_vae_count.
            result.update({
                "vae_image": i2v_source_image,
                "lance_encoder_request_json": json.dumps(
                    _compact_encoder_request(req_obj)
                ),
            })
        if dynamic is not None:
            # One dynamic template; the denoise stage expands it only after it
            # has independently prefilled each retained-token CFG prefix.
            # MemoryManager's inline-list transport is one-dimensional.  Keep
            # the row boundary explicit by serializing the matrix, as the
            # diffusion boundary already accepts JSON request fields.
            result["dynamic_input_ids"] = json.dumps([list(dynamic)])
        return result

    def _canonicalize_sampling_params(self, request: Dict[str, Any]) -> None:
        sampling = _as_mapping(request.get("sampling_params"))
        task = _task(request)
        sampling.setdefault("max_new_tokens", 512 if task == "understand" else 0)
        request["sampling_params"] = sampling
        if task != "understand":
            diffusion = _as_mapping(request.get("diffusion_params"))
            for key, default in (
                ("height", 1024), ("width", 1024), ("num_frames", 1),
                ("num_inference_steps", 50), ("seed", 42),
                ("cfg_text_scale", 4.0), ("cfg_vit_scale", 1.0),
                ("timestep_shift", 3.0),
            ):
                diffusion.setdefault(key, request.get(key, default))
            diffusion.setdefault("cfg_interval", [0.4, 1.0])
            diffusion["task"] = task
            diffusion.setdefault("token_height", max(1, int(diffusion["height"]) // 16))
            diffusion.setdefault("token_width", max(1, int(diffusion["width"]) // 16))
            diffusion.setdefault(
                "token_frames", (max(1, int(diffusion["num_frames"])) - 1) // 4 + 1
            )
            # The generic diffusion base names classical CFG's main scalar
            # guidance_scale. Lance keeps the two official coefficients
            # separately; this value only enables the branch machinery.
            diffusion.setdefault("guidance_scale", diffusion["cfg_text_scale"])
            request["diffusion_params"] = diffusion


__all__ = ["LanceLlmBackend"]
