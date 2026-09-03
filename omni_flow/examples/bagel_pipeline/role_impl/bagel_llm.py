# SPDX-License-Identifier: Apache-2.0
"""BAGEL specialization of Omni Flow's native SGLang LLM backend."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.control_flow.support.async_iterator import close_async_iterator

logger = logging.getLogger(__name__)

IM_START = 151644
IM_END = 151645
VISION_START = 151652
VISION_END = 151653
VISION_PAD = 151654
IMAGE_PAD = 151655


def _task_name(request: Dict[str, Any]) -> str:
    extras = request.get("input_extra_infos") or {}
    value = str(
        request.get("task")
        or (extras.get("task") if isinstance(extras, dict) else None)
        or "text2text"
    ).lower().replace("-", "_")
    return {
        "t2i": "text2img", "text_to_image": "text2img",
        "i2i": "img2img", "image_edit": "img2img",
        "i2t": "img2text", "image_to_text": "img2text",
        "t2t": "text2text", "text_to_text": "text2text",
    }.get(value, value)


def _message_parts(request: Dict[str, Any]):
    text: List[str] = []
    images: List[Any] = []
    for message in request.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            text.append(content)
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text":
                    text.append(str(item.get("text") or ""))
                elif item.get("type") == "image_url":
                    value = item.get("image_url")
                    images.append(value.get("url") if isinstance(value, dict) else value)
    return "\n".join(part for part in text if part), [item for item in images if item]


class BagelLlmBackend(SglangBackend):
    """Prompt/layout specialization; execution remains generic ``generate``."""

    def _canonicalize_sampling_params(self, request: Dict[str, Any]) -> None:
        sampling = dict(request.get("sampling_params") or {})
        diffusion = dict(request.get("diffusion_params") or {})
        task = _task_name(request)
        is_edit = task == "img2img"
        extras = request.get("input_extra_infos") or {}
        extras = extras if isinstance(extras, dict) else {}
        sampling.setdefault("max_new_tokens", int(request.get("max_new_tokens", 512)))
        for key in ("temperature", "top_p", "top_k"):
            if key in request and key not in sampling:
                sampling[key] = request[key]
        for key, default in (
            ("height", 1024), ("width", 1024),
            ("num_inference_steps", 50), ("seed", 42),
            ("guidance_scale", 4.0),
        ):
            diffusion.setdefault(key, request.get(key, extras.get(key, default)))
        diffusion.setdefault("cfg_text_scale", request.get("cfg_text_scale", 4.0))
        diffusion.setdefault(
            "cfg_img_scale",
            request.get("cfg_img_scale", 2.0 if is_edit else 1.5),
        )
        diffusion.setdefault(
            "cfg_interval",
            request.get("cfg_interval", [0.0, 1.0] if is_edit else [0.4, 1.0]),
        )
        diffusion.setdefault("timestep_shift", request.get("timestep_shift", 3.0))
        diffusion.setdefault("cfg_renorm_min", request.get("cfg_renorm_min", 0.0))
        diffusion.setdefault(
            "cfg_renorm_type",
            request.get(
                "cfg_renorm_type", "text_channel" if is_edit else "global"
            ),
        )
        diffusion["decode_shape"] = [
            int(diffusion["height"]), int(diffusion["width"])
        ]
        request["sampling_params"] = sampling
        if task in ("text2img", "img2img"):
            # Image generation uses this public generate call as a native KV
            # prefill; the diffusion query owns all subsequent image tokens.
            sampling["max_new_tokens"] = 0
            request["diffusion_params"] = diffusion

    def _messages_to_prompt_ids(
        self, messages, tokenizer, raw_text=False,
        request: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        del messages, raw_text
        request = request or {}
        task = _task_name(request)
        prompt, images = _message_parts(request)
        if task in ("img2img", "img2text") and not images:
            raise ValueError(f"BAGEL task {task} requires an image")
        if len(images) > 1:
            raise ValueError(
                "BAGEL native flow currently accepts one input image per "
                "request; multiple images require an explicit interleave plan"
            )

        ids: List[int] = []
        segments: List[Dict[str, Any]] = []
        # Generation conditions an edit on both VAE and ViT representations;
        # understanding uses only the ViT stream, matching upstream inferencer.
        for image in images:
            if task == "img2img":
                ids.append(VISION_START)
                start = len(ids)
                ids.append(IMAGE_PAD)
                segments.append({
                    "kind": "cond_vae_image", "start": start,
                    "end": start + 1, "payload": image,
                })
                ids.append(VISION_END)
            ids.append(VISION_START)
            start = len(ids)
            ids.append(VISION_PAD)
            segments.append({
                "kind": "cond_vit_image", "start": start,
                "end": start + 1, "payload": image,
            })
            ids.append(VISION_END)

        text_ids = tokenizer.encode(prompt, add_special_tokens=False)
        ids.extend((IM_START, *[int(x) for x in text_ids], IM_END))
        if task in ("img2text", "text2text"):
            # Upstream ``prepare_start_tokens`` feeds <|im_start|> as the first
            # assistant decode query.  Keeping it in the ordinary generate
            # input gives the generic SGLang decoder the same boundary.
            ids.append(IM_START)
        request["_omni_flow_runs_segments"] = segments
        request["_bagel_task"] = task
        # Three immutable histories mirror upstream InterleaveInferencer:
        # text-uncond is the snapshot immediately before positive text;
        # image-uncond retains positive text but drops the source image.
        return ids

    def _resolve_runs_segments(self, req_obj):
        return req_obj.get("_omni_flow_runs_segments")

    def _emit_modality_payload_fields(self, *, ret, modality, payload):
        if modality == "cond_vae_image":
            ret["vae_image"] = payload
        elif modality == "cond_vit_image":
            ret["vit_image"] = payload
        else:
            super()._emit_modality_payload_fields(
                ret=ret, modality=modality, payload=payload
            )

    def _assemble_run_frame(self, **kwargs):
        frame = super()._assemble_run_frame(**kwargs)
        request = kwargs.get("request") or {}
        if (
            _task_name(request) in ("text2img", "img2img")
            and bool(kwargs.get("is_last"))
        ):
            frame.pop("sampling_params", None)
            frame.pop("max_new_tokens", None)
            frame["only_prefill"] = True
        if kwargs.get("modality") == "cond_vae_image":
            diffusion = request.get("diffusion_params") or {}
            frame["seed"] = diffusion.get("seed", request.get("seed", 42))
            frame["vae_diffusion_params"] = json.dumps(diffusion)
        return frame

    def _frame0_extra_fields(self, *, req_obj, runs, session_id, req_id):
        del session_id, req_id
        vae_count = sum(run[0] == "cond_vae_image" for run in runs)
        vit_count = sum(run[0] == "cond_vit_image" for run in runs)
        out = {
            "task_name": req_obj.get("_bagel_task", _task_name(req_obj)),
            "vae_count": int(vae_count),
            "vit_count": int(vit_count),
            # Encoder options carry the same seed/diffusion scalar bag as the
            # diffusion role.  The graph passes this field to VAE encode.
            "encoder_options": json.dumps({
                "seed": (req_obj.get("diffusion_params") or {}).get(
                    "seed", req_obj.get("seed", 42)
                ),
                "diffusion_params": req_obj.get("diffusion_params") or {},
            }),
        }
        task = req_obj.get("_bagel_task", _task_name(req_obj))
        if task in ("text2img", "img2img"):
            diffusion = req_obj.get("diffusion_params") or {}
            height = int(diffusion.get("height", 1024))
            width = int(diffusion.get("width", 1024))
            n_tokens = max(1, height // 16) * max(1, width // 16)
            row = [VISION_START] + [IMAGE_PAD] * n_tokens + [VISION_END]
            # BAGEL always evaluates the official three independent KV rows.
            out["dynamic_input_ids"] = json.dumps([row, row, row])
        return out

    def _build_join_aux_inputs(
        self, *, input_params, final_ids, final_ranges, join_segments=(),
        req_id, session_id,
    ):
        """Validate the generic join layout; model buffers come from metadata.

        VAE and ViT embeddings replace homogeneous placeholder interiors.  The
        ordinary vision-start/end tokens stay native, so no dense auxiliary
        history tensor is necessary here.
        """
        del input_params, join_segments, req_id, session_id
        for start, end in final_ranges:
            start, end = int(start), int(end)
            if not 0 <= start < end <= len(final_ids):
                raise ValueError(f"invalid BAGEL modality range [{start},{end})")
            if len(set(final_ids[start:end])) != 1:
                raise ValueError("BAGEL joined modality spans must be homogeneous")
            if int(final_ids[start]) not in (VISION_PAD, IMAGE_PAD):
                raise ValueError("unexpected BAGEL joined modality placeholder")
        return {}

    @staticmethod
    def _metadata_obj(value):
        if isinstance(value, str):
            value = json.loads(value)
        return value if isinstance(value, dict) else {}

    def _build_history_session_metadata(
        self, *, session_id, req_id, prefix_len, extend_len, is_text,
        input_params, frame_index, assembled_input_ids=None,
        modality_ranges=None,
    ):
        del req_id, is_text, frame_index
        if assembled_input_ids is None or modality_ranges is None:
            return None
        plan = self.memory_manager.get_history_page_plan(session_id)
        previous = self._metadata_obj(plan.get("extra_metadata"))
        namespace = dict(previous.get("bagel") or {})
        old_blocks = [
            dict(block) for block in namespace.get("blocks") or []
            if int(block.get("end", -1)) <= int(prefix_len)
        ]
        old_rounds = [
            dict(item) for item in namespace.get("rounds") or []
            if int(item.get("end", -1)) <= int(prefix_len)
        ]
        final_ids = [int(x) for x in assembled_input_ids]
        final_ranges = modality_ranges
        if len(final_ids) != int(extend_len):
            raise ValueError("BAGEL joined metadata length mismatch")

        # One source image is two independent upstream non-causal calls:
        # [vision_start,VAE,vision_end] and [vision_start,ViT,vision_end].
        # Widen only the attention block; embeddings still replace interiors.
        new_blocks = []
        for raw_start, raw_end in final_ranges:
            start, end = int(raw_start), int(raw_end)
            if (
                start > 0 and end < len(final_ids)
                and final_ids[start - 1] == VISION_START
                and final_ids[end] == VISION_END
            ):
                start -= 1
                end += 1
            new_blocks.append({
                "start": int(prefix_len) + start,
                "end": int(prefix_len) + end,
                "attention": "joint_full",
                "modality": (
                    "vae" if final_ids[int(raw_start)] == IMAGE_PAD else "vit"
                ),
            })
        new_blocks.sort(key=lambda block: int(block["start"]))
        for left, right in zip(new_blocks, new_blocks[1:]):
            if int(left["end"]) > int(right["start"]):
                raise ValueError("overlapping BAGEL source-image blocks")

        prior_compression = sum(
            int(block["end"]) - int(block["start"]) - 1
            for block in old_blocks
        )
        current_compression = 0
        for block in new_blocks:
            local_start = int(block["start"]) - int(prefix_len)
            block["rope_position"] = (
                int(prefix_len) - prior_compression
                + local_start - current_compression
            )
            current_compression += int(block["end"]) - int(block["start"]) - 1

        source_end = max(
            (int(block["end"]) for block in new_blocks),
            default=int(prefix_len),
        )
        round_info = {
            "start": int(prefix_len),
            "source_end": source_end,
            "end": int(prefix_len) + int(extend_len),
        }
        blocks = old_blocks + new_blocks
        rope_length = int(prefix_len) + int(extend_len) - sum(
            int(block["end"]) - int(block["start"]) - 1 for block in blocks
        )
        return "bagel", {
            "version": 1,
            "blocks": blocks,
            "rounds": old_rounds + [round_info],
            "rope_length": rope_length,
        }

    @staticmethod
    def _build_prefill_atomic_ranges(history_metadata):
        namespace = (history_metadata or {}).get("bagel") or {}
        if int(namespace.get("version", 0)) != 1:
            return []
        return [
            [int(block["start"]), int(block["end"])]
            for block in namespace.get("blocks") or []
            if block.get("attention") == "joint_full"
        ]

    def _adjust_matched_prefix_len(
        self, *, meta, input_params, history_hash_ids, prefix_len, prefill_len,
    ):
        del history_hash_ids
        metadata = self._metadata_obj(input_params.get("history_extra_metadata"))
        ranges = self._validated_prefill_atomic_ranges(
            metadata, total_len=prefill_len,
        )
        chunk = int(getattr(self.server_args, "chunked_prefill_size", -1) or -1)
        if chunk > 0 and any(end - start > chunk for start, end in ranges):
            raise ValueError("BAGEL image block exceeds chunked-prefill capacity")
        probe = int(prefix_len) - 1
        for start, end in ranges:
            if start <= probe < end and int(prefix_len) != end:
                logger.info(
                    "BAGEL KV seam rollback session=%s rid=%s %d -> %d",
                    meta.session_id, meta.gc_id, prefix_len, start,
                )
                return start
        return int(prefix_len)

    async def generate(self, meta, input_params):
        """Run the common generator and expose one KV-ready synchronization frame.

        BAGEL's image branch uses the public ``generate`` interface with
        ``only_prefill=True``.  The common backend deliberately suppresses the
        engine's fake token for that intermediate request, so a cold prefill has
        no streamed frame.  The graph nevertheless needs one completion value
        before diffusion may read the newly published global KV pages.

        Keep that synchronization local to BAGEL: a cached completion is
        augmented in-place, a cold completion is emitted only after
        ``super().generate`` has returned (and therefore after residual flush),
        and a missing history snapshot fails instead of claiming KV readiness.
        Ordinary autoregressive generations are passed through unchanged.
        """
        values = self.memory_manager.get_real_tensor(input_params, flatten=True)
        only_prefill = bool(values.get("only_prefill", False))
        base_iterator = super().generate(meta, input_params)
        try:
            if not only_prefill:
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
                "BAGEL only-prefill expected at most one common completion frame"
            )
        if frames:
            frame = frames[0]
            resolved = self.memory_manager.get_real_tensor(frame, flatten=True)
            reason = resolved.get("prefill_defer_reason")
            if reason == "history_missing":
                raise RuntimeError(
                    "BAGEL condition history is unavailable; diffusion KV is not ready"
                )
            frame.update(self.memory_manager.wrap_output_for_return({
                "kv_prefix_len": int(values.get("prefill_len", 0) or 0),
            }))
            yield frame
            return

        yield self.memory_manager.wrap_output_for_return({
            "kv_prefix_len": int(values.get("prefill_len", 0) or 0),
        })

__all__ = ["BagelLlmBackend"]
