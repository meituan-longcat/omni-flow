"""Cosmos3 UND-prefill role on Compute Flow's SGLang backend."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from typing import Any

import torch

os.environ.setdefault(
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
    "omni_flow.examples.cosmos3.role_impl.modeling",
)

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.examples.cosmos3.contracts import (
    Cosmos3Request,
    format_json_video_prompt,
)

logger = logging.getLogger(__name__)


class Cosmos3LlmBackend(SglangBackend):
    """Tokenize official prompt layout and publish immutable UND K/V."""

    flatten_inputs = True

    def _validate_server_args(self) -> None:
        if int(getattr(self.server_args, "pp_size", 1) or 1) != 1:
            raise ValueError("Cosmos3 currently requires pp_size=1")
        if not bool(getattr(self.server_args, "disable_radix_cache", False)):
            raise ValueError(
                "Cosmos3 generator requires disable_radix_cache=true: Edge "
                "text K slots are normalized for the GEN consumer and cannot "
                "serve as a later UND radix prefix"
            )

    def _adjust_matched_prefix_len(
        self, *, meta, input_params, history_hash_ids, prefix_len, prefill_len
    ) -> int:
        """Always materialize a fresh UND prefix for generator requests.

        Edge overwrites the freshly computed UND cache slots with the
        GEN-facing K normalization before publishing them to diffusion.  The
        content-addressed global pool can therefore find the same prompt on a
        later request, but that resident K is no longer valid input to another
        UND forward.  Nano does not require the alternate normalization, yet
        using the same request-private producer contract keeps both variants
        race-free when identical prompts are submitted concurrently.
        """

        del meta, input_params, prefix_len
        if len(history_hash_ids) != int(prefill_len):
            raise ValueError(
                "Cosmos3 generator prefix hash length mismatch: "
                f"{len(history_hash_ids)} != {prefill_len}"
            )
        return 0

    def _intermediate_prefill_completion_frame(
        self, *, input_params, plan, rid, session_id
    ):
        del input_params, rid, session_id
        return {
            "prefill_down": True,
            "step": int(plan.prefill_len),
            "kv_prefix_len": int(plan.prefill_len),
        }

    def _real(self, value):
        try:
            return self.memory_manager.get_real_tensor(value, flatten=True)
        except TypeError:
            return self.memory_manager.get_real_tensor(value)

    def _share(self, meta: RequestMeta, values: dict[str, Any]):
        frame = {}
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                frame[name] = value
                continue
            shared = self.memory_manager.create_output(
                f"cosmos3.parse.{name}",
                req_id=meta.gc_id,
                session_id=meta.session_id,
                shape=tuple(value.shape),
                dtype=value.dtype,
                device="cpu",
            )
            shared.copy_(value)
            frame[name] = shared
        return self.memory_manager.wrap_output_for_return(frame)

    @staticmethod
    def _tokenize_prompt(tokenizer, prompt: str, *, use_system: bool) -> list[int]:
        conversations = []
        if use_system:
            conversations.append(
                {
                    "role": "system",
                    # Intentional training-time typo; changing it changes quality.
                    "content": "You are a helpful assistant who will generate videos from a give prompt.",
                }
            )
        conversations.append({"role": "user", "content": prompt})
        ids = tokenizer.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True
        )
        if isinstance(ids, Mapping):
            ids = ids["input_ids"]
        while isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], list):
            ids = ids[0]
        ids = [int(item) for item in ids][:4096]
        ids.extend(
            (
                int(getattr(tokenizer, "eos_token_id")),
                int(tokenizer.convert_tokens_to_ids("<|vision_start|>")),
            )
        )
        return ids

    @staticmethod
    def _format_video_prompt(prompt: str, params: Mapping[str, Any]) -> str:
        # The Edge model-card I2V recipe explicitly disables both metadata
        # templates and sends the JSON prompt unchanged. Keep default service
        # behavior for ordinary requests, but make that official path exact.
        if not bool(params.get("add_resolution_template", True)) and not bool(
            params.get("add_duration_template", True)
        ):
            try:
                return json.dumps(json.loads(prompt))
            except (json.JSONDecodeError, TypeError, ValueError):
                return prompt
        return format_json_video_prompt(prompt, params)

    def parse_request(self, meta, input_params):
        values = self._real(input_params)
        request = Cosmos3Request.from_graph_value(values.get("input_request", values))
        tokenizer = self._get_tokenizer()
        if tokenizer is None:
            raise RuntimeError("Cosmos3 SGLang tokenizer is unavailable")
        params = request.diffusion_params()
        # The official API defaults this off.  WebUI quality presets enable it
        # explicitly for short natural-language prompts; structured reference
        # prompts can leave it disabled for Diffusers parity.
        use_system = request.use_system_prompt
        prompt = self._format_video_prompt(request.prompt, params)
        negative_prompt = self._format_video_prompt(
            request.negative_prompt, params
        )
        ids = self._tokenize_prompt(tokenizer, prompt, use_system=use_system)
        negative_ids = self._tokenize_prompt(
            tokenizer, negative_prompt, use_system=use_system
        )
        context = {
            "raw_action_dim": int(params.get("raw_action_dim") or 64),
            "domain_name": request.domain_name,
            "mode": request.mode.value,
            "model_variant": request.model_variant,
        }
        control = {
            # Generator HTTP calls are deliberately stateless.  The complete
            # positive row is sent directly to the prefill actor; no generic
            # history join or session step is involved.
            "positive_input_ids": torch.tensor(ids, dtype=torch.int32),
            "negative_input_ids": torch.tensor(negative_ids, dtype=torch.int32),
            "condition_video_count": int(request.condition_media is not None),
            "diffusion_params": json.dumps(params, separators=(",", ":")),
            "decode_context": json.dumps(context, separators=(",", ":")),
        }
        if request.condition_media is not None:
            control["condition_video"] = request.condition_media
        if request.action is not None:
            # Graph transport publishes numeric action chunks as tensors; a
            # nested Python list is neither a stable batching contract nor a
            # zero-copy Compute Flow payload.
            control["condition_action"] = torch.as_tensor(
                request.action, dtype=torch.float32
            ).contiguous()
        yield self._share(meta, control)

    async def generate(self, meta, input_params):
        values = self._real(input_params)
        if isinstance(values, list):
            values = {key: value for group in values for key, value in group.items()}
        # Backend frames are internal prefill acknowledgements.  Do not reuse
        # their control envelope as the graph output: an only-prefill ACK can
        # carry SYSTEM_FINISH and would terminate the graph before diffusion.
        logger.info(
            "Cosmos3 prefill begin session=%s gc_id=%s",
            meta.session_id,
            meta.gc_id,
        )
        frame_count = 0
        async for _ in super().generate(meta, input_params):
            frame_count += 1
            if frame_count > 1:
                raise RuntimeError("Cosmos3 only-prefill produced multiple frames")
            positive_ids = values.get("joined_input_ids", values.get("input_ids"))
            if positive_ids is None:
                raise RuntimeError("Cosmos3 prefill is missing positive input IDs")
            prefix_hash_ids = values.get("joined_hash_ids", positive_ids)
            output = self._share(
                meta,
                {
                    "kv_prefix_len": int(torch.as_tensor(positive_ids).numel()),
                    "diffusion_params": values.get("diffusion_params"),
                    "decode_context": values.get("decode_context"),
                    "prefix_hash_ids": prefix_hash_ids,
                    "negative_input_ids": values.get("negative_input_ids"),
                },
            )
            logger.info(
                "Cosmos3 prefill publish session=%s gc_id=%s",
                meta.session_id,
                meta.gc_id,
            )
            yield output
        logger.info(
            "Cosmos3 prefill complete session=%s gc_id=%s frames=%d",
            meta.session_id,
            meta.gc_id,
            frame_count,
        )
        if frame_count == 0:
            raise RuntimeError("Cosmos3 only-prefill completed without a KV fence")


__all__ = ["Cosmos3LlmBackend"]
