"""Cosmos3 multimodal Reasoner on Compute Flow's standard AR decoder."""

from __future__ import annotations

import os

os.environ.setdefault(
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
    "omni_flow.examples.cosmos3.role_impl.modeling",
)

from omni_flow.examples.qwen3_vl.role_impl.sglang_backend import (
    Qwen3VLSglangBackend,
)


class Cosmos3ReasonerBackend(Qwen3VLSglangBackend):
    """Reuse join/mRoPE hooks while keeping Reasoner history and KV isolated."""

    def _messages_to_prompt_ids(
        self, messages, tokenizer, raw_text=False, request=None
    ):
        """Allow accuracy clients to use the checkpoint's direct-answer mode."""

        if (
            not raw_text
            and isinstance(request, dict)
            and request.get("enable_thinking") is False
        ):
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                enable_thinking=False,
            )
            return list(ids)
        return super()._messages_to_prompt_ids(
            messages, tokenizer, raw_text=raw_text, request=request
        )

    async def reason(self, meta, input_params):
        async for frame in super().generate(meta, input_params):
            yield frame


__all__ = ["Cosmos3ReasonerBackend"]
