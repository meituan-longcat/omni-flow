# SPDX-License-Identifier: Apache-2.0
"""BAGEL specialization of Omni Flow's native SGLang LLM backend."""
from __future__ import annotations


from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.compute_flow.llm.request_schema import register_request_cache_param


class BagelLlmBackend(SglangBackend):
    """Prompt/layout specialization; execution remains generic ``generate``."""

    def _configure_request_cache_config(
        self,
        request_cache_config,
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        register_request_cache_param(
            request_cache_config,
            "input_embs",
            model_dtype,
            model_hidden_size,
            is_sparse_input=True,
        )

    def _native_prompt_hook(self):
        from omni_bagel_input_native import prompt_service
        return dict(
            controls=["modality_ranges"], prompt_tail_fields=[], output_fields=[],
            metadata_fields=["prefill_atomic_ranges"], history_metadata_fields=["bagel"],
            input_context=["joined_ranges"], history_only=False,
        ), prompt_service()


__all__ = ["BagelLlmBackend"]
