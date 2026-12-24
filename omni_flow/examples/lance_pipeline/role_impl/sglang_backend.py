"""Lance's LLM role on top of the bundled SGLang runtime.

Keep this module isolated from the diffusion backend: SGLang selects its
RequestCache adapter once, when the runtime shim is first imported.
"""

from __future__ import annotations


import os


os.environ.setdefault(
    "SGLANG_EXTERNAL_MODEL_PACKAGE",
    "omni_flow.examples.lance_pipeline.role_impl.modeling",
)

from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.compute_flow.llm.request_schema import register_request_cache_param

from .backend_common import LANCE_JOINED_POSITIONS_KEY, LANCE_MODALITY_CODES_KEY

class LanceLlmBackend(SglangBackend):
    """Lance request layout on top of the generic Compute-Flow SGLang role."""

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
        register_request_cache_param(
            request_cache_config,
            LANCE_MODALITY_CODES_KEY,
            "int32",
            1,
            is_input=True,
        )
        register_request_cache_param(
            request_cache_config,
            LANCE_JOINED_POSITIONS_KEY,
            "int64",
            3,
            is_input=True,
        )


    def _native_prompt_hook(self):
        from omni_lance_input_native import prompt_service
        return dict(
            controls=["lance_modality_kinds_json", "modality_offset", "modality_source_length",
                      "vae_spatial_shapes", "vit_grid_thw", "modality_ranges"],
            prompt_tail_fields=[],
            output_fields=[LANCE_MODALITY_CODES_KEY, LANCE_JOINED_POSITIONS_KEY],
            metadata_fields=["prefill_atomic_ranges"], history_metadata_fields=["lance"],
            input_context=["joined_ranges"], history_only=False,
        ), prompt_service()


__all__ = ["LanceLlmBackend"]
