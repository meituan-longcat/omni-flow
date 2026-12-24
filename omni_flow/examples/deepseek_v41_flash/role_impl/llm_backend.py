"""DeepSeek-V4.1-Flash LLM backend supporting SGLang engines."""
from __future__ import annotations

from typing import Any, Dict

from omni_flow.compute_flow.llm.engine import select_llm_engine
from omni_flow.compute_flow.llm.llm_backend import LlmBackend
from omni_flow.compute_flow.llm.request_schema import (
    register_request_cache_param,
    register_sglang_model_package,
)

_MODEL_PACKAGE = "omni_flow.examples.deepseek_v41_flash.role_impl.modeling"
_SGLANG_SPLIT_ARCH = "OmniDeepseekV41SplitForCausalLM"
register_sglang_model_package(_MODEL_PACKAGE, arch=_SGLANG_SPLIT_ARCH)


class DeepseekV41LlmBackend(LlmBackend):
    """Shared P/D LLM backend for DeepSeek-V4.1-Flash (SGLang).

    - Engine selection is driven by `OMNI_FLOW_LLM_ENGINE` (`sglang`).
    - External E-role `image_emb` tensors are wired into `input_embs`
      in RequestCache for both engines, while text-only requests keep dense
      placeholder alignment via `_always_dense_join_emb = True`.
    """

    _always_dense_join_emb = True

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        register_request_cache_param(
            request_cache_config,
            "input_embs",
            model_dtype,
            int(model_hidden_size),
            is_input=True,
            is_sparse_input=True,
        )
        request_cache_config.setdefault("request_cache_output_names", [])
        request_cache_config.setdefault("request_cache_server_output_names", [])

    @staticmethod
    def selected_engine(config: Dict[str, Any] | None = None) -> str:
        return select_llm_engine(config)
