"""Request hooks for split-tower Qwen3-ASR."""

from __future__ import annotations


from typing import Any, Dict

# Ray may deserialize this actor after SGLang's global registries have already
# been imported. Register the checkpoint config before ServerArgs calls
# AutoConfig.from_pretrained(), then idempotently register the model package in
# this process. SGLANG_EXTERNAL_MODEL_PACKAGE remains set for Engine subprocesses.
from omni_flow.examples.qwen3_asr.role_impl.modeling import (
    configuration_qwen3_asr as _configuration_qwen3_asr,  # noqa: F401
)
from omni_flow.compute_flow.llm.llm_backend import SglangBackend
from omni_flow.compute_flow.llm.request_schema import (
    register_sglang_model_package,
    resolve_request_cache_placeholders,
)
from omni_flow.compute_flow.utils.device import resolve_actor_device

_MODEL_PACKAGE = "omni_flow.examples.qwen3_asr.role_impl.modeling"
_MODEL_ARCH = "Qwen3ASRSplitForConditionalGeneration"
register_sglang_model_package(_MODEL_PACKAGE, arch=_MODEL_ARCH)


class Qwen3ASRSglangBackend(SglangBackend):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.compute_device = resolve_actor_device()

    def _configure_request_cache_config(
        self,
        request_cache_config: Dict[str, Any],
        *,
        model_hidden_size: int,
        model_dtype: str,
    ) -> None:
        """Resolve the Qwen3-ASR decoder width in its explicit cache schema."""
        resolve_request_cache_placeholders(
            request_cache_config,
            model_hidden_size=model_hidden_size,
            model_dtype=model_dtype,
            align_embedding_width=True,
        )


__all__ = ["Qwen3ASRSglangBackend"]
