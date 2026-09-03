"""Omni Flow policy for embedding-driven SGLang model runners."""

from __future__ import annotations

from typing import Any, Dict, Tuple


# Omni Flow owns modality preprocessing, encoder batching, feature transport,
# and multimodal cache lifecycle. These SGLang options activate a second,
# incompatible encoder-disaggregation or multimodal-processing path.
SGLANG_NATIVE_MM_ARGS = frozenset(
    {
        "encoder_only",
        "language_only",
        "encoder_transfer_backend",
        "encoder_urls",
        "enable_adaptive_dispatch_to_encoder",
        "enable_broadcast_mm_inputs_process",
        "enable_prefix_mm_cache",
        "mm_enable_dp_encoder",
        "mm_process_config",
        "limit_mm_data_per_request",
        "enable_mm_global_cache",
        "keep_mm_feature_on_device",
        "mm_attention_backend",
        "enable_multimodal",
    }
)


def strip_sglang_native_mm_args(params: Dict[str, Any]) -> Tuple[str, ...]:
    """Remove SGLang-native EPD/MM arguments from an Omni Flow runner config."""

    removed = tuple(sorted(SGLANG_NATIVE_MM_ARGS.intersection(params)))
    for name in removed:
        params.pop(name, None)
    return removed


def configure_omni_language_only(server_args: Any) -> Any:
    """Cache a language-only ModelConfig without enabling SGLang runtime EPD.

    SGLang overloads ``ServerArgs.language_only`` with two meanings: it marks
    the HF model config as language-only, but it also starts encoder
    disaggregation receivers in the tokenizer/scheduler. Omni Flow needs only
    the former because encoded modality features arrive through RequestCache.
    Materialize ModelConfig under a scoped ``language_only=True`` and restore
    the runtime flag to False before Engine processes are launched.
    """

    server_args.enable_multimodal = False
    server_args.encoder_only = False
    server_args.language_only = False
    server_args.encoder_urls = []
    server_args.enable_adaptive_dispatch_to_encoder = False
    server_args.enable_broadcast_mm_inputs_process = False
    server_args.enable_prefix_mm_cache = False
    server_args.mm_enable_dp_encoder = False
    server_args.mm_process_config = None
    server_args.limit_mm_data_per_request = None
    server_args.enable_mm_global_cache = False
    server_args.keep_mm_feature_on_device = False
    server_args.mm_attention_backend = None

    # prepare_server_args() may have materialized ModelConfig before this
    # policy was applied (for example while normalizing CUDA graph options).
    if hasattr(server_args, "model_config"):
        delattr(server_args, "model_config")

    server_args.language_only = True
    try:
        model_config = server_args.get_model_config()
    finally:
        # Runtime must observe False or SGLang creates its native EPD receiver.
        server_args.language_only = False

    model_config.hf_config.language_only = True
    model_config.hf_config.encoder_only = False
    return model_config


__all__ = [
    "SGLANG_NATIVE_MM_ARGS",
    "configure_omni_language_only",
    "strip_sglang_native_mm_args",
]
