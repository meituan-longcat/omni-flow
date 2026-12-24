"""Shared engine-agnostic Ascend NPU LLM operators registered in OmniFlow's op registry.

All implementations here depend only on PyTorch and register into
``omni_flow.compute_flow.ops.registry``. Engine adapters (TokenSpeed, SGLang)
resolve these operators through the unified OmniFlow registry instead of
duplicating kernel code or embedding custom kernels inside engine submodules.
"""

from __future__ import annotations

from threading import RLock

from omni_flow.compute_flow.ops.registry import register_op_backend

_LOCK = RLock()
_REGISTERED = False


def register_llm_npu_ops() -> None:
    """Idempotently register all shared NPU LLM operators into OmniFlow's registry."""
    global _REGISTERED
    with _LOCK:
        if _REGISTERED:
            return
        from .activation import _ascend_gdn_gating, _ascend_sigmoid_mul
        from .conv import (
            _ascend_causal_conv1d_prefill,
            _ascend_causal_conv1d_prefill_qkv,
            _ascend_causal_conv1d_update,
        )
        from .gdn import _ascend_gdn_chunk_prefill, _ascend_gdn_decode_step
        from .layernorm import (
            _gated_residual_combine_norm,
            _gated_rmsnorm,
            _gemma_rmsnorm,
            _grouped_gemma_rmsnorm,
            _grouped_rmsnorm,
            _nextn_input_rmsnorm,
        )
        from .qsa import (
            _ascend_qsa_block_scores,
            _ascend_qsa_block_topk_select,
            _ascend_qsa_block_topk_stream,
            _ascend_qsa_sparse_attention,
        )
        from .qsa_indexer import (
            _ascend_qsa_compress_and_store,
            _ascend_qsa_prepare_metadata,
            _ascend_qsa_recent_write,
            _ascend_qsa_selected_slots,
        )
        from .residual import (
            _ascend_hyperconnection_combine,
            _ascend_hyperconnection_mix,
        )

        for op_name, impl in (
            ("llm.activation.sigmoid_mul", _ascend_sigmoid_mul),
            ("llm.attention.gdn_gating", _ascend_gdn_gating),
            ("llm.layernorm.grouped_gemma_rmsnorm", _grouped_gemma_rmsnorm),
            ("llm.layernorm.grouped_rmsnorm", _grouped_rmsnorm),
            ("llm.layernorm.gated_residual_combine_norm", _gated_residual_combine_norm),
            ("llm.layernorm.nextn_input_rmsnorm", _nextn_input_rmsnorm),
            ("llm.layernorm.gemma_rmsnorm", _gemma_rmsnorm),
            ("llm.layernorm.gated_rmsnorm", _gated_rmsnorm),
            ("llm.residual.hyperconnection_mix", _ascend_hyperconnection_mix),
            ("llm.residual.hyperconnection_combine", _ascend_hyperconnection_combine),
            ("llm.conv.causal_conv1d_update", _ascend_causal_conv1d_update),
            ("llm.conv.causal_conv1d_prefill", _ascend_causal_conv1d_prefill),
            ("llm.conv.causal_conv1d_prefill_qkv", _ascend_causal_conv1d_prefill_qkv),
            ("llm.attention.gdn_chunk_prefill", _ascend_gdn_chunk_prefill),
            ("llm.attention.gdn_decode_step", _ascend_gdn_decode_step),
            ("llm.attention.qsa_block_scores", _ascend_qsa_block_scores),
            ("llm.attention.qsa_block_topk_select", _ascend_qsa_block_topk_select),
            ("llm.attention.qsa_block_topk_stream", _ascend_qsa_block_topk_stream),
            ("llm.attention.qsa_sparse_attention", _ascend_qsa_sparse_attention),
            ("llm.attention.qsa_prepare_metadata", _ascend_qsa_prepare_metadata),
            ("llm.attention.qsa_compress_and_store", _ascend_qsa_compress_and_store),
            ("llm.attention.qsa_recent_write", _ascend_qsa_recent_write),
            ("llm.attention.qsa_selected_slots", _ascend_qsa_selected_slots),
        ):
            register_op_backend(op_name, "npu", impl)
        _REGISTERED = True


__all__ = ("register_llm_npu_ops",)
