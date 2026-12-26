# SPDX-License-Identifier: Apache-2.0
"""Register OmniFlow's out-of-tree operators and attention backend into SGLang.

Uses SGLang's official extension registries (``add_attention_backend_choices``,
``register_attention_backend``, and ``unquant`` BF16 GEMV override) so SGLang
never imports OmniFlow and needs zero custom-mask or bias-GEMV kernel code.
"""

from __future__ import annotations

from threading import RLock

from omni_flow.compute_flow.utils.device import (
    default_accelerator_type,
    get_device_backend,
)
from omni_flow.utils import logging

logger = logging.getLogger(__name__)

_LOCK = RLock()
_REGISTERED = False


def _register_attention_backends() -> None:
    from sglang.srt.arg_groups import choices as sglang_choices
    from sglang.srt.layers.attention import attention_registry

    if "omni_extend" not in sglang_choices.ATTENTION_BACKEND_CHOICES:
        sglang_choices.add_attention_backend_choices(["omni_extend"])
    if "omni_extend" not in sglang_choices.DETERMINISTIC_ATTENTION_BACKEND_CHOICES:
        sglang_choices.add_deterministic_attention_backend_choices(["omni_extend"])
    if "omni_extend" not in sglang_choices.RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND:
        sglang_choices.add_radix_supported_deterministic_attention_backend_choices(["omni_extend"])

    def _create_omni_extend_backend(runner):
        from omni_flow.compute_flow.llm.backends.sglang.attention_backend import (
            create_sglang_extend_attention_backend,
        )

        return create_sglang_extend_attention_backend(runner)

    attention_registry.register_attention_backend("omni_extend")(_create_omni_extend_backend)

    # Wrap the registered "triton" factory so existing configs selecting
    # ``attention_backend: triton`` under an OmniFlow RequestCache automatically
    # obtain OmniExtendAttentionBackend (FA3 full/segmented + compact fallback)
    # while keeping SGLang's TritonAttnBackend completely clean of compact masks.
    orig_triton = attention_registry.ATTENTION_BACKENDS.get("triton")
    if orig_triton is not None and not getattr(orig_triton, "_omni_extend_wrapped", False):

        def _create_triton_with_omni_extend(runner):
            server_args = getattr(runner, "server_args", None)
            has_omni_hook = (
                getattr(runner, "request_cache", None) is not None
                or bool(getattr(server_args, "enable_omni_kv_cache", False))
                or bool(getattr(server_args, "enable_request_cache", False))
            )
            if (
                has_omni_hook
                and not getattr(runner, "use_mla_backend", False)
            ):
                return _create_omni_extend_backend(runner)
            return orig_triton(runner)

        _create_triton_with_omni_extend._omni_extend_wrapped = True
        attention_registry.ATTENTION_BACKENDS["triton"] = _create_triton_with_omni_extend

    orig_ascend = attention_registry.ATTENTION_BACKENDS.get("ascend")
    if orig_ascend is not None and not getattr(orig_ascend, "_omni_extend_wrapped", False):

        def _create_ascend_with_omni_extend(runner):
            server_args = getattr(runner, "server_args", None)
            has_omni_hook = (
                getattr(runner, "request_cache", None) is not None
                or bool(getattr(server_args, "enable_omni_kv_cache", False))
                or bool(getattr(server_args, "enable_request_cache", False))
            )
            if has_omni_hook and not getattr(runner, "use_mla_backend", False):
                return _create_omni_extend_backend(runner)
            return orig_ascend(runner)

        _create_ascend_with_omni_extend._omni_extend_wrapped = True
        attention_registry.ATTENTION_BACKENDS["ascend"] = _create_ascend_with_omni_extend

    orig_fa3 = attention_registry.ATTENTION_BACKENDS.get("fa3")
    if orig_fa3 is not None and not getattr(orig_fa3, "_omni_fa3_fp8_wrapped", False):

        def _create_fa3_with_optional_fp8_prefill(runner):
            from omni_flow.compute_flow.llm.backends.sglang.fa3_fp8_prefill import (
                create_fa3_fp8_prefill_backend,
                fa3_fp8_prefill_enabled,
            )

            if fa3_fp8_prefill_enabled():
                return create_fa3_fp8_prefill_backend(runner)
            return orig_fa3(runner)

        _create_fa3_with_optional_fp8_prefill._omni_fa3_fp8_wrapped = True
        attention_registry.ATTENTION_BACKENDS["fa3"] = _create_fa3_with_optional_fp8_prefill


def _register_bf16_gemv_operator() -> None:
    """Hook OmniFlow's bias-capable Hopper SM90 BF16 GEMV into SGLang unquant."""
    from sglang.srt.layers.quantization import unquant

    register_fn = getattr(unquant, "register_hopper_bf16_gemv_provider", None)
    if callable(register_fn):
        from omni_flow.compute_flow.ops.gemm.hopper_bf16_gemv import (
            hopper_bf16_gemv,
            use_hopper_bf16_gemv,
        )

        register_fn(hopper_bf16_gemv, use_hopper_bf16_gemv, supports_bias=True)


def register_sglang_extensions() -> None:
    """Idempotently register all OmniFlow out-of-tree SGLang operators/backends."""
    global _REGISTERED
    with _LOCK:
        if _REGISTERED:
            return
        from omni_flow.compute_flow.ops.llm_npu import register_llm_npu_ops
        from omni_flow.compute_flow.llm.backends.sglang.online_block_fp8 import (
            register_online_block_fp8,
        )

        register_llm_npu_ops()
        _register_attention_backends()
        _register_bf16_gemv_operator()
        register_online_block_fp8()
        _REGISTERED = True
        logger.debug("Registered OmniFlow out-of-tree SGLang extensions")


__all__ = ("register_sglang_extensions",)
