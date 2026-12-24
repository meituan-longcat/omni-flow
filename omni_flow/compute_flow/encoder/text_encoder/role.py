"""Dynamically batched, cache-backed text encoder role."""

from __future__ import annotations

from omni_flow.utils.native_runtime.calls import adapter_call, paired_adapter_call
from omni_flow.compute_flow.utils.resource_program import resource_program

import json
from typing import Any, Dict, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
from omni_flow.compute_flow.encoder.output import preserve_output_declaration
from omni_flow.control_flow.sdk.role import RequestMeta
from omni_flow.utils import logging

from .base import TextEncoderResult
from .registry import create_text_encoder_hook

logger = logging.getLogger(__name__)

_CACHE_STORAGE_NAME = "__text_encode_bundle__"
_DEFAULT_HOOK = (
    "omni_flow.compute_flow.encoder.text_encoder.sglang_hook."
    "SglangTextEncoderHook"
)


class BatchedTextEncoderRole(BatchedEncoderRoleBase[TextEncoderResult]):
    encoder_kind = "text"
    config_section = "text_encoder"
    log_namespace = "text_encoder"
    default_dtype = "bfloat16"
    default_output_name = "prompt_embeds"
    cache_env = "OMNI_FLOW_TEXT_ENCODE_CACHE"
    cache_key_salt = "text-encode-bundle-v1:"
    cache_payload_names = frozenset(("prompt",))
    executor_suffix = "text-forward"
    encode_interface_name = "encode_prompt"
    cuda_graph_default_warmup_steps = 1
    cuda_graph_default_max_entries = 2
    _role_logger = logger

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        normalized = dict(config or {})
        backend = dict(normalized.get("backend_params", {}) or {})
        backend.setdefault("hook_class", _DEFAULT_HOOK)
        normalized["backend_params"] = backend
        kwargs.setdefault("dp_size", int(backend.get("dp_size", 1) or 1))
        kwargs.setdefault("only_master_serve", False)
        super().__init__(name, graph_path, normalized, **kwargs)

    def _create_hook(
        self,
        *,
        family: str,
        hook_class: str | None,
        model_path: str,
        params: Mapping[str, Any],
    ) -> Any:
        return create_text_encoder_hook(
            family or None,
            model_path,
            hook_class=hook_class,
            device=self.device,
            dtype=self.dtype,
            config=params,
            weight_manager=self.memory_manager,
        )

    @staticmethod
    def _decode_params(params: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        prompt = params.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        # sampling_params/input_extra_infos do not affect text embeddings; keep
        # explicit text-conditioning options (e.g. negative_prompt, max_length).
        ignored = {"prompt", "sampling_params", "input_extra_infos"}
        options = {
            key: value
            for key, value in params.items()
            if key not in ignored and not str(key).startswith("_")
        }
        return prompt, options

    @staticmethod
    def _normalize_result(result: Any) -> TextEncoderResult:
        if not isinstance(result, TextEncoderResult):
            raise TypeError(
                f"text hook must return TextEncoderResult, got {type(result)!r}"
            )
        result.tensors = {
            name: preserve_output_declaration(value, value.detach().contiguous())
            for name, value in result.tensors.items()
        }
        if not result.original_shapes:
            result.original_shapes = {
                name: list(value.shape) for name, value in result.tensors.items()
            }
        return result

    @staticmethod
    def _flatten_tensors(result: TextEncoderResult) -> Dict[str, torch.Tensor]:
        flattened = {}
        for name, value in result.tensors.items():
            width = int(value.shape[-1]) if value.ndim else 1
            flattened[name] = preserve_output_declaration(value, value.reshape(-1, width).contiguous())
        return flattened

    @resource_program
    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> TextEncoderResult | None:
        cached = yield from self._query_resident_tensor_bundle.steps(
            self, meta, storage_name=_CACHE_STORAGE_NAME, cache_key=cache_key)
        if cached is None:
            return None
        tensors, manifest = cached
        return TextEncoderResult(
            tensors=tensors,
            original_shapes={
                name: list(shape)
                for name, shape in (manifest.get("original_shapes") or {}).items()
            },
            metadata=dict(manifest.get("metadata") or {}),
        )

    _query_cached_result_async = _query_cached_result.asynchronous

    @resource_program
    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: TextEncoderResult
    ) -> TextEncoderResult:
        flattened = self._flatten_tensors(result)
        metadata = self._cache_json_value(result.metadata)
        pooled, published = yield from self._publish_resident_tensor_bundle.steps(
            self, meta, storage_name=_CACHE_STORAGE_NAME, cache_key=cache_key,
            tensors=flattened, manifest_fields={
                "original_shapes": result.original_shapes,
                "metadata": metadata if isinstance(metadata, dict) else {},
            })
        if not published:
            logger.warning("text encoder cache publish failed key=%s", cache_key)
        return TextEncoderResult(
            tensors=pooled,
            original_shapes=result.original_shapes,
            metadata=result.metadata,
        )

    _publish_cached_result_async = _publish_cached_result.asynchronous

    @resource_program
    def _wrap_result(
        self,
        meta: RequestMeta,
        result: TextEncoderResult,
        *,
        pool_backed: bool = False,
    ) -> Dict[str, Any]:
        values = self._flatten_tensors(result)
        if not pool_backed:
            values = yield from self._publish_tensors.steps(self, meta, values)
        shapes = result.original_shapes or {
            name: list(value.shape) for name, value in values.items()
        }
        handle = json.dumps(
            {
                "session_id": meta.session_id,
                "gc_id": meta.gc_id,
                "upstream_keys": list(values),
                "upstream_shapes": shapes,
            },
            ensure_ascii=False,
        )
        return ({"prompt_handle": handle, **values})

    _wrap_result_async = _wrap_result.asynchronous

    async def encode_prompt(self, batch_or_meta, input_or_batch_rid=None):
        is_single = isinstance(batch_or_meta, RequestMeta)
        batch = (
            {"single": (batch_or_meta, input_or_batch_rid)}
            if is_single
            else batch_or_meta
        )
        output = await self._encode_dynamic_batch(batch)
        return output["single"] if is_single else output


TextEncoderBackend = BatchedTextEncoderRole

__all__ = ["BatchedTextEncoderRole", "TextEncoderBackend"]
