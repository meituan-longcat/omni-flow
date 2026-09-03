"""Dynamically batched, cache-backed text encoder role."""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.cuda_graph import EncoderCUDAGraphRunner
from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
from omni_flow.control_flow.roles.role import RequestMeta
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

    def _create_cuda_graph(
        self, params: Mapping[str, Any]
    ) -> EncoderCUDAGraphRunner:
        # TextEncodingStage performs Python tokenization before model forwards.
        # Hooks can opt into a tensor-only graph later; the default returns no key.
        return EncoderCUDAGraphRunner(
            enabled=bool(params.get("enable_cuda_graph", False)),
            warmup_steps=int(params.get("cuda_graph_warmup_steps", 1)),
            max_entries=int(params.get("cuda_graph_max_entries", 2)),
        )

    @staticmethod
    def _decode_params(params: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        prompt = params.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        # sampling_params/input_extra_infos do not affect text embeddings.
        return prompt, {}

    @staticmethod
    def _normalize_result(result: Any) -> TextEncoderResult:
        if not isinstance(result, TextEncoderResult):
            raise TypeError(
                f"text hook must return TextEncoderResult, got {type(result)!r}"
            )
        result.tensors = {
            name: value.detach().to("cpu").contiguous()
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
            flattened[name] = value.reshape(-1, width).contiguous()
        return flattened

    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> TextEncoderResult | None:
        cached = self._query_cached_tensor_bundle(
            meta,
            storage_name=_CACHE_STORAGE_NAME,
            cache_key=cache_key,
            device="cpu",
        )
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

    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: TextEncoderResult
    ) -> TextEncoderResult:
        flattened = self._flatten_tensors(result)
        metadata = self._cache_json_value(result.metadata)
        pooled, published = self._publish_cached_tensor_bundle(
            meta,
            storage_name=_CACHE_STORAGE_NAME,
            cache_key=cache_key,
            tensors=flattened,
            manifest_fields={
                "original_shapes": result.original_shapes,
                "metadata": metadata if isinstance(metadata, dict) else {},
            },
            device="cpu",
        )
        if not published:
            logger.warning("text encoder cache publish failed key=%s", cache_key)
        return TextEncoderResult(
            tensors=pooled,
            original_shapes=result.original_shapes,
            metadata=result.metadata,
        )

    def _wrap_result(
        self,
        meta: RequestMeta,
        result: TextEncoderResult,
        *,
        pool_backed: bool = False,
    ) -> Dict[str, Any]:
        values = self._flatten_tensors(result)
        if not pool_backed:
            published = {}
            for name, value in values.items():
                shared = self.memory_manager.create_output(
                    name,
                    req_id=meta.gc_id,
                    session_id=meta.session_id,
                    shape=tuple(value.shape),
                    dtype=value.dtype,
                    device="cpu",
                )
                shared.copy_(value)
                published[name] = shared
            values = published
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
        return self.memory_manager.wrap_output_for_return(
            {"prompt_handle": handle, **values}
        )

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
