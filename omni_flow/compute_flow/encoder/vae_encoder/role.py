"""Common dynamically batched VAE image-encoder role."""

from __future__ import annotations

from omni_flow.compute_flow.utils.resource_program import resource_program

import json
from typing import Any, Dict, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.output import (
    preserve_output_declaration,
)
from omni_flow.compute_flow.encoder.role import (
    BatchedEncoderRoleBase,
    packed_output_frames,
)
from omni_flow.control_flow.sdk.role import RequestMeta
from omni_flow.utils import logging

from .base import VaeEncoderResult
from .registry import create_vae_encoder_hook

logger = logging.getLogger(__name__)

_CACHE_BUNDLE_NAME = "__vae_encode_bundle__"
_CACHE_INDEX_NAME = "__vae_encode_index__"


class BatchedVaeEncoderRole(BatchedEncoderRoleBase[VaeEncoderResult]):
    """Own VAE batching/cache/transport while hooks own model semantics."""

    encoder_kind = "vae"
    config_section = "vae_encoder"
    log_namespace = "vae_encoder"
    default_dtype = "bfloat16"
    default_output_name = "vae_latents"
    cache_env = "OMNI_FLOW_VAE_ENCODE_CACHE"
    cache_key_salt = "vae-encode-bundle-v2:"
    cache_payload_names = frozenset(("image", "image_urls", "video"))
    executor_suffix = "vae-forward"
    cuda_graph_default_warmup_steps = 1
    cuda_graph_default_max_entries = 4
    _role_logger = logger

    def _create_hook(
        self,
        *,
        family: str,
        hook_class: str | None,
        model_path: str,
        params: Mapping[str, Any],
    ) -> Any:
        return create_vae_encoder_hook(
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
        payload = params.get("image")
        if isinstance(payload, list):
            payload = payload[0] if payload else None
        if payload is None:
            payload = params.get("image_urls")
            if isinstance(payload, str):
                try:
                    decoded = json.loads(payload)
                    payload = decoded if isinstance(decoded, list) else payload
                except (TypeError, ValueError):
                    pass
        if payload is None:
            payload = params.get("video")
            if isinstance(payload, list) and len(payload) == 1:
                payload = payload[0]
        if payload is None:
            raise ValueError("VAE encoder input requires image, image_urls, or video")
        return payload, dict(params)

    @staticmethod
    def _normalize_result(result: Any) -> VaeEncoderResult:
        if not isinstance(result, VaeEncoderResult):
            raise TypeError(
                f"VAE encoder hook must return VaeEncoderResult, got {type(result)!r}"
            )
        result.embeddings = preserve_output_declaration(
            result.embeddings, result.embeddings.detach().contiguous()
        )
        result.spatial_shapes = (
            result.spatial_shapes.detach().to("cpu", dtype=torch.int32).contiguous()
        )
        result.auxiliary = {
            name: preserve_output_declaration(value, value.detach().contiguous())
            for name, value in result.auxiliary.items()
        }
        return result

    def _result_tensors(self, result: VaeEncoderResult) -> Dict[str, torch.Tensor]:
        spatial_name = str(
            getattr(self, "spatial_output_name", "vae_spatial_shapes")
        )
        reserved = {self.output_name, spatial_name}
        collisions = reserved.intersection(result.auxiliary)
        if collisions:
            raise ValueError(
                f"VAE auxiliary outputs collide with reserved names: {sorted(collisions)}"
            )
        return {
            self.output_name: result.embeddings,
            spatial_name: result.spatial_shapes,
            **result.auxiliary,
        }

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        params = dict((config or {}).get("backend_params", {}) or {})
        self.spatial_output_name = str(
            params.get("spatial_output_name", "vae_spatial_shapes")
        )
        super().__init__(name, graph_path, config, **kwargs)

    @resource_program
    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> VaeEncoderResult | None:
        cached = yield from self._query_resident_tensor_bundle.steps(
            self, meta, storage_name=_CACHE_INDEX_NAME, cache_key=cache_key)
        if cached is None:
            return None
        values, manifest = cached
        latents = values.pop(self.output_name)
        spatial = values.pop(self.spatial_output_name)
        return VaeEncoderResult(
            embeddings=latents,
            spatial_shapes=spatial,
            token_count=int(manifest["token_count"]),
            auxiliary=values,
            metadata=dict(manifest.get("metadata") or {}),
        )

    _query_cached_result_async = _query_cached_result.asynchronous

    @resource_program
    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: VaeEncoderResult
    ) -> VaeEncoderResult:
        metadata = self._cache_json_value(result.metadata)
        pooled, published = yield from self._publish_resident_tensor_bundle.steps(
            self, meta, storage_name=_CACHE_INDEX_NAME, bundle_prefix=_CACHE_BUNDLE_NAME,
            cache_key=cache_key, tensors=self._result_tensors(result),
            manifest_fields={"token_count": int(result.token_count),
                             "metadata": metadata if isinstance(metadata, dict) else {}})
        if not published:
            logger.warning(
                "[vae_encoder.cache] failed to publish rid=%s session=%s key=%s",
                meta.gc_id,
                meta.session_id,
                cache_key,
            )
        latents = pooled.pop(self.output_name)
        spatial = pooled.pop(self.spatial_output_name)
        return VaeEncoderResult(
            embeddings=latents,
            spatial_shapes=spatial,
            token_count=result.token_count,
            auxiliary=pooled,
            metadata=result.metadata,
        )

    _publish_cached_result_async = _publish_cached_result.asynchronous

    def _batch_result_output_frame(self, result: VaeEncoderResult):
        return self._result_tensors(result)

    @packed_output_frames
    @resource_program
    def _wrap_result(
        self,
        meta: RequestMeta,
        result: VaeEncoderResult,
        *,
        pool_backed: bool = False,
    ) -> Dict[str, Any]:
        values = self._result_tensors(result)
        if pool_backed:
            frame: Dict[str, Any] = values
        else:
            frame = yield from self._publish_tensors.steps(self, meta, values)
        return frame

    _wrap_result_async = _wrap_result.asynchronous


__all__ = ["BatchedVaeEncoderRole"]
