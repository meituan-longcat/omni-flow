"""Common dynamically batched VAE image-encoder role."""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.cuda_graph import EncoderCUDAGraphRunner
from omni_flow.compute_flow.encoder.output import (
    declared_output_device,
    preserve_output_declaration,
)
from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
from omni_flow.control_flow.roles.role import RequestMeta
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
    def _create_cuda_graph(params: Mapping[str, Any]) -> EncoderCUDAGraphRunner:
        return EncoderCUDAGraphRunner(
            enabled=bool(params.get("enable_cuda_graph", False)),
            warmup_steps=int(params.get("cuda_graph_warmup_steps", 1)),
            max_entries=int(params.get("cuda_graph_max_entries", 4)),
            verify_replay=bool(params.get("cuda_graph_verify_replay", False)),
            verify_atol=float(params.get("cuda_graph_verify_atol", 1e-2)),
            verify_rtol=float(params.get("cuda_graph_verify_rtol", 1e-2)),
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

    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> VaeEncoderResult | None:
        cached = self._query_cached_tensor_bundle(
            meta,
            storage_name=_CACHE_INDEX_NAME,
            cache_key=cache_key,
            device="cpu",
        )
        if cached is None:
            return None
        values, manifest = cached
        values.pop("__index__", None)
        for bundle in manifest.get("bundles", ()):
            cached_bundle = self._query_cached_tensor_bundle(
                meta,
                storage_name=str(bundle["storage_name"]),
                cache_key=str(bundle["cache_key"]),
                device=str(bundle["device"]),
            )
            if cached_bundle is None:
                return None
            bundle_values, _ = cached_bundle
            values.update(bundle_values)
        latents = values.pop(self.output_name)
        spatial = values.pop(self.spatial_output_name)
        return VaeEncoderResult(
            embeddings=latents,
            spatial_shapes=spatial,
            token_count=int(manifest["token_count"]),
            auxiliary=values,
            metadata=dict(manifest.get("metadata") or {}),
        )

    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: VaeEncoderResult
    ) -> VaeEncoderResult:
        metadata = self._cache_json_value(result.metadata)
        grouped: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, value in self._result_tensors(result).items():
            device = declared_output_device(value) or "cpu"
            if not self.memory_manager.has_local_tmp_pool(device):
                raise RuntimeError(
                    f"VAE output {name!r} declares unavailable device {device!r}"
                )
            grouped.setdefault(device, {})[name] = value

        pooled: Dict[str, torch.Tensor] = {}
        bundles = []
        bundles_published = True
        cpu_tensors = grouped.pop("cpu", {})
        for device, tensors in grouped.items():
            device_name = device.replace(":", "_")
            storage_name = f"{_CACHE_BUNDLE_NAME}_{device_name}"
            bundle_key = f"{cache_key}:device:{device}"
            bundle_values, bundle_published = self._publish_cached_tensor_bundle(
                meta,
                storage_name=storage_name,
                cache_key=bundle_key,
                tensors=tensors,
                device=device,
            )
            pooled.update(bundle_values)
            bundles_published = bundles_published and bundle_published
            bundles.append(
                {
                    "device": device,
                    "storage_name": storage_name,
                    "cache_key": bundle_key,
                }
            )

        index_values, index_published = self._publish_cached_tensor_bundle(
            meta,
            storage_name=_CACHE_INDEX_NAME,
            cache_key=cache_key,
            tensors=cpu_tensors or {"__index__": torch.zeros(1, dtype=torch.uint8)},
            manifest_fields={
                "token_count": int(result.token_count),
                "metadata": metadata if isinstance(metadata, dict) else {},
                "bundles": bundles,
            },
            device="cpu",
        )
        index_values.pop("__index__", None)
        pooled.update(index_values)
        published = bundles_published and index_published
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
            frame = {}
            copied_devices = set()
            for name, value in values.items():
                device = declared_output_device(value) or "cpu"
                if not self.memory_manager.has_local_tmp_pool(device):
                    raise RuntimeError(
                        f"VAE output {name!r} declares unavailable device {device!r}"
                    )
                shared = self.memory_manager.create_output(
                    name,
                    req_id=meta.gc_id,
                    session_id=meta.session_id,
                    shape=tuple(value.shape),
                    dtype=value.dtype,
                    device=device,
                )
                shared.copy_(value)
                if shared.device.type != "cpu":
                    copied_devices.add(shared.device)
                frame[name] = shared
            for device in copied_devices:
                # Publish only after accelerator copies are visible to other
                # processes opening the allocation.
                torch.get_device_module(device).synchronize(device)
        return self.memory_manager.wrap_output_for_return(frame)

    async def encode(self, batch, batch_rid=None):
        del batch_rid
        return await self._encode_dynamic_batch(batch)


__all__ = ["BatchedVaeEncoderRole"]
