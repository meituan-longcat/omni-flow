"""OmniFlow role implementing true device-side audio encoder batching."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.role import BatchedEncoderRoleBase
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.utils import logging

from .base import AudioEncoderOutput, AudioEncoderResult, AudioReferenceArtifact
from ..cuda_graph import EncoderCUDAGraphRunner
from .registry import create_audio_encoder_hook
from .compile import AudioEncoderCompileRunner

logger = logging.getLogger(__name__)

_AUDIO_CACHE_BUNDLE_PARAM = "__audio_encode_bundle__"

AudioRoleResult = AudioEncoderOutput | Dict[str, torch.Tensor]


class BatchedAudioEncoderRole(BatchedEncoderRoleBase[AudioRoleResult]):
    """Generic audio runtime; model-family behavior is supplied by a hook."""

    encoder_kind = "audio"
    config_section = "audio_encoder"
    log_namespace = "audio_encoder"
    default_dtype = "float16"
    default_output_name = "audio_emb"
    cache_env = "OMNI_FLOW_AUDIO_ENCODE_CACHE"
    cache_key_salt = "audio-encode-bundle-v1:"
    cache_payload_names = frozenset(("audio",))
    executor_suffix = "batched-forward"
    _role_logger = logger

    def _create_hook(
        self,
        *,
        family: str,
        hook_class: str | None,
        model_path: str,
        params: Mapping[str, Any],
    ) -> Any:
        return create_audio_encoder_hook(
            family or None,
            model_path,
            device=self.device,
            dtype=self.dtype,
            config=params,
            weight_manager=self.memory_manager,
            hook_class=hook_class,
        )

    def _initialize_compile_runtime(
        self, compile_config: Any, params: Mapping[str, Any]
    ) -> None:
        graph_enabled = bool(params.get("enable_cuda_graph", False))
        self.compile_runner = AudioEncoderCompileRunner(
            self.device,
            compile_config,
            device_graph_enabled=graph_enabled,
        )
        specs = tuple(self.hook.compile_specs())
        if not specs:
            return
        logger.info("audio encoder compile startup begin regions=%d", len(specs))
        compiled = self.compile_runner.compile_all(specs)
        logger.info(
            "audio encoder compile startup complete compiled=%d eager=%d",
            compiled,
            len(specs) - compiled,
        )

    @staticmethod
    def _create_cuda_graph(params: Mapping[str, Any]) -> EncoderCUDAGraphRunner:
        return EncoderCUDAGraphRunner(
            enabled=bool(params.get("enable_cuda_graph", False)),
            warmup_steps=int(params.get("cuda_graph_warmup_steps", 2)),
        )

    @staticmethod
    def _unwrap_audio(params: Mapping[str, Any]) -> Any:
        payload = params.get("audio")
        if isinstance(payload, list):
            payload = payload[0] if payload else None
        if payload is None:
            raise ValueError("batched audio encoder input is missing 'audio'")
        return payload

    def _decode_params(self, params: Mapping[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        return self._unwrap_audio(params), dict(params)

    def _cache_key(self, payload: Any, options: Mapping[str, Any]) -> str | None:
        """Compatibility surface used by cache tests and external diagnostics."""

        return self._build_cache_key(payload, options)

    def _member_cache_key(
        self, payload: Any, options: Mapping[str, Any]
    ) -> str | None:
        return self._cache_key(payload, options)

    def _normalize_result(self, result: Any) -> AudioEncoderOutput:
        if isinstance(result, AudioEncoderResult):
            result.embedding = result.embedding.detach().to("cpu").contiguous()
            result.auxiliary = {
                name: value.detach().to("cpu").contiguous()
                for name, value in result.auxiliary.items()
            }
            if result.reference_artifact is not None:
                result.reference_artifact = result.reference_artifact.detach_cpu()
            return result
        if isinstance(result, AudioReferenceArtifact):
            return result.detach_cpu()
        raise TypeError(
            "audio hook split must return AudioEncoderResult or "
            f"AudioReferenceArtifact, got {type(result)!r}"
        )

    def _result_tensors(self, result: AudioEncoderOutput) -> Dict[str, torch.Tensor]:
        if isinstance(result, AudioEncoderResult):
            values = {self.output_name: result.embedding}
            collisions = set(values).intersection(result.auxiliary)
            if collisions:
                raise ValueError(
                    "audio auxiliary output names collide with encoder outputs: "
                    f"{sorted(collisions)}"
                )
            values.update(result.auxiliary)
            artifact = result.reference_artifact
        else:
            values = {}
            artifact = result
        if artifact is not None:
            collisions = set(values).intersection(artifact.tensors)
            if collisions:
                raise ValueError(
                    "audio reference output names collide with encoder outputs: "
                    f"{sorted(collisions)}"
                )
            values.update(artifact.tensors)
        return values

    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> AudioRoleResult | None:
        cached = self._query_cached_tensor_bundle(
            meta,
            storage_name=_AUDIO_CACHE_BUNDLE_PARAM,
            cache_key=cache_key,
            device="cpu",
        )
        return None if cached is None else cached[0]

    # Kept as a compatibility alias for callers written before the common
    # batched-encoder base was introduced.
    _query_cached_tensors = _query_cached_result

    def _publish_cached_tensors(
        self,
        meta: RequestMeta,
        cache_key: str,
        tensors: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return self._publish_cached_result(meta, cache_key, dict(tensors))

    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: AudioRoleResult
    ) -> AudioRoleResult:
        tensors = result if isinstance(result, dict) else self._result_tensors(result)
        pooled, published = self._publish_cached_tensor_bundle(
            meta,
            storage_name=_AUDIO_CACHE_BUNDLE_PARAM,
            cache_key=cache_key,
            tensors=tensors,
            device="cpu",
        )
        if not published:
            logger.warning(
                "[audio_encoder.cache] failed to publish rid=%s session=%s key=%s",
                meta.gc_id,
                meta.session_id,
                cache_key,
            )
        return pooled

    def _publish_tensor(
        self, name: str, tensor: torch.Tensor, meta: RequestMeta
    ) -> torch.Tensor:
        shared = self.memory_manager.create_output(
            name,
            req_id=meta.gc_id,
            session_id=meta.session_id,
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            device="cpu",
        )
        shared.copy_(tensor)
        return shared

    def _publish_reference(
        self,
        artifact: AudioReferenceArtifact,
        meta: RequestMeta,
        frame: Dict[str, Any],
    ) -> None:
        collisions = set(frame).intersection(artifact.tensors)
        if collisions:
            raise ValueError(
                "audio reference output names collide with encoder outputs: "
                f"{sorted(collisions)}"
            )
        for name, tensor in artifact.tensors.items():
            frame[name] = self._publish_tensor(name, tensor, meta)

    def _wrap_result(
        self,
        meta: RequestMeta,
        result: AudioRoleResult,
        *,
        pool_backed: bool = False,
    ) -> Dict[str, Any]:
        tensors = result if isinstance(result, dict) else self._result_tensors(result)
        frame = (
            dict(tensors)
            if pool_backed
            else {
                name: self._publish_tensor(name, tensor, meta)
                for name, tensor in tensors.items()
            }
        )
        return self.memory_manager.wrap_output_for_return(frame)

    # Compatibility alias retained for tests and downstream subclasses.
    _wrap_tensors = _wrap_result

    async def encode(
        self,
        batch: Dict[str, Tuple[RequestMeta, Dict[str, Any]]],
        batch_rid: str,
    ) -> Dict[str, Dict[str, Any]]:
        del batch_rid
        return await self._encode_dynamic_batch(batch)


__all__ = ["BatchedAudioEncoderRole"]
