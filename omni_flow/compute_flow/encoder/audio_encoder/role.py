"""OmniFlow role implementing true device-side audio encoder batching."""

from __future__ import annotations

from omni_flow.utils.native_runtime.calls import paired_adapter_call, business_call
from omni_flow.compute_flow.utils.resource_program import resource_program, invoke_compute_async

from omni_flow.control_flow.sdk import compute_observability as _compute_obs

import asyncio
import os
import time
from typing import Any, Dict, Mapping, Tuple

import torch

from omni_flow.compute_flow.encoder.role import packed_output_frames
from omni_flow.compute_flow.encoder.role import (
    BatchedEncoderRoleBase,
    EncoderBatchMember,
)
from omni_flow.control_flow.sdk.batching import DynamicBatchAdmission
from omni_flow.compute_flow.encoder.output import preserve_output_declaration
from omni_flow.control_flow.sdk.role import RequestMeta
from omni_flow.utils import logging

from .base import AudioEncoderOutput, AudioEncoderResult, AudioReferenceArtifact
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

    def _initialize_execution_runtime(
        self, name: str, config: Mapping[str, Any]
    ) -> None:
        super()._initialize_execution_runtime(name, config)
        prepare_workers = int(
            config.get("prepare_workers", min(4, os.cpu_count() or 1))
        )
        if prepare_workers < 1:
            raise ValueError("audio_encoder.prepare_workers must be >= 1")
        from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor
        self._prepare_executor = ComputeExecutor(prepare_workers, device_adapter=None)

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
        # Match execution in _run_hook_batch. Hooks choose whether examples
        # represent ordinary collated inputs or inference intermediates.
        with torch.inference_mode():
            compiled = self.compile_runner.compile_all(specs)
        logger.info(
            "audio encoder compile startup complete compiled=%d eager=%d",
            compiled,
            len(specs) - compiled,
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
            def normalize_tensor(value: torch.Tensor) -> torch.Tensor:
                normalized = value.detach().contiguous()
                return preserve_output_declaration(value, normalized)

            result.embedding = normalize_tensor(result.embedding)
            result.auxiliary = {
                name: normalize_tensor(value)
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

    async def _prepare_dynamic_batch(
        self, interface_name: str, meta: RequestMeta, input_params: Any
    ) -> DynamicBatchAdmission | None:
        """Decode independent audio payloads concurrently before batching."""

        trace = os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1"
        started = time.perf_counter() if trace else 0.0
        admission = await super()._prepare_dynamic_batch_async(
            interface_name, meta, input_params
        )
        admitted = time.perf_counter() if trace else 0.0
        if admission is None or admission.completed:
            if trace:
                logger.info("[ttft.encoder.admission] session=%s complete=True begin_mono=%.9f end_mono=%.9f cache_ms=%.3f media_ms=0 prepare_ms=0", meta.session_id, started, admitted, (admitted-started)*1000)
            return admission
        if not getattr(self.hook, "prepare_in_admission", True):
            return admission
        member = admission.input_params
        if not isinstance(member, EncoderBatchMember):
            raise TypeError("audio batch admission must contain EncoderBatchMember")
        # MM reads must finish on native owned Futures before CPU preparation.
        payload = await self._materialize_encoder_payload(member.payload, meta)
        materialized = time.perf_counter() if trace else 0.0
        prepared = await self._prepare_executor.call(
            (
                _compute_obs.bind(self.hook.prepare, "audio_encoder/prepare")
                if _compute_obs.enabled()
                else self.hook.prepare
            ),
            payload,
            member.options,
        )
        if trace:
            ended = time.perf_counter()
            logger.info("[ttft.encoder.admission] session=%s complete=False begin_mono=%.9f end_mono=%.9f cache_ms=%.3f media_ms=%.3f prepare_ms=%.3f", meta.session_id, started, ended, (admitted-started)*1000, (materialized-admitted)*1000, (ended-materialized)*1000)
        return DynamicBatchAdmission.enqueue(
            EncoderBatchMember(
                payload,
                member.options,
                member.cache_key,
                prepared,
            )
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

    @resource_program
    def _query_cached_result(
        self, meta: RequestMeta, cache_key: str
    ) -> AudioRoleResult | None:
        cached = yield from self._query_resident_tensor_bundle.steps(
            self, meta, storage_name=_AUDIO_CACHE_BUNDLE_PARAM, cache_key=cache_key)
        if cached is None:
            return None
        values, manifest = cached
        return values

    _query_cached_result_async = _query_cached_result.asynchronous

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

    @resource_program
    def _publish_cached_result(
        self, meta: RequestMeta, cache_key: str, result: AudioRoleResult
    ) -> AudioRoleResult:
        tensors = result if isinstance(result, dict) else self._result_tensors(result)
        pooled, published = yield from self._publish_resident_tensor_bundle.steps(
            self, meta, storage_name=_AUDIO_CACHE_BUNDLE_PARAM, bundle_prefix=_AUDIO_CACHE_BUNDLE_PARAM,
            cache_key=cache_key, tensors=tensors)
        if not published:
            logger.warning(
                "[audio_encoder.cache] failed to publish rid=%s session=%s key=%s",
                meta.gc_id,
                meta.session_id,
                cache_key,
            )
        return pooled

    _publish_cached_result_async = _publish_cached_result.asynchronous

    @resource_program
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
            frame[name] = (yield paired_adapter_call(self, "_publish_tensor", name, tensor, meta))

    _publish_reference_async = _publish_reference.asynchronous

    def _batch_result_output_frame(self, result):
        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        # Standard references publish only their explicitly named tensors.
        # Preserve actual publication/placement overrides on their own path.
        for name in ("_publish_reference", "_publish_tensor"):
            if not self._is_default_paired_method(name, BatchedAudioEncoderRole):
                return None
        if not is_default_hook(self._output_device, BatchedAudioEncoderRole._output_device):
            return None
        return result if isinstance(result, dict) else self._result_tensors(result)

    @packed_output_frames
    @resource_program
    def _wrap_result(
        self,
        meta: RequestMeta,
        result: AudioRoleResult,
        *,
        pool_backed: bool = False,
    ) -> Dict[str, Any]:
        tensors = result if isinstance(result, dict) else self._result_tensors(result)
        artifact = (
            result if isinstance(result, AudioReferenceArtifact)
            else result.reference_artifact if isinstance(result, AudioEncoderResult)
            else None
        )
        if pool_backed:
            frame = dict(tensors)
        else:
            ordinary_tensors = {
                name: tensor for name, tensor in tensors.items()
                if artifact is None or name not in artifact.tensors
            }
            frame = yield from self._publish_tensors.steps(
                self,
                meta,
                ordinary_tensors,
                device_resolver=self._output_device,
            )
            if artifact is not None:
                (yield paired_adapter_call(self, "_publish_reference", artifact, meta, frame))
        return frame

    _wrap_result_async = _wrap_result.asynchronous

    # Compatibility alias retained for tests and downstream subclasses.
    _wrap_tensors = _wrap_result

    async def align(self, meta: RequestMeta, input_params: Mapping[str, Any]):
        """Dispatch an optional alignment operation to the model hook."""

        try:
            values = (await self._call_memory_manager('get_real_tensor', input_params, flatten=True))
        except TypeError:
            values = (await self._call_memory_manager('get_real_tensor', input_params))
        if not isinstance(values, Mapping):
            raise TypeError("audio alignment inputs must resolve to a mapping")

        @resource_program
        @torch.inference_mode()
        def run_alignment():
            self.device_adapter.activate()
            from omni_flow.utils.native_runtime.callbacks import is_async_callable
            callback = self.hook.align_async
            if not is_async_callable(callback):
                raise TypeError("audio alignment requires an async align_async hook")
            # Pure local lookup of the graph call's existing native handle;
            # allocation, transport and completion still await native Futures.
            resource_context = (self.memory_manager, self.memory_manager.resolve_request(meta.gc_id, meta.session_id))
            from functools import partial
            result = yield business_call(partial(callback, resource_context=resource_context), values)
            if not isinstance(result, Mapping):
                raise TypeError(
                    f"audio hook align() must return a mapping, got {type(result)!r}"
                )
            return dict(result)

        # Repeated alignment calls may own a native engine/socket. Keep their
        # numerical phases on one shared compute owner while MM waits suspend.
        if getattr(self, "_alignment_session", None) is None:
            import omni_flow_data_flow_v2_native as native
            self._alignment_session = native.NativeBusinessSession()
        try:
            result = await _compute_obs.await_observed(
                invoke_compute_async(run_alignment.asynchronous,
                                     business_session=self._alignment_session),
                _compute_obs.capture(), "audio_encoder/alignment")
        except Exception:
            logger.exception(
                "[audio_encoder.align] hook failed rid=%s session=%s",
                meta.gc_id,
                meta.session_id,
            )
            raise
        yield result


__all__ = ["BatchedAudioEncoderRole"]
