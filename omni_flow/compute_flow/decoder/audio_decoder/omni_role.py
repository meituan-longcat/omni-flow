"""OmniFlow transport Role for the common streaming decoder engine."""

from __future__ import annotations

from omni_flow.utils.native_runtime.calls import adapter_call, invoke_paired_async, paired_adapter_call
from omni_flow.utils.native_runtime.asyncio import call_native_owned
from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed, clear_completed_frames
from omni_flow.compute_flow.utils.resource_program import resource_program

import asyncio
import importlib
import json
import logging
import os
import time
import uuid
from typing import Any, Dict, Mapping

import torch

from omni_flow.control_flow import native as control_native
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.compute_flow.utils.request_cancellation import await_uninterruptible
from omni_flow.compute_flow.utils.device import create_device_adapter, dtype_from_name
from omni_flow.compute_flow.utils.torch_compile import DecoderCompileConfig

from . import (
    CodecChunk,
    StreamKey,
    StreamingAudioDecoderEngine,
    create_audio_decoder_hook,
)
from .role import _UNSET_STREAM_PRIORITY
from .state_store import StreamStateError, UnknownStreamError

logger = logging.getLogger(__name__)


def _mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be an object")
    return value


class TtsAudioDecoderRole(RoleImpl):
    _DEFAULT_HEALTH_STALL_TIMEOUT_S = 180.0
    """Request-safe decoder Role with model hooks loaded from configuration."""

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        backend = dict((config or {}).get("backend_params", {}))
        device_adapter = create_device_adapter(backend.pop("device", None))
        device_adapter.activate()
        device = device_adapter.device
        dtype_name = str(backend.pop("dtype", "bfloat16"))
        dtype = dtype_from_name(dtype_name, kind="decoder")
        hook_name = str(backend.pop("hook"))
        hook_module = backend.pop("hook_module", None)
        model_path = str(backend.pop("model_path"))
        hook_config = dict(backend.pop("hook_config", {}))
        compile_value = backend.pop("compile", None)
        if compile_value is None and (
            "compile_transformer" in hook_config
            or "compile_cache_dir" in hook_config
        ):
            compile_value = {
                "enabled": bool(hook_config.pop("compile_transformer", False)),
                "cache_dir": hook_config.pop("compile_cache_dir", None),
                "options": {"triton.cudagraphs": False},
            }
            logger.warning(
                "hook_config.compile_transformer is deprecated; use "
                "backend_params.compile"
            )
        compile_config = DecoderCompileConfig.from_mapping(compile_value)

        if hook_module:
            importlib.import_module(str(hook_module))

        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self.replica_epoch = str(backend.pop("replica_epoch", uuid.uuid4().hex))
        hook = create_audio_decoder_hook(
            hook_name,
            model_path,
            device=device,
            dtype=dtype,
            config=hook_config,
            weight_manager=self.memory_manager,
        )
        hook.bind_device_adapter(device_adapter)
        enable_graph = bool(
            backend.pop("enable_graph", backend.pop("enable_cuda_graph", False))
        )
        graph_warmup_steps = int(
            backend.pop("graph_warmup_steps", backend.pop("cuda_graph_warmup_steps", 2))
        )
        stream_priority = backend.pop(
            "stream_priority",
            backend.pop("cuda_stream_priority", _UNSET_STREAM_PRIORITY),
        )
        self.engine = StreamingAudioDecoderEngine(
            hook,
            max_batch_size=int(backend.pop("max_batch_size", 8)),
            max_wait_ms=float(backend.pop("max_wait_ms", 2.0)),
            state_ttl_seconds=backend.pop("state_ttl_seconds", 300.0),
            state_sweep_interval_seconds=backend.pop(
                "state_sweep_interval_seconds", None
            ),
            enable_graph=enable_graph,
            cuda_graph_warmup_steps=graph_warmup_steps,
            compile_config=compile_config,
            stream_priority=stream_priority,
        )
        if backend:
            raise ValueError(f"unknown TTS audio decoder settings: {sorted(backend)}")
        self.decoder_name = hook_name
        self._sweep_min_interval_s = max(
            0.0,
            float((config or {}).get("state_sweep_min_interval_s", 1.0)),
        )
        self._last_sweep_monotonic = 0.0
        self._inline_pcm16_max_samples = int(
            os.environ.get("OMNI_FLOW_DECODER_INLINE_PCM16_MAX_SAMPLES", "0")
        )
        self._inline_pcm_max_samples = int(
            os.environ.get("OMNI_FLOW_DECODER_INLINE_PCM_MAX_SAMPLES", "0")
        )
        self._ttft_diagnostic = (
            os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1"
        )
        from omni_flow.utils.startup import freeze_startup_heap, startup_gc_enabled

        gc_counts = freeze_startup_heap(startup_gc_enabled(config or {}))
        if gc_counts is not None:
            logger.info(
                "[AudioDecoder.gc] role=%s lifetime=process reason=startup "
                "frozen_before=%d frozen_after=%d",
                name,
                *gc_counts,
            )
        self.start()

    async def _close_audio_decoder_engine(self) -> None:
        engine = getattr(self, "engine", None)
        if engine is None:
            return
        port_factory = control_native().NativeCompletionPort
        work = engine.close_async()
        await call_native_owned(work.wait_async, port_factory)
        work.take_result()
        engine.scheduler.require_confirmed()

    async def _stop_backend_before_infrastructure(self) -> None:
        try:
            await super()._stop_backend_before_infrastructure()
        finally:
            await self._close_audio_decoder_engine()

    def stop(self) -> None:
        if not getattr(self, "_started", False):
            engine = getattr(self, "engine", None)
            if engine is not None:
                engine.scheduler.close(wait=True)
            return
        super().stop()

    async def stop_async(self) -> None:
        if not getattr(self, "_started", False):
            await self._close_audio_decoder_engine()
            return
        await super().stop_async()

    def _stream_key(self, meta, params: Mapping[str, Any]) -> StreamKey:
        generation_id = params.get("generation_id")
        if generation_id is None:
            generation_id = meta.meta.get("generation_id") if meta.meta else None
        if generation_id is None:
            generation_id = meta.gc_id
        if not generation_id:
            raise ValueError("decoder input requires generation_id or request rid")
        return StreamKey(
            session_id=str(meta.session_id),
            request_id=str(meta.gc_id or generation_id),
            generation_id=str(generation_id),
            decoder_name=self.decoder_name,
            replica_epoch=self.replica_epoch,
        )

    @resource_program
    def _publish_pcm(self, pcm: torch.Tensor, meta) -> Any:
        is_prequantized_int16 = (
            isinstance(pcm, torch.Tensor) and pcm.dtype == torch.int16
        )
        if (
            isinstance(pcm, torch.Tensor)
            and pcm.device.type == "cpu"
            and pcm.dtype in (torch.float32, torch.int16)
            and pcm.ndim == 1
            and pcm.is_contiguous()
        ):
            pcm = pcm.detach()
        else:
            target_dtype = torch.int16 if is_prequantized_int16 else torch.float32
            pcm = (
                torch.as_tensor(pcm)
                .detach()
                .to(device="cpu", dtype=target_dtype)
                .reshape(-1)
                .contiguous()
            )
        inline_pcm16_limit = getattr(self, "_inline_pcm16_max_samples", None)
        if inline_pcm16_limit is None:
            inline_pcm16_limit = int(
                os.environ.get("OMNI_FLOW_DECODER_INLINE_PCM16_MAX_SAMPLES", "0")
            )
        if inline_pcm16_limit > 0 and pcm.numel() <= inline_pcm16_limit:
            try:
                import pybase64 as base64
            except ImportError:
                import base64
            import numpy as np
            if pcm.dtype == torch.int16:
                arr = pcm.numpy()
                raw = arr.astype("<i2", copy=False).tobytes() if arr.size else b""
            else:
                arr = pcm.numpy()
                if arr.size:
                    clipped = np.clip(arr, np.float32(-1.0), np.float32(1.0))
                    raw = (clipped * np.float32(32767.0)).astype("<i2", copy=False).tobytes()
                else:
                    raw = b""
            return {"__omni_pcm16_b64__": base64.b64encode(raw).decode("ascii")}
        if pcm.dtype == torch.int16:
            pcm = (pcm.to(dtype=torch.float32) / 32767.0).contiguous()
        inline_limit = getattr(self, "_inline_pcm_max_samples", None)
        if inline_limit is None:
            inline_limit = int(
                os.environ.get("OMNI_FLOW_DECODER_INLINE_PCM_MAX_SAMPLES", "0")
            )
        if inline_limit > 0 and pcm.numel() <= inline_limit:
            from omni_flow.data_flow.client.types import AllocationInfo
            return AllocationInfo(
                shape=[int(pcm.numel())],
                dtype="torch.float32",
                device="cpu",
                source=None,
                value=pcm.tolist(),
                is_tensor=True,
            )
        shared = (yield adapter_call(self.memory_manager, "create_output",
            "audio_parts",
            req_id=meta.gc_id,
            session_id=meta.session_id,
            shape=tuple(pcm.shape),
            dtype=pcm.dtype,
            device="cpu",
        ))
        shared.copy_(pcm)
        return shared

    _publish_pcm_async = _publish_pcm.asynchronous

    @resource_program
    def _wrap_response(self, response, sequence_no: int, meta):
        pcm_parts = [part.pcm for part in response.parts]
        all_int16 = bool(pcm_parts) and all(
            isinstance(part, torch.Tensor) and part.dtype == torch.int16
            for part in pcm_parts
        )
        target_dtype = torch.int16 if all_int16 else torch.float32
        if len(pcm_parts) == 1:
            part0 = pcm_parts[0]
            if (
                isinstance(part0, torch.Tensor)
                and part0.device.type == "cpu"
                and part0.dtype == target_dtype
                and part0.ndim == 1
                and part0.is_contiguous()
            ):
                pcm = part0.detach()
            else:
                pcm = (
                    torch.as_tensor(part0)
                    .detach()
                    .to(device="cpu", dtype=target_dtype)
                    .reshape(-1)
                )
        else:
            if not pcm_parts:
                pcm = torch.empty(0, dtype=target_dtype)
            else:
                tensors = [torch.as_tensor(part).detach().reshape(-1) for part in pcm_parts]
                devices = {tensor.device for tensor in tensors}
                if len(devices) == 1:
                    device0 = next(iter(devices))
                    same_device = [
                        tensor if tensor.dtype == target_dtype else tensor.to(dtype=target_dtype)
                        for tensor in tensors
                    ]
                    merged = torch.cat(same_device)
                    pcm = (
                        merged
                        if device0.type == "cpu" and merged.is_contiguous()
                        else merged.to(device="cpu", dtype=target_dtype).contiguous()
                    )
                else:
                    pcm = torch.cat(
                        [tensor.to(device="cpu", dtype=target_dtype) for tensor in tensors]
                    )
        metadata = [part.metadata for part in response.parts]
        return ({
                # Entry accepts one PCM tensor and writes it in order. Merge a
                # finalizer tail here instead of sending a nested tensor list.
                "audio_parts": (yield paired_adapter_call(self, "_publish_pcm", pcm, meta)),
                "sample_rate": (
                    response.parts[0].sample_rate
                    if response.parts
                    else int(getattr(self.engine.hook, "sample_rate", 24000))
                ),
                "sequence_no": sequence_no,
                "decoder_finish": response.finished,
                "decoder_metadata": json.dumps(
                    metadata,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str,
                ),
            })

    _wrap_response_async = _wrap_response.asynchronous

    async def _materialize_context_media(self, context):
        from omni_flow.data_flow.client.media import contains_media_uri
        if not contains_media_uri(context):
            return context
        # JSON context becomes visible only after the role parses its schema.
        # Reuse the original consumer request and its native media lease.
        localized, lease = await self._localize_media_inputs(context)
        try:
            prepared = await self.engine.hook.materialize_context_media(localized)
            if contains_media_uri(prepared):
                raise ValueError("decoder context hook must consume all media references")
            return prepared
        finally:
            if lease is not None:
                await self._release_media_lease_async(lease)

    async def decode(self, meta, input_params: Dict[str, Any]):
        tracker = self._get_health_tracker()
        with tracker.track_work():
            async for output in self._decode_body(meta, input_params):
                yield output

    async def _decode_body(self, meta, input_params: Dict[str, Any]):
        diagnostic = getattr(self, "_ttft_diagnostic", None)
        if diagnostic is None:
            diagnostic = os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1"
        entered = time.perf_counter() if diagnostic else 0.0
        params = (await self._call_memory_manager('get_real_tensor', input_params))
        port_factory = control_native().NativeCompletionPort
        now_mono = time.monotonic()
        last_sweep = float(getattr(self, "_last_sweep_monotonic", 0.0))
        sweep_interval = float(getattr(self, "_sweep_min_interval_s", 1.0))
        if last_sweep <= 0.0 or (now_mono - last_sweep) >= sweep_interval:
            self._last_sweep_monotonic = now_mono
            sweep = self.engine.sweep_expired_async()
            await call_native_owned(sweep.wait_async, port_factory)
            sweep.take_result()
        key = self._stream_key(meta, params)
        sequence_no = int(params.get("sequence_no", 0))
        is_final = bool(params.get("is_final", params.get("finish", False)))
        context = _mapping(params.get("decoder_context"), field="decoder_context")
        reset_stream = bool(context.get("reset_stream", False))
        codes = (
            torch.as_tensor(params["audio_codes"], dtype=torch.long)
            .detach()
            .cpu()
            .contiguous()
        )
        chunk = CodecChunk(
            stream_key=key,
            sequence_no=sequence_no,
            codes=codes,
            is_final=is_final,
            frame_count=params.get("frame_count"),
            metadata=dict(
                _mapping(params.get("decoder_metadata"), field="decoder_metadata")
            ),
        )
        try:
            stream = self.engine.states.snapshot(key)
        except UnknownStreamError:
            stream = None
        if reset_stream:
            if sequence_no != 0:
                raise ValueError("decoder reset_stream requires sequence_no=0")
            # A graph-level cancel can happen while the active call has not yet
            # reached this decoder. In that case there is no decoder task for
            # Role cancellation to abort, but the completed stream state still
            # belongs to the old generation. Reset explicitly when the first
            # post-reset chunk arrives.
            abort = self.engine.abort_async(key)
            await call_native_owned(abort.wait_async, port_factory)
            abort.take_result()
            stream = None
        expected_sequence_no = 0 if stream is None else stream.next_sequence_no
        if stream is not None and stream.leased_sequence_no is not None:
            raise StreamStateError(
                f"decoder stream already has sequence {stream.leased_sequence_no} in flight: "
                f"{key}"
            )
        if sequence_no != expected_sequence_no:
            raise StreamStateError(
                f"decoder received out-of-order chunk for {key}: "
                f"expected sequence {expected_sequence_no}, got {sequence_no}; "
                "SessionLoadBalance must preserve talker yield order"
            )
        logger.debug(
            "audio decoder ingress stream=%s sequence=%d frames=%s final=%s",
            key,
            sequence_no,
            chunk.frame_count,
            is_final,
        )
        prepared = time.perf_counter() if diagnostic else 0.0
        submission = None
        initializing = sequence_no == 0
        try:
            if initializing:
                context = await self._materialize_context_media(context)
                submission = self.engine.begin_async(key, context)
                await call_native_owned(submission.wait_async, port_factory,
                    on_cancel=submission.cancel)
                submission.take_result()
                initializing = False
            submitted = time.perf_counter() if diagnostic else 0.0
            submission = self.engine.submit(chunk)
            await call_native_owned(submission.wait_async, port_factory,
                on_cancel=submission.cancel)
            response = submission.take_result()
            completed = time.perf_counter() if diagnostic else 0.0
        except BaseException as failure:
            # The shared owned wait signals observer cancellation once and
            # joins the same worker receipt before this business cleanup runs.
            # A failed wait registration may still need a cancellation submit.
            if submission is not None and not isinstance(failure, asyncio.CancelledError):
                submission.cancel()
            drain_failure = None
            if submission is not None:
                try:
                    submission.discard_result()
                except BaseException as error:
                    drain_failure = error
            if isinstance(failure, EngineTerminalUnconfirmed):
                raise
            if isinstance(drain_failure, EngineTerminalUnconfirmed):
                raise drain_failure
            # A failed/duplicate begin did not acquire this stream. Preserve an
            # existing stream; cancellation after a successful begin still owns
            # the newly registered state even if the await never returned.
            if not initializing or (
                submission is not None and submission.successful()
            ):
                abort = self.engine.abort_async(key)
                await await_uninterruptible(
                    call_native_owned(abort.wait_async, port_factory)
                )
                abort.take_result()
            clear_completed_frames(failure)
            params = input_params = codes = chunk = context = None
            if drain_failure is not None:
                raise failure from drain_failure
            raise
        logger.debug(
            "audio decoder ingress complete stream=%s sequence=%d final=%s",
            key,
            sequence_no,
            is_final,
        )
        import omni_flow_data_flow_v2_native as native
        output = await invoke_paired_async(native, self, "_wrap_response", (response, sequence_no, meta))
        if diagnostic and sequence_no == 0:
            logger.info(
                "[tts.decoder.first] session=%s generation=%s enter_mono=%.9f "
                "prepared_mono=%.9f submit_mono=%.9f complete_mono=%.9f wrapped_mono=%.9f",
                meta.session_id, key, entered, prepared, submitted, completed,
                time.perf_counter(),
            )
        yield output
