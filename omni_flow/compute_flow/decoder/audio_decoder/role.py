"""Framework-neutral engine used by an OmniFlow audio decoder role adapter."""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.backend import model_forward
from functools import partial as _model_partial

import logging
import os
import time
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.decoder.graph import (
    StaticDecoderGraphRunner,
    create_decoder_graph_runner,
)
from omni_flow.compute_flow.utils.torch_compile import (
    DecoderCompileConfig,
    DecoderCompileRunner,
)

from .base import AudioDecoderHook

from .scheduler import StreamingMicroBatchScheduler
from .state_store import StreamStateStore
from .types import CodecChunk, DecodeResponse, StreamKey

logger = logging.getLogger(__name__)

_UNSET_STREAM_PRIORITY = object()


def _parse_stream_priority(value: Any, *, source: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{source} must be an integer or None, got bool")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"none", "default"}:
            return None
        return int(stripped)
    return int(value)


def _resolve_stream_priority(
    hook: AudioDecoderHook,
    *,
    graph_enabled: bool,
    stream_priority: Any = _UNSET_STREAM_PRIORITY,
) -> int | None:
    if stream_priority is not _UNSET_STREAM_PRIORITY:
        return _parse_stream_priority(stream_priority, source="stream_priority")
    hook_priority = getattr(hook, "stream_priority", _UNSET_STREAM_PRIORITY)
    if hook_priority is not _UNSET_STREAM_PRIORITY:
        return _parse_stream_priority(hook_priority, source="hook.stream_priority")
    legacy_hook_priority = getattr(
        hook, "cuda_stream_priority", _UNSET_STREAM_PRIORITY
    )
    if legacy_hook_priority is not _UNSET_STREAM_PRIORITY:
        return _parse_stream_priority(
            legacy_hook_priority, source="hook.cuda_stream_priority"
        )
    if "OMNI_FLOW_DECODER_STREAM_PRIORITY" in os.environ:
        return _parse_stream_priority(
            os.environ["OMNI_FLOW_DECODER_STREAM_PRIORITY"],
            source="OMNI_FLOW_DECODER_STREAM_PRIORITY",
        )
    return -1 if graph_enabled else None


def _batch_metadata_summary(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Describe decoder bookkeeping without rendering model state tensors."""

    summary: dict[str, Any] = {}
    for name, value in metadata.items():
        if name == "chunks" and isinstance(value, Sequence):
            summary[name] = [
                (
                    {
                        "sequence_no": chunk.sequence_no,
                        "is_final": chunk.is_final,
                        "frame_count": chunk.frame_count,
                        "metadata_keys": sorted(map(str, chunk.metadata)),
                    }
                    if isinstance(chunk, CodecChunk)
                    else {"type": type(chunk).__name__}
                )
                for chunk in value
            ]
        elif isinstance(value, Mapping):
            summary[name] = {
                "type": type(value).__name__,
                "keys": sorted(map(str, value)),
            }
        elif isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            summary[name] = {
                "type": type(value).__name__,
                "count": len(value),
                "item_types": sorted({type(item).__name__ for item in value}),
            }
        else:
            summary[name] = {"type": type(value).__name__}
    return summary


class StreamingAudioDecoderEngine:
    """Combine hook, state lifecycle, fair micro-batching, and device graphs.

    This class intentionally does not inherit ``RoleImpl``. Transport-specific
    Role adapters await the returned native owned completion without
    coupling the common decoder to DynamicBatching's one-shot output contract.
    """

    def __init__(
        self,
        hook: AudioDecoderHook,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 5.0,
        state_ttl_seconds: float | None = 300.0,
        state_sweep_interval_seconds: float | None = None,
        enable_cuda_graph: bool = False,
        cuda_graph_warmup_steps: int = 2,
        enable_graph: bool | None = None,
        compile_config: DecoderCompileConfig | Mapping[str, Any] | bool | None = None,
        stream_priority: Any = _UNSET_STREAM_PRIORITY,
    ) -> None:
        if (
            state_sweep_interval_seconds is not None
            and state_sweep_interval_seconds <= 0
        ):
            raise ValueError("state_sweep_interval_seconds must be > 0 or None")
        self.hook = hook
        self.states = StreamStateStore(default_ttl_seconds=state_ttl_seconds)
        graph_enabled = enable_cuda_graph if enable_graph is None else enable_graph
        device_graph_runner = create_decoder_graph_runner(
            hook.device,
            enabled=bool(graph_enabled),
            warmup_steps=cuda_graph_warmup_steps,
        )
        self.graph_runner = StaticDecoderGraphRunner(
            hook.device,
            enabled=bool(graph_enabled),
            warmup_steps=cuda_graph_warmup_steps,
            graph_runner=device_graph_runner,
        )
        # Compatibility for callers that inspect the old attribute.
        self.cuda_graph = self.graph_runner
        self.compile_runner = DecoderCompileRunner(
            hook.device,
            compile_config,
            device_graph_enabled=bool(graph_enabled),
        )

        self._worker_device_stream = None
        self.stream_priority = _resolve_stream_priority(
            hook,
            graph_enabled=bool(graph_enabled),
            stream_priority=stream_priority,
        )

        def initialize_worker() -> None:
            hook.activate_device()
            if (
                hook.device_adapter.is_accelerator
                and hook.device_adapter.supports_streams()
                and self.stream_priority is not None
            ):
                try:
                    self._worker_device_stream = hook.device_adapter.create_stream(
                        priority=self.stream_priority
                    )
                    hook.device_adapter.set_stream(self._worker_device_stream)
                    logger.info(
                        "audio decoder worker bound to %s stream priority=%d on %s",
                        hook.device.type.upper(),
                        self.stream_priority,
                        hook.device,
                    )
                except Exception as exc:
                    logger.warning(
                        "audio decoder failed to bind prioritized %s stream: %s",
                        hook.device.type.upper(),
                        exc,
                    )
                    self._worker_device_stream = None
            specs = tuple(hook.compile_specs())
            if specs:
                logger.info(
                    "audio decoder compile startup begin regions=%d", len(specs)
                )
                compiled = self.compile_runner.compile_all(specs)
                logger.info(
                    "audio decoder compile startup complete compiled=%d eager=%d",
                    compiled,
                    len(specs) - compiled,
                )
            if not graph_enabled:
                return
            logger.info(
                "audio decoder %s worker startup capture begin", hook.device.type
            )
            for spec in hook.graph_capture_specs(max_batch_size):
                self.graph_runner.capture(spec.key, spec.tensors,
                    _model_partial(model_forward, hook.graph_forward))
            hook.reset_after_graph_capture()
            logger.info(
                "audio decoder %s worker startup capture complete captured=%d disabled=%d",
                hook.device.type,
                len(self.graph_runner.captured_keys),
                len(self.graph_runner.disabled_keys),
            )

        self.scheduler = StreamingMicroBatchScheduler(
            self._compute_batch,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            initialize=initialize_worker,
            failure_fence=hook.device_adapter.synchronize,
            completion_fence=hook.device_adapter.synchronize_current_stream,
        )
        self.scheduler._owner.bind_streams(
            self.states._native, hook.create_state, hook.batch_key,
            hook.apply_result, hook.finalize, hook.abort, DecodeResponse,
            hook.activate_device,
            state_sweep_interval_seconds if state_ttl_seconds is not None else None,
        )

    def begin_async(self, key: StreamKey, context: Mapping[str, Any], *, ttl_seconds=None):
        return self.scheduler._owner.begin(key, context, ttl_seconds)

    def submit(self, chunk: CodecChunk):
        return self.scheduler._owner.submit_chunk(chunk)

    def abort_async(self, key: StreamKey):
        return self.scheduler._owner.abort(key)

    def sweep_expired_async(self):
        return self.scheduler._owner.sweep()

    def close_async(self):
        return self.scheduler.close_async()

    def _compute_batch(self, chunks, states, queue_wait_seconds):
        """Tensor/layout and model hooks, executed on the native device worker."""
        self.hook.activate_device()
        if self._worker_device_stream is not None:
            self.hook.device_adapter.set_stream(self._worker_device_stream)
        diagnostic = os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1" and any(
            chunk.sequence_no == 0 for chunk in chunks
        )
        started_at = time.perf_counter()
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "audio decoder dequeued streams=%s sequences=%s queue_wait_ms=%s",
                [chunk.stream_key for chunk in chunks],
                [chunk.sequence_no for chunk in chunks],
                [age * 1000 for age in queue_wait_seconds],
            )
        try:
            batch = self.hook.collate(chunks, states)
            collated = time.perf_counter() if diagnostic else 0.0
            if logger.isEnabledFor(logging.DEBUG):
                tensor_shapes = {
                    name: (tuple(value.shape), str(value.dtype), str(value.device))
                    for name, value in batch.tensors.items()
                }
                logger.debug(
                    "audio decoder batch collated family=%s size=%d tensors=%s metadata=%s",
                    self.hook.model_family,
                    batch.size,
                    tensor_shapes,
                    _batch_metadata_summary(batch.metadata),
                )
            if batch.size != len(chunks):
                raise RuntimeError(
                    f"decoder hook collated size {batch.size} for {len(chunks)} chunks"
                )
            # Keep the normal streaming log quiet for B1, but leave auditable
            # production evidence whenever the decoder really executes a
            # multi-request model batch.  CI must not infer batching solely
            # from client-side concurrency.
            if batch.size > 1 and logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "audio decoder multi-request batch family=%s size=%d",
                    self.hook.model_family,
                    batch.size,
                )
            with torch.inference_mode():
                self.hook.device_adapter.activate()
                graph_key = self.hook.graph_key(batch)
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "audio decoder batch start family=%s size=%d key=%r mode=%s",
                        self.hook.model_family,
                        batch.size,
                        graph_key,
                        (
                            "device_graph"
                            if self.graph_runner.is_captured(graph_key)
                            else "eager"
                        ),
                    )
                if graph_key is None:
                    output = model_forward(self.hook.decode_batch, batch)
                else:
                    output = self.graph_runner.run(
                        graph_key, batch.tensors, _model_partial(model_forward, self.hook.graph_forward)
                    )
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "audio decoder forward complete family=%s size=%d key=%r elapsed_ms=%.2f",
                        self.hook.model_family,
                        batch.size,
                        graph_key,
                        (time.perf_counter() - started_at) * 1000.0,
                    )
            forwarded = time.perf_counter() if diagnostic else 0.0
            results = self.hook.split(output, batch)
            split = time.perf_counter() if diagnostic else 0.0
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "audio decoder batch split family=%s results=%d",
                    self.hook.model_family,
                    len(results),
                )
            if len(results) != len(chunks):
                raise RuntimeError(
                    f"decoder hook returned {len(results)} results for {len(chunks)} chunks"
                )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "audio decoder numerical batch complete family=%s sequences=%s elapsed_ms=%.2f",
                    self.hook.model_family,
                    [chunk.sequence_no for chunk in chunks],
                    (time.perf_counter() - started_at) * 1000.0,
                )
            if diagnostic:
                for chunk, queue_wait in zip(chunks, queue_wait_seconds):
                    if chunk.sequence_no == 0:
                        logger.info(
                            "[tts.decoder.worker] stream=%s queue_ms=%.3f collate_ms=%.3f "
                            "forward_ms=%.3f split_ms=%.3f batch_size=%d",
                            chunk.stream_key, queue_wait * 1000,
                            (collated - started_at) * 1000, (forwarded - collated) * 1000,
                            (split - forwarded) * 1000, len(chunks),
                        )
            return results
        except BaseException:
            logger.exception(
                "audio decoder batch failed family=%s sequences=%s elapsed_ms=%.2f",
                self.hook.model_family,
                [chunk.sequence_no for chunk in chunks],
                (time.perf_counter() - started_at) * 1000.0,
            )
            raise
