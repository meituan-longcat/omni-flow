"""Framework-neutral engine used by an OmniFlow audio decoder role adapter."""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.decoder.graph import (
    StaticDecoderGraphRunner,
    create_decoder_graph_runner,
)
from omni_flow.compute_flow.decoder.compile import (
    DecoderCompileConfig,
    DecoderCompileRunner,
)

from .base import AudioDecoderHook

from .scheduler import ScheduledItem, StreamingMicroBatchScheduler
from .state_store import StreamStateStore
from .types import CodecChunk, DecodeResponse, StreamKey

logger = logging.getLogger(__name__)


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
    Role adapters can await the returned ``concurrent.futures.Future`` without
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
    ) -> None:
        if (
            state_sweep_interval_seconds is not None
            and state_sweep_interval_seconds <= 0
        ):
            raise ValueError("state_sweep_interval_seconds must be > 0 or None")
        self.hook = hook
        self.states = StreamStateStore(default_ttl_seconds=state_ttl_seconds)
        self._state_sweeper_stop = threading.Event()
        self._state_sweeper_thread: threading.Thread | None = None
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

        def initialize_worker() -> None:
            hook.activate_device()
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
                self.graph_runner.capture(spec.key, spec.tensors, hook.graph_forward)
            hook.reset_after_graph_capture()
            logger.info(
                "audio decoder %s worker startup capture complete captured=%d disabled=%d",
                hook.device.type,
                len(self.graph_runner.captured_keys),
                len(self.graph_runner.disabled_keys),
            )

        self.scheduler = StreamingMicroBatchScheduler(
            self._process_batch,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            initialize=initialize_worker,
        )
        if (
            state_ttl_seconds is not None
            and state_sweep_interval_seconds is not None
        ):
            interval = float(state_sweep_interval_seconds)
            self._state_sweeper_thread = threading.Thread(
                target=self._run_state_sweeper,
                args=(interval,),
                name="audio-decoder-state-sweeper",
                daemon=True,
            )
            self._state_sweeper_thread.start()

    def begin(
        self,
        key: StreamKey,
        context: Mapping[str, Any],
        *,
        ttl_seconds: float | None = None,
    ) -> Any:
        state = self.hook.create_state(context)
        return self.states.begin(key, state, ttl_seconds=ttl_seconds)

    def submit(self, chunk: CodecChunk) -> concurrent.futures.Future:
        self.states.retain_pending(chunk.stream_key)
        try:
            state = self.states.get(chunk.stream_key)
            key = self.hook.batch_key(chunk, state)
            future = self.scheduler.submit(
                stream_key=chunk.stream_key, batch_key=key, payload=chunk
            )
        except BaseException:
            self.states.release_pending(chunk.stream_key)
            raise

        def release_pending(_future: concurrent.futures.Future) -> None:
            self.states.release_pending(chunk.stream_key)

        future.add_done_callback(release_pending)
        return future

    def abort(self, key: StreamKey) -> bool:
        state = self.states.abort(key)
        if state is None:
            return False
        self.hook.abort(state)
        return True

    def sweep_expired(self) -> tuple[StreamKey, ...]:
        try:
            # Device selection is thread-local.  The background sweeper does
            # not inherit the scheduler worker's CUDA/NPU context.
            self.hook.activate_device()
        except Exception:
            logger.exception(
                "audio decoder state sweep device activation failed family=%s",
                self.hook.model_family,
            )
            return ()

        evicted = self.states.sweep_expired()
        for item in evicted:
            try:
                self.hook.abort(item.state)
            except Exception:
                # One corrupt/orphan state must not prevent the rest of this
                # batch, nor a new decode request, from being serviced.
                logger.exception(
                    "audio decoder state abort failed family=%s request=%s",
                    self.hook.model_family,
                    item.key.request_id,
                )
        return tuple(item.key for item in evicted)

    def _run_state_sweeper(self, interval_seconds: float) -> None:
        """Continuously reclaim streams whose producer vanished before final."""

        while not self._state_sweeper_stop.wait(interval_seconds):
            try:
                evicted = self.sweep_expired()
                if evicted:
                    logger.info(
                        "[audio_decoder.state_sweep] family=%s evicted=%d "
                        "remaining=%d requests=%s",
                        self.hook.model_family,
                        len(evicted),
                        len(self.states),
                        [key.request_id for key in evicted],
                    )
            except Exception:
                # A hook-specific abort failure must not permanently disable
                # the only production cleanup path for later orphan streams.
                logger.exception(
                    "audio decoder state sweep failed family=%s",
                    self.hook.model_family,
                )

    def close(self, *, wait: bool = True) -> None:
        self._state_sweeper_stop.set()
        sweeper = self._state_sweeper_thread
        if (
            wait
            and sweeper is not None
            and threading.current_thread() is not sweeper
        ):
            sweeper.join()
        self.scheduler.close(wait=wait)
        for key in self.states.keys():
            self.abort(key)

    def _process_batch(
        self, items: Sequence[ScheduledItem]
    ) -> Sequence[DecodeResponse]:
        self.hook.activate_device()
        chunks = [item.payload for item in items]
        started_at = time.perf_counter()
        states = []
        reserved = []
        try:
            logger.debug(
                "audio decoder batch reserve sequences=%s streams=%s",
                [chunk.sequence_no for chunk in chunks],
                [chunk.stream_key for chunk in chunks],
            )
            for chunk in chunks:
                state = self.states.reserve(chunk.stream_key, chunk.sequence_no)
                states.append(state)
                reserved.append(chunk)
            batch = self.hook.collate(chunks, states)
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
            if batch.size > 1:
                logger.info(
                    "audio decoder multi-request batch family=%s size=%d",
                    self.hook.model_family,
                    batch.size,
                )
            with torch.inference_mode():
                graph_key = self.hook.graph_key(batch)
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
                    output = self.hook.decode_batch(batch)
                else:
                    output = self.graph_runner.run(
                        graph_key, batch.tensors, self.hook.graph_forward
                    )
                logger.debug(
                    "audio decoder forward complete family=%s size=%d key=%r elapsed_ms=%.2f",
                    self.hook.model_family,
                    batch.size,
                    graph_key,
                    (time.perf_counter() - started_at) * 1000.0,
                )
            results = self.hook.split(output, batch)
            logger.debug(
                "audio decoder batch split family=%s results=%d",
                self.hook.model_family,
                len(results),
            )
            if len(results) != len(chunks):
                raise RuntimeError(
                    f"decoder hook returned {len(results)} results for {len(chunks)} chunks"
                )
            responses = []
            for chunk, state, result in zip(chunks, states, results):
                self.hook.apply_result(state, chunk, result)
                self.states.commit(chunk.stream_key, chunk.sequence_no)
                parts = [result]
                if chunk.is_final:
                    tail = self.hook.finalize(state)
                    if tail is not None:
                        parts.append(tail)
                    self.states.finalize(
                        chunk.stream_key,
                        expected_sequence_no=chunk.sequence_no + 1,
                    )
                responses.append(
                    DecodeResponse(tuple(parts), chunk.is_final)
                )
            logger.debug(
                "audio decoder batch committed family=%s sequences=%s elapsed_ms=%.2f",
                self.hook.model_family,
                [chunk.sequence_no for chunk in chunks],
                (time.perf_counter() - started_at) * 1000.0,
            )
            return responses
        except BaseException:
            logger.exception(
                "audio decoder batch failed family=%s sequences=%s elapsed_ms=%.2f",
                self.hook.model_family,
                [chunk.sequence_no for chunk in chunks],
                (time.perf_counter() - started_at) * 1000.0,
            )
            for chunk in reserved:
                try:
                    snapshot = self.states.snapshot(chunk.stream_key)
                    if snapshot.leased_sequence_no == chunk.sequence_no:
                        self.states.release(chunk.stream_key, chunk.sequence_no)
                except Exception:
                    pass
            raise
