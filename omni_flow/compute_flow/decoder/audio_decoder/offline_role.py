"""Common lifecycle for one-shot token-to-audio decoders."""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.backend import model_forward

from omni_flow.control_flow.sdk import compute_observability as _compute_obs

import logging
import os
import uuid
import wave
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

import torch

from omni_flow.compute_flow.utils.device import create_device_adapter, dtype_from_name
from omni_flow.compute_flow.utils.graph_io import (
    resolve_safe_output_path,
    sanitize_filename_component,
)
from omni_flow.compute_flow.utils.modeling import ModelLoadMixin
from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor
from omni_flow.compute_flow.decoder.role_base import BatchedDecoderRoleMixin
from omni_flow.control_flow.sdk.role import RequestMeta, RoleImpl

from .scheduler import ScheduledItem, StreamingMicroBatchScheduler
from .types import StreamKey

logger = logging.getLogger(__name__)


@dataclass
class OfflineAudioDecoderOutput:
    """One complete decoded waveform or an already persisted audio file."""

    waveform: torch.Tensor | None = None
    sample_rate: int = 24000
    path: str | None = None
    filename: str | None = None
    output_name: str | None = None


def save_audio(waveform: torch.Tensor, path: str, sample_rate: int) -> None:
    """Persist a mono or channel-first float waveform as 16-bit PCM WAV."""

    if sample_rate <= 0:
        raise ValueError("audio sample_rate must be positive")
    value = torch.as_tensor(waveform).detach().to("cpu", torch.float32)
    if value.ndim == 1:
        value = value.unsqueeze(0)
    if value.ndim != 2:
        raise ValueError(
            f"decoded audio must be [samples] or [channels, samples], got {tuple(value.shape)}"
        )
    channels = int(value.shape[0])
    pcm = (value.clamp(-1, 1) * 32767.0).round().to(torch.int16)
    interleaved = pcm.transpose(0, 1).contiguous().numpy().tobytes()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(interleaved)


class OfflineAudioDecoderRole(BatchedDecoderRoleMixin, ModelLoadMixin, RoleImpl):
    _DEFAULT_HEALTH_STALL_TIMEOUT_S = 180.0
    """Common actor shell for one-shot token-to-audio decoders.

    Streaming codecs keep using ``TtsAudioDecoderRole`` and its per-stream
    state machine. This role owns the shared offline lifecycle: actor device,
    managed model loading, finish-frame materialization and WAV publication.
    Model packages only normalize their token protocol and perform decoding.
    """

    default_output_name = "audio_file"
    default_output_dir: str | None = None

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        self.backend_params = dict((config or {}).get("backend_params", {}) or {})
        self.backend_params.pop("role_io", None)
        self.model_path = str(
            self.backend_params.get("model_path")
            or os.environ.get("OMNI_FLOW_MODEL_ROOT")
            or ""
        )
        dtype_name = str(self.backend_params.get("dtype") or "bfloat16").lower()
        self.dtype = dtype_from_name(dtype_name, kind="offline audio decoder")
        self.device_adapter = create_device_adapter(self.backend_params.get("device"))
        self.device = self.device_adapter.device
        self.output_name = str(
            self.backend_params.get("output_name") or self.default_output_name
        )
        configured_output_dir = self.backend_params.get("output_dir")
        if configured_output_dir is None:
            configured_output_dir = self.default_output_dir
        if configured_output_dir is None:
            configured_output_dir = os.environ.get(
                "OMNI_FLOW_AUDIO_DECODER_OUTPUT_DIR",
                "/tmp/omni_flow_audio_outputs",
            )
        self.output_dir = str(configured_output_dir)
        self.max_batch_size = int(self.backend_params.get("max_batch_size", 8))
        self.max_wait_ms = float(self.backend_params.get("max_wait_ms", 5.0))
        self._forward_executor = ComputeExecutor(
            max(1, min(4, self.max_batch_size)),
            device_adapter=self.device_adapter,
        )

        super().__init__(
            name=name,
            graph_path=graph_path,
            config=config,
            only_master_serve=False,
            **kwargs,
        )
        self.initialize_model_loader(self.memory_manager)
        self.wait_lower_order_roles_ready()
        self.device_adapter.activate()
        self._initialize_decoder()
        self._batch_scheduler = StreamingMicroBatchScheduler(
            self._process_offline_batch,
            max_batch_size=self.max_batch_size,
            max_wait_ms=self.max_wait_ms,
            thread_name=f"{name}-offline-audio-batcher",
            initialize=self.device_adapter.activate,
        )
        self.start()

    @abstractmethod
    def _initialize_decoder(self) -> None:
        """Load model-specific decoder components."""

    def _decode_to_output(
        self, meta: RequestMeta, input_params: Mapping[str, Any]
    ) -> OfflineAudioDecoderOutput | None:
        """Legacy one-request adapter, retained for direct compatibility tests.

        Serving never calls this method. Concrete offline decoders must
        implement :meth:`_decode_batch_to_outputs` with one model forward per
        stage; a Python loop over this method is deliberately not provided.
        """

        raise NotImplementedError

    def _offline_batch_key(
        self, meta: RequestMeta, input_params: Mapping[str, Any]
    ) -> Any:
        """Return model/shape compatibility without request identity."""

        del meta, input_params
        return (
            type(self).__module__,
            type(self).__qualname__,
            str(getattr(self, "dtype", "unknown")),
        )

    @abstractmethod
    def _decode_batch_to_outputs(
        self,
        metas: Sequence[RequestMeta],
        input_params: Sequence[Mapping[str, Any]],
    ) -> Sequence[OfflineAudioDecoderOutput | None]:
        """Decode a real device batch and return one result per request."""

        del metas, input_params
        raise NotImplementedError(
            f"{type(self).__name__} must implement real offline audio batching"
        )

    def _process_offline_batch(
        self, items: Sequence[ScheduledItem]
    ) -> Sequence[OfflineAudioDecoderOutput | None]:
        metas = [item.payload[0] for item in items]
        params = [item.payload[1] for item in items]
        self.device_adapter.activate()
        with torch.inference_mode():
            outputs = list(model_forward(self._decode_batch_to_outputs, metas, params))
        if len(outputs) != len(items):
            raise RuntimeError(
                f"offline decoder returned {len(outputs)} outputs for "
                f"{len(items)} requests"
            )
        if len(items) > 1:
            # Match the streaming decoder's audit contract: production CI can
            # prove that client concurrency became one real model batch, while
            # the common B1 path stays quiet.
            logger.info(
                "offline audio decoder multi-request batch family=%s size=%d",
                type(self).__name__,
                len(items),
            )
        return outputs

    @staticmethod
    def _default_filename(meta: RequestMeta) -> str:
        session_id = sanitize_filename_component(meta.session_id, default="sess")
        rid = sanitize_filename_component(meta.gc_id, default="request")
        return f"{session_id}_{rid[-8:]}.wav"

    def _resolve_output_path(
        self, meta: RequestMeta, result: OfflineAudioDecoderOutput
    ) -> str:
        if result.path:
            return os.path.abspath(result.path)
        filename = result.filename or self._default_filename(meta)
        return resolve_safe_output_path(self.output_dir, filename, ext=".wav")

    def _persist_result(
        self, meta: RequestMeta, result: OfflineAudioDecoderOutput | None
    ) -> Dict[str, Any]:
        if result is None:
            return {}
        if not isinstance(result, OfflineAudioDecoderOutput):
            raise TypeError(
                "offline audio decoders must return OfflineAudioDecoderOutput or None"
            )
        output_path = self._resolve_output_path(meta, result)
        if result.waveform is not None:
            save_audio(result.waveform, output_path, result.sample_rate)
        elif not result.path:
            raise ValueError(
                "OfflineAudioDecoderOutput must provide waveform or path"
            )
        if not os.path.isfile(output_path):
            raise FileNotFoundError(
                f"offline audio decoder did not create {output_path!r}"
            )
        logger.info(
            "[%s] decoded rid=%s output=%s",
            type(self).__name__,
            meta.gc_id,
            output_path,
        )
        return {result.output_name or self.output_name: output_path}

    async def decode(
        self, meta: RequestMeta, input_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        tracker = self._get_health_tracker()
        with tracker.track_work():
            return await self._decode_body(meta, input_params)

    async def _decode_body(
        self, meta: RequestMeta, input_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        real_params = (await self._call_memory_manager('get_real_tensor', input_params))
        # Lightweight unit/tool facades constructed with ``__new__`` predate
        # the serving scheduler. Real role instances always own the batcher.
        if not hasattr(self, "_batch_scheduler"):
            result = await self._forward_executor.call(
                (
                    _compute_obs.bind(self._decode_to_output, "_decode_to_output")
                    if _compute_obs.enabled()
                    else self._decode_to_output
                ),
                meta,
                real_params,
            )
            return await self._publish_result(meta, result)
        batch_key = self._offline_batch_key(meta, real_params)
        offline_key = StreamKey(
            session_id=str(meta.session_id or "offline"),
            request_id=str(meta.gc_id or "request"),
            generation_id=uuid.uuid4().hex,
            decoder_name=str(getattr(self, "name", None) or type(self).__name__),
            replica_epoch="offline",
        )
        future = self._batch_scheduler.submit(
            # Offline requests have no stream ordering relationship. A unique
            # StreamKey lets every ready request occupy one batch row while
            # satisfying the native streaming scheduler key contract.
            stream_key=offline_key,
            batch_key=batch_key,
            payload=(meta, real_params),
        )
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.asyncio import call_native_owned
        try:
            await call_native_owned(future.wait_async, native().NativeCompletionPort,
                on_cancel=future.cancel)
        except BaseException as failure:
            try:
                future.discard_result()
            except BaseException as error:
                raise failure from error
            raise
        result = future.take_result()
        return await self._publish_result(meta, result)

    async def _stop_backend_before_infrastructure(self) -> None:
        try:
            await super()._stop_backend_before_infrastructure()
        finally:
            try:
                scheduler = getattr(self, "_batch_scheduler", None)
                if scheduler is not None:
                    from omni_flow.control_flow import native
                    from omni_flow.utils.native_runtime.asyncio import call_native_owned
                    work = scheduler.close_async()
                    await call_native_owned(work.wait_async, native().NativeCompletionPort)
                    work.take_result()
                    scheduler.require_confirmed()
            finally:
                executor = getattr(self, "_forward_executor", None)
                if executor is not None:
                    executor.seal()

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            try:
                scheduler = getattr(self, "_batch_scheduler", None)
                if scheduler is not None:
                    scheduler.close(wait=True)
            finally:
                executor = getattr(self, "_forward_executor", None)
                if executor is not None:
                    executor.seal()
