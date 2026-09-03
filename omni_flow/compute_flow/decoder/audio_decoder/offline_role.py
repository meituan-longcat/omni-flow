"""Common lifecycle for one-shot token-to-audio decoders."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import wave
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

import torch

from omni_flow.compute_flow.utils.device import create_device_adapter
from omni_flow.compute_flow.utils.modeling import ModelLoadMixin
from omni_flow.control_flow.roles.role import RequestMeta, RoleImpl

from .scheduler import ScheduledItem, StreamingMicroBatchScheduler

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


class OfflineAudioDecoderRole(ModelLoadMixin, RoleImpl):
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
        try:
            self.dtype = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }[dtype_name]
        except KeyError as exc:
            raise ValueError(
                f"unsupported offline audio decoder dtype: {dtype_name!r}"
            ) from exc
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
        self._forward_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=min(4, self.max_batch_size),
            thread_name_prefix=f"{name}-offline-audio-output",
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
            outputs = list(self._decode_batch_to_outputs(metas, params))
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
        session_id = meta.session_id or "sess"
        rid = meta.gc_id or "request"
        return f"{session_id}_{rid[-8:]}.wav"

    def _resolve_output_path(
        self, meta: RequestMeta, result: OfflineAudioDecoderOutput
    ) -> str:
        if result.path:
            return os.path.abspath(result.path)
        filename = result.filename or self._default_filename(meta)
        if not filename.lower().endswith(".wav"):
            filename = f"{filename}.wav"
        if os.path.isabs(filename) or not self.output_dir:
            return os.path.abspath(filename)
        return os.path.abspath(os.path.join(self.output_dir, filename))

    def _publish_result(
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
        return self.memory_manager.wrap_output_for_return(
            {result.output_name or self.output_name: output_path}
        )

    async def decode(
        self, meta: RequestMeta, input_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        real_params = self.memory_manager.get_real_tensor(input_params)
        # Lightweight unit/tool facades constructed with ``__new__`` predate
        # the serving scheduler. Real role instances always own the batcher.
        if not hasattr(self, "_batch_scheduler"):
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                self._forward_executor, self._decode_to_output, meta, real_params
            )
            return await loop.run_in_executor(
                self._forward_executor, self._publish_result, meta, result
            )
        batch_key = self._offline_batch_key(meta, real_params)
        future = self._batch_scheduler.submit(
            # Offline requests have no stream ordering relationship. A unique
            # object lets every ready request occupy one batch row.
            stream_key=object(),
            batch_key=batch_key,
            payload=(meta, real_params),
        )
        result = await asyncio.wrap_future(future)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._forward_executor, self._publish_result, meta, result
        )

    def stop(self) -> None:
        try:
            super().stop()
        finally:
            scheduler = getattr(self, "_batch_scheduler", None)
            if scheduler is not None:
                scheduler.close(wait=True)
            executor = getattr(self, "_forward_executor", None)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
