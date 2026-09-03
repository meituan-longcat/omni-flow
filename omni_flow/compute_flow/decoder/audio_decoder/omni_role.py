"""OmniFlow transport Role for the common streaming decoder engine."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import uuid
from typing import Any, Dict, Mapping

import torch

from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.compute_flow.utils.device import create_device_adapter
from omni_flow.compute_flow.decoder.compile import DecoderCompileConfig

from . import (
    CodecChunk,
    StreamKey,
    StreamingAudioDecoderEngine,
    create_audio_decoder_hook,
)
from .state_store import UnknownStreamError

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
    """Request-safe decoder Role with model hooks loaded from configuration."""

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        backend = dict((config or {}).get("backend_params", {}))
        device_adapter = create_device_adapter(backend.pop("device", None))
        device_adapter.activate()
        device = device_adapter.device
        dtype_name = str(backend.pop("dtype", "bfloat16"))
        try:
            dtype = getattr(torch, dtype_name)
        except AttributeError as exc:
            raise ValueError(f"unsupported decoder dtype {dtype_name!r}") from exc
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
        )
        if backend:
            raise ValueError(f"unknown TTS audio decoder settings: {sorted(backend)}")
        self.decoder_name = hook_name
        self.start()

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

    def _publish_pcm(self, pcm: torch.Tensor, meta) -> torch.Tensor:
        pcm = (
            torch.as_tensor(pcm)
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .reshape(-1)
            .contiguous()
        )
        shared = self.memory_manager.create_output(
            "audio_parts",
            req_id=meta.gc_id,
            session_id=meta.session_id,
            shape=tuple(pcm.shape),
            dtype=pcm.dtype,
            device="cpu",
        )
        shared.copy_(pcm)
        return shared

    def _wrap_response(self, response, sequence_no: int, meta):
        pcm_parts = [part.pcm for part in response.parts]
        if len(pcm_parts) == 1:
            pcm = (
                torch.as_tensor(pcm_parts[0])
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .reshape(-1)
            )
        else:
            pcm = (
                torch.cat(
                    [
                        torch.as_tensor(part)
                        .detach()
                        .to(device="cpu", dtype=torch.float32)
                        .reshape(-1)
                        for part in pcm_parts
                    ]
                )
                if pcm_parts
                else torch.empty(0, dtype=torch.float32)
            )
        metadata = [part.metadata for part in response.parts]
        return self.memory_manager.wrap_output_for_return(
            {
                # Entry accepts one PCM tensor and writes it in order. Merge a
                # finalizer tail here instead of sending a nested tensor list.
                "audio_parts": self._publish_pcm(pcm, meta),
                "sample_rate": response.parts[0].sample_rate if response.parts else 0,
                "sequence_no": sequence_no,
                "decoder_finish": response.finished,
                "decoder_metadata": json.dumps(
                    metadata,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str,
                ),
            }
        )

    async def decode(self, meta, input_params: Dict[str, Any]):
        params = self.memory_manager.get_real_tensor(input_params)
        # The background sweeper makes cleanup independent of future traffic.
        # This opportunistic pass also closes the loop promptly after a
        # delayed/paused worker gets its next request.
        self.engine.sweep_expired()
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
            self.engine.abort(key)
            stream = None
        expected_sequence_no = 0 if stream is None else stream.next_sequence_no
        assert stream is None or stream.leased_sequence_no is None, (
            f"decoder stream already has sequence {stream.leased_sequence_no} in flight: "
            f"{key}"
        )
        assert sequence_no == expected_sequence_no, (
            f"decoder received out-of-order chunk for {key}: "
            f"expected sequence {expected_sequence_no}, got {sequence_no}; "
            "SessionLoadBalance must preserve talker yield order"
        )
        if sequence_no == 0:
            self.engine.begin(key, context)
        logger.debug(
            "audio decoder ingress stream=%s sequence=%d frames=%s final=%s",
            key,
            sequence_no,
            chunk.frame_count,
            is_final,
        )
        try:
            response = await asyncio.wrap_future(self.engine.submit(chunk))
        except BaseException:
            self.engine.abort(key)
            raise
        logger.debug(
            "audio decoder ingress complete stream=%s sequence=%d final=%s",
            key,
            sequence_no,
            is_final,
        )
        yield self._wrap_response(response, sequence_no, meta)
