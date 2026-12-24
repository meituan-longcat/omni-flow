"""Shared streaming-video Role bases (encoder, chunked diffusion, stateful decoder).

Lives in ``compute_flow/utils`` because it spans Encoder, Diffusion, and Decoder
roles without coupling them under ``decoder/``. Uses ``DeviceAdapter`` (CUDA/NPU
portable) and ``ComputeExecutor`` instead of ``asyncio.to_thread`` or direct
``torch.cuda.set_device`` calls.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

from omni_flow.compute_flow.decoder.streaming_video.decoder_sessions import DecoderSessionMixin
from omni_flow.compute_flow.utils.chunk_credits import ChunkCredits
from omni_flow.compute_flow.utils.compute_executor import ComputeExecutor
from omni_flow.compute_flow.utils.device import DeviceAdapter
from omni_flow.compute_flow.utils.graph_io import (
    parse_json_value as parse_json,
    publish_role_outputs_async as publish,
    request_key_from_meta,
    resolve_role_inputs_async as resolve,
)
from omni_flow.compute_flow.utils.stream_worker import WorkerStream, close_worker
from omni_flow.compute_flow.utils.streaming_role import StreamingRoleBase


class _StreamingWorkerExecutorMixin:
    def _init_stream_executor(self, device) -> None:
        self._device_adapter = DeviceAdapter(device)
        self._stream_executor = ComputeExecutor(1, device_adapter=self._device_adapter)

    def _get_device_adapter(self) -> DeviceAdapter:
        adapter = getattr(self, "_device_adapter", None)
        if adapter is None:
            device = getattr(self, "device", None)
            if device is None:
                runtime = getattr(self, "runtime", None)
                device = getattr(runtime, "device", None)
            adapter = DeviceAdapter("cpu" if device is None else device)
            self._device_adapter = adapter
        return adapter

    async def _take_worker_item(self, worker: WorkerStream):
        executor = getattr(self, "_stream_executor", None)
        if executor is None:
            call_forward = getattr(self, "_call_forward", None)
            if callable(call_forward):
                return await call_forward(worker.take)
            executor = ComputeExecutor(1, device_adapter=self._get_device_adapter())
            self._stream_executor = executor
        return await executor.call(worker.take)

    def _seal_stream_executor(self) -> None:
        executor = getattr(self, "_stream_executor", None)
        if executor is not None:
            executor.seal()


class StreamingVideoEncoderRoleBase(_StreamingWorkerExecutorMixin, StreamingRoleBase):
    """Base Role for single-owner streaming-video condition encoders."""

    def __init__(self, name, graph_path, config, **kwargs):
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self.components, self.device = self._load_encoder(dict(config.get("backend_params") or {}))
        self._init_stream_executor(self.device)
        self._initialize_streaming()
        self.start()

    def _load_encoder(self, params):
        raise NotImplementedError

    def _prepare_condition(self, request):
        raise NotImplementedError

    def _format_encoded_values(self, values, metadata):
        values["stream_request"] = json.dumps(metadata)
        return values

    async def encode(self, meta, input_params):
        metadata = parse_json(
            (await resolve(self, input_params))["normalized_request"],
            "normalized_request",
        )
        request = SimpleNamespace(**metadata["request"])
        key = request_key_from_meta(meta)
        token = self.aborts.begin(key)
        try:
            async with self.slots:
                def work(check):
                    self._get_device_adapter().activate()
                    check()
                    result = self._prepare_condition(request)
                    check()
                    yield result

                worker = WorkerStream(work, cancelled=lambda: token.requested)
                try:
                    present, values = await self._take_worker_item(worker)
                    if not present:
                        raise RuntimeError("encoder produced no condition")
                    values = self._format_encoded_values(values, metadata)
                    yield (await publish(self, meta, values))
                finally:
                    await close_worker(worker)
        finally:
            self.aborts.finish(key, token)

    cancel_encode = StreamingRoleBase._cancel_stream

    async def _stop_backend_before_infrastructure(self):
        try:
            await super()._stop_backend_before_infrastructure()
        finally:
            self._seal_stream_executor()


class StreamingVideoDiffusionRoleBase(_StreamingWorkerExecutorMixin, StreamingRoleBase):
    """Base Role for credit-paced streaming-video diffusion with live camera control."""

    VIDEO_SCHEMA: str = ""

    def __init__(self, name, graph_path, config, **kwargs):
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        params = dict(config.get("backend_params") or {})
        self.runtime = self._load_diffusion(params)
        self._init_stream_executor(self.runtime.device)
        self.max_inflight = int(params.get("max_inflight_chunks", 2))
        if not 1 <= self.max_inflight <= 4:
            raise ValueError("max_inflight_chunks must be in [1,4]")
        ChunkCredits(self.max_inflight)
        self.active = {}
        self._initialize_streaming()
        self.start()

    def _initialize_streaming(self):
        super()._initialize_streaming()
        if not hasattr(self, "_active_generations_lock"):
            self._active_generations_lock = threading.Lock()

    def _get_active_generations_lock(self) -> threading.Lock:
        lock = getattr(self, "_active_generations_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._active_generations_lock = lock
        return lock

    def _load_diffusion(self, params):
        raise NotImplementedError

    def _validate_condition(self, values, request):
        raise NotImplementedError

    def _create_camera(self, request):
        return None

    def _chunk_count(self, request) -> int:
        raise NotImplementedError

    def _sample_chunks(self, values, request, *, camera, check):
        raise NotImplementedError

    async def generate(self, meta, input_params):
        values = await resolve(self, input_params)
        metadata = parse_json(values.pop("stream_request"), "stream_request")
        request = SimpleNamespace(**metadata["request"])
        values = self._validate_condition(values, request)
        key = request_key_from_meta(meta)
        token = self.aborts.begin(key)
        identity = request.generation_id
        camera = self._create_camera(request) if request.interactive else None
        credits = ChunkCredits(self.max_inflight)
        try:
            async with self.slots:
                if token.requested:
                    raise RuntimeError("video generation cancelled")
                with self._get_active_generations_lock():
                    if identity in self.active:
                        raise ValueError("generation_id already active")
                    self.active[identity] = (camera, credits)
                worker = None
                try:
                    yield (
                        await publish(
                            self,
                            meta,
                            {
                                "video_started": json.dumps(
                                    {
                                        "schema": self.VIDEO_SCHEMA,
                                        "generation_id": request.generation_id,
                                        "type": "started",
                                        "interactive": request.interactive,
                                        "num_frames": request.num_frames,
                                        "fps": request.fps,
                                    }
                                )
                            },
                        )
                    )

                    def produce(check):
                        self._get_device_adapter().activate()
                        check()
                        iterator = self._sample_chunks(
                            values, request, camera=camera, check=check
                        )
                        expected_chunks = self._chunk_count(request)
                        try:
                            for index in range(expected_chunks):
                                credits.acquire(index, check)
                                try:
                                    _, latent, sequence = next(iterator)
                                except StopIteration as exc:
                                    raise RuntimeError(
                                        f"video sampler exhausted at chunk {index}/{expected_chunks}"
                                    ) from exc
                                yield {
                                    "latent_chunk": latent,
                                    "latent_metadata": json.dumps(
                                        {
                                            **metadata,
                                            "chunk_index": index,
                                            "control_sequence": sequence,
                                            "weights_id": self.runtime.weights_id,
                                        }
                                    ),
                                }
                            credits.drain(check)
                        finally:
                            iterator.close()

                    worker = WorkerStream(produce, cancelled=lambda: token.requested)
                    while True:
                        present, result = await self._take_worker_item(worker)
                        if not present:
                            break
                        yield (await publish(self, meta, result))
                finally:
                    try:
                        if worker is not None:
                            await close_worker(worker)
                    finally:
                        with self._get_active_generations_lock():
                            self.active.pop(identity, None)
        finally:
            self.aborts.finish(key, token)

    async def update_camera(self, meta, input_params):
        command = parse_json(
            (await resolve(self, input_params))["camera_command"], "camera_command"
        )
        if not isinstance(command, dict):
            raise ValueError("camera_command must be an object")
        with self._get_active_generations_lock():
            state = self.active.get(command.get("generation_id"))
        if state is None or state[0] is None:
            raise ValueError("interactive generation is not active")
        yield (await publish(self, meta, {"camera_ack": json.dumps(state[0].update(command))}))

    async def acknowledge(self, meta, input_params):
        ack = parse_json((await resolve(self, input_params))["decoder_ack"], "decoder_ack")
        with self._get_active_generations_lock():
            state = self.active.get(ack["generation_id"])
        if state is None:
            raise ValueError("muxer acknowledged an inactive generation")
        state[1].acknowledge(ack["chunk_index"])
        yield (await publish(self, meta, {"flow_ack": json.dumps(ack)}))

    cancel_generate = StreamingRoleBase._cancel_stream

    async def _stop_backend_before_infrastructure(self):
        try:
            await super()._stop_backend_before_infrastructure()
        finally:
            self._seal_stream_executor()


class StreamingVideoDecoderRoleBase(_StreamingWorkerExecutorMixin, DecoderSessionMixin, StreamingRoleBase):
    """Base Role for stateful incremental-video VAE decoders."""

    DECODER_SESSION_THREAD_NAME: str = "streaming-video-decoder-state"

    def __init__(self, name, graph_path, config, **kwargs):
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        params = dict(config.get("backend_params") or {})
        self.vae, self.device = self._load_decoder(params)
        self._init_stream_executor(self.device)
        self._initialize_streaming()
        self._configure_decoder_sessions(
            params, thread_name=self.DECODER_SESSION_THREAD_NAME
        )
        self.start()

    def _load_decoder(self, params):
        raise NotImplementedError

    def _create_decoder_session(self, metadata):
        raise NotImplementedError

    async def decode(self, meta, input_params):
        values = await resolve(self, input_params)
        metadata = parse_json(values["latent_metadata"], "latent_metadata")
        key = request_key_from_meta(meta)
        identity = (key.session_id, key.gc_id, metadata["request"]["generation_id"])
        token = self.aborts.begin(key)
        try:
            async with self.slots:
                with self.session_lock:
                    if identity in self.leased:
                        raise ValueError("decoder session already has an in-flight chunk")
                    session = self.sessions.get(identity)
                    if session is None:
                        if metadata["chunk_index"] != 0 or len(self.sessions) >= self.max_sessions:
                            raise ValueError("decoder session missing or admission limit reached")
                        session = self._create_decoder_session(metadata)
                        self.sessions[identity] = session
                    self.leased.add(identity)
                worker = None
                succeeded = False
                try:
                    def produce(check):
                        self._get_device_adapter().activate()
                        check()
                        yield from session.push(values["latent_chunk"], metadata, check=check)

                    worker = WorkerStream(produce, cancelled=lambda: token.requested)
                    while True:
                        present, result = await self._take_worker_item(worker)
                        if not present:
                            break
                        pixels, event = result
                        yield (
                            await publish(
                                self,
                                meta,
                                {"video_frames": pixels, "frame_metadata": json.dumps(event)},
                            )
                        )
                    succeeded = True
                finally:
                    try:
                        if worker is not None:
                            await close_worker(worker)
                    finally:
                        closing = None
                        with self.session_lock:
                            self.leased.discard(identity)
                            if not succeeded or token.requested or session.decoder.closed:
                                closing = self.sessions.pop(identity, None)
                        if closing is not None:
                            closing.close()
        finally:
            self.aborts.finish(key, token)

    async def cancel_decode(self, session_id, gc_id):
        await self._cancel_stream(session_id, gc_id)
        await self._call_forward(
            self._discard, lambda key, state: key[:2] == (str(session_id), str(gc_id))
        )

    async def _cancel_request_local(self, request, *, cancel_id, reason):
        await self.cancel_decode(request.session_id, request.gc_id)
        await super()._cancel_request_local(request, cancel_id=cancel_id, reason=reason)

    async def _stop_backend_before_infrastructure(self):
        try:
            await self._call_forward(self._stop_decoder_sweeper)
            await super()._stop_backend_before_infrastructure()
            await self._call_forward(self._discard, lambda key, state: True)
        finally:
            self._seal_stream_executor()


__all__ = [
    "StreamingVideoDecoderRoleBase",
    "StreamingVideoDiffusionRoleBase",
    "StreamingVideoEncoderRoleBase",
]
