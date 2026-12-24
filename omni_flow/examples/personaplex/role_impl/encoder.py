"""PersonaPlex transport and cancellation specialization of the encoder."""

import threading

from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole
from omni_flow.compute_flow.encoder.audio_encoder.base import AudioReferenceArtifact
from omni_flow.control_flow.sdk.role import RequestMeta


class PersonaPlexMimiEncoderRole(BatchedAudioEncoderRole):
    """Expose a graph-call cancel hook for the stateful streaming codec."""

    def __init__(self, *args, **kwargs) -> None:
        self._request_stream_lock = threading.RLock()
        self._request_streams: dict[tuple[str, str], str] = {}
        super().__init__(*args, **kwargs)

    @staticmethod
    def _stream_id(options: dict) -> str:
        value = options.get("stream_id") or options.get("generation_id") or ""
        while isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        return str(value)

    async def _prepare_dynamic_batch(self, interface_name, meta, input_params):
        admission = await super()._prepare_dynamic_batch(
            interface_name, meta, input_params
        )
        if admission is not None and not admission.completed:
            stream_id = self._stream_id(dict(admission.input_params.options))
            if stream_id:
                with self._request_stream_lock:
                    self._request_streams[(meta.session_id, meta.gc_id)] = stream_id
        return admission

    def _cache_key(self, payload, options):
        # A Mimi frame also consumes and advances private streaming state.
        # A payload/options cache hit cannot replay that state transition.
        return None

    async def _encode_dynamic_batch(self, batch, batch_rid=None):
        try:
            return await super()._encode_dynamic_batch(batch, batch_rid)
        finally:
            with self._request_stream_lock:
                for meta, _payload in batch.values():
                    self._request_streams.pop((meta.session_id, meta.gc_id), None)

    def _publish_reference(
        self,
        artifact: AudioReferenceArtifact,
        meta: RequestMeta,
        frame: dict,
    ) -> None:
        # Eight Mimi codebook IDs occupy only 64 bytes. Publishing them to a
        # shared tmp pool forces the downstream Moshi role through a fixed-cost
        # MemoryManager allocation/copy RPC which is much larger than the
        # payload. Inline values are serialized in the graph envelope and need
        # no destination allocation; all other reference kinds retain the
        # common pool-backed path.
        if artifact.kind == "personaplex_user_codes":
            collisions = set(frame).intersection(artifact.tensors)
            if collisions:
                raise ValueError(
                    "audio reference output names collide with encoder outputs: "
                    f"{sorted(collisions)}"
                )
            for name, tensor in artifact.tensors.items():
                frame[name] = tensor.detach().cpu().reshape(-1).tolist()
            return
        super()._publish_reference(artifact, meta, frame)

    async def cancel_encode(self, session_id: str, gc_id: str) -> None:
        with self._request_stream_lock:
            stream_id = self._request_streams.get((session_id, gc_id))
        if stream_id is not None:
            cancel = getattr(self.hook, "cancel_stream", None)
            if cancel is not None:
                cancel(stream_id)
                return
        # The default PersonaPlex generation_id is the session id. This also
        # covers the narrow interval after a completed encoder batch has
        # retired its request-to-stream bookkeeping.
        cancel = getattr(self.hook, "cancel_stream", None)
        if cancel is not None:
            cancel(session_id)


__all__ = ["PersonaPlexMimiEncoderRole"]
