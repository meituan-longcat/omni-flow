"""Frame-streaming Mimi hooks for OmniFlow's common codec roles.

The codec is stateful but the graph call is finite: a stable ``stream_id`` and
session-affine routing let consecutive 80 ms calls reuse the same convolution,
transformer and overlap-add state without recomputing the audio prefix.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

import torch

from omni_flow.compute_flow.decoder import DecoderGraphBucket
from omni_flow.compute_flow.decoder.audio_decoder import (
    AudioDecoderBatch,
    AudioDecoderGraphSpec,
    AudioDecoderHook,
    AudioDecoderResult,
    CodecChunk,
    DecoderCompileSpec,
    register_audio_decoder_hook,
)
from omni_flow.compute_flow.encoder.audio_encoder.base import (
    AudioEncoderBatch,
    AudioEncoderHook,
    AudioReferenceArtifact,
)

from .alignment import code_row
from .modeling.streaming_mimi import PersonaPlexMimiCodec
from .protocol import CODEBOOKS, FRAME_SAMPLES, SAMPLE_RATE


def _scalar_option(value: Any, *, name: str) -> Any:
    """Unwrap graph-transport singleton containers without hiding bad batches."""
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be scalar, got shape {tuple(value.shape)}")
        value = value.item()
    if isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be scalar, got {len(value)} values")
    return value


def _load_managed_codec(
    owner, checkpoint: str | None, *, component: str
) -> PersonaPlexMimiCodec:
    if checkpoint is None:
        raise FileNotFoundError("PersonaPlex Mimi checkpoint was not found")
    from omni_flow.compute_flow.utils.modeling import TensorParallelContext
    codec_class = PersonaPlexMimiCodec
    if component == "decoder":
        from omni_flow.examples.personaplex.decoder.mimi import (
            PersonaPlexMimiDecoder,
        )

        codec_class = PersonaPlexMimiDecoder

    return owner.load_managed_model(
        build_model=lambda: codec_class(
            checkpoint=None,
            device=str(owner.device),
            load_weights=False,
            tp_context=owner.model_parallel_context,
            component=component,
        ),
        load_weights=lambda model: model.load_checkpoint(checkpoint),
        postprocess=lambda model: model.prepare_device(),
        weight_root=f"{checkpoint}::personaplex_mimi_{component}",
        target_device=owner.device,
    )


def _pcm_frame(payload: Any) -> torch.Tensor:
    if isinstance(payload, str) and payload.startswith("pcm_f32le;base64,"):
        encoded = payload.removeprefix("pcm_f32le;base64,")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise ValueError("PersonaPlex compact audio is not valid base64") from exc
        if len(raw) != FRAME_SAMPLES * 4:
            raise ValueError(
                "PersonaPlex compact audio requires "
                f"{FRAME_SAMPLES * 4} bytes, got {len(raw)}"
            )
        # bytearray provides writable owned storage, avoiding torch's
        # non-writable-buffer warning. clamp() below materializes the
        # normalized frame before this local buffer is released.
        payload = torch.frombuffer(bytearray(raw), dtype=torch.float32)
    elif isinstance(payload, Mapping):
        encoded = payload.get("base64")
        if encoded is not None:
            if str(payload.get("format") or "pcm_f32le") != "pcm_f32le":
                raise ValueError("PersonaPlex compact audio must use pcm_f32le")
            try:
                raw = base64.b64decode(str(encoded), validate=True)
            except Exception as exc:
                raise ValueError("PersonaPlex compact audio is not valid base64") from exc
            if len(raw) != FRAME_SAMPLES * 4:
                raise ValueError(
                    "PersonaPlex compact audio requires "
                    f"{FRAME_SAMPLES * 4} bytes, got {len(raw)}"
                )
            payload = torch.frombuffer(bytearray(raw), dtype=torch.float32)
        else:
            payload = payload.get("array", payload.get("audio", payload.get("pcm")))
    value = torch.as_tensor(payload, dtype=torch.float32).detach().cpu().reshape(-1)
    if value.numel() != FRAME_SAMPLES:
        raise ValueError(
            f"PersonaPlex requires {FRAME_SAMPLES} PCM samples per frame, "
            f"got {value.numel()}"
        )
    if not torch.isfinite(value).all():
        raise ValueError("audio frame contains NaN or infinity")
    return value.clamp(-1.0, 1.0).contiguous()


def _checkpoint(model_path: str, configured: Any = None) -> str | None:
    candidates = []
    if configured:
        candidates.append(Path(str(configured)))
    root = Path(model_path)
    if root.is_file():
        candidates.append(root)
    candidates.append(root / "tokenizer-e351c8d8-checkpoint125.safetensors")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


@dataclass(frozen=True)
class _PreparedAudio:
    stream_id: str
    sequence_no: int
    operation: str
    pcm: torch.Tensor


class PersonaPlexMimiEncoderHook(AudioEncoderHook):
    """Batched one-frame encoder with request-private streaming state."""

    model_family = "personaplex_mimi"
    prepare_in_admission = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if int(self.config.get("num_quantizers", CODEBOOKS)) != CODEBOOKS:
            raise ValueError(f"PersonaPlex requires {CODEBOOKS} Mimi codebooks")
        self.codec = _load_managed_codec(
            self,
            _checkpoint(self.model_path, self.config.get("checkpoint")),
            component="encoder",
        )
        # Request-private codec state is also created inside inference mode.
        with torch.inference_mode():
            self.codec.streaming_init(1)
        self._active_stream: str | None = None
        self._states: dict[str, dict[str, object]] = {}
        self._next_sequence: dict[str, int] = {}
        self._requires_reset: set[str] = set()
        self._codec_lock = threading.RLock()

    @torch.inference_mode()
    def compile_specs(self):
        from omni_flow.compute_flow.encoder.audio_encoder.compile import (
            AudioEncoderCompileSpec,
        )

        transformer = self.codec.encoder_transformer
        parameter = next(transformer.parameters())
        # encode_frame feeds the transposed [B, D, T] convolution output.
        probe = torch.zeros(
            1, transformer.dim, 2, device=parameter.device, dtype=parameter.dtype
        ).transpose(1, 2)
        return (
            AudioEncoderCompileSpec(
                name="personaplex_mimi.encoder_transformer.step",
                target=transformer.step,
                example_args=(probe,),
                install=self.codec.install_encoder_transformer_step,
                reset_after_warmup=self.codec.reset_streaming,
                mutable_module_state=True,
                compatible_with_device_graph=False,
            ),
        )

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedAudio:
        stream_id = str(
            _scalar_option(
                options.get("stream_id") or options.get("generation_id") or "",
                name="stream_id",
            )
        )
        if not stream_id:
            raise ValueError("Mimi encoder requires a stable stream_id")
        sequence_no = int(
            _scalar_option(
                options.get("frame_sequence_no", options.get("sequence_no", 0)),
                name="frame_sequence_no",
            )
        )
        operation = str(
            _scalar_option(options.get("operation", "frame"), name="operation")
        )
        reset = operation in {"open", "reset"}
        if reset:
            if sequence_no != 0:
                raise ValueError(f"operation={operation!r} requires sequence_no=0")
        elif stream_id in self._requires_reset:
            raise RuntimeError("cancelled Mimi stream requires operation='reset'")
        elif stream_id not in self._states:
            raise RuntimeError("Mimi encoder stream is not open on this replica")
        elif sequence_no != self._next_sequence.get(stream_id, 0):
            raise ValueError(
                f"Mimi encoder stream {stream_id!r} expected frame "
                f"{self._next_sequence.get(stream_id, 0)}, got {sequence_no}"
            )
        return _PreparedAudio(stream_id, sequence_no, operation, _pcm_frame(payload))

    def batch_key(self, prepared: _PreparedAudio):
        # Mimi's temporal transformer owns one scalar offset shared by all
        # rows. Streams at different frame positions therefore require
        # separate forwards, while synchronized streams can use true B>1.
        return (self.model_family, str(self.dtype), prepared.sequence_no)

    def collate(self, prepared: Sequence[_PreparedAudio]) -> AudioEncoderBatch:
        if not prepared:
            raise ValueError("Mimi encoder batch cannot be empty")
        stream_ids = [item.stream_id for item in prepared]
        if len(stream_ids) != len(set(stream_ids)):
            raise RuntimeError("one Mimi device batch cannot repeat a stream_id")
        return AudioEncoderBatch(
            tensors={
                "audio": torch.stack([item.pcm for item in prepared]).to(self.device)
            },
            lengths=torch.ones(len(prepared), dtype=torch.long),
            metadata={"prepared": list(prepared)},
        )

    def forward(self, batch: AudioEncoderBatch) -> torch.Tensor:
        items = batch.metadata["prepared"]
        with self._codec_lock:
            for item in items:
                if item.operation in {"open", "reset"}:
                    self.codec.streaming_init(1)
                    self._states[item.stream_id] = (
                        self.codec.capture_streaming_state()
                    )
                    self._requires_reset.discard(item.stream_id)
            states = [self._states[item.stream_id] for item in items]
            try:
                if batch.size == 1:
                    self.codec.restore_streaming_state(states[0])
                    self._active_stream = items[0].stream_id
                else:
                    self._merge_codec_states(states)
                    self._active_stream = None
                output = self.codec.encode_frame(batch.tensors["audio"])
                if batch.size == 1:
                    self._states[items[0].stream_id] = (
                        self.codec.capture_streaming_state()
                    )
                else:
                    merged = self.codec.capture_streaming_state()
                    for index, item in enumerate(items):
                        self._states[item.stream_id] = self._slice_codec_state(
                            merged, index
                        )
                return output
            except BaseException:
                # A partial merge must not leak its B>1 mutable shape into a
                # later singleton request.
                self.codec.streaming_init(1)
                self._active_stream = None
                raise

    @staticmethod
    def _same_scalar(values: Sequence[torch.Tensor], name: str) -> torch.Tensor:
        first = values[0]
        if any(not torch.equal(first, value) for value in values[1:]):
            raise RuntimeError(f"Mimi encoder batch has incompatible {name}")
        return first

    def _merge_codec_states(self, states: Sequence[dict[str, object]]) -> None:
        """Load request-private B=1 encoder bundles into one live B-row codec."""

        self.codec.streaming_init(len(states))
        target = self.codec.capture_streaming_state()
        for row_index, target_row in enumerate(target["conv"]):
            _, target_value, target_fresh = target_row
            for batch_index, source in enumerate(states):
                kind, value, fresh = source["conv"][row_index]
                if kind != target_row[0]:
                    raise RuntimeError("Mimi convolution state layout changed")
                target_value[batch_index].copy_(value[0])
                target_fresh[batch_index].copy_(fresh[0])
        source_offsets = [source["encoder_offset"] for source in states]
        target["encoder_offset"].copy_(
            self._same_scalar(source_offsets, "transformer offset")
        )
        for layer_index, target_kv in enumerate(target["encoder_kv"]):
            source_kvs = [source["encoder_kv"][layer_index] for source in states]
            target_kv.end_offset.copy_(
                self._same_scalar(
                    [kv.end_offset for kv in source_kvs], "KV end offset"
                )
            )
            for batch_index, source_kv in enumerate(source_kvs):
                target_kv.cache[:, batch_index].copy_(source_kv.cache[:, 0])
                target_kv.start_offset[batch_index].copy_(source_kv.start_offset[0])

    @staticmethod
    def _slice_ring(kv, index: int):
        result = type(kv)(
            1,
            int(kv.cache.shape[2]),
            int(kv.cache.shape[4]),
            int(kv.capacity),
            kv.cache.device,
            kv.cache.dtype,
        )
        result.cache.copy_(kv.cache[:, index : index + 1])
        result.end_offset.copy_(kv.end_offset)
        result.start_offset.copy_(kv.start_offset[index : index + 1])
        return result

    def _slice_codec_state(
        self, bundle: dict[str, object], index: int
    ) -> dict[str, object]:
        return {
            "batch_size": 1,
            "conv": [
                (
                    kind,
                    value[index : index + 1].clone(),
                    fresh[index : index + 1].clone(),
                )
                for kind, value, fresh in bundle["conv"]
            ],
            "encoder_kv": [
                self._slice_ring(kv, index) for kv in bundle["encoder_kv"]
            ],
            "encoder_offset": bundle["encoder_offset"].clone(),
        }

    def split(self, output: torch.Tensor, batch: AudioEncoderBatch):
        items = batch.metadata["prepared"]
        if tuple(output.shape) != (batch.size, CODEBOOKS):
            raise RuntimeError(
                f"streaming Mimi encoded shape {tuple(output.shape)}, "
                f"expected {(batch.size, CODEBOOKS)}"
            )
        results = []
        for index, item in enumerate(items):
            current = code_row(
                output[index].detach().cpu(), name="Mimi user codes"
            )
            self._next_sequence[item.stream_id] = item.sequence_no + 1
            results.append(
                AudioReferenceArtifact(
                    tensors={"user_codes": current},
                    kind="personaplex_user_codes",
                    token_count=1,
                    frame_count=1,
                    metadata={
                        "sequence_no": item.sequence_no,
                        "stream_id": item.stream_id,
                    },
                )
            )
            if item.operation == "flush":
                self._states.pop(item.stream_id, None)
                self._next_sequence.pop(item.stream_id, None)
                self._requires_reset.add(item.stream_id)
                if self._active_stream == item.stream_id:
                    self._active_stream = None
        return results

    @torch.inference_mode()
    def cancel_stream(self, stream_id: str) -> None:
        """Invalidate exactly one request-private stream after cancellation."""

        with self._codec_lock:
            if stream_id in self._states:
                self.codec.restore_streaming_state(self._states[stream_id])
                self.codec.reset_streaming()
                self._states[stream_id] = self.codec.capture_streaming_state()
                self._requires_reset.add(stream_id)
            if self._active_stream == stream_id:
                self._active_stream = None

    @torch.inference_mode()
    def cancel_active(self) -> None:
        """Compatibility fallback for callers without a stream identity."""

        stream_id = self._active_stream
        if stream_id is not None:
            self.cancel_stream(stream_id)


@dataclass
class _DecodeState:
    stream_id: str
    codec_state: dict[str, object]
    next_sequence: int = 0
    fresh: bool = True


@register_audio_decoder_hook("personaplex_mimi", "personaplex-mimi")
class PersonaPlexMimiDecoderHook(AudioDecoderHook):
    """One-frame overlap-add decoder; state is reset only at stream boundaries."""

    model_family = "personaplex_mimi"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sample_rate = int(self.config.get("sample_rate", SAMPLE_RATE))
        self.codec = _load_managed_codec(
            self,
            _checkpoint(self.model_path, self.config.get("checkpoint")),
            component="decoder",
        )
        self.codec.streaming_init(1)
        self._active_stream: str | None = None
        self._active_state: _DecodeState | None = None
        self._graph_enabled = False
        self._codec_lock = threading.RLock()

    def compile_specs(self):
        transformer = self.codec.decoder_transformer
        parameter = next(transformer.parameters())
        probe = torch.zeros(
            1,
            2,
            transformer.dim,
            device=parameter.device,
            dtype=parameter.dtype,
        )
        return (
            DecoderCompileSpec(
                name="personaplex_mimi.decoder_transformer.step",
                target=transformer.step,
                example_args=(probe,),
                install=self.codec.install_decoder_transformer_step,
                reset_after_warmup=self.codec.reset_streaming,
                mutable_module_state=True,
                compatible_with_device_graph=False,
            ),
        )

    def create_state(self, context: Mapping[str, Any]) -> _DecodeState:
        stream_id = str(
            context.get("generation_id")
            or context.get("stream_id")
            or context.get("request_id")
            or ""
        )
        if not stream_id:
            raise ValueError("Mimi decoder requires a stable generation_id")
        with self._codec_lock:
            if self._graph_enabled:
                codec_state = self.codec.capture_streaming_state(copy=True)
                self._zero_state(codec_state)
            else:
                self.codec.streaming_init(1)
                codec_state = self.codec.capture_streaming_state()
        return _DecodeState(stream_id=stream_id, codec_state=codec_state)

    @staticmethod
    def _current(chunk: CodecChunk) -> torch.Tensor:
        codes = torch.as_tensor(chunk.codes, dtype=torch.long).detach().cpu()
        if codes.ndim == 1:
            current = code_row(codes).view(1, CODEBOOKS)
        elif codes.ndim != 2:
            raise ValueError(
                f"audio_codes must be [8] or [frames, 8], got {codes.shape}"
            )
        elif codes.shape[1] == CODEBOOKS:
            current = codes.contiguous()
        elif codes.shape[0] == CODEBOOKS:
            current = codes.transpose(0, 1).contiguous()
        else:
            raise ValueError(
                f"audio_codes has no {CODEBOOKS}-codebook axis: {codes.shape}"
            )
        minimum = int(current.min().item()) if current.numel() else 0
        maximum = int(current.max().item()) if current.numel() else -1
        if minimum < 0 or maximum >= 2048:
            raise ValueError(
                "Mimi audio codes must be in [0, 2047]; "
                f"observed min={minimum} max={maximum}"
            )
        return current

    def batch_key(self, chunk: CodecChunk, state: _DecodeState):
        current = self._current(chunk)
        return (
            self.model_family,
            str(self.dtype),
            state.next_sequence,
            int(current.shape[0]),
            self._transformer_state_signature(state.codec_state, "decoder"),
        )

    @staticmethod
    def _transformer_state_signature(bundle, prefix: str):
        """Return global and row-local cursors that must agree to batch."""

        key = f"{prefix}_kv"
        if key not in bundle:
            return ()
        offset = bundle[f"{prefix}_offset"]
        if offset.numel() != 1:
            raise RuntimeError(
                f"Mimi {prefix} transformer offset must be scalar, "
                f"got {tuple(offset.shape)}"
            )
        # Every transformer layer advances in lockstep.  Sampling the first
        # ring avoids synchronizing all eight GPU layers on every streamed
        # frame; merge still verifies every layer before model execution.
        kv = bundle[key][0]
        if kv.end_offset.numel() != 1 or kv.start_offset.numel() != 1:
            raise RuntimeError(
                f"Mimi request-private {prefix} ring cursors must be scalar"
            )
        return (
            int(offset.item()),
            int(kv.end_offset.item()),
            int(kv.start_offset.item()),
        )

    def collate(
        self, chunks: Sequence[CodecChunk], states: Sequence[_DecodeState]
    ) -> AudioDecoderBatch:
        rows = [self._current(chunk) for chunk in chunks]
        if any(current.shape[0] != 1 for current in rows):
            raise ValueError(
                "each duplex graph call must decode exactly one Mimi frame"
            )
        codes = torch.cat(rows, dim=0).to(self.device)
        tensors = {"codes": codes}
        if self._graph_enabled and len(chunks) == 1:
            with torch.no_grad():
                tensors = {
                    "embedding": self.codec.model.quantizer.decode(
                        codes.view(-1, CODEBOOKS, 1)
                    )
                }
        return AudioDecoderBatch(
            tensors=tensors,
            size=len(chunks),
            metadata={"states": list(states)},
        )

    def decode_batch(self, batch: AudioDecoderBatch) -> torch.Tensor:
        states = batch.metadata["states"]
        with self._codec_lock:
            try:
                if batch.size == 1:
                    state = states[0]
                    if self._active_stream != state.stream_id:
                        self.codec.restore_streaming_state(state.codec_state)
                    self._active_stream = state.stream_id
                else:
                    # A preceding B1 CUDA-graph call keeps its newest mutable
                    # state in the live codec until the active request changes.
                    # Flush it before streaming_init(B) replaces those tensors;
                    # otherwise one row can be one frame behind despite an
                    # identical logical next_sequence batch key.
                    if self._active_state is not None:
                        self._active_state.codec_state = (
                            self.codec.capture_streaming_state(copy=True)
                        )
                    self._active_stream = None
                    self._active_state = None
                    self._merge_codec_states(states)
                output = self.codec.decode_frame(batch.tensors["codes"])
                if batch.size == 1:
                    states[0].codec_state = self.codec.capture_streaming_state()
                else:
                    merged = self.codec.capture_streaming_state()
                    for index, state in enumerate(states):
                        state.codec_state = self._slice_codec_state(merged, index)
                return output
            except BaseException:
                # A failed merge may already have resized the codec to B>1.
                # Never let that mutable live shape leak into a later B1 call;
                # request-private bundles remain unchanged for scheduler retry.
                self.codec.streaming_init(1)
                self._active_stream = None
                self._active_state = None
                raise

    @staticmethod
    def _same_scalar(values: Sequence[torch.Tensor], name: str) -> torch.Tensor:
        first = values[0]
        if any(not torch.equal(first, value) for value in values[1:]):
            raise RuntimeError(f"Mimi batch has incompatible {name}")
        return first

    def _merge_codec_states(self, states: Sequence[_DecodeState]) -> None:
        """Load request-private B=1 bundles into one live B-row codec."""

        self.codec.streaming_init(len(states))
        target = self.codec.capture_streaming_state()
        sources = [state.codec_state for state in states]
        for row_index, target_row in enumerate(target["conv"]):
            _, target_value, target_fresh = target_row
            for batch_index, source in enumerate(sources):
                kind, value, fresh = source["conv"][row_index]
                if kind != target_row[0]:
                    raise RuntimeError("Mimi convolution state layout changed")
                target_value[batch_index].copy_(value[0])
                target_fresh[batch_index].copy_(fresh[0])
        for prefix in ("encoder", "decoder"):
            key = f"{prefix}_kv"
            if key not in target:
                continue
            source_offsets = [source[f"{prefix}_offset"] for source in sources]
            target[f"{prefix}_offset"].copy_(
                self._same_scalar(source_offsets, f"{prefix} offset")
            )
            for layer_index, target_kv in enumerate(target[key]):
                source_kvs = [source[key][layer_index] for source in sources]
                target_kv.end_offset.copy_(
                    self._same_scalar(
                        [kv.end_offset for kv in source_kvs],
                        f"{prefix} KV end offset",
                    )
                )
                for batch_index, source_kv in enumerate(source_kvs):
                    target_kv.cache[:, batch_index].copy_(source_kv.cache[:, 0])
                    target_kv.start_offset[batch_index].copy_(
                        source_kv.start_offset[0]
                    )

    @staticmethod
    def _slice_ring(kv, index: int):
        result = type(kv)(
            1,
            int(kv.cache.shape[2]),
            int(kv.cache.shape[4]),
            int(kv.capacity),
            kv.cache.device,
            kv.cache.dtype,
        )
        result.cache.copy_(kv.cache[:, index : index + 1])
        result.end_offset.copy_(kv.end_offset)
        result.start_offset.copy_(kv.start_offset[index : index + 1])
        return result

    def _slice_codec_state(
        self, bundle: dict[str, object], index: int
    ) -> dict[str, object]:
        result: dict[str, object] = {
            "batch_size": 1,
            "conv": [
                (
                    kind,
                    value[index : index + 1].clone(),
                    fresh[index : index + 1].clone(),
                )
                for kind, value, fresh in bundle["conv"]
            ],
        }
        for prefix in ("encoder", "decoder"):
            key = f"{prefix}_kv"
            if key in bundle:
                result[key] = [self._slice_ring(kv, index) for kv in bundle[key]]
                result[f"{prefix}_offset"] = bundle[f"{prefix}_offset"].clone()
        return result

    @staticmethod
    def _zero_state(bundle: dict[str, object]) -> None:
        for _kind, value, fresh in bundle["conv"]:
            value.zero_()
            fresh.fill_(True)
        for prefix in ("encoder", "decoder"):
            for kv in bundle.get(f"{prefix}_kv", ()):
                kv.reset()
            offset = bundle.get(f"{prefix}_offset")
            if offset is not None:
                offset.zero_()

    def _activate_graph_state(self, state: _DecodeState) -> None:
        if self._active_state is state:
            return
        if self._active_state is not None:
            self._active_state.codec_state = self.codec.capture_streaming_state(
                copy=True
            )
        self.codec.restore_streaming_state(state.codec_state, copy=True)
        self._active_state = state
        self._active_stream = state.stream_id

    def _graph_key(self):
        return DecoderGraphBucket(
            self.model_family, "audio_codec", 1, variant=(CODEBOOKS, FRAME_SAMPLES)
        )

    def graph_key(self, batch: AudioDecoderBatch):
        # Returning a bucket asks the common engine to invoke graph_forward
        # even when the runner itself is using its eager fallback.  The Mimi
        # graph forward consumes a precomputed ``embedding`` whereas the
        # normal eager batch consumes ``codes``, so a disabled graph must use
        # decode_batch instead of returning the B1 graph bucket.
        if not self._graph_enabled or batch.size != 1:
            return None
        state = batch.metadata["states"][0]
        with self._codec_lock:
            self._activate_graph_state(state)
        return self._graph_key()

    def graph_capture_specs(self, max_batch_size: int):
        if self.device.type != "cuda" or max_batch_size < 1:
            return ()
        self._graph_enabled = True
        codes = torch.zeros(1, CODEBOOKS, dtype=torch.long, device=self.device)
        with torch.no_grad():
            embedding = self.codec.model.quantizer.decode(
                codes.view(-1, CODEBOOKS, 1)
            )
        return (
            AudioDecoderGraphSpec(
                self._graph_key(),
                {"embedding": embedding},
            ),
        )

    def graph_forward(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.codec.decode_embedding(tensors["embedding"])

    def reset_after_graph_capture(self) -> None:
        with self._codec_lock:
            self.codec.reset_streaming()
            self._active_stream = None
            self._active_state = None

    def split(self, output: torch.Tensor, batch: AudioDecoderBatch):
        pcm = output.detach().float().cpu().contiguous()
        if tuple(pcm.shape) != (batch.size, FRAME_SAMPLES):
            raise RuntimeError(
                "streaming Mimi decoded shape "
                f"{tuple(pcm.shape)}, expected {(batch.size, FRAME_SAMPLES)}"
            )
        return [
            AudioDecoderResult(
                pcm=pcm[index],
                sample_rate=self.sample_rate,
                metadata={"streaming": True, "frame_samples": FRAME_SAMPLES},
            )
            for index in range(batch.size)
        ]

    def apply_result(
        self, state: _DecodeState, chunk: CodecChunk, result: AudioDecoderResult
    ) -> None:
        del chunk, result
        state.next_sequence += 1
        state.fresh = False

    @torch.inference_mode()
    def abort(self, state: _DecodeState) -> None:
        with self._codec_lock:
            self.codec.restore_streaming_state(state.codec_state)
            self.codec.reset_streaming()
            state.codec_state = self.codec.capture_streaming_state()
            if self._active_stream == state.stream_id:
                self._active_stream = None
        state.fresh = True
        state.next_sequence = 0


__all__ = ["PersonaPlexMimiDecoderHook", "PersonaPlexMimiEncoderHook"]
