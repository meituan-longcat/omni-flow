from __future__ import annotations

import threading

import pytest
import torch

from omni_flow.compute_flow.decoder.audio_decoder import CodecChunk, StreamKey
from omni_flow.examples.personaplex.role_impl.mimi import (
    PersonaPlexMimiDecoderHook,
    _DecodeState,
)
from omni_flow.examples.personaplex.role_impl.protocol import (
    CODEBOOKS,
    FRAME_SAMPLES,
)


class _FakeRing:
    def __init__(
        self,
        batch_size: int,
        heads: int,
        dim: int,
        capacity: int,
        device,
        dtype,
    ) -> None:
        self.capacity = capacity
        self.cache = torch.zeros(
            1, batch_size, heads, capacity, dim, device=device, dtype=dtype
        )
        self.start_offset = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.end_offset = torch.zeros((), dtype=torch.long, device=device)


class _FakeCodec:
    def __init__(self) -> None:
        self.calls = []
        self.streaming_init(1)

    def streaming_init(self, batch_size: int) -> None:
        self.bundle = {
            "batch_size": batch_size,
            "conv": [
                (
                    "conv",
                    torch.zeros(batch_size, 1, 2),
                    torch.ones(batch_size, dtype=torch.bool),
                )
            ],
            "decoder_offset": torch.zeros(batch_size, dtype=torch.long),
            "decoder_kv": [
                _FakeRing(batch_size, 1, 1, 2, torch.device("cpu"), torch.float32)
            ],
        }

    def capture_streaming_state(self, copy: bool = False):
        if not copy:
            return self.bundle
        cloned = {
            "batch_size": self.bundle["batch_size"],
            "conv": [
                (kind, value.clone(), fresh.clone())
                for kind, value, fresh in self.bundle["conv"]
            ],
            "decoder_offset": self.bundle["decoder_offset"].clone(),
            "decoder_kv": [],
        }
        for source in self.bundle["decoder_kv"]:
            ring = _FakeRing(
                source.cache.shape[1],
                source.cache.shape[2],
                source.cache.shape[4],
                source.capacity,
                source.cache.device,
                source.cache.dtype,
            )
            ring.cache.copy_(source.cache)
            ring.start_offset.copy_(source.start_offset)
            ring.end_offset.copy_(source.end_offset)
            cloned["decoder_kv"].append(ring)
        return cloned

    def restore_streaming_state(self, bundle):
        self.bundle = bundle

    def decode_frame(self, codes):
        self.calls.append(codes.clone())
        values = self.bundle["conv"][0][1]
        values.add_(codes[:, :1].view(-1, 1, 1))
        self.bundle["decoder_offset"].add_(1)
        self.bundle["decoder_kv"][0].end_offset.add_(1)
        return codes.sum(dim=1, keepdim=True).float().expand(-1, FRAME_SAMPLES)


def _state(name: str, value: float, *, offset: int = 0) -> _DecodeState:
    ring = _FakeRing(1, 1, 1, 2, torch.device("cpu"), torch.float32)
    ring.end_offset.fill_(offset)
    return _DecodeState(
        stream_id=name,
        codec_state={
            "batch_size": 1,
            "conv": [
                (
                    "conv",
                    torch.full((1, 1, 2), value),
                    torch.tensor([False]),
                )
            ],
            "decoder_offset": torch.tensor([offset]),
            "decoder_kv": [ring],
        },
        next_sequence=4,
        fresh=False,
    )


def _chunk(name: str, first_code: int) -> CodecChunk:
    return CodecChunk(
        StreamKey("session", name, name, "mimi", "epoch"),
        sequence_no=4,
        codes=torch.tensor([first_code] + [1] * (CODEBOOKS - 1)),
    )


def test_mimi_decoder_merges_state_rows_for_one_model_forward_and_splits_them():
    hook = object.__new__(PersonaPlexMimiDecoderHook)
    hook.codec = _FakeCodec()
    hook.device = torch.device("cpu")
    hook.dtype = torch.float32
    hook.sample_rate = 24000
    hook._graph_enabled = False
    hook._codec_lock = threading.RLock()
    hook._active_stream = None
    hook._active_state = None
    states = [_state("a", 10), _state("b", 20)]
    chunks = [_chunk("a", 2), _chunk("b", 5)]

    assert hook.batch_key(chunks[0], states[0]) == hook.batch_key(chunks[1], states[1])
    batch = hook.collate(chunks, states)
    output = hook.decode_batch(batch)
    results = hook.split(output, batch)

    assert len(hook.codec.calls) == 1
    assert hook.codec.calls[0].shape == (2, CODEBOOKS)
    assert len(results) == 2
    assert all(result.pcm.shape == (FRAME_SAMPLES,) for result in results)
    assert states[0].codec_state["conv"][0][1].flatten().tolist() == [12.0, 12.0]
    assert states[1].codec_state["conv"][0][1].flatten().tolist() == [25.0, 25.0]


def test_mimi_decoder_disabled_graph_routes_b1_through_decode_batch():
    hook = object.__new__(PersonaPlexMimiDecoderHook)
    hook.codec = _FakeCodec()
    hook.device = torch.device("cpu")
    hook.dtype = torch.float32
    hook.sample_rate = 24000
    hook._graph_enabled = False
    hook._codec_lock = threading.RLock()
    hook._active_stream = None
    hook._active_state = None
    state = _state("a", 10)
    batch = hook.collate([_chunk("a", 2)], [state])

    assert set(batch.tensors) == {"codes"}
    assert hook.graph_key(batch) is None
    output = hook.decode_batch(batch)

    assert output.shape == (1, FRAME_SAMPLES)
    assert len(hook.codec.calls) == 1


def test_mimi_decoder_flushes_live_graph_state_before_forming_a_real_batch():
    hook = object.__new__(PersonaPlexMimiDecoderHook)
    hook.codec = _FakeCodec()
    hook.device = torch.device("cpu")
    hook.dtype = torch.float32
    hook.sample_rate = 24000
    hook._graph_enabled = False
    hook._codec_lock = threading.RLock()
    states = [_state("a", 10), _state("b", 20, offset=1)]
    chunks = [_chunk("a", 2), _chunk("b", 5)]

    # Model a completed B1 graph call: the codec owns the newest value while
    # the request bundle still contains the previous frame's snapshot.
    hook.codec.bundle = hook.codec.capture_streaming_state(copy=True)
    hook.codec.bundle["conv"][0][1].fill_(30)
    hook.codec.bundle["decoder_offset"].fill_(1)
    hook.codec.bundle["decoder_kv"][0].end_offset.fill_(1)
    hook._active_stream = "a"
    hook._active_state = states[0]

    batch = hook.collate(chunks, states)
    hook.decode_batch(batch)

    assert states[0].codec_state["conv"][0][1].flatten().tolist() == [32.0, 32.0]
    assert states[1].codec_state["conv"][0][1].flatten().tolist() == [25.0, 25.0]
    assert hook._active_stream is None
    assert hook._active_state is None


def test_mimi_decoder_batch_key_rejects_incompatible_transformer_cursors():
    hook = object.__new__(PersonaPlexMimiDecoderHook)
    hook.dtype = torch.float32
    chunk_a = _chunk("a", 2)
    chunk_b = _chunk("b", 5)

    assert hook.batch_key(chunk_a, _state("a", 10, offset=0)) != hook.batch_key(
        chunk_b, _state("b", 20, offset=1)
    )


def test_mimi_decoder_failed_merge_cannot_leak_a_batched_live_shape():
    hook = object.__new__(PersonaPlexMimiDecoderHook)
    hook.codec = _FakeCodec()
    hook.device = torch.device("cpu")
    hook.dtype = torch.float32
    hook.sample_rate = 24000
    hook._graph_enabled = False
    hook._codec_lock = threading.RLock()
    hook._active_stream = None
    hook._active_state = None
    states = [_state("a", 10), _state("b", 20)]
    batch = hook.collate([_chunk("a", 2), _chunk("b", 5)], states)

    def incompatible(_states):
        hook.codec.streaming_init(2)
        raise RuntimeError("incompatible decoder offset")

    hook._merge_codec_states = incompatible
    with pytest.raises(RuntimeError, match="incompatible decoder offset"):
        hook.decode_batch(batch)

    assert hook.codec.bundle["batch_size"] == 1
    assert hook.codec.bundle["conv"][0][1].shape[0] == 1
    assert hook._active_stream is None
    assert hook._active_state is None
