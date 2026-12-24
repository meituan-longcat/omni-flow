from __future__ import annotations

import threading
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from omni_flow.examples.personaplex.role_impl.mimi import (
    PersonaPlexMimiEncoderHook,
    _PreparedAudio,
)
from omni_flow.examples.personaplex.role_impl.protocol import CODEBOOKS, FRAME_SAMPLES


def test_mimi_encoder_warmup_reuses_graph_after_stream_reset(monkeypatch):
    from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole
    from omni_flow.examples.personaplex.role_impl import mimi
    from omni_flow.examples.personaplex.role_impl.modeling.streaming_mimi import _MimiStreamingTransformer

    tower = _MimiStreamingTransformer(num_layers=1, dim=8, num_heads=2, context=8).eval()
    for parameter in tower.parameters():
        torch.nn.init.normal_(parameter, std=0.03)
    tower.requires_grad_(False)
    eager = deepcopy(tower)
    installed = []
    graphs = []
    codec = SimpleNamespace(
        encoder_transformer=tower, streaming_init=tower.streaming_init,
        reset_streaming=tower.reset_streaming,
        install_encoder_transformer_step=installed.append,
    )
    monkeypatch.setattr(mimi, "_load_managed_codec", lambda *_args, **_kwargs: codec)
    hook = PersonaPlexMimiEncoderHook("unused", device="cpu", dtype=torch.float32)

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    role = SimpleNamespace(device=torch.device("cpu"), hook=hook)
    BatchedAudioEncoderRole._initialize_compile_runtime(
        role, {"enabled": True, "backend": backend, "fullgraph": True, "fallback_to_eager": False}, {},
    )
    warmed_graphs = len(graphs)
    assert warmed_graphs > 0
    conv = torch.nn.Conv1d(1, 8, 1).eval().requires_grad_(False)
    with torch.inference_mode():
        for _stream in range(2):
            tower.streaming_init(1)
            eager.streaming_init(1)
            for _frame in range(3):
                hidden = conv(torch.randn(1, 1, 2)).transpose(1, 2)
                torch.testing.assert_close(installed[0](hidden), eager.step(hidden))
                assert len(graphs) == warmed_graphs, "stream reset recompiled the warmed transformer"


class _FakeRing:
    def __init__(self, batch_size, heads, dim, capacity, device, dtype) -> None:
        self.capacity = capacity
        self.cache = torch.zeros(1, batch_size, heads, capacity, dim, dtype=dtype)
        self.start_offset = torch.zeros(batch_size, dtype=torch.long)
        self.end_offset = torch.zeros((), dtype=torch.long)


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
            "encoder_offset": torch.zeros(1, dtype=torch.long),
            "encoder_kv": [
                _FakeRing(batch_size, 1, 1, 2, torch.device("cpu"), torch.float32)
            ],
        }

    def capture_streaming_state(self):
        return self.bundle

    def restore_streaming_state(self, bundle):
        self.bundle = bundle

    def reset_streaming(self):
        for _kind, value, fresh in self.bundle["conv"]:
            value.zero_()
            fresh.fill_(True)
        self.bundle["encoder_offset"].zero_()
        for ring in self.bundle["encoder_kv"]:
            ring.cache.zero_()
            ring.start_offset.zero_()
            ring.end_offset.zero_()

    def encode_frame(self, audio):
        self.calls.append(audio.clone())
        values = audio[:, :1].view(-1, 1, 1)
        self.bundle["conv"][0][1].add_(values)
        self.bundle["encoder_offset"].add_(1)
        self.bundle["encoder_kv"][0].end_offset.add_(1)
        codes = audio[:, :1].round().long()
        return codes.expand(-1, CODEBOOKS).contiguous()


def _state(value: float, *, offset: int = 0):
    ring = _FakeRing(1, 1, 1, 2, torch.device("cpu"), torch.float32)
    ring.end_offset.fill_(offset)
    return {
        "batch_size": 1,
        "conv": [
            (
                "conv",
                torch.full((1, 1, 2), value),
                torch.tensor([False]),
            )
        ],
        "encoder_offset": torch.tensor([offset]),
        "encoder_kv": [ring],
    }


def _item(name: str, value: float, *, sequence_no: int = 4, operation="frame"):
    return _PreparedAudio(
        name,
        sequence_no,
        operation,
        torch.full((FRAME_SAMPLES,), value),
    )


def _hook() -> PersonaPlexMimiEncoderHook:
    hook = object.__new__(PersonaPlexMimiEncoderHook)
    hook.codec = _FakeCodec()
    hook.device = torch.device("cpu")
    hook.dtype = torch.float32
    hook._codec_lock = threading.RLock()
    hook._active_stream = None
    hook._states = {"a": _state(10), "b": _state(20)}
    hook._next_sequence = {"a": 4, "b": 4}
    hook._requires_reset = set()
    return hook


def test_mimi_encoder_merges_two_streams_for_one_model_forward_and_splits_state():
    hook = _hook()
    items = [_item("a", 2), _item("b", 5)]

    batch = hook.collate(items)
    output = hook.forward(batch)
    results = hook.split(output, batch)

    assert len(hook.codec.calls) == 1
    assert hook.codec.calls[0].shape == (2, FRAME_SAMPLES)
    assert [result.tensors["user_codes"].tolist() for result in results] == [
        [2] * CODEBOOKS,
        [5] * CODEBOOKS,
    ]
    assert hook._states["a"]["conv"][0][1].flatten().tolist() == [12.0, 12.0]
    assert hook._states["b"]["conv"][0][1].flatten().tolist() == [25.0, 25.0]
    assert hook._next_sequence == {"a": 5, "b": 5}


def test_mimi_encoder_batch_key_separates_different_temporal_offsets():
    hook = _hook()
    assert hook.batch_key(_item("a", 1, sequence_no=4)) != hook.batch_key(
        _item("b", 1, sequence_no=5)
    )


def test_mimi_encoder_rejects_duplicate_stream_rows():
    hook = _hook()
    with pytest.raises(RuntimeError, match="repeat a stream_id"):
        hook.collate([_item("a", 1), _item("a", 2)])


def test_mimi_encoder_cancel_invalidates_only_target_stream():
    hook = _hook()

    hook.cancel_stream("a")

    assert "a" in hook._requires_reset
    assert "b" not in hook._requires_reset
    assert hook._states["a"]["conv"][0][1].count_nonzero().item() == 0
    assert hook._states["b"]["conv"][0][1].flatten().tolist() == [20.0, 20.0]
