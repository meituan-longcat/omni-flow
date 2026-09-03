from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch
import pytest

from omni_flow.compute_flow.decoder.audio_decoder.base import (
    AudioDecoderGraphSpec,
    AudioDecoderHook,
)
from omni_flow.compute_flow.decoder.audio_decoder.overlap import (
    StreamingOverlapBuffer,
    crossfade,
    trim_left_context,
)
from omni_flow.compute_flow.decoder.audio_decoder.omni_role import TtsAudioDecoderRole
from omni_flow.compute_flow.decoder.audio_decoder.role import StreamingAudioDecoderEngine
from omni_flow.compute_flow.decoder.audio_decoder.types import (
    AudioDecoderBatch,
    AudioDecoderResult,
    CodecChunk,
    StreamKey,
)


def _key(index: int = 0) -> StreamKey:
    return StreamKey("s", str(index), "g", "fake", "epoch")


class _FakeHook(AudioDecoderHook):
    model_family = "fake"

    def create_state(self, context: Mapping[str, Any]) -> Any:
        return {"applied": [], "aborted": False, **context}

    def batch_key(self, chunk: CodecChunk, state: Any):
        return ("fake", chunk.metadata.get("mode", "stream"))

    def collate(
        self, chunks: Sequence[CodecChunk], states: Sequence[Any]
    ) -> AudioDecoderBatch:
        values = torch.stack([torch.as_tensor(chunk.codes) for chunk in chunks])
        return AudioDecoderBatch({"codes": values}, len(chunks))

    def decode_batch(self, batch: AudioDecoderBatch) -> Any:
        return batch.tensors["codes"] * 2

    def split(self, output: Any, batch: AudioDecoderBatch):
        return [AudioDecoderResult(row, 24000) for row in output]

    def apply_result(self, state, chunk, result):
        state["applied"].append(chunk.sequence_no)

    def finalize(self, state):
        return AudioDecoderResult(torch.tensor([99.0]), 24000)

    def abort(self, state):
        state["aborted"] = True


def test_engine_order_finalization_and_cpu_graph_fallback() -> None:
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(
        hook, max_batch_size=2, max_wait_ms=2, enable_cuda_graph=True
    )
    try:
        state = engine.begin(_key(), {})
        first = engine.submit(CodecChunk(_key(), 0, torch.tensor([1.0])))
        response = first.result(2)
        assert response.parts[0].pcm.tolist() == [2.0]
        assert state["applied"] == [0]
        final = engine.submit(
            CodecChunk(_key(), 1, torch.tensor([2.0]), is_final=True)
        ).result(2)
        assert final.finished and [part.pcm.tolist() for part in final.parts] == [
            [4.0],
            [99.0],
        ]
        assert len(engine.states) == 0
    finally:
        engine.close()


def test_engine_sweeps_unfinalized_streams_without_future_traffic() -> None:
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(
        hook,
        state_ttl_seconds=0.04,
        state_sweep_interval_seconds=0.01,
    )
    state = engine.begin(_key(), {})
    sweeper = engine._state_sweeper_thread
    try:
        deadline = time.monotonic() + 1.0
        while len(engine.states) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(engine.states) == 0
        assert state["aborted"] is True
    finally:
        engine.close()
    assert sweeper is not None and not sweeper.is_alive()


def test_engine_sweeper_preserves_leased_state_until_release() -> None:
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(
        hook,
        state_ttl_seconds=0.04,
        state_sweep_interval_seconds=0.01,
    )
    state = engine.begin(_key(), {})
    engine.states.reserve(_key(), 0)
    try:
        time.sleep(0.08)
        assert len(engine.states) == 1
        assert state["aborted"] is False
        engine.states.release(_key(), 0)
        deadline = time.monotonic() + 1.0
        while len(engine.states) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(engine.states) == 0
        assert state["aborted"] is True
    finally:
        engine.close()


def test_engine_sweeper_preserves_queued_state_past_ttl() -> None:
    batch_entered = threading.Event()
    batch_allowed = threading.Event()

    class _BlockingFirstBatchHook(_FakeHook):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def decode_batch(self, batch):
            self.calls += 1
            if self.calls == 1:
                batch_entered.set()
                assert batch_allowed.wait(1.0)
            return super().decode_batch(batch)

    hook = _BlockingFirstBatchHook(
        "fake", device=torch.device("cpu"), dtype=torch.float32
    )
    engine = StreamingAudioDecoderEngine(
        hook,
        max_batch_size=1,
        max_wait_ms=0,
        state_ttl_seconds=0.04,
        state_sweep_interval_seconds=0.01,
    )
    first_state = engine.begin(_key(1), {})
    queued_state = engine.begin(_key(2), {})
    try:
        first = engine.submit(
            CodecChunk(_key(1), 0, torch.tensor([1.0]))
        )
        assert batch_entered.wait(0.5)
        queued = engine.submit(
            CodecChunk(_key(2), 0, torch.tensor([2.0]))
        )
        time.sleep(0.08)

        snapshot = engine.states.snapshot(_key(2))
        assert snapshot.pending_count == 1
        assert queued_state["aborted"] is False

        batch_allowed.set()
        assert first.result(1).parts[0].pcm.tolist() == [2.0]
        assert queued.result(1).parts[0].pcm.tolist() == [4.0]
        assert first_state["aborted"] is False
        assert queued_state["aborted"] is False
    finally:
        batch_allowed.set()
        engine.close()


def test_engine_submit_retains_state_while_batch_key_is_resolving() -> None:
    batch_key_entered = threading.Event()
    batch_key_allowed = threading.Event()

    class _BlockingBatchKeyHook(_FakeHook):
        def batch_key(self, chunk, state):
            batch_key_entered.set()
            assert batch_key_allowed.wait(1.0)
            return super().batch_key(chunk, state)

    hook = _BlockingBatchKeyHook(
        "fake", device=torch.device("cpu"), dtype=torch.float32
    )
    engine = StreamingAudioDecoderEngine(
        hook,
        max_wait_ms=0,
        state_ttl_seconds=0.04,
        state_sweep_interval_seconds=None,
    )
    state = engine.begin(_key(), {})
    submitted = {}

    def submit():
        try:
            submitted["future"] = engine.submit(
                CodecChunk(_key(), 0, torch.tensor([1.0]))
            )
        except BaseException as exc:
            submitted["error"] = exc

    thread = threading.Thread(target=submit)
    thread.start()
    try:
        assert batch_key_entered.wait(0.5)
        time.sleep(0.08)
        assert engine.sweep_expired() == ()
        assert engine.states.snapshot(_key()).pending_count == 1
        assert state["aborted"] is False

        batch_key_allowed.set()
        thread.join(1.0)
        assert not thread.is_alive()
        assert "error" not in submitted
        response = submitted["future"].result(1.0)
        assert response.parts[0].pcm.tolist() == [2.0]
    finally:
        batch_key_allowed.set()
        thread.join(1.0)
        engine.close()


def test_engine_default_ttl_does_not_start_unconfigured_sweeper() -> None:
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(hook)
    try:
        assert engine._state_sweeper_thread is None
    finally:
        engine.close()


def test_manual_sweep_activates_device_and_isolates_abort_failures() -> None:
    class _AbortOnceHook(_FakeHook):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.activation_threads = []
            self.abort_calls = []

        def activate_device(self):
            self.activation_threads.append(threading.get_ident())

        def abort(self, state):
            self.abort_calls.append(state)
            if len(self.abort_calls) == 1:
                raise RuntimeError("first orphan abort failed")
            super().abort(state)

    hook = _AbortOnceHook(
        "fake", device=torch.device("cpu"), dtype=torch.float32
    )
    engine = StreamingAudioDecoderEngine(hook, state_ttl_seconds=None)
    first = engine.begin(_key(1), {}, ttl_seconds=0.01)
    second = engine.begin(_key(2), {}, ttl_seconds=0.01)
    try:
        time.sleep(0.02)
        assert engine.sweep_expired() == (_key(1), _key(2))
        assert hook.activation_threads[-1] == threading.get_ident()
        assert hook.abort_calls == [first, second]
        assert second["aborted"] is True
        assert len(engine.states) == 0
    finally:
        engine.close()


def test_engine_captures_declared_graphs_before_scheduler_start(monkeypatch) -> None:
    captured = []
    caller_thread = threading.get_ident()

    class _CaptureHook(_FakeHook):
        def cuda_graph_capture_specs(self, max_batch_size):
            assert max_batch_size == 4
            return (AudioDecoderGraphSpec(("fake", 1), {"codes": torch.zeros(1)}),)

        def graph_forward(self, tensors):
            return tensors["codes"]

    class _GraphRunner:
        captured_keys = ()
        disabled_keys = ()

        @staticmethod
        def capture(key, tensors, forward):
            captured.append((key, tuple(tensors), forward, threading.get_ident()))
            return True

    monkeypatch.setattr(
        "omni_flow.compute_flow.decoder.audio_decoder.role."
        "create_decoder_graph_runner",
        lambda *args, **kwargs: _GraphRunner(),
    )
    hook = _CaptureHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(hook, max_batch_size=4, enable_cuda_graph=True)
    try:
        assert captured[0][:3] == (("fake", 1), ("codes",), hook.graph_forward)
        assert captured[0][3] != caller_thread
    finally:
        engine.close()


def test_overlap_helpers() -> None:
    left = torch.tensor([0.0, 2.0, 4.0])
    right = torch.tensor([8.0, 10.0, 12.0])
    assert crossfade(left, right, samples=2).tolist() == [0.0, 2.0, 10.0, 12.0]
    assert trim_left_context(
        torch.arange(10), context_frames=2, hop_length=2, expected_samples=3
    ).tolist() == [4, 5, 6]

    buffer = StreamingOverlapBuffer(2)
    assert buffer.push(torch.tensor([0.0, 1.0, 2.0, 3.0])).tolist() == [0.0, 1.0]
    assert buffer.push(torch.tensor([2.0, 3.0, 4.0, 5.0])).tolist() == [2.0, 3.0]
    assert buffer.flush().tolist() == [4.0, 5.0]


def test_role_flattens_pcm_parts_and_serializes_metadata() -> None:
    class _MM:
        def __init__(self):
            self.allocations = []

        def create_output(self, name, **kwargs):
            self.allocations.append((name, kwargs))
            return torch.empty(kwargs["shape"], dtype=kwargs["dtype"])

        @staticmethod
        def wrap_output_for_return(value):
            assert all(not isinstance(item, (dict, list)) for item in value.values())
            return value

    role = object.__new__(TtsAudioDecoderRole)
    role.memory_manager = _MM()
    response = SimpleNamespace(
        parts=(
            AudioDecoderResult(torch.tensor([0.1, 0.2]), 24000, {"codec_frames": 2}),
            AudioDecoderResult(torch.tensor([0.3]), 24000, {"tail": True}),
        ),
        finished=True,
    )
    meta = SimpleNamespace(gc_id="request", session_id="session")

    frame = role._wrap_response(response, 4, meta)

    torch.testing.assert_close(frame["audio_parts"], torch.tensor([0.1, 0.2, 0.3]))
    assert role.memory_manager.allocations[0][0] == "audio_parts"
    assert frame["sample_rate"] == 24000
    assert frame["decoder_finish"] is True
    assert json.loads(frame["decoder_metadata"]) == [
        {"codec_frames": 2},
        {"tail": True},
    ]


def test_role_rejects_chunk_before_chunk_zero() -> None:
    class _States:
        @staticmethod
        def snapshot(key):
            from omni_flow.compute_flow.decoder.audio_decoder.state_store import (
                UnknownStreamError,
            )

            raise UnknownStreamError(f"unknown decoder stream: {key}")

    class _Engine:
        def __init__(self):
            self.states = _States()

        @staticmethod
        def sweep_expired():
            return ()

        def begin(self, key, context):
            raise AssertionError("out-of-order chunk must fail before begin")

        def submit(self, chunk):
            raise AssertionError("out-of-order chunk must fail before submit")

        def abort(self, key):
            raise AssertionError(f"unexpected abort: {key}")

    class _MM:
        @staticmethod
        def get_real_tensor(value):
            return value

    async def run():
        role = object.__new__(TtsAudioDecoderRole)
        role.engine = _Engine()
        role.memory_manager = _MM()
        role.decoder_name = "fake"
        role.replica_epoch = "epoch"
        meta = SimpleNamespace(session_id="s", gc_id="r", meta={})
        params = {
            "audio_codes": torch.tensor([[1, 2]]),
            "sequence_no": 1,
            "generation_id": "g",
        }
        with pytest.raises(AssertionError, match="expected sequence 0, got 1"):
            await role.decode(meta, params).__anext__()

    asyncio.run(run())
