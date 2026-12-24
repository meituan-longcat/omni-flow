from __future__ import annotations

import asyncio
import json
import threading
import time
import weakref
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


def _close_engine(engine):
    completion = engine.close_async()
    completion.wait(3)
    engine.scheduler.require_confirmed()


def _completed(value=None):
    from omni_flow.control_flow import native
    work = native().NativeQueuedCompute(None, native().NativeBusinessSession())
    assert work.claim()
    work.complete(value=value)
    return work


async def _local_real_tensor(value):
    return value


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
        state = engine.begin_async(_key(), {}).result(3)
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
        _close_engine(engine)


def test_completed_future_does_not_retain_request_input() -> None:
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(hook, max_batch_size=1, max_wait_ms=0)
    try:
        engine.begin_async(_key(), {}).result(3)
        codes = torch.tensor([3.0])
        reference = weakref.ref(codes)
        future = engine.submit(CodecChunk(_key(), 0, codes, is_final=True))
        del codes
        response = future.result(2)
        assert response.parts[0].pcm.tolist() == [6.0]
        # Keep both Future and response alive, without GC or a next request.
        assert reference() is None
    finally:
        _close_engine(engine)


def test_engine_sweeps_unfinalized_streams_without_future_traffic() -> None:
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(
        hook,
        state_ttl_seconds=0.04,
        state_sweep_interval_seconds=0.01,
    )
    state = engine.begin_async(_key(), {}).result(3)
    owner = engine.scheduler._owner
    try:
        deadline = time.monotonic() + 1.0
        while len(engine.states) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(engine.states) == 0
        assert state["aborted"] is True
    finally:
        _close_engine(engine)
    assert owner.closed


def test_engine_sweeper_preserves_leased_state_until_release() -> None:
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(
        hook,
        state_ttl_seconds=0.04,
        state_sweep_interval_seconds=0.01,
    )
    state = engine.begin_async(_key(), {}).result(3)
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
        _close_engine(engine)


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
    first_state = engine.begin_async(_key(1), {}).result(3)
    queued_state = engine.begin_async(_key(2), {}).result(3)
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
        _close_engine(engine)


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
    state = engine.begin_async(_key(), {}).result(3)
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
        assert engine.states.sweep_expired() == ()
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
        _close_engine(engine)


def test_engine_default_ttl_does_not_start_unconfigured_sweeper() -> None:
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(hook)
    try:
        assert engine.scheduler._owner.sweep_interval is None
    finally:
        _close_engine(engine)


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
    first = engine.begin_async(_key(1), {}, ttl_seconds=0.01).result(3)
    second = engine.begin_async(_key(2), {}, ttl_seconds=0.01).result(3)
    try:
        time.sleep(0.02)
        with pytest.raises(RuntimeError, match="first orphan abort failed"):
            engine.sweep_expired_async().result(3)
        assert hook.activation_threads[-1] == engine.scheduler._owner.worker_ident
        assert hook.activation_threads[-1] != threading.get_ident()
        assert hook.abort_calls == [first, second]
        assert second["aborted"] is True
        assert engine.states.get(_key(1)) is first
        assert len(engine.states) == 1
        # A failed abort retains its state, and a later real cleanup retries it.
        assert engine.abort_async(_key(1)).result(3)
        assert first["aborted"] and len(engine.states) == 0
    finally:
        _close_engine(engine)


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
        assert captured[0][:2] == (("fake", 1), ("codes",))
        from omni_flow.compute_flow.utils.modeling.backend import model_forward
        assert captured[0][2].func is model_forward
        assert captured[0][2].args == (hook.graph_forward,)
        assert captured[0][3] != caller_thread
    finally:
        _close_engine(engine)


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
        def sweep_expired_async():
            return _completed(())

        def begin_async(self, key, context):
            raise AssertionError("out-of-order chunk must fail before begin")

        def submit(self, chunk):
            raise AssertionError("out-of-order chunk must fail before submit")

        def abort_async(self, key):
            raise AssertionError(f"unexpected abort: {key}")

    class _MM:
        @staticmethod
        async def get_real_tensor_async(value):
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
        from omni_flow.compute_flow.decoder.audio_decoder.state_store import StreamStateError
        with pytest.raises(StreamStateError, match="expected sequence 0, got 1"):
            await role.decode(meta, params).__anext__()

    asyncio.run(run())


def test_role_cancellation_drains_worker_before_releasing_stream():
    entered = threading.Event()
    release = threading.Event()

    class BlockingHook(_FakeHook):
        def decode_batch(self, batch):
            entered.set()
            assert release.wait(5), "test did not release decoder worker"
            return super().decode_batch(batch)

    async def run():
        hook = BlockingHook("fake", device=torch.device("cpu"), dtype=torch.float32)
        engine = StreamingAudioDecoderEngine(hook, max_wait_ms=0)
        role = object.__new__(TtsAudioDecoderRole)
        role.engine = engine
        role.memory_manager = SimpleNamespace(get_real_tensor_async=_local_real_tensor)
        role.decoder_name = "fake"
        role.replica_epoch = "epoch"
        role._wrap_response = lambda response, *_: response
        meta = SimpleNamespace(session_id="s", gc_id="r", meta={})
        params = {"audio_codes": torch.tensor([[1, 2]]), "sequence_no": 0,
                  "generation_id": "g"}
        task = asyncio.create_task(role.decode(meta, params).__anext__())
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            key = role._stream_key(meta, params)
            state = engine.states.get(key)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not task.done()
                assert engine.states.get(key) is state
                assert not state["aborted"]
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert state["applied"] == [0]
            assert state["aborted"]
            assert len(engine.states) == 0
            recovered = await role.decode(meta, {**params, "is_final": True}).__anext__()
            assert recovered.finished
            assert len(engine.states) == 0
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            _close_engine(engine)

    asyncio.run(run())


def test_role_initialization_keeps_event_loop_live_and_drains_repeated_cancel():
    entered, finish = threading.Event(), threading.Event()
    created = []
    worker_threads = []

    class BlockingInitHook(_FakeHook):
        def create_state(self, context):
            worker_threads.append(threading.get_ident())
            entered.set()
            assert finish.wait(5), "event loop did not release initialization"
            state = super().create_state(context)
            created.append(state)
            return state

    async def run():
        hook = BlockingInitHook("fake", device=torch.device("cpu"), dtype=torch.float32)
        engine = StreamingAudioDecoderEngine(hook, max_wait_ms=0)
        role = object.__new__(TtsAudioDecoderRole)
        role.engine = engine
        role.memory_manager = SimpleNamespace(get_real_tensor_async=_local_real_tensor)
        role.decoder_name, role.replica_epoch = "fake", "epoch"
        role._wrap_response = lambda response, *_: response
        meta = SimpleNamespace(session_id="s", gc_id="r", meta={})
        params = {"audio_codes": torch.tensor([[1, 2]]), "sequence_no": 0,
                  "generation_id": "g"}
        task = asyncio.create_task(role.decode(meta, params).__anext__())
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            assert worker_threads == [engine.scheduler._owner.worker_ident]
            assert worker_threads[0] != threading.get_ident()
            # Reaching this coroutine while create_state is blocked also checks
            # that other response publishers/cancellation can make progress.
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not task.done()
                assert not created
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert created[0]["aborted"]
            assert created[0]["applied"] == []
            assert len(engine.states) == 0
            recovered = await role.decode(meta, {**params, "is_final": True}).__anext__()
            assert recovered.finished
            assert len(engine.states) == 0
        finally:
            finish.set()
            await asyncio.gather(task, return_exceptions=True)
            _close_engine(engine)

    asyncio.run(run())


def test_duplicate_begin_cleans_new_state_without_aborting_existing_stream():
    created = []

    class TrackingHook(_FakeHook):
        def create_state(self, context):
            state = super().create_state(context)
            created.append(state)
            return state

    hook = TrackingHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    engine = StreamingAudioDecoderEngine(hook, max_wait_ms=0)
    try:
        state = engine.begin_async(_key(), {}).result(2)
        from omni_flow.compute_flow.decoder.audio_decoder.state_store import DuplicateStreamError
        with pytest.raises(DuplicateStreamError, match="already"):
            engine.begin_async(_key(), {}).result(2)
        assert engine.states.get(_key()) is state
        assert not state["aborted"]
        assert created[1]["aborted"]
    finally:
        _close_engine(engine)


def test_role_duplicate_initialization_does_not_abort_existing_stream():
    from omni_flow.compute_flow.decoder.audio_decoder.state_store import DuplicateStreamError

    async def run():
        hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
        engine = StreamingAudioDecoderEngine(hook, max_wait_ms=0)
        role = object.__new__(TtsAudioDecoderRole)
        role.engine = engine
        role.memory_manager = SimpleNamespace(get_real_tensor_async=_local_real_tensor)
        role.decoder_name, role.replica_epoch = "fake", "epoch"
        meta = SimpleNamespace(session_id="s", gc_id="r", meta={})
        params = {"audio_codes": torch.tensor([[1, 2]]), "sequence_no": 0,
                  "generation_id": "g"}
        key = role._stream_key(meta, params)
        state = engine.begin_async(key, {}).result(3)
        try:
            with pytest.raises(DuplicateStreamError):
                await role.decode(meta, params).__anext__()
            assert engine.states.get(key) is state
            assert not state["aborted"]
        finally:
            _close_engine(engine)

    asyncio.run(run())


def test_role_queued_begin_cancellation_does_not_initialize_or_wait_for_unrelated_compute():
    entered, release, submitted = threading.Event(), threading.Event(), threading.Event()
    created = []
    class BlockingBeginHook(_FakeHook):
        def create_state(self, context):
            created.append(context.get("blocking", False))
            if context.get("blocking"):
                entered.set()
                assert release.wait(5)
            return super().create_state(context)
    async def run():
        hook = BlockingBeginHook("fake", device=torch.device("cpu"), dtype=torch.float32)
        engine = StreamingAudioDecoderEngine(hook, max_wait_ms=0)
        head_key = StreamKey("other", "head", "head", "fake", "epoch")
        head = None
        original = engine.begin_async
        def tracked(key, context):
            nonlocal head
            # Enter the real queued-begin phase after the real sweep has
            # completed. Both head and target still use the original queue.
            assert head is None
            head = original(head_key, {"blocking": True})
            result = original(key, context)
            submitted.set()
            return result
        engine.begin_async = tracked
        role = object.__new__(TtsAudioDecoderRole)
        role.engine = engine
        role.memory_manager = SimpleNamespace(get_real_tensor_async=_local_real_tensor)
        role.decoder_name = "fake"
        role.replica_epoch = "epoch"
        meta = SimpleNamespace(session_id="s", gc_id="r", meta={})
        params = {"audio_codes": torch.tensor([[1, 2]]), "sequence_no": 0, "generation_id": "g"}
        task = asyncio.create_task(role.decode(meta, params).__anext__())
        try:
            assert await asyncio.to_thread(submitted.wait, 2)
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert not head.done()
            assert created == [True]
            assert len(engine.states) == 0
        finally:
            release.set()
            if head is not None:
                head.result(2)
            _close_engine(engine)
        assert created == [True]
    asyncio.run(run())


def test_running_cancel_retains_physical_failure_as_cause():
    entered, release = threading.Event(), threading.Event()
    class FailingHook(_FakeHook):
        def decode_batch(self, batch):
            entered.set()
            assert release.wait(5)
            raise ValueError("physical decode failed")
    async def run():
        hook=FailingHook("fake", device=torch.device("cpu"), dtype=torch.float32)
        engine=StreamingAudioDecoderEngine(hook, max_wait_ms=0)
        role=object.__new__(TtsAudioDecoderRole)
        role.engine=engine
        role.memory_manager=SimpleNamespace(get_real_tensor_async=_local_real_tensor)
        role.decoder_name="fake"
        role.replica_epoch="epoch"
        meta=SimpleNamespace(session_id="s", gc_id="r", meta={})
        params={"audio_codes":torch.tensor([[1, 2]]),"sequence_no":0,"generation_id":"g"}
        task=asyncio.create_task(role.decode(meta, params).__anext__())
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError) as failure:
                await asyncio.wait_for(task, 2)
            assert isinstance(failure.value.__cause__, ValueError)
            assert str(failure.value.__cause__) == "physical decode failed"
            assert len(engine.states) == 0
        finally:
            release.set()
            _close_engine(engine)
    asyncio.run(run())


def test_failed_decoder_releases_input_only_after_worker_fence():
    class FailingHook(_FakeHook):
        def decode_batch(self, batch):
            raise ValueError('invalid codec input')

    hook = FailingHook('fake', device=torch.device('cpu'), dtype=torch.float32)
    entered, release = threading.Event(), threading.Event()
    def fence():
        entered.set()
        assert release.wait(2)
    hook.device_adapter.synchronize = fence
    engine = StreamingAudioDecoderEngine(hook, max_batch_size=1, max_wait_ms=0)
    try:
        engine.begin_async(_key(), {}).result(3)
        codes = torch.tensor([3.0])
        reference = weakref.ref(codes)
        future = engine.submit(CodecChunk(_key(), 0, codes))
        del codes
        assert entered.wait(2)
        assert not future.done() and reference() is not None
        release.set()
        with pytest.raises(ValueError, match='invalid codec input'):
            future.result(2)
        # Keep the failed Future; neither GC nor another batch releases inputs.
        assert reference() is None
    finally:
        release.set()
        _close_engine(engine)


def test_failed_decoder_fence_preserves_inputs_and_prevents_cleanup():
    from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed
    class FailingHook(_FakeHook):
        def decode_batch(self, batch):
            raise ValueError('invalid codec input')
    hook = FailingHook('fake', device=torch.device('cpu'), dtype=torch.float32)
    def fence():
        raise RuntimeError('device completion unknown')
    hook.device_adapter.synchronize = fence
    engine = StreamingAudioDecoderEngine(hook, max_batch_size=1, max_wait_ms=0)
    state = engine.begin_async(_key(), {}).result(3)
    codes = torch.tensor([3.0])
    reference = weakref.ref(codes)
    future = engine.submit(CodecChunk(_key(), 0, codes))
    del codes
    with pytest.raises(EngineTerminalUnconfirmed):
        future.result(2)
    assert reference() is not None and not state['aborted']
    assert engine.states.snapshot(_key()).pending_count == 1
    with pytest.raises(EngineTerminalUnconfirmed):
        engine.abort_async(_key()).result(3)
    with pytest.raises(EngineTerminalUnconfirmed):
        _close_engine(engine)
    assert reference() is not None and not state['aborted']


def test_role_failed_worker_traceback_does_not_retain_mm_inputs():
    class FailingHook(_FakeHook):
        def decode_batch(self, batch):
            raise ValueError('invalid codec input')
    async def run():
        hook = FailingHook('fake', device=torch.device('cpu'), dtype=torch.float32)
        engine = StreamingAudioDecoderEngine(hook, max_batch_size=1, max_wait_ms=0)
        role = object.__new__(TtsAudioDecoderRole)
        role.engine = engine
        role.decoder_name, role.replica_epoch = 'fake', 'epoch'
        tensor = torch.tensor([[1, 2]])
        reference = weakref.ref(tensor)
        owned = [{'audio_codes': tensor, 'sequence_no': 0, 'generation_id': 'g'}]
        del tensor
        async def materialize(_):
            return owned.pop()
        role.memory_manager = SimpleNamespace(get_real_tensor_async=materialize)
        meta = SimpleNamespace(session_id='s', gc_id='r', meta={})
        try:
            with pytest.raises(ValueError, match='invalid codec input') as recorded:
                await role.decode(meta, {}).__anext__()
            # Keep the full caller exception traceback alive, without GC.
            assert recorded.value.__traceback__ is not None
            assert reference() is None
            assert len(engine.states) == 0
        finally:
            _close_engine(engine)
    asyncio.run(run())


def test_successful_numerical_output_waits_for_stream_fence_before_commit():
    entered, finish = threading.Event(), threading.Event()
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    gate = {"block": False}
    class Backend(type(hook.device_adapter.backend)):
        def synchronize_current_stream(self, device):
            if gate["block"]:
                entered.set()
                assert finish.wait(3)
    hook.device_adapter.backend = Backend()
    engine = StreamingAudioDecoderEngine(hook, max_wait_ms=0)
    state = engine.begin_async(_key(), {}).result(2)
    gate["block"] = True
    codes = torch.tensor([3.0])
    reference = weakref.ref(codes)
    ticket = engine.submit(CodecChunk(_key(), 0, codes))
    del codes
    try:
        assert entered.wait(2)
        snapshot = engine.states.snapshot(_key())
        assert snapshot.leased_sequence_no == 0 and snapshot.next_sequence_no == 0
        assert snapshot.pending_count == 1 and reference() is not None
        assert not ticket.done()
        finish.set()
        assert ticket.result(2).parts[0].pcm.tolist() == [6.0]
        assert engine.states.snapshot(_key()).next_sequence_no == 1
        assert reference() is None
    finally:
        gate["block"] = False
        finish.set()
        _close_engine(engine)


def test_successful_numerics_with_unknown_stream_fence_retains_original_state():
    from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    class Backend(type(hook.device_adapter.backend)):
        fail = False
        def synchronize_current_stream(self, device):
            if self.fail:
                raise RuntimeError("stream completion unavailable")
    backend = Backend()
    hook.device_adapter.backend = backend
    engine = StreamingAudioDecoderEngine(hook, max_wait_ms=0)
    state = engine.begin_async(_key(), {}).result(2)
    backend.fail = True
    codes = torch.tensor([3.0])
    reference = weakref.ref(codes)
    ticket = engine.submit(CodecChunk(_key(), 0, codes))
    del codes
    with pytest.raises(EngineTerminalUnconfirmed):
        ticket.result(2)
    assert reference() is not None and not state["aborted"]
    snapshot = engine.states.snapshot(_key())
    assert snapshot.leased_sequence_no == 0 and snapshot.next_sequence_no == 0
    assert snapshot.pending_count == 1
    with pytest.raises(EngineTerminalUnconfirmed):
        _close_engine(engine)
    assert reference() is not None and not state["aborted"]


def test_role_native_owned_sweep_reset_and_failure_abort_preserve_decoder_error():
    created = []
    aborted = []

    class FailingHook(_FakeHook):
        def create_state(self, context):
            state = super().create_state(context)
            created.append(state)
            return state

        def decode_batch(self, batch):
            raise ValueError("owned decoder business failure")

        def abort(self, state):
            super().abort(state)
            aborted.append(state)

    async def run():
        engine = StreamingAudioDecoderEngine(
            FailingHook("fake", device=torch.device("cpu"), dtype=torch.float32),
            max_batch_size=1, max_wait_ms=0,
        )
        role = object.__new__(TtsAudioDecoderRole)
        role.engine = engine
        role.memory_manager = SimpleNamespace(get_real_tensor_async=_local_real_tensor)
        role.decoder_name, role.replica_epoch = "fake", "epoch"
        meta = SimpleNamespace(session_id="s", gc_id="r", meta={})
        params = {"audio_codes": torch.tensor([[1, 2]]), "sequence_no": 0,
                  "generation_id": "g", "decoder_context": {"reset_stream": True}}
        key = role._stream_key(meta, params)
        original = engine.begin_async(key, {}).result(3)
        try:
            # Sweep and reset must observe their native completions before a
            # new decoder state starts. Failure then awaits its actual abort.
            with pytest.raises(ValueError, match="owned decoder business failure"):
                await role.decode(meta, params).__anext__()
            assert len(created) == 2 and created[0] is original
            assert len(aborted) == 2 and all(a is b for a, b in zip(aborted, created))
            assert all(state["aborted"] for state in created)
            assert len(engine.states) == 0
        finally:
            _close_engine(engine)

    asyncio.run(run())


def test_cancelled_role_unknown_device_fence_retains_original_inputs_and_stream():
    from omni_flow.utils.native_runtime.errors import EngineTerminalUnconfirmed
    entered, release = threading.Event(), threading.Event()
    references = []
    class FailingHook(_FakeHook):
        def collate(self, chunks, states):
            references.extend(weakref.ref(chunk.codes) for chunk in chunks)
            return super().collate(chunks, states)
        def decode_batch(self, batch):
            entered.set()
            assert release.wait(5)
            raise ValueError('decode failed before physical fence')
    def fence():
        raise RuntimeError('device completion remains unknown')
    async def run():
        hook = FailingHook('fake', device=torch.device('cpu'), dtype=torch.float32)
        hook.device_adapter.synchronize = fence
        engine = StreamingAudioDecoderEngine(hook, max_batch_size=1, max_wait_ms=0)
        role = object.__new__(TtsAudioDecoderRole)
        role.engine = engine
        role.memory_manager = SimpleNamespace(get_real_tensor_async=_local_real_tensor)
        role.decoder_name, role.replica_epoch = 'fake', 'epoch'
        meta = SimpleNamespace(session_id='s', gc_id='r', meta={})
        params = dict(audio_codes=torch.tensor([[1, 2]]), sequence_no=0, generation_id='g')
        key = role._stream_key(meta, params)
        task = asyncio.create_task(role.decode(meta, params).__anext__())
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            state = engine.states.get(key)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not task.done() and not state['aborted']
                assert all(reference() is not None for reference in references)
            release.set()
            with pytest.raises(EngineTerminalUnconfirmed):
                await asyncio.wait_for(task, 2)
            assert engine.states.get(key) is state and not state['aborted']
            assert engine.states.snapshot(key).pending_count == 1
            assert references and all(reference() is not None for reference in references)
            with pytest.raises(EngineTerminalUnconfirmed):
                engine.abort_async(key).result(2)
            assert not state['aborted']
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            with pytest.raises(EngineTerminalUnconfirmed):
                _close_engine(engine)
    asyncio.run(run())


def _make_fake_accelerator_hook(*, stream_priority=None, set_attr: bool = False):
    hook = _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32)
    created_streams = []
    bound_streams = []

    class _FakeAcceleratorAdapter:
        is_accelerator = True
        device = torch.device("cpu")

        def activate(self) -> None:
            return None

        def supports_streams(self) -> bool:
            return True

        def create_stream(self, *, priority: int | None = None):
            stream = ("stream", priority)
            created_streams.append(stream)
            return stream

        def set_stream(self, stream) -> None:
            bound_streams.append(stream)

        def synchronize(self) -> None:
            return None

        def synchronize_current_stream(self) -> None:
            return None

    hook.bind_device_adapter(_FakeAcceleratorAdapter())
    if set_attr:
        hook.stream_priority = stream_priority
    return hook, created_streams, bound_streams


def test_stream_priority_defaults_by_graph_mode_and_honors_overrides(monkeypatch):
    monkeypatch.delenv("OMNI_FLOW_DECODER_STREAM_PRIORITY", raising=False)

    eager_hook, eager_created, eager_bound = _make_fake_accelerator_hook()
    eager_engine = StreamingAudioDecoderEngine(
        eager_hook, max_batch_size=1, max_wait_ms=0, enable_graph=False
    )
    try:
        assert eager_engine.stream_priority is None
        assert eager_created == []
        assert eager_bound == []
    finally:
        _close_engine(eager_engine)

    graph_hook, graph_created, graph_bound = _make_fake_accelerator_hook()
    graph_engine = StreamingAudioDecoderEngine(
        graph_hook, max_batch_size=1, max_wait_ms=0, enable_graph=True
    )
    try:
        assert graph_engine.stream_priority == -1
        assert graph_created == [("stream", -1)]
        assert graph_bound == [("stream", -1)]
    finally:
        _close_engine(graph_engine)

    monkeypatch.setenv("OMNI_FLOW_DECODER_STREAM_PRIORITY", "-1")
    explicit_none_hook, none_created, none_bound = _make_fake_accelerator_hook()
    explicit_none_engine = StreamingAudioDecoderEngine(
        explicit_none_hook,
        max_batch_size=1,
        max_wait_ms=0,
        enable_graph=True,
        stream_priority=None,
    )
    try:
        assert explicit_none_engine.stream_priority is None
        assert none_created == []
        assert none_bound == []
    finally:
        _close_engine(explicit_none_engine)

    env_hook, env_created, env_bound = _make_fake_accelerator_hook()
    env_engine = StreamingAudioDecoderEngine(
        env_hook, max_batch_size=1, max_wait_ms=0, enable_graph=False
    )
    try:
        assert env_engine.stream_priority == -1
        assert env_created == [("stream", -1)]
        assert env_bound == [("stream", -1)]
    finally:
        _close_engine(env_engine)

    hook_attr, attr_created, attr_bound = _make_fake_accelerator_hook(
        stream_priority=0, set_attr=True
    )
    attr_engine = StreamingAudioDecoderEngine(
        hook_attr, max_batch_size=1, max_wait_ms=0, enable_graph=False
    )
    try:
        assert attr_engine.stream_priority == 0
        assert attr_created == [("stream", 0)]
        assert attr_bound == [("stream", 0)]
    finally:
        _close_engine(attr_engine)

    monkeypatch.setenv("OMNI_FLOW_DECODER_STREAM_PRIORITY", "")
    empty_env_hook, empty_created, empty_bound = _make_fake_accelerator_hook()
    empty_env_engine = StreamingAudioDecoderEngine(
        empty_env_hook, max_batch_size=1, max_wait_ms=0, enable_graph=True
    )
    try:
        assert empty_env_engine.stream_priority is None
        assert empty_created == []
        assert empty_bound == []
    finally:
        _close_engine(empty_env_engine)

    with pytest.raises(TypeError, match="stream_priority must be an integer or None"):
        StreamingAudioDecoderEngine(
            _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32),
            stream_priority=True,
        )


def test_tts_audio_decoder_role_forwards_stream_priority(monkeypatch):
    from omni_flow.compute_flow.decoder.audio_decoder import omni_role as omni_role_mod

    captured_kwargs = []

    class _DummyEngine:
        def __init__(self, hook, **kwargs):
            captured_kwargs.append(kwargs)

    class _DummyAdapter:
        device = torch.device("cpu")

        def activate(self) -> None:
            return None

    def _fake_role_init(self, name, graph_path, config, **kwargs):
        self.memory_manager = None

    monkeypatch.setattr(omni_role_mod, "create_device_adapter", lambda _dev: _DummyAdapter())
    monkeypatch.setattr(
        omni_role_mod,
        "create_audio_decoder_hook",
        lambda *_args, **_kwargs: _FakeHook("fake", device=torch.device("cpu"), dtype=torch.float32),
    )
    monkeypatch.setattr(omni_role_mod, "StreamingAudioDecoderEngine", _DummyEngine)
    monkeypatch.setattr(omni_role_mod.RoleImpl, "__init__", _fake_role_init)
    monkeypatch.setattr(TtsAudioDecoderRole, "start", lambda self: None)

    base_params = {"hook": "fake", "model_path": "/tmp/fake", "dtype": "float32"}
    TtsAudioDecoderRole("dec", "graph.py", {"backend_params": dict(base_params)})
    TtsAudioDecoderRole(
        "dec", "graph.py", {"backend_params": {**base_params, "stream_priority": None}}
    )
    TtsAudioDecoderRole(
        "dec", "graph.py", {"backend_params": {**base_params, "cuda_stream_priority": 0}}
    )

    assert captured_kwargs[0]["stream_priority"] is omni_role_mod._UNSET_STREAM_PRIORITY
    assert captured_kwargs[1]["stream_priority"] is None
    assert captured_kwargs[2]["stream_priority"] == 0
