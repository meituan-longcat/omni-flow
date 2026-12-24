"""Business callback regression gates on actual loop/FIFO/transport owners.

No Future, ProcessGroup, completion or sender is mocked. Callback bodies and
opaque result codecs are business boundaries. These tests establish coroutine,
notification, all-rank agreement and actual socket acceptance; they establish
no MM/GPU physical fence. Unknown cases retain native owners until the isolated
worker exits and never represent process exit as successful owner drain.
"""
import asyncio
import concurrent.futures
import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import threading
import time
from types import SimpleNamespace

import msgpack
import pytest
import torch.distributed as dist
import zmq

import test_native_client as harness
from omni_flow.utils.native_runtime.scheduler_transport import bind_scheduler_socket


_ISOLATED_UNKNOWN_OWNERS = []


def request(index=0, *, stage=True):
    return SimpleNamespace(method="ordinary_business", parameters={},
        rpc_correlation=index.to_bytes(8, "little"), rpc_stage_local=stage,
        rid=f"business-{index}", http_worker_ipc=None)


def native_identity():
    source_root = os.environ.get("OMNI_FLOW_SOURCE_DIR")
    if source_root:
        expected_source = Path(source_root) / "omni_flow/data_flow/tests/native_python/test_native_business_rpc.py"
        assert Path(__file__).resolve() == expected_source.resolve(), "spawned worker imported a different source snapshot"
    native = harness.native
    assert native is not None
    path = Path(native.__file__).resolve(strict=True)
    expected = os.environ.get("OMNI_FLOW_NATIVE_LIBRARY")
    if expected:
        assert path == Path(expected).resolve(strict=True)
    return dict(native_path=str(path), native_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


class CountedValue:
    def __init__(self, rank, reductions, codec_threads=None):
        self.rank, self.reductions, self.codec_threads = rank, reductions, codec_threads
    def __reduce__(self):
        self.reductions.append(self.rank)
        if self.codec_threads is not None:
            self.codec_threads.append(threading.get_ident())
        return dict, ({"rank": self.rank, "proof": [1, None]},)


class CountedBlob(CountedValue):
    def __init__(self, rank, reductions, codec_threads, size):
        super().__init__(rank, reductions, codec_threads)
        self.size = size
    def __reduce__(self):
        self.reductions.append(self.rank)
        self.codec_threads.append(threading.get_ident())
        return dict, ({"rank": self.rank, "blob": bytes([self.rank + 1]) * self.size},)


class BadCodec:
    def __init__(self, reductions, codec_threads=None):
        self.reductions, self.codec_threads = reductions, codec_threads
    def __reduce__(self):
        self.reductions.append("failed")
        if self.codec_threads is not None:
            self.codec_threads.append(threading.get_ident())
        error = ValueError("actual opaque result codec failed")
        error.add_note("codec original note")
        raise error


class LocalOwner:
    """Test wire peer around actual native owners; no request-state substitute."""
    def __init__(self, path, *, stages=1):
        native_identity()
        native = harness.native
        self.context = zmq.Context()
        self.peer = self.context.socket(zmq.DEALER)
        self.original_socket = self.context.socket(zmq.DEALER)
        self.peer.bind(f"ipc://{path}")
        self.original_socket.connect(f"ipc://{path}")
        self.transport = bind_scheduler_socket(self.original_socket, duplex=True)
        self.loop = native.NativeAsyncLoop()
        self.queue = native.NativeRpcCompletions([0], 0, pipeline_stages=stages)
        self.queue.bind_sender(self.transport.sender_service(), self.loop)

    def drive(self, *, timeout=15):
        deadline = time.monotonic() + timeout
        while self.queue.pending:
            self.queue.deliver_ready_owned()
            assert time.monotonic() < deadline, "original business receipt/delivery deadline"
            if self.queue.pending:
                self.loop.wait_for_progress(timeout_ms=1)

    def response(self, index=0):
        assert self.peer.poll(15000, zmq.POLLIN), "native reply not accepted by original socket"
        frames = self.peer.recv_multipart()
        assert len(frames) == 2 and frames[0] == index.to_bytes(8, "little")
        value = msgpack.unpackb(frames[1], raw=False)
        assert value[:3] == ["RpcReqOutput", f"business-{index}", None]
        return value

    def close(self):
        # A failed assertion cannot be turned into a synthetic ACK here.
        assert self.queue.retained_admission_counts() == (0, 0)
        self.queue.close()
        self.loop.close()
        self.transport.close()
        self.original_socket.close(linger=0)
        self.peer.close(linger=0)
        self.context.term()


@pytest.mark.parametrize("kind", ["none", "value", "nonstage_unpicklable"])
def test_business_values_use_original_loop_and_actual_correlated_sender(tmp_path, kind):
    owner = LocalOwner(tmp_path / "business.sock")
    caller = threading.get_ident()
    reductions, calls, codec_threads = [], [], []
    async def callback():
        await asyncio.sleep(0)
        assert threading.get_ident() != caller
        calls.append(True)
        if kind == "none":
            return None
        if kind == "nonstage_unpicklable":
            return lambda: None  # unused ordinary result must not invoke pickle
        return CountedValue(0, reductions, codec_threads)
    try:
        owner.queue.submit_business(request(stage=kind != "nonstage_unpicklable"), callback())
        owner.drive()
        reply = owner.response()
        assert reply[3:5] == [True, ""]
        if kind == "nonstage_unpicklable":
            assert reply[5] is None
        else:
            assert len(reply[5]) == 1
            assert pickle.loads(reply[5][0]) == (None if kind == "none" else {"rank": 0, "proof": [1, None]})
        assert calls == [True]
        assert reductions == ([0] if kind == "value" else [])
        assert codec_threads == ([caller] if kind == "value" else [])
        assert not owner.peer.poll(0, zmq.POLLIN)
    finally:
        owner.close()


def test_business_original_rows_complete_independently_without_replay(tmp_path):
    owner = LocalOwner(tmp_path / "fifo.sock")
    gate, later_done = threading.Event(), threading.Event()
    calls, reductions = [], []
    async def first():
        calls.append(0)
        while not gate.is_set():
            await asyncio.sleep(.001)
        return CountedValue(0, reductions)
    async def second():
        calls.append(1)
        later_done.set()
        return CountedValue(1, reductions)
    try:
        owner.queue.submit_business(request(0), first())
        owner.queue.submit_business(request(1), second())
        assert later_done.wait(10)
        # The old per-row polling contract permits a later completed row
        # ahead of a delayed row. Native identity/order must not add a global
        # head-of-line wait or replay either callback/result reducer.
        deadline = time.monotonic() + 15
        while not owner.peer.poll(0, zmq.POLLIN):
            owner.queue.deliver_ready_owned()
            assert time.monotonic() < deadline
            owner.loop.wait_for_progress(timeout_ms=1)
        assert pickle.loads(owner.response(1)[5][0])["rank"] == 1
        assert owner.queue.pending
        gate.set()
        owner.drive()
        assert pickle.loads(owner.response(0)[5][0])["rank"] == 0
        assert calls == [0, 1]
        assert sorted(reductions) == [0, 1]
    finally:
        gate.set()
        owner.close()


@pytest.mark.parametrize("same_cleanup", [False, True])
def test_native_receipt_error_graph_keeps_cause_notes_and_cleanup_on_real_sender(tmp_path, same_cleanup):
    native = harness.native
    owner = LocalOwner(tmp_path / "diagnostic.sock")
    original = KeyError("original numerical cause")
    primary = ValueError("primary text NativeRpcUnconfirmed is not a classification")
    primary.__cause__ = original
    primary.add_note("original numerical note")
    cleanup = primary if same_cleanup else ExceptionGroup("all cleanup members",
        [RuntimeError(f"cleanup leaf [{i}]") for i in range(20)])
    receipt = native.submit_endpoint_completion(grants={}, claims={},
        scope=native.NativeEndpointScope(), stream=None, value=None,
        primary=primary, flush_error=cleanup)
    # An empty native endpoint receipt tests diagnostic projection, not MM IO.
    try:
        owner.queue.submit(request(), receipt)
        owner.drive()
        reply = owner.response()
        assert reply[3] is False
        message = reply[4]
        assert all(text in message for text in ("original numerical cause", "primary text", "original numerical note"))
        assert message.index("original numerical cause") < message.index("primary text")
        assert message.count("primary text") == 1
        if not same_cleanup:
            assert all(f"cleanup leaf [{i}]" in message for i in range(20))
        assert primary.__cause__ is original
        assert receipt.cleanup_failures[0] is cleanup
        assert original.__cause__ is None and primary.__context__ is None
    finally:
        owner.close()


def test_business_exception_group_and_context_cycle_remain_finite_on_native_wire(tmp_path):
    owner = LocalOwner(tmp_path / "group.sock")
    primary = ValueError("finite primary")
    context = RuntimeError("finite prior context")
    primary.__context__, context.__context__ = context, primary
    primary.add_note("business note")
    group = ExceptionGroup("business and cleanup", [primary,
        ExceptionGroup("all cleanup", [RuntimeError(f"cleanup leaf [{i}]") for i in range(20)])])
    async def callback():
        raise group
    try:
        owner.queue.submit_business(request(), callback())
        owner.drive()
        reply = owner.response()
        assert reply[3] is False
        assert reply[4].count("finite primary") == 1
        assert reply[4].count("finite prior context") == 1
        assert "business note" in reply[4]
        assert all(f"cleanup leaf [{i}]" in reply[4] for i in range(20))
        assert primary.__context__ is context and context.__context__ is primary
    finally:
        owner.close()


def test_nonstage_business_pipeline_rejects_before_coroutine_acceptance(tmp_path):
    owner = LocalOwner(tmp_path / "pipeline.sock", stages=2)
    calls = []
    async def callback():
        calls.append(True)
    coroutine = callback()
    try:
        with pytest.raises((ValueError, RuntimeError), match="stage|pipeline"):
            owner.queue.submit_business(request(stage=False), coroutine)
        assert coroutine.cr_frame is None
        assert calls == [] and owner.queue.retained_admission_counts() == (0, 0)
        assert not owner.peer.poll(0, zmq.POLLIN)
    finally:
        owner.close()


def _unknown_worker(path, report, mode):
    native = harness.native
    owner = LocalOwner(path)
    calls, reentered, codec_threads = [], [], []
    scheduler_thread = threading.get_ident()
    class ReenteringValue:
        def __reduce__(self):
            codec_threads.append(threading.get_ident())
            with pytest.raises(native.NativeRpcUnconfirmed):
                owner.queue.ready()
            reentered.append(True)
            # The outer codec appears successful but cannot revoke Unknown.
            return dict, ({"outer_codec_returned": True},)
    gate, completed = threading.Event(), threading.Event()
    async def callback():
        calls.append(True)
        if mode == "registration_loss":
            while not gate.is_set():
                await asyncio.sleep(.001)
            completed.set()
            return None
        if mode == "codec_reentry":
            return ReenteringValue()
        if mode.startswith("mixed_settled_"):
            cls = native.NativeCancelled if mode.endswith("cancelled") else native.NativeOperationFailed
            confirmed = cls("physically settled typed branch")
            confirmed.__context__ = native.NativeRpcUnconfirmed("historically handled operation")
            raise BaseExceptionGroup("mixed original completion", [confirmed, asyncio.CancelledError()])
        original = native.NativeQuarantined("actual wrapped physical uncertainty")
        original.add_note("physical uncertainty note")
        wrapper = RuntimeError("business wrapper")
        wrapper.__cause__ = original
        raise ExceptionGroup("wrapped uncertainty and cleanup",
                             [wrapper, RuntimeError("related original cleanup detail")])
    if mode == "native_cleanup_unknown":
        primary = native.NativeRpcUnconfirmed("actual wrapped physical uncertainty")
        primary.add_note("physical uncertainty note")
        receipt = native.submit_endpoint_completion(grants={}, claims={},
            scope=native.NativeEndpointScope(), stream=None, value=None,
            primary=primary, flush_error=RuntimeError("related original cleanup detail"))
        owner.queue.submit(request(), receipt)
    elif mode == "registration_loss":
        original_add = concurrent.futures.Future.add_done_callback
        registration_thread = threading.get_ident()
        def fail_registration(actual, callback):
            # Fail the native submitter's actual registration only; asyncio's
            # owner-loop chaining retains its real Future/coroutine semantics.
            if threading.get_ident() == registration_thread:
                raise RuntimeError("actual callback registration lost after acceptance")
            return original_add(actual, callback)
        concurrent.futures.Future.add_done_callback = fail_registration
        try:
            owner.queue.submit_business(request(), callback())
        finally:
            concurrent.futures.Future.add_done_callback = original_add
            gate.set()
        assert completed.wait(10)
    else:
        owner.queue.submit_business(request(), callback())
    deadline = time.monotonic() + 15
    while True:
        try:
            owner.queue.deliver_ready_owned()
        except native.NativeRpcUnconfirmed as error:
            if mode in ("wrapped_unknown", "native_cleanup_unknown"):
                assert all(text in str(error) for text in ("actual wrapped physical uncertainty",
                    "physical uncertainty note", "related original cleanup detail"))
            break
        assert time.monotonic() < deadline
        owner.loop.wait_for_progress(timeout_ms=1)
    expected = (1, 1)
    for _ in range(2):
        with pytest.raises(native.NativeRpcUnconfirmed):
            owner.queue.deliver_ready_owned()
        assert owner.queue.retained_admission_counts() == expected
        assert not owner.peer.poll(0, zmq.POLLIN)
    with pytest.raises(native.NativeRpcUnconfirmed):
        owner.queue.close()
    if mode == "registration_loss":
        with pytest.raises(RuntimeError, match="undrained"):
            owner.loop.close()
    expected_calls = 0 if mode == "native_cleanup_unknown" else 1
    assert len(calls) == expected_calls
    if mode == "codec_reentry":
        assert reentered == [True] and codec_threads == [scheduler_thread]
    Path(report).write_text(json.dumps(dict(mode=mode, calls=expected_calls, no_ack=True,
        counts=expected, isolated_process_exit_is_not_drain=True, **native_identity())))
    _ISOLATED_UNKNOWN_OWNERS.append(owner)
    # Do not close/dispose the Unknown original queue, progress or socket.


@pytest.mark.parametrize("mode", ["wrapped_unknown", "native_cleanup_unknown", "registration_loss", "codec_reentry", "mixed_settled_cancelled", "mixed_settled_failed"])
def test_business_unknown_retains_original_receipt_and_never_replays_or_acks(tmp_path, mode):
    ctx = multiprocessing.get_context("spawn")
    report = tmp_path / "result.json"
    child = ctx.Process(target=_unknown_worker, args=(str(tmp_path / "unknown.sock"), str(report), mode))
    child.start()
    try:
        child.join(40)
        assert child.exitcode == 0, (mode, child.pid, child.exitcode)
        result = json.loads(report.read_text())
        assert result["calls"] == int(mode != "native_cleanup_unknown") and result["no_ack"]
        assert result["counts"] == [1, 1]
    finally:
        if child.is_alive():
            child.kill()
        child.join(5)
        assert not child.is_alive()


def test_business_requires_original_bound_progress_before_coroutine_acceptance():
    native = harness.native
    native_identity()
    loop = native.NativeAsyncLoop()
    queue = native.NativeRpcCompletions([0], 0)
    calls = []
    async def callback():
        calls.append(True)
    coroutine = callback()
    try:
        with pytest.raises(native.NativeRpcUnconfirmed, match="progress owner"):
            queue.submit_business(request(), coroutine)
        assert coroutine.cr_frame is None
        assert calls == [] and queue.retained_admission_counts() == (0, 0)
    finally:
        queue.close()
        loop.close()


def test_business_bad_arguments_reply_on_original_owner_without_entering_body(tmp_path):
    owner = LocalOwner(tmp_path / "arguments.sock")
    calls = []
    async def actual(required):
        calls.append(required)
    async def invocation():
        return await actual(**{})
    try:
        owner.queue.submit_business(request(), invocation())
        owner.drive()
        reply = owner.response()
        assert reply[3] is False and "TypeError" in reply[4] and "required" in reply[4]
        assert calls == []
    finally:
        owner.close()


def test_local_business_reply_waits_for_its_original_callback(tmp_path):
    owner = LocalOwner(tmp_path / "local.sock")
    gate, started = threading.Event(), threading.Event()
    async def callback():
        started.set()
        while not gate.is_set():
            await asyncio.sleep(.001)
    try:
        owner.queue.submit_business(request(stage=False), callback())
        assert started.wait(10)
        owner.queue.deliver_ready_owned()
        assert owner.queue.pending and not owner.peer.poll(0, zmq.POLLIN)
        gate.set()
        owner.drive()
        assert owner.response()[3:6] == [True, "", None]
    finally:
        gate.set()
        owner.close()


def test_native_business_diagnostic_failure_falls_back_without_hiding_completion(tmp_path):
    owner = LocalOwner(tmp_path / "bad-string.sock")
    class BrokenString(ValueError):
        def __str__(self):
            raise RuntimeError("actual error string formatter unavailable")
    async def callback():
        raise ExceptionGroup("business diagnostics", [BrokenString("primary args retained"),
                                                    RuntimeError("cleanup still reportable")])
    try:
        owner.queue.submit_business(request(), callback())
        owner.drive()
        reply = owner.response()
        assert reply[3] is False
        assert "BrokenString" in reply[4] and "cleanup still reportable" in reply[4]
        assert "diagnostic formatting failed: RuntimeError" in reply[4]
    finally:
        owner.close()


def _tp_business_worker(rank, rendezvous, endpoint, directory, release, received, mode):
    native = harness.native
    identity = native_identity()
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank,
        world_size=2, timeout=datetime.timedelta(seconds=40))
    assert hasattr(native, "NativeCollectiveGroup"), "gate requires actual native PG capability"
    service = native.NativeCollectiveGroup(dist.group.WORLD, [0, 1], rank).export_service()
    loop = native.NativeAsyncLoop()
    queue = native.NativeRpcCompletions([0, 1], rank, service)
    context = original_socket = transport = None
    if rank == 0:
        context = zmq.Context()
        original_socket = context.socket(zmq.DEALER)
        original_socket.connect(endpoint)
        transport = bind_scheduler_socket(original_socket, duplex=True)
    queue.bind_sender(transport.sender_service() if rank == 0 else None, loop)
    calls, reductions, codec_threads = [], [], []
    scheduler_thread = threading.get_ident()
    started = threading.Event()
    class ReentrantValue:
        def __reduce__(self):
            reductions.append(rank)
            codec_threads.append(threading.get_ident())
            # Swallowing a nested observer error must not turn the outer
            # collective into success or start a second rank-local round.
            with pytest.raises(native.NativeRpcUnconfirmed, match="reenter"):
                queue.deliver_ready_owned()
            return (dict, ([("rank", rank)],))
    async def callback():
        calls.append(rank)
        started.set()
        if rank == 1:
            while not release.is_set():
                await asyncio.sleep(.001)
        if rank == 0 and mode == "mixed_none":
            return None
        if rank == 0 and mode == "codec_reentry_tp":
            return ReentrantValue()
        if rank == 0 and mode == "peer_failure":
            raise ValueError("peer callback physically completed with failure")
        if rank == 0 and mode == "wrapped_unknown":
            primary = RuntimeError("wrapper retains original typed uncertainty")
            primary.__cause__ = native.NativeQuarantined("actual peer uncertainty")
            primary.add_note("peer original note")
            raise ExceptionGroup("original outcome group", [primary, RuntimeError("peer cleanup detail")])
        if mode == "chunk_boundary":
            # Actual shared service frame limit; rank 0 crosses exactly the
            # production two-member per-frame budget, rank 1 has a short tail.
            chunk = (native.DEFAULT_MAX_FRAME_BYTES - 6) // 2 - 32
            return CountedBlob(rank, reductions, codec_threads, chunk + 1024 if rank == 0 else 17)
        return BadCodec(reductions, codec_threads) if rank == 0 and mode == "codec_failure" else CountedValue(rank, reductions, codec_threads)
    if rank == 0 and mode == "partial_registration_loss":
        original_add = concurrent.futures.Future.add_done_callback
        registration_thread = threading.get_ident()
        def fail_registration(actual, callback):
            if threading.get_ident() == registration_thread:
                raise RuntimeError("actual one-rank callback registration failed after acceptance")
            return original_add(actual, callback)
        concurrent.futures.Future.add_done_callback = fail_registration
        try:
            queue.submit_business(request(), callback())
        finally:
            concurrent.futures.Future.add_done_callback = original_add
    else:
        queue.submit_business(request(), callback())
    assert started.wait(10)
    # Rank 1 is an actually unfinished coroutine. Even a ready error/Unknown
    # peer must execute this same original all-rank checkpoint and retain it.
    queue.deliver_ready_owned()
    assert queue.pending and queue.retained_admission_counts() == (1, 1)
    Path(directory, f"first-{rank}.json").write_text(json.dumps(dict(rank=rank, pending=True)))
    deadline = time.monotonic() + 30
    unknown = None
    while queue.pending:
        try:
            queue.deliver_ready_owned()
        except native.NativeRpcUnconfirmed as error:
            unknown = str(error)
            break
        assert time.monotonic() < deadline, "original TP business checkpoint deadline"
        loop.wait_for_progress(timeout_ms=1)
    if mode in ("wrapped_unknown", "partial_registration_loss", "codec_reentry_tp"):
        assert unknown is not None
        if mode == "wrapped_unknown":
            assert all(text in unknown for text in ("actual peer uncertainty", "peer original note", "peer cleanup detail"))
        elif mode == "partial_registration_loss":
            assert "registration failed after acceptance" in unknown
        else:
            assert "reenter" in unknown
        for _ in range(2):
            with pytest.raises(native.NativeRpcUnconfirmed):
                queue.deliver_ready_owned()
        with pytest.raises(native.NativeRpcUnconfirmed):
            queue.close()
        assert queue.retained_admission_counts() == (1, 1)
        _ISOLATED_UNKNOWN_OWNERS.append((queue, loop, transport, original_socket, context, service))
    else:
        assert unknown is None and not queue.pending
        # Native acceptance is not the remote peer's recv. Do not discard a
        # large accepted frame by closing the test-owned socket with linger=0.
        assert received.wait(10), "test peer did not consume accepted RPC response"
        queue.close()
        loop.close()
        if transport is not None:
            transport.close()
            original_socket.close(linger=0)
            context.term()
    assert calls == [rank]
    assert all(thread == scheduler_thread for thread in codec_threads)
    if mode in ("values", "chunk_boundary", "codec_reentry_tp"):
        assert reductions == [rank]
    elif mode == "mixed_none":
        assert reductions == ([] if rank == 0 else [rank])
    elif mode == "codec_failure":
        assert reductions == (["failed"] if rank == 0 else [rank])
    elif rank == 1:
        assert reductions == [rank]
    Path(directory, f"final-{rank}.json").write_text(json.dumps(dict(rank=rank, mode=mode,
        calls=calls, reductions=reductions, unknown=unknown,
        retained=mode in ("wrapped_unknown", "partial_registration_loss", "codec_reentry_tp"), **identity)))
    dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["values", "mixed_none", "chunk_boundary", "peer_failure", "codec_failure", "wrapped_unknown", "partial_registration_loss", "codec_reentry_tp"])
def test_business_original_tp2_waits_for_all_peer_outcomes_and_sends_only_confirmed_wire(tmp_path, mode):
    native_identity()
    context = zmq.Context()
    peer = context.socket(zmq.DEALER)
    endpoint = f"ipc://{tmp_path}/business-tp.sock"
    peer.bind(endpoint)
    ctx = multiprocessing.get_context("spawn")
    release = ctx.Event()
    received = ctx.Event()
    workers = [ctx.Process(target=_tp_business_worker, args=(rank, str(tmp_path / "original-group"),
        endpoint, str(tmp_path), release, received, mode)) for rank in range(2)]
    frames = []
    for child in workers:
        child.start()
    try:
        deadline = time.monotonic() + 90
        while not all((tmp_path / f"first-{rank}.json").exists() for rank in range(2)):
            assert all(child.exitcode is None for child in workers), [(child.pid, child.exitcode) for child in workers]
            assert time.monotonic() < deadline
            assert not peer.poll(0, zmq.POLLIN), "a peer replied before the actual delayed callback completed"
            time.sleep(.005)
        assert not peer.poll(0, zmq.POLLIN)
        release.set()
        while any(child.is_alive() for child in workers):
            if peer.poll(5, zmq.POLLIN):
                frames.append(peer.recv_multipart())
                received.set()
            assert time.monotonic() < deadline
        for child in workers:
            child.join(5)
            assert child.exitcode == 0, (mode, child.pid, child.exitcode)
        while peer.poll(20, zmq.POLLIN):
            frames.append(peer.recv_multipart())
        records = [json.loads((tmp_path / f"final-{rank}.json").read_text()) for rank in range(2)]
        assert [record["calls"] for record in records] == [[0], [1]]
        if mode in ("wrapped_unknown", "partial_registration_loss", "codec_reentry_tp"):
            assert frames == [] and all(record["retained"] for record in records)
        else:
            assert len(frames) == 1 and frames[0][0] == bytes(8)
            reply = msgpack.unpackb(frames[0][1], raw=False)
            assert reply[:3] == ["RpcReqOutput", "business-0", None]
            if mode in ("values", "mixed_none", "chunk_boundary"):
                assert reply[3:5] == [True, ""]
                decoded = [pickle.loads(value) for value in reply[5]]
                if mode == "values":
                    assert decoded == [{"rank": rank, "proof": [1, None]} for rank in range(2)]
                elif mode == "mixed_none":
                    assert decoded == [None, {"rank": 1, "proof": [1, None]}]
                else:
                    chunk = (harness.native.DEFAULT_MAX_FRAME_BYTES - 6) // 2 - 32
                    assert len(reply[5][0]) > chunk
                    assert decoded == [{"rank": rank, "blob": bytes([rank + 1]) * size}
                                       for rank, size in enumerate((chunk + 1024, 17))]
            else:
                assert reply[3] is False and reply[5] is None
                assert ("peer callback physically completed with failure" if mode == "peer_failure"
                        else "actual opaque result codec failed") in reply[4]
                if mode == "codec_failure":
                    assert "codec original note" in reply[4]
    finally:
        release.set()
        for child in workers:
            if child.is_alive():
                child.kill()
            child.join(5)
            assert not child.is_alive()
        peer.close(linger=0)
        context.term()


@pytest.mark.parametrize("kind", ["cancelled", "failed"])
def test_settled_native_failure_keeps_historical_unknown_context_without_reclassification(tmp_path, kind):
    native = harness.native
    for grouped in (False, True):
        owner = LocalOwner(tmp_path / ("settled-group.sock" if grouped else "settled.sock"))
        cls = native.NativeCancelled if kind == "cancelled" else native.NativeOperationFailed
        confirmed = cls("physically settled")
        historical = native.NativeRpcUnconfirmed("previously handled operation")
        confirmed.__context__ = historical
        async def callback():
            raise ExceptionGroup("settled", [confirmed]) if grouped else confirmed
        try:
            owner.queue.submit_business(request(), callback())
            owner.drive()
            reply = owner.response()
            assert reply[3] is False and "physically settled" in reply[4]
            assert confirmed.__context__ is historical
            assert owner.queue.retained_admission_counts() == (0, 0)
        finally:
            owner.close()


def test_original_session_endpoints_keep_explicit_stage_scope_at_startup():
    from sglang.srt.integration.rpc import RpcExecutionScope
    scope = RpcExecutionScope.STAGE_LOCAL
    with harness.fixture() as (client, _):
        endpoints = harness.native.bind_session_management(client, 0, scope)
        assert len(endpoints) == 3
        for endpoint in endpoints:
            assert endpoint._sglang_rpc_scope is scope
            assert endpoint._sglang_rpc_node_local is True
            assert endpoint._sglang_native_completion_version == 1


def test_standalone_native_rpc_projection_drains_original_owners_and_closes(tmp_path):
    owner = LocalOwner(tmp_path / "standalone-native.sock")
    native = harness.native
    embedding = native.NativeEmbeddingControl(progress=owner.loop)
    embedding.bind_collective(owner.queue)
    output_peer = owner.context.socket(zmq.PULL)
    output_socket = owner.context.socket(zmq.PUSH)
    output_peer.bind(f"ipc://{tmp_path}/standalone-output.sock")
    output_socket.connect(f"ipc://{tmp_path}/standalone-output.sock")
    output_transport = bind_scheduler_socket(output_socket, duplex=False)
    embedding.bind_sender(output_transport.sender_service())
    def numerical(_):
        raise AssertionError("no embedding was submitted")
    rpc = SimpleNamespace(loop=owner.loop, completions=owner.queue,
                          embedding=embedding, _embedding_numerics=numerical)
    scheduler = SimpleNamespace(ipc_channels=SimpleNamespace(
        recv_from_rpc=owner.transport,
        send_to_tokenizer=SimpleNamespace(socket=output_transport),
        send_to_detokenizer=SimpleNamespace(socket=None)))
    projection = native.NativeSchedulerRpc(rpc, scheduler)
    gate = threading.Event()
    calls = []
    async def callback():
        while not gate.is_set():
            await asyncio.sleep(0.001)
        calls.append(True)
        return 17
    try:
        owner.queue.submit_business(request(), callback())
        assert projection
        with pytest.raises(RuntimeError, match="drain before scheduler close"):
            projection.close()
        # Replacing Python glue cannot change the captured original owners.
        rpc.completions = rpc.embedding = None
        gate.set()
        deadline = time.monotonic() + 15
        while projection:
            projection.poll()
            assert time.monotonic() < deadline
            owner.loop.wait_for_progress(timeout_ms=1)
        assert pickle.loads(owner.response()[5][0]) == 17
        assert calls == [True]
        projection.close()
        projection.close()
        assert not projection
    finally:
        gate.set()
        output_transport.close()
        output_socket.close(linger=0)
        output_peer.close(linger=0)
        owner.close()
