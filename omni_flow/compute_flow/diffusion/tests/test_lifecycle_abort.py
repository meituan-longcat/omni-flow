from __future__ import annotations

from threading import Event, Thread

import pytest

from ..events import (
    ErrorCode,
    EventContractError,
    LifecycleEvent,
    StructuredError,
    TerminalEvent,
    TerminalKind,
)
from ..program.interpreter import (
    OperationContext,
    OperationHandlerRegistry,
    OperationResult,
)
from ..runtime.abort import (
    AbortContractError,
    AbortReason,
    RequestAbortRegistry,
    RequestAbortToken,
)
from ..runtime.cursor import CursorStatus
from ..runtime.engine import DiffusionLifecycleEngine, RuntimeEngineError
from ..runtime.lifecycle import (
    CleanupOutcome,
    CommitResolution,
    CompletionUnknownError,
    LifecycleInvariantError,
    RequestLifecycle,
    RequestPhase,
    ResourceKind,
    ResourceStatus,
)
from .test_program_ir_compiler import _compiler, _linear_program
from .test_reference_interpreter import _generation, _result, _state


def _handlers(*, fail_prepare: bool = False) -> OperationHandlerRegistry:
    def prepare(context: OperationContext) -> OperationResult:
        if fail_prepare:
            raise RuntimeError("prepare failed")
        return _result(context, (context.input("condition").value,))

    def denoise(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("latent.loop").value + 1,))

    def decode(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("latent.final").value,))

    return OperationHandlerRegistry(
        {
            ("model.test.prepare", "1"): prepare,
            ("model.test.denoise", "1"): denoise,
            ("model.test.decode", "1"): decode,
        }
    )


def _submit(
    engine: DiffusionLifecycleEngine,
    request_name: str,
    *,
    deadline_ns: int | None = None,
    fail_prepare: bool = False,
    releaser=None,
):
    program = _linear_program()
    state = _state(
        program,
        {"condition": 1},
        request_name=request_name,
        parameters={"request": {"num_steps": 2}},
    )
    return engine.submit(
        bound_program=_compiler().compile(program),
        handlers=_handlers(fail_prepare=fail_prepare),
        state=state,
        deadline_ns=deadline_ns,
        releaser=releaser,
    )


def test_numerical_failure_after_concurrent_cancel_keeps_original_failure():
    entered, release = Event(), Event()

    def fail_after_cancel(_context):
        entered.set()
        assert release.wait(timeout=5)
        raise RuntimeError("numerics failed after cancel")

    handlers = dict(_handlers()._handlers)
    handlers[("model.test.prepare", "1")] = fail_after_cancel
    program = _linear_program()
    engine = DiffusionLifecycleEngine(clock=lambda: 10)
    managed = engine.submit(
        bound_program=_compiler().compile(program),
        handlers=OperationHandlerRegistry(handlers),
        state=_state(program, {"condition": 1}, request_name="cancel-then-fail",
                     parameters={"request": {"num_steps": 2}}),
    )
    results, failures = [], []

    def execute():
        try:
            results.append(engine.run_quantum(managed.request_generation, observed_ns=10))
        except BaseException as error:
            failures.append(error)

    worker = Thread(target=execute)
    worker.start()
    try:
        assert entered.wait(timeout=5)
        assert engine.abort(managed.request_generation, observed_ns=11) is None
        assert managed.lifecycle.mailbox.event is None
    finally:
        release.set()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert not failures
    assert len(results) == 1 and results[0].kind is TerminalKind.FAILED
    assert results[0].error.code is ErrorCode.HANDLER_ERROR
    assert "numerics failed after cancel" in results[0].error.message


def test_lifecycle_transition_and_commit_revision_are_fail_closed() -> None:
    lifecycle = RequestLifecycle(_generation("lifecycle"))
    with pytest.raises(LifecycleInvariantError, match="invalid lifecycle"):
        lifecycle.advance(RequestPhase.RUNNING, observed_ns=1)
    lifecycle.advance(RequestPhase.PREPARING, observed_ns=2)
    lifecycle.advance(RequestPhase.ADMITTING, observed_ns=3)
    lifecycle.advance(RequestPhase.READY, observed_ns=4)
    lifecycle.advance(RequestPhase.RUNNING, observed_ns=5)
    lifecycle.advance(RequestPhase.FINALIZING_CHUNK, observed_ns=6)
    with pytest.raises(LifecycleInvariantError, match="lost lifecycle CAS"):
        lifecycle.begin_commit(
            1,
            "intent",
            observed_ns=7,
            expected_revision=lifecycle.revision - 1,
        )
    attempt = lifecycle.begin_commit(
        1,
        "intent",
        observed_ns=8,
        expected_revision=lifecycle.revision,
    )
    with pytest.raises(LifecycleInvariantError, match="attempt CAS"):
        lifecycle.resolve_commit("wrong-token", CommitResolution.SUCCESS, observed_ns=9)
    lifecycle.resolve_commit(attempt.token, CommitResolution.SUCCESS, observed_ns=10)
    assert lifecycle.phase is RequestPhase.CHUNK_COMMITTED
    assert lifecycle.committed_generation == 1

    with pytest.raises(LifecycleInvariantError, match="timestamp"):
        lifecycle.advance(RequestPhase.DECODING, observed_ns=9)
    assert lifecycle.phase is RequestPhase.CHUNK_COMMITTED


def test_abort_token_waits_for_unsafe_section_and_collective_convergence() -> None:
    token = RequestAbortToken(_generation("collective"), deadline_ns=100)
    token.enter_unsafe_section("kernel")
    token.begin_collective("tp:all_reduce", (0, 1))
    assert token.request_abort(AbortReason.CLIENT, observed_ns=10, detail="cancel")
    assert not token.request_abort(AbortReason.SHUTDOWN, observed_ns=11)
    assert not token.can_cleanup
    token.acknowledge_collective("tp:all_reduce", 0)
    token.leave_unsafe_section("kernel")
    assert not token.can_cleanup
    assert token.acknowledge_collective("tp:all_reduce", 1)
    assert token.can_cleanup
    token.end_collective("tp:all_reduce")
    assert token.can_cleanup
    with pytest.raises(AbortContractError, match="non-negative"):
        token.begin_collective("bad", (-1,))


def test_deadline_abort_from_queue_publishes_one_terminal() -> None:
    engine = DiffusionLifecycleEngine(clock=lambda: 100)
    managed = _submit(engine, "deadline", deadline_ns=50)
    event = engine.run_quantum(managed.request_generation)
    assert event is not None
    assert event.kind is TerminalKind.ABORTED
    assert managed.lifecycle.phase is RequestPhase.ABORTED
    assert managed.lifecycle.abort_token.request.reason is AbortReason.DEADLINE
    assert engine.run_quantum(managed.request_generation) is event
    with pytest.raises(EventContractError, match="already contains"):
        managed.lifecycle.mailbox.publish(event)


def test_step_abort_cleans_only_target_request_and_peer_finishes() -> None:
    engine = DiffusionLifecycleEngine(clock=lambda: 10)
    target = _submit(engine, "target")
    peer = _submit(engine, "peer")
    assert engine.run_quantum(target.request_generation, max_operations=3) is None
    assert target.cursor.status is CursorStatus.SUSPENDED
    target.lifecycle.resources.acquire("target.tmp", ResourceKind.TMP_REF)

    aborted = engine.abort(target.request_generation, observed_ns=11)
    assert aborted is not None and aborted.kind is TerminalKind.ABORTED
    assert "target.tmp" in aborted.cleanup_released
    finished = engine.run_quantum(peer.request_generation, observed_ns=12)
    assert finished is not None and finished.kind is TerminalKind.FINISHED
    assert peer.state.artifact("video").value == 3
    assert target.state.artifacts.get("video") is None


def test_abort_during_commit_waits_then_retains_committed_generation() -> None:
    engine = DiffusionLifecycleEngine(clock=lambda: 20)
    managed = _submit(engine, "commit-race")
    engine.prepare(managed.request_generation, observed_ns=20)
    managed.lifecycle.advance(RequestPhase.RUNNING, observed_ns=21)
    managed.lifecycle.resources.acquire("chunk.scratch", ResourceKind.SCRATCH_PAGE)
    attempt = engine.begin_chunk_commit(
        managed.request_generation,
        generation=1,
        intent_digest="chunk-1",
        observed_ns=22,
    )
    assert engine.abort(managed.request_generation, observed_ns=23) is None
    assert managed.lifecycle.phase is RequestPhase.COMMITTING
    terminal = engine.resolve_chunk_commit(
        managed.request_generation,
        token=attempt.token,
        resolution=CommitResolution.SUCCESS,
        observed_ns=24,
    )
    assert terminal is not None and terminal.kind is TerminalKind.ABORTED
    assert managed.lifecycle.committed_generation == 1
    assert "chunk.scratch" in terminal.cleanup_released


def test_failure_during_commit_is_preserved_after_commit_resolution() -> None:
    lifecycle = RequestLifecycle(_generation("commit-failure"))
    lifecycle.advance(RequestPhase.PREPARING, observed_ns=20)
    lifecycle.advance(RequestPhase.ADMITTING, observed_ns=21)
    lifecycle.advance(RequestPhase.READY, observed_ns=22)
    lifecycle.advance(RequestPhase.RUNNING, observed_ns=23)
    lifecycle.advance(RequestPhase.FINALIZING_CHUNK, observed_ns=24)
    attempt = lifecycle.begin_commit(
        1,
        "commit-before-worker-failure",
        observed_ns=25,
        expected_revision=lifecycle.revision,
    )
    lifecycle.fail(
        StructuredError(ErrorCode.INTERNAL, "worker failed during commit"),
        observed_ns=26,
    )
    assert lifecycle.phase is RequestPhase.COMMITTING

    lifecycle.resolve_commit(
        attempt.token,
        CommitResolution.SUCCESS,
        observed_ns=27,
    )
    assert lifecycle.phase is RequestPhase.FAILING
    terminal = lifecycle.cleanup_and_finish(observed_ns=28)
    assert terminal.kind is TerminalKind.FAILED
    assert terminal.error is not None
    assert terminal.error.code is ErrorCode.INTERNAL
    assert lifecycle.committed_generation == 1


def test_completion_unknown_quarantines_resources_before_failed_terminal() -> None:
    engine = DiffusionLifecycleEngine(clock=lambda: 30)
    managed = _submit(engine, "unknown")
    engine.prepare(managed.request_generation, observed_ns=30)
    managed.lifecycle.advance(RequestPhase.RUNNING, observed_ns=31)
    managed.lifecycle.resources.acquire("page.intent", ResourceKind.SCRATCH_PAGE)
    attempt = engine.begin_chunk_commit(
        managed.request_generation,
        generation=1,
        intent_digest="unknown-commit",
        observed_ns=32,
    )
    terminal = engine.resolve_chunk_commit(
        managed.request_generation,
        token=attempt.token,
        resolution=CommitResolution.COMPLETION_UNKNOWN,
        observed_ns=33,
    )
    assert terminal is not None and terminal.kind is TerminalKind.FAILED
    assert terminal.error is not None
    assert terminal.error.code is ErrorCode.COMPLETION_UNKNOWN
    assert set(terminal.cleanup_quarantined) == {
        f"admission:{managed.request_generation.digest}",
        "page.intent",
    }
    assert all(
        record.status is ResourceStatus.QUARANTINED
        for record in managed.lifecycle.resources.records
    )


def test_blocked_output_does_not_block_terminal_and_transferred_handle_survives() -> (
    None
):
    engine = DiffusionLifecycleEngine(clock=lambda: 40)
    managed = _submit(engine, "output")
    engine.prepare(managed.request_generation, observed_ns=40)
    managed.lifecycle.advance(RequestPhase.RUNNING, observed_ns=41)
    managed.lifecycle.advance(RequestPhase.DECODING, observed_ns=42)
    managed.lifecycle.advance(RequestPhase.MATERIALIZING, observed_ns=43)
    managed.lifecycle.resources.acquire("output.pending", ResourceKind.PRODUCER_OUTPUT)
    managed.lifecycle.resources.acquire("output.sent", ResourceKind.PRODUCER_OUTPUT)
    managed.lifecycle.resources.transfer_output("output.sent")

    terminal = engine.disconnected(managed.request_generation, observed_ns=44)
    assert terminal is not None and terminal.kind is TerminalKind.ABORTED
    assert "output.pending" in terminal.cleanup_released
    assert terminal.transferred_outputs == ("output.sent",)
    assert managed.lifecycle.mailbox.event is terminal


@pytest.mark.parametrize(
    ("failure", "expected_kind", "expected_code"),
    [
        (CompletionUnknownError("unknown"), TerminalKind.ABORTED, None),
        (
            RuntimeError("release failed"),
            TerminalKind.FAILED,
            ErrorCode.RESOURCE_CLEANUP_FAILED,
        ),
    ],
)
def test_cleanup_unknown_is_quarantined_and_known_failure_is_structured(
    failure: Exception,
    expected_kind: TerminalKind,
    expected_code: ErrorCode | None,
) -> None:
    def releaser(record):
        if record.resource_id == "resource":
            raise failure
        return CleanupOutcome.RELEASED

    engine = DiffusionLifecycleEngine(clock=lambda: 50)
    managed = _submit(engine, f"cleanup-{expected_kind.value}", releaser=releaser)
    managed.lifecycle.resources.acquire("resource", ResourceKind.CACHE_LEASE)
    terminal = engine.abort(managed.request_generation, observed_ns=51)
    assert terminal is not None and terminal.kind is expected_kind
    assert "resource" in terminal.cleanup_quarantined
    if expected_code is None:
        assert terminal.error is None
    else:
        assert terminal.error is not None and terminal.error.code is expected_code


def test_handler_error_is_structured_and_does_not_poison_peer() -> None:
    engine = DiffusionLifecycleEngine(clock=lambda: 60)
    broken = _submit(engine, "broken", fail_prepare=True)
    peer = _submit(engine, "healthy")
    failed = engine.run_quantum(broken.request_generation, observed_ns=61)
    assert failed is not None and failed.kind is TerminalKind.FAILED
    assert failed.error is not None and failed.error.code is ErrorCode.HANDLER_ERROR
    assert (
        engine.run_quantum(peer.request_generation, observed_ns=62).kind
        is TerminalKind.FINISHED
    )


def test_concurrent_abort_waits_until_leaf_operation_safe_point() -> None:
    entered = Event()
    release = Event()

    def prepare(context: OperationContext) -> OperationResult:
        entered.set()
        assert release.wait(timeout=5)
        return _result(context, (context.input("condition").value,))

    def denoise(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("latent.loop").value + 1,))

    def decode(context: OperationContext) -> OperationResult:
        return _result(context, (context.input("latent.final").value,))

    handlers = OperationHandlerRegistry(
        {
            ("model.test.prepare", "1"): prepare,
            ("model.test.denoise", "1"): denoise,
            ("model.test.decode", "1"): decode,
        }
    )
    program = _linear_program()
    state = _state(
        program,
        {"condition": 1},
        request_name="concurrent-abort",
        parameters={"request": {"num_steps": 2}},
    )
    engine = DiffusionLifecycleEngine(clock=lambda: 65)
    managed = engine.submit(
        bound_program=_compiler().compile(program),
        handlers=handlers,
        state=state,
    )
    results: list[TerminalEvent | None] = []
    worker = Thread(
        target=lambda: results.append(
            engine.run_quantum(managed.request_generation, observed_ns=66)
        )
    )
    worker.start()
    assert entered.wait(timeout=5)

    assert engine.abort(managed.request_generation, observed_ns=67) is None
    assert managed.lifecycle.mailbox.event is None
    release.set()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert len(results) == 1
    terminal = results[0]
    assert terminal is not None and terminal.kind is TerminalKind.ABORTED
    assert terminal.observed_ns >= 67
    assert managed.lifecycle.mailbox.event is terminal


def test_iterator_close_shutdown_and_remove_are_request_scoped() -> None:
    engine = DiffusionLifecycleEngine(clock=lambda: 70)
    first = _submit(engine, "iterator")
    second = _submit(engine, "shutdown")
    first_terminal = engine.iterator_closed(first.request_generation, observed_ns=71)
    assert first_terminal is not None and first_terminal.kind is TerminalKind.ABORTED
    shutdown_terminals = engine.shutdown(observed_ns=72)
    assert [item.request_generation for item in shutdown_terminals] == [
        second.request_generation
    ]
    with pytest.raises(RuntimeEngineError, match="draining"):
        _submit(engine, "rejected")
    assert engine.remove(first.request_generation) is first_terminal
    with pytest.raises(RuntimeEngineError, match="not registered"):
        engine.request(first.request_generation)


def test_shutdown_drain_reports_inflight_commit_until_resolved() -> None:
    engine = DiffusionLifecycleEngine(clock=lambda: 75)
    managed = _submit(engine, "drain-commit")
    engine.prepare(managed.request_generation, observed_ns=75)
    managed.lifecycle.advance(RequestPhase.RUNNING, observed_ns=76)
    attempt = engine.begin_chunk_commit(
        managed.request_generation,
        generation=1,
        intent_digest="draining-chunk",
        observed_ns=77,
    )

    assert engine.shutdown(observed_ns=78) == ()
    waiting = engine.drain(observed_ns=79)
    assert not waiting.drained
    assert waiting.pending_requests == (managed.request_generation,)

    terminal = engine.resolve_chunk_commit(
        managed.request_generation,
        token=attempt.token,
        resolution=CommitResolution.ROLLED_BACK,
        observed_ns=80,
    )
    assert terminal is not None and terminal.kind is TerminalKind.ABORTED
    drained = engine.drain(observed_ns=81)
    assert drained.drained
    assert drained.terminal_events == (terminal,)


def test_event_round_trip_detects_tampering() -> None:
    lifecycle = RequestLifecycle(_generation("events"))
    lifecycle.request_abort(AbortReason.CLIENT, observed_ns=80)
    terminal = lifecycle.cleanup_and_finish(observed_ns=81)
    restored = TerminalEvent.from_dict(terminal.to_dict())
    assert restored == terminal
    lifecycle_event = lifecycle.events[0]
    assert LifecycleEvent.from_dict(lifecycle_event.to_dict()) == lifecycle_event
    tampered = terminal.to_dict()
    tampered["final_phase"] = "failed"
    with pytest.raises(EventContractError, match="final_phase|event_id"):
        TerminalEvent.from_dict(tampered)


def test_lifecycle_failure_wins_over_late_abort() -> None:
    lifecycle = RequestLifecycle(_generation("failure-wins"))
    lifecycle.advance(RequestPhase.PREPARING, observed_ns=90)
    lifecycle.fail(StructuredError(ErrorCode.INTERNAL, "failure"), observed_ns=91)
    lifecycle.request_abort(AbortReason.CLIENT, observed_ns=92)
    terminal = lifecycle.cleanup_and_finish(observed_ns=93)
    assert terminal.kind is TerminalKind.FAILED
    assert terminal.error is not None and terminal.error.code is ErrorCode.INTERNAL


def test_component_abort_registry_rejects_duplicate_and_preserves_token_owner() -> None:
    registry = RequestAbortRegistry()
    key = _generation("component-registry").request_key
    token = registry.begin(key)
    with pytest.raises(AbortContractError, match="duplicate active"):
        registry.begin(key)
    assert registry.cancel(
        key,
        observed_ns=100,
        detail="graph cancel",
    )
    assert token.request is not None
    assert token.request.reason is AbortReason.CLIENT
    assert registry.finish(key, RequestAbortToken(_generation("peer"))) is False
    assert registry.active_count == 1
    assert registry.finish(key, token)
    assert registry.active_count == 0


def test_component_abort_registry_shutdown_reaches_every_active_request() -> None:
    registry = RequestAbortRegistry()
    first = registry.begin(_generation("component-first").request_key)
    second = registry.begin(_generation("component-second").request_key)
    assert registry.abort_all(observed_ns=101, detail="role stopping") == 2
    assert first.request is not None and first.request.reason is AbortReason.SHUTDOWN
    assert second.request is not None and second.request.reason is AbortReason.SHUTDOWN


@pytest.mark.parametrize('request_failed', [False, True])
def test_shutdown_attempts_independent_owners_and_preserves_dependencies(request_failed):
    import asyncio
    from types import SimpleNamespace
    from ..runtime.orchestrator import DiffusionOrchestrator
    role = object.__new__(DiffusionOrchestrator)
    from omni_flow_data_flow_v2_native import NativeOrchestratorService
    role._service = NativeOrchestratorService()
    from omni_flow_data_flow_v2_native import NativeWorkGroup, NativeOrchestratedRequest, NativeOwnedValues
    role._work_changed = NativeWorkGroup()
    calls = []
    entries = {}
    for name in ('failed', 'healthy'):
        entries[name] = NativeOrchestratedRequest(request=SimpleNamespace(request_generation=name), program=None,
            managed=SimpleNamespace(lifecycle=SimpleNamespace(terminal=False)),
            transport=SimpleNamespace(disconnect=lambda name=name: calls.append(('disconnect', name))))
    role._requests = NativeOwnedValues()
    for name, entry in entries.items():
        role._requests[name] = entry
    async def abort(name, **kwargs):
        assert kwargs == {"reason": AbortReason.SHUTDOWN}
        calls.append(('abort', name))
        if name == 'failed' and request_failed:
            raise RuntimeError('drain unconfirmed')
    async def stop(name):
        calls.append(('stop', name))
        if name == 'second':
            raise RuntimeError('worker failed')
    role.abort = abort
    async def start():
        pass
    role.bindings = {name: SimpleNamespace(executor=SimpleNamespace(start=start, stop=lambda name=name: stop(name)))
                     for name in ('first', 'second')}
    async def run():
        await role.start()
        await role.close()
    with pytest.raises(ExceptionGroup) as failure:
        asyncio.run(run())
    assert len(failure.value.exceptions) == 1
    if request_failed:
        assert str(failure.value.exceptions[0]) == 'drain unconfirmed'
        assert calls == [('abort', 'failed'), ('abort', 'healthy'), ('disconnect', 'healthy')]
    else:
        assert str(failure.value.exceptions[0]) == 'worker failed'
        assert calls == [('abort', 'failed'), ('disconnect', 'failed'),
                         ('abort', 'healthy'), ('disconnect', 'healthy'),
                         ('stop', 'second'), ('stop', 'first')]
    assert role._requests['failed'] is entries['failed'] and not role._closed


def test_shutdown_cancellation_waits_for_physical_stop():
    import asyncio
    from types import SimpleNamespace
    from ..runtime.orchestrator import DiffusionOrchestrator
    async def run():
        role = object.__new__(DiffusionOrchestrator)
        from omni_flow_data_flow_v2_native import NativeOrchestratorService
        role._service = NativeOrchestratorService()
        from omni_flow_data_flow_v2_native import NativeWorkGroup, NativeOwnedValues
        role._requests = NativeOwnedValues()
        role._work_changed = NativeWorkGroup()
        entered, release = asyncio.Event(), asyncio.Event()
        async def stop():
            entered.set()
            await release.wait()
        async def start():
            pass
        role.bindings = {'worker': SimpleNamespace(executor=SimpleNamespace(start=start, stop=stop))}
        await role.start()
        closing = asyncio.create_task(role.close())
        await entered.wait()
        closing.cancel()
        await asyncio.sleep(.01)
        assert not closing.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await closing
        assert role._closed
    asyncio.run(run())


def test_shutdown_waits_for_startup_and_rejects_new_admission():
    import asyncio
    from types import SimpleNamespace
    from ..runtime.orchestrator import DiffusionOrchestrator, OrchestratorError
    async def run():
        role = object.__new__(DiffusionOrchestrator)
        from omni_flow_data_flow_v2_native import NativeOrchestratorService
        role._service = NativeOrchestratorService()
        from omni_flow_data_flow_v2_native import NativeWorkGroup, NativeOwnedValues
        role._work_changed = NativeWorkGroup()
        role._requests = NativeOwnedValues()
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []
        async def start():
            entered.set()
            await release.wait()
            calls.append('started')
        async def stop():
            calls.append('stopped')
        role.bindings = {'worker': SimpleNamespace(executor=SimpleNamespace(start=start, stop=stop))}
        starting = asyncio.create_task(role.start())
        await entered.wait()
        closing = asyncio.create_task(role.close())
        await asyncio.sleep(0)
        with pytest.raises(OrchestratorError, match='closing'):
            await role.submit(None)
        assert calls == [] and not closing.done()
        release.set()
        with pytest.raises(OrchestratorError, match='closing'):
            await starting
        await closing
        assert calls == ['started', 'stopped'] and role._closed
    asyncio.run(run())


def test_native_local_cleanup_claims_before_reentrant_business_callback():
    from ..runtime.lifecycle import ResourceLedger
    ledger = ResourceLedger()
    ledger.acquire('local', ResourceKind.OTHER, retained=object())
    calls = []
    def release(record):
        calls.append(record.resource_id)
        assert ledger.cleanup(release).released == ()
        assert not ledger.terminal_safe
        return CleanupOutcome.RELEASED
    assert ledger.cleanup(release).released == ('local',)
    assert calls == ['local']
    assert ledger.terminal_safe
    assert ledger.retained('local') is None


def test_native_local_cleanup_retains_failed_payload_and_releases_sibling():
    from ..runtime.lifecycle import ResourceLedger
    ledger = ResourceLedger()
    original = object()
    ledger.acquire('failed', ResourceKind.OTHER, retained=original)
    ledger.acquire('healthy', ResourceKind.OTHER, retained=object())
    def release(record):
        if record.resource_id == 'failed':
            raise RuntimeError('business release failed')
        return CleanupOutcome.RELEASED
    result = ledger.cleanup(release)
    assert result.failed == (('failed', 'RuntimeError: business release failed'),)
    assert result.released == ('healthy',)
    assert ledger.retained('failed') is original
    assert ledger.retained('healthy') is None
    assert ledger.records[0].status is ResourceStatus.QUARANTINED
