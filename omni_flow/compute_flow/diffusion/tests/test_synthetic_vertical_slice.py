from __future__ import annotations

import asyncio
from dataclasses import replace
from time import monotonic_ns

import pytest

from omni_flow.control_flow.sdk.protocol import RequestKey

from ..contracts import RequestStreamMode, StreamPolicy
from ..events import TerminalKind
from ..identity import RequestGeneration
from ..runtime.abort import AbortReason
from ..runtime.output import StreamFrameKind
from ..synthetic.runtime import (
    SYNTHETIC_MODEL_ID,
    SyntheticDiffusionRole,
    SyntheticRuntimeError,
    make_synthetic_request,
)


def _generation(name: str) -> RequestGeneration:
    return RequestGeneration(RequestKey(f"session-{name}", name), 0)


@pytest.mark.parametrize("missing", [True, False])
def test_submit_rejects_unavailable_or_changed_binding_before_state_creation(monkeypatch, missing):
    from ..runtime.orchestrator import OrchestratorError

    async def run():
        role = SyntheticDiffusionRole(max_batch_size=2)
        await role.start()
        original = dict(role.bindings)
        ids = sorted(original)
        monkeypatch.setattr(role.adapter, "create_state", lambda *_: pytest.fail(
            "invalid bindings must be rejected before creating request resources"))
        try:
            if missing:
                role.bindings.clear()
                message = f"program references unavailable execution domains: {ids!r}"
            else:
                role.bindings[ids[0]] = original[ids[1]]
                message = "program execution domain differs from ready binding: " + repr([ids[0]])
            with pytest.raises(OrchestratorError) as failure:
                await role.submit(make_synthetic_request(_generation("invalid-binding")))
            assert str(failure.value) == message
            assert not role._requests
        finally:
            role.bindings.clear()
            role.bindings.update(original)
            await role.close()

    asyncio.run(run())


async def _run_ready_waves(role):
    """Present simultaneously ready numerical results to batching tests.

    This fixture joins known finite CPU work only. Production scheduling must
    never join an arbitrary peer's resource wait to fill a batch.
    """
    from omni_flow.utils.native_runtime.asyncio import call_native
    from omni_flow_data_flow_v2_native import NativeCompletionPort
    terminals = []
    async with asyncio.timeout(5):
        while not all(entry.managed.lifecycle.terminal for entry in role._requests.values()):
            terminals.extend(await role.tick())
            pending = [entry.pending_local_task for entry in role._requests.values()
                       if entry.pending_local_task is not None]
            for work in pending:
                await call_native(work.join_async, NativeCompletionPort)
    return tuple(terminals)


def test_native_abort_sequence_keeps_callers_generation_object(monkeypatch):
    async def run():
        role = SyntheticDiffusionRole(max_batch_size=2)
        generation = _generation("native-abort-argument")
        await role.submit(make_synthetic_request(generation))
        equivalent = replace(generation)
        assert equivalent == generation and equivalent is not generation
        calls = []
        for binding in role.bindings.values():
            original = binding.executor.abort

            async def observed(value, original=original):
                calls.append(value)
                return await original(value)

            monkeypatch.setattr(binding.executor, "abort", observed)
        try:
            await role.abort(equivalent)
            assert len(calls) == len(role.bindings)
            assert all(value is equivalent for value in calls)
        finally:
            await role.close()

    asyncio.run(run())


async def _next_ready_frame(role, generation):
    async with asyncio.timeout(5):
        while True:
            await role.tick()
            frame = role.poll(generation)
            if frame is not None:
                return frame
            await role._wait_for_pending_local_work(role.request(generation))


def test_synthetic_role_batches_program_leaves_and_transfers_final_output(monkeypatch) -> None:
    from ..runtime import orchestrator

    native_project = orchestrator.begin_orchestrator_dispatch
    projected_sizes = []

    def project_batch(*args):
        dispatch, failures = native_project(*args)
        assert not failures and dispatch is not None
        entries, invocations, batch, executor, tokens = dispatch
        assert len(invocations) == len(batch.plans)
        assert len(entries) == len(tokens) == len(batch.plans)
        projected_sizes.append(len(batch.plans))
        return dispatch, failures

    monkeypatch.setattr(orchestrator, "begin_orchestrator_dispatch", project_batch)

    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        assert len(role.bindings) == 2
        first = make_synthetic_request(
            _generation("first"), initial_latent=(1.0, 2.0, 3.0, 4.0)
        )
        second = make_synthetic_request(
            _generation("second"), initial_latent=(4.0, 3.0, 2.0, 1.0)
        )
        await role.submit(first)
        await role.submit(second)
        for request in (first, second):
            entry = role.request(request.request_generation)
            assert entry.transport.buffer.mailbox is entry.managed.lifecycle.mailbox

        terminals = await _run_ready_waves(role)
        assert tuple(item.kind for item in terminals) == (
            TerminalKind.FINISHED,
            TerminalKind.FINISHED,
        )
        # Four denoiser waves and one decoder wave, with two requests in each.
        assert role.scheduler.metrics.dispatched_plans == 5
        assert role.scheduler.metrics.dispatched_requests == 10
        assert projected_sizes == [2] * 5
        assert role.scheduler.admission.active_leases == ()
        for request, terminal in zip((first, second), terminals):
            entry = role.request(request.request_generation)
            assert entry.transport.buffer.mailbox.event is terminal

        first_frame = role.poll(first.request_generation)
        second_frame = role.poll(second.request_generation)
        assert first_frame is not None and first_frame.kind is StreamFrameKind.FINAL
        assert second_frame is not None and second_frame.kind is StreamFrameKind.FINAL
        assert role.resolve(first_frame.handles[0]) == (0.0, 2.0, 4.0, 6.0)
        assert role.resolve(second_frame.handles[0]) == (6.0, 4.0, 2.0, 0.0)
        assert first_frame.handles[0].handle_id in terminals[0].transferred_outputs

        role.acknowledge(first.request_generation, first_frame.frame_id)
        role.acknowledge(second.request_generation, second_frame.frame_id)
        role.release_output(first_frame.handles[0])
        role.release_output(second_frame.handles[0])
        assert role.remove(first.request_generation).kind is TerminalKind.FINISHED
        assert role.remove(second.request_generation).kind is TerminalKind.FINISHED
        assert role.request_count == 0
        await role.close()

    asyncio.run(run())


def test_candidate_progress_does_not_call_python_framework_transitions(monkeypatch) -> None:
    async def run():
        role = SyntheticDiffusionRole()
        request = make_synthetic_request(_generation("native-candidate"), num_steps=2)
        await role.submit(request)
        entry = role.request(request.request_generation)

        def forbidden(*args, **kwargs):
            raise AssertionError("candidate progress must use original native owners")

        monkeypatch.setattr(entry.managed.lifecycle, "prepare", forbidden)
        monkeypatch.setattr(entry.managed.lifecycle, "advance", forbidden)
        monkeypatch.setattr(entry.managed.interpreter, "next_invocation", forbidden)
        monkeypatch.setattr(entry.managed.interpreter, "complete_invocation", forbidden)
        monkeypatch.setattr(role.scheduler, "submit", forbidden)
        try:
            terminals = await role.run_until_idle()
            assert len(terminals) == 1
            assert terminals[0].kind is TerminalKind.FINISHED
            frame = role.poll(request.request_generation)
            assert frame is not None and frame.kind is StreamFrameKind.FINAL
            # Unit noise integrated over sigma 1→0, then decoder scales by two.
            assert role.resolve(frame.handles[0]) == (0.0, 2.0, 4.0, 6.0)
        finally:
            await role.close()
        assert role._store._values == {}

    asyncio.run(run())


def test_native_candidate_guards_business_projection_reentry(monkeypatch) -> None:
    from omni_flow_data_flow_v2_native import NativeOrchestrationError

    async def run():
        role = SyntheticDiffusionRole()
        request = make_synthetic_request(_generation("projection-reentry"), num_steps=2)
        await role.submit(request)
        entry = role.request(request.request_generation)
        original = role.adapter.plan_leaf
        calls = []

        def project(*args):
            with pytest.raises(NativeOrchestrationError, match="already progressing"):
                entry.next_invocation()
            calls.append(args[2].invocation_id)
            return original(*args)

        monkeypatch.setattr(role.adapter, "plan_leaf", project)
        try:
            terminals = await role.run_until_idle()
            assert len(terminals) == 1
            assert terminals[0].kind is TerminalKind.FINISHED
            assert len(calls) == 3  # Two denoiser operations and one decoder.
            frame = role.poll(request.request_generation)
            assert role.resolve(frame.handles[0]) == (0.0, 2.0, 4.0, 6.0)
        finally:
            await role.close()
        assert role._store._values == {}

    asyncio.run(run())


def test_adapter_failure_is_request_scoped_and_peer_keeps_running() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        target = make_synthetic_request(_generation("handler-failure"))
        peer = make_synthetic_request(_generation("handler-peer"))
        original = role.adapter.consume_leaf_result

        def fail_target(request, state, invocation, result):
            if request.request_generation == target.request_generation:
                raise RuntimeError("injected adapter failure")
            return original(request, state, invocation, result)

        role.adapter.consume_leaf_result = fail_target
        await role.submit(target)
        await role.submit(peer)
        terminals = await role.run_until_idle()
        by_request = {item.request_generation: item for item in terminals}
        assert by_request[target.request_generation].kind is TerminalKind.FAILED
        assert by_request[peer.request_generation].kind is TerminalKind.FINISHED
        assert role.poll(target.request_generation) is None
        assert role.poll(peer.request_generation) is not None
        await role.close()

    asyncio.run(run())


def test_deferred_local_wait_does_not_block_ready_peer() -> None:
    from omni_flow_data_flow_v2_native import has_pending_local_work

    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        blocked = make_synthetic_request(_generation("deferred-blocked"), num_steps=1)
        peer = make_synthetic_request(_generation("deferred-peer"), num_steps=1)
        allow_local = asyncio.Event()
        original = role.adapter.execute_local_async

        async def execute_with_gate(request, state, context):
            if (
                request.request_generation != blocked.request_generation
                or context.operation.kind != "synthetic.prepare"
            ):
                return await original(request, state, context)

            async def wait_for_resource():
                await allow_local.wait()
                return await original(request, state, context)

            return await wait_for_resource()

        role.adapter.execute_local_async = execute_with_gate
        await role.submit(blocked)
        await role.submit(peer)
        assert not has_pending_local_work(role._requests)

        await _next_ready_frame(role, peer.request_generation)

        assert role.terminal(peer.request_generation) is not None
        assert role.terminal(blocked.request_generation) is None
        assert role.request(blocked.request_generation).pending_local_task is not None
        assert has_pending_local_work(role._requests)

        allow_local.set()
        await role.run_until_idle()
        assert role.terminal(blocked.request_generation) is not None
        assert not has_pending_local_work(role._requests)
        await role.close()

    asyncio.run(run())


def test_active_admission_survives_deferred_prepare_across_ticks() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=3, max_active_requests=1)
        requests = tuple(
            make_synthetic_request(_generation(f"active-gate-{index}"), num_steps=1)
            for index in range(3)
        )
        allow_local = asyncio.Event()
        admitted_prepares: list[RequestGeneration] = []
        original = role.adapter.execute_local_async

        async def execute_with_gate(request, state, context):
            if context.operation.kind != "synthetic.prepare":
                return await original(request, state, context)
            admitted_prepares.append(request.request_generation)

            async def wait_for_resource():
                await allow_local.wait()
                return await original(request, state, context)

            return await wait_for_resource()

        role.adapter.execute_local_async = execute_with_gate
        for request in requests:
            await role.submit(request)

        for _ in range(4):
            await role.tick()

        assert admitted_prepares == [requests[0].request_generation]
        assert [role.request(item.request_generation).admitted for item in requests] == [
            True,
            False,
            False,
        ]

        allow_local.set()
        for request in requests:
            while role.terminal(request.request_generation) is None:
                await role.tick()
            frame = role.poll(request.request_generation)
            assert frame is not None
            role.acknowledge(request.request_generation, frame.frame_id)
            role.remove(request.request_generation)
        await role.close()

    asyncio.run(run())


def test_active_admission_expires_unadmitted_request_at_deadline() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2, max_active_requests=1)
        holder = make_synthetic_request(
            _generation("deadline-gate-holder"), num_steps=1
        )
        waiter = replace(
            make_synthetic_request(
                _generation("deadline-gate-waiter"), num_steps=1
            ),
            deadline_ns=monotonic_ns() + 60_000_000_000,
        )
        allow_holder = asyncio.Event()
        original = role.adapter.execute_local_async

        async def execute_with_gate(request, state, context):
            if (
                request.request_generation != holder.request_generation
                or context.operation.kind != "synthetic.prepare"
            ):
                return await original(request, state, context)

            async def wait_for_resource():
                await allow_holder.wait()
                return await original(request, state, context)

            return await wait_for_resource()

        role.adapter.execute_local_async = execute_with_gate
        await role.submit(holder)
        await role.submit(waiter)
        await role.tick()
        assert role.request(holder.request_generation).admitted is True
        assert role.request(waiter.request_generation).admitted is False

        # Force the deadline after first admission; startup/dispatch latency
        # must not decide which tick this functional assertion observes.
        role.request(waiter.request_generation).request = replace(
            waiter, deadline_ns=monotonic_ns() - 1)
        terminals = await role.tick()
        assert tuple(item.kind for item in terminals) == (TerminalKind.ABORTED,)
        assert role.terminal(waiter.request_generation) is terminals[0]
        assert role.request(waiter.request_generation).admitted is False
        role.remove(waiter.request_generation)

        allow_holder.set()
        while role.terminal(holder.request_generation) is None:
            await role.tick()
        frame = role.poll(holder.request_generation)
        assert frame is not None
        role.acknowledge(holder.request_generation, frame.frame_id)
        role.remove(holder.request_generation)
        await role.close()

    asyncio.run(run())


def test_expired_request_never_prepares_when_active_cap_is_disabled() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        request = replace(
            make_synthetic_request(
                _generation("deadline-before-unlimited-admission"), num_steps=1
            ),
            deadline_ns=monotonic_ns() - 1,
        )
        prepare_called = False

        async def execute_with_gate(_item, _state, _context):
            nonlocal prepare_called
            prepare_called = True
            return None

        role.adapter.execute_local_async = execute_with_gate
        await role.submit(request)
        terminals = await role.tick()

        assert len(terminals) == 1
        assert terminals[0].kind is TerminalKind.ABORTED
        assert prepare_called is False
        assert role.request(request.request_generation).admitted is False
        role.remove(request.request_generation)
        await role.close()

    asyncio.run(run())


@pytest.mark.parametrize("max_active_requests", [None, 1])
@pytest.mark.parametrize("client_abort", [False, True])
def test_admitted_deferred_prepare_deadline_drains_without_blocking_tick(
    max_active_requests: int | None,
    client_abort: bool,
) -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(
            max_batch_size=2,
            max_active_requests=max_active_requests,
        )
        request = replace(
            make_synthetic_request(
                _generation("deadline-admitted-prepare"), num_steps=1
            ),
            deadline_ns=monotonic_ns() + 60_000_000_000,
        )
        allow_prepare = asyncio.Event()
        original = role.adapter.execute_local_async
        abort_calls = []
        for name, binding in role.bindings.items():
            original_abort = binding.executor.abort
            async def counted_abort(generation, *, callback=original_abort, name=name):
                abort_calls.append(name)
                await callback(generation)
            binding.executor.abort = counted_abort

        async def execute_with_gate(item, state, context):
            if context.operation.kind != "synthetic.prepare":
                return await original(item, state, context)

            async def wait_for_resource():
                await allow_prepare.wait()
                return await original(item, state, context)

            return await wait_for_resource()

        role.adapter.execute_local_async = execute_with_gate
        await role.submit(request)
        await role.tick()
        entry = role.request(request.request_generation)
        assert entry.admitted is True
        assert entry.pending_local_task is not None

        # Expire only after admission: startup duration is not the subject of
        # this lifecycle test, and must not turn it into an unadmitted expiry.
        entry.request = replace(entry.request, deadline_ns=monotonic_ns() - 1)
        # Deadline observation starts a request-private drain but must not wait
        # for the blocked allocator inside the shared orchestrator tick.
        await asyncio.wait_for(role.tick(), timeout=0.1)
        assert entry.pending_deadline_drain_task is not None
        assert role.terminal(request.request_generation) is None

        allow_prepare.set()
        if client_abort:
            await role.abort(request.request_generation)
        while role.terminal(request.request_generation) is None:
            await asyncio.sleep(0)
            await role.tick()
        terminal = role.terminal(request.request_generation)
        assert terminal is not None
        assert terminal.kind is TerminalKind.ABORTED
        assert sorted(abort_calls) == sorted(role.bindings)
        assert entry.pending_local_task is None
        assert entry.pending_deadline_drain_task is None
        role.remove(request.request_generation)
        await role.close()

    asyncio.run(run())


def test_orchestrator_uses_one_request_index_and_does_not_reenter_reference_engine(monkeypatch) -> None:
    from ..runtime.engine import DiffusionLifecycleEngine
    from ..runtime.lifecycle import LifecycleInvariantError
    from ..program.interpreter import ReferenceInterpreter
    from ..runtime.orchestrator import OrchestratorError

    def forbidden(*args, **kwargs):
        raise AssertionError("production request re-entered reference engine")

    monkeypatch.setattr(DiffusionLifecycleEngine, "submit", forbidden)
    monkeypatch.setattr(ReferenceInterpreter, "execute", forbidden)

    async def run():
        role = SyntheticDiffusionRole()
        assert not hasattr(role, "_engine")
        request = make_synthetic_request(_generation("single-request-owner"), num_steps=2)
        await role.submit(request)
        entry = role.request(request.request_generation)
        with pytest.raises(OrchestratorError, match="non-terminal"):
            role.remove(request.request_generation)
        assert role.request(request.request_generation) is entry
        with pytest.raises(LifecycleInvariantError, match="completed cursor"):
            entry.managed.lifecycle.progress_terminal(
                entry.managed.state, observed_ns=monotonic_ns(),
                completed_cursor=entry.managed.cursor)
        assert entry.managed.lifecycle.mailbox.event is None
        await role.run_until_idle()
        frame = role.poll(request.request_generation)
        assert frame is not None and frame.kind is StreamFrameKind.FINAL
        role.acknowledge(request.request_generation, frame.frame_id)
        role.release_output(frame.handles[0])
        event = role.remove(request.request_generation)
        assert event is entry.managed.lifecycle.mailbox.event
        assert event.kind is TerminalKind.FINISHED
        assert role.request_count == 0
        assert entry.managed.state.initial_artifacts == ()
        assert not entry.managed.state.artifacts
        assert not entry.managed.state.solver_state
        assert not entry.managed.state.cache_state
        assert not entry.managed.state.region_state
        await role.close()

    asyncio.run(run())


def test_final_output_acceptance_survives_terminal_transition_error(monkeypatch) -> None:
    async def run():
        role = SyntheticDiffusionRole()
        request = make_synthetic_request(_generation("final-cleanup-failure"))
        await role.submit(request)
        entry = role.request(request.request_generation)
        original = entry.managed.lifecycle.progress_terminal
        def fail_after_acceptance(*args, **kwargs):
            if kwargs.get("completed_cursor") is not None:
                assert entry.output_sequence == 1
                raise RuntimeError("post-acceptance terminal transition failed")
            return original(*args, **kwargs)
        monkeypatch.setattr(entry.managed.lifecycle, "progress_terminal", fail_after_acceptance)
        await role.run_until_idle()
        assert entry.output_sequence == 1
        assert entry.pending_final is None
        frame = role.poll(request.request_generation)
        assert frame is not None and frame.kind is StreamFrameKind.FINAL
        assert frame.sequence == 0
        assert role.poll(request.request_generation) is None
        role.acknowledge(request.request_generation, frame.frame_id)
        role.release_output(frame.handles[0])
        await role.close()
    asyncio.run(run())


def test_close_reclaims_unacknowledged_output_handles() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole()
        request = make_synthetic_request(_generation("close-output"))
        await role.submit(request)
        await role.run_until_idle()
        frame = role.poll(request.request_generation)
        assert frame is not None
        handle = frame.handles[0]
        assert role.resolve(handle)

        await role.close()
        with pytest.raises(SyntheticRuntimeError, match="not live"):
            role.resolve(handle)

    asyncio.run(run())


def test_synthetic_abort_is_request_scoped_and_peer_completes(monkeypatch) -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        target = make_synthetic_request(_generation("abort"))
        peer = make_synthetic_request(_generation("peer"))
        await role.submit(target)
        await role.submit(peer)

        # Native cancellation must drive the existing lifecycle directly;
        # re-entering its Python framework wrapper is not a native migration.
        with monkeypatch.context() as patch:
            def unexpected_python_progress(*args, **kwargs):
                raise AssertionError("abort re-entered Python lifecycle orchestration")
            patch.setattr(role.request(target.request_generation).managed.lifecycle,
                          "progress_terminal", unexpected_python_progress)
            event = await role.abort(target.request_generation, reason=AbortReason.CLIENT)
        assert event is not None and event.kind is TerminalKind.ABORTED
        terminals = await role.run_until_idle()
        assert tuple(item.kind for item in terminals) == (TerminalKind.FINISHED,)
        assert role.poll(target.request_generation) is None
        peer_frame = role.poll(peer.request_generation)
        assert peer_frame is not None and peer_frame.kind is StreamFrameKind.FINAL
        assert role.resolve(peer_frame.handles[0]) == (0.0, 2.0, 4.0, 6.0)
        await role.close()

    asyncio.run(run())


def test_abort_observer_cancellation_drains_original_work_before_cleanup() -> None:
    from contextvars import ContextVar
    from threading import get_ident
    from ..runtime.lifecycle import CleanupOutcome, ResourceKind

    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=1)
        request = make_synthetic_request(_generation("abort-observer"), num_steps=1)
        entered, release = asyncio.Event(), asyncio.Event()
        original = role.adapter.execute_local_async

        async def gated(item, state, context):
            entered.set()
            await release.wait()
            return await original(item, state, context)

        role.adapter.execute_local_async = gated
        await role.submit(request)
        await role.tick()
        await entered.wait()
        entry = role.request(request.request_generation)
        original_work = entry.pending_local_task
        context = ContextVar("abort_cleanup_context", default=None)
        context.set("caller")
        released = []
        original_releaser = entry.managed.releaser
        entry.managed.lifecycle.resources.acquire("context-probe", ResourceKind.OTHER)

        def releaser(record):
            if record.resource_id == "context-probe":
                released.append((context.get(), get_ident()))
                return CleanupOutcome.RELEASED
            return original_releaser(record)

        aborting = asyncio.create_task(role.abort(request.request_generation))
        await asyncio.sleep(0)
        aborting.cancel()
        await asyncio.sleep(0)
        assert not aborting.done()
        assert entry.pending_local_task is original_work
        assert role.terminal(request.request_generation) is None
        assert not released
        # Resolve the actual business binding at cleanup, as before migration.
        entry.managed.releaser = releaser
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await aborting
        assert original_work.done()
        assert entry.pending_local_task is None
        assert role.terminal(request.request_generation).kind is TerminalKind.ABORTED
        assert released == [("caller", get_ident())]
        await role.close()

    asyncio.run(run())


def test_preview_stream_is_bounded_and_final_waits_for_consumer_credit() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(
            max_batch_size=1, max_output_frames=1, max_output_bytes=16
        )
        request = make_synthetic_request(
            _generation("stream"),
            num_steps=2,
            preview_interval_steps=1,
        )
        await role.submit(request)

        preview = await _next_ready_frame(role, request.request_generation)
        assert preview is not None and preview.kind is StreamFrameKind.PREVIEW
        assert preview.step_index == 0
        role.acknowledge(request.request_generation, preview.frame_id)
        role.release_output(preview.handles[0])

        second_preview = await _next_ready_frame(role, request.request_generation)
        assert second_preview is not None
        role.acknowledge(request.request_generation, second_preview.frame_id)
        role.release_output(second_preview.handles[0])

        terminals = await role.run_until_idle()
        assert tuple(item.kind for item in terminals) == (TerminalKind.FINISHED,)
        final = role.poll(request.request_generation)
        assert final is not None and final.kind is StreamFrameKind.FINAL
        await role.close()

    asyncio.run(run())


def test_step_compatibility_prevents_mixed_timestep_fusion() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        first = make_synthetic_request(_generation("steps-1"), num_steps=1)
        second = make_synthetic_request(_generation("steps-2"), num_steps=2)
        await role.submit(first)
        await role.submit(second)
        await _run_ready_waves(role)
        # First denoiser wave fuses. The second request's later denoiser wave and
        # the two decoder waves cannot all fuse because their operation/timestep
        # compatibility differs.
        assert role.scheduler.metrics.dispatched_requests == 5
        assert role.scheduler.metrics.dispatched_plans == 4
        await role.close()

    asyncio.run(run())


def test_synthetic_request_validation_is_fail_closed() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole()
        request = make_synthetic_request(_generation("invalid"))
        with pytest.raises(SyntheticRuntimeError, match="another model"):
            await role.submit(replace(request, model_id="another.model"))
        with pytest.raises(SyntheticRuntimeError, match="final or preview"):
            await role.submit(
                replace(
                    request,
                    stream=StreamPolicy(
                        RequestStreamMode.CHUNK,
                        max_chunks=1,
                        semantic_chunk_profile_ref="synthetic.chunk",
                    ),
                )
            )
        assert SYNTHETIC_MODEL_ID == request.model_id
        await role.close()

    asyncio.run(run())


def test_synthetic_deadline_expires_queued_leaf_and_releases_admission() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole()
        request = replace(
            make_synthetic_request(_generation("deadline")),
            deadline_ns=monotonic_ns() + 1,
        )
        await role.submit(request)
        await asyncio.sleep(0)
        terminals = await role.tick()
        assert tuple(item.kind for item in terminals) == (TerminalKind.ABORTED,)
        assert role.scheduler.admission.active_leases == ()
        assert role.poll(request.request_generation) is None
        await role.close()

    asyncio.run(run())


def test_generate_iterator_close_aborts_only_its_request() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        streaming = make_synthetic_request(
            _generation("iterator"), num_steps=2, preview_interval_steps=1
        )
        peer = make_synthetic_request(_generation("iterator-peer"), num_steps=2)
        await role.submit(peer)
        iterator = role.generate(streaming)
        preview = await anext(iterator)
        assert preview.kind is StreamFrameKind.PREVIEW
        role.release_output(preview.handles[0])
        await iterator.aclose()
        terminal = role.terminal(streaming.request_generation)
        assert terminal is not None and terminal.kind is TerminalKind.ABORTED

        await role.run_until_idle()
        peer_frame = role.poll(peer.request_generation)
        assert peer_frame is not None and peer_frame.kind is StreamFrameKind.FINAL
        await role.close()

    asyncio.run(run())


@pytest.mark.parametrize("request_count", [1, 2])
def test_stream_limits_existing_batch_window_to_live_peers(
    monkeypatch: pytest.MonkeyPatch, request_count: int,
) -> None:
    real_sleep = asyncio.sleep
    delays: list[float] = []

    async def capture_sleep(delay: float) -> None:
        delays.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", capture_sleep)

    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=4)
        role.cooperative_window_seconds = 0.123
        requests = [make_synthetic_request(_generation(f"stream-window-{index}"), num_steps=2)
                    for index in range(request_count)]
        for request in requests:
            await role.submit(request)
        async def consume(request):
            frames = [frame async for frame in role.stream(request.request_generation)]
            assert len(frames) == 1
            role.release_output(frames[0].handles[0])
            assert role.terminal(request.request_generation).kind is TerminalKind.FINISHED
        await asyncio.gather(*(consume(request) for request in requests))
        assert delays
        if request_count == 1:
            assert all(delay == 0 for delay in delays)
        else:
            assert any(delay == 0.123 for delay in delays)
        await role.close()

    asyncio.run(run())


def test_native_stream_progress_tracks_original_peer_lifecycle_and_pending_output():
    from omni_flow_data_flow_v2_native import stream_has_live_peer, stream_should_handoff

    async def run():
        role = SyntheticDiffusionRole(max_batch_size=2)
        target = _generation("native-stream-target")
        peer = _generation("native-stream-peer")
        await role.submit(make_synthetic_request(target, num_steps=3, preview_interval_steps=1))
        entry = role.request(target)
        try:
            assert not stream_has_live_peer(role._requests, target.digest)
            assert not stream_should_handoff(entry, role._requests, target.digest)
            await role.submit(make_synthetic_request(peer))
            assert stream_has_live_peer(role._requests, target.digest)
            assert stream_should_handoff(entry, role._requests, target.digest)
            await role.abort(peer)
            # Terminal entries remain registered but must not force a peer window.
            assert peer.digest in role._requests
            assert not stream_has_live_peer(role._requests, target.digest)
            assert not stream_should_handoff(entry, role._requests, target.digest)
            frame = await _next_ready_frame(role, target)
            assert frame.kind is StreamFrameKind.PREVIEW
            assert not entry.managed.lifecycle.terminal
            assert stream_should_handoff(entry, role._requests, target.digest)
            await role.abort(target)
            assert stream_should_handoff(entry, role._requests, target.digest)
        finally:
            await role.close()

    asyncio.run(run())


def test_stream_waits_for_prepare_and_new_submission_wakes_it() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        blocked = make_synthetic_request(_generation("stream-wait"), num_steps=1)
        peer = make_synthetic_request(_generation("stream-peer"), num_steps=1)
        gate = asyncio.Event()
        entered = asyncio.Event()
        original = role.adapter.execute_local_async
        ticks = 0
        original_tick = role.tick

        async def count_tick():
            nonlocal ticks
            ticks += 1
            return await original_tick()

        async def deferred(request, state, context):
            if request != blocked or context.operation.kind != "synthetic.prepare":
                return await original(request, state, context)

            async def prepare():
                entered.set()
                await gate.wait()
                return await original(request, state, context)

            return await prepare()

        role.tick = count_tick
        role.adapter.execute_local_async = deferred
        stream = role.generate(blocked)
        output = asyncio.create_task(anext(stream))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            for _ in range(40):
                await asyncio.sleep(0)
            before = ticks
            for _ in range(100):
                await asyncio.sleep(0)
            assert ticks == before, "pending preparation must not cause empty ticks"
            # No peer stream: the already-waiting stream must wake on submission.
            await role.submit(peer)
            for _ in range(100):
                await asyncio.sleep(0.001)
                if role.terminal(peer.request_generation) is not None:
                    break
            assert role.terminal(peer.request_generation) is not None
            assert not output.done()
            gate.set()
            frame = await asyncio.wait_for(output, 1)
            assert frame.kind is StreamFrameKind.FINAL
        finally:
            gate.set()
            if not output.done():
                output.cancel()
            await asyncio.gather(output, return_exceptions=True)
            await stream.aclose()
            await role.close()

    asyncio.run(run())


def test_pending_local_wait_preserves_task_on_waiter_cancel_and_deadline() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=1)
        request = make_synthetic_request(_generation("wait-cancel"), num_steps=1)
        gate = asyncio.Event()
        original = role.adapter.execute_local_async

        async def deferred(item, state, context):
            if context.operation.kind != "synthetic.prepare":
                return await original(item, state, context)

            async def prepare():
                await gate.wait()
                return await original(item, state, context)

            return await prepare()

        role.adapter.execute_local_async = deferred
        await role.submit(request)
        await role.tick()
        entry = role.request(request.request_generation)
        owner = entry.pending_local_task
        waiter = asyncio.create_task(role._wait_for_pending_local_work(entry))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert owner is not None and not owner.done()
        # An expired deadline must wake tick without waiting for resource IO.
        entry.request = replace(request, deadline_ns=monotonic_ns() - 1)
        await asyncio.wait_for(role._wait_for_pending_local_work(entry), 0.1)
        assert not owner.done()
        gate.set()
        await role.close()

    asyncio.run(run())


def test_shutdown_preserves_executor_until_all_request_fences_confirm(monkeypatch):
    from omni_flow_data_flow_v2_native import NativeRpcUnconfirmed

    async def run():
        role = SyntheticDiffusionRole()
        first = make_synthetic_request(_generation('shutdown-unknown'))
        peer = make_synthetic_request(_generation('shutdown-peer'))
        await role.submit(first)
        await role.submit(peer)
        original_abort = role.abort
        calls = []
        blocked = True
        async def abort(generation, **kwargs):
            calls.append(generation.digest)
            if blocked and generation == first.request_generation:
                raise NativeRpcUnconfirmed('request IO still owns executor')
            return await original_abort(generation, **kwargs)
        monkeypatch.setattr(role, 'abort', abort)
        stops = []
        for index, binding in enumerate(role.bindings.values()):
            original_stop = binding.executor.stop
            async def stop(original=original_stop, index=index):
                stops.append(index)
                await original()
            monkeypatch.setattr(binding.executor, 'stop', stop)
        try:
            with pytest.raises(BaseExceptionGroup, match='ownership retained'):
                await role.close()
            assert stops == []
            assert peer.request_generation.digest in calls
            assert not role.request(first.request_generation).managed.lifecycle.terminal
            assert role.request(peer.request_generation).managed.lifecycle.terminal
            blocked = False
            await role.close()
            assert len(stops) == len(role.bindings)
            assert role._closed
        finally:
            blocked = False
            await role.close()
    asyncio.run(run())


def test_shutdown_joins_retained_work_even_after_logical_terminal(monkeypatch):
    async def run():
        role = SyntheticDiffusionRole()
        request = make_synthetic_request(_generation('terminal-retained-work'), num_steps=1)
        await role.submit(request)
        await role.run_until_idle()
        entry = role.request(request.request_generation)
        assert entry.managed.lifecycle.terminal
        entered, release = asyncio.Event(), asyncio.Event()
        async def physical_work():
            entered.set()
            await release.wait()
        entry.pending_local_task = role._work_changed.submit(
            physical_work(), asyncio.get_running_loop())
        await entered.wait()
        stopped = asyncio.Event()
        binding = next(iter(role.bindings.values()))
        original_stop = binding.executor.stop
        async def stop():
            stopped.set()
            await original_stop()
        monkeypatch.setattr(binding.executor, 'stop', stop)
        closing = asyncio.create_task(role.close())
        try:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(stopped.wait(), 0.05)
            assert not closing.done()
            release.set()
            await closing
            assert stopped.is_set()
            assert role._store._values == {}
        finally:
            release.set()
            await closing
            await role.close()
    asyncio.run(run())


def test_batched_unknown_failure_quarantines_each_original_request(monkeypatch):
    from omni_flow_data_flow_v2_native import NativeRpcUnconfirmed
    from ..events import ErrorCode
    from ..runtime.lifecycle import ResourceKind, ResourceStatus

    async def run():
        role = SyntheticDiffusionRole(max_batch_size=2)
        owners = []
        requests = [make_synthetic_request(_generation(name), num_steps=1)
                    for name in ('unknown-batch-a', 'unknown-batch-b')]
        for request in requests:
            await role.submit(request)
            owner = object()
            owners.append(owner)
            role.request(request.request_generation).managed.lifecycle.resources.acquire(
                'original-physical-owner', ResourceKind.OTHER, retained=owner)
        def python_framework_failure(*args, **kwargs):
            raise AssertionError('failure transition must directly use original Rust owners')
        for request in requests:
            lifecycle = role.request(request.request_generation).managed.lifecycle
            monkeypatch.setattr(lifecycle, 'fail', python_framework_failure)
            monkeypatch.setattr(lifecycle.resources, 'quarantine_active', python_framework_failure)
        async def unknown_batch(plan, tokens):
            raise RuntimeError('wrapped batch failure') from NativeRpcUnconfirmed('unknown IO')
        for binding in role.bindings.values():
            monkeypatch.setattr(binding.executor, 'execute_batch', unknown_batch)
        terminals = await _run_ready_waves(role)
        assert len(terminals) == 2
        for request, owner in zip(requests, owners):
            entry = role.request(request.request_generation)
            event = entry.managed.lifecycle.mailbox.event
            assert event.kind is TerminalKind.FAILED
            assert event.error.code is ErrorCode.COMPLETION_UNKNOWN
            assert 'original-physical-owner' in event.cleanup_quarantined
            ledger = entry.managed.lifecycle.resources
            assert ledger.retained('original-physical-owner') is owner
            record = next(row for row in ledger.records if row.resource_id == 'original-physical-owner')
            assert record.status is ResourceStatus.QUARANTINED
        # This fixture injected uncertainty before entering real compute; the
        # terminal ledger must nevertheless retain its original owners.
        await role.close()
    asyncio.run(run())


@pytest.mark.parametrize("phase", ["enter", "exit"])
def test_tick_observation_failure_releases_original_dispatch_owners(monkeypatch, phase):
    from contextlib import nullcontext
    from ..runtime import orchestrator as module

    async def run():
        role = SyntheticDiffusionRole()
        generation = _generation("observation-failure")
        calls = []
        for binding in role.bindings.values():
            original = binding.executor.execute_batch
            async def execute(plan, tokens, original=original):
                calls.append(plan.batch_id)
                return await original(plan, tokens)
            monkeypatch.setattr(binding.executor, "execute_batch", execute)
        class BrokenObservation:
            def __enter__(self):
                if phase == "enter":
                    raise RuntimeError("observation entry failed")
            def __exit__(self, *_):
                if phase == "exit":
                    raise RuntimeError("observation exit failed")
        monkeypatch.setattr(module._compute_obs, "enabled", lambda: True)
        monkeypatch.setattr(module._compute_obs, "scope", lambda links, name:
            BrokenObservation() if name == "diffusion/backbone_batch" else nullcontext())
        await role.submit(make_synthetic_request(generation, num_steps=1))
        try:
            await _run_ready_waves(role)
            entry = role.request(generation)
            assert role.terminal(generation).kind is TerminalKind.FAILED
            assert role.scheduler.admission.active_leases == ()
            assert role.scheduler.metrics.inflight_plans == 0
            assert entry.queued_invocation_id is None and entry.queued_leaf_plan is None
            # A handler failure need not request cancellation. Inspect the
            # actual unsafe sections; can_cleanup also requires an abort.
            assert entry.managed.lifecycle.abort_token._native.snapshot()[1] == []
            assert len(calls) == (0 if phase == "enter" else 1)
            await role.tick()
            assert len(calls) == (0 if phase == "enter" else 1)
        finally:
            await role.close()
    asyncio.run(run())


@pytest.mark.parametrize("cancel_observer", [False, True])
def test_native_expiry_preserves_context_and_waits_for_physical_abort(monkeypatch, cancel_observer):
    from contextvars import ContextVar
    from types import SimpleNamespace
    from omni_flow_data_flow_v2_native import expire_orchestrator_requests_async, NativeCompletionPort
    from omni_flow.utils.native_runtime.asyncio import call_native
    from ..runtime.lifecycle import ResourceKind, CleanupOutcome, ResourceRecord, CompletionUnknownError
    from ..events import TerminalEvent, StructuredError

    async def run():
        role = SyntheticDiffusionRole()
        generation = _generation("native-expiry-context")
        await role.submit(make_synthetic_request(generation, num_steps=1))
        entry = role.request(generation)
        marker = ContextVar("expiry-context", default="missing")
        token = marker.set("original")
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []
        for binding in role.bindings.values():
            original = binding.executor.abort
            async def abort(value, original=original):
                calls.append(("abort", marker.get(), value))
                entered.set()
                await release.wait()
                return await original(value)
            monkeypatch.setattr(binding.executor, "abort", abort)
        entry.managed.lifecycle.resources.acquire("context-resource", ResourceKind.OTHER)
        def cleanup(record):
            calls.append(("cleanup", marker.get(), record.resource_id))
            return CleanupOutcome.RELEASED
        entry.managed.releaser = cleanup
        pending = asyncio.create_task(call_native(
            expire_orchestrator_requests_async, NativeCompletionPort,
            entries=role._requests, expired=[SimpleNamespace(request_generation=generation)],
            bindings=role.bindings, group=role._work_changed, now=monotonic_ns(),
            terminal_types=(ResourceRecord, CompletionUnknownError, TerminalEvent, StructuredError),
        ))
        try:
            await entered.wait()
            if cancel_observer:
                pending.cancel()
            await asyncio.sleep(0.01)
            assert not pending.done()
            assert not entry.managed.lifecycle.terminal
            assert not any(row[0] == "cleanup" for row in calls)
            release.set()
            if cancel_observer:
                with pytest.raises(asyncio.CancelledError):
                    await pending
            else:
                await pending
            assert entry.managed.lifecycle.terminal
            assert calls[-1] == ("cleanup", "original", "context-resource")
            assert all(row[1] == "original" for row in calls)
            assert all(row[2] is generation for row in calls if row[0] == "abort")
        finally:
            release.set()
            marker.reset(token)
            await role.close()
    asyncio.run(run())


def test_tick_cancel_during_expiry_rolls_back_undispatched_peer_plan(monkeypatch):
    from ..runtime import orchestrator as module
    from ..runtime.scheduler import DiffusionScheduler, SchedulerConfig

    async def run():
        role = SyntheticDiffusionRole(max_batch_size=4)
        role.scheduler = DiffusionScheduler(role.scheduler.admission,
            config=SchedulerConfig(batch_wait_ns=1_000_000_000,
                                   initial_batch_wait_ns=1_000_000_000))
        now = [monotonic_ns()]
        monkeypatch.setattr(module, "monotonic_ns", lambda: now[0])
        expired = _generation("expired-before-dispatch")
        peer = _generation("undispatched-peer")
        await role.submit(replace(make_synthetic_request(expired, num_steps=1),
                                  deadline_ns=now[0] + 2_000_000_000))
        await role.submit(make_synthetic_request(peer, num_steps=1))
        entered, release = asyncio.Event(), asyncio.Event()
        for binding in role.bindings.values():
            original = binding.executor.abort
            async def abort(generation, original=original):
                if generation == expired:
                    entered.set()
                    await release.wait()
                return await original(generation)
            monkeypatch.setattr(binding.executor, "abort", abort)
        pending = None
        try:
            async with asyncio.timeout(5):
                while len(role.scheduler.waiting) < 2:
                    await role.tick()
                    await asyncio.sleep(0)
                now[0] += 3_000_000_000
                pending = asyncio.create_task(role.tick())
                await entered.wait()
                assert role.scheduler.metrics.inflight_plans == 1
                pending.cancel()
                await asyncio.sleep(0.01)
                assert not pending.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            assert role.scheduler.metrics.inflight_plans == 0
            assert role.scheduler.admission.active_leases == ()
            assert role.request(peer).queued_invocation_id is None
            assert role.request(peer).queued_leaf_plan is None
            assert not role.request(peer).managed.lifecycle.terminal
            assert role.request(expired).managed.lifecycle.terminal
        finally:
            release.set()
            if pending is not None and not pending.done():
                await asyncio.gather(pending, return_exceptions=True)
            await role.close()
    asyncio.run(run())


def test_native_resource_releaser_preserves_actual_instance_override(monkeypatch):
    from ..runtime.lifecycle import ResourceKind, CleanupOutcome

    async def run():
        role = SyntheticDiffusionRole()
        generation = _generation("custom-resource-release")
        calls = []
        def custom(resources, record):
            calls.append((resources, record.resource_id))
            return CleanupOutcome.RELEASED
        monkeypatch.setattr(role, "_release_lifecycle_resource", custom)
        await role.submit(make_synthetic_request(generation, num_steps=1))
        resources = role.request(generation).managed.lifecycle.resources
        resources.acquire("custom-state", ResourceKind.OTHER)
        await role.abort(generation)
        assert calls == [(resources, "custom-state")]
        await role.close()
    asyncio.run(run())
