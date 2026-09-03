from __future__ import annotations

import asyncio
from dataclasses import replace
from time import monotonic_ns

import pytest

from omni_flow.control_flow.protocol.ids import RequestKey

from .contracts import RequestStreamMode, StreamPolicy
from .events import TerminalKind
from .identity import RequestGeneration
from .runtime.abort import AbortReason
from .runtime.output import StreamFrameKind
from .synthetic.runtime import (
    SYNTHETIC_MODEL_ID,
    SyntheticDiffusionRole,
    SyntheticRuntimeError,
    make_synthetic_request,
)


def _generation(name: str) -> RequestGeneration:
    return RequestGeneration(RequestKey(f"session-{name}", name), 0)


def test_synthetic_role_batches_program_leaves_and_transfers_final_output() -> None:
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

        terminals = await role.run_until_idle()
        assert tuple(item.kind for item in terminals) == (
            TerminalKind.FINISHED,
            TerminalKind.FINISHED,
        )
        # Four denoiser waves and one decoder wave, with two requests in each.
        assert role.scheduler.metrics.dispatched_plans == 5
        assert role.scheduler.metrics.dispatched_requests == 10
        assert role.scheduler.admission.active_leases == ()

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
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        blocked = make_synthetic_request(_generation("deferred-blocked"), num_steps=1)
        peer = make_synthetic_request(_generation("deferred-peer"), num_steps=1)
        allow_local = asyncio.Event()
        original = role.adapter.execute_local

        def execute_local_deferred(request, state, context):
            if (
                request.request_generation != blocked.request_generation
                or context.operation.kind != "synthetic.prepare"
            ):
                return None

            async def wait_for_resource():
                await allow_local.wait()
                return original(request, state, context)

            return wait_for_resource()

        role.adapter.execute_local_deferred = execute_local_deferred
        await role.submit(blocked)
        await role.submit(peer)

        for _ in range(8):
            await role.tick()
            if role.terminal(peer.request_generation) is not None:
                break

        assert role.terminal(peer.request_generation) is not None
        assert role.terminal(blocked.request_generation) is None
        assert role.request(blocked.request_generation).pending_local_task is not None

        allow_local.set()
        await role.run_until_idle()
        assert role.terminal(blocked.request_generation) is not None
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
        original = role.adapter.execute_local

        def execute_local_deferred(request, state, context):
            if context.operation.kind != "synthetic.prepare":
                return None
            admitted_prepares.append(request.request_generation)

            async def wait_for_resource():
                await allow_local.wait()
                return original(request, state, context)

            return wait_for_resource()

        role.adapter.execute_local_deferred = execute_local_deferred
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
            deadline_ns=monotonic_ns() + 1_000_000,
        )
        allow_holder = asyncio.Event()
        original = role.adapter.execute_local

        def execute_local_deferred(request, state, context):
            if (
                request.request_generation != holder.request_generation
                or context.operation.kind != "synthetic.prepare"
            ):
                return None

            async def wait_for_resource():
                await allow_holder.wait()
                return original(request, state, context)

            return wait_for_resource()

        role.adapter.execute_local_deferred = execute_local_deferred
        await role.submit(holder)
        await role.submit(waiter)
        await role.tick()
        assert role.request(holder.request_generation).admitted is True
        assert role.request(waiter.request_generation).admitted is False

        await asyncio.sleep(0.01)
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

        def execute_local_deferred(_item, _state, _context):
            nonlocal prepare_called
            prepare_called = True
            return None

        role.adapter.execute_local_deferred = execute_local_deferred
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
def test_admitted_deferred_prepare_deadline_drains_without_blocking_tick(
    max_active_requests: int | None,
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
            deadline_ns=monotonic_ns() + 1_000_000,
        )
        allow_prepare = asyncio.Event()
        original = role.adapter.execute_local

        def execute_local_deferred(item, state, context):
            if context.operation.kind != "synthetic.prepare":
                return None

            async def wait_for_resource():
                await allow_prepare.wait()
                return original(item, state, context)

            return wait_for_resource()

        role.adapter.execute_local_deferred = execute_local_deferred
        await role.submit(request)
        await role.tick()
        entry = role.request(request.request_generation)
        assert entry.admitted is True
        assert entry.pending_local_task is not None

        await asyncio.sleep(0.01)
        # Deadline observation starts a request-private drain but must not wait
        # for the blocked allocator inside the shared orchestrator tick.
        await asyncio.wait_for(role.tick(), timeout=0.1)
        assert entry.pending_deadline_drain_task is not None
        assert role.terminal(request.request_generation) is None

        allow_prepare.set()
        while role.terminal(request.request_generation) is None:
            await asyncio.sleep(0)
            await role.tick()
        terminal = role.terminal(request.request_generation)
        assert terminal is not None
        assert terminal.kind is TerminalKind.ABORTED
        assert entry.pending_local_task is None
        assert entry.pending_deadline_drain_task is None
        role.remove(request.request_generation)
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


def test_synthetic_abort_is_request_scoped_and_peer_completes() -> None:
    async def run() -> None:
        role = SyntheticDiffusionRole(max_batch_size=2)
        target = make_synthetic_request(_generation("abort"))
        peer = make_synthetic_request(_generation("peer"))
        await role.submit(target)
        await role.submit(peer)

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

        await role.tick()  # denoise step 0
        await role.tick()  # local solve publishes preview; scheduler is backpressured
        preview = role.poll(request.request_generation)
        assert preview is not None and preview.kind is StreamFrameKind.PREVIEW
        assert preview.step_index == 0
        role.acknowledge(request.request_generation, preview.frame_id)
        role.release_output(preview.handles[0])

        await role.tick()  # denoise step 1
        await role.tick()  # local solve publishes second preview
        second_preview = role.poll(request.request_generation)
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
        await role.run_until_idle()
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


def test_singleton_stream_does_not_pay_cooperative_batch_window(
    monkeypatch: pytest.MonkeyPatch,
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
        request = make_synthetic_request(
            _generation("singleton-window"), num_steps=1
        )
        frames = [frame async for frame in role.generate(request)]
        assert len(frames) == 1
        role.release_output(frames[0].handles[0])
        assert delays and all(delay == 0 for delay in delays)
        await role.close()

    asyncio.run(run())
