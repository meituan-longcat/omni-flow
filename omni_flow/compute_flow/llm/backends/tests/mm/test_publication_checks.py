"""Final publication checks use the original Rust settlement and session lane."""
import asyncio
import time

import pytest
import omni_flow_data_flow_v2_native as native

from omni_flow.data_flow.client.protocol.sequence import SequenceIO
from omni_flow.data_flow.tests.python.test_compute_api import Provider
from omni_flow.utils.native_runtime.asyncio import call_native_owned


def plan(history=11, kv=9):
    return native.NativePublicationPlan(page_size=4, lookahead=0, dependency_rows=0,
        whole_pages_only=False, history_enabled=True, kv_enabled=True, prefill_len=8,
        verified_kv=8, expected_history=history, expected_kv=kv, submitted_history=history, submitted_kv=kv)


async def confirm(io, policy):
    binding = io.native_completion_binding()
    assert binding is not None
    return await call_native_owned(policy.confirm_async, native.NativeCompletionPort,
        session='s', request='r', **binding)


@pytest.mark.parametrize('history_expected,kv_expected,match', [
    (11, 9, None), (12, 9, 'history publication length mismatch'),
    (11, 10, 'KV publication length mismatch')])
@pytest.mark.parametrize('native_completion', [False, True])
@pytest.mark.asyncio
async def test_generate_final_check_accepts_different_history_kv_lengths(
    history_expected, kv_expected, match, native_completion,
):
    io = SequenceIO(Provider())
    io._state.confirm('s', 'r', 11, 9)
    policy = plan(history_expected, kv_expected)
    # Check the same native policy both directly and through its owned async
    # settlement. No Python bookkeeper or generated expected endpoint is used.
    async def check():
        if native_completion:
            return await confirm(io, policy)
        policy.check_confirmed(11, 9)
    if match is None:
        await check()
    else:
        with pytest.raises((ValueError, RuntimeError), match=match):
            await check()


@pytest.mark.parametrize('cancel_observer', [False, True])
@pytest.mark.parametrize('history_expected,match', [
    (11, None), (12, 'history publication length mismatch')])
@pytest.mark.asyncio
async def test_native_completion_waits_for_original_session_lane(
    cancel_observer, history_expected, match,
):
    io = SequenceIO(Provider())
    io._state.confirm('s', 'r', 11, 9)
    entered, release = asyncio.Event(), asyncio.Event()
    async def hold():
        async with io._gate.scope_async('s'):
            entered.set()
            await release.wait()
    holder = asyncio.create_task(hold())
    pending = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        pending = asyncio.create_task(confirm(io, plan(history_expected)))
        started = time.perf_counter()
        await asyncio.sleep(.02)
        assert not pending.done()
        if cancel_observer:
            pending.cancel()
            await asyncio.sleep(.02)
            assert not pending.done(), 'cancellation must join original native work'
        release.set()
        if cancel_observer:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(pending, 5)
            if match is None:
                await asyncio.wait_for(confirm(io, plan()), 5)
        elif match:
            with pytest.raises((ValueError, RuntimeError), match=match):
                await asyncio.wait_for(pending, 5)
        else:
            verified, history, kv, prefill_time, drain_time, lengths_time = await asyncio.wait_for(pending, 5)
            assert (verified, history, kv) == (8, 11, 9)
            assert drain_time >= .02
            assert prefill_time >= 0 and lengths_time >= 0
            assert prefill_time + drain_time + lengths_time <= time.perf_counter() - started + .01
    finally:
        release.set()
        await asyncio.gather(holder, *([pending] if pending else []), return_exceptions=True)


@pytest.mark.parametrize("hook", ["sync_async", "drain_async", "confirmed_lengths_async"])
@pytest.mark.parametrize("inherited", [False, True])
def test_native_completion_preserves_actual_async_overrides(hook, inherited):
    async def custom(self, *args):
        raise AssertionError("selection must not invoke business hooks")

    if inherited:
        parent = type("CustomIO", (SequenceIO,), {hook: custom})
        io = type("InheritedIO", (parent,), {})(Provider())
    else:
        io = SequenceIO(Provider())
        setattr(io, hook, custom.__get__(io))
    assert io.native_completion_binding() is None
