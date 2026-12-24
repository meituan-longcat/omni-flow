"""The native graph index retains one request across projection and activation."""
import asyncio
import pytest
import omni_flow_data_flow_v2_native as native
from omni_flow.utils.native_runtime.asyncio import call_native
from ..identity import RequestKey, RequestGeneration


def test_projection_cancel_waits_for_original_release_and_rejects_stale_token():
    async def run():
        index = native.NativeRequestDispatchIndex()
        key = RequestKey('session', 'request')
        pair = (key.session_id, key.gc_id)
        generation = RequestGeneration(key, index.next_generation())
        token = index.reserve(pair, key)
        work = object()
        assert not index.attach(pair, token, work)
        assert not index.ready(pair, token, generation)
        with pytest.raises(RuntimeError, match='duplicate active'):
            index.reserve(pair, key)
        assert index.cancel(pair) == (None, work, token)
        assert not index.activate(pair, generation)
        assert index.claim_release(pair, generation, token) == (True, token)
        assert index.claim_release(pair, generation, token) == (False, token)
        waiting = asyncio.create_task(call_native(index.wait_release_async,
            native.NativeCompletionPort, key=pair, token=token))
        await asyncio.sleep(0)
        assert not waiting.done()
        index.discard_preparation(pair, token)
        await waiting
        next_token = index.reserve(pair, key)
        index.discard_preparation(pair, token)
        assert index.attach(pair, next_token, work) is False
        assert index.snapshot(False) == {key: work}
        index.discard_preparation(pair, next_token)
    asyncio.run(run())


def test_failed_active_release_retains_original_owner_and_error():
    async def run():
        index = native.NativeRequestDispatchIndex()
        key = RequestKey('session', 'request')
        pair = (key.session_id, key.gc_id)
        generation = RequestGeneration(key, index.next_generation())
        token = index.reserve(pair, key)
        index.attach(pair, token, object())
        index.ready(pair, token, generation)
        assert index.activate(pair, generation)
        assert index.claim_release(pair, generation, active=True) == (True, token)
        error = native.NativeQuarantined('original fence unknown')
        index.fail_release(pair, token, error)
        assert index.active(pair) is generation
        assert index.claim_release(pair, generation, active=True) == (False, token)
        with pytest.raises(native.NativeQuarantined) as failure:
            await call_native(index.wait_release_async, native.NativeCompletionPort, key=pair, token=token)
        assert failure.value is error
    asyncio.run(run())


@pytest.mark.parametrize('active', [False, True])
@pytest.mark.parametrize('failure', [False, True])
def test_native_release_settlement_joins_physical_chain_under_cancellation(active, failure):
    async def run():
        index, group = native.NativeRequestDispatchIndex(), native.NativeWorkGroup()
        key = RequestKey('settlement', 'physical')
        pair = (key.session_id, key.gc_id)
        generation = RequestGeneration(key, index.next_generation())
        token = index.reserve(pair, key)
        index.attach(pair, token, object())
        index.ready(pair, token, generation)
        if active:
            assert index.activate(pair, generation)
        assert index.claim_release(pair, generation, token, active) == (True, token)
        entered, proceed = asyncio.Event(), asyncio.Event()
        projections = []
        error = native.NativeQuarantined('physical release unknown')

        async def release():
            entered.set()
            await proceed.wait()
            if failure:
                raise error

        work = group.start_chain([(True, release), (False, lambda: projections.append('released'))],
                                 asyncio.get_running_loop())
        completing = asyncio.create_task(call_native(index.complete_release_async,
            native.NativeCompletionPort, key=pair, token=token, work=work))
        await asyncio.wait_for(entered.wait(), 5)
        completing.cancel()
        await asyncio.sleep(0)
        assert not completing.done()
        assert index.snapshot(active)
        assert not projections
        proceed.set()
        if failure:
            with pytest.raises(native.NativeQuarantined) as failed:
                await completing
            assert failed.value is error
            assert index.snapshot(active)
            assert not projections
            with pytest.raises(native.NativeQuarantined) as joined:
                await call_native(index.wait_release_async, native.NativeCompletionPort,
                                  key=pair, token=token)
            assert joined.value is error
        else:
            with pytest.raises(asyncio.CancelledError):
                await completing
            assert not index.snapshot(active)
            assert projections == ['released']
            await call_native(index.wait_release_async, native.NativeCompletionPort,
                              key=pair, token=token)
        await call_native(group.close_async, native.NativeCompletionPort)

    asyncio.run(run())


@pytest.mark.parametrize('unknown', [False, True])
def test_accepted_submission_abort_is_owned_when_cancel_observer_is_cancelled(unknown):
    async def run():
        index, group = native.NativeRequestDispatchIndex(), native.NativeWorkGroup()
        key = RequestKey('accepted', 'abort-fence')
        pair = (key.session_id, key.gc_id)
        generation = RequestGeneration(key, index.next_generation())
        token = index.reserve(pair, key)
        index.attach(pair, token, object())
        index.ready(pair, token, generation)
        assert index.activate(pair, generation)
        assert index.complete_submission(pair, generation, True)
        assert index.cancel(pair)[0] is generation
        entered, proceed = asyncio.Event(), asyncio.Event()
        completed = []
        error = native.NativeQuarantined('original abort unknown')

        async def abort():
            entered.set()
            await proceed.wait()
            if unknown:
                raise error
            completed.append('physical abort')

        cancelling = asyncio.create_task(call_native(index.cancel_submission_async,
            native.NativeCompletionPort, key=pair, generation=generation,
            group=group, abort_callback=abort))
        await asyncio.wait_for(entered.wait(), 5)
        cancelling.cancel()
        await asyncio.sleep(0)
        assert not cancelling.done()
        assert not completed
        proceed.set()
        if unknown:
            with pytest.raises(native.NativeQuarantined) as failed:
                await cancelling
            assert failed.value is error
            assert index.active(pair) is generation
        else:
            with pytest.raises(asyncio.CancelledError):
                await cancelling
            assert completed == ['physical abort']
            assert index.finish(pair, generation)
        await call_native(group.close_async, native.NativeCompletionPort)

    asyncio.run(run())
