"""Exercise the real native lifecycle owner, without Python completion mocks."""
from types import SimpleNamespace

import pytest

from omni_flow.data_flow.client.protocol.sequence import PublishRequest, SequenceIO
from omni_flow.utils.native_runtime.gates import KeyedGate


def owner():
    import omni_flow_data_flow_v2_native as native
    gate = KeyedGate(native)
    state = native.NativeSequenceProviderState(gate._gate)
    publications = native.NativePublicationRegistry()
    provider = SimpleNamespace(native_bridge=native,
        native_lifecycle_binding=lambda: (state, publications, gate._owner()))
    return SequenceIO(provider), native


def enqueue(io, error, request='request'):
    io._state.begin_publish('session')
    io._state.enqueue_failure('session', error, PublishRequest('session', request))


@pytest.mark.asyncio
async def test_native_sync_unknown_session_and_release_are_idempotent():
    io, _ = owner()
    assert await io.sync_async('session') is True
    await io.release_async('request', 'session')
    await io.release_async('request', 'session')


@pytest.mark.asyncio
async def test_native_publication_failure_survives_drain_and_successful_release():
    io, _ = owner()
    staged = object()
    io._state.stage('session', 'request', staged)
    enqueue(io, RuntimeError('unconfirmed publication'))
    with pytest.raises(RuntimeError, match='unconfirmed publication'):
        await io.release_async('request', 'session')
    assert io._state.staged('session', 'request') is None
    assert io._state.lengths('session', 'request') == (None, None)
    assert io._state.completed('session')[1].__traceback__ is None
    with pytest.raises(RuntimeError, match='unconfirmed publication'):
        await io.sync_async('session')
    assert io._state.completed('session')[1].__traceback__ is None


@pytest.mark.asyncio
async def test_native_cancellation_does_not_poison_future_session_work():
    io, native = owner()
    enqueue(io, native.NativeCancelled('cancelled'))
    with pytest.raises(native.NativeCancelled):
        await io.sync_async('session')
    assert io._state.completed('session') is None
    await io.release_async('request', 'session')
    assert await io.sync_async('session') is True


@pytest.mark.asyncio
@pytest.mark.parametrize('cancel_first', [False, True])
async def test_native_real_failure_wins_over_cancellation_and_drains_all(cancel_first):
    io, native = owner()
    errors = [native.NativeOperationFailed('real failure'), native.NativeCancelled('cancelled')]
    if cancel_first:
        errors.reverse()
    for index, error in enumerate(errors):
        enqueue(io, error, str(index))
    with pytest.raises(RuntimeError, match='real failure'):
        await io.sync_async('session')
    assert io._state.completed('session')[1].__traceback__ is None
    # Expiry is possible only after every accepted receipt has left the queue.
    io._state.complete('session', retention_seconds=0)
    assert io._state.completed('session') is None


@pytest.mark.asyncio
async def test_native_pending_receipts_pin_outcome_until_actual_settlement():
    io, native = owner()
    staged = object()
    io._state.stage('session', 'request', staged)
    enqueue(io, native.NativeOperationFailed('pending'))
    io._state.complete('session', RuntimeError('previous'), retention_seconds=0)
    assert io._state.completed('session')[1].args == ('previous',)
    with pytest.raises(RuntimeError, match='pending'):
        await io.sync_async('session')
    io._state.complete('session', retention_seconds=0)
    assert io._state.completed('session') is None
    assert io._state.staged('session', 'request') is staged
    io._state.begin_publish('session')
    assert io._state.completed('session') is None


@pytest.mark.asyncio
async def test_native_capture_failure_is_owned_without_python_future():
    io, native = owner()
    receipt = await io.publish_async(PublishRequest('session', 'request'))
    assert isinstance(receipt, native.NativePublicationFuture)
    with pytest.raises(ValueError, match='native prepared lease'):
        await io.sync_async('session')


@pytest.mark.asyncio
async def test_reobserving_failure_does_not_extend_its_retention_deadline():
    import asyncio
    io, _ = owner()
    io._state.complete('session', RuntimeError('old failure'), retention_seconds=0.05)
    with pytest.raises(RuntimeError, match='old failure'):
        await io.sync_async('session')
    await asyncio.sleep(0.075)
    assert io._state.completed('session') is None
    assert await io.sync_async('session') is True


@pytest.mark.asyncio
async def test_native_prepare_override_folds_once_and_commits_after_physical_callback():
    import asyncio
    from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
    io, _ = owner()
    staged = PublishRequest('session', 'request', history={'ids': (1, 2)}, lease='parent')
    await io.stage_input_async(staged)
    entered, complete = asyncio.Event(), asyncio.Event()
    result = object()

    async def prepare(request):
        assert request.parent_lease == 'parent'
        assert request.extend_len == 2
        assert request.input_tensors == staged.history
        # Reenter the existing lane using delegated callback ownership.
        assert await io.confirmed_lengths_async('session', 'request') == (None, None)
        entered.set()
        await complete.wait()
        return result

    io.provider.match_alloc_async = prepare
    task = asyncio.create_task(io.prepare_async(PrepareRequest('session', 'request')))
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    assert io._state.staged('session', 'request') is staged
    complete.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert io._state.staged('session', 'request') is None
    assert await io.sync_async('session') is True


@pytest.mark.asyncio
async def test_native_prepare_override_failure_retains_staged_rows_for_retry():
    from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
    io, _ = owner()
    staged = PublishRequest('session', 'request', history={'ids': (1, 2)}, lease='parent')
    await io.stage_input_async(staged)

    async def failed(request):
        raise RuntimeError('prepare failed')

    io.provider.prepare_async = failed
    request = PrepareRequest('session', 'request')
    with pytest.raises(RuntimeError, match='prepare failed'):
        await io.prepare_async(request)
    assert io._state.staged('session', 'request') is staged

    async def success(request):
        return request

    io.provider.prepare_async = success
    prepared = await io.prepare_async(request)
    assert prepared.input_tensors == staged.history
    assert io._state.staged('session', 'request') is None


@pytest.mark.asyncio
async def test_native_prepare_override_rejects_synchronous_method_before_consumption():
    from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
    io, _ = owner()
    staged = PublishRequest('session', 'request', history={'ids': (1,)}, lease='parent')
    await io.stage_input_async(staged)
    io.provider.prepare_async = lambda request: pytest.fail('sync override called')
    with pytest.raises(ValueError, match='asynchronous preparation'):
        await io.prepare_async(PrepareRequest('session', 'request'))
    assert io._state.staged('session', 'request') is staged


@pytest.mark.asyncio
async def test_sequence_cancel_async_override_is_drained_and_retains_keyword_contract():
    import asyncio
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    entered, complete = asyncio.Event(), asyncio.Event()
    seen = []

    async def cancel(*, req_id, session_id):
        seen.append((req_id, session_id))
        entered.set()
        await complete.wait()
        seen.append('drained')
        return {'custom': True}

    provider = DataFlowV2Sequence(SimpleNamespace(cancel_resource_waiters_async=cancel), {})
    task = asyncio.create_task(provider.cancel_async(req_id='request', session_id='session'))
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    complete.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert seen == [('request', 'session'), 'drained']
    assert await provider.cancel_async(req_id='request', session_id='session') == {'custom': True}


@pytest.mark.asyncio
async def test_native_many_override_drains_before_lane_release_and_preserves_staged_rows():
    import asyncio
    from omni_flow.data_flow.client.protocol.sequence import MatchAllocManyRequest, PageListIntent
    io, _ = owner()
    entered, complete = asyncio.Event(), asyncio.Event()
    staged = PublishRequest('session', 'request', history={'ids': (1,)}, lease='parent')
    await io.stage_input_async(staged)

    async def many(request):
        assert await io.confirmed_lengths_async('session', 'request') == (None, None)
        entered.set()
        await complete.wait()
        return {'list': object()}

    io.provider.match_alloc_many_async = many
    request = MatchAllocManyRequest('session', 'request', (PageListIntent('list', 'kv', 1, object()),))
    task = asyncio.create_task(io.match_alloc_many_async(request))
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    complete.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert io._state.staged('session', 'request') is staged
    assert await io.sync_async('session') is True


@pytest.mark.asyncio
async def test_native_unknown_receipt_keeps_original_source_across_retry_and_expiry():
    import gc
    import weakref
    io, native = owner()
    source = PublishRequest('session', 'writer')
    reference = weakref.ref(source)
    io._state.begin_publish('session')
    io._state.enqueue_failure('session', native.NativeQuarantined('unconfirmed fence'), source)
    del source
    for _ in range(2):
        with pytest.raises(native.NativeQuarantined, match='unconfirmed fence'):
            await io.sync_async('session')
        io._state.complete('session', retention_seconds=0)
        gc.collect()
        assert reference() is not None
        assert io._state.completed('session') is not None
