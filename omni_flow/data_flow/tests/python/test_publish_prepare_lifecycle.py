"""Read admission uses the native lifecycle lane and preserves failures."""
import asyncio

import pytest

from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, PublishRequest, SequenceIO
from omni_flow.data_flow.tests.python.test_compute_api import Provider


@pytest.mark.asyncio
async def test_prepare_waits_for_native_lifecycle_lane_before_reading_snapshot():
    provider = Provider()
    io = SequenceIO(provider)
    async with io._gate.scope_async('session'):
        pending = asyncio.create_task(io.prepare_async(PrepareRequest('session', 'reader')))
        await asyncio.sleep(0)
        assert not pending.done()
        assert provider.prepares == []
    await asyncio.wait_for(pending, 5)
    assert len(provider.prepares) == 1
    await io.release_async('reader', 'session')


@pytest.mark.asyncio
async def test_completed_publication_failure_blocks_prepare_but_still_releases():
    provider = Provider()
    io = SequenceIO(provider)
    staged = object()
    io._state.stage('session', 'writer', staged)
    import omni_flow_data_flow_v2_native as native
    io._state.enqueue_failure('session', native.NativeOperationFailed('publication failed'), PublishRequest('session', 'writer'))
    with pytest.raises(RuntimeError, match='publication failed'):
        await io.prepare_async(PrepareRequest('session', 'reader'))
    assert provider.prepares == []
    with pytest.raises(RuntimeError, match='publication failed'):
        await io.release_async('writer', 'session')
    assert io._state.staged('session', 'writer') is None
