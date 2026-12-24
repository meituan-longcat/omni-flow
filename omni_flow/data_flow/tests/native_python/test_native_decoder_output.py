"""Shared decoder async output adapters over a private real native MM."""
import asyncio
import gc
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(os.environ.get('OMNI_FLOW_SOURCE_DIR', Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(ROOT / 'omni_flow/data_flow/tests/native_python'))
from test_native_resources import Resources
from test_native_grants import configure
import test_native_client as harness
from omni_flow.compute_flow.decoder.audio_decoder.base import AudioDecoderHook
from omni_flow.compute_flow.decoder.audio_decoder.types import AudioDecoderBatch, AudioDecoderResult
from omni_flow.compute_flow.decoder.audio_decoder.omni_role import TtsAudioDecoderRole
from omni_flow.compute_flow.decoder.audio_decoder.role import StreamingAudioDecoderEngine
from omni_flow.utils.native_runtime.asyncio import call_native


class NumericalHook(AudioDecoderHook):
    """Small numerical business body; scheduling and resources stay native."""
    model_family = 'decoder-test'

    def create_state(self, context):
        return {}

    def batch_key(self, chunk, state):
        return tuple(chunk.codes.shape)

    def collate(self, chunks, states):
        return AudioDecoderBatch({'codes': torch.stack([chunk.codes for chunk in chunks])}, len(chunks))

    def decode_batch(self, batch):
        return batch.tensors['codes'] * 2

    def split(self, output, batch):
        return [AudioDecoderResult(row, 24000) for row in output]

    def finalize(self, state):
        return AudioDecoderResult(torch.tensor([99.]), 24000)


@pytest.mark.parametrize('cancel_observer', [False, True])
def test_decoder_default_async_wrap_publishes_real_mm_and_drains(cancel_observer):
    with harness.fixture(configure=configure, metadata_mode='local') as (client, _):
        publication_entered = asyncio.Event()
        acquired = []

        class ObservedResources(Resources):
            async def create_output_async(self, *args, **kwargs):
                # Observe the actual adapter boundary; allocation remains the
                # original native capacity Future, without a fake completion.
                publication_entered.set()
                value = await super().create_output_async(*args, **kwargs)
                acquired.append((value.__data_flow_v2_output_binding__[1], value.shape))
                return value

        client.begin_request('decoder-real-mm', 's')
        resources = ObservedResources(client, {'cpu': {'weight': 'weights', 'tmp': 'cpu'}},
            model='shared-decoder-probe', revision='immutable',
            request_resolver=lambda rid, session=None: client.resolve_request(str(rid), session))
        baseline_owners = harness.call(client, 'health')['tmp_active_owners']
        engine = StreamingAudioDecoderEngine(
            NumericalHook('numerical', device=torch.device('cpu'), dtype=torch.float32), max_wait_ms=0)
        role = object.__new__(TtsAudioDecoderRole)
        role.engine, role.memory_manager = engine, resources
        role.decoder_name, role.replica_epoch = 'numerical', 'epoch'
        meta = SimpleNamespace(session_id='s', gc_id='decoder-real-mm', meta={})
        params = {'audio_codes': torch.tensor([[1, 2]]), 'sequence_no': 0,
                  'generation_id': 'g', 'is_final': True}

        async def scenario():
            occupied = None
            holder = 'decoder-occupied'
            client.begin_request(holder)
            stream = role.decode(meta, params)
            task = frame = wire = tensor = None
            try:
                if cancel_observer:
                    occupied = await Resources.create_output_async(resources, 'occupied', holder,
                        (512,), torch.uint8, 'cpu')
                    occupied.fill_(17)
                    await resources.finish_output_async('occupied', holder, 'cpu')
                task = asyncio.create_task(stream.__anext__())
                await asyncio.wait_for(publication_entered.wait(), 3)
                if cancel_observer:
                    assert not task.done()
                    assert acquired == []
                    await asyncio.sleep(.03)
                    backpressure = harness.call(client, 'health')
                    assert backpressure['tmp_used_bytes'] == 512
                    assert backpressure['allocation_scheduler']['statuses'].get('waiting_capacity') == 1
                    task.cancel()
                    for _ in range(3):
                        await asyncio.sleep(0)
                        assert not task.done(), 'observer escaped a pending native allocation'
                    assert acquired == []
                    occupied = None
                    gc.collect()
                    await resources.release_tmp_cache_async(holder)
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 3)
                    assert len(acquired) == 1
                    await resources.finish_output_async(acquired[0][0], 'decoder-real-mm', 'cpu', 's')
                    # The original generator continuation copied PCM after
                    # the allocation receipt, despite observer cancellation.
                    tensor = resources.get_output(acquired[0][0], 'decoder-real-mm', 'cpu', 's')
                    torch.testing.assert_close(tensor, torch.tensor([2., 4., 99.]))
                    del tensor
                else:
                    frame = await asyncio.wait_for(task, 3)
                    torch.testing.assert_close(frame['audio_parts'], torch.tensor([2., 4., 99.]))
                    assert frame['decoder_finish'] is True
                    assert frame['sample_rate'] == 24000
                    wire = await resources.wrap_output_for_return_async(frame)
                    assert wire['audio_parts'][0].source is not None
                    del frame, wire
                assert len(acquired) == 1
                assert len(engine.states) == 0
            finally:
                occupied = None
                gc.collect()
                await resources.release_tmp_cache_async(holder)
                if task is not None and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                await stream.aclose()
                task = frame = wire = tensor = None
                gc.collect()
                for name, _ in acquired:
                    await resources.finish_output_async(name, 'decoder-real-mm', 'cpu', 's')
                await resources.release_tmp_cache_async('decoder-real-mm', 's')
                for name, session in ((holder, None), ('decoder-real-mm', 's')):
                    await call_native(client.end_request_named_async,
                        harness.native.NativeCompletionPort, name=name, session=session)
                before_close = harness.call(client, 'health')
                assert before_close['tmp_used_bytes'] == 0
                assert before_close['allocation_scheduler']['active_bytes'] == 0
                assert before_close['allocation_scheduler']['statuses'].get('waiting_capacity', 0) == 0
                # Input/read-view caches belong to the original resource
                # facade. Join that owner as well, rather than treating tensor
                # GC or the absence of allocated bytes as its physical fence.
                await resources.close_resources_async()

        try:
            asyncio.run(scenario())
            health = harness.call(client, 'health')
            assert health['tmp_used_bytes'] == 0
            # This registry counts live client OwnerIds, not request buffers.
            # The fixture client remains open until after these fence checks.
            assert health['tmp_active_owners'] == baseline_owners
            assert health['allocation_scheduler']['statuses'].get('waiting_capacity', 0) == 0
            assert health['allocation_scheduler']['native_events'] == 0
            assert health['allocation_scheduler']['active_bytes'] == 0
        finally:
            completion = engine.close_async()
            completion.wait(3)
            engine.scheduler.require_confirmed()
            resources.close_resources()
        assert harness.call(client, 'health')['tmp_used_bytes'] == 0
