"""Packed Compute Flow outputs against real native leases and device fences."""
import asyncio
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.encoder.packed_output import pack_output_frames_async
from omni_flow.data_flow.client.resources import DataFlowV2Resources
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
from omni_flow.data_flow.tests.native_python import test_native_client as harness


class Resources(DataFlowV2Resources, DataFlowV2Tmp):
    pass


def configure(config):
    config['pool_domains'] = {'cpu': 'tmp', 'weights': 'weight'}
    config['pools'].append(dict(name='weights', slots=8, page_bytes=32,
                               storage=dict(medium='host')))
    for pool in config['pools']:
        if pool['name'] == 'gpu':
            config['pool_domains']['gpu'] = 'tmp'


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('prewrapped', [False, True])
def test_shared_storage_survives_producer_and_sibling_release(device, prewrapped):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')

    async def run():
        with harness.fixture(device=device.startswith('cuda'), configure=configure) as (client, _):
            resources = Resources(client, {device: dict(weight='weights', tmp='gpu' if device.startswith('cuda') else 'cpu')},
                                  model='packed-output-contract', revision='v1')
            batch = client.begin_request('batch')
            members = [client.begin_request(f'member-{index}', f'session-{index}') for index in range(2)]
            original = [dict(x=torch.arange(3, device=device, dtype=torch.float32)),
                        dict(x=torch.arange(3, 8, device=device, dtype=torch.float32).reshape(1, 5))]
            packed = await pack_output_frames_async(resources, batch, original)
            assert packed[0]['x'].untyped_storage().data_ptr() == packed[1]['x'].untyped_storage().data_ptr()
            values = dict(enumerate(packed))
            if prewrapped:
                values = {
                    index: await resources.wrap_output_for_return_async(frame) for index, frame in values.items()}
                values[0]['x'][0].aux = {'preserve': 1}
            mapping = {index: (SimpleNamespace(request_key=SimpleNamespace(gc_id=request, session_id=None)), {})
                       for index, request in enumerate(members)}
            frames = await resources.handoff_batch_outputs_async(batch, mapping, values)
            assert frames[0]['x'][0].source['request'] == members[0]
            assert frames[1]['x'][0].source['request'] == members[1]
            assert frames[0]['x'][0].source['allocation'] == frames[1]['x'][0].source['allocation']
            assert frames[1]['x'][0].source['view']['offset'] == 12
            if prewrapped:
                assert frames[0]['x'][0].aux == {'preserve': 1}
            del packed, values
            await resources.release_tmp_cache_async(batch)
            first = await resources.get_real_tensor_async(frames[0])
            assert first['x'].cpu().tolist() == [0, 1, 2]
            del first
            await resources.release_tmp_cache_async(members[0])
            client.cancel_request(members[0])
            second = await resources.get_real_tensor_async(frames[1])
            assert second['x'].cpu().tolist() == [[3, 4, 5, 6, 7]]
            del second, frames
            await resources.release_tmp_cache_async(members[1])
            assert harness.call(client, 'health')['tmp_used_bytes'] == 0
            resources.close_resources()
    asyncio.run(run())


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_partial_copy_failure_drains_before_batch_release(device, monkeypatch):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    real_cat = torch.cat
    calls = []

    def fail_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('injected second dtype copy failure')
        return real_cat(*args, **kwargs)

    async def run():
        with harness.fixture(device=device.startswith('cuda'), configure=configure) as (client, _):
            resources = Resources(client, {device: dict(weight='weights', tmp='gpu' if device.startswith('cuda') else 'cpu')},
                                  model='packed-output-failure', revision='v1')
            batch = client.begin_request('failed-batch')
            frames = [dict(x=torch.arange(3, dtype=torch.float32, device=device),
                           y=torch.arange(2, dtype=torch.int64, device=device))]
            monkeypatch.setattr(torch, 'cat', fail_second)
            with pytest.raises(RuntimeError, match='injected second dtype'):
                await pack_output_frames_async(resources, batch, frames)
            await resources.release_tmp_cache_async(batch)
            assert harness.call(client, 'health')['tmp_used_bytes'] == 0
            resources.close_resources()
    asyncio.run(run())


def test_cancelled_member_preflights_handoff_and_reclaims_batch():
    async def run():
        with harness.fixture(configure=configure) as (client, _):
            resources = Resources(client, {'cpu': dict(weight='weights', tmp='cpu')},
                                  model='packed-cancel', revision='v1')
            batch = client.begin_request('cancel-batch')
            members = [client.begin_request(f'cancel-member-{i}') for i in range(2)]
            packed = await pack_output_frames_async(resources, batch,
                [dict(x=torch.arange(3)), dict(x=torch.arange(3, 6))])
            mapping = {i: (SimpleNamespace(request_key=SimpleNamespace(gc_id=request, session_id=None)), {})
                       for i, request in enumerate(members)}
            client.cancel_request(members[0])
            with pytest.raises(Exception):
                await resources.handoff_batch_outputs_async(batch, mapping, dict(enumerate(packed)))
            del packed
            await resources.release_tmp_cache_async(batch)
            await resources.release_tmp_cache_async(members[1])
            assert harness.call(client, 'health')['tmp_used_bytes'] == 0
            resources.close_resources()
    asyncio.run(run())


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_empty_slice_preserves_offset_without_pointer_underflow(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    async def run():
        with harness.fixture(device=device.startswith('cuda'), configure=configure) as (client, _):
            resources = Resources(client, {device: dict(weight='weights', tmp='gpu' if device.startswith('cuda') else 'cpu')},
                                  model='empty-packed-output', revision='v1')
            batch = client.begin_request('empty-batch')
            members = [client.begin_request(f'empty-member-{i}') for i in range(2)]
            packed = await pack_output_frames_async(resources, batch,
                [dict(x=torch.ones(3, 2, device=device)), dict(x=torch.empty(0, 2, device=device))])
            mapping = {i: (SimpleNamespace(request_key=SimpleNamespace(gc_id=request, session_id=None)), {})
                       for i, request in enumerate(members)}
            frames = await resources.handoff_batch_outputs_async(batch, mapping, dict(enumerate(packed)))
            assert frames[1]['x'][0].source['view']['offset'] == 24
            del packed
            await resources.release_tmp_cache_async(batch)
            actual = await resources.get_real_tensor_async(frames[1])
            assert actual['x'].shape == (0, 2)
            del actual, frames
            from omni_flow.utils.native_runtime.asyncio import call_native
            for index, member in enumerate(members):
                await resources.release_tmp_cache_async(member)
                await call_native(client.end_request_named_async, harness.native.NativeCompletionPort,
                                  name=f'empty-member-{index}')
            assert harness.call(client, 'health')['tmp_used_bytes'] == 0
            resources.close_resources()
    asyncio.run(run())


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_audio_reference_tensors_and_inline_values_share_batch_contract(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from omni_flow.compute_flow.encoder.audio_encoder.base import AudioEncoderResult, AudioReferenceArtifact
    from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole

    async def run():
        with harness.fixture(device=device.startswith('cuda'), configure=configure) as (client, _):
            pools = {'cpu': dict(weight='weights', tmp='cpu')}
            if device.startswith('cuda'):
                pools[device] = dict(weight='weights', tmp='gpu')
            resources = Resources(client, pools, model='mixed-output-contract', revision='v1')
            role = BatchedAudioEncoderRole.__new__(BatchedAudioEncoderRole)
            role.memory_manager = resources
            role.output_name = 'embedding'
            batch = client.begin_request('mixed-batch')
            members = [client.begin_request(f'mixed-{i}') for i in range(2)]
            pending = [(None, AudioEncoderResult(
                embedding=torch.arange(i + 2, device=device, dtype=torch.float32), token_count=i + 2,
                reference_artifact=AudioReferenceArtifact(
                    tensors={'length': torch.tensor([i + 2], dtype=torch.int64)}, kind='layout')),
                False) for i in range(2)]
            packed = await role._pack_batch_results_async(batch, pending)
            assert set(packed) == {0, 1}  # Real artifact outputs must enter packing.
            assert set(packed[0]) == {'embedding', 'length'}
            assert packed[0]['embedding'].untyped_storage().data_ptr() == packed[1]['embedding'].untyped_storage().data_ptr()
            assert packed[0]['length'].untyped_storage().data_ptr() == packed[1]['length'].untyped_storage().data_ptr()
            metadata = {'codec': 'example', 'shape': [2, 3], 'nested': {'ok': True}, 'optional': None}
            mixed = await pack_output_frames_async(resources, batch, [dict(meta=metadata), dict(meta=metadata)])
            assert mixed[0]['meta'] is metadata and mixed[1]['meta'] is metadata
            for i in packed:
                packed[i].update(mixed[i])
            mapping = {i: (SimpleNamespace(request_key=SimpleNamespace(gc_id=request, session_id=None)), {})
                       for i, request in enumerate(members)}
            published = await resources.handoff_batch_outputs_async(batch, mapping, packed)
            assert published[0]['meta'][0].source is None
            assert not published[0]['meta'][0].is_tensor
            del packed, mixed, pending
            await resources.release_tmp_cache_async(batch)
            for i, request in enumerate(members):
                decoded = await resources.get_real_tensor_async(published[i])
                assert decoded['embedding'].cpu().tolist() == list(range(i + 2))
                assert decoded['length'].tolist() == [i + 2]
                assert decoded['meta'] == metadata
                del decoded
                await resources.release_tmp_cache_async(request)
                client.cancel_request(request)
            del published
            assert harness.call(client, 'health')['tmp_used_bytes'] == 0
            resources.close_resources()
    asyncio.run(run())


def test_inline_only_frames_do_not_allocate_tensor_storage():
    async def run():
        frames = [dict(label='a', probability=.5, details={'ok': True}), dict(label=None, count=3)]
        result = await pack_output_frames_async(SimpleNamespace(), 0, frames)
        assert result == frames
        assert result[0]['details'] is frames[0]['details']
    asyncio.run(run())


def test_audio_publication_override_is_not_bypassed():
    from omni_flow.compute_flow.encoder.audio_encoder.base import AudioReferenceArtifact
    from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole
    role = BatchedAudioEncoderRole.__new__(BatchedAudioEncoderRole)
    role.output_name = 'embedding'
    result = AudioReferenceArtifact(tensors={'length': torch.tensor([1])})
    assert role._batch_result_output_frame(result) == result.tensors
    async def custom_reference(*args):
        return None
    role._publish_reference_async = custom_reference
    assert role._batch_result_output_frame(result) is None


def test_generated_async_adapter_survives_serialization_without_accepting_override():
    import ray.cloudpickle as cloudpickle
    from types import MethodType
    from omni_flow.compute_flow.encoder.audio_encoder.base import AudioReferenceArtifact
    from omni_flow.compute_flow.encoder.audio_encoder.role import BatchedAudioEncoderRole
    from omni_flow.compute_flow.utils.resource_program import is_default_resource_program_async
    from omni_flow.utils.native_runtime.hook_adapters import async_implementation
    role = BatchedAudioEncoderRole.__new__(BatchedAudioEncoderRole)
    role.output_name = 'embedding'
    for name in ('_publish_tensor', '_publish_reference', '_wrap_result'):
        original = getattr(BatchedAudioEncoderRole, name)
        copied = cloudpickle.loads(cloudpickle.dumps(original.asynchronous))
        assert copied is not original.asynchronous
        assert is_default_resource_program_async(copied, original)
        setattr(role, name + '_async', MethodType(copied, role))
    artifact = AudioReferenceArtifact(tensors={'length': torch.tensor([1])})
    assert role._batch_result_output_frame(artifact) is not None
    @async_implementation(BatchedAudioEncoderRole._publish_reference)
    async def custom(self, *args):
        return {'custom': True}
    role._publish_reference_async = MethodType(custom, role)
    assert not is_default_resource_program_async(role._publish_reference_async, BatchedAudioEncoderRole._publish_reference)
    assert role._batch_result_output_frame(artifact) is None


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_held_request_idle_cleanup_retires_unmapped_handoff_aliases(device):
    if device.startswith('cuda') and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    def small_outputs(config):
        configure(config)
        config['tmp']['max_outputs_per_owner'] = 8
    async def run():
        with harness.fixture(device=device.startswith('cuda'), configure=small_outputs) as (client, _):
            resources = Resources(client, {device: dict(weight='weights', tmp='gpu' if device.startswith('cuda') else 'cpu')},
                                  model='held-handoff', revision='v1')
            members = [client.begin_request(f'held-{i}') for i in range(2)]
            mapping = {i: (SimpleNamespace(request_key=SimpleNamespace(gc_id=request, session_id=None)), {})
                       for i, request in enumerate(members)}
            for turn in range(20):
                batch = client.begin_request(f'held-batch-{turn}')
                inputs = [dict(x=torch.tensor([turn, i], device=device, dtype=torch.float32),
                               length=torch.tensor([2], device=device, dtype=torch.int64)) for i in range(2)]
                packed = await pack_output_frames_async(resources, batch, inputs)
                frames = await resources.handoff_batch_outputs_async(batch, mapping, dict(enumerate(packed)))
                del packed
                await resources.release_tmp_cache_async(batch)
                # No source-side tensor mapping: this reproduces remote graph
                # consumption followed by the existing producer idle fence.
                for request in members:
                    await resources.release_tmp_cache_async(request)
                del frames
                assert harness.call(client, 'health')['tmp_used_bytes'] == 0
                client.end_request_named(f'held-batch-{turn}')
            for i in range(2):
                client.end_request_named(f'held-{i}')
            resources.close_resources()
    asyncio.run(run())


@pytest.mark.parametrize('source_device,target_device', [('cpu', 'cpu'), ('cuda:0', 'cuda:0'), ('cpu', 'cuda:0')])
def test_unmapped_materialized_inputs_retire_at_idle(source_device, target_device):
    cuda = 'cuda:0' in (source_device, target_device)
    if cuda and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    async def run():
        with harness.fixture(device=cuda, configure=configure) as (client, _):
            pools = {'cpu': dict(weight='weights', tmp='cpu')}
            if cuda:
                pools['cuda:0'] = dict(weight='weights', tmp='gpu')
            resources = Resources(client, pools, model='unmapped-input', revision='v1')
            target = client.begin_request('held-input-target')
            for turn in range(20):
                source = client.begin_request(f'input-source-{turn}')
                packed = await pack_output_frames_async(resources, source,
                    [dict(x=torch.tensor([turn, 1], device=source_device))])
                wire = await resources.wrap_output_for_return_async(packed[0])
                wire['duplicate'] = wire['x']
                copied = await resources.copy_output_to_input_async(target, None, wire,
                    {'x': target_device, 'duplicate': target_device}, managed_cleanup=True)
                assert copied['x'][0].source['allocation'] == copied['duplicate'][0].source['allocation']
                del packed, wire, copied
                await resources.release_tmp_cache_async(source)
                await resources.release_tmp_cache_async(target)
                assert harness.call(client, 'health')['tmp_used_bytes'] == 0
                client.end_request_named(f'input-source-{turn}')
            client.end_request_named('held-input-target')
            resources.close_resources()
    asyncio.run(run())


def test_unmapped_inline_gpu_inputs_retire_at_idle():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    from omni_flow.data_flow.client.types import AllocationInfo
    async def run():
        with harness.fixture(device=True, configure=configure) as (client, _):
            resources = Resources(client, {'cpu': dict(weight='weights', tmp='cpu'),
                'cuda:0': dict(weight='weights', tmp='gpu')}, model='inline-input', revision='v1')
            target = client.begin_request('held-inline-target')
            for turn in range(20):
                copied = await resources.copy_output_to_input_async(target, None,
                    {'x': [AllocationInfo([2], 'torch.int64', 'cpu', value=[turn, 1])]},
                    {'x': 'accelerator'}, managed_cleanup=True)
                assert copied['x'][0].source is not None
                del copied
                await resources.release_tmp_cache_async(target)
                assert harness.call(client, 'health')['tmp_used_bytes'] == 0
            client.end_request_named('held-inline-target')
            resources.close_resources()
    asyncio.run(run())
