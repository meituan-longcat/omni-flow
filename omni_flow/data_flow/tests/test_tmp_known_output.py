"""Output identity contracts against the real native MM and async SDK."""
import asyncio
import json

import pytest
import torch

from omni_flow.data_flow.client.resources import DataFlowV2Resources, _tensor
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
from omni_flow.data_flow.tests.native_python import test_native_client as harness


class Resources(DataFlowV2Resources, DataFlowV2Tmp):
    pass


@pytest.fixture
def native_resources():
    def configure(config):
        config['pool_domains'] = {'cpu': 'tmp', 'weights': 'weight'}
        config['tmp']['max_cache_entries'] = 8
        config['pools'].append(dict(name='weights', slots=8, page_bytes=32,
                                   storage=dict(medium='host')))

    with harness.fixture(configure=configure) as (client, _):
        resources = Resources(client, {'cpu': dict(weight='weights', tmp='cpu')},
                              model='output-identity', revision='v1')
        try:
            yield client, resources
        finally:
            resources.close_resources()


def test_cached_alias_exports_its_current_request_not_an_equal_address(native_resources):
    client, resources = native_resources
    producer = client.begin_request('producer')
    consumer = client.begin_request('consumer')

    async def scenario():
        original = await resources.create_output_async('cached-audio', producer, (2,), torch.int64, 'cpu')
        original.copy_(torch.tensor([1, 2]))
        await resources.publish_output_async('cached-audio', producer, 'cpu', 'audio-key')
        value, status = await resources.create_output_async('cached-audio', consumer, None, None,
                                                            'cpu', cache_key='audio-key', query_only=True)
        assert status.cache_hit
        assert value.data_ptr() == original.data_ptr()
        wrapped = await resources.wrap_output_for_return_async({'audio': value})
        source = wrapped['audio'][0].source
        assert source['request'] == consumer and source['request'] != producer
        assert source['view']['shape'] == [2]
        assert value.tolist() == [1, 2]
        del original, value, wrapped
        await resources.release_tmp_cache_async(consumer)
        await resources.release_tmp_cache_async(producer)

    asyncio.run(scenario())


@pytest.mark.parametrize("offset", [0, 128])
def test_resource_tensor_retains_its_exact_output_binding(offset):
    class Resource:
        spec_json = json.dumps({'dtype': 'i64', 'offset': offset})

        def dlpack(self):
            return torch.arange(2, dtype=torch.int64)

    tensor = _tensor(Resource(), output_binding=(7, 'audio'))
    assert tensor.__data_flow_v2_output_binding__ == (7, 'audio', tensor.data_ptr(), offset)


async def check_packed_cache_view(client, resources, padding_bytes):
    from omni_flow.compute_flow.encoder.cache import read_tensor_bundle

    producer = client.begin_request('bundle-producer')
    consumer = client.begin_request('bundle-consumer')
    # Native outputs have separate allocations even when created in a batch.
    # Use a real packed cache allocation and retain its nonzero subview offset.
    storage = await resources.create_output_async('cached-bundle', producer,
        (4 + padding_bytes // 8,), torch.int64, 'cpu')
    storage[-4:].copy_(torch.tensor([11, 22, 33, 44]))
    await resources.publish_output_async('cached-bundle', producer, 'cpu', 'bundle-key')
    cached, status = await resources.create_output_async('cached-bundle', consumer, None, None,
                                                         'cpu', cache_key='bundle-key', query_only=True)
    assert status.cache_hit and cached.data_ptr() == storage.data_ptr()
    bundle = read_tensor_bundle(cached, {'outputs': {'bundle': {
        'dtype': 'torch.int64', 'offset': padding_bytes, 'nbytes': 32, 'shape': [4],
    }}})['bundle']
    assert bundle.__data_flow_v2_output_binding__[3] == padding_bytes
    manifest = {'outputs': {'audio': {
        'dtype': 'torch.int64', 'offset': 8, 'nbytes': 16, 'shape': [2],
    }}}
    value = read_tensor_bundle(bundle, manifest)['audio']
    wrapped = await resources.wrap_output_for_return_async({'audio': value})
    source = wrapped['audio'][0].source
    assert source['request'] == consumer and source['request'] != producer
    assert source['view']['offset'] == padding_bytes + 8
    assert source['view']['shape'] == [2]
    assert value.tolist() == [22, 33]
    del value, bundle, cached, storage, wrapped
    await resources.release_tmp_cache_async(consumer)
    await resources.release_tmp_cache_async(producer)


def test_packed_cache_view_exports_current_request_and_byte_offset(native_resources):
    asyncio.run(check_packed_cache_view(*native_resources, padding_bytes=0))


def test_packed_cache_view_keeps_nonzero_native_allocation_offset(native_resources):
    asyncio.run(check_packed_cache_view(*native_resources, padding_bytes=128))


def test_cache_hit_is_tagged_with_the_querying_request(native_resources):
    client, resources = native_resources
    producer = client.begin_request('cache-producer')
    consumer = client.begin_request('cache-consumer')

    async def scenario():
        original = await resources.create_output_async('audio', producer, (1,), torch.float32, 'cpu')
        original.fill_(7)
        await resources.publish_output_async('audio', producer, 'cpu', 'cache-key')
        value, status = await resources.create_output_async('audio', consumer, (1,), torch.float32,
                                                            'cpu', cache_key='cache-key')
        assert value.__cache_hit__ and status.cache_hit
        request, name, _, _ = value.__data_flow_v2_output_binding__
        assert request == consumer and request != producer
        # Native cache aliases have distinct allocation-qualified names.
        wrapped = await resources.wrap_output_for_return_async({'audio': value})
        assert wrapped['audio'][0].source['request'] == consumer
        assert wrapped['audio'][0].source['name'] == name
        assert value.tolist() == [7]
        del original, value, wrapped
        await resources.release_tmp_cache_async(consumer)
        await resources.release_tmp_cache_async(producer)

    asyncio.run(scenario())
