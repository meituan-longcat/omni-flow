"""Native grouped input view ownership and ordering across requests."""
import asyncio
from dataclasses import replace

import pytest
import torch

from omni_flow.data_flow.client.resources import DataFlowV2Resources
from omni_flow.data_flow.client.tmp import DataFlowV2Tmp
from omni_flow.data_flow.client.types import AllocationInfo
from omni_flow.data_flow.tests.native_python import test_native_client as harness


class Resources(DataFlowV2Resources, DataFlowV2Tmp):
    pass


def test_grouped_input_views_preserve_requests_duplicates_and_reject_foreign_owner():
    def configure(config):
        config['pool_domains'] = {'cpu': 'tmp', 'weights': 'weight'}
        config['pools'].append(dict(name='weights', slots=8, page_bytes=32,
                                   storage=dict(medium='host')))

    with harness.fixture(configure=configure) as (client, _):
        resources = Resources(client, {'cpu': {'weight': 'weights', 'tmp': 'cpu'}},
                              model='input-views', revision='1')
        first = client.begin_request('first')
        second = client.begin_request('second')

        async def scenario():
            a = await resources.create_output_async('x', first, (2,), torch.int64, 'cpu')
            b = await resources.create_output_async('x', second, (2,), torch.int64, 'cpu')
            a.copy_(torch.tensor([1, 2]))
            b.copy_(torch.tensor([3, 4]))
            frame = await resources.wrap_output_for_return_async({'a': a, 'b': b})
            groups = await resources.get_real_tensor_async([{'x': frame['b']}, {'x': frame['a']},
                                                            {'x': frame['b']}])
            assert [group['x'].tolist() for group in groups] == [[3, 4], [1, 2], [3, 4]]
            assert groups[0]['x'].data_ptr() == groups[2]['x'].data_ptr()
            # Preserve singleton unwrapping, independent field occurrences,
            # empty groups, opaque values and explicit grouped flattening.
            marker = object()
            singleton = await resources.get_real_tensor_async([{'x': frame['a'], 'opaque': marker}])
            assert singleton['x'].data_ptr() == a.data_ptr() and singleton['opaque'] is marker
            flat = await resources.get_real_tensor_async([{'x': frame['b']}, {'x': frame['a']}], flatten=True)
            assert [value.tolist() for value in flat['x']] == [[3, 4], [1, 2]]
            assert await resources.get_real_tensor_async([]) == []
            assert await resources.get_real_tensor_async([], flatten=True) == {}
            inline = await resources.get_real_tensor_async({'ids': [
                AllocationInfo([2], 'torch.int64', 'cpu', value=[7, 9])]})
            assert inline['ids'].tolist() == [7, 9]
            replicas = await resources.get_real_tensor_async({'x': [
                replace(frame['a'][0], replica_group='one', replica_index=1, device='cuda:1'),
                replace(frame['b'][0], replica_group='one', replica_index=0)]})
            assert replicas['x'].tolist() == [3, 4]
            recursive=[]; recursive.append(recursive)
            with pytest.raises(ValueError, match='nesting'):
                await resources.get_real_tensor_async(recursive)
            recursive.clear()
            source = frame['a'][0].source
            forged = replace(frame['a'][0], source={**source,
                'owner': {**source['owner'], 'id': source['owner']['id'] + 1}})
            with pytest.raises(ValueError, match='cross-owner'):
                await resources.get_real_tensor_async({'valid': frame['b'], 'invalid': [forged]})
            del groups, singleton, flat, inline, replicas, a, b, frame, forged
            await resources.release_tmp_cache_async(first)
            await resources.release_tmp_cache_async(second)
            await resources.close_resources_async()

        asyncio.run(scenario())
