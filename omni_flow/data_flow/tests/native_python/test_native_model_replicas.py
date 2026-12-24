"""Actual two-device model replicas reuse canonical resource and native grants."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import argparse
import asyncio
import gc
import json
import test_native_client as h


def main(library, daemon):
    import torch
    from omni_flow.utils.native_runtime.asyncio import call_native
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    h.native = h.load_extension(library)
    h.daemon_binary = daemon
    if torch.cuda.device_count() < 2:
        raise RuntimeError('two physical CUDA devices required for replica placement proof')
    def configure(config):
        # Each CUDA pool retains native host staging lanes as well as its tiny data.
        config['max_host_bytes'] = 128 * 1024**2
        config['registration']['max_pools'] = 16
    with h.fixture(configure=configure) as (client, service):
        peers = [client, h.native.Client(service['socket'])]
        models, handles, manifests = [], [], []
        resource = dict(name='replica', parameter='replica-kv', revision='r', schema='u8',
                        layout='kv', components=[])
        layout = dict(version=2, sub_axes=[['k']], slice_axes=[['0']],
                      tensor=dict(page_size=4, mid_shape=[], post_shape=[2], dtype='u8',
                                  dummy_prefix_rows=4, sliding_window=None), codec=dict(kind='l1_block'))
        async def invoke(owner, method, **kwargs):
            return await call_native(getattr(owner, method + '_async'), h.native.NativeCompletionPort, **kwargs)
        async def scenario():
            for ordinal, peer in enumerate(peers):
                model = peer.model_pools(json.dumps(dict(resource=resource,
                    data_parallel_rank=ordinal,
                    replica=dict(participants=[ordinal]))))
                models.append(model)
                handle = await invoke(model, 'add_component', config_json=json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False),
                    layout=layout, canonical_layout=layout, page_count=4, device=ordinal)))
                handles.append(handle)
                manifests.append(json.loads(await invoke(model, 'seal')))
                await invoke(model, 'activate', streams_json=h.initialization_streams(force_cuda=True))
            assert manifests[0]['resource'] == manifests[1]['resource']
            assert handles[0].pool != handles[1].pool
            assert [m['replica']['participants'] for m in manifests] == [[0], [1]]
            assert [m['data_parallel_rank'] for m in manifests] == [0, 1]
            discovered = json.loads(client.call_json(json.dumps(dict(method='describe_models',
                parameter='replica-kv', revision='r'))))['models']  # startup-only discovery
            assert len(discovered) == 2
            leases = []
            for ordinal, manifest in enumerate(manifests):
                config, page_size, participants = KvResourceProjection.kv_config_from_manifests(
                    KvResourceProjection.select_replica_manifests(discovered, [ordinal]))
                assert page_size == 4 and len(participants) == 1
                request = peers[ordinal].begin_request('replica-forward', f'replica-{ordinal}')
                lease = await invoke(peers[ordinal], 'kv_sequence_prepare',
                    config_json=json.dumps(config), request=request,
                    intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=4)),
                    allow_prefix_miss=False)
                selected = json.loads(lease.pool_slots_json)
                assert set(selected) == {handles[ordinal].pool}, selected
                leases.append(lease)
            # Both DP inventories can be fully held at once in the same MM.
            # Freeing DP0 must not release DP1's live physical capabilities.
            for ordinal, lease in enumerate(leases):
                await invoke(lease, 'close')
                await invoke(peers[ordinal], 'end_request_named', name='replica-forward',
                             session=f'replica-{ordinal}', cancel=True)
                health = json.loads(await invoke(client, 'call_json', request='{"method":"health"}'))
                assert health['global_private_reserved_pages'] == (4 if ordinal == 0 else 0)
            handles.clear()
            gc.collect()
            for index, model in enumerate(models):
                await invoke(model, 'retire')
                await invoke(model, 'close', streams_json='{}')  # no exported views or private padding
                remaining = json.loads(await invoke(client, 'call_json', request=json.dumps(dict(
                    method='describe_models', parameter='replica-kv', revision='r'))))['models']
                assert [row['data_parallel_rank'] for row in remaining] == ([1] if index == 0 else [])
            peers[1].close()
            # Interleaving rank zero from two replicas used to make the global
            # TP merge resolver mistake these for one complete (duplicate-rank)
            # group. Both physical replicas share canonical page identity.
            sharded, shard_handles = [], []
            canonical = dict(layout, slice_axes=[["0", "1"]])
            for replica in range(2):
                for rank in range(2):
                    local = dict(layout, slice_axes=[[str(rank)]])
                    model = client.model_pools(json.dumps(dict(resource=dict(resource,
                        name='sharded', parameter='sharded-replica-kv'), tp_size=2,
                        data_parallel_rank=replica,
                        replica=dict(participants=[replica * 2, replica * 2 + 1]))))
                    sharded.append(model)
                    shard_handles.append(await invoke(model, 'add_component', config_json=json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False),
                        layout=local, canonical_layout=canonical, page_count=4, device=replica))))
            declarations = [[json.loads(sharded[replica * 2 + rank].declaration_json(rank))
                             for rank in range(2)] for replica in range(2)]
            sharded_manifests = []
            for replica, rank in ((0,0), (1,0), (0,1), (1,1)):
                sharded_manifests.append(json.loads(await invoke(sharded[replica * 2 + rank],
                    'seal', rank=rank, coverage_json=json.dumps(declarations[replica]))))
            for members in ([0,1], [2,3]):
                selected = KvResourceProjection.select_replica_manifests(sharded_manifests, members)
                assert [entry['rank'] for entry in selected] == [0,1]
                assert {entry['components'][0]['device'] for entry in selected} == {members[0] // 2}
            shard_handles.clear()
            gc.collect()
            for model in sharded:
                await invoke(model, 'close', streams_json='{}')
        asyncio.run(scenario())
    print('NATIVE_TWO_DEVICE_REPLICA_SELECTION_PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', required=True)
    parser.add_argument('--daemon', required=True)
    args = parser.parse_args()
    main(args.library, args.daemon)
