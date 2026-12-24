"""Shared Python registration projects DP membership into the real Rust owner."""
from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
import argparse
import asyncio
import gc
import json
from pathlib import Path
from threading import RLock
from contextlib import ExitStack

import test_native_client as h


def main(library, daemon):
    import torch
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
    from omni_flow.utils.native_runtime.asyncio import call_native
    h.native = h.load_extension(library)
    h.daemon_binary = daemon

    async def invoke(owner, method, **kwargs):
        return await call_native(getattr(owner, method + '_async'),
                                 h.native.NativeCompletionPort, **kwargs)

    with ExitStack() as stack:
        # Distinct physical Host managers model two placement domains. Two
        # declarations for the same canonical tensor on one Host pool would
        # alias that pool, not create independent physical replicas.
        peers = [stack.enter_context(h.fixture())[0] for _ in range(2)]
        managers, views, manifests = [], [], []
        try:
            # One-time model registration may be synchronous. Requests below
            # use native owned Futures for allocation, close and retirement.
            for participant, peer in enumerate(peers):
                manager = object.__new__(NativeDataFlowManager)
                manager._native_client = peer
                manager._native_cuda_streams = None
                manager.model, manager.revision = 'registered-dp', 'r'
                manager._equivalents, manager._mm_ordinals = {}, {}
                manager._models, manager._model_tensors = {}, {}
                manager._model_lock = RLock()
                manager._restored_model_manifests, manager.model_manifests, manager.config = {}, {}, {}
                manager.configure_model_layout(1, [['0']], replica_participants=[participant])
                managers.append(manager)
                view, _ = manager.alloc_global_params('kv_cache', resource_group=dict(group_id='full', kind='token_pages', same_slots=True), sub_names_list=[['k']],
                    page_count=4, page_size=4, mid_shape=[1], slice_names_list=[['0']],
                    post_shape=[2], dtype=torch.uint8, device='cpu', first_n_token_for_dummy_output=4)
                views.append(view)
                manager.global_params_final_handle()
                manifests.append(manager.model_manifests['kv_cache'])
            assert [row['rank'] for row in manifests] == [0, 0]
            assert [row['replica']['participants'] for row in manifests] == [[0], [1]]
            async def scenario():
                for participant, peer in enumerate(peers):
                    selected = KvResourceProjection.select_replica_manifests(manifests, [participant])
                    kv, page_size, _ = KvResourceProjection.kv_config_from_manifests(selected)
                    assert page_size == 4
                    request = peer.begin_request('replica', str(participant))
                    lease = await invoke(peer, 'kv_sequence_prepare', config_json=json.dumps(kv),
                        request=request, intent_json=json.dumps(dict(read_page_ids=[],
                            cow_source_page_id=None, private_pages=1)), allow_prefix_miss=False)
                    assert set(json.loads(lease.pool_slots_json)) == {
                        row['pool'] for row in manifests[participant]['components']}
                    group = json.loads(lease.forward_groups_json)[0]
                    selected_pool = group['components'][0]['pool']
                    assert selected_pool in json.loads(lease.pool_slots_json)
                    producer = peer.forward_producer_guard(lease, group['slots'], selected_pool)
                    await invoke(producer, 'prepare')
                    assert producer.ticket_json
                    await invoke(producer, 'close', cancel=True)
                    await invoke(lease, 'close')
                    await invoke(peer, 'end_request_named', name='replica',
                                 session=str(participant), cancel=True)
            asyncio.run(scenario())
        finally:
            view = None
            views.clear()
            gc.collect()
            for manager in managers:
                for handles in manager._model_tensors.values():
                    for handle in handles:
                        handle.close()
                for model in manager._models.values():
                    model.close()
    print('NATIVE_SHARED_REPLICA_REGISTRATION_PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    main(args.library, args.daemon)
