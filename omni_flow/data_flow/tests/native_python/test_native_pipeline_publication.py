"""One original request publication joins all partitioned resource components."""
import asyncio
import json

import pytest
import test_native_client as base
from test_native_forward_handoff import make_parent, native_call


@pytest.mark.parametrize('history', [False])
@pytest.mark.parametrize('after_worker_close', [False, True])
def test_request_publication_covers_all_components_and_waits_for_last_rank(history, after_worker_close):
    pools = ['publication-a', 'publication-b']
    def configure(config):
        config['metadata_domain'] = 'publication-fence'
        for pool in pools:
            config['pools'].append(dict(name=pool, slots=16, page_bytes=32, storage=dict(medium='host')))
            config.setdefault('pool_domains', {})[pool] = 'global'
    kv = dict(resource='state', component='data', pool=None, rank=None,
              components=[dict(component='data', pool=pool, rank=dict(rank=rank, component=0))
                          for rank, pool in enumerate(pools)])
    with base.kv_fixture(configure=configure) as (client, config):
        if history:
            lease, slots = make_parent(client, 'publication', kv_config=kv)
        else:
            request = client.begin_request('publication', 'publication')
            lease = client.kv_sequence_prepare(json.dumps(kv), request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.summary_json)['assignment']['private_slots']
        page_ids = json.loads(lease.summary_json)["content_page_ids"][:1] if history else [123]
        owner = client.forward_producer_guard(lease, slots, pools[0])
        async def scenario():
            await native_call(owner, 'prepare')
            authority = lease.export_forward()
            workers = [client.forward_worker_guard(authority, owner.ticket_json,
                owner.capabilities_json, [pool], rank=rank, ordinal=0, host=True,
                sequence_has_history=history, import_lease=not history or rank == 0)
                for rank, pool in enumerate(pools)]
            templates = await native_call(owner, 'completion_templates')
            assert templates == await native_call(owner, 'completion_templates')
            for worker in workers:
                await native_call(worker, 'prepare')
                worker.bind_completion_templates(0, templates)
            assert workers[0].publication_delegate
            assert not workers[1].publication_delegate
            ticket, descriptor, canonical = workers[0].completion_plan(0, len(slots))
            assert canonical == slots
            assert workers[1].completion_plan(0, len(slots)) == (ticket, descriptor, canonical)
            plan = json.loads(descriptor)
            assert plan['parent_operation'] == workers[0].producer.operation
            assert {item['participant']['rank'] for item in plan['ranks']} == {0, 1}
            workers[0].submit_publication_completion(descriptor, None)
            async def close_workers():
                original = workers[0].producer
                for worker in workers:
                    worker.record_completion(None)
                    await native_call(worker, 'wait_completion')
                for worker in workers:
                    await native_call(worker, 'close')
            if after_worker_close:
                workers[1].submit_publication_completion(descriptor, None)
                await close_workers()
            # Import only the wire ticket at the original master lease. No
            # worker Python producer/view needs to survive terminal cleanup.
            imported = lease.import_producer(ticket)
            if history:
                future = await native_call(lease, 'publish', history_start=2,
                    kv_start=0, kv_end=2, inputs={}, producers=[imported], slots=slots)
            else:
                future = lease.publish_complete_queued([imported], slots, page_ids)
            waiting = asyncio.create_task(native_call(future, 'result', timeout=None))
            if not after_worker_close:
                await asyncio.sleep(.02)
                assert not waiting.done(), 'publication escaped the last rank completion fence'
                workers[1].submit_publication_completion(descriptor, None)
            await asyncio.wait_for(waiting, 5)
            if not after_worker_close:
                await close_workers()
            # Master retires the original parent only after its child pages.
            assert not owner.defer_private_retirement(ticket), 'child ticket cannot retire its parent'
            assert owner.defer_private_retirement(owner.ticket_json)
            assert owner.defer_private_retirement(owner.ticket_json)
            await native_call(owner, 'close')
            await native_call(lease, 'close')
            await native_call(client, 'end_request_named', name='publication', session='publication', cancel=False)
        asyncio.run(asyncio.wait_for(scenario(), 15))
        assert base.call(client, 'health')['global_private_quarantined_pages'] == 0
