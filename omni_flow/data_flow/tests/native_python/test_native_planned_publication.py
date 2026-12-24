"""Planned publication with host/CUDA payload checks and native worker guards."""
import asyncio
import json
import os

import pytest
import test_native_client as base
from test_native_forward_handoff import native_call


async def _until(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(.005)
    await asyncio.wait_for(poll(), 5)


@pytest.mark.parametrize('outcome', ['success', 'cancel', 'cancel_after_admission', 'observation_error', 'failure', 'cancel_ack_error'])
def test_held_activation_joins_compute_without_waiting_for_page_publication(outcome):
    """A real blocked publication RPC must not pin the next held activation."""
    import threading
    history = False

    entered, release = threading.Event(), threading.Event()
    observation_recovered = threading.Event()
    cancel_ack_rejected = threading.Event()
    pool, name = 'held-publication', 'held-publication'
    admitted = outcome in ('cancel_after_admission', 'observation_error')
    cancelled = outcome == 'cancel' or admitted
    child_operation = None

    def configure(config):
        config.update(metadata_domain=name, io_timeout_ms=10000)
        config['pools'].append(dict(name=pool, slots=16, page_bytes=32,
                                    storage=dict(medium='host')))
        config.setdefault('pool_domains', {})[pool] = 'global'

    def submitting(request):
        return request.get('method') == 'transfer' and request['request'].get('operation') == 'submit_publication_fence_v1'

    def block(request):
        if submitting(request):
            entered.set()
            assert release.wait(10), 'test did not release the original publication RPC'

    def before(request):
        if not admitted:
            block(request)

    def after(request, response):
        if admitted and submitting(request):
            block(request)
        if (outcome == 'observation_error' and not observation_recovered.is_set()
                and request.get('method') == 'observe_operations'
                and child_operation in request['operations']):
            # Even a typed cancellation of the RPC is not a terminal child receipt.
            return dict(status='error', kind='cancelled', message='observation cancelled')
        if (outcome == 'cancel_ack_error' and not observation_recovered.is_set()
                and request.get('method') == 'transfer'
                and request['request'].get('operation') == 'cancel_request'):
            cancel_ack_rejected.set()
            return dict(status='error', kind='invalid', message='injected lost cancellation acknowledgement')

    def reject(request):
        if outcome in ('failure', 'cancel_ack_error') and submitting(request):
            return dict(status='error', kind='invalid', message='injected held publication failure')

    kv = dict(resource='state', component='data', pool=None, rank=None,
              components=[dict(component='data', pool=pool, rank=dict(rank=0, component=0))])
    with base.kv_fixture(configure=configure, metadata_mode='local') as (client, config):
        with base.rpc_barrier_proxy(config['socket'], before, reply_override=reject, after_response=after,
                observe=outcome == 'observation_error', data_and_control=outcome == 'cancel_ack_error') as endpoint:
            worker = base.native.Client(endpoint)

            async def scenario():
                nonlocal child_operation
                request = await native_call(client, 'begin_request', name=name, session=name)
                lease = await native_call(client, 'kv_static_prepare', request=request,
                    config_json=json.dumps(kv), page_size=2,
                    intent_json='{"read_page_ids":[],"cow_source_page_id":null,"private_pages":2}')
                lease = await native_call(lease, 'finish_alloc', prefix_len=0)
                slots = json.loads(lease.summary_json)['assignment']['private_slots']
                owner = client.forward_producer_guard(lease, slots, pool)
                await native_call(owner, 'prepare')
                guard = worker.forward_worker_guard(lease.export_forward(), owner.ticket_json,
                    owner.capabilities_json, [pool], rank=0, ordinal=0, host=True,
                    sequence_has_history=history, import_lease=True)
                await native_call(guard, 'prepare')
                guard.prepare_checkpoints()
                guard.bind_span(0, 2, slots)
                guard.retain()
                first = guard.begin_activation(0)
                guard.bind_stream(None)
                producer, descriptor = guard.publication.plan(slots[:1], None, guard.producer.operation)
                guard.submit_publication_completion(descriptor, None)
                await _until(entered.is_set)
                first.record_checkpoint(2, None)
                await asyncio.wait_for(native_call(first, 'wait_checkpoint'), 1)
                assert guard.cursor == 2 and not release.is_set()
                # The very same native owner can run its next disjoint range
                # before publication admission/completion, without new grants.
                second = guard.begin_activation(2)
                guard.bind_stream(None)
                second.record_checkpoint(4, None)
                await asyncio.wait_for(native_call(second, 'wait_checkpoint'), 1)
                assert guard.cursor == 4 and all(not grant.closed for grant in guard.grants)
                guard.record_completion(None)
                if outcome == 'success':
                    finish = native_call(guard, 'close')
                else:
                    row = dict(compute=[], batches=[], waits=[(guard, False)], activations=[],
                               checkpoints=[], private=[], claims=[], capabilities=[], closes=[guard])
                    finish = native_call(worker, 'finish_compute_borrows', rows=[row])
                closing = asyncio.create_task(finish)
                await asyncio.sleep(.03)
                assert not closing.done(), 'final close bypassed in-flight publication IO'
                if cancelled:
                    plan = json.loads(descriptor)
                    child_operation = plan['producer_operation']
                    base.call(client, 'transfer', request=dict(operation='cancel_request',
                        owner=plan['owner'], request=plan['request']))
                if outcome == 'success':
                    sealing = asyncio.create_task(native_call(producer, 'finish_private'))
                    await asyncio.sleep(.03)
                    assert not sealing.done(), 'private seal bypassed original publication admission'
                release.set()
                if outcome == 'success':
                    receipt = await asyncio.wait_for(sealing, 5)
                    await native_call(receipt, 'result', timeout=None)
                    await asyncio.wait_for(closing, 5)
                    assert all(grant.closed for grant in guard.grants)
                    receipt = await native_call(owner.producer, 'finish_private')
                    await native_call(receipt, 'result', timeout=None)
                    await native_call(owner, 'close')
                else:
                    def assert_original_failure(error):
                        assert isinstance(error, ExceptionGroup)
                        if outcome == 'observation_error':
                            assert error.subgroup(base.native.NativeCancelled) is not None
                        else:
                            assert error.subgroup(lambda cause: isinstance(cause, ValueError)
                                and 'injected held publication failure' in str(cause)) is not None
                    expected = base.native.NativeCancelled if outcome in ('cancel', 'cancel_after_admission') else ExceptionGroup
                    [(errors, publication_cancelled, publication_errors)] = await asyncio.wait_for(closing, 5)
                    if outcome == 'cancel_ack_error':
                        assert cancel_ack_rejected.is_set(), 'cancellation fault was not injected'
                    if outcome in ('observation_error', 'cancel_ack_error'):
                        assert all(not grant.closed for grant in guard.grants), 'RPC failure cannot retire original grants'
                        observation_recovered.set()
                    for _ in range(2):
                        with pytest.raises(expected) as closed:
                            await native_call(guard, 'close')
                        if outcome in ('observation_error', 'failure', 'cancel_ack_error'):
                            assert_original_failure(closed.value)
                    assert all(grant.closed for grant in guard.grants), 'confirmed drain must release original grants despite logical failure'
                    assert publication_errors == []
                    if outcome in ('cancel', 'cancel_after_admission'):
                        assert publication_cancelled and not errors
                        await native_call(guard, 'drain_writer', close=True)
                        await native_call(producer, 'cancel_and_drain')
                    else:
                        assert not publication_cancelled and len(errors) == 1
                        assert_original_failure(errors[0])
                    await native_call(owner, 'close', cancel=True)
                await native_call(lease, 'close')
                await native_call(client, 'end_request_named', name=name, session=name, cancel=outcome != 'success')
                assert base.call(client, 'health')['global_private_quarantined_pages'] == 0

            try:
                asyncio.run(asyncio.wait_for(scenario(), 20))
            finally:
                release.set()
                worker.close()


@pytest.mark.parametrize('device', [False, True], ids=['host', 'cuda'])
def test_local_plan_controller_first_and_exact_multi_rank_replay(device):
    history = False
    if device and os.environ.get('HANDOFF_TEST_CUDA') != '1':
        pytest.skip('explicit CUDA run')
    stream = None
    if device:
        import torch
        stream = torch.cuda.current_stream(0).cuda_stream
    pools = ['planned-a', 'planned-b']

    def configure(config):
        config['metadata_domain'] = 'planned-publication'
        for pool in pools:
            config['pools'].append(dict(name=pool, slots=16, page_bytes=32,
                                       storage=dict(medium='device', ordinal=0) if device else dict(medium='host')))
            config.setdefault('pool_domains', {})[pool] = 'global'

    kv = dict(resource='state', component='data', pool=None, rank=None,
              components=[dict(component='data', pool=pool,
                               rank=dict(rank=rank, component=0))
                          for rank, pool in enumerate(pools)])
    with base.kv_fixture(configure=configure) as (client, config):
        request = client.begin_request('planned', 'planned')
        lease = client.kv_sequence_prepare(json.dumps(kv), request,
            '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
        slots = json.loads(lease.summary_json)['assignment']['private_slots']
        owner = client.forward_producer_guard(lease, slots, pools[0])
        mappings = ([] if history else [client.map_pool(request, client.next_id(), pool, ordinal=0)
                                      for pool in pools])
        calls = []
        with base.rpc_barrier_proxy(config['socket'], calls.append) as endpoint:
            remote = base.native.Client(endpoint)

            async def scenario():
                await native_call(owner, 'prepare')
                workers = [remote.forward_worker_guard(
                    lease.export_forward(), owner.ticket_json, owner.capabilities_json,
                    [pool], rank=rank, ordinal=0, host=not device,
                    sequence_has_history=history, import_lease=not history or rank == 0)
                    for rank, pool in enumerate(pools)]
                for rank, worker in enumerate(workers):
                    await native_call(worker, 'prepare')
                    if not history:
                        worker.bind_stream(stream)
                        import torch
                        view = torch.utils.dlpack.from_dlpack(
                            mappings[rank].dlpack('{"dtype":"u8","shape":[16,32]}'))
                        for slot in worker.prepared_slots:
                            view[slot].copy_(torch.arange(32, dtype=torch.uint8, device=view.device) + rank * 64)
                        del view
                calls.clear()
                producer, descriptor = workers[0].publication.plan(
                    slots, None, workers[0].producer.operation)
                assert calls == [], 'local planning performed metadata RPC'
                # The compute boundary is mandatory and medium-specific;
                # host callers cannot silently supply or default a CUDA stream.
                with pytest.raises(TypeError):
                    workers[0].submit_publication_completion(descriptor)
                if not device:
                    with pytest.raises(ValueError, match='host publication requires None'):
                        workers[0].submit_publication_completion(descriptor, 0)
                plan = json.loads(descriptor)
                assert plan['producer_operation'] != plan['parent_operation']
                assert plan['parent_operation'] == workers[0].producer.operation
                assert {row['participant']['rank'] for row in plan['ranks']} == {0, 1}

                def submissions():
                    admitted = []
                    for call in list(calls):
                        if call.get('method') != 'transfer':
                            continue
                        body = call.get('request', {})
                        if body.get('operation') == 'submit_publication_fence_v1':
                            admitted.append(body)
                        # History combines the same exact child admission with
                        # its seal/joint publication. Count and validate that
                        # wire declaration without requiring a redundant RPC.
                        for child in body.get('admissions', []):
                            admitted.append(dict(operation='submit_publication_fence_v1',
                                owner=body['owner'], request=body['request'], **child))
                    return admitted

                # The controller starts sealing before either rank submits its
                # completion. Its planned ticket must admit the identical child.
                future = workers[0].publication.publish_prefill(
                    2, 0, 2, [producer], slots, json.loads(lease.summary_json)["content_page_ids"][:1] if history else [123])
                waiting = asyncio.create_task(native_call(future, 'result', timeout=None))
                await _until(lambda: len(submissions()) >= 1)
                assert not waiting.done()
                workers[0].submit_publication_completion(descriptor, stream)
                await _until(lambda: len(submissions()) >= 2)
                workers[0].record_completion(stream)
                await native_call(workers[0], 'wait_completion')
                assert not waiting.done(), 'publication escaped the second rank fence'

                # Replay while the child is admitted and its last rank is still
                # pending; changing even staging policy must reject that op ID.
                body = dict(plan, operation='submit_publication_fence_v1')
                base.call(client, 'transfer', request=body)
                changed = dict(body, request_staging=not body['request_staging'])
                with pytest.raises(Exception):
                    base.call(client, 'transfer', request=changed)
                assert not waiting.done()

                workers[1].submit_publication_completion(descriptor, stream)
                workers[1].record_completion(stream)
                await native_call(workers[1], 'wait_completion')
                await asyncio.wait_for(waiting, 5)
                async def verify_published_prefix():
                    reader = await native_call(client, 'begin_request', name='reader', session='reader')
                    matched = await native_call(client, 'kv_static_prepare',
                        config_json=json.dumps(kv), request=reader,
                        intent_json=json.dumps(dict(read_page_ids=[123], cow_source_page_id=None,
                                                    private_pages=0)), page_size=2)
                    assert json.loads(matched.summary_json)['kv_hit_len'] == 2
                    for rank, pool in enumerate(pools):
                        assert base.call(client, 'read', resource='state', component='data',
                                         page_id=123, pool=pool)['bytes'] == list(range(rank * 64, rank * 64 + 32))
                    await native_call(client, 'end_request_named', name='reader', session='reader', cancel=False)
                if not history:
                    await verify_published_prefix()
                assert len(submissions()) >= 3
                assert all({key: row[key] for key in plan} == plan
                           for row in submissions())
                private = await native_call(workers[0].producer, 'finish_private')
                await native_call(private, 'result', timeout=None)
                for worker in workers:
                    await native_call(worker, 'close')
                await native_call(owner, 'close')
                await native_call(lease, 'close')
                await native_call(client, 'end_request_named',
                                  name='planned', session='planned', cancel=False)
                if not history:
                    await verify_published_prefix()

            try:
                asyncio.run(asyncio.wait_for(scenario(), 20))
            finally:
                for mapping in mappings:
                    mapping.close()
                remote.close()
        assert base.call(client, 'health')['global_private_quarantined_pages'] == 0


@pytest.mark.parametrize('failure', [False, True], ids=['cancel-during-rpc', 'rank-submit-failure'])
def test_pending_publication_drains_real_rpc_and_preserves_failure(failure):
    import threading

    pools = ['drain-a', 'drain-b']
    entered, release = threading.Event(), threading.Event()

    def configure(config):
        config.update(metadata_domain='planned-drain', io_timeout_ms=10000)
        for pool in pools:
            config['pools'].append(dict(name=pool, slots=16, page_bytes=32,
                                       storage=dict(medium='host')))
            config.setdefault('pool_domains', {})[pool] = 'global'

    def is_submit(request):
        return request.get('request', {}).get('operation') == 'submit_publication_fence_v1'

    def block(request):
        if is_submit(request):
            entered.set()
            assert release.wait(10), 'test failed to release publication RPC'

    def reject(request):
        if failure and is_submit(request):
            return dict(status='error', kind='invalid', message='injected rank publication failure')

    kv = dict(resource='state', component='data', pool=None, rank=None,
              components=[dict(component='data', pool=pool, rank=dict(rank=rank, component=0))
                          for rank, pool in enumerate(pools)])
    with base.kv_fixture(configure=configure) as (client, config):
        request = client.begin_request('planned-drain', 'planned-drain')
        lease = client.kv_sequence_prepare(json.dumps(kv), request,
            '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
        slots = json.loads(lease.summary_json)['assignment']['private_slots']
        owner = client.forward_producer_guard(lease, slots, pools[0])
        with base.rpc_barrier_proxy(config['socket'], block, reply_override=reject) as endpoint:
            remote = base.native.Client(endpoint)

            async def scenario():
                await native_call(owner, 'prepare')
                workers = [transport.forward_worker_guard(
                    lease.export_forward(), owner.ticket_json, owner.capabilities_json,
                    [pool], rank=rank, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                    for rank, (transport, pool) in enumerate(zip([client, remote], pools))]
                for worker in workers:
                    await native_call(worker, 'prepare')
                producer, descriptor = workers[0].publication.plan(
                    slots, None, workers[0].producer.operation)
                plan = json.loads(descriptor)
                future = workers[0].publication.publish_prefill(2, 0, 2, [producer], slots,
                    [123])
                published = asyncio.create_task(native_call(future, 'result', timeout=None))
                workers[0].submit_publication_completion(descriptor, None)
                workers[0].record_completion(None)
                await native_call(workers[0], 'wait_completion')

                workers[1].submit_publication_completion(descriptor, None)
                # Ordinary compute-thread work executes while the actual MM
                # request is held; the native submit cannot join that RPC.
                marker = sum(range(100))
                assert marker == 4950
                await _until(entered.is_set)
                workers[1].record_completion(None)
                drained = asyncio.create_task(native_call(workers[1], 'wait_completion'))
                if not failure:
                    base.call(client, 'transfer', request=dict(
                        operation='cancel_request', owner=plan['owner'], request=plan['request']))
                closing = asyncio.create_task(native_call(owner, 'close', cancel=True)) if not failure else None
                await asyncio.sleep(.03)
                assert not drained.done(), 'worker drain bypassed in-flight publication RPC'
                if closing is not None:
                    assert not closing.done(), 'owner released a live worker grant on cancellation'
                else:
                    assert not published.done(), 'missing rank was acknowledged successfully'
                release.set()
                with pytest.raises(Exception) as caught:
                    await asyncio.wait_for(drained, 5)
                if failure:
                    assert isinstance(caught.value, ExceptionGroup)
                    assert caught.value.subgroup(lambda error: isinstance(error, ValueError)
                        and 'injected rank publication failure' in str(error)) is not None
                with pytest.raises(Exception):
                    await asyncio.wait_for(published, 5)
                # Failure receipts remain visible after physical draining; a
                # repeated close must not silently turn the failure into success.
                with pytest.raises(Exception):
                    await native_call(workers[1], 'close')
                if closing is None:
                    closing = asyncio.create_task(native_call(owner, 'close', cancel=True))
                await asyncio.wait_for(closing, 5)
                await native_call(workers[0], 'close')
                await native_call(lease, 'close')
                await native_call(client, 'end_request_named', name='planned-drain',
                                  session='planned-drain', cancel=True)

            try:
                asyncio.run(asyncio.wait_for(scenario(), 20))
            finally:
                release.set()
                remote.close()
        assert base.call(client, 'health')['global_private_quarantined_pages'] == 0
