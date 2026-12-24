"""Real imported writer/serving ownership; rejected descriptors perform no IO."""
import argparse
import asyncio
import json
from pathlib import Path
import unittest
import test_native_client as h
import test_native_forward_handoff as handoff
from omni_flow.utils.native_runtime.asyncio import call_native, await_native


class RequestLanding(unittest.TestCase):
    def test_imported_writer_rejects_resource_mismatch_and_releases_admission(self):
        for history in (False,):
            with self.subTest(history=history), h.kv_fixture(configure=lambda config: config.update(metadata_domain="request-landing")) as (client, config):
                serving = client.begin_request('serving', 'revision')
                request = client.begin_request('landing', 'landing')
                parent = client.kv_sequence_prepare(json.dumps(dict(resource='state', component='data',
                    pool='cpu', rank=None, components=[])), request,
                    json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2)))
                slots = json.loads(parent.summary_json)['assignment']['private_slots']
                producer = client.forward_producer_guard(parent, slots, 'cpu')
                worker = h.native.Client(config['socket'])
                async def call(obj, method, **kw):
                    result = await call_native(getattr(obj, method + '_async'), h.native.NativeCompletionPort, **kw)
                    return json.loads(result) if isinstance(result, str) else result
                async def run():
                    await call(client, 'register_serving', request=serving,
                               declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                    await call(producer, 'prepare')
                    guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                        producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                        sequence_has_history=history, import_lease=True)
                    await call(guard, 'prepare')
                    resource = next(item for item in config['resources'] if item['name'] == 'state')
                    # This deliberately invalid source must fail registry validation,
                    # before a materializer or a transfer can consume it.
                    descriptor = dict(component_index=0, canonical_position=0, position_space='writable',
                        byte_offset=0, byte_length=32,
                        page=dict(parameter=resource['parameter'], revision='unregistered-revision',
                                  schema=resource['schema'], component='data', page_id=0),
                        sources=[dict(id='invalid', provider='invalid', epoch='1', layout='invalid',
                                      generation='1', slot='0', bytes='32', state='ready')])
                    with self.assertRaisesRegex(Exception, 'source identity differs'):
                        await await_native(guard.submit_landing(json.dumps([descriptor]), serving, 1))
                    status = await call(client, 'serving_status', request=serving)
                    self.assertEqual(status['active_activations'], 0)
                    # The worker's owner differs from the parent; a draining parent
                    # declaration must reject another imported-lease admission.
                    await call(client, 'begin_serving_drain', request=serving, epoch=1, update_operation=1)
                    with self.assertRaises(h.native.NativeBusy):
                        await await_native(guard.submit_landing(json.dumps([descriptor]), serving, 1))
                    guard.record_completion(None)
                    await call(guard, 'close')
                    receipt = await call(producer.producer, 'finish_private')
                    await call(receipt, 'result', timeout=None)
                    await call(producer, 'close')
                    await call(parent, 'close')
                    await call(client, 'end_request_named', name='landing', session='landing')
                    await call(client, 'end_request_named', name='serving', session='revision')
                try:
                    asyncio.run(asyncio.wait_for(run(), 15))
                finally:
                    worker.close()

    def test_published_source_lands_in_original_full_pool_via_owned_future(self):
        self._transfer(False)

    def test_remote_published_source_reshards_into_original_host_writer(self):
        self._transfer(False, reshard=True)

    @unittest.skipUnless(__import__('os').environ.get('LANDING_TEST_CUDA') == '1', 'explicit CUDA run')
    def test_remote_published_source_reshards_into_original_cuda_writer(self):
        self._transfer(False, reshard=True, device=0)

    def test_registered_management_master_is_derived_from_original_target_pools(self):
        self._transfer(True, remote_master=True, managed=True)

    def test_published_master_dispatch_copies_into_original_writer(self):
        for managed in (False, True):
            with self.subTest(managed=managed):
                self._transfer(False, remote_master=True, managed=managed)

    def test_published_master_dispatch_reshards_into_original_host_writer(self):
        self._transfer(False, remote_master=True, reshard=True)

    @unittest.skipUnless(__import__('os').environ.get('LANDING_TEST_CUDA') == '1', 'explicit CUDA run')
    def test_published_master_dispatch_reshards_into_original_cuda_writer(self):
        self._transfer(False, remote_master=True, reshard=True, device=0)

    def test_remote_master_capability_copies_into_original_writer(self):
        self._transfer(True, remote_master=True)

    @unittest.skipUnless(__import__('os').environ.get('LANDING_TEST_CUDA') == '1', 'explicit CUDA run')
    def test_cuda_remote_master_capability_copies_into_original_writer(self):
        self._transfer(True, worker_source=True, device=0, remote_master=True)

    def test_frozen_private_source_preserves_owner_and_authenticates_registration(self):
        self._transfer(True)

    def test_frozen_graph_reshards_into_original_host_writer(self):
        self._transfer(True, reshard=True)

    @unittest.skipUnless(__import__('os').environ.get('LANDING_TEST_CUDA') == '1', 'explicit CUDA run')
    def test_frozen_graph_reshards_into_original_cuda_writer(self):
        self._transfer(True, reshard=True, worker_source=True, device=0)

    def test_retained_read_source_uses_same_typed_export_and_landing(self):
        self._transfer(True, worker_source=True, retained=True)

    def test_malformed_accepted_source_reply_cancels_and_drains_original_job(self):
        for corruption in ('operation', 'schema'):
            with self.subTest(corruption=corruption):
                self._transfer(True, worker_source=True, corrupt_source_reply=corruption)

    def test_frozen_source_batches_more_than_256_component_rows(self):
        self._transfer(True, pages=129, component_count=2)

    def test_frozen_source_preserves_component_jobs_across_multiple_waves(self):
        self._transfer(True, pages=257, component_count=2, worker_source=True)

    def test_worker_guard_freezes_original_compute_fence(self):
        self._transfer(True, worker_source=True)

    def test_opaque_worker_source_freezes_complete_original_components(self):
        self._transfer(True, pages=3, component_count=2, worker_source=True, opaque=True)

    @unittest.skipUnless(__import__('os').environ.get('LANDING_TEST_CUDA') == '1', 'explicit CUDA run')
    def test_cuda_worker_source_lands_with_real_stream_fences(self):
        self._transfer(True, pages=3, component_count=2, worker_source=True, device=0)

    @unittest.skipUnless(__import__('os').environ.get('LANDING_TEST_CUDA') == '1', 'explicit CUDA run')
    def test_cuda_source_batches_progress_with_bounded_staging(self):
        self._transfer(True, pages=129, component_count=2, worker_source=True, device=0)

    def test_frozen_source_cancel_returns_retired_receipts(self):
        self._transfer(True, worker_source=True, cancel_source=True)

    def test_worker_close_retains_sources_after_export_handle_is_dropped(self):
        self._transfer(True, pages=3, component_count=2, worker_source=True,
                       cancel_source=True, drop_source_handle=True)

    def test_late_source_prepare_failure_drains_unexported_earlier_batch(self):
        self._transfer(True, pages=256, worker_source=True, invalid_source_tail=True)

    def test_second_source_submission_failure_retires_first_actual_job(self):
        self._transfer(True, pages=129, component_count=2, worker_source=True,
                       reject_second_source=True)

    def _transfer(self, frozen, pages=1, component_count=1, worker_source=False, device=None, cancel_source=False, opaque=False, invalid_source_tail=False, reject_second_source=False, drop_source_handle=False, remote_master=False, managed=False, reshard=False, corrupt_source_reply=False, retained=False):
        import os
        import socket
        import redis
        import torch
        library = os.environ.get('OMNI_FLOW_V2_TRANSFER_LIBRARY')
        if not library:
            self.skipTest('explicit real TransferEngine library required')
        secret = 'DFV2_LANDING_SDK_SECRET'
        previous = os.environ.get(secret)
        os.environ[secret] = 'native-landing-sdk-test-secret-0000000000000000'
        def port():
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', 0))
                return probe.getsockname()[1]
        configured_endpoints = 0
        def configure(config):
            nonlocal configured_endpoints
            configured_endpoints += 1
            config.update(endpoint=f'127.0.0.1:{port()}', namespace='native-landing-sdk',
                          metadata_domain='native-landing-sdk')
            config['transport'] = dict(kind='mooncake', library=library, host='127.0.0.1',
                                      port=port(), protocol='tcp', timeout_ms=5000)
            config['remote'] = dict(bind=config['endpoint'], namespace=config['namespace'],
                token_env=secret, allowed_peers=['127.0.0.1'], max_connections=8, handshake_ms=2000)
            config['pools'][0]['slots'] = 1
            if device is not None or reshard:
                # Source can prepare only the first 256-row export at a time.
                # The receiver owns its complete landing staging reservation.
                staging_slots = max(8, min(256, pages * component_count)
                    if configured_endpoints == 1 else pages * component_count)
                config['pools'].append(dict(name='pd-staging', slots=staging_slots, page_bytes=64,
                    storage=dict(medium='host', pinned=True)))
                config['remote']['staging_pool'] = 'pd-staging'
            # Read the actual synchronous publication descriptor, not the
            # eventually synchronized best-effort directory representation.
            config['matching'] = dict()
        model_handles = {}
        def model(client, permute=False):
            resource = dict(name='landing-model', parameter='landing-kv', revision='v1',
                            schema='bytes32', layout='full', components=[])
            pools = client.model_pools(json.dumps(dict(resource=resource)))
            layout = dict(version=2, sub_axes=[['kv']], slice_axes=[['head']],
                tensor=dict(page_size=32, mid_shape=[], post_shape=[], dtype='u8',
                            dummy_prefix_rows=0, sliding_window=None), codec=dict(kind='l1_block'))
            handles = []
            for index in range(component_count):
                canonical = dict(layout, sub_axes=[[f'kv{index}']])
                if reshard:
                    canonical = dict(canonical, slice_axes=[['h0', 'h1']],
                        tensor=dict(canonical['tensor'], page_size=16))
                current = dict(canonical, slice_axes=[['h1', 'h0']]) if permute else canonical
                handles.append(pools.add_component(json.dumps(dict(resource_group=dict(group_id='full', kind='token_pages', same_slots=False), layout=current, canonical_layout=canonical,
                                                        page_count=pages + int(retained and configured_endpoints == 1), device=device))))
            model_handles[id(pools)] = handles
            return pools, handles[0], json.loads(h.seal_model(pools))
        def kv_config(manifest):
            components = manifest['components']
            return dict(resource=manifest['resource']['name'], component=components[0]['component'],
                pool=components[0]['pool'], rank=None,
                components=[dict(component=c['component'],pool=c['pool'],rank=dict(rank=manifest['rank'],component=i)) for i,c in enumerate(components)],
                )
        try:
            with h.kv_fixture(configure=configure) as (source, source_config):
                # Real startup registration/publication; source descriptor below
                # is read verbatim from this private Redis, never fabricated.
                source_model, source_handle, source_manifest = model(source)
                resource = source_manifest['resource']
                component = source_manifest['components'][0]['component']
                redis_url = h.fixture_redis_url(source_config)
                async def call(obj, method, **kw):
                    value = await call_native(getattr(obj, method + '_async'), h.native.NativeCompletionPort, **kw)
                    return json.loads(value) if isinstance(value, str) else value
                if frozen:
                    async def freeze():
                        if retained:
                            # Registered slot groups must be populated through
                            # their original writer/publication, not raw pool IO.
                            seed_request = source.begin_request('prefix-seed', 'source')
                            seed = await call(source, 'kv_sequence_prepare', config_json=json.dumps(kv_config(source_manifest)),
                                request=seed_request, intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1)))
                            seed_slots = json.loads(seed.summary_json)['assignment']['private_slots']
                            seed_rows = await call(source, 'prepare_forward', operations=[(seed,seed_slots,None,None)],
                                host=True, request_scope=True, attach=True)
                            for handle in model_handles[id(source_model)]:
                                tensor = torch.utils.dlpack.from_dlpack(handle.dlpack())
                                tensor.fill_(73)
                                del tensor
                            seed_producers, seed_grants = seed_rows[0]
                            for grant in seed_grants:
                                await call(grant, 'close')
                            publication = seed.publish_complete_queued(seed_producers, seed_slots, [91])
                            await call(publication, 'result', timeout=None)
                            await call(seed, 'close')
                            await call(source, 'end_request_named', name='prefix-seed', session='source')
                        from contextlib import ExitStack
                        with ExitStack() as source_context:
                            serving = source.begin_request('frozen-serving', 'revision')
                            request = source.begin_request('frozen-source', 'source')
                            await call(source, 'register_serving', request=serving,
                                declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                            lease = await call(source, 'kv_sequence_prepare', config_json=json.dumps(kv_config(source_manifest)),
                                request=request, intent_json=json.dumps(dict(read_page_ids=[91] if retained else [],cow_source_page_id=None,private_pages=pages)))
                            slots = json.loads(lease.summary_json)['assignment']['private_slots']
                            rows = await call(source, 'prepare_forward', operations=[(lease,slots,None,None)],
                                host=device is None, request_scope=True, attach=not worker_source)
                            parents, parent_grants = rows[0]
                            def fill_source():
                                if retained:
                                    return  # Immutable prefix was initialized before acquiring its reader.
                                for handle in model_handles[id(source_model)]:
                                    values = torch.utils.dlpack.from_dlpack(handle.dlpack())
                                    if reshard:
                                        values.copy_(torch.arange(values.numel(), dtype=values.dtype, device=values.device).reshape(values.shape))
                                    else:
                                        values.fill_(73)
                                    del values
                            if worker_source:
                                source_socket = source_config['socket']
                                attempted = []
                                if reject_second_source:
                                    def reject(request):
                                        if request.get('request', {}).get('operation') == 'submit_frozen_remote_source_v1':
                                            attempted.append(request)
                                            if len(attempted) == 2:
                                                return dict(status='error', kind='invalid',
                                                            message='injected second source rejection')
                                    source_socket = source_context.enter_context(h.rpc_barrier_proxy(
                                        source_socket, lambda request: None, reply_override=reject))
                                if corrupt_source_reply:
                                    def corrupt(request, reply):
                                        if request.get('request', {}).get('operation') == 'submit_frozen_remote_source_v1':
                                            self.assertEqual(reply['status'], 'ok')
                                            if corrupt_source_reply == 'schema':
                                                reply['data']['components'][0]['layout'] = {}
                                            else:
                                                reply['data']['operation'] += 1
                                            attempted.append(request)
                                            return reply
                                    source_socket = source_context.enter_context(h.rpc_barrier_proxy(
                                        source_socket, lambda request: None, after_response=corrupt))
                                source_worker = h.native.Client(source_socket)
                                guard = source_worker.forward_worker_guard(lease.export_forward(), parents[0].ticket_json,
                                    parents[0].capabilities_json, [c['pool'] for c in source_manifest['components']],
                                    rank=0, ordinal=device or 0, host=device is None, sequence_has_history=False, import_lease=True)
                                await call(guard, 'prepare')
                                if device is not None:
                                    guard.bind_stream(torch.cuda.current_stream(device).cuda_stream)
                                fill_source()
                                if invalid_source_tail or reject_second_source or corrupt_source_reply:
                                    # The first 256 original slots create a real
                                    # unexported source. The second child is invalid;
                                    # cleanup must not require a nonexistent receiver.
                                    rejected = slots + [max(slots) + 1] if invalid_source_tail else slots
                                    expected_error = 'slot' if invalid_source_tail else ('missing field' if corrupt_source_reply == 'schema'
                                                     else 'original operation' if corrupt_source_reply else 'injected second source rejection')
                                    with self.assertRaisesRegex(Exception, expected_error):
                                        await await_native(guard.submit_prepare_frozen_source(rejected, serving, 1))
                                    if reject_second_source or corrupt_source_reply:
                                        self.assertEqual(len(attempted), 1 if corrupt_source_reply else 2)
                                    status = await call(source, 'serving_status', request=serving)
                                    self.assertTrue(status['admission_open'])
                                    # The cancelled first source is physically
                                    # drained, but its original request still owns
                                    # the unsuccessful operation's ledger entry.
                                    self.assertEqual(status['active_activations'], 1)
                                    self.assertEqual(len(status['activations']), 1)
                                    self.assertEqual(status['activations'][0]['request'], request)
                                    await call(guard, 'close')
                                    await call(lease, 'close')
                                    await call(source, 'end_request_named', name='frozen-source', session='source', cancel=True)
                                    retired = await call(source, 'serving_status', request=serving)
                                    self.assertEqual(retired['active_activations'], 0)
                                    self.assertEqual(retired['activations'], [])
                                    self.assertTrue(retired['drained'])
                                    await call(source, 'end_request_named', name='frozen-serving', session='revision')
                                    source_worker.close()
                                    return None, None, None, [], request, serving
                                exported = await await_native(guard.submit_prepare_retained_source([0],serving,1) if retained
                                                              else guard.submit_prepare_frozen_source(slots,serving,1))
                                parent_grants = [guard]
                            else:
                                fill_source()
                                rows = await call(source, 'prepare_activation_fences', operations=[(lease,slots,None,None)],
                                    parents=[parents[0].operation], serving_request=serving,epoch=1,host=True)
                                children, grants = rows[0]
                                for value in parents + parent_grants + children + grants:
                                    if isinstance(value, BaseException): raise value
                                for grant in grants: await call(grant,'close')
                                exported = await call(children[0], 'prepare_frozen_source',serving_request=serving,epoch=1,allow_device=False)
                            self.assertEqual((await call(source,'serving_status',request=serving))['active_activations'],component_count*((pages+255)//256))
                            return exported, lease, parents[0], parent_grants, request, serving
                    exported, source_lease, source_parent, source_grants, source_request, source_serving = asyncio.run(asyncio.wait_for(freeze(),20))
                    if invalid_source_tail or reject_second_source or corrupt_source_reply:
                        self.assertEqual(h.call(source, 'health')['global_private_reserved_pages'], 0)
                        for handle in model_handles[id(source_model)]: handle.close()
                        asyncio.run(call(source_model, 'close'))
                        return
                    descriptors = json.loads(exported.descriptor_json)['sources']
                    self.assertEqual(len(descriptors),component_count*((pages+255)//256))
                    for descriptor in descriptors:
                        rows = descriptor['ranges']
                        self.assertEqual(len({(r['participant']['rank'], r['participant']['component'], r['branch']) for r in rows}), 1)
                else:
                    h.call(source, 'initialize', resource=resource['name'], component=component,
                           page_id=91, pool='cpu', bytes=list(range(32)) if reshard else [37] * 32)
                    metadata = redis.Redis.from_url(h.fixture_redis_url(source_config), decode_responses=True)
                    keys = list(metadata.scan_iter(match='*:page:*'))
                    self.assertEqual(len(keys), 1)
                    fields = ('provider', 'epoch', 'layout', 'generation', 'bytes', 'state', 'slot')
                    published = []
                    stored_rows = metadata.hgetall(keys[0])
                    self.assertIn(stored_rows.pop("__ledger"), ("0", "1"))
                    prefix = keys[0].split(":page:", 1)[0]
                    catalog = metadata.hgetall(f"{prefix}:replicas")
                    import base64
                    for identity, value in stored_rows.items():
                        stored = json.loads(value)
                        full_id = catalog.get(identity, identity)
                        if len(stored) == len(fields):
                            published.append(dict(zip(fields, stored), id=full_id))
                        else:
                            self.assertIn(len(stored), (3, 4))
                            padded = full_id + "=" * (-len(full_id) % 4)
                            key_obj = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
                            generation, byte_len = stored[0], stored[1]
                            state, slot = (stored[2], stored[3]) if len(stored) == 4 else ("ready", stored[2])
                            published.append(dict(
                                id=full_id,
                                provider=key_obj["location"]["endpoint"],
                                epoch=str(key_obj["location"]["epoch"]),
                                layout=key_obj["layout"],
                                generation=generation,
                                bytes=byte_len,
                                state=state,
                                slot=slot,
                            ))
                    self.assertEqual(len(published), 1)
                    metadata.close()
                    page = dict(parameter=resource['parameter'], revision=resource['revision'],
                                schema=resource['schema'], component=component, page_id=91)
                if cancel_source:
                    if drop_source_handle:
                        exported = None  # Only the original worker guard retains source observers.
                    async def cancelled():
                        closing = None
                        if drop_source_handle:
                            closing = asyncio.create_task(call(source_grants[0], 'close'))
                            # No receiver has consumed the source: closing the
                            # worker cannot complete by losing its export handle.
                            with self.assertRaises(asyncio.TimeoutError):
                                await asyncio.wait_for(asyncio.shield(closing), 0.1)
                        else:
                            observing = exported.submit_drain()
                            self.assertFalse(observing.done())  # No receiver ACK exists.
                            observing.cancel()  # Observer cancellation is not native retirement.
                        await await_native(source_grants[0].submit_cancel_request())
                        # This signal targets the authenticated writer request only.
                        status = await call(source, 'serving_status', request=source_serving)
                        self.assertTrue(status['admission_open'])
                        if closing is not None:
                            await closing
                        else:
                            drained = json.loads(await await_native(exported.submit_drain()))
                            self.assertTrue(drained['sources'])
                            for source_result in drained['sources']:
                                self.assertEqual(source_result['state'], 'drained')
                                self.assertTrue(source_result['receipts'])
                                self.assertTrue(all(row['result']['state'] == 'cancelled'
                                    or row['result'].get('cancel_requested') is True
                                    for row in source_result['receipts']))
                            self.assertEqual(json.loads(await await_native(exported.submit_drain())), drained)
                            with self.assertRaises(h.native.NativeCancelled):
                                await await_native(exported.submit_result())
                        for grant in source_grants:
                            await call(grant, 'close')
                        await call(source_lease, 'close')
                        await call(source, 'end_request_named', name='frozen-source', session='source', cancel=True)
                        retired = await call(source, 'serving_status', request=source_serving)
                        self.assertEqual(retired['active_activations'], 0)
                        self.assertEqual(retired['activations'], [])
                        self.assertTrue(retired['drained'])
                        await call(source, 'end_request_named', name='frozen-serving', session='revision')
                        for handle in model_handles[id(source_model)]: handle.close()
                        await call(source_model, 'close')
                    asyncio.run(asyncio.wait_for(cancelled(), 20))
                    self.assertEqual(h.call(source, 'health')['global_private_reserved_pages'], 0)
                    return
                with h.kv_fixture(configure=configure, redis_url=redis_url) as (client, config):
                    target_model, target_handle, target_manifest = model(client, permute=reshard)
                    if reshard:
                        self.assertNotEqual(source_manifest['resource']['layout'], target_manifest['resource']['layout'])
                    if managed:
                        declaration = json.loads(target_model.declaration_json())
                        placement = [dict(master_endpoint=config['endpoint'], members=[declaration])]
                        registration = json.loads(target_model.register_management(json.dumps(dict(domains=placement, expected_machines=1, master_endpoint=config['endpoint']))))
                        self.assertTrue(registration['local_complete'])
                        startup = h.call(client, 'freeze_management_deployment', deployment_id=registration['deployment_id'])
                        self.assertEqual(startup['phase'], 'active')
                    pool = target_handle.pool
                    serving = client.begin_request('serving', 'revision')
                    request = client.begin_request('landing', 'landing')
                    worker = h.native.Client(config['socket'])
                    async def call(obj, method, **kw):
                        value = await call_native(getattr(obj, method + '_async'), h.native.NativeCompletionPort, **kw)
                        return json.loads(value) if isinstance(value, str) else value
                    async def run():
                        await call(client, 'register_serving', request=serving,
                            declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                        parent = await call(client, 'kv_sequence_prepare', config_json=json.dumps(kv_config(target_manifest)),
                            request=request, intent_json=json.dumps(dict(read_page_ids=[], cow_source_page_id=None,
                            private_pages=pages)))
                        slots = json.loads(parent.summary_json)['assignment']['private_slots']
                        rows = await call(client,'prepare_forward',operations=[(parent,slots,None,None)],host=device is None,request_scope=True,attach=False)
                        producer = rows[0][0][0]
                        if isinstance(producer,BaseException): raise producer
                        guard = worker.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                            producer.capabilities_json, [c['pool'] for c in target_manifest['components']], rank=0, ordinal=device or 0, host=device is None,
                            sequence_has_history=False, import_lease=True)
                        await call(guard, 'prepare')
                        async def dispatch_from_master(copy_spec):
                            import copy
                            ticket = json.loads(producer.ticket_json)
                            authority = dict(owner=ticket['owner'], request=ticket['request'],
                                allocation_operation=ticket['allocation_operation'], writer_operation=ticket['operation'],
                                master_endpoint=source_config['endpoint'], master_epoch=source.owner[0])
                            async def authorize(values, method='authorize_request_copy'):
                                return json.loads(await call_native(client.call_json_async, h.native.NativeCompletionPort,
                                    request=json.dumps(dict(method=method, **values))))
                            if managed:
                                with self.assertRaisesRegex(Exception, 'registered management master'):
                                    await authorize(authority)
                                local = {key: value for key, value in authority.items() if not key.startswith('master_')}
                                grant = await authorize(local, 'authorize_management_copy')
                                self.assertEqual(grant['master_endpoint'], config['endpoint'])
                                self.assertEqual(grant['master_epoch'], client.owner[0])
                                authority.update(master_endpoint=grant['master_endpoint'], master_epoch=grant['master_epoch'])
                            else:
                                grant = await authorize(authority)
                            self.assertEqual(await authorize(authority), grant)
                            with self.assertRaisesRegex(Exception, 'cannot change|registered management master'):
                                await authorize(dict(authority, master_epoch=source.owner[0]+1))
                            copy_spec['plan'].update(allocation_operation=ticket['allocation_operation'], writer_operation=ticket['operation'])
                            command = dict(namespace=config['namespace'], token=os.environ[secret],
                                provider=config['endpoint'], epoch=client.owner[0], request_copy=dict(grant=grant,
                                operation_id=900001, action=dict(kind='submit', copy=copy_spec)))
                            async def send(command, drop_reply=False):
                                host, port = config['remote']['bind'].rsplit(':', 1)
                                reader, writer = await asyncio.open_connection(host, int(port))
                                try:
                                    writer.write(json.dumps(command).encode()+b'\n')
                                    await writer.drain()
                                    if drop_reply:
                                        return None
                                    return json.loads(await reader.readline())
                                finally:
                                    writer.close()
                                    await writer.wait_closed()
                            master_client = client if managed else source
                            async def send_native(command, peer=None, provider=None):
                                value = await call_native((peer or master_client).call_json_async, h.native.NativeCompletionPort,
                                    request=json.dumps(dict(method='dispatch_request_copy', provider=provider or command['provider'],
                                        request=command['request_copy'])))
                                return dict(status='copy_result', result=json.loads(value))
                            # A capability may only be dispatched by its selected master MM.
                            with self.assertRaisesRegex(Exception, 'original master incarnation'):
                                await send_native(command, peer=source if managed else client)
                            with self.assertRaisesRegex(Exception, 'outside configured peer set'):
                                await send_native(command, provider='192.0.2.1:1')
                            for field, value in [('secret', [0]*32), ('master_epoch', grant['master_epoch']+1),
                                                 ('master_endpoint', 'wrong-master')]:
                                bad = copy.deepcopy(command)
                                bad['request_copy']['grant'][field] = value
                                self.assertEqual((await send(bad))['status'], 'error')
                            bad = copy.deepcopy(command)
                            bad['request_copy']['action']['copy']['plan']['writer_operation'] += 1
                            self.assertEqual((await send(bad))['status'], 'error')
                            # A dropped acknowledgement cannot orphan or replay the original copy.
                            await send(command, drop_reply=True)
                            self.assertEqual((await send_native(command))['status'], 'copy_result')
                            self.assertEqual((await send_native(command))['status'], 'copy_result')
                            observation = copy.deepcopy(command)
                            observation['request_copy']['action'] = dict(kind='observe', wait_ms=100)
                            for _ in range(40):
                                response = await send_native(observation)
                                self.assertEqual(response['status'], 'copy_result')
                                status = response['result']['operations'][0]['status']
                                if status['state']=='native_read':
                                    break
                                self.assertIn(status['state'], ['queued', 'running', 'waiting_dependencies', 'waiting_capacity'])
                            else:
                                self.fail('authorized copy did not physically complete')
                            cancel = copy.deepcopy(command)
                            cancel['request_copy']['action'] = dict(kind='cancel')
                            # Copy authority must not cancel the source writer or allocation.
                            for operation in (ticket['operation'], ticket['allocation_operation']):
                                bad = copy.deepcopy(cancel)
                                bad['request_copy']['operation_id'] = operation
                                self.assertEqual((await send(bad))['status'], 'error')
                            self.assertEqual((await send_native(cancel))['result'], dict(cancel_requested=True))
                            return send_native, command, observation
                        if frozen:
                            import copy
                            graph = dict(sources=descriptors, targets=[
                                dict(component_index=r['branch'], canonical_position=r['index'], position_space='writable',
                                     sources=[dict(source=i, range=j)])
                                for i, d in enumerate(descriptors) for j, r in enumerate(d['ranges'])])
                            first = dict(sources=[graph['sources'][0]], targets=[t for t in graph['targets'] if t['sources'][0]['source'] == 0])
                            for invalid in ('source', 'range', 'duplicate_edge', 'duplicate_target'):
                                malformed = copy.deepcopy(first)
                                target = malformed['targets'][0]
                                if invalid in ('source', 'range'):
                                    target['sources'][0][invalid] = 65536
                                elif invalid == 'duplicate_edge':
                                    target['sources'].append(copy.deepcopy(target['sources'][0]))
                                else:
                                    malformed['targets'].append(copy.deepcopy(target))
                                with self.assertRaises(Exception):
                                    await await_native(guard.submit_frozen_landing(json.dumps(malformed), serving, 1))
                            # Projection failures must never admit a serving operation.
                            self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 0)
                            missing_position = copy.deepcopy(first)
                            missing_position['sources'][0]['ranges'][0]['canonical_position'] = None
                            with self.assertRaisesRegex(Exception, 'position'):
                                await await_native(guard.submit_frozen_landing(json.dumps(missing_position),serving,1))
                            forged = copy.deepcopy(first)
                            forged['sources'][0]['components'][0]['resource'] = 'unregistered-source-identity'
                            # Target identity/layout still match: only the source's
                            # authenticated native registry can reject this forgery.
                            with self.assertRaisesRegex(Exception, 'registered resource'):
                                await await_native(guard.submit_frozen_landing(json.dumps(forged),serving,1))
                            # Failed native operations remain in the request ledger
                            # until request retirement; successful IO must not add
                            # another retained serving borrow.
                            rejected_status = await call(client, 'serving_status', request=serving)
                            self.assertEqual(rejected_status['active_activations'], 1)
                            self.assertEqual(len(rejected_status['activations']), 1)
                            self.assertEqual(rejected_status['activations'][0]['request'], request)
                            if remote_master:
                                wire_targets = []
                                for destination in graph['targets']:
                                    index = destination['component_index']
                                    component = target_manifest['components'][index]
                                    wire_targets.append(dict(
                                        slot=dict(participant=dict(rank=target_manifest['rank'], component=index),
                                                  branch=index, index=destination['canonical_position'], readonly=False),
                                        binding=dict(resource=target_manifest['resource']['name'], component=component['component']),
                                        sources=destination['sources']))
                                send, command, observation = await dispatch_from_master(dict(source='frozen',
                                    plan=dict(sources=graph['sources'], targets=wire_targets)))
                            else:
                                await await_native(guard.submit_frozen_landing(json.dumps(graph),serving,1))
                        else:
                            ready = dict(component_index=0, canonical_position=0, position_space='writable',
                                byte_offset=0, byte_length=32, page=page, sources=published)
                            if reshard:
                                original = torch.utils.dlpack.from_dlpack(target_handle.dlpack())
                                before = original.clone()
                                stale = dict(ready, sources=[dict(row, generation=str(int(row['generation'])+1)) for row in published])
                                with self.assertRaisesRegex(Exception, '(?i)(stale|descriptor|source|failed)'):
                                    await await_native(guard.submit_landing(json.dumps([stale]), serving, 1))
                                self.assertEqual(original.reshape(-1).tolist(), before.reshape(-1).tolist())
                                rejected_status = await call(client, 'serving_status', request=serving)
                                self.assertTrue(rejected_status['admission_open'])
                                self.assertEqual(rejected_status['active_activations'], 1)
                                self.assertEqual(len(rejected_status['activations']), 1)
                                self.assertEqual(rejected_status['activations'][0]['request'], request)
                                del original, before
                            if remote_master:
                                send, command, observation = await dispatch_from_master(dict(source='published', plan=dict(copies=[
                                    dict(resource=target_manifest['resource']['name'], page=page, sources=published, participant=dict(rank=target_manifest['rank'], component=0),
                                         branch=0, index=0, byte_offset=0, byte_length=32)])))
                            else:
                                await await_native(guard.submit_landing(json.dumps([ready]), serving, 1))
                        for handle in model_handles[id(target_model)]:
                            tensor = torch.utils.dlpack.from_dlpack(handle.dlpack())
                            expected = [value for row in range(16) for value in (row*2+1, row*2)] if reshard else [73 if frozen else 37] * (32*pages)
                            self.assertEqual(tensor.reshape(-1).tolist(), expected)
                            del tensor
                        landed_status = await call(client, 'serving_status', request=serving)
                        self.assertEqual(landed_status['active_activations'], 1 if frozen or reshard else 0)
                        self.assertEqual(landed_status['activations'], rejected_status['activations'] if frozen or reshard else [])
                        guard.record_completion(None if device is None else torch.cuda.current_stream(device).cuda_stream)
                        await call(guard, 'close')
                        receipt = await call(producer, 'finish_private')
                        await call(receipt, 'result', timeout=None)
                        if remote_master:
                            self.assertEqual((await send(observation))['result']['operations'][0]['status']['state'], 'native_read')
                            with self.assertRaises(Exception):
                                await send(command)
                        await call(parent, 'close')
                        await call(client, 'end_request_named', name='landing', session='landing')
                        retired_status = await call(client, 'serving_status', request=serving)
                        self.assertEqual(retired_status['active_activations'], 0)
                        self.assertEqual(retired_status['activations'], [])
                        self.assertTrue(retired_status['drained'])
                        await call(client, 'end_request_named', name='serving', session='revision')
                        for handle in model_handles[id(target_model)]: handle.close()
                        await call(target_model, 'close')
                    try:
                        asyncio.run(asyncio.wait_for(run(), 20))
                        self.assertEqual(h.call(client, 'health')['global_private_reserved_pages'], 0)
                    finally:
                        worker.close()
                if frozen:
                    async def finish_source():
                        await call(exported,'result')
                        await call(exported,'result')  # Confirmed ACK is idempotent.
                        for grant in source_grants:
                            if device is not None or retained:
                                grant.record_completion(None if device is None else torch.cuda.current_stream(device).cuda_stream)
                            await call(grant,'close')
                        receipt = await call(source_parent,'finish_private')
                        await call(receipt,'result',timeout=None)
                        await call(source_lease,'close')
                        await call(source,'end_request_named',name='frozen-source',session='source')
                        await call(source,'end_request_named',name='frozen-serving',session='revision')
                    asyncio.run(asyncio.wait_for(finish_source(),20))
                for handle in model_handles[id(source_model)]: handle.close()
                asyncio.run(call_native(source_model.close_async, h.native.NativeCompletionPort))
        finally:
            if previous is None:
                os.environ.pop(secret, None)
            else:
                os.environ[secret] = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    h.native = h.load_extension(args.library)
    h.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
