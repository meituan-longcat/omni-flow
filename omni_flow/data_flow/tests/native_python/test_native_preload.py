"""Real shared-Redis, two-daemon Host TCP KV preload and owner EOF gate."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest
import gc

import test_native_client as base


def port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def register_kv_model(client, *, slots=16, page_bytes=16):
    resource = dict(name='kv_preload', parameter='kv_preload', revision='v1',
                    schema='u8-v1', layout='kv', components=[])
    model = client.model_pools(json.dumps(dict(resource=resource)))
    layout = dict(version=2, sub_axes=[['data']], slice_axes=[['0']],
                  tensor=dict(page_size=2, mid_shape=[], post_shape=[page_bytes // 2], dtype='u8',
                              dummy_prefix_rows=0, sliding_window=None),
                  codec=dict(kind='l1_block'))
    handle = model.add_component(json.dumps(dict(
        layout=layout, canonical_layout=layout, page_count=slots, device=None,
        slot_group='tokens',
        resource_group=dict(group_id='full', kind='token_pages', same_slots=True))))
    manifest = json.loads(model.seal())
    model.activate('{}')
    binding = dict(resource=manifest['resource']['name'], parameter='kv_preload', revision='v1',
                   component=manifest['components'][0]['component'], pool=handle.pool, page_bytes=page_bytes)
    return model, binding


def publish_kv_page(client, lease, slot, page_id, payload_bytes):
    import torch
    producer = lease.begin_kv([slot])
    imported = lease.import_producer(producer.ticket_json)
    capabilities = json.loads(producer.capabilities_json)
    grant = client.attach_owned_grant(json.dumps(capabilities[0]), ordinal=0, host=True)
    try:
        tensor = torch.utils.dlpack.from_dlpack(
            grant.dlpack(0, json.dumps(dict(dtype='u8', shape=[len(payload_bytes)]))))
        tensor.copy_(torch.tensor(list(payload_bytes), dtype=torch.uint8))
        del tensor
        future = lease.publish_many([imported], [slot], [page_id])
    finally:
        grant.close()
    return future


def configure(config):
    config.update(endpoint=f'127.0.0.1:{port()}', namespace='native-preload-dual',
                  metadata_domain='native-preload-dual', max_host_bytes=512 << 20)
    config['transport'] = dict(kind='mooncake', library=os.environ['OMNI_FLOW_V2_TRANSFER_LIBRARY'],
                               host='127.0.0.1', port=port(), protocol='tcp', timeout_ms=5000)
    config['remote'] = dict(bind=config['endpoint'], namespace=config['namespace'],
                          token_env='DFV2_NATIVE_PRELOAD_SECRET', allowed_peers=['127.0.0.1'],
                          max_connections=4, handshake_ms=1000, preload_max_metadata_bytes=2 << 20)


@contextmanager
def second_daemon(source_config, feedback_tier=None):
    with tempfile.TemporaryDirectory(prefix='dfv2-preload-target-') as directory:
        root = Path(directory)
        config = json.loads(json.dumps(source_config))
        config['socket'] = str(root / 'mm.sock')
        configure(config)
        config['remote']['max_connections'] = 1
        if feedback_tier is not None:
            config['preload_feedback_tier'] = feedback_tier
        config['remote']['staging_pool'] = 'cpu'
        (root / 'config.json').write_text(json.dumps(config))
        env = dict(os.environ)
        env[config['redis_url_env']] = base.fixture_redis_url(source_config)
        with (root / 'mm.log').open('w+') as log:
            process = subprocess.Popen([str(base.daemon_binary), str(root / 'config.json')], env=env,
                                       stdout=log, stderr=log)
            client = None
            try:
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        log.seek(0)
                        raise RuntimeError(log.read())
                    try:
                        client = base.native.Client(config['socket'])
                        if base.call(client, 'health')['ready']:
                            break
                        client.close()
                    except (RuntimeError, OSError):
                        pass
                    time.sleep(.01)
                else:
                    raise TimeoutError('target daemon readiness')
                print(json.dumps(dict(target_pid=process.pid, source_endpoint=source_config['endpoint'],
                                      target_endpoint=config['endpoint'], target_te=config['transport']['port'])), flush=True)
                yield client, config
            except BaseException:
                log.seek(0)
                print(log.read(), flush=True)
                raise
            finally:
                if client is not None:
                    client.close()
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class NativePreloadTest(unittest.TestCase):
    def test_cf_generations_preserve_original_preload_until_native_finalize(self):
        import asyncio
        import torch
        from native_cleanup_fixture import native_cleanup_manager
        from omni_flow.control_flow import native as control_native
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.utils.native_runtime.asyncio import CallbackDispatcher, call_native, wrap_future
        os.environ['DFV2_NATIVE_PRELOAD_SECRET'] = 'native-preload-test-credential-00000000000000000000'
        os.environ['MC_FORCE_TCP'] = '1'
        # Separate real MM/request owners per outcome; no successful cleanup
        # stub and no second subscriber-reference registry is installed.
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled), base.fixture(configure=configure) as (source, config), second_daemon(config) as (target, target_config):
                async def invoke(obj, method, **kwargs):
                    return await call_native(getattr(obj, method + '_async'), base.native.NativeCompletionPort, **kwargs)

                async def rpc(client, **request):
                    return json.loads(await invoke(client, 'call_json', request=json.dumps(request)))

                async def scenario():
                    control = control_native()
                    manager, resources = native_cleanup_manager(source, base.native)
                    dispatch = CallbackDispatcher(asyncio.get_running_loop(), control.NativeDispatchPort,
                                                  control.NativeCompletionPort)
                    coordinator = control.RequestResourceCoordinator()
                    active = control.ActiveCancelInterfaces('entry')
                    lifecycle = control.RoleLifecycle(manager, coordinator, active, dispatch.port)
                    coordinator.set_native_lifecycle(lifecycle, True)
                    key = RequestKey('cf-preload', 'same-request')
                    request = await invoke(source, 'begin_request', name=key.gc_id, session=key.session_id)
                    target_request = await invoke(target, 'begin_request', name='registration', session=None)
                    # Schema/pool registration is explicit startup fixture work.
                    source_model, binding = register_kv_model(source, slots=16, page_bytes=16)
                    target_model, target_binding = register_kv_model(target, slots=16, page_bytes=16)
                    self.assertEqual(binding['resource'], target_binding['resource'])
                    selector = dict(role='consumer', endpoint=target_config['endpoint'], parameters=['kv_preload'], revision='v1')
                    held = await invoke(source, 'preload', session=key.session_id, request=request,
                                        target_json=json.dumps(selector))
                    original = await rpc(source, method='transfer', request=dict(operation='poll_request',
                        owner=base.owner(source), request=request))
                    preload_ids = {row['operation'] for row in original['operations']}
                    self.assertTrue(preload_ids)
                    first = coordinator.start_generation(key)
                    second = coordinator.start_generation(key)
                    self.assertNotEqual(first.generation, second.generation)
                    kv_cfg = json.dumps(dict(resource=binding['resource'], component=binding['component'],
                        pool=binding['pool'], rank=dict(rank=0, component=0), components=[]))
                    lease = source.kv_sequence_prepare(kv_cfg, request,
                        json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2)))
                    slots = json.loads(lease.summary_json)['assignment']['private_slots']

                    async def publish_and_read(slot_idx, page_id, values):
                        payload = b''.join(int(v).to_bytes(8, 'little') for v in values)
                        publication = publish_kv_page(source, lease, slots[slot_idx], page_id, payload)
                        await invoke(publication, 'result', timeout=10)
                        deadline = asyncio.get_running_loop().time() + 10
                        while True:
                            held.check()  # exact original subscription, no reopen
                            try:
                                row = await rpc(target, method='read', resource=binding['resource'],
                                                component=target_binding['component'], page_id=page_id, pool=target_binding['pool'])
                                data = bytes(row['bytes'])
                                actual = [int.from_bytes(data[index:index + 8], 'little') for index in (0, 8)]
                                self.assertEqual(actual, values)
                                return
                            except (base.native.NativeNotFound, base.native.NativeBusy):
                                if asyncio.get_running_loop().time() >= deadline:
                                    raise
                                await asyncio.sleep(.01)

                    async def assert_original_live():
                        self.assertEqual(source.resolve_request(key.gc_id, key.session_id), request)
                        # No Finish was submitted by an idle CF generation:
                        # the original daemon distinguishes this from a
                        # submitted release whose physical work is pending.
                        with self.assertRaisesRegex(ValueError,
                                                    'request release has not been submitted'):
                            await rpc(source, method='observe_request_release', owner=base.owner(source),
                                      request=request, wait_ms=1)
                        rows = await rpc(source, method='transfer', request=dict(operation='poll_request',
                            owner=base.owner(source), request=request))
                        self.assertTrue(preload_ids <= {row['operation'] for row in rows['operations']})
                        self.assertNotIn(json.loads(held.check())['state'], {'cancelled', 'failed', 'expired'})

                    try:
                        await publish_and_read(0, 1001, [11, 12])
                        await asyncio.wait_for(wrap_future(first.terminal_release()), 10)
                        await assert_original_live()
                        # Actual publication after the first CF generation's
                        # terminal gate must still reach the same target.
                        await publish_and_read(1, 1002, [13, 14])
                        await asyncio.wait_for(wrap_future(second.terminal_release()), 10)
                        await assert_original_live()
                        await invoke(lease, 'close')
                        if cancelled:
                            active.mark_cancelled(key, 'integration-cancel')
                        await asyncio.wait_for(call_native(lifecycle.finalize_async, control.NativeCompletionPort,
                            request=key, origin=False), 15)
                        self.assertIsNone(source.cleanup_request_id(key.gc_id, key.session_id))
                        receipt = await rpc(source, method='observe_request_release', owner=base.owner(source),
                                            request=request, wait_ms=1)
                        self.assertTrue(receipt['released'])
                        with self.assertRaises(base.native.NativeStale):
                            await rpc(source, method='transfer', request=dict(operation='poll_request',
                                owner=base.owner(source), request=request))
                        self.assertEqual(base.call(source, 'health')['transfer_quarantined_bytes'], 0)
                        self.assertEqual(base.call(target, 'health')['transfer_quarantined_bytes'], 0)
                        await invoke(target, 'finish_request_named', name='registration', session=None, cancel=False)
                        await invoke(resources, 'close', streams_json='{}')
                        coordinator.close()
                        source_model.close()
                        target_model.close()
                    finally:
                        # Failure leaves original native gates/requests owned.
                        # Fixture teardown is isolation, never a fake ACK.
                        await dispatch.close()
                asyncio.run(scenario())

    def test_feedback_default_host_and_configured_file_ingress(self):
        import asyncio
        import torch
        from omni_flow.utils.native_runtime.asyncio import call_native
        os.environ['DFV2_NATIVE_PRELOAD_SECRET'] = 'native-preload-test-credential-00000000000000000000'
        os.environ['MC_FORCE_TCP'] = '1'
        for tier in (None, 'l3'):
            with self.subTest(tier=tier), tempfile.TemporaryDirectory() as directory:
                with base.fixture(configure=configure) as (source, source_config), second_daemon(source_config, tier) as (target, target_config):
                    # Registration is startup work; per-request IO below uses
                    # the shared Rust owned Future without Python workers.
                    source_request = source.begin_request('source-registration', None)
                    target_request = target.begin_request('registration', None)
                    source_model, binding = register_kv_model(source, slots=4, page_bytes=16)
                    target_model, target_binding = register_kv_model(target, slots=1, page_bytes=16)
                    host_pool = target_binding['pool']
                    cold_host_pool = 'feedback-host'
                    base.call(target, 'register', request=dict(owner=base.owner(target), request=target_request,
                        pools=[
                            dict(config=dict(name=cold_host_pool, slots=1, page_bytes=16,
                                storage=dict(medium='host')),
                                domain='global', load_scope=dict(kind='shared')),
                            dict(config=dict(name='feedback-file', slots=1, page_bytes=16,
                                storage=dict(medium='file', directory=directory, volume='feedback', durability='sync_data')),
                                domain='global', load_scope=dict(kind='shared')),
                        ]))
                    base.call(target, 'register_tier_routes', owner=base.owner(target), request=target_request,
                        routes=[
                            dict(resource=binding['resource'], source=host_pool, target=cold_host_pool,
                                watermark_enabled=False, high_percent=90, low_percent=80, batch_pages=4),
                            dict(resource=binding['resource'], source=cold_host_pool, target='feedback-file',
                                watermark_enabled=False, high_percent=90, low_percent=80, batch_pages=4),
                        ])
                    async def invoke(obj, method, **kwargs):
                        return await call_native(getattr(obj, method + '_async'), base.native.NativeCompletionPort, **kwargs)
                    async def read(pool, page_id):
                        return json.loads(await invoke(target, 'call_json', request=json.dumps(dict(method='read',
                            resource=binding['resource'], component=binding['component'], page_id=page_id, pool=pool))))['bytes']
                    async def scenario(value):
                        session = f'feedback-{value}'
                        name = f'feedback-writer-{value}'
                        req_id = await invoke(source, 'begin_request', name=name, session=session)
                        selector = dict(role='upstream', endpoint=target_config['endpoint'], parameters=['kv_preload'], revision='v1', placement='below_l1')
                        held = await invoke(source, 'preload', session=session, request=req_id, target_json=json.dumps(selector))
                        kv_cfg = json.dumps(dict(resource=binding['resource'], component=binding['component'],
                            pool=binding['pool'], rank=dict(rank=0, component=0), components=[]))
                        lease = source.kv_sequence_prepare(kv_cfg, req_id,
                            json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1)))
                        slot = json.loads(lease.summary_json)['assignment']['private_slots'][0]
                        page_id = 5000 + value
                        payload = value.to_bytes(8, 'little') + (value + 1).to_bytes(8, 'little')
                        publication = publish_kv_page(source, lease, slot, page_id, payload)
                        await invoke(publication, 'result', timeout=10)
                        expected_pool = 'feedback-file' if tier == 'l3' else cold_host_pool
                        other_pools = (host_pool, cold_host_pool) if tier == 'l3' else (host_pool, 'feedback-file')
                        deadline = asyncio.get_running_loop().time() + 10
                        while True:
                            try:
                                actual = await read(expected_pool, page_id)
                                self.assertEqual(actual, list(payload))
                                break
                            except (base.native.NativeNotFound, base.native.NativeBusy):
                                self.assertLess(asyncio.get_running_loop().time(), deadline)
                                await asyncio.sleep(.01)
                        for other_pool in other_pools:
                            with self.assertRaises(base.native.NativeNotFound):
                                await read(other_pool, page_id)
                        await invoke(held, 'close')
                        await invoke(lease, 'close')
                        await invoke(source, 'end_request_named', name=name, session=session)
                        return page_id
                    previous = asyncio.run(scenario(41))
                    current = asyncio.run(scenario(51))
                    self.assertNotEqual(previous, current)
                    # The one-slot cold cache replaced the idle previous session.
                    with self.assertRaises(base.native.NativeNotFound):
                        asyncio.run(read('feedback-file' if tier == 'l3' else cold_host_pool, previous))
                    source_model.close()
                    target_model.close()

    def test_provider_native_hold_keeps_stable_sdk_projection_and_original_cleanup(self):
        import asyncio
        from omni_flow.utils.native_runtime.asyncio import call_native
        os.environ['DFV2_NATIVE_PRELOAD_SECRET'] = 'native-preload-test-credential-00000000000000000000'
        os.environ['MC_FORCE_TCP'] = '1'
        with base.fixture(configure=configure) as (source, source_config), second_daemon(source_config) as (_, target_config):
            source.begin_request('provider-hold', 'session')
            registry = base.native.NativeSequenceProviderState()
            publications = base.native.NativePublicationRegistry()
            key = ('provider-hold', 'session')
            selector = dict(role='decode', endpoint=target_config['endpoint'], parameters=['history'], revision='v1')
            async def exercise():
                held = await call_native(registry.hold_session_async, base.native.NativeCompletionPort,
                    client=source, key=key, targets_json=json.dumps([selector]))
                first = registry.handles_snapshot()[key][0]
                self.assertIs(first, registry.handles_snapshot()[key][0])
                self.assertTrue(registry.owns(key, first))
                await call_native(registry.finish_async, base.native.NativeCompletionPort,
                    key=key, publications=publications, cancel=False)
                self.assertEqual(registry.handles_snapshot(), {})
                self.assertFalse(registry.owns(key, first))
                # The returned aggregate borrows the same native handle; closing
                # it after provider retirement joins the existing close fence.
                self.assertTrue(json.loads(await call_native(held.close_async,
                    base.native.NativeCompletionPort))['released'])
            asyncio.run(exercise())
            source.end_request_named('provider-hold', 'session')

    def test_async_preload_close_joins_one_native_operation_for_c32_observers(self):
        import asyncio
        from unittest.mock import patch
        from omni_flow.utils.native_runtime.asyncio import call_native
        os.environ['DFV2_NATIVE_PRELOAD_SECRET'] = 'native-preload-test-credential-00000000000000000000'
        os.environ['MC_FORCE_TCP'] = '1'
        with base.fixture(configure=configure) as (source, source_config), second_daemon(source_config) as (target, target_config):
            request = source.begin_request('async-preload', 'session')
            selector = dict(role='decode', endpoint=target_config['endpoint'], parameters=['history'], revision='v1')
            async def exercise():
                with patch('concurrent.futures.ThreadPoolExecutor.submit', side_effect=AssertionError('Python IO executor')):
                    held = await call_native(source.preload_async, base.native.NativeCompletionPort,
                        session='session', request=request, target_json=json.dumps(selector))
                    tasks = [asyncio.create_task(call_native(held.close_async, base.native.NativeCompletionPort)) for _ in range(32)]
                    await asyncio.sleep(0)
                    tasks[0].cancel()
                    results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 10)
                    self.assertIsInstance(results[0], asyncio.CancelledError)
                    for value in results[1:]:
                        self.assertTrue(json.loads(value)['released'])
                    receipt = json.loads(await call_native(held.close_async, base.native.NativeCompletionPort))
                    self.assertTrue(receipt['released'])
                    self.assertIn(receipt['status']['state'], {'cancelled', 'failed', 'expired'})
            asyncio.run(exercise())
            source.end_request_named('async-preload', 'session')

    def test_actual_kv_publication_tcp_prefetch_cancel_and_owner_eof(self):
        import torch
        os.environ['DFV2_NATIVE_PRELOAD_SECRET'] = 'native-preload-test-credential-00000000000000000000'
        os.environ['MC_FORCE_TCP'] = '1'
        with base.fixture(configure=configure) as (source, source_config), second_daemon(source_config) as (target, target_config):
            source_request = source.begin_request('writer', 'session')
            target_request = target.begin_request('registration', None)
            source_model, binding = register_kv_model(source, slots=16, page_bytes=16)
            target_model, target_binding = register_kv_model(target, slots=16, page_bytes=16)
            self.assertEqual(binding['resource'], target_binding['resource'])
            selector = dict(role='decode', endpoint=target_config['endpoint'], parameters=['kv_preload'], revision='v1')
            held = source.preload('session', source_request, json.dumps(selector))
            kv_cfg = json.dumps(dict(resource=binding['resource'], component=binding['component'],
                pool=binding['pool'], rank=dict(rank=0, component=0), components=[]))
            lease = source.kv_sequence_prepare(kv_cfg, source_request,
                json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=2)))
            slots = json.loads(lease.summary_json)['assignment']['private_slots']
            publish_kv_page(source, lease, slots[0], 2001, (11).to_bytes(8, 'little') + (12).to_bytes(8, 'little')).result(10)

            def verify(page_id, expected, held=held):
                deadline = time.monotonic() + 10
                while True:
                    held.check()
                    try:
                        row = base.call(target, 'read', resource=binding['resource'], component=binding['component'],
                                        page_id=page_id, pool=target_binding['pool'])['bytes']
                        actual = [int.from_bytes(bytes(row)[index:index + 8], 'little') for index in (0, 8)]
                        self.assertEqual(actual, expected)
                        return
                    except (base.native.NativeNotFound, base.native.NativeBusy):
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(.01)
            verify(2001, [11, 12])
            # A full persistent-connection quota must explicitly decline
            # admission, not produce EOF that a client could misclassify.
            endpoint = target_config['endpoint'].split(':')
            with socket.create_connection((endpoint[0], int(endpoint[1])), timeout=2) as probe:
                frame = dict(namespace=target_config['namespace'], token=os.environ['DFV2_NATIVE_PRELOAD_SECRET'],
                             provider=target_config['endpoint'], epoch=int(base.call(target, 'health')['epoch']),
                             preload=dict(session='capacity-probe', target=selector))
                probe.sendall(json.dumps(frame).encode() + b'\n')
                reply = json.loads(probe.makefile('rb').readline())
                self.assertEqual(reply['status'], 'busy', reply)
                self.assertIn('connection budget', reply['message'])
            publish_kv_page(source, lease, slots[1], 2002, (13).to_bytes(8, 'little') + (14).to_bytes(8, 'little')).result(10)
            verify(2002, [13, 14])
            closed = json.loads(held.close())
            self.assertTrue(closed['released'])
            self.assertEqual(json.loads(held.close()), closed)
            self.assertEqual(source.resolve_request('writer', 'session'), source_request)
            lease.close()
            source.end_request_named('writer', 'session')

            # A separate actual owner is disconnected, not merely a Python
            # handle discarded. Its remote intent must not retain capacity.
            ephemeral = base.native.Client(source_config['socket'])
            request = ephemeral.begin_request('ephemeral', 'session')
            doomed = ephemeral.preload('session', request, json.dumps(selector))
            ephemeral.close()
            del doomed
            gc.collect()
            # The target permits exactly one persistent connection. A new
            # owner/session can transfer a new page only after the old EOF
            # has released that real receiver and its admission permit.
            replacement_request = source.begin_request('replacement', 'replacement')
            replacement = None
            deadline = time.monotonic() + 10
            while replacement is None:
                candidate = source.preload('replacement', replacement_request, json.dumps(selector))
                try:
                    candidate.check()
                    replacement = candidate
                except (base.native.NativeBusy, base.native.NativeNotFound, RuntimeError):
                    candidate.close()
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.05)
            next_lease = source.kv_sequence_prepare(kv_cfg, replacement_request,
                json.dumps(dict(read_page_ids=[], cow_source_page_id=None, private_pages=1)))
            next_slot = json.loads(next_lease.summary_json)['assignment']['private_slots'][0]
            publish_kv_page(source, next_lease, next_slot, 2099, (99).to_bytes(8, 'little') + (100).to_bytes(8, 'little')).result(10)
            verify(2099, [99, 100], replacement)
            replacement.close()
            next_lease.close()
            source.end_request_named('replacement', 'replacement')
            self.assertEqual(base.call(target, 'health')['transfer_quarantined_bytes'], 0)
            source_model.close()
            target_model.close()
            target.end_request_named('registration', None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
