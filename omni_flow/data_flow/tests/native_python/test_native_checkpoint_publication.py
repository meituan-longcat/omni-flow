"""Actual native writes, distributed metadata, reader leases and small L1 tiers."""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import tempfile
import unittest

import torch
import test_native_client as h
from omni_flow.utils.native_runtime.asyncio import call_native

async def call(owner, method, **kwargs):
    return await call_native(getattr(owner, method + "_async"), h.native.NativeCompletionPort, **kwargs)


class CheckpointPublicationTest(unittest.TestCase):
    def test_model_probe_reads_published_state_and_checks_restore_evidence(self):
        from omni_flow.compute_flow.llm.backends.tests.run_llm_backend_gpu import (
            read_checkpoint_values, pressure_restore_evidence)
        with h.fixture(configure=lambda config: config.update(matching=dict(), metadata_domain="checkpoint-probe")) as (client, _):
            registration = client.begin_request('probe-schema')
            storage = json.loads(client.register_checkpoint_storage(registration, json.dumps(dict(
                parameter='probe-state', revision='r1', pages=4,
                fields=[dict(key=dict(field='state', rank=rank), dtype='f32', shape=[2]) for rank in (0, 1)],
                tiers=[], watermark_enabled=False, watermark_batch_pages=1))))
            client.release_request(registration)
            async def run():
                writer = await call(client, 'begin_request', name='probe-writer')
                values = [torch.tensor([1., 2.]), torch.tensor([3., 4.])]
                hashes = ['10', '11', '12', '13']
                write = json.loads(await call(client, 'write_checkpoint', request=writer, end=4,
                    fields_json=json.dumps(storage['fields']), sources=[(value, None) for value in values]))
                submitted = json.loads(await call(client, 'submit_checkpoint_publication', request=writer,
                    publication_json=json.dumps(dict(parameter=storage['parameter'], name='session',
                        chain=storage['chain'], writes=[write], accepted_end=4, hash_ids=hashes,
                        policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                        expected=None, predecessor=None))))
                await call(client, 'wait_checkpoint_publication', request=writer, operation=submitted['operation'])
                result = await read_checkpoint_values(client, storage, session='session', request_name='probe-read',
                    end=4, hash_ids=hashes)
                for rank, value in enumerate(values):
                    torch.testing.assert_close(result[(rank, 'state')], value, rtol=0, atol=0)
                with self.assertRaises(AssertionError):
                    await read_checkpoint_values(client, storage, session='session', request_name='probe-mismatch',
                        end=3, hash_ids=hashes)
                await call(client, 'finish_request_named', name='probe-writer', cancel=False)
            asyncio.run(asyncio.wait_for(run(), 20))
            key = 'dfv2:probe:checkpoint:' + base64.urlsafe_b64encode(json.dumps([storage['parameter'], 'session', storage['chain']]).encode()).decode().rstrip('=')
            snapshot = {key: dict(kind='string', value=json.dumps(dict(data=dict(records=[dict(end=4, fields=[['state']])]))))}
            arguments = dict(storage=storage, session='session', prefix=4, page_ids=['a', 'b'],
                             kv_parameter='kv', page_size=2)
            self.assertEqual(pressure_restore_evidence(snapshot, **arguments)['checkpoint_end'], 4)
            compact_snapshot = {
                key: dict(
                    kind='string',
                    value=json.dumps(
                        dict(data=dict(descriptors=['state'], records=[dict(end=4, field_indices=[[0]])]))
                    ),
                )
            }
            self.assertEqual(pressure_restore_evidence(compact_snapshot, **arguments)['checkpoint_end'], 4)
            with self.assertRaises(AssertionError):
                pressure_restore_evidence(snapshot, **dict(arguments, prefix=3))
            with self.assertRaises(AssertionError):
                pressure_restore_evidence(snapshot, **dict(arguments, page_ids=['a']))

    def test_successor_dependency_controls_joint_restore_and_schema(self):
        def configure(config):
            config['metadata_domain'] = 'checkpoint-lookahead'
            config['matching'] = dict()
        with h.fixture(configure=configure) as (client, _):
            registration = client.begin_request('dependency-schema')
            schema = dict(parameter='dependent-state', revision='r1', pages=4,
                fields=[dict(key=dict(field=name, rank=0), dtype='f32', shape=[2], lookahead=dependency)
                        for name, dependency in [('target', 0), ('auxiliary.0.state', 1)]],
                tiers=[], watermark_enabled=False, watermark_batch_pages=1)
            storage = json.loads(client.register_checkpoint_storage(registration, json.dumps(schema)))
            self.assertEqual(storage['lookahead'], 1)
            incompatible = json.loads(json.dumps(schema))
            incompatible['fields'][1]['lookahead'] = 0
            with self.assertRaises(Exception):
                client.register_checkpoint_storage(registration, json.dumps(incompatible))
            client.release_request(registration)
            async def run():
                hashes = ['10', '11', '12', '13', '14']
                writer = await call(client, 'begin_request', name='dependency-writer')
                tensors = [torch.full((2,), value, dtype=torch.float32) for value in [3, 7]]
                write = json.loads(await call(client, 'write_checkpoint', request=writer, end=4,
                    fields_json=json.dumps(storage['fields']), sources=[(tensor, None) for tensor in tensors]))
                publication = dict(parameter=storage['parameter'], name='session', chain=storage['chain'],
                    writes=[write], policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                    accepted_end=4, hash_ids=hashes, expected=None, predecessor=None)
                missing = dict(publication, hash_ids=hashes[:4])
                with self.assertRaisesRegex(Exception, 'identity coverage'):
                    await call(client, 'submit_checkpoint_publication', request=writer, publication_json=json.dumps(missing))
                submitted = json.loads(await call(client, 'submit_checkpoint_publication', request=writer,
                                                   publication_json=json.dumps(publication)))
                await call(client, 'wait_checkpoint_publication', request=writer, operation=submitted['operation'])
                for label, rows, expected in [('same', hashes, 4), ('missing', hashes[:4], 0),
                                               ('branch', hashes[:4] + ['99'], 0)]:
                    reader = await call(client, 'begin_request', name=label)
                    query = dict(parameter=storage['parameter'], name='session', chain=storage['chain'],
                        max_end=4, hash_ids=rows, members=[dict(key=field['key'], kind='checkpoint', optional=False)
                            for field in storage['fields']], other=[])
                    restored = json.loads(await call(client, 'prepare_checkpoint_restore', request=reader,
                        query_json=json.dumps(query), fields_json=json.dumps(storage['fields'])))
                    self.assertEqual(restored['end'], expected, label)
                    await call(client, 'finish_request_named', name=label, cancel=False)
                await call(client, 'finish_request_named', name='dependency-writer', cancel=False)
            asyncio.run(asyncio.wait_for(run(), timeout=30))

    def test_remote_restore_reclaims_two_slots_and_waits_for_live_readers(self):
        import os
        import socket
        from unittest.mock import patch
        library = os.environ.get('OMNI_FLOW_V2_TRANSFER_LIBRARY')
        if not library or not Path(library).is_file():
            self.skipTest('native transfer library required')
        host = os.environ.get('OMNI_FLOW_V2_TRANSFER_HOST') or socket.gethostbyname(socket.gethostname())
        def port():
            with socket.socket() as sock:
                sock.bind((host, 0))
                return sock.getsockname()[1]
        secret = 'DFV2_CHECKPOINT_RECLAIM_SECRET'
        def configure(config):
            config.update(endpoint=f'{host}:{port()}', namespace='checkpoint-reclaim',
                          metadata_domain='checkpoint-reclaim', matching=dict())
            config['transport'] = dict(kind='mooncake', library=library, host=host,
                                       port=port(), protocol='tcp', timeout_ms=5000)
            config['remote'] = dict(bind=config['endpoint'], namespace=config['namespace'],
                token_env=secret, allowed_peers=[host], max_connections=8, handshake_ms=2000)
        def register(client, pages):
            request = client.begin_request('schema')
            storage = json.loads(client.register_checkpoint_storage(request, json.dumps(dict(
                parameter='state', revision='r1', pages=pages,
                fields=[dict(key=dict(field='state', rank=rank), dtype='f32', shape=[4]) for rank in range(2)],
                tiers=[], watermark_enabled=False, watermark_batch_pages=1))))
            client.release_request(request)
            return storage
        with patch.dict(os.environ, {secret: 'checkpoint-reclaim-test-credential-00000000'}):
            with h.fixture(configure=configure) as (source, config):
                source_storage = register(source, 8)
                redis_url = h.fixture_redis_url(config)
                with h.fixture(configure=configure, redis_url=redis_url) as (target, _):
                    target_storage = register(target, 2)
                    self.assertEqual(source_storage['chain'], target_storage['chain'])
                    async def run():
                        async def restore(i):
                            request = await call(target, 'begin_request', name=f'reader-{i}')
                            query = dict(parameter='state', name=f'session-{i}', chain=target_storage['chain'],
                                max_end=4, hash_ids=['1','2','3','4'],
                                members=[dict(key=f['key'], kind='checkpoint', optional=False)
                                         for f in target_storage['fields']], other=[])
                            result = json.loads(await call(target, 'prepare_checkpoint_restore', request=request,
                                query_json=json.dumps(query), fields_json=json.dumps(target_storage['fields'])))
                            self.assertEqual(result['end'], 4)
                            capabilities = list({json.dumps(f['capability'], sort_keys=True): f['capability']
                                                 for f in result['fields']}.values())
                            wire = json.dumps(capabilities)
                            await call(target, 'prepare_workspace_grants', capabilities=wire, ordinal=0,
                                       host=True, stream=0, read_only=True)
                            try:
                                for field in result['fields']:
                                    claim = target.claim_workspace_grant(json.dumps(field['capability']),
                                        ordinal=0, host=True, stream=0, read_only=True)
                                    try:
                                        tensor = torch.zeros(4)
                                        await call(claim.grant, 'copy_to_tensors',
                                            bindings=[(tensor, field['index'], field['offset'], None)])
                                        self.assertTrue(torch.equal(tensor, torch.full((4,), i * 10 + field['key']['rank'], dtype=torch.float32)))
                                    finally:
                                        claim.finish()
                            finally:
                                await call(target, 'finish_workspace_grants', capabilities=wire)
                        for i in range(6):
                            request = await call(source, 'begin_request', name=f'writer-{i}')
                            tensors = [torch.full((4,), i * 10 + rank, dtype=torch.float32) for rank in range(2)]
                            write = json.loads(await call(source, 'write_checkpoint', request=request, end=4,
                                fields_json=json.dumps(source_storage['fields']), sources=[(t, None) for t in tensors]))
                            submitted = json.loads(await call(source, 'submit_checkpoint_publication', request=request,
                                publication_json=json.dumps(dict(parameter='state', name=f'session-{i}', chain=source_storage['chain'],
                                    writes=[write], policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                                    accepted_end=4, hash_ids=['1','2','3','4'], expected=None, predecessor=None))))
                            await call(source, 'wait_checkpoint_publication', request=request, operation=submitted['operation'])
                            await call(source, 'finish_request_named', name=f'writer-{i}', cancel=False)
                        await restore(0)
                        await restore(1)
                        waiting = asyncio.create_task(restore(2))
                        await asyncio.sleep(0.2)
                        self.assertFalse(waiting.done(), 'live readers must prevent eviction')
                        cancelled = asyncio.create_task(restore(3))
                        await asyncio.sleep(0.2)
                        self.assertFalse(cancelled.done())
                        await call(target, 'cancel_named_request', name='reader-3')
                        with self.assertRaisesRegex(Exception, 'cancel'):
                            await asyncio.wait_for(cancelled, timeout=5)
                        await call(target, 'finish_request_named', name='reader-3', cancel=True)
                        await call(target, 'finish_request_named', name='reader-0', cancel=False)
                        await asyncio.wait_for(waiting, timeout=10)
                        await call(target, 'finish_request_named', name='reader-1', cancel=False)
                        await call(target, 'finish_request_named', name='reader-2', cancel=False)
                        for i in [3, 4, 5, 0, 1]:
                            await restore(i)
                            await call(target, 'finish_request_named', name=f'reader-{i}', cancel=False)
                    asyncio.run(asyncio.wait_for(run(), timeout=60))

    def test_interval_branch_restore_with_two_host_slots(self):
        with tempfile.TemporaryDirectory(prefix='state-tier-') as disk:
            def configure(config):
                config['metadata_domain'] = 'checkpoint-publication'
                config['matching'] = dict()
                config['registration'].update(max_pools=16, max_resources=16)
            with h.fixture(configure=configure) as (client, _):
                registration = client.begin_request('checkpoint-schema')
                storage = json.loads(client.register_checkpoint_storage(registration, json.dumps(dict(
                    parameter='state', revision='r1', pages=2,
                    fields=[dict(key=dict(field='state', rank=rank), dtype='f32', shape=[4]) for rank in range(2)],
                    tiers=[dict(storage=dict(medium='file', directory=disk, volume='checkpoint-test', durability='buffered'),
                                ratio=8, high_percent=75, low_percent=25)],
                    watermark_enabled=True, watermark_batch_pages=1))))
                client.release_request(registration)
                async def run():
                    hashes = [str(n) for n in range(12)]
                    writer = await call(client, 'begin_request', name='writer')
                    # Production requests activate a primary service. Its optional
                    # cache residency must not pin all completed snapshots in L1.
                    await call(client, 'activate_session', request=writer,
                               session='session', service_id='checkpoint-writer')
                    async def publish(request, end, rows=hashes):
                        tensors = [torch.full((4,), end * 10 + rank, dtype=torch.float32) for rank in range(2)]
                        write = json.loads(await call(client, 'write_checkpoint', request=request, end=end,
                            fields_json=json.dumps(storage['fields']), sources=[(tensor, None) for tensor in tensors]))
                        submission = json.loads(await call(client, 'submit_checkpoint_publication', request=request,
                            publication_json=json.dumps(dict(parameter=storage['parameter'], name='session', chain=storage['chain'],
                                writes=[write], policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                                accepted_end=end, hash_ids=rows, expected=None, predecessor=None))))
                        return json.loads(await call(client, 'wait_checkpoint_publication', request=request,
                                                     operation=submission['operation']))
                    async def restore(label, end, rows=hashes, during=None):
                        reader = await call(client, 'begin_request', name=label)
                        query = dict(parameter=storage['parameter'], name='session', chain=storage['chain'], max_end=end,
                            hash_ids=rows, members=[dict(key=field['key'], kind='checkpoint', optional=False)
                                for field in storage['fields']], other=[])
                        restored = json.loads(await call(client, 'prepare_checkpoint_restore', request=reader,
                            query_json=json.dumps(query), fields_json=json.dumps(storage['fields'])))
                        self.assertEqual(restored['end'], end)
                        if during is not None:
                            await during()
                        capabilities = list({json.dumps(field['capability'], sort_keys=True): field['capability']
                                             for field in restored['fields']}.values())
                        wire = json.dumps(capabilities)
                        await call(client, 'prepare_workspace_grants', capabilities=wire, ordinal=0, host=True, stream=0, read_only=True)
                        targets = []
                        try:
                            for field in restored['fields']:
                                claim = client.claim_workspace_grant(json.dumps(field['capability']), ordinal=0, host=True, stream=0, read_only=True)
                                try:
                                    target = torch.zeros(4)
                                    await call(claim.grant, 'copy_to_tensors', bindings=[(target, field['index'], field['offset'], None)])
                                    self.assertTrue(torch.equal(target, torch.full((4,), end * 10 + field['key']['rank'], dtype=torch.float32)))
                                    targets.append(target)
                                finally:
                                    claim.finish()
                        finally:
                            await call(client, 'finish_workspace_grants', capabilities=wire)
                        await call(client, 'finish_request_named', name=label, cancel=False)
                        return targets
                    self.assertEqual((await publish(writer, 4))['accepted_end'], 4)
                    await restore('read-four', 4)
                    await publish(writer, 6)
                    # L1 has only two slots per field; the third write must use
                    # ordinary offload/eviction and metadata relocation.
                    await restore('held-six', 6, during=lambda: publish(writer, 8))
                    await restore('read-eight', 8)
                    await restore('read-anchor', 4)
                    # PD hands off the writer while graph-owned readers and
                    # outputs still keep the first native request alive.
                    for _ in range(2):
                        await call(client, 'finish_checkpoint_writer', request=writer,
                                   parameter=storage['parameter'], name='session', chain=storage['chain'])
                    # A later activation can retain the same graph request,
                    # but must supply fresh producers and a newer operation.
                    await publish(writer, 9)
                    await restore('reactivated-nine', 9)
                    await call(client, 'finish_checkpoint_writer', request=writer,
                               parameter=storage['parameter'], name='session', chain=storage['chain'])
                    changed = hashes.copy(); changed[5] = '99'
                    branch = await call(client, 'begin_request', name='branch')
                    await publish(branch, 7, changed)
                    await restore('read-branch', 7, changed)
                    # Old request cleanup must not retire its successor.
                    await call(client, 'finish_request_named', name='writer', cancel=False)
                    await publish(branch, 8, changed)
                    await restore('read-branch-eight', 8, changed)
                    await call(client, 'finish_request_named', name='branch', cancel=False)
                    # Repeated unrelated prefixes replace the whole manifest;
                    # unlike a warm repeat, this exercises old-page retirement
                    # while new anchors are offloaded under watermark pressure.
                    for generation in range(8):
                        name = f'unrelated-{generation}'
                        changed = hashes.copy()
                        changed[0] = str(100 + generation)
                        writer = await call(client, 'begin_request', name=name)
                        await call(client, 'activate_session', request=writer,
                                   session='session', service_id=name)
                        for end in (4, 8, 12):
                            await publish(writer, end, changed)
                        await restore(f'verify-{generation}', 4, changed)
                        await restore(f'verify-terminal-{generation}', 12, changed)
                        await call(client, 'finish_request_named', name=name, cancel=False)
                asyncio.run(asyncio.wait_for(run(), timeout=90))

    def test_evicted_anchor_is_soft_index_and_recapture_refreshes_it(self):
        def configure(config):
            config['metadata_domain'] = 'checkpoint-soft-index'
            config['matching'] = dict()
        with h.fixture(configure=configure) as (client, _):
            registration = client.begin_request('soft-schema')
            storage = json.loads(client.register_checkpoint_storage(registration, json.dumps(dict(
                parameter='soft-state', revision='r1', pages=1,
                fields=[dict(key=dict(field='state', rank=0), dtype='f32', shape=[4])],
                tiers=[], watermark_enabled=True, watermark_batch_pages=1))))
            client.release_request(registration)
            async def run():
                hashes = [str(n) for n in range(8)]
                async def publish(request, end):
                    write = json.loads(await call(client, 'write_checkpoint', request=request, end=end,
                        fields_json=json.dumps(storage['fields']), sources=[(torch.full((4,), float(end)), None)]))
                    submitted = json.loads(await call(client, 'submit_checkpoint_publication', request=request,
                        publication_json=json.dumps(dict(parameter=storage['parameter'], name='session', chain=storage['chain'],
                            writes=[write], policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                            accepted_end=end, hash_ids=hashes, expected=None, predecessor=None))))
                    return json.loads(await call(client, 'wait_checkpoint_publication', request=request, operation=submitted['operation']))
                async def selected(label, end):
                    reader = await call(client, 'begin_request', name=label)
                    query = dict(parameter=storage['parameter'], name='session', chain=storage['chain'],
                        max_end=end, hash_ids=hashes, members=[dict(key=storage['fields'][0]['key'], kind='checkpoint', optional=False)], other=[])
                    result = json.loads(await call(client, 'prepare_checkpoint_restore', request=reader,
                        query_json=json.dumps(query), fields_json=json.dumps(storage['fields'])))
                    await call(client, 'finish_request_named', name=label, cancel=False)
                    return result['end']
                first = await call(client, 'begin_request', name='first')
                await publish(first, 4)
                # Exactly one physical slot: writing anchor8 must evict anchor4.
                # The immutable predecessor index must not prevent this commit.
                await publish(first, 8)
                self.assertEqual(await selected('old-miss', 4), 0)
                self.assertEqual(await selected('new-hit', 8), 8)
                await call(client, 'finish_request_named', name='first', cancel=False)
                second = await call(client, 'begin_request', name='second')
                receipt = await publish(second, 4)
                self.assertFalse(receipt.get('reused', False))
                self.assertEqual(await selected('refreshed-hit', 4), 4)
                await call(client, 'finish_request_named', name='second', cancel=False)
            asyncio.run(asyncio.wait_for(run(), timeout=30))

    def test_latest_partial_eviction_restores_complete_earlier_checkpoint(self):
        def configure(config):
            config.update(metadata_domain='checkpoint-available-endpoint', matching=dict())
        with h.fixture(configure=configure) as (client, _):
            registration = client.begin_request('available-schema')
            storage = json.loads(client.register_checkpoint_storage(registration, json.dumps(dict(
                parameter='available-state', revision='r1', pages=2,
                fields=[dict(key=dict(field='state', rank=rank), dtype='f32', shape=[4]) for rank in range(2)],
                tiers=[], watermark_enabled=False, watermark_batch_pages=1))))
            client.release_request(registration)

            async def run():
                hashes = [str(n) for n in range(8)]
                writer = await call(client, 'begin_request', name='writer')
                writes = {}
                for end in (4, 8):
                    write = json.loads(await call(client, 'write_checkpoint', request=writer, end=end,
                        fields_json=json.dumps(storage['fields']), sources=[
                            (torch.full((4,), float(end * 10 + rank)), None) for rank in range(2)]))
                    writes[end] = write
                    submitted = json.loads(await call(client, 'submit_checkpoint_publication', request=writer,
                        publication_json=json.dumps(dict(parameter=storage['parameter'], name='session',
                            chain=storage['chain'], writes=[write],
                            policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                            accepted_end=end, hash_ids=hashes, expected=None, predecessor=None))))
                    await call(client, 'wait_checkpoint_publication', request=writer, operation=submitted['operation'])
                await call(client, 'finish_request_named', name='writer', cancel=False)
                # Lose only one rank of the latest endpoint. The earlier full
                # state remains available; never mix fields from the two ends.
                field = writes[8]['fields'][0]
                page = writes[8]['pages'][0]['page']
                await call(client, 'call_json', request=json.dumps(dict(method='evict',
                    resource=field['resource'], component=field['component'],
                    page_id=page['page_id'], pool=field['pool'])))
                reader = await call(client, 'begin_request', name='reader')
                query = dict(parameter=storage['parameter'], name='session', chain=storage['chain'],
                    max_end=8, hash_ids=hashes, members=[dict(key=f['key'], kind='checkpoint', optional=False)
                        for f in storage['fields']], other=[])
                restored = json.loads(await call(client, 'prepare_checkpoint_restore', request=reader,
                    query_json=json.dumps(query), fields_json=json.dumps(storage['fields'])))
                self.assertEqual(restored['end'], 4)
                capabilities = list({json.dumps(f['capability'], sort_keys=True): f['capability']
                                     for f in restored['fields']}.values())
                wire = json.dumps(capabilities)
                await call(client, 'prepare_workspace_grants', capabilities=wire, ordinal=0,
                           host=True, stream=0, read_only=True)
                try:
                    for field in restored['fields']:
                        claim = client.claim_workspace_grant(json.dumps(field['capability']),
                            ordinal=0, host=True, stream=0, read_only=True)
                        try:
                            target = torch.zeros(4)
                            await call(claim.grant, 'copy_to_tensors',
                                bindings=[(target, field['index'], field['offset'], None)])
                            self.assertTrue(torch.equal(target, torch.full((4,), float(40 + field['key']['rank']))))
                        finally:
                            claim.finish()
                finally:
                    await call(client, 'finish_workspace_grants', capabilities=wire)
                    await call(client, 'finish_request_named', name='reader', cancel=False)
            asyncio.run(asyncio.wait_for(run(), timeout=30))

    def test_queued_capture_cancel_releases_capacity_wait(self):
        def configure(config):
            config['metadata_domain'] = 'checkpoint-queue-cancel'
            config['matching'] = dict()
        with h.fixture(configure=configure) as (client, _):
            registration = client.begin_request('queued-schema')
            storage = json.loads(client.register_checkpoint_storage(registration, json.dumps(dict(
                parameter='queued-state', revision='r1', pages=1,
                fields=[dict(key=dict(field='state', rank=0), dtype='f32', shape=[4])],
                tiers=[], watermark_enabled=True, watermark_batch_pages=1))))
            client.release_request(registration)
            async def run():
                registry = h.native.NativePublicationRegistry()
                request = await call(client, 'begin_request', name='queued-writer')
                def submit(end):
                    publication = dict(parameter=storage['parameter'], name='queued-session', chain=storage['chain'],
                        writes=[], policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                        accepted_end=end, hash_ids=[str(n) for n in range(8)], expected=None, predecessor=None)
                    return registry.publish_checkpoint('queued-writer', 'queued-session', client, request,
                        json.dumps(storage['fields']), json.dumps(publication), [(torch.full((4,), float(end)), None)])
                first = submit(4)
                self.assertEqual(json.loads(await call(first, 'result'))['accepted_end'], 4)
                reader = await call(client, 'begin_request', name='held-anchor')
                query = dict(parameter=storage['parameter'], name='queued-session', chain=storage['chain'],
                    max_end=4, hash_ids=[str(n) for n in range(8)],
                    members=[dict(key=field['key'], kind='checkpoint', optional=False) for field in storage['fields']], other=[])
                selected = json.loads(await call(client, 'prepare_checkpoint_restore', request=reader,
                    query_json=json.dumps(query), fields_json=json.dumps(storage['fields'])))
                self.assertEqual(selected['end'], 4)
                pending = submit(6)
                # The only slot has an active restore reader for anchor4. There is no tier
                # into which to offload it, so capture6 must wait for capacity.
                await asyncio.sleep(0.02)
                self.assertFalse(pending.done())
                await call(client, 'cancel_named_request', name='queued-writer')
                with self.assertRaisesRegex(Exception, 'cancel'):
                    await asyncio.wait_for(call(pending, 'result'), timeout=5)
                await call(client, 'finish_request_named', name='held-anchor', cancel=True)
                registry.release(('queued-writer', 'queued-session'))
                await call(client, 'finish_request_named', name='queued-writer', cancel=True)
            asyncio.run(asyncio.wait_for(run(), timeout=15))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    h.native = h.load_extension(args.library.resolve(strict=True))
    h.daemon_binary = args.daemon.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
