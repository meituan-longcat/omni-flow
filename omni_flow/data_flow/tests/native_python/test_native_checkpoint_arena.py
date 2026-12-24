"""Fixed-block shared checkpoint pool: segmented IO, padding and tier pressure."""
import argparse
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

import torch
import test_native_client as h
from omni_flow.utils.native_runtime.asyncio import call_native

async def call(owner, method, **kwargs):
    return await call_native(getattr(owner, method + '_async'), h.native.NativeCompletionPort, **kwargs)

class CheckpointArenaTest(unittest.TestCase):
    def test_shared_fixed_blocks_segmented_strided_roundtrip_and_file_pressure(self):
        with tempfile.TemporaryDirectory(prefix='arena-tier-') as disk:
            def configure(config):
                config['metadata_domain'] = 'checkpoint-arena'
                config['matching'] = dict()
            with h.fixture(configure=configure) as (client, _):
                registration = client.begin_request('arena-schema')
                schema = dict(parameter='arena-state', revision='r1', pages=999,
                    fields=[dict(key=dict(field='small', rank=0), dtype='f32', shape=[3]),
                            dict(key=dict(field='split', rank=0), dtype='f32', shape=[4, 5], contiguous_bytes=8),
                            dict(key=dict(field='other', rank=0), dtype='f32', shape=[6])],
                    arena=dict(block_bytes=32, alignment=8, blocks=5),
                    tiers=[dict(storage=dict(medium='file', directory=disk, volume='arena-test', durability='buffered'),
                                ratio=3, high_percent=75, low_percent=25)],
                    watermark_enabled=True, watermark_batch_pages=1)
                storage = json.loads(client.register_checkpoint_storage(registration, json.dumps(schema)))
                self.assertEqual(len({f['pool'] for f in storage['fields']}), 1)
                self.assertEqual([len(f['storage']['segments']) for f in storage['fields']], [1, 3, 1])
                self.assertEqual([f['bytes'] for f in storage['fields']], [12, 80, 24])
                client.release_request(registration)
                async def run():
                    hashes = [str(n) for n in range(32)]
                    writer = await call(client, 'begin_request', name='arena-writer')
                    for end in range(4, 33, 4):
                        sources = [torch.arange(3, dtype=torch.float32) + end,
                                   (torch.arange(40, dtype=torch.float32).reshape(5, 8)[:, ::2].t() + end),
                                   torch.arange(6, dtype=torch.float32) + end]
                        write = json.loads(await call(client, 'write_checkpoint', request=writer, end=end,
                            fields_json=json.dumps(storage['fields']), sources=[(value, None) for value in sources]))
                        self.assertEqual(len(write['pages']), 5)
                        self.assertTrue(all(p['allocation']['bytes'] == 32 for p in write['pages']))
                        submitted = json.loads(await call(client, 'submit_checkpoint_publication', request=writer,
                            publication_json=json.dumps(dict(parameter=storage['parameter'], name='session', chain=storage['chain'],
                                writes=[write], policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                                accepted_end=end, hash_ids=hashes, expected=None, predecessor=None))))
                        await call(client, 'wait_checkpoint_publication', request=writer, operation=submitted['operation'])
                    reader = await call(client, 'begin_request', name='arena-reader')
                    query = dict(parameter=storage['parameter'], name='session', chain=storage['chain'], max_end=32,
                        hash_ids=hashes, members=[dict(key=f['key'], kind='checkpoint', optional=False) for f in storage['fields']], other=[])
                    selected = json.loads(await call(client, 'prepare_checkpoint_restore', request=reader,
                        query_json=json.dumps(query), fields_json=json.dumps(storage['fields'])))
                    self.assertEqual(selected['end'], 32)
                    expected = dict(zip(['small', 'split', 'other'], sources))
                    capabilities = {json.dumps(field['capability'], sort_keys=True): field['capability'] for field in selected['fields']}
                    wire = json.dumps(list(capabilities.values()))
                    await call(client, 'prepare_workspace_grants', capabilities=wire, ordinal=0, host=True, stream=0, read_only=True)
                    for field in selected['fields']:
                        claim = client.claim_workspace_grant(json.dumps(field['capability']), ordinal=0, host=True, stream=0, read_only=True)
                        try:
                            name = field['key']['field']
                            target = torch.empty((5, 4), dtype=torch.float32).t() if name == 'split' else torch.empty_like(expected[name])
                            segments = [(s['index'], s['offset'], s['bytes']) for s in field['segments']]
                            # All segments are preflighted before writing anything.
                            bad = list(segments); bad[-1] = (bad[-1][0], bad[-1][1], bad[-1][2] + 4)
                            target.fill_(-19)
                            with self.assertRaises(Exception):
                                await call(claim.grant, 'copy_segments_to_tensors', bindings=[(target, bad, None)])
                            self.assertTrue(torch.all(target == -19))
                            await call(claim.grant, 'copy_segments_to_tensors', bindings=[(target, segments, None)])
                            self.assertTrue(torch.equal(target, expected[name]), name)
                            tail = field['segments'][-1]
                            if tail['bytes'] < 32:
                                physical = torch.empty(32, dtype=torch.uint8)
                                await call(claim.grant, 'copy_to_tensor', tensor=physical, index=tail['index'], offset=0, stream=None)
                                self.assertTrue(torch.all(physical[tail['bytes']:] == 0))
                        finally:
                            claim.finish()
                    await call(client, 'finish_workspace_grants', capabilities=wire)
                    await call(client, 'finish_request_named', name='arena-reader', cancel=False)
                    await call(client, 'finish_request_named', name='arena-writer', cancel=False)
                asyncio.run(asyncio.wait_for(run(), timeout=60))

    def test_two_writers_share_exactly_one_snapshot_capacity_atomically(self):
        def configure(config):
            config['metadata_domain']='checkpoint-arena-atomic'
            config['matching']=dict()
        with h.fixture(configure=configure) as (client,_):
            registration=client.begin_request('atomic-schema')
            storage=json.loads(client.register_checkpoint_storage(registration,json.dumps(dict(
                parameter='atomic-arena',revision='r1',pages=1,
                fields=[dict(key=dict(field=name,rank=0),dtype='f32',shape=[130],contiguous_bytes=4) for name in ['a','b']],
                arena=dict(block_bytes=4,alignment=4,blocks=260),tiers=[],watermark_enabled=True,watermark_batch_pages=1))))
            client.release_request(registration)
            async def run():
                async def produce(name):
                    request=await call(client,'begin_request',name=name)
                    write=json.loads(await call(client,'write_checkpoint',request=request,end=4,
                        fields_json=json.dumps(storage['fields']),sources=[(torch.arange(130,dtype=torch.float32),None) for _ in range(2)]))
                    submitted=json.loads(await call(client,'submit_checkpoint_publication',request=request,
                        publication_json=json.dumps(dict(parameter=storage['parameter'],name=name,chain=storage['chain'],writes=[write],
                            policy=dict(kind='interval_checkpoints',stride=4,save_terminal=True),accepted_end=4,
                            hash_ids=['1','2','3','4'],expected=None,predecessor=None))))
                    await call(client,'wait_checkpoint_publication',request=request,operation=submitted['operation'])
                    await call(client,'finish_request_named',name=name,cancel=False)
                await asyncio.gather(produce('first'),produce('second'))
            asyncio.run(asyncio.wait_for(run(),timeout=30))

    def test_rejects_unsplittable_payload_and_insufficient_joint_capacity(self):
        with h.fixture() as (client, _):
            registration = client.begin_request('invalid-arena')
            schema = dict(parameter='invalid-arena', revision='r1', pages=2,
                fields=[dict(key=dict(field='state', rank=0), dtype='f32', shape=[20])],
                arena=dict(block_bytes=32, alignment=8, blocks=3), tiers=[], watermark_enabled=False, watermark_batch_pages=1)
            with self.assertRaisesRegex(Exception, 'contiguous'):
                client.register_checkpoint_storage(registration, json.dumps(schema))
            schema['fields'][0]['contiguous_bytes'] = 8
            schema['arena']['blocks'] = 2
            with self.assertRaisesRegex(Exception, 'joint snapshot'):
                client.register_checkpoint_storage(registration, json.dumps(schema))
            client.release_request(registration)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    h.native = h.load_extension(args.library.resolve(strict=True))
    h.daemon_binary = args.daemon.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
