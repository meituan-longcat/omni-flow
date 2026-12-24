"""Real native bounded row reuse and publication pump, with a single source row."""
import argparse
import asyncio
import json
from pathlib import Path
import tempfile
import threading
import unittest

import torch
import test_native_client as h
from omni_flow.utils.native_runtime.asyncio import call_native


async def call(owner, method, **kwargs):
    return await call_native(getattr(owner, method + '_async'), h.native.NativeCompletionPort, **kwargs)


class CheckpointStagingTest(unittest.TestCase):
    def test_single_row_reused_only_after_native_publication_fence(self):
        with tempfile.TemporaryDirectory(prefix='bounded-staging-') as disk:
            def configure(config):
                config['metadata_domain'] = 'checkpoint-staging'
                config['matching'] = dict()
                config['registration'].update(max_pools=16, max_resources=16)
            with h.fixture(configure=configure) as (client, _):
                registration = client.begin_request('staging-schema')
                storage = json.loads(client.register_checkpoint_storage(registration, json.dumps(dict(
                    parameter='state', revision='r1', pages=2,
                    fields=[dict(key=dict(field='state', rank=0), dtype='f32', shape=[4])],
                    tiers=[dict(storage=dict(medium='file', directory=disk, volume='staging', durability='buffered'),
                                ratio=8, high_percent=75, low_percent=25)],
                    watermark_enabled=True, watermark_batch_pages=1))))
                client.release_request(registration)

                async def run():
                    request = await call(client, 'begin_request', name='staging-writer')
                    async def command(operation, **arguments):
                        return json.loads(await call(client, 'checkpoint_staging', command_json=json.dumps(
                            dict(operation=operation, request=request, stream=1, **arguments))))
                    await command('register_checkpoint_staging', declaration=dict(rows=1, participants=[0], first_end=4, stride=4))
                    registry = h.native.NativePublicationRegistry()
                    buffer = torch.zeros(4)
                    pointer = buffer.data_ptr()
                    main_thread = threading.get_ident()
                    captures = []
                    def capture(*, end, row):
                        self.assertNotEqual(threading.get_ident(), main_thread)
                        self.assertEqual(row, 0)
                        self.assertEqual(buffer.data_ptr(), pointer)
                        self.assertTrue(torch.equal(buffer, torch.full((4,), float(end))))
                        captures.append(end)
                        return [(buffer, None)]
                    template = dict(parameter=storage['parameter'], name='staging-session', chain=storage['chain'],
                        writes=[], policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                        accepted_end=0, hash_ids=[], expected=None, predecessor=None)
                    future = registry.start_checkpoint_staging('staging-writer', 'staging-session', client,
                        request, json.dumps(storage['fields']), json.dumps(template), capture, 1)
                    for end in [4, 8, 12, 16]:
                        row = await command('acquire_checkpoint_staging', participant=0, end=end)
                        self.assertEqual(row['row'], 0)
                        buffer.fill_(end)
                        await command('complete_checkpoint_staging', participant=0, end=end, hashes=None)
                        await command('authorize_checkpoint_staging', accepted_end=end, hashes=[str(i) for i in range(end)])
                    await command('close_checkpoint_staging', accepted_end=16, abort=False)
                    receipt = json.loads(await call(future, 'result'))
                    self.assertEqual(receipt['published_through'], 16)
                    self.assertEqual(receipt['count'], 4)
                    self.assertEqual(captures, [4, 8, 12, 16])
                    self.assertEqual(receipt['last_receipt']['accepted_end'], 16)
                    registry.release(('staging-writer', 'staging-session'))
                    await call(client, 'finish_request_named', name='staging-writer', cancel=False)
                asyncio.run(run())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    h.native = h.load_extension(args.library.resolve(strict=True))
    h.daemon_binary = args.daemon.resolve(strict=True)
    h.cuda = False
    unittest.main(argv=[__file__], verbosity=2)
