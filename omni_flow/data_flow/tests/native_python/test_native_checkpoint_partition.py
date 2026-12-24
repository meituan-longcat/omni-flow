"""Canonical checkpoint bytes survive TP changes, block segmentation and offload."""
import asyncio
import json
import tempfile
import unittest

import torch
import test_native_client as h
from test_native_checkpoint_publication import call


class CheckpointPartitionTest(unittest.TestCase):
    def test_bidirectional_state_projection_with_small_file_backed_arena(self):
        with tempfile.TemporaryDirectory(prefix='partition-tier-') as disk:
            def configure(config):
                config.update(metadata_domain='partition-checkpoint', matching=dict())
            with h.fixture(configure=configure) as (client, _):
                def register(tp):
                    fields = []
                    for rank in range(tp):
                        for name, shape, axis, widths in [('conv', [3, 16 // tp], 1, [4, 4, 8]),
                                                          ('temporal', [4 // tp, 2, 3], 0, [4])]:
                            offset, ranges = 0, []
                            for width in widths:
                                ranges.append(dict(start=offset + rank * width // tp, length=width // tp))
                                offset += width
                            fields.append(dict(key=dict(field=name, rank=rank), dtype='f32', shape=shape,
                                contiguous_bytes=4, partition=dict(axis=axis, full_size=offset, ranges=ranges)))
                    request = client.begin_request(f'schema-{tp}')
                    try:
                        return json.loads(client.register_checkpoint_storage(request, json.dumps(dict(
                            parameter='state', revision='r1', pages=2, fields=fields,
                            arena=dict(block_bytes=32, alignment=4, blocks=18),
                            tiers=[dict(storage=dict(medium='file', directory=disk, volume='state', durability='buffered'),
                                        ratio=4, high_percent=75, low_percent=25)],
                            watermark_enabled=True, watermark_batch_pages=1))))
                    finally:
                        client.release_request(request)
                two, one = register(2), register(1)
                self.assertEqual(two['chain'], one['chain'])
                self.assertEqual(two['arena_layout']['payload_bytes'], 288)
                self.assertEqual(two['arena_layout'], one['arena_layout'])

                def values(end):
                    return dict(conv=torch.arange(48, dtype=torch.float32).reshape(3, 16) + end,
                                temporal=torch.arange(24, dtype=torch.float32).reshape(4, 2, 3) + end)

                def local(field, expected):
                    part = field['partition']
                    indices = torch.tensor([i for row in part['ranges']
                        for i in range(row['start'], row['start'] + row['length'])])
                    value = expected[field['key']['field']].index_select(part['axis'], indices)
                    # Exercise actual strided framework sources, not only memcpy.
                    if value.ndim == 2:
                        value = value.t().contiguous().t()
                    return value

                async def run():
                    hashes = [str(n) for n in range(40)]
                    async def publish(storage, end):
                        name = f'writer-{end}'
                        writer = await call(client, 'begin_request', name=name)
                        source = values(end)
                        fields = storage['fields']
                        write = json.loads(await call(client, 'write_checkpoint', request=writer, end=end,
                            fields_json=json.dumps(fields), sources=[(local(f, source), None) for f in fields]))
                        self.assertEqual(len(write['fields']), 2)
                        self.assertEqual({f['key']['rank'] for f in write['fields']}, {0})
                        submitted = json.loads(await call(client, 'submit_checkpoint_publication', request=writer,
                            publication_json=json.dumps(dict(parameter='state', name='session', chain=storage['chain'],
                                writes=[write], policy=dict(kind='interval_checkpoints', stride=4, save_terminal=True),
                                accepted_end=end, hash_ids=hashes, expected=None, predecessor=None))))
                        await call(client, 'wait_checkpoint_publication', request=writer, operation=submitted['operation'])
                        await call(client, 'finish_request_named', name=name, cancel=False)

                    async def restore(storage, end):
                        name = f'reader-{end}-{len(storage["fields"])}'
                        reader = await call(client, 'begin_request', name=name)
                        query = dict(parameter='state', name='session', chain=storage['chain'], max_end=end,
                            hash_ids=hashes, members=[dict(key=f['key'], kind='checkpoint', optional=False)
                                                    for f in storage['fields']], other=[])
                        result = json.loads(await call(client, 'prepare_checkpoint_restore', request=reader,
                            query_json=json.dumps(query), fields_json=json.dumps(storage['fields'])))
                        self.assertEqual(result['end'], end)
                        capabilities = list({json.dumps(f['capability'], sort_keys=True): f['capability']
                                             for f in result['fields']}.values())
                        wire = json.dumps(capabilities)
                        await call(client, 'prepare_workspace_grants', capabilities=wire, ordinal=0,
                                   host=True, stream=0, read_only=True)
                        try:
                            for field in result['fields']:
                                original = next(f for f in storage['fields'] if f['key'] == field['key'])
                                expected = local(original, values(end))
                                target = torch.empty_like(expected)
                                claim = client.claim_workspace_grant(json.dumps(field['capability']), ordinal=0,
                                    host=True, stream=0, read_only=True)
                                try:
                                    segments = [(s['index'], s['offset'], s['bytes']) for s in field['segments']]
                                    await call(claim.grant, 'copy_segments_to_tensors', bindings=[(target, segments, None)])
                                    self.assertTrue(torch.equal(target, expected), field['key'])
                                finally:
                                    claim.finish()
                        finally:
                            await call(client, 'finish_workspace_grants', capabilities=wire)
                            await call(client, 'finish_request_named', name=name, cancel=False)
                    for end in [4, 8, 12, 16]:
                        await publish(two if end % 8 else one, end)
                    # Revisit an evicted interval and restore each endpoint under
                    # both consumer layouts; publication rank count also changes.
                    for end in [4, 16, 8, 12]:
                        await restore(one, end)
                        await restore(two, end)
                asyncio.run(asyncio.wait_for(run(), timeout=60))
