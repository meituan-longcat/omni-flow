"""Native capacity quorum suspension and original request-scope cancellation."""
import argparse
import asyncio
import json
from pathlib import Path
import unittest

import test_native_client as base
from omni_flow.utils.native_runtime.asyncio import call_native


async def call(client, method, **kwargs):
    return await call_native(getattr(client, method + '_async'), base.native.NativeCompletionPort, **kwargs)


class CapacityAsync(unittest.TestCase):
    def test_two_members_reach_same_native_quorum(self):
        with base.fixture() as (client, config):
            peer = base.native.Client(config['socket'])
            async def scenario():
                requests = [owner.next_request_id() for owner in (client, peer)]
                results = await asyncio.wait_for(asyncio.gather(*[
                    call(owner, 'negotiate_capacity', request=request, name='revision:r2:kv',
                         page_size=4, proposed_page_count=count, expected_member_count=2, member_id=str(i))
                    for i, (owner, request, count) in enumerate(zip((client, peer), requests, (12, 8)))
                ]), 5)
                self.assertEqual(json.loads(results[0]), json.loads(results[1]))
                self.assertEqual(json.loads(results[0])['page_count'], 8)
                for owner, request in zip((client, peer), requests):
                    await call(owner, 'release_request', request=request)
            try:
                asyncio.run(scenario())
            finally:
                peer.close()

    def test_missing_member_wait_ends_on_original_request_cancellation(self):
        with base.fixture() as (client, _):
            async def scenario():
                request = client.next_request_id()
                pending = asyncio.create_task(call(client, 'negotiate_capacity', request=request,
                    name='revision:cancel:kv', page_size=4, proposed_page_count=8,
                    expected_member_count=2, member_id='first'))
                # An actual second async RPC progresses while quorum is absent.
                for _ in range(3):
                    await call(client, 'call_json', request=json.dumps({'method': 'health'}))
                self.assertFalse(pending.done())
                await call(client, 'cancel_request', request=request)
                with self.assertRaises(base.native.NativeCancelled):
                    await asyncio.wait_for(pending, 5)
                await call(client, 'release_request', request=request)
            asyncio.run(scenario())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
