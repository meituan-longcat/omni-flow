"""Single-MM metadata integration with no Redis process or Redis URL.

Reuses the normal history/KV suites, including real copy and cancellation.
Redis fault injection and multi-MM discovery belong to the Redis backend gate.
"""
import argparse
import functools
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_native_client as base
import test_native_kv_sequence as kv


class LocalMetadataStartupTest(unittest.TestCase):
    def test_ready_without_redis_process_or_url(self):
        with base.fixture(metadata_mode="local") as (client, config):
            health = json.loads(client.call_json('{"method":"health"}'))
            self.assertTrue(health["ready"])
            self.assertEqual(health["metadata_mode"], "local")
            self.assertFalse((Path(config["socket"]).parent / "redis.sock").exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--daemon", required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = Path(args.daemon).resolve(strict=True)
    base.cuda = base.gpu_history = args.cuda
    base.tcp = False  # A local authority deliberately has no other MM.
    suite = unittest.TestSuite()
    for cls in (LocalMetadataStartupTest, kv.KvSequenceTest):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    with patch.object(base, "fixture", functools.partial(base.fixture, metadata_mode="local")):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
