"""Opt-in persisted AOF compatibility check across two Redis server versions."""
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

from omni_flow.utils.redis_management.tooling import admin_client, RedisError


@unittest.skipUnless(os.environ.get("OMNI_FLOW_TEST_PREVIOUS_REDIS_SERVER") and
                     os.environ.get("REDIS_SERVER_BIN"), "set old and new Redis binaries")
class UpgradeTest(unittest.TestCase):
    def test_previous_aof_reopens_with_current_server(self):
        with tempfile.TemporaryDirectory(prefix="omni-redis-upgrade-") as directory:
            socket = Path(directory) / "redis.sock"
            for index, binary in enumerate([os.environ["OMNI_FLOW_TEST_PREVIOUS_REDIS_SERVER"],
                                            os.environ["REDIS_SERVER_BIN"]]):
                process = subprocess.Popen([
                    binary, "--port", "0", "--unixsocket", str(socket),
                    "--dir", directory, "--save", "", "--appendonly", "yes",
                    "--appendfsync", "always",
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                client = admin_client(connection=f"unix://{socket}")
                try:
                    deadline = time.monotonic() + 10
                    while True:
                        self.assertIsNone(process.poll(), "Redis exited during startup")
                        try:
                            if client.ping():
                                break
                        except RedisError:
                            pass
                        self.assertLess(time.monotonic(), deadline, "Redis did not start")
                        time.sleep(.05)
                    if index == 0:
                        client.set("revision", "42")
                        client.hset("metadata", mapping={"owner": "node-a", "payload": "value"})
                        client.set("lease", "active", ex=300)
                        client.eval("return redis.call('INCR', KEYS[1])", 1, "sequence")
                    else:
                        self.assertEqual(client.get("revision"), "42")
                        self.assertEqual(client.hgetall("metadata"), {"owner": "node-a", "payload": "value"})
                        self.assertGreater(client.ttl("lease"), 0)
                        self.assertEqual(client.incr("sequence"), 2)
                finally:
                    client.close()
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                        self.fail("Redis did not shut down cleanly")
                self.assertEqual(process.returncode, 0)
