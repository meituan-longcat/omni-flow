"""Exercise the rebuilt PyO3 boundary, not a previously installed wheel."""
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest


@unittest.skipUnless(os.environ.get("OMNI_FLOW_TEST_CONTROL_LIBRARY"), "set rebuilt control cdylib path")
class NativeStartupTest(unittest.TestCase):
    def test_shared_connector_serves_startup_barrier_and_registry(self):
        spec = importlib.util.spec_from_file_location("_native", os.environ["OMNI_FLOW_TEST_CONTROL_LIBRARY"])
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        with tempfile.TemporaryDirectory(prefix="omni-native-redis-") as root:
            socket = Path(root) / "redis.sock"
            process = subprocess.Popen([os.environ["REDIS_SERVER_BIN"], "--port", "0", "--unixsocket", str(socket),
                "--save", "", "--appendonly", "no"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=root)
            try:
                deadline = time.monotonic() + 5
                while not socket.exists():
                    self.assertIsNone(process.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                connection = f"redis+unix://{socket}"
                client = native.NativeRedisStartupClient(connection)
                self.assertEqual(client.incrby("barrier", 2), 2)
                self.assertTrue(client.expire("barrier", 10))
                self.assertEqual(client.get("barrier"), "2")
                self.assertTrue(client.hsetnx("proposals", "member", '{"capacity":1}'))
                self.assertFalse(client.hsetnx("proposals", "member", "different"))
                self.assertEqual(client.hgetall("proposals"), {"member": '{"capacity":1}'})
                registry = native.NativeServiceRegistry.connect(role_name="probe", ip="127.0.0.1", port=1,
                    dp_size=1, redis_connection=connection, query_interval=-1)
                registry.stop()
            finally:
                process.terminate()
                process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
