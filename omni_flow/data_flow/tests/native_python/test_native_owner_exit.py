"""Hard process exit releases completed Tmp/global ownership via owner EOF."""
import argparse
import ctypes
import os
import json
import multiprocessing
from pathlib import Path
import signal
import time
import unittest
import test_native_client as base


def hold_import_until_killed(library, socket, authority, ready):
    native = base.load_extension(Path(library))
    client = native.Client(socket)
    lease = client.import_sequence_forward(authority)
    ready.send(json.loads(lease.summary_json)['input_ids'])
    while True:
        signal.pause()


def hold_until_killed(library, socket, ready, inherit=False):
    os.setsid()
    native = base.load_extension(Path(library))
    client = native.Client(socket)
    request = client.begin_request('role-work', 'session')
    owner = base.owner(client)
    base.call(client, 'global', request=dict(operation='acquire', owner=owner,
        request=request, items=[dict(resource='state', component='data', page_id=1, pool='cpu')]))
    base.call(client, 'tmp', request=dict(operation='publish', owner=owner,
        request=request, outputs=[dict(name='output', bytes=[7] * 32)]))
    keeper = None
    if inherit:
        keeper = os.fork()
        if keeper == 0:
            ready.close()
            while True:
                signal.pause()
    ready.send(keeper or True)
    while True:
        signal.pause()


class OwnerExitTest(unittest.TestCase):
    def test_sigkill_releases_completed_tmp_and_global_references(self):
        self.check_exit(False)

    def test_sigkill_creator_releases_resources_with_inherited_socket_alive(self):
        self.check_exit(True)

    def check_exit(self, inherit):
        libc = ctypes.CDLL(None, use_errno=True)
        previous = ctypes.c_int()
        self.assertEqual(libc.prctl(37, ctypes.byref(previous), 0, 0, 0), 0)
        self.assertEqual(libc.prctl(36, 1, 0, 0, 0), 0)
        keeper = None
        with base.kv_fixture() as (client, config):
            base.call(client, 'initialize', resource='state', component='data', page_id=1, pool='cpu', bytes=[5] * 32)
            context = multiprocessing.get_context('spawn')
            receiver, sender = context.Pipe(duplex=False)
            child = context.Process(target=hold_until_killed,
                args=(base.native.__file__, config['socket'], sender, inherit))
            child.start()
            try:
                self.assertTrue(receiver.poll(20), 'child never acquired resources')
                reply = receiver.recv()
                self.assertTrue(reply)
                if inherit:keeper = reply
                self.assertEqual(base.call(client, 'health')['tmp_used_bytes'], 32)
                with self.assertRaises(RuntimeError):
                    base.call(client, 'evict', resource='state', component='data', page_id=1, pool='cpu')
                child.kill(); child.join(10)
                self.assertEqual(child.exitcode, -signal.SIGKILL)
                if keeper:
                    self.assertEqual(os.getpgid(keeper), child.pid, 'descendant must still hold inherited socket')
                deadline = time.monotonic() + 10
                while True:
                    used = base.call(client, 'health')['tmp_used_bytes']
                    try:
                        base.call(client, 'evict', resource='state', component='data', page_id=1, pool='cpu')
                        freed = True
                    except RuntimeError:
                        freed = False
                    if used == 0 and freed:
                        break
                    self.assertLess(time.monotonic(), deadline, 'owner EOF did not release Tmp/global resources')
                    time.sleep(.01)
                self.assertTrue(base.call(client, 'health')['ready'], 'other owners remain available')
            finally:
                if child.is_alive():child.kill();child.join(10)
                if keeper:
                    os.killpg(child.pid, signal.SIGKILL)
                    os.waitpid(keeper, 0)
                receiver.close();sender.close()
                self.assertEqual(libc.prctl(36, previous.value, 0, 0, 0), 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
