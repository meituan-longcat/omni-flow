"""Real CUDA fences must not make tensor inspection monopolize the GIL."""
import argparse
import json
from pathlib import Path
import threading
import time
import unittest

import test_native_client as base
from test_native_grants import configure


class MappingGilTest(unittest.TestCase):
    def during_fence(self, close, inspect):
        import torch
        entered, finished, progress = (threading.Event() for _ in range(3))
        errors, progress_times = [], []

        def worker_body():
            entered.set()
            try:
                close()
            except BaseException as error:
                errors.append(repr(error))
            finally:
                finished.set()

        def witness():
            time.sleep(.1)
            progress_times.append(time.monotonic())
            progress.set()

        # No mapped tensor is accessed: this independent kernel keeps the
        # actual context/event fence pending for a bounded time.
        torch.cuda._sleep(2_000_000_000)
        worker = threading.Thread(target=worker_body)
        watcher = threading.Thread(target=witness)
        worker.start()
        try:
            self.assertTrue(entered.wait(2))
            time.sleep(.05)
            self.assertFalse(finished.is_set(), "CUDA fence finished before contention")
            started = time.monotonic()
            watcher.start()
            inspect()
            elapsed = time.monotonic() - started
            self.assertGreater(elapsed, .5, "native wait too short to validate GIL contention")
            watcher.join(2)
            self.assertTrue(progress.is_set(), f"Python witness blocked for {elapsed:.3f}s")
            print(json.dumps(dict(native_wait_s=elapsed, witness_s=progress_times[0]-started)), flush=True)
            self.assertLess(progress_times[0]-started, .5, "Python witness delayed by native wait")
        finally:
            worker.join(10)
            if watcher.ident is not None:
                watcher.join(10)
            torch.cuda.synchronize()
        self.assertFalse(worker.is_alive())
        self.assertFalse(errors)

    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires a visible CUDA device for real fence contention")
        torch.cuda.init()
        torch.cuda._sleep(1)  # Warm the kernel before the shutdown window.
        torch.cuda.synchronize()

    def test_mapping_access_during_real_cuda_close(self):
        for attribute in ("bytes", "page_bytes", "dlpack"):
            with self.subTest(attribute=attribute), base.fixture(device=True) as (client, _):
                pool = client.map_pool(1, 1, "gpu")
                spec = '{"dtype":"u8","shape":[32]}'
                capsule = pool.dlpack(spec)
                del capsule

                def inspect():
                    if attribute == "dlpack":
                        with self.assertRaisesRegex(RuntimeError, "native pool is closed"):
                            pool.dlpack(spec)
                    else:
                        self.assertEqual(getattr(pool, attribute), 512 if attribute == "bytes" else 32)

                self.during_fence(pool.close, inspect)
                self.assertEqual(json.loads(client.operation(1, 1).result(5))["state"], "pool_closed")
                client.release_request(1)

    def test_resource_export_during_real_producer_fence(self):
        import torch
        with base.fixture(device=True, configure=configure) as (client, _):
            resources = client.resources(json.dumps(dict(model="gil-probe", revision="v1",
                devices={"cuda:0": dict(weight="gpu_weights", tmp="gpu")})))
            request = client.next_request_id()
            view, = resources.create_outputs(request, ["output"], '[{"dtype":"u8","shape":[32]}]', "cuda:0")
            capsule = view.dlpack()
            del capsule
            stream = torch.cuda.current_stream().cuda_stream

            def inspect():
                capsule = view.dlpack()
                self.assertEqual(view.live_views, 1)
                del capsule
                self.assertEqual(view.live_views, 0)

            try:
                self.during_fence(lambda: resources.finish_output(request, "output", stream), inspect)
            finally:
                resources.close(json.dumps({"0": stream}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
