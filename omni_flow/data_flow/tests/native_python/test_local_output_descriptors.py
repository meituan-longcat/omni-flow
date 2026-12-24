"""Held output metadata is local; consuming its binding still needs MM admission."""
import argparse
import gc
import json
from pathlib import Path
import unittest

import test_native_client as harness
from test_native_grants import configure
from test_native_resources import adapter


class LocalOutputDescriptorTest(unittest.TestCase):
    def test_ready_descriptors_skip_rpc_and_cancelled_binding_cannot_be_copied(self):
        import torch
        devices = ["cpu"] + (["cuda:0"] if harness.cuda else [])
        for device in devices:
            with self.subTest(device=device), harness.fixture(
                    device=device != "cpu", configure=configure) as (control, config):
                calls = []
                def capture(message):
                    if message.get("method") == "tmp":
                        calls.append(message.get("request", {}).get("operation"))
                with harness.rpc_barrier_proxy(config["socket"], capture) as socket_path:
                    client = harness.native.Client(socket_path)
                    resources = adapter(client, device=device)
                    request = client.begin_request("held-descriptor")
                    target = client.begin_request("descriptor-consumer")
                    try:
                        tensors = resources.create_outputs([
                            dict(param_name=name, req_id=request, shape=(8,),
                                 dtype=torch.int64, device=device) for name in ("a", "b")])
                        for tensor in tensors:
                            tensor.fill_(19)
                        del tensor
                        for name in ("a", "b"):
                            resources.finish_output(name, request, device)
                        physical = tensors[0].__data_flow_v2_resource__.output_name
                        before = len(calls)
                        a = resources.describe_output("a", request)
                        b = resources.describe_output("b", request)
                        batch = json.loads(resources._resources.describe_outputs(request, ["b", "a", "b"]))
                        self.assertEqual(batch, [b, a, b])
                        self.assertEqual(len(calls), before, "held metadata must not perform a layout RPC")
                        client.cancel_request(request)
                        before = len(calls)
                        self.assertEqual(resources.describe_output("a", request), a)
                        self.assertEqual(json.loads(resources._resources.describe_outputs(request, ["b", "a"])), [b, a])
                        self.assertEqual(len(calls), before)
                        # No tensor access is attempted after cancellation. The
                        # descriptor itself never admits a physical consumer.
                        with self.assertRaises(harness.native.NativeCancelled):
                            resources.copy_outputs(target, harness.owner(client), request,
                                                   [[physical, "copied"]], device)
                        del tensors
                        gc.collect()
                        resources.release_tmp_cache(request)
                        resources.release_tmp_cache(target)
                        resources.close_resources()
                        self.assertEqual(harness.call(control, "health")["tmp_used_bytes"], 0)
                    finally:
                        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--tcp", action="store_true")
    args = parser.parse_args()
    harness.native = harness.load_extension(args.library.resolve(strict=True))
    harness.daemon_binary = args.daemon.resolve(strict=True)
    harness.cuda = args.cuda
    harness.tcp = args.tcp
    unittest.main(argv=[__file__], verbosity=2)
