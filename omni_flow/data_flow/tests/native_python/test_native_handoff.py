"""Original takeover invariants through real native Tmp request scopes."""
import argparse
import asyncio
import copy
import gc
import json
from pathlib import Path
import unittest

import test_native_client as harness
from test_native_grants import configure
from test_native_resources import adapter
from omni_flow.data_flow.client.types import AllocationInfo


class NativeHandoffTest(unittest.TestCase):
    def test_source_subview_cannot_escape_original_tensor_into_slot_padding(self):
        import torch
        for shape, offset in (([8], 0), ([1], 16)):
            with self.subTest(shape=shape, offset=offset), harness.fixture(configure=configure) as (client, _):
                resources = adapter(client)
                source = client.begin_request("source")
                target = client.begin_request("target")
                value = resources.create_output("value", source, (4,), torch.float32, "cpu")
                value.fill_(31)
                metadata = resources.wrap_output_for_return({"value": value})
                del value
                gc.collect()
                invalid = copy.deepcopy(metadata)
                invalid["value"][0].source["view"].update(shape=shape, offset=offset)
                with self.assertRaises(ValueError):
                    resources.copy_output_to_input(target, None, invalid)
                value = asyncio.run(resources.get_real_tensor_async(metadata))["value"]
                self.assertEqual(value.tolist(), [31.] * 4)
                del value
                gc.collect()
                resources.release_tmp_cache(target)
                resources.release_tmp_cache(source)
                client.end_request_named("target", None, True)
                client.end_request_named("source")
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_batch_handoff_rejects_closed_target_atomically_and_preserves_source(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            source, healthy, closed = [client.begin_request(name) for name in ("batch", "healthy", "closed")]
            value = resources.create_output("source", source, (4,), torch.float32, "cpu")
            value.fill_(29)
            metadata = resources.wrap_output_for_return({"source": value})
            source_name = metadata["source"][0].source["name"]
            del value
            gc.collect()
            client.end_request_named("closed", None, True)
            epoch, owner_id = client.owner
            owner = dict(epoch=epoch, id=owner_id)
            targets = [dict(owner=owner, request=target, names=[[source_name, "received"]])
                       for target in (healthy, closed)]
            with self.assertRaises(RuntimeError):
                resources._resources.transfer_outputs(source, json.dumps(targets), False)
            with self.assertRaises(harness.native.NativeNotFound):
                resources._resources.describe_output(healthy, "received")
            value = asyncio.run(resources.get_real_tensor_async(metadata))["source"]
            self.assertEqual(value.tolist(), [29.] * 4)
            del value
            # V2 is stronger than the old partial-member journal: install all
            # targets atomically, or retain the source and install none.
            resources._resources.transfer_outputs(source, json.dumps(targets[:1]), False)
            resources.release_tmp_cache(source)
            client.end_request_named("batch")
            resource = resources._resources.get_output(healthy, "received", "cpu")
            value = torch.utils.dlpack.from_dlpack(resource.dlpack())
            self.assertEqual(value.view(torch.float32).tolist(), [29.] * 4)
            del value, resource
            gc.collect()
            resources.release_tmp_cache(healthy)
            client.end_request_named("healthy")
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_unmanaged_failure_does_not_recycle_a_still_live_tensor(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request("live-view")
            value = resources.create_output("live", request, (4,), torch.float32, "cpu")
            value.fill_(23)
            with self.assertRaises(TypeError) as caught:
                resources.copy_output_to_input(request, None, {"bad": [object()]})
            self.assertTrue(any("live views" in note for note in caught.exception.__notes__))
            self.assertEqual(value.tolist(), [23.] * 4)
            self.assertGreater(harness.call(client, "health")["tmp_used_bytes"], 0)
            del value
            gc.collect()
            resources.release_tmp_cache(request)
            client.end_request_named("live-view", None, True)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_failed_receive_only_supervisor_cancels_managed_scope(self):
        import torch
        for managed in (False, True):
            with self.subTest(managed=managed), harness.fixture(configure=configure) as (client, _):
                resources = adapter(client)
                request = client.begin_request("receive")
                sibling = resources.create_output("sibling", request, (4,), torch.float32, "cpu")
                sibling.fill_(19)
                metadata = resources.wrap_output_for_return({"sibling": sibling})
                del sibling
                gc.collect()
                with self.assertRaises(TypeError):
                    resources.copy_output_to_input(request, None, {
                        "inline": [AllocationInfo([1], "torch.float32", "cpu", value=[3.])],
                        "bad": [object()]},
                                                   managed_cleanup=managed)
                if managed:
                    value = asyncio.run(resources.get_real_tensor_async(metadata))["sibling"]
                    self.assertEqual(value.tolist(), [19.0] * 4)
                    del value
                else:
                    with self.assertRaises(RuntimeError):
                        asyncio.run(resources.get_real_tensor_async(metadata))
                resources.release_tmp_cache(request)
                client.end_request_named("receive", None, True)
                self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_stale_local_source_fails_without_fallback_or_target_cancellation(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            source = client.begin_request("source")
            target = client.begin_request("target")
            value = resources.create_output("value", source, (4,), torch.float32, "cpu")
            value.fill_(7)
            metadata = resources.wrap_output_for_return({"value": value})
            del value
            gc.collect()
            resources.release_tmp_cache(source)
            client.end_request_named("source")
            with self.assertRaises(RuntimeError):
                resources.copy_output_to_input(target, None, metadata, managed_cleanup=True)
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)
            # Failure neither fabricates a copy nor destroys the supervisor's
            # still-live target scope; a fresh real allocation remains usable.
            fresh = resources.create_output("fresh", target, (4,), torch.float32, "cpu")
            fresh.fill_(11)
            self.assertEqual(fresh.tolist(), [11.0] * 4)
            del fresh
            gc.collect()
            resources.release_tmp_cache(target)
            client.end_request_named("target")
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)

    def test_three_scopes_keep_content_until_last_local_holder_releases(self):
        import torch
        with harness.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            first, second, third = [client.begin_request(name) for name in ("a", "b", "c")]
            value = resources.create_output("value", first, (4,), torch.float32, "cpu")
            value.copy_(torch.arange(4, dtype=torch.float32))
            metadata = resources.wrap_output_for_return({"value": value})
            del value
            gc.collect()
            middle = resources.copy_output_to_input(second, None, metadata, managed_cleanup=True)
            resources.release_tmp_cache(first)
            client.end_request_named("a")
            final = resources.copy_output_to_input(third, None, middle, managed_cleanup=True)
            resources.release_tmp_cache(second)
            client.end_request_named("b")
            actual = asyncio.run(resources.get_real_tensor_async(final))["value"]
            self.assertEqual(actual.tolist(), [0., 1., 2., 3.])
            self.assertGreater(harness.call(client, "health")["tmp_used_bytes"], 0)
            del actual
            gc.collect()
            resources.release_tmp_cache(third)
            client.end_request_named("c")
            self.assertEqual(harness.call(client, "health")["tmp_used_bytes"], 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    args = parser.parse_args()
    harness.native = harness.load_extension(args.library)
    harness.daemon_binary = args.daemon
    unittest.main(argv=[__file__], verbosity=2)
