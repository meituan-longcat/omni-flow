"""Streaming snapshots retain the producer until its original owner finishes."""
import asyncio
import gc
import unittest

import test_native_client as harness
from test_native_grants import configure
from test_native_resources import adapter


class TmpStreamFinishTest(unittest.TestCase):
    def test_frames_do_not_finish_producer_and_normal_terminal_preserves_consumer(self):
        import torch
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        with harness.fixture(configure=configure) as (control, config):
            calls = []
            def capture(message):
                calls.append(message)
            with harness.rpc_barrier_proxy(config["socket"], capture) as socket_path:
                client = harness.native.Client(socket_path)
                resources = adapter(client)
                writer = client.begin_request("stream-writer", "session")
                reader = client.begin_request("stream-reader", "session")
                manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
                manager._native_client = client
                manager._sequence_cleanup = harness.native.NativeSequenceCleanup()
                manager._request_cleanup = harness.native.NativeRequestCleanup(
                    resources._resources, manager._sequence_cleanup)

                def writer_calls():
                    return [m["request"]["operation"] for m in calls
                            if m.get("method") == "tmp" and m.get("request", {}).get("request") == writer]

                async def exercise():
                    tensor = await resources.create_output_async("数" * 153, writer, (8,), torch.int64, "cpu")
                    tensor[:4].fill_(11)
                    first = await resources.wrap_output_for_return_async({"x": tensor[:4]})
                    # Only the previously unpublished range may still change.
                    tensor[4:].fill_(29)
                    second = await resources.wrap_output_for_return_async({"x": tensor[4:]})
                    repeated = await resources.wrap_output_for_return_async({"x": tensor[:4]})
                    self.assertEqual(first["x"][0].source, repeated["x"][0].source)
                    self.assertLessEqual(len(first["x"][0].source["name"].encode("utf-8")), 480)
                    operations = writer_calls()
                    self.assertEqual(operations.count("publish_completed_tensors"), 2)
                    self.assertNotIn("borrow_tensors", operations)
                    self.assertNotIn("retire_operations", operations)
                    report = harness.call(client, "transfer", request=dict(operation="poll_request",
                        owner=harness.owner(client), request=writer))["operations"]
                    self.assertEqual(len(report), 1)
                    self.assertEqual(report[0]["status"]["state"], "running")
                    left = await resources.copy_output_to_input_async(reader, None, first)
                    right = await resources.copy_output_to_input_async(reader, None, second)
                    del tensor
                    gc.collect()
                    finished = await manager.finish_request_async("stream-writer", "session")
                    self.assertTrue(finished["released"])
                    self.assertNotIn("cancel_producers", writer_calls())
                    self.assertIsNone(client.cleanup_request_id("stream-writer", "session"))
                    # The downstream aliases retain bytes after the source owner
                    # finishes; producer retirement is not global deallocation.
                    a = (await resources.get_real_tensor_async(left))["x"]
                    b = (await resources.get_real_tensor_async(right))["x"]
                    self.assertEqual(a.tolist(), [11] * 4)
                    self.assertEqual(b.tolist(), [29] * 4)
                    del a, b
                    await resources.release_tmp_cache_async(reader)
                    resources.close_resources()
                    self.assertEqual(harness.call(control, "health")["tmp_used_bytes"], 0)
                try:
                    asyncio.run(exercise())
                finally:
                    client.close()
