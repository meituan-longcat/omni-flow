"""Aborted streams settle their original MM owner after the last business frame."""
import asyncio
import gc
import unittest

import test_native_client as harness
from test_native_grants import configure
from test_native_resources import adapter


def cleanup_manager(client, resources):
    from omni_flow.data_flow.client.manager import NativeDataFlowManager
    manager = NativeDataFlowManager.__new__(NativeDataFlowManager)
    manager._native_client = client
    manager._sequence_cleanup = harness.native.NativeSequenceCleanup()
    manager._request_cleanup = harness.native.NativeRequestCleanup(
        resources._resources, manager._sequence_cleanup, resources._cleanup_stream_binding)
    return manager


def producer_operations(client, request):
    return harness.call(client, "transfer", request=dict(operation="poll_request",
        owner=harness.owner(client), request=request))["operations"]


class TmpStreamAbnormalFinishTest(unittest.TestCase):
    def test_multiframe_failure_and_task_cancel_keep_admitted_readers_alive(self):
        import torch
        for outcome in ("failure", "cancel"):
            with self.subTest(outcome=outcome), harness.fixture(configure=configure) as (control, config):
                calls = []
                with harness.rpc_barrier_proxy(config["socket"], calls.append) as socket_path:
                    client = harness.native.Client(socket_path)
                    resources = adapter(client)
                    writer = client.begin_request("aborted-stream", "session")
                    reader = client.begin_request("surviving-reader", "session")
                    manager = cleanup_manager(client, resources)

                    def writer_calls():
                        return [message["request"]["operation"] for message in calls
                                if message.get("method") == "tmp"
                                and message.get("request", {}).get("request") == writer]

                    async def exercise():
                        aliases = []
                        two_frames = asyncio.Event()
                        suspended = asyncio.Event()
                        cleanup = []

                        async def frames():
                            tensor = await resources.create_output_async(
                                "rows", writer, (8,), torch.int64, "cpu")
                            try:
                                for start, value in ((0, 13), (4, 31)):
                                    tensor[start:start + 4].fill_(value)
                                    yield await resources.wrap_output_for_return_async(
                                        {"x": tensor[start:start + 4]})
                                if outcome == "failure":
                                    raise RuntimeError("business failed after two frames")
                                await suspended.wait()
                            finally:
                                # The native terminal may release the producer
                                # immediately; close business views first.
                                tensor = None

                        async def consume():
                            stream = frames()
                            try:
                                async for frame in stream:
                                    aliases.append(await resources.copy_output_to_input_async(
                                        reader, None, frame))
                                    self.assertNotIn("retire_operations", writer_calls())
                                    self.assertNotIn("cancel_producers", writer_calls())
                                    reports = producer_operations(client, writer)
                                    self.assertEqual(len(reports), 1)
                                    self.assertEqual(reports[0]["status"]["state"], "running")
                                    if len(aliases) == 2:
                                        two_frames.set()
                            finally:
                                await stream.aclose()
                                gc.collect()
                                cleanup.append(await manager.finish_request_async(
                                    "aborted-stream", "session", cancel=True))

                        task = asyncio.create_task(consume())
                        await asyncio.wait_for(two_frames.wait(), 10)
                        if outcome == "cancel":
                            task.cancel()
                            with self.assertRaises(asyncio.CancelledError):
                                await task
                        else:
                            with self.assertRaisesRegex(RuntimeError, "business failed after two frames"):
                                await task
                        self.assertEqual(len(cleanup), 1)
                        self.assertTrue(cleanup[0]["released"])
                        self.assertIsNone(client.cleanup_request_id("aborted-stream", "session"))
                        self.assertEqual(writer_calls().count("publish_completed_tensors"), 2)
                        self.assertIn("cancel_producers", writer_calls())
                        # Physical aliases are independent consumers: source
                        # cancellation cannot reclaim their still-live storage.
                        self.assertGreater(harness.call(control, "health")["tmp_used_bytes"], 0)
                        for alias, expected in zip(aliases, (13, 31)):
                            value = (await resources.get_real_tensor_async(alias))["x"]
                            self.assertEqual(value.tolist(), [expected] * 4)
                            del value
                        await resources.release_tmp_cache_async(reader)
                        resources.close_resources()
                        self.assertEqual(harness.call(control, "health")["tmp_used_bytes"], 0)

                    try:
                        asyncio.run(exercise())
                    finally:
                        client.close()

    def test_cancel_after_frames_joins_actual_nondefault_cuda_stream(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        import torch
        with harness.fixture(device=True, configure=configure) as (control, _):
            resources = adapter(control, device="cuda:0")
            manager = cleanup_manager(control, resources)
            writer = control.begin_request("gpu-aborted-stream", "session")
            reader = control.begin_request("gpu-surviving-reader", "session")

            async def exercise():
                stream = torch.cuda.Stream()
                completed = torch.cuda.Event()
                aliases = []
                with torch.cuda.stream(stream):
                    tensor = await resources.create_output_async(
                        "rows", writer, (12,), torch.int64, "cuda:0")
                    for start, expected in ((0, 17), (4, 43)):
                        tensor[start:start + 4].fill_(expected)
                        frame = await resources.wrap_output_for_return_async(
                            {"x": tensor[start:start + 4]})
                        aliases.append(await resources.copy_output_to_input_async(reader, None, frame))
                    self.assertEqual(producer_operations(control, writer)[0]["status"]["state"], "running")
                    # Accepted work after the final yield still belongs to the
                    # producer. It only writes the unpublished final range.
                    torch.cuda._sleep(250_000_000)
                    tensor[8:].fill_(67)
                    completed.record(stream)
                    self.assertFalse(completed.query(), "test requires genuinely pending GPU work")
                    del tensor
                    finished = await asyncio.wait_for(manager.finish_request_async(
                        "gpu-aborted-stream", "session", cancel=True), 10)
                    self.assertTrue(finished["released"])
                    self.assertTrue(completed.query(), "cancel terminal skipped the actual producer IO fence")
                self.assertIsNone(control.cleanup_request_id("gpu-aborted-stream", "session"))
                self.assertGreater(harness.call(control, "health")["tmp_used_bytes"], 0)
                for alias, expected in zip(aliases, (17, 43)):
                    value = (await resources.get_real_tensor_async(alias))["x"]
                    self.assertEqual(value.tolist(), [expected] * 4)
                    del value
                await resources.release_tmp_cache_async(reader)
                resources.close_resources()
                self.assertEqual(harness.call(control, "health")["tmp_used_bytes"], 0)

            asyncio.run(exercise())

    def test_release_names_failure_retries_same_owner_without_retiring_twice(self):
        import torch
        with harness.fixture(configure=configure) as (control, config):
            calls = []
            reject_once = [True]
            writer_id = [None]

            def reject(message):
                request = message.get("request", {})
                if (reject_once[0] and message.get("method") == "tmp"
                        and request.get("operation") == "release_names"
                        and request.get("request") == writer_id[0]):
                    reject_once[0] = False
                    # Reject before forwarding: no successful release is faked,
                    # and every preceding producer/consumer fence remains real.
                    return dict(status="error", kind="invalid",
                                message="injected one-shot snapshot name release failure")

            with harness.rpc_barrier_proxy(config["socket"], calls.append,
                                           reply_override=reject) as socket_path:
                client = harness.native.Client(socket_path)
                resources = adapter(client)
                manager = cleanup_manager(client, resources)
                writer = client.begin_request("retry-stream", "session")
                writer_id[0] = writer
                reader = client.begin_request("retry-reader", "session")

                def source_calls(operation):
                    return [message["request"] for message in calls
                            if message.get("method") == "tmp"
                            and message.get("request", {}).get("request") == writer
                            and message["request"].get("operation") == operation]

                async def exercise():
                    tensor = await resources.create_output_async(
                        "rows", writer, (8,), torch.int64, "cpu")
                    aliases = []
                    for start, expected in ((0, 19), (4, 47)):
                        tensor[start:start + 4].fill_(expected)
                        frame = await resources.wrap_output_for_return_async(
                            {"x": tensor[start:start + 4]})
                        aliases.append(await resources.copy_output_to_input_async(reader, None, frame))
                    reports = producer_operations(client, writer)
                    self.assertEqual(len(reports), 1)
                    original_operation = reports[0]["operation"]
                    self.assertEqual(source_calls("retire_operations"), [])
                    del tensor
                    gc.collect()
                    with self.assertRaisesRegex(ValueError, "one-shot snapshot name release failure"):
                        await manager.finish_request_async("retry-stream", "session")
                    self.assertFalse(reject_once[0], "the real name release must reach the injected failure")
                    self.assertEqual(client.cleanup_request_id("retry-stream", "session"), writer)
                    retired_before_retry = source_calls("retire_operations")
                    self.assertEqual(sum(call["operations"].count(original_operation)
                                         for call in retired_before_retry), 1)
                    # Native consumer aliases still retain their physical read
                    # owners while the original producer's cleanup is retried.
                    for alias, expected in zip(aliases, (19, 47)):
                        value = (await resources.get_real_tensor_async(alias))["x"]
                        self.assertEqual(value.tolist(), [expected] * 4)
                        del value
                    self.assertGreater(harness.call(control, "health")["tmp_used_bytes"], 0)
                    result = await manager.finish_request_async("retry-stream", "session", cancel=True)
                    self.assertTrue(result["released"])
                    self.assertIsNone(client.cleanup_request_id("retry-stream", "session"))
                    self.assertEqual(source_calls("retire_operations"), retired_before_retry,
                                     "retry must not observe/retire an already retired source operation")
                    self.assertEqual(len(source_calls("release_names")), 2)
                    await resources.release_tmp_cache_async(reader)
                    resources.close_resources()
                    self.assertEqual(harness.call(control, "health")["tmp_used_bytes"], 0)

                try:
                    asyncio.run(exercise())
                finally:
                    client.close()
