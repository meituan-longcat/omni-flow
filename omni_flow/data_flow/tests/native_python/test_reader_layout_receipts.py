"""Reader admission layouts replace redundant descriptor RPCs without weakening grants."""
import argparse
import asyncio
import gc
import json
from pathlib import Path
import unittest

import test_native_client as harness
from test_native_grants import configure
from test_native_resources import adapter


class ReaderLayoutReceiptTest(unittest.TestCase):
    def test_input_export_and_retirement_join_both_outcomes(self):
        import threading
        import torch
        # The proxy delays only a real metadata reply. All allocation, alias,
        # reader attachment and cleanup still execute against the actual MM.
        for mode in ("auto-retire-ok", "ok", "retire-error", "borrow-error", "both-errors"):
            with self.subTest(mode=mode), harness.fixture(configure=configure) as (control, config):
                borrowed = threading.Event()
                retired = threading.Event()
                target = [None]
                armed = [False]
                overlap = []
                explicit_retire = mode != "auto-retire-ok"

                def selected(message):
                    request = message.get("request", {})
                    return (armed[0] and message.get("method") == "tmp"
                            and request.get("request") == target[0])

                def before(message):
                    if not selected(message):
                        return
                    if message["request"]["operation"] == "borrow_tensors":
                        borrowed.set()

                def reject(message):
                    if not selected(message):
                        return None
                    operation = message["request"]["operation"]
                    if operation == "retire_operations":
                        overlap.append(borrowed.wait(5))
                        retired.set()
                    if ((operation == "retire_operations" and mode in ("retire-error", "both-errors"))
                            or (operation == "borrow_tensors" and mode in ("borrow-error", "both-errors"))):
                        return dict(status="error", kind="invalid", message="injected " + operation)
                    return None

                with harness.rpc_barrier_proxy(config["socket"], before, reply_override=reject) as socket_path:
                    client = harness.native.Client(socket_path)
                    source = adapter(client)
                    receiver = adapter(client)
                    producer = client.begin_request("joined-source")
                    target[0] = client.begin_request("joined-target")
                    try:
                        tensor = source.create_output("source", producer, (8,), torch.int64, "cpu")
                        tensor.fill_(29)
                        payload = {"x": tensor[1:5], "y": tensor[1:5]} if explicit_retire else {"x": tensor[1:5]}
                        wire = source.wrap_output_for_return(payload)
                        armed[0] = True
                        async def receive():
                            return await receiver.copy_output_to_input_async(target[0], None, wire, managed_cleanup=True)
                        if mode in ("auto-retire-ok", "ok"):
                            result = asyncio.run(receive())
                            real = asyncio.run(receiver.get_real_tensor_async(result))
                            actual = real["x"]
                            self.assertEqual(actual.tolist(), [29] * 4)
                            if explicit_retire:
                                self.assertEqual(real["y"].tolist(), [29] * 4)
                            del real
                            del actual
                        else:
                            with self.assertRaisesRegex((ValueError, RuntimeError), "injected") as error:
                                asyncio.run(receive())
                            if mode == "both-errors":
                                self.assertIn("borrow_tensors", str(error.exception))
                                self.assertIn("retire_operations", str(error.exception))
                        self.assertTrue(borrowed.is_set())
                        if explicit_retire:
                            self.assertTrue(retired.is_set(), "must join retire even when borrow fails")
                            self.assertEqual(overlap, [True], "borrow must start before retire reply")
                        else:
                            self.assertFalse(retired.is_set(), "same-pool alias_tensors auto_retire skips extra retire RPC")
                        armed[0] = False
                        del payload, tensor
                        gc.collect()
                        asyncio.run(receiver.release_tmp_cache_async(target[0]))
                        asyncio.run(source.release_tmp_cache_async(producer))
                        self.assertEqual(harness.call(control, "health")["tmp_used_bytes"], 0,
                                         "request cleanup must not rely on owner shutdown")
                        receiver.close_resources()
                        source.close_resources()
                        self.assertEqual(harness.call(control, "health")["tmp_used_bytes"], 0)
                    finally:
                        client.close()

    def test_inline_fallback_and_rejected_identity_use_original_reader_fence(self):
        import torch
        from omni_flow.utils.native_runtime.asyncio import call_native
        for device in ["cpu"] + (["cuda:0"] if harness.cuda else []):
            for mode in ("inline", "fallback", "wrong-name", "short"):
                with self.subTest(device=device, mode=mode), harness.fixture(
                        device=device != "cpu", configure=configure) as (control, config):
                    calls = []
                    armed = False
                    def capture(message):
                        if armed and message.get("method") == "tmp":
                            calls.append(message["request"]["operation"])
                    def response(message, value):
                        if not armed or message.get("request", {}).get("operation") != "borrow_tensors":
                            return None
                        value = json.loads(json.dumps(value))
                        # The proxy sees the complete RPC reply envelope.
                        result = value["data"]
                        if mode == "fallback":
                            result.pop("layouts", None)
                        elif mode == "wrong-name":
                            result["layouts"][0]["binding"]["name"] = "wrong-name"
                        elif mode == "short":
                            result["layouts"] = []
                        return value
                    with harness.rpc_barrier_proxy(config["socket"], capture,
                                                   after_response=response) as socket_path:
                        client = harness.native.Client(socket_path)
                        source = adapter(client, device=device)
                        reader = adapter(client, device=device)
                        request = client.begin_request("reader-layout")
                        try:
                            async def prepare():
                                tensor = await source.create_output_async("source", request, (8,), torch.int64, device)
                                tensor.fill_(23)
                                await source.finish_output_async("source", request, device)
                                return tensor
                            tensor = asyncio.run(prepare())
                            physical = tensor.__data_flow_v2_resource__.output_name
                            async def read():
                                return await call_native(reader._resources.get_outputs_async,
                                    harness.native.NativeCompletionPort, request=request,
                                    names=[physical, physical], device_name=device)
                            armed = True
                            if mode in ("wrong-name", "short"):
                                with self.assertRaisesRegex(ValueError if mode == "short" else RuntimeError, "descriptor (identity|coverage)"):
                                    asyncio.run(read())
                            else:
                                held = asyncio.run(read())
                                self.assertEqual(len(held), 2)
                                actual = torch.utils.dlpack.from_dlpack(held[0].dlpack())
                                self.assertEqual(actual.tolist(), [23] * 8)
                                del actual, held
                                self.assertEqual(calls.count("read_tensors"), int(mode == "fallback"))
                            self.assertEqual(calls.count("borrow_tensors"), 1)
                            del tensor
                            gc.collect()
                            asyncio.run(reader.release_tmp_cache_async(request))
                            asyncio.run(source.release_tmp_cache_async(request))
                            reader.close_resources()
                            source.close_resources()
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
