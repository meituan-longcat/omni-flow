"""Real native slot Python binding, canonical Tmp grants and fork rejection."""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import signal
import time
import unittest
import weakref

import test_native_client as base

try:
    import omni_flow_llm_engine as slot
except Exception:
    slot = None


class SlotWriterTest(unittest.TestCase):
    def setUp(self):
        global slot
        if slot is None:
            try:
                import omni_flow_llm_engine as _slot
                slot = _slot
            except Exception:
                self.skipTest("omni_flow_llm_engine native module unavailable")

    def test_unsigned_identity_rows_preserve_high_bits(self):
        import torch
        from omni_flow.data_flow.client.forward.external import grant_tensor
        from omni_flow.utils.native_runtime.asyncio import call_native

        def configure(config):
            config["pool_domains"] = {"cpu": "tmp"}

        devices = ["cpu", "cuda"] if getattr(base, "cuda", False) else ["cpu"]
        for bits in (16, 32, 64):
            for device in devices:
                with self.subTest(bits=bits, device=device), base.fixture(configure=configure) as (client, config):
                    dtype = getattr(torch, f"uint{bits}")
                    rows = 32 // (bits // 8)
                    expected = torch.tensor(
                        ([0, 2 ** (bits - 1), 2 ** bits - 1, 7] * rows)[:rows], dtype=dtype)
                    owner = base.owner(client)
                    base.call(client, "tmp", request=dict(operation="submit_tensor", owner=owner,
                        request=1, operation_id=1, pool="cpu", names=["identities"],
                        specs=[dict(dtype=f"u{bits}", shape=[rows])]))
                    target = dict(capability=dict(owner=owner, request=1, operation=1,
                        participant=dict(rank=0, component=0)), field="identities", dtype=f"u{bits}",
                        post_shape=[], page_size=rows, first_page=0, pages=1,
                        logical_pages=[0], start=0, end=rows, device="cpu")
                    plan = json.dumps(dict(version=1, outputs=[dict(output_name="identities",
                        history=[], temporary=[target])])).encode()
                    worker = slot.NativeSlotWorker(config["socket"], 32,
                        device=0 if device == "cuda" else None)

                    async def run():
                        request = await call_native(worker.admit_async, slot.NativeCompletionPort,
                            rid="unsigned-identities", request=plan)
                        source = expected.to(device)
                        stream = torch.cuda.current_stream().cuda_stream if device == "cuda" else None
                        request.submit_tensor("identities", 0, source, stream=stream)
                        receipt = json.loads(await call_native(request.drain_async, slot.NativeCompletionPort))
                        self.assertEqual(receipt["writes"][0]["state"], "complete")

                    asyncio.run(run())
                    base.call(client, "tmp", request=dict(operation="borrow_tensors", owner=owner,
                        request=1, operation_id=2, pool="cpu", names=["identities"]))
                    grant = client.attach_grant(1, 2, host=True, read_only=True)
                    actual = grant_tensor(grant, 0, dict(dtype=f"u{bits}", shape=[rows]))
                    self.assertTrue(torch.equal(actual, expected))
                    del actual
                    grant.close()

    def test_interleaved_fields_and_partial_page_zero_fill(self):
        import torch
        from omni_flow.data_flow.client.forward.external import grant_tensor
        from omni_flow.utils.native_runtime.asyncio import call_native

        def configure(config):
            config["pool_domains"] = {"cpu": "tmp"}

        with base.fixture(configure=configure) as (client, config):
            owner = base.owner(client)
            bindings = []
            for operation, name, start, end in ((1, "tokens", 0, 32), (2, "scores", 3, 17)):
                base.call(client, "tmp", request=dict(operation="submit_tensor", owner=owner,
                    request=1, operation_id=operation, pool="cpu", names=[name],
                    specs=[dict(dtype="u8", shape=[32])]))
                target = dict(capability=dict(owner=owner, request=1, operation=operation,
                    participant=dict(rank=0, component=0)), field=name, dtype="u8",
                    post_shape=[], page_size=32, first_page=0, pages=1,
                    logical_pages=[0], start=start, end=end, device="cpu",
                    preserve_prefix_rows=[0])
                bindings.append(dict(output_name=name, history=[], temporary=[target]))
            # Aggregate source capacity exactly equals 32 + 14 bytes. Per-field
            # acquisition would deadlock if a second request held the remainder.
            worker = slot.NativeSlotWorker(config["socket"], 46)

            async def run():
                request = await call_native(worker.admit_async, slot.NativeCompletionPort,
                    rid="streaming-fields", request=json.dumps(dict(version=1, outputs=bindings)).encode())
                chunks = [("tokens", 0, torch.arange(9, dtype=torch.uint8)),
                          ("scores", 3, torch.arange(40, 46, dtype=torch.uint8)),
                          ("tokens", 9, torch.arange(9, 32, dtype=torch.uint8)),
                          ("scores", 9, torch.arange(46, 54, dtype=torch.uint8))]
                references = [weakref.ref(tensor) for _, _, tensor in chunks]
                for name, start, tensor in chunks:
                    request.submit_tensor(name, start, tensor)
                del tensor, chunks
                self.assertTrue(all(reference() is not None for reference in references))
                receipt = json.loads(await call_native(request.drain_async, slot.NativeCompletionPort))
                self.assertEqual(len(receipt["writes"]), 2)
                self.assertTrue(all(item["state"] == "complete" for item in receipt["writes"]))
                self.assertTrue(all(reference() is None for reference in references))

            asyncio.run(run())
            for operation, name, expected in (
                    (3, "tokens", torch.arange(32, dtype=torch.uint8)),
                    (4, "scores", torch.cat((torch.zeros(3, dtype=torch.uint8),
                                             torch.arange(40, 54, dtype=torch.uint8),
                                             torch.zeros(15, dtype=torch.uint8))))):
                base.call(client, "tmp", request=dict(operation="borrow_tensors", owner=owner,
                    request=1, operation_id=operation, pool="cpu", names=[name]))
                grant = client.attach_grant(1, operation, host=True, read_only=True)
                view = grant_tensor(grant, 0, dict(dtype="u8", shape=[32]))
                self.assertTrue(torch.equal(view, expected))
                del view
                grant.close()

    def test_grouped_grant_closes_after_all_fields_and_emits_one_receipt(self):
        self._grouped_grant(16)

    def test_early_terminal_preserves_capacity_and_reports_only_written_rows(self):
        self._grouped_grant(8)

    def _grouped_grant(self, accepted_scores):
        import torch
        from omni_flow.data_flow.client.forward.external import grant_tensor
        from omni_flow.utils.native_runtime.asyncio import call_native

        def configure(config):
            config["pool_domains"] = {"cpu": "tmp"}

        with base.fixture(configure=configure) as (client, config):
            owner = base.owner(client)
            names = ["tokens", "scores"]
            specs = [dict(dtype="u8", shape=[8]), dict(dtype="u8", shape=[16])]
            base.call(client, "tmp", request=dict(operation="submit_tensor", owner=owner,
                request=1, operation_id=1, pool="cpu", names=names, specs=specs))
            capability = dict(owner=owner, request=1, operation=1,
                              participant=dict(rank=0, component=0))
            bindings = []
            for index, (name, rows) in enumerate(zip(names, (8, 16))):
                target = dict(capability=capability, field=name, dtype="u8", post_shape=[],
                    page_size=rows, first_page=0, pages=1, logical_pages=[0],
                    start=0, end=rows, device="cpu", view_indices=[index])
                bindings.append(dict(output_name=name, history=[], temporary=[target]))
            worker = slot.NativeSlotWorker(config["socket"], 24)

            async def run():
                request = await call_native(worker.admit_async, slot.NativeCompletionPort,
                    rid="grouped-fields", request=json.dumps(dict(version=1, outputs=bindings)).encode())
                request.submit_tensor("tokens", 0, torch.arange(8, dtype=torch.uint8))
                request.submit_tensor("scores", 0, torch.arange(8, dtype=torch.uint8))
                # Cancel the Python observer, not the native checkpoint owner.
                # A second observer must recover the same physically ready rows.
                from omni_flow.utils.native_runtime.asyncio import completion_scope
                with completion_scope(slot.NativeCompletionPort) as port:
                    observer = request.checkpoint_async(asyncio.get_running_loop(), port)
                    observer.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await observer
                    ready = json.loads(await call_native(request.checkpoint_async, slot.NativeCompletionPort))
                self.assertEqual({row["output_name"]: (row["start"], row["end"]) for row in ready},
                                 {"tokens": (0, 8), "scores": (0, 8)})
                if accepted_scores == 16:
                    request.submit_tensor("scores", 8, torch.arange(8, 16, dtype=torch.uint8))
                rows = [dict(output_name="tokens", start=0, end=8),
                        dict(output_name="scores", start=0, end=accepted_scores)]
                invalid = [rows[0], dict(output_name="scores", start=0, end=accepted_scores + 1)]
                with self.assertRaisesRegex(RuntimeError, "submitted prefix"):
                    request.seal_rows(json.dumps(invalid).encode())
                request.seal_rows(json.dumps(rows).encode())
                request.seal_rows(json.dumps(rows).encode())
                receipt = json.loads(await call_native(request.drain_async, slot.NativeCompletionPort))
                self.assertEqual(receipt["version"], 2)
                self.assertEqual(receipt["accepted_rows"], rows)
                self.assertEqual(len(receipt["writes"]), 1)
                self.assertEqual(receipt["writes"][0]["capability"], capability)
                self.assertEqual(receipt["writes"][0]["state"], "complete")
                request.cancel()  # Completed owner must not send a late request cancellation.
                again = json.loads(await call_native(request.drain_async, slot.NativeCompletionPort))
                self.assertEqual(again, receipt)

            asyncio.run(run())
            base.call(client, "tmp", request=dict(operation="borrow_tensors", owner=owner,
                request=1, operation_id=2, pool="cpu", names=names))
            grant = client.attach_grant(1, 2, host=True, read_only=True)
            for index, spec in enumerate(specs):
                view = grant_tensor(grant, index, spec)
                end = 8 if index == 0 else accepted_scores
                self.assertEqual(view.numel(), spec["shape"][0], "grant capacity must not shrink")
                self.assertTrue(torch.equal(view[:end], torch.arange(end, dtype=torch.uint8)))
                del view
            grant.close()

    def test_tensor_owner_completion_and_inherited_handle_rejection(self):
        import torch
        from omni_flow.data_flow.client.forward.external import grant_tensor
        from omni_flow.utils.native_runtime.asyncio import call_native

        def configure(config):
            config["pool_domains"] = {"cpu": "tmp"}

        with base.fixture(configure=configure) as (client, config):
            owner = base.owner(client)
            base.call(client, "tmp", request=dict(operation="submit_tensor", owner=owner,
                request=1, operation_id=1, pool="cpu", names=["out"], specs=[dict(dtype="u8", shape=[32])]))
            capability = dict(owner=owner, request=1, operation=1, participant=dict(rank=0, component=0))
            target = dict(capability=capability, field="out", dtype="u8", post_shape=[],
                page_size=32, first_page=0, pages=1, logical_pages=[0], start=0, end=32, device="cpu")
            plan = json.dumps(dict(version=1, outputs=[dict(output_name="tokens", history=[], temporary=[target])])).encode()
            worker = slot.NativeSlotWorker(config["socket"], 32)

            async def run():
                request = await call_native(worker.admit_async, slot.NativeCompletionPort, rid="slot-test", request=plan)
                tensor = torch.arange(32, dtype=torch.uint8)
                loop = asyncio.get_running_loop()
                port = slot.NativeCompletionPort()
                child = os.fork()
                if child == 0:
                    try:
                        actions = (
                            lambda: worker.admit_async("inherited", plan, loop, port),
                            lambda: request.submit_tensor("tokens", 0, tensor),
                            lambda: request.drain_async(loop, port),
                            lambda: request.checkpoint_async(loop, port),
                            request.cancel,
                        )
                        for action in actions:
                            try:
                                action()
                            except RuntimeError as error:
                                if "fork" not in str(error):
                                    raise
                            else:
                                os._exit(31)
                        os._exit(0)
                    except BaseException:
                        os._exit(32)
                deadline = time.monotonic() + 5
                reaped = False
                try:
                    while True:
                        pid, status = os.waitpid(child, os.WNOHANG)
                        if pid:
                            reaped = True
                            self.assertEqual(os.waitstatus_to_exitcode(status), 0)
                            break
                        self.assertLess(time.monotonic(), deadline, "fork child touched inherited runtime locks")
                        await asyncio.sleep(.001)
                finally:
                    if not reaped:
                        os.kill(child, signal.SIGKILL)
                        os.waitpid(child, 0)
                reference = weakref.ref(tensor)
                request.submit_tensor("tokens", 0, tensor)
                del tensor
                self.assertIsNotNone(reference(), "source must remain owned until native drain")
                receipt = json.loads(await call_native(request.drain_async, slot.NativeCompletionPort))
                self.assertFalse(receipt["terminal"])
                self.assertEqual(receipt["writes"][0]["state"], "complete")
                self.assertIsNone(reference(), "completed source owner was not released")

            asyncio.run(run())
            base.call(client, "tmp", request=dict(operation="borrow_tensors", owner=owner,
                request=1, operation_id=2, pool="cpu", names=["out"]))
            grant = client.attach_grant(1, 2, host=True, read_only=True)
            view = grant_tensor(grant, 0, dict(dtype="u8", shape=[32]))
            torch.testing.assert_close(view, torch.arange(32, dtype=torch.uint8))
            del view
            grant.close()
            base.call(client, "transfer", request=dict(operation="release_request", owner=owner, request=1))


    def test_cuda_source_snapshots_before_same_stream_reuse(self):
        if not getattr(base, "cuda", False):
            self.skipTest("explicit --cuda required")
        import torch
        from omni_flow.data_flow.client.forward.external import grant_tensor
        from omni_flow.utils.native_runtime.asyncio import call_native

        def configure(config):
            config["pool_domains"] = {"cpu": "tmp"}

        with base.fixture(configure=configure) as (client, config):
            owner = base.owner(client)
            base.call(client, "tmp", request=dict(operation="submit_tensor", owner=owner,
                request=1, operation_id=1, pool="cpu", names=["out"], specs=[dict(dtype="u8", shape=[32])]))
            capability = dict(owner=owner, request=1, operation=1, participant=dict(rank=0, component=0))
            target = dict(capability=capability, field="out", dtype="u8", post_shape=[],
                page_size=32, first_page=0, pages=1, logical_pages=[0], start=0, end=32, device="cpu")
            plan = json.dumps(dict(version=1, outputs=[dict(output_name="tokens", history=[], temporary=[target])])).encode()
            worker = slot.NativeSlotWorker(config["socket"], 32, device=0)

            async def run():
                request = await call_native(worker.admit_async, slot.NativeCompletionPort, rid="slot-gpu", request=plan)
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    tensor = torch.arange(32, dtype=torch.uint8, device="cuda")
                    torch.cuda._sleep(10_000_000)
                    request.submit_tensor("tokens", 0, tensor, stream=stream.cuda_stream)
                    tensor.fill_(99)
                receipt = json.loads(await call_native(request.drain_async, slot.NativeCompletionPort))
                self.assertEqual(receipt["writes"][0]["state"], "complete")
                stream.synchronize()
                self.assertTrue(torch.all(tensor == 99).item())
            asyncio.run(run())
            base.call(client, "tmp", request=dict(operation="borrow_tensors", owner=owner,
                request=1, operation_id=2, pool="cpu", names=["out"]))
            grant = client.attach_grant(1, 2, host=True, read_only=True)
            view = grant_tensor(grant, 0, dict(dtype="u8", shape=[32]))
            torch.testing.assert_close(view, torch.arange(32, dtype=torch.uint8))
            del view
            grant.close()
            base.call(client, "transfer", request=dict(operation="release_request", owner=owner, request=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--slot-library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    base.native = base.load_extension(args.library)
    base.daemon_binary = args.daemon
    base.cuda = args.cuda
    spec = importlib.util.spec_from_file_location("omni_flow_llm_engine", args.slot_library)
    slot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(slot)
    unittest.main(argv=[__file__], verbosity=2)
