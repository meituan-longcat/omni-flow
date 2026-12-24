"""Actual native grants through the production reusable page-writer methods."""
import asyncio
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time
import unittest

import test_native_client as harness


class NativePageForwardTest(unittest.TestCase):
    def test_pipeline_keeps_successes_and_rank_specific_attach_errors(self):
        for count in (4, 32):
            with self.subTest(rows=count):
                self._pipeline_partial_failure(count)

    def test_async_pipeline_keeps_successes_and_rank_specific_attach_errors(self):
        self._pipeline_partial_failure(32, asynchronous=True)

    def _pipeline_partial_failure(self, count, asynchronous=False):
        from omni_flow.data_flow.client.forward import NativeForwardAccess
        def configure(config):
            config["pools"][0]["slots"] = max(16, count * 2)
        with harness.kv_fixture(configure=configure) as (client, _):
            leases, operations = [], []
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            for index in range(count):
                request = client.begin_request(f"batch-{index}", f"batch-{index}")
                lease = client.kv_sequence_prepare(config, request,
                    '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
                slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
                leases.append(lease)
                operations.append((lease, slots, "cpu", 0))
            # Producer failure and a missing local rank must not discard either
            # earlier or later successful owners. Preserve row identity/order.
            operations[1] = (leases[1], [999999], "cpu", 0)
            operations[2] = (leases[2], operations[2][1], "cpu", 7)
            if asynchronous:
                from omni_flow.utils.native_runtime.asyncio import call_native
                async def prepare():
                    return await call_native(client.prepare_forward_async,
                        harness.native.NativeCompletionPort, operations=operations, host=True)
                results = asyncio.run(prepare())
            else:
                results = client.prepare_forward(operations, host=True)
            self.assertEqual(len(results), count)
            self.assertIsInstance(results[1][0][0], BaseException)
            self.assertIsInstance(results[2][1][0], BaseException)
            for index in range(count):
                if index in (1, 2):
                    continue
                (producer,), grants = results[index]
                self.assertNotIsInstance(producer, BaseException)
                self.assertEqual(json.loads(producer.ticket_json)["slots"], operations[index][1])
                access = NativeForwardAccess.from_grants(client, grants, device="cpu", rank=0)
                access.record_completion()
                asyncio.run(access.wait_async())
                producer.finish_private().result()
            # The rank-mismatch producer is still owned by its request and can
            # be cancelled; do not pretend an absent participant completed.
            for index, lease in enumerate(leases):
                client.cancel_named_request(f"batch-{index}", f"batch-{index}")
                lease.close()
                client.end_request_named(f"batch-{index}", f"batch-{index}", cancel=True)
            self.assertEqual(harness.call(client, "health")["global_private_reserved_pages"], 0)

    def test_cancellation_between_actual_drain_and_private_retirement_is_typed(self):
        import asyncio
        from omni_flow.utils.native_runtime.calls import run_async, native_call
        from omni_flow.data_flow.client.forward.handoff import prepare_worker_steps
        from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
        with harness.fixture() as (client, _):
            request = client.begin_request("retirement-race", "page-writer")
            config = json.dumps(dict(resource="state", component="data", pool="cpu", rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            owner = client.forward_producer_guard(lease, slots, "cpu")
            omni = dict(sequence_has_history=False,
                        slots=slots, prefix_len=0, prefill_len=0)
            req = SimpleNamespace(rid="retirement-race", input_extra_infos={"omni_flow": omni},
                                  finished_reason=None, native_forward_started=True, native_request_tail=False)
            cache = RequestCache.__new__(RequestCache)
            cache.__dict__.update(page_size=4, tp_rank=0, run_device="cpu", _kv_pool_enabled=lambda: True,
                _get_extra_info=lambda info: info, _input_failure_reason=lambda message: message,
                params_manager=SimpleNamespace(_native_client=client, _resources=None,
                    model_manifests={"kv_cache": {"components": [{"pool": "cpu"}]}}))
            async def call(target, operation, **kwargs):
                def steps(): return (yield native_call(target, operation, **kwargs))
                return await run_async(steps(), harness.native)
            async def scenario():
                await call(owner, "prepare")
                omni["native_forward_handoff"] = dict(authority=lease.export_forward(), ticket=owner.ticket_json, first=0,
                    completion_templates=await call(owner, "completion_templates"), capabilities=owner.capabilities_json)
                await run_async(prepare_worker_steps(cache, req, omni), harness.native)
                access = req.native_request_access["access"]
                access.bind_stream()
                access.record_completion()
                await access.wait_async()
                self.assertTrue(req.native_forward_guard.grants[0].closed)
                await call(client, "cancel_named_request", name="retirement-race", session="page-writer")
                await call(req.native_forward_guard, "close")
                self.assertTrue(req.native_forward_guard.poll())
                # Token retirement belongs to the master after scheduler drain.
                # The real MM cancellation must reach that original owner.
                with self.assertRaises(harness.native.NativeCancelled):
                    await call(owner, "retire_private")
                await call(owner, "close", cancel=True)
            asyncio.run(asyncio.wait_for(scenario(), 10))
            lease.close()
            client.end_request_named("retirement-race", "page-writer", cancel=True)
            self.assertEqual(harness.call(client, "health")["global_private_reserved_pages"], 0)

    def exercise(self, device=False, cancel=False):
        import asyncio
        import torch
        from omni_flow.utils.native_runtime.calls import run_async, native_call
        from omni_flow.data_flow.client.forward.handoff import prepare_worker_steps
        from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
        with harness.fixture(device=device) as (client, _):
            name = "cancel" if cancel else "publish"
            request = client.begin_request(name, "page-writer")
            pool = "gpu" if device else "cpu"
            config = json.dumps(dict(resource="state", component="data", pool=pool, rank=None, components=[]))
            lease = client.kv_sequence_prepare(config, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            mapping = client.map_pool(request, client.next_id(), pool)
            mapped = torch.utils.dlpack.from_dlpack(mapping.dlpack(
                '{"dtype":"u8","shape":[16,32]}'))
            omni = dict(slots=slots,
                        prefill_len=0, prefix_len=0, sequence_has_history=False)
            req = SimpleNamespace(rid=name, input_extra_infos={"omni_flow": omni})
            cache = RequestCache.__new__(RequestCache)
            cache.__dict__.update(page_size=4, tp_rank=0, tp_size=1,
                run_device="cuda:0" if device else "cpu", params_manager=SimpleNamespace(
                    _native_client=client, _resources=None,
                    model_manifests={"kv_cache": {"components": [{"pool": pool}]}}),
                _kv_pool_enabled=lambda: True, _get_extra_info=lambda info: info,
                _record_kv_ready_event=lambda: None)
            owner = client.forward_producer_guard(lease, slots, pool)
            async def call(target, method, **kwargs):
                def steps():
                    return (yield native_call(target, method, **kwargs))
                return await run_async(steps(), harness.native)
            async def scenario():
                await call(owner, "prepare")
                omni["native_forward_handoff"] = dict(authority=lease.export_forward(), ticket=owner.ticket_json, first=0,
                    completion_templates=await call(owner, "completion_templates"),
                    capabilities=owner.capabilities_json)
                await run_async(prepare_worker_steps(cache, req, omni), harness.native)
                producer = req.native_request_access["producer"]
                access = req.native_request_access["access"]
                grants = req.native_forward_guard.grants
                length = 3 if cancel else 4
                for token in range(length):
                    access.bind_stream()
                    for grant in grants:
                        grant.authorize_pool_access()
                        with self.assertRaises(ValueError):
                            grant.dlpack(0, '{"dtype":"u8","shape":[32]}')
                    mapped[slots[0], token * 8:(token + 1) * 8].fill_(token + 11)
                    if device and token == length - 1:
                        torch.cuda._sleep(200_000_000)
                    self.assertFalse(access.recorded)
                    self.assertFalse(grants[0].closed)
                self.assertEqual(req.native_forward_producers, [producer])
                if cancel:
                    await call(client, "cancel_named_request", name=name, session="page-writer")
                    self.assertGreater(harness.call(client, "health")["global_private_reserved_pages"], 0)
                else:
                    # One final publication consumes the original prepared owner.
                    future = lease.publish_complete_queued([producer], slots, [9001])
                    if device:
                        self.assertFalse(future.done(), "publication must wait for actual CUDA completion")
                # Actual scheduler completion submission and terminal program.
                access.record_completion(async_completion=True)
                await access.wait_async()
                await call(req.native_forward_guard, "close")
                self.assertTrue(grants[0].closed)
                if not cancel:
                    await call(future, "result", timeout=10)
                    values = harness.call(client, "read", resource="state", component="data", page_id=9001, pool=pool)["bytes"]
                    self.assertEqual(values, [value for value in range(11, 15) for _ in range(8)])
                await call(owner, "close", cancel=cancel)
            asyncio.run(asyncio.wait_for(scenario(), 15))
            del mapped
            import gc
            gc.collect()
            mapping.close()
            lease.close()
            client.end_request_named(name, "page-writer", cancel=cancel)
            deadline = time.monotonic() + 5
            while True:
                health = harness.call(client, "health")
                fields = ("global_held_references", "global_private_reserved_pages", "global_private_quarantined_pages")
                if not any(health[field] for field in fields):
                    break
                self.assertLess(time.monotonic(), deadline, health)
                time.sleep(0.001)

    def test_host_page_reuse_and_publication(self):
        self.exercise()

    def test_host_partial_cancellation_drains(self):
        self.exercise(cancel=True)

    def test_cuda_page_reuse_and_background_actual_completion(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self.exercise(device=True)

    def test_cuda_partial_cancellation_drains_actual_stream(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self.exercise(device=True, cancel=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    harness.native = harness.load_extension(args.library)
    harness.daemon_binary, harness.cuda = args.daemon, args.cuda
    unittest.main(argv=[__file__], verbosity=2)
